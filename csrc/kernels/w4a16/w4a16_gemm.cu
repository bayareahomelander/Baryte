#include "kernels/w4a16/w4a16_gemm.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/w4a16/w4a16_dequant.cuh"
#include "kernels/w4a16/w4a16_gemv.h"
#include "kernels/w4a16/w4a16_layout.h"

namespace baryte::kernels {
namespace {

constexpr int kMaxCachedDevices = 64;
constexpr std::int64_t kMaxGridDimX32 = 2147483647LL;
std::atomic<int> g_cached_cc_major[kMaxCachedDevices]{};
std::atomic<int> g_cached_cc_minor[kMaxCachedDevices]{};
std::atomic<int> g_cached_sm_count[kMaxCachedDevices]{};

void query_active_device_arch(int& cc_major_out, int& cc_minor_out, int& sm_count_out) {
  int dev = 0;
  BARYTE_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 0 && dev < kMaxCachedDevices) {
    int major = g_cached_cc_major[dev].load(std::memory_order_relaxed);
    int minor = g_cached_cc_minor[dev].load(std::memory_order_relaxed);
    int sms = g_cached_sm_count[dev].load(std::memory_order_relaxed);
    if (major > 0 && sms > 0) {
      cc_major_out = major;
      cc_minor_out = minor;
      sm_count_out = sms;
      return;
    }
    BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    g_cached_cc_minor[dev].store(minor, std::memory_order_relaxed);
    g_cached_sm_count[dev].store(sms, std::memory_order_relaxed);
    g_cached_cc_major[dev].store(major, std::memory_order_release);
    cc_major_out = major;
    cc_minor_out = minor;
    sm_count_out = sms;
    return;
  }
  BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&cc_major_out, cudaDevAttrComputeCapabilityMajor, dev));
  BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&cc_minor_out, cudaDevAttrComputeCapabilityMinor, dev));
  BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count_out, cudaDevAttrMultiProcessorCount, dev));
}

template <bool HasZeroPoint>
__device__ __forceinline__ void build_group_params_gemm(uint4 s_vec, std::uint32_t z_word,
                                                        W4A16DequantPairParams (&params)[4]) {
  const __half2 s_pairs[4] = {u32_as_half2(s_vec.x), u32_as_half2(s_vec.y), u32_as_half2(s_vec.z),
                              u32_as_half2(s_vec.w)};
#pragma unroll
  for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
    const std::uint32_t zp0 =
        HasZeroPoint ? ((z_word >> (sub_n * 8)) & 0xFu) : kW4A16SymZeroPoint;
    const std::uint32_t zp1 =
        HasZeroPoint ? ((z_word >> (sub_n * 8 + 4)) & 0xFu) : kW4A16SymZeroPoint;
    params[sub_n] = make_w4a16_dequant_pair_params<HasZeroPoint>(s_pairs[sub_n], zp0, zp1);
  }
}

template <bool HasZeroPoint>
__device__ __forceinline__ W4A16DequantPairParams make_sub_n_params(uint4 s_vec,
                                                                    std::uint32_t z_word,
                                                                    int sub_n) {
  const __half2 sc_pair =
      (sub_n == 0) ? u32_as_half2(s_vec.x)
                   : ((sub_n == 1) ? u32_as_half2(s_vec.y)
                                   : ((sub_n == 2) ? u32_as_half2(s_vec.z) : u32_as_half2(s_vec.w)));
  const std::uint32_t zp0 =
      HasZeroPoint ? ((z_word >> (sub_n * 8)) & 0xFu) : kW4A16SymZeroPoint;
  const std::uint32_t zp1 =
      HasZeroPoint ? ((z_word >> (sub_n * 8 + 4)) & 0xFu) : kW4A16SymZeroPoint;
  return make_w4a16_dequant_pair_params<HasZeroPoint>(sc_pair, zp0, zp1);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

__device__ __forceinline__ std::uint32_t half2_as_u32(__half2 v) {
  std::uint32_t bits = 0u;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

__device__ __forceinline__ std::uint32_t pack_halves_u32(__half lo, __half hi) {
  return half2_as_u32(__halves2half2(lo, hi));
}

__device__ __forceinline__ std::uint32_t smem_u32addr(const void* smem_ptr) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

/**
 * @brief Loads a 16x16 row-major FP16 tile from SMEM into 4x f16x2 fragment registers per lane.
 *
 * Supported natively on both Turing (`SM 7.5`, PTX 6.5+) and Ada (`SM 8.9`):
 *   - `(r0, r1)` holds `k = 0..7`  (`A[gid, 2*tid..2*tid+1]` and `A[gid+8, 2*tid..2*tid+1]`)
 *   - `(r2, r3)` holds `k = 8..15` (`A[gid, 2*tid+8..2*tid+9]` and `A[gid+8, 2*tid+8..2*tid+9]`)
 * Feeds one `m16n8k16` on Ada (`SM 8.9`) or two sequential `m16n8k8` on Turing (`SM 7.5`).
 */
__device__ __forceinline__ void ldmatrix_x4(std::uint32_t& r0, std::uint32_t& r1,
                                            std::uint32_t& r2, std::uint32_t& r3,
                                            std::uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

/**
 * @brief Bank-conflict-free XOR swizzle for 16-byte (`uint4`, 8x FP16) chunks along K.
 *
 * - `kBlockK == 64` (128 B/row = 32 banks): `c ^ (r & 7)` maps all 8 rows of `ldmatrix.x4` to
 *   8 distinct 4-bank groups (0 bank conflicts on both writes and `ldmatrix.x4` reads).
 * - `kBlockK == 32` (64 B/row = 16 banks): even rows occupy banks 0..15, odd rows banks 16..31;
 *   `c ^ ((r >> 1) & 3)` maps all 8 rows of `ldmatrix.x4` across all 32 banks with 0 conflicts.
 */
template <int kBlockK>
__device__ __forceinline__ int swizzle_a_col(int row, int col_vec) {
  if constexpr (kBlockK == 64) {
    return col_vec ^ (row & 7);
  } else {
    static_assert(kBlockK == 32);
    return col_vec ^ ((row >> 1) & 3);
  }
}

__device__ __forceinline__ uint4 load_a_vec8_unaligned(const __half* x, std::int64_t gr,
                                                       std::int64_t gc, std::int64_t m,
                                                       std::int64_t in_features) {
  __half tmp[8];
  if (gr < m) {
    const __half* row_ptr = x + gr * in_features;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const std::int64_t col = gc + e;
      tmp[e] = (col < in_features) ? row_ptr[col] : __float2half(0.0f);
    }
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      tmp[e] = __float2half(0.0f);
    }
  }
  uint4 out{};
  memcpy(&out, tmp, sizeof(out));
  return out;
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3, std::uint32_t a0, std::uint32_t a1,
    std::uint32_t b0, float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5}, "
      "{%6}, "
      "{%7, %8, %9, %10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint4 ld_global_cs_u4_turing(const uint4* ptr) {
  uint4 val{};
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
      : "l"(ptr));
  return val;
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3, std::uint32_t a0, std::uint32_t a1,
    std::uint32_t a2, std::uint32_t a3, std::uint32_t b0, std::uint32_t b1, float c0, float c1,
    float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void cp_async_cg_16(std::uint32_t smem_addr, const void* gmem_ptr,
                                               bool pred) {
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_cg_16_uncond(std::uint32_t smem_addr,
                                                      const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kN>
__device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kN));
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::);
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// ============================================================================
// v0: Naive single-warp m16n8k16 baseline (unswizzled SMEM, no ldmatrix, no cp.async)
// ============================================================================

template <bool HasZeroPoint>
__global__ void w4a16_gemm_v0_kernel(const __half* __restrict__ x,
                                     const std::uint32_t* __restrict__ qweight,
                                     const __half* __restrict__ scales,
                                     const std::uint32_t* __restrict__ zeros,
                                     const __half* __restrict__ bias, __half* __restrict__ out,
                                     std::int64_t m, std::int64_t out_features,
                                     std::int64_t in_features, std::int64_t num_k_tiles,
                                     std::int64_t num_groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const std::int64_t nt = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t m_base = static_cast<std::int64_t>(blockIdx.y) * 16;
  const int lane = static_cast<int>(threadIdx.x);
  const int gid = lane >> 2;
  const int tid = lane & 3;

  __shared__ __half smem_a[16][16];

  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc[j][0] = 0.0f;
    acc[j][1] = 0.0f;
    acc[j][2] = 0.0f;
    acc[j][3] = 0.0f;
  }

  const std::int64_t nt_qw_base =
      nt * num_k_tiles * static_cast<std::int64_t>(kW4A16WordsPerTile) +
      static_cast<std::int64_t>(lane * kW4A16SubTilesPerTile);
  const std::int64_t nt_sc_base =
      nt * num_groups * static_cast<std::int64_t>(kW4A16ScalesPerTile) +
      static_cast<std::int64_t>(gid * 8);
  const std::int64_t nt_zp_base =
      nt * num_groups * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile) +
      static_cast<std::int64_t>(gid);

  for (std::int64_t kt = 0; kt < num_k_tiles; ++kt) {
    const std::int64_t k_base = kt * kW4A16TileK;
    const std::int64_t g = kt >> 3;

#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int flat = lane * 8 + e;
      const int r = flat >> 4;
      const int c = flat & 15;
      const std::int64_t gr = m_base + r;
      const std::int64_t gc = k_base + c;
      smem_a[r][c] = (gr < m && gc < in_features) ? x[gr * in_features + gc] : __float2half(0.0f);
    }
    __syncwarp();

    const std::uint32_t a0 = pack_halves_u32(smem_a[gid][2 * tid], smem_a[gid][2 * tid + 1]);
    const std::uint32_t a1 =
        pack_halves_u32(smem_a[gid + 8][2 * tid], smem_a[gid + 8][2 * tid + 1]);
    const std::uint32_t a2 =
        pack_halves_u32(smem_a[gid][2 * tid + 8], smem_a[gid][2 * tid + 9]);
    const std::uint32_t a3 =
        pack_halves_u32(smem_a[gid + 8][2 * tid + 8], smem_a[gid + 8][2 * tid + 9]);

    const std::uint32_t* qw_ptr =
        qweight + nt_qw_base + kt * static_cast<std::int64_t>(kW4A16WordsPerTile);
    const __half* sc_ptr =
        scales + nt_sc_base + g * static_cast<std::int64_t>(kW4A16ScalesPerTile);
    const std::uint32_t z_word =
        HasZeroPoint ? zeros[nt_zp_base + g * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile)]
                     : 0u;

#pragma unroll
    for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
      const std::uint32_t word = qw_ptr[sub_n];
      const __half2 sc_pair = __halves2half2(sc_ptr[sub_n * 2], sc_ptr[sub_n * 2 + 1]);
      const std::uint32_t zp0 =
          HasZeroPoint ? ((z_word >> (sub_n * 8)) & 0xFu) : kW4A16SymZeroPoint;
      const std::uint32_t zp1 =
          HasZeroPoint ? ((z_word >> (sub_n * 8 + 4)) & 0xFu) : kW4A16SymZeroPoint;
      const W4A16DequantPairParams p =
          make_w4a16_dequant_pair_params<HasZeroPoint>(sc_pair, zp0, zp1);

      __half2 h[4];
      dequant_w4a16_word_to_half2x4<HasZeroPoint>(word, p, h);

      const int j0 = sub_n * 2;
      const int j1 = sub_n * 2 + 1;
      mma_m16n8k16_f32_f16(acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3], a0, a1, a2, a3,
                           half2_as_u32(h[0]), half2_as_u32(h[1]), acc[j0][0], acc[j0][1],
                           acc[j0][2], acc[j0][3]);
      mma_m16n8k16_f32_f16(acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3], a0, a1, a2, a3,
                           half2_as_u32(h[2]), half2_as_u32(h[3]), acc[j1][0], acc[j1][1],
                           acc[j1][2], acc[j1][3]);
    }
    __syncwarp();
  }

  const std::int64_t n_tile_base = nt * kW4A16TileN;
  const std::int64_t r0 = m_base + gid;
  const std::int64_t r1 = m_base + gid + 8;

#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const std::int64_t c0 = n_tile_base + j * 8 + 2 * tid;
    const std::int64_t c1 = c0 + 1;
    const float b0 = (bias != nullptr && c0 < out_features) ? __half2float(__ldg(bias + c0)) : 0.0f;
    const float b1 = (bias != nullptr && c1 < out_features) ? __half2float(__ldg(bias + c1)) : 0.0f;

    if (r0 < m) {
      if (c0 < out_features) {
        out[r0 * out_features + c0] = __float2half_rn(acc[j][0] + b0);
      }
      if (c1 < out_features) {
        out[r0 * out_features + c1] = __float2half_rn(acc[j][1] + b1);
      }
    }
    if (r1 < m) {
      if (c0 < out_features) {
        out[r1 * out_features + c0] = __float2half_rn(acc[j][2] + b0);
      }
      if (c1 < out_features) {
        out[r1 * out_features + c1] = __float2half_rn(acc[j][3] + b1);
      }
    }
  }
#else
  static_cast<void>(x);
  static_cast<void>(qweight);
  static_cast<void>(scales);
  static_cast<void>(zeros);
  static_cast<void>(bias);
  static_cast<void>(out);
  static_cast<void>(m);
  static_cast<void>(out_features);
  static_cast<void>(in_features);
  static_cast<void>(num_k_tiles);
  static_cast<void>(num_groups);
#endif
}

// ============================================================================
// v1: 4-warp cooperative BK=64 + XOR-swizzled SMEM + ldmatrix.x4 + uint4 + group-hoisted
//     scales/zeros + bank-conflict-free coalesced SMEM epilogue (single-stage sync, no cp.async)
// ============================================================================

template <bool HasZeroPoint, bool AAligned16>
__global__ void __launch_bounds__(128, 4)
    w4a16_gemm_v1_kernel(const __half* __restrict__ x, const std::uint32_t* __restrict__ qweight,
                         const __half* __restrict__ scales, const std::uint32_t* __restrict__ zeros,
                         const __half* __restrict__ bias, __half* __restrict__ out, std::int64_t m,
                         std::int64_t out_features, std::int64_t in_features,
                         std::int64_t num_k_tiles, std::int64_t num_groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kBlockK = 64;
  constexpr int kWarpsK = 4;
  constexpr int kEpiStride = 72;

  const std::int64_t nt = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t m_base = static_cast<std::int64_t>(blockIdx.y) * 16;
  const int tid_cta = static_cast<int>(threadIdx.x);
  const int warp_id = tid_cta >> 5;
  const int lane = tid_cta & (kWarpSize - 1);
  const int gid = lane >> 2;
  const int tid = lane & 3;

  __shared__ union {
    uint4 a[16][8];                     // 2,048 B
    float epi[kWarpsK][8][kEpiStride];  // 9,216 B
  } smem;

  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc[j][0] = 0.0f;
    acc[j][1] = 0.0f;
    acc[j][2] = 0.0f;
    acc[j][3] = 0.0f;
  }

  const uint4* qw_u4_base =
      reinterpret_cast<const uint4*>(qweight + nt * num_k_tiles * kW4A16WordsPerTile) + lane;
  const uint4* sc_u4_base =
      reinterpret_cast<const uint4*>(scales + nt * num_groups * kW4A16ScalesPerTile) + gid;
  const std::uint32_t* zp_base =
      HasZeroPoint ? (zeros + nt * num_groups * kW4A16ZeroWordsPerTile + gid) : nullptr;

  const int load_r = tid_cta >> 3;
  const int load_c = tid_cta & 7;
  const int load_c_swiz = swizzle_a_col<kBlockK>(load_r, load_c);

  const int ldm_r = lane & 15;
  const int ldm_c = warp_id * 2 + (lane >> 4);
  const int ldm_c_swiz = swizzle_a_col<kBlockK>(ldm_r, ldm_c);
  const std::uint32_t ldm_addr = smem_u32addr(&smem.a[ldm_r][ldm_c_swiz]);

#pragma unroll 1
  for (std::int64_t g = 0; g < num_groups; ++g) {
    const uint4 s_vec = __ldg(sc_u4_base + g * 8);
    const std::uint32_t z_word = HasZeroPoint ? __ldg(zp_base + g * 8) : 0u;
    W4A16DequantPairParams params[4];
    build_group_params_gemm<HasZeroPoint>(s_vec, z_word, params);

#pragma unroll
    for (int half_g = 0; half_g < 2; ++half_g) {
      const std::int64_t k_base = g * kW4A16GroupSize + half_g * kBlockK;
      const std::int64_t gr = m_base + load_r;
      const std::int64_t gc = k_base + load_c * 8;

      if constexpr (AAligned16) {
        if (gr < m && gc < in_features) {
          smem.a[load_r][load_c_swiz] = *reinterpret_cast<const uint4*>(x + gr * in_features + gc);
        } else {
          smem.a[load_r][load_c_swiz] = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        smem.a[load_r][load_c_swiz] = load_a_vec8_unaligned(x, gr, gc, m, in_features);
      }
      __syncthreads();

      std::uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
      ldmatrix_x4(a0, a1, a2, a3, ldm_addr);

      const std::int64_t kt = g * 8 + half_g * 4 + warp_id;
      const uint4 packed = qw_u4_base[kt * kWarpSize];
      const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

#pragma unroll
      for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
        __half2 h[4];
        dequant_w4a16_word_to_half2x4<HasZeroPoint>(words[sub_n], params[sub_n], h);
        const int j0 = sub_n * 2;
        const int j1 = sub_n * 2 + 1;
        mma_m16n8k16_f32_f16(acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3], a0, a1, a2, a3,
                             half2_as_u32(h[0]), half2_as_u32(h[1]), acc[j0][0], acc[j0][1],
                             acc[j0][2], acc[j0][3]);
        mma_m16n8k16_f32_f16(acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3], a0, a1, a2, a3,
                             half2_as_u32(h[2]), half2_as_u32(h[3]), acc[j1][0], acc[j1][1],
                             acc[j1][2], acc[j1][3]);
      }
      __syncthreads();
    }
  }

  const int col_local = lane * 2;
  const std::int64_t gc0 = nt * kW4A16TileN + col_local;
  const std::int64_t gc1 = gc0 + 1;
  const bool c0_valid = (gc0 < out_features);
  const bool c1_valid = (gc1 < out_features);
  const bool vec_store =
      c1_valid && ((out_features & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0u);
  const float b0 = (bias != nullptr && c0_valid) ? __half2float(__ldg(bias + gc0)) : 0.0f;
  const float b1 = (bias != nullptr && c1_valid) ? __half2float(__ldg(bias + gc1)) : 0.0f;

#pragma unroll
  for (int half_r = 0; half_r < 2; ++half_r) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 fv = (half_r == 0) ? make_float2(acc[j][0], acc[j][1])
                                      : make_float2(acc[j][2], acc[j][3]);
      *reinterpret_cast<float2*>(&smem.epi[warp_id][gid][j * 8 + 2 * tid]) = fv;
    }
    __syncthreads();

#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
      const int r8 = warp_id * 2 + ri;
      const std::int64_t gr = m_base + half_r * 8 + r8;
      if (gr < m && c0_valid) {
        const float2 v0 = *reinterpret_cast<const float2*>(&smem.epi[0][r8][col_local]);
        const float2 v1 = *reinterpret_cast<const float2*>(&smem.epi[1][r8][col_local]);
        const float2 v2 = *reinterpret_cast<const float2*>(&smem.epi[2][r8][col_local]);
        const float2 v3 = *reinterpret_cast<const float2*>(&smem.epi[3][r8][col_local]);
        const float s0 = (v0.x + v1.x) + (v2.x + v3.x) + b0;
        const float s1 = (v0.y + v1.y) + (v2.y + v3.y) + b1;
        const __half h0 = __float2half_rn(s0);
        if (vec_store) {
          *reinterpret_cast<__half2*>(out + gr * out_features + gc0) =
              __halves2half2(h0, __float2half_rn(s1));
        } else {
          out[gr * out_features + gc0] = h0;
          if (c1_valid) {
            out[gr * out_features + gc1] = __float2half_rn(s1);
          }
        }
      }
    }
    if (half_r == 0) {
      __syncthreads();
    }
  }
#else
  static_cast<void>(x);
  static_cast<void>(qweight);
  static_cast<void>(scales);
  static_cast<void>(zeros);
  static_cast<void>(bias);
  static_cast<void>(out);
  static_cast<void>(m);
  static_cast<void>(out_features);
  static_cast<void>(in_features);
  static_cast<void>(num_k_tiles);
  static_cast<void>(num_groups);
#endif
}

// ============================================================================
// v2 & v3: Unified Marlin-style 3-stage cp.async Tensor-Core GEMM template
//   - 3-stage cp.async.cg.shared.global software pipeline for BOTH A and B (2 full K-steps
//     of DRAM/L2 prefetch in flight with only 1 __syncthreads()/step).
//   - Zero-predicate unconditional B cp.async when kWarpsN == 1 (BN == 64).
//   - 4-warp (128-thread) high-amortization tile ladder:
//       * M <= 16:   BM=16,  BN=64,  BK=64 (WM=1, WN=1, WK=4, kWarpMTiles=1, 12 KiB SMEM)
//       * M <= 32:   BM=32,  BN=64,  BK=64 (WM=1, WN=1, WK=4, kWarpMTiles=2, 18 KiB SMEM)
//       * M <= 64+:  BM=64,  BN=64,  BK=64 (WM=1, WN=1, WK=4, kWarpMTiles=4, 30 KiB SMEM)
//       * M >= 64+:  BM=64,  BN=128, BK=32 (WM=1, WN=2, WK=2, kWarpMTiles=4, 18 KiB SMEM)
//       * M >= 128+: BM=128, BN=128, BK=32 (WM=2, WN=2, WK=1, kWarpMTiles=4, 30 KiB SMEM)
//   - kWarpMTiles == 4 amortizes W4A16 dequant 4x across 64 rows/warp (~5% dequant overhead),
//     matching cuBLAS FP16's 4-warp 128x128 register/TC profile with zero spills.
// ============================================================================

template <bool HasZeroPoint, bool AAligned16, int kBlockM, int kBlockN, int kBlockK, int kWarpsM,
          int kWarpsN, int kWarpsK, int kStages, bool SplitK, int kMinBlocksPerSm>
__global__ void __launch_bounds__(kWarpsM * kWarpsN * kWarpsK * kWarpSize, kMinBlocksPerSm)
    w4a16_gemm_marlin_kernel(const __half* __restrict__ x, const std::uint32_t* __restrict__ qweight,
                             const __half* __restrict__ scales,
                             const std::uint32_t* __restrict__ zeros,
                             const __half* __restrict__ bias, __half* __restrict__ out,
                             float* __restrict__ partials, std::int64_t m,
                             std::int64_t out_features, std::int64_t in_features,
                             std::int64_t num_n_tiles, std::int64_t num_k_tiles,
                             std::int64_t num_groups, int num_m_blocks, int num_n_blocks,
                             int groups_per_split, int group_rem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(kBlockM % (16 * kWarpsM) == 0);
  static_assert(kBlockN == kWarpsN * kW4A16TileN);
  static_assert(kBlockK == 32 || kBlockK == 64);
  static_assert(kBlockK % (kW4A16TileK * kWarpsK) == 0);
  static_assert(kStages >= 2);
  static_assert(8 % kWarpsK == 0);

  constexpr int kTotalWarps = kWarpsM * kWarpsN * kWarpsK;
  constexpr int kNumThreads = kTotalWarps * kWarpSize;
  constexpr int kWarpMTiles = kBlockM / (16 * kWarpsM);
  constexpr int kNTilesPerBlock = kWarpsN;
  constexpr int kKTilesPerBlock = kBlockK / kW4A16TileK;
  constexpr int kWarpKTiles = kKTilesPerBlock / kWarpsK;
  constexpr int kAVecCols = kBlockK / 8;
  constexpr int kNumAVecs = kBlockM * kAVecCols;
  constexpr int kNumBVecs = kNTilesPerBlock * kKTilesPerBlock * kWarpSize;
  constexpr int kStepsPerGroup = kW4A16GroupSize / kBlockK;  // 2 (BK=64) or 4 (BK=32)
  constexpr int kStepsPerGroupShift = (kBlockK == 64) ? 1 : 2;
  constexpr int kEpiStride = 72;
  constexpr int kGroupN = 4;
  // Hoist full 24-reg params array whenever register headroom guarantees zero spills.
  constexpr bool kHoistFullParams = (kWarpMTiles != 2);

  static_assert(kNumAVecs % kNumThreads == 0);
  static_assert(kNumBVecs % kNumThreads == 0);

  const int cta_id = static_cast<int>(blockIdx.x);
  const int split_id = SplitK ? static_cast<int>(blockIdx.y) : 0;

  int bm = 0;
  int bn = 0;
  if (num_m_blocks == 1) {
    bm = 0;
    bn = cta_id;
  } else {
    const int group_n = (num_n_blocks < kGroupN) ? num_n_blocks : kGroupN;
    const int blocks_per_group = num_m_blocks * group_n;
    const int group_id = cta_id / blocks_per_group;
    const int first_n = group_id * group_n;
    const int actual_group_n =
        (first_n + group_n <= num_n_blocks) ? group_n : (num_n_blocks - first_n);
    const int in_group = cta_id - group_id * blocks_per_group;
    bm = in_group / actual_group_n;
    bn = first_n + (in_group % actual_group_n);
  }

  const std::int64_t m_block_base = static_cast<std::int64_t>(bm) * kBlockM;
  const std::int64_t n_block_base_tile = static_cast<std::int64_t>(bn) * kNTilesPerBlock;

  // Host-precomputed Split-K group range (zero integer division on device -> STACK:0).
  const int g_start_i32 =
      SplitK ? (split_id * groups_per_split + ((split_id < group_rem) ? split_id : group_rem)) : 0;
  const int g_count_i32 =
      SplitK ? (groups_per_split + ((split_id < group_rem) ? 1 : 0)) : static_cast<int>(num_groups);
  const int step_start_i32 = g_start_i32 * kStepsPerGroup;
  const int total_steps_i32 = g_count_i32 * kStepsPerGroup;
  if (total_steps_i32 <= 0) {
    return;
  }

  const int tid_cta = static_cast<int>(threadIdx.x);
  const int warp_id = tid_cta >> 5;
  const int lane = tid_cta & (kWarpSize - 1);
  const int gid = lane >> 2;
  const int tid = lane & 3;

  const int wk = warp_id % kWarpsK;
  const int wn = (warp_id / kWarpsK) % kWarpsN;
  const int wm = warp_id / (kWarpsK * kWarpsN);

  const std::int64_t warp_nt = n_block_base_tile + wn;
  const bool warp_valid_n = (kWarpsN == 1) ? true : (warp_nt < num_n_tiles);
  const int warp_m_off = wm * (kWarpMTiles * 16);

  __shared__ union {
    struct {
      uint4 a[kStages][kBlockM][kAVecCols];
      uint4 b[kStages][kNTilesPerBlock][kKTilesPerBlock][kWarpSize];
    } pipe;
    float epi[kWarpsM][kWarpsN][kWarpsK][8][kEpiStride];
  } smem;

  float acc[kWarpMTiles][8][4];
#pragma unroll
  for (int mt = 0; mt < kWarpMTiles; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[mt][j][0] = 0.0f;
      acc[mt][j][1] = 0.0f;
      acc[mt][j][2] = 0.0f;
      acc[mt][j][3] = 0.0f;
    }
  }

  const uint4* qw_u4_all = reinterpret_cast<const uint4*>(qweight);
  const uint4* sc_u4_base =
      warp_valid_n
          ? (reinterpret_cast<const uint4*>(scales + warp_nt * num_groups * kW4A16ScalesPerTile) +
             gid)
          : nullptr;
  const std::uint32_t* zp_base =
      (HasZeroPoint && warp_valid_n)
          ? (zeros + warp_nt * num_groups * kW4A16ZeroWordsPerTile + gid)
          : nullptr;

  auto issue_stage_load = [&](int stage_idx, int k_step_global) {
    const std::int64_t k_base = static_cast<std::int64_t>(k_step_global) * kBlockK;
    const std::int64_t kt_base = static_cast<std::int64_t>(k_step_global) * kKTilesPerBlock;

    // 1. Load A[kBlockM, kBlockK] into XOR-swizzled SMEM.
    constexpr int kAIters = kNumAVecs / kNumThreads;
#pragma unroll
    for (int i = 0; i < kAIters; ++i) {
      const int idx = i * kNumThreads + tid_cta;
      const int r = idx / kAVecCols;
      const int c = idx % kAVecCols;
      const int c_swiz = swizzle_a_col<kBlockK>(r, c);
      const std::int64_t gr = m_block_base + r;
      const std::int64_t gc = k_base + c * 8;
      if constexpr (AAligned16) {
        const bool valid = (gr < m) && (gc < in_features);
        const void* src = valid ? static_cast<const void*>(x + gr * in_features + gc)
                                : static_cast<const void*>(x);
        cp_async_cg_16(smem_u32addr(&smem.pipe.a[stage_idx][r][c_swiz]), src, valid);
      } else {
        smem.pipe.a[stage_idx][r][c_swiz] = load_a_vec8_unaligned(x, gr, gc, m, in_features);
      }
    }

    // 2. Load B (qweight) into lane-coalesced SMEM (zero-predicate when kWarpsN == 1).
    constexpr int kBIters = kNumBVecs / kNumThreads;
#pragma unroll
    for (int i = 0; i < kBIters; ++i) {
      const int idx = i * kNumThreads + tid_cta;
      const int lane_b = idx & (kWarpSize - 1);
      const int tile_flat = idx >> 5;
      const int kt_sub = tile_flat % kKTilesPerBlock;
      const int n_sub = tile_flat / kKTilesPerBlock;
      const std::int64_t nt = n_block_base_tile + n_sub;
      if constexpr (kWarpsN == 1) {
        const void* src = static_cast<const void*>(
            qw_u4_all + (nt * num_k_tiles + kt_base + kt_sub) * static_cast<std::int64_t>(kWarpSize) +
            lane_b);
        cp_async_cg_16_uncond(smem_u32addr(&smem.pipe.b[stage_idx][0][kt_sub][lane_b]), src);
      } else {
        const bool valid_n = (nt < num_n_tiles);
        const void* src =
            valid_n
                ? static_cast<const void*>(qw_u4_all + (nt * num_k_tiles + kt_base + kt_sub) *
                                                           static_cast<std::int64_t>(kWarpSize) +
                                           lane_b)
                : static_cast<const void*>(qweight);
        cp_async_cg_16(smem_u32addr(&smem.pipe.b[stage_idx][n_sub][kt_sub][lane_b]), src, valid_n);
      }
    }
  };

  // Pipeline prologue: prefetch first `kStages - 1` steps with unconditional commit groups.
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < total_steps_i32) {
      issue_stage_load(s, step_start_i32 + s);
    }
    cp_async_commit();
  }

  uint4 s_vec = make_uint4(0u, 0u, 0u, 0u);
  std::uint32_t z_word = 0u;
  W4A16DequantPairParams params[kHoistFullParams ? 4 : 1];

  const int r_in_16 = lane & 15;
  const int col_half_lane = lane >> 4;

  int stage_read = 0;
  int stage_write = kStages - 1;

#pragma unroll 1
  for (int step = 0; step < total_steps_i32; ++step) {
    cp_async_wait_group<kStages - 2>();
    __syncthreads();

    if ((step & (kStepsPerGroup - 1)) == 0 && warp_valid_n) {
      const std::int64_t g =
          static_cast<std::int64_t>((step_start_i32 + step) >> kStepsPerGroupShift);
      s_vec = __ldg(sc_u4_base + g * 8);
      if constexpr (HasZeroPoint) {
        z_word = __ldg(zp_base + g * 8);
      }
      if constexpr (kHoistFullParams) {
        build_group_params_gemm<HasZeroPoint>(s_vec, z_word, params);
      }
    }

    const int next_step = step + (kStages - 1);
    if (next_step < total_steps_i32) {
      issue_stage_load(stage_write, step_start_i32 + next_step);
    }
    cp_async_commit();

    if (warp_valid_n) {
#pragma unroll
      for (int kt_local = 0; kt_local < kWarpKTiles; ++kt_local) {
        const int kt_sub = wk * kWarpKTiles + kt_local;
        const int c_vec = kt_sub * 2 + col_half_lane;

        std::uint32_t a_frag[kWarpMTiles][4];
#pragma unroll
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
          const int r = warp_m_off + mt * 16 + r_in_16;
          const int c_swiz = swizzle_a_col<kBlockK>(r, c_vec);
          ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                      smem_u32addr(&smem.pipe.a[stage_read][r][c_swiz]));
        }

        const uint4 packed = smem.pipe.b[stage_read][wn][kt_sub][lane];
        const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

#pragma unroll
        for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
          const W4A16DequantPairParams p_sub =
              kHoistFullParams ? params[kHoistFullParams ? sub_n : 0]
                               : make_sub_n_params<HasZeroPoint>(s_vec, z_word, sub_n);

          __half2 h[4];
          dequant_w4a16_word_to_half2x4<HasZeroPoint>(words[sub_n], p_sub, h);
          const std::uint32_t b0_0 = half2_as_u32(h[0]);
          const std::uint32_t b1_0 = half2_as_u32(h[1]);
          const std::uint32_t b0_1 = half2_as_u32(h[2]);
          const std::uint32_t b1_1 = half2_as_u32(h[3]);

          const int j0 = sub_n * 2;
          const int j1 = sub_n * 2 + 1;
#pragma unroll
          for (int mt = 0; mt < kWarpMTiles; ++mt) {
            mma_m16n8k16_f32_f16(acc[mt][j0][0], acc[mt][j0][1], acc[mt][j0][2], acc[mt][j0][3],
                                 a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3], b0_0,
                                 b1_0, acc[mt][j0][0], acc[mt][j0][1], acc[mt][j0][2],
                                 acc[mt][j0][3]);
            mma_m16n8k16_f32_f16(acc[mt][j1][0], acc[mt][j1][1], acc[mt][j1][2], acc[mt][j1][3],
                                 a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3], b0_1,
                                 b1_1, acc[mt][j1][0], acc[mt][j1][1], acc[mt][j1][2],
                                 acc[mt][j1][3]);
          }
        }
      }
    }

    stage_read = (stage_read + 1 == kStages) ? 0 : (stage_read + 1);
    stage_write = (stage_write + 1 == kStages) ? 0 : (stage_write + 1);
  }

  cp_async_wait_all();
  __syncthreads();

  constexpr int kRowsPerWarp = 8 / kWarpsK;
  const int col_local = lane * 2;
  const std::int64_t gc0 = warp_nt * kW4A16TileN + col_local;
  const std::int64_t gc1 = gc0 + 1;
  const bool c0_valid = warp_valid_n && (gc0 < out_features);
  const bool c1_valid = warp_valid_n && (gc1 < out_features);
  const bool vec_store_f16 = (!SplitK) && c1_valid && ((out_features & 1) == 0) &&
                             ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0u);
  float b0 = 0.0f;
  float b1 = 0.0f;
  if constexpr (!SplitK) {
    if (bias != nullptr) {
      if (c0_valid) {
        b0 = __half2float(__ldg(bias + gc0));
      }
      if (c1_valid) {
        b1 = __half2float(__ldg(bias + gc1));
      }
    }
  }

  float* split_partials_base =
      SplitK ? (partials + static_cast<std::int64_t>(blockIdx.y) * m * out_features) : nullptr;

#pragma unroll
  for (int mt = 0; mt < kWarpMTiles; ++mt) {
#pragma unroll
    for (int half_r = 0; half_r < 2; ++half_r) {
      if (warp_valid_n) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 fv = (half_r == 0) ? make_float2(acc[mt][j][0], acc[mt][j][1])
                                          : make_float2(acc[mt][j][2], acc[mt][j][3]);
          *reinterpret_cast<float2*>(&smem.epi[wm][wn][wk][gid][j * 8 + 2 * tid]) = fv;
        }
      }
      __syncthreads();

      if (c0_valid) {
#pragma unroll
        for (int ri = 0; ri < kRowsPerWarp; ++ri) {
          const int r8 = wk * kRowsPerWarp + ri;
          const std::int64_t gr = m_block_base + warp_m_off + mt * 16 + half_r * 8 + r8;
          if (gr < m) {
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int k_w = 0; k_w < kWarpsK; ++k_w) {
              const float2 fv =
                  *reinterpret_cast<const float2*>(&smem.epi[wm][wn][k_w][r8][col_local]);
              s0 += fv.x;
              s1 += fv.y;
            }
            if constexpr (SplitK) {
              float* dst_row = split_partials_base + gr * out_features;
              dst_row[gc0] = s0;
              if (c1_valid) {
                dst_row[gc1] = s1;
              }
            } else {
              const __half h0 = __float2half_rn(s0 + b0);
              if (vec_store_f16) {
                *reinterpret_cast<__half2*>(out + gr * out_features + gc0) =
                    __halves2half2(h0, __float2half_rn(s1 + b1));
              } else {
                out[gr * out_features + gc0] = h0;
                if (c1_valid) {
                  out[gr * out_features + gc1] = __float2half_rn(s1 + b1);
                }
              }
            }
          }
        }
      }
      if (mt + 1 < kWarpMTiles || half_r == 0) {
        __syncthreads();
      }
    }
  }
#else
  static_cast<void>(x);
  static_cast<void>(qweight);
  static_cast<void>(scales);
  static_cast<void>(zeros);
  static_cast<void>(bias);
  static_cast<void>(out);
  static_cast<void>(partials);
  static_cast<void>(m);
  static_cast<void>(out_features);
  static_cast<void>(in_features);
  static_cast<void>(num_n_tiles);
  static_cast<void>(num_k_tiles);
  static_cast<void>(num_groups);
  static_cast<void>(num_m_blocks);
  static_cast<void>(num_n_blocks);
  static_cast<void>(groups_per_split);
  static_cast<void>(group_rem);
#endif
}

// ============================================================================
// Turing SM 7.5 W4A16 Tensor-Core GEMM Ladder (D2.4: mma.m16n8k8 + manual reg-staged pipe)
//   - Compiles natively on SM 7.5 (`__CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800`), leaving
//     the Ada SM 8.9 cubin bit-for-bit untouched.
//   - Zero weight repacking / zero warp shuffles: each `baryte_w4a16_v1` word dequantizes
//     into `half2[4] = (b0_n0, b1_n0, b0_n1, b1_n1)` feeding two `m16n8k8` passes (`k=0..7`
//     and `k=8..15`) paired with one native Turing `ldmatrix.sync.aligned.m8n8.x4` load.
//   - Tuned for Turing's 1,024 threads/SM and 64 KiB SMEM (<= 20 KiB/CTA across all 5 tiles):
//       * `WM == 1` (`16x64x64`, `32x64x64`, `64x64x64`, `64x128x32`): 2-stage XOR-swizzled
//         SMEM + register-staged double buffering for `A`, plus 2-deep direct register prefetch
//         (`ld.global.cs.v4.u32`) for thread-private `B` (0 SMEM bytes & 0 STS/LDS for `B`).
//       * `WM == 2` (`128x128x32`): 2-stage register-staged SMEM double buffering for both
//         `A` (16 KiB) and shared `B` (4 KiB) -> 20 KiB union SMEM (2 CTAs/SM in 40 KiB <= 64 KiB).
// ============================================================================

template <int kBlockM, int kAVecCols, int kNTilesPerBlock, int kKTilesPerBlock, bool kStageBInSmem>
struct TuringPipeSmem {
  uint4 a[2][kBlockM][kAVecCols];
  uint4 b[2][kNTilesPerBlock][kKTilesPerBlock][kWarpSize];
};

template <int kBlockM, int kAVecCols, int kNTilesPerBlock, int kKTilesPerBlock>
struct TuringPipeSmem<kBlockM, kAVecCols, kNTilesPerBlock, kKTilesPerBlock, false> {
  uint4 a[2][kBlockM][kAVecCols];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800

template <bool AAligned16, int kBlockK, int kAVecCols, int kIterBegin, int kIterCount, int kNumThreads>
__device__ __forceinline__ void turing_load_a_slice_to_regs(const __half* __restrict__ x,
                                                            std::int64_t m_block_base,
                                                            std::int64_t m,
                                                            std::int64_t in_features, int tid_cta,
                                                            int k_step_global,
                                                            uint4 (&a_regs)[kIterCount]) {
  const std::int64_t k_base = static_cast<std::int64_t>(k_step_global) * kBlockK;
#pragma unroll
  for (int j = 0; j < kIterCount; ++j) {
    const int i = kIterBegin + j;
    const int idx = i * kNumThreads + tid_cta;
    const int r = idx / kAVecCols;
    const int c = idx % kAVecCols;
    const std::int64_t gr = m_block_base + r;
    const std::int64_t gc = k_base + c * 8;
    if constexpr (AAligned16) {
      if (gr < m && gc < in_features) {
        a_regs[j] = __ldg(reinterpret_cast<const uint4*>(x + gr * in_features + gc));
      } else {
        a_regs[j] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      a_regs[j] = load_a_vec8_unaligned(x, gr, gc, m, in_features);
    }
  }
}

template <int kBlockM, int kBlockK, int kAVecCols, int kIterBegin, int kIterCount, int kNumThreads>
__device__ __forceinline__ void turing_store_a_slice_to_smem_dyn(
    uint4 (&a_smem)[2][kBlockM][kAVecCols], int stage_idx, int tid_cta,
    const uint4 (&a_regs)[kIterCount]) {
#pragma unroll
  for (int j = 0; j < kIterCount; ++j) {
    const int i = kIterBegin + j;
    const int idx = i * kNumThreads + tid_cta;
    const int r = idx / kAVecCols;
    const int c = idx % kAVecCols;
    const int c_swiz = swizzle_a_col<kBlockK>(r, c);
    a_smem[stage_idx][r][c_swiz] = a_regs[j];
  }
}

template <bool HasZeroPoint, bool kHoistFullParams, int kBlockM, int kBlockK, int kWarpMTiles,
          int kAVecCols, int kNTilesPerBlock, int kKTilesPerBlock>
__device__ __forceinline__ void turing_compute_smem_kt(
    const uint4 (&a_smem)[2][kBlockM][kAVecCols],
    const uint4 (&b_smem)[2][kNTilesPerBlock][kKTilesPerBlock][kWarpSize], int stage_read,
    int kt_sub, int wn, int warp_m_off, int lane, uint4 s_vec, std::uint32_t z_word,
    const W4A16DequantPairParams (&params)[kHoistFullParams ? 4 : 1],
    float (&acc)[kWarpMTiles][8][4]) {
  const int r_in_16 = lane & 15;
  const int col_half_lane = lane >> 4;
  const int c_vec = kt_sub * 2 + col_half_lane;

  std::uint32_t a_frag[kWarpMTiles][4];
#pragma unroll
  for (int mt = 0; mt < kWarpMTiles; ++mt) {
    const int r = warp_m_off + mt * 16 + r_in_16;
    const int c_swiz = swizzle_a_col<kBlockK>(r, c_vec);
    ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                smem_u32addr(&a_smem[stage_read][r][c_swiz]));
  }

  const uint4 packed = b_smem[stage_read][wn][kt_sub][lane];
  const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

#pragma unroll
  for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
    const W4A16DequantPairParams p_sub =
        kHoistFullParams ? params[kHoistFullParams ? sub_n : 0]
                         : make_sub_n_params<HasZeroPoint>(s_vec, z_word, sub_n);
    __half2 h[4];
    dequant_w4a16_word_to_half2x4<HasZeroPoint>(words[sub_n], p_sub, h);
    const std::uint32_t b0_0 = half2_as_u32(h[0]);
    const std::uint32_t b1_0 = half2_as_u32(h[1]);
    const std::uint32_t b0_1 = half2_as_u32(h[2]);
    const std::uint32_t b1_1 = half2_as_u32(h[3]);

    const int j0 = sub_n * 2;
    const int j1 = sub_n * 2 + 1;
#pragma unroll
    for (int mt = 0; mt < kWarpMTiles; ++mt) {
      mma_m16n8k8_f32_f16(acc[mt][j0][0], acc[mt][j0][1], acc[mt][j0][2], acc[mt][j0][3],
                          a_frag[mt][0], a_frag[mt][1], b0_0, acc[mt][j0][0], acc[mt][j0][1],
                          acc[mt][j0][2], acc[mt][j0][3]);
      mma_m16n8k8_f32_f16(acc[mt][j1][0], acc[mt][j1][1], acc[mt][j1][2], acc[mt][j1][3],
                          a_frag[mt][0], a_frag[mt][1], b0_1, acc[mt][j1][0], acc[mt][j1][1],
                          acc[mt][j1][2], acc[mt][j1][3]);
    }
#pragma unroll
    for (int mt = 0; mt < kWarpMTiles; ++mt) {
      mma_m16n8k8_f32_f16(acc[mt][j0][0], acc[mt][j0][1], acc[mt][j0][2], acc[mt][j0][3],
                          a_frag[mt][2], a_frag[mt][3], b1_0, acc[mt][j0][0], acc[mt][j0][1],
                          acc[mt][j0][2], acc[mt][j0][3]);
      mma_m16n8k8_f32_f16(acc[mt][j1][0], acc[mt][j1][1], acc[mt][j1][2], acc[mt][j1][3],
                          a_frag[mt][2], a_frag[mt][3], b1_1, acc[mt][j1][0], acc[mt][j1][1],
                          acc[mt][j1][2], acc[mt][j1][3]);
    }
  }
}

template <bool AAligned16, int kBlockK, int kAVecCols, int kAIters, int kNumThreads>
__device__ __forceinline__ void turing_load_a_to_regs(const __half* __restrict__ x,
                                                      std::int64_t m_block_base, std::int64_t m,
                                                      std::int64_t in_features, int tid_cta,
                                                      int k_step_global, uint4 (&a_regs)[kAIters]) {
  const std::int64_t k_base = static_cast<std::int64_t>(k_step_global) * kBlockK;
  if constexpr (AAligned16) {
#pragma unroll
    for (int i = 0; i < kAIters; ++i) {
      const int idx = i * kNumThreads + tid_cta;
      const int r = idx / kAVecCols;
      const int c = idx % kAVecCols;
      const std::int64_t gr = m_block_base + r;
      const std::int64_t gc = k_base + c * 8;
      if (gr < m && gc < in_features) {
        a_regs[i] = __ldg(reinterpret_cast<const uint4*>(x + gr * in_features + gc));
      } else {
        a_regs[i] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < kAIters; ++i) {
      const int idx = i * kNumThreads + tid_cta;
      const int r = idx / kAVecCols;
      const int c = idx % kAVecCols;
      const std::int64_t gr = m_block_base + r;
      const std::int64_t gc = k_base + c * 8;
      a_regs[i] = load_a_vec8_unaligned(x, gr, gc, m, in_features);
    }
  }
}

template <int kBlockM, int kBlockK, int kAVecCols, int kAIters, int kNumThreads>
__device__ __forceinline__ void turing_store_a_to_smem_dyn(uint4 (&a_smem)[2][kBlockM][kAVecCols],
                                                           int stage_idx, int tid_cta,
                                                           const uint4 (&a_regs)[kAIters]) {
#pragma unroll
  for (int i = 0; i < kAIters; ++i) {
    const int idx = i * kNumThreads + tid_cta;
    const int r = idx / kAVecCols;
    const int c = idx % kAVecCols;
    const int c_swiz = swizzle_a_col<kBlockK>(r, c);
    a_smem[stage_idx][r][c_swiz] = a_regs[i];
  }
}

template <int kStage, int kBlockM, int kBlockK, int kAVecCols, int kAIters, int kNumThreads>
__device__ __forceinline__ void turing_store_a_to_smem(uint4 (&a_smem)[2][kBlockM][kAVecCols],
                                                       int tid_cta,
                                                       const uint4 (&a_regs)[kAIters]) {
  turing_store_a_to_smem_dyn<kBlockM, kBlockK, kAVecCols, kAIters, kNumThreads>(a_smem, kStage,
                                                                                tid_cta, a_regs);
}

template <int kNTilesPerBlock, int kKTilesPerBlock, int kBIters, int kNumThreads>
__device__ __forceinline__ void turing_store_b_to_smem_dyn(
    uint4 (&b_smem)[2][kNTilesPerBlock][kKTilesPerBlock][kWarpSize], int stage_idx, int tid_cta,
    const uint4 (&b_regs)[kBIters]) {
#pragma unroll
  for (int i = 0; i < kBIters; ++i) {
    const int idx = i * kNumThreads + tid_cta;
    const int lane_b = idx & (kWarpSize - 1);
    const int tile_flat = idx >> 5;
    const int kt_sub = tile_flat % kKTilesPerBlock;
    const int n_sub = tile_flat / kKTilesPerBlock;
    b_smem[stage_idx][n_sub][kt_sub][lane_b] = b_regs[i];
  }
}

template <int kWarpsN, int kKTilesPerBlock, int kBIters, int kNumThreads>
__device__ __forceinline__ void turing_load_b_to_regs(const uint4* __restrict__ qw_u4_all,
                                                      std::int64_t n_block_base_tile,
                                                      std::int64_t num_n_tiles,
                                                      std::int64_t num_k_tiles, int tid_cta,
                                                      int k_step_global, uint4 (&b_regs)[kBIters]) {
  const std::int64_t kt_base = static_cast<std::int64_t>(k_step_global) * kKTilesPerBlock;
#pragma unroll
  for (int i = 0; i < kBIters; ++i) {
    const int idx = i * kNumThreads + tid_cta;
    const int lane_b = idx & (kWarpSize - 1);
    const int tile_flat = idx >> 5;
    const int kt_sub = tile_flat % kKTilesPerBlock;
    const int n_sub = tile_flat / kKTilesPerBlock;
    const std::int64_t nt = n_block_base_tile + n_sub;
    if constexpr (kWarpsN == 1) {
      b_regs[i] = ld_global_cs_u4_turing(
          qw_u4_all + (nt * num_k_tiles + kt_base + kt_sub) * static_cast<std::int64_t>(kWarpSize) +
          lane_b);
    } else {
      if (nt < num_n_tiles) {
        b_regs[i] = ld_global_cs_u4_turing(
            qw_u4_all +
            (nt * num_k_tiles + kt_base + kt_sub) * static_cast<std::int64_t>(kWarpSize) + lane_b);
      } else {
        b_regs[i] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
}

template <int kStage, int kNTilesPerBlock, int kKTilesPerBlock, int kBIters, int kNumThreads>
__device__ __forceinline__ void turing_store_b_to_smem(
    uint4 (&b_smem)[2][kNTilesPerBlock][kKTilesPerBlock][kWarpSize], int tid_cta,
    const uint4 (&b_regs)[kBIters]) {
#pragma unroll
  for (int i = 0; i < kBIters; ++i) {
    const int idx = i * kNumThreads + tid_cta;
    const int lane_b = idx & (kWarpSize - 1);
    const int tile_flat = idx >> 5;
    const int kt_sub = tile_flat % kKTilesPerBlock;
    const int n_sub = tile_flat / kKTilesPerBlock;
    b_smem[kStage][n_sub][kt_sub][lane_b] = b_regs[i];
  }
}

template <int kKTilesPerBlock, int kWarpKTiles>
__device__ __forceinline__ void turing_load_b_direct_warp(const uint4* __restrict__ qw_u4_warp_base,
                                                          int wk, int k_step_global,
                                                          uint4 (&b_warp)[kWarpKTiles]) {
  const std::int64_t kt_base = static_cast<std::int64_t>(k_step_global) * kKTilesPerBlock;
#pragma unroll
  for (int kt_local = 0; kt_local < kWarpKTiles; ++kt_local) {
    const int kt_sub = wk * kWarpKTiles + kt_local;
    b_warp[kt_local] = ld_global_cs_u4_turing(
        qw_u4_warp_base + (kt_base + kt_sub) * static_cast<std::int64_t>(kWarpSize));
  }
}

template <bool HasZeroPoint, bool AAligned16, int kBlockM, int kBlockK, int kWarpsM, int kWarpsN,
          int kWarpsK, bool kStageBInSmem, bool kHoistFullParams, bool kPrefetchGroupMeta,
          int kStageRead, int kStageWrite, typename PipeSmemT>
__device__ __forceinline__ void turing_regpipe_step(
    int step_cur, int step_start_i32, int total_steps_i32, const __half* __restrict__ x,
    const uint4* __restrict__ qw_u4_all, const uint4* __restrict__ qw_u4_warp_base,
    const uint4* __restrict__ sc_u4_base, const std::uint32_t* __restrict__ zp_base,
    std::int64_t m_block_base, std::int64_t n_block_base_tile, std::int64_t m,
    std::int64_t in_features, std::int64_t num_n_tiles, std::int64_t num_k_tiles, int tid_cta,
    int lane, int wk, int wn, int warp_m_off, bool warp_valid_n, PipeSmemT& pipe_s,
    uint4 (&a_reg)[(kBlockM * (kBlockK / 8)) / (kWarpsM * kWarpsN * kWarpsK * kWarpSize)],
    uint4 (&b_smem_reg)[kStageBInSmem ? ((kWarpsN * (kBlockK / kW4A16TileK) * kWarpSize) /
                                         (kWarpsM * kWarpsN * kWarpsK * kWarpSize))
                                      : 1],
    uint4 (&b_slot_active)[kStageBInSmem ? 1 : ((kBlockK / kW4A16TileK) / kWarpsK)], uint4& s_vec,
    std::uint32_t& z_word, uint4& s_vec_next, std::uint32_t& z_word_next,
    W4A16DequantPairParams (&params)[kHoistFullParams ? 4 : 1],
    float (&acc)[kBlockM / (16 * kWarpsM)][8][4]) {
  constexpr int kNumThreads = kWarpsM * kWarpsN * kWarpsK * kWarpSize;
  constexpr int kWarpMTiles = kBlockM / (16 * kWarpsM);
  constexpr int kKTilesPerBlock = kBlockK / kW4A16TileK;
  constexpr int kWarpKTiles = kKTilesPerBlock / kWarpsK;
  constexpr int kAVecCols = kBlockK / 8;
  constexpr int kAIters = (kBlockM * kAVecCols) / kNumThreads;
  constexpr int kBIters = (kWarpsN * kKTilesPerBlock * kWarpSize) / kNumThreads;
  constexpr int kStepsPerGroup = kW4A16GroupSize / kBlockK;
  constexpr int kStepsPerGroupShift = (kBlockK == 64) ? 1 : 2;

  const int r_in_16 = lane & 15;
  const int col_half_lane = lane >> 4;

  // Group boundaries only align on even steps (`kStepsPerGroup` is 2 or 4).
  // Consume 1-group-ahead prefetched scales/zeros (zero DRAM stall) and prefetch g + 1.
  if constexpr (kStageRead == 0) {
    if ((step_cur & (kStepsPerGroup - 1)) == 0 && warp_valid_n) {
      if constexpr (kPrefetchGroupMeta) {
        s_vec = s_vec_next;
        if constexpr (HasZeroPoint) {
          z_word = z_word_next;
        }
        if constexpr (kHoistFullParams) {
          build_group_params_gemm<HasZeroPoint>(s_vec, z_word, params);
        }
        if (step_cur + kStepsPerGroup < total_steps_i32) {
          const std::int64_t g_next = static_cast<std::int64_t>(
              (step_start_i32 + step_cur + kStepsPerGroup) >> kStepsPerGroupShift);
          s_vec_next = __ldg(sc_u4_base + g_next * 8);
          if constexpr (HasZeroPoint) {
            z_word_next = __ldg(zp_base + g_next * 8);
          }
        }
      } else {
        const std::int64_t g =
            static_cast<std::int64_t>((step_start_i32 + step_cur) >> kStepsPerGroupShift);
        s_vec = __ldg(sc_u4_base + g * 8);
        if constexpr (HasZeroPoint) {
          z_word = __ldg(zp_base + g * 8);
        }
        if constexpr (kHoistFullParams) {
          build_group_params_gemm<HasZeroPoint>(s_vec, z_word, params);
        }
      }
    }
  }

  if (warp_valid_n) {
    uint4 b_cur[kStageBInSmem ? 1 : kWarpKTiles];
    if constexpr (!kStageBInSmem) {
#pragma unroll
      for (int kt_local = 0; kt_local < kWarpKTiles; ++kt_local) {
        b_cur[kt_local] = b_slot_active[kt_local];
      }
      if (step_cur + 2 < total_steps_i32) {
        turing_load_b_direct_warp<kKTilesPerBlock, kWarpKTiles>(
            qw_u4_warp_base, wk, step_start_i32 + step_cur + 2, b_slot_active);
      }
    }

#pragma unroll
    for (int kt_local = 0; kt_local < kWarpKTiles; ++kt_local) {
      const int kt_sub = wk * kWarpKTiles + kt_local;
      const int c_vec = kt_sub * 2 + col_half_lane;

      std::uint32_t a_frag[kWarpMTiles][4];
#pragma unroll
      for (int mt = 0; mt < kWarpMTiles; ++mt) {
        const int r = warp_m_off + mt * 16 + r_in_16;
        const int c_swiz = swizzle_a_col<kBlockK>(r, c_vec);
        ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                    smem_u32addr(&pipe_s.a[kStageRead][r][c_swiz]));
      }

      uint4 packed{};
      if constexpr (kStageBInSmem) {
        packed = pipe_s.b[kStageRead][wn][kt_sub][lane];
      } else {
        packed = b_cur[kt_local];
      }
      const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

#pragma unroll
      for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
        const W4A16DequantPairParams p_sub =
            kHoistFullParams ? params[kHoistFullParams ? sub_n : 0]
                             : make_sub_n_params<HasZeroPoint>(s_vec, z_word, sub_n);

        __half2 h[4];
        dequant_w4a16_word_to_half2x4<HasZeroPoint>(words[sub_n], p_sub, h);
        const std::uint32_t b0_0 = half2_as_u32(h[0]);
        const std::uint32_t b1_0 = half2_as_u32(h[1]);
        const std::uint32_t b0_1 = half2_as_u32(h[2]);
        const std::uint32_t b1_1 = half2_as_u32(h[3]);

        const int j0 = sub_n * 2;
        const int j1 = sub_n * 2 + 1;
        // Issue k = 0..7 across all mt before k = 8..15 to hide Turing HMMA latency.
#pragma unroll
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
          mma_m16n8k8_f32_f16(acc[mt][j0][0], acc[mt][j0][1], acc[mt][j0][2], acc[mt][j0][3],
                              a_frag[mt][0], a_frag[mt][1], b0_0, acc[mt][j0][0], acc[mt][j0][1],
                              acc[mt][j0][2], acc[mt][j0][3]);
          mma_m16n8k8_f32_f16(acc[mt][j1][0], acc[mt][j1][1], acc[mt][j1][2], acc[mt][j1][3],
                              a_frag[mt][0], a_frag[mt][1], b0_1, acc[mt][j1][0], acc[mt][j1][1],
                              acc[mt][j1][2], acc[mt][j1][3]);
        }
#pragma unroll
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
          mma_m16n8k8_f32_f16(acc[mt][j0][0], acc[mt][j0][1], acc[mt][j0][2], acc[mt][j0][3],
                              a_frag[mt][2], a_frag[mt][3], b1_0, acc[mt][j0][0], acc[mt][j0][1],
                              acc[mt][j0][2], acc[mt][j0][3]);
          mma_m16n8k8_f32_f16(acc[mt][j1][0], acc[mt][j1][1], acc[mt][j1][2], acc[mt][j1][3],
                              a_frag[mt][2], a_frag[mt][3], b1_1, acc[mt][j1][0], acc[mt][j1][1],
                              acc[mt][j1][2], acc[mt][j1][3]);
        }
      }
    }
  }

  if (step_cur + 1 < total_steps_i32) {
    turing_store_a_to_smem<kStageWrite, kBlockM, kBlockK, kAVecCols, kAIters, kNumThreads>(
        pipe_s.a, tid_cta, a_reg);
    if constexpr (kStageBInSmem) {
      turing_store_b_to_smem<kStageWrite, kWarpsN, kKTilesPerBlock, kBIters, kNumThreads>(
          pipe_s.b, tid_cta, b_smem_reg);
    }
    __syncthreads();
    if (step_cur + 2 < total_steps_i32) {
      turing_load_a_to_regs<AAligned16, kBlockK, kAVecCols, kAIters, kNumThreads>(
          x, m_block_base, m, in_features, tid_cta, step_start_i32 + step_cur + 2, a_reg);
      if constexpr (kStageBInSmem) {
        turing_load_b_to_regs<kWarpsN, kKTilesPerBlock, kBIters, kNumThreads>(
            qw_u4_all, n_block_base_tile, num_n_tiles, num_k_tiles, tid_cta,
            step_start_i32 + step_cur + 2, b_smem_reg);
      }
    }
  }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800

template <bool HasZeroPoint>
__global__ void w4a16_gemm_turing_v0_kernel(const __half* __restrict__ x,
                                            const std::uint32_t* __restrict__ qweight,
                                            const __half* __restrict__ scales,
                                            const std::uint32_t* __restrict__ zeros,
                                            const __half* __restrict__ bias,
                                            __half* __restrict__ out, std::int64_t m,
                                            std::int64_t out_features, std::int64_t in_features,
                                            std::int64_t num_k_tiles, std::int64_t num_groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
  const std::int64_t nt = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t m_base = static_cast<std::int64_t>(blockIdx.y) * 16;
  const int lane = static_cast<int>(threadIdx.x);
  const int gid = lane >> 2;
  const int tid = lane & 3;

  __shared__ __half smem_a[16][16];

  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc[j][0] = 0.0f;
    acc[j][1] = 0.0f;
    acc[j][2] = 0.0f;
    acc[j][3] = 0.0f;
  }

  const std::int64_t nt_qw_base =
      nt * num_k_tiles * static_cast<std::int64_t>(kW4A16WordsPerTile) +
      static_cast<std::int64_t>(lane * kW4A16SubTilesPerTile);
  const std::int64_t nt_sc_base =
      nt * num_groups * static_cast<std::int64_t>(kW4A16ScalesPerTile) +
      static_cast<std::int64_t>(gid * 8);
  const std::int64_t nt_zp_base =
      nt * num_groups * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile) +
      static_cast<std::int64_t>(gid);

  for (std::int64_t kt = 0; kt < num_k_tiles; ++kt) {
    const std::int64_t k_base = kt * kW4A16TileK;
    const std::int64_t g = kt >> 3;

#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int flat = lane * 8 + e;
      const int r = flat >> 4;
      const int c = flat & 15;
      const std::int64_t gr = m_base + r;
      const std::int64_t gc = k_base + c;
      smem_a[r][c] = (gr < m && gc < in_features) ? x[gr * in_features + gc] : __float2half(0.0f);
    }
    __syncwarp();

    const std::uint32_t a0 = pack_halves_u32(smem_a[gid][2 * tid], smem_a[gid][2 * tid + 1]);
    const std::uint32_t a1 =
        pack_halves_u32(smem_a[gid + 8][2 * tid], smem_a[gid + 8][2 * tid + 1]);
    const std::uint32_t a2 =
        pack_halves_u32(smem_a[gid][2 * tid + 8], smem_a[gid][2 * tid + 9]);
    const std::uint32_t a3 =
        pack_halves_u32(smem_a[gid + 8][2 * tid + 8], smem_a[gid + 8][2 * tid + 9]);

    const std::uint32_t* qw_ptr =
        qweight + nt_qw_base + kt * static_cast<std::int64_t>(kW4A16WordsPerTile);
    const __half* sc_ptr =
        scales + nt_sc_base + g * static_cast<std::int64_t>(kW4A16ScalesPerTile);
    const std::uint32_t z_word =
        HasZeroPoint ? zeros[nt_zp_base + g * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile)]
                     : 0u;

#pragma unroll
    for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
      const std::uint32_t word = qw_ptr[sub_n];
      const __half2 sc_pair = __halves2half2(sc_ptr[sub_n * 2], sc_ptr[sub_n * 2 + 1]);
      const std::uint32_t zp0 =
          HasZeroPoint ? ((z_word >> (sub_n * 8)) & 0xFu) : kW4A16SymZeroPoint;
      const std::uint32_t zp1 =
          HasZeroPoint ? ((z_word >> (sub_n * 8 + 4)) & 0xFu) : kW4A16SymZeroPoint;
      const W4A16DequantPairParams p =
          make_w4a16_dequant_pair_params<HasZeroPoint>(sc_pair, zp0, zp1);

      __half2 h[4];
      dequant_w4a16_word_to_half2x4<HasZeroPoint>(word, p, h);

      const int j0 = sub_n * 2;
      const int j1 = sub_n * 2 + 1;
      mma_m16n8k8_f32_f16(acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3], a0, a1,
                          half2_as_u32(h[0]), acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3]);
      mma_m16n8k8_f32_f16(acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3], a0, a1,
                          half2_as_u32(h[2]), acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3]);
      mma_m16n8k8_f32_f16(acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3], a2, a3,
                          half2_as_u32(h[1]), acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3]);
      mma_m16n8k8_f32_f16(acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3], a2, a3,
                          half2_as_u32(h[3]), acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3]);
    }
    __syncwarp();
  }

  const std::int64_t n_tile_base = nt * kW4A16TileN;
  const std::int64_t r0 = m_base + gid;
  const std::int64_t r1 = m_base + gid + 8;

#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const std::int64_t c0 = n_tile_base + j * 8 + 2 * tid;
    const std::int64_t c1 = c0 + 1;
    const float b0 = (bias != nullptr && c0 < out_features) ? __half2float(__ldg(bias + c0)) : 0.0f;
    const float b1 = (bias != nullptr && c1 < out_features) ? __half2float(__ldg(bias + c1)) : 0.0f;

    if (r0 < m) {
      if (c0 < out_features) {
        out[r0 * out_features + c0] = __float2half_rn(acc[j][0] + b0);
      }
      if (c1 < out_features) {
        out[r0 * out_features + c1] = __float2half_rn(acc[j][1] + b1);
      }
    }
    if (r1 < m) {
      if (c0 < out_features) {
        out[r1 * out_features + c0] = __float2half_rn(acc[j][2] + b0);
      }
      if (c1 < out_features) {
        out[r1 * out_features + c1] = __float2half_rn(acc[j][3] + b1);
      }
    }
  }
#else
  static_cast<void>(x);
  static_cast<void>(qweight);
  static_cast<void>(scales);
  static_cast<void>(zeros);
  static_cast<void>(bias);
  static_cast<void>(out);
  static_cast<void>(m);
  static_cast<void>(out_features);
  static_cast<void>(in_features);
  static_cast<void>(num_k_tiles);
  static_cast<void>(num_groups);
#endif
}

template <bool HasZeroPoint, bool AAligned16>
__global__ void __launch_bounds__(128, 4)
    w4a16_gemm_turing_v1_kernel(const __half* __restrict__ x,
                                const std::uint32_t* __restrict__ qweight,
                                const __half* __restrict__ scales,
                                const std::uint32_t* __restrict__ zeros,
                                const __half* __restrict__ bias, __half* __restrict__ out,
                                std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                                std::int64_t num_k_tiles, std::int64_t num_groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
  constexpr int kBlockK = 64;
  constexpr int kWarpsK = 4;
  constexpr int kEpiStride = 72;

  const std::int64_t nt = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t m_base = static_cast<std::int64_t>(blockIdx.y) * 16;
  const int tid_cta = static_cast<int>(threadIdx.x);
  const int warp_id = tid_cta >> 5;
  const int lane = tid_cta & (kWarpSize - 1);
  const int gid = lane >> 2;
  const int tid = lane & 3;

  __shared__ union {
    uint4 a[16][8];                     // 2,048 B
    float epi[kWarpsK][8][kEpiStride];  // 9,216 B
  } smem;

  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc[j][0] = 0.0f;
    acc[j][1] = 0.0f;
    acc[j][2] = 0.0f;
    acc[j][3] = 0.0f;
  }

  const uint4* qw_u4_base =
      reinterpret_cast<const uint4*>(qweight + nt * num_k_tiles * kW4A16WordsPerTile) + lane;
  const uint4* sc_u4_base =
      reinterpret_cast<const uint4*>(scales + nt * num_groups * kW4A16ScalesPerTile) + gid;
  const std::uint32_t* zp_base =
      HasZeroPoint ? (zeros + nt * num_groups * kW4A16ZeroWordsPerTile + gid) : nullptr;

  const int load_r = tid_cta >> 3;
  const int load_c = tid_cta & 7;
  const int load_c_swiz = swizzle_a_col<kBlockK>(load_r, load_c);

  const int ldm_r = lane & 15;
  const int ldm_c = warp_id * 2 + (lane >> 4);
  const int ldm_c_swiz = swizzle_a_col<kBlockK>(ldm_r, ldm_c);
  const std::uint32_t ldm_addr = smem_u32addr(&smem.a[ldm_r][ldm_c_swiz]);

#pragma unroll 1
  for (std::int64_t g = 0; g < num_groups; ++g) {
    const uint4 s_vec = __ldg(sc_u4_base + g * 8);
    const std::uint32_t z_word = HasZeroPoint ? __ldg(zp_base + g * 8) : 0u;
    W4A16DequantPairParams params[4];
    build_group_params_gemm<HasZeroPoint>(s_vec, z_word, params);

#pragma unroll
    for (int half_g = 0; half_g < 2; ++half_g) {
      const std::int64_t k_base = g * kW4A16GroupSize + half_g * kBlockK;
      const std::int64_t gr = m_base + load_r;
      const std::int64_t gc = k_base + load_c * 8;

      if constexpr (AAligned16) {
        if (gr < m && gc < in_features) {
          smem.a[load_r][load_c_swiz] = __ldg(reinterpret_cast<const uint4*>(x + gr * in_features + gc));
        } else {
          smem.a[load_r][load_c_swiz] = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        smem.a[load_r][load_c_swiz] = load_a_vec8_unaligned(x, gr, gc, m, in_features);
      }
      __syncthreads();

      std::uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
      ldmatrix_x4(a0, a1, a2, a3, ldm_addr);

      const std::int64_t kt = g * 8 + half_g * 4 + warp_id;
      const uint4 packed = ld_global_cs_u4_turing(qw_u4_base + kt * kWarpSize);
      const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

#pragma unroll
      for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
        __half2 h[4];
        dequant_w4a16_word_to_half2x4<HasZeroPoint>(words[sub_n], params[sub_n], h);
        const int j0 = sub_n * 2;
        const int j1 = sub_n * 2 + 1;
        mma_m16n8k8_f32_f16(acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3], a0, a1,
                            half2_as_u32(h[0]), acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3]);
        mma_m16n8k8_f32_f16(acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3], a0, a1,
                            half2_as_u32(h[2]), acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3]);
        mma_m16n8k8_f32_f16(acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3], a2, a3,
                            half2_as_u32(h[1]), acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3]);
        mma_m16n8k8_f32_f16(acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3], a2, a3,
                            half2_as_u32(h[3]), acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3]);
      }
      __syncthreads();
    }
  }

  const int col_local = lane * 2;
  const std::int64_t gc0 = nt * kW4A16TileN + col_local;
  const std::int64_t gc1 = gc0 + 1;
  const bool c0_valid = (gc0 < out_features);
  const bool c1_valid = (gc1 < out_features);
  const bool vec_store =
      c1_valid && ((out_features & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0u);
  const float b0 = (bias != nullptr && c0_valid) ? __half2float(__ldg(bias + gc0)) : 0.0f;
  const float b1 = (bias != nullptr && c1_valid) ? __half2float(__ldg(bias + gc1)) : 0.0f;

#pragma unroll
  for (int half_r = 0; half_r < 2; ++half_r) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 fv = (half_r == 0) ? make_float2(acc[j][0], acc[j][1])
                                      : make_float2(acc[j][2], acc[j][3]);
      *reinterpret_cast<float2*>(&smem.epi[warp_id][gid][j * 8 + 2 * tid]) = fv;
    }
    __syncthreads();

#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
      const int r8 = warp_id * 2 + ri;
      const std::int64_t gr = m_base + half_r * 8 + r8;
      if (gr < m && c0_valid) {
        const float2 v0 = *reinterpret_cast<const float2*>(&smem.epi[0][r8][col_local]);
        const float2 v1 = *reinterpret_cast<const float2*>(&smem.epi[1][r8][col_local]);
        const float2 v2 = *reinterpret_cast<const float2*>(&smem.epi[2][r8][col_local]);
        const float2 v3 = *reinterpret_cast<const float2*>(&smem.epi[3][r8][col_local]);
        const float s0 = (v0.x + v1.x) + (v2.x + v3.x) + b0;
        const float s1 = (v0.y + v1.y) + (v2.y + v3.y) + b1;
        const __half h0 = __float2half_rn(s0);
        if (vec_store) {
          *reinterpret_cast<__half2*>(out + gr * out_features + gc0) =
              __halves2half2(h0, __float2half_rn(s1));
        } else {
          out[gr * out_features + gc0] = h0;
          if (c1_valid) {
            out[gr * out_features + gc1] = __float2half_rn(s1);
          }
        }
      }
    }
    if (half_r == 0) {
      __syncthreads();
    }
  }
#else
  static_cast<void>(x);
  static_cast<void>(qweight);
  static_cast<void>(scales);
  static_cast<void>(zeros);
  static_cast<void>(bias);
  static_cast<void>(out);
  static_cast<void>(m);
  static_cast<void>(out_features);
  static_cast<void>(in_features);
  static_cast<void>(num_k_tiles);
  static_cast<void>(num_groups);
#endif
}

template <bool HasZeroPoint, bool AAligned16, int kBlockM, int kBlockN, int kBlockK, int kWarpsM,
          int kWarpsN, int kWarpsK, bool SplitK, int kMinBlocksPerSm>
__global__ void __launch_bounds__(kWarpsM * kWarpsN * kWarpsK * kWarpSize, kMinBlocksPerSm)
    w4a16_gemm_turing_regpipe_kernel(const __half* __restrict__ x,
                                     const std::uint32_t* __restrict__ qweight,
                                     const __half* __restrict__ scales,
                                     const std::uint32_t* __restrict__ zeros,
                                     const __half* __restrict__ bias, __half* __restrict__ out,
                                     float* __restrict__ partials, std::int64_t m,
                                     std::int64_t out_features, std::int64_t in_features,
                                     std::int64_t num_n_tiles, std::int64_t num_k_tiles,
                                     std::int64_t num_groups, int num_m_blocks, int num_n_blocks,
                                     int groups_per_split, int group_rem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
  static_assert(kBlockM % (16 * kWarpsM) == 0);
  static_assert(kBlockN == kWarpsN * kW4A16TileN);
  static_assert(kBlockK == 32 || kBlockK == 64);
  static_assert(kBlockK % (kW4A16TileK * kWarpsK) == 0);
  static_assert(8 % kWarpsK == 0);

  constexpr int kTotalWarps = kWarpsM * kWarpsN * kWarpsK;
  constexpr int kNumThreads = kTotalWarps * kWarpSize;
  constexpr int kWarpMTiles = kBlockM / (16 * kWarpsM);
  constexpr int kNTilesPerBlock = kWarpsN;
  constexpr int kKTilesPerBlock = kBlockK / kW4A16TileK;
  constexpr int kWarpKTiles = kKTilesPerBlock / kWarpsK;
  constexpr int kAVecCols = kBlockK / 8;
  constexpr int kNumAVecs = kBlockM * kAVecCols;
  constexpr int kNumBVecs = kNTilesPerBlock * kKTilesPerBlock * kWarpSize;
  constexpr int kAIters = kNumAVecs / kNumThreads;
  constexpr int kBIters = kNumBVecs / kNumThreads;
  constexpr int kStepsPerGroup = kW4A16GroupSize / kBlockK;  // 2 (BK=64) or 4 (BK=32)
  constexpr int kStepsPerGroupShift = (kBlockK == 64) ? 1 : 2;
  constexpr int kEpiStride = 72;
  constexpr int kGroupN = 4;
  constexpr bool kStageBInSmem = (kWarpsM > 1);
  // Hoist SYM scale pairs on compute-bound tiles (kWarpMTiles > 1), while keeping BM=16
  // under Turing's 96-reg (5 CTA/SM = 62.5% occ) cliff for maximum GDDR6 latency hiding.
  constexpr bool kHoistFullParams = (!HasZeroPoint) && (kWarpMTiles > 1);
  // 1-group-ahead scale/zero prefetch eliminates serialized per-group scale stalls on SM 7.5.
  constexpr bool kPrefetchGroupMeta = !(HasZeroPoint && kBlockM == 64 && kBlockN == 64);
  static_cast<void>(kStepsPerGroupShift);

  static_assert(kNumAVecs % kNumThreads == 0);
  static_assert(kNumBVecs % kNumThreads == 0);

  const int cta_id = static_cast<int>(blockIdx.x);
  const int split_id = SplitK ? static_cast<int>(blockIdx.y) : 0;

  int bm = 0;
  int bn = 0;
  if (num_m_blocks == 1) {
    bm = 0;
    bn = cta_id;
  } else {
    const int group_n = (num_n_blocks < kGroupN) ? num_n_blocks : kGroupN;
    const int blocks_per_group = num_m_blocks * group_n;
    const int group_id = cta_id / blocks_per_group;
    const int first_n = group_id * group_n;
    const int actual_group_n =
        (first_n + group_n <= num_n_blocks) ? group_n : (num_n_blocks - first_n);
    const int in_group = cta_id - group_id * blocks_per_group;
    bm = in_group / actual_group_n;
    bn = first_n + (in_group % actual_group_n);
  }

  const std::int64_t m_block_base = static_cast<std::int64_t>(bm) * kBlockM;
  const std::int64_t n_block_base_tile = static_cast<std::int64_t>(bn) * kNTilesPerBlock;

  const int g_start_i32 =
      SplitK ? (split_id * groups_per_split + ((split_id < group_rem) ? split_id : group_rem)) : 0;
  const int g_count_i32 =
      SplitK ? (groups_per_split + ((split_id < group_rem) ? 1 : 0)) : static_cast<int>(num_groups);
  const int step_start_i32 = g_start_i32 * kStepsPerGroup;
  const int total_steps_i32 = g_count_i32 * kStepsPerGroup;
  if (total_steps_i32 <= 0) {
    return;
  }

  const int tid_cta = static_cast<int>(threadIdx.x);
  const int warp_id = tid_cta >> 5;
  const int lane = tid_cta & (kWarpSize - 1);
  const int gid = lane >> 2;
  const int tid = lane & 3;

  const int wk = warp_id % kWarpsK;
  const int wn = (warp_id / kWarpsK) % kWarpsN;
  const int wm = warp_id / (kWarpsK * kWarpsN);

  const std::int64_t warp_nt = n_block_base_tile + wn;
  const bool warp_valid_n = (kWarpsN == 1) ? true : (warp_nt < num_n_tiles);
  const int warp_m_off = wm * (kWarpMTiles * 16);

  __shared__ union {
    TuringPipeSmem<kBlockM, kAVecCols, kNTilesPerBlock, kKTilesPerBlock, kStageBInSmem> pipe;
    float epi[kWarpsM][kWarpsN][kWarpsK][8][kEpiStride];
  } smem;

  float acc[kWarpMTiles][8][4];
#pragma unroll
  for (int mt = 0; mt < kWarpMTiles; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[mt][j][0] = 0.0f;
      acc[mt][j][1] = 0.0f;
      acc[mt][j][2] = 0.0f;
      acc[mt][j][3] = 0.0f;
    }
  }

  const uint4* qw_u4_all = reinterpret_cast<const uint4*>(qweight);
  const uint4* qw_u4_warp_base =
      (!kStageBInSmem && warp_valid_n)
          ? (qw_u4_all + warp_nt * num_k_tiles * static_cast<std::int64_t>(kWarpSize) + lane)
          : nullptr;
  const uint4* sc_u4_base =
      warp_valid_n
          ? (reinterpret_cast<const uint4*>(scales + warp_nt * num_groups * kW4A16ScalesPerTile) +
             gid)
          : nullptr;
  const std::uint32_t* zp_base =
      (HasZeroPoint && warp_valid_n)
          ? (zeros + warp_nt * num_groups * kW4A16ZeroWordsPerTile + gid)
          : nullptr;

  uint4 s_vec = make_uint4(0u, 0u, 0u, 0u);
  std::uint32_t z_word = 0u;
  uint4 s_vec_next = make_uint4(0u, 0u, 0u, 0u);
  std::uint32_t z_word_next = 0u;
  W4A16DequantPairParams params[kHoistFullParams ? 4 : 1];

  // Issue group 0 scales/zeros before prologue A/B SMEM commit + __syncthreads() so group 0
  // metadata is already resident in registers with zero stall when step 0 begins.
  if constexpr (kPrefetchGroupMeta) {
    if (warp_valid_n) {
      s_vec_next = __ldg(sc_u4_base + static_cast<std::int64_t>(g_start_i32) * 8);
      if constexpr (HasZeroPoint) {
        z_word_next = __ldg(zp_base + static_cast<std::int64_t>(g_start_i32) * 8);
      }
    }
  }

  if constexpr (kStageBInSmem) {
    // Half-split A register-staged double buffering (kWarpKTiles == 2, kAIters == 4 -> only 8 regs
    // live for A prefetch at any point, overlapped with 64 HMMA.1688 per half): STACK:0, LOCAL:0.
    static_assert(kWarpKTiles == 2 && (kAIters % 2 == 0));
    constexpr int kAHalfIters = kAIters / 2;
    uint4 a_half_reg[kAHalfIters];
    uint4 b_smem_reg[kBIters];

    turing_load_a_slice_to_regs<AAligned16, kBlockK, kAVecCols, 0, kAHalfIters, kNumThreads>(
        x, m_block_base, m, in_features, tid_cta, step_start_i32, a_half_reg);
    turing_load_b_to_regs<kWarpsN, kKTilesPerBlock, kBIters, kNumThreads>(
        qw_u4_all, n_block_base_tile, num_n_tiles, num_k_tiles, tid_cta, step_start_i32,
        b_smem_reg);
    turing_store_a_slice_to_smem_dyn<kBlockM, kBlockK, kAVecCols, 0, kAHalfIters, kNumThreads>(
        smem.pipe.a, 0, tid_cta, a_half_reg);
    turing_store_b_to_smem_dyn<kNTilesPerBlock, kKTilesPerBlock, kBIters, kNumThreads>(
        smem.pipe.b, 0, tid_cta, b_smem_reg);
    turing_load_a_slice_to_regs<AAligned16, kBlockK, kAVecCols, kAHalfIters, kAHalfIters,
                                kNumThreads>(x, m_block_base, m, in_features, tid_cta,
                                             step_start_i32, a_half_reg);
    turing_store_a_slice_to_smem_dyn<kBlockM, kBlockK, kAVecCols, kAHalfIters, kAHalfIters,
                                     kNumThreads>(smem.pipe.a, 0, tid_cta, a_half_reg);
    __syncthreads();

    if (1 < total_steps_i32) {
      turing_load_a_slice_to_regs<AAligned16, kBlockK, kAVecCols, 0, kAHalfIters, kNumThreads>(
          x, m_block_base, m, in_features, tid_cta, step_start_i32 + 1, a_half_reg);
      turing_load_b_to_regs<kWarpsN, kKTilesPerBlock, kBIters, kNumThreads>(
          qw_u4_all, n_block_base_tile, num_n_tiles, num_k_tiles, tid_cta, step_start_i32 + 1,
          b_smem_reg);
    }

    int stage_read = 0;
    int stage_write = 1;
#pragma unroll 1
    for (int step = 0; step < total_steps_i32; ++step) {
      if ((step & (kStepsPerGroup - 1)) == 0 && warp_valid_n) {
        if constexpr (kPrefetchGroupMeta) {
          s_vec = s_vec_next;
          if constexpr (HasZeroPoint) {
            z_word = z_word_next;
          }
          if constexpr (kHoistFullParams) {
            build_group_params_gemm<HasZeroPoint>(s_vec, z_word, params);
          }
          if (step + kStepsPerGroup < total_steps_i32) {
            const std::int64_t g_next = static_cast<std::int64_t>(
                (step_start_i32 + step + kStepsPerGroup) >> kStepsPerGroupShift);
            s_vec_next = __ldg(sc_u4_base + g_next * 8);
            if constexpr (HasZeroPoint) {
              z_word_next = __ldg(zp_base + g_next * 8);
            }
          }
        } else {
          const std::int64_t g =
              static_cast<std::int64_t>((step_start_i32 + step) >> kStepsPerGroupShift);
          s_vec = __ldg(sc_u4_base + g * 8);
          if constexpr (HasZeroPoint) {
            z_word = __ldg(zp_base + g * 8);
          }
          if constexpr (kHoistFullParams) {
            build_group_params_gemm<HasZeroPoint>(s_vec, z_word, params);
          }
        }
      }

      if (warp_valid_n) {
        turing_compute_smem_kt<HasZeroPoint, kHoistFullParams, kBlockM, kBlockK, kWarpMTiles,
                               kAVecCols, kNTilesPerBlock, kKTilesPerBlock>(
            smem.pipe.a, smem.pipe.b, stage_read, wk * 2, wn, warp_m_off, lane, s_vec, z_word,
            params, acc);
      }

      if (step + 1 < total_steps_i32) {
        turing_store_a_slice_to_smem_dyn<kBlockM, kBlockK, kAVecCols, 0, kAHalfIters, kNumThreads>(
            smem.pipe.a, stage_write, tid_cta, a_half_reg);
        turing_store_b_to_smem_dyn<kNTilesPerBlock, kKTilesPerBlock, kBIters, kNumThreads>(
            smem.pipe.b, stage_write, tid_cta, b_smem_reg);
        turing_load_a_slice_to_regs<AAligned16, kBlockK, kAVecCols, kAHalfIters, kAHalfIters,
                                    kNumThreads>(x, m_block_base, m, in_features, tid_cta,
                                                 step_start_i32 + step + 1, a_half_reg);
      }

      if (warp_valid_n) {
        turing_compute_smem_kt<HasZeroPoint, kHoistFullParams, kBlockM, kBlockK, kWarpMTiles,
                               kAVecCols, kNTilesPerBlock, kKTilesPerBlock>(
            smem.pipe.a, smem.pipe.b, stage_read, wk * 2 + 1, wn, warp_m_off, lane, s_vec, z_word,
            params, acc);
      }

      if (step + 1 < total_steps_i32) {
        turing_store_a_slice_to_smem_dyn<kBlockM, kBlockK, kAVecCols, kAHalfIters, kAHalfIters,
                                         kNumThreads>(smem.pipe.a, stage_write, tid_cta,
                                                      a_half_reg);
        __syncthreads();
        if (step + 2 < total_steps_i32) {
          turing_load_a_slice_to_regs<AAligned16, kBlockK, kAVecCols, 0, kAHalfIters, kNumThreads>(
              x, m_block_base, m, in_features, tid_cta, step_start_i32 + step + 2, a_half_reg);
          turing_load_b_to_regs<kWarpsN, kKTilesPerBlock, kBIters, kNumThreads>(
              qw_u4_all, n_block_base_tile, num_n_tiles, num_k_tiles, tid_cta,
              step_start_i32 + step + 2, b_smem_reg);
        }
      }
      stage_read ^= 1;
      stage_write ^= 1;
    }
  } else {
    uint4 a_reg[kAIters];
    uint4 b_smem_reg[1];
    uint4 b_slot0[kWarpKTiles];
    uint4 b_slot1[kWarpKTiles];

    // Pipeline prologue: commit step 0 A into SMEM stage 0, then prefetch step 1 A into registers
    // and steps 0 & 1 B directly into thread-private ping-pong register slots.
    turing_load_a_to_regs<AAligned16, kBlockK, kAVecCols, kAIters, kNumThreads>(
        x, m_block_base, m, in_features, tid_cta, step_start_i32, a_reg);
    turing_store_a_to_smem<0, kBlockM, kBlockK, kAVecCols, kAIters, kNumThreads>(smem.pipe.a,
                                                                                 tid_cta, a_reg);
    __syncthreads();

    if (1 < total_steps_i32) {
      turing_load_a_to_regs<AAligned16, kBlockK, kAVecCols, kAIters, kNumThreads>(
          x, m_block_base, m, in_features, tid_cta, step_start_i32 + 1, a_reg);
    }
    if (warp_valid_n) {
      turing_load_b_direct_warp<kKTilesPerBlock, kWarpKTiles>(qw_u4_warp_base, wk, step_start_i32,
                                                              b_slot0);
      if (1 < total_steps_i32) {
        turing_load_b_direct_warp<kKTilesPerBlock, kWarpKTiles>(qw_u4_warp_base, wk,
                                                                step_start_i32 + 1, b_slot1);
      }
    }

#pragma unroll 1
    for (int step = 0; step < total_steps_i32; step += 2) {
      turing_regpipe_step<HasZeroPoint, AAligned16, kBlockM, kBlockK, kWarpsM, kWarpsN, kWarpsK,
                          kStageBInSmem, kHoistFullParams, kPrefetchGroupMeta, 0, 1>(
          step, step_start_i32, total_steps_i32, x, qw_u4_all, qw_u4_warp_base, sc_u4_base, zp_base,
          m_block_base, n_block_base_tile, m, in_features, num_n_tiles, num_k_tiles, tid_cta, lane,
          wk, wn, warp_m_off, warp_valid_n, smem.pipe, a_reg, b_smem_reg, b_slot0, s_vec, z_word,
          s_vec_next, z_word_next, params, acc);
      if (step + 1 < total_steps_i32) {
        turing_regpipe_step<HasZeroPoint, AAligned16, kBlockM, kBlockK, kWarpsM, kWarpsN, kWarpsK,
                            kStageBInSmem, kHoistFullParams, kPrefetchGroupMeta, 1, 0>(
            step + 1, step_start_i32, total_steps_i32, x, qw_u4_all, qw_u4_warp_base, sc_u4_base,
            zp_base, m_block_base, n_block_base_tile, m, in_features, num_n_tiles, num_k_tiles,
            tid_cta, lane, wk, wn, warp_m_off, warp_valid_n, smem.pipe, a_reg, b_smem_reg, b_slot1,
            s_vec, z_word, s_vec_next, z_word_next, params, acc);
      }
    }
  }

  __syncthreads();

  constexpr int kRowsPerWarp = 8 / kWarpsK;
  const int col_local = lane * 2;
  const std::int64_t gc0 = warp_nt * kW4A16TileN + col_local;
  const std::int64_t gc1 = gc0 + 1;
  const bool c0_valid = warp_valid_n && (gc0 < out_features);
  const bool c1_valid = warp_valid_n && (gc1 < out_features);
  const bool vec_store_f16 = (!SplitK) && c1_valid && ((out_features & 1) == 0) &&
                             ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0u);
  float b0 = 0.0f;
  float b1 = 0.0f;
  if constexpr (!SplitK) {
    if (bias != nullptr) {
      if (c0_valid) {
        b0 = __half2float(__ldg(bias + gc0));
      }
      if (c1_valid) {
        b1 = __half2float(__ldg(bias + gc1));
      }
    }
  }

  float* split_partials_base =
      SplitK ? (partials + static_cast<std::int64_t>(blockIdx.y) * m * out_features) : nullptr;

#pragma unroll
  for (int mt = 0; mt < kWarpMTiles; ++mt) {
#pragma unroll
    for (int half_r = 0; half_r < 2; ++half_r) {
      if (warp_valid_n) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 fv = (half_r == 0) ? make_float2(acc[mt][j][0], acc[mt][j][1])
                                          : make_float2(acc[mt][j][2], acc[mt][j][3]);
          *reinterpret_cast<float2*>(&smem.epi[wm][wn][wk][gid][j * 8 + 2 * tid]) = fv;
        }
      }
      __syncthreads();

      if (c0_valid) {
#pragma unroll
        for (int ri = 0; ri < kRowsPerWarp; ++ri) {
          const int r8 = wk * kRowsPerWarp + ri;
          const std::int64_t gr = m_block_base + warp_m_off + mt * 16 + half_r * 8 + r8;
          if (gr < m) {
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int k_w = 0; k_w < kWarpsK; ++k_w) {
              const float2 fv =
                  *reinterpret_cast<const float2*>(&smem.epi[wm][wn][k_w][r8][col_local]);
              s0 += fv.x;
              s1 += fv.y;
            }
            if constexpr (SplitK) {
              float* dst_row = split_partials_base + gr * out_features;
              dst_row[gc0] = s0;
              if (c1_valid) {
                dst_row[gc1] = s1;
              }
            } else {
              const __half h0 = __float2half_rn(s0 + b0);
              if (vec_store_f16) {
                *reinterpret_cast<__half2*>(out + gr * out_features + gc0) =
                    __halves2half2(h0, __float2half_rn(s1 + b1));
              } else {
                out[gr * out_features + gc0] = h0;
                if (c1_valid) {
                  out[gr * out_features + gc1] = __float2half_rn(s1 + b1);
                }
              }
            }
          }
        }
      }
      if (mt + 1 < kWarpMTiles || half_r == 0) {
        __syncthreads();
      }
    }
  }
#else
  static_cast<void>(x);
  static_cast<void>(qweight);
  static_cast<void>(scales);
  static_cast<void>(zeros);
  static_cast<void>(bias);
  static_cast<void>(out);
  static_cast<void>(partials);
  static_cast<void>(m);
  static_cast<void>(out_features);
  static_cast<void>(in_features);
  static_cast<void>(num_n_tiles);
  static_cast<void>(num_k_tiles);
  static_cast<void>(num_groups);
  static_cast<void>(num_m_blocks);
  static_cast<void>(num_n_blocks);
  static_cast<void>(groups_per_split);
  static_cast<void>(group_rem);
#endif
}

// ============================================================================
// Deterministic FP32 Split-K Reduction Kernel (SM 7.5 + SM 8.9 native)
// ============================================================================

template <int kFixedSplitK>
__global__ void w4a16_splitk_reduce_vec4_kernel(const float* __restrict__ partials,
                                                const __half* __restrict__ bias,
                                                __half* __restrict__ out, std::int64_t m,
                                                std::int64_t out_features, int split_k) {
  const std::int64_t total_vec4 = (m * out_features) / 4;
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);
  if (idx >= total_vec4) {
    return;
  }
  const std::int64_t stride_vec4 = total_vec4;
  const float4* p4 = reinterpret_cast<const float4*>(partials);
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  if constexpr (kFixedSplitK > 0) {
#pragma unroll
    for (int s = 0; s < kFixedSplitK; ++s) {
      const float4 v = p4[static_cast<std::int64_t>(s) * stride_vec4 + idx];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
  } else {
    for (int s = 0; s < split_k; ++s) {
      const float4 v = p4[static_cast<std::int64_t>(s) * stride_vec4 + idx];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
  }

  if (bias != nullptr) {
    const std::int64_t col_vec4 = idx % (out_features / 4);
    const uint2 b_raw = __ldg(reinterpret_cast<const uint2*>(bias) + col_vec4);
    const float2 b_lo = __half22float2(u32_as_half2(b_raw.x));
    const float2 b_hi = __half22float2(u32_as_half2(b_raw.y));
    acc.x += b_lo.x;
    acc.y += b_lo.y;
    acc.z += b_hi.x;
    acc.w += b_hi.y;
  }

  const __half2 h_lo = __float22half2_rn(make_float2(acc.x, acc.y));
  const __half2 h_hi = __float22half2_rn(make_float2(acc.z, acc.w));
  uint2 packed{};
  memcpy(&packed.x, &h_lo, sizeof(packed.x));
  memcpy(&packed.y, &h_hi, sizeof(packed.y));
  reinterpret_cast<uint2*>(out)[idx] = packed;
}

__global__ void w4a16_splitk_reduce_scalar_kernel(const float* __restrict__ partials,
                                                  const __half* __restrict__ bias,
                                                  __half* __restrict__ out, std::int64_t m,
                                                  std::int64_t out_features, int split_k) {
  const std::int64_t total = m * out_features;
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  float sum = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    sum += partials[static_cast<std::int64_t>(s) * total + idx];
  }
  if (bias != nullptr) {
    const std::int64_t col = idx % out_features;
    sum += __half2float(__ldg(bias + col));
  }
  out[idx] = __float2half_rn(sum);
}

void launch_splitk_reduce(const float* partials, const __half* bias, __half* out, std::int64_t m,
                          std::int64_t out_features, int split_k, cudaStream_t stream) {
  constexpr int kThreads = 256;
  const bool vec4_ok = ((out_features & 3) == 0) && is_aligned(partials, 16u) &&
                       is_aligned(out, 8u) && (bias == nullptr || is_aligned(bias, 8u));
  if (vec4_ok) {
    const std::int64_t total_vec4 = (m * out_features) / 4;
    const std::int64_t blocks = ceil_div_i64(total_vec4, kThreads);
    BARYTE_CHECK(blocks <= kMaxGridDimX32, "w4a16_splitk_reduce gridDim.x overflow");
    const dim3 grid(static_cast<unsigned int>(blocks), 1u, 1u);
    switch (split_k) {
      case 2:
        w4a16_splitk_reduce_vec4_kernel<2>
            <<<grid, kThreads, 0, stream>>>(partials, bias, out, m, out_features, split_k);
        break;
      case 3:
        w4a16_splitk_reduce_vec4_kernel<3>
            <<<grid, kThreads, 0, stream>>>(partials, bias, out, m, out_features, split_k);
        break;
      case 4:
        w4a16_splitk_reduce_vec4_kernel<4>
            <<<grid, kThreads, 0, stream>>>(partials, bias, out, m, out_features, split_k);
        break;
      case 6:
        w4a16_splitk_reduce_vec4_kernel<6>
            <<<grid, kThreads, 0, stream>>>(partials, bias, out, m, out_features, split_k);
        break;
      case 8:
        w4a16_splitk_reduce_vec4_kernel<8>
            <<<grid, kThreads, 0, stream>>>(partials, bias, out, m, out_features, split_k);
        break;
      default:
        w4a16_splitk_reduce_vec4_kernel<0>
            <<<grid, kThreads, 0, stream>>>(partials, bias, out, m, out_features, split_k);
        break;
    }
  } else {
    const std::int64_t total = m * out_features;
    const std::int64_t blocks = ceil_div_i64(total, kThreads);
    BARYTE_CHECK(blocks <= kMaxGridDimX32, "w4a16_splitk_reduce_scalar gridDim.x overflow");
    w4a16_splitk_reduce_scalar_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
        partials, bias, out, m, out_features, split_k);
  }
  BARYTE_CUDA_CHECK_LAST();
}

// ============================================================================
// Launch helpers & wave-aware adaptive tile selector
// ============================================================================

template <bool HasZeroPoint, bool AAligned16, int kBlockM, int kBlockN, int kBlockK, int kWarpsM,
          int kWarpsN, int kWarpsK, int kStages, bool SplitK, int kMinBlocksPerSm>
void launch_marlin_cfg(const __half* x, const std::uint32_t* qweight, const __half* scales,
                       const std::uint32_t* zeros, const __half* bias, __half* out, float* partials,
                       std::int64_t m, const W4A16PackedShape& s, int split_k,
                       cudaStream_t stream) {
  constexpr int kNTilesPerBlock = kBlockN / kW4A16TileN;
  const std::int64_t num_m_blocks_i64 = ceil_div_i64(m, kBlockM);
  const std::int64_t num_n_blocks_i64 = ceil_div_i64(s.num_n_tiles, kNTilesPerBlock);
  const std::int64_t total_ctas =
      checked_mul_i64(num_m_blocks_i64, num_n_blocks_i64, "w4a16_gemm CTA count overflow");
  BARYTE_CHECK(total_ctas <= kMaxGridDimX32, "w4a16_gemm gridDim.x exceeds limit");
  BARYTE_CHECK(split_k >= 1 && split_k <= kMaxGridDimX, "w4a16_gemm split_k exceeds gridDim.y");
  BARYTE_CHECK(s.num_groups <= (std::numeric_limits<int>::max)(),
               "w4a16_gemm num_groups exceeds int32");

  const int num_groups_i32 = static_cast<int>(s.num_groups);
  const int groups_per_split = num_groups_i32 / split_k;
  const int group_rem = num_groups_i32 % split_k;

  const dim3 grid(static_cast<unsigned int>(total_ctas), static_cast<unsigned int>(split_k), 1u);
  constexpr int kThreads = kWarpsM * kWarpsN * kWarpsK * kWarpSize;
  w4a16_gemm_marlin_kernel<HasZeroPoint, AAligned16, kBlockM, kBlockN, kBlockK, kWarpsM, kWarpsN,
                           kWarpsK, kStages, SplitK, kMinBlocksPerSm>
      <<<grid, kThreads, 0, stream>>>(x, qweight, scales, zeros, bias, out, partials, m,
                                      s.out_features, s.in_features, s.num_n_tiles, s.num_k_tiles,
                                      s.num_groups, static_cast<int>(num_m_blocks_i64),
                                      static_cast<int>(num_n_blocks_i64), groups_per_split,
                                      group_rem);
  BARYTE_CUDA_CHECK_LAST();
}

enum class MarlinTileConfig : int {
  kM16N64K64 = 0,    // BM=16,  BN=64,  BK=64, 4 warps (WM=1, WN=1, WK=4, MT=1, 12 KiB)
  kM32N64K64 = 1,    // BM=32,  BN=64,  BK=64, 4 warps (WM=1, WN=1, WK=4, MT=2, 18 KiB)
  kM64N64K64 = 2,    // BM=64,  BN=64,  BK=64, 4 warps (WM=1, WN=1, WK=4, MT=4, 30 KiB)
  kM64N128K32 = 3,   // BM=64,  BN=128, BK=32, 4 warps (WM=1, WN=2, WK=2, MT=4, 18 KiB)
  kM128N128K32 = 4,  // BM=128, BN=128, BK=32, 4 warps (WM=2, WN=2, WK=1, MT=4, 30 KiB)
};

MarlinTileConfig select_marlin_tile(std::int64_t m, const W4A16PackedShape& s, int sm_count) {
  if (m <= 16) {
    return MarlinTileConfig::kM16N64K64;
  }
  if (m <= 32) {
    return MarlinTileConfig::kM32N64K64;
  }
  // Wave-aware 4x-amortized tile selection (all large tiles use 4 warps, 2 CTAs/SM -> 40 CTAs/wave):
  // - Promote to BM=128, BN=128 (zero K-reduction!) when >= 6*SM CTAs (>= 3 full waves).
  // - Promote to BM=64, BN=128 when >= 4*SM CTAs (>= 2 full waves).
  // - Use BM=64, BN=64 (BK=64, half barriers!) for medium M=33..64 or moderate N.
  // - Use BM=32, BN=64 for narrow N at M <= 64 to keep SM utilization high.
  if (m >= 128 && s.num_n_tiles >= 2) {
    const std::int64_t ctas_128 = ceil_div_i64(m, 128) * ceil_div_i64(s.num_n_tiles, 2);
    if (ctas_128 >= static_cast<std::int64_t>(sm_count) * 6) {
      return MarlinTileConfig::kM128N128K32;
    }
  }
  if (s.num_n_tiles >= 2) {
    const std::int64_t ctas_64_128 = ceil_div_i64(m, 64) * ceil_div_i64(s.num_n_tiles, 2);
    if (ctas_64_128 >= static_cast<std::int64_t>(sm_count) * 4) {
      return MarlinTileConfig::kM64N128K32;
    }
  }
  if (m <= 64 && s.num_n_tiles < static_cast<std::int64_t>(sm_count) * 2) {
    return MarlinTileConfig::kM32N64K64;
  }
  return MarlinTileConfig::kM64N64K64;
}

template <bool HasZeroPoint, bool AAligned16, bool SplitK>
void dispatch_marlin_tile(const __half* x, const std::uint32_t* qweight, const __half* scales,
                          const std::uint32_t* zeros, const __half* bias, __half* out,
                          float* partials, std::int64_t m, const W4A16PackedShape& s,
                          MarlinTileConfig cfg, int split_k, cudaStream_t stream) {
  switch (cfg) {
    case MarlinTileConfig::kM16N64K64:
      launch_marlin_cfg<HasZeroPoint, AAligned16, 16, 64, 64, 1, 1, 4, 3, SplitK, 4>(
          x, qweight, scales, zeros, bias, out, partials, m, s, split_k, stream);
      return;
    case MarlinTileConfig::kM32N64K64:
      launch_marlin_cfg<HasZeroPoint, AAligned16, 32, 64, 64, 1, 1, 4, 3, SplitK, 3>(
          x, qweight, scales, zeros, bias, out, partials, m, s, split_k, stream);
      return;
    case MarlinTileConfig::kM64N64K64:
      launch_marlin_cfg<HasZeroPoint, AAligned16, 64, 64, 64, 1, 1, 4, 3, SplitK, 2>(
          x, qweight, scales, zeros, bias, out, partials, m, s, split_k, stream);
      return;
    case MarlinTileConfig::kM64N128K32:
      launch_marlin_cfg<HasZeroPoint, AAligned16, 64, 128, 32, 1, 2, 2, 3, SplitK, 2>(
          x, qweight, scales, zeros, bias, out, partials, m, s, split_k, stream);
      return;
    case MarlinTileConfig::kM128N128K32:
      launch_marlin_cfg<HasZeroPoint, AAligned16, 128, 128, 32, 2, 2, 1, 3, SplitK, 2>(
          x, qweight, scales, zeros, bias, out, partials, m, s, split_k, stream);
      return;
  }
}

template <bool HasZeroPoint>
void dispatch_gemm_impl(const __half* x, const std::uint32_t* qweight, const __half* scales,
                        const std::uint32_t* zeros, const __half* bias, __half* out, std::int64_t m,
                        const W4A16PackedShape& s, W4A16GemmVariant variant, void* workspace,
                        std::size_t workspace_bytes, int split_k_override, int sm_count,
                        cudaStream_t stream) {
  const bool a_aligned16 = ((s.in_features & 7) == 0) && is_aligned(x, 16u);

  if (variant == W4A16GemmVariant::kV0Naive) {
    const std::int64_t m_tiles = ceil_div_i64(m, 16);
    BARYTE_CHECK(s.num_n_tiles <= kMaxGridDimX && m_tiles <= kMaxGridDimX,
                 "launch_w4a16_gemm_v0 grid dimensions exceed limit");
    const dim3 grid(static_cast<unsigned int>(s.num_n_tiles), static_cast<unsigned int>(m_tiles),
                    1u);
    w4a16_gemm_v0_kernel<HasZeroPoint><<<grid, kWarpSize, 0, stream>>>(
        x, qweight, scales, zeros, bias, out, m, s.out_features, s.in_features, s.num_k_tiles,
        s.num_groups);
    BARYTE_CUDA_CHECK_LAST();
    return;
  }

  if (variant == W4A16GemmVariant::kV1Swizzle) {
    const std::int64_t m_tiles = ceil_div_i64(m, 16);
    BARYTE_CHECK(s.num_n_tiles <= kMaxGridDimX && m_tiles <= kMaxGridDimX,
                 "launch_w4a16_gemm_v1 grid dimensions exceed limit");
    const dim3 grid(static_cast<unsigned int>(s.num_n_tiles), static_cast<unsigned int>(m_tiles),
                    1u);
    if (a_aligned16) {
      w4a16_gemm_v1_kernel<HasZeroPoint, true><<<grid, 4 * kWarpSize, 0, stream>>>(
          x, qweight, scales, zeros, bias, out, m, s.out_features, s.in_features, s.num_k_tiles,
          s.num_groups);
    } else {
      w4a16_gemm_v1_kernel<HasZeroPoint, false><<<grid, 4 * kWarpSize, 0, stream>>>(
          x, qweight, scales, zeros, bias, out, m, s.out_features, s.in_features, s.num_k_tiles,
          s.num_groups);
    }
    BARYTE_CUDA_CHECK_LAST();
    return;
  }

  const MarlinTileConfig tile_cfg = select_marlin_tile(m, s, sm_count);
  int split_k = 1;
  if (variant == W4A16GemmVariant::kV3SplitK || variant == W4A16GemmVariant::kAuto) {
    if (split_k_override > 0) {
      split_k = (std::min)(split_k_override, static_cast<int>(s.num_groups));
      if (split_k > 1) {
        const std::size_t needed = w4a16_gemm_workspace_bytes(
            m, s.out_features, s.in_features, s.group_size, split_k_override, sm_count);
        BARYTE_CHECK(workspace != nullptr && workspace_bytes >= needed && is_aligned(workspace, 16u),
                     "launch_w4a16_gemm explicit split_k > 1 requires 16B-aligned workspace of at "
                     "least w4a16_gemm_workspace_bytes(...) bytes");
      }
    } else if (workspace != nullptr) {
      const int candidate =
          select_w4a16_gemm_split_k(m, s.out_features, s.in_features, s.group_size, sm_count);
      if (candidate > 1) {
        const std::size_t needed = w4a16_gemm_workspace_bytes(
            m, s.out_features, s.in_features, s.group_size, candidate, sm_count);
        BARYTE_CHECK(workspace_bytes >= needed && is_aligned(workspace, 16u),
                     "launch_w4a16_gemm workspace is too small or misaligned for Split-K");
        split_k = candidate;
      }
    }
  }

  if (split_k > 1) {
    float* partials = static_cast<float*>(workspace);
    if (a_aligned16) {
      dispatch_marlin_tile<HasZeroPoint, true, true>(x, qweight, scales, zeros, bias, out, partials,
                                                     m, s, tile_cfg, split_k, stream);
    } else {
      dispatch_marlin_tile<HasZeroPoint, false, true>(x, qweight, scales, zeros, bias, out,
                                                      partials, m, s, tile_cfg, split_k, stream);
    }
    launch_splitk_reduce(partials, bias, out, m, s.out_features, split_k, stream);
  } else {
    if (a_aligned16) {
      dispatch_marlin_tile<HasZeroPoint, true, false>(x, qweight, scales, zeros, bias, out, nullptr,
                                                      m, s, tile_cfg, 1, stream);
    } else {
      dispatch_marlin_tile<HasZeroPoint, false, false>(x, qweight, scales, zeros, bias, out,
                                                       nullptr, m, s, tile_cfg, 1, stream);
    }
  }
}

template <bool HasZeroPoint, bool AAligned16, int kBlockM, int kBlockN, int kBlockK, int kWarpsM,
          int kWarpsN, int kWarpsK, bool SplitK, int kMinBlocksPerSm>
void launch_turing_regpipe_cfg(const __half* x, const std::uint32_t* qweight, const __half* scales,
                               const std::uint32_t* zeros, const __half* bias, __half* out,
                               float* partials, std::int64_t m, const W4A16PackedShape& s,
                               int split_k, cudaStream_t stream) {
  constexpr int kNTilesPerBlock = kBlockN / kW4A16TileN;
  const std::int64_t num_m_blocks_i64 = ceil_div_i64(m, kBlockM);
  const std::int64_t num_n_blocks_i64 = ceil_div_i64(s.num_n_tiles, kNTilesPerBlock);
  const std::int64_t total_ctas =
      checked_mul_i64(num_m_blocks_i64, num_n_blocks_i64, "w4a16_gemm CTA count overflow");
  BARYTE_CHECK(total_ctas <= kMaxGridDimX32, "w4a16_gemm gridDim.x exceeds limit");
  BARYTE_CHECK(split_k >= 1 && split_k <= kMaxGridDimX, "w4a16_gemm split_k exceeds gridDim.y");
  BARYTE_CHECK(s.num_groups <= (std::numeric_limits<int>::max)(),
               "w4a16_gemm num_groups exceeds int32");

  const int num_groups_i32 = static_cast<int>(s.num_groups);
  const int groups_per_split = num_groups_i32 / split_k;
  const int group_rem = num_groups_i32 % split_k;

  const dim3 grid(static_cast<unsigned int>(total_ctas), static_cast<unsigned int>(split_k), 1u);
  constexpr int kThreads = kWarpsM * kWarpsN * kWarpsK * kWarpSize;
  w4a16_gemm_turing_regpipe_kernel<HasZeroPoint, AAligned16, kBlockM, kBlockN, kBlockK, kWarpsM,
                                   kWarpsN, kWarpsK, SplitK, kMinBlocksPerSm>
      <<<grid, kThreads, 0, stream>>>(x, qweight, scales, zeros, bias, out, partials, m,
                                      s.out_features, s.in_features, s.num_n_tiles, s.num_k_tiles,
                                      s.num_groups, static_cast<int>(num_m_blocks_i64),
                                      static_cast<int>(num_n_blocks_i64), groups_per_split,
                                      group_rem);
  BARYTE_CUDA_CHECK_LAST();
}

template <bool HasZeroPoint, bool AAligned16, bool SplitK>
void dispatch_turing_tile(const __half* x, const std::uint32_t* qweight, const __half* scales,
                          const std::uint32_t* zeros, const __half* bias, __half* out,
                          float* partials, std::int64_t m, const W4A16PackedShape& s,
                          MarlinTileConfig cfg, int split_k, cudaStream_t stream) {
  // All 5 configs fit <= 20 KiB SMEM & 4 warps/CTA tuned for Turing's 64 KiB SMEM / 1024 thr/SM.
  switch (cfg) {
    case MarlinTileConfig::kM16N64K64:
      launch_turing_regpipe_cfg<HasZeroPoint, AAligned16, 16, 64, 64, 1, 1, 4, SplitK,
                                HasZeroPoint ? 4 : 5>(
          x, qweight, scales, zeros, bias, out, partials, m, s, split_k, stream);
      return;
    case MarlinTileConfig::kM32N64K64:
      launch_turing_regpipe_cfg<HasZeroPoint, AAligned16, 32, 64, 64, 1, 1, 4, SplitK, 3>(
          x, qweight, scales, zeros, bias, out, partials, m, s, split_k, stream);
      return;
    case MarlinTileConfig::kM64N64K64:
      launch_turing_regpipe_cfg<HasZeroPoint, AAligned16, 64, 64, 64, 1, 1, 4, SplitK, 2>(
          x, qweight, scales, zeros, bias, out, partials, m, s, split_k, stream);
      return;
    case MarlinTileConfig::kM64N128K32:
      launch_turing_regpipe_cfg<HasZeroPoint, AAligned16, 64, 128, 32, 1, 2, 2, SplitK, 2>(
          x, qweight, scales, zeros, bias, out, partials, m, s, split_k, stream);
      return;
    case MarlinTileConfig::kM128N128K32:
      launch_turing_regpipe_cfg<HasZeroPoint, AAligned16, 128, 128, 32, 2, 2, 1, SplitK, 2>(
          x, qweight, scales, zeros, bias, out, partials, m, s, split_k, stream);
      return;
  }
}

MarlinTileConfig select_turing_tile(std::int64_t m, const W4A16PackedShape& s, int sm_count) {
  if (m <= 16) {
    return MarlinTileConfig::kM16N64K64;
  }
  if (m <= 32) {
    return MarlinTileConfig::kM32N64K64;
  }
  // Turing SM 7.5 wave-aware tile selection (68 SMs on TU102, 2 CTAs/SM -> 136 CTAs/full wave):
  // - Promote to BM=128, BN=128 (zero K-reduction, 2x shared B in SMEM -> 52-54 TFLOPS)
  //   whenever >= 2.75*SM CTAs (avoids 160-CTA = 1.18-wave tail on Qwen3_qkv_M512 while
  //   promoting OLMoE_qkv_M512 = 192 CTAs and Large_12288x4096_M512 = 384 CTAs).
  // - Promote to BM=64, BN=128 when >= 3*SM CTAs (Qwen3_qkv_M512 = 320 CTAs -> 1.02x cuBLAS,
  //   while OLMoE_o_M512 / Qwen3_o_M512 stay on BM=64, BN=64 = 256 CTAs for full waves).
  if (m >= 128 && s.num_n_tiles >= 2) {
    const std::int64_t ctas_128 = ceil_div_i64(m, 128) * ceil_div_i64(s.num_n_tiles, 2);
    if (ctas_128 >= (static_cast<std::int64_t>(sm_count) * 11) / 4) {
      return MarlinTileConfig::kM128N128K32;
    }
  }
  if (m >= 128 && s.num_n_tiles >= 2) {
    const std::int64_t ctas_64_128 = ceil_div_i64(m, 64) * ceil_div_i64(s.num_n_tiles, 2);
    if (ctas_64_128 >= static_cast<std::int64_t>(sm_count) * 3) {
      return MarlinTileConfig::kM64N128K32;
    }
  }
  if (m <= 64 && s.num_n_tiles < static_cast<std::int64_t>(sm_count) * 2) {
    return MarlinTileConfig::kM32N64K64;
  }
  return MarlinTileConfig::kM64N64K64;
}

template <bool HasZeroPoint>
void dispatch_turing_gemm_impl(const __half* x, const std::uint32_t* qweight, const __half* scales,
                               const std::uint32_t* zeros, const __half* bias, __half* out,
                               std::int64_t m, const W4A16PackedShape& s, W4A16GemmVariant variant,
                               void* workspace, std::size_t workspace_bytes, int split_k_override,
                               int sm_count, cudaStream_t stream) {
  const bool a_aligned16 = ((s.in_features & 7) == 0) && is_aligned(x, 16u);

  if (variant == W4A16GemmVariant::kV0Naive) {
    const std::int64_t m_tiles = ceil_div_i64(m, 16);
    BARYTE_CHECK(s.num_n_tiles <= kMaxGridDimX && m_tiles <= kMaxGridDimX,
                 "launch_w4a16_gemm_turing_v0 grid dimensions exceed limit");
    const dim3 grid(static_cast<unsigned int>(s.num_n_tiles), static_cast<unsigned int>(m_tiles),
                    1u);
    w4a16_gemm_turing_v0_kernel<HasZeroPoint><<<grid, kWarpSize, 0, stream>>>(
        x, qweight, scales, zeros, bias, out, m, s.out_features, s.in_features, s.num_k_tiles,
        s.num_groups);
    BARYTE_CUDA_CHECK_LAST();
    return;
  }

  if (variant == W4A16GemmVariant::kV1Swizzle) {
    const std::int64_t m_tiles = ceil_div_i64(m, 16);
    BARYTE_CHECK(s.num_n_tiles <= kMaxGridDimX && m_tiles <= kMaxGridDimX,
                 "launch_w4a16_gemm_turing_v1 grid dimensions exceed limit");
    const dim3 grid(static_cast<unsigned int>(s.num_n_tiles), static_cast<unsigned int>(m_tiles),
                    1u);
    if (a_aligned16) {
      w4a16_gemm_turing_v1_kernel<HasZeroPoint, true><<<grid, 4 * kWarpSize, 0, stream>>>(
          x, qweight, scales, zeros, bias, out, m, s.out_features, s.in_features, s.num_k_tiles,
          s.num_groups);
    } else {
      w4a16_gemm_turing_v1_kernel<HasZeroPoint, false><<<grid, 4 * kWarpSize, 0, stream>>>(
          x, qweight, scales, zeros, bias, out, m, s.out_features, s.in_features, s.num_k_tiles,
          s.num_groups);
    }
    BARYTE_CUDA_CHECK_LAST();
    return;
  }

  const MarlinTileConfig tile_cfg = select_turing_tile(m, s, sm_count);
  int split_k = 1;
  if (variant == W4A16GemmVariant::kV3SplitK || variant == W4A16GemmVariant::kAuto) {
    if (split_k_override > 0) {
      split_k = (std::min)(split_k_override, static_cast<int>(s.num_groups));
      if (split_k > 1) {
        const std::size_t needed = w4a16_gemm_workspace_bytes(
            m, s.out_features, s.in_features, s.group_size, split_k_override, sm_count);
        BARYTE_CHECK(workspace != nullptr && workspace_bytes >= needed && is_aligned(workspace, 16u),
                     "launch_w4a16_gemm explicit split_k > 1 requires 16B-aligned workspace of at "
                     "least w4a16_gemm_workspace_bytes(...) bytes");
      }
    } else if (workspace != nullptr) {
      const int candidate =
          select_w4a16_gemm_split_k(m, s.out_features, s.in_features, s.group_size, sm_count);
      if (candidate > 1) {
        const std::size_t needed = w4a16_gemm_workspace_bytes(
            m, s.out_features, s.in_features, s.group_size, candidate, sm_count);
        BARYTE_CHECK(workspace_bytes >= needed && is_aligned(workspace, 16u),
                     "launch_w4a16_gemm workspace is too small or misaligned for Split-K");
        split_k = candidate;
      }
    }
  }

  if (split_k > 1) {
    float* partials = static_cast<float*>(workspace);
    if (a_aligned16) {
      dispatch_turing_tile<HasZeroPoint, true, true>(x, qweight, scales, zeros, bias, out, partials,
                                                     m, s, tile_cfg, split_k, stream);
    } else {
      dispatch_turing_tile<HasZeroPoint, false, true>(x, qweight, scales, zeros, bias, out,
                                                      partials, m, s, tile_cfg, split_k, stream);
    }
    launch_splitk_reduce(partials, bias, out, m, s.out_features, split_k, stream);
  } else {
    if (a_aligned16) {
      dispatch_turing_tile<HasZeroPoint, true, false>(x, qweight, scales, zeros, bias, out, nullptr,
                                                      m, s, tile_cfg, 1, stream);
    } else {
      dispatch_turing_tile<HasZeroPoint, false, false>(x, qweight, scales, zeros, bias, out,
                                                       nullptr, m, s, tile_cfg, 1, stream);
    }
  }
}

void validate_gemm_args(const __half* x, const std::uint32_t* qweight, const __half* scales,
                        const std::uint32_t* zeros, const __half* out, std::int64_t m,
                        std::int64_t out_features, std::int64_t in_features, int group_size,
                        bool has_zero_point, W4A16PackedShape& shape_out) {
  BARYTE_CHECK(m >= 0, "launch_w4a16_gemm requires m >= 0");
  shape_out = compute_w4a16_packed_shape(out_features, in_features, group_size);
  BARYTE_CHECK(qweight != nullptr && scales != nullptr,
               "launch_w4a16_gemm requires non-null qweight and scales");
  BARYTE_CHECK(is_aligned(qweight, 16u) && is_aligned(scales, 16u),
               "launch_w4a16_gemm requires 16-byte aligned qweight and scales");
  if (has_zero_point) {
    BARYTE_CHECK(zeros != nullptr,
                 "launch_w4a16_gemm(has_zero_point=true) requires non-null zeros");
  }
  if (m > 0) {
    BARYTE_CHECK(x != nullptr && out != nullptr,
                 "launch_w4a16_gemm requires non-null x and out for m > 0");
    BARYTE_CHECK(out != x, "launch_w4a16_gemm does not allow in-place aliasing (out == x)");
  }
}

}  // namespace

const char* w4a16_gemm_variant_name(W4A16GemmVariant variant) noexcept {
  switch (variant) {
    case W4A16GemmVariant::kAuto:
      return "auto";
    case W4A16GemmVariant::kV0Naive:
      return "v0_naive";
    case W4A16GemmVariant::kV1Swizzle:
      return "v1_swizzle";
    case W4A16GemmVariant::kV2AsyncPipe:
      return "v2_async_pipe";
    case W4A16GemmVariant::kV3SplitK:
      return "v3_splitk";
  }
  return "unknown";
}

int select_w4a16_gemm_split_k(std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                              int group_size, int sm_count) {
  if (m <= 0) {
    return 1;
  }
  const W4A16PackedShape s = compute_w4a16_packed_shape(out_features, in_features, group_size);
  if (sm_count <= 0) {
    int cc_major = 0;
    int cc_minor = 0;
    query_active_device_arch(cc_major, cc_minor, sm_count);
    static_cast<void>(cc_major);
    static_cast<void>(cc_minor);
  }
  if (s.num_groups < 8 || m > 64) {
    return 1;
  }

  const MarlinTileConfig cfg = select_marlin_tile(m, s, sm_count);
  const std::int64_t bm = (cfg == MarlinTileConfig::kM16N64K64)
                              ? 16
                              : ((cfg == MarlinTileConfig::kM32N64K64) ? 32 : 64);
  const std::int64_t bn_tiles = (cfg == MarlinTileConfig::kM64N128K32) ? 2 : 1;
  const std::int64_t base_ctas = ceil_div_i64(m, bm) * ceil_div_i64(s.num_n_tiles, bn_tiles);

  const bool high_sm = (sm_count >= 40);
  const std::int64_t max_split_base_ctas =
      high_sm ? (static_cast<std::int64_t>(sm_count) * 2)
              : ((m <= 32) ? (static_cast<std::int64_t>(sm_count) * 4)
                           : (static_cast<std::int64_t>(sm_count) * 2));
  if (base_ctas >= max_split_base_ctas) {
    return 1;
  }
  // When base_ctas already exceeds sm_count (wave-quantized rather than SM-starved):
  // - On low-SM GPUs (e.g., 20-SM RTX 4050), only engage Split-K on deep K (>= 24 groups = 3072)
  //   where wave-tail savings outweigh the ~5 us FP32 reduction kernel.
  // - On high-SM GPUs (e.g., 68-SM RTX 2080 Ti), 1*SM < base_ctas < 2*SM wave tails (e.g., 80/96
  //   CTAs on Qwen3/OLMoE QKV) benefit cleanly at K >= 2048 (16 groups) targeting ~2.5*SM CTAs.
  const int min_wave_tail_groups = high_sm ? 16 : 24;
  if (base_ctas > static_cast<std::int64_t>(sm_count) && s.num_groups < min_wave_tail_groups) {
    return 1;
  }
  const int max_by_k = static_cast<int>(s.num_groups / 4);
  if (max_by_k <= 1) {
    return 1;
  }
  const std::int64_t target_ctas =
      (m <= 32)
          ? (high_sm ? ((base_ctas > static_cast<std::int64_t>(sm_count))
                            ? ((static_cast<std::int64_t>(sm_count) * 5) / 2)
                            : (static_cast<std::int64_t>(sm_count) * 3))
                     : (static_cast<std::int64_t>(sm_count) * 4))
          : (static_cast<std::int64_t>(sm_count) * 2);
  int split_k = static_cast<int>(ceil_div_i64(target_ctas, base_ctas));
  split_k = (std::min)(split_k, 8);
  split_k = (std::min)(split_k, max_by_k);
  if (split_k == 5) {
    split_k = 4;
  } else if (split_k == 7) {
    split_k = 8;
    if (split_k > max_by_k) {
      split_k = 6;
    }
  }
  return (std::max)(1, split_k);
}

std::size_t w4a16_gemm_workspace_bytes(std::int64_t m, std::int64_t out_features,
                                       std::int64_t in_features, int group_size,
                                       int split_k_override, int sm_count) {
  BARYTE_CHECK(m >= 0, "w4a16_gemm_workspace_bytes requires m >= 0");
  BARYTE_CHECK(split_k_override >= 0, "w4a16_gemm_workspace_bytes requires split_k_override >= 0");
  const W4A16PackedShape s = compute_w4a16_packed_shape(out_features, in_features, group_size);
  if (m == 0) {
    return 0u;
  }
  const int split_k =
      (split_k_override > 0)
          ? (std::min)(split_k_override, static_cast<int>(s.num_groups))
          : select_w4a16_gemm_split_k(m, out_features, in_features, group_size, sm_count);
  if (split_k <= 1) {
    return 0u;
  }
  const std::size_t elems = checked_mul_size(
      static_cast<std::size_t>(split_k),
      checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(out_features),
                       "w4a16_gemm_workspace_bytes M*N overflow"),
      "w4a16_gemm_workspace_bytes split_k*M*N overflow");
  const std::size_t raw_bytes =
      checked_mul_size(elems, sizeof(float), "w4a16_gemm_workspace_bytes byte overflow");
  return checked_align_up(raw_bytes, kDefaultDeviceAlignment,
                          "w4a16_gemm_workspace_bytes align overflow");
}

void launch_w4a16_gemm_variant(const __half* x, const std::uint32_t* qweight, const __half* scales,
                               const std::uint32_t* zeros, const __half* bias, __half* out,
                               std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                               int group_size, bool has_zero_point, W4A16GemmVariant variant,
                               void* workspace, std::size_t workspace_bytes, int split_k_override,
                               cudaStream_t stream) {
  W4A16PackedShape s{};
  validate_gemm_args(x, qweight, scales, zeros, out, m, out_features, in_features, group_size,
                     has_zero_point, s);
  BARYTE_CHECK(split_k_override >= 0, "launch_w4a16_gemm_variant requires split_k_override >= 0");
  if (m == 0) {
    return;
  }

  int cc_major = 0;
  int cc_minor = 0;
  int sm_count = 0;
  query_active_device_arch(cc_major, cc_minor, sm_count);

  if (cc_major >= 8) {
    if (has_zero_point) {
      dispatch_gemm_impl<true>(x, qweight, scales, zeros, bias, out, m, s, variant, workspace,
                               workspace_bytes, split_k_override, sm_count, stream);
    } else {
      dispatch_gemm_impl<false>(x, qweight, scales, zeros, bias, out, m, s, variant, workspace,
                                workspace_bytes, split_k_override, sm_count, stream);
    }
    return;
  }

  if (cc_major == 7 && cc_minor >= 5) {
    if (has_zero_point) {
      dispatch_turing_gemm_impl<true>(x, qweight, scales, zeros, bias, out, m, s, variant,
                                      workspace, workspace_bytes, split_k_override, sm_count,
                                      stream);
    } else {
      dispatch_turing_gemm_impl<false>(x, qweight, scales, zeros, bias, out, m, s, variant,
                                       workspace, workspace_bytes, split_k_override, sm_count,
                                       stream);
    }
    return;
  }

  // SM < 7.5 clean functional fallback.
  launch_w4a16_gemv(x, qweight, scales, zeros, bias, out, m, out_features, in_features, group_size,
                    has_zero_point, stream);
}

void launch_w4a16_linear(const __half* x, const std::uint32_t* qweight, const __half* scales,
                         const std::uint32_t* zeros, const __half* bias, __half* out,
                         std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                         int group_size, bool has_zero_point, void* workspace,
                         std::size_t workspace_bytes, cudaStream_t stream) {
  if (m == 0) {
    W4A16PackedShape s{};
    validate_gemm_args(x, qweight, scales, zeros, out, m, out_features, in_features, group_size,
                       has_zero_point, s);
    return;
  }
  if (m <= kW4A16GemvMaxM) {
    launch_w4a16_gemv(x, qweight, scales, zeros, bias, out, m, out_features, in_features,
                      group_size, has_zero_point, stream);
    return;
  }
  launch_w4a16_gemm(x, qweight, scales, zeros, bias, out, m, out_features, in_features, group_size,
                    has_zero_point, workspace, workspace_bytes, stream);
}

}  // namespace baryte::kernels
