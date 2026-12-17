#include "kernels/w4a16/w4a16_gemv.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/w4a16/w4a16_dequant.cuh"
#include "kernels/w4a16/w4a16_layout.h"

namespace baryte::kernels {
namespace {

__device__ __forceinline__ float load_x_scalar_checked(const __half* row, std::int64_t k,
                                                       std::int64_t in_features) {
  return (k < in_features) ? __half2float(__ldg(row + k)) : 0.0f;
}

template <bool KAligned>
__device__ __forceinline__ void load_x_pair_f2(const __half* x_row, std::int64_t k0,
                                               std::int64_t k2, std::int64_t in_features,
                                               float2& x_lo, float2& x_hi) {
  if constexpr (KAligned) {
    static_cast<void>(in_features);
    x_lo = __half22float2(__ldg(reinterpret_cast<const __half2*>(x_row + k0)));
    x_hi = __half22float2(__ldg(reinterpret_cast<const __half2*>(x_row + k2)));
  } else {
    x_lo.x = load_x_scalar_checked(x_row, k0, in_features);
    x_lo.y = load_x_scalar_checked(x_row, k0 + 1, in_features);
    x_hi.x = load_x_scalar_checked(x_row, k2, in_features);
    x_hi.y = load_x_scalar_checked(x_row, k2 + 1, in_features);
  }
}

/**
 * @brief Cache-streaming 128-bit weight load (`ld.global.cs.v4.u32`, evict-first in L1/L2)
 *        supported on both Turing (`SM 7.5`) and Ada (`SM 8.9`). Avoids evicting the hot
 *        activation vector `x` from L1/L2 across CTAs.
 */
__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
  uint4 val;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
      : "l"(ptr));
  return val;
}

template <bool HasZeroPoint>
__device__ __forceinline__ void build_group_params(uint4 s_vec, std::uint32_t z_word,
                                                   W4A16DequantPairParams (&params)[4]) {
  const __half2 s_pairs[4] = {u32_as_half2(s_vec.x), u32_as_half2(s_vec.y),
                              u32_as_half2(s_vec.z), u32_as_half2(s_vec.w)};
#pragma unroll
  for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
    const std::uint32_t zp0 = HasZeroPoint ? ((z_word >> (sub_n * 8)) & 0xFu) : kW4A16SymZeroPoint;
    const std::uint32_t zp1 =
        HasZeroPoint ? ((z_word >> (sub_n * 8 + 4)) & 0xFu) : kW4A16SymZeroPoint;
    params[sub_n] = make_w4a16_dequant_pair_params<HasZeroPoint>(s_pairs[sub_n], zp0, zp1);
  }
}

template <bool HasZeroPoint, int kM>
__device__ __forceinline__ void accumulate_w4a16_tile(
    uint4 packed, const W4A16DequantPairParams (&params)[4], const float2 (&x_lo)[kM],
    const float2 (&x_hi)[kM], float (&acc)[kM][8]) {
  const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
  for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
    __half2 h[4];
    dequant_w4a16_word_to_half2x4<HasZeroPoint>(words[sub_n], params[sub_n], h);
    const float2 w0_lo = __half22float2(h[0]);
    const float2 w0_hi = __half22float2(h[1]);
    const float2 w1_lo = __half22float2(h[2]);
    const float2 w1_hi = __half22float2(h[3]);

#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float a0 = acc[m][sub_n * 2];
      a0 = fmaf(w0_lo.x, x_lo[m].x, a0);
      a0 = fmaf(w0_lo.y, x_lo[m].y, a0);
      a0 = fmaf(w0_hi.x, x_hi[m].x, a0);
      a0 = fmaf(w0_hi.y, x_hi[m].y, a0);
      acc[m][sub_n * 2] = a0;

      float a1 = acc[m][sub_n * 2 + 1];
      a1 = fmaf(w1_lo.x, x_lo[m].x, a1);
      a1 = fmaf(w1_lo.y, x_lo[m].y, a1);
      a1 = fmaf(w1_hi.x, x_hi[m].x, a1);
      a1 = fmaf(w1_hi.y, x_hi[m].y, a1);
      acc[m][sub_n * 2 + 1] = a1;
    }
  }
}

/**
 * @brief Compact tile accumulator for M in 5..8: keeps only `s_vec` (4 regs) + `z_word` (1 reg)
 *        live across K-tiles and converts `x` to `float2` once per K-tile across all 4 subtiles.
 */
template <bool HasZeroPoint, int kM, bool KAligned>
__device__ __forceinline__ void accumulate_w4a16_tile_compact(
    uint4 packed, uint4 s_vec, std::uint32_t z_word, const __half* x, std::int64_t k0,
    std::int64_t k2, std::int64_t in_features, float (&acc)[kM][8]) {
  const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
  const __half2 s_pairs[4] = {u32_as_half2(s_vec.x), u32_as_half2(s_vec.y),
                              u32_as_half2(s_vec.z), u32_as_half2(s_vec.w)};

  float2 x_lo[kM];
  float2 x_hi[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    load_x_pair_f2<KAligned>(x + static_cast<std::int64_t>(m) * in_features, k0, k2, in_features,
                             x_lo[m], x_hi[m]);
  }

#pragma unroll
  for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
    const std::uint32_t zp0 =
        HasZeroPoint ? ((z_word >> (sub_n * 8)) & 0xFu) : kW4A16SymZeroPoint;
    const std::uint32_t zp1 =
        HasZeroPoint ? ((z_word >> (sub_n * 8 + 4)) & 0xFu) : kW4A16SymZeroPoint;
    const W4A16DequantPairParams p =
        make_w4a16_dequant_pair_params<HasZeroPoint>(s_pairs[sub_n], zp0, zp1);
    __half2 h[4];
    dequant_w4a16_word_to_half2x4<HasZeroPoint>(words[sub_n], p, h);
    const float2 w0_lo = __half22float2(h[0]);
    const float2 w0_hi = __half22float2(h[1]);
    const float2 w1_lo = __half22float2(h[2]);
    const float2 w1_hi = __half22float2(h[3]);

#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float a0 = acc[m][sub_n * 2];
      a0 = fmaf(w0_lo.x, x_lo[m].x, a0);
      a0 = fmaf(w0_lo.y, x_lo[m].y, a0);
      a0 = fmaf(w0_hi.x, x_hi[m].x, a0);
      a0 = fmaf(w0_hi.y, x_hi[m].y, a0);
      acc[m][sub_n * 2] = a0;

      float a1 = acc[m][sub_n * 2 + 1];
      a1 = fmaf(w1_lo.x, x_lo[m].x, a1);
      a1 = fmaf(w1_lo.y, x_lo[m].y, a1);
      a1 = fmaf(w1_hi.x, x_hi[m].x, a1);
      a1 = fmaf(w1_hi.y, x_hi[m].y, a1);
      acc[m][sub_n * 2 + 1] = a1;
    }
  }
}

/**
 * @brief v0 baseline: 1 warp (32 threads) per 64-row N-tile, scalar uint32 weight loads,
 *        per-K-tile scale/zero loads, scalar shift/mask int->float dequantization, and
 *        warp-shuffle xor-1/xor-2 reduction across tid in 0..3.
 */
template <bool HasZeroPoint, int kM>
__global__ void w4a16_gemv_v0_kernel(const __half* __restrict__ x,
                                     const std::uint32_t* __restrict__ qweight,
                                     const __half* __restrict__ scales,
                                     const std::uint32_t* __restrict__ zeros,
                                     const __half* __restrict__ bias, __half* __restrict__ out,
                                     std::int64_t out_features, std::int64_t in_features,
                                     std::int64_t num_k_tiles, std::int64_t num_groups) {
  const std::int64_t nt = static_cast<std::int64_t>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int gid = lane >> 2;
  const int tid = lane & 3;

  float acc[kM][8];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[m][j] = 0.0f;
    }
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
    const std::int64_t k0 = k_base + 2 * tid;
    const std::int64_t k1 = k0 + 1;
    const std::int64_t k2 = k0 + 8;
    const std::int64_t k3 = k2 + 1;

    float x0[kM], x1[kM], x2[kM], x3[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __half* x_row = x + static_cast<std::int64_t>(m) * in_features;
      x0[m] = load_x_scalar_checked(x_row, k0, in_features);
      x1[m] = load_x_scalar_checked(x_row, k1, in_features);
      x2[m] = load_x_scalar_checked(x_row, k2, in_features);
      x3[m] = load_x_scalar_checked(x_row, k3, in_features);
    }

    const std::uint32_t* tile_ptr =
        qweight + nt_qw_base + kt * static_cast<std::int64_t>(kW4A16WordsPerTile);
    const __half* scale_ptr =
        scales + nt_sc_base + g * static_cast<std::int64_t>(kW4A16ScalesPerTile);
    const std::uint32_t z_word =
        HasZeroPoint ? zeros[nt_zp_base + g * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile)]
                     : 0u;

#pragma unroll
    for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
      const std::uint32_t word = tile_ptr[sub_n];
      const float s0 = __half2float(scale_ptr[sub_n * 2]);
      const float s1 = __half2float(scale_ptr[sub_n * 2 + 1]);
      const int zp0 = HasZeroPoint ? static_cast<int>((z_word >> (sub_n * 8)) & 0xFu)
                                   : static_cast<int>(kW4A16SymZeroPoint);
      const int zp1 = HasZeroPoint ? static_cast<int>((z_word >> (sub_n * 8 + 4)) & 0xFu)
                                   : static_cast<int>(kW4A16SymZeroPoint);

      const float w00 = static_cast<float>(static_cast<int>((word >> 0u) & 0xFu) - zp0) * s0;
      const float w02 = static_cast<float>(static_cast<int>((word >> 4u) & 0xFu) - zp0) * s0;
      const float w10 = static_cast<float>(static_cast<int>((word >> 8u) & 0xFu) - zp1) * s1;
      const float w12 = static_cast<float>(static_cast<int>((word >> 12u) & 0xFu) - zp1) * s1;
      const float w01 = static_cast<float>(static_cast<int>((word >> 16u) & 0xFu) - zp0) * s0;
      const float w03 = static_cast<float>(static_cast<int>((word >> 20u) & 0xFu) - zp0) * s0;
      const float w11 = static_cast<float>(static_cast<int>((word >> 24u) & 0xFu) - zp1) * s1;
      const float w13 = static_cast<float>(static_cast<int>((word >> 28u) & 0xFu) - zp1) * s1;

#pragma unroll
      for (int m = 0; m < kM; ++m) {
        float a0 = acc[m][sub_n * 2];
        a0 = fmaf(w00, x0[m], a0);
        a0 = fmaf(w01, x1[m], a0);
        a0 = fmaf(w02, x2[m], a0);
        a0 = fmaf(w03, x3[m], a0);
        acc[m][sub_n * 2] = a0;

        float a1 = acc[m][sub_n * 2 + 1];
        a1 = fmaf(w10, x0[m], a1);
        a1 = fmaf(w11, x1[m], a1);
        a1 = fmaf(w12, x2[m], a1);
        a1 = fmaf(w13, x3[m], a1);
        acc[m][sub_n * 2 + 1] = a1;
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = acc[m][j];
      v += __shfl_xor_sync(kFullWarpMask, v, 1);
      v += __shfl_xor_sync(kFullWarpMask, v, 2);
      acc[m][j] = v;
    }
  }

  if (tid == 0) {
    const std::int64_t n_base = nt * kW4A16TileN;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::int64_t n = n_base + j * 8 + gid;
      if (n < out_features) {
        const float b_val = (bias != nullptr) ? __half2float(__ldg(bias + n)) : 0.0f;
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          out[static_cast<std::int64_t>(m) * out_features + n] = __float2half_rn(acc[m][j] + b_val);
        }
      }
    }
  }
}

/**
 * @brief v1: 1 warp per 64-row N-tile, 128-bit coalesced `uint4` weight loads, group-hoisted
 *        `uint4` scale & `uint32` zero-point loads (amortized across 8 K-tiles), vectorized
 *        `half2` activation loads, and in-register PTX `lop3.b32` + FP16 magic-bias dequant.
 */
template <bool HasZeroPoint, int kM, bool KAligned>
__global__ void w4a16_gemv_v1_kernel(const __half* __restrict__ x,
                                     const std::uint32_t* __restrict__ qweight,
                                     const __half* __restrict__ scales,
                                     const std::uint32_t* __restrict__ zeros,
                                     const __half* __restrict__ bias, __half* __restrict__ out,
                                     std::int64_t out_features, std::int64_t in_features,
                                     std::int64_t num_k_tiles, std::int64_t num_groups) {
  const std::int64_t nt = static_cast<std::int64_t>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int gid = lane >> 2;
  const int tid = lane & 3;

  float acc[kM][8];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[m][j] = 0.0f;
    }
  }

  const uint4* qw_u4_base =
      reinterpret_cast<const uint4*>(qweight + nt * num_k_tiles * kW4A16WordsPerTile) + lane;
  const uint4* sc_u4_base =
      reinterpret_cast<const uint4*>(scales + nt * num_groups * kW4A16ScalesPerTile) + gid;
  const std::uint32_t* zp_base =
      HasZeroPoint ? (zeros + nt * num_groups * kW4A16ZeroWordsPerTile + gid) : nullptr;

  for (std::int64_t g = 0; g < num_groups; ++g) {
    const uint4 s_vec = __ldg(sc_u4_base + g * 8);
    const std::uint32_t z_word = HasZeroPoint ? __ldg(zp_base + g * 8) : 0u;

    W4A16DequantPairParams params[4];
    build_group_params<HasZeroPoint>(s_vec, z_word, params);

    const std::int64_t kt_group_base = g * 8;
#pragma unroll
    for (int kt_in_g = 0; kt_in_g < 8; ++kt_in_g) {
      const std::int64_t kt = kt_group_base + kt_in_g;
      const uint4 packed = qw_u4_base[kt * kWarpSize];

      const std::int64_t k0 = kt * kW4A16TileK + 2 * tid;
      const std::int64_t k2 = k0 + 8;

      float2 x_lo[kM];
      float2 x_hi[kM];
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        load_x_pair_f2<KAligned>(x + static_cast<std::int64_t>(m) * in_features, k0, k2,
                                 in_features, x_lo[m], x_hi[m]);
      }

      accumulate_w4a16_tile<HasZeroPoint, kM>(packed, params, x_lo, x_hi, acc);
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = acc[m][j];
      v += __shfl_xor_sync(kFullWarpMask, v, 1);
      v += __shfl_xor_sync(kFullWarpMask, v, 2);
      acc[m][j] = v;
    }
  }

  if (tid == 0) {
    const std::int64_t n_base = nt * kW4A16TileN;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::int64_t n = n_base + j * 8 + gid;
      if (n < out_features) {
        const float b_val = (bias != nullptr) ? __half2float(__ldg(bias + n)) : 0.0f;
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          out[static_cast<std::int64_t>(m) * out_features + n] = __float2half_rn(acc[m][j] + b_val);
        }
      }
    }
  }
}

/**
 * @brief v2: 4-warp (128-thread) cooperative K-splitting per 64-row N-tile, reading contiguous
 *        2 KiB weight bursts per step across all 4 warps, with bank-conflict-free SMEM reduction
 *        and coalesced 128-byte FP16 output stores.
 */
template <bool HasZeroPoint, int kM, bool KAligned>
__global__ void w4a16_gemv_v2_kernel(const __half* __restrict__ x,
                                     const std::uint32_t* __restrict__ qweight,
                                     const __half* __restrict__ scales,
                                     const std::uint32_t* __restrict__ zeros,
                                     const __half* __restrict__ bias, __half* __restrict__ out,
                                     std::int64_t out_features, std::int64_t in_features,
                                     std::int64_t num_k_tiles, std::int64_t num_groups) {
  constexpr int kWarps = 4;
  const std::int64_t nt = static_cast<std::int64_t>(blockIdx.x);
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int gid = lane >> 2;
  const int tid = lane & 3;

  float acc[kM][8];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[m][j] = 0.0f;
    }
  }

  const uint4* qw_u4_base =
      reinterpret_cast<const uint4*>(qweight + nt * num_k_tiles * kW4A16WordsPerTile) + lane;
  const uint4* sc_u4_base =
      reinterpret_cast<const uint4*>(scales + nt * num_groups * kW4A16ScalesPerTile) + gid;
  const std::uint32_t* zp_base =
      HasZeroPoint ? (zeros + nt * num_groups * kW4A16ZeroWordsPerTile + gid) : nullptr;

  for (std::int64_t g = 0; g < num_groups; ++g) {
    const uint4 s_vec = __ldg(sc_u4_base + g * 8);
    const std::uint32_t z_word = HasZeroPoint ? __ldg(zp_base + g * 8) : 0u;

    W4A16DequantPairParams params[4];
    build_group_params<HasZeroPoint>(s_vec, z_word, params);

    const std::int64_t kt_group_base = g * 8 + warp_id;
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const std::int64_t kt = kt_group_base + step * kWarps;
      const uint4 packed = qw_u4_base[kt * kWarpSize];

      const std::int64_t k0 = kt * kW4A16TileK + 2 * tid;
      const std::int64_t k2 = k0 + 8;

      float2 x_lo[kM];
      float2 x_hi[kM];
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        load_x_pair_f2<KAligned>(x + static_cast<std::int64_t>(m) * in_features, k0, k2,
                                 in_features, x_lo[m], x_hi[m]);
      }

      accumulate_w4a16_tile<HasZeroPoint, kM>(packed, params, x_lo, x_hi, acc);
    }
  }

  __shared__ float smem[kM][kWarps][kW4A16TileN];

#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = acc[m][j];
      v += __shfl_xor_sync(kFullWarpMask, v, 1);
      v += __shfl_xor_sync(kFullWarpMask, v, 2);
      if (tid == 0) {
        smem[m][warp_id][j * 8 + gid] = v;
      }
    }
  }
  __syncthreads();

  const int n_local = static_cast<int>(threadIdx.x);
  if (n_local < kW4A16TileN) {
    const std::int64_t n = nt * kW4A16TileN + n_local;
    if (n < out_features) {
      const float b_val = (bias != nullptr) ? __half2float(__ldg(bias + n)) : 0.0f;
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const float sum = smem[m][0][n_local] + smem[m][1][n_local] + smem[m][2][n_local] +
                          smem[m][3][n_local];
        out[static_cast<std::int64_t>(m) * out_features + n] = __float2half_rn(sum + b_val);
      }
    }
  }
}

/**
 * @brief v3 warp-specialized W4A16 GEMV kernel:
 *   1. Adaptive sub-N-tile CTA splitting (`kGidsPerCta in {1, 2, 8}`): keeps full 64-row
 *      contiguous 512B bursts when `num_n_tiles >= 64`, and expands grid 4x (`kGids=2`) or
 *      8x (`kGids=1`) on narrow/MoE shapes (`N <= 3072`) with zero workspace, zero atomics,
 *      and 100% determinism while preserving exact 64B/128B/512B coalesced DRAM sectors.
 *   2. 2-stage register software pipelining overlapping `ld.global.cs.v4.u32` (evict-first)
 *      weight prefetch with PTX `lop3.b32` magic-bias dequant + FP32 FMA.
 *   3. Group-hoisted dequant params for `M <= 4` (amortizing ASYM zero-point setup) and
 *      register-compact `s_vec`/`z_word` + `__launch_bounds__(128, 4)` for `M in 5..8`
 *      (capping registers at <= 128/thr -> 4 CTAs/SM on both SM 7.5 and SM 8.9).
 */
template <bool HasZeroPoint, int kM, bool KAligned, int kGidsPerCta, int kWarpsPerCta>
__global__ void __launch_bounds__(kWarpsPerCta * kWarpSize, (kM <= 4) ? 4 : 3)
    w4a16_gemv_v3_kernel(const __half* __restrict__ x, const std::uint32_t* __restrict__ qweight,
                         const __half* __restrict__ scales, const std::uint32_t* __restrict__ zeros,
                         const __half* __restrict__ bias, __half* __restrict__ out,
                         std::int64_t out_features, std::int64_t in_features,
                         std::int64_t num_k_tiles, std::int64_t num_groups) {
  static_assert(kGidsPerCta == 1 || kGidsPerCta == 2 || kGidsPerCta == 8);
  static_assert(kWarpsPerCta == 2 || kWarpsPerCta == 4);

  constexpr int kTilesPerWarpStep = 8 / kGidsPerCta;  // 1, 4, or 8
  constexpr int kGidShift = (kGidsPerCta == 8) ? 3 : ((kGidsPerCta == 2) ? 1 : 0);

  const std::int64_t nt = static_cast<std::int64_t>(blockIdx.x);
  const int sub_cta = static_cast<int>(blockIdx.y);
  const int gid_base = sub_cta * kGidsPerCta;

  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int tid = lane & 3;
  const int gid_local = (lane >> 2) & (kGidsPerCta - 1);
  const int gid = gid_base + gid_local;
  const int k_sub = lane >> (2 + kGidShift);

  float acc[kM][8];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[m][j] = 0.0f;
    }
  }

  const int tile_lane = gid * 4 + tid;
  const uint4* qw_u4_base =
      reinterpret_cast<const uint4*>(qweight + nt * num_k_tiles * kW4A16WordsPerTile) + tile_lane;
  const uint4* sc_u4_base =
      reinterpret_cast<const uint4*>(scales + nt * num_groups * kW4A16ScalesPerTile) + gid;
  const std::uint32_t* zp_base =
      HasZeroPoint ? (zeros + nt * num_groups * kW4A16ZeroWordsPerTile + gid) : nullptr;

  if constexpr (kGidsPerCta == 8 && kWarpsPerCta == 4) {
#pragma unroll 1
    for (std::int64_t g = 0; g < num_groups; ++g) {
      const std::int64_t kt0 = g * 8 + warp_id;
      const std::int64_t kt1 = kt0 + 4;
      const uint4 s_vec = __ldg(sc_u4_base + g * 8);
      const std::uint32_t z_word = HasZeroPoint ? __ldg(zp_base + g * 8) : 0u;

      W4A16DequantPairParams params[4];
      build_group_params<HasZeroPoint>(s_vec, z_word, params);

      if constexpr (kM <= 4) {
        const uint4 packed0 = ld_global_cs_u4(qw_u4_base + kt0 * kWarpSize);
        const uint4 packed1 = ld_global_cs_u4(qw_u4_base + kt1 * kWarpSize);

        const std::int64_t k0_0 = kt0 * kW4A16TileK + 2 * tid;
        float2 x_lo0[kM], x_hi0[kM];
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          load_x_pair_f2<KAligned>(x + static_cast<std::int64_t>(m) * in_features, k0_0, k0_0 + 8,
                                   in_features, x_lo0[m], x_hi0[m]);
        }
        accumulate_w4a16_tile<HasZeroPoint, kM>(packed0, params, x_lo0, x_hi0, acc);

        const std::int64_t k0_1 = kt1 * kW4A16TileK + 2 * tid;
        float2 x_lo1[kM], x_hi1[kM];
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          load_x_pair_f2<KAligned>(x + static_cast<std::int64_t>(m) * in_features, k0_1, k0_1 + 8,
                                   in_features, x_lo1[m], x_hi1[m]);
        }
        accumulate_w4a16_tile<HasZeroPoint, kM>(packed1, params, x_lo1, x_hi1, acc);
      } else {
        const uint4 packed0 = ld_global_cs_u4(qw_u4_base + kt0 * kWarpSize);
        const std::int64_t k0_0 = kt0 * kW4A16TileK + 2 * tid;
        float2 x_lo0[kM], x_hi0[kM];
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          load_x_pair_f2<KAligned>(x + static_cast<std::int64_t>(m) * in_features, k0_0, k0_0 + 8,
                                   in_features, x_lo0[m], x_hi0[m]);
        }
        accumulate_w4a16_tile<HasZeroPoint, kM>(packed0, params, x_lo0, x_hi0, acc);

        const uint4 packed1 = ld_global_cs_u4(qw_u4_base + kt1 * kWarpSize);
        const std::int64_t k0_1 = kt1 * kW4A16TileK + 2 * tid;
        float2 x_lo1[kM], x_hi1[kM];
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          load_x_pair_f2<KAligned>(x + static_cast<std::int64_t>(m) * in_features, k0_1, k0_1 + 8,
                                   in_features, x_lo1[m], x_hi1[m]);
        }
        accumulate_w4a16_tile<HasZeroPoint, kM>(packed1, params, x_lo1, x_hi1, acc);
      }
    }
  } else {
    constexpr int kWarpsPerGroup = kGidsPerCta;
    constexpr int kGroupsPerIter =
        (kWarpsPerCta >= kWarpsPerGroup) ? (kWarpsPerCta / kWarpsPerGroup) : 1;
    const int group_slot = (kGroupsPerIter > 1) ? (warp_id / kWarpsPerGroup) : 0;
    const int warp_in_group = (kGroupsPerIter > 1) ? (warp_id % kWarpsPerGroup) : warp_id;
    const int kt_in_group = warp_in_group * kTilesPerWarpStep + k_sub;

    if constexpr (kM <= 4) {
      std::int64_t g = static_cast<std::int64_t>(group_slot);
      if (g < num_groups) {
        std::int64_t kt_curr = g * 8 + kt_in_group;
        uint4 packed_curr = ld_global_cs_u4(qw_u4_base + kt_curr * kWarpSize);
        uint4 s_curr = __ldg(sc_u4_base + g * 8);
        std::uint32_t z_curr = HasZeroPoint ? __ldg(zp_base + g * 8) : 0u;

#pragma unroll 1
        for (; g + kGroupsPerIter < num_groups; g += kGroupsPerIter) {
          const std::int64_t g_next = g + kGroupsPerIter;
          const std::int64_t kt_next = g_next * 8 + kt_in_group;
          const uint4 packed_next = ld_global_cs_u4(qw_u4_base + kt_next * kWarpSize);
          const uint4 s_next = __ldg(sc_u4_base + g_next * 8);
          const std::uint32_t z_next = HasZeroPoint ? __ldg(zp_base + g_next * 8) : 0u;

          const std::int64_t k0 = kt_curr * kW4A16TileK + 2 * tid;
          accumulate_w4a16_tile_compact<HasZeroPoint, kM, KAligned>(
              packed_curr, s_curr, z_curr, x, k0, k0 + 8, in_features, acc);

          kt_curr = kt_next;
          packed_curr = packed_next;
          s_curr = s_next;
          z_curr = z_next;
        }

        const std::int64_t k0_last = kt_curr * kW4A16TileK + 2 * tid;
        accumulate_w4a16_tile_compact<HasZeroPoint, kM, KAligned>(
            packed_curr, s_curr, z_curr, x, k0_last, k0_last + 8, in_features, acc);
      }
    } else {
#pragma unroll 1
      for (std::int64_t g = static_cast<std::int64_t>(group_slot); g < num_groups;
           g += kGroupsPerIter) {
        const std::int64_t kt = g * 8 + kt_in_group;
        const uint4 packed = ld_global_cs_u4(qw_u4_base + kt * kWarpSize);
        const uint4 s_vec = __ldg(sc_u4_base + g * 8);
        const std::uint32_t z_word = HasZeroPoint ? __ldg(zp_base + g * 8) : 0u;

        const std::int64_t k0 = kt * kW4A16TileK + 2 * tid;
        accumulate_w4a16_tile_compact<HasZeroPoint, kM, KAligned>(packed, s_vec, z_word, x, k0,
                                                                  k0 + 8, in_features, acc);
      }
    }
  }

  constexpr int kRowsPerCta = kGidsPerCta * 8;
  __shared__ float smem[kM][kWarpsPerCta][kRowsPerCta];

#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = acc[m][j];
      v += __shfl_xor_sync(kFullWarpMask, v, 1);
      v += __shfl_xor_sync(kFullWarpMask, v, 2);
      if constexpr (kGidsPerCta <= 2) {
        v += __shfl_xor_sync(kFullWarpMask, v, 8);
        v += __shfl_xor_sync(kFullWarpMask, v, 16);
      }
      if constexpr (kGidsPerCta == 1) {
        v += __shfl_xor_sync(kFullWarpMask, v, 4);
      }
      if (tid == 0 && k_sub == 0) {
        smem[m][warp_id][j * kGidsPerCta + gid_local] = v;
      }
    }
  }
  __syncthreads();

  const int idx = static_cast<int>(threadIdx.x);
  if (idx < kRowsPerCta) {
    const int j = idx >> kGidShift;
    const int g_loc = idx & (kGidsPerCta - 1);
    const std::int64_t n = nt * kW4A16TileN + j * 8 + (gid_base + g_loc);
    if (n < out_features) {
      const float b_val = (bias != nullptr) ? __half2float(__ldg(bias + n)) : 0.0f;
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        float sum = smem[m][0][idx] + smem[m][1][idx];
        if constexpr (kWarpsPerCta == 4) {
          sum += smem[m][2][idx] + smem[m][3][idx];
        }
        out[static_cast<std::int64_t>(m) * out_features + n] = __float2half_rn(sum + b_val);
      }
    }
  }
}

template <bool HasZeroPoint, int kM>
void launch_v3_adaptive(const __half* x, const std::uint32_t* qweight, const __half* scales,
                        const std::uint32_t* zeros, const __half* bias, __half* out,
                        const W4A16PackedShape& s, bool k_aligned, cudaStream_t stream) {
  if (!k_aligned) {
    const dim3 grid(static_cast<unsigned int>(s.num_n_tiles), 1u);
    w4a16_gemv_v3_kernel<HasZeroPoint, kM, false, 8, 4><<<grid, 4 * kWarpSize, 0, stream>>>(
        x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
        s.num_groups);
    BARYTE_CUDA_CHECK_LAST();
    return;
  }

  if (s.num_n_tiles <= 20 && s.num_groups >= 8) {
    // Narrow MoE projections (N=768, 1024; K>=1024): 8x CTA expansion (96-128 CTAs).
    const dim3 grid(static_cast<unsigned int>(s.num_n_tiles), 8u);
    w4a16_gemv_v3_kernel<HasZeroPoint, kM, true, 1, 4><<<grid, 4 * kWarpSize, 0, stream>>>(
        x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
        s.num_groups);
  } else if (s.num_n_tiles <= 20) {
    // Narrow & small-K (e.g., N=768, K=768): 8x CTA expansion, 2 warps/CTA.
    const dim3 grid(static_cast<unsigned int>(s.num_n_tiles), 8u);
    w4a16_gemv_v3_kernel<HasZeroPoint, kM, true, 1, 2><<<grid, 2 * kWarpSize, 0, stream>>>(
        x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
        s.num_groups);
  } else if (s.num_n_tiles <= 48) {
    // Medium-N projections (e.g., N=2048 -> 32 N-tiles): 4x CTA expansion (128 CTAs).
    const dim3 grid(static_cast<unsigned int>(s.num_n_tiles), 4u);
    if (s.num_groups >= 8) {
      w4a16_gemv_v3_kernel<HasZeroPoint, kM, true, 2, 4><<<grid, 4 * kWarpSize, 0, stream>>>(
          x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
          s.num_groups);
    } else {
      w4a16_gemv_v3_kernel<HasZeroPoint, kM, true, 2, 2><<<grid, 2 * kWarpSize, 0, stream>>>(
          x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
          s.num_groups);
    }
  } else {
    // Wide projections (N >= 4096, e.g., Qwen3 qkv 5120, OLMoE qkv 6144, 12288):
    // full 64-row N-tile preserves 512B contiguous DRAM streaming + 2x register prefetch.
    const dim3 grid(static_cast<unsigned int>(s.num_n_tiles), 1u);
    w4a16_gemv_v3_kernel<HasZeroPoint, kM, true, 8, 4><<<grid, 4 * kWarpSize, 0, stream>>>(
        x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
        s.num_groups);
  }
  BARYTE_CUDA_CHECK_LAST();
}

template <bool HasZeroPoint, int kM>
void dispatch_variant_impl(const __half* x, const std::uint32_t* qweight, const __half* scales,
                           const std::uint32_t* zeros, const __half* bias, __half* out,
                           const W4A16PackedShape& s, W4A16GemvVariant variant,
                           cudaStream_t stream) {
  BARYTE_CHECK(s.num_n_tiles <= kMaxGridDimX,
               "launch_w4a16_gemv_variant num_n_tiles exceeds gridDim.x limit");
  const bool k_aligned = ((s.in_features % kW4A16GroupSize) == 0) && is_aligned(x, 4u);
  const int grid_x = static_cast<int>(s.num_n_tiles);

  switch (variant) {
    case W4A16GemvVariant::kV0Scalar: {
      w4a16_gemv_v0_kernel<HasZeroPoint, kM><<<grid_x, kWarpSize, 0, stream>>>(
          x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
          s.num_groups);
      BARYTE_CUDA_CHECK_LAST();
      return;
    }
    case W4A16GemvVariant::kV1VecPtx: {
      if (k_aligned) {
        w4a16_gemv_v1_kernel<HasZeroPoint, kM, true><<<grid_x, kWarpSize, 0, stream>>>(
            x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
            s.num_groups);
      } else {
        w4a16_gemv_v1_kernel<HasZeroPoint, kM, false><<<grid_x, kWarpSize, 0, stream>>>(
            x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
            s.num_groups);
      }
      BARYTE_CUDA_CHECK_LAST();
      return;
    }
    case W4A16GemvVariant::kV2CoopK: {
      if (k_aligned) {
        w4a16_gemv_v2_kernel<HasZeroPoint, kM, true><<<grid_x, 4 * kWarpSize, 0, stream>>>(
            x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
            s.num_groups);
      } else {
        w4a16_gemv_v2_kernel<HasZeroPoint, kM, false><<<grid_x, 4 * kWarpSize, 0, stream>>>(
            x, qweight, scales, zeros, bias, out, s.out_features, s.in_features, s.num_k_tiles,
            s.num_groups);
      }
      BARYTE_CUDA_CHECK_LAST();
      return;
    }
    case W4A16GemvVariant::kAuto:
    case W4A16GemvVariant::kV3WarpSpec: {
      launch_v3_adaptive<HasZeroPoint, kM>(x, qweight, scales, zeros, bias, out, s, k_aligned,
                                           stream);
      return;
    }
  }
  BARYTE_CHECK(false, "Unknown W4A16GemvVariant");
}

template <bool HasZeroPoint>
void dispatch_m_chunk(const __half* x, const std::uint32_t* qweight, const __half* scales,
                      const std::uint32_t* zeros, const __half* bias, __half* out, int chunk_m,
                      const W4A16PackedShape& s, W4A16GemvVariant variant, cudaStream_t stream) {
  switch (chunk_m) {
    case 1:
      dispatch_variant_impl<HasZeroPoint, 1>(x, qweight, scales, zeros, bias, out, s, variant,
                                             stream);
      return;
    case 2:
      dispatch_variant_impl<HasZeroPoint, 2>(x, qweight, scales, zeros, bias, out, s, variant,
                                             stream);
      return;
    case 3:
      dispatch_variant_impl<HasZeroPoint, 3>(x, qweight, scales, zeros, bias, out, s, variant,
                                             stream);
      return;
    case 4:
      dispatch_variant_impl<HasZeroPoint, 4>(x, qweight, scales, zeros, bias, out, s, variant,
                                             stream);
      return;
    case 5:
      dispatch_variant_impl<HasZeroPoint, 5>(x, qweight, scales, zeros, bias, out, s, variant,
                                             stream);
      return;
    case 6:
      dispatch_variant_impl<HasZeroPoint, 6>(x, qweight, scales, zeros, bias, out, s, variant,
                                             stream);
      return;
    case 7:
      dispatch_variant_impl<HasZeroPoint, 7>(x, qweight, scales, zeros, bias, out, s, variant,
                                             stream);
      return;
    case 8:
      dispatch_variant_impl<HasZeroPoint, 8>(x, qweight, scales, zeros, bias, out, s, variant,
                                             stream);
      return;
    default:
      BARYTE_CHECK(false, "Internal error: invalid GEMV M chunk size");
  }
}

}  // namespace

const char* w4a16_gemv_variant_name(W4A16GemvVariant variant) noexcept {
  switch (variant) {
    case W4A16GemvVariant::kAuto:
      return "auto";
    case W4A16GemvVariant::kV0Scalar:
      return "v0_scalar";
    case W4A16GemvVariant::kV1VecPtx:
      return "v1_vec_ptx";
    case W4A16GemvVariant::kV2CoopK:
      return "v2_coop_k";
    case W4A16GemvVariant::kV3WarpSpec:
      return "v3_warp_spec";
  }
  return "unknown";
}

void launch_w4a16_gemv_variant(const __half* x, const std::uint32_t* qweight, const __half* scales,
                               const std::uint32_t* zeros, const __half* bias, __half* out,
                               std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                               int group_size, bool has_zero_point, W4A16GemvVariant variant,
                               cudaStream_t stream) {
  const W4A16PackedShape s = compute_w4a16_packed_shape(out_features, in_features, group_size);
  BARYTE_CHECK(m >= 0, "launch_w4a16_gemv requires m >= 0");
  BARYTE_CHECK(qweight != nullptr && scales != nullptr,
               "launch_w4a16_gemv requires non-null qweight and scales");
  BARYTE_CHECK(is_aligned(qweight, 16u), "launch_w4a16_gemv qweight must be 16B aligned");
  BARYTE_CHECK(is_aligned(scales, 16u), "launch_w4a16_gemv scales must be 16B aligned");
  if (has_zero_point) {
    BARYTE_CHECK(zeros != nullptr,
                 "launch_w4a16_gemv(has_zero_point=true) requires non-null zeros");
    BARYTE_CHECK(is_aligned(zeros, 4u), "launch_w4a16_gemv zeros must be 4B aligned");
  }
  if (m == 0) {
    return;
  }
  BARYTE_CHECK(x != nullptr && out != nullptr, "launch_w4a16_gemv requires non-null x and out");
  BARYTE_CHECK(out != x, "launch_w4a16_gemv does not support in-place aliasing (out == x)");

  for (std::int64_t m_off = 0; m_off < m; m_off += 8) {
    const int chunk_m = static_cast<int>((std::min)(std::int64_t{8}, m - m_off));
    const __half* x_chunk = x + m_off * in_features;
    __half* out_chunk = out + m_off * out_features;
    if (has_zero_point) {
      dispatch_m_chunk<true>(x_chunk, qweight, scales, zeros, bias, out_chunk, chunk_m, s, variant,
                             stream);
    } else {
      dispatch_m_chunk<false>(x_chunk, qweight, scales, nullptr, bias, out_chunk, chunk_m, s,
                              variant, stream);
    }
  }
}

}  // namespace baryte::kernels
