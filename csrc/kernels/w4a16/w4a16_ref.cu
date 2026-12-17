#include "kernels/w4a16/w4a16_ref.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/w4a16/w4a16_dequant.cuh"
#include "kernels/w4a16/w4a16_layout.h"

namespace baryte::kernels {
namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * kWarpSize;  // 128

template <bool HasZeroPoint>
__global__ void w4a16_pack_weights_kernel(const std::uint8_t* __restrict__ q_nk,
                                          std::uint32_t* __restrict__ qweight_out,
                                          std::int64_t out_features, std::int64_t in_features,
                                          std::int64_t num_n_tiles, std::int64_t num_k_tiles) {
  const std::int64_t total_tiles = num_n_tiles * num_k_tiles;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
  const int gid = lane >> 2;
  const int tid = lane & 3;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(kWarpsPerBlock);

  constexpr std::uint32_t kPadQ = HasZeroPoint ? 0u : kW4A16SymZeroPoint;

  auto fetch_q = [&](std::int64_t n, std::int64_t k) -> std::uint32_t {
    if (n >= out_features || k >= in_features) {
      return kPadQ;
    }
    return static_cast<std::uint32_t>(q_nk[n * in_features + k]) & 0xFu;
  };

  for (std::int64_t tile_idx =
           static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
       tile_idx < total_tiles; tile_idx += stride) {
    const std::int64_t nt = tile_idx / num_k_tiles;
    const std::int64_t kt = tile_idx - nt * num_k_tiles;
    const std::int64_t n_base = nt * kW4A16TileN;
    const std::int64_t k_base = kt * kW4A16TileK;

    const std::int64_t k0 = k_base + 2 * tid;
    const std::int64_t k1 = k0 + 1;
    const std::int64_t k2 = k0 + 8;
    const std::int64_t k3 = k2 + 1;

    uint4 packed{};
    std::uint32_t words[4];
#pragma unroll
    for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
      const std::int64_t n0 = n_base + sub_n * kW4A16SubTileN + gid;
      const std::int64_t n1 = n0 + 8;
      words[sub_n] =
          pack_w4a16_word(fetch_q(n0, k0), fetch_q(n0, k2), fetch_q(n1, k0), fetch_q(n1, k2),
                          fetch_q(n0, k1), fetch_q(n0, k3), fetch_q(n1, k1), fetch_q(n1, k3));
    }
    packed.x = words[0];
    packed.y = words[1];
    packed.z = words[2];
    packed.w = words[3];

    uint4* tile_u4 =
        reinterpret_cast<uint4*>(qweight_out + tile_idx * static_cast<std::int64_t>(kW4A16WordsPerTile));
    tile_u4[lane] = packed;
  }
}

template <bool HasZeroPoint>
__global__ void w4a16_pack_scales_zeros_kernel(const __half* __restrict__ scales_ng,
                                               const std::uint8_t* __restrict__ zeros_ng,
                                               __half* __restrict__ scales_out,
                                               std::uint32_t* __restrict__ zeros_out,
                                               std::int64_t out_features, std::int64_t num_n_tiles,
                                               std::int64_t num_groups) {
  const std::int64_t total_gids = num_n_tiles * num_groups * 8;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);
  const __half zero_h = __float2half(0.0f);

  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < total_gids; idx += stride) {
    const int gid = static_cast<int>(idx & 7);
    const std::int64_t ng_idx = idx >> 3;
    const std::int64_t nt = ng_idx / num_groups;
    const std::int64_t g = ng_idx - nt * num_groups;
    const std::int64_t n_base = nt * kW4A16TileN;

    __half* dst_s = scales_out + ng_idx * static_cast<std::int64_t>(kW4A16ScalesPerTile) + gid * 8;
    std::uint32_t z_word = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::int64_t n = n_base + j * 8 + gid;
      if (n < out_features) {
        dst_s[j] = scales_ng[n * num_groups + g];
        if constexpr (HasZeroPoint) {
          const std::uint32_t zv = static_cast<std::uint32_t>(zeros_ng[n * num_groups + g]) & 0xFu;
          z_word |= (zv << (4 * j));
        }
      } else {
        dst_s[j] = zero_h;
      }
    }
    if constexpr (HasZeroPoint) {
      zeros_out[ng_idx * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile) + gid] = z_word;
    }
  }
}

__global__ void w4a16_unpack_weights_raw_kernel(const std::uint32_t* __restrict__ qweight,
                                                std::uint8_t* __restrict__ q_nk_out,
                                                std::int64_t out_features, std::int64_t in_features,
                                                std::int64_t num_n_tiles,
                                                std::int64_t num_k_tiles) {
  const std::int64_t total_tiles = num_n_tiles * num_k_tiles;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
  const int gid = lane >> 2;
  const int tid = lane & 3;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(kWarpsPerBlock);

  for (std::int64_t tile_idx =
           static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
       tile_idx < total_tiles; tile_idx += stride) {
    const std::int64_t nt = tile_idx / num_k_tiles;
    const std::int64_t kt = tile_idx - nt * num_k_tiles;
    const std::int64_t n_base = nt * kW4A16TileN;
    const std::int64_t k_base = kt * kW4A16TileK;

    const std::int64_t k0 = k_base + 2 * tid;
    const std::int64_t k1 = k0 + 1;
    const std::int64_t k2 = k0 + 8;
    const std::int64_t k3 = k2 + 1;

    const uint4* tile_u4 = reinterpret_cast<const uint4*>(
        qweight + tile_idx * static_cast<std::int64_t>(kW4A16WordsPerTile));
    const uint4 packed = tile_u4[lane];
    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

#pragma unroll
    for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
      const std::uint32_t word = words[sub_n];
      const std::int64_t n0 = n_base + sub_n * kW4A16SubTileN + gid;
      const std::int64_t n1 = n0 + 8;

      if (n0 < out_features) {
        std::uint8_t* row0 = q_nk_out + n0 * in_features;
        if (k0 < in_features) row0[k0] = unpack_w4a16_nibble(word, 0);
        if (k1 < in_features) row0[k1] = unpack_w4a16_nibble(word, 4);
        if (k2 < in_features) row0[k2] = unpack_w4a16_nibble(word, 1);
        if (k3 < in_features) row0[k3] = unpack_w4a16_nibble(word, 5);
      }
      if (n1 < out_features) {
        std::uint8_t* row1 = q_nk_out + n1 * in_features;
        if (k0 < in_features) row1[k0] = unpack_w4a16_nibble(word, 2);
        if (k1 < in_features) row1[k1] = unpack_w4a16_nibble(word, 6);
        if (k2 < in_features) row1[k2] = unpack_w4a16_nibble(word, 3);
        if (k3 < in_features) row1[k3] = unpack_w4a16_nibble(word, 7);
      }
    }
  }
}

template <bool HasZeroPoint>
__global__ void w4a16_unpack_scales_zeros_kernel(const __half* __restrict__ scales,
                                                 const std::uint32_t* __restrict__ zeros,
                                                 __half* __restrict__ scales_ng_out,
                                                 std::uint8_t* __restrict__ zeros_ng_out,
                                                 std::int64_t out_features,
                                                 std::int64_t num_n_tiles,
                                                 std::int64_t num_groups) {
  const std::int64_t total_gids = num_n_tiles * num_groups * 8;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);

  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < total_gids; idx += stride) {
    const int gid = static_cast<int>(idx & 7);
    const std::int64_t ng_idx = idx >> 3;
    const std::int64_t nt = ng_idx / num_groups;
    const std::int64_t g = ng_idx - nt * num_groups;
    const std::int64_t n_base = nt * kW4A16TileN;

    const __half* src_s = scales + ng_idx * static_cast<std::int64_t>(kW4A16ScalesPerTile) + gid * 8;
    const std::uint32_t z_word =
        HasZeroPoint ? zeros[ng_idx * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile) + gid] : 0u;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::int64_t n = n_base + j * 8 + gid;
      if (n < out_features) {
        scales_ng_out[n * num_groups + g] = src_s[j];
        zeros_ng_out[n * num_groups + g] =
            HasZeroPoint ? unpack_w4a16_nibble(z_word, j)
                         : static_cast<std::uint8_t>(kW4A16SymZeroPoint);
      }
    }
  }
}

template <bool HasZeroPoint>
__global__ void w4a16_dequant_f16_kernel(const std::uint32_t* __restrict__ qweight,
                                         const __half* __restrict__ scales,
                                         const std::uint32_t* __restrict__ zeros,
                                         __half* __restrict__ out_f16, std::int64_t out_features,
                                         std::int64_t in_features, std::int64_t num_n_tiles,
                                         std::int64_t num_k_tiles, std::int64_t num_groups,
                                         int group_size) {
  const std::int64_t total_tiles = num_n_tiles * num_k_tiles;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
  const int gid = lane >> 2;
  const int tid = lane & 3;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(kWarpsPerBlock);

  for (std::int64_t tile_idx =
           static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
       tile_idx < total_tiles; tile_idx += stride) {
    const std::int64_t nt = tile_idx / num_k_tiles;
    const std::int64_t kt = tile_idx - nt * num_k_tiles;
    const std::int64_t n_base = nt * kW4A16TileN;
    const std::int64_t k_base = kt * kW4A16TileK;
    const std::int64_t g = k_base / group_size;

    const uint4* tile_u4 = reinterpret_cast<const uint4*>(
        qweight + tile_idx * static_cast<std::int64_t>(kW4A16WordsPerTile));
    const uint4 packed = tile_u4[lane];
    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

    const std::int64_t ng_idx = nt * num_groups + g;
    const uint4* scale_u4 = reinterpret_cast<const uint4*>(
        scales + ng_idx * static_cast<std::int64_t>(kW4A16ScalesPerTile));
    const uint4 s_vec = scale_u4[gid];
    const __half2 s_pairs[4] = {u32_as_half2(s_vec.x), u32_as_half2(s_vec.y),
                                u32_as_half2(s_vec.z), u32_as_half2(s_vec.w)};

    const std::uint32_t z_word =
        HasZeroPoint ? zeros[ng_idx * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile) + gid] : 0u;

    const std::int64_t k0 = k_base + 2 * tid;
    const std::int64_t k1 = k0 + 1;
    const std::int64_t k2 = k0 + 8;
    const std::int64_t k3 = k2 + 1;

#pragma unroll
    for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
      const std::uint32_t zp0 = HasZeroPoint ? ((z_word >> (sub_n * 8)) & 0xFu) : kW4A16SymZeroPoint;
      const std::uint32_t zp1 =
          HasZeroPoint ? ((z_word >> (sub_n * 8 + 4)) & 0xFu) : kW4A16SymZeroPoint;
      const W4A16DequantPairParams params =
          make_w4a16_dequant_pair_params<HasZeroPoint>(s_pairs[sub_n], zp0, zp1);

      __half2 h[4];
      dequant_w4a16_word_to_half2x4<HasZeroPoint>(words[sub_n], params, h);

      const std::int64_t n0 = n_base + sub_n * kW4A16SubTileN + gid;
      const std::int64_t n1 = n0 + 8;

      if (n0 < out_features) {
        __half* row0 = out_f16 + n0 * in_features;
        if (k0 < in_features) row0[k0] = __low2half(h[0]);
        if (k1 < in_features) row0[k1] = __high2half(h[0]);
        if (k2 < in_features) row0[k2] = __low2half(h[1]);
        if (k3 < in_features) row0[k3] = __high2half(h[1]);
      }
      if (n1 < out_features) {
        __half* row1 = out_f16 + n1 * in_features;
        if (k0 < in_features) row1[k0] = __low2half(h[2]);
        if (k1 < in_features) row1[k1] = __high2half(h[2]);
        if (k2 < in_features) row1[k2] = __low2half(h[3]);
        if (k3 < in_features) row1[k3] = __high2half(h[3]);
      }
    }
  }
}

int choose_tile_grid_blocks(std::int64_t total_tiles) noexcept {
  const std::int64_t blocks = ceil_div_i64(total_tiles, kWarpsPerBlock);
  return static_cast<int>((std::max)(std::int64_t{1}, (std::min)(blocks, kMaxGridDimX)));
}

int choose_gid_grid_blocks(std::int64_t total_gids) noexcept {
  const std::int64_t blocks = ceil_div_i64(total_gids, kThreadsPerBlock);
  return static_cast<int>((std::max)(std::int64_t{1}, (std::min)(blocks, kMaxGridDimX)));
}

}  // namespace

void launch_w4a16_pack(const std::uint8_t* q_nk, const __half* scales_ng,
                       const std::uint8_t* zeros_ng, std::uint32_t* qweight_out,
                       __half* scales_out, std::uint32_t* zeros_out, std::int64_t out_features,
                       std::int64_t in_features, int group_size, bool has_zero_point,
                       cudaStream_t stream) {
  const W4A16PackedShape s = compute_w4a16_packed_shape(out_features, in_features, group_size);
  BARYTE_CHECK(q_nk != nullptr && scales_ng != nullptr,
               "launch_w4a16_pack requires non-null q_nk and scales_ng");
  BARYTE_CHECK(qweight_out != nullptr && scales_out != nullptr,
               "launch_w4a16_pack requires non-null qweight_out and scales_out");
  BARYTE_CHECK(is_aligned(qweight_out, 16u), "launch_w4a16_pack qweight_out must be 16B aligned");
  BARYTE_CHECK(is_aligned(scales_out, 16u), "launch_w4a16_pack scales_out must be 16B aligned");
  if (has_zero_point) {
    BARYTE_CHECK(zeros_ng != nullptr && zeros_out != nullptr,
                 "launch_w4a16_pack(has_zero_point=true) requires non-null zeros_ng and zeros_out");
  }

  const int weight_blocks = choose_tile_grid_blocks(s.num_n_tiles * s.num_k_tiles);
  const int scale_blocks = choose_gid_grid_blocks(s.num_n_tiles * s.num_groups * 8);

  if (has_zero_point) {
    w4a16_pack_weights_kernel<true><<<weight_blocks, kThreadsPerBlock, 0, stream>>>(
        q_nk, qweight_out, out_features, in_features, s.num_n_tiles, s.num_k_tiles);
    BARYTE_CUDA_CHECK(cudaGetLastError());
    w4a16_pack_scales_zeros_kernel<true><<<scale_blocks, kThreadsPerBlock, 0, stream>>>(
        scales_ng, zeros_ng, scales_out, zeros_out, out_features, s.num_n_tiles, s.num_groups);
    BARYTE_CUDA_CHECK(cudaGetLastError());
  } else {
    w4a16_pack_weights_kernel<false><<<weight_blocks, kThreadsPerBlock, 0, stream>>>(
        q_nk, qweight_out, out_features, in_features, s.num_n_tiles, s.num_k_tiles);
    BARYTE_CUDA_CHECK(cudaGetLastError());
    w4a16_pack_scales_zeros_kernel<false><<<scale_blocks, kThreadsPerBlock, 0, stream>>>(
        scales_ng, nullptr, scales_out, nullptr, out_features, s.num_n_tiles, s.num_groups);
    BARYTE_CUDA_CHECK(cudaGetLastError());
  }
}

void launch_w4a16_unpack_raw(const std::uint32_t* qweight, const __half* scales,
                             const std::uint32_t* zeros, std::uint8_t* q_nk_out,
                             __half* scales_ng_out, std::uint8_t* zeros_ng_out,
                             std::int64_t out_features, std::int64_t in_features, int group_size,
                             bool has_zero_point, cudaStream_t stream) {
  const W4A16PackedShape s = compute_w4a16_packed_shape(out_features, in_features, group_size);
  BARYTE_CHECK(qweight != nullptr && scales != nullptr,
               "launch_w4a16_unpack_raw requires non-null qweight and scales");
  BARYTE_CHECK(q_nk_out != nullptr && scales_ng_out != nullptr && zeros_ng_out != nullptr,
               "launch_w4a16_unpack_raw requires non-null outputs");
  BARYTE_CHECK(is_aligned(qweight, 16u), "launch_w4a16_unpack_raw qweight must be 16B aligned");
  BARYTE_CHECK(is_aligned(scales, 16u), "launch_w4a16_unpack_raw scales must be 16B aligned");
  if (has_zero_point) {
    BARYTE_CHECK(zeros != nullptr,
                 "launch_w4a16_unpack_raw(has_zero_point=true) requires non-null zeros");
  }

  const int weight_blocks = choose_tile_grid_blocks(s.num_n_tiles * s.num_k_tiles);
  const int scale_blocks = choose_gid_grid_blocks(s.num_n_tiles * s.num_groups * 8);

  w4a16_unpack_weights_raw_kernel<<<weight_blocks, kThreadsPerBlock, 0, stream>>>(
      qweight, q_nk_out, out_features, in_features, s.num_n_tiles, s.num_k_tiles);
  BARYTE_CUDA_CHECK(cudaGetLastError());

  if (has_zero_point) {
    w4a16_unpack_scales_zeros_kernel<true><<<scale_blocks, kThreadsPerBlock, 0, stream>>>(
        scales, zeros, scales_ng_out, zeros_ng_out, out_features, s.num_n_tiles, s.num_groups);
  } else {
    w4a16_unpack_scales_zeros_kernel<false><<<scale_blocks, kThreadsPerBlock, 0, stream>>>(
        scales, nullptr, scales_ng_out, zeros_ng_out, out_features, s.num_n_tiles, s.num_groups);
  }
  BARYTE_CUDA_CHECK(cudaGetLastError());
}

void launch_w4a16_dequant_f16(const std::uint32_t* qweight, const __half* scales,
                              const std::uint32_t* zeros, __half* out_f16,
                              std::int64_t out_features, std::int64_t in_features, int group_size,
                              bool has_zero_point, cudaStream_t stream) {
  const W4A16PackedShape s = compute_w4a16_packed_shape(out_features, in_features, group_size);
  BARYTE_CHECK(qweight != nullptr && scales != nullptr && out_f16 != nullptr,
               "launch_w4a16_dequant_f16 requires non-null qweight, scales, and out_f16");
  BARYTE_CHECK(is_aligned(qweight, 16u), "launch_w4a16_dequant_f16 qweight must be 16B aligned");
  BARYTE_CHECK(is_aligned(scales, 16u), "launch_w4a16_dequant_f16 scales must be 16B aligned");
  if (has_zero_point) {
    BARYTE_CHECK(zeros != nullptr,
                 "launch_w4a16_dequant_f16(has_zero_point=true) requires non-null zeros");
  }

  const int blocks = choose_tile_grid_blocks(s.num_n_tiles * s.num_k_tiles);
  if (has_zero_point) {
    w4a16_dequant_f16_kernel<true><<<blocks, kThreadsPerBlock, 0, stream>>>(
        qweight, scales, zeros, out_f16, out_features, in_features, s.num_n_tiles, s.num_k_tiles,
        s.num_groups, group_size);
  } else {
    w4a16_dequant_f16_kernel<false><<<blocks, kThreadsPerBlock, 0, stream>>>(
        qweight, scales, nullptr, out_f16, out_features, in_features, s.num_n_tiles, s.num_k_tiles,
        s.num_groups, group_size);
  }
  BARYTE_CUDA_CHECK(cudaGetLastError());
}

}  // namespace baryte::kernels
