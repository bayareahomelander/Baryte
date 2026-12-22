#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {

/**
 * @brief Canonical Baryte W4A16 packed tile format (`baryte_w4a16_v1`) specification.
 *
 * Logical weight `W` has shape `[N, K]` (`N = out_features`, `K = in_features`), quantized
 * along `K` in groups of `kW4A16GroupSize = 128`.
 *
 * Tile dimensions:
 *   - `kW4A16TileN = 64` (4 adjacent `16`-wide subtiles, `sub_n in 0..3`)
 *   - `kW4A16TileK = 16` (`8` K-tiles per quantization group of `128`)
 *   - `padded_n = align_up(N, 64)`, `num_n_tiles = padded_n / 64`
 *   - `padded_k = align_up(K, group_size)`, `num_groups = padded_k / group_size`,
 *     `num_k_tiles = padded_k / 16`
 *
 * Tensor layouts (stored as `int32` in safetensors/PyTorch, interpreted as `uint32_t` bits):
 *   1. `qweight`: `[num_n_tiles, num_k_tiles, 128]` (`uint32_t`, 512 bytes = 32 `uint4` per tile).
 *      Inside tile `(nt, kt)`, thread `lane in 0..31` (`gid = lane >> 2 in 0..7`,
 *      `tid = lane & 3 in 0..3`) owns 4 consecutive words (`lane * 4 + sub_n`, one `uint4`).
 *      For each `sub_n in 0..3`, with:
 *        - `n0 = nt * 64 + sub_n * 16 + gid`, `n1 = n0 + 8`
 *        - `k0 = kt * 16 + 2 * tid`,     `k1 = k0 + 1`
 *        - `k2 = kt * 16 + 2 * tid + 8`, `k3 = k2 + 1`
 *      the 8 unsigned 4-bit weights (`0..15`) occupy nibbles:
 *        - nibble 0 (bits  0..3 ): `q[n0, k0]`   \ -> `h0 = (q[n0, k0], q[n0, k1])`
 *        - nibble 4 (bits 16..19): `q[n0, k1]`   /    (mma.m16n8k16 b0 / m16n8k8 k0..7 for n0)
 *        - nibble 1 (bits  4..7 ): `q[n0, k2]`   \ -> `h1 = (q[n0, k2], q[n0, k3])`
 *        - nibble 5 (bits 20..23): `q[n0, k3]`   /    (mma.m16n8k16 b1 / m16n8k8 k8..15 for n0)
 *        - nibble 2 (bits  8..11): `q[n1, k0]`   \ -> `h2 = (q[n1, k0], q[n1, k1])`
 *        - nibble 6 (bits 24..27): `q[n1, k1]`   /    (mma.m16n8k16 b0 / m16n8k8 k0..7 for n1)
 *        - nibble 3 (bits 12..15): `q[n1, k2]`   \ -> `h3 = (q[n1, k2], q[n1, k3])`
 *        - nibble 7 (bits 28..31): `q[n1, k3]`   /    (mma.m16n8k16 b1 / m16n8k8 k8..15 for n1)
 *   2. `scales`: `[num_n_tiles, num_groups, 64]` (`__half`, 128 bytes per tile-group).
 *      Lane-grouped as `scales[nt, g, gid * 8 + j] = scale[nt * 64 + j * 8 + gid, g]` for
 *      `gid in 0..7, j in 0..7`. One `uint4` load per `gid` fetches all 8 scales as `half2[4]`,
 *      with each `half2` holding `(s[n0], s[n1])` for `sub_n = 0..3`.
 *   3. `qzeros` (asymmetric `W4A16_ASYM` only): `[num_n_tiles, num_groups, 8]` (`uint32_t`,
 *      32 bytes per tile-group). `qzeros[nt, g, gid]` packs `zp[nt * 64 + j * 8 + gid, g]` in
 *      nibble `j` (bits `4*j .. 4*j+3`).
 *   4. Interleaved `W_gate`/`W_up` (Phase 3 `D3.3`): block-8 row interleaving
 *      `[gate[8*b..8*b+7], up[8*b..8*b+7], ...]` maps `gate[i]` to `n0` and `up[i]` to `n1`
 *      inside the same `uint32_t` word, enabling zero-shuffle fused FP32 SwiGLU in both GEMV
 *      and `m16n8k16`/`m16n8k8` GEMM.
 */
inline constexpr int kW4A16Bits = 4;
inline constexpr int kW4A16GroupSize = 128;
inline constexpr int kW4A16TileK = 16;
inline constexpr int kW4A16TileN = 64;
inline constexpr int kW4A16SubTileN = 16;
inline constexpr int kW4A16SubTilesPerTile = kW4A16TileN / kW4A16SubTileN;  // 4
inline constexpr int kW4A16WordsPerTile = kWarpSize * kW4A16SubTilesPerTile;  // 128 (512 bytes)
inline constexpr int kW4A16ScalesPerTile = kW4A16TileN;                       // 64 (128 bytes)
inline constexpr int kW4A16ZeroWordsPerTile = kW4A16TileN / 8;                // 8 (32 bytes)
inline constexpr std::uint32_t kW4A16SymZeroPoint = 8u;
inline constexpr int kW4A16GateUpInterleaveBlock = 8;
inline constexpr const char* kW4A16FormatName = "baryte_w4a16_v1";

struct W4A16PackedShape {
  std::int64_t out_features{0};
  std::int64_t in_features{0};
  int group_size{kW4A16GroupSize};
  std::int64_t padded_n{0};
  std::int64_t padded_k{0};
  std::int64_t num_n_tiles{0};
  std::int64_t num_k_tiles{0};
  std::int64_t num_groups{0};
  std::int64_t qweight_words{0};
  std::int64_t scales_elems{0};
  std::int64_t zeros_words{0};
};

[[nodiscard]] __host__ __device__ constexpr std::int64_t w4a16_num_n_tiles(
    std::int64_t out_features) noexcept {
  return ceil_div_i64(out_features, kW4A16TileN);
}

[[nodiscard]] __host__ __device__ constexpr std::int64_t w4a16_num_groups(
    std::int64_t in_features, int group_size = kW4A16GroupSize) noexcept {
  return ceil_div_i64(in_features, group_size);
}

[[nodiscard]] __host__ __device__ constexpr std::int64_t w4a16_padded_n(
    std::int64_t out_features) noexcept {
  return w4a16_num_n_tiles(out_features) * kW4A16TileN;
}

[[nodiscard]] __host__ __device__ constexpr std::int64_t w4a16_padded_k(
    std::int64_t in_features, int group_size = kW4A16GroupSize) noexcept {
  return w4a16_num_groups(in_features, group_size) * group_size;
}

[[nodiscard]] inline W4A16PackedShape compute_w4a16_packed_shape(
    std::int64_t out_features, std::int64_t in_features, int group_size = kW4A16GroupSize) {
  BARYTE_CHECK(out_features > 0 && in_features > 0,
               "W4A16 packed shape requires positive out_features and in_features");
  BARYTE_CHECK(group_size == kW4A16GroupSize,
               "W4A16 canonical layout currently requires group_size == 128");
  BARYTE_CHECK(out_features <= (std::numeric_limits<std::int64_t>::max)() - (kW4A16TileN - 1),
               "W4A16 out_features padding overflow");
  BARYTE_CHECK(in_features <= (std::numeric_limits<std::int64_t>::max)() - (group_size - 1),
               "W4A16 in_features padding overflow");

  W4A16PackedShape s{};
  s.out_features = out_features;
  s.in_features = in_features;
  s.group_size = group_size;
  s.num_n_tiles = w4a16_num_n_tiles(out_features);
  s.num_groups = w4a16_num_groups(in_features, group_size);
  s.padded_n = checked_mul_i64(s.num_n_tiles, kW4A16TileN, "W4A16 padded_n overflow");
  s.padded_k = checked_mul_i64(s.num_groups, group_size, "W4A16 padded_k overflow");
  s.num_k_tiles = s.padded_k / kW4A16TileK;

  const std::int64_t nk_tiles =
      checked_mul_i64(s.num_n_tiles, s.num_k_tiles, "W4A16 tile count overflow");
  s.qweight_words = checked_mul_i64(nk_tiles, kW4A16WordsPerTile, "W4A16 qweight_words overflow");

  const std::int64_t ng_tiles =
      checked_mul_i64(s.num_n_tiles, s.num_groups, "W4A16 scale tile count overflow");
  s.scales_elems = checked_mul_i64(ng_tiles, kW4A16ScalesPerTile, "W4A16 scales_elems overflow");
  s.zeros_words = checked_mul_i64(ng_tiles, kW4A16ZeroWordsPerTile, "W4A16 zeros_words overflow");
  return s;
}

[[nodiscard]] __host__ __device__ constexpr std::uint32_t pack_w4a16_word(
    std::uint32_t q_n0_k0, std::uint32_t q_n0_k2, std::uint32_t q_n1_k0, std::uint32_t q_n1_k2,
    std::uint32_t q_n0_k1, std::uint32_t q_n0_k3, std::uint32_t q_n1_k1,
    std::uint32_t q_n1_k3) noexcept {
  return ((q_n0_k0 & 0xFu) << 0u) | ((q_n0_k2 & 0xFu) << 4u) | ((q_n1_k0 & 0xFu) << 8u) |
         ((q_n1_k2 & 0xFu) << 12u) | ((q_n0_k1 & 0xFu) << 16u) | ((q_n0_k3 & 0xFu) << 20u) |
         ((q_n1_k1 & 0xFu) << 24u) | ((q_n1_k3 & 0xFu) << 28u);
}

[[nodiscard]] __host__ __device__ constexpr std::uint8_t unpack_w4a16_nibble(
    std::uint32_t word, int nibble_idx) noexcept {
  return static_cast<std::uint8_t>((word >> (nibble_idx * 4)) & 0xFu);
}

[[nodiscard]] inline __half make_fp16_zero() noexcept {
  __half_raw raw{};
  raw.x = 0u;
  return __half(raw);
}

[[nodiscard]] inline __half dequant_w4a16_scalar_cpu(std::uint8_t q_val, std::uint8_t zp_val,
                                                     __half scale) noexcept {
  const float diff = static_cast<float>(static_cast<int>(q_val) - static_cast<int>(zp_val));
  return __float2half_rn(diff * __half2float(scale));
}

/**
 * @brief Exact CPU reference packer for canonical `baryte_w4a16_v1` layout.
 *
 * Inputs:
 *   - `q_nk`: row-major `[out_features, in_features]` unsigned 4-bit integers in `[0, 15]`.
 *   - `scales_ng`: row-major `[out_features, num_groups]` FP16 scales.
 *   - `zeros_ng`: row-major `[out_features, num_groups]` unsigned 4-bit integers in `[0, 15]`
 *     when `has_zero_point == true` (must be `nullptr` when `has_zero_point == false`).
 */
inline void pack_w4a16_cpu(const std::uint8_t* q_nk, const __half* scales_ng,
                           const std::uint8_t* zeros_ng, std::int64_t out_features,
                           std::int64_t in_features, int group_size, bool has_zero_point,
                           std::uint32_t* qweight_out, __half* scales_out,
                           std::uint32_t* zeros_out) {
  const W4A16PackedShape s = compute_w4a16_packed_shape(out_features, in_features, group_size);
  BARYTE_CHECK(q_nk != nullptr && scales_ng != nullptr,
               "pack_w4a16_cpu requires non-null q_nk and scales_ng");
  BARYTE_CHECK(qweight_out != nullptr && scales_out != nullptr,
               "pack_w4a16_cpu requires non-null qweight_out and scales_out");
  if (has_zero_point) {
    BARYTE_CHECK(zeros_ng != nullptr && zeros_out != nullptr,
                 "pack_w4a16_cpu(has_zero_point=true) requires non-null zeros_ng and zeros_out");
  }

  const std::uint8_t pad_q = has_zero_point ? static_cast<std::uint8_t>(0u)
                                            : static_cast<std::uint8_t>(kW4A16SymZeroPoint);
  auto fetch_q = [&](std::int64_t n, std::int64_t k) -> std::uint32_t {
    if (n >= out_features || k >= in_features) {
      return pad_q;
    }
    const std::uint8_t v = q_nk[n * in_features + k];
    BARYTE_CHECK(v <= 15u, "pack_w4a16_cpu weight value exceeds 4-bit range [0, 15]");
    return static_cast<std::uint32_t>(v);
  };

  for (std::int64_t nt = 0; nt < s.num_n_tiles; ++nt) {
    const std::int64_t n_base = nt * kW4A16TileN;
    for (std::int64_t kt = 0; kt < s.num_k_tiles; ++kt) {
      const std::int64_t k_base = kt * kW4A16TileK;
      std::uint32_t* tile_dst =
          qweight_out + (nt * s.num_k_tiles + kt) * static_cast<std::int64_t>(kW4A16WordsPerTile);
      for (int lane = 0; lane < kWarpSize; ++lane) {
        const int gid = lane >> 2;
        const int tid = lane & 3;
        const std::int64_t k0 = k_base + 2 * tid;
        const std::int64_t k1 = k0 + 1;
        const std::int64_t k2 = k0 + 8;
        const std::int64_t k3 = k2 + 1;
        for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
          const std::int64_t n0 = n_base + sub_n * kW4A16SubTileN + gid;
          const std::int64_t n1 = n0 + 8;
          tile_dst[lane * kW4A16SubTilesPerTile + sub_n] =
              pack_w4a16_word(fetch_q(n0, k0), fetch_q(n0, k2), fetch_q(n1, k0), fetch_q(n1, k2),
                              fetch_q(n0, k1), fetch_q(n0, k3), fetch_q(n1, k1), fetch_q(n1, k3));
        }
      }
    }

    const __half zero_f16 = make_fp16_zero();
    for (std::int64_t g = 0; g < s.num_groups; ++g) {
      __half* scale_dst =
          scales_out + (nt * s.num_groups + g) * static_cast<std::int64_t>(kW4A16ScalesPerTile);
      std::uint32_t* zero_dst =
          has_zero_point
              ? zeros_out +
                    (nt * s.num_groups + g) * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile)
              : nullptr;

      for (int gid = 0; gid < 8; ++gid) {
        std::uint32_t z_word = 0u;
        for (int j = 0; j < 8; ++j) {
          const std::int64_t n = n_base + j * 8 + gid;
          if (n < out_features) {
            scale_dst[gid * 8 + j] = scales_ng[n * s.num_groups + g];
            if (has_zero_point) {
              const std::uint8_t zv = zeros_ng[n * s.num_groups + g];
              BARYTE_CHECK(zv <= 15u, "pack_w4a16_cpu zero-point exceeds 4-bit range [0, 15]");
              z_word |= (static_cast<std::uint32_t>(zv) << (4 * j));
            }
          } else {
            scale_dst[gid * 8 + j] = zero_f16;
          }
        }
        if (has_zero_point) {
          zero_dst[gid] = z_word;
        }
      }
    }
  }
}

/**
 * @brief Host pointers to one packed matrix (`zeros == nullptr` for W4A16_SYM).
 */
template <typename Word, typename Scale>
struct W4A16HostView {
  Word* qweight{nullptr};
  Scale* scales{nullptr};
  Word* zeros{nullptr};
};

/**
 * @brief Weaves packed `[I, K]` gate and up weights into the packed `[2 * I, K]` interleaved layout.
 *
 * Moves codes, scales and zero points without requantizing. The result is bit-identical to packing
 * the row-interleaved matrix, padding included. Output block `2 * b` is gate rows
 * `8 * b..8 * b + 7` and `2 * b + 1` is the same rows of up, so each output word joins one half of
 * a gate word with the same half of the matching up word.
 */
inline void interleave_packed_gate_up_cpu(
    const W4A16HostView<const std::uint32_t, const __half>& gate,
    const W4A16HostView<const std::uint32_t, const __half>& up, std::int64_t intermediate_size,
    std::int64_t in_features, const W4A16HostView<std::uint32_t, __half>& out) {
  BARYTE_CHECK(intermediate_size > 0 && intermediate_size % kW4A16GateUpInterleaveBlock == 0,
               "interleave_packed_gate_up_cpu requires intermediate_size divisible by 8");
  BARYTE_CHECK(gate.qweight && gate.scales && up.qweight && up.scales && out.qweight && out.scales,
               "interleave_packed_gate_up_cpu requires non-null weights and scales");
  BARYTE_CHECK(!gate.zeros == !up.zeros && !gate.zeros == !out.zeros,
               "interleave_packed_gate_up_cpu requires matching zero-point presence");
  const W4A16PackedShape d = compute_w4a16_packed_shape(2 * intermediate_size, in_features);
  constexpr std::uint32_t kHalf = 0x00ff00ffu;  // the four nibbles of row n0

  for (std::int64_t nt = 0; nt < d.num_n_tiles; ++nt) {
    for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
      const std::int64_t block = nt * kW4A16SubTilesPerTile + sub_n;
      const std::int64_t src_nt = block / 8;
      const int j = static_cast<int>(block % 8);

      const std::int64_t src_words = src_nt * d.num_k_tiles * kW4A16WordsPerTile + j / 2;
      const std::int64_t dst_words = nt * d.num_k_tiles * kW4A16WordsPerTile + sub_n;
      const int shift = 8 * (j % 2);
      for (std::int64_t i = 0; i < d.num_k_tiles * kWarpSize; ++i) {
        const std::int64_t w = i * kW4A16SubTilesPerTile;
        out.qweight[dst_words + w] = ((gate.qweight[src_words + w] >> shift) & kHalf) |
                                     (((up.qweight[src_words + w] >> shift) & kHalf) << 8);
      }

      for (std::int64_t i = 0; i < d.num_groups * 8; ++i) {
        const std::int64_t src = src_nt * d.num_groups * 8 + i;
        const std::int64_t dst = nt * d.num_groups * 8 + i;
        out.scales[dst * 8 + 2 * sub_n] = gate.scales[src * 8 + j];
        out.scales[dst * 8 + 2 * sub_n + 1] = up.scales[src * 8 + j];
        if (out.zeros) {
          const std::uint32_t pair = unpack_w4a16_nibble(gate.zeros[src], j) |
                                     (unpack_w4a16_nibble(up.zeros[src], j) << 4);
          out.zeros[dst] = (sub_n ? out.zeros[dst] : 0u) | (pair << (8 * sub_n));
        }
      }
    }
  }
}

/**
 * @brief Exact CPU reference unpacker and optional FP16 dequantizer for `baryte_w4a16_v1`.
 *
 * Any of `q_nk_out`, `scales_ng_out`, `zeros_ng_out`, or `dequant_f16_out` may be `nullptr`
 * if that output is not requested. When `has_zero_point == false`, `zeros_ng_out` (if non-null)
 * is populated with `kW4A16SymZeroPoint` (`8`).
 */
inline void unpack_w4a16_cpu(const std::uint32_t* qweight, const __half* scales,
                             const std::uint32_t* zeros, std::int64_t out_features,
                             std::int64_t in_features, int group_size, bool has_zero_point,
                             std::uint8_t* q_nk_out, __half* scales_ng_out,
                             std::uint8_t* zeros_ng_out, __half* dequant_f16_out) {
  const W4A16PackedShape s = compute_w4a16_packed_shape(out_features, in_features, group_size);
  BARYTE_CHECK(qweight != nullptr && scales != nullptr,
               "unpack_w4a16_cpu requires non-null qweight and scales");
  if (has_zero_point) {
    BARYTE_CHECK(zeros != nullptr,
                 "unpack_w4a16_cpu(has_zero_point=true) requires non-null zeros");
  }

  for (std::int64_t nt = 0; nt < s.num_n_tiles; ++nt) {
    const std::int64_t n_base = nt * kW4A16TileN;

    for (std::int64_t g = 0; g < s.num_groups; ++g) {
      const __half* scale_src =
          scales + (nt * s.num_groups + g) * static_cast<std::int64_t>(kW4A16ScalesPerTile);
      const std::uint32_t* zero_src =
          has_zero_point
              ? zeros + (nt * s.num_groups + g) * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile)
              : nullptr;
      for (int gid = 0; gid < 8; ++gid) {
        const std::uint32_t z_word = has_zero_point ? zero_src[gid] : 0u;
        for (int j = 0; j < 8; ++j) {
          const std::int64_t n = n_base + j * 8 + gid;
          if (n >= out_features) {
            continue;
          }
          if (scales_ng_out != nullptr) {
            scales_ng_out[n * s.num_groups + g] = scale_src[gid * 8 + j];
          }
          if (zeros_ng_out != nullptr) {
            zeros_ng_out[n * s.num_groups + g] =
                has_zero_point ? unpack_w4a16_nibble(z_word, j)
                               : static_cast<std::uint8_t>(kW4A16SymZeroPoint);
          }
        }
      }
    }

    if (q_nk_out == nullptr && dequant_f16_out == nullptr) {
      continue;
    }

    for (std::int64_t kt = 0; kt < s.num_k_tiles; ++kt) {
      const std::int64_t k_base = kt * kW4A16TileK;
      const std::int64_t g = k_base / group_size;
      const std::uint32_t* tile_src =
          qweight + (nt * s.num_k_tiles + kt) * static_cast<std::int64_t>(kW4A16WordsPerTile);
      const __half* scale_src =
          scales + (nt * s.num_groups + g) * static_cast<std::int64_t>(kW4A16ScalesPerTile);
      const std::uint32_t* zero_src =
          has_zero_point
              ? zeros + (nt * s.num_groups + g) * static_cast<std::int64_t>(kW4A16ZeroWordsPerTile)
              : nullptr;

      for (int lane = 0; lane < kWarpSize; ++lane) {
        const int gid = lane >> 2;
        const int tid = lane & 3;
        const std::int64_t k_coords[4] = {k_base + 2 * tid, k_base + 2 * tid + 1,
                                          k_base + 2 * tid + 8, k_base + 2 * tid + 9};
        const std::uint32_t z_word = has_zero_point ? zero_src[gid] : 0u;

        for (int sub_n = 0; sub_n < kW4A16SubTilesPerTile; ++sub_n) {
          const std::uint32_t word = tile_src[lane * kW4A16SubTilesPerTile + sub_n];
          const std::int64_t n_coords[2] = {n_base + sub_n * kW4A16SubTileN + gid,
                                            n_base + sub_n * kW4A16SubTileN + gid + 8};
          const __half s_pair[2] = {scale_src[gid * 8 + sub_n * 2],
                                    scale_src[gid * 8 + sub_n * 2 + 1]};
          const std::uint8_t z_pair[2] = {
              has_zero_point ? unpack_w4a16_nibble(z_word, sub_n * 2)
                             : static_cast<std::uint8_t>(kW4A16SymZeroPoint),
              has_zero_point ? unpack_w4a16_nibble(z_word, sub_n * 2 + 1)
                             : static_cast<std::uint8_t>(kW4A16SymZeroPoint)};
          // Nibble order: [0]=(n0,k0), [1]=(n0,k2), [2]=(n1,k0), [3]=(n1,k2),
          //               [4]=(n0,k1), [5]=(n0,k3), [6]=(n1,k1), [7]=(n1,k3)
          const std::uint8_t q_vals[2][4] = {
              {unpack_w4a16_nibble(word, 0), unpack_w4a16_nibble(word, 4),
               unpack_w4a16_nibble(word, 1), unpack_w4a16_nibble(word, 5)},
              {unpack_w4a16_nibble(word, 2), unpack_w4a16_nibble(word, 6),
               unpack_w4a16_nibble(word, 3), unpack_w4a16_nibble(word, 7)}};

          for (int ni = 0; ni < 2; ++ni) {
            const std::int64_t n = n_coords[ni];
            if (n >= out_features) {
              continue;
            }
            for (int ki = 0; ki < 4; ++ki) {
              const std::int64_t k = k_coords[ki];
              if (k >= in_features) {
                continue;
              }
              const std::int64_t idx = n * in_features + k;
              if (q_nk_out != nullptr) {
                q_nk_out[idx] = q_vals[ni][ki];
              }
              if (dequant_f16_out != nullptr) {
                dequant_f16_out[idx] = dequant_w4a16_scalar_cpu(q_vals[ni][ki], z_pair[ni], s_pair[ni]);
              }
            }
          }
        }
      }
    }
  }
}

/**
 * @brief Interleaves `gate[I, cols]` and `up[I, cols]` in blocks of `kW4A16GateUpInterleaveBlock`
 *        (8 rows) into `[2 * I, cols]` for Phase 3 fused SwiGLU MoE packing.
 */
template <typename T>
inline void interleave_gate_up_rows_cpu(const T* gate, const T* up, T* out,
                                        std::int64_t intermediate_size, std::int64_t cols) {
  BARYTE_CHECK(intermediate_size > 0 && cols > 0,
               "interleave_gate_up_rows_cpu requires positive dimensions");
  BARYTE_CHECK((intermediate_size % kW4A16GateUpInterleaveBlock) == 0,
               "interleave_gate_up_rows_cpu requires intermediate_size divisible by 8");
  BARYTE_CHECK(gate != nullptr && up != nullptr && out != nullptr,
               "interleave_gate_up_rows_cpu requires non-null pointers");

  const std::int64_t num_blocks = intermediate_size / kW4A16GateUpInterleaveBlock;
  const std::size_t block_bytes =
      checked_mul_size(static_cast<std::size_t>(kW4A16GateUpInterleaveBlock),
                       checked_mul_size(static_cast<std::size_t>(cols), sizeof(T),
                                        "interleave_gate_up_rows_cpu row byte overflow"),
                       "interleave_gate_up_rows_cpu block byte overflow");
  const std::size_t block_elems =
      static_cast<std::size_t>(kW4A16GateUpInterleaveBlock) * static_cast<std::size_t>(cols);

  for (std::int64_t b = 0; b < num_blocks; ++b) {
    const std::size_t src_off = static_cast<std::size_t>(b) * block_elems;
    const std::size_t dst_gate_off = static_cast<std::size_t>(2 * b) * block_elems;
    const std::size_t dst_up_off = static_cast<std::size_t>(2 * b + 1) * block_elems;
    std::memcpy(out + dst_gate_off, gate + src_off, block_bytes);
    std::memcpy(out + dst_up_off, up + src_off, block_bytes);
  }
}

/**
 * @brief Inverse of `interleave_gate_up_rows_cpu`: splits block-8 interleaved `[2 * I, cols]`
 *        back into `gate[I, cols]` and `up[I, cols]`.
 */
template <typename T>
inline void deinterleave_gate_up_rows_cpu(const T* interleaved, T* gate_out, T* up_out,
                                          std::int64_t intermediate_size, std::int64_t cols) {
  BARYTE_CHECK(intermediate_size > 0 && cols > 0,
               "deinterleave_gate_up_rows_cpu requires positive dimensions");
  BARYTE_CHECK((intermediate_size % kW4A16GateUpInterleaveBlock) == 0,
               "deinterleave_gate_up_rows_cpu requires intermediate_size divisible by 8");
  BARYTE_CHECK(interleaved != nullptr && gate_out != nullptr && up_out != nullptr,
               "deinterleave_gate_up_rows_cpu requires non-null pointers");

  const std::int64_t num_blocks = intermediate_size / kW4A16GateUpInterleaveBlock;
  const std::size_t block_bytes =
      checked_mul_size(static_cast<std::size_t>(kW4A16GateUpInterleaveBlock),
                       checked_mul_size(static_cast<std::size_t>(cols), sizeof(T),
                                        "deinterleave_gate_up_rows_cpu row byte overflow"),
                       "deinterleave_gate_up_rows_cpu block byte overflow");
  const std::size_t block_elems =
      static_cast<std::size_t>(kW4A16GateUpInterleaveBlock) * static_cast<std::size_t>(cols);

  for (std::int64_t b = 0; b < num_blocks; ++b) {
    const std::size_t dst_off = static_cast<std::size_t>(b) * block_elems;
    const std::size_t src_gate_off = static_cast<std::size_t>(2 * b) * block_elems;
    const std::size_t src_up_off = static_cast<std::size_t>(2 * b + 1) * block_elems;
    std::memcpy(gate_out + dst_off, interleaved + src_gate_off, block_bytes);
    std::memcpy(up_out + dst_off, interleaved + src_up_off, block_bytes);
  }
}

}  // namespace baryte::kernels
