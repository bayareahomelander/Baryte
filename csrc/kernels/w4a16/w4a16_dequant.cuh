#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

#if defined(__CUDACC__)

/**
 * @brief PTX `lop3.b32` computing `(a & b) | c` (truth table `0xEA`).
 *
 * Supported natively on both Turing (`SM 7.5`) and Ada (`SM 8.9`).
 */
__device__ __forceinline__ std::uint32_t lop3_and_or_u32(std::uint32_t a, std::uint32_t b,
                                                         std::uint32_t c) {
  std::uint32_t out = 0u;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
  return out;
}

__device__ __forceinline__ __half2 u32_as_half2(std::uint32_t bits) {
  __half2 out{};
  memcpy(&out, &bits, sizeof(out));
  return out;
}

/**
 * @brief Builds exact FP16 `half2(1024 + zp, 1024 + zp)` bit pattern for `zp in [0, 15]`.
 */
__device__ __forceinline__ __half2 make_magic_sub_bias_f16x2(std::uint32_t zp) {
  const std::uint32_t z = zp & 0xFu;
  return u32_as_half2(0x64006400u | (z * 0x00010001u));
}

/**
 * @brief Builds exact FP16 `half2(-(64 + zp), -(64 + zp))` bit pattern for `zp in [0, 15]`.
 *
 * In IEEE-754 binary16, `0xD400` is `-64.0` (`exp = 21 -> 2^6`), where `1` in bit 4
 * (`0x0010`) adds `64 * 16 / 1024 = 1.0`. Thus `0xD400 | (zp << 4)` is bit-exact `-(64 + zp)`.
 */
__device__ __forceinline__ __half2 make_magic_fma_bias_f16x2(std::uint32_t zp) {
  const std::uint32_t z = zp & 0xFu;
  return u32_as_half2(0xD400D400u | ((z << 4u) * 0x00010001u));
}

/**
 * @brief Precomputed FP16 magic-bias constants for one pair of output columns `(n0, n1)`.
 *
 * Computed once per quantization group (`128` K-elements = `8` K-tiles) and reused across
 * all `8` K-tiles in `D2.2` GEMV and `D2.3`/`D2.4` Tensor-Core GEMM.
 */
struct W4A16DequantPairParams {
  __half2 scale_n0;
  __half2 scale_n1;
  __half2 sub_bias_n0;
  __half2 fma_bias_n0;
  __half2 sub_bias_n1;
  __half2 fma_bias_n1;
};

template <bool HasZeroPoint>
__device__ __forceinline__ W4A16DequantPairParams make_w4a16_dequant_pair_params(
    __half2 scale_n0_n1, std::uint32_t zp_n0, std::uint32_t zp_n1) {
  W4A16DequantPairParams p{};
  p.scale_n0 = __low2half2(scale_n0_n1);
  p.scale_n1 = __high2half2(scale_n0_n1);
  if constexpr (HasZeroPoint) {
    p.sub_bias_n0 = make_magic_sub_bias_f16x2(zp_n0);
    p.fma_bias_n0 = make_magic_fma_bias_f16x2(zp_n0);
    p.sub_bias_n1 = make_magic_sub_bias_f16x2(zp_n1);
    p.fma_bias_n1 = make_magic_fma_bias_f16x2(zp_n1);
  } else {
    static_cast<void>(zp_n0);
    static_cast<void>(zp_n1);
    // Symmetric INT4: zp == 8 -> 1024 + 8 = 0x6408, -(64 + 8) = -72.0 = 0xD480.
    p.sub_bias_n0 = u32_as_half2(0x64086408u);
    p.fma_bias_n0 = u32_as_half2(0xD480D480u);
    p.sub_bias_n1 = u32_as_half2(0x64086408u);
    p.fma_bias_n1 = u32_as_half2(0xD480D480u);
  }
  return p;
}

/**
 * @brief Dequantizes one canonical `baryte_w4a16_v1` `uint32_t` word (8× INT4) into 4× `half2`.
 *
 * Output order matches both `mma.sync.aligned.m16n8k16` (`SM 8.9`) and `m16n8k8` (`SM 7.5`):
 *   - `out[0]` = `(w[n0, k0], w[n0, k1])`
 *   - `out[1]` = `(w[n0, k2], w[n0, k3])`
 *   - `out[2]` = `(w[n1, k0], w[n1, k1])`
 *   - `out[3]` = `(w[n1, k2], w[n1, k3])`
 *
 * Bit-exact against `float2half_rn((int(q) - int(zp)) * float(scale))` for all `q, zp in [0, 15]`
 * and all finite FP16 `scale`.
 */
template <bool HasZeroPoint>
__device__ __forceinline__ void dequant_w4a16_word_to_half2x4(
    std::uint32_t q_word, const W4A16DequantPairParams& p, __half2 (&out)[4]) {
  constexpr std::uint32_t kMaskLo = 0x000F000Fu;
  constexpr std::uint32_t kMaskHi = 0x00F000F0u;
  constexpr std::uint32_t kMagicBase = 0x64006400u;  // half2(1024.0, 1024.0)
  const __half2 kInv16 = u32_as_half2(0x2C002C00u);  // half2(1/16, 1/16)

  const std::uint32_t q_hi = q_word >> 8u;

  const __half2 h0_raw = u32_as_half2(lop3_and_or_u32(q_word, kMaskLo, kMagicBase));
  const __half2 h1_raw = u32_as_half2(lop3_and_or_u32(q_word, kMaskHi, kMagicBase));
  const __half2 h2_raw = u32_as_half2(lop3_and_or_u32(q_hi, kMaskLo, kMagicBase));
  const __half2 h3_raw = u32_as_half2(lop3_and_or_u32(q_hi, kMaskHi, kMagicBase));

  const __half2 d0 = __hsub2(h0_raw, p.sub_bias_n0);
  const __half2 d1 = __hfma2(h1_raw, kInv16, p.fma_bias_n0);
  const __half2 d2 = __hsub2(h2_raw, p.sub_bias_n1);
  const __half2 d3 = __hfma2(h3_raw, kInv16, p.fma_bias_n1);

  out[0] = __hmul2(d0, p.scale_n0);
  out[1] = __hmul2(d1, p.scale_n0);
  out[2] = __hmul2(d2, p.scale_n1);
  out[3] = __hmul2(d3, p.scale_n1);
}

#endif  // defined(__CUDACC__)

}  // namespace baryte::kernels
