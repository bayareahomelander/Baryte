#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/cuda_check.h"
#include "core/tensor_view.h"

namespace baryte {

inline constexpr float kFp16MaxFinite = 65504.0f;

/**
 * @brief Losslessly widens an IEEE-754 BF16 bit pattern to FP32.
 */
[[nodiscard]] inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
  const std::uint32_t f32_bits = static_cast<std::uint32_t>(bits) << 16u;
  float value = 0.0f;
  std::memcpy(&value, &f32_bits, sizeof(value));
  return value;
}

/**
 * @brief Converts a single BF16 bit pattern to IEEE-754 binary16 (FP16) with round-to-nearest-even.
 *
 * Guarantees:
 * - Bit-exact for all finite BF16 values in `[2^-14, 65504]` (in fact down to `2^-17`) and `±0.0`.
 * - Absolute rounding error `<= 2^-25 (~2.98e-8 <= 3e-8)` on subnormals / underflow to signed zero.
 * - Throws `std::runtime_error` on any non-finite value (`NaN`, `±Inf`) or `|w| > 65504`.
 */
[[nodiscard]] inline std::uint16_t bf16_bits_to_f16_bits_checked(std::uint16_t bits,
                                                                 std::string_view tensor_name,
                                                                 std::size_t elem_idx) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits >> 15u) & 0x1u;
  const std::uint32_t exp = static_cast<std::uint32_t>(bits >> 7u) & 0xFFu;
  const std::uint32_t mant = static_cast<std::uint32_t>(bits) & 0x7Fu;

  if (exp == 0xFFu) {
    std::ostringstream oss;
    oss << "BF16->FP16 conversion failed for tensor '" << tensor_name << "' at index " << elem_idx
        << ": non-finite value (" << (mant != 0u ? "NaN" : (sign ? "-Inf" : "+Inf")) << ")";
    throw std::runtime_error(oss.str());
  }

  // Max representable BF16 with exp == 142 is (1 + 127/128) * 2^15 = 65280 <= 65504.
  // Min representable BF16 with exp == 143 is 1.0 * 2^16 = 65536 > 65504.
  if (exp >= 143u) {
    std::ostringstream oss;
    oss << "BF16->FP16 conversion failed for tensor '" << tensor_name << "' at index " << elem_idx
        << ": value " << bf16_bits_to_f32(bits) << " exceeds FP16 max finite magnitude ("
        << kFp16MaxFinite << ")";
    throw std::runtime_error(oss.str());
  }

  // Normal FP16 range: [2^-14, 65280]. BF16 has 7 mantissa bits vs FP16's 10 -> bit-exact.
  if (exp >= 113u) {
    const std::uint32_t f16_exp = exp - 112u;  // [1, 30]
    const std::uint32_t f16_mant = mant << 3u;
    return static_cast<std::uint16_t>((sign << 15u) | (f16_exp << 10u) | f16_mant);
  }

  // Subnormal / underflow range (|w| < 2^-14).
  // Half of smallest FP16 subnormal is 2^-25 (BF16 exp == 102, mant == 0).
  // Under RNE, 2^-25 ties to even (0), while any larger value rounds up to 2^-24 (0x0001).
  if (exp < 102u) {
    return static_cast<std::uint16_t>(sign << 15u);
  }

  const std::uint32_t sig = 0x80u | mant;  // [128, 255], value = sig * 2^(exp - 134)
  std::uint32_t f16_sub = 0u;
  if (exp >= 110u) {
    // Exact subnormal multiple of 2^-24 (max: 255 << 2 = 1020 < 1024).
    f16_sub = sig << (exp - 110u);
  } else {
    // shift in [1, 8]: round sig / 2^shift with IEEE-754 ties-to-even.
    const std::uint32_t shift = 110u - exp;
    const std::uint32_t quot = sig >> shift;
    const std::uint32_t rem = sig & ((1u << shift) - 1u);
    const std::uint32_t half = 1u << (shift - 1u);
    const bool round_up = (rem > half) || (rem == half && (quot & 1u) != 0u);
    f16_sub = quot + (round_up ? 1u : 0u);
  }

  return static_cast<std::uint16_t>((sign << 15u) | f16_sub);
}

/**
 * @brief Converts a contiguous BF16 host buffer into an FP16 host buffer with strict range checks.
 */
inline void convert_bf16_to_f16_host(const std::uint16_t* src, __half* dst, std::size_t numel,
                                     std::string_view tensor_name) {
  static_assert(sizeof(__half) == sizeof(std::uint16_t), "__half must be 2 bytes");
  for (std::size_t i = 0; i < numel; ++i) {
    __half_raw raw{};
    raw.x = bf16_bits_to_f16_bits_checked(src[i], tensor_name, i);
    dst[i] = __half(raw);
  }
}

/**
 * @brief Converts a validated F16 or BF16 `HostTensorView` into a host `std::vector<__half>`.
 */
inline void copy_or_convert_f16_bf16_to_host(const HostTensorView& tv, std::vector<__half>& dst) {
  const std::int64_t numel_i64 = tv.numel();
  if (numel_i64 < 0) {
    throw std::runtime_error("Tensor '" + tv.name + "' has negative element count");
  }
  const std::size_t numel = static_cast<std::size_t>(numel_i64);
  dst.resize(numel);
  if (numel == 0) {
    return;
  }
  if (!tv.valid()) {
    throw std::runtime_error("Tensor '" + tv.name + "' has null host pointer");
  }
  if (tv.dtype == DType::F16) {
    std::memcpy(dst.data(), tv.data, numel * sizeof(__half));
    return;
  }
  if (tv.dtype == DType::BF16) {
    convert_bf16_to_f16_host(tv.data_as<std::uint16_t>(), dst.data(), numel, tv.name);
    return;
  }
  throw std::runtime_error("Tensor '" + tv.name + "' has dtype " +
                           std::string(dtype_name(tv.dtype)) + ", expected F16 or BF16");
}

/**
 * @brief Uploads an F16 or BF16 host tensor to FP16 device storage.
 *
 * `F16` tensors are copied asynchronously directly from `tv.data` (zero-copy).
 * `BF16` tensors are validated and converted into `bf16_scratch`, uploaded on `stream`,
 * and synchronized on `stream` so `bf16_scratch` can be safely reused or destroyed immediately.
 */
inline void upload_f16_or_bf16_to_device(const HostTensorView& tv, void* dst_dev,
                                         std::vector<__half>& bf16_scratch, cudaStream_t stream) {
  if (tv.nbytes == 0) {
    return;
  }
  BARYTE_CHECK(tv.valid(), "Tensor '" + tv.name + "' has null host pointer");
  BARYTE_CHECK(dst_dev != nullptr, "Null device destination for tensor '" + tv.name + "'");

  if (tv.dtype == DType::F16) {
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(dst_dev, tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream));
    return;
  }
  if (tv.dtype == DType::BF16) {
    BARYTE_CHECK((tv.nbytes % sizeof(std::uint16_t)) == 0,
                 "BF16 tensor '" + tv.name + "' byte size is not a multiple of 2");
    const std::size_t numel = tv.nbytes / sizeof(std::uint16_t);
    bf16_scratch.resize(numel);
    convert_bf16_to_f16_host(tv.data_as<std::uint16_t>(), bf16_scratch.data(), numel, tv.name);
    BARYTE_CUDA_CHECK(
        cudaMemcpyAsync(dst_dev, bf16_scratch.data(), tv.nbytes, cudaMemcpyHostToDevice, stream));
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    return;
  }
  throw std::runtime_error("Tensor '" + tv.name + "' has dtype " +
                           std::string(dtype_name(tv.dtype)) + ", expected F16 or BF16");
}

}  // namespace baryte
