#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

/**
 * @brief Elementwise FP32 vector addition: `out[i] = a[i] + b[i]`.
 */
void launch_vector_add_f32(const float* a, const float* b, float* out, std::int64_t numel,
                           cudaStream_t stream);

/**
 * @brief Elementwise FP16 vector addition accumulated in FP32: `out[i] = half(float(a[i]) + float(b[i]))`.
 */
void launch_vector_add_f16(const __half* a, const __half* b, __half* out, std::int64_t numel,
                           cudaStream_t stream);

}  // namespace baryte::kernels
