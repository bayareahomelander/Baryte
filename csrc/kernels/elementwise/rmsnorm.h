#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

/**
 * @brief Row-wise FP16 RMSNorm accumulated in FP32.
 *
 * For each row of length `hidden_size`:
 *   ms = mean(float(x[i])^2)
 *   inv_rms = rsqrtf(ms + eps)
 *   out[i] = half(float(weight[i]) * (float(x[i]) * inv_rms))
 *
 * Supports in-place execution (`out == x`) and arbitrary hidden dimensions.
 */
void launch_rmsnorm_f16(const __half* x, const __half* weight, __half* out, std::int64_t num_rows,
                        std::int64_t hidden_size, float eps, cudaStream_t stream);

}  // namespace baryte::kernels
