#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

inline constexpr int kOutputProjectionK = 256;  // `k` must be a multiple of this

// out[m, n] = x[m, k] @ weight[n, k]^T in FP16 with FP32 accumulation, made for the step from hidden states
// to logits: a weight far larger than any cache and few rows of x.
//
// Reads the weight once for up to 128 rows. More rows run in blocks of 128. A row of `out` depends on nothing
// but its row of `x`, bit for bit, so a NaN stays in its row and batches of other sizes give the same logits.
//
// `x` and `weight` need 16-byte alignment. Launches one kernel per block of rows and needs no workspace, so
// a CUDA graph can capture it.
void launch_output_projection_f16(const __half* x, const __half* weight, __half* out, std::int64_t m,
                                  std::int64_t n, std::int64_t k, cudaStream_t stream);

}  // namespace baryte::kernels
