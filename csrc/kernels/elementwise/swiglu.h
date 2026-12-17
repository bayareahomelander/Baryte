#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

/**
 * @brief Elementwise FP16 SwiGLU accumulated in FP32: `out[i] = silu(gate[i]) * up[i]`.
 *
 * Where `silu(g) = g / (1.0f + expf(-g))`. Supports in-place execution (`out == gate` or
 * `out == up`).
 */
void launch_swiglu_f16(const __half* gate, const __half* up, __half* out, std::int64_t numel,
                       cudaStream_t stream);

/**
 * @brief Fused FP16 SwiGLU on concatenated `[gate, up]` rows of width `2 * intermediate_size`.
 *
 * For each row `r in [0, num_rows)` and column `c in [0, intermediate_size)`:
 *   g = gate_up[r, c], u = gate_up[r, intermediate_size + c]
 *   out[r, c] = half(silu(float(g)) * float(u))
 */
void launch_swiglu_fused_f16(const __half* gate_up, __half* out, std::int64_t num_rows,
                             std::int64_t intermediate_size, cudaStream_t stream);

/**
 * @brief Fused FP16 SwiGLU on block-8 interleaved `[gate, up]` rows of width `2 * intermediate_size`.
 *
 * For each row `r in [0, num_rows)`, block `b in [0, intermediate_size / 8)`, and `i in [0, 8)`:
 *   g = gate_up_interleaved[r, 16 * b + i]
 *   u = gate_up_interleaved[r, 16 * b + 8 + i]
 *   out[r, 8 * b + i] = half(silu(float(g)) * float(u))
 *
 * Requires `intermediate_size % 8 == 0` and non-overlapping input/output buffers.
 */
void launch_swiglu_interleaved_f16(const __half* gate_up_interleaved, __half* out,
                                   std::int64_t num_rows, std::int64_t intermediate_size,
                                   cudaStream_t stream);

}  // namespace baryte::kernels
