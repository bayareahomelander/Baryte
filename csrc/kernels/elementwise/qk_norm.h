#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

/**
 * @brief Single-launch FP16 QK-Norm (RMSNorm on Q and K) accumulated in FP32.
 *
 * Normalizes Q `[num_tokens, num_q_heads * head_dim]` and K `[num_tokens, num_kv_heads * head_dim]`
 * in a single kernel launch. Supports in-place execution (`q_out == q_in`, `k_out == k_in`) and
 * strided QKV views via optional `q_token_stride` / `k_token_stride` (`0` = contiguous default).
 *
 * - `per_head == false` (OLMoE): RMSNorm across full `num_q_heads * head_dim` (`q_weight[q_dim]`)
 *   and `num_kv_heads * head_dim` (`k_weight[kv_dim]`).
 * - `per_head == true` (Qwen3-MoE): RMSNorm independently per head across `head_dim`
 *   (`q_weight[head_dim]`, `k_weight[head_dim]`).
 */
void launch_qk_norm_f16(const __half* q_in, const __half* k_in, const __half* q_weight,
                        const __half* k_weight, __half* q_out, __half* k_out,
                        std::int64_t num_tokens, std::int64_t num_q_heads,
                        std::int64_t num_kv_heads, std::int64_t head_dim, float eps, bool per_head,
                        cudaStream_t stream, std::int64_t q_token_stride = 0,
                        std::int64_t k_token_stride = 0);

}  // namespace baryte::kernels
