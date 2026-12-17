#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

/**
 * @brief Appends batched FP16 key/value projections into contiguous KV-cache buffers.
 *
 * Copies `k_new` and `v_new` of shape `[batch_size, num_tokens, num_kv_heads, head_dim]`
 * (with optional source token stride `kv_token_stride`; `0` defaults to `num_kv_heads * head_dim`
 * for tightly packed inputs, or `q_dim + 2 * kv_dim` for fused-QKV strided views)
 * into `k_cache` and `v_cache` of shape `[batch_size, max_seq_len, num_kv_heads, head_dim]`
 * at slice `[:, past_len : past_len + num_tokens, :, :]` in a single kernel launch.
 */
void launch_kv_cache_append_f16(const __half* k_new, const __half* v_new, __half* k_cache,
                                __half* v_cache, std::int64_t batch_size, std::int64_t num_tokens,
                                std::int64_t num_kv_heads, std::int64_t head_dim,
                                std::int64_t past_len, std::int64_t max_seq_len,
                                cudaStream_t stream, std::int64_t kv_token_stride = 0);

/**
 * @brief Reference FP16 MHA/GQA prefill attention with exact FP32 online softmax.
 *
 * Layouts:
 * - `q`: `[batch_size, q_len, num_q_heads, head_dim]` (with optional `q_token_stride`; `0`
 *   defaults to `num_q_heads * head_dim`)
 * - `out`: contiguous `[batch_size, q_len, num_q_heads, head_dim]`
 * - `k_cache`, `v_cache`: `[batch_size, kv_seq_stride, num_kv_heads, head_dim]`
 *   (first `kv_len` sequence positions active; `kv_seq_stride <= 0` resolves to `kv_len`)
 *
 * If `scale <= 0.0f`, defaults to `1.0f / sqrt(float(head_dim))`.
 * When `causal == true`, query token `t` attends to keys `0 .. min(kv_len - 1, past_len + t)`.
 * If no keys are visible (`kv_len == 0`), writes zeros to `out`.
 */
void launch_ref_prefill_attention_f16(const __half* q, const __half* k_cache,
                                      const __half* v_cache, __half* out, std::int64_t batch_size,
                                      std::int64_t q_len, std::int64_t kv_len,
                                      std::int64_t kv_seq_stride, std::int64_t past_len,
                                      std::int64_t num_q_heads, std::int64_t num_kv_heads,
                                      std::int64_t head_dim, float scale, bool causal,
                                      cudaStream_t stream, std::int64_t q_token_stride = 0);

/**
 * @brief Reference FP16 MHA/GQA single-token decode attention with exact FP32 online softmax.
 *
 * Layouts:
 * - `q`: `[batch_size, num_q_heads, head_dim]` (with optional `q_token_stride`; `0` defaults to
 *   `num_q_heads * head_dim`)
 * - `out`: contiguous `[batch_size, num_q_heads, head_dim]`
 * - `k_cache`, `v_cache`: `[batch_size, kv_seq_stride, num_kv_heads, head_dim]`
 *   (first `kv_len` sequence positions active; `kv_seq_stride <= 0` resolves to `kv_len`)
 *
 * If `scale <= 0.0f`, defaults to `1.0f / sqrt(float(head_dim))`.
 * If `kv_len == 0`, writes zeros to `out`.
 */
void launch_ref_decode_attention_f16(const __half* q, const __half* k_cache,
                                     const __half* v_cache, __half* out, std::int64_t batch_size,
                                     std::int64_t kv_len, std::int64_t kv_seq_stride,
                                     std::int64_t num_q_heads, std::int64_t num_kv_heads,
                                     std::int64_t head_dim, float scale, cudaStream_t stream,
                                     std::int64_t q_token_stride = 0);

}  // namespace baryte::kernels
