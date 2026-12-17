#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

/**
 * @brief Non-owning view into precomputed FP32 RoPE cos/sin tables `[max_seq_len, rotary_dim / 2]`.
 */
struct RopeTablesView {
  const float* cos_table{nullptr};
  const float* sin_table{nullptr};
  std::int64_t max_seq_len{0};
  std::int64_t rotary_dim{0};
  double rope_theta{0.0};

  [[nodiscard]] bool empty() const noexcept {
    return cos_table == nullptr || sin_table == nullptr || max_seq_len <= 0 || rotary_dim <= 0;
  }
};

/**
 * @brief Precomputes FP32 NeoX RoPE cos/sin tables `[max_seq_len, rotary_dim / 2]` in FP64.
 *
 * Computes `inv_freq[i] = 1.0 / pow(rope_theta, 2.0 * i / rotary_dim)` and `sincos(pos * inv_freq)`
 * in FP64 once at load time, storing FP32 outputs for bit-exact parity with on-the-fly FP64 RoPE.
 */
void launch_build_rope_tables_f32(float* cos_table, float* sin_table, std::int64_t max_seq_len,
                                  std::int64_t rotary_dim, double rope_theta, cudaStream_t stream);

/**
 * @brief NeoX (`rotate_half`) Rotary Positional Embedding (RoPE) on FP16 Q and K using on-the-fly
 *        FP64 frequency/trig evaluation.
 *
 * Matches Hugging Face `Olmoe` and `Qwen3Moe` rotary layouts:
 * - Requires `rotary_dim > 0`, `rotary_dim % 2 == 0`, `rotary_dim <= head_dim`, `rope_theta > 0.0`.
 * - Supports in-place execution (`q_out == q_in`, `k_out == k_in`), K-omitted calls
 *   (`k_in == nullptr && k_out == nullptr && num_kv_heads == 0`), and strided QKV views
 *   (`q_token_stride == 0` defaults to `num_q_heads * head_dim`; `k_token_stride == 0` defaults to
 *   `num_kv_heads * head_dim`).
 */
void launch_rope_f16(const __half* q_in, const __half* k_in, const std::int64_t* positions,
                     __half* q_out, __half* k_out, std::int64_t num_tokens,
                     std::int64_t num_q_heads, std::int64_t num_kv_heads, std::int64_t head_dim,
                     std::int64_t rotary_dim, double rope_theta, cudaStream_t stream,
                     std::int64_t q_token_stride = 0, std::int64_t k_token_stride = 0);

/**
 * @brief NeoX (`rotate_half`) FP16 RoPE using precomputed FP32 cos/sin tables
 *        `[max_seq_len, rotary_dim / 2]`.
 *
 * Bounds contract (zero host sync, CUDA-Graph safe):
 * - Every `positions[t]` should satisfy `0 <= positions[t] < max_seq_len`.
 * - Any out-of-range device position never reads out-of-bounds memory and propagates `NaN` into
 *   the rotated channels `[0, rotary_dim)` so invalid positions fail loudly downstream.
 * - Supports in-place execution, K-omitted calls, and strided QKV views via `q_token_stride` /
 *   `k_token_stride` (`0` = contiguous default).
 */
void launch_rope_with_tables_f16(const __half* q_in, const __half* k_in,
                                 const std::int64_t* positions, const float* cos_table,
                                 const float* sin_table, std::int64_t max_seq_len, __half* q_out,
                                 __half* k_out, std::int64_t num_tokens, std::int64_t num_q_heads,
                                 std::int64_t num_kv_heads, std::int64_t head_dim,
                                 std::int64_t rotary_dim, cudaStream_t stream,
                                 std::int64_t q_token_stride = 0, std::int64_t k_token_stride = 0);

}  // namespace baryte::kernels
