#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/cuda_memory.h"

namespace baryte::kernels {

/**
 * @brief Reusable grow-only device/host workspace for the reference FP16 Sparse-MoE layer.
 *
 * Callers using a shared `WorkspaceArena` can invoke `ensure_host_capacity(...)` and supply an
 * external 256-byte-aligned device scratch slice of at least `ref_moe_device_scratch_bytes(...)`
 * bytes to `launch_ref_moe_f16` without allocating per-buffer `DeviceBuffer`s here.
 */
struct RefMoeWorkspace {
  DeviceBuffer router_logits;      // [max_tokens * max_experts] __half
  DeviceBuffer topk_weights_dev;   // [max_tokens * max_top_k] float
  DeviceBuffer topk_ids_dev;       // [max_tokens * max_top_k] std::int32_t
  DeviceBuffer grouped_token_ids;  // [max_tokens * max_top_k] std::int32_t
  DeviceBuffer grouped_weights;    // [max_tokens * max_top_k] float
  DeviceBuffer expert_in;          // [max_tokens * max_hidden_size] __half
  DeviceBuffer expert_gate;        // [max_tokens * max_moe_intermediate_size] __half
  DeviceBuffer expert_up;          // [max_tokens * max_moe_intermediate_size] __half
  DeviceBuffer expert_out;         // [max_tokens * max_hidden_size] __half
  DeviceBuffer accum_f32;          // [max_tokens * max_hidden_size] float

  std::vector<std::int32_t> host_topk_ids;
  std::vector<float> host_topk_weights;
  std::vector<std::int32_t> host_expert_counts;
  std::vector<std::int32_t> host_expert_offsets;
  std::vector<std::int32_t> host_grouped_token_ids;
  std::vector<float> host_grouped_weights;

  void ensure_host_capacity(std::int64_t num_tokens, std::int64_t num_experts, std::int64_t top_k);

  void ensure_capacity(std::int64_t num_tokens, std::int64_t hidden_size,
                       std::int64_t moe_intermediate_size, std::int64_t num_experts,
                       std::int64_t top_k);

  [[nodiscard]] std::size_t device_bytes() const noexcept {
    return router_logits.size_bytes() + topk_weights_dev.size_bytes() +
           topk_ids_dev.size_bytes() + grouped_token_ids.size_bytes() +
           grouped_weights.size_bytes() + expert_in.size_bytes() + expert_gate.size_bytes() +
           expert_up.size_bytes() + expert_out.size_bytes() + accum_f32.size_bytes();
  }
};

/**
 * @brief Returns the minimum 256-byte-aligned aliased device scratch size required by
 *        `launch_ref_moe_f16` when running with an external arena slice.
 */
[[nodiscard]] std::size_t ref_moe_device_scratch_bytes(std::int64_t num_tokens,
                                                       std::int64_t hidden_size,
                                                       std::int64_t moe_intermediate_size,
                                                       std::int64_t num_experts,
                                                       std::int64_t top_k);

/**
 * @brief Numerically stable FP32 softmax + deterministic top-k selection over FP16 router logits.
 *
 * Layouts:
 * - `router_logits`: `[num_tokens, num_experts]` FP16
 * - `topk_weights`: `[num_tokens, top_k]` FP32 (descending; normalized to sum to 1 when
 *   `norm_topk_prob == true`)
 * - `topk_ids`: `[num_tokens, top_k]` int32 (ties broken deterministically by smaller index)
 */
void launch_ref_topk_softmax_f16(const __half* router_logits, float* topk_weights,
                                 std::int32_t* topk_ids, std::int64_t num_tokens,
                                 std::int64_t num_experts, std::int64_t top_k,
                                 bool norm_topk_prob, cudaStream_t stream);

/**
 * @brief Gathers FP16 token rows: `dst[i, :] = src[token_indices[i], :]` for `i in [0, count)`.
 */
void launch_ref_moe_gather_f16(const __half* src, const std::int32_t* token_indices,
                               __half* dst, std::int64_t count, std::int64_t hidden_size,
                               cudaStream_t stream);

/**
 * @brief Weighted scatter-add from FP16 expert outputs into an FP32 accumulator:
 *        `accum_f32[token_indices[i], :] += token_weights[i] * float(expert_out[i, :])`.
 *
 * Assumes `token_indices[0..count-1]` are unique within a single expert bucket (no atomics).
 */
void launch_ref_moe_scatter_add_f16_to_f32(const __half* expert_out,
                                           const std::int32_t* token_indices,
                                           const float* token_weights, float* accum_f32,
                                           std::int64_t count, std::int64_t hidden_size,
                                           cudaStream_t stream);

/**
 * @brief Elementwise FP32 -> FP16 round-to-nearest-even cast.
 */
void launch_cast_f32_to_f16(const float* src, __half* dst, std::int64_t numel,
                            cudaStream_t stream);

/**
 * @brief Reference naive FP16 Sparse-MoE layer (router GEMM -> top-k softmax -> per-expert
 *        cuBLAS Gate/Up + SwiGLU + Down -> FP32 weighted scatter-add -> FP16 cast).
 *
 * Layouts:
 * - `hidden_states`, `out`: `[num_tokens, hidden_size]` FP16 (supports in-place
 *   `out == hidden_states`)
 * - `router_weight`: `[num_experts, hidden_size]` FP16
 * - `w_gate`, `w_up`: `[num_experts, moe_intermediate_size, hidden_size]` FP16
 * - `w_down`: `[num_experts, hidden_size, moe_intermediate_size]` FP16
 * - `topk_weights_out` (optional): `[num_tokens, top_k]` FP32
 * - `topk_ids_out` (optional): `[num_tokens, top_k]` int32
 * - `external_device_scratch` (optional): 256-byte-aligned external arena scratch of at least
 *   `ref_moe_device_scratch_bytes(...)` bytes (avoids allocating `RefMoeWorkspace` device buffers)
 */
void launch_ref_moe_f16(cublasHandle_t cublas_handle, const __half* hidden_states,
                        const __half* router_weight, const __half* w_gate, const __half* w_up,
                        const __half* w_down, __half* out, std::int64_t num_tokens,
                        std::int64_t hidden_size, std::int64_t moe_intermediate_size,
                        std::int64_t num_experts, std::int64_t top_k, bool norm_topk_prob,
                        cudaStream_t stream, RefMoeWorkspace* workspace = nullptr,
                        float* topk_weights_out = nullptr,
                        std::int32_t* topk_ids_out = nullptr,
                        void* external_device_scratch = nullptr,
                        std::size_t external_device_scratch_bytes = 0);

}  // namespace baryte::kernels
