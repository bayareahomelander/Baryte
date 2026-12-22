#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "core/cuda_memory.h"
#include "kernels/moe/ref_moe.h"
#include "runtime/kv_cache/contiguous_kv_cache.h"
#include "runtime/loader/model_config.h"
#include "runtime/loader/safetensors.h"
#include "runtime/loader/w4a16_loader.h"
#include "runtime/model/forward_context.h"
#include "runtime/model/telemetry.h"
#include "runtime/model/weights.h"
#include "runtime/model/workspace_arena.h"

namespace baryte {

/**
 * @brief Shared aliasing device workspace for `TransformerLayer::forward`.
 *
 * Uses a single 256-byte-aligned `WorkspaceArena` to alias non-overlapping attention and
 * dense-MLP / Sparse-MoE lifetimes. `moe_workspace` only stores Phase 1 host routing scratch when
 * executing through `arena` (zero duplicate MoE device allocations).
 */
struct TransformerLayerWorkspace {
  WorkspaceArena arena;
  kernels::RefMoeWorkspace moe_workspace;
  DeviceBuffer telemetry_scratch;

  static void plan_layer_scratch(ArenaPlan& plan, const ModelConfig& config,
                                 std::int64_t max_tokens, bool enable_w4a16_scratch = false);

  [[nodiscard]] static std::size_t disjoint_equivalent_bytes(const ModelConfig& config,
                                                             std::int64_t max_tokens);

  void ensure_capacity(const ModelConfig& config, std::int64_t max_tokens,
                       bool enable_w4a16_scratch = false);

  // Scratch of the reference MoE and dense MLP paths above their input buffer.
  static void plan_mlp_scratch(ArenaPlan& plan, const ModelConfig& config, std::int64_t max_tokens,
                               bool moe, bool dense, bool enable_w4a16_scratch);

  [[nodiscard]] std::size_t workspace_bytes() const noexcept {
    return arena.capacity_bytes() + moe_workspace.device_bytes() + telemetry_scratch.size_bytes();
  }
};

/**
 * @brief Move-only RAII Layer 2 Transformer decoder layer (OLMoE / Qwen3-MoE / dense MLP).
 *
 * Packs `[W_q; W_k; W_v]` (and optional biases) into a single contiguous `qkv_proj` weight on load
 * and executes QK-Norm, precomputed-table RoPE, KV-append, and attention directly over strided QKV
 * views using a shared `WorkspaceArena`.
 */
class TransformerLayer {
 public:
  TransformerLayer() noexcept = default;

  TransformerLayer(const TransformerLayer&) = delete;
  TransformerLayer& operator=(const TransformerLayer&) = delete;

  TransformerLayer(TransformerLayer&&) noexcept = default;
  TransformerLayer& operator=(TransformerLayer&&) noexcept = default;

  ~TransformerLayer() noexcept = default;

  [[nodiscard]] static TransformerLayer load_from_registry(const ModelConfig& config, int layer_idx,
                                                           const SafetensorsRegistry& registry,
                                                           cudaStream_t stream = nullptr);

  [[nodiscard]] static TransformerLayer load_from_w4a16_registry(
      const ModelConfig& config, const W4A16QuantConfig& quant_cfg, int layer_idx,
      const SafetensorsRegistry& registry, cudaStream_t stream = nullptr,
      bool fuse_gate_up = false);

  [[nodiscard]] int layer_idx() const noexcept { return layer_idx_; }
  [[nodiscard]] bool is_moe() const noexcept { return is_moe_; }
  [[nodiscard]] bool has_w4a16_weights() const noexcept;
  [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
  [[nodiscard]] std::size_t weight_bytes() const noexcept;

  [[nodiscard]] const AttentionWeights& attention_weights() const noexcept { return attn_weights_; }
  [[nodiscard]] const MoeWeights& moe_weights() const noexcept { return moe_weights_; }
  [[nodiscard]] const DenseMlpWeights& dense_mlp_weights() const noexcept {
    return dense_mlp_weights_;
  }

  /**
   * @brief True when paged batches run this layer through the four-stage W4A16 MoE op.
   *
   * It needs interleaved gate/up experts, 64 or 128 of them, top-8 routing and an FP16 router.
   * Any other MoE layer falls back to the reference path, which reads routing back to the host.
   */
  [[nodiscard]] bool uses_fused_moe() const noexcept;

  /**
   * @brief Plans arena scratch for any paged batch of at most `max_tokens` over `table_stride` pages.
   */
  void plan_paged_scratch(ArenaPlan& plan, std::int64_t max_tokens, int table_stride) const;

  /**
   * @brief Reserves standalone paged scratch for `pool`. `TransformerModel::reserve_paged` covers
   *        whole models.
   */
  void reserve_paged(const PagedKVPool& pool, TransformerLayerWorkspace& workspace) const;

  /**
   * @brief Primary forward interface using `ForwardBatch` and `AttentionContext`.
   *
   * Uniform batches over contiguous FP16 KV run the reference kernels. Ragged batches over paged KV
   * run the fused ones, and need scratch reserved beforehand so that no step allocates.
   */
  void forward(const __half* hidden_in, __half* hidden_out, const ForwardBatch& batch,
               AttentionContext& attn_ctx, cublasHandle_t cublas_handle,
               TransformerLayerWorkspace& workspace, cudaStream_t stream = nullptr,
               LayerTelemetry* telemetry = nullptr) const;

  /**
   * @brief Convenience Phase 1 contiguous-batch overload forwarding to the primary interface.
   */
  void forward(const __half* hidden_in, __half* hidden_out, const std::int64_t* positions,
               std::int64_t batch_size, std::int64_t seq_len, ContiguousKVCache& kv_cache,
               cublasHandle_t cublas_handle, TransformerLayerWorkspace& workspace,
               cudaStream_t stream = nullptr, LayerTelemetry* telemetry = nullptr) const;

 private:
  void forward_paged(const __half* hidden_in, __half* hidden_out, const ForwardBatch& batch,
                     AttentionContext& attn_ctx, cublasHandle_t cublas_handle,
                     TransformerLayerWorkspace& workspace, cudaStream_t stream,
                     LayerTelemetry* telemetry) const;

  // Reference MoE or dense MLP, overwriting its normalized input with the output.
  void reference_mlp(__half* norm_ptr, std::int64_t total_tokens, cublasHandle_t cublas_handle,
                     TransformerLayerWorkspace& workspace, cudaStream_t stream,
                     LayerTelemetry* telemetry) const;

  ModelConfig config_{};
  int layer_idx_{0};
  bool is_moe_{false};

  DeviceBuffer input_layernorm_weight_;
  DeviceBuffer post_attention_layernorm_weight_;

  AttentionWeights attn_weights_;
  MoeWeights moe_weights_;
  DenseMlpWeights dense_mlp_weights_;
};

}  // namespace baryte
