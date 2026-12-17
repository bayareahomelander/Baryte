#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

#include "core/cuda_memory.h"
#include "runtime/kv_cache/contiguous_kv_cache.h"
#include "runtime/loader/model_config.h"
#include "runtime/loader/safetensors.h"
#include "runtime/loader/w4a16_loader.h"
#include "runtime/model/forward_context.h"
#include "runtime/model/rope_cache.h"
#include "runtime/model/telemetry.h"
#include "runtime/model/transformer_layer.h"
#include "runtime/model/weights.h"

namespace baryte {

/**
 * @brief Reusable grow-only device workspace for `TransformerModel` prefill and decode calls.
 *
 * `hidden_buf`, per-layer attention/MoE/MLP scratch, and `last_hidden_buf` all alias cleanly
 * inside `layer_workspace.arena`. `token_ids_buf` and `logits_buf` remain dedicated buffers so
 * returned logits pointers never alias scratch memory.
 */
struct TransformerModelWorkspace {
  TransformerLayerWorkspace layer_workspace;
  DeviceBuffer token_ids_buf;      // [max_tokens] int64_t
  DeviceBuffer logits_buf;         // [max_logit_rows, vocab_size] __half
  DeviceBuffer telemetry_scratch;  // lazily allocated only when telemetry != nullptr

  void ensure_capacity(const ModelConfig& config, std::int64_t max_batch, std::int64_t max_tokens,
                       std::int64_t max_logit_rows, bool enable_w4a16_scratch = false);

  [[nodiscard]] std::size_t workspace_bytes() const noexcept {
    return layer_workspace.workspace_bytes() + token_ids_buf.size_bytes() +
           logits_buf.size_bytes() + telemetry_scratch.size_bytes();
  }

  [[nodiscard]] static std::size_t disjoint_equivalent_bytes(const ModelConfig& config,
                                                             std::int64_t max_batch,
                                                             std::int64_t max_tokens,
                                                             std::int64_t max_logit_rows);
};

/**
 * @brief Pure C++20/CUDA end-to-end Transformer language model (`OLMoE` / `Qwen3-MoE`).
 *
 * Executes `embed_tokens -> TransformerLayer[0..L-1] -> final RMSNorm -> lm_head` with zero
 * PyTorch dependency, precomputed FP32 RoPE tables shared across all layers, fused QKV projections,
 * aliasing `WorkspaceArena` scratch, `F16` / `BF16 -> FP16` load conversion, and zero-copy tied or
 * untied `lm_head`.
 */
class TransformerModel {
 public:
  TransformerModel() noexcept = default;

  TransformerModel(const TransformerModel&) = delete;
  TransformerModel& operator=(const TransformerModel&) = delete;

  TransformerModel(TransformerModel&&) noexcept = default;
  TransformerModel& operator=(TransformerModel&&) noexcept = default;

  ~TransformerModel() noexcept = default;

  [[nodiscard]] static TransformerModel load_from_dir(const std::filesystem::path& model_dir,
                                                      cudaStream_t stream = nullptr);

  [[nodiscard]] static TransformerModel load_from_registry(const ModelConfig& config,
                                                           const SafetensorsRegistry& registry,
                                                           cudaStream_t stream = nullptr);

  [[nodiscard]] static TransformerModel load_from_w4a16_registry(
      const ModelConfig& config, const W4A16QuantConfig& quant_cfg,
      const SafetensorsRegistry& registry, cudaStream_t stream = nullptr);

  [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
  [[nodiscard]] int num_layers() const noexcept { return static_cast<int>(layers_.size()); }
  [[nodiscard]] const TransformerLayer& layer(int idx) const;
  [[nodiscard]] bool tied_word_embeddings() const noexcept { return config_.tie_word_embeddings; }
  [[nodiscard]] bool is_w4a16() const noexcept;
  [[nodiscard]] const std::optional<W4A16QuantConfig>& quant_config() const noexcept {
    return quant_config_;
  }
  [[nodiscard]] std::size_t weight_bytes() const noexcept;

  [[nodiscard]] const RopeCache& rope_cache() const noexcept { return rope_cache_; }
  [[nodiscard]] std::size_t rope_cache_bytes() const noexcept { return rope_cache_.total_bytes(); }

  [[nodiscard]] const __half* embed_tokens_weight() const noexcept {
    return embed_tokens_weight_.data_as<__half>();
  }

  [[nodiscard]] LinearWeightView lm_head_weight_view() const noexcept {
    if (config_.tie_word_embeddings) {
      LinearWeightView v{};
      v.format = WeightFormat::FP16;
      v.out_features = config_.vocab_size;
      v.in_features = config_.hidden_size;
      v.weight = embed_tokens_weight_.data();
      return v;
    }
    return lm_head_weight_.view();
  }

  [[nodiscard]] const __half* lm_head_weight() const noexcept {
    const LinearWeightView v = lm_head_weight_view();
    return v.is_fp16() ? v.fp16_weight() : nullptr;
  }

  [[nodiscard]] const __half* final_norm_weight() const noexcept {
    return final_norm_weight_.data_as<__half>();
  }

  /**
   * @brief Primary Phase 1–5 forward interface using `ForwardBatch` and `AttentionContext`.
   *
   * Automatically injects `rope_cache_.view()` when `attn_ctx.rope_tables.empty()`.
   */
  __half* forward_logits(const ForwardBatch& batch, AttentionContext& attn_ctx,
                         cublasHandle_t cublas_handle, TransformerModelWorkspace& workspace,
                         bool last_token_only = true, __half* logits_out = nullptr,
                         cudaStream_t stream = nullptr,
                         ModelTelemetry* telemetry = nullptr) const;

  /**
   * @brief Convenience Phase 1 contiguous-batch overload forwarding to the primary interface.
   */
  __half* forward_logits(const std::int64_t* token_ids_dev, const std::int64_t* positions_dev,
                         std::int64_t batch_size, std::int64_t seq_len,
                         ContiguousKVCache& kv_cache, cublasHandle_t cublas_handle,
                         TransformerModelWorkspace& workspace, bool last_token_only = true,
                         __half* logits_out = nullptr, cudaStream_t stream = nullptr,
                         ModelTelemetry* telemetry = nullptr) const;

  /**
   * @brief Host convenience wrapper: validates token IDs in `[0, vocab_size)`, uploads them to
   *        `workspace.token_ids_buf`, runs `forward_logits`, and copies the resulting FP16 logits
   *        back into `logits_host_out`.
   */
  void forward_host_tokens(const std::int64_t* token_ids_host, std::int64_t batch_size,
                           std::int64_t seq_len, ContiguousKVCache& kv_cache,
                           cublasHandle_t cublas_handle, TransformerModelWorkspace& workspace,
                           std::vector<__half>& logits_host_out, bool last_token_only = true,
                           cudaStream_t stream = nullptr,
                           ModelTelemetry* telemetry = nullptr) const;

 private:
  ModelConfig config_{};
  DeviceBuffer embed_tokens_weight_;  // [vocab_size, hidden_size] FP16
  std::vector<TransformerLayer> layers_;
  DeviceBuffer final_norm_weight_;    // [hidden_size] FP16
  LinearWeight lm_head_weight_;       // [vocab_size, hidden_size] (empty when tied)
  RopeCache rope_cache_;              // [max_position_embeddings, head_dim / 2] FP32 cos/sin
  std::optional<W4A16QuantConfig> quant_config_;
};

}  // namespace baryte
