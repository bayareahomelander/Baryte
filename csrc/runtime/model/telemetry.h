#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/cuda_memory.h"
#include "runtime/loader/model_config.h"

namespace baryte {

/**
 * @brief Accumulated activation magnitude and finiteness summary for a tensor boundary.
 */
struct ActivationStats {
  std::uint64_t total_elements{0};
  double sum_sq{0.0};
  float max_abs{0.0f};
  std::uint64_t nonfinite_count{0};

  [[nodiscard]] double rms() const noexcept {
    if (total_elements == 0) {
      return 0.0;
    }
    return std::sqrt(sum_sq / static_cast<double>(total_elements));
  }

  [[nodiscard]] bool has_nonfinite() const noexcept { return nonfinite_count > 0; }

  void merge(const ActivationStats& other) noexcept {
    total_elements += other.total_elements;
    sum_sq += other.sum_sq;
    max_abs = (std::max)(max_abs, other.max_abs);
    nonfinite_count += other.nonfinite_count;
  }

  void reset() noexcept {
    total_elements = 0;
    sum_sq = 0.0;
    max_abs = 0.0f;
    nonfinite_count = 0;
  }
};

/**
 * @brief Per-layer routing histogram and activation peak telemetry.
 */
struct LayerTelemetry {
  int layer_idx{0};
  bool is_moe{false};
  ActivationStats post_attn_residual;
  ActivationStats post_mlp_output;
  std::vector<std::uint64_t> expert_counts;
  std::uint64_t routed_tokens{0};

  void reset(int idx, bool moe, int num_experts) {
    layer_idx = idx;
    is_moe = moe;
    post_attn_residual.reset();
    post_mlp_output.reset();
    routed_tokens = 0;
    if (moe && num_experts > 0) {
      expert_counts.assign(static_cast<std::size_t>(num_experts), 0);
    } else {
      expert_counts.clear();
    }
  }

  [[nodiscard]] std::size_t busy_experts() const noexcept {
    std::size_t busy = 0;
    for (const std::uint64_t c : expert_counts) {
      if (c > 0) {
        ++busy;
      }
    }
    return busy;
  }

  [[nodiscard]] std::uint64_t tallest_bucket() const noexcept {
    std::uint64_t tallest = 0;
    for (const std::uint64_t c : expert_counts) {
      tallest = (std::max)(tallest, c);
    }
    return tallest;
  }

  [[nodiscard]] std::uint64_t total_assignments() const noexcept {
    std::uint64_t total = 0;
    for (const std::uint64_t c : expert_counts) {
      total += c;
    }
    return total;
  }
};

/**
 * @brief End-to-end model telemetry accumulated across prefill and decode steps.
 */
struct ModelTelemetry {
  ActivationStats embed_out;
  std::vector<LayerTelemetry> layers;
  ActivationStats final_norm_out;
  ActivationStats logits;

  void reset(const ModelConfig& config) {
    embed_out.reset();
    final_norm_out.reset();
    logits.reset();
    layers.resize(static_cast<std::size_t>(config.num_hidden_layers));
    for (int l = 0; l < config.num_hidden_layers; ++l) {
      layers[static_cast<std::size_t>(l)].reset(l, config.is_moe_layer(l), config.num_experts);
    }
  }
};

/**
 * @brief Computes FP64 sum-of-squares, max |x|, and non-finite count for a device FP16 buffer
 *        and merges the result into `dst`.
 *
 * Only invoked when `--telemetry` / telemetry collection is explicitly enabled.
 */
void accumulate_activation_stats_f16(const __half* data, std::int64_t numel, ActivationStats& dst,
                                     DeviceBuffer& scratch, cudaStream_t stream = nullptr);

}  // namespace baryte
