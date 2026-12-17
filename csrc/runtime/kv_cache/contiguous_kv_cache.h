#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/cuda_memory.h"
#include "runtime/loader/model_config.h"

namespace baryte {

/**
 * @brief Configuration for a contiguous multi-layer FP16 KV cache.
 *
 * Both K and V buffers are stored contiguously with layout
 * `[num_layers, batch_size, max_seq_len, num_kv_heads, head_dim]` in FP16 (`__half`).
 */
struct ContiguousKVCacheConfig {
  int num_layers{0};
  std::int64_t batch_size{1};
  std::int64_t max_seq_len{0};
  int num_kv_heads{0};
  int head_dim{0};
};

/**
 * @brief Move-only RAII Layer 2 manager for contiguous FP16 KV-cache storage.
 */
class ContiguousKVCache {
 public:
  ContiguousKVCache() = default;
  explicit ContiguousKVCache(const ContiguousKVCacheConfig& config);

  [[nodiscard]] static ContiguousKVCache from_model_config(const ModelConfig& model_config,
                                                           std::int64_t max_seq_len,
                                                           std::int64_t batch_size = 1);

  ContiguousKVCache(const ContiguousKVCache&) = delete;
  ContiguousKVCache& operator=(const ContiguousKVCache&) = delete;

  ContiguousKVCache(ContiguousKVCache&&) noexcept = default;
  ContiguousKVCache& operator=(ContiguousKVCache&&) noexcept = default;

  ~ContiguousKVCache() = default;

  [[nodiscard]] const ContiguousKVCacheConfig& config() const noexcept { return config_; }
  [[nodiscard]] int num_layers() const noexcept { return config_.num_layers; }
  [[nodiscard]] std::int64_t batch_size() const noexcept { return config_.batch_size; }
  [[nodiscard]] std::int64_t max_seq_len() const noexcept { return config_.max_seq_len; }
  [[nodiscard]] int num_kv_heads() const noexcept { return config_.num_kv_heads; }
  [[nodiscard]] int head_dim() const noexcept { return config_.head_dim; }

  [[nodiscard]] std::int64_t layer_seq_len(int layer_idx) const;
  [[nodiscard]] std::int64_t seq_len() const;
  [[nodiscard]] bool all_layers_aligned() const noexcept;

  [[nodiscard]] std::size_t total_bytes() const noexcept {
    return k_buffer_.size_bytes() + v_buffer_.size_bytes();
  }
  [[nodiscard]] std::size_t layer_stride_elements() const noexcept { return layer_stride_elems_; }

  [[nodiscard]] __half* k_layer(int layer_idx);
  [[nodiscard]] const __half* k_layer(int layer_idx) const;
  [[nodiscard]] __half* v_layer(int layer_idx);
  [[nodiscard]] const __half* v_layer(int layer_idx) const;

  std::int64_t append_layer(int layer_idx,
                            const __half* k_new,
                            const __half* v_new,
                            std::int64_t num_tokens,
                            cudaStream_t stream = nullptr,
                            std::int64_t kv_token_stride = 0);

  void reset() noexcept;
  void clear_async(cudaStream_t stream = nullptr);

 private:
  void validate_layer_index(int layer_idx) const;

  ContiguousKVCacheConfig config_{};
  std::size_t layer_stride_elems_{0};
  DeviceBuffer k_buffer_;
  DeviceBuffer v_buffer_;
  std::vector<std::int64_t> layer_seq_lens_;
};

}  // namespace baryte
