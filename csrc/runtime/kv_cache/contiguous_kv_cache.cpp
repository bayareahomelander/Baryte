#include "runtime/kv_cache/contiguous_kv_cache.h"

#include <algorithm>
#include <limits>

#include "core/cuda_check.h"
#include "kernels/attention/ref_attention.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte {
using kernels::checked_mul_size;

ContiguousKVCache::ContiguousKVCache(const ContiguousKVCacheConfig& config) : config_(config) {
  BARYTE_CHECK(config_.num_layers > 0, "ContiguousKVCache requires num_layers > 0");
  BARYTE_CHECK(config_.batch_size > 0, "ContiguousKVCache requires batch_size > 0");
  BARYTE_CHECK(config_.max_seq_len > 0, "ContiguousKVCache requires max_seq_len > 0");
  BARYTE_CHECK(config_.num_kv_heads > 0, "ContiguousKVCache requires num_kv_heads > 0");
  BARYTE_CHECK(config_.head_dim > 0, "ContiguousKVCache requires head_dim > 0");

  const std::size_t num_layers_sz = static_cast<std::size_t>(config_.num_layers);
  const std::size_t batch_sz = static_cast<std::size_t>(config_.batch_size);
  const std::size_t max_seq_sz = static_cast<std::size_t>(config_.max_seq_len);
  const std::size_t num_kv_heads_sz = static_cast<std::size_t>(config_.num_kv_heads);
  const std::size_t head_dim_sz = static_cast<std::size_t>(config_.head_dim);

  const std::size_t batch_seq_elems =
      checked_mul_size(batch_sz, max_seq_sz, "Integer overflow in batch_size * max_seq_len");
  const std::size_t head_elems =
      checked_mul_size(num_kv_heads_sz, head_dim_sz, "Integer overflow in num_kv_heads * head_dim");
  layer_stride_elems_ =
      checked_mul_size(batch_seq_elems, head_elems, "Integer overflow in layer_stride_elems");

  const std::size_t per_buffer_elems =
      checked_mul_size(num_layers_sz, layer_stride_elems_, "Integer overflow in KV buffer elems");
  const std::size_t per_buffer_bytes =
      checked_mul_size(per_buffer_elems, sizeof(__half), "Integer overflow in KV buffer bytes");
  BARYTE_CHECK(per_buffer_bytes <= (std::numeric_limits<std::size_t>::max)() / 2,
               "Integer overflow in KV cache total_bytes");

  k_buffer_.allocate(per_buffer_bytes);
  v_buffer_.allocate(per_buffer_bytes);
  layer_seq_lens_.assign(num_layers_sz, std::int64_t{0});
}

ContiguousKVCache ContiguousKVCache::from_model_config(const ModelConfig& model_config,
                                                       std::int64_t max_seq_len,
                                                       std::int64_t batch_size) {
  ContiguousKVCacheConfig cfg{};
  cfg.num_layers = model_config.num_hidden_layers;
  cfg.batch_size = batch_size;
  cfg.max_seq_len = max_seq_len;
  cfg.num_kv_heads = model_config.num_key_value_heads;
  cfg.head_dim = model_config.head_dim;
  return ContiguousKVCache(cfg);
}

void ContiguousKVCache::validate_layer_index(int layer_idx) const {
  BARYTE_CHECK(layer_idx >= 0 && layer_idx < config_.num_layers,
               "ContiguousKVCache layer_idx out of range");
  BARYTE_CHECK(static_cast<std::size_t>(layer_idx) < layer_seq_lens_.size(),
               "ContiguousKVCache is empty or moved-from");
}

std::int64_t ContiguousKVCache::layer_seq_len(int layer_idx) const {
  validate_layer_index(layer_idx);
  return layer_seq_lens_[static_cast<std::size_t>(layer_idx)];
}

bool ContiguousKVCache::all_layers_aligned() const noexcept {
  if (layer_seq_lens_.empty()) {
    return true;
  }
  const std::int64_t first = layer_seq_lens_.front();
  return std::all_of(layer_seq_lens_.begin(), layer_seq_lens_.end(),
                     [first](std::int64_t len) { return len == first; });
}

std::int64_t ContiguousKVCache::seq_len() const {
  BARYTE_CHECK(all_layers_aligned(),
               "ContiguousKVCache layers have mismatched sequence lengths");
  return layer_seq_lens_.empty() ? std::int64_t{0} : layer_seq_lens_.front();
}

__half* ContiguousKVCache::k_layer(int layer_idx) {
  validate_layer_index(layer_idx);
  BARYTE_CHECK(!k_buffer_.empty(), "ContiguousKVCache K buffer is not allocated");
  return k_buffer_.data_as<__half>() + static_cast<std::size_t>(layer_idx) * layer_stride_elems_;
}

const __half* ContiguousKVCache::k_layer(int layer_idx) const {
  validate_layer_index(layer_idx);
  BARYTE_CHECK(!k_buffer_.empty(), "ContiguousKVCache K buffer is not allocated");
  return k_buffer_.data_as<__half>() + static_cast<std::size_t>(layer_idx) * layer_stride_elems_;
}

__half* ContiguousKVCache::v_layer(int layer_idx) {
  validate_layer_index(layer_idx);
  BARYTE_CHECK(!v_buffer_.empty(), "ContiguousKVCache V buffer is not allocated");
  return v_buffer_.data_as<__half>() + static_cast<std::size_t>(layer_idx) * layer_stride_elems_;
}

const __half* ContiguousKVCache::v_layer(int layer_idx) const {
  validate_layer_index(layer_idx);
  BARYTE_CHECK(!v_buffer_.empty(), "ContiguousKVCache V buffer is not allocated");
  return v_buffer_.data_as<__half>() + static_cast<std::size_t>(layer_idx) * layer_stride_elems_;
}

std::int64_t ContiguousKVCache::append_layer(int layer_idx,
                                             const __half* k_new,
                                             const __half* v_new,
                                             std::int64_t num_tokens,
                                             cudaStream_t stream,
                                             std::int64_t kv_token_stride) {
  validate_layer_index(layer_idx);
  BARYTE_CHECK(num_tokens >= 0, "ContiguousKVCache::append_layer requires num_tokens >= 0");

  const std::int64_t past_len = layer_seq_lens_[static_cast<std::size_t>(layer_idx)];
  BARYTE_CHECK(num_tokens <= config_.max_seq_len - past_len,
               "ContiguousKVCache::append_layer exceeds max_seq_len");

  if (num_tokens > 0) {
    BARYTE_CHECK(k_new != nullptr && v_new != nullptr,
                 "ContiguousKVCache::append_layer received null k_new or v_new");
    baryte::kernels::launch_kv_cache_append_f16(
        k_new, v_new, k_layer(layer_idx), v_layer(layer_idx), config_.batch_size, num_tokens,
        config_.num_kv_heads, config_.head_dim, past_len, config_.max_seq_len, stream,
        kv_token_stride);
    layer_seq_lens_[static_cast<std::size_t>(layer_idx)] = past_len + num_tokens;
  }

  return past_len;
}

void ContiguousKVCache::reset() noexcept {
  std::fill(layer_seq_lens_.begin(), layer_seq_lens_.end(), std::int64_t{0});
}

void ContiguousKVCache::clear_async(cudaStream_t stream) {
  reset();
  k_buffer_.zero_async(stream);
  v_buffer_.zero_async(stream);
}

}  // namespace baryte
