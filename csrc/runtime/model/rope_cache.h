#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/elementwise/rope.h"

namespace baryte {

/**
 * @brief Move-only RAII device cache holding precomputed FP32 NeoX RoPE cos/sin tables
 *        `[max_seq_len, rotary_dim / 2]`, built once at load time in FP64 and shared across layers.
 */
class RopeCache {
 public:
  RopeCache() noexcept = default;

  RopeCache(const RopeCache&) = delete;
  RopeCache& operator=(const RopeCache&) = delete;

  RopeCache(RopeCache&& other) noexcept
      : max_seq_len_(std::exchange(other.max_seq_len_, 0)),
        rotary_dim_(std::exchange(other.rotary_dim_, 0)),
        rope_theta_(std::exchange(other.rope_theta_, 0.0)),
        cos_table_(std::move(other.cos_table_)),
        sin_table_(std::move(other.sin_table_)) {}

  RopeCache& operator=(RopeCache&& other) noexcept {
    if (this != &other) {
      max_seq_len_ = std::exchange(other.max_seq_len_, 0);
      rotary_dim_ = std::exchange(other.rotary_dim_, 0);
      rope_theta_ = std::exchange(other.rope_theta_, 0.0);
      cos_table_ = std::move(other.cos_table_);
      sin_table_ = std::move(other.sin_table_);
    }
    return *this;
  }

  ~RopeCache() noexcept = default;

  [[nodiscard]] static RopeCache build(std::int64_t max_seq_len, std::int64_t rotary_dim,
                                       double rope_theta, cudaStream_t stream = nullptr) {
    BARYTE_CHECK(max_seq_len > 0, "RopeCache::build requires max_seq_len > 0");
    BARYTE_CHECK(rotary_dim > 0 && (rotary_dim % 2) == 0,
                 "RopeCache::build requires positive even rotary_dim");
    BARYTE_CHECK(std::isfinite(rope_theta) && rope_theta > 0.0,
                 "RopeCache::build requires finite positive rope_theta");

    const std::size_t half_dim = static_cast<std::size_t>(rotary_dim >> 1);
    const std::size_t elems = kernels::checked_mul_size(static_cast<std::size_t>(max_seq_len),
                                                        half_dim, "RopeCache table element overflow");
    const std::size_t bytes =
        kernels::checked_mul_size(elems, sizeof(float), "RopeCache table byte overflow");

    RopeCache cache;
    cache.max_seq_len_ = max_seq_len;
    cache.rotary_dim_ = rotary_dim;
    cache.rope_theta_ = rope_theta;
    cache.cos_table_.allocate(bytes);
    cache.sin_table_.allocate(bytes);

    kernels::launch_build_rope_tables_f32(cache.cos_table_.data_as<float>(),
                                          cache.sin_table_.data_as<float>(), max_seq_len,
                                          rotary_dim, rope_theta, stream);
    return cache;
  }

  [[nodiscard]] kernels::RopeTablesView view() const noexcept {
    kernels::RopeTablesView v{};
    v.cos_table = cos_table_.data_as<float>();
    v.sin_table = sin_table_.data_as<float>();
    v.max_seq_len = max_seq_len_;
    v.rotary_dim = rotary_dim_;
    v.rope_theta = rope_theta_;
    return v;
  }

  [[nodiscard]] std::int64_t max_seq_len() const noexcept { return max_seq_len_; }
  [[nodiscard]] std::int64_t rotary_dim() const noexcept { return rotary_dim_; }
  [[nodiscard]] double rope_theta() const noexcept { return rope_theta_; }
  [[nodiscard]] std::size_t total_bytes() const noexcept {
    return cos_table_.size_bytes() + sin_table_.size_bytes();
  }
  [[nodiscard]] bool empty() const noexcept { return cos_table_.empty() || sin_table_.empty(); }

 private:
  std::int64_t max_seq_len_{0};
  std::int64_t rotary_dim_{0};
  double rope_theta_{0.0};
  DeviceBuffer cos_table_;
  DeviceBuffer sin_table_;
};

}  // namespace baryte
