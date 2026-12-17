#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "kernels/w4a16/w4a16_layout.h"

namespace baryte {

/**
 * @brief Weight storage format supporting FP16 baselines (Phase 1) and swizzled W4A16 (Phase 2+).
 */
enum class WeightFormat : std::uint8_t {
  FP16 = 0,
  W4A16_SYM = 1,   // GPTQ-style symmetric INT4 (`HasZeroPoint = false`)
  W4A16_ASYM = 2,  // AWQ-style asymmetric INT4 (`HasZeroPoint = true`)
};

[[nodiscard]] inline const char* weight_format_name(WeightFormat format) noexcept {
  switch (format) {
    case WeightFormat::FP16:
      return "FP16";
    case WeightFormat::W4A16_SYM:
      return "W4A16_SYM";
    case WeightFormat::W4A16_ASYM:
      return "W4A16_ASYM";
  }
  return "UNKNOWN";
}

/**
 * @brief Non-owning view into a linear projection weight (supports zero-copy tied `lm_head`).
 */
struct LinearWeightView {
  WeightFormat format{WeightFormat::FP16};
  std::int64_t out_features{0};
  std::int64_t in_features{0};
  int group_size{0};               // 0 for FP16; e.g. 128 for W4A16
  const void* weight{nullptr};     // FP16 [out, in] or swizzled packed W4A16 qweight
  const __half* scales{nullptr};   // W4A16 per-group FP16 scales (nullptr for FP16)
  const void* zeros{nullptr};      // W4A16 packed zero-points (nullptr for FP16 / W4A16_SYM)
  const __half* bias{nullptr};     // optional [out_features] FP16 bias

  [[nodiscard]] bool empty() const noexcept {
    return weight == nullptr || out_features <= 0 || in_features <= 0;
  }

  [[nodiscard]] bool is_fp16() const noexcept { return format == WeightFormat::FP16; }

  [[nodiscard]] bool is_w4a16() const noexcept {
    return format == WeightFormat::W4A16_SYM || format == WeightFormat::W4A16_ASYM;
  }

  [[nodiscard]] const __half* fp16_weight() const noexcept {
    return static_cast<const __half*>(weight);
  }
};

/**
 * @brief Move-only RAII descriptor for a single linear projection weight (`[out, in]`).
 */
class LinearWeight {
 public:
  LinearWeight() noexcept = default;

  LinearWeight(const LinearWeight&) = delete;
  LinearWeight& operator=(const LinearWeight&) = delete;

  LinearWeight(LinearWeight&& other) noexcept
      : format_(other.format_),
        out_features_(std::exchange(other.out_features_, 0)),
        in_features_(std::exchange(other.in_features_, 0)),
        group_size_(std::exchange(other.group_size_, 0)),
        weight_(std::move(other.weight_)),
        scales_(std::move(other.scales_)),
        zeros_(std::move(other.zeros_)),
        bias_(std::move(other.bias_)) {}

  LinearWeight& operator=(LinearWeight&& other) noexcept {
    if (this != &other) {
      format_ = other.format_;
      out_features_ = std::exchange(other.out_features_, 0);
      in_features_ = std::exchange(other.in_features_, 0);
      group_size_ = std::exchange(other.group_size_, 0);
      weight_ = std::move(other.weight_);
      scales_ = std::move(other.scales_);
      zeros_ = std::move(other.zeros_);
      bias_ = std::move(other.bias_);
    }
    return *this;
  }

  ~LinearWeight() noexcept = default;

  [[nodiscard]] static LinearWeight make_fp16(DeviceBuffer weight, std::int64_t out_features,
                                              std::int64_t in_features, DeviceBuffer bias = {}) {
    BARYTE_CHECK(out_features > 0 && in_features > 0,
                 "LinearWeight::make_fp16 requires positive out_features and in_features");
    BARYTE_CHECK(!weight.empty(), "LinearWeight::make_fp16 requires non-empty weight buffer");
    LinearWeight lw;
    lw.format_ = WeightFormat::FP16;
    lw.out_features_ = out_features;
    lw.in_features_ = in_features;
    lw.group_size_ = 0;
    lw.weight_ = std::move(weight);
    lw.bias_ = std::move(bias);
    return lw;
  }

  [[nodiscard]] static LinearWeight make_w4a16(WeightFormat format, DeviceBuffer qweight,
                                               DeviceBuffer scales, DeviceBuffer zeros,
                                               std::int64_t out_features, std::int64_t in_features,
                                               int group_size, DeviceBuffer bias = {}) {
    BARYTE_CHECK(format == WeightFormat::W4A16_SYM || format == WeightFormat::W4A16_ASYM,
                 "LinearWeight::make_w4a16 requires W4A16_SYM or W4A16_ASYM format");
    BARYTE_CHECK(out_features > 0 && in_features > 0 && group_size > 0,
                 "LinearWeight::make_w4a16 requires positive dimensions and group_size");
    BARYTE_CHECK(!qweight.empty() && !scales.empty(),
                 "LinearWeight::make_w4a16 requires non-empty qweight and scales");
    if (format == WeightFormat::W4A16_ASYM) {
      BARYTE_CHECK(!zeros.empty(), "LinearWeight::make_w4a16(W4A16_ASYM) requires non-empty zeros");
    } else {
      BARYTE_CHECK(zeros.empty(), "LinearWeight::make_w4a16(W4A16_SYM) must not carry zeros");
    }
    LinearWeight lw;
    lw.format_ = format;
    lw.out_features_ = out_features;
    lw.in_features_ = in_features;
    lw.group_size_ = group_size;
    lw.weight_ = std::move(qweight);
    lw.scales_ = std::move(scales);
    lw.zeros_ = std::move(zeros);
    lw.bias_ = std::move(bias);
    return lw;
  }

  [[nodiscard]] WeightFormat format() const noexcept { return format_; }
  [[nodiscard]] std::int64_t out_features() const noexcept { return out_features_; }
  [[nodiscard]] std::int64_t in_features() const noexcept { return in_features_; }
  [[nodiscard]] int group_size() const noexcept { return group_size_; }
  [[nodiscard]] bool has_bias() const noexcept { return !bias_.empty(); }
  [[nodiscard]] bool empty() const noexcept { return weight_.empty(); }
  [[nodiscard]] bool is_fp16() const noexcept { return format_ == WeightFormat::FP16; }
  [[nodiscard]] bool is_w4a16() const noexcept {
    return format_ == WeightFormat::W4A16_SYM || format_ == WeightFormat::W4A16_ASYM;
  }

  [[nodiscard]] std::size_t weight_bytes() const noexcept {
    return weight_.size_bytes() + scales_.size_bytes() + zeros_.size_bytes() + bias_.size_bytes();
  }

  [[nodiscard]] LinearWeightView view() const noexcept {
    LinearWeightView v{};
    v.format = format_;
    v.out_features = out_features_;
    v.in_features = in_features_;
    v.group_size = group_size_;
    v.weight = weight_.data();
    v.scales = scales_.empty() ? nullptr : scales_.data_as<__half>();
    v.zeros = zeros_.empty() ? nullptr : zeros_.data();
    v.bias = bias_.empty() ? nullptr : bias_.data_as<__half>();
    return v;
  }

 private:
  WeightFormat format_{WeightFormat::FP16};
  std::int64_t out_features_{0};
  std::int64_t in_features_{0};
  int group_size_{0};
  DeviceBuffer weight_;
  DeviceBuffer scales_;
  DeviceBuffer zeros_;
  DeviceBuffer bias_;
};

/**
 * @brief Stacked expert weight tensor (`[num_experts, out_features, in_features]` FP16 or W4A16).
 */
struct StackedExpertWeights {
  WeightFormat format{WeightFormat::FP16};
  int num_experts{0};
  std::int64_t out_features{0};
  std::int64_t in_features{0};
  int group_size{0};
  DeviceBuffer weight;
  DeviceBuffer scales;
  DeviceBuffer zeros;

  [[nodiscard]] bool empty() const noexcept { return weight.empty(); }

  [[nodiscard]] bool is_fp16() const noexcept { return format == WeightFormat::FP16; }

  [[nodiscard]] bool is_w4a16() const noexcept {
    return format == WeightFormat::W4A16_SYM || format == WeightFormat::W4A16_ASYM;
  }

  [[nodiscard]] LinearWeightView expert_view(int expert_idx) const {
    BARYTE_CHECK(!empty(), "StackedExpertWeights::expert_view called on empty weights");
    BARYTE_CHECK(expert_idx >= 0 && expert_idx < num_experts,
                 "StackedExpertWeights::expert_view expert_idx out of range");
    BARYTE_CHECK(out_features > 0 && in_features > 0,
                 "StackedExpertWeights::expert_view requires positive out_features and in_features");

    LinearWeightView v{};
    v.format = format;
    v.out_features = out_features;
    v.in_features = in_features;
    v.group_size = group_size;
    v.bias = nullptr;

    const std::size_t e_sz = static_cast<std::size_t>(expert_idx);
    if (format == WeightFormat::FP16) {
      const std::size_t expert_elems = kernels::checked_mul_size(
          static_cast<std::size_t>(out_features), static_cast<std::size_t>(in_features),
          "StackedExpertWeights::expert_view FP16 expert element overflow");
      const std::size_t elem_off = kernels::checked_mul_size(
          e_sz, expert_elems, "StackedExpertWeights::expert_view FP16 offset overflow");
      const std::size_t end_elems = kernels::checked_add_size(
          elem_off, expert_elems, "StackedExpertWeights::expert_view FP16 end element overflow");
      const std::size_t required_bytes = kernels::checked_mul_size(
          end_elems, sizeof(__half), "StackedExpertWeights::expert_view FP16 byte overflow");
      BARYTE_CHECK(weight.size_bytes() >= required_bytes,
                   "StackedExpertWeights::expert_view FP16 weight buffer too small");
      v.weight = weight.data_as<__half>() + elem_off;
      v.scales = nullptr;
      v.zeros = nullptr;
      return v;
    }

    BARYTE_CHECK(is_w4a16(), "StackedExpertWeights::expert_view unsupported WeightFormat");
    BARYTE_CHECK(!scales.empty(),
                 "StackedExpertWeights::expert_view W4A16 requires non-empty scales");
    const kernels::W4A16PackedShape shape =
        kernels::compute_w4a16_packed_shape(out_features, in_features, group_size);

    const std::size_t qw_words = static_cast<std::size_t>(shape.qweight_words);
    const std::size_t qw_off = kernels::checked_mul_size(
        e_sz, qw_words, "StackedExpertWeights::expert_view qweight offset overflow");
    const std::size_t qw_end_bytes = kernels::checked_mul_size(
        kernels::checked_add_size(qw_off, qw_words,
                                  "StackedExpertWeights::expert_view qweight end overflow"),
        sizeof(std::uint32_t), "StackedExpertWeights::expert_view qweight byte overflow");
    BARYTE_CHECK(weight.size_bytes() >= qw_end_bytes,
                 "StackedExpertWeights::expert_view W4A16 qweight buffer too small");

    const std::size_t sc_elems = static_cast<std::size_t>(shape.scales_elems);
    const std::size_t sc_off = kernels::checked_mul_size(
        e_sz, sc_elems, "StackedExpertWeights::expert_view scales offset overflow");
    const std::size_t sc_end_bytes = kernels::checked_mul_size(
        kernels::checked_add_size(sc_off, sc_elems,
                                  "StackedExpertWeights::expert_view scales end overflow"),
        sizeof(__half), "StackedExpertWeights::expert_view scales byte overflow");
    BARYTE_CHECK(scales.size_bytes() >= sc_end_bytes,
                 "StackedExpertWeights::expert_view W4A16 scales buffer too small");

    v.weight = weight.data_as<std::uint32_t>() + qw_off;
    v.scales = scales.data_as<__half>() + sc_off;

    if (format == WeightFormat::W4A16_ASYM) {
      BARYTE_CHECK(!zeros.empty(),
                   "StackedExpertWeights::expert_view W4A16_ASYM requires non-empty zeros");
      const std::size_t zp_words = static_cast<std::size_t>(shape.zeros_words);
      const std::size_t zp_off = kernels::checked_mul_size(
          e_sz, zp_words, "StackedExpertWeights::expert_view zeros offset overflow");
      const std::size_t zp_end_bytes = kernels::checked_mul_size(
          kernels::checked_add_size(zp_off, zp_words,
                                    "StackedExpertWeights::expert_view zeros end overflow"),
          sizeof(std::uint32_t), "StackedExpertWeights::expert_view zeros byte overflow");
      BARYTE_CHECK(zeros.size_bytes() >= zp_end_bytes,
                   "StackedExpertWeights::expert_view W4A16_ASYM zeros buffer too small");
      v.zeros = zeros.data_as<std::uint32_t>() + zp_off;
    } else {
      v.zeros = nullptr;
    }
    return v;
  }

  [[nodiscard]] std::size_t weight_bytes() const noexcept {
    return weight.size_bytes() + scales.size_bytes() + zeros.size_bytes();
  }

  [[nodiscard]] const __half* fp16_data() const noexcept { return weight.data_as<__half>(); }

  [[nodiscard]] static StackedExpertWeights make_w4a16(WeightFormat fmt, DeviceBuffer qweight,
                                                       DeviceBuffer qscales, DeviceBuffer qzeros,
                                                       int experts, std::int64_t out_dim,
                                                       std::int64_t in_dim, int grp_size) {
    BARYTE_CHECK(fmt == WeightFormat::W4A16_SYM || fmt == WeightFormat::W4A16_ASYM,
                 "StackedExpertWeights::make_w4a16 requires W4A16_SYM or W4A16_ASYM format");
    BARYTE_CHECK(experts > 0 && out_dim > 0 && in_dim > 0 && grp_size > 0,
                 "StackedExpertWeights::make_w4a16 requires positive dimensions and group_size");
    BARYTE_CHECK(!qweight.empty() && !qscales.empty(),
                 "StackedExpertWeights::make_w4a16 requires non-empty qweight and scales");
    if (fmt == WeightFormat::W4A16_ASYM) {
      BARYTE_CHECK(!qzeros.empty(),
                   "StackedExpertWeights::make_w4a16(W4A16_ASYM) requires non-empty zeros");
    } else {
      BARYTE_CHECK(qzeros.empty(),
                   "StackedExpertWeights::make_w4a16(W4A16_SYM) must not carry zeros");
    }
    StackedExpertWeights out{};
    out.format = fmt;
    out.num_experts = experts;
    out.out_features = out_dim;
    out.in_features = in_dim;
    out.group_size = grp_size;
    out.weight = std::move(qweight);
    out.scales = std::move(qscales);
    out.zeros = std::move(qzeros);
    return out;
  }
};

/**
 * @brief Sparse-MoE layer weight bundle supporting Phase 1 FP16 and Phases 2–3 W4A16 layouts.
 */
struct MoeWeights {
  LinearWeight router;                // [num_experts, hidden_size]
  StackedExpertWeights gate_proj;     // [E, moe_intermediate_size, hidden_size] (Phase 1/2)
  StackedExpertWeights up_proj;       // [E, moe_intermediate_size, hidden_size] (Phase 1/2)
  StackedExpertWeights gate_up_proj;  // optional interleaved [E, 2*I, H] (Phase 3 D3.3)
  StackedExpertWeights down_proj;     // [E, hidden_size, moe_intermediate_size]
  int num_experts{0};
  int top_k{0};
  bool norm_topk_prob{false};
  bool gate_up_interleaved{false};

  [[nodiscard]] bool empty() const noexcept { return router.empty(); }
  [[nodiscard]] bool has_fused_gate_up() const noexcept { return !gate_up_proj.empty(); }

  [[nodiscard]] std::size_t weight_bytes() const noexcept {
    return router.weight_bytes() + gate_proj.weight_bytes() + up_proj.weight_bytes() +
           gate_up_proj.weight_bytes() + down_proj.weight_bytes();
  }
};

/**
 * @brief Dense SwiGLU MLP weight bundle for `mlp_only_layers` / dense layers.
 */
struct DenseMlpWeights {
  LinearWeight gate_proj;  // [intermediate_size, hidden_size]
  LinearWeight up_proj;    // [intermediate_size, hidden_size]
  LinearWeight down_proj;  // [hidden_size, intermediate_size]

  [[nodiscard]] bool empty() const noexcept { return gate_proj.empty(); }

  [[nodiscard]] std::size_t weight_bytes() const noexcept {
    return gate_proj.weight_bytes() + up_proj.weight_bytes() + down_proj.weight_bytes();
  }
};

/**
 * @brief Attention weight bundle with fused `[W_q; W_k; W_v]` (`qkv_proj`), `o_proj`, and QK-Norm.
 */
struct AttentionWeights {
  LinearWeight qkv_proj;       // [q_dim + 2 * kv_dim, hidden_size] (+ optional fused bias)
  LinearWeight o_proj;         // [hidden_size, q_dim] (+ optional bias)
  DeviceBuffer q_norm_weight;  // [q_norm_dim] FP16
  DeviceBuffer k_norm_weight;  // [k_norm_dim] FP16
  std::int64_t q_dim{0};
  std::int64_t kv_dim{0};

  [[nodiscard]] std::int64_t qkv_dim() const noexcept { return q_dim + 2 * kv_dim; }
  [[nodiscard]] bool empty() const noexcept { return qkv_proj.empty(); }

  [[nodiscard]] std::size_t weight_bytes() const noexcept {
    return qkv_proj.weight_bytes() + o_proj.weight_bytes() + q_norm_weight.size_bytes() +
           k_norm_weight.size_bytes();
  }
};

}  // namespace baryte
