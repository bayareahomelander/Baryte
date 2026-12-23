#include "runtime/model/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/cuda_check.h"

namespace baryte {
namespace {

struct Candidate {
  double scaled_logit;
  std::int32_t token_id;
};

bool candidate_better(const Candidate& a, const Candidate& b) noexcept {
  if (a.scaled_logit != b.scaled_logit) {
    return a.scaled_logit > b.scaled_logit;
  }
  return a.token_id < b.token_id;
}

void check_logit_finite_or_neg_inf(float value, int idx) {
  if (std::isnan(value)) {
    std::ostringstream oss;
    oss << "Sampler encountered NaN logit at vocab index " << idx;
    throw std::runtime_error(oss.str());
  }
  if (std::isinf(value) && value > 0.0f) {
    std::ostringstream oss;
    oss << "Sampler encountered +Inf logit at vocab index " << idx;
    throw std::runtime_error(oss.str());
  }
}

}  // namespace

void validate_sampling_params(const SamplingParams& params) {
  BARYTE_CHECK(std::isfinite(params.temperature) && params.temperature >= 0.0f,
               "SamplingParams temperature must be finite and >= 0");
  BARYTE_CHECK(params.top_k >= 0, "SamplingParams top_k must be >= 0");
  BARYTE_CHECK(std::isfinite(params.top_p) && params.top_p > 0.0f && params.top_p <= 1.0f,
               "SamplingParams top_p must be finite and in (0, 1]");
}

Top2Diagnostics compute_top2_f32(const float* logits, int vocab_size) {
  BARYTE_CHECK(vocab_size > 0, "compute_top2_f32 requires vocab_size > 0");
  BARYTE_CHECK(logits != nullptr, "compute_top2_f32 received null logits pointer");

  float best1_val = -std::numeric_limits<float>::infinity();
  std::int32_t best1_id = -1;
  float best2_val = -std::numeric_limits<float>::infinity();
  std::int32_t best2_id = -1;

  for (int i = 0; i < vocab_size; ++i) {
    const float v = logits[i];
    check_logit_finite_or_neg_inf(v, i);
    if (best1_id < 0 || v > best1_val) {
      best2_val = best1_val;
      best2_id = best1_id;
      best1_val = v;
      best1_id = static_cast<std::int32_t>(i);
    } else if (best2_id < 0 || v > best2_val) {
      best2_val = v;
      best2_id = static_cast<std::int32_t>(i);
    }
  }

  if (!std::isfinite(best1_val)) {
    throw std::runtime_error("Sampler encountered all -Inf logits (no finite candidate)");
  }

  Top2Diagnostics diag{};
  diag.top1_id = best1_id;
  diag.top1_logit = best1_val;
  diag.top2_id = best2_id;
  diag.top2_logit = best2_val;
  if (best2_id < 0 || !std::isfinite(best2_val)) {
    diag.margin = std::numeric_limits<float>::infinity();
  } else {
    diag.margin = best1_val - best2_val;
  }
  return diag;
}

Top2Diagnostics compute_top2_f16(const __half* logits, int vocab_size) {
  BARYTE_CHECK(vocab_size > 0, "compute_top2_f16 requires vocab_size > 0");
  BARYTE_CHECK(logits != nullptr, "compute_top2_f16 received null logits pointer");

  std::vector<float> logits_f32(static_cast<std::size_t>(vocab_size));
  for (int i = 0; i < vocab_size; ++i) {
    logits_f32[static_cast<std::size_t>(i)] = __half2float(logits[i]);
  }
  return compute_top2_f32(logits_f32.data(), vocab_size);
}

SampleResult sample_token_f32(const float* logits, int vocab_size, const SamplingParams& params,
                              double draw) {
  const Top2Diagnostics top2 = compute_top2_f32(logits, vocab_size);

  SampleResult result{};
  result.top2 = top2;

  if (params.temperature <= 0.0f) {
    result.token_id = top2.top1_id;
    return result;
  }

  const double inv_temp = 1.0 / static_cast<double>(params.temperature);
  const double max_raw = static_cast<double>(top2.top1_logit);
  std::vector<Candidate> candidates;
  candidates.reserve(static_cast<std::size_t>(vocab_size));
  for (int i = 0; i < vocab_size; ++i) {
    const float v = logits[i];
    if (std::isfinite(v)) {
      // Shift by max_raw before dividing by temperature so tiny temperatures underflow
      // non-maximal logits cleanly toward -inf instead of overflowing to +inf.
      const double shifted = (static_cast<double>(v) - max_raw) * inv_temp;
      candidates.push_back(Candidate{shifted, static_cast<std::int32_t>(i)});
    }
  }

  BARYTE_CHECK(!candidates.empty(), "Sampler has no finite candidates");

  const bool apply_top_k =
      (params.top_k > 0) && (static_cast<std::size_t>(params.top_k) < candidates.size());
  const bool apply_top_p = (params.top_p < 1.0f);

  if (apply_top_k) {
    const std::size_t k = static_cast<std::size_t>(params.top_k);
    std::partial_sort(candidates.begin(),
                      candidates.begin() + static_cast<std::ptrdiff_t>(k),
                      candidates.end(), candidate_better);
    candidates.resize(k);
  } else if (apply_top_p) {
    std::sort(candidates.begin(), candidates.end(), candidate_better);
  }

  double max_scaled = -std::numeric_limits<double>::infinity();
  for (const Candidate& c : candidates) {
    max_scaled = (std::max)(max_scaled, c.scaled_logit);
  }

  std::vector<double> weights(candidates.size());
  double sum_weights = 0.0;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const double w = std::exp(candidates[i].scaled_logit - max_scaled);
    weights[i] = w;
    sum_weights += w;
  }

  if (!std::isfinite(sum_weights) || sum_weights <= 0.0) {
    result.token_id = top2.top1_id;
    return result;
  }

  std::size_t keep_count = candidates.size();
  double kept_sum = sum_weights;
  if (apply_top_p) {
    double cum_prob = 0.0;
    double prefix_weight = 0.0;
    const double threshold = static_cast<double>(params.top_p);
    keep_count = 0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      prefix_weight += weights[i];
      cum_prob = prefix_weight / sum_weights;
      keep_count = i + 1;
      if (cum_prob >= threshold) {
        break;
      }
    }
    kept_sum = prefix_weight;
  }

  const double target = draw * kept_sum;
  double accum = 0.0;
  std::int32_t chosen = candidates[keep_count - 1].token_id;
  for (std::size_t i = 0; i < keep_count; ++i) {
    accum += weights[i];
    if (target < accum) {
      chosen = candidates[i].token_id;
      break;
    }
  }

  result.token_id = chosen;
  return result;
}

SampleResult sample_token_f16(const __half* logits, int vocab_size, const SamplingParams& params,
                              double draw) {
  BARYTE_CHECK(vocab_size > 0, "sample_token_f16 requires vocab_size > 0");
  BARYTE_CHECK(logits != nullptr, "sample_token_f16 received null logits pointer");

  std::vector<float> logits_f32(static_cast<std::size_t>(vocab_size));
  for (int i = 0; i < vocab_size; ++i) {
    logits_f32[static_cast<std::size_t>(i)] = __half2float(logits[i]);
  }
  return sample_token_f32(logits_f32.data(), vocab_size, params, draw);
}

Sampler::Sampler(SamplingParams params) : params_(params), rng_(params.seed) {
  validate_sampling_params(params_);
}

double Sampler::draw() {
  return params_.temperature > 0.0f ? std::uniform_real_distribution<double>(0.0, 1.0)(rng_) : 0.0;
}

void Sampler::reset_seed(std::uint64_t seed) {
  params_.seed = seed;
  rng_.seed(seed);
}

SampleResult Sampler::sample_f32(const float* logits, int vocab_size) {
  return sample_token_f32(logits, vocab_size, params_, draw());
}

SampleResult Sampler::sample_f16(const __half* logits, int vocab_size) {
  return sample_token_f16(logits, vocab_size, params_, draw());
}

}  // namespace baryte
