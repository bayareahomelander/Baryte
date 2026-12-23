#pragma once

#include <cuda_fp16.h>

#include <cstdint>
#include <limits>
#include <random>

namespace baryte {

/**
 * @brief Token sampling configuration.
 *
 * When `temperature <= 0.0f`, exact greedy argmax is performed (with smaller token ID
 * winning ties, matching PyTorch `argmax`). When `temperature > 0.0f`, logits are scaled
 * by `1 / temperature`, optionally truncated by `top_k` (> 0) and nucleus `top_p` (< 1.0),
 * and sampled deterministically using `std::mt19937_64(seed)`.
 */
struct SamplingParams {
  float temperature{0.0f};
  int top_k{0};
  float top_p{1.0f};
  std::uint64_t seed{0};
};

/**
 * @brief Top-2 logit values and margin (`top1_logit - top2_logit`) for near-tie diagnostics.
 */
struct Top2Diagnostics {
  std::int32_t top1_id{0};
  float top1_logit{0.0f};
  std::int32_t top2_id{-1};
  float top2_logit{-std::numeric_limits<float>::infinity()};
  float margin{std::numeric_limits<float>::infinity()};
};

/**
 * @brief Result of sampling a single next token together with top-2 diagnostics.
 */
struct SampleResult {
  std::int32_t token_id{0};
  Top2Diagnostics top2;
};

/**
 * @brief Validates sampling hyperparameters and throws on invalid values.
 */
void validate_sampling_params(const SamplingParams& params);

/**
 * @brief Computes top-2 logits and margin over an FP32 logit vector.
 *
 * Fails loudly on any `NaN`, `+Inf`, or all-`-Inf` input. Ties break deterministically
 * toward the smaller token index.
 */
[[nodiscard]] Top2Diagnostics compute_top2_f32(const float* logits, int vocab_size);

/**
 * @brief Computes top-2 logits and margin over an FP16 logit vector.
 */
[[nodiscard]] Top2Diagnostics compute_top2_f16(const __half* logits, int vocab_size);

/**
 * @brief Picks a token from FP32 or FP16 logits for a given `draw` in [0, 1), which only matters with a
 *        positive temperature. `launch_select_tokens_f16` follows the same rules on the device.
 */
[[nodiscard]] SampleResult sample_token_f32(const float* logits, int vocab_size,
                                            const SamplingParams& params, double draw);
[[nodiscard]] SampleResult sample_token_f16(const __half* logits, int vocab_size,
                                            const SamplingParams& params, double draw);

/**
 * @brief Pure C++20 deterministic token sampler supporting greedy, temperature, top-k, and top-p.
 */
class Sampler {
 public:
  explicit Sampler(SamplingParams params = {});

  [[nodiscard]] const SamplingParams& params() const noexcept { return params_; }

  [[nodiscard]] SampleResult sample_f32(const float* logits, int vocab_size);
  [[nodiscard]] SampleResult sample_f16(const __half* logits, int vocab_size);

  // The draw for the next token, 0 without a temperature. It does not depend on the logits, so it can
  // be made ahead of them.
  [[nodiscard]] double draw();

  void reset_seed(std::uint64_t seed);

 private:
  SamplingParams params_{};
  std::mt19937_64 rng_;
};

}  // namespace baryte
