#pragma once

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "kernels/moe/align_plan.h"
#include "runtime/loader/json_lite.h"

namespace baryte::bench {

inline constexpr int kMoeBenchTopK = 8;

struct RoutingStats {
  int active_experts{0};
  int tallest_bucket{0};
  double mean_bucket{0.0};
  int live_tiles{0};
  double pad_waste_ratio{0.0};
};

inline std::uint32_t hash_u32(std::uint32_t v) noexcept {
  v = (v ^ (v >> 16)) * 0x7feb352du;
  v = (v ^ (v >> 15)) * 0x846ca68bu;
  return v ^ (v >> 16);
}

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline std::uint64_t make_real_route_seed(int num_experts, int layer_idx, int batch_size) noexcept {
  return static_cast<std::uint64_t>(3500 + num_experts * 100 + layer_idx * 17 + batch_size);
}

inline std::uint64_t make_zipf_route_seed(int num_experts, double skew, int batch_size) noexcept {
  const int skew_tenths = static_cast<int>(std::llround(skew * 10.0));
  return static_cast<std::uint64_t>(3600 + num_experts * 100 + skew_tenths * 17 + batch_size);
}

inline std::string read_text_file(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary);
  BARYTE_CHECK(ifs.is_open(), "Failed to open audit JSON file: " + path.string());
  std::ostringstream oss;
  oss << ifs.rdbuf();
  BARYTE_CHECK(ifs.good() || ifs.eof(), "Failed while reading audit JSON file: " + path.string());
  return oss.str();
}

/**
 * @brief Loads `layers[layer_idx].routing.all.expert_counts` (or `by_domain.<domain>.expert_counts`)
 *        from a Baryte FP16/routing audit JSON and normalizes to a probability distribution.
 */
inline std::vector<double> load_real_expert_probs(const std::filesystem::path& audit_path,
                                                  int target_layer, int expected_experts,
                                                  const std::string& domain = "all") {
  const std::string text = read_text_file(audit_path);
  const baryte::json::JsonValue root = baryte::json::parse_json(text);
  const auto& layers = root.at("layers").as_array();

  const baryte::json::JsonValue* matched_layer = nullptr;
  for (const auto& entry : layers) {
    if (entry.is_object() && entry.contains("layer") &&
        entry.at("layer").as_int64() == static_cast<std::int64_t>(target_layer)) {
      matched_layer = &entry;
      break;
    }
  }
  BARYTE_CHECK(matched_layer != nullptr,
               "Layer " + std::to_string(target_layer) + " not found in " + audit_path.string());

  const auto& routing = matched_layer->at("routing");
  const baryte::json::JsonValue& bucket =
      (domain == "all") ? routing.at("all") : routing.at("by_domain").at(domain);
  const auto& counts_arr = bucket.at("expert_counts").as_array();
  BARYTE_CHECK(static_cast<int>(counts_arr.size()) == expected_experts,
               "expert_counts length mismatch in " + audit_path.string() + " layer " +
                   std::to_string(target_layer));

  std::vector<double> probs(static_cast<std::size_t>(expected_experts), 0.0);
  double sum = 0.0;
  for (int e = 0; e < expected_experts; ++e) {
    const double c = counts_arr[static_cast<std::size_t>(e)].as_double();
    BARYTE_CHECK(c >= 0.0 && std::isfinite(c), "Invalid negative or non-finite expert count");
    probs[static_cast<std::size_t>(e)] = c;
    sum += c;
  }
  BARYTE_CHECK(sum > 0.0, "Audit expert_counts sum must be positive");
  for (double& p : probs) {
    p /= sum;
  }
  return probs;
}

/**
 * @brief Builds normalized Zipf probabilities `p_e proportional to (e + 1)^(-s)`.
 */
inline std::vector<double> make_zipf_probs(int num_experts, double s) {
  BARYTE_CHECK(num_experts >= kMoeBenchTopK, "num_experts must be >= 8");
  std::vector<double> probs(static_cast<std::size_t>(num_experts), 0.0);
  double sum = 0.0;
  for (int e = 0; e < num_experts; ++e) {
    const double w = std::pow(static_cast<double>(e + 1), -s);
    probs[static_cast<std::size_t>(e)] = w;
    sum += w;
  }
  for (double& p : probs) {
    p /= sum;
  }
  return probs;
}

/**
 * @brief Deterministic weighted top-8 sampling without replacement per token via
 *        exponential race keys `k_e = -ln(u_e) / p_e` (equivalent to Gumbel-top-k).
 *
 * Returns `target_ids[T * 8]` where each token has 8 strictly distinct experts in `[0, E)`
 * ordered by ascending exponential key (descending selection preference).
 */
inline std::vector<std::int32_t> sample_weighted_topk_without_replacement(
    const std::vector<double>& probs, int num_tokens, std::uint64_t seed) {
  const int num_experts = static_cast<int>(probs.size());
  BARYTE_CHECK(num_experts >= kMoeBenchTopK, "num_experts must be >= 8");
  BARYTE_CHECK(num_tokens > 0, "num_tokens must be positive");

  int nonzero_experts = 0;
  for (double p : probs) {
    if (p > 0.0) {
      ++nonzero_experts;
    }
  }
  BARYTE_CHECK(nonzero_experts >= kMoeBenchTopK,
               "At least 8 experts must have positive routing probability");

  std::vector<std::pair<double, std::int32_t>> scored(static_cast<std::size_t>(num_experts));
  std::vector<std::int32_t> target_ids(
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(kMoeBenchTopK), 0);

  for (int t = 0; t < num_tokens; ++t) {
    const std::uint64_t t_mix = seed ^ (static_cast<std::uint64_t>(t) * 0x9E3779B97F4A7C15ULL);
    for (int e = 0; e < num_experts; ++e) {
      const double p = probs[static_cast<std::size_t>(e)];
      const std::uint64_t z =
          splitmix64(t_mix ^ (static_cast<std::uint64_t>(e) * 0xD1B54A32D192ED03ULL));
      const double u =
          (static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
      const double key =
          (p > 0.0) ? (-std::log(u) / p) : std::numeric_limits<double>::infinity();
      scored[static_cast<std::size_t>(e)] = {key, static_cast<std::int32_t>(e)};
    }
    std::partial_sort(scored.begin(), scored.begin() + kMoeBenchTopK, scored.end(),
                      [](const auto& a, const auto& b) {
                        if (a.first != b.first) {
                          return a.first < b.first;
                        }
                        return a.second < b.second;
                      });
    for (int r = 0; r < kMoeBenchTopK; ++r) {
      target_ids[static_cast<std::size_t>(t) * kMoeBenchTopK + static_cast<std::size_t>(r)] =
          scored[static_cast<std::size_t>(r)].second;
    }
  }
  return target_ids;
}

/**
 * @brief Builds collapse routing where every token routes to experts `0..7`
 *        (`active_experts == 8`, `tallest_bucket == num_tokens`).
 */
inline std::vector<std::int32_t> make_collapse_routes(int num_tokens) {
  BARYTE_CHECK(num_tokens > 0, "num_tokens must be positive");
  std::vector<std::int32_t> target_ids(
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(kMoeBenchTopK), 0);
  for (int t = 0; t < num_tokens; ++t) {
    for (int r = 0; r < kMoeBenchTopK; ++r) {
      target_ids[static_cast<std::size_t>(t) * kMoeBenchTopK + static_cast<std::size_t>(r)] = r;
    }
  }
  return target_ids;
}

inline RoutingStats compute_routing_stats(const std::vector<std::int32_t>& target_ids,
                                          int num_tokens, int num_experts) {
  std::vector<int> counts(static_cast<std::size_t>(num_experts), 0);
  for (std::int32_t id : target_ids) {
    BARYTE_CHECK(id >= 0 && id < num_experts, "target_ids contains out-of-range expert id");
    ++counts[static_cast<std::size_t>(id)];
  }
  RoutingStats stats{};
  for (int c : counts) {
    if (c > 0) {
      ++stats.active_experts;
      if (c > stats.tallest_bucket) {
        stats.tallest_bucket = c;
      }
      stats.live_tiles += (c + baryte::kernels::kMoeTileRows - 1) / baryte::kernels::kMoeTileRows;
    }
  }
  stats.mean_bucket =
      static_cast<double>(num_tokens * kMoeBenchTopK) / static_cast<double>(num_experts);
  stats.pad_waste_ratio =
      stats.mean_bucket > 0.0 ? (static_cast<double>(stats.tallest_bucket) / stats.mean_bucket)
                              : 0.0;
  return stats;
}

/**
 * @brief Constructs exact order-independent non-zero-compressed FP16 router weights `[E, H]`:
 *        - `W[e, e] = 1.0` (keeps top-8 logits in `[0.625, 1.5]` where 1 FP16 ULP is `<= 2^-10`,
 *          preventing cuBLAS Split-K FP16 rounding from perturbing softmax weights beyond `1e-3`)
 *        - `W[e, k] = +/- (1 / 2048)` for `k != e` (exact powers of two, zero all-zero lines).
 */
inline std::vector<__half> build_router_weight_f16(int num_experts, int hidden_size,
                                                   std::uint32_t seed) {
  BARYTE_CHECK(num_experts > 0 && hidden_size >= num_experts,
               "build_router_weight_f16 requires hidden_size >= num_experts > 0");
  std::vector<__half> w(static_cast<std::size_t>(num_experts) *
                        static_cast<std::size_t>(hidden_size));
  const __half diag_h = __float2half_rn(1.0f);
  const __half pos_eps = __float2half_rn(1.0f / 2048.0f);
  const __half neg_eps = __float2half_rn(-1.0f / 2048.0f);

  for (int e = 0; e < num_experts; ++e) {
    const std::size_t row_off = static_cast<std::size_t>(e) * static_cast<std::size_t>(hidden_size);
    for (int k = 0; k < hidden_size; ++k) {
      if (k == e) {
        w[row_off + static_cast<std::size_t>(k)] = diag_h;
      } else {
        const std::uint32_t h =
            hash_u32(seed ^ (static_cast<std::uint32_t>(e) * 2654435761u) ^
                     (static_cast<std::uint32_t>(k) * 2246822519u));
        w[row_off + static_cast<std::size_t>(k)] = (h & 1u) ? pos_eps : neg_eps;
      }
    }
  }
  return w;
}

/**
 * @brief Constructs FP16 hidden states `[T, H]` that drive both `moe_router_topk` and
 *        `cublasGemmEx + ref_topk_softmax` to produce exact `target_ids[T, 8]` with zero
 *        reduction-order sensitivity:
 *        - `x[t, e] = 1.5 - 0.125 * rank` for token `t`'s `rank`-th (`0..7`) target expert
 *        - `x[t, k] = 0.0` for unselected `k < E`
 *        - `x[t, k] in {-4,-3,-2,-1,+1,+2,+3,+4} / 8.0` (exact multiples of `2^-3`) for `k >= E`.
 *
 * Every product `x[t, k] * W[e, k]` is an exact integer multiple of `2^-14` with sum magnitude
 * `< 2^15 << 2^24`, making the FP32 dot product 100% associative across reduction trees and
 * separating adjacent ranks by `0.125` (~17x the noise std `~0.0074`, unselected gap `0.625` ~84x).
 */
inline std::vector<__half> build_routed_hidden_f16(const std::vector<std::int32_t>& target_ids,
                                                   int num_tokens, int num_experts, int hidden_size,
                                                   std::uint32_t seed) {
  BARYTE_CHECK(static_cast<int>(target_ids.size()) == num_tokens * kMoeBenchTopK,
               "target_ids size mismatch");
  BARYTE_CHECK(hidden_size >= num_experts, "hidden_size must be >= num_experts");

  const __half zero_h = __float2half_rn(0.0f);
  std::vector<__half> x(
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(hidden_size), zero_h);

  static constexpr float kTailVals[8] = {-0.5f, -0.375f, -0.25f, -0.125f,
                                         0.125f, 0.25f, 0.375f, 0.5f};
  __half tail_h[8];
  for (int i = 0; i < 8; ++i) {
    tail_h[i] = __float2half_rn(kTailVals[i]);
  }

  for (int t = 0; t < num_tokens; ++t) {
    const std::size_t row_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden_size);
    for (int r = 0; r < kMoeBenchTopK; ++r) {
      const int e = target_ids[static_cast<std::size_t>(t) * kMoeBenchTopK +
                               static_cast<std::size_t>(r)];
      BARYTE_CHECK(e >= 0 && e < num_experts, "target_ids expert index out of range");
      x[row_off + static_cast<std::size_t>(e)] =
          __float2half_rn(1.5f - 0.125f * static_cast<float>(r));
    }
    const std::uint32_t t_mix = seed ^ (static_cast<std::uint32_t>(t) * 3266489917u);
    for (int k = num_experts; k < hidden_size; ++k) {
      const std::uint32_t h = hash_u32(t_mix ^ (static_cast<std::uint32_t>(k) * 668265263u));
      x[row_off + static_cast<std::size_t>(k)] = tail_h[h & 7u];
    }
  }
  return x;
}

}  // namespace baryte::bench
