#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/sampling/select_token.h"
#include "runtime/model/sampler.h"

namespace baryte::testing {
namespace {

using kernels::SelectedToken;
using kernels::TokenRule;
using Halfs = std::vector<__half>;
constexpr float kInf = std::numeric_limits<float>::infinity();

// Runs the rules with rules and results in pinned host memory, as the runtime does.
std::vector<SelectedToken> select(const Halfs& logits, int vocab, const std::vector<TokenRule>& rules,
                                  std::vector<std::int32_t>* newest = nullptr) {
  CudaStream stream;
  DeviceBuffer x(logits.size() * sizeof(__half));
  x.copy_from_host(logits.data(), x.size_bytes());
  PinnedBuffer in(rules.size() * sizeof(TokenRule)), out(rules.size() * sizeof(SelectedToken));
  std::copy(rules.begin(), rules.end(), in.data_as<TokenRule>());
  DeviceBuffer tokens(newest ? newest->size() * sizeof(std::int32_t) : 0);
  if (newest) tokens.copy_from_host(newest->data(), tokens.size_bytes());
  kernels::launch_select_tokens_f16(x.data_as<__half>(), vocab, in.data_as<TokenRule>(),
                                    int(rules.size()), tokens.data_as<std::int32_t>(),
                                    out.data_as<SelectedToken>(), stream.get());
  stream.synchronize();
  if (newest) tokens.copy_to_host(newest->data(), tokens.size_bytes());
  const auto* p = out.data_as<SelectedToken>();
  return {p, p + rules.size()};
}

enum class Shape { kSpread, kTies, kMasked, kFlat };

// Spread logits already tie often, because FP16 has few values. The others make ties the rule, mask most
// tokens, or make all of them equal.
Halfs make_logits(int rows, int vocab, Shape shape, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 3.0f);
  Halfs out(std::size_t(rows) * vocab);
  for (auto& h : out) {
    float v = normal(rng);
    if (shape == Shape::kTies) v = float(int(v));
    if (shape == Shape::kMasked && rng() % 8) v = -kInf;
    if (shape == Shape::kFlat) v = -2.5f;
    if (v == 0.0f && rng() % 2) v = -0.0f;
    h = __float2half(v);
  }
  if (shape == Shape::kMasked) {
    for (int r = 0; r < rows; ++r) out[std::size_t(r) * vocab + rng() % vocab] = __float2half(-9.0f);
  }
  return out;
}

void expect_same_top2(const SelectedToken& got, const __half* row, int vocab, const std::string& label) {
  const auto want = compute_top2_f16(row, vocab);
  EXPECT_EQ(got.top_ids[0], want.top1_id) << label;
  EXPECT_EQ(got.top_ids[1], want.top2_id) << label;
  EXPECT_EQ(got.top_logits[0], want.top1_logit) << label;
  EXPECT_EQ(got.top_logits[1], want.top2_logit) << label;
}

}  // namespace

TEST(SelectToken, GreedyTokenAndTopTwoMatchTheHostSampler) {
  for (const int vocab : {1, 2, 31, 32, 33, 512, 513, 1000, 50304, 151936}) {
    for (const auto shape : {Shape::kSpread, Shape::kTies, Shape::kMasked, Shape::kFlat}) {
      constexpr int kRows = 5;
      const auto logits = make_logits(kRows, vocab, shape, vocab + int(shape));
      // Rows in any order, one of them twice, as for samples that share a prompt.
      std::vector<TokenRule> rules;
      for (const int row : {3, 0, 4, 1, 0, 2}) rules.push_back({row, int(rules.size()) * 2});
      std::vector<std::int32_t> newest(12, -7);
      const auto got = select(logits, vocab, rules, &newest);
      for (std::size_t i = 0; i < rules.size(); ++i) {
        const std::string label = std::to_string(vocab) + " shape " + std::to_string(int(shape));
        expect_same_top2(got[i], &logits[std::size_t(rules[i].row) * vocab], vocab, label);
        EXPECT_EQ(got[i].token, got[i].top_ids[0]) << label;
        EXPECT_EQ(newest[2 * i], got[i].token) << label;
        EXPECT_EQ(newest[2 * i + 1], -7) << label;
      }
    }
  }
}

// The same draws give the same tokens as on the host, except where one lands within rounding of the
// border between two tokens. None of these does.
TEST(SelectToken, SampledTokensMatchTheHostSampler) {
  std::mt19937_64 rng(1);
  std::uniform_real_distribution<double> uniform;
  int cases = 0, different = 0, beyond_best = 0;
  for (const int vocab : {1, 33, 1000, 50304}) {
    const int draws = vocab < 50304 ? 24 : 1;
    for (const auto shape : {Shape::kSpread, Shape::kTies, Shape::kMasked, Shape::kFlat}) {
      const auto logits = make_logits(2, vocab, shape, vocab + 7 * int(shape));
      std::vector<TokenRule> rules;
      std::vector<std::int32_t> want;
      for (const float temperature : {1e-40f, 0.3f, 1.0f, 1.7f, 60.0f}) {
        for (const int top_k : {0, 1, 2, 40, vocab - 1, vocab, vocab + 5}) {
          for (const float top_p : {1.0f, 0.999f, 0.9f, 0.5f, 1e-6f}) {
            for (int i = 0; i < draws; ++i) {
              const int row = i % 2;
              const TokenRule rule{row, -1, temperature, top_k, top_p, uniform(rng)};
              rules.push_back(rule);
              want.push_back(sample_token_f16(&logits[std::size_t(row) * vocab], vocab,
                                              {temperature, top_k, top_p}, rule.draw).token_id);
            }
          }
        }
      }
      const auto got = select(logits, vocab, rules);
      for (std::size_t i = 0; i < rules.size(); ++i, ++cases) {
        const auto& r = rules[i];
        different += got[i].token != want[i];
        beyond_best += got[i].token != got[i].top_ids[0];
        ASSERT_EQ(got[i].token, want[i])
            << "vocab " << vocab << " shape " << int(shape) << " row " << r.row << " temperature "
            << r.temperature << " top_k " << r.top_k << " top_p " << r.top_p << " draw " << r.draw;
        expect_same_top2(got[i], &logits[std::size_t(r.row) * vocab], vocab, "sampled");
      }
    }
  }
  std::printf("%d draws, %d different, %d not the best token\n", cases, different, beyond_best);
  EXPECT_GT(beyond_best, 5000);  // or the draws would not matter
}

TEST(SelectToken, DrawsAtBothEndsStayInsideTheKeptTokens) {
  constexpr int kVocab = 700;
  const auto logits = make_logits(1, kVocab, Shape::kSpread, 5);
  const auto top2 = compute_top2_f16(logits.data(), kVocab);
  const double last = std::nextafter(1.0, 0.0);
  const auto got = select(logits, kVocab,
                          {{0, -1, 1.0f, 2, 1.0f, 0.0}, {0, -1, 1.0f, 2, 1.0f, last},
                           {0, -1, 1.0f, 0, 1.0f, 0.0}, {0, -1, 1.0f, 0, 1.0f, last},
                           {0, -1, 1.0f, 0, 0.999f, last}});
  EXPECT_EQ(got[0].token, top2.top1_id);
  EXPECT_EQ(got[1].token, top2.top2_id);
  EXPECT_EQ(got[2].token, 0);  // without top_k or top_p the running probability goes by ID
  EXPECT_EQ(got[3].token, kVocab - 1);
  EXPECT_GE(got[4].token, 0);
}

TEST(SelectToken, ReportsRowsWithoutAUsableLogit) {
  constexpr int kVocab = 1000;
  auto logits = make_logits(5, kVocab, Shape::kSpread, 9);
  logits[0 * kVocab + 999] = __float2half(std::numeric_limits<float>::quiet_NaN());
  logits[1 * kVocab + 500] = __float2half(kInf);
  std::fill_n(&logits[2 * kVocab], kVocab, __float2half(-kInf));
  logits[4 * kVocab + 3] = __half_raw{0xfe00};  // a NaN with its sign set
  for (const float temperature : {0.0f, 1.0f}) {
    std::vector<TokenRule> rules;
    for (int row = 0; row < 5; ++row) rules.push_back({row, row, temperature, 0, 0.9f, 0.5});
    std::vector<std::int32_t> newest(5, 77);
    const auto got = select(logits, kVocab, rules, &newest);
    for (const int row : {0, 1, 2, 4}) {
      EXPECT_EQ(got[row].token, -1) << row;
      EXPECT_EQ(newest[row], -1) << row;
    }
    EXPECT_GE(got[3].token, 0);
    EXPECT_EQ(newest[3], got[3].token);
  }
}

TEST(SelectToken, RejectsBadArguments) {
  const TokenRule rule;
  SelectedToken out;
  const __half x{};
  EXPECT_THROW(kernels::launch_select_tokens_f16(&x, 0, &rule, 1, nullptr, &out, nullptr),
               std::invalid_argument);
  EXPECT_THROW(kernels::launch_select_tokens_f16(&x, 1 << 24, &rule, 1, nullptr, &out, nullptr),
               std::invalid_argument);
  EXPECT_THROW(kernels::launch_select_tokens_f16(nullptr, 8, &rule, 1, nullptr, &out, nullptr),
               std::invalid_argument);
  EXPECT_THROW(kernels::launch_select_tokens_f16(&x, 8, &rule, -1, nullptr, &out, nullptr),
               std::invalid_argument);
  EXPECT_NO_THROW(kernels::launch_select_tokens_f16(nullptr, 8, nullptr, 0, nullptr, nullptr, nullptr));
}

}  // namespace baryte::testing
