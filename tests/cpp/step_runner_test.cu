#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_stream.h"
#include "mini_moe_fixture.h"
#include "runtime/model/step_runner.h"

namespace baryte::testing {
namespace {

using kernels::TokenRule;
constexpr auto kNewest = PagedKVPool::kNewest;
const std::vector<int> kBuckets{1, 2, 4, 8, 16, 32, 64, 128};

const PagedKVFormat kInt8{KVDType::INT8, 16, 24}, kInt4{KVDType::INT4, 0, 24};

int bucket(const std::vector<int>& sizes, int rows) {
  const auto it = std::lower_bound(sizes.begin(), sizes.end(), rows);
  return it == sizes.end() ? rows : *it;
}

struct Engine {
  CudaStream stream;
  PagedKVCacheManager manager;
  PagedKVPool pool;
  StepRunner runner;

  Engine(const TransformerModel& model, PagedKVFormat format, int sequences, StepRunner::Options options,
         int max_len = 48)
      : manager({sequences * (max_len + 15) / 16, sequences, max_len}),
        pool(manager, model.num_layers(), model.config().num_key_value_heads, std::max(sequences, 96),
             format),
        runner(model, pool, stream.get(), std::move(options)) {
    for (int s = 0; s < sequences; ++s) EXPECT_TRUE(manager.allocate(s));
  }

  void grow(const std::vector<Row>& rows) {
    for (const Row r : rows) ASSERT_TRUE(pool.append(r.sequence, r.new_tokens, stream.get()));
  }

  // Logits of the last batch, fillers included.
  Halfs logits() {
    Halfs out(std::size_t(pool.rows()) * kVocab);
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(out.data(), runner.logits(), out.size() * sizeof(__half),
                                      cudaMemcpyDeviceToHost, stream.get()));
    stream.synchronize();
    return out;
  }

  // Gives every sequence a prompt of its own length, a few rows per batch.
  void prefill(std::uint32_t seed) {
    const int n = manager.config().max_sequences;
    for (int s = 0; s < n; s += 4) {
      std::vector<Row> rows;
      for (int i = s; i < std::min(n, s + 4); ++i) rows.push_back({i, 1 + (7 * i + 3) % 24});
      int total = 0;
      for (const Row r : rows) total += r.new_tokens;
      grow(rows);
      runner.enqueue(rows, random_tokens(total, seed + s), {});
      (void)runner.wait();
    }
  }
};

std::vector<TokenRule> greedy(const std::vector<Row>& rows) {
  std::vector<TokenRule> out;
  for (const Row r : rows) out.push_back({int(out.size()), r.sequence});
  return out;
}

// Sequences in random order, one new token each.
std::vector<Row> decode_rows(int count, int sequences, std::mt19937& rng) {
  std::vector<Row> rows;
  for (int s = 0; s < sequences; ++s) rows.push_back({s, 1});
  std::shuffle(rows.begin(), rows.end(), rng);
  rows.resize(count);
  return rows;
}

bool finite(const Halfs& logits, int row) {
  return std::all_of(&logits[std::size_t(row) * kVocab], &logits[std::size_t(row) * kVocab] + kVocab,
                     [](__half h) { return std::isfinite(__half2float(h)); });
}

bool all_nan(const Halfs& logits, int row) {
  return std::all_of(&logits[std::size_t(row) * kVocab], &logits[std::size_t(row) * kVocab] + kVocab,
                     [](__half h) { return std::isnan(__half2float(h)); });
}

struct Case {
  const char* name;
  Spec spec;
  PagedKVFormat format;
  int sequences;
};

class Replay : public ::testing::TestWithParam<Case> {};

}  // namespace

// Two copies of the same sequences take the same batches, one from graphs and one kernel by kernel at
// the same padded shape. Nothing may differ by a bit, in any row and after any number of steps.
TEST_P(Replay, MatchesPaddedBatchesBitForBit) {
  const auto& [name, spec, format, sequences] = GetParam();
  // Every size full, just above the size below, and back again.
  const std::vector<int> lives =
      sequences == 128
          ? std::vector<int>{1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 100, 3, 1, 48, 128, 6}
          : std::vector<int>{1, 2, 3, 4, 5, 8, 9, 16, 11, 3, 1, 7, 16};
  const auto model = make_model(spec);
  ASSERT_TRUE(model.uses_fused_moe());
  std::vector<int> sizes(kBuckets.begin(), std::upper_bound(kBuckets.begin(), kBuckets.end(), sequences));
  Engine replayed(model, format, sequences, {sizes}), eager(model, format, sequences, {sizes, false});
  for (auto* e : {&replayed, &eager}) e->prefill(5);
  std::mt19937 rng(3);
  int padded = 0;
  for (int step = 0; step < int(lives.size()); ++step) {
    const int live = lives[step];
    SCOPED_TRACE("step " + std::to_string(step) + " with " + std::to_string(live) + " rows");
    const auto rows = decode_rows(live, sequences, rng);
    const auto ids = random_tokens(live, 100 + step);
    Halfs logits[2];
    std::vector<kernels::SelectedToken> tokens[2];
    for (auto* e : {&replayed, &eager}) {
      e->grow(rows);
      const auto before = e->runner.num_replayed();
      e->runner.enqueue(rows, ids, greedy(rows));
      EXPECT_EQ(e->runner.num_replayed() - before, e == &replayed);
      ASSERT_EQ(e->pool.rows(), bucket(sizes, live));
      const auto result = e->runner.wait();
      EXPECT_EQ(result.rows, live);
      EXPECT_EQ(result.new_tokens, live);
      tokens[e == &eager].assign(result.selected.begin(), result.selected.end());
      logits[e == &eager] = e->logits();
    }
    ASSERT_EQ(logits[0].size(), logits[1].size());
    EXPECT_EQ(std::memcmp(logits[0].data(), logits[1].data(), logits[0].size() * sizeof(__half)), 0);
    for (int r = 0; r < live; ++r) {
      EXPECT_TRUE(finite(logits[0], r)) << r;
      EXPECT_EQ(tokens[0][r].token, ranked(&logits[0][std::size_t(r) * kVocab], 0)) << r;
      EXPECT_EQ(tokens[0][r].token, tokens[1][r].token) << r;
    }
    for (int r = live; r < replayed.pool.rows(); ++r, ++padded) EXPECT_TRUE(all_nan(logits[0], r)) << r;
    if (::testing::Test::HasFailure()) return;
  }
  EXPECT_GT(padded, 0);
}

INSTANTIATE_TEST_SUITE_P(StepRunner, Replay,
                         ::testing::Values(Case{"QwenFp16", {true, true, 128}, kFp16, 128},
                                           Case{"OlmoeFp16", {false, true, 64}, kFp16, 128},
                                           Case{"QwenKivi", {true, true, 128}, kKivi, 128},
                                           Case{"OlmoeKivi", {false, true, 64}, kKivi, 128},
                                           Case{"SymmetricInt8", {true, false, 64}, kInt8, 16},
                                           Case{"SymmetricInt4", {false, false, 128}, kInt4, 16},
                                           Case{"PackedHead", {true, true, 64, true, true}, kFp16, 16},
                                           Case{"TiedHead", {false, true, 64, false, false, true}, kKivi, 16}),
                         [](const auto& info) { return info.param.name; });

// The same step of the same sequences, padded from a graph and as a batch of its own size. Kernels round
// differently at different sizes, within the bounds that hold for any two batch shapes.
TEST(StepRunner, PaddingStaysWithinTheFixedBounds) {
  for (const Spec spec : {Spec{true, true, 128}, Spec{false, true, 64}}) {
    const auto model = make_model(spec);
    for (const auto format : {kFp16, kKivi}) {
      Engine e(model, format, 128, {kBuckets});
      StepRunner plain(model, e.pool, e.stream.get(), {});
      e.prefill(9);
      std::mt19937 rng(4);
      int step = 0;
      for (const int live : {1, 3, 5, 9, 13, 17, 24, 33, 50, 65, 100, 127}) {
        const auto rows = decode_rows(live, 128, rng);
        const auto ids = random_tokens(live, 200 + step++);
        e.grow(rows);
        plain.enqueue(rows, ids, {});
        (void)plain.wait();
        ASSERT_EQ(e.pool.rows(), live);
        Halfs want(std::size_t(live) * kVocab);
        BARYTE_CUDA_CHECK(cudaMemcpy(want.data(), plain.logits(), want.size() * sizeof(__half),
                                     cudaMemcpyDeviceToHost));
        e.runner.enqueue(rows, ids, {});  // runs the uploaded tokens again
        (void)e.runner.wait();
        ASSERT_EQ(e.pool.rows(), bucket(kBuckets, live));
        auto got = e.logits();
        got.resize(want.size());
        expect_w4a16_logits_parity(got, want, kVocab, std::to_string(live) + " rows");
      }
    }
  }
}

// Fillers have no page and no ring, so whatever the cache holds must survive them.
TEST(StepRunner, FillersWriteNoKV) {
  const auto model = make_model({true, true, 64});
  for (const auto format : {kFp16, kKivi, kInt8, kInt4}) {
    Engine e(model, format, 8, {{8}});
    // Unwritten FP16 pages hold whatever was there before. The other formats are filled by the pool.
    if (!e.pool.quantized()) BARYTE_CUDA_CHECK(cudaMemset(e.pool.data(), 0x5a, e.pool.page_bytes()));
    e.stream.synchronize();
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    e.prefill(2);
    const auto snapshot = [&] {
      std::vector<unsigned char> out(e.pool.page_bytes() + e.pool.ring_bytes());
      const void* pages = e.pool.quantized() ? e.pool.quantized_layer(0).records
                                             : static_cast<const void*>(e.pool.data());
      BARYTE_CUDA_CHECK(cudaMemcpy(out.data(), pages, e.pool.page_bytes(), cudaMemcpyDeviceToHost));
      if (e.pool.ring_bytes())
        BARYTE_CUDA_CHECK(cudaMemcpy(out.data() + e.pool.page_bytes(), e.pool.quantized_layer(0).recent,
                                     e.pool.ring_bytes(), cudaMemcpyDeviceToHost));
      return out;
    };
    const auto before = snapshot();
    e.runner.enqueue({}, {}, {});  // nothing but fillers
    ASSERT_EQ(e.pool.rows(), 8);
    EXPECT_EQ(e.runner.wait().rows, 0);
    const auto logits = e.logits();
    for (int r = 0; r < 8; ++r) EXPECT_TRUE(all_nan(logits, r));
    EXPECT_TRUE(before == snapshot()) << "format " << int(format.dtype);

    // With live rows, only their own entries may change.
    const std::vector<Row> rows{{5, 1}, {2, 1}, {7, 1}};
    e.grow(rows);
    e.runner.enqueue(rows, random_tokens(3, 1), greedy(rows));
    for (const auto& t : e.runner.wait().selected) EXPECT_GE(t.token, 0);
    if (format.dtype != KVDType::FP16) continue;
    const auto after = snapshot();
    const std::size_t token = std::size_t(kHeadDim) * sizeof(__half);
    const std::size_t plane = e.pool.page_bytes() / (2 * model.num_layers());
    std::vector<bool> written(plane / token);
    for (const Row r : rows) written[e.manager.slot(r.sequence, e.manager.seq_len(r.sequence) - 1)] = true;
    int changed = 0;
    for (std::size_t at = 0; at < after.size(); at += token) {
      if (!std::memcmp(&after[at], &before[at], token)) continue;
      ++changed;
      EXPECT_TRUE(written[at % plane / token]);
    }
    EXPECT_EQ(changed, 3 * 2 * model.num_layers());
  }
}

// A replay skips the host side of the forward, which is what marks K/V as written.
TEST(StepRunner, SequencesCanForkAfterAReplay) {
  const auto model = make_model({true, true, 64});
  for (const auto format : {kFp16, kKivi}) {
    Engine e(model, format, 4, {{4}});
    e.prefill(6);
    e.manager.evict(3);
    const std::vector<Row> rows{{0, 1}, {1, 1}};
    e.grow(rows);
    EXPECT_THROW(e.pool.fork(0, 3, e.stream.get()), std::logic_error);
    e.runner.enqueue(rows, random_tokens(2, 1), {});
    e.pool.fork(0, 3, e.stream.get());  // before the device is done
    (void)e.runner.wait();
    const std::vector<Row> both{{3, 1}, {1, 1}, {0, 1}};
    e.grow(both);
    e.runner.enqueue(both, Tokens{7, 8, 7}, {});
    (void)e.runner.wait();
    const auto logits = e.logits();
    EXPECT_TRUE(finite(logits, 0));
    EXPECT_EQ(std::memcmp(&logits[0], &logits[2 * kVocab], kVocab * sizeof(__half)), 0);
  }
}

// Two steps in flight, each fed from the device, give the tokens and logits of one at a time.
TEST(StepRunner, QueuedStepsContinueFromTokensTheHostHasNotSeen) {
  for (const Spec spec : {Spec{true, true, 128}, Spec{false, true, 64}}) {
    const auto model = make_model(spec);
    for (const auto format : {kFp16, kKivi}) {
      constexpr int kRows = 5, kSteps = 12;
      std::vector<std::vector<kernels::SelectedToken>> texts[2];
      Halfs last[2];
      for (const int ahead : {0, 1}) {
        Engine e(model, format, kRows, {ahead ? std::vector<int>{kRows} : std::vector<int>{}});
        e.prefill(8);
        std::vector<Row> rows;
        for (const int s : {3, 0, 4, 1, 2}) rows.push_back({s, 1});
        Tokens ids = random_tokens(kRows, 1);
        std::mt19937_64 draws(5);
        const auto collect = [&] {
          const auto result = e.runner.wait();
          texts[ahead].emplace_back(result.selected.begin(), result.selected.end());
        };
        for (int t = 0; t < kSteps; ++t) {
          auto rules = greedy(rows);
          for (auto& r : rules) {
            const double draw = std::uniform_real_distribution<double>()(draws);
            if (r.slot % 2) r.temperature = 1.5f, r.top_p = 0.9f, r.draw = draw;
          }
          e.grow(rows);
          e.runner.enqueue(rows, ids, rules);
          if (ahead) {
            ids.assign(kRows, kNewest);
            if (e.runner.in_flight() == 2) collect();
          } else {
            collect();
            for (int r = 0; r < kRows; ++r) ids[r] = texts[0].back()[r].token;
          }
        }
        while (e.runner.in_flight()) collect();
        EXPECT_EQ(e.runner.num_queued(), ahead ? kSteps - 1 : 0);
        last[ahead] = e.logits();
      }
      ASSERT_EQ(texts[1].size(), std::size_t(kSteps));
      for (int t = 0; t < kSteps; ++t) {
        for (int r = 0; r < kRows; ++r) {
          EXPECT_EQ(texts[0][t][r].token, texts[1][t][r].token) << t << " " << r;
          EXPECT_EQ(texts[0][t][r].top_logits[0], texts[1][t][r].top_logits[0]) << t << " " << r;
          EXPECT_EQ(texts[0][t][r].top_logits[1], texts[1][t][r].top_logits[1]) << t << " " << r;
        }
      }
      EXPECT_EQ(std::memcmp(last[0].data(), last[1].data(), last[0].size() * sizeof(__half)), 0);
    }
  }
}

// No copies, host callbacks or allocations, so nothing in a replay can wait for the host.
TEST(StepRunner, AForwardCapturesOnlyKernelsAndMemsets) {
  for (const Spec spec : {Spec{true, true, 128}, Spec{false, false, 64}}) {
    const auto model = make_model(spec);
    for (const auto format : {kFp16, kKivi}) {
      Engine e(model, format, 32, {});
      for (const int rows : {1, 32}) {
        ASSERT_TRUE(e.pool.try_upload({}, e.stream.get(), {}, rows));
        e.stream.synchronize();
        kernels::CublasHandle cublas;
        TransformerModelWorkspace workspace;
        model.reserve_paged(e.pool, workspace);
        auto context = AttentionContext::from_paged_kv(e.pool);
        cudaGraph_t graph;
        BARYTE_CUDA_CHECK(cudaStreamBeginCapture(e.stream.get(), cudaStreamCaptureModeThreadLocal));
        (void)model.forward_logits(ForwardBatch::from_paged(e.pool), context, cublas.get(), workspace,
                                   true, nullptr, e.stream.get());
        BARYTE_CUDA_CHECK(cudaStreamEndCapture(e.stream.get(), &graph));
        std::size_t count = 0;
        BARYTE_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
        std::vector<cudaGraphNode_t> nodes(count);
        BARYTE_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
        for (const auto node : nodes) {
          cudaGraphNodeType type;
          BARYTE_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
          EXPECT_TRUE(type == cudaGraphNodeTypeKernel || type == cudaGraphNodeTypeMemset) << type;
        }
        EXPECT_GT(count, 20u);
        BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));
      }
    }
  }
}

TEST(StepRunner, DefaultGraphsLeaveFewFillers) {
  for (const int max_rows : {1, 2, 7, 16, 19, 24, 100, 128, 300}) {
    const auto sizes = StepRunner::default_graph_rows(max_rows);
    EXPECT_EQ(sizes.back(), max_rows);
    EXPECT_TRUE(std::is_sorted(sizes.begin(), sizes.end()));
    for (int rows = 1; rows <= max_rows; ++rows) EXPECT_LT(16 * (bucket(sizes, rows) - rows), rows);
    for (const int size : kBuckets) {
      if (size <= max_rows) EXPECT_TRUE(std::binary_search(sizes.begin(), sizes.end(), size)) << size;
    }
  }
  EXPECT_EQ(StepRunner::default_graph_rows(128).size(), 64u);
}

TEST(StepRunner, RunsWithoutGraphsAndRejectsMisuse) {
  // 16 experts are too few for the four-stage op, and the reference MoE reads its routing back.
  const auto reference = make_model({true, false, 16});
  Engine plain(reference, kFp16, 4, {{4}});
  plain.prefill(1);
  const std::vector<Row> rows{{1, 1}, {2, 1}};
  plain.grow(rows);
  plain.runner.enqueue(rows, Tokens{1, 2}, greedy(rows));
  EXPECT_EQ(plain.pool.rows(), 2);  // not padded either
  EXPECT_GE(plain.runner.wait().selected[1].token, 0);

  const auto model = make_model({true, true, 64});
  const std::vector<std::vector<int>> bad_sizes{{0, 2}, {2, 2}, {4, 2}, {5}};
  for (const auto& sizes : bad_sizes)
    EXPECT_THROW(Engine(model, kFp16, 4, {sizes}), std::invalid_argument);
  Engine e(model, kFp16, 4, {{4}});
  EXPECT_THROW((void)e.runner.wait(), std::logic_error);
  e.prefill(1);
  for (int i = 0; i < 2; ++i) {
    e.grow(rows);
    e.runner.enqueue(rows, Tokens{1, 2}, greedy(rows));
  }
  e.grow(rows);
  EXPECT_THROW(e.runner.enqueue(rows, Tokens{1, 2}, {}), std::logic_error);  // two in flight
  (void)e.runner.wait();
  EXPECT_THROW(e.runner.enqueue(rows, Tokens{1, 2}, std::vector<TokenRule>(5)), std::invalid_argument);
  for (const TokenRule& bad : {TokenRule{2}, TokenRule{-1}, TokenRule{0, 4}, TokenRule{0, -2}})
    EXPECT_THROW(e.runner.enqueue(rows, Tokens{1, 2}, {&bad, 1}), std::invalid_argument);
  EXPECT_THROW(e.runner.enqueue(rows, Tokens{1, -2}, {}), std::invalid_argument);
  EXPECT_THROW(e.runner.enqueue(rows, {}, {}), std::invalid_argument);  // would replay stale tokens
  const std::vector<Row> chunk{{0, 2}};
  e.grow(chunk);
  EXPECT_THROW(e.runner.enqueue(chunk, Tokens{1, kNewest}, {}), std::invalid_argument);
  EXPECT_THROW((void)e.pool.try_upload(rows, e.stream.get(), Tokens{1, 2}, 5), std::invalid_argument);
}

}  // namespace baryte::testing
