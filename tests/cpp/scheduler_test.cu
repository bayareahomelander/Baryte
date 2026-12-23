#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/linear/cublas_gemm.h"
#include "mini_moe_fixture.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/scheduler/serving_engine.h"

namespace baryte::testing {
namespace {

using Key = std::pair<RequestId, int>;  // request and sample
constexpr int kDim = 128;

Request make_request(Tokens prompt, int max_new, int samples = 1, Tokens stop = {}) {
  return {std::move(prompt), max_new, samples, std::move(stop)};
}

__global__ void cache_tokens_kernel(std::uint16_t* pool, std::size_t plane, int planes,
                                    const std::int32_t* slots, const std::int64_t* ids,
                                    const std::int64_t* positions, int count) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    for (int p = 0; p < planes; ++p) {
      auto* entry = pool + p * plane + std::size_t(slots[i]) * kDim;
      entry[0] = std::uint16_t(ids[i]);
      entry[1] = std::uint16_t(positions[i]);
      entry[kDim - 1] = std::uint16_t(ids[i] + p);
    }
  }
}

// A stand-in for the model. It caches every token as itself in each layer, and its next token is a
// hash of what the sequence's pages hold. Any wrong page, copy, position or order changes the text.
std::int64_t next_token(std::uint32_t hash) { return hash % 5000; }
std::uint32_t mix(std::uint32_t hash, std::int64_t token) {
  return (hash ^ std::uint32_t(token)) * 16777619u;
}
constexpr std::uint32_t kSeed = 2166136261u;

// What the stand-in generates from a prompt without any scheduler. Sample k starts k tokens apart.
Tokens echo(const Request& r, int sample) {
  std::uint32_t hash = kSeed;
  for (const auto t : r.prompt) hash = mix(hash, t);
  Tokens out;
  while (int(out.size()) < r.max_new_tokens) {
    out.push_back(next_token(hash) + (out.empty() ? sample : 0));
    if (std::count(r.stop_ids.begin(), r.stop_ids.end(), out.back())) break;
    hash = mix(hash, out.back());
  }
  return out;
}

// step() learns the tokens of every step before it plans the next. plan() and collect() can also be
// interleaved, so that the scheduler plans ahead while only the device has the tokens.
struct Echo {
  static constexpr int kLayers = 2;
  CudaStream stream;
  PagedKVCacheManager manager;
  PagedKVPool pool;
  Scheduler scheduler;
  std::vector<std::uint16_t> host;
  std::map<Key, Tokens> made;
  std::map<Key, FinishReason> ended;
  std::vector<std::pair<int, int>> batch;  // slot and new tokens of the last step's rows
  int sampled_rows = 0;
  std::set<Key> started;
  struct Open {
    std::vector<Scheduler::Sample> samples;
    Tokens tokens;
  };
  std::deque<Open> open;
  std::vector<std::int32_t> newest;  // host copy of the pool's
  int from_device = 0, dropped = 0;  // rows that took their token there, tokens after a stop

  Echo(int blocks, int slots, int max_len, Scheduler::Config config)
      : manager({blocks, slots, max_len}),
        pool(manager, kLayers, 1, config.max_batched_tokens),
        scheduler(manager, pool, config, stream.get()),
        host(pool.page_bytes() / 2),
        newest(slots, -1) {
    // No token looks like this, so a page that was never written cannot pass for one.
    BARYTE_CUDA_CHECK(cudaMemsetAsync(pool.data(), 0xff, pool.page_bytes(), stream.get()));
  }

  std::uint32_t read(int slot) const {
    const std::size_t plane = host.size() / (2 * kLayers);
    std::uint32_t hash = kSeed;
    for (int at = 0; at < manager.seq_len(slot); ++at) {
      const std::size_t entry = std::size_t(manager.slot(slot, at)) * kDim;
      const int token = host[entry];
      for (std::size_t p = 0; p < 2 * kLayers; ++p) {
        const auto* e = &host[p * plane + entry];
        if (e[0] != token || e[1] != at || e[kDim - 1] != std::uint16_t(token + p))
          throw std::runtime_error("Stale KV entry");
      }
      hash = mix(hash, token);
    }
    return hash;
  }

  // False if there is nothing left to plan.
  bool plan() {
    const auto s = scheduler.next();
    batch.clear();
    if (s.rows.empty()) return false;
    pool.wait_upload();
    EXPECT_TRUE(pool.try_upload(s.rows, stream.get(), s.token_ids));
    pool.resolve_token_ids(stream.get());
    from_device += int(std::count(s.token_ids.begin(), s.token_ids.end(), PagedKVPool::kNewest));
    cache_tokens_kernel<<<4, 64, 0, stream.get()>>>(
        reinterpret_cast<std::uint16_t*>(pool.data()), host.size() / (2 * kLayers), 2 * kLayers,
        pool.slot_mapping(), pool.token_ids(), pool.positions(), pool.tokens());
    BARYTE_CUDA_CHECK_LAST();
    pool.commit();
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(host.data(), pool.data(), pool.page_bytes(),
                                      cudaMemcpyDeviceToHost, stream.get()));
    stream.synchronize();

    for (const Row r : s.rows) batch.push_back({r.sequence, r.new_tokens});
    sampled_rows = s.sampled_rows;
    Open step{{s.samples.begin(), s.samples.end()}, {}};
    for (const auto& sample : s.samples) {
      EXPECT_LT(sample.row, s.sampled_rows);
      const bool first = started.insert({sample.request, sample.index}).second;
      step.tokens.push_back(next_token(read(s.rows[sample.row].sequence)) + (first ? sample.index : 0));
      if (sample.slot >= 0) newest[sample.slot] = std::int32_t(step.tokens.back());
    }
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(pool.newest_tokens(), newest.data(), newest.size() * sizeof(newest[0]),
                                      cudaMemcpyHostToDevice, stream.get()));
    stream.synchronize();
    open.push_back(std::move(step));
    return true;
  }

  // Delivers the tokens of the oldest open step.
  void collect() {
    const Open step = std::move(open.front());
    open.pop_front();
    int next = 0;
    const auto skip_to = [&](int sample) {  // only sequences that have ended may be missing
      for (; next < sample; ++next, ++dropped)
        EXPECT_TRUE(ended.count({step.samples[next].request, step.samples[next].index}));
    };
    for (const auto& out : scheduler.finish(step.tokens)) {
      const auto& sample = step.samples.at(out.sample);
      skip_to(out.sample);
      ++next;
      const Key key{out.request, out.index};
      EXPECT_EQ(key, Key(sample.request, sample.index));
      EXPECT_EQ(out.token, step.tokens[out.sample]);
      EXPECT_FALSE(ended.count(key)) << "token after the end";
      made[key].push_back(out.token);
      if (out.finish != FinishReason::kNone) ended[key] = out.finish;
    }
    skip_to(int(step.samples.size()));
  }

  // False once everything has finished.
  bool step() {
    if (!plan()) return false;
    collect();
    return true;
  }

  void expect_drained() const {
    EXPECT_TRUE(scheduler.idle());
    EXPECT_EQ(manager.num_free_blocks(), manager.config().num_blocks);
    for (int s = 0; s < manager.config().max_sequences; ++s) EXPECT_FALSE(manager.active(s));
  }
};

using Batch = std::vector<std::pair<int, int>>;

}  // namespace

TEST(Scheduler, SplitsPromptsAroundDecodesWithinTheBudget) {
  Echo e(64, 3, 128, {20, 16});
  const std::vector<Request> requests{make_request(random_tokens(10, 1), 6),
                                      make_request(random_tokens(40, 2), 2),
                                      make_request(random_tokens(5, 3), 2)};
  for (const auto& r : requests) e.scheduler.submit(r);
  // Slots 0 to 2 hold requests 0 to 2. Rows that sample come first.
  const std::vector<std::pair<Batch, int>> want{
      {{{0, 10}, {1, 10}}, 1},          // the budget cuts prompt 1 short
      {{{0, 1}, {1, 16}, {2, 3}}, 1},   // the chunk limit does, so prompt 2 gets the rest
      {{{0, 1}, {1, 14}, {2, 2}}, 3},   // both prompts end
      {{{0, 1}, {1, 1}, {2, 1}}, 3}};
  for (const auto& [batch, sampled] : want) {
    ASSERT_TRUE(e.step());
    EXPECT_EQ(e.batch, batch);
    EXPECT_EQ(e.sampled_rows, sampled);
  }
  while (e.step()) {
  }
  for (int i = 0; i < 3; ++i) EXPECT_EQ((e.made[{i, 0}]), echo(requests[i], 0));
  e.expect_drained();
}

TEST(Scheduler, AdmitsStrictlyInOrderAndReservesSlotsForSamples) {
  Echo e(64, 3, 128, {32, 32});
  const std::vector<Request> requests{make_request(random_tokens(8, 1), 5),
                                      make_request(random_tokens(40, 2), 4, 3),
                                      make_request(random_tokens(3, 3), 2)};
  for (const auto& r : requests) e.scheduler.submit(r);
  for (int i = 0; i < 5; ++i) {
    ASSERT_TRUE(e.step());
    EXPECT_EQ(e.batch.size(), 1u);  // request 2 would fit, but request 1 needs all three slots
  }
  ASSERT_TRUE(e.step());
  EXPECT_EQ(e.batch, (Batch{{0, 32}}));
  EXPECT_EQ(e.scheduler.num_waiting(), 1);  // two free slots, both spoken for
  ASSERT_TRUE(e.step());
  EXPECT_EQ(e.scheduler.num_running(), 3);
  EXPECT_EQ(e.manager.num_free_blocks(), 64 - 3);  // the samples share all three pages
  while (e.step()) {
  }
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < requests[i].samples; ++k)
      EXPECT_EQ((e.made[{i, k}]), echo(requests[i], k)) << i << " " << k;
  }
  EXPECT_EQ(e.made.size(), 5u);
  e.expect_drained();
}

// Three prompts of four pages in eight. Admitted by free pages alone, all three would start, fill the
// pool halfway through and never move again.
TEST(Scheduler, AdmitsOnlyPromptsThatCanAllFinish) {
  Echo e(8, 3, 64, {48, 16});
  std::vector<Request> requests;
  for (int i = 0; i < 3; ++i) requests.push_back(make_request(random_tokens(60, i), 2));
  for (const auto& r : requests) e.scheduler.submit(r);
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(e.step());
    EXPECT_EQ(e.scheduler.num_running(), 1);  // the second needs a page more than the first leaves
  }
  while (e.step()) {
  }
  EXPECT_EQ(e.scheduler.num_preemptions(), 0);
  for (int i = 0; i < 3; ++i) EXPECT_EQ((e.made[{i, 0}]), echo(requests[i], 0));
  e.expect_drained();
}

TEST(Scheduler, PreemptsTheNewestSequenceAndReplaysIt) {
  Echo e(4, 2, 64, {64, 64});
  const Request old = make_request(random_tokens(30, 1), 30), young = make_request(random_tokens(10, 2), 20);
  e.scheduler.submit(old);
  e.scheduler.submit(young);
  // The old request takes the third and later the last page. The young one cannot start its second.
  std::size_t steps = 0;
  while (e.made[{0, 0}].size() < 30u) {
    ASSERT_TRUE(e.step());
    EXPECT_EQ((e.made[{0, 0}].size()), ++steps);  // never waits
  }
  EXPECT_EQ(e.scheduler.num_preemptions(), 1);
  EXPECT_EQ((e.made[{1, 0}].size()), 7u);
  ASSERT_TRUE(e.step());
  EXPECT_EQ(e.batch, (Batch{{0, 17}}));  // prompt and generated tokens as one chunk, in the freed slot
  while (e.step()) {
  }
  EXPECT_EQ((e.made[{0, 0}]), echo(old, 0));
  EXPECT_EQ((e.made[{1, 0}]), echo(young, 0));
  e.expect_drained();
}

TEST(Scheduler, ServesTheOldestPromptFirst) {
  Echo e(64, 2, 128, {24, 16});
  for (int i = 0; i < 2; ++i) e.scheduler.submit(make_request(random_tokens(60, i), 1));
  for (const Batch& want : {Batch{{0, 16}, {1, 8}}, Batch{{0, 16}, {1, 8}}, Batch{{0, 16}, {1, 8}},
                            Batch{{0, 12}, {1, 12}}, Batch{{1, 16}}}) {
    ASSERT_TRUE(e.step());
    EXPECT_EQ(e.batch, want);
  }
}

TEST(Scheduler, PreemptsNoMoreThanItHasTo) {
  Echo e(6, 3, 64, {48, 48});
  for (int i = 0; i < 3; ++i) e.scheduler.submit(make_request(random_tokens(16, i), 40));
  while (e.scheduler.num_preemptions() == 0) ASSERT_TRUE(e.step());
  // All three held two pages and wanted a third. The newest one's two are enough for the others.
  EXPECT_EQ(e.scheduler.num_preemptions(), 1);
  EXPECT_EQ(e.batch, (Batch{{0, 1}, {1, 1}}));
  EXPECT_EQ(e.manager.num_free_blocks(), 0);
  while (e.step()) {
  }
  e.expect_drained();
}

TEST(Scheduler, FinishesRequestsThatFillTheCacheExactly) {
  for (const int prompt : {1, 20, 32}) {
    Echo e(2, 1, 32, {8, 8});
    const Request r = make_request(random_tokens(prompt, prompt), 33 - prompt);
    for (int i = 0; i < 2; ++i) e.scheduler.submit(r);
    while (e.step()) {
    }
    for (int i = 0; i < 2; ++i) EXPECT_EQ((e.made[{i, 0}]), echo(r, 0)) << prompt;
    e.expect_drained();
  }
}

TEST(Scheduler, FuzzedRequestsGenerateWhatTheyWouldAlone) {
  std::int64_t preemptions = 0, stops = 0, forks = 0, mixed = 0;
  for (std::uint32_t seed = 0; seed < 60; ++seed) {
    SCOPED_TRACE("seed " + std::to_string(seed));
    std::mt19937 rng(seed);
    const auto draw = [&](int lo, int hi) { return lo + int(rng() % std::uint32_t(hi - lo + 1)); };
    const int slots = draw(1, 8), max_len = 120, blocks = draw(8, 20);
    const Scheduler::Config config{draw(slots, slots + 40), draw(1, 32)};
    Echo e(blocks, slots, max_len, config);
    std::vector<Request> requests;
    std::set<Key> decoding;  // got a token in the last step and have not ended
    std::int64_t before = 0;
    while (true) {
      while (requests.size() < 30 && draw(0, 2) == 0) {
        Request r = make_request(random_tokens(draw(1, 60), rng()), draw(1, 60),
                                 draw(0, 3) ? 1 : draw(1, std::min(slots, 3)));
        if (draw(0, 3) == 0) {
          const auto text = echo(r, 0);
          r.stop_ids = {-1, text[rng() % text.size()]};
        }
        ASSERT_EQ(e.scheduler.submit(r), RequestId(requests.size()));
        forks += r.samples - 1;
        requests.push_back(std::move(r));
      }
      const auto earlier = e.made;
      if (!e.step()) {
        if (requests.size() == 30) break;
        continue;
      }
      if (::testing::Test::HasFailure()) return;
      int total = 0, chunks = 0;
      for (const auto& [slot, n] : e.batch) {
        total += n;
        chunks += n > 1;
        EXPECT_LE(n, config.max_chunk);
      }
      EXPECT_LE(total, config.max_batched_tokens);
      mixed += chunks && e.sampled_rows > chunks;
      // Every decoding sequence got a token, except for the newest ones if they were preempted.
      std::set<Key> served;
      for (const auto& [key, text] : e.made) {
        const auto it = earlier.find(key);
        if (it == earlier.end() || text.size() > it->second.size()) served.insert(key);
      }
      std::int64_t stalled = 0;
      for (const auto& key : decoding) {
        if (!served.count(key)) ++stalled;
        else EXPECT_EQ(stalled, 0) << "an older sequence was preempted";
      }
      EXPECT_LE(stalled, e.scheduler.num_preemptions() - before);
      before = e.scheduler.num_preemptions();
      decoding.clear();
      for (const auto& key : served) {
        if (!e.ended.count(key)) decoding.insert(key);
      }
    }
    for (std::size_t i = 0; i < requests.size(); ++i) {
      for (int k = 0; k < requests[i].samples; ++k) {
        const Key key{RequestId(i), k};
        const auto want = echo(requests[i], k);
        EXPECT_EQ(e.made[key], want) << "request " << i << " sample " << k;
        const auto& stop = requests[i].stop_ids;
        const bool stopped = std::count(stop.begin(), stop.end(), want.back());
        ASSERT_TRUE(e.ended.count(key));
        EXPECT_EQ(e.ended[key], stopped ? FinishReason::kStop : FinishReason::kLength);
        stops += stopped;
      }
    }
    e.expect_drained();
    preemptions += e.scheduler.num_preemptions();
  }
  // The run has to have exercised what it is for.
  EXPECT_GT(preemptions, 100);
  EXPECT_GT(stops, 100);
  EXPECT_GT(forks, 100);
  EXPECT_GT(mixed, 100);
}

// Lengths are known ahead, so without stop tokens the batches are the same as if every token were known,
// whether pages are ample or sequences have to be preempted for them.
TEST(Scheduler, PlanningAheadChangesNoBatchWithoutStopTokens) {
  std::int64_t preemptions = 0;
  for (std::uint32_t seed = 0; seed < 16; ++seed) {
    SCOPED_TRACE("seed " + std::to_string(seed));
    std::vector<Request> requests;
    std::mt19937 rng(seed);
    for (int i = 0; i < 20; ++i)
      requests.push_back(
          make_request(random_tokens(1 + int(rng() % 60), i), 1 + int(rng() % 50), 1 + i % 5 / 4 * 2));
    const int blocks = seed % 4 ? 10 + int(rng() % 8) : 60;
    std::vector<std::vector<std::pair<int, int>>> batches[2];
    std::map<Key, Tokens> texts[2];
    for (const int ahead : {0, 1}) {
      Echo e(blocks, 6, 120, {24, 16});
      for (const auto& r : requests) e.scheduler.submit(r);
      while (!e.scheduler.idle()) {
        while (int(e.open.size()) <= ahead && e.plan()) batches[ahead].push_back(e.batch);
        e.collect();
      }
      EXPECT_EQ(e.from_device > 100, ahead == 1);
      EXPECT_EQ(e.dropped, 0);
      e.expect_drained();
      preemptions += e.scheduler.num_preemptions();
      texts[ahead] = e.made;
    }
    EXPECT_EQ(batches[0], batches[1]);
    for (int i = 0; i < int(requests.size()); ++i) {
      for (int k = 0; k < requests[i].samples; ++k) {
        EXPECT_EQ((texts[0][{i, k}]), echo(requests[i], k));
        EXPECT_EQ((texts[1][{i, k}]), echo(requests[i], k));
      }
    }
  }
  EXPECT_GT(preemptions, 50);
}

TEST(Scheduler, AStopTokenCostsOneRowWhenPlanningAhead) {
  Echo e(64, 2, 128, {32, 32});
  Request r = make_request(random_tokens(10, 1), 20);
  const Tokens text = echo(r, 0);
  r.stop_ids = {text[4]};
  e.scheduler.submit(r);
  e.scheduler.submit(make_request(random_tokens(5, 2), 9));
  for (int i = 0; i < 5; ++i) {
    while (e.open.size() < 2) ASSERT_TRUE(e.plan());
    e.collect();
  }
  EXPECT_EQ((e.ended.at({0, 0})), FinishReason::kStop);
  EXPECT_FALSE(e.manager.active(0));  // its row in the open step still runs before the pages are reused
  EXPECT_EQ(e.batch.size(), 2u);
  EXPECT_EQ(e.dropped, 0);
  e.collect();
  EXPECT_EQ(e.dropped, 1);
  while (!e.scheduler.idle()) {
    (void)e.plan();
    e.collect();
  }
  EXPECT_EQ((e.made[{0, 0}]), Tokens(text.begin(), text.begin() + 5));
  EXPECT_EQ((e.made[{1, 0}].size()), 9u);
  e.expect_drained();
}

// Whether the scheduler knows the last tokens varies from step to step. Sequences stop, fork, get
// preempted and are replayed with a token still on its way.
TEST(Scheduler, FuzzedRequestsPlannedAheadGenerateWhatTheyWouldAlone) {
  std::int64_t preemptions = 0, forks = 0, dropped = 0, from_device = 0;
  for (std::uint32_t seed = 0; seed < 60; ++seed) {
    SCOPED_TRACE("seed " + std::to_string(seed));
    std::mt19937 rng(seed + 1000);
    const auto draw = [&](int lo, int hi) { return lo + int(rng() % std::uint32_t(hi - lo + 1)); };
    const int slots = draw(1, 8), max_len = 120, blocks = draw(8, 20);
    Echo e(blocks, slots, max_len, {draw(slots, slots + 40), draw(1, 32)});
    std::vector<Request> requests;
    while (requests.size() < 30 || !e.scheduler.idle()) {
      while (requests.size() < 30 && draw(0, 2) == 0) {
        Request r = make_request(random_tokens(draw(1, 60), rng()), draw(1, 60),
                                 draw(0, 3) ? 1 : draw(1, std::min(slots, 3)));
        if (draw(0, 2) == 0) {
          const auto text = echo(r, draw(0, r.samples - 1));
          r.stop_ids = {-1, text[rng() % text.size()]};
        }
        ASSERT_EQ(e.scheduler.submit(r), RequestId(requests.size()));
        forks += r.samples - 1;
        requests.push_back(std::move(r));
      }
      const bool planned = e.open.size() < 2 && draw(0, 3) && e.plan();
      if (!e.open.empty() && (!planned || draw(0, 1))) e.collect();
      if (::testing::Test::HasFailure()) return;
    }
    for (std::size_t i = 0; i < requests.size(); ++i) {
      for (int k = 0; k < requests[i].samples; ++k) {
        const auto want = echo(requests[i], k);
        const auto& stop = requests[i].stop_ids;
        const bool stopped = std::count(stop.begin(), stop.end(), want.back());
        EXPECT_EQ((e.made[{i, k}]), want) << "request " << i << " sample " << k;
        EXPECT_EQ((e.ended.at({i, k})), stopped ? FinishReason::kStop : FinishReason::kLength);
      }
    }
    e.expect_drained();
    preemptions += e.scheduler.num_preemptions();
    dropped += e.dropped;
    from_device += e.from_device;
  }
  EXPECT_GT(preemptions, 100);
  EXPECT_GT(forks, 100);
  EXPECT_GT(dropped, 100);
  EXPECT_GT(from_device, 1000);
}

TEST(Scheduler, RejectsBadConfigurationsRequestsAndCallOrder) {
  CudaStream stream;
  PagedKVCacheManager manager({8, 4, 100});
  PagedKVPool pool(manager, 1, 1, 32), rings(manager, 1, 1, 32, {KVDType::INT4_KIVI, 32, 8});
  const auto s = stream.get();
  EXPECT_THROW(Scheduler(manager, pool, {3, 8}, s), std::invalid_argument);   // under one per slot
  EXPECT_THROW(Scheduler(manager, pool, {33, 8}, s), std::invalid_argument);  // over the pool
  EXPECT_THROW(Scheduler(manager, pool, {32, 0}, s), std::invalid_argument);
  EXPECT_THROW(Scheduler(manager, rings, {32, 9}, s), std::invalid_argument);  // over the rings
  EXPECT_NO_THROW(Scheduler(manager, rings, {32, 8}, s));
  ASSERT_TRUE(manager.allocate(2));
  EXPECT_THROW(Scheduler(manager, pool, {32, 8}, s), std::invalid_argument);
  manager.evict(2);

  Scheduler scheduler(manager, pool, {32, 8}, s);
  EXPECT_THROW(scheduler.submit(make_request({}, 1)), std::invalid_argument);
  EXPECT_THROW(scheduler.submit(make_request({1}, 0)), std::invalid_argument);
  EXPECT_THROW(scheduler.submit(make_request({1}, 1, 0)), std::invalid_argument);
  EXPECT_THROW(scheduler.submit(make_request({1}, 1, 5)), std::invalid_argument);
  EXPECT_THROW(scheduler.submit(make_request(Tokens(90), 12)), std::invalid_argument);
  EXPECT_TRUE(scheduler.idle());
  EXPECT_TRUE(scheduler.next().rows.empty());
  EXPECT_THROW(scheduler.finish({}), std::logic_error);
  scheduler.submit(make_request(Tokens(4), 2, 2));
  ASSERT_EQ(scheduler.next().samples.size(), 2u);
  EXPECT_THROW((void)scheduler.next(), std::logic_error);  // forks before the forward ran
  EXPECT_THROW(scheduler.finish(Tokens{1}), std::invalid_argument);
  EXPECT_THROW(scheduler.finish(Tokens{1, 2}), std::logic_error);

  PagedKVCacheManager small({2, 1, 100});
  PagedKVPool small_pool(small, 1, 1, 8);
  Scheduler tight(small, small_pool, {8, 8}, s);
  EXPECT_THROW(tight.submit(make_request(Tokens(20), 14)), std::invalid_argument);
  EXPECT_NO_THROW(tight.submit(make_request(Tokens(20), 13)));  // 32 cached tokens

  Echo e(8, 1, 64, {8, 8});
  e.scheduler.submit(make_request(Tokens(4), 9));
  ASSERT_TRUE(e.plan() && e.plan());
  EXPECT_THROW((void)e.plan(), std::logic_error);  // two steps already wait for their tokens
  e.collect();
  EXPECT_TRUE(e.plan());
}

namespace {

struct Trace {
  Tokens tokens;
  Halfs logits;
  std::vector<float> margins;
};

// Runs requests on a mini model. `choose` turns the logits of a sample into its next token, given
// how many it already has.
std::map<Key, Trace> serve(
    const TransformerModel& model, PagedKVFormat format, Scheduler::Config config, int slots,
    int blocks, const std::vector<Request>& requests,
    const std::function<std::int64_t(const Key&, int, const __half*)>& choose,
    std::int64_t* preemptions = nullptr, int* peak = nullptr) {
  CudaStream stream;
  kernels::CublasHandle cublas;
  format.max_chunk = config.max_chunk;
  PagedKVCacheManager manager({blocks, slots, kMaxLen});
  PagedKVPool pool(manager, model.num_layers(), int(model.config().num_key_value_heads),
                   config.max_batched_tokens, format);
  Scheduler scheduler(manager, pool, config, stream.get());
  TransformerModelWorkspace workspace;
  model.reserve_paged(pool, workspace);
  for (const auto& r : requests) scheduler.submit(r);
  std::map<Key, Trace> out;
  Halfs host;
  while (!scheduler.idle()) {
    const auto step = scheduler.next();
    pool.wait_upload();
    EXPECT_TRUE(pool.try_upload(step.rows, stream.get(), step.token_ids));
    auto context = AttentionContext::from_paged_kv(pool);
    const auto* logits = model.forward_logits(ForwardBatch::from_paged(pool), context, cublas.get(),
                                              workspace, true, nullptr, stream.get());
    host.resize(step.rows.size() * kVocab);
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(host.data(), logits, host.size() * sizeof(__half),
                                      cudaMemcpyDeviceToHost, stream.get()));
    stream.synchronize();
    Tokens next;
    for (const auto& s : step.samples) {
      const Key key{s.request, s.index};
      auto& trace = out[key];
      const __half* row = host.data() + s.row * kVocab;
      next.push_back(choose(key, int(trace.tokens.size()), row));
      trace.tokens.push_back(next.back());
      trace.logits.insert(trace.logits.end(), row, row + kVocab);
    }
    scheduler.finish(next);
    if (peak) *peak = std::max(*peak, scheduler.num_running());
  }
  EXPECT_EQ(manager.num_free_blocks(), blocks);
  if (preemptions) *preemptions = scheduler.num_preemptions();
  return out;
}

std::vector<Request> mixed_requests(int count, int max_new, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<Request> out;
  for (int i = 0; i < count; ++i)
    out.push_back(make_request(random_tokens(1 + int(rng() % 120), seed + 7 * i),
                               max_new / 2 + int(rng() % (max_new / 2)), i % 5 == 3 ? 2 + i % 2 : 1));
  return out;
}

// Each sample on its own, as a request without siblings. Sample k takes the k-th best first token and
// is greedy from there.
Trace alone(const TransformerModel& model, PagedKVFormat format, const Request& r, int sample,
            int chunk, const Tokens* forced = nullptr) {
  const auto traces = serve(model, format, {chunk, chunk}, 1, kMaxLen / 16,
                            {make_request(r.prompt, r.max_new_tokens)},
                            [&](const Key&, int at, const __half* logits) {
                              return forced ? (*forced)[at] : ranked(logits, at ? 0 : sample);
                            });
  return traces.at({0, 0});
}

// Concurrent requests follow the tokens they produce alone, so every step compares one prefix.
void check_concurrent(const TransformerModel& model, PagedKVFormat format, int blocks,
                      std::uint32_t seed) {
  const auto requests = mixed_requests(32, 60, seed);
  std::map<Key, Trace> want;
  double control = 0;
  for (int i = 0; i < int(requests.size()); ++i) {
    for (int k = 0; k < requests[i].samples; ++k) {
      auto& trace = want[{i, k}] = alone(model, format, requests[i], k, 24);
      if (format.dtype == KVDType::FP16) continue;
      const auto again = alone(model, format, requests[i], k, 1, &trace.tokens);
      control = std::max(control, worst(token_errors(again.logits, trace.logits)));
    }
  }
  std::int64_t preemptions = 0;
  int peak = 0;
  const auto got = serve(model, format, {60, 24}, 20, blocks, requests,
                         [&](const Key& key, int at, const __half*) { return want.at(key).tokens[at]; },
                         &preemptions, &peak);
  ASSERT_EQ(got.size(), want.size());
  int flips = 0;
  for (const auto& [key, trace] : got) {
    const auto& reference = want.at(key);
    const std::string label =
        "request " + std::to_string(key.first) + " sample " + std::to_string(key.second);
    ASSERT_EQ(trace.tokens, reference.tokens) << label;
    if (format.dtype == KVDType::FP16)
      expect_w4a16_logits_parity(trace.logits, reference.logits, kVocab, label);
    else
      EXPECT_LE(worst(token_errors(trace.logits, reference.logits)), 2 * control) << label;
    for (std::size_t t = 0; t < trace.tokens.size(); ++t) {
      const __half *a = &trace.logits[t * kVocab], *r = &reference.logits[t * kVocab];
      const auto mine = ranked(a, 0), theirs = ranked(r, 0);
      if (mine == theirs) continue;
      ++flips;
      const float gap = __half2float(r[theirs]) - __half2float(r[mine]);
      if (format.dtype == KVDType::FP16) {
        EXPECT_LE(gap, 2 * (2e-3f + 5e-3f * std::abs(__half2float(r[theirs])))) << label;
      }
      std::printf("near-tie flip: %s token %zu, reference gap %.5f\n", label.c_str(), t, gap);
    }
    if (::testing::Test::HasFailure()) return;
  }
  std::printf("%zu samples, %d running at most, %lld preemptions, %d greedy flips\n", got.size(), peak,
              static_cast<long long>(preemptions), flips);
  const bool ample = blocks == 20 * kMaxLen / 16;
  EXPECT_GE(peak, ample ? 16 : 8);
  EXPECT_EQ(preemptions > 0, !ample);
}

}  // namespace

TEST(Scheduler, ConcurrentRequestsMatchSingleRequestsFp16) {
  check_concurrent(make_model({true, true, 128}), kFp16, 20 * kMaxLen / 16, 21);
  check_concurrent(make_model({false, true, 64}), kFp16, 20 * kMaxLen / 16, 22);
}

TEST(Scheduler, ConcurrentRequestsMatchSingleRequestsKivi) {
  check_concurrent(make_model({true, true, 128}), kKivi, 20 * kMaxLen / 16, 23);
  check_concurrent(make_model({false, true, 64}), kKivi, 20 * kMaxLen / 16, 24);
}

TEST(Scheduler, PreemptedRequestsMatchSingleRequests) {
  const auto model = make_model({true, true, 128});
  check_concurrent(model, kFp16, 90, 25);
  check_concurrent(model, kKivi, 90, 26);
}

namespace {

std::map<Key, Trace> drain(ServingEngine& engine, std::vector<int>* batches = nullptr,
                           bool greedy = false) {
  std::map<Key, Trace> out;
  while (!engine.idle()) {
    for (const auto& o : engine.step()) {
      if (greedy) EXPECT_EQ(o.token, o.top2.top1_id);
      auto& trace = out[{o.request, o.index}];
      trace.tokens.push_back(o.token);
      trace.margins.push_back(o.top2.margin);
      EXPECT_GE(o.top2.margin, 0);
    }
    if (batches) batches->push_back(engine.batch_tokens());
  }
  return out;
}

}  // namespace

// Planning ahead and replaying graphs change neither a token nor a logit when no batch is padded, not
// even for requests that fork, sample, or are preempted and replayed.
TEST(ServingEngine, OverlapAndGraphsChangeNothing) {
  const auto model = make_model({true, true, 128});
  const auto requests = mixed_requests(20, 40, 41);
  for (const auto kv : {KVDType::FP16, KVDType::INT4_KIVI}) {
    ServingEngine::Config config;
    config.max_sequences = 12;
    config.kv_blocks = 60;
    config.kv = kv;
    config.kv_window = kv == KVDType::FP16 ? 0 : 32;
    config.batching = {40, 24};
    std::map<Key, Trace> runs[3];
    std::vector<int> batches[3];
    for (const int run : {0, 1, 2}) {
      config.overlap = run > 0;
      config.graph_rows.reset();  // one per row count at this size
      if (run < 2) config.graph_rows.emplace();
      ServingEngine engine(model, config);
      for (std::size_t i = 0; i < requests.size(); ++i)
        engine.submit(requests[i], i % 3 ? SamplingParams{} : SamplingParams{1.2f, 40, 0.95f, i});
      runs[run] = drain(engine, &batches[run]);
      EXPECT_GT(engine.scheduler().num_preemptions(), 0);
      EXPECT_EQ(engine.runner().num_queued() > 0, run > 0);
      EXPECT_EQ(engine.runner().num_replayed() > 0, run == 2);
    }
    for (const int run : {1, 2}) {
      EXPECT_EQ(batches[run], batches[0]);
      ASSERT_EQ(runs[run].size(), runs[0].size());
      for (const auto& [key, trace] : runs[0]) {
        EXPECT_EQ(runs[run].at(key).tokens, trace.tokens) << key.first << " " << key.second;
        EXPECT_EQ(runs[run].at(key).margins, trace.margins) << key.first << " " << key.second;
      }
    }
  }
}

namespace {

void check_engine_text(const TransformerModel& model, ServingEngine::Config config) {
  auto requests = mixed_requests(24, 40, 31);
  config.max_sequences = 16;
  config.kv_blocks = 16 * kMaxLen / 16;
  config.batching = {48, 24};
  ServingEngine engine(model, config);
  std::vector<Trace> want;
  for (int i = 0; i < int(requests.size()); ++i) {
    auto& r = requests[i];
    r.samples = 1;
    want.push_back(alone(model, kFp16, r, 0, 24));
    if (i % 4 == 0) {  // ends early on a token it will generate
      auto& text = want.back().tokens;
      r.stop_ids = {text[text.size() / 2]};
      text.resize(1 + std::find(text.begin(), text.end(), r.stop_ids[0]) - text.begin());
    }
    engine.submit(r);
  }
  std::vector<int> batches;
  const auto got = drain(engine, &batches, true);
  EXPECT_LE(*std::max_element(batches.begin(), batches.end()), 48);
  EXPECT_GT(engine.runner().num_replayed(), 0);
  int same = 0;
  for (int i = 0; i < int(requests.size()); ++i) {
    const auto &a = got.at({i, 0}).tokens, &r = want[i].tokens;
    const auto at = std::size_t(std::mismatch(a.begin(), a.end(), r.begin(), r.end()).second - r.begin());
    if (at == r.size() && a.size() == r.size()) {
      ++same;
      continue;
    }
    // Only a near-tie may split the texts, and what follows it is not comparable.
    const __half* logits = &want[i].logits[at * kVocab];
    const auto top2 = compute_top2_f16(logits, kVocab);
    EXPECT_LE(top2.margin, 2 * (2e-3f + 5e-3f * std::abs(top2.top1_logit))) << "request " << i;
    std::printf("request %d splits at token %zu, margin %.5f\n", i, at, top2.margin);
  }
  EXPECT_GE(same, 22);
}

}  // namespace

TEST(ServingEngine, GreedyTextMatchesSingleRequests) {
  const auto model = make_model({true, true, 64});
  check_engine_text(model, {});
  ServingEngine::Config padded;
  padded.graph_rows = {5, 12, 16};
  check_engine_text(model, padded);
}

// Requests that arrive while prompt chunks run would have to wait for a step queued behind them.
TEST(ServingEngine, QueuesStepsOnlyBehindDecodes) {
  const auto model = make_model({true, true, 64});
  ServingEngine::Config config;
  config.max_sequences = 2;
  config.kv_blocks = 24;
  config.batching = {24, 24};
  ServingEngine engine(model, config);
  engine.submit(make_request(random_tokens(100, 1), 10));
  for (int i = 0; i < 4; ++i) {
    EXPECT_TRUE(engine.step().empty());
    EXPECT_EQ(engine.batch_tokens(), 24);
    EXPECT_EQ(engine.runner().in_flight(), 0);
  }
  EXPECT_EQ(engine.step().size(), 1u);  // the last four prompt tokens
  EXPECT_EQ(engine.runner().num_queued(), 0);
  EXPECT_EQ(engine.step().size(), 1u);
  EXPECT_EQ(engine.runner().in_flight(), 1);
  drain(engine);
  EXPECT_EQ(engine.runner().num_queued(), 8);
}

// A failed step loses its tokens. Going on would hand those of the next step to the wrong sequences.
TEST(ServingEngine, RefusesToGoOnAfterNonFiniteLogits) {
  for (const int experts : {64, 16}) {
    Spec spec{true, false, experts};
    spec.nan_token = 77;
    const auto model = make_model(spec);
    for (const bool overlap : {false, true}) {
      ServingEngine::Config config;
      config.max_sequences = 2;
      config.kv_blocks = 24;
      config.batching = {24, 24};
      config.overlap = overlap;
      ServingEngine engine(model, config);
      engine.submit(make_request({1, 2, 3, 4}, 30));
      for (int i = 0; i < 5; ++i) EXPECT_EQ(engine.step().size(), 1u);
      engine.submit(make_request({5, 77, 6}, 30));
      const auto finish = [&] {
        while (!engine.idle()) (void)engine.step();
      };
      EXPECT_THROW(finish(), std::runtime_error);
      EXPECT_FALSE(engine.idle());
      EXPECT_THROW((void)engine.step(), std::logic_error);
      EXPECT_THROW((void)engine.step(), std::logic_error);
    }
  }
}

// The reference MoE reads its routing back in the middle of a forward. Such models run as before.
TEST(ServingEngine, ServesModelsThatCannotBeCaptured) {
  const auto model = make_model({true, false, 16});
  ServingEngine::Config config;
  config.max_sequences = 4;
  config.kv_blocks = 48;
  config.batching = {24, 24};
  std::map<Key, Trace> runs[2];
  for (const bool overlap : {false, true}) {
    config.overlap = overlap;
    ServingEngine engine(model, config);
    for (int i = 0; i < 6; ++i) engine.submit(make_request(random_tokens(9 + 5 * i, i), 8));
    runs[overlap] = drain(engine);
    EXPECT_EQ(engine.runner().num_replayed() + engine.runner().num_queued(), 0);
  }
  for (const auto& [key, trace] : runs[0]) {
    EXPECT_EQ(trace.tokens.size(), 8u);
    EXPECT_EQ(trace.tokens, runs[1].at(key).tokens);
  }
}

TEST(ServingEngine, SeededSamplesRepeatAndDifferWithinARequest) {
  const auto model = make_model({true, true, 64});
  ServingEngine::Config config;
  config.max_sequences = 8;
  config.kv_blocks = 64;
  config.batching = {32, 32};
  const SamplingParams warm{1.5f, 0, 0.95f, 77};
  const std::vector<Request> requests{make_request(random_tokens(45, 3), 20, 4),
                                      make_request(random_tokens(9, 4), 20, 2)};
  std::map<Key, Trace> runs[2];
  for (auto& run : runs) {
    ServingEngine engine(model, config);
    for (const auto& r : requests) engine.submit(r, warm);
    run = drain(engine);
    ASSERT_EQ(run.size(), 6u);
  }
  std::set<Tokens> texts;
  for (const auto& [key, trace] : runs[0]) {
    EXPECT_EQ(trace.tokens, runs[1].at(key).tokens);
    EXPECT_EQ(trace.tokens.size(), 20u);
    texts.insert(trace.tokens);
  }
  EXPECT_EQ(texts.size(), 6u);
  // The same batches with a sampler of our own per sample. Equal batches give equal logits.
  std::map<Key, Sampler> samplers;
  const auto want = serve(model, kFp16, config.batching, config.max_sequences, config.kv_blocks,
                          requests, [&](const Key& key, int, const __half* logits) {
                            SamplingParams own = warm;
                            own.seed += std::uint64_t(key.second);
                            return std::int64_t(
                                samplers.try_emplace(key, own).first->second.sample_f16(logits, kVocab)
                                    .token_id);
                          });
  for (const auto& [key, trace] : want) EXPECT_EQ(trace.tokens, runs[0].at(key).tokens);

  ServingEngine engine(model, config);
  EXPECT_THROW(engine.submit(make_request({kVocab}, 1)), std::runtime_error);
  EXPECT_THROW(engine.submit(make_request({1}, 1), {-1.0f}), std::runtime_error);
  EXPECT_TRUE(engine.idle());
  EXPECT_TRUE(engine.step().empty());
}

}  // namespace baryte::testing
