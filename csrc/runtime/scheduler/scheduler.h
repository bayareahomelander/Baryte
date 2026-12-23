#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <vector>

#include "runtime/kv_cache/paged_kv_pool.h"

namespace baryte {

using RequestId = std::int64_t;

struct Request {
  std::vector<std::int64_t> prompt;
  int max_new_tokens = 16;
  int samples = 1;  // continuations of one prompt, which share its KV pages
  std::vector<std::int64_t> stop_ids;
};

enum class FinishReason : std::uint8_t { kNone, kStop, kLength };

/**
 * Packs active decodes and prefill chunks into one ragged batch per step, under a token budget.
 *
 * Every decoding sequence gets its token in every step. What is left of the budget goes to prompts,
 * oldest request first and at most `max_chunk` tokens each, so a long prompt is spread over many
 * steps instead of stalling the decodes for one long one.
 *
 * Requests are admitted strictly in order, once a sequence slot per sample is free and the free
 * blocks cover the whole prompt on top of what admitted prompts still need. Decodes grow without a
 * reservation. When one runs out of blocks, the newest sequence is preempted: it loses its KV and
 * later replays its prompt and generated tokens as a prompt. The oldest sequence is never preempted
 * for another, and a request that could not fit alone is refused, so every request finishes.
 *
 * A step is next(), the pool upload, the forward and finish(). next() can be called a second time
 * before finish() has brought the tokens of the first step. The rows of the second step then take
 * them from the pool's newest_tokens(). A sequence that turns out to have ended on a stop token has a
 * row too many in that step, whose token finish() drops. Lengths are known ahead, so without stop
 * tokens planning ahead changes no batch.
 *
 * The scheduler grows, forks and evicts sequences itself and must be the only user of the pool and its
 * manager. It needs neither the model nor logits. The forward of a step must be enqueued and committed
 * before the next call of either function. If a step fails in between, the scheduler cannot go on.
 */
class Scheduler {
 public:
  static constexpr int kMaxOpenSteps = 2;  // planned and not finished

  struct Config {
    int max_batched_tokens;  // decodes and chunks of one step, at least the pool's sequence slots
    int max_chunk;           // prompt tokens one sequence may take per step
  };

  struct Sample {
    RequestId request;
    int index;  // which of the request's samples
    int row;    // whose last token's logits to sample from
    int slot;   // sequence slot that continues from the token, -1 if it is the last one
  };

  // Valid until the next call. Rows that need sampling come first.
  struct Step {
    std::span<const PagedKVPool::Row> rows;
    std::span<const std::int64_t> token_ids;  // new tokens of all rows, kNewest where not yet known
    std::span<const Sample> samples;          // samples of one request share a row at first
    int sampled_rows;
  };

  struct Output {
    RequestId request;
    int index;
    std::int64_t token;
    FinishReason finish;
    int sample;  // position among the step's samples
  };

  // Every slot of `manager` must be free. `stream` is the one the forwards run on.
  Scheduler(PagedKVCacheManager& manager, PagedKVPool& pool, Config config, cudaStream_t stream);
  Scheduler(const Scheduler&) = delete;
  Scheduler& operator=(const Scheduler&) = delete;

  // Throws if the request is malformed or could never fit. IDs count up from 0.
  RequestId submit(Request request);

  // Grows the KV of the next batch. Empty if there is nothing left to do before a finish(). An empty
  // step needs no finish() of its own.
  [[nodiscard]] Step next();

  // Takes one token per entry of `samples` of the oldest open step. Returns them in the same order,
  // without those of sequences that had already ended, and marks those that end one.
  std::span<const Output> finish(std::span<const std::int64_t> tokens);

  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] bool idle() const noexcept {
    return running_.empty() && waiting_.empty() && !num_open_;
  }
  [[nodiscard]] int num_running() const noexcept { return static_cast<int>(running_.size()); }
  [[nodiscard]] int num_waiting() const noexcept { return static_cast<int>(waiting_.size()); }
  [[nodiscard]] std::int64_t num_preemptions() const noexcept { return preemptions_; }

 private:
  struct Sequence {
    RequestId request;
    int index;
    int forks;    // samples to split off after the prompt
    int limit;    // length at which it ends, prompt included
    int slot;     // -1 while waiting and after its last step
    int chunk;    // tokens in the step being planned, otherwise 0
    int unknown;  // newest tokens that open steps still have to deliver
    bool ended;
    std::vector<std::int64_t> tokens;  // prompt and generated, for replay
    std::vector<std::int64_t> stop_ids;

    [[nodiscard]] int length() const noexcept { return static_cast<int>(tokens.size()) + unknown; }
  };
  // Open steps keep the sequences they sample, which may have left the queues by the time they finish.
  using SequencePtr = std::shared_ptr<Sequence>;
  struct Fork {
    SequencePtr parent, child;
  };

  // Tokens without KV. A decoding sequence has exactly one.
  [[nodiscard]] int pending(const Sequence& s) const;
  [[nodiscard]] bool admissible(const Sequence& s) const;
  [[nodiscard]] int take_slot();
  void take_chunk(Sequence& s);
  void add_samples(const SequencePtr& s, std::vector<SequencePtr>& sampled);
  void preempt_newest();
  void release(Sequence& s);
  void settle();

  PagedKVCacheManager& manager_;
  PagedKVPool& pool_;
  Config config_;
  cudaStream_t stream_;
  RequestId next_id_{0};
  std::int64_t preemptions_{0};
  int budget_{0};

  // Both in order of arrival, and everything running arrived before everything waiting.
  std::vector<SequencePtr> running_, scratch_;
  std::deque<SequencePtr> waiting_;
  std::vector<int> free_slots_;

  std::array<std::vector<SequencePtr>, kMaxOpenSteps> open_;  // who gets the tokens of each step
  int oldest_{0};
  int num_open_{0};
  std::vector<Fork> forks_;  // of the last planned step, to be made once it is enqueued

  std::vector<PagedKVPool::Row> rows_;
  std::vector<std::int64_t> token_ids_;
  std::vector<Sample> samples_;
  std::vector<Output> outputs_;
};

}  // namespace baryte
