#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "core/cuda_stream.h"
#include "kernels/sampling/select_token.h"
#include "runtime/kv_cache/paged_kv_pool.h"
#include "runtime/model/sampler.h"
#include "runtime/model/step_runner.h"
#include "runtime/model/transformer_model.h"
#include "runtime/scheduler/scheduler.h"

namespace baryte {

/**
 * Continuous batching over one model: a paged KV pool, a `Scheduler` and a `StepRunner`.
 *
 * Tokens are selected on the device and decode steps replay CUDA graphs. While one runs, the next step
 * is already queued behind it, so the device never waits for the host between decode steps. The price
 * is that a sequence that ends on a stop token takes a row in one more step. Models whose MoE layers
 * read their routing back cannot do either and run one step at a time.
 *
 * If a step throws, the engine cannot continue, and every later one throws as well.
 */
class ServingEngine {
 public:
  struct Config {
    int max_sequences = 16;
    int max_seq_len = 0;  // 0: the model's limit
    int kv_blocks = 0;    // pages of 16 tokens shared by all sequences
    KVDType kv = KVDType::FP16;
    int kv_window = 0;  // newest tokens a quantized format also keeps in FP16
    // Smaller values shorten the longest token gap, larger ones finish prompts faster. The gap between
    // them leaves short prompts a share of the step while a long one is running.
    Scheduler::Config batching{1024, 512};
    bool overlap = true;  // false waits for the tokens of every step before it plans the next
    // Row counts with a decode graph. Defaults to StepRunner::default_graph_rows(), empty means none.
    // Each takes about 2 MiB of device memory on OLMoE-1B-7B and 6 MiB on Qwen3-30B-A3B.
    std::optional<std::vector<int>> graph_rows;
  };

  struct Output : Scheduler::Output {
    Top2Diagnostics top2;
  };

  // The model must outlive the engine.
  ServingEngine(const TransformerModel& model, const Config& config);

  // Sample k of a request draws with seed `sampling.seed + k`.
  RequestId submit(Request request, SamplingParams sampling = {});

  // Waits for one step and returns its tokens, one for every sequence it completed the known tokens
  // of. Valid until the next call.
  std::span<const Output> step();

  [[nodiscard]] bool idle() const noexcept { return scheduler_.idle(); }
  [[nodiscard]] const Scheduler& scheduler() const noexcept { return scheduler_; }
  [[nodiscard]] const PagedKVPool& pool() const noexcept { return pool_; }
  [[nodiscard]] const StepRunner& runner() const noexcept { return runner_; }
  [[nodiscard]] std::size_t workspace_bytes() const noexcept { return runner_.workspace_bytes(); }
  // Shape of the batch whose tokens step() returned last.
  [[nodiscard]] int batch_rows() const noexcept { return batch_rows_; }
  [[nodiscard]] int batch_tokens() const noexcept { return batch_tokens_; }

 private:
  void launch();
  void advance();

  const TransformerModel& model_;
  CudaStream stream_;
  PagedKVCacheManager manager_;
  PagedKVPool pool_;
  Scheduler scheduler_;
  StepRunner runner_;
  bool overlap_;
  bool decoding_{false};  // the last step launched has no prompt chunks
  bool failed_{false};
  int batch_rows_{0};
  int batch_tokens_{0};

  struct Samplers {
    int live = 0;
    std::vector<Sampler> each;
  };
  std::unordered_map<RequestId, Samplers> samplers_;
  std::vector<kernels::TokenRule> rules_;
  std::vector<std::int64_t> tokens_;
  std::vector<Output> outputs_;
};

}  // namespace baryte
