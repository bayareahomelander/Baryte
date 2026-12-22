#pragma once

#include <cuda_fp16.h>

#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/linear/cublas_gemm.h"
#include "runtime/kv_cache/paged_kv_pool.h"
#include "runtime/model/sampler.h"
#include "runtime/model/transformer_model.h"
#include "runtime/scheduler/scheduler.h"

namespace baryte {

/**
 * Continuous batching over one model: a paged KV pool, a `Scheduler` and a host sampler per sequence.
 *
 * Each step() runs one ragged batch. Steps that sample wait for their logits. Steps that only advance
 * prompts return as soon as they are enqueued. If a step throws, the engine cannot continue.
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
  };

  struct Output : Scheduler::Output {
    Top2Diagnostics top2;
  };

  // The model must outlive the engine.
  ServingEngine(const TransformerModel& model, const Config& config);

  // Sample k of a request draws with seed `sampling.seed + k`.
  RequestId submit(Request request, SamplingParams sampling = {});

  // One token for every sequence whose known tokens are all cached. Valid until the next call.
  std::span<const Output> step();

  [[nodiscard]] bool idle() const noexcept { return scheduler_.idle(); }
  [[nodiscard]] const Scheduler& scheduler() const noexcept { return scheduler_; }
  [[nodiscard]] const PagedKVPool& pool() const noexcept { return pool_; }
  [[nodiscard]] std::size_t workspace_bytes() const noexcept { return workspace_.workspace_bytes(); }
  // Shape of the last batch.
  [[nodiscard]] int batch_rows() const noexcept { return pool_.rows(); }
  [[nodiscard]] int batch_tokens() const noexcept { return pool_.tokens(); }

 private:
  const TransformerModel& model_;
  CudaStream stream_;
  kernels::CublasHandle cublas_;
  PagedKVCacheManager manager_;
  PagedKVPool pool_;
  Scheduler scheduler_;
  TransformerModelWorkspace workspace_;
  PinnedBuffer logits_;  // [max_sequences, vocab_size] FP16

  struct Samplers {
    int live = 0;
    std::vector<Sampler> each;
  };
  std::unordered_map<RequestId, Samplers> samplers_;
  std::vector<std::int64_t> tokens_;
  std::vector<Top2Diagnostics> top2_;
  std::vector<Output> outputs_;
};

}  // namespace baryte
