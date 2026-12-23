#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/cuda_graph.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/sampling/select_token.h"
#include "runtime/kv_cache/paged_kv_pool.h"
#include "runtime/model/transformer_model.h"

namespace baryte {

/**
 * Runs the batches of a paged KV pool and selects their next tokens on the device, so that a batch can
 * be enqueued before the host has seen the tokens of the one before it.
 *
 * A batch in which every row adds one token replays a CUDA graph, captured at construction for each of
 * a few row counts. Filler rows bring it up to the next of these. Other batches are launched kernel by
 * kernel. A model whose MoE layers read their routing back cannot be captured and has no graphs.
 *
 * Everything runs on one stream in order. KV blocks are reused as soon as the last step that needs them
 * is enqueued, so nothing may overtake it. The host fills pinned buffers for one batch while the device
 * works on another, and the selection kernel writes its results straight to host memory.
 */
class StepRunner {
 public:
  static constexpr int kMaxInFlight = 2;

  struct Options {
    std::vector<int> graph_rows;  // ascending row counts, none for no graphs
    bool replay = true;           // false launches padded batches kernel by kernel, to check the graphs
  };

  struct Result {
    std::span<const kernels::SelectedToken> selected;  // in the order of the rules
    int rows, new_tokens;                              // of the batch, without fillers
  };

  // The pool must outlive the runner and serve nobody else on another stream.
  StepRunner(const TransformerModel& model, PagedKVPool& pool, cudaStream_t stream, Options options);
  StepRunner(const StepRunner&) = delete;
  StepRunner& operator=(const StepRunner&) = delete;
  ~StepRunner();

  // Every count up to 32 and sixteen per doubling from there, ending with `max_rows`. A filler costs
  // about as much time as a live row, and this way there is less than one per sixteen of them.
  [[nodiscard]] static std::vector<int> default_graph_rows(int max_rows);

  // Uploads a batch the pool has grown for and enqueues its forward and one selection per rule. Rules
  // name rows of the batch, and their `slot` is the sequence slot that continues from the token.
  void enqueue(std::span<const PagedKVPool::Row> rows, std::span<const std::int64_t> token_ids,
               std::span<const kernels::TokenRule> rules);
  // Waits for the oldest batch in flight. The result is valid until the next enqueue().
  Result wait();

  [[nodiscard]] int in_flight() const noexcept { return in_flight_; }
  // Batches so far that came from a graph, and that were enqueued behind another one.
  [[nodiscard]] std::int64_t num_replayed() const noexcept { return replayed_; }
  [[nodiscard]] std::int64_t num_queued() const noexcept { return queued_; }
  // Of the last batch enqueued, one row of logits per batch row.
  [[nodiscard]] const __half* logits() const noexcept {
    return workspace_.logits_buf.data_as<__half>();
  }
  [[nodiscard]] std::size_t workspace_bytes() const noexcept { return workspace_.workspace_bytes(); }

 private:
  struct Graph {
    int rows;
    CudaGraph graph;
  };
  struct InFlight {
    PinnedBuffer rules, selected;
    CudaEvent done{cudaEventBlockingSync | cudaEventDisableTiming};
    std::size_t count = 0;
    int rows = 0, new_tokens = 0;
  };

  void forward();

  const TransformerModel& model_;
  PagedKVPool& pool_;
  cudaStream_t stream_;
  bool replay_;
  kernels::CublasHandle cublas_;
  TransformerModelWorkspace workspace_;
  std::vector<Graph> graphs_;
  std::array<InFlight, kMaxInFlight> steps_;
  int oldest_{0};
  int in_flight_{0};
  std::int64_t replayed_{0};
  std::int64_t queued_{0};
};

}  // namespace baryte
