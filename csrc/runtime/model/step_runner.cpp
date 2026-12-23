#include "runtime/model/step_runner.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "core/cuda_check.h"

namespace baryte {

StepRunner::StepRunner(const TransformerModel& model, PagedKVPool& pool, cudaStream_t stream,
                       Options options)
    : model_(model), pool_(pool), stream_(stream), replay_(options.replay) {
  model.reserve_paged(pool, workspace_);
  const auto rows = static_cast<std::size_t>(pool.max_rows());
  for (InFlight& step : steps_) {
    step.rules.allocate(rows * sizeof(kernels::TokenRule));
    step.selected.allocate(rows * sizeof(kernels::SelectedToken));
  }
  if (!model.uses_fused_moe()) return;
  int last = 0;
  for (const int n : options.graph_rows) {
    if (n <= last || n > pool.max_rows() || n > pool.max_tokens())
      throw std::invalid_argument("Graph row counts must ascend and fit the pool");
    last = n;
    CudaGraph graph;
    if (replay_) {
      // The launches depend on nothing but the row count, so fillers will do.
      pool_.wait_upload();
      if (!pool_.try_upload({}, stream_, {}, n)) throw std::logic_error("Upload is still in flight");
      graph = CudaGraph(stream_, [this] { forward(); });
    }
    graphs_.push_back({n, std::move(graph)});
  }
}

StepRunner::~StepRunner() {
  // The device may still be using the buffers of a step nobody waited for.
  (void)cudaStreamSynchronize(stream_);
}

std::vector<int> StepRunner::default_graph_rows(int max_rows) {
  std::vector<int> out;
  for (int rows = 1, step = 1; rows < max_rows; rows += step) {
    out.push_back(rows);
    if (rows >= 32 * step) step *= 2;
  }
  out.push_back(max_rows);
  return out;
}

void StepRunner::forward() {
  auto context = AttentionContext::from_paged_kv(pool_, model_.rope_cache().view());
  (void)model_.forward_logits(ForwardBatch::from_paged(pool_), context, cublas_.get(), workspace_,
                              /*last_token_only=*/true, /*logits_out=*/nullptr, stream_);
}

void StepRunner::enqueue(std::span<const PagedKVPool::Row> rows,
                         std::span<const std::int64_t> token_ids,
                         std::span<const kernels::TokenRule> rules) {
  if (in_flight_ == kMaxInFlight) throw std::logic_error("Too many steps in flight");
  const int live = static_cast<int>(rows.size()), slots = pool_.max_rows();
  if (rules.size() > static_cast<std::size_t>(slots) ||
      std::any_of(rules.begin(), rules.end(), [&](const kernels::TokenRule& r) {
        return r.row < 0 || r.row >= live || r.slot < -1 || r.slot >= slots;
      }))
    throw std::invalid_argument("Token rules must name rows of the batch and sequence slots");
  if (live && token_ids.empty()) throw std::invalid_argument("A step needs token IDs");
  const bool decode = std::all_of(rows.begin(), rows.end(), [](auto r) { return r.new_tokens == 1; });
  auto graph = graphs_.end();
  if (decode)
    graph = std::find_if(graphs_.begin(), graphs_.end(), [&](const Graph& g) { return g.rows >= live; });
  const bool captured = graph != graphs_.end();
  pool_.wait_upload();
  if (!pool_.try_upload(rows, stream_, token_ids, captured ? graph->rows : 0))
    throw std::logic_error("Upload is still in flight");
  if (captured && replay_) {
    graph->graph.launch(stream_);
    pool_.commit();
    ++replayed_;
  } else {
    forward();
  }

  InFlight& step = steps_[static_cast<std::size_t>((oldest_ + in_flight_) % kMaxInFlight)];
  std::copy(rules.begin(), rules.end(), step.rules.data_as<kernels::TokenRule>());
  step.count = rules.size();
  step.rows = live;
  step.new_tokens = decode ? live : pool_.tokens();
  kernels::launch_select_tokens_f16(logits(), static_cast<int>(model_.config().vocab_size),
                                    step.rules.data_as<kernels::TokenRule>(),
                                    static_cast<int>(rules.size()), pool_.newest_tokens(),
                                    step.selected.data_as<kernels::SelectedToken>(), stream_);
  step.done.record(stream_);
  queued_ += in_flight_ > 0;
  ++in_flight_;
}

StepRunner::Result StepRunner::wait() {
  if (!in_flight_) throw std::logic_error("No step is in flight");
  const InFlight& step = steps_[static_cast<std::size_t>(oldest_)];
  step.done.synchronize();
  oldest_ = (oldest_ + 1) % kMaxInFlight;
  --in_flight_;
  return {{step.selected.data_as<kernels::SelectedToken>(), step.count}, step.rows, step.new_tokens};
}

}  // namespace baryte
