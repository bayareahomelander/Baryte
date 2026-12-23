#include "runtime/scheduler/serving_engine.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "core/cuda_check.h"

namespace baryte {
namespace {

PagedKVCacheManager::Config cache_config(const ModelConfig& model,
                                         const ServingEngine::Config& config) {
  const int limit = static_cast<int>(model.max_position_embeddings);
  const int length = config.max_seq_len ? config.max_seq_len : limit;
  BARYTE_CHECK(length > 0 && length <= limit, "Engine sequences exceed the model's positions");
  return {config.kv_blocks, config.max_sequences, length};
}

Top2Diagnostics diagnostics(const kernels::SelectedToken& t) {
  // A second logit of -Inf, or none at all, leaves an infinite margin.
  return {t.top_ids[0], t.top_logits[0], t.top_ids[1], t.top_logits[1],
          t.top_logits[0] - t.top_logits[1]};
}

}  // namespace

ServingEngine::ServingEngine(const TransformerModel& model, const Config& config)
    : model_(model),
      manager_(cache_config(model.config(), config)),
      pool_(manager_, model.num_layers(), static_cast<int>(model.config().num_key_value_heads),
            config.batching.max_batched_tokens,
            {config.kv, config.kv_window, config.batching.max_chunk}),
      scheduler_(manager_, pool_, config.batching, stream_.get()),
      runner_(model, pool_, stream_.get(),
              {config.graph_rows.value_or(StepRunner::default_graph_rows(config.max_sequences))}),
      // A forward that reads MoE routing back waits for the step before it anyway.
      overlap_(config.overlap && model.uses_fused_moe()) {
  const auto rows = static_cast<std::size_t>(config.max_sequences);
  rules_.reserve(rows);
  tokens_.reserve(rows);
  outputs_.reserve(rows);
}

RequestId ServingEngine::submit(Request request, SamplingParams sampling) {
  for (const std::int64_t id : request.prompt) {
    BARYTE_CHECK(id >= 0 && id < static_cast<std::int64_t>(model_.config().vocab_size),
                 "Prompt token " + std::to_string(id) + " is outside the vocabulary");
  }
  validate_sampling_params(sampling);
  const int count = request.samples;
  const RequestId id = scheduler_.submit(std::move(request));
  Samplers& samplers = samplers_[id];
  samplers.live = count;
  for (int k = 0; k < count; ++k, ++sampling.seed) samplers.each.emplace_back(sampling);
  return id;
}

void ServingEngine::launch() {
  const Scheduler::Step step = scheduler_.next();
  if (step.rows.empty()) return;
  rules_.clear();
  for (const Scheduler::Sample& s : step.samples) {
    Sampler& sampler = samplers_.at(s.request).each[static_cast<std::size_t>(s.index)];
    const SamplingParams& p = sampler.params();
    rules_.push_back({s.row, s.slot, p.temperature, p.top_k, p.top_p, sampler.draw()});
  }
  runner_.enqueue(step.rows, step.token_ids, rules_);
  decoding_ = step.token_ids.size() == step.rows.size();
}

std::span<const ServingEngine::Output> ServingEngine::step() {
  // The tokens of a failed step are lost, and those of the next one would be taken for them.
  if (std::exchange(failed_, true)) throw std::logic_error("An earlier serving step has failed");
  advance();
  failed_ = false;
  return outputs_;
}

void ServingEngine::advance() {
  outputs_.clear();
  if (!runner_.in_flight()) launch();
  // Prompt chunks can run for hundreds of milliseconds. A step queued behind them would shut out the
  // requests that arrive meanwhile, and planning it afterwards takes a small fraction of that time.
  if (overlap_ && runner_.in_flight() == 1 && decoding_) launch();
  if (!runner_.in_flight()) return;

  const StepRunner::Result result = runner_.wait();
  batch_rows_ = result.rows;
  batch_tokens_ = result.new_tokens;
  tokens_.clear();
  for (const kernels::SelectedToken& t : result.selected) {
    if (t.token < 0) throw std::runtime_error("Logits hold a NaN, a +Inf or nothing finite");
    tokens_.push_back(t.token);
  }
  for (const Scheduler::Output& out : scheduler_.finish(tokens_)) {
    outputs_.push_back({out, diagnostics(result.selected[static_cast<std::size_t>(out.sample)])});
    if (out.finish == FinishReason::kNone) continue;
    const auto it = samplers_.find(out.request);
    if (--it->second.live == 0) samplers_.erase(it);
  }
}

}  // namespace baryte
