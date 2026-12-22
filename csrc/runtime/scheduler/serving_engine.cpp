#include "runtime/scheduler/serving_engine.h"

#include <algorithm>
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

}  // namespace

ServingEngine::ServingEngine(const TransformerModel& model, const Config& config)
    : model_(model),
      manager_(cache_config(model.config(), config)),
      pool_(manager_, model.num_layers(), static_cast<int>(model.config().num_key_value_heads),
            config.batching.max_batched_tokens,
            {config.kv, config.kv_window, config.batching.max_chunk}),
      scheduler_(manager_, pool_, config.batching, stream_.get()) {
  model.reserve_paged(pool_, workspace_);
  const auto rows = static_cast<std::size_t>(config.max_sequences);
  logits_.allocate(rows * static_cast<std::size_t>(model.config().vocab_size) * sizeof(__half));
  tokens_.reserve(rows);
  top2_.reserve(rows);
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

std::span<const ServingEngine::Output> ServingEngine::step() {
  outputs_.clear();
  const Scheduler::Step step = scheduler_.next();
  if (step.rows.empty()) return outputs_;

  pool_.wait_upload();
  if (!pool_.try_upload(step.rows, stream_.get(), step.token_ids))
    throw std::logic_error("Paged KV upload is still in flight");
  auto context = AttentionContext::from_paged_kv(pool_, model_.rope_cache().view());
  const __half* logits = model_.forward_logits(ForwardBatch::from_paged(pool_), context,
                                               cublas_.get(), workspace_, /*last_token_only=*/true,
                                               /*logits_out=*/nullptr, stream_.get());

  tokens_.clear();
  top2_.clear();
  if (step.sampled_rows) {
    const auto vocab = static_cast<std::size_t>(model_.config().vocab_size);
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(logits_.data(), logits,
                                      step.sampled_rows * vocab * sizeof(__half),
                                      cudaMemcpyDeviceToHost, stream_.get()));
    stream_.synchronize();
    for (const Scheduler::Sample& s : step.samples) {
      const SampleResult result = samplers_.at(s.request).each[static_cast<std::size_t>(s.index)]
                                      .sample_f16(logits_.data_as<__half>() + s.row * vocab,
                                                  static_cast<int>(vocab));
      tokens_.push_back(result.token_id);
      top2_.push_back(result.top2);
    }
  }
  for (std::size_t i = 0; const Scheduler::Output& out : scheduler_.finish(tokens_)) {
    outputs_.push_back({out, top2_[i++]});
    if (out.finish == FinishReason::kNone) continue;
    const auto it = samplers_.find(out.request);
    if (--it->second.live == 0) samplers_.erase(it);
  }
  return outputs_;
}

}  // namespace baryte
