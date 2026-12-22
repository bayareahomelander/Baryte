#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <utility>

namespace baryte {
namespace {

constexpr int kBlock = PagedKVCacheManager::kBlockSize;

constexpr int blocks_for(int tokens) { return tokens / kBlock + (tokens % kBlock != 0); }

}  // namespace

Scheduler::Scheduler(PagedKVCacheManager& manager, PagedKVPool& pool, Config config,
                     cudaStream_t stream)
    : manager_(manager), pool_(pool), config_(config), stream_(stream) {
  const int slots = manager.config().max_sequences;
  if (pool.max_rows() != slots)
    throw std::invalid_argument("Scheduler pool and manager do not match");
  // With a token for every slot, no decode ever waits and a prompt always has budget left.
  if (config.max_batched_tokens < slots || config.max_batched_tokens > pool.max_tokens())
    throw std::invalid_argument(
        "Scheduler token budget must cover every sequence slot and fit the pool");
  if (config.max_chunk < 1 || (pool.ring_bytes() && config.max_chunk > pool.format().max_chunk))
    throw std::invalid_argument("Scheduler chunk must be positive and fit the pool's recent rings");
  for (int slot = slots; slot-- > 0;) {
    if (manager.active(slot)) throw std::invalid_argument("Scheduler needs unused sequence slots");
    free_slots_.push_back(slot);
  }
  running_.reserve(slots);
  scratch_.reserve(slots);
  rows_.reserve(slots);
  samples_.reserve(slots);
  outputs_.reserve(slots);
  token_ids_.reserve(config.max_batched_tokens);
}

RequestId Scheduler::submit(Request request) {
  const auto& cfg = manager_.config();
  if (request.prompt.empty() || request.max_new_tokens < 1 || request.samples < 1)
    throw std::invalid_argument("A request needs a prompt, a new token and a sample");
  if (request.samples > cfg.max_sequences)
    throw std::invalid_argument("Request has more samples than there are sequence slots");
  // The last token is returned without entering the cache.
  const auto cached = static_cast<std::int64_t>(request.prompt.size()) + request.max_new_tokens - 1;
  if (cached > cfg.max_seq_len || blocks_for(static_cast<int>(cached)) > cfg.num_blocks)
    throw std::invalid_argument("Request does not fit the KV cache even on its own");
  Sequence s{next_id_, 0, request.samples - 1, static_cast<int>(cached) + 1, -1, 0,
             std::move(request.prompt), std::move(request.stop_ids)};
  s.tokens.reserve(static_cast<std::size_t>(s.limit));
  waiting_.push_back(std::move(s));
  return next_id_++;
}

int Scheduler::pending(const Sequence& s) const {
  return static_cast<int>(s.tokens.size()) - manager_.seq_len(s.slot);
}

bool Scheduler::admissible(const Sequence& s) const {
  int slots = static_cast<int>(free_slots_.size()) - 1 - s.forks;
  // Beyond the prompt and its first decode, leave every running sequence a block to grow into.
  int blocks = manager_.num_free_blocks() - num_running() -
               blocks_for(std::min(static_cast<int>(s.tokens.size()) + 1, s.limit - 1));
  for (const Sequence& r : running_) {
    slots -= r.forks;
    blocks -= blocks_for(static_cast<int>(r.tokens.size())) -
              static_cast<int>(manager_.block_table(r.slot).size());
  }
  return slots >= 0 && blocks >= 0;
}

void Scheduler::take_chunk(Sequence& s) {
  // Prompts only use free blocks. Their last page is their own, forks happen after them.
  const int tail = manager_.seq_len(s.slot) % kBlock;
  const auto room = std::int64_t{kBlock} * manager_.num_free_blocks() + (tail ? kBlock - tail : 0);
  const int n = static_cast<int>(
      std::min<std::int64_t>({pending(s), config_.max_chunk, budget_, room}));
  if (n <= 0) return;
  if (!pool_.append(s.slot, n, stream_)) throw std::logic_error("Scheduler miscounted KV blocks");
  s.chunk = n;
  budget_ -= n;
}

void Scheduler::release(Sequence& s) {
  manager_.evict(s.slot);
  free_slots_.push_back(s.slot);
  s.slot = -1;
}

void Scheduler::preempt_newest() {
  release(running_.back());
  waiting_.push_front(std::move(running_.back()));
  running_.pop_back();
  ++preemptions_;
}

Scheduler::Step Scheduler::next() {
  if (open_) throw std::logic_error("The last scheduler step was not finished");
  rows_.clear();
  token_ids_.clear();
  samples_.clear();
  if (idle()) return {};
  budget_ = config_.max_batched_tokens;
  for (Sequence& s : running_) s.chunk = 0;

  // Decodes, oldest first. A victim is never in the batch yet, because it is at least as new as the
  // sequence that needs its blocks.
  for (std::size_t i = 0; i < running_.size(); ++i) {
    if (pending(running_[i]) != 1) continue;
    while (i < running_.size() && !pool_.append(running_[i].slot, 1, stream_)) preempt_newest();
    if (i == running_.size()) break;
    running_[i].chunk = 1;
    --budget_;
  }
  for (Sequence& s : running_) {
    if (!s.chunk) take_chunk(s);
  }
  while (budget_ > 0 && !waiting_.empty() && admissible(waiting_.front())) {
    running_.push_back(std::move(waiting_.front()));
    waiting_.pop_front();
    Sequence& s = running_.back();
    s.slot = free_slots_.back();
    free_slots_.pop_back();
    if (!manager_.allocate(s.slot)) throw std::logic_error("Scheduler slot allocation failed");
    take_chunk(s);
  }

  int sampled_rows = 0;
  for (const bool partial : {false, true}) {
    for (const Sequence& s : running_) {
      if (!s.chunk || (pending(s) > 0) != partial) continue;
      if (!partial) {
        for (int k = 0; k <= s.forks; ++k)
          samples_.push_back({s.request, s.index + k, static_cast<int>(rows_.size())});
        ++sampled_rows;
      }
      rows_.push_back({s.slot, s.chunk});
      const auto end = s.tokens.begin() + manager_.seq_len(s.slot);
      token_ids_.insert(token_ids_.end(), end - s.chunk, end);
    }
  }
  // Admitted prompts fit together, so once the decodes are gone one of them can always move.
  if (rows_.empty()) throw std::logic_error("Scheduler is stuck");
  open_ = true;
  return {rows_, token_ids_, samples_, sampled_rows};
}

FinishReason Scheduler::push(Sequence& s, std::int64_t token) {
  s.tokens.push_back(token);
  const bool stop = std::find(s.stop_ids.begin(), s.stop_ids.end(), token) != s.stop_ids.end();
  const auto reason = stop ? FinishReason::kStop
                      : static_cast<int>(s.tokens.size()) == s.limit ? FinishReason::kLength
                                                                     : FinishReason::kNone;
  outputs_.push_back({s.request, s.index, token, reason});
  return reason;
}

std::span<const Scheduler::Output> Scheduler::finish(std::span<const std::int64_t> tokens) {
  if (!open_) throw std::logic_error("There is no scheduler step to finish");
  if (tokens.size() != samples_.size())
    throw std::invalid_argument("Scheduler needs one token per sample");
  outputs_.clear();
  scratch_.clear();
  auto token = tokens.begin();
  for (Sequence& s : running_) {
    if (!s.chunk || pending(s) > 0) {
      scratch_.push_back(std::move(s));
      continue;
    }
    // Split off the other samples while the parent still ends at the prompt.
    const int forks = std::exchange(s.forks, 0);
    std::vector<Sequence> children(static_cast<std::size_t>(forks), s);
    const bool ended = push(s, *token++) != FinishReason::kNone;
    const int parent = s.slot;
    if (!ended) scratch_.push_back(std::move(s));
    for (int k = 1; Sequence& child : children) {
      child.index += k++;
      child.tokens.reserve(static_cast<std::size_t>(child.limit));
      if (push(child, *token++) != FinishReason::kNone) continue;
      child.slot = free_slots_.back();
      free_slots_.pop_back();
      pool_.fork(parent, child.slot, stream_);
      scratch_.push_back(std::move(child));
    }
    if (ended) release(s);
  }
  running_.swap(scratch_);
  open_ = false;
  return outputs_;
}

}  // namespace baryte
