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
  for (auto& sampled : open_) sampled.reserve(slots);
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
  auto s = std::make_shared<Sequence>(
      Sequence{next_id_, 0, request.samples - 1, static_cast<int>(cached) + 1, -1, 0, 0, false,
               std::move(request.prompt), std::move(request.stop_ids)});
  s->tokens.reserve(static_cast<std::size_t>(s->limit));
  waiting_.push_back(std::move(s));
  return next_id_++;
}

int Scheduler::pending(const Sequence& s) const { return s.length() - manager_.seq_len(s.slot); }

bool Scheduler::admissible(const Sequence& s) const {
  int slots = static_cast<int>(free_slots_.size()) - 1 - s.forks;
  // Beyond the prompt and its first decode, leave every running sequence a block to grow into.
  int blocks = manager_.num_free_blocks() - num_running() -
               blocks_for(std::min(s.length() + 1, s.limit - 1));
  for (const SequencePtr& r : running_) {
    slots -= r->forks;
    blocks -=
        blocks_for(r->length()) - static_cast<int>(manager_.block_table(r->slot).size());
  }
  return slots >= 0 && blocks >= 0;
}

int Scheduler::take_slot() {
  const int slot = free_slots_.back();
  free_slots_.pop_back();
  return slot;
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

// The next row gives the sequence its next token, and samples that share the prompt their first one.
void Scheduler::add_samples(const SequencePtr& s, std::vector<SequencePtr>& sampled) {
  const bool last = s->length() + 1 == s->limit;
  const int row = static_cast<int>(rows_.size()), forks = std::exchange(s->forks, 0);
  for (int k = 0; k <= forks; ++k) {
    SequencePtr who = s;
    if (k) {
      who = std::make_shared<Sequence>(*s);
      who->tokens.reserve(static_cast<std::size_t>(s->limit));
      who->index += k;
      who->unknown = 0;
      who->slot = last ? -1 : take_slot();
      if (!last) forks_.push_back({s, who});
    }
    ++who->unknown;
    samples_.push_back({who->request, who->index, row, last ? -1 : who->slot});
    sampled.push_back(std::move(who));
  }
}

void Scheduler::release(Sequence& s) {
  manager_.evict(s.slot);
  free_slots_.push_back(s.slot);
  s.slot = -1;
}

void Scheduler::preempt_newest() {
  release(*running_.back());
  waiting_.push_front(std::move(running_.back()));
  running_.pop_back();
  ++preemptions_;
}

// The last planned step is on the stream by now, and whatever follows runs after it. So its K/V can be
// shared with other samples, and the slots of sequences it completes are free.
void Scheduler::settle() {
  // Throws if that step was not committed, before anything here has changed.
  for (const Fork& f : forks_) pool_.fork(f.parent->slot, f.child->slot, stream_);
  scratch_.clear();
  auto fork = forks_.begin();
  for (const SequencePtr& s : running_) {
    if (s->length() == s->limit) {
      release(*s);
      continue;
    }
    scratch_.push_back(s);
    for (; fork != forks_.end() && fork->parent == s; ++fork) scratch_.push_back(fork->child);
  }
  running_.swap(scratch_);
  forks_.clear();
}

Scheduler::Step Scheduler::next() {
  if (num_open_ == kMaxOpenSteps)
    throw std::logic_error("Too many scheduler steps are waiting for their tokens");
  settle();
  rows_.clear();
  token_ids_.clear();
  samples_.clear();
  budget_ = config_.max_batched_tokens;

  // Decodes, oldest first. A victim is never in the batch yet, because it is at least as new as the
  // sequence that needs its blocks.
  for (std::size_t i = 0; i < running_.size(); ++i) {
    if (pending(*running_[i]) != 1) continue;
    while (i < running_.size() && !pool_.append(running_[i]->slot, 1, stream_)) preempt_newest();
    if (i == running_.size()) break;
    running_[i]->chunk = 1;
    --budget_;
  }
  for (const SequencePtr& s : running_) {
    if (!s->chunk) take_chunk(*s);
  }
  // A sequence that was preempted with a token still on its way can only be replayed once it is here.
  while (budget_ > 0 && !waiting_.empty() && !waiting_.front()->unknown &&
         admissible(*waiting_.front())) {
    running_.push_back(std::move(waiting_.front()));
    waiting_.pop_front();
    Sequence& s = *running_.back();
    s.slot = take_slot();
    if (!manager_.allocate(s.slot)) throw std::logic_error("Scheduler slot allocation failed");
    take_chunk(s);
  }

  auto& sampled = open_[static_cast<std::size_t>((oldest_ + num_open_) % kMaxOpenSteps)];
  int sampled_rows = 0;
  for (const bool partial : {false, true}) {
    for (const SequencePtr& s : running_) {
      if (!s->chunk || (pending(*s) > 0) != partial) continue;
      const int chunk = std::exchange(s->chunk, 0);
      const int end = manager_.seq_len(s->slot), known = static_cast<int>(s->tokens.size());
      for (int at = end - chunk; at < end; ++at)
        token_ids_.push_back(at < known ? s->tokens[static_cast<std::size_t>(at)]
                                        : PagedKVPool::kNewest);
      if (!partial) {
        add_samples(s, sampled);
        ++sampled_rows;
      }
      rows_.push_back({s->slot, chunk});
    }
  }
  if (rows_.empty()) {
    // Admitted prompts fit together, so once the decodes are gone one of them can always move.
    if (!idle() && !num_open_) throw std::logic_error("Scheduler is stuck");
    return {};
  }
  ++num_open_;
  return {rows_, token_ids_, samples_, sampled_rows};
}

std::span<const Scheduler::Output> Scheduler::finish(std::span<const std::int64_t> tokens) {
  if (!num_open_) throw std::logic_error("There is no scheduler step to finish");
  auto& sampled = open_[static_cast<std::size_t>(oldest_)];
  if (tokens.size() != sampled.size())
    throw std::invalid_argument("Scheduler needs one token per sample");
  settle();
  outputs_.clear();
  bool any_ended = false;
  for (std::size_t i = 0; i < sampled.size(); ++i) {
    Sequence& s = *sampled[i];
    --s.unknown;
    if (s.ended) continue;
    s.tokens.push_back(tokens[i]);
    const bool stop = std::find(s.stop_ids.begin(), s.stop_ids.end(), tokens[i]) != s.stop_ids.end();
    const auto reason = stop ? FinishReason::kStop
                        : static_cast<int>(s.tokens.size()) == s.limit ? FinishReason::kLength
                                                                       : FinishReason::kNone;
    outputs_.push_back({s.request, s.index, tokens[i], reason, static_cast<int>(i)});
    if (reason == FinishReason::kNone) continue;
    s.ended = any_ended = true;
    if (s.slot >= 0) release(s);
  }
  if (any_ended) {
    const auto ended = [](const SequencePtr& s) { return s->ended; };
    std::erase_if(running_, ended);
    std::erase_if(waiting_, ended);  // preempted while its last token was on the way
  }
  sampled.clear();
  oldest_ = (oldest_ + 1) % kMaxOpenSteps;
  --num_open_;
  return outputs_;
}

}  // namespace baryte
