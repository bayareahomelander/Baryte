#include "runtime/kv_cache/paged_kv_cache_manager.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace baryte {
namespace {

constexpr int blocks_for(int tokens) noexcept {
  constexpr int size = PagedKVCacheManager::kBlockSize;
  return tokens / size + (tokens % size != 0);
}

}  // namespace

PagedKVCacheManager::PagedKVCacheManager(Config config) : config_(config) {
  if (config.num_blocks <= 0 || config.max_sequences <= 0 || config.max_seq_len <= 0) {
    throw std::invalid_argument("Paged KV cache capacities must be positive");
  }
  // The largest physical slot is num_blocks * kBlockSize - 1.
  if (config.num_blocks - 1 > (std::numeric_limits<std::int32_t>::max)() / kBlockSize) {
    throw std::invalid_argument("Paged KV slot exceeds int32 range");
  }
  row_stride_ = std::min(config.num_blocks, blocks_for(config.max_seq_len));
  const auto rows = static_cast<std::size_t>(config.max_sequences);
  if (rows > tables_.max_size() / row_stride_) {
    throw std::length_error("Paged KV block table size overflow");
  }
  tables_.resize(rows * row_stride_);
  lengths_.assign(rows, -1);
  refs_.resize(config.num_blocks);
  free_.resize(config.num_blocks);
  std::iota(free_.rbegin(), free_.rend(), BlockId{0});
}

int PagedKVCacheManager::ref_count(BlockId block) const {
  return refs_.at(static_cast<std::size_t>(block));
}

bool PagedKVCacheManager::active(int seq) const {
  return lengths_.at(static_cast<std::size_t>(seq)) >= 0;
}

int PagedKVCacheManager::seq_len(int seq) const {
  if (!active(seq)) {
    throw std::logic_error("Inactive paged KV sequence");
  }
  return lengths_[seq];
}

std::size_t PagedKVCacheManager::row_offset(int seq) const noexcept {
  return static_cast<std::size_t>(seq) * row_stride_;
}

std::span<const PagedKVCacheManager::BlockId> PagedKVCacheManager::block_table(int seq) const {
  const auto count = static_cast<std::size_t>(blocks_for(seq_len(seq)));
  return {tables_.data() + row_offset(seq), count};
}

std::int32_t PagedKVCacheManager::slot(int seq, std::int64_t position) const {
  const int length = seq_len(seq);
  if (position < 0 || position >= length) {
    throw std::out_of_range("Paged KV position outside resident sequence");
  }
  const int token = static_cast<int>(position);
  return tables_[row_offset(seq) + token / kBlockSize] * kBlockSize + token % kBlockSize;
}

PagedKVCacheManager::BlockId PagedKVCacheManager::acquire() noexcept {
  assert(!free_.empty());
  const BlockId block = free_.back();
  free_.pop_back();
  assert(refs_[block] == 0);
  refs_[block] = 1;
  return block;
}

void PagedKVCacheManager::release(BlockId block) noexcept {
  assert(refs_[block] > 0);
  if (--refs_[block] == 0) {
    assert(free_.size() < free_.capacity());
    free_.push_back(block);
  }
}

bool PagedKVCacheManager::allocate(int seq, std::int64_t num_tokens) {
  if (active(seq)) {
    throw std::logic_error("Paged KV sequence already allocated");
  }
  return extend(seq, 0, num_tokens).success;
}

PagedKVCacheManager::AppendResult PagedKVCacheManager::append(int seq, std::int64_t num_tokens) {
  return extend(seq, seq_len(seq), num_tokens);
}

PagedKVCacheManager::AppendResult PagedKVCacheManager::extend(int seq, int old_len,
                                                              std::int64_t num_tokens) {
  if (num_tokens < 0 || num_tokens > config_.max_seq_len - old_len) {
    throw std::out_of_range("Invalid paged KV token count");
  }
  const int new_len = old_len + static_cast<int>(num_tokens);
  const int old_blocks = blocks_for(old_len);
  const int new_blocks = blocks_for(new_len);
  const int tail = old_len % kBlockSize;
  BlockId* row = tables_.data() + row_offset(seq);
  const bool detach = num_tokens > 0 && tail != 0 && refs_[row[old_blocks - 1]] > 1;

  // Check the entire growth, including any shared tail, before the first
  // mutation. The remaining operations cannot allocate or throw.
  if (new_blocks - old_blocks + detach > num_free_blocks()) {
    return {false, std::nullopt};
  }
  AppendResult result{true, std::nullopt};
  if (detach) {
    BlockId& last = row[old_blocks - 1];
    result.copy = BlockCopy{last, acquire(), tail};
    release(last);
    last = result.copy->destination;
  }
  for (int i = old_blocks; i < new_blocks; ++i) {
    row[i] = acquire();
  }
  lengths_[seq] = new_len;
  return result;
}

void PagedKVCacheManager::fork(int parent, int child) {
  const auto source = block_table(parent);
  if (active(child)) {
    throw std::logic_error("Paged KV fork destination already allocated");
  }
  BlockId* dest = tables_.data() + row_offset(child);
  // Each row contains a given ID at most once, so refs cannot exceed max_sequences.
  for (BlockId block : source) {
    *dest++ = block;
    ++refs_[block];
  }
  lengths_[child] = lengths_[parent];
}

void PagedKVCacheManager::preempt(int seq) {
  for (BlockId block : block_table(seq)) {
    release(block);
  }
  lengths_[seq] = 0;
}

void PagedKVCacheManager::evict(int seq) {
  preempt(seq);
  lengths_[seq] = -1;
}

}  // namespace baryte
