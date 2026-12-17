#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "runtime/kv_cache/paged_kv_cache_manager.h"

namespace {

using Cache = baryte::PagedKVCacheManager;
using Id = Cache::BlockId;
constexpr int kSize = Cache::kBlockSize;
static_assert(kSize == 16);

std::vector<Id> snapshot(std::span<const Id> ids) {
  return {ids.begin(), ids.end()};
}

void expect_drained(const Cache& cache) {
  const int capacity = cache.config().num_blocks;
  ASSERT_EQ(cache.num_free_blocks(), capacity);
  auto free = snapshot(cache.free_blocks());
  std::sort(free.begin(), free.end());
  for (int block = 0; block < capacity; ++block) {
    ASSERT_EQ(free[block], block);
    ASSERT_EQ(cache.ref_count(block), 0);
  }
  for (int seq = 0; seq < cache.config().max_sequences; ++seq) {
    ASSERT_FALSE(cache.active(seq));
  }
}

TEST(PagedKVCache, RejectsInvalidCapacitiesAndOversizedSlots) {
  EXPECT_THROW(Cache({0, 1, 1}), std::invalid_argument);
  EXPECT_THROW(Cache({1, -1, 1}), std::invalid_argument);
  EXPECT_THROW(Cache({1, 1, 0}), std::invalid_argument);
  constexpr int max_slot = (std::numeric_limits<std::int32_t>::max)();
  EXPECT_THROW(Cache({max_slot / kSize + 2, 1, 1}), std::invalid_argument);

  Cache cache({1, 1, max_slot});
  EXPECT_FALSE(cache.allocate(0, max_slot));
  expect_drained(cache);
  ASSERT_TRUE(cache.allocate(0, 1));
  EXPECT_FALSE(cache.append(0, max_slot - 1).success);
  EXPECT_THROW((void)cache.append(0, (std::numeric_limits<std::int64_t>::max)()),
               std::out_of_range);
  EXPECT_EQ(cache.seq_len(0), 1);
  cache.evict(0);
  expect_drained(cache);
}

TEST(PagedKVCache, RejectsInvalidSlotsLengthsAndLifetimesWithoutMutation) {
  Cache cache({3, 2, 17});
  EXPECT_THROW((void)cache.allocate(-1), std::out_of_range);
  EXPECT_THROW((void)cache.allocate(2), std::out_of_range);
  EXPECT_THROW((void)cache.allocate(0, -1), std::out_of_range);
  EXPECT_THROW((void)cache.allocate(0, 18), std::out_of_range);
  EXPECT_THROW((void)cache.ref_count(-1), std::out_of_range);
  EXPECT_THROW((void)cache.ref_count(3), std::out_of_range);
  EXPECT_THROW((void)cache.append(0, 1), std::logic_error);
  EXPECT_THROW((void)cache.block_table(0), std::logic_error);
  EXPECT_THROW(cache.fork(0, 1), std::logic_error);
  EXPECT_THROW(cache.preempt(1), std::logic_error);
  expect_drained(cache);

  ASSERT_TRUE(cache.allocate(1, 17));
  const auto table = snapshot(cache.block_table(1));
  const auto free = snapshot(cache.free_blocks());
  EXPECT_THROW((void)cache.allocate(1), std::logic_error);
  EXPECT_THROW((void)cache.append(1, -1), std::out_of_range);
  EXPECT_THROW((void)cache.append(1, 1), std::out_of_range);
  EXPECT_THROW((void)cache.slot(1, -1), std::out_of_range);
  EXPECT_THROW((void)cache.slot(1, 17), std::out_of_range);
  EXPECT_THROW(cache.fork(1, 1), std::logic_error);
  EXPECT_THROW(cache.fork(1, 2), std::out_of_range);
  ASSERT_TRUE(cache.allocate(0));
  EXPECT_THROW(cache.fork(1, 0), std::logic_error);
  EXPECT_EQ(snapshot(cache.block_table(1)), table);
  EXPECT_EQ(snapshot(cache.free_blocks()), free);
  EXPECT_EQ(cache.seq_len(1), 17);
  EXPECT_EQ(cache.seq_len(0), 0);
  for (Id block : table) {
    EXPECT_EQ(cache.ref_count(block), 1);
  }
  cache.evict(1);
  EXPECT_THROW(cache.evict(1), std::logic_error);
  cache.evict(0);
  expect_drained(cache);
}

TEST(PagedKVCache, EmptyForkAndAlignedAppendNeedNoCopy) {
  Cache cache({2, 3, 32});
  ASSERT_TRUE(cache.allocate(0));
  cache.fork(0, 1);
  EXPECT_TRUE(cache.block_table(1).empty());
  EXPECT_THROW((void)cache.slot(1, 0), std::out_of_range);
  ASSERT_TRUE(cache.append(0, 15).success);
  const Id first = cache.block_table(0).front();
  ASSERT_TRUE(cache.append(0, 1).success);
  EXPECT_EQ(cache.slot(0, 15), first * kSize + 15);
  cache.fork(0, 2);
  const auto growth = cache.append(2, 16);
  ASSERT_TRUE(growth.success);
  EXPECT_FALSE(growth.copy);
  ASSERT_EQ(cache.block_table(2).size(), 2u);
  EXPECT_EQ(cache.block_table(2)[0], first);
  EXPECT_EQ(cache.ref_count(first), 2);
  EXPECT_NE(cache.slot(2, 16), first * kSize);
  EXPECT_EQ(cache.num_free_blocks(), 0);
  cache.preempt(2);
  EXPECT_TRUE(cache.active(2));
  EXPECT_EQ(cache.seq_len(2), 0);
  EXPECT_EQ(cache.ref_count(first), 1);
  EXPECT_EQ(cache.num_free_blocks(), 1);
  ASSERT_TRUE(cache.append(2, 7).success);
  cache.evict(0);
  cache.evict(1);
  cache.evict(2);
  expect_drained(cache);
}

TEST(PagedKVCache, SharedTailRollbackIncludesCopyAndAllNewBlocks) {
  Cache cache({5, 4, 64});
  ASSERT_TRUE(cache.allocate(0, 23));
  const auto original = snapshot(cache.block_table(0));
  ASSERT_EQ(original.size(), 2u);
  ASSERT_TRUE(cache.allocate(1, 16));
  cache.fork(0, 2);
  const auto free = snapshot(cache.free_blocks());
  ASSERT_EQ(free.size(), 2u);
  EXPECT_FALSE(cache.allocate(3, 33));
  EXPECT_FALSE(cache.active(3));
  const auto failed = cache.append(0, 26);  // 23 -> 49 needs a private tail and two new IDs.
  EXPECT_FALSE(failed.success);
  EXPECT_FALSE(failed.copy);
  for (int seq : {0, 2}) {
    EXPECT_EQ(cache.seq_len(seq), 23);
    EXPECT_EQ(snapshot(cache.block_table(seq)), original);
  }
  EXPECT_EQ(snapshot(cache.free_blocks()), free);
  EXPECT_EQ(cache.ref_count(original[0]), 2);
  EXPECT_EQ(cache.ref_count(original[1]), 2);

  cache.evict(1);
  const auto growth = cache.append(0, 26);
  ASSERT_TRUE(growth.success);
  ASSERT_TRUE(growth.copy);
  EXPECT_EQ(growth.copy->source, original[1]);
  EXPECT_EQ(growth.copy->destination, cache.block_table(0)[1]);
  EXPECT_EQ(growth.copy->num_tokens, 7);
  EXPECT_EQ(cache.ref_count(original[0]), 2);
  EXPECT_EQ(cache.ref_count(original[1]), 1);
  EXPECT_EQ(cache.num_free_blocks(), 0);
  EXPECT_EQ(snapshot(cache.block_table(2)), original);
  const auto fill = cache.append(2, 9);
  ASSERT_TRUE(fill.success);
  EXPECT_FALSE(fill.copy);
  EXPECT_EQ(snapshot(cache.block_table(2)), original);
  cache.evict(2);
  cache.evict(0);
  expect_drained(cache);
}

TEST(PagedKVCache, ForkFanoutInFullPoolAndLastOwnerReuse) {
  constexpr int count = 1024;
  Cache cache({1, count, 16});
  ASSERT_TRUE(cache.allocate(0, 1));
  for (int i = 1; i < count; ++i) {
    cache.fork(i - 1, i);
    ASSERT_EQ(cache.ref_count(0), i + 1);
  }
  const auto noop = cache.append(0, 0);
  EXPECT_TRUE(noop.success);
  EXPECT_FALSE(noop.copy);
  for (int i = 0; i < count - 1; ++i) {
    ASSERT_FALSE(cache.append(i, 1).success);
    ASSERT_EQ(cache.seq_len(i), 1);
    cache.evict(i);
    ASSERT_EQ(cache.ref_count(0), count - i - 1);
    ASSERT_EQ(cache.num_free_blocks(), 0);
  }
  const auto fill = cache.append(count - 1, 15);
  EXPECT_TRUE(fill.success);
  EXPECT_FALSE(fill.copy);
  cache.evict(count - 1);
  expect_drained(cache);
}

struct Geometry {
  int layers;
  int kv_heads;
  int head_dim;
  int max_len;

  // Equal FP16 budgets put different allocation pressure on the two models.
  int pool_blocks() const {
    const int bytes_per_block = 2 * layers * kv_heads * head_dim * 2 * kSize;
    return (96 * 1024 * 1024) / bytes_per_block;
  }
};

constexpr Geometry kOlmoe{16, 16, 128, 4096};
constexpr Geometry kQwen3{48, 4, 128, 32768};

using Tokens = std::vector<int>;
using Rows = std::vector<std::optional<Tokens>>;

// Every token gets a unique serial on insertion. With append-only sequences,
// two logical pages share storage iff their last serial is identical. This lets
// the oracle predict capacity without consulting physical IDs or refcounts.
int distinct_pages(const Rows& rows) {
  std::vector<int> ends;
  for (const auto& row : rows) {
    if (row) {
      for (std::size_t i = 0; i < row->size(); i += kSize) {
        ends.push_back((*row)[std::min(i + kSize, row->size()) - 1]);
      }
    }
  }
  std::sort(ends.begin(), ends.end());
  return static_cast<int>(std::unique(ends.begin(), ends.end()) - ends.begin());
}

void check_state(const Cache& cache, const Rows& rows, const Tokens& storage) {
  const int capacity = cache.config().num_blocks;
  std::vector<int> refs(capacity);
  std::vector<int> ends(capacity);
  for (int seq = 0; seq < cache.config().max_sequences; ++seq) {
    ASSERT_EQ(cache.active(seq), rows[seq].has_value());
    if (!rows[seq]) {
      continue;
    }
    const auto& tokens = *rows[seq];
    const auto table = cache.block_table(seq);
    ASSERT_EQ(cache.seq_len(seq), static_cast<int>(tokens.size()));
    ASSERT_EQ(table.size(), (tokens.size() + kSize - 1) / kSize);
    for (std::size_t i = 0; i < table.size(); ++i) {
      const Id block = table[i];
      ASSERT_GE(block, 0);
      ASSERT_LT(block, capacity);
      const int end = tokens[std::min((i + 1) * kSize, tokens.size()) - 1];
      if (refs[block]++ != 0) {
        ASSERT_EQ(ends[block], end);
      }
      ends[block] = end;
    }
    for (int i = 0; i < cache.seq_len(seq); ++i) {
      const int slot = table[i / kSize] * kSize + i % kSize;
      ASSERT_EQ(cache.slot(seq, i), slot);
      ASSERT_EQ(storage[slot], tokens[i]) << "sequence " << seq << ", token " << i;
    }
  }
  ASSERT_EQ(cache.num_free_blocks(), capacity - distinct_pages(rows));
  for (int i = 0; i < capacity; ++i) {
    ASSERT_EQ(cache.ref_count(i), refs[i]);
  }
  for (Id block : cache.free_blocks()) {
    ASSERT_GE(block, 0);
    ASSERT_LT(block, capacity);
    ASSERT_EQ(refs[block], 0);
    refs[block] = -1;  // A second occurrence or a live block must fail.
  }
  ASSERT_EQ(std::count(refs.begin(), refs.end(), 0), 0);
}

// Simulate the caller's prefix copy and scatter using only the host descriptors.
void apply_growth(const Cache& cache, int seq, const Tokens& tokens, int old,
                  const std::vector<Id>& table, const std::vector<Id>& free,
                  const std::optional<Cache::BlockCopy>& copy, Tokens& storage) {
  const auto after = cache.block_table(seq);
  ASSERT_EQ(after.size(), (tokens.size() + kSize - 1) / kSize);
  const auto unchanged = table.size() - copy.has_value();
  std::size_t top = free.size();
  for (std::size_t i = 0; i < after.size(); ++i) {
    if (i < unchanged) {
      ASSERT_EQ(after[i], table[i]);
    } else {
      ASSERT_GT(top, 0u);
      ASSERT_EQ(after[i], free[--top]);
    }
  }
  ASSERT_TRUE(std::ranges::equal(cache.free_blocks(), std::span(free).first(top)));
  if (copy) {
    ASSERT_EQ(copy->source, table.back());
    ASSERT_EQ(copy->destination, after[unchanged]);
    ASSERT_EQ(copy->num_tokens, old % kSize);
    std::copy_n(storage.begin() + copy->source * kSize, copy->num_tokens,
                storage.begin() + copy->destination * kSize);
  }
  for (int i = old; i < static_cast<int>(tokens.size()); ++i) {
    const int slot = cache.slot(seq, i);
    ASSERT_GE(slot, 0);
    ASSERT_LT(slot, static_cast<int>(storage.size()));
    storage[slot] = tokens[i];
  }
}

void fuzz(Geometry model, std::uint32_t seed) {
  constexpr int sequences = 24;
  const int capacity = model.pool_blocks();
  Cache cache({capacity, sequences, model.max_len});
  Tokens storage(capacity * kSize);
  Rows rows(sequences);
  std::mt19937 rng(seed);
  int serial = 0;
  int copies = 0;
  int failed_allocations = 0;
  int failed_appends = 0;
  int failed_copies = 0;
  for (int step = 0; step < 20000; ++step) {
    const int seq = static_cast<int>(rng() % sequences);
    const int parent = static_cast<int>(rng() % sequences);
    const auto op = rng() % 100;
    SCOPED_TRACE(::testing::Message() << "seed " << seed << ", step " << step << ", seq " << seq);
    auto& row = rows[seq];
    const auto before = snapshot(cache.free_blocks());
    if (!row && rows[parent] && op < 65) {
      cache.fork(parent, seq);
      row = rows[parent];
      ASSERT_EQ(snapshot(cache.free_blocks()), before);
      ASSERT_TRUE(std::ranges::equal(cache.block_table(seq), cache.block_table(parent)));
    } else if (row && op < 40) {
      if (op < 24) {
        cache.evict(seq);
        row.reset();
      } else {
        cache.preempt(seq);
        row->clear();
      }
      ASSERT_GE(cache.free_blocks().size(), before.size());
      ASSERT_TRUE(std::ranges::equal(cache.free_blocks().first(before.size()), before));
    } else {
      const bool creating = !row;
      const auto table = creating ? std::vector<Id>{} : snapshot(cache.block_table(seq));
      if (creating) {
        row.emplace();
      }
      const int old = static_cast<int>(row->size());
      constexpr int sizes[] = {0, 1, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 127};
      const int request = (rng() % 16 == 0) ? capacity * kSize : sizes[rng() % std::size(sizes)];
      const int count = std::min(request, model.max_len - old);
      const int tail = old % kSize;
      const bool detach = count > 0 && tail != 0 &&
                          std::count_if(rows.begin(), rows.end(), [&](const auto& other) {
                            return other && !other->empty() && other->back() == row->back();
                          }) > 1;
      for (int i = 0; i < count; ++i) {
        row->push_back(++serial);
      }
      const int required = distinct_pages(rows);
      const auto result = creating ? Cache::AppendResult{cache.allocate(seq, count), std::nullopt}
                                   : cache.append(seq, count);
      ASSERT_EQ(result.success, required <= capacity);
      ASSERT_EQ(result.copy.has_value(), result.success && detach);
      if (!result.success) {
        if (creating) {
          ++failed_allocations;
          row.reset();
        } else {
          ++failed_appends;
          failed_copies += detach;
          row->resize(old);
          ASSERT_EQ(snapshot(cache.block_table(seq)), table);
        }
        ASSERT_EQ(snapshot(cache.free_blocks()), before);
      } else {
        copies += detach;
        ASSERT_NO_FATAL_FAILURE(
            apply_growth(cache, seq, *row, old, table, before, result.copy, storage));
      }
    }
    ASSERT_NO_FATAL_FAILURE(check_state(cache, rows, storage));
  }
  EXPECT_GT(copies, 0);
  EXPECT_GT(failed_allocations, 0);
  EXPECT_GT(failed_appends, 0);
  EXPECT_GT(failed_copies, 0);
  for (int seq = 0; seq < sequences; ++seq) {
    if (rows[seq]) {
      cache.evict(seq);
    }
  }
  expect_drained(cache);
}

TEST(PagedKVCache, RandomizedOlmoeOwnershipAndRollback) {
  for (std::uint32_t seed : {1u, 42u, 0x12345678u, 0xdeadbeefu}) {
    ASSERT_NO_FATAL_FAILURE(fuzz(kOlmoe, seed));
  }
}

TEST(PagedKVCache, RandomizedQwen3OwnershipAndRollback) {
  for (std::uint32_t seed : {7u, 99u, 0x87654321u, 0xcafef00du}) {
    ASSERT_NO_FATAL_FAILURE(fuzz(kQwen3, seed));
  }
}

void stress_fragmentation(Geometry model) {
  const int pages = model.max_len / kSize;
  const int capacity = 2 * pages;
  const int long_seq = capacity;
  Cache cache({capacity, capacity + 1, model.max_len});
  std::mt19937 rng(0x41u);
  std::vector<Id> originals(capacity);
  std::vector<int> order(capacity);
  std::iota(order.begin(), order.end(), 0);
  for (int round = 0; round < 16; ++round) {
    SCOPED_TRACE(round);
    std::shuffle(order.begin(), order.end(), rng);
    for (int seq : order) {
      ASSERT_TRUE(cache.allocate(seq, 1 + seq % kSize));
      originals[seq] = cache.block_table(seq).front();
    }
    ASSERT_EQ(cache.num_free_blocks(), 0);

    // Punch isolated holes by physical ID, releasing them in random order.
    std::shuffle(order.begin(), order.end(), rng);
    for (int seq : order) {
      if (originals[seq] % 2 == round % 2) {
        cache.evict(seq);
      }
    }
    ASSERT_EQ(cache.num_free_blocks(), pages);
    ASSERT_TRUE(cache.allocate(long_seq));
    for (int left = model.max_len; left > 0;) {
      const int chunk = std::min(left, 1 + static_cast<int>(rng() % 512));
      const auto growth = cache.append(long_seq, chunk);
      ASSERT_TRUE(growth.success);
      ASSERT_FALSE(growth.copy);
      left -= chunk;
    }
    ASSERT_EQ(cache.num_free_blocks(), 0);
    ASSERT_EQ(cache.seq_len(long_seq), model.max_len);
    std::vector<bool> seen(capacity);
    for (Id block : cache.block_table(long_seq)) {
      ASSERT_GE(block, 0);
      ASSERT_LT(block, capacity);
      ASSERT_EQ(block % 2, round % 2);
      ASSERT_FALSE(seen[block]);
      seen[block] = true;
    }
    for (int seq : order) {
      const Id block = originals[seq];
      ASSERT_EQ(cache.ref_count(block), 1);
      if (block % 2 != round % 2) {
        ASSERT_EQ(cache.slot(seq, 0), block * kSize);
        cache.evict(seq);
      } else {
        ASSERT_TRUE(seen[block]);
      }
    }
    cache.evict(long_seq);
    ASSERT_NO_FATAL_FAILURE(expect_drained(cache));
  }
}

TEST(PagedKVCache, ReusesIsolatedHolesForFullOlmoeContext) {
  stress_fragmentation(kOlmoe);
}

TEST(PagedKVCache, ReusesIsolatedHolesForFullQwen3Context) {
  stress_fragmentation(kQwen3);
}

}  // namespace
