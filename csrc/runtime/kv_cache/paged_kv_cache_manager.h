#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace baryte {

/**
 * Host ownership of physical KV block IDs shared across all layers. The caller
 * owns the KV storage and assigns dense sequence slots in [0, max_sequences).
 * Serialize access and order storage operations before reusing IDs. All metadata
 * is allocated at construction. Returned spans are valid until the next mutation.
 */
class PagedKVCacheManager {
 public:
  static constexpr int kBlockSize = 16;
  using BlockId = std::int32_t;

  struct Config {
    int num_blocks{0};
    int max_sequences{0};
    int max_seq_len{0};
  };

  struct BlockCopy {
    BlockId source;
    BlockId destination;
    int num_tokens;
  };

  struct AppendResult {
    bool success;
    std::optional<BlockCopy> copy;
  };

  explicit PagedKVCacheManager(Config config);
  PagedKVCacheManager(const PagedKVCacheManager&) = delete;
  PagedKVCacheManager& operator=(const PagedKVCacheManager&) = delete;

  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] int num_free_blocks() const noexcept { return static_cast<int>(free_.size()); }
  // Diagnostic view in stack order. Acquire and release each touch only the top.
  [[nodiscard]] std::span<const BlockId> free_blocks() const noexcept { return free_; }
  [[nodiscard]] int ref_count(BlockId block) const;
  [[nodiscard]] bool active(int seq) const;
  [[nodiscard]] int seq_len(int seq) const;
  [[nodiscard]] std::span<const BlockId> block_table(int seq) const;
  // Physical token index, independent of KV element type and layer layout.
  [[nodiscard]] std::int32_t slot(int seq, std::int64_t position) const;

  // Invalid slots, lifetimes and lengths throw. Insufficient blocks return
  // false (or success == false) with all state, including free-list order, intact.
  [[nodiscard]] bool allocate(int seq, std::int64_t num_tokens = 0);
  // On success, issue any required prefix copy for K and V in every layer
  // before writing the appended slots or allowing either block to be reused.
  [[nodiscard]] AppendResult append(int seq, std::int64_t num_tokens);
  void fork(int parent, int child);  // Share even the partial tail until a write.
  void preempt(int seq);             // Drop all resident tokens and keep the slot for replay.
  void evict(int seq);               // Drop all resident tokens and release the slot.

 private:
  [[nodiscard]] std::size_t row_offset(int seq) const noexcept;
  [[nodiscard]] AppendResult extend(int seq, int old_len, std::int64_t num_tokens);
  [[nodiscard]] BlockId acquire() noexcept;
  void release(BlockId block) noexcept;

  Config config_;
  int row_stride_;
  std::vector<int> lengths_;  // -1 for inactive slots
  std::vector<BlockId> tables_;
  std::vector<int> refs_;
  std::vector<BlockId> free_;  // LIFO, capacity never changes
};

}  // namespace baryte
