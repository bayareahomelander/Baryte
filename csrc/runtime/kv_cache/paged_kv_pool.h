#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/elementwise/fused_norm.h"
#include "runtime/kv_cache/paged_kv_cache_manager.h"

namespace baryte {

// FP16 storage [layers, 2, blocks, 16, kv_heads, 128]. The manager retains
// ownership of every ID and must outlive the pool. Serialize on one stream,
// including copies, uploads, graph launches and reuse of released blocks.
class PagedKVPool {
 public:
  struct Row {
    int sequence;
    int new_tokens;  // writable suffix in this step, flattened in batch order
  };

  PagedKVPool(PagedKVCacheManager& manager, int layers, int kv_heads, int max_tokens);
  PagedKVPool(const PagedKVPool&) = delete;
  PagedKVPool& operator=(const PagedKVPool&) = delete;

  [[nodiscard]] kernels::PagedKVLayerF16 layer(int index);
  [[nodiscard]] __half* data() noexcept { return storage_.data_as<__half>(); }

  // Enqueue the descriptor from a successful append immediately, before
  // either ID changes hands. One kernel copies only the live K/V prefix.
  void copy_prefix(PagedKVCacheManager::BlockCopy copy, cudaStream_t stream);

  // Outside graph capture, before replay. Returns false without writing if
  // the previous H2D transfer still owns the pinned scratch. Invalid batches
  // throw before any upload. The device pointers stay fixed across replays.
  [[nodiscard]] bool try_upload(std::span<const Row> batch, cudaStream_t stream);
  [[nodiscard]] int max_blocks_per_seq() const noexcept { return stride_; }
  [[nodiscard]] const std::int32_t* block_tables() const noexcept {
    return tables_.data_as<std::int32_t>();  // [batch.size(), stride_], -1 padding
  }
  [[nodiscard]] const std::int32_t* slot_mapping() const noexcept {
    return slots_.data_as<std::int32_t>();  // [sum(new_tokens)]
  }

 private:
  const PagedKVCacheManager& manager_;
  int layers_;
  int kv_heads_;
  int max_tokens_;
  int stride_;
  std::size_t plane_elements_;
  DeviceBuffer storage_, tables_, slots_;
  PinnedBuffer host_tables_, host_slots_;
  CudaEvent uploaded_{cudaEventDisableTiming};
  std::vector<unsigned char> seen_;
};

}  // namespace baryte
