#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/attention/quantized_kv.h"
#include "kernels/elementwise/fused_norm.h"
#include "runtime/kv_cache/paged_kv_cache_manager.h"

namespace baryte {

enum class KVDType : std::uint8_t {
  FP16 = 0,
  INT8 = 1,
  INT4_KIVI = 2,
  INT4 = 3,  // naive per-token INT4, kept as the quality baseline
};

struct PagedKVFormat {
  KVDType dtype = KVDType::FP16;
  int window = 0;     // newest tokens also kept in FP16, a multiple of 16
  int max_chunk = 1;  // most tokens one row may append per step, sizes the rings
};

// GPU storage for every layer behind one block manager. FP16 pages are
// [layers, 2, blocks, 16, kv_heads, 128]. Quantized pages are compressed
// records [layers, blocks, kv_heads, record_bytes], plus one FP16 ring of
// recent tokens per sequence slot when the format or window needs it.
//
// Rings belong to the manager's sequence slots, not to batch rows: each upload
// maps rows to rings, so rows may be reordered, added or dropped between
// steps. Preempting or evicting a sequence needs no storage work, because a
// replay rewrites its pages and ring. Growing or forking one does, so use
// append() and fork() here rather than calling the manager directly.
//
// A step is append(), try_upload(), the forward and commit(). Forks copy K/V
// that must already be written, or at least be ahead of them on the stream, so
// fork() throws between a parent's append() and its commit(). If a step fails
// after append(), preempt its rows: their new tokens have no K/V.
//
// Uploads go through two pinned buffers in turn, so one step can be uploaded
// while the one before it still runs. A row may continue from a token that
// only the device knows: newest_tokens() holds one per sequence slot, written
// by token selection and read by rows uploaded with kNewest.
//
// The manager must outlive the pool. Serialize on one stream, including
// copies, uploads, graph launches and reuse of released blocks.
class PagedKVPool {
 public:
  struct Row {
    int sequence;
    int new_tokens;  // writable suffix in this step, flattened in batch order
  };
  static constexpr std::int64_t kNewest = -1;

  PagedKVPool(PagedKVCacheManager& manager, int layers, int kv_heads, int max_tokens,
              PagedKVFormat format = {});
  PagedKVPool(const PagedKVPool&) = delete;
  PagedKVPool& operator=(const PagedKVPool&) = delete;

  [[nodiscard]] const PagedKVFormat& format() const noexcept { return format_; }
  [[nodiscard]] bool quantized() const noexcept { return format_.dtype != KVDType::FP16; }
  [[nodiscard]] int layers() const noexcept { return layers_; }
  [[nodiscard]] int kv_heads() const noexcept { return kv_heads_; }
  [[nodiscard]] int max_tokens() const noexcept { return max_tokens_; }
  [[nodiscard]] int max_rows() const noexcept { return static_cast<int>(seen_.size()); }
  [[nodiscard]] std::size_t page_bytes() const noexcept { return storage_.size_bytes(); }
  [[nodiscard]] std::size_t ring_bytes() const noexcept { return rings_.size_bytes(); }

  [[nodiscard]] kernels::PagedKVLayerF16 layer(int index);
  [[nodiscard]] kernels::QuantizedKV quantized_layer(int index);
  [[nodiscard]] __half* data() noexcept { return storage_.data_as<__half>(); }

  // Grow a sequence, detaching a shared partial tail in every layer. False
  // means too few free blocks and leaves all state intact.
  [[nodiscard]] bool append(int sequence, std::int64_t num_tokens, cudaStream_t stream);
  // Share every page with an inactive slot and give it its own recent ring.
  // Throws if the parent has tokens whose step was not committed.
  void fork(int parent, int child, cudaStream_t stream);

  // Enqueue the descriptor from a successful manager append immediately,
  // before either ID changes hands. append() already does this. Copies the
  // live K/V prefix of an FP16 page, or the whole record of a quantized one.
  void copy_prefix(PagedKVCacheManager::BlockCopy copy, cudaStream_t stream);

  // Outside graph capture, before replay. Returns false without writing if
  // the last two H2D transfers still own the pinned buffers. Invalid batches
  // throw before any upload. The device pointers stay fixed across replays.
  // Token IDs are optional, one per new token in batch order. A row with one
  // new token may pass kNewest.
  //
  // Filler rows bring the batch up to `pad_to` rows. Each holds one token
  // without a page, so it writes no K/V and gets NaN logits.
  [[nodiscard]] bool try_upload(std::span<const Row> batch, cudaStream_t stream,
                                std::span<const std::int64_t> token_ids = {}, int pad_to = 0);
  // Waits until a pinned buffer is free, after which try_upload() cannot return false.
  void wait_upload() const { staging_[1 - current_].uploaded.synchronize(); }
  // Replaces every kNewest of the last upload. Part of the forward, and captured with it.
  void resolve_token_ids(cudaStream_t stream);
  // Every layer of the uploaded step has been enqueued. TransformerModel calls
  // this, code that runs layers or kernels itself has to.
  void commit();

  // Shape of the last upload, fillers included.
  [[nodiscard]] int rows() const noexcept { return rows_; }
  [[nodiscard]] int tokens() const noexcept { return tokens_; }
  [[nodiscard]] int min_new_tokens() const noexcept { return min_new_; }
  [[nodiscard]] int max_new_tokens() const noexcept { return max_new_; }
  [[nodiscard]] int max_seq_len() const noexcept { return max_len_; }
  [[nodiscard]] bool has_token_ids() const noexcept { return has_ids_; }
  [[nodiscard]] int max_blocks_per_seq() const noexcept { return stride_; }

  // Device views of the last upload.
  [[nodiscard]] const std::int32_t* block_tables() const noexcept {
    return view<std::int32_t>(at_.tables);  // [rows, max_blocks_per_seq()], -1 padding
  }
  [[nodiscard]] const std::int32_t* slot_mapping() const noexcept {
    return view<std::int32_t>(at_.slots);  // [tokens]
  }
  [[nodiscard]] const std::int32_t* seq_lens() const noexcept {
    return view<std::int32_t>(at_.lengths);  // [rows], including the new tokens
  }
  [[nodiscard]] const std::int32_t* cu_seqlens_q() const noexcept {
    return view<std::int32_t>(at_.offsets);  // [rows + 1]
  }
  [[nodiscard]] const std::int32_t* ring_rows() const noexcept {
    return view<std::int32_t>(at_.rings);  // [rows], the sequence slot of each
  }
  [[nodiscard]] const std::int64_t* positions() const noexcept {
    return view<std::int64_t>(at_.positions);  // [tokens]
  }
  [[nodiscard]] std::int64_t* token_ids() noexcept {
    return batch_.data_as<std::int64_t>();  // [max_tokens]
  }
  [[nodiscard]] const std::int64_t* token_ids() const noexcept { return view<std::int64_t>(0); }
  [[nodiscard]] std::int32_t* newest_tokens() noexcept {
    return newest_.data_as<std::int32_t>();  // [max_rows()], by sequence slot
  }

 private:
  // Byte offsets of each array in the batch buffer. Token IDs come first and
  // tables last, so one copy moves the used prefix.
  struct Layout {
    std::size_t positions, slots, lengths, offsets, rings, tables;
  };

  template <typename T>
  [[nodiscard]] const T* view(std::size_t offset) const noexcept {
    return reinterpret_cast<const T*>(batch_.data_as<unsigned char>() + offset);
  }
  void copy_block(DeviceBuffer& buffer, std::size_t plane, int planes, std::size_t block,
                  std::size_t bytes, int source, int destination, cudaStream_t stream);

  PagedKVCacheManager& manager_;
  int layers_;
  int kv_heads_;
  int max_tokens_;
  PagedKVFormat format_;
  int stride_;
  int ring_pages_{0};
  std::size_t block_bytes_{0};  // one page in one plane, or one quantized page of all heads
  std::size_t ring_stride_{0};  // one ring in one layer
  Layout at_{};
  int live_{0};  // rows without the fillers
  int rows_{0};
  int tokens_{0};
  int min_new_{0};
  int max_new_{0};
  int max_len_{0};
  bool has_ids_{false};
  bool has_newest_{false};
  DeviceBuffer storage_, rings_, batch_, newest_;
  struct Staging {
    PinnedBuffer data;
    CudaEvent uploaded{cudaEventDisableTiming};
  };
  std::array<Staging, 2> staging_;
  int current_{0};  // holds the last upload
  std::vector<unsigned char> seen_;
  std::vector<int> unwritten_;  // first appended token of each slot not yet committed, or -1
};

}  // namespace baryte
