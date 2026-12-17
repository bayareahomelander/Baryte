#pragma once

#include <cstdint>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/elementwise/rope.h"
#include "runtime/kv_cache/contiguous_kv_cache.h"

namespace baryte {

/**
 * @brief Batch execution descriptor supporting uniform contiguous batches (Phase 1) and
 *        ragged continuous batches / chunked prefill (Phase 5) without interface rewrites.
 */
struct ForwardBatch {
  // Common token-level pointers (device memory)
  const std::int64_t* token_ids{nullptr};  // [total_tokens] (used by TransformerModel)
  const std::int64_t* positions{nullptr};  // optional [total_tokens]; nullptr auto-generates in Phase 1

  // Phase 1 uniform contiguous batch dimensions (`is_ragged == false`)
  std::int64_t batch_size{0};
  std::int64_t seq_len{0};
  std::int64_t total_tokens{0};

  // Phase 5 ragged continuous batching metadata (`is_ragged == true`)
  bool is_ragged{false};
  bool is_decode_only{false};
  std::int64_t num_seqs{0};
  const std::int32_t* cu_seqlens_q{nullptr};  // [num_seqs + 1] device cumulative query offsets
  const std::int32_t* seq_lens{nullptr};      // [num_seqs] device total KV lengths incl. current step
  std::int64_t max_q_len{0};
  std::int64_t max_kv_len{0};

  [[nodiscard]] static ForwardBatch contiguous(std::int64_t batch_size, std::int64_t seq_len,
                                               const std::int64_t* positions = nullptr,
                                               const std::int64_t* token_ids = nullptr) {
    BARYTE_CHECK(batch_size >= 1, "ForwardBatch::contiguous requires batch_size >= 1");
    BARYTE_CHECK(seq_len >= 0, "ForwardBatch::contiguous requires seq_len >= 0");
    ForwardBatch b{};
    b.token_ids = token_ids;
    b.positions = positions;
    b.batch_size = batch_size;
    b.seq_len = seq_len;
    b.total_tokens = kernels::checked_mul_i64(batch_size, seq_len,
                                              "ForwardBatch::contiguous batch_size * seq_len overflow");
    b.is_ragged = false;
    b.is_decode_only = (seq_len == 1);
    b.num_seqs = batch_size;
    b.max_q_len = seq_len;
    return b;
  }
};

enum class KVBackend : std::uint8_t {
  ContiguousFP16 = 0,  // Phase 1 ContiguousKVCache
  Paged = 1,           // Phases 4–5 Block-level Paged KV cache
};

enum class KVDType : std::uint8_t {
  FP16 = 0,
  INT8 = 1,
  INT4_KIVI = 2,
};

/**
 * @brief Attention execution context bundling KV-cache backend metadata and precomputed RoPE tables.
 */
struct AttentionContext {
  KVBackend kv_backend{KVBackend::ContiguousFP16};
  KVDType kv_dtype{KVDType::FP16};

  // Phase 1 contiguous KV cache (`kv_backend == KVBackend::ContiguousFP16`)
  ContiguousKVCache* contiguous_kv{nullptr};

  // Phases 4–5 paged KV cache descriptors (`kv_backend == KVBackend::Paged`)
  void* paged_kv_pool{nullptr};
  const std::int32_t* block_tables{nullptr};  // [num_seqs, max_blocks_per_seq] device
  const std::int32_t* slot_mapping{nullptr};  // [total_tokens] device
  int block_size{0};
  int max_blocks_per_seq{0};

  // Precomputed RoPE cos/sin tables (shared read-only across all layers)
  kernels::RopeTablesView rope_tables{};

  [[nodiscard]] static AttentionContext from_contiguous_kv(
      ContiguousKVCache& kv_cache, kernels::RopeTablesView rope_tables = {}) noexcept {
    AttentionContext ctx{};
    ctx.kv_backend = KVBackend::ContiguousFP16;
    ctx.kv_dtype = KVDType::FP16;
    ctx.contiguous_kv = &kv_cache;
    ctx.rope_tables = rope_tables;
    return ctx;
  }
};

}  // namespace baryte
