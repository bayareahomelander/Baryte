#pragma once

#include <cstdint>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/elementwise/rope.h"
#include "runtime/kv_cache/contiguous_kv_cache.h"
#include "runtime/kv_cache/paged_kv_pool.h"

namespace baryte {

/**
 * @brief Batch execution descriptor for uniform batches over the contiguous KV cache and ragged
 *        batches (decodes and prefill chunks packed row after row) over paged KV.
 */
struct ForwardBatch {
  // Common token-level pointers (device memory)
  const std::int64_t* token_ids{nullptr};  // [total_tokens] (used by TransformerModel)
  const std::int64_t* positions{nullptr};  // optional [total_tokens]; nullptr auto-generates in Phase 1

  // Uniform contiguous batch dimensions (`is_ragged == false`)
  std::int64_t batch_size{0};
  std::int64_t seq_len{0};
  std::int64_t total_tokens{0};

  // Ragged batch metadata (`is_ragged == true`)
  bool is_ragged{false};
  bool is_decode_only{false};
  std::int64_t num_seqs{0};
  const std::int32_t* cu_seqlens_q{nullptr};  // [num_seqs + 1] device offsets, null if decode-only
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

  /**
   * @brief Describes the pool's last `try_upload`. Every row must bring at least one new token.
   */
  [[nodiscard]] static ForwardBatch from_paged(const PagedKVPool& pool) {
    BARYTE_CHECK(pool.rows() > 0 && pool.min_new_tokens() > 0,
                 "ForwardBatch::from_paged requires an uploaded batch with new tokens in every row");
    ForwardBatch b{};
    b.token_ids = pool.has_token_ids() ? pool.token_ids() : nullptr;
    b.positions = pool.positions();
    b.total_tokens = pool.tokens();
    b.is_ragged = true;
    b.is_decode_only = pool.max_new_tokens() == 1;
    b.num_seqs = pool.rows();
    b.cu_seqlens_q = b.is_decode_only ? nullptr : pool.cu_seqlens_q();
    b.seq_lens = pool.seq_lens();
    b.max_q_len = pool.max_new_tokens();
    b.max_kv_len = pool.max_seq_len();
    return b;
  }
};

enum class KVBackend : std::uint8_t {
  ContiguousFP16 = 0,  // ContiguousKVCache with the reference attention and MoE paths
  Paged = 1,           // PagedKVPool with the fused kernels
};

/**
 * @brief Attention execution context bundling KV-cache backend metadata and precomputed RoPE tables.
 */
struct AttentionContext {
  KVBackend kv_backend{KVBackend::ContiguousFP16};
  KVDType kv_dtype{KVDType::FP16};

  ContiguousKVCache* contiguous_kv{nullptr};  // set for KVBackend::ContiguousFP16
  PagedKVPool* paged_kv{nullptr};             // set for KVBackend::Paged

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

  [[nodiscard]] static AttentionContext from_paged_kv(
      PagedKVPool& pool, kernels::RopeTablesView rope_tables = {}) noexcept {
    AttentionContext ctx{};
    ctx.kv_backend = KVBackend::Paged;
    ctx.kv_dtype = pool.format().dtype;
    ctx.paged_kv = &pool;
    ctx.rope_tables = rope_tables;
    return ctx;
  }
};

}  // namespace baryte
