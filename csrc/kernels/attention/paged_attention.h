#pragma once

#include <cstddef>
#include <cstdint>

#include "kernels/elementwise/fused_norm.h"

namespace baryte::kernels {

// The first three choices isolate head reuse and partitioning for profiling.
enum class PagedAttentionVariant { kPerHead, kPerHeadSplit, kGrouped, kAuto };

struct PagedAttentionF16 {
  const __half* q;  // [tokens, q_heads, 128], sequence-major packed suffixes
  PagedKVLayerF16 cache;  // read-only, including the current step
  const std::int32_t* block_tables;  // [sequences, table_stride]
  const std::int32_t* seq_lens;      // [sequences], including the suffix
  const std::int32_t* cu_seqlens_q;  // [sequences + 1], null for one token per row
  __half* out;  // same layout as q
  int tokens;
  int q_heads;  // kv_heads (MHA) or 8 * kv_heads (GQA)
  int sequences;
  int table_stride;  // in pages
  PagedAttentionVariant variant = PagedAttentionVariant::kAuto;
};

// Sizing depends only on dimensions, mode and variant. The caller owns scratch
// and may reuse it on the same stream without clearing it between replays.
[[nodiscard]] std::size_t paged_attention_workspace_bytes(const PagedAttentionF16& args);

// Constant-time bound for kAuto over every batch of 1 to max_tokens packed
// tokens, FP16 or quantized. The exact size is not monotone in tokens.
[[nodiscard]] std::size_t paged_attention_max_workspace_bytes(int max_tokens, int q_heads,
                                                              int kv_heads, int table_stride);

// Causal attention scaled by 1/sqrt(128). Query i in a row of length n sees
// seq_lens[row] - n + i + 1 tokens. Offsets must be nondecreasing from 0 to
// tokens. A bad visible page or invalid row length produces NaNs on device.
// FP16 buffers and scratch must be 16-byte aligned. Output and scratch must
// be disjoint from one another and all inputs.
void launch_paged_attention_f16(const PagedAttentionF16& args, void* workspace,
                                std::size_t workspace_bytes, cudaStream_t stream);

}  // namespace baryte::kernels
