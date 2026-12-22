#pragma once

#include <cstddef>
#include <cstdint>

#include "kernels/elementwise/fused_norm.h"

namespace baryte::kernels {

// One physical page holds 16 tokens. Each head has a contiguous record:
// K codes, V codes, K parameters, V parameters. Each plane of codes is
// [16, 128] in groups of eight channels. Within a group, even channels
// occupy the low half of the word, odd channels the high half (little
// endian, increasing channel order within each half).
enum class KVFormat { kInt8, kInt4, kKivi };

__host__ __device__ constexpr int kv_record_bytes(KVFormat f) {
  return f == KVFormat::kInt8 ? 4224 : f == KVFormat::kInt4 ? 2176 :
         f == KVFormat::kKivi ? 2624 : 0;
}

// Asymmetric affine reconstruction: half_fma(unsigned_code, step, minimum).
// Per-token parameters are 16 (step, minimum) half pairs. Kivi K instead
// stores 128 half steps followed by 128 minima over a completed page.
// The caller owns both buffers. On a fork, copy the row's recent ring and
// detach any writable partial record. Complete physical records are immutable.
struct QuantizedKV {
  std::uint8_t* records;  // [blocks, kv_heads, kv_record_bytes(format)]
  __half* recent;         // [rings, 2, ring_pages, 16, kv_heads, 128]
  int blocks;
  int kv_heads;
  KVFormat format;
  int window;      // minimum recent tokens, multiple of 16
  int ring_pages;  // zero disables the ring for per-token formats
  int rings = 0;   // allocated rings, zero for one per batch row
};

// Same packed causal suffix contract as FP16 paged attention. Every query
// sees its own window, rounded out to whole pages. Keep window/16 + 1
// pages for decode and ceil((max_chunk - 1)/16) more for chunked prefill.
// A zero-window Kivi still needs a ring to assemble the unfinished page.
// Without ring_rows, reorder rings with batch rows. All buffers are contiguous
// and disjoint, cache and Q/O 16-byte aligned. No pointer ownership or host
// length reads.
struct QuantizedBatch {
  QuantizedKV cache;
  const std::int32_t* block_tables;
  const std::int32_t* seq_lens;
  const std::int32_t* cu_seqlens_q;  // nullable for decode
  int tokens;
  int q_heads;
  int sequences;
  int table_stride;
  // Optional [sequences] ring index of each row, distinct and below rings. Rings
  // then stay with their sequence while rows are reordered, added or dropped.
  const std::int32_t* ring_rows = nullptr;
};

struct QuantizedScatter {
  QuantizedBatch batch;
  const __half* qkv;  // [tokens, q_heads + 2*kv_heads, 128]
  const __half* q_weight;
  const __half* k_weight;
  const std::int64_t* positions;  // RoPE indices, independent of logical slots
  RopeTablesView tables;
  __half* q_out;
  float eps;
  bool per_head;
};

// Appends the packed suffix. Each writable page must have a unique owner.
// Invalid row/page/ring, insufficient ring space or invalid position poisons Q.
// Discard an invalid append before reusing that row.
void launch_quantized_scatter(const QuantizedScatter& args, cudaStream_t stream);

[[nodiscard]] std::size_t quantized_attention_workspace_bytes(const QuantizedBatch& batch);

void launch_quantized_attention(const QuantizedBatch& batch, const __half* q, __half* out,
                                void* workspace, std::size_t bytes, cudaStream_t stream);

}  // namespace baryte::kernels
