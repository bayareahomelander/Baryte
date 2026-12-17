#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

inline constexpr int kMoeTileRows = 16;

// One M tile, reusable across output-column tiles and projections. The rows
// index the grouped gather array, starting at an absolute (unpadded) offset.
struct TileDesc {
  std::int32_t expert_id;
  std::int32_t gather_begin;
  std::int32_t m_tile_len;
};
static_assert(sizeof(TileDesc) == 3 * sizeof(std::int32_t));

// Maximum number of descriptors across all possible top-8 histograms.
[[nodiscard]] int moe_tile_capacity(std::int64_t num_tokens, std::int64_t num_experts);

// Contiguous, disjoint device buffers, E = 64 or 128. Inputs are D3.1 IDs
// [T,8] and counts [E]. Repeated IDs within a token are also supported.
//   expert_offsets[E+1]   exclusive starts with terminal offset 8*T
//   gather_indices[8*T]   stable by expert, values 8*token + routing slot
//   queue[moe_tile_capacity(T,E)]   longest first, ties by expert then row
//   total_tiles[1]        length of the live queue (unused entries are zero)
// Invalid IDs or inconsistent counts produce total_tiles = -1, zero offsets
// and queue, and -1 indices. One asynchronous launch, even for T = 0.
void launch_moe_align_plan(const std::int32_t* topk_ids, const std::int32_t* expert_counts,
                           std::int32_t* expert_offsets, std::int32_t* gather_indices,
                           TileDesc* queue, std::int32_t* total_tiles, std::int64_t num_tokens,
                           std::int64_t num_experts, cudaStream_t stream);

}  // namespace baryte::kernels
