#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/moe/align_plan.h"

namespace baryte::kernels {

enum class MoeDownReduceMode : int {
  kAtomic = 0,         // Fast FP32 atomicAdd scatter-reduce via [T, H] accumulator
  kDeterministic = 1,  // Deterministic two-pass segmented gather-reduce via [T, 8, H] buffer
};

// Required 16-byte-aligned device workspace bytes for the selected reduction mode.
// Returns 0 when tokens == 0.
[[nodiscard]] std::size_t moe_down_scatter_workspace_bytes(std::int64_t tokens,
                                                           std::int64_t hidden,
                                                           MoeDownReduceMode mode);

// Contiguous, disjoint device buffers. x[8*T, I] is Stage 3's grouped FP16
// activation, topk_weights[T, 8] is Stage 1's FP32 routing weights, and
// gather[8*T], queue[moe_tile_capacity(T, E)] and total[1] are Stage 2's
// outputs for the same batch.
// Stacked non-interleaved baryte_w4a16_v1 down_proj weights:
//   N = ceil(H / 64), G = ceil(I / 128),
//   qweight[E, N, 8*G, 128], scales[E, N, G, 64] (both 16 B aligned),
//   optional zeros[E, N, G, 8] (nullptr selects W4A16_SYM).
// workspace must be 16 B aligned with >= moe_down_scatter_workspace_bytes(T, H, mode)
// bytes when T > 0. Writes out[T, H] in FP16. A nonpositive or over-capacity
// live count leaves out untouched.
struct MoeDownScatter {
  const __half* x;
  const std::uint32_t* qweight;
  const __half* scales;
  const std::uint32_t* zeros;
  const float* topk_weights;
  const std::int32_t* gather;
  const TileDesc* queue;
  const std::int32_t* total;
  __half* out;
  void* workspace;
  std::size_t workspace_bytes;
  std::int64_t tokens, experts, hidden, intermediate;
  MoeDownReduceMode mode{MoeDownReduceMode::kAtomic};
};

void launch_moe_w4a16_down_scatter(const MoeDownScatter& args, cudaStream_t stream);

}  // namespace baryte::kernels
