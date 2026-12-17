#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/moe/align_plan.h"

namespace baryte::kernels {

// Contiguous, disjoint device buffers. x[T,H] and D3.2's gather[8*T],
// queue[moe_tile_capacity(T,E)] and total[1] must belong to the same batch.
// Stacked block-8 interleaved baryte_w4a16_v1 weights, N = ceil(I/32),
// G = ceil(H/128). Pad the final gate and up blocks separately for I % 8.
// qweight[E,N,8*G,128], scales[E,N,G,64] (both 16 B aligned), optional
// zeros[E,N,G,8] (nullptr selects W4A16_SYM). No bias or routing weights.
// Writes out[8*T,I] in grouped order. A nonpositive live count leaves out
// untouched. Consumers must also honor an invalid plan on the device.
struct MoeGateUp {
  const __half* x;
  const std::uint32_t* qweight;
  const __half* scales;
  const std::uint32_t* zeros;
  const std::int32_t* gather;
  const TileDesc* queue;
  const std::int32_t* total;
  __half* out;
  std::int64_t tokens, experts, hidden, intermediate;
};

void launch_moe_w4a16_gate_up_swiglu(const MoeGateUp& args, cudaStream_t stream);

}  // namespace baryte::kernels
