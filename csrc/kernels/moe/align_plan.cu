#include "kernels/moe/align_plan.h"

#include <limits>
#include <stdexcept>

#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

constexpr int kTopK = 8;

// Each warp owns a contiguous run of assignments. Its cursor starts after
// all earlier warps' contributions to the same expert. Only the first lane
// in each matching group advances it, in increasing assignment order.
__device__ void scatter_run(const int* ids, unsigned size, unsigned begin, unsigned end,
                            int* cursor, int* gather) {
  const int lane = threadIdx.x % kWarpSize;
  for (unsigned i = begin + lane; i < end; i += kWarpSize) {
    const int expert = i < size ? ids[i] : -1;
    const unsigned peers = __match_any_sync(kFullWarpMask, expert);
    const int leader = __ffs(peers) - 1;
    int base = 0;
    if (lane == leader && expert >= 0) {
      base = cursor[expert];
      cursor[expert] = base + __popc(peers);
    }
    base = __shfl_sync(kFullWarpMask, base, leader);
    if (i < size) gather[base + __popc(peers & ((1u << lane) - 1))] = i;
    __syncwarp();  // The next group for this expert may have a different leader.
  }
}

template <int Experts, int Warps>
__global__ void moe_align_plan(const int* ids, const int* counts, int* offsets, int* gather,
                               TileDesc* queue, int* total, unsigned size, int capacity) {
  constexpr int groups = Experts / kWarpSize;
  constexpr int threads = Warps * kWarpSize;
  static_assert(threads >= Experts);
  __shared__ int cursor[Warps][Experts];
  __shared__ int2 sums[groups];
  __shared__ int starts[Experts], full_end[Experts];
  __shared__ unsigned tails[groups][kMoeTileRows + 1];
  const int tid = threadIdx.x;
  const int warp = tid / kWarpSize;
  const int lane = tid % kWarpSize;

  // Split on warp boundaries, including the final partially valid warp.
  const unsigned chunks = (size + kWarpSize - 1) / kWarpSize;
  const unsigned begin = (chunks * warp / Warps) * kWarpSize;
  const unsigned end = (chunks * (warp + 1) / Warps) * kWarpSize;
  const int count = tid < Experts ? counts[tid] : 0;
  for (int e = lane; e < Experts; e += kWarpSize) cursor[warp][e] = 0;
  __syncwarp();
  bool invalid = false;
  for (unsigned i = begin + lane; i < end && i < size; i += kWarpSize) {
    const int e = ids[i];
    if (static_cast<unsigned>(e) < Experts)
      atomicAdd(&cursor[warp][e], 1);
    else
      invalid = true;
  }
  __syncthreads();

  // Check the histogram before using any caller-provided value as an
  // address or in a prefix sum. No host readback, even on failure.
  if (tid < Experts) {
    int observed = 0;
#pragma unroll
    for (int w = 0; w < Warps; ++w) observed += cursor[w][tid];
    invalid |= observed != count;
  }
  if (__syncthreads_or(invalid)) {
    if (tid == 0) *total = -1;
    if (tid < Experts) offsets[tid] = 0;
    if (tid == 0) offsets[Experts] = 0;
    for (unsigned i = tid; i < size; i += threads) gather[i] = -1;
    for (int i = tid; i < capacity; i += threads) queue[i] = {};
    return;
  }

  // Scan assignments and full M tiles together. At most one tail per
  // expert remains. A ballot per length gives the experts with >= L rows
  // left, enough to rank every tail without sorting the whole queue.
  int rows = count;
  int full = count / kMoeTileRows;
  const int tail = count % kMoeTileRows;
  if (tid < Experts) {
#pragma unroll
    for (int d = 1; d < kWarpSize; d *= 2) {
      const int r = __shfl_up_sync(kFullWarpMask, rows, d);
      const int f = __shfl_up_sync(kFullWarpMask, full, d);
      if (lane >= d) {
        rows += r;
        full += f;
      }
    }
    if (lane == kWarpSize - 1) sums[warp] = make_int2(rows, full);
#pragma unroll
    for (int len = 1; len <= kMoeTileRows; ++len) {
      const unsigned mask = __ballot_sync(kFullWarpMask, tail >= len);
      if (lane == len) tails[warp][len] = mask;
    }
  }
  __syncthreads();

  int num_full = 0, num_tails = 0;
#pragma unroll
  for (int g = 0; g < groups; ++g) {
    if (g < warp) {
      rows += sums[g].x;
      full += sums[g].y;
    }
    num_full += sums[g].y;
    num_tails += __popc(tails[g][1]);
  }
  if (tid < Experts) {
    int start = rows - count;
    offsets[tid] = starts[tid] = start;
    full_end[tid] = full;
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
      const int n = cursor[w][tid];
      cursor[w][tid] = start;
      start += n;
    }
    if (tail) {
      int rank = 0;
#pragma unroll
      for (int g = 0; g < groups; ++g) {
        // Count longer tails, plus equal lengths at lower expert IDs.
        const unsigned earlier = g < warp ? ~0u : (g == warp ? (1u << lane) - 1 : 0u);
        rank += __popc(tails[g][tail + 1] | (tails[g][tail] & earlier));
      }
      queue[num_full + rank] = {tid, rows - tail, tail};
    }
  }
  const int live = num_full + num_tails;
  if (tid == 0) {
    offsets[Experts] = size;
    *total = live;
  }
  for (int i = live + tid; i < capacity; i += threads) queue[i] = {};
  __syncthreads();

  // Distribute even a completely collapsed expert across the whole CTA.
  // upper_bound skips empty experts and those with only a tail.
  for (int i = tid; i < num_full; i += threads) {
    int e = 0;
#pragma unroll
    for (int step = Experts / 2; step; step /= 2) {
      if (full_end[e + step - 1] <= i) e += step;
    }
    const int first = e == 0 ? 0 : full_end[e - 1];
    queue[i] = {e, starts[e] + (i - first) * kMoeTileRows, kMoeTileRows};
  }
  scatter_run(ids, size, begin, end, cursor[warp], gather);
}

template <int Experts>
void launch(const int* ids, const int* counts, int* offsets, int* gather, TileDesc* queue,
            int* total, int size, int capacity, cudaStream_t stream) {
  if (size <= 512) {
    moe_align_plan<Experts, 4><<<1, 128, 0, stream>>>(
        ids, counts, offsets, gather, queue, total, size, capacity);
  } else {
    moe_align_plan<Experts, 16><<<1, 512, 0, stream>>>(
        ids, counts, offsets, gather, queue, total, size, capacity);
  }
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace

int moe_tile_capacity(std::int64_t tokens, std::int64_t experts) {
  if (experts != 64 && experts != 128)
    throw std::invalid_argument("moe_align_plan requires 64 or 128 experts");
  if (tokens < 0 || tokens > (std::numeric_limits<int>::max)() / kTopK)
    throw std::invalid_argument("moe_align_plan invalid token count");
  // Each expert's first tile costs one assignment. Each additional tile
  // needs another kMoeTileRows assignments in the same bucket.
  const auto size = tokens * kTopK;
  return static_cast<int>(size <= experts ? size : experts + (size - experts) / kMoeTileRows);
}

void launch_moe_align_plan(const int* ids, const int* counts, int* offsets, int* gather,
                           TileDesc* queue, int* total, std::int64_t tokens,
                           std::int64_t experts, cudaStream_t stream) {
  const int capacity = moe_tile_capacity(tokens, experts);
  if (!counts || !offsets || !total || (tokens && (!ids || !gather || !queue)))
    throw std::invalid_argument("moe_align_plan null buffer");
  const int size = static_cast<int>(tokens * kTopK);
  if (experts == 64)
    launch<64>(ids, counts, offsets, gather, queue, total, size, capacity, stream);
  else
    launch<128>(ids, counts, offsets, gather, queue, total, size, capacity, stream);
}

}  // namespace baryte::kernels
