#include "kernels/moe/router_topk.h"

#include <limits>
#include <stdexcept>

#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

constexpr int kMmaN = 8;
constexpr int kTopK = 8;

__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned a2,
                                    unsigned a3, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(b0));
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// Pack K pairs in the MMA register layout. The slow path also covers odd
// strides and half-aligned slices without reading across row boundaries.
template <bool Packed>
__device__ __forceinline__ unsigned load_pair(const __half* row, int k, int hidden) {
  if constexpr (Packed) {
    return *reinterpret_cast<const unsigned*>(row + k);
  } else {
    const unsigned lo = k < hidden ? __half_as_ushort(row[k]) : 0;
    const unsigned hi = k + 1 < hidden ? __half_as_ushort(row[k + 1]) : 0;
    return lo | (hi << 16);
  }
}

// One warp reuses W[16,H] across one or more X[8,H] tiles. Keep the K
// accumulation order fixed across decode and prefill, then round once.
template <bool Packed, int Tiles>
__device__ __forceinline__ void project(const __half* w, const __half* const (&x)[Tiles],
                                        int hidden, float (&acc)[Tiles][4]) {
  const int pair = (threadIdx.x & 3) * 2;
  constexpr int kUnroll = Packed && Tiles == 1 ? 8 : 4;
#pragma unroll kUnroll
  for (int k = 0; k < hidden; k += 16) {
    const int i = k + pair;
    const unsigned a0 = load_pair<Packed>(w, i, hidden);
    const unsigned a1 = load_pair<Packed>(w + 8LL * hidden, i, hidden);
    const unsigned a2 = load_pair<Packed>(w, i + 8, hidden);
    const unsigned a3 = load_pair<Packed>(w + 8LL * hidden, i + 8, hidden);
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
      auto& d = acc[tile];
      const unsigned b0 = load_pair<Packed>(x[tile], i, hidden);
      const unsigned b1 = load_pair<Packed>(x[tile], i + 8, hidden);
      mma(d, a0, a1, a2, a3, b0, b1);
    }
  }
}

template <int Experts>
__device__ __forceinline__ void route_row(const float* scores, float* weights, int* ids,
                                          int* histogram, bool normalize) {
  constexpr int items = Experts / kWarpSize;
  const int lane = threadIdx.x & 31;
  float p[items];
  float peak = -CUDART_INF_F;
#pragma unroll
  for (int j = 0; j < items; ++j) {
    p[j] = scores[lane + j * kWarpSize];
    peak = max_propagate_nan(peak, p[j]);
  }
  peak = __shfl_sync(kFullWarpMask, warp_reduce_max_propagate_nan(peak), 0);
  if (!isfinite(peak)) {
    if (lane < kTopK) {
      weights[lane] = CUDART_NAN_F;
      ids[lane] = lane;
      atomicAdd(histogram + lane, 1);
    }
    return;
  }

  // Match the FP32 persistent softmax reduction tree used by PyTorch.
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < items; ++j) {
    p[j] = expf(p[j] - peak);
    sum += p[j];
  }
  sum = __shfl_sync(kFullWarpMask, warp_reduce_sum(sum), 0);
#pragma unroll
  for (int j = 0; j < items; ++j) {
    p[j] /= sum;
  }

  // Compare rounded probabilities, including zero from underflow. Iterate
  // groups backwards so the lowest nonempty group wins the tie.
  float selected = 0.f;
  int id = 0;
#pragma unroll
  for (int rank = 0; rank < kTopK; ++rank) {
    float best = p[0];
#pragma unroll
    for (int j = 1; j < items; ++j) {
      best = fmaxf(best, p[j]);
    }
#if __CUDA_ARCH__ >= 800
    // Nonnegative probabilities and the -1 sentinel have the same order
    // as their signed integer bits. Ada can reduce them in one instruction.
    best = __int_as_float(__reduce_max_sync(kFullWarpMask, __float_as_int(best)));
#else
    best = __shfl_sync(kFullWarpMask, warp_reduce_max_fmax(best), 0);
#endif
    int winner = -1;
#pragma unroll
    for (int j = items - 1; j >= 0; --j) {
      const unsigned mask = __ballot_sync(kFullWarpMask, p[j] == best);
      if (mask) winner = j * kWarpSize + __ffs(mask) - 1;
    }
    if (lane == rank) {
      selected = best;
      id = winner;
    }
#pragma unroll
    for (int j = 0; j < items; ++j) {
      if (lane + j * kWarpSize == winner) p[j] = -1.f;
    }
  }
  if (normalize) {
    // torch.sum reduces the contiguous eight slots in adjacent pairs.
    float mass = selected;
#pragma unroll
    for (int offset = 1; offset < kTopK; offset *= 2) {
      mass += __shfl_xor_sync(kFullWarpMask, mass, offset);
    }
    if (lane < kTopK) selected /= mass;
  }
  if (lane < kTopK) {
    weights[lane] = selected;
    ids[lane] = id;
    atomicAdd(histogram + id, 1);
  }
}

// The single-token path broadcasts one cached activation across the
// MMA columns. Warps advance their 16 weight rows independently.
template <int Experts>
__device__ __forceinline__ void project_gemv(const __half* w, const __half* x, float (&d)[4]) {
  __shared__ uint4 input[256];
  __shared__ uint4 stage[Experts][8];
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int col = tid % 8;
  for (int i = tid; i < 256; i += Experts * 2) input[i] = reinterpret_cast<const uint4*>(x)[i];

  constexpr int ahead = 3;
  uint4 reg[ahead][4];
  const int row = warp * 16 + lane / 8;
  const auto* src = reinterpret_cast<const uint4*>(w) + row * 256 + col;
  auto prefetch = [&](int step, int slot) {
#pragma unroll
    for (int i = 0; i < 4; ++i) reg[slot][i] = src[step * 8 + 4 * i * 256];
  };
#pragma unroll
  for (int s = 0; s < ahead; ++s) prefetch(s, s);
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const int slot = k % ahead;
    if (k != 0) __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = row + 4 * i;
      stage[r][col ^ (r & 7)] = reg[slot][i];
    }
    if (k + ahead < 32) prefetch(k + ahead, slot);
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned a0, a1, a2, a3;
      const auto aw = __cvta_generic_to_shared(
          &stage[warp * 16 + lane % 16][(2 * j + lane / 16) ^ col]);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(unsigned(aw)) : "memory");
      const auto* b = reinterpret_cast<const unsigned*>(input) + k * 32 + j * 8 + (lane & 3);
      mma(d, a0, a1, a2, a3, b[0], b[4]);
    }
  }
}

// Stage K in groups of 64 FP16 values. Each warp reads four rows at a time,
// swizzling 16-byte chunks so the eight LDSM rows use distinct banks.
template <int Experts, int Tiles>
__device__ __forceinline__ void project_vector(const __half* w, const __half* x, int first,
                                               int tokens, float (&acc)[Tiles][4]) {
  constexpr int rows = Experts + Tiles * kMmaN;
  constexpr int threads = Experts * 2;
  constexpr int loads = (rows * 8 + threads - 1) / threads;
  constexpr int ahead = Tiles == 1 ? 3 : 2;
  __shared__ uint4 stage[rows][8];
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int col = tid & 7;
  const int row = tid / 8;
  const uint4* src[loads];
#pragma unroll
  for (int i = 0; i < loads; ++i) {
    const int r = row + i * (threads / 8);
    const int token = min(first + r - Experts, tokens - 1);
    const auto* base = r < Experts ? w + r * 2048 : x + 2048LL * token;
    src[i] = reinterpret_cast<const uint4*>(base) + col;
  }
  uint4 reg[ahead][loads];
  auto prefetch = [&](int step, int slot) {
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      if (row + i * (threads / 8) < rows) reg[slot][i] = src[i][step * 8];
    }
  };
#pragma unroll
  for (int s = 0; s < ahead; ++s) prefetch(s, s);
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const int slot = k % ahead;
    if (k != 0) __syncthreads();
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      const int r = row + i * (threads / 8);
      if (r < rows) stage[r][col ^ (r & 7)] = reg[slot][i];
    }
    if (k + ahead < 32) prefetch(k + ahead, slot);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned a0, a1, a2, a3;
      const auto aw = __cvta_generic_to_shared(
          &stage[warp * 16 + lane % 16][(2 * j + lane / 16) ^ col]);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(unsigned(aw)) : "memory");
#pragma unroll
      for (int t = 0; t < Tiles; ++t) {
        unsigned b0, b1;
        // All lanes supply a valid address on SM75, including the upper half warp.
        const auto ax = __cvta_generic_to_shared(
            &stage[Experts + t * 8 + col][(2 * j + (lane / 8) % 2) ^ col]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b0), "=r"(b1) : "r"(unsigned(ax)) : "memory");
        mma(acc[t], a0, a1, a2, a3, b0, b1);
      }
    }
  }
}

enum class Projection { Scalar, Pairs, Vector, Gemv };

template <int Experts, Projection Mode, int Tiles = 1>
__global__ void moe_router_topk(const __half* x, const __half* w, float* weights, int* ids,
                                int* counts, int tokens, int hidden, bool normalize) {
  constexpr bool gemv = Mode == Projection::Gemv;
  constexpr int kTokens = gemv ? 1 : Tiles * kMmaN;
  // Padding maps the four token pairs of an MMA store to distinct banks.
  __shared__ float scores[kTokens][Experts + 4];
  __shared__ int histogram[Experts];
  const int tid = threadIdx.x;
  const int warp = tid / kWarpSize;
  const int group = (tid & 31) / 4;
  const int expert = warp * 16 + group;
  const int first = blockIdx.x * kTokens;
  float d[Tiles][4]{};
  if constexpr (gemv) {
    project_gemv<Experts>(w, x, d[0]);
  } else if constexpr (Mode == Projection::Vector) {
    project_vector<Experts, Tiles>(w, x, first, tokens, d);
  } else {
    const __half* xr[Tiles];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
      const int token = min(first + tile * kMmaN + group, tokens - 1);
      xr[tile] = x + static_cast<std::size_t>(token) * hidden;
    }
    const auto* wr = w + static_cast<std::size_t>(expert) * hidden;
    project<Mode == Projection::Pairs>(wr, xr, hidden, d);
  }
  if constexpr (gemv) {
    if ((tid & 3) == 0) {
      scores[0][expert] = __half2float(__float2half_rn(d[0][0]));
      scores[0][expert + 8] = __half2float(__float2half_rn(d[0][2]));
    }
  } else {
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int row = tile * kMmaN + 2 * (tid & 3) + j % 2;
        scores[row][expert + (j / 2) * 8] = __half2float(__float2half_rn(d[tile][j]));
      }
    }
  }
  if (tid < Experts) histogram[tid] = 0;
  __syncthreads();

  for (int row = warp; row < kTokens && first + row < tokens; row += Experts / 16) {
    const int out = (first + row) * kTopK;
    route_row<Experts>(scores[row], weights + out, ids + out, histogram, normalize);
  }
  __syncthreads();
  if (tid < Experts) {
    if (gridDim.x == 1) {
      counts[tid] = histogram[tid];  // Also replace every zero bin on replay.
    } else if (histogram[tid]) {
      atomicAdd(counts + tid, histogram[tid]);
    }
  }
}

template <int Experts>
void launch(const __half* x, const __half* w, float* weights, int* ids, int* counts,
            int tokens, int hidden, bool normalize, cudaStream_t stream) {
  const int blocks = (tokens + kMmaN - 1) / kMmaN;
  constexpr int threads = (Experts / 16) * kWarpSize;
  auto run = [&]<Projection Mode, int Tiles = 1>() {
    const int grid = (blocks + Tiles - 1) / Tiles;
    moe_router_topk<Experts, Mode, Tiles><<<grid, threads, 0, stream>>>(
        x, w, weights, ids, counts, tokens, hidden, normalize);
  };
  if (hidden == 2048 && is_aligned(x, 16) && is_aligned(w, 16)) {
    if (tokens == 1) {
      run.template operator()<Projection::Gemv>();
    } else if (tokens >= 1024) {
      run.template operator()<Projection::Vector, 4>();
    } else if (tokens >= 512) {
      run.template operator()<Projection::Vector, 2>();
    } else {
      run.template operator()<Projection::Vector>();
    }
  } else if (hidden % 16 == 0 && is_aligned(x, 4) && is_aligned(w, 4)) {
    if (tokens >= 512) {
      run.template operator()<Projection::Pairs, Experts / 32>();
    } else {
      run.template operator()<Projection::Pairs>();
    }
  } else {
    run.template operator()<Projection::Scalar>();
  }
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace

void launch_moe_router_topk_f16(const __half* x, const __half* w, float* weights, int* ids,
                                int* counts, std::int64_t tokens, std::int64_t hidden,
                                std::int64_t experts, bool normalize, cudaStream_t stream) {
  // Construct diagnostics only on failure. The success path is allocation-free.
  constexpr auto limit = (std::numeric_limits<int>::max)();
  if (experts != 64 && experts != 128)
    throw std::invalid_argument("moe_router_topk requires 64 or 128 experts");
  if (tokens < 0 || tokens > limit / kTopK || hidden <= 0 || hidden > limit - 15)
    throw std::invalid_argument("moe_router_topk invalid token count or hidden size");
  if (!counts || (tokens && (!x || !w || !weights || !ids)))
    throw std::invalid_argument("moe_router_topk null buffer");

  // Empty calls clear counts. One-CTA calls overwrite the full histogram.
  if (!tokens || tokens > kMmaN) {
    BARYTE_CUDA_CHECK(cudaMemsetAsync(counts, 0, experts * sizeof(int), stream));
  }
  if (!tokens) return;
  if (experts == 64) {
    launch<64>(x, w, weights, ids, counts, static_cast<int>(tokens), static_cast<int>(hidden),
               normalize, stream);
  } else {
    launch<128>(x, w, weights, ids, counts, static_cast<int>(tokens), static_cast<int>(hidden),
                normalize, stream);
  }
}

}  // namespace baryte::kernels
