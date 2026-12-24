#include "kernels/linear/output_projection.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <type_traits>

#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

// The grid has one block per SM, which works through its share of the vocabulary without a pause. A warp
// multiplies 16 or 32 rows of the weight with all tokens of the batch.
//
// The weight goes from global memory straight into the registers the Tensor Cores read, since no other warp
// needs it. In every span of 32 K values, lane (g, q) holds K = 8q..8q+7 of row g. The tokens are the other
// operand. All warps share them, so they are staged in shared memory, as fragments in the same order of K.
//
// Work proceeds in chunks of a few spans. While a warp computes one it loads the next, also across the border
// to its next rows. DRAM only reaches full speed if an SM reads from few rows at a time, here 8 x 16, and
// fetches neighbouring bytes of each together. Beyond 64 tokens the Tensor Cores are the limit, and taller
// tiles then use each token fragment twice as often.
constexpr int kWarps = 8;
constexpr int kSpan = 32;
constexpr int kMaxTokens = 128;

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma(float (&d)[4], const uint4& a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned b) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(b));
}
#endif

// 16 tokens times all rows of the warp, over the first or second half of a span.
template <int Slices>
__device__ __forceinline__ void multiply(float (&acc)[Slices][4], const uint4& tokens,
                                         const uint4 (&w)[Slices], int half) {
#if __CUDA_ARCH__ >= 800
#pragma unroll
  for (int i = 0; i < Slices; ++i)
    mma(acc[i], tokens, half ? w[i].z : w[i].x, half ? w[i].w : w[i].y);
#else
#pragma unroll
  for (int i = 0; i < Slices; ++i) mma(acc[i], tokens.x, tokens.y, half ? w[i].z : w[i].x);
#pragma unroll
  for (int i = 0; i < Slices; ++i) mma(acc[i], tokens.z, tokens.w, half ? w[i].w : w[i].y);
#endif
}

template <bool EvictFirst>
__device__ __forceinline__ uint4 load_weight(const uint4* p) {
  uint4 v;
  if constexpr (EvictFirst)
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  else
    v = *p;
  return v;
}

// Tiles of 16 tokens. `aligned` says that whole vectors of logits can be written.
template <int Tiles, bool EvictFirst>
__global__ void __launch_bounds__(kWarps * kWarpSize, 1)
    output_projection_kernel(const __half* x, const __half* weight, __half* out, int m, int n, int k,
                             bool aligned) {
  constexpr int Rows = Tiles > 4 ? 32 : 16, Slices = Rows / 8;  // of one warp, in slices of 8
  constexpr int Spans = Tiles > 4 ? 2 : 4, Phases = Spans * Tiles * 2;
  constexpr int Units = Spans * Tiles;  // of tokens to stage per chunk, each 16 tokens by one span
  constexpr int Beats = (Units + kWarps - 1) / kWarps;
  using Line = std::conditional_t<Slices == 4, uint4, uint2>;
  __shared__ uint4 tokens[2][Spans][Tiles][2][kWarpSize];
  __shared__ __align__(16) __half2 lines[kWarps][8][4 * Slices];

  const int lane = threadIdx.x % kWarpSize, warp = threadIdx.x / kWarpSize, g = lane / 4, q = lane % 4;
  const int block = blockIdx.x, blocks = gridDim.x, chunks = k / (Spans * kSpan);  // an even number

  // Blocks take turns of `Rows` rows per warp. What is left after the last full turn is split evenly.
  const int groups = (n + Rows - 1) / Rows, turns = groups / (blocks * kWarps);
  struct Share {
    int first, count;  // groups of `Rows` rows, one for each warp
  };
  const auto share = [&](int turn) -> Share {
    const int start = turns * blocks * kWarps, rest = groups - start;
    if (turn < turns) return {(turn * blocks + block) * kWarps, kWarps};
    const int from = rest * block / blocks, to = rest * (block + 1) / blocks;
    return {start + from, turn == turns ? to - from : 0};
  };
  Share now = share(0);
  if (!now.count) return;

  const auto row_of = [&](Share rows) { return (rows.first + warp) * Rows + g; };
  const auto source = [&](int row, int chunk) {
    return reinterpret_cast<const uint4*>(weight + std::int64_t(row) * k + chunk * Spans * kSpan) + q;
  };
  uint4 w[2][Spans][Slices];
  const auto load_rows = [&](uint4 (&to)[Spans][Slices], int slice, int row, const uint4* from) {
    if (row + 8 * slice >= n) return;
    from += slice * k;  // eight rows of k halves are k vectors
#pragma unroll
    for (int s = 0; s < Spans; ++s) to[s][slice] = load_weight<EvictFirst>(from + 4 * s);
  };

  // A warp has one unit of tokens on its way at a time. A fragment pairs up tokens g and g + 8.
  uint4 unit[2];
  const auto load_tokens = [&](int beat, int chunk) {
    const int u = warp + beat * kWarps, token = u % Tiles * 16 + g;
    if (u >= Units) return;
    const auto* from = reinterpret_cast<const uint4*>(x + std::int64_t(token) * k) +
                       (chunk * Spans + u / Tiles) * 4 + q;
    if (token < m) unit[0] = *from;
    if (token + 8 < m) unit[1] = from[k];
  };
  const auto stage_tokens = [&](int beat, int buffer) {
    const int u = warp + beat * kWarps;
    if (u >= Units) return;
    const uint4 a = unit[0], b = unit[1];
    auto& to = tokens[buffer][u / Tiles][u % Tiles];
    to[0][lane] = make_uint4(a.x, b.x, a.y, b.y);
    to[1][lane] = make_uint4(a.z, b.z, a.w, b.w);
  };

  float acc[Tiles][Slices][4];
#pragma unroll
  for (int i = 0; i < Tiles * Slices * 4; ++i) acc[i / 4 / Slices][i / 4 % Slices][i % 4] = 0.0f;
#pragma unroll
  for (int i = 0; i < Slices; ++i) load_rows(w[0], i, row_of(now), source(row_of(now), 0));
#pragma unroll
  for (int beat = 0; beat < Beats; ++beat) {
    load_tokens(beat, 0);
    stage_tokens(beat, 0);
  }
  load_tokens(0, 1);

  for (int turn = 0; now.count; ++turn) {
    const Share next = share(turn + 1);
    const bool busy = warp < now.count;
    for (int pair = 0; pair < chunks; pair += 2) {
#pragma unroll
      for (int buffer = 0; buffer < 2; ++buffer) {
        const int chunk = pair + buffer;
        // All warps have staged the tokens of this chunk and are done with those of the last one.
        __syncthreads();
        const auto pass_tokens = [&](int beat) {
          if (chunk + 1 < chunks || next.count) stage_tokens(beat, 1 - buffer);
          const bool same = beat + 1 < Beats;
          const int ahead = chunk + (same ? 1 : 2);
          if (ahead < chunks || next.count)
            load_tokens(same ? beat + 1 : 0, ahead < chunks ? ahead : ahead - chunks);
        };
        if (!busy) {
#pragma unroll
          for (int beat = 0; beat < Beats; ++beat) pass_tokens(beat);
          continue;
        }
        const bool stay = chunk + 1 < chunks, more = stay || warp < next.count;
        const int row = row_of(stay ? now : next);
        const uint4* from = source(row, stay ? chunk + 1 : 0);
#pragma unroll
        for (int phase = 0; phase < Phases; ++phase) {
          const int s = phase / 2 / Tiles, t = phase / 2 % Tiles, half = phase % 2;
          multiply(acc[t], tokens[buffer][s][t][half][lane], w[buffer][s], half);
          // The loads for the next chunk are spread evenly over this one, or they would all queue up at once
          // and starve the Tensor Cores. The barriers keep the compiler from moving them together again.
          if (phase % (Phases / Beats) == 0) pass_tokens(phase / (Phases / Beats));
          if (phase % (Phases / Slices) == 0 && more) {
            __syncwarp();
            load_rows(w[1 - buffer], phase / (Phases / Slices), row, from);
            __syncwarp();
          }
        }
      }
    }
    // Eight tokens at a time turn around in shared memory, so that a lane writes neighbouring logits.
#pragma unroll
    for (int i = 0; busy && i < 2 * Tiles; ++i) {
      auto& mine = lines[warp];
      const int token = i * 8 + g, first = (now.first + warp) * Rows + 2 * Slices * q;
      __syncwarp();
#pragma unroll
      for (int j = 0; j < Slices; ++j) {
        float* d = acc[i / 2][j] + i % 2 * 2;
        mine[g][4 * j + q] = __float22half2_rn(make_float2(d[0], d[1]));
        d[0] = d[1] = 0.0f;
      }
      __syncwarp();
      if (token >= m) continue;
      __half* to = out + std::int64_t(token) * n + first;
      const auto* line = reinterpret_cast<const Line*>(mine[g]) + q;
      if (aligned) {
        if (first < n) *reinterpret_cast<Line*>(to) = *line;
      } else {
#pragma unroll
        for (int j = 0; j < 2 * Slices; ++j)
          if (first + j < n) to[j] = reinterpret_cast<const __half*>(line)[j];
      }
    }
    now = next;
  }
}

template <int Tiles>
void launch(const __half* x, const __half* weight, __half* out, int m, int n, int k, bool aligned,
            bool evict_first, int blocks, cudaStream_t stream) {
  constexpr int threads = kWarps * kWarpSize;
  if (evict_first)
    output_projection_kernel<Tiles, true><<<blocks, threads, 0, stream>>>(x, weight, out, m, n, k, aligned);
  else
    output_projection_kernel<Tiles, false><<<blocks, threads, 0, stream>>>(x, weight, out, m, n, k, aligned);
}

// By sixteens of tokens. Two tiles would be slower than three.
constexpr decltype(&launch<1>) kLaunch[] = {launch<1>, launch<3>, launch<3>, launch<4>,
                                            launch<5>, launch<6>, launch<7>, launch<8>};

}  // namespace

void launch_output_projection_f16(const __half* x, const __half* weight, __half* out, std::int64_t m,
                                  std::int64_t n, std::int64_t k, cudaStream_t stream) {
  if (m < 0 || n < 0 || n > INT_MAX / 2 || k <= 0 || k > INT_MAX / 8 || k % kOutputProjectionK)
    throw std::invalid_argument("Invalid output projection dimensions");
  if (!m || !n) return;
  if (!x || !weight || !out || !is_aligned(x, 16) || !is_aligned(weight, 16))
    throw std::invalid_argument("The output projection needs 16-byte aligned inputs");
  int device = 0, major = 0, sms = 0, l2 = 0;
  BARYTE_CUDA_CHECK(cudaGetDevice(&device));
  BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
  const int blocks = static_cast<int>((std::min)(std::int64_t(sms), (n + 15) / 16));
  const bool aligned = n % 8 == 0 && is_aligned(out, 16);
  for (std::int64_t first = 0; first < m; first += kMaxTokens) {
    const int tokens = static_cast<int>((std::min)(m - first, std::int64_t(kMaxTokens)));
    // Logits that are written back during the reads cost two to four times their size in bandwidth. If they
    // fit in the L2 cache, they stay there when the weight is evicted first. On SM 8.9 loading it that way is
    // slower by itself, which only pays for more than a few MB of logits.
    const std::int64_t bytes = tokens * n * std::int64_t(sizeof(__half));
    const bool evict_first = bytes < l2 / 3 * 2 && (major < 8 || bytes > l2 / 6);
    kLaunch[(tokens - 1) / 16](x + first * k, weight, out + first * n, tokens, static_cast<int>(n),
                               static_cast<int>(k), aligned, evict_first, blocks, stream);
    BARYTE_CUDA_CHECK_LAST();
  }
}

}  // namespace baryte::kernels
