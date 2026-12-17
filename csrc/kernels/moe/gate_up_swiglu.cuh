#pragma once

// Private implementation shared with the controlled ablations in bench_moe_gate_up.
#include "kernels/moe/gate_up_swiglu.h"

#include <climits>
#include <stdexcept>

#include "core/cuda_check.h"
#include "kernels/w4a16/w4a16_dequant.cuh"
#include "kernels/w4a16/w4a16_layout.h"

namespace baryte::kernels::gate_up {

static_assert(kMoeTileRows == 16 && kW4A16TileN == 64 && kW4A16TileK == 16 &&
              kW4A16GroupSize == 128 && kW4A16GateUpInterleaveBlock == 8);

struct Params {
  const __half* x;
  const uint4* weights;
  const uint4* scales;
  const unsigned* zeros;
  const int* gather;
  const TileDesc* queue;
  const int* total;
  __half* out;
  float2* scratch;  // benchmark-only unfused projection
  int rows, experts, hidden, width, groups, capacity;
  unsigned tiles_n, reciprocal;
};

struct Weights {
  const uint4* q;
  const uint4* s;
  const unsigned* z;
};

// Each CTA owns one descriptor x 32 output columns. Warp w takes K slices
// [16*w,16*w+16) and [64+16*w,80+16*w) of every group. No global split-K.
union Storage {
  uint4 x[2][16][8];
  float4 matrix[4][4][2][32];  // warp, sub-tile, row half, lane
  float2 vector[4][8][32];     // warp, row, lane
};

struct Group {
  uint4 q[2];
  uint4 scales;
  unsigned zeros;
};

template <bool Asym>
__device__ __forceinline__ Group fetch(const Weights& w, unsigned g) {
  return {{w.q[g * 256], w.q[g * 256 + 128]}, w.s[g * 8], Asym ? w.z[g * 8] : 0};
}

template <bool Asym>
__device__ __forceinline__ void parameters(const Group& group,
                                            W4A16DequantPairParams (&p)[4]) {
  const uint4 scales = group.scales;
  const unsigned z = group.zeros;
  const unsigned s[4] = {scales.x, scales.y, scales.z, scales.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    p[j] = make_w4a16_dequant_pair_params<Asym>(
        u32_as_half2(s[j]), z >> (8 * j), z >> (8 * j + 4));
  }
}

__device__ __forceinline__ __half swiglu(float gate, float up) {
  return __float2half_rn((gate / (1.f + __expf(-gate))) * up);
}

template <bool Fused>
__device__ __forceinline__ void emit(const Params& p, int row, int col, float gate, float up) {
  if (col >= p.width) return;
  const auto i = static_cast<std::int64_t>(row) * p.width + col;
  if constexpr (Fused)
    p.out[i] = swiglu(gate, up);
  else
    p.scratch[i] = make_float2(gate, up);
}

template <bool Aligned>
__device__ __forceinline__ float2 pair_at(const __half* row, int k, int hidden) {
  if constexpr (Aligned) return __half22float2(*reinterpret_cast<const __half2*>(row + k));
  return make_float2(k < hidden ? __half2float(row[k]) : 0.f,
                     k + 1 < hidden ? __half2float(row[k + 1]) : 0.f);
}

__device__ __forceinline__ float dot4(float a, float2 lo, float2 hi, float2 v, float2 u) {
  a = fmaf(lo.x, v.x, a);
  a = fmaf(lo.y, v.y, a);
  a = fmaf(hi.x, u.x, a);
  return fmaf(hi.y, u.y, a);
}

template <int M, bool Asym, bool Aligned, bool Fused>
__device__ __forceinline__ void gemv(const Params& p, TileDesc d, int col, Weights w, Storage& sm) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const __half* rows[M];
#pragma unroll
  for (int r = 0; r < M; ++r) {
    const int token = p.gather[d.gather_begin + (r < d.m_tile_len ? r : 0)] >> 3;
    const int safe = static_cast<unsigned>(token) < static_cast<unsigned>(p.rows / 8) ? token : 0;
    rows[r] = p.x + static_cast<std::int64_t>(safe) * p.hidden;
  }
  float2 acc[M][4] = {};
  // Fetch only this group in GEMV. Keeping a second group live alongside
  // four rows of accumulators spills in the asymmetric SM75 specialization.
  for (int g = 0; g < p.groups; ++g) {
    const Group current = fetch<Asym>(w, g);
    W4A16DequantPairParams params[4];
    parameters<Asym>(current, params);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint4 q = current.q[half];
      const unsigned words[4] = {q.x, q.y, q.z, q.w};
      const int k = g * 128 + half * 64 + warp * 16 + 2 * (lane & 3);
      float2 lo[M], hi[M];
#pragma unroll
      for (int r = 0; r < M; ++r) {
        lo[r] = pair_at<Aligned>(rows[r], k, p.hidden);
        hi[r] = pair_at<Aligned>(rows[r], k + 8, p.hidden);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __half2 h[4];
        dequant_w4a16_word_to_half2x4<Asym>(words[j], params[j], h);
        const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
        const float2 c = __half22float2(h[2]), e = __half22float2(h[3]);
#pragma unroll
        for (int r = 0; r < M; ++r) {
          acc[r][j].x = dot4(acc[r][j].x, lo[r], hi[r], a, b);
          acc[r][j].y = dot4(acc[r][j].y, lo[r], hi[r], c, e);
        }
      }
    }
  }
  // Reduce over the four K lanes, then across the four warps in a fixed order.
#pragma unroll
  for (int r = 0; r < M; ++r) {
    float2 v{};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 a = acc[r][j];
#pragma unroll
      for (int step = 1; step <= 2; step *= 2) {
        a.x += __shfl_xor_sync(~0u, a.x, step);
        a.y += __shfl_xor_sync(~0u, a.y, step);
      }
      if ((lane & 3) == j) v = a;
    }
    sm.vector[warp][r][lane] = v;
  }
  __syncthreads();
  for (int r = warp; r < d.m_tile_len; r += 4) {
    float2 a = sm.vector[0][r][lane];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      const float2 b = sm.vector[i][r][lane];
      a.x += b.x;
      a.y += b.y;
    }
    emit<Fused>(p, d.gather_begin + r, col + (lane & 3) * 8 + (lane >> 2), a.x, a.y);
  }
}

__device__ __forceinline__ unsigned bits(__half2 x) {
  unsigned b;
  memcpy(&b, &x, sizeof(b));
  return b;
}

__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], __half2 lo, __half2 hi) {
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bits(lo)), "r"(bits(hi)));
#else
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[2*i]), "r"(a[2*i+1]), "r"(bits(i ? hi : lo)));
  }
#endif
}

template <bool Aligned>
__device__ __forceinline__ uint4 load_x(const __half* row, int k, int hidden) {
  if constexpr (Aligned) {
    return *reinterpret_cast<const uint4*>(row + k);
  } else {
    __half x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = k + j < hidden ? row[k + j] : __float2half(0.f);
    uint4 v;
    memcpy(&v, x, sizeof(v));
    return v;
  }
}

template <bool Asym, bool Aligned, bool Fused>
__device__ __forceinline__ void gemm(const Params& p, TileDesc d, int col, Weights w, Storage& sm) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = threadIdx.x >> 3, vec = threadIdx.x & 7;
  // Inactive MMA rows duplicate a valid input and are never stored. All 32
  // ldmatrix.x4 lanes supply a real, aligned address, including lanes 16..31.
  const int token = p.gather[d.gather_begin + (row < d.m_tile_len ? row : 0)] >> 3;
  const int safe = static_cast<unsigned>(token) < static_cast<unsigned>(p.rows / 8) ? token : 0;
  const __half* x = p.x + static_cast<std::int64_t>(safe) * p.hidden;
  const int r = lane & 15, v = (2 * warp + (lane >> 4)) ^ (r & 7);
  float acc[4][2][4] = {};
  uint4 next0 = load_x<Aligned>(x, vec * 8, p.hidden);
  uint4 next1 = load_x<Aligned>(x, vec * 8 + 64, p.hidden);
  Group next = fetch<Asym>(w, 0);
  for (int g = 0; g < p.groups; ++g) {
    const Group current = next;
    sm.x[0][row][vec ^ (row & 7)] = next0;
    sm.x[1][row][vec ^ (row & 7)] = next1;
    if (g + 1 < p.groups) {
      next = fetch<Asym>(w, g + 1);
      const int k = (g + 1) * 128 + vec * 8;
      next0 = load_x<Aligned>(x, k, p.hidden);
      next1 = load_x<Aligned>(x, k + 64, p.hidden);
    }
    W4A16DequantPairParams params[4];
    parameters<Asym>(current, params);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      unsigned a[4];
      const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&sm.x[i][r][v]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
      const uint4 q = current.q[i];
      const unsigned words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __half2 h[4];
        dequant_w4a16_word_to_half2x4<Asym>(words[j], params[j], h);
        mma(acc[j][0], a, h[0], h[1]);
        mma(acc[j][1], a, h[2], h[3]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      sm.matrix[warp][j][i][lane] = make_float4(
          acc[j][0][2*i], acc[j][0][2*i+1], acc[j][1][2*i], acc[j][1][2*i+1]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int m = (lane >> 2) + i * 8;
    if (m < d.m_tile_len) {
      float4 a = sm.matrix[0][warp][i][lane];
#pragma unroll
      for (int j = 1; j < 4; ++j) {
        const float4 b = sm.matrix[j][warp][i][lane];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
      }
      const int n = col + 8 * warp + 2 * (lane & 3);
      emit<Fused>(p, d.gather_begin + m, n, a.x, a.z);
      emit<Fused>(p, d.gather_begin + m, n + 1, a.y, a.w);
    }
  }
}

// Grid-stride tickets cover the live queue exactly once without a cursor or
// a reset node. The quotient estimate is at most one too small for uint32.
template <bool Asym, bool Aligned, bool Fused, int Cutoff>
__global__ void __launch_bounds__(128, (Aligned && Cutoff <= 4 ? 4 : 2))
moe_gate_up_kernel(Params p) {
  __shared__ Storage sm;
  const int live = *p.total;
  if (live <= 0 || live > p.capacity) return;
  const unsigned tasks = live * p.tiles_n;
  for (unsigned ticket = blockIdx.x; ticket < tasks; ticket += gridDim.x) {
    unsigned tile = __umulhi(ticket, p.reciprocal);
    unsigned n = ticket - tile * p.tiles_n;
    if (n >= p.tiles_n) {
      ++tile;
      n -= p.tiles_n;
    }
    const TileDesc d = p.queue[tile];
    if (static_cast<unsigned>(d.expert_id) >= static_cast<unsigned>(p.experts) ||
        d.m_tile_len <= 0 || d.m_tile_len > 16 || d.gather_begin < 0 ||
        d.gather_begin > p.rows - d.m_tile_len) return;
    const auto group = (static_cast<std::int64_t>(d.expert_id) * p.tiles_n + n) * p.groups;
    const auto meta = group * 8 + ((threadIdx.x & 31) >> 2);
    const Weights w{p.weights + group * 256 + threadIdx.x, p.scales + meta,
                    Asym ? p.zeros + meta : nullptr};
    const int col = n * 32;
    if constexpr (Cutoff > 4) {
      // Isolated fixed-length GEMV crossover probes for uniform tails.
      if (d.m_tile_len != Cutoff) return;
      gemv<Cutoff, Asym, Aligned, Fused>(p, d, col, w, sm);
    } else if (d.m_tile_len > Cutoff) {
      gemm<Asym, Aligned, Fused>(p, d, col, w, sm);
    } else if constexpr (Cutoff != 0) {
      if (d.m_tile_len == 1)
        gemv<1, Asym, Aligned, Fused>(p, d, col, w, sm);
      else if (d.m_tile_len == 2)
        gemv<2, Asym, Aligned, Fused>(p, d, col, w, sm);
      else
        gemv<4, Asym, Aligned, Fused>(p, d, col, w, sm);
    }
    __syncthreads();  // reduction readers must finish before sm is recycled
  }
}

inline Params prepare(const MoeGateUp& a, float2* scratch = nullptr) {
  const int capacity = moe_tile_capacity(a.tokens, a.experts);
  if (a.hidden < 1 || a.hidden > INT_MAX - 127 ||
      a.intermediate < 1 || a.intermediate > INT_MAX - 31)
    throw std::invalid_argument("moe_gate_up invalid hidden or intermediate size");
  const auto n = (a.intermediate + 31) / 32;
  const auto groups = (a.hidden + 127) / 128;
  if (n * capacity > INT_MAX || n * groups > INT64_MAX / 4096 / a.experts)
    throw std::invalid_argument("moe_gate_up shape overflow");
  if (!a.qweight || !a.scales || !a.total ||
      (a.tokens && (!a.x || !a.out || !a.queue || !a.gather)))
    throw std::invalid_argument("moe_gate_up null buffer");
  if (a.tokens && a.out == a.x) throw std::invalid_argument("moe_gate_up cannot run in-place");
  if (!is_aligned(a.qweight, 16) || !is_aligned(a.scales, 16))
    throw std::invalid_argument("moe_gate_up requires 16-byte aligned weights and scales");
  return {a.x, reinterpret_cast<const uint4*>(a.qweight), reinterpret_cast<const uint4*>(a.scales),
          a.zeros, a.gather, a.queue, a.total, a.out, scratch, static_cast<int>(8 * a.tokens),
          static_cast<int>(a.experts), static_cast<int>(a.hidden), static_cast<int>(a.intermediate),
          static_cast<int>(groups), capacity, static_cast<unsigned>(n), static_cast<unsigned>(UINT_MAX / n)};
}

inline int blocks() {
  int device, sms;
  BARYTE_CUDA_CHECK(cudaGetDevice(&device));
  BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  return 4 * sms;
}

template <bool Asym, bool Aligned, bool Fused, int Cutoff>
void launch(Params p, cudaStream_t stream) {
  moe_gate_up_kernel<Asym, Aligned, Fused, Cutoff><<<blocks(), 128, 0, stream>>>(p);
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace baryte::kernels::gate_up
