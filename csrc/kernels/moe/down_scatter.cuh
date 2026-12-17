#pragma once

// Private implementation shared with bench_moe_down_scatter.
#include "kernels/moe/down_scatter.h"

#include <climits>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/w4a16/w4a16_dequant.cuh"
#include "kernels/w4a16/w4a16_layout.h"

namespace baryte::kernels::down_scatter {

static_assert(kMoeTileRows == 16 && kW4A16TileN == 64 && kW4A16TileK == 16 &&
              kW4A16GroupSize == 128);

struct Params {
  const __half* x;
  const uint4* weights;
  const uint4* scales;
  const unsigned* zeros;
  const float* topk_weights;
  const int* gather;
  const TileDesc* queue;
  const int* total;
  __half* out;
  float* scratch;  // [T, H] for kAtomic; [8*T, H] = [T, 8, H] for kDeterministic
  int tokens, rows, experts, hidden, intermediate, groups, capacity;
  unsigned tiles_n, reciprocal;
  MoeDownReduceMode mode;
};

struct Weights {
  const uint4* q;
  const uint4* s;
  const unsigned* z;
};

// Each CTA owns one descriptor x 64 output columns. Warp w takes K slices
// [16*w, 16*w+16) and [64+16*w, 80+16*w) of every 128-element group.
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
  return {{w.q[g * 256], w.q[g * 256 + 128]}, w.s[g * 8], Asym ? w.z[g * 8] : 0u};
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

template <bool Aligned>
__device__ __forceinline__ float2 pair_at(const __half* row, int k, int width) {
  if constexpr (Aligned) return __half22float2(*reinterpret_cast<const __half2*>(row + k));
  return make_float2(k < width ? __half2float(row[k]) : 0.f,
                     k + 1 < width ? __half2float(row[k + 1]) : 0.f);
}

__device__ __forceinline__ float dot4(float a, float2 lo, float2 hi, float2 v, float2 u) {
  a = fmaf(lo.x, v.x, a);
  a = fmaf(lo.y, v.y, a);
  a = fmaf(hi.x, u.x, a);
  return fmaf(hi.y, u.y, a);
}

template <bool Det>
__device__ __forceinline__ void emit_one(const Params& p, int assign, int col, float value) {
  if (col >= p.hidden) return;
  if constexpr (Det) {
    p.scratch[static_cast<std::int64_t>(assign) * p.hidden + col] = value;
  } else {
    const int token = assign >> 3;
    atomicAdd(p.scratch + static_cast<std::int64_t>(token) * p.hidden + col, value);
  }
}

template <bool Det>
__device__ __forceinline__ void emit_pair(const Params& p, int assign, int col, float v0,
                                          float v1) {
  if constexpr (Det) {
    const std::int64_t base = static_cast<std::int64_t>(assign) * p.hidden + col;
    // col is always even in GEMM and p.scratch is 16-byte aligned.
    if (col + 1 < p.hidden && (p.hidden & 1) == 0) {
      *reinterpret_cast<float2*>(p.scratch + base) = make_float2(v0, v1);
    } else {
      if (col < p.hidden) p.scratch[base] = v0;
      if (col + 1 < p.hidden) p.scratch[base + 1] = v1;
    }
  } else {
    const std::int64_t base = static_cast<std::int64_t>(assign >> 3) * p.hidden + col;
    if (col < p.hidden) atomicAdd(p.scratch + base, v0);
    if (col + 1 < p.hidden) atomicAdd(p.scratch + base + 1, v1);
  }
}

template <int M, bool Asym, bool Aligned, bool Det>
__device__ __forceinline__ void gemv(const Params& p, TileDesc d, int col, Weights w, Storage& sm) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int stride = p.intermediate;
  const __half* base_x = p.x + static_cast<std::int64_t>(d.gather_begin) * stride;
  float2 acc[M][4] = {};
  // Fetch only the current group in GEMV to keep SM75 asymmetric register usage spill-free.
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
        const __half* row_ptr =
            base_x + static_cast<std::int64_t>(r < d.m_tile_len ? r : 0) * stride;
        lo[r] = pair_at<Aligned>(row_ptr, k, stride);
        hi[r] = pair_at<Aligned>(row_ptr, k + 8, stride);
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
  // Reduce over the four K lanes, then across the four warps in fixed order.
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
  const int c0 = col + (lane & 3) * 16 + (lane >> 2);
  const int c1 = c0 + 8;
  for (int r = warp; r < d.m_tile_len; r += 4) {
    const int assign = p.gather[d.gather_begin + r];
    if (static_cast<unsigned>(assign) >= static_cast<unsigned>(p.rows)) continue;
    const float weight = p.topk_weights[assign];
    float2 a = sm.vector[0][r][lane];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      const float2 b = sm.vector[i][r][lane];
      a.x += b.x;
      a.y += b.y;
    }
    emit_one<Det>(p, assign, c0, weight * a.x);
    emit_one<Det>(p, assign, c1, weight * a.y);
  }
}

__device__ __forceinline__ unsigned bits(__half2 x) {
  unsigned b;
  memcpy(&b, &x, sizeof(b));
  return b;
}

__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], __half2 lo,
                                    __half2 hi) {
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
        : "r"(a[2 * i]), "r"(a[2 * i + 1]), "r"(bits(i ? hi : lo)));
  }
#endif
}

template <bool Aligned>
__device__ __forceinline__ uint4 load_x(const __half* row, int k, int width) {
  if constexpr (Aligned) {
    return *reinterpret_cast<const uint4*>(row + k);
  } else {
    __half x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = k + j < width ? row[k + j] : __float2half(0.f);
    uint4 v;
    memcpy(&v, x, sizeof(v));
    return v;
  }
}

template <bool Asym, bool Aligned, bool Det>
__device__ __forceinline__ void gemm(const Params& p, TileDesc d, int col, Weights w, Storage& sm) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = threadIdx.x >> 3, vec = threadIdx.x & 7;
  // Stage 3 output is already in grouped order. Inactive MMA rows duplicate
  // row 0 and are never emitted.
  const int src_row = d.gather_begin + (row < d.m_tile_len ? row : 0);
  const __half* x = p.x + static_cast<std::int64_t>(src_row) * p.intermediate;
  const int r = lane & 15, v = (2 * warp + (lane >> 4)) ^ (r & 7);
  float acc[4][2][4] = {};
  uint4 next0 = load_x<Aligned>(x, vec * 8, p.intermediate);
  uint4 next1 = load_x<Aligned>(x, vec * 8 + 64, p.intermediate);
  Group next = fetch<Asym>(w, 0);
  for (int g = 0; g < p.groups; ++g) {
    const Group current = next;
    sm.x[0][row][vec ^ (row & 7)] = next0;
    sm.x[1][row][vec ^ (row & 7)] = next1;
    if (g + 1 < p.groups) {
      next = fetch<Asym>(w, g + 1);
      const int k = (g + 1) * 128 + vec * 8;
      next0 = load_x<Aligned>(x, k, p.intermediate);
      next1 = load_x<Aligned>(x, k + 64, p.intermediate);
    }
    W4A16DequantPairParams params[4];
    parameters<Asym>(current, params);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      unsigned a[4];
      const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&sm.x[i][r][v]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                   : "r"(addr)
                   : "memory");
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
          acc[j][0][2 * i], acc[j][0][2 * i + 1], acc[j][1][2 * i], acc[j][1][2 * i + 1]);
    }
  }
  __syncthreads();
  const int n0 = col + 16 * warp + 2 * (lane & 3);
  const int n1 = n0 + 8;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int m = (lane >> 2) + i * 8;
    if (m < d.m_tile_len) {
      const int assign = p.gather[d.gather_begin + m];
      if (static_cast<unsigned>(assign) < static_cast<unsigned>(p.rows)) {
        const float weight = p.topk_weights[assign];
        float4 a = sm.matrix[0][warp][i][lane];
#pragma unroll
        for (int j = 1; j < 4; ++j) {
          const float4 b = sm.matrix[j][warp][i][lane];
          a.x += b.x;
          a.y += b.y;
          a.z += b.z;
          a.w += b.w;
        }
        emit_pair<Det>(p, assign, n0, weight * a.x, weight * a.y);
        emit_pair<Det>(p, assign, n1, weight * a.z, weight * a.w);
      }
    }
  }
}

// Grid-stride tickets cover the live queue exactly once without a cursor or
// a reset node. The quotient estimate is at most one too small for uint32.
template <bool Asym, bool Aligned, bool Det, int Cutoff>
__global__ void __launch_bounds__(128, (Aligned && Cutoff <= 4 ? 4 : 2))
moe_down_scatter_kernel(Params p) {
  __shared__ Storage sm;
  const int live = *p.total;
  if (live <= 0 || live > p.capacity) return;
  const unsigned tasks = static_cast<unsigned>(live) * p.tiles_n;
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
        d.gather_begin > p.rows - d.m_tile_len) {
      return;
    }
    const auto group = (static_cast<std::int64_t>(d.expert_id) * p.tiles_n + n) * p.groups;
    const auto meta = group * 8 + ((threadIdx.x & 31) >> 2);
    const Weights w{p.weights + group * 256 + threadIdx.x, p.scales + meta,
                    Asym ? p.zeros + meta : nullptr};
    const int col = static_cast<int>(n) * 64;
    if (d.m_tile_len > Cutoff) {
      gemm<Asym, Aligned, Det>(p, d, col, w, sm);
    } else if constexpr (Cutoff != 0) {
      if (d.m_tile_len == 1)
        gemv<1, Asym, Aligned, Det>(p, d, col, w, sm);
      else if (d.m_tile_len == 2)
        gemv<2, Asym, Aligned, Det>(p, d, col, w, sm);
      else
        gemv<4, Asym, Aligned, Det>(p, d, col, w, sm);
    }
    __syncthreads();  // reduction readers must finish before sm is recycled
  }
}

inline bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
  if (a_bytes == 0 || b_bytes == 0 || !a || !b) return false;
  const auto a0 = reinterpret_cast<std::uintptr_t>(a);
  const auto b0 = reinterpret_cast<std::uintptr_t>(b);
  const auto a1 = a0 + a_bytes;
  const auto b1 = b0 + b_bytes;
  return a0 < b1 && b0 < a1;
}

inline Params prepare(const MoeDownScatter& a) {
  const int capacity = moe_tile_capacity(a.tokens, a.experts);
  if (a.mode != MoeDownReduceMode::kAtomic && a.mode != MoeDownReduceMode::kDeterministic)
    throw std::invalid_argument("moe_down_scatter invalid reduction mode");
  if (a.hidden < 1 || a.hidden > INT_MAX - 63 || a.intermediate < 1 ||
      a.intermediate > INT_MAX - 127)
    throw std::invalid_argument("moe_down_scatter invalid hidden or intermediate size");
  const std::int64_t n = (a.hidden + 63) / 64;
  const std::int64_t groups = (a.intermediate + 127) / 128;
  if (n * static_cast<std::int64_t>(capacity) > INT_MAX ||
      n * groups > INT64_MAX / 4096 / a.experts)
    throw std::invalid_argument("moe_down_scatter shape overflow");
  const std::int64_t rows = 8 * a.tokens;
  if (rows > 0 && (rows > INT64_MAX / a.hidden || rows > INT64_MAX / a.intermediate))
    throw std::invalid_argument("moe_down_scatter activation size overflow");
  if (!a.qweight || !a.scales || !a.total ||
      (a.tokens && (!a.x || !a.topk_weights || !a.gather || !a.queue || !a.out || !a.workspace)))
    throw std::invalid_argument("moe_down_scatter null buffer");
  if (!is_aligned(a.qweight, 16) || !is_aligned(a.scales, 16))
    throw std::invalid_argument("moe_down_scatter requires 16-byte aligned weights and scales");
  const std::size_t req_ws = moe_down_scatter_workspace_bytes(a.tokens, a.hidden, a.mode);
  if (a.workspace_bytes < req_ws)
    throw std::invalid_argument("moe_down_scatter insufficient workspace_bytes");
  if (a.tokens) {
    if (!is_aligned(a.workspace, 16))
      throw std::invalid_argument("moe_down_scatter requires 16-byte aligned workspace");
    const std::size_t x_bytes = static_cast<std::size_t>(rows) * a.intermediate * sizeof(__half);
    const std::size_t out_bytes =
        static_cast<std::size_t>(a.tokens) * a.hidden * sizeof(__half);
    const std::size_t w_bytes = static_cast<std::size_t>(rows) * sizeof(float);
    const std::size_t g_bytes = static_cast<std::size_t>(rows) * sizeof(std::int32_t);
    const std::size_t q_bytes = static_cast<std::size_t>(capacity) * sizeof(TileDesc);
    if (ranges_overlap(a.out, out_bytes, a.x, x_bytes) ||
        ranges_overlap(a.out, out_bytes, a.workspace, req_ws) ||
        ranges_overlap(a.out, out_bytes, a.topk_weights, w_bytes) ||
        ranges_overlap(a.out, out_bytes, a.gather, g_bytes) ||
        ranges_overlap(a.out, out_bytes, a.queue, q_bytes) ||
        ranges_overlap(a.out, out_bytes, a.total, sizeof(std::int32_t))) {
      throw std::invalid_argument("moe_down_scatter out aliases another buffer");
    }
    if (ranges_overlap(a.workspace, req_ws, a.x, x_bytes) ||
        ranges_overlap(a.workspace, req_ws, a.topk_weights, w_bytes) ||
        ranges_overlap(a.workspace, req_ws, a.gather, g_bytes) ||
        ranges_overlap(a.workspace, req_ws, a.queue, q_bytes) ||
        ranges_overlap(a.workspace, req_ws, a.total, sizeof(std::int32_t))) {
      throw std::invalid_argument("moe_down_scatter workspace aliases an input buffer");
    }
  }
  return {a.x,
          reinterpret_cast<const uint4*>(a.qweight),
          reinterpret_cast<const uint4*>(a.scales),
          a.zeros,
          a.topk_weights,
          a.gather,
          a.queue,
          a.total,
          a.out,
          static_cast<float*>(a.workspace),
          static_cast<int>(a.tokens),
          static_cast<int>(rows),
          static_cast<int>(a.experts),
          static_cast<int>(a.hidden),
          static_cast<int>(a.intermediate),
          static_cast<int>(groups),
          capacity,
          static_cast<unsigned>(n),
          static_cast<unsigned>(UINT_MAX / n),
          a.mode};
}

inline int sm_count() {
  int device, sms;
  BARYTE_CUDA_CHECK(cudaGetDevice(&device));
  BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  return sms;
}

inline int persistent_blocks() { return 4 * sm_count(); }

// Defined in down_scatter.cu to avoid duplicate non-template __global__ symbols
// when benchmark translation units include this private header.
void launch_zero_accum(const Params& p, cudaStream_t stream);
void launch_cast_out(const Params& p, cudaStream_t stream);
void launch_segmented_reduce(const Params& p, cudaStream_t stream);

template <bool Asym, bool Aligned, bool Det, int Cutoff>
void launch_projection(const Params& p, cudaStream_t stream) {
  moe_down_scatter_kernel<Asym, Aligned, Det, Cutoff><<<persistent_blocks(), 128, 0, stream>>>(p);
  BARYTE_CUDA_CHECK_LAST();
}

template <bool Asym, bool Aligned, bool Det, int Cutoff>
void launch_mode(const Params& p, cudaStream_t stream) {
  if constexpr (!Det) {
    launch_zero_accum(p, stream);
    launch_projection<Asym, Aligned, false, Cutoff>(p, stream);
    launch_cast_out(p, stream);
  } else {
    launch_projection<Asym, Aligned, true, Cutoff>(p, stream);
    launch_segmented_reduce(p, stream);
  }
}

}  // namespace baryte::kernels::down_scatter
