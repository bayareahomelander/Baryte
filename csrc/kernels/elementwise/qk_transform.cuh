#pragma once

#include "kernels/common/cuda_utils.cuh"
#include "kernels/elementwise/rope.h"

namespace baryte::kernels::norm_detail {

constexpr int kD = 128;

__device__ __forceinline__ float norm2(__half2 x) {
  const float2 v = __half22float2(x);
  return v.x * v.x + v.y * v.y;
}

__device__ __forceinline__ __half2 normalize(__half2 x, __half2 w, float inv) {
  const float2 v = __half22float2(x);
  const float2 weight = __half22float2(w);
  return __floats2half2_rn(weight.x * (v.x * inv), weight.y * (v.y * inv));
}

// One warp owns the 32 half2 pairs of a NeoX head. Preserve the original
// half2 reduction order: the first and second halves were separate warps,
// and a width above 1024 accumulated additional heads eight apart.
template <bool PerHead>
__device__ __forceinline__ float reduce_heads(float a, float b) {
  a = warp_reduce_sum(a);
  b = warp_reduce_sum(b);
  if constexpr (PerHead) {
    return __shfl_sync(kFullWarpMask, a + b, 0);
  } else {
    __shared__ float sums[16];
    const unsigned lane = threadIdx.x % 32;
    if (lane == 0) {
      sums[2 * (threadIdx.x / 32)] = a;
      sums[2 * (threadIdx.x / 32) + 1] = b;
    }
    __syncthreads();
    const float v = lane < blockDim.x / 16 ? sums[lane] : 0.0f;
    return __shfl_sync(kFullWarpMask, warp_reduce_sum(v), 0);
  }
}

// Reuse exactly the same reduction and both FP16 rounding boundaries
// for the FP16 and compressed scatter writers.
template <bool PerHead, int Rounds, class Writer>
__device__ __forceinline__ void transform(const __half* input, const __half* weight,
                                           const RopeTablesView& tables, std::int64_t pos,
                                           int first, int heads, float eps, bool valid, Writer write) {
  const int lane = threadIdx.x % 32;
  const auto* src = reinterpret_cast<const __half2*>(input);
  const auto* weights = reinterpret_cast<const __half2*>(weight);
  float2 c{}, s{};
  if (valid) {
    c = reinterpret_cast<const float2*>(tables.cos_table)[pos * 32 + lane];
    s = reinterpret_cast<const float2*>(tables.sin_table)[pos * 32 + lane];
  }
  __half2 a[Rounds], b[Rounds];
  float lo = 0.0f, hi = 0.0f;
#pragma unroll
  for (int i = 0; i < Rounds; ++i) {
    const int h = first + i * 8;
    if (PerHead || h < heads) {
      const int j = h * 64 + lane;
      a[i] = src[j];
      b[i] = src[j + 32];
      lo += norm2(a[i]);
      hi += norm2(b[i]);
    }
  }
  const float sq = reduce_heads<PerHead>(lo, hi);
  const float inv = rsqrtf(sq / (PerHead ? kD : heads * kD) + eps);
#pragma unroll
  for (int i = 0; i < Rounds; ++i) {
    const int h = first + i * 8;
    if (PerHead || h < heads) {
      const int j = h * 64 + lane;
      const int w = PerHead ? lane : j;
      // Round to FP16 exactly where the unfused QK norm stored its output.
      const float2 x = __half22float2(normalize(a[i], weights[w], inv));
      const float2 y = __half22float2(normalize(b[i], weights[w + 32], inv));
      __half2 lo_out = __float2half2_rn(CUDART_NAN_F), hi_out = lo_out;
      if (valid) {
        lo_out = __floats2half2_rn(x.x * c.x - y.x * s.x, x.y * c.y - y.y * s.y);
        hi_out = __floats2half2_rn(y.x * c.x + x.x * s.x, y.y * c.y + x.y * s.y);
      }
      write(h, lane, lo_out, hi_out);
    }
  }
}

}  // namespace baryte::kernels::norm_detail
