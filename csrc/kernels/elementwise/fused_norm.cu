#include "kernels/elementwise/fused_norm.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

constexpr int kD = PagedKVLayerF16::kHeadDim;
constexpr int kPage = PagedKVLayerF16::kBlockSize;
static_assert(kD == 4 * kWarpSize);

__device__ __forceinline__ float norm2(__half2 x) {
  const float2 v = __half22float2(x);
  return v.x * v.x + v.y * v.y;
}

__device__ __forceinline__ __half2 normalize(__half2 x, __half2 w, float inv) {
  const float2 v = __half22float2(x);
  const float2 weight = __half22float2(w);
  return __floats2half2_rn(weight.x * (v.x * inv), weight.y * (v.y * inv));
}

// Keep all eight sums live across the reduction. Each matrix is touched once,
// including when the caller recycles both inputs as outputs.
__global__ void residual_rmsnorm_kernel(const uint4* x, const uint4* residual, const uint4* w,
                                        uint4* sum, uint4* out, int packs, float eps) {
  __shared__ float partial[kMaxWarpsPerBlock];
  const int lane = threadIdx.x;
  const auto idx = static_cast<std::int64_t>(blockIdx.x) * packs + lane;
  __half2 values[4], weights[4];
  float sq = 0.0f;
  if (lane < packs) {
    __half2 a[4], b[4];
    const uint4 vx = x[idx], vr = residual[idx], vw = w[lane];
    memcpy(a, &vx, sizeof(uint4));
    memcpy(b, &vr, sizeof(uint4));
    memcpy(weights, &vw, sizeof(uint4));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      values[i] = __hadd2(a[i], b[i]);
      sq += norm2(values[i]);
    }
    uint4 packed;
    memcpy(&packed, values, sizeof(uint4));
    sum[idx] = packed;
  }
  const float total = block_reduce_sum_broadcast(sq, partial);
  if (lane < packs) {
    const float inv = rsqrtf(total / (packs * 8) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) values[i] = normalize(values[i], weights[i], inv);
    uint4 packed;
    memcpy(&packed, values, sizeof(uint4));
    out[idx] = packed;
  }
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

template <bool PerHead, int Rounds>
__global__ void qk_norm_rope_scatter_kernel(QKNormRopeScatterF16 p) {
  const int token = blockIdx.x;
  const int task = blockIdx.y;
  const int lane = threadIdx.x % 32;
  const int kv = p.cache.kv_heads;
  const int q_tasks = PerHead ? p.q_heads : 1;
  const bool is_q = task < q_tasks;
  const int heads = is_q ? p.q_heads : kv;
  const int first = PerHead ? (is_q ? task : task - q_tasks) : threadIdx.x / 32;
  const std::int64_t pos = p.positions[token];
  const std::int64_t slot = p.slots[token];
  const bool valid = pos >= 0 && pos < p.tables.max_seq_len && slot >= 0 &&
                     slot < static_cast<std::int64_t>(p.cache.blocks) * kPage;
  if (!valid && !is_q) return;

  const auto* src = reinterpret_cast<const __half2*>(
      p.qkv + token * p.token_stride + (is_q ? 0 : p.q_heads * kD));
  const auto* weights = reinterpret_cast<const __half2*>(is_q ? p.q_weight : p.k_weight);
  auto* dst = reinterpret_cast<__half2*>(
      is_q ? p.q_out + static_cast<std::int64_t>(token) * p.q_heads * kD
           : p.cache.keys + slot * kv * kD);
  float2 c{}, s{};
  if (valid) {
    c = reinterpret_cast<const float2*>(p.tables.cos_table)[pos * 32 + lane];
    s = reinterpret_cast<const float2*>(p.tables.sin_table)[pos * 32 + lane];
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
      if (!is_q) {
        auto* v = reinterpret_cast<__half2*>(p.cache.values + slot * kv * kD);
        v[j] = src[kv * 64 + j];
        v[j + 32] = src[kv * 64 + j + 32];
      }
    }
  }
  const float sq = reduce_heads<PerHead>(lo, hi);
  const float inv = rsqrtf(sq / (PerHead ? kD : heads * kD) + p.eps);
#pragma unroll
  for (int i = 0; i < Rounds; ++i) {
    const int h = first + i * 8;
    if (PerHead || h < heads) {
      const int j = h * 64 + lane;
      const int w = PerHead ? lane : j;
      // Round to FP16 exactly where the unfused QK norm stored its output.
      const float2 x = __half22float2(normalize(a[i], weights[w], inv));
      const float2 y = __half22float2(normalize(b[i], weights[w + 32], inv));
      if (valid) {
        dst[j] = __floats2half2_rn(x.x * c.x - y.x * s.x, x.y * c.y - y.y * s.y);
        dst[j + 32] = __floats2half2_rn(y.x * c.x + x.x * s.x, y.y * c.y + x.y * s.y);
      } else {
        dst[j] = dst[j + 32] = __float2half2_rn(CUDART_NAN_F);
      }
    }
  }
}

bool aligned(const void* p, int bytes) { return p && is_aligned(p, bytes); }

struct Range {
  const void* start;
  std::size_t bytes;

  bool overlaps(Range other) const {
    const auto a = reinterpret_cast<std::uintptr_t>(start);
    const auto b = reinterpret_cast<std::uintptr_t>(other.start);
    return a <= b ? b - a < bytes : a - b < other.bytes;
  }
};

}  // namespace

void launch_residual_rmsnorm_f16(const __half* x, const __half* residual, const __half* weight,
                                 __half* sum, __half* out, int tokens, int width, float eps,
                                 cudaStream_t stream) {
  if (tokens < 0 || width <= 0 || width > 4096 || width % 8 || !std::isfinite(eps) || eps < 0)
    throw std::invalid_argument("Invalid residual RMSNorm dimensions or epsilon");
  if (!tokens) return;
  if (!aligned(x, 16) || !aligned(residual, 16) || !aligned(weight, 16) ||
      !aligned(sum, 16) || !aligned(out, 16))
    throw std::invalid_argument("Residual RMSNorm requires aligned data and distinct outputs");
  const std::size_t row_bytes = width * sizeof(__half);
  const auto bytes = tokens * row_bytes;
  const Range sums{sum, bytes}, normalized{out, bytes};
  if (sums.overlaps(normalized)) throw std::invalid_argument("Overlapping residual RMSNorm outputs");
  for (const auto dst : {sums, normalized}) {
    if (dst.overlaps({weight, row_bytes}) || (dst.start != x && dst.overlaps({x, bytes})) ||
        (dst.start != residual && dst.overlaps({residual, bytes})))
      throw std::invalid_argument("Unsafe residual RMSNorm input alias");
  }
  residual_rmsnorm_kernel<<<tokens, choose_power_of_two_block_size(width / 8), 0, stream>>>(
      reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(residual),
      reinterpret_cast<const uint4*>(weight), reinterpret_cast<uint4*>(sum),
      reinterpret_cast<uint4*>(out), width / 8, eps);
  BARYTE_CUDA_CHECK_LAST();
}

void launch_qk_norm_rope_scatter_f16(const QKNormRopeScatterF16& p, cudaStream_t stream) {
  constexpr auto limit = (std::numeric_limits<std::int64_t>::max)();
  const int kv = p.cache.kv_heads;
  if (p.tokens < 0 || kv <= 0 || p.q_heads <= 0 || p.q_heads > 32767 || p.q_heads % kv ||
      (!p.per_head && p.q_heads > 32) || p.cache.blocks <= 0 ||
      (p.cache.blocks - 1) > (std::numeric_limits<int>::max)() / kPage ||
      p.token_stride < (p.q_heads + 2 * kv) * kD || p.token_stride % 2 ||
      p.tokens > limit / 2 / p.token_stride || !std::isfinite(p.eps) || p.eps < 0 ||
      p.tables.rotary_dim != kD || p.tables.max_seq_len <= 0 ||
      p.tables.max_seq_len > limit / (kD / 2 * 4))
    throw std::invalid_argument("Invalid QK norm, RoPE or paged scatter dimensions or epsilon");
  if (!p.tokens) return;
  if (!aligned(p.qkv, 4) || !aligned(p.q_weight, 4) || !aligned(p.k_weight, 4) ||
      !aligned(p.q_out, 4) || !aligned(p.cache.keys, 4) || !aligned(p.cache.values, 4) ||
      !aligned(p.positions, 8) || !aligned(p.slots, 4) || !aligned(p.tables.cos_table, 8) ||
      !aligned(p.tables.sin_table, 8))
    throw std::invalid_argument("Null or misaligned QK norm, RoPE or paged scatter pointer");

  const std::size_t head = kD * sizeof(__half);
  const auto plane = head * kv * kPage * p.cache.blocks;
  const auto rope = p.tables.max_seq_len * (kD / 2) * sizeof(float);
  const Range q{p.q_out, head * p.q_heads * p.tokens};
  const Range keys{p.cache.keys, plane}, values{p.cache.values, plane};
  if (keys.overlaps(values) || q.overlaps(keys) || q.overlaps(values))
    throw std::invalid_argument("Overlapping QK scatter outputs");
  for (const auto dst : {q, keys, values}) {
    if (dst.overlaps({p.qkv, (p.tokens - 1) * p.token_stride * sizeof(__half) +
                                 (p.q_heads + 2 * kv) * head}) ||
        dst.overlaps({p.q_weight, p.per_head ? head : head * p.q_heads}) ||
        dst.overlaps({p.k_weight, p.per_head ? head : head * kv}) ||
        dst.overlaps({p.tables.cos_table, rope}) || dst.overlaps({p.tables.sin_table, rope}) ||
        dst.overlaps({p.positions, p.tokens * sizeof(*p.positions)}) ||
        dst.overlaps({p.slots, p.tokens * sizeof(*p.slots)}))
      throw std::invalid_argument("Unsafe QK scatter input alias");
  }

  if (p.per_head) {
    qk_norm_rope_scatter_kernel<true, 1><<<dim3(p.tokens, p.q_heads + kv), 32, 0, stream>>>(p);
  } else {
    const dim3 grid(p.tokens, 2);
    if (p.q_heads <= 8) {
      qk_norm_rope_scatter_kernel<false, 1><<<grid, 32 * p.q_heads, 0, stream>>>(p);
    } else if (p.q_heads <= 16) {
      qk_norm_rope_scatter_kernel<false, 2><<<grid, 256, 0, stream>>>(p);
    } else {
      qk_norm_rope_scatter_kernel<false, 4><<<grid, 256, 0, stream>>>(p);
    }
  }
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace baryte::kernels
