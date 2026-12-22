#include "kernels/attention/paged_attention.h"

#include <algorithm>
#include <climits>
#include <limits>
#include <stdexcept>

#include "kernels/attention/kv_decode.cuh"

namespace baryte::kernels {
namespace {

using Args = PagedAttentionF16;
using Variant = PagedAttentionVariant;
constexpr int D = PagedKVLayerF16::kHeadDim;
constexpr int Page = PagedKVLayerF16::kBlockSize;
constexpr unsigned Full = 0xffffffffu;
constexpr float Scale = 0.12751743082459868f;  // log2(e) / sqrt(128)
constexpr float NegInf = -std::numeric_limits<float>::infinity();
constexpr int MaxSplits = 128;

using kv_detail::HalfPage;
using kv_detail::Row;
using kv_detail::row_for;

struct QuantizedArgs : QuantizedBatch {
  const __half* q;
  __half* out;
};

// Keep LSE in two parts, max + log2(sum), so a large common score cannot
// round away the normalization. Partial numerators are relative to max.
struct Partial {
  float* data;
  float2* stats;
};

template <int Group>
__device__ __forceinline__ Partial partial_at(float* scratch, int heads, int splits,
                                              int head, int split) {
  const std::size_t i = std::size_t(head) * splits + split * Group;
  return {scratch + i * D,
          reinterpret_cast<float2*>(scratch + std::size_t(heads) * splits * D) + i};
}

__device__ __forceinline__ void mma(float (&c)[4], unsigned a0, unsigned a1,
                                    unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b0));
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a2), "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ unsigned pack(float x, float y) {
  return __half_as_ushort(__float2half_rn(x)) | (unsigned(__half_as_ushort(__float2half_rn(y))) << 16);
}

__device__ __forceinline__ float score(float x) {
  return isfinite(x) ? x * Scale : CUDART_NAN_F;
}

// One warp owns all eight query heads. K * Q^T and V^T * P are both
// 16x8 MMA tiles. The column permutation used by vector loads cancels
// between K and Q. Only the 16x8 probabilities need a cross-lane transpose.
struct Grouped {
  // Scale by a power of two to keep the low term representable even for
  // small weights. The common scale is removed only at the final store.
  static constexpr float ProbScale = 32768.f;
  uint4 q[4];
  float acc[8][4]{};
  float maximum[2];
  float sum[2]{};

  __device__ explicit Grouped(const __half* query, int lane) : maximum{NegInf, NegInf} {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      q[i] = reinterpret_cast<const uint4*>(query + (lane >> 2) * D)[4 * i + (lane & 3)];
  }

  template <bool Tail, class View>
  __device__ __forceinline__ void update(View page, int count, int lane) {
    const int g = lane >> 2, l = lane & 3;
    uint4 k[2][4], v[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int t = g + j * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        k[j][i] = Tail && t >= count ? uint4{} :
            page.template load<true>(t, 4 * i + l);
        const int u = l * 2 + (i & 1) + (i >> 1) * 8;
        v[j][i] = Tail && u >= count ? uint4{} :
            page.template load<false>(u, 8 * j + g);
      }
    }

    float s[4]{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto a = k[0][i], b = k[1][i];
      mma(s, a.x, b.x, a.y, b.y, q[i].x, q[i].y);
      mma(s, a.z, b.z, a.w, b.w, q[i].z, q[i].w);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float x = Tail && g >= count ? NegInf : score(s[i]);
      float y = Tail && g + 8 >= count ? NegInf : score(s[i + 2]);
      float m = fmaxf(maximum[i], fmaxf(x, y));
#pragma unroll
      for (int mask = 4; mask < 32; mask *= 2)
        m = fmaxf(m, __shfl_xor_sync(Full, m, mask));
      const float scale = exp2f(maximum[i] - m);
      maximum[i] = m;
      s[i] = exp2f(x - m);
      s[i + 2] = exp2f(y - m);
      sum[i] = sum[i] * scale + (s[i] + s[i + 2]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j][i] *= scale;
        acc[j][i + 2] *= scale;
      }
    }

    // Rounding P once to half can lose the small difference between
    // large, opposite V contributions. Accumulate both halves of P in FP32.
    unsigned prob[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float x = s[2 * i] * ProbScale, y = s[2 * i + 1] * ProbScale;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const unsigned pair = pack(x, y);
        const int src = 8 * l + (g >> 1);
        const unsigned a = __shfl_sync(Full, pair, src);
        const unsigned b = __shfl_sync(Full, pair, src + 4);
        prob[j][i] = __byte_perm(a, b, g & 1 ? 0x7632 : 0x5410);
        x -= __half2float(__float2half_rn(x));
        y -= __half2float(__float2half_rn(y));
      }
    }

    // Transpose pairs from successive V rows locally to form the K axis.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        unsigned r[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const auto x = v[j][u];
          r[u] = i == 0 ? x.x : i == 1 ? x.y : i == 2 ? x.z : x.w;
        }
#pragma unroll
        for (int u = 0; u < 2; ++u)
          mma(acc[j * 4 + i], __byte_perm(r[0], r[1], 0x5410), __byte_perm(r[0], r[1], 0x7632),
              __byte_perm(r[2], r[3], 0x5410), __byte_perm(r[2], r[3], 0x7632),
              prob[u][0], prob[u][1]);
      }
    }
  }

  template <bool Split>
  __device__ __forceinline__ void finish(Partial part, __half* out, bool bad, int lane) {
    const int g = lane >> 2, h = (lane & 3) * 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int mask = 4; mask < 32; mask *= 2)
        sum[i] += __shfl_xor_sync(Full, sum[i], mask);
      sum[i] = bad ? CUDART_NAN_F : sum[i] * ProbScale;
      if (Split && g == 0) part.stats[h + i] = {maximum[i], sum[i]};
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float* x = &acc[i / 2][(i & 1) * 2];
      if constexpr (Split) {
        reinterpret_cast<float2*>(part.data)[i * 32 + lane] = {x[0], x[1]};
      } else {
        const int d = (i / 8) * 64 + g * 8 + i % 8;
        out[h * D + d] = __float2half(x[0] / sum[0]);
        out[(h + 1) * D + d] = __float2half(x[1] / sum[1]);
      }
    }
  }
};

// MHA and the per-head ablation. Each octet accumulates one quarter of
// a page, then merges its numerator with the other three at the end.
struct PerHead {
  float q[16], acc[16]{};
  float maximum, sum = 0;

  __device__ static void unpack(uint4 x, float* dst) {
    __half2 pairs[4];
    memcpy(pairs, &x, sizeof(x));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst[i * 2] = __low2float(pairs[i]);
      dst[i * 2 + 1] = __high2float(pairs[i]);
    }
  }

  __device__ explicit PerHead(const __half* query, int lane) : maximum(NegInf) {
#pragma unroll
    for (int j = 0; j < 2; ++j)
      unpack(reinterpret_cast<const uint4*>(query)[8 * j + (lane & 7)], q + 8 * j);
  }

  template <bool Tail, class View>
  __device__ __forceinline__ void update(View page, int count, int lane) {
    float s[4]{};
    uint4 v[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t = i * 4 + lane / 8;
      float k[16];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int idx = 8 * j + (lane & 7);
        unpack(Tail && t >= count ? uint4{} :
                   page.template load<true>(t, idx), k + 8 * j);
        v[i][j] = Tail && t >= count ? uint4{} :
            page.template load<false>(t, idx);
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) s[i] += k[j] * q[j];
#pragma unroll
      for (int mask = 1; mask < 8; mask *= 2) s[i] += __shfl_xor_sync(Full, s[i], mask);
      s[i] = Tail && t >= count ? NegInf : score(s[i]);
    }
    float m = fmaxf(maximum, fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])));
    m = fmaxf(m, __shfl_xor_sync(Full, m, 8));
    m = fmaxf(m, __shfl_xor_sync(Full, m, 16));
    const float scale = exp2f(maximum - m);
    maximum = m;
    sum *= scale;
#pragma unroll
    for (float& x : acc) x *= scale;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float w = exp2f(s[i] - m);
      sum += w;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float x[8];
        unpack(v[i][j], x);
#pragma unroll
        for (int u = 0; u < 8; ++u) acc[8 * j + u] += w * x[u];
      }
    }
  }

  template <bool Split>
  __device__ __forceinline__ void finish(Partial part, __half* out, bool bad, int lane) {
#pragma unroll
    for (int mask = 8; mask < 32; mask *= 2) {
      sum += __shfl_xor_sync(Full, sum, mask);
#pragma unroll
      for (float& x : acc) x += __shfl_xor_sync(Full, x, mask);
    }
    if (bad) sum = CUDART_NAN_F;
    if (Split && lane == 0) *part.stats = {maximum, sum};
    if (lane < 8) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int d = 64 * (j / 8) + lane * 8 + j % 8;
        if constexpr (Split) part.data[d] = acc[j];
        else out[d] = __float2half(acc[j] / sum);
      }
    }
  }
};

template <typename Tile, int Group, bool Split, class View, class Batch>
__global__ void paged_kernel(Batch p, float* scratch, int splits) {
  const int token = blockIdx.x;
  const int group = blockIdx.y;
  const int split = blockIdx.z;
  const int lane = threadIdx.x;
  const Row row = row_for(p, token);
  if (Split && split > 0 && split * Page >= row.visible) return;

  const int head = token * p.q_heads + group * Group;
  const int kv = group * Group / (p.q_heads / p.cache.kv_heads);
  const int stride = p.cache.kv_heads * D;
  const std::size_t offset = std::size_t(head) * D;
  Tile tile(p.q + offset, lane);
  bool bad = !row.visible;
  for (int page = split; page * Page < row.visible; page += splits) {
    const int id = row.table[page];
    if (unsigned(id) >= unsigned(p.cache.blocks)) {
      bad = true;
      break;
    }
    const int live = row.visible - page * Page;
    HalfPage fp;
    if constexpr (std::is_same_v<View, HalfPage>) {
      const std::size_t base = std::size_t(id) * Page * stride + kv * D;
      fp = {p.cache.keys + base, p.cache.values + base, stride};
    } else {
      const auto c = p.cache;
      if (!c.ring_pages || live - Page >= c.window) {
        const auto index = std::size_t(id) * c.kv_heads + kv;
        const View packed{c.records + index * kv_record_bytes(View::format)};
        if constexpr (View::format != KVFormat::kKivi) {
          if (live < Page) {
            tile.template update<true>(packed, live, lane);
            continue;
          }
        }
        tile.template update<false>(packed, Page, lane);
        continue;
      }
      const auto* k = kv_detail::recent_page(c, row.ring, page) + kv * D;
      fp = {k, k + kv_detail::plane_size(c), stride};
    }
    if (live >= Page) tile.template update<false>(fp, Page, lane);
    else tile.template update<true>(fp, live, lane);
  }
  Partial part{};
  if constexpr (Split)
    part = partial_at<Group>(scratch, p.tokens * p.q_heads, splits, head, split);
  tile.template finish<Split>(part, p.out + offset, bad, lane);
}

// One CTA per 64 output elements. Each warp computes one head's LSE
// weights, then streams a disjoint set of splits. The final order is fixed.
template <int Group, class Batch>
__global__ void reduce_lse(Batch p, float* scratch, int splits) {
  constexpr int Warps = 8;
  __shared__ float weights[Group][MaxSplits + 1];
  __shared__ float2 sums[Warps][32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int token = blockIdx.x, head = token * p.q_heads + blockIdx.y * Group;
  const int stripe = blockIdx.z;
  const auto part = partial_at<Group>(scratch, p.tokens * p.q_heads, splits, head, 0);
  const int n = min(splits, max(1, (row_for(p, token).visible + Page - 1) / Page));
  if (warp < Group) {
    float2 stats[MaxSplits / 32];
    float m = NegInf;
#pragma unroll
    for (int i = 0; i < MaxSplits / 32; ++i) {
      const int s = lane + 32 * i;
      stats[i] = s < n ? part.stats[s * Group + warp] : float2{NegInf, 0.f};
      m = fmaxf(m, stats[i].x);
    }
#pragma unroll
    for (int mask = 16; mask; mask /= 2) m = fmaxf(m, __shfl_xor_sync(Full, m, mask));
    float z = 0;
#pragma unroll
    for (auto& a : stats) {
      a.x = exp2f(a.x - m);
      z += a.x * a.y;
    }
#pragma unroll
    for (int mask = 16; mask; mask /= 2) z += __shfl_xor_sync(Full, z, mask);
    const float inv = 1.f / z;
#pragma unroll
    for (int i = 0; i < MaxSplits / 32; ++i)
      weights[warp][lane + i * 32] = stats[i].x * inv;
  }
  __syncthreads();
  const int h = 2 * (lane & 3);
  float2 val{};
  for (int s = warp; s < n; s += Warps) {
    const auto a = reinterpret_cast<const float2*>(part.data)[s * Group * D / 2 + stripe * 32 + lane];
    val.x += a.x * weights[Group == 1 ? 0 : h][s];
    val.y += a.y * weights[Group == 1 ? 0 : h + 1][s];
  }
  sums[warp][lane] = val;
  __syncthreads();
  if (!warp) {
#pragma unroll
    for (int i = 1; i < Warps; ++i) {
      val.x += sums[i][lane].x;
      val.y += sums[i][lane].y;
    }
    auto* out = p.out + std::size_t(head) * D;
    if constexpr (Group == 1) {
      reinterpret_cast<__half2*>(out)[stripe * 32 + lane] = __floats2half2_rn(val.x, val.y);
    } else {
      const int d = (stripe / 8) * 64 + (lane / 4) * 8 + stripe % 8;
      out[h * D + d] = __float2half(val.x);
      out[(h + 1) * D + d] = __float2half(val.y);
    }
  }
}

struct Plan {
  bool grouped;
  int splits;
  std::size_t bytes;
};

constexpr std::size_t PartialBytes = D * sizeof(float) + sizeof(float2);

// Stop partitioning when the query grid itself supplies enough warps.
// Grouped warps have eight times the output traffic per partial.
constexpr int split_target(bool grouped) { return grouped ? 640 : 1024; }

template <class Batch>
Plan plan(const Batch& p, Variant variant) {
  const int kv = p.cache.kv_heads;
  if (p.tokens <= 0 || p.q_heads <= 0 || p.q_heads > 32767 || p.tokens > INT_MAX / p.q_heads ||
      kv <= 0 || (p.q_heads != kv && p.q_heads != 8LL * kv) ||
      p.cache.blocks <= 0 || p.cache.blocks - 1 > INT_MAX / Page ||
      p.sequences <= 0 || p.sequences > INT_MAX / 2 ||
      (!p.cu_seqlens_q && p.tokens != p.sequences) ||
      p.table_stride <= 0 || p.table_stride > INT_MAX / Page - MaxSplits ||
      variant < Variant::kPerHead || variant > Variant::kAuto)
    throw std::invalid_argument("Invalid paged attention dimensions or variant");
  const bool grouped = kv != p.q_heads && variant >= Variant::kGrouped;
  int splits = 1;
  if (variant == Variant::kAuto || variant == Variant::kPerHeadSplit) {
    const int groups = p.tokens * (grouped ? kv : p.q_heads);
    splits = std::min({MaxSplits, (p.table_stride + 3) / 4,
                       1 + (split_target(grouped) - 1) / groups});
  }
  const auto bytes = splits == 1 ? 0 : std::size_t(p.tokens) * p.q_heads * splits * PartialBytes;
  return {grouped, splits, bytes};
}

using Range = kv_detail::Span;

template <typename Tile, int Group, class View = HalfPage, class Batch>
void launch(const Batch& p, float* scratch, int splits, cudaStream_t stream) {
  const dim3 grid(p.tokens, p.q_heads / Group, splits);
  if (splits == 1) {
    paged_kernel<Tile, Group, false, View><<<grid, 32, 0, stream>>>(p, scratch, splits);
  } else {
    paged_kernel<Tile, Group, true, View><<<grid, 32, 0, stream>>>(p, scratch, splits);
    BARYTE_CUDA_CHECK_LAST();
    reduce_lse<Group><<<dim3(grid.x, grid.y, D * Group / 64), 256, 0, stream>>>(p, scratch, splits);
  }
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace

std::size_t paged_attention_workspace_bytes(const Args& p) { return plan(p, p.variant).bytes; }

std::size_t paged_attention_max_workspace_bytes(int max_tokens, int q_heads, int kv_heads,
                                                int table_stride) {
  if (max_tokens <= 0 || kv_heads <= 0 || (q_heads != kv_heads && q_heads != 8LL * kv_heads) ||
      table_stride <= 0 || table_stride > INT_MAX / Page - MaxSplits)
    throw std::invalid_argument("Invalid paged attention scratch bound");
  const bool grouped = q_heads != kv_heads;
  const int splits = std::min(MaxSplits, (table_stride + 3) / 4);
  // Only batches of at most `most` tokens split, and tokens * splits never
  // exceeds tokens + most.
  const int most = (split_target(grouped) - 1) / (grouped ? kv_heads : q_heads);
  const int tokens = std::min(max_tokens, most);
  if (splits == 1 || tokens == 0) return 0;
  return std::size_t(std::min(tokens * splits, tokens + most)) * q_heads * PartialBytes;
}

void launch_paged_attention_f16(const Args& p, void* workspace, std::size_t bytes, cudaStream_t stream) {
  const Plan cfg = plan(p, p.variant);
  if (bytes < cfg.bytes || (cfg.bytes && (!workspace || !is_aligned(workspace, 16))) ||
      !p.q || !p.cache.keys || !p.cache.values || !p.out || !p.seq_lens || !p.block_tables ||
      !is_aligned(p.q, 16) || !is_aligned(p.out, 16) || !is_aligned(p.cache.keys, 16) ||
      !is_aligned(p.cache.values, 16) || !is_aligned(p.seq_lens, 4) ||
      !is_aligned(p.block_tables, 4) || !is_aligned(p.cu_seqlens_q, 4))
    throw std::invalid_argument("Insufficient scratch or invalid paged attention pointer");

  const auto plane = std::size_t(p.cache.blocks) * Page * p.cache.kv_heads * D * sizeof(__half);
  const auto rows = std::size_t(p.sequences) * sizeof(int);
  const Range out{p.out, std::size_t(p.tokens) * p.q_heads * D * sizeof(__half)};
  const Range tmp{workspace, cfg.bytes};
  if (out.overlaps(tmp)) throw std::invalid_argument("Paged attention output overlaps scratch");
  for (const auto dst : {out, tmp}) {
    if (dst.overlaps({p.q, out.bytes}) || dst.overlaps({p.cache.keys, plane}) ||
        dst.overlaps({p.cache.values, plane}) || dst.overlaps({p.block_tables, rows * p.table_stride}) ||
        dst.overlaps({p.seq_lens, rows}) ||
        (p.cu_seqlens_q && dst.overlaps({p.cu_seqlens_q, rows + sizeof(int)})))
      throw std::invalid_argument("Paged attention input overlaps output or scratch");
  }

  auto* scratch = static_cast<float*>(workspace);
  if (cfg.grouped) launch<Grouped, 8>(p, scratch, cfg.splits, stream);
  else launch<PerHead, 1>(p, scratch, cfg.splits, stream);
}

std::size_t quantized_attention_workspace_bytes(const QuantizedBatch& p) {
  kv_detail::validate(p);
  return plan(p, Variant::kAuto).bytes;
}

void launch_quantized_attention(const QuantizedBatch& batch, const __half* q, __half* out,
                                void* workspace, std::size_t bytes, cudaStream_t stream) {
  kv_detail::validate(batch);
  const auto cfg = plan(batch, Variant::kAuto);
  if (bytes < cfg.bytes || !kv_detail::aligned(q, 16))
    throw std::invalid_argument("Invalid quantized attention Q or scratch size");
  const auto n = std::size_t(batch.tokens) * batch.q_heads * D * sizeof(__half);
  kv_detail::validate_buffers(batch, {out, n}, {workspace, cfg.bytes}, {{q, n}}, false);
  const QuantizedArgs p{batch, q, out};
  auto* tmp = static_cast<float*>(workspace);
  auto run = [&]<KVFormat F>() {
    if (cfg.grouped) launch<Grouped, 8, kv_detail::PackedPage<F>>(p, tmp, cfg.splits, stream);
    else launch<PerHead, 1, kv_detail::PackedPage<F>>(p, tmp, cfg.splits, stream);
  };
  switch (p.cache.format) {
    case KVFormat::kInt8: run.template operator()<KVFormat::kInt8>(); break;
    case KVFormat::kInt4: run.template operator()<KVFormat::kInt4>(); break;
    case KVFormat::kKivi: run.template operator()<KVFormat::kKivi>(); break;
  }
}

}  // namespace baryte::kernels
