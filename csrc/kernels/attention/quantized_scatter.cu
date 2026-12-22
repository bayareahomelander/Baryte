#include "kernels/attention/kv_page.cuh"
#include "kernels/elementwise/qk_transform.cuh"

#include <cmath>

namespace baryte::kernels {
namespace {

using namespace kv_detail;

struct Affine {
  float step;
  float minimum;

  __device__ Affine(float lo, float hi, int levels, bool bad) {
    minimum = bad ? CUDART_NAN_F : lo;
    const float exact = (hi - lo) / levels;
    step = __half2float(__float2half_rn(exact));
    // Keep the top code finite even when a rounded-up scale overshoots.
    if (step * levels + lo > 65504.f) step = __half2float(__float2half_rd(exact));
    if (hi > lo && !step) step = 0x1p-24f;
  }

  __device__ unsigned code(float x, int levels) const {
    if (!step || !isfinite(minimum)) return 0;
    return min(levels, max(0, __float2int_rn((x - minimum) / step)));
  }
};

// Four adjacent lanes supply (even,odd) pairs to one packed word.
template <int Bits>
__device__ __forceinline__ void store_codes(std::uint8_t* dst, int pair, float2 x,
                                            Affine even, Affine odd) {
  constexpr int levels = (1 << Bits) - 1;
  unsigned a = even.code(x.x, levels) << (Bits * (pair % 4));
  unsigned b = odd.code(x.y, levels) << (Bits * (pair % 4));
#pragma unroll
  for (int i = 1; i < 4; i *= 2) {
    a |= __shfl_xor_sync(kFullWarpMask, a, i);
    b |= __shfl_xor_sync(kFullWarpMask, b, i);
  }
  if (pair % 4 == 0) {
    if constexpr (Bits == 4) reinterpret_cast<unsigned*>(dst)[pair / 4] = a | (b << 16);
    else reinterpret_cast<uint2*>(dst)[pair / 4] = {a, b};
  }
}

template <int Bits>
__device__ __forceinline__ void store_token(std::uint8_t* codes, __half2* params, int t,
                                           int lane, __half2 a, __half2 b) {
  const auto x = __half22float2(a), y = __half22float2(b);
  float lo = fminf(fminf(x.x, x.y), fminf(y.x, y.y));
  float hi = fmaxf(fmaxf(x.x, x.y), fmaxf(y.x, y.y));
  const bool bad = __any_sync(kFullWarpMask, !isfinite(x.x + x.y + y.x + y.y));
#pragma unroll
  for (int i = 16; i; i /= 2) {
    lo = fminf(lo, __shfl_xor_sync(kFullWarpMask, lo, i));
    hi = fmaxf(hi, __shfl_xor_sync(kFullWarpMask, hi, i));
  }
  const Affine p(lo, hi, (1 << Bits) - 1, bad);
  if (!lane) params[t] = __floats2half2_rn(p.step, p.minimum);
  auto* dst = codes + t * Width * Bits / 8;
  store_codes<Bits>(dst, lane, x, p, p);
  store_codes<Bits>(dst, lane + 32, y, p, p);
}

// The CTA owning the last append to a page also publishes its channel
// parameters. No global barrier, atomics or extra per-step packing launch.
__device__ void seal_keys(const __half* keys, int stride, std::uint8_t* record, int pair) {
  float2 lo{CUDART_INF_F, CUDART_INF_F}, hi{-CUDART_INF_F, -CUDART_INF_F};
  float2 x[Rows];
  bool bad = false;
#pragma unroll
  for (int t = 0; t < Rows; ++t) {
    x[t] = __half22float2(reinterpret_cast<const __half2*>(keys + t * stride)[pair]);
    bad |= !isfinite(x[t].x + x[t].y);
    lo = {fminf(lo.x, x[t].x), fminf(lo.y, x[t].y)};
    hi = {fmaxf(hi.x, x[t].x), fmaxf(hi.y, x[t].y)};
  }
  const Affine a(lo.x, hi.x, 15, bad), b(lo.y, hi.y, 15, bad);
  auto* params = reinterpret_cast<__half2*>(record + Rows * Width);
  params[pair] = __floats2half2_rn(a.step, b.step);
  params[pair + Width / 2] = __floats2half2_rn(a.minimum, b.minimum);
#pragma unroll
  for (int t = 0; t < Rows; ++t)
    store_codes<4>(record + t * Width / 2, pair, x[t], a, b);
}

template <int Bits, bool Kivi>
__device__ __forceinline__ void append(QuantizedKV cache, __half* recent, int id, int t,
                                       int h, int lane, __half2 a, __half2 b,
                                       __half2 v0, __half2 v1) {
  constexpr int plane = Rows * Width * Bits / 8;
  const int index = (t * cache.kv_heads + h) * 64 + lane;
  if (recent) {
    auto* k = reinterpret_cast<__half2*>(recent);
    auto* v = reinterpret_cast<__half2*>(recent + plane_size(cache));
    k[index] = a;
    k[index + 32] = b;
    v[index] = v0;
    v[index + 32] = v1;
  }
  auto* record = cache.records + (std::size_t(id) * cache.kv_heads + h) * kv_record_bytes(cache.format);
  auto* params = reinterpret_cast<__half2*>(record + 2 * plane);
  if constexpr (!Kivi) store_token<Bits>(record, params, t, lane, a, b);
  store_token<Bits>(record + plane, params + (Kivi ? Width : Rows), t, lane, v0, v1);
}

template <bool PerHead, int Rounds>
__global__ void quantized_scatter_kernel(QuantizedScatter p) {
  const auto batch = p.batch;
  const auto cache = batch.cache;
  const int token = blockIdx.x, task = blockIdx.y;
  const int kv = cache.kv_heads, q = batch.q_heads, stride = (q + 2 * kv) * Width;
  const int q_tasks = PerHead ? q : 1;
  const bool query = task < q_tasks;
  const int first = PerHead ? (query ? task : task - q_tasks) : threadIdx.x / 32;
  const auto row = row_for(batch, token);
  const int page = (row.visible - 1) / Rows, t = (row.visible - 1) % Rows;
  const int id = row.table ? row.table[page] : -1;
  const bool valid = unsigned(id) < unsigned(cache.blocks);
  if (query) {
    const auto pos = p.positions[token];
    auto* dst = reinterpret_cast<__half2*>(p.q_out + std::size_t(token) * q * Width);
    norm_detail::transform<PerHead, Rounds>(
        p.qkv + std::size_t(token) * stride, p.q_weight, p.tables, pos, first, q, p.eps,
        valid && pos >= 0 && pos < p.tables.max_seq_len,
        [=](int h, int lane, __half2 a, __half2 b) {
          dst[h * 64 + lane] = a;
          dst[h * 64 + lane + 32] = b;
        });
    return;
  }
  if (!valid) return;
  const bool kivi = cache.format == KVFormat::kKivi;
  if (kivi && t && token != row.begin) return;
  const int count = kivi ? min(Rows - t, row.end - token) : 1;
  auto* recent = cache.ring_pages ? recent_page(cache, row.ring, page) : nullptr;
  for (int i = 0; i < count; ++i) {
    const auto pos = p.positions[token + i];
    // Poison the invalid Key. Returning here would leave a stale hole in
    // the ring and skip later valid tokens owned by this same CTA.
    const auto* input = p.qkv + std::size_t(token + i) * stride + q * Width;
    norm_detail::transform<PerHead, Rounds>(
        input, p.k_weight, p.tables, pos, first, kv, p.eps,
        pos >= 0 && pos < p.tables.max_seq_len,
        [=](int h, int lane, __half2 a, __half2 b) {
          auto* v = reinterpret_cast<const __half2*>(input + (kv + h) * Width);
          if (kivi)
            append<4, true>(cache, recent, id, t + i, h, lane, a, b, v[lane], v[lane + 32]);
          else if (cache.format == KVFormat::kInt4)
            append<4, false>(cache, recent, id, t, h, lane, a, b, v[lane], v[lane + 32]);
          else
            append<8, false>(cache, recent, id, t, h, lane, a, b, v[lane], v[lane + 32]);
        });
    // Protect the full-width normalization reduction buffer across tokens.
    if constexpr (!PerHead) __syncthreads();
  }
  if (kivi && t + count == Rows) {
    __syncthreads();
    const int base = PerHead ? first : 0;
    for (int j = threadIdx.x; j < (PerHead ? 1 : kv) * 64; j += blockDim.x) {
      const int h = base + j / 64;
      auto* record = cache.records + (std::size_t(id) * kv + h) * kv_record_bytes(KVFormat::kKivi);
      seal_keys(recent + h * Width, kv * Width, record, j % 64);
    }
  }
}

}  // namespace

void launch_quantized_scatter(const QuantizedScatter& p, cudaStream_t stream) {
  const auto b = p.batch;
  validate(b);
  const int q = b.q_heads, kv = b.cache.kv_heads;
  if ((!p.per_head && q > 32) || !std::isfinite(p.eps) || p.eps < 0 ||
      p.tables.rotary_dim != Width || p.tables.max_seq_len <= 0 ||
      p.tables.max_seq_len > INT64_MAX / (Width * 2) ||
      !aligned(p.qkv, 4) || !aligned(p.q_weight, 4) || !aligned(p.k_weight, 4) ||
      !aligned(p.positions, 8) || !aligned(p.tables.cos_table, 8) || !aligned(p.tables.sin_table, 8))
    throw std::invalid_argument("Invalid quantized QK scatter inputs");
  constexpr auto head = Width * sizeof(__half);
  const auto rope = p.tables.max_seq_len * sizeof(float) * (Width / 2);
  validate_buffers(b, {p.q_out, head * b.tokens * q}, {},
                   {{p.qkv, head * b.tokens * (q + 2 * kv)}, {p.positions, sizeof(*p.positions) * b.tokens},
                    {p.q_weight, head * (p.per_head ? 1 : q)}, {p.k_weight, head * (p.per_head ? 1 : kv)},
                    {p.tables.cos_table, rope}, {p.tables.sin_table, rope}}, true);
  const dim3 grid(b.tokens, p.per_head ? q + kv : 2);
  if (p.per_head)
    quantized_scatter_kernel<true, 1><<<grid, 32, 0, stream>>>(p);
  else if (q <= 8)
    quantized_scatter_kernel<false, 1><<<grid, 32 * q, 0, stream>>>(p);
  else if (q <= 16)
    quantized_scatter_kernel<false, 2><<<grid, 256, 0, stream>>>(p);
  else
    quantized_scatter_kernel<false, 4><<<grid, 256, 0, stream>>>(p);
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace baryte::kernels
