#include "kernels/sampling/select_token.h"

#include <stdexcept>

#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

using Sum = unsigned long long;  // probabilities in units of 2^-39 of the largest one, or counts
constexpr int kWarps = 16;
constexpr int kIdBits = 24;
constexpr unsigned kMaxId = (1u << kIdBits) - 1;

// Codes sort like the values they stand for. Both zeros share one, NaNs lie outside the infinities.
constexpr unsigned kNegInf = 0x03ff, kPosInf = 0xfc00;

__device__ __forceinline__ unsigned encode(__half x) {
  const unsigned h = __half_as_ushort(x);
  return h <= 0x8000 ? 0x8000 + (h & 0x7fff) : 0xffff - h;
}

__device__ __forceinline__ float decode(unsigned code) {
  return __half2float(__ushort_as_half(code >= 0x8000 ? code - 0x8000 : 0xffff - code));
}

struct Scratch {
  Sum bins[256];
  Sum sums[kWarps];
  Sum before;
  int found;
};

// One CTA scans one row, several times when sampling. Each warp owns a contiguous run of IDs.
struct Scan {
  const __half* x;
  int first, last;  // of the warp
  int warp, lane;
  Scratch& s;

  __device__ Scan(const __half* row, int vocab, Scratch& scratch)
      : x(row), warp(threadIdx.x / kWarpSize), lane(threadIdx.x % kWarpSize), s(scratch) {
    const int run = (vocab + kWarps * kWarpSize - 1) / (kWarps * kWarpSize) * kWarpSize;
    first = min(warp * run, vocab);
    last = min(first + run, vocab);
  }

  template <class Weight>
  __device__ __forceinline__ Sum warp_total(Weight weight) const {
    Sum total = 0;
    for (int i = first + lane; i < last; i += kWarpSize) total += weight(encode(x[i]));
#pragma unroll
    for (int d = 1; d < kWarpSize; d *= 2) total += __shfl_xor_sync(kFullWarpMask, total, d);
    return total;
  }

  // Inclusive prefix sum over the lanes of a warp.
  __device__ __forceinline__ Sum running(Sum v) const {
#pragma unroll
    for (int d = 1; d < kWarpSize; d *= 2) {
      const Sum up = __shfl_up_sync(kFullWarpMask, v, d);
      if (lane >= d) v += up;
    }
    return v;
  }

  template <class Weight>
  __device__ __forceinline__ Sum total(Weight weight) const {
    const Sum mine = warp_total(weight);
    if (!lane) s.sums[warp] = mine;
    __syncthreads();
    Sum all = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) all += s.sums[w];
    __syncthreads();
    return all;
  }

  // First ID, in ascending order, at which the running weight reaches a target within the total.
  template <class Weight>
  __device__ __forceinline__ int pick_id(Weight weight, Sum target) const {
    const Sum mine = warp_total(weight);
    if (!lane) s.sums[warp] = mine;
    __syncthreads();
    Sum before = 0;
    for (int w = 0; w < warp; ++w) before += s.sums[w];
    if (before < target && target <= before + mine) {
      for (int i = first + lane;; i += kWarpSize) {
        const Sum v = before + running(i < last ? weight(encode(x[i])) : 0);
        if (const unsigned mask = __ballot_sync(kFullWarpMask, v >= target)) {
          if (lane == __ffs(mask) - 1) s.found = i;
          break;
        }
        before = __shfl_sync(kFullWarpMask, v, kWarpSize - 1);
      }
    }
    __syncthreads();
    return s.found;
  }

  // Value, in descending order, at which the running weight reaches a target within the total, and the
  // weight of all larger values. Histograms the high byte of the codes, then the low byte in that bin.
  template <class Weight>
  __device__ __forceinline__ unsigned pick_value(Weight weight, Sum target, Sum& before) const {
    const int tid = threadIdx.x;
    unsigned code = 0;
    before = 0;
#pragma unroll
    for (int shift = 8; shift >= 0; shift -= 8) {
      if (tid < 256) s.bins[tid] = 0;
      __syncthreads();
      for (int i = first + lane; i < last; i += kWarpSize) {
        const unsigned c = encode(x[i]);
        if (!shift && c >> 8 != code) continue;
        if (const Sum w = weight(c)) atomicAdd(&s.bins[255 - (c >> shift & 255)], w);
      }
      __syncthreads();
      const Sum own = tid < 256 ? s.bins[tid] : 0;
      Sum v = running(own);
      if (lane == kWarpSize - 1) s.sums[warp] = v;
      __syncthreads();
      v += before;
      for (int w = 0; w < warp; ++w) v += s.sums[w];
      if (own && v - own < target && target <= v) {
        s.found = 255 - tid;
        s.before = v - own;
      }
      __syncthreads();
      code = code << 8 | unsigned(s.found);
      before = s.before;
      __syncthreads();
    }
    return code;
  }
};

__device__ __forceinline__ void keep_two(Sum& a, Sum& b, Sum c, Sum d) {
  b = max(min(a, c), max(b, d));
  a = max(a, c);
}

__global__ void select_token_kernel(const __half* logits, int vocab, const TokenRule* rules,
                                    std::int32_t* newest, SelectedToken* out) {
  __shared__ Scratch s;
  const TokenRule rule = rules[blockIdx.x];
  const Scan scan(logits + std::size_t(rule.row) * vocab, vocab, s);

  // Every lane keeps its two largest codes. It sees IDs in ascending order, so the first of equals stays.
  unsigned code[2] = {0, 0}, lowest = kPosInf;
  int id[2] = {0, 0};
  for (int i = scan.first + scan.lane; i < scan.last; i += kWarpSize) {
    const unsigned c = encode(scan.x[i]);
    lowest = min(lowest, c);
    if (c <= code[1]) continue;
    const bool best = c > code[0];
    code[1] = best ? code[0] : c;
    id[1] = best ? id[0] : i;
    if (best) code[0] = c, id[0] = i;
  }
  // From here on as one number with the inverted ID below the code, so that lower IDs win across lanes.
  Sum a = code[0] ? Sum(code[0]) << kIdBits | (kMaxId - id[0]) : 0;
  Sum b = code[1] ? Sum(code[1]) << kIdBits | (kMaxId - id[1]) : 0;
#pragma unroll
  for (int d = kWarpSize / 2; d; d /= 2)
    keep_two(a, b, __shfl_down_sync(kFullWarpMask, a, d), __shfl_down_sync(kFullWarpMask, b, d));
  if (!scan.lane) {
    s.bins[scan.warp] = a;
    s.bins[scan.warp + kWarps] = b;
  }
  bool bad = __syncthreads_or(lowest < kNegInf);
  a = b = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) keep_two(a, b, s.bins[w], s.bins[w + kWarps]);
  __syncthreads();
  const unsigned best = unsigned(a >> kIdBits);
  bad |= best >= kPosInf || best <= kNegInf;

  int token = bad ? -1 : int(kMaxId - (a & kMaxId));
  if (token >= 0 && rule.temperature > 0.0f) {
    const float peak = decode(best);
    const auto mass = [=](unsigned c) {
      return Sum(expf((decode(c) - peak) / rule.temperature) * 0x1p39f);
    };
    const auto one = [](unsigned c) { return Sum(c > kNegInf); };
    Sum kept, before;
    bool ranked = false;
    if (rule.top_k > 0 && Sum(rule.top_k) < scan.total(one)) {
      const unsigned cut = scan.pick_value(one, rule.top_k, before);
      kept = (rule.top_k - before) * mass(cut) +
             scan.total([=](unsigned c) { return c > cut ? mass(c) : Sum(0); });
      ranked = true;
    } else {
      kept = scan.total(mass);
    }
    if (rule.top_p < 1.0f) {
      const Sum share = max(Sum(ceil(double(rule.top_p) * double(kept))), Sum(1));
      const Sum each = mass(scan.pick_value(mass, share, before));
      kept = before + (share - before + each - 1) / each * each;
      ranked = true;
    }
    const Sum target = min(Sum(rule.draw * double(kept)) + 1, kept);
    if (ranked) {
      const unsigned value = scan.pick_value(mass, target, before);
      token = scan.pick_id([=](unsigned c) { return Sum(c == value); },
                           (target - before - 1) / mass(value) + 1);
    } else {
      token = scan.pick_id(mass, target);
    }
  }
  if (threadIdx.x) return;
  out[blockIdx.x] = {token,
                     {int(kMaxId - (a & kMaxId)), b ? int(kMaxId - (b & kMaxId)) : -1},
                     {decode(best), b ? decode(unsigned(b >> kIdBits)) : -CUDART_INF_F}};
  if (rule.slot >= 0) newest[rule.slot] = token;
}

}  // namespace

void launch_select_tokens_f16(const __half* logits, int vocab, const TokenRule* rules, int count,
                              std::int32_t* newest, SelectedToken* out, cudaStream_t stream) {
  if (vocab < 1 || vocab > int(kMaxId) || count < 0)
    throw std::invalid_argument("Invalid token selection dimensions");
  if (!count) return;
  if (!logits || !rules || !out) throw std::invalid_argument("Null token selection buffer");
  select_token_kernel<<<count, kWarps * kWarpSize, 0, stream>>>(logits, vocab, rules, newest, out);
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace baryte::kernels
