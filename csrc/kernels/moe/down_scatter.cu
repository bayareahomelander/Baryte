#include "kernels/moe/down_scatter.h"

#include <cstring>
#include <stdexcept>

#include "kernels/common/cuda_utils.cuh"
#include "kernels/moe/down_scatter.cuh"

namespace baryte::kernels {
namespace down_scatter {
namespace {

__global__ void __launch_bounds__(256)
zero_accum_kernel(float* __restrict__ accum, const int* __restrict__ total, int capacity,
                  std::int64_t numel) {
  const int live = *total;
  if (live <= 0 || live > capacity) return;
  const std::int64_t vec_count = numel >> 2;
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  const std::int64_t tid =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  float4* accum4 = reinterpret_cast<float4*>(accum);
  const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
  for (std::int64_t i = tid; i < vec_count; i += stride) {
    accum4[i] = zero4;
  }
  const std::int64_t tail_base = vec_count << 2;
  for (std::int64_t i = tail_base + tid; i < numel; i += stride) {
    accum[i] = 0.f;
  }
}

template <bool AlignedOut>
__global__ void __launch_bounds__(256)
cast_f32_to_f16_kernel(const float* __restrict__ accum, __half* __restrict__ out,
                       const int* __restrict__ total, int capacity, std::int64_t numel) {
  const int live = *total;
  if (live <= 0 || live > capacity) return;
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  const std::int64_t tid =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (AlignedOut) {
    const std::int64_t vec_count = numel >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(accum);
    uint2* dst4 = reinterpret_cast<uint2*>(out);
    for (std::int64_t i = tid; i < vec_count; i += stride) {
      const float4 v = src4[i];
      const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
      const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
      uint2 packed;
      memcpy(&packed.x, &h0, sizeof(packed.x));
      memcpy(&packed.y, &h1, sizeof(packed.y));
      dst4[i] = packed;
    }
    const std::int64_t tail_base = vec_count << 2;
    for (std::int64_t i = tail_base + tid; i < numel; i += stride) {
      out[i] = __float2half_rn(accum[i]);
    }
  } else {
    for (std::int64_t i = tid; i < numel; i += stride) {
      out[i] = __float2half_rn(accum[i]);
    }
  }
}

// Deterministic Pass 2: sum the 8 routing slots [0..7] in strict ascending
// slot order for each token and hidden column, then round once to FP16.
template <bool Vec4>
__global__ void __launch_bounds__(64)
segmented_reduce_kernel(const float* __restrict__ partial, __half* __restrict__ out,
                        const int* __restrict__ total, int capacity, int tokens, int hidden) {
  const int live = *total;
  if (live <= 0 || live > capacity) return;
  if constexpr (Vec4) {
    const int h_vec = hidden >> 2;
    const int v = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= h_vec) return;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    uint2* out4 = reinterpret_cast<uint2*>(out);
    const std::int64_t slot_stride = h_vec;
    for (int t = static_cast<int>(blockIdx.y); t < tokens; t += static_cast<int>(gridDim.y)) {
      const std::int64_t base = static_cast<std::int64_t>(t) * 8 * slot_stride + v;
      float4 acc = p4[base];
#pragma unroll
      for (int s = 1; s < 8; ++s) {
        const float4 val = p4[base + static_cast<std::int64_t>(s) * slot_stride];
        acc.x += val.x;
        acc.y += val.y;
        acc.z += val.z;
        acc.w += val.w;
      }
      const __half2 h0 = __float22half2_rn(make_float2(acc.x, acc.y));
      const __half2 h1 = __float22half2_rn(make_float2(acc.z, acc.w));
      uint2 packed;
      memcpy(&packed.x, &h0, sizeof(packed.x));
      memcpy(&packed.y, &h1, sizeof(packed.y));
      out4[static_cast<std::int64_t>(t) * slot_stride + v] = packed;
    }
  } else {
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    const std::int64_t slot_stride = hidden;
    for (int t = static_cast<int>(blockIdx.y); t < tokens; t += static_cast<int>(gridDim.y)) {
      const std::int64_t base = static_cast<std::int64_t>(t) * 8 * slot_stride + col;
      float acc = partial[base];
#pragma unroll
      for (int s = 1; s < 8; ++s) {
        acc += partial[base + static_cast<std::int64_t>(s) * slot_stride];
      }
      out[static_cast<std::int64_t>(t) * slot_stride + col] = __float2half_rn(acc);
    }
  }
}

int elem_blocks(std::int64_t work_items, int threads) {
  const std::int64_t needed = (work_items + threads - 1) / threads;
  const std::int64_t cap = static_cast<std::int64_t>(16) * sm_count();
  const std::int64_t clamped = needed < 1 ? 1 : (needed > cap ? cap : needed);
  return static_cast<int>(clamped);
}

}  // namespace

void launch_zero_accum(const Params& p, cudaStream_t stream) {
  const std::int64_t numel = static_cast<std::int64_t>(p.tokens) * p.hidden;
  const std::int64_t work = (numel + 3) >> 2;
  zero_accum_kernel<<<elem_blocks(work, 256), 256, 0, stream>>>(
      p.scratch, p.total, p.capacity, numel);
  BARYTE_CUDA_CHECK_LAST();
}

void launch_cast_out(const Params& p, cudaStream_t stream) {
  const std::int64_t numel = static_cast<std::int64_t>(p.tokens) * p.hidden;
  if (is_aligned(p.out, 8)) {
    const std::int64_t work = (numel + 3) >> 2;
    cast_f32_to_f16_kernel<true><<<elem_blocks(work, 256), 256, 0, stream>>>(
        p.scratch, p.out, p.total, p.capacity, numel);
  } else {
    cast_f32_to_f16_kernel<false><<<elem_blocks(numel, 256), 256, 0, stream>>>(
        p.scratch, p.out, p.total, p.capacity, numel);
  }
  BARYTE_CUDA_CHECK_LAST();
}

void launch_segmented_reduce(const Params& p, cudaStream_t stream) {
  const unsigned gy = static_cast<unsigned>(p.tokens < 65535 ? p.tokens : 65535);
  if ((p.hidden & 3) == 0 && is_aligned(p.out, 8)) {
    const unsigned h_vec = static_cast<unsigned>(p.hidden >> 2);
    const dim3 grid((h_vec + 63u) / 64u, gy);
    segmented_reduce_kernel<true><<<grid, 64, 0, stream>>>(
        p.scratch, p.out, p.total, p.capacity, p.tokens, p.hidden);
  } else {
    const dim3 grid((static_cast<unsigned>(p.hidden) + 63u) / 64u, gy);
    segmented_reduce_kernel<false><<<grid, 64, 0, stream>>>(
        p.scratch, p.out, p.total, p.capacity, p.tokens, p.hidden);
  }
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace down_scatter

std::size_t moe_down_scatter_workspace_bytes(std::int64_t tokens, std::int64_t hidden,
                                             MoeDownReduceMode mode) {
  if (tokens < 0 || hidden < 1) {
    throw std::invalid_argument("moe_down_scatter_workspace_bytes invalid tokens or hidden size");
  }
  if (mode != MoeDownReduceMode::kAtomic && mode != MoeDownReduceMode::kDeterministic) {
    throw std::invalid_argument("moe_down_scatter_workspace_bytes invalid reduction mode");
  }
  if (tokens == 0) return 0u;
  const std::size_t mult = (mode == MoeDownReduceMode::kDeterministic) ? 8u : 1u;
  const std::size_t elems = checked_mul_size(
      checked_mul_size(static_cast<std::size_t>(tokens), mult,
                       "moe_down_scatter workspace row overflow"),
      static_cast<std::size_t>(hidden), "moe_down_scatter workspace element overflow");
  return checked_mul_size(elems, sizeof(float), "moe_down_scatter workspace byte overflow");
}

void launch_moe_w4a16_down_scatter(const MoeDownScatter& args, cudaStream_t stream) {
  const auto p = down_scatter::prepare(args);
  if (p.rows == 0) return;
  const bool aligned = (p.intermediate % 128 == 0) && is_aligned(p.x, 16);
  const bool det = (p.mode == MoeDownReduceMode::kDeterministic);
  if (p.zeros) {
    if (det) {
      if (aligned) down_scatter::launch_mode<true, true, true, 4>(p, stream);
      else down_scatter::launch_mode<true, false, true, 4>(p, stream);
    } else {
      if (aligned) down_scatter::launch_mode<true, true, false, 4>(p, stream);
      else down_scatter::launch_mode<true, false, false, 4>(p, stream);
    }
  } else {
    if (det) {
      if (aligned) down_scatter::launch_mode<false, true, true, 4>(p, stream);
      else down_scatter::launch_mode<false, false, true, 4>(p, stream);
    } else {
      if (aligned) down_scatter::launch_mode<false, true, false, 4>(p, stream);
      else down_scatter::launch_mode<false, false, false, 4>(p, stream);
    }
  }
}

}  // namespace baryte::kernels
