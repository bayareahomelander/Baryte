#include "kernels/moe/ref_moe.h"

#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/elementwise/swiglu.h"
#include "kernels/linear/cublas_gemm.h"

namespace baryte::kernels {
namespace {

constexpr int kDefaultBlockSize = 256;
constexpr std::int64_t kMaxSmemExperts = 4096;

void ensure_device_bytes(DeviceBuffer& buf, std::size_t required_bytes) {
  if (required_bytes > buf.size_bytes()) {
    buf.allocate(required_bytes);
  }
}

struct ValIdx {
  float val;
  std::int32_t idx;
};

__device__ __forceinline__ bool is_better(const ValIdx& a, const ValIdx& b) {
  if (a.idx < 0) {
    return false;
  }
  if (b.idx < 0) {
    return true;
  }
  return (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
}

__device__ __forceinline__ ValIdx warp_reduce_argmax(ValIdx best) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    ValIdx other;
    other.val = __shfl_down_sync(kFullWarpMask, best.val, offset);
    other.idx = __shfl_down_sync(kFullWarpMask, best.idx, offset);
    if (is_better(other, best)) {
      best = other;
    }
  }
  return best;
}

template <int kNumWarps>
__device__ __forceinline__ ValIdx block_reduce_argmax(ValIdx best, float (&smem_val)[kNumWarps],
                                                      std::int32_t (&smem_idx)[kNumWarps]) {
  best = warp_reduce_argmax(best);
  if constexpr (kNumWarps == 1) {
    static_cast<void>(smem_val);
    static_cast<void>(smem_idx);
    best.val = __shfl_sync(kFullWarpMask, best.val, 0);
    best.idx = __shfl_sync(kFullWarpMask, best.idx, 0);
    return best;
  } else {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid >> 5;
    if (lane == 0) {
      smem_val[warp_id] = best.val;
      smem_idx[warp_id] = best.idx;
    }
    __syncthreads();

    ValIdx res{smem_val[0], smem_idx[0]};
#pragma unroll
    for (int w = 1; w < kNumWarps; ++w) {
      const ValIdx other{smem_val[w], smem_idx[w]};
      if (is_better(other, res)) {
        res = other;
      }
    }
    __syncthreads();
    return res;
  }
}

struct RefMoeScratchLayout {
  std::size_t router_off{0};
  std::size_t topk_w_off{0};
  std::size_t topk_id_off{0};
  std::size_t grouped_id_off{0};
  std::size_t grouped_w_off{0};
  std::size_t accum_off{0};
  std::size_t expert_io_off{0};
  std::size_t expert_gate_off{0};
  std::size_t expert_up_off{0};
  std::size_t total_bytes{0};
};

RefMoeScratchLayout compute_ref_moe_scratch_layout(std::int64_t num_tokens,
                                                   std::int64_t hidden_size,
                                                   std::int64_t moe_intermediate_size,
                                                   std::int64_t num_experts, std::int64_t top_k) {
  constexpr std::int64_t kInt32Max = (std::numeric_limits<std::int32_t>::max)();
  BARYTE_CHECK(num_tokens >= 0,
               "ref_moe_device_scratch_bytes: num_tokens must be non-negative");
  BARYTE_CHECK(hidden_size > 0, "ref_moe_device_scratch_bytes: hidden_size must be positive");
  BARYTE_CHECK(moe_intermediate_size > 0,
               "ref_moe_device_scratch_bytes: moe_intermediate_size must be positive");
  BARYTE_CHECK(num_experts > 0, "ref_moe_device_scratch_bytes: num_experts must be positive");
  BARYTE_CHECK(top_k > 0 && top_k <= num_experts,
               "ref_moe_device_scratch_bytes: top_k must satisfy 1 <= top_k <= num_experts");
  BARYTE_CHECK(num_tokens <= kInt32Max && num_experts <= kInt32Max,
               "ref_moe_device_scratch_bytes: num_tokens and num_experts must fit in int32");

  RefMoeScratchLayout layout{};
  if (num_tokens == 0) {
    return layout;
  }

  const std::size_t t = static_cast<std::size_t>(num_tokens);
  const std::size_t h = static_cast<std::size_t>(hidden_size);
  const std::size_t inter = static_cast<std::size_t>(moe_intermediate_size);
  const std::size_t e = static_cast<std::size_t>(num_experts);
  const std::size_t k = static_cast<std::size_t>(top_k);

  const std::size_t tk =
      checked_mul_size(t, k, "ref_moe_device_scratch_bytes: num_tokens * top_k overflow");
  BARYTE_CHECK(tk <= static_cast<std::size_t>(kInt32Max),
               "ref_moe_device_scratch_bytes: num_tokens * top_k must fit in int32");

  const std::size_t te =
      checked_mul_size(t, e, "ref_moe_device_scratch_bytes: num_tokens * num_experts overflow");
  const std::size_t th =
      checked_mul_size(t, h, "ref_moe_device_scratch_bytes: num_tokens * hidden_size overflow");
  const std::size_t ti = checked_mul_size(
      t, inter, "ref_moe_device_scratch_bytes: num_tokens * moe_intermediate_size overflow");

  auto align_bytes = [](std::size_t bytes) {
    return checked_align_up(bytes, kDefaultDeviceAlignment,
                            "ref_moe_device_scratch_bytes: alignment overflow");
  };

  const std::size_t router_bytes =
      align_bytes(checked_mul_size(te, sizeof(__half), "ref_moe: router_logits bytes overflow"));
  const std::size_t topk_w_bytes =
      align_bytes(checked_mul_size(tk, sizeof(float), "ref_moe: topk_weights bytes overflow"));
  const std::size_t topk_id_bytes = align_bytes(
      checked_mul_size(tk, sizeof(std::int32_t), "ref_moe: topk_ids bytes overflow"));
  const std::size_t hidden_f16_bytes =
      align_bytes(checked_mul_size(th, sizeof(__half), "ref_moe: hidden f16 bytes overflow"));
  const std::size_t inter_f16_bytes = align_bytes(
      checked_mul_size(ti, sizeof(__half), "ref_moe: intermediate f16 bytes overflow"));
  const std::size_t accum_f32_bytes =
      align_bytes(checked_mul_size(th, sizeof(float), "ref_moe: accum_f32 bytes overflow"));

  // Phase 1 (Routing): router_logits + topk_weights + topk_ids
  std::size_t off_route = 0;
  layout.router_off = off_route;
  off_route = checked_add_size(off_route, router_bytes, "ref_moe: routing layout overflow");
  layout.topk_w_off = off_route;
  off_route = checked_add_size(off_route, topk_w_bytes, "ref_moe: routing layout overflow");
  layout.topk_id_off = off_route;
  off_route = checked_add_size(off_route, topk_id_bytes, "ref_moe: routing layout overflow");

  // Phase 2 (Expert loop, completely disjoint in time from Phase 1):
  // grouped_token_ids + grouped_weights + accum_f32 + expert_in/out (aliased) + expert_gate + up
  std::size_t off_exec = 0;
  layout.grouped_id_off = off_exec;
  off_exec = checked_add_size(off_exec, topk_id_bytes, "ref_moe: expert layout overflow");
  layout.grouped_w_off = off_exec;
  off_exec = checked_add_size(off_exec, topk_w_bytes, "ref_moe: expert layout overflow");
  layout.accum_off = off_exec;
  off_exec = checked_add_size(off_exec, accum_f32_bytes, "ref_moe: expert layout overflow");
  layout.expert_io_off = off_exec;
  off_exec = checked_add_size(off_exec, hidden_f16_bytes, "ref_moe: expert layout overflow");
  layout.expert_gate_off = off_exec;
  off_exec = checked_add_size(off_exec, inter_f16_bytes, "ref_moe: expert layout overflow");
  layout.expert_up_off = off_exec;
  off_exec = checked_add_size(off_exec, inter_f16_bytes, "ref_moe: expert layout overflow");

  layout.total_bytes = (std::max)(off_route, off_exec);
  return layout;
}

template <int kBlockSize>
__global__ void ref_topk_softmax_f16_smem_kernel(const __half* __restrict__ router_logits,
                                                 float* __restrict__ topk_weights,
                                                 std::int32_t* __restrict__ topk_ids,
                                                 std::int64_t num_tokens, std::int32_t num_experts,
                                                 std::int32_t top_k, bool norm_topk_prob) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  extern __shared__ float s_probs[];
  __shared__ float smem_val[kNumWarps];
  __shared__ std::int32_t smem_idx[kNumWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t experts_stride = static_cast<std::int64_t>(num_experts);
  const std::int64_t topk_stride = static_cast<std::int64_t>(top_k);

  for (std::int64_t t = static_cast<std::int64_t>(blockIdx.x); t < num_tokens;
       t += static_cast<std::int64_t>(gridDim.x)) {
    const __half* row_logits = router_logits + t * experts_stride;
    float* row_weights = topk_weights + t * topk_stride;
    std::int32_t* row_ids = topk_ids + t * topk_stride;

    float local_max = -CUDART_INF_F;
    for (std::int32_t e = tid; e < num_experts; e += kBlockSize) {
      const float v = __half2float(row_logits[e]);
      local_max = max_propagate_nan(local_max, v);
    }
    const float max_val = block_reduce_max_propagate_nan<kNumWarps>(local_max, smem_val);

    // Propagate NaN on any NaN, any +inf, or all -inf row; preserve valid (-inf + finite) rows.
    if (!isfinite(max_val)) {
      for (std::int32_t k = tid; k < top_k; k += kBlockSize) {
        row_weights[k] = CUDART_NAN_F;
        row_ids[k] = k;
      }
      __syncthreads();
      continue;
    }

    float local_sum = 0.0f;
    for (std::int32_t e = tid; e < num_experts; e += kBlockSize) {
      const float p = expf(__half2float(row_logits[e]) - max_val);
      s_probs[e] = p;
      local_sum += p;
    }
    const float sum_exp = block_reduce_sum<kNumWarps>(local_sum, smem_val);

    if (!isfinite(sum_exp) || sum_exp <= 0.0f) {
      for (std::int32_t k = tid; k < top_k; k += kBlockSize) {
        row_weights[k] = CUDART_NAN_F;
        row_ids[k] = k;
      }
      __syncthreads();
      continue;
    }

    for (std::int32_t e = tid; e < num_experts; e += kBlockSize) {
      s_probs[e] = s_probs[e] / sum_exp;
    }
    __syncthreads();

    float topk_sum = 0.0f;
    for (std::int32_t k = 0; k < top_k; ++k) {
      ValIdx local_best{-1.0f, -1};
      for (std::int32_t e = tid; e < num_experts; e += kBlockSize) {
        const float p = s_probs[e];
        if (p >= 0.0f) {
          const ValIdx cand{p, e};
          if (is_better(cand, local_best)) {
            local_best = cand;
          }
        }
      }
      const ValIdx best = block_reduce_argmax<kNumWarps>(local_best, smem_val, smem_idx);
      if (tid == 0) {
        row_weights[k] = best.val;
        row_ids[k] = best.idx;
        if (best.idx >= 0) {
          s_probs[best.idx] = -1.0f;
        }
      }
      topk_sum += best.val;
      __syncthreads();
    }

    if (norm_topk_prob) {
      for (std::int32_t k = tid; k < top_k; k += kBlockSize) {
        row_weights[k] = row_weights[k] / topk_sum;
      }
    }
  }
}

template <int kBlockSize>
__global__ void ref_topk_softmax_f16_fallback_kernel(const __half* __restrict__ router_logits,
                                                     float* __restrict__ topk_weights,
                                                     std::int32_t* __restrict__ topk_ids,
                                                     std::int64_t num_tokens,
                                                     std::int64_t num_experts, std::int64_t top_k,
                                                     bool norm_topk_prob) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float smem_val[kNumWarps];
  __shared__ std::int32_t smem_idx[kNumWarps];

  const int tid = static_cast<int>(threadIdx.x);

  for (std::int64_t t = static_cast<std::int64_t>(blockIdx.x); t < num_tokens;
       t += static_cast<std::int64_t>(gridDim.x)) {
    const __half* row_logits = router_logits + t * num_experts;
    float* row_weights = topk_weights + t * top_k;
    std::int32_t* row_ids = topk_ids + t * top_k;

    float local_max = -CUDART_INF_F;
    for (std::int64_t e = static_cast<std::int64_t>(tid); e < num_experts;
         e += static_cast<std::int64_t>(kBlockSize)) {
      const float v = __half2float(row_logits[e]);
      local_max = max_propagate_nan(local_max, v);
    }
    const float max_val = block_reduce_max_propagate_nan<kNumWarps>(local_max, smem_val);

    // Propagate NaN on any NaN, any +inf, or all -inf row; preserve valid (-inf + finite) rows.
    if (!isfinite(max_val)) {
      for (std::int64_t k = static_cast<std::int64_t>(tid); k < top_k;
           k += static_cast<std::int64_t>(kBlockSize)) {
        row_weights[k] = CUDART_NAN_F;
        row_ids[k] = static_cast<std::int32_t>(k);
      }
      __syncthreads();
      continue;
    }

    float local_sum = 0.0f;
    for (std::int64_t e = static_cast<std::int64_t>(tid); e < num_experts;
         e += static_cast<std::int64_t>(kBlockSize)) {
      local_sum += expf(__half2float(row_logits[e]) - max_val);
    }
    const float sum_exp = block_reduce_sum<kNumWarps>(local_sum, smem_val);

    if (!isfinite(sum_exp) || sum_exp <= 0.0f) {
      for (std::int64_t k = static_cast<std::int64_t>(tid); k < top_k;
           k += static_cast<std::int64_t>(kBlockSize)) {
        row_weights[k] = CUDART_NAN_F;
        row_ids[k] = static_cast<std::int32_t>(k);
      }
      __syncthreads();
      continue;
    }

    bool has_prev = false;
    float prev_val = 0.0f;
    std::int32_t prev_idx = -1;
    float topk_sum = 0.0f;

    for (std::int64_t k = 0; k < top_k; ++k) {
      ValIdx local_best{-1.0f, -1};
      for (std::int64_t e = static_cast<std::int64_t>(tid); e < num_experts;
           e += static_cast<std::int64_t>(kBlockSize)) {
        const float p = expf(__half2float(row_logits[e]) - max_val) / sum_exp;
        const std::int32_t e_i32 = static_cast<std::int32_t>(e);
        const bool eligible = !has_prev || (p < prev_val) || (p == prev_val && e_i32 > prev_idx);
        if (eligible) {
          const ValIdx cand{p, e_i32};
          if (is_better(cand, local_best)) {
            local_best = cand;
          }
        }
      }
      const ValIdx best = block_reduce_argmax<kNumWarps>(local_best, smem_val, smem_idx);
      if (tid == 0) {
        row_weights[k] = best.val;
        row_ids[k] = best.idx;
      }
      topk_sum += best.val;
      has_prev = true;
      prev_val = best.val;
      prev_idx = best.idx;
    }

    if (norm_topk_prob) {
      __syncthreads();
      for (std::int64_t k = static_cast<std::int64_t>(tid); k < top_k;
           k += static_cast<std::int64_t>(kBlockSize)) {
        row_weights[k] = row_weights[k] / topk_sum;
      }
    }
  }
}

template <typename VecT>
__global__ void ref_moe_gather_f16_kernel(const VecT* src,
                                          const std::int32_t* __restrict__ token_indices, VecT* dst,
                                          std::int64_t count, std::int64_t vec_hidden) {
  const std::int64_t col_start =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);
  const std::int64_t col_stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);

  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.y); i < count;
       i += static_cast<std::int64_t>(gridDim.y)) {
    const std::int64_t tok = static_cast<std::int64_t>(token_indices[i]);
    const VecT* src_row = src + tok * vec_hidden;
    VecT* dst_row = dst + i * vec_hidden;
    for (std::int64_t c = col_start; c < vec_hidden; c += col_stride) {
      dst_row[c] = src_row[c];
    }
  }
}

template <typename VecT>
void dispatch_ref_moe_gather(const __half* src, const std::int32_t* token_indices, __half* dst,
                             std::int64_t count, std::int64_t hidden_size, cudaStream_t stream) {
  constexpr std::int64_t kElemsPerVec = static_cast<std::int64_t>(sizeof(VecT) / sizeof(__half));
  const std::int64_t vec_hidden = hidden_size / kElemsPerVec;
  const int block_size = choose_power_of_two_block_size(vec_hidden, kDefaultBlockSize);
  const std::int64_t needed_x = ceil_div_i64(vec_hidden, block_size);
  const dim3 grid(static_cast<unsigned int>((std::min)(needed_x, kMaxGridDimX)),
                  static_cast<unsigned int>((std::min)(count, kMaxGridDimX)), 1u);
  ref_moe_gather_f16_kernel<VecT><<<grid, static_cast<unsigned int>(block_size), 0, stream>>>(
      reinterpret_cast<const VecT*>(src), token_indices, reinterpret_cast<VecT*>(dst), count,
      vec_hidden);
}

__global__ void ref_moe_scatter_add_f16_to_f32_vec2_kernel(
    const __half2* __restrict__ expert_out, const std::int32_t* __restrict__ token_indices,
    const float* __restrict__ token_weights, float2* __restrict__ accum_f32, std::int64_t count,
    std::int64_t vec_hidden) {
  const std::int64_t col_start =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);
  const std::int64_t col_stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);

  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.y); i < count;
       i += static_cast<std::int64_t>(gridDim.y)) {
    const std::int64_t tok = static_cast<std::int64_t>(token_indices[i]);
    const float w = token_weights[i];
    const __half2* src_row = expert_out + i * vec_hidden;
    float2* dst_row = accum_f32 + tok * vec_hidden;
    for (std::int64_t c = col_start; c < vec_hidden; c += col_stride) {
      const float2 v = __half22float2(src_row[c]);
      float2 acc = dst_row[c];
      acc.x = fmaf(w, v.x, acc.x);
      acc.y = fmaf(w, v.y, acc.y);
      dst_row[c] = acc;
    }
  }
}

__global__ void ref_moe_scatter_add_f16_to_f32_scalar_kernel(
    const __half* __restrict__ expert_out, const std::int32_t* __restrict__ token_indices,
    const float* __restrict__ token_weights, float* __restrict__ accum_f32, std::int64_t count,
    std::int64_t hidden_size) {
  const std::int64_t col_start =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);
  const std::int64_t col_stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);

  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.y); i < count;
       i += static_cast<std::int64_t>(gridDim.y)) {
    const std::int64_t tok = static_cast<std::int64_t>(token_indices[i]);
    const float w = token_weights[i];
    const __half* src_row = expert_out + i * hidden_size;
    float* dst_row = accum_f32 + tok * hidden_size;
    for (std::int64_t c = col_start; c < hidden_size; c += col_stride) {
      dst_row[c] = fmaf(w, __half2float(src_row[c]), dst_row[c]);
    }
  }
}

__global__ void cast_f32_to_f16_vec2_kernel(const float2* __restrict__ src,
                                            __half2* __restrict__ dst, std::int64_t vec_numel) {
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < vec_numel; idx += stride) {
    dst[idx] = __float22half2_rn(src[idx]);
  }
}

__global__ void cast_f32_to_f16_scalar_kernel(const float* __restrict__ src,
                                              __half* __restrict__ dst, std::int64_t numel) {
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < numel; idx += stride) {
    dst[idx] = __float2half_rn(src[idx]);
  }
}

}  // namespace

void RefMoeWorkspace::ensure_host_capacity(std::int64_t num_tokens, std::int64_t num_experts,
                                           std::int64_t top_k) {
  constexpr std::int64_t kInt32Max = (std::numeric_limits<std::int32_t>::max)();
  BARYTE_CHECK(num_tokens >= 0,
               "RefMoeWorkspace::ensure_host_capacity: num_tokens must be non-negative");
  BARYTE_CHECK(num_experts > 0,
               "RefMoeWorkspace::ensure_host_capacity: num_experts must be positive");
  BARYTE_CHECK(top_k > 0 && top_k <= num_experts,
               "RefMoeWorkspace::ensure_host_capacity: top_k must satisfy 1 <= top_k <= num_experts");
  BARYTE_CHECK(num_tokens <= kInt32Max && num_experts <= kInt32Max,
               "RefMoeWorkspace::ensure_host_capacity: num_tokens and num_experts must fit in int32");

  const std::size_t t = static_cast<std::size_t>(num_tokens);
  const std::size_t e = static_cast<std::size_t>(num_experts);
  const std::size_t k = static_cast<std::size_t>(top_k);
  const std::size_t tk =
      checked_mul_size(t, k, "RefMoeWorkspace::ensure_host_capacity: num_tokens * top_k overflow");
  BARYTE_CHECK(tk <= static_cast<std::size_t>(kInt32Max),
               "RefMoeWorkspace::ensure_host_capacity: num_tokens * top_k must fit in int32");

  if (host_topk_ids.size() < tk) {
    host_topk_ids.resize(tk);
  }
  if (host_topk_weights.size() < tk) {
    host_topk_weights.resize(tk);
  }
  if (host_expert_counts.size() < e) {
    host_expert_counts.resize(e);
  }
  if (host_expert_offsets.size() < e + 1u) {
    host_expert_offsets.resize(e + 1u);
  }
  if (host_grouped_token_ids.size() < tk) {
    host_grouped_token_ids.resize(tk);
  }
  if (host_grouped_weights.size() < tk) {
    host_grouped_weights.resize(tk);
  }
}

void RefMoeWorkspace::ensure_capacity(std::int64_t num_tokens, std::int64_t hidden_size,
                                      std::int64_t moe_intermediate_size, std::int64_t num_experts,
                                      std::int64_t top_k) {
  constexpr std::int64_t kInt32Max = (std::numeric_limits<std::int32_t>::max)();

  BARYTE_CHECK(num_tokens >= 0,
               "RefMoeWorkspace::ensure_capacity: num_tokens must be non-negative");
  BARYTE_CHECK(hidden_size > 0, "RefMoeWorkspace::ensure_capacity: hidden_size must be positive");
  BARYTE_CHECK(moe_intermediate_size > 0,
               "RefMoeWorkspace::ensure_capacity: moe_intermediate_size must be positive");
  BARYTE_CHECK(num_experts > 0, "RefMoeWorkspace::ensure_capacity: num_experts must be positive");
  BARYTE_CHECK(top_k > 0 && top_k <= num_experts,
               "RefMoeWorkspace::ensure_capacity: top_k must satisfy 1 <= top_k <= num_experts");
  BARYTE_CHECK(num_tokens <= kInt32Max && num_experts <= kInt32Max,
               "RefMoeWorkspace::ensure_capacity: num_tokens and num_experts must fit in int32");

  const std::size_t t = static_cast<std::size_t>(num_tokens);
  const std::size_t h = static_cast<std::size_t>(hidden_size);
  const std::size_t inter = static_cast<std::size_t>(moe_intermediate_size);
  const std::size_t e = static_cast<std::size_t>(num_experts);
  const std::size_t k = static_cast<std::size_t>(top_k);

  const std::size_t tk =
      checked_mul_size(t, k, "RefMoeWorkspace::ensure_capacity: num_tokens * top_k overflow");
  BARYTE_CHECK(tk <= static_cast<std::size_t>(kInt32Max),
               "RefMoeWorkspace::ensure_capacity: num_tokens * top_k must fit in int32");

  const std::size_t te = checked_mul_size(
      t, e, "RefMoeWorkspace::ensure_capacity: num_tokens * num_experts overflow");
  const std::size_t th = checked_mul_size(
      t, h, "RefMoeWorkspace::ensure_capacity: num_tokens * hidden_size overflow");
  const std::size_t ti = checked_mul_size(
      t, inter, "RefMoeWorkspace::ensure_capacity: num_tokens * moe_intermediate_size overflow");

  const std::size_t router_bytes =
      checked_mul_size(te, sizeof(__half), "RefMoeWorkspace::ensure_capacity: router_logits bytes overflow");
  const std::size_t topk_w_bytes =
      checked_mul_size(tk, sizeof(float), "RefMoeWorkspace::ensure_capacity: topk_weights bytes overflow");
  const std::size_t topk_id_bytes = checked_mul_size(
      tk, sizeof(std::int32_t), "RefMoeWorkspace::ensure_capacity: topk_ids bytes overflow");
  const std::size_t hidden_f16_bytes =
      checked_mul_size(th, sizeof(__half), "RefMoeWorkspace::ensure_capacity: hidden f16 bytes overflow");
  const std::size_t inter_f16_bytes = checked_mul_size(
      ti, sizeof(__half), "RefMoeWorkspace::ensure_capacity: intermediate f16 bytes overflow");
  const std::size_t accum_f32_bytes =
      checked_mul_size(th, sizeof(float), "RefMoeWorkspace::ensure_capacity: accum_f32 bytes overflow");

  ensure_device_bytes(router_logits, router_bytes);
  ensure_device_bytes(topk_weights_dev, topk_w_bytes);
  ensure_device_bytes(topk_ids_dev, topk_id_bytes);
  ensure_device_bytes(grouped_token_ids, topk_id_bytes);
  ensure_device_bytes(grouped_weights, topk_w_bytes);
  ensure_device_bytes(expert_in, hidden_f16_bytes);
  ensure_device_bytes(expert_gate, inter_f16_bytes);
  ensure_device_bytes(expert_up, inter_f16_bytes);
  ensure_device_bytes(expert_out, hidden_f16_bytes);
  ensure_device_bytes(accum_f32, accum_f32_bytes);

  ensure_host_capacity(num_tokens, num_experts, top_k);
}

std::size_t ref_moe_device_scratch_bytes(std::int64_t num_tokens, std::int64_t hidden_size,
                                         std::int64_t moe_intermediate_size,
                                         std::int64_t num_experts, std::int64_t top_k) {
  return compute_ref_moe_scratch_layout(num_tokens, hidden_size, moe_intermediate_size, num_experts,
                                        top_k)
      .total_bytes;
}

void launch_ref_topk_softmax_f16(const __half* router_logits, float* topk_weights,
                                 std::int32_t* topk_ids, std::int64_t num_tokens,
                                 std::int64_t num_experts, std::int64_t top_k,
                                 bool norm_topk_prob, cudaStream_t stream) {
  BARYTE_CHECK(num_tokens >= 0, "launch_ref_topk_softmax_f16: num_tokens must be non-negative");
  BARYTE_CHECK(num_experts >= 1, "launch_ref_topk_softmax_f16: num_experts must be >= 1");
  BARYTE_CHECK(num_experts <= (std::numeric_limits<std::int32_t>::max)(),
               "launch_ref_topk_softmax_f16: num_experts must fit in int32");
  BARYTE_CHECK(top_k >= 1 && top_k <= num_experts,
               "launch_ref_topk_softmax_f16: top_k must satisfy 1 <= top_k <= num_experts");

  if (num_tokens == 0) {
    return;
  }

  BARYTE_CHECK(router_logits != nullptr && topk_weights != nullptr && topk_ids != nullptr,
               "launch_ref_topk_softmax_f16: null pointer passed for non-empty input");
  static_cast<void>(
      checked_mul_i64(num_tokens, num_experts,
                      "launch_ref_topk_softmax_f16: num_tokens * num_experts overflow"));

  const unsigned int grid_x =
      static_cast<unsigned int>((std::min)(num_tokens, kMaxGridDimX));

  if (num_experts <= kMaxSmemExperts) {
    const std::int32_t experts_i32 = static_cast<std::int32_t>(num_experts);
    const std::int32_t topk_i32 = static_cast<std::int32_t>(top_k);
    const std::size_t smem_bytes = static_cast<std::size_t>(num_experts) * sizeof(float);

    if (num_experts <= 32) {
      ref_topk_softmax_f16_smem_kernel<32><<<grid_x, 32, smem_bytes, stream>>>(
          router_logits, topk_weights, topk_ids, num_tokens, experts_i32, topk_i32,
          norm_topk_prob);
    } else if (num_experts <= 64) {
      ref_topk_softmax_f16_smem_kernel<64><<<grid_x, 64, smem_bytes, stream>>>(
          router_logits, topk_weights, topk_ids, num_tokens, experts_i32, topk_i32,
          norm_topk_prob);
    } else if (num_experts <= 128) {
      ref_topk_softmax_f16_smem_kernel<128><<<grid_x, 128, smem_bytes, stream>>>(
          router_logits, topk_weights, topk_ids, num_tokens, experts_i32, topk_i32,
          norm_topk_prob);
    } else {
      ref_topk_softmax_f16_smem_kernel<256><<<grid_x, 256, smem_bytes, stream>>>(
          router_logits, topk_weights, topk_ids, num_tokens, experts_i32, topk_i32,
          norm_topk_prob);
    }
  } else {
    ref_topk_softmax_f16_fallback_kernel<256><<<grid_x, 256, 0, stream>>>(
        router_logits, topk_weights, topk_ids, num_tokens, num_experts, top_k, norm_topk_prob);
  }
  BARYTE_CUDA_CHECK_LAST();
}

void launch_ref_moe_gather_f16(const __half* src, const std::int32_t* token_indices,
                               __half* dst, std::int64_t count, std::int64_t hidden_size,
                               cudaStream_t stream) {
  BARYTE_CHECK(count >= 0, "launch_ref_moe_gather_f16: count must be non-negative");
  BARYTE_CHECK(hidden_size >= 0, "launch_ref_moe_gather_f16: hidden_size must be non-negative");

  if (count == 0 || hidden_size == 0) {
    return;
  }

  BARYTE_CHECK(src != nullptr && token_indices != nullptr && dst != nullptr,
               "launch_ref_moe_gather_f16: null pointer passed for non-empty tensor");
  static_cast<void>(
      checked_mul_i64(count, hidden_size,
                      "launch_ref_moe_gather_f16: count * hidden_size overflow"));

  const bool use_uint4 = ((hidden_size & 7) == 0) && is_aligned(src, alignof(uint4)) &&
                         is_aligned(dst, alignof(uint4));
  const bool use_half2 = !use_uint4 && ((hidden_size & 1) == 0) &&
                         is_aligned(src, alignof(__half2)) && is_aligned(dst, alignof(__half2));

  if (use_uint4) {
    dispatch_ref_moe_gather<uint4>(src, token_indices, dst, count, hidden_size, stream);
  } else if (use_half2) {
    dispatch_ref_moe_gather<__half2>(src, token_indices, dst, count, hidden_size, stream);
  } else {
    dispatch_ref_moe_gather<__half>(src, token_indices, dst, count, hidden_size, stream);
  }
  BARYTE_CUDA_CHECK_LAST();
}

void launch_ref_moe_scatter_add_f16_to_f32(const __half* expert_out,
                                           const std::int32_t* token_indices,
                                           const float* token_weights, float* accum_f32,
                                           std::int64_t count, std::int64_t hidden_size,
                                           cudaStream_t stream) {
  BARYTE_CHECK(count >= 0,
               "launch_ref_moe_scatter_add_f16_to_f32: count must be non-negative");
  BARYTE_CHECK(hidden_size >= 0,
               "launch_ref_moe_scatter_add_f16_to_f32: hidden_size must be non-negative");

  if (count == 0 || hidden_size == 0) {
    return;
  }

  BARYTE_CHECK(expert_out != nullptr && token_indices != nullptr && token_weights != nullptr &&
                   accum_f32 != nullptr,
               "launch_ref_moe_scatter_add_f16_to_f32: null pointer passed for non-empty tensor");
  static_cast<void>(checked_mul_i64(
      count, hidden_size, "launch_ref_moe_scatter_add_f16_to_f32: count * hidden_size overflow"));

  const bool use_vec2 = ((hidden_size & 1) == 0) && is_aligned(expert_out, alignof(__half2)) &&
                        is_aligned(accum_f32, alignof(float2));
  if (use_vec2) {
    const std::int64_t vec_hidden = hidden_size >> 1;
    const int block_size = choose_power_of_two_block_size(vec_hidden, kDefaultBlockSize);
    const std::int64_t needed_x = ceil_div_i64(vec_hidden, block_size);
    const dim3 grid(static_cast<unsigned int>((std::min)(needed_x, kMaxGridDimX)),
                    static_cast<unsigned int>((std::min)(count, kMaxGridDimX)), 1u);
    ref_moe_scatter_add_f16_to_f32_vec2_kernel<<<grid, static_cast<unsigned int>(block_size), 0,
                                                 stream>>>(
        reinterpret_cast<const __half2*>(expert_out), token_indices, token_weights,
        reinterpret_cast<float2*>(accum_f32), count, vec_hidden);
  } else {
    const int block_size = choose_power_of_two_block_size(hidden_size, kDefaultBlockSize);
    const std::int64_t needed_x = ceil_div_i64(hidden_size, block_size);
    const dim3 grid(static_cast<unsigned int>((std::min)(needed_x, kMaxGridDimX)),
                    static_cast<unsigned int>((std::min)(count, kMaxGridDimX)), 1u);
    ref_moe_scatter_add_f16_to_f32_scalar_kernel<<<grid, static_cast<unsigned int>(block_size), 0,
                                                   stream>>>(
        expert_out, token_indices, token_weights, accum_f32, count, hidden_size);
  }
  BARYTE_CUDA_CHECK_LAST();
}

void launch_cast_f32_to_f16(const float* src, __half* dst, std::int64_t numel,
                            cudaStream_t stream) {
  BARYTE_CHECK(numel >= 0, "launch_cast_f32_to_f16: numel must be non-negative");
  if (numel == 0) {
    return;
  }
  BARYTE_CHECK(src != nullptr && dst != nullptr,
               "launch_cast_f32_to_f16: null pointer passed for non-empty tensor");

  const bool use_vec2 = ((numel & 1) == 0) && is_aligned(src, alignof(float2)) &&
                        is_aligned(dst, alignof(__half2));
  if (use_vec2) {
    const std::int64_t vec_numel = numel >> 1;
    const std::int64_t needed_blocks = ceil_div_i64(vec_numel, kDefaultBlockSize);
    const unsigned int grid_x =
        static_cast<unsigned int>((std::min)(needed_blocks, kMaxGridDimX));
    cast_f32_to_f16_vec2_kernel<<<grid_x, kDefaultBlockSize, 0, stream>>>(
        reinterpret_cast<const float2*>(src), reinterpret_cast<__half2*>(dst), vec_numel);
  } else {
    const std::int64_t needed_blocks = ceil_div_i64(numel, kDefaultBlockSize);
    const unsigned int grid_x =
        static_cast<unsigned int>((std::min)(needed_blocks, kMaxGridDimX));
    cast_f32_to_f16_scalar_kernel<<<grid_x, kDefaultBlockSize, 0, stream>>>(src, dst, numel);
  }
  BARYTE_CUDA_CHECK_LAST();
}

void launch_ref_moe_f16(cublasHandle_t cublas_handle, const __half* hidden_states,
                        const __half* router_weight, const __half* w_gate, const __half* w_up,
                        const __half* w_down, __half* out, std::int64_t num_tokens,
                        std::int64_t hidden_size, std::int64_t moe_intermediate_size,
                        std::int64_t num_experts, std::int64_t top_k, bool norm_topk_prob,
                        cudaStream_t stream, RefMoeWorkspace* workspace, float* topk_weights_out,
                        std::int32_t* topk_ids_out, void* external_device_scratch,
                        std::size_t external_device_scratch_bytes) {
  constexpr std::int64_t kInt32Max = (std::numeric_limits<std::int32_t>::max)();

  BARYTE_CHECK(cublas_handle != nullptr, "launch_ref_moe_f16: cublas_handle must not be null");
  BARYTE_CHECK(num_tokens >= 0, "launch_ref_moe_f16: num_tokens must be non-negative");
  BARYTE_CHECK(hidden_size > 0, "launch_ref_moe_f16: hidden_size must be positive");
  BARYTE_CHECK(moe_intermediate_size > 0,
               "launch_ref_moe_f16: moe_intermediate_size must be positive");
  BARYTE_CHECK(num_experts > 0, "launch_ref_moe_f16: num_experts must be positive");
  BARYTE_CHECK(top_k > 0 && top_k <= num_experts,
               "launch_ref_moe_f16: top_k must satisfy 1 <= top_k <= num_experts");
  BARYTE_CHECK(num_tokens <= kInt32Max && hidden_size <= kInt32Max &&
                   moe_intermediate_size <= kInt32Max && num_experts <= kInt32Max,
               "launch_ref_moe_f16: dimensions must fit in 32-bit int");
  BARYTE_CHECK(router_weight != nullptr && w_gate != nullptr && w_up != nullptr &&
                   w_down != nullptr,
               "launch_ref_moe_f16: weight pointers must not be null");

  if (num_tokens == 0) {
    return;
  }

  BARYTE_CHECK(hidden_states != nullptr && out != nullptr,
               "launch_ref_moe_f16: hidden_states and out must not be null when num_tokens > 0");

  const std::size_t expert_weight_stride = checked_mul_size(
      static_cast<std::size_t>(moe_intermediate_size), static_cast<std::size_t>(hidden_size),
      "launch_ref_moe_f16: moe_intermediate_size * hidden_size overflow");
  static_cast<void>(
      checked_mul_size(static_cast<std::size_t>(num_experts), expert_weight_stride,
                       "launch_ref_moe_f16: expert weight tensor size overflow"));

  RefMoeWorkspace local_workspace;
  RefMoeWorkspace* ws = (workspace != nullptr) ? workspace : &local_workspace;

  __half* d_router_logits = nullptr;
  float* d_topk_weights_scratch = nullptr;
  std::int32_t* d_topk_ids_scratch = nullptr;
  std::int32_t* d_grouped_token_ids = nullptr;
  float* d_grouped_weights = nullptr;
  __half* d_expert_in = nullptr;
  __half* d_expert_gate = nullptr;
  __half* d_expert_up = nullptr;
  __half* d_expert_out = nullptr;
  float* d_accum_f32 = nullptr;

  if (external_device_scratch != nullptr) {
    const RefMoeScratchLayout layout = compute_ref_moe_scratch_layout(
        num_tokens, hidden_size, moe_intermediate_size, num_experts, top_k);
    BARYTE_CHECK(is_aligned(external_device_scratch, kDefaultDeviceAlignment),
                 "launch_ref_moe_f16: external_device_scratch must be 256-byte aligned");
    BARYTE_CHECK(external_device_scratch_bytes >= layout.total_bytes,
                 "launch_ref_moe_f16: external_device_scratch_bytes too small");
    ws->ensure_host_capacity(num_tokens, num_experts, top_k);

    auto* base = static_cast<std::uint8_t*>(external_device_scratch);
    d_router_logits = reinterpret_cast<__half*>(base + layout.router_off);
    d_topk_weights_scratch = reinterpret_cast<float*>(base + layout.topk_w_off);
    d_topk_ids_scratch = reinterpret_cast<std::int32_t*>(base + layout.topk_id_off);
    d_grouped_token_ids = reinterpret_cast<std::int32_t*>(base + layout.grouped_id_off);
    d_grouped_weights = reinterpret_cast<float*>(base + layout.grouped_w_off);
    d_accum_f32 = reinterpret_cast<float*>(base + layout.accum_off);
    d_expert_in = reinterpret_cast<__half*>(base + layout.expert_io_off);
    d_expert_out = reinterpret_cast<__half*>(base + layout.expert_io_off);
    d_expert_gate = reinterpret_cast<__half*>(base + layout.expert_gate_off);
    d_expert_up = reinterpret_cast<__half*>(base + layout.expert_up_off);
  } else {
    ws->ensure_capacity(num_tokens, hidden_size, moe_intermediate_size, num_experts, top_k);
    d_router_logits = ws->router_logits.data_as<__half>();
    d_topk_weights_scratch = ws->topk_weights_dev.data_as<float>();
    d_topk_ids_scratch = ws->topk_ids_dev.data_as<std::int32_t>();
    d_grouped_token_ids = ws->grouped_token_ids.data_as<std::int32_t>();
    d_grouped_weights = ws->grouped_weights.data_as<float>();
    d_accum_f32 = ws->accum_f32.data_as<float>();
    d_expert_in = ws->expert_in.data_as<__half>();
    d_expert_out = ws->expert_out.data_as<__half>();
    d_expert_gate = ws->expert_gate.data_as<__half>();
    d_expert_up = ws->expert_up.data_as<__half>();
  }

  // 1. Router GEMM: [T, H] @ [E, H]^T -> [T, E]
  launch_cublas_linear_f16(cublas_handle, hidden_states, router_weight, /*bias=*/nullptr,
                           d_router_logits, num_tokens, num_experts, hidden_size, stream);

  // 2. Top-k softmax routing
  float* d_topk_weights = (topk_weights_out != nullptr) ? topk_weights_out : d_topk_weights_scratch;
  std::int32_t* d_topk_ids = (topk_ids_out != nullptr) ? topk_ids_out : d_topk_ids_scratch;
  launch_ref_topk_softmax_f16(d_router_logits, d_topk_weights, d_topk_ids, num_tokens, num_experts,
                              top_k, norm_topk_prob, stream);

  // 3. Copy routing results D2H and synchronize (reference Phase 1 naive path).
  // After this sync, Phase 1 routing scratch (`d_router_logits`, `d_topk_*_scratch`) is dead and
  // safely aliased by Phase 2 expert scratch when running on a shared WorkspaceArena.
  const std::size_t total_assignments =
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(top_k);
  BARYTE_CUDA_CHECK(cudaMemcpyAsync(ws->host_topk_ids.data(), d_topk_ids,
                                    total_assignments * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost, stream));
  BARYTE_CUDA_CHECK(cudaMemcpyAsync(ws->host_topk_weights.data(), d_topk_weights,
                                    total_assignments * sizeof(float), cudaMemcpyDeviceToHost,
                                    stream));
  BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));

  // 4. Build CSR expert buckets in deterministic (expert_id, token_id) order
  const std::size_t e_count = static_cast<std::size_t>(num_experts);
  std::fill_n(ws->host_expert_counts.begin(), e_count, 0);
  for (std::size_t i = 0; i < total_assignments; ++i) {
    const std::int32_t expert_id = ws->host_topk_ids[i];
    BARYTE_CHECK(expert_id >= 0 && static_cast<std::int64_t>(expert_id) < num_experts,
                 "launch_ref_moe_f16: topk_ids contains out-of-range expert index");
    ws->host_expert_counts[static_cast<std::size_t>(expert_id)] += 1;
  }

  ws->host_expert_offsets[0] = 0;
  for (std::size_t e = 0; e < e_count; ++e) {
    ws->host_expert_offsets[e + 1u] = ws->host_expert_offsets[e] + ws->host_expert_counts[e];
  }

  std::fill_n(ws->host_expert_counts.begin(), e_count, 0);
  for (std::int64_t t = 0; t < num_tokens; ++t) {
    const std::size_t base = static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
    for (std::int64_t k = 0; k < top_k; ++k) {
      const std::size_t idx = base + static_cast<std::size_t>(k);
      const std::size_t e = static_cast<std::size_t>(ws->host_topk_ids[idx]);
      const std::size_t dst_pos =
          static_cast<std::size_t>(ws->host_expert_offsets[e] + ws->host_expert_counts[e]);
      ws->host_expert_counts[e] += 1;
      ws->host_grouped_token_ids[dst_pos] = static_cast<std::int32_t>(t);
      ws->host_grouped_weights[dst_pos] = ws->host_topk_weights[idx];
    }
  }

  // 5. Upload grouped assignments H2D and zero FP32 accumulator
  BARYTE_CUDA_CHECK(cudaMemcpyAsync(d_grouped_token_ids, ws->host_grouped_token_ids.data(),
                                    total_assignments * sizeof(std::int32_t),
                                    cudaMemcpyHostToDevice, stream));
  BARYTE_CUDA_CHECK(cudaMemcpyAsync(d_grouped_weights, ws->host_grouped_weights.data(),
                                    total_assignments * sizeof(float), cudaMemcpyHostToDevice,
                                    stream));

  const std::int64_t total_hidden_elems = num_tokens * hidden_size;
  BARYTE_CUDA_CHECK(cudaMemsetAsync(d_accum_f32, 0,
                                    static_cast<std::size_t>(total_hidden_elems) * sizeof(float),
                                    stream));

  // 6. Naive per-expert gather -> Gate/Up GEMM -> SwiGLU -> Down GEMM -> weighted scatter-add
  for (std::int64_t e = 0; e < num_experts; ++e) {
    const std::int64_t count = ws->host_expert_counts[static_cast<std::size_t>(e)];
    if (count == 0) {
      continue;
    }
    const std::int64_t offset = ws->host_expert_offsets[static_cast<std::size_t>(e)];
    const std::int32_t* expert_token_ids = d_grouped_token_ids + offset;
    const float* expert_weights = d_grouped_weights + offset;

    launch_ref_moe_gather_f16(hidden_states, expert_token_ids, d_expert_in, count, hidden_size,
                              stream);

    const std::size_t w_offset = static_cast<std::size_t>(e) * expert_weight_stride;
    const __half* w_gate_e = w_gate + w_offset;
    const __half* w_up_e = w_up + w_offset;
    const __half* w_down_e = w_down + w_offset;

    launch_cublas_linear_f16(cublas_handle, d_expert_in, w_gate_e, /*bias=*/nullptr, d_expert_gate,
                             count, moe_intermediate_size, hidden_size, stream);
    launch_cublas_linear_f16(cublas_handle, d_expert_in, w_up_e, /*bias=*/nullptr, d_expert_up,
                             count, moe_intermediate_size, hidden_size, stream);
    launch_swiglu_f16(d_expert_gate, d_expert_up, d_expert_gate, count * moe_intermediate_size,
                      stream);
    launch_cublas_linear_f16(cublas_handle, d_expert_gate, w_down_e, /*bias=*/nullptr, d_expert_out,
                             count, hidden_size, moe_intermediate_size, stream);

    launch_ref_moe_scatter_add_f16_to_f32(d_expert_out, expert_token_ids, expert_weights,
                                          d_accum_f32, count, hidden_size, stream);
  }

  // 7. Cast accumulated FP32 outputs to FP16
  launch_cast_f32_to_f16(d_accum_f32, out, total_hidden_elems, stream);

  // If using a temporary local workspace, synchronize before destroying its buffers.
  if (workspace == nullptr) {
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

}  // namespace baryte::kernels
