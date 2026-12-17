#include "kernels/elementwise/qk_norm.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

__device__ __forceinline__ void rmsnorm_row_vec2(const __half* in_row,
                                                 const __half* __restrict__ weight, __half* out_row,
                                                 std::int64_t width, float eps, float* smem) {
  const std::int64_t vec_size = width >> 1;
  const __half2* row_x = reinterpret_cast<const __half2*>(in_row);
  const __half2* w_vec = reinterpret_cast<const __half2*>(weight);
  __half2* row_out = reinterpret_cast<__half2*>(out_row);

  float sum_sq = 0.0f;
  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < vec_size;
       i += static_cast<std::int64_t>(blockDim.x)) {
    const float2 xv = __half22float2(row_x[i]);
    sum_sq += xv.x * xv.x + xv.y * xv.y;
  }

  const float total_sq = block_reduce_sum_broadcast(sum_sq, smem);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(width) + eps);

  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < vec_size;
       i += static_cast<std::int64_t>(blockDim.x)) {
    const float2 xv = __half22float2(row_x[i]);
    const float2 wv = __half22float2(w_vec[i]);
    const float2 ov = make_float2(wv.x * (xv.x * inv_rms), wv.y * (xv.y * inv_rms));
    row_out[i] = __float22half2_rn(ov);
  }
}

__device__ __forceinline__ void rmsnorm_row_scalar(const __half* in_row,
                                                   const __half* __restrict__ weight,
                                                   __half* out_row, std::int64_t width, float eps,
                                                   float* smem) {
  float sum_sq = 0.0f;
  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < width;
       i += static_cast<std::int64_t>(blockDim.x)) {
    const float xv = __half2float(in_row[i]);
    sum_sq += xv * xv;
  }

  const float total_sq = block_reduce_sum_broadcast(sum_sq, smem);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(width) + eps);

  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < width;
       i += static_cast<std::int64_t>(blockDim.x)) {
    const float xv = __half2float(in_row[i]);
    const float wv = __half2float(weight[i]);
    out_row[i] = __float2half(wv * (xv * inv_rms));
  }
}

__global__ void qk_norm_f16_kernel(const __half* q_in, const __half* k_in,
                                   const __half* __restrict__ q_weight,
                                   const __half* __restrict__ k_weight, __half* q_out,
                                   __half* k_out, std::int64_t num_q_rows, std::int64_t num_k_rows,
                                   std::int64_t num_q_heads, std::int64_t num_kv_heads,
                                   std::int64_t head_dim, std::int64_t q_row_width,
                                   std::int64_t k_row_width, std::int64_t q_tok_stride,
                                   std::int64_t k_tok_stride, float eps, bool per_head, bool q_vec2,
                                   bool k_vec2) {
  __shared__ float smem[kMaxWarpsPerBlock];

  const std::int64_t total_rows = num_q_rows + num_k_rows;
  for (std::int64_t row_idx = static_cast<std::int64_t>(blockIdx.x); row_idx < total_rows;
       row_idx += static_cast<std::int64_t>(gridDim.x)) {
    if (row_idx < num_q_rows) {
      std::int64_t q_offset = 0;
      if (per_head) {
        const std::int64_t tok = row_idx / num_q_heads;
        const std::int64_t h = row_idx - tok * num_q_heads;
        q_offset = tok * q_tok_stride + h * head_dim;
      } else {
        q_offset = row_idx * q_tok_stride;
      }
      const __half* in_row = q_in + q_offset;
      __half* out_row = q_out + q_offset;
      if (q_vec2) {
        rmsnorm_row_vec2(in_row, q_weight, out_row, q_row_width, eps, smem);
      } else {
        rmsnorm_row_scalar(in_row, q_weight, out_row, q_row_width, eps, smem);
      }
    } else {
      const std::int64_t k_row = row_idx - num_q_rows;
      std::int64_t k_offset = 0;
      if (per_head) {
        const std::int64_t tok = k_row / num_kv_heads;
        const std::int64_t h = k_row - tok * num_kv_heads;
        k_offset = tok * k_tok_stride + h * head_dim;
      } else {
        k_offset = k_row * k_tok_stride;
      }
      const __half* in_row = k_in + k_offset;
      __half* out_row = k_out + k_offset;
      if (k_vec2) {
        rmsnorm_row_vec2(in_row, k_weight, out_row, k_row_width, eps, smem);
      } else {
        rmsnorm_row_scalar(in_row, k_weight, out_row, k_row_width, eps, smem);
      }
    }

    __syncthreads();
  }
}

}  // namespace

void launch_qk_norm_f16(const __half* q_in, const __half* k_in, const __half* q_weight,
                        const __half* k_weight, __half* q_out, __half* k_out,
                        std::int64_t num_tokens, std::int64_t num_q_heads,
                        std::int64_t num_kv_heads, std::int64_t head_dim, float eps, bool per_head,
                        cudaStream_t stream, std::int64_t q_token_stride,
                        std::int64_t k_token_stride) {
  BARYTE_CHECK(num_tokens >= 0, "launch_qk_norm_f16: num_tokens must be non-negative");
  BARYTE_CHECK(num_q_heads >= 0, "launch_qk_norm_f16: num_q_heads must be non-negative");
  BARYTE_CHECK(num_kv_heads >= 0, "launch_qk_norm_f16: num_kv_heads must be non-negative");
  BARYTE_CHECK(head_dim >= 0, "launch_qk_norm_f16: head_dim must be non-negative");
  BARYTE_CHECK(eps >= 0.0f, "launch_qk_norm_f16: eps must be non-negative");

  const std::int64_t q_dim =
      checked_mul_i64(num_q_heads, head_dim, "launch_qk_norm_f16: num_q_heads * head_dim overflow");
  const std::int64_t kv_dim = checked_mul_i64(
      num_kv_heads, head_dim, "launch_qk_norm_f16: num_kv_heads * head_dim overflow");
  const std::int64_t resolved_q_stride = (q_token_stride == 0) ? q_dim : q_token_stride;
  const std::int64_t resolved_k_stride = (k_token_stride == 0) ? kv_dim : k_token_stride;
  if (num_q_heads > 0 && head_dim > 0) {
    BARYTE_CHECK(resolved_q_stride >= q_dim,
                 "launch_qk_norm_f16: q_token_stride must be >= num_q_heads * head_dim");
  }
  if (num_kv_heads > 0 && head_dim > 0) {
    BARYTE_CHECK(resolved_k_stride >= kv_dim,
                 "launch_qk_norm_f16: k_token_stride must be >= num_kv_heads * head_dim");
  }

  if (num_tokens == 0 || head_dim == 0 || (num_q_heads == 0 && num_kv_heads == 0)) {
    return;
  }

  if (num_q_heads > 0) {
    BARYTE_CHECK(q_in != nullptr && q_weight != nullptr && q_out != nullptr,
                 "launch_qk_norm_f16: null Q pointer passed for non-empty Q tensor");
  }
  if (num_kv_heads > 0) {
    BARYTE_CHECK(k_in != nullptr && k_weight != nullptr && k_out != nullptr,
                 "launch_qk_norm_f16: null K pointer passed for non-empty K tensor");
  }

  const std::int64_t q_row_width = per_head ? head_dim : q_dim;
  const std::int64_t k_row_width = per_head ? head_dim : kv_dim;
  const std::int64_t num_q_rows =
      (num_q_heads > 0) ? (per_head ? (num_tokens * num_q_heads) : num_tokens) : 0;
  const std::int64_t num_k_rows =
      (num_kv_heads > 0) ? (per_head ? (num_tokens * num_kv_heads) : num_tokens) : 0;

  const bool q_vec2 = (num_q_rows > 0) && ((q_row_width & 1) == 0) &&
                      ((resolved_q_stride & 1) == 0) && is_aligned(q_in, alignof(__half2)) &&
                      is_aligned(q_weight, alignof(__half2)) && is_aligned(q_out, alignof(__half2));
  const bool k_vec2 = (num_k_rows > 0) && ((k_row_width & 1) == 0) &&
                      ((resolved_k_stride & 1) == 0) && is_aligned(k_in, alignof(__half2)) &&
                      is_aligned(k_weight, alignof(__half2)) && is_aligned(k_out, alignof(__half2));

  const std::int64_t q_work = (num_q_rows > 0) ? (q_vec2 ? (q_row_width >> 1) : q_row_width) : 0;
  const std::int64_t k_work = (num_k_rows > 0) ? (k_vec2 ? (k_row_width >> 1) : k_row_width) : 0;
  const std::int64_t total_rows = num_q_rows + num_k_rows;

  const int grid_x = static_cast<int>((std::min)(total_rows, kMaxGridDimX));
  const int block_size = choose_power_of_two_block_size((std::max)(q_work, k_work));

  qk_norm_f16_kernel<<<grid_x, block_size, 0, stream>>>(
      q_in, k_in, q_weight, k_weight, q_out, k_out, num_q_rows, num_k_rows, num_q_heads,
      num_kv_heads, head_dim, q_row_width, k_row_width, resolved_q_stride, resolved_k_stride, eps,
      per_head, q_vec2, k_vec2);
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace baryte::kernels
