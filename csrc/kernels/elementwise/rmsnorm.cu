#include "kernels/elementwise/rmsnorm.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

__global__ void rmsnorm_f16_vec2_kernel(const __half* x, const __half* __restrict__ weight,
                                        __half* out, std::int64_t num_rows,
                                        std::int64_t hidden_size, float eps) {
  __shared__ float smem[kMaxWarpsPerBlock];

  const std::int64_t vec_size = hidden_size >> 1;
  const __half2* w_vec = reinterpret_cast<const __half2*>(weight);

  for (std::int64_t row = static_cast<std::int64_t>(blockIdx.x); row < num_rows;
       row += static_cast<std::int64_t>(gridDim.x)) {
    const __half2* row_x = reinterpret_cast<const __half2*>(x + row * hidden_size);
    __half2* row_out = reinterpret_cast<__half2*>(out + row * hidden_size);

    float sum_sq = 0.0f;
    for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < vec_size;
         i += static_cast<std::int64_t>(blockDim.x)) {
      const float2 xv = __half22float2(row_x[i]);
      sum_sq += xv.x * xv.x + xv.y * xv.y;
    }

    const float total_sq = block_reduce_sum_broadcast(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);

    for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < vec_size;
         i += static_cast<std::int64_t>(blockDim.x)) {
      const float2 xv = __half22float2(row_x[i]);
      const float2 wv = __half22float2(w_vec[i]);
      const float2 ov = make_float2(wv.x * (xv.x * inv_rms), wv.y * (xv.y * inv_rms));
      row_out[i] = __float22half2_rn(ov);
    }

    __syncthreads();
  }
}

__global__ void rmsnorm_f16_scalar_kernel(const __half* x, const __half* __restrict__ weight,
                                          __half* out, std::int64_t num_rows,
                                          std::int64_t hidden_size, float eps) {
  __shared__ float smem[kMaxWarpsPerBlock];

  for (std::int64_t row = static_cast<std::int64_t>(blockIdx.x); row < num_rows;
       row += static_cast<std::int64_t>(gridDim.x)) {
    const __half* row_x = x + row * hidden_size;
    __half* row_out = out + row * hidden_size;

    float sum_sq = 0.0f;
    for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < hidden_size;
         i += static_cast<std::int64_t>(blockDim.x)) {
      const float xv = __half2float(row_x[i]);
      sum_sq += xv * xv;
    }

    const float total_sq = block_reduce_sum_broadcast(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);

    for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < hidden_size;
         i += static_cast<std::int64_t>(blockDim.x)) {
      const float xv = __half2float(row_x[i]);
      const float wv = __half2float(weight[i]);
      row_out[i] = __float2half(wv * (xv * inv_rms));
    }

    __syncthreads();
  }
}

}  // namespace

void launch_rmsnorm_f16(const __half* x, const __half* weight, __half* out, std::int64_t num_rows,
                        std::int64_t hidden_size, float eps, cudaStream_t stream) {
  BARYTE_CHECK(num_rows >= 0, "launch_rmsnorm_f16: num_rows must be non-negative");
  BARYTE_CHECK(hidden_size >= 0, "launch_rmsnorm_f16: hidden_size must be non-negative");
  BARYTE_CHECK(eps >= 0.0f, "launch_rmsnorm_f16: eps must be non-negative");
  if (num_rows == 0 || hidden_size == 0) {
    return;
  }
  BARYTE_CHECK(x != nullptr && weight != nullptr && out != nullptr,
               "launch_rmsnorm_f16: null pointer passed for non-empty tensor");

  const int grid_x = static_cast<int>((std::min)(num_rows, kMaxGridDimX));
  const bool use_vec2 = ((hidden_size & 1) == 0) && is_aligned(x, alignof(__half2)) &&
                        is_aligned(weight, alignof(__half2)) && is_aligned(out, alignof(__half2));

  if (use_vec2) {
    const int block_size = choose_power_of_two_block_size(hidden_size >> 1);
    rmsnorm_f16_vec2_kernel<<<grid_x, block_size, 0, stream>>>(x, weight, out, num_rows,
                                                               hidden_size, eps);
  } else {
    const int block_size = choose_power_of_two_block_size(hidden_size);
    rmsnorm_f16_scalar_kernel<<<grid_x, block_size, 0, stream>>>(x, weight, out, num_rows,
                                                                 hidden_size, eps);
  }
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace baryte::kernels
