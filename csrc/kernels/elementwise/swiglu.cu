#include "kernels/elementwise/swiglu.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

constexpr int kBlockSize = 256;

__device__ __forceinline__ float swiglu_f32(float g, float u) {
  const float silu_g = g / (1.0f + expf(-g));
  return silu_g * u;
}

__global__ void swiglu_f16_vec2_kernel(const __half2* gate, const __half2* up, __half2* out,
                                       std::int64_t vec_numel) {
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < vec_numel; idx += stride) {
    const float2 g = __half22float2(gate[idx]);
    const float2 u = __half22float2(up[idx]);
    const float2 res = make_float2(swiglu_f32(g.x, u.x), swiglu_f32(g.y, u.y));
    out[idx] = __float22half2_rn(res);
  }
}

__global__ void swiglu_f16_scalar_kernel(const __half* gate, const __half* up, __half* out,
                                         std::int64_t numel) {
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < numel; idx += stride) {
    const float g = __half2float(gate[idx]);
    const float u = __half2float(up[idx]);
    out[idx] = __float2half(swiglu_f32(g, u));
  }
}

__global__ void swiglu_fused_f16_vec2_kernel(const __half2* __restrict__ gate_up,
                                             __half2* __restrict__ out, std::int64_t num_rows,
                                             std::int64_t vec_intermediate) {
  const std::int64_t row_stride = static_cast<std::int64_t>(gridDim.y);
  const std::int64_t col_stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);
  const std::int64_t col_start =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);

  for (std::int64_t row = static_cast<std::int64_t>(blockIdx.y); row < num_rows;
       row += row_stride) {
    const __half2* gate_row = gate_up + (row * 2) * vec_intermediate;
    const __half2* up_row = gate_row + vec_intermediate;
    __half2* out_row = out + row * vec_intermediate;

    for (std::int64_t col = col_start; col < vec_intermediate; col += col_stride) {
      const float2 g = __half22float2(gate_row[col]);
      const float2 u = __half22float2(up_row[col]);
      const float2 res = make_float2(swiglu_f32(g.x, u.x), swiglu_f32(g.y, u.y));
      out_row[col] = __float22half2_rn(res);
    }
  }
}

__global__ void swiglu_fused_f16_scalar_kernel(const __half* __restrict__ gate_up,
                                               __half* __restrict__ out, std::int64_t num_rows,
                                               std::int64_t intermediate_size) {
  const std::int64_t row_stride = static_cast<std::int64_t>(gridDim.y);
  const std::int64_t col_stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);
  const std::int64_t col_start =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);

  for (std::int64_t row = static_cast<std::int64_t>(blockIdx.y); row < num_rows;
       row += row_stride) {
    const __half* gate_row = gate_up + (row * 2) * intermediate_size;
    const __half* up_row = gate_row + intermediate_size;
    __half* out_row = out + row * intermediate_size;

    for (std::int64_t col = col_start; col < intermediate_size; col += col_stride) {
      const float g = __half2float(gate_row[col]);
      const float u = __half2float(up_row[col]);
      out_row[col] = __float2half(swiglu_f32(g, u));
    }
  }
}

__global__ void swiglu_interleaved_f16_vec2_kernel(const __half2* __restrict__ gate_up_interleaved,
                                                   __half2* __restrict__ out,
                                                   std::int64_t num_rows,
                                                   std::int64_t vec_intermediate) {
  const std::int64_t row_stride = static_cast<std::int64_t>(gridDim.y);
  const std::int64_t col_stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);
  const std::int64_t col_start =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);

  for (std::int64_t row = static_cast<std::int64_t>(blockIdx.y); row < num_rows;
       row += row_stride) {
    const __half2* in_row = gate_up_interleaved + (row * 2) * vec_intermediate;
    __half2* out_row = out + row * vec_intermediate;

    for (std::int64_t col = col_start; col < vec_intermediate; col += col_stride) {
      const std::int64_t block = col >> 2;
      const std::int64_t lane = col & 3;
      const std::int64_t gate_idx = (block << 3) + lane;
      const float2 g = __half22float2(in_row[gate_idx]);
      const float2 u = __half22float2(in_row[gate_idx + 4]);
      const float2 res = make_float2(swiglu_f32(g.x, u.x), swiglu_f32(g.y, u.y));
      out_row[col] = __float22half2_rn(res);
    }
  }
}

__global__ void swiglu_interleaved_f16_scalar_kernel(const __half* __restrict__ gate_up_interleaved,
                                                     __half* __restrict__ out,
                                                     std::int64_t num_rows,
                                                     std::int64_t intermediate_size) {
  const std::int64_t row_stride = static_cast<std::int64_t>(gridDim.y);
  const std::int64_t col_stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);
  const std::int64_t col_start =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);

  for (std::int64_t row = static_cast<std::int64_t>(blockIdx.y); row < num_rows;
       row += row_stride) {
    const __half* in_row = gate_up_interleaved + (row * 2) * intermediate_size;
    __half* out_row = out + row * intermediate_size;

    for (std::int64_t col = col_start; col < intermediate_size; col += col_stride) {
      const std::int64_t block = col >> 3;
      const std::int64_t elem = col & 7;
      const std::int64_t gate_idx = (block << 4) + elem;
      const float g = __half2float(in_row[gate_idx]);
      const float u = __half2float(in_row[gate_idx + 8]);
      out_row[col] = __float2half_rn(swiglu_f32(g, u));
    }
  }
}

}  // namespace

void launch_swiglu_f16(const __half* gate, const __half* up, __half* out, std::int64_t numel,
                       cudaStream_t stream) {
  BARYTE_CHECK(numel >= 0, "launch_swiglu_f16: numel must be non-negative");
  if (numel == 0) {
    return;
  }
  BARYTE_CHECK(gate != nullptr && up != nullptr && out != nullptr,
               "launch_swiglu_f16: null pointer passed for non-empty tensor");

  const bool use_vec2 = ((numel & 1) == 0) && is_aligned(gate, alignof(__half2)) &&
                        is_aligned(up, alignof(__half2)) && is_aligned(out, alignof(__half2));
  if (use_vec2) {
    const std::int64_t vec_numel = numel >> 1;
    const std::int64_t needed_blocks = ceil_div_i64(vec_numel, kBlockSize);
    const int grid_x = static_cast<int>((std::min)(needed_blocks, kMaxGridDimX));
    swiglu_f16_vec2_kernel<<<grid_x, kBlockSize, 0, stream>>>(
        reinterpret_cast<const __half2*>(gate), reinterpret_cast<const __half2*>(up),
        reinterpret_cast<__half2*>(out), vec_numel);
  } else {
    const std::int64_t needed_blocks = ceil_div_i64(numel, kBlockSize);
    const int grid_x = static_cast<int>((std::min)(needed_blocks, kMaxGridDimX));
    swiglu_f16_scalar_kernel<<<grid_x, kBlockSize, 0, stream>>>(gate, up, out, numel);
  }
  BARYTE_CUDA_CHECK_LAST();
}

void launch_swiglu_fused_f16(const __half* gate_up, __half* out, std::int64_t num_rows,
                             std::int64_t intermediate_size, cudaStream_t stream) {
  BARYTE_CHECK(num_rows >= 0, "launch_swiglu_fused_f16: num_rows must be non-negative");
  BARYTE_CHECK(intermediate_size >= 0,
               "launch_swiglu_fused_f16: intermediate_size must be non-negative");
  if (num_rows == 0 || intermediate_size == 0) {
    return;
  }
  BARYTE_CHECK(gate_up != nullptr && out != nullptr,
               "launch_swiglu_fused_f16: null pointer passed for non-empty tensor");

  const bool use_vec2 = ((intermediate_size & 1) == 0) && is_aligned(gate_up, alignof(__half2)) &&
                        is_aligned(out, alignof(__half2));
  const unsigned int grid_y = static_cast<unsigned int>((std::min)(num_rows, kMaxGridDimX));

  if (use_vec2) {
    const std::int64_t vec_intermediate = intermediate_size >> 1;
    const int block_size = choose_power_of_two_block_size(vec_intermediate, kBlockSize);
    const std::int64_t needed_x = ceil_div_i64(vec_intermediate, block_size);
    const unsigned int grid_x = static_cast<unsigned int>((std::min)(needed_x, kMaxGridDimX));
    const dim3 grid(grid_x, grid_y, 1u);
    swiglu_fused_f16_vec2_kernel<<<grid, static_cast<unsigned int>(block_size), 0, stream>>>(
        reinterpret_cast<const __half2*>(gate_up), reinterpret_cast<__half2*>(out), num_rows,
        vec_intermediate);
  } else {
    const int block_size = choose_power_of_two_block_size(intermediate_size, kBlockSize);
    const std::int64_t needed_x = ceil_div_i64(intermediate_size, block_size);
    const unsigned int grid_x = static_cast<unsigned int>((std::min)(needed_x, kMaxGridDimX));
    const dim3 grid(grid_x, grid_y, 1u);
    swiglu_fused_f16_scalar_kernel<<<grid, static_cast<unsigned int>(block_size), 0, stream>>>(
        gate_up, out, num_rows, intermediate_size);
  }
  BARYTE_CUDA_CHECK_LAST();
}

void launch_swiglu_interleaved_f16(const __half* gate_up_interleaved, __half* out,
                                   std::int64_t num_rows, std::int64_t intermediate_size,
                                   cudaStream_t stream) {
  BARYTE_CHECK(num_rows >= 0, "launch_swiglu_interleaved_f16: num_rows must be non-negative");
  BARYTE_CHECK(intermediate_size >= 0,
               "launch_swiglu_interleaved_f16: intermediate_size must be non-negative");
  BARYTE_CHECK((intermediate_size % 8) == 0,
               "launch_swiglu_interleaved_f16: intermediate_size must be divisible by 8");
  if (num_rows == 0 || intermediate_size == 0) {
    return;
  }
  BARYTE_CHECK(gate_up_interleaved != nullptr && out != nullptr,
               "launch_swiglu_interleaved_f16: null pointer passed for non-empty tensor");

  const std::size_t out_elems = checked_mul_size(
      static_cast<std::size_t>(num_rows), static_cast<std::size_t>(intermediate_size),
      "launch_swiglu_interleaved_f16: output element count overflow");
  const std::size_t in_elems = checked_mul_size(
      out_elems, 2u, "launch_swiglu_interleaved_f16: input element count overflow");
  const std::size_t in_bytes = checked_mul_size(
      in_elems, sizeof(__half), "launch_swiglu_interleaved_f16: input byte size overflow");
  const std::size_t out_bytes = checked_mul_size(
      out_elems, sizeof(__half), "launch_swiglu_interleaved_f16: output byte size overflow");

  const std::uintptr_t in_begin = reinterpret_cast<std::uintptr_t>(gate_up_interleaved);
  const std::uintptr_t out_begin = reinterpret_cast<std::uintptr_t>(out);
  BARYTE_CHECK(in_bytes <= (std::numeric_limits<std::uintptr_t>::max)() - in_begin &&
                   out_bytes <= (std::numeric_limits<std::uintptr_t>::max)() - out_begin,
               "launch_swiglu_interleaved_f16: pointer range overflow");
  const std::uintptr_t in_end = in_begin + in_bytes;
  const std::uintptr_t out_end = out_begin + out_bytes;
  BARYTE_CHECK(in_end <= out_begin || out_end <= in_begin,
               "launch_swiglu_interleaved_f16: input and output buffers must not overlap");

  const bool use_vec2 = is_aligned(gate_up_interleaved, alignof(__half2)) &&
                        is_aligned(out, alignof(__half2));
  const unsigned int grid_y = static_cast<unsigned int>((std::min)(num_rows, kMaxGridDimX));

  if (use_vec2) {
    const std::int64_t vec_intermediate = intermediate_size >> 1;
    const int block_size = choose_power_of_two_block_size(vec_intermediate, kBlockSize);
    const std::int64_t needed_x = ceil_div_i64(vec_intermediate, block_size);
    const unsigned int grid_x = static_cast<unsigned int>((std::min)(needed_x, kMaxGridDimX));
    const dim3 grid(grid_x, grid_y, 1u);
    swiglu_interleaved_f16_vec2_kernel<<<grid, static_cast<unsigned int>(block_size), 0, stream>>>(
        reinterpret_cast<const __half2*>(gate_up_interleaved), reinterpret_cast<__half2*>(out),
        num_rows, vec_intermediate);
  } else {
    const int block_size = choose_power_of_two_block_size(intermediate_size, kBlockSize);
    const std::int64_t needed_x = ceil_div_i64(intermediate_size, block_size);
    const unsigned int grid_x = static_cast<unsigned int>((std::min)(needed_x, kMaxGridDimX));
    const dim3 grid(grid_x, grid_y, 1u);
    swiglu_interleaved_f16_scalar_kernel<<<grid, static_cast<unsigned int>(block_size), 0,
                                           stream>>>(gate_up_interleaved, out, num_rows,
                                                     intermediate_size);
  }
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace baryte::kernels
