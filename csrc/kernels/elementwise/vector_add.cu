#include "kernels/elementwise/vector_add.h"

#include <algorithm>
#include <cstdint>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

constexpr int kBlockSize = 256;

// Note: `out` may alias `a` or `b` (e.g. residual adds in TransformerLayer), so pointers are
// intentionally unqualified (no `__restrict__`) to avoid aliasing UB.
__global__ void vector_add_f32_kernel(const float* a, const float* b, float* out,
                                      std::int64_t numel) {
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < numel; idx += stride) {
    out[idx] = a[idx] + b[idx];
  }
}

__global__ void vector_add_f16_kernel(const __half* a, const __half* b, __half* out,
                                      std::int64_t numel) {
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < numel; idx += stride) {
    out[idx] = __float2half(__half2float(a[idx]) + __half2float(b[idx]));
  }
}

}  // namespace

void launch_vector_add_f32(const float* a, const float* b, float* out, std::int64_t numel,
                           cudaStream_t stream) {
  BARYTE_CHECK(numel >= 0, "launch_vector_add_f32: numel must be non-negative");
  if (numel == 0) {
    return;
  }
  BARYTE_CHECK(a != nullptr && b != nullptr && out != nullptr,
               "launch_vector_add_f32: null pointer passed for non-empty tensor");

  const std::int64_t needed_blocks = ceil_div_i64(numel, kBlockSize);
  const int grid_x = static_cast<int>((std::min)(needed_blocks, kMaxGridDimX));
  vector_add_f32_kernel<<<grid_x, kBlockSize, 0, stream>>>(a, b, out, numel);
  BARYTE_CUDA_CHECK_LAST();
}

void launch_vector_add_f16(const __half* a, const __half* b, __half* out, std::int64_t numel,
                           cudaStream_t stream) {
  BARYTE_CHECK(numel >= 0, "launch_vector_add_f16: numel must be non-negative");
  if (numel == 0) {
    return;
  }
  BARYTE_CHECK(a != nullptr && b != nullptr && out != nullptr,
               "launch_vector_add_f16: null pointer passed for non-empty tensor");

  const std::int64_t needed_blocks = ceil_div_i64(numel, kBlockSize);
  const int grid_x = static_cast<int>((std::min)(needed_blocks, kMaxGridDimX));
  vector_add_f16_kernel<<<grid_x, kBlockSize, 0, stream>>>(a, b, out, numel);
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace baryte::kernels
