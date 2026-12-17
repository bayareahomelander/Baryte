#include "kernels/elementwise/embedding.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

constexpr int kBlockSize = 256;

template <typename VecT>
struct ZeroValue;

template <>
struct ZeroValue<uint4> {
  __device__ __forceinline__ static uint4 get() { return make_uint4(0u, 0u, 0u, 0u); }
};

template <>
struct ZeroValue<__half2> {
  __device__ __forceinline__ static __half2 get() { return __float2half2_rn(0.0f); }
};

template <>
struct ZeroValue<__half> {
  __device__ __forceinline__ static __half get() { return __float2half(0.0f); }
};

template <typename IndexT, typename VecT>
__global__ void embedding_f16_kernel(const VecT* __restrict__ weight,
                                     const IndexT* __restrict__ token_ids,
                                     VecT* __restrict__ out, std::int64_t num_tokens,
                                     std::int64_t vocab_size, std::int64_t row_vecs) {
  const std::int64_t row_stride = static_cast<std::int64_t>(gridDim.y);
  const std::int64_t col_stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);
  const std::int64_t col_start =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);

  const VecT zero_val = ZeroValue<VecT>::get();

  for (std::int64_t tok = static_cast<std::int64_t>(blockIdx.y); tok < num_tokens;
       tok += row_stride) {
    const std::int64_t id = static_cast<std::int64_t>(token_ids[tok]);
    const bool valid = (id >= 0) && (id < vocab_size);
    const VecT* src_row = valid ? (weight + id * row_vecs) : nullptr;
    VecT* dst_row = out + tok * row_vecs;

    for (std::int64_t col = col_start; col < row_vecs; col += col_stride) {
      dst_row[col] = valid ? src_row[col] : zero_val;
    }
  }
}

template <typename IndexT>
void launch_embedding_impl(const __half* weight, const IndexT* token_ids, __half* out,
                           std::int64_t num_tokens, std::int64_t vocab_size,
                           std::int64_t hidden_size, cudaStream_t stream, const char* op_name) {
  BARYTE_CHECK(num_tokens >= 0, std::string(op_name) + ": num_tokens must be non-negative");
  BARYTE_CHECK(vocab_size >= 0, std::string(op_name) + ": vocab_size must be non-negative");
  BARYTE_CHECK(hidden_size >= 0, std::string(op_name) + ": hidden_size must be non-negative");

  if (num_tokens == 0 || hidden_size == 0) {
    return;
  }

  BARYTE_CHECK(token_ids != nullptr && out != nullptr,
               std::string(op_name) + ": token_ids and out must not be null for non-empty tensor");
  BARYTE_CHECK(vocab_size == 0 || weight != nullptr,
               std::string(op_name) + ": weight must not be null when vocab_size > 0");

  const unsigned int grid_y = static_cast<unsigned int>((std::min)(num_tokens, kMaxGridDimX));

  const bool weight_aligned_16 = (vocab_size == 0) || is_aligned(weight, alignof(uint4));
  const bool weight_aligned_4 = (vocab_size == 0) || is_aligned(weight, alignof(__half2));

  if (((hidden_size & 7) == 0) && weight_aligned_16 && is_aligned(out, alignof(uint4))) {
    const std::int64_t row_vecs = hidden_size >> 3;
    const int block_size = choose_power_of_two_block_size(row_vecs, kBlockSize);
    const std::int64_t needed_x = ceil_div_i64(row_vecs, block_size);
    const unsigned int grid_x = static_cast<unsigned int>((std::min)(needed_x, kMaxGridDimX));
    const dim3 grid(grid_x, grid_y, 1u);
    embedding_f16_kernel<IndexT, uint4><<<grid, static_cast<unsigned int>(block_size), 0, stream>>>(
        reinterpret_cast<const uint4*>(weight), token_ids, reinterpret_cast<uint4*>(out),
        num_tokens, vocab_size, row_vecs);
  } else if (((hidden_size & 1) == 0) && weight_aligned_4 && is_aligned(out, alignof(__half2))) {
    const std::int64_t row_vecs = hidden_size >> 1;
    const int block_size = choose_power_of_two_block_size(row_vecs, kBlockSize);
    const std::int64_t needed_x = ceil_div_i64(row_vecs, block_size);
    const unsigned int grid_x = static_cast<unsigned int>((std::min)(needed_x, kMaxGridDimX));
    const dim3 grid(grid_x, grid_y, 1u);
    embedding_f16_kernel<IndexT, __half2>
        <<<grid, static_cast<unsigned int>(block_size), 0, stream>>>(
            reinterpret_cast<const __half2*>(weight), token_ids, reinterpret_cast<__half2*>(out),
            num_tokens, vocab_size, row_vecs);
  } else {
    const std::int64_t row_vecs = hidden_size;
    const int block_size = choose_power_of_two_block_size(row_vecs, kBlockSize);
    const std::int64_t needed_x = ceil_div_i64(row_vecs, block_size);
    const unsigned int grid_x = static_cast<unsigned int>((std::min)(needed_x, kMaxGridDimX));
    const dim3 grid(grid_x, grid_y, 1u);
    embedding_f16_kernel<IndexT, __half>
        <<<grid, static_cast<unsigned int>(block_size), 0, stream>>>(
            weight, token_ids, out, num_tokens, vocab_size, row_vecs);
  }
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace

void launch_embedding_f16(const __half* weight, const std::int64_t* token_ids, __half* out,
                          std::int64_t num_tokens, std::int64_t vocab_size,
                          std::int64_t hidden_size, cudaStream_t stream) {
  launch_embedding_impl<std::int64_t>(weight, token_ids, out, num_tokens, vocab_size, hidden_size,
                                      stream, "launch_embedding_f16");
}

void launch_embedding_i32_f16(const __half* weight, const std::int32_t* token_ids, __half* out,
                              std::int64_t num_tokens, std::int64_t vocab_size,
                              std::int64_t hidden_size, cudaStream_t stream) {
  launch_embedding_impl<std::int32_t>(weight, token_ids, out, num_tokens, vocab_size, hidden_size,
                                      stream, "launch_embedding_i32_f16");
}

}  // namespace baryte::kernels
