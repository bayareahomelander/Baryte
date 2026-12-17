#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

/**
 * @brief FP16 embedding table lookup with `int64_t` token IDs.
 *
 * Copies `weight[token_ids[tok], :]` into `out[tok, :]`. Out-of-bounds token IDs
 * (`id < 0 || id >= vocab_size`) write zeros to prevent illegal memory accesses.
 */
void launch_embedding_f16(const __half* weight, const std::int64_t* token_ids, __half* out,
                          std::int64_t num_tokens, std::int64_t vocab_size,
                          std::int64_t hidden_size, cudaStream_t stream);

/**
 * @brief FP16 embedding table lookup with `int32_t` token IDs.
 *
 * Copies `weight[token_ids[tok], :]` into `out[tok, :]`. Out-of-bounds token IDs
 * (`id < 0 || id >= vocab_size`) write zeros to prevent illegal memory accesses.
 */
void launch_embedding_i32_f16(const __half* weight, const std::int32_t* token_ids, __half* out,
                              std::int64_t num_tokens, std::int64_t vocab_size,
                              std::int64_t hidden_size, cudaStream_t stream);

}  // namespace baryte::kernels
