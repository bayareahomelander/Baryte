#include "kernels/attention/ref_attention.h"

#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

template <typename VecT>
__global__ void kv_cache_append_kernel(const VecT* k_src, const VecT* v_src, VecT* k_dst,
                                       VecT* v_dst, std::int64_t batch_size,
                                       std::int64_t num_tokens, std::int64_t vec_row_elems,
                                       std::int64_t vec_src_tok_stride, std::int64_t past_len,
                                       std::int64_t max_seq_len) {
  const std::int64_t batch_vecs = num_tokens * vec_row_elems;
  const std::int64_t x_start =
      static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
      static_cast<std::int64_t>(threadIdx.x);
  const std::int64_t x_stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);

  for (std::int64_t b = static_cast<std::int64_t>(blockIdx.y); b < batch_size;
       b += static_cast<std::int64_t>(gridDim.y)) {
    const std::int64_t dst_base = (b * max_seq_len + past_len) * vec_row_elems;
    const std::int64_t src_tok_base = b * num_tokens;
    for (std::int64_t i = x_start; i < batch_vecs; i += x_stride) {
      const std::int64_t t = i / vec_row_elems;
      const std::int64_t c = i - t * vec_row_elems;
      const std::int64_t src_idx = (src_tok_base + t) * vec_src_tok_stride + c;
      const VecT k_val = k_src[src_idx];
      const VecT v_val = v_src[src_idx];
      k_dst[dst_base + i] = k_val;
      v_dst[dst_base + i] = v_val;
    }
  }
}

template <int kBlockSize, int kItemsPerThread>
__global__ void ref_prefill_attention_f16_reg_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, __half* __restrict__ out, std::int64_t batch_size,
    std::int64_t q_len, std::int64_t kv_len, std::int64_t kv_seq_stride, std::int64_t past_len,
    std::int64_t num_q_heads, std::int64_t num_kv_heads, std::int64_t head_dim,
    std::int64_t q_tok_stride, float scale, bool causal) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float smem[2][kNumWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t total_bt = batch_size * q_len;
  const std::int64_t group_size = num_q_heads / num_kv_heads;
  const std::int64_t kv_token_stride = num_kv_heads * head_dim;

  for (std::int64_t bt = static_cast<std::int64_t>(blockIdx.x); bt < total_bt;
       bt += static_cast<std::int64_t>(gridDim.x)) {
    const std::int64_t b = bt / q_len;
    const std::int64_t t = bt - b * q_len;
    const std::int64_t max_key_pos =
        causal ? ((kv_len - 1 < past_len + t) ? (kv_len - 1) : (past_len + t)) : (kv_len - 1);

    for (std::int64_t qh = static_cast<std::int64_t>(blockIdx.y); qh < num_q_heads;
         qh += static_cast<std::int64_t>(gridDim.y)) {
      const std::int64_t q_offset = bt * q_tok_stride + qh * head_dim;
      const std::int64_t out_offset = (bt * num_q_heads + qh) * head_dim;
      const __half* q_row = q + q_offset;
      __half* out_row = out + out_offset;

      if (max_key_pos < 0) {
#pragma unroll
        for (int i = 0; i < kItemsPerThread; ++i) {
          const std::int64_t d = static_cast<std::int64_t>(tid + i * kBlockSize);
          if (d < head_dim) {
            out_row[d] = __float2half(0.0f);
          }
        }
        continue;
      }

      const std::int64_t kvh = qh / group_size;
      const std::int64_t kv_base_offset = (b * kv_seq_stride * num_kv_heads + kvh) * head_dim;
      const __half* k_base = k_cache + kv_base_offset;
      const __half* v_base = v_cache + kv_base_offset;

      float q_reg[kItemsPerThread];
      float acc_reg[kItemsPerThread];
#pragma unroll
      for (int i = 0; i < kItemsPerThread; ++i) {
        const std::int64_t d = static_cast<std::int64_t>(tid + i * kBlockSize);
        q_reg[i] = (d < head_dim) ? __half2float(q_row[d]) : 0.0f;
        acc_reg[i] = 0.0f;
      }

      float m = 0.0f;
      float l = 0.0f;

      for (std::int64_t s = 0; s <= max_key_pos; ++s) {
        const __half* k_row = k_base + s * kv_token_stride;
        float partial = 0.0f;
#pragma unroll
        for (int i = 0; i < kItemsPerThread; ++i) {
          const std::int64_t d = static_cast<std::int64_t>(tid + i * kBlockSize);
          if (d < head_dim) {
            partial = fmaf(q_reg[i], __half2float(k_row[d]), partial);
          }
        }

        const float dot = block_reduce_sum_db<kNumWarps>(partial, smem, static_cast<int>(s & 1));
        const float score = dot * scale;
        const __half* v_row = v_base + s * kv_token_stride;

        if (s == 0) {
          m = score;
          l = 1.0f;
#pragma unroll
          for (int i = 0; i < kItemsPerThread; ++i) {
            const std::int64_t d = static_cast<std::int64_t>(tid + i * kBlockSize);
            if (d < head_dim) {
              acc_reg[i] = __half2float(v_row[d]);
            }
          }
        } else if (score > m) {
          const float alpha = expf(m - score);
          l = fmaf(l, alpha, 1.0f);
#pragma unroll
          for (int i = 0; i < kItemsPerThread; ++i) {
            const std::int64_t d = static_cast<std::int64_t>(tid + i * kBlockSize);
            if (d < head_dim) {
              acc_reg[i] = fmaf(acc_reg[i], alpha, __half2float(v_row[d]));
            }
          }
          m = score;
        } else {
          const float p = expf(score - m);
          l += p;
#pragma unroll
          for (int i = 0; i < kItemsPerThread; ++i) {
            const std::int64_t d = static_cast<std::int64_t>(tid + i * kBlockSize);
            if (d < head_dim) {
              acc_reg[i] = fmaf(p, __half2float(v_row[d]), acc_reg[i]);
            }
          }
        }
      }

#pragma unroll
      for (int i = 0; i < kItemsPerThread; ++i) {
        const std::int64_t d = static_cast<std::int64_t>(tid + i * kBlockSize);
        if (d < head_dim) {
          out_row[d] = __float2half(acc_reg[i] / l);
        }
      }

      if constexpr (kNumWarps > 1) {
        __syncthreads();
      }
    }
  }
}

__global__ void ref_prefill_attention_f16_general_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, __half* __restrict__ out, std::int64_t batch_size,
    std::int64_t q_len, std::int64_t kv_len, std::int64_t kv_seq_stride, std::int64_t past_len,
    std::int64_t num_q_heads, std::int64_t num_kv_heads, std::int64_t head_dim,
    std::int64_t q_tok_stride, float scale, bool causal) {
  constexpr int kBlockSize = 256;
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  constexpr int kItemsPerThread = 4;
  constexpr std::int64_t kTileDim = static_cast<std::int64_t>(kBlockSize) * kItemsPerThread;
  __shared__ float smem[2][kNumWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t total_bt = batch_size * q_len;
  const std::int64_t group_size = num_q_heads / num_kv_heads;
  const std::int64_t kv_token_stride = num_kv_heads * head_dim;

  for (std::int64_t bt = static_cast<std::int64_t>(blockIdx.x); bt < total_bt;
       bt += static_cast<std::int64_t>(gridDim.x)) {
    const std::int64_t b = bt / q_len;
    const std::int64_t t = bt - b * q_len;
    const std::int64_t max_key_pos =
        causal ? ((kv_len - 1 < past_len + t) ? (kv_len - 1) : (past_len + t)) : (kv_len - 1);

    for (std::int64_t qh = static_cast<std::int64_t>(blockIdx.y); qh < num_q_heads;
         qh += static_cast<std::int64_t>(gridDim.y)) {
      const std::int64_t q_offset = bt * q_tok_stride + qh * head_dim;
      const std::int64_t out_offset = (bt * num_q_heads + qh) * head_dim;
      const __half* q_row = q + q_offset;
      __half* out_row = out + out_offset;

      if (max_key_pos < 0) {
        for (std::int64_t d = static_cast<std::int64_t>(tid); d < head_dim;
             d += static_cast<std::int64_t>(kBlockSize)) {
          out_row[d] = __float2half(0.0f);
        }
        continue;
      }

      const std::int64_t kvh = qh / group_size;
      const std::int64_t kv_base_offset = (b * kv_seq_stride * num_kv_heads + kvh) * head_dim;
      const __half* k_base = k_cache + kv_base_offset;
      const __half* v_base = v_cache + kv_base_offset;

      for (std::int64_t d_base = 0; d_base < head_dim; d_base += kTileDim) {
        float acc_reg[kItemsPerThread];
#pragma unroll
        for (int i = 0; i < kItemsPerThread; ++i) {
          acc_reg[i] = 0.0f;
        }

        float m = 0.0f;
        float l = 0.0f;

        for (std::int64_t s = 0; s <= max_key_pos; ++s) {
          const __half* k_row = k_base + s * kv_token_stride;
          float partial = 0.0f;
          for (std::int64_t d = static_cast<std::int64_t>(tid); d < head_dim;
               d += static_cast<std::int64_t>(kBlockSize)) {
            partial = fmaf(__half2float(q_row[d]), __half2float(k_row[d]), partial);
          }

          const float dot = block_reduce_sum_db<kNumWarps>(partial, smem, static_cast<int>(s & 1));
          const float score = dot * scale;
          const __half* v_row = v_base + s * kv_token_stride;

          if (s == 0) {
            m = score;
            l = 1.0f;
#pragma unroll
            for (int i = 0; i < kItemsPerThread; ++i) {
              const std::int64_t d = d_base + static_cast<std::int64_t>(tid + i * kBlockSize);
              if (d < head_dim) {
                acc_reg[i] = __half2float(v_row[d]);
              }
            }
          } else if (score > m) {
            const float alpha = expf(m - score);
            l = fmaf(l, alpha, 1.0f);
#pragma unroll
            for (int i = 0; i < kItemsPerThread; ++i) {
              const std::int64_t d = d_base + static_cast<std::int64_t>(tid + i * kBlockSize);
              if (d < head_dim) {
                acc_reg[i] = fmaf(acc_reg[i], alpha, __half2float(v_row[d]));
              }
            }
            m = score;
          } else {
            const float p = expf(score - m);
            l += p;
#pragma unroll
            for (int i = 0; i < kItemsPerThread; ++i) {
              const std::int64_t d = d_base + static_cast<std::int64_t>(tid + i * kBlockSize);
              if (d < head_dim) {
                acc_reg[i] = fmaf(p, __half2float(v_row[d]), acc_reg[i]);
              }
            }
          }
        }

#pragma unroll
        for (int i = 0; i < kItemsPerThread; ++i) {
          const std::int64_t d = d_base + static_cast<std::int64_t>(tid + i * kBlockSize);
          if (d < head_dim) {
            out_row[d] = __float2half(acc_reg[i] / l);
          }
        }

        __syncthreads();
      }
    }
  }
}

template <int kNumWarps, int kMaxHeadDim>
__global__ void ref_decode_attention_f16_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, __half* __restrict__ out, std::int64_t batch_size,
    std::int64_t kv_len, std::int64_t kv_seq_stride, std::int64_t num_q_heads,
    std::int64_t num_kv_heads, std::int64_t head_dim, std::int64_t q_tok_stride, float scale) {
  constexpr int kBlockSize = kNumWarps * kWarpSize;
  constexpr int kElemsPerLane = kMaxHeadDim / kWarpSize;

  __shared__ float smem_m[kNumWarps];
  __shared__ float smem_l[kNumWarps];
  __shared__ float smem_acc[kNumWarps][kMaxHeadDim];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & (kWarpSize - 1);
  const int warp_id = tid >> 5;
  const int head_dim_i = static_cast<int>(head_dim);
  const std::int64_t group_size = num_q_heads / num_kv_heads;
  const std::int64_t kv_token_stride = num_kv_heads * head_dim;

  for (std::int64_t b = static_cast<std::int64_t>(blockIdx.y); b < batch_size;
       b += static_cast<std::int64_t>(gridDim.y)) {
    for (std::int64_t qh = static_cast<std::int64_t>(blockIdx.x); qh < num_q_heads;
         qh += static_cast<std::int64_t>(gridDim.x)) {
      const std::int64_t q_offset = b * q_tok_stride + qh * head_dim;
      const std::int64_t out_offset = (b * num_q_heads + qh) * head_dim;
      const __half* q_row = q + q_offset;
      __half* out_row = out + out_offset;

      if (kv_len == 0) {
        for (int d = tid; d < head_dim_i; d += kBlockSize) {
          out_row[d] = __float2half(0.0f);
        }
        continue;
      }

      const std::int64_t kvh = qh / group_size;
      const std::int64_t kv_base_offset = (b * kv_seq_stride * num_kv_heads + kvh) * head_dim;
      const __half* k_base = k_cache + kv_base_offset;
      const __half* v_base = v_cache + kv_base_offset;

      float q_reg[kElemsPerLane];
      float acc_reg[kElemsPerLane];
#pragma unroll
      for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane + i * kWarpSize;
        q_reg[i] = (d < head_dim_i) ? __half2float(q_row[d]) : 0.0f;
        acc_reg[i] = 0.0f;
      }

      float m_w = -CUDART_INF_F;
      float l_w = 0.0f;
      bool has_keys = false;

      for (std::int64_t s = static_cast<std::int64_t>(warp_id); s < kv_len;
           s += static_cast<std::int64_t>(kNumWarps)) {
        const __half* k_row = k_base + s * kv_token_stride;
        float partial = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
          const int d = lane + i * kWarpSize;
          if (d < head_dim_i) {
            partial = fmaf(q_reg[i], __half2float(k_row[d]), partial);
          }
        }

        const float dot = __shfl_sync(0xffffffffu, warp_reduce_sum(partial), 0);
        const float score = dot * scale;
        const __half* v_row = v_base + s * kv_token_stride;

        if (!has_keys) {
          has_keys = true;
          m_w = score;
          l_w = 1.0f;
#pragma unroll
          for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim_i) {
              acc_reg[i] = __half2float(v_row[d]);
            }
          }
        } else if (score > m_w) {
          const float alpha = expf(m_w - score);
          l_w = fmaf(l_w, alpha, 1.0f);
#pragma unroll
          for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim_i) {
              acc_reg[i] = fmaf(acc_reg[i], alpha, __half2float(v_row[d]));
            }
          }
          m_w = score;
        } else {
          const float p = expf(score - m_w);
          l_w += p;
#pragma unroll
          for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim_i) {
              acc_reg[i] = fmaf(p, __half2float(v_row[d]), acc_reg[i]);
            }
          }
        }
      }

      if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
      }
#pragma unroll
      for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < head_dim_i) {
          smem_acc[warp_id][d] = acc_reg[i];
        }
      }
      __syncthreads();

      for (int d = tid; d < head_dim_i; d += kBlockSize) {
        float m_global = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
          if (smem_l[w] > 0.0f) {
            m_global = fmaxf(m_global, smem_m[w]);
          }
        }

        float l_global = 0.0f;
        float acc_global = 0.0f;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
          const float lw = smem_l[w];
          if (lw > 0.0f) {
            const float mw = smem_m[w];
            const float scale_w = (mw == m_global) ? 1.0f : expf(mw - m_global);
            l_global = fmaf(lw, scale_w, l_global);
            acc_global = fmaf(smem_acc[w][d], scale_w, acc_global);
          }
        }

        out_row[d] = __float2half(acc_global / l_global);
      }

      __syncthreads();
    }
  }
}

template <typename VecT>
void dispatch_kv_cache_append(const __half* k_new, const __half* v_new, __half* k_cache,
                              __half* v_cache, std::int64_t batch_size, std::int64_t num_tokens,
                              std::int64_t row_elems, std::int64_t src_tok_stride,
                              std::int64_t past_len, std::int64_t max_seq_len,
                              cudaStream_t stream) {
  constexpr std::int64_t kElemsPerVec = static_cast<std::int64_t>(sizeof(VecT) / sizeof(__half));
  const std::int64_t vec_row_elems = row_elems / kElemsPerVec;
  const std::int64_t vec_src_tok_stride = src_tok_stride / kElemsPerVec;
  const std::int64_t batch_vecs = num_tokens * vec_row_elems;
  const int block_size = choose_power_of_two_block_size(batch_vecs, 256);
  const std::int64_t needed_blocks_x = ceil_div_i64(batch_vecs, block_size);
  const dim3 grid(static_cast<unsigned int>((std::min)(needed_blocks_x, kMaxGridDimX)),
                  static_cast<unsigned int>((std::min)(batch_size, kMaxGridDimX)), 1u);
  kv_cache_append_kernel<VecT><<<grid, block_size, 0, stream>>>(
      reinterpret_cast<const VecT*>(k_new), reinterpret_cast<const VecT*>(v_new),
      reinterpret_cast<VecT*>(k_cache), reinterpret_cast<VecT*>(v_cache), batch_size, num_tokens,
      vec_row_elems, vec_src_tok_stride, past_len, max_seq_len);
}

}  // namespace

void launch_kv_cache_append_f16(const __half* k_new, const __half* v_new, __half* k_cache,
                                __half* v_cache, std::int64_t batch_size, std::int64_t num_tokens,
                                std::int64_t num_kv_heads, std::int64_t head_dim,
                                std::int64_t past_len, std::int64_t max_seq_len,
                                cudaStream_t stream, std::int64_t kv_token_stride) {
  BARYTE_CHECK(batch_size >= 0, "launch_kv_cache_append_f16: batch_size must be non-negative");
  BARYTE_CHECK(num_tokens >= 0, "launch_kv_cache_append_f16: num_tokens must be non-negative");
  BARYTE_CHECK(num_kv_heads >= 0, "launch_kv_cache_append_f16: num_kv_heads must be non-negative");
  BARYTE_CHECK(head_dim >= 0, "launch_kv_cache_append_f16: head_dim must be non-negative");
  BARYTE_CHECK(past_len >= 0, "launch_kv_cache_append_f16: past_len must be non-negative");
  BARYTE_CHECK(max_seq_len >= 0, "launch_kv_cache_append_f16: max_seq_len must be non-negative");
  BARYTE_CHECK(past_len <= max_seq_len && num_tokens <= max_seq_len - past_len,
               "launch_kv_cache_append_f16: past_len + num_tokens exceeds max_seq_len");

  const std::int64_t row_elems = checked_mul_i64(
      num_kv_heads, head_dim, "launch_kv_cache_append_f16: num_kv_heads * head_dim overflow");
  const std::int64_t resolved_src_stride = (kv_token_stride == 0) ? row_elems : kv_token_stride;
  if (row_elems > 0) {
    BARYTE_CHECK(resolved_src_stride >= row_elems,
                 "launch_kv_cache_append_f16: kv_token_stride must be >= num_kv_heads * head_dim");
  }

  if (batch_size == 0 || num_tokens == 0 || num_kv_heads == 0 || head_dim == 0) {
    return;
  }

  BARYTE_CHECK(k_new != nullptr && v_new != nullptr && k_cache != nullptr && v_cache != nullptr,
               "launch_kv_cache_append_f16: null pointer passed for non-empty tensor");

  const bool use_uint4 = ((row_elems & 7) == 0) && ((resolved_src_stride & 7) == 0) &&
                         is_aligned(k_new, alignof(uint4)) && is_aligned(v_new, alignof(uint4)) &&
                         is_aligned(k_cache, alignof(uint4)) && is_aligned(v_cache, alignof(uint4));
  const bool use_half2 = !use_uint4 && ((row_elems & 1) == 0) && ((resolved_src_stride & 1) == 0) &&
                         is_aligned(k_new, alignof(__half2)) &&
                         is_aligned(v_new, alignof(__half2)) &&
                         is_aligned(k_cache, alignof(__half2)) &&
                         is_aligned(v_cache, alignof(__half2));

  if (use_uint4) {
    dispatch_kv_cache_append<uint4>(k_new, v_new, k_cache, v_cache, batch_size, num_tokens,
                                    row_elems, resolved_src_stride, past_len, max_seq_len,
                                    stream);
  } else if (use_half2) {
    dispatch_kv_cache_append<__half2>(k_new, v_new, k_cache, v_cache, batch_size, num_tokens,
                                      row_elems, resolved_src_stride, past_len, max_seq_len,
                                      stream);
  } else {
    dispatch_kv_cache_append<__half>(k_new, v_new, k_cache, v_cache, batch_size, num_tokens,
                                     row_elems, resolved_src_stride, past_len, max_seq_len,
                                     stream);
  }
  BARYTE_CUDA_CHECK_LAST();
}

void launch_ref_prefill_attention_f16(const __half* q, const __half* k_cache,
                                      const __half* v_cache, __half* out, std::int64_t batch_size,
                                      std::int64_t q_len, std::int64_t kv_len,
                                      std::int64_t kv_seq_stride, std::int64_t past_len,
                                      std::int64_t num_q_heads, std::int64_t num_kv_heads,
                                      std::int64_t head_dim, float scale, bool causal,
                                      cudaStream_t stream, std::int64_t q_token_stride) {
  BARYTE_CHECK(batch_size >= 0,
               "launch_ref_prefill_attention_f16: batch_size must be non-negative");
  BARYTE_CHECK(q_len >= 0, "launch_ref_prefill_attention_f16: q_len must be non-negative");
  BARYTE_CHECK(kv_len >= 0, "launch_ref_prefill_attention_f16: kv_len must be non-negative");
  BARYTE_CHECK(past_len >= 0, "launch_ref_prefill_attention_f16: past_len must be non-negative");
  BARYTE_CHECK(num_q_heads > 0, "launch_ref_prefill_attention_f16: num_q_heads must be positive");
  BARYTE_CHECK(num_kv_heads > 0,
               "launch_ref_prefill_attention_f16: num_kv_heads must be positive");
  BARYTE_CHECK(head_dim > 0, "launch_ref_prefill_attention_f16: head_dim must be positive");
  BARYTE_CHECK((num_q_heads % num_kv_heads) == 0,
               "launch_ref_prefill_attention_f16: num_q_heads must be divisible by num_kv_heads");
  BARYTE_CHECK(scale >= 0.0f && std::isfinite(scale),
               "launch_ref_prefill_attention_f16: scale must be finite and non-negative");

  const std::int64_t min_q_stride = checked_mul_i64(
      num_q_heads, head_dim, "launch_ref_prefill_attention_f16: num_q_heads * head_dim overflow");
  const std::int64_t resolved_q_stride = (q_token_stride == 0) ? min_q_stride : q_token_stride;
  BARYTE_CHECK(resolved_q_stride >= min_q_stride,
               "launch_ref_prefill_attention_f16: q_token_stride must be >= num_q_heads * head_dim");

  const std::int64_t resolved_kv_stride = (kv_seq_stride <= 0) ? kv_len : kv_seq_stride;
  BARYTE_CHECK(resolved_kv_stride >= kv_len,
               "launch_ref_prefill_attention_f16: kv_seq_stride must be >= kv_len");

  const float resolved_scale =
      (scale <= 0.0f) ? (1.0f / std::sqrt(static_cast<float>(head_dim))) : scale;

  if (batch_size == 0 || q_len == 0) {
    return;
  }

  BARYTE_CHECK(q != nullptr && out != nullptr,
               "launch_ref_prefill_attention_f16: q and out pointers must not be null");
  if (kv_len > 0) {
    BARYTE_CHECK(k_cache != nullptr && v_cache != nullptr,
                 "launch_ref_prefill_attention_f16: k_cache and v_cache pointers must not be null "
                 "when kv_len > 0");
  }

  const std::int64_t total_bt = batch_size * q_len;
  const dim3 grid(static_cast<unsigned int>((std::min)(total_bt, kMaxGridDimX)),
                  static_cast<unsigned int>((std::min)(num_q_heads, kMaxGridDimX)), 1u);

  if (head_dim <= 32) {
    ref_prefill_attention_f16_reg_kernel<32, 1><<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, out, batch_size, q_len, kv_len, resolved_kv_stride, past_len,
        num_q_heads, num_kv_heads, head_dim, resolved_q_stride, resolved_scale, causal);
  } else if (head_dim <= 64) {
    ref_prefill_attention_f16_reg_kernel<64, 1><<<grid, 64, 0, stream>>>(
        q, k_cache, v_cache, out, batch_size, q_len, kv_len, resolved_kv_stride, past_len,
        num_q_heads, num_kv_heads, head_dim, resolved_q_stride, resolved_scale, causal);
  } else if (head_dim <= 128) {
    ref_prefill_attention_f16_reg_kernel<128, 1><<<grid, 128, 0, stream>>>(
        q, k_cache, v_cache, out, batch_size, q_len, kv_len, resolved_kv_stride, past_len,
        num_q_heads, num_kv_heads, head_dim, resolved_q_stride, resolved_scale, causal);
  } else if (head_dim <= 256) {
    ref_prefill_attention_f16_reg_kernel<256, 1><<<grid, 256, 0, stream>>>(
        q, k_cache, v_cache, out, batch_size, q_len, kv_len, resolved_kv_stride, past_len,
        num_q_heads, num_kv_heads, head_dim, resolved_q_stride, resolved_scale, causal);
  } else if (head_dim <= 512) {
    ref_prefill_attention_f16_reg_kernel<256, 2><<<grid, 256, 0, stream>>>(
        q, k_cache, v_cache, out, batch_size, q_len, kv_len, resolved_kv_stride, past_len,
        num_q_heads, num_kv_heads, head_dim, resolved_q_stride, resolved_scale, causal);
  } else {
    ref_prefill_attention_f16_general_kernel<<<grid, 256, 0, stream>>>(
        q, k_cache, v_cache, out, batch_size, q_len, kv_len, resolved_kv_stride, past_len,
        num_q_heads, num_kv_heads, head_dim, resolved_q_stride, resolved_scale, causal);
  }
  BARYTE_CUDA_CHECK_LAST();
}

void launch_ref_decode_attention_f16(const __half* q, const __half* k_cache,
                                     const __half* v_cache, __half* out, std::int64_t batch_size,
                                     std::int64_t kv_len, std::int64_t kv_seq_stride,
                                     std::int64_t num_q_heads, std::int64_t num_kv_heads,
                                     std::int64_t head_dim, float scale, cudaStream_t stream,
                                     std::int64_t q_token_stride) {
  BARYTE_CHECK(batch_size >= 0,
               "launch_ref_decode_attention_f16: batch_size must be non-negative");
  BARYTE_CHECK(kv_len >= 0, "launch_ref_decode_attention_f16: kv_len must be non-negative");
  BARYTE_CHECK(num_q_heads > 0, "launch_ref_decode_attention_f16: num_q_heads must be positive");
  BARYTE_CHECK(num_kv_heads > 0,
               "launch_ref_decode_attention_f16: num_kv_heads must be positive");
  BARYTE_CHECK(head_dim > 0, "launch_ref_decode_attention_f16: head_dim must be positive");
  BARYTE_CHECK((num_q_heads % num_kv_heads) == 0,
               "launch_ref_decode_attention_f16: num_q_heads must be divisible by num_kv_heads");
  BARYTE_CHECK(scale >= 0.0f && std::isfinite(scale),
               "launch_ref_decode_attention_f16: scale must be finite and non-negative");

  const std::int64_t min_q_stride = checked_mul_i64(
      num_q_heads, head_dim, "launch_ref_decode_attention_f16: num_q_heads * head_dim overflow");
  const std::int64_t resolved_q_stride = (q_token_stride == 0) ? min_q_stride : q_token_stride;
  BARYTE_CHECK(resolved_q_stride >= min_q_stride,
               "launch_ref_decode_attention_f16: q_token_stride must be >= num_q_heads * head_dim");

  const std::int64_t resolved_kv_stride = (kv_seq_stride <= 0) ? kv_len : kv_seq_stride;
  BARYTE_CHECK(resolved_kv_stride >= kv_len,
               "launch_ref_decode_attention_f16: kv_seq_stride must be >= kv_len");

  const float resolved_scale =
      (scale <= 0.0f) ? (1.0f / std::sqrt(static_cast<float>(head_dim))) : scale;

  if (batch_size == 0) {
    return;
  }

  BARYTE_CHECK(q != nullptr && out != nullptr,
               "launch_ref_decode_attention_f16: q and out pointers must not be null");
  if (kv_len > 0) {
    BARYTE_CHECK(k_cache != nullptr && v_cache != nullptr,
                 "launch_ref_decode_attention_f16: k_cache and v_cache pointers must not be null "
                 "when kv_len > 0");
  }

  if (head_dim > 256) {
    launch_ref_prefill_attention_f16(q, k_cache, v_cache, out, batch_size, /*q_len=*/1, kv_len,
                                     resolved_kv_stride, /*past_len=*/0, num_q_heads, num_kv_heads,
                                     head_dim, resolved_scale, /*causal=*/false, stream,
                                     resolved_q_stride);
    return;
  }

  constexpr int kDecodeWarps = 8;
  constexpr int kDecodeBlockSize = kDecodeWarps * kWarpSize;
  const dim3 grid(static_cast<unsigned int>((std::min)(num_q_heads, kMaxGridDimX)),
                  static_cast<unsigned int>((std::min)(batch_size, kMaxGridDimX)), 1u);

  if (head_dim <= 32) {
    ref_decode_attention_f16_kernel<kDecodeWarps, 32><<<grid, kDecodeBlockSize, 0, stream>>>(
        q, k_cache, v_cache, out, batch_size, kv_len, resolved_kv_stride, num_q_heads, num_kv_heads,
        head_dim, resolved_q_stride, resolved_scale);
  } else if (head_dim <= 64) {
    ref_decode_attention_f16_kernel<kDecodeWarps, 64><<<grid, kDecodeBlockSize, 0, stream>>>(
        q, k_cache, v_cache, out, batch_size, kv_len, resolved_kv_stride, num_q_heads, num_kv_heads,
        head_dim, resolved_q_stride, resolved_scale);
  } else if (head_dim <= 128) {
    ref_decode_attention_f16_kernel<kDecodeWarps, 128><<<grid, kDecodeBlockSize, 0, stream>>>(
        q, k_cache, v_cache, out, batch_size, kv_len, resolved_kv_stride, num_q_heads, num_kv_heads,
        head_dim, resolved_q_stride, resolved_scale);
  } else {
    ref_decode_attention_f16_kernel<kDecodeWarps, 256><<<grid, kDecodeBlockSize, 0, stream>>>(
        q, k_cache, v_cache, out, batch_size, kv_len, resolved_kv_stride, num_q_heads, num_kv_heads,
        head_dim, resolved_q_stride, resolved_scale);
  }
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace baryte::kernels
