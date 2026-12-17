#include "kernels/elementwise/rope.h"

#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

constexpr std::int64_t kBuildPositionsPerBlock = 16;

__global__ void build_rope_tables_f32_kernel(float* __restrict__ cos_table,
                                             float* __restrict__ sin_table,
                                             std::int64_t max_seq_len, std::int64_t rotary_dim,
                                             double rope_theta) {
  const std::int64_t half_dim = rotary_dim >> 1;
  const double rotary_dim_d = static_cast<double>(rotary_dim);
  const std::int64_t tile_stride = static_cast<std::int64_t>(gridDim.x) * kBuildPositionsPerBlock;

  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < half_dim;
       i += static_cast<std::int64_t>(blockDim.x)) {
    const double exponent = (2.0 * static_cast<double>(i)) / rotary_dim_d;
    const double inv_freq = 1.0 / pow(rope_theta, exponent);

    for (std::int64_t pos_base = static_cast<std::int64_t>(blockIdx.x) * kBuildPositionsPerBlock;
         pos_base < max_seq_len; pos_base += tile_stride) {
      const std::int64_t pos_end =
          (pos_base + kBuildPositionsPerBlock < max_seq_len) ? (pos_base + kBuildPositionsPerBlock)
                                                             : max_seq_len;
      for (std::int64_t pos = pos_base; pos < pos_end; ++pos) {
        const double angle = static_cast<double>(pos) * inv_freq;
        double s_d = 0.0;
        double c_d = 0.0;
        sincos(angle, &s_d, &c_d);
        const std::int64_t idx = pos * half_dim + i;
        cos_table[idx] = static_cast<float>(c_d);
        sin_table[idx] = static_cast<float>(s_d);
      }
    }
  }
}

__global__ void rope_f16_kernel(const __half* q_in, const __half* k_in,
                                const std::int64_t* __restrict__ positions, __half* q_out,
                                __half* k_out, std::int64_t num_tokens, std::int64_t num_q_heads,
                                std::int64_t num_kv_heads, std::int64_t head_dim,
                                std::int64_t rotary_dim, double rope_theta,
                                std::int64_t q_tok_stride, std::int64_t k_tok_stride) {
  const std::int64_t half_dim = rotary_dim >> 1;
  const double rotary_dim_d = static_cast<double>(rotary_dim);

  for (std::int64_t tok = static_cast<std::int64_t>(blockIdx.x); tok < num_tokens;
       tok += static_cast<std::int64_t>(gridDim.x)) {
    const double pos = static_cast<double>(positions[tok]);
    const std::int64_t q_tok_offset = tok * q_tok_stride;
    const std::int64_t k_tok_offset = tok * k_tok_stride;

    for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < half_dim;
         i += static_cast<std::int64_t>(blockDim.x)) {
      const double exponent = (2.0 * static_cast<double>(i)) / rotary_dim_d;
      const double inv_freq = 1.0 / pow(rope_theta, exponent);
      const double angle = pos * inv_freq;
      double s_d = 0.0;
      double c_d = 0.0;
      sincos(angle, &s_d, &c_d);
      const float c = static_cast<float>(c_d);
      const float s = static_cast<float>(s_d);

      for (std::int64_t h = 0; h < num_q_heads; ++h) {
        const std::int64_t base = q_tok_offset + h * head_dim;
        const float x0 = __half2float(q_in[base + i]);
        const float x1 = __half2float(q_in[base + i + half_dim]);
        q_out[base + i] = __float2half(x0 * c - x1 * s);
        q_out[base + i + half_dim] = __float2half(x1 * c + x0 * s);
      }

      for (std::int64_t h = 0; h < num_kv_heads; ++h) {
        const std::int64_t base = k_tok_offset + h * head_dim;
        const float x0 = __half2float(k_in[base + i]);
        const float x1 = __half2float(k_in[base + i + half_dim]);
        k_out[base + i] = __float2half(x0 * c - x1 * s);
        k_out[base + i + half_dim] = __float2half(x1 * c + x0 * s);
      }
    }

    if (rotary_dim < head_dim) {
      if (num_q_heads > 0 && q_out != q_in) {
        for (std::int64_t d = rotary_dim + static_cast<std::int64_t>(threadIdx.x); d < head_dim;
             d += static_cast<std::int64_t>(blockDim.x)) {
          for (std::int64_t h = 0; h < num_q_heads; ++h) {
            const std::int64_t idx = q_tok_offset + h * head_dim + d;
            q_out[idx] = q_in[idx];
          }
        }
      }
      if (num_kv_heads > 0 && k_out != k_in) {
        for (std::int64_t d = rotary_dim + static_cast<std::int64_t>(threadIdx.x); d < head_dim;
             d += static_cast<std::int64_t>(blockDim.x)) {
          for (std::int64_t h = 0; h < num_kv_heads; ++h) {
            const std::int64_t idx = k_tok_offset + h * head_dim + d;
            k_out[idx] = k_in[idx];
          }
        }
      }
    }
  }
}

__global__ void rope_f16_table_warp_vec2_kernel(
    const __half* q_in, const __half* k_in, const std::int64_t* __restrict__ positions,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    std::int64_t max_seq_len, __half* q_out, __half* k_out, std::int64_t total_head_tasks,
    std::int64_t num_q_heads, std::int64_t total_heads, std::int64_t head_dim,
    std::int64_t rotary_dim, std::int64_t q_tok_stride, std::int64_t k_tok_stride) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & (kWarpSize - 1);
  const int warp_in_block = tid >> 5;
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;

  const std::int64_t half_dim = rotary_dim >> 1;
  const std::int64_t vec_half_dim = half_dim >> 1;
  const std::int64_t vec_rotary = rotary_dim >> 1;
  const std::int64_t vec_head = head_dim >> 1;

  const std::int64_t task_stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(warps_per_block);

  for (std::int64_t task = static_cast<std::int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
       task < total_head_tasks; task += task_stride) {
    const std::int64_t tok = task / total_heads;
    const std::int64_t h_all = task - tok * total_heads;
    const bool is_q = (h_all < num_q_heads);
    const std::int64_t h = is_q ? h_all : (h_all - num_q_heads);

    const __half* src_head =
        is_q ? (q_in + tok * q_tok_stride + h * head_dim)
             : (k_in + tok * k_tok_stride + h * head_dim);
    __half* dst_head =
        is_q ? (q_out + tok * q_tok_stride + h * head_dim)
             : (k_out + tok * k_tok_stride + h * head_dim);

    const __half2* src2 = reinterpret_cast<const __half2*>(src_head);
    __half2* dst2 = reinterpret_cast<__half2*>(dst_head);

    const std::int64_t pos = positions[tok];
    const bool pos_valid = (pos >= 0 && pos < max_seq_len);

    if (static_cast<std::int64_t>(lane) < vec_half_dim) {
      if (pos_valid) {
        const float2* cos2 = reinterpret_cast<const float2*>(cos_table + pos * half_dim);
        const float2* sin2 = reinterpret_cast<const float2*>(sin_table + pos * half_dim);
        const float2 c = cos2[lane];
        const float2 s = sin2[lane];
        const float2 x0 = __half22float2(src2[lane]);
        const float2 x1 = __half22float2(src2[lane + vec_half_dim]);
        dst2[lane] = __float22half2_rn(make_float2(x0.x * c.x - x1.x * s.x,
                                                   x0.y * c.y - x1.y * s.y));
        dst2[lane + vec_half_dim] = __float22half2_rn(make_float2(x1.x * c.x + x0.x * s.x,
                                                                  x1.y * c.y + x0.y * s.y));
      } else {
        const __half2 nan2 = __float22half2_rn(make_float2(CUDART_NAN_F, CUDART_NAN_F));
        dst2[lane] = nan2;
        dst2[lane + vec_half_dim] = nan2;
      }
    }

    if (rotary_dim < head_dim && dst_head != src_head) {
      for (std::int64_t d2 = vec_rotary + static_cast<std::int64_t>(lane); d2 < vec_head;
           d2 += kWarpSize) {
        dst2[d2] = src2[d2];
      }
    }
  }
}

__global__ void rope_f16_table_scalar_kernel(
    const __half* q_in, const __half* k_in, const std::int64_t* __restrict__ positions,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    std::int64_t max_seq_len, __half* q_out, __half* k_out, std::int64_t total_head_tasks,
    std::int64_t num_q_heads, std::int64_t total_heads, std::int64_t head_dim,
    std::int64_t rotary_dim, std::int64_t q_tok_stride, std::int64_t k_tok_stride) {
  const std::int64_t half_dim = rotary_dim >> 1;

  for (std::int64_t task = static_cast<std::int64_t>(blockIdx.x); task < total_head_tasks;
       task += static_cast<std::int64_t>(gridDim.x)) {
    const std::int64_t tok = task / total_heads;
    const std::int64_t h_all = task - tok * total_heads;
    const bool is_q = (h_all < num_q_heads);
    const std::int64_t h = is_q ? h_all : (h_all - num_q_heads);

    const __half* src_head =
        is_q ? (q_in + tok * q_tok_stride + h * head_dim)
             : (k_in + tok * k_tok_stride + h * head_dim);
    __half* dst_head =
        is_q ? (q_out + tok * q_tok_stride + h * head_dim)
             : (k_out + tok * k_tok_stride + h * head_dim);

    const std::int64_t pos = positions[tok];
    const bool pos_valid = (pos >= 0 && pos < max_seq_len);

    if (pos_valid) {
      const float* cos_row = cos_table + pos * half_dim;
      const float* sin_row = sin_table + pos * half_dim;
      for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < half_dim;
           i += static_cast<std::int64_t>(blockDim.x)) {
        const float c = cos_row[i];
        const float s = sin_row[i];
        const float x0 = __half2float(src_head[i]);
        const float x1 = __half2float(src_head[i + half_dim]);
        dst_head[i] = __float2half(x0 * c - x1 * s);
        dst_head[i + half_dim] = __float2half(x1 * c + x0 * s);
      }
    } else {
      const __half nan_h = __float2half(CUDART_NAN_F);
      for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < half_dim;
           i += static_cast<std::int64_t>(blockDim.x)) {
        dst_head[i] = nan_h;
        dst_head[i + half_dim] = nan_h;
      }
    }

    if (rotary_dim < head_dim && dst_head != src_head) {
      for (std::int64_t d = rotary_dim + static_cast<std::int64_t>(threadIdx.x); d < head_dim;
           d += static_cast<std::int64_t>(blockDim.x)) {
        dst_head[d] = src_head[d];
      }
    }
  }
}

void resolve_and_validate_rope_strides(std::int64_t num_q_heads, std::int64_t num_kv_heads,
                                       std::int64_t head_dim, std::int64_t q_token_stride,
                                       std::int64_t k_token_stride, std::int64_t& resolved_q_stride,
                                       std::int64_t& resolved_k_stride, const char* op_name) {
  const std::int64_t min_q_stride = checked_mul_i64(num_q_heads, head_dim, op_name);
  const std::int64_t min_k_stride = checked_mul_i64(num_kv_heads, head_dim, op_name);
  resolved_q_stride = (q_token_stride == 0) ? min_q_stride : q_token_stride;
  resolved_k_stride = (k_token_stride == 0) ? min_k_stride : k_token_stride;
  if (num_q_heads > 0) {
    BARYTE_CHECK(resolved_q_stride >= min_q_stride,
                 std::string(op_name) + ": q_token_stride must be >= num_q_heads * head_dim");
  }
  if (num_kv_heads > 0) {
    BARYTE_CHECK(resolved_k_stride >= min_k_stride,
                 std::string(op_name) + ": k_token_stride must be >= num_kv_heads * head_dim");
  }
}

}  // namespace

void launch_build_rope_tables_f32(float* cos_table, float* sin_table, std::int64_t max_seq_len,
                                  std::int64_t rotary_dim, double rope_theta, cudaStream_t stream) {
  BARYTE_CHECK(max_seq_len >= 0, "launch_build_rope_tables_f32: max_seq_len must be non-negative");
  BARYTE_CHECK(rotary_dim > 0 && (rotary_dim % 2) == 0,
               "launch_build_rope_tables_f32: rotary_dim must be positive and even");
  BARYTE_CHECK(std::isfinite(rope_theta) && rope_theta > 0.0,
               "launch_build_rope_tables_f32: rope_theta must be finite and positive");

  if (max_seq_len == 0) {
    return;
  }

  BARYTE_CHECK(cos_table != nullptr && sin_table != nullptr,
               "launch_build_rope_tables_f32: cos_table and sin_table must not be null");
  const std::int64_t half_dim = rotary_dim >> 1;
  static_cast<void>(
      checked_mul_i64(max_seq_len, half_dim, "launch_build_rope_tables_f32: table size overflow"));

  const int block_size = choose_power_of_two_block_size(half_dim, 256);
  const std::int64_t needed_tiles = ceil_div_i64(max_seq_len, kBuildPositionsPerBlock);
  const int grid_x = static_cast<int>((std::min)(needed_tiles, kMaxGridDimX));

  build_rope_tables_f32_kernel<<<grid_x, block_size, 0, stream>>>(
      cos_table, sin_table, max_seq_len, rotary_dim, rope_theta);
  BARYTE_CUDA_CHECK_LAST();
}

void launch_rope_f16(const __half* q_in, const __half* k_in, const std::int64_t* positions,
                     __half* q_out, __half* k_out, std::int64_t num_tokens,
                     std::int64_t num_q_heads, std::int64_t num_kv_heads, std::int64_t head_dim,
                     std::int64_t rotary_dim, double rope_theta, cudaStream_t stream,
                     std::int64_t q_token_stride, std::int64_t k_token_stride) {
  BARYTE_CHECK(num_tokens >= 0, "launch_rope_f16: num_tokens must be non-negative");
  BARYTE_CHECK(num_q_heads >= 0, "launch_rope_f16: num_q_heads must be non-negative");
  BARYTE_CHECK(num_kv_heads >= 0, "launch_rope_f16: num_kv_heads must be non-negative");
  BARYTE_CHECK(head_dim > 0, "launch_rope_f16: head_dim must be positive");
  BARYTE_CHECK(rotary_dim > 0 && (rotary_dim % 2) == 0 && rotary_dim <= head_dim,
               "launch_rope_f16: rotary_dim must be positive, even, and <= head_dim");
  BARYTE_CHECK(std::isfinite(rope_theta) && rope_theta > 0.0,
               "launch_rope_f16: rope_theta must be finite and positive");

  std::int64_t resolved_q_stride = 0;
  std::int64_t resolved_k_stride = 0;
  resolve_and_validate_rope_strides(num_q_heads, num_kv_heads, head_dim, q_token_stride,
                                    k_token_stride, resolved_q_stride, resolved_k_stride,
                                    "launch_rope_f16");

  if (num_tokens == 0 || (num_q_heads == 0 && num_kv_heads == 0)) {
    return;
  }

  BARYTE_CHECK(positions != nullptr, "launch_rope_f16: positions pointer must not be null");
  if (num_q_heads > 0) {
    BARYTE_CHECK(q_in != nullptr && q_out != nullptr,
                 "launch_rope_f16: Q pointers must not be null when num_q_heads > 0");
  }
  if (num_kv_heads > 0) {
    BARYTE_CHECK(k_in != nullptr && k_out != nullptr,
                 "launch_rope_f16: K pointers must not be null when num_kv_heads > 0");
  }

  const std::int64_t half_dim = rotary_dim >> 1;
  const std::int64_t pass_dim = head_dim - rotary_dim;
  const int grid_x = static_cast<int>((std::min)(num_tokens, kMaxGridDimX));
  const int block_size = choose_power_of_two_block_size((std::max)(half_dim, pass_dim));

  rope_f16_kernel<<<grid_x, block_size, 0, stream>>>(
      q_in, k_in, positions, q_out, k_out, num_tokens, num_q_heads, num_kv_heads, head_dim,
      rotary_dim, rope_theta, resolved_q_stride, resolved_k_stride);
  BARYTE_CUDA_CHECK_LAST();
}

void launch_rope_with_tables_f16(const __half* q_in, const __half* k_in,
                                 const std::int64_t* positions, const float* cos_table,
                                 const float* sin_table, std::int64_t max_seq_len, __half* q_out,
                                 __half* k_out, std::int64_t num_tokens, std::int64_t num_q_heads,
                                 std::int64_t num_kv_heads, std::int64_t head_dim,
                                 std::int64_t rotary_dim, cudaStream_t stream,
                                 std::int64_t q_token_stride, std::int64_t k_token_stride) {
  BARYTE_CHECK(num_tokens >= 0, "launch_rope_with_tables_f16: num_tokens must be non-negative");
  BARYTE_CHECK(num_q_heads >= 0, "launch_rope_with_tables_f16: num_q_heads must be non-negative");
  BARYTE_CHECK(num_kv_heads >= 0, "launch_rope_with_tables_f16: num_kv_heads must be non-negative");
  BARYTE_CHECK(head_dim > 0, "launch_rope_with_tables_f16: head_dim must be positive");
  BARYTE_CHECK(rotary_dim > 0 && (rotary_dim % 2) == 0 && rotary_dim <= head_dim,
               "launch_rope_with_tables_f16: rotary_dim must be positive, even, and <= head_dim");
  BARYTE_CHECK(max_seq_len >= 0, "launch_rope_with_tables_f16: max_seq_len must be non-negative");

  std::int64_t resolved_q_stride = 0;
  std::int64_t resolved_k_stride = 0;
  resolve_and_validate_rope_strides(num_q_heads, num_kv_heads, head_dim, q_token_stride,
                                    k_token_stride, resolved_q_stride, resolved_k_stride,
                                    "launch_rope_with_tables_f16");

  if (num_tokens == 0 || (num_q_heads == 0 && num_kv_heads == 0)) {
    return;
  }

  BARYTE_CHECK(max_seq_len > 0,
               "launch_rope_with_tables_f16: max_seq_len must be positive for non-empty input");
  BARYTE_CHECK(positions != nullptr,
               "launch_rope_with_tables_f16: positions pointer must not be null");
  BARYTE_CHECK(cos_table != nullptr && sin_table != nullptr,
               "launch_rope_with_tables_f16: cos_table and sin_table must not be null");
  if (num_q_heads > 0) {
    BARYTE_CHECK(q_in != nullptr && q_out != nullptr,
                 "launch_rope_with_tables_f16: Q pointers must not be null when num_q_heads > 0");
  }
  if (num_kv_heads > 0) {
    BARYTE_CHECK(k_in != nullptr && k_out != nullptr,
                 "launch_rope_with_tables_f16: K pointers must not be null when num_kv_heads > 0");
  }

  const std::int64_t half_dim = rotary_dim >> 1;
  const std::int64_t total_heads = num_q_heads + num_kv_heads;
  const std::int64_t total_head_tasks =
      checked_mul_i64(num_tokens, total_heads, "launch_rope_with_tables_f16: task count overflow");

  const bool q_aligned = (num_q_heads == 0) ||
                         (((resolved_q_stride & 1) == 0) && is_aligned(q_in, alignof(__half2)) &&
                          is_aligned(q_out, alignof(__half2)));
  const bool k_aligned = (num_kv_heads == 0) ||
                         (((resolved_k_stride & 1) == 0) && is_aligned(k_in, alignof(__half2)) &&
                          is_aligned(k_out, alignof(__half2)));
  const bool use_warp_vec2 =
      (half_dim <= 64) && ((half_dim & 1) == 0) && ((head_dim & 1) == 0) &&
      is_aligned(cos_table, alignof(float2)) && is_aligned(sin_table, alignof(float2)) &&
      q_aligned && k_aligned;

  if (use_warp_vec2) {
    const int warps_per_block = (total_head_tasks <= 64) ? 1 : 4;
    const int block_size = warps_per_block * kWarpSize;
    const std::int64_t needed_blocks = ceil_div_i64(total_head_tasks, warps_per_block);
    const int grid_x = static_cast<int>((std::min)(needed_blocks, kMaxGridDimX));
    rope_f16_table_warp_vec2_kernel<<<grid_x, block_size, 0, stream>>>(
        q_in, k_in, positions, cos_table, sin_table, max_seq_len, q_out, k_out, total_head_tasks,
        num_q_heads, total_heads, head_dim, rotary_dim, resolved_q_stride, resolved_k_stride);
  } else {
    const std::int64_t pass_dim = head_dim - rotary_dim;
    const int block_size = choose_power_of_two_block_size((std::max)(half_dim, pass_dim));
    const int grid_x = static_cast<int>((std::min)(total_head_tasks, kMaxGridDimX));
    rope_f16_table_scalar_kernel<<<grid_x, block_size, 0, stream>>>(
        q_in, k_in, positions, cos_table, sin_table, max_seq_len, q_out, k_out, total_head_tasks,
        num_q_heads, total_heads, head_dim, rotary_dim, resolved_q_stride, resolved_k_stride);
  }
  BARYTE_CUDA_CHECK_LAST();
}

}  // namespace baryte::kernels
