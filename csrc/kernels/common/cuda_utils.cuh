#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

#include "core/cuda_check.h"

#if defined(__CUDACC__)
#include <math_constants.h>
#endif

namespace baryte::kernels {

inline constexpr int kWarpSize = 32;
inline constexpr int kMaxWarpsPerBlock = 32;
inline constexpr std::int64_t kMaxGridDimX = 65535;
inline constexpr std::size_t kDefaultDeviceAlignment = 256;

[[nodiscard]] inline bool is_power_of_two(std::size_t value) noexcept {
  return value != 0u && (value & (value - 1u)) == 0u;
}

[[nodiscard]] inline bool is_aligned(const void* ptr, std::size_t alignment) noexcept {
  return (reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1u)) == 0u;
}

[[nodiscard]] __host__ __device__ constexpr std::size_t align_up(std::size_t value,
                                                                 std::size_t alignment) noexcept {
  return (value + (alignment - 1u)) & ~(alignment - 1u);
}

[[nodiscard]] __host__ __device__ constexpr std::int64_t ceil_div_i64(
    std::int64_t num, std::int64_t den) noexcept {
  return (num + den - 1) / den;
}

[[nodiscard]] __host__ __device__ constexpr std::size_t ceil_div_size(
    std::size_t num, std::size_t den) noexcept {
  return (num + den - 1u) / den;
}

[[nodiscard]] inline int choose_power_of_two_block_size(std::int64_t work_items,
                                                        int max_block_size = 512) noexcept {
  if (work_items <= 32 || max_block_size <= 32) {
    return 32;
  }
  if (work_items <= 64 || max_block_size <= 64) {
    return 64;
  }
  if (work_items <= 128 || max_block_size <= 128) {
    return 128;
  }
  if (work_items <= 256 || max_block_size <= 256) {
    return 256;
  }
  return 512;
}

[[nodiscard]] inline std::size_t checked_mul_size(std::size_t a, std::size_t b,
                                                  const char* context) {
  BARYTE_CHECK(a == 0u || b <= (std::numeric_limits<std::size_t>::max)() / a, context);
  return a * b;
}

[[nodiscard]] inline std::size_t checked_add_size(std::size_t a, std::size_t b,
                                                  const char* context) {
  BARYTE_CHECK(b <= (std::numeric_limits<std::size_t>::max)() - a, context);
  return a + b;
}

[[nodiscard]] inline std::int64_t checked_mul_i64(std::int64_t a, std::int64_t b,
                                                  const char* context) {
  BARYTE_CHECK(a >= 0 && b >= 0, context);
  BARYTE_CHECK(a == 0 || b <= (std::numeric_limits<std::int64_t>::max)() / a, context);
  return a * b;
}

[[nodiscard]] inline std::size_t checked_align_up(std::size_t value, std::size_t alignment,
                                                  const char* context) {
  BARYTE_CHECK(is_power_of_two(alignment), context);
  const std::size_t mask = alignment - 1u;
  BARYTE_CHECK(value <= (std::numeric_limits<std::size_t>::max)() - mask, context);
  return (value + mask) & ~mask;
}

#if defined(__CUDACC__)

inline constexpr unsigned int kFullWarpMask = 0xffffffffu;

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(kFullWarpMask, val, offset);
  }
  return val;
}

__device__ __forceinline__ float max_propagate_nan(float a, float b) {
  if (isnan(a) || isnan(b)) {
    return CUDART_NAN_F;
  }
  return (b > a) ? b : a;
}

__device__ __forceinline__ float warp_reduce_max_fmax(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(kFullWarpMask, val, offset));
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max_propagate_nan(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(kFullWarpMask, val, offset);
    val = max_propagate_nan(val, other);
  }
  return val;
}

/**
 * @brief Dynamic-block-size warp-shuffle sum reduction broadcasting the result to all threads.
 *
 * Requires `blockDim.x` to be a multiple of 32 and `smem` to hold at least `blockDim.x / 32`
 * floats (up to `kMaxWarpsPerBlock`).
 */
__device__ __forceinline__ float block_reduce_sum_broadcast(float val, float* smem) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & (kWarpSize - 1);
  const int warp_id = tid >> 5;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;

  val = warp_reduce_sum(val);
  if (lane == 0) {
    smem[warp_id] = val;
  }
  __syncthreads();

  if (warp_id == 0) {
    float total = (lane < num_warps) ? smem[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) {
      smem[0] = total;
    }
  }
  __syncthreads();
  return smem[0];
}

/**
 * @brief Compile-time warp-count sum reduction broadcasting to all threads (SM 7.5 + SM 8.9 safe).
 *
 * Ends with a `__syncthreads()` when `kNumWarps > 1` so `smem` is immediately reusable.
 */
template <int kNumWarps>
__device__ __forceinline__ float block_reduce_sum(float val, float (&smem)[kNumWarps]) {
  val = warp_reduce_sum(val);
  if constexpr (kNumWarps == 1) {
    static_cast<void>(smem);
    return __shfl_sync(kFullWarpMask, val, 0);
  } else {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid >> 5;
    if (lane == 0) {
      smem[warp_id] = val;
    }
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      total += smem[w];
    }
    __syncthreads();
    return total;
  }
}

/**
 * @brief Double-buffered sum reduction avoiding a trailing barrier inside tight loops.
 */
template <int kNumWarps>
__device__ __forceinline__ float block_reduce_sum_db(float val, float (&smem)[2][kNumWarps],
                                                     int buf_idx) {
  val = warp_reduce_sum(val);
  if constexpr (kNumWarps == 1) {
    static_cast<void>(smem);
    static_cast<void>(buf_idx);
    return __shfl_sync(kFullWarpMask, val, 0);
  } else {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid >> 5;
    if (lane == 0) {
      smem[buf_idx][warp_id] = val;
    }
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      total += smem[buf_idx][w];
    }
    return total;
  }
}

/**
 * @brief Compile-time warp-count max reduction that strictly propagates NaN to all threads.
 */
template <int kNumWarps>
__device__ __forceinline__ float block_reduce_max_propagate_nan(float val,
                                                                float (&smem)[kNumWarps]) {
  val = warp_reduce_max_propagate_nan(val);
  if constexpr (kNumWarps == 1) {
    static_cast<void>(smem);
    return __shfl_sync(kFullWarpMask, val, 0);
  } else {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid >> 5;
    if (lane == 0) {
      smem[warp_id] = val;
    }
    __syncthreads();

    float res = smem[0];
#pragma unroll
    for (int w = 1; w < kNumWarps; ++w) {
      res = max_propagate_nan(res, smem[w]);
    }
    __syncthreads();
    return res;
  }
}

#endif  // defined(__CUDACC__)

}  // namespace baryte::kernels
