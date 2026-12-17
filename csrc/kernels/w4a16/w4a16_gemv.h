#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/w4a16/w4a16_layout.h"

namespace baryte::kernels {

/**
 * @brief Ablation ladder variants for W4A16 GEMV (`M <= 8`) profiling (`D2.2`).
 *
 * `kAuto` dispatches to the verified production kernel (`kV3WarpSpec` once implemented;
 * currently routes to the latest implemented stage). Explicit `kV0`..`kV3` variants enable
 * reproducible L2-flushed microbenchmarking and `ncu` ablation ladders.
 */
enum class W4A16GemvVariant : int {
  kAuto = 0,
  kV0Scalar = 1,
  kV1VecPtx = 2,
  kV2CoopK = 3,
  kV3WarpSpec = 4,
};

/**
 * @brief Returns a short human-readable identifier for `variant`.
 */
[[nodiscard]] const char* w4a16_gemv_variant_name(W4A16GemvVariant variant) noexcept;

/**
 * @brief Hand-written W4A16 GEMV (`out[M, N] = x[M, K] @ dequant(W[N, K])^T + bias[N]`)
 *        targeting small-batch decode (`1 <= M <= 8`) in canonical `baryte_w4a16_v1` layout.
 *
 * Weight buffers (`group_size == 128`, `TILE_N = 64`, `TILE_K = 16`):
 *   - `qweight`: `[num_n_tiles, num_k_tiles, 128]` `uint32_t` (16-byte aligned)
 *   - `scales`:  `[num_n_tiles, num_groups, 64]` `__half` (16-byte aligned)
 *   - `zeros`:   `[num_n_tiles, num_groups, 8]` `uint32_t` when `has_zero_point == true`
 *                (ignored / may be `nullptr` when `has_zero_point == false`)
 *
 * Input / output buffers:
 *   - `x`:    row-major `[m, in_features]` `__half`
 *   - `bias`: optional `[out_features]` `__half` (`nullptr` disables bias addition)
 *   - `out`:  row-major `[m, out_features]` `__half` (must not alias `x`)
 *
 * Accumulation is strictly FP32 with final round-to-nearest-even FP16 store. `m == 0` is a
 * clean no-op after metadata validation. `m > 8` is chunked in blocks of 8 rows so callers
 * and unfavorable-shape benchmarks remain functional prior to `D2.3` Tensor-Core GEMM.
 */
void launch_w4a16_gemv_variant(const __half* x, const std::uint32_t* qweight, const __half* scales,
                               const std::uint32_t* zeros, const __half* bias, __half* out,
                               std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                               int group_size, bool has_zero_point, W4A16GemvVariant variant,
                               cudaStream_t stream = nullptr);

/**
 * @brief Production entry point for W4A16 GEMV (`W4A16GemvVariant::kAuto`).
 */
inline void launch_w4a16_gemv(const __half* x, const std::uint32_t* qweight, const __half* scales,
                              const std::uint32_t* zeros, const __half* bias, __half* out,
                              std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                              int group_size = kW4A16GroupSize, bool has_zero_point = false,
                              cudaStream_t stream = nullptr) {
  launch_w4a16_gemv_variant(x, qweight, scales, zeros, bias, out, m, out_features, in_features,
                            group_size, has_zero_point, W4A16GemvVariant::kAuto, stream);
}

}  // namespace baryte::kernels
