#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/w4a16/w4a16_layout.h"

namespace baryte::kernels {

/**
 * @brief Ablation ladder variants for W4A16 Tensor-Core GEMM (`D2.3` Ada `SM 8.9` / `D2.4` Turing `SM 7.5`).
 *
 * `kAuto` dispatches to the verified production stage (`kV3SplitK`).
 * Explicit `kV0`..`kV3` variants support reproducible L2-flushed microbenchmarking and
 * Nsight Compute (`ncu`) ablation ladders on both architectures:
 *   - `kV0Naive`:     single-warp unswizzled baseline (`m16n8k16` on SM 8.9 / `m16n8k8` on SM 7.5)
 *   - `kV1Swizzle`:   4-warp cooperative BK=64 + XOR-swizzled SMEM + `ldmatrix.x4` + coalesced epilogue
 *   - `kV2AsyncPipe`: wave-aware 4-warp tile ladder with software pipelining
 *                     (3-stage `cp.async` on SM 8.9; manual register-staged double buffering on SM 7.5)
 *   - `kV3SplitK`:    `kV2AsyncPipe` + deterministic FP32 Split-K reduction along `group_size = 128`
 */
enum class W4A16GemmVariant : int {
  kAuto = 0,
  kV0Naive = 1,
  kV1Swizzle = 2,
  kV2AsyncPipe = 3,
  kV3SplitK = 4,
};

/**
 * @brief Empirically calibrated GEMV-to-GEMM batch crossover threshold on Ada `SM 8.9`:
 *        `M <= kW4A16GemvMaxM` (`1..4`) routes to warp-specialized GEMV (`D2.2`, zero workspace);
 *        `M > kW4A16GemvMaxM` (`>= 5`, including `M = 8` where Tensor Cores beat SIMT GEMV by
 *        `1.27x-1.48x`) routes to Tensor-Core GEMM (`D2.3` Ada `m16n8k16` / `D2.4` Turing).
 */
inline constexpr std::int64_t kW4A16GemvMaxM = 4;

/**
 * @brief Returns a short human-readable identifier for `variant`.
 */
[[nodiscard]] const char* w4a16_gemm_variant_name(W4A16GemmVariant variant) noexcept;

/**
 * @brief Selects the deterministic Split-K factor (`1` = disabled, `> 1` = Split-K along
 *        `group_size = 128` boundaries) for the given shape and active device SM count.
 *
 * When `sm_count <= 0`, queries and caches the active CUDA device's multiprocessor count.
 */
[[nodiscard]] int select_w4a16_gemm_split_k(std::int64_t m, std::int64_t out_features,
                                            std::int64_t in_features,
                                            int group_size = kW4A16GroupSize, int sm_count = 0);

/**
 * @brief Returns the required 256-byte-aligned Split-K FP32 scratch workspace size in bytes
 *        (`0` when `m == 0` or resolved `split_k <= 1`).
 *
 * Pass `split_k_override == 0` to query the automatic heuristic, or `split_k_override >= 1`
 * to query an explicit Split-K factor (clamped to `num_groups`).
 */
[[nodiscard]] std::size_t w4a16_gemm_workspace_bytes(std::int64_t m, std::int64_t out_features,
                                                     std::int64_t in_features,
                                                     int group_size = kW4A16GroupSize,
                                                     int split_k_override = 0, int sm_count = 0);

/**
 * @brief Hand-written dual-architecture W4A16 Tensor-Core GEMM
 *        (`out[M, N] = x[M, K] @ dequant(W[N, K])^T + bias[N]`) operating directly on
 *        Baryte's canonical `baryte_w4a16_v1` layout with zero weight repacking.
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
 * Split-K & Workspace:
 *   - `split_k_override == 0` uses the automatic Split-K heuristic (enabled on `kAuto` / `kV3SplitK`).
 *   - `split_k_override >= 1` forces an explicit Split-K factor (clamped to `num_groups`).
 *   - When resolved `split_k > 1`, `workspace` must be 16-byte aligned with at least
 *     `w4a16_gemm_workspace_bytes(...)` bytes. If `workspace == nullptr` and
 *     `split_k_override == 0`, gracefully falls back to `split_k = 1` with zero host allocations.
 *
 * Dual-architecture behavior:
 *   - On `SM >= 8.0` (Ampere / Ada `SM 8.9`, `D2.3`), executes `mma.sync.aligned.m16n8k16` +
 *     `ldmatrix.x4` + 3-stage `cp.async` pipelining.
 *   - On `SM 7.5` (Turing, `D2.4`), executes `mma.sync.aligned.m16n8k8` + `ldmatrix.x4` +
 *     manual register-staged double buffering (2-deep register prefetch for `WM == 1`, 2-stage
 *     SMEM for `WM == 2`, tuned for Turing's 1,024 threads/SM and 64 KiB SMEM).
 *   - On `SM < 7.5`, falls back cleanly on the host to `launch_w4a16_gemv`.
 */
void launch_w4a16_gemm_variant(const __half* x, const std::uint32_t* qweight, const __half* scales,
                               const std::uint32_t* zeros, const __half* bias, __half* out,
                               std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                               int group_size, bool has_zero_point, W4A16GemmVariant variant,
                               void* workspace = nullptr, std::size_t workspace_bytes = 0,
                               int split_k_override = 0, cudaStream_t stream = nullptr);

/**
 * @brief Production entry point for W4A16 Tensor-Core GEMM (`W4A16GemmVariant::kAuto`).
 */
inline void launch_w4a16_gemm(const __half* x, const std::uint32_t* qweight, const __half* scales,
                              const std::uint32_t* zeros, const __half* bias, __half* out,
                              std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                              int group_size = kW4A16GroupSize, bool has_zero_point = false,
                              void* workspace = nullptr, std::size_t workspace_bytes = 0,
                              cudaStream_t stream = nullptr) {
  launch_w4a16_gemm_variant(x, qweight, scales, zeros, bias, out, m, out_features, in_features,
                            group_size, has_zero_point, W4A16GemmVariant::kAuto, workspace,
                            workspace_bytes, /*split_k_override=*/0, stream);
}

/**
 * @brief Automatic W4A16 linear dispatcher choosing between warp-specialized GEMV (`D2.2`,
 *        low-M decode) and Tensor-Core GEMM (`D2.3` Ada `m16n8k16` / `D2.4` Turing `m16n8k8`).
 */
void launch_w4a16_linear(const __half* x, const std::uint32_t* qweight, const __half* scales,
                         const std::uint32_t* zeros, const __half* bias, __half* out,
                         std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                         int group_size = kW4A16GroupSize, bool has_zero_point = false,
                         void* workspace = nullptr, std::size_t workspace_bytes = 0,
                         cudaStream_t stream = nullptr);

}  // namespace baryte::kernels
