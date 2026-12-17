#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

/**
 * @brief Packs row-major 4-bit weights `[N, K]`, FP16 scales `[N, num_groups]`, and optional
 *        4-bit zero-points `[N, num_groups]` into Baryte's canonical `baryte_w4a16_v1` layout.
 *
 * Output buffers must be pre-allocated with sizes from `compute_w4a16_packed_shape`:
 *   - `qweight_out`: `[num_n_tiles, num_k_tiles, 128]` `uint32_t` (16-byte aligned)
 *   - `scales_out`:  `[num_n_tiles, num_groups, 64]` `__half` (16-byte aligned)
 *   - `zeros_out`:   `[num_n_tiles, num_groups, 8]` `uint32_t` when `has_zero_point == true`
 *                    (ignored / may be `nullptr` when `has_zero_point == false`).
 */
void launch_w4a16_pack(const std::uint8_t* q_nk, const __half* scales_ng,
                       const std::uint8_t* zeros_ng, std::uint32_t* qweight_out,
                       __half* scales_out, std::uint32_t* zeros_out, std::int64_t out_features,
                       std::int64_t in_features, int group_size, bool has_zero_point,
                       cudaStream_t stream = nullptr);

/**
 * @brief Unpacks canonical `baryte_w4a16_v1` tensors back into logical row-major
 *        `q_nk_out [N, K]` (`uint8_t`), `scales_ng_out [N, num_groups]` (`__half`), and
 *        `zeros_ng_out [N, num_groups]` (`uint8_t`; filled with `8` when `!has_zero_point`).
 */
void launch_w4a16_unpack_raw(const std::uint32_t* qweight, const __half* scales,
                             const std::uint32_t* zeros, std::uint8_t* q_nk_out,
                             __half* scales_ng_out, std::uint8_t* zeros_ng_out,
                             std::int64_t out_features, std::int64_t in_features, int group_size,
                             bool has_zero_point, cudaStream_t stream = nullptr);

/**
 * @brief Dequantizes canonical `baryte_w4a16_v1` weights directly to row-major FP16 `[N, K]`
 *        using the Phase 2–3 PTX `lop3.b32` + FP16 magic-bias primitive (`w4a16_dequant.cuh`).
 */
void launch_w4a16_dequant_f16(const std::uint32_t* qweight, const __half* scales,
                              const std::uint32_t* zeros, __half* out_f16,
                              std::int64_t out_features, std::int64_t in_features, int group_size,
                              bool has_zero_point, cudaStream_t stream = nullptr);

}  // namespace baryte::kernels
