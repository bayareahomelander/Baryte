#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

// Row-major FP16 [T,H] activations and [E,H] router, E = 64 or 128.
// Writes disjoint contiguous buffers: FP32 [T,8] probabilities, int32 [T,8] IDs
// and int32 [E] counts (overwritten even for T=0). No external workspace.
// FP32 accumulation, FP16 logits, FP32 softmax. Equal probabilities favor
// lower IDs. NaN, +Inf or all -Inf logits give NaN weights and IDs 0..7.
void launch_moe_router_topk_f16(const __half* hidden_states, const __half* router_weight,
                                float* topk_weights, std::int32_t* topk_ids,
                                std::int32_t* expert_counts, std::int64_t num_tokens,
                                std::int64_t hidden_size, std::int64_t num_experts,
                                bool norm_topk_prob, cudaStream_t stream);

}  // namespace baryte::kernels
