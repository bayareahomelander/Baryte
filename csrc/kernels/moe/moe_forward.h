#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/moe/down_scatter.h"

namespace baryte::kernels {

[[nodiscard]] std::size_t moe_w4a16_forward_workspace_bytes(
    std::int64_t tokens, std::int64_t experts, std::int64_t hidden,
    std::int64_t intermediate, MoeDownReduceMode mode);

struct MoeW4A16Forward {
  const __half* hidden_states;       // [T, H]
  const __half* router_weight;       // [E, H]
  const std::uint32_t* gate_up_qweight;
  const __half* gate_up_scales;
  const std::uint32_t* gate_up_zeros;  // nullptr -> W4A16_SYM
  const std::uint32_t* down_qweight;
  const __half* down_scales;
  const std::uint32_t* down_zeros;     // nullptr -> W4A16_SYM
  __half* out;                       // [T, H], must NOT alias hidden_states
  void* workspace;                   // >= 16 B aligned (sub-buffers 256 B aligned)
  std::size_t workspace_bytes;
  std::int64_t tokens;
  std::int64_t experts;              // 64 or 128
  std::int64_t hidden;
  std::int64_t intermediate;
  bool norm_topk_prob{false};
  MoeDownReduceMode mode{MoeDownReduceMode::kAtomic};
};

void launch_moe_w4a16_forward(const MoeW4A16Forward& args, cudaStream_t stream);

}  // namespace baryte::kernels
