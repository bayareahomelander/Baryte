#include "kernels/moe/moe_forward.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "kernels/common/cuda_utils.cuh"
#include "kernels/moe/align_plan.h"
#include "kernels/moe/down_scatter.h"
#include "kernels/moe/gate_up_swiglu.h"
#include "kernels/moe/router_topk.h"

namespace baryte::kernels {
namespace {

constexpr std::int64_t kTopK = 8;

struct WorkspaceLayout {
  std::size_t topk_weights_off{0};
  std::size_t topk_ids_off{0};
  std::size_t expert_counts_off{0};
  std::size_t expert_offsets_off{0};
  std::size_t gather_off{0};
  std::size_t queue_off{0};
  std::size_t total_off{0};
  std::size_t grouped_act_off{0};
  std::size_t down_ws_off{0};
  std::size_t down_ws_bytes{0};
  std::size_t total_bytes{0};
};

bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
  if (a_bytes == 0u || b_bytes == 0u || !a || !b) {
    return false;
  }
  const auto a0 = reinterpret_cast<std::uintptr_t>(a);
  const auto b0 = reinterpret_cast<std::uintptr_t>(b);
  const auto a1 = a0 + a_bytes;
  const auto b1 = b0 + b_bytes;
  return a0 < b1 && b0 < a1;
}

WorkspaceLayout compute_workspace_layout(std::int64_t tokens, std::int64_t experts,
                                         std::int64_t hidden, std::int64_t intermediate,
                                         MoeDownReduceMode mode) {
  if (mode != MoeDownReduceMode::kAtomic && mode != MoeDownReduceMode::kDeterministic) {
    throw std::invalid_argument("moe_w4a16_forward invalid reduction mode");
  }
  const int capacity = moe_tile_capacity(tokens, experts);
  if (hidden < 1 || hidden > INT_MAX - 127 ||
      intermediate < 1 || intermediate > INT_MAX - 127) {
    throw std::invalid_argument("moe_w4a16_forward invalid hidden or intermediate size");
  }
  const std::int64_t n_gu = (intermediate + 31) / 32;
  const std::int64_t g_gu = (hidden + 127) / 128;
  const std::int64_t n_dn = (hidden + 63) / 64;
  const std::int64_t g_dn = (intermediate + 127) / 128;
  const auto cap_i64 = static_cast<std::int64_t>(capacity);
  if (n_gu * cap_i64 > INT_MAX || n_dn * cap_i64 > INT_MAX ||
      n_gu * g_gu > INT64_MAX / 4096 / experts ||
      n_dn * g_dn > INT64_MAX / 4096 / experts) {
    throw std::invalid_argument("moe_w4a16_forward shape overflow");
  }
  const std::int64_t rows = kTopK * tokens;
  if (rows > 0 && (rows > INT64_MAX / hidden || rows > INT64_MAX / intermediate)) {
    throw std::invalid_argument("moe_w4a16_forward activation size overflow");
  }

  WorkspaceLayout layout{};
  if (tokens == 0) {
    return layout;
  }

  const auto rows_sz = static_cast<std::size_t>(rows);
  const auto experts_sz = static_cast<std::size_t>(experts);
  const auto cap_sz = static_cast<std::size_t>(capacity);
  const auto inter_sz = static_cast<std::size_t>(intermediate);

  std::size_t offset = 0u;
  auto push = [&](std::size_t slice_bytes) -> std::size_t {
    const std::size_t start = offset;
    const std::size_t aligned = checked_align_up(
        slice_bytes, kDefaultDeviceAlignment, "moe_w4a16_forward workspace alignment overflow");
    offset = checked_add_size(offset, aligned, "moe_w4a16_forward workspace size overflow");
    return start;
  };

  layout.topk_weights_off = push(
      checked_mul_size(rows_sz, sizeof(float), "moe_w4a16_forward topk_weights overflow"));
  layout.topk_ids_off = push(
      checked_mul_size(rows_sz, sizeof(std::int32_t), "moe_w4a16_forward topk_ids overflow"));
  layout.expert_counts_off = push(
      checked_mul_size(experts_sz, sizeof(std::int32_t),
                       "moe_w4a16_forward expert_counts overflow"));
  layout.expert_offsets_off = push(
      checked_mul_size(experts_sz + 1u, sizeof(std::int32_t),
                       "moe_w4a16_forward expert_offsets overflow"));
  layout.gather_off = push(
      checked_mul_size(rows_sz, sizeof(std::int32_t), "moe_w4a16_forward gather overflow"));
  layout.queue_off = push(
      checked_mul_size(cap_sz, sizeof(TileDesc), "moe_w4a16_forward queue overflow"));
  layout.total_off = push(sizeof(std::int32_t));
  const std::size_t act_elems =
      checked_mul_size(rows_sz, inter_sz, "moe_w4a16_forward grouped_act element overflow");
  layout.grouped_act_off = push(
      checked_mul_size(act_elems, sizeof(__half), "moe_w4a16_forward grouped_act byte overflow"));
  layout.down_ws_bytes = moe_down_scatter_workspace_bytes(tokens, hidden, mode);
  layout.down_ws_off = push(layout.down_ws_bytes);
  layout.total_bytes = offset;
  return layout;
}

}  // namespace

std::size_t moe_w4a16_forward_workspace_bytes(std::int64_t tokens, std::int64_t experts,
                                              std::int64_t hidden, std::int64_t intermediate,
                                              MoeDownReduceMode mode) {
  return compute_workspace_layout(tokens, experts, hidden, intermediate, mode).total_bytes;
}

void launch_moe_w4a16_forward(const MoeW4A16Forward& args, cudaStream_t stream) {
  const WorkspaceLayout layout = compute_workspace_layout(
      args.tokens, args.experts, args.hidden, args.intermediate, args.mode);
  if (args.tokens == 0) {
    return;
  }

  if (!args.hidden_states || !args.router_weight || !args.gate_up_qweight ||
      !args.gate_up_scales || !args.down_qweight || !args.down_scales || !args.out ||
      !args.workspace) {
    throw std::invalid_argument("moe_w4a16_forward null buffer");
  }
  if (!is_aligned(args.gate_up_qweight, 16) || !is_aligned(args.gate_up_scales, 16) ||
      !is_aligned(args.down_qweight, 16) || !is_aligned(args.down_scales, 16)) {
    throw std::invalid_argument("moe_w4a16_forward requires 16-byte aligned weights and scales");
  }
  if (!is_aligned(args.workspace, 16)) {
    throw std::invalid_argument("moe_w4a16_forward requires 16-byte aligned workspace");
  }
  if (args.workspace_bytes < layout.total_bytes) {
    throw std::invalid_argument("moe_w4a16_forward insufficient workspace_bytes");
  }

  const std::size_t io_bytes = checked_mul_size(
      checked_mul_size(static_cast<std::size_t>(args.tokens),
                       static_cast<std::size_t>(args.hidden),
                       "moe_w4a16_forward io element overflow"),
      sizeof(__half), "moe_w4a16_forward io byte overflow");
  if (args.out == args.hidden_states ||
      ranges_overlap(args.out, io_bytes, args.hidden_states, io_bytes)) {
    throw std::invalid_argument("moe_w4a16_forward out must not alias hidden_states");
  }
  if (ranges_overlap(args.out, io_bytes, args.workspace, layout.total_bytes) ||
      ranges_overlap(args.workspace, layout.total_bytes, args.hidden_states, io_bytes)) {
    throw std::invalid_argument("moe_w4a16_forward workspace must not alias input or output");
  }

  auto* base = static_cast<std::uint8_t*>(args.workspace);
  auto* topk_weights = reinterpret_cast<float*>(base + layout.topk_weights_off);
  auto* topk_ids = reinterpret_cast<std::int32_t*>(base + layout.topk_ids_off);
  auto* expert_counts = reinterpret_cast<std::int32_t*>(base + layout.expert_counts_off);
  auto* expert_offsets = reinterpret_cast<std::int32_t*>(base + layout.expert_offsets_off);
  auto* gather = reinterpret_cast<std::int32_t*>(base + layout.gather_off);
  auto* queue = reinterpret_cast<TileDesc*>(base + layout.queue_off);
  auto* total = reinterpret_cast<std::int32_t*>(base + layout.total_off);
  auto* grouped_act = reinterpret_cast<__half*>(base + layout.grouped_act_off);
  void* down_ws = base + layout.down_ws_off;

  launch_moe_router_topk_f16(args.hidden_states, args.router_weight, topk_weights, topk_ids,
                             expert_counts, args.tokens, args.hidden, args.experts,
                             args.norm_topk_prob, stream);

  launch_moe_align_plan(topk_ids, expert_counts, expert_offsets, gather, queue, total,
                        args.tokens, args.experts, stream);

  launch_moe_w4a16_gate_up_swiglu(
      MoeGateUp{args.hidden_states, args.gate_up_qweight, args.gate_up_scales,
                args.gate_up_zeros, gather, queue, total, grouped_act, args.tokens, args.experts,
                args.hidden, args.intermediate},
      stream);

  launch_moe_w4a16_down_scatter(
      MoeDownScatter{grouped_act, args.down_qweight, args.down_scales, args.down_zeros,
                     topk_weights, gather, queue, total, args.out, down_ws, layout.down_ws_bytes,
                     args.tokens, args.experts, args.hidden, args.intermediate, args.mode},
      stream);
}

}  // namespace baryte::kernels
