#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/moe/align_plan.h"
#include "kernels/moe/down_scatter.h"
#include "kernels/moe/gate_up_swiglu.h"
#include "kernels/moe/moe_forward.h"
#include "kernels/moe/router_topk.h"

namespace {

using namespace baryte;
using namespace baryte::kernels;

template <typename T>
DeviceBuffer upload(const std::vector<T>& v) {
  DeviceBuffer buf(v.size() * sizeof(T));
  buf.copy_from_host(v.data(), buf.size_bytes());
  return buf;
}

struct SyntheticMoE {
  int e;
  int h;
  int width;
  DeviceBuffer router;
  DeviceBuffer q_gu;
  DeviceBuffer s_gu;
  DeviceBuffer z_gu;
  DeviceBuffer q_dn;
  DeviceBuffer s_dn;
  DeviceBuffer z_dn;
};

SyntheticMoE make_synthetic_moe(int e, int h, int width) {
  const int g_gu = (h + 127) / 128;
  const int n_gu = (width + 31) / 32;
  const int tiles_gu = e * n_gu * g_gu;
  const int g_dn = (width + 127) / 128;
  const int n_dn = (h + 63) / 64;
  const int tiles_dn = e * n_dn * g_dn;

  std::vector<__half> scales_gu(tiles_gu * 64);
  std::vector<__half> scales_dn(tiles_dn * 64);
  std::vector<__half> router_h(e * h, __float2half(0.f));
  for (int i = 0; i < e; ++i) {
    // Route buckets of 8 consecutive experts to distinct columns near the end of H.
    router_h[i * h + h - 1 - i / 8] = __float2half(1.f);
    for (int j = 0; j < n_gu * g_gu * 64; ++j) {
      scales_gu[i * n_gu * g_gu * 64 + j] =
          __float2half(static_cast<float>((i % 32) + 1) / ((j & 1) ? 128.f : 64.f));
    }
    for (int nt = 0; nt < n_dn; ++nt) {
      const float s = static_cast<float>((i % 8) + 1 + nt) / 512.f;
      for (int j = 0; j < g_dn * 64; ++j) {
        scales_dn[(i * n_dn + nt) * g_dn * 64 + j] = __float2half(s);
      }
    }
  }

  return SyntheticMoE{
      e,
      h,
      width,
      upload(router_h),
      upload(std::vector<std::uint32_t>(tiles_gu * 1024, 0x99999999u)),
      upload(scales_gu),
      upload(std::vector<std::uint32_t>(tiles_gu * 8, 0x77777777u)),
      upload(std::vector<std::uint32_t>(tiles_dn * 1024, 0x99999999u)),
      upload(scales_dn),
      upload(std::vector<std::uint32_t>(tiles_dn * 8, 0x77777777u)),
  };
}

void run_four_stage_individual(const SyntheticMoE& m, const DeviceBuffer& x, DeviceBuffer& out,
                               int t, bool gu_asym, bool dn_asym, bool norm_topk_prob,
                               MoeDownReduceMode mode, cudaStream_t st) {
  DeviceBuffer prob(static_cast<std::size_t>(t) * 8u * sizeof(float));
  DeviceBuffer ids(static_cast<std::size_t>(t) * 8u * sizeof(std::int32_t));
  DeviceBuffer counts(static_cast<std::size_t>(m.e) * sizeof(std::int32_t));
  DeviceBuffer offsets(static_cast<std::size_t>(m.e + 1) * sizeof(std::int32_t));
  DeviceBuffer gather(static_cast<std::size_t>(t) * 8u * sizeof(std::int32_t));
  DeviceBuffer queue(static_cast<std::size_t>(moe_tile_capacity(t, m.e)) * sizeof(TileDesc));
  DeviceBuffer total(sizeof(std::int32_t));
  DeviceBuffer act(static_cast<std::size_t>(8 * t) * static_cast<std::size_t>(m.width) *
                   sizeof(__half));
  const std::size_t dn_ws_bytes = moe_down_scatter_workspace_bytes(t, m.h, mode);
  DeviceBuffer dn_ws(dn_ws_bytes);

  launch_moe_router_topk_f16(x.data_as<__half>(), m.router.data_as<__half>(),
                             prob.data_as<float>(), ids.data_as<std::int32_t>(),
                             counts.data_as<std::int32_t>(), t, m.h, m.e, norm_topk_prob, st);
  launch_moe_align_plan(ids.data_as<std::int32_t>(), counts.data_as<std::int32_t>(),
                        offsets.data_as<std::int32_t>(), gather.data_as<std::int32_t>(),
                        queue.data_as<TileDesc>(), total.data_as<std::int32_t>(), t, m.e, st);
  launch_moe_w4a16_gate_up_swiglu(
      MoeGateUp{x.data_as<__half>(), m.q_gu.data_as<std::uint32_t>(), m.s_gu.data_as<__half>(),
                gu_asym ? m.z_gu.data_as<std::uint32_t>() : nullptr, gather.data_as<std::int32_t>(),
                queue.data_as<TileDesc>(), total.data_as<std::int32_t>(), act.data_as<__half>(),
                t, m.e, m.h, m.width},
      st);
  launch_moe_w4a16_down_scatter(
      MoeDownScatter{act.data_as<__half>(), m.q_dn.data_as<std::uint32_t>(),
                     m.s_dn.data_as<__half>(),
                     dn_asym ? m.z_dn.data_as<std::uint32_t>() : nullptr, prob.data_as<float>(),
                     gather.data_as<std::int32_t>(), queue.data_as<TileDesc>(),
                     total.data_as<std::int32_t>(), out.data_as<__half>(), dn_ws.data(),
                     dn_ws_bytes, t, m.e, m.h, m.width, mode},
      st);
}

void verify_graph_and_parity(MoeDownReduceMode mode, bool gu_asym, bool dn_asym, int e, int h,
                             int width, bool norm_topk_prob = true, int t = 8) {
  SyntheticMoE m = make_synthetic_moe(e, h, width);
  DeviceBuffer x(static_cast<std::size_t>(t) * static_cast<std::size_t>(h) * sizeof(__half));
  DeviceBuffer out(static_cast<std::size_t>(t) * static_cast<std::size_t>(h) * sizeof(__half));
  DeviceBuffer out_ref(static_cast<std::size_t>(t) * static_cast<std::size_t>(h) * sizeof(__half));

  const std::size_t ws_bytes = moe_w4a16_forward_workspace_bytes(t, e, h, width, mode);
  ASSERT_GT(ws_bytes, 0u);
  DeviceBuffer ws(ws_bytes);

  CudaStream stream;
  const auto st = stream.get();

  MoeW4A16Forward fwd{
      x.data_as<__half>(),
      m.router.data_as<__half>(),
      m.q_gu.data_as<std::uint32_t>(),
      m.s_gu.data_as<__half>(),
      gu_asym ? m.z_gu.data_as<std::uint32_t>() : nullptr,
      m.q_dn.data_as<std::uint32_t>(),
      m.s_dn.data_as<__half>(),
      dn_asym ? m.z_dn.data_as<std::uint32_t>() : nullptr,
      out.data_as<__half>(),
      ws.data(),
      ws_bytes,
      t,
      e,
      h,
      width,
      norm_topk_prob,
      mode,
  };

  cudaGraph_t graph;
  cudaGraphExec_t exec;
  BARYTE_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  launch_moe_w4a16_forward(fwd, st);
  BARYTE_CUDA_CHECK(cudaStreamEndCapture(st, &graph));

  std::size_t nodes = 0;
  BARYTE_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
  const std::size_t router_nodes = (t > 8) ? 2u : 1u;
  const std::size_t down_nodes = (mode == MoeDownReduceMode::kDeterministic) ? 2u : 3u;
  EXPECT_EQ(nodes, router_nodes + 1u + 1u + down_nodes);

  BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));

  const int max_buckets = e / 8;
  std::vector<__half> host(static_cast<std::size_t>(t) * static_cast<std::size_t>(h));
  std::vector<__half> result(host.size());
  std::vector<__half> repeat(host.size());
  std::vector<__half> indiv(host.size());

  for (int active : {max_buckets, max_buckets / 2, 2, 1}) {
    std::fill(host.begin(), host.end(), __float2half(0.f));
    for (int i = 0; i < t; ++i) {
      host[static_cast<std::size_t>(i) * h + h - 1 - (i % active)] = __float2half(1.f);
    }
    x.copy_from_host_async(host.data(), x.size_bytes(), st);
    for (int rep = 0; rep < 3; ++rep) {
      BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, st));
    }
    out.copy_to_host_async(result.data(), out.size_bytes(), st);
    stream.synchronize();

    // Parity against invoking the 4 stage launchers individually.
    run_four_stage_individual(m, x, out_ref, t, gu_asym, dn_asym, norm_topk_prob, mode, st);
    out_ref.copy_to_host_async(indiv.data(), out_ref.size_bytes(), st);
    stream.synchronize();

    if (mode == MoeDownReduceMode::kDeterministic) {
      ASSERT_EQ(std::memcmp(result.data(), indiv.data(), result.size() * sizeof(__half)), 0);
      BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, st));
      out.copy_to_host_async(repeat.data(), out.size_bytes(), st);
      stream.synchronize();
      ASSERT_EQ(std::memcmp(result.data(), repeat.data(), result.size() * sizeof(__half)), 0);
    } else {
      for (std::size_t idx = 0; idx < result.size(); ++idx) {
        const float got = __half2float(result[idx]);
        const float exp_v = __half2float(indiv[idx]);
        ASSERT_NEAR(got, exp_v, 2.e-3f + 5.e-3f * std::abs(exp_v));
      }
    }

    // Analytical closed-form check on the synthetic weights.
    const float mult_gu = gu_asym ? 2.f : 1.f;
    const float mult_dn = dn_asym ? 2.f : 1.f;
    const float slot_prob = norm_topk_prob
                                ? 0.125f
                                : (std::exp(1.f) / (8.f * std::exp(1.f) + static_cast<float>(e - 8)));
    for (int tok = 0; tok < t; ++tok) {
      const int bucket = tok % active;
      for (int col = 0; col < h; ++col) {
        const int nt = col / 64;
        float expected = 0.f;
        for (int slot = 0; slot < 8; ++slot) {
          const int expert = bucket * 8 + slot;
          const float gate = static_cast<float>((expert % 32) + 1) * mult_gu / 64.f;
          const float act_f = gate / (1.f + std::exp(-gate)) * (gate * 0.5f);
          const float act_h = __half2float(__float2half_rn(act_f));
          const float s_dn_val = static_cast<float>((expert % 8) + 1 + nt) / 512.f;
          const float down_val = static_cast<float>(width) * act_h * mult_dn * s_dn_val;
          expected += slot_prob * down_val;
        }
        const float got = __half2float(result[static_cast<std::size_t>(tok) * h + col]);
        ASSERT_NEAR(got, expected, 2.e-3f + 5.e-3f * std::abs(expected));
      }
    }
  }

  BARYTE_CUDA_CHECK(cudaGraphExecDestroy(exec));
}

}  // namespace

TEST(MoeForward, WorkspaceSizeAndValidation) {
  EXPECT_EQ(moe_w4a16_forward_workspace_bytes(0, 64, 2048, 1024, MoeDownReduceMode::kAtomic), 0u);
  EXPECT_EQ(
      moe_w4a16_forward_workspace_bytes(0, 128, 2048, 768, MoeDownReduceMode::kDeterministic), 0u);

  const std::size_t ws_atomic =
      moe_w4a16_forward_workspace_bytes(16, 64, 2048, 1024, MoeDownReduceMode::kAtomic);
  const std::size_t ws_det =
      moe_w4a16_forward_workspace_bytes(16, 64, 2048, 1024, MoeDownReduceMode::kDeterministic);
  EXPECT_GT(ws_atomic, 0u);
  EXPECT_GT(ws_det, ws_atomic);
  EXPECT_EQ(ws_atomic % 256u, 0u);
  EXPECT_EQ(ws_det % 256u, 0u);

  EXPECT_THROW(
      (void)moe_w4a16_forward_workspace_bytes(-1, 64, 128, 128, MoeDownReduceMode::kAtomic),
      std::invalid_argument);
  EXPECT_THROW(
      (void)moe_w4a16_forward_workspace_bytes(1, 32, 128, 128, MoeDownReduceMode::kAtomic),
      std::invalid_argument);
  EXPECT_THROW(
      (void)moe_w4a16_forward_workspace_bytes(1, 64, 0, 128, MoeDownReduceMode::kAtomic),
      std::invalid_argument);
  EXPECT_THROW(
      (void)moe_w4a16_forward_workspace_bytes(1, 64, INT_MAX - 126, 128,
                                              MoeDownReduceMode::kAtomic),
      std::invalid_argument);
  EXPECT_THROW(
      (void)moe_w4a16_forward_workspace_bytes(1, 64, 128, 0, MoeDownReduceMode::kAtomic),
      std::invalid_argument);
  EXPECT_THROW(
      (void)moe_w4a16_forward_workspace_bytes(1, 64, 128, INT_MAX - 126,
                                              MoeDownReduceMode::kAtomic),
      std::invalid_argument);
  EXPECT_THROW(
      (void)moe_w4a16_forward_workspace_bytes(static_cast<std::int64_t>(INT_MAX / 8) + 1, 64, 128,
                                              128, MoeDownReduceMode::kAtomic),
      std::invalid_argument);
  EXPECT_THROW(
      (void)moe_w4a16_forward_workspace_bytes(1, 64, 128, 128, static_cast<MoeDownReduceMode>(7)),
      std::invalid_argument);
}

TEST(MoeForward, EmptyBatchAndHostRejections) {
  constexpr int t = 4, e = 64, h = 128, width = 128;
  SyntheticMoE m = make_synthetic_moe(e, h, width);
  DeviceBuffer x = upload(std::vector<__half>(static_cast<std::size_t>(t) * h, __float2half(0.f)));
  DeviceBuffer out(static_cast<std::size_t>(t) * h * sizeof(__half));
  const std::size_t ws_bytes =
      moe_w4a16_forward_workspace_bytes(t, e, h, width, MoeDownReduceMode::kAtomic);
  DeviceBuffer ws(ws_bytes + 64u);

  CudaStream stream;
  const auto st = stream.get();

  MoeW4A16Forward valid{
      x.data_as<__half>(),
      m.router.data_as<__half>(),
      m.q_gu.data_as<std::uint32_t>(),
      m.s_gu.data_as<__half>(),
      nullptr,
      m.q_dn.data_as<std::uint32_t>(),
      m.s_dn.data_as<__half>(),
      nullptr,
      out.data_as<__half>(),
      ws.data(),
      ws_bytes,
      t,
      e,
      h,
      width,
      false,
      MoeDownReduceMode::kAtomic,
  };

  // T == 0 must succeed without dereferencing pointers.
  MoeW4A16Forward empty{};
  empty.tokens = 0;
  empty.experts = e;
  empty.hidden = h;
  empty.intermediate = width;
  empty.mode = MoeDownReduceMode::kAtomic;
  EXPECT_NO_THROW(launch_moe_w4a16_forward(empty, st));
  stream.synchronize();

  // 16-byte-aligned (non-256-byte-aligned) workspace must succeed cleanly.
  MoeW4A16Forward offset16 = valid;
  offset16.workspace = static_cast<std::uint8_t*>(ws.data()) + 16u;
  EXPECT_NO_THROW(launch_moe_w4a16_forward(offset16, st));
  stream.synchronize();

  // Aliasing rejections.
  auto bad = valid;
  bad.out = const_cast<__half*>(valid.hidden_states);
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.out = ws.data_as<__half>();
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.hidden_states = ws.data_as<__half>();
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  // Workspace size & alignment rejections.
  bad = valid;
  bad.workspace_bytes = ws_bytes - 1u;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.workspace = static_cast<std::uint8_t*>(ws.data()) + 4u;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  // Weight alignment & null pointer rejections.
  bad = valid;
  bad.gate_up_qweight = m.q_gu.data_as<std::uint32_t>() + 1;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.down_scales = m.s_dn.data_as<__half>() + 1;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.hidden_states = nullptr;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.router_weight = nullptr;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.out = nullptr;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.workspace = nullptr;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  // Invalid shape/mode rejections.
  bad = valid;
  bad.experts = 32;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.hidden = 0;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.intermediate = 0;
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);

  bad = valid;
  bad.mode = static_cast<MoeDownReduceMode>(9);
  EXPECT_THROW(launch_moe_w4a16_forward(bad, st), std::invalid_argument);
}

TEST(MoeForward, AtomicSymE64Graph) {
  verify_graph_and_parity(MoeDownReduceMode::kAtomic, false, false, 64, 256, 256);
}
TEST(MoeForward, AtomicAsymE64Graph) {
  verify_graph_and_parity(MoeDownReduceMode::kAtomic, true, true, 64, 256, 256);
}
TEST(MoeForward, DetSymE64Graph) {
  verify_graph_and_parity(MoeDownReduceMode::kDeterministic, false, false, 64, 256, 256);
}
TEST(MoeForward, DetAsymE64Graph) {
  verify_graph_and_parity(MoeDownReduceMode::kDeterministic, true, true, 64, 256, 256);
}
TEST(MoeForward, AtomicSymE128Graph) {
  verify_graph_and_parity(MoeDownReduceMode::kAtomic, false, false, 128, 256, 256);
}
TEST(MoeForward, AtomicAsymE128Graph) {
  verify_graph_and_parity(MoeDownReduceMode::kAtomic, true, true, 128, 256, 256);
}
TEST(MoeForward, DetSymE128Graph) {
  verify_graph_and_parity(MoeDownReduceMode::kDeterministic, false, false, 128, 256, 256);
}
TEST(MoeForward, DetAsymE128Graph) {
  verify_graph_and_parity(MoeDownReduceMode::kDeterministic, true, true, 128, 256, 256);
}
TEST(MoeForward, AtomicOddE64Graph) {
  verify_graph_and_parity(MoeDownReduceMode::kAtomic, true, false, 64, 137, 37, false, 12);
}
TEST(MoeForward, DetOddE128Graph) {
  verify_graph_and_parity(MoeDownReduceMode::kDeterministic, false, true, 128, 137, 37, false, 12);
}
