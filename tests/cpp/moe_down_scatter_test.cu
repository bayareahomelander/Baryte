#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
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

// Capture and replay the full 4-stage zero-host-sync MoE graph:
//   router_topk -> align_plan -> gate_up_swiglu -> down_scatter
// across distinct active-expert counts touching expert E-1 and both GEMV/GEMM.
void replay_four_stage(MoeDownReduceMode mode, bool asym, int h, int width) {
  constexpr int t = 8, e = 64;
  const int g_gu = (h + 127) / 128, n_gu = (width + 31) / 32;
  const int tiles_gu = e * n_gu * g_gu;
  const int g_dn = (width + 127) / 128, n_dn = (h + 63) / 64;
  const int tiles_dn = e * n_dn * g_dn;

  auto q_gu = upload(std::vector<unsigned>(tiles_gu * 1024, 0x99999999u));
  auto z_gu = upload(std::vector<unsigned>(tiles_gu * 8, 0x77777777u));
  auto q_dn = upload(std::vector<unsigned>(tiles_dn * 1024, 0x99999999u));
  auto z_dn = upload(std::vector<unsigned>(tiles_dn * 8, 0x77777777u));

  std::vector<__half> scales_gu(tiles_gu * 64), scales_dn(tiles_dn * 64);
  std::vector<__half> router(e * h, __float2half(0.f));
  for (int i = 0; i < e; ++i) {
    router[i * h + h - 1 - i / 8] = __float2half(1.f);
    for (int j = 0; j < n_gu * g_gu * 64; ++j) {
      scales_gu[i * n_gu * g_gu * 64 + j] = __float2half((i + 1) / ((j & 1) ? 128.f : 64.f));
    }
    for (int nt = 0; nt < n_dn; ++nt) {
      const float s = static_cast<float>((i % 8) + 1 + nt) / 512.f;
      for (int j = 0; j < g_dn * 64; ++j) {
        scales_dn[(i * n_dn + nt) * g_dn * 64 + j] = __float2half(s);
      }
    }
  }
  auto s_gu = upload(scales_gu), s_dn = upload(scales_dn), w = upload(router);

  DeviceBuffer x(t * h * sizeof(__half));
  DeviceBuffer act(8 * t * width * sizeof(__half));
  DeviceBuffer out(t * h * sizeof(__half));
  DeviceBuffer prob(t * 8 * sizeof(float));
  DeviceBuffer ids(t * 8 * sizeof(int));
  DeviceBuffer counts(e * sizeof(int));
  DeviceBuffer offsets((e + 1) * sizeof(int));
  DeviceBuffer gather(t * 8 * sizeof(int));
  DeviceBuffer queue(moe_tile_capacity(t, e) * sizeof(TileDesc));
  DeviceBuffer total(sizeof(int));

  const std::size_t ws_bytes = moe_down_scatter_workspace_bytes(t, h, mode);
  DeviceBuffer ws(ws_bytes);

  CudaStream stream;
  const auto st = stream.get();

  MoeGateUp gu{x.data_as<__half>(), q_gu.data_as<unsigned>(), s_gu.data_as<__half>(),
               asym ? z_gu.data_as<unsigned>() : nullptr, gather.data_as<int>(),
               queue.data_as<TileDesc>(), total.data_as<int>(), act.data_as<__half>(),
               t, e, h, width};
  MoeDownScatter dn{act.data_as<__half>(), q_dn.data_as<unsigned>(), s_dn.data_as<__half>(),
                    asym ? z_dn.data_as<unsigned>() : nullptr, prob.data_as<float>(),
                    gather.data_as<int>(), queue.data_as<TileDesc>(), total.data_as<int>(),
                    out.data_as<__half>(), ws.data(), ws_bytes, t, e, h, width, mode};

  cudaGraph_t graph;
  cudaGraphExec_t exec;
  BARYTE_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  launch_moe_router_topk_f16(gu.x, w.data_as<__half>(), prob.data_as<float>(), ids.data_as<int>(),
                             counts.data_as<int>(), t, h, e, true, st);
  launch_moe_align_plan(ids.data_as<int>(), counts.data_as<int>(), offsets.data_as<int>(),
                        gather.data_as<int>(), queue.data_as<TileDesc>(), total.data_as<int>(),
                        t, e, st);
  launch_moe_w4a16_gate_up_swiglu(gu, st);
  launch_moe_w4a16_down_scatter(dn, st);
  BARYTE_CUDA_CHECK(cudaStreamEndCapture(st, &graph));

  std::size_t nodes = 0;
  BARYTE_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
  // router (1, since T <= 8) + plan (1) + gate_up (1) + down (3 atomic / 2 deterministic)
  EXPECT_EQ(nodes, mode == MoeDownReduceMode::kDeterministic ? 5u : 6u);
  BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));

  std::vector<__half> host(t * h), result(t * h), repeat(t * h);
  for (int active : {8, 4, 2, 1}) {
    std::fill(host.begin(), host.end(), __float2half(0.f));
    for (int i = 0; i < t; ++i) host[i * h + h - 1 - i % active] = __float2half(1.f);
    x.copy_from_host_async(host.data(), x.size_bytes(), st);
    for (int rep = 0; rep < 3; ++rep) {
      BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, st));
    }
    out.copy_to_host_async(result.data(), out.size_bytes(), st);
    stream.synchronize();

    if (mode == MoeDownReduceMode::kDeterministic) {
      BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, st));
      out.copy_to_host_async(repeat.data(), out.size_bytes(), st);
      stream.synchronize();
      ASSERT_EQ(std::memcmp(result.data(), repeat.data(), result.size() * sizeof(__half)), 0);
    }

    const float mult = asym ? 2.f : 1.f;
    for (int tok = 0; tok < t; ++tok) {
      const int bucket = tok % active;
      for (int col = 0; col < h; ++col) {
        const int nt = col / 64;
        float expected = 0.f;
        for (int slot = 0; slot < 8; ++slot) {
          const int expert = bucket * 8 + slot;
          const float gate = (expert + 1) * mult / 64.f;
          const float act_f = gate / (1.f + std::exp(-gate)) * (gate * 0.5f);
          const float act_h = __half2float(__float2half_rn(act_f));
          const float s_dn_val = static_cast<float>((expert % 8) + 1 + nt) / 512.f;
          const float down_val = static_cast<float>(width) * act_h * mult * s_dn_val;
          expected += 0.125f * down_val;
        }
        const float got = __half2float(result[tok * h + col]);
        ASSERT_NEAR(got, expected, 2.e-3f + 5.e-3f * std::abs(expected));
      }
    }
  }

  // Invalid live counts must leave out untouched; subsequent valid replay must recover.
  const __half sentinel = __float2half(42.f);
  std::vector<__half> sentinel_buf(t * h, sentinel);
  for (int invalid : {-2, -1, 0, moe_tile_capacity(t, e) + 1}) {
    total.copy_from_host_async(&invalid, sizeof(int), st);
    out.copy_from_host_async(sentinel_buf.data(), out.size_bytes(), st);
    launch_moe_w4a16_down_scatter(dn, st);
    out.copy_to_host_async(result.data(), out.size_bytes(), st);
    stream.synchronize();
    for (auto value : result) ASSERT_EQ(__half2float(value), 42.f);
  }
  // Recover via graph replay (restores valid total and overwrites sentinel).
  BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, st));
  out.copy_to_host_async(result.data(), out.size_bytes(), st);
  stream.synchronize();
  for (auto value : result) ASSERT_NE(__half2float(value), 42.f);
  BARYTE_CUDA_CHECK(cudaGraphExecDestroy(exec));

  // Empty batch (tokens == 0) is a clean no-op with zero workspace required.
  MoeDownScatter empty = dn;
  empty.tokens = 0;
  empty.x = nullptr;
  empty.topk_weights = nullptr;
  empty.gather = nullptr;
  empty.queue = nullptr;
  empty.out = nullptr;
  empty.workspace = nullptr;
  empty.workspace_bytes = 0;
  EXPECT_EQ(moe_down_scatter_workspace_bytes(0, h, mode), 0u);
  EXPECT_NO_THROW(launch_moe_w4a16_down_scatter(empty, st));
  stream.synchronize();

  // Host-side validation rejections.
  auto bad = dn;
  bad.out = act.data_as<__half>();
  EXPECT_THROW(launch_moe_w4a16_down_scatter(bad, st), std::invalid_argument);
  bad = dn;
  bad.out = ws.data_as<__half>();
  EXPECT_THROW(launch_moe_w4a16_down_scatter(bad, st), std::invalid_argument);
  bad = dn;
  bad.workspace_bytes = ws_bytes - 1;
  EXPECT_THROW(launch_moe_w4a16_down_scatter(bad, st), std::invalid_argument);
  bad = dn;
  bad.workspace = static_cast<std::uint8_t*>(ws.data()) + 4;
  EXPECT_THROW(launch_moe_w4a16_down_scatter(bad, st), std::invalid_argument);
  bad = dn;
  bad.hidden = 0;
  EXPECT_THROW(launch_moe_w4a16_down_scatter(bad, st), std::invalid_argument);
  bad = dn;
  bad.intermediate = 0;
  EXPECT_THROW(launch_moe_w4a16_down_scatter(bad, st), std::invalid_argument);
  bad = dn;
  bad.mode = static_cast<MoeDownReduceMode>(7);
  EXPECT_THROW(launch_moe_w4a16_down_scatter(bad, st), std::invalid_argument);
}

}  // namespace

// 64 descriptors x 4 column tiles forces persistent grid-stride reuse on both GPUs.
TEST(MoeDownScatter, AtomicSymGraph) {
  replay_four_stage(MoeDownReduceMode::kAtomic, false, 256, 256);
}
TEST(MoeDownScatter, AtomicAsymGraph) {
  replay_four_stage(MoeDownReduceMode::kAtomic, true, 256, 256);
}
TEST(MoeDownScatter, DetSymGraph) {
  replay_four_stage(MoeDownReduceMode::kDeterministic, false, 256, 256);
}
TEST(MoeDownScatter, DetAsymGraph) {
  replay_four_stage(MoeDownReduceMode::kDeterministic, true, 256, 256);
}
TEST(MoeDownScatter, AtomicSymOdd) {
  replay_four_stage(MoeDownReduceMode::kAtomic, false, 137, 37);
}
TEST(MoeDownScatter, AtomicAsymOdd) {
  replay_four_stage(MoeDownReduceMode::kAtomic, true, 137, 37);
}
TEST(MoeDownScatter, DetSymOdd) {
  replay_four_stage(MoeDownReduceMode::kDeterministic, false, 137, 37);
}
TEST(MoeDownScatter, DetAsymOdd) {
  replay_four_stage(MoeDownReduceMode::kDeterministic, true, 137, 37);
}
