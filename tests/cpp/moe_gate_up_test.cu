#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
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

// Reuse a captured 3-node graph across distinct expert sets, touching the
// final expert and both regimes. One-hot input picks a known column of W.
void replay(bool asym, int h, int width) {
  constexpr int t = 8, e = 64;
  const int groups = (h + 127) / 128, n = (width + 31) / 32;
  const int tiles = e * n * groups;
  auto q = upload(std::vector<unsigned>(tiles * 1024, 0x99999999u));
  auto z = upload(std::vector<unsigned>(tiles * 8, 0x77777777u));
  std::vector<__half> scales(tiles * 64), router(e * h, __float2half(0.f));
  for (int i = 0; i < e; ++i) {
    router[i * h + h - 1 - i / 8] = __float2half(1.f);
    for (int j = 0; j < n * groups * 64; ++j) {
      scales[i * n * groups * 64 + j] = __float2half((i + 1) / ((j & 1) ? 128.f : 64.f));
    }
  }
  auto s = upload(scales), w = upload(router);
  DeviceBuffer x(t * h * 2), out(8 * t * width * 2), prob(t * 8 * sizeof(float));
  DeviceBuffer ids(t * 8 * 4), counts(e * 4), offsets((e + 1) * 4), gather(t * 8 * 4);
  DeviceBuffer queue(moe_tile_capacity(t, e) * sizeof(TileDesc)), total(sizeof(int));
  CudaStream stream;
  const auto st = stream.get();
  MoeGateUp a{x.data_as<__half>(), q.data_as<unsigned>(), s.data_as<__half>(),
              asym ? z.data_as<unsigned>() : nullptr, gather.data_as<int>(),
              queue.data_as<TileDesc>(), total.data_as<int>(), out.data_as<__half>(), t, e, h, width};

  cudaGraph_t graph;
  cudaGraphExec_t exec;
  BARYTE_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  launch_moe_router_topk_f16(a.x, w.data_as<__half>(), prob.data_as<float>(), ids.data_as<int>(),
                              counts.data_as<int>(), t, h, e, true, st);
  launch_moe_align_plan(ids.data_as<int>(), counts.data_as<int>(), offsets.data_as<int>(),
                        gather.data_as<int>(), queue.data_as<TileDesc>(), total.data_as<int>(), t, e, st);
  launch_moe_w4a16_gate_up_swiglu(a, st);
  BARYTE_CUDA_CHECK(cudaStreamEndCapture(st, &graph));
  std::size_t nodes = 0;
  BARYTE_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
  EXPECT_EQ(nodes, 3u);
  BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));

  std::vector<__half> host(t * h), result(t * 8 * width);
  for (int active : {8, 4, 2, 1}) {
    std::fill(host.begin(), host.end(), __float2half(0.f));
    for (int i = 0; i < t; ++i) host[i * h + h - 1 - i % active] = __float2half(1.f);
    x.copy_from_host_async(host.data(), x.size_bytes(), st);
    for (int i = 0; i < 3; ++i) BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, st));
    out.copy_to_host_async(result.data(), out.size_bytes(), st);
    stream.synchronize();
    for (int i = 0; i < t * 8; ++i) {
      const int expert = i / (t / active);
      const float gate = (expert + 1) * (asym ? 2.f : 1.f) / 64.f;
      const float y = gate / (1.f + std::exp(-gate)) * (gate * 0.5f);
      for (int j = 0; j < width; ++j)
        ASSERT_NEAR(__half2float(result[i * width + j]), y, 1.e-7f + 0.001f * y);
    }
  }
  BARYTE_CUDA_CHECK(cudaGraphExecDestroy(exec));

  // Keep valid descriptors and gather in place. Only the count forbids writes.
  for (int invalid : {-2, -1, 0, moe_tile_capacity(t, e) + 1}) {
    total.copy_from_host_async(&invalid, sizeof(int), st);
    out.zero_async(st);
    launch_moe_w4a16_gate_up_swiglu(a, st);
    out.copy_to_host_async(result.data(), out.size_bytes(), st);
    stream.synchronize();
    for (auto value : result) ASSERT_EQ(__half2float(value), 0.f);
  }
  a.out = x.data_as<__half>();
  EXPECT_THROW(launch_moe_w4a16_gate_up_swiglu(a, st), std::invalid_argument);
  a.out = out.data_as<__half>();
  a.hidden = 0;
  EXPECT_THROW(launch_moe_w4a16_gate_up_swiglu(a, st), std::invalid_argument);
}

}  // namespace

// 64 descriptors x 5 column tiles forces work reuse even on the 68-SM GPU.
TEST(MoeGateUp, SymGraph) { replay(false, 256, 160); }
TEST(MoeGateUp, AsymGraph) { replay(true, 256, 160); }
TEST(MoeGateUp, SymOdd) { replay(false, 137, 37); }
TEST(MoeGateUp, AsymOdd) { replay(true, 137, 37); }
