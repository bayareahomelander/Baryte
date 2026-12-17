#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "kernels/moe/align_plan.h"
#include "micro/bench_harness.h"

namespace {

constexpr int kBatch = 20;

struct Case {
  int tokens, experts;
  bool collapse;
};

// Generate the same histogram independently of sweep order and the host
// library's implementation of discrete_distribution. Repeated IDs are legal.
std::vector<int> routes(Case c) {
  std::vector<int> ids(8 * c.tokens, c.experts - 1);
  if (c.collapse) return ids;
  std::mt19937 rng(3200 + c.experts * 4097 + c.tokens);
  std::vector<double> cdf(c.experts);
  double sum = 0;
  for (int i = 0; i < c.experts; ++i) {
    sum += std::pow(i + 1.0, -1.25);
    cdf[i] = sum;
  }
  for (int& id : ids) {
    const double value = rng() * 0x1p-32 * sum;
    id = static_cast<int>(std::upper_bound(cdf.begin(), cdf.end(), value) - cdf.begin());
  }
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace baryte;
  using namespace baryte::bench;
  using namespace baryte::kernels;
  const bool profile = argc == 2 && std::string(argv[1]) == "--profile";
  const bool batch = argc == 2 && std::string(argv[1]) == "--graph";
  if (argc != 1 && !profile && !batch) {
    std::cerr << "Usage: baryte_bench_moe_align_plan [--graph|--profile]\n";
    return 1;
  }

  const auto spec = RooflineSpec::from_device_info(query_device_info(0));
  CudaStream stream;
  L2CacheFlusher flush(spec.l2_cache_bytes);
  std::vector<Case> cases;
  for (int t : {1, 8, 64, 65, 512, 2048, 4096}) {
    for (int e : {64, 128}) {
      for (bool collapse : {false, true}) cases.push_back({t, e, collapse});
    }
  }
  std::mt19937 rng(3202);
  std::shuffle(cases.begin(), cases.end(), rng);
  std::vector<BenchResult> results;
  if (!profile) {
    BenchConfig read{"read", std::to_string(flush.size_bytes()), 1500, 101, false,
                     flush.size_bytes(), 0.0};
    results.push_back(run_benchmark(read, spec, flush, stream,
                                    [&](cudaStream_t s) { flush.flush(s); }));
  }

  for (const auto c : cases) {
    const auto host_ids = routes(c);
    std::vector<int> hist(c.experts);
    for (int id : host_ids) ++hist[id];
    const int capacity = moe_tile_capacity(c.tokens, c.experts);
    DeviceBuffer ids(host_ids.size() * sizeof(int)), counts(hist.size() * sizeof(int));
    DeviceBuffer offsets((c.experts + 1) * sizeof(int)), gather(ids.size_bytes());
    DeviceBuffer queue(capacity * sizeof(TileDesc)), total(sizeof(int));
    ids.copy_from_host_async(host_ids.data(), ids.size_bytes(), stream.get());
    counts.copy_from_host_async(hist.data(), counts.size_bytes(), stream.get());

    auto plan = [&](cudaStream_t s) {
      launch_moe_align_plan(ids.data_as<int>(), counts.data_as<int>(), offsets.data_as<int>(),
                            gather.data_as<int>(), queue.data_as<TileDesc>(), total.data_as<int>(),
                            c.tokens, c.experts, s);
    };
    cudaGraphExec_t exec{};
    if (batch) {
      cudaGraph_t graph{};
      BARYTE_CUDA_CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
      for (int i = 0; i < kBatch; ++i) plan(stream.get());
      BARYTE_CUDA_CHECK(cudaStreamEndCapture(stream.get(), &graph));
      BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
      BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));
    }
    // Count each logical input and output once, including the cleared tail.
    // Graph samples report aggregate time and bytes for the whole replay.
    const auto bytes = ids.size_bytes() + counts.size_bytes() + offsets.size_bytes()
                       + gather.size_bytes() + queue.size_bytes() + total.size_bytes();
    const auto shape = "T" + std::to_string(c.tokens) + "_E" + std::to_string(c.experts)
                       + (c.collapse ? "_collapse" : "_zipf");
    BenchConfig cfg{batch ? "moe_align_plan_graph20" : "moe_align_plan", shape,
                    profile ? 0 : 30, profile ? 1 : 101, true, bytes * (batch ? kBatch : 1), 0.0};
    results.push_back(run_benchmark(cfg, spec, flush, stream, [&](cudaStream_t s) {
      if (batch) {
        BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, s));
      } else {
        plan(s);
      }
    }));
    if (batch) BARYTE_CUDA_CHECK(cudaGraphExecDestroy(exec));

    int expected = 0, live = 0;
    for (int n : hist) expected += (n + kMoeTileRows - 1) / kMoeTileRows;
    total.copy_to_host(&live, sizeof(live));
    BARYTE_CHECK(live == expected, "Incorrect live tile count for " + shape);
  }
  std::cout << format_bench_json(results, spec) << '\n';
}
