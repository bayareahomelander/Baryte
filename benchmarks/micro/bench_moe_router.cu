#include <algorithm>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/moe/ref_moe.h"
#include "kernels/moe/router_topk.h"
#include "micro/bench_harness.h"

namespace {

constexpr int kHidden = 2048;
constexpr int kMaxT = 2048;
constexpr int kMaxE = 128;

__global__ void count_ids(const int* ids, int* counts, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(counts + ids[i], 1);
}

struct Case {
  int t, e;
  enum Path { Reference, Unaligned, Packed } path;
};

}  // namespace

int main(int argc, char** argv) {
  const bool profile = argc == 2 && std::string(argv[1]) == "--profile";
  if (argc != 1 && !profile) {
    std::cerr << "Usage: baryte_bench_moe_router [--profile]\n";
    return 1;
  }
  using namespace baryte;
  using namespace baryte::bench;
  using namespace baryte::kernels;
  const auto spec = RooflineSpec::from_device_info(query_device_info(0));
  CudaStream stream;
  L2CacheFlusher flush(spec.l2_cache_bytes);
  CublasHandle handle;
  handle.set_stream(stream.get());
  DeviceBuffer x((kMaxT * kHidden + 1) * sizeof(__half)), w(kMaxE * kHidden * sizeof(__half));
  DeviceBuffer logits(kMaxT * kMaxE * sizeof(__half)), weights(kMaxT * 8 * sizeof(float));
  DeviceBuffer ids(kMaxT * 8 * sizeof(int)), counts(kMaxE * sizeof(int));
  std::mt19937 rng(3101);
  std::uniform_int_distribution<int> dist(-8, 8);
  std::vector<__half> hx(kMaxT * kHidden), hw(kMaxE * kHidden);
  for (auto& v : hx) v = __float2half(dist(rng) / 4.f);
  for (auto& v : hw) v = __float2half(dist(rng) / 256.f);
  w.copy_from_host_async(hw.data(), w.size_bytes(), stream.get());

  std::vector<Case> cases;
  for (int t : {1, 8, 64, 512, 2048}) {
    for (int e : {64, 128}) {
      for (auto path : {Case::Reference, Case::Unaligned, Case::Packed}) {
        cases.push_back({t, e, path});
      }
    }
  }
  std::shuffle(cases.begin(), cases.end(), rng);
  std::vector<BenchResult> results;
  if (!profile) {
    // Warm up clocks and time the harness's read-only streaming kernel.
    BenchConfig read{"read", std::to_string(flush.size_bytes()), 1500, 101, false,
                     flush.size_bytes(), 0.0};
    results.push_back(run_benchmark(read, spec, flush, stream,
                                    [&](cudaStream_t s) { flush.flush(s); }));
  }
  for (auto [t, e, path] : cases) {
    const bool ref = path == Case::Reference;
    if (profile && path != Case::Packed) continue;
    const bool normalize = e == 128;
    auto* input = x.data_as<__half>() + (path == Case::Unaligned);
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(input, hx.data(), t * kHidden * sizeof(__half),
                                      cudaMemcpyHostToDevice, stream.get()));
    // Common useful bytes, excluding intermediate traffic and cache re-reads.
    const auto bytes = (t + e) * kHidden * sizeof(__half) + t * 8 * (sizeof(float) + sizeof(int))
                       + e * sizeof(int);
    BenchConfig cfg{ref ? "cuBLAS+ref+hist" : path == Case::Unaligned ? "unaligned" : "packed",
                    "T" + std::to_string(t) + "_E" + std::to_string(e),
                    profile ? 0 : 30, profile ? 1 : 101, true, bytes, 2.0 * t * e * kHidden};
    results.push_back(run_benchmark(cfg, spec, flush, stream, [&](cudaStream_t s) {
      if (ref) {
        launch_cublas_linear_f16(handle.get(), input, w.data_as<__half>(), nullptr,
                                 logits.data_as<__half>(), t, e, kHidden, s);
        launch_ref_topk_softmax_f16(logits.data_as<__half>(), weights.data_as<float>(),
                                     ids.data_as<int>(), t, e, 8, normalize, s);
        BARYTE_CUDA_CHECK(cudaMemsetAsync(counts.data(), 0, e * sizeof(int), s));
        count_ids<<<(t * 8 + 255) / 256, 256, 0, s>>>(ids.data_as<int>(), counts.data_as<int>(), t * 8);
        BARYTE_CUDA_CHECK_LAST();
      } else {
        launch_moe_router_topk_f16(input, w.data_as<__half>(), weights.data_as<float>(),
                                    ids.data_as<int>(), counts.data_as<int>(), t, kHidden, e,
                                    normalize, s);
      }
    }));
  }
  std::cout << format_bench_json(results, spec) << '\n';
}
