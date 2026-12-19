// CUDA-event ablation for paged decode. Every timed graph includes all
// reductions. Credit each live KV element once, including in per-head mode.
#include <cuda_profiler_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/attention/paged_attention.h"
#include "micro/bench_harness.h"

namespace {
using namespace baryte;
using namespace baryte::bench;
using namespace baryte::kernels;

constexpr int D = 128, Page = 16, MaxBatch = 8;

__global__ void initialize(__half* x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned v = i + 43u;
  v = (v ^ (v >> 16)) * 0x7feb352du;
  v = (v ^ (v >> 15)) * 0x846ca68bu;
  x[i] = __float2half(float(v ^ (v >> 16)) * 0x1p-31f - 1.f);
}

// Four independent 128-bit loads per lane. One checksum per CTA keeps
// every load live. Inputs are a whole number of 16 KiB tiles.
__global__ void read_only(const uint4* x, unsigned* sink) {
  unsigned sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const auto a = x[blockIdx.x * 1024 + j * 256 + threadIdx.x];
    sum ^= a.x ^ a.y ^ a.z ^ a.w;
  }
#pragma unroll
  for (int mask = 16; mask; mask /= 2) sum ^= __shfl_xor_sync(0xffffffffu, sum, mask);
  __shared__ unsigned sums[8];
  if (!(threadIdx.x & 31)) sums[threadIdx.x / 32] = sum;
  __syncthreads();
  if (!threadIdx.x) {
    unsigned value = 0;
    for (unsigned x : sums) value ^= x;
    sink[blockIdx.x] = value;
  }
}

struct Graph {
  cudaGraphExec_t exec{};
  std::vector<double> samples;
  Graph() = default;
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ~Graph() { if (exec) cudaGraphExecDestroy(exec); }

  template <typename Fn>
  void capture(cudaStream_t stream, Fn fn) {
    cudaGraph_t graph;
    BARYTE_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    fn();
    BARYTE_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));
  }
};

void check(const std::vector<__half>& actual, const std::vector<__half>& ref, int width) {
  for (int t = 0; t < static_cast<int>(ref.size()); t += width) {
    double error = 0, xx = 0, yy = 0, xy = 0;
    for (int i = t; i < t + width; ++i) {
      const double x = __half2float(actual[i]), y = __half2float(ref[i]);
      if (!(std::abs(x - y) <= 1e-3 + 2e-3 * std::abs(y)))
        throw std::runtime_error("Elementwise paged attention mismatch");
      error += (x - y) * (x - y);
      xx += x * x;
      yy += y * y;
      xy += x * y;
    }
    if (!(error <= 4e-6 * yy && xy >= 0.9999 * std::sqrt(xx * yy)))
      throw std::runtime_error("Per-token paged attention mismatch");
  }
}

void run(bool mha, int length, int samples, unsigned seed, const std::string& mode) {
  const auto spec = RooflineSpec::from_device_info(query_device_info());
  L2CacheFlusher flush(spec.l2_cache_bytes);
  CudaStream stream;
  const auto s = stream.get();
  const int kv = mha ? 16 : 4, q = mha ? 16 : 32;
  const int pages = length / Page, blocks = pages * MaxBatch;
  const int plane = blocks * Page * kv * D;
  const int width = q * D;
  const auto bytes = std::size_t(length) * kv * D * 4;
  std::mt19937 rng(seed);
  std::vector<int> ids(blocks);
  std::iota(ids.begin(), ids.end(), 0);
  std::shuffle(ids.begin(), ids.end(), rng);
  DeviceBuffer tables(blocks * sizeof(int)), lengths(MaxBatch * sizeof(int));
  tables.copy_from_host(ids.data(), tables.size_bytes());
  lengths.copy_from_host(std::vector<int>(MaxBatch, length).data(), lengths.size_bytes());
  DeviceBuffer cache(plane * 4ULL), query(width * MaxBatch * 2), output(query.size_bytes());
  DeviceBuffer sink(MaxBatch * bytes / 16384 * sizeof(unsigned));
  for (auto* buf : {&cache, &query}) {
    const int n = static_cast<int>(buf->size_bytes() / 2);
    initialize<<<(n + 255) / 256, 256, 0, s>>>(buf->data_as<__half>(), n);
    BARYTE_CUDA_CHECK_LAST();
  }
  auto* keys = cache.data_as<__half>();
  PagedAttentionF16 p{query.data_as<__half>(), {keys, keys + plane, blocks, kv},
                      tables.data_as<int>(), lengths.data_as<int>(), nullptr,
                      output.data_as<__half>(), 1, q, 1, pages};
  auto set = [&](int b, int v) {
    p.sequences = p.tokens = b;
    p.variant = static_cast<PagedAttentionVariant>(v);
  };
  std::size_t size = 0;
  for (int b = 1; b <= MaxBatch; ++b) {
    for (int v = 0; v < 4; ++v) {
      set(b, v);
      size = std::max(size, paged_attention_workspace_bytes(p));
    }
  }
  DeviceBuffer tmp(size);
  auto launch = [&] { launch_paged_attention_f16(p, tmp.data(), size, s); };
  auto read = [&](int b) {
    read_only<<<static_cast<unsigned>(bytes * b / 16384), 256, 0, s>>>(
        cache.data_as<uint4>(), sink.data_as<unsigned>());
    BARYTE_CUDA_CHECK_LAST();
  };

  Graph graphs[MaxBatch][5];
  std::vector<std::pair<int, int>> order;
  for (int b = 1; b <= MaxBatch; ++b) {
    if (mode == "--profile" && b != 1 && b != MaxBatch) continue;
    std::vector<__half> ref(b * width), actual(b * width);
    for (int v = 0; v <= 4; ++v) {
      if (mha && (v == 1 || v == 2)) continue;
      if ((mode == "--quick" || mode == "--trace") && v < 3) continue;
      auto& graph = graphs[b - 1][v];
      if (v == 4) {
        graph.capture(s, [&] { read(b); });
      } else {
        set(b, v);
        graph.capture(s, launch);
        BARYTE_CUDA_CHECK(cudaGraphLaunch(graph.exec, s));
        stream.synchronize();
        output.copy_to_host(actual.data(), actual.size() * sizeof(__half));
        if (v == 0) ref = actual;
        else if (mode != "--quick" && mode != "--trace") check(actual, ref, width);
      }
      order.emplace_back(b, v);
    }
  }
  if (mode == "--profile" || mode == "--trace") {
    BARYTE_CUDA_CHECK(cudaProfilerStart());
    for (const auto& [b, v] : order) {
      if (v == 4) continue;
      set(b, v);
      if (mode == "--profile") launch();
      else for (int i = 0; i < 10; ++i)
        BARYTE_CUDA_CHECK(cudaGraphLaunch(graphs[b - 1][v].exec, s));
    }
    stream.synchronize();
    BARYTE_CUDA_CHECK(cudaProfilerStop());
    return;
  }

  const auto start = std::chrono::steady_clock::now();
  do {
    read(MaxBatch);
    stream.synchronize();
  } while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(750));

  CudaEvent begin, end;
  for (int i = -5; i < samples; ++i) {
    std::shuffle(order.begin(), order.end(), rng);
    for (const auto& [b, v] : order) {
      auto& graph = graphs[b - 1][v];
      flush.flush(s);
      begin.record(s);
      BARYTE_CUDA_CHECK(cudaGraphLaunch(graph.exec, s));
      end.record(s);
      end.synchronize();
      if (i >= 0) graph.samples.push_back(CudaEvent::elapsed_ms(begin, end));
    }
  }
  std::sort(order.begin(), order.end());
  for (auto& row : graphs)
    for (auto& graph : row) std::sort(graph.samples.begin(), graph.samples.end());
  std::printf("heads,length,batch,variant,median_us,p95_us,GB_s,peak_pct,read_GB_s,read_pct,TFLOPS\n");
  for (const auto& [b, v] : order) {
    const auto& data = graphs[b - 1][v].samples;
    const double ms = compute_percentile(data, 0.5);
    const double base = compute_percentile(graphs[b - 1][4].samples, 0.5);
    const auto metrics = evaluate_roofline(ms, b * bytes, v == 4 ? 0 : 4.0 * b * length * q * D, spec);
    std::printf("%s,%d,%d,%s,%.3f,%.3f,%.3f,%.2f,%.3f,%.2f,%.4f\n",
                mha ? "16:16" : "32:4", length, b, v == 4 ? "read" : v == 0 ? "v0" :
                v == 1 ? "v1" : v == 2 ? "v2" : "v3", ms * 1000, compute_percentile(data, 0.95) * 1000,
                metrics.achieved_bw_gbps, metrics.pct_peak_dram_bw, b * bytes / (base * 1e6),
                100 * base / ms, metrics.achieved_tflops);
  }
}

}  // namespace

int main(int argc, char** argv) try {
  const std::string mode = argc > 1 ? argv[1] : "--sweep";
  const std::string model = argc > 2 ? argv[2] : "gqa";
  const int length = argc > 3 ? std::stoi(argv[3]) : 32768;
  const int samples = argc > 4 ? std::stoi(argv[4]) : 51;
  const unsigned seed = argc > 5 ? std::stoul(argv[5]) : 4301;
  if ((mode != "--sweep" && mode != "--quick" && mode != "--profile" && mode != "--trace") ||
      (model != "mha" && model != "gqa") || length < 16 || length > 32768 ||
      length % 16 || samples < 1 || argc > 6)
    throw std::invalid_argument("Usage: baryte_bench_paged_attention [--sweep|--quick|--profile|--trace]"
                                " [gqa|mha] [length] [samples] [seed]");
  run(model == "mha", length, samples, seed, mode);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
