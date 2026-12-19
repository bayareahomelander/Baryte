// Decode comparison at identical cache addresses. Each sequence has one
// physical page with 15 history tokens, so reference attention can consume
// both layouts directly. Only the two auxiliary sequences change.
#include <cuda_profiler_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/attention/ref_attention.h"
#include "kernels/elementwise/fused_norm.h"
#include "kernels/elementwise/qk_norm.h"
#include "kernels/elementwise/rmsnorm.h"
#include "kernels/elementwise/vector_add.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/moe/moe_forward.h"
#include "micro/bench_harness.h"
#include "runtime/kv_cache/paged_kv_pool.h"

namespace {

using namespace baryte;
using namespace baryte::kernels;
using namespace baryte::bench;

constexpr int H = 2048, D = 128, Page = 16;
constexpr float eps = 1e-6f;
constexpr auto mode = MoeDownReduceMode::kDeterministic;
constexpr int samples = 101;

struct Graph {
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};

  template <class Function>
  Graph(cudaStream_t stream, Function run) {
    run();  // Initialize libraries before capture.
    BARYTE_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    run();
    BARYTE_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  }

  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  ~Graph() {
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }

  void launch(cudaStream_t stream) const { BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, stream)); }
};

__device__ unsigned mix(unsigned v) {
  v = (v ^ (v >> 16)) * 0x7feb352du;
  v = (v ^ (v >> 15)) * 0x846ca68bu;
  return v ^ (v >> 16);
}

__global__ void initialize(__half* dst, int n, unsigned seed, float offset, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto v = mix(i + seed);
  dst[i] = __float2half(offset + scale * (static_cast<float>(v) * 0x1p-31f - 1.0f));
}

__global__ void initialize_int4(std::uint32_t* dst, int words, unsigned seed) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < words) dst[i] = mix(i + seed);
}

void check_layer(const std::vector<__half>& ref, const std::vector<__half>& out) {
  for (std::size_t row = 0; row < out.size(); row += H) {
    double xx = 0, yy = 0, xy = 0, error = 0;
    for (int i = 0; i < H; ++i) {
      const double x = __half2float(ref[row + i]), y = __half2float(out[row + i]);
      if (!std::isfinite(x) || !std::isfinite(y) || std::abs(x - y) > 1e-3 + 5e-3 * std::abs(x))
        throw std::runtime_error("Decode layer elementwise parity failed");
      xx += x * x;
      yy += y * y;
      xy += x * y;
      error += (x - y) * (x - y);
    }
    if (error > 4e-6 * xx || xy < 0.9999 * std::sqrt(xx * yy))
      throw std::runtime_error("Decode layer per-token parity failed");
  }
}

void measure(bool per_head, int t, const std::string& option, CudaStream& stream,
             L2CacheFlusher& flush, const RooflineSpec& spec) {
  // Identical weights, activations and replay order for a trace and a sweep.
  std::mt19937 random(4202 + t + 1000 * per_head);
  const auto s = stream.get();
  const int q = per_head ? 32 : 16, kv = per_head ? 4 : 16;
  const int e = per_head ? 128 : 64, inter = per_head ? 768 : 1024;
  const int qd = q * D, kd = kv * D, stride = qd + 2 * kd;
  const char* name = per_head ? "qwen3" : "olmoe";
  const bool trace = option == "--trace";
  auto tensor = [&](int n, float offset = 0, float scale = 1) {
    DeviceBuffer result(n * sizeof(__half));
    initialize<<<(n + 255) / 256, 256, 0, s>>>(result.data_as<__half>(), n, random(), offset, scale);
    BARYTE_CUDA_CHECK_LAST();
    return result;
  };

  PagedKVCacheManager mgr({t, t, Page});
  PagedKVPool pool(mgr, 1, kv, t);
  std::vector<PagedKVPool::Row> batch;
  for (int i = 0; i < t; ++i) {
    BARYTE_CHECK(mgr.allocate(i, Page) && mgr.slot(i, Page - 1) == (i + 1) * Page - 1,
                 "Expected one page per sequence");
    batch.push_back({i, 1});
  }
  BARYTE_CHECK(pool.try_upload(batch, s), "Initial metadata upload failed");
  const int cache_elements = 2 * t * Page * kd;
  initialize<<<(cache_elements + 255) / 256, 256, 0, s>>>(pool.data(), cache_elements, random(), 0, 1);
  BARYTE_CUDA_CHECK_LAST();
  const auto cache = pool.layer(0);
  const std::vector<std::int64_t> positions(t, Page - 1);
  DeviceBuffer pos(t * sizeof(std::int64_t));
  pos.copy_from_host(positions.data(), pos.size_bytes());
  DeviceBuffer cos(Page * D / 2 * sizeof(float)), sin(cos.size_bytes());
  RopeTablesView tables{cos.data_as<float>(), sin.data_as<float>(), Page, D, per_head ? 1e6 : 1e4};
  launch_build_rope_tables_f32(cos.data_as<float>(), sin.data_as<float>(), Page, D,
                               tables.rope_theta, s);
  auto input = tensor(t * H), projected = tensor(t * H), qkv = tensor(t * stride);
  auto iw = tensor(H, 1, 0.1f), post = tensor(H, 1, 0.1f);
  auto qw = tensor(per_head ? D : qd, 1, 0.1f), kw = tensor(per_head ? D : kd, 1, 0.1f);
  DeviceBuffer sum(t * H * 2), norm(t * H * 2), query(t * qd * 2);
  auto* x = input.data_as<__half>();
  auto* proj = projected.data_as<__half>();
  auto* w = post.data_as<__half>();
  auto* residual = sum.data_as<__half>();
  auto* y = norm.data_as<__half>();
  auto* packed = qkv.data_as<__half>();
  QKNormRopeScatterF16 args{packed, stride, qw.data_as<__half>(), kw.data_as<__half>(),
                            pos.data_as<std::int64_t>(), tables, pool.slot_mapping(), cache,
                            query.data_as<__half>(), t, q, eps, per_head};

  auto rms = [&] { launch_residual_rmsnorm_f16(proj, x, w, residual, y, t, H, eps, s); };
  auto scatter = [&] { launch_qk_norm_rope_scatter_f16(args, s); };
  if (option == "--profile") {
    rms();
    scatter();
    stream.synchronize();
    return;
  }

  if (!trace) {
    // Logical tensor bytes, counting shared weights and tables once. Counts
    // are effective bandwidth, not physical DRAM traffic. Exclude rsqrt.
    auto micro = [&](const char* op, std::size_t bytes, double flops, auto run) {
      BenchConfig cfg{op, name, 15, samples, true, bytes, flops};
      const auto r = run_benchmark(cfg, spec, flush, stream, [&](cudaStream_t) { run(); });
      std::printf("%s B=%d %s median_us=%.3f p95_us=%.3f GB/s=%.3f peak_pct=%.2f TFLOPS=%.6f\n",
                  name, t, op, r.median_ms * 1e3, r.p95_ms * 1e3, r.roofline.achieved_bw_gbps,
                  r.roofline.pct_peak_dram_bw, r.roofline.achieved_tflops);
    };
    micro("residual", (4 * t + 1) * H * 2, 5.0 * t * H, rms);
    micro("scatter", 4 * t * stride + 2 * (per_head ? 2 * D : qd + kd) + 12 * t + 4 * D,
          7.0 * t * (qd + kd), scatter);
  }

  // Synthetic full-width layer. Both graphs share FP16 projections, FP32
  // online-softmax attention, top-8 routing and deterministic grouped W4A16.
  CublasHandle blas;
  auto qkv_w = tensor(stride * H, 0, 0.03f), o_w = tensor(H * qd, 0, 0.02f);
  auto router = tensor(e * H, 0, 0.03f);
  const int elements = e * H * inter;
  DeviceBuffer gu(elements), down(elements / 2);
  for (auto* buffer : {&gu, &down}) {
    const auto words = static_cast<int>(buffer->size_bytes() / sizeof(std::uint32_t));
    initialize_int4<<<(words + 255) / 256, 256, 0, s>>>(
        buffer->data_as<std::uint32_t>(), words, random());
    BARYTE_CUDA_CHECK_LAST();
  }
  auto gs = tensor(2 * elements / 128, 0.004f, 0.001f);
  auto ds = tensor(elements / 128, 0.004f, 0.001f);
  DeviceBuffer ws(moe_w4a16_forward_workspace_bytes(t, e, H, inter, mode));
  DeviceBuffer attn(t * qd * 2), mlp(t * H * 2), output(t * H * 2);
  auto* a = attn.data_as<__half>();
  auto* m = mlp.data_as<__half>();

  auto layer = [&](bool fused) {
    launch_rmsnorm_f16(x, iw.data_as<__half>(), y, t, H, eps, s);
    launch_cublas_linear_f16(blas.get(), y, qkv_w.data_as<__half>(), nullptr, packed, t, stride, H, s);
    if (fused) {
      scatter();
    } else {
      auto* k = packed + qd;
      launch_qk_norm_f16(packed, k, args.q_weight, args.k_weight, packed, k, t, q, kv, D, eps,
                         per_head, s, stride, stride);
      launch_rope_with_tables_f16(packed, k, args.positions, tables.cos_table, tables.sin_table,
                                  Page, packed, k, t, q, kv, D, D, s, stride, stride);
      launch_kv_cache_append_f16(k, k + kd, cache.keys, cache.values, t, 1, kv, D, Page - 1, Page,
                                 s, stride);
    }
    launch_ref_decode_attention_f16(fused ? args.q_out : packed, cache.keys, cache.values, a,
                                    t, Page, Page, q, kv, D, 0, s, fused ? qd : stride);
    launch_cublas_linear_f16(blas.get(), a, o_w.data_as<__half>(), nullptr, proj, t, H, qd, s);
    if (fused) {
      rms();
    } else {
      launch_vector_add_f16(x, proj, residual, t * H, s);
      launch_rmsnorm_f16(residual, w, y, t, H, eps, s);
    }
    launch_moe_w4a16_forward(
        {y, router.data_as<__half>(), gu.data_as<std::uint32_t>(), gs.data_as<__half>(), nullptr,
         down.data_as<std::uint32_t>(), ds.data_as<__half>(), nullptr, m, ws.data(), ws.size_bytes(),
         t, e, H, inter, per_head, mode}, s);
    launch_vector_add_f16(residual, m, output.data_as<__half>(), t * H, s);
  };

  Graph baseline(s, [&] { layer(false); });
  Graph fused(s, [&] { layer(true); });
  auto evaluate = [&](const Graph& g) {
    std::vector<__half> result(t * H);
    g.launch(s);
    stream.synchronize();
    output.copy_to_host(result.data(), output.size_bytes());
    return result;
  };
  const auto ref = evaluate(baseline);
  check_layer(ref, evaluate(fused));

  std::array<std::vector<double>, 2> times;
  CudaEvent start, stop;
  for (int i = 0; i < 24; ++i) {
    baseline.launch(s);
    fused.launch(s);
  }
  stream.synchronize();
  if (trace) BARYTE_CUDA_CHECK(cudaProfilerStart());
  for (int i = 0; i < samples; ++i) {
    const int first = random() & 1;
    for (int variant : {first, first ^ 1}) {
      flush.flush(s);
      if (!trace) start.record(s);
      (variant ? fused : baseline).launch(s);
      if (!trace) {
        stop.record(s);
        stop.synchronize();
        times[variant].push_back(CudaEvent::elapsed_ms(start, stop) * 1000.0);
      }
    }
  }
  stream.synchronize();
  if (trace) {
    BARYTE_CUDA_CHECK(cudaProfilerStop());
    return;
  }
  for (int i : {0, 1}) {
    auto& v = times[i];
    std::sort(v.begin(), v.end());
    std::printf("%s B=%d layer_%s median_us=%.3f p95_us=%.3f\n", name, t,
                i ? "fused" : "unfused", compute_percentile(v, 0.5), compute_percentile(v, 0.95));
  }
}

}  // namespace

int main(int argc, char** argv) try {
  const std::string option = argc > 1 ? argv[1] : "";
  if (argc != 1 && !(argc == 2 && option == "--profile") &&
      !(argc == 4 && option == "--trace" &&
        (std::string(argv[2]) == "olmoe" || std::string(argv[2]) == "qwen3"))) {
    throw std::invalid_argument("Usage: baryte_bench_fused_norm [--profile | --trace olmoe|qwen3 B]");
  }
  CudaStream stream;
  auto spec = RooflineSpec::from_device_info(query_device_info());
  L2CacheFlusher flush(spec.l2_cache_bytes, 64u << 20);
  std::mt19937 random(4202);
  auto probe = [&](int warmup) {
    BenchConfig cfg{"read", "64MiB", warmup, 51, false, flush.size_bytes(), 0.0};
    const auto r = run_benchmark(cfg, spec, flush, stream, [&](cudaStream_t s) { flush.flush(s); });
    std::printf("read_GB/s=%.3f peak_GB/s=%.3f\n", r.roofline.achieved_bw_gbps,
                spec.peak_dram_bw_gbps);
  };
  if (option != "--profile") probe(500);
  if (option == "--trace") {
    const int t = std::stoi(argv[3]);
    if (t < 1 || t > 128) throw std::invalid_argument("B must be in [1, 128]");
    measure(std::string(argv[2]) == "qwen3", t, option, stream, flush, spec);
  } else {
    std::vector<std::pair<bool, int>> cases;
    for (bool per_head : {true, false})
      for (int t : {1, 8, 32, 128}) cases.emplace_back(per_head, t);
    std::shuffle(cases.begin(), cases.end(), random);
    for (auto [per_head, t] : cases)
      measure(per_head, t, option, stream, flush, spec);
    if (option.empty()) probe(50);
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
