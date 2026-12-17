#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "core/device_info.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/w4a16/w4a16_gemm.h"
#include "kernels/w4a16/w4a16_gemv.h"
#include "kernels/w4a16/w4a16_layout.h"
#include "kernels/w4a16/w4a16_ref.h"
#include "micro/bench_harness.h"

namespace {

using baryte::kernels::W4A16GemmVariant;
using baryte::kernels::W4A16PackedShape;

constexpr int kStreamBlockSize = 256;

__global__ void read_only_stream_uint4_kernel(const uint4* __restrict__ src,
                                              std::uint32_t* __restrict__ sink,
                                              std::size_t n_vec) {
  const std::size_t total_blocks = static_cast<std::size_t>(gridDim.x);
  constexpr std::size_t kAlignVec = 256ULL;
  const std::size_t raw_chunk = (n_vec + total_blocks - 1) / total_blocks;
  const std::size_t chunk_vec = ((raw_chunk + kAlignVec - 1) / kAlignVec) * kAlignVec;
  const std::size_t start = static_cast<std::size_t>(blockIdx.x) * chunk_vec;
  if (start >= n_vec) {
    return;
  }
  const std::size_t end = (start + chunk_vec < n_vec) ? (start + chunk_vec) : n_vec;

  std::uint32_t acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
  std::size_t idx = start + static_cast<std::size_t>(threadIdx.x);
  const std::size_t step = static_cast<std::size_t>(blockDim.x);
  const std::size_t step4 = step * 4;
  for (; idx + step * 3 < end; idx += step4) {
    const uint4 v0 = src[idx];
    const uint4 v1 = src[idx + step];
    const uint4 v2 = src[idx + step * 2];
    const uint4 v3 = src[idx + step * 3];
    acc0 ^= v0.x ^ v0.y ^ v0.z ^ v0.w;
    acc1 ^= v1.x ^ v1.y ^ v1.z ^ v1.w;
    acc2 ^= v2.x ^ v2.y ^ v2.z ^ v2.w;
    acc3 ^= v3.x ^ v3.y ^ v3.z ^ v3.w;
  }
  for (; idx < end; idx += step) {
    const uint4 v = src[idx];
    acc0 ^= v.x ^ v.y ^ v.z ^ v.w;
  }

  const std::uint32_t reduced = acc0 ^ acc1 ^ acc2 ^ acc3;
  if (reduced == 0xDEADBEEFu && threadIdx.x == 0 && blockIdx.x == 0) {
    sink[0] = reduced;
  }
}

void launch_read_only_stream(const baryte::DeviceBuffer& src, baryte::DeviceBuffer& sink,
                             std::size_t bytes, int sm_count, cudaStream_t stream) {
  const std::size_t n_vec = bytes / sizeof(uint4);
  if (n_vec == 0) {
    return;
  }
  const std::size_t work_items = (std::max)(std::size_t{1}, (n_vec + 3) / 4);
  const std::size_t needed_blocks = (work_items + kStreamBlockSize - 1) / kStreamBlockSize;
  const std::size_t target_blocks = static_cast<std::size_t>((std::max)(1, sm_count)) * 16ULL;
  const int grid_x = static_cast<int>((std::min)(needed_blocks, target_blocks));
  read_only_stream_uint4_kernel<<<grid_x, kStreamBlockSize, 0, stream>>>(
      src.data_as<uint4>(), sink.data_as<std::uint32_t>(), n_vec);
  BARYTE_CUDA_CHECK_LAST();
}

struct GemmBenchCase {
  std::string label;
  std::int64_t m;
  std::int64_t n;
  std::int64_t k;
};

struct GemmBenchRow {
  GemmBenchCase spec;
  baryte::bench::BenchResult w4a16;
  baryte::bench::BenchResult cublas_fp16;
  baryte::bench::BenchResult gemv_w4a16;
  bool has_cublas{false};
  bool has_gemv{false};
  int split_k{1};
  double pct_streaming_bw{0.0};
  double speedup_vs_cublas{0.0};
  double max_token_rel_rmse{0.0};
  double cosine_sim{1.0};
};

struct LadderRow {
  GemmBenchCase spec;
  baryte::bench::BenchResult variants[4];
  baryte::bench::BenchResult cublas_fp16;
  bool has_cublas{false};
  int v3_split_k{1};
  double v3_pct_stream{0.0};
  double v3_speedup_vs_v0{0.0};
  double v3_speedup_vs_cublas{0.0};
};

bool parse_int(std::string_view text, int& out) {
  if (text.empty()) {
    return false;
  }
  std::string str(text);
  char* end = nullptr;
  const long val = std::strtol(str.c_str(), &end, 10);
  if (end == str.c_str() || *end != '\0') {
    return false;
  }
  out = static_cast<int>(val);
  return true;
}

bool parse_i64(std::string_view text, std::int64_t& out) {
  if (text.empty()) {
    return false;
  }
  std::string str(text);
  char* end = nullptr;
  const long long val = std::strtoll(str.c_str(), &end, 10);
  if (end == str.c_str() || *end != '\0') {
    return false;
  }
  out = static_cast<std::int64_t>(val);
  return true;
}

bool parse_variant(std::string_view text, W4A16GemmVariant& out) {
  if (text == "auto") {
    out = W4A16GemmVariant::kAuto;
    return true;
  }
  if (text == "v0" || text == "v0_naive") {
    out = W4A16GemmVariant::kV0Naive;
    return true;
  }
  if (text == "v1" || text == "v1_swizzle") {
    out = W4A16GemmVariant::kV1Swizzle;
    return true;
  }
  if (text == "v2" || text == "v2_async_pipe") {
    out = W4A16GemmVariant::kV2AsyncPipe;
    return true;
  }
  if (text == "v3" || text == "v3_splitk") {
    out = W4A16GemmVariant::kV3SplitK;
    return true;
  }
  return false;
}

void print_usage(const char* argv0) {
  std::cout
      << "Usage: " << (argv0 ? argv0 : "baryte_bench_w4a16_gemm") << " [options]\n"
      << "Options:\n"
      << "  --variant <auto|v0|v1|v2|v3|ladder|linear>  Variant, ladder, or auto GEMV/GEMM dispatcher (default: auto)\n"
      << "  --split-k <int>               Explicit Split-K override (0 = heuristic, default: 0)\n"
      << "  --asym                        Use asymmetric W4A16_ASYM (default: symmetric)\n"
      << "  --bias                        Include FP16 bias addition\n"
      << "  --suite <default|crossover|ncu|full>  Shape suite (default: default)\n"
      << "  --m <int> --n <int> --k <int> Single custom shape (overrides --suite)\n"
      << "  --compare-gemv                Also benchmark D2.2 w4a16_gemv for M <= 16 crossover\n"
      << "  --warmup <int>                Warmup iterations (default: 15)\n"
      << "  --iters <int>                 Measured iterations (default: 50)\n"
      << "  --no-flush                    Disable L2 cache flushing between iterations\n"
      << "  --no-cublas                   Skip cuBLAS FP16 baseline (useful for ncu)\n"
      << "  --no-stream-ceiling           Skip read-only streaming DRAM ceiling probe\n"
      << "  --no-verify                   Skip host numerical parity check (useful for ncu)\n"
      << "  --seed <int>                  Shuffle seed (default: 2026)\n"
      << "  --json                        Emit JSON report\n"
      << "  -h, --help                    Show this help message\n";
}

struct ParitySummary {
  double max_token_rel_rmse{0.0};
  double cosine_sim{1.0};
  bool all_finite{true};
};

ParitySummary check_parity_cpu(const std::vector<__half>& act, const std::vector<__half>& ref,
                               std::int64_t m, std::int64_t n) {
  ParitySummary p{};
  double dot = 0.0, na = 0.0, nr = 0.0;
  for (std::int64_t row = 0; row < m; ++row) {
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (std::int64_t col = 0; col < n; ++col) {
      const std::size_t idx = static_cast<std::size_t>(row * n + col);
      const double a = static_cast<double>(__half2float(act[idx]));
      const double r = static_cast<double>(__half2float(ref[idx]));
      if (!std::isfinite(a) || !std::isfinite(r)) {
        p.all_finite = false;
      }
      const double d = a - r;
      sq_err += d * d;
      sq_ref += r * r;
      dot += a * r;
      na += a * a;
      nr += r * r;
    }
    const double rmse_t = std::sqrt(sq_err / static_cast<double>(n));
    const double rms_t = std::sqrt(sq_ref / static_cast<double>(n));
    const double rel = rmse_t / (std::max)(rms_t, 1e-6);
    p.max_token_rel_rmse = (std::max)(p.max_token_rel_rmse, rel);
  }
  const double denom = std::sqrt(na) * std::sqrt(nr);
  p.cosine_sim = (denom > 0.0) ? (dot / denom) : ((na == 0.0 && nr == 0.0) ? 1.0 : 0.0);
  return p;
}

std::vector<GemmBenchCase> build_suite(const std::string& suite_name) {
  if (suite_name == "crossover") {
    return {
        {"OLMoE_qkv_M1", 1, 6144, 2048},
        {"OLMoE_qkv_M2", 2, 6144, 2048},
        {"OLMoE_qkv_M4", 4, 6144, 2048},
        {"OLMoE_qkv_M8", 8, 6144, 2048},
        {"OLMoE_qkv_M12", 12, 6144, 2048},
        {"OLMoE_qkv_M16", 16, 6144, 2048},
        {"OLMoE_qkv_M32", 32, 6144, 2048},
        {"Qwen3_o_M4", 4, 2048, 4096},
        {"Qwen3_o_M8", 8, 2048, 4096},
        {"Qwen3_o_M16", 16, 2048, 4096},
        {"Qwen3_exp_g_M4", 4, 768, 2048},
        {"Qwen3_exp_g_M8", 8, 768, 2048},
        {"Qwen3_exp_g_M16", 16, 768, 2048},
    };
  }
  if (suite_name == "ncu") {
    return {
        {"OLMoE_qkv_M16", 16, 6144, 2048},
        {"OLMoE_qkv_M64", 64, 6144, 2048},
        {"OLMoE_qkv_M512", 512, 6144, 2048},
        {"Qwen3_o_M16", 16, 2048, 4096},
        {"Qwen3_exp_g_M16", 16, 768, 2048},
    };
  }
  if (suite_name == "full") {
    return {
        // OLMoE fused QKV across M = 8..512
        {"OLMoE_qkv_M8", 8, 6144, 2048},
        {"OLMoE_qkv_M16", 16, 6144, 2048},
        {"OLMoE_qkv_M32", 32, 6144, 2048},
        {"OLMoE_qkv_M64", 64, 6144, 2048},
        {"OLMoE_qkv_M128", 128, 6144, 2048},
        {"OLMoE_qkv_M512", 512, 6144, 2048},
        // OLMoE o_proj & expert shapes
        {"OLMoE_o_M16", 16, 2048, 2048},
        {"OLMoE_o_M64", 64, 2048, 2048},
        {"OLMoE_o_M512", 512, 2048, 2048},
        {"OLMoE_exp_g_M16", 16, 1024, 2048},
        {"OLMoE_exp_g_M64", 64, 1024, 2048},
        // Qwen3-30B-A3B QKV, o_proj (large K, narrow N -> Split-K showcase), expert shapes
        {"Qwen3_qkv_M16", 16, 5120, 2048},
        {"Qwen3_qkv_M64", 64, 5120, 2048},
        {"Qwen3_qkv_M512", 512, 5120, 2048},
        {"Qwen3_o_M8", 8, 2048, 4096},
        {"Qwen3_o_M16", 16, 2048, 4096},
        {"Qwen3_o_M32", 32, 2048, 4096},
        {"Qwen3_o_M64", 64, 2048, 4096},
        {"Qwen3_o_M512", 512, 2048, 4096},
        {"Qwen3_exp_g_M16", 16, 768, 2048},
        {"Qwen3_exp_g_M32", 32, 768, 2048},
        {"Qwen3_exp_d_M16", 16, 2048, 768},
        // >L2 matrix (> 24 MiB) & unfavorable small shape
        {"Large_12288x4096_M16", 16, 12288, 4096},
        {"Large_12288x4096_M64", 64, 12288, 4096},
        {"Large_12288x4096_M512", 512, 12288, 4096},
        {"Unfav_768x768_M16", 16, 768, 768},
    };
  }
  // default suite
  return {
      {"OLMoE_qkv_M8", 8, 6144, 2048},
      {"OLMoE_qkv_M16", 16, 6144, 2048},
      {"OLMoE_qkv_M32", 32, 6144, 2048},
      {"OLMoE_qkv_M64", 64, 6144, 2048},
      {"OLMoE_qkv_M128", 128, 6144, 2048},
      {"OLMoE_qkv_M512", 512, 6144, 2048},
      {"Qwen3_o_M16", 16, 2048, 4096},
      {"Qwen3_o_M32", 32, 2048, 4096},
      {"Qwen3_o_M512", 512, 2048, 4096},
      {"Qwen3_exp_g_M16", 16, 768, 2048},
      {"OLMoE_exp_g_M16", 16, 1024, 2048},
      {"Large_12288x4096_M16", 16, 12288, 4096},
      {"Large_12288x4096_M512", 512, 12288, 4096},
  };
}

}  // namespace

int main(int argc, char** argv) {
  W4A16GemmVariant variant = W4A16GemmVariant::kAuto;
  bool run_ladder = false;
  bool run_linear_dispatcher = false;
  int split_k_override = 0;
  bool has_zero_point = false;
  bool with_bias = false;
  std::string suite_name = "default";
  std::int64_t custom_m = -1;
  std::int64_t custom_n = -1;
  std::int64_t custom_k = -1;
  bool compare_gemv = false;
  int warmup_iters = 15;
  int measure_iters = 50;
  bool flush_l2 = true;
  bool run_cublas = true;
  bool run_stream_ceiling = true;
  bool verify_parity = true;
  int shuffle_seed = 2026;
  bool emit_json = false;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "--variant" && i + 1 < argc) {
      const std::string_view vstr(argv[++i]);
      if (vstr == "ladder") {
        run_ladder = true;
      } else if (vstr == "linear") {
        run_linear_dispatcher = true;
      } else if (!parse_variant(vstr, variant)) {
        std::cerr << "Invalid --variant value.\n";
        return 1;
      }
    } else if (arg == "--split-k" && i + 1 < argc) {
      if (!parse_int(argv[++i], split_k_override) || split_k_override < 0) {
        std::cerr << "Invalid --split-k value.\n";
        return 1;
      }
    } else if (arg == "--asym") {
      has_zero_point = true;
    } else if (arg == "--bias") {
      with_bias = true;
    } else if (arg == "--suite" && i + 1 < argc) {
      suite_name = argv[++i];
      if (suite_name != "default" && suite_name != "crossover" && suite_name != "ncu" &&
          suite_name != "full") {
        std::cerr << "Invalid --suite value: " << suite_name << '\n';
        return 1;
      }
    } else if (arg == "--m" && i + 1 < argc) {
      if (!parse_i64(argv[++i], custom_m) || custom_m <= 0) {
        std::cerr << "Invalid --m value.\n";
        return 1;
      }
    } else if (arg == "--n" && i + 1 < argc) {
      if (!parse_i64(argv[++i], custom_n) || custom_n <= 0) {
        std::cerr << "Invalid --n value.\n";
        return 1;
      }
    } else if (arg == "--k" && i + 1 < argc) {
      if (!parse_i64(argv[++i], custom_k) || custom_k <= 0) {
        std::cerr << "Invalid --k value.\n";
        return 1;
      }
    } else if (arg == "--compare-gemv") {
      compare_gemv = true;
    } else if (arg == "--warmup" && i + 1 < argc) {
      if (!parse_int(argv[++i], warmup_iters) || warmup_iters < 0) {
        std::cerr << "Invalid --warmup value.\n";
        return 1;
      }
    } else if (arg == "--iters" && i + 1 < argc) {
      if (!parse_int(argv[++i], measure_iters) || measure_iters < 1) {
        std::cerr << "Invalid --iters value.\n";
        return 1;
      }
    } else if (arg == "--no-flush") {
      flush_l2 = false;
    } else if (arg == "--no-cublas") {
      run_cublas = false;
    } else if (arg == "--no-stream-ceiling") {
      run_stream_ceiling = false;
    } else if (arg == "--no-verify") {
      verify_parity = false;
    } else if (arg == "--seed" && i + 1 < argc) {
      if (!parse_int(argv[++i], shuffle_seed)) {
        std::cerr << "Invalid --seed value.\n";
        return 1;
      }
    } else if (arg == "--json") {
      emit_json = true;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << '\n';
      print_usage(argv[0]);
      return 1;
    }
  }

  try {
    const baryte::DeviceInfo info = baryte::query_device_info(0);
    const baryte::bench::RooflineSpec spec = baryte::bench::RooflineSpec::from_device_info(info);
    baryte::bench::L2CacheFlusher flusher(info.l2_cache_bytes);
    baryte::CudaStream stream;
    baryte::kernels::CublasHandle cublas_handle;
    cublas_handle.set_stream(stream.get());

    if (run_stream_ceiling && warmup_iters > 0) {
      baryte::DeviceBuffer d_wake(32ULL * 1024ULL * 1024ULL);
      baryte::DeviceBuffer d_wake_sink(sizeof(std::uint32_t));
      d_wake.zero_async(stream.get());
      d_wake_sink.zero_async(stream.get());
      const auto t0 = std::chrono::steady_clock::now();
      while (std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - t0)
                 .count() < 750) {
        launch_read_only_stream(d_wake, d_wake_sink, d_wake.size_bytes(),
                                info.multiprocessor_count, stream.get());
        stream.synchronize();
      }
    }

    double measured_stream_bw_64 = 0.0;
    double measured_stream_bw_128 = 0.0;
    if (run_stream_ceiling) {
      baryte::DeviceBuffer d_sink(sizeof(std::uint32_t));
      d_sink.zero_async(stream.get());
      const std::size_t probe_sizes[2] = {
          64ULL * 1024ULL * 1024ULL,
          128ULL * 1024ULL * 1024ULL,
      };
      double probe_bws[2] = {0.0, 0.0};
      for (int p = 0; p < 2; ++p) {
        baryte::DeviceBuffer d_buf(probe_sizes[p]);
        d_buf.zero_async(stream.get());
        stream.synchronize();
        baryte::bench::BenchConfig cfg{};
        cfg.name = "read_only_stream_uint4";
        cfg.shape = std::to_string(probe_sizes[p] / (1024ULL * 1024ULL)) + "MiB";
        cfg.warmup_iters = (std::max)(warmup_iters, 5);
        cfg.measure_iters = (std::max)(measure_iters, 20);
        cfg.flush_l2 = flush_l2;
        cfg.bytes_moved = probe_sizes[p];
        cfg.flops = 0.0;
        const auto res = baryte::bench::run_benchmark(
            cfg, spec, flusher, stream, [&](cudaStream_t s) {
              launch_read_only_stream(d_buf, d_sink, probe_sizes[p], info.multiprocessor_count, s);
            });
        probe_bws[p] = res.roofline.achieved_bw_gbps;
      }
      measured_stream_bw_64 = probe_bws[0];
      measured_stream_bw_128 = probe_bws[1];
    }
    const double streaming_ceiling_gbps =
        (measured_stream_bw_128 > 0.0) ? (std::max)(measured_stream_bw_64, measured_stream_bw_128)
                                       : 174.0;

    std::vector<GemmBenchCase> cases;
    if (custom_m > 0 || custom_n > 0 || custom_k > 0) {
      BARYTE_CHECK(custom_m > 0 && custom_n > 0 && custom_k > 0,
                   "Custom shape requires all of --m, --n, and --k");
      cases.push_back({"custom", custom_m, custom_n, custom_k});
    } else {
      cases = build_suite(suite_name);
    }

    std::vector<std::size_t> order(cases.size());
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937 shuffle_rng(static_cast<std::uint32_t>(shuffle_seed));
    std::shuffle(order.begin(), order.end(), shuffle_rng);

    std::vector<GemmBenchRow> rows(cases.size());
    std::vector<LadderRow> ladder_rows(run_ladder ? cases.size() : 0u);
    const W4A16GemmVariant kLadderVariants[4] = {
        W4A16GemmVariant::kV0Naive,
        W4A16GemmVariant::kV1Swizzle,
        W4A16GemmVariant::kV2AsyncPipe,
        W4A16GemmVariant::kV3SplitK,
    };

    for (std::size_t run_idx = 0; run_idx < order.size(); ++run_idx) {
      const std::size_t c_idx = order[run_idx];
      const GemmBenchCase& c = cases[c_idx];

      const W4A16PackedShape shape =
          baryte::kernels::compute_w4a16_packed_shape(c.n, c.k, baryte::kernels::kW4A16GroupSize);

      std::mt19937 rng(2000u + static_cast<std::uint32_t>(c_idx));
      std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
      std::uniform_real_distribution<float> sc_dist(0.01f, 0.15f);

      const std::size_t x_elems = static_cast<std::size_t>(c.m * c.k);
      const std::size_t out_elems = static_cast<std::size_t>(c.m * c.n);
      std::vector<__half> h_x(x_elems);
      for (std::size_t i = 0; i < x_elems; ++i) {
        h_x[i] = __float2half_rn(x_dist(rng));
      }

      std::vector<__half> h_bias;
      if (with_bias) {
        h_bias.resize(static_cast<std::size_t>(c.n));
        for (std::size_t i = 0; i < h_bias.size(); ++i) {
          h_bias[i] = __float2half_rn(x_dist(rng) * 0.25f);
        }
      }

      std::vector<std::uint32_t> h_qw(static_cast<std::size_t>(shape.qweight_words));
      for (std::size_t i = 0; i < h_qw.size(); ++i) {
        h_qw[i] = rng();
      }
      std::vector<__half> h_sc(static_cast<std::size_t>(shape.scales_elems));
      for (std::size_t i = 0; i < h_sc.size(); ++i) {
        h_sc[i] = __float2half_rn(sc_dist(rng));
      }
      std::vector<std::uint32_t> h_qz;
      if (has_zero_point) {
        h_qz.resize(static_cast<std::size_t>(shape.zeros_words));
        for (std::size_t i = 0; i < h_qz.size(); ++i) {
          h_qz[i] = rng();
        }
      }

      baryte::DeviceBuffer d_x(x_elems * sizeof(__half));
      baryte::DeviceBuffer d_qw(h_qw.size() * sizeof(std::uint32_t));
      baryte::DeviceBuffer d_sc(h_sc.size() * sizeof(__half));
      baryte::DeviceBuffer d_qz(has_zero_point ? h_qz.size() * sizeof(std::uint32_t) : 0u);
      baryte::DeviceBuffer d_bias(with_bias ? h_bias.size() * sizeof(__half) : 0u);
      baryte::DeviceBuffer d_out_w4(out_elems * sizeof(__half));

      const bool uses_split_k = run_ladder || run_linear_dispatcher ||
                                variant == W4A16GemmVariant::kAuto ||
                                variant == W4A16GemmVariant::kV3SplitK;
      const int resolved_split_k =
          !uses_split_k
              ? 1
              : ((split_k_override > 0)
                     ? (std::min)(split_k_override, static_cast<int>(shape.num_groups))
                     : baryte::kernels::select_w4a16_gemm_split_k(
                           c.m, c.n, c.k, baryte::kernels::kW4A16GroupSize,
                           info.multiprocessor_count));
      const std::size_t ws_bytes = baryte::kernels::w4a16_gemm_workspace_bytes(
          c.m, c.n, c.k, baryte::kernels::kW4A16GroupSize, split_k_override,
          info.multiprocessor_count);
      baryte::DeviceBuffer d_ws(ws_bytes);

      d_x.copy_from_host(h_x.data(), d_x.size_bytes());
      d_qw.copy_from_host(h_qw.data(), d_qw.size_bytes());
      d_sc.copy_from_host(h_sc.data(), d_sc.size_bytes());
      if (has_zero_point) {
        d_qz.copy_from_host(h_qz.data(), d_qz.size_bytes());
      }
      if (with_bias) {
        d_bias.copy_from_host(h_bias.data(), d_bias.size_bytes());
      }

      const std::size_t w4_bytes =
          d_qw.size_bytes() + d_sc.size_bytes() + (has_zero_point ? d_qz.size_bytes() : 0u) +
          d_x.size_bytes() + (with_bias ? d_bias.size_bytes() : 0u) + d_out_w4.size_bytes();
      const double flops = 2.0 * static_cast<double>(c.m) * static_cast<double>(c.n) *
                           static_cast<double>(c.k);

      std::ostringstream shape_ss;
      shape_ss << "M=" << c.m << ",N=" << c.n << ",K=" << c.k;
      const std::string shape_str = shape_ss.str();

      baryte::bench::BenchConfig cfg_w4{};
      cfg_w4.name = c.label + "/" +
                    (run_linear_dispatcher ? std::string("linear")
                                           : std::string(baryte::kernels::w4a16_gemm_variant_name(variant)));
      cfg_w4.shape = shape_str;
      cfg_w4.warmup_iters = warmup_iters;
      cfg_w4.measure_iters = measure_iters;
      cfg_w4.flush_l2 = flush_l2;
      cfg_w4.bytes_moved = w4_bytes;
      cfg_w4.flops = flops;

      auto run_w4 = [&](cudaStream_t s) {
        if (run_linear_dispatcher) {
          baryte::kernels::launch_w4a16_linear(
              d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
              has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr,
              with_bias ? d_bias.data_as<__half>() : nullptr, d_out_w4.data_as<__half>(), c.m, c.n,
              c.k, baryte::kernels::kW4A16GroupSize, has_zero_point,
              ws_bytes > 0 ? d_ws.data() : nullptr, ws_bytes, s);
        } else {
          baryte::kernels::launch_w4a16_gemm_variant(
              d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
              has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr,
              with_bias ? d_bias.data_as<__half>() : nullptr, d_out_w4.data_as<__half>(), c.m, c.n,
              c.k, baryte::kernels::kW4A16GroupSize, has_zero_point, variant,
              ws_bytes > 0 ? d_ws.data() : nullptr, ws_bytes, split_k_override, s);
        }
      };

      baryte::DeviceBuffer d_w_f16;
      baryte::DeviceBuffer d_out_f16;
      if (run_cublas || verify_parity) {
        d_w_f16.allocate(static_cast<std::size_t>(c.n * c.k) * sizeof(__half));
        d_out_f16.allocate(out_elems * sizeof(__half));
        baryte::kernels::launch_w4a16_dequant_f16(
            d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
            has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr, d_w_f16.data_as<__half>(),
            c.n, c.k, baryte::kernels::kW4A16GroupSize, has_zero_point, stream.get());
        stream.synchronize();
      }

      auto run_fp16 = [&](cudaStream_t s) {
        baryte::kernels::launch_cublas_linear_f16(
            cublas_handle.get(), d_x.data_as<__half>(), d_w_f16.data_as<__half>(),
            with_bias ? d_bias.data_as<__half>() : nullptr, d_out_f16.data_as<__half>(), c.m, c.n,
            c.k, s);
      };

      if (run_ladder) {
        LadderRow lrow{};
        lrow.spec = c;
        lrow.has_cublas = run_cublas;
        lrow.v3_split_k = resolved_split_k;

        std::vector<__half> h_out_f16;
        if (verify_parity) {
          run_fp16(stream.get());
          stream.synchronize();
          h_out_f16.resize(out_elems);
          d_out_f16.copy_to_host(h_out_f16.data(), d_out_f16.size_bytes());
        }

        std::vector<int> v_order = {0, 1, 2, 3};
        if (run_cublas) {
          v_order.push_back(4);
        }
        std::shuffle(v_order.begin(), v_order.end(), shuffle_rng);

        const std::size_t f16_bytes =
            (run_cublas ? d_w_f16.size_bytes() : 0u) + d_x.size_bytes() +
            (with_bias ? d_bias.size_bytes() : 0u) + (run_cublas ? d_out_f16.size_bytes() : 0u);

        for (int slot : v_order) {
          if (slot == 4) {
            baryte::bench::BenchConfig cfg_fp16 = cfg_w4;
            cfg_fp16.name = c.label + "/cublas_fp16";
            cfg_fp16.bytes_moved = f16_bytes;
            lrow.cublas_fp16 =
                baryte::bench::run_benchmark(cfg_fp16, spec, flusher, stream, run_fp16);
          } else {
            const W4A16GemmVariant v = kLadderVariants[slot];
            baryte::bench::BenchConfig cfg_v = cfg_w4;
            cfg_v.name = c.label + "/" + baryte::kernels::w4a16_gemm_variant_name(v);
            auto run_v = [&](cudaStream_t s) {
              baryte::kernels::launch_w4a16_gemm_variant(
                  d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                  has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr,
                  with_bias ? d_bias.data_as<__half>() : nullptr, d_out_w4.data_as<__half>(), c.m,
                  c.n, c.k, baryte::kernels::kW4A16GroupSize, has_zero_point, v,
                  ws_bytes > 0 ? d_ws.data() : nullptr, ws_bytes, split_k_override, s);
            };
            lrow.variants[slot] = baryte::bench::run_benchmark(cfg_v, spec, flusher, stream, run_v);
            if (verify_parity) {
              std::vector<__half> h_out_w4(out_elems);
              d_out_w4.copy_to_host(h_out_w4.data(), d_out_w4.size_bytes());
              const auto p = check_parity_cpu(h_out_w4, h_out_f16, c.m, c.n);
              BARYTE_CHECK(p.all_finite && p.max_token_rel_rmse <= 3e-3 && p.cosine_sim >= 0.9998,
                           "Ladder parity check failed on " + cfg_v.name +
                               " (rel_rmse=" + std::to_string(p.max_token_rel_rmse) +
                               ", cos=" + std::to_string(p.cosine_sim) + ")");
            }
          }
        }
        lrow.v3_pct_stream =
            (streaming_ceiling_gbps > 0.0)
                ? (100.0 * lrow.variants[3].roofline.achieved_bw_gbps / streaming_ceiling_gbps)
                : 0.0;
        lrow.v3_speedup_vs_v0 =
            (lrow.variants[3].median_ms > 0.0)
                ? (lrow.variants[0].median_ms / lrow.variants[3].median_ms)
                : 0.0;
        lrow.v3_speedup_vs_cublas =
            (run_cublas && lrow.variants[3].median_ms > 0.0)
                ? (lrow.cublas_fp16.median_ms / lrow.variants[3].median_ms)
                : 0.0;
        ladder_rows[c_idx] = std::move(lrow);
        continue;
      }

      baryte::bench::BenchResult res_w4{};
      baryte::bench::BenchResult res_fp16{};
      baryte::bench::BenchResult res_gemv{};
      const bool do_gemv = compare_gemv && (c.m <= 32);

      std::vector<int> s_order = {0};
      if (run_cublas) {
        s_order.push_back(1);
      }
      if (do_gemv) {
        s_order.push_back(2);
      }
      std::shuffle(s_order.begin(), s_order.end(), shuffle_rng);

      const std::size_t f16_bytes =
          (run_cublas ? d_w_f16.size_bytes() : 0u) + d_x.size_bytes() +
          (with_bias ? d_bias.size_bytes() : 0u) + (run_cublas ? d_out_f16.size_bytes() : 0u);

      for (int slot : s_order) {
        if (slot == 0) {
          res_w4 = baryte::bench::run_benchmark(cfg_w4, spec, flusher, stream, run_w4);
        } else if (slot == 1) {
          baryte::bench::BenchConfig cfg_fp16 = cfg_w4;
          cfg_fp16.name = c.label + "/cublas_fp16";
          cfg_fp16.bytes_moved = f16_bytes;
          res_fp16 = baryte::bench::run_benchmark(cfg_fp16, spec, flusher, stream, run_fp16);
        } else {
          baryte::bench::BenchConfig cfg_gv = cfg_w4;
          cfg_gv.name = c.label + "/w4a16_gemv";
          auto run_gv = [&](cudaStream_t s) {
            baryte::kernels::launch_w4a16_gemv(
                d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr,
                with_bias ? d_bias.data_as<__half>() : nullptr, d_out_w4.data_as<__half>(), c.m,
                c.n, c.k, baryte::kernels::kW4A16GroupSize, has_zero_point, s);
          };
          res_gemv = baryte::bench::run_benchmark(cfg_gv, spec, flusher, stream, run_gv);
        }
      }

      ParitySummary parity{};
      if (verify_parity) {
        run_w4(stream.get());
        run_fp16(stream.get());
        stream.synchronize();
        std::vector<__half> h_out_w4(out_elems);
        std::vector<__half> h_out_f16(out_elems);
        d_out_w4.copy_to_host(h_out_w4.data(), d_out_w4.size_bytes());
        d_out_f16.copy_to_host(h_out_f16.data(), d_out_f16.size_bytes());
        parity = check_parity_cpu(h_out_w4, h_out_f16, c.m, c.n);
        BARYTE_CHECK(parity.all_finite && parity.max_token_rel_rmse <= 3e-3 &&
                         parity.cosine_sim >= 0.9998,
                     "W4A16 GEMM parity check failed on case " + c.label +
                         " (rel_rmse=" + std::to_string(parity.max_token_rel_rmse) +
                         ", cos=" + std::to_string(parity.cosine_sim) + ")");
      }

      GemmBenchRow row{};
      row.spec = c;
      row.w4a16 = res_w4;
      row.cublas_fp16 = res_fp16;
      row.gemv_w4a16 = res_gemv;
      row.has_cublas = run_cublas;
      row.has_gemv = do_gemv;
      row.split_k = resolved_split_k;
      row.pct_streaming_bw =
          (streaming_ceiling_gbps > 0.0)
              ? (100.0 * res_w4.roofline.achieved_bw_gbps / streaming_ceiling_gbps)
              : 0.0;
      row.speedup_vs_cublas =
          (run_cublas && res_w4.median_ms > 0.0) ? (res_fp16.median_ms / res_w4.median_ms) : 0.0;
      row.max_token_rel_rmse = parity.max_token_rel_rmse;
      row.cosine_sim = parity.cosine_sim;
      rows[c_idx] = std::move(row);
    }

    if (run_ladder) {
      std::cout << "Device: " << spec.device_name << " (SM " << spec.compute_major << "."
                << spec.compute_minor << ", " << spec.multiprocessor_count << " SMs, L2 "
                << std::fixed << std::setprecision(2)
                << (static_cast<double>(spec.l2_cache_bytes) / (1024.0 * 1024.0))
                << " MiB, Peak BW " << spec.peak_dram_bw_gbps << " GB/s, FP16 TC "
                << spec.peak_fp16_tc_fp32_acc_tflops << " TFLOPS)\n";
      std::cout << "Mode: " << (has_zero_point ? "W4A16_ASYM" : "W4A16_SYM")
                << " | Bias: " << (with_bias ? "ON" : "OFF")
                << " | L2 flush: " << (flush_l2 ? "ON" : "OFF")
                << " | Ladder: v0 -> v1 -> v2 -> v3\n";
      if (run_stream_ceiling) {
        std::cout << "Read-only streaming ceiling: 64 MiB = " << measured_stream_bw_64
                  << " GB/s | 128 MiB = " << measured_stream_bw_128 << " GB/s (ceiling = "
                  << streaming_ceiling_gbps << " GB/s, "
                  << (100.0 * streaming_ceiling_gbps / spec.peak_dram_bw_gbps)
                  << "% of theoretical peak)\n";
      }
      std::cout << "\n"
                << std::left << std::setw(22) << "Case" << std::right << std::setw(14) << "Shape"
                << std::setw(5) << "SK" << std::setw(10) << "v0(us)" << std::setw(10) << "v1(us)"
                << std::setw(10) << "v2(us)" << std::setw(10) << "v3(us)" << std::setw(10)
                << "v3 BW" << std::setw(9) << "v3 TF" << std::setw(9) << "v3/v0";
      if (run_cublas) {
        std::cout << std::setw(10) << "FP16(us)" << std::setw(9) << "vsFP16";
      }
      std::cout << "\n" << std::string(run_cublas ? 128 : 109, '-') << '\n';
      for (const auto& r : ladder_rows) {
        std::ostringstream sh;
        sh << r.spec.m << "x" << r.spec.n << "x" << r.spec.k;
        std::cout << std::left << std::setw(22) << r.spec.label << std::right << std::setw(14)
                  << sh.str() << std::setw(5) << r.v3_split_k << std::fixed << std::setprecision(2)
                  << std::setw(10) << (r.variants[0].median_ms * 1000.0) << std::setw(10)
                  << (r.variants[1].median_ms * 1000.0) << std::setw(10)
                  << (r.variants[2].median_ms * 1000.0) << std::setw(10)
                  << (r.variants[3].median_ms * 1000.0) << std::setw(10)
                  << r.variants[3].roofline.achieved_bw_gbps << std::setw(9)
                  << r.variants[3].roofline.achieved_tflops << std::setw(8) << r.v3_speedup_vs_v0
                  << "x";
        if (r.has_cublas) {
          std::cout << std::setw(10) << (r.cublas_fp16.median_ms * 1000.0) << std::setw(8)
                    << r.v3_speedup_vs_cublas << "x";
        }
        std::cout << '\n';
      }
      return 0;
    }

    if (emit_json) {
      std::ostringstream oss;
      oss << std::fixed << "{\n"
          << "  \"device\": \"" << spec.device_name << "\",\n"
          << "  \"variant\": \""
          << (run_linear_dispatcher ? "linear" : baryte::kernels::w4a16_gemm_variant_name(variant))
          << "\",\n"
          << "  \"has_zero_point\": " << (has_zero_point ? "true" : "false") << ",\n"
          << "  \"with_bias\": " << (with_bias ? "true" : "false") << ",\n"
          << "  \"flush_l2\": " << (flush_l2 ? "true" : "false") << ",\n"
          << "  \"peak_dram_bw_gbps\": " << std::setprecision(2) << spec.peak_dram_bw_gbps << ",\n"
          << "  \"peak_fp16_tc_tflops\": " << spec.peak_fp16_tc_fp32_acc_tflops << ",\n"
          << "  \"streaming_ceiling_gbps\": " << streaming_ceiling_gbps << ",\n"
          << "  \"cases\": [\n";
      for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        oss << "    {\"label\": \"" << r.spec.label << "\", \"m\": " << r.spec.m
            << ", \"n\": " << r.spec.n << ", \"k\": " << r.spec.k
            << ", \"split_k\": " << r.split_k << ", \"w4_median_us\": " << std::setprecision(3)
            << (r.w4a16.median_ms * 1000.0) << ", \"w4_p95_us\": " << (r.w4a16.p95_ms * 1000.0)
            << ", \"w4_bw_gbps\": " << std::setprecision(2) << r.w4a16.roofline.achieved_bw_gbps
            << ", \"w4_pct_stream_bw\": " << r.pct_streaming_bw
            << ", \"w4_pct_peak_bw\": " << r.w4a16.roofline.pct_peak_dram_bw
            << ", \"w4_tflops\": " << std::setprecision(3) << r.w4a16.roofline.achieved_tflops;
        if (r.has_cublas) {
          oss << ", \"fp16_median_us\": " << std::setprecision(3)
              << (r.cublas_fp16.median_ms * 1000.0)
              << ", \"fp16_tflops\": " << r.cublas_fp16.roofline.achieved_tflops
              << ", \"speedup_vs_cublas\": " << r.speedup_vs_cublas;
        }
        if (r.has_gemv) {
          oss << ", \"gemv_median_us\": " << std::setprecision(3)
              << (r.gemv_w4a16.median_ms * 1000.0);
        }
        oss << ", \"max_token_rel_rmse\": " << std::setprecision(6) << r.max_token_rel_rmse
            << ", \"cosine_sim\": " << std::setprecision(8) << r.cosine_sim << "}"
            << (i + 1 < rows.size() ? ",\n" : "\n");
      }
      oss << "  ]\n}\n";
      std::cout << oss.str();
    } else {
      std::cout << "Device: " << spec.device_name << " (SM " << spec.compute_major << "."
                << spec.compute_minor << ", " << spec.multiprocessor_count << " SMs, L2 "
                << std::fixed << std::setprecision(2)
                << (static_cast<double>(spec.l2_cache_bytes) / (1024.0 * 1024.0))
                << " MiB, Peak BW " << spec.peak_dram_bw_gbps << " GB/s, FP16 TC "
                << spec.peak_fp16_tc_fp32_acc_tflops << " TFLOPS)\n";
      std::cout << "Variant: "
                << (run_linear_dispatcher ? "linear"
                                          : baryte::kernels::w4a16_gemm_variant_name(variant))
                << " | Mode: " << (has_zero_point ? "W4A16_ASYM" : "W4A16_SYM")
                << " | Bias: " << (with_bias ? "ON" : "OFF")
                << " | L2 flush: " << (flush_l2 ? "ON" : "OFF") << "\n";
      if (run_stream_ceiling) {
        std::cout << "Read-only streaming ceiling: 64 MiB = " << measured_stream_bw_64
                  << " GB/s | 128 MiB = " << measured_stream_bw_128 << " GB/s (ceiling = "
                  << streaming_ceiling_gbps << " GB/s, "
                  << (100.0 * streaming_ceiling_gbps / spec.peak_dram_bw_gbps)
                  << "% of theoretical peak)\n";
      }
      std::cout << "\n"
                << std::left << std::setw(22) << "Case" << std::right << std::setw(14) << "Shape"
                << std::setw(4) << "SK" << std::setw(10) << "Med(us)" << std::setw(10) << "P95(us)"
                << std::setw(10) << "BW(GB/s)" << std::setw(8) << "%Strm" << std::setw(8)
                << "TFLOPS";
      if (compare_gemv) {
        std::cout << std::setw(10) << "GEMV(us)";
      }
      if (run_cublas) {
        std::cout << std::setw(10) << "FP16(us)" << std::setw(9) << "vsFP16";
      }
      std::cout << "\n"
                << std::string(86 + (compare_gemv ? 10 : 0) + (run_cublas ? 19 : 0), '-') << '\n';
      for (const auto& r : rows) {
        std::ostringstream sh;
        sh << r.spec.m << "x" << r.spec.n << "x" << r.spec.k;
        std::cout << std::left << std::setw(22) << r.spec.label << std::right << std::setw(14)
                  << sh.str() << std::setw(4) << r.split_k << std::fixed << std::setprecision(2)
                  << std::setw(10) << (r.w4a16.median_ms * 1000.0) << std::setw(10)
                  << (r.w4a16.p95_ms * 1000.0) << std::setw(10)
                  << r.w4a16.roofline.achieved_bw_gbps << std::setw(7) << r.pct_streaming_bw << "%"
                  << std::setw(8) << r.w4a16.roofline.achieved_tflops;
        if (compare_gemv) {
          if (r.has_gemv) {
            std::cout << std::setw(10) << (r.gemv_w4a16.median_ms * 1000.0);
          } else {
            std::cout << std::setw(10) << "-";
          }
        }
        if (r.has_cublas) {
          std::cout << std::setw(10) << (r.cublas_fp16.median_ms * 1000.0) << std::setw(8)
                    << r.speedup_vs_cublas << "x";
        }
        std::cout << '\n';
      }
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << '\n';
    return 1;
  }
}
