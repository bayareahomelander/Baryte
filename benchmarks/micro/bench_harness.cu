#include "micro/bench_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <numeric>
#include <sstream>

#include "core/cuda_check.h"

namespace baryte::bench {
namespace {

constexpr int kFlushBlockSize = 256;
constexpr std::size_t kMinFlushBytes = 64ULL * 1024ULL * 1024ULL;

__global__ void l2_flush_read_kernel(const uint4* __restrict__ ptr, std::size_t n_vec,
                                     std::uint32_t* __restrict__ sink, std::uint32_t stamp) {
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
  std::uint32_t acc = stamp;
  for (std::size_t idx =
           static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
           static_cast<std::size_t>(threadIdx.x);
       idx < n_vec; idx += stride) {
    const uint4 v = ptr[idx];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xFFFFFFFFu && threadIdx.x == 0 && blockIdx.x == 0) {
    sink[0] = acc;
  }
}

std::string escape_json(const std::string& input) {
  std::ostringstream oss;
  for (const char ch : input) {
    switch (ch) {
      case '"':
        oss << "\\\"";
        break;
      case '\\':
        oss << "\\\\";
        break;
      case '\n':
        oss << "\\n";
        break;
      case '\r':
        oss << "\\r";
        break;
      case '\t':
        oss << "\\t";
        break;
      default:
        oss << ch;
        break;
    }
  }
  return oss.str();
}

}  // namespace

RooflineSpec RooflineSpec::from_device_info(const baryte::DeviceInfo& info) {
  RooflineSpec spec{};
  spec.device_name = info.name;
  spec.compute_major = info.compute_major;
  spec.compute_minor = info.compute_minor;
  spec.multiprocessor_count = info.multiprocessor_count;
  spec.l2_cache_bytes = info.l2_cache_bytes;
  spec.peak_dram_bw_gbps = info.peak_memory_bandwidth_gbps;

  const double core_ghz = static_cast<double>(info.core_clock_khz) / 1e6;
  const double fp32_flops_per_sm_clk =
      (info.compute_major >= 8 && !(info.compute_major == 8 && info.compute_minor == 0)) ? 256.0
                                                                                        : 128.0;
  // Turing SM 7.5 and consumer Ada SM 8.9 both issue 512 FP16->FP32 Tensor Core FLOPs/SM/clk;
  // Ampere GA100 (SM 8.0) issues 1024 FLOPs/SM/clk.
  const double tc_flops_per_sm_clk =
      (info.compute_major == 8 && info.compute_minor == 0) ? 1024.0 : 512.0;

  spec.peak_fp32_tflops =
      (static_cast<double>(info.multiprocessor_count) * fp32_flops_per_sm_clk * core_ghz) / 1000.0;
  spec.peak_fp16_tc_fp32_acc_tflops =
      (static_cast<double>(info.multiprocessor_count) * tc_flops_per_sm_clk * core_ghz) / 1000.0;
  return spec;
}

RooflineSpec RooflineSpec::rtx_2080_ti_preset() {
  RooflineSpec spec{};
  spec.device_name = "NVIDIA GeForce RTX 2080 Ti";
  spec.compute_major = 7;
  spec.compute_minor = 5;
  spec.multiprocessor_count = 68;
  spec.l2_cache_bytes = 5767168;  // 5.5 MiB
  spec.peak_dram_bw_gbps = 616.0;
  spec.peak_fp16_tc_fp32_acc_tflops = 53.8;
  spec.peak_fp32_tflops = 13.45;
  return spec;
}

RooflineSpec RooflineSpec::rtx_4050_laptop_preset() {
  RooflineSpec spec{};
  spec.device_name = "NVIDIA GeForce RTX 4050 Laptop GPU";
  spec.compute_major = 8;
  spec.compute_minor = 9;
  spec.multiprocessor_count = 20;
  spec.l2_cache_bytes = 25165824;  // 24.0 MiB
  spec.peak_dram_bw_gbps = 192.02;
  spec.peak_fp16_tc_fp32_acc_tflops = 16.44;
  spec.peak_fp32_tflops = 8.22;
  return spec;
}

double compute_percentile(const std::vector<double>& sorted_values, double quantile) {
  BARYTE_CHECK(!sorted_values.empty(), "compute_percentile requires non-empty input");
  BARYTE_CHECK(quantile >= 0.0 && quantile <= 1.0,
               "compute_percentile quantile must be in [0.0, 1.0]");
  if (sorted_values.size() == 1) {
    return sorted_values.front();
  }
  const double pos = quantile * static_cast<double>(sorted_values.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac;
}

RooflineMetrics evaluate_roofline(double median_ms, std::size_t bytes_moved, double flops,
                                    const RooflineSpec& spec) {
  BARYTE_CHECK(median_ms > 0.0, "evaluate_roofline requires positive median_ms");

  RooflineMetrics metrics{};
  const double seconds = median_ms / 1000.0;
  metrics.achieved_bw_gbps = (static_cast<double>(bytes_moved) / seconds) / 1e9;
  metrics.pct_peak_dram_bw =
      spec.peak_dram_bw_gbps > 0.0
          ? (100.0 * metrics.achieved_bw_gbps / spec.peak_dram_bw_gbps)
          : 0.0;

  metrics.achieved_tflops = (flops / seconds) / 1e12;
  metrics.pct_peak_tflops =
      spec.peak_fp16_tc_fp32_acc_tflops > 0.0
          ? (100.0 * metrics.achieved_tflops / spec.peak_fp16_tc_fp32_acc_tflops)
          : 0.0;

  metrics.arithmetic_intensity =
      bytes_moved > 0 ? (flops / static_cast<double>(bytes_moved)) : 0.0;
  metrics.ridge_point_flops_per_byte = spec.ridge_point_flops_per_byte();

  if (flops > 0.0 && metrics.ridge_point_flops_per_byte > 0.0 &&
      metrics.arithmetic_intensity >= metrics.ridge_point_flops_per_byte) {
    metrics.regime = "compute-bound";
    metrics.pct_roofline_ceiling = metrics.pct_peak_tflops;
  } else {
    metrics.regime = "memory-bound";
    metrics.pct_roofline_ceiling = metrics.pct_peak_dram_bw;
  }
  return metrics;
}

L2CacheFlusher::L2CacheFlusher(int l2_cache_bytes, std::size_t override_bytes) {
  const std::size_t default_bytes = std::max<std::size_t>(
      2ULL * static_cast<std::size_t>(std::max(l2_cache_bytes, 0)), kMinFlushBytes);
  std::size_t alloc_bytes = override_bytes > 0 ? override_bytes : default_bytes;
  // Round up to a 16-byte boundary for coalesced uint4 loads.
  alloc_bytes = ((alloc_bytes + 15ULL) / 16ULL) * 16ULL;
  buffer_.allocate(alloc_bytes);
  sink_.allocate(sizeof(std::uint32_t));
  BARYTE_CUDA_CHECK(cudaMemset(buffer_.data(), 0x5A, alloc_bytes));
  BARYTE_CUDA_CHECK(cudaMemset(sink_.data(), 0, sizeof(std::uint32_t)));
}

void L2CacheFlusher::flush(cudaStream_t stream) {
  if (buffer_.empty()) {
    return;
  }
  const std::size_t n_vec = buffer_.size_bytes() / sizeof(uint4);
  const std::size_t needed_blocks = (n_vec + kFlushBlockSize - 1) / kFlushBlockSize;
  const int grid_x = static_cast<int>(std::min<std::size_t>(needed_blocks, 4096ULL));
  l2_flush_read_kernel<<<grid_x, kFlushBlockSize, 0, stream>>>(
      buffer_.data_as<uint4>(), n_vec, sink_.data_as<std::uint32_t>(), stamp_++);
  BARYTE_CUDA_CHECK_LAST();
}

BenchResult run_benchmark(const BenchConfig& cfg, const RooflineSpec& spec,
                          L2CacheFlusher& flusher, baryte::CudaStream& stream,
                          const std::function<void(cudaStream_t)>& fn) {
  BARYTE_CHECK(cfg.warmup_iters >= 0, "warmup_iters must be non-negative");
  BARYTE_CHECK(cfg.measure_iters >= 1, "measure_iters must be >= 1");

  for (int i = 0; i < cfg.warmup_iters; ++i) {
    if (cfg.flush_l2) {
      flusher.flush(stream.get());
    }
    fn(stream.get());
  }
  stream.synchronize();

  baryte::CudaEvent start_evt;
  baryte::CudaEvent stop_evt;
  std::vector<double> samples_ms;
  samples_ms.reserve(static_cast<std::size_t>(cfg.measure_iters));

  for (int i = 0; i < cfg.measure_iters; ++i) {
    if (cfg.flush_l2) {
      flusher.flush(stream.get());
    }
    start_evt.record(stream.get());
    fn(stream.get());
    stop_evt.record(stream.get());
    stop_evt.synchronize();
    samples_ms.push_back(static_cast<double>(baryte::CudaEvent::elapsed_ms(start_evt, stop_evt)));
  }

  std::sort(samples_ms.begin(), samples_ms.end());
  const double sum_ms = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);

  BenchResult res{};
  res.name = cfg.name;
  res.shape = cfg.shape;
  res.warmup_iters = cfg.warmup_iters;
  res.measure_iters = cfg.measure_iters;
  res.flush_l2 = cfg.flush_l2;
  res.bytes_moved = cfg.bytes_moved;
  res.flops = cfg.flops;
  res.min_ms = samples_ms.front();
  res.median_ms = compute_percentile(samples_ms, 0.5);
  res.mean_ms = sum_ms / static_cast<double>(samples_ms.size());
  res.p95_ms = compute_percentile(samples_ms, 0.95);
  res.max_ms = samples_ms.back();
  res.roofline = evaluate_roofline(res.median_ms, cfg.bytes_moved, cfg.flops, spec);
  return res;
}

std::string format_bench_table(const std::vector<BenchResult>& results, const RooflineSpec& spec) {
  std::ostringstream oss;
  oss << std::fixed;
  oss << "Device: " << spec.device_name << " (SM " << spec.compute_major << "."
      << spec.compute_minor << ", " << spec.multiprocessor_count << " SMs, L2 "
      << std::setprecision(2) << (static_cast<double>(spec.l2_cache_bytes) / (1024.0 * 1024.0))
      << " MiB, Peak BW " << spec.peak_dram_bw_gbps << " GB/s, Peak FP16 TC "
      << spec.peak_fp16_tc_fp32_acc_tflops << " TFLOPS)\n";

  oss << std::left << std::setw(26) << "Benchmark" << std::setw(16) << "Shape"
      << std::right << std::setw(10) << "Med (ms)" << std::setw(10) << "P95 (ms)"
      << std::setw(11) << "BW (GB/s)" << std::setw(10) << "% PeakBW" << std::setw(10) << "TFLOPS"
      << "  " << std::left << "Regime\n";
  oss << std::string(105, '-') << '\n';

  for (const auto& r : results) {
    oss << std::left << std::setw(26) << r.name << std::setw(16) << r.shape << std::right
        << std::setw(10) << std::setprecision(4) << r.median_ms << std::setw(10)
        << std::setprecision(4) << r.p95_ms << std::setw(11) << std::setprecision(2)
        << r.roofline.achieved_bw_gbps << std::setw(9) << std::setprecision(2)
        << r.roofline.pct_peak_dram_bw << "%" << std::setw(10) << std::setprecision(3)
        << r.roofline.achieved_tflops << "  " << std::left << r.roofline.regime << '\n';
  }
  return oss.str();
}

std::string format_bench_json(const std::vector<BenchResult>& results, const RooflineSpec& spec) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(6);
  oss << "{\n";
  oss << "  \"device\": {\n";
  oss << "    \"name\": \"" << escape_json(spec.device_name) << "\",\n";
  oss << "    \"compute_major\": " << spec.compute_major << ",\n";
  oss << "    \"compute_minor\": " << spec.compute_minor << ",\n";
  oss << "    \"multiprocessor_count\": " << spec.multiprocessor_count << ",\n";
  oss << "    \"l2_cache_bytes\": " << spec.l2_cache_bytes << ",\n";
  oss << "    \"peak_dram_bw_gbps\": " << spec.peak_dram_bw_gbps << ",\n";
  oss << "    \"peak_fp16_tc_fp32_acc_tflops\": " << spec.peak_fp16_tc_fp32_acc_tflops << ",\n";
  oss << "    \"peak_fp32_tflops\": " << spec.peak_fp32_tflops << "\n";
  oss << "  },\n";
  oss << "  \"results\": [\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    oss << "    {\n";
    oss << "      \"name\": \"" << escape_json(r.name) << "\",\n";
    oss << "      \"shape\": \"" << escape_json(r.shape) << "\",\n";
    oss << "      \"warmup_iters\": " << r.warmup_iters << ",\n";
    oss << "      \"measure_iters\": " << r.measure_iters << ",\n";
    oss << "      \"flush_l2\": " << (r.flush_l2 ? "true" : "false") << ",\n";
    oss << "      \"bytes_moved\": " << r.bytes_moved << ",\n";
    oss << "      \"flops\": " << r.flops << ",\n";
    oss << "      \"min_ms\": " << r.min_ms << ",\n";
    oss << "      \"median_ms\": " << r.median_ms << ",\n";
    oss << "      \"mean_ms\": " << r.mean_ms << ",\n";
    oss << "      \"p95_ms\": " << r.p95_ms << ",\n";
    oss << "      \"max_ms\": " << r.max_ms << ",\n";
    oss << "      \"roofline\": {\n";
    oss << "        \"achieved_bw_gbps\": " << r.roofline.achieved_bw_gbps << ",\n";
    oss << "        \"pct_peak_dram_bw\": " << r.roofline.pct_peak_dram_bw << ",\n";
    oss << "        \"achieved_tflops\": " << r.roofline.achieved_tflops << ",\n";
    oss << "        \"pct_peak_tflops\": " << r.roofline.pct_peak_tflops << ",\n";
    oss << "        \"arithmetic_intensity\": " << r.roofline.arithmetic_intensity << ",\n";
    oss << "        \"ridge_point_flops_per_byte\": " << r.roofline.ridge_point_flops_per_byte
        << ",\n";
    oss << "        \"regime\": \"" << escape_json(r.roofline.regime) << "\",\n";
    oss << "        \"pct_roofline_ceiling\": " << r.roofline.pct_roofline_ceiling << "\n";
    oss << "      }\n";
    oss << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  oss << "  ]\n";
  oss << "}\n";
  return oss.str();
}

}  // namespace baryte::bench
