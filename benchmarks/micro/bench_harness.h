#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "core/device_info.h"

namespace baryte::bench {

struct RooflineSpec {
  std::string device_name;
  int compute_major{0};
  int compute_minor{0};
  int multiprocessor_count{0};
  int l2_cache_bytes{0};
  double peak_dram_bw_gbps{0.0};
  double peak_fp16_tc_fp32_acc_tflops{0.0};
  double peak_fp32_tflops{0.0};

  [[nodiscard]] double ridge_point_flops_per_byte() const noexcept {
    if (peak_dram_bw_gbps <= 0.0) {
      return 0.0;
    }
    return (peak_fp16_tc_fp32_acc_tflops * 1e3) / peak_dram_bw_gbps;
  }

  [[nodiscard]] static RooflineSpec from_device_info(const baryte::DeviceInfo& info);
  [[nodiscard]] static RooflineSpec rtx_2080_ti_preset();
  [[nodiscard]] static RooflineSpec rtx_4050_laptop_preset();
};

struct RooflineMetrics {
  double achieved_bw_gbps{0.0};
  double pct_peak_dram_bw{0.0};
  double achieved_tflops{0.0};
  double pct_peak_tflops{0.0};
  double arithmetic_intensity{0.0};
  double ridge_point_flops_per_byte{0.0};
  std::string regime{"memory-bound"};
  double pct_roofline_ceiling{0.0};
};

[[nodiscard]] double compute_percentile(const std::vector<double>& sorted_values, double quantile);

[[nodiscard]] RooflineMetrics evaluate_roofline(double median_ms, std::size_t bytes_moved,
                                                double flops, const RooflineSpec& spec);

/**
 * @brief Device scratch buffer + clean read-only streaming kernel to evict L2 cache lines
 *        between benchmark iterations without leaving dirty L2 lines that cause spurious
 *        DRAM writebacks during subsequent read-dominated timed kernels.
 */
class L2CacheFlusher {
 public:
  explicit L2CacheFlusher(int l2_cache_bytes, std::size_t override_bytes = 0);

  [[nodiscard]] std::size_t size_bytes() const noexcept { return buffer_.size_bytes(); }

  void flush(cudaStream_t stream);

 private:
  baryte::DeviceBuffer buffer_;
  baryte::DeviceBuffer sink_;
  std::uint32_t stamp_{1};
};

struct BenchConfig {
  std::string name;
  std::string shape;
  int warmup_iters{10};
  int measure_iters{50};
  bool flush_l2{true};
  std::size_t bytes_moved{0};
  double flops{0.0};
};

struct BenchResult {
  std::string name;
  std::string shape;
  int warmup_iters{0};
  int measure_iters{0};
  bool flush_l2{true};
  std::size_t bytes_moved{0};
  double flops{0.0};
  double min_ms{0.0};
  double median_ms{0.0};
  double mean_ms{0.0};
  double p95_ms{0.0};
  double max_ms{0.0};
  RooflineMetrics roofline;
};

[[nodiscard]] BenchResult run_benchmark(const BenchConfig& cfg, const RooflineSpec& spec,
                                        L2CacheFlusher& flusher, baryte::CudaStream& stream,
                                        const std::function<void(cudaStream_t)>& fn);

[[nodiscard]] std::string format_bench_table(const std::vector<BenchResult>& results,
                                             const RooflineSpec& spec);

[[nodiscard]] std::string format_bench_json(const std::vector<BenchResult>& results,
                                            const RooflineSpec& spec);

}  // namespace baryte::bench
