#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "core/device_info.h"
#include "micro/bench_harness.h"

namespace {

__global__ void scale_kernel(float* data, float scale, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    data[idx] *= scale;
  }
}

}  // namespace

TEST(BenchStatsTest, ComputePercentilesExact) {
  const std::vector<double> vals{1.0, 2.0, 3.0, 4.0, 5.0};
  EXPECT_DOUBLE_EQ(baryte::bench::compute_percentile(vals, 0.0), 1.0);
  EXPECT_DOUBLE_EQ(baryte::bench::compute_percentile(vals, 0.5), 3.0);
  EXPECT_DOUBLE_EQ(baryte::bench::compute_percentile(vals, 0.95), 4.8);
  EXPECT_DOUBLE_EQ(baryte::bench::compute_percentile(vals, 1.0), 5.0);

  const std::vector<double> single{7.25};
  EXPECT_DOUBLE_EQ(baryte::bench::compute_percentile(single, 0.5), 7.25);
  EXPECT_DOUBLE_EQ(baryte::bench::compute_percentile(single, 0.95), 7.25);
}

TEST(RooflineTest, TuringAndAdaPresetsAndRegimes) {
  const auto turing = baryte::bench::RooflineSpec::rtx_2080_ti_preset();
  EXPECT_EQ(turing.compute_major, 7);
  EXPECT_EQ(turing.compute_minor, 5);
  EXPECT_DOUBLE_EQ(turing.peak_dram_bw_gbps, 616.0);
  EXPECT_NEAR(turing.ridge_point_flops_per_byte(), 53800.0 / 616.0, 1e-6);

  const auto ada = baryte::bench::RooflineSpec::rtx_4050_laptop_preset();
  EXPECT_EQ(ada.compute_major, 8);
  EXPECT_EQ(ada.compute_minor, 9);
  EXPECT_DOUBLE_EQ(ada.peak_dram_bw_gbps, 192.02);

  // Memory-bound case: 616 MB moved in 2.0 ms -> 308 GB/s (50% of 616 GB/s), 0 FLOPs.
  const auto mem_metrics =
      baryte::bench::evaluate_roofline(2.0, 616000000ULL, 0.0, turing);
  EXPECT_EQ(mem_metrics.regime, "memory-bound");
  EXPECT_NEAR(mem_metrics.achieved_bw_gbps, 308.0, 1e-6);
  EXPECT_NEAR(mem_metrics.pct_peak_dram_bw, 50.0, 1e-6);
  EXPECT_NEAR(mem_metrics.pct_roofline_ceiling, 50.0, 1e-6);

  // Compute-bound case: AI = 200 FLOPs/byte > ridge (~87.34)
  const auto cmp_metrics =
      baryte::bench::evaluate_roofline(1.0, 1000000ULL, 200.0 * 1000000.0, turing);
  EXPECT_EQ(cmp_metrics.regime, "compute-bound");
  EXPECT_NEAR(cmp_metrics.arithmetic_intensity, 200.0, 1e-6);
}

TEST(L2FlusherTest, AllocatesAtLeastTwoTimesL2AndFlushes) {
  const baryte::DeviceInfo info = baryte::query_device_info(0);
  baryte::bench::L2CacheFlusher flusher(info.l2_cache_bytes);
  const std::size_t expected_min = std::max<std::size_t>(
      2ULL * static_cast<std::size_t>(info.l2_cache_bytes), 64ULL * 1024ULL * 1024ULL);
  EXPECT_GE(flusher.size_bytes(), expected_min);
  EXPECT_EQ(flusher.size_bytes() % 16ULL, 0ULL);

  baryte::CudaStream stream;
  flusher.flush(stream.get());
  stream.synchronize();
}

TEST(BenchHarnessTest, RunsWarmupAndCollectsValidTimings) {
  const baryte::DeviceInfo info = baryte::query_device_info(0);
  const auto spec = baryte::bench::RooflineSpec::from_device_info(info);
  baryte::bench::L2CacheFlusher flusher(info.l2_cache_bytes);
  baryte::CudaStream stream;

  constexpr int kN = 1 << 18;
  constexpr std::size_t kBytes = static_cast<std::size_t>(kN) * sizeof(float);
  baryte::DeviceBuffer buf(kBytes);
  buf.zero_async(stream.get());
  stream.synchronize();

  baryte::bench::BenchConfig cfg{};
  cfg.name = "scale_smoke";
  cfg.shape = "262144";
  cfg.warmup_iters = 2;
  cfg.measure_iters = 5;
  cfg.flush_l2 = true;
  cfg.bytes_moved = 2ULL * kBytes;
  cfg.flops = static_cast<double>(kN);

  int call_count = 0;
  const auto res = baryte::bench::run_benchmark(cfg, spec, flusher, stream, [&](cudaStream_t s) {
    ++call_count;
    scale_kernel<<<(kN + 255) / 256, 256, 0, s>>>(buf.data_as<float>(), 1.01f, kN);
    BARYTE_CUDA_CHECK_LAST();
  });

  EXPECT_EQ(call_count, cfg.warmup_iters + cfg.measure_iters);
  EXPECT_GT(res.min_ms, 0.0);
  EXPECT_LE(res.min_ms, res.median_ms);
  EXPECT_LE(res.median_ms, res.p95_ms);
  EXPECT_LE(res.p95_ms, res.max_ms);
  EXPECT_GT(res.roofline.achieved_bw_gbps, 0.0);

  const std::string json = baryte::bench::format_bench_json({res}, spec);
  EXPECT_NE(json.find("\"scale_smoke\""), std::string::npos);
}
