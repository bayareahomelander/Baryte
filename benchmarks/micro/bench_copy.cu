#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "core/device_info.h"
#include "micro/bench_harness.h"

namespace {

constexpr int kBlockSize = 256;

__global__ void copy_uint4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                  std::size_t n_vec) {
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
  std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);

  const std::size_t stride4 = stride * 4;
  for (; idx + stride * 3 < n_vec; idx += stride4) {
    const uint4 v0 = src[idx];
    const uint4 v1 = src[idx + stride];
    const uint4 v2 = src[idx + stride * 2];
    const uint4 v3 = src[idx + stride * 3];
    dst[idx] = v0;
    dst[idx + stride] = v1;
    dst[idx + stride * 2] = v2;
    dst[idx + stride * 3] = v3;
  }

  for (; idx < n_vec; idx += stride) {
    dst[idx] = src[idx];
  }
}

__global__ void copy_tail_bytes_kernel(const std::uint8_t* __restrict__ src,
                                       std::uint8_t* __restrict__ dst, std::size_t offset,
                                       std::size_t total_bytes) {
  const std::size_t idx = offset + static_cast<std::size_t>(threadIdx.x);
  if (idx < total_bytes) {
    dst[idx] = src[idx];
  }
}

void launch_vectorized_copy(const baryte::DeviceBuffer& src, baryte::DeviceBuffer& dst,
                            std::size_t bytes, int sm_count, cudaStream_t stream) {
  const std::size_t n_vec = bytes / sizeof(uint4);
  if (n_vec > 0) {
    const std::size_t work_items = std::max<std::size_t>(1, (n_vec + 3) / 4);
    const std::size_t needed_blocks = (work_items + kBlockSize - 1) / kBlockSize;
    const std::size_t target_blocks = static_cast<std::size_t>(std::max(1, sm_count)) * 32ULL;
    const int grid_x = static_cast<int>(std::min(needed_blocks, target_blocks));
    copy_uint4_kernel<<<grid_x, kBlockSize, 0, stream>>>(
        src.data_as<uint4>(), dst.data_as<uint4>(), n_vec);
    BARYTE_CUDA_CHECK_LAST();
  }

  const std::size_t tail_offset = n_vec * sizeof(uint4);
  if (tail_offset < bytes) {
    copy_tail_bytes_kernel<<<1, 16, 0, stream>>>(
        src.data_as<std::uint8_t>(), dst.data_as<std::uint8_t>(), tail_offset, bytes);
    BARYTE_CUDA_CHECK_LAST();
  }
}

bool parse_u64(std::string_view text, std::size_t& out) {
  if (text.empty() || text.front() == '-') {
    return false;
  }
  std::string str(text);
  char* end = nullptr;
  const unsigned long long val = std::strtoull(str.c_str(), &end, 10);
  if (end == str.c_str() || *end != '\0') {
    return false;
  }
  out = static_cast<std::size_t>(val);
  return true;
}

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

bool parse_double(std::string_view text, double& out) {
  if (text.empty()) {
    return false;
  }
  std::string str(text);
  char* end = nullptr;
  const double val = std::strtod(str.c_str(), &end);
  if (end == str.c_str() || *end != '\0') {
    return false;
  }
  out = val;
  return true;
}

void print_usage(const char* argv0) {
  std::cout
      << "Usage: " << (argv0 ? argv0 : "baryte_bench_copy") << " [options]\n"
      << "Options:\n"
      << "  --mb <int>                        Copy buffer size in MiB (default: 64)\n"
      << "  --bytes <size>                    Exact copy buffer size in bytes\n"
      << "  --warmup <int>                    Warmup iterations (default: 10)\n"
      << "  --iters <int>                     Measured iterations (default: 30)\n"
      << "  --no-flush                        Disable L2 cache flushing between runs\n"
      << "  --kernel <all|vectorized|memcpy>  Which benchmark(s) to run (default: all)\n"
      << "  --json                            Output JSON report to stdout\n"
      << "  --assert-min-pct-measured <pct>   Fail if copy_uint4_kernel < pct% of memcpy BW\n"
      << "  -h, --help                        Show this help message\n";
}

void verify_copy_bytes(const std::vector<std::uint8_t>& expected, const baryte::DeviceBuffer& dst,
                       std::vector<std::uint8_t>& scratch) {
  dst.copy_to_host(scratch.data(), scratch.size());
  BARYTE_CHECK(std::memcmp(expected.data(), scratch.data(), scratch.size()) == 0,
               "Device copy verification mismatch!");
}

}  // namespace

int main(int argc, char** argv) {
  std::size_t buffer_bytes = 64ULL * 1024ULL * 1024ULL;
  int warmup_iters = 10;
  int measure_iters = 30;
  bool flush_l2 = true;
  std::string kernel_mode = "all";
  bool emit_json = false;
  double min_pct_measured = -1.0;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "--mb" && i + 1 < argc) {
      std::size_t mb = 0;
      if (!parse_u64(argv[++i], mb) || mb == 0) {
        std::cerr << "Invalid --mb value.\n";
        return 1;
      }
      buffer_bytes = mb * 1024ULL * 1024ULL;
    } else if (arg == "--bytes" && i + 1 < argc) {
      if (!parse_u64(argv[++i], buffer_bytes) || buffer_bytes == 0) {
        std::cerr << "Invalid --bytes value.\n";
        return 1;
      }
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
    } else if (arg == "--kernel" && i + 1 < argc) {
      kernel_mode = argv[++i];
      if (kernel_mode != "all" && kernel_mode != "vectorized" && kernel_mode != "memcpy") {
        std::cerr << "Invalid --kernel mode: " << kernel_mode << '\n';
        return 1;
      }
    } else if (arg == "--json") {
      emit_json = true;
    } else if (arg == "--assert-min-pct-measured" && i + 1 < argc) {
      if (!parse_double(argv[++i], min_pct_measured) || min_pct_measured < 0.0) {
        std::cerr << "Invalid --assert-min-pct-measured value.\n";
        return 1;
      }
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

    baryte::DeviceBuffer d_src(buffer_bytes);
    baryte::DeviceBuffer d_dst(buffer_bytes);

    std::vector<std::uint8_t> h_src(buffer_bytes);
    std::vector<std::uint8_t> h_verify(buffer_bytes, 0);
    for (std::size_t idx = 0; idx < buffer_bytes; ++idx) {
      h_src[idx] = static_cast<std::uint8_t>((idx * 131U + 17U) & 0xFFU);
    }
    d_src.copy_from_host(h_src.data(), buffer_bytes);

    std::ostringstream shape_ss;
    shape_ss << std::fixed << std::setprecision(1)
             << (static_cast<double>(buffer_bytes) / (1024.0 * 1024.0)) << " MiB";
    const std::string shape_str = shape_ss.str();
    const std::size_t bytes_moved = 2ULL * buffer_bytes;  // read src + write dst

    std::vector<baryte::bench::BenchResult> results;
    double vec_bw = 0.0;
    double memcpy_bw = 0.0;

    if (kernel_mode == "all" || kernel_mode == "vectorized") {
      d_dst.zero_async(stream.get());
      stream.synchronize();
      baryte::bench::BenchConfig cfg{};
      cfg.name = "copy_uint4_kernel";
      cfg.shape = shape_str;
      cfg.warmup_iters = warmup_iters;
      cfg.measure_iters = measure_iters;
      cfg.flush_l2 = flush_l2;
      cfg.bytes_moved = bytes_moved;
      cfg.flops = 0.0;

      const auto res = baryte::bench::run_benchmark(
          cfg, spec, flusher, stream, [&](cudaStream_t s) {
            launch_vectorized_copy(d_src, d_dst, buffer_bytes, info.multiprocessor_count, s);
          });
      verify_copy_bytes(h_src, d_dst, h_verify);
      vec_bw = res.roofline.achieved_bw_gbps;
      results.push_back(res);
    }

    if (kernel_mode == "all" || kernel_mode == "memcpy") {
      d_dst.zero_async(stream.get());
      stream.synchronize();
      baryte::bench::BenchConfig cfg{};
      cfg.name = "cudaMemcpyAsync_D2D";
      cfg.shape = shape_str;
      cfg.warmup_iters = warmup_iters;
      cfg.measure_iters = measure_iters;
      cfg.flush_l2 = flush_l2;
      cfg.bytes_moved = bytes_moved;
      cfg.flops = 0.0;

      const auto res = baryte::bench::run_benchmark(
          cfg, spec, flusher, stream, [&](cudaStream_t s) {
            BARYTE_CUDA_CHECK(cudaMemcpyAsync(d_dst.data(), d_src.data(), buffer_bytes,
                                              cudaMemcpyDeviceToDevice, s));
          });
      verify_copy_bytes(h_src, d_dst, h_verify);
      memcpy_bw = res.roofline.achieved_bw_gbps;
      results.push_back(res);
    }

    const bool has_both = (kernel_mode == "all" && memcpy_bw > 0.0);
    const double pct_measured = has_both ? (100.0 * vec_bw / memcpy_bw) : 0.0;

    if (emit_json) {
      std::string json_str = baryte::bench::format_bench_json(results, spec);
      if (has_both) {
        const auto pos = json_str.rfind("\n}");
        if (pos != std::string::npos) {
          std::ostringstream extra;
          extra << std::fixed << std::setprecision(4)
                << ",\n  \"pct_measured_peak_bw\": " << pct_measured << "\n}\n";
          json_str.replace(pos, json_str.size() - pos, extra.str());
        }
      }
      std::cout << json_str;
    } else {
      std::cout << baryte::bench::format_bench_table(results, spec);
      if (has_both) {
        std::cout << std::fixed << std::setprecision(2)
                  << "\ncopy_uint4_kernel vs measured cudaMemcpyAsync_D2D: " << pct_measured
                  << "% (" << vec_bw << " / " << memcpy_bw << " GB/s)\n";
      }
    }

    if (min_pct_measured >= 0.0) {
      if (!has_both) {
        std::cerr << "--assert-min-pct-measured requires `--kernel all`.\n";
        return 1;
      }
      if (pct_measured < min_pct_measured) {
        std::cerr << "FAIL: copy_uint4_kernel achieved " << std::fixed << std::setprecision(2)
                  << pct_measured << "% of measured device copy BW (threshold: "
                  << min_pct_measured << "%)\n";
        return 1;
      }
    }

    return 0;
  } catch (const std::exception& err) {
    std::cerr << "Benchmark error: " << err.what() << '\n';
    return 1;
  }
}
