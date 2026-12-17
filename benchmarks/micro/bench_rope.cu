#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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
#include "kernels/elementwise/rope.h"
#include "micro/bench_harness.h"

namespace {

struct RopeBenchCase {
  std::string label;
  std::int64_t tokens;
  std::int64_t num_q_heads;
  std::int64_t num_kv_heads;
  std::int64_t head_dim;
  std::int64_t max_seq_len;
  double rope_theta;
};

struct ComparisonRow {
  RopeBenchCase spec;
  baryte::bench::BenchResult on_the_fly;
  baryte::bench::BenchResult precomputed;
  double speedup{0.0};
  double max_abs_diff{0.0};
  std::size_t bit_mismatches{0};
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

void print_usage(const char* argv0) {
  std::cout << "Usage: " << (argv0 ? argv0 : "baryte_bench_rope") << " [options]\n"
            << "Options:\n"
            << "  --warmup <int>      Warmup iterations per kernel (default: 15)\n"
            << "  --iters <int>       Measured iterations per kernel (default: 60)\n"
            << "  --no-flush          Disable L2 cache flushing between runs\n"
            << "  --seed <int>        Shuffle seed for sweep order (default: 2026)\n"
            << "  --json              Emit JSON report\n"
            << "  -h, --help          Show this help message\n";
}

std::vector<__half> make_random_halfs(std::size_t count, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<__half> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = __float2half(dist(rng));
  }
  return out;
}

std::uint16_t half_bits(__half h) {
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

}  // namespace

int main(int argc, char** argv) {
  int warmup_iters = 15;
  int measure_iters = 60;
  bool flush_l2 = true;
  int shuffle_seed = 2026;
  bool emit_json = false;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "--warmup" && i + 1 < argc) {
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

    const std::vector<RopeBenchCase> cases = {
        {"OLMoE_dec_T1", 1, 16, 16, 128, 4096, 10000.0},
        {"OLMoE_dec_T16", 16, 16, 16, 128, 4096, 10000.0},
        {"OLMoE_dec_T64", 64, 16, 16, 128, 4096, 10000.0},
        {"OLMoE_pre_T512", 512, 16, 16, 128, 4096, 10000.0},
        {"OLMoE_pre_T2048", 2048, 16, 16, 128, 4096, 10000.0},
        {"Qwen3_dec_T1", 1, 32, 4, 128, 8192, 1000000.0},
        {"Qwen3_dec_T64", 64, 32, 4, 128, 8192, 1000000.0},
        {"Qwen3_pre_T512", 512, 32, 4, 128, 8192, 1000000.0},
        {"Qwen3_pre_T2048", 2048, 32, 4, 128, 8192, 1000000.0},
    };

    // Shuffle sweep order to prevent thermal bias across the RTX 4050 Laptop power envelope.
    std::vector<std::size_t> order(cases.size());
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937 shuffle_rng(static_cast<std::uint32_t>(shuffle_seed));
    std::shuffle(order.begin(), order.end(), shuffle_rng);

    std::vector<ComparisonRow> rows(cases.size());
    for (std::size_t run_idx = 0; run_idx < order.size(); ++run_idx) {
      const std::size_t c_idx = order[run_idx];
      const RopeBenchCase& c = cases[c_idx];

      const std::size_t q_elems =
          static_cast<std::size_t>(c.tokens * c.num_q_heads * c.head_dim);
      const std::size_t k_elems =
          static_cast<std::size_t>(c.tokens * c.num_kv_heads * c.head_dim);
      const std::size_t half_dim = static_cast<std::size_t>(c.head_dim / 2);
      const std::size_t table_elems = static_cast<std::size_t>(c.max_seq_len) * half_dim;

      const auto h_q = make_random_halfs(q_elems, 100u + static_cast<std::uint32_t>(c_idx));
      const auto h_k = make_random_halfs(k_elems, 200u + static_cast<std::uint32_t>(c_idx));
      std::vector<std::int64_t> h_pos(static_cast<std::size_t>(c.tokens));
      for (std::int64_t t = 0; t < c.tokens; ++t) {
        h_pos[static_cast<std::size_t>(t)] = (t * 3 + 7) % c.max_seq_len;
      }

      baryte::DeviceBuffer d_q_in(q_elems * sizeof(__half));
      baryte::DeviceBuffer d_k_in(k_elems * sizeof(__half));
      baryte::DeviceBuffer d_q_otf(q_elems * sizeof(__half));
      baryte::DeviceBuffer d_k_otf(k_elems * sizeof(__half));
      baryte::DeviceBuffer d_q_tbl(q_elems * sizeof(__half));
      baryte::DeviceBuffer d_k_tbl(k_elems * sizeof(__half));
      baryte::DeviceBuffer d_pos(h_pos.size() * sizeof(std::int64_t));
      baryte::DeviceBuffer d_cos(table_elems * sizeof(float));
      baryte::DeviceBuffer d_sin(table_elems * sizeof(float));

      d_q_in.copy_from_host(h_q.data(), q_elems * sizeof(__half));
      d_k_in.copy_from_host(h_k.data(), k_elems * sizeof(__half));
      d_pos.copy_from_host(h_pos.data(), h_pos.size() * sizeof(std::int64_t));

      baryte::kernels::launch_build_rope_tables_f32(
          d_cos.data_as<float>(), d_sin.data_as<float>(), c.max_seq_len, c.head_dim, c.rope_theta,
          stream.get());
      stream.synchronize();

      // Effective traffic: read + write Q and K in FP16 + read int64 positions
      // (+ table read of cos/sin FP32 rows for precomputed table path).
      const std::size_t qk_rw_bytes = 2u * (q_elems + k_elems) * sizeof(__half);
      const std::size_t pos_bytes = static_cast<std::size_t>(c.tokens) * sizeof(std::int64_t);
      const std::size_t table_read_bytes =
          2u * static_cast<std::size_t>(c.tokens) * half_dim * sizeof(float);
      // 6 FLOPs per rotated pair (4 mul + 2 add/sub) per head
      const double rope_flops =
          6.0 * static_cast<double>(c.tokens * (c.num_q_heads + c.num_kv_heads) * (c.head_dim / 2));

      std::ostringstream shape_ss;
      shape_ss << "T=" << c.tokens << ",Hq=" << c.num_q_heads << ",Hkv=" << c.num_kv_heads
               << ",D=" << c.head_dim;
      const std::string shape_str = shape_ss.str();

      baryte::bench::BenchConfig cfg_otf{};
      cfg_otf.name = c.label + "/otf_fp64";
      cfg_otf.shape = shape_str;
      cfg_otf.warmup_iters = warmup_iters;
      cfg_otf.measure_iters = measure_iters;
      cfg_otf.flush_l2 = flush_l2;
      cfg_otf.bytes_moved = qk_rw_bytes + pos_bytes;
      cfg_otf.flops = rope_flops;

      baryte::bench::BenchConfig cfg_tbl{};
      cfg_tbl.name = c.label + "/precomp_tbl";
      cfg_tbl.shape = shape_str;
      cfg_tbl.warmup_iters = warmup_iters;
      cfg_tbl.measure_iters = measure_iters;
      cfg_tbl.flush_l2 = flush_l2;
      cfg_tbl.bytes_moved = qk_rw_bytes + pos_bytes + table_read_bytes;
      cfg_tbl.flops = rope_flops;

      auto run_otf = [&](cudaStream_t s) {
        baryte::kernels::launch_rope_f16(
            d_q_in.data_as<__half>(), d_k_in.data_as<__half>(), d_pos.data_as<std::int64_t>(),
            d_q_otf.data_as<__half>(), d_k_otf.data_as<__half>(), c.tokens, c.num_q_heads,
            c.num_kv_heads, c.head_dim, c.head_dim, c.rope_theta, s);
      };
      auto run_tbl = [&](cudaStream_t s) {
        baryte::kernels::launch_rope_with_tables_f16(
            d_q_in.data_as<__half>(), d_k_in.data_as<__half>(), d_pos.data_as<std::int64_t>(),
            d_cos.data_as<float>(), d_sin.data_as<float>(), c.max_seq_len,
            d_q_tbl.data_as<__half>(), d_k_tbl.data_as<__half>(), c.tokens, c.num_q_heads,
            c.num_kv_heads, c.head_dim, c.head_dim, s);
      };

      baryte::bench::BenchResult res_otf{};
      baryte::bench::BenchResult res_tbl{};
      if ((run_idx & 1u) == 0u) {
        res_otf = baryte::bench::run_benchmark(cfg_otf, spec, flusher, stream, run_otf);
        res_tbl = baryte::bench::run_benchmark(cfg_tbl, spec, flusher, stream, run_tbl);
      } else {
        res_tbl = baryte::bench::run_benchmark(cfg_tbl, spec, flusher, stream, run_tbl);
        res_otf = baryte::bench::run_benchmark(cfg_otf, spec, flusher, stream, run_otf);
      }

      // Verify numerical equivalence between on-the-fly FP64 and precomputed table outputs.
      std::vector<__half> h_q_otf(q_elems);
      std::vector<__half> h_q_tbl(q_elems);
      std::vector<__half> h_k_otf(k_elems);
      std::vector<__half> h_k_tbl(k_elems);
      d_q_otf.copy_to_host(h_q_otf.data(), q_elems * sizeof(__half));
      d_q_tbl.copy_to_host(h_q_tbl.data(), q_elems * sizeof(__half));
      d_k_otf.copy_to_host(h_k_otf.data(), k_elems * sizeof(__half));
      d_k_tbl.copy_to_host(h_k_tbl.data(), k_elems * sizeof(__half));

      double max_diff = 0.0;
      std::size_t mismatches = 0;
      for (std::size_t i = 0; i < q_elems; ++i) {
        if (half_bits(h_q_otf[i]) != half_bits(h_q_tbl[i])) {
          ++mismatches;
          max_diff = (std::max)(max_diff, std::abs(static_cast<double>(__half2float(h_q_otf[i])) -
                                                   static_cast<double>(__half2float(h_q_tbl[i]))));
        }
      }
      for (std::size_t i = 0; i < k_elems; ++i) {
        if (half_bits(h_k_otf[i]) != half_bits(h_k_tbl[i])) {
          ++mismatches;
          max_diff = (std::max)(max_diff, std::abs(static_cast<double>(__half2float(h_k_otf[i])) -
                                                   static_cast<double>(__half2float(h_k_tbl[i]))));
        }
      }
      BARYTE_CHECK(max_diff <= 1e-3,
                   "RoPE table vs on-the-fly numerical mismatch in case " + c.label);

      ComparisonRow row{};
      row.spec = c;
      row.on_the_fly = res_otf;
      row.precomputed = res_tbl;
      row.speedup = (res_tbl.median_ms > 0.0) ? (res_otf.median_ms / res_tbl.median_ms) : 0.0;
      row.max_abs_diff = max_diff;
      row.bit_mismatches = mismatches;
      rows[c_idx] = std::move(row);
    }

    if (emit_json) {
      std::ostringstream oss;
      oss << "{\n  \"device\": \"" << spec.device_name << "\",\n"
          << "  \"peak_dram_bw_gbps\": " << std::fixed << std::setprecision(2)
          << spec.peak_dram_bw_gbps << ",\n"
          << "  \"flush_l2\": " << (flush_l2 ? "true" : "false") << ",\n"
          << "  \"cases\": [\n";
      for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        oss << "    {\"label\": \"" << r.spec.label << "\", \"shape\": \"" << r.on_the_fly.shape
            << "\", \"otf_median_ms\": " << std::setprecision(6) << r.on_the_fly.median_ms
            << ", \"otf_p95_ms\": " << r.on_the_fly.p95_ms
            << ", \"tbl_median_ms\": " << r.precomputed.median_ms
            << ", \"tbl_p95_ms\": " << r.precomputed.p95_ms
            << ", \"speedup\": " << std::setprecision(3) << r.speedup
            << ", \"otf_bw_gbps\": " << std::setprecision(2)
            << r.on_the_fly.roofline.achieved_bw_gbps
            << ", \"tbl_bw_gbps\": " << r.precomputed.roofline.achieved_bw_gbps
            << ", \"tbl_pct_peak_bw\": " << r.precomputed.roofline.pct_peak_dram_bw
            << ", \"bit_mismatches\": " << r.bit_mismatches
            << ", \"max_abs_diff\": " << std::setprecision(6) << r.max_abs_diff << "}"
            << (i + 1 < rows.size() ? ",\n" : "\n");
      }
      oss << "  ]\n}\n";
      std::cout << oss.str();
    } else {
      std::cout << "Device: " << spec.device_name << " (SM " << spec.compute_major << "."
                << spec.compute_minor << ", peak DRAM BW: " << std::fixed << std::setprecision(2)
                << spec.peak_dram_bw_gbps << " GB/s, L2 flush: "
                << (flush_l2 ? "ON" : "OFF") << ")\n\n";
      std::cout << std::left << std::setw(18) << "Case" << std::right << std::setw(12)
                << "OTF med(us)" << std::setw(12) << "Tbl med(us)" << std::setw(12)
                << "Tbl P95(us)" << std::setw(10) << "Speedup" << std::setw(13) << "Tbl BW(GB/s)"
                << std::setw(10) << "%PeakBW" << std::setw(10) << "BitDiff\n";
      std::cout << std::string(97, '-') << '\n';
      for (const auto& r : rows) {
        std::cout << std::left << std::setw(18) << r.spec.label << std::right << std::fixed
                  << std::setprecision(2) << std::setw(12) << (r.on_the_fly.median_ms * 1000.0)
                  << std::setw(12) << (r.precomputed.median_ms * 1000.0) << std::setw(12)
                  << (r.precomputed.p95_ms * 1000.0) << std::setw(9) << r.speedup << "x"
                  << std::setw(13) << r.precomputed.roofline.achieved_bw_gbps << std::setw(9)
                  << r.precomputed.roofline.pct_peak_dram_bw << "%" << std::setw(10)
                  << r.bit_mismatches << '\n';
      }
    }
    return 0;
  } catch (const std::exception& err) {
    std::cerr << "Error: " << err.what() << '\n';
    return 1;
  }
}
