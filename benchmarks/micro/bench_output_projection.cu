// The FP16 output projection against cuBLAS and against only reading the weight, in one shuffled run with
// the L2 cache flushed before every launch. Prints one CSV line per batch size and kernel.
//
// Logits that are still in the L2 cache when a kernel ends are written back later, on nobody's clock. With
// --write-back every timing also includes a flush, so that only differences between kernels mean anything.
#include <cuda_profiler_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/linear/output_projection.h"
#include "micro/paged_bench.cuh"

namespace {

using namespace baryte;
using namespace baryte::bench;
using Clock = std::chrono::steady_clock;

struct Args {
  int vocab = 50304, hidden = 2048, samples = 31, warmup_ms = 1500;
  unsigned seed = 1;
  std::vector<int> rows{1, 2, 4, 8, 16, 32, 64, 128};
  bool profile = false, write_back = false;
};

std::vector<int> parse_rows(const std::string& list) {
  std::vector<int> out;
  for (std::size_t at = 0; at < list.size();) {
    std::size_t used = 0;
    const int first = std::stoi(list.substr(at), &used);
    at += used;
    int last = first;
    if (at < list.size() && list[at] == '-') {
      last = std::stoi(list.substr(++at), &used);
      at += used;
    }
    if (first < 1 || last < first) throw std::invalid_argument("Row counts must be positive");
    for (int m = first; m <= last; ++m) out.push_back(m);
    if (at < list.size() && list[at++] != ',') throw std::invalid_argument("Malformed row list");
  }
  return out;
}

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--profile" || key == "--write-back") {
      (key == "--profile" ? a.profile : a.write_back) = true;
      continue;
    }
    if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + key);
    const std::string value = argv[++i];
    if (key == "--vocab") a.vocab = std::stoi(value);
    else if (key == "--hidden") a.hidden = std::stoi(value);
    else if (key == "--rows") a.rows = parse_rows(value);
    else if (key == "--samples") a.samples = std::stoi(value);
    else if (key == "--warmup-ms") a.warmup_ms = std::stoi(value);
    else if (key == "--seed") a.seed = static_cast<unsigned>(std::stoul(value));
    else throw std::invalid_argument("Unknown option " + key);
  }
  if (a.vocab < 4 || a.vocab % 4 || a.hidden < 2048 || a.hidden % 2048 || a.samples < 1 || a.rows.empty())
    throw std::invalid_argument("The vocabulary must be a multiple of 4 and the hidden size of 2048");
  return a;
}

// Largest relative RMSE of a row.
double row_error(const std::vector<__half>& actual, const std::vector<__half>& reference, int vocab) {
  double worst = 0;
  for (std::size_t row = 0; row < actual.size(); row += vocab) {
    double error = 0, norm = 0;
    for (std::size_t i = row; i < row + vocab; ++i) {
      const double a = __half2float(actual[i]), r = __half2float(reference[i]);
      error += (a - r) * (a - r);
      norm += r * r;
    }
    worst = std::max(worst, std::sqrt(error / norm));
    if (!std::isfinite(error)) throw std::runtime_error("Non-finite logits");
  }
  return worst;
}

void run(const Args& a) {
  const auto spec = RooflineSpec::from_device_info(query_device_info());
  L2CacheFlusher flusher(spec.l2_cache_bytes);
  CudaStream stream;
  const auto s = stream.get();
  const int most = *std::max_element(a.rows.begin(), a.rows.end());
  const std::size_t weight_bytes = std::size_t(a.vocab) * a.hidden * sizeof(__half);
  DeviceBuffer weight(weight_bytes), x(std::size_t(most) * a.hidden * sizeof(__half));
  DeviceBuffer out(std::size_t(most) * a.vocab * sizeof(__half)), sink(weight_bytes / 16384 * sizeof(unsigned));
  for (auto* buffer : {&weight, &x}) {
    const int count = static_cast<int>(buffer->size_bytes() / sizeof(__half));
    paged::initialize<<<(count + 255) / 256, 256, 0, s>>>(buffer->data_as<__half>(), count, a.seed + 43);
    BARYTE_CUDA_CHECK_LAST();
  }
  kernels::CublasHandle blas;

  enum Kind { kRead, kCublas, kBaryte };
  struct Case {
    int rows;
    Kind kind;
    double error = 0;
    std::vector<double> ms;
  };
  std::vector<Case> cases{{0, kRead}};
  for (const int m : a.rows) {
    cases.push_back({m, kCublas});
    cases.push_back({m, kBaryte});
  }
  const auto launch = [&](const Case& c) {
    if (c.kind == kRead) {
      paged::read_only<<<static_cast<unsigned>(weight_bytes / 16384), 256, 0, s>>>(weight.data_as<uint4>(),
                                                                                  sink.data_as<unsigned>());
      BARYTE_CUDA_CHECK_LAST();
    } else if (c.kind == kCublas) {
      kernels::launch_cublas_linear_f16(blas.get(), x.data_as<__half>(), weight.data_as<__half>(), nullptr,
                                        out.data_as<__half>(), c.rows, a.vocab, a.hidden, s);
    } else {
      kernels::launch_output_projection_f16(x.data_as<__half>(), weight.data_as<__half>(),
                                            out.data_as<__half>(), c.rows, a.vocab, a.hidden, s);
    }
  };

  std::vector<__half> reference, actual;
  for (Case& c : cases) {
    if (c.kind == kRead) continue;
    launch(c);
    stream.synchronize();
    auto& logits = c.kind == kCublas ? reference : actual;
    logits.resize(std::size_t(c.rows) * a.vocab);
    out.copy_to_host(logits.data(), logits.size() * sizeof(__half));
    if (c.kind == kBaryte) c.error = row_error(actual, reference, a.vocab);
  }
  if (a.profile) {
    BARYTE_CUDA_CHECK(cudaProfilerStart());
    for (const Case& c : cases) launch(c);
    stream.synchronize();
    BARYTE_CUDA_CHECK(cudaProfilerStop());
    return;
  }

  // Laptops only reach their memory clock after a while under load.
  const auto start = Clock::now();
  while (Clock::now() - start < std::chrono::milliseconds(a.warmup_ms)) {
    for (const Case& c : cases) launch(c);
    stream.synchronize();
  }
  std::mt19937 rng(a.seed);
  std::vector<Case*> order;
  for (Case& c : cases) order.push_back(&c);
  CudaEvent begin, end;
  for (int i = 0; i < a.samples; ++i) {
    std::shuffle(order.begin(), order.end(), rng);
    for (Case* c : order) {
      flusher.flush(s);
      begin.record(s);
      launch(*c);
      if (a.write_back) flusher.flush(s);
      end.record(s);
      end.synchronize();
      c->ms.push_back(CudaEvent::elapsed_ms(begin, end));
    }
  }
  for (Case& c : cases) std::sort(c.ms.begin(), c.ms.end());
  const double read = compute_percentile(cases[0].ms, 0.5);
  std::printf("vocab,rows,kernel,median_us,p95_us,weight_GB_s,peak_pct,read_pct,TFLOPS,rel_rmse_vs_cublas\n");
  for (const Case& c : cases) {
    const double ms = compute_percentile(c.ms, 0.5);
    const auto metrics = evaluate_roofline(ms, weight_bytes, 2.0 * c.rows * a.vocab * a.hidden, spec);
    std::printf("%d,%d,%s,%.2f,%.2f,%.1f,%.1f,%.1f,%.2f,%.2e\n", a.vocab, c.rows,
                c.kind == kRead ? "read" : c.kind == kCublas ? "cublas" : "baryte", ms * 1e3,
                compute_percentile(c.ms, 0.95) * 1e3, metrics.achieved_bw_gbps, metrics.pct_peak_dram_bw,
                100 * read / ms, metrics.achieved_tflops, c.error);
  }
}

}  // namespace

int main(int argc, char** argv) try {
  run(parse(argc, argv));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
