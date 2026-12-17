#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "kernels/moe/gate_up_swiglu.cuh"
#include "micro/bench_harness.h"

namespace {

using namespace baryte;
using namespace baryte::bench;
using namespace baryte::kernels;

constexpr int kH = 2048;

struct Case {
  int experts, t, tail;
  bool asym;
  int stage;
};

// Deterministic, nonconstant packed data. The same weights are used for
// every stage. Quantization and allocation are outside the timed region.
__global__ void fill_words(unsigned* dst, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  unsigned v = i + 3303u;
  v = (v ^ (v >> 16)) * 0x7feb352du;
  v = (v ^ (v >> 15)) * 0x846ca68bu;
  dst[i] = v ^ (v >> 16);
}

__global__ void separate_swiglu(const float2* pairs, __half* out, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) out[i] = gate_up::swiglu(pairs[i].x, pairs[i].y);
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& v) {
  DeviceBuffer buf(v.size() * sizeof(T));
  buf.copy_from_host(v.data(), buf.size_bytes());
  return buf;
}

std::vector<int> routes(Case c) {
  std::vector<int> ids(c.t * 8);
  if (c.tail || c.t == 1) {
    for (int i = 0; i < 8 * c.t; ++i) ids[i] = i % c.experts;
  } else {
    std::mt19937 rng(3300 + c.experts * 4097 + c.t);
    std::vector<double> cdf(c.experts);
    double sum = 0;
    for (int i = 0; i < c.experts; ++i) {
      sum += std::pow(i + 1., -1.25);
      cdf[i] = sum;
    }
    for (int& id : ids) {
      const double u = rng() * 0x1p-32 * sum;
      id = static_cast<int>(std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
    }
  }
  return ids;
}

template <bool Asym>
BenchResult measure(Case c, const RooflineSpec& spec, CudaStream& stream, L2CacheFlusher& flush,
                    bool profile) {
  const int e = c.experts, width = e == 64 ? 1024 : 768;
  const int rows = 8 * c.t, size = rows * width, capacity = moe_tile_capacity(c.t, e);
  const auto ids = routes(c);
  std::vector<int> counts(e), live(e);
  for (int i : ids) ++counts[i];
  std::vector<TileDesc> ordered;
  int start = 0, active = 0;
  for (int i = 0; i < e; ++i) {
    if (counts[i]) ++active;
    for (int r = 0; r < counts[i]; r += 16) {
      ordered.push_back({i, start + r, std::min(16, counts[i] - r)});
      ++live[i];
    }
    start += counts[i];
  }

  const auto st = stream.get();
  auto dids = upload(ids), dcounts = upload(counts), dlive = upload(live), unsorted = upload(ordered);
  DeviceBuffer offsets((e + 1) * 4), gather(rows * 4), queue(capacity * sizeof(TileDesc)), total(4);
  launch_moe_align_plan(dids.data_as<int>(), dcounts.data_as<int>(), offsets.data_as<int>(),
                        gather.data_as<int>(), queue.data_as<TileDesc>(), total.data_as<int>(),
                        c.t, e, st);
  const int packed = e * width * kH;
  DeviceBuffer q(packed), z(Asym ? packed / 128 : 0), out(size * 2), scratch(size * sizeof(float2));
  auto scales = upload(std::vector<__half>(packed / 64, __float2half(0.00390625f)));
  std::vector<__half> input(c.t * kH);
  std::mt19937 rng(3304);
  for (auto& x : input) x = __float2half(static_cast<int>(rng() % 257) / 128.f - 1.f);
  auto x = upload(input);
  fill_words<<<packed / 1024, 256, 0, st>>>(q.data_as<unsigned>(), packed / 4);
  if (Asym) fill_words<<<packed / 131072, 256, 0, st>>>(z.data_as<unsigned>(), packed / 512);
  BARYTE_CUDA_CHECK_LAST();
  MoeGateUp a{x.data_as<__half>(), q.data_as<unsigned>(), scales.data_as<__half>(),
              z.data_as<unsigned>(), gather.data_as<int>(), queue.data_as<TileDesc>(),
              total.data_as<int>(), out.data_as<__half>(), c.t, e, kH, width};
  const auto p = gate_up::prepare(a, scratch.data_as<float2>());
  int count;
  total.copy_to_host_async(&count, sizeof(int), st);
  stream.synchronize();
  BARYTE_CHECK(count == static_cast<int>(ordered.size()), "incorrect plan");

  auto run = [&](cudaStream_t s) {
    using gate_up::launch;
    auto work = p;
    if (c.stage <= 1) work.queue = unsorted.data_as<TileDesc>();
    if (c.stage == 0) {
      // Synthetic host histogram known a priori. Give the baseline free
      // offsets, skip empty experts and keep the same projection arithmetic.
      for (int i = 0; i < e; ++i) {
        if (!live[i]) continue;
        work.total = dlive.data_as<int>() + i;
        launch<Asym, true, false, 0>(work, s);
        work.queue += live[i];
      }
    } else if (c.stage <= 2) {
      launch<Asym, true, false, 0>(work, s);
    } else if (c.stage == 3) {
      launch<Asym, true, false, 4>(work, s);
    } else if (c.stage == 4) {
      launch_moe_w4a16_gate_up_swiglu(a, s);
    } else if (c.stage == 5) {
      launch<Asym, true, true, 0>(work, s);
    } else {
      switch (c.tail) {
        case 5: launch<Asym, true, true, 5>(work, s); break;
        case 6: launch<Asym, true, true, 6>(work, s); break;
        case 7: launch<Asym, true, true, 7>(work, s); break;
      }
    }
    if (c.stage < 4) {
      separate_swiglu<<<(size + 255) / 256, 256, 0, s>>>(p.scratch, a.out, size);
      BARYTE_CUDA_CHECK_LAST();
    }
  };
  // Comparable compulsory payload: unique active weights and metadata,
  // original input, grouped output, gather, live descriptors and count.
  const std::size_t bytes = static_cast<std::size_t>(active) * width * kH / 128 * (Asym ? 133 : 132)
                            + x.size_bytes() + out.size_bytes() + gather.size_bytes()
                            + ordered.size() * sizeof(TileDesc) + sizeof(int);
  const auto shape = "E" + std::to_string(e) + (Asym ? "_asym" : "_sym") +
                     (c.tail ? "_M" + std::to_string(c.tail) : "_T" + std::to_string(c.t)) +
                     "_A" + std::to_string(active) + "_L" + std::to_string(count);
  const char* names[] = {"v0_loop", "v1_grouped", "v2_lpt", "v3_dual", "v4_fused", "gemm", "gemv"};
  BenchConfig cfg{names[c.stage], shape, profile ? 0 : 12, profile ? 1 : 51, true, bytes,
                  4.0 * rows * width * kH};
  BARYTE_CUDA_CHECK(cudaMemsetAsync(a.out, 0xff, out.size_bytes(), st));
  auto result = run_benchmark(cfg, spec, flush, stream, run);
  if (!profile) {
    std::vector<__half> got(size), ref(size);
    out.copy_to_host_async(got.data(), out.size_bytes(), st);
    launch_moe_w4a16_gate_up_swiglu(a, st);
    out.copy_to_host_async(ref.data(), out.size_bytes(), st);
    stream.synchronize();
    for (int i = 0; i < size; ++i) {
      const float actual = __half2float(got[i]), expected = __half2float(ref[i]);
      if (!(std::abs(actual - expected) <= 0.002f + 0.005f * std::abs(expected)))
        throw std::runtime_error("ablation parity failed for " + cfg.name + " " + shape);
    }
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  const bool profile = argc == 2 && std::string(argv[1]) == "--profile";
  const bool tails = argc == 2 && std::string(argv[1]) == "--tails";
  if (argc != 1 && !profile && !tails) {
    std::cerr << "Usage: baryte_bench_moe_gate_up [--profile|--tails]\n";
    return 1;
  }
  const auto spec = RooflineSpec::from_device_info(query_device_info(0));
  CudaStream stream;
  L2CacheFlusher flush(spec.l2_cache_bytes);
  std::vector<Case> cases;
  for (int e : {64, 128}) {
    if (tails) {
      for (bool asym : {false, true})
        for (int m : {5, 6, 7})
          for (int stage : {4, 5, 6}) cases.push_back({e, e * m / 8, m, asym, stage});
    } else {
      for (int t : {1, 64, 512}) {
        for (int stage = 0; stage <= 4; ++stage) cases.push_back({e, t, 0, e == 128, stage});
      }
    }
  }
  std::vector<BenchResult> results;
  if (!profile) {
    std::mt19937 rng(3305);
    std::shuffle(cases.begin(), cases.end(), rng);
  }
  BenchConfig read{"read", std::to_string(flush.size_bytes()), 1500, 101, false,
                   flush.size_bytes(), 0.};
  results.push_back(run_benchmark(read, spec, flush, stream, [&](cudaStream_t s) { flush.flush(s); }));
  for (auto c : cases)
    results.push_back(c.asym ? measure<true>(c, spec, stream, flush, profile)
                             : measure<false>(c, spec, stream, flush, profile));
  std::cout << format_bench_json(results, spec) << '\n';
}
