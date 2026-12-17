#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/moe/align_plan.h"
#include "kernels/moe/down_scatter.cuh"
#include "micro/bench_harness.h"

namespace {

using namespace baryte;
using namespace baryte::bench;
using namespace baryte::kernels;

constexpr int kH = 2048;

struct Case {
  int experts, t;
  bool asym, collapse;
  int stage;  // 0 = v0_loop (per-expert atomic), 1 = atomic, 2 = deterministic
};

__global__ void fill_words(unsigned* dst, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  unsigned v = i + 3403u;
  v = (v ^ (v >> 16)) * 0x7feb352du;
  v = (v ^ (v >> 15)) * 0x846ca68bu;
  dst[i] = v ^ (v >> 16);
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& v) {
  DeviceBuffer buf(v.size() * sizeof(T));
  buf.copy_from_host(v.data(), buf.size_bytes());
  return buf;
}

std::vector<int> routes(Case c) {
  std::vector<int> ids(c.t * 8);
  if (c.collapse) {
    // 100% single-expert collapse: stresses intra-warp atomicAdd contention on same tokens.
    std::fill(ids.begin(), ids.end(), c.experts - 1);
  } else if (c.t == 1) {
    for (int i = 0; i < 8; ++i) ids[i] = i % c.experts;
  } else {
    std::mt19937 rng(3400 + c.experts * 4097 + c.t);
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
                    bool profile, bool check_repeat) {
  const int e = c.experts, width = (e == 64 ? 1024 : 768);
  const int rows = 8 * c.t, capacity = moe_tile_capacity(c.t, e);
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

  // Non-interleaved down_proj: [E, H/64, I/16, 128] uint32 -> E * H * I / 2 bytes.
  const int packed = e * (kH / 2) * width;
  DeviceBuffer q(packed), z(Asym ? packed / 128 : 0), out(c.t * kH * sizeof(__half));
  auto scales = upload(std::vector<__half>(packed / 64, __float2half(0.00390625f)));
  std::vector<__half> input(rows * width);
  std::vector<float> topk_w(rows);
  std::mt19937 rng(3404);
  for (auto& x : input) x = __float2half(static_cast<int>(rng() % 257) / 128.f - 1.f);
  for (int tok = 0; tok < c.t; ++tok) {
    float s = 0.f;
    for (int k = 0; k < 8; ++k) {
      topk_w[tok * 8 + k] = static_cast<float>((rng() % 100) + 1);
      s += topk_w[tok * 8 + k];
    }
    for (int k = 0; k < 8; ++k) topk_w[tok * 8 + k] /= s;
  }
  auto x = upload(input);
  auto tw = upload(topk_w);

  fill_words<<<packed / 1024, 256, 0, st>>>(q.data_as<unsigned>(), packed / 4);
  if (Asym) fill_words<<<packed / 131072, 256, 0, st>>>(z.data_as<unsigned>(), packed / 512);
  BARYTE_CUDA_CHECK_LAST();

  const std::size_t ws_atomic_bytes =
      moe_down_scatter_workspace_bytes(c.t, kH, MoeDownReduceMode::kAtomic);
  const std::size_t ws_det_bytes =
      moe_down_scatter_workspace_bytes(c.t, kH, MoeDownReduceMode::kDeterministic);
  DeviceBuffer ws(ws_det_bytes);

  MoeDownScatter a_atomic{x.data_as<__half>(), q.data_as<unsigned>(), scales.data_as<__half>(),
                          Asym ? z.data_as<unsigned>() : nullptr, tw.data_as<float>(),
                          gather.data_as<int>(), queue.data_as<TileDesc>(), total.data_as<int>(),
                          out.data_as<__half>(), ws.data(), ws_atomic_bytes,
                          c.t, e, kH, width, MoeDownReduceMode::kAtomic};
  MoeDownScatter a_det = a_atomic;
  a_det.workspace_bytes = ws_det_bytes;
  a_det.mode = MoeDownReduceMode::kDeterministic;

  const auto p_atomic = down_scatter::prepare(a_atomic);
  int count = 0;
  total.copy_to_host_async(&count, sizeof(int), st);
  stream.synchronize();
  BARYTE_CHECK(count == static_cast<int>(ordered.size()), "incorrect plan");

  auto run = [&](cudaStream_t s) {
    if (c.stage == 0) {
      // Per-expert launch loop baseline (synthetic host histogram given free).
      down_scatter::launch_zero_accum(p_atomic, s);
      auto work = p_atomic;
      work.queue = unsorted.data_as<TileDesc>();
      for (int i = 0; i < e; ++i) {
        if (!live[i]) continue;
        work.total = dlive.data_as<int>() + i;
        down_scatter::launch_projection<Asym, true, false, 4>(work, s);
        work.queue += live[i];
      }
      down_scatter::launch_cast_out(p_atomic, s);
    } else if (c.stage == 1) {
      launch_moe_w4a16_down_scatter(a_atomic, s);
    } else {
      launch_moe_w4a16_down_scatter(a_det, s);
    }
  };

  // Comparable compulsory payload: unique active weights + metadata, grouped x,
  // topk_weights, gather, live queue, total, and FP16 output [T, H].
  // For non-interleaved down_proj [H, I], per expert bytes = H * I * (132 or 133) / 256.
  const std::size_t bytes =
      static_cast<std::size_t>(active) * kH * width / 256 * (Asym ? 133 : 132) +
      x.size_bytes() + out.size_bytes() + tw.size_bytes() + gather.size_bytes() +
      ordered.size() * sizeof(TileDesc) + sizeof(int);
  const auto shape = "E" + std::to_string(e) + (Asym ? "_asym" : "_sym") +
                     (c.collapse ? "_col" : "") + "_T" + std::to_string(c.t) +
                     "_A" + std::to_string(active) + "_L" + std::to_string(count);
  const char* names[] = {"v0_loop", "atomic", "deterministic"};
  BenchConfig cfg{names[c.stage], shape, profile ? 0 : 12, profile ? 1 : 51, true, bytes,
                  2.0 * rows * kH * width};

  BARYTE_CUDA_CHECK(cudaMemsetAsync(a_atomic.out, 0xff, out.size_bytes(), st));
  auto result = run_benchmark(cfg, spec, flush, stream, run);

  if (!profile) {
    // Parity check against deterministic reference outside timed region.
    std::vector<__half> got(c.t * kH), ref(c.t * kH);
    out.copy_to_host_async(got.data(), out.size_bytes(), st);
    launch_moe_w4a16_down_scatter(a_det, st);
    out.copy_to_host_async(ref.data(), out.size_bytes(), st);
    stream.synchronize();
    for (int i = 0; i < c.t * kH; ++i) {
      const float actual = __half2float(got[i]), expected = __half2float(ref[i]);
      if (!(std::abs(actual - expected) <= 0.002f + 0.005f * std::abs(expected))) {
        throw std::runtime_error("benchmark parity failed for " + cfg.name + " " + shape);
      }
    }

    if (check_repeat && c.stage >= 1) {
      constexpr int kRepeats = 40;
      std::vector<std::uint16_t> base(c.t * kH), cur(c.t * kH);
      run(st);
      out.copy_to_host_async(base.data(), out.size_bytes(), st);
      stream.synchronize();
      int mismatched_runs = 0;
      std::size_t max_diff_elems = 0;
      for (int r = 0; r < kRepeats; ++r) {
        run(st);
        out.copy_to_host_async(cur.data(), out.size_bytes(), st);
        stream.synchronize();
        std::size_t diffs = 0;
        for (std::size_t i = 0; i < base.size(); ++i) {
          if (cur[i] != base[i]) ++diffs;
        }
        if (diffs > 0) {
          ++mismatched_runs;
          max_diff_elems = std::max(max_diff_elems, diffs);
        }
      }
      if (c.stage == 2 && mismatched_runs > 0) {
        throw std::runtime_error("deterministic mode was not bitwise identical on " + shape);
      }
      std::cerr << "[repeat] " << cfg.name << " " << shape << " mismatched_runs="
                << mismatched_runs << "/" << kRepeats << " max_diff_elems=" << max_diff_elems
                << "/" << base.size() << "\n";
    }
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  const bool profile = argc == 2 && std::string(argv[1]) == "--profile";
  const bool repeat = argc == 2 && std::string(argv[1]) == "--repeat";
  if (argc != 1 && !profile && !repeat) {
    std::cerr << "Usage: baryte_bench_moe_down_scatter [--profile|--repeat]\n";
    return 1;
  }
  const auto spec = RooflineSpec::from_device_info(query_device_info(0));
  CudaStream stream;
  L2CacheFlusher flush(spec.l2_cache_bytes);

  std::vector<Case> cases;
  for (int e : {64, 128}) {
    const bool asym = (e == 128);
    if (profile) {
      for (int t : {1, 64, 512}) {
        for (int stage : {1, 2}) cases.push_back({e, t, asym, false, stage});
      }
      cases.push_back({e, 64, asym, true, 1});
      cases.push_back({e, 64, asym, true, 2});
    } else {
      for (int t : {1, 8, 64, 512}) {
        for (int stage : {0, 1, 2}) cases.push_back({e, t, asym, false, stage});
      }
      // Single-expert collapse contention probe at T=64.
      for (int stage : {1, 2}) cases.push_back({e, 64, asym, true, stage});
    }
  }

  std::vector<BenchResult> results;
  if (!profile) {
    std::mt19937 rng(3405);
    std::shuffle(cases.begin(), cases.end(), rng);
  }
  BenchConfig read{"read", std::to_string(flush.size_bytes()), 1500, 101, false,
                   flush.size_bytes(), 0.};
  results.push_back(run_benchmark(read, spec, flush, stream, [&](cudaStream_t s) { flush.flush(s); }));
  for (auto c : cases) {
    results.push_back(c.asym ? measure<true>(c, spec, stream, flush, profile, repeat)
                             : measure<false>(c, spec, stream, flush, profile, repeat));
  }
  std::cout << format_bench_json(results, spec) << '\n';
}
