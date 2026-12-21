// Compare graph replays on the same fragmented histories. Include the
// page-closing step (maximum writer work) in the scatter + attention run.
#include <cuda_profiler_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

#include "kernels/attention/paged_attention.h"
#include "kernels/attention/quantized_kv.h"
#include "micro/paged_bench.cuh"

namespace {
using namespace baryte;
using namespace baryte::bench;
using namespace baryte::bench::paged;
using namespace baryte::kernels;

constexpr int B = 8, Chunk = 256, Window = 128, Ring = Window / 16 + Chunk / 16 + 1;
constexpr KVFormat Formats[] = {KVFormat::kInt8, KVFormat::kInt4, KVFormat::kKivi};
constexpr const char* Names[] = {"fp16", "int8", "int4", "kivi", "read"};

void run(bool mha, int length, int samples, unsigned seed, const std::string& mode) {
  const auto spec = RooflineSpec::from_device_info(query_device_info());
  L2CacheFlusher flush(spec.l2_cache_bytes, 64 << 20);
  CudaStream stream;
  const auto s = stream.get();
  const int kv = mha ? 16 : 4, heads = mha ? 16 : 32, pages = length / 16;
  const int blocks = B * pages, stride = (heads + 2 * kv) * 128;
  const auto full = std::size_t(length) * kv * 512;
  std::mt19937 rng(seed);
  std::vector<int> ids(blocks), slots(B * length), offsets(B + 1);
  std::vector<std::int64_t> positions(B * length);
  std::iota(ids.begin(), ids.end(), 0);
  std::shuffle(ids.begin(), ids.end(), rng);
  // Pack all sequences chunk by chunk, with independent physical pages.
  for (int b = 0; b < B; ++b) {
    offsets[b + 1] = (b + 1) * Chunk;
    for (int t = 0; t < length; ++t) {
      const int idx = (t / Chunk * B + b) * Chunk + t % Chunk;
      positions[idx] = t;
      slots[idx] = 16 * ids[b * pages + t / 16] + t % 16;
    }
  }
  DeviceBuffer tbl(blocks * sizeof(int)), pos(positions.size() * 8), slot(slots.size() * 4);
  DeviceBuffer cu(offsets.size() * 4), lens(B * 4);
  tbl.copy_from_host(ids.data(), tbl.size_bytes());
  slot.copy_from_host(slots.data(), slot.size_bytes());
  pos.copy_from_host(positions.data(), pos.size_bytes());
  cu.copy_from_host(offsets.data(), cu.size_bytes());
  DeviceBuffer fp(B * full), ring(B * Ring * 16 * kv * 512), packed[3];
  DeviceBuffer sink(B * full / 16384 * sizeof(unsigned));
  DeviceBuffer rope(length * 128 * 4), w(heads * 128 * 2);
  DeviceBuffer x(B * Chunk * stride * 2), q(B * Chunk * heads * 256), out(B * heads * 256);
  auto* keys = fp.data_as<__half>();
  auto* cosine = rope.data_as<float>();
  auto* sine = cosine + length * 64;
  launch_build_rope_tables_f32(cosine, sine, length, 128, mha ? 1e4 : 1e6, s);
  initialize<<<heads, 128, 0, s>>>(w.data_as<__half>(), heads * 128);
  for (int j = 0; j < 3; ++j)
    packed[j].allocate(std::size_t(blocks) * kv * kv_record_bytes(Formats[j]));

  PagedAttentionF16 ref{q.data_as<__half>(), {keys, keys + B * full / 4, blocks, kv},
                        tbl.data_as<int>(), lens.data_as<int>(), nullptr,
                        out.data_as<__half>(), B, heads, B, pages};
  auto batch = [&](int j) {
    const bool kivi = j == 2;
    return QuantizedBatch{
        {packed[j].data_as<std::uint8_t>(), kivi ? ring.data_as<__half>() : nullptr,
         blocks, kv, Formats[j], kivi ? Window : 0, kivi ? Ring : 0},
        ref.block_tables, ref.seq_lens, ref.cu_seqlens_q, ref.tokens, heads, ref.sequences, pages};
  };
  auto scatter = [&](int v, int offset) {
    auto* input = x.data_as<__half>();
    auto* weight = w.data_as<__half>();
    const auto* p = pos.data_as<std::int64_t>() + offset;
    const RopeTablesView rope_view{cosine, sine, length, 128};
    if (v == 0) {
      launch_qk_norm_rope_scatter_f16(
          {input, stride, weight, weight, p, rope_view, slot.data_as<int>() + offset,
           ref.cache, q.data_as<__half>(), ref.tokens, heads, 1e-6f, !mha}, s);
    } else {
      launch_quantized_scatter({batch(v - 1), input, weight, weight, p, rope_view,
                                q.data_as<__half>(), 1e-6f, !mha}, s);
    }
  };

  ref.tokens = B * Chunk;
  ref.cu_seqlens_q = cu.data_as<int>();
  std::array<int, B> lengths{};
  for (int t = 0; t < length; t += Chunk) {
    lengths.fill(t + Chunk);
    lens.copy_from_host_async(lengths.data(), lens.size_bytes(), s);
    const int n = B * Chunk * stride;
    initialize<<<n / 256, 256, 0, s>>>(x.data_as<__half>(), n, seed + t);
    for (int v = 0; v < 4; ++v) scatter(v, t * B);
    stream.synchronize();
  }
  for (int b = 0; b < B; ++b) {
    positions[b] = length - 1;
    slots[b] = ids[(b + 1) * pages - 1] * 16 + 15;
  }
  slot.copy_from_host(slots.data(), B * 4);
  pos.copy_from_host(positions.data(), B * 8);
  ref.cu_seqlens_q = nullptr;
  std::size_t bytes = 0;
  for (int b = 1; b <= B; ++b) {
    ref.tokens = ref.sequences = b;
    bytes = std::max(bytes, paged_attention_workspace_bytes(ref));
    bytes = std::max(bytes, quantized_attention_workspace_bytes(batch(2)));
  }
  DeviceBuffer tmp(bytes);
  auto launch = [&](int v, bool write) {
    if (write) scatter(v, 0);
    if (!v) launch_paged_attention_f16(ref, tmp.data(), bytes, s);
    else launch_quantized_attention(batch(v - 1), ref.q, ref.out, tmp.data(), bytes, s);
  };
  auto read = [&](int b) {
    read_only<<<static_cast<unsigned>(b * full / 16384), 256, 0, s>>>(
        fp.data_as<uint4>(), sink.data_as<unsigned>());
    BARYTE_CUDA_CHECK_LAST();
  };
  Graph graphs[B][9];
  std::vector<std::pair<int, int>> order;
  for (int b = 1; b <= B; ++b) {
    ref.tokens = ref.sequences = b;
    for (int j = 0; j < 9; ++j) {
      auto& graph = graphs[b-1][j];
      graph.capture(s, [&] {
        if (j == 8) read(b);
        else launch(j % 4, j >= 4);
      });
      order.emplace_back(b, j);
    }
  }
  for (int v = 0; v < 4; ++v) {
    launch(v, true);
    stream.synchronize();
    std::vector<__half> result(out.size_bytes() / 2);
    out.copy_to_host(result.data(), out.size_bytes());
    for (auto value : result)
      if (!std::isfinite(__half2float(value))) throw std::runtime_error("Nonfinite decode");
  }
  const auto start = std::chrono::steady_clock::now();
  do {
    read(B);
    stream.synchronize();
  } while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(750));
  if (mode == "--trace" || mode == "--profile") {
    BARYTE_CUDA_CHECK(cudaProfilerStart());
    for (int b : {1, B}) {
      ref.tokens = ref.sequences = b;
      for (int v = 0; v < 4; ++v) {
        if (mode == "--profile") launch(v, true);
        else for (int i = 0; i < 10; ++i)
          BARYTE_CUDA_CHECK(cudaGraphLaunch(graphs[b-1][4+v].exec, s));
      }
    }
    stream.synchronize();
    BARYTE_CUDA_CHECK(cudaProfilerStop());
    return;
  }
  CudaEvent begin, end;
  for (int i = -5; i < samples; ++i) {
    std::shuffle(order.begin(), order.end(), rng);
    for (const auto& [b, j] : order) {
      auto& graph = graphs[b-1][j];
      flush.flush(s);
      begin.record(s);
      BARYTE_CUDA_CHECK(cudaGraphLaunch(graph.exec, s));
      end.record(s);
      end.synchronize();
      if (i >= 0) graph.samples.push_back(CudaEvent::elapsed_ms(begin, end));
    }
  }
  std::sort(order.begin(), order.end());
  for (auto& row : graphs)
    for (auto& graph : row) std::sort(graph.samples.begin(), graph.samples.end());
  std::printf("model,length,batch,stage,format,median_us,p95_us,GB_s,peak_pct,read_GB_s,read_pct,TFLOPS,speedup\n");
  for (const auto& [b, j] : order) {
    const auto& row = graphs[b-1];
    const int v = j == 8 ? 4 : j % 4;
    const int hot = v == 3 ? Window : 0;
    const auto useful = v == 0 || v == 4 ? full :
        std::size_t(kv) * (hot * 512 + (length - hot) / 16 * kv_record_bytes(Formats[v-1]));
    const double ms = compute_percentile(row[j].samples, 0.5);
    const double base = compute_percentile(row[(j / 4) * 4].samples, 0.5);
    const double bw = b * full / (compute_percentile(row[8].samples, 0.5) * 1e6);
    const auto m = evaluate_roofline(ms, b * useful, v == 4 ? 0 : 4.0*b*length*heads*128, spec);
    std::printf("%s,%d,%d,%s,%s,%.3f,%.3f,%.3f,%.2f,%.3f,%.2f,%.4f,%.4f\n",
                mha ? "mha" : "gqa", length, b, j < 4 ? "attention" : j < 8 ? "both" : "read",
                Names[v], ms*1000, compute_percentile(row[j].samples, 0.95)*1000,
                m.achieved_bw_gbps, m.pct_peak_dram_bw, bw, 100*m.achieved_bw_gbps/bw,
                m.achieved_tflops, base/ms);
  }
}
}  // namespace

int main(int argc, char** argv) try {
  const std::string mode = argc > 1 ? argv[1] : "--sweep";
  const std::string model = argc > 2 ? argv[2] : "gqa";
  const int n = argc > 3 ? std::stoi(argv[3]) : 32768;
  const int samples = argc > 4 ? std::stoi(argv[4]) : 51;
  const unsigned seed = argc > 5 ? std::stoul(argv[5]) : 4401;
  if ((mode != "--sweep" && mode != "--profile" && mode != "--trace") ||
      (model != "gqa" && model != "mha") || n < Chunk || n > 32768 || n % Chunk ||
      samples <= 0 || argc > 6)
    throw std::invalid_argument("Expected [--sweep|--profile|--trace] [gqa|mha] [length] [samples] [seed]");
  run(model == "mha", n, samples, seed, mode);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
