// Whole-model decode and prefill latency of the paged path against the contiguous reference, on a real
// checkpoint and real text. A step is everything between two forwards: metadata and token upload, then
// embedding through logits. `gpu_ms` spans it on the device, host stalls included, and `submit_ms` is
// how long the host is busy before it can do anything else.

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_graph.h"
#include "kernels/linear/cublas_gemm.h"
#include "micro/bench_harness.h"
#include "runtime/model/transformer_model.h"

namespace {

using namespace baryte;
using namespace baryte::bench;
using Clock = std::chrono::steady_clock;

constexpr int kSamples = 31, kWarmup = 5, kTraced = 4, kFill = 32;
const std::array<const char*, 3> kPaths{"contiguous", "paged_fp16", "paged_kivi"};

struct Text {
  std::vector<std::int32_t> ids;
  std::int64_t at(int row, int position) const {
    return ids[(std::size_t(row) * 3001 + position) % ids.size()];
  }
};

// One KV cache holding `rows` equally long sequences of different text.
class Path {
 public:
  Path(int kind, const TransformerModel& model, const Text& text, int rows, int max_len, int chunk,
       cublasHandle_t blas, cudaStream_t stream)
      : model_(model), text_(text), rows_(rows), blas_(blas), stream_(stream) {
    const auto& c = model.config();
    if (!kind) {
      kv_ = ContiguousKVCache::from_model_config(c, max_len, rows);
      ids_.allocate(std::size_t(rows) * chunk * sizeof(std::int64_t));
      return;
    }
    const PagedKVFormat format{kind == 1 ? KVDType::FP16 : KVDType::INT4_KIVI, kind == 1 ? 0 : 128, chunk};
    manager_ = std::make_unique<PagedKVCacheManager>(
        PagedKVCacheManager::Config{rows * ((max_len + 15) / 16), rows, max_len});
    pool_ = std::make_unique<PagedKVPool>(*manager_, c.num_hidden_layers, c.num_key_value_heads,
                                          rows * chunk, format);
    for (int i = 0; i < rows; ++i) BARYTE_CHECK(manager_->allocate(i), "allocate failed");
    model.reserve_paged(*pool_, ws_);
  }

  void clear() {
    length_ = 0;
    if (!pool_) return kv_.reset();
    for (int i = 0; i < rows_; ++i) manager_->preempt(i);
  }

  // Appends `tokens` to every row.
  void step(int tokens) {
    host_.clear();
    for (int i = 0; i < rows_; ++i)
      for (int t = 0; t < tokens; ++t) host_.push_back(text_.at(i, length_ + t));
    length_ += tokens;
    if (!pool_) {
      ids_.copy_from_host_async(host_.data(), host_.size() * sizeof(host_[0]), stream_);
      (void)model_.forward_logits(ids_.data_as<std::int64_t>(), nullptr, rows_, tokens, kv_, blas_,
                                  ws_, true, nullptr, stream_);
      return;
    }
    batch_.clear();
    for (int i = 0; i < rows_; ++i) {
      BARYTE_CHECK(pool_->append(i, tokens, stream_), "Out of KV blocks");
      batch_.push_back({i, tokens});
    }
    BARYTE_CHECK(pool_->try_upload(batch_, stream_, host_), "Upload still in flight");
    forward();
  }

  // Runs the uploaded batch again, which rewrites the same KV entries.
  void forward() {
    auto ctx = AttentionContext::from_paged_kv(*pool_);
    (void)model_.forward_logits(ForwardBatch::from_paged(*pool_), ctx, blas_, ws_, true, nullptr, stream_);
  }

  void fill(int length) {
    clear();
    while (length_ < length) {
      step(std::min(kFill, length - length_));
      BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
  }
  bool paged() const { return pool_ != nullptr; }

 private:
  const TransformerModel& model_;
  const Text& text_;
  int rows_, length_ = 0;
  cublasHandle_t blas_;
  cudaStream_t stream_;
  ContiguousKVCache kv_;
  std::unique_ptr<PagedKVCacheManager> manager_;
  std::unique_ptr<PagedKVPool> pool_;
  std::vector<PagedKVPool::Row> batch_;
  TransformerModelWorkspace ws_;
  std::vector<std::int64_t> host_;
  DeviceBuffer ids_;
};

struct Bench {
  const TransformerModel& model;
  const Text& text;
  cublasHandle_t blas;
  CudaStream& stream;
  L2CacheFlusher& flush;
  std::mt19937 random{510};

  // decode: every row grows by one token per sample. prefill: one row of `tokens`, from empty.
  void run(bool decode, int rows, int tokens, int context) {
    const int chunk = decode ? kFill : tokens;
    const int max_len = decode ? context + kSamples + kWarmup : tokens;
    std::vector<std::unique_ptr<Path>> paths;
    for (int kind = 0; kind < 3; ++kind) {
      paths.push_back(std::make_unique<Path>(kind, model, text, rows, max_len, chunk, blas, stream.get()));
      if (decode) paths.back()->fill(context);
    }
    std::array<std::vector<double>, 3> gpu, submit;
    CudaEvent start, stop;
    std::array<int, 3> order{0, 1, 2};
    for (int i = -kWarmup; i < kSamples; ++i) {
      std::shuffle(order.begin(), order.end(), random);
      for (const int k : order) {
        if (!decode) paths[k]->clear();
        flush.flush(stream.get());
        stream.synchronize();
        const auto t0 = Clock::now();
        start.record(stream.get());
        paths[k]->step(decode ? 1 : tokens);
        const auto t1 = Clock::now();
        stop.record(stream.get());
        stop.synchronize();
        if (i < 0) continue;
        gpu[k].push_back(CudaEvent::elapsed_ms(start, stop));
        submit[k].push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      }
    }
    for (int k = 0; k < 3; ++k) {
      for (auto* v : {&gpu[k], &submit[k]}) std::sort(v->begin(), v->end());
      std::printf("%s,%s,%d,%d,%d,%.3f,%.3f,%.3f\n", decode ? "decode" : "prefill", kPaths[k], rows,
                  decode ? 1 : tokens, decode ? context : 0, compute_percentile(gpu[k], 0.5),
                  compute_percentile(gpu[k], 0.95), compute_percentile(submit[k], 0.5));
      std::fflush(stdout);
    }
  }

  // Captures decode forwards only, so anything but kernel launches in the trace belongs to them.
  void trace(int kind, int rows, int context, bool replay) {
    Path path(kind, model, text, rows, context + kWarmup + kTraced, kFill, blas, stream.get());
    path.fill(context);
    for (int i = 0; i < kWarmup; ++i) {
      path.step(1);
      stream.synchronize();
    }
    CudaGraph graph;
    if (replay) graph = CudaGraph(stream.get(), [&] { path.forward(); });
    stream.synchronize();
    BARYTE_CUDA_CHECK(cudaProfilerStart());
    for (int i = 0; i < kTraced; ++i)
      replay ? graph.launch(stream.get()) : path.paged() ? path.forward() : path.step(1);
    stream.synchronize();
    BARYTE_CUDA_CHECK(cudaProfilerStop());
  }
};

std::vector<int> parse_list(const std::string& csv) {
  std::vector<int> out;
  std::stringstream in(csv);
  for (std::string item; std::getline(in, item, ',');) out.push_back(std::stoi(item));
  return out;
}

}  // namespace

int main(int argc, char** argv) try {
  std::string dir, tokens, trace, replay = "0";
  std::vector<int> batches{1, 8, 32}, prefills{128, 512};
  int context = 256;
  for (int i = 1; i < argc; i += 2) {
    const std::string flag = argv[i], value = i + 1 < argc ? argv[i + 1] : "";
    if (value.empty()) throw std::invalid_argument("Missing value for " + flag);
    if (flag == "--model-dir") dir = value;
    else if (flag == "--tokens") tokens = value;
    else if (flag == "--batches") batches = parse_list(value);
    else if (flag == "--prefills") prefills = parse_list(value);
    else if (flag == "--context") context = std::stoi(value);
    else if (flag == "--trace") trace = value;
    else if (flag == "--replay") replay = value;
    else throw std::invalid_argument("Unknown flag " + flag);
  }
  if (dir.empty() || tokens.empty()) {
    std::fprintf(stderr,
                 "Usage: baryte_bench_paged_forward --model-dir <dir> --tokens <raw int32 file>\n"
                 "       [--batches 1,8,32] [--prefills 128,512] [--context 256]\n"
                 "       [--trace contiguous|paged_fp16|paged_kivi [--replay 1]]  (first batch size, for\n"
                 "       nsys, --replay from a CUDA graph)\n");
    return 1;
  }
  Text text;
  {
    std::ifstream in(tokens, std::ios::binary);
    const std::string raw((std::istreambuf_iterator<char>(in)), {});
    text.ids.resize(raw.size() / 4);
    std::copy_n(raw.data(), text.ids.size() * 4, reinterpret_cast<char*>(text.ids.data()));
    BARYTE_CHECK(!text.ids.empty(), "Cannot read " + tokens);
  }
  CudaStream stream;
  kernels::CublasHandle blas;
  const auto spec = RooflineSpec::from_device_info(query_device_info());
  L2CacheFlusher flush(spec.l2_cache_bytes);
  const auto model = TransformerModel::load_from_dir(dir, stream.get(), /*fuse_gate_up=*/true);
  BARYTE_CHECK(model.uses_fused_moe(), "Checkpoint cannot use the four-stage MoE op");
  Bench bench{model, text, blas.get(), stream, flush};
  if (!trace.empty()) {
    const auto kind = std::find(kPaths.begin(), kPaths.end(), trace) - kPaths.begin();
    BARYTE_CHECK(kind < 3 && !batches.empty(), "Unknown path: " + trace);
    BARYTE_CHECK(replay == "0" || kind, "The contiguous path cannot be captured");
    bench.trace(int(kind), batches[0], context, replay != "0");
    return 0;
  }
  std::printf("# %s\nmode,path,rows,tokens_per_row,context,gpu_ms_p50,gpu_ms_p95,submit_ms_p50\n",
              spec.device_name.c_str());
  std::vector<std::array<int, 2>> cases;  // {decode, size}
  for (const int b : batches) cases.push_back({1, b});
  for (const int t : prefills) cases.push_back({0, t});
  std::shuffle(cases.begin(), cases.end(), bench.random);
  for (const auto [decode, size] : cases)
    decode ? bench.run(true, size, 1, context) : bench.run(false, 1, size, 0);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
