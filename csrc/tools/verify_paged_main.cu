// Checks the paged runtime on a real checkpoint and prints one JSON report.
//
//   layers   every layer against the contiguous reference on the checkpoint's own weights, with
//            the reference input (isolated) and with its own (chained). One layer pair is loaded
//            at a time, so this fits wherever the model itself does.
//   greedy   whole-model logits and greedy tokens against the contiguous path
//   ragged   mixed prefill chunks and decodes against each sequence run alone
//   graph    decode steps replayed from CUDA graphs against the same padded batches launched kernel by
//            kernel, which must agree bit for bit, and against the batches without padding
//   serve    concurrent requests under the scheduler against each request run alone, and the serving
//            engine with graphs and overlap against itself without them
//   quality  a quantized KV format against FP16 KV over a token stream, in fixed blocks
//   free     greedy generation on a quantized format, scored against FP16 KV on the same tokens
//
// Isolated layers are held to the fixed parity bounds, except on tokens where a routing near-tie rounds
// the other way and swaps an expert. Decoding one token at a time shows which tokens those are. In a
// prefill they can only be counted, so the misses there must not outnumber the swapped expert slots.
// Swaps have to stay rare, or a wrong layer could excuse itself by rerouting its tokens.
// Whole models amplify both effects from layer to layer, so there the reference is also
// compared with itself under smaller prefill chunks, which changes nothing but rounding. A path passes
// when its typical, tail and KL errors and its greedy flips stay within twice that control. `greedy`
// also splits decode tokens by whether both paths chose the same experts for that token.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_stream.h"
#include "kernels/elementwise/embedding.h"
#include "kernels/linear/cublas_gemm.h"
#include "runtime/loader/tensor_convert.h"
#include "runtime/model/sampler.h"
#include "runtime/model/step_runner.h"
#include "runtime/model/transformer_model.h"
#include "runtime/scheduler/serving_engine.h"

namespace {

using namespace baryte;
using Row = PagedKVPool::Row;
using Tokens = std::vector<std::int64_t>;

struct RowScore {
  double err2, ref2, act2, dot;
  double kl;               // D_KL(reference || actual), nats
  double nll_ref, nll_act;  // of the target token, zero without targets
  double worst;            // largest |a - r| / (atol + rtol * max(|r|, rms(r)))
  double gap, bound;       // reference gap between both greedy tokens, and what parity allows
  int top_ref, top_act;
  int finite;
};

constexpr int kThreads = 256;
constexpr double kInf = std::numeric_limits<double>::infinity();

__device__ double reduce(double (&slots)[kThreads], double value, bool maximum = false) {
  slots[threadIdx.x] = value;
  __syncthreads();
  for (int step = kThreads / 2; step; step /= 2) {
    if (threadIdx.x < step) {
      const double other = slots[threadIdx.x + step];
      slots[threadIdx.x] = maximum ? fmax(slots[threadIdx.x], other) : slots[threadIdx.x] + other;
    }
    __syncthreads();
  }
  const double out = slots[0];
  __syncthreads();
  return out;
}

// Lowest index wins ties, as in the sampler.
__device__ int top(const __half* x, int n, float (&value)[kThreads], int (&index)[kThreads]) {
  float best = -std::numeric_limits<float>::infinity();
  int at = INT_MAX;
  for (int i = threadIdx.x; i < n; i += kThreads) {
    const float v = __half2float(x[i]);
    if (v > best) best = v, at = i;
  }
  value[threadIdx.x] = best;
  index[threadIdx.x] = at;
  __syncthreads();
  for (int step = kThreads / 2; step; step /= 2) {
    if (threadIdx.x < step) {
      const int o = threadIdx.x + step, t = threadIdx.x;
      if (value[o] > value[t] || (value[o] == value[t] && index[o] < index[t])) {
        value[t] = value[o];
        index[t] = index[o];
      }
    }
    __syncthreads();
  }
  const int out = index[0];
  __syncthreads();
  return out;
}

__global__ void score_kernel(const __half* actual, const __half* reference,
                             const std::int64_t* targets, int width, double atol, double rtol,
                             RowScore* out) {
  __shared__ double slots[kThreads];
  __shared__ float values[kThreads];
  __shared__ int indices[kThreads];
  const __half* a = actual + std::size_t(blockIdx.x) * width;
  const __half* r = reference + std::size_t(blockIdx.x) * width;
  double err2 = 0, ref2 = 0, act2 = 0, dot = 0, bad = 0;
  for (int i = threadIdx.x; i < width; i += kThreads) {
    const double x = __half2float(a[i]), y = __half2float(r[i]);
    err2 += (x - y) * (x - y);
    ref2 += y * y;
    act2 += x * x;
    dot += x * y;
    bad += !isfinite(x) || !isfinite(y);
  }
  RowScore s{};
  s.err2 = reduce(slots, err2);
  s.ref2 = reduce(slots, ref2);
  s.act2 = reduce(slots, act2);
  s.dot = reduce(slots, dot);
  s.finite = reduce(slots, bad) == 0;
  s.top_act = top(a, width, values, indices);
  s.top_ref = top(r, width, values, indices);
  if (s.finite) {
    const float max_a = __half2float(a[s.top_act]), max_r = __half2float(r[s.top_ref]);
    const double rms = sqrt(s.ref2 / width), other = __half2float(r[s.top_act]);
    s.gap = max_r - other;
    s.bound = 2 * atol + rtol * (fmax(fabs(double(max_r)), rms) + fmax(fabs(other), rms));
    double za = 0, zr = 0, worst = 0;
    for (int i = threadIdx.x; i < width; i += kThreads) {
      const float x = __half2float(a[i]), y = __half2float(r[i]);
      za += expf(x - max_a);
      zr += expf(y - max_r);
      worst = fmax(worst, fabs(double(x) - y) / (atol + rtol * fmax(fabs(double(y)), rms)));
    }
    const double log_za = log(reduce(slots, za)), log_zr = log(reduce(slots, zr));
    s.worst = reduce(slots, worst, true);
    double kl = 0;
    for (int i = threadIdx.x; i < width; i += kThreads) {
      const double lr = double(__half2float(r[i])) - max_r - log_zr;
      const double la = double(__half2float(a[i])) - max_a - log_za;
      kl += exp(lr) * (lr - la);
    }
    s.kl = reduce(slots, kl);
    if (targets) {
      const auto t = targets[blockIdx.x];
      s.nll_ref = -(double(__half2float(r[t])) - max_r - log_zr);
      s.nll_act = -(double(__half2float(a[t])) - max_a - log_za);
    }
  }
  if (threadIdx.x == 0) out[blockIdx.x] = s;
}

struct Tolerance {
  double rel_rmse, atol, rtol, cosine;
};
constexpr Tolerance kW4{3e-3, 2e-3, 5e-3, 0.9998};
constexpr Tolerance kChain{2e-3, 1e-3, 5e-3, 0.9999};
constexpr int kSwapLimit = 16;  // at most one token in this many may change experts in one layer

double rel_rmse(const RowScore& s) {
  return s.finite ? std::sqrt(s.err2 / std::max(s.ref2, 1e-30)) : kInf;
}

class Scorer {
 public:
  explicit Scorer(cudaStream_t stream) : stream_(stream) {}
  std::vector<RowScore> operator()(const __half* actual, const __half* reference, int rows,
                                   int width, const Tolerance& tol = kW4,
                                   const std::int64_t* targets = nullptr) {
    if (out_.size_bytes() < rows * sizeof(RowScore)) out_.allocate(rows * sizeof(RowScore));
    score_kernel<<<rows, kThreads, 0, stream_>>>(actual, reference, targets, width, tol.atol,
                                                tol.rtol, out_.data_as<RowScore>());
    BARYTE_CUDA_CHECK_LAST();
    std::vector<RowScore> host(rows);
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(host.data(), out_.data(), rows * sizeof(RowScore),
                                      cudaMemcpyDeviceToHost, stream_));
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return host;
  }

 private:
  cudaStream_t stream_;
  DeviceBuffer out_;
};

std::string number(double v) {
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.8g", v);
  return std::isfinite(v) ? buf : "null";
}

double quantile(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, std::size_t(q * v.size()))];
}

// Token-level parity. `misses` counts tokens outside any bound.
struct Parity {
  Tolerance tol = kW4;
  std::vector<double> errors;
  double dot = 0, act2 = 0, ref2 = 0, worst = 0, kl = 0;
  int misses = 0, flips = 0, beyond = 0;
  std::string ties;

  void add(const std::vector<RowScore>& rows) {
    for (const auto& s : rows) {
      errors.push_back(rel_rmse(s));
      dot += s.dot;
      act2 += s.act2;
      ref2 += s.ref2;
      worst = std::max(worst, s.finite ? s.worst : kInf);
      misses += !(errors.back() <= tol.rel_rmse && s.finite && s.worst <= 1);
      kl += s.finite ? s.kl : kInf;
      if (s.top_act == s.top_ref) continue;
      beyond += !(s.gap <= s.bound);
      if (++flips <= 16)
        ties += (flips > 1 ? ",[" : "[") + number(s.gap) + "," + number(s.bound) + "]";
    }
  }
  double mean_kl() const { return kl / double(errors.size()); }
  double cosine() const { return errors.empty() ? 1 : dot / std::sqrt(act2 * ref2); }
  bool ok() const { return !errors.empty() && !misses && cosine() >= tol.cosine; }
  bool within(const Parity& control) const {
    return !errors.empty() && std::isfinite(mean_kl()) && mean_kl() <= 2 * control.mean_kl() &&
           flips <= 2 * control.flips && beyond <= 2 * control.beyond &&
           quantile(errors, 0.5) <= 2 * quantile(control.errors, 0.5) &&
           quantile(errors, 0.99) <= 2 * quantile(control.errors, 0.99);
  }
  std::string json() const {
    return "{\"tokens\":" + std::to_string(errors.size()) + ",\"misses\":" +
           std::to_string(misses) + ",\"rel_rmse_p50\":" + number(quantile(errors, 0.5)) +
           ",\"rel_rmse_p99\":" + number(quantile(errors, 0.99)) + ",\"rel_rmse_max\":" +
           number(quantile(errors, 1)) + ",\"max_elem_tol_ratio\":" + number(worst) +
           ",\"cosine\":" + number(cosine()) + "}";
  }
  std::string logits_json() const {
    auto out = json();
    out.back() = ',';
    return out + "\"mean_kl\":" + number(mean_kl()) + ",\"top1_flips\":" + std::to_string(flips) +
           ",\"flips_beyond_bound\":" + std::to_string(beyond) + ",\"flip_gap_and_bound\":[" + ties +
           "]}";
  }
};

struct Args {
  std::filesystem::path model_dir, tokens;
  std::string mode = "layers";
  PagedKVFormat format{KVDType::INT4_KIVI, 128, 512};
  int prefill = 128, decode = 16, block = 8192, blocks = 0, chunk = 512, sequences = 8;
  int slots = 24, kv_percent = 100, budget = 0;
  std::vector<int> graph_rows;  // the runtime's own choice if empty
};

KVDType parse_format(const std::string& s) {
  const std::map<std::string, KVDType> names{{"fp16", KVDType::FP16}, {"int8", KVDType::INT8},
                                             {"int4", KVDType::INT4}, {"kivi", KVDType::INT4_KIVI}};
  const auto it = names.find(s);
  BARYTE_CHECK(it != names.end(), "Unknown KV format: " + s);
  return it->second;
}

Tokens read_tokens(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  BARYTE_CHECK(static_cast<bool>(in), "Cannot open token file: " + path.string());
  std::vector<std::int32_t> ids(static_cast<std::size_t>(in.tellg()) / 4);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
  BARYTE_CHECK(static_cast<bool>(in) && !ids.empty(), "Cannot read token file");
  return {ids.begin(), ids.end()};
}

// One pool with its manager. `step` grows, uploads and runs a batch without waiting for it.
struct Engine {
  PagedKVCacheManager manager;
  PagedKVPool pool;
  cudaStream_t stream;

  Engine(const ModelConfig& c, PagedKVFormat f, int sequences, int max_len, int max_tokens,
         cudaStream_t s)
      : manager({sequences * ((max_len + 15) / 16), sequences, max_len}),
        pool(manager, c.num_hidden_layers, c.num_key_value_heads, max_tokens, f),
        stream(s) {
    for (int i = 0; i < sequences; ++i) BARYTE_CHECK(manager.allocate(i), "allocate failed");
  }

  void upload(const std::vector<Row>& rows, const Tokens& ids) {
    for (const Row r : rows)
      BARYTE_CHECK(pool.append(r.sequence, r.new_tokens, stream), "Out of KV blocks");
    if (!pool.try_upload(rows, stream, ids)) {
      BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
      BARYTE_CHECK(pool.try_upload(rows, stream, ids), "Upload still in flight");
    }
  }

  void step(const TransformerModel& model, TransformerModelWorkspace& ws, cublasHandle_t blas,
            const std::vector<Row>& rows, const Tokens& ids, __half* out, bool last_only = false,
            ModelTelemetry* telemetry = nullptr) {
    upload(rows, ids);
    auto ctx = AttentionContext::from_paged_kv(pool);
    (void)model.forward_logits(ForwardBatch::from_paged(pool), ctx, blas, ws, last_only, out, stream,
                               telemetry);
  }
};

int run_layers(const Args& a, cudaStream_t stream, cublasHandle_t blas) {
  const auto config = ModelConfig::from_file(a.model_dir);
  const auto registry = SafetensorsRegistry::open_dir(a.model_dir);
  const auto quant = W4A16QuantConfig::try_load_from_dir(a.model_dir);
  const int len = a.prefill + a.decode, hidden = config.hidden_size;
  Tokens ids = read_tokens(a.tokens);
  BARYTE_CHECK(int(ids.size()) >= len, "Token file is shorter than prefill + decode");
  ids.resize(len);

  DeviceBuffer d_ids(len * sizeof(std::int64_t));
  d_ids.copy_from_host_async(ids.data(), d_ids.size_bytes(), stream);
  const auto bytes = std::size_t(len) * hidden * sizeof(__half);
  DeviceBuffer ref(bytes), own(bytes), ctl(bytes);
  DeviceBuffer ref_out(bytes), own_out(bytes), ctl_out(bytes), iso_out(bytes);
  {
    const auto& tv = registry.get_tensor("model.embed_tokens.weight");
    DeviceBuffer embed(tv.nbytes);
    std::vector<__half> scratch;
    upload_f16_or_bf16_to_device(tv, embed.data(), scratch, stream);
    kernels::launch_embedding_f16(embed.data_as<__half>(), d_ids.data_as<std::int64_t>(),
                                  ref.data_as<__half>(), len, config.vocab_size, hidden, stream);
    for (auto* copy : {&own, &ctl})
      BARYTE_CUDA_CHECK(
          cudaMemcpyAsync(copy->data(), ref.data(), bytes, cudaMemcpyDeviceToDevice, stream));
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  const auto rope = RopeCache::build(config.max_position_embeddings, config.head_dim,
                                     config.rope_theta, stream);
  auto kv = ContiguousKVCache::from_model_config(config, len, 1);
  auto ctl_kv = ContiguousKVCache::from_model_config(config, len, 1);
  Engine iso(config, {}, 1, len, a.prefill, stream), chain(config, {}, 1, len, a.prefill, stream);
  TransformerLayerWorkspace ref_ws, ws;
  Scorer score(stream);

  const auto load = [&](int l, bool fuse) {
    return quant ? TransformerLayer::load_from_w4a16_registry(config, *quant, l, registry, stream, fuse)
                 : TransformerLayer::load_from_registry(config, l, registry, stream);
  };
  bool ok = true, fused = true;
  std::string layers;
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    const auto reference = load(l, false), layer = load(l, true);
    layer.reserve_paged(iso.pool, ws);
    fused &= !layer.is_moe() || layer.uses_fused_moe();
    for (auto* e : {&iso, &chain}) e->manager.preempt(0);
    Parity prefill, decode, decode_swapped, chained, control;
    if (!quant)
      for (auto* x : {&prefill, &decode, &decode_swapped, &chained, &control}) x->tol = kChain;
    // Experts chosen by the reference, isolated, chained and control runs.
    LayerTelemetry routed[4];
    for (auto& t : routed) t.reset(l, layer.is_moe(), config.num_experts);
    int prefill_swaps = 0;
    const auto swapped = [&](int run) {  // expert slots that differ from the reference, at least
      std::uint64_t n = 0;
      for (std::size_t e = 0; e < routed[0].expert_counts.size(); ++e) {
        const auto x = routed[0].expert_counts[e], y = routed[run].expert_counts[e];
        n += x > y ? x - y : 0;
      }
      return int(n);
    };
    const auto row = [&](DeviceBuffer& b, int at) {
      return b.data_as<__half>() + std::size_t(at) * hidden;
    };
    const auto run_reference = [&](ContiguousKVCache& cache, DeviceBuffer& in, DeviceBuffer& out,
                                   int at, int n, LayerTelemetry& t) {
      auto ctx = AttentionContext::from_contiguous_kv(cache, rope.view());
      reference.forward(row(in, at), row(out, at), ForwardBatch::contiguous(1, n), ctx, blas, ref_ws,
                        stream, &t);
    };
    for (int at = 0; at < len;) {
      const int n = at ? 1 : a.prefill;
      const auto ref_before = routed[0].expert_counts, iso_before = routed[1].expert_counts;
      run_reference(kv, ref, ref_out, at, n, routed[0]);
      for (auto* e : {&iso, &chain}) {
        e->upload({{0, n}}, {});
        auto ctx = AttentionContext::from_paged_kv(e->pool, rope.view());
        layer.forward(row(e == &iso ? ref : own, at), row(e == &iso ? iso_out : own_out, at),
                      ForwardBatch::from_paged(e->pool), ctx, blas, ws, stream,
                      &routed[e == &iso ? 1 : 2]);
        e->pool.commit();
      }
      bool same = true;
      for (std::size_t e = 0; e < ref_before.size(); ++e)
        same &= routed[0].expert_counts[e] - ref_before[e] == routed[1].expert_counts[e] - iso_before[e];
      if (!at) prefill_swaps = swapped(1);
      (!at ? prefill : same ? decode : decode_swapped)
          .add(score(row(iso_out, at), row(ref_out, at), n, hidden, prefill.tol));
      chained.add(score(row(own_out, at), row(ref_out, at), n, hidden, chained.tol));
      at += n;
    }
    for (int at = 0; at < len;) {
      const int n = at < a.prefill ? std::min(std::max(1, a.prefill / 4), a.prefill - at) : 1;
      run_reference(ctl_kv, ctl, ctl_out, at, n, routed[3]);
      control.add(score(row(ctl_out, at), row(ref_out, at), n, hidden, control.tol));
      at += n;
    }
    std::swap(ref, ref_out);
    std::swap(own, own_out);
    std::swap(ctl, ctl_out);
    const bool swapped_finite = std::isfinite(quantile(decode_swapped.errors, 1));
    ok &= prefill.misses <= prefill_swaps && prefill.cosine() >= prefill.tol.cosine && decode.ok() &&
          swapped_finite && kSwapLimit * int(decode_swapped.errors.size()) <= a.decode &&
          kSwapLimit * prefill_swaps <= std::max(a.prefill, kSwapLimit);
    layers += std::string(l ? ",\n  " : "\n  ") + "{\"layer\":" + std::to_string(l) +
              ",\"isolated_prefill\":" + prefill.json() + ",\"isolated_decode\":" + decode.json() +
              ",\"isolated_decode_swapped\":" + decode_swapped.json() +
              ",\"chained\":" + chained.json() + ",\"chained_control\":" + control.json() +
              ",\"swapped_expert_slots\":{\"isolated_prefill\":" +
              std::to_string(prefill_swaps) + ",\"isolated\":" + std::to_string(swapped(1)) +
              ",\"chained\":" + std::to_string(swapped(2)) + ",\"control\":" +
              std::to_string(swapped(3)) + "}}";
    std::fprintf(stderr,
                 "layer %2d prefill max %.2e, %d misses, %d swaps | decode max %.2e, %d of %zu misses, "
                 "%zu swapped | chained p50 %.2e max %.2e | control p50 %.2e max %.2e\n",
                 l, quantile(prefill.errors, 1), prefill.misses, prefill_swaps,
                 quantile(decode.errors, 1), decode.misses, decode.errors.size(),
                 decode_swapped.errors.size(), quantile(chained.errors, 0.5),
                 quantile(chained.errors, 1), quantile(control.errors, 0.5),
                 quantile(control.errors, 1));
  }
  std::printf("{\"mode\":\"layers\",\"fused_moe\":%s,\"prefill\":%d,\"decode\":%d,\"isolated_ok\":%s,"
              "\"layers\":[%s]}\n",
              fused ? "true" : "false", a.prefill, a.decode, ok ? "true" : "false", layers.c_str());
  return ok ? 0 : 1;
}

int run_ragged(const Args& a, cudaStream_t stream, cublasHandle_t blas) {
  const auto model = TransformerModel::load_from_dir(a.model_dir, stream, true);
  const auto& config = model.config();
  const int vocab = config.vocab_size, n = a.sequences, max_tokens = 2 * a.chunk;
  const Tokens text = read_tokens(a.tokens);
  auto format = a.format;
  format.max_chunk = a.chunk;

  // Different texts and lengths, so rows sit at different depths in every batch.
  std::vector<Tokens> streams(n);
  int longest = 0;
  for (int i = 0; i < n; ++i) {
    const int len = a.prefill + 37 * i + a.decode, from = 1000 * i;
    BARYTE_CHECK(from + len <= int(text.size()), "Token file is too short");
    streams[i].assign(text.begin() + from, text.begin() + from + len);
    longest = std::max(longest, len);
  }
  Engine alone(config, format, 1, longest, max_tokens, stream);
  Engine mixed(config, format, n, longest, max_tokens, stream);
  TransformerModelWorkspace ws;
  model.reserve_paged(mixed.pool, ws, false);
  std::vector<DeviceBuffer> want(n);
  DeviceBuffer out(std::size_t(max_tokens) * vocab * sizeof(__half));
  const auto at_row = [&](DeviceBuffer& b, int row) { return b.data_as<__half>() + std::size_t(row) * vocab; };
  Scorer score(stream);

  // Chunks, then single tokens. The control repeats each sequence with chunks a quarter the size,
  // which bounds what batch shape alone does to a lone sequence.
  const auto run_alone = [&](int i, int chunk, const auto& sink) {
    alone.manager.preempt(0);
    const int len = int(streams[i].size());
    for (int at = 0; at < len;) {
      const int m = at < len - a.decode ? std::min(chunk, len - a.decode - at) : 1;
      sink(at, m, Tokens(streams[i].begin() + at, streams[i].begin() + at + m));
      at += m;
    }
  };
  Parity control, parity;
  int mixed_steps = 0;
  for (int i = 0; i < n; ++i) {
    want[i].allocate(streams[i].size() * vocab * sizeof(__half));
    run_alone(i, a.chunk, [&](int at, int m, const Tokens& ids) {
      alone.step(model, ws, blas, {{0, m}}, ids, at_row(want[i], at));
    });
    run_alone(i, a.chunk / 4, [&](int at, int m, const Tokens& ids) {
      alone.step(model, ws, blas, {{0, m}}, ids, out.data_as<__half>());
      control.add(score(out.data_as<__half>(), at_row(want[i], at), m, vocab));
    });
  }
  // Half the rows start late, and rows alternate between chunks and single tokens.
  for (int step = 0;; ++step) {
    std::vector<Row> rows;
    Tokens ids;
    int chunks = 0, singles = 0;
    bool done = true;
    for (int j = 0; j < n; ++j) {
      const int k = (j + step) % n, i = step % 2 ? n - 1 - k : k;  // vary the row order
      const int at = mixed.manager.seq_len(i), len = int(streams[i].size());
      done &= at == len;
      if (i >= n / 2 && step < 2 * i) continue;
      int m = (step + i) % 3 ? 1 : a.chunk / 2 + 7 * i % 16;
      m = std::min({m, len - at, a.chunk, max_tokens - int(ids.size())});
      if (m <= 0) continue;
      ++(m > 1 ? chunks : singles);
      rows.push_back({i, m});
      ids.insert(ids.end(), streams[i].begin() + at, streams[i].begin() + at + m);
    }
    if (done) break;
    if (rows.empty()) continue;
    mixed_steps += chunks && singles;
    mixed.step(model, ws, blas, rows, ids, out.data_as<__half>());
    int token = 0;
    for (const Row r : rows) {
      const int from = mixed.manager.seq_len(r.sequence) - r.new_tokens;
      parity.add(score(at_row(out, token), at_row(want[r.sequence], from), r.new_tokens, vocab));
      token += r.new_tokens;
    }
  }
  const bool ok = mixed_steps && parity.within(control);
  std::printf("{\"mode\":\"ragged\",\"ok\":%s,\"dtype\":%d,\"window\":%d,\"fused_moe\":%s,"
              "\"sequences\":%d,\"mixed_steps\":%d,\n  \"ragged_vs_alone\":%s,\n  \"control\":%s}\n",
              ok ? "true" : "false", int(format.dtype), format.window,
              model.uses_fused_moe() ? "true" : "false", n, mixed_steps,
              parity.logits_json().c_str(), control.logits_json().c_str());
  return ok ? 0 : 1;
}

int run_greedy(const Args& a, cudaStream_t stream, cublasHandle_t blas) {
  const auto model = TransformerModel::load_from_dir(a.model_dir, stream, true);
  const auto& config = model.config();
  const int vocab = config.vocab_size, len = a.prefill + a.decode;
  const Tokens text = read_tokens(a.tokens);
  BARYTE_CHECK(std::size_t(a.sequences) * 4000 + a.prefill <= text.size(), "Token file is too short");
  auto kv = ContiguousKVCache::from_model_config(config, len, 1);
  auto ctl_kv = ContiguousKVCache::from_model_config(config, len, 1);
  Engine paged(config, {}, 1, len, a.prefill, stream);
  TransformerModelWorkspace ref_ws, ws;
  model.reserve_paged(paged.pool, ws, false);
  const auto bytes = std::size_t(a.prefill) * vocab * sizeof(__half);
  DeviceBuffer want(bytes), got(bytes), ctl(bytes);
  Scorer score(stream);
  DeviceBuffer d_ids(a.prefill * sizeof(std::int64_t));
  const auto run_reference = [&](ContiguousKVCache& cache, const std::int64_t* ids, int n, __half* out,
                                 ModelTelemetry* telemetry = nullptr) {
    d_ids.copy_from_host_async(ids, n * sizeof(*ids), stream);
    (void)model.forward_logits(d_ids.data_as<std::int64_t>(), nullptr, 1, n, cache, blas, ref_ws,
                               false, out, stream, telemetry);
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
  };
  Parity prefill, prefill_control, decode, decode_control, same_experts, other_experts;
  ModelTelemetry ref_routes, routes;
  std::string first;
  for (int i = 0; i < a.sequences; ++i) {
    kv.reset();
    ctl_kv.reset();
    paged.manager.preempt(0);
    const Tokens prompt(text.begin() + 4000 * i, text.begin() + 4000 * i + a.prefill);
    run_reference(kv, prompt.data(), a.prefill, want.data_as<__half>());
    paged.step(model, ws, blas, {{0, a.prefill}}, prompt, got.data_as<__half>());
    prefill.add(score(got.data_as<__half>(), want.data_as<__half>(), a.prefill, vocab));
    for (int at = 0; at < a.prefill;) {
      const int n = std::min(std::max(1, a.prefill / 4), a.prefill - at);
      run_reference(ctl_kv, prompt.data() + at, n, ctl.data_as<__half>());
      prefill_control.add(score(ctl.data_as<__half>(),
                                want.data_as<__half>() + std::size_t(at) * vocab, n, vocab));
      at += n;
    }
    // Everyone follows the reference's greedy tokens, so each step compares one shared prefix. Until
    // the first flip this is also what the paged path generates on its own.
    auto* last = want.data_as<__half>() + std::size_t(a.prefill - 1) * vocab;
    std::int64_t next = score(last, last, 1, vocab)[0].top_ref;
    int flip = -1;
    for (int t = 0; t < a.decode; ++t) {
      ref_routes.reset(config);
      routes.reset(config);
      run_reference(kv, &next, 1, want.data_as<__half>(), &ref_routes);
      run_reference(ctl_kv, &next, 1, ctl.data_as<__half>());
      paged.step(model, ws, blas, {{0, 1}}, {next}, got.data_as<__half>(), false, &routes);
      const auto s = score(got.data_as<__half>(), want.data_as<__half>(), 1, vocab);
      decode.add(s);
      bool same = true;
      for (int l = 0; l < config.num_hidden_layers; ++l)
        same &= routes.layers[l].expert_counts == ref_routes.layers[l].expert_counts;
      (same ? same_experts : other_experts).add(s);
      decode_control.add(score(ctl.data_as<__half>(), want.data_as<__half>(), 1, vocab));
      if (s[0].top_act != s[0].top_ref && flip < 0) flip = t;
      next = s[0].top_ref;
    }
    first += (i ? "," : "") + std::to_string(flip);
  }
  const bool ok = prefill.within(prefill_control) && decode.within(decode_control);
  std::printf("{\"mode\":\"greedy\",\"ok\":%s,\"fused_moe\":%s,\"sequences\":%d,\"prefill\":%d,"
              "\"decode\":%d,\"first_greedy_flip\":[%s],\n  \"prefill_logits\":%s,\n"
              "  \"prefill_control\":%s,\n  \"decode_logits\":%s,\n  \"decode_control\":%s,\n"
              "  \"decode_same_experts\":%s,\n  \"decode_other_experts\":%s}\n",
              ok ? "true" : "false", model.uses_fused_moe() ? "true" : "false", a.sequences, a.prefill,
              a.decode, first.c_str(), prefill.logits_json().c_str(),
              prefill_control.logits_json().c_str(), decode.logits_json().c_str(),
              decode_control.logits_json().c_str(), same_experts.logits_json().c_str(),
              other_experts.logits_json().c_str());
  return ok ? 0 : 1;
}

// For every row count with a graph: a full batch, and one with as many fillers as it can get.
int run_graph(const Args& a, cudaStream_t stream) {
  const auto model = TransformerModel::load_from_dir(a.model_dir, stream, true);
  BARYTE_CHECK(model.uses_fused_moe(), "The checkpoint's forward cannot be captured");
  const int vocab = model.config().vocab_size;
  const auto row_bytes = std::size_t(vocab) * sizeof(__half);
  const Tokens text = read_tokens(a.tokens);
  auto format = a.format;
  format.max_chunk = a.chunk;
  const auto sizes = a.graph_rows.empty() ? StepRunner::default_graph_rows(a.slots) : a.graph_rows;

  using Halfs = std::vector<__half>;
  Scorer score(stream);
  DeviceBuffer expected(std::size_t(sizes.back()) * row_bytes);
  Parity parity, control;
  bool same = true;
  int compared = 0, selected = 0, selected_wrong = 0, not_best = 0, texts = 0;
  std::string cases;
  const auto run_case = [&](int size, int live) {
    const int first_text = texts;  // no two cases score the same tokens
    texts += live;
    const int longest = a.prefill + a.decode;
    PagedKVCacheManager manager({live * ((longest + 15) / 16), size, longest});
    PagedKVPool pool(manager, model.num_layers(), int(model.config().num_key_value_heads),
                     std::max(size, 4 * a.chunk), format);
    for (int i = 0; i < live; ++i) BARYTE_CHECK(manager.allocate(i), "allocate failed");
    // Prompts of half to full length from different places. Decoding goes on with the text itself.
    const auto prompt = [&](int i) { return a.prefill / 2 + 37 * i % (a.prefill - a.prefill / 2 + 1); };
    const auto token = [&](int i, int at) {
      return text[(std::size_t(first_text + i) * 2003 + at) % text.size()];
    };
    StepRunner without_graphs(model, pool, stream, {});  // runs every prompt, so that all start alike
    const auto run = [&](StepRunner& runner, int chunk, const auto& sink) {
      std::vector<Row> rows;
      Tokens ids;
      std::vector<kernels::TokenRule> rules;
      const auto enqueue = [&](StepRunner& by) {
        for (const Row r : rows) {
          for (int k = 0; k < r.new_tokens; ++k) ids.push_back(token(r.sequence, manager.seq_len(r.sequence) + k));
          BARYTE_CHECK(pool.append(r.sequence, r.new_tokens, stream), "Out of KV blocks");
        }
        by.enqueue(rows, ids, rules);
        ids.clear();
        return by.wait();
      };
      for (int i = 0; i < live; ++i) manager.preempt(i);
      for (int first = 0; first < live; first += 4) {
        while (true) {
          rows.clear();
          for (int i = first; i < std::min(live, first + 4); ++i)
            if (const int n = std::min(chunk, prompt(i) - manager.seq_len(i)); n > 0) rows.push_back({i, n});
          if (rows.empty()) break;
          (void)enqueue(without_graphs);
        }
      }
      std::mt19937_64 draws(7);
      for (int t = 0; t < a.decode; ++t) {
        rows.clear();
        rules.clear();
        for (int j = 0; j < live; ++j) {
          rows.push_back({(j + t) % live, 1});
          kernels::TokenRule rule{j, -1, 0.7f + 0.1f * float(t % 6), t % 3 ? 0 : 40, t % 2 ? 1.0f : 0.95f};
          rule.draw = std::uniform_real_distribution<double>()(draws);
          rules.push_back(rule);
        }
        const auto result = enqueue(runner);
        sink(t, runner.logits(), result.selected, rules);
      }
    };
    const auto read = [&](const __half* logits, int rows) {
      Halfs out(std::size_t(rows) * vocab);
      BARYTE_CUDA_CHECK(cudaMemcpyAsync(out.data(), logits, rows * row_bytes, cudaMemcpyDeviceToHost, stream));
      BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
      return out;
    };
    const auto judge = [&](Parity& into, const Halfs& want, const __half* logits) {
      BARYTE_CUDA_CHECK(cudaMemcpyAsync(expected.data(), want.data(), live * row_bytes,
                                        cudaMemcpyHostToDevice, stream));
      into.add(score(logits, expected.data_as<__half>(), live, vocab));
    };
    std::vector<Halfs> plain, padded;
    run(without_graphs, a.chunk,
        [&](int, const __half* logits, auto&&...) { plain.push_back(read(logits, live)); });
    StepRunner eager(model, pool, stream, {{size}, false}), replayed(model, pool, stream, {{size}});
    run(eager, a.chunk, [&](int, const __half* logits, auto&&...) { padded.push_back(read(logits, size)); });
    bool ok = true;
    run(replayed, a.chunk, [&](int t, const __half* logits, const auto& tokens, const auto& rules) {
      const Halfs got = read(logits, size);
      ok &= !std::memcmp(got.data(), padded[t].data(), size * row_bytes);
      if (live == size) ok &= !std::memcmp(got.data(), plain[t].data(), size * row_bytes);
      else judge(parity, plain[t], logits);
      compared += size;
      for (int r = 0; r < std::min(live, 2); ++r, ++selected) {  // sorting on the host is slow
        const __half* row = got.data() + std::size_t(r) * vocab;
        const auto& rule = rules[r];
        const auto want = sample_token_f16(row, vocab, {rule.temperature, rule.top_k, rule.top_p}, rule.draw);
        selected_wrong += want.token_id != tokens[r].token || want.top2.top1_id != tokens[r].top_ids[0] ||
                          want.top2.top2_id != tokens[r].top_ids[1];
        not_best += want.token_id != want.top2.top1_id;
      }
    });
    if (live < size)
      run(without_graphs, std::max(1, a.chunk / 4),
          [&](int t, const __half* logits, auto&&...) { judge(control, plain[t], logits); });
    same &= ok;
    cases += (cases.empty() ? "[" : ",[") + std::to_string(size) + "," + std::to_string(live) + "," +
             (ok ? "true]" : "false]");
    std::fprintf(stderr, "%d rows, %d live: %s\n", size, live, ok ? "identical" : "DIFFERENT");
  };
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    run_case(sizes[i], sizes[i]);
    if (const int least = i ? sizes[i - 1] + 1 : 1; least < sizes[i]) run_case(sizes[i], least);
  }
  const bool ok = same && !selected_wrong && (parity.errors.empty() || parity.within(control));
  std::printf("{\"mode\":\"graph\",\"ok\":%s,\"dtype\":%d,\"window\":%d,\"decode\":%d,"
              "\"replay_identical\":%s,\"rows_compared\":%d,\"rows_live_identical\":[%s],\n"
              "  \"selected_tokens\":%d,\"different_from_host\":%d,\"not_the_best\":%d,\n"
              "  \"padded_vs_unpadded\":%s,\n  \"control\":%s}\n",
              ok ? "true" : "false", int(format.dtype), format.window, a.decode, same ? "true" : "false",
              compared, cases.c_str(), selected, selected_wrong, not_best,
              parity.errors.empty() ? "null" : parity.logits_json().c_str(),
              control.errors.empty() ? "null" : control.logits_json().c_str());
  return ok ? 0 : 1;
}

// A scheduler with its own pool, driven step by step.
struct Service {
  PagedKVCacheManager manager;
  PagedKVPool pool;
  Scheduler scheduler;
  StepRunner runner;
  int peak = 0, mixed = 0, largest = 0, steps = 0;

  Service(const TransformerModel& m, PagedKVFormat f, PagedKVCacheManager::Config cache,
          Scheduler::Config batching, cudaStream_t s, std::vector<int> graph_rows)
      : manager(cache),
        pool(manager, m.num_layers(), int(m.config().num_key_value_heads),
             batching.max_batched_tokens, sized(f, batching.max_chunk)),
        scheduler(manager, pool, batching, s),
        runner(m, pool, s, {std::move(graph_rows)}) {}

  static PagedKVFormat sized(PagedKVFormat f, int chunk) {
    f.max_chunk = chunk;
    return f;
  }

  // Runs until idle. `next` sees each step that samples, with its logits, and returns the tokens.
  template <typename Next>
  void drain(const Next& next) {
    while (!scheduler.idle()) {
      const auto step = scheduler.next();
      ++steps;
      runner.enqueue(step.rows, step.token_ids, {});
      (void)runner.wait();
      peak = std::max(peak, scheduler.num_running());
      largest = std::max(largest, int(step.token_ids.size()));
      const auto decodes = std::count_if(step.rows.begin(), step.rows.end(),
                                         [](const Row& r) { return r.new_tokens == 1; });
      mixed += decodes && decodes < std::ptrdiff_t(step.rows.size());
      scheduler.finish(step.samples.empty() ? Tokens{} : next(step, runner.logits()));
    }
  }
};

int run_serve(const Args& a, cudaStream_t stream) {
  const auto model = TransformerModel::load_from_dir(a.model_dir, stream, true);
  const int vocab = model.config().vocab_size, n = a.sequences;
  const Tokens text = read_tokens(a.tokens);

  // Prompts of up to --prefill tokens, log-uniform, the first two at full length. All are longer than
  // the control's chunk, because a prompt that fits into it would be its own exact control. Every
  // sixth request forks into two or three samples.
  const int shortest = a.chunk / 4 + 1;
  const Scheduler::Config batching{a.budget ? a.budget : a.chunk, a.chunk};
  BARYTE_CHECK(a.prefill >= shortest && int(text.size()) > a.prefill,
               "Prompts must exceed a quarter chunk and fit the token file");
  std::vector<Request> requests;
  std::mt19937 rng(513);
  std::vector<int> need;
  int longest = 0, samples = 0;
  for (int i = 0; i < n; ++i) {
    const double u = double(rng() % 10001) / 1e4;
    const int len = i < 2 ? a.prefill : int(shortest * std::pow(double(a.prefill) / shortest, u));
    const std::size_t from = std::size_t(i) * (text.size() - a.prefill) / std::size_t(n);
    const int split = i % 6 == 5 ? 2 + i / 6 % 2 : 1;
    requests.push_back({Tokens(text.begin() + from, text.begin() + from + len), a.decode, split, {}});
    for (int k = 0; k < split; ++k) need.push_back((len + a.decode + 15) / 16);
    longest = std::max(longest, len + a.decode);
    samples += split;
  }
  std::sort(need.rbegin(), need.rend());
  int blocks = 0;
  for (int i = 0; i < std::min<int>(a.slots, int(need.size())); ++i) blocks += need[i];
  blocks = std::max(need[0], int(blocks * std::int64_t{a.kv_percent} / 100));

  // Each sample alone. Sample k starts with the k-th best token and is greedy from there. The control
  // follows the same tokens with prefill chunks a quarter the size.
  struct Reference {
    Tokens tokens;
    std::vector<__half> logits;
    const __half* row(std::size_t t, int width) const { return logits.data() + t * width; }
  };
  std::map<std::pair<RequestId, int>, Reference> want;
  const auto row_bytes = std::size_t(vocab) * sizeof(__half);
  DeviceBuffer expected(std::size_t(a.slots) * row_bytes);
  Scorer score(stream);
  Parity control, parity, replayed;
  // Median error of each sample. A single corrupt sequence shows here even if the pooled numbers hide it.
  std::map<std::pair<RequestId, int>, std::vector<double>> control_errors, errors;
  const auto worst_sample = [](const auto& by_sample) {
    double worst = 0;
    for (const auto& [key, e] : by_sample) worst = std::max(worst, quantile(e, 0.5));
    return worst;
  };
  const auto upload = [&](int row, const __half* logits) {
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(expected.data_as<__half>() + std::size_t(row) * vocab, logits,
                                      row_bytes, cudaMemcpyHostToDevice, stream));
  };
  for (const int chunk : {a.chunk, a.chunk / 4}) {
    Service lone(model, a.format, {(longest + 15) / 16, 1, longest}, {chunk, chunk}, stream, {});
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < requests[i].samples; ++k) {
        auto& ref = want[{i, k}];
        lone.scheduler.submit({requests[i].prompt, a.decode, 1, {}});
        std::size_t t = 0;
        lone.drain([&](const Scheduler::Step&, const __half* logits) -> Tokens {
          if (chunk != a.chunk) {
            // Samples of one request share the prompt's logits. Count them once.
            if (t || !k) {
              upload(0, ref.row(t, vocab));
              const auto s = score(logits, expected.data_as<__half>(), 1, vocab);
              control.add(s);
              control_errors[{i, k}].push_back(rel_rmse(s[0]));
            }
            return {ref.tokens[t++]};
          }
          const auto at = ref.logits.size();
          ref.logits.resize(at + vocab);
          BARYTE_CUDA_CHECK(cudaMemcpyAsync(ref.logits.data() + at, logits, row_bytes,
                                            cudaMemcpyDeviceToHost, stream));
          BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
          std::vector<std::pair<float, int>> order(vocab);
          for (int v = 0; v < vocab; ++v) order[v] = {-__half2float(ref.logits[at + v]), v};
          const int rank = at ? 0 : k;
          std::nth_element(order.begin(), order.begin() + rank, order.end());
          ref.tokens.push_back(order[rank].second);
          return {ref.tokens.back()};
        });
      }
    }
  }

  const auto graph_rows =
      a.graph_rows.empty() ? StepRunner::default_graph_rows(a.slots) : a.graph_rows;
  std::int64_t preemptions = 0;
  int peak = 0, mixed = 0, largest = 0;
  {
    Service all(model, a.format, {blocks, a.slots, longest}, batching, stream, graph_rows);
    for (const auto& r : requests) all.scheduler.submit(r);
    struct Progress {
      std::size_t made = 0;
      int last = 0;  // step of its latest token
      bool replayed = false;
    };
    std::map<std::pair<RequestId, int>, Progress> progress;
    all.drain([&](const Scheduler::Step& step, const __half* logits) {
      Tokens next;
      std::vector<std::pair<RequestId, int>> owner;  // of each sampled row
      for (const auto& s : step.samples) {
        const std::pair<RequestId, int> key{s.request, s.index};
        const auto& ref = want.at(key);
        auto& p = progress[key];
        // A decoding sequence has a token in every step unless it lost its KV.
        p.replayed |= p.made && p.last + 1 != all.steps;
        p.last = all.steps;
        if (s.row == int(owner.size())) {
          upload(s.row, ref.row(p.made, vocab));
          owner.push_back(key);
        }
        next.push_back(ref.tokens[p.made++]);
      }
      const auto scores = score(logits, expected.data_as<__half>(), step.sampled_rows, vocab);
      parity.add(scores);
      for (std::size_t r = 0; r < scores.size(); ++r) {
        errors[owner[r]].push_back(rel_rmse(scores[r]));
        if (progress[owner[r]].replayed) replayed.add({scores[r]});
      }
      return next;
    });
    preemptions = all.scheduler.num_preemptions();
    peak = all.peak, mixed = all.mixed, largest = all.largest;
    BARYTE_CHECK(all.manager.num_free_blocks() == blocks, "KV blocks leaked");
  }

  ServingEngine::Config config;
  config.max_sequences = a.slots;
  config.max_seq_len = longest;
  config.kv_blocks = blocks;
  config.kv = a.format.dtype;
  config.kv_window = a.format.window;
  config.batching = batching;

  // With a graph for every row count, graphs and overlap change no batch and so no token. Half of these
  // requests sample.
  int texts = 0, texts_changed = 0;
  {
    std::map<std::pair<RequestId, int>, Tokens> made[2];
    for (const bool fast : {false, true}) {
      config.overlap = fast;
      config.graph_rows.emplace();
      for (int r = 1; fast && r <= a.slots; ++r) config.graph_rows->push_back(r);
      ServingEngine engine(model, config);
      for (int i = 0; i < n; ++i)
        engine.submit(requests[i], i % 2 ? SamplingParams{0.8f, 40, 0.95f, std::uint64_t(i)} : SamplingParams{});
      while (!engine.idle())
        for (const auto& o : engine.step()) made[fast][{o.request, o.index}].push_back(o.token);
    }
    for (const auto& [key, tokens] : made[0]) ++texts, texts_changed += tokens != made[1][key];
  }

  // The same requests end to end, each following its own tokens. A text may only split where a flip
  // could have happened, and splits are held to the same counts as flips.
  int same = 0, split_beyond = 0;
  std::string splits;
  {
    config.graph_rows = graph_rows;
    ServingEngine engine(model, config);
    for (auto r : requests) {
      r.samples = 1;
      engine.submit(r);
    }
    std::vector<Tokens> made(n);
    while (!engine.idle())
      for (const auto& o : engine.step()) made[o.request].push_back(o.token);
    for (int i = 0; i < n; ++i) {
      const auto& ref = want.at({i, 0});
      BARYTE_CHECK(made[i].size() == ref.tokens.size(), "Engine returned the wrong number of tokens");
      const std::size_t t =
          std::mismatch(made[i].begin(), made[i].end(), ref.tokens.begin()).first - made[i].begin();
      if (t == ref.tokens.size()) {
        ++same;
        continue;
      }
      const __half* r = ref.row(t, vocab);
      const double top = __half2float(r[ref.tokens[t]]), other = __half2float(r[made[i][t]]);
      double rms = 0;
      for (int v = 0; v < vocab; ++v) rms += double(__half2float(r[v])) * __half2float(r[v]);
      rms = std::sqrt(rms / vocab);
      split_beyond += !(top - other <= 2 * kW4.atol + kW4.rtol * (std::max(std::fabs(top), rms) +
                                                                  std::max(std::fabs(other), rms)));
      splits += (splits.empty() ? "[" : ",[") + std::to_string(i) + "," + std::to_string(t) + "," +
                number(top - other) + "]";
    }
  }
  // With KV for all slots the run has to show concurrency, with less it has to show preemption.
  const bool replays_ok =
      quantile(replayed.errors, 0.5) <= 2 * quantile(control.errors, 0.5);
  const bool ok = parity.within(control) && replays_ok && mixed && n - same <= 2 * control.flips &&
                  split_beyond <= 2 * control.beyond && texts == samples && !texts_changed &&
                  (a.kv_percent >= 100 ? peak >= std::min(a.slots, samples) : !replayed.errors.empty());
  std::printf("{\"mode\":\"serve\",\"ok\":%s,\"dtype\":%d,\"window\":%d,\"fused_moe\":%s,\"requests\":%d,"
              "\"samples\":%d,\"slots\":%d,\"prompts\":[%d,%d],\"budget\":%d,\"chunk\":%d,\"largest_step\":%d,"
              "\"kv_blocks\":%d,\"peak_running\":%d,\"mixed_steps\":%d,\"preemptions\":%lld,\n"
              "  \"concurrent_vs_alone\":%s,\n  \"control\":%s,\n"
              "  \"after_replay\":%s,\n"
              "  \"worst_sample_p50\":{\"concurrent\":%s,\"control\":%s},\n"
              "  \"texts\":%d,\"changed_by_graphs_and_overlap\":%d,\n"
              "  \"free_running_identical\":%d,\"splits_beyond_bound\":%d,"
              "\"splits_request_token_gap\":[%s]}\n",
              ok ? "true" : "false", int(a.format.dtype), a.format.window,
              model.uses_fused_moe() ? "true" : "false", n, samples, a.slots, shortest, a.prefill,
              batching.max_batched_tokens, a.chunk,
              largest, blocks, peak, mixed, static_cast<long long>(preemptions),
              parity.logits_json().c_str(), control.logits_json().c_str(),
              replayed.errors.empty() ? "null" : replayed.logits_json().c_str(),
              number(worst_sample(errors)).c_str(), number(worst_sample(control_errors)).c_str(), texts,
              texts_changed, same, split_beyond, splits.c_str());
  return ok ? 0 : 1;
}

struct Quality {
  double kl = 0, nll_ref = 0, nll_act = 0;
  long long count = 0, agree = 0;
  bool finite = true;

  void add(const std::vector<RowScore>& rows, std::size_t used) {
    for (std::size_t i = 0; i < used; ++i) {
      kl += rows[i].kl;
      nll_ref += rows[i].nll_ref;
      nll_act += rows[i].nll_act;
      agree += rows[i].top_act == rows[i].top_ref;
      finite &= rows[i].finite != 0;
      ++count;
    }
  }
  std::string json() const {
    const double n = double(std::max(count, 1LL));
    return "\"targets\":" + std::to_string(count) + ",\"finite\":" + (finite ? "true" : "false") +
           ",\"mean_kl\":" + number(kl / n) + ",\"ppl_fp16\":" + number(std::exp(nll_ref / n)) +
           ",\"ppl\":" + number(std::exp(nll_act / n)) + ",\"top1_agreement\":" + number(agree / n);
  }
};

int run_quality(const Args& a, cudaStream_t stream, cublasHandle_t blas) {
  const auto model = TransformerModel::load_from_dir(a.model_dir, stream, true);
  const int vocab = model.config().vocab_size;
  const Tokens text = read_tokens(a.tokens);
  auto format = a.format;
  format.max_chunk = a.chunk;
  Engine fp16(model.config(), {}, 1, a.block, a.chunk, stream);
  Engine other(model.config(), format, 1, a.block, a.chunk, stream);
  TransformerModelWorkspace ws;
  model.reserve_paged(fp16.pool, ws, false);
  const auto bytes = std::size_t(a.chunk) * vocab * sizeof(__half);
  DeviceBuffer want(bytes), got(bytes), targets(a.chunk * sizeof(std::int64_t));
  Scorer score(stream);
  Quality total;
  int block = 0;
  for (std::size_t from = 0; from < text.size() && (!a.blocks || block < a.blocks); from += a.block) {
    const std::size_t end = std::min(from + a.block, text.size());
    for (auto* e : {&fp16, &other}) e->manager.preempt(0);
    for (std::size_t at = from; at < end;) {
      const int m = int(std::min<std::size_t>(a.chunk, end - at));
      const Tokens ids(text.begin() + at, text.begin() + at + m);
      fp16.step(model, ws, blas, {{0, m}}, ids, want.data_as<__half>());
      other.step(model, ws, blas, {{0, m}}, ids, got.data_as<__half>());
      Tokens next(m, 0);  // the block's last token has no target
      const std::size_t used = std::min<std::size_t>(m, end - at - 1);
      std::copy_n(text.begin() + at + 1, used, next.begin());
      targets.copy_from_host_async(next.data(), next.size() * sizeof(next[0]), stream);
      total.add(score(got.data_as<__half>(), want.data_as<__half>(), m, vocab, kW4,
                      targets.data_as<std::int64_t>()), used);
      at += m;
    }
    std::fprintf(stderr, "block %d: mean KL %.6f over %lld targets\n", ++block,
                 total.kl / double(total.count), total.count);
  }
  std::printf("{\"mode\":\"quality\",\"dtype\":%d,\"window\":%d,\"chunk\":%d,\"block\":%d,\"blocks\":%d,"
              "\"fused_moe\":%s,\"page_bytes\":%zu,\"ring_bytes\":%zu,\"fp16_page_bytes\":%zu,%s}\n",
              int(format.dtype), format.window, a.chunk, a.block, block,
              model.uses_fused_moe() ? "true" : "false", other.pool.page_bytes(),
              other.pool.ring_bytes(), fp16.pool.page_bytes(), total.json().c_str());
  return total.finite && total.count ? 0 : 1;
}

int run_free(const Args& a, cudaStream_t stream, cublasHandle_t blas) {
  const auto model = TransformerModel::load_from_dir(a.model_dir, stream, true);
  const int vocab = model.config().vocab_size, n = a.sequences;
  const Tokens text = read_tokens(a.tokens);
  auto format = a.format;
  format.max_chunk = a.prefill;
  const int len = a.prefill + a.decode, max_tokens = std::max(a.prefill, n);
  BARYTE_CHECK(std::size_t(n) * 4000 + a.prefill <= text.size(), "Token file is too short");
  Engine fp16(model.config(), {}, n, len, max_tokens, stream);
  Engine other(model.config(), format, n, len, max_tokens, stream);
  TransformerModelWorkspace ws;
  model.reserve_paged(fp16.pool, ws);
  const auto bytes = std::size_t(n) * vocab * sizeof(__half);
  DeviceBuffer want(bytes), got(bytes), targets(n * sizeof(std::int64_t));
  Scorer score(stream);
  std::vector<Tokens> made(n);
  Tokens next(n);
  std::vector<int> first(n, -1);
  for (int i = 0; i < n; ++i) {
    const Tokens ids(text.begin() + 4000 * i, text.begin() + 4000 * i + a.prefill);
    fp16.step(model, ws, blas, {{i, a.prefill}}, ids, want.data_as<__half>(), true);
    other.step(model, ws, blas, {{i, a.prefill}}, ids, got.data_as<__half>(), true);
    next[i] = score(got.data_as<__half>(), want.data_as<__half>(), 1, vocab)[0].top_act;
  }
  std::vector<Row> rows;
  for (int i = 0; i < n; ++i) rows.push_back({i, 1});
  constexpr int kParts = 4;
  Quality parts[kParts];
  for (int t = 0; t < a.decode; ++t) {
    for (int i = 0; i < n; ++i) made[i].push_back(next[i]);
    fp16.step(model, ws, blas, rows, next, want.data_as<__half>());
    other.step(model, ws, blas, rows, next, got.data_as<__half>());
    auto s = score(got.data_as<__half>(), want.data_as<__half>(), n, vocab);
    for (int i = 0; i < n; ++i) {
      if (s[i].top_act != s[i].top_ref && first[i] < 0) first[i] = t;
      next[i] = s[i].top_act;
    }
    parts[t * kParts / a.decode].add(s, n);
  }
  std::string quarters, firsts;
  bool finite = true;
  for (int p = 0; p < kParts; ++p) {
    const double c = double(std::max(parts[p].count, 1LL));
    quarters += std::string(p ? "," : "") + "{\"mean_kl\":" + number(parts[p].kl / c) +
                ",\"top1_agreement\":" + number(parts[p].agree / c) + "}";
    finite &= parts[p].finite;
  }
  std::string ids;
  for (int i = 0; i < n; ++i) {
    firsts += (i ? "," : "") + std::to_string(first[i]);
    ids += i ? ",[" : "[";
    for (std::size_t t = 0; t < made[i].size(); ++t) ids += (t ? "," : "") + std::to_string(made[i][t]);
    ids += "]";
  }
  std::printf("{\"mode\":\"free\",\"dtype\":%d,\"window\":%d,\"sequences\":%d,\"prompt\":%d,"
              "\"generated\":%d,\"finite\":%s,\"quarters\":[%s],\"first_top1_change\":[%s],"
              "\"generated_ids\":[%s]}\n",
              int(format.dtype), format.window, n, a.prefill, a.decode, finite ? "true" : "false",
              quarters.c_str(), firsts.c_str(), ids.c_str());
  return finite ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const char* usage =
      "Usage: baryte_verify_paged --mode layers|greedy|ragged|graph|serve|quality|free\n"
      "       --model-dir <dir>\n"
      "       --tokens <raw int32 file> [--kv fp16|int8|int4|kivi] [--window <int>]\n"
      "       [--prefill <int>] [--decode <int>] [--chunk <int>] [--sequences <int>]\n"
      "       [--block <int>] [--blocks <int>] [--slots <int>] [--kv-percent <int>]\n"
      "       [--budget <int>] [--graph-rows <int,int,...>]\n";
  try {
    Args a;
    bool windowed = false;
    for (int i = 1; i < argc; i += 2) {
      const std::string flag = argv[i];
      BARYTE_CHECK(i + 1 < argc, std::string("Missing value or unknown flag: ") + flag + "\n" + usage);
      const std::string value = argv[i + 1];
      const std::map<std::string, int*> ints{
          {"--window", &a.format.window}, {"--prefill", &a.prefill}, {"--decode", &a.decode},
          {"--chunk", &a.chunk},          {"--block", &a.block},     {"--blocks", &a.blocks},
          {"--sequences", &a.sequences},  {"--slots", &a.slots},     {"--kv-percent", &a.kv_percent},
          {"--budget", &a.budget}};
      if (flag == "--mode") a.mode = value;
      else if (flag == "--model-dir") a.model_dir = value;
      else if (flag == "--tokens") a.tokens = value;
      else if (flag == "--kv") a.format.dtype = parse_format(value);
      else if (flag == "--graph-rows") {
        std::stringstream in(value);
        for (std::string item; std::getline(in, item, ',');) a.graph_rows.push_back(std::stoi(item));
      }
      else if (ints.count(flag)) *ints.at(flag) = std::stoi(value);
      else BARYTE_CHECK(false, "Unknown flag: " + flag + "\n" + usage);
      windowed |= flag == "--window";
    }
    if (!windowed && a.format.dtype != KVDType::INT4_KIVI) a.format.window = 0;
    BARYTE_CHECK(!a.model_dir.empty() && !a.tokens.empty(), usage);
    BARYTE_CHECK(a.prefill > 0 && a.decode > 0 && a.chunk >= 4 && a.block > 1 && a.blocks >= 0 &&
                     a.sequences > 0 && a.slots > 0 && a.kv_percent > 0, "Sizes must be positive");
    CudaStream stream;
    kernels::CublasHandle blas;
    if (a.mode == "layers") return run_layers(a, stream.get(), blas.get());
    if (a.mode == "greedy") return run_greedy(a, stream.get(), blas.get());
    if (a.mode == "ragged") return run_ragged(a, stream.get(), blas.get());
    if (a.mode == "graph") return run_graph(a, stream.get());
    if (a.mode == "serve") return run_serve(a, stream.get());
    if (a.mode == "quality") return run_quality(a, stream.get(), blas.get());
    if (a.mode == "free") return run_free(a, stream.get(), blas.get());
    BARYTE_CHECK(false, "Unknown mode: " + a.mode);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "baryte_verify_paged: %s\n", e.what());
  }
  return 2;
}
