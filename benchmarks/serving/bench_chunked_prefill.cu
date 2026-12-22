// What the scheduler's token budget costs and buys on a real checkpoint and real text.
//
//   tpot    clients decode in a closed loop while long prompts arrive at fixed times. Each budget
//           sees the same arrivals. The gap between two tokens of one client is what a user waits.
//   chunks  one long prompt in chunks of each size, alone or next to decoding rows: step latency,
//           total prefill time, and how many experts each chunk uses and how full their tiles are.
//   trace   the same prefill for the first chunk size, captured for nsys
//
// A budget is written tokens or tokens:chunk, where chunk caps what one prompt may take of it. Budget
// 0 runs every prompt in one step, however long.

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/linear/cublas_gemm.h"
#include "micro/bench_harness.h"
#include "runtime/model/transformer_model.h"
#include "runtime/scheduler/serving_engine.h"

namespace {

using namespace baryte;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<std::int64_t>;

struct Budget {
  int tokens, chunk;
};

struct Args {
  std::string mode = "tpot", model_dir, tokens, counts, gaps;
  std::vector<Budget> budgets{{0, 0}, {128, 128}, {256, 256}, {512, 512}, {512, 256}, {1024, 1024}};
  std::vector<int> chunks{32, 64, 128, 256, 512, 1024, 2048, 4096, 8192};
  std::vector<int> layers;  // whose routing `counts` keeps
  int clients = 16, prompt = 256, output = 128;
  int long_prompt = 8192, long_output = 32, longs = 8, interval_ms = 4000, max_longs = 3;
  int repeats = 3;
  KVDType kv = KVDType::FP16;
};

double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

struct Stats {
  std::vector<double> values;
  std::string json() {
    std::sort(values.begin(), values.end());
    if (values.empty()) return "null";
    double sum = 0;
    for (const double v : values) sum += v;
    const auto q = [&](double p) { return bench::compute_percentile(values, p); };
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "{\"n\":%zu,\"mean\":%.3f,\"p50\":%.3f,\"p95\":%.3f,\"p99\":%.3f,\"p999\":%.3f,"
                  "\"max\":%.3f}",
                  values.size(), sum / double(values.size()), q(0.5), q(0.95), q(0.99), q(0.999),
                  values.back());
    return buf;
  }
};

class Text {
 public:
  explicit Text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string raw((std::istreambuf_iterator<char>(in)), {});
    ids_.resize(raw.size() / 4);
    std::copy_n(raw.data(), ids_.size() * 4, reinterpret_cast<char*>(ids_.data()));
    BARYTE_CHECK(!ids_.empty(), "Cannot read " + path);
  }
  Tokens at(std::size_t from, int count) const {
    Tokens out;
    for (int i = 0; i < count; ++i) out.push_back(ids_[(from + i) % ids_.size()]);
    return out;
  }

 private:
  std::vector<std::int32_t> ids_;
};

// One run of the serving loop under one budget.
void run_tpot(const Args& a, const TransformerModel& model, const Text& text, Budget budget,
              int repeat, std::FILE* gaps) {
  const int slots = a.clients + a.max_longs, client_len = 3 * (a.prompt + a.output) / 2;
  ServingEngine::Config config;
  config.max_sequences = slots;
  config.max_seq_len = std::max(client_len, a.long_prompt + a.long_output);
  config.kv_blocks = a.clients * (client_len / 16 + 1) +
                     a.max_longs * ((a.long_prompt + a.long_output) / 16 + 1) + slots;
  config.kv = a.kv;
  config.kv_window = a.kv == KVDType::INT4_KIVI ? 128 : 0;
  config.batching = {budget.tokens, budget.chunk};
  // Room for a few client prompts, so that one in the same step cannot split the long one.
  if (!budget.tokens)
    config.batching = {a.long_prompt + 4 * (3 * a.prompt / 2) + slots, a.long_prompt};
  ServingEngine engine(model, config);

  struct Live {
    int client;  // -1 for a long prompt
    double submitted, first = 0, last = 0;
    int tokens = 0;
    bool counted = true;  // every token fell into the window
  };
  std::map<RequestId, Live> live;
  // Lengths and texts depend on the client and its turn only, so all budgets serve the same requests.
  std::vector<int> turns(a.clients, 0);
  const auto start = Clock::now();
  const auto now = [&] { return ms(Clock::now() - start); };
  const auto submit_client = [&](int c, bool warm) {
    std::mt19937 rng(1000 * c + turns[c]);
    const auto around = [&](int n) { return n / 2 + int(rng() % std::uint32_t(n + 1)); };
    const int prompt = around(a.prompt);
    // Clients start out of phase.
    const int output = warm ? 1 + (c + 1) * a.output / a.clients : std::max(2, around(a.output));
    live[engine.submit({text.at(40000 + 3001 * c + 977 * turns[c]++, prompt), output, 1, {}})] = {
        c, now()};
  };
  for (int c = 0; c < a.clients; ++c) submit_client(c, true);

  const double lead = 1500, window = double(a.longs) * a.interval_ms;
  double begin = -1;  // set once every client is decoding
  int arrived = 0;
  Stats itl, itl_mixed, tpot, ttft, long_ttft, mixed_ms, decode_ms;
  long long made = 0, steps = 0, prompt_tokens = 0;
  double decoding = 0, mixing_ms = 0;  // clients past their first token, weighted by step time
  while (true) {
    const double t = now();
    if (begin < 0 && std::all_of(live.begin(), live.end(), [](auto& l) { return l.second.tokens > 0; }))
      begin = t + lead;
    while (begin >= 0 && arrived < a.longs && t >= begin + double(arrived) * a.interval_ms) {
      // Timed from when it was due, not from when the last step let it in.
      live[engine.submit({text.at(20011 * std::size_t(arrived), a.long_prompt), a.long_output, 1, {}})] = {
          -1, begin + double(arrived) * a.interval_ms};
      ++arrived;
    }
    if (begin >= 0 && t >= begin + window) break;
    // A long prompt is in the system and has no token yet.
    const bool mixing = std::any_of(live.begin(), live.end(), [](auto& l) {
      return l.second.client < 0 && !l.second.tokens;
    });
    const auto clients_decoding = std::count_if(live.begin(), live.end(), [](auto& l) {
      return l.second.client >= 0 && l.second.tokens;
    });
    const auto outputs = engine.step();
    const double done = now();
    const bool inside = begin >= 0 && done >= begin && done < begin + window;
    if (inside && mixing) {
      decoding += double(clients_decoding) * (done - t);
      mixing_ms += done - t;
    }
    if (inside) {
      ++steps;
      made += static_cast<long long>(outputs.size());
      prompt_tokens += engine.batch_tokens() - static_cast<long long>(outputs.size());
      if (!outputs.empty())
        (engine.batch_tokens() > engine.batch_rows() ? mixed_ms : decode_ms).values.push_back(done - t);
    }
    std::vector<int> again;
    for (const auto& o : outputs) {
      Live& l = live.at(o.request);
      l.counted &= inside;
      if (++l.tokens == 1) {
        l.first = done;
        if (inside) (l.client < 0 ? long_ttft : ttft).values.push_back(done - l.submitted);
      } else if (inside && l.client >= 0) {
        itl.values.push_back(done - l.last);
        if (mixing) itl_mixed.values.push_back(done - l.last);
        if (gaps)
          std::fprintf(gaps, "%d,%d,%d,%d,%d,%.3f,%.3f\n", budget.tokens, budget.chunk, repeat, l.client, int(mixing),
                       done - begin, done - l.last);
      }
      l.last = done;
      if (o.finish == FinishReason::kNone) continue;
      if (l.client >= 0) {
        if (l.counted && l.tokens > 1)
          tpot.values.push_back((l.last - l.first) / double(l.tokens - 1));
        again.push_back(l.client);
      }
      live.erase(o.request);
    }
    for (const int c : again) submit_client(c, false);
  }
  int unfinished = 0;
  for (const auto& [id, l] : live) unfinished += l.client < 0;
  std::printf("{\"mode\":\"tpot\",\"budget\":%d,\"max_chunk\":%d,\"repeat\":%d,\"kv\":%d,\"clients\":%d,"
              "\"prompt\":%d,\"output\":%d,\"long_prompt\":%d,\"longs\":%d,\"interval_ms\":%d,\n"
              "  \"itl_ms\":%s,\n  \"itl_during_long_prefill_ms\":%s,\n  \"request_tpot_ms\":%s,\n  \"client_ttft_ms\":%s,\n  \"long_ttft_ms\":%s,\n"
              "  \"mixed_step_ms\":%s,\n  \"decode_step_ms\":%s,\n"
              "  \"output_tokens_per_s\":%.1f,\"prompt_tokens_per_s\":%.1f,\"steps\":%lld,"
              "\"clients_decoding_during_long_prefill\":%.2f,\"unfinished_longs\":%d,"
              "\"preemptions\":%lld,\"kv_bytes\":%zu,\"ring_bytes\":%zu,\"workspace_bytes\":%zu}\n",
              budget.tokens, config.batching.max_chunk, repeat, int(a.kv), a.clients, a.prompt, a.output,
              a.long_prompt, a.longs, a.interval_ms, itl.json().c_str(), itl_mixed.json().c_str(),
              tpot.json().c_str(), ttft.json().c_str(), long_ttft.json().c_str(),
              mixed_ms.json().c_str(), decode_ms.json().c_str(), 1e3 * double(made) / window,
              1e3 * double(prompt_tokens) / window, steps, mixing_ms > 0 ? decoding / mixing_ms : 0,
              unfinished, static_cast<long long>(engine.scheduler().num_preemptions()),
              engine.pool().page_bytes(), engine.pool().ring_bytes(), engine.workspace_bytes());
  std::fflush(stdout);
}

struct Chunked {
  const Args& args;
  const TransformerModel& model;
  const Text& text;
  CudaStream stream;
  kernels::CublasHandle blas;
  TransformerModelWorkspace workspace;

  struct Result {
    std::vector<double> steps;
    std::size_t ring_bytes = 0;
  };

  // Prefills the long prompt in slot 0, with every client decoding in the other slots.
  Result run(int chunk, ModelTelemetry* telemetry, const std::function<void(int, int)>& after) {
    const auto& c = model.config();
    const int n = args.long_prompt, rows = args.clients, steps = (n + chunk - 1) / chunk;
    const int longest = std::max(n, args.prompt + steps);
    const bool quantized = args.kv != KVDType::FP16;
    const int fill = std::min(quantized ? chunk : args.prompt, args.prompt);
    PagedKVCacheManager manager(
        {(n + 15) / 16 + rows * ((args.prompt + steps + 15) / 16), rows + 1, longest});
    PagedKVPool pool(manager, model.num_layers(), int(c.num_key_value_heads),
                     std::max(chunk, fill) + rows,
                     {args.kv, args.kv == KVDType::INT4_KIVI ? 128 : 0, std::max(chunk, fill)});
    model.reserve_paged(pool, workspace);
    for (int s = 0; s <= rows; ++s) BARYTE_CHECK(manager.allocate(s), "allocate failed");
    std::vector<PagedKVPool::Row> batch;
    Tokens ids;
    const auto add = [&](int slot, int count) {
      const int at = manager.seq_len(slot);
      BARYTE_CHECK(pool.append(slot, count, stream.get()), "Out of KV blocks");
      const Tokens part = text.at(slot ? 40000 + 3001 * std::size_t(slot) + at : at, count);
      ids.insert(ids.end(), part.begin(), part.end());
      batch.push_back({slot, count});
    };
    const auto forward = [&](ModelTelemetry* t) {
      BARYTE_CHECK(pool.try_upload(batch, stream.get(), ids), "Upload still in flight");
      auto ctx = AttentionContext::from_paged_kv(pool);
      (void)model.forward_logits(ForwardBatch::from_paged(pool), ctx, blas.get(), workspace, true,
                                 nullptr, stream.get(), t);
    };
    for (int s = 1; s <= rows; ++s) {
      while (manager.seq_len(s) < args.prompt) {
        batch.clear();
        ids.clear();
        add(s, std::min(fill, args.prompt - manager.seq_len(s)));
        forward(nullptr);
        stream.synchronize();
      }
    }
    Result out;
    out.ring_bytes = pool.ring_bytes();
    CudaEvent start, stop;
    for (int at = 0; at < n; at += chunk) {
      batch.clear();
      ids.clear();
      for (int s = 1; s <= rows; ++s) add(s, 1);
      const int m = std::min(chunk, n - at);
      add(0, m);
      start.record(stream.get());
      forward(telemetry);
      stop.record(stream.get());
      stop.synchronize();
      out.steps.push_back(CudaEvent::elapsed_ms(start, stop));
      if (after) after(at / chunk, m);
    }
    return out;
  }
};

void run_chunks(const Args& a, const TransformerModel& model, const Text& text) {
  Chunked bench{a, model, text, {}, {}, {}};
  const auto& c = model.config();
  std::vector<int> order = a.chunks;
  order.erase(std::remove_if(order.begin(), order.end(), [&](int x) { return x > a.long_prompt; }),
              order.end());
  std::sort(order.rbegin(), order.rend());
  const auto sizes = order;
  (void)bench.run(sizes.front(), nullptr, {});  // sizes the workspace and warms the clocks
  std::map<int, std::vector<Chunked::Result>> results;
  std::mt19937 rng(511);
  for (int r = 0; r < a.repeats; ++r) {
    std::shuffle(order.begin(), order.end(), rng);
    for (const int chunk : order) results[chunk].push_back(bench.run(chunk, nullptr, {}));
  }
  std::FILE* counts = a.counts.empty() ? nullptr : std::fopen(a.counts.c_str(), "w");
  BARYTE_CHECK(a.counts.empty() || counts, "Cannot write " + a.counts);
  for (const int chunk : sizes) {
    // Routing of the batches just timed. Each layer reads only the experts that some token picked.
    double active = 0, tiles = 0, seen = 0, tokens = 0;
    if (model.uses_fused_moe()) {
      ModelTelemetry telemetry;
      telemetry.reset(c);
      (void)bench.run(chunk, &telemetry, [&](int step, int m) {
        for (int l = 0; l < model.num_layers(); ++l) {
          const auto& e = telemetry.layers[l].expert_counts;
          if (e.empty()) continue;
          for (const auto n : e) {
            active += n > 0;
            tiles += double((n + 15) / 16);
          }
          tokens += m + a.clients;
          ++seen;
          if (counts && step == 0 && std::count(a.layers.begin(), a.layers.end(), l)) {
            std::fprintf(counts, "%d,%d", l, m + a.clients);
            for (const auto n : e) std::fprintf(counts, ",%llu", static_cast<unsigned long long>(n));
            std::fprintf(counts, "\n");
          }
        }
        telemetry.reset(c);
      });
    }
    Stats totals, steps, last;
    for (const auto& r : results[chunk]) {
      double sum = 0;
      for (const double v : r.steps) sum += v;
      totals.values.push_back(sum);
      steps.values.insert(steps.values.end(), r.steps.begin(), r.steps.end());
      last.values.push_back(r.steps.back());
    }
    std::printf("{\"mode\":\"chunks\",\"chunk\":%d,\"clients\":%d,\"kv\":%d,\"long_prompt\":%d,"
                "\"prefill_ms\":%s,\n  \"step_ms\":%s,\"last_step_ms\":%s,\n"
                "  \"active_experts\":%.2f,\"tokens_per_active_expert\":%.2f,\"tile_fill\":%.4f,"
                "\"ring_bytes_per_slot\":%zu}\n",
                chunk, a.clients, int(a.kv), a.long_prompt, totals.json().c_str(), steps.json().c_str(),
                last.json().c_str(), seen ? active / seen : 0, active ? 8 * tokens / active : 0,
                tiles ? 8 * tokens / (16 * tiles) : 0,
                results[chunk][0].ring_bytes / std::size_t(a.clients + 1));
    std::fflush(stdout);
  }
  if (counts) std::fclose(counts);
}

std::vector<int> parse_list(const std::string& csv) {
  std::vector<int> out;
  std::stringstream in(csv);
  for (std::string item; std::getline(in, item, ',');) out.push_back(std::stoi(item));
  return out;
}

std::vector<Budget> parse_budgets(const std::string& csv) {
  std::vector<Budget> out;
  std::stringstream in(csv);
  for (std::string item; std::getline(in, item, ',');) {
    const auto colon = item.find(':');
    const int tokens = std::stoi(item);
    out.push_back({tokens, colon == std::string::npos ? tokens : std::stoi(item.substr(colon + 1))});
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) try {
  Args a;
  const std::map<std::string, int*> ints{
      {"--clients", &a.clients},         {"--prompt", &a.prompt},
      {"--output", &a.output},           {"--long-prompt", &a.long_prompt},
      {"--long-output", &a.long_output}, {"--longs", &a.longs},
      {"--interval-ms", &a.interval_ms}, {"--max-longs", &a.max_longs},
      {"--repeats", &a.repeats}};
  const std::map<std::string, std::vector<int>*> lists{
      {"--chunks", &a.chunks}, {"--layers", &a.layers}};
  const std::map<std::string, std::string*> strings{{"--mode", &a.mode},
                                                    {"--model-dir", &a.model_dir},
                                                    {"--tokens", &a.tokens},
                                                    {"--counts", &a.counts},
                                                    {"--gaps", &a.gaps}};
  for (int i = 1; i < argc; i += 2) {
    const std::string flag = argv[i], value = i + 1 < argc ? argv[i + 1] : "";
    if (value.empty()) throw std::invalid_argument("Missing value for " + flag);
    if (ints.count(flag)) *ints.at(flag) = std::stoi(value);
    else if (lists.count(flag)) *lists.at(flag) = parse_list(value);
    else if (strings.count(flag)) *strings.at(flag) = value;
    else if (flag == "--budgets") a.budgets = parse_budgets(value);
    else if (flag == "--kv" && (value == "fp16" || value == "kivi"))
      a.kv = value == "fp16" ? KVDType::FP16 : KVDType::INT4_KIVI;
    else throw std::invalid_argument("Unknown flag " + flag);
  }
  if (a.model_dir.empty() || a.tokens.empty() ||
      (a.mode != "tpot" && a.mode != "chunks" && a.mode != "trace")) {
    std::fprintf(stderr,
                 "Usage: baryte_bench_chunked_prefill --mode tpot|chunks|trace --model-dir <dir>\n"
                 "       --tokens <raw int32 file> [--kv fp16|kivi] [--clients 16] [--prompt 256]\n"
                 "       [--long-prompt 8192] [--repeats 3]\n"
                 "  tpot [--budgets 0,128,256,512,512:256,1024] [--output 128]\n"
                 "       [--long-output 32] [--longs 8] [--interval-ms 4000] [--max-longs 3]\n"
                 "       [--gaps <csv>]\n"
                 "  chunks [--chunks 32,...,8192] [--counts <csv> --layers 0,30,36]\n");
    return 1;
  }
  const Text text(a.tokens);
  CudaStream stream;
  const auto model = TransformerModel::load_from_dir(a.model_dir, stream.get(), /*fuse_gate_up=*/true);
  std::fprintf(stderr, "%s, %.2f GiB of weights\n", query_device_info().name.c_str(),
               double(model.weight_bytes()) / double(1 << 30));
  if (a.mode == "chunks") {
    run_chunks(a, model, text);
    return 0;
  }
  if (a.mode == "trace") {
    Chunked bench{a, model, text, {}, {}, {}};
    (void)bench.run(a.chunks.at(0), nullptr, {});
    BARYTE_CUDA_CHECK(cudaProfilerStart());
    (void)bench.run(a.chunks.at(0), nullptr, {});
    BARYTE_CUDA_CHECK(cudaProfilerStop());
    return 0;
  }
  std::FILE* gaps = a.gaps.empty() ? nullptr : std::fopen(a.gaps.c_str(), "w");
  BARYTE_CHECK(a.gaps.empty() || gaps, "Cannot write " + a.gaps);
  if (gaps) std::fprintf(gaps, "budget,max_chunk,repeat,client,mixing,t_ms,gap_ms\n");
  std::mt19937 rng(512);
  auto order = a.budgets;
  for (int r = 0; r < a.repeats; ++r) {
    std::shuffle(order.begin(), order.end(), rng);
    for (const Budget budget : order) run_tpot(a, model, text, budget, r, gaps);
  }
  if (gaps) std::fclose(gaps);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
