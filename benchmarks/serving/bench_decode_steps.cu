// What CUDA graphs and planning ahead each buy in steady decoding, on a real checkpoint and real text.
//
//   steps    N sequences decode through the serving engine with and without graphs and overlap. The time
//            between two steps is the token gap, and `cpu_ms` what the host computes meanwhile.
//   batches  one decode step of N rows on the device: launched kernel by kernel, from a graph of its own
//            size, and from the graph of the next power of two. `submit_ms` is how long the host is busy.
//   trace    steps of the engine, captured for nsys and analyze_decode_steps.py

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "micro/bench_harness.h"
#include "runtime/model/step_runner.h"
#include "runtime/scheduler/serving_engine.h"

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

using namespace baryte;
using Clock = std::chrono::steady_clock;
using Row = PagedKVPool::Row;
using Tokens = std::vector<std::int64_t>;

struct Args {
  std::string mode = "steps", model_dir, tokens, engine = "graphs+overlap";
  std::vector<int> rows{1, 8, 16, 32};
  int context = 256, steps = 100, repeats = 3;
  KVDType kv = KVDType::FP16;
};

struct Mode {
  const char* name;
  bool graphs, overlap;
};
constexpr std::array<Mode, 4> kModes{{{"plain", false, false},
                                      {"graphs", true, false},
                                      {"overlap", false, true},
                                      {"graphs+overlap", true, true}}};

constexpr int kChunk = 64, kWarmup = 12, kTraced = 16;

double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

// CPU time of the whole process, including what the driver's threads use.
double cpu_ms() {
#ifdef _WIN32
  FILETIME created, exited, kernel, user;
  GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
  const auto ticks = [](FILETIME t) { return double(t.dwHighDateTime) * 4294967296.0 + t.dwLowDateTime; };
  return (ticks(kernel) + ticks(user)) / 1e4;
#else
  timespec t{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  return double(t.tv_sec) * 1e3 + double(t.tv_nsec) / 1e6;
#endif
}

double quantile(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return bench::compute_percentile(v, p);
}

struct Text {
  std::vector<std::int32_t> ids;
  Tokens at(std::size_t from, int count) const {
    Tokens out;
    for (int i = 0; i < count; ++i) out.push_back(ids[(from + i) % ids.size()]);
    return out;
  }
};

// Starts `rows` sequences of about --context tokens and calls `body` once all of them decode.
template <typename Body>
void with_engine(const Args& a, const TransformerModel& model, const Text& text, int rows, Mode mode,
                 int steps, Body body) {
  ServingEngine::Config config;
  config.max_sequences = rows;
  config.max_seq_len = a.context + steps + 64;
  config.kv_blocks = rows * ((config.max_seq_len + 15) / 16);
  config.kv = a.kv;
  config.kv_window = a.kv == KVDType::INT4_KIVI ? 128 : 0;
  config.batching = {std::max(4 * kChunk, rows + kChunk), kChunk};
  config.overlap = mode.overlap;
  if (!mode.graphs) config.graph_rows.emplace();
  ServingEngine engine(model, config);
  // The prompts take turns, so the first sequences decode longer. None may finish before the last starts.
  const int prefill = (rows * a.context + 4 * kChunk - 1) / (3 * kChunk) + 8;
  BARYTE_CHECK(prefill < a.context + 64, "Too many rows for this context");
  for (int r = 0; r < rows; ++r) {
    const int prompt = a.context - prefill * (rows - 1 - r) / std::max(1, rows - 1) / 2;
    engine.submit({text.at(3001 * std::size_t(r), std::max(16, prompt)),
                   config.max_seq_len - std::max(16, prompt), 1, {}});
  }
  while (int(engine.step().size()) < rows) {
  }
  for (int i = 0; i < kWarmup; ++i) (void)engine.step();
  body(engine);
}

void run_steps(const Args& a, const TransformerModel& model, const Text& text) {
  std::printf("rows,engine,gap_ms_p50,gap_ms_p95,gap_ms_p99,cpu_ms_per_step,tokens_per_s\n");
  std::mt19937 rng(520);
  for (const int rows : a.rows) {
    std::map<std::string, std::vector<double>> gaps, cpu;
    auto order = kModes;
    for (int r = 0; r < a.repeats; ++r) {
      std::shuffle(order.begin(), order.end(), rng);
      for (const Mode& mode : order) {
        with_engine(a, model, text, rows, mode, a.steps + kWarmup + 8, [&](ServingEngine& engine) {
          const double busy = cpu_ms();
          auto last = Clock::now();
          for (int i = 0; i < a.steps; ++i) {
            BARYTE_CHECK(int(engine.step().size()) == rows, "A sequence left the batch");
            const auto now = Clock::now();
            gaps[mode.name].push_back(ms(now - last));
            last = now;
          }
          cpu[mode.name].push_back((cpu_ms() - busy) / a.steps);
        });
      }
    }
    for (const Mode& mode : kModes) {
      const auto& g = gaps[mode.name];
      double sum = 0;
      for (const double v : g) sum += v;
      std::printf("%d,%s,%.3f,%.3f,%.3f,%.3f,%.1f\n", rows, mode.name, quantile(g, 0.5), quantile(g, 0.95),
                  quantile(g, 0.99), quantile(cpu[mode.name], 0.5), 1e3 * rows * double(g.size()) / sum);
      std::fflush(stdout);
    }
  }
}

void run_batches(const Args& a, const TransformerModel& model, const Text& text) {
  std::printf("live,rows,path,gpu_ms_p50,gpu_ms_p95,submit_ms_p50\n");
  constexpr int kSamples = 21, kSkip = 4;
  bench::L2CacheFlusher flush(bench::RooflineSpec::from_device_info(query_device_info()).l2_cache_bytes);
  std::mt19937 rng(521);
  for (const int live : a.rows) {
    int power = 1;
    while (power < live) power *= 2;
    CudaStream stream;
    const auto s = stream.get();
    const int max_len = a.context + 1;
    PagedKVCacheManager manager({power * ((max_len + 15) / 16), power, max_len});
    PagedKVPool pool(manager, model.num_layers(), int(model.config().num_key_value_heads),
                     std::max(power, 4 * kChunk), {a.kv, a.kv == KVDType::INT4_KIVI ? 128 : 0, kChunk});
    const auto sizes = StepRunner::default_graph_rows(power);
    const int next = *std::lower_bound(sizes.begin(), sizes.end(), live);
    struct Path {
      std::string name;
      int rows;
      StepRunner runner;
      std::vector<double> gpu, submit;
    };
    std::vector<std::unique_ptr<Path>> paths;
    const auto add = [&](const char* name, int rows, StepRunner::Options options) {
      paths.push_back(std::unique_ptr<Path>(
          new Path{name, rows, StepRunner(model, pool, s, std::move(options)), {}, {}}));
    };
    add("eager", live, {});
    add("graph", next, {{next}});
    if (power != next) add("graph", power, {{power}});

    StepRunner& any = paths[0]->runner;
    std::vector<Row> rows;
    Tokens ids;
    for (int r = 0; r < live; ++r) {
      BARYTE_CHECK(manager.allocate(r), "allocate failed");
      for (int at = 0; at < a.context; at += kChunk) {
        const int n = std::min(kChunk, a.context - at);
        BARYTE_CHECK(pool.append(r, n, s), "Out of KV blocks");
        const Row row{r, n};
        any.enqueue({&row, 1}, text.at(3001 * std::size_t(r) + at, n), {});
        (void)any.wait();
      }
      BARYTE_CHECK(pool.append(r, 1, s), "Out of KV blocks");
      rows.push_back({r, 1});
      ids.push_back(text.at(3001 * std::size_t(r) + a.context, 1)[0]);
    }
    std::vector<kernels::TokenRule> rules;
    for (int r = 0; r < live; ++r) rules.push_back({r, r});
    CudaEvent start, stop;
    std::vector<Path*> order;
    for (auto& p : paths) order.push_back(p.get());
    for (int i = -kSkip; i < kSamples; ++i) {
      std::shuffle(order.begin(), order.end(), rng);
      for (Path* p : order) {
        flush.flush(s);
        stream.synchronize();
        const auto t0 = Clock::now();
        start.record(s);
        p->runner.enqueue(rows, ids, rules);  // the same tokens again, which rewrites the same K/V
        const auto t1 = Clock::now();
        stop.record(s);
        (void)p->runner.wait();
        stop.synchronize();
        if (i < 0) continue;
        p->gpu.push_back(CudaEvent::elapsed_ms(start, stop));
        p->submit.push_back(ms(t1 - t0));
      }
    }
    for (const auto& p : paths)
      std::printf("%d,%d,%s,%.3f,%.3f,%.3f\n", live, p->rows, p->name.c_str(), quantile(p->gpu, 0.5),
                  quantile(p->gpu, 0.95), quantile(p->submit, 0.5));
    std::fflush(stdout);
  }
}

std::vector<int> parse_list(const std::string& csv) {
  std::vector<int> out;
  std::stringstream in(csv);
  for (std::string item; std::getline(in, item, ',');) out.push_back(std::stoi(item));
  return out;
}

}  // namespace

int main(int argc, char** argv) try {
  Args a;
  const std::map<std::string, int*> ints{
      {"--context", &a.context}, {"--steps", &a.steps}, {"--repeats", &a.repeats}};
  const std::map<std::string, std::string*> strings{{"--mode", &a.mode},
                                                    {"--model-dir", &a.model_dir},
                                                    {"--tokens", &a.tokens},
                                                    {"--engine", &a.engine}};
  for (int i = 1; i < argc; i += 2) {
    const std::string flag = argv[i], value = i + 1 < argc ? argv[i + 1] : "";
    if (value.empty()) throw std::invalid_argument("Missing value for " + flag);
    if (ints.count(flag)) *ints.at(flag) = std::stoi(value);
    else if (strings.count(flag)) *strings.at(flag) = value;
    else if (flag == "--rows") a.rows = parse_list(value);
    else if (flag == "--kv" && (value == "fp16" || value == "kivi"))
      a.kv = value == "fp16" ? KVDType::FP16 : KVDType::INT4_KIVI;
    else throw std::invalid_argument("Unknown flag " + flag);
  }
  const auto mode = std::find_if(kModes.begin(), kModes.end(), [&](const Mode& m) { return a.engine == m.name; });
  if (a.model_dir.empty() || a.tokens.empty() || a.rows.empty() || mode == kModes.end() ||
      (a.mode != "steps" && a.mode != "batches" && a.mode != "trace")) {
    std::fprintf(stderr,
                 "Usage: baryte_bench_decode_steps --mode steps|batches|trace --model-dir <dir>\n"
                 "       --tokens <raw int32 file> [--rows 1,8,16,32] [--kv fp16|kivi] [--context 256]\n"
                 "  steps [--steps 100] [--repeats 3]\n"
                 "  trace [--engine plain|graphs|overlap|graphs+overlap]  (first row count)\n");
    return 1;
  }
  Text text;
  {
    std::ifstream in(a.tokens, std::ios::binary);
    const std::string raw((std::istreambuf_iterator<char>(in)), {});
    text.ids.resize(raw.size() / 4);
    std::memcpy(text.ids.data(), raw.data(), text.ids.size() * 4);
    BARYTE_CHECK(!text.ids.empty(), "Cannot read " + a.tokens);
  }
  CudaStream stream;
  const auto model = TransformerModel::load_from_dir(a.model_dir, stream.get(), /*fuse_gate_up=*/true);
  BARYTE_CHECK(model.uses_fused_moe(), "Checkpoint cannot use the four-stage MoE op");
  std::fprintf(stderr, "%s, %.2f GiB of weights\n", query_device_info().name.c_str(),
               double(model.weight_bytes()) / double(1 << 30));
  if (a.mode == "steps") run_steps(a, model, text);
  if (a.mode == "batches") run_batches(a, model, text);
  if (a.mode == "trace") {
    with_engine(a, model, text, a.rows[0], *mode, kTraced + kWarmup + 8, [](ServingEngine& engine) {
      BARYTE_CUDA_CHECK(cudaProfilerStart());
      for (int i = 0; i < kTraced; ++i) (void)engine.step();
      BARYTE_CUDA_CHECK(cudaProfilerStop());
    });
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
