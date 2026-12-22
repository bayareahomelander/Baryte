#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "checkpoint_fixture.h"
#include "core/cuda_stream.h"
#include "kernels/linear/cublas_gemm.h"
#include "runtime/model/transformer_model.h"

namespace baryte::testing {
namespace {

using Row = PagedKVPool::Row;
using Tokens = std::vector<std::int64_t>;
using Halfs = std::vector<__half>;

constexpr int kVocab = 128;
constexpr int kHidden = 256;
constexpr int kMoeInter = 136;  // leaves a padded half tile of gate/up rows
constexpr int kDense = 320;
constexpr int kHeadDim = 128;
constexpr int kMaxLen = 192;
constexpr double kInf = std::numeric_limits<double>::infinity();

struct Spec {
  bool grouped = true;  // Qwen3 style: 8 Q heads per KV head, per-head norm, first layer dense
  bool asym = true;
  int experts = 64;
  bool interleaved = false;
  bool packed_head = false;  // W4A16 lm_head
};

struct ExpertStack {
  std::vector<std::uint32_t> qweight, zeros;
  Halfs scales;

  void add(const QuantPack& p) {
    qweight.insert(qweight.end(), p.qweight.begin(), p.qweight.end());
    scales.insert(scales.end(), p.scales.begin(), p.scales.end());
    zeros.insert(zeros.end(), p.qzeros.begin(), p.qzeros.end());
  }
  void emit(SafetensorsBuilder& sb, const std::string& prefix, int experts, std::int64_t out,
            std::int64_t in) const {
    const auto s = kernels::compute_w4a16_packed_shape(out, in);
    sb.add_u32_as_i32(prefix + ".qweight", {experts, s.num_n_tiles, s.num_k_tiles, 128}, qweight);
    sb.add_f16(prefix + ".scales", {experts, s.num_n_tiles, s.num_groups, 64}, scales);
    if (!zeros.empty())
      sb.add_u32_as_i32(prefix + ".qzeros", {experts, s.num_n_tiles, s.num_groups, 8}, zeros);
  }
};

QuantPack interleave(const QuantPack& gate, const QuantPack& up) {
  QuantPack out;
  out.out_features = 2 * gate.out_features;
  out.in_features = gate.in_features;
  const auto s = kernels::compute_w4a16_packed_shape(out.out_features, out.in_features);
  out.q_nk.resize(2 * gate.q_nk.size());
  out.scales_ng.resize(2 * gate.scales_ng.size());
  out.zeros_ng.resize(2 * gate.zeros_ng.size());
  const auto weave = [&](const auto& g, const auto& u, auto& dst, std::int64_t width) {
    if (!g.empty())
      kernels::interleave_gate_up_rows_cpu(g.data(), u.data(), dst.data(), gate.out_features, width);
  };
  weave(gate.q_nk, up.q_nk, out.q_nk, out.in_features);
  weave(gate.scales_ng, up.scales_ng, out.scales_ng, s.num_groups);
  weave(gate.zeros_ng, up.zeros_ng, out.zeros_ng, s.num_groups);
  const bool asym = !gate.zeros_ng.empty();
  out.qweight.resize(s.qweight_words);
  out.scales.resize(s.scales_elems);
  out.qzeros.resize(asym ? s.zeros_words : 0);
  kernels::pack_w4a16_cpu(out.q_nk.data(), out.scales_ng.data(),
                          asym ? out.zeros_ng.data() : nullptr, out.out_features, out.in_features,
                          128, asym, out.qweight.data(), out.scales.data(),
                          asym ? out.qzeros.data() : nullptr);
  return out;
}

void write_checkpoint(const std::filesystem::path& dir, const Spec& spec) {
  const int heads = spec.grouped ? 8 : 2, kv_heads = spec.grouped ? 1 : 2;
  const int layers = spec.grouped ? 3 : 2;
  std::ostringstream cfg;
  cfg << "{\"model_type\":\"" << (spec.grouped ? "qwen3_moe" : "olmoe") << "\",\"vocab_size\":"
      << kVocab << ",\"hidden_size\":" << kHidden << ",\"num_hidden_layers\":" << layers
      << ",\"num_attention_heads\":" << heads << ",\"num_key_value_heads\":" << kv_heads
      << ",\"num_experts\":" << spec.experts << ",\"num_experts_per_tok\":8"
      << ",\"rope_theta\":10000.0,\"max_position_embeddings\":" << kMaxLen
      << ",\"tie_word_embeddings\":false,\"eos_token_id\":0,\"rms_norm_eps\":1e-6";
  if (spec.grouped) {
    cfg << ",\"head_dim\":" << kHeadDim << ",\"intermediate_size\":" << kDense
        << ",\"moe_intermediate_size\":" << kMoeInter
        << ",\"mlp_only_layers\":[0],\"norm_topk_prob\":true}";
  } else {
    cfg << ",\"intermediate_size\":" << kMoeInter << ",\"norm_topk_prob\":false}";
  }
  write_text_file(dir / "config.json", cfg.str());
  const std::string method = spec.asym ? "w4a16_asym" : "w4a16_sym";
  write_text_file(
      dir / "baryte_quant.json",
      "{\"format\":\"baryte_w4a16_v1\",\"quant_method\":\"" + method +
          "\",\"source_format\":\"rtn\",\"bits\":4,\"group_size\":128,\"has_zero_point\":" +
          (spec.asym ? "true" : "false") +
          ",\"desc_act\":false,\"tile_k\":16,\"tile_n\":64,\"fused_qkv\":true,"
          "\"stacked_experts\":true,\"interleaved_gate_up\":" +
          (spec.interleaved ? "true" : "false") +
          ",\"gate_up_interleave_block\":8,"
          "\"fp16_modules\":[\"embed_tokens\",\"router\"" +
          (spec.packed_head ? "" : ",\"lm_head\"") + "]}");

  SafetensorsBuilder sb;
  sb.set_metadata("baryte_format", "baryte_w4a16_v1");
  sb.set_metadata("baryte_quant_method", method);
  std::uint32_t seed = 1;
  const auto f16 = [&](const std::string& name, std::vector<std::int64_t> shape, float lo, float hi) {
    std::size_t n = 1;
    for (const auto d : shape) n *= d;
    sb.add_f16(name, std::move(shape), make_random_halfs(n, seed++, lo, hi));
  };
  const auto w4 = [&](const std::string& prefix, std::int64_t out, std::int64_t in) {
    emit_packed_linear(sb, prefix, make_quant_pack(out, in, spec.asym, seed++), spec.asym, false);
  };
  // Token v leans towards centroid v % groups, and all eight experts of a group towards the same
  // one. That leaves a wide top-8 margin, so rounding cannot reroute a token between runs.
  const int groups = spec.experts / 8;
  const Halfs centroids = make_random_halfs(groups * kHidden, 99, -1.0f, 1.0f);
  const auto clustered = [&](const std::string& name, int rows, auto group, float pull, float noise) {
    Halfs data = make_random_halfs(rows * kHidden, seed++, -noise, noise);
    for (int i = 0; i < rows * kHidden; ++i) {
      const float c = __half2float(centroids[group(i / kHidden) * kHidden + i % kHidden]);
      data[i] = __float2half(__half2float(data[i]) + (c < 0 ? -pull : pull));
    }
    sb.add_f16(name, {rows, kHidden}, data);
  };
  clustered("model.embed_tokens.weight", kVocab, [&](int v) { return v % groups; }, 0.6f, 0.3f);
  const int q_norm = spec.grouped ? kHeadDim : heads * kHeadDim;
  for (int l = 0; l < layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    f16(p + "input_layernorm.weight", {kHidden}, 0.95f, 1.05f);
    f16(p + "post_attention_layernorm.weight", {kHidden}, 0.95f, 1.05f);
    f16(p + "self_attn.q_norm.weight", {q_norm}, 0.95f, 1.05f);
    f16(p + "self_attn.k_norm.weight", {q_norm}, 0.95f, 1.05f);
    w4(p + "self_attn.qkv_proj", (heads + 2 * kv_heads) * kHeadDim, kHidden);
    w4(p + "self_attn.o_proj", kHidden, heads * kHeadDim);
    if (spec.grouped && l == 0) {
      w4(p + "mlp.gate_proj", kDense, kHidden);
      w4(p + "mlp.up_proj", kDense, kHidden);
      w4(p + "mlp.down_proj", kHidden, kDense);
      continue;
    }
    clustered(p + "mlp.gate.weight", spec.experts, [](int e) { return e / 8; }, 0.03f, 0.05f);
    ExpertStack gate, up, gate_up, down;
    for (int e = 0; e < spec.experts; ++e) {
      const auto g = make_quant_pack(kMoeInter, kHidden, spec.asym, seed++);
      const auto u = make_quant_pack(kMoeInter, kHidden, spec.asym, seed++);
      gate.add(g);
      up.add(u);
      if (spec.interleaved) gate_up.add(interleave(g, u));
      down.add(make_quant_pack(kHidden, kMoeInter, spec.asym, seed++));
    }
    const std::string m = p + "mlp.experts.";
    if (spec.interleaved) {
      gate_up.emit(sb, m + "gate_up_proj", spec.experts, 2 * kMoeInter, kHidden);
    } else {
      gate.emit(sb, m + "gate_proj", spec.experts, kMoeInter, kHidden);
      up.emit(sb, m + "up_proj", spec.experts, kMoeInter, kHidden);
    }
    down.emit(sb, m + "down_proj", spec.experts, kHidden, kMoeInter);
  }
  f16("model.norm.weight", {kHidden}, 0.95f, 1.05f);
  if (spec.packed_head) w4("lm_head", kVocab, kHidden);
  else f16("lm_head.weight", {kVocab, kHidden}, -0.3f, 0.3f);
  sb.write_to(dir / "model.safetensors");
}

TransformerModel make_model(const Spec& spec, bool fuse_gate_up = true) {
  TempDirGuard dir("baryte_paged_forward");
  write_checkpoint(dir.path(), spec);
  return TransformerModel::load_from_dir(dir.path(), nullptr, fuse_gate_up);
}

Tokens random_tokens(int count, std::uint32_t seed) {
  std::mt19937 rng(seed);
  Tokens out(count);
  for (auto& t : out) t = rng() % kVocab;
  return out;
}

// Runs on its own non-blocking stream, so any setup left on the null stream would race it.
struct Engine {
  CudaStream stream;
  const TransformerModel& model;
  PagedKVCacheManager manager;
  PagedKVPool pool;
  TransformerModelWorkspace workspace;
  kernels::CublasHandle cublas;

  Engine(const TransformerModel& m, PagedKVFormat format, int sequences, int max_tokens,
         int blocks = 0)
      : model(m),
        manager({blocks ? blocks : sequences * kMaxLen / 16, sequences, kMaxLen}),
        pool(manager, m.num_layers(), m.config().num_key_value_heads, max_tokens, format) {
    model.reserve_paged(pool, workspace, /*last_token_only=*/false);
  }

  // Logits of every new token, or of each row's last one, in batch order.
  Halfs run(const std::vector<Row>& rows, const Tokens& ids, ModelTelemetry* telemetry = nullptr,
            bool last_token_only = false) {
    Halfs out;
    model.forward_host_rows(rows, ids, pool, cublas.get(), workspace, out, last_token_only,
                            stream.get(), telemetry);
    return out;
  }
};

bool same_bits(const Halfs& a, const Halfs& b) {
  return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(__half));
}

// All logits of one sequence run alone: a prefill chunk at a time, then token by token.
Halfs run_alone(const TransformerModel& model, PagedKVFormat format, const Tokens& ids,
                int prefill) {
  Engine e(model, format, 1, format.max_chunk);
  EXPECT_TRUE(e.manager.allocate(0));
  Halfs all;
  for (int at = 0; at < int(ids.size());) {
    const int n = at < prefill ? std::min(format.max_chunk, prefill - at) : 1;
    const auto part = e.run({{0, n}}, Tokens(ids.begin() + at, ids.begin() + at + n));
    all.insert(all.end(), part.begin(), part.end());
    at += n;
  }
  return all;
}

// Relative RMSE of the logits of each token.
std::vector<double> token_errors(const Halfs& actual, const Halfs& reference) {
  EXPECT_EQ(actual.size(), reference.size());
  std::vector<double> out;
  for (std::size_t i = 0; i < actual.size(); i += kVocab) {
    double err = 0, ref = 0;
    for (std::size_t j = i; j < i + kVocab; ++j) {
      const double a = __half2float(actual[j]), r = __half2float(reference[j]);
      err += (a - r) * (a - r);
      ref += r * r;
    }
    out.push_back(err == err ? std::sqrt(err / ref) : kInf);
  }
  return out;
}

double worst(const std::vector<double>& errors) {
  return *std::max_element(errors.begin(), errors.end());
}

constexpr PagedKVFormat kFp16{KVDType::FP16, 0, 24};
constexpr PagedKVFormat kKivi{KVDType::INT4_KIVI, 32, 24};

}  // namespace

TEST(PagedForward, MatchesContiguousReferenceInPrefillAndDecode) {
  for (const Spec spec : {Spec{true, true, 128}, Spec{false, true, 64}, Spec{false, false, 64},
                          Spec{true, false, 16}, Spec{true, true, 64, false, true}}) {
    const std::string label = std::to_string(spec.experts) + (spec.grouped ? " gqa" : " mha") +
                              (spec.asym ? " asym" : " sym");
    SCOPED_TRACE(label);
    // The reference keeps the checkpoint's separate gate and up weights.
    const auto reference = make_model(spec, false), model = make_model(spec, true);
    EXPECT_FALSE(reference.uses_fused_moe());
    EXPECT_EQ(model.uses_fused_moe(), spec.experts != 16);

    kernels::CublasHandle cublas;
    TransformerModelWorkspace workspace;
    auto kv = ContiguousKVCache::from_model_config(reference.config(), kMaxLen, 1);
    Engine paged(model, kFp16, 1, 40);
    const void* arena = paged.workspace.layer_workspace.arena.base_ptr();
    ASSERT_TRUE(paged.manager.allocate(0));
    ModelTelemetry want_stats, got_stats;
    want_stats.reset(model.config());
    got_stats.reset(model.config());

    const Tokens ids = random_tokens(64, 7);
    for (int at = 0; at < int(ids.size());) {
      const int n = at == 0 ? 37 : at == 37 ? 5 : 1;
      const Tokens part(ids.begin() + at, ids.begin() + at + n);
      Halfs want;
      reference.forward_host_tokens(part.data(), 1, n, kv, cublas.get(), workspace, want, false,
                                    nullptr, &want_stats);
      const auto got = paged.run({{0, n}}, part, &got_stats);
      expect_w4a16_logits_parity(got, want, kVocab, label + " at " + std::to_string(at));
      at += n;
    }
    EXPECT_EQ(paged.workspace.layer_workspace.arena.base_ptr(), arena);
    for (int l = 0; l < model.num_layers(); ++l) {
      EXPECT_EQ(got_stats.layers[l].expert_counts, want_stats.layers[l].expert_counts);
      EXPECT_EQ(got_stats.layers[l].routed_tokens, want_stats.layers[l].routed_tokens);
      EXPECT_EQ(got_stats.layers[l].post_mlp_output.nonfinite_count, 0u);
    }
  }
}

TEST(PagedForward, FusingSeparateWeightsOnLoadEqualsAnInterleavedCheckpoint) {
  for (const bool asym : {true, false}) {
    const auto fused = make_model({true, asym, 64, false}, true);
    const auto stored = make_model({true, asym, 64, true}, false);
    ASSERT_TRUE(stored.uses_fused_moe());
    for (int l = 1; l < fused.num_layers(); ++l) {
      const auto& a = fused.layer(l).moe_weights().gate_up_proj;
      const auto& b = stored.layer(l).moe_weights().gate_up_proj;
      for (const auto part : {&StackedExpertWeights::weight, &StackedExpertWeights::scales,
                              &StackedExpertWeights::zeros}) {
        ASSERT_EQ((a.*part).size_bytes(), (b.*part).size_bytes());
        std::vector<unsigned char> x((a.*part).size_bytes()), y(x.size());
        (a.*part).copy_to_host(x.data(), x.size());
        (b.*part).copy_to_host(y.data(), y.size());
        EXPECT_EQ(x, y);
      }
      EXPECT_TRUE(fused.layer(l).moe_weights().gate_proj.empty());
    }
  }
}

namespace {

// Random batches of decodes and chunks in random row order. Sequences join late, fork mid-page,
// get preempted and replayed, and take over evicted slots. Rings and pages must follow them.
//
// Linear and MoE kernels round differently at different batch sizes. FP16 KV keeps that within the
// W4A16 bounds, but a quantizer can turn a last-bit change into a whole code step. Those formats
// are held to twice what changing the chunk size alone does to a single sequence.
void check_schedule(const TransformerModel& model, PagedKVFormat format, std::uint32_t seed) {
  constexpr int kSlots = 6, kMaxTokens = 48, kFork = 37;
  std::mt19937 rng(seed);
  std::vector<Tokens> streams;
  for (int i = 0; i < 8; ++i) streams.push_back(random_tokens(100 + 9 * i, seed + i));
  std::copy_n(streams[0].begin(), kFork, streams[5].begin());  // stream 5 forks off stream 0
  std::vector<Halfs> alone;
  double control = 0;
  for (const auto& ids : streams) {
    alone.push_back(run_alone(model, format, ids, 50));
    if (format.dtype != KVDType::FP16)
      control = std::max(control,
                         worst(token_errors(run_alone(model, format, ids, 0), alone.back())));
  }
  std::vector<double> errors;

  Engine e(model, format, kSlots, kMaxTokens);
  std::map<int, int> live;  // slot -> stream
  std::vector<int> waiting{7, 6, 4, 3, 2, 1};
  ASSERT_TRUE(e.manager.allocate(3));
  live[3] = 0;
  bool forked = false, preempted = false;
  int mixed = 0;
  for (int step = 0; !live.empty(); ++step) {
    if (!waiting.empty() && int(live.size()) < kSlots - !forked && step % 2) {
      int slot = kSlots - 1;
      while (e.manager.active(slot)) --slot;
      ASSERT_TRUE(e.manager.allocate(slot));
      live[slot] = waiting.back();
      waiting.pop_back();
    }
    if (!forked && e.manager.seq_len(3) == kFork) {
      int slot = 0;
      while (e.manager.active(slot)) ++slot;
      ASSERT_LT(slot, kSlots);
      e.pool.fork(3, slot, e.stream.get());
      live[slot] = 5;
      forked = true;
    }
    if (!preempted && step == 30) {
      e.manager.preempt(live.rbegin()->first);
      preempted = true;
    }

    std::vector<int> slots;
    for (const auto& [slot, stream] : live) slots.push_back(slot);
    std::shuffle(slots.begin(), slots.end(), rng);
    if (slots.size() > 1 && rng() % 3 == 0) slots.pop_back();
    std::vector<Row> rows;
    Tokens ids;
    int chunks = 0, decodes = 0;
    for (const int slot : slots) {
      const Tokens& stream = streams[live[slot]];
      const int at = e.manager.seq_len(slot);
      int limit = int(stream.size()) - at;
      if (slot == 3 && live[3] == 0 && !forked) limit = kFork - at;
      int n = rng() % 2 ? 1 : 1 + rng() % format.max_chunk;
      n = std::min({n, limit, kMaxTokens - int(ids.size())});
      if (n <= 0) continue;
      ++(n > 1 ? chunks : decodes);
      rows.push_back({slot, n});
      ids.insert(ids.end(), stream.begin() + at, stream.begin() + at + n);
    }
    if (rows.empty()) continue;
    mixed += chunks && decodes;
    const auto got = e.run(rows, ids);
    std::size_t token = 0;
    for (const Row row : rows) {
      const int stream = live[row.sequence], end = e.manager.seq_len(row.sequence);
      const auto want = alone[stream].begin() + std::ptrdiff_t(end - row.new_tokens) * kVocab;
      const Halfs a(got.begin() + token * kVocab, got.begin() + (token + row.new_tokens) * kVocab);
      const Halfs r(want, want + std::ptrdiff_t(row.new_tokens) * kVocab);
      if (format.dtype == KVDType::FP16)
        expect_w4a16_logits_parity(a, r, kVocab,
                                   "step " + std::to_string(step) + " stream " +
                                       std::to_string(stream) + " end " + std::to_string(end));
      const auto part = token_errors(a, r);
      errors.insert(errors.end(), part.begin(), part.end());
      token += row.new_tokens;
      if (end == int(streams[stream].size())) {
        e.manager.evict(row.sequence);
        live.erase(row.sequence);
      }
    }
    if (::testing::Test::HasFailure()) return;
  }
  if (format.dtype != KVDType::FP16) {
    EXPECT_LE(worst(errors), 2 * control);
    std::nth_element(errors.begin(), errors.begin() + errors.size() / 2, errors.end());
    EXPECT_LE(errors[errors.size() / 2], 3e-3);
  }
  EXPECT_TRUE(forked && preempted && waiting.empty());
  EXPECT_GT(mixed, 10);
  EXPECT_EQ(e.manager.num_free_blocks(), e.manager.config().num_blocks);
}

}  // namespace

TEST(PagedForward, RaggedScheduleMatchesSingleSequencesFp16) {
  check_schedule(make_model({true, true, 128}), kFp16, 11);
  check_schedule(make_model({false, true, 64}), kFp16, 12);
}

TEST(PagedForward, RaggedScheduleMatchesSingleSequencesKivi) {
  check_schedule(make_model({true, true, 128}), kKivi, 13);
  check_schedule(make_model({false, true, 64}), kKivi, 14);
}

TEST(PagedForward, RaggedScheduleMatchesSingleSequencesPerTokenFormats) {
  const auto model = make_model({true, true, 128});
  check_schedule(model, {KVDType::INT8, 0, 24}, 15);
  check_schedule(model, {KVDType::INT4, 32, 24}, 16);
}

// With the batch shape fixed, a row's logits must not change by a single bit when its neighbor,
// slot, blocks and position in the batch do, or when it starts out as a fork of that neighbor.
// Neighbors change to other tokens of the same expert group, because the MoE kernels pick GEMV or
// Tensor Cores by how many rows share an expert, and the two round differently.
TEST(PagedForward, RowsIgnoreNeighborsSlotsOrderAndForks) {
  constexpr int kFork = 37;
  const Tokens target = random_tokens(140, 1);
  for (const bool grouped : {true, false}) {
    const int experts = grouped ? 128 : 64;
    const auto model = make_model({grouped, true, experts});
    for (const auto format : {kFp16, kKivi, PagedKVFormat{KVDType::INT8, 16, 24},
                              PagedKVFormat{KVDType::INT4, 0, 24}}) {
      std::array<Halfs, 2> runs;
      for (const int variant : {0, 1}) {
        Engine e(model, format, 5, 48);
        int mine = variant ? 3 : 0, other = variant ? 1 : 2;
        ASSERT_TRUE(e.manager.allocate(mine) && e.manager.allocate(other));
        if (variant) {
          // The fork later lands in slot 4. Leave another sequence's ring and pages behind there.
          ASSERT_TRUE(e.manager.allocate(4));
          for (int i = 0; i < 4; ++i) (void)e.run({{other, 5}, {4, 20}}, random_tokens(25, 5 + i));
          e.manager.evict(4);
        }
        for (int at = 0, step = 0; at < int(target.size()); ++step) {
          const int until = at < kFork ? kFork : int(target.size());
          const int n = std::min(step % 3 ? 1 : 13, until - at), m = step % 2 ? 1 : 6;
          if (variant && at == kFork) {
            e.manager.evict(other);
            e.pool.fork(mine, other = 4, e.stream.get());
            std::swap(mine, other);
          }
          const Tokens mine_ids(target.begin() + at, target.begin() + at + n);
          Tokens other_ids = random_tokens(m, 100 + step);
          for (auto& id : other_ids) id = (id + variant * 3 * experts / 8) % kVocab;
          // The fork appends before its parent, so the shared page is copied for the fork.
          const bool last = variant && at < kFork;
          Tokens ids = last ? other_ids : mine_ids;
          const Tokens& tail = last ? mine_ids : other_ids;
          ids.insert(ids.end(), tail.begin(), tail.end());
          const auto out = last ? e.run({{other, m}, {mine, n}}, ids)
                                : e.run({{mine, n}, {other, m}}, ids);
          const auto begin = out.begin() + (last ? m * kVocab : 0);
          runs[variant].insert(runs[variant].end(), begin, begin + n * kVocab);
          at += n;
        }
      }
      EXPECT_TRUE(same_bits(runs[0], runs[1]))
          << (grouped ? "gqa" : "mha") << " format " << int(format.dtype) << " worst error "
          << worst(token_errors(runs[1], runs[0]));
    }
  }
}

// A fork copies K/V that the parent's last step may not have written yet. In FP16 a child that then
// detached the shared page would read stale but finite values, so the pool has to refuse.
TEST(PagedForward, ForksAndUploadsOnlyFollowCommittedSteps) {
  const auto model = make_model({true, true, 64});
  for (const auto format : {kFp16, kKivi}) {
    Engine e(model, format, 3, 40);
    const auto s = e.stream.get();
    ASSERT_TRUE(e.manager.allocate(0));
    (void)e.run({{0, 20}}, random_tokens(20, 1));

    const Tokens ids = random_tokens(3, 2);
    ASSERT_TRUE(e.pool.append(0, 3, s));
    EXPECT_THROW(e.pool.fork(0, 1, s), std::logic_error);
    ASSERT_TRUE(e.pool.try_upload(std::array{Row{0, 3}}, s, ids));
    EXPECT_THROW(e.pool.fork(0, 1, s), std::logic_error);
    EXPECT_FALSE(e.manager.active(1));  // a refused fork changes nothing
    auto context = AttentionContext::from_paged_kv(e.pool);
    (void)model.forward_logits(ForwardBatch::from_paged(e.pool), context, e.cublas.get(), e.workspace,
                               true, nullptr, s);
    e.pool.fork(0, 1, s);  // enqueued is enough, nothing has waited for the device
    const auto both = e.run({{0, 1}, {1, 1}}, {5, 5});
    EXPECT_TRUE(same_bits(Halfs(both.begin(), both.begin() + kVocab),
                          Halfs(both.begin() + kVocab, both.end())));

    // Growing twice before a step is fine, as long as the step covers both.
    ASSERT_TRUE(e.pool.append(0, 2, s) && e.pool.append(0, 2, s));
    EXPECT_THROW((void)e.pool.try_upload(std::array{Row{0, 2}}, s, random_tokens(2, 3)),
                 std::logic_error);
    EXPECT_TRUE(e.pool.try_upload(std::array{Row{0, 4}}, s, random_tokens(4, 3)));
    // A failed step leaves tokens without K/V. Only a replay recovers the slot.
    EXPECT_THROW((void)e.run({{0, 1}}, {5}), std::logic_error);
    e.manager.preempt(0);
    const auto replay = e.run({{0, 20}}, random_tokens(20, 1));
    e.pool.fork(0, 2, s);
    EXPECT_EQ(e.manager.seq_len(2), 20);
    EXPECT_LT(worst(token_errors(replay, replay)), 1e-9);  // finite
  }
}

TEST(PagedForward, LastTokenLogitsFollowRaggedRowEnds) {
  for (const bool packed_head : {false, true}) {
    const auto model = make_model({true, true, 64, false, packed_head});
    Engine all(model, kFp16, 4, 48), last(model, kFp16, 4, 48);
    for (int s = 0; s < 4; ++s) ASSERT_TRUE(all.manager.allocate(s) && last.manager.allocate(s));
    for (int step = 0; step < 6; ++step) {
      const std::vector<Row> rows{{2, 1 + step}, {0, 1}, {3, 17}, {1, step % 2 ? 1 : 9}};
      int total = 0;
      for (const Row r : rows) total += r.new_tokens;
      const Tokens ids = random_tokens(total, 40 + step);
      const auto every = all.run(rows, ids);
      Halfs want;
      int end = 0;
      for (const Row r : rows) {
        end += r.new_tokens;
        want.insert(want.end(), every.begin() + (end - 1) * kVocab, every.begin() + end * kVocab);
      }
      expect_w4a16_logits_parity(last.run(rows, ids, nullptr, true), want, kVocab,
                                 "last tokens at step " + std::to_string(step));
    }
  }
}

TEST(PagedForward, SameBatchRepeatsBitForBit) {
  const auto model = make_model({true, true, 64});
  for (const auto format : {kFp16, kKivi}) {
    std::array<Halfs, 2> runs;
    for (auto& out : runs) {
      Engine e(model, format, 3, 40);
      for (int s = 0; s < 3; ++s) ASSERT_TRUE(e.manager.allocate(s));
      for (int step = 0; step < 4; ++step) {
        const auto part = e.run({{2, 1}, {0, 23}, {1, 9}}, random_tokens(33, step));
        out.insert(out.end(), part.begin(), part.end());
      }
    }
    EXPECT_TRUE(same_bits(runs[0], runs[1]));
  }
}

TEST(PagedForward, RejectsMismatchedPoolsBatchesAndMissingScratch) {
  const auto model = make_model({true, true, 64});
  const int layers = model.num_layers();
  PagedKVCacheManager manager({24, 2, kMaxLen});
  EXPECT_THROW(PagedKVPool(manager, layers, 1, 8, {KVDType::INT4_KIVI, 24, 8}),
               std::invalid_argument);
  EXPECT_THROW(PagedKVPool(manager, layers, 1, 8, {KVDType::FP16, 16, 8}), std::invalid_argument);

  Engine e(model, kKivi, 2, 40, 4);
  ASSERT_TRUE(e.manager.allocate(0) && e.manager.allocate(1));
  EXPECT_THROW((void)e.pool.layer(0), std::logic_error);
  EXPECT_THROW((void)ForwardBatch::from_paged(e.pool), std::runtime_error);
  EXPECT_THROW(e.run({{0, 25}}, random_tokens(25, 1)), std::invalid_argument);  // over max_chunk
  e.manager.preempt(0);
  EXPECT_THROW(e.run({{0, 2}}, random_tokens(3, 1)), std::invalid_argument);
  e.manager.preempt(0);
  EXPECT_THROW(e.run({{0, 1}}, {kVocab}), std::runtime_error);
  EXPECT_THROW(e.run({{0, 24}, {1, 0}}, random_tokens(24, 1)), std::runtime_error);  // empty row
  EXPECT_THROW(e.run({{1, 24}, {0, 16}}, random_tokens(40, 1)), std::runtime_error);  // no blocks

  e.manager.preempt(0);
  e.manager.preempt(1);
  e.stream.synchronize();
  ASSERT_TRUE(e.pool.append(0, 1, nullptr));
  ASSERT_TRUE(e.pool.try_upload(std::array{Row{0, 1}}, nullptr, Tokens{3}));
  auto batch = ForwardBatch::from_paged(e.pool);
  auto context = AttentionContext::from_paged_kv(e.pool);
  TransformerModelWorkspace unreserved;
  EXPECT_THROW(model.forward_logits(batch, context, e.cublas.get(), unreserved),
               std::runtime_error);
  batch.total_tokens = 2;
  EXPECT_THROW(model.forward_logits(batch, context, e.cublas.get(), e.workspace),
               std::runtime_error);
  PagedKVPool other(e.manager, layers + 1, 1, 8);
  ASSERT_TRUE(other.try_upload(std::array{Row{0, 1}}, nullptr, Tokens{3}));
  context = AttentionContext::from_paged_kv(other);
  EXPECT_THROW(model.forward_logits(ForwardBatch::from_paged(other), context, e.cublas.get(),
                                    e.workspace),
               std::runtime_error);
}

}  // namespace baryte::testing
