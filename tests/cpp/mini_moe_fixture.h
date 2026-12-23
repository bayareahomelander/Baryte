#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "checkpoint_fixture.h"
#include "runtime/model/transformer_model.h"

// Tiny random W4A16 OLMoE- and Qwen3-style models with a wide routing margin, shared by the paged
// runtime and scheduler test suites.
namespace baryte::testing {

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
  bool tied = false;         // lm_head shares the embeddings
  int nan_token = -1;        // embedded as NaN, so it breaks whatever sequence it appears in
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

inline QuantPack interleave(const QuantPack& gate, const QuantPack& up) {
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

inline void write_checkpoint(const std::filesystem::path& dir, const Spec& spec) {
  const int heads = spec.grouped ? 8 : 2, kv_heads = spec.grouped ? 1 : 2;
  const int layers = spec.grouped ? 3 : 2;
  std::ostringstream cfg;
  cfg << "{\"model_type\":\"" << (spec.grouped ? "qwen3_moe" : "olmoe") << "\",\"vocab_size\":"
      << kVocab << ",\"hidden_size\":" << kHidden << ",\"num_hidden_layers\":" << layers
      << ",\"num_attention_heads\":" << heads << ",\"num_key_value_heads\":" << kv_heads
      << ",\"num_experts\":" << spec.experts << ",\"num_experts_per_tok\":8"
      << ",\"rope_theta\":10000.0,\"max_position_embeddings\":" << kMaxLen
      << ",\"tie_word_embeddings\":" << (spec.tied ? "true" : "false")
      << ",\"eos_token_id\":0,\"rms_norm_eps\":1e-6";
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
  const auto clustered = [&](const std::string& name, int rows, auto group, float pull, float noise,
                             int nan_row = -1) {
    Halfs data = make_random_halfs(rows * kHidden, seed++, -noise, noise);
    for (int i = 0; i < rows * kHidden; ++i) {
      const float c = __half2float(centroids[group(i / kHidden) * kHidden + i % kHidden]);
      data[i] = __float2half(__half2float(data[i]) + (c < 0 ? -pull : pull));
    }
    if (nan_row >= 0)
      std::fill_n(data.begin() + nan_row * kHidden, kHidden,
                  __float2half(std::numeric_limits<float>::quiet_NaN()));
    sb.add_f16(name, {rows, kHidden}, data);
  };
  clustered("model.embed_tokens.weight", kVocab, [&](int v) { return v % groups; }, 0.6f, 0.3f,
            spec.nan_token);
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
  else if (!spec.tied) f16("lm_head.weight", {kVocab, kHidden}, -0.3f, 0.3f);
  sb.write_to(dir / "model.safetensors");
}

inline TransformerModel make_model(const Spec& spec, bool fuse_gate_up = true) {
  TempDirGuard dir("baryte_paged_forward");
  write_checkpoint(dir.path(), spec);
  return TransformerModel::load_from_dir(dir.path(), nullptr, fuse_gate_up);
}

inline Tokens random_tokens(int count, std::uint32_t seed) {
  std::mt19937 rng(seed);
  Tokens out(count);
  for (auto& t : out) t = rng() % kVocab;
  return out;
}

// Relative RMSE of the logits of each token.
inline std::vector<double> token_errors(const Halfs& actual, const Halfs& reference) {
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

inline double worst(const std::vector<double>& errors) {
  return *std::max_element(errors.begin(), errors.end());
}

// The token with the rank-th largest logit, lower IDs first among equals.
inline std::int64_t ranked(const __half* logits, int rank) {
  std::vector<int> order(kVocab);
  for (int i = 0; i < kVocab; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return __half2float(logits[a]) > __half2float(logits[b]);
  });
  return order[rank];
}

constexpr PagedKVFormat kFp16{KVDType::FP16, 0, 24};
constexpr PagedKVFormat kKivi{KVDType::INT4_KIVI, 32, 24};

}  // namespace baryte::testing
