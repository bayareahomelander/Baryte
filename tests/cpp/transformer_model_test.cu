#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/w4a16/w4a16_layout.h"
#include "runtime/kv_cache/contiguous_kv_cache.h"
#include "runtime/loader/model_config.h"
#include "runtime/loader/safetensors.h"
#include "runtime/loader/w4a16_loader.h"
#include "runtime/model/sampler.h"
#include "runtime/model/telemetry.h"
#include "runtime/model/transformer_model.h"
#include "runtime/model/weights.h"

namespace {

std::atomic<std::uint64_t> g_temp_dir_seq{0};

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::string& prefix) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::uint64_t seq = g_temp_dir_seq.fetch_add(1, std::memory_order_relaxed);
    path_ = std::filesystem::temp_directory_path() /
            (prefix + "_" + std::to_string(stamp) + "_" + std::to_string(seq));
    std::filesystem::create_directories(path_);
  }

  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
};

std::uint16_t float_to_bf16_bits(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const std::uint32_t lsb = (bits >> 16u) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(bits >> 16u);
}

std::vector<__half> make_random_halfs(std::size_t count, std::uint32_t seed, float low, float high) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<__half> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = __float2half(dist(rng));
  }
  return out;
}

std::vector<std::uint16_t> make_random_bf16(std::size_t count, std::uint32_t seed, float low,
                                            float high) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<std::uint16_t> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = float_to_bf16_bits(dist(rng));
  }
  return out;
}

class SafetensorsBuilder {
 public:
  void set_metadata(std::string key, std::string value) {
    metadata_.emplace_back(std::move(key), std::move(value));
  }

  void add_f16(const std::string& name, std::vector<std::int64_t> shape,
               const std::vector<__half>& data) {
    add_raw(name, "F16", std::move(shape), reinterpret_cast<const std::uint8_t*>(data.data()),
            data.size() * sizeof(__half));
  }

  void add_bf16(const std::string& name, std::vector<std::int64_t> shape,
                const std::vector<std::uint16_t>& data) {
    add_raw(name, "BF16", std::move(shape), reinterpret_cast<const std::uint8_t*>(data.data()),
            data.size() * sizeof(std::uint16_t));
  }

  void add_u32_as_i32(const std::string& name, std::vector<std::int64_t> shape,
                      const std::vector<std::uint32_t>& data) {
    add_raw(name, "I32", std::move(shape), reinterpret_cast<const std::uint8_t*>(data.data()),
            data.size() * sizeof(std::uint32_t));
  }

  void write_to(const std::filesystem::path& path) const {
    std::ostringstream hdr;
    hdr << "{";
    bool first_entry = true;
    if (!metadata_.empty()) {
      hdr << "\"__metadata__\":{";
      for (std::size_t i = 0; i < metadata_.size(); ++i) {
        if (i > 0) {
          hdr << ",";
        }
        hdr << "\"" << metadata_[i].first << "\":\"" << metadata_[i].second << "\"";
      }
      hdr << "}";
      first_entry = false;
    }
    for (std::size_t i = 0; i < entries_.size(); ++i) {
      const auto& e = entries_[i];
      if (!first_entry) {
        hdr << ",";
      }
      first_entry = false;
      hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
      for (std::size_t d = 0; d < e.shape.size(); ++d) {
        if (d > 0) {
          hdr << ",";
        }
        hdr << e.shape[d];
      }
      hdr << "],\"data_offsets\":[" << e.begin << "," << e.end << "]}";
    }
    hdr << "}";

    const std::string hdr_str = hdr.str();
    const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(static_cast<bool>(ofs));
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    ofs.write(reinterpret_cast<const char*>(payload_.data()),
              static_cast<std::streamsize>(payload_.size()));
    ASSERT_TRUE(static_cast<bool>(ofs));
  }

 private:
  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::uint64_t begin{0};
    std::uint64_t end{0};
  };

  void add_raw(const std::string& name, const std::string& dtype, std::vector<std::int64_t> shape,
               const std::uint8_t* ptr, std::size_t nbytes) {
    const std::uint64_t begin = static_cast<std::uint64_t>(payload_.size());
    payload_.insert(payload_.end(), ptr, ptr + nbytes);
    const std::uint64_t end = static_cast<std::uint64_t>(payload_.size());
    entries_.push_back(Entry{name, dtype, std::move(shape), begin, end});
  }

  std::vector<std::pair<std::string, std::string>> metadata_;
  std::vector<Entry> entries_;
  std::vector<std::uint8_t> payload_;
};

void write_tiny_olmoe_checkpoint(const std::filesystem::path& dir, bool tied_embeddings,
                                 bool bf16_weights, std::uint32_t seed) {
  constexpr int kVocab = 64;
  constexpr int kHidden = 32;
  constexpr int kInter = 24;
  constexpr int kHeads = 2;
  constexpr int kLayers = 2;
  constexpr int kExperts = 4;
  constexpr int kTopK = 2;

  std::ostringstream cfg;
  cfg << "{\n"
      << "  \"model_type\": \"olmoe\",\n"
      << "  \"vocab_size\": " << kVocab << ",\n"
      << "  \"hidden_size\": " << kHidden << ",\n"
      << "  \"intermediate_size\": " << kInter << ",\n"
      << "  \"num_hidden_layers\": " << kLayers << ",\n"
      << "  \"num_attention_heads\": " << kHeads << ",\n"
      << "  \"num_key_value_heads\": " << kHeads << ",\n"
      << "  \"num_experts\": " << kExperts << ",\n"
      << "  \"num_experts_per_tok\": " << kTopK << ",\n"
      << "  \"norm_topk_prob\": false,\n"
      << "  \"rms_norm_eps\": 1e-5,\n"
      << "  \"rope_theta\": 10000.0,\n"
      << "  \"max_position_embeddings\": 64,\n"
      << "  \"tie_word_embeddings\": " << (tied_embeddings ? "true" : "false") << ",\n"
      << "  \"eos_token_id\": 0\n"
      << "}\n";

  {
    std::ofstream ofs(dir / "config.json", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(static_cast<bool>(ofs));
    ofs << cfg.str();
  }

  SafetensorsBuilder builder;
  std::uint32_t s = seed;
  auto add_tensor = [&](const std::string& name, std::vector<std::int64_t> shape, float low,
                        float high) {
    std::size_t elems = 1;
    for (const std::int64_t d : shape) {
      elems *= static_cast<std::size_t>(d);
    }
    if (bf16_weights) {
      builder.add_bf16(name, std::move(shape), make_random_bf16(elems, s++, low, high));
    } else {
      builder.add_f16(name, std::move(shape), make_random_halfs(elems, s++, low, high));
    }
  };

  add_tensor("model.embed_tokens.weight", {kVocab, kHidden}, -0.1f, 0.1f);
  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    add_tensor(p + "input_layernorm.weight", {kHidden}, 0.95f, 1.05f);
    add_tensor(p + "post_attention_layernorm.weight", {kHidden}, 0.95f, 1.05f);
    add_tensor(p + "self_attn.q_proj.weight", {kHidden, kHidden}, -0.05f, 0.05f);
    add_tensor(p + "self_attn.k_proj.weight", {kHidden, kHidden}, -0.05f, 0.05f);
    add_tensor(p + "self_attn.v_proj.weight", {kHidden, kHidden}, -0.05f, 0.05f);
    add_tensor(p + "self_attn.o_proj.weight", {kHidden, kHidden}, -0.05f, 0.05f);
    add_tensor(p + "self_attn.q_norm.weight", {kHidden}, 0.95f, 1.05f);
    add_tensor(p + "self_attn.k_norm.weight", {kHidden}, 0.95f, 1.05f);
    add_tensor(p + "mlp.gate.weight", {kExperts, kHidden}, -0.05f, 0.05f);
    for (int e = 0; e < kExperts; ++e) {
      const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
      add_tensor(ep + "gate_proj.weight", {kInter, kHidden}, -0.05f, 0.05f);
      add_tensor(ep + "up_proj.weight", {kInter, kHidden}, -0.05f, 0.05f);
      add_tensor(ep + "down_proj.weight", {kHidden, kInter}, -0.05f, 0.05f);
    }
  }
  add_tensor("model.norm.weight", {kHidden}, 0.95f, 1.05f);
  if (!tied_embeddings) {
    add_tensor("lm_head.weight", {kVocab, kHidden}, -0.1f, 0.1f);
  }

  builder.write_to(dir / "model.safetensors");
}

}  // namespace

TEST(SamplerTest, GreedyTieBreakingAndTop2Margin) {
  const std::vector<float> logits = {1.0f, 3.5f, 3.5f, 2.0f};
  baryte::Sampler sampler({/*temperature=*/0.0f, /*top_k=*/0, /*top_p=*/1.0f, /*seed=*/0});
  const baryte::SampleResult res = sampler.sample_f32(logits.data(), 4);

  EXPECT_EQ(res.token_id, 1);
  EXPECT_EQ(res.top2.top1_id, 1);
  EXPECT_FLOAT_EQ(res.top2.top1_logit, 3.5f);
  EXPECT_EQ(res.top2.top2_id, 2);
  EXPECT_FLOAT_EQ(res.top2.top2_logit, 3.5f);
  EXPECT_FLOAT_EQ(res.top2.margin, 0.0f);

  const std::vector<float> clear_winner = {-2.0f, 4.25f, 1.75f, -5.0f};
  const baryte::SampleResult res2 = sampler.sample_f32(clear_winner.data(), 4);
  EXPECT_EQ(res2.token_id, 1);
  EXPECT_EQ(res2.top2.top2_id, 2);
  EXPECT_NEAR(res2.top2.margin, 2.5f, 1e-6f);
}

TEST(SamplerTest, RejectsNaNPosInfAndAllNegInf) {
  baryte::Sampler sampler;
  const std::vector<float> with_nan = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
  EXPECT_THROW(static_cast<void>(sampler.sample_f32(with_nan.data(), 3)), std::runtime_error);

  const std::vector<float> with_pos_inf = {1.0f, std::numeric_limits<float>::infinity(), 2.0f};
  EXPECT_THROW(static_cast<void>(sampler.sample_f32(with_pos_inf.data(), 3)), std::runtime_error);

  const std::vector<float> all_neg_inf = {-std::numeric_limits<float>::infinity(),
                                          -std::numeric_limits<float>::infinity()};
  EXPECT_THROW(static_cast<void>(sampler.sample_f32(all_neg_inf.data(), 2)), std::runtime_error);

  // Valid -Inf masking alongside finite logits must succeed.
  const std::vector<float> masked = {-std::numeric_limits<float>::infinity(), -3.0f,
                                     -std::numeric_limits<float>::infinity()};
  const baryte::SampleResult res = sampler.sample_f32(masked.data(), 3);
  EXPECT_EQ(res.token_id, 1);
  EXPECT_TRUE(std::isinf(res.top2.margin) && res.top2.margin > 0.0f);
}

TEST(SamplerTest, SeededTopKAndTopPDeterminismAndSupport) {
  const std::vector<float> logits = {0.1f, 3.0f, 2.8f, 0.2f, -4.0f, 2.6f};

  baryte::SamplingParams params{};
  params.temperature = 0.8f;
  params.top_k = 2;  // Only tokens 1 (3.0) and 2 (2.8) are eligible.
  params.top_p = 1.0f;
  params.seed = 12345;

  baryte::Sampler s1(params);
  baryte::Sampler s2(params);
  std::set<std::int32_t> observed;
  for (int i = 0; i < 64; ++i) {
    const auto r1 = s1.sample_f32(logits.data(), static_cast<int>(logits.size()));
    const auto r2 = s2.sample_f32(logits.data(), static_cast<int>(logits.size()));
    EXPECT_EQ(r1.token_id, r2.token_id);
    EXPECT_TRUE(r1.token_id == 1 || r1.token_id == 2);
    observed.insert(r1.token_id);
  }
  EXPECT_EQ(observed.size(), 2u);

  // Tiny top_p keeps only the top-1 nucleus token.
  baryte::SamplingParams tight_p{1.0f, 0, 0.01f, 99};
  baryte::Sampler s_p(tight_p);
  for (int i = 0; i < 16; ++i) {
    EXPECT_EQ(s_p.sample_f32(logits.data(), static_cast<int>(logits.size())).token_id, 1);
  }

  // Extremely small positive temperature must not overflow to NaN/Inf.
  baryte::SamplingParams tiny_t{1e-12f, 0, 1.0f, 7};
  baryte::Sampler s_t(tiny_t);
  EXPECT_EQ(s_t.sample_f32(logits.data(), static_cast<int>(logits.size())).token_id, 1);
}

TEST(TelemetryTest, ActivationStatsMatchCpuReference) {
  const std::vector<__half> h_data = {
      __float2half(-3.0f), __float2half(4.0f), __float2half(0.5f), __float2half(-1.5f),
      __float2half(2.0f),
  };
  baryte::DeviceBuffer d_buf(h_data.size() * sizeof(__half));
  d_buf.copy_from_host(h_data.data(), h_data.size() * sizeof(__half));

  baryte::DeviceBuffer scratch;
  baryte::ActivationStats stats{};
  baryte::CudaStream stream;
  baryte::accumulate_activation_stats_f16(d_buf.data_as<__half>(),
                                          static_cast<std::int64_t>(h_data.size()), stats, scratch,
                                          stream.get());

  const double expected_sum_sq = 9.0 + 16.0 + 0.25 + 2.25 + 4.0;
  EXPECT_EQ(stats.total_elements, 5u);
  EXPECT_EQ(stats.nonfinite_count, 0u);
  EXPECT_FLOAT_EQ(stats.max_abs, 4.0f);
  EXPECT_NEAR(stats.rms(), std::sqrt(expected_sum_sq / 5.0), 1e-5);
}

TEST(TransformerModelTest, TiedVsUntiedEmbeddingsAndLastTokenConsistency) {
  TempDirGuard tied_dir("baryte_tied_model");
  TempDirGuard untied_dir("baryte_untied_model");
  write_tiny_olmoe_checkpoint(tied_dir.path(), /*tied_embeddings=*/true, /*bf16_weights=*/false,
                              100);
  write_tiny_olmoe_checkpoint(untied_dir.path(), /*tied_embeddings=*/false, /*bf16_weights=*/true,
                              200);

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;

  const baryte::TransformerModel tied_model =
      baryte::TransformerModel::load_from_dir(tied_dir.path(), stream.get());
  EXPECT_TRUE(tied_model.tied_word_embeddings());
  EXPECT_EQ(tied_model.lm_head_weight(), tied_model.embed_tokens_weight());

  const baryte::TransformerModel untied_model =
      baryte::TransformerModel::load_from_dir(untied_dir.path(), stream.get());
  EXPECT_FALSE(untied_model.tied_word_embeddings());
  EXPECT_NE(untied_model.lm_head_weight(), untied_model.embed_tokens_weight());
  // Untied model has one extra [64, 32] FP16 matrix = 4096 bytes.
  EXPECT_EQ(untied_model.weight_bytes(),
            tied_model.weight_bytes() + static_cast<std::size_t>(64 * 32) * sizeof(__half));

  // Verify `last_token_only=true` matches the final slice of `last_token_only=false`, and check
  // telemetry routing totals + OOB token rejection.
  const std::vector<std::int64_t> prompt = {1, 7, 13, 29, 3};
  baryte::TransformerModelWorkspace ws;

  baryte::ContiguousKVCache kv_full =
      baryte::ContiguousKVCache::from_model_config(untied_model.config(), 16, 1);
  std::vector<__half> logits_full;
  untied_model.forward_host_tokens(prompt.data(), 1, static_cast<std::int64_t>(prompt.size()),
                                   kv_full, cublas.get(), ws, logits_full,
                                   /*last_token_only=*/false, stream.get());

  baryte::ContiguousKVCache kv_last =
      baryte::ContiguousKVCache::from_model_config(untied_model.config(), 16, 1);
  baryte::ModelTelemetry telem;
  telem.reset(untied_model.config());
  std::vector<__half> logits_last;
  untied_model.forward_host_tokens(prompt.data(), 1, static_cast<std::int64_t>(prompt.size()),
                                   kv_last, cublas.get(), ws, logits_last,
                                   /*last_token_only=*/true, stream.get(), &telem);

  const std::size_t vocab = static_cast<std::size_t>(untied_model.config().vocab_size);
  ASSERT_EQ(logits_full.size(), prompt.size() * vocab);
  ASSERT_EQ(logits_last.size(), vocab);
  const std::size_t last_off = (prompt.size() - 1) * vocab;
  for (std::size_t v = 0; v < vocab; ++v) {
    EXPECT_NEAR(__half2float(logits_last[v]), __half2float(logits_full[last_off + v]), 1e-3f);
  }

  // Telemetry invariants: 5 tokens * top_k(2) = 10 assignments per MoE layer.
  EXPECT_EQ(telem.embed_out.nonfinite_count, 0u);
  EXPECT_GT(telem.embed_out.max_abs, 0.0f);
  EXPECT_EQ(telem.logits.total_elements, vocab);
  ASSERT_EQ(telem.layers.size(), 2u);
  for (const auto& lt : telem.layers) {
    EXPECT_TRUE(lt.is_moe);
    EXPECT_EQ(lt.routed_tokens, prompt.size());
    EXPECT_EQ(lt.total_assignments(), prompt.size() * 2u);
    EXPECT_GE(lt.busy_experts(), 1u);
    EXPECT_LE(lt.busy_experts(), 4u);
    EXPECT_EQ(lt.post_mlp_output.nonfinite_count, 0u);
  }

  // Out-of-bounds token ID must throw loudly.
  const std::vector<std::int64_t> bad_prompt = {1, 64};
  EXPECT_THROW(untied_model.forward_host_tokens(bad_prompt.data(), 1, 2, kv_last, cublas.get(), ws,
                                                logits_last, true, stream.get()),
               std::runtime_error);

  // Verify shared RopeCache and WorkspaceArena VRAM reduction at the model level.
  EXPECT_FALSE(untied_model.rope_cache().empty());
  EXPECT_EQ(untied_model.rope_cache().max_seq_len(), untied_model.config().max_position_embeddings);
  EXPECT_EQ(untied_model.rope_cache().rotary_dim(), untied_model.config().head_dim);
  EXPECT_EQ(untied_model.rope_cache_bytes(),
            static_cast<std::size_t>(untied_model.config().max_position_embeddings) *
                static_cast<std::size_t>(untied_model.config().head_dim) * sizeof(float));

  baryte::TransformerModelWorkspace sized_ws;
  sized_ws.ensure_capacity(untied_model.config(), /*max_batch=*/2, /*max_tokens=*/32,
                           /*max_logit_rows=*/2);
  const std::size_t model_arena_bytes = sized_ws.workspace_bytes();
  const std::size_t model_disjoint_bytes = baryte::TransformerModelWorkspace::disjoint_equivalent_bytes(
      untied_model.config(), /*max_batch=*/2, /*max_tokens=*/32, /*max_logit_rows=*/2);
  EXPECT_LT(model_arena_bytes, model_disjoint_bytes);
  EXPECT_EQ(sized_ws.layer_workspace.moe_workspace.device_bytes(), 0u);
}

namespace {

std::uint16_t f16_bits(__half h) noexcept {
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

void write_text_file(const std::filesystem::path& path, const std::string& text) {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(static_cast<bool>(ofs));
  ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
  ASSERT_TRUE(static_cast<bool>(ofs));
}

struct QuantPack {
  std::int64_t out_features{0};
  std::int64_t in_features{0};
  std::vector<std::uint8_t> q_nk;
  std::vector<__half> scales_ng;
  std::vector<std::uint8_t> zeros_ng;
  std::vector<std::uint32_t> qweight;
  std::vector<__half> scales;
  std::vector<std::uint32_t> qzeros;
  std::vector<__half> dequant_f16;
};

QuantPack make_quant_pack(std::int64_t out_features, std::int64_t in_features,
                          bool has_zero_point, std::uint32_t seed, float scale_low = 0.004f,
                          float scale_high = 0.012f) {
  const auto shape = baryte::kernels::compute_w4a16_packed_shape(
      out_features, in_features, baryte::kernels::kW4A16GroupSize);
  QuantPack pack;
  pack.out_features = out_features;
  pack.in_features = in_features;

  const std::size_t nk = static_cast<std::size_t>(out_features * in_features);
  const std::size_t ng = static_cast<std::size_t>(out_features * shape.num_groups);
  pack.q_nk.resize(nk);
  pack.scales_ng.resize(ng);
  if (has_zero_point) {
    pack.zeros_ng.resize(ng);
  }

  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> q_dist(0, 15);
  std::uniform_int_distribution<int> z_dist(4, 11);
  std::uniform_real_distribution<float> s_dist(scale_low, scale_high);

  for (std::size_t i = 0; i < nk; ++i) {
    pack.q_nk[i] = static_cast<std::uint8_t>(q_dist(rng));
  }
  for (std::size_t i = 0; i < ng; ++i) {
    pack.scales_ng[i] = __float2half_rn(s_dist(rng));
    if (has_zero_point) {
      pack.zeros_ng[i] = static_cast<std::uint8_t>(z_dist(rng));
    }
  }

  pack.qweight.resize(static_cast<std::size_t>(shape.qweight_words));
  pack.scales.resize(static_cast<std::size_t>(shape.scales_elems));
  if (has_zero_point) {
    pack.qzeros.resize(static_cast<std::size_t>(shape.zeros_words));
  }

  baryte::kernels::pack_w4a16_cpu(
      pack.q_nk.data(), pack.scales_ng.data(), has_zero_point ? pack.zeros_ng.data() : nullptr,
      out_features, in_features, baryte::kernels::kW4A16GroupSize, has_zero_point,
      pack.qweight.data(), pack.scales.data(), has_zero_point ? pack.qzeros.data() : nullptr);

  pack.dequant_f16.resize(nk);
  baryte::kernels::unpack_w4a16_cpu(
      pack.qweight.data(), pack.scales.data(), has_zero_point ? pack.qzeros.data() : nullptr,
      out_features, in_features, baryte::kernels::kW4A16GroupSize, has_zero_point, nullptr, nullptr,
      nullptr, pack.dequant_f16.data());
  return pack;
}

void emit_packed_linear(SafetensorsBuilder& sb, const std::string& prefix, const QuantPack& pack,
                        bool has_zero_point, bool keep_fp16) {
  if (keep_fp16) {
    sb.add_f16(prefix + ".weight", {pack.out_features, pack.in_features}, pack.dequant_f16);
    return;
  }
  const auto shape = baryte::kernels::compute_w4a16_packed_shape(
      pack.out_features, pack.in_features, baryte::kernels::kW4A16GroupSize);
  sb.add_u32_as_i32(prefix + ".qweight",
                    {shape.num_n_tiles, shape.num_k_tiles, baryte::kernels::kW4A16WordsPerTile},
                    pack.qweight);
  sb.add_f16(prefix + ".scales",
             {shape.num_n_tiles, shape.num_groups, baryte::kernels::kW4A16ScalesPerTile},
             pack.scales);
  if (has_zero_point) {
    sb.add_u32_as_i32(
        prefix + ".qzeros",
        {shape.num_n_tiles, shape.num_groups, baryte::kernels::kW4A16ZeroWordsPerTile},
        pack.qzeros);
  }
}

void write_matched_mixed_qwen3_checkpoints(const std::filesystem::path& w4_dir,
                                           const std::filesystem::path& fp16_dir,
                                           baryte::WeightFormat weight_format,
                                           bool interleaved_gate_up, bool tied_embeddings,
                                           bool quantize_lm_head, std::uint32_t seed_base) {
  constexpr int kVocab = 128;
  constexpr int kHidden = 128;
  constexpr int kInter = 256;
  constexpr int kMoeInter = 64;
  constexpr int kHeads = 4;
  constexpr int kKvHeads = 2;
  constexpr int kHeadDim = 64;
  constexpr int kLayers = 2;
  constexpr int kExperts = 4;
  constexpr int kTopK = 2;

  std::ostringstream cfg_ss;
  cfg_ss << "{\n"
         << "  \"model_type\": \"qwen3_moe\",\n"
         << "  \"vocab_size\": " << kVocab << ",\n"
         << "  \"hidden_size\": " << kHidden << ",\n"
         << "  \"intermediate_size\": " << kInter << ",\n"
         << "  \"moe_intermediate_size\": " << kMoeInter << ",\n"
         << "  \"num_hidden_layers\": " << kLayers << ",\n"
         << "  \"num_attention_heads\": " << kHeads << ",\n"
         << "  \"num_key_value_heads\": " << kKvHeads << ",\n"
         << "  \"head_dim\": " << kHeadDim << ",\n"
         << "  \"num_experts\": " << kExperts << ",\n"
         << "  \"num_experts_per_tok\": " << kTopK << ",\n"
         << "  \"mlp_only_layers\": [0],\n"
         << "  \"norm_topk_prob\": true,\n"
         << "  \"rms_norm_eps\": 1e-6,\n"
         << "  \"rope_theta\": 1000000.0,\n"
         << "  \"max_position_embeddings\": 64,\n"
         << "  \"tie_word_embeddings\": " << (tied_embeddings ? "true" : "false") << ",\n"
         << "  \"eos_token_id\": 0\n"
         << "}\n";

  write_text_file(w4_dir / "config.json", cfg_ss.str());
  write_text_file(fp16_dir / "config.json", cfg_ss.str());

  const bool has_zp = (weight_format == baryte::WeightFormat::W4A16_ASYM);
  const std::string method_str = has_zp ? "w4a16_asym" : "w4a16_sym";

  std::ostringstream q_ss;
  q_ss << "{\n"
       << "  \"format\": \"baryte_w4a16_v1\",\n"
       << "  \"quant_method\": \"" << method_str << "\",\n"
       << "  \"source_format\": \"rtn\",\n"
       << "  \"bits\": 4,\n"
       << "  \"group_size\": 128,\n"
       << "  \"has_zero_point\": " << (has_zp ? "true" : "false") << ",\n"
       << "  \"desc_act\": false,\n"
       << "  \"tile_k\": 16,\n"
       << "  \"tile_n\": 64,\n"
       << "  \"fused_qkv\": true,\n"
       << "  \"stacked_experts\": true,\n"
       << "  \"interleaved_gate_up\": " << (interleaved_gate_up ? "true" : "false") << ",\n"
       << "  \"gate_up_interleave_block\": 8,\n"
       << "  \"fp16_modules\": [\"embed_tokens\", \"router\""
       << (quantize_lm_head ? "" : ", \"lm_head\"") << "]\n"
       << "}\n";
  write_text_file(w4_dir / "baryte_quant.json", q_ss.str());

  SafetensorsBuilder sb_w4;
  sb_w4.set_metadata("baryte_format", "baryte_w4a16_v1");
  sb_w4.set_metadata("baryte_quant_method", method_str);
  SafetensorsBuilder sb_f16;

  auto add_both_f16 = [&](const std::string& name, std::vector<std::int64_t> shape,
                          std::uint32_t seed, float low, float high) {
    std::size_t elems = 1;
    for (const std::int64_t d : shape) {
      elems *= static_cast<std::size_t>(d);
    }
    const auto vals = make_random_halfs(elems, seed, low, high);
    sb_w4.add_f16(name, shape, vals);
    sb_f16.add_f16(name, std::move(shape), vals);
  };

  add_both_f16("model.embed_tokens.weight", {kVocab, kHidden}, seed_base + 1u, -0.3f, 0.3f);

  const std::int64_t q_dim = kHeads * kHeadDim;
  const std::int64_t kv_dim = kKvHeads * kHeadDim;
  const std::int64_t qkv_dim = q_dim + 2 * kv_dim;

  for (int l = 0; l < kLayers; ++l) {
    const std::uint32_t ls = seed_base + 1000u * static_cast<std::uint32_t>(l + 1);
    const std::string lp = "model.layers." + std::to_string(l) + ".";
    add_both_f16(lp + "input_layernorm.weight", {kHidden}, ls + 1u, 0.95f, 1.05f);
    add_both_f16(lp + "post_attention_layernorm.weight", {kHidden}, ls + 2u, 0.95f, 1.05f);
    add_both_f16(lp + "self_attn.q_norm.weight", {kHeadDim}, ls + 3u, 0.95f, 1.05f);
    add_both_f16(lp + "self_attn.k_norm.weight", {kHeadDim}, ls + 4u, 0.95f, 1.05f);

    const auto qkv_p = make_quant_pack(qkv_dim, kHidden, has_zp, ls + 10u);
    emit_packed_linear(sb_w4, lp + "self_attn.qkv_proj", qkv_p, has_zp, false);
    const std::size_t q_el = static_cast<std::size_t>(q_dim * kHidden);
    const std::size_t kv_el = static_cast<std::size_t>(kv_dim * kHidden);
    sb_f16.add_f16(lp + "self_attn.q_proj.weight", {q_dim, kHidden},
                   std::vector<__half>(qkv_p.dequant_f16.begin(),
                                       qkv_p.dequant_f16.begin() + static_cast<std::ptrdiff_t>(q_el)));
    sb_f16.add_f16(lp + "self_attn.k_proj.weight", {kv_dim, kHidden},
                   std::vector<__half>(
                       qkv_p.dequant_f16.begin() + static_cast<std::ptrdiff_t>(q_el),
                       qkv_p.dequant_f16.begin() + static_cast<std::ptrdiff_t>(q_el + kv_el)));
    sb_f16.add_f16(
        lp + "self_attn.v_proj.weight", {kv_dim, kHidden},
        std::vector<__half>(qkv_p.dequant_f16.begin() + static_cast<std::ptrdiff_t>(q_el + kv_el),
                            qkv_p.dequant_f16.end()));

    const auto o_p = make_quant_pack(kHidden, q_dim, has_zp, ls + 11u);
    emit_packed_linear(sb_w4, lp + "self_attn.o_proj", o_p, has_zp, false);
    sb_f16.add_f16(lp + "self_attn.o_proj.weight", {kHidden, q_dim}, o_p.dequant_f16);

    if (l == 0) {
      // Dense layer (`mlp_only_layers: [0]`)
      const auto gp = make_quant_pack(kInter, kHidden, has_zp, ls + 20u);
      const auto up = make_quant_pack(kInter, kHidden, has_zp, ls + 21u);
      const auto dp = make_quant_pack(kHidden, kInter, has_zp, ls + 22u);
      emit_packed_linear(sb_w4, lp + "mlp.gate_proj", gp, has_zp, false);
      emit_packed_linear(sb_w4, lp + "mlp.up_proj", up, has_zp, false);
      emit_packed_linear(sb_w4, lp + "mlp.down_proj", dp, has_zp, false);
      sb_f16.add_f16(lp + "mlp.gate_proj.weight", {kInter, kHidden}, gp.dequant_f16);
      sb_f16.add_f16(lp + "mlp.up_proj.weight", {kInter, kHidden}, up.dequant_f16);
      sb_f16.add_f16(lp + "mlp.down_proj.weight", {kHidden, kInter}, dp.dequant_f16);
    } else {
      // MoE layer (router kept in FP16 to avoid 1-ULP router flips, experts in W4A16)
      add_both_f16(lp + "mlp.gate.weight", {kExperts, kHidden}, ls + 30u, -0.1f, 0.1f);

      const auto g_sh = baryte::kernels::compute_w4a16_packed_shape(
          kMoeInter, kHidden, baryte::kernels::kW4A16GroupSize);
      const auto gu_sh = baryte::kernels::compute_w4a16_packed_shape(
          2 * kMoeInter, kHidden, baryte::kernels::kW4A16GroupSize);
      const auto d_sh = baryte::kernels::compute_w4a16_packed_shape(
          kHidden, kMoeInter, baryte::kernels::kW4A16GroupSize);

      std::vector<std::uint32_t> sg_qw, su_qw, sgu_qw, sd_qw;
      std::vector<__half> sg_sc, su_sc, sgu_sc, sd_sc;
      std::vector<std::uint32_t> sg_qz, su_qz, sgu_qz, sd_qz;

      for (int e = 0; e < kExperts; ++e) {
        const std::uint32_t es = ls + 100u + static_cast<std::uint32_t>(e * 10);
        const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
        const auto gp = make_quant_pack(kMoeInter, kHidden, has_zp, es + 1u);
        const auto up = make_quant_pack(kMoeInter, kHidden, has_zp, es + 2u);
        const auto dp = make_quant_pack(kHidden, kMoeInter, has_zp, es + 3u);

        sb_f16.add_f16(ep + "gate_proj.weight", {kMoeInter, kHidden}, gp.dequant_f16);
        sb_f16.add_f16(ep + "up_proj.weight", {kMoeInter, kHidden}, up.dequant_f16);
        sb_f16.add_f16(ep + "down_proj.weight", {kHidden, kMoeInter}, dp.dequant_f16);

        if (interleaved_gate_up) {
          std::vector<std::uint8_t> gu_q(static_cast<std::size_t>(2 * kMoeInter * kHidden));
          std::vector<__half> gu_s(
              static_cast<std::size_t>(2 * kMoeInter * g_sh.num_groups));
          std::vector<std::uint8_t> gu_z(
              has_zp ? static_cast<std::size_t>(2 * kMoeInter * g_sh.num_groups) : 0u);
          baryte::kernels::interleave_gate_up_rows_cpu(gp.q_nk.data(), up.q_nk.data(), gu_q.data(),
                                                       kMoeInter, kHidden);
          baryte::kernels::interleave_gate_up_rows_cpu(gp.scales_ng.data(), up.scales_ng.data(),
                                                       gu_s.data(), kMoeInter, g_sh.num_groups);
          if (has_zp) {
            baryte::kernels::interleave_gate_up_rows_cpu(gp.zeros_ng.data(), up.zeros_ng.data(),
                                                         gu_z.data(), kMoeInter, g_sh.num_groups);
          }
          std::vector<std::uint32_t> qw(static_cast<std::size_t>(gu_sh.qweight_words));
          std::vector<__half> sc(static_cast<std::size_t>(gu_sh.scales_elems));
          std::vector<std::uint32_t> qz(has_zp ? static_cast<std::size_t>(gu_sh.zeros_words) : 0u);
          baryte::kernels::pack_w4a16_cpu(
              gu_q.data(), gu_s.data(), has_zp ? gu_z.data() : nullptr, 2 * kMoeInter, kHidden,
              baryte::kernels::kW4A16GroupSize, has_zp, qw.data(), sc.data(),
              has_zp ? qz.data() : nullptr);
          sgu_qw.insert(sgu_qw.end(), qw.begin(), qw.end());
          sgu_sc.insert(sgu_sc.end(), sc.begin(), sc.end());
          if (has_zp) {
            sgu_qz.insert(sgu_qz.end(), qz.begin(), qz.end());
          }
        } else {
          sg_qw.insert(sg_qw.end(), gp.qweight.begin(), gp.qweight.end());
          sg_sc.insert(sg_sc.end(), gp.scales.begin(), gp.scales.end());
          su_qw.insert(su_qw.end(), up.qweight.begin(), up.qweight.end());
          su_sc.insert(su_sc.end(), up.scales.begin(), up.scales.end());
          if (has_zp) {
            sg_qz.insert(sg_qz.end(), gp.qzeros.begin(), gp.qzeros.end());
            su_qz.insert(su_qz.end(), up.qzeros.begin(), up.qzeros.end());
          }
        }

        sd_qw.insert(sd_qw.end(), dp.qweight.begin(), dp.qweight.end());
        sd_sc.insert(sd_sc.end(), dp.scales.begin(), dp.scales.end());
        if (has_zp) {
          sd_qz.insert(sd_qz.end(), dp.qzeros.begin(), dp.qzeros.end());
        }
      }

      if (interleaved_gate_up) {
        sb_w4.add_u32_as_i32(lp + "mlp.experts.gate_up_proj.qweight",
                             {kExperts, gu_sh.num_n_tiles, gu_sh.num_k_tiles,
                              baryte::kernels::kW4A16WordsPerTile},
                             sgu_qw);
        sb_w4.add_f16(lp + "mlp.experts.gate_up_proj.scales",
                      {kExperts, gu_sh.num_n_tiles, gu_sh.num_groups,
                       baryte::kernels::kW4A16ScalesPerTile},
                      sgu_sc);
        if (has_zp) {
          sb_w4.add_u32_as_i32(lp + "mlp.experts.gate_up_proj.qzeros",
                               {kExperts, gu_sh.num_n_tiles, gu_sh.num_groups,
                                baryte::kernels::kW4A16ZeroWordsPerTile},
                               sgu_qz);
        }
      } else {
        sb_w4.add_u32_as_i32(lp + "mlp.experts.gate_proj.qweight",
                             {kExperts, g_sh.num_n_tiles, g_sh.num_k_tiles,
                              baryte::kernels::kW4A16WordsPerTile},
                             sg_qw);
        sb_w4.add_f16(lp + "mlp.experts.gate_proj.scales",
                      {kExperts, g_sh.num_n_tiles, g_sh.num_groups,
                       baryte::kernels::kW4A16ScalesPerTile},
                      sg_sc);
        sb_w4.add_u32_as_i32(lp + "mlp.experts.up_proj.qweight",
                             {kExperts, g_sh.num_n_tiles, g_sh.num_k_tiles,
                              baryte::kernels::kW4A16WordsPerTile},
                             su_qw);
        sb_w4.add_f16(lp + "mlp.experts.up_proj.scales",
                      {kExperts, g_sh.num_n_tiles, g_sh.num_groups,
                       baryte::kernels::kW4A16ScalesPerTile},
                      su_sc);
        if (has_zp) {
          sb_w4.add_u32_as_i32(lp + "mlp.experts.gate_proj.qzeros",
                               {kExperts, g_sh.num_n_tiles, g_sh.num_groups,
                                baryte::kernels::kW4A16ZeroWordsPerTile},
                               sg_qz);
          sb_w4.add_u32_as_i32(lp + "mlp.experts.up_proj.qzeros",
                               {kExperts, g_sh.num_n_tiles, g_sh.num_groups,
                                baryte::kernels::kW4A16ZeroWordsPerTile},
                               su_qz);
        }
      }

      sb_w4.add_u32_as_i32(lp + "mlp.experts.down_proj.qweight",
                           {kExperts, d_sh.num_n_tiles, d_sh.num_k_tiles,
                            baryte::kernels::kW4A16WordsPerTile},
                           sd_qw);
      sb_w4.add_f16(lp + "mlp.experts.down_proj.scales",
                    {kExperts, d_sh.num_n_tiles, d_sh.num_groups,
                     baryte::kernels::kW4A16ScalesPerTile},
                    sd_sc);
      if (has_zp) {
        sb_w4.add_u32_as_i32(lp + "mlp.experts.down_proj.qzeros",
                             {kExperts, d_sh.num_n_tiles, d_sh.num_groups,
                              baryte::kernels::kW4A16ZeroWordsPerTile},
                             sd_qz);
      }
    }
  }

  add_both_f16("model.norm.weight", {kHidden}, seed_base + 500u, 0.95f, 1.05f);
  if (!tied_embeddings) {
    const auto lm_p = make_quant_pack(kVocab, kHidden, has_zp, seed_base + 600u);
    emit_packed_linear(sb_w4, "lm_head", lm_p, has_zp, !quantize_lm_head);
    sb_f16.add_f16("lm_head.weight", {kVocab, kHidden}, lm_p.dequant_f16);
  }

  sb_w4.write_to(w4_dir / "model.safetensors");
  sb_f16.write_to(fp16_dir / "model.safetensors");
}

void expect_w4a16_logits_parity(const std::vector<__half>& actual,
                                const std::vector<__half>& reference, std::int64_t vocab_size,
                                const std::string& label) {
  ASSERT_EQ(actual.size(), reference.size());
  ASSERT_FALSE(actual.empty());
  ASSERT_EQ(actual.size() % static_cast<std::size_t>(vocab_size), 0u);

  const std::size_t v_sz = static_cast<std::size_t>(vocab_size);
  const std::size_t num_rows = actual.size() / v_sz;
  double max_rel_rmse = 0.0;
  std::size_t elem_violations = 0;
  double dot = 0.0;
  double norm_a = 0.0;
  double norm_r = 0.0;

  for (std::size_t t = 0; t < num_rows; ++t) {
    const std::size_t base = t * v_sz;
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (std::size_t d = 0; d < v_sz; ++d) {
      const double a = static_cast<double>(__half2float(actual[base + d]));
      const double r = static_cast<double>(__half2float(reference[base + d]));
      ASSERT_TRUE(std::isfinite(a)) << label << " non-finite actual at " << (base + d);
      ASSERT_TRUE(std::isfinite(r)) << label << " non-finite reference at " << (base + d);
      const double diff = a - r;
      sq_err += diff * diff;
      sq_ref += r * r;
      dot += a * r;
      norm_a += a * a;
      norm_r += r * r;
    }
    const double rmse_t = std::sqrt(sq_err / static_cast<double>(v_sz));
    const double rms_t = std::sqrt(sq_ref / static_cast<double>(v_sz));
    max_rel_rmse = (std::max)(max_rel_rmse, rmse_t / (std::max)(rms_t, 1e-6));

    for (std::size_t d = 0; d < v_sz; ++d) {
      const double a = static_cast<double>(__half2float(actual[base + d]));
      const double r = static_cast<double>(__half2float(reference[base + d]));
      const double bound = 2e-3 + 5e-3 * (std::max)(std::abs(r), rms_t);
      if (std::abs(a - r) > bound) {
        ++elem_violations;
      }
    }
  }

  const double cos_sim = (norm_a > 0.0 && norm_r > 0.0)
                             ? (dot / (std::sqrt(norm_a) * std::sqrt(norm_r)))
                             : ((norm_a == 0.0 && norm_r == 0.0) ? 1.0 : 0.0);
  EXPECT_LE(max_rel_rmse, 3e-3) << label;
  EXPECT_EQ(elem_violations, 0u) << label;
  EXPECT_GE(cos_sim, 0.9998) << label;
}

}  // namespace

TEST(TransformerModelW4A16Test, AutoDetectMixedDenseMoeSymAndAsymInterleavedParity) {
  struct Case {
    baryte::WeightFormat fmt;
    bool interleaved;
    bool tied;
    bool quantize_lm_head;
    std::uint32_t seed;
    const char* name;
  };
  const Case cases[] = {
      {baryte::WeightFormat::W4A16_SYM, false, true, false, 30000u, "sym_tied"},
      {baryte::WeightFormat::W4A16_ASYM, true, false, true, 40000u, "asym_interleaved_untied_w4lm"},
  };

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;

  for (const Case& c : cases) {
    TempDirGuard w4_dir(std::string("baryte_tm_w4_") + c.name);
    TempDirGuard f16_dir(std::string("baryte_tm_f16_") + c.name);
    write_matched_mixed_qwen3_checkpoints(w4_dir.path(), f16_dir.path(), c.fmt, c.interleaved,
                                          c.tied, c.quantize_lm_head, c.seed);

    const auto w4_model = baryte::TransformerModel::load_from_dir(w4_dir.path(), stream.get());
    const auto f16_model = baryte::TransformerModel::load_from_dir(f16_dir.path(), stream.get());

    EXPECT_TRUE(w4_model.is_w4a16()) << c.name;
    ASSERT_TRUE(w4_model.quant_config().has_value()) << c.name;
    EXPECT_EQ(w4_model.quant_config()->weight_format, c.fmt) << c.name;
    EXPECT_EQ(w4_model.quant_config()->interleaved_gate_up, c.interleaved) << c.name;

    EXPECT_FALSE(f16_model.is_w4a16()) << c.name;
    EXPECT_FALSE(f16_model.quant_config().has_value()) << c.name;

    EXPECT_LT(w4_model.weight_bytes(), f16_model.weight_bytes()) << c.name;
    EXPECT_EQ(w4_model.tied_word_embeddings(), c.tied) << c.name;
    if (c.tied) {
      EXPECT_TRUE(w4_model.lm_head_weight_view().is_fp16());
      EXPECT_FALSE(w4_model.lm_head_weight_view().is_w4a16());
      EXPECT_EQ(w4_model.lm_head_weight(), w4_model.embed_tokens_weight());
    } else if (c.quantize_lm_head) {
      EXPECT_TRUE(w4_model.lm_head_weight_view().is_w4a16());
      EXPECT_EQ(w4_model.lm_head_weight(), nullptr);
    }

    // Verify workspace sizing (W4A16 scratch enabled vs disabled)
    baryte::TransformerModelWorkspace ws_w4;
    ws_w4.ensure_capacity(w4_model.config(), /*max_batch=*/1, /*max_tokens=*/16,
                          /*max_logit_rows=*/16, /*enable_w4a16_scratch=*/true);
    const std::size_t arena_bytes_init = ws_w4.layer_workspace.arena.capacity_bytes();
    const void* ws_arena_ptr = ws_w4.layer_workspace.arena.base_ptr();

    baryte::TransformerModelWorkspace ws_f16;
    ws_f16.ensure_capacity(f16_model.config(), /*max_batch=*/1, /*max_tokens=*/16,
                           /*max_logit_rows=*/16, /*enable_w4a16_scratch=*/false);
    EXPECT_GE(ws_w4.layer_workspace.arena.capacity_bytes(),
              ws_f16.layer_workspace.arena.capacity_bytes());

    auto kv_w4 = baryte::ContiguousKVCache::from_model_config(w4_model.config(), 32, 1);
    auto kv_f16 = baryte::ContiguousKVCache::from_model_config(f16_model.config(), 32, 1);
    baryte::ModelTelemetry telem_w4;
    baryte::ModelTelemetry telem_f16;
    telem_w4.reset(w4_model.config());
    telem_f16.reset(f16_model.config());

    // Prefill (12 tokens, last_token_only=false -> exercises GEMM + Split-K on layers & lm_head)
    const std::vector<std::int64_t> prompt = {1, 7, 13, 29, 3, 44, 71, 99, 12, 55, 81, 107};
    std::vector<__half> w4_prefill_logits;
    std::vector<__half> f16_prefill_logits;
    w4_model.forward_host_tokens(prompt.data(), 1, static_cast<std::int64_t>(prompt.size()),
                                 kv_w4, cublas.get(), ws_w4, w4_prefill_logits,
                                 /*last_token_only=*/false, stream.get(), &telem_w4);
    f16_model.forward_host_tokens(prompt.data(), 1, static_cast<std::int64_t>(prompt.size()),
                                  kv_f16, cublas.get(), ws_f16, f16_prefill_logits,
                                  /*last_token_only=*/false, stream.get(), &telem_f16);
    expect_w4a16_logits_parity(w4_prefill_logits, f16_prefill_logits,
                               w4_model.config().vocab_size, std::string(c.name) + "_prefill");

    // 4 autoregressive decode steps (GEMV M=1)
    std::vector<std::vector<__half>> w4_decode_steps;
    baryte::Sampler greedy_sampler({0.0f, 0, 1.0f, 0});
    const std::int64_t vocab = w4_model.config().vocab_size;
    std::vector<__half> w4_last_row(w4_prefill_logits.end() - vocab, w4_prefill_logits.end());
    std::vector<__half> f16_last_row(f16_prefill_logits.end() - vocab, f16_prefill_logits.end());

    for (int step = 0; step < 4; ++step) {
      const std::int64_t tok_w4 = greedy_sampler.sample_f16(w4_last_row.data(), vocab).token_id;
      const std::int64_t tok_f16 = greedy_sampler.sample_f16(f16_last_row.data(), vocab).token_id;
      EXPECT_EQ(tok_w4, tok_f16) << c.name << " greedy mismatch at step " << step;

      w4_model.forward_host_tokens(&tok_w4, 1, 1, kv_w4, cublas.get(), ws_w4, w4_last_row, true,
                                   stream.get(), &telem_w4);
      f16_model.forward_host_tokens(&tok_f16, 1, 1, kv_f16, cublas.get(), ws_f16, f16_last_row,
                                    true, stream.get(), &telem_f16);
      expect_w4a16_logits_parity(w4_last_row, f16_last_row, vocab,
                                 std::string(c.name) + "_decode_" + std::to_string(step));
      w4_decode_steps.push_back(w4_last_row);
    }

    // No workspace reallocation during prefill or decode
    EXPECT_EQ(ws_w4.layer_workspace.arena.capacity_bytes(), arena_bytes_init) << c.name;
    EXPECT_EQ(ws_w4.layer_workspace.arena.base_ptr(), ws_arena_ptr) << c.name;

    // Telemetry checks
    ASSERT_EQ(telem_w4.layers.size(), 2u);
    EXPECT_FALSE(telem_w4.layers[0].is_moe);
    EXPECT_TRUE(telem_w4.layers[1].is_moe);
    EXPECT_EQ(telem_w4.layers[1].routed_tokens, telem_f16.layers[1].routed_tokens);
    EXPECT_EQ(telem_w4.layers[1].expert_counts, telem_f16.layers[1].expert_counts) << c.name;
    EXPECT_EQ(telem_w4.embed_out.nonfinite_count, 0u);
    EXPECT_EQ(telem_w4.final_norm_out.nonfinite_count, 0u);
    EXPECT_EQ(telem_w4.logits.nonfinite_count, 0u);

    // Same-batch determinism: repeated run must produce bitwise identical logits
    auto kv_w4_rep = baryte::ContiguousKVCache::from_model_config(w4_model.config(), 32, 1);
    std::vector<__half> w4_prefill_rep;
    w4_model.forward_host_tokens(prompt.data(), 1, static_cast<std::int64_t>(prompt.size()),
                                 kv_w4_rep, cublas.get(), ws_w4, w4_prefill_rep, false,
                                 stream.get());
    ASSERT_EQ(w4_prefill_rep.size(), w4_prefill_logits.size());
    for (std::size_t i = 0; i < w4_prefill_logits.size(); ++i) {
      ASSERT_EQ(f16_bits(w4_prefill_rep[i]), f16_bits(w4_prefill_logits[i]))
          << c.name << " prefill determinism mismatch at " << i;
    }

    std::vector<__half> w4_rep_row(w4_prefill_rep.end() - vocab, w4_prefill_rep.end());
    for (int step = 0; step < 4; ++step) {
      const std::int64_t tok = greedy_sampler.sample_f16(w4_rep_row.data(), vocab).token_id;
      w4_model.forward_host_tokens(&tok, 1, 1, kv_w4_rep, cublas.get(), ws_w4, w4_rep_row, true,
                                   stream.get());
      ASSERT_EQ(w4_rep_row.size(), w4_decode_steps[static_cast<std::size_t>(step)].size());
      for (std::size_t i = 0; i < w4_rep_row.size(); ++i) {
        ASSERT_EQ(f16_bits(w4_rep_row[i]),
                  f16_bits(w4_decode_steps[static_cast<std::size_t>(step)][i]))
            << c.name << " decode step " << step << " determinism mismatch at " << i;
      }
    }
  }
}
