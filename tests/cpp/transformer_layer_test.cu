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
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/elementwise/swiglu.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/w4a16/w4a16_gemm.h"
#include "kernels/w4a16/w4a16_layout.h"
#include "runtime/kv_cache/contiguous_kv_cache.h"
#include "runtime/loader/model_config.h"
#include "runtime/loader/safetensors.h"
#include "runtime/loader/tensor_convert.h"
#include "runtime/loader/w4a16_loader.h"
#include "runtime/model/forward_context.h"
#include "runtime/model/rope_cache.h"
#include "runtime/model/telemetry.h"
#include "runtime/model/transformer_layer.h"
#include "runtime/model/weights.h"
#include "runtime/model/workspace_arena.h"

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

std::uint16_t half_bits(__half h) {
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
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

std::vector<float> make_random_floats(std::size_t count, std::uint32_t seed, float low,
                                      float high) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = dist(rng);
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

  void add_f32(const std::string& name, std::vector<std::int64_t> shape,
               const std::vector<float>& data) {
    add_raw(name, "F32", std::move(shape), reinterpret_cast<const std::uint8_t*>(data.data()),
            data.size() * sizeof(float));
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
    const std::string header_json = hdr.str();

    std::ofstream ofs(path, std::ios::binary);
    ASSERT_TRUE(ofs.good());
    const std::uint64_t hdr_len = static_cast<std::uint64_t>(header_json.size());
    std::uint8_t hdr_bytes[8]{};
    for (int i = 0; i < 8; ++i) {
      hdr_bytes[i] = static_cast<std::uint8_t>((hdr_len >> (8 * i)) & 0xFFULL);
    }
    ofs.write(reinterpret_cast<const char*>(hdr_bytes), 8);
    ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    if (!payload_.empty()) {
      ofs.write(reinterpret_cast<const char*>(payload_.data()),
                static_cast<std::streamsize>(payload_.size()));
    }
    ofs.flush();
    ASSERT_TRUE(ofs.good());
  }

 private:
  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::size_t begin{0};
    std::size_t end{0};
  };

  void add_raw(const std::string& name, const std::string& dtype, std::vector<std::int64_t> shape,
               const std::uint8_t* ptr, std::size_t nbytes) {
    const std::size_t begin = payload_.size();
    payload_.insert(payload_.end(), ptr, ptr + nbytes);
    entries_.push_back(Entry{name, dtype, std::move(shape), begin, begin + nbytes});
  }

  std::vector<std::pair<std::string, std::string>> metadata_;
  std::vector<Entry> entries_;
  std::vector<std::uint8_t> payload_;
};

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream ofs(path, std::ios::binary);
  ASSERT_TRUE(ofs.good());
  ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
  ofs.flush();
  ASSERT_TRUE(ofs.good());
}

void add_layer_weights(SafetensorsBuilder& sb, const baryte::ModelConfig& cfg, int layer_idx,
                       std::uint32_t seed_base, bool include_attention_bias = false,
                       std::string_view skip_tensor = {}) {
  const std::string prefix = "model.layers." + std::to_string(layer_idx) + ".";
  auto maybe_add = [&](const std::string& suffix, std::vector<std::int64_t> shape,
                       std::uint32_t seed, float low, float high) {
    const std::string full = prefix + suffix;
    if (full == skip_tensor) {
      return;
    }
    std::size_t elems = 1;
    for (const std::int64_t d : shape) {
      elems *= static_cast<std::size_t>(d);
    }
    sb.add_f16(full, std::move(shape), make_random_halfs(elems, seed, low, high));
  };

  const std::int64_t h = cfg.hidden_size;
  const std::int64_t q_dim = cfg.q_dim();
  const std::int64_t kv_dim = cfg.kv_dim();

  maybe_add("input_layernorm.weight", {h}, seed_base + 1u, 0.9f, 1.1f);
  maybe_add("post_attention_layernorm.weight", {h}, seed_base + 2u, 0.9f, 1.1f);
  maybe_add("self_attn.q_proj.weight", {q_dim, h}, seed_base + 3u, -0.05f, 0.05f);
  maybe_add("self_attn.k_proj.weight", {kv_dim, h}, seed_base + 4u, -0.05f, 0.05f);
  maybe_add("self_attn.v_proj.weight", {kv_dim, h}, seed_base + 5u, -0.05f, 0.05f);
  maybe_add("self_attn.o_proj.weight", {h, q_dim}, seed_base + 6u, -0.05f, 0.05f);
  maybe_add("self_attn.q_norm.weight", {cfg.q_norm_dim()}, seed_base + 7u, 0.9f, 1.1f);
  maybe_add("self_attn.k_norm.weight", {cfg.k_norm_dim()}, seed_base + 8u, 0.9f, 1.1f);

  if (include_attention_bias) {
    maybe_add("self_attn.q_proj.bias", {q_dim}, seed_base + 9u, -0.02f, 0.02f);
    maybe_add("self_attn.k_proj.bias", {kv_dim}, seed_base + 10u, -0.02f, 0.02f);
    maybe_add("self_attn.v_proj.bias", {kv_dim}, seed_base + 11u, -0.02f, 0.02f);
    maybe_add("self_attn.o_proj.bias", {h}, seed_base + 12u, -0.02f, 0.02f);
  }

  if (cfg.is_moe_layer(layer_idx)) {
    maybe_add("mlp.gate.weight", {cfg.num_experts, h}, seed_base + 20u, -0.05f, 0.05f);
    for (int e = 0; e < cfg.num_experts; ++e) {
      const std::uint32_t e_seed = seed_base + 100u + static_cast<std::uint32_t>(e * 10);
      const std::string ep = "mlp.experts." + std::to_string(e) + ".";
      maybe_add(ep + "gate_proj.weight", {cfg.moe_intermediate_size, h}, e_seed + 1u, -0.05f,
                0.05f);
      maybe_add(ep + "up_proj.weight", {cfg.moe_intermediate_size, h}, e_seed + 2u, -0.05f, 0.05f);
      maybe_add(ep + "down_proj.weight", {h, cfg.moe_intermediate_size}, e_seed + 3u, -0.05f,
                0.05f);
    }
  } else {
    maybe_add("mlp.gate_proj.weight", {cfg.intermediate_size, h}, seed_base + 30u, -0.05f, 0.05f);
    maybe_add("mlp.up_proj.weight", {cfg.intermediate_size, h}, seed_base + 31u, -0.05f, 0.05f);
    maybe_add("mlp.down_proj.weight", {h, cfg.intermediate_size}, seed_base + 32u, -0.05f, 0.05f);
  }
}

template <typename T>
baryte::DeviceBuffer upload_vec(const std::vector<T>& host, cudaStream_t stream) {
  baryte::DeviceBuffer buf(host.size() * sizeof(T));
  if (!host.empty()) {
    buf.copy_from_host_async(host.data(), host.size() * sizeof(T), stream);
  }
  return buf;
}

template <typename T>
std::vector<T> download_vec(const baryte::DeviceBuffer& buf, std::size_t count,
                            cudaStream_t stream) {
  std::vector<T> host(count);
  if (count > 0) {
    buf.copy_to_host_async(host.data(), count * sizeof(T), stream);
  }
  return host;
}

void expect_all_finite(const std::vector<__half>& vals) {
  ASSERT_FALSE(vals.empty());
  bool any_nonzero = false;
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const float v = __half2float(vals[i]);
    ASSERT_TRUE(std::isfinite(v)) << "Non-finite value at index " << i;
    if (v != 0.0f) {
      any_nonzero = true;
    }
  }
  EXPECT_TRUE(any_nonzero);
}

void expect_fp16_parity(const std::vector<__half>& actual, const std::vector<__half>& reference,
                        double max_abs_tol = 1e-3, double min_cos_sim = 0.9999) {
  ASSERT_EQ(actual.size(), reference.size());
  ASSERT_FALSE(actual.empty());

  double max_abs_err = 0.0;
  double dot = 0.0;
  double norm_a = 0.0;
  double norm_r = 0.0;

  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double a = static_cast<double>(__half2float(actual[i]));
    const double r = static_cast<double>(__half2float(reference[i]));
    ASSERT_TRUE(std::isfinite(a)) << "Non-finite actual at index " << i;
    ASSERT_TRUE(std::isfinite(r)) << "Non-finite reference at index " << i;
    max_abs_err = (std::max)(max_abs_err, std::abs(a - r));
    dot += a * r;
    norm_a += a * a;
    norm_r += r * r;
  }

  double cos_sim = 1.0;
  if (norm_a == 0.0 && norm_r == 0.0) {
    cos_sim = 1.0;
  } else if (norm_a == 0.0 || norm_r == 0.0) {
    cos_sim = 0.0;
  } else {
    cos_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_r));
  }

  EXPECT_LE(max_abs_err, max_abs_tol);
  EXPECT_GE(cos_sim, min_cos_sim);
}

}  // namespace

TEST(TransformerLayerTest, OlmoeLayerRunsAndAdvancesKvCache) {
  TempDirGuard tmp("baryte_tl_olmoe");
  const std::string cfg_json = R"({
    "model_type": "olmoe",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": false,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 64
  })";
  write_text(tmp.path() / "config.json", cfg_json);
  const auto cfg = baryte::ModelConfig::from_file(tmp.path());
  EXPECT_FALSE(cfg.qk_norm_per_head);
  EXPECT_FALSE(cfg.norm_topk_prob);

  SafetensorsBuilder sb;
  add_layer_weights(sb, cfg, 0, 1000u);
  sb.write_to(tmp.path() / "model.safetensors");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;

  baryte::TransformerLayer layer;
  {
    auto reg = baryte::SafetensorsRegistry::open_dir(tmp.path());
    layer = baryte::TransformerLayer::load_from_registry(cfg, 0, reg, stream.get());
  }  // Registry destroyed immediately to verify stream synchronization in load_from_registry.

  EXPECT_EQ(layer.layer_idx(), 0);
  EXPECT_TRUE(layer.is_moe());
  EXPECT_EQ(layer.config().hidden_size, 64);
  EXPECT_GT(layer.weight_bytes(), 0u);

  constexpr std::int64_t kBatch = 2;
  constexpr std::int64_t kSeq = 5;
  auto kv_cache = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
  baryte::TransformerLayerWorkspace workspace;

  const auto h_in = make_random_halfs(static_cast<std::size_t>(kBatch * kSeq * cfg.hidden_size),
                                      101u, -0.5f, 0.5f);
  auto d_in = upload_vec(h_in, stream.get());
  baryte::DeviceBuffer d_out(h_in.size() * sizeof(__half));

  layer.forward(d_in.data_as<__half>(), d_out.data_as<__half>(), nullptr, kBatch, kSeq, kv_cache,
                cublas.get(), workspace, stream.get());
  const auto h_out = download_vec<__half>(d_out, h_in.size(), stream.get());
  stream.synchronize();

  expect_all_finite(h_out);
  EXPECT_EQ(kv_cache.layer_seq_len(0), kSeq);

  // seq_len == 0 is a clean no-op
  layer.forward(nullptr, nullptr, nullptr, kBatch, 0, kv_cache, cublas.get(), workspace,
                stream.get());
  EXPECT_EQ(kv_cache.layer_seq_len(0), kSeq);
}

TEST(TransformerLayerTest, Qwen3MoeNonSquareDimsGqaAndAttentionBias) {
  TempDirGuard tmp("baryte_tl_qwen");
  const std::string cfg_json = R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 160,
    "moe_intermediate_size": 48,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "num_experts": 6,
    "num_experts_per_tok": 2,
    "norm_topk_prob": true,
    "attention_bias": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 64
  })";
  write_text(tmp.path() / "config.json", cfg_json);
  const auto cfg = baryte::ModelConfig::from_file(tmp.path());
  ASSERT_NE(cfg.q_dim(), cfg.hidden_size);
  ASSERT_NE(cfg.moe_intermediate_size, cfg.intermediate_size);
  ASSERT_TRUE(cfg.qk_norm_per_head);
  ASSERT_TRUE(cfg.norm_topk_prob);

  SafetensorsBuilder sb;
  add_layer_weights(sb, cfg, 0, 2000u, /*include_attention_bias=*/true);
  sb.write_to(tmp.path() / "model.safetensors");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  auto reg = baryte::SafetensorsRegistry::open_dir(tmp.path());
  auto layer = baryte::TransformerLayer::load_from_registry(cfg, 0, reg, stream.get());

  constexpr std::int64_t kBatch = 2;
  constexpr std::int64_t kPrefillSeq = 4;
  auto kv_cache = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
  baryte::TransformerLayerWorkspace workspace;

  const auto h_prefill_in = make_random_halfs(
      static_cast<std::size_t>(kBatch * kPrefillSeq * cfg.hidden_size), 201u, -0.5f, 0.5f);
  auto d_prefill_in = upload_vec(h_prefill_in, stream.get());
  baryte::DeviceBuffer d_prefill_out(h_prefill_in.size() * sizeof(__half));

  layer.forward(d_prefill_in.data_as<__half>(), d_prefill_out.data_as<__half>(), nullptr, kBatch,
                kPrefillSeq, kv_cache, cublas.get(), workspace, stream.get());
  const auto h_prefill_out =
      download_vec<__half>(d_prefill_out, h_prefill_in.size(), stream.get());

  const auto h_decode_in =
      make_random_halfs(static_cast<std::size_t>(kBatch * cfg.hidden_size), 202u, -0.5f, 0.5f);
  auto d_decode_in = upload_vec(h_decode_in, stream.get());
  baryte::DeviceBuffer d_decode_out(h_decode_in.size() * sizeof(__half));

  layer.forward(d_decode_in.data_as<__half>(), d_decode_out.data_as<__half>(), nullptr, kBatch, 1,
                kv_cache, cublas.get(), workspace, stream.get());
  const auto h_decode_out = download_vec<__half>(d_decode_out, h_decode_in.size(), stream.get());
  stream.synchronize();

  expect_all_finite(h_prefill_out);
  expect_all_finite(h_decode_out);
  EXPECT_EQ(kv_cache.layer_seq_len(0), kPrefillSeq + 1);
}

TEST(TransformerLayerTest, DenseMlpAndMixedMoELayersRunCleanly) {
  TempDirGuard tmp("baryte_tl_dense");
  const std::string cfg_json = R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "mlp_only_layers": [0],
    "norm_topk_prob": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 64
  })";
  write_text(tmp.path() / "config.json", cfg_json);
  const auto cfg = baryte::ModelConfig::from_file(tmp.path());

  SafetensorsBuilder sb;
  add_layer_weights(sb, cfg, 0, 3000u);
  add_layer_weights(sb, cfg, 1, 4000u);
  sb.write_to(tmp.path() / "model.safetensors");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  auto reg = baryte::SafetensorsRegistry::open_dir(tmp.path());
  auto layer0 = baryte::TransformerLayer::load_from_registry(cfg, 0, reg, stream.get());
  auto layer1 = baryte::TransformerLayer::load_from_registry(cfg, 1, reg, stream.get());

  EXPECT_FALSE(layer0.is_moe());
  EXPECT_TRUE(layer1.is_moe());

  constexpr std::int64_t kBatch = 2;
  constexpr std::int64_t kSeq = 3;
  auto kv_cache = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
  baryte::TransformerLayerWorkspace workspace;
  workspace.ensure_capacity(cfg, kBatch * kSeq);

  const auto h_in = make_random_halfs(static_cast<std::size_t>(kBatch * kSeq * cfg.hidden_size),
                                      301u, -0.5f, 0.5f);
  auto d_hidden = upload_vec(h_in, stream.get());

  layer0.forward(d_hidden.data_as<__half>(), d_hidden.data_as<__half>(), nullptr, kBatch, kSeq,
                 kv_cache, cublas.get(), workspace, stream.get());
  layer1.forward(d_hidden.data_as<__half>(), d_hidden.data_as<__half>(), nullptr, kBatch, kSeq,
                 kv_cache, cublas.get(), workspace, stream.get());
  const auto h_out = download_vec<__half>(d_hidden, h_in.size(), stream.get());
  stream.synchronize();

  expect_all_finite(h_out);
  EXPECT_TRUE(kv_cache.all_layers_aligned());
  EXPECT_EQ(kv_cache.seq_len(), kSeq);
}

TEST(TransformerLayerTest, InPlaceMatchesOutOfPlaceBitwise) {
  TempDirGuard tmp("baryte_tl_inplace");
  const std::string cfg_json = R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 48,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 64
  })";
  write_text(tmp.path() / "config.json", cfg_json);
  const auto cfg = baryte::ModelConfig::from_file(tmp.path());

  SafetensorsBuilder sb;
  add_layer_weights(sb, cfg, 0, 5000u);
  sb.write_to(tmp.path() / "model.safetensors");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  auto reg = baryte::SafetensorsRegistry::open_dir(tmp.path());
  auto layer = baryte::TransformerLayer::load_from_registry(cfg, 0, reg, stream.get());

  constexpr std::int64_t kBatch = 2;
  constexpr std::int64_t kSeq = 5;
  auto kv_out = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
  auto kv_inp = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
  baryte::TransformerLayerWorkspace workspace;

  const auto h_in = make_random_halfs(static_cast<std::size_t>(kBatch * kSeq * cfg.hidden_size),
                                      501u, -0.5f, 0.5f);
  auto d_in = upload_vec(h_in, stream.get());
  baryte::DeviceBuffer d_out(h_in.size() * sizeof(__half));
  auto d_inplace = upload_vec(h_in, stream.get());

  layer.forward(d_in.data_as<__half>(), d_out.data_as<__half>(), nullptr, kBatch, kSeq, kv_out,
                cublas.get(), workspace, stream.get());
  layer.forward(d_inplace.data_as<__half>(), d_inplace.data_as<__half>(), nullptr, kBatch, kSeq,
                kv_inp, cublas.get(), workspace, stream.get());

  const auto h_out = download_vec<__half>(d_out, h_in.size(), stream.get());
  const auto h_inplace = download_vec<__half>(d_inplace, h_in.size(), stream.get());
  stream.synchronize();

  ASSERT_EQ(h_out.size(), h_inplace.size());
  for (std::size_t i = 0; i < h_out.size(); ++i) {
    EXPECT_EQ(half_bits(h_out[i]), half_bits(h_inplace[i])) << "Mismatch at index " << i;
  }
}

TEST(TransformerLayerTest, PrefillPlusDecodeMatchesFullCausalPrefill) {
  TempDirGuard tmp("baryte_tl_prefill_decode");
  const std::string cfg_json = R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 48,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 64
  })";
  write_text(tmp.path() / "config.json", cfg_json);
  const auto cfg = baryte::ModelConfig::from_file(tmp.path());

  SafetensorsBuilder sb;
  add_layer_weights(sb, cfg, 0, 6000u);
  sb.write_to(tmp.path() / "model.safetensors");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  auto reg = baryte::SafetensorsRegistry::open_dir(tmp.path());
  auto layer = baryte::TransformerLayer::load_from_registry(cfg, 0, reg, stream.get());

  constexpr std::int64_t kBatch = 2;
  constexpr std::int64_t kTotalSeq = 6;
  constexpr std::int64_t kPrefillSeq = 5;
  const std::int64_t h = cfg.hidden_size;

  const auto h_full_in =
      make_random_halfs(static_cast<std::size_t>(kBatch * kTotalSeq * h), 601u, -0.5f, 0.5f);

  std::vector<__half> h_part_prefill(static_cast<std::size_t>(kBatch * kPrefillSeq * h));
  std::vector<__half> h_part_decode(static_cast<std::size_t>(kBatch * h));
  for (std::int64_t b = 0; b < kBatch; ++b) {
    for (std::int64_t t = 0; t < kPrefillSeq; ++t) {
      for (std::int64_t d = 0; d < h; ++d) {
        h_part_prefill[static_cast<std::size_t>((b * kPrefillSeq + t) * h + d)] =
            h_full_in[static_cast<std::size_t>((b * kTotalSeq + t) * h + d)];
      }
    }
    for (std::int64_t d = 0; d < h; ++d) {
      h_part_decode[static_cast<std::size_t>(b * h + d)] =
          h_full_in[static_cast<std::size_t>((b * kTotalSeq + kPrefillSeq) * h + d)];
    }
  }

  auto kv_full = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
  auto kv_split = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
  baryte::TransformerLayerWorkspace workspace;

  auto d_full_in = upload_vec(h_full_in, stream.get());
  baryte::DeviceBuffer d_full_out(h_full_in.size() * sizeof(__half));
  layer.forward(d_full_in.data_as<__half>(), d_full_out.data_as<__half>(), nullptr, kBatch,
                kTotalSeq, kv_full, cublas.get(), workspace, stream.get());

  auto d_part_prefill = upload_vec(h_part_prefill, stream.get());
  baryte::DeviceBuffer d_part_prefill_out(h_part_prefill.size() * sizeof(__half));
  layer.forward(d_part_prefill.data_as<__half>(), d_part_prefill_out.data_as<__half>(), nullptr,
                kBatch, kPrefillSeq, kv_split, cublas.get(), workspace, stream.get());

  auto d_part_decode = upload_vec(h_part_decode, stream.get());
  baryte::DeviceBuffer d_part_decode_out(h_part_decode.size() * sizeof(__half));
  layer.forward(d_part_decode.data_as<__half>(), d_part_decode_out.data_as<__half>(), nullptr,
                kBatch, 1, kv_split, cublas.get(), workspace, stream.get());

  const auto h_full_out = download_vec<__half>(d_full_out, h_full_in.size(), stream.get());
  const auto h_decode_out =
      download_vec<__half>(d_part_decode_out, h_part_decode.size(), stream.get());
  stream.synchronize();

  std::vector<__half> h_full_last(static_cast<std::size_t>(kBatch * h));
  for (std::int64_t b = 0; b < kBatch; ++b) {
    for (std::int64_t d = 0; d < h; ++d) {
      h_full_last[static_cast<std::size_t>(b * h + d)] =
          h_full_out[static_cast<std::size_t>((b * kTotalSeq + kPrefillSeq) * h + d)];
    }
  }

  expect_fp16_parity(h_decode_out, h_full_last, 1e-3, 0.9999);
}

TEST(TransformerLayerTest, ValidationErrorsThrowCleanly) {
  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;

  const std::string base_cfg_json = R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 48,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 64
  })";
  const auto cfg = baryte::ModelConfig::from_json_string(base_cfg_json);

  // 1) Missing required tensor
  {
    TempDirGuard tmp("baryte_tl_missing");
    SafetensorsBuilder sb;
    add_layer_weights(sb, cfg, 0, 7000u, false, "model.layers.0.input_layernorm.weight");
    sb.write_to(tmp.path() / "model.safetensors");
    auto reg = baryte::SafetensorsRegistry::open_file(tmp.path() / "model.safetensors");
    EXPECT_THROW((void)baryte::TransformerLayer::load_from_registry(cfg, 0, reg, stream.get()),
                 std::runtime_error);
  }

  // 2) Wrong shape
  {
    TempDirGuard tmp("baryte_tl_shape");
    SafetensorsBuilder sb;
    add_layer_weights(sb, cfg, 0, 7100u, false, "model.layers.0.self_attn.q_proj.weight");
    sb.add_f16("model.layers.0.self_attn.q_proj.weight", {cfg.hidden_size, cfg.hidden_size},
               make_random_halfs(static_cast<std::size_t>(cfg.hidden_size * cfg.hidden_size), 1u,
                                 -0.1f, 0.1f));
    sb.write_to(tmp.path() / "model.safetensors");
    auto reg = baryte::SafetensorsRegistry::open_file(tmp.path() / "model.safetensors");
    EXPECT_THROW((void)baryte::TransformerLayer::load_from_registry(cfg, 0, reg, stream.get()),
                 std::runtime_error);
  }

  // 3) Wrong dtype (F32 instead of F16)
  {
    TempDirGuard tmp("baryte_tl_dtype");
    SafetensorsBuilder sb;
    add_layer_weights(sb, cfg, 0, 7200u, false, "model.layers.0.input_layernorm.weight");
    sb.add_f32("model.layers.0.input_layernorm.weight", {cfg.hidden_size},
               make_random_floats(static_cast<std::size_t>(cfg.hidden_size), 2u, 0.9f, 1.1f));
    sb.write_to(tmp.path() / "model.safetensors");
    auto reg = baryte::SafetensorsRegistry::open_file(tmp.path() / "model.safetensors");
    EXPECT_THROW((void)baryte::TransformerLayer::load_from_registry(cfg, 0, reg, stream.get()),
                 std::runtime_error);
  }

  // 4) Out-of-range layer_idx and KV cache / forward validation errors + moved-from rejection
  {
    TempDirGuard tmp("baryte_tl_valid");
    SafetensorsBuilder sb;
    add_layer_weights(sb, cfg, 0, 7300u);
    sb.write_to(tmp.path() / "model.safetensors");
    auto reg = baryte::SafetensorsRegistry::open_file(tmp.path() / "model.safetensors");

    EXPECT_THROW((void)baryte::TransformerLayer::load_from_registry(cfg, -1, reg, stream.get()),
                 std::runtime_error);
    EXPECT_THROW((void)baryte::TransformerLayer::load_from_registry(cfg, 1, reg, stream.get()),
                 std::runtime_error);

    auto layer = baryte::TransformerLayer::load_from_registry(cfg, 0, reg, stream.get());
    baryte::TransformerLayerWorkspace workspace;

    baryte::DeviceBuffer dummy_buf(static_cast<std::size_t>(2 * 4 * cfg.hidden_size) *
                                   sizeof(__half));

    // Mismatched batch_size in KV cache
    auto bad_batch_kv = baryte::ContiguousKVCache::from_model_config(cfg, 16, 1);
    EXPECT_THROW(layer.forward(dummy_buf.data_as<__half>(), dummy_buf.data_as<__half>(), nullptr, 2,
                               4, bad_batch_kv, cublas.get(), workspace, stream.get()),
                 std::runtime_error);

    // Mismatched num_kv_heads in KV cache
    baryte::ContiguousKVCache bad_heads_kv(baryte::ContiguousKVCacheConfig{
        .num_layers = 1,
        .batch_size = 1,
        .max_seq_len = 16,
        .num_kv_heads = cfg.num_key_value_heads + 1,
        .head_dim = cfg.head_dim,
    });
    EXPECT_THROW(layer.forward(dummy_buf.data_as<__half>(), dummy_buf.data_as<__half>(), nullptr, 1,
                               4, bad_heads_kv, cublas.get(), workspace, stream.get()),
                 std::runtime_error);

    // Mismatched head_dim in KV cache
    baryte::ContiguousKVCache bad_dim_kv(baryte::ContiguousKVCacheConfig{
        .num_layers = 1,
        .batch_size = 1,
        .max_seq_len = 16,
        .num_kv_heads = cfg.num_key_value_heads,
        .head_dim = cfg.head_dim + 8,
    });
    EXPECT_THROW(layer.forward(dummy_buf.data_as<__half>(), dummy_buf.data_as<__half>(), nullptr, 1,
                               4, bad_dim_kv, cublas.get(), workspace, stream.get()),
                 std::runtime_error);

    // Null cublas handle
    auto ok_kv = baryte::ContiguousKVCache::from_model_config(cfg, 16, 1);
    EXPECT_THROW(layer.forward(dummy_buf.data_as<__half>(), dummy_buf.data_as<__half>(), nullptr, 1,
                               4, ok_kv, nullptr, workspace, stream.get()),
                 std::runtime_error);

    // Moved-from layer throws
    baryte::TransformerLayer moved_layer(std::move(layer));
    EXPECT_EQ(layer.weight_bytes(), 0u);
    EXPECT_THROW(layer.forward(dummy_buf.data_as<__half>(), dummy_buf.data_as<__half>(), nullptr, 1,
                               4, ok_kv, cublas.get(), workspace, stream.get()),
                 std::runtime_error);
  }
}

TEST(TransformerLayerTest, Bf16WeightsMatchFp16BitwiseAndRejectOutOfRange) {
  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;

  const std::string cfg_json = R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 48,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 64
  })";
  const auto cfg = baryte::ModelConfig::from_json_string(cfg_json);

  // Build an F16 checkpoint and an identical BF16 checkpoint from BF16-representable values.
  auto make_bf16_pair = [](std::size_t elems, std::uint32_t seed, float low, float high) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(low, high);
    std::vector<std::uint16_t> bf16(elems);
    std::vector<__half> f16(elems);
    for (std::size_t i = 0; i < elems; ++i) {
      const float v = dist(rng);
      std::uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      bf16[i] = static_cast<std::uint16_t>(bits >> 16u);
      const std::uint16_t f16_bits = baryte::bf16_bits_to_f16_bits_checked(bf16[i], "init", i);
      std::memcpy(&f16[i], &f16_bits, sizeof(f16_bits));
    }
    return std::make_pair(std::move(f16), std::move(bf16));
  };

  SafetensorsBuilder sb_f16;
  SafetensorsBuilder sb_bf16;
  auto add_both = [&](const std::string& name, std::vector<std::int64_t> shape, std::uint32_t seed,
                      float low, float high) {
    std::size_t elems = 1;
    for (const std::int64_t d : shape) {
      elems *= static_cast<std::size_t>(d);
    }
    auto [f16, bf16] = make_bf16_pair(elems, seed, low, high);
    sb_f16.add_f16(name, shape, f16);
    sb_bf16.add_bf16(name, std::move(shape), bf16);
  };

  const std::int64_t h = cfg.hidden_size;
  const std::int64_t q_dim = cfg.q_dim();
  const std::int64_t kv_dim = cfg.kv_dim();
  const std::string p = "model.layers.0.";
  add_both(p + "input_layernorm.weight", {h}, 8001u, 0.9f, 1.1f);
  add_both(p + "post_attention_layernorm.weight", {h}, 8002u, 0.9f, 1.1f);
  add_both(p + "self_attn.q_proj.weight", {q_dim, h}, 8003u, -0.05f, 0.05f);
  add_both(p + "self_attn.k_proj.weight", {kv_dim, h}, 8004u, -0.05f, 0.05f);
  add_both(p + "self_attn.v_proj.weight", {kv_dim, h}, 8005u, -0.05f, 0.05f);
  add_both(p + "self_attn.o_proj.weight", {h, q_dim}, 8006u, -0.05f, 0.05f);
  add_both(p + "self_attn.q_norm.weight", {cfg.q_norm_dim()}, 8007u, 0.9f, 1.1f);
  add_both(p + "self_attn.k_norm.weight", {cfg.k_norm_dim()}, 8008u, 0.9f, 1.1f);
  add_both(p + "mlp.gate.weight", {cfg.num_experts, h}, 8009u, -0.05f, 0.05f);
  for (int e = 0; e < cfg.num_experts; ++e) {
    const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
    const std::uint32_t s = 8100u + static_cast<std::uint32_t>(e * 10);
    add_both(ep + "gate_proj.weight", {cfg.moe_intermediate_size, h}, s + 1u, -0.05f, 0.05f);
    add_both(ep + "up_proj.weight", {cfg.moe_intermediate_size, h}, s + 2u, -0.05f, 0.05f);
    add_both(ep + "down_proj.weight", {h, cfg.moe_intermediate_size}, s + 3u, -0.05f, 0.05f);
  }

  TempDirGuard tmp("baryte_tl_bf16");
  sb_f16.write_to(tmp.path() / "f16.safetensors");
  sb_bf16.write_to(tmp.path() / "bf16.safetensors");

  auto reg_f16 = baryte::SafetensorsRegistry::open_file(tmp.path() / "f16.safetensors");
  auto reg_bf16 = baryte::SafetensorsRegistry::open_file(tmp.path() / "bf16.safetensors");
  auto layer_f16 = baryte::TransformerLayer::load_from_registry(cfg, 0, reg_f16, stream.get());
  auto layer_bf16 = baryte::TransformerLayer::load_from_registry(cfg, 0, reg_bf16, stream.get());

  constexpr std::int64_t kBatch = 2;
  constexpr std::int64_t kSeq = 4;
  auto kv_f16 = baryte::ContiguousKVCache::from_model_config(cfg, 16, kBatch);
  auto kv_bf16 = baryte::ContiguousKVCache::from_model_config(cfg, 16, kBatch);
  baryte::TransformerLayerWorkspace ws;

  const auto h_in =
      make_random_halfs(static_cast<std::size_t>(kBatch * kSeq * h), 8500u, -0.5f, 0.5f);
  auto d_in = upload_vec(h_in, stream.get());
  baryte::DeviceBuffer d_out_f16(h_in.size() * sizeof(__half));
  baryte::DeviceBuffer d_out_bf16(h_in.size() * sizeof(__half));

  layer_f16.forward(d_in.data_as<__half>(), d_out_f16.data_as<__half>(), nullptr, kBatch, kSeq,
                    kv_f16, cublas.get(), ws, stream.get());
  layer_bf16.forward(d_in.data_as<__half>(), d_out_bf16.data_as<__half>(), nullptr, kBatch, kSeq,
                     kv_bf16, cublas.get(), ws, stream.get());

  const auto h_out_f16 = download_vec<__half>(d_out_f16, h_in.size(), stream.get());
  const auto h_out_bf16 = download_vec<__half>(d_out_bf16, h_in.size(), stream.get());
  stream.synchronize();

  for (std::size_t i = 0; i < h_out_f16.size(); ++i) {
    EXPECT_EQ(half_bits(h_out_bf16[i]), half_bits(h_out_f16[i])) << "Mismatch at index " << i;
  }

  // Overflow (|w| = 65536 > 65504) and NaN in BF16 weights must fail loudly on load.
  for (std::uint16_t bad_bits : {static_cast<std::uint16_t>(0x4780u),   // +65536.0
                                 static_cast<std::uint16_t>(0xC780u),   // -65536.0
                                 static_cast<std::uint16_t>(0x7FC0u),   // NaN
                                 static_cast<std::uint16_t>(0x7F80u)})  // +Inf
  {
    SafetensorsBuilder sb_bad;
    add_layer_weights(sb_bad, cfg, 0, 8900u, false, p + "input_layernorm.weight");
    std::vector<std::uint16_t> bad_norm(static_cast<std::size_t>(h), 0x3F80u);  // 1.0 in BF16
    bad_norm[3] = bad_bits;
    sb_bad.add_bf16(p + "input_layernorm.weight", {h}, bad_norm);
    const auto bad_path = tmp.path() / ("bad_" + std::to_string(bad_bits) + ".safetensors");
    sb_bad.write_to(bad_path);
    auto bad_reg = baryte::SafetensorsRegistry::open_file(bad_path);
    EXPECT_THROW((void)baryte::TransformerLayer::load_from_registry(cfg, 0, bad_reg, stream.get()),
                 std::runtime_error);
  }
}

TEST(WorkspaceArenaTest, ScopesAlignmentAndBounds) {
  baryte::ArenaPlan plan;
  {
    baryte::ArenaPlan::Scope s1(plan);
    plan.alloc<std::uint8_t>(17);
    plan.alloc<float>(100);
  }
  {
    baryte::ArenaPlan::Scope s2(plan);
    plan.alloc<std::uint8_t>(1024);
  }
  EXPECT_EQ(plan.used_bytes(), 0u);
  EXPECT_EQ(plan.peak_bytes(), 1024u);

  baryte::WorkspaceArena arena(plan.peak_bytes());
  EXPECT_EQ(arena.capacity_bytes(), 1024u);

  void* p_first = nullptr;
  {
    baryte::WorkspaceArena::Scope s1(arena);
    p_first = arena.alloc_bytes(17);
    void* p_second = arena.alloc_bytes(400);
    ASSERT_NE(p_first, nullptr);
    ASSERT_NE(p_second, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p_first) % 256u, 0u);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p_second) % 256u, 0u);
    EXPECT_GE(static_cast<std::uint8_t*>(p_second) - static_cast<std::uint8_t*>(p_first), 256);
    // Reallocating while scoped must fail loudly to avoid dangling pointers.
    EXPECT_THROW(arena.reserve(4096), std::runtime_error);
  }
  EXPECT_EQ(arena.used_bytes(), 0u);
  {
    baryte::WorkspaceArena::Scope s2(arena);
    void* p_reused = arena.alloc_bytes(1024);
    EXPECT_EQ(p_reused, p_first);
    EXPECT_THROW(static_cast<void>(arena.alloc_bytes(1)), std::runtime_error);
  }
  EXPECT_EQ(arena.peak_bytes(), plan.peak_bytes());
}

TEST(TransformerLayerTest, WorkspaceArenaReducesVramAndFusedQkvRopeCacheWork) {
  // 1) Verify realistic VRAM savings vs disjoint D1.6 workspace across OLMoE, Qwen3-MoE, and mixed
  const auto olmoe_cfg = baryte::ModelConfig::from_json_string(R"({
    "model_type": "olmoe",
    "vocab_size": 50304,
    "hidden_size": 2048,
    "intermediate_size": 1024,
    "num_hidden_layers": 16,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "num_experts": 64,
    "num_experts_per_tok": 8,
    "norm_topk_prob": false,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 4096
  })");
  const auto qwen3_cfg = baryte::ModelConfig::from_json_string(R"({
    "model_type": "qwen3_moe",
    "vocab_size": 151936,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "moe_intermediate_size": 768,
    "num_hidden_layers": 48,
    "num_attention_heads": 32,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "norm_topk_prob": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 40960
  })");

  for (const auto& cfg : {olmoe_cfg, qwen3_cfg}) {
    constexpr std::int64_t kToks = 512;
    baryte::TransformerLayerWorkspace ws;
    ws.ensure_capacity(cfg, kToks);
    const std::size_t arena_bytes = ws.workspace_bytes();
    const std::size_t disjoint_bytes =
        baryte::TransformerLayerWorkspace::disjoint_equivalent_bytes(cfg, kToks);
    EXPECT_EQ(ws.moe_workspace.device_bytes(), 0u);
    EXPECT_GT(arena_bytes, 0u);
    EXPECT_LT(arena_bytes, disjoint_bytes);
    // Expect > 50% VRAM reduction on both OLMoE-1B-7B and Qwen3-30B-A3B.
    const double reduction_ratio = 1.0 - static_cast<double>(arena_bytes) /
                                             static_cast<double>(disjoint_bytes);
    EXPECT_GT(reduction_ratio, 0.50);
  }

  // 2) Verify fused QKV layout, partial bias handling, RopeCache bitwise parity vs on-the-fly,
  //    and fail-loudly guards for Phase 2-5 unimplemented modes.
  TempDirGuard tmp("baryte_tl_d17");
  const auto small_cfg = baryte::ModelConfig::from_json_string(R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 48,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": true,
    "attention_bias": false,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 32
  })");

  SafetensorsBuilder sb;
  add_layer_weights(sb, small_cfg, 0, 9500u, /*include_attention_bias=*/false);
  // Add only Q bias to test partial-bias zero-fill packing into fused b_qkv.
  sb.add_f16("model.layers.0.self_attn.q_proj.bias", {small_cfg.q_dim()},
             make_random_halfs(static_cast<std::size_t>(small_cfg.q_dim()), 9555u, -0.05f, 0.05f));
  sb.write_to(tmp.path() / "model.safetensors");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  auto reg = baryte::SafetensorsRegistry::open_file(tmp.path() / "model.safetensors");
  auto layer = baryte::TransformerLayer::load_from_registry(small_cfg, 0, reg, stream.get());

  EXPECT_EQ(layer.attention_weights().qkv_proj.out_features(),
            small_cfg.q_dim() + 2 * small_cfg.kv_dim());
  EXPECT_EQ(layer.attention_weights().qkv_proj.in_features(), small_cfg.hidden_size);
  EXPECT_TRUE(layer.attention_weights().qkv_proj.has_bias());

  constexpr std::int64_t kBatch = 2;
  constexpr std::int64_t kSeq = 5;
  const auto h_in = make_random_halfs(
      static_cast<std::size_t>(kBatch * kSeq * small_cfg.hidden_size), 9600u, -0.5f, 0.5f);
  auto d_in = upload_vec(h_in, stream.get());
  baryte::DeviceBuffer d_out_otf(h_in.size() * sizeof(__half));
  baryte::DeviceBuffer d_out_tbl(h_in.size() * sizeof(__half));

  auto kv_otf = baryte::ContiguousKVCache::from_model_config(small_cfg, 32, kBatch);
  auto kv_tbl = baryte::ContiguousKVCache::from_model_config(small_cfg, 32, kBatch);
  baryte::TransformerLayerWorkspace ws;

  const auto rope_cache = baryte::RopeCache::build(
      small_cfg.max_position_embeddings, small_cfg.head_dim, small_cfg.rope_theta, stream.get());
  const auto batch = baryte::ForwardBatch::contiguous(kBatch, kSeq);
  auto ctx_otf = baryte::AttentionContext::from_contiguous_kv(kv_otf);
  auto ctx_tbl = baryte::AttentionContext::from_contiguous_kv(kv_tbl, rope_cache.view());

  layer.forward(d_in.data_as<__half>(), d_out_otf.data_as<__half>(), batch, ctx_otf, cublas.get(),
                ws, stream.get());
  layer.forward(d_in.data_as<__half>(), d_out_tbl.data_as<__half>(), batch, ctx_tbl, cublas.get(),
                ws, stream.get());

  const auto h_otf = download_vec<__half>(d_out_otf, h_in.size(), stream.get());
  const auto h_tbl = download_vec<__half>(d_out_tbl, h_in.size(), stream.get());
  stream.synchronize();

  for (std::size_t i = 0; i < h_otf.size(); ++i) {
    EXPECT_EQ(half_bits(h_tbl[i]), half_bits(h_otf[i])) << "RopeCache vs OTF bit mismatch at " << i;
  }

  // Unsupported Phase 4/5 modes and RoPE table overflow must fail loudly
  baryte::ForwardBatch ragged_batch = batch;
  ragged_batch.is_ragged = true;
  EXPECT_THROW(layer.forward(d_in.data_as<__half>(), d_out_tbl.data_as<__half>(), ragged_batch,
                             ctx_tbl, cublas.get(), ws, stream.get()),
               std::runtime_error);

  baryte::AttentionContext paged_ctx = ctx_tbl;
  paged_ctx.kv_backend = baryte::KVBackend::Paged;
  EXPECT_THROW(layer.forward(d_in.data_as<__half>(), d_out_tbl.data_as<__half>(), batch, paged_ctx,
                             cublas.get(), ws, stream.get()),
               std::runtime_error);

  baryte::AttentionContext int4_ctx = ctx_tbl;
  int4_ctx.kv_dtype = baryte::KVDType::INT4_KIVI;
  EXPECT_THROW(layer.forward(d_in.data_as<__half>(), d_out_tbl.data_as<__half>(), batch, int4_ctx,
                             cublas.get(), ws, stream.get()),
               std::runtime_error);

  const auto tiny_rope = baryte::RopeCache::build(4, small_cfg.head_dim, small_cfg.rope_theta,
                                                  stream.get());
  auto kv_small = baryte::ContiguousKVCache::from_model_config(small_cfg, 32, kBatch);
  auto short_rope_ctx = baryte::AttentionContext::from_contiguous_kv(kv_small, tiny_rope.view());
  EXPECT_THROW(layer.forward(d_in.data_as<__half>(), d_out_tbl.data_as<__half>(), batch,
                             short_rope_ctx, cublas.get(), ws, stream.get()),
               std::runtime_error);
}

namespace {

void expect_w4a16_token_parity(const std::vector<__half>& actual,
                               const std::vector<__half>& reference, std::int64_t hidden_size,
                               const std::string& label, double max_rel_rmse_tol = 3e-3,
                               double atol = 2e-3, double rtol = 5e-3,
                               double min_cos_sim = 0.9998) {
  ASSERT_EQ(actual.size(), reference.size());
  ASSERT_FALSE(actual.empty());
  ASSERT_GT(hidden_size, 0);
  ASSERT_EQ(actual.size() % static_cast<std::size_t>(hidden_size), 0u);

  const std::size_t h_sz = static_cast<std::size_t>(hidden_size);
  const std::size_t num_tokens = actual.size() / h_sz;
  double max_rel_rmse = 0.0;
  std::size_t elem_violations = 0;
  double max_ratio = 0.0;
  double dot = 0.0;
  double norm_a = 0.0;
  double norm_r = 0.0;

  for (std::size_t t = 0; t < num_tokens; ++t) {
    const std::size_t base = t * h_sz;
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (std::size_t d = 0; d < h_sz; ++d) {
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
    const double rmse_t = std::sqrt(sq_err / static_cast<double>(h_sz));
    const double rms_t = std::sqrt(sq_ref / static_cast<double>(h_sz));
    const double rel_rmse_t = rmse_t / (std::max)(rms_t, 1e-6);
    max_rel_rmse = (std::max)(max_rel_rmse, rel_rmse_t);

    for (std::size_t d = 0; d < h_sz; ++d) {
      const double a = static_cast<double>(__half2float(actual[base + d]));
      const double r = static_cast<double>(__half2float(reference[base + d]));
      const double abs_diff = std::abs(a - r);
      const double bound = atol + rtol * (std::max)(std::abs(r), rms_t);
      if (abs_diff > bound) {
        ++elem_violations;
      }
      max_ratio = (std::max)(max_ratio, abs_diff / bound);
    }
  }

  double cos_sim = 1.0;
  if (norm_a == 0.0 && norm_r == 0.0) {
    cos_sim = 1.0;
  } else if (norm_a == 0.0 || norm_r == 0.0) {
    cos_sim = 0.0;
  } else {
    cos_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_r));
  }

  EXPECT_LE(max_rel_rmse, max_rel_rmse_tol) << label;
  EXPECT_EQ(elem_violations, 0u) << label << " (max_ratio=" << max_ratio << ")";
  EXPECT_GE(cos_sim, min_cos_sim) << label;
}

struct QuantizedMatrixPack {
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

QuantizedMatrixPack make_quantized_matrix(std::int64_t out_features, std::int64_t in_features,
                                          bool has_zero_point, std::uint32_t seed,
                                          float scale_low = 0.004f, float scale_high = 0.012f) {
  const auto shape = baryte::kernels::compute_w4a16_packed_shape(
      out_features, in_features, baryte::kernels::kW4A16GroupSize);
  QuantizedMatrixPack pack;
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

void add_packed_linear_to_builder(SafetensorsBuilder& sb, const std::string& prefix,
                                  const QuantizedMatrixPack& pack, bool has_zero_point,
                                  bool keep_fp16) {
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

struct MatchedLayerSetup {
  baryte::W4A16QuantConfig quant_cfg;
  baryte::TransformerLayer w4a16_layer;
  baryte::TransformerLayer fp16_ref_layer;
};

MatchedLayerSetup build_matched_w4a16_and_fp16_layers(
    const baryte::ModelConfig& cfg, int layer_idx, baryte::WeightFormat weight_format,
    bool interleaved_gate_up, const std::vector<std::string>& fp16_modules,
    bool include_attention_bias, std::uint32_t seed_base, cudaStream_t stream) {
  const bool has_zp = (weight_format == baryte::WeightFormat::W4A16_ASYM);
  const std::string method_str = has_zp ? "w4a16_asym" : "w4a16_sym";

  std::ostringstream qj;
  qj << "{\n"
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
     << "  \"fp16_modules\": [";
  for (std::size_t i = 0; i < fp16_modules.size(); ++i) {
    if (i > 0) qj << ", ";
    qj << "\"" << fp16_modules[i] << "\"";
  }
  qj << "]\n}\n";

  const baryte::W4A16QuantConfig qcfg = baryte::W4A16QuantConfig::from_json_string(qj.str());
  auto is_fp16 = [&](const std::string& mod_name) {
    if (qcfg.is_module_fp16(mod_name)) {
      return true;
    }
    for (const std::string& entry : qcfg.fp16_modules) {
      if (entry == "self_attn" && mod_name.find(".self_attn.") != std::string::npos) {
        return true;
      }
      if (entry == "experts" && mod_name.find(".mlp.experts.") != std::string::npos) {
        return true;
      }
    }
    return false;
  };

  SafetensorsBuilder sb_w4;
  sb_w4.set_metadata("baryte_format", "baryte_w4a16_v1");
  sb_w4.set_metadata("baryte_quant_method", method_str);
  SafetensorsBuilder sb_f16;

  const std::string prefix = "model.layers." + std::to_string(layer_idx) + ".";
  const std::int64_t h = cfg.hidden_size;
  const std::int64_t q_dim = cfg.q_dim();
  const std::int64_t kv_dim = cfg.kv_dim();
  const std::int64_t qkv_dim = q_dim + 2 * kv_dim;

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

  add_both_f16(prefix + "input_layernorm.weight", {h}, seed_base + 1u, 0.9f, 1.1f);
  add_both_f16(prefix + "post_attention_layernorm.weight", {h}, seed_base + 2u, 0.9f, 1.1f);
  add_both_f16(prefix + "self_attn.q_norm.weight", {cfg.q_norm_dim()}, seed_base + 3u, 0.9f, 1.1f);
  add_both_f16(prefix + "self_attn.k_norm.weight", {cfg.k_norm_dim()}, seed_base + 4u, 0.9f, 1.1f);

  // QKV projection: packed fused in W4 checkpoint, separate q/k/v in FP16 reference checkpoint
  const auto qkv_pack = make_quantized_matrix(qkv_dim, h, has_zp, seed_base + 10u);
  add_packed_linear_to_builder(sb_w4, prefix + "self_attn.qkv_proj", qkv_pack, has_zp,
                               is_fp16(prefix + "self_attn.qkv_proj"));
  const std::size_t q_elems = static_cast<std::size_t>(q_dim * h);
  const std::size_t kv_elems = static_cast<std::size_t>(kv_dim * h);
  sb_f16.add_f16(prefix + "self_attn.q_proj.weight", {q_dim, h},
                 std::vector<__half>(qkv_pack.dequant_f16.begin(),
                                     qkv_pack.dequant_f16.begin() + static_cast<std::ptrdiff_t>(q_elems)));
  sb_f16.add_f16(prefix + "self_attn.k_proj.weight", {kv_dim, h},
                 std::vector<__half>(
                     qkv_pack.dequant_f16.begin() + static_cast<std::ptrdiff_t>(q_elems),
                     qkv_pack.dequant_f16.begin() + static_cast<std::ptrdiff_t>(q_elems + kv_elems)));
  sb_f16.add_f16(
      prefix + "self_attn.v_proj.weight", {kv_dim, h},
      std::vector<__half>(
          qkv_pack.dequant_f16.begin() + static_cast<std::ptrdiff_t>(q_elems + kv_elems),
          qkv_pack.dequant_f16.end()));

  const auto o_pack = make_quantized_matrix(h, q_dim, has_zp, seed_base + 11u);
  add_packed_linear_to_builder(sb_w4, prefix + "self_attn.o_proj", o_pack, has_zp,
                               is_fp16(prefix + "self_attn.o_proj"));
  sb_f16.add_f16(prefix + "self_attn.o_proj.weight", {h, q_dim}, o_pack.dequant_f16);

  if (include_attention_bias) {
    const auto qb = make_random_halfs(static_cast<std::size_t>(q_dim), seed_base + 12u, -0.02f, 0.02f);
    const auto kb = make_random_halfs(static_cast<std::size_t>(kv_dim), seed_base + 13u, -0.02f, 0.02f);
    const auto vb = make_random_halfs(static_cast<std::size_t>(kv_dim), seed_base + 14u, -0.02f, 0.02f);
    std::vector<__half> qkv_b;
    qkv_b.reserve(static_cast<std::size_t>(qkv_dim));
    qkv_b.insert(qkv_b.end(), qb.begin(), qb.end());
    qkv_b.insert(qkv_b.end(), kb.begin(), kb.end());
    qkv_b.insert(qkv_b.end(), vb.begin(), vb.end());
    sb_w4.add_f16(prefix + "self_attn.qkv_proj.bias", {qkv_dim}, qkv_b);
    sb_f16.add_f16(prefix + "self_attn.q_proj.bias", {q_dim}, qb);
    sb_f16.add_f16(prefix + "self_attn.k_proj.bias", {kv_dim}, kb);
    sb_f16.add_f16(prefix + "self_attn.v_proj.bias", {kv_dim}, vb);
    add_both_f16(prefix + "self_attn.o_proj.bias", {h}, seed_base + 15u, -0.02f, 0.02f);
  }

  if (cfg.is_moe_layer(layer_idx)) {
    const auto router_pack =
        make_quantized_matrix(cfg.num_experts, h, has_zp, seed_base + 20u, 0.01f, 0.03f);
    add_packed_linear_to_builder(sb_w4, prefix + "mlp.gate", router_pack, has_zp,
                                 is_fp16(prefix + "mlp.gate"));
    sb_f16.add_f16(prefix + "mlp.gate.weight", {cfg.num_experts, h}, router_pack.dequant_f16);

    const std::int64_t i_moe = cfg.moe_intermediate_size;
    const std::int64_t e_cnt = cfg.num_experts;
    const auto g_shape = baryte::kernels::compute_w4a16_packed_shape(
        i_moe, h, baryte::kernels::kW4A16GroupSize);
    const auto gu_shape = baryte::kernels::compute_w4a16_packed_shape(
        2 * i_moe, h, baryte::kernels::kW4A16GroupSize);
    const auto d_shape = baryte::kernels::compute_w4a16_packed_shape(
        h, i_moe, baryte::kernels::kW4A16GroupSize);

    const bool gu_fp16 = is_fp16(interleaved_gate_up ? (prefix + "mlp.experts.gate_up_proj")
                                                     : (prefix + "mlp.experts.gate_proj"));
    const bool down_fp16 = is_fp16(prefix + "mlp.experts.down_proj");

    std::vector<std::uint32_t> stack_gate_qw, stack_up_qw, stack_gu_qw, stack_down_qw;
    std::vector<__half> stack_gate_sc, stack_up_sc, stack_gu_sc, stack_down_sc;
    std::vector<std::uint32_t> stack_gate_qz, stack_up_qz, stack_gu_qz, stack_down_qz;
    std::vector<__half> stack_gate_f16, stack_up_f16, stack_gu_f16, stack_down_f16;

    for (int e = 0; e < cfg.num_experts; ++e) {
      const std::uint32_t eseed = seed_base + 100u + static_cast<std::uint32_t>(e * 10);
      const std::string ep = prefix + "mlp.experts." + std::to_string(e) + ".";
      const auto gp = make_quantized_matrix(i_moe, h, has_zp, eseed + 1u);
      const auto up = make_quantized_matrix(i_moe, h, has_zp, eseed + 2u);
      const auto dp = make_quantized_matrix(h, i_moe, has_zp, eseed + 3u);

      sb_f16.add_f16(ep + "gate_proj.weight", {i_moe, h}, gp.dequant_f16);
      sb_f16.add_f16(ep + "up_proj.weight", {i_moe, h}, up.dequant_f16);
      sb_f16.add_f16(ep + "down_proj.weight", {h, i_moe}, dp.dequant_f16);

      if (interleaved_gate_up) {
        if (gu_fp16) {
          std::vector<__half> gu_f16(static_cast<std::size_t>(2 * i_moe * h));
          baryte::kernels::interleave_gate_up_rows_cpu(gp.dequant_f16.data(), up.dequant_f16.data(),
                                                       gu_f16.data(), i_moe, h);
          stack_gu_f16.insert(stack_gu_f16.end(), gu_f16.begin(), gu_f16.end());
        } else {
          std::vector<std::uint8_t> gu_q(static_cast<std::size_t>(2 * i_moe * h));
          std::vector<__half> gu_s(static_cast<std::size_t>(2 * i_moe * g_shape.num_groups));
          std::vector<std::uint8_t> gu_z(
              has_zp ? static_cast<std::size_t>(2 * i_moe * g_shape.num_groups) : 0u);
          baryte::kernels::interleave_gate_up_rows_cpu(gp.q_nk.data(), up.q_nk.data(), gu_q.data(),
                                                       i_moe, h);
          baryte::kernels::interleave_gate_up_rows_cpu(gp.scales_ng.data(), up.scales_ng.data(),
                                                       gu_s.data(), i_moe, g_shape.num_groups);
          if (has_zp) {
            baryte::kernels::interleave_gate_up_rows_cpu(gp.zeros_ng.data(), up.zeros_ng.data(),
                                                         gu_z.data(), i_moe, g_shape.num_groups);
          }
          std::vector<std::uint32_t> qw(static_cast<std::size_t>(gu_shape.qweight_words));
          std::vector<__half> sc(static_cast<std::size_t>(gu_shape.scales_elems));
          std::vector<std::uint32_t> qz(
              has_zp ? static_cast<std::size_t>(gu_shape.zeros_words) : 0u);
          baryte::kernels::pack_w4a16_cpu(
              gu_q.data(), gu_s.data(), has_zp ? gu_z.data() : nullptr, 2 * i_moe, h,
              baryte::kernels::kW4A16GroupSize, has_zp, qw.data(), sc.data(),
              has_zp ? qz.data() : nullptr);
          stack_gu_qw.insert(stack_gu_qw.end(), qw.begin(), qw.end());
          stack_gu_sc.insert(stack_gu_sc.end(), sc.begin(), sc.end());
          if (has_zp) {
            stack_gu_qz.insert(stack_gu_qz.end(), qz.begin(), qz.end());
          }
        }
      } else {
        if (gu_fp16) {
          stack_gate_f16.insert(stack_gate_f16.end(), gp.dequant_f16.begin(), gp.dequant_f16.end());
          stack_up_f16.insert(stack_up_f16.end(), up.dequant_f16.begin(), up.dequant_f16.end());
        } else {
          stack_gate_qw.insert(stack_gate_qw.end(), gp.qweight.begin(), gp.qweight.end());
          stack_gate_sc.insert(stack_gate_sc.end(), gp.scales.begin(), gp.scales.end());
          stack_up_qw.insert(stack_up_qw.end(), up.qweight.begin(), up.qweight.end());
          stack_up_sc.insert(stack_up_sc.end(), up.scales.begin(), up.scales.end());
          if (has_zp) {
            stack_gate_qz.insert(stack_gate_qz.end(), gp.qzeros.begin(), gp.qzeros.end());
            stack_up_qz.insert(stack_up_qz.end(), up.qzeros.begin(), up.qzeros.end());
          }
        }
      }

      if (down_fp16) {
        stack_down_f16.insert(stack_down_f16.end(), dp.dequant_f16.begin(), dp.dequant_f16.end());
      } else {
        stack_down_qw.insert(stack_down_qw.end(), dp.qweight.begin(), dp.qweight.end());
        stack_down_sc.insert(stack_down_sc.end(), dp.scales.begin(), dp.scales.end());
        if (has_zp) {
          stack_down_qz.insert(stack_down_qz.end(), dp.qzeros.begin(), dp.qzeros.end());
        }
      }
    }

    if (interleaved_gate_up) {
      if (gu_fp16) {
        sb_w4.add_f16(prefix + "mlp.experts.gate_up_proj.weight", {e_cnt, 2 * i_moe, h},
                      stack_gu_f16);
      } else {
        sb_w4.add_u32_as_i32(prefix + "mlp.experts.gate_up_proj.qweight",
                             {e_cnt, gu_shape.num_n_tiles, gu_shape.num_k_tiles,
                              baryte::kernels::kW4A16WordsPerTile},
                             stack_gu_qw);
        sb_w4.add_f16(prefix + "mlp.experts.gate_up_proj.scales",
                      {e_cnt, gu_shape.num_n_tiles, gu_shape.num_groups,
                       baryte::kernels::kW4A16ScalesPerTile},
                      stack_gu_sc);
        if (has_zp) {
          sb_w4.add_u32_as_i32(prefix + "mlp.experts.gate_up_proj.qzeros",
                               {e_cnt, gu_shape.num_n_tiles, gu_shape.num_groups,
                                baryte::kernels::kW4A16ZeroWordsPerTile},
                               stack_gu_qz);
        }
      }
    } else {
      if (gu_fp16) {
        sb_w4.add_f16(prefix + "mlp.experts.gate_proj.weight", {e_cnt, i_moe, h}, stack_gate_f16);
        sb_w4.add_f16(prefix + "mlp.experts.up_proj.weight", {e_cnt, i_moe, h}, stack_up_f16);
      } else {
        sb_w4.add_u32_as_i32(prefix + "mlp.experts.gate_proj.qweight",
                             {e_cnt, g_shape.num_n_tiles, g_shape.num_k_tiles,
                              baryte::kernels::kW4A16WordsPerTile},
                             stack_gate_qw);
        sb_w4.add_f16(prefix + "mlp.experts.gate_proj.scales",
                      {e_cnt, g_shape.num_n_tiles, g_shape.num_groups,
                       baryte::kernels::kW4A16ScalesPerTile},
                      stack_gate_sc);
        sb_w4.add_u32_as_i32(prefix + "mlp.experts.up_proj.qweight",
                             {e_cnt, g_shape.num_n_tiles, g_shape.num_k_tiles,
                              baryte::kernels::kW4A16WordsPerTile},
                             stack_up_qw);
        sb_w4.add_f16(prefix + "mlp.experts.up_proj.scales",
                      {e_cnt, g_shape.num_n_tiles, g_shape.num_groups,
                       baryte::kernels::kW4A16ScalesPerTile},
                      stack_up_sc);
        if (has_zp) {
          sb_w4.add_u32_as_i32(prefix + "mlp.experts.gate_proj.qzeros",
                               {e_cnt, g_shape.num_n_tiles, g_shape.num_groups,
                                baryte::kernels::kW4A16ZeroWordsPerTile},
                               stack_gate_qz);
          sb_w4.add_u32_as_i32(prefix + "mlp.experts.up_proj.qzeros",
                               {e_cnt, g_shape.num_n_tiles, g_shape.num_groups,
                                baryte::kernels::kW4A16ZeroWordsPerTile},
                               stack_up_qz);
        }
      }
    }

    if (down_fp16) {
      sb_w4.add_f16(prefix + "mlp.experts.down_proj.weight", {e_cnt, h, i_moe}, stack_down_f16);
    } else {
      sb_w4.add_u32_as_i32(prefix + "mlp.experts.down_proj.qweight",
                           {e_cnt, d_shape.num_n_tiles, d_shape.num_k_tiles,
                            baryte::kernels::kW4A16WordsPerTile},
                           stack_down_qw);
      sb_w4.add_f16(prefix + "mlp.experts.down_proj.scales",
                    {e_cnt, d_shape.num_n_tiles, d_shape.num_groups,
                     baryte::kernels::kW4A16ScalesPerTile},
                    stack_down_sc);
      if (has_zp) {
        sb_w4.add_u32_as_i32(prefix + "mlp.experts.down_proj.qzeros",
                             {e_cnt, d_shape.num_n_tiles, d_shape.num_groups,
                              baryte::kernels::kW4A16ZeroWordsPerTile},
                             stack_down_qz);
      }
    }
  } else {
    const std::int64_t i_dense = cfg.intermediate_size;
    const auto gp = make_quantized_matrix(i_dense, h, has_zp, seed_base + 30u);
    const auto up = make_quantized_matrix(i_dense, h, has_zp, seed_base + 31u);
    const auto dp = make_quantized_matrix(h, i_dense, has_zp, seed_base + 32u);
    add_packed_linear_to_builder(sb_w4, prefix + "mlp.gate_proj", gp, has_zp,
                                 is_fp16(prefix + "mlp.gate_proj"));
    add_packed_linear_to_builder(sb_w4, prefix + "mlp.up_proj", up, has_zp,
                                 is_fp16(prefix + "mlp.up_proj"));
    add_packed_linear_to_builder(sb_w4, prefix + "mlp.down_proj", dp, has_zp,
                                 is_fp16(prefix + "mlp.down_proj"));
    sb_f16.add_f16(prefix + "mlp.gate_proj.weight", {i_dense, h}, gp.dequant_f16);
    sb_f16.add_f16(prefix + "mlp.up_proj.weight", {i_dense, h}, up.dequant_f16);
    sb_f16.add_f16(prefix + "mlp.down_proj.weight", {h, i_dense}, dp.dequant_f16);
  }

  TempDirGuard tmp("baryte_tl_w4a16");
  sb_w4.write_to(tmp.path() / "w4a16.safetensors");
  sb_f16.write_to(tmp.path() / "fp16.safetensors");

  auto reg_w4 = baryte::SafetensorsRegistry::open_file(tmp.path() / "w4a16.safetensors");
  auto reg_f16 = baryte::SafetensorsRegistry::open_file(tmp.path() / "fp16.safetensors");

  MatchedLayerSetup setup{};
  setup.quant_cfg = qcfg;
  setup.w4a16_layer = baryte::TransformerLayer::load_from_w4a16_registry(
      cfg, qcfg, layer_idx, reg_w4, stream);
  setup.fp16_ref_layer =
      baryte::TransformerLayer::load_from_registry(cfg, layer_idx, reg_f16, stream);
  return setup;
}

void verify_w4a16_layer_prefill_and_decode(
    const baryte::ModelConfig& cfg, int layer_idx, const baryte::TransformerLayer& w4_layer,
    const baryte::TransformerLayer& fp16_layer, cublasHandle_t cublas_handle,
    cudaStream_t stream, const std::string& label, std::uint32_t input_seed) {
  constexpr std::int64_t kBatch = 1;
  constexpr std::int64_t kPrefillSeq = 12;
  constexpr int kDecodeSteps = 3;
  const std::int64_t h = cfg.hidden_size;

  auto kv_w4 = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
  auto kv_f16 = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
  baryte::TransformerLayerWorkspace ws_w4;
  baryte::TransformerLayerWorkspace ws_f16;

  baryte::LayerTelemetry telem_w4{};
  baryte::LayerTelemetry telem_f16{};
  telem_w4.reset(layer_idx, cfg.is_moe_layer(layer_idx), cfg.num_experts);
  telem_f16.reset(layer_idx, cfg.is_moe_layer(layer_idx), cfg.num_experts);

  // Prefill (M = 12 -> Tensor-Core GEMM + Split-K)
  const auto h_prefill_in = make_random_halfs(
      static_cast<std::size_t>(kBatch * kPrefillSeq * h), input_seed, -0.5f, 0.5f);
  auto d_prefill_in = upload_vec(h_prefill_in, stream);
  baryte::DeviceBuffer d_prefill_out_w4(h_prefill_in.size() * sizeof(__half));
  baryte::DeviceBuffer d_prefill_out_f16(h_prefill_in.size() * sizeof(__half));

  w4_layer.forward(d_prefill_in.data_as<__half>(), d_prefill_out_w4.data_as<__half>(), nullptr,
                   kBatch, kPrefillSeq, kv_w4, cublas_handle, ws_w4, stream, &telem_w4);
  fp16_layer.forward(d_prefill_in.data_as<__half>(), d_prefill_out_f16.data_as<__half>(), nullptr,
                     kBatch, kPrefillSeq, kv_f16, cublas_handle, ws_f16, stream, &telem_f16);

  const auto h_prefill_w4 =
      download_vec<__half>(d_prefill_out_w4, h_prefill_in.size(), stream);
  const auto h_prefill_f16 =
      download_vec<__half>(d_prefill_out_f16, h_prefill_in.size(), stream);
  BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));

  expect_w4a16_token_parity(h_prefill_w4, h_prefill_f16, h, label + "_prefill");

  // Multi-step decode (M = 1 -> warp-specialized GEMV)
  for (int step = 0; step < kDecodeSteps; ++step) {
    const auto h_dec_in = make_random_halfs(
        static_cast<std::size_t>(kBatch * h), input_seed + 100u + static_cast<std::uint32_t>(step),
        -0.5f, 0.5f);
    auto d_dec_in = upload_vec(h_dec_in, stream);
    baryte::DeviceBuffer d_dec_w4(h_dec_in.size() * sizeof(__half));
    baryte::DeviceBuffer d_dec_f16(h_dec_in.size() * sizeof(__half));

    w4_layer.forward(d_dec_in.data_as<__half>(), d_dec_w4.data_as<__half>(), nullptr, kBatch, 1,
                     kv_w4, cublas_handle, ws_w4, stream, &telem_w4);
    fp16_layer.forward(d_dec_in.data_as<__half>(), d_dec_f16.data_as<__half>(), nullptr, kBatch, 1,
                       kv_f16, cublas_handle, ws_f16, stream, &telem_f16);

    const auto h_dec_w4 = download_vec<__half>(d_dec_w4, h_dec_in.size(), stream);
    const auto h_dec_f16 = download_vec<__half>(d_dec_f16, h_dec_in.size(), stream);
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));

    expect_w4a16_token_parity(h_dec_w4, h_dec_f16, h, label + "_decode_" + std::to_string(step));
  }

  EXPECT_EQ(telem_w4.layer_idx, telem_f16.layer_idx);
  EXPECT_EQ(telem_w4.is_moe, telem_f16.is_moe);
  EXPECT_EQ(telem_w4.routed_tokens, telem_f16.routed_tokens);
  EXPECT_EQ(telem_w4.expert_counts, telem_f16.expert_counts) << label;
  EXPECT_EQ(telem_w4.post_attn_residual.nonfinite_count, 0u);
  EXPECT_EQ(telem_w4.post_mlp_output.nonfinite_count, 0u);
  EXPECT_NEAR(telem_w4.post_attn_residual.rms(), telem_f16.post_attn_residual.rms(), 5e-3);
  EXPECT_NEAR(telem_w4.post_mlp_output.rms(), telem_f16.post_mlp_output.rms(), 5e-3);
}

}  // namespace

TEST(SwigluKernelTest, InterleavedParityAndValidation) {
  baryte::CudaStream stream;

  const std::vector<std::int64_t> row_counts = {1, 7, 19};
  const std::vector<std::int64_t> inter_sizes = {8, 64, 256};

  for (std::size_t r_idx = 0; r_idx < row_counts.size(); ++r_idx) {
    for (std::size_t i_idx = 0; i_idx < inter_sizes.size(); ++i_idx) {
      const std::int64_t rows = row_counts[r_idx];
      const std::int64_t inter = inter_sizes[i_idx];
      const std::uint32_t seed = 5100u + static_cast<std::uint32_t>(r_idx * 10 + i_idx);

      const auto h_in =
          make_random_halfs(static_cast<std::size_t>(rows * 2 * inter), seed, -1.5f, 1.5f);

      std::vector<__half> ref_out(static_cast<std::size_t>(rows * inter));
      const std::int64_t num_blocks = inter / 8;
      for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t b = 0; b < num_blocks; ++b) {
          for (std::int64_t j = 0; j < 8; ++j) {
            const float g =
                __half2float(h_in[static_cast<std::size_t>(r * 2 * inter + 16 * b + j)]);
            const float u =
                __half2float(h_in[static_cast<std::size_t>(r * 2 * inter + 16 * b + 8 + j)]);
            const float silu_g = g / (1.0f + std::exp(-g));
            ref_out[static_cast<std::size_t>(r * inter + 8 * b + j)] = __float2half_rn(silu_g * u);
          }
        }
      }

      auto d_in = upload_vec(h_in, stream.get());
      baryte::DeviceBuffer d_out(ref_out.size() * sizeof(__half));
      baryte::kernels::launch_swiglu_interleaved_f16(
          d_in.data_as<__half>(), d_out.data_as<__half>(), rows, inter, stream.get());
      const auto h_out = download_vec<__half>(d_out, ref_out.size(), stream.get());
      stream.synchronize();
      expect_fp16_parity(h_out, ref_out, 1e-3, 0.9999);
    }
  }

  // Unaligned scalar-fallback check (+1 half offset, non-overlapping)
  {
    constexpr std::int64_t kRows = 3;
    constexpr std::int64_t kInter = 16;
    const auto h_in = make_random_halfs(static_cast<std::size_t>(kRows * 2 * kInter), 5201u,
                                        -1.0f, 1.0f);
    baryte::DeviceBuffer d_in((h_in.size() + 2u) * sizeof(__half));
    baryte::DeviceBuffer d_out((static_cast<std::size_t>(kRows * kInter) + 2u) * sizeof(__half));
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(d_in.data_as<__half>() + 1, h_in.data(),
                                      h_in.size() * sizeof(__half), cudaMemcpyHostToDevice,
                                      stream.get()));
    baryte::kernels::launch_swiglu_interleaved_f16(
        d_in.data_as<__half>() + 1, d_out.data_as<__half>() + 1, kRows, kInter, stream.get());
    std::vector<__half> h_out(static_cast<std::size_t>(kRows * kInter));
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out.data_as<__half>() + 1,
                                      h_out.size() * sizeof(__half), cudaMemcpyDeviceToHost,
                                      stream.get()));
    stream.synchronize();
    expect_all_finite(h_out);
  }

  // No-op empty launch
  baryte::kernels::launch_swiglu_interleaved_f16(nullptr, nullptr, 0, 16, stream.get());
  stream.synchronize();

  // Error checks: intermediate_size % 8 != 0 and overlapping buffers
  baryte::DeviceBuffer d_buf(256 * sizeof(__half));
  baryte::DeviceBuffer d_other(256 * sizeof(__half));
  EXPECT_THROW(baryte::kernels::launch_swiglu_interleaved_f16(
                   d_buf.data_as<__half>(), d_other.data_as<__half>(), 2, 12, stream.get()),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_swiglu_interleaved_f16(
                   d_buf.data_as<__half>(), d_buf.data_as<__half>(), 2, 16, stream.get()),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_swiglu_interleaved_f16(
                   d_buf.data_as<__half>(), d_buf.data_as<__half>() + 8, 2, 16, stream.get()),
               std::runtime_error);
}

TEST(WeightsTest, StackedExpertWeightsExpertViewAndIsW4A16) {
  constexpr int kExperts = 3;
  constexpr std::int64_t kOut = 64;
  constexpr std::int64_t kIn = 128;

  // Empty check
  {
    baryte::StackedExpertWeights empty_sw{};
    EXPECT_FALSE(empty_sw.is_w4a16());
    EXPECT_THROW((void)empty_sw.expert_view(0), std::runtime_error);
  }

  // FP16
  {
    const std::size_t per_e = static_cast<std::size_t>(kOut * kIn);
    baryte::DeviceBuffer w_buf(static_cast<std::size_t>(kExperts) * per_e * sizeof(__half));
    baryte::StackedExpertWeights sw{};
    sw.format = baryte::WeightFormat::FP16;
    sw.num_experts = kExperts;
    sw.out_features = kOut;
    sw.in_features = kIn;
    sw.group_size = 0;
    sw.weight = std::move(w_buf);

    EXPECT_FALSE(sw.is_w4a16());
    for (int e = 0; e < kExperts; ++e) {
      const auto v = sw.expert_view(e);
      EXPECT_EQ(v.format, baryte::WeightFormat::FP16);
      EXPECT_TRUE(v.is_fp16());
      EXPECT_FALSE(v.is_w4a16());
      EXPECT_EQ(v.out_features, kOut);
      EXPECT_EQ(v.in_features, kIn);
      EXPECT_EQ(v.group_size, 0);
      EXPECT_EQ(v.fp16_weight(), sw.fp16_data() + static_cast<std::size_t>(e) * per_e);
      EXPECT_EQ(v.scales, nullptr);
      EXPECT_EQ(v.zeros, nullptr);
      EXPECT_EQ(v.bias, nullptr);
    }
    EXPECT_THROW((void)sw.expert_view(-1), std::runtime_error);
    EXPECT_THROW((void)sw.expert_view(kExperts), std::runtime_error);
  }

  // W4A16_SYM and W4A16_ASYM
  const auto shape = baryte::kernels::compute_w4a16_packed_shape(
      kOut, kIn, baryte::kernels::kW4A16GroupSize);
  for (const auto fmt : {baryte::WeightFormat::W4A16_SYM, baryte::WeightFormat::W4A16_ASYM}) {
    const bool has_zp = (fmt == baryte::WeightFormat::W4A16_ASYM);
    baryte::DeviceBuffer qw(static_cast<std::size_t>(kExperts * shape.qweight_words) *
                            sizeof(std::uint32_t));
    baryte::DeviceBuffer sc(static_cast<std::size_t>(kExperts * shape.scales_elems) * sizeof(__half));
    baryte::DeviceBuffer qz(
        has_zp ? static_cast<std::size_t>(kExperts * shape.zeros_words) * sizeof(std::uint32_t) : 0u);
    auto sw = baryte::StackedExpertWeights::make_w4a16(
        fmt, std::move(qw), std::move(sc), std::move(qz), kExperts, kOut, kIn,
        baryte::kernels::kW4A16GroupSize);

    EXPECT_TRUE(sw.is_w4a16());
    for (int e = 0; e < kExperts; ++e) {
      const auto v = sw.expert_view(e);
      EXPECT_EQ(v.format, fmt);
      EXPECT_TRUE(v.is_w4a16());
      EXPECT_FALSE(v.is_fp16());
      EXPECT_EQ(v.out_features, kOut);
      EXPECT_EQ(v.in_features, kIn);
      EXPECT_EQ(v.group_size, baryte::kernels::kW4A16GroupSize);
      EXPECT_EQ(v.weight,
                sw.weight.data_as<std::uint32_t>() +
                    static_cast<std::size_t>(e) * static_cast<std::size_t>(shape.qweight_words));
      EXPECT_EQ(v.scales,
                sw.scales.data_as<__half>() +
                    static_cast<std::size_t>(e) * static_cast<std::size_t>(shape.scales_elems));
      if (has_zp) {
        EXPECT_EQ(v.zeros,
                  sw.zeros.data_as<std::uint32_t>() +
                      static_cast<std::size_t>(e) * static_cast<std::size_t>(shape.zeros_words));
      } else {
        EXPECT_EQ(v.zeros, nullptr);
      }
      EXPECT_EQ(v.bias, nullptr);
    }
    EXPECT_THROW((void)sw.expert_view(-1), std::runtime_error);
    EXPECT_THROW((void)sw.expert_view(kExperts), std::runtime_error);
  }
}

TEST(TransformerLayerW4A16Test, OlmoeSymPrefillDecodeAndTelemetry) {
  const auto cfg = baryte::ModelConfig::from_json_string(R"({
    "model_type": "olmoe",
    "vocab_size": 128,
    "hidden_size": 128,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": false,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 64
  })");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  auto setup = build_matched_w4a16_and_fp16_layers(
      cfg, 0, baryte::WeightFormat::W4A16_SYM, /*interleaved_gate_up=*/false,
      {"embed_tokens", "lm_head", "router"}, /*include_attention_bias=*/false, 11000u,
      stream.get());

  EXPECT_TRUE(setup.w4a16_layer.has_w4a16_weights());
  EXPECT_FALSE(setup.fp16_ref_layer.has_w4a16_weights());
  EXPECT_LT(setup.w4a16_layer.weight_bytes(), setup.fp16_ref_layer.weight_bytes());

  verify_w4a16_layer_prefill_and_decode(cfg, 0, setup.w4a16_layer, setup.fp16_ref_layer,
                                        cublas.get(), stream.get(), "olmoe_sym", 11500u);
}

TEST(TransformerLayerW4A16Test, Qwen3AsymGqaBiasPrefillAndDecode) {
  const auto cfg = baryte::ModelConfig::from_json_string(R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 128,
    "intermediate_size": 256,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": true,
    "attention_bias": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 64
  })");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  auto setup = build_matched_w4a16_and_fp16_layers(
      cfg, 0, baryte::WeightFormat::W4A16_ASYM, /*interleaved_gate_up=*/false,
      {"embed_tokens", "lm_head", "router"}, /*include_attention_bias=*/true, 12000u, stream.get());

  EXPECT_TRUE(setup.w4a16_layer.has_w4a16_weights());
  EXPECT_LT(setup.w4a16_layer.weight_bytes(), setup.fp16_ref_layer.weight_bytes());

  verify_w4a16_layer_prefill_and_decode(cfg, 0, setup.w4a16_layer, setup.fp16_ref_layer,
                                        cublas.get(), stream.get(), "qwen3_asym", 12500u);
}

TEST(TransformerLayerW4A16Test, InterleavedGateUpSymAndAsymMatchesNonInterleavedAndFp16) {
  const auto cfg = baryte::ModelConfig::from_json_string(R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 128,
    "intermediate_size": 256,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 64
  })");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;

  for (const auto fmt : {baryte::WeightFormat::W4A16_SYM, baryte::WeightFormat::W4A16_ASYM}) {
    const std::uint32_t seed = (fmt == baryte::WeightFormat::W4A16_SYM) ? 13000u : 13500u;
    const std::string tag = (fmt == baryte::WeightFormat::W4A16_SYM) ? "interleaved_sym" : "interleaved_asym";

    auto non_inter = build_matched_w4a16_and_fp16_layers(
        cfg, 0, fmt, /*interleaved_gate_up=*/false, {"embed_tokens", "lm_head", "router"},
        false, seed, stream.get());
    auto inter = build_matched_w4a16_and_fp16_layers(
        cfg, 0, fmt, /*interleaved_gate_up=*/true, {"embed_tokens", "lm_head", "router"},
        false, seed, stream.get());

    EXPECT_TRUE(inter.w4a16_layer.moe_weights().gate_up_interleaved);
    EXPECT_TRUE(inter.w4a16_layer.moe_weights().has_fused_gate_up());
    EXPECT_TRUE(inter.w4a16_layer.has_w4a16_weights());

    // Parity vs dequantized FP16 reference
    verify_w4a16_layer_prefill_and_decode(cfg, 0, inter.w4a16_layer, inter.fp16_ref_layer,
                                          cublas.get(), stream.get(), tag + "_vs_fp16", seed + 50u);

    // Parity vs non-interleaved W4A16 layer (prefill GEMM + decode GEMV)
    constexpr std::int64_t kBatch = 1;
    constexpr std::int64_t kPrefill = 12;
    auto kv_a = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
    auto kv_b = baryte::ContiguousKVCache::from_model_config(cfg, 32, kBatch);
    baryte::TransformerLayerWorkspace ws_a;
    baryte::TransformerLayerWorkspace ws_b;

    const auto h_in = make_random_halfs(
        static_cast<std::size_t>(kBatch * kPrefill * cfg.hidden_size), seed + 77u, -0.5f, 0.5f);
    auto d_in = upload_vec(h_in, stream.get());
    baryte::DeviceBuffer d_out_a(h_in.size() * sizeof(__half));
    baryte::DeviceBuffer d_out_b(h_in.size() * sizeof(__half));

    inter.w4a16_layer.forward(d_in.data_as<__half>(), d_out_a.data_as<__half>(), nullptr, kBatch,
                              kPrefill, kv_a, cublas.get(), ws_a, stream.get());
    non_inter.w4a16_layer.forward(d_in.data_as<__half>(), d_out_b.data_as<__half>(), nullptr,
                                  kBatch, kPrefill, kv_b, cublas.get(), ws_b, stream.get());

    const auto h_a = download_vec<__half>(d_out_a, h_in.size(), stream.get());
    const auto h_b = download_vec<__half>(d_out_b, h_in.size(), stream.get());
    stream.synchronize();
    expect_w4a16_token_parity(h_a, h_b, cfg.hidden_size, tag + "_prefill_vs_non_inter");

    const auto h_dec =
        make_random_halfs(static_cast<std::size_t>(cfg.hidden_size), seed + 88u, -0.5f, 0.5f);
    auto d_dec = upload_vec(h_dec, stream.get());
    baryte::DeviceBuffer d_dec_a(h_dec.size() * sizeof(__half));
    baryte::DeviceBuffer d_dec_b(h_dec.size() * sizeof(__half));
    inter.w4a16_layer.forward(d_dec.data_as<__half>(), d_dec_a.data_as<__half>(), nullptr, kBatch,
                              1, kv_a, cublas.get(), ws_a, stream.get());
    non_inter.w4a16_layer.forward(d_dec.data_as<__half>(), d_dec_b.data_as<__half>(), nullptr,
                                  kBatch, 1, kv_b, cublas.get(), ws_b, stream.get());
    const auto h_da = download_vec<__half>(d_dec_a, h_dec.size(), stream.get());
    const auto h_db = download_vec<__half>(d_dec_b, h_dec.size(), stream.get());
    stream.synchronize();
    expect_w4a16_token_parity(h_da, h_db, cfg.hidden_size, tag + "_decode_vs_non_inter");
  }
}

TEST(TransformerLayerW4A16Test, DenseMlpLayerSymAndAsym) {
  const auto cfg = baryte::ModelConfig::from_json_string(R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 128,
    "intermediate_size": 256,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "mlp_only_layers": [0],
    "norm_topk_prob": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 64
  })");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;

  for (const auto fmt : {baryte::WeightFormat::W4A16_SYM, baryte::WeightFormat::W4A16_ASYM}) {
    const std::uint32_t seed = (fmt == baryte::WeightFormat::W4A16_SYM) ? 14000u : 14500u;
    auto setup = build_matched_w4a16_and_fp16_layers(
        cfg, 0, fmt, /*interleaved_gate_up=*/false, {"embed_tokens", "lm_head", "router"}, false,
        seed, stream.get());
    EXPECT_FALSE(setup.w4a16_layer.is_moe());
    EXPECT_TRUE(setup.w4a16_layer.has_w4a16_weights());
    EXPECT_LT(setup.w4a16_layer.weight_bytes(), setup.fp16_ref_layer.weight_bytes());

    verify_w4a16_layer_prefill_and_decode(cfg, 0, setup.w4a16_layer, setup.fp16_ref_layer,
                                          cublas.get(), stream.get(), "dense_w4a16", seed + 50u);
  }
}

TEST(TransformerLayerW4A16Test, MixedPrecisionConfigurations) {
  const auto cfg = baryte::ModelConfig::from_json_string(R"({
    "model_type": "olmoe",
    "vocab_size": 128,
    "hidden_size": 128,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": false,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 64
  })");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;

  // 1) W4A16 router + FP16 attention + W4A16 experts
  {
    auto setup = build_matched_w4a16_and_fp16_layers(
        cfg, 0, baryte::WeightFormat::W4A16_ASYM, false, {"embed_tokens", "lm_head", "self_attn"},
        false, 15000u, stream.get());
    EXPECT_TRUE(setup.w4a16_layer.has_w4a16_weights());
    EXPECT_TRUE(setup.w4a16_layer.attention_weights().qkv_proj.is_fp16());
    EXPECT_TRUE(setup.w4a16_layer.attention_weights().o_proj.is_fp16());
    EXPECT_TRUE(setup.w4a16_layer.moe_weights().router.is_w4a16());
    EXPECT_TRUE(setup.w4a16_layer.moe_weights().gate_proj.is_w4a16());
    verify_w4a16_layer_prefill_and_decode(cfg, 0, setup.w4a16_layer, setup.fp16_ref_layer,
                                          cublas.get(), stream.get(), "mixed_w4router_f16attn",
                                          15100u);
  }

  // 2) FP16 router + W4A16 attention + W4A16 experts
  {
    auto setup = build_matched_w4a16_and_fp16_layers(
        cfg, 0, baryte::WeightFormat::W4A16_SYM, true, {"embed_tokens", "lm_head", "router"},
        false, 15200u, stream.get());
    EXPECT_TRUE(setup.w4a16_layer.has_w4a16_weights());
    EXPECT_TRUE(setup.w4a16_layer.attention_weights().qkv_proj.is_w4a16());
    EXPECT_FALSE(setup.w4a16_layer.moe_weights().router.is_w4a16());
    EXPECT_TRUE(setup.w4a16_layer.moe_weights().gate_up_proj.is_w4a16());
    verify_w4a16_layer_prefill_and_decode(cfg, 0, setup.w4a16_layer, setup.fp16_ref_layer,
                                          cublas.get(), stream.get(), "mixed_f16router_w4attn",
                                          15300u);
  }
}

TEST(TransformerLayerW4A16Test, SplitKWorkspaceSufficiencyNoRealloc) {
  const auto cfg = baryte::ModelConfig::from_json_string(R"({
    "model_type": "qwen3_moe",
    "vocab_size": 128,
    "hidden_size": 128,
    "intermediate_size": 256,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": true,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 256
  })");

  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  auto setup = build_matched_w4a16_and_fp16_layers(
      cfg, 0, baryte::WeightFormat::W4A16_ASYM, /*interleaved_gate_up=*/true,
      {"embed_tokens", "lm_head", "router"}, false, 16000u, stream.get());

  baryte::TransformerLayerWorkspace ws_w4;
  ws_w4.ensure_capacity(cfg, /*max_tokens=*/128, /*enable_w4a16_scratch=*/true);
  const std::size_t initial_ws_bytes = ws_w4.workspace_bytes();
  const std::size_t initial_arena_bytes = ws_w4.arena.capacity_bytes();
  const void* initial_arena_ptr = ws_w4.arena.base_ptr();

  baryte::TransformerLayerWorkspace ws_fp16_only;
  ws_fp16_only.ensure_capacity(cfg, /*max_tokens=*/128, /*enable_w4a16_scratch=*/false);
  EXPECT_GE(initial_arena_bytes, ws_fp16_only.arena.capacity_bytes());

  auto kv_w4 = baryte::ContiguousKVCache::from_model_config(cfg, 256, 1);
  auto kv_f16 = baryte::ContiguousKVCache::from_model_config(cfg, 256, 1);
  baryte::TransformerLayerWorkspace ws_f16;

  for (const std::int64_t seq_len : {std::int64_t{128}, std::int64_t{16}, std::int64_t{1}}) {
    const auto h_in = make_random_halfs(
        static_cast<std::size_t>(seq_len * cfg.hidden_size),
        16100u + static_cast<std::uint32_t>(seq_len), -0.5f, 0.5f);
    auto d_in = upload_vec(h_in, stream.get());
    baryte::DeviceBuffer d_out_w4(h_in.size() * sizeof(__half));
    baryte::DeviceBuffer d_out_f16(h_in.size() * sizeof(__half));

    setup.w4a16_layer.forward(d_in.data_as<__half>(), d_out_w4.data_as<__half>(), nullptr, 1,
                              seq_len, kv_w4, cublas.get(), ws_w4, stream.get());
    setup.fp16_ref_layer.forward(d_in.data_as<__half>(), d_out_f16.data_as<__half>(), nullptr, 1,
                                 seq_len, kv_f16, cublas.get(), ws_f16, stream.get());

    const auto h_w4 = download_vec<__half>(d_out_w4, h_in.size(), stream.get());
    const auto h_f16 = download_vec<__half>(d_out_f16, h_in.size(), stream.get());
    stream.synchronize();

    expect_w4a16_token_parity(h_w4, h_f16, cfg.hidden_size,
                              "splitk_m" + std::to_string(seq_len));
    EXPECT_EQ(ws_w4.workspace_bytes(), initial_ws_bytes);
    EXPECT_EQ(ws_w4.arena.capacity_bytes(), initial_arena_bytes);
    EXPECT_EQ(ws_w4.arena.base_ptr(), initial_arena_ptr);
  }
}
