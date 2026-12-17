#include <gtest/gtest.h>

#include <cuda_fp16.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/tensor_view.h"
#include "runtime/loader/json_lite.h"
#include "runtime/loader/model_config.h"
#include "runtime/loader/safetensors.h"
#include "runtime/loader/tensor_convert.h"

namespace {

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::string& prefix) {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() / (prefix + "_" + std::to_string(stamp));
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

void write_safetensors_blob(const std::filesystem::path& path, const std::string& header_json,
                            const std::vector<std::uint8_t>& payload) {
  std::ofstream ofs(path, std::ios::binary);
  ASSERT_TRUE(ofs.good());
  const std::uint64_t hdr_len = static_cast<std::uint64_t>(header_json.size());
  std::uint8_t hdr_bytes[8]{};
  for (int i = 0; i < 8; ++i) {
    hdr_bytes[i] = static_cast<std::uint8_t>((hdr_len >> (8 * i)) & 0xFFULL);
  }
  ofs.write(reinterpret_cast<const char*>(hdr_bytes), 8);
  ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
  if (!payload.empty()) {
    ofs.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
  }
  ofs.flush();
  ASSERT_TRUE(ofs.good());
}

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream ofs(path, std::ios::binary);
  ASSERT_TRUE(ofs.good());
  ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
  ofs.flush();
  ASSERT_TRUE(ofs.good());
}

}  // namespace

TEST(JsonLiteTest, PrimitivesLargeUIntEscapesAndRejection) {
  const auto val = baryte::json::parse_json(R"({
    "null_val": null,
    "flag": true,
    "neg": -42,
    "big_offset": 17179869184,
    "eps": 1e-06,
    "text": "hello\n\"world\" \u0041 \uD83D\uDE00",
    "arr": [1, 2.5, false]
  })");

  ASSERT_TRUE(val.is_object());
  EXPECT_TRUE(val.at("null_val").is_null());
  EXPECT_TRUE(val.at("flag").as_bool());
  EXPECT_EQ(val.at("neg").as_int64(), -42);
  EXPECT_EQ(val.at("big_offset").as_uint64(), 17179869184ULL);
  EXPECT_DOUBLE_EQ(val.at("eps").as_double(), 1e-6);
  EXPECT_EQ(val.at("text").as_string(), "hello\n\"world\" A \xF0\x9F\x98\x80");
  ASSERT_EQ(val.at("arr").as_array().size(), 3u);
  EXPECT_DOUBLE_EQ(val.at("arr").as_array()[1].as_double(), 2.5);

  EXPECT_THROW((void)baryte::json::parse_json("{bad}"), std::runtime_error);
  EXPECT_THROW((void)baryte::json::parse_json("{\"a\": 1,} "), std::runtime_error);
  EXPECT_THROW((void)baryte::json::parse_json("{\"a\": 1} trailing"), std::runtime_error);
}

TEST(ModelConfigTest, ParsesOlmoeAndQwen3MoeAndRejectsInvalid) {
  const std::string olmoe_json = R"({
    "model_type": "olmoe",
    "vocab_size": 50304,
    "hidden_size": 2048,
    "intermediate_size": 2048,
    "num_hidden_layers": 16,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "num_experts": 64,
    "num_experts_per_tok": 8,
    "norm_topk_prob": false,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": false
  })";
  const auto olmoe = baryte::ModelConfig::from_json_string(olmoe_json);
  EXPECT_EQ(olmoe.architecture, baryte::ModelArchitecture::Olmoe);
  EXPECT_EQ(olmoe.head_dim, 128);
  EXPECT_EQ(olmoe.q_dim(), 2048);
  EXPECT_EQ(olmoe.kv_dim(), 2048);
  EXPECT_EQ(olmoe.gqa_group_size(), 1);
  EXPECT_FALSE(olmoe.qk_norm_per_head);
  EXPECT_EQ(olmoe.q_norm_dim(), 2048);
  EXPECT_EQ(olmoe.k_norm_dim(), 2048);
  EXPECT_FALSE(olmoe.norm_topk_prob);
  EXPECT_EQ(olmoe.moe_intermediate_size, 2048);
  EXPECT_TRUE(olmoe.is_moe_layer(0));
  EXPECT_TRUE(olmoe.is_moe_layer(15));

  const std::string qwen_json = R"({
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
    "decoder_sparse_step": 1,
    "mlp_only_layers": [0],
    "norm_topk_prob": true,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 32768,
    "eos_token_id": [151645, 151643]
  })";
  const auto qwen = baryte::ModelConfig::from_json_string(qwen_json);
  EXPECT_EQ(qwen.architecture, baryte::ModelArchitecture::Qwen3Moe);
  EXPECT_EQ(qwen.head_dim, 128);
  EXPECT_EQ(qwen.q_dim(), 4096);
  EXPECT_EQ(qwen.kv_dim(), 512);
  EXPECT_EQ(qwen.gqa_group_size(), 8);
  EXPECT_TRUE(qwen.qk_norm_per_head);
  EXPECT_EQ(qwen.q_norm_dim(), 128);
  EXPECT_EQ(qwen.k_norm_dim(), 128);
  EXPECT_TRUE(qwen.norm_topk_prob);
  EXPECT_FALSE(qwen.is_moe_layer(0));
  EXPECT_TRUE(qwen.is_moe_layer(1));
  ASSERT_EQ(qwen.eos_token_ids.size(), 2u);
  EXPECT_EQ(qwen.eos_token_ids[0], 151645);

  EXPECT_THROW(
      (void)baryte::ModelConfig::from_json_string(R"({"model_type":"llama","vocab_size":10})"),
      std::runtime_error);
  EXPECT_THROW(
      (void)baryte::ModelConfig::from_json_string(R"({
        "model_type":"qwen3_moe","vocab_size":100,"hidden_size":128,"intermediate_size":256,
        "moe_intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":5,
        "num_key_value_heads":2,"head_dim":32,"num_experts":4,"num_experts_per_tok":2,
        "max_position_embeddings":64
      })"),
      std::runtime_error);
}

TEST(SafetensorsLoaderTest, ZeroCopySingleShardedAndCorruptRejection) {
  TempDirGuard tmp("baryte_loader_test");

  // 4 bytes (F16 x 2) + 8 bytes (F32 x 2) + 8 bytes (I64 x 1) = 20 bytes
  std::vector<std::uint8_t> payload_a(12, 0);
  const std::uint16_t f16_vals[2] = {0x3C00u, 0x4000u};
  const float f32_vals[2] = {1.5f, -2.25f};
  std::memcpy(payload_a.data(), f16_vals, sizeof(f16_vals));
  std::memcpy(payload_a.data() + 4, f32_vals, sizeof(f32_vals));

  const std::string hdr_a = R"({
    "__metadata__": {"format": "pt"},
    "w_half": {"dtype": "F16", "shape": [1, 2], "data_offsets": [0, 4]},
    "w_float": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}
  })";
  const auto shard_a = tmp.path() / "model-00001-of-00002.safetensors";
  write_safetensors_blob(shard_a, hdr_a, payload_a);

  std::vector<std::uint8_t> payload_b(8, 0);
  const std::int64_t i64_val = 9876543210LL;
  std::memcpy(payload_b.data(), &i64_val, sizeof(i64_val));
  const std::string hdr_b = R"({
    "idx": {"dtype": "I64", "shape": [1], "data_offsets": [0, 8]}
  })";
  const auto shard_b = tmp.path() / "model-00002-of-00002.safetensors";
  write_safetensors_blob(shard_b, hdr_b, payload_b);

  write_text(tmp.path() / "model.safetensors.index.json", R"({
    "metadata": {"total_size": 20},
    "weight_map": {
      "w_half": "model-00001-of-00002.safetensors",
      "w_float": "model-00001-of-00002.safetensors",
      "idx": "model-00002-of-00002.safetensors"
    }
  })");

  // Single file check
  {
    const auto sf = baryte::SafetensorsFile::open(shard_a);
    EXPECT_EQ(sf.num_tensors(), 2u);
    EXPECT_EQ(sf.metadata().at("format"), "pt");
    const auto& t_f32 = sf.get_tensor("w_float");
    EXPECT_EQ(t_f32.dtype, baryte::DType::F32);
    EXPECT_FLOAT_EQ(t_f32.data_as<float>()[0], 1.5f);
    EXPECT_FLOAT_EQ(t_f32.data_as<float>()[1], -2.25f);
  }

  // Sharded registry + zero-copy pointer stability across move
  auto reg = baryte::SafetensorsRegistry::open_dir(tmp.path());
  const std::uint8_t* ptr_before_move = reg.get_tensor("w_float").data;
  baryte::SafetensorsRegistry moved_reg(std::move(reg));
  EXPECT_EQ(moved_reg.num_shards(), 2u);
  EXPECT_EQ(moved_reg.num_tensors(), 3u);
  EXPECT_EQ(moved_reg.total_tensor_bytes(), 20u);
  EXPECT_EQ(moved_reg.get_tensor("w_float").data, ptr_before_move);
  EXPECT_EQ(moved_reg.get_tensor("idx").data_as<std::int64_t>()[0], i64_val);

  // Corrupt / out-of-bounds rejection
  const auto bad_file = tmp.path() / "corrupt.safetensors";
  write_safetensors_blob(bad_file, R"({"bad":{"dtype":"F32","shape":[4],"data_offsets":[0,99]}})",
                         payload_a);
  EXPECT_THROW((void)baryte::SafetensorsFile::open(bad_file), std::runtime_error);
}

TEST(TensorConvertTest, Bf16ToFp16ExhaustiveAllBitPatterns) {
  std::size_t exact_normal_count = 0;
  std::size_t subnormal_count = 0;
  std::size_t rejected_count = 0;
  double max_subnormal_err = 0.0;

  for (std::uint32_t raw = 0; raw <= 0xFFFFu; ++raw) {
    const std::uint16_t bf16 = static_cast<std::uint16_t>(raw);
    const std::uint32_t exp = (raw >> 7u) & 0xFFu;
    const float f32 = baryte::bf16_bits_to_f32(bf16);

    if (exp == 0xFFu || exp >= 143u) {
      EXPECT_THROW((void)baryte::bf16_bits_to_f16_bits_checked(bf16, "w", raw), std::runtime_error);
      ++rejected_count;
      continue;
    }

    const std::uint16_t f16_bits = baryte::bf16_bits_to_f16_bits_checked(bf16, "w", raw);
    __half_raw h_raw{};
    h_raw.x = f16_bits;
    const __half h(h_raw);
    const float f16_val = __half2float(h);

    // Must match IEEE-754 RNE `__float2half_rn` on every valid bit pattern.
    const __half ref_h = __float2half_rn(f32);
    std::uint16_t ref_bits = 0;
    std::memcpy(&ref_bits, &ref_h, sizeof(ref_bits));
    EXPECT_EQ(f16_bits, ref_bits) << "BF16 bits=0x" << std::hex << raw;

    if (f32 == 0.0f) {
      // Preserve signed zero (+0.0 -> 0x0000, -0.0 -> 0x8000).
      EXPECT_EQ(f16_bits, static_cast<std::uint16_t>(raw & 0x8000u));
    } else if (std::fabs(f32) >= 6.103515625e-5f) {
      // Bit-exact across [2^-14, 65504].
      EXPECT_DOUBLE_EQ(static_cast<double>(f16_val), static_cast<double>(f32));
      ++exact_normal_count;
    } else {
      const double err = std::abs(static_cast<double>(f16_val) - static_cast<double>(f32));
      EXPECT_LE(err, 3e-8);
      max_subnormal_err = (std::max)(max_subnormal_err, err);
      ++subnormal_count;
    }
  }

  EXPECT_GT(exact_normal_count, 0u);
  EXPECT_GT(subnormal_count, 0u);
  EXPECT_GT(rejected_count, 0u);
  EXPECT_LE(max_subnormal_err, 3e-8);
}

TEST(ModelConfigTest, StrictRopeThetaModifiersAndInt32Narrowing) {
  const std::string valid_base = R"({
    "model_type": "olmoe",
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "rope_theta": 10000.0,
    "max_position_embeddings": 256,
    "clip_qkv": null,
    "rope_scaling": null,
    "rope_parameters": null
  })";
  EXPECT_NO_THROW((void)baryte::ModelConfig::from_json_string(valid_base));

  // Missing / null / non-positive rope_theta must throw.
  EXPECT_THROW((void)baryte::ModelConfig::from_json_string(R"({
    "model_type": "olmoe", "vocab_size": 1024, "hidden_size": 256, "intermediate_size": 512,
    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
    "num_experts": 8, "num_experts_per_tok": 2, "max_position_embeddings": 256
  })"),
               std::runtime_error);
  EXPECT_THROW((void)baryte::ModelConfig::from_json_string(R"({
    "model_type": "olmoe", "vocab_size": 1024, "hidden_size": 256, "intermediate_size": 512,
    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
    "num_experts": 8, "num_experts_per_tok": 2, "rope_theta": null, "max_position_embeddings": 256
  })"),
               std::runtime_error);
  EXPECT_THROW((void)baryte::ModelConfig::from_json_string(R"({
    "model_type": "olmoe", "vocab_size": 1024, "hidden_size": 256, "intermediate_size": 512,
    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
    "num_experts": 8, "num_experts_per_tok": 2, "rope_theta": 0.0, "max_position_embeddings": 256
  })"),
               std::runtime_error);

  // Unsupported non-null modifiers must throw.
  for (const char* modifier : {R"("clip_qkv": 8.0)",
                               R"("rope_scaling": {"type": "linear", "factor": 2.0})",
                               R"("rope_parameters": {"rope_theta": 10000.0})"}) {
    const std::string bad_json = std::string(R"({
      "model_type": "olmoe", "vocab_size": 1024, "hidden_size": 256, "intermediate_size": 512,
      "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
      "num_experts": 8, "num_experts_per_tok": 2, "rope_theta": 10000.0,
      "max_position_embeddings": 256, )") +
                                 modifier + "}";
    EXPECT_THROW((void)baryte::ModelConfig::from_json_string(bad_json), std::runtime_error)
        << "Expected rejection for " << modifier;
  }

  // Checked int64 -> int narrowing must reject 32-bit wraparound values.
  EXPECT_THROW((void)baryte::ModelConfig::from_json_string(R"({
    "model_type": "olmoe", "vocab_size": 5000000000, "hidden_size": 256, "intermediate_size": 512,
    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
    "num_experts": 8, "num_experts_per_tok": 2, "rope_theta": 10000.0,
    "max_position_embeddings": 256
  })"),
               std::runtime_error);
  EXPECT_THROW((void)baryte::ModelConfig::from_json_string(R"({
    "model_type": "olmoe", "vocab_size": 1024, "hidden_size": 256, "intermediate_size": 512,
    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
    "num_experts": 8, "num_experts_per_tok": 2, "rope_theta": 10000.0,
    "max_position_embeddings": 256, "mlp_only_layers": [4294967296]
  })"),
               std::runtime_error);
}

TEST(SafetensorsLoaderTest, IndexRejectsDirectoryEscapeAndAllowsSubdir) {
  TempDirGuard outer("baryte_escape_test");
  const auto model_dir = outer.path() / "model";
  const auto sub_dir = model_dir / "shards";
  std::filesystem::create_directories(sub_dir);

  const std::vector<std::uint8_t> payload = {0x00, 0x3C};  // 1.0 in F16
  const std::string hdr = R"({"w":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})";
  const auto outside_shard = outer.path() / "outside.safetensors";
  const auto nested_shard = sub_dir / "nested.safetensors";
  write_safetensors_blob(outside_shard, hdr, payload);
  write_safetensors_blob(nested_shard, hdr, payload);

  // Valid relative shard inside model_dir succeeds.
  const auto idx_path = model_dir / "model.safetensors.index.json";
  write_text(idx_path, R"({"weight_map":{"w":"shards/nested.safetensors"}})");
  {
    const auto reg = baryte::SafetensorsRegistry::open_index(idx_path);
    EXPECT_TRUE(reg.has_tensor("w"));
  }

  // Escaping paths (parent traversal, nested traversal, absolute path, empty/dot) must throw.
  std::string abs_escaped = outside_shard.generic_string();
  const std::vector<std::string> bad_paths = {
      "../outside.safetensors",
      "shards/../../outside.safetensors",
      abs_escaped,
      "",
      ".",
  };
  for (const std::string& bad : bad_paths) {
    write_text(idx_path, "{\"weight_map\":{\"w\":\"" + bad + "\"}}");
    EXPECT_THROW((void)baryte::SafetensorsRegistry::open_index(idx_path), std::runtime_error)
        << "Expected path escape rejection for: " << bad;
  }
}
