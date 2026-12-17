#include "runtime/loader/model_config.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "runtime/loader/json_lite.h"

namespace baryte {
namespace {

int checked_i64_to_int(std::int64_t value, std::string_view key) {
  constexpr std::int64_t kIntMin =
      static_cast<std::int64_t>((std::numeric_limits<int>::min)());
  constexpr std::int64_t kIntMax =
      static_cast<std::int64_t>((std::numeric_limits<int>::max)());
  if (value < kIntMin || value > kIntMax) {
    throw std::runtime_error("ModelConfig integer field '" + std::string(key) +
                             "' out of 32-bit int range: " + std::to_string(value));
  }
  return static_cast<int>(value);
}

int require_int(const json::JsonValue& obj, std::string_view key) {
  return checked_i64_to_int(obj.at(key).as_int64(), key);
}

std::optional<int> optional_int(const json::JsonValue& obj, std::string_view key) {
  if (!obj.contains(key)) {
    return std::nullopt;
  }
  const auto& val = obj.at(key);
  if (val.is_null()) {
    return std::nullopt;
  }
  return checked_i64_to_int(val.as_int64(), key);
}

bool optional_bool(const json::JsonValue& obj, std::string_view key, bool default_val) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    return default_val;
  }
  return obj.at(key).as_bool();
}

double require_positive_double(const json::JsonValue& obj, std::string_view key) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    throw std::runtime_error("ModelConfig requires explicit non-null '" + std::string(key) + "'");
  }
  const double v = obj.at(key).as_double();
  if (!std::isfinite(v) || v <= 0.0) {
    throw std::runtime_error("ModelConfig '" + std::string(key) +
                             "' must be a finite positive number");
  }
  return v;
}

double optional_double(const json::JsonValue& obj, std::string_view key, double default_val) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    return default_val;
  }
  return obj.at(key).as_double();
}

void reject_non_null_modifier(const json::JsonValue& obj, std::string_view key) {
  if (obj.contains(key) && !obj.at(key).is_null()) {
    throw std::runtime_error("Unsupported non-null ModelConfig modifier '" + std::string(key) +
                             "'");
  }
}

std::string optional_string(const json::JsonValue& obj, std::string_view key,
                            std::string default_val) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    return default_val;
  }
  return obj.at(key).as_string();
}

std::vector<int> parse_optional_int_list(const json::JsonValue& obj, std::string_view key) {
  std::vector<int> out;
  if (!obj.contains(key) || obj.at(key).is_null()) {
    return out;
  }
  const auto& val = obj.at(key);
  if (val.is_array()) {
    for (const auto& item : val.as_array()) {
      out.push_back(checked_i64_to_int(item.as_int64(), key));
    }
  } else {
    out.push_back(checked_i64_to_int(val.as_int64(), key));
  }
  return out;
}

}  // namespace

bool ModelConfig::is_moe_layer(int layer_idx) const noexcept {
  if (layer_idx < 0 || layer_idx >= num_hidden_layers || num_experts <= 0) {
    return false;
  }
  if (std::find(mlp_only_layers.begin(), mlp_only_layers.end(), layer_idx) !=
      mlp_only_layers.end()) {
    return false;
  }
  return decoder_sparse_step > 0 && ((layer_idx + 1) % decoder_sparse_step == 0);
}

ModelConfig ModelConfig::from_json_string(std::string_view json_text) {
  const json::JsonValue root = json::parse_json(json_text);
  if (!root.is_object()) {
    throw std::runtime_error("Model config root must be a JSON object");
  }

  ModelConfig cfg{};
  cfg.model_type = root.at("model_type").as_string();
  if (cfg.model_type == "olmoe") {
    cfg.architecture = ModelArchitecture::Olmoe;
  } else if (cfg.model_type == "qwen3_moe") {
    cfg.architecture = ModelArchitecture::Qwen3Moe;
  } else {
    throw std::runtime_error("Unsupported model_type '" + cfg.model_type +
                             "'; expected 'olmoe' or 'qwen3_moe'");
  }

  cfg.vocab_size = require_int(root, "vocab_size");
  cfg.hidden_size = require_int(root, "hidden_size");
  cfg.num_hidden_layers = require_int(root, "num_hidden_layers");
  cfg.num_attention_heads = require_int(root, "num_attention_heads");
  cfg.num_key_value_heads =
      optional_int(root, "num_key_value_heads").value_or(cfg.num_attention_heads);

  if (const auto explicit_head_dim = optional_int(root, "head_dim")) {
    cfg.head_dim = *explicit_head_dim;
  } else {
    if (cfg.num_attention_heads <= 0 || cfg.hidden_size % cfg.num_attention_heads != 0) {
      throw std::runtime_error(
          "hidden_size must be divisible by num_attention_heads when head_dim is omitted");
    }
    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
  }

  cfg.intermediate_size = require_int(root, "intermediate_size");
  if (cfg.architecture == ModelArchitecture::Olmoe) {
    cfg.moe_intermediate_size = cfg.intermediate_size;
    cfg.qk_norm_per_head = false;
  } else {
    if (!root.contains("moe_intermediate_size") || root.at("moe_intermediate_size").is_null()) {
      throw std::runtime_error("qwen3_moe config requires `moe_intermediate_size`");
    }
    cfg.moe_intermediate_size = require_int(root, "moe_intermediate_size");
    cfg.qk_norm_per_head = true;
  }

  reject_non_null_modifier(root, "clip_qkv");
  reject_non_null_modifier(root, "rope_scaling");
  reject_non_null_modifier(root, "rope_parameters");

  cfg.num_experts = require_int(root, "num_experts");
  cfg.num_experts_per_tok = require_int(root, "num_experts_per_tok");
  cfg.norm_topk_prob = optional_bool(root, "norm_topk_prob", false);
  const double rms_eps = optional_double(
      root, "rms_norm_eps", cfg.architecture == ModelArchitecture::Qwen3Moe ? 1e-6 : 1e-5);
  if (!std::isfinite(rms_eps) || rms_eps <= 0.0 ||
      rms_eps > static_cast<double>((std::numeric_limits<float>::max)())) {
    throw std::runtime_error("ModelConfig rms_norm_eps must be a finite positive float");
  }
  cfg.rms_norm_eps = static_cast<float>(rms_eps);
  cfg.rope_theta = require_positive_double(root, "rope_theta");
  cfg.max_position_embeddings = require_int(root, "max_position_embeddings");
  cfg.tie_word_embeddings = optional_bool(root, "tie_word_embeddings", false);
  cfg.decoder_sparse_step = optional_int(root, "decoder_sparse_step").value_or(1);
  cfg.attention_bias = optional_bool(root, "attention_bias", false);
  cfg.hidden_act = optional_string(root, "hidden_act", "silu");

  cfg.mlp_only_layers = parse_optional_int_list(root, "mlp_only_layers");
  cfg.eos_token_ids = parse_optional_int_list(root, "eos_token_id");
  cfg.bos_token_id = optional_int(root, "bos_token_id");
  cfg.pad_token_id = optional_int(root, "pad_token_id");

  if (cfg.vocab_size <= 0 || cfg.hidden_size <= 0 || cfg.num_hidden_layers <= 0 ||
      cfg.head_dim <= 0 || cfg.intermediate_size <= 0 || cfg.moe_intermediate_size <= 0 ||
      cfg.max_position_embeddings <= 0) {
    throw std::runtime_error("ModelConfig dimensions must be positive");
  }
  if (cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
      cfg.num_attention_heads % cfg.num_key_value_heads != 0) {
    throw std::runtime_error(
        "num_attention_heads must be positive and divisible by num_key_value_heads");
  }
  if (cfg.head_dim > (std::numeric_limits<int>::max)() / cfg.num_attention_heads) {
    throw std::runtime_error("ModelConfig num_attention_heads * head_dim overflows 32-bit int");
  }
  if (cfg.num_experts <= 0 || cfg.num_experts_per_tok < 1 ||
      cfg.num_experts_per_tok > cfg.num_experts) {
    throw std::runtime_error("Invalid num_experts / num_experts_per_tok in ModelConfig");
  }
  if (cfg.decoder_sparse_step <= 0) {
    throw std::runtime_error("decoder_sparse_step must be positive");
  }
  if (cfg.hidden_act != "silu") {
    throw std::runtime_error("Unsupported hidden_act '" + cfg.hidden_act + "'; expected 'silu'");
  }

  return cfg;
}

ModelConfig ModelConfig::from_file(const std::filesystem::path& path) {
  std::filesystem::path target = path;
  if (std::filesystem::is_directory(target)) {
    target /= "config.json";
  }
  if (!std::filesystem::is_regular_file(target)) {
    throw std::runtime_error("Config file not found: '" + target.string() + "'");
  }
  std::ifstream ifs(target, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("Failed to open config file: '" + target.string() + "'");
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return from_json_string(oss.str());
}

}  // namespace baryte
