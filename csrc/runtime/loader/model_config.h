#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace baryte {

enum class ModelArchitecture {
  Olmoe,
  Qwen3Moe,
};

/**
 * @brief Unified C++20 configuration supporting OLMoE and Qwen3-MoE checkpoints.
 */
struct ModelConfig {
  ModelArchitecture architecture{ModelArchitecture::Olmoe};
  std::string model_type;

  int vocab_size{0};
  int hidden_size{0};
  int num_hidden_layers{0};
  int num_attention_heads{0};
  int num_key_value_heads{0};
  int head_dim{0};

  int intermediate_size{0};
  int moe_intermediate_size{0};
  int num_experts{0};
  int num_experts_per_tok{0};

  bool norm_topk_prob{false};
  bool qk_norm_per_head{false};
  float rms_norm_eps{1e-5f};
  double rope_theta{10000.0};
  int max_position_embeddings{0};
  bool tie_word_embeddings{false};
  int decoder_sparse_step{1};
  bool attention_bias{false};
  std::string hidden_act{"silu"};

  std::vector<int> mlp_only_layers;
  std::vector<int> eos_token_ids;
  std::optional<int> bos_token_id;
  std::optional<int> pad_token_id;

  [[nodiscard]] int q_dim() const noexcept { return num_attention_heads * head_dim; }
  [[nodiscard]] int kv_dim() const noexcept { return num_key_value_heads * head_dim; }
  [[nodiscard]] int gqa_group_size() const noexcept {
    return num_attention_heads / num_key_value_heads;
  }
  [[nodiscard]] int q_norm_dim() const noexcept { return qk_norm_per_head ? head_dim : q_dim(); }
  [[nodiscard]] int k_norm_dim() const noexcept { return qk_norm_per_head ? head_dim : kv_dim(); }
  [[nodiscard]] bool is_moe_layer(int layer_idx) const noexcept;

  [[nodiscard]] static ModelConfig from_json_string(std::string_view json_text);
  [[nodiscard]] static ModelConfig from_file(const std::filesystem::path& path);
};

}  // namespace baryte
