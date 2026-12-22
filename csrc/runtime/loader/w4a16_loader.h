#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/cuda_memory.h"
#include "kernels/w4a16/w4a16_layout.h"
#include "runtime/loader/model_config.h"
#include "runtime/loader/safetensors.h"
#include "runtime/model/weights.h"

namespace baryte {

/**
 * @brief Strict C++20 manifest descriptor for Baryte repacked W4A16 checkpoints (`baryte_quant.json`).
 */
struct W4A16QuantConfig {
  std::string format{kernels::kW4A16FormatName};
  WeightFormat weight_format{WeightFormat::W4A16_SYM};
  std::string source_format;
  int bits{kernels::kW4A16Bits};
  int group_size{kernels::kW4A16GroupSize};
  bool has_zero_point{false};
  bool desc_act{false};
  int tile_k{kernels::kW4A16TileK};
  int tile_n{kernels::kW4A16TileN};
  bool fused_qkv{true};
  bool stacked_experts{true};
  bool interleaved_gate_up{false};
  int gate_up_interleave_block{kernels::kW4A16GateUpInterleaveBlock};
  std::vector<std::string> fp16_modules;

  [[nodiscard]] bool is_module_fp16(std::string_view module_name) const noexcept;

  [[nodiscard]] static W4A16QuantConfig from_json_string(std::string_view json_text);
  [[nodiscard]] static W4A16QuantConfig from_file(const std::filesystem::path& path);
  [[nodiscard]] static std::optional<W4A16QuantConfig> try_load_from_dir(
      const std::filesystem::path& model_dir);
  [[nodiscard]] static bool is_w4a16_checkpoint_dir(const std::filesystem::path& model_dir);
};

/**
 * @brief Loaded weight bundle for a single Transformer decoder layer from a W4A16 checkpoint.
 *
 * Uses the exact Phase 1–3 descriptors from `csrc/runtime/model/weights.h` (`LinearWeight`,
 * `AttentionWeights`, `MoeWeights`, `DenseMlpWeights`) so Phase 2 (`D2.5`) and Phase 3 (`D3.3`)
 * can wire W4A16 execution without any descriptor rewrites.
 */
struct W4A16LayerWeights {
  int layer_idx{0};
  bool is_moe{false};
  DeviceBuffer input_layernorm_weight;
  DeviceBuffer post_attention_layernorm_weight;
  AttentionWeights attention;
  MoeWeights moe;
  DenseMlpWeights dense_mlp;

  [[nodiscard]] std::size_t weight_bytes() const noexcept {
    return input_layernorm_weight.size_bytes() + post_attention_layernorm_weight.size_bytes() +
           attention.weight_bytes() + moe.weight_bytes() + dense_mlp.weight_bytes();
  }
};

/**
 * @brief Validates safetensors `__metadata__` against `quant_cfg` (fails loudly on mismatch).
 */
void validate_w4a16_registry_metadata(const SafetensorsRegistry& registry,
                                      const W4A16QuantConfig& quant_cfg);

/**
 * @brief Loads a single linear projection (W4A16 or FP16 module) into `LinearWeight`.
 *
 * Strictly validates tensor dtypes, exact packed tile shapes, byte lengths, 16-byte device
 * alignment, and zero-point presence/absence (`W4A16_ASYM` vs. `W4A16_SYM`).
 */
[[nodiscard]] LinearWeight load_w4a16_linear(const SafetensorsRegistry& registry,
                                             const W4A16QuantConfig& quant_cfg,
                                             const std::string& module_prefix,
                                             std::int64_t out_features, std::int64_t in_features,
                                             bool load_bias = false, bool require_bias = false,
                                             cudaStream_t stream = nullptr);

/**
 * @brief Loads stacked expert weights `[E, out_features, in_features]` (W4A16 or FP16) into
 *        `StackedExpertWeights`.
 */
[[nodiscard]] StackedExpertWeights load_w4a16_stacked_experts(
    const SafetensorsRegistry& registry, const W4A16QuantConfig& quant_cfg,
    const std::string& module_prefix, int num_experts, std::int64_t out_features,
    std::int64_t in_features, cudaStream_t stream = nullptr);

/**
 * @brief Loads all weights for decoder layer `layer_idx` from a repacked Baryte W4A16 checkpoint.
 *
 * Synchronizes `stream` before returning so mmap'd host storage in `registry` may be released
 * immediately afterward.
 *
 * With `fuse_gate_up`, separately stored W4A16 expert gate and up weights are woven into
 * `moe.gate_up_proj` during upload, without requantizing and without touching the checkpoint. FP16
 * experts stay separate.
 */
[[nodiscard]] W4A16LayerWeights load_w4a16_layer_weights(const ModelConfig& config,
                                                         const W4A16QuantConfig& quant_cfg,
                                                         int layer_idx,
                                                         const SafetensorsRegistry& registry,
                                                         cudaStream_t stream = nullptr,
                                                         bool fuse_gate_up = false);

}  // namespace baryte
