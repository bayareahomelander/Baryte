#include "runtime/loader/w4a16_loader.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "core/tensor_view.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/w4a16/w4a16_layout.h"
#include "runtime/loader/json_lite.h"
#include "runtime/loader/tensor_convert.h"

namespace baryte {
namespace {

constexpr const char* kQuantManifestFilename = "baryte_quant.json";

int require_int32(const json::JsonValue& obj, std::string_view key) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    throw std::runtime_error("W4A16QuantConfig missing required integer field '" +
                             std::string(key) + "'");
  }
  const std::int64_t val = obj.at(key).as_int64();
  constexpr std::int64_t kIntMin = static_cast<std::int64_t>((std::numeric_limits<int>::min)());
  constexpr std::int64_t kIntMax = static_cast<std::int64_t>((std::numeric_limits<int>::max)());
  if (val < kIntMin || val > kIntMax) {
    throw std::runtime_error("W4A16QuantConfig field '" + std::string(key) +
                             "' out of 32-bit int range");
  }
  return static_cast<int>(val);
}

bool require_bool(const json::JsonValue& obj, std::string_view key) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    throw std::runtime_error("W4A16QuantConfig missing required boolean field '" +
                             std::string(key) + "'");
  }
  return obj.at(key).as_bool();
}

std::string require_string(const json::JsonValue& obj, std::string_view key) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    throw std::runtime_error("W4A16QuantConfig missing required string field '" +
                             std::string(key) + "'");
  }
  return obj.at(key).as_string();
}

bool optional_bool(const json::JsonValue& obj, std::string_view key, bool default_val) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    return default_val;
  }
  return obj.at(key).as_bool();
}

int optional_int32(const json::JsonValue& obj, std::string_view key, int default_val) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    return default_val;
  }
  return require_int32(obj, key);
}

std::string optional_string(const json::JsonValue& obj, std::string_view key,
                            std::string default_val) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    return default_val;
  }
  return obj.at(key).as_string();
}

const HostTensorView& require_typed_tensor(const SafetensorsRegistry& registry,
                                           const std::string& name, DType expected_dtype,
                                           std::initializer_list<std::int64_t> expected_shape) {
  BARYTE_CHECK(registry.has_tensor(name), "Missing required W4A16 tensor: '" + name + "'");
  const HostTensorView& tv = registry.get_tensor(name);
  BARYTE_CHECK(tv.dtype == expected_dtype,
               "Tensor '" + name + "' has dtype " + std::string(dtype_name(tv.dtype)) +
                   ", expected " + std::string(dtype_name(expected_dtype)));
  BARYTE_CHECK(tv.shape.size() == expected_shape.size(),
               "Tensor '" + name + "' rank mismatch: got " + std::to_string(tv.shape.size()) +
                   ", expected " + std::to_string(expected_shape.size()));

  std::size_t idx = 0;
  std::size_t expected_elems = 1;
  for (const std::int64_t dim : expected_shape) {
    BARYTE_CHECK(dim > 0, "Expected positive tensor dimension for '" + name + "'");
    BARYTE_CHECK(tv.shape[idx] == dim,
                 "Tensor '" + name + "' shape mismatch at dim " + std::to_string(idx) + ": got " +
                     std::to_string(tv.shape[idx]) + ", expected " + std::to_string(dim));
    expected_elems = kernels::checked_mul_size(expected_elems, static_cast<std::size_t>(dim),
                                               "Integer overflow in tensor element count");
    ++idx;
  }
  const std::size_t expected_bytes = kernels::checked_mul_size(
      expected_elems, dtype_size_bytes(expected_dtype), "Integer overflow in tensor byte size");
  BARYTE_CHECK(tv.nbytes == expected_bytes,
               "Tensor '" + name + "' byte size mismatch: got " + std::to_string(tv.nbytes) +
                   ", expected " + std::to_string(expected_bytes));
  BARYTE_CHECK(tv.valid(), "Tensor '" + name + "' has null host data pointer");
  return tv;
}

const HostTensorView& require_f16_or_bf16_tensor(
    const SafetensorsRegistry& registry, const std::string& name,
    std::initializer_list<std::int64_t> expected_shape) {
  BARYTE_CHECK(registry.has_tensor(name), "Missing required tensor: '" + name + "'");
  const HostTensorView& tv = registry.get_tensor(name);
  BARYTE_CHECK(tv.dtype == DType::F16 || tv.dtype == DType::BF16,
               "Tensor '" + name + "' has dtype " + std::string(dtype_name(tv.dtype)) +
                   ", expected F16 or BF16");
  BARYTE_CHECK(tv.shape.size() == expected_shape.size(),
               "Tensor '" + name + "' rank mismatch: got " + std::to_string(tv.shape.size()) +
                   ", expected " + std::to_string(expected_shape.size()));
  std::size_t idx = 0;
  std::size_t expected_elems = 1;
  for (const std::int64_t dim : expected_shape) {
    BARYTE_CHECK(dim > 0, "Expected positive tensor dimension for '" + name + "'");
    BARYTE_CHECK(tv.shape[idx] == dim,
                 "Tensor '" + name + "' shape mismatch at dim " + std::to_string(idx) + ": got " +
                     std::to_string(tv.shape[idx]) + ", expected " + std::to_string(dim));
    expected_elems = kernels::checked_mul_size(expected_elems, static_cast<std::size_t>(dim),
                                               "Integer overflow in tensor element count");
    ++idx;
  }
  const std::size_t expected_bytes =
      kernels::checked_mul_size(expected_elems, sizeof(__half), "Integer overflow in byte size");
  BARYTE_CHECK(tv.nbytes == expected_bytes,
               "Tensor '" + name + "' byte size mismatch: got " + std::to_string(tv.nbytes) +
                   ", expected " + std::to_string(expected_bytes));
  BARYTE_CHECK(tv.valid(), "Tensor '" + name + "' has null host data pointer");
  return tv;
}

DeviceBuffer upload_raw_tensor(const HostTensorView& tv, std::size_t required_alignment,
                               cudaStream_t stream) {
  DeviceBuffer buf(tv.nbytes);
  if (tv.nbytes > 0) {
    BARYTE_CHECK(kernels::is_aligned(buf.data(), required_alignment),
                 "Device allocation for '" + tv.name + "' does not meet alignment requirement");
    BARYTE_CUDA_CHECK(
        cudaMemcpyAsync(buf.data(), tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream));
  }
  return buf;
}

DeviceBuffer load_f16_tensor_checked(const SafetensorsRegistry& registry, const std::string& name,
                                     std::initializer_list<std::int64_t> expected_shape,
                                     std::vector<__half>& bf16_scratch, cudaStream_t stream) {
  const HostTensorView& tv = require_f16_or_bf16_tensor(registry, name, expected_shape);
  DeviceBuffer buf(tv.nbytes);
  upload_f16_or_bf16_to_device(tv, buf.data(), bf16_scratch, stream);
  return buf;
}

struct PackedExpertTensors {
  const HostTensorView* qweight{nullptr};
  const HostTensorView* scales{nullptr};
  const HostTensorView* zeros{nullptr};  // null for W4A16_SYM
};

PackedExpertTensors require_packed_experts(const SafetensorsRegistry& registry,
                                           const W4A16QuantConfig& quant_cfg,
                                           const std::string& module_prefix, int num_experts,
                                           std::int64_t out_features, std::int64_t in_features) {
  const kernels::W4A16PackedShape shape =
      kernels::compute_w4a16_packed_shape(out_features, in_features, quant_cfg.group_size);
  const std::int64_t e_i64 = static_cast<std::int64_t>(num_experts);
  const std::string qzeros_name = module_prefix + ".qzeros";

  PackedExpertTensors out{};
  out.qweight = &require_typed_tensor(
      registry, module_prefix + ".qweight", DType::I32,
      {e_i64, shape.num_n_tiles, shape.num_k_tiles, kernels::kW4A16WordsPerTile});
  out.scales = &require_typed_tensor(
      registry, module_prefix + ".scales", DType::F16,
      {e_i64, shape.num_n_tiles, shape.num_groups, kernels::kW4A16ScalesPerTile});
  if (quant_cfg.weight_format == WeightFormat::W4A16_ASYM) {
    out.zeros = &require_typed_tensor(
        registry, qzeros_name, DType::I32,
        {e_i64, shape.num_n_tiles, shape.num_groups, kernels::kW4A16ZeroWordsPerTile});
  } else {
    BARYTE_CHECK(!registry.has_tensor(qzeros_name),
                 "Symmetric W4A16 stacked expert module '" + module_prefix +
                     "' must not contain unexpected .qzeros tensor");
  }
  return out;
}

// Reads separate gate and up experts and uploads one interleaved gate_up stack.
StackedExpertWeights load_fused_gate_up_experts(const SafetensorsRegistry& registry,
                                                const W4A16QuantConfig& quant_cfg,
                                                const std::string& gate_prefix,
                                                const std::string& up_prefix, int num_experts,
                                                std::int64_t intermediate_size,
                                                std::int64_t in_features, cudaStream_t stream) {
  const PackedExpertTensors gate = require_packed_experts(
      registry, quant_cfg, gate_prefix, num_experts, intermediate_size, in_features);
  const PackedExpertTensors up = require_packed_experts(registry, quant_cfg, up_prefix, num_experts,
                                                        intermediate_size, in_features);
  const auto src = kernels::compute_w4a16_packed_shape(intermediate_size, in_features);
  const auto dst = kernels::compute_w4a16_packed_shape(2 * intermediate_size, in_features);
  const auto experts = static_cast<std::size_t>(num_experts);
  std::vector<std::uint32_t> qweight(experts * static_cast<std::size_t>(dst.qweight_words));
  std::vector<__half> scales(experts * static_cast<std::size_t>(dst.scales_elems));
  std::vector<std::uint32_t> zeros(
      gate.zeros != nullptr ? experts * static_cast<std::size_t>(dst.zeros_words) : 0u);

  const auto expert = [&](const PackedExpertTensors& t, std::int64_t e) {
    kernels::W4A16HostView<const std::uint32_t, const __half> v{};
    v.qweight = reinterpret_cast<const std::uint32_t*>(t.qweight->data) + e * src.qweight_words;
    v.scales = reinterpret_cast<const __half*>(t.scales->data) + e * src.scales_elems;
    if (t.zeros != nullptr) {
      v.zeros = reinterpret_cast<const std::uint32_t*>(t.zeros->data) + e * src.zeros_words;
    }
    return v;
  };
  for (std::int64_t e = 0; e < num_experts; ++e) {
    kernels::interleave_packed_gate_up_cpu(
        expert(gate, e), expert(up, e), intermediate_size, in_features,
        {qweight.data() + e * dst.qweight_words, scales.data() + e * dst.scales_elems,
         zeros.empty() ? nullptr : zeros.data() + e * dst.zeros_words});
  }

  const auto upload = [stream](const auto& host) {
    DeviceBuffer buf(host.size() * sizeof(host[0]));
    buf.copy_from_host_async(host.data(), buf.size_bytes(), stream);  // staged before it returns
    return buf;
  };
  return StackedExpertWeights::make_w4a16(quant_cfg.weight_format, upload(qweight), upload(scales),
                                          zeros.empty() ? DeviceBuffer{} : upload(zeros),
                                          num_experts, 2 * intermediate_size, in_features,
                                          quant_cfg.group_size);
}

}  // namespace

bool W4A16QuantConfig::is_module_fp16(std::string_view module_name) const noexcept {
  for (const std::string& entry : fp16_modules) {
    if (entry == module_name) {
      return true;
    }
    // Category aliases such as "router", "lm_head", "embed_tokens".
    if (entry == "router" && module_name.size() >= 9 &&
        module_name.substr(module_name.size() - 9) == ".mlp.gate") {
      return true;
    }
  }
  return false;
}

W4A16QuantConfig W4A16QuantConfig::from_json_string(std::string_view json_text) {
  const json::JsonValue root = json::parse_json(json_text);
  if (!root.is_object()) {
    throw std::runtime_error("W4A16QuantConfig root must be a JSON object");
  }

  W4A16QuantConfig cfg{};
  cfg.format = require_string(root, "format");
  if (cfg.format != kernels::kW4A16FormatName) {
    throw std::runtime_error("Unsupported W4A16 format '" + cfg.format + "'; expected '" +
                             std::string(kernels::kW4A16FormatName) + "'");
  }

  const std::string quant_method = require_string(root, "quant_method");
  if (quant_method == "w4a16_sym") {
    cfg.weight_format = WeightFormat::W4A16_SYM;
  } else if (quant_method == "w4a16_asym") {
    cfg.weight_format = WeightFormat::W4A16_ASYM;
  } else {
    throw std::runtime_error("Unsupported W4A16 quant_method '" + quant_method +
                             "'; expected 'w4a16_sym' or 'w4a16_asym'");
  }

  cfg.source_format = optional_string(root, "source_format", "");
  cfg.bits = require_int32(root, "bits");
  if (cfg.bits != kernels::kW4A16Bits) {
    throw std::runtime_error("Unsupported W4A16 bit width " + std::to_string(cfg.bits) +
                             "; Baryte requires bits == 4");
  }

  cfg.group_size = require_int32(root, "group_size");
  if (cfg.group_size != kernels::kW4A16GroupSize) {
    throw std::runtime_error("Unsupported W4A16 group_size " + std::to_string(cfg.group_size) +
                             "; Baryte canonical layout requires group_size == 128");
  }

  cfg.has_zero_point = require_bool(root, "has_zero_point");
  const bool expected_zp = (cfg.weight_format == WeightFormat::W4A16_ASYM);
  if (cfg.has_zero_point != expected_zp) {
    throw std::runtime_error(
        "W4A16QuantConfig has_zero_point disagrees with quant_method ('" + quant_method + "')");
  }

  cfg.desc_act = require_bool(root, "desc_act");
  if (cfg.desc_act) {
    throw std::runtime_error(
        "Unsupported W4A16 checkpoint with desc_act == true: activation-order row permutations "
        "break coalesced group-scale loading and are explicitly rejected by Baryte");
  }

  cfg.tile_k = require_int32(root, "tile_k");
  cfg.tile_n = require_int32(root, "tile_n");
  if (cfg.tile_k != kernels::kW4A16TileK || cfg.tile_n != kernels::kW4A16TileN) {
    throw std::runtime_error("Unsupported W4A16 tile dimensions (" + std::to_string(cfg.tile_k) +
                             ", " + std::to_string(cfg.tile_n) + "); expected (16, 64)");
  }

  cfg.fused_qkv = optional_bool(root, "fused_qkv", true);
  if (!cfg.fused_qkv) {
    throw std::runtime_error("baryte_w4a16_v1 requires fused_qkv == true");
  }

  cfg.stacked_experts = optional_bool(root, "stacked_experts", true);
  if (!cfg.stacked_experts) {
    throw std::runtime_error("baryte_w4a16_v1 requires stacked_experts == true");
  }

  cfg.interleaved_gate_up = optional_bool(root, "interleaved_gate_up", false);
  cfg.gate_up_interleave_block =
      optional_int32(root, "gate_up_interleave_block", kernels::kW4A16GateUpInterleaveBlock);
  if (cfg.interleaved_gate_up &&
      cfg.gate_up_interleave_block != kernels::kW4A16GateUpInterleaveBlock) {
    throw std::runtime_error("Unsupported gate_up_interleave_block " +
                             std::to_string(cfg.gate_up_interleave_block) + "; expected 8");
  }

  if (root.contains("fp16_modules") && !root.at("fp16_modules").is_null()) {
    const auto& arr = root.at("fp16_modules").as_array();
    cfg.fp16_modules.reserve(arr.size());
    for (const auto& item : arr) {
      cfg.fp16_modules.push_back(item.as_string());
    }
  }

  return cfg;
}

W4A16QuantConfig W4A16QuantConfig::from_file(const std::filesystem::path& path) {
  std::filesystem::path target = path;
  if (std::filesystem::is_directory(target)) {
    target /= kQuantManifestFilename;
  }
  if (!std::filesystem::is_regular_file(target)) {
    throw std::runtime_error("W4A16 quantization manifest not found: '" + target.string() + "'");
  }
  std::ifstream ifs(target, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("Failed to open W4A16 quantization manifest: '" + target.string() +
                             "'");
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return from_json_string(oss.str());
}

std::optional<W4A16QuantConfig> W4A16QuantConfig::try_load_from_dir(
    const std::filesystem::path& model_dir) {
  const std::filesystem::path manifest_path = model_dir / kQuantManifestFilename;
  if (!std::filesystem::exists(manifest_path)) {
    return std::nullopt;
  }
  return from_file(manifest_path);
}

bool W4A16QuantConfig::is_w4a16_checkpoint_dir(const std::filesystem::path& model_dir) {
  return std::filesystem::is_regular_file(model_dir / kQuantManifestFilename);
}

void validate_w4a16_registry_metadata(const SafetensorsRegistry& registry,
                                      const W4A16QuantConfig& quant_cfg) {
  const auto meta_fmt = registry.metadata_value("baryte_format");
  if (meta_fmt.has_value() && *meta_fmt != quant_cfg.format) {
    throw std::runtime_error("Safetensors __metadata__.baryte_format '" + *meta_fmt +
                             "' does not match baryte_quant.json format '" + quant_cfg.format +
                             "'");
  }
  const auto meta_method = registry.metadata_value("baryte_quant_method");
  if (meta_method.has_value()) {
    const std::string expected_method =
        (quant_cfg.weight_format == WeightFormat::W4A16_ASYM) ? "w4a16_asym" : "w4a16_sym";
    if (*meta_method != expected_method) {
      throw std::runtime_error("Safetensors __metadata__.baryte_quant_method '" + *meta_method +
                               "' does not match baryte_quant.json quant_method '" +
                               expected_method + "'");
    }
  }
}

LinearWeight load_w4a16_linear(const SafetensorsRegistry& registry,
                               const W4A16QuantConfig& quant_cfg,
                               const std::string& module_prefix, std::int64_t out_features,
                               std::int64_t in_features, bool load_bias, bool require_bias,
                               cudaStream_t stream) {
  BARYTE_CHECK(out_features > 0 && in_features > 0,
               "load_w4a16_linear requires positive out_features and in_features");

  const std::string qweight_name = module_prefix + ".qweight";
  const std::string scales_name = module_prefix + ".scales";
  const std::string qzeros_name = module_prefix + ".qzeros";
  const std::string fp16_name = module_prefix + ".weight";
  const std::string bias_name = module_prefix + ".bias";

  const bool has_qweight = registry.has_tensor(qweight_name);
  const bool has_fp16 = registry.has_tensor(fp16_name);
  BARYTE_CHECK(!(has_qweight && has_fp16),
               "Ambiguous checkpoint module '" + module_prefix +
                   "': contains both .qweight and .weight");
  BARYTE_CHECK(has_qweight || has_fp16,
               "Missing weight tensor for module '" + module_prefix +
                   "' (expected .qweight or .weight)");

  std::vector<__half> bf16_scratch;
  DeviceBuffer bias_buf;
  if (load_bias && (require_bias || registry.has_tensor(bias_name))) {
    bias_buf = load_f16_tensor_checked(registry, bias_name, {out_features}, bf16_scratch, stream);
  }

  if (has_fp16) {
    BARYTE_CHECK(!registry.has_tensor(scales_name) && !registry.has_tensor(qzeros_name),
                 "FP16 module '" + module_prefix +
                     "' must not also carry stray .scales or .qzeros tensors");
    DeviceBuffer w_buf = load_f16_tensor_checked(registry, fp16_name, {out_features, in_features},
                                                 bf16_scratch, stream);
    return LinearWeight::make_fp16(std::move(w_buf), out_features, in_features,
                                   std::move(bias_buf));
  }

  const kernels::W4A16PackedShape shape =
      kernels::compute_w4a16_packed_shape(out_features, in_features, quant_cfg.group_size);

  const HostTensorView& qw_tv = require_typed_tensor(
      registry, qweight_name, DType::I32,
      {shape.num_n_tiles, shape.num_k_tiles, kernels::kW4A16WordsPerTile});
  const HostTensorView& sc_tv = require_typed_tensor(
      registry, scales_name, DType::F16,
      {shape.num_n_tiles, shape.num_groups, kernels::kW4A16ScalesPerTile});

  DeviceBuffer qweight_buf = upload_raw_tensor(qw_tv, 16u, stream);
  DeviceBuffer scales_buf = upload_raw_tensor(sc_tv, 16u, stream);
  DeviceBuffer zeros_buf;

  if (quant_cfg.weight_format == WeightFormat::W4A16_ASYM) {
    const HostTensorView& qz_tv = require_typed_tensor(
        registry, qzeros_name, DType::I32,
        {shape.num_n_tiles, shape.num_groups, kernels::kW4A16ZeroWordsPerTile});
    zeros_buf = upload_raw_tensor(qz_tv, 16u, stream);
  } else {
    BARYTE_CHECK(!registry.has_tensor(qzeros_name),
                 "Symmetric W4A16 module '" + module_prefix +
                     "' must not contain unexpected .qzeros tensor");
  }

  return LinearWeight::make_w4a16(quant_cfg.weight_format, std::move(qweight_buf),
                                  std::move(scales_buf), std::move(zeros_buf), out_features,
                                  in_features, quant_cfg.group_size, std::move(bias_buf));
}

StackedExpertWeights load_w4a16_stacked_experts(const SafetensorsRegistry& registry,
                                                const W4A16QuantConfig& quant_cfg,
                                                const std::string& module_prefix, int num_experts,
                                                std::int64_t out_features, std::int64_t in_features,
                                                cudaStream_t stream) {
  BARYTE_CHECK(num_experts > 0 && out_features > 0 && in_features > 0,
               "load_w4a16_stacked_experts requires positive num_experts and matrix dimensions");

  const std::string qweight_name = module_prefix + ".qweight";
  const std::string scales_name = module_prefix + ".scales";
  const std::string qzeros_name = module_prefix + ".qzeros";
  const std::string fp16_name = module_prefix + ".weight";

  const bool has_qweight = registry.has_tensor(qweight_name);
  const bool has_fp16 = registry.has_tensor(fp16_name);
  BARYTE_CHECK(!(has_qweight && has_fp16),
               "Ambiguous stacked expert module '" + module_prefix +
                   "': contains both .qweight and .weight");
  BARYTE_CHECK(has_qweight || has_fp16,
               "Missing stacked expert weight tensor for '" + module_prefix + "'");

  if (has_fp16) {
    BARYTE_CHECK(!registry.has_tensor(scales_name) && !registry.has_tensor(qzeros_name),
                 "FP16 stacked expert module '" + module_prefix +
                     "' must not carry stray .scales or .qzeros tensors");
    std::vector<__half> bf16_scratch;
    DeviceBuffer w_buf = load_f16_tensor_checked(
        registry, fp16_name, {static_cast<std::int64_t>(num_experts), out_features, in_features},
        bf16_scratch, stream);
    StackedExpertWeights out{};
    out.format = WeightFormat::FP16;
    out.num_experts = num_experts;
    out.out_features = out_features;
    out.in_features = in_features;
    out.group_size = 0;
    out.weight = std::move(w_buf);
    return out;
  }

  const PackedExpertTensors packed = require_packed_experts(registry, quant_cfg, module_prefix,
                                                            num_experts, out_features, in_features);
  DeviceBuffer qweight_buf = upload_raw_tensor(*packed.qweight, 16u, stream);
  DeviceBuffer scales_buf = upload_raw_tensor(*packed.scales, 16u, stream);
  DeviceBuffer zeros_buf;
  if (packed.zeros != nullptr) {
    zeros_buf = upload_raw_tensor(*packed.zeros, 16u, stream);
  }

  return StackedExpertWeights::make_w4a16(quant_cfg.weight_format, std::move(qweight_buf),
                                          std::move(scales_buf), std::move(zeros_buf), num_experts,
                                          out_features, in_features, quant_cfg.group_size);
}

W4A16LayerWeights load_w4a16_layer_weights(const ModelConfig& config,
                                           const W4A16QuantConfig& quant_cfg, int layer_idx,
                                           const SafetensorsRegistry& registry,
                                           cudaStream_t stream, bool fuse_gate_up) {
  BARYTE_CHECK(config.num_hidden_layers > 0, "ModelConfig num_hidden_layers must be positive");
  BARYTE_CHECK(layer_idx >= 0 && layer_idx < config.num_hidden_layers,
               "load_w4a16_layer_weights layer_idx out of range");
  validate_w4a16_registry_metadata(registry, quant_cfg);

  const std::int64_t h = config.hidden_size;
  const std::int64_t q_dim = config.q_dim();
  const std::int64_t kv_dim = config.kv_dim();
  const std::int64_t qkv_dim = q_dim + 2 * kv_dim;
  const std::int64_t q_norm_dim = config.q_norm_dim();
  const std::int64_t k_norm_dim = config.k_norm_dim();
  const std::string prefix = "model.layers." + std::to_string(layer_idx) + ".";
  std::vector<__half> bf16_scratch;

  W4A16LayerWeights out{};
  out.layer_idx = layer_idx;
  out.is_moe = config.is_moe_layer(layer_idx);

  out.input_layernorm_weight = load_f16_tensor_checked(
      registry, prefix + "input_layernorm.weight", {h}, bf16_scratch, stream);
  out.post_attention_layernorm_weight = load_f16_tensor_checked(
      registry, prefix + "post_attention_layernorm.weight", {h}, bf16_scratch, stream);

  out.attention.q_dim = q_dim;
  out.attention.kv_dim = kv_dim;
  out.attention.qkv_proj = load_w4a16_linear(
      registry, quant_cfg, prefix + "self_attn.qkv_proj", qkv_dim, h, /*load_bias=*/true,
      /*require_bias=*/config.attention_bias, stream);
  out.attention.o_proj = load_w4a16_linear(
      registry, quant_cfg, prefix + "self_attn.o_proj", h, q_dim, /*load_bias=*/true,
      /*require_bias=*/config.attention_bias, stream);
  out.attention.q_norm_weight = load_f16_tensor_checked(
      registry, prefix + "self_attn.q_norm.weight", {q_norm_dim}, bf16_scratch, stream);
  out.attention.k_norm_weight = load_f16_tensor_checked(
      registry, prefix + "self_attn.k_norm.weight", {k_norm_dim}, bf16_scratch, stream);

  if (out.is_moe) {
    const std::int64_t i_moe = config.moe_intermediate_size;
    out.moe.num_experts = config.num_experts;
    out.moe.top_k = config.num_experts_per_tok;
    out.moe.norm_topk_prob = config.norm_topk_prob;
    out.moe.gate_up_interleaved = quant_cfg.interleaved_gate_up;

    out.moe.router = load_w4a16_linear(registry, quant_cfg, prefix + "mlp.gate", config.num_experts,
                                       h, /*load_bias=*/false, /*require_bias=*/false, stream);

    const std::string gate_up_prefix = prefix + "mlp.experts.gate_up_proj";
    const std::string gate_prefix = prefix + "mlp.experts.gate_proj";
    const std::string up_prefix = prefix + "mlp.experts.up_proj";

    if (quant_cfg.interleaved_gate_up) {
      BARYTE_CHECK((i_moe % kernels::kW4A16GateUpInterleaveBlock) == 0,
                   "Interleaved gate_up_proj requires moe_intermediate_size divisible by 8");
      BARYTE_CHECK(!registry.has_tensor(gate_prefix + ".qweight") &&
                       !registry.has_tensor(gate_prefix + ".weight") &&
                       !registry.has_tensor(up_prefix + ".qweight") &&
                       !registry.has_tensor(up_prefix + ".weight"),
                   "Interleaved W4A16 checkpoint must not carry separate gate_proj/up_proj tensors");
      out.moe.gate_up_proj = load_w4a16_stacked_experts(
          registry, quant_cfg, gate_up_prefix, config.num_experts, 2 * i_moe, h, stream);
    } else {
      BARYTE_CHECK(!registry.has_tensor(gate_up_prefix + ".qweight") &&
                       !registry.has_tensor(gate_up_prefix + ".weight"),
                   "Non-interleaved W4A16 checkpoint must not carry stray gate_up_proj tensors");
      if (fuse_gate_up && i_moe % kernels::kW4A16GateUpInterleaveBlock == 0 &&
          registry.has_tensor(gate_prefix + ".qweight") &&
          registry.has_tensor(up_prefix + ".qweight")) {
        BARYTE_CHECK(!registry.has_tensor(gate_prefix + ".weight") &&
                         !registry.has_tensor(up_prefix + ".weight"),
                     "Ambiguous stacked expert module: contains both .qweight and .weight");
        out.moe.gate_up_interleaved = true;
        out.moe.gate_up_proj = load_fused_gate_up_experts(
            registry, quant_cfg, gate_prefix, up_prefix, config.num_experts, i_moe, h, stream);
      } else {
        out.moe.gate_proj = load_w4a16_stacked_experts(
            registry, quant_cfg, gate_prefix, config.num_experts, i_moe, h, stream);
        out.moe.up_proj = load_w4a16_stacked_experts(
            registry, quant_cfg, up_prefix, config.num_experts, i_moe, h, stream);
      }
    }
    out.moe.down_proj = load_w4a16_stacked_experts(
        registry, quant_cfg, prefix + "mlp.experts.down_proj", config.num_experts, h, i_moe,
        stream);
  } else {
    const std::int64_t inter = config.intermediate_size;
    out.dense_mlp.gate_proj = load_w4a16_linear(
        registry, quant_cfg, prefix + "mlp.gate_proj", inter, h, /*load_bias=*/false,
        /*require_bias=*/false, stream);
    out.dense_mlp.up_proj = load_w4a16_linear(
        registry, quant_cfg, prefix + "mlp.up_proj", inter, h, /*load_bias=*/false,
        /*require_bias=*/false, stream);
    out.dense_mlp.down_proj = load_w4a16_linear(
        registry, quant_cfg, prefix + "mlp.down_proj", h, inter, /*load_bias=*/false,
        /*require_bias=*/false, stream);
  }

  BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

}  // namespace baryte
