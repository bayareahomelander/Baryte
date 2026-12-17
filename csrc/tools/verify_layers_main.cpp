#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "core/tensor_view.h"
#include "kernels/elementwise/embedding.h"
#include "kernels/elementwise/rmsnorm.h"
#include "kernels/linear/cublas_gemm.h"
#include "runtime/kv_cache/contiguous_kv_cache.h"
#include "runtime/loader/model_config.h"
#include "runtime/loader/safetensors.h"
#include "runtime/loader/tensor_convert.h"
#include "runtime/loader/w4a16_loader.h"
#include "runtime/model/forward_context.h"
#include "runtime/model/rope_cache.h"
#include "runtime/model/transformer_layer.h"

namespace {

struct ParityMetrics {
  double max_abs_err{0.0};
  double rmse{0.0};
  double max_token_rel_rmse{0.0};
  double max_elem_tol_ratio{0.0};
  std::size_t elem_tol_violations{0};
  double cosine_sim{1.0};
  bool all_finite{true};
};

struct PrefillLayerReport {
  int layer{0};
  ParityMetrics isolated;
  ParityMetrics chained;
};

struct DecodeLayerReport {
  int layer{0};
  ParityMetrics chained;
};

std::string escape_json(std::string_view input) {
  std::ostringstream oss;
  for (const char ch : input) {
    switch (ch) {
      case '"':
        oss << "\\\"";
        break;
      case '\\':
        oss << "\\\\";
        break;
      case '\n':
        oss << "\\n";
        break;
      case '\r':
        oss << "\\r";
        break;
      case '\t':
        oss << "\\t";
        break;
      default:
        oss << ch;
        break;
    }
  }
  return oss.str();
}

double parse_double_strict(const std::string& text, const char* flag_name) {
  std::size_t idx = 0;
  const double value = std::stod(text, &idx);
  BARYTE_CHECK(idx == text.size(), std::string("Invalid floating-point argument for ") + flag_name);
  BARYTE_CHECK(std::isfinite(value), std::string("Non-finite argument for ") + flag_name);
  return value;
}

void write_metric_value(std::ostringstream& oss, double v) {
  if (std::isfinite(v)) {
    oss << std::setprecision(12) << v;
  } else {
    oss << "null";
  }
}

void write_metrics_json(std::ostringstream& oss, const ParityMetrics& m) {
  oss << "{\"all_finite\": " << (m.all_finite ? "true" : "false") << ", \"max_abs_err\": ";
  write_metric_value(oss, m.max_abs_err);
  oss << ", \"rmse\": ";
  write_metric_value(oss, m.rmse);
  oss << ", \"max_token_rel_rmse\": ";
  write_metric_value(oss, m.max_token_rel_rmse);
  oss << ", \"max_elem_tol_ratio\": ";
  write_metric_value(oss, m.max_elem_tol_ratio);
  oss << ", \"elem_tol_violations\": " << m.elem_tol_violations;
  oss << ", \"cosine_sim\": ";
  write_metric_value(oss, m.cosine_sim);
  oss << "}";
}

double read_ref_element_f64(const baryte::HostTensorView& ref_tv, std::size_t idx) {
  if (ref_tv.dtype == baryte::DType::F16) {
    return static_cast<double>(__half2float(ref_tv.data_as<__half>()[idx]));
  }
  if (ref_tv.dtype == baryte::DType::BF16) {
    return static_cast<double>(baryte::bf16_bits_to_f32(ref_tv.data_as<std::uint16_t>()[idx]));
  }
  if (ref_tv.dtype == baryte::DType::F32) {
    return static_cast<double>(ref_tv.data_as<float>()[idx]);
  }
  throw std::runtime_error("Reference tensor '" + ref_tv.name + "' has unsupported dtype " +
                           std::string(baryte::dtype_name(ref_tv.dtype)));
}

ParityMetrics compute_parity_f64(const std::vector<__half>& actual,
                                 const baryte::HostTensorView& ref_tv, std::int64_t hidden_size,
                                 double atol, double rtol, double rel_rmse_eps) {
  BARYTE_CHECK(ref_tv.dtype == baryte::DType::F16 || ref_tv.dtype == baryte::DType::BF16 ||
                   ref_tv.dtype == baryte::DType::F32,
               "Reference tensor '" + ref_tv.name + "' must have F16, BF16, or F32 dtype");
  const std::int64_t ref_numel = ref_tv.numel();
  BARYTE_CHECK(ref_numel >= 0 && static_cast<std::size_t>(ref_numel) == actual.size(),
               "Reference tensor '" + ref_tv.name + "' element count mismatch");
  BARYTE_CHECK(ref_tv.valid(), "Reference tensor '" + ref_tv.name + "' has null host pointer");
  BARYTE_CHECK(hidden_size > 0, "compute_parity_f64 requires hidden_size > 0");
  BARYTE_CHECK(actual.size() % static_cast<std::size_t>(hidden_size) == 0,
               "compute_parity_f64 actual.size() must be divisible by hidden_size");

  ParityMetrics metrics{};
  if (actual.empty()) {
    return metrics;
  }

  const std::size_t h_sz = static_cast<std::size_t>(hidden_size);
  const std::size_t num_tokens = actual.size() / h_sz;
  double sum_sq_err = 0.0;
  double dot = 0.0;
  double norm_a = 0.0;
  double norm_r = 0.0;

  for (std::size_t t = 0; t < num_tokens; ++t) {
    const std::size_t base = t * h_sz;
    double tok_sq_err = 0.0;
    double tok_sq_ref = 0.0;

    // Pass 1: validate finiteness and compute per-token reference RMS scale.
    for (std::size_t d = 0; d < h_sz; ++d) {
      const std::size_t i = base + d;
      const double a = static_cast<double>(__half2float(actual[i]));
      const double r = read_ref_element_f64(ref_tv, i);
      if (!std::isfinite(a) || !std::isfinite(r)) {
        metrics.all_finite = false;
        metrics.max_abs_err = std::numeric_limits<double>::infinity();
        metrics.rmse = std::numeric_limits<double>::infinity();
        metrics.max_token_rel_rmse = std::numeric_limits<double>::infinity();
        metrics.max_elem_tol_ratio = std::numeric_limits<double>::infinity();
        metrics.elem_tol_violations = actual.size();
        metrics.cosine_sim = 0.0;
        return metrics;
      }
      const double diff = a - r;
      const double abs_diff = std::abs(diff);
      metrics.max_abs_err = (std::max)(metrics.max_abs_err, abs_diff);

      const double sq_err = diff * diff;
      tok_sq_err += sq_err;
      tok_sq_ref += r * r;
      sum_sq_err += sq_err;
      dot += a * r;
      norm_a += a * a;
      norm_r += r * r;
    }

    const double rmse_t = std::sqrt(tok_sq_err / static_cast<double>(h_sz));
    const double rms_t = std::sqrt(tok_sq_ref / static_cast<double>(h_sz));
    const double rel_rmse_t = rmse_t / (std::max)(rms_t, rel_rmse_eps);
    metrics.max_token_rel_rmse = (std::max)(metrics.max_token_rel_rmse, rel_rmse_t);

    // Pass 2: token-scale-aware elementwise bound |a - r| <= atol + rtol * max(|r|, rms_t).
    // Scaling by max(|r|, rms_t) handles zero-crossing channels whose FP16 dot-product / RMSNorm
    // rounding error scales with the token RMS rather than the cancelled scalar |r|.
    for (std::size_t d = 0; d < h_sz; ++d) {
      const std::size_t i = base + d;
      const double a = static_cast<double>(__half2float(actual[i]));
      const double r = read_ref_element_f64(ref_tv, i);
      const double abs_diff = std::abs(a - r);
      const double scale = (std::max)(std::abs(r), rms_t);
      const double bound = atol + rtol * scale;
      if (abs_diff > bound) {
        metrics.elem_tol_violations += 1;
      }
      const double ratio = (bound > 0.0)
                               ? (abs_diff / bound)
                               : ((abs_diff == 0.0) ? 0.0 : std::numeric_limits<double>::infinity());
      metrics.max_elem_tol_ratio = (std::max)(metrics.max_elem_tol_ratio, ratio);
    }
  }

  metrics.rmse = std::sqrt(sum_sq_err / static_cast<double>(actual.size()));
  if (norm_a == 0.0 && norm_r == 0.0) {
    metrics.cosine_sim = 1.0;
  } else if (norm_a == 0.0 || norm_r == 0.0) {
    metrics.cosine_sim = 0.0;
  } else {
    metrics.cosine_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_r));
  }
  return metrics;
}

void print_usage(const char* argv0) {
  std::cout << "Usage: " << (argv0 ? argv0 : "baryte_verify_layers")
            << " --model-dir <dir> [--ref-io <path>] [--min-cosine <double>] "
               "[--max-token-rel-rmse <double>] [--rel-rmse-eps <double>] "
               "[--atol <double>] [--rtol <double>] [--max-abs-err <double>] "
               "[--no-final-norm]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path model_dir;
  std::filesystem::path ref_io_path;
  double min_cosine = 0.9999;
  double max_token_rel_rmse_tol = 2e-3;
  double rel_rmse_eps = 1e-6;
  double atol = 1e-3;
  double rtol = 5e-3;
  std::optional<double> max_abs_err_tol;
  bool no_final_norm = false;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      if (arg == "-h" || arg == "--help") {
        print_usage(argv[0]);
        return 0;
      }
      if (arg == "--model-dir" && i + 1 < argc) {
        model_dir = argv[++i];
      } else if (arg == "--ref-io" && i + 1 < argc) {
        ref_io_path = argv[++i];
      } else if (arg == "--min-cosine" && i + 1 < argc) {
        min_cosine = parse_double_strict(argv[++i], "--min-cosine");
      } else if (arg == "--max-token-rel-rmse" && i + 1 < argc) {
        max_token_rel_rmse_tol = parse_double_strict(argv[++i], "--max-token-rel-rmse");
      } else if (arg == "--rel-rmse-eps" && i + 1 < argc) {
        rel_rmse_eps = parse_double_strict(argv[++i], "--rel-rmse-eps");
      } else if (arg == "--atol" && i + 1 < argc) {
        atol = parse_double_strict(argv[++i], "--atol");
      } else if (arg == "--rtol" && i + 1 < argc) {
        rtol = parse_double_strict(argv[++i], "--rtol");
      } else if (arg == "--max-abs-err" && i + 1 < argc) {
        max_abs_err_tol = parse_double_strict(argv[++i], "--max-abs-err");
      } else if (arg == "--no-final-norm") {
        no_final_norm = true;
      } else {
        std::cerr << "Invalid or incomplete argument: " << arg << '\n';
        print_usage(argv[0]);
        return 1;
      }
    }

    if (model_dir.empty()) {
      std::cerr << "--model-dir is required.\n";
      print_usage(argv[0]);
      return 1;
    }

    BARYTE_CHECK(min_cosine >= -1.0 && min_cosine <= 1.0, "--min-cosine must be in [-1, 1]");
    BARYTE_CHECK(max_token_rel_rmse_tol >= 0.0, "--max-token-rel-rmse must be non-negative");
    BARYTE_CHECK(rel_rmse_eps > 0.0, "--rel-rmse-eps must be positive");
    BARYTE_CHECK(atol >= 0.0, "--atol must be non-negative");
    BARYTE_CHECK(rtol >= 0.0, "--rtol must be non-negative");
    BARYTE_CHECK(!max_abs_err_tol.has_value() || *max_abs_err_tol >= 0.0,
                 "--max-abs-err must be non-negative");

    if (ref_io_path.empty()) {
      ref_io_path = model_dir / "reference_io.safetensors";
    }

    const baryte::ModelConfig config = baryte::ModelConfig::from_file(model_dir);
    const baryte::SafetensorsRegistry registry = baryte::SafetensorsRegistry::open_dir(model_dir);
    const std::optional<baryte::W4A16QuantConfig> quant_cfg =
        baryte::W4A16QuantConfig::try_load_from_dir(model_dir);
    if (quant_cfg.has_value()) {
      baryte::validate_w4a16_registry_metadata(registry, *quant_cfg);
    }
    const baryte::SafetensorsFile ref_io = baryte::SafetensorsFile::open(ref_io_path);

    baryte::CudaStream stream;
    baryte::kernels::CublasHandle cublas;
    std::vector<__half> bf16_scratch;

    std::vector<baryte::TransformerLayer> layers;
    layers.reserve(static_cast<std::size_t>(config.num_hidden_layers));
    for (int l = 0; l < config.num_hidden_layers; ++l) {
      if (quant_cfg.has_value()) {
        layers.push_back(baryte::TransformerLayer::load_from_w4a16_registry(
            config, *quant_cfg, l, registry, stream.get()));
      } else {
        layers.push_back(
            baryte::TransformerLayer::load_from_registry(config, l, registry, stream.get()));
      }
    }

    BARYTE_CHECK(ref_io.has_tensor("hidden_states.embed"),
                 "Reference IO missing 'hidden_states.embed'");
    const baryte::HostTensorView& embed_tv = ref_io.get_tensor("hidden_states.embed");
    BARYTE_CHECK(embed_tv.dtype == baryte::DType::F16 || embed_tv.dtype == baryte::DType::BF16,
                 "'hidden_states.embed' must be F16 or BF16");
    BARYTE_CHECK(embed_tv.shape.size() == 3, "'hidden_states.embed' must have shape [B, T, H]");
    BARYTE_CHECK(embed_tv.shape[0] >= 1 && embed_tv.shape[1] >= 1,
                 "'hidden_states.embed' batch_size and seq_len must be >= 1");
    BARYTE_CHECK(embed_tv.shape[2] == config.hidden_size,
                 "'hidden_states.embed' hidden_size mismatch with config");

    const std::int64_t batch_size = embed_tv.shape[0];
    const std::int64_t seq_len = embed_tv.shape[1];
    const std::int64_t hidden_size = config.hidden_size;
    const std::size_t prefill_elems =
        static_cast<std::size_t>(batch_size * seq_len * hidden_size);
    const std::size_t prefill_f16_bytes = prefill_elems * sizeof(__half);

    const bool final_norm_applied = !no_final_norm && registry.has_tensor("model.norm.weight");
    baryte::DeviceBuffer d_final_norm_w;
    if (final_norm_applied) {
      const baryte::HostTensorView& norm_w_tv = registry.get_tensor("model.norm.weight");
      BARYTE_CHECK(norm_w_tv.dtype == baryte::DType::F16 || norm_w_tv.dtype == baryte::DType::BF16,
                   "'model.norm.weight' must have F16 or BF16 dtype");
      BARYTE_CHECK(norm_w_tv.shape.size() == 1 && norm_w_tv.shape[0] == hidden_size,
                   "'model.norm.weight' shape mismatch with [hidden_size]");
      BARYTE_CHECK(norm_w_tv.valid(), "'model.norm.weight' has null host data pointer");
      d_final_norm_w.allocate(static_cast<std::size_t>(hidden_size) * sizeof(__half));
      baryte::upload_f16_or_bf16_to_device(norm_w_tv, d_final_norm_w.data(), bf16_scratch,
                                           stream.get());
    }

    for (int l = 0; l < config.num_hidden_layers; ++l) {
      const std::string key = "hidden_states.layer_" + std::to_string(l);
      BARYTE_CHECK(ref_io.has_tensor(key), "Reference IO missing '" + key + "'");
      const baryte::HostTensorView& layer_tv = ref_io.get_tensor(key);
      BARYTE_CHECK(layer_tv.dtype == baryte::DType::F16 || layer_tv.dtype == baryte::DType::BF16,
                   "'" + key + "' must be F16 or BF16");
      BARYTE_CHECK(layer_tv.shape.size() == 3 && layer_tv.shape[0] == batch_size &&
                       layer_tv.shape[1] == seq_len && layer_tv.shape[2] == hidden_size,
                   "'" + key + "' shape mismatch with [B, T, H]");
    }

    const bool has_decode = ref_io.has_tensor("decode_input_id") &&
                            ref_io.has_tensor("decode_hidden_states.layer_0") &&
                            registry.has_tensor("model.embed_tokens.weight");
    std::int64_t decode_steps = 0;
    if (has_decode) {
      const baryte::HostTensorView& decode_id_tv = ref_io.get_tensor("decode_input_id");
      BARYTE_CHECK(decode_id_tv.dtype == baryte::DType::I64 ||
                       decode_id_tv.dtype == baryte::DType::I32,
                   "'decode_input_id' must be I64 or I32");
      if (decode_id_tv.shape.size() == 1 && decode_id_tv.shape[0] == batch_size) {
        decode_steps = 1;
      } else if (decode_id_tv.shape.size() == 2 && decode_id_tv.shape[0] == batch_size &&
                 decode_id_tv.shape[1] >= 1) {
        decode_steps = decode_id_tv.shape[1];
      } else {
        BARYTE_CHECK(false, "'decode_input_id' shape must be [B] or [B, S_dec] with S_dec >= 1");
      }
    }

    baryte::TransformerLayerWorkspace workspace;
    workspace.ensure_capacity(config, batch_size * seq_len, quant_cfg.has_value());

    const std::int64_t kv_max_seq = (std::max)(seq_len + decode_steps + 16, std::int64_t{32});
    const std::int64_t rope_max_seq =
        (std::max)(static_cast<std::int64_t>(config.max_position_embeddings), kv_max_seq);
    const baryte::RopeCache rope_cache =
        baryte::RopeCache::build(rope_max_seq, config.head_dim, config.rope_theta, stream.get());

    baryte::ContiguousKVCache isolated_kv =
        baryte::ContiguousKVCache::from_model_config(config, kv_max_seq, batch_size);
    baryte::ContiguousKVCache chained_kv =
        baryte::ContiguousKVCache::from_model_config(config, kv_max_seq, batch_size);
    baryte::AttentionContext isolated_ctx =
        baryte::AttentionContext::from_contiguous_kv(isolated_kv, rope_cache.view());
    baryte::AttentionContext chained_ctx =
        baryte::AttentionContext::from_contiguous_kv(chained_kv, rope_cache.view());
    const baryte::ForwardBatch prefill_batch =
        baryte::ForwardBatch::contiguous(batch_size, seq_len);

    baryte::DeviceBuffer d_iso_in(prefill_f16_bytes);
    baryte::DeviceBuffer d_iso_out(prefill_f16_bytes);
    baryte::DeviceBuffer d_chain(prefill_f16_bytes);
    baryte::upload_f16_or_bf16_to_device(embed_tv, d_chain.data(), bf16_scratch, stream.get());

    std::vector<__half> h_iso(prefill_elems);
    std::vector<__half> h_chain(prefill_elems);
    std::vector<PrefillLayerReport> prefill_reports;
    prefill_reports.reserve(static_cast<std::size_t>(config.num_hidden_layers));

    isolated_kv.reset();
    for (int l = 0; l < config.num_hidden_layers; ++l) {
      const baryte::HostTensorView& iso_in_tv =
          (l == 0) ? embed_tv : ref_io.get_tensor("hidden_states.layer_" + std::to_string(l - 1));
      baryte::upload_f16_or_bf16_to_device(iso_in_tv, d_iso_in.data(), bf16_scratch, stream.get());

      const std::size_t layer_idx_sz = static_cast<std::size_t>(l);
      const bool is_last_layer = (l == config.num_hidden_layers - 1);

      layers[layer_idx_sz].forward(d_iso_in.data_as<__half>(), d_iso_out.data_as<__half>(),
                                   prefill_batch, isolated_ctx, cublas.get(), workspace,
                                   stream.get());
      if (is_last_layer && final_norm_applied) {
        baryte::kernels::launch_rmsnorm_f16(
            d_iso_out.data_as<__half>(), d_final_norm_w.data_as<__half>(),
            d_iso_out.data_as<__half>(), batch_size * seq_len, hidden_size, config.rms_norm_eps,
            stream.get());
      }
      d_iso_out.copy_to_host_async(h_iso.data(), prefill_f16_bytes, stream.get());

      layers[layer_idx_sz].forward(d_chain.data_as<__half>(), d_chain.data_as<__half>(),
                                   prefill_batch, chained_ctx, cublas.get(), workspace,
                                   stream.get());
      if (is_last_layer && final_norm_applied) {
        baryte::kernels::launch_rmsnorm_f16(
            d_chain.data_as<__half>(), d_final_norm_w.data_as<__half>(), d_chain.data_as<__half>(),
            batch_size * seq_len, hidden_size, config.rms_norm_eps, stream.get());
      }
      d_chain.copy_to_host_async(h_chain.data(), prefill_f16_bytes, stream.get());

      stream.synchronize();

      const baryte::HostTensorView& ref_tv =
          ref_io.get_tensor("hidden_states.layer_" + std::to_string(l));
      PrefillLayerReport report{};
      report.layer = l;
      report.isolated = compute_parity_f64(h_iso, ref_tv, hidden_size, atol, rtol, rel_rmse_eps);
      report.chained = compute_parity_f64(h_chain, ref_tv, hidden_size, atol, rtol, rel_rmse_eps);
      prefill_reports.push_back(report);
    }

    std::vector<DecodeLayerReport> decode_reports;
    if (has_decode) {
      const baryte::HostTensorView& embed_w_tv = registry.get_tensor("model.embed_tokens.weight");
      BARYTE_CHECK(embed_w_tv.dtype == baryte::DType::F16 ||
                       embed_w_tv.dtype == baryte::DType::BF16,
                   "'model.embed_tokens.weight' must have F16 or BF16 dtype");
      BARYTE_CHECK(embed_w_tv.shape.size() == 2 && embed_w_tv.shape[0] == config.vocab_size &&
                       embed_w_tv.shape[1] == hidden_size,
                   "'model.embed_tokens.weight' shape mismatch with [vocab_size, hidden_size]");

      for (int l = 0; l < config.num_hidden_layers; ++l) {
        const std::string key = "decode_hidden_states.layer_" + std::to_string(l);
        BARYTE_CHECK(ref_io.has_tensor(key), "Reference IO missing '" + key + "'");
        const baryte::HostTensorView& ref_decode_tv = ref_io.get_tensor(key);
        BARYTE_CHECK(ref_decode_tv.dtype == baryte::DType::F16 ||
                         ref_decode_tv.dtype == baryte::DType::BF16,
                     "'" + key + "' must be F16 or BF16");
        const bool valid_decode_shape =
            (ref_decode_tv.shape.size() == 3 && ref_decode_tv.shape[0] == batch_size &&
             ref_decode_tv.shape[1] == decode_steps && ref_decode_tv.shape[2] == hidden_size) ||
            (decode_steps == 1 && ref_decode_tv.shape.size() == 2 &&
             ref_decode_tv.shape[0] == batch_size && ref_decode_tv.shape[1] == hidden_size);
        BARYTE_CHECK(valid_decode_shape,
                     "'" + key + "' shape must be [B, S_dec, H] (or [B, H] when S_dec == 1)");
      }

      const baryte::HostTensorView& decode_id_tv = ref_io.get_tensor("decode_input_id");
      const std::size_t embed_w_bytes =
          static_cast<std::size_t>(config.vocab_size) * static_cast<std::size_t>(hidden_size) *
          sizeof(__half);
      baryte::DeviceBuffer d_embed_w(embed_w_bytes);
      baryte::upload_f16_or_bf16_to_device(embed_w_tv, d_embed_w.data(), bf16_scratch,
                                           stream.get());

      const std::size_t id_elem_bytes =
          (decode_id_tv.dtype == baryte::DType::I64) ? sizeof(std::int64_t) : sizeof(std::int32_t);
      baryte::DeviceBuffer d_step_ids(static_cast<std::size_t>(batch_size) * id_elem_bytes);

      const std::size_t step_elems = static_cast<std::size_t>(batch_size * hidden_size);
      const std::size_t step_bytes = step_elems * sizeof(__half);
      baryte::DeviceBuffer d_decode_hidden(step_bytes);

      std::vector<__half> h_step(step_elems);
      std::vector<std::int64_t> h_step_ids_i64(static_cast<std::size_t>(batch_size));
      std::vector<std::int32_t> h_step_ids_i32(static_cast<std::size_t>(batch_size));
      std::vector<std::vector<__half>> h_decode_all(
          static_cast<std::size_t>(config.num_hidden_layers),
          std::vector<__half>(static_cast<std::size_t>(batch_size * decode_steps * hidden_size)));

      for (std::int64_t step = 0; step < decode_steps; ++step) {
        if (decode_id_tv.dtype == baryte::DType::I64) {
          const auto* all_ids = decode_id_tv.data_as<std::int64_t>();
          for (std::int64_t b = 0; b < batch_size; ++b) {
            h_step_ids_i64[static_cast<std::size_t>(b)] = all_ids[b * decode_steps + step];
          }
          d_step_ids.copy_from_host_async(h_step_ids_i64.data(),
                                          static_cast<std::size_t>(batch_size) *
                                              sizeof(std::int64_t),
                                          stream.get());
          baryte::kernels::launch_embedding_f16(
              d_embed_w.data_as<__half>(), d_step_ids.data_as<std::int64_t>(),
              d_decode_hidden.data_as<__half>(), batch_size, config.vocab_size, hidden_size,
              stream.get());
        } else {
          const auto* all_ids = decode_id_tv.data_as<std::int32_t>();
          for (std::int64_t b = 0; b < batch_size; ++b) {
            h_step_ids_i32[static_cast<std::size_t>(b)] = all_ids[b * decode_steps + step];
          }
          d_step_ids.copy_from_host_async(h_step_ids_i32.data(),
                                          static_cast<std::size_t>(batch_size) *
                                              sizeof(std::int32_t),
                                          stream.get());
          baryte::kernels::launch_embedding_i32_f16(
              d_embed_w.data_as<__half>(), d_step_ids.data_as<std::int32_t>(),
              d_decode_hidden.data_as<__half>(), batch_size, config.vocab_size, hidden_size,
              stream.get());
        }

        const baryte::ForwardBatch decode_batch = baryte::ForwardBatch::contiguous(batch_size, 1);
        for (int l = 0; l < config.num_hidden_layers; ++l) {
          const std::size_t layer_idx_sz = static_cast<std::size_t>(l);
          layers[layer_idx_sz].forward(d_decode_hidden.data_as<__half>(),
                                       d_decode_hidden.data_as<__half>(), decode_batch, chained_ctx,
                                       cublas.get(), workspace, stream.get());
          if (l == config.num_hidden_layers - 1 && final_norm_applied) {
            baryte::kernels::launch_rmsnorm_f16(
                d_decode_hidden.data_as<__half>(), d_final_norm_w.data_as<__half>(),
                d_decode_hidden.data_as<__half>(), batch_size, hidden_size, config.rms_norm_eps,
                stream.get());
          }
          d_decode_hidden.copy_to_host_async(h_step.data(), step_bytes, stream.get());
          stream.synchronize();

          const std::size_t h_sz = static_cast<std::size_t>(hidden_size);
          for (std::int64_t b = 0; b < batch_size; ++b) {
            const std::size_t dst_off =
                static_cast<std::size_t>((b * decode_steps + step) * hidden_size);
            const std::size_t src_off = static_cast<std::size_t>(b * hidden_size);
            std::memcpy(h_decode_all[layer_idx_sz].data() + dst_off, h_step.data() + src_off,
                        h_sz * sizeof(__half));
          }
        }
      }

      decode_reports.reserve(static_cast<std::size_t>(config.num_hidden_layers));
      for (int l = 0; l < config.num_hidden_layers; ++l) {
        const std::string key = "decode_hidden_states.layer_" + std::to_string(l);
        const baryte::HostTensorView& ref_decode_tv = ref_io.get_tensor(key);
        DecodeLayerReport report{};
        report.layer = l;
        report.chained = compute_parity_f64(h_decode_all[static_cast<std::size_t>(l)],
                                            ref_decode_tv, hidden_size, atol, rtol, rel_rmse_eps);
        decode_reports.push_back(report);
      }
    }

    const std::string quant_format = quant_cfg.has_value() ? quant_cfg->format : "fp16";
    const std::string quant_method =
        !quant_cfg.has_value()
            ? "fp16"
            : ((quant_cfg->weight_format == baryte::WeightFormat::W4A16_ASYM) ? "w4a16_asym"
                                                                               : "w4a16_sym");

    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"model_type\": \"" << escape_json(config.model_type) << "\",\n";
    oss << "  \"quant_format\": \"" << escape_json(quant_format) << "\",\n";
    oss << "  \"quant_method\": \"" << escape_json(quant_method) << "\",\n";
    oss << "  \"num_layers\": " << config.num_hidden_layers << ",\n";
    oss << "  \"batch_size\": " << batch_size << ",\n";
    oss << "  \"prefill_seq_len\": " << seq_len << ",\n";
    oss << "  \"decode_steps\": " << decode_steps << ",\n";
    oss << "  \"final_norm_applied\": " << (final_norm_applied ? "true" : "false") << ",\n";
    oss << "  \"prefill_layers\": [\n";
    for (std::size_t i = 0; i < prefill_reports.size(); ++i) {
      const auto& r = prefill_reports[i];
      oss << "    {\"layer\": " << r.layer << ", \"isolated\": ";
      write_metrics_json(oss, r.isolated);
      oss << ", \"chained\": ";
      write_metrics_json(oss, r.chained);
      oss << "}" << (i + 1 < prefill_reports.size() ? ",\n" : "\n");
    }
    oss << "  ],\n";
    if (decode_reports.empty()) {
      oss << "  \"decode_layers\": []\n";
    } else {
      oss << "  \"decode_layers\": [\n";
      for (std::size_t i = 0; i < decode_reports.size(); ++i) {
        const auto& r = decode_reports[i];
        oss << "    {\"layer\": " << r.layer << ", \"chained\": ";
        write_metrics_json(oss, r.chained);
        oss << "}" << (i + 1 < decode_reports.size() ? ",\n" : "\n");
      }
      oss << "  ]\n";
    }
    oss << "}\n";
    std::cout << oss.str();

    std::vector<std::string> failures;
    auto check_metric = [&](const std::string& label, const ParityMetrics& m) {
      const bool abs_fail = max_abs_err_tol.has_value() && m.max_abs_err > *max_abs_err_tol;
      if (!m.all_finite || m.cosine_sim < min_cosine ||
          m.max_token_rel_rmse > max_token_rel_rmse_tol || m.elem_tol_violations > 0 || abs_fail) {
        std::ostringstream f;
        f << label << ": all_finite=" << (m.all_finite ? "true" : "false")
          << ", max_token_rel_rmse=" << m.max_token_rel_rmse
          << " (max=" << max_token_rel_rmse_tol << ")"
          << ", elem_tol_violations=" << m.elem_tol_violations
          << " (max_ratio=" << m.max_elem_tol_ratio << ", atol=" << atol << ", rtol=" << rtol
          << ")"
          << ", cosine_sim=" << m.cosine_sim << " (min=" << min_cosine << ")"
          << ", max_abs_err=" << m.max_abs_err;
        if (max_abs_err_tol.has_value()) {
          f << " (max=" << *max_abs_err_tol << ")";
        }
        failures.push_back(f.str());
      }
    };

    for (const auto& r : prefill_reports) {
      check_metric("prefill.layer_" + std::to_string(r.layer) + ".isolated", r.isolated);
      check_metric("prefill.layer_" + std::to_string(r.layer) + ".chained", r.chained);
    }
    for (const auto& r : decode_reports) {
      check_metric("decode.layer_" + std::to_string(r.layer) + ".chained", r.chained);
    }

    if (!failures.empty()) {
      for (const auto& msg : failures) {
        std::cerr << "PARITY FAILURE: " << msg << '\n';
      }
      return 1;
    }

    return 0;
  } catch (const std::exception& err) {
    std::cerr << "Error: " << err.what() << '\n';
    return 1;
  }
}
