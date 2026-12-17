#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_stream.h"
#include "kernels/linear/cublas_gemm.h"
#include "runtime/kv_cache/contiguous_kv_cache.h"
#include "runtime/loader/model_config.h"
#include "runtime/model/sampler.h"
#include "runtime/model/telemetry.h"
#include "runtime/model/transformer_model.h"

namespace {

struct StepRecord {
  int step{0};
  std::int32_t token_id{0};
  baryte::Top2Diagnostics top2;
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

void write_json_number(std::ostringstream& oss, double value) {
  if (std::isfinite(value)) {
    oss << std::setprecision(9) << value;
  } else {
    oss << "null";
  }
}

void write_activation_stats_json(std::ostringstream& oss, const baryte::ActivationStats& stats) {
  oss << "{\"rms\": ";
  write_json_number(oss, stats.rms());
  oss << ", \"max_abs\": ";
  write_json_number(oss, static_cast<double>(stats.max_abs));
  oss << ", \"nonfinite_count\": " << stats.nonfinite_count
      << ", \"total_elements\": " << stats.total_elements << "}";
}

std::string trim_copy(std::string_view sv) {
  std::size_t begin = 0;
  while (begin < sv.size() && std::isspace(static_cast<unsigned char>(sv[begin]))) {
    ++begin;
  }
  std::size_t end = sv.size();
  while (end > begin && std::isspace(static_cast<unsigned char>(sv[end - 1]))) {
    --end;
  }
  return std::string(sv.substr(begin, end - begin));
}

int parse_int_strict(const std::string& text, const char* flag_name) {
  std::size_t idx = 0;
  const long long value = std::stoll(text, &idx, 10);
  BARYTE_CHECK(idx == text.size(), std::string("Invalid integer argument for ") + flag_name);
  BARYTE_CHECK(value >= static_cast<long long>((std::numeric_limits<int>::min)()) &&
                   value <= static_cast<long long>((std::numeric_limits<int>::max)()),
               std::string("Integer argument out of range for ") + flag_name);
  return static_cast<int>(value);
}

std::uint64_t parse_u64_strict(const std::string& text, const char* flag_name) {
  BARYTE_CHECK(!text.empty() && text[0] != '-',
               std::string("Unsigned integer argument required for ") + flag_name);
  std::size_t idx = 0;
  const unsigned long long value = std::stoull(text, &idx, 10);
  BARYTE_CHECK(idx == text.size(), std::string("Invalid uint64 argument for ") + flag_name);
  return static_cast<std::uint64_t>(value);
}

float parse_float_strict(const std::string& text, const char* flag_name) {
  std::size_t idx = 0;
  const double value = std::stod(text, &idx);
  BARYTE_CHECK(idx == text.size(), std::string("Invalid floating-point argument for ") + flag_name);
  BARYTE_CHECK(std::isfinite(value), std::string("Non-finite argument for ") + flag_name);
  return static_cast<float>(value);
}

std::vector<std::int64_t> parse_token_ids_csv(const std::string& csv) {
  std::vector<std::int64_t> ids;
  std::size_t start = 0;
  while (start <= csv.size()) {
    const std::size_t comma = csv.find(',', start);
    const std::string_view part =
        (comma == std::string::npos) ? std::string_view(csv).substr(start)
                                     : std::string_view(csv).substr(start, comma - start);
    const std::string trimmed = trim_copy(part);
    BARYTE_CHECK(!trimmed.empty(), "Empty token ID entry in --token-ids");
    std::size_t idx = 0;
    const long long val = std::stoll(trimmed, &idx, 10);
    BARYTE_CHECK(idx == trimmed.size(), "Malformed token ID in --token-ids: '" + trimmed + "'");
    ids.push_back(static_cast<std::int64_t>(val));
    if (comma == std::string::npos) {
      break;
    }
    start = comma + 1;
  }
  BARYTE_CHECK(!ids.empty(), "--token-ids must contain at least one token ID");
  return ids;
}

void write_single_f32_safetensors(const std::filesystem::path& path, const std::string& tensor_name,
                                  const std::vector<float>& data, std::int64_t rows,
                                  std::int64_t cols) {
  const std::uint64_t data_bytes = static_cast<std::uint64_t>(data.size()) * sizeof(float);
  std::ostringstream hdr;
  hdr << "{\"" << escape_json(tensor_name) << "\":{\"dtype\":\"F32\",\"shape\":[" << rows << ","
      << cols << "],\"data_offsets\":[0," << data_bytes << "]}}";
  const std::string hdr_str = hdr.str();
  const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());

  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  BARYTE_CHECK(static_cast<bool>(ofs), "Failed to open --dump-logits output file: " + path.string());
  ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  if (!data.empty()) {
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data_bytes));
  }
  BARYTE_CHECK(static_cast<bool>(ofs), "Failed while writing --dump-logits output file: " + path.string());
}

void print_usage(const char* argv0) {
  std::cout << "Usage: " << (argv0 ? argv0 : "baryte_generate")
            << " --model-dir <dir> --token-ids <id0,id1,...>\n"
               "       [--max-new-tokens <int>] [--temperature <float>] [--top-k <int>]\n"
               "       [--top-p <float>] [--seed <uint64>] [--ignore-eos]\n"
               "       [--telemetry] [--dump-logits <path.safetensors>]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path model_dir;
  std::string token_ids_arg;
  int max_new_tokens = 16;
  baryte::SamplingParams sampling{};
  bool ignore_eos = false;
  bool enable_telemetry = false;
  std::filesystem::path dump_logits_path;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      if (arg == "-h" || arg == "--help") {
        print_usage(argv[0]);
        return 0;
      }
      if (arg == "--model-dir" && i + 1 < argc) {
        model_dir = argv[++i];
      } else if (arg == "--token-ids" && i + 1 < argc) {
        token_ids_arg = argv[++i];
      } else if (arg == "--max-new-tokens" && i + 1 < argc) {
        max_new_tokens = parse_int_strict(argv[++i], "--max-new-tokens");
      } else if (arg == "--temperature" && i + 1 < argc) {
        sampling.temperature = parse_float_strict(argv[++i], "--temperature");
      } else if (arg == "--top-k" && i + 1 < argc) {
        sampling.top_k = parse_int_strict(argv[++i], "--top-k");
      } else if (arg == "--top-p" && i + 1 < argc) {
        sampling.top_p = parse_float_strict(argv[++i], "--top-p");
      } else if (arg == "--seed" && i + 1 < argc) {
        sampling.seed = parse_u64_strict(argv[++i], "--seed");
      } else if (arg == "--ignore-eos") {
        ignore_eos = true;
      } else if (arg == "--telemetry") {
        enable_telemetry = true;
      } else if (arg == "--dump-logits" && i + 1 < argc) {
        dump_logits_path = argv[++i];
      } else {
        std::cerr << "Invalid or incomplete argument: " << arg << '\n';
        print_usage(argv[0]);
        return 1;
      }
    }

    if (model_dir.empty() || token_ids_arg.empty()) {
      std::cerr << "--model-dir and --token-ids are required.\n";
      print_usage(argv[0]);
      return 1;
    }

    BARYTE_CHECK(max_new_tokens >= 0, "--max-new-tokens must be >= 0");
    baryte::validate_sampling_params(sampling);
    const std::vector<std::int64_t> prompt_ids = parse_token_ids_csv(token_ids_arg);

    baryte::CudaStream stream;
    baryte::kernels::CublasHandle cublas;

    const auto t_load_start = std::chrono::steady_clock::now();
    const baryte::TransformerModel model =
        baryte::TransformerModel::load_from_dir(model_dir, stream.get());
    const auto t_load_end = std::chrono::steady_clock::now();
    const double load_ms =
        std::chrono::duration<double, std::milli>(t_load_end - t_load_start).count();

    const baryte::ModelConfig& config = model.config();
    const std::int64_t prompt_len = static_cast<std::int64_t>(prompt_ids.size());
    const std::int64_t total_max_len = prompt_len + static_cast<std::int64_t>(max_new_tokens);
    BARYTE_CHECK(total_max_len <= static_cast<std::int64_t>(config.max_position_embeddings),
                 "prompt_len + max_new_tokens (" + std::to_string(total_max_len) +
                     ") exceeds max_position_embeddings (" +
                     std::to_string(config.max_position_embeddings) + ")");

    baryte::ContiguousKVCache kv_cache =
        baryte::ContiguousKVCache::from_model_config(config, total_max_len, /*batch_size=*/1);
    baryte::TransformerModelWorkspace workspace;
    baryte::ModelTelemetry telemetry;
    baryte::ModelTelemetry* telemetry_ptr = nullptr;
    if (enable_telemetry) {
      telemetry.reset(config);
      telemetry_ptr = &telemetry;
    }

    std::vector<__half> h_logits;
    const auto t_prefill_start = std::chrono::steady_clock::now();
    model.forward_host_tokens(prompt_ids.data(), /*batch_size=*/1, prompt_len, kv_cache,
                              cublas.get(), workspace, h_logits, /*last_token_only=*/true,
                              stream.get(), telemetry_ptr);
    const auto t_prefill_end = std::chrono::steady_clock::now();
    const double prefill_ms =
        std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    baryte::Sampler sampler(sampling);
    std::vector<std::int64_t> generated_ids;
    std::vector<StepRecord> steps;
    generated_ids.reserve(static_cast<std::size_t>(max_new_tokens));
    steps.reserve(static_cast<std::size_t>(max_new_tokens));

    std::vector<float> dumped_logits;
    std::int64_t dumped_rows = 0;
    const bool do_dump_logits = !dump_logits_path.empty();
    if (do_dump_logits) {
      const std::size_t reserve_rows =
          static_cast<std::size_t>(max_new_tokens > 0 ? max_new_tokens : 1);
      dumped_logits.reserve(reserve_rows * static_cast<std::size_t>(config.vocab_size));
    }

    auto append_dumped_logits = [&](const std::vector<__half>& row) {
      if (!do_dump_logits) {
        return;
      }
      for (const __half h : row) {
        dumped_logits.push_back(__half2float(h));
      }
      ++dumped_rows;
    };

    std::string stop_reason = "max_new_tokens";
    const auto t_decode_start = std::chrono::steady_clock::now();

    if (max_new_tokens == 0) {
      append_dumped_logits(h_logits);
    } else {
      for (int step = 0; step < max_new_tokens; ++step) {
        append_dumped_logits(h_logits);
        const baryte::SampleResult res = sampler.sample_f16(h_logits.data(), config.vocab_size);
        steps.push_back(StepRecord{step, res.token_id, res.top2});
        generated_ids.push_back(static_cast<std::int64_t>(res.token_id));

        if (!ignore_eos &&
            std::find(config.eos_token_ids.begin(), config.eos_token_ids.end(),
                      static_cast<int>(res.token_id)) != config.eos_token_ids.end()) {
          stop_reason = "eos";
          break;
        }

        if (step + 1 < max_new_tokens) {
          const std::int64_t next_tok = static_cast<std::int64_t>(res.token_id);
          model.forward_host_tokens(&next_tok, /*batch_size=*/1, /*seq_len=*/1, kv_cache,
                                    cublas.get(), workspace, h_logits, /*last_token_only=*/true,
                                    stream.get(), telemetry_ptr);
        }
      }
    }

    const auto t_decode_end = std::chrono::steady_clock::now();
    const double decode_ms =
        std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();

    if (do_dump_logits) {
      write_single_f32_safetensors(dump_logits_path, "step_logits", dumped_logits, dumped_rows,
                                   config.vocab_size);
    }

    std::vector<std::int64_t> all_ids = prompt_ids;
    all_ids.insert(all_ids.end(), generated_ids.begin(), generated_ids.end());

    auto write_i64_array = [](std::ostringstream& oss, const std::vector<std::int64_t>& vec) {
      oss << "[";
      for (std::size_t i = 0; i < vec.size(); ++i) {
        if (i > 0) {
          oss << ", ";
        }
        oss << vec[i];
      }
      oss << "]";
    };

    const std::string quant_format =
        model.quant_config().has_value() ? model.quant_config()->format : "fp16";
    const std::string quant_method =
        !model.quant_config().has_value()
            ? "fp16"
            : ((model.quant_config()->weight_format == baryte::WeightFormat::W4A16_ASYM)
                   ? "w4a16_asym"
                   : "w4a16_sym");

    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"model_type\": \"" << escape_json(config.model_type) << "\",\n";
    oss << "  \"quant_format\": \"" << escape_json(quant_format) << "\",\n";
    oss << "  \"quant_method\": \"" << escape_json(quant_method) << "\",\n";
    oss << "  \"tied_word_embeddings\": " << (model.tied_word_embeddings() ? "true" : "false")
        << ",\n";
    oss << "  \"weight_bytes\": " << model.weight_bytes() << ",\n";
    oss << "  \"kv_cache_bytes\": " << kv_cache.total_bytes() << ",\n";
    oss << "  \"rope_cache_bytes\": " << model.rope_cache_bytes() << ",\n";
    oss << "  \"workspace_bytes\": " << workspace.workspace_bytes() << ",\n";
    oss << "  \"prompt_token_ids\": ";
    write_i64_array(oss, prompt_ids);
    oss << ",\n";
    oss << "  \"generated_token_ids\": ";
    write_i64_array(oss, generated_ids);
    oss << ",\n";
    oss << "  \"all_token_ids\": ";
    write_i64_array(oss, all_ids);
    oss << ",\n";
    oss << "  \"stop_reason\": \"" << stop_reason << "\",\n";
    oss << "  \"sampling\": {\"temperature\": ";
    write_json_number(oss, static_cast<double>(sampling.temperature));
    oss << ", \"top_k\": " << sampling.top_k << ", \"top_p\": ";
    write_json_number(oss, static_cast<double>(sampling.top_p));
    oss << ", \"seed\": " << sampling.seed << "},\n";

    oss << "  \"steps\": [\n";
    for (std::size_t i = 0; i < steps.size(); ++i) {
      const StepRecord& s = steps[i];
      oss << "    {\"step\": " << s.step << ", \"token_id\": " << s.token_id
          << ", \"top1_id\": " << s.top2.top1_id << ", \"top1_logit\": ";
      write_json_number(oss, static_cast<double>(s.top2.top1_logit));
      oss << ", \"top2_id\": " << s.top2.top2_id << ", \"top2_logit\": ";
      write_json_number(oss, static_cast<double>(s.top2.top2_logit));
      oss << ", \"margin\": ";
      write_json_number(oss, static_cast<double>(s.top2.margin));
      oss << "}" << (i + 1 < steps.size() ? ",\n" : "\n");
    }
    oss << "  ],\n";

    oss << "  \"timing_ms\": {\"load\": ";
    write_json_number(oss, load_ms);
    oss << ", \"prefill\": ";
    write_json_number(oss, prefill_ms);
    oss << ", \"decode\": ";
    write_json_number(oss, decode_ms);
    oss << "}";

    if (enable_telemetry) {
      oss << ",\n  \"telemetry\": {\n";
      oss << "    \"embed_out\": ";
      write_activation_stats_json(oss, telemetry.embed_out);
      oss << ",\n";
      oss << "    \"final_norm_out\": ";
      write_activation_stats_json(oss, telemetry.final_norm_out);
      oss << ",\n";
      oss << "    \"logits\": ";
      write_activation_stats_json(oss, telemetry.logits);
      oss << ",\n";
      oss << "    \"layers\": [\n";
      for (std::size_t i = 0; i < telemetry.layers.size(); ++i) {
        const baryte::LayerTelemetry& lt = telemetry.layers[i];
        oss << "      {\"layer\": " << lt.layer_idx
            << ", \"is_moe\": " << (lt.is_moe ? "true" : "false") << ", \"post_attn_residual\": ";
        write_activation_stats_json(oss, lt.post_attn_residual);
        oss << ", \"post_mlp_output\": ";
        write_activation_stats_json(oss, lt.post_mlp_output);
        oss << ", \"routed_tokens\": " << lt.routed_tokens
            << ", \"busy_experts\": " << lt.busy_experts()
            << ", \"tallest_bucket\": " << lt.tallest_bucket()
            << ", \"total_assignments\": " << lt.total_assignments() << ", \"expert_counts\": [";
        for (std::size_t e = 0; e < lt.expert_counts.size(); ++e) {
          if (e > 0) {
            oss << ", ";
          }
          oss << lt.expert_counts[e];
        }
        oss << "]}" << (i + 1 < telemetry.layers.size() ? ",\n" : "\n");
      }
      oss << "    ]\n";
      oss << "  }\n";
    } else {
      oss << "\n";
    }

    oss << "}\n";
    std::cout << oss.str();
    return 0;
  } catch (const std::exception& err) {
    std::cerr << "Error: " << err.what() << '\n';
    return 1;
  }
}
