#include "runtime/model/transformer_model.h"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "core/tensor_view.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/elementwise/embedding.h"
#include "kernels/elementwise/rmsnorm.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/linear/output_projection.h"
#include "kernels/w4a16/w4a16_gemm.h"
#include "runtime/loader/tensor_convert.h"

namespace baryte {
namespace {

constexpr int kBlockSize = 256;

using kernels::checked_add_size;
using kernels::checked_mul_i64;
using kernels::checked_mul_size;

void ensure_buffer_bytes(DeviceBuffer& buf, std::size_t required_bytes) {
  if (buf.size_bytes() < required_bytes) {
    buf.allocate(required_bytes);
  }
}

const HostTensorView& require_f16_or_bf16_tensor(const SafetensorsRegistry& registry,
                                                 const std::string& name,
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
                 "Tensor '" + name + "' shape mismatch at dim " + std::to_string(idx) +
                     ": got " + std::to_string(tv.shape[idx]) + ", expected " +
                     std::to_string(dim));
    expected_elems = checked_mul_size(expected_elems, static_cast<std::size_t>(dim),
                                      "Integer overflow in tensor element count");
    ++idx;
  }
  const std::size_t expected_bytes =
      checked_mul_size(expected_elems, sizeof(__half), "Integer overflow in tensor byte size");
  BARYTE_CHECK(tv.nbytes == expected_bytes,
               "Tensor '" + name + "' byte size mismatch: got " + std::to_string(tv.nbytes) +
                   ", expected " + std::to_string(expected_bytes));
  BARYTE_CHECK(tv.valid(), "Tensor '" + name + "' has null host data pointer");
  return tv;
}

DeviceBuffer load_f16_tensor(const SafetensorsRegistry& registry, const std::string& name,
                             std::initializer_list<std::int64_t> expected_shape,
                             std::vector<__half>& bf16_scratch, cudaStream_t stream) {
  const HostTensorView& tv = require_f16_or_bf16_tensor(registry, name, expected_shape);
  DeviceBuffer buf(tv.nbytes);
  upload_f16_or_bf16_to_device(tv, buf.data(), bf16_scratch, stream);
  return buf;
}

std::size_t max_w4a16_splitk_bytes_up_to(std::int64_t max_m, std::int64_t out_features,
                                         std::int64_t in_features,
                                         int group_size = kernels::kW4A16GroupSize) {
  if (max_m <= kernels::kW4A16GemvMaxM || out_features <= 0 || in_features <= 0) {
    return 0u;
  }
  constexpr std::int64_t kMaxSplitKM = 64;
  const std::int64_t upper_m = (std::min)(max_m, kMaxSplitKM);
  std::size_t peak = 0u;
  for (std::int64_t m = kernels::kW4A16GemvMaxM + 1; m <= upper_m; ++m) {
    peak = (std::max)(
        peak, kernels::w4a16_gemm_workspace_bytes(m, out_features, in_features, group_size));
  }
  if (max_m > kMaxSplitKM) {
    peak = (std::max)(
        peak, kernels::w4a16_gemm_workspace_bytes(max_m, out_features, in_features, group_size));
  }
  return peak;
}

// The contiguous path stays on cuBLAS as the reference. So do hidden sizes our own kernel does not take.
void dispatch_lm_head(const LinearWeightView& weight, const __half* x, __half* out,
                      std::int64_t num_rows, bool paged, cublasHandle_t cublas_handle,
                      WorkspaceArena& arena, cudaStream_t stream) {
  BARYTE_CHECK(!weight.empty(), "dispatch_lm_head called on empty lm_head weight");
  if (weight.format == WeightFormat::FP16) {
    if (paged && !weight.bias && weight.in_features % kernels::kOutputProjectionK == 0) {
      kernels::launch_output_projection_f16(x, weight.fp16_weight(), out, num_rows, weight.out_features,
                                            weight.in_features, stream);
      return;
    }
    kernels::launch_cublas_linear_f16(cublas_handle, x, weight.fp16_weight(), weight.bias, out,
                                      num_rows, weight.out_features, weight.in_features, stream);
    return;
  }
  if (weight.is_w4a16()) {
    const bool has_zero_point = (weight.format == WeightFormat::W4A16_ASYM);
    WorkspaceArena::Scope splitk_scope(arena);
    const std::size_t needed =
        (num_rows > kernels::kW4A16GemvMaxM)
            ? kernels::w4a16_gemm_workspace_bytes(num_rows, weight.out_features, weight.in_features,
                                                  weight.group_size)
            : 0u;
    void* scratch_ptr = (needed > 0u) ? arena.alloc_bytes(needed) : nullptr;
    kernels::launch_w4a16_linear(
        x, static_cast<const std::uint32_t*>(weight.weight), weight.scales,
        static_cast<const std::uint32_t*>(weight.zeros), weight.bias, out, num_rows,
        weight.out_features, weight.in_features, weight.group_size, has_zero_point, scratch_ptr,
        needed, stream);
    return;
  }
  BARYTE_CHECK(false, std::string("Unsupported lm_head format: ") +
                          weight_format_name(weight.format));
}

// `offsets` gives ragged row ends, otherwise every row holds `seq_len` tokens.
__global__ void gather_last_token_rows_f16_kernel(const __half* __restrict__ hidden,
                                                  __half* __restrict__ last_hidden,
                                                  const std::int32_t* __restrict__ offsets,
                                                  std::int64_t batch_size, std::int64_t seq_len,
                                                  std::int64_t hidden_size) {
  const std::int64_t total_elems = batch_size * hidden_size;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < total_elems; idx += stride) {
    const std::int64_t b = idx / hidden_size;
    const std::int64_t d = idx - b * hidden_size;
    const std::int64_t src_row = (offsets ? offsets[b + 1] : (b + 1) * seq_len) - 1;
    last_hidden[idx] = hidden[src_row * hidden_size + d];
  }
}

}  // namespace

void TransformerModelWorkspace::ensure_capacity(const ModelConfig& config, std::int64_t max_batch,
                                                std::int64_t max_tokens,
                                                std::int64_t max_logit_rows,
                                                bool enable_w4a16_scratch) {
  BARYTE_CHECK(max_batch >= 0, "TransformerModelWorkspace requires max_batch >= 0");
  BARYTE_CHECK(max_tokens >= 0, "TransformerModelWorkspace requires max_tokens >= 0");
  BARYTE_CHECK(max_logit_rows >= 0, "TransformerModelWorkspace requires max_logit_rows >= 0");
  BARYTE_CHECK(config.hidden_size > 0 && config.vocab_size > 0,
               "TransformerModelWorkspace requires positive hidden_size and vocab_size");

  if (max_tokens > 0) {
    ArenaPlan plan;
    const std::size_t hidden_elems =
        checked_mul_size(static_cast<std::size_t>(max_tokens),
                         static_cast<std::size_t>(config.hidden_size),
                         "Integer overflow in hidden_buf elements");
    // `hidden_buf` stays live across all decoder layers; layers and `last_hidden_buf` alias above it.
    plan.alloc<__half>(hidden_elems);
    TransformerLayerWorkspace::plan_layer_scratch(plan, config, max_tokens, enable_w4a16_scratch);
    if (max_batch > 0 || enable_w4a16_scratch) {
      ArenaPlan::Scope last_scope(plan);
      if (max_batch > 0) {
        const std::size_t last_elems =
            checked_mul_size(static_cast<std::size_t>(max_batch),
                             static_cast<std::size_t>(config.hidden_size),
                             "Integer overflow in last_hidden_buf elements");
        plan.alloc<__half>(last_elems);
      }
      if (enable_w4a16_scratch) {
        const std::int64_t max_lm_rows = (std::max)(max_tokens, max_logit_rows);
        const std::size_t lm_head_splitk =
            max_w4a16_splitk_bytes_up_to(max_lm_rows, config.vocab_size, config.hidden_size);
        plan.alloc_bytes(lm_head_splitk);
      }
    }
    layer_workspace.arena.reserve(plan.peak_bytes());

    bool any_moe = false;
    if (config.num_hidden_layers > 0) {
      for (int l = 0; l < config.num_hidden_layers; ++l) {
        if (config.is_moe_layer(l)) {
          any_moe = true;
          break;
        }
      }
    } else {
      any_moe = config.num_experts > 0;
    }
    if (any_moe) {
      layer_workspace.moe_workspace.ensure_host_capacity(max_tokens, config.num_experts,
                                                         config.num_experts_per_tok);
    }

    ensure_buffer_bytes(
        token_ids_buf, checked_mul_size(static_cast<std::size_t>(max_tokens), sizeof(std::int64_t),
                                        "Integer overflow in token_ids_buf"));
  }

  if (max_logit_rows > 0) {
    const std::size_t logit_elems =
        checked_mul_size(static_cast<std::size_t>(max_logit_rows),
                         static_cast<std::size_t>(config.vocab_size),
                         "Integer overflow in logits_buf elements");
    ensure_buffer_bytes(logits_buf, checked_mul_size(logit_elems, sizeof(__half),
                                                     "Integer overflow in logits_buf bytes"));
  }
}

std::size_t TransformerModelWorkspace::disjoint_equivalent_bytes(const ModelConfig& config,
                                                                 std::int64_t max_batch,
                                                                 std::int64_t max_tokens,
                                                                 std::int64_t max_logit_rows) {
  std::size_t total = TransformerLayerWorkspace::disjoint_equivalent_bytes(config, max_tokens);
  if (max_tokens > 0) {
    const std::size_t tok_bytes =
        checked_mul_size(static_cast<std::size_t>(max_tokens), sizeof(std::int64_t), "overflow");
    const std::size_t hidden_bytes = checked_mul_size(
        checked_mul_size(static_cast<std::size_t>(max_tokens),
                         static_cast<std::size_t>(config.hidden_size), "overflow"),
        sizeof(__half), "overflow");
    total = checked_add_size(total, tok_bytes, "overflow");
    total = checked_add_size(total, hidden_bytes, "overflow");
  }
  if (max_batch > 0) {
    const std::size_t last_bytes = checked_mul_size(
        checked_mul_size(static_cast<std::size_t>(max_batch),
                         static_cast<std::size_t>(config.hidden_size), "overflow"),
        sizeof(__half), "overflow");
    total = checked_add_size(total, last_bytes, "overflow");
  }
  if (max_logit_rows > 0) {
    const std::size_t logit_bytes = checked_mul_size(
        checked_mul_size(static_cast<std::size_t>(max_logit_rows),
                         static_cast<std::size_t>(config.vocab_size), "overflow"),
        sizeof(__half), "overflow");
    total = checked_add_size(total, logit_bytes, "overflow");
  }
  return total;
}

TransformerModel TransformerModel::load_from_dir(const std::filesystem::path& model_dir,
                                                 cudaStream_t stream, bool fuse_gate_up) {
  const ModelConfig config = ModelConfig::from_file(model_dir);
  const SafetensorsRegistry registry = SafetensorsRegistry::open_dir(model_dir);
  const std::optional<W4A16QuantConfig> quant_cfg = W4A16QuantConfig::try_load_from_dir(model_dir);
  if (quant_cfg.has_value()) {
    return load_from_w4a16_registry(config, *quant_cfg, registry, stream, fuse_gate_up);
  }
  return load_from_registry(config, registry, stream);
}

TransformerModel TransformerModel::load_from_registry(const ModelConfig& config,
                                                      const SafetensorsRegistry& registry,
                                                      cudaStream_t stream) {
  BARYTE_CHECK(config.vocab_size > 0, "TransformerModel requires positive vocab_size");
  BARYTE_CHECK(config.hidden_size > 0, "TransformerModel requires positive hidden_size");
  BARYTE_CHECK(config.num_hidden_layers > 0, "TransformerModel requires positive num_hidden_layers");
  BARYTE_CHECK(config.max_position_embeddings > 0,
               "TransformerModel requires positive max_position_embeddings");

  TransformerModel model;
  model.config_ = config;
  std::vector<__half> bf16_scratch;

  const std::int64_t vocab_size = config.vocab_size;
  const std::int64_t hidden_size = config.hidden_size;

  model.embed_tokens_weight_ = load_f16_tensor(registry, "model.embed_tokens.weight",
                                               {vocab_size, hidden_size}, bf16_scratch, stream);

  model.layers_.reserve(static_cast<std::size_t>(config.num_hidden_layers));
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    model.layers_.push_back(TransformerLayer::load_from_registry(config, l, registry, stream));
  }

  model.final_norm_weight_ =
      load_f16_tensor(registry, "model.norm.weight", {hidden_size}, bf16_scratch, stream);

  if (!config.tie_word_embeddings) {
    DeviceBuffer lm_head_buf = load_f16_tensor(registry, "lm_head.weight",
                                               {vocab_size, hidden_size}, bf16_scratch, stream);
    model.lm_head_weight_ =
        LinearWeight::make_fp16(std::move(lm_head_buf), vocab_size, hidden_size);
  }

  model.rope_cache_ =
      RopeCache::build(config.max_position_embeddings, config.head_dim, config.rope_theta, stream);

  // Synchronize stream so mmap'd host storage in `registry` may be released immediately on return.
  BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
  return model;
}

TransformerModel TransformerModel::load_from_w4a16_registry(const ModelConfig& config,
                                                            const W4A16QuantConfig& quant_cfg,
                                                            const SafetensorsRegistry& registry,
                                                            cudaStream_t stream,
                                                            bool fuse_gate_up) {
  BARYTE_CHECK(config.vocab_size > 0, "TransformerModel requires positive vocab_size");
  BARYTE_CHECK(config.hidden_size > 0, "TransformerModel requires positive hidden_size");
  BARYTE_CHECK(config.num_hidden_layers > 0, "TransformerModel requires positive num_hidden_layers");
  BARYTE_CHECK(config.max_position_embeddings > 0,
               "TransformerModel requires positive max_position_embeddings");
  validate_w4a16_registry_metadata(registry, quant_cfg);

  TransformerModel model;
  model.config_ = config;
  model.quant_config_ = quant_cfg;
  std::vector<__half> bf16_scratch;

  const std::int64_t vocab_size = config.vocab_size;
  const std::int64_t hidden_size = config.hidden_size;

  model.embed_tokens_weight_ = load_f16_tensor(registry, "model.embed_tokens.weight",
                                               {vocab_size, hidden_size}, bf16_scratch, stream);

  model.layers_.reserve(static_cast<std::size_t>(config.num_hidden_layers));
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    model.layers_.push_back(TransformerLayer::load_from_w4a16_registry(
        config, quant_cfg, l, registry, stream, fuse_gate_up));
  }

  model.final_norm_weight_ =
      load_f16_tensor(registry, "model.norm.weight", {hidden_size}, bf16_scratch, stream);

  if (!config.tie_word_embeddings) {
    model.lm_head_weight_ =
        load_w4a16_linear(registry, quant_cfg, "lm_head", vocab_size, hidden_size,
                          /*load_bias=*/false, /*require_bias=*/false, stream);
  }

  model.rope_cache_ =
      RopeCache::build(config.max_position_embeddings, config.head_dim, config.rope_theta, stream);

  // Synchronize stream so mmap'd host storage in `registry` may be released immediately on return.
  BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
  return model;
}

bool TransformerModel::is_w4a16() const noexcept {
  if (quant_config_.has_value() || lm_head_weight_.is_w4a16()) {
    return true;
  }
  for (const TransformerLayer& layer : layers_) {
    if (layer.has_w4a16_weights()) {
      return true;
    }
  }
  return false;
}

bool TransformerModel::uses_fused_moe() const noexcept {
  return std::all_of(layers_.begin(), layers_.end(), [](const TransformerLayer& layer) {
    return !layer.is_moe() || layer.uses_fused_moe();
  });
}

const TransformerLayer& TransformerModel::layer(int idx) const {
  BARYTE_CHECK(idx >= 0 && idx < num_layers(), "TransformerModel::layer index out of range");
  return layers_[static_cast<std::size_t>(idx)];
}

std::size_t TransformerModel::weight_bytes() const noexcept {
  std::size_t total = embed_tokens_weight_.size_bytes() + final_norm_weight_.size_bytes() +
                      lm_head_weight_.weight_bytes();
  for (const TransformerLayer& layer : layers_) {
    total += layer.weight_bytes();
  }
  return total;
}

void TransformerModel::reserve_paged(const PagedKVPool& pool, TransformerModelWorkspace& workspace,
                                     bool last_token_only) const {
  BARYTE_CHECK(!embed_tokens_weight_.empty(),
               "TransformerModel::reserve_paged called on empty or moved-from model");
  const auto tokens = static_cast<std::size_t>(pool.max_tokens());
  const auto hidden = static_cast<std::size_t>(config_.hidden_size);
  const std::int64_t rows =
      last_token_only ? (std::min)(pool.max_rows(), pool.max_tokens()) : pool.max_tokens();

  ArenaPlan plan;
  plan.alloc<__half>(checked_mul_size(tokens, hidden, "Integer overflow in paged hidden elements"));
  for (const TransformerLayer& layer : layers_) {
    layer.plan_paged_scratch(plan, pool.max_tokens(), pool.max_blocks_per_seq());
  }
  {
    ArenaPlan::Scope head_scope(plan);
    if (last_token_only) {
      plan.alloc<__half>(checked_mul_size(static_cast<std::size_t>(rows), hidden,
                                          "Integer overflow in paged last-token elements"));
    }
    if (lm_head_weight_.is_w4a16()) {
      plan.alloc_bytes(max_w4a16_splitk_bytes_up_to(rows, config_.vocab_size, config_.hidden_size));
    }
  }
  workspace.layer_workspace.arena.reserve(plan.peak_bytes());
  ensure_buffer_bytes(workspace.logits_buf,
                      checked_mul_size(static_cast<std::size_t>(rows),
                                       static_cast<std::size_t>(config_.vocab_size) * sizeof(__half),
                                       "Integer overflow in paged logits bytes"));
}

__half* TransformerModel::forward_logits(const ForwardBatch& batch, AttentionContext& attn_ctx,
                                         cublasHandle_t cublas_handle,
                                         TransformerModelWorkspace& workspace, bool last_token_only,
                                         __half* logits_out, cudaStream_t stream,
                                         ModelTelemetry* telemetry) const {
  BARYTE_CHECK(!embed_tokens_weight_.empty(),
               "TransformerModel::forward_logits called on empty or moved-from model");
  const bool paged = attn_ctx.kv_backend == KVBackend::Paged;
  BARYTE_CHECK(paged || cublas_handle != nullptr,
               "TransformerModel::forward_logits requires non-null cublas_handle");
  const std::int64_t batch_size = paged ? batch.num_seqs : batch.batch_size;
  const std::int64_t seq_len = batch.seq_len;
  if (paged) {
    BARYTE_CHECK(batch.is_ragged && attn_ctx.paged_kv != nullptr,
                 "TransformerModel::forward_logits paged KV requires a pool and a ragged batch");
    BARYTE_CHECK(attn_ctx.paged_kv->layers() == num_layers(),
                 "TransformerModel::forward_logits paged KV pool num_layers mismatch");
    BARYTE_CHECK(batch_size >= 1 && batch.total_tokens >= batch_size,
                 "TransformerModel::forward_logits paged KV requires new tokens in every row");
  } else {
    BARYTE_CHECK(!batch.is_ragged,
                 "TransformerModel::forward_logits ragged batches require paged KV");
    BARYTE_CHECK(attn_ctx.kv_dtype == KVDType::FP16,
                 "TransformerModel::forward_logits contiguous KV only holds FP16");
    BARYTE_CHECK(attn_ctx.contiguous_kv != nullptr,
                 "TransformerModel::forward_logits requires non-null contiguous_kv");
    BARYTE_CHECK(batch_size >= 1, "TransformerModel::forward_logits requires batch_size >= 1");
    BARYTE_CHECK(seq_len >= 0, "TransformerModel::forward_logits requires seq_len >= 0");

    const ContiguousKVCache& kv_cache = *attn_ctx.contiguous_kv;
    BARYTE_CHECK(kv_cache.num_layers() == num_layers(),
                 "TransformerModel::forward_logits kv_cache num_layers mismatch");
    BARYTE_CHECK(kv_cache.batch_size() == batch_size,
                 "TransformerModel::forward_logits kv_cache batch_size mismatch");
    BARYTE_CHECK(kv_cache.all_layers_aligned(),
                 "TransformerModel::forward_logits requires aligned kv_cache across layers");
    if (seq_len == 0) {
      return (logits_out != nullptr) ? logits_out : workspace.logits_buf.data_as<__half>();
    }
  }

  BARYTE_CHECK(batch.token_ids != nullptr,
               "TransformerModel::forward_logits requires non-null batch.token_ids");

  const std::int64_t total_tokens =
      paged ? batch.total_tokens
            : checked_mul_i64(batch_size, seq_len, "Integer overflow in batch_size * seq_len");
  BARYTE_CHECK(batch.total_tokens == 0 || batch.total_tokens == total_tokens,
               "TransformerModel::forward_logits batch.total_tokens mismatch");

  const std::int64_t logit_rows = last_token_only ? batch_size : total_tokens;
  const std::int64_t hidden_size = config_.hidden_size;
  const std::int64_t vocab_size = config_.vocab_size;

  if (paged) {
    // Paged steps never allocate. The arena throws by itself if it was reserved too small.
    BARYTE_CHECK(logits_out != nullptr ||
                     workspace.logits_buf.size_bytes() / sizeof(__half) / vocab_size >=
                         static_cast<std::size_t>(logit_rows),
                 "TransformerModel::forward_logits requires reserve_paged() first");
  } else {
    bool need_w4a16_scratch = is_w4a16();
    if (!need_w4a16_scratch) {
      for (const TransformerLayer& layer : layers_) {
        if (layer.moe_weights().has_fused_gate_up()) {
          need_w4a16_scratch = true;
          break;
        }
      }
    }
    workspace.ensure_capacity(config_, batch_size, total_tokens,
                              (logits_out == nullptr) ? logit_rows : 0, need_w4a16_scratch);
  }

  if (attn_ctx.rope_tables.empty() && !rope_cache_.empty()) {
    attn_ctx.rope_tables = rope_cache_.view();
  }

  if (telemetry != nullptr && telemetry->layers.size() != layers_.size()) {
    telemetry->reset(config_);
  }

  __half* out_ptr = (logits_out != nullptr) ? logits_out : workspace.logits_buf.data_as<__half>();

  WorkspaceArena::Scope model_scope(workspace.layer_workspace.arena);
  const std::size_t hidden_elems =
      checked_mul_size(static_cast<std::size_t>(total_tokens), static_cast<std::size_t>(hidden_size),
                       "Integer overflow in hidden_elems");
  __half* hidden_ptr = workspace.layer_workspace.arena.alloc<__half>(hidden_elems);

  // 1) Token embedding lookup
  if (paged) attn_ctx.paged_kv->resolve_token_ids(stream);
  kernels::launch_embedding_f16(embed_tokens_weight_.data_as<__half>(), batch.token_ids, hidden_ptr,
                                total_tokens, vocab_size, hidden_size, stream);
  if (telemetry != nullptr) {
    accumulate_activation_stats_f16(hidden_ptr, static_cast<std::int64_t>(hidden_elems),
                                    telemetry->embed_out, workspace.telemetry_scratch, stream);
  }

  // 2) Decoder stack (each layer borrows above `hidden_ptr` in the shared arena and rewinds)
  for (int l = 0; l < num_layers(); ++l) {
    LayerTelemetry* layer_telem =
        (telemetry != nullptr) ? &telemetry->layers[static_cast<std::size_t>(l)] : nullptr;
    layers_[static_cast<std::size_t>(l)].forward(hidden_ptr, hidden_ptr, batch, attn_ctx,
                                                 cublas_handle, workspace.layer_workspace, stream,
                                                 layer_telem);
  }
  if (paged) attn_ctx.paged_kv->commit();

  // 3) Select last token row per sequence unless each row has just one (reuses layer scratch)
  __half* norm_target = hidden_ptr;
  if (last_token_only && total_tokens > batch_size) {
    const std::size_t last_elems =
        checked_mul_size(static_cast<std::size_t>(batch_size), static_cast<std::size_t>(hidden_size),
                         "Integer overflow in batch_size * hidden_size");
    __half* last_hidden_ptr = workspace.layer_workspace.arena.alloc<__half>(last_elems);
    const std::int64_t total_elems = static_cast<std::int64_t>(last_elems);
    const std::int64_t needed_blocks = kernels::ceil_div_i64(total_elems, kBlockSize);
    const unsigned int grid_x =
        static_cast<unsigned int>((std::min)(needed_blocks, kernels::kMaxGridDimX));
    gather_last_token_rows_f16_kernel<<<grid_x, kBlockSize, 0, stream>>>(
        hidden_ptr, last_hidden_ptr, paged ? batch.cu_seqlens_q : nullptr, batch_size, seq_len,
        hidden_size);
    BARYTE_CUDA_CHECK_LAST();
    norm_target = last_hidden_ptr;
  }

  // 4) Final RMSNorm (in-place on `norm_target`)
  kernels::launch_rmsnorm_f16(norm_target, final_norm_weight_.data_as<__half>(), norm_target,
                              logit_rows, hidden_size, config_.rms_norm_eps, stream);
  if (telemetry != nullptr) {
    const std::int64_t norm_elems =
        checked_mul_i64(logit_rows, hidden_size, "Integer overflow in final norm elements");
    accumulate_activation_stats_f16(norm_target, norm_elems, telemetry->final_norm_out,
                                    workspace.telemetry_scratch, stream);
  }

  // 5) LM head projection (aliases embed_tokens_weight_ when tie_word_embeddings=true)
  dispatch_lm_head(lm_head_weight_view(), norm_target, out_ptr, logit_rows, paged, cublas_handle,
                   workspace.layer_workspace.arena, stream);
  if (telemetry != nullptr) {
    const std::int64_t logit_elems =
        checked_mul_i64(logit_rows, vocab_size, "Integer overflow in logits elements");
    accumulate_activation_stats_f16(out_ptr, logit_elems, telemetry->logits,
                                    workspace.telemetry_scratch, stream);
  }

  return out_ptr;
}

__half* TransformerModel::forward_logits(const std::int64_t* token_ids_dev,
                                         const std::int64_t* positions_dev,
                                         std::int64_t batch_size, std::int64_t seq_len,
                                         ContiguousKVCache& kv_cache, cublasHandle_t cublas_handle,
                                         TransformerModelWorkspace& workspace, bool last_token_only,
                                         __half* logits_out, cudaStream_t stream,
                                         ModelTelemetry* telemetry) const {
  const ForwardBatch batch =
      ForwardBatch::contiguous(batch_size, seq_len, positions_dev, token_ids_dev);
  AttentionContext attn_ctx = AttentionContext::from_contiguous_kv(kv_cache, rope_cache_.view());
  return forward_logits(batch, attn_ctx, cublas_handle, workspace, last_token_only, logits_out,
                        stream, telemetry);
}

void TransformerModel::check_host_token_ids(std::span<const std::int64_t> token_ids) const {
  for (std::size_t i = 0; i < token_ids.size(); ++i) {
    if (token_ids[i] < 0 || token_ids[i] >= static_cast<std::int64_t>(config_.vocab_size)) {
      std::ostringstream oss;
      oss << "Input token ID " << token_ids[i] << " at index " << i
          << " out of valid vocab range [0, " << config_.vocab_size << ")";
      throw std::runtime_error(oss.str());
    }
  }
}

void TransformerModel::forward_host_rows(std::span<const PagedKVPool::Row> rows,
                                         std::span<const std::int64_t> token_ids, PagedKVPool& pool,
                                         cublasHandle_t cublas_handle,
                                         TransformerModelWorkspace& workspace,
                                         std::vector<__half>& logits_host_out, bool last_token_only,
                                         cudaStream_t stream, ModelTelemetry* telemetry) const {
  check_host_token_ids(token_ids);
  for (const PagedKVPool::Row row : rows) {
    BARYTE_CHECK(pool.append(row.sequence, row.new_tokens, stream),
                 "TransformerModel::forward_host_rows ran out of paged KV blocks");
  }
  if (!pool.try_upload(rows, stream, token_ids)) {
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    BARYTE_CHECK(pool.try_upload(rows, stream, token_ids),
                 "TransformerModel::forward_host_rows upload is still in flight");
  }
  const ForwardBatch batch = ForwardBatch::from_paged(pool);
  AttentionContext attn_ctx = AttentionContext::from_paged_kv(pool, rope_cache_.view());
  const __half* logits = forward_logits(batch, attn_ctx, cublas_handle, workspace, last_token_only,
                                        /*logits_out=*/nullptr, stream, telemetry);
  const std::int64_t logit_rows = last_token_only ? batch.num_seqs : batch.total_tokens;
  logits_host_out.resize(static_cast<std::size_t>(logit_rows * config_.vocab_size));
  BARYTE_CUDA_CHECK(cudaMemcpyAsync(logits_host_out.data(), logits,
                                    logits_host_out.size() * sizeof(__half),
                                    cudaMemcpyDeviceToHost, stream));
  BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void TransformerModel::forward_host_tokens(const std::int64_t* token_ids_host,
                                           std::int64_t batch_size, std::int64_t seq_len,
                                           ContiguousKVCache& kv_cache,
                                           cublasHandle_t cublas_handle,
                                           TransformerModelWorkspace& workspace,
                                           std::vector<__half>& logits_host_out,
                                           bool last_token_only, cudaStream_t stream,
                                           ModelTelemetry* telemetry) const {
  BARYTE_CHECK(!embed_tokens_weight_.empty(),
               "TransformerModel::forward_host_tokens called on empty or moved-from model");
  BARYTE_CHECK(batch_size >= 1, "TransformerModel::forward_host_tokens requires batch_size >= 1");
  BARYTE_CHECK(seq_len >= 0, "TransformerModel::forward_host_tokens requires seq_len >= 0");

  if (seq_len == 0) {
    logits_host_out.clear();
    return;
  }

  BARYTE_CHECK(token_ids_host != nullptr,
               "TransformerModel::forward_host_tokens requires non-null token_ids_host");

  const std::int64_t total_tokens =
      checked_mul_i64(batch_size, seq_len, "Integer overflow in batch_size * seq_len");
  check_host_token_ids({token_ids_host, static_cast<std::size_t>(total_tokens)});

  bool need_w4a16_scratch = is_w4a16();
  if (!need_w4a16_scratch) {
    for (const TransformerLayer& layer : layers_) {
      if (layer.moe_weights().has_fused_gate_up()) {
        need_w4a16_scratch = true;
        break;
      }
    }
  }

  const std::int64_t logit_rows = last_token_only ? batch_size : total_tokens;
  workspace.ensure_capacity(config_, batch_size, total_tokens, logit_rows, need_w4a16_scratch);

  const std::size_t token_bytes =
      checked_mul_size(static_cast<std::size_t>(total_tokens), sizeof(std::int64_t),
                       "Integer overflow in token ID byte count");
  workspace.token_ids_buf.copy_from_host_async(token_ids_host, token_bytes, stream);

  const ForwardBatch batch = ForwardBatch::contiguous(
      batch_size, seq_len, /*positions=*/nullptr, workspace.token_ids_buf.data_as<std::int64_t>());
  AttentionContext attn_ctx = AttentionContext::from_contiguous_kv(kv_cache, rope_cache_.view());

  __half* logits_dev = forward_logits(batch, attn_ctx, cublas_handle, workspace, last_token_only,
                                      /*logits_out=*/nullptr, stream, telemetry);

  const std::size_t logit_elems =
      checked_mul_size(static_cast<std::size_t>(logit_rows),
                       static_cast<std::size_t>(config_.vocab_size),
                       "Integer overflow in host logit element count");
  const std::size_t logit_bytes =
      checked_mul_size(logit_elems, sizeof(__half), "Integer overflow in host logit byte count");
  logits_host_out.resize(logit_elems);
  BARYTE_CUDA_CHECK(
      cudaMemcpyAsync(logits_host_out.data(), logits_dev, logit_bytes, cudaMemcpyDeviceToHost,
                      stream));
  BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace baryte
