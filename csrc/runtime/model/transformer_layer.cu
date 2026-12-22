#include "runtime/model/transformer_layer.h"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "core/tensor_view.h"
#include "kernels/attention/paged_attention.h"
#include "kernels/attention/quantized_kv.h"
#include "kernels/attention/ref_attention.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/elementwise/fused_norm.h"
#include "kernels/elementwise/qk_norm.h"
#include "kernels/elementwise/rmsnorm.h"
#include "kernels/elementwise/rope.h"
#include "kernels/elementwise/swiglu.h"
#include "kernels/elementwise/vector_add.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/moe/moe_forward.h"
#include "kernels/moe/router_topk.h"
#include "kernels/w4a16/w4a16_gemm.h"
#include "runtime/loader/tensor_convert.h"

namespace baryte {
namespace {

constexpr int kBlockSize = 256;

using kernels::checked_add_size;
using kernels::checked_align_up;
using kernels::checked_mul_i64;
using kernels::checked_mul_size;

void validate_base_model_config(const ModelConfig& config) {
  BARYTE_CHECK(config.hidden_size > 0, "ModelConfig hidden_size must be positive");
  BARYTE_CHECK(config.num_attention_heads > 0, "ModelConfig num_attention_heads must be positive");
  BARYTE_CHECK(config.num_key_value_heads > 0, "ModelConfig num_key_value_heads must be positive");
  BARYTE_CHECK(config.head_dim > 0, "ModelConfig head_dim must be positive");
  BARYTE_CHECK(config.num_attention_heads % config.num_key_value_heads == 0,
               "ModelConfig num_attention_heads must be divisible by num_key_value_heads");
  BARYTE_CHECK(config.rope_theta > 0.0, "ModelConfig rope_theta must be positive");
}

void detect_layer_kinds(const ModelConfig& config, bool& any_moe, bool& any_dense) {
  any_moe = false;
  any_dense = false;
  if (config.num_hidden_layers > 0) {
    for (int l = 0; l < config.num_hidden_layers; ++l) {
      if (config.is_moe_layer(l)) {
        any_moe = true;
      } else {
        any_dense = true;
      }
    }
  } else {
    any_moe = config.num_experts > 0;
    any_dense = config.intermediate_size > 0;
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

DeviceBuffer load_optional_f16_tensor(const SafetensorsRegistry& registry, const std::string& name,
                                      std::initializer_list<std::int64_t> expected_shape,
                                      bool required, std::vector<__half>& bf16_scratch,
                                      cudaStream_t stream) {
  if (!required && !registry.has_tensor(name)) {
    return DeviceBuffer{};
  }
  return load_f16_tensor(registry, name, expected_shape, bf16_scratch, stream);
}

LinearWeight load_fp16_linear(const SafetensorsRegistry& registry, const std::string& weight_name,
                              const std::string& bias_name, std::int64_t out_features,
                              std::int64_t in_features, bool load_bias, bool require_bias,
                              std::vector<__half>& bf16_scratch, cudaStream_t stream) {
  DeviceBuffer w =
      load_f16_tensor(registry, weight_name, {out_features, in_features}, bf16_scratch, stream);
  DeviceBuffer b;
  if (load_bias) {
    b = load_optional_f16_tensor(registry, bias_name, {out_features}, require_bias, bf16_scratch,
                                 stream);
  }
  return LinearWeight::make_fp16(std::move(w), out_features, in_features, std::move(b));
}

LinearWeight load_fused_qkv_fp16(const SafetensorsRegistry& registry, const std::string& prefix,
                                 std::int64_t q_dim, std::int64_t kv_dim, std::int64_t hidden_size,
                                 bool require_bias, std::vector<__half>& bf16_scratch,
                                 cudaStream_t stream) {
  const std::int64_t qkv_dim = q_dim + 2 * kv_dim;
  const HostTensorView& q_w =
      require_f16_or_bf16_tensor(registry, prefix + "self_attn.q_proj.weight", {q_dim, hidden_size});
  const HostTensorView& k_w = require_f16_or_bf16_tensor(
      registry, prefix + "self_attn.k_proj.weight", {kv_dim, hidden_size});
  const HostTensorView& v_w = require_f16_or_bf16_tensor(
      registry, prefix + "self_attn.v_proj.weight", {kv_dim, hidden_size});

  const std::size_t q_w_bytes = q_w.nbytes;
  const std::size_t kv_w_bytes = k_w.nbytes;
  const std::size_t qkv_w_bytes =
      checked_add_size(q_w_bytes, checked_mul_size(2u, kv_w_bytes, "QKV weight byte overflow"),
                       "QKV weight byte overflow");

  DeviceBuffer packed_w(qkv_w_bytes);
  auto* dst_w = packed_w.data_as<std::uint8_t>();
  upload_f16_or_bf16_to_device(q_w, dst_w, bf16_scratch, stream);
  upload_f16_or_bf16_to_device(k_w, dst_w + q_w_bytes, bf16_scratch, stream);
  upload_f16_or_bf16_to_device(v_w, dst_w + q_w_bytes + kv_w_bytes, bf16_scratch, stream);

  const std::string q_b_name = prefix + "self_attn.q_proj.bias";
  const std::string k_b_name = prefix + "self_attn.k_proj.bias";
  const std::string v_b_name = prefix + "self_attn.v_proj.bias";
  const bool has_q_b = require_bias || registry.has_tensor(q_b_name);
  const bool has_k_b = require_bias || registry.has_tensor(k_b_name);
  const bool has_v_b = require_bias || registry.has_tensor(v_b_name);

  DeviceBuffer packed_b;
  if (has_q_b || has_k_b || has_v_b) {
    const std::size_t q_b_bytes =
        checked_mul_size(static_cast<std::size_t>(q_dim), sizeof(__half), "Q bias byte overflow");
    const std::size_t kv_b_bytes =
        checked_mul_size(static_cast<std::size_t>(kv_dim), sizeof(__half), "KV bias byte overflow");
    const std::size_t qkv_b_bytes =
        checked_add_size(q_b_bytes, checked_mul_size(2u, kv_b_bytes, "QKV bias byte overflow"),
                         "QKV bias byte overflow");
    packed_b.allocate(qkv_b_bytes);
    if (!(has_q_b && has_k_b && has_v_b)) {
      packed_b.zero_async(stream);
    }
    auto* dst_b = packed_b.data_as<std::uint8_t>();
    if (has_q_b) {
      const HostTensorView& q_b = require_f16_or_bf16_tensor(registry, q_b_name, {q_dim});
      upload_f16_or_bf16_to_device(q_b, dst_b, bf16_scratch, stream);
    }
    if (has_k_b) {
      const HostTensorView& k_b = require_f16_or_bf16_tensor(registry, k_b_name, {kv_dim});
      upload_f16_or_bf16_to_device(k_b, dst_b + q_b_bytes, bf16_scratch, stream);
    }
    if (has_v_b) {
      const HostTensorView& v_b = require_f16_or_bf16_tensor(registry, v_b_name, {kv_dim});
      upload_f16_or_bf16_to_device(v_b, dst_b + q_b_bytes + kv_b_bytes, bf16_scratch, stream);
    }
  }

  return LinearWeight::make_fp16(std::move(packed_w), qkv_dim, hidden_size, std::move(packed_b));
}

StackedExpertWeights load_packed_experts_f16(const SafetensorsRegistry& registry,
                                             const std::string& prefix,
                                             const std::string& proj_name, int num_experts,
                                             std::int64_t rows, std::int64_t cols,
                                             std::vector<__half>& bf16_scratch,
                                             cudaStream_t stream) {
  const std::size_t expert_elems = checked_mul_size(
      static_cast<std::size_t>(rows), static_cast<std::size_t>(cols),
      "Integer overflow in expert weight element count");
  const std::size_t expert_bytes =
      checked_mul_size(expert_elems, sizeof(__half), "Integer overflow in expert weight byte size");
  const std::size_t total_bytes =
      checked_mul_size(static_cast<std::size_t>(num_experts), expert_bytes,
                       "Integer overflow in packed expert weights byte size");

  DeviceBuffer packed(total_bytes);
  for (int e = 0; e < num_experts; ++e) {
    const std::string tensor_name =
        prefix + "mlp.experts." + std::to_string(e) + "." + proj_name + ".weight";
    const HostTensorView& tv = require_f16_or_bf16_tensor(registry, tensor_name, {rows, cols});
    upload_f16_or_bf16_to_device(
        tv, packed.data_as<std::uint8_t>() + static_cast<std::size_t>(e) * expert_bytes,
        bf16_scratch, stream);
  }

  StackedExpertWeights out{};
  out.format = WeightFormat::FP16;
  out.num_experts = num_experts;
  out.out_features = rows;
  out.in_features = cols;
  out.group_size = 0;
  out.weight = std::move(packed);
  return out;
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

void dispatch_linear(const LinearWeightView& weight, const __half* x, __half* out,
                     std::int64_t num_tokens, cublasHandle_t cublas_handle, WorkspaceArena& arena,
                     cudaStream_t stream) {
  BARYTE_CHECK(!weight.empty(), "dispatch_linear called on empty LinearWeightView");
  if (weight.format == WeightFormat::FP16) {
    kernels::launch_cublas_linear_f16(cublas_handle, x, weight.fp16_weight(), weight.bias, out,
                                      num_tokens, weight.out_features, weight.in_features, stream);
    return;
  }
  if (weight.is_w4a16()) {
    const bool has_zero_point = (weight.format == WeightFormat::W4A16_ASYM);
    WorkspaceArena::Scope splitk_scope(arena);
    const std::size_t needed =
        (num_tokens > kernels::kW4A16GemvMaxM)
            ? kernels::w4a16_gemm_workspace_bytes(num_tokens, weight.out_features,
                                                  weight.in_features, weight.group_size)
            : 0u;
    void* scratch_ptr = (needed > 0u) ? arena.alloc_bytes(needed) : nullptr;
    kernels::launch_w4a16_linear(
        x, static_cast<const std::uint32_t*>(weight.weight), weight.scales,
        static_cast<const std::uint32_t*>(weight.zeros), weight.bias, out, num_tokens,
        weight.out_features, weight.in_features, weight.group_size, has_zero_point, scratch_ptr,
        needed, stream);
    return;
  }
  BARYTE_CHECK(false, std::string("Unsupported LinearWeight format: ") +
                          weight_format_name(weight.format));
}

__global__ void fill_positions_kernel(std::int64_t* __restrict__ positions_out,
                                      std::int64_t total_tokens, std::int64_t seq_len,
                                      std::int64_t past_len) {
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < total_tokens; idx += stride) {
    positions_out[idx] = past_len + (idx % seq_len);
  }
}

// Same-batch results must repeat bit for bit, which the atomic reduction does not give.
constexpr auto kMoeReduce = kernels::MoeDownReduceMode::kDeterministic;

// The fused op keeps its routing on the device, so telemetry reruns the router and reads that back.
void count_routed_experts(const MoeWeights& moe, const __half* x, std::int64_t tokens,
                          std::int64_t hidden, WorkspaceArena& arena, cudaStream_t stream,
                          LayerTelemetry& telemetry) {
  const auto experts = static_cast<std::size_t>(moe.num_experts);
  const auto assignments = static_cast<std::size_t>(tokens * moe.top_k);
  WorkspaceArena::Scope scope(arena);
  float* weights = arena.alloc<float>(assignments);
  auto* ids = arena.alloc<std::int32_t>(assignments);
  auto* counts = arena.alloc<std::int32_t>(experts);
  kernels::launch_moe_router_topk_f16(x, moe.router.view().fp16_weight(), weights, ids, counts,
                                      tokens, hidden, moe.num_experts, moe.norm_topk_prob, stream);
  std::vector<std::int32_t> host(experts);
  BARYTE_CUDA_CHECK(cudaMemcpyAsync(host.data(), counts, experts * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost, stream));
  BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
  telemetry.expert_counts.resize(experts);
  for (std::size_t e = 0; e < experts; ++e) {
    telemetry.expert_counts[e] += static_cast<std::uint64_t>(host[e]);
  }
  telemetry.routed_tokens += static_cast<std::uint64_t>(tokens);
}

}  // namespace

void TransformerLayerWorkspace::plan_layer_scratch(ArenaPlan& plan, const ModelConfig& config,
                                                   std::int64_t max_tokens,
                                                   bool enable_w4a16_scratch) {
  BARYTE_CHECK(max_tokens >= 0,
               "TransformerLayerWorkspace::plan_layer_scratch requires max_tokens >= 0");
  if (max_tokens == 0) {
    return;
  }

  validate_base_model_config(config);

  const std::size_t tok_sz = static_cast<std::size_t>(max_tokens);
  const std::size_t hidden_sz = static_cast<std::size_t>(config.hidden_size);
  const std::size_t q_dim_sz = static_cast<std::size_t>(config.q_dim());
  const std::size_t kv_dim_sz = static_cast<std::size_t>(config.kv_dim());
  const std::size_t qkv_dim_sz = checked_add_size(
      q_dim_sz, checked_mul_size(2u, kv_dim_sz, "Integer overflow in 2 * kv_dim"),
      "Integer overflow in qkv_dim");

  const std::size_t hidden_bytes = checked_mul_size(
      checked_mul_size(tok_sz, hidden_sz, "Integer overflow in hidden workspace elements"),
      sizeof(__half), "Integer overflow in hidden workspace bytes");
  const std::size_t q_bytes = checked_mul_size(
      checked_mul_size(tok_sz, q_dim_sz, "Integer overflow in q workspace elements"),
      sizeof(__half), "Integer overflow in q workspace bytes");
  const std::size_t qkv_bytes = checked_mul_size(
      checked_mul_size(tok_sz, qkv_dim_sz, "Integer overflow in qkv workspace elements"),
      sizeof(__half), "Integer overflow in qkv workspace bytes");
  const std::size_t pos_bytes =
      checked_mul_size(tok_sz, sizeof(std::int64_t), "Integer overflow in positions bytes");

  // Scope 1 (Attention):
  //   Slot A: aliases `qkv_buf` (steps 2-6) and `proj_out` (steps 7-8)
  //   Slot B: aliases `norm_buf` (steps 1-2), `positions_buf` (step 4), and `attn_out` (steps 6-7)
  {
    ArenaPlan::Scope attn_scope(plan);
    const std::size_t slot_a_bytes = (std::max)(qkv_bytes, hidden_bytes);
    const std::size_t slot_b_bytes = (std::max)({hidden_bytes, pos_bytes, q_bytes});
    plan.alloc_bytes(slot_a_bytes);
    plan.alloc_bytes(slot_b_bytes);
    if (enable_w4a16_scratch) {
      const std::int64_t qkv_dim_i64 = config.q_dim() + 2 * config.kv_dim();
      const std::size_t attn_splitk = (std::max)(
          max_w4a16_splitk_bytes_up_to(max_tokens, qkv_dim_i64, config.hidden_size),
          max_w4a16_splitk_bytes_up_to(max_tokens, config.hidden_size, config.q_dim()));
      plan.alloc_bytes(attn_splitk);
    }
  }

  // Scope 2 (MLP, aliases Attention): `norm_buf`, reused in place as the MLP output, + its scratch
  ArenaPlan::Scope mlp_scope(plan);
  plan.alloc_bytes(hidden_bytes);
  bool any_moe = false;
  bool any_dense = false;
  detect_layer_kinds(config, any_moe, any_dense);
  plan_mlp_scratch(plan, config, max_tokens, any_moe, any_dense, enable_w4a16_scratch);
}

void TransformerLayerWorkspace::plan_mlp_scratch(ArenaPlan& plan, const ModelConfig& config,
                                                 std::int64_t max_tokens, bool moe, bool dense,
                                                 bool enable_w4a16_scratch) {
  const std::size_t tok_sz = static_cast<std::size_t>(max_tokens);
  const std::size_t hidden_sz = static_cast<std::size_t>(config.hidden_size);
  const std::size_t hidden_bytes = checked_mul_size(
      checked_mul_size(tok_sz, hidden_sz, "Integer overflow in hidden workspace elements"),
      sizeof(__half), "Integer overflow in hidden workspace bytes");

  // Dense MLP: `mlp_gate` + `mlp_up`
  if (dense) {
    BARYTE_CHECK(
        config.intermediate_size > 0,
        "TransformerLayerWorkspace requires positive intermediate_size for dense MLP layers");
    const std::size_t inter_bytes = checked_mul_size(
        checked_mul_size(tok_sz, static_cast<std::size_t>(config.intermediate_size),
                         "Integer overflow in dense MLP workspace elements"),
        sizeof(__half), "Integer overflow in dense MLP workspace bytes");
    ArenaPlan::Scope dense_scope(plan);
    plan.alloc_bytes(inter_bytes);
    plan.alloc_bytes(inter_bytes);
    if (enable_w4a16_scratch) {
      const std::size_t dense_splitk = (std::max)(
          max_w4a16_splitk_bytes_up_to(max_tokens, config.intermediate_size, config.hidden_size),
          max_w4a16_splitk_bytes_up_to(max_tokens, config.hidden_size, config.intermediate_size));
      plan.alloc_bytes(dense_splitk);
    }
  }

  // Sparse MoE: aliased routing and expert scratch
  if (moe) {
    BARYTE_CHECK(
        config.moe_intermediate_size > 0,
        "TransformerLayerWorkspace requires positive moe_intermediate_size for MoE layers");
    BARYTE_CHECK(config.num_experts > 0 && config.num_experts_per_tok >= 1 &&
                     config.num_experts_per_tok <= config.num_experts,
                 "TransformerLayerWorkspace invalid num_experts / num_experts_per_tok");
    const std::size_t moe_scratch_bytes = kernels::ref_moe_device_scratch_bytes(
        max_tokens, config.hidden_size, config.moe_intermediate_size, config.num_experts,
        config.num_experts_per_tok);
    if (enable_w4a16_scratch) {
      const std::size_t e_sz = static_cast<std::size_t>(config.num_experts);
      const std::size_t k_sz = static_cast<std::size_t>(config.num_experts_per_tok);
      const std::size_t i_moe_sz = static_cast<std::size_t>(config.moe_intermediate_size);
      const std::size_t tk_sz =
          checked_mul_size(tok_sz, k_sz, "Integer overflow in MoE total assignments");
      const std::size_t te_sz =
          checked_mul_size(tok_sz, e_sz, "Integer overflow in MoE router logits elements");
      const std::size_t ti_sz =
          checked_mul_size(tok_sz, i_moe_sz, "Integer overflow in MoE intermediate elements");
      const std::size_t t2i_sz =
          checked_mul_size(ti_sz, 2u, "Integer overflow in MoE gate_up elements");
      const std::size_t th_sz =
          checked_mul_size(tok_sz, hidden_sz, "Integer overflow in MoE hidden elements");

      const std::size_t router_bytes =
          checked_mul_size(te_sz, sizeof(__half), "Integer overflow in MoE router logits bytes");
      const std::size_t topk_w_bytes =
          checked_mul_size(tk_sz, sizeof(float), "Integer overflow in MoE topk_weights bytes");
      const std::size_t topk_id_bytes =
          checked_mul_size(tk_sz, sizeof(std::int32_t), "Integer overflow in MoE topk_ids bytes");
      const std::size_t accum_f32_bytes =
          checked_mul_size(th_sz, sizeof(float), "Integer overflow in MoE accum_f32 bytes");
      const std::size_t moe_inter_bytes =
          checked_mul_size(ti_sz, sizeof(__half), "Integer overflow in MoE intermediate bytes");
      const std::size_t moe_gate_up_bytes =
          checked_mul_size(t2i_sz, sizeof(__half), "Integer overflow in MoE gate_up bytes");

      const std::int64_t two_i_moe = checked_mul_i64(
          std::int64_t{2}, config.moe_intermediate_size,
          "Integer overflow in 2 * moe_intermediate_size");
      const std::size_t router_splitk =
          max_w4a16_splitk_bytes_up_to(max_tokens, config.num_experts, config.hidden_size);
      const std::size_t max_expert_splitk = (std::max)({
          max_w4a16_splitk_bytes_up_to(max_tokens, two_i_moe, config.hidden_size),
          max_w4a16_splitk_bytes_up_to(max_tokens, config.moe_intermediate_size,
                                       config.hidden_size),
          max_w4a16_splitk_bytes_up_to(max_tokens, config.hidden_size,
                                       config.moe_intermediate_size),
      });

      {
        ArenaPlan::Scope ref_moe_scope(plan);
        plan.alloc_bytes(moe_scratch_bytes);
      }
      {
        ArenaPlan::Scope route_scope(plan);
        plan.alloc_bytes(router_bytes);
        plan.alloc_bytes(topk_w_bytes);
        plan.alloc_bytes(topk_id_bytes);
        plan.alloc_bytes(router_splitk);
      }
      {
        ArenaPlan::Scope exec_interleaved_scope(plan);
        plan.alloc_bytes(topk_id_bytes);
        plan.alloc_bytes(topk_w_bytes);
        plan.alloc_bytes(accum_f32_bytes);
        plan.alloc_bytes(hidden_bytes);
        plan.alloc_bytes(moe_gate_up_bytes);
        plan.alloc_bytes(moe_inter_bytes);
        plan.alloc_bytes(max_expert_splitk);
      }
      {
        ArenaPlan::Scope exec_sep_scope(plan);
        plan.alloc_bytes(topk_id_bytes);
        plan.alloc_bytes(topk_w_bytes);
        plan.alloc_bytes(accum_f32_bytes);
        plan.alloc_bytes(hidden_bytes);
        plan.alloc_bytes(moe_inter_bytes);
        plan.alloc_bytes(moe_inter_bytes);
        plan.alloc_bytes(max_expert_splitk);
      }
    } else {
      ArenaPlan::Scope moe_scope(plan);
      plan.alloc_bytes(moe_scratch_bytes);
    }
  }
}

std::size_t TransformerLayerWorkspace::disjoint_equivalent_bytes(const ModelConfig& config,
                                                                 std::int64_t max_tokens) {
  BARYTE_CHECK(max_tokens >= 0,
               "TransformerLayerWorkspace::disjoint_equivalent_bytes requires max_tokens >= 0");
  if (max_tokens == 0) {
    return 0u;
  }
  validate_base_model_config(config);

  const std::size_t t = static_cast<std::size_t>(max_tokens);
  const std::size_t h = static_cast<std::size_t>(config.hidden_size);
  const std::size_t q_dim = static_cast<std::size_t>(config.q_dim());
  const std::size_t kv_dim = static_cast<std::size_t>(config.kv_dim());

  const std::size_t hidden_f16 = checked_mul_size(checked_mul_size(t, h, "overflow"), sizeof(__half), "overflow");
  const std::size_t q_f16 = checked_mul_size(checked_mul_size(t, q_dim, "overflow"), sizeof(__half), "overflow");
  const std::size_t kv_f16 = checked_mul_size(checked_mul_size(t, kv_dim, "overflow"), sizeof(__half), "overflow");
  const std::size_t pos_i64 = checked_mul_size(t, sizeof(std::int64_t), "overflow");

  // D1.6 disjoint layer allocations: norm + q + k + v + attn_out + proj_out + positions
  std::size_t total = 0u;
  total = checked_add_size(total, checked_mul_size(2u, hidden_f16, "overflow"), "overflow");
  total = checked_add_size(total, checked_mul_size(2u, q_f16, "overflow"), "overflow");
  total = checked_add_size(total, checked_mul_size(2u, kv_f16, "overflow"), "overflow");
  total = checked_add_size(total, pos_i64, "overflow");

  bool any_moe = false;
  bool any_dense = false;
  detect_layer_kinds(config, any_moe, any_dense);

  if (any_dense) {
    const std::size_t inter_f16 = checked_mul_size(
        checked_mul_size(t, static_cast<std::size_t>(config.intermediate_size), "overflow"),
        sizeof(__half), "overflow");
    total = checked_add_size(total, checked_mul_size(2u, inter_f16, "overflow"), "overflow");
  }

  if (any_moe) {
    const std::size_t e = static_cast<std::size_t>(config.num_experts);
    const std::size_t k = static_cast<std::size_t>(config.num_experts_per_tok);
    const std::size_t i_moe = static_cast<std::size_t>(config.moe_intermediate_size);
    const std::size_t router_f16 =
        checked_mul_size(checked_mul_size(t, e, "overflow"), sizeof(__half), "overflow");
    const std::size_t tk = checked_mul_size(t, k, "overflow");
    const std::size_t tk_4b = checked_mul_size(tk, sizeof(float), "overflow");
    const std::size_t moe_inter_f16 =
        checked_mul_size(checked_mul_size(t, i_moe, "overflow"), sizeof(__half), "overflow");
    const std::size_t accum_f32 =
        checked_mul_size(checked_mul_size(t, h, "overflow"), sizeof(float), "overflow");
    // D1.6 disjoint RefMoeWorkspace:
    // router_logits + 2*topk_w + 2*topk_id + expert_in + expert_out + expert_gate + expert_up + accum_f32
    total = checked_add_size(total, router_f16, "overflow");
    total = checked_add_size(total, checked_mul_size(4u, tk_4b, "overflow"), "overflow");
    total = checked_add_size(total, checked_mul_size(2u, hidden_f16, "overflow"), "overflow");
    total = checked_add_size(total, checked_mul_size(2u, moe_inter_f16, "overflow"), "overflow");
    total = checked_add_size(total, accum_f32, "overflow");
  }

  return total;
}

void TransformerLayerWorkspace::ensure_capacity(const ModelConfig& config,
                                                std::int64_t max_tokens,
                                                bool enable_w4a16_scratch) {
  BARYTE_CHECK(max_tokens >= 0,
               "TransformerLayerWorkspace::ensure_capacity requires max_tokens >= 0");
  if (max_tokens == 0) {
    return;
  }

  ArenaPlan plan;
  plan_layer_scratch(plan, config, max_tokens, enable_w4a16_scratch);
  const std::size_t base_aligned = checked_align_up(
      arena.used_bytes(), kernels::kDefaultDeviceAlignment,
      "TransformerLayerWorkspace::ensure_capacity alignment overflow");
  const std::size_t required = checked_add_size(
      base_aligned, plan.peak_bytes(), "TransformerLayerWorkspace::ensure_capacity size overflow");
  arena.reserve(required);

  bool any_moe = false;
  bool any_dense = false;
  detect_layer_kinds(config, any_moe, any_dense);
  if (any_moe) {
    moe_workspace.ensure_host_capacity(max_tokens, config.num_experts, config.num_experts_per_tok);
  }
}

TransformerLayer TransformerLayer::load_from_registry(const ModelConfig& config, int layer_idx,
                                                      const SafetensorsRegistry& registry,
                                                      cudaStream_t stream) {
  BARYTE_CHECK(config.num_hidden_layers > 0, "ModelConfig num_hidden_layers must be positive");
  BARYTE_CHECK(layer_idx >= 0 && layer_idx < config.num_hidden_layers,
               "TransformerLayer::load_from_registry layer_idx out of range");
  validate_base_model_config(config);

  TransformerLayer layer;
  layer.config_ = config;
  layer.layer_idx_ = layer_idx;
  layer.is_moe_ = config.is_moe_layer(layer_idx);

  const std::int64_t h = config.hidden_size;
  const std::int64_t q_dim = config.q_dim();
  const std::int64_t kv_dim = config.kv_dim();
  const std::int64_t q_norm_dim = config.q_norm_dim();
  const std::int64_t k_norm_dim = config.k_norm_dim();
  const std::string prefix = "model.layers." + std::to_string(layer_idx) + ".";
  std::vector<__half> bf16_scratch;

  layer.input_layernorm_weight_ =
      load_f16_tensor(registry, prefix + "input_layernorm.weight", {h}, bf16_scratch, stream);
  layer.post_attention_layernorm_weight_ = load_f16_tensor(
      registry, prefix + "post_attention_layernorm.weight", {h}, bf16_scratch, stream);

  layer.attn_weights_.q_dim = q_dim;
  layer.attn_weights_.kv_dim = kv_dim;
  layer.attn_weights_.qkv_proj = load_fused_qkv_fp16(
      registry, prefix, q_dim, kv_dim, h, config.attention_bias, bf16_scratch, stream);
  layer.attn_weights_.o_proj = load_fp16_linear(
      registry, prefix + "self_attn.o_proj.weight", prefix + "self_attn.o_proj.bias", h, q_dim,
      /*load_bias=*/true, /*require_bias=*/config.attention_bias, bf16_scratch, stream);
  layer.attn_weights_.q_norm_weight = load_f16_tensor(
      registry, prefix + "self_attn.q_norm.weight", {q_norm_dim}, bf16_scratch, stream);
  layer.attn_weights_.k_norm_weight = load_f16_tensor(
      registry, prefix + "self_attn.k_norm.weight", {k_norm_dim}, bf16_scratch, stream);

  if (layer.is_moe_) {
    BARYTE_CHECK(config.num_experts > 0 && config.num_experts_per_tok >= 1 &&
                     config.num_experts_per_tok <= config.num_experts,
                 "TransformerLayer invalid MoE expert configuration");
    BARYTE_CHECK(config.moe_intermediate_size > 0,
                 "TransformerLayer requires positive moe_intermediate_size for MoE layers");

    const std::int64_t e_count = config.num_experts;
    const std::int64_t i_moe = config.moe_intermediate_size;
    layer.moe_weights_.num_experts = config.num_experts;
    layer.moe_weights_.top_k = config.num_experts_per_tok;
    layer.moe_weights_.norm_topk_prob = config.norm_topk_prob;
    layer.moe_weights_.router = load_fp16_linear(
        registry, prefix + "mlp.gate.weight", "", e_count, h, /*load_bias=*/false,
        /*require_bias=*/false, bf16_scratch, stream);
    layer.moe_weights_.gate_proj = load_packed_experts_f16(
        registry, prefix, "gate_proj", config.num_experts, i_moe, h, bf16_scratch, stream);
    layer.moe_weights_.up_proj = load_packed_experts_f16(
        registry, prefix, "up_proj", config.num_experts, i_moe, h, bf16_scratch, stream);
    layer.moe_weights_.down_proj = load_packed_experts_f16(
        registry, prefix, "down_proj", config.num_experts, h, i_moe, bf16_scratch, stream);
  } else {
    BARYTE_CHECK(config.intermediate_size > 0,
                 "TransformerLayer requires positive intermediate_size for dense MLP layers");
    const std::int64_t i_dense = config.intermediate_size;
    layer.dense_mlp_weights_.gate_proj = load_fp16_linear(
        registry, prefix + "mlp.gate_proj.weight", "", i_dense, h, /*load_bias=*/false,
        /*require_bias=*/false, bf16_scratch, stream);
    layer.dense_mlp_weights_.up_proj = load_fp16_linear(
        registry, prefix + "mlp.up_proj.weight", "", i_dense, h, /*load_bias=*/false,
        /*require_bias=*/false, bf16_scratch, stream);
    layer.dense_mlp_weights_.down_proj = load_fp16_linear(
        registry, prefix + "mlp.down_proj.weight", "", h, i_dense, /*load_bias=*/false,
        /*require_bias=*/false, bf16_scratch, stream);
  }

  // Synchronize stream so mmap'd host storage in `registry` may be released immediately on return.
  BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
  return layer;
}

TransformerLayer TransformerLayer::load_from_w4a16_registry(const ModelConfig& config,
                                                            const W4A16QuantConfig& quant_cfg,
                                                            int layer_idx,
                                                            const SafetensorsRegistry& registry,
                                                            cudaStream_t stream,
                                                            bool fuse_gate_up) {
  BARYTE_CHECK(config.num_hidden_layers > 0, "ModelConfig num_hidden_layers must be positive");
  BARYTE_CHECK(layer_idx >= 0 && layer_idx < config.num_hidden_layers,
               "TransformerLayer::load_from_w4a16_registry layer_idx out of range");
  validate_base_model_config(config);

  if (config.is_moe_layer(layer_idx)) {
    BARYTE_CHECK(config.num_experts > 0 && config.num_experts_per_tok >= 1 &&
                     config.num_experts_per_tok <= config.num_experts,
                 "TransformerLayer invalid MoE expert configuration");
    BARYTE_CHECK(config.moe_intermediate_size > 0,
                 "TransformerLayer requires positive moe_intermediate_size for MoE layers");
  } else {
    BARYTE_CHECK(config.intermediate_size > 0,
                 "TransformerLayer requires positive intermediate_size for dense MLP layers");
  }

  W4A16LayerWeights loaded =
      load_w4a16_layer_weights(config, quant_cfg, layer_idx, registry, stream, fuse_gate_up);

  TransformerLayer layer;
  layer.config_ = config;
  layer.layer_idx_ = loaded.layer_idx;
  layer.is_moe_ = loaded.is_moe;
  layer.input_layernorm_weight_ = std::move(loaded.input_layernorm_weight);
  layer.post_attention_layernorm_weight_ = std::move(loaded.post_attention_layernorm_weight);
  layer.attn_weights_ = std::move(loaded.attention);
  layer.moe_weights_ = std::move(loaded.moe);
  layer.dense_mlp_weights_ = std::move(loaded.dense_mlp);
  return layer;
}

bool TransformerLayer::has_w4a16_weights() const noexcept {
  if (attn_weights_.qkv_proj.is_w4a16() || attn_weights_.o_proj.is_w4a16()) {
    return true;
  }
  if (is_moe_) {
    return moe_weights_.router.is_w4a16() || moe_weights_.gate_proj.is_w4a16() ||
           moe_weights_.up_proj.is_w4a16() || moe_weights_.gate_up_proj.is_w4a16() ||
           moe_weights_.down_proj.is_w4a16();
  }
  return dense_mlp_weights_.gate_proj.is_w4a16() || dense_mlp_weights_.up_proj.is_w4a16() ||
         dense_mlp_weights_.down_proj.is_w4a16();
}

std::size_t TransformerLayer::weight_bytes() const noexcept {
  return input_layernorm_weight_.size_bytes() + post_attention_layernorm_weight_.size_bytes() +
         attn_weights_.weight_bytes() + moe_weights_.weight_bytes() +
         dense_mlp_weights_.weight_bytes();
}

void TransformerLayer::forward(const __half* hidden_in, __half* hidden_out,
                               const ForwardBatch& batch, AttentionContext& attn_ctx,
                               cublasHandle_t cublas_handle, TransformerLayerWorkspace& workspace,
                               cudaStream_t stream, LayerTelemetry* telemetry) const {
  BARYTE_CHECK(!input_layernorm_weight_.empty(),
               "TransformerLayer::forward called on empty or moved-from layer");
  if (attn_ctx.kv_backend == KVBackend::Paged) {
    forward_paged(hidden_in, hidden_out, batch, attn_ctx, cublas_handle, workspace, stream,
                  telemetry);
    return;
  }
  BARYTE_CHECK(!batch.is_ragged, "TransformerLayer::forward ragged batches require paged KV");
  BARYTE_CHECK(attn_ctx.kv_dtype == KVDType::FP16,
               "TransformerLayer::forward contiguous KV only holds FP16");
  BARYTE_CHECK(attn_ctx.contiguous_kv != nullptr,
               "TransformerLayer::forward requires non-null AttentionContext::contiguous_kv");
  BARYTE_CHECK(batch.batch_size >= 1, "TransformerLayer::forward requires batch_size >= 1");
  BARYTE_CHECK(batch.seq_len >= 0, "TransformerLayer::forward requires seq_len >= 0");
  BARYTE_CHECK(cublas_handle != nullptr,
               "TransformerLayer::forward requires non-null cublas_handle");

  ContiguousKVCache& kv_cache = *attn_ctx.contiguous_kv;
  const std::int64_t batch_size = batch.batch_size;
  const std::int64_t seq_len = batch.seq_len;

  BARYTE_CHECK(kv_cache.batch_size() == batch_size,
               "TransformerLayer::forward kv_cache batch_size mismatch");
  BARYTE_CHECK(kv_cache.num_kv_heads() == config_.num_key_value_heads,
               "TransformerLayer::forward kv_cache num_kv_heads mismatch");
  BARYTE_CHECK(kv_cache.head_dim() == config_.head_dim,
               "TransformerLayer::forward kv_cache head_dim mismatch");
  BARYTE_CHECK(layer_idx_ >= 0 && layer_idx_ < kv_cache.num_layers(),
               "TransformerLayer::forward layer_idx out of kv_cache range");

  if (seq_len == 0) {
    return;
  }

  BARYTE_CHECK(hidden_in != nullptr && hidden_out != nullptr,
               "TransformerLayer::forward requires non-null hidden_in and hidden_out");

  const std::int64_t total_tokens =
      checked_mul_i64(batch_size, seq_len, "Integer overflow in batch_size * seq_len");
  BARYTE_CHECK(batch.total_tokens == 0 || batch.total_tokens == total_tokens,
               "TransformerLayer::forward batch.total_tokens mismatch with batch_size * seq_len");

  const std::int64_t hidden_size = config_.hidden_size;
  const std::int64_t hidden_elems =
      checked_mul_i64(total_tokens, hidden_size, "Integer overflow in total_tokens * hidden_size");
  const std::int64_t past_len = kv_cache.layer_seq_len(layer_idx_);
  BARYTE_CHECK(seq_len <= kv_cache.max_seq_len() - past_len,
               "TransformerLayer::forward seq_len exceeds kv_cache max_seq_len");

  workspace.ensure_capacity(config_, total_tokens,
                            has_w4a16_weights() || moe_weights_.has_fused_gate_up());

  const std::int64_t q_dim = attn_weights_.q_dim;
  const std::int64_t kv_dim = attn_weights_.kv_dim;
  const std::int64_t qkv_dim = attn_weights_.qkv_dim();
  const std::int64_t num_q_heads = config_.num_attention_heads;
  const std::int64_t num_kv_heads = config_.num_key_value_heads;
  const std::int64_t head_dim = config_.head_dim;
  const float eps = config_.rms_norm_eps;

  const std::size_t hidden_bytes =
      checked_mul_size(static_cast<std::size_t>(hidden_elems), sizeof(__half),
                       "Integer overflow in hidden bytes");
  const std::size_t q_bytes = checked_mul_size(
      checked_mul_size(static_cast<std::size_t>(total_tokens), static_cast<std::size_t>(q_dim),
                       "Integer overflow in q elements"),
      sizeof(__half), "Integer overflow in q bytes");
  const std::size_t qkv_bytes = checked_mul_size(
      checked_mul_size(static_cast<std::size_t>(total_tokens), static_cast<std::size_t>(qkv_dim),
                       "Integer overflow in qkv elements"),
      sizeof(__half), "Integer overflow in qkv bytes");
  const std::size_t pos_bytes = checked_mul_size(
      static_cast<std::size_t>(total_tokens), sizeof(std::int64_t), "Integer overflow in pos bytes");

  // Phase A: Attention sub-block (scoped on WorkspaceArena)
  {
    WorkspaceArena::Scope attn_scope(workspace.arena);
    void* slot_a = workspace.arena.alloc_bytes((std::max)(qkv_bytes, hidden_bytes));
    void* slot_b = workspace.arena.alloc_bytes((std::max)({hidden_bytes, pos_bytes, q_bytes}));

    __half* norm_ptr = static_cast<__half*>(slot_b);
    __half* qkv_ptr = static_cast<__half*>(slot_a);
    __half* q_ptr = qkv_ptr;
    __half* k_ptr = qkv_ptr + q_dim;
    __half* v_ptr = qkv_ptr + q_dim + kv_dim;

    // 1) Input RMSNorm -> Slot B
    kernels::launch_rmsnorm_f16(hidden_in, input_layernorm_weight_.data_as<__half>(), norm_ptr,
                                total_tokens, hidden_size, eps, stream);

    // 2) Fused QKV projection: Slot B -> Slot A (`[T, q_dim + 2 * kv_dim]`)
    dispatch_linear(attn_weights_.qkv_proj.view(), norm_ptr, qkv_ptr, total_tokens, cublas_handle,
                    workspace.arena, stream);

    // 3) In-place strided QK-Norm on Slot A (`norm_ptr` in Slot B is now dead)
    kernels::launch_qk_norm_f16(q_ptr, k_ptr, attn_weights_.q_norm_weight.data_as<__half>(),
                                attn_weights_.k_norm_weight.data_as<__half>(), q_ptr, k_ptr,
                                total_tokens, num_q_heads, num_kv_heads, head_dim, eps,
                                config_.qk_norm_per_head, stream, qkv_dim, qkv_dim);

    // 4) Positions (reusing Slot B when auto-generated) + in-place strided RoPE on Slot A
    const std::int64_t* pos_ptr = batch.positions;
    if (pos_ptr == nullptr) {
      auto* generated_pos = static_cast<std::int64_t*>(slot_b);
      const std::int64_t needed_blocks = kernels::ceil_div_i64(total_tokens, kBlockSize);
      const int grid_x = static_cast<int>((std::min)(needed_blocks, kernels::kMaxGridDimX));
      fill_positions_kernel<<<grid_x, kBlockSize, 0, stream>>>(generated_pos, total_tokens, seq_len,
                                                               past_len);
      BARYTE_CUDA_CHECK_LAST();
      pos_ptr = generated_pos;
    }

    if (!attn_ctx.rope_tables.empty()) {
      BARYTE_CHECK(attn_ctx.rope_tables.rotary_dim == head_dim,
                   "TransformerLayer::forward AttentionContext::rope_tables rotary_dim mismatch");
      if (batch.positions == nullptr) {
        BARYTE_CHECK(past_len + seq_len <= attn_ctx.rope_tables.max_seq_len,
                     "TransformerLayer::forward sequence length exceeds RoPE table max_seq_len");
      }
      kernels::launch_rope_with_tables_f16(
          q_ptr, k_ptr, pos_ptr, attn_ctx.rope_tables.cos_table, attn_ctx.rope_tables.sin_table,
          attn_ctx.rope_tables.max_seq_len, q_ptr, k_ptr, total_tokens, num_q_heads, num_kv_heads,
          head_dim, head_dim, stream, qkv_dim, qkv_dim);
    } else {
      kernels::launch_rope_f16(q_ptr, k_ptr, pos_ptr, q_ptr, k_ptr, total_tokens, num_q_heads,
                               num_kv_heads, head_dim, head_dim, config_.rope_theta, stream,
                               qkv_dim, qkv_dim);
    }

    // 5) Append strided K/V slices directly from Slot A into contiguous KV cache
    const std::int64_t appended_past_len =
        kv_cache.append_layer(layer_idx_, k_ptr, v_ptr, seq_len, stream, qkv_dim);
    const std::int64_t new_kv_len = appended_past_len + seq_len;

    // 6) Attention: strided Q from Slot A -> contiguous `attn_out` in Slot B (`positions` is dead)
    __half* attn_out_ptr = static_cast<__half*>(slot_b);
    if (seq_len == 1) {
      kernels::launch_ref_decode_attention_f16(q_ptr, kv_cache.k_layer(layer_idx_),
                                               kv_cache.v_layer(layer_idx_), attn_out_ptr,
                                               batch_size, new_kv_len, kv_cache.max_seq_len(),
                                               num_q_heads, num_kv_heads, head_dim, 0.0f, stream,
                                               qkv_dim);
    } else {
      kernels::launch_ref_prefill_attention_f16(
          q_ptr, kv_cache.k_layer(layer_idx_), kv_cache.v_layer(layer_idx_), attn_out_ptr,
          batch_size, seq_len, new_kv_len, kv_cache.max_seq_len(), appended_past_len, num_q_heads,
          num_kv_heads, head_dim, 0.0f, true, stream, qkv_dim);
    }

    // 7) Output projection: Slot B (`attn_out`) -> Slot A (`proj_out`, aliasing dead `qkv_buf`)
    __half* proj_out_ptr = static_cast<__half*>(slot_a);
    dispatch_linear(attn_weights_.o_proj.view(), attn_out_ptr, proj_out_ptr, total_tokens,
                    cublas_handle, workspace.arena, stream);

    // 8) Attention residual add (`hidden_out` may alias `hidden_in`)
    kernels::launch_vector_add_f16(hidden_in, proj_out_ptr, hidden_out, hidden_elems, stream);
    if (telemetry != nullptr) {
      telemetry->layer_idx = layer_idx_;
      telemetry->is_moe = is_moe_;
      accumulate_activation_stats_f16(hidden_out, hidden_elems, telemetry->post_attn_residual,
                                      workspace.telemetry_scratch, stream);
    }
  }  // Attention scope rewinds: MLP/MoE completely aliases Attention VRAM.

  // Phase B: Post-attention RMSNorm + Sparse-MoE / Dense MLP + residual add
  {
    WorkspaceArena::Scope mlp_scope(workspace.arena);
    __half* norm_ptr = static_cast<__half*>(workspace.arena.alloc_bytes(hidden_bytes));

    // 9) Post-attention RMSNorm
    kernels::launch_rmsnorm_f16(hidden_out, post_attention_layernorm_weight_.data_as<__half>(),
                                norm_ptr, total_tokens, hidden_size, eps, stream);

    // 10) Sparse-MoE or Dense MLP -> writes output in-place to `norm_ptr` once inputs are consumed
    reference_mlp(norm_ptr, total_tokens, cublas_handle, workspace, stream, telemetry);

    // 11) MLP residual add
    kernels::launch_vector_add_f16(hidden_out, norm_ptr, hidden_out, hidden_elems, stream);
    if (telemetry != nullptr) {
      accumulate_activation_stats_f16(hidden_out, hidden_elems, telemetry->post_mlp_output,
                                      workspace.telemetry_scratch, stream);
    }
  }
}

void TransformerLayer::reference_mlp(__half* norm_ptr, std::int64_t total_tokens,
                                     cublasHandle_t cublas_handle,
                                     TransformerLayerWorkspace& workspace, cudaStream_t stream,
                                     LayerTelemetry* telemetry) const {
  const std::int64_t hidden_size = config_.hidden_size;
  const std::int64_t hidden_elems =
      checked_mul_i64(total_tokens, hidden_size, "Integer overflow in total_tokens * hidden_size");
  if (is_moe_) {
    const bool pure_fp16_moe = !moe_weights_.has_fused_gate_up() &&
                               moe_weights_.router.format() == WeightFormat::FP16 &&
                               moe_weights_.gate_proj.format == WeightFormat::FP16 &&
                               moe_weights_.up_proj.format == WeightFormat::FP16 &&
                               moe_weights_.down_proj.format == WeightFormat::FP16;
    if (pure_fp16_moe) {
      const std::size_t moe_scratch_bytes = kernels::ref_moe_device_scratch_bytes(
          total_tokens, hidden_size, config_.moe_intermediate_size, config_.num_experts,
          config_.num_experts_per_tok);
      void* moe_scratch_ptr = workspace.arena.alloc_bytes(moe_scratch_bytes);

      kernels::launch_ref_moe_f16(
          cublas_handle, norm_ptr, moe_weights_.router.view().fp16_weight(),
          moe_weights_.gate_proj.fp16_data(), moe_weights_.up_proj.fp16_data(),
          moe_weights_.down_proj.fp16_data(), norm_ptr, total_tokens, hidden_size,
          config_.moe_intermediate_size, config_.num_experts, config_.num_experts_per_tok,
          config_.norm_topk_prob, stream, &workspace.moe_workspace, /*topk_weights_out=*/nullptr,
          /*topk_ids_out=*/nullptr, moe_scratch_ptr, moe_scratch_bytes);
    } else {
      const std::int64_t num_experts = config_.num_experts;
      const std::int64_t top_k = config_.num_experts_per_tok;
      const std::int64_t i_moe = config_.moe_intermediate_size;
      const std::size_t e_count = static_cast<std::size_t>(num_experts);
      const std::size_t total_assignments = checked_mul_size(
          static_cast<std::size_t>(total_tokens), static_cast<std::size_t>(top_k),
          "TransformerLayer::forward MoE total_assignments overflow");

      if (moe_weights_.has_fused_gate_up()) {
        BARYTE_CHECK(
            moe_weights_.gate_up_interleaved,
            "TransformerLayer::forward fused gate_up_proj requires gate_up_interleaved == true");
        BARYTE_CHECK(moe_weights_.gate_up_proj.out_features == 2 * i_moe &&
                         moe_weights_.gate_up_proj.in_features == hidden_size,
                     "TransformerLayer::forward gate_up_proj shape mismatch");
      }

      auto& moe_ws = workspace.moe_workspace;
      moe_ws.ensure_host_capacity(total_tokens, num_experts, top_k);

      // Phase 1: Router GEMM -> Top-k softmax -> D2H -> sync (scoped so Phase 2 aliases Phase 1)
      {
        WorkspaceArena::Scope route_scope(workspace.arena);
        const std::size_t router_elems = checked_mul_size(
            static_cast<std::size_t>(total_tokens), e_count,
            "TransformerLayer::forward MoE router_logits elements overflow");
        __half* d_router_logits = workspace.arena.alloc<__half>(router_elems);
        float* d_topk_weights = workspace.arena.alloc<float>(total_assignments);
        std::int32_t* d_topk_ids = workspace.arena.alloc<std::int32_t>(total_assignments);

        dispatch_linear(moe_weights_.router.view(), norm_ptr, d_router_logits, total_tokens,
                        cublas_handle, workspace.arena, stream);

        kernels::launch_ref_topk_softmax_f16(d_router_logits, d_topk_weights, d_topk_ids,
                                             total_tokens, num_experts, top_k,
                                             moe_weights_.norm_topk_prob, stream);

        BARYTE_CUDA_CHECK(cudaMemcpyAsync(moe_ws.host_topk_ids.data(), d_topk_ids,
                                          total_assignments * sizeof(std::int32_t),
                                          cudaMemcpyDeviceToHost, stream));
        BARYTE_CUDA_CHECK(cudaMemcpyAsync(moe_ws.host_topk_weights.data(), d_topk_weights,
                                          total_assignments * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream));
        BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
      }

      // Build deterministic CSR expert buckets in (expert_id, token_id) order
      std::fill_n(moe_ws.host_expert_counts.begin(), e_count, 0);
      for (std::size_t i = 0; i < total_assignments; ++i) {
        const std::int32_t expert_id = moe_ws.host_topk_ids[i];
        BARYTE_CHECK(expert_id >= 0 && static_cast<std::int64_t>(expert_id) < num_experts,
                     "TransformerLayer::forward MoE topk_ids contains out-of-range expert index");
        moe_ws.host_expert_counts[static_cast<std::size_t>(expert_id)] += 1;
      }

      moe_ws.host_expert_offsets[0] = 0;
      for (std::size_t e = 0; e < e_count; ++e) {
        moe_ws.host_expert_offsets[e + 1u] =
            moe_ws.host_expert_offsets[e] + moe_ws.host_expert_counts[e];
      }

      std::fill_n(moe_ws.host_expert_counts.begin(), e_count, 0);
      for (std::int64_t t = 0; t < total_tokens; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
        for (std::int64_t k = 0; k < top_k; ++k) {
          const std::size_t idx = base + static_cast<std::size_t>(k);
          const std::size_t e = static_cast<std::size_t>(moe_ws.host_topk_ids[idx]);
          const std::size_t dst_pos = static_cast<std::size_t>(moe_ws.host_expert_offsets[e] +
                                                               moe_ws.host_expert_counts[e]);
          moe_ws.host_expert_counts[e] += 1;
          moe_ws.host_grouped_token_ids[dst_pos] = static_cast<std::int32_t>(t);
          moe_ws.host_grouped_weights[dst_pos] = moe_ws.host_topk_weights[idx];
        }
      }

      // Phase 2: Per-expert mixed-precision execution loop
      {
        WorkspaceArena::Scope exec_scope(workspace.arena);
        std::int32_t* d_grouped_ids = workspace.arena.alloc<std::int32_t>(total_assignments);
        float* d_grouped_w = workspace.arena.alloc<float>(total_assignments);
        float* d_accum_f32 =
            workspace.arena.alloc<float>(static_cast<std::size_t>(hidden_elems));
        __half* d_expert_io =
            workspace.arena.alloc<__half>(static_cast<std::size_t>(hidden_elems));

        BARYTE_CUDA_CHECK(cudaMemcpyAsync(d_grouped_ids, moe_ws.host_grouped_token_ids.data(),
                                          total_assignments * sizeof(std::int32_t),
                                          cudaMemcpyHostToDevice, stream));
        BARYTE_CUDA_CHECK(cudaMemcpyAsync(d_grouped_w, moe_ws.host_grouped_weights.data(),
                                          total_assignments * sizeof(float),
                                          cudaMemcpyHostToDevice, stream));
        BARYTE_CUDA_CHECK(cudaMemsetAsync(d_accum_f32, 0,
                                          static_cast<std::size_t>(hidden_elems) * sizeof(float),
                                          stream));

        const std::size_t moe_inter_elems = checked_mul_size(
            static_cast<std::size_t>(total_tokens), static_cast<std::size_t>(i_moe),
            "TransformerLayer::forward MoE intermediate elements overflow");

        if (moe_weights_.has_fused_gate_up()) {
          const std::size_t moe_gate_up_elems = checked_mul_size(
              moe_inter_elems, 2u, "TransformerLayer::forward MoE gate_up elements overflow");
          __half* d_expert_gate_up = workspace.arena.alloc<__half>(moe_gate_up_elems);
          __half* d_expert_act = workspace.arena.alloc<__half>(moe_inter_elems);

          for (int e = 0; e < config_.num_experts; ++e) {
            const std::int64_t count = moe_ws.host_expert_counts[static_cast<std::size_t>(e)];
            if (count == 0) {
              continue;
            }
            BARYTE_CHECK(count <= total_tokens,
                         "TransformerLayer::forward MoE expert bucket count exceeds total_tokens");
            const std::int64_t start = moe_ws.host_expert_offsets[static_cast<std::size_t>(e)];
            const std::int32_t* expert_token_ids = d_grouped_ids + start;
            const float* expert_weights = d_grouped_w + start;

            kernels::launch_ref_moe_gather_f16(norm_ptr, expert_token_ids, d_expert_io, count,
                                               hidden_size, stream);
            dispatch_linear(moe_weights_.gate_up_proj.expert_view(e), d_expert_io,
                            d_expert_gate_up, count, cublas_handle, workspace.arena, stream);
            kernels::launch_swiglu_interleaved_f16(d_expert_gate_up, d_expert_act, count, i_moe,
                                                   stream);
            dispatch_linear(moe_weights_.down_proj.expert_view(e), d_expert_act, d_expert_io,
                            count, cublas_handle, workspace.arena, stream);
            kernels::launch_ref_moe_scatter_add_f16_to_f32(d_expert_io, expert_token_ids,
                                                           expert_weights, d_accum_f32, count,
                                                           hidden_size, stream);
          }
        } else {
          __half* d_expert_gate = workspace.arena.alloc<__half>(moe_inter_elems);
          __half* d_expert_up = workspace.arena.alloc<__half>(moe_inter_elems);

          for (int e = 0; e < config_.num_experts; ++e) {
            const std::int64_t count = moe_ws.host_expert_counts[static_cast<std::size_t>(e)];
            if (count == 0) {
              continue;
            }
            BARYTE_CHECK(count <= total_tokens,
                         "TransformerLayer::forward MoE expert bucket count exceeds total_tokens");
            const std::int64_t start = moe_ws.host_expert_offsets[static_cast<std::size_t>(e)];
            const std::int32_t* expert_token_ids = d_grouped_ids + start;
            const float* expert_weights = d_grouped_w + start;

            kernels::launch_ref_moe_gather_f16(norm_ptr, expert_token_ids, d_expert_io, count,
                                               hidden_size, stream);
            dispatch_linear(moe_weights_.gate_proj.expert_view(e), d_expert_io, d_expert_gate,
                            count, cublas_handle, workspace.arena, stream);
            dispatch_linear(moe_weights_.up_proj.expert_view(e), d_expert_io, d_expert_up, count,
                            cublas_handle, workspace.arena, stream);
            kernels::launch_swiglu_f16(d_expert_gate, d_expert_up, d_expert_gate, count * i_moe,
                                       stream);
            dispatch_linear(moe_weights_.down_proj.expert_view(e), d_expert_gate, d_expert_io,
                            count, cublas_handle, workspace.arena, stream);
            kernels::launch_ref_moe_scatter_add_f16_to_f32(d_expert_io, expert_token_ids,
                                                           expert_weights, d_accum_f32, count,
                                                           hidden_size, stream);
          }
        }

        kernels::launch_cast_f32_to_f16(d_accum_f32, norm_ptr, hidden_elems, stream);
      }
    }

    if (telemetry != nullptr) {
      const std::size_t e_count = static_cast<std::size_t>(config_.num_experts);
      if (telemetry->expert_counts.size() != e_count) {
        telemetry->expert_counts.assign(e_count, 0);
      }
      for (std::size_t e = 0; e < e_count; ++e) {
        telemetry->expert_counts[e] +=
            static_cast<std::uint64_t>(workspace.moe_workspace.host_expert_counts[e]);
      }
      telemetry->routed_tokens += static_cast<std::uint64_t>(total_tokens);
    }
  } else {
    const std::int64_t inter_size = config_.intermediate_size;
    const std::int64_t inter_elems = checked_mul_i64(
        total_tokens, inter_size, "Integer overflow in total_tokens * intermediate_size");
    const std::size_t inter_bytes =
        checked_mul_size(static_cast<std::size_t>(inter_elems), sizeof(__half),
                         "Integer overflow in dense MLP intermediate bytes");

    __half* gate_ptr = static_cast<__half*>(workspace.arena.alloc_bytes(inter_bytes));
    __half* up_ptr = static_cast<__half*>(workspace.arena.alloc_bytes(inter_bytes));

    dispatch_linear(dense_mlp_weights_.gate_proj.view(), norm_ptr, gate_ptr, total_tokens,
                    cublas_handle, workspace.arena, stream);
    dispatch_linear(dense_mlp_weights_.up_proj.view(), norm_ptr, up_ptr, total_tokens,
                    cublas_handle, workspace.arena, stream);
    kernels::launch_swiglu_f16(gate_ptr, up_ptr, gate_ptr, inter_elems, stream);
    dispatch_linear(dense_mlp_weights_.down_proj.view(), gate_ptr, norm_ptr, total_tokens,
                    cublas_handle, workspace.arena, stream);
  }
}

bool TransformerLayer::uses_fused_moe() const noexcept {
  return is_moe_ && moe_weights_.gate_up_interleaved && moe_weights_.gate_up_proj.is_w4a16() &&
         moe_weights_.down_proj.is_w4a16() && !moe_weights_.router.empty() &&
         moe_weights_.router.is_fp16() && moe_weights_.top_k == 8 &&
         (moe_weights_.num_experts == 64 || moe_weights_.num_experts == 128);
}

void TransformerLayer::plan_paged_scratch(ArenaPlan& plan, std::int64_t max_tokens,
                                          int table_stride) const {
  BARYTE_CHECK(!input_layernorm_weight_.empty(),
               "TransformerLayer::plan_paged_scratch called on empty or moved-from layer");
  BARYTE_CHECK(max_tokens > 0 && max_tokens <= (std::numeric_limits<int>::max)() &&
                   table_stride > 0,
               "TransformerLayer::plan_paged_scratch requires positive int32 dimensions");
  const std::int64_t hidden = config_.hidden_size;
  const auto row_bytes = [&](std::int64_t width) {
    return checked_mul_size(static_cast<std::size_t>(max_tokens),
                            static_cast<std::size_t>(width) * sizeof(__half),
                            "Integer overflow in paged workspace bytes");
  };

  ArenaPlan::Scope layer_scope(plan);
  plan.alloc_bytes(row_bytes((std::max)(hidden, attn_weights_.q_dim)));
  {
    ArenaPlan::Scope attn_scope(plan);
    plan.alloc_bytes(row_bytes(attn_weights_.qkv_dim()));
    std::size_t scratch = kernels::paged_attention_max_workspace_bytes(
        static_cast<int>(max_tokens), config_.num_attention_heads, config_.num_key_value_heads,
        table_stride);
    if (attn_weights_.qkv_proj.is_w4a16()) {
      scratch = (std::max)(
          scratch, max_w4a16_splitk_bytes_up_to(max_tokens, attn_weights_.qkv_dim(), hidden));
    }
    if (attn_weights_.o_proj.is_w4a16()) {
      scratch =
          (std::max)(scratch, max_w4a16_splitk_bytes_up_to(max_tokens, hidden, attn_weights_.q_dim));
    }
    plan.alloc_bytes(scratch);
  }
  if (uses_fused_moe()) {
    ArenaPlan::Scope moe_scope(plan);
    plan.alloc_bytes(row_bytes(hidden));
    plan.alloc_bytes(kernels::moe_w4a16_forward_workspace_bytes(
        max_tokens, config_.num_experts, hidden, config_.moe_intermediate_size, kMoeReduce));
  } else {
    TransformerLayerWorkspace::plan_mlp_scratch(
        plan, config_, max_tokens, is_moe(), !is_moe(),
        has_w4a16_weights() || moe_weights_.has_fused_gate_up());
  }
}

void TransformerLayer::reserve_paged(const PagedKVPool& pool,
                                     TransformerLayerWorkspace& workspace) const {
  ArenaPlan plan;
  plan_paged_scratch(plan, pool.max_tokens(), pool.max_blocks_per_seq());
  workspace.arena.reserve(plan.peak_bytes());
}

void TransformerLayer::forward_paged(const __half* hidden_in, __half* hidden_out,
                                     const ForwardBatch& batch, AttentionContext& attn_ctx,
                                     cublasHandle_t cublas_handle,
                                     TransformerLayerWorkspace& workspace, cudaStream_t stream,
                                     LayerTelemetry* telemetry) const {
  BARYTE_CHECK(batch.is_ragged && attn_ctx.paged_kv != nullptr,
               "TransformerLayer::forward paged KV requires a pool and a ragged ForwardBatch");
  PagedKVPool& pool = *attn_ctx.paged_kv;
  BARYTE_CHECK(attn_ctx.kv_dtype == pool.format().dtype &&
                   pool.kv_heads() == config_.num_key_value_heads && layer_idx_ < pool.layers() &&
                   config_.head_dim == kernels::PagedKVLayerF16::kHeadDim,
               "TransformerLayer::forward paged KV pool does not match the layer");
  BARYTE_CHECK(batch.total_tokens == pool.tokens() && batch.num_seqs == pool.rows() &&
                   batch.total_tokens >= batch.num_seqs && batch.num_seqs > 0,
               "TransformerLayer::forward batch does not match the last paged KV upload");
  BARYTE_CHECK(attn_ctx.rope_tables.rotary_dim == config_.head_dim &&
                   batch.max_kv_len <= attn_ctx.rope_tables.max_seq_len,
               "TransformerLayer::forward paged KV requires RoPE tables covering every position");
  BARYTE_CHECK(cublas_handle != nullptr && hidden_in != nullptr && hidden_out != nullptr,
               "TransformerLayer::forward requires non-null buffers and cublas_handle");

  const std::int64_t tokens = batch.total_tokens;
  const int tokens_i = static_cast<int>(tokens);
  const int rows = static_cast<int>(batch.num_seqs);
  const int q_heads = config_.num_attention_heads;
  const std::int64_t hidden = config_.hidden_size;
  const std::int64_t q_dim = attn_weights_.q_dim;
  const std::int64_t qkv_dim = attn_weights_.qkv_dim();
  const float eps = config_.rms_norm_eps;
  WorkspaceArena& arena = workspace.arena;
  const auto alloc_rows = [&](std::int64_t width) {
    return arena.alloc<__half>(static_cast<std::size_t>(tokens * width));
  };

  // `io` holds in turn the input norm, Q, the attention projection and the MLP norm. `mid` holds
  // QKV and then the attention output. Each stage reads one and writes the other.
  WorkspaceArena::Scope layer_scope(arena);
  __half* io = alloc_rows((std::max)(hidden, q_dim));
  {
    WorkspaceArena::Scope attn_scope(arena);
    __half* mid = alloc_rows(qkv_dim);
    kernels::launch_rmsnorm_f16(hidden_in, input_layernorm_weight_.data_as<__half>(), io, tokens,
                                hidden, eps, stream);
    dispatch_linear(attn_weights_.qkv_proj.view(), io, mid, tokens, cublas_handle, arena, stream);

    const auto* q_norm = attn_weights_.q_norm_weight.data_as<__half>();
    const auto* k_norm = attn_weights_.k_norm_weight.data_as<__half>();
    if (pool.quantized()) {
      const kernels::QuantizedKV cache = pool.quantized_layer(layer_idx_);
      const kernels::QuantizedBatch kv{cache,
                                       pool.block_tables(),
                                       batch.seq_lens,
                                       batch.cu_seqlens_q,
                                       tokens_i,
                                       q_heads,
                                       rows,
                                       pool.max_blocks_per_seq(),
                                       cache.ring_pages ? pool.ring_rows() : nullptr};
      kernels::launch_quantized_scatter({kv, mid, q_norm, k_norm, batch.positions,
                                         attn_ctx.rope_tables, io, eps, config_.qk_norm_per_head},
                                        stream);
      const std::size_t bytes = kernels::quantized_attention_workspace_bytes(kv);
      WorkspaceArena::Scope scratch_scope(arena);
      kernels::launch_quantized_attention(kv, io, mid, arena.alloc_bytes(bytes), bytes, stream);
    } else {
      const kernels::PagedKVLayerF16 cache = pool.layer(layer_idx_);
      kernels::launch_qk_norm_rope_scatter_f16(
          {mid, qkv_dim, q_norm, k_norm, batch.positions, attn_ctx.rope_tables,
           pool.slot_mapping(), cache, io, tokens_i, q_heads, eps, config_.qk_norm_per_head},
          stream);
      const kernels::PagedAttentionF16 attn{io,       cache,   pool.block_tables(),
                                            batch.seq_lens, batch.cu_seqlens_q, mid,
                                            tokens_i, q_heads, rows,
                                            pool.max_blocks_per_seq()};
      const std::size_t bytes = kernels::paged_attention_workspace_bytes(attn);
      WorkspaceArena::Scope scratch_scope(arena);
      kernels::launch_paged_attention_f16(attn, arena.alloc_bytes(bytes), bytes, stream);
    }
    dispatch_linear(attn_weights_.o_proj.view(), mid, io, tokens, cublas_handle, arena, stream);
  }

  // Attention residual and the next norm in one pass (`hidden_out` may alias `hidden_in`)
  kernels::launch_residual_rmsnorm_f16(io, hidden_in,
                                       post_attention_layernorm_weight_.data_as<__half>(),
                                       hidden_out, io, tokens_i, static_cast<int>(hidden), eps,
                                       stream);
  if (telemetry != nullptr) {
    telemetry->layer_idx = layer_idx_;
    telemetry->is_moe = is_moe_;
    accumulate_activation_stats_f16(hidden_out, tokens * hidden, telemetry->post_attn_residual,
                                    workspace.telemetry_scratch, stream);
  }

  const __half* mlp_out = io;
  if (uses_fused_moe()) {
    __half* out = alloc_rows(hidden);
    {
      WorkspaceArena::Scope moe_scope(arena);
      kernels::MoeW4A16Forward moe{};
      moe.hidden_states = io;
      moe.router_weight = moe_weights_.router.view().fp16_weight();
      moe.gate_up_qweight = moe_weights_.gate_up_proj.weight.data_as<std::uint32_t>();
      moe.gate_up_scales = moe_weights_.gate_up_proj.scales.data_as<__half>();
      moe.gate_up_zeros = moe_weights_.gate_up_proj.zeros.data_as<std::uint32_t>();
      moe.down_qweight = moe_weights_.down_proj.weight.data_as<std::uint32_t>();
      moe.down_scales = moe_weights_.down_proj.scales.data_as<__half>();
      moe.down_zeros = moe_weights_.down_proj.zeros.data_as<std::uint32_t>();
      moe.out = out;
      moe.tokens = tokens;
      moe.experts = config_.num_experts;
      moe.hidden = hidden;
      moe.intermediate = config_.moe_intermediate_size;
      moe.norm_topk_prob = moe_weights_.norm_topk_prob;
      moe.mode = kMoeReduce;
      moe.workspace_bytes = kernels::moe_w4a16_forward_workspace_bytes(
          tokens, moe.experts, hidden, moe.intermediate, moe.mode);
      moe.workspace = arena.alloc_bytes(moe.workspace_bytes);
      kernels::launch_moe_w4a16_forward(moe, stream);
    }
    if (telemetry != nullptr) {
      count_routed_experts(moe_weights_, io, tokens, hidden, arena, stream, *telemetry);
    }
    mlp_out = out;
  } else {
    reference_mlp(io, tokens, cublas_handle, workspace, stream, telemetry);
  }
  kernels::launch_vector_add_f16(hidden_out, mlp_out, hidden_out, tokens * hidden, stream);
  if (telemetry != nullptr) {
    accumulate_activation_stats_f16(hidden_out, tokens * hidden, telemetry->post_mlp_output,
                                    workspace.telemetry_scratch, stream);
  }
}

void TransformerLayer::forward(const __half* hidden_in, __half* hidden_out,
                               const std::int64_t* positions, std::int64_t batch_size,
                               std::int64_t seq_len, ContiguousKVCache& kv_cache,
                               cublasHandle_t cublas_handle, TransformerLayerWorkspace& workspace,
                               cudaStream_t stream, LayerTelemetry* telemetry) const {
  const ForwardBatch batch = ForwardBatch::contiguous(batch_size, seq_len, positions);
  AttentionContext attn_ctx = AttentionContext::from_contiguous_kv(kv_cache);
  forward(hidden_in, hidden_out, batch, attn_ctx, cublas_handle, workspace, stream, telemetry);
}

}  // namespace baryte
