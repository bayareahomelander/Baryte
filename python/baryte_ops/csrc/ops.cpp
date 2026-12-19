#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "kernels/attention/paged_attention.h"
#include "kernels/attention/ref_attention.h"
#include "kernels/elementwise/embedding.h"
#include "kernels/elementwise/fused_norm.h"
#include "kernels/elementwise/qk_norm.h"
#include "kernels/elementwise/rmsnorm.h"
#include "kernels/elementwise/rope.h"
#include "kernels/elementwise/swiglu.h"
#include "kernels/elementwise/vector_add.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/moe/align_plan.h"
#include "kernels/moe/down_scatter.h"
#include "kernels/moe/gate_up_swiglu.h"
#include "kernels/moe/moe_forward.h"
#include "kernels/moe/ref_moe.h"
#include "kernels/moe/router_topk.h"
#include "kernels/w4a16/w4a16_gemm.h"
#include "kernels/w4a16/w4a16_gemv.h"
#include "kernels/w4a16/w4a16_layout.h"
#include "kernels/w4a16/w4a16_ref.h"

namespace baryte_ops {

namespace {

inline const __half* half_ptr(const at::Tensor& t) {
  return reinterpret_cast<const __half*>(t.data_ptr<at::Half>());
}

inline __half* half_ptr_mut(at::Tensor& t) {
  return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
}

}  // namespace

at::Tensor vector_add_cuda(const at::Tensor& a, const at::Tensor& b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "baryte::vector_add requires CUDA tensors");
  TORCH_CHECK(a.device() == b.device(),
              "baryte::vector_add tensors must be on the same CUDA device");
  TORCH_CHECK(a.sizes() == b.sizes(), "baryte::vector_add input shapes must match");
  TORCH_CHECK(a.scalar_type() == b.scalar_type(),
              "baryte::vector_add input dtypes must match");
  TORCH_CHECK(a.scalar_type() == at::kFloat || a.scalar_type() == at::kHalf,
              "baryte::vector_add supports float32 and float16 only");

  const c10::cuda::CUDAGuard device_guard(a.device());
  const at::Tensor a_c = a.contiguous();
  const at::Tensor b_c = b.contiguous();
  at::Tensor out = at::empty_like(a_c);

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.device().index()).stream();
  const std::int64_t numel = a_c.numel();

  if (a_c.scalar_type() == at::kFloat) {
    baryte::kernels::launch_vector_add_f32(a_c.data_ptr<float>(), b_c.data_ptr<float>(),
                                           out.data_ptr<float>(), numel, stream);
  } else {
    baryte::kernels::launch_vector_add_f16(half_ptr(a_c), half_ptr(b_c),
                                           half_ptr_mut(out), numel, stream);
  }

  return out;
}

at::Tensor rmsnorm_cuda(const at::Tensor& x, const at::Tensor& weight, double eps) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "baryte::rmsnorm requires CUDA tensors");
  TORCH_CHECK(x.device() == weight.device(),
              "baryte::rmsnorm tensors must be on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf,
              "baryte::rmsnorm requires float16 tensors");
  TORCH_CHECK(x.dim() >= 1, "baryte::rmsnorm requires x.dim() >= 1");
  TORCH_CHECK(weight.dim() == 1, "baryte::rmsnorm requires 1D weight");
  TORCH_CHECK(x.size(-1) > 0, "baryte::rmsnorm requires hidden_size > 0");
  TORCH_CHECK(x.size(-1) == weight.size(0),
              "baryte::rmsnorm x.size(-1) must match weight.size(0)");
  TORCH_CHECK(eps >= 0.0, "baryte::rmsnorm requires eps >= 0");

  const c10::cuda::CUDAGuard device_guard(x.device());
  const at::Tensor x_c = x.contiguous();
  const at::Tensor w_c = weight.contiguous();
  at::Tensor out = at::empty(x_c.sizes(), x_c.options());

  const std::int64_t hidden_size = x_c.size(-1);
  const std::int64_t num_rows = x_c.numel() / hidden_size;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();

  baryte::kernels::launch_rmsnorm_f16(half_ptr(x_c), half_ptr(w_c), half_ptr_mut(out),
                                      num_rows, hidden_size, static_cast<float>(eps), stream);
  return out;
}

std::tuple<at::Tensor, at::Tensor> residual_rmsnorm_cuda(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight, double eps) {
  for (const auto* t : {&x, &residual, &weight}) {
    TORCH_CHECK(t->is_cuda() && t->device() == x.device() && t->scalar_type() == at::kHalf &&
                    t->is_contiguous(),
                "residual_rmsnorm requires contiguous FP16 tensors on one CUDA device");
  }
  TORCH_CHECK(x.dim() >= 1 && x.sizes() == residual.sizes() && weight.dim() == 1 &&
                  x.size(-1) == weight.numel() && weight.numel() > 0 && weight.numel() <= 4096 &&
                  x.numel() / weight.numel() <= INT_MAX,
              "Invalid residual_rmsnorm shape");
  const c10::cuda::CUDAGuard guard(x.device());
  auto sum = at::empty(x.sizes(), x.options());
  auto out = at::empty(x.sizes(), x.options());
  baryte::kernels::launch_residual_rmsnorm_f16(
      half_ptr(x), half_ptr(residual), half_ptr(weight), half_ptr_mut(sum), half_ptr_mut(out),
      static_cast<int>(x.numel() / weight.numel()), static_cast<int>(weight.numel()),
      static_cast<float>(eps), at::cuda::getCurrentCUDAStream().stream());
  return {sum, out};
}

at::Tensor qk_norm_rope_scatter_cuda(
    const at::Tensor& qkv, const at::Tensor& qw, const at::Tensor& kw,
    const at::Tensor& positions, const at::Tensor& cos, const at::Tensor& sin,
    const at::Tensor& slots, at::Tensor& cache, double eps, bool per_head) {
  using Layer = baryte::kernels::PagedKVLayerF16;
  constexpr int d = Layer::kHeadDim;
  for (const auto* t : {&qkv, &qw, &kw, &positions, &cos, &sin, &slots}) {
    TORCH_CHECK(t->is_cuda() && t->device() == cache.device() &&
                    (t == &qkv || t->is_contiguous()) && !cache.is_alias_of(*t),
                "Expected CUDA inputs on the cache device, contiguous metadata and separate cache");
  }
  TORCH_CHECK(qkv.scalar_type() == at::kHalf && qw.scalar_type() == at::kHalf &&
                  kw.scalar_type() == at::kHalf && cache.scalar_type() == at::kHalf &&
                  positions.scalar_type() == at::kLong && slots.scalar_type() == at::kInt &&
                  cos.scalar_type() == at::kFloat && sin.scalar_type() == at::kFloat,
              "Expected FP16 data, int64 positions, int32 slots and FP32 RoPE tables");
  TORCH_CHECK(cache.is_contiguous() && cache.dim() == 5 && cache.size(0) == 2 &&
                  cache.size(1) > 0 && cache.size(1) <= INT_MAX / Layer::kBlockSize + 1 &&
                  cache.size(2) == Layer::kBlockSize && cache.size(3) > 0 &&
                  cache.size(3) <= 32767 && cache.size(4) == d,
              "Expected cache [2, blocks, 16, kv_heads, 128]");
  TORCH_CHECK(qkv.dim() == 3 && qkv.size(2) == d && qkv.stride(2) == 1 &&
                  qkv.stride(1) == d && qkv.size(0) <= INT_MAX,
              "Expected packed QKV [tokens, q_heads + 2 * kv_heads, 128]");
  const auto tokens = qkv.size(0);
  const auto kv = cache.size(3);
  const auto q = qkv.size(1) - 2 * kv;
  TORCH_CHECK(q > 0 && q <= 32767 && qw.dim() == 1 && kw.dim() == 1 &&
                  qw.numel() == (per_head ? d : q * d) && kw.numel() == (per_head ? d : kv * d) &&
                  positions.dim() == 1 && positions.numel() == tokens && slots.dim() == 1 &&
                  slots.numel() == tokens && cos.dim() == 2 && cos.sizes() == sin.sizes() &&
                  cos.size(1) == d / 2,
              "Invalid QK weights, positions, slots or RoPE table shape");
  const c10::cuda::CUDAGuard guard(qkv.device());
  auto out = at::empty({tokens, q, d}, qkv.options());
  auto* keys = half_ptr_mut(cache);
  baryte::kernels::launch_qk_norm_rope_scatter_f16(
      {half_ptr(qkv), qkv.stride(0), half_ptr(qw), half_ptr(kw), positions.data_ptr<std::int64_t>(),
       {cos.data_ptr<float>(), sin.data_ptr<float>(), cos.size(0), d},
       slots.data_ptr<std::int32_t>(),
       {keys, keys + cache.numel() / 2, static_cast<int>(cache.size(1)), static_cast<int>(kv)},
       half_ptr_mut(out), static_cast<int>(tokens), static_cast<int>(q), static_cast<float>(eps),
       per_head},
      at::cuda::getCurrentCUDAStream().stream());
  return out;
}

std::tuple<at::Tensor, at::Tensor> qk_norm_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& q_weight,
    const at::Tensor& k_weight, std::int64_t num_q_heads, std::int64_t num_kv_heads,
    std::int64_t head_dim, double eps, bool per_head) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && q_weight.is_cuda() && k_weight.is_cuda(),
              "baryte::qk_norm requires CUDA tensors");
  TORCH_CHECK(q.device() == k.device() && q.device() == q_weight.device() &&
                  q.device() == k_weight.device(),
              "baryte::qk_norm tensors must be on the same CUDA device");
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                  q_weight.scalar_type() == at::kHalf && k_weight.scalar_type() == at::kHalf,
              "baryte::qk_norm requires float16 tensors");
  TORCH_CHECK(num_q_heads > 0 && num_kv_heads > 0 && head_dim > 0,
              "baryte::qk_norm requires positive num_q_heads, num_kv_heads, and head_dim");
  TORCH_CHECK(eps >= 0.0, "baryte::qk_norm requires eps >= 0");
  TORCH_CHECK(q.dim() == 2 || q.dim() == 3, "baryte::qk_norm requires q to be 2D or 3D");
  TORCH_CHECK(k.dim() == 2 || k.dim() == 3, "baryte::qk_norm requires k to be 2D or 3D");

  const std::int64_t num_tokens = q.size(0);
  TORCH_CHECK(k.size(0) == num_tokens, "baryte::qk_norm q and k token count must match");

  if (q.dim() == 2) {
    TORCH_CHECK(q.size(1) == num_q_heads * head_dim,
                "baryte::qk_norm 2D q shape must be [T, num_q_heads * head_dim]");
  } else {
    TORCH_CHECK(q.size(1) == num_q_heads && q.size(2) == head_dim,
                "baryte::qk_norm 3D q shape must be [T, num_q_heads, head_dim]");
  }

  if (k.dim() == 2) {
    TORCH_CHECK(k.size(1) == num_kv_heads * head_dim,
                "baryte::qk_norm 2D k shape must be [T, num_kv_heads * head_dim]");
  } else {
    TORCH_CHECK(k.size(1) == num_kv_heads && k.size(2) == head_dim,
                "baryte::qk_norm 3D k shape must be [T, num_kv_heads, head_dim]");
  }

  TORCH_CHECK(q_weight.dim() == 1 && k_weight.dim() == 1,
              "baryte::qk_norm requires 1D q_weight and k_weight");
  const std::int64_t expected_q_w = per_head ? head_dim : (num_q_heads * head_dim);
  const std::int64_t expected_k_w = per_head ? head_dim : (num_kv_heads * head_dim);
  TORCH_CHECK(q_weight.size(0) == expected_q_w,
              "baryte::qk_norm q_weight length mismatch");
  TORCH_CHECK(k_weight.size(0) == expected_k_w,
              "baryte::qk_norm k_weight length mismatch");

  const c10::cuda::CUDAGuard device_guard(q.device());
  const at::Tensor q_c = q.contiguous();
  const at::Tensor k_c = k.contiguous();
  const at::Tensor qw_c = q_weight.contiguous();
  const at::Tensor kw_c = k_weight.contiguous();

  at::Tensor q_out = at::empty(q_c.sizes(), q_c.options());
  at::Tensor k_out = at::empty(k_c.sizes(), k_c.options());

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();
  baryte::kernels::launch_qk_norm_f16(half_ptr(q_c), half_ptr(k_c), half_ptr(qw_c),
                                      half_ptr(kw_c), half_ptr_mut(q_out), half_ptr_mut(k_out),
                                      num_tokens, num_q_heads, num_kv_heads, head_dim,
                                      static_cast<float>(eps), per_head, stream);

  return std::make_tuple(q_out, k_out);
}

std::tuple<at::Tensor, at::Tensor> rope_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& positions,
    std::int64_t rotary_dim, double rope_theta) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && positions.is_cuda(),
              "baryte::rope requires CUDA tensors");
  TORCH_CHECK(q.device() == k.device() && q.device() == positions.device(),
              "baryte::rope tensors must be on the same CUDA device");
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf,
              "baryte::rope requires float16 q and k tensors");
  TORCH_CHECK(positions.scalar_type() == at::kLong,
              "baryte::rope requires int64 positions tensor");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3,
              "baryte::rope requires 3D q and k tensors [T, H, D]");
  TORCH_CHECK(positions.dim() == 1, "baryte::rope requires 1D positions tensor [T]");

  const std::int64_t num_tokens = q.size(0);
  const std::int64_t num_q_heads = q.size(1);
  const std::int64_t num_kv_heads = k.size(1);
  const std::int64_t head_dim = q.size(2);

  TORCH_CHECK(k.size(0) == num_tokens && positions.size(0) == num_tokens,
              "baryte::rope q, k, and positions token counts must match");
  TORCH_CHECK(k.size(2) == head_dim, "baryte::rope q and k head_dim must match");
  TORCH_CHECK(num_q_heads > 0 && num_kv_heads >= 0 && head_dim > 0,
              "baryte::rope requires num_q_heads > 0, num_kv_heads >= 0, and head_dim > 0");
  TORCH_CHECK(rotary_dim > 0 && (rotary_dim % 2) == 0 && rotary_dim <= head_dim,
              "baryte::rope requires even rotary_dim in (0, head_dim]");
  TORCH_CHECK(rope_theta > 0.0, "baryte::rope requires rope_theta > 0.0");

  const c10::cuda::CUDAGuard device_guard(q.device());
  const at::Tensor q_c = q.contiguous();
  const at::Tensor k_c = k.contiguous();
  const at::Tensor pos_c = positions.contiguous();

  at::Tensor q_out = at::empty(q_c.sizes(), q_c.options());
  at::Tensor k_out = at::empty(k_c.sizes(), k_c.options());

  const __half* k_in_ptr = num_kv_heads > 0 ? half_ptr(k_c) : nullptr;
  __half* k_out_ptr = num_kv_heads > 0 ? half_ptr_mut(k_out) : nullptr;

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();
  baryte::kernels::launch_rope_f16(half_ptr(q_c), k_in_ptr, pos_c.data_ptr<std::int64_t>(),
                                   half_ptr_mut(q_out), k_out_ptr, num_tokens, num_q_heads,
                                   num_kv_heads, head_dim, rotary_dim, rope_theta, stream);

  return std::make_tuple(q_out, k_out);
}

void build_rope_tables_cuda(at::Tensor& cos_table, at::Tensor& sin_table, double rope_theta) {
  TORCH_CHECK(cos_table.is_cuda() && sin_table.is_cuda(),
              "baryte::build_rope_tables requires CUDA tensors");
  TORCH_CHECK(cos_table.device() == sin_table.device(),
              "baryte::build_rope_tables tensors must be on the same CUDA device");
  TORCH_CHECK(cos_table.scalar_type() == at::kFloat && sin_table.scalar_type() == at::kFloat,
              "baryte::build_rope_tables requires float32 tensors");
  TORCH_CHECK(cos_table.is_contiguous() && sin_table.is_contiguous(),
              "baryte::build_rope_tables requires contiguous cos_table and sin_table");
  TORCH_CHECK(cos_table.dim() == 2 && sin_table.dim() == 2,
              "baryte::build_rope_tables requires 2D tables [max_seq_len, rotary_dim / 2]");
  TORCH_CHECK(cos_table.sizes() == sin_table.sizes(),
              "baryte::build_rope_tables cos_table and sin_table shapes must match");

  const std::int64_t max_seq_len = cos_table.size(0);
  const std::int64_t half_dim = cos_table.size(1);
  TORCH_CHECK(half_dim > 0, "baryte::build_rope_tables requires rotary_dim / 2 > 0");
  TORCH_CHECK(std::isfinite(rope_theta) && rope_theta > 0.0,
              "baryte::build_rope_tables requires finite rope_theta > 0.0");

  const c10::cuda::CUDAGuard device_guard(cos_table.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(cos_table.device().index()).stream();
  baryte::kernels::launch_build_rope_tables_f32(cos_table.data_ptr<float>(),
                                                sin_table.data_ptr<float>(), max_seq_len,
                                                half_dim * 2, rope_theta, stream);
}

std::tuple<at::Tensor, at::Tensor> rope_with_tables_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& positions,
    const at::Tensor& cos_table, const at::Tensor& sin_table) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && positions.is_cuda() && cos_table.is_cuda() &&
                  sin_table.is_cuda(),
              "baryte::rope_with_tables requires CUDA tensors");
  TORCH_CHECK(q.device() == k.device() && q.device() == positions.device() &&
                  q.device() == cos_table.device() && q.device() == sin_table.device(),
              "baryte::rope_with_tables tensors must be on the same CUDA device");
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf,
              "baryte::rope_with_tables requires float16 q and k tensors");
  TORCH_CHECK(positions.scalar_type() == at::kLong,
              "baryte::rope_with_tables requires int64 positions tensor");
  TORCH_CHECK(cos_table.scalar_type() == at::kFloat && sin_table.scalar_type() == at::kFloat,
              "baryte::rope_with_tables requires float32 cos_table and sin_table");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3,
              "baryte::rope_with_tables requires 3D q and k tensors [T, H, D]");
  TORCH_CHECK(positions.dim() == 1, "baryte::rope_with_tables requires 1D positions tensor [T]");
  TORCH_CHECK(cos_table.dim() == 2 && sin_table.dim() == 2 && cos_table.sizes() == sin_table.sizes(),
              "baryte::rope_with_tables requires matching 2D tables [max_seq_len, rotary_dim / 2]");

  const std::int64_t num_tokens = q.size(0);
  const std::int64_t num_q_heads = q.size(1);
  const std::int64_t num_kv_heads = k.size(1);
  const std::int64_t head_dim = q.size(2);
  const std::int64_t max_seq_len = cos_table.size(0);
  const std::int64_t rotary_dim = cos_table.size(1) * 2;

  TORCH_CHECK(k.size(0) == num_tokens && positions.size(0) == num_tokens,
              "baryte::rope_with_tables q, k, and positions token counts must match");
  TORCH_CHECK(k.size(2) == head_dim, "baryte::rope_with_tables q and k head_dim must match");
  TORCH_CHECK(num_q_heads > 0 && num_kv_heads >= 0 && head_dim > 0,
              "baryte::rope_with_tables requires num_q_heads > 0, num_kv_heads >= 0, and head_dim > 0");
  TORCH_CHECK(rotary_dim > 0 && rotary_dim <= head_dim,
              "baryte::rope_with_tables requires 0 < rotary_dim <= head_dim");
  if (num_tokens > 0) {
    TORCH_CHECK(max_seq_len > 0,
                "baryte::rope_with_tables requires max_seq_len > 0 for non-empty input");
  }

  const c10::cuda::CUDAGuard device_guard(q.device());
  const at::Tensor q_c = q.contiguous();
  const at::Tensor k_c = k.contiguous();
  const at::Tensor pos_c = positions.contiguous();
  const at::Tensor cos_c = cos_table.contiguous();
  const at::Tensor sin_c = sin_table.contiguous();

  at::Tensor q_out = at::empty(q_c.sizes(), q_c.options());
  at::Tensor k_out = at::empty(k_c.sizes(), k_c.options());

  const __half* k_in_ptr = num_kv_heads > 0 ? half_ptr(k_c) : nullptr;
  __half* k_out_ptr = num_kv_heads > 0 ? half_ptr_mut(k_out) : nullptr;

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();
  baryte::kernels::launch_rope_with_tables_f16(
      half_ptr(q_c), k_in_ptr, pos_c.data_ptr<std::int64_t>(), cos_c.data_ptr<float>(),
      sin_c.data_ptr<float>(), max_seq_len, half_ptr_mut(q_out), k_out_ptr, num_tokens,
      num_q_heads, num_kv_heads, head_dim, rotary_dim, stream);

  return std::make_tuple(q_out, k_out);
}

at::Tensor swiglu_cuda(const at::Tensor& gate, const at::Tensor& up) {
  TORCH_CHECK(gate.is_cuda() && up.is_cuda(), "baryte::swiglu requires CUDA tensors");
  TORCH_CHECK(gate.device() == up.device(),
              "baryte::swiglu tensors must be on the same CUDA device");
  TORCH_CHECK(gate.scalar_type() == at::kHalf && up.scalar_type() == at::kHalf,
              "baryte::swiglu requires float16 tensors");
  TORCH_CHECK(gate.sizes() == up.sizes(), "baryte::swiglu gate and up shapes must match");

  const c10::cuda::CUDAGuard device_guard(gate.device());
  const at::Tensor gate_c = gate.contiguous();
  const at::Tensor up_c = up.contiguous();
  at::Tensor out = at::empty(gate_c.sizes(), gate_c.options());

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.device().index()).stream();
  baryte::kernels::launch_swiglu_f16(half_ptr(gate_c), half_ptr(up_c), half_ptr_mut(out),
                                     gate_c.numel(), stream);
  return out;
}

at::Tensor swiglu_fused_cuda(const at::Tensor& gate_up) {
  TORCH_CHECK(gate_up.is_cuda(), "baryte::swiglu_fused requires a CUDA tensor");
  TORCH_CHECK(gate_up.scalar_type() == at::kHalf,
              "baryte::swiglu_fused requires a float16 tensor");
  TORCH_CHECK(gate_up.dim() >= 1, "baryte::swiglu_fused requires gate_up.dim() >= 1");
  TORCH_CHECK((gate_up.size(-1) % 2) == 0,
              "baryte::swiglu_fused last dimension must be even");

  const c10::cuda::CUDAGuard device_guard(gate_up.device());
  const at::Tensor gate_up_c = gate_up.contiguous();

  std::vector<std::int64_t> out_shape(gate_up_c.sizes().begin(), gate_up_c.sizes().end());
  const std::int64_t intermediate_size = out_shape.back() / 2;
  out_shape.back() = intermediate_size;

  std::int64_t num_rows = 1;
  for (std::int64_t i = 0; i < gate_up_c.dim() - 1; ++i) {
    num_rows *= gate_up_c.size(i);
  }

  at::Tensor out = at::empty(out_shape, gate_up_c.options());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate_up.device().index()).stream();
  baryte::kernels::launch_swiglu_fused_f16(half_ptr(gate_up_c), half_ptr_mut(out),
                                           num_rows, intermediate_size, stream);
  return out;
}

at::Tensor embedding_cuda(const at::Tensor& weight, const at::Tensor& token_ids) {
  TORCH_CHECK(weight.is_cuda() && token_ids.is_cuda(),
              "baryte::embedding requires CUDA tensors");
  TORCH_CHECK(weight.device() == token_ids.device(),
              "baryte::embedding tensors must be on the same CUDA device");
  TORCH_CHECK(weight.scalar_type() == at::kHalf,
              "baryte::embedding requires float16 weight");
  TORCH_CHECK(weight.dim() == 2, "baryte::embedding requires 2D weight [V, H]");
  TORCH_CHECK(token_ids.scalar_type() == at::kLong || token_ids.scalar_type() == at::kInt,
              "baryte::embedding requires int64 or int32 token_ids");

  const c10::cuda::CUDAGuard device_guard(weight.device());
  const at::Tensor weight_c = weight.contiguous();
  const at::Tensor ids_c = token_ids.contiguous();

  const std::int64_t vocab_size = weight_c.size(0);
  const std::int64_t hidden_size = weight_c.size(1);

  std::vector<std::int64_t> out_shape(ids_c.sizes().begin(), ids_c.sizes().end());
  out_shape.push_back(hidden_size);
  at::Tensor out = at::empty(out_shape, weight_c.options());

  const std::int64_t num_tokens = ids_c.numel();
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(weight.device().index()).stream();

  if (ids_c.scalar_type() == at::kLong) {
    baryte::kernels::launch_embedding_f16(half_ptr(weight_c), ids_c.data_ptr<std::int64_t>(),
                                          half_ptr_mut(out), num_tokens, vocab_size,
                                          hidden_size, stream);
  } else {
    baryte::kernels::launch_embedding_i32_f16(half_ptr(weight_c), ids_c.data_ptr<std::int32_t>(),
                                              half_ptr_mut(out), num_tokens, vocab_size,
                                              hidden_size, stream);
  }

  return out;
}

at::Tensor linear_fp16_cuda(const at::Tensor& x, const at::Tensor& weight,
                            const std::optional<at::Tensor>& bias) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda(),
              "baryte::linear_fp16 requires CUDA tensors");
  TORCH_CHECK(x.device() == weight.device(),
              "baryte::linear_fp16 tensors must be on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf,
              "baryte::linear_fp16 requires float16 x and weight");
  TORCH_CHECK(x.dim() >= 1, "baryte::linear_fp16 requires x.dim() >= 1");
  TORCH_CHECK(weight.dim() == 2, "baryte::linear_fp16 requires 2D weight [N, K]");
  TORCH_CHECK(x.size(-1) == weight.size(1),
              "baryte::linear_fp16 x.size(-1) must match weight.size(1)");

  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda(), "baryte::linear_fp16 requires CUDA bias");
    TORCH_CHECK(bias->device() == x.device(),
                "baryte::linear_fp16 bias must be on the same CUDA device");
    TORCH_CHECK(bias->scalar_type() == at::kHalf,
                "baryte::linear_fp16 requires float16 bias");
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == weight.size(0),
                "baryte::linear_fp16 bias must be 1D with length weight.size(0)");
  }

  const c10::cuda::CUDAGuard device_guard(x.device());
  const at::Tensor x_c = x.contiguous();
  const at::Tensor w_c = weight.contiguous();
  std::optional<at::Tensor> bias_c;
  if (bias.has_value()) {
    bias_c = bias->contiguous();
  }

  const std::int64_t n = w_c.size(0);
  const std::int64_t k = w_c.size(1);

  std::vector<std::int64_t> out_shape(x_c.sizes().begin(), x_c.sizes().end());
  out_shape.back() = n;
  std::int64_t m = 1;
  for (std::int64_t i = 0; i < x_c.dim() - 1; ++i) {
    m *= x_c.size(i);
  }

  at::Tensor out = at::empty(out_shape, x_c.options());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const __half* bias_ptr = bias_c.has_value() ? half_ptr(*bias_c) : nullptr;

  baryte::kernels::launch_cublas_linear_f16(handle, half_ptr(x_c), half_ptr(w_c), bias_ptr,
                                            half_ptr_mut(out), m, n, k, stream);
  return out;
}

at::Tensor gemm_fp16_cuda(const at::Tensor& a, const at::Tensor& b, bool trans_a,
                          bool trans_b, double alpha, double beta,
                          const std::optional<at::Tensor>& c) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "baryte::gemm_fp16 requires CUDA tensors");
  TORCH_CHECK(a.device() == b.device(),
              "baryte::gemm_fp16 tensors must be on the same CUDA device");
  TORCH_CHECK(a.scalar_type() == at::kHalf && b.scalar_type() == at::kHalf,
              "baryte::gemm_fp16 requires float16 tensors");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2,
              "baryte::gemm_fp16 requires 2D tensors a and b");

  const std::int64_t m = trans_a ? a.size(1) : a.size(0);
  const std::int64_t k_a = trans_a ? a.size(0) : a.size(1);
  const std::int64_t k_b = trans_b ? b.size(1) : b.size(0);
  const std::int64_t n = trans_b ? b.size(0) : b.size(1);
  TORCH_CHECK(k_a == k_b, "baryte::gemm_fp16 inner dimensions must match");

  if (c.has_value()) {
    TORCH_CHECK(c->is_cuda(), "baryte::gemm_fp16 requires CUDA tensor c");
    TORCH_CHECK(c->device() == a.device(),
                "baryte::gemm_fp16 c must be on the same CUDA device");
    TORCH_CHECK(c->scalar_type() == at::kHalf,
                "baryte::gemm_fp16 requires float16 tensor c");
    TORCH_CHECK(c->dim() == 2 && c->size(0) == m && c->size(1) == n,
                "baryte::gemm_fp16 c shape must be [m, n]");
  } else {
    TORCH_CHECK(beta == 0.0, "baryte::gemm_fp16 requires c when beta != 0.0");
  }

  const c10::cuda::CUDAGuard device_guard(a.device());
  const at::Tensor a_c = a.contiguous();
  const at::Tensor b_c = b.contiguous();
  at::Tensor out =
      c.has_value() ? c->clone(at::MemoryFormat::Contiguous) : at::empty({m, n}, a_c.options());

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.device().index()).stream();
  const cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

  baryte::kernels::launch_cublas_gemm_f16(
      handle, half_ptr(a_c), half_ptr(b_c), half_ptr_mut(out), m, n, k_a, trans_a, trans_b,
      static_cast<float>(alpha), static_cast<float>(beta), stream);
  return out;
}

at::Tensor paged_attention_cuda(const at::Tensor& q, const at::Tensor& cache,
                                const at::Tensor& block_tables, const at::Tensor& seq_lens,
                                const std::optional<at::Tensor>& cu_seqlens_q) {
  using Layer = baryte::kernels::PagedKVLayerF16;
  for (const auto* t : {&q, &cache, &block_tables, &seq_lens}) {
    TORCH_CHECK(t->is_cuda() && t->device() == q.device() && t->is_contiguous(),
                "paged_attention requires contiguous tensors on one CUDA device");
  }
  TORCH_CHECK(q.scalar_type() == at::kHalf && q.dim() == 3 && q.size(0) > 0 &&
                  q.size(0) <= INT_MAX && q.size(1) > 0 && q.size(1) <= 32767 &&
                  q.size(2) == Layer::kHeadDim,
              "Expected FP16 q [tokens, q_heads, 128]");
  TORCH_CHECK(cache.scalar_type() == at::kHalf && cache.dim() == 5 && cache.size(0) == 2 &&
                  cache.size(1) > 0 && cache.size(1) <= INT_MAX / Layer::kBlockSize + 1 &&
                  cache.size(2) == Layer::kBlockSize && cache.size(3) > 0 &&
                  (cache.size(3) == q.size(1) || cache.size(3) * 8 == q.size(1)) &&
                  cache.size(4) == Layer::kHeadDim,
              "Expected FP16 cache [2, blocks, 16, kv_heads, 128] for MHA or 8:1 GQA");
  TORCH_CHECK(block_tables.scalar_type() == at::kInt && block_tables.dim() == 2 &&
                  block_tables.size(0) > 0 && block_tables.size(0) <= INT_MAX &&
                  block_tables.size(1) > 0 && block_tables.size(1) <= INT_MAX &&
                  seq_lens.scalar_type() == at::kInt && seq_lens.dim() == 1 &&
                  seq_lens.size(0) == block_tables.size(0),
              "Expected int32 block_tables [sequences, pages] and seq_lens [sequences]");
  if (cu_seqlens_q) {
    TORCH_CHECK(cu_seqlens_q->device() == q.device() && cu_seqlens_q->is_contiguous() &&
                    cu_seqlens_q->scalar_type() == at::kInt && cu_seqlens_q->dim() == 1 &&
                    cu_seqlens_q->size(0) == seq_lens.size(0) + 1,
                "Expected contiguous int32 cu_seqlens_q [sequences + 1] on the query device");
  } else {
    TORCH_CHECK(q.size(0) == seq_lens.size(0), "Decode requires one query per sequence");
  }
  const c10::cuda::CUDAGuard guard(q.device());
  auto out = at::empty(q.sizes(), q.options());
  auto* keys = reinterpret_cast<__half*>(cache.data_ptr<at::Half>());
  const baryte::kernels::PagedAttentionF16 args{
      half_ptr(q),
      {keys, keys + cache.numel() / 2, static_cast<int>(cache.size(1)), static_cast<int>(cache.size(3))},
      block_tables.data_ptr<std::int32_t>(), seq_lens.data_ptr<std::int32_t>(),
      cu_seqlens_q ? cu_seqlens_q->data_ptr<std::int32_t>() : nullptr, half_ptr_mut(out),
      static_cast<int>(q.size(0)), static_cast<int>(q.size(1)), static_cast<int>(seq_lens.size(0)),
      static_cast<int>(block_tables.size(1))};
  const auto bytes = baryte::kernels::paged_attention_workspace_bytes(args);
  auto tmp = at::empty({static_cast<std::int64_t>(bytes)}, q.options().dtype(at::kByte));
  baryte::kernels::launch_paged_attention_f16(args, tmp.data_ptr(), bytes,
                                              at::cuda::getCurrentCUDAStream().stream());
  return out;
}

at::Tensor ref_prefill_attention_cuda(const at::Tensor& q, const at::Tensor& k,
                                      const at::Tensor& v, std::int64_t past_len,
                                      double scale, bool causal) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(),
              "baryte::ref_prefill_attention requires CUDA tensors");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
              "baryte::ref_prefill_attention tensors must be on the same CUDA device");
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                  v.scalar_type() == at::kHalf,
              "baryte::ref_prefill_attention requires float16 tensors");
  TORCH_CHECK(q.dim() == 3 || q.dim() == 4,
              "baryte::ref_prefill_attention requires q to be 3D [T, H, D] or 4D [B, T, H, D]");
  TORCH_CHECK(k.dim() == q.dim() && v.dim() == q.dim(),
              "baryte::ref_prefill_attention q, k, and v ranks must match");
  TORCH_CHECK(k.sizes() == v.sizes(),
              "baryte::ref_prefill_attention k and v shapes must match");

  const bool batched = (q.dim() == 4);
  const std::int64_t batch_size = batched ? q.size(0) : 1;
  if (batched) {
    TORCH_CHECK(k.size(0) == batch_size,
                "baryte::ref_prefill_attention batch size mismatch between q and k/v");
  }

  const std::int64_t q_len = q.size(-3);
  const std::int64_t num_q_heads = q.size(-2);
  const std::int64_t head_dim = q.size(-1);
  const std::int64_t kv_len = k.size(-3);
  const std::int64_t num_kv_heads = k.size(-2);

  TORCH_CHECK(head_dim > 0 && k.size(-1) == head_dim,
              "baryte::ref_prefill_attention requires matching positive head_dim");
  TORCH_CHECK(num_q_heads > 0 && num_kv_heads > 0,
              "baryte::ref_prefill_attention requires positive num_q_heads and num_kv_heads");
  TORCH_CHECK((num_q_heads % num_kv_heads) == 0,
              "baryte::ref_prefill_attention num_q_heads must be divisible by num_kv_heads");
  TORCH_CHECK(past_len >= 0, "baryte::ref_prefill_attention requires past_len >= 0");
  TORCH_CHECK(std::isfinite(scale) && scale >= 0.0,
              "baryte::ref_prefill_attention requires finite scale >= 0.0");

  const c10::cuda::CUDAGuard device_guard(q.device());
  const at::Tensor q_c = q.contiguous();
  const at::Tensor k_c = k.contiguous();
  const at::Tensor v_c = v.contiguous();
  at::Tensor out = at::empty(q_c.sizes(), q_c.options());

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();
  baryte::kernels::launch_ref_prefill_attention_f16(
      half_ptr(q_c), half_ptr(k_c), half_ptr(v_c), half_ptr_mut(out), batch_size, q_len,
      kv_len, kv_len, past_len, num_q_heads, num_kv_heads, head_dim,
      static_cast<float>(scale), causal, stream);
  return out;
}

at::Tensor ref_decode_attention_cuda(const at::Tensor& q, const at::Tensor& k_cache,
                                     const at::Tensor& v_cache, std::int64_t kv_len,
                                     double scale) {
  TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(),
              "baryte::ref_decode_attention requires CUDA tensors");
  TORCH_CHECK(q.device() == k_cache.device() && q.device() == v_cache.device(),
              "baryte::ref_decode_attention tensors must be on the same CUDA device");
  TORCH_CHECK(q.scalar_type() == at::kHalf && k_cache.scalar_type() == at::kHalf &&
                  v_cache.scalar_type() == at::kHalf,
              "baryte::ref_decode_attention requires float16 tensors");
  TORCH_CHECK((q.dim() == 2 && k_cache.dim() == 3 && v_cache.dim() == 3) ||
                  (q.dim() == 3 && k_cache.dim() == 4 && v_cache.dim() == 4),
              "baryte::ref_decode_attention requires unbatched (2D q, 3D cache) or batched "
              "(3D q, 4D cache) tensors");
  TORCH_CHECK(k_cache.sizes() == v_cache.sizes(),
              "baryte::ref_decode_attention k_cache and v_cache shapes must match");

  const bool batched = (q.dim() == 3);
  const std::int64_t batch_size = batched ? q.size(0) : 1;
  if (batched) {
    TORCH_CHECK(k_cache.size(0) == batch_size,
                "baryte::ref_decode_attention batch size mismatch between q and k_cache/v_cache");
  }

  const std::int64_t num_q_heads = q.size(-2);
  const std::int64_t head_dim = q.size(-1);
  const std::int64_t kv_stride = k_cache.size(-3);
  const std::int64_t num_kv_heads = k_cache.size(-2);

  TORCH_CHECK(head_dim > 0 && k_cache.size(-1) == head_dim,
              "baryte::ref_decode_attention requires matching positive head_dim");
  TORCH_CHECK(num_q_heads > 0 && num_kv_heads > 0,
              "baryte::ref_decode_attention requires positive num_q_heads and num_kv_heads");
  TORCH_CHECK((num_q_heads % num_kv_heads) == 0,
              "baryte::ref_decode_attention num_q_heads must be divisible by num_kv_heads");
  TORCH_CHECK(std::isfinite(scale) && scale >= 0.0,
              "baryte::ref_decode_attention requires finite scale >= 0.0");

  TORCH_CHECK(kv_len == -1 || (kv_len >= 0 && kv_len <= kv_stride),
              "baryte::ref_decode_attention kv_len must be -1 or satisfy 0 <= kv_len <= kv_stride");
  const std::int64_t resolved_kv_len = (kv_len == -1) ? kv_stride : kv_len;

  const c10::cuda::CUDAGuard device_guard(q.device());
  const at::Tensor q_c = q.contiguous();
  const at::Tensor k_c = k_cache.contiguous();
  const at::Tensor v_c = v_cache.contiguous();
  at::Tensor out = at::empty(q_c.sizes(), q_c.options());

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();
  baryte::kernels::launch_ref_decode_attention_f16(
      half_ptr(q_c), half_ptr(k_c), half_ptr(v_c), half_ptr_mut(out), batch_size,
      resolved_kv_len, kv_stride, num_q_heads, num_kv_heads, head_dim,
      static_cast<float>(scale), stream);
  return out;
}

void kv_cache_append_cuda(const at::Tensor& k_new, const at::Tensor& v_new,
                          at::Tensor& k_cache, at::Tensor& v_cache,
                          std::int64_t past_len) {
  TORCH_CHECK(k_new.is_cuda() && v_new.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(),
              "baryte::kv_cache_append requires CUDA tensors");
  TORCH_CHECK(k_new.device() == v_new.device() && k_new.device() == k_cache.device() &&
                  k_new.device() == v_cache.device(),
              "baryte::kv_cache_append tensors must be on the same CUDA device");
  TORCH_CHECK(k_new.scalar_type() == at::kHalf && v_new.scalar_type() == at::kHalf &&
                  k_cache.scalar_type() == at::kHalf && v_cache.scalar_type() == at::kHalf,
              "baryte::kv_cache_append requires float16 tensors");
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(),
              "baryte::kv_cache_append k_cache and v_cache must be contiguous");
  TORCH_CHECK((k_new.dim() == 3 || k_new.dim() == 4) && v_new.dim() == k_new.dim() &&
                  k_cache.dim() == k_new.dim() && v_cache.dim() == k_new.dim(),
              "baryte::kv_cache_append requires all tensors to be 3D [T, Hkv, D] or 4D "
              "[B, T, Hkv, D]");
  TORCH_CHECK(k_new.sizes() == v_new.sizes(),
              "baryte::kv_cache_append k_new and v_new shapes must match");
  TORCH_CHECK(k_cache.sizes() == v_cache.sizes(),
              "baryte::kv_cache_append k_cache and v_cache shapes must match");

  const bool batched = (k_new.dim() == 4);
  const std::int64_t batch_size = batched ? k_new.size(0) : 1;
  if (batched) {
    TORCH_CHECK(k_cache.size(0) == batch_size,
                "baryte::kv_cache_append batch size mismatch between k_new/v_new and caches");
  }

  const std::int64_t num_tokens = k_new.size(-3);
  const std::int64_t num_kv_heads = k_new.size(-2);
  const std::int64_t head_dim = k_new.size(-1);
  const std::int64_t max_seq_len = k_cache.size(-3);

  TORCH_CHECK(k_cache.size(-2) == num_kv_heads && k_cache.size(-1) == head_dim,
              "baryte::kv_cache_append num_kv_heads and head_dim must match caches");
  TORCH_CHECK(past_len >= 0, "baryte::kv_cache_append requires past_len >= 0");
  TORCH_CHECK(past_len <= max_seq_len && num_tokens <= (max_seq_len - past_len),
              "baryte::kv_cache_append past_len + num_tokens exceeds max_seq_len");

  const c10::cuda::CUDAGuard device_guard(k_new.device());
  const at::Tensor k_new_c = k_new.contiguous();
  const at::Tensor v_new_c = v_new.contiguous();
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(k_new.device().index()).stream();

  baryte::kernels::launch_kv_cache_append_f16(
      half_ptr(k_new_c), half_ptr(v_new_c), half_ptr_mut(k_cache), half_ptr_mut(v_cache),
      batch_size, num_tokens, num_kv_heads, head_dim, past_len, max_seq_len, stream);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> moe_router_topk_cuda(
    const at::Tensor& x, const at::Tensor& router_weight, bool norm_topk_prob) {
  TORCH_CHECK(x.is_cuda() && x.device() == router_weight.device(),
              "baryte::moe_router_topk requires inputs on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == at::kHalf && router_weight.scalar_type() == at::kHalf,
              "baryte::moe_router_topk requires float16 inputs");
  TORCH_CHECK(x.dim() == 2 && router_weight.dim() == 2 && x.size(1) == router_weight.size(1),
              "baryte::moe_router_topk expects [T,H] and [E,H]");
  constexpr auto limit = (std::numeric_limits<int>::max)();
  TORCH_CHECK(x.size(0) <= limit / 8 && x.size(1) > 0 && x.size(1) <= limit - 15,
              "baryte::moe_router_topk invalid token count or hidden size");
  const c10::cuda::CUDAGuard device_guard(x.device());
  const auto tokens = x.size(0);
  const auto experts = router_weight.size(0);
  TORCH_CHECK(experts == 64 || experts == 128, "moe_router_topk requires 64 or 128 experts");
  const auto x_c = x.contiguous();
  const auto w_c = router_weight.contiguous();
  auto weights = at::empty({tokens, 8}, x.options().dtype(at::kFloat));
  auto ids = at::empty({tokens, 8}, x.options().dtype(at::kInt));
  auto counts = at::empty({experts}, x.options().dtype(at::kInt));
  baryte::kernels::launch_moe_router_topk_f16(
      half_ptr(x_c), half_ptr(w_c), weights.data_ptr<float>(), ids.data_ptr<std::int32_t>(),
      counts.data_ptr<std::int32_t>(), tokens, x.size(1), experts, norm_topk_prob,
      at::cuda::getCurrentCUDAStream().stream());
  return {weights, ids, counts};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> moe_align_plan_cuda(
    const at::Tensor& ids, const at::Tensor& counts) {
  TORCH_CHECK(ids.is_cuda() && ids.device() == counts.device(),
              "baryte::moe_align_plan requires inputs on the same CUDA device");
  TORCH_CHECK(ids.scalar_type() == at::kInt && counts.scalar_type() == at::kInt,
              "baryte::moe_align_plan requires int32 inputs");
  TORCH_CHECK(ids.dim() == 2 && ids.size(1) == 8 && counts.dim() == 1,
              "baryte::moe_align_plan expects [T,8] and [E]");
  TORCH_CHECK(ids.is_contiguous() && counts.is_contiguous(),
              "baryte::moe_align_plan requires contiguous inputs");
  const auto tokens = ids.size(0);
  const auto experts = counts.size(0);
  const int capacity = baryte::kernels::moe_tile_capacity(tokens, experts);
  const c10::cuda::CUDAGuard device_guard(ids.device());
  auto offsets = at::empty({experts + 1}, ids.options());
  auto gather = at::empty({ids.numel()}, ids.options());
  auto queue = at::empty({capacity, 3}, ids.options());
  auto total = at::empty({}, ids.options());
  baryte::kernels::launch_moe_align_plan(
      ids.data_ptr<int>(), counts.data_ptr<int>(), offsets.data_ptr<int>(), gather.data_ptr<int>(),
      reinterpret_cast<baryte::kernels::TileDesc*>(queue.data_ptr<int>()), total.data_ptr<int>(),
      tokens, experts, at::cuda::getCurrentCUDAStream().stream());
  return {offsets, gather, queue, total};
}

at::Tensor moe_w4a16_gate_up_swiglu_cuda(
    const at::Tensor& x, const at::Tensor& q, const at::Tensor& scales,
    const std::optional<at::Tensor>& zeros, const at::Tensor& gather, const at::Tensor& queue,
    const at::Tensor& total, std::int64_t intermediate) {
  using namespace baryte::kernels;
  auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype &&
                    t.is_contiguous() && t.sizes() == shape,
                "moe_gate_up expects contiguous ", dtype, " ", shape, " on ", x.device());
  };
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && q.dim() == 4,
              "moe_gate_up expects CUDA x[T,H] and qweight[E,N,K,128]");
  const auto t = x.size(0), h = x.size(1), e = q.size(0);
  const int capacity = moe_tile_capacity(t, e);
  TORCH_CHECK(h > 0 && h <= INT_MAX - 127 && intermediate > 0 && intermediate <= INT_MAX - 31,
              "moe_gate_up invalid dimensions");
  const auto n = (intermediate + 31) / 32, groups = (h + 127) / 128;
  TORCH_CHECK(n * capacity <= INT_MAX, "moe_gate_up too many column tiles");
  check(x, at::kHalf, {t, h});
  check(q, at::kInt, {e, n, 8 * groups, 128});
  check(scales, at::kHalf, {e, n, groups, 64});
  if (zeros) check(*zeros, at::kInt, {e, n, groups, 8});
  check(gather, at::kInt, {8 * t});
  check(queue, at::kInt, {capacity, 3});
  check(total, at::kInt, {});
  const c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty({8 * t, intermediate}, x.options());
  launch_moe_w4a16_gate_up_swiglu(
      {half_ptr(x), reinterpret_cast<const unsigned*>(q.data_ptr<int>()), half_ptr(scales),
       zeros ? reinterpret_cast<const unsigned*>(zeros->data_ptr<int>()) : nullptr,
       gather.data_ptr<int>(), reinterpret_cast<const TileDesc*>(queue.data_ptr<int>()),
       total.data_ptr<int>(), half_ptr_mut(out), t, e, h, intermediate},
      at::cuda::getCurrentCUDAStream().stream());
  return out;
}

at::Tensor moe_w4a16_down_scatter_cuda(
    const at::Tensor& x, const at::Tensor& q, const at::Tensor& scales,
    const std::optional<at::Tensor>& zeros, const at::Tensor& topk_weights,
    const at::Tensor& gather, const at::Tensor& queue, const at::Tensor& total,
    std::int64_t hidden, bool deterministic) {
  using namespace baryte::kernels;
  auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype &&
                    t.is_contiguous() && t.sizes() == shape,
                "moe_down_scatter expects contiguous ", dtype, " ", shape, " on ", x.device());
  };
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && q.dim() == 4 && topk_weights.dim() == 2,
              "moe_down_scatter expects CUDA x[8*T,I], qweight[E,N,K,128], and topk_weights[T,8]");
  const auto t = topk_weights.size(0);
  const auto intermediate = x.size(1);
  const auto e = q.size(0);
  const int capacity = moe_tile_capacity(t, e);
  TORCH_CHECK(hidden > 0 && hidden <= INT_MAX - 63 &&
                  intermediate > 0 && intermediate <= INT_MAX - 127,
              "moe_down_scatter invalid dimensions");
  const auto n = (hidden + 63) / 64, groups = (intermediate + 127) / 128;
  TORCH_CHECK(n * static_cast<std::int64_t>(capacity) <= INT_MAX,
              "moe_down_scatter too many column tiles");
  check(x, at::kHalf, {8 * t, intermediate});
  check(q, at::kInt, {e, n, 8 * groups, 128});
  check(scales, at::kHalf, {e, n, groups, 64});
  if (zeros) check(*zeros, at::kInt, {e, n, groups, 8});
  check(topk_weights, at::kFloat, {t, 8});
  check(gather, at::kInt, {8 * t});
  check(queue, at::kInt, {capacity, 3});
  check(total, at::kInt, {});
  const c10::cuda::CUDAGuard guard(x.device());
  const auto mode =
      deterministic ? MoeDownReduceMode::kDeterministic : MoeDownReduceMode::kAtomic;
  auto out = at::empty({t, hidden}, x.options());
  const std::size_t ws_bytes = moe_down_scatter_workspace_bytes(t, hidden, mode);
  at::Tensor ws;
  void* ws_ptr = nullptr;
  if (ws_bytes > 0u) {
    ws = at::empty({static_cast<std::int64_t>(ws_bytes)}, x.options().dtype(at::kByte));
    ws_ptr = ws.data_ptr();
  }
  launch_moe_w4a16_down_scatter(
      {half_ptr(x), reinterpret_cast<const unsigned*>(q.data_ptr<int>()), half_ptr(scales),
       zeros ? reinterpret_cast<const unsigned*>(zeros->data_ptr<int>()) : nullptr,
       topk_weights.data_ptr<float>(), gather.data_ptr<int>(),
       reinterpret_cast<const TileDesc*>(queue.data_ptr<int>()), total.data_ptr<int>(),
       half_ptr_mut(out), ws_ptr, ws_bytes, t, e, hidden, intermediate, mode},
      at::cuda::getCurrentCUDAStream().stream());
  return out;
}

at::Tensor moe_w4a16_forward_cuda(
    const at::Tensor& hidden_states, const at::Tensor& router_weight,
    const at::Tensor& gate_up_qweight, const at::Tensor& gate_up_scales,
    const std::optional<at::Tensor>& gate_up_qzeros, const at::Tensor& down_qweight,
    const at::Tensor& down_scales, const std::optional<at::Tensor>& down_qzeros,
    std::int64_t intermediate_size, bool norm_topk_prob, bool deterministic) {
  using namespace baryte::kernels;
  auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
    TORCH_CHECK(t.device() == hidden_states.device() && t.scalar_type() == dtype &&
                    t.is_contiguous() && t.sizes() == shape,
                "moe_w4a16_forward expects contiguous ", dtype, " ", shape, " on ",
                hidden_states.device());
  };
  TORCH_CHECK(hidden_states.is_cuda() && hidden_states.dim() == 2 && router_weight.dim() == 2,
              "moe_w4a16_forward expects CUDA hidden_states[T,H] and router_weight[E,H]");
  const auto t = hidden_states.size(0);
  const auto h = hidden_states.size(1);
  const auto e = router_weight.size(0);
  TORCH_CHECK(e == 64 || e == 128, "moe_w4a16_forward requires 64 or 128 experts");
  TORCH_CHECK(t >= 0 && t <= INT_MAX / 8, "moe_w4a16_forward invalid token count");
  const int capacity = moe_tile_capacity(t, e);
  TORCH_CHECK(h > 0 && h <= INT_MAX - 127 &&
                  intermediate_size > 0 && intermediate_size <= INT_MAX - 127,
              "moe_w4a16_forward invalid hidden or intermediate size");
  const std::int64_t n_gu = (intermediate_size + 31) / 32;
  const std::int64_t g_gu = (h + 127) / 128;
  const std::int64_t n_dn = (h + 63) / 64;
  const std::int64_t g_dn = (intermediate_size + 127) / 128;
  TORCH_CHECK(n_gu * static_cast<std::int64_t>(capacity) <= INT_MAX &&
                  n_dn * static_cast<std::int64_t>(capacity) <= INT_MAX,
              "moe_w4a16_forward too many column tiles");
  check(hidden_states, at::kHalf, {t, h});
  check(router_weight, at::kHalf, {e, h});
  check(gate_up_qweight, at::kInt, {e, n_gu, 8 * g_gu, 128});
  check(gate_up_scales, at::kHalf, {e, n_gu, g_gu, 64});
  if (gate_up_qzeros) check(*gate_up_qzeros, at::kInt, {e, n_gu, g_gu, 8});
  check(down_qweight, at::kInt, {e, n_dn, 8 * g_dn, 128});
  check(down_scales, at::kHalf, {e, n_dn, g_dn, 64});
  if (down_qzeros) check(*down_qzeros, at::kInt, {e, n_dn, g_dn, 8});

  const c10::cuda::CUDAGuard guard(hidden_states.device());
  const auto mode =
      deterministic ? MoeDownReduceMode::kDeterministic : MoeDownReduceMode::kAtomic;
  auto out = at::empty({t, h}, hidden_states.options());
  const std::size_t ws_bytes =
      moe_w4a16_forward_workspace_bytes(t, e, h, intermediate_size, mode);
  at::Tensor ws;
  void* ws_ptr = nullptr;
  if (ws_bytes > 0u) {
    TORCH_CHECK(ws_bytes <= static_cast<std::size_t>((std::numeric_limits<std::int64_t>::max)()),
                "moe_w4a16_forward workspace exceeds int64 max");
    ws = at::empty({static_cast<std::int64_t>(ws_bytes)}, hidden_states.options().dtype(at::kByte));
    ws_ptr = ws.data_ptr();
  }
  launch_moe_w4a16_forward(
      {half_ptr(hidden_states),
       half_ptr(router_weight),
       reinterpret_cast<const std::uint32_t*>(gate_up_qweight.data_ptr<std::int32_t>()),
       half_ptr(gate_up_scales),
       gate_up_qzeros
           ? reinterpret_cast<const std::uint32_t*>(gate_up_qzeros->data_ptr<std::int32_t>())
           : nullptr,
       reinterpret_cast<const std::uint32_t*>(down_qweight.data_ptr<std::int32_t>()),
       half_ptr(down_scales),
       down_qzeros
           ? reinterpret_cast<const std::uint32_t*>(down_qzeros->data_ptr<std::int32_t>())
           : nullptr,
       half_ptr_mut(out),
       ws_ptr,
       ws_bytes,
       t,
       e,
       h,
       intermediate_size,
       norm_topk_prob,
       mode},
      at::cuda::getCurrentCUDAStream().stream());
  return out;
}

std::tuple<at::Tensor, at::Tensor> ref_topk_softmax_cuda(const at::Tensor& router_logits,
                                                         std::int64_t top_k,
                                                         bool norm_topk_prob) {
  TORCH_CHECK(router_logits.is_cuda(), "baryte::ref_topk_softmax requires a CUDA tensor");
  TORCH_CHECK(router_logits.scalar_type() == at::kHalf,
              "baryte::ref_topk_softmax requires a float16 tensor");
  TORCH_CHECK(router_logits.dim() >= 2,
              "baryte::ref_topk_softmax requires router_logits.dim() >= 2");

  const std::int64_t num_experts = router_logits.size(-1);
  TORCH_CHECK(num_experts >= 1, "baryte::ref_topk_softmax requires num_experts >= 1");
  TORCH_CHECK(top_k >= 1 && top_k <= num_experts,
              "baryte::ref_topk_softmax requires 1 <= top_k <= num_experts");

  const c10::cuda::CUDAGuard device_guard(router_logits.device());
  const at::Tensor logits_c = router_logits.contiguous();

  std::vector<std::int64_t> out_shape(logits_c.sizes().begin(), logits_c.sizes().end());
  out_shape.back() = top_k;
  at::Tensor topk_weights = at::empty(out_shape, logits_c.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty(out_shape, logits_c.options().dtype(at::kInt));

  const std::int64_t num_tokens = logits_c.numel() / num_experts;
  if (num_tokens > 0) {
    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(router_logits.device().index()).stream();
    baryte::kernels::launch_ref_topk_softmax_f16(
        half_ptr(logits_c), topk_weights.data_ptr<float>(), topk_ids.data_ptr<std::int32_t>(),
        num_tokens, num_experts, top_k, norm_topk_prob, stream);
  }

  return std::make_tuple(topk_weights, topk_ids);
}

at::Tensor ref_moe_fp16_cuda(const at::Tensor& hidden_states, const at::Tensor& router_weight,
                             const at::Tensor& w_gate, const at::Tensor& w_up,
                             const at::Tensor& w_down, std::int64_t top_k,
                             bool norm_topk_prob) {
  TORCH_CHECK(hidden_states.is_cuda() && router_weight.is_cuda() && w_gate.is_cuda() &&
                  w_up.is_cuda() && w_down.is_cuda(),
              "baryte::ref_moe_fp16 requires CUDA tensors");
  TORCH_CHECK(hidden_states.device() == router_weight.device() &&
                  hidden_states.device() == w_gate.device() &&
                  hidden_states.device() == w_up.device() &&
                  hidden_states.device() == w_down.device(),
              "baryte::ref_moe_fp16 tensors must be on the same CUDA device");
  TORCH_CHECK(hidden_states.scalar_type() == at::kHalf &&
                  router_weight.scalar_type() == at::kHalf &&
                  w_gate.scalar_type() == at::kHalf && w_up.scalar_type() == at::kHalf &&
                  w_down.scalar_type() == at::kHalf,
              "baryte::ref_moe_fp16 requires float16 tensors");
  TORCH_CHECK(hidden_states.dim() >= 2,
              "baryte::ref_moe_fp16 requires hidden_states.dim() >= 2");
  TORCH_CHECK(router_weight.dim() == 2,
              "baryte::ref_moe_fp16 requires 2D router_weight [E, H]");
  TORCH_CHECK(w_gate.dim() == 3 && w_up.dim() == 3 && w_down.dim() == 3,
              "baryte::ref_moe_fp16 requires 3D expert weights");

  const std::int64_t hidden_size = hidden_states.size(-1);
  const std::int64_t num_experts = router_weight.size(0);
  const std::int64_t moe_intermediate_size = w_gate.size(1);

  TORCH_CHECK(hidden_size >= 1 && num_experts >= 1 && moe_intermediate_size >= 1,
              "baryte::ref_moe_fp16 requires positive hidden_size, num_experts, and "
              "moe_intermediate_size");
  TORCH_CHECK(router_weight.size(1) == hidden_size,
              "baryte::ref_moe_fp16 router_weight shape must be [E, H]");
  TORCH_CHECK(w_gate.size(0) == num_experts && w_gate.size(2) == hidden_size,
              "baryte::ref_moe_fp16 w_gate shape must be [E, I, H]");
  TORCH_CHECK(w_up.size(0) == num_experts && w_up.size(1) == moe_intermediate_size &&
                  w_up.size(2) == hidden_size,
              "baryte::ref_moe_fp16 w_up shape must be [E, I, H]");
  TORCH_CHECK(w_down.size(0) == num_experts && w_down.size(1) == hidden_size &&
                  w_down.size(2) == moe_intermediate_size,
              "baryte::ref_moe_fp16 w_down shape must be [E, H, I]");
  TORCH_CHECK(top_k >= 1 && top_k <= num_experts,
              "baryte::ref_moe_fp16 requires 1 <= top_k <= num_experts");

  const c10::cuda::CUDAGuard device_guard(hidden_states.device());
  const at::Tensor x_c = hidden_states.contiguous();
  const at::Tensor rw_c = router_weight.contiguous();
  const at::Tensor wg_c = w_gate.contiguous();
  const at::Tensor wu_c = w_up.contiguous();
  const at::Tensor wd_c = w_down.contiguous();

  at::Tensor out = at::empty(x_c.sizes(), x_c.options());
  const std::int64_t num_tokens = x_c.numel() / hidden_size;
  if (num_tokens > 0) {
    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(hidden_states.device().index()).stream();
    const cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    baryte::kernels::launch_ref_moe_f16(
        handle, half_ptr(x_c), half_ptr(rw_c), half_ptr(wg_c), half_ptr(wu_c),
        half_ptr(wd_c), half_ptr_mut(out), num_tokens, hidden_size,
        moe_intermediate_size, num_experts, top_k, norm_topk_prob, stream,
        /*workspace=*/nullptr, /*topk_weights_out=*/nullptr,
        /*topk_ids_out=*/nullptr);
  }

  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> w4a16_pack_cuda(
    const at::Tensor& q_nk, const at::Tensor& scales_ng,
    const std::optional<at::Tensor>& zeros_ng, std::int64_t group_size) {
  TORCH_CHECK(q_nk.is_cuda() && scales_ng.is_cuda(),
              "baryte::w4a16_pack requires CUDA tensors");
  TORCH_CHECK(q_nk.device() == scales_ng.device(),
              "baryte::w4a16_pack tensors must be on the same CUDA device");
  TORCH_CHECK(q_nk.scalar_type() == at::kByte, "baryte::w4a16_pack requires uint8 q_nk");
  TORCH_CHECK(scales_ng.scalar_type() == at::kHalf,
              "baryte::w4a16_pack requires float16 scales_ng");
  TORCH_CHECK(q_nk.dim() == 2 && scales_ng.dim() == 2,
              "baryte::w4a16_pack requires 2D q_nk [N, K] and scales_ng [N, num_groups]");
  TORCH_CHECK(group_size == baryte::kernels::kW4A16GroupSize,
              "baryte::w4a16_pack requires group_size == 128");

  const std::int64_t out_features = q_nk.size(0);
  const std::int64_t in_features = q_nk.size(1);
  TORCH_CHECK(out_features > 0 && in_features > 0,
              "baryte::w4a16_pack requires positive out_features and in_features");

  const baryte::kernels::W4A16PackedShape shape =
      baryte::kernels::compute_w4a16_packed_shape(out_features, in_features,
                                                  static_cast<int>(group_size));
  TORCH_CHECK(scales_ng.size(0) == out_features && scales_ng.size(1) == shape.num_groups,
              "baryte::w4a16_pack scales_ng shape must be [out_features, num_groups]");

  const bool has_zero_point = zeros_ng.has_value();
  if (has_zero_point) {
    const at::Tensor& z = *zeros_ng;
    TORCH_CHECK(z.is_cuda() && z.device() == q_nk.device(),
                "baryte::w4a16_pack zeros_ng must be on the same CUDA device");
    TORCH_CHECK(z.scalar_type() == at::kByte, "baryte::w4a16_pack requires uint8 zeros_ng");
    TORCH_CHECK(z.dim() == 2 && z.size(0) == out_features && z.size(1) == shape.num_groups,
                "baryte::w4a16_pack zeros_ng shape must be [out_features, num_groups]");
  }

  const c10::cuda::CUDAGuard device_guard(q_nk.device());
  const at::Tensor q_c = q_nk.contiguous();
  const at::Tensor s_c = scales_ng.contiguous();
  const at::Tensor z_c = has_zero_point ? zeros_ng->contiguous() : at::Tensor();

  const auto i32_opts = q_c.options().dtype(at::kInt);
  const auto f16_opts = s_c.options().dtype(at::kHalf);
  at::Tensor qweight =
      at::empty({shape.num_n_tiles, shape.num_k_tiles, baryte::kernels::kW4A16WordsPerTile},
                i32_opts);
  at::Tensor scales =
      at::empty({shape.num_n_tiles, shape.num_groups, baryte::kernels::kW4A16ScalesPerTile},
                f16_opts);
  at::Tensor qzeros =
      has_zero_point
          ? at::empty(
                {shape.num_n_tiles, shape.num_groups, baryte::kernels::kW4A16ZeroWordsPerTile},
                i32_opts)
          : at::empty({0}, i32_opts);

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_nk.device().index()).stream();
  baryte::kernels::launch_w4a16_pack(
      q_c.data_ptr<std::uint8_t>(), half_ptr(s_c),
      has_zero_point ? z_c.data_ptr<std::uint8_t>() : nullptr,
      reinterpret_cast<std::uint32_t*>(qweight.data_ptr<std::int32_t>()), half_ptr_mut(scales),
      has_zero_point ? reinterpret_cast<std::uint32_t*>(qzeros.data_ptr<std::int32_t>()) : nullptr,
      out_features, in_features, static_cast<int>(group_size), has_zero_point, stream);

  return std::make_tuple(qweight, scales, qzeros);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> w4a16_unpack_raw_cuda(
    const at::Tensor& qweight, const at::Tensor& scales,
    const std::optional<at::Tensor>& qzeros, std::int64_t out_features, std::int64_t in_features,
    std::int64_t group_size) {
  TORCH_CHECK(qweight.is_cuda() && scales.is_cuda(),
              "baryte::w4a16_unpack_raw requires CUDA tensors");
  TORCH_CHECK(qweight.device() == scales.device(),
              "baryte::w4a16_unpack_raw tensors must be on the same CUDA device");
  TORCH_CHECK(qweight.scalar_type() == at::kInt,
              "baryte::w4a16_unpack_raw requires int32 qweight");
  TORCH_CHECK(scales.scalar_type() == at::kHalf,
              "baryte::w4a16_unpack_raw requires float16 scales");
  TORCH_CHECK(out_features > 0 && in_features > 0,
              "baryte::w4a16_unpack_raw requires positive out_features and in_features");
  TORCH_CHECK(group_size == baryte::kernels::kW4A16GroupSize,
              "baryte::w4a16_unpack_raw requires group_size == 128");

  const baryte::kernels::W4A16PackedShape shape =
      baryte::kernels::compute_w4a16_packed_shape(out_features, in_features,
                                                  static_cast<int>(group_size));
  TORCH_CHECK(qweight.dim() == 3 && qweight.size(0) == shape.num_n_tiles &&
                  qweight.size(1) == shape.num_k_tiles &&
                  qweight.size(2) == baryte::kernels::kW4A16WordsPerTile,
              "baryte::w4a16_unpack_raw qweight shape mismatch");
  TORCH_CHECK(scales.dim() == 3 && scales.size(0) == shape.num_n_tiles &&
                  scales.size(1) == shape.num_groups &&
                  scales.size(2) == baryte::kernels::kW4A16ScalesPerTile,
              "baryte::w4a16_unpack_raw scales shape mismatch");

  const bool has_zero_point = qzeros.has_value();
  if (has_zero_point) {
    const at::Tensor& z = *qzeros;
    TORCH_CHECK(z.is_cuda() && z.device() == qweight.device(),
                "baryte::w4a16_unpack_raw qzeros must be on the same CUDA device");
    TORCH_CHECK(z.scalar_type() == at::kInt, "baryte::w4a16_unpack_raw requires int32 qzeros");
    TORCH_CHECK(z.dim() == 3 && z.size(0) == shape.num_n_tiles && z.size(1) == shape.num_groups &&
                    z.size(2) == baryte::kernels::kW4A16ZeroWordsPerTile,
                "baryte::w4a16_unpack_raw qzeros shape mismatch");
  }

  const c10::cuda::CUDAGuard device_guard(qweight.device());
  const at::Tensor qw_c = qweight.contiguous();
  const at::Tensor sc_c = scales.contiguous();
  const at::Tensor qz_c = has_zero_point ? qzeros->contiguous() : at::Tensor();

  at::Tensor q_nk = at::empty({out_features, in_features}, qweight.options().dtype(at::kByte));
  at::Tensor scales_ng =
      at::empty({out_features, shape.num_groups}, scales.options().dtype(at::kHalf));
  at::Tensor zeros_ng =
      at::empty({out_features, shape.num_groups}, qweight.options().dtype(at::kByte));

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(qweight.device().index()).stream();
  baryte::kernels::launch_w4a16_unpack_raw(
      reinterpret_cast<const std::uint32_t*>(qw_c.data_ptr<std::int32_t>()), half_ptr(sc_c),
      has_zero_point ? reinterpret_cast<const std::uint32_t*>(qz_c.data_ptr<std::int32_t>())
                     : nullptr,
      q_nk.data_ptr<std::uint8_t>(), half_ptr_mut(scales_ng), zeros_ng.data_ptr<std::uint8_t>(),
      out_features, in_features, static_cast<int>(group_size), has_zero_point, stream);

  return std::make_tuple(q_nk, scales_ng, zeros_ng);
}

at::Tensor w4a16_dequant_f16_cuda(const at::Tensor& qweight, const at::Tensor& scales,
                                  const std::optional<at::Tensor>& qzeros,
                                  std::int64_t out_features, std::int64_t in_features,
                                  std::int64_t group_size) {
  TORCH_CHECK(qweight.is_cuda() && scales.is_cuda(),
              "baryte::w4a16_dequant_f16 requires CUDA tensors");
  TORCH_CHECK(qweight.device() == scales.device(),
              "baryte::w4a16_dequant_f16 tensors must be on the same CUDA device");
  TORCH_CHECK(qweight.scalar_type() == at::kInt,
              "baryte::w4a16_dequant_f16 requires int32 qweight");
  TORCH_CHECK(scales.scalar_type() == at::kHalf,
              "baryte::w4a16_dequant_f16 requires float16 scales");
  TORCH_CHECK(out_features > 0 && in_features > 0,
              "baryte::w4a16_dequant_f16 requires positive out_features and in_features");
  TORCH_CHECK(group_size == baryte::kernels::kW4A16GroupSize,
              "baryte::w4a16_dequant_f16 requires group_size == 128");

  const baryte::kernels::W4A16PackedShape shape =
      baryte::kernels::compute_w4a16_packed_shape(out_features, in_features,
                                                  static_cast<int>(group_size));
  TORCH_CHECK(qweight.dim() == 3 && qweight.size(0) == shape.num_n_tiles &&
                  qweight.size(1) == shape.num_k_tiles &&
                  qweight.size(2) == baryte::kernels::kW4A16WordsPerTile,
              "baryte::w4a16_dequant_f16 qweight shape mismatch");
  TORCH_CHECK(scales.dim() == 3 && scales.size(0) == shape.num_n_tiles &&
                  scales.size(1) == shape.num_groups &&
                  scales.size(2) == baryte::kernels::kW4A16ScalesPerTile,
              "baryte::w4a16_dequant_f16 scales shape mismatch");

  const bool has_zero_point = qzeros.has_value();
  if (has_zero_point) {
    const at::Tensor& z = *qzeros;
    TORCH_CHECK(z.is_cuda() && z.device() == qweight.device(),
                "baryte::w4a16_dequant_f16 qzeros must be on the same CUDA device");
    TORCH_CHECK(z.scalar_type() == at::kInt, "baryte::w4a16_dequant_f16 requires int32 qzeros");
    TORCH_CHECK(z.dim() == 3 && z.size(0) == shape.num_n_tiles && z.size(1) == shape.num_groups &&
                    z.size(2) == baryte::kernels::kW4A16ZeroWordsPerTile,
                "baryte::w4a16_dequant_f16 qzeros shape mismatch");
  }

  const c10::cuda::CUDAGuard device_guard(qweight.device());
  const at::Tensor qw_c = qweight.contiguous();
  const at::Tensor sc_c = scales.contiguous();
  const at::Tensor qz_c = has_zero_point ? qzeros->contiguous() : at::Tensor();

  at::Tensor out = at::empty({out_features, in_features}, scales.options().dtype(at::kHalf));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(qweight.device().index()).stream();
  baryte::kernels::launch_w4a16_dequant_f16(
      reinterpret_cast<const std::uint32_t*>(qw_c.data_ptr<std::int32_t>()), half_ptr(sc_c),
      has_zero_point ? reinterpret_cast<const std::uint32_t*>(qz_c.data_ptr<std::int32_t>())
                     : nullptr,
      half_ptr_mut(out), out_features, in_features, static_cast<int>(group_size), has_zero_point,
      stream);

  return out;
}

at::Tensor w4a16_gemv_cuda(const at::Tensor& x, const at::Tensor& qweight, const at::Tensor& scales,
                           const std::optional<at::Tensor>& qzeros,
                           const std::optional<at::Tensor>& bias, std::int64_t out_features,
                           std::int64_t group_size) {
  TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda(),
              "baryte::w4a16_gemv requires CUDA tensors");
  TORCH_CHECK(x.device() == qweight.device() && x.device() == scales.device(),
              "baryte::w4a16_gemv tensors must be on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == at::kHalf, "baryte::w4a16_gemv requires float16 x");
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "baryte::w4a16_gemv requires int32 qweight");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "baryte::w4a16_gemv requires float16 scales");
  TORCH_CHECK(x.dim() >= 1, "baryte::w4a16_gemv requires x.dim() >= 1");
  TORCH_CHECK(qweight.dim() == 3, "baryte::w4a16_gemv requires 3D qweight");
  TORCH_CHECK(scales.dim() == 3, "baryte::w4a16_gemv requires 3D scales");
  TORCH_CHECK(group_size == baryte::kernels::kW4A16GroupSize,
              "baryte::w4a16_gemv requires group_size == 128");

  const std::int64_t in_features = x.size(-1);
  const std::int64_t resolved_out_features =
      (out_features == -1) ? (qweight.size(0) * baryte::kernels::kW4A16TileN) : out_features;
  TORCH_CHECK(resolved_out_features > 0 && in_features > 0,
              "baryte::w4a16_gemv requires positive out_features and in_features");

  const baryte::kernels::W4A16PackedShape shape =
      baryte::kernels::compute_w4a16_packed_shape(resolved_out_features, in_features,
                                                  static_cast<int>(group_size));
  TORCH_CHECK(qweight.size(0) == shape.num_n_tiles && qweight.size(1) == shape.num_k_tiles &&
                  qweight.size(2) == baryte::kernels::kW4A16WordsPerTile,
              "baryte::w4a16_gemv qweight shape mismatch");
  TORCH_CHECK(scales.size(0) == shape.num_n_tiles && scales.size(1) == shape.num_groups &&
                  scales.size(2) == baryte::kernels::kW4A16ScalesPerTile,
              "baryte::w4a16_gemv scales shape mismatch");

  const bool has_zero_point = qzeros.has_value();
  if (has_zero_point) {
    const at::Tensor& z = *qzeros;
    TORCH_CHECK(z.is_cuda() && z.device() == x.device(),
                "baryte::w4a16_gemv qzeros must be on the same CUDA device");
    TORCH_CHECK(z.scalar_type() == at::kInt, "baryte::w4a16_gemv requires int32 qzeros");
    TORCH_CHECK(z.dim() == 3 && z.size(0) == shape.num_n_tiles && z.size(1) == shape.num_groups &&
                    z.size(2) == baryte::kernels::kW4A16ZeroWordsPerTile,
                "baryte::w4a16_gemv qzeros shape mismatch");
  }

  const bool has_bias = bias.has_value();
  if (has_bias) {
    const at::Tensor& b = *bias;
    TORCH_CHECK(b.is_cuda() && b.device() == x.device(),
                "baryte::w4a16_gemv bias must be on the same CUDA device");
    TORCH_CHECK(b.scalar_type() == at::kHalf, "baryte::w4a16_gemv requires float16 bias");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == resolved_out_features,
                "baryte::w4a16_gemv bias must be 1D with length out_features");
  }

  const c10::cuda::CUDAGuard device_guard(x.device());
  const at::Tensor x_c = x.contiguous();
  const at::Tensor qw_c = qweight.contiguous();
  const at::Tensor sc_c = scales.contiguous();
  const at::Tensor qz_c = has_zero_point ? qzeros->contiguous() : at::Tensor();
  const at::Tensor b_c = has_bias ? bias->contiguous() : at::Tensor();

  std::vector<std::int64_t> out_shape(x_c.sizes().begin(), x_c.sizes().end());
  out_shape.back() = resolved_out_features;
  std::int64_t m = 1;
  for (std::int64_t i = 0; i < x_c.dim() - 1; ++i) {
    m *= x_c.size(i);
  }

  at::Tensor out = at::empty(out_shape, x_c.options());
  if (m > 0) {
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    baryte::kernels::launch_w4a16_gemv(
        half_ptr(x_c), reinterpret_cast<const std::uint32_t*>(qw_c.data_ptr<std::int32_t>()),
        half_ptr(sc_c),
        has_zero_point ? reinterpret_cast<const std::uint32_t*>(qz_c.data_ptr<std::int32_t>())
                       : nullptr,
        has_bias ? half_ptr(b_c) : nullptr, half_ptr_mut(out), m, resolved_out_features,
        in_features, static_cast<int>(group_size), has_zero_point, stream);
  }
  return out;
}

at::Tensor w4a16_gemm_cuda(const at::Tensor& x, const at::Tensor& qweight, const at::Tensor& scales,
                           const std::optional<at::Tensor>& qzeros,
                           const std::optional<at::Tensor>& bias, std::int64_t out_features,
                           std::int64_t group_size, std::int64_t split_k) {
  TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda(),
              "baryte::w4a16_gemm requires CUDA tensors");
  TORCH_CHECK(x.device() == qweight.device() && x.device() == scales.device(),
              "baryte::w4a16_gemm tensors must be on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == at::kHalf, "baryte::w4a16_gemm requires float16 x");
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "baryte::w4a16_gemm requires int32 qweight");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "baryte::w4a16_gemm requires float16 scales");
  TORCH_CHECK(x.dim() >= 1, "baryte::w4a16_gemm requires x.dim() >= 1");
  TORCH_CHECK(qweight.dim() == 3, "baryte::w4a16_gemm requires 3D qweight");
  TORCH_CHECK(scales.dim() == 3, "baryte::w4a16_gemm requires 3D scales");
  TORCH_CHECK(group_size == baryte::kernels::kW4A16GroupSize,
              "baryte::w4a16_gemm requires group_size == 128");
  TORCH_CHECK(split_k >= 0 && split_k <= baryte::kernels::kMaxGridDimX,
              "baryte::w4a16_gemm requires split_k >= 0");

  const std::int64_t in_features = x.size(-1);
  const std::int64_t resolved_out_features =
      (out_features == -1) ? (qweight.size(0) * baryte::kernels::kW4A16TileN) : out_features;
  TORCH_CHECK(resolved_out_features > 0 && in_features > 0,
              "baryte::w4a16_gemm requires positive out_features and in_features");

  const baryte::kernels::W4A16PackedShape shape =
      baryte::kernels::compute_w4a16_packed_shape(resolved_out_features, in_features,
                                                  static_cast<int>(group_size));
  TORCH_CHECK(qweight.size(0) == shape.num_n_tiles && qweight.size(1) == shape.num_k_tiles &&
                  qweight.size(2) == baryte::kernels::kW4A16WordsPerTile,
              "baryte::w4a16_gemm qweight shape mismatch");
  TORCH_CHECK(scales.size(0) == shape.num_n_tiles && scales.size(1) == shape.num_groups &&
                  scales.size(2) == baryte::kernels::kW4A16ScalesPerTile,
              "baryte::w4a16_gemm scales shape mismatch");

  const bool has_zero_point = qzeros.has_value();
  if (has_zero_point) {
    const at::Tensor& z = *qzeros;
    TORCH_CHECK(z.is_cuda() && z.device() == x.device(),
                "baryte::w4a16_gemm qzeros must be on the same CUDA device");
    TORCH_CHECK(z.scalar_type() == at::kInt, "baryte::w4a16_gemm requires int32 qzeros");
    TORCH_CHECK(z.dim() == 3 && z.size(0) == shape.num_n_tiles && z.size(1) == shape.num_groups &&
                    z.size(2) == baryte::kernels::kW4A16ZeroWordsPerTile,
                "baryte::w4a16_gemm qzeros shape mismatch");
  }

  const bool has_bias = bias.has_value();
  if (has_bias) {
    const at::Tensor& b = *bias;
    TORCH_CHECK(b.is_cuda() && b.device() == x.device(),
                "baryte::w4a16_gemm bias must be on the same CUDA device");
    TORCH_CHECK(b.scalar_type() == at::kHalf, "baryte::w4a16_gemm requires float16 bias");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == resolved_out_features,
                "baryte::w4a16_gemm bias must be 1D with length out_features");
  }

  const c10::cuda::CUDAGuard device_guard(x.device());
  const at::Tensor x_c = x.contiguous();
  const at::Tensor qw_c = qweight.contiguous();
  const at::Tensor sc_c = scales.contiguous();
  const at::Tensor qz_c = has_zero_point ? qzeros->contiguous() : at::Tensor();
  const at::Tensor b_c = has_bias ? bias->contiguous() : at::Tensor();

  std::vector<std::int64_t> out_shape(x_c.sizes().begin(), x_c.sizes().end());
  out_shape.back() = resolved_out_features;
  std::int64_t m = 1;
  for (std::int64_t i = 0; i < x_c.dim() - 1; ++i) {
    m *= x_c.size(i);
  }

  at::Tensor out = at::empty(out_shape, x_c.options());
  if (m > 0) {
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const std::size_t ws_bytes = baryte::kernels::w4a16_gemm_workspace_bytes(
        m, resolved_out_features, in_features, static_cast<int>(group_size),
        static_cast<int>(split_k));
    at::Tensor ws;
    void* ws_ptr = nullptr;
    if (ws_bytes > 0u) {
      ws = at::empty({static_cast<std::int64_t>(ws_bytes)}, x_c.options().dtype(at::kByte));
      ws_ptr = ws.data_ptr();
    }
    baryte::kernels::launch_w4a16_gemm_variant(
        half_ptr(x_c), reinterpret_cast<const std::uint32_t*>(qw_c.data_ptr<std::int32_t>()),
        half_ptr(sc_c),
        has_zero_point ? reinterpret_cast<const std::uint32_t*>(qz_c.data_ptr<std::int32_t>())
                       : nullptr,
        has_bias ? half_ptr(b_c) : nullptr, half_ptr_mut(out), m, resolved_out_features,
        in_features, static_cast<int>(group_size), has_zero_point,
        baryte::kernels::W4A16GemmVariant::kAuto, ws_ptr, ws_bytes, static_cast<int>(split_k),
        stream);
  }
  return out;
}

at::Tensor w4a16_linear_cuda(const at::Tensor& x, const at::Tensor& qweight,
                             const at::Tensor& scales, const std::optional<at::Tensor>& qzeros,
                             const std::optional<at::Tensor>& bias, std::int64_t out_features,
                             std::int64_t group_size) {
  TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda(),
              "baryte::w4a16_linear requires CUDA tensors");
  TORCH_CHECK(x.device() == qweight.device() && x.device() == scales.device(),
              "baryte::w4a16_linear tensors must be on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == at::kHalf, "baryte::w4a16_linear requires float16 x");
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "baryte::w4a16_linear requires int32 qweight");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "baryte::w4a16_linear requires float16 scales");
  TORCH_CHECK(x.dim() >= 1, "baryte::w4a16_linear requires x.dim() >= 1");
  TORCH_CHECK(qweight.dim() == 3, "baryte::w4a16_linear requires 3D qweight");
  TORCH_CHECK(scales.dim() == 3, "baryte::w4a16_linear requires 3D scales");
  TORCH_CHECK(group_size == baryte::kernels::kW4A16GroupSize,
              "baryte::w4a16_linear requires group_size == 128");

  const std::int64_t in_features = x.size(-1);
  const std::int64_t resolved_out_features =
      (out_features == -1) ? (qweight.size(0) * baryte::kernels::kW4A16TileN) : out_features;
  TORCH_CHECK(resolved_out_features > 0 && in_features > 0,
              "baryte::w4a16_linear requires positive out_features and in_features");

  const baryte::kernels::W4A16PackedShape shape =
      baryte::kernels::compute_w4a16_packed_shape(resolved_out_features, in_features,
                                                  static_cast<int>(group_size));
  TORCH_CHECK(qweight.size(0) == shape.num_n_tiles && qweight.size(1) == shape.num_k_tiles &&
                  qweight.size(2) == baryte::kernels::kW4A16WordsPerTile,
              "baryte::w4a16_linear qweight shape mismatch");
  TORCH_CHECK(scales.size(0) == shape.num_n_tiles && scales.size(1) == shape.num_groups &&
                  scales.size(2) == baryte::kernels::kW4A16ScalesPerTile,
              "baryte::w4a16_linear scales shape mismatch");

  const bool has_zero_point = qzeros.has_value();
  if (has_zero_point) {
    const at::Tensor& z = *qzeros;
    TORCH_CHECK(z.is_cuda() && z.device() == x.device(),
                "baryte::w4a16_linear qzeros must be on the same CUDA device");
    TORCH_CHECK(z.scalar_type() == at::kInt, "baryte::w4a16_linear requires int32 qzeros");
    TORCH_CHECK(z.dim() == 3 && z.size(0) == shape.num_n_tiles && z.size(1) == shape.num_groups &&
                    z.size(2) == baryte::kernels::kW4A16ZeroWordsPerTile,
                "baryte::w4a16_linear qzeros shape mismatch");
  }

  const bool has_bias = bias.has_value();
  if (has_bias) {
    const at::Tensor& b = *bias;
    TORCH_CHECK(b.is_cuda() && b.device() == x.device(),
                "baryte::w4a16_linear bias must be on the same CUDA device");
    TORCH_CHECK(b.scalar_type() == at::kHalf, "baryte::w4a16_linear requires float16 bias");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == resolved_out_features,
                "baryte::w4a16_linear bias must be 1D with length out_features");
  }

  const c10::cuda::CUDAGuard device_guard(x.device());
  const at::Tensor x_c = x.contiguous();
  const at::Tensor qw_c = qweight.contiguous();
  const at::Tensor sc_c = scales.contiguous();
  const at::Tensor qz_c = has_zero_point ? qzeros->contiguous() : at::Tensor();
  const at::Tensor b_c = has_bias ? bias->contiguous() : at::Tensor();

  std::vector<std::int64_t> out_shape(x_c.sizes().begin(), x_c.sizes().end());
  out_shape.back() = resolved_out_features;
  std::int64_t m = 1;
  for (std::int64_t i = 0; i < x_c.dim() - 1; ++i) {
    m *= x_c.size(i);
  }

  at::Tensor out = at::empty(out_shape, x_c.options());
  if (m > 0) {
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    at::Tensor ws;
    void* ws_ptr = nullptr;
    std::size_t ws_bytes = 0u;
    if (m > baryte::kernels::kW4A16GemvMaxM) {
      ws_bytes = baryte::kernels::w4a16_gemm_workspace_bytes(m, resolved_out_features, in_features,
                                                             static_cast<int>(group_size));
      if (ws_bytes > 0u) {
        ws = at::empty({static_cast<std::int64_t>(ws_bytes)}, x_c.options().dtype(at::kByte));
        ws_ptr = ws.data_ptr();
      }
    }
    baryte::kernels::launch_w4a16_linear(
        half_ptr(x_c), reinterpret_cast<const std::uint32_t*>(qw_c.data_ptr<std::int32_t>()),
        half_ptr(sc_c),
        has_zero_point ? reinterpret_cast<const std::uint32_t*>(qz_c.data_ptr<std::int32_t>())
                       : nullptr,
        has_bias ? half_ptr(b_c) : nullptr, half_ptr_mut(out), m, resolved_out_features,
        in_features, static_cast<int>(group_size), has_zero_point, ws_ptr, ws_bytes, stream);
  }
  return out;
}

}  // namespace baryte_ops

TORCH_LIBRARY(baryte, m) {
  m.def("vector_add(Tensor a, Tensor b) -> Tensor");
  m.def("rmsnorm(Tensor x, Tensor weight, float eps) -> Tensor");
  m.def("residual_rmsnorm(Tensor x, Tensor residual, Tensor weight, float eps) -> (Tensor, Tensor)");
  m.def("qk_norm_rope_scatter(Tensor qkv, Tensor qw, Tensor kw, Tensor positions, Tensor cos, "
        "Tensor sin, Tensor slots, Tensor(a!) cache, float eps, bool per_head) -> Tensor");
  m.def(
      "qk_norm(Tensor q, Tensor k, Tensor q_weight, Tensor k_weight, int num_q_heads, "
      "int num_kv_heads, int head_dim, float eps, bool per_head) -> (Tensor, Tensor)");
  m.def(
      "rope(Tensor q, Tensor k, Tensor positions, int rotary_dim, float rope_theta) "
      "-> (Tensor, Tensor)");
  m.def(
      "build_rope_tables(Tensor(a!) cos_table, Tensor(b!) sin_table, float rope_theta) -> ()");
  m.def(
      "rope_with_tables(Tensor q, Tensor k, Tensor positions, Tensor cos_table, "
      "Tensor sin_table) -> (Tensor, Tensor)");
  m.def("swiglu(Tensor gate, Tensor up) -> Tensor");
  m.def("swiglu_fused(Tensor gate_up) -> Tensor");
  m.def("embedding(Tensor weight, Tensor token_ids) -> Tensor");
  m.def("linear_fp16(Tensor x, Tensor weight, Tensor? bias=None) -> Tensor");
  m.def(
      "gemm_fp16(Tensor a, Tensor b, bool trans_a=False, bool trans_b=False, "
      "float alpha=1.0, float beta=0.0, Tensor? c=None) -> Tensor");
  m.def(
      "paged_attention(Tensor q, Tensor cache, Tensor block_tables, Tensor seq_lens, "
      "Tensor? cu_seqlens_q=None) -> Tensor");
  m.def(
      "ref_prefill_attention(Tensor q, Tensor k, Tensor v, int past_len=0, "
      "float scale=0.0, bool causal=True) -> Tensor");
  m.def(
      "ref_decode_attention(Tensor q, Tensor k_cache, Tensor v_cache, "
      "int kv_len=-1, float scale=0.0) -> Tensor");
  m.def(
      "kv_cache_append(Tensor k_new, Tensor v_new, Tensor(a!) k_cache, "
      "Tensor(b!) v_cache, int past_len) -> ()");
  m.def(
      "moe_router_topk(Tensor hidden_states, Tensor router_weight, bool norm_topk_prob=False) "
      "-> (Tensor, Tensor, Tensor)");
  m.def("moe_align_plan(Tensor topk_ids, Tensor expert_counts) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("moe_w4a16_gate_up_swiglu(Tensor x, Tensor qweight, Tensor scales, Tensor? qzeros, "
        "Tensor gather, Tensor queue, Tensor total, int intermediate_size) -> Tensor");
  m.def("moe_w4a16_down_scatter(Tensor x, Tensor qweight, Tensor scales, Tensor? qzeros, "
        "Tensor topk_weights, Tensor gather, Tensor queue, Tensor total, "
        "int hidden_size, bool deterministic=False) -> Tensor");
  m.def("moe_w4a16_forward(Tensor hidden_states, Tensor router_weight, "
        "Tensor gate_up_qweight, Tensor gate_up_scales, Tensor? gate_up_qzeros, "
        "Tensor down_qweight, Tensor down_scales, Tensor? down_qzeros, "
        "int intermediate_size, bool norm_topk_prob=False, bool deterministic=False) -> Tensor");
  m.def(
      "ref_topk_softmax(Tensor router_logits, int top_k, bool norm_topk_prob=False) "
      "-> (Tensor, Tensor)");
  m.def(
      "ref_moe_fp16(Tensor hidden_states, Tensor router_weight, Tensor w_gate, "
      "Tensor w_up, Tensor w_down, int top_k, bool norm_topk_prob=False) -> Tensor");
  m.def(
      "w4a16_pack(Tensor q_nk, Tensor scales_ng, Tensor? zeros_ng=None, int group_size=128) "
      "-> (Tensor, Tensor, Tensor)");
  m.def(
      "w4a16_unpack_raw(Tensor qweight, Tensor scales, Tensor? qzeros, int out_features, "
      "int in_features, int group_size=128) -> (Tensor, Tensor, Tensor)");
  m.def(
      "w4a16_dequant_f16(Tensor qweight, Tensor scales, Tensor? qzeros, int out_features, "
      "int in_features, int group_size=128) -> Tensor");
  m.def(
      "w4a16_gemv(Tensor x, Tensor qweight, Tensor scales, Tensor? qzeros=None, "
      "Tensor? bias=None, int out_features=-1, int group_size=128) -> Tensor");
  m.def(
      "w4a16_gemm(Tensor x, Tensor qweight, Tensor scales, Tensor? qzeros=None, "
      "Tensor? bias=None, int out_features=-1, int group_size=128, int split_k=0) -> Tensor");
  m.def(
      "w4a16_linear(Tensor x, Tensor qweight, Tensor scales, Tensor? qzeros=None, "
      "Tensor? bias=None, int out_features=-1, int group_size=128) -> Tensor");
}

TORCH_LIBRARY_IMPL(baryte, CUDA, m) {
  m.impl("vector_add", &baryte_ops::vector_add_cuda);
  m.impl("rmsnorm", &baryte_ops::rmsnorm_cuda);
  m.impl("residual_rmsnorm", &baryte_ops::residual_rmsnorm_cuda);
  m.impl("qk_norm_rope_scatter", &baryte_ops::qk_norm_rope_scatter_cuda);
  m.impl("qk_norm", &baryte_ops::qk_norm_cuda);
  m.impl("rope", &baryte_ops::rope_cuda);
  m.impl("build_rope_tables", &baryte_ops::build_rope_tables_cuda);
  m.impl("rope_with_tables", &baryte_ops::rope_with_tables_cuda);
  m.impl("swiglu", &baryte_ops::swiglu_cuda);
  m.impl("swiglu_fused", &baryte_ops::swiglu_fused_cuda);
  m.impl("embedding", &baryte_ops::embedding_cuda);
  m.impl("linear_fp16", &baryte_ops::linear_fp16_cuda);
  m.impl("gemm_fp16", &baryte_ops::gemm_fp16_cuda);
  m.impl("paged_attention", &baryte_ops::paged_attention_cuda);
  m.impl("ref_prefill_attention", &baryte_ops::ref_prefill_attention_cuda);
  m.impl("ref_decode_attention", &baryte_ops::ref_decode_attention_cuda);
  m.impl("kv_cache_append", &baryte_ops::kv_cache_append_cuda);
  m.impl("ref_topk_softmax", &baryte_ops::ref_topk_softmax_cuda);
  m.impl("moe_router_topk", &baryte_ops::moe_router_topk_cuda);
  m.impl("moe_align_plan", &baryte_ops::moe_align_plan_cuda);
  m.impl("moe_w4a16_gate_up_swiglu", &baryte_ops::moe_w4a16_gate_up_swiglu_cuda);
  m.impl("moe_w4a16_down_scatter", &baryte_ops::moe_w4a16_down_scatter_cuda);
  m.impl("moe_w4a16_forward", &baryte_ops::moe_w4a16_forward_cuda);
  m.impl("ref_moe_fp16", &baryte_ops::ref_moe_fp16_cuda);
  m.impl("w4a16_pack", &baryte_ops::w4a16_pack_cuda);
  m.impl("w4a16_unpack_raw", &baryte_ops::w4a16_unpack_raw_cuda);
  m.impl("w4a16_dequant_f16", &baryte_ops::w4a16_dequant_f16_cuda);
  m.impl("w4a16_gemv", &baryte_ops::w4a16_gemv_cuda);
  m.impl("w4a16_gemm", &baryte_ops::w4a16_gemm_cuda);
  m.impl("w4a16_linear", &baryte_ops::w4a16_linear_cuda);
}
