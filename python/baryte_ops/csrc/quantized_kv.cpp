#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <climits>
#include <optional>

#include "kernels/attention/quantized_kv.h"

namespace baryte_ops {
namespace {

using namespace baryte::kernels;
using at::Tensor;
using OptionalTensor = std::optional<Tensor>;

__half* data(const Tensor& t) {
  return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
}

QuantizedBatch batch_view(const Tensor& x, const Tensor& records, const Tensor& recent,
                          const Tensor& tables, const Tensor& lengths, std::int64_t window,
                          const OptionalTensor& offsets, bool scatter) {
  for (auto* t : {&x, &records, &recent, &tables, &lengths})
    TORCH_CHECK(t->is_cuda() && t->device() == x.device() && t->is_contiguous(),
                "Quantized KV expects contiguous tensors on one CUDA device");
  TORCH_CHECK(x.dim() == 3 && x.size(0) > 0 && x.size(0) <= INT_MAX &&
                  x.size(2) == 128 && x.scalar_type() == at::kHalf,
              "Expected packed FP16 Q or QKV with head dimension 128");
  TORCH_CHECK(records.scalar_type() == at::kByte && records.dim() == 3 &&
                  records.size(0) > 0 && records.size(0) <= INT_MAX / 16 + 1 &&
                  records.size(1) > 0 && records.size(1) <= 32767,
              "Expected uint8 records [blocks, kv_heads, record_bytes]");
  const auto kv = records.size(1);
  const auto q = x.size(1) - (scatter ? 2 * kv : 0);
  TORCH_CHECK(q > 0 && q <= 32767 && (q == kv || q == 8 * kv), "Expected MHA or 8:1 GQA");
  KVFormat format = KVFormat::kKivi;
  if (records.size(2) == kv_record_bytes(KVFormat::kInt8)) format = KVFormat::kInt8;
  if (records.size(2) == kv_record_bytes(KVFormat::kInt4)) format = KVFormat::kInt4;
  TORCH_CHECK(records.size(2) == kv_record_bytes(format), "Unknown quantized KV record size");
  TORCH_CHECK(tables.scalar_type() == at::kInt && tables.dim() == 2 &&
                  tables.size(0) > 0 && tables.size(0) <= INT_MAX / 2 &&
                  tables.size(1) > 0 && tables.size(1) <= INT_MAX / 16 &&
                  lengths.scalar_type() == at::kInt && lengths.dim() == 1 &&
                  lengths.size(0) == tables.size(0), "Invalid quantized KV batch metadata");
  const auto rows = lengths.size(0);
  TORCH_CHECK(recent.scalar_type() == at::kHalf && recent.dim() == 6 && recent.size(0) == rows &&
                  recent.size(1) == 2 && recent.size(2) <= INT_MAX && recent.size(3) == 16 &&
                  recent.size(4) == kv && recent.size(5) == 128 && window >= 0 && window <= INT_MAX,
              "Expected FP16 recent ring [sequences, 2, pages, 16, kv_heads, 128]");
  if (offsets)
    TORCH_CHECK(offsets->device() == x.device() && offsets->is_contiguous() &&
                    offsets->scalar_type() == at::kInt && offsets->dim() == 1 &&
                    offsets->size(0) == rows + 1, "Expected int32 cumulative query lengths");
  return {{records.data_ptr<std::uint8_t>(), data(recent), int(records.size(0)), int(kv),
           format, int(window), int(recent.size(2))},
          tables.data_ptr<int>(), lengths.data_ptr<int>(), offsets ? offsets->data_ptr<int>() : nullptr,
          int(x.size(0)), int(q), int(rows), int(tables.size(1))};
}

Tensor scatter_cuda(const Tensor& qkv, const Tensor& qw, const Tensor& kw, const Tensor& positions,
                    const Tensor& cos, const Tensor& sin, Tensor& records, Tensor& recent,
                    const Tensor& tables, const Tensor& lengths, std::int64_t window, double eps,
                    bool per_head, const OptionalTensor& offsets) {
  const auto b = batch_view(qkv, records, recent, tables, lengths, window, offsets, true);
  for (auto* t : {&qw, &kw, &positions, &cos, &sin})
    TORCH_CHECK(t->device() == qkv.device() && t->is_contiguous(), "Invalid scatter device or stride");
  TORCH_CHECK(qw.dim() == 1 && kw.dim() == 1 && qw.numel() == (per_head ? 128 : b.q_heads * 128) &&
                  kw.numel() == (per_head ? 128 : b.cache.kv_heads * 128) &&
                  positions.dim() == 1 && positions.numel() == b.tokens && cos.dim() == 2 &&
                  cos.sizes() == sin.sizes() && cos.size(1) == 64, "Invalid scatter weights or RoPE");
  const c10::cuda::CUDAGuard guard(qkv.device());
  auto q = at::empty({b.tokens, b.q_heads, 128}, qkv.options());
  launch_quantized_scatter(
      {b, data(qkv), data(qw), data(kw), positions.data_ptr<std::int64_t>(),
       {cos.data_ptr<float>(), sin.data_ptr<float>(), cos.size(0), 128}, data(q), float(eps), per_head},
      at::cuda::getCurrentCUDAStream().stream());
  return q;
}

Tensor attention_cuda(const Tensor& q, const Tensor& records, const Tensor& recent,
                      const Tensor& tables, const Tensor& lengths, std::int64_t window,
                      const OptionalTensor& offsets) {
  const auto b = batch_view(q, records, recent, tables, lengths, window, offsets, false);
  const c10::cuda::CUDAGuard guard(q.device());
  auto out = at::empty_like(q);
  const auto bytes = quantized_attention_workspace_bytes(b);
  auto tmp = at::empty({std::int64_t(bytes)}, q.options().dtype(at::kByte));
  launch_quantized_attention(b, data(q), data(out), tmp.data_ptr(), bytes,
                             at::cuda::getCurrentCUDAStream().stream());
  return out;
}

}  // namespace
}  // namespace baryte_ops

TORCH_LIBRARY_FRAGMENT(baryte, m) {
  m.def("quantized_scatter(Tensor qkv, Tensor qw, Tensor kw, Tensor positions, Tensor cos, "
        "Tensor sin, Tensor(a!) records, Tensor(b!) recent, Tensor block_tables, Tensor seq_lens, "
        "int window, float eps, bool per_head, Tensor? cu_seqlens_q=None) -> Tensor");
  m.def("quantized_attention(Tensor q, Tensor records, Tensor recent, Tensor block_tables, "
        "Tensor seq_lens, int window, Tensor? cu_seqlens_q=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(baryte, CUDA, m) {
  m.impl("quantized_scatter", &baryte_ops::scatter_cuda);
  m.impl("quantized_attention", &baryte_ops::attention_cuda);
}
