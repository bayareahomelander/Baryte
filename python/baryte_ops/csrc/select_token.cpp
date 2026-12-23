#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <climits>
#include <tuple>
#include <vector>

#include "kernels/sampling/select_token.h"

namespace baryte_ops {
namespace {

using namespace baryte::kernels;
using at::Tensor;

// One rule per row of logits.
std::tuple<Tensor, Tensor, Tensor> select_tokens_cuda(const Tensor& logits,
                                                      at::ArrayRef<double> temperature,
                                                      at::IntArrayRef top_k,
                                                      at::ArrayRef<double> top_p,
                                                      at::ArrayRef<double> draw) {
  TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.dim() == 2 &&
                  logits.scalar_type() == at::kHalf && logits.size(0) <= INT_MAX &&
                  logits.size(1) > 0 && logits.size(1) < 1 << 24,
              "select_tokens expects contiguous FP16 CUDA logits [rows, vocab]");
  const auto rows = static_cast<std::size_t>(logits.size(0));
  TORCH_CHECK(temperature.size() == rows && top_k.size() == rows && top_p.size() == rows &&
                  draw.size() == rows,
              "select_tokens expects one temperature, top_k, top_p and draw per row");
  std::vector<TokenRule> rules(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    TORCH_CHECK(temperature[i] >= 0 && top_k[i] >= 0 && top_k[i] <= INT_MAX && top_p[i] > 0 &&
                    top_p[i] <= 1 && draw[i] >= 0 && draw[i] < 1,
                "select_tokens parameters of row ", i, " are out of range");
    rules[i] = {int(i), -1, float(temperature[i]), int(top_k[i]), float(top_p[i]), draw[i]};
  }
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto n = static_cast<std::int64_t>(rows);
  const auto host = at::from_blob(rules.data(), {n * std::int64_t(sizeof(TokenRule))}, at::kByte);
  const Tensor input = host.to(logits.device());
  const Tensor output = at::empty({n, std::int64_t(sizeof(SelectedToken) / 4)},
                                  logits.options().dtype(at::kInt));
  launch_select_tokens_f16(reinterpret_cast<const __half*>(logits.data_ptr<at::Half>()),
                           int(logits.size(1)), reinterpret_cast<const TokenRule*>(input.data_ptr()),
                           int(n), nullptr, reinterpret_cast<SelectedToken*>(output.data_ptr()),
                           at::cuda::getCurrentCUDAStream().stream());
  return {output.select(1, 0).contiguous(), output.slice(1, 1, 3).contiguous(),
          output.slice(1, 3, 5).contiguous().view(at::kFloat)};
}

}  // namespace
}  // namespace baryte_ops

TORCH_LIBRARY_FRAGMENT(baryte, m) {
  m.def("select_tokens(Tensor logits, float[] temperature, int[] top_k, float[] top_p, "
        "float[] draw) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(baryte, CUDA, m) { m.impl("select_tokens", &baryte_ops::select_tokens_cuda); }
