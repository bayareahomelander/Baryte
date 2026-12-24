#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "kernels/linear/output_projection.h"

namespace baryte_ops {
namespace {

using at::Tensor;

const __half* halfs(const Tensor& t) { return reinterpret_cast<const __half*>(t.data_ptr<at::Half>()); }

Tensor output_projection_cuda(const Tensor& x, const Tensor& weight) {
  for (const Tensor& t : {x, weight})
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() && t.dim() == 2 &&
                    t.scalar_type() == at::kHalf,
                "output_projection expects contiguous FP16 CUDA matrices on one device");
  const auto k = x.size(1);
  TORCH_CHECK(k == weight.size(1) && k > 0 && k % baryte::kernels::kOutputProjectionK == 0,
              "output_projection expects x [M, K] and weight [N, K] with K a multiple of 256");
  const c10::cuda::CUDAGuard guard(x.device());
  const Tensor out = at::empty({x.size(0), weight.size(0)}, x.options());
  baryte::kernels::launch_output_projection_f16(
      halfs(x), halfs(weight), reinterpret_cast<__half*>(out.data_ptr<at::Half>()), x.size(0),
      weight.size(0), k, at::cuda::getCurrentCUDAStream().stream());
  return out;
}

}  // namespace
}  // namespace baryte_ops

TORCH_LIBRARY_FRAGMENT(baryte, m) { m.def("output_projection(Tensor x, Tensor weight) -> Tensor"); }

TORCH_LIBRARY_IMPL(baryte, CUDA, m) {
  m.impl("output_projection", &baryte_ops::output_projection_cuda);
}
