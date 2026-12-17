#include "kernels/moe/gate_up_swiglu.h"

#include "kernels/moe/gate_up_swiglu.cuh"

namespace baryte::kernels {

void launch_moe_w4a16_gate_up_swiglu(const MoeGateUp& args, cudaStream_t stream) {
  const auto p = gate_up::prepare(args);
  if (p.rows == 0) return;
  const bool aligned = p.hidden % 128 == 0 && is_aligned(p.x, 16);
  if (p.zeros) {
    if (aligned) gate_up::launch<true, true, true, 4>(p, stream);
    else gate_up::launch<true, false, true, 4>(p, stream);
  } else {
    if (aligned) gate_up::launch<false, true, true, 4>(p, stream);
    else gate_up::launch<false, false, true, 4>(p, stream);
  }
}

}  // namespace baryte::kernels
