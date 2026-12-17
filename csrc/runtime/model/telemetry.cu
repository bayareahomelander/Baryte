#include "runtime/model/telemetry.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/cuda_check.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte {
namespace {

constexpr int kBlockSize = 256;
constexpr int kMaxBlocks = 256;
constexpr int kNumWarps = kBlockSize / kernels::kWarpSize;

struct BlockActivationStats {
  double sum_sq;
  std::uint64_t nonfinite_count;
  float max_abs;
  std::uint32_t pad;
};

__global__ void activation_stats_f16_kernel(const __half* __restrict__ data, std::int64_t numel,
                                            BlockActivationStats* __restrict__ block_out) {
  __shared__ double smem_sum_sq[kNumWarps];
  __shared__ float smem_max_abs[kNumWarps];
  __shared__ std::uint64_t smem_nonfinite[kNumWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & (kernels::kWarpSize - 1);
  const int warp = tid / kernels::kWarpSize;

  double local_sum_sq = 0.0;
  float local_max_abs = 0.0f;
  std::uint64_t local_nonfinite = 0;

  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(tid);
       idx < numel; idx += stride) {
    const float v = __half2float(data[idx]);
    if (isfinite(v)) {
      const float av = fabsf(v);
      local_max_abs = fmaxf(local_max_abs, av);
      const double dv = static_cast<double>(v);
      local_sum_sq += dv * dv;
    } else {
      local_nonfinite += 1;
    }
  }

  local_sum_sq = kernels::warp_reduce_sum(local_sum_sq);
  local_max_abs = kernels::warp_reduce_max_fmax(local_max_abs);
  local_nonfinite = kernels::warp_reduce_sum(local_nonfinite);

  if (lane == 0) {
    smem_sum_sq[warp] = local_sum_sq;
    smem_max_abs[warp] = local_max_abs;
    smem_nonfinite[warp] = local_nonfinite;
  }
  __syncthreads();

  if (warp == 0) {
    double b_sum_sq = (lane < kNumWarps) ? smem_sum_sq[lane] : 0.0;
    float b_max_abs = (lane < kNumWarps) ? smem_max_abs[lane] : 0.0f;
    std::uint64_t b_nonfinite = (lane < kNumWarps) ? smem_nonfinite[lane] : 0;

    b_sum_sq = kernels::warp_reduce_sum(b_sum_sq);
    b_max_abs = kernels::warp_reduce_max_fmax(b_max_abs);
    b_nonfinite = kernels::warp_reduce_sum(b_nonfinite);

    if (lane == 0) {
      BlockActivationStats out{};
      out.sum_sq = b_sum_sq;
      out.nonfinite_count = b_nonfinite;
      out.max_abs = b_max_abs;
      out.pad = 0;
      block_out[blockIdx.x] = out;
    }
  }
}

}  // namespace

void accumulate_activation_stats_f16(const __half* data, std::int64_t numel, ActivationStats& dst,
                                     DeviceBuffer& scratch, cudaStream_t stream) {
  BARYTE_CHECK(numel >= 0, "accumulate_activation_stats_f16 requires numel >= 0");
  if (numel == 0) {
    return;
  }
  BARYTE_CHECK(data != nullptr,
               "accumulate_activation_stats_f16 received null pointer for non-empty buffer");

  const std::int64_t needed_blocks =
      (numel + static_cast<std::int64_t>(kBlockSize) - 1) / static_cast<std::int64_t>(kBlockSize);
  const int grid_x =
      static_cast<int>((std::min)(needed_blocks, static_cast<std::int64_t>(kMaxBlocks)));
  const std::size_t required_bytes =
      static_cast<std::size_t>(grid_x) * sizeof(BlockActivationStats);
  if (scratch.size_bytes() < required_bytes) {
    scratch.allocate(required_bytes);
  }

  activation_stats_f16_kernel<<<static_cast<unsigned int>(grid_x), kBlockSize, 0, stream>>>(
      data, numel, scratch.data_as<BlockActivationStats>());
  BARYTE_CUDA_CHECK_LAST();

  std::vector<BlockActivationStats> host_blocks(static_cast<std::size_t>(grid_x));
  scratch.copy_to_host_async(host_blocks.data(), required_bytes, stream);
  BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));

  ActivationStats batch{};
  batch.total_elements = static_cast<std::uint64_t>(numel);
  for (const BlockActivationStats& blk : host_blocks) {
    batch.sum_sq += blk.sum_sq;
    batch.max_abs = (std::max)(batch.max_abs, blk.max_abs);
    batch.nonfinite_count += blk.nonfinite_count;
  }
  dst.merge(batch);
}

}  // namespace baryte
