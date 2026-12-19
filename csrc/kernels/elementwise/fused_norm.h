#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/elementwise/rope.h"

namespace baryte::kernels {

// sum = half(x + residual), out = RMSNorm(sum, weight). The two outputs must
// be disjoint. Either may exactly alias a matrix input. Weight is read-only.
// All pointers 16-byte aligned, contiguous rows, width a multiple of 8 <= 4096.
void launch_residual_rmsnorm_f16(const __half* x, const __half* residual, const __half* weight,
                                 __half* sum, __half* out, int tokens, int width, float eps,
                                 cudaStream_t stream);

struct PagedKVLayerF16 {
  static constexpr int kBlockSize = 16;
  static constexpr int kHeadDim = 128;

  __half* keys;    // [blocks, 16, kv_heads, 128]
  __half* values;  // same layout, separate plane
  int blocks;
  int kv_heads;
};

struct QKNormRopeScatterF16 {
  const __half* qkv;  // [T, Q + 2*KV, 128], optional trailing row padding
  std::int64_t token_stride;  // elements, even
  const __half* q_weight;     // [128] per head, otherwise [Q * 128]
  const __half* k_weight;     // [128] per head, otherwise [KV * 128]
  const std::int64_t* positions;
  RopeTablesView tables;
  const std::int32_t* slots;  // [T], unique writable physical token indices
  PagedKVLayerF16 cache;
  __half* q_out;  // contiguous [T, Q, 128]
  int tokens;
  int q_heads;
  float eps;
  bool per_head;
};

// Full-head NeoX rotation. FP16 data must be half2 aligned, FP32 tables
// float2 aligned. Outputs must not overlap each other or inputs. Non-per-head
// widths support up to 32 heads. A bad position or slot poisons Q with NaNs
// and suppresses both KV writes for that token, without a device-to-host check.
void launch_qk_norm_rope_scatter_f16(const QKNormRopeScatterF16& args, cudaStream_t stream);

}  // namespace baryte::kernels
