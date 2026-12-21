#pragma once

#include "micro/bench_harness.h"
#include <cuda_fp16.h>

namespace baryte::bench::paged {

__global__ void initialize(__half* x, int n, unsigned seed = 43) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned v = i + seed;
  v = (v ^ (v >> 16)) * 0x7feb352du;
  v = (v ^ (v >> 15)) * 0x846ca68bu;
  x[i] = __float2half(float(v ^ (v >> 16)) * 0x1p-31f - 1.f);
}

// Four independent 128-bit loads per lane. One checksum per CTA keeps
// every load live. Inputs are a whole number of 16 KiB tiles.
__global__ void read_only(const uint4* x, unsigned* sink) {
  unsigned sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const auto a = x[blockIdx.x * 1024 + j * 256 + threadIdx.x];
    sum ^= a.x ^ a.y ^ a.z ^ a.w;
  }
#pragma unroll
  for (int mask = 16; mask; mask /= 2) sum ^= __shfl_xor_sync(0xffffffffu, sum, mask);
  __shared__ unsigned sums[8];
  if (!(threadIdx.x & 31)) sums[threadIdx.x / 32] = sum;
  __syncthreads();
  if (!threadIdx.x) {
    unsigned value = 0;
    for (unsigned x : sums) value ^= x;
    sink[blockIdx.x] = value;
  }
}

struct Graph {
  cudaGraphExec_t exec{};
  std::vector<double> samples;
  Graph() = default;
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ~Graph() { if (exec) cudaGraphExecDestroy(exec); }

  template <typename Fn>
  void capture(cudaStream_t stream, Fn fn) {
    cudaGraph_t graph;
    BARYTE_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    fn();
    BARYTE_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));
  }
};

}  // namespace baryte::bench::paged
