#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <utility>

#include "core/cuda_check.h"
#include "core/logging.h"

namespace baryte {

/**
 * @brief Move-only RAII wrapper for an executable graph captured from one stream.
 */
class CudaGraph {
 public:
  CudaGraph() noexcept = default;

  /**
   * @brief Captures the work that `enqueue` puts on `stream` instead of running it. The graph is
   *        uploaded right away, so that its first launch costs no more than the others.
   */
  template <typename Enqueue>
  CudaGraph(cudaStream_t stream, Enqueue&& enqueue) {
    cudaGraph_t graph = nullptr;
    BARYTE_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
      std::forward<Enqueue>(enqueue)();
    } catch (...) {
      // Leave the stream usable. A failed capture has no graph.
      if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph) (void)cudaGraphDestroy(graph);
      throw;
    }
    BARYTE_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    const cudaError_t err = cudaGraphInstantiateWithFlags(&exec_, graph, 0);
    (void)cudaGraphDestroy(graph);
    BARYTE_CUDA_CHECK(err);
    if (const cudaError_t upload = cudaGraphUpload(exec_, stream); upload != cudaSuccess) {
      reset();
      BARYTE_CUDA_CHECK(upload);
    }
  }

  CudaGraph(const CudaGraph&) = delete;
  CudaGraph& operator=(const CudaGraph&) = delete;

  CudaGraph(CudaGraph&& other) noexcept : exec_(std::exchange(other.exec_, nullptr)) {}

  CudaGraph& operator=(CudaGraph&& other) noexcept {
    if (this != &other) {
      reset();
      exec_ = std::exchange(other.exec_, nullptr);
    }
    return *this;
  }

  ~CudaGraph() noexcept { reset(); }

  void reset() noexcept {
    if (exec_ != nullptr) {
      const cudaError_t err = cudaGraphExecDestroy(exec_);
      if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "cudaGraphExecDestroy failed: " << cudaGetErrorString(err);
        BARYTE_LOG_WARN(oss.str());
      }
      exec_ = nullptr;
    }
  }

  [[nodiscard]] explicit operator bool() const noexcept { return exec_ != nullptr; }

  void launch(cudaStream_t stream) const {
    BARYTE_CHECK(exec_ != nullptr, "Cannot launch an empty CudaGraph");
    BARYTE_CUDA_CHECK(cudaGraphLaunch(exec_, stream));
  }

 private:
  cudaGraphExec_t exec_{nullptr};
};

}  // namespace baryte
