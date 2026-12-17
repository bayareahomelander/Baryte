#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <utility>

#include "core/cuda_check.h"
#include "core/logging.h"

namespace baryte {

/**
 * @brief Move-only RAII wrapper for a `cudaEvent_t`.
 */
class CudaEvent {
 public:
  explicit CudaEvent(unsigned int flags = cudaEventDefault) {
    BARYTE_CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
  }

  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;

  CudaEvent(CudaEvent&& other) noexcept : event_(std::exchange(other.event_, nullptr)) {}

  CudaEvent& operator=(CudaEvent&& other) noexcept {
    if (this != &other) {
      reset();
      event_ = std::exchange(other.event_, nullptr);
    }
    return *this;
  }

  ~CudaEvent() noexcept { reset(); }

  void reset() noexcept {
    if (event_ != nullptr) {
      const cudaError_t err = cudaEventDestroy(event_);
      if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "cudaEventDestroy failed: " << cudaGetErrorString(err);
        BARYTE_LOG_WARN(oss.str());
      }
      event_ = nullptr;
    }
  }

  [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }
  [[nodiscard]] explicit operator bool() const noexcept { return event_ != nullptr; }

  void record(cudaStream_t stream = nullptr) const {
    BARYTE_CHECK(event_ != nullptr, "Cannot record a null/moved-from CudaEvent");
    BARYTE_CUDA_CHECK(cudaEventRecord(event_, stream));
  }

  void synchronize() const {
    BARYTE_CHECK(event_ != nullptr, "Cannot synchronize a null/moved-from CudaEvent");
    BARYTE_CUDA_CHECK(cudaEventSynchronize(event_));
  }

  [[nodiscard]] bool query() const {
    BARYTE_CHECK(event_ != nullptr, "Cannot query a null/moved-from CudaEvent");
    const cudaError_t err = cudaEventQuery(event_);
    if (err == cudaSuccess) {
      return true;
    }
    if (err == cudaErrorNotReady) {
      return false;
    }
    BARYTE_CUDA_CHECK(err);
    return false;
  }

  [[nodiscard]] static float elapsed_ms(const CudaEvent& start, const CudaEvent& end) {
    BARYTE_CHECK(start.event_ != nullptr && end.event_ != nullptr,
                 "Cannot compute elapsed time with null/moved-from CudaEvent");
    float ms = 0.0f;
    BARYTE_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, end.event_));
    return ms;
  }

 private:
  cudaEvent_t event_{nullptr};
};

/**
 * @brief Move-only RAII wrapper for a `cudaStream_t` with optional non-owning view support.
 */
class CudaStream {
 public:
  CudaStream() : owning_(true) {
    BARYTE_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  }

  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  CudaStream(CudaStream&& other) noexcept
      : stream_(std::exchange(other.stream_, nullptr)),
        owning_(std::exchange(other.owning_, false)) {}

  CudaStream& operator=(CudaStream&& other) noexcept {
    if (this != &other) {
      reset();
      stream_ = std::exchange(other.stream_, nullptr);
      owning_ = std::exchange(other.owning_, false);
    }
    return *this;
  }

  ~CudaStream() noexcept { reset(); }

  [[nodiscard]] static CudaStream default_stream() noexcept {
    return CudaStream(nullptr, false);
  }

  [[nodiscard]] static CudaStream wrap_non_owning(cudaStream_t stream) noexcept {
    return CudaStream(stream, false);
  }

  void reset() noexcept {
    if (owning_ && stream_ != nullptr) {
      const cudaError_t err = cudaStreamDestroy(stream_);
      if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "cudaStreamDestroy failed: " << cudaGetErrorString(err);
        BARYTE_LOG_WARN(oss.str());
      }
    }
    stream_ = nullptr;
    owning_ = false;
  }

  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }
  [[nodiscard]] bool owns() const noexcept { return owning_; }
  [[nodiscard]] explicit operator bool() const noexcept { return stream_ != nullptr; }

  void synchronize() const { BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream_)); }

  void wait_event(cudaEvent_t event) const {
    BARYTE_CHECK(event != nullptr, "Cannot wait on a null cudaEvent_t");
    BARYTE_CUDA_CHECK(cudaStreamWaitEvent(stream_, event, 0));
  }

  void wait_event(const CudaEvent& event) const { wait_event(event.get()); }

 private:
  CudaStream(cudaStream_t stream, bool owning) noexcept : stream_(stream), owning_(owning) {}

  cudaStream_t stream_{nullptr};
  bool owning_{false};
};

}  // namespace baryte
