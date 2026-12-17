#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <sstream>
#include <utility>

#include "core/cuda_check.h"
#include "core/logging.h"

namespace baryte {

/**
 * @brief Move-only RAII wrapper for device global memory (`cudaMalloc` / `cudaFree`).
 */
class DeviceBuffer {
 public:
  DeviceBuffer() noexcept = default;

  explicit DeviceBuffer(std::size_t bytes) { allocate(bytes); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }

  ~DeviceBuffer() noexcept { reset(); }

  void allocate(std::size_t bytes) {
    reset();
    if (bytes > 0) {
      BARYTE_CUDA_CHECK(cudaMalloc(&ptr_, bytes));
      bytes_ = bytes;
    }
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      const cudaError_t err = cudaFree(ptr_);
      if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "cudaFree failed: " << cudaGetErrorString(err);
        BARYTE_LOG_WARN(oss.str());
      }
      ptr_ = nullptr;
    }
    bytes_ = 0;
  }

  [[nodiscard]] void* data() noexcept { return ptr_; }
  [[nodiscard]] const void* data() const noexcept { return ptr_; }

  template <typename T>
  [[nodiscard]] T* data_as() noexcept {
    return static_cast<T*>(ptr_);
  }

  template <typename T>
  [[nodiscard]] const T* data_as() const noexcept {
    return static_cast<const T*>(ptr_);
  }

  [[nodiscard]] std::size_t size_bytes() const noexcept { return bytes_; }
  [[nodiscard]] bool empty() const noexcept { return bytes_ == 0; }

  void zero_async(cudaStream_t stream = nullptr) {
    if (bytes_ > 0) {
      BARYTE_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, bytes_, stream));
    }
  }

  void copy_from_host(const void* src, std::size_t bytes) {
    BARYTE_CHECK(bytes <= bytes_, "copy_from_host exceeds DeviceBuffer capacity");
    if (bytes == 0) {
      return;
    }
    BARYTE_CHECK(src != nullptr, "copy_from_host received null source pointer");
    BARYTE_CUDA_CHECK(cudaMemcpy(ptr_, src, bytes, cudaMemcpyHostToDevice));
  }

  void copy_from_host_async(const void* src, std::size_t bytes, cudaStream_t stream) {
    BARYTE_CHECK(bytes <= bytes_, "copy_from_host_async exceeds DeviceBuffer capacity");
    if (bytes == 0) {
      return;
    }
    BARYTE_CHECK(src != nullptr, "copy_from_host_async received null source pointer");
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(ptr_, src, bytes, cudaMemcpyHostToDevice, stream));
  }

  void copy_to_host(void* dst, std::size_t bytes) const {
    BARYTE_CHECK(bytes <= bytes_, "copy_to_host exceeds DeviceBuffer capacity");
    if (bytes == 0) {
      return;
    }
    BARYTE_CHECK(dst != nullptr, "copy_to_host received null destination pointer");
    BARYTE_CUDA_CHECK(cudaMemcpy(dst, ptr_, bytes, cudaMemcpyDeviceToHost));
  }

  void copy_to_host_async(void* dst, std::size_t bytes, cudaStream_t stream) const {
    BARYTE_CHECK(bytes <= bytes_, "copy_to_host_async exceeds DeviceBuffer capacity");
    if (bytes == 0) {
      return;
    }
    BARYTE_CHECK(dst != nullptr, "copy_to_host_async received null destination pointer");
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(dst, ptr_, bytes, cudaMemcpyDeviceToHost, stream));
  }

 private:
  void* ptr_{nullptr};
  std::size_t bytes_{0};
};

/**
 * @brief Move-only RAII wrapper for page-locked host memory (`cudaMallocHost` / `cudaFreeHost`).
 */
class PinnedBuffer {
 public:
  PinnedBuffer() noexcept = default;

  explicit PinnedBuffer(std::size_t bytes) { allocate(bytes); }

  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

  PinnedBuffer(PinnedBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

  PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }

  ~PinnedBuffer() noexcept { reset(); }

  void allocate(std::size_t bytes) {
    reset();
    if (bytes > 0) {
      BARYTE_CUDA_CHECK(cudaMallocHost(&ptr_, bytes));
      bytes_ = bytes;
    }
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      const cudaError_t err = cudaFreeHost(ptr_);
      if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "cudaFreeHost failed: " << cudaGetErrorString(err);
        BARYTE_LOG_WARN(oss.str());
      }
      ptr_ = nullptr;
    }
    bytes_ = 0;
  }

  [[nodiscard]] void* data() noexcept { return ptr_; }
  [[nodiscard]] const void* data() const noexcept { return ptr_; }

  template <typename T>
  [[nodiscard]] T* data_as() noexcept {
    return static_cast<T*>(ptr_);
  }

  template <typename T>
  [[nodiscard]] const T* data_as() const noexcept {
    return static_cast<const T*>(ptr_);
  }

  [[nodiscard]] std::size_t size_bytes() const noexcept { return bytes_; }
  [[nodiscard]] bool empty() const noexcept { return bytes_ == 0; }

 private:
  void* ptr_{nullptr};
  std::size_t bytes_{0};
};

}  // namespace baryte
