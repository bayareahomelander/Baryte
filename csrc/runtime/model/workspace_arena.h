#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte {

/**
 * @brief Dry-run lifetime planner matching `WorkspaceArena` alignment and scoping rules exactly.
 *
 * Allows pre-computing exact peak VRAM bytes before reserving `WorkspaceArena` so forward/decode
 * passes never reallocate (preserving device pointer stability for Phase 5 CUDA Graphs).
 */
class ArenaPlan {
 public:
  class Scope {
   public:
    explicit Scope(ArenaPlan& plan) noexcept : plan_(&plan), saved_offset_(plan.offset_) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() noexcept {
      if (plan_ != nullptr) {
        plan_->offset_ = saved_offset_;
      }
    }

   private:
    ArenaPlan* plan_{nullptr};
    std::size_t saved_offset_{0};
  };

  [[nodiscard]] std::size_t mark() const noexcept { return offset_; }
  void rewind(std::size_t saved_mark) {
    BARYTE_CHECK(saved_mark <= offset_, "ArenaPlan::rewind mark exceeds current offset");
    offset_ = saved_mark;
  }

  std::size_t alloc_bytes(std::size_t bytes,
                          std::size_t alignment = kernels::kDefaultDeviceAlignment) {
    if (bytes == 0u) {
      return offset_;
    }
    const std::size_t aligned =
        kernels::checked_align_up(offset_, alignment, "ArenaPlan::alloc_bytes alignment overflow");
    const std::size_t next =
        kernels::checked_add_size(aligned, bytes, "ArenaPlan::alloc_bytes size overflow");
    offset_ = next;
    peak_bytes_ = (std::max)(peak_bytes_, offset_);
    return aligned;
  }

  template <typename T>
  std::size_t alloc(std::size_t count, std::size_t alignment = kernels::kDefaultDeviceAlignment) {
    const std::size_t bytes =
        kernels::checked_mul_size(count, sizeof(T), "ArenaPlan::alloc element byte overflow");
    return alloc_bytes(bytes, alignment);
  }

  [[nodiscard]] std::size_t used_bytes() const noexcept { return offset_; }
  [[nodiscard]] std::size_t peak_bytes() const noexcept { return peak_bytes_; }

 private:
  std::size_t offset_{0};
  std::size_t peak_bytes_{0};
};

/**
 * @brief Grow-only, 256-byte-aligned aliasing device scratch arena with RAII lifetime scopes.
 *
 * Non-overlapping execution stages (e.g. attention vs. MoE/MLP, or routing vs. expert loop)
 * rewind the arena offset via `Scope` to reuse the same contiguous `DeviceBuffer` with zero
 * runtime `cudaMalloc`/`cudaFree` calls.
 */
class WorkspaceArena {
 public:
  class Scope {
   public:
    explicit Scope(WorkspaceArena& arena) noexcept : arena_(&arena), saved_offset_(arena.offset_) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() noexcept {
      if (arena_ != nullptr) {
        arena_->offset_ = saved_offset_;
      }
    }

   private:
    WorkspaceArena* arena_{nullptr};
    std::size_t saved_offset_{0};
  };

  WorkspaceArena() noexcept = default;
  explicit WorkspaceArena(std::size_t initial_bytes) { reserve(initial_bytes); }

  WorkspaceArena(const WorkspaceArena&) = delete;
  WorkspaceArena& operator=(const WorkspaceArena&) = delete;

  WorkspaceArena(WorkspaceArena&& other) noexcept
      : buffer_(std::move(other.buffer_)),
        offset_(std::exchange(other.offset_, 0)),
        peak_bytes_(std::exchange(other.peak_bytes_, 0)) {}

  WorkspaceArena& operator=(WorkspaceArena&& other) noexcept {
    if (this != &other) {
      buffer_ = std::move(other.buffer_);
      offset_ = std::exchange(other.offset_, 0);
      peak_bytes_ = std::exchange(other.peak_bytes_, 0);
    }
    return *this;
  }

  ~WorkspaceArena() noexcept = default;

  void reserve(std::size_t required_bytes) {
    if (required_bytes <= buffer_.size_bytes()) {
      return;
    }
    BARYTE_CHECK(offset_ == 0u,
                 "WorkspaceArena::reserve cannot reallocate while scoped allocations are active");
    buffer_.allocate(required_bytes);
  }

  void reset_offset() noexcept { offset_ = 0u; }

  void reset_peak() noexcept { peak_bytes_ = offset_; }

  [[nodiscard]] std::size_t mark() const noexcept { return offset_; }

  void rewind(std::size_t saved_mark) {
    BARYTE_CHECK(saved_mark <= offset_, "WorkspaceArena::rewind mark exceeds current offset");
    offset_ = saved_mark;
  }

  [[nodiscard]] void* alloc_bytes(std::size_t bytes,
                                  std::size_t alignment = kernels::kDefaultDeviceAlignment) {
    if (bytes == 0u) {
      return nullptr;
    }
    const std::size_t aligned = kernels::checked_align_up(
        offset_, alignment, "WorkspaceArena::alloc_bytes alignment overflow");
    const std::size_t next =
        kernels::checked_add_size(aligned, bytes, "WorkspaceArena::alloc_bytes size overflow");
    BARYTE_CHECK(next <= buffer_.size_bytes(),
                 "WorkspaceArena::alloc_bytes exceeded reserved capacity");
    offset_ = next;
    peak_bytes_ = (std::max)(peak_bytes_, offset_);
    return static_cast<void*>(buffer_.data_as<std::uint8_t>() + aligned);
  }

  template <typename T>
  [[nodiscard]] T* alloc(std::size_t count,
                         std::size_t alignment = kernels::kDefaultDeviceAlignment) {
    const std::size_t bytes =
        kernels::checked_mul_size(count, sizeof(T), "WorkspaceArena::alloc element byte overflow");
    return static_cast<T*>(alloc_bytes(bytes, alignment));
  }

  [[nodiscard]] std::size_t capacity_bytes() const noexcept { return buffer_.size_bytes(); }
  [[nodiscard]] std::size_t used_bytes() const noexcept { return offset_; }
  [[nodiscard]] std::size_t peak_bytes() const noexcept { return peak_bytes_; }
  [[nodiscard]] void* base_ptr() noexcept { return buffer_.data(); }
  [[nodiscard]] const void* base_ptr() const noexcept { return buffer_.data(); }

 private:
  DeviceBuffer buffer_;
  std::size_t offset_{0};
  std::size_t peak_bytes_{0};
};

}  // namespace baryte
