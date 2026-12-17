#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "core/device_info.h"

namespace {

__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    c[idx] = a[idx] + b[idx];
  }
}

}  // namespace

TEST(DeviceInfoTest, QueriesLocalGpu) {
  const int count = baryte::get_device_count();
  ASSERT_GE(count, 1);

  const baryte::DeviceInfo info = baryte::query_device_info(0);
  EXPECT_FALSE(info.name.empty());
  EXPECT_GE(info.compute_major, 7);
  EXPECT_GT(info.total_global_mem_bytes, 0u);
  EXPECT_GT(info.multiprocessor_count, 0);
  EXPECT_GT(info.l2_cache_bytes, 0);
  EXPECT_GT(info.peak_memory_bandwidth_gbps, 0.0);
  EXPECT_EQ(info.warp_size, 32);

  EXPECT_EQ(baryte::format_cuda_version(12040), "12.4");
}

TEST(CudaCheckTest, ThrowsCudaError) {
  try {
    BARYTE_CUDA_CHECK(cudaErrorInvalidValue);
    FAIL() << "Expected baryte::CudaError to be thrown";
  } catch (const baryte::CudaError& err) {
    EXPECT_EQ(err.error(), cudaErrorInvalidValue);
  }
}

TEST(CudaStreamEventTest, OwnershipMoveAndTiming) {
  baryte::CudaStream stream;
  EXPECT_TRUE(stream.owns());
  EXPECT_NE(stream.get(), nullptr);

  const cudaStream_t raw_handle = stream.get();
  baryte::CudaStream moved_stream(std::move(stream));
  EXPECT_FALSE(stream.owns());
  EXPECT_EQ(stream.get(), nullptr);
  EXPECT_TRUE(moved_stream.owns());
  EXPECT_EQ(moved_stream.get(), raw_handle);

  baryte::CudaStream default_s = baryte::CudaStream::default_stream();
  EXPECT_FALSE(default_s.owns());
  EXPECT_EQ(default_s.get(), nullptr);

  baryte::CudaStream non_owning = baryte::CudaStream::wrap_non_owning(raw_handle);
  EXPECT_FALSE(non_owning.owns());
  EXPECT_EQ(non_owning.get(), raw_handle);

  baryte::CudaEvent start;
  baryte::CudaEvent stop;
  start.record(moved_stream.get());
  stop.record(moved_stream.get());
  stop.synchronize();
  EXPECT_TRUE(stop.query());

  const float elapsed = baryte::CudaEvent::elapsed_ms(start, stop);
  EXPECT_GE(elapsed, 0.0f);
}

TEST(CudaMemoryTest, DeviceAndPinnedRoundTrip) {
  constexpr std::size_t kCount = 4096;
  constexpr std::size_t kBytes = kCount * sizeof(float);

  baryte::PinnedBuffer pinned_src(kBytes);
  baryte::PinnedBuffer pinned_dst(kBytes);
  ASSERT_EQ(pinned_src.size_bytes(), kBytes);
  ASSERT_FALSE(pinned_src.empty());

  auto* src_ptr = pinned_src.data_as<float>();
  auto* dst_ptr = pinned_dst.data_as<float>();
  for (std::size_t i = 0; i < kCount; ++i) {
    src_ptr[i] = static_cast<float>(i) * 0.5f - 3.0f;
    dst_ptr[i] = -1.0f;
  }

  baryte::DeviceBuffer dev_buf(kBytes);
  baryte::CudaStream stream;
  dev_buf.zero_async(stream.get());
  stream.synchronize();

  // Synchronous round-trip
  dev_buf.copy_from_host(src_ptr, kBytes);
  std::vector<float> host_sync(kCount, 0.0f);
  dev_buf.copy_to_host(host_sync.data(), kBytes);
  for (std::size_t i = 0; i < kCount; ++i) {
    EXPECT_FLOAT_EQ(host_sync[i], src_ptr[i]);
  }

  // Move semantics check
  baryte::DeviceBuffer moved_dev(std::move(dev_buf));
  EXPECT_TRUE(dev_buf.empty());
  EXPECT_EQ(dev_buf.data(), nullptr);
  EXPECT_EQ(moved_dev.size_bytes(), kBytes);

  // Asynchronous round-trip using pinned buffers
  moved_dev.zero_async(stream.get());
  moved_dev.copy_from_host_async(pinned_src.data(), kBytes, stream.get());
  moved_dev.copy_to_host_async(pinned_dst.data(), kBytes, stream.get());
  stream.synchronize();

  for (std::size_t i = 0; i < kCount; ++i) {
    EXPECT_FLOAT_EQ(dst_ptr[i], src_ptr[i]);
  }

  // Bounds-check exception on oversized copy
  EXPECT_THROW(moved_dev.copy_from_host(src_ptr, kBytes + sizeof(float)), std::runtime_error);
  EXPECT_THROW(moved_dev.copy_to_host(dst_ptr, kBytes + sizeof(float)), std::runtime_error);
}

TEST(CudaKernelSmokeTest, VectorAddNonPowerOfTwo) {
  constexpr int kN = 100003;
  constexpr std::size_t kBytes = static_cast<std::size_t>(kN) * sizeof(float);

  std::vector<float> h_a(kN);
  std::vector<float> h_b(kN);
  std::vector<float> h_c(kN, 0.0f);
  for (int i = 0; i < kN; ++i) {
    h_a[i] = static_cast<float>((i * 7) % 101) * 0.25f;
    h_b[i] = static_cast<float>((i * 13) % 89) * -0.125f;
  }

  baryte::DeviceBuffer d_a(kBytes);
  baryte::DeviceBuffer d_b(kBytes);
  baryte::DeviceBuffer d_c(kBytes);
  baryte::CudaStream stream;

  d_a.copy_from_host_async(h_a.data(), kBytes, stream.get());
  d_b.copy_from_host_async(h_b.data(), kBytes, stream.get());

  constexpr int kThreads = 256;
  const int blocks = (kN + kThreads - 1) / kThreads;
  vector_add_kernel<<<blocks, kThreads, 0, stream.get()>>>(
      d_a.data_as<float>(), d_b.data_as<float>(), d_c.data_as<float>(), kN);
  BARYTE_CUDA_CHECK_LAST();

  d_c.copy_to_host_async(h_c.data(), kBytes, stream.get());
  stream.synchronize();

  for (int i = 0; i < kN; ++i) {
    const float expected = h_a[i] + h_b[i];
    EXPECT_NEAR(h_c[i], expected, 1e-6f) << "mismatch at index " << i;
  }
}
