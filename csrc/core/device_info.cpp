#include "core/device_info.h"

#include <cuda_runtime.h>

#include <iomanip>
#include <sstream>

#include "core/cuda_check.h"

namespace baryte {
namespace {

class ScopedDeviceGuard {
 public:
  explicit ScopedDeviceGuard(int target_device) {
    BARYTE_CUDA_CHECK(cudaGetDevice(&prev_device_));
    if (prev_device_ != target_device) {
      BARYTE_CUDA_CHECK(cudaSetDevice(target_device));
      switched_ = true;
    }
  }

  ScopedDeviceGuard(const ScopedDeviceGuard&) = delete;
  ScopedDeviceGuard& operator=(const ScopedDeviceGuard&) = delete;

  ~ScopedDeviceGuard() noexcept {
    if (switched_) {
      // Best-effort restore on scope exit; avoid throwing from destructor.
      (void)cudaSetDevice(prev_device_);
    }
  }

 private:
  int prev_device_{0};
  bool switched_{false};
};

int get_attribute(cudaDeviceAttr attr, int device_id) {
  int value = 0;
  BARYTE_CUDA_CHECK(cudaDeviceGetAttribute(&value, attr, device_id));
  return value;
}

}  // namespace

int get_device_count() {
  int count = 0;
  BARYTE_CUDA_CHECK(cudaGetDeviceCount(&count));
  return count;
}

DeviceInfo query_device_info(int device_id) {
  const int count = get_device_count();
  BARYTE_CHECK(count > 0, "No CUDA-capable devices detected");
  BARYTE_CHECK(device_id >= 0 && device_id < count, "CUDA device_id out of range");

  cudaDeviceProp prop{};
  BARYTE_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

  std::size_t free_mem = 0;
  std::size_t total_mem = 0;
  {
    ScopedDeviceGuard guard(device_id);
    BARYTE_CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
  }

  int driver_version = 0;
  int runtime_version = 0;
  BARYTE_CUDA_CHECK(cudaDriverGetVersion(&driver_version));
  BARYTE_CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));

  DeviceInfo info{};
  info.device_id = device_id;
  info.name = prop.name;
  info.compute_major = prop.major;
  info.compute_minor = prop.minor;
  info.total_global_mem_bytes = total_mem != 0 ? total_mem : prop.totalGlobalMem;
  info.free_global_mem_bytes = free_mem;
  info.multiprocessor_count = prop.multiProcessorCount;
  info.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
  info.max_threads_per_block = prop.maxThreadsPerBlock;
  info.warp_size = prop.warpSize;
  info.shared_mem_per_block = prop.sharedMemPerBlock;
  info.shared_mem_per_sm = static_cast<std::size_t>(
      get_attribute(cudaDevAttrMaxSharedMemoryPerMultiprocessor, device_id));
  info.registers_per_block = prop.regsPerBlock;
  info.registers_per_sm =
      get_attribute(cudaDevAttrMaxRegistersPerMultiprocessor, device_id);
  info.l2_cache_bytes = prop.l2CacheSize;
  info.memory_bus_width_bits = prop.memoryBusWidth;
  info.memory_clock_khz = get_attribute(cudaDevAttrMemoryClockRate, device_id);
  info.core_clock_khz = get_attribute(cudaDevAttrClockRate, device_id);

  // DDR transfer rate = 2 * memory_clock_khz * 1e3 transfers/s; bytes/s = transfers/s * (bus_bits / 8).
  // Dividing by 1e9 yields GB/s: (memory_clock_khz * memory_bus_width_bits) / 4.0e6.
  info.peak_memory_bandwidth_gbps =
      (static_cast<double>(info.memory_clock_khz) *
       static_cast<double>(info.memory_bus_width_bits)) /
      4.0e6;

  info.driver_version = driver_version;
  info.runtime_version = runtime_version;
  return info;
}

std::vector<DeviceInfo> query_all_devices() {
  const int count = get_device_count();
  std::vector<DeviceInfo> devices;
  devices.reserve(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    devices.push_back(query_device_info(i));
  }
  return devices;
}

std::string format_cuda_version(int encoded_version) {
  const int major = encoded_version / 1000;
  const int minor = (encoded_version % 1000) / 10;
  std::ostringstream oss;
  oss << major << "." << minor;
  return oss.str();
}

std::string format_device_info(const DeviceInfo& info) {
  const double total_mib = static_cast<double>(info.total_global_mem_bytes) / (1024.0 * 1024.0);
  const double free_mib = static_cast<double>(info.free_global_mem_bytes) / (1024.0 * 1024.0);
  const double total_gib = static_cast<double>(info.total_global_mem_bytes) / (1024.0 * 1024.0 * 1024.0);
  const double l2_mib = static_cast<double>(info.l2_cache_bytes) / (1024.0 * 1024.0);
  const double smem_block_kib = static_cast<double>(info.shared_mem_per_block) / 1024.0;
  const double smem_sm_kib = static_cast<double>(info.shared_mem_per_sm) / 1024.0;
  const double mem_clock_mhz = static_cast<double>(info.memory_clock_khz) / 1000.0;
  const double core_clock_mhz = static_cast<double>(info.core_clock_khz) / 1000.0;

  std::ostringstream oss;
  oss << std::fixed;
  oss << "Device " << info.device_id << ": " << info.name << '\n'
      << "  Compute Capability : SM " << info.compute_major << "." << info.compute_minor << '\n'
      << "  VRAM               : " << std::setprecision(1) << total_mib << " MiB ("
      << std::setprecision(2) << total_gib << " GiB) total, " << std::setprecision(1) << free_mib
      << " MiB free\n"
      << "  SMs / Threads      : " << info.multiprocessor_count << " SMs, "
      << info.max_threads_per_sm << " max threads/SM, " << info.max_threads_per_block
      << " max threads/block, warp " << info.warp_size << '\n'
      << "  Shared Mem / Regs  : " << std::setprecision(1) << smem_block_kib << " KiB/block, "
      << smem_sm_kib << " KiB/SM; " << info.registers_per_block << " regs/block, "
      << info.registers_per_sm << " regs/SM\n"
      << "  L2 Cache           : " << std::setprecision(2) << l2_mib << " MiB ("
      << info.l2_cache_bytes << " bytes)\n"
      << "  Memory Subsystem   : " << info.memory_bus_width_bits << "-bit @ "
      << std::setprecision(1) << mem_clock_mhz << " MHz (core " << core_clock_mhz << " MHz)\n"
      << "  Theoretical Peak BW: " << std::setprecision(2) << info.peak_memory_bandwidth_gbps
      << " GB/s\n"
      << "  CUDA Driver/Runtime: " << format_cuda_version(info.driver_version) << " / "
      << format_cuda_version(info.runtime_version) << '\n';
  return oss.str();
}

}  // namespace baryte
