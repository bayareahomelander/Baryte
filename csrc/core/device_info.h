#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace baryte {

struct DeviceInfo {
  int device_id{0};
  std::string name;
  int compute_major{0};
  int compute_minor{0};

  std::size_t total_global_mem_bytes{0};
  std::size_t free_global_mem_bytes{0};

  int multiprocessor_count{0};
  int max_threads_per_sm{0};
  int max_threads_per_block{0};
  int warp_size{0};

  std::size_t shared_mem_per_block{0};
  std::size_t shared_mem_per_sm{0};
  int registers_per_block{0};
  int registers_per_sm{0};

  int l2_cache_bytes{0};
  int memory_bus_width_bits{0};
  int memory_clock_khz{0};
  int core_clock_khz{0};
  double peak_memory_bandwidth_gbps{0.0};

  int driver_version{0};
  int runtime_version{0};
};

/**
 * @brief Returns the number of CUDA-capable devices visible to the process.
 */
int get_device_count();

/**
 * @brief Queries hardware properties and live memory availability for `device_id`.
 */
DeviceInfo query_device_info(int device_id = 0);

/**
 * @brief Queries all visible CUDA devices in index order `[0, count)`.
 */
std::vector<DeviceInfo> query_all_devices();

/**
 * @brief Formats a CUDA encoded version integer (e.g. `12040 -> "12.4"`).
 */
std::string format_cuda_version(int encoded_version);

/**
 * @brief Formats `DeviceInfo` as a human-readable multi-line report.
 */
std::string format_device_info(const DeviceInfo& info);

}  // namespace baryte
