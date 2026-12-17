#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace baryte {

/**
 * @brief Cross-platform move-only RAII read-only memory-mapped file.
 */
class MmapFile {
 public:
  MmapFile() noexcept = default;
  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;

  MmapFile(MmapFile&& other) noexcept;
  MmapFile& operator=(MmapFile&& other) noexcept;
  ~MmapFile() noexcept;

  [[nodiscard]] static MmapFile open_read_only(const std::filesystem::path& path);

  void reset() noexcept;

  [[nodiscard]] const std::uint8_t* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size_bytes() const noexcept { return size_bytes_; }
  [[nodiscard]] bool empty() const noexcept { return size_bytes_ == 0; }
  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
  const std::uint8_t* data_{nullptr};
  std::size_t size_bytes_{0};
#ifdef _WIN32
  void* file_handle_{nullptr};
  void* mapping_handle_{nullptr};
#else
  int fd_{-1};
#endif
};

}  // namespace baryte
