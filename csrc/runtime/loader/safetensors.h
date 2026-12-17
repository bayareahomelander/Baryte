#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/tensor_view.h"
#include "runtime/loader/mmap_file.h"

namespace baryte {

/**
 * @brief Zero-copy parser and tensor index for a single `.safetensors` file.
 */
class SafetensorsFile {
 public:
  static constexpr std::uint64_t kMaxHeaderBytes = 100'000'000ULL;

  SafetensorsFile() noexcept = default;
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;

  SafetensorsFile(SafetensorsFile&&) noexcept = default;
  SafetensorsFile& operator=(SafetensorsFile&&) noexcept = default;
  ~SafetensorsFile() noexcept = default;

  [[nodiscard]] static SafetensorsFile open(const std::filesystem::path& path);

  [[nodiscard]] bool has_tensor(std::string_view name) const;
  [[nodiscard]] const HostTensorView& get_tensor(std::string_view name) const;
  [[nodiscard]] std::vector<std::string> tensor_names() const;

  [[nodiscard]] std::size_t num_tensors() const noexcept { return tensors_.size(); }
  [[nodiscard]] const std::unordered_map<std::string, std::string>& metadata() const noexcept {
    return metadata_;
  }
  [[nodiscard]] const std::filesystem::path& path() const noexcept { return mmap_.path(); }
  [[nodiscard]] std::size_t file_size_bytes() const noexcept { return mmap_.size_bytes(); }

 private:
  MmapFile mmap_;
  std::unordered_map<std::string, HostTensorView> tensors_;
  std::unordered_map<std::string, std::string> metadata_;
};

/**
 * @brief Unified tensor registry across single-file or sharded `.safetensors` checkpoints.
 */
class SafetensorsRegistry {
 public:
  SafetensorsRegistry() noexcept = default;
  SafetensorsRegistry(const SafetensorsRegistry&) = delete;
  SafetensorsRegistry& operator=(const SafetensorsRegistry&) = delete;

  SafetensorsRegistry(SafetensorsRegistry&&) noexcept = default;
  SafetensorsRegistry& operator=(SafetensorsRegistry&&) noexcept = default;
  ~SafetensorsRegistry() noexcept = default;

  [[nodiscard]] static SafetensorsRegistry open_file(const std::filesystem::path& path);
  [[nodiscard]] static SafetensorsRegistry open_index(const std::filesystem::path& index_json_path);
  [[nodiscard]] static SafetensorsRegistry open_dir(const std::filesystem::path& dir_path);

  [[nodiscard]] bool has_tensor(std::string_view name) const;
  [[nodiscard]] const HostTensorView& get_tensor(std::string_view name) const;
  [[nodiscard]] std::vector<std::string> tensor_names() const;

  [[nodiscard]] std::size_t num_tensors() const noexcept { return index_.size(); }
  [[nodiscard]] std::size_t num_shards() const noexcept { return shards_.size(); }
  [[nodiscard]] std::size_t total_tensor_bytes() const noexcept;
  [[nodiscard]] std::optional<std::string> metadata_value(std::string_view key) const;

 private:
  std::vector<std::unique_ptr<SafetensorsFile>> shards_;
  std::unordered_map<std::string, const HostTensorView*> index_;
};

}  // namespace baryte
