#include "runtime/loader/safetensors.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

#include "runtime/loader/json_lite.h"

namespace baryte {
namespace {

std::uint64_t read_u64_le(const std::uint8_t* ptr) noexcept {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<std::uint64_t>(ptr[i]) << (8 * i);
  }
  return v;
}

std::string read_text_file(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("Failed to open file '" + path.string() + "'");
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

std::filesystem::path resolve_shard_path_within_dir(const std::filesystem::path& base_dir,
                                                    std::string_view shard_rel) {
  if (shard_rel.empty() || shard_rel.find('\0') != std::string_view::npos) {
    throw std::runtime_error("Safetensors index contains empty or invalid shard path");
  }

  const std::filesystem::path rel_path(shard_rel);
  if (rel_path.is_absolute() || rel_path.has_root_name() || rel_path.has_root_directory()) {
    throw std::runtime_error("Safetensors index shard path escapes model directory: '" +
                             std::string(shard_rel) + "'");
  }

  const std::filesystem::path normalized_rel = rel_path.lexically_normal();
  if (normalized_rel.empty() || normalized_rel == ".") {
    throw std::runtime_error("Safetensors index shard path is invalid: '" +
                             std::string(shard_rel) + "'");
  }
  for (const auto& part : rel_path) {
    if (part == "..") {
      throw std::runtime_error("Safetensors index shard path escapes model directory: '" +
                               std::string(shard_rel) + "'");
    }
  }
  for (const auto& part : normalized_rel) {
    if (part == "..") {
      throw std::runtime_error("Safetensors index shard path escapes model directory: '" +
                               std::string(shard_rel) + "'");
    }
  }

  const std::filesystem::path effective_base =
      base_dir.empty() ? std::filesystem::current_path() : base_dir;
  const std::filesystem::path canonical_base = std::filesystem::weakly_canonical(effective_base);
  const std::filesystem::path candidate = effective_base / rel_path;
  const std::filesystem::path canonical_candidate = std::filesystem::weakly_canonical(candidate);

  const std::filesystem::path rel_from_base =
      canonical_candidate.lexically_relative(canonical_base);
  if (rel_from_base.empty() || rel_from_base == "." || rel_from_base.is_absolute() ||
      *rel_from_base.begin() == "..") {
    throw std::runtime_error("Safetensors index shard path escapes model directory: '" +
                             std::string(shard_rel) + "'");
  }
  return canonical_candidate;
}

}  // namespace

SafetensorsFile SafetensorsFile::open(const std::filesystem::path& path) {
  SafetensorsFile file;
  file.mmap_ = MmapFile::open_read_only(path);

  const std::uint64_t total_size = static_cast<std::uint64_t>(file.mmap_.size_bytes());
  if (total_size < 8ULL) {
    throw std::runtime_error("Safetensors file smaller than 8-byte header length: '" +
                             path.string() + "'");
  }

  const std::uint64_t header_len = read_u64_le(file.mmap_.data());
  if (header_len == 0 || header_len > kMaxHeaderBytes) {
    throw std::runtime_error("Invalid safetensors header length in '" + path.string() + "'");
  }
  if (header_len > total_size - 8ULL) {
    throw std::runtime_error("Safetensors header length exceeds file size in '" + path.string() +
                             "'");
  }

  const std::uint64_t data_base_offset = 8ULL + header_len;
  const std::uint64_t data_region_bytes = total_size - data_base_offset;
  const std::string_view header_json(
      reinterpret_cast<const char*>(file.mmap_.data() + 8ULL),
      static_cast<std::size_t>(header_len));

  const json::JsonValue root = json::parse_json(header_json);
  const auto& obj = root.as_object();

  for (const auto& [key, entry] : obj) {
    if (key == "__metadata__") {
      if (!entry.is_object()) {
        throw std::runtime_error("Safetensors __metadata__ must be a JSON object");
      }
      for (const auto& [mk, mv] : entry.as_object()) {
        if (mv.is_string()) {
          file.metadata_.emplace(mk, mv.as_string());
        }
      }
      continue;
    }

    if (!entry.is_object()) {
      throw std::runtime_error("Safetensors tensor entry '" + key + "' must be a JSON object");
    }

    const DType dtype = parse_safetensors_dtype(entry.at("dtype").as_string());

    const auto& shape_arr = entry.at("shape").as_array();
    std::vector<std::int64_t> shape;
    shape.reserve(shape_arr.size());
    for (const auto& dim_val : shape_arr) {
      const std::int64_t dim = dim_val.as_int64();
      if (dim < 0) {
        throw std::runtime_error("Negative dimension in safetensors tensor '" + key + "'");
      }
      shape.push_back(dim);
    }

    const auto& offsets_arr = entry.at("data_offsets").as_array();
    if (offsets_arr.size() != 2) {
      throw std::runtime_error("Safetensors tensor '" + key + "' data_offsets must have 2 elements");
    }
    const std::uint64_t begin = offsets_arr[0].as_uint64();
    const std::uint64_t end = offsets_arr[1].as_uint64();
    if (begin > end || end > data_region_bytes) {
      throw std::runtime_error("Out-of-bounds data_offsets in safetensors tensor '" + key + "'");
    }

    HostTensorView view;
    view.name = key;
    view.dtype = dtype;
    view.shape = std::move(shape);

    const std::uint64_t numel_u64 = static_cast<std::uint64_t>(view.numel());
    const std::uint64_t elem_bytes = static_cast<std::uint64_t>(dtype_size_bytes(dtype));
    if (elem_bytes > 0 && numel_u64 > (std::numeric_limits<std::uint64_t>::max)() / elem_bytes) {
      throw std::runtime_error("Byte size overflow for safetensors tensor '" + key + "'");
    }
    const std::uint64_t expected_nbytes = numel_u64 * elem_bytes;
    const std::uint64_t actual_nbytes = end - begin;
    if (actual_nbytes != expected_nbytes) {
      std::ostringstream oss;
      oss << "Tensor '" << key << "' byte length mismatch: data_offsets span " << actual_nbytes
          << " bytes, shape*dtype requires " << expected_nbytes << " bytes";
      throw std::runtime_error(oss.str());
    }

    view.nbytes = static_cast<std::size_t>(actual_nbytes);
    view.data = file.mmap_.data() + static_cast<std::size_t>(data_base_offset + begin);
    file.tensors_.emplace(key, std::move(view));
  }

  return file;
}

bool SafetensorsFile::has_tensor(std::string_view name) const {
  return tensors_.find(std::string(name)) != tensors_.end();
}

const HostTensorView& SafetensorsFile::get_tensor(std::string_view name) const {
  const auto it = tensors_.find(std::string(name));
  if (it == tensors_.end()) {
    throw std::runtime_error("Tensor '" + std::string(name) + "' not found in '" +
                             mmap_.path().string() + "'");
  }
  return it->second;
}

std::vector<std::string> SafetensorsFile::tensor_names() const {
  std::vector<std::string> names;
  names.reserve(tensors_.size());
  for (const auto& [name, _] : tensors_) {
    names.push_back(name);
  }
  std::sort(names.begin(), names.end());
  return names;
}

SafetensorsRegistry SafetensorsRegistry::open_file(const std::filesystem::path& path) {
  SafetensorsRegistry reg;
  auto shard = std::make_unique<SafetensorsFile>(SafetensorsFile::open(path));
  for (const auto& name : shard->tensor_names()) {
    reg.index_.emplace(name, &shard->get_tensor(name));
  }
  reg.shards_.push_back(std::move(shard));
  return reg;
}

SafetensorsRegistry SafetensorsRegistry::open_index(const std::filesystem::path& index_json_path) {
  const std::string text = read_text_file(index_json_path);
  const json::JsonValue root = json::parse_json(text);
  const auto& weight_map = root.at("weight_map").as_object();
  if (weight_map.empty()) {
    throw std::runtime_error("Safetensors index '" + index_json_path.string() +
                             "' has an empty weight_map");
  }

  const std::filesystem::path base_dir = index_json_path.parent_path();
  std::set<std::string> unique_shard_names;
  for (const auto& [tensor_name, shard_val] : weight_map) {
    (void)tensor_name;
    unique_shard_names.insert(shard_val.as_string());
  }

  SafetensorsRegistry reg;
  std::unordered_map<std::string, const SafetensorsFile*> shard_by_name;
  for (const auto& shard_rel : unique_shard_names) {
    const std::filesystem::path shard_path = resolve_shard_path_within_dir(base_dir, shard_rel);
    auto shard = std::make_unique<SafetensorsFile>(SafetensorsFile::open(shard_path));
    shard_by_name.emplace(shard_rel, shard.get());
    reg.shards_.push_back(std::move(shard));
  }

  for (const auto& [tensor_name, shard_val] : weight_map) {
    const std::string& shard_rel = shard_val.as_string();
    const SafetensorsFile* shard = shard_by_name.at(shard_rel);
    if (!shard->has_tensor(tensor_name)) {
      throw std::runtime_error("Index references tensor '" + tensor_name + "' in shard '" +
                               shard_rel + "', but shard does not contain it");
    }
    const auto [_, inserted] = reg.index_.emplace(tensor_name, &shard->get_tensor(tensor_name));
    if (!inserted) {
      throw std::runtime_error("Duplicate tensor '" + tensor_name + "' in safetensors index");
    }
  }

  return reg;
}

SafetensorsRegistry SafetensorsRegistry::open_dir(const std::filesystem::path& dir_path) {
  if (!std::filesystem::is_directory(dir_path)) {
    throw std::runtime_error("Model directory does not exist: '" + dir_path.string() + "'");
  }

  const std::filesystem::path index_path = dir_path / "model.safetensors.index.json";
  if (std::filesystem::is_regular_file(index_path)) {
    return open_index(index_path);
  }

  const std::filesystem::path single_path = dir_path / "model.safetensors";
  if (std::filesystem::is_regular_file(single_path)) {
    return open_file(single_path);
  }

  std::vector<std::filesystem::path> shard_paths;
  for (const auto& entry : std::filesystem::directory_iterator(dir_path)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string fname = entry.path().filename().string();
    if (fname.rfind("model-", 0) == 0 && entry.path().extension() == ".safetensors") {
      shard_paths.push_back(entry.path());
    }
  }
  std::sort(shard_paths.begin(), shard_paths.end());

  if (shard_paths.empty()) {
    throw std::runtime_error("No safetensors model files found in '" + dir_path.string() + "'");
  }

  SafetensorsRegistry reg;
  for (const auto& shard_path : shard_paths) {
    auto shard = std::make_unique<SafetensorsFile>(SafetensorsFile::open(shard_path));
    for (const auto& name : shard->tensor_names()) {
      const auto [_, inserted] = reg.index_.emplace(name, &shard->get_tensor(name));
      if (!inserted) {
        throw std::runtime_error("Duplicate tensor '" + name + "' across shards in '" +
                                 dir_path.string() + "'");
      }
    }
    reg.shards_.push_back(std::move(shard));
  }
  return reg;
}

bool SafetensorsRegistry::has_tensor(std::string_view name) const {
  return index_.find(std::string(name)) != index_.end();
}

const HostTensorView& SafetensorsRegistry::get_tensor(std::string_view name) const {
  const auto it = index_.find(std::string(name));
  if (it == index_.end()) {
    throw std::runtime_error("Tensor '" + std::string(name) + "' not found in registry");
  }
  return *(it->second);
}

std::vector<std::string> SafetensorsRegistry::tensor_names() const {
  std::vector<std::string> names;
  names.reserve(index_.size());
  for (const auto& [name, _] : index_) {
    names.push_back(name);
  }
  std::sort(names.begin(), names.end());
  return names;
}

std::size_t SafetensorsRegistry::total_tensor_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& [_, view] : index_) {
    total += view->nbytes;
  }
  return total;
}

std::optional<std::string> SafetensorsRegistry::metadata_value(std::string_view key) const {
  const std::string key_str(key);
  std::optional<std::string> result;
  for (const auto& shard : shards_) {
    const auto& meta = shard->metadata();
    const auto it = meta.find(key_str);
    if (it == meta.end()) {
      continue;
    }
    if (!result.has_value()) {
      result = it->second;
    } else if (*result != it->second) {
      throw std::runtime_error("Conflicting safetensors __metadata__ value for key '" + key_str +
                               "' across shards");
    }
  }
  return result;
}

}  // namespace baryte
