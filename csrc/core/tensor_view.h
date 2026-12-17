#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace baryte {

enum class DType : std::uint8_t {
  F16,
  BF16,
  F32,
  F64,
  I8,
  I16,
  I32,
  I64,
  U8,
  U16,
  U32,
  U64,
  Bool,
};

[[nodiscard]] inline std::size_t dtype_size_bytes(DType dtype) {
  switch (dtype) {
    case DType::I8:
    case DType::U8:
    case DType::Bool:
      return 1;
    case DType::F16:
    case DType::BF16:
    case DType::I16:
    case DType::U16:
      return 2;
    case DType::F32:
    case DType::I32:
    case DType::U32:
      return 4;
    case DType::F64:
    case DType::I64:
    case DType::U64:
      return 8;
  }
  throw std::runtime_error("Unknown DType value");
}

[[nodiscard]] inline const char* dtype_name(DType dtype) noexcept {
  switch (dtype) {
    case DType::F16:
      return "F16";
    case DType::BF16:
      return "BF16";
    case DType::F32:
      return "F32";
    case DType::F64:
      return "F64";
    case DType::I8:
      return "I8";
    case DType::I16:
      return "I16";
    case DType::I32:
      return "I32";
    case DType::I64:
      return "I64";
    case DType::U8:
      return "U8";
    case DType::U16:
      return "U16";
    case DType::U32:
      return "U32";
    case DType::U64:
      return "U64";
    case DType::Bool:
      return "BOOL";
  }
  return "UNKNOWN";
}

[[nodiscard]] inline DType parse_safetensors_dtype(std::string_view s) {
  if (s == "F16") return DType::F16;
  if (s == "BF16") return DType::BF16;
  if (s == "F32") return DType::F32;
  if (s == "F64") return DType::F64;
  if (s == "I8") return DType::I8;
  if (s == "I16") return DType::I16;
  if (s == "I32") return DType::I32;
  if (s == "I64") return DType::I64;
  if (s == "U8") return DType::U8;
  if (s == "U16") return DType::U16;
  if (s == "U32") return DType::U32;
  if (s == "U64") return DType::U64;
  if (s == "BOOL") return DType::Bool;
  throw std::runtime_error("Unsupported safetensors dtype: '" + std::string(s) + "'");
}

/**
 * @brief Non-owning read-only view into memory-mapped host tensor storage.
 */
struct HostTensorView {
  std::string name;
  DType dtype{DType::F16};
  std::vector<std::int64_t> shape;
  const std::uint8_t* data{nullptr};
  std::size_t nbytes{0};

  [[nodiscard]] std::int64_t numel() const {
    std::int64_t total = 1;
    for (const std::int64_t dim : shape) {
      if (dim < 0) {
        throw std::runtime_error("Negative tensor dimension in '" + name + "'");
      }
      if (dim == 0) {
        return 0;
      }
      if (total > (std::numeric_limits<std::int64_t>::max)() / dim) {
        throw std::runtime_error("Tensor numel overflow in '" + name + "'");
      }
      total *= dim;
    }
    return total;
  }

  [[nodiscard]] int ndim() const noexcept { return static_cast<int>(shape.size()); }

  template <typename T>
  [[nodiscard]] const T* data_as() const noexcept {
    return reinterpret_cast<const T*>(data);
  }

  [[nodiscard]] bool valid() const noexcept { return nbytes == 0 || data != nullptr; }
};

}  // namespace baryte
