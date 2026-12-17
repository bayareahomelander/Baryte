#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace baryte::json {

class JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::unordered_map<std::string, JsonValue>;

/**
 * @brief Minimal strict RFC-8259 JSON value preserving exact 64-bit integer precision.
 */
class JsonValue {
 public:
  using Variant = std::variant<std::nullptr_t, bool, std::int64_t, std::uint64_t, double,
                               std::string, JsonArray, JsonObject>;

  JsonValue() noexcept : storage_(nullptr) {}
  explicit JsonValue(std::nullptr_t) noexcept : storage_(nullptr) {}
  explicit JsonValue(bool v) noexcept : storage_(v) {}
  explicit JsonValue(std::int64_t v) noexcept : storage_(v) {}
  explicit JsonValue(std::uint64_t v) noexcept : storage_(v) {}
  explicit JsonValue(double v) noexcept : storage_(v) {}
  explicit JsonValue(std::string v) noexcept : storage_(std::move(v)) {}
  explicit JsonValue(JsonArray v) noexcept : storage_(std::move(v)) {}
  explicit JsonValue(JsonObject v) noexcept : storage_(std::move(v)) {}

  [[nodiscard]] bool is_null() const noexcept {
    return std::holds_alternative<std::nullptr_t>(storage_);
  }
  [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(storage_); }
  [[nodiscard]] bool is_int() const noexcept {
    return std::holds_alternative<std::int64_t>(storage_);
  }
  [[nodiscard]] bool is_uint() const noexcept {
    return std::holds_alternative<std::uint64_t>(storage_);
  }
  [[nodiscard]] bool is_number() const noexcept {
    return is_int() || is_uint() || std::holds_alternative<double>(storage_);
  }
  [[nodiscard]] bool is_string() const noexcept {
    return std::holds_alternative<std::string>(storage_);
  }
  [[nodiscard]] bool is_array() const noexcept {
    return std::holds_alternative<JsonArray>(storage_);
  }
  [[nodiscard]] bool is_object() const noexcept {
    return std::holds_alternative<JsonObject>(storage_);
  }

  [[nodiscard]] bool as_bool() const;
  [[nodiscard]] std::int64_t as_int64() const;
  [[nodiscard]] std::uint64_t as_uint64() const;
  [[nodiscard]] double as_double() const;
  [[nodiscard]] const std::string& as_string() const;
  [[nodiscard]] const JsonArray& as_array() const;
  [[nodiscard]] const JsonObject& as_object() const;

  [[nodiscard]] bool contains(std::string_view key) const;
  [[nodiscard]] const JsonValue& at(std::string_view key) const;

 private:
  Variant storage_;
};

/**
 * @brief Parses strict RFC-8259 JSON text into a `JsonValue`.
 */
[[nodiscard]] JsonValue parse_json(std::string_view text);

}  // namespace baryte::json
