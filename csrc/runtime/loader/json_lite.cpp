#include "runtime/loader/json_lite.h"

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace baryte::json {
namespace {

constexpr int kMaxDepth = 128;

class Parser {
 public:
  explicit Parser(std::string_view text) noexcept : text_(text) {}

  JsonValue parse() {
    skip_whitespace();
    JsonValue root = parse_value(0);
    skip_whitespace();
    if (pos_ != text_.size()) {
      fail("unexpected trailing token");
    }
    return root;
  }

 private:
  void skip_whitespace() noexcept {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  [[noreturn]] void fail(const std::string& msg) const {
    std::ostringstream oss;
    oss << "JSON parse error at offset " << pos_ << ": " << msg;
    throw std::runtime_error(oss.str());
  }

  char peek() const {
    if (pos_ >= text_.size()) {
      fail("unexpected end of input");
    }
    return text_[pos_];
  }

  char take() {
    const char c = peek();
    ++pos_;
    return c;
  }

  void expect(char expected) {
    const char c = take();
    if (c != expected) {
      std::ostringstream oss;
      oss << "expected '" << expected << "', got '" << c << "'";
      fail(oss.str());
    }
  }

  JsonValue parse_value(int depth) {
    if (depth > kMaxDepth) {
      fail("maximum nesting depth exceeded");
    }
    skip_whitespace();
    const char c = peek();
    switch (c) {
      case 'n':
        return parse_null();
      case 't':
      case 'f':
        return parse_bool();
      case '"':
        return JsonValue(parse_string());
      case '[':
        return parse_array(depth + 1);
      case '{':
        return parse_object(depth + 1);
      default:
        if (c == '-' || (c >= '0' && c <= '9')) {
          return parse_number();
        }
        fail(std::string("unexpected character '") + c + "'");
    }
  }

  JsonValue parse_null() {
    if (text_.substr(pos_, 4) != "null") {
      fail("invalid literal (expected null)");
    }
    pos_ += 4;
    return JsonValue(nullptr);
  }

  JsonValue parse_bool() {
    if (text_.substr(pos_, 4) == "true") {
      pos_ += 4;
      return JsonValue(true);
    }
    if (text_.substr(pos_, 5) == "false") {
      pos_ += 5;
      return JsonValue(false);
    }
    fail("invalid boolean literal");
  }

  std::uint16_t parse_hex4() {
    if (pos_ + 4 > text_.size()) {
      fail("truncated \\uXXXX escape");
    }
    std::uint16_t val = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[pos_++];
      val <<= 4;
      if (c >= '0' && c <= '9') {
        val |= static_cast<std::uint16_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        val |= static_cast<std::uint16_t>(10 + (c - 'a'));
      } else if (c >= 'A' && c <= 'F') {
        val |= static_cast<std::uint16_t>(10 + (c - 'A'));
      } else {
        fail("invalid hex digit in \\uXXXX escape");
      }
    }
    return val;
  }

  static void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7FU) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
      out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
      out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
      out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (pos_ < text_.size()) {
      const char c = text_[pos_++];
      if (c == '"') {
        return out;
      }
      if (static_cast<unsigned char>(c) < 0x20U) {
        fail("unescaped control character in string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      const char esc = take();
      switch (esc) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          const std::uint16_t hi = parse_hex4();
          std::uint32_t cp = hi;
          if (hi >= 0xD800U && hi <= 0xDBFFU) {
            if (pos_ + 2 > text_.size() || text_[pos_] != '\\' || text_[pos_ + 1] != 'u') {
              fail("unpaired high UTF-16 surrogate in string");
            }
            pos_ += 2;
            const std::uint16_t lo = parse_hex4();
            if (lo < 0xDC00U || lo > 0xDFFFU) {
              fail("invalid low UTF-16 surrogate in string");
            }
            cp = 0x10000U +
                 ((static_cast<std::uint32_t>(hi - 0xD800U) << 10) |
                  static_cast<std::uint32_t>(lo - 0xDC00U));
          } else if (hi >= 0xDC00U && hi <= 0xDFFFU) {
            fail("unexpected low UTF-16 surrogate in string");
          }
          append_utf8(out, cp);
          break;
        }
        default:
          fail(std::string("invalid escape sequence \\") + esc);
      }
    }
    fail("unterminated string literal");
  }

  JsonValue parse_number() {
    const std::size_t start = pos_;
    if (text_[pos_] == '-') {
      ++pos_;
    }
    if (pos_ >= text_.size()) {
      fail("invalid number");
    }
    if (text_[pos_] == '0') {
      ++pos_;
      if (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
        fail("leading zero in JSON number");
      }
    } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
        ++pos_;
      }
    } else {
      fail("expected digit in JSON number");
    }

    bool is_float = false;
    if (pos_ < text_.size() && text_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') {
        fail("expected digit after decimal point");
      }
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
        ++pos_;
      }
    }

    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) {
        ++pos_;
      }
      if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') {
        fail("expected digit in exponent");
      }
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
        ++pos_;
      }
    }

    const std::string_view token = text_.substr(start, pos_ - start);
    if (!is_float) {
      if (token.front() == '-') {
        std::int64_t v = 0;
        const auto res = std::from_chars(token.data(), token.data() + token.size(), v);
        if (res.ec == std::errc{} && res.ptr == token.data() + token.size()) {
          return JsonValue(v);
        }
      } else {
        std::uint64_t u = 0;
        const auto res = std::from_chars(token.data(), token.data() + token.size(), u);
        if (res.ec == std::errc{} && res.ptr == token.data() + token.size()) {
          if (u <= static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)())) {
            return JsonValue(static_cast<std::int64_t>(u));
          }
          return JsonValue(u);
        }
      }
    }

    std::string buf(token);
    char* end = nullptr;
    const double d = std::strtod(buf.c_str(), &end);
    if (end != buf.c_str() + buf.size()) {
      fail("failed to parse floating-point number");
    }
    return JsonValue(d);
  }

  JsonValue parse_array(int depth) {
    expect('[');
    skip_whitespace();
    JsonArray arr;
    if (peek() == ']') {
      ++pos_;
      return JsonValue(std::move(arr));
    }
    while (true) {
      arr.push_back(parse_value(depth));
      skip_whitespace();
      const char next = take();
      if (next == ']') {
        return JsonValue(std::move(arr));
      }
      if (next != ',') {
        fail("expected ',' or ']' in array");
      }
    }
  }

  JsonValue parse_object(int depth) {
    expect('{');
    skip_whitespace();
    JsonObject obj;
    if (peek() == '}') {
      ++pos_;
      return JsonValue(std::move(obj));
    }
    while (true) {
      skip_whitespace();
      if (peek() != '"') {
        fail("expected string key in object");
      }
      std::string key = parse_string();
      skip_whitespace();
      expect(':');
      JsonValue val = parse_value(depth);
      obj.insert_or_assign(std::move(key), std::move(val));
      skip_whitespace();
      const char next = take();
      if (next == '}') {
        return JsonValue(std::move(obj));
      }
      if (next != ',') {
        fail("expected ',' or '}' in object");
      }
    }
  }

  std::string_view text_;
  std::size_t pos_{0};
};

}  // namespace

bool JsonValue::as_bool() const {
  if (!is_bool()) {
    throw std::runtime_error("JSON value is not a boolean");
  }
  return std::get<bool>(storage_);
}

std::int64_t JsonValue::as_int64() const {
  if (is_int()) {
    return std::get<std::int64_t>(storage_);
  }
  if (is_uint()) {
    const auto u = std::get<std::uint64_t>(storage_);
    if (u <= static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)())) {
      return static_cast<std::int64_t>(u);
    }
  }
  throw std::runtime_error("JSON value does not fit in int64");
}

std::uint64_t JsonValue::as_uint64() const {
  if (is_uint()) {
    return std::get<std::uint64_t>(storage_);
  }
  if (is_int()) {
    const auto v = std::get<std::int64_t>(storage_);
    if (v >= 0) {
      return static_cast<std::uint64_t>(v);
    }
  }
  throw std::runtime_error("JSON value is not a non-negative integer");
}

double JsonValue::as_double() const {
  if (std::holds_alternative<double>(storage_)) {
    return std::get<double>(storage_);
  }
  if (is_int()) {
    return static_cast<double>(std::get<std::int64_t>(storage_));
  }
  if (is_uint()) {
    return static_cast<double>(std::get<std::uint64_t>(storage_));
  }
  throw std::runtime_error("JSON value is not a number");
}

const std::string& JsonValue::as_string() const {
  if (!is_string()) {
    throw std::runtime_error("JSON value is not a string");
  }
  return std::get<std::string>(storage_);
}

const JsonArray& JsonValue::as_array() const {
  if (!is_array()) {
    throw std::runtime_error("JSON value is not an array");
  }
  return std::get<JsonArray>(storage_);
}

const JsonObject& JsonValue::as_object() const {
  if (!is_object()) {
    throw std::runtime_error("JSON value is not an object");
  }
  return std::get<JsonObject>(storage_);
}

bool JsonValue::contains(std::string_view key) const {
  if (!is_object()) {
    return false;
  }
  const auto& obj = std::get<JsonObject>(storage_);
  return obj.find(std::string(key)) != obj.end();
}

const JsonValue& JsonValue::at(std::string_view key) const {
  const auto& obj = as_object();
  const auto it = obj.find(std::string(key));
  if (it == obj.end()) {
    throw std::runtime_error("JSON object missing key '" + std::string(key) + "'");
  }
  return it->second;
}

JsonValue parse_json(std::string_view text) {
  Parser parser(text);
  return parser.parse();
}

}  // namespace baryte::json
