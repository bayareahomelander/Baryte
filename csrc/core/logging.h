#pragma once

#include <sstream>
#include <string_view>

namespace baryte {

enum class LogLevel {
  Debug = 0,
  Info = 1,
  Warn = 2,
  Error = 3,
};

/**
 * @brief Sets the process-wide minimum log level (thread-safe).
 */
void set_log_level(LogLevel level) noexcept;

/**
 * @brief Returns the current minimum log level (thread-safe).
 */
LogLevel get_log_level() noexcept;

/**
 * @brief Formats and writes a log entry to stderr if `level >= get_log_level()`.
 */
void log_message(LogLevel level, const char* file, int line, std::string_view message);

namespace detail {

template <typename T>
inline std::string to_log_string(const T& value) {
  std::ostringstream oss;
  oss << value;
  return oss.str();
}

inline std::string to_log_string(std::string_view value) { return std::string(value); }
inline std::string to_log_string(const std::string& value) { return value; }
inline std::string to_log_string(const char* value) {
  return value ? std::string(value) : std::string();
}

}  // namespace detail

}  // namespace baryte

#define BARYTE_LOG_AT(level, msg)                                                   \
  do {                                                                              \
    if (static_cast<int>(level) >= static_cast<int>(::baryte::get_log_level())) {   \
      ::baryte::log_message((level), __FILE__, __LINE__,                            \
                            ::baryte::detail::to_log_string(msg));                  \
    }                                                                               \
  } while (0)

#define BARYTE_LOG_DEBUG(msg) BARYTE_LOG_AT(::baryte::LogLevel::Debug, (msg))
#define BARYTE_LOG_INFO(msg) BARYTE_LOG_AT(::baryte::LogLevel::Info, (msg))
#define BARYTE_LOG_WARN(msg) BARYTE_LOG_AT(::baryte::LogLevel::Warn, (msg))
#define BARYTE_LOG_ERROR(msg) BARYTE_LOG_AT(::baryte::LogLevel::Error, (msg))
