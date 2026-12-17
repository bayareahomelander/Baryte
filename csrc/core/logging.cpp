#include "core/logging.h"

#include <atomic>
#include <iostream>
#include <mutex>

namespace baryte {
namespace {

std::atomic<LogLevel> g_min_log_level{LogLevel::Info};
std::mutex g_log_mutex;

const char* level_label(LogLevel level) noexcept {
  switch (level) {
    case LogLevel::Debug:
      return "DEBUG";
    case LogLevel::Info:
      return "INFO";
    case LogLevel::Warn:
      return "WARN";
    case LogLevel::Error:
      return "ERROR";
  }
  return "UNKNOWN";
}

}  // namespace

void set_log_level(LogLevel level) noexcept {
  g_min_log_level.store(level, std::memory_order_relaxed);
}

LogLevel get_log_level() noexcept {
  return g_min_log_level.load(std::memory_order_relaxed);
}

void log_message(LogLevel level, const char* file, int line, std::string_view message) {
  if (static_cast<int>(level) < static_cast<int>(get_log_level())) {
    return;
  }

  std::lock_guard<std::mutex> lock(g_log_mutex);
  std::cerr << "[" << level_label(level) << "] " << (file ? file : "<unknown>") << ":" << line
            << ": " << message << '\n';
}

}  // namespace baryte
