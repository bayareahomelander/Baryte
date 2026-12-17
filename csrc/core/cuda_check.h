#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace baryte {

/**
 * @brief Exception thrown when a CUDA runtime API call returns an error.
 */
class CudaError : public std::runtime_error {
 public:
  CudaError(cudaError_t err, const char* expr, const char* file, int line)
      : std::runtime_error(format_message(err, expr, file, line)),
        err_(err),
        expr_(expr),
        file_(file),
        line_(line) {}

  [[nodiscard]] cudaError_t error() const noexcept { return err_; }
  [[nodiscard]] const char* expression() const noexcept { return expr_; }
  [[nodiscard]] const char* file() const noexcept { return file_; }
  [[nodiscard]] int line() const noexcept { return line_; }

 private:
  static std::string format_message(cudaError_t err, const char* expr, const char* file, int line) {
    std::ostringstream oss;
    oss << "CUDA error at " << (file ? file : "<unknown>") << ":" << line << " in `"
        << (expr ? expr : "<unknown>") << "`: " << cudaGetErrorName(err) << " ("
        << static_cast<int>(err) << ") - " << cudaGetErrorString(err);
    return oss.str();
  }

  cudaError_t err_;
  const char* expr_;
  const char* file_;
  int line_;
};

/**
 * @brief Throws CudaError if `err != cudaSuccess`.
 */
inline void check_cuda(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    throw CudaError(err, expr, file, line);
  }
}

/**
 * @brief Throws std::runtime_error when a host invariant check fails.
 */
inline void check_condition(bool cond, const char* cond_str, const std::string& msg,
                            const char* file, int line) {
  if (!cond) {
    std::ostringstream oss;
    oss << "Check failed at " << (file ? file : "<unknown>") << ":" << line << " (`"
        << (cond_str ? cond_str : "<unknown>") << "`): " << msg;
    throw std::runtime_error(oss.str());
  }
}

}  // namespace baryte

#define BARYTE_CUDA_CHECK(expr) ::baryte::check_cuda((expr), #expr, __FILE__, __LINE__)

#define BARYTE_CUDA_CHECK_LAST() \
  ::baryte::check_cuda(cudaGetLastError(), "cudaGetLastError()", __FILE__, __LINE__)

#define BARYTE_CHECK(cond, msg) \
  ::baryte::check_condition(static_cast<bool>(cond), #cond, (msg), __FILE__, __LINE__)
