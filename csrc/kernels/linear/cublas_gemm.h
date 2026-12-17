#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace baryte::kernels {

/**
 * @brief Returns a human-readable string for a cuBLAS status code.
 */
const char* cublas_status_string(cublasStatus_t status) noexcept;

/**
 * @brief Exception thrown when a cuBLAS API call returns a non-success status.
 */
class CublasError : public std::runtime_error {
 public:
  CublasError(cublasStatus_t status, const char* expr, const char* file, int line);

  [[nodiscard]] cublasStatus_t status() const noexcept { return status_; }
  [[nodiscard]] const char* expression() const noexcept { return expr_; }
  [[nodiscard]] const char* file() const noexcept { return file_; }
  [[nodiscard]] int line() const noexcept { return line_; }

 private:
  static std::string format_message(cublasStatus_t status, const char* expr, const char* file,
                                    int line);

  cublasStatus_t status_;
  const char* expr_;
  const char* file_;
  int line_;
};

/**
 * @brief Throws CublasError if `status != CUBLAS_STATUS_SUCCESS`.
 */
void check_cublas(cublasStatus_t status, const char* expr, const char* file, int line);

/**
 * @brief Move-only RAII wrapper around `cublasHandle_t`.
 */
class CublasHandle {
 public:
  CublasHandle();

  CublasHandle(const CublasHandle&) = delete;
  CublasHandle& operator=(const CublasHandle&) = delete;

  CublasHandle(CublasHandle&& other) noexcept;
  CublasHandle& operator=(CublasHandle&& other) noexcept;

  ~CublasHandle() noexcept;

  [[nodiscard]] cublasHandle_t get() const noexcept { return handle_; }

  void set_stream(cudaStream_t stream) const;

  void reset() noexcept;

 private:
  cublasHandle_t handle_{nullptr};
};

/**
 * @brief Row-major FP16 GEMM with FP32 accumulation using `cublasGemmEx`:
 *        `C[m, n] = alpha * op(A) @ op(B) + beta * C[m, n]`.
 *
 * Logical dimensions:
 * - `op(A)` is `[m, k]`, stored row-major as `[k, m]` if `trans_a` else `[m, k]`.
 * - `op(B)` is `[k, n]`, stored row-major as `[n, k]` if `trans_b` else `[k, n]`.
 * - `C` is `[m, n]`, stored row-major with row stride `ldc`.
 *
 * When `lda <= 0`, defaults to `trans_a ? m : k`.
 * When `ldb <= 0`, defaults to `trans_b ? k : n`.
 * When `ldc <= 0`, defaults to `n`.
 */
void launch_cublas_gemm_f16(cublasHandle_t handle, const __half* a, const __half* b, __half* c,
                            std::int64_t m, std::int64_t n, std::int64_t k, bool trans_a,
                            bool trans_b, float alpha, float beta, cudaStream_t stream,
                            std::int64_t lda = 0, std::int64_t ldb = 0, std::int64_t ldc = 0);

/**
 * @brief Row-major FP16 Linear projection with FP32 accumulation and optional bias:
 *        `out[m, n] = x[m, k] @ weight[n, k]^T + (bias ? bias[n] : 0)`.
 */
void launch_cublas_linear_f16(cublasHandle_t handle, const __half* x, const __half* weight,
                              const __half* bias, __half* out, std::int64_t m, std::int64_t n,
                              std::int64_t k, cudaStream_t stream);

}  // namespace baryte::kernels

#define BARYTE_CUBLAS_CHECK(expr) \
  ::baryte::kernels::check_cublas((expr), #expr, __FILE__, __LINE__)
