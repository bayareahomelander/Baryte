#include "kernels/linear/cublas_gemm.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>
#include <utility>

#include "core/cuda_check.h"
#include "core/logging.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels {
namespace {

constexpr int kBlockSize = 256;

__global__ void scale_or_zero_matrix_f16_kernel(__half* __restrict__ c, std::int64_t m,
                                                std::int64_t n, std::int64_t ldc, float beta) {
  const std::int64_t total = m * n;
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  const __half zero_h = __float2half(0.0f);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < total; idx += stride) {
    const std::int64_t row = idx / n;
    const std::int64_t col = idx - row * n;
    const std::int64_t offset = row * ldc + col;
    if (beta == 0.0f) {
      c[offset] = zero_h;
    } else {
      c[offset] = __float2half(beta * __half2float(c[offset]));
    }
  }
}

__global__ void add_bias_f16_kernel(__half* out, const __half* bias, std::int64_t m,
                                    std::int64_t n) {
  const std::int64_t total = m * n;
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < total; idx += stride) {
    const std::int64_t col = idx % n;
    out[idx] = __float2half(__half2float(out[idx]) + __half2float(bias[col]));
  }
}

__global__ void add_bias_f16_vec2_kernel(__half2* out2, const __half2* bias2, std::int64_t m,
                                         std::int64_t n2) {
  const std::int64_t total2 = m * n2;
  const std::int64_t stride =
      static_cast<std::int64_t>(blockDim.x) * static_cast<std::int64_t>(gridDim.x);
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
           static_cast<std::int64_t>(threadIdx.x);
       idx < total2; idx += stride) {
    const std::int64_t col2 = idx % n2;
    const float2 o = __half22float2(out2[idx]);
    const float2 b = __half22float2(bias2[col2]);
    out2[idx] = __float22half2_rn(make_float2(o.x + b.x, o.y + b.y));
  }
}

}  // namespace

const char* cublas_status_string(cublasStatus_t status) noexcept {
  switch (status) {
    case CUBLAS_STATUS_SUCCESS:
      return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED:
      return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED:
      return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE:
      return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH:
      return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR:
      return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED:
      return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR:
      return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED:
      return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR:
      return "CUBLAS_STATUS_LICENSE_ERROR";
    default:
      return "CUBLAS_STATUS_UNKNOWN";
  }
}

CublasError::CublasError(cublasStatus_t status, const char* expr, const char* file, int line)
    : std::runtime_error(format_message(status, expr, file, line)),
      status_(status),
      expr_(expr),
      file_(file),
      line_(line) {}

std::string CublasError::format_message(cublasStatus_t status, const char* expr, const char* file,
                                        int line) {
  std::ostringstream oss;
  oss << "cuBLAS error at " << (file ? file : "<unknown>") << ":" << line << " in `"
      << (expr ? expr : "<unknown>") << "`: " << cublas_status_string(status) << " ("
      << static_cast<int>(status) << ")";
  return oss.str();
}

void check_cublas(cublasStatus_t status, const char* expr, const char* file, int line) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw CublasError(status, expr, file, line);
  }
}

CublasHandle::CublasHandle() {
  BARYTE_CUBLAS_CHECK(cublasCreate(&handle_));
  const cublasStatus_t status = cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH);
  if (status != CUBLAS_STATUS_SUCCESS) {
    reset();
    check_cublas(status, "cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH)", __FILE__, __LINE__);
  }
}

CublasHandle::CublasHandle(CublasHandle&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)) {}

CublasHandle& CublasHandle::operator=(CublasHandle&& other) noexcept {
  if (this != &other) {
    reset();
    handle_ = std::exchange(other.handle_, nullptr);
  }
  return *this;
}

CublasHandle::~CublasHandle() noexcept { reset(); }

void CublasHandle::set_stream(cudaStream_t stream) const {
  BARYTE_CHECK(handle_ != nullptr, "CublasHandle::set_stream called on null handle");
  BARYTE_CUBLAS_CHECK(cublasSetStream(handle_, stream));
}

void CublasHandle::reset() noexcept {
  if (handle_ != nullptr) {
    const cublasStatus_t status = cublasDestroy(handle_);
    if (status != CUBLAS_STATUS_SUCCESS) {
      try {
        std::ostringstream oss;
        oss << "cublasDestroy failed: " << cublas_status_string(status) << " ("
            << static_cast<int>(status) << ")";
        BARYTE_LOG_WARN(oss.str());
      } catch (...) {
      }
    }
    handle_ = nullptr;
  }
}

void launch_cublas_gemm_f16(cublasHandle_t handle, const __half* a, const __half* b, __half* c,
                            std::int64_t m, std::int64_t n, std::int64_t k, bool trans_a,
                            bool trans_b, float alpha, float beta, cudaStream_t stream,
                            std::int64_t lda, std::int64_t ldb, std::int64_t ldc) {
  constexpr std::int64_t kIntMax = std::numeric_limits<int>::max();

  BARYTE_CHECK(m >= 0 && n >= 0 && k >= 0,
               "launch_cublas_gemm_f16: m, n, k must be non-negative");
  BARYTE_CHECK(m <= kIntMax && n <= kIntMax && k <= kIntMax,
               "launch_cublas_gemm_f16: m, n, k must fit in 32-bit int");

  if (m == 0 || n == 0) {
    return;
  }

  const std::int64_t min_ldc = n;
  const std::int64_t resolved_ldc = (ldc <= 0) ? min_ldc : ldc;
  BARYTE_CHECK(resolved_ldc >= min_ldc, "launch_cublas_gemm_f16: ldc must be >= n");
  BARYTE_CHECK(resolved_ldc <= kIntMax, "launch_cublas_gemm_f16: ldc must fit in 32-bit int");
  BARYTE_CHECK(c != nullptr, "launch_cublas_gemm_f16: output pointer C must not be null");

  if (k == 0) {
    const std::int64_t total = m * n;
    const std::int64_t needed_blocks = ceil_div_i64(total, kBlockSize);
    const int grid_x = static_cast<int>((std::min)(needed_blocks, kMaxGridDimX));
    scale_or_zero_matrix_f16_kernel<<<grid_x, kBlockSize, 0, stream>>>(
        c, m, n, resolved_ldc, beta);
    BARYTE_CUDA_CHECK_LAST();
    return;
  }

  const std::int64_t min_lda = trans_a ? m : k;
  const std::int64_t min_ldb = trans_b ? k : n;

  const std::int64_t resolved_lda = (lda <= 0) ? min_lda : lda;
  const std::int64_t resolved_ldb = (ldb <= 0) ? min_ldb : ldb;

  BARYTE_CHECK(resolved_lda >= min_lda,
               "launch_cublas_gemm_f16: lda must be >= (trans_a ? m : k)");
  BARYTE_CHECK(resolved_ldb >= min_ldb,
               "launch_cublas_gemm_f16: ldb must be >= (trans_b ? k : n)");
  BARYTE_CHECK(resolved_lda <= kIntMax && resolved_ldb <= kIntMax,
               "launch_cublas_gemm_f16: lda, ldb must fit in 32-bit int");

  BARYTE_CHECK(handle != nullptr, "launch_cublas_gemm_f16: cublasHandle_t must not be null");
  BARYTE_CHECK(a != nullptr && b != nullptr,
               "launch_cublas_gemm_f16: input pointers A and B must not be null");

  BARYTE_CUBLAS_CHECK(cublasSetStream(handle, stream));

  // Row-major: C[m, n] = alpha * op(A) @ op(B) + beta * C[m, n]
  // Equivalent column-major: C_col[n, m] = alpha * op(B)_col @ op(A)_col + beta * C_col[n, m]
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

  BARYTE_CUBLAS_CHECK(cublasGemmEx(
      handle,
      op_b,
      op_a,
      static_cast<int>(n),
      static_cast<int>(m),
      static_cast<int>(k),
      &alpha,
      b,
      CUDA_R_16F,
      static_cast<int>(resolved_ldb),
      a,
      CUDA_R_16F,
      static_cast<int>(resolved_lda),
      &beta,
      c,
      CUDA_R_16F,
      static_cast<int>(resolved_ldc),
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void launch_cublas_linear_f16(cublasHandle_t handle, const __half* x, const __half* weight,
                              const __half* bias, __half* out, std::int64_t m, std::int64_t n,
                              std::int64_t k, cudaStream_t stream) {
  constexpr std::int64_t kIntMax = std::numeric_limits<int>::max();

  BARYTE_CHECK(m >= 0 && n >= 0 && k >= 0,
               "launch_cublas_linear_f16: m, n, k must be non-negative");
  BARYTE_CHECK(m <= kIntMax && n <= kIntMax && k <= kIntMax,
               "launch_cublas_linear_f16: m, n, k must fit in 32-bit int");

  if (m == 0 || n == 0) {
    return;
  }

  launch_cublas_gemm_f16(handle, x, weight, out, m, n, k, /*trans_a=*/false, /*trans_b=*/true,
                         /*alpha=*/1.0f, /*beta=*/0.0f, stream);

  if (bias != nullptr) {
    const bool can_vec2 =
        ((n & 1) == 0) && is_aligned(out, alignof(__half2)) && is_aligned(bias, alignof(__half2));
    if (can_vec2) {
      const std::int64_t n2 = n / 2;
      const std::int64_t total2 = m * n2;
      const std::int64_t needed_blocks = ceil_div_i64(total2, kBlockSize);
      const int grid_x = static_cast<int>((std::min)(needed_blocks, kMaxGridDimX));
      add_bias_f16_vec2_kernel<<<grid_x, kBlockSize, 0, stream>>>(
          reinterpret_cast<__half2*>(out), reinterpret_cast<const __half2*>(bias), m, n2);
    } else {
      const std::int64_t total = m * n;
      const std::int64_t needed_blocks = ceil_div_i64(total, kBlockSize);
      const int grid_x = static_cast<int>((std::min)(needed_blocks, kMaxGridDimX));
      add_bias_f16_kernel<<<grid_x, kBlockSize, 0, stream>>>(out, bias, m, n);
    }
    BARYTE_CUDA_CHECK_LAST();
  }
}

}  // namespace baryte::kernels
