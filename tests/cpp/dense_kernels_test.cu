#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/elementwise/embedding.h"
#include "kernels/elementwise/qk_norm.h"
#include "kernels/elementwise/rope.h"
#include "kernels/elementwise/rmsnorm.h"
#include "kernels/elementwise/swiglu.h"
#include "kernels/elementwise/vector_add.h"
#include "kernels/linear/cublas_gemm.h"

namespace {

std::vector<__half> make_random_halfs(std::size_t count, std::uint32_t seed, float low, float high) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<__half> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = __float2half(dist(rng));
  }
  return out;
}

std::uint16_t half_bits(__half h) {
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

template <typename T>
baryte::DeviceBuffer upload_vec(const std::vector<T>& host, cudaStream_t stream) {
  const std::size_t bytes = host.size() * sizeof(T);
  baryte::DeviceBuffer buf(bytes);
  if (bytes > 0) {
    buf.copy_from_host_async(host.data(), bytes, stream);
  }
  return buf;
}

template <typename T>
std::vector<T> download_vec(const baryte::DeviceBuffer& buf, std::size_t count, cudaStream_t stream) {
  std::vector<T> host(count);
  if (count > 0) {
    buf.copy_to_host_async(host.data(), count * sizeof(T), stream);
  }
  return host;
}

void expect_fp16_parity(const std::vector<__half>& actual,
                        const std::vector<double>& reference,
                        double max_abs_tol = 1e-3,
                        double min_cos_sim = 0.9999) {
  ASSERT_EQ(actual.size(), reference.size());
  if (actual.empty()) {
    return;
  }

  double max_abs_err = 0.0;
  double dot = 0.0;
  double norm_a = 0.0;
  double norm_r = 0.0;

  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double a = static_cast<double>(__half2float(actual[i]));
    const double r = reference[i];
    ASSERT_TRUE(std::isfinite(a)) << "Non-finite actual at index " << i;
    ASSERT_TRUE(std::isfinite(r)) << "Non-finite reference at index " << i;
    const double err = std::abs(a - r);
    max_abs_err = std::max(max_abs_err, err);
    dot += a * r;
    norm_a += a * a;
    norm_r += r * r;
  }

  double cos_sim = 1.0;
  if (norm_a == 0.0 && norm_r == 0.0) {
    cos_sim = 1.0;
  } else if (norm_a == 0.0 || norm_r == 0.0) {
    cos_sim = 0.0;
  } else {
    cos_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_r));
  }

  EXPECT_LE(max_abs_err, max_abs_tol);
  EXPECT_GE(cos_sim, min_cos_sim);
}

std::vector<double> cpu_rmsnorm(const std::vector<__half>& x,
                                const std::vector<__half>& weight,
                                std::int64_t num_rows,
                                std::int64_t hidden_size,
                                float eps) {
  std::vector<double> out(static_cast<std::size_t>(num_rows * hidden_size));
  for (std::int64_t row = 0; row < num_rows; ++row) {
    double sum_sq = 0.0;
    const std::size_t base = static_cast<std::size_t>(row * hidden_size);
    for (std::int64_t col = 0; col < hidden_size; ++col) {
      const double v = static_cast<double>(__half2float(x[base + static_cast<std::size_t>(col)]));
      sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(hidden_size) +
                                           static_cast<double>(eps));
    for (std::int64_t col = 0; col < hidden_size; ++col) {
      const std::size_t idx = base + static_cast<std::size_t>(col);
      const double v = static_cast<double>(__half2float(x[idx]));
      const double w = static_cast<double>(__half2float(weight[static_cast<std::size_t>(col)]));
      out[idx] = w * (v * inv_rms);
    }
  }
  return out;
}

std::vector<double> cpu_rope(const std::vector<__half>& in,
                             const std::vector<std::int64_t>& positions,
                             std::int64_t num_tokens,
                             std::int64_t num_heads,
                             std::int64_t head_dim,
                             std::int64_t rotary_dim,
                             double rope_theta) {
  std::vector<double> out(in.size());
  const std::int64_t half_dim = rotary_dim / 2;
  for (std::int64_t tok = 0; tok < num_tokens; ++tok) {
    const double pos = static_cast<double>(positions[static_cast<std::size_t>(tok)]);
    for (std::int64_t h = 0; h < num_heads; ++h) {
      const std::size_t base =
          static_cast<std::size_t>((tok * num_heads + h) * head_dim);
      for (std::int64_t i = 0; i < half_dim; ++i) {
        const double inv_freq =
            1.0 / std::pow(rope_theta, (2.0 * static_cast<double>(i)) / static_cast<double>(rotary_dim));
        const double angle = pos * inv_freq;
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const std::size_t i0 = base + static_cast<std::size_t>(i);
        const std::size_t i1 = base + static_cast<std::size_t>(i + half_dim);
        const double x0 = static_cast<double>(__half2float(in[i0]));
        const double x1 = static_cast<double>(__half2float(in[i1]));
        out[i0] = x0 * c - x1 * s;
        out[i1] = x1 * c + x0 * s;
      }
      for (std::int64_t d = rotary_dim; d < head_dim; ++d) {
        const std::size_t idx = base + static_cast<std::size_t>(d);
        out[idx] = static_cast<double>(__half2float(in[idx]));
      }
    }
  }
  return out;
}

std::vector<double> cpu_gemm(const std::vector<__half>& a,
                             const std::vector<__half>& b,
                             const std::vector<__half>& c,
                             std::int64_t m,
                             std::int64_t n,
                             std::int64_t k,
                             bool trans_a,
                             bool trans_b,
                             float alpha,
                             float beta,
                             std::int64_t lda,
                             std::int64_t ldb,
                             std::int64_t ldc) {
  std::vector<double> out(c.size());
  for (std::size_t i = 0; i < c.size(); ++i) {
    out[i] = static_cast<double>(__half2float(c[i]));
  }
  for (std::int64_t row = 0; row < m; ++row) {
    for (std::int64_t col = 0; col < n; ++col) {
      double acc = 0.0;
      for (std::int64_t kk = 0; kk < k; ++kk) {
        const std::size_t a_idx = static_cast<std::size_t>(
            trans_a ? (kk * lda + row) : (row * lda + kk));
        const std::size_t b_idx = static_cast<std::size_t>(
            trans_b ? (col * ldb + kk) : (kk * ldb + col));
        acc += static_cast<double>(__half2float(a[a_idx])) *
               static_cast<double>(__half2float(b[b_idx]));
      }
      const std::size_t c_idx = static_cast<std::size_t>(row * ldc + col);
      const double c_val = (beta == 0.0f) ? 0.0 : (static_cast<double>(beta) * out[c_idx]);
      out[c_idx] = static_cast<double>(alpha) * acc + c_val;
    }
  }
  return out;
}

}  // namespace

TEST(RmsNormKernelTest, StandardAndOddSizesAndInPlace) {
  baryte::CudaStream stream;

  const std::vector<std::pair<std::int64_t, std::int64_t>> shapes = {
      {1, 1},
      {7, 13},
      {5, 63},
      {4, 512},
      {3, 1025},
      {2, 2048},
  };

  for (std::size_t s = 0; s < shapes.size(); ++s) {
    const std::int64_t rows = shapes[s].first;
    const std::int64_t hidden = shapes[s].second;
    const float eps = (s % 2 == 0) ? 1e-5f : 1e-6f;

    const auto h_x = make_random_halfs(static_cast<std::size_t>(rows * hidden),
                                       100u + static_cast<std::uint32_t>(s), -1.0f, 1.0f);
    const auto h_w = make_random_halfs(static_cast<std::size_t>(hidden),
                                       200u + static_cast<std::uint32_t>(s), 0.9f, 1.1f);
    const auto ref = cpu_rmsnorm(h_x, h_w, rows, hidden, eps);

    auto d_x = upload_vec(h_x, stream.get());
    auto d_w = upload_vec(h_w, stream.get());
    baryte::DeviceBuffer d_out(h_x.size() * sizeof(__half));

    baryte::kernels::launch_rmsnorm_f16(
        d_x.data_as<__half>(), d_w.data_as<__half>(), d_out.data_as<__half>(),
        rows, hidden, eps, stream.get());
    auto h_out = download_vec<__half>(d_out, h_x.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_out, ref);

    // In-place (out == x)
    baryte::kernels::launch_rmsnorm_f16(
        d_x.data_as<__half>(), d_w.data_as<__half>(), d_x.data_as<__half>(),
        rows, hidden, eps, stream.get());
    auto h_inplace = download_vec<__half>(d_x, h_x.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_inplace, ref);
  }
}

TEST(RmsNormKernelTest, EmptyNoOp) {
  baryte::CudaStream stream;
  baryte::kernels::launch_rmsnorm_f16(nullptr, nullptr, nullptr, 0, 512, 1e-5f, stream.get());
  stream.synchronize();
}

TEST(QkNormKernelTest, PerHeadAndFullDimAndInPlace) {
  baryte::CudaStream stream;

  struct Case {
    std::int64_t tokens;
    std::int64_t q_heads;
    std::int64_t kv_heads;
    std::int64_t head_dim;
    bool per_head;
    float eps;
  };
  const std::vector<Case> cases = {
      {4, 4, 4, 128, false, 1e-5f},  // OLMoE-style full-dim
      {7, 5, 3, 13, false, 1e-5f},   // Odd full-dim
      {4, 16, 2, 128, true, 1e-6f},  // Qwen3-MoE-style per-head
      {7, 5, 3, 63, true, 1e-6f},    // Odd per-head
  };

  for (std::size_t idx = 0; idx < cases.size(); ++idx) {
    const Case& c = cases[idx];
    const std::int64_t q_dim = c.q_heads * c.head_dim;
    const std::int64_t kv_dim = c.kv_heads * c.head_dim;
    const std::int64_t qw_len = c.per_head ? c.head_dim : q_dim;
    const std::int64_t kw_len = c.per_head ? c.head_dim : kv_dim;

    const auto h_q = make_random_halfs(static_cast<std::size_t>(c.tokens * q_dim),
                                       300u + static_cast<std::uint32_t>(idx), -1.0f, 1.0f);
    const auto h_k = make_random_halfs(static_cast<std::size_t>(c.tokens * kv_dim),
                                       400u + static_cast<std::uint32_t>(idx), -1.0f, 1.0f);
    const auto h_qw = make_random_halfs(static_cast<std::size_t>(qw_len),
                                        500u + static_cast<std::uint32_t>(idx), 0.9f, 1.1f);
    const auto h_kw = make_random_halfs(static_cast<std::size_t>(kw_len),
                                        600u + static_cast<std::uint32_t>(idx), 0.9f, 1.1f);

    const auto ref_q = c.per_head
                           ? cpu_rmsnorm(h_q, h_qw, c.tokens * c.q_heads, c.head_dim, c.eps)
                           : cpu_rmsnorm(h_q, h_qw, c.tokens, q_dim, c.eps);
    const auto ref_k = c.per_head
                           ? cpu_rmsnorm(h_k, h_kw, c.tokens * c.kv_heads, c.head_dim, c.eps)
                           : cpu_rmsnorm(h_k, h_kw, c.tokens, kv_dim, c.eps);

    auto d_q = upload_vec(h_q, stream.get());
    auto d_k = upload_vec(h_k, stream.get());
    auto d_qw = upload_vec(h_qw, stream.get());
    auto d_kw = upload_vec(h_kw, stream.get());
    baryte::DeviceBuffer d_q_out(h_q.size() * sizeof(__half));
    baryte::DeviceBuffer d_k_out(h_k.size() * sizeof(__half));

    baryte::kernels::launch_qk_norm_f16(
        d_q.data_as<__half>(), d_k.data_as<__half>(),
        d_qw.data_as<__half>(), d_kw.data_as<__half>(),
        d_q_out.data_as<__half>(), d_k_out.data_as<__half>(),
        c.tokens, c.q_heads, c.kv_heads, c.head_dim, c.eps, c.per_head, stream.get());

    auto h_q_out = download_vec<__half>(d_q_out, h_q.size(), stream.get());
    auto h_k_out = download_vec<__half>(d_k_out, h_k.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_q_out, ref_q);
    expect_fp16_parity(h_k_out, ref_k);

    // In-place (q_out == q_in, k_out == k_in)
    baryte::kernels::launch_qk_norm_f16(
        d_q.data_as<__half>(), d_k.data_as<__half>(),
        d_qw.data_as<__half>(), d_kw.data_as<__half>(),
        d_q.data_as<__half>(), d_k.data_as<__half>(),
        c.tokens, c.q_heads, c.kv_heads, c.head_dim, c.eps, c.per_head, stream.get());

    auto h_q_ip = download_vec<__half>(d_q, h_q.size(), stream.get());
    auto h_k_ip = download_vec<__half>(d_k, h_k.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_q_ip, ref_q);
    expect_fp16_parity(h_k_ip, ref_k);
  }

  // Empty no-op
  baryte::kernels::launch_qk_norm_f16(
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      0, 4, 4, 128, 1e-5f, false, stream.get());
  stream.synchronize();
}

TEST(RopeKernelTest, StandardPartialOddInPlaceAndNullK) {
  baryte::CudaStream stream;

  struct Case {
    std::int64_t tokens;
    std::int64_t q_heads;
    std::int64_t kv_heads;
    std::int64_t head_dim;
    std::int64_t rotary_dim;
    double theta;
  };
  const std::vector<Case> cases = {
      {5, 4, 4, 128, 128, 10000.0},
      {5, 8, 2, 128, 128, 1000000.0},
      {7, 5, 3, 20, 10, 10000.0},     // Partial RoPE with odd rotary_dim/2
      {3, 3, 0, 128, 64, 1000000.0},  // Partial RoPE + k_in == nullptr (num_kv_heads == 0)
  };

  for (std::size_t idx = 0; idx < cases.size(); ++idx) {
    const Case& c = cases[idx];
    const auto h_q = make_random_halfs(
        static_cast<std::size_t>(c.tokens * c.q_heads * c.head_dim),
        700u + static_cast<std::uint32_t>(idx), -1.0f, 1.0f);
    const auto h_k = make_random_halfs(
        static_cast<std::size_t>(c.tokens * c.kv_heads * c.head_dim),
        800u + static_cast<std::uint32_t>(idx), -1.0f, 1.0f);

    std::vector<std::int64_t> h_pos(static_cast<std::size_t>(c.tokens));
    for (std::int64_t t = 0; t < c.tokens; ++t) {
      h_pos[static_cast<std::size_t>(t)] = t * 17 + 3;
    }

    const auto ref_q = cpu_rope(h_q, h_pos, c.tokens, c.q_heads, c.head_dim, c.rotary_dim, c.theta);
    const auto ref_k = cpu_rope(h_k, h_pos, c.tokens, c.kv_heads, c.head_dim, c.rotary_dim, c.theta);

    auto d_q = upload_vec(h_q, stream.get());
    auto d_k = upload_vec(h_k, stream.get());
    auto d_pos = upload_vec(h_pos, stream.get());
    baryte::DeviceBuffer d_q_out(h_q.size() * sizeof(__half));
    baryte::DeviceBuffer d_k_out(h_k.size() * sizeof(__half));

    __half* k_in_ptr = (c.kv_heads == 0) ? nullptr : d_k.data_as<__half>();
    __half* k_out_ptr = (c.kv_heads == 0) ? nullptr : d_k_out.data_as<__half>();

    baryte::kernels::launch_rope_f16(
        d_q.data_as<__half>(), k_in_ptr, d_pos.data_as<std::int64_t>(),
        d_q_out.data_as<__half>(), k_out_ptr,
        c.tokens, c.q_heads, c.kv_heads, c.head_dim, c.rotary_dim, c.theta, stream.get());

    auto h_q_out = download_vec<__half>(d_q_out, h_q.size(), stream.get());
    auto h_k_out = download_vec<__half>(d_k_out, h_k.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_q_out, ref_q);
    if (c.kv_heads > 0) {
      expect_fp16_parity(h_k_out, ref_k);
    }

    // Verify passthrough dimensions [rotary_dim, head_dim) are preserved bit-for-bit
    if (c.rotary_dim < c.head_dim) {
      for (std::int64_t t = 0; t < c.tokens; ++t) {
        for (std::int64_t h = 0; h < c.q_heads; ++h) {
          for (std::int64_t d = c.rotary_dim; d < c.head_dim; ++d) {
            const std::size_t i = static_cast<std::size_t>((t * c.q_heads + h) * c.head_dim + d);
            EXPECT_EQ(half_bits(h_q_out[i]), half_bits(h_q[i]));
          }
        }
      }
    }

    // In-place (q_out == q_in, k_out == k_in)
    baryte::kernels::launch_rope_f16(
        d_q.data_as<__half>(), k_in_ptr, d_pos.data_as<std::int64_t>(),
        d_q.data_as<__half>(), k_in_ptr,
        c.tokens, c.q_heads, c.kv_heads, c.head_dim, c.rotary_dim, c.theta, stream.get());

    auto h_q_ip = download_vec<__half>(d_q, h_q.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_q_ip, ref_q);
    if (c.kv_heads > 0) {
      auto h_k_ip = download_vec<__half>(d_k, h_k.size(), stream.get());
      stream.synchronize();
      expect_fp16_parity(h_k_ip, ref_k);
    }
  }

  // Empty no-op
  baryte::kernels::launch_rope_f16(
      nullptr, nullptr, nullptr, nullptr, nullptr,
      0, 4, 4, 128, 128, 10000.0, stream.get());
  stream.synchronize();
}

TEST(RopeKernelTest, PrecomputedTablesBitExactOobNaNAndStridedQkv) {
  baryte::CudaStream stream;

  struct Case {
    std::int64_t tokens;
    std::int64_t q_heads;
    std::int64_t kv_heads;
    std::int64_t head_dim;
    std::int64_t rotary_dim;
    std::int64_t max_seq_len;
    double theta;
  };
  const std::vector<Case> cases = {
      {1, 16, 16, 128, 128, 256, 10000.0},    // OLMoE decode (1 warp/block vec2)
      {12, 32, 4, 128, 128, 256, 1000000.0},  // Qwen3 prefill (4 warps/block vec2)
      {7, 5, 3, 20, 10, 128, 10000.0},        // Partial odd half_dim (scalar path)
      {3, 2, 2, 256, 256, 64, 10000.0},       // Wide head_dim > 128 (scalar path)
      {4, 3, 0, 128, 64, 64, 1000000.0},      // Null K + partial RoPE
  };

  for (std::size_t idx = 0; idx < cases.size(); ++idx) {
    const Case& c = cases[idx];
    const std::size_t half_dim = static_cast<std::size_t>(c.rotary_dim / 2);
    const std::size_t tbl_elems = static_cast<std::size_t>(c.max_seq_len) * half_dim;

    baryte::DeviceBuffer d_cos(tbl_elems * sizeof(float));
    baryte::DeviceBuffer d_sin(tbl_elems * sizeof(float));
    baryte::kernels::launch_build_rope_tables_f32(
        d_cos.data_as<float>(), d_sin.data_as<float>(), c.max_seq_len, c.rotary_dim, c.theta,
        stream.get());

    const auto h_q = make_random_halfs(
        static_cast<std::size_t>(c.tokens * c.q_heads * c.head_dim),
        750u + static_cast<std::uint32_t>(idx), -1.0f, 1.0f);
    const auto h_k = make_random_halfs(
        static_cast<std::size_t>(c.tokens * c.kv_heads * c.head_dim),
        850u + static_cast<std::uint32_t>(idx), -1.0f, 1.0f);
    std::vector<std::int64_t> h_pos(static_cast<std::size_t>(c.tokens));
    for (std::int64_t t = 0; t < c.tokens; ++t) {
      h_pos[static_cast<std::size_t>(t)] = (t * 7 + 3) % c.max_seq_len;
    }

    auto d_q = upload_vec(h_q, stream.get());
    auto d_k = upload_vec(h_k, stream.get());
    auto d_pos = upload_vec(h_pos, stream.get());
    baryte::DeviceBuffer d_q_otf(h_q.size() * sizeof(__half));
    baryte::DeviceBuffer d_k_otf(h_k.size() * sizeof(__half));
    baryte::DeviceBuffer d_q_tbl(h_q.size() * sizeof(__half));
    baryte::DeviceBuffer d_k_tbl(h_k.size() * sizeof(__half));

    __half* k_in = (c.kv_heads == 0) ? nullptr : d_k.data_as<__half>();
    __half* k_otf = (c.kv_heads == 0) ? nullptr : d_k_otf.data_as<__half>();
    __half* k_tbl = (c.kv_heads == 0) ? nullptr : d_k_tbl.data_as<__half>();

    baryte::kernels::launch_rope_f16(
        d_q.data_as<__half>(), k_in, d_pos.data_as<std::int64_t>(),
        d_q_otf.data_as<__half>(), k_otf, c.tokens, c.q_heads, c.kv_heads, c.head_dim,
        c.rotary_dim, c.theta, stream.get());
    baryte::kernels::launch_rope_with_tables_f16(
        d_q.data_as<__half>(), k_in, d_pos.data_as<std::int64_t>(), d_cos.data_as<float>(),
        d_sin.data_as<float>(), c.max_seq_len, d_q_tbl.data_as<__half>(), k_tbl, c.tokens,
        c.q_heads, c.kv_heads, c.head_dim, c.rotary_dim, stream.get());

    const auto h_q_otf = download_vec<__half>(d_q_otf, h_q.size(), stream.get());
    const auto h_q_tbl = download_vec<__half>(d_q_tbl, h_q.size(), stream.get());
    const auto h_k_otf = download_vec<__half>(d_k_otf, h_k.size(), stream.get());
    const auto h_k_tbl = download_vec<__half>(d_k_tbl, h_k.size(), stream.get());
    stream.synchronize();

    for (std::size_t i = 0; i < h_q.size(); ++i) {
      EXPECT_EQ(half_bits(h_q_tbl[i]), half_bits(h_q_otf[i])) << "Q bit mismatch at " << i;
    }
    for (std::size_t i = 0; i < h_k.size(); ++i) {
      EXPECT_EQ(half_bits(h_k_tbl[i]), half_bits(h_k_otf[i])) << "K bit mismatch at " << i;
    }
  }

  // Strided fused-QKV view test (QK-Norm + table RoPE in-place leaving V untouched)
  {
    constexpr std::int64_t kT = 5;
    constexpr std::int64_t kHq = 4;
    constexpr std::int64_t kHkv = 2;
    constexpr std::int64_t kD = 32;
    constexpr std::int64_t kQDim = kHq * kD;
    constexpr std::int64_t kKvDim = kHkv * kD;
    constexpr std::int64_t kQkvDim = kQDim + 2 * kKvDim;

    const auto h_qkv = make_random_halfs(static_cast<std::size_t>(kT * kQkvDim), 901u, -0.8f, 0.8f);
    const auto h_qw = make_random_halfs(static_cast<std::size_t>(kD), 902u, 0.9f, 1.1f);
    const auto h_kw = make_random_halfs(static_cast<std::size_t>(kD), 903u, 0.9f, 1.1f);
    const std::vector<std::int64_t> h_pos = {0, 3, 9, 15, 21};

    std::vector<__half> h_q(static_cast<std::size_t>(kT * kQDim));
    std::vector<__half> h_k(static_cast<std::size_t>(kT * kKvDim));
    for (std::int64_t t = 0; t < kT; ++t) {
      std::memcpy(h_q.data() + t * kQDim, h_qkv.data() + t * kQkvDim, kQDim * sizeof(__half));
      std::memcpy(h_k.data() + t * kKvDim, h_qkv.data() + t * kQkvDim + kQDim,
                  kKvDim * sizeof(__half));
    }

    auto d_qkv = upload_vec(h_qkv, stream.get());
    auto d_q = upload_vec(h_q, stream.get());
    auto d_k = upload_vec(h_k, stream.get());
    auto d_qw = upload_vec(h_qw, stream.get());
    auto d_kw = upload_vec(h_kw, stream.get());
    auto d_pos = upload_vec(h_pos, stream.get());
    baryte::DeviceBuffer d_cos(64 * (kD / 2) * sizeof(float));
    baryte::DeviceBuffer d_sin(64 * (kD / 2) * sizeof(float));
    baryte::kernels::launch_build_rope_tables_f32(d_cos.data_as<float>(), d_sin.data_as<float>(),
                                                  64, kD, 1000000.0, stream.get());

    // Contiguous reference
    baryte::kernels::launch_qk_norm_f16(d_q.data_as<__half>(), d_k.data_as<__half>(),
                                        d_qw.data_as<__half>(), d_kw.data_as<__half>(),
                                        d_q.data_as<__half>(), d_k.data_as<__half>(), kT, kHq, kHkv,
                                        kD, 1e-6f, /*per_head=*/true, stream.get());
    baryte::kernels::launch_rope_with_tables_f16(
        d_q.data_as<__half>(), d_k.data_as<__half>(), d_pos.data_as<std::int64_t>(),
        d_cos.data_as<float>(), d_sin.data_as<float>(), 64, d_q.data_as<__half>(),
        d_k.data_as<__half>(), kT, kHq, kHkv, kD, kD, stream.get());

    // Strided in-place on packed QKV
    __half* sq = d_qkv.data_as<__half>();
    __half* sk = sq + kQDim;
    baryte::kernels::launch_qk_norm_f16(sq, sk, d_qw.data_as<__half>(), d_kw.data_as<__half>(), sq,
                                        sk, kT, kHq, kHkv, kD, 1e-6f, /*per_head=*/true,
                                        stream.get(), kQkvDim, kQkvDim);
    baryte::kernels::launch_rope_with_tables_f16(
        sq, sk, d_pos.data_as<std::int64_t>(), d_cos.data_as<float>(), d_sin.data_as<float>(), 64,
        sq, sk, kT, kHq, kHkv, kD, kD, stream.get(), kQkvDim, kQkvDim);

    const auto out_qkv = download_vec<__half>(d_qkv, h_qkv.size(), stream.get());
    const auto out_q = download_vec<__half>(d_q, h_q.size(), stream.get());
    const auto out_k = download_vec<__half>(d_k, h_k.size(), stream.get());
    stream.synchronize();

    for (std::int64_t t = 0; t < kT; ++t) {
      for (std::int64_t d = 0; d < kQDim; ++d) {
        EXPECT_EQ(half_bits(out_qkv[static_cast<std::size_t>(t * kQkvDim + d)]),
                  half_bits(out_q[static_cast<std::size_t>(t * kQDim + d)]));
      }
      for (std::int64_t d = 0; d < kKvDim; ++d) {
        EXPECT_EQ(half_bits(out_qkv[static_cast<std::size_t>(t * kQkvDim + kQDim + d)]),
                  half_bits(out_k[static_cast<std::size_t>(t * kKvDim + d)]));
        // V slice must remain bit-for-bit untouched
        EXPECT_EQ(half_bits(out_qkv[static_cast<std::size_t>(t * kQkvDim + kQDim + kKvDim + d)]),
                  half_bits(h_qkv[static_cast<std::size_t>(t * kQkvDim + kQDim + kKvDim + d)]));
      }
    }
  }

  // OOB positions propagate NaN in rotary channels without illegal memory access
  {
    constexpr std::int64_t kMaxSeq = 16;
    constexpr std::int64_t kHeadDim = 32;
    constexpr std::int64_t kRotaryDim = 16;
    baryte::DeviceBuffer d_cos(kMaxSeq * (kRotaryDim / 2) * sizeof(float));
    baryte::DeviceBuffer d_sin(kMaxSeq * (kRotaryDim / 2) * sizeof(float));
    baryte::kernels::launch_build_rope_tables_f32(d_cos.data_as<float>(), d_sin.data_as<float>(),
                                                  kMaxSeq, kRotaryDim, 10000.0, stream.get());

    const auto h_q = make_random_halfs(3 * 2 * kHeadDim, 910u, -0.5f, 0.5f);
    const std::vector<std::int64_t> h_pos = {-1, 5, kMaxSeq};
    auto d_q = upload_vec(h_q, stream.get());
    auto d_pos = upload_vec(h_pos, stream.get());
    baryte::DeviceBuffer d_q_out(h_q.size() * sizeof(__half));

    baryte::kernels::launch_rope_with_tables_f16(
        d_q.data_as<__half>(), nullptr, d_pos.data_as<std::int64_t>(), d_cos.data_as<float>(),
        d_sin.data_as<float>(), kMaxSeq, d_q_out.data_as<__half>(), nullptr, 3, 2, 0, kHeadDim,
        kRotaryDim, stream.get());
    const auto h_out = download_vec<__half>(d_q_out, h_q.size(), stream.get());
    stream.synchronize();

    for (std::int64_t tok : {std::int64_t{0}, std::int64_t{2}}) {
      for (std::int64_t h = 0; h < 2; ++h) {
        for (std::int64_t d = 0; d < kRotaryDim; ++d) {
          const std::size_t i = static_cast<std::size_t>((tok * 2 + h) * kHeadDim + d);
          EXPECT_TRUE(std::isnan(__half2float(h_out[i]))) << "Expected NaN for OOB pos";
        }
        for (std::int64_t d = kRotaryDim; d < kHeadDim; ++d) {
          const std::size_t i = static_cast<std::size_t>((tok * 2 + h) * kHeadDim + d);
          EXPECT_EQ(half_bits(h_out[i]), half_bits(h_q[i]));
        }
      }
    }
    for (std::int64_t h = 0; h < 2; ++h) {
      for (std::int64_t d = 0; d < kHeadDim; ++d) {
        const std::size_t i = static_cast<std::size_t>((1 * 2 + h) * kHeadDim + d);
        EXPECT_TRUE(std::isfinite(__half2float(h_out[i])));
      }
    }
  }
}

TEST(SwigluKernelTest, SeparateFusedAndInPlace) {
  baryte::CudaStream stream;

  // Separate SwiGLU across odd numel values and in-place aliasing
  const std::vector<std::int64_t> numels = {1, 7, 13, 1025, 4099};
  for (std::size_t idx = 0; idx < numels.size(); ++idx) {
    const std::int64_t n = numels[idx];
    const auto h_gate = make_random_halfs(static_cast<std::size_t>(n),
                                          900u + static_cast<std::uint32_t>(idx), -1.2f, 1.2f);
    const auto h_up = make_random_halfs(static_cast<std::size_t>(n),
                                        1000u + static_cast<std::uint32_t>(idx), -1.2f, 1.2f);

    std::vector<double> ref(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
      const double g = static_cast<double>(__half2float(h_gate[static_cast<std::size_t>(i)]));
      const double u = static_cast<double>(__half2float(h_up[static_cast<std::size_t>(i)]));
      ref[static_cast<std::size_t>(i)] = (g / (1.0 + std::exp(-g))) * u;
    }

    auto d_gate = upload_vec(h_gate, stream.get());
    auto d_up = upload_vec(h_up, stream.get());
    baryte::DeviceBuffer d_out(h_gate.size() * sizeof(__half));

    baryte::kernels::launch_swiglu_f16(
        d_gate.data_as<__half>(), d_up.data_as<__half>(), d_out.data_as<__half>(), n, stream.get());
    auto h_out = download_vec<__half>(d_out, h_gate.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_out, ref);

    // In-place: out == gate
    baryte::kernels::launch_swiglu_f16(
        d_gate.data_as<__half>(), d_up.data_as<__half>(), d_gate.data_as<__half>(), n, stream.get());
    auto h_ip_gate = download_vec<__half>(d_gate, h_gate.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_ip_gate, ref);

    // In-place: out == up
    d_gate = upload_vec(h_gate, stream.get());
    baryte::kernels::launch_swiglu_f16(
        d_gate.data_as<__half>(), d_up.data_as<__half>(), d_up.data_as<__half>(), n, stream.get());
    auto h_ip_up = download_vec<__half>(d_up, h_up.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_ip_up, ref);
  }

  // Fused SwiGLU across odd intermediate sizes
  const std::vector<std::pair<std::int64_t, std::int64_t>> fused_shapes = {
      {1, 1},
      {7, 13},
      {5, 255},
      {3, 1025},
  };
  for (std::size_t idx = 0; idx < fused_shapes.size(); ++idx) {
    const std::int64_t rows = fused_shapes[idx].first;
    const std::int64_t inter = fused_shapes[idx].second;
    const auto h_gu = make_random_halfs(static_cast<std::size_t>(rows * 2 * inter),
                                        1100u + static_cast<std::uint32_t>(idx), -1.2f, 1.2f);
    std::vector<double> ref(static_cast<std::size_t>(rows * inter));
    for (std::int64_t r = 0; r < rows; ++r) {
      for (std::int64_t c = 0; c < inter; ++c) {
        const std::size_t g_idx = static_cast<std::size_t>(r * 2 * inter + c);
        const std::size_t u_idx = static_cast<std::size_t>(r * 2 * inter + inter + c);
        const double g = static_cast<double>(__half2float(h_gu[g_idx]));
        const double u = static_cast<double>(__half2float(h_gu[u_idx]));
        ref[static_cast<std::size_t>(r * inter + c)] = (g / (1.0 + std::exp(-g))) * u;
      }
    }

    auto d_gu = upload_vec(h_gu, stream.get());
    baryte::DeviceBuffer d_out(ref.size() * sizeof(__half));
    baryte::kernels::launch_swiglu_fused_f16(
        d_gu.data_as<__half>(), d_out.data_as<__half>(), rows, inter, stream.get());
    auto h_out = download_vec<__half>(d_out, ref.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_out, ref);
  }

  // Empty no-ops
  baryte::kernels::launch_swiglu_f16(nullptr, nullptr, nullptr, 0, stream.get());
  baryte::kernels::launch_swiglu_fused_f16(nullptr, nullptr, 0, 128, stream.get());
  stream.synchronize();
}

TEST(EmbeddingKernelTest, Int64Int32OddWidthAndOobGuard) {
  baryte::CudaStream stream;

  constexpr std::int64_t kVocab = 37;
  const std::vector<std::int64_t> hidden_sizes = {1, 13, 127, 512, 1025};
  const std::vector<std::int64_t> ids_i64 = {0, 36, -1, 15, 37, -100, 7};
  const std::vector<std::int32_t> ids_i32 = {0, 36, -1, 15, 37, -100, 7};
  const std::int64_t num_tokens = static_cast<std::int64_t>(ids_i64.size());

  for (std::size_t idx = 0; idx < hidden_sizes.size(); ++idx) {
    const std::int64_t hidden = hidden_sizes[idx];
    const auto h_w = make_random_halfs(static_cast<std::size_t>(kVocab * hidden),
                                       1200u + static_cast<std::uint32_t>(idx), -2.0f, 2.0f);

    auto d_w = upload_vec(h_w, stream.get());
    auto d_ids64 = upload_vec(ids_i64, stream.get());
    auto d_ids32 = upload_vec(ids_i32, stream.get());
    baryte::DeviceBuffer d_out64(static_cast<std::size_t>(num_tokens * hidden) * sizeof(__half));
    baryte::DeviceBuffer d_out32(static_cast<std::size_t>(num_tokens * hidden) * sizeof(__half));

    baryte::kernels::launch_embedding_f16(
        d_w.data_as<__half>(), d_ids64.data_as<std::int64_t>(), d_out64.data_as<__half>(),
        num_tokens, kVocab, hidden, stream.get());
    baryte::kernels::launch_embedding_i32_f16(
        d_w.data_as<__half>(), d_ids32.data_as<std::int32_t>(), d_out32.data_as<__half>(),
        num_tokens, kVocab, hidden, stream.get());

    auto h_out64 = download_vec<__half>(d_out64, static_cast<std::size_t>(num_tokens * hidden), stream.get());
    auto h_out32 = download_vec<__half>(d_out32, static_cast<std::size_t>(num_tokens * hidden), stream.get());
    stream.synchronize();

    const std::uint16_t zero_bits = half_bits(__float2half(0.0f));
    for (std::int64_t t = 0; t < num_tokens; ++t) {
      const std::int64_t id = ids_i64[static_cast<std::size_t>(t)];
      const bool in_bounds = (id >= 0 && id < kVocab);
      for (std::int64_t c = 0; c < hidden; ++c) {
        const std::size_t out_idx = static_cast<std::size_t>(t * hidden + c);
        const std::uint16_t expected = in_bounds
            ? half_bits(h_w[static_cast<std::size_t>(id * hidden + c)])
            : zero_bits;
        EXPECT_EQ(half_bits(h_out64[out_idx]), expected);
        EXPECT_EQ(half_bits(h_out32[out_idx]), expected);
      }
    }
  }

  // Empty no-op
  baryte::kernels::launch_embedding_f16(nullptr, nullptr, nullptr, 0, kVocab, 128, stream.get());
  baryte::kernels::launch_embedding_i32_f16(nullptr, nullptr, nullptr, 0, kVocab, 128, stream.get());
  stream.synchronize();
}

TEST(CublasGemmTest, HandleMoveSemanticsAndReset) {
  baryte::kernels::CublasHandle h1;
  ASSERT_NE(h1.get(), nullptr);
  const cublasHandle_t raw = h1.get();

  baryte::kernels::CublasHandle h2(std::move(h1));
  EXPECT_EQ(h1.get(), nullptr);
  EXPECT_EQ(h2.get(), raw);

  baryte::kernels::CublasHandle h3;
  ASSERT_NE(h3.get(), nullptr);
  h3 = std::move(h2);
  EXPECT_EQ(h2.get(), nullptr);
  EXPECT_EQ(h3.get(), raw);

  baryte::CudaStream stream;
  h3.set_stream(stream.get());
  h3.reset();
  EXPECT_EQ(h3.get(), nullptr);
}

TEST(CublasGemmTest, AllTransposeModesAlphaBetaAndEdgeCases) {
  baryte::CudaStream stream;
  baryte::kernels::CublasHandle handle;

  constexpr std::int64_t kM = 7;
  constexpr std::int64_t kN = 13;
  constexpr std::int64_t kK = 19;

  for (int ta = 0; ta <= 1; ++ta) {
    for (int tb = 0; tb <= 1; ++tb) {
      const bool trans_a = (ta != 0);
      const bool trans_b = (tb != 0);
      const std::int64_t a_rows = trans_a ? kK : kM;
      const std::int64_t a_cols = trans_a ? kM : kK;
      const std::int64_t b_rows = trans_b ? kN : kK;
      const std::int64_t b_cols = trans_b ? kK : kN;

      const auto h_a = make_random_halfs(
          static_cast<std::size_t>(a_rows * a_cols),
          1300u + static_cast<std::uint32_t>(ta * 2 + tb), -0.25f, 0.25f);
      const auto h_b = make_random_halfs(
          static_cast<std::size_t>(b_rows * b_cols),
          1400u + static_cast<std::uint32_t>(ta * 2 + tb), -0.25f, 0.25f);
      const auto h_c_init = make_random_halfs(
          static_cast<std::size_t>(kM * kN),
          1500u + static_cast<std::uint32_t>(ta * 2 + tb), -0.5f, 0.5f);

      const float alpha = 1.25f;
      const float beta = -0.5f;
      const auto ref = cpu_gemm(
          h_a, h_b, h_c_init, kM, kN, kK, trans_a, trans_b, alpha, beta, a_cols, b_cols, kN);

      auto d_a = upload_vec(h_a, stream.get());
      auto d_b = upload_vec(h_b, stream.get());
      auto d_c = upload_vec(h_c_init, stream.get());

      baryte::kernels::launch_cublas_gemm_f16(
          handle.get(), d_a.data_as<__half>(), d_b.data_as<__half>(), d_c.data_as<__half>(),
          kM, kN, kK, trans_a, trans_b, alpha, beta, stream.get());
      auto h_c_out = download_vec<__half>(d_c, h_c_init.size(), stream.get());
      stream.synchronize();
      expect_fp16_parity(h_c_out, ref);
    }
  }

  // Non-tight leading dimensions (lda, ldb, ldc) with trans_a=false, trans_b=true
  {
    constexpr std::int64_t l_m = 5;
    constexpr std::int64_t l_n = 9;
    constexpr std::int64_t l_k = 11;
    constexpr std::int64_t lda = 15;
    constexpr std::int64_t ldb = 14;
    constexpr std::int64_t ldc = 12;

    const auto h_a = make_random_halfs(static_cast<std::size_t>(l_m * lda), 1601u, -0.25f, 0.25f);
    const auto h_b = make_random_halfs(static_cast<std::size_t>(l_n * ldb), 1602u, -0.25f, 0.25f);
    const auto h_c_init = make_random_halfs(static_cast<std::size_t>(l_m * ldc), 1603u, -0.5f, 0.5f);
    const auto ref = cpu_gemm(
        h_a, h_b, h_c_init, l_m, l_n, l_k, false, true, 0.75f, 0.25f, lda, ldb, ldc);

    auto d_a = upload_vec(h_a, stream.get());
    auto d_b = upload_vec(h_b, stream.get());
    auto d_c = upload_vec(h_c_init, stream.get());

    baryte::kernels::launch_cublas_gemm_f16(
        handle.get(), d_a.data_as<__half>(), d_b.data_as<__half>(), d_c.data_as<__half>(),
        l_m, l_n, l_k, false, true, 0.75f, 0.25f, stream.get(), lda, ldb, ldc);
    auto h_out = download_vec<__half>(d_c, h_c_init.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_out, ref);
  }

  // k == 0 edge case with non-tight ldc, beta == 0 and beta != 0
  {
    constexpr std::int64_t l_m = 4;
    constexpr std::int64_t l_n = 5;
    constexpr std::int64_t ldc = 8;
    const auto h_c_init = make_random_halfs(static_cast<std::size_t>(l_m * ldc), 1701u, -1.0f, 1.0f);
    const std::vector<__half> empty_ab;

    auto d_c_zero = upload_vec(h_c_init, stream.get());
    const auto ref_zero = cpu_gemm(
        empty_ab, empty_ab, h_c_init, l_m, l_n, 0, false, false, 1.0f, 0.0f, 1, 1, ldc);
    baryte::kernels::launch_cublas_gemm_f16(
        handle.get(), nullptr, nullptr, d_c_zero.data_as<__half>(),
        l_m, l_n, 0, false, false, 1.0f, 0.0f, stream.get(), 1, 1, ldc);
    auto h_out_zero = download_vec<__half>(d_c_zero, h_c_init.size(), stream.get());

    auto d_c_scaled = upload_vec(h_c_init, stream.get());
    const auto ref_scaled = cpu_gemm(
        empty_ab, empty_ab, h_c_init, l_m, l_n, 0, false, false, 1.0f, -0.5f, 1, 1, ldc);
    baryte::kernels::launch_cublas_gemm_f16(
        handle.get(), nullptr, nullptr, d_c_scaled.data_as<__half>(),
        l_m, l_n, 0, false, false, 1.0f, -0.5f, stream.get(), 1, 1, ldc);
    auto h_out_scaled = download_vec<__half>(d_c_scaled, h_c_init.size(), stream.get());
    stream.synchronize();

    expect_fp16_parity(h_out_zero, ref_zero);
    expect_fp16_parity(h_out_scaled, ref_scaled);
  }

  // m == 0 and n == 0 no-ops
  baryte::kernels::launch_cublas_gemm_f16(
      handle.get(), nullptr, nullptr, nullptr,
      0, 13, 19, false, false, 1.0f, 0.0f, stream.get());
  baryte::kernels::launch_cublas_gemm_f16(
      handle.get(), nullptr, nullptr, nullptr,
      7, 0, 19, false, false, 1.0f, 0.0f, stream.get());
  stream.synchronize();
}

TEST(CublasGemmTest, LinearWithAndWithoutBiasAndEmpty) {
  baryte::CudaStream stream;
  baryte::kernels::CublasHandle handle;

  constexpr std::int64_t kM = 7;
  constexpr std::int64_t kN = 13;
  constexpr std::int64_t kK = 19;

  const auto h_x = make_random_halfs(static_cast<std::size_t>(kM * kK), 1801u, -0.5f, 0.5f);
  const auto h_w = make_random_halfs(static_cast<std::size_t>(kN * kK), 1802u, -0.25f, 0.25f);
  const auto h_b = make_random_halfs(static_cast<std::size_t>(kN), 1803u, -0.5f, 0.5f);
  const std::vector<__half> zeros(static_cast<std::size_t>(kM * kN), __float2half(0.0f));

  const auto ref_no_bias = cpu_gemm(
      h_x, h_w, zeros, kM, kN, kK, false, true, 1.0f, 0.0f, kK, kK, kN);
  std::vector<double> ref_bias = ref_no_bias;
  for (std::int64_t r = 0; r < kM; ++r) {
    for (std::int64_t c = 0; c < kN; ++c) {
      ref_bias[static_cast<std::size_t>(r * kN + c)] +=
          static_cast<double>(__half2float(h_b[static_cast<std::size_t>(c)]));
    }
  }

  auto d_x = upload_vec(h_x, stream.get());
  auto d_w = upload_vec(h_w, stream.get());
  auto d_b = upload_vec(h_b, stream.get());
  baryte::DeviceBuffer d_out(static_cast<std::size_t>(kM * kN) * sizeof(__half));

  baryte::kernels::launch_cublas_linear_f16(
      handle.get(), d_x.data_as<__half>(), d_w.data_as<__half>(), nullptr,
      d_out.data_as<__half>(), kM, kN, kK, stream.get());
  auto h_no_bias = download_vec<__half>(d_out, static_cast<std::size_t>(kM * kN), stream.get());
  stream.synchronize();
  expect_fp16_parity(h_no_bias, ref_no_bias);

  baryte::kernels::launch_cublas_linear_f16(
      handle.get(), d_x.data_as<__half>(), d_w.data_as<__half>(), d_b.data_as<__half>(),
      d_out.data_as<__half>(), kM, kN, kK, stream.get());
  auto h_with_bias = download_vec<__half>(d_out, static_cast<std::size_t>(kM * kN), stream.get());
  stream.synchronize();
  expect_fp16_parity(h_with_bias, ref_bias);

  // k == 0 with bias broadcasts bias
  baryte::kernels::launch_cublas_linear_f16(
      handle.get(), nullptr, nullptr, d_b.data_as<__half>(),
      d_out.data_as<__half>(), kM, kN, 0, stream.get());
  auto h_k0_bias = download_vec<__half>(d_out, static_cast<std::size_t>(kM * kN), stream.get());
  stream.synchronize();
  for (std::int64_t r = 0; r < kM; ++r) {
    for (std::int64_t c = 0; c < kN; ++c) {
      EXPECT_EQ(half_bits(h_k0_bias[static_cast<std::size_t>(r * kN + c)]),
                half_bits(h_b[static_cast<std::size_t>(c)]));
    }
  }

  // m == 0 and n == 0 no-ops
  baryte::kernels::launch_cublas_linear_f16(
      handle.get(), nullptr, nullptr, nullptr, nullptr, 0, kN, kK, stream.get());
  baryte::kernels::launch_cublas_linear_f16(
      handle.get(), nullptr, nullptr, nullptr, nullptr, kM, 0, kK, stream.get());
  stream.synchronize();
}

TEST(VectorAddTest, InPlaceAliasingF32AndF16) {
  baryte::CudaStream stream;
  constexpr std::int64_t kN = 1027;

  // FP32: out == a, out == b, and out == a == b
  std::vector<float> h_a32(kN), h_b32(kN);
  for (std::int64_t i = 0; i < kN; ++i) {
    h_a32[static_cast<std::size_t>(i)] = 0.25f * static_cast<float>(i % 37) - 3.0f;
    h_b32[static_cast<std::size_t>(i)] = -0.5f * static_cast<float>(i % 29) + 1.5f;
  }
  auto d_a32 = upload_vec(h_a32, stream.get());
  auto d_b32 = upload_vec(h_b32, stream.get());
  baryte::kernels::launch_vector_add_f32(d_a32.data_as<float>(), d_b32.data_as<float>(),
                                         d_a32.data_as<float>(), kN, stream.get());
  auto h_out_a = download_vec<float>(d_a32, static_cast<std::size_t>(kN), stream.get());

  baryte::kernels::launch_vector_add_f32(d_b32.data_as<float>(), d_b32.data_as<float>(),
                                         d_b32.data_as<float>(), kN, stream.get());
  auto h_out_self = download_vec<float>(d_b32, static_cast<std::size_t>(kN), stream.get());
  stream.synchronize();

  for (std::int64_t i = 0; i < kN; ++i) {
    const std::size_t u = static_cast<std::size_t>(i);
    EXPECT_FLOAT_EQ(h_out_a[u], h_a32[u] + h_b32[u]);
    EXPECT_FLOAT_EQ(h_out_self[u], h_b32[u] + h_b32[u]);
  }

  // FP16: out == a and out == b
  const auto h_a16 = make_random_halfs(static_cast<std::size_t>(kN), 1901u, -2.0f, 2.0f);
  const auto h_b16 = make_random_halfs(static_cast<std::size_t>(kN), 1902u, -2.0f, 2.0f);
  auto d_a16 = upload_vec(h_a16, stream.get());
  auto d_b16 = upload_vec(h_b16, stream.get());
  baryte::kernels::launch_vector_add_f16(d_a16.data_as<__half>(), d_b16.data_as<__half>(),
                                         d_a16.data_as<__half>(), kN, stream.get());
  auto h_out16 = download_vec<__half>(d_a16, static_cast<std::size_t>(kN), stream.get());
  stream.synchronize();

  for (std::int64_t i = 0; i < kN; ++i) {
    const std::size_t u = static_cast<std::size_t>(i);
    const __half expected = __float2half(__half2float(h_a16[u]) + __half2float(h_b16[u]));
    EXPECT_EQ(half_bits(h_out16[u]), half_bits(expected));
  }
}
