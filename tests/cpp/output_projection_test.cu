#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "core/cuda_graph.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/linear/output_projection.h"

namespace baryte::kernels {
namespace {

using Halfs = std::vector<__half>;

Halfs random_halfs(std::size_t count, float scale, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, scale);
  Halfs out(count);
  for (auto& v : out) v = __float2half(normal(rng));
  return out;
}

struct Projection {
  CudaStream stream;
  std::int64_t n, k;
  Halfs tokens, rows;
  DeviceBuffer x, weight, out;

  Projection(std::int64_t vocab, std::int64_t hidden, int max_tokens)
      : n(vocab), k(hidden), tokens(random_halfs(max_tokens * hidden, 1.0f, 1)),
        rows(random_halfs(vocab * hidden, 0.2f, 2)), x(tokens.size() * sizeof(__half)),
        weight(rows.size() * sizeof(__half)), out((max_tokens * vocab + 2 * kGuard) * sizeof(__half)) {
    set_tokens(tokens);
    weight.copy_from_host_async(rows.data(), weight.size_bytes(), stream.get());
  }

  void set_tokens(const Halfs& halfs) { x.copy_from_host_async(halfs.data(), x.size_bytes(), stream.get()); }

  // Runs `launch` into an output between two guards, `shift` halfs away from full alignment.
  template <typename Launch>
  Halfs run(std::int64_t m, int shift, Launch launch) {
    BARYTE_CUDA_CHECK(cudaMemsetAsync(out.data(), 0x5a, out.size_bytes(), stream.get()));
    launch(out.data_as<__half>() + kGuard + shift);
    stream.synchronize();
    Halfs all(out.size_bytes() / sizeof(__half));
    out.copy_to_host(all.data(), out.size_bytes());
    const auto begin = all.begin() + kGuard + shift, end = begin + m * n;
    const auto untouched = [](__half h) { return __half_as_ushort(h) == 0x5a5a; };
    EXPECT_TRUE(std::all_of(all.begin(), begin, untouched) && std::all_of(end, all.end(), untouched));
    return {begin, end};
  }
  Halfs project(std::int64_t m, std::int64_t first = 0, int shift = 0) {
    return run(m, shift, [&](__half* to) {
      launch_output_projection_f16(x.data_as<__half>() + first * k, weight.data_as<__half>(), to, m, n, k,
                                   stream.get());
    });
  }

  // Compares the first rows with FP64 sums. cuBLAS would not do, it adds in FP16 at some of these shapes.
  void check(const Halfs& actual) {
    if (exact.empty()) {
      const auto floats = [](const Halfs& in) {
        std::vector<float> out(in.size());
        std::transform(in.begin(), in.end(), out.begin(), [](__half h) { return __half2float(h); });
        return out;
      };
      const auto a = floats(tokens), b = floats(rows);
      for (std::size_t t = 0; t < a.size(); t += k) {
        for (std::size_t r = 0; r < b.size(); r += k) {
          double sum = 0;
          for (std::int64_t i = 0; i < k; ++i) sum += double(a[t + i]) * b[r + i];
          exact.push_back(sum);
        }
      }
    }
    for (std::size_t row = 0; row < actual.size(); row += n) {
      double error = 0, norm = 0;
      for (std::size_t i = row; i < row + n; ++i) {
        const double v = __half2float(actual[i]), want = exact[i];
        // Half a unit in the last place for rounding to FP16, and a little for the FP32 sum.
        ASSERT_LE(std::abs(v - want), 0x1p-11 * std::abs(want) + 2e-4) << "row " << row / n << " of " << n;
        error += (v - want) * (v - want);
        norm += want * want;
      }
      ASSERT_LE(std::sqrt(error), 5e-4 * std::sqrt(norm) + 1e-6) << "row " << row / n << " of " << n;
    }
  }

  static constexpr int kGuard = 64;
  std::vector<double> exact;
};

bool same_bits(const __half* a, const __half* b, std::size_t count) {
  return !std::memcmp(a, b, count * sizeof(__half));
}

}  // namespace

TEST(OutputProjection, EveryBatchSizeGivesTheSameRows) {
  Projection p(1040, 512, 128);
  const Halfs all = p.project(128);
  p.check(all);
  for (int m = 1; m < 128; ++m) {
    const int first = 5 * m % (129 - m);
    const Halfs some = p.project(m, first);
    ASSERT_TRUE(same_bits(some.data(), all.data() + first * p.n, some.size())) << m << " rows";
  }
}

// One block per SM: vocabularies of less than a row for each, exactly one or two turns on 20 and on 68 SMs,
// and every kind of remainder.
TEST(OutputProjection, SharesOutAnyVocabulary) {
  for (const int n : {1, 8, 17, 100, 321, 2560, 2561, 5120, 5190, 8704, 8712, 17408, 20001}) {
    Projection p(n, 256, 100);
    for (const int m : {1, 16, 40, 64, 66, 100}) p.check(p.project(m));
  }
}

// Several turns of rows with more than two chunks of K each, for both tile shapes.
TEST(OutputProjection, CarriesOnWithTheNextRows) {
  Projection p(18000, 768, 70);
  for (const int m : {5, 40, 70}) p.check(p.project(m));
}

TEST(OutputProjection, MoreRowsThanOneBlockHolds) {
  Projection p(700, 768, 300);
  p.check(p.project(300));
}

TEST(OutputProjection, WritesToAnyAddress) {
  Projection p(1000, 256, 80);
  for (const int m : {7, 80}) {
    const Halfs want = p.project(m);
    for (const int shift : {1, 2, 5}) {
      const Halfs out = p.project(m, 0, shift);
      EXPECT_TRUE(same_bits(out.data(), want.data(), want.size()));
    }
  }
}

TEST(OutputProjection, NonFiniteRowsStayAlone) {
  Projection p(3000, 512, 128);
  for (const int m : {3, 40, 128}) {
    Halfs tokens = p.tokens;
    const Halfs want = p.project(m);
    std::fill_n(tokens.begin(), p.k, __float2half(std::numeric_limits<float>::quiet_NaN()));
    tokens[(m - 1) * p.k + 100] = __float2half(std::numeric_limits<float>::infinity());
    p.set_tokens(tokens);
    const Halfs out = p.project(m);
    EXPECT_TRUE(same_bits(out.data() + p.n, want.data() + p.n, (m - 2) * p.n));
    for (int i = 0; i < p.n; ++i) {
      ASSERT_TRUE(std::isnan(__half2float(out[i])));
      ASSERT_FALSE(std::isfinite(__half2float(out[(m - 1) * p.n + i])));
    }
    p.set_tokens(p.tokens);
  }
}

TEST(OutputProjection, ReplaysFromAGraph) {
  Projection p(9000, 512, 128);
  for (const int m : {1, 20, 57, 72, 128}) {
    auto* to = p.out.data_as<__half>() + Projection::kGuard;
    const CudaGraph graph(p.stream.get(), [&] {
      launch_output_projection_f16(p.x.data_as<__half>(), p.weight.data_as<__half>(), to, m, p.n, p.k,
                                   p.stream.get());
    });
    for (unsigned seed = 10; seed < 13; ++seed) {
      const Halfs tokens = random_halfs(p.tokens.size(), 1.0f, seed);
      p.set_tokens(tokens);
      const Halfs eager = p.project(m);
      const Halfs replay = p.run(m, 0, [&](__half*) { graph.launch(p.stream.get()); });
      EXPECT_TRUE(same_bits(replay.data(), eager.data(), eager.size())) << m << " rows";
    }
  }
}

TEST(OutputProjection, RejectsWhatItCannotRun) {
  Projection p(64, 256, 2);
  const auto run = [&](std::int64_t m, std::int64_t n, std::int64_t k, int shift = 0) {
    launch_output_projection_f16(p.x.data_as<__half>() + shift, p.weight.data_as<__half>(),
                                 p.out.data_as<__half>(), m, n, k, p.stream.get());
  };
  EXPECT_THROW(run(-1, 64, 256), std::invalid_argument);
  EXPECT_THROW(run(1, -1, 256), std::invalid_argument);
  for (const int k : {0, 8, 128, 264}) EXPECT_THROW(run(1, 64, k), std::invalid_argument);
  EXPECT_THROW(run(1, 64, 256, 1), std::invalid_argument);
  EXPECT_THROW(launch_output_projection_f16(nullptr, p.weight.data_as<__half>(), p.out.data_as<__half>(), 1,
                                            64, 256, p.stream.get()),
               std::invalid_argument);
  EXPECT_NO_THROW(run(0, 64, 256));
  EXPECT_NO_THROW(run(1, 0, 256));
}

}  // namespace baryte::kernels
