#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/moe/align_plan.h"
#include "kernels/moe/ref_moe.h"
#include "kernels/moe/router_topk.h"

namespace {

std::vector<__half> make_random_halfs(std::size_t count, std::uint32_t seed, float low,
                                      float high) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<__half> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = __float2half(dist(rng));
  }
  return out;
}

std::vector<float> make_random_floats(std::size_t count, std::uint32_t seed, float low,
                                      float high) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = dist(rng);
  }
  return out;
}

std::uint16_t half_bits(__half h) {
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

std::uint32_t float_bits(float f) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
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
std::vector<T> download_vec(const baryte::DeviceBuffer& buf, std::size_t count,
                            cudaStream_t stream) {
  std::vector<T> host(count);
  if (count > 0) {
    buf.copy_to_host_async(host.data(), count * sizeof(T), stream);
  }
  return host;
}

void expect_fp16_parity(const std::vector<__half>& actual, const std::vector<double>& reference,
                        double max_abs_tol = 1e-3, double min_cos_sim = 0.9999) {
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
    max_abs_err = (std::max)(max_abs_err, err);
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

struct CpuTopkResult {
  std::vector<double> weights;
  std::vector<std::int32_t> ids;
};

CpuTopkResult cpu_topk_softmax_f64(const std::vector<__half>& router_logits,
                                   std::int64_t num_tokens, std::int64_t num_experts,
                                   std::int64_t top_k, bool norm_topk_prob) {
  CpuTopkResult result;
  result.weights.resize(static_cast<std::size_t>(num_tokens * top_k));
  result.ids.resize(static_cast<std::size_t>(num_tokens * top_k));

  for (std::int64_t t = 0; t < num_tokens; ++t) {
    const std::size_t logit_base = static_cast<std::size_t>(t * num_experts);
    double max_val = -std::numeric_limits<double>::infinity();
    for (std::int64_t e = 0; e < num_experts; ++e) {
      const double v = static_cast<double>(__half2float(router_logits[logit_base + static_cast<std::size_t>(e)]));
      max_val = (std::max)(max_val, v);
    }

    std::vector<double> probs(static_cast<std::size_t>(num_experts), 0.0);
    double sum_exp = 0.0;
    for (std::int64_t e = 0; e < num_experts; ++e) {
      const double v = static_cast<double>(__half2float(router_logits[logit_base + static_cast<std::size_t>(e)]));
      const double p = std::exp(v - max_val);
      probs[static_cast<std::size_t>(e)] = p;
      sum_exp += p;
    }

    std::vector<std::pair<double, std::int32_t>> pairs(static_cast<std::size_t>(num_experts));
    for (std::int64_t e = 0; e < num_experts; ++e) {
      const double prob = (sum_exp > 0.0) ? (probs[static_cast<std::size_t>(e)] / sum_exp) : 0.0;
      pairs[static_cast<std::size_t>(e)] = {prob, static_cast<std::int32_t>(e)};
    }

    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) {
        return a.first > b.first;
      }
      return a.second < b.second;
    });

    const std::size_t out_base = static_cast<std::size_t>(t * top_k);
    double topk_sum = 0.0;
    for (std::int64_t k = 0; k < top_k; ++k) {
      result.weights[out_base + static_cast<std::size_t>(k)] = pairs[static_cast<std::size_t>(k)].first;
      result.ids[out_base + static_cast<std::size_t>(k)] = pairs[static_cast<std::size_t>(k)].second;
      topk_sum += pairs[static_cast<std::size_t>(k)].first;
    }
    if (norm_topk_prob && topk_sum > 0.0) {
      for (std::int64_t k = 0; k < top_k; ++k) {
        result.weights[out_base + static_cast<std::size_t>(k)] /= topk_sum;
      }
    }
  }
  return result;
}

std::vector<double> cpu_ref_moe_f64(const std::vector<__half>& hidden_states,
                                    const std::vector<__half>& router_weight,
                                    const std::vector<__half>& w_gate,
                                    const std::vector<__half>& w_up,
                                    const std::vector<__half>& w_down, std::int64_t num_tokens,
                                    std::int64_t hidden_size, std::int64_t moe_intermediate_size,
                                    std::int64_t num_experts, std::int64_t top_k,
                                    bool norm_topk_prob) {
  std::vector<double> out(static_cast<std::size_t>(num_tokens * hidden_size), 0.0);
  const std::size_t expert_stride =
      static_cast<std::size_t>(moe_intermediate_size * hidden_size);

  for (std::int64_t t = 0; t < num_tokens; ++t) {
    const std::size_t h_base = static_cast<std::size_t>(t * hidden_size);

    // 1. Router logits in FP64
    std::vector<double> logits(static_cast<std::size_t>(num_experts), 0.0);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (std::int64_t e = 0; e < num_experts; ++e) {
      const std::size_t r_base = static_cast<std::size_t>(e * hidden_size);
      double acc = 0.0;
      for (std::int64_t h = 0; h < hidden_size; ++h) {
        acc += static_cast<double>(__half2float(hidden_states[h_base + static_cast<std::size_t>(h)])) *
               static_cast<double>(__half2float(router_weight[r_base + static_cast<std::size_t>(h)]));
      }
      logits[static_cast<std::size_t>(e)] = acc;
      max_logit = (std::max)(max_logit, acc);
    }

    // 2. Softmax + top-k
    std::vector<double> probs(static_cast<std::size_t>(num_experts), 0.0);
    double sum_exp = 0.0;
    for (std::int64_t e = 0; e < num_experts; ++e) {
      const double p = std::exp(logits[static_cast<std::size_t>(e)] - max_logit);
      probs[static_cast<std::size_t>(e)] = p;
      sum_exp += p;
    }

    std::vector<std::pair<double, std::int32_t>> pairs(static_cast<std::size_t>(num_experts));
    for (std::int64_t e = 0; e < num_experts; ++e) {
      pairs[static_cast<std::size_t>(e)] = {
          (sum_exp > 0.0) ? (probs[static_cast<std::size_t>(e)] / sum_exp) : 0.0,
          static_cast<std::int32_t>(e)};
    }
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) {
        return a.first > b.first;
      }
      return a.second < b.second;
    });

    double topk_sum = 0.0;
    for (std::int64_t k = 0; k < top_k; ++k) {
      topk_sum += pairs[static_cast<std::size_t>(k)].first;
    }

    // 3. Weighted sum over selected experts
    std::vector<double> swiglu_buf(static_cast<std::size_t>(moe_intermediate_size), 0.0);
    for (std::int64_t k = 0; k < top_k; ++k) {
      const double weight =
          (norm_topk_prob && topk_sum > 0.0)
              ? (pairs[static_cast<std::size_t>(k)].first / topk_sum)
              : pairs[static_cast<std::size_t>(k)].first;
      const std::size_t e = static_cast<std::size_t>(pairs[static_cast<std::size_t>(k)].second);
      const std::size_t w_base = e * expert_stride;

      for (std::int64_t i = 0; i < moe_intermediate_size; ++i) {
        const std::size_t row_base = w_base + static_cast<std::size_t>(i * hidden_size);
        double gate_acc = 0.0;
        double up_acc = 0.0;
        for (std::int64_t h = 0; h < hidden_size; ++h) {
          const double x =
              static_cast<double>(__half2float(hidden_states[h_base + static_cast<std::size_t>(h)]));
          gate_acc += x * static_cast<double>(__half2float(w_gate[row_base + static_cast<std::size_t>(h)]));
          up_acc += x * static_cast<double>(__half2float(w_up[row_base + static_cast<std::size_t>(h)]));
        }
        const double silu_g = gate_acc / (1.0 + std::exp(-gate_acc));
        swiglu_buf[static_cast<std::size_t>(i)] = silu_g * up_acc;
      }

      for (std::int64_t h = 0; h < hidden_size; ++h) {
        const std::size_t row_base =
            w_base + static_cast<std::size_t>(h * moe_intermediate_size);
        double down_acc = 0.0;
        for (std::int64_t i = 0; i < moe_intermediate_size; ++i) {
          down_acc += swiglu_buf[static_cast<std::size_t>(i)] *
                      static_cast<double>(
                          __half2float(w_down[row_base + static_cast<std::size_t>(i)]));
        }
        out[h_base + static_cast<std::size_t>(h)] += weight * down_acc;
      }
    }
  }
  return out;
}

// Create well-separated router logits by assigning distinct values per token row so FP16/FP32/FP64
// ordering is unambiguous when testing random shapes.
std::vector<__half> make_distinct_router_logits(std::int64_t num_tokens, std::int64_t num_experts,
                                                std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<__half> out(static_cast<std::size_t>(num_tokens * num_experts));
  std::vector<std::int64_t> perm(static_cast<std::size_t>(num_experts));
  std::iota(perm.begin(), perm.end(), 0);
  for (std::int64_t t = 0; t < num_tokens; ++t) {
    std::shuffle(perm.begin(), perm.end(), rng);
    const std::size_t base = static_cast<std::size_t>(t * num_experts);
    for (std::int64_t rank = 0; rank < num_experts; ++rank) {
      // Spread logits cleanly over [-4.0, +4.0] while keeping top experts well separated.
      const float val = (rank < 32) ? (4.0f - 0.125f * static_cast<float>(rank))
                                    : (-1.0f - 3.0f * static_cast<float>(rank - 32) /
                                                   static_cast<float>((std::max<std::int64_t>)(1, num_experts - 32)));
      out[base + static_cast<std::size_t>(perm[static_cast<std::size_t>(rank)])] =
          __float2half(val);
    }
  }
  return out;
}

// Generate random FP16 hidden states where every token's FP64 router logit margin between rank
// (top_k - 1) and rank top_k is at least `min_margin`, preventing spurious FP16 router-GEMM
// rounding flips against the pure FP64 oracle.
std::vector<__half> make_clear_margin_hidden_states(const std::vector<__half>& router_weight,
                                                    std::int64_t num_tokens,
                                                    std::int64_t hidden_size,
                                                    std::int64_t num_experts, std::int64_t top_k,
                                                    std::uint32_t seed, float low, float high,
                                                    double min_margin = 0.02) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<__half> out(static_cast<std::size_t>(num_tokens * hidden_size));
  std::vector<double> logits(static_cast<std::size_t>(num_experts));

  for (std::int64_t t = 0; t < num_tokens; ++t) {
    const std::size_t h_base = static_cast<std::size_t>(t * hidden_size);
    for (int attempt = 0; attempt < 256; ++attempt) {
      for (std::int64_t h = 0; h < hidden_size; ++h) {
        out[h_base + static_cast<std::size_t>(h)] = __float2half(dist(rng));
      }
      if (top_k >= num_experts) {
        break;
      }
      for (std::int64_t e = 0; e < num_experts; ++e) {
        const std::size_t r_base = static_cast<std::size_t>(e * hidden_size);
        double acc = 0.0;
        for (std::int64_t h = 0; h < hidden_size; ++h) {
          acc += static_cast<double>(__half2float(out[h_base + static_cast<std::size_t>(h)])) *
                 static_cast<double>(__half2float(router_weight[r_base + static_cast<std::size_t>(h)]));
        }
        logits[static_cast<std::size_t>(e)] = acc;
      }
      std::sort(logits.begin(), logits.end(), std::greater<double>{});
      const double margin =
          logits[static_cast<std::size_t>(top_k - 1)] - logits[static_cast<std::size_t>(top_k)];
      if (margin >= min_margin) {
        break;
      }
    }
  }
  return out;
}

}  // namespace

static void check_router_graph(int t, int h, int e, int expected_resets) {
  SCOPED_TRACE(::testing::Message() << "T=" << t << ", H=" << h << ", E=" << e);
  baryte::CudaStream stream;
  auto x = upload_vec(std::vector<__half>(t * h, __float2half(1.f)), stream.get());
  auto w = upload_vec(std::vector<__half>(e * h, __float2half(0.f)), stream.get());
  baryte::DeviceBuffer weights(t * 8 * sizeof(float)), ids(t * 8 * sizeof(int));
  baryte::DeviceBuffer counts(e * sizeof(int));
  BARYTE_CUDA_CHECK(cudaMemsetAsync(counts.data(), 0x55, counts.size_bytes(), stream.get()));
  stream.synchronize();

  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  BARYTE_CUDA_CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
  baryte::kernels::launch_moe_router_topk_f16(
      x.data_as<__half>(), w.data_as<__half>(), weights.data_as<float>(), ids.data_as<int>(),
      counts.data_as<int>(), t, h, e, true, stream.get());
  BARYTE_CUDA_CHECK(cudaStreamEndCapture(stream.get(), &graph));
  std::size_t n = 0;
  BARYTE_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
  std::vector<cudaGraphNode_t> nodes(n);
  BARYTE_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &n));
  int kernels = 0, resets = 0;
  for (const auto node : nodes) {
    cudaGraphNodeType type{};
    BARYTE_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    kernels += type == cudaGraphNodeTypeKernel;
    resets += type == cudaGraphNodeTypeMemset;
  }
  EXPECT_EQ(n, 1u + expected_resets);
  EXPECT_EQ(kernels, 1);
  EXPECT_EQ(resets, expected_resets);
  BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, stream.get()));
  BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, stream.get()));
  const auto prob = download_vec<float>(weights, t * 8, stream.get());
  const auto idx = download_vec<int>(ids, t * 8, stream.get());
  const auto hist = download_vec<int>(counts, e, stream.get());
  stream.synchronize();
  BARYTE_CUDA_CHECK(cudaGraphExecDestroy(exec));
  BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));
  for (int i = 0; i < t * 8; ++i) {
    EXPECT_EQ(idx[i], i % 8);
    EXPECT_EQ(prob[i], 0.125f);
  }
  for (int i = 0; i < e; ++i) EXPECT_EQ(hist[i], i < 8 ? t : 0);
}

TEST(MoeRouterTopkTest, CaptureOneKernelAndResetCountsOnReplay) {
  check_router_graph(19, 16, 128, 1);
  check_router_graph(9, 2048, 64, 1);
}

TEST(MoeRouterTopkTest, SingleBlockOverwritesCountsWithoutMemset) {
  for (int experts : {64, 128}) {
    check_router_graph(1, 2048, experts, 0);
    check_router_graph(8, 2048, experts, 0);
    check_router_graph(3, 17, experts, 0);
  }
}

TEST(MoeRouterTopkTest, RejectInvalidDimensionsAndPointersBeforeLaunch) {
  using baryte::kernels::launch_moe_router_topk_f16;
  baryte::DeviceBuffer counts(64 * sizeof(int));
  auto run = [&](std::int64_t t, std::int64_t h, int e) {
    launch_moe_router_topk_f16(nullptr, nullptr, nullptr, nullptr, counts.data_as<int>(),
                               t, h, e, false, nullptr);
  };
  EXPECT_THROW(run(1, 16, 64), std::invalid_argument);
  EXPECT_THROW(run(-1, 16, 64), std::invalid_argument);
  EXPECT_THROW(run(0, 16, 63), std::invalid_argument);
  EXPECT_THROW(run(0, 0, 64), std::invalid_argument);
  EXPECT_THROW(run(0, 1LL << 32, 64), std::invalid_argument);
  EXPECT_THROW(run(1LL << 32, 16, 64), std::invalid_argument);
  EXPECT_THROW(launch_moe_router_topk_f16(nullptr, nullptr, nullptr, nullptr, nullptr,
                                           0, 16, 64, false, nullptr), std::invalid_argument);
}

TEST(MoeAlignPlanTest, SingleKernelReplaysChangingRoutesWithoutHostRoundTrip) {
  using baryte::kernels::TileDesc;
  constexpr int experts = 128, n = experts * 17, tokens = n / 8;
  constexpr int input_words = n + experts;
  constexpr int capacity = 2 * experts;
  ASSERT_EQ(baryte::kernels::moe_tile_capacity(tokens, experts), capacity);
  // Replay a maximum-length queue, collapse to the last expert, then
  // restore the first input. Keep every result for inspection after replay.
  std::vector<int> routes(2 * input_words);
  for (int i = 0; i < n; ++i) {
    routes[i] = i % experts;
    routes[input_words + i] = experts - 1;
    ++routes[n + routes[i]];
    ++routes[input_words + n + routes[input_words + i]];
  }
  baryte::CudaStream stream;
  auto staged = upload_vec(routes, stream.get());
  baryte::DeviceBuffer input(input_words * sizeof(int));
  constexpr int output_words = experts + 1 + n + 3 * capacity + 1;
  baryte::DeviceBuffer output(output_words * sizeof(int)), snapshots(3 * output.size_bytes());
  auto* ids = input.data_as<int>();
  auto* offsets = output.data_as<int>();
  auto* gather = offsets + experts + 1;
  auto* queue = reinterpret_cast<TileDesc*>(gather + n);
  auto* total = offsets + output_words - 1;
  stream.synchronize();

  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  BARYTE_CUDA_CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
  baryte::kernels::launch_moe_align_plan(ids, ids + n, offsets, gather, queue, total,
                                         tokens, experts, stream.get());
  BARYTE_CUDA_CHECK(cudaStreamEndCapture(stream.get(), &graph));
  std::size_t nodes = 0;
  BARYTE_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
  EXPECT_EQ(nodes, 1u);
  cudaGraphNode_t node{};
  nodes = 1;
  BARYTE_CUDA_CHECK(cudaGraphGetNodes(graph, &node, &nodes));
  cudaGraphNodeType type{};
  BARYTE_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
  EXPECT_EQ(type, cudaGraphNodeTypeKernel);
  BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  for (int i = 0; i < 3; ++i) {
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(ids, staged.data_as<int>() + (i % 2) * input_words,
                                      input.size_bytes(), cudaMemcpyDeviceToDevice, stream.get()));
    BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, stream.get()));
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(snapshots.data_as<int>() + i * output_words, offsets,
                                      output.size_bytes(), cudaMemcpyDeviceToDevice, stream.get()));
  }
  const auto results = download_vec<int>(snapshots, 3 * output_words, stream.get());
  stream.synchronize();
  BARYTE_CUDA_CHECK(cudaGraphExecDestroy(exec));
  BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));

  for (int i = 0; i < 3; ++i) {
    SCOPED_TRACE(i);
    const bool collapsed = i == 1;
    const auto* out = results.data() + i * output_words;
    const int live = collapsed ? n / 16 : capacity;
    ASSERT_EQ(out[output_words - 1], live);
    for (int e = 0; e < experts; ++e) ASSERT_EQ(out[e], collapsed ? 0 : e * 17);
    ASSERT_EQ(out[experts], n);
    const auto* indices = out + experts + 1;
    for (int j = 0; j < n; ++j) {
      ASSERT_EQ(indices[j], collapsed ? j : (j % 17) * experts + j / 17);
    }
    const auto* tiles = indices + n;
    for (int j = 0; j < live; ++j) {
      const int e = collapsed ? experts - 1 : j % experts;
      const bool tail = !collapsed && j >= experts;
      ASSERT_EQ(tiles[3 * j], e);
      ASSERT_EQ(tiles[3 * j + 1], collapsed ? j * 16 : e * 17 + (tail ? 16 : 0));
      ASSERT_EQ(tiles[3 * j + 2], tail ? 1 : 16);
    }
    for (int j = 3 * live; j < 3 * capacity; ++j) ASSERT_EQ(tiles[j], 0);
  }
}

TEST(MoeAlignPlanTest, RejectInvalidDimensionsAndPointersBeforeLaunch) {
  using baryte::kernels::launch_moe_align_plan;
  using baryte::kernels::moe_tile_capacity;
  EXPECT_THROW((void)moe_tile_capacity(-1, 64), std::invalid_argument);
  EXPECT_THROW((void)moe_tile_capacity(1LL << 28, 128), std::invalid_argument);
  EXPECT_THROW((void)moe_tile_capacity(1, 127), std::invalid_argument);
  EXPECT_EQ(moe_tile_capacity(0, 128), 0);
  EXPECT_EQ(moe_tile_capacity(1, 64), 8);
  EXPECT_EQ(moe_tile_capacity(4096, 128), 2168);
  EXPECT_THROW(launch_moe_align_plan(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     0, 64, nullptr), std::invalid_argument);
  baryte::DeviceBuffer buffer(131 * sizeof(int));
  auto* p = buffer.data_as<int>();
  EXPECT_THROW(launch_moe_align_plan(nullptr, p, p + 64, nullptr, nullptr, p + 129,
                                     1, 64, nullptr), std::invalid_argument);
}

TEST(RefTopkSoftmaxTest, ExactParityAcrossShapesAndFallbackPath) {
  baryte::CudaStream stream;

  struct TopkCase {
    std::int64_t num_tokens;
    std::int64_t num_experts;
    std::int64_t top_k;
    bool norm_topk_prob;
  };

  const std::vector<TopkCase> cases = {
      {4, 1, 1, false},
      {4, 1, 1, true},
      {5, 17, 1, false},
      {5, 17, 8, true},
      {3, 17, 17, false},
      {3, 17, 17, true},
      {7, 64, 8, false},    // OLMoE
      {7, 64, 8, true},
      {3, 64, 64, false},
      {6, 128, 8, true},    // Qwen3-MoE
      {6, 128, 1, false},
      {4, 300, 8, false},
      {4, 300, 8, true},
      {2, 300, 300, true},
      {3, 4096, 8, false},  // Upper boundary of shared-memory path
      {3, 4097, 8, true},   // Lower boundary of fallback path
      {4, 4100, 1, false},  // Fallback path (E > 4096)
      {4, 4100, 8, false},  // Fallback path (E > 4096)
      {4, 4100, 8, true},   // Fallback path (E > 4096) with norm
  };

  for (std::size_t c_idx = 0; c_idx < cases.size(); ++c_idx) {
    const TopkCase& c = cases[c_idx];
    const auto h_logits =
        make_distinct_router_logits(c.num_tokens, c.num_experts, 100u + static_cast<std::uint32_t>(c_idx));
    const auto ref =
        cpu_topk_softmax_f64(h_logits, c.num_tokens, c.num_experts, c.top_k, c.norm_topk_prob);

    const std::size_t out_count = static_cast<std::size_t>(c.num_tokens * c.top_k);
    auto d_logits = upload_vec(h_logits, stream.get());
    baryte::DeviceBuffer d_weights(out_count * sizeof(float));
    baryte::DeviceBuffer d_ids(out_count * sizeof(std::int32_t));

    baryte::kernels::launch_ref_topk_softmax_f16(
        d_logits.data_as<__half>(), d_weights.data_as<float>(), d_ids.data_as<std::int32_t>(),
        c.num_tokens, c.num_experts, c.top_k, c.norm_topk_prob, stream.get());

    const auto h_weights = download_vec<float>(d_weights, out_count, stream.get());
    const auto h_ids = download_vec<std::int32_t>(d_ids, out_count, stream.get());
    stream.synchronize();

    for (std::int64_t t = 0; t < c.num_tokens; ++t) {
      double weight_sum = 0.0;
      for (std::int64_t k = 0; k < c.top_k; ++k) {
        const std::size_t idx = static_cast<std::size_t>(t * c.top_k + k);
        ASSERT_TRUE(std::isfinite(h_weights[idx]));
        EXPECT_NEAR(static_cast<double>(h_weights[idx]), ref.weights[idx], 1e-5)
            << "case=" << c_idx << " t=" << t << " k=" << k;
        if (k < 16 || c.num_experts <= 300) {
          // Top distinct entries must match exact expert IDs.
          if (ref.weights[idx] > 1e-6) {
            EXPECT_EQ(h_ids[idx], ref.ids[idx]) << "case=" << c_idx << " t=" << t << " k=" << k;
          }
        }
        if (k > 0) {
          const std::size_t prev = static_cast<std::size_t>(t * c.top_k + (k - 1));
          EXPECT_GE(h_weights[prev], h_weights[idx]);
          if (h_weights[prev] == h_weights[idx]) {
            EXPECT_LT(h_ids[prev], h_ids[idx]);
          }
        }
        weight_sum += static_cast<double>(h_weights[idx]);
      }
      if (c.norm_topk_prob) {
        EXPECT_NEAR(weight_sum, 1.0, 1e-5) << "case=" << c_idx << " t=" << t;
      }
    }
  }
}

TEST(RefTopkSoftmaxTest, DeterministicTieBreakingSmemAndFallback) {
  baryte::CudaStream stream;

  // 1. All equal logits -> smallest indices [0, 1, ..., top_k - 1]
  for (std::int64_t num_experts : {std::int64_t{17}, std::int64_t{64}, std::int64_t{4100}}) {
    const std::int64_t top_k = 8;
    const std::int64_t num_tokens = 2;
    std::vector<__half> h_logits(static_cast<std::size_t>(num_tokens * num_experts),
                                 __float2half(1.25f));
    auto d_logits = upload_vec(h_logits, stream.get());
    baryte::DeviceBuffer d_weights(static_cast<std::size_t>(num_tokens * top_k) * sizeof(float));
    baryte::DeviceBuffer d_ids(static_cast<std::size_t>(num_tokens * top_k) *
                               sizeof(std::int32_t));

    baryte::kernels::launch_ref_topk_softmax_f16(
        d_logits.data_as<__half>(), d_weights.data_as<float>(), d_ids.data_as<std::int32_t>(),
        num_tokens, num_experts, top_k, /*norm_topk_prob=*/false, stream.get());
    const auto h_weights =
        download_vec<float>(d_weights, static_cast<std::size_t>(num_tokens * top_k), stream.get());
    const auto h_ids = download_vec<std::int32_t>(
        d_ids, static_cast<std::size_t>(num_tokens * top_k), stream.get());
    stream.synchronize();

    const float expected_w = 1.0f / static_cast<float>(num_experts);
    for (std::int64_t t = 0; t < num_tokens; ++t) {
      for (std::int64_t k = 0; k < top_k; ++k) {
        const std::size_t idx = static_cast<std::size_t>(t * top_k + k);
        EXPECT_EQ(h_ids[idx], static_cast<std::int32_t>(k));
        EXPECT_NEAR(h_weights[idx], expected_w, 1e-6f);
      }
    }
  }

  // 2. Multi-group partial ties on both smem (E=64) and fallback (E=4100)
  for (std::int64_t num_experts : {std::int64_t{64}, std::int64_t{4100}}) {
    const std::int64_t top_k = 6;
    std::vector<__half> h_logits(static_cast<std::size_t>(num_experts), __float2half(-3.0f));
    const std::vector<std::int32_t> high_tie = {
        static_cast<std::int32_t>(num_experts - 1), 19, 3, 42};
    const std::vector<std::int32_t> mid_tie = {
        static_cast<std::int32_t>(num_experts - 2), 11, 2};
    for (std::int32_t e : high_tie) {
      h_logits[static_cast<std::size_t>(e)] = __float2half(4.0f);
    }
    for (std::int32_t e : mid_tie) {
      h_logits[static_cast<std::size_t>(e)] = __float2half(2.0f);
    }

    auto d_logits = upload_vec(h_logits, stream.get());
    baryte::DeviceBuffer d_weights(static_cast<std::size_t>(top_k) * sizeof(float));
    baryte::DeviceBuffer d_ids(static_cast<std::size_t>(top_k) * sizeof(std::int32_t));

    baryte::kernels::launch_ref_topk_softmax_f16(
        d_logits.data_as<__half>(), d_weights.data_as<float>(), d_ids.data_as<std::int32_t>(),
        /*num_tokens=*/1, num_experts, top_k, /*norm_topk_prob=*/true, stream.get());
    const auto h_weights =
        download_vec<float>(d_weights, static_cast<std::size_t>(top_k), stream.get());
    const auto h_ids =
        download_vec<std::int32_t>(d_ids, static_cast<std::size_t>(top_k), stream.get());
    stream.synchronize();

    const std::vector<std::int32_t> expected_ids = {
        3, 19, 42, static_cast<std::int32_t>(num_experts - 1), 2, 11};
    EXPECT_EQ(h_ids, expected_ids);
    EXPECT_FLOAT_EQ(h_weights[0], h_weights[1]);
    EXPECT_FLOAT_EQ(h_weights[1], h_weights[2]);
    EXPECT_FLOAT_EQ(h_weights[2], h_weights[3]);
    EXPECT_GT(h_weights[3], h_weights[4]);
    EXPECT_FLOAT_EQ(h_weights[4], h_weights[5]);
    const float sum = std::accumulate(h_weights.begin(), h_weights.end(), 0.0f);
    EXPECT_NEAR(sum, 1.0f, 1e-6f);
  }
}

TEST(RefTopkSoftmaxTest, LargeLogitsOverflowStabilityAndEdgeCases) {
  baryte::CudaStream stream;

  // Large +/-50 logits on both smem (E=64) and fallback (E=4100)
  for (std::int64_t num_experts : {std::int64_t{64}, std::int64_t{4100}}) {
    const std::int64_t top_k = 4;
    std::vector<__half> h_logits(static_cast<std::size_t>(num_experts), __float2half(-50.0f));
    h_logits[12] = __float2half(50.0f);
    h_logits[37] = __float2half(50.0f);

    auto d_logits = upload_vec(h_logits, stream.get());
    baryte::DeviceBuffer d_weights(static_cast<std::size_t>(top_k) * sizeof(float));
    baryte::DeviceBuffer d_ids(static_cast<std::size_t>(top_k) * sizeof(std::int32_t));

    baryte::kernels::launch_ref_topk_softmax_f16(
        d_logits.data_as<__half>(), d_weights.data_as<float>(), d_ids.data_as<std::int32_t>(),
        /*num_tokens=*/1, num_experts, top_k, /*norm_topk_prob=*/true, stream.get());
    const auto h_weights =
        download_vec<float>(d_weights, static_cast<std::size_t>(top_k), stream.get());
    const auto h_ids =
        download_vec<std::int32_t>(d_ids, static_cast<std::size_t>(top_k), stream.get());
    stream.synchronize();

    // Top-2 must be 12 and 37 with weight 0.5 each; next 2 underflowed to 0.0f -> indices 0 and 1.
    EXPECT_EQ(h_ids[0], 12);
    EXPECT_EQ(h_ids[1], 37);
    EXPECT_EQ(h_ids[2], 0);
    EXPECT_EQ(h_ids[3], 1);
    EXPECT_NEAR(h_weights[0], 0.5f, 1e-6f);
    EXPECT_NEAR(h_weights[1], 0.5f, 1e-6f);
    EXPECT_NEAR(h_weights[2], 0.0f, 1e-6f);
    EXPECT_NEAR(h_weights[3], 0.0f, 1e-6f);
    for (float w : h_weights) {
      EXPECT_TRUE(std::isfinite(w));
    }
  }

  // num_tokens == 0 no-op with null pointers
  baryte::kernels::launch_ref_topk_softmax_f16(nullptr, nullptr, nullptr, 0, 64, 8, false,
                                               stream.get());
  stream.synchronize();

  // Invalid arguments must throw
  EXPECT_THROW(baryte::kernels::launch_ref_topk_softmax_f16(nullptr, nullptr, nullptr, -1, 64, 8,
                                                            false, stream.get()),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_topk_softmax_f16(nullptr, nullptr, nullptr, 1, 0, 1,
                                                            false, stream.get()),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_topk_softmax_f16(nullptr, nullptr, nullptr, 1, 64, 0,
                                                            false, stream.get()),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_topk_softmax_f16(nullptr, nullptr, nullptr, 1, 64, 65,
                                                            false, stream.get()),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_topk_softmax_f16(nullptr, nullptr, nullptr, 1, 64, 8,
                                                            false, stream.get()),
               std::runtime_error);
}

TEST(RefTopkSoftmaxTest, NanInfPropagationAndValidNegInfMasking) {
  baryte::CudaStream stream;
  const __half h_nan = __float2half(std::numeric_limits<float>::quiet_NaN());
  const __half h_pos_inf = __float2half(std::numeric_limits<float>::infinity());
  const __half h_neg_inf = __float2half(-std::numeric_limits<float>::infinity());

  // Test both shared-memory (E=64) and fallback (E=4100) paths with norm_topk_prob = false/true.
  for (std::int64_t num_experts : {std::int64_t{64}, std::int64_t{4100}}) {
    for (bool norm_topk_prob : {false, true}) {
      constexpr std::int64_t kTokens = 5;
      constexpr std::int64_t kTopK = 4;
      std::vector<__half> h_logits(static_cast<std::size_t>(kTokens * num_experts),
                                   __float2half(0.0f));

      // Row 0: single NaN at last expert
      h_logits[static_cast<std::size_t>(0 * num_experts + (num_experts - 1))] = h_nan;
      // Row 1: +inf mixed with finite values
      h_logits[static_cast<std::size_t>(1 * num_experts + 7)] = h_pos_inf;
      h_logits[static_cast<std::size_t>(1 * num_experts + 3)] = __float2half(1.0f);
      // Row 2: all -inf
      for (std::int64_t e = 0; e < num_experts; ++e) {
        h_logits[static_cast<std::size_t>(2 * num_experts + e)] = h_neg_inf;
      }
      // Row 3: valid -inf masking + 2 finite experts (at indices 5 and 19)
      for (std::int64_t e = 0; e < num_experts; ++e) {
        h_logits[static_cast<std::size_t>(3 * num_experts + e)] = h_neg_inf;
      }
      h_logits[static_cast<std::size_t>(3 * num_experts + 5)] = __float2half(1.0f);
      h_logits[static_cast<std::size_t>(3 * num_experts + 19)] = __float2half(2.0f);
      // Row 4: normal finite row ensuring invalid rows do not taint valid rows
      for (std::int64_t e = 0; e < num_experts; ++e) {
        h_logits[static_cast<std::size_t>(4 * num_experts + e)] = __float2half(-5.0f);
      }
      h_logits[static_cast<std::size_t>(4 * num_experts + 2)] = __float2half(3.0f);
      h_logits[static_cast<std::size_t>(4 * num_experts + 9)] = __float2half(1.0f);

      auto d_logits = upload_vec(h_logits, stream.get());
      const std::size_t out_n = static_cast<std::size_t>(kTokens * kTopK);
      baryte::DeviceBuffer d_weights(out_n * sizeof(float));
      baryte::DeviceBuffer d_ids(out_n * sizeof(std::int32_t));

      baryte::kernels::launch_ref_topk_softmax_f16(
          d_logits.data_as<__half>(), d_weights.data_as<float>(), d_ids.data_as<std::int32_t>(),
          kTokens, num_experts, kTopK, norm_topk_prob, stream.get());
      const auto h_weights = download_vec<float>(d_weights, out_n, stream.get());
      const auto h_ids = download_vec<std::int32_t>(d_ids, out_n, stream.get());
      stream.synchronize();

      // Rows 0, 1, 2: every weight must be NaN and IDs must be valid [0, 1, 2, 3].
      for (std::int64_t t = 0; t < 3; ++t) {
        for (std::int64_t k = 0; k < kTopK; ++k) {
          const std::size_t idx = static_cast<std::size_t>(t * kTopK + k);
          EXPECT_TRUE(std::isnan(h_weights[idx]))
              << "E=" << num_experts << " norm=" << norm_topk_prob << " t=" << t << " k=" << k;
          EXPECT_EQ(h_ids[idx], static_cast<std::int32_t>(k));
        }
      }

      // Row 3: valid -inf + finite masking -> exact softmax on {19, 5}, then 0.0 at {0, 1}.
      const float e0 = 1.0f;
      const float e1 = std::exp(-1.0f);
      const float p19 = e0 / (e0 + e1);
      const float p5 = e1 / (e0 + e1);
      const std::size_t r3 = static_cast<std::size_t>(3 * kTopK);
      EXPECT_EQ(h_ids[r3 + 0], 19);
      EXPECT_EQ(h_ids[r3 + 1], 5);
      EXPECT_EQ(h_ids[r3 + 2], 0);
      EXPECT_EQ(h_ids[r3 + 3], 1);
      EXPECT_NEAR(h_weights[r3 + 0], p19, 1e-6f);
      EXPECT_NEAR(h_weights[r3 + 1], p5, 1e-6f);
      EXPECT_FLOAT_EQ(h_weights[r3 + 2], 0.0f);
      EXPECT_FLOAT_EQ(h_weights[r3 + 3], 0.0f);

      // Row 4: valid finite row unaffected.
      const std::size_t r4 = static_cast<std::size_t>(4 * kTopK);
      EXPECT_EQ(h_ids[r4 + 0], 2);
      EXPECT_EQ(h_ids[r4 + 1], 9);
      for (std::int64_t k = 0; k < kTopK; ++k) {
        EXPECT_TRUE(std::isfinite(h_weights[r4 + static_cast<std::size_t>(k)]));
      }
    }
  }
}

TEST(RefMoeHelperKernelsTest, GatherScatterAddAndCast) {
  baryte::CudaStream stream;

  // Gather across uint4 (H=128), half2 (H=66), and scalar (H=65) paths
  for (std::int64_t hidden_size : {std::int64_t{128}, std::int64_t{66}, std::int64_t{65}}) {
    const std::int64_t num_tokens = 10;
    const std::vector<std::int32_t> indices = {7, 0, 9, 2, 7, 4};
    const std::int64_t count = static_cast<std::int64_t>(indices.size());
    const auto h_src = make_random_halfs(static_cast<std::size_t>(num_tokens * hidden_size),
                                         300u + static_cast<std::uint32_t>(hidden_size), -2.0f,
                                         2.0f);

    auto d_src = upload_vec(h_src, stream.get());
    auto d_idx = upload_vec(indices, stream.get());
    baryte::DeviceBuffer d_dst(static_cast<std::size_t>(count * hidden_size) * sizeof(__half));

    baryte::kernels::launch_ref_moe_gather_f16(d_src.data_as<__half>(),
                                               d_idx.data_as<std::int32_t>(),
                                               d_dst.data_as<__half>(), count, hidden_size,
                                               stream.get());
    const auto h_dst =
        download_vec<__half>(d_dst, static_cast<std::size_t>(count * hidden_size), stream.get());
    stream.synchronize();

    for (std::int64_t i = 0; i < count; ++i) {
      const std::int64_t tok = indices[static_cast<std::size_t>(i)];
      for (std::int64_t h = 0; h < hidden_size; ++h) {
        EXPECT_EQ(half_bits(h_dst[static_cast<std::size_t>(i * hidden_size + h)]),
                  half_bits(h_src[static_cast<std::size_t>(tok * hidden_size + h)]));
      }
    }
  }

  // Gather count == 0 no-op and error checks
  baryte::kernels::launch_ref_moe_gather_f16(nullptr, nullptr, nullptr, 0, 128, stream.get());
  EXPECT_THROW(
      baryte::kernels::launch_ref_moe_gather_f16(nullptr, nullptr, nullptr, -1, 128, stream.get()),
      std::runtime_error);
  EXPECT_THROW(
      baryte::kernels::launch_ref_moe_gather_f16(nullptr, nullptr, nullptr, 1, 128, stream.get()),
      std::runtime_error);

  // Scatter-add across vec2 (H=128) and scalar (H=65) paths with non-zero initial accum_f32
  for (std::int64_t hidden_size : {std::int64_t{128}, std::int64_t{65}}) {
    const std::int64_t num_tokens = 8;
    const std::vector<std::int32_t> unique_indices = {5, 1, 7, 0, 3};
    const std::vector<float> weights = {0.25f, 0.5f, 0.125f, 0.75f, 0.33f};
    const std::int64_t count = static_cast<std::int64_t>(unique_indices.size());

    const auto h_expert_out = make_random_halfs(static_cast<std::size_t>(count * hidden_size),
                                                400u + static_cast<std::uint32_t>(hidden_size),
                                                -1.5f, 1.5f);
    auto h_accum_ref = make_random_floats(static_cast<std::size_t>(num_tokens * hidden_size),
                                          500u + static_cast<std::uint32_t>(hidden_size), -1.0f,
                                          1.0f);

    auto d_expert_out = upload_vec(h_expert_out, stream.get());
    auto d_indices = upload_vec(unique_indices, stream.get());
    auto d_weights = upload_vec(weights, stream.get());
    auto d_accum = upload_vec(h_accum_ref, stream.get());

    baryte::kernels::launch_ref_moe_scatter_add_f16_to_f32(
        d_expert_out.data_as<__half>(), d_indices.data_as<std::int32_t>(),
        d_weights.data_as<float>(), d_accum.data_as<float>(), count, hidden_size, stream.get());
    const auto h_accum_gpu = download_vec<float>(
        d_accum, static_cast<std::size_t>(num_tokens * hidden_size), stream.get());
    stream.synchronize();

    for (std::int64_t i = 0; i < count; ++i) {
      const std::int64_t tok = unique_indices[static_cast<std::size_t>(i)];
      const float w = weights[static_cast<std::size_t>(i)];
      for (std::int64_t h = 0; h < hidden_size; ++h) {
        h_accum_ref[static_cast<std::size_t>(tok * hidden_size + h)] +=
            w * __half2float(h_expert_out[static_cast<std::size_t>(i * hidden_size + h)]);
      }
    }
    for (std::size_t i = 0; i < h_accum_ref.size(); ++i) {
      EXPECT_NEAR(h_accum_gpu[i], h_accum_ref[i], 1e-5f);
    }
  }

  // Scatter-add count == 0 no-op and error checks
  baryte::kernels::launch_ref_moe_scatter_add_f16_to_f32(nullptr, nullptr, nullptr, nullptr, 0, 64,
                                                         stream.get());
  EXPECT_THROW(baryte::kernels::launch_ref_moe_scatter_add_f16_to_f32(nullptr, nullptr, nullptr,
                                                                      nullptr, -1, 64, stream.get()),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_scatter_add_f16_to_f32(nullptr, nullptr, nullptr,
                                                                      nullptr, 1, 64, stream.get()),
               std::runtime_error);

  // Cast FP32 -> FP16 across even (vec2) and odd (scalar) sizes
  for (std::int64_t numel : {std::int64_t{512}, std::int64_t{513}}) {
    const auto h_src = make_random_floats(static_cast<std::size_t>(numel),
                                          600u + static_cast<std::uint32_t>(numel), -10.0f, 10.0f);
    auto d_src = upload_vec(h_src, stream.get());
    baryte::DeviceBuffer d_dst(static_cast<std::size_t>(numel) * sizeof(__half));

    baryte::kernels::launch_cast_f32_to_f16(d_src.data_as<float>(), d_dst.data_as<__half>(), numel,
                                            stream.get());
    const auto h_dst = download_vec<__half>(d_dst, static_cast<std::size_t>(numel), stream.get());
    stream.synchronize();

    for (std::int64_t i = 0; i < numel; ++i) {
      EXPECT_EQ(half_bits(h_dst[static_cast<std::size_t>(i)]),
                half_bits(__float2half(h_src[static_cast<std::size_t>(i)])));
    }
  }

  // Cast numel == 0 no-op and error checks
  baryte::kernels::launch_cast_f32_to_f16(nullptr, nullptr, 0, stream.get());
  EXPECT_THROW(baryte::kernels::launch_cast_f32_to_f16(nullptr, nullptr, -1, stream.get()),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_cast_f32_to_f16(nullptr, nullptr, 1, stream.get()),
               std::runtime_error);
  stream.synchronize();
}

TEST(RefMoeLayerTest, CpuFp64ParityOlmoeAndQwen3Styles) {
  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  baryte::kernels::RefMoeWorkspace ws;

  struct MoeCase {
    std::int64_t num_tokens;
    std::int64_t hidden_size;
    std::int64_t moe_intermediate_size;
    std::int64_t num_experts;
    std::int64_t top_k;
    bool norm_topk_prob;
  };

  const std::vector<MoeCase> cases = {
      {7, 128, 64, 16, 4, false},   // OLMoE-style (norm_topk_prob = false)
      {5, 64, 32, 64, 8, false},    // OLMoE E=64, K=8
      {9, 128, 64, 32, 8, true},    // Qwen3-MoE-style (norm_topk_prob = true)
      {5, 65, 37, 17, 3, true},     // Odd H, odd I, odd E, odd K
      {1, 128, 64, 64, 4, false},   // Single-token decode (60 empty experts)
      {1, 128, 64, 64, 8, true},    // Single-token decode with norm_topk_prob
  };

  for (std::size_t c_idx = 0; c_idx < cases.size(); ++c_idx) {
    const MoeCase& c = cases[c_idx];
    const std::uint32_t seed = 1000u + static_cast<std::uint32_t>(c_idx * 10);

    const auto h_router = make_random_halfs(
        static_cast<std::size_t>(c.num_experts * c.hidden_size), seed + 2u, -0.3f, 0.3f);
    const auto h_x = make_clear_margin_hidden_states(h_router, c.num_tokens, c.hidden_size,
                                                     c.num_experts, c.top_k, seed + 1u, -0.5f,
                                                     0.5f);
    const auto h_w_gate = make_random_halfs(
        static_cast<std::size_t>(c.num_experts * c.moe_intermediate_size * c.hidden_size),
        seed + 3u, -0.15f, 0.15f);
    const auto h_w_up = make_random_halfs(
        static_cast<std::size_t>(c.num_experts * c.moe_intermediate_size * c.hidden_size),
        seed + 4u, -0.15f, 0.15f);
    const auto h_w_down = make_random_halfs(
        static_cast<std::size_t>(c.num_experts * c.hidden_size * c.moe_intermediate_size),
        seed + 5u, -0.15f, 0.15f);

    const auto ref = cpu_ref_moe_f64(h_x, h_router, h_w_gate, h_w_up, h_w_down, c.num_tokens,
                                     c.hidden_size, c.moe_intermediate_size, c.num_experts,
                                     c.top_k, c.norm_topk_prob);

    auto d_x = upload_vec(h_x, stream.get());
    auto d_router = upload_vec(h_router, stream.get());
    auto d_w_gate = upload_vec(h_w_gate, stream.get());
    auto d_w_up = upload_vec(h_w_up, stream.get());
    auto d_w_down = upload_vec(h_w_down, stream.get());
    baryte::DeviceBuffer d_out(h_x.size() * sizeof(__half));

    baryte::kernels::launch_ref_moe_f16(
        cublas.get(), d_x.data_as<__half>(), d_router.data_as<__half>(),
        d_w_gate.data_as<__half>(), d_w_up.data_as<__half>(), d_w_down.data_as<__half>(),
        d_out.data_as<__half>(), c.num_tokens, c.hidden_size, c.moe_intermediate_size,
        c.num_experts, c.top_k, c.norm_topk_prob, stream.get(), &ws);

    const auto h_out = download_vec<__half>(d_out, h_x.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_out, ref, 1e-3, 0.9999);
  }
}

TEST(RefMoeLayerTest, SingleExpertCollapseAndEmptyExperts) {
  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  baryte::kernels::RefMoeWorkspace ws;

  constexpr std::int64_t kT = 13;
  constexpr std::int64_t kH = 64;
  constexpr std::int64_t kI = 48;
  constexpr std::int64_t kE = 16;
  constexpr std::int64_t kTargetExpert = 11;

  // All hidden states strictly positive in channel 0; router_weight gives huge positive score to
  // kTargetExpert and negative scores to all other experts -> 100% single-expert collapse.
  auto h_x = make_random_halfs(static_cast<std::size_t>(kT * kH), 2101u, -0.3f, 0.3f);
  for (std::int64_t t = 0; t < kT; ++t) {
    h_x[static_cast<std::size_t>(t * kH)] = __float2half(1.0f);
  }
  std::vector<__half> h_router(static_cast<std::size_t>(kE * kH), __float2half(0.0f));
  for (std::int64_t e = 0; e < kE; ++e) {
    h_router[static_cast<std::size_t>(e * kH)] =
        __float2half((e == kTargetExpert) ? 8.0f : -2.0f);
  }

  const auto h_w_gate =
      make_random_halfs(static_cast<std::size_t>(kE * kI * kH), 2102u, -0.15f, 0.15f);
  const auto h_w_up =
      make_random_halfs(static_cast<std::size_t>(kE * kI * kH), 2103u, -0.15f, 0.15f);
  const auto h_w_down =
      make_random_halfs(static_cast<std::size_t>(kE * kH * kI), 2104u, -0.15f, 0.15f);

  const auto ref =
      cpu_ref_moe_f64(h_x, h_router, h_w_gate, h_w_up, h_w_down, kT, kH, kI, kE, /*top_k=*/1,
                      /*norm_topk_prob=*/true);

  auto d_x = upload_vec(h_x, stream.get());
  auto d_router = upload_vec(h_router, stream.get());
  auto d_w_gate = upload_vec(h_w_gate, stream.get());
  auto d_w_up = upload_vec(h_w_up, stream.get());
  auto d_w_down = upload_vec(h_w_down, stream.get());
  baryte::DeviceBuffer d_out(h_x.size() * sizeof(__half));
  baryte::DeviceBuffer d_topk_ids(static_cast<std::size_t>(kT) * sizeof(std::int32_t));

  baryte::kernels::launch_ref_moe_f16(
      cublas.get(), d_x.data_as<__half>(), d_router.data_as<__half>(),
      d_w_gate.data_as<__half>(), d_w_up.data_as<__half>(), d_w_down.data_as<__half>(),
      d_out.data_as<__half>(), kT, kH, kI, kE, /*top_k=*/1, /*norm_topk_prob=*/true, stream.get(),
      &ws, /*topk_weights_out=*/nullptr, d_topk_ids.data_as<std::int32_t>());

  const auto h_out = download_vec<__half>(d_out, h_x.size(), stream.get());
  const auto h_ids = download_vec<std::int32_t>(d_topk_ids, static_cast<std::size_t>(kT),
                                                stream.get());
  stream.synchronize();

  for (std::int32_t id : h_ids) {
    EXPECT_EQ(id, static_cast<std::int32_t>(kTargetExpert));
  }
  expect_fp16_parity(h_out, ref, 1e-3, 0.9999);
}

TEST(RefMoeLayerTest, WorkspaceReuseNullWorkspaceInPlaceAndOptionalOutputs) {
  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  baryte::kernels::RefMoeWorkspace ws;

  constexpr std::int64_t kH = 64;
  constexpr std::int64_t kI = 48;
  constexpr std::int64_t kE = 12;
  constexpr std::int64_t kTopK = 4;

  const auto h_router =
      make_random_halfs(static_cast<std::size_t>(kE * kH), 3101u, -0.3f, 0.3f);
  const auto h_w_gate =
      make_random_halfs(static_cast<std::size_t>(kE * kI * kH), 3102u, -0.15f, 0.15f);
  const auto h_w_up =
      make_random_halfs(static_cast<std::size_t>(kE * kI * kH), 3103u, -0.15f, 0.15f);
  const auto h_w_down =
      make_random_halfs(static_cast<std::size_t>(kE * kH * kI), 3104u, -0.15f, 0.15f);

  auto d_router = upload_vec(h_router, stream.get());
  auto d_w_gate = upload_vec(h_w_gate, stream.get());
  auto d_w_up = upload_vec(h_w_up, stream.get());
  auto d_w_down = upload_vec(h_w_down, stream.get());

  // 1. Workspace reuse across T = 1 -> 19 -> 5 (grow-only, no reallocation on shrink)
  const void* accum_ptr_at_19 = nullptr;
  std::size_t accum_bytes_at_19 = 0;

  for (std::int64_t num_tokens : {std::int64_t{1}, std::int64_t{19}, std::int64_t{5}}) {
    const auto h_x = make_clear_margin_hidden_states(
        h_router, num_tokens, kH, kE, kTopK, 3200u + static_cast<std::uint32_t>(num_tokens),
        -0.4f, 0.4f);
    const auto ref = cpu_ref_moe_f64(h_x, h_router, h_w_gate, h_w_up, h_w_down, num_tokens, kH, kI,
                                     kE, kTopK, /*norm_topk_prob=*/true);

    auto d_x = upload_vec(h_x, stream.get());
    baryte::DeviceBuffer d_out(h_x.size() * sizeof(__half));

    baryte::kernels::launch_ref_moe_f16(
        cublas.get(), d_x.data_as<__half>(), d_router.data_as<__half>(),
        d_w_gate.data_as<__half>(), d_w_up.data_as<__half>(), d_w_down.data_as<__half>(),
        d_out.data_as<__half>(), num_tokens, kH, kI, kE, kTopK, /*norm_topk_prob=*/true,
        stream.get(), &ws);

    const auto h_out = download_vec<__half>(d_out, h_x.size(), stream.get());
    stream.synchronize();
    expect_fp16_parity(h_out, ref, 1e-3, 0.9999);

    if (num_tokens == 19) {
      accum_ptr_at_19 = ws.accum_f32.data();
      accum_bytes_at_19 = ws.accum_f32.size_bytes();
    } else if (num_tokens == 5) {
      EXPECT_EQ(ws.accum_f32.data(), accum_ptr_at_19);
      EXPECT_EQ(ws.accum_f32.size_bytes(), accum_bytes_at_19);
    }
  }

  // 2. Null workspace, in-place (out == hidden_states), and optional topk_weights_out/topk_ids_out
  const std::int64_t kT = 6;
  const auto h_x =
      make_clear_margin_hidden_states(h_router, kT, kH, kE, kTopK, 3301u, -0.4f, 0.4f);
  const auto ref = cpu_ref_moe_f64(h_x, h_router, h_w_gate, h_w_up, h_w_down, kT, kH, kI, kE,
                                   kTopK, /*norm_topk_prob=*/false);

  auto d_x = upload_vec(h_x, stream.get());
  baryte::DeviceBuffer d_out_ws(h_x.size() * sizeof(__half));
  baryte::DeviceBuffer d_out_null_ws(h_x.size() * sizeof(__half));
  baryte::DeviceBuffer d_topk_w(static_cast<std::size_t>(kT * kTopK) * sizeof(float));
  baryte::DeviceBuffer d_topk_ids(static_cast<std::size_t>(kT * kTopK) * sizeof(std::int32_t));

  // Reference run with workspace + both optional outputs
  baryte::kernels::launch_ref_moe_f16(
      cublas.get(), d_x.data_as<__half>(), d_router.data_as<__half>(), d_w_gate.data_as<__half>(),
      d_w_up.data_as<__half>(), d_w_down.data_as<__half>(), d_out_ws.data_as<__half>(), kT, kH, kI,
      kE, kTopK, /*norm_topk_prob=*/false, stream.get(), &ws, d_topk_w.data_as<float>(),
      d_topk_ids.data_as<std::int32_t>());

  // Optional topk_weights_out only (topk_ids_out == nullptr)
  baryte::DeviceBuffer d_topk_w_only(static_cast<std::size_t>(kT * kTopK) * sizeof(float));
  baryte::DeviceBuffer d_out_w_only(h_x.size() * sizeof(__half));
  baryte::kernels::launch_ref_moe_f16(
      cublas.get(), d_x.data_as<__half>(), d_router.data_as<__half>(), d_w_gate.data_as<__half>(),
      d_w_up.data_as<__half>(), d_w_down.data_as<__half>(), d_out_w_only.data_as<__half>(), kT, kH,
      kI, kE, kTopK, /*norm_topk_prob=*/false, stream.get(), &ws, d_topk_w_only.data_as<float>(),
      /*topk_ids_out=*/nullptr);

  // Null workspace run (must sync internally before releasing local workspace)
  baryte::kernels::launch_ref_moe_f16(
      cublas.get(), d_x.data_as<__half>(), d_router.data_as<__half>(), d_w_gate.data_as<__half>(),
      d_w_up.data_as<__half>(), d_w_down.data_as<__half>(), d_out_null_ws.data_as<__half>(), kT,
      kH, kI, kE, kTopK, /*norm_topk_prob=*/false, stream.get(), /*workspace=*/nullptr);

  // In-place run (out == hidden_states)
  auto d_x_inplace = upload_vec(h_x, stream.get());
  baryte::kernels::launch_ref_moe_f16(
      cublas.get(), d_x_inplace.data_as<__half>(), d_router.data_as<__half>(),
      d_w_gate.data_as<__half>(), d_w_up.data_as<__half>(), d_w_down.data_as<__half>(),
      d_x_inplace.data_as<__half>(), kT, kH, kI, kE, kTopK, /*norm_topk_prob=*/false, stream.get(),
      &ws);

  // Standalone router GEMM + topk_softmax to cross-check optional outputs bit-for-bit
  baryte::DeviceBuffer d_router_logits(static_cast<std::size_t>(kT * kE) * sizeof(__half));
  baryte::DeviceBuffer d_expected_w(static_cast<std::size_t>(kT * kTopK) * sizeof(float));
  baryte::DeviceBuffer d_expected_ids(static_cast<std::size_t>(kT * kTopK) * sizeof(std::int32_t));
  baryte::kernels::launch_cublas_linear_f16(cublas.get(), d_x.data_as<__half>(),
                                            d_router.data_as<__half>(), nullptr,
                                            d_router_logits.data_as<__half>(), kT, kE, kH,
                                            stream.get());
  baryte::kernels::launch_ref_topk_softmax_f16(
      d_router_logits.data_as<__half>(), d_expected_w.data_as<float>(),
      d_expected_ids.data_as<std::int32_t>(), kT, kE, kTopK, /*norm_topk_prob=*/false,
      stream.get());

  const auto h_out_ws = download_vec<__half>(d_out_ws, h_x.size(), stream.get());
  const auto h_out_w_only = download_vec<__half>(d_out_w_only, h_x.size(), stream.get());
  const auto h_out_null = download_vec<__half>(d_out_null_ws, h_x.size(), stream.get());
  const auto h_out_inplace = download_vec<__half>(d_x_inplace, h_x.size(), stream.get());
  const auto h_topk_w =
      download_vec<float>(d_topk_w, static_cast<std::size_t>(kT * kTopK), stream.get());
  const auto h_topk_w_only =
      download_vec<float>(d_topk_w_only, static_cast<std::size_t>(kT * kTopK), stream.get());
  const auto h_topk_ids =
      download_vec<std::int32_t>(d_topk_ids, static_cast<std::size_t>(kT * kTopK), stream.get());
  const auto h_exp_w =
      download_vec<float>(d_expected_w, static_cast<std::size_t>(kT * kTopK), stream.get());
  const auto h_exp_ids =
      download_vec<std::int32_t>(d_expected_ids, static_cast<std::size_t>(kT * kTopK),
                                 stream.get());
  stream.synchronize();

  expect_fp16_parity(h_out_ws, ref, 1e-3, 0.9999);
  for (std::size_t i = 0; i < h_out_ws.size(); ++i) {
    EXPECT_EQ(half_bits(h_out_w_only[i]), half_bits(h_out_ws[i]));
    EXPECT_EQ(half_bits(h_out_null[i]), half_bits(h_out_ws[i]));
    EXPECT_EQ(half_bits(h_out_inplace[i]), half_bits(h_out_ws[i]));
  }
  for (std::size_t i = 0; i < h_topk_w.size(); ++i) {
    EXPECT_EQ(float_bits(h_topk_w[i]), float_bits(h_exp_w[i]));
    EXPECT_EQ(float_bits(h_topk_w_only[i]), float_bits(h_exp_w[i]));
    EXPECT_EQ(h_topk_ids[i], h_exp_ids[i]);
  }
}

TEST(RefMoeLayerTest, ZeroTokensAndValidationErrors) {
  baryte::CudaStream stream;
  baryte::kernels::CublasHandle cublas;
  baryte::kernels::RefMoeWorkspace ws;

  baryte::DeviceBuffer dummy(16);
  const __half* p = dummy.data_as<__half>();
  __half* mp = dummy.data_as<__half>();

  // num_tokens == 0 is a valid no-op even with hidden_states == nullptr and out == nullptr
  baryte::kernels::launch_ref_moe_f16(cublas.get(), nullptr, p, p, p, p, nullptr, /*num_tokens=*/0,
                                      64, 32, 8, 2, false, stream.get(), &ws);
  stream.synchronize();

  // Invalid arguments throw
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(nullptr, p, p, p, p, p, mp, 1, 64, 32, 8, 2,
                                                   false, stream.get(), &ws),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(cublas.get(), p, p, p, p, p, mp, -1, 64, 32, 8,
                                                   2, false, stream.get(), &ws),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(cublas.get(), p, p, p, p, p, mp, 1, 0, 32, 8, 2,
                                                   false, stream.get(), &ws),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(cublas.get(), p, p, p, p, p, mp, 1, 64, 0, 8, 2,
                                                   false, stream.get(), &ws),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(cublas.get(), p, p, p, p, p, mp, 1, 64, 32, 0, 1,
                                                   false, stream.get(), &ws),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(cublas.get(), p, p, p, p, p, mp, 1, 64, 32, 8, 0,
                                                   false, stream.get(), &ws),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(cublas.get(), p, p, p, p, p, mp, 1, 64, 32, 8, 9,
                                                   false, stream.get(), &ws),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(cublas.get(), p, nullptr, p, p, p, mp, 1, 64, 32,
                                                   8, 2, false, stream.get(), &ws),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(cublas.get(), p, p, nullptr, p, p, mp, 1, 64, 32,
                                                   8, 2, false, stream.get(), &ws),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(cublas.get(), nullptr, p, p, p, p, mp, 1, 64, 32,
                                                   8, 2, false, stream.get(), &ws),
               std::runtime_error);
  EXPECT_THROW(baryte::kernels::launch_ref_moe_f16(cublas.get(), p, p, p, p, p, nullptr, 1, 64, 32,
                                                   8, 2, false, stream.get(), &ws),
               std::runtime_error);

  // Workspace ensure_capacity validation and overflow checks
  EXPECT_THROW(ws.ensure_capacity(-1, 64, 32, 8, 2), std::runtime_error);
  EXPECT_THROW(ws.ensure_capacity(1, 0, 32, 8, 2), std::runtime_error);
  EXPECT_THROW(ws.ensure_capacity(1, 64, 0, 8, 2), std::runtime_error);
  EXPECT_THROW(ws.ensure_capacity(1, 64, 32, 0, 1), std::runtime_error);
  EXPECT_THROW(ws.ensure_capacity(1, 64, 32, 8, 9), std::runtime_error);
  EXPECT_THROW(ws.ensure_capacity((std::numeric_limits<std::int32_t>::max)(), 64, 32, 8, 2),
               std::runtime_error);
}
