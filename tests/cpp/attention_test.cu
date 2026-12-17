#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/attention/ref_attention.h"
#include "runtime/kv_cache/contiguous_kv_cache.h"
#include "runtime/loader/model_config.h"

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
std::vector<T> download_ptr(const T* device_ptr, std::size_t count, cudaStream_t stream) {
  std::vector<T> host(count);
  if (count > 0) {
    BARYTE_CHECK(device_ptr != nullptr, "download_ptr received null device pointer");
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(
        host.data(), device_ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  }
  return host;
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

std::vector<double> cpu_attention_f64(const std::vector<__half>& q,
                                      const std::vector<__half>& k_cache,
                                      const std::vector<__half>& v_cache,
                                      std::int64_t batch_size,
                                      std::int64_t q_len,
                                      std::int64_t kv_len,
                                      std::int64_t kv_seq_stride,
                                      std::int64_t past_len,
                                      std::int64_t num_q_heads,
                                      std::int64_t num_kv_heads,
                                      std::int64_t head_dim,
                                      float scale,
                                      bool causal) {
  const std::int64_t resolved_stride = (kv_seq_stride <= 0) ? kv_len : kv_seq_stride;
  const double resolved_scale = (scale <= 0.0f)
                                    ? (1.0 / std::sqrt(static_cast<double>(head_dim)))
                                    : static_cast<double>(scale);
  const std::int64_t group_size = num_q_heads / num_kv_heads;

  std::vector<double> out(
      static_cast<std::size_t>(batch_size * q_len * num_q_heads * head_dim), 0.0);

  for (std::int64_t b = 0; b < batch_size; ++b) {
    for (std::int64_t t = 0; t < q_len; ++t) {
      const std::int64_t max_key_pos =
          causal ? std::min<std::int64_t>(kv_len - 1, past_len + t) : (kv_len - 1);
      for (std::int64_t qh = 0; qh < num_q_heads; ++qh) {
        const std::size_t q_base = static_cast<std::size_t>(
            ((b * q_len + t) * num_q_heads + qh) * head_dim);
        if (max_key_pos < 0) {
          continue;
        }
        const std::int64_t kvh = qh / group_size;
        const std::size_t num_keys = static_cast<std::size_t>(max_key_pos + 1);
        std::vector<double> scores(num_keys, 0.0);
        double max_score = -std::numeric_limits<double>::infinity();

        for (std::int64_t kp = 0; kp <= max_key_pos; ++kp) {
          const std::size_t kv_base = static_cast<std::size_t>(
              ((b * resolved_stride + kp) * num_kv_heads + kvh) * head_dim);
          double dot = 0.0;
          for (std::int64_t d = 0; d < head_dim; ++d) {
            dot += static_cast<double>(__half2float(q[q_base + static_cast<std::size_t>(d)])) *
                   static_cast<double>(__half2float(k_cache[kv_base + static_cast<std::size_t>(d)]));
          }
          const double s = dot * resolved_scale;
          scores[static_cast<std::size_t>(kp)] = s;
          max_score = std::max(max_score, s);
        }

        double denom = 0.0;
        for (std::size_t kp = 0; kp < num_keys; ++kp) {
          scores[kp] = std::exp(scores[kp] - max_score);
          denom += scores[kp];
        }

        for (std::int64_t d = 0; d < head_dim; ++d) {
          double acc = 0.0;
          for (std::int64_t kp = 0; kp <= max_key_pos; ++kp) {
            const std::size_t kv_base = static_cast<std::size_t>(
                ((b * resolved_stride + kp) * num_kv_heads + kvh) * head_dim);
            const double prob = scores[static_cast<std::size_t>(kp)] / denom;
            acc += prob * static_cast<double>(
                              __half2float(v_cache[kv_base + static_cast<std::size_t>(d)]));
          }
          out[q_base + static_cast<std::size_t>(d)] = acc;
        }
      }
    }
  }
  return out;
}

}  // namespace

TEST(ContiguousKVCacheTest, ConstructionFromConfigAndModelConfig) {
  {
    const baryte::ContiguousKVCacheConfig cfg{
        .num_layers = 3,
        .batch_size = 2,
        .max_seq_len = 32,
        .num_kv_heads = 4,
        .head_dim = 128,
    };
    baryte::ContiguousKVCache cache(cfg);
    EXPECT_EQ(cache.num_layers(), 3);
    EXPECT_EQ(cache.batch_size(), 2);
    EXPECT_EQ(cache.max_seq_len(), 32);
    EXPECT_EQ(cache.num_kv_heads(), 4);
    EXPECT_EQ(cache.head_dim(), 128);
    EXPECT_EQ(cache.config().num_layers, 3);
    EXPECT_EQ(cache.config().batch_size, 2);
    EXPECT_EQ(cache.config().max_seq_len, 32);
    EXPECT_EQ(cache.config().num_kv_heads, 4);
    EXPECT_EQ(cache.config().head_dim, 128);

    const std::size_t expected_layer_elems = 2ULL * 32ULL * 4ULL * 128ULL;
    const std::size_t expected_total_bytes = 2ULL * 3ULL * expected_layer_elems * sizeof(__half);
    EXPECT_EQ(cache.layer_stride_elements(), expected_layer_elems);
    EXPECT_EQ(cache.total_bytes(), expected_total_bytes);
    EXPECT_EQ(cache.seq_len(), 0);
    EXPECT_TRUE(cache.all_layers_aligned());
    for (int l = 0; l < 3; ++l) {
      EXPECT_EQ(cache.layer_seq_len(l), 0);
      EXPECT_NE(cache.k_layer(l), nullptr);
      EXPECT_NE(cache.v_layer(l), nullptr);
    }

    const baryte::ContiguousKVCache& const_cache = cache;
    EXPECT_EQ(const_cache.k_layer(1), cache.k_layer(1));
    EXPECT_EQ(const_cache.v_layer(1), cache.v_layer(1));

    // Move construction and move assignment
    const __half* raw_k0 = cache.k_layer(0);
    const __half* raw_v2 = cache.v_layer(2);
    baryte::ContiguousKVCache moved_ctor(std::move(cache));
    EXPECT_EQ(cache.total_bytes(), 0U);
    EXPECT_EQ(moved_ctor.num_layers(), 3);
    EXPECT_EQ(moved_ctor.total_bytes(), expected_total_bytes);
    EXPECT_EQ(moved_ctor.k_layer(0), raw_k0);
    EXPECT_EQ(moved_ctor.v_layer(2), raw_v2);

    baryte::ContiguousKVCache moved_assign;
    moved_assign = std::move(moved_ctor);
    EXPECT_EQ(moved_ctor.total_bytes(), 0U);
    EXPECT_THROW((void)moved_ctor.k_layer(0), std::runtime_error);
    EXPECT_EQ(moved_assign.num_layers(), 3);
    EXPECT_EQ(moved_assign.total_bytes(), expected_total_bytes);
    EXPECT_EQ(moved_assign.k_layer(0), raw_k0);
    EXPECT_EQ(moved_assign.v_layer(2), raw_v2);
  }

  // ModelConfig::from_json_string for OLMoE
  {
    const std::string olmoe_json = R"({
      "model_type": "olmoe",
      "vocab_size": 1024,
      "hidden_size": 2048,
      "num_hidden_layers": 16,
      "num_attention_heads": 16,
      "num_key_value_heads": 16,
      "intermediate_size": 1024,
      "num_experts": 64,
      "num_experts_per_tok": 8,
      "rope_theta": 10000.0,
      "max_position_embeddings": 4096
    })";
    const auto olmoe_cfg = baryte::ModelConfig::from_json_string(olmoe_json);
    auto olmoe_cache = baryte::ContiguousKVCache::from_model_config(olmoe_cfg, 16, 1);
    EXPECT_EQ(olmoe_cache.num_layers(), 16);
    EXPECT_EQ(olmoe_cache.batch_size(), 1);
    EXPECT_EQ(olmoe_cache.max_seq_len(), 16);
    EXPECT_EQ(olmoe_cache.num_kv_heads(), 16);
    EXPECT_EQ(olmoe_cache.head_dim(), 128);
    EXPECT_EQ(olmoe_cache.total_bytes(), 2ULL * 16ULL * 16ULL * 16ULL * 128ULL * sizeof(__half));
  }

  // ModelConfig::from_json_string for Qwen3-MoE
  {
    const std::string qwen_json = R"({
      "model_type": "qwen3_moe",
      "vocab_size": 1024,
      "hidden_size": 2048,
      "num_hidden_layers": 48,
      "num_attention_heads": 32,
      "num_key_value_heads": 4,
      "head_dim": 128,
      "intermediate_size": 768,
      "moe_intermediate_size": 768,
      "num_experts": 128,
      "num_experts_per_tok": 8,
      "rope_theta": 1000000.0,
      "max_position_embeddings": 32768
    })";
    const auto qwen_cfg = baryte::ModelConfig::from_json_string(qwen_json);
    auto qwen_cache = baryte::ContiguousKVCache::from_model_config(qwen_cfg, 16, 1);
    EXPECT_EQ(qwen_cache.num_layers(), 48);
    EXPECT_EQ(qwen_cache.batch_size(), 1);
    EXPECT_EQ(qwen_cache.max_seq_len(), 16);
    EXPECT_EQ(qwen_cache.num_kv_heads(), 4);
    EXPECT_EQ(qwen_cache.head_dim(), 128);
    EXPECT_EQ(qwen_cache.total_bytes(), 2ULL * 48ULL * 16ULL * 4ULL * 128ULL * sizeof(__half));
  }
}

TEST(ContiguousKVCacheTest, MultiLayerAppendResetClearAndBoundsErrors) {
  baryte::CudaStream stream;

  constexpr int kLayers = 3;
  constexpr std::int64_t kBatch = 2;
  constexpr std::int64_t kMaxSeq = 16;
  constexpr int kKvHeads = 3;
  constexpr int kHeadDim = 65;  // Odd head_dim + odd kv_heads exercises scalar fallback

  baryte::ContiguousKVCache cache(baryte::ContiguousKVCacheConfig{
      .num_layers = kLayers,
      .batch_size = kBatch,
      .max_seq_len = kMaxSeq,
      .num_kv_heads = kKvHeads,
      .head_dim = kHeadDim,
  });

  // Append 5 tokens to layer 0 first -> misaligned until layers 1 & 2 catch up
  std::vector<std::vector<__half>> k_first(kLayers);
  std::vector<std::vector<__half>> v_first(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    const std::size_t elems = static_cast<std::size_t>(kBatch * 5 * kKvHeads * kHeadDim);
    k_first[static_cast<std::size_t>(l)] =
        make_random_halfs(elems, 100u + static_cast<std::uint32_t>(l), -1.0f, 1.0f);
    v_first[static_cast<std::size_t>(l)] =
        make_random_halfs(elems, 200u + static_cast<std::uint32_t>(l), -1.0f, 1.0f);
    auto d_k = upload_vec(k_first[static_cast<std::size_t>(l)], stream.get());
    auto d_v = upload_vec(v_first[static_cast<std::size_t>(l)], stream.get());
    const std::int64_t prev =
        cache.append_layer(l, d_k.data_as<__half>(), d_v.data_as<__half>(), 5, stream.get());
    EXPECT_EQ(prev, 0);
    EXPECT_EQ(cache.layer_seq_len(l), 5);
    if (l < kLayers - 1) {
      EXPECT_FALSE(cache.all_layers_aligned());
      EXPECT_THROW((void)cache.seq_len(), std::runtime_error);
    }
  }
  EXPECT_TRUE(cache.all_layers_aligned());
  EXPECT_EQ(cache.seq_len(), 5);

  // Zero-token append is a valid no-op
  EXPECT_EQ(cache.append_layer(0, nullptr, nullptr, 0, stream.get()), 5);
  EXPECT_EQ(cache.layer_seq_len(0), 5);

  // Append 3 more tokens per layer
  std::vector<std::vector<__half>> k_second(kLayers);
  std::vector<std::vector<__half>> v_second(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    const std::size_t elems = static_cast<std::size_t>(kBatch * 3 * kKvHeads * kHeadDim);
    k_second[static_cast<std::size_t>(l)] =
        make_random_halfs(elems, 300u + static_cast<std::uint32_t>(l), -1.0f, 1.0f);
    v_second[static_cast<std::size_t>(l)] =
        make_random_halfs(elems, 400u + static_cast<std::uint32_t>(l), -1.0f, 1.0f);
    auto d_k = upload_vec(k_second[static_cast<std::size_t>(l)], stream.get());
    auto d_v = upload_vec(v_second[static_cast<std::size_t>(l)], stream.get());
    const std::int64_t prev =
        cache.append_layer(l, d_k.data_as<__half>(), d_v.data_as<__half>(), 3, stream.get());
    EXPECT_EQ(prev, 5);
    EXPECT_EQ(cache.layer_seq_len(l), 8);
  }
  EXPECT_TRUE(cache.all_layers_aligned());
  EXPECT_EQ(cache.seq_len(), 8);

  // Verify exact bit-for-bit cache contents across layers & batches
  const std::size_t row_elems = static_cast<std::size_t>(kKvHeads * kHeadDim);
  for (int l = 0; l < kLayers; ++l) {
    const auto h_k = download_ptr(cache.k_layer(l), cache.layer_stride_elements(), stream.get());
    const auto h_v = download_ptr(cache.v_layer(l), cache.layer_stride_elements(), stream.get());
    stream.synchronize();

    const auto& kf = k_first[static_cast<std::size_t>(l)];
    const auto& vf = v_first[static_cast<std::size_t>(l)];
    const auto& ks = k_second[static_cast<std::size_t>(l)];
    const auto& vs = v_second[static_cast<std::size_t>(l)];

    for (std::int64_t b = 0; b < kBatch; ++b) {
      for (std::int64_t s = 0; s < 5; ++s) {
        for (std::size_t r = 0; r < row_elems; ++r) {
          const std::size_t cache_idx =
              static_cast<std::size_t>((b * kMaxSeq + s) * kKvHeads * kHeadDim) + r;
          const std::size_t src_idx =
              static_cast<std::size_t>((b * 5 + s) * kKvHeads * kHeadDim) + r;
          EXPECT_EQ(half_bits(h_k[cache_idx]), half_bits(kf[src_idx]));
          EXPECT_EQ(half_bits(h_v[cache_idx]), half_bits(vf[src_idx]));
        }
      }
      for (std::int64_t s = 0; s < 3; ++s) {
        for (std::size_t r = 0; r < row_elems; ++r) {
          const std::size_t cache_idx =
              static_cast<std::size_t>((b * kMaxSeq + (5 + s)) * kKvHeads * kHeadDim) + r;
          const std::size_t src_idx =
              static_cast<std::size_t>((b * 3 + s) * kKvHeads * kHeadDim) + r;
          EXPECT_EQ(half_bits(h_k[cache_idx]), half_bits(ks[src_idx]));
          EXPECT_EQ(half_bits(h_v[cache_idx]), half_bits(vs[src_idx]));
        }
      }
    }
  }

  // Overflow and bounds checks
  EXPECT_THROW(
      cache.append_layer(0, cache.k_layer(1), cache.v_layer(1), 9, stream.get()),
      std::runtime_error);
  EXPECT_THROW(
      cache.append_layer(0, cache.k_layer(1), cache.v_layer(1), -1, stream.get()),
      std::runtime_error);
  EXPECT_THROW((void)cache.layer_seq_len(-1), std::runtime_error);
  EXPECT_THROW((void)cache.layer_seq_len(kLayers), std::runtime_error);
  EXPECT_THROW((void)cache.k_layer(-1), std::runtime_error);
  EXPECT_THROW((void)cache.v_layer(kLayers), std::runtime_error);

  EXPECT_THROW(
      baryte::ContiguousKVCache(baryte::ContiguousKVCacheConfig{0, 1, 16, 4, 128}),
      std::runtime_error);
  EXPECT_THROW(
      baryte::ContiguousKVCache(baryte::ContiguousKVCacheConfig{1, 0, 16, 4, 128}),
      std::runtime_error);
  EXPECT_THROW(
      baryte::ContiguousKVCache(baryte::ContiguousKVCacheConfig{1, 1, 0, 4, 128}),
      std::runtime_error);
  EXPECT_THROW(
      baryte::ContiguousKVCache(baryte::ContiguousKVCacheConfig{1, 1, 16, 0, 128}),
      std::runtime_error);
  EXPECT_THROW(
      baryte::ContiguousKVCache(baryte::ContiguousKVCacheConfig{1, 1, 16, 4, 0}),
      std::runtime_error);

  // reset() zeroes lengths without releasing buffers
  const std::size_t bytes_before = cache.total_bytes();
  cache.reset();
  EXPECT_EQ(cache.seq_len(), 0);
  EXPECT_TRUE(cache.all_layers_aligned());
  EXPECT_EQ(cache.total_bytes(), bytes_before);

  // clear_async() zeroes lengths and zeroes device memory
  const std::size_t append_elems = static_cast<std::size_t>(kBatch * 2 * kKvHeads * kHeadDim);
  auto d_tmp_k = upload_vec(make_random_halfs(append_elems, 501u, 0.5f, 1.0f), stream.get());
  auto d_tmp_v = upload_vec(make_random_halfs(append_elems, 502u, 0.5f, 1.0f), stream.get());
  cache.append_layer(0, d_tmp_k.data_as<__half>(), d_tmp_v.data_as<__half>(), 2, stream.get());
  cache.clear_async(stream.get());
  EXPECT_EQ(cache.seq_len(), 0);
  const auto zeroed_k = download_ptr(cache.k_layer(0), cache.layer_stride_elements(), stream.get());
  const auto zeroed_v = download_ptr(cache.v_layer(0), cache.layer_stride_elements(), stream.get());
  stream.synchronize();
  const std::uint16_t zero_bits = half_bits(__float2half(0.0f));
  for (std::size_t i = 0; i < zeroed_k.size(); ++i) {
    EXPECT_EQ(half_bits(zeroed_k[i]), zero_bits);
    EXPECT_EQ(half_bits(zeroed_v[i]), zero_bits);
  }
}

TEST(RefPrefillAttentionTest, MhaGqaMqaOddDimsStridesAndEdgeCases) {
  baryte::CudaStream stream;

  struct PrefillCase {
    std::int64_t batch_size;
    std::int64_t q_len;
    std::int64_t kv_len;
    std::int64_t kv_seq_stride;
    std::int64_t past_len;
    std::int64_t num_q_heads;
    std::int64_t num_kv_heads;
    std::int64_t head_dim;
    float scale;
    bool causal;
  };

  const std::vector<PrefillCase> cases = {
      {1, 11, 11, 11, 0, 4, 4, 128, 0.0f, true},     // MHA 4/4 causal
      {2, 7, 7, 16, 0, 16, 16, 128, 0.0f, true},     // OLMoE 16/16 batched + strided
      {2, 5, 19, 32, 14, 32, 4, 128, 0.0f, true},    // Qwen3 32/4 chunked past_len > 0 + strided
      {2, 9, 15, 20, 6, 9, 3, 65, 0.0f, true},       // Odd GQA 9/3 + odd head_dim=65
      {1, 8, 8, 8, 0, 8, 1, 130, 0.0f, false},       // MQA 8/1 + head_dim=130 + non-causal
      {2, 6, 10, 12, 4, 8, 2, 320, 0.05f, true},     // Large head_dim=320 fallback + custom scale
      {1, 5, 13, 13, 0, 8, 4, 128, 0.125f, false},   // Non-causal custom scale
  };

  for (std::size_t idx = 0; idx < cases.size(); ++idx) {
    const PrefillCase& c = cases[idx];
    const std::size_t q_elems =
        static_cast<std::size_t>(c.batch_size * c.q_len * c.num_q_heads * c.head_dim);
    const std::size_t kv_elems =
        static_cast<std::size_t>(c.batch_size * c.kv_seq_stride * c.num_kv_heads * c.head_dim);

    const auto h_q =
        make_random_halfs(q_elems, 600u + static_cast<std::uint32_t>(idx), -0.5f, 0.5f);
    const auto h_k =
        make_random_halfs(kv_elems, 700u + static_cast<std::uint32_t>(idx), -0.5f, 0.5f);
    const auto h_v =
        make_random_halfs(kv_elems, 800u + static_cast<std::uint32_t>(idx), -0.5f, 0.5f);

    const auto ref = cpu_attention_f64(
        h_q, h_k, h_v, c.batch_size, c.q_len, c.kv_len, c.kv_seq_stride, c.past_len,
        c.num_q_heads, c.num_kv_heads, c.head_dim, c.scale, c.causal);

    auto d_q = upload_vec(h_q, stream.get());
    auto d_k = upload_vec(h_k, stream.get());
    auto d_v = upload_vec(h_v, stream.get());
    baryte::DeviceBuffer d_out(q_elems * sizeof(__half));

    baryte::kernels::launch_ref_prefill_attention_f16(
        d_q.data_as<__half>(), d_k.data_as<__half>(), d_v.data_as<__half>(),
        d_out.data_as<__half>(), c.batch_size, c.q_len, c.kv_len, c.kv_seq_stride,
        c.past_len, c.num_q_heads, c.num_kv_heads, c.head_dim, c.scale, c.causal,
        stream.get());

    const auto h_out = download_vec<__half>(d_out, q_elems, stream.get());
    stream.synchronize();
    expect_fp16_parity(h_out, ref);
  }

  // kv_len == 0 -> output must be zeroed
  {
    constexpr std::int64_t kB = 2;
    constexpr std::int64_t kQ = 3;
    constexpr std::int64_t kHq = 4;
    constexpr std::int64_t kD = 64;
    const std::size_t q_elems = static_cast<std::size_t>(kB * kQ * kHq * kD);
    const auto h_q = make_random_halfs(q_elems, 901u, -0.5f, 0.5f);
    const std::vector<__half> h_sentinel(q_elems, __float2half(1.5f));
    auto d_q = upload_vec(h_q, stream.get());
    auto d_out = upload_vec(h_sentinel, stream.get());

    baryte::kernels::launch_ref_prefill_attention_f16(
        d_q.data_as<__half>(), nullptr, nullptr, d_out.data_as<__half>(),
        kB, kQ, 0, 0, 0, kHq, 2, kD, 0.0f, true, stream.get());
    const auto h_out = download_vec<__half>(d_out, q_elems, stream.get());
    stream.synchronize();
    const std::uint16_t zero_bits = half_bits(__float2half(0.0f));
    for (std::size_t i = 0; i < h_out.size(); ++i) {
      EXPECT_EQ(half_bits(h_out[i]), zero_bits);
    }
  }

  // q_len == 0 and batch_size == 0 no-ops
  baryte::kernels::launch_ref_prefill_attention_f16(
      nullptr, nullptr, nullptr, nullptr, 1, 0, 8, 8, 0, 4, 4, 128, 0.0f, true, stream.get());
  baryte::kernels::launch_ref_prefill_attention_f16(
      nullptr, nullptr, nullptr, nullptr, 0, 4, 8, 8, 0, 4, 4, 128, 0.0f, true, stream.get());
  stream.synchronize();
}

TEST(RefDecodeAttentionTest, MhaGqaShortLongOddDimsAndZeroKv) {
  baryte::CudaStream stream;

  struct DecodeCase {
    std::int64_t batch_size;
    std::int64_t kv_len;
    std::int64_t kv_seq_stride;
    std::int64_t num_q_heads;
    std::int64_t num_kv_heads;
    std::int64_t head_dim;
    float scale;
  };

  const std::vector<DecodeCase> cases = {
      {1, 1, 16, 16, 16, 128, 0.0f},     // MHA 16/16, kv_len=1 (< num_warps)
      {2, 3, 32, 32, 4, 128, 0.0f},      // GQA 32/4, kv_len=3 (< num_warps), B=2, strided
      {2, 73, 96, 4, 4, 65, 0.0f},       // Odd head_dim=65, kv_len=73, B=2, strided
      {1, 257, 300, 32, 4, 128, 0.0f},   // Longer kv_len=257, strided
      {2, 17, 24, 8, 2, 320, 0.08f},     // Large head_dim=320 fallback + custom scale
  };

  for (std::size_t idx = 0; idx < cases.size(); ++idx) {
    const DecodeCase& c = cases[idx];
    const std::size_t q_elems =
        static_cast<std::size_t>(c.batch_size * c.num_q_heads * c.head_dim);
    const std::size_t kv_elems =
        static_cast<std::size_t>(c.batch_size * c.kv_seq_stride * c.num_kv_heads * c.head_dim);

    const auto h_q =
        make_random_halfs(q_elems, 1000u + static_cast<std::uint32_t>(idx), -0.5f, 0.5f);
    const auto h_k =
        make_random_halfs(kv_elems, 1100u + static_cast<std::uint32_t>(idx), -0.5f, 0.5f);
    const auto h_v =
        make_random_halfs(kv_elems, 1200u + static_cast<std::uint32_t>(idx), -0.5f, 0.5f);

    const auto ref = cpu_attention_f64(
        h_q, h_k, h_v, c.batch_size, 1, c.kv_len, c.kv_seq_stride, 0,
        c.num_q_heads, c.num_kv_heads, c.head_dim, c.scale, false);

    auto d_q = upload_vec(h_q, stream.get());
    auto d_k = upload_vec(h_k, stream.get());
    auto d_v = upload_vec(h_v, stream.get());
    baryte::DeviceBuffer d_out(q_elems * sizeof(__half));

    baryte::kernels::launch_ref_decode_attention_f16(
        d_q.data_as<__half>(), d_k.data_as<__half>(), d_v.data_as<__half>(),
        d_out.data_as<__half>(), c.batch_size, c.kv_len, c.kv_seq_stride,
        c.num_q_heads, c.num_kv_heads, c.head_dim, c.scale, stream.get());

    const auto h_out = download_vec<__half>(d_out, q_elems, stream.get());
    stream.synchronize();
    expect_fp16_parity(h_out, ref);
  }

  // kv_len == 0 -> output must be zeroed
  {
    constexpr std::int64_t kB = 2;
    constexpr std::int64_t kHq = 8;
    constexpr std::int64_t kD = 128;
    const std::size_t q_elems = static_cast<std::size_t>(kB * kHq * kD);
    const auto h_q = make_random_halfs(q_elems, 1301u, -0.5f, 0.5f);
    const std::vector<__half> h_sentinel(q_elems, __float2half(-2.0f));
    auto d_q = upload_vec(h_q, stream.get());
    auto d_out = upload_vec(h_sentinel, stream.get());

    baryte::kernels::launch_ref_decode_attention_f16(
        d_q.data_as<__half>(), nullptr, nullptr, d_out.data_as<__half>(),
        kB, 0, 16, kHq, 2, kD, 0.0f, stream.get());
    const auto h_out = download_vec<__half>(d_out, q_elems, stream.get());
    stream.synchronize();
    const std::uint16_t zero_bits = half_bits(__float2half(0.0f));
    for (std::size_t i = 0; i < h_out.size(); ++i) {
      EXPECT_EQ(half_bits(h_out[i]), zero_bits);
    }
  }

  // batch_size == 0 no-op
  baryte::kernels::launch_ref_decode_attention_f16(
      nullptr, nullptr, nullptr, nullptr, 0, 8, 8, 16, 4, 128, 0.0f, stream.get());
  stream.synchronize();
}

TEST(AttentionEndToEndTest, TwoLayerCachePrefillAndMultiStepDecode) {
  baryte::CudaStream stream;

  constexpr int kNumLayers = 2;
  constexpr std::int64_t kBatch = 2;
  constexpr std::int64_t kMaxSeqLen = 32;
  constexpr int kNumQHeads = 16;
  constexpr int kNumKvHeads = 4;
  constexpr int kHeadDim = 128;
  constexpr std::int64_t kPrefillTokens = 9;
  constexpr int kDecodeSteps = 5;

  baryte::ContiguousKVCache cache(baryte::ContiguousKVCacheConfig{
      .num_layers = kNumLayers,
      .batch_size = kBatch,
      .max_seq_len = kMaxSeqLen,
      .num_kv_heads = kNumKvHeads,
      .head_dim = kHeadDim,
  });

  // Maintain mirrored host KV buffers per layer [B, kMaxSeqLen, Hkv, D] for exact double reference
  const std::size_t layer_elems = static_cast<std::size_t>(kBatch * kMaxSeqLen * kNumKvHeads * kHeadDim);
  std::vector<std::vector<__half>> host_k_cache(
      kNumLayers, std::vector<__half>(layer_elems, __float2half(0.0f)));
  std::vector<std::vector<__half>> host_v_cache(
      kNumLayers, std::vector<__half>(layer_elems, __float2half(0.0f)));

  auto record_host_append = [&](int layer,
                                const std::vector<__half>& k_new,
                                const std::vector<__half>& v_new,
                                std::int64_t past_len,
                                std::int64_t num_tokens) {
    const std::size_t row_elems = static_cast<std::size_t>(kNumKvHeads * kHeadDim);
    for (std::int64_t b = 0; b < kBatch; ++b) {
      for (std::int64_t t = 0; t < num_tokens; ++t) {
        for (std::size_t r = 0; r < row_elems; ++r) {
          const std::size_t dst_idx =
              static_cast<std::size_t>((b * kMaxSeqLen + (past_len + t)) * kNumKvHeads * kHeadDim) + r;
          const std::size_t src_idx =
              static_cast<std::size_t>((b * num_tokens + t) * kNumKvHeads * kHeadDim) + r;
          host_k_cache[static_cast<std::size_t>(layer)][dst_idx] = k_new[src_idx];
          host_v_cache[static_cast<std::size_t>(layer)][dst_idx] = v_new[src_idx];
        }
      }
    }
  };

  // Prefill 9 tokens per layer
  for (int l = 0; l < kNumLayers; ++l) {
    const std::size_t q_elems =
        static_cast<std::size_t>(kBatch * kPrefillTokens * kNumQHeads * kHeadDim);
    const std::size_t kv_elems =
        static_cast<std::size_t>(kBatch * kPrefillTokens * kNumKvHeads * kHeadDim);

    const auto h_q =
        make_random_halfs(q_elems, 1400u + static_cast<std::uint32_t>(l), -0.5f, 0.5f);
    const auto h_k =
        make_random_halfs(kv_elems, 1500u + static_cast<std::uint32_t>(l), -0.5f, 0.5f);
    const auto h_v =
        make_random_halfs(kv_elems, 1600u + static_cast<std::uint32_t>(l), -0.5f, 0.5f);

    auto d_q = upload_vec(h_q, stream.get());
    auto d_k = upload_vec(h_k, stream.get());
    auto d_v = upload_vec(h_v, stream.get());
    baryte::DeviceBuffer d_out(q_elems * sizeof(__half));

    const std::int64_t past_len = cache.append_layer(
        l, d_k.data_as<__half>(), d_v.data_as<__half>(), kPrefillTokens, stream.get());
    EXPECT_EQ(past_len, 0);
    record_host_append(l, h_k, h_v, past_len, kPrefillTokens);

    baryte::kernels::launch_ref_prefill_attention_f16(
        d_q.data_as<__half>(), cache.k_layer(l), cache.v_layer(l), d_out.data_as<__half>(),
        kBatch, kPrefillTokens, kPrefillTokens, cache.max_seq_len(), 0,
        kNumQHeads, kNumKvHeads, kHeadDim, 0.0f, true, stream.get());

    const auto h_out = download_vec<__half>(d_out, q_elems, stream.get());
    stream.synchronize();
    const auto ref = cpu_attention_f64(
        h_q,
        host_k_cache[static_cast<std::size_t>(l)],
        host_v_cache[static_cast<std::size_t>(l)],
        kBatch, kPrefillTokens, kPrefillTokens, kMaxSeqLen, 0,
        kNumQHeads, kNumKvHeads, kHeadDim, 0.0f, true);
    expect_fp16_parity(h_out, ref);
  }

  // 5 autoregressive decode steps
  for (int step = 0; step < kDecodeSteps; ++step) {
    for (int l = 0; l < kNumLayers; ++l) {
      const std::size_t q_elems = static_cast<std::size_t>(kBatch * kNumQHeads * kHeadDim);
      const std::size_t kv_elems = static_cast<std::size_t>(kBatch * kNumKvHeads * kHeadDim);
      const std::uint32_t seed_base = static_cast<std::uint32_t>(2000 + step * 10 + l);

      const auto h_q = make_random_halfs(q_elems, seed_base + 1u, -0.5f, 0.5f);
      const auto h_k = make_random_halfs(kv_elems, seed_base + 2u, -0.5f, 0.5f);
      const auto h_v = make_random_halfs(kv_elems, seed_base + 3u, -0.5f, 0.5f);

      auto d_q = upload_vec(h_q, stream.get());
      auto d_k = upload_vec(h_k, stream.get());
      auto d_v = upload_vec(h_v, stream.get());
      baryte::DeviceBuffer d_out(q_elems * sizeof(__half));

      const std::int64_t past_len =
          cache.append_layer(l, d_k.data_as<__half>(), d_v.data_as<__half>(), 1, stream.get());
      EXPECT_EQ(past_len, kPrefillTokens + step);
      record_host_append(l, h_k, h_v, past_len, 1);

      const std::int64_t kv_len = past_len + 1;
      baryte::kernels::launch_ref_decode_attention_f16(
          d_q.data_as<__half>(), cache.k_layer(l), cache.v_layer(l), d_out.data_as<__half>(),
          kBatch, kv_len, cache.max_seq_len(), kNumQHeads, kNumKvHeads, kHeadDim, 0.0f,
          stream.get());

      const auto h_out = download_vec<__half>(d_out, q_elems, stream.get());
      stream.synchronize();
      const auto ref = cpu_attention_f64(
          h_q,
          host_k_cache[static_cast<std::size_t>(l)],
          host_v_cache[static_cast<std::size_t>(l)],
          kBatch, 1, kv_len, kMaxSeqLen, 0,
          kNumQHeads, kNumKvHeads, kHeadDim, 0.0f, false);
      expect_fp16_parity(h_out, ref);
    }
  }

  EXPECT_TRUE(cache.all_layers_aligned());
  EXPECT_EQ(cache.seq_len(), kPrefillTokens + kDecodeSteps);
}
