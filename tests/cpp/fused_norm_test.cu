#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "kernels/elementwise/fused_norm.h"
#include "kernels/elementwise/rmsnorm.h"
#include "kernels/elementwise/vector_add.h"
#include "runtime/kv_cache/paged_kv_pool.h"

namespace baryte::fused_norm_tests {

using Row = PagedKVPool::Row;
constexpr int kD = kernels::PagedKVLayerF16::kHeadDim;
constexpr int kPage = PagedKVCacheManager::kBlockSize;

template <typename T>
std::vector<T> read_device(const T* ptr, std::size_t size) {
  std::vector<T> result(size);
  BARYTE_CUDA_CHECK(cudaMemcpy(result.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
  return result;
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& data) {
  DeviceBuffer result(data.size() * sizeof(T));
  result.copy_from_host(data.data(), result.size_bytes());
  return result;
}

TEST(FusedNorm, ResidualInPlaceBothOutputs) {
  constexpr int width = 2048, rows = 17, n = width * rows;
  std::vector<__half> a(n), b(n);
  for (int i = 0; i < n; ++i) {
    a[i] = __float2half((i % 71 - 31) * 0.25f);
    b[i] = __float2half((i % 19 - 7) * 0.0625f);
  }
  auto x = upload(a), r = upload(b);
  auto weight = upload(std::vector<__half>(width, __float2half(1.25f)));
  DeviceBuffer sum(n * 2), norm(n * 2);
  auto* px = x.data_as<__half>();
  auto* pr = r.data_as<__half>();
  auto* w = weight.data_as<__half>();
  kernels::launch_vector_add_f16(px, pr, sum.data_as<__half>(), n, nullptr);
  kernels::launch_rmsnorm_f16(sum.data_as<__half>(), w, norm.data_as<__half>(), rows, width,
                              1e-6f, nullptr);
  kernels::launch_residual_rmsnorm_f16(px, pr, w, pr, px, rows, width, 1e-6f, nullptr);
  EXPECT_EQ(read_device(pr, n), read_device(sum.data_as<__half>(), n));
  const auto got = read_device(px, n);
  const auto ref = read_device(norm.data_as<__half>(), n);
  for (int i = 0; i < n; ++i) {
    const float y = __half2float(ref[i]);
    ASSERT_NEAR(__half2float(got[i]), y, 1e-3f + 2e-3f * std::abs(y));
  }
  EXPECT_THROW(kernels::launch_residual_rmsnorm_f16(px, pr, w, pr, pr, rows, width, 0, nullptr),
               std::invalid_argument);
  EXPECT_THROW(kernels::launch_residual_rmsnorm_f16(px + 1, pr, w, pr, px, 1, width, 0, nullptr),
               std::invalid_argument);
  EXPECT_THROW(kernels::launch_residual_rmsnorm_f16(px, pr, w, pr, px + 8, 1, width, 0, nullptr),
               std::invalid_argument);
}

TEST(FusedNorm, RaggedUploadInBatchOrderAndSharedWriteRejection) {
  PagedKVCacheManager mgr({8, 4, 63});
  PagedKVPool pool(mgr, 2, 2, 6);
  ASSERT_TRUE(mgr.allocate(3, 15));
  ASSERT_TRUE(mgr.allocate(1, 33));
  ASSERT_TRUE(mgr.append(3, 3).success);
  mgr.fork(3, 2);
  const std::array shared{Row{2, 1}};
  EXPECT_THROW((void)pool.try_upload(shared, nullptr), std::logic_error);
  const auto append = mgr.append(2, 1);
  ASSERT_TRUE(append.copy);
  const std::array rows{Row{2, 1}, Row{1, 3}, Row{3, 2}};
  ASSERT_TRUE(pool.try_upload(rows, nullptr));
  EXPECT_EQ(pool.max_blocks_per_seq(), 4);
  EXPECT_EQ(read_device(pool.block_tables(), 12),
            (std::vector<int>{0, 5, -1, -1, 1, 2, 3, -1, 0, 4, -1, -1}));
  EXPECT_EQ(read_device(pool.slot_mapping(), 6),
            (std::vector<int>{82, 46, 47, 48, 64, 65}));
  const std::array duplicate{Row{1, 1}, Row{1, 1}};
  const std::array large{Row{1, 7}};
  const std::array negative{Row{3, -1}};
  EXPECT_THROW((void)pool.try_upload(duplicate, nullptr), std::invalid_argument);
  EXPECT_THROW((void)pool.try_upload(large, nullptr), std::invalid_argument);
  EXPECT_THROW((void)pool.try_upload(negative, nullptr), std::invalid_argument);
  mgr.preempt(1);
  const std::array empty{Row{1, 0}};
  ASSERT_TRUE(pool.try_upload(empty, nullptr));
  EXPECT_EQ(read_device(pool.block_tables(), 4), std::vector<int>(4, -1));
}

TEST(FusedNorm, CopyOnWriteEveryPartialLengthAllPlanesAndNoUnusedTail) {
  constexpr int layers = 3, heads = 2, blocks = 5;
  constexpr int token = heads * kD, page = token * kPage, plane = page * blocks;
  PagedKVCacheManager mgr({blocks, 3, 64});
  PagedKVPool pool(mgr, layers, heads, 32);
  std::vector<std::uint16_t> expected(2 * layers * plane);
  ASSERT_EQ(pool.layer(2).values, pool.data() + 5 * plane);
  for (int tail = 1; tail < kPage; ++tail) {
    ASSERT_TRUE(mgr.allocate(0, kPage + tail));
    mgr.fork(0, 1);
    mgr.fork(0, 2);
    for (std::size_t i = 0; i < expected.size(); ++i)
      expected[i] = static_cast<std::uint16_t>(i * 73 + i / page + tail);
    BARYTE_CUDA_CHECK(cudaMemcpy(pool.data(), expected.data(), expected.size() * 2,
                                 cudaMemcpyHostToDevice));
    for (int child : {2, 1}) {
      const auto a = mgr.append(child, child == 2 ? 17 : 1);
      ASSERT_TRUE(a.copy);
      const auto copy = *a.copy;
      pool.copy_prefix(copy, nullptr);
      for (int p = 0; p < 2 * layers; ++p) {
        auto* base = expected.data() + p * plane;
        std::copy_n(base + page * copy.source, token * tail, base + page * copy.destination);
      }
    }
    EXPECT_EQ(read_device(reinterpret_cast<std::uint16_t*>(pool.data()), expected.size()), expected);
    for (int seq : {0, 1, 2}) mgr.evict(seq);
    EXPECT_EQ(mgr.num_free_blocks(), blocks);
  }
}

template <int q>
void replay_fork(bool per_head) {
  constexpr int layers = 2, blocks = 6, kv = 2, stride = (q + 2 * kv) * kD;
  constexpr int width = kv * kD, plane = blocks * kPage * width;
  CudaStream stream;
  PagedKVCacheManager mgr({blocks, 2, 64});
  PagedKVPool pool(mgr, layers, kv, 2);
  ASSERT_TRUE(mgr.allocate(0, 31));
  mgr.fork(0, 1);
  const auto growth = mgr.append(1, 2);
  ASSERT_TRUE(growth.copy);
  const auto src = growth.copy->source;
  const auto dst = growth.copy->destination;
  std::vector<__half> expected(layers * 2 * plane, __float2half(-9.0f));
  for (int p = 0; p < 2 * layers; ++p) {
    auto* base = expected.data() + p * plane;
    std::fill_n(base + src * kPage * width, 15 * width, __float2half(2.0f + p));
  }
  BARYTE_CUDA_CHECK(cudaMemcpy(pool.data(), expected.data(), expected.size() * 2,
                               cudaMemcpyHostToDevice));
  std::vector<__half> packed(2 * stride, __float2half(1.0f));
  std::fill_n(packed.begin() + (q + kv) * kD, width, __float2half(23.0f));
  std::fill_n(packed.end() - width, width, __float2half(42.0f));
  auto qkv = upload(packed);
  auto w = upload(std::vector<__half>(q * kD, __float2half(1.0f)));
  auto pos = upload(std::vector<std::int64_t>{0, 1});
  auto cos = upload(std::vector<float>(kD, 1.0f));
  auto sin = upload(std::vector<float>(kD, 0.0f));
  DeviceBuffer query(2 * q * kD * 2);
  const auto s = stream.get();
  pool.copy_prefix(*growth.copy, s);
  for (int p = 0; p < 2 * layers; ++p) {
    auto* base = expected.data() + p * plane;
    std::copy_n(base + src * kPage * width, 15 * width, base + dst * kPage * width);
  }
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  BARYTE_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  for (int l = 0; l < layers; ++l) {
    kernels::launch_qk_norm_rope_scatter_f16(
        {qkv.data_as<__half>(), stride, w.data_as<__half>(), w.data_as<__half>(),
         pos.data_as<std::int64_t>(), {cos.data_as<float>(), sin.data_as<float>(), 2, kD},
         pool.slot_mapping(), pool.layer(l), query.data_as<__half>(), 2, q, 0.0f, per_head}, s);
  }
  BARYTE_CUDA_CHECK(cudaStreamEndCapture(s, &graph));
  BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  for (int seq : {1, 0}) {
    if (seq == 0) {
      const auto a = mgr.append(0, 2);
      ASSERT_TRUE(a.success && !a.copy);
      // Change both V rows so a stray parent write into the child is visible.
      for (int t = 0; t < 2; ++t) {
        auto* v = qkv.data_as<__half>() + t * stride + (q + kv) * kD;
        BARYTE_CUDA_CHECK(cudaMemsetAsync(v, 0, width * sizeof(__half), s));
      }
    }
    const std::array batch{Row{seq, 2}};
    ASSERT_TRUE(pool.try_upload(batch, s));
    BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, s));
    stream.synchronize();
    for (int p = 0; p < 2 * layers; ++p) {
      for (int t = 0; t < 2; ++t) {
        const auto slot = mgr.slot(seq, 31 + t);
        const float v = seq == 0 ? 0.0f : (t == 0 ? 23.0f : 42.0f);
        const float value = p % 2 == 0 ? 1.0f : v;
        std::fill_n(expected.data() + p * plane + slot * width, width, __float2half(value));
      }
    }
    EXPECT_EQ(read_device(pool.data(), expected.size()), expected);
    EXPECT_EQ(read_device(query.data_as<__half>(), 2 * q * kD),
              std::vector<__half>(2 * q * kD, __float2half(1.0f)));
  }
  BARYTE_CUDA_CHECK(cudaGraphExecDestroy(exec));
  BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));
  const kernels::QKNormRopeScatterF16 overlap{
      qkv.data_as<__half>(), stride, w.data_as<__half>(), w.data_as<__half>(),
      pos.data_as<std::int64_t>(), {cos.data_as<float>(), sin.data_as<float>(), 2, kD},
      pool.slot_mapping(), pool.layer(0), pool.data() + kD, 2, q, 0.0f, per_head};
  EXPECT_THROW(kernels::launch_qk_norm_rope_scatter_f16(overlap, s), std::invalid_argument);
}

TEST(FusedNorm, FullWidthGraphWritesOnlyDetachedTail) {
  replay_fork<4>(false);
  replay_fork<16>(false);
  replay_fork<24>(false);
}
TEST(FusedNorm, PerHeadGraphWritesOnlyDetachedTail) { replay_fork<16>(true); }

TEST(FusedNorm, InvalidPoolAndPrefix) {
  PagedKVCacheManager mgr({2, 2, 32});
  EXPECT_THROW(PagedKVPool(mgr, 0, 2, 1), std::invalid_argument);
  PagedKVPool pool(mgr, 1, 1, 1);
  EXPECT_THROW((void)pool.layer(-1), std::out_of_range);
  EXPECT_THROW((void)pool.layer(1), std::out_of_range);
  ASSERT_TRUE(mgr.allocate(1, 2));
  EXPECT_THROW(pool.copy_prefix({0, 0, 1}, nullptr), std::invalid_argument);
  EXPECT_THROW(pool.copy_prefix({0, 1, 1}, nullptr), std::invalid_argument);
  EXPECT_THROW(pool.copy_prefix({0, 1, 16}, nullptr), std::invalid_argument);
  EXPECT_THROW(pool.copy_prefix({0, 2, 1}, nullptr), std::out_of_range);
}

}  // namespace baryte::fused_norm_tests
