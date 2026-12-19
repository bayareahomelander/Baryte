#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "kernels/attention/paged_attention.h"
#include "runtime/kv_cache/paged_kv_pool.h"

namespace baryte::paged_attention_tests {

using namespace kernels;
using Row = PagedKVPool::Row;
using Variant = PagedAttentionVariant;
constexpr int D = PagedKVLayerF16::kHeadDim;

// Equal scores make the exact answer the mean of all visible physical
// slots. Do not initialize unused pages or tails, even under initcheck.
void replay(bool prefill, int group, Variant variant) {
  constexpr int kv = 2, width = kv * D;
  const int heads = kv * group, tokens = prefill ? 5 : 2;
  CudaStream stream;
  const auto s = stream.get();
  PagedKVCacheManager manager({24, 2, 256});
  PagedKVPool pool(manager, 2, kv, tokens);
  ASSERT_TRUE(manager.allocate(0, 32));
  manager.fork(0, 1);
  ASSERT_TRUE(manager.append(1, 81).success);
  ASSERT_TRUE(manager.append(0, 17).success);
  auto layer = pool.layer(1);
  DeviceBuffer lengths(2 * sizeof(int)), offsets(3 * sizeof(int));
  DeviceBuffer q(tokens * heads * D * sizeof(__half)), out(q.size_bytes());
  q.zero_async(s);
  PagedAttentionF16 args{q.data_as<__half>(), layer, pool.block_tables(), lengths.data_as<int>(),
                         prefill ? offsets.data_as<int>() : nullptr, out.data_as<__half>(),
                         tokens, heads, 2, pool.max_blocks_per_seq(), variant};
  DeviceBuffer scratch(paged_attention_workspace_bytes(args));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  BARYTE_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  launch_paged_attention_f16(args, scratch.data(), scratch.size_bytes(), s);
  BARYTE_CUDA_CHECK(cudaStreamEndCapture(s, &graph));
  BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

  std::vector<__half> actual(tokens * heads * D);
  for (int first : {0, 1}) {
    if (first) {
      manager.preempt(1);
      ASSERT_TRUE(manager.append(1, 7).success);
      ASSERT_TRUE(manager.append(0, 149).success);
    }
    const int n = prefill ? 2 + first : 1;
    const std::array batch{Row{first, n}, Row{1 - first, tokens - n}};
    const std::array lens{manager.seq_len(first), manager.seq_len(1 - first)};
    const std::array cu{0, n, tokens};
    ASSERT_TRUE(pool.try_upload(batch, s));
    lengths.copy_from_host_async(lens.data(), lengths.size_bytes(), s);
    offsets.copy_from_host_async(cu.data(), offsets.size_bytes(), s);
    auto value = [](int slot, int head, int d) {
      return static_cast<float>((slot * 7 + d + head * 11) % 37 - 18);
    };
    std::vector<__half> values(layer.blocks * PagedKVLayerF16::kBlockSize * width);
    for (int i = 0; i < 2; ++i) {
      for (int t = 0; t < lens[i]; ++t) {
        const int slot = manager.slot(batch[i].sequence, t);
        for (int j = 0; j < width; ++j)
          values[slot * width + j] = __float2half(value(slot, j / D, j % D));
      }
    }
    for (int i = 0; i < 2; ++i) {
      for (int t = 0; t < lens[i]; t += PagedKVLayerF16::kBlockSize) {
        const int start = manager.slot(batch[i].sequence, t) * width;
        const auto bytes = std::min(lens[i] - t, PagedKVLayerF16::kBlockSize) * width * sizeof(__half);
        BARYTE_CUDA_CHECK(cudaMemsetAsync(layer.keys + start, 0, bytes, s));
        BARYTE_CUDA_CHECK(cudaMemcpyAsync(layer.values + start, values.data() + start, bytes,
                                         cudaMemcpyHostToDevice, s));
      }
    }
    BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, s));
    stream.synchronize();
    out.copy_to_host(actual.data(), out.size_bytes());
    for (int t = 0; t < tokens; ++t) {
      const int i = t < n ? 0 : 1;
      const int visible = lens[i] - (cu[i + 1] - 1 - t);
      for (int j = 0; j < heads * D; ++j) {
        float total = 0;
        for (int u = 0; u < visible; ++u)
          total += value(manager.slot(batch[i].sequence, u), j / D / group, j % D);
        const float ref = total / visible;
        ASSERT_NEAR(__half2float(actual[t * heads * D + j]), ref, 1e-3f + 2e-3f * std::abs(ref));
      }
    }
  }
  BARYTE_CUDA_CHECK(cudaGraphExecDestroy(exec));
  BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST(PagedAttention, RaggedMhaGraph) { replay(true, 1, Variant::kAuto); }
TEST(PagedAttention, RaggedGqaGraph) { replay(true, 8, Variant::kAuto); }
TEST(PagedAttention, DecodeMhaGraph) { replay(false, 1, Variant::kAuto); }
TEST(PagedAttention, DecodeGqaGraph) { replay(false, 8, Variant::kAuto); }

TEST(PagedAttention, Ablations) {
  for (auto mode : {Variant::kPerHead, Variant::kPerHeadSplit, Variant::kGrouped})
    replay(false, 8, mode);
}

TEST(PagedAttention, LongFragmentedRowAndInvalidPage) {
  constexpr int blocks = 2048, length = blocks * 16 - 1, heads = 8;
  PagedKVCacheManager manager({blocks, 1, blocks * 16});
  PagedKVPool pool(manager, 1, 1, 1);
  auto layer = pool.layer(0);
  DeviceBuffer q(heads * D * sizeof(__half)), out(q.size_bytes());
  DeviceBuffer table(blocks * sizeof(int)), lengths(sizeof(int));
  std::vector<int> ids(blocks);
  for (int i = 0; i < blocks; ++i) ids[i] = (i * 151) % blocks;
  table.copy_from_host(ids.data(), table.size_bytes());
  lengths.copy_from_host(&length, sizeof(length));
  q.zero_async(nullptr);
  BARYTE_CUDA_CHECK(cudaMemset(layer.keys, 0, blocks * 16 * D * sizeof(__half)));
  const std::vector<__half> ones(blocks * 16 * D, __float2half(1.f));
  BARYTE_CUDA_CHECK(cudaMemcpy(layer.values, ones.data(), ones.size() * sizeof(__half),
                               cudaMemcpyHostToDevice));
  const PagedAttentionF16 p{q.data_as<__half>(), layer, table.data_as<int>(), lengths.data_as<int>(),
                           nullptr, out.data_as<__half>(), 1, heads, 1, blocks};
  DeviceBuffer tmp(paged_attention_workspace_bytes(p));
  for (int id : {ids.back(), -1, blocks}) {
    ids.back() = id;
    table.copy_from_host(ids.data(), table.size_bytes());
    launch_paged_attention_f16(p, tmp.data(), tmp.size_bytes(), nullptr);
    std::array<__half, heads * D> actual;
    out.copy_to_host(actual.data(), out.size_bytes());
    for (const auto x : actual) {
      if (id >= 0 && id < blocks) {
        ASSERT_EQ(__half2float(x), 1.f);
      } else {
        ASSERT_TRUE(std::isnan(__half2float(x)));
      }
    }
  }
}

TEST(PagedAttention, InvalidLaunch) {
  PagedKVCacheManager manager({16, 2, 256});
  PagedKVPool pool(manager, 1, 1, 2);
  DeviceBuffer q(2 * 8 * D * sizeof(__half)), out(q.size_bytes()), lengths(2 * sizeof(int));
  PagedAttentionF16 p{q.data_as<__half>(), pool.layer(0), pool.block_tables(), lengths.data_as<int>(),
                      nullptr, out.data_as<__half>(), 2, 8, 2, pool.max_blocks_per_seq()};
  const auto bytes = paged_attention_workspace_bytes(p);
  ASSERT_GT(bytes, 0u);
  DeviceBuffer tmp(bytes);
  EXPECT_THROW(launch_paged_attention_f16(p, tmp.data(), bytes - 1, nullptr), std::invalid_argument);
  EXPECT_THROW(launch_paged_attention_f16(p, nullptr, bytes, nullptr), std::invalid_argument);
  EXPECT_THROW(launch_paged_attention_f16(p, q.data(), bytes, nullptr), std::invalid_argument);
  for (auto* invalid : {p.cache.keys, p.cache.values, tmp.data_as<__half>(), q.data_as<__half>() + 8,
                        out.data_as<__half>() + 1}) {
    auto args = p;
    args.out = invalid;
    EXPECT_THROW(launch_paged_attention_f16(args, tmp.data(), bytes, nullptr), std::invalid_argument);
  }
  for (int i : {0, -1, 3, 32768}) {
    auto args = p;
    args.q_heads = i;
    EXPECT_THROW((void)paged_attention_workspace_bytes(args), std::invalid_argument);
  }
  p.tokens = 3;
  EXPECT_THROW((void)paged_attention_workspace_bytes(p), std::invalid_argument);
  p.tokens = 2;
  p.table_stride = 0;
  EXPECT_THROW((void)paged_attention_workspace_bytes(p), std::invalid_argument);
}

}  // namespace baryte::paged_attention_tests
