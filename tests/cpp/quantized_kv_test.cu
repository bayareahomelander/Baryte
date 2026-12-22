#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "kernels/attention/quantized_kv.h"

namespace baryte::quantized_kv_tests {
using namespace kernels;

// Uniform scores and constant channels per Value make the visible mean
// exact before FP16 rounding for all three formats. Leave tails uninitialized.
// Mapped rings sit in a larger allocation, in another order than the rows.
void replay(KVFormat format, bool grouped, bool mapped = false) {
  constexpr int page = 16, d = 128, kv = 2, blocks = 16, tokens = 17;
  const int heads = grouped ? kv * 8 : kv, stride = (heads + 2 * kv) * d;
  const int ring_pages = format == KVFormat::kKivi ? 4 : 0, rings = mapped ? 4 : 2;
  CudaStream stream;
  const auto s = stream.get();
  DeviceBuffer records(blocks * kv * kv_record_bytes(format));
  DeviceBuffer ring(rings * 2 * ring_pages * page * kv * d * sizeof(__half));
  DeviceBuffer table(blocks * sizeof(int)), lengths(2 * sizeof(int)), offsets(3 * sizeof(int));
  DeviceBuffer ring_rows(2 * sizeof(int));
  DeviceBuffer x(tokens * stride * sizeof(__half)), w(heads * d * sizeof(__half));
  DeviceBuffer q(tokens * heads * d * sizeof(__half)), out(q.size_bytes());
  DeviceBuffer positions(tokens * sizeof(std::int64_t)), rope(d / 2 * sizeof(float));
  w.zero_async(s);
  positions.zero_async(s);
  rope.zero_async(s);
  QuantizedBatch batch{
      {records.data_as<std::uint8_t>(), ring.data_as<__half>(), blocks, kv, format,
       ring_pages ? 32 : 0, ring_pages, mapped ? rings : 0},
      table.data_as<int>(), lengths.data_as<int>(), offsets.data_as<int>(), tokens, heads, 2, 8,
      mapped ? ring_rows.data_as<int>() : nullptr};
  QuantizedScatter scatter{batch, x.data_as<__half>(), w.data_as<__half>(), w.data_as<__half>(),
                           positions.data_as<std::int64_t>(),
                           {rope.data_as<float>(), rope.data_as<float>(), 1, d},
                           q.data_as<__half>(), 1e-6f, grouped};
  DeviceBuffer tmp(quantized_attention_workspace_bytes(batch));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  BARYTE_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  launch_quantized_scatter(scatter, s);
  launch_quantized_attention(batch, scatter.q_out, out.data_as<__half>(), tmp.data(), tmp.size_bytes(), s);
  BARYTE_CUDA_CHECK(cudaStreamEndCapture(s, &graph));
  BARYTE_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  std::array<int, 2> lens{};
  std::array<int, blocks> ids{};
  std::array<int, 2> owners{rings - 1, 1};
  ring_rows.copy_from_host_async(owners.data(), ring_rows.size_bytes(), s);
  ids.fill(-1);
  std::vector<__half> input(tokens * stride, __float2half(0.f)), result(tokens * heads * d);
  for (int split : {16, 0, 1, 14, 3, 17, 8, 2, 16, 7}) {
    const std::array cu{0, split, tokens};
    for (int r = 0; r < 2; ++r) {
      for (int i = cu[r]; i < cu[r + 1]; ++i) {
        const int t = lens[r]++;
        ids[r * 8 + t / page] = ((r * 8 + t / page) * 7 + 3) % blocks;
        for (int j = 0; j < kv * d; ++j)
          input[i * stride + (heads + kv) * d + j] = __float2half(float(t + j / d));
      }
    }
    table.copy_from_host_async(ids.data(), table.size_bytes(), s);
    lengths.copy_from_host_async(lens.data(), lengths.size_bytes(), s);
    offsets.copy_from_host_async(cu.data(), offsets.size_bytes(), s);
    x.copy_from_host_async(input.data(), x.size_bytes(), s);
    BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, s));
    stream.synchronize();
    out.copy_to_host(result.data(), out.size_bytes());
    for (int i = 0; i < tokens; ++i) {
      const int r = i < split ? 0 : 1;
      const int last = lens[r] - (cu[r + 1] - i);
      for (int j = 0; j < heads * d; ++j) {
        const float expected = 0.5f * last + j / (heads / kv * d);
        ASSERT_EQ(__half2float(result[i * heads * d + j]), expected);
      }
    }
    // Both rows have the same completed first page, including their rings.
    if (lens[1] >= page) ids[8] = ids[0];
  }
  if (mapped) {
    // Replaying the last step with a ring index out of range poisons that row alone.
    for (int bad : {rings, -1}) {
      owners[0] = bad;
      ring_rows.copy_from_host_async(owners.data(), ring_rows.size_bytes(), s);
      BARYTE_CUDA_CHECK(cudaGraphLaunch(exec, s));
      stream.synchronize();
      std::vector<__half> poisoned(result.size());
      out.copy_to_host(poisoned.data(), out.size_bytes());
      const int first = 7 * heads * d;  // the last split
      for (int i = 0; i < tokens * heads * d; ++i) {
        if (i < first) ASSERT_TRUE(std::isnan(__half2float(poisoned[i])));
        else ASSERT_EQ(__half2float(poisoned[i]), __half2float(result[i]));
      }
    }
  }
  BARYTE_CUDA_CHECK(cudaGraphExecDestroy(exec));
  BARYTE_CUDA_CHECK(cudaGraphDestroy(graph));
}

TEST(QuantizedKV, Int8Mha) { replay(KVFormat::kInt8, false); }
TEST(QuantizedKV, Int8Gqa) { replay(KVFormat::kInt8, true); }
TEST(QuantizedKV, Int4Mha) { replay(KVFormat::kInt4, false); }
TEST(QuantizedKV, Int4Gqa) { replay(KVFormat::kInt4, true); }
TEST(QuantizedKV, KiviMha) { replay(KVFormat::kKivi, false); }
TEST(QuantizedKV, KiviGqa) { replay(KVFormat::kKivi, true); }
TEST(QuantizedKV, KiviMhaMappedRings) { replay(KVFormat::kKivi, false, true); }
TEST(QuantizedKV, KiviGqaMappedRings) { replay(KVFormat::kKivi, true, true); }

TEST(QuantizedKV, RejectsUnsafeBuffers) {
  DeviceBuffer data(65536);
  QuantizedBatch p{{data.data_as<std::uint8_t>(), nullptr, 1, 1, KVFormat::kKivi, 16, 1},
                   data.data_as<int>(), data.data_as<int>(), nullptr, 1, 8, 1, 32};
  EXPECT_THROW((void)quantized_attention_workspace_bytes(p), std::invalid_argument);
  p.cache.ring_pages = 2;
  const auto bytes = quantized_attention_workspace_bytes(p);
  ASSERT_GT(bytes, 0u);
  DeviceBuffer tmp(bytes), ring(16384), out(2048);
  p.cache.recent = ring.data_as<__half>();
  p.block_tables += 1024;
  p.seq_lens += 2048;
  auto mapped = p;
  mapped.ring_rows = mapped.seq_lens + 16;
  EXPECT_THROW((void)quantized_attention_workspace_bytes(mapped), std::invalid_argument);  // no count
  mapped.cache.rings = -1;
  EXPECT_THROW((void)quantized_attention_workspace_bytes(mapped), std::invalid_argument);
  mapped.cache.rings = 1;
  EXPECT_EQ(quantized_attention_workspace_bytes(mapped), bytes);
  const auto* q = data.data_as<__half>() + 8192;
  EXPECT_THROW(launch_quantized_attention(mapped, q, const_cast<__half*>(q) + 4096,
                                          const_cast<int*>(mapped.ring_rows), bytes, nullptr),
               std::invalid_argument);
  EXPECT_THROW(launch_quantized_attention(p, q, out.data_as<__half>(), tmp.data(), bytes - 1, nullptr),
               std::invalid_argument);
  EXPECT_THROW(launch_quantized_attention(p, q, p.cache.recent + 8, tmp.data(), bytes, nullptr),
               std::invalid_argument);
  EXPECT_THROW(launch_quantized_attention(p, q, out.data_as<__half>(), p.cache.records, bytes, nullptr),
               std::invalid_argument);
}

}  // namespace baryte::quantized_kv_tests
