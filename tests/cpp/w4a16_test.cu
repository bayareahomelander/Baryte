#include <gtest/gtest.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "kernels/common/cuda_utils.cuh"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/w4a16/w4a16_gemm.h"
#include "kernels/w4a16/w4a16_gemv.h"
#include "kernels/w4a16/w4a16_layout.h"
#include "kernels/w4a16/w4a16_ref.h"
#include "runtime/loader/model_config.h"
#include "runtime/loader/safetensors.h"
#include "runtime/loader/w4a16_loader.h"

namespace {

using namespace baryte;
using namespace baryte::kernels;

std::uint16_t f16_to_bits(__half h) noexcept {
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

std::optional<std::string> get_env_var(const char* name) {
#if defined(_WIN32)
  char* buf = nullptr;
  std::size_t len = 0;
  if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) {
    return std::nullopt;
  }
  std::string out(buf);
  std::free(buf);
  if (out.empty()) {
    return std::nullopt;
  }
  return out;
#else
  const char* val = std::getenv(name);
  if (val == nullptr || val[0] == '\0') {
    return std::nullopt;
  }
  return std::string(val);
#endif
}

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::string& prefix) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() / (prefix + "_" + std::to_string(stamp));
    std::filesystem::create_directories(path_);
  }

  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
};

struct TensorBlob {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

template <typename T>
TensorBlob make_blob(std::string name, std::string dtype, std::vector<std::int64_t> shape,
                     const std::vector<T>& data) {
  TensorBlob b;
  b.name = std::move(name);
  b.dtype = std::move(dtype);
  b.shape = std::move(shape);
  b.bytes.resize(data.size() * sizeof(T));
  if (!b.bytes.empty()) {
    std::memcpy(b.bytes.data(), data.data(), b.bytes.size());
  }
  return b;
}

void write_safetensors_file(const std::filesystem::path& path,
                            const std::vector<TensorBlob>& blobs,
                            const std::string& baryte_format_meta = kW4A16FormatName,
                            const std::string& baryte_method_meta = "") {
  std::ostringstream hdr;
  hdr << "{";
  bool first = true;
  if (!baryte_format_meta.empty() || !baryte_method_meta.empty()) {
    hdr << "\"__metadata__\":{";
    bool mfirst = true;
    if (!baryte_format_meta.empty()) {
      hdr << "\"baryte_format\":\"" << baryte_format_meta << "\"";
      mfirst = false;
    }
    if (!baryte_method_meta.empty()) {
      if (!mfirst) hdr << ",";
      hdr << "\"baryte_quant_method\":\"" << baryte_method_meta << "\"";
    }
    hdr << "}";
    first = false;
  }

  std::size_t offset = 0;
  for (const auto& b : blobs) {
    if (!first) hdr << ",";
    first = false;
    const std::size_t end = offset + b.bytes.size();
    hdr << "\"" << b.name << "\":{\"dtype\":\"" << b.dtype << "\",\"shape\":[";
    for (std::size_t i = 0; i < b.shape.size(); ++i) {
      if (i > 0) hdr << ",";
      hdr << b.shape[i];
    }
    hdr << "],\"data_offsets\":[" << offset << "," << end << "]}";
    offset = end;
  }
  hdr << "}";

  const std::string header_json = hdr.str();
  std::ofstream ofs(path, std::ios::binary);
  ASSERT_TRUE(ofs.good());
  const std::uint64_t hdr_len = static_cast<std::uint64_t>(header_json.size());
  std::uint8_t hdr_bytes[8]{};
  for (int i = 0; i < 8; ++i) {
    hdr_bytes[i] = static_cast<std::uint8_t>((hdr_len >> (8 * i)) & 0xFFULL);
  }
  ofs.write(reinterpret_cast<const char*>(hdr_bytes), 8);
  ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
  for (const auto& b : blobs) {
    if (!b.bytes.empty()) {
      ofs.write(reinterpret_cast<const char*>(b.bytes.data()),
                static_cast<std::streamsize>(b.bytes.size()));
    }
  }
  ofs.flush();
  ASSERT_TRUE(ofs.good());
}

void write_text_file(const std::filesystem::path& path, const std::string& text) {
  std::ofstream ofs(path, std::ios::binary);
  ASSERT_TRUE(ofs.good());
  ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
  ofs.flush();
  ASSERT_TRUE(ofs.good());
}

void verify_cpu_gpu_roundtrip(std::int64_t out_features, std::int64_t in_features,
                              bool has_zero_point, std::uint32_t seed) {
  const W4A16PackedShape shape =
      compute_w4a16_packed_shape(out_features, in_features, kW4A16GroupSize);

  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> u4_dist(0, 15);
  std::uniform_real_distribution<float> scale_dist(-2.5f, 2.5f);

  const std::size_t nk = static_cast<std::size_t>(out_features * in_features);
  const std::size_t ng = static_cast<std::size_t>(out_features * shape.num_groups);
  std::vector<std::uint8_t> h_q(nk);
  std::vector<__half> h_scales(ng);
  std::vector<std::uint8_t> h_zeros(ng, static_cast<std::uint8_t>(kW4A16SymZeroPoint));

  for (std::size_t i = 0; i < nk; ++i) {
    h_q[i] = static_cast<std::uint8_t>(u4_dist(rng));
  }
  for (std::size_t i = 0; i < ng; ++i) {
    h_scales[i] = __float2half_rn(scale_dist(rng));
    if (has_zero_point) {
      h_zeros[i] = static_cast<std::uint8_t>(u4_dist(rng));
    }
  }

  // CPU reference pack & unpack
  std::vector<std::uint32_t> cpu_qw(static_cast<std::size_t>(shape.qweight_words), 0u);
  std::vector<__half> cpu_sc(static_cast<std::size_t>(shape.scales_elems));
  std::vector<std::uint32_t> cpu_qz(
      has_zero_point ? static_cast<std::size_t>(shape.zeros_words) : 0u, 0u);

  pack_w4a16_cpu(h_q.data(), h_scales.data(), has_zero_point ? h_zeros.data() : nullptr,
                 out_features, in_features, kW4A16GroupSize, has_zero_point, cpu_qw.data(),
                 cpu_sc.data(), has_zero_point ? cpu_qz.data() : nullptr);

  std::vector<std::uint8_t> cpu_unpacked_q(nk, 255u);
  std::vector<__half> cpu_unpacked_s(ng);
  std::vector<std::uint8_t> cpu_unpacked_z(ng, 255u);
  std::vector<__half> cpu_dequant(nk);

  unpack_w4a16_cpu(cpu_qw.data(), cpu_sc.data(), has_zero_point ? cpu_qz.data() : nullptr,
                   out_features, in_features, kW4A16GroupSize, has_zero_point,
                   cpu_unpacked_q.data(), cpu_unpacked_s.data(), cpu_unpacked_z.data(),
                   cpu_dequant.data());

  ASSERT_EQ(cpu_unpacked_q, h_q);
  ASSERT_EQ(cpu_unpacked_z, h_zeros);
  for (std::size_t i = 0; i < ng; ++i) {
    ASSERT_EQ(f16_to_bits(cpu_unpacked_s[i]), f16_to_bits(h_scales[i]));
  }

  // GPU pack -> compare bitwise with CPU pack
  DeviceBuffer d_q(nk);
  DeviceBuffer d_s(ng * sizeof(__half));
  DeviceBuffer d_z(has_zero_point ? ng : 0u);
  BARYTE_CUDA_CHECK(cudaMemcpy(d_q.data(), h_q.data(), nk, cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(
      cudaMemcpy(d_s.data(), h_scales.data(), ng * sizeof(__half), cudaMemcpyHostToDevice));
  if (has_zero_point) {
    BARYTE_CUDA_CHECK(cudaMemcpy(d_z.data(), h_zeros.data(), ng, cudaMemcpyHostToDevice));
  }

  DeviceBuffer d_qw(static_cast<std::size_t>(shape.qweight_words) * sizeof(std::uint32_t));
  DeviceBuffer d_sc(static_cast<std::size_t>(shape.scales_elems) * sizeof(__half));
  DeviceBuffer d_qz(
      has_zero_point ? static_cast<std::size_t>(shape.zeros_words) * sizeof(std::uint32_t) : 0u);

  launch_w4a16_pack(d_q.data_as<std::uint8_t>(), d_s.data_as<__half>(),
                    has_zero_point ? d_z.data_as<std::uint8_t>() : nullptr,
                    d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                    has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr, out_features,
                    in_features, kW4A16GroupSize, has_zero_point);
  BARYTE_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<std::uint32_t> gpu_qw(cpu_qw.size());
  std::vector<__half> gpu_sc(cpu_sc.size());
  BARYTE_CUDA_CHECK(
      cudaMemcpy(gpu_qw.data(), d_qw.data(), d_qw.size_bytes(), cudaMemcpyDeviceToHost));
  BARYTE_CUDA_CHECK(
      cudaMemcpy(gpu_sc.data(), d_sc.data(), d_sc.size_bytes(), cudaMemcpyDeviceToHost));
  ASSERT_EQ(gpu_qw, cpu_qw);
  for (std::size_t i = 0; i < cpu_sc.size(); ++i) {
    ASSERT_EQ(f16_to_bits(gpu_sc[i]), f16_to_bits(cpu_sc[i]));
  }
  if (has_zero_point) {
    std::vector<std::uint32_t> gpu_qz(cpu_qz.size());
    BARYTE_CUDA_CHECK(
        cudaMemcpy(gpu_qz.data(), d_qz.data(), d_qz.size_bytes(), cudaMemcpyDeviceToHost));
    ASSERT_EQ(gpu_qz, cpu_qz);
  }

  // GPU raw unpack + GPU PTX lop3.b32 magic-bias dequant -> compare bitwise with CPU
  DeviceBuffer d_q_out(nk);
  DeviceBuffer d_s_out(ng * sizeof(__half));
  DeviceBuffer d_z_out(ng);
  DeviceBuffer d_deq_out(nk * sizeof(__half));

  launch_w4a16_unpack_raw(d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                          has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr,
                          d_q_out.data_as<std::uint8_t>(), d_s_out.data_as<__half>(),
                          d_z_out.data_as<std::uint8_t>(), out_features, in_features,
                          kW4A16GroupSize, has_zero_point);
  launch_w4a16_dequant_f16(d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                           has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr,
                           d_deq_out.data_as<__half>(), out_features, in_features, kW4A16GroupSize,
                           has_zero_point);
  BARYTE_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<std::uint8_t> gpu_q_out(nk);
  std::vector<__half> gpu_s_out(ng);
  std::vector<std::uint8_t> gpu_z_out(ng);
  std::vector<__half> gpu_deq_out(nk);
  BARYTE_CUDA_CHECK(cudaMemcpy(gpu_q_out.data(), d_q_out.data(), nk, cudaMemcpyDeviceToHost));
  BARYTE_CUDA_CHECK(
      cudaMemcpy(gpu_s_out.data(), d_s_out.data(), ng * sizeof(__half), cudaMemcpyDeviceToHost));
  BARYTE_CUDA_CHECK(cudaMemcpy(gpu_z_out.data(), d_z_out.data(), ng, cudaMemcpyDeviceToHost));
  BARYTE_CUDA_CHECK(
      cudaMemcpy(gpu_deq_out.data(), d_deq_out.data(), nk * sizeof(__half), cudaMemcpyDeviceToHost));

  ASSERT_EQ(gpu_q_out, h_q);
  ASSERT_EQ(gpu_z_out, h_zeros);
  for (std::size_t i = 0; i < ng; ++i) {
    ASSERT_EQ(f16_to_bits(gpu_s_out[i]), f16_to_bits(h_scales[i]));
  }
  for (std::size_t i = 0; i < nk; ++i) {
    ASSERT_EQ(f16_to_bits(gpu_deq_out[i]), f16_to_bits(cpu_dequant[i]))
        << "Bit mismatch at elem " << i << " for (" << out_features << ", " << in_features
        << ") has_zp=" << has_zero_point;
  }
}

}  // namespace

TEST(W4A16LayoutTest, CpuAndGpuRoundTripSymAndAsymAllShapes) {
  const std::pair<std::int64_t, std::int64_t> shapes[] = {
      {64, 128},
      {256, 512},
      {768, 2048},
      // Non-square & unaligned padding edge cases
      {17, 130},
      {73, 256},
      {128, 192},
  };

  std::uint32_t seed = 100u;
  for (const auto& [n, k] : shapes) {
    verify_cpu_gpu_roundtrip(n, k, /*has_zero_point=*/false, seed++);
    verify_cpu_gpu_roundtrip(n, k, /*has_zero_point=*/true, seed++);
  }
}

TEST(W4A16LayoutTest, ExhaustivePtxDequantAllQAndZeroPointPairs) {
  // 16 rows (one per zp in 0..15) x 128 cols (8 repetitions of q in 0..15)
  // tested across positive, negative, zero, and subnormal FP16 scales.
  constexpr std::int64_t kN = 64;
  constexpr std::int64_t kK = 128;
  const float test_scales[4] = {0.0f, 1.0f, -0.125f, 6.103515625e-5f};

  std::vector<std::uint8_t> h_q(static_cast<std::size_t>(kN * kK));
  std::vector<__half> h_scales(static_cast<std::size_t>(kN));
  std::vector<std::uint8_t> h_zeros(static_cast<std::size_t>(kN));

  for (std::int64_t n = 0; n < kN; ++n) {
    const std::uint8_t zp = static_cast<std::uint8_t>(n % 16);
    h_zeros[static_cast<std::size_t>(n)] = zp;
    h_scales[static_cast<std::size_t>(n)] = __float2half_rn(test_scales[n / 16]);
    for (std::int64_t k = 0; k < kK; ++k) {
      h_q[static_cast<std::size_t>(n * kK + k)] = static_cast<std::uint8_t>(k % 16);
    }
  }

  const W4A16PackedShape shape = compute_w4a16_packed_shape(kN, kK, kW4A16GroupSize);
  std::vector<std::uint32_t> cpu_qw(static_cast<std::size_t>(shape.qweight_words));
  std::vector<__half> cpu_sc(static_cast<std::size_t>(shape.scales_elems));
  std::vector<std::uint32_t> cpu_qz(static_cast<std::size_t>(shape.zeros_words));
  pack_w4a16_cpu(h_q.data(), h_scales.data(), h_zeros.data(), kN, kK, kW4A16GroupSize, true,
                 cpu_qw.data(), cpu_sc.data(), cpu_qz.data());

  std::vector<__half> cpu_deq(static_cast<std::size_t>(kN * kK));
  unpack_w4a16_cpu(cpu_qw.data(), cpu_sc.data(), cpu_qz.data(), kN, kK, kW4A16GroupSize, true,
                   nullptr, nullptr, nullptr, cpu_deq.data());

  DeviceBuffer d_qw(cpu_qw.size() * sizeof(std::uint32_t));
  DeviceBuffer d_sc(cpu_sc.size() * sizeof(__half));
  DeviceBuffer d_qz(cpu_qz.size() * sizeof(std::uint32_t));
  DeviceBuffer d_out(cpu_deq.size() * sizeof(__half));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_qw.data(), cpu_qw.data(), d_qw.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_sc.data(), cpu_sc.data(), d_sc.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_qz.data(), cpu_qz.data(), d_qz.size_bytes(), cudaMemcpyHostToDevice));

  launch_w4a16_dequant_f16(d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                           d_qz.data_as<std::uint32_t>(), d_out.data_as<__half>(), kN, kK,
                           kW4A16GroupSize, true);
  BARYTE_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__half> gpu_deq(cpu_deq.size());
  BARYTE_CUDA_CHECK(cudaMemcpy(gpu_deq.data(), d_out.data(), d_out.size_bytes(), cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < cpu_deq.size(); ++i) {
    ASSERT_EQ(f16_to_bits(gpu_deq[i]), f16_to_bits(cpu_deq[i])) << "Exhaustive mismatch at " << i;
  }
}

TEST(W4A16LayoutTest, WeavingPackedGateUpEqualsPackingInterleavedRows) {
  std::mt19937 rng(910u);
  std::uniform_int_distribution<int> u4(0, 15), bits(0, 0x7bff);
  for (const std::int64_t rows : {8, 24, 64, 136, 256}) {
    for (const std::int64_t cols : {128, 384}) {
      for (const bool asym : {false, true}) {
        const std::int64_t groups = cols / kW4A16GroupSize;
        std::vector<std::uint8_t> q[3], z[3];
        std::vector<__half> s[3];
        for (int m : {0, 1}) {
          for (std::int64_t i = 0; i < rows * cols; ++i)
            q[m].push_back(static_cast<std::uint8_t>(u4(rng)));
          for (std::int64_t i = 0; i < rows * groups; ++i) {
            s[m].push_back(__half_raw{static_cast<unsigned short>(bits(rng))});
            z[m].push_back(static_cast<std::uint8_t>(asym ? u4(rng) : 8));
          }
        }
        q[2].resize(2 * q[0].size());
        s[2].resize(2 * s[0].size());
        z[2].resize(2 * z[0].size());
        interleave_gate_up_rows_cpu(q[0].data(), q[1].data(), q[2].data(), rows, cols);
        interleave_gate_up_rows_cpu(s[0].data(), s[1].data(), s[2].data(), rows, groups);
        interleave_gate_up_rows_cpu(z[0].data(), z[1].data(), z[2].data(), rows, groups);

        std::vector<std::uint32_t> words[4], zeros[4];
        std::vector<__half> scales[4];
        for (int m = 0; m < 4; ++m) {
          const auto shape = compute_w4a16_packed_shape(m < 2 ? rows : 2 * rows, cols, kW4A16GroupSize);
          // The weave must overwrite every word, padding included.
          words[m].assign(static_cast<std::size_t>(shape.qweight_words), 0xdeadbeefu);
          scales[m].assign(static_cast<std::size_t>(shape.scales_elems), __half_raw{0x7e01});
          zeros[m].assign(static_cast<std::size_t>(shape.zeros_words), 0xdeadbeefu);
          if (m < 3)
            pack_w4a16_cpu(q[m].data(), s[m].data(), asym ? z[m].data() : nullptr,
                           m < 2 ? rows : 2 * rows, cols, kW4A16GroupSize, asym, words[m].data(),
                           scales[m].data(), asym ? zeros[m].data() : nullptr);
        }
        interleave_packed_gate_up_cpu(
            {words[0].data(), scales[0].data(), asym ? zeros[0].data() : nullptr},
            {words[1].data(), scales[1].data(), asym ? zeros[1].data() : nullptr}, rows, cols,
            {words[3].data(), scales[3].data(), asym ? zeros[3].data() : nullptr});
        EXPECT_EQ(words[3], words[2]) << rows << "x" << cols << " asym=" << asym;
        EXPECT_EQ(zeros[3], zeros[2]) << rows << "x" << cols << " asym=" << asym;
        EXPECT_EQ(std::memcmp(scales[3].data(), scales[2].data(), scales[2].size() * sizeof(__half)), 0)
            << rows << "x" << cols << " asym=" << asym;
      }
    }
  }
}

TEST(W4A16LayoutTest, InterleavedGateUpRoundTripAndSameWordPairing) {
  constexpr std::int64_t kInter = 128;
  constexpr std::int64_t kHidden = 256;
  constexpr std::int64_t kGroups = kHidden / kW4A16GroupSize;

  std::mt19937 rng(777u);
  std::uniform_int_distribution<int> u4(0, 15);
  std::uniform_real_distribution<float> sc_dist(-1.0f, 1.0f);

  std::vector<std::uint8_t> gate_q(static_cast<std::size_t>(kInter * kHidden));
  std::vector<std::uint8_t> up_q(static_cast<std::size_t>(kInter * kHidden));
  std::vector<__half> gate_s(static_cast<std::size_t>(kInter * kGroups));
  std::vector<__half> up_s(static_cast<std::size_t>(kInter * kGroups));
  std::vector<std::uint8_t> gate_z(static_cast<std::size_t>(kInter * kGroups));
  std::vector<std::uint8_t> up_z(static_cast<std::size_t>(kInter * kGroups));

  for (std::size_t i = 0; i < gate_q.size(); ++i) {
    gate_q[i] = static_cast<std::uint8_t>(u4(rng));
    up_q[i] = static_cast<std::uint8_t>(u4(rng));
  }
  for (std::size_t i = 0; i < gate_s.size(); ++i) {
    gate_s[i] = __float2half_rn(sc_dist(rng));
    up_s[i] = __float2half_rn(sc_dist(rng));
    gate_z[i] = static_cast<std::uint8_t>(u4(rng));
    up_z[i] = static_cast<std::uint8_t>(u4(rng));
  }

  std::vector<std::uint8_t> gu_q(2 * gate_q.size());
  std::vector<__half> gu_s(2 * gate_s.size());
  std::vector<std::uint8_t> gu_z(2 * gate_z.size());
  interleave_gate_up_rows_cpu(gate_q.data(), up_q.data(), gu_q.data(), kInter, kHidden);
  interleave_gate_up_rows_cpu(gate_s.data(), up_s.data(), gu_s.data(), kInter, kGroups);
  interleave_gate_up_rows_cpu(gate_z.data(), up_z.data(), gu_z.data(), kInter, kGroups);

  const W4A16PackedShape shape = compute_w4a16_packed_shape(2 * kInter, kHidden, kW4A16GroupSize);
  std::vector<std::uint32_t> qw(static_cast<std::size_t>(shape.qweight_words));
  std::vector<__half> sc(static_cast<std::size_t>(shape.scales_elems));
  std::vector<std::uint32_t> qz(static_cast<std::size_t>(shape.zeros_words));
  pack_w4a16_cpu(gu_q.data(), gu_s.data(), gu_z.data(), 2 * kInter, kHidden, kW4A16GroupSize, true,
                 qw.data(), sc.data(), qz.data());

  // Verify Phase 3 D3.3 invariant: for lane=0, sub_n=0, tile (0, 0),
  // nibble 0 is gate[0, 0] and nibble 2 is up[0, 0] inside the exact same uint32_t word.
  EXPECT_EQ(unpack_w4a16_nibble(qw[0], 0), gate_q[0]);
  EXPECT_EQ(unpack_w4a16_nibble(qw[0], 2), up_q[0]);

  // GPU unpack -> deinterleave -> exact recovery
  DeviceBuffer d_qw(qw.size() * sizeof(std::uint32_t));
  DeviceBuffer d_sc(sc.size() * sizeof(__half));
  DeviceBuffer d_qz(qz.size() * sizeof(std::uint32_t));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_qw.data(), qw.data(), d_qw.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_sc.data(), sc.data(), d_sc.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_qz.data(), qz.data(), d_qz.size_bytes(), cudaMemcpyHostToDevice));

  DeviceBuffer d_q_out(gu_q.size());
  DeviceBuffer d_s_out(gu_s.size() * sizeof(__half));
  DeviceBuffer d_z_out(gu_z.size());
  launch_w4a16_unpack_raw(d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                          d_qz.data_as<std::uint32_t>(), d_q_out.data_as<std::uint8_t>(),
                          d_s_out.data_as<__half>(), d_z_out.data_as<std::uint8_t>(), 2 * kInter,
                          kHidden, kW4A16GroupSize, true);
  BARYTE_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<std::uint8_t> unp_gu_q(gu_q.size());
  std::vector<__half> unp_gu_s(gu_s.size());
  std::vector<std::uint8_t> unp_gu_z(gu_z.size());
  BARYTE_CUDA_CHECK(
      cudaMemcpy(unp_gu_q.data(), d_q_out.data(), d_q_out.size_bytes(), cudaMemcpyDeviceToHost));
  BARYTE_CUDA_CHECK(
      cudaMemcpy(unp_gu_s.data(), d_s_out.data(), d_s_out.size_bytes(), cudaMemcpyDeviceToHost));
  BARYTE_CUDA_CHECK(
      cudaMemcpy(unp_gu_z.data(), d_z_out.data(), d_z_out.size_bytes(), cudaMemcpyDeviceToHost));

  std::vector<std::uint8_t> rec_g_q(gate_q.size()), rec_u_q(up_q.size());
  std::vector<__half> rec_g_s(gate_s.size()), rec_u_s(up_s.size());
  std::vector<std::uint8_t> rec_g_z(gate_z.size()), rec_u_z(up_z.size());
  deinterleave_gate_up_rows_cpu(unp_gu_q.data(), rec_g_q.data(), rec_u_q.data(), kInter, kHidden);
  deinterleave_gate_up_rows_cpu(unp_gu_s.data(), rec_g_s.data(), rec_u_s.data(), kInter, kGroups);
  deinterleave_gate_up_rows_cpu(unp_gu_z.data(), rec_g_z.data(), rec_u_z.data(), kInter, kGroups);

  ASSERT_EQ(rec_g_q, gate_q);
  ASSERT_EQ(rec_u_q, up_q);
  ASSERT_EQ(rec_g_z, gate_z);
  ASSERT_EQ(rec_u_z, up_z);
  for (std::size_t i = 0; i < gate_s.size(); ++i) {
    ASSERT_EQ(f16_to_bits(rec_g_s[i]), f16_to_bits(gate_s[i]));
    ASSERT_EQ(f16_to_bits(rec_u_s[i]), f16_to_bits(up_s[i]));
  }
}

TEST(W4A16LoaderTest, StrictQuantConfigParsingAndRejection) {
  const std::string valid_asym = R"({
    "format": "baryte_w4a16_v1",
    "quant_method": "w4a16_asym",
    "source_format": "awq",
    "bits": 4,
    "group_size": 128,
    "has_zero_point": true,
    "desc_act": false,
    "tile_k": 16,
    "tile_n": 64,
    "fused_qkv": true,
    "stacked_experts": true,
    "interleaved_gate_up": true,
    "gate_up_interleave_block": 8,
    "fp16_modules": ["embed_tokens", "lm_head", "router"]
  })";
  const auto cfg = W4A16QuantConfig::from_json_string(valid_asym);
  EXPECT_EQ(cfg.weight_format, WeightFormat::W4A16_ASYM);
  EXPECT_TRUE(cfg.has_zero_point);
  EXPECT_TRUE(cfg.interleaved_gate_up);
  EXPECT_TRUE(cfg.is_module_fp16("model.layers.0.mlp.gate"));

  // Reject desc_act = true
  EXPECT_THROW((void)W4A16QuantConfig::from_json_string(R"({
    "format":"baryte_w4a16_v1","quant_method":"w4a16_sym","bits":4,"group_size":128,
    "has_zero_point":false,"desc_act":true,"tile_k":16,"tile_n":64
  })"),
               std::runtime_error);

  // Reject invalid group_size
  EXPECT_THROW((void)W4A16QuantConfig::from_json_string(R"({
    "format":"baryte_w4a16_v1","quant_method":"w4a16_sym","bits":4,"group_size":64,
    "has_zero_point":false,"desc_act":false,"tile_k":16,"tile_n":64
  })"),
               std::runtime_error);

  // Reject invalid bits
  EXPECT_THROW((void)W4A16QuantConfig::from_json_string(R"({
    "format":"baryte_w4a16_v1","quant_method":"w4a16_sym","bits":8,"group_size":128,
    "has_zero_point":false,"desc_act":false,"tile_k":16,"tile_n":64
  })"),
               std::runtime_error);

  // Reject inconsistent quant_method vs has_zero_point
  EXPECT_THROW((void)W4A16QuantConfig::from_json_string(R"({
    "format":"baryte_w4a16_v1","quant_method":"w4a16_sym","bits":4,"group_size":128,
    "has_zero_point":true,"desc_act":false,"tile_k":16,"tile_n":64
  })"),
               std::runtime_error);

  // Reject unsupported format
  EXPECT_THROW((void)W4A16QuantConfig::from_json_string(R"({
    "format":"marlin_v0","quant_method":"w4a16_sym","bits":4,"group_size":128,
    "has_zero_point":false,"desc_act":false,"tile_k":16,"tile_n":64
  })"),
               std::runtime_error);

  // Reject invalid interleave block
  EXPECT_THROW((void)W4A16QuantConfig::from_json_string(R"({
    "format":"baryte_w4a16_v1","quant_method":"w4a16_asym","bits":4,"group_size":128,
    "has_zero_point":true,"desc_act":false,"tile_k":16,"tile_n":64,
    "interleaved_gate_up":true,"gate_up_interleave_block":16
  })"),
               std::runtime_error);
}

TEST(W4A16LoaderTest, LoadLinearAndLayerWeightsAndRejectCorruptTensors) {
  TempDirGuard tmp("baryte_w4a16_loader");

  // Tiny 2-layer config: layer 0 = MoE (interleaved), layer 1 = Dense MLP (`mlp_only_layers: [1]`)
  const std::string model_cfg_json = R"({
    "model_type": "olmoe",
    "vocab_size": 128,
    "hidden_size": 128,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "mlp_only_layers": [1],
    "norm_topk_prob": false,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 64,
    "tie_word_embeddings": false
  })";
  const ModelConfig cfg = ModelConfig::from_json_string(model_cfg_json);

  const std::string quant_json = R"({
    "format": "baryte_w4a16_v1",
    "quant_method": "w4a16_asym",
    "source_format": "awq",
    "bits": 4,
    "group_size": 128,
    "has_zero_point": true,
    "desc_act": false,
    "tile_k": 16,
    "tile_n": 64,
    "fused_qkv": true,
    "stacked_experts": true,
    "interleaved_gate_up": true,
    "gate_up_interleave_block": 8,
    "fp16_modules": ["embed_tokens", "lm_head", "router"]
  })";
  const W4A16QuantConfig qcfg = W4A16QuantConfig::from_json_string(quant_json);

  auto make_packed_linear_blobs = [](const std::string& prefix, std::int64_t n, std::int64_t k,
                                     std::uint32_t seed, std::vector<TensorBlob>& blobs,
                                     std::vector<__half>* out_ref_deq = nullptr) {
    const W4A16PackedShape s = compute_w4a16_packed_shape(n, k, kW4A16GroupSize);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> u4(0, 15);
    std::vector<std::uint8_t> q(static_cast<std::size_t>(n * k));
    std::vector<__half> sc_in(static_cast<std::size_t>(n * s.num_groups));
    std::vector<std::uint8_t> z_in(static_cast<std::size_t>(n * s.num_groups));
    for (auto& v : q) v = static_cast<std::uint8_t>(u4(rng));
    for (std::size_t i = 0; i < sc_in.size(); ++i) {
      sc_in[i] = __float2half_rn(0.05f * static_cast<float>((i % 7) + 1));
      z_in[i] = static_cast<std::uint8_t>(u4(rng));
    }
    std::vector<std::uint32_t> qw(static_cast<std::size_t>(s.qweight_words));
    std::vector<__half> sc(static_cast<std::size_t>(s.scales_elems));
    std::vector<std::uint32_t> qz(static_cast<std::size_t>(s.zeros_words));
    pack_w4a16_cpu(q.data(), sc_in.data(), z_in.data(), n, k, kW4A16GroupSize, true, qw.data(),
                   sc.data(), qz.data());
    if (out_ref_deq != nullptr) {
      out_ref_deq->resize(static_cast<std::size_t>(n * k));
      unpack_w4a16_cpu(qw.data(), sc.data(), qz.data(), n, k, kW4A16GroupSize, true, nullptr,
                       nullptr, nullptr, out_ref_deq->data());
    }
    blobs.push_back(make_blob(prefix + ".qweight", "I32",
                              {s.num_n_tiles, s.num_k_tiles, kW4A16WordsPerTile}, qw));
    blobs.push_back(make_blob(prefix + ".scales", "F16",
                              {s.num_n_tiles, s.num_groups, kW4A16ScalesPerTile}, sc));
    blobs.push_back(make_blob(prefix + ".qzeros", "I32",
                              {s.num_n_tiles, s.num_groups, kW4A16ZeroWordsPerTile}, qz));
  };

  auto make_packed_experts_blobs = [](const std::string& prefix, int e, std::int64_t n,
                                      std::int64_t k, std::vector<TensorBlob>& blobs) {
    const W4A16PackedShape s = compute_w4a16_packed_shape(n, k, kW4A16GroupSize);
    std::vector<std::uint32_t> qw(static_cast<std::size_t>(e) * static_cast<std::size_t>(s.qweight_words),
                                  0x12345678u);
    std::vector<__half> sc(static_cast<std::size_t>(e) * static_cast<std::size_t>(s.scales_elems),
                           __float2half_rn(0.25f));
    std::vector<std::uint32_t> qz(static_cast<std::size_t>(e) * static_cast<std::size_t>(s.zeros_words),
                                  0x76543210u);
    blobs.push_back(make_blob(prefix + ".qweight", "I32",
                              {e, s.num_n_tiles, s.num_k_tiles, kW4A16WordsPerTile}, qw));
    blobs.push_back(make_blob(prefix + ".scales", "F16",
                              {e, s.num_n_tiles, s.num_groups, kW4A16ScalesPerTile}, sc));
    blobs.push_back(make_blob(prefix + ".qzeros", "I32",
                              {e, s.num_n_tiles, s.num_groups, kW4A16ZeroWordsPerTile}, qz));
  };

  std::vector<TensorBlob> blobs;
  const std::vector<__half> ones_128(128, __float2half_rn(1.0f));
  const std::vector<__half> router_w(4 * 128, __float2half_rn(0.1f));
  blobs.push_back(make_blob("model.layers.0.input_layernorm.weight", "F16", {128}, ones_128));
  blobs.push_back(
      make_blob("model.layers.0.post_attention_layernorm.weight", "F16", {128}, ones_128));
  blobs.push_back(make_blob("model.layers.0.self_attn.q_norm.weight", "F16", {128}, ones_128));
  blobs.push_back(make_blob("model.layers.0.self_attn.k_norm.weight", "F16", {128}, ones_128));
  blobs.push_back(make_blob("model.layers.0.mlp.gate.weight", "F16", {4, 128}, router_w));

  std::vector<__half> o_ref_deq;
  make_packed_linear_blobs("model.layers.0.self_attn.qkv_proj", 384, 128, 1u, blobs);
  make_packed_linear_blobs("model.layers.0.self_attn.o_proj", 128, 128, 2u, blobs, &o_ref_deq);
  make_packed_experts_blobs("model.layers.0.mlp.experts.gate_up_proj", 4, 256, 128, blobs);
  make_packed_experts_blobs("model.layers.0.mlp.experts.down_proj", 4, 128, 128, blobs);

  // Layer 1 (dense MLP + mixed-precision FP16 o_proj)
  const std::vector<__half> fp16_o_w(128 * 128, __float2half_rn(0.05f));
  blobs.push_back(make_blob("model.layers.1.input_layernorm.weight", "F16", {128}, ones_128));
  blobs.push_back(
      make_blob("model.layers.1.post_attention_layernorm.weight", "F16", {128}, ones_128));
  blobs.push_back(make_blob("model.layers.1.self_attn.q_norm.weight", "F16", {128}, ones_128));
  blobs.push_back(make_blob("model.layers.1.self_attn.k_norm.weight", "F16", {128}, ones_128));
  make_packed_linear_blobs("model.layers.1.self_attn.qkv_proj", 384, 128, 3u, blobs);
  blobs.push_back(make_blob("model.layers.1.self_attn.o_proj.weight", "F16", {128, 128}, fp16_o_w));
  make_packed_linear_blobs("model.layers.1.mlp.gate_proj", 128, 128, 4u, blobs);
  make_packed_linear_blobs("model.layers.1.mlp.up_proj", 128, 128, 5u, blobs);
  make_packed_linear_blobs("model.layers.1.mlp.down_proj", 128, 128, 6u, blobs);

  const auto sf_path = tmp.path() / "model.safetensors";
  write_safetensors_file(sf_path, blobs, kW4A16FormatName, "w4a16_asym");
  write_text_file(tmp.path() / "config.json", model_cfg_json);
  write_text_file(tmp.path() / "baryte_quant.json", quant_json);

  EXPECT_TRUE(W4A16QuantConfig::is_w4a16_checkpoint_dir(tmp.path()));
  const auto reg = SafetensorsRegistry::open_dir(tmp.path());
  const W4A16LayerWeights lw = load_w4a16_layer_weights(cfg, qcfg, 0, reg);

  EXPECT_TRUE(lw.is_moe);
  EXPECT_EQ(lw.attention.qkv_proj.format(), WeightFormat::W4A16_ASYM);
  EXPECT_EQ(lw.attention.o_proj.format(), WeightFormat::W4A16_ASYM);
  EXPECT_EQ(lw.moe.router.format(), WeightFormat::FP16);
  EXPECT_TRUE(lw.moe.has_fused_gate_up());
  EXPECT_TRUE(lw.moe.gate_up_interleaved);
  EXPECT_EQ(lw.moe.gate_up_proj.format, WeightFormat::W4A16_ASYM);
  EXPECT_EQ(lw.moe.gate_up_proj.out_features, 256);
  EXPECT_EQ(lw.moe.down_proj.format, WeightFormat::W4A16_ASYM);

  const W4A16LayerWeights lw1 = load_w4a16_layer_weights(cfg, qcfg, 1, reg);
  EXPECT_FALSE(lw1.is_moe);
  EXPECT_EQ(lw1.attention.qkv_proj.format(), WeightFormat::W4A16_ASYM);
  EXPECT_EQ(lw1.attention.o_proj.format(), WeightFormat::FP16);
  EXPECT_EQ(lw1.dense_mlp.gate_proj.format(), WeightFormat::W4A16_ASYM);
  EXPECT_EQ(lw1.dense_mlp.up_proj.format(), WeightFormat::W4A16_ASYM);
  EXPECT_EQ(lw1.dense_mlp.down_proj.format(), WeightFormat::W4A16_ASYM);

  // Run GPU PTX dequant directly on the loaded DeviceBuffers for o_proj and verify 0 bit diffs!
  const LinearWeightView ov = lw.attention.o_proj.view();
  DeviceBuffer d_deq(static_cast<std::size_t>(128 * 128) * sizeof(__half));
  launch_w4a16_dequant_f16(static_cast<const std::uint32_t*>(ov.weight), ov.scales,
                           static_cast<const std::uint32_t*>(ov.zeros), d_deq.data_as<__half>(),
                           ov.out_features, ov.in_features, ov.group_size,
                           ov.format == WeightFormat::W4A16_ASYM);
  BARYTE_CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__half> gpu_o_deq(128 * 128);
  BARYTE_CUDA_CHECK(
      cudaMemcpy(gpu_o_deq.data(), d_deq.data(), d_deq.size_bytes(), cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < o_ref_deq.size(); ++i) {
    ASSERT_EQ(f16_to_bits(gpu_o_deq[i]), f16_to_bits(o_ref_deq[i]));
  }

  // Rejection 1: symmetric config must fail loudly when .qzeros is present.
  W4A16QuantConfig sym_cfg = qcfg;
  sym_cfg.weight_format = WeightFormat::W4A16_SYM;
  sym_cfg.has_zero_point = false;
  EXPECT_THROW((void)load_w4a16_linear(reg, sym_cfg, "model.layers.0.self_attn.o_proj", 128, 128),
               std::runtime_error);

  // Rejection 2: asymmetric config must fail loudly when .qzeros is missing.
  std::vector<TensorBlob> missing_z_blobs;
  for (const auto& b : blobs) {
    if (b.name != "model.layers.0.self_attn.o_proj.qzeros") {
      missing_z_blobs.push_back(b);
    }
  }
  const auto missing_z_path = tmp.path() / "missing_z.safetensors";
  write_safetensors_file(missing_z_path, missing_z_blobs, kW4A16FormatName, "w4a16_asym");
  const auto reg_missing_z = SafetensorsRegistry::open_file(missing_z_path);
  EXPECT_THROW(
      (void)load_w4a16_linear(reg_missing_z, qcfg, "model.layers.0.self_attn.o_proj", 128, 128),
      std::runtime_error);

  // Rejection 3: wrong expected dimensions fail loudly.
  EXPECT_THROW((void)load_w4a16_linear(reg, qcfg, "model.layers.0.self_attn.o_proj", 256, 128),
               std::runtime_error);

  // Rejection 4: mismatched safetensors __metadata__.baryte_format fails loudly.
  const auto bad_meta_path = tmp.path() / "bad_meta.safetensors";
  write_safetensors_file(bad_meta_path, blobs, "other_format_v9", "w4a16_asym");
  const auto reg_bad_meta = SafetensorsRegistry::open_file(bad_meta_path);
  EXPECT_THROW((void)load_w4a16_layer_weights(cfg, qcfg, 0, reg_bad_meta), std::runtime_error);
}

TEST(W4A16LoaderTest, ExternalCheckpointDirIfConfigured) {
  const auto dir_opt = get_env_var("BARYTE_TEST_W4A16_DIR");
  if (!dir_opt.has_value()) {
    SUCCEED();
    return;
  }

  const std::filesystem::path dir(*dir_opt);
  const ModelConfig cfg = ModelConfig::from_file(dir);
  const W4A16QuantConfig qcfg = W4A16QuantConfig::from_file(dir);
  const SafetensorsRegistry reg = SafetensorsRegistry::open_dir(dir);
  validate_w4a16_registry_metadata(reg, qcfg);

  for (int l = 0; l < cfg.num_hidden_layers; ++l) {
    const W4A16LayerWeights lw = load_w4a16_layer_weights(cfg, qcfg, l, reg);
    EXPECT_GT(lw.weight_bytes(), 0u);
    if (lw.attention.o_proj.format() != WeightFormat::FP16) {
      const LinearWeightView ov = lw.attention.o_proj.view();
      DeviceBuffer d_deq(static_cast<std::size_t>(ov.out_features * ov.in_features) * sizeof(__half));
      launch_w4a16_dequant_f16(static_cast<const std::uint32_t*>(ov.weight), ov.scales,
                               static_cast<const std::uint32_t*>(ov.zeros), d_deq.data_as<__half>(),
                               ov.out_features, ov.in_features, ov.group_size,
                               ov.format == WeightFormat::W4A16_ASYM);
      BARYTE_CUDA_CHECK(cudaDeviceSynchronize());
    }
  }
}

namespace {

void verify_w4a16_gemv_case(std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                            bool has_zero_point, bool with_bias, W4A16GemvVariant variant,
                            std::uint32_t seed) {
  const W4A16PackedShape shape =
      compute_w4a16_packed_shape(out_features, in_features, kW4A16GroupSize);

  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> u4_dist(0, 15);
  std::uniform_real_distribution<float> x_dist(-0.75f, 0.75f);
  std::uniform_real_distribution<float> scale_dist(0.01f, 0.25f);
  std::uniform_real_distribution<float> bias_dist(-0.5f, 0.5f);

  const std::size_t nk = static_cast<std::size_t>(out_features * in_features);
  const std::size_t ng = static_cast<std::size_t>(out_features * shape.num_groups);
  const std::size_t mk = static_cast<std::size_t>(m * in_features);
  const std::size_t mn = static_cast<std::size_t>(m * out_features);

  std::vector<std::uint8_t> h_q(nk);
  std::vector<__half> h_scales_ng(ng);
  std::vector<std::uint8_t> h_zeros_ng(ng, static_cast<std::uint8_t>(kW4A16SymZeroPoint));
  for (std::size_t i = 0; i < nk; ++i) {
    h_q[i] = static_cast<std::uint8_t>(u4_dist(rng));
  }
  for (std::size_t i = 0; i < ng; ++i) {
    // Include negative scales as well to verify sign preservation across all variants.
    const float sc = ((i & 3u) == 0u ? -1.0f : 1.0f) * scale_dist(rng);
    h_scales_ng[i] = __float2half_rn(sc);
    if (has_zero_point) {
      h_zeros_ng[i] = static_cast<std::uint8_t>(u4_dist(rng));
    }
  }

  std::vector<std::uint32_t> h_qw(static_cast<std::size_t>(shape.qweight_words), 0u);
  std::vector<__half> h_sc(static_cast<std::size_t>(shape.scales_elems));
  std::vector<std::uint32_t> h_qz(
      has_zero_point ? static_cast<std::size_t>(shape.zeros_words) : 0u, 0u);
  pack_w4a16_cpu(h_q.data(), h_scales_ng.data(), has_zero_point ? h_zeros_ng.data() : nullptr,
                 out_features, in_features, kW4A16GroupSize, has_zero_point, h_qw.data(),
                 h_sc.data(), has_zero_point ? h_qz.data() : nullptr);

  std::vector<__half> h_w_deq(nk);
  unpack_w4a16_cpu(h_qw.data(), h_sc.data(), has_zero_point ? h_qz.data() : nullptr, out_features,
                   in_features, kW4A16GroupSize, has_zero_point, nullptr, nullptr, nullptr,
                   h_w_deq.data());

  std::vector<__half> h_x(mk);
  for (std::size_t i = 0; i < mk; ++i) {
    h_x[i] = __float2half_rn(x_dist(rng));
  }
  std::vector<__half> h_bias(with_bias ? static_cast<std::size_t>(out_features) : 0u);
  for (std::size_t i = 0; i < h_bias.size(); ++i) {
    h_bias[i] = __float2half_rn(bias_dist(rng));
  }

  // Exact FP64 reference against dequantized FP16 weight.
  std::vector<__half> h_ref(mn);
  for (std::int64_t row = 0; row < m; ++row) {
    for (std::int64_t col = 0; col < out_features; ++col) {
      double acc = with_bias ? static_cast<double>(__half2float(h_bias[static_cast<std::size_t>(col)]))
                             : 0.0;
      const std::size_t x_off = static_cast<std::size_t>(row * in_features);
      const std::size_t w_off = static_cast<std::size_t>(col * in_features);
      for (std::int64_t k = 0; k < in_features; ++k) {
        acc += static_cast<double>(__half2float(h_x[x_off + static_cast<std::size_t>(k)])) *
               static_cast<double>(__half2float(h_w_deq[w_off + static_cast<std::size_t>(k)]));
      }
      h_ref[static_cast<std::size_t>(row * out_features + col)] =
          __float2half_rn(static_cast<float>(acc));
    }
  }

  DeviceBuffer d_x(mk * sizeof(__half));
  DeviceBuffer d_qw(h_qw.size() * sizeof(std::uint32_t));
  DeviceBuffer d_sc(h_sc.size() * sizeof(__half));
  DeviceBuffer d_qz(has_zero_point ? h_qz.size() * sizeof(std::uint32_t) : 0u);
  DeviceBuffer d_bias(with_bias ? h_bias.size() * sizeof(__half) : 0u);
  DeviceBuffer d_out(mn * sizeof(__half));

  BARYTE_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_qw.data(), h_qw.data(), d_qw.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_sc.data(), h_sc.data(), d_sc.size_bytes(), cudaMemcpyHostToDevice));
  if (has_zero_point) {
    BARYTE_CUDA_CHECK(cudaMemcpy(d_qz.data(), h_qz.data(), d_qz.size_bytes(), cudaMemcpyHostToDevice));
  }
  if (with_bias) {
    BARYTE_CUDA_CHECK(
        cudaMemcpy(d_bias.data(), h_bias.data(), d_bias.size_bytes(), cudaMemcpyHostToDevice));
  }

  launch_w4a16_gemv_variant(
      d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
      has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr,
      with_bias ? d_bias.data_as<__half>() : nullptr, d_out.data_as<__half>(), m, out_features,
      in_features, kW4A16GroupSize, has_zero_point, variant);
  BARYTE_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__half> h_out(mn);
  BARYTE_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), d_out.size_bytes(), cudaMemcpyDeviceToHost));

  // Scale-aware per-token parity gate with the W4A16 tolerances.
  double dot = 0.0, na = 0.0, nr = 0.0;
  double max_token_rel_rmse = 0.0;
  std::size_t elem_violations = 0;
  for (std::int64_t row = 0; row < m; ++row) {
    double sq_err = 0.0, sq_ref = 0.0;
    for (std::int64_t col = 0; col < out_features; ++col) {
      const std::size_t idx = static_cast<std::size_t>(row * out_features + col);
      const double a = static_cast<double>(__half2float(h_out[idx]));
      const double r = static_cast<double>(__half2float(h_ref[idx]));
      ASSERT_TRUE(std::isfinite(a)) << "Non-finite output at (" << row << ", " << col << ")";
      const double d = a - r;
      sq_err += d * d;
      sq_ref += r * r;
      dot += a * r;
      na += a * a;
      nr += r * r;
    }
    const double rmse_t = std::sqrt(sq_err / static_cast<double>(out_features));
    const double rms_t = std::sqrt(sq_ref / static_cast<double>(out_features));
    max_token_rel_rmse = (std::max)(max_token_rel_rmse, rmse_t / (std::max)(rms_t, 1e-6));
    for (std::int64_t col = 0; col < out_features; ++col) {
      const std::size_t idx = static_cast<std::size_t>(row * out_features + col);
      const double a = static_cast<double>(__half2float(h_out[idx]));
      const double r = static_cast<double>(__half2float(h_ref[idx]));
      const double bound = 2e-3 + 5e-3 * (std::max)(std::abs(r), rms_t);
      if (std::abs(a - r) > bound) {
        ++elem_violations;
      }
    }
  }
  const double denom = std::sqrt(na) * std::sqrt(nr);
  const double cosine_sim = (denom > 0.0) ? (dot / denom) : 1.0;

  EXPECT_LE(max_token_rel_rmse, 3e-3)
      << "variant=" << w4a16_gemv_variant_name(variant) << " M=" << m << " N=" << out_features
      << " K=" << in_features << " asym=" << has_zero_point << " bias=" << with_bias;
  EXPECT_EQ(elem_violations, 0u)
      << "variant=" << w4a16_gemv_variant_name(variant) << " M=" << m << " N=" << out_features
      << " K=" << in_features << " asym=" << has_zero_point << " bias=" << with_bias;
  EXPECT_GE(cosine_sim, 0.9998)
      << "variant=" << w4a16_gemv_variant_name(variant) << " M=" << m << " N=" << out_features
      << " K=" << in_features << " asym=" << has_zero_point << " bias=" << with_bias;
}

}  // namespace

TEST(W4A16GemvTest, AllVariantsParityAcrossMAndDispatchRegimes) {
  const W4A16GemvVariant variants[] = {
      W4A16GemvVariant::kV0Scalar,
      W4A16GemvVariant::kV1VecPtx,
      W4A16GemvVariant::kV2CoopK,
      W4A16GemvVariant::kV3WarpSpec,
  };
  // Covers every v3 sub-N-tile dispatch regime (num_n_tiles <= 20 w/ small & large K,
  // 21..48 w/ small & large K, > 48) plus odd/unaligned padded K & N edge cases.
  const std::pair<std::int64_t, std::int64_t> shapes[] = {
      {64, 128},     // num_n_tiles=1,  num_groups=1  (kGids=1, kWarps=2)
      {768, 1024},   // num_n_tiles=12, num_groups=8  (kGids=1, kWarps=4)
      {2048, 768},   // num_n_tiles=32, num_groups=6  (kGids=2, kWarps=2)
      {2048, 1024},  // num_n_tiles=32, num_groups=8  (kGids=2, kWarps=4)
      {4096, 256},   // num_n_tiles=64, num_groups=2  (kGids=8, kWarps=4)
      {17, 130},     // unaligned N & K (even K, K % 128 != 0)
      {65, 131},     // odd N & odd K (tests misaligned row stride for M > 1)
      {73, 192},     // K % 16 == 0 && K % 128 != 0
  };

  std::uint32_t seed = 500u;
  for (const W4A16GemvVariant v : variants) {
    for (const auto& [n, k] : shapes) {
      verify_w4a16_gemv_case(1, n, k, false, false, v, seed++);
      verify_w4a16_gemv_case(4, n, k, true, true, v, seed++);
    }
  }

  // Exhaustive M in 1..8 check for production kAuto/v3 across sym/asym & aligned/unaligned.
  for (std::int64_t m = 1; m <= 8; ++m) {
    verify_w4a16_gemv_case(m, 768, 1024, false, true, W4A16GemvVariant::kAuto, seed++);
    verify_w4a16_gemv_case(m, 2048, 1024, true, false, W4A16GemvVariant::kAuto, seed++);
    verify_w4a16_gemv_case(m, 4096, 256, true, true, W4A16GemvVariant::kAuto, seed++);
    verify_w4a16_gemv_case(m, 65, 131, true, true, W4A16GemvVariant::kAuto, seed++);
  }
}

TEST(W4A16GemvTest, EmptyBatchMultiChunkDeterminismNanPropagationAndValidation) {
  // Multi-chunk M = 13 (8 + 5) matches exact FP64 reference.
  verify_w4a16_gemv_case(13, 256, 256, true, true, W4A16GemvVariant::kAuto, 9001u);

  constexpr std::int64_t kN = 128;
  constexpr std::int64_t kK = 256;
  const W4A16PackedShape shape = compute_w4a16_packed_shape(kN, kK, kW4A16GroupSize);

  std::vector<std::uint32_t> h_qw(static_cast<std::size_t>(shape.qweight_words), 0x87654321u);
  std::vector<__half> h_sc(static_cast<std::size_t>(shape.scales_elems), __float2half_rn(0.05f));
  std::vector<std::uint32_t> h_qz(static_cast<std::size_t>(shape.zeros_words), 0x76543210u);

  DeviceBuffer d_qw(h_qw.size() * sizeof(std::uint32_t));
  DeviceBuffer d_sc(h_sc.size() * sizeof(__half));
  DeviceBuffer d_qz(h_qz.size() * sizeof(std::uint32_t));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_qw.data(), h_qw.data(), d_qw.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_sc.data(), h_sc.data(), d_sc.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_qz.data(), h_qz.data(), d_qz.size_bytes(), cudaMemcpyHostToDevice));

  // m == 0 is a clean no-op even with nullptr x and out.
  EXPECT_NO_THROW(launch_w4a16_gemv(nullptr, d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                                    d_qz.data_as<std::uint32_t>(), nullptr, nullptr, 0, kN, kK,
                                    kW4A16GroupSize, true));

  // Determinism + NaN propagation (row 1 has NaN, rows 0 and 2 stay finite & exact).
  constexpr std::int64_t kM = 3;
  std::vector<__half> h_x(static_cast<std::size_t>(kM * kK), __float2half_rn(0.25f));
  DeviceBuffer d_x(h_x.size() * sizeof(__half));
  DeviceBuffer d_out1(static_cast<std::size_t>(kM * kN) * sizeof(__half));
  DeviceBuffer d_out2(static_cast<std::size_t>(kM * kN) * sizeof(__half));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size_bytes(), cudaMemcpyHostToDevice));

  launch_w4a16_gemv(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                    d_qz.data_as<std::uint32_t>(), nullptr, d_out1.data_as<__half>(), kM, kN, kK,
                    kW4A16GroupSize, true);
  launch_w4a16_gemv(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                    d_qz.data_as<std::uint32_t>(), nullptr, d_out2.data_as<__half>(), kM, kN, kK,
                    kW4A16GroupSize, true);
  BARYTE_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__half> h_o1(static_cast<std::size_t>(kM * kN));
  std::vector<__half> h_o2(static_cast<std::size_t>(kM * kN));
  BARYTE_CUDA_CHECK(cudaMemcpy(h_o1.data(), d_out1.data(), d_out1.size_bytes(), cudaMemcpyDeviceToHost));
  BARYTE_CUDA_CHECK(cudaMemcpy(h_o2.data(), d_out2.data(), d_out2.size_bytes(), cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < h_o1.size(); ++i) {
    ASSERT_EQ(f16_to_bits(h_o1[i]), f16_to_bits(h_o2[i])) << "Determinism mismatch at " << i;
  }

  // Inject NaN into row 1 of x; row 1 output must be NaN while rows 0 and 2 remain bitwise identical.
  const std::uint16_t nan_bits = 0x7E00u;
  __half h_nan{};
  std::memcpy(&h_nan, &nan_bits, sizeof(h_nan));
  h_x[static_cast<std::size_t>(1 * kK + 37)] = h_nan;
  BARYTE_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size_bytes(), cudaMemcpyHostToDevice));
  launch_w4a16_gemv(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                    d_qz.data_as<std::uint32_t>(), nullptr, d_out2.data_as<__half>(), kM, kN, kK,
                    kW4A16GroupSize, true);
  BARYTE_CUDA_CHECK(cudaDeviceSynchronize());
  BARYTE_CUDA_CHECK(cudaMemcpy(h_o2.data(), d_out2.data(), d_out2.size_bytes(), cudaMemcpyDeviceToHost));
  for (std::int64_t col = 0; col < kN; ++col) {
    EXPECT_EQ(f16_to_bits(h_o2[static_cast<std::size_t>(col)]),
              f16_to_bits(h_o1[static_cast<std::size_t>(col)]));
    EXPECT_TRUE(std::isnan(__half2float(h_o2[static_cast<std::size_t>(kN + col)])));
    EXPECT_EQ(f16_to_bits(h_o2[static_cast<std::size_t>(2 * kN + col)]),
              f16_to_bits(h_o1[static_cast<std::size_t>(2 * kN + col)]));
  }

  // Reject in-place aliasing (out == x), negative m, invalid group_size, and missing zeros.
  EXPECT_THROW(launch_w4a16_gemv(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                                 d_sc.data_as<__half>(), nullptr, nullptr, d_x.data_as<__half>(),
                                 1, kN, kK, kW4A16GroupSize, false),
               std::runtime_error);
  EXPECT_THROW(launch_w4a16_gemv(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                                 d_sc.data_as<__half>(), nullptr, nullptr, d_out1.data_as<__half>(),
                                 -1, kN, kK, kW4A16GroupSize, false),
               std::runtime_error);
  EXPECT_THROW(launch_w4a16_gemv(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                                 d_sc.data_as<__half>(), nullptr, nullptr, d_out1.data_as<__half>(),
                                 1, kN, kK, 64, false),
               std::runtime_error);
  EXPECT_THROW(launch_w4a16_gemv(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                                 d_sc.data_as<__half>(), nullptr, nullptr, d_out1.data_as<__half>(),
                                 1, kN, kK, kW4A16GroupSize, true),
               std::runtime_error);
}

namespace {

void verify_w4a16_gemm_case(std::int64_t m, std::int64_t out_features, std::int64_t in_features,
                            bool has_zero_point, bool with_bias, W4A16GemmVariant variant,
                            int split_k_override, bool use_linear_dispatcher, std::uint32_t seed) {
  const W4A16PackedShape shape =
      compute_w4a16_packed_shape(out_features, in_features, kW4A16GroupSize);

  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> u4_dist(0, 15);
  std::uniform_real_distribution<float> x_dist(-0.65f, 0.65f);
  std::uniform_real_distribution<float> scale_dist(0.01f, 0.20f);
  std::uniform_real_distribution<float> bias_dist(-0.4f, 0.4f);

  const std::size_t nk = static_cast<std::size_t>(out_features * in_features);
  const std::size_t ng = static_cast<std::size_t>(out_features * shape.num_groups);
  const std::size_t mk = static_cast<std::size_t>(m * in_features);
  const std::size_t mn = static_cast<std::size_t>(m * out_features);

  std::vector<std::uint8_t> h_q(nk);
  std::vector<__half> h_scales_ng(ng);
  std::vector<std::uint8_t> h_zeros_ng(ng, static_cast<std::uint8_t>(kW4A16SymZeroPoint));
  for (std::size_t i = 0; i < nk; ++i) {
    h_q[i] = static_cast<std::uint8_t>(u4_dist(rng));
  }
  for (std::size_t i = 0; i < ng; ++i) {
    const float sc = ((i & 3u) == 0u ? -1.0f : 1.0f) * scale_dist(rng);
    h_scales_ng[i] = __float2half_rn(sc);
    if (has_zero_point) {
      h_zeros_ng[i] = static_cast<std::uint8_t>(u4_dist(rng));
    }
  }

  std::vector<std::uint32_t> h_qw(static_cast<std::size_t>(shape.qweight_words), 0u);
  std::vector<__half> h_sc(static_cast<std::size_t>(shape.scales_elems));
  std::vector<std::uint32_t> h_qz(
      has_zero_point ? static_cast<std::size_t>(shape.zeros_words) : 0u, 0u);
  pack_w4a16_cpu(h_q.data(), h_scales_ng.data(), has_zero_point ? h_zeros_ng.data() : nullptr,
                 out_features, in_features, kW4A16GroupSize, has_zero_point, h_qw.data(),
                 h_sc.data(), has_zero_point ? h_qz.data() : nullptr);

  std::vector<__half> h_x(mk);
  for (std::size_t i = 0; i < mk; ++i) {
    h_x[i] = __float2half_rn(x_dist(rng));
  }
  std::vector<__half> h_bias(with_bias ? static_cast<std::size_t>(out_features) : 0u);
  for (std::size_t i = 0; i < h_bias.size(); ++i) {
    h_bias[i] = __float2half_rn(bias_dist(rng));
  }

  DeviceBuffer d_x(mk * sizeof(__half));
  DeviceBuffer d_qw(h_qw.size() * sizeof(std::uint32_t));
  DeviceBuffer d_sc(h_sc.size() * sizeof(__half));
  DeviceBuffer d_qz(has_zero_point ? h_qz.size() * sizeof(std::uint32_t) : 0u);
  DeviceBuffer d_bias(with_bias ? h_bias.size() * sizeof(__half) : 0u);
  DeviceBuffer d_out(mn * sizeof(__half));

  BARYTE_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_qw.data(), h_qw.data(), d_qw.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_sc.data(), h_sc.data(), d_sc.size_bytes(), cudaMemcpyHostToDevice));
  if (has_zero_point) {
    BARYTE_CUDA_CHECK(cudaMemcpy(d_qz.data(), h_qz.data(), d_qz.size_bytes(), cudaMemcpyHostToDevice));
  }
  if (with_bias) {
    BARYTE_CUDA_CHECK(
        cudaMemcpy(d_bias.data(), h_bias.data(), d_bias.size_bytes(), cudaMemcpyHostToDevice));
  }

  const std::size_t ws_bytes =
      w4a16_gemm_workspace_bytes(m, out_features, in_features, kW4A16GroupSize, split_k_override);
  DeviceBuffer d_ws(ws_bytes);

  if (use_linear_dispatcher) {
    launch_w4a16_linear(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                        d_sc.data_as<__half>(),
                        has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr,
                        with_bias ? d_bias.data_as<__half>() : nullptr, d_out.data_as<__half>(), m,
                        out_features, in_features, kW4A16GroupSize, has_zero_point,
                        ws_bytes > 0 ? d_ws.data() : nullptr, ws_bytes);
  } else {
    launch_w4a16_gemm_variant(
        d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
        has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr,
        with_bias ? d_bias.data_as<__half>() : nullptr, d_out.data_as<__half>(), m, out_features,
        in_features, kW4A16GroupSize, has_zero_point, variant,
        ws_bytes > 0 ? d_ws.data() : nullptr, ws_bytes, split_k_override);
  }

  // GPU dequant + cuBLAS FP16 (FP32 accumulate) reference for fast parity on large M/N/K.
  DeviceBuffer d_w_deq(nk * sizeof(__half));
  DeviceBuffer d_ref(mn * sizeof(__half));
  launch_w4a16_dequant_f16(d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                           has_zero_point ? d_qz.data_as<std::uint32_t>() : nullptr,
                           d_w_deq.data_as<__half>(), out_features, in_features, kW4A16GroupSize,
                           has_zero_point);
  CublasHandle cublas;
  launch_cublas_linear_f16(cublas.get(), d_x.data_as<__half>(), d_w_deq.data_as<__half>(),
                           with_bias ? d_bias.data_as<__half>() : nullptr, d_ref.data_as<__half>(),
                           m, out_features, in_features, nullptr);
  BARYTE_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__half> h_out(mn);
  std::vector<__half> h_ref(mn);
  BARYTE_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), d_out.size_bytes(), cudaMemcpyDeviceToHost));
  BARYTE_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref.data(), d_ref.size_bytes(), cudaMemcpyDeviceToHost));

  double dot = 0.0, na = 0.0, nr = 0.0;
  double max_token_rel_rmse = 0.0;
  std::size_t elem_violations = 0;
  for (std::int64_t row = 0; row < m; ++row) {
    double sq_err = 0.0, sq_ref = 0.0;
    for (std::int64_t col = 0; col < out_features; ++col) {
      const std::size_t idx = static_cast<std::size_t>(row * out_features + col);
      const double a = static_cast<double>(__half2float(h_out[idx]));
      const double r = static_cast<double>(__half2float(h_ref[idx]));
      ASSERT_TRUE(std::isfinite(a)) << "Non-finite output at (" << row << ", " << col << ")";
      const double d = a - r;
      sq_err += d * d;
      sq_ref += r * r;
      dot += a * r;
      na += a * a;
      nr += r * r;
    }
    const double rmse_t = std::sqrt(sq_err / static_cast<double>(out_features));
    const double rms_t = std::sqrt(sq_ref / static_cast<double>(out_features));
    max_token_rel_rmse = (std::max)(max_token_rel_rmse, rmse_t / (std::max)(rms_t, 1e-6));
    for (std::int64_t col = 0; col < out_features; ++col) {
      const std::size_t idx = static_cast<std::size_t>(row * out_features + col);
      const double a = static_cast<double>(__half2float(h_out[idx]));
      const double r = static_cast<double>(__half2float(h_ref[idx]));
      const double bound = 2e-3 + 5e-3 * (std::max)(std::abs(r), rms_t);
      if (std::abs(a - r) > bound) {
        ++elem_violations;
      }
    }
  }
  const double denom = std::sqrt(na) * std::sqrt(nr);
  const double cosine_sim = (denom > 0.0) ? (dot / denom) : 1.0;

  EXPECT_LE(max_token_rel_rmse, 3e-3)
      << "variant=" << w4a16_gemm_variant_name(variant) << " linear=" << use_linear_dispatcher
      << " sk=" << split_k_override << " M=" << m << " N=" << out_features << " K=" << in_features
      << " asym=" << has_zero_point << " bias=" << with_bias;
  EXPECT_EQ(elem_violations, 0u)
      << "variant=" << w4a16_gemm_variant_name(variant) << " linear=" << use_linear_dispatcher
      << " sk=" << split_k_override << " M=" << m << " N=" << out_features << " K=" << in_features
      << " asym=" << has_zero_point << " bias=" << with_bias;
  EXPECT_GE(cosine_sim, 0.9998)
      << "variant=" << w4a16_gemm_variant_name(variant) << " linear=" << use_linear_dispatcher
      << " sk=" << split_k_override << " M=" << m << " N=" << out_features << " K=" << in_features
      << " asym=" << has_zero_point << " bias=" << with_bias;
}

}  // namespace

TEST(W4A16GemmTest, AllVariantsParityAcrossTilesOddShapesAndSplitK) {
  const W4A16GemmVariant variants[] = {
      W4A16GemmVariant::kV0Naive,
      W4A16GemmVariant::kV1Swizzle,
      W4A16GemmVariant::kV2AsyncPipe,
      W4A16GemmVariant::kV3SplitK,
  };
  // Covers aligned, odd-N-tile (192 = 3 tiles with BN=128), odd-N/odd-K, and Split-K shapes.
  const std::pair<std::int64_t, std::int64_t> shapes[] = {
      {64, 128},    // single minimal tile (num_groups=1)
      {192, 512},   // odd num_n_tiles=3 (tests BN=128 valid_n tail masking)
      {768, 1024},  // narrow MoE expert (Split-K enabled)
      {65, 131},    // odd N & odd K (unaligned A fallback + scalar Split-K reduce)
      {17, 130},    // small unaligned N & even K % 8 != 0
      {73, 192},    // K % 16 == 0, K % 128 != 0
  };

  std::uint32_t seed = 1500u;
  for (const W4A16GemmVariant v : variants) {
    for (const auto& [n, k] : shapes) {
      verify_w4a16_gemm_case(16, n, k, false, false, v, 0, false, seed++);
      verify_w4a16_gemm_case(33, n, k, true, true, v, 0, false, seed++);
    }
  }

  // Exercise all 5 Marlin tile configs (BM=16, 32, 64x64, 64x128, 128x128) across M=1..512.
  const std::int64_t ms[] = {1, 2, 4, 8, 16, 32, 64, 128, 512};
  for (const std::int64_t m : ms) {
    verify_w4a16_gemm_case(m, 768, 1024, false, true, W4A16GemmVariant::kAuto, 0, false, seed++);
    verify_w4a16_gemm_case(m, 2048, 512, true, false, W4A16GemmVariant::kAuto, 0, false, seed++);
  }
  // Explicitly hit BM=128, BN=128 on both 20-SM Ada (ctas_128 >= 120) and 68-SM Turing (ctas_128 >= 408).
  verify_w4a16_gemm_case(512, 4096, 256, false, true, W4A16GemmVariant::kAuto, 0, false, seed++);
  verify_w4a16_gemm_case(512, 4096, 256, true, true, W4A16GemmVariant::kAuto, 0, false, seed++);
  // Odd num_n_tiles=65 (N=4160) with BM=128, BN=128 to stress valid_n masking on large tiles.
  verify_w4a16_gemm_case(512, 4160, 256, true, true, W4A16GemmVariant::kAuto, 0, false, seed++);
  // 68-SM Turing BM=128, BN=128 coverage (M=1024 -> 8, N=8192/8256 -> 64/65 => 512/520 CTAs >= 408).
  verify_w4a16_gemm_case(1024, 8192, 256, false, true, W4A16GemmVariant::kAuto, 0, false, seed++);
  verify_w4a16_gemm_case(1024, 8256, 256, true, true, W4A16GemmVariant::kAuto, 0, false, seed++);

  // Explicit Split-K sweep across all specialized & generic reduce paths (2, 3, 4, 5, 6, 8)
  // including non-divisible num_groups (7 groups) and odd out_features (scalar reduce).
  for (const int sk : {2, 3, 4, 5, 6, 8}) {
    verify_w4a16_gemm_case(16, 256, 896, true, true, W4A16GemmVariant::kV3SplitK, sk, false, seed++);
    verify_w4a16_gemm_case(19, 65, 640, false, true, W4A16GemmVariant::kV3SplitK, sk, false, seed++);
  }
}

TEST(W4A16GemmTest, LinearDispatcherDeterminismNanPropagationAndValidation) {
  std::uint32_t seed = 9500u;
  for (const std::int64_t m : {1, 2, 4, 5, 8, 16, 32, 64, 128, 512}) {
    verify_w4a16_gemm_case(m, 512, 512, true, true, W4A16GemmVariant::kAuto, 0, true, seed++);
  }

  constexpr std::int64_t kN = 256;
  constexpr std::int64_t kK = 1024;
  const W4A16PackedShape shape = compute_w4a16_packed_shape(kN, kK, kW4A16GroupSize);

  std::vector<std::uint32_t> h_qw(static_cast<std::size_t>(shape.qweight_words), 0x87654321u);
  std::vector<__half> h_sc(static_cast<std::size_t>(shape.scales_elems), __float2half_rn(0.05f));
  std::vector<std::uint32_t> h_qz(static_cast<std::size_t>(shape.zeros_words), 0x76543210u);

  DeviceBuffer d_qw(h_qw.size() * sizeof(std::uint32_t));
  DeviceBuffer d_sc(h_sc.size() * sizeof(__half));
  DeviceBuffer d_qz(h_qz.size() * sizeof(std::uint32_t));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_qw.data(), h_qw.data(), d_qw.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_sc.data(), h_sc.data(), d_sc.size_bytes(), cudaMemcpyHostToDevice));
  BARYTE_CUDA_CHECK(cudaMemcpy(d_qz.data(), h_qz.data(), d_qz.size_bytes(), cudaMemcpyHostToDevice));

  // m == 0 is a clean no-op even with nullptr x, out, and workspace.
  EXPECT_EQ(w4a16_gemm_workspace_bytes(0, kN, kK, kW4A16GroupSize), 0u);
  EXPECT_NO_THROW(launch_w4a16_gemm(nullptr, d_qw.data_as<std::uint32_t>(), d_sc.data_as<__half>(),
                                    d_qz.data_as<std::uint32_t>(), nullptr, nullptr, 0, kN, kK,
                                    kW4A16GroupSize, true));
  EXPECT_NO_THROW(launch_w4a16_linear(nullptr, d_qw.data_as<std::uint32_t>(),
                                      d_sc.data_as<__half>(), d_qz.data_as<std::uint32_t>(),
                                      nullptr, nullptr, 0, kN, kK, kW4A16GroupSize, true));

  // Bitwise determinism & NaN propagation for BOTH non-Split-K (workspace=nullptr fallback)
  // and explicit Split-K (sk=4).
  constexpr std::int64_t kM = 16;
  std::vector<__half> h_x(static_cast<std::size_t>(kM * kK), __float2half_rn(0.25f));
  DeviceBuffer d_x(h_x.size() * sizeof(__half));
  DeviceBuffer d_out1(static_cast<std::size_t>(kM * kN) * sizeof(__half));
  DeviceBuffer d_out2(static_cast<std::size_t>(kM * kN) * sizeof(__half));
  const std::size_t ws_sk4 = w4a16_gemm_workspace_bytes(kM, kN, kK, kW4A16GroupSize, 4);
  ASSERT_GT(ws_sk4, 0u);
  DeviceBuffer d_ws(ws_sk4);
  BARYTE_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size_bytes(), cudaMemcpyHostToDevice));

  for (const int sk : {0, 4}) {
    void* ws_ptr = (sk == 4) ? d_ws.data() : nullptr;
    const std::size_t ws_sz = (sk == 4) ? ws_sk4 : 0u;
    launch_w4a16_gemm_variant(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                              d_sc.data_as<__half>(), d_qz.data_as<std::uint32_t>(), nullptr,
                              d_out1.data_as<__half>(), kM, kN, kK, kW4A16GroupSize, true,
                              W4A16GemmVariant::kV3SplitK, ws_ptr, ws_sz, sk);
    launch_w4a16_gemm_variant(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                              d_sc.data_as<__half>(), d_qz.data_as<std::uint32_t>(), nullptr,
                              d_out2.data_as<__half>(), kM, kN, kK, kW4A16GroupSize, true,
                              W4A16GemmVariant::kV3SplitK, ws_ptr, ws_sz, sk);
    BARYTE_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> h_o1(static_cast<std::size_t>(kM * kN));
    std::vector<__half> h_o2(static_cast<std::size_t>(kM * kN));
    BARYTE_CUDA_CHECK(
        cudaMemcpy(h_o1.data(), d_out1.data(), d_out1.size_bytes(), cudaMemcpyDeviceToHost));
    BARYTE_CUDA_CHECK(
        cudaMemcpy(h_o2.data(), d_out2.data(), d_out2.size_bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < h_o1.size(); ++i) {
      ASSERT_EQ(f16_to_bits(h_o1[i]), f16_to_bits(h_o2[i]))
          << "Determinism mismatch (sk=" << sk << ") at " << i;
    }

    // Inject NaN in row 5; row 5 must be all-NaN while rows 4 and 6 stay bitwise identical.
    std::vector<__half> h_x_bad = h_x;
    const std::uint16_t nan_bits = 0x7E00u;
    __half h_nan{};
    std::memcpy(&h_nan, &nan_bits, sizeof(h_nan));
    h_x_bad[static_cast<std::size_t>(5 * kK + 517)] = h_nan;
    BARYTE_CUDA_CHECK(
        cudaMemcpy(d_x.data(), h_x_bad.data(), d_x.size_bytes(), cudaMemcpyHostToDevice));
    launch_w4a16_gemm_variant(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                              d_sc.data_as<__half>(), d_qz.data_as<std::uint32_t>(), nullptr,
                              d_out2.data_as<__half>(), kM, kN, kK, kW4A16GroupSize, true,
                              W4A16GemmVariant::kV3SplitK, ws_ptr, ws_sz, sk);
    BARYTE_CUDA_CHECK(cudaDeviceSynchronize());
    BARYTE_CUDA_CHECK(
        cudaMemcpy(h_o2.data(), d_out2.data(), d_out2.size_bytes(), cudaMemcpyDeviceToHost));
    for (std::int64_t col = 0; col < kN; ++col) {
      EXPECT_EQ(f16_to_bits(h_o2[static_cast<std::size_t>(4 * kN + col)]),
                f16_to_bits(h_o1[static_cast<std::size_t>(4 * kN + col)]));
      EXPECT_TRUE(std::isnan(__half2float(h_o2[static_cast<std::size_t>(5 * kN + col)])));
      EXPECT_EQ(f16_to_bits(h_o2[static_cast<std::size_t>(6 * kN + col)]),
                f16_to_bits(h_o1[static_cast<std::size_t>(6 * kN + col)]));
    }
    BARYTE_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size_bytes(), cudaMemcpyHostToDevice));
  }

  // Loud error rejections: aliasing, negative m, invalid group_size, missing zeros, bad split_k/ws.
  EXPECT_THROW(launch_w4a16_gemm(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                                 d_sc.data_as<__half>(), nullptr, nullptr, d_x.data_as<__half>(),
                                 16, kN, kK, kW4A16GroupSize, false),
               std::runtime_error);
  EXPECT_THROW(launch_w4a16_gemm(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                                 d_sc.data_as<__half>(), nullptr, nullptr, d_out1.data_as<__half>(),
                                 -1, kN, kK, kW4A16GroupSize, false),
               std::runtime_error);
  EXPECT_THROW(launch_w4a16_gemm(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                                 d_sc.data_as<__half>(), nullptr, nullptr, d_out1.data_as<__half>(),
                                 16, kN, kK, 64, false),
               std::runtime_error);
  EXPECT_THROW(launch_w4a16_gemm(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                                 d_sc.data_as<__half>(), nullptr, nullptr, d_out1.data_as<__half>(),
                                 16, kN, kK, kW4A16GroupSize, true),
               std::runtime_error);
  EXPECT_THROW(launch_w4a16_gemm_variant(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                                         d_sc.data_as<__half>(), d_qz.data_as<std::uint32_t>(),
                                         nullptr, d_out1.data_as<__half>(), 16, kN, kK,
                                         kW4A16GroupSize, true, W4A16GemmVariant::kV3SplitK,
                                         nullptr, 0u, 4),
               std::runtime_error);
  EXPECT_THROW(launch_w4a16_gemm_variant(d_x.data_as<__half>(), d_qw.data_as<std::uint32_t>(),
                                         d_sc.data_as<__half>(), d_qz.data_as<std::uint32_t>(),
                                         nullptr, d_out1.data_as<__half>(), 16, kN, kK,
                                         kW4A16GroupSize, true, W4A16GemmVariant::kV3SplitK,
                                         d_ws.data(), 16u, 4),
               std::runtime_error);
}
