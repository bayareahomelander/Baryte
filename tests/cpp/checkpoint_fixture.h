#pragma once

#include <gtest/gtest.h>

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "kernels/w4a16/w4a16_layout.h"

// Writers for tiny random checkpoints, shared by the model-level test suites.
namespace baryte::testing {

inline std::atomic<std::uint64_t> g_temp_dir_seq{0};

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::string& prefix) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::uint64_t seq = g_temp_dir_seq.fetch_add(1, std::memory_order_relaxed);
    path_ = std::filesystem::temp_directory_path() /
            (prefix + "_" + std::to_string(stamp) + "_" + std::to_string(seq));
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

inline std::vector<__half> make_random_halfs(std::size_t count, std::uint32_t seed, float low, float high) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<__half> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = __float2half(dist(rng));
  }
  return out;
}

class SafetensorsBuilder {
 public:
  void set_metadata(std::string key, std::string value) {
    metadata_.emplace_back(std::move(key), std::move(value));
  }

  void add_f16(const std::string& name, std::vector<std::int64_t> shape,
               const std::vector<__half>& data) {
    add_raw(name, "F16", std::move(shape), reinterpret_cast<const std::uint8_t*>(data.data()),
            data.size() * sizeof(__half));
  }

  void add_bf16(const std::string& name, std::vector<std::int64_t> shape,
                const std::vector<std::uint16_t>& data) {
    add_raw(name, "BF16", std::move(shape), reinterpret_cast<const std::uint8_t*>(data.data()),
            data.size() * sizeof(std::uint16_t));
  }

  void add_u32_as_i32(const std::string& name, std::vector<std::int64_t> shape,
                      const std::vector<std::uint32_t>& data) {
    add_raw(name, "I32", std::move(shape), reinterpret_cast<const std::uint8_t*>(data.data()),
            data.size() * sizeof(std::uint32_t));
  }

  void write_to(const std::filesystem::path& path) const {
    std::ostringstream hdr;
    hdr << "{";
    bool first_entry = true;
    if (!metadata_.empty()) {
      hdr << "\"__metadata__\":{";
      for (std::size_t i = 0; i < metadata_.size(); ++i) {
        if (i > 0) {
          hdr << ",";
        }
        hdr << "\"" << metadata_[i].first << "\":\"" << metadata_[i].second << "\"";
      }
      hdr << "}";
      first_entry = false;
    }
    for (std::size_t i = 0; i < entries_.size(); ++i) {
      const auto& e = entries_[i];
      if (!first_entry) {
        hdr << ",";
      }
      first_entry = false;
      hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
      for (std::size_t d = 0; d < e.shape.size(); ++d) {
        if (d > 0) {
          hdr << ",";
        }
        hdr << e.shape[d];
      }
      hdr << "],\"data_offsets\":[" << e.begin << "," << e.end << "]}";
    }
    hdr << "}";

    const std::string hdr_str = hdr.str();
    const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr_str.size());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(static_cast<bool>(ofs));
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    ofs.write(reinterpret_cast<const char*>(payload_.data()),
              static_cast<std::streamsize>(payload_.size()));
    ASSERT_TRUE(static_cast<bool>(ofs));
  }

 private:
  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::uint64_t begin{0};
    std::uint64_t end{0};
  };

  void add_raw(const std::string& name, const std::string& dtype, std::vector<std::int64_t> shape,
               const std::uint8_t* ptr, std::size_t nbytes) {
    const std::uint64_t begin = static_cast<std::uint64_t>(payload_.size());
    payload_.insert(payload_.end(), ptr, ptr + nbytes);
    const std::uint64_t end = static_cast<std::uint64_t>(payload_.size());
    entries_.push_back(Entry{name, dtype, std::move(shape), begin, end});
  }

  std::vector<std::pair<std::string, std::string>> metadata_;
  std::vector<Entry> entries_;
  std::vector<std::uint8_t> payload_;
};

inline void write_text_file(const std::filesystem::path& path, const std::string& text) {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(static_cast<bool>(ofs));
  ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
  ASSERT_TRUE(static_cast<bool>(ofs));
}

struct QuantPack {
  std::int64_t out_features{0};
  std::int64_t in_features{0};
  std::vector<std::uint8_t> q_nk;
  std::vector<__half> scales_ng;
  std::vector<std::uint8_t> zeros_ng;
  std::vector<std::uint32_t> qweight;
  std::vector<__half> scales;
  std::vector<std::uint32_t> qzeros;
  std::vector<__half> dequant_f16;
};

inline QuantPack make_quant_pack(std::int64_t out_features, std::int64_t in_features,
                          bool has_zero_point, std::uint32_t seed, float scale_low = 0.004f,
                          float scale_high = 0.012f) {
  const auto shape = baryte::kernels::compute_w4a16_packed_shape(
      out_features, in_features, baryte::kernels::kW4A16GroupSize);
  QuantPack pack;
  pack.out_features = out_features;
  pack.in_features = in_features;

  const std::size_t nk = static_cast<std::size_t>(out_features * in_features);
  const std::size_t ng = static_cast<std::size_t>(out_features * shape.num_groups);
  pack.q_nk.resize(nk);
  pack.scales_ng.resize(ng);
  if (has_zero_point) {
    pack.zeros_ng.resize(ng);
  }

  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> q_dist(0, 15);
  std::uniform_int_distribution<int> z_dist(4, 11);
  std::uniform_real_distribution<float> s_dist(scale_low, scale_high);

  for (std::size_t i = 0; i < nk; ++i) {
    pack.q_nk[i] = static_cast<std::uint8_t>(q_dist(rng));
  }
  for (std::size_t i = 0; i < ng; ++i) {
    pack.scales_ng[i] = __float2half_rn(s_dist(rng));
    if (has_zero_point) {
      pack.zeros_ng[i] = static_cast<std::uint8_t>(z_dist(rng));
    }
  }

  pack.qweight.resize(static_cast<std::size_t>(shape.qweight_words));
  pack.scales.resize(static_cast<std::size_t>(shape.scales_elems));
  if (has_zero_point) {
    pack.qzeros.resize(static_cast<std::size_t>(shape.zeros_words));
  }

  baryte::kernels::pack_w4a16_cpu(
      pack.q_nk.data(), pack.scales_ng.data(), has_zero_point ? pack.zeros_ng.data() : nullptr,
      out_features, in_features, baryte::kernels::kW4A16GroupSize, has_zero_point,
      pack.qweight.data(), pack.scales.data(), has_zero_point ? pack.qzeros.data() : nullptr);

  pack.dequant_f16.resize(nk);
  baryte::kernels::unpack_w4a16_cpu(
      pack.qweight.data(), pack.scales.data(), has_zero_point ? pack.qzeros.data() : nullptr,
      out_features, in_features, baryte::kernels::kW4A16GroupSize, has_zero_point, nullptr, nullptr,
      nullptr, pack.dequant_f16.data());
  return pack;
}

inline void emit_packed_linear(SafetensorsBuilder& sb, const std::string& prefix, const QuantPack& pack,
                        bool has_zero_point, bool keep_fp16) {
  if (keep_fp16) {
    sb.add_f16(prefix + ".weight", {pack.out_features, pack.in_features}, pack.dequant_f16);
    return;
  }
  const auto shape = baryte::kernels::compute_w4a16_packed_shape(
      pack.out_features, pack.in_features, baryte::kernels::kW4A16GroupSize);
  sb.add_u32_as_i32(prefix + ".qweight",
                    {shape.num_n_tiles, shape.num_k_tiles, baryte::kernels::kW4A16WordsPerTile},
                    pack.qweight);
  sb.add_f16(prefix + ".scales",
             {shape.num_n_tiles, shape.num_groups, baryte::kernels::kW4A16ScalesPerTile},
             pack.scales);
  if (has_zero_point) {
    sb.add_u32_as_i32(
        prefix + ".qzeros",
        {shape.num_n_tiles, shape.num_groups, baryte::kernels::kW4A16ZeroWordsPerTile},
        pack.qzeros);
  }
}

inline void expect_w4a16_logits_parity(const std::vector<__half>& actual,
                                const std::vector<__half>& reference, std::int64_t vocab_size,
                                const std::string& label) {
  ASSERT_EQ(actual.size(), reference.size());
  ASSERT_FALSE(actual.empty());
  ASSERT_EQ(actual.size() % static_cast<std::size_t>(vocab_size), 0u);

  const std::size_t v_sz = static_cast<std::size_t>(vocab_size);
  const std::size_t num_rows = actual.size() / v_sz;
  double max_rel_rmse = 0.0;
  std::size_t elem_violations = 0;
  double dot = 0.0;
  double norm_a = 0.0;
  double norm_r = 0.0;

  for (std::size_t t = 0; t < num_rows; ++t) {
    const std::size_t base = t * v_sz;
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (std::size_t d = 0; d < v_sz; ++d) {
      const double a = static_cast<double>(__half2float(actual[base + d]));
      const double r = static_cast<double>(__half2float(reference[base + d]));
      ASSERT_TRUE(std::isfinite(a)) << label << " non-finite actual at " << (base + d);
      ASSERT_TRUE(std::isfinite(r)) << label << " non-finite reference at " << (base + d);
      const double diff = a - r;
      sq_err += diff * diff;
      sq_ref += r * r;
      dot += a * r;
      norm_a += a * a;
      norm_r += r * r;
    }
    const double rmse_t = std::sqrt(sq_err / static_cast<double>(v_sz));
    const double rms_t = std::sqrt(sq_ref / static_cast<double>(v_sz));
    max_rel_rmse = (std::max)(max_rel_rmse, rmse_t / (std::max)(rms_t, 1e-6));

    for (std::size_t d = 0; d < v_sz; ++d) {
      const double a = static_cast<double>(__half2float(actual[base + d]));
      const double r = static_cast<double>(__half2float(reference[base + d]));
      const double bound = 2e-3 + 5e-3 * (std::max)(std::abs(r), rms_t);
      if (std::abs(a - r) > bound) {
        ++elem_violations;
      }
    }
  }

  const double cos_sim = (norm_a > 0.0 && norm_r > 0.0)
                             ? (dot / (std::sqrt(norm_a) * std::sqrt(norm_r)))
                             : ((norm_a == 0.0 && norm_r == 0.0) ? 1.0 : 0.0);
  EXPECT_LE(max_rel_rmse, 3e-3) << label;
  EXPECT_EQ(elem_violations, 0u) << label;
  EXPECT_GE(cos_sim, 0.9998) << label;
}

}  // namespace baryte::testing
