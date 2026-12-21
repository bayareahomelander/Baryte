#pragma once

#include "kernels/attention/kv_page.cuh"
#include "kernels/w4a16/w4a16_dequant.cuh"

namespace baryte::kernels::kv_detail {

struct HalfPage {
  const __half* keys;
  const __half* values;
  int stride;

  template <bool Key>
  __device__ __forceinline__ uint4 load(int t, int group) const {
    return reinterpret_cast<const uint4*>((Key ? keys : values) + t * stride)[group];
  }
};

template <KVFormat Format>
struct PackedPage {
  const std::uint8_t* record;
  static constexpr KVFormat format = Format;
  static constexpr int Plane = Format == KVFormat::kInt8 ? 2048 : 1024;

  // Decode eight consecutive channels directly into the MMA/SIMT operand.
  // The low and high halves of a 32-bit word supply adjacent channels.
  template <bool Key>
  __device__ __forceinline__ uint4 load(int t, int group) const {
    const auto* codes = record + (Key ? 0 : Plane);
    const auto* params = reinterpret_cast<const __half2*>(record + 2 * Plane);
    const int idx = t * 16 + group;
    __half2 step[4], bias[4];
    if constexpr (Key && Format == KVFormat::kKivi) {
      const auto* v = reinterpret_cast<const uint4*>(params);
      const uint4 s = v[group], b = v[group + 16];
      memcpy(step, &s, sizeof(s));
      memcpy(bias, &b, sizeof(b));
    } else {
      const auto p = params[t + (Key ? 0 : Format == KVFormat::kKivi ? Width : Rows)];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        step[i] = __low2half2(p);
        bias[i] = __high2half2(p);
      }
    }
    __half2 decoded[4];
    if constexpr (Format == KVFormat::kInt8) {
      const auto x = reinterpret_cast<const uint2*>(codes)[idx];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const unsigned bits = __byte_perm(x.x, x.y, 0x0400 + 0x101 * i);
        const auto v = u32_as_half2(lop3_and_or_u32(bits, 0x00ff00ff, 0x64006400));
        decoded[i] = __hfma2(__hsub2(v, __float2half2_rn(1024.f)), step[i], bias[i]);
      }
    } else {
      const unsigned word = reinterpret_cast<const unsigned*>(codes)[idx];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const unsigned bits = word >> (i / 2 * 8);
        const auto v = u32_as_half2(lop3_and_or_u32(bits, i % 2 ? 0x00f000f0 : 0x000f000f,
                                                    0x64006400));
        const auto x = i % 2 ? __hfma2(v, __float2half2_rn(1.f / 16), __float2half2_rn(-64.f))
                             : __hsub2(v, __float2half2_rn(1024.f));
        decoded[i] = __hfma2(x, step[i], bias[i]);
      }
    }
    uint4 result;
    memcpy(&result, decoded, sizeof(result));
    return result;
  }
};

}  // namespace baryte::kernels::kv_detail
