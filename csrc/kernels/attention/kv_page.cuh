#pragma once

#include <climits>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>

#include "kernels/attention/quantized_kv.h"
#include "kernels/common/cuda_utils.cuh"

namespace baryte::kernels::kv_detail {

constexpr int Width = PagedKVLayerF16::kHeadDim;
constexpr int Rows = PagedKVLayerF16::kBlockSize;

struct Row {
  const int* table = nullptr;
  int visible = 0;
  int ring = 0;
  int begin = 0;
  int end = 0;
};

__host__ __device__ inline int ring_count(const QuantizedBatch& p) {
  return p.cache.rings ? p.cache.rings : p.sequences;
}

// Resolve packed suffixes on device, including empty rows under graph replay.
template <class Batch>
__device__ __forceinline__ Row row_for(const Batch& p, int token) {
  int seq = token, begin = token, end = token + 1;
  if (const int* offsets = p.cu_seqlens_q) {
    int lo = 0, hi = p.sequences;
    while (lo + 1 < hi) {
      const int mid = (lo + hi) / 2;
      if (offsets[mid] <= token) lo = mid;
      else hi = mid;
    }
    seq = lo;
    begin = offsets[seq];
    end = offsets[seq + 1];
    if (begin < 0 || begin > token || end <= token || end > p.tokens ||
        offsets[0] != 0 || offsets[p.sequences] != p.tokens)
      return {};
  }
  const int n = p.seq_lens[seq], chunk = end - begin;
  if (n < chunk || n > p.table_stride * Rows) return {};
  int ring = seq;
  if constexpr (std::is_base_of_v<QuantizedBatch, Batch>) {
    // Retain every page needed by the earliest query, plus the entire
    // append. In particular, never wrap onto a page still being sealed.
    if (p.cache.ring_pages) {
      const int first = max(0, n - chunk - p.cache.window) / Rows;
      if ((n - 1) / Rows - first >= p.cache.ring_pages) return {};
      if (p.ring_rows) ring = p.ring_rows[seq];
      if (unsigned(ring) >= unsigned(ring_count(p))) return {};
    }
  }
  return {p.block_tables + std::size_t(seq) * p.table_stride, n - (end - token - 1),
          ring, begin, end};
}

__device__ __forceinline__ std::size_t plane_size(QuantizedKV c) {
  return std::size_t(c.ring_pages) * Rows * c.kv_heads * Width;
}

__device__ __forceinline__ __half* recent_page(QuantizedKV c, int ring, int page) {
  return c.recent + 2 * plane_size(c) * ring +
         std::size_t(page % c.ring_pages) * Rows * c.kv_heads * Width;
}

struct Span {
  const void* ptr;
  std::size_t bytes;

  bool overlaps(Span other) const {
    const auto a = reinterpret_cast<std::uintptr_t>(ptr);
    const auto b = reinterpret_cast<std::uintptr_t>(other.ptr);
    return bytes && other.bytes && (a <= b ? b - a < bytes : a - b < other.bytes);
  }
};

inline bool aligned(const void* p, int bytes) { return p && is_aligned(p, bytes); }

inline void validate(const QuantizedBatch& p) {
  const auto c = p.cache;
  if (p.q_heads <= 0 || p.q_heads > 32767 || p.tokens <= 0 || p.tokens > INT_MAX / p.q_heads ||
      c.kv_heads <= 0 || (p.q_heads != c.kv_heads && p.q_heads != 8LL * c.kv_heads) ||
      p.sequences <= 0 || p.sequences > INT_MAX / 2 || (!p.cu_seqlens_q && p.tokens != p.sequences) ||
      p.table_stride <= 0 || p.table_stride > INT_MAX / Rows - 128 ||
      c.blocks <= 0 || c.blocks - 1 > INT_MAX / Rows || !kv_record_bytes(c.format) ||
      c.window < 0 || c.window % Rows || c.ring_pages < 0 ||
      (c.ring_pages == 0 ? c.window != 0 || c.format == KVFormat::kKivi :
       c.ring_pages <= c.window / Rows || c.rings < 0 || (p.ring_rows && !c.rings) ||
       (!p.ring_rows && ring_count(p) < p.sequences) ||
       std::size_t(c.ring_pages) > SIZE_MAX / ring_count(p) / (4 * Rows * Width) / c.kv_heads))
    throw std::invalid_argument("Invalid quantized KV dimensions, format or residual window");
}

// Scatter writes both cache spans. Attention reads both. Validate even
// partial overlaps so a sliced tensor cannot overwrite another argument.
inline void validate_buffers(const QuantizedBatch& p, Span dst, Span tmp,
                             std::initializer_list<Span> inputs, bool scatter) {
  const auto c = p.cache;
  const Span packed{c.records, std::size_t(c.blocks) * c.kv_heads * kv_record_bytes(c.format)};
  const Span ring{c.recent, std::size_t(ring_count(p)) * 4 * c.ring_pages * Rows * c.kv_heads * Width};
  if (!aligned(c.records, 16) || (ring.bytes && !aligned(c.recent, 16)) ||
      !aligned(p.block_tables, 4) || !aligned(p.seq_lens, 4) || !is_aligned(p.cu_seqlens_q, 4) ||
      !is_aligned(p.ring_rows, 4) ||
      !aligned(dst.ptr, 16) || (tmp.bytes && !aligned(tmp.ptr, 16)) ||
      packed.overlaps(ring) || dst.overlaps(tmp) || dst.overlaps(packed) || dst.overlaps(ring) ||
      tmp.overlaps(packed) || tmp.overlaps(ring))
    throw std::invalid_argument("Invalid or overlapping quantized KV buffers");
  const auto rows = std::size_t(p.sequences) * sizeof(int);
  auto check_output = [&](Span s) {
    if (s.overlaps({p.block_tables, rows * p.table_stride}) || s.overlaps({p.seq_lens, rows}) ||
        (p.cu_seqlens_q && s.overlaps({p.cu_seqlens_q, rows + sizeof(int)})) ||
        (p.ring_rows && s.overlaps({p.ring_rows, rows})))
      throw std::invalid_argument("Quantized KV buffer aliases batch metadata");
    for (auto input : inputs)
      if (s.overlaps(input)) throw std::invalid_argument("Overlapping quantized KV input");
  };
  check_output(dst);
  check_output(tmp);
  if (scatter) {
    check_output(packed);
    check_output(ring);
  }
}

}  // namespace baryte::kernels::kv_detail
