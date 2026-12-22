#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "core/cuda_memory.h"
#include "core/cuda_stream.h"
#include "core/device_info.h"
#include "kernels/elementwise/swiglu.h"
#include "kernels/linear/cublas_gemm.h"
#include "kernels/moe/align_plan.h"
#include "kernels/moe/down_scatter.h"
#include "kernels/moe/moe_forward.h"
#include "kernels/moe/ref_moe.h"
#include "kernels/moe/router_topk.h"
#include "kernels/w4a16/w4a16_gemm.h"
#include "kernels/w4a16/w4a16_layout.h"
#include "kernels/w4a16/w4a16_ref.h"
#include "micro/bench_harness.h"
#include "micro/moe_routing_data.h"

namespace {

using namespace baryte;
using namespace baryte::bench;
using namespace baryte::kernels;

constexpr int kTopK = 8;
constexpr int kHelperBlock = 256;
constexpr std::uint32_t kShuffleSeedBase = 3505u;

// ---------------------------------------------------------------------------
// Zero-spill device helper kernels (weight fill, padded gather & scatter-add)
// ---------------------------------------------------------------------------

__global__ void fill_words_kernel(std::uint32_t* __restrict__ dst, std::size_t count,
                                  std::uint32_t seed) {
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
           static_cast<std::size_t>(threadIdx.x);
       i < count; i += stride) {
    std::uint32_t v = static_cast<std::uint32_t>(i) + seed;
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    dst[i] = v ^ (v >> 16);
  }
}

__global__ void fill_zeros_kernel(std::uint32_t* __restrict__ dst, std::size_t count,
                                  std::uint32_t seed) {
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
           static_cast<std::size_t>(threadIdx.x);
       i < count; i += stride) {
    std::uint32_t v = static_cast<std::uint32_t>(i) + seed;
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    v ^= (v >> 16);
    // Realistic asymmetric 4-bit zero-points in {6, 7, 8, 9} per nibble (E[q - zp] == 0,
    // 75% non-symmetric nibbles, zero inter-nibble carry).
    dst[i] = 0x66666666u + (v & 0x33333333u);
  }
}

__global__ void fill_scales_kernel(__half* __restrict__ dst, std::size_t count,
                                   std::uint32_t seed) {
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
           static_cast<std::size_t>(threadIdx.x);
       i < count; i += stride) {
    std::uint32_t v = static_cast<std::uint32_t>(i) + seed;
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    v ^= (v >> 16);
    // Exact dyadic FP16 scales in [12/4096, 19/4096] = [0.0029296875, 0.004638671875]
    // keep SwiGLU + down_proj well-conditioned with zero FP16 overflow and tight parity.
    const float s = static_cast<float>(12u + (v & 7u)) * (1.0f / 4096.0f);
    dst[i] = __float2half_rn(s);
  }
}

__global__ void padded_gather_f16_kernel(const uint4* __restrict__ x,
                                         const std::int32_t* __restrict__ expert_offsets,
                                         const std::int32_t* __restrict__ gather_indices,
                                         uint4* __restrict__ padded_in, int m_pad,
                                         int hidden_vec8) {
  const int r = static_cast<int>(blockIdx.x);
  const int e = static_cast<int>(blockIdx.y);
  const int start = expert_offsets[e];
  const int count = expert_offsets[e + 1] - start;
  uint4* dst = padded_in + (static_cast<std::int64_t>(e) * m_pad + r) * hidden_vec8;
  if (r < count) {
    const int tok = gather_indices[start + r] >> 3;
    const uint4* src = x + static_cast<std::int64_t>(tok) * hidden_vec8;
    for (int c = static_cast<int>(threadIdx.x); c < hidden_vec8;
         c += static_cast<int>(blockDim.x)) {
      dst[c] = src[c];
    }
  } else {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (int c = static_cast<int>(threadIdx.x); c < hidden_vec8;
         c += static_cast<int>(blockDim.x)) {
      dst[c] = zero;
    }
  }
}

__global__ void padded_scatter_add_f16_to_f32_kernel(
    const __half* __restrict__ padded_out, const std::int32_t* __restrict__ expert_offsets,
    const std::int32_t* __restrict__ gather_indices, const float* __restrict__ topk_weights,
    float* __restrict__ accum_f32, int m_pad, int hidden) {
  const int col =
      static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (col >= hidden) {
    return;
  }
  const int e = static_cast<int>(blockIdx.y);
  const int start = expert_offsets[e];
  const int count = expert_offsets[e + 1] - start;
  const std::int64_t expert_base = static_cast<std::int64_t>(e) * m_pad * hidden + col;
  for (int r = 0; r < count; ++r) {
    const int g = gather_indices[start + r];
    const int tok = g >> 3;
    const float w = topk_weights[g];
    const float val =
        __half2float(padded_out[expert_base + static_cast<std::int64_t>(r) * hidden]);
    atomicAdd(&accum_f32[static_cast<std::int64_t>(tok) * hidden + col], w * val);
  }
}

void launch_fill_words(std::uint32_t* dst, std::size_t count, std::uint32_t seed,
                       cudaStream_t stream) {
  if (count == 0) {
    return;
  }
  const std::size_t blocks = (count + kHelperBlock - 1) / kHelperBlock;
  const unsigned int grid = static_cast<unsigned int>((std::min<std::size_t>)(blocks, 65535ULL));
  fill_words_kernel<<<grid, kHelperBlock, 0, stream>>>(dst, count, seed);
  BARYTE_CUDA_CHECK_LAST();
}

void launch_fill_zeros(std::uint32_t* dst, std::size_t count, std::uint32_t seed,
                       cudaStream_t stream) {
  if (count == 0) {
    return;
  }
  const std::size_t blocks = (count + kHelperBlock - 1) / kHelperBlock;
  const unsigned int grid = static_cast<unsigned int>((std::min<std::size_t>)(blocks, 65535ULL));
  fill_zeros_kernel<<<grid, kHelperBlock, 0, stream>>>(dst, count, seed);
  BARYTE_CUDA_CHECK_LAST();
}

void launch_fill_scales(__half* dst, std::size_t count, std::uint32_t seed, cudaStream_t stream) {
  if (count == 0) {
    return;
  }
  const std::size_t blocks = (count + kHelperBlock - 1) / kHelperBlock;
  const unsigned int grid = static_cast<unsigned int>((std::min<std::size_t>)(blocks, 65535ULL));
  fill_scales_kernel<<<grid, kHelperBlock, 0, stream>>>(dst, count, seed);
  BARYTE_CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// RAII CUDA Graph capture/replay helper
// ---------------------------------------------------------------------------

class CapturedGraph {
 public:
  CapturedGraph() noexcept = default;
  ~CapturedGraph() noexcept { reset(); }

  CapturedGraph(const CapturedGraph&) = delete;
  CapturedGraph& operator=(const CapturedGraph&) = delete;

  template <typename Fn>
  void capture(cudaStream_t stream, Fn&& fn) {
    reset();
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    BARYTE_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
      fn(stream);
    } catch (...) {
      cudaGraph_t tmp = nullptr;
      cudaStreamEndCapture(stream, &tmp);
      if (tmp != nullptr) {
        cudaGraphDestroy(tmp);
      }
      throw;
    }
    BARYTE_CUDA_CHECK(cudaStreamEndCapture(stream, &graph_));
    BARYTE_CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec_, graph_, 0));
  }

  void launch(cudaStream_t stream) const {
    BARYTE_CHECK(exec_ != nullptr, "CapturedGraph::launch called before capture");
    BARYTE_CUDA_CHECK(cudaGraphLaunch(exec_, stream));
  }

  void reset() noexcept {
    if (exec_ != nullptr) {
      cudaGraphExecDestroy(exec_);
      exec_ = nullptr;
    }
    if (graph_ != nullptr) {
      cudaGraphDestroy(graph_);
      graph_ = nullptr;
    }
  }

 private:
  cudaGraph_t graph_{nullptr};
  cudaGraphExec_t exec_{nullptr};
};

// ---------------------------------------------------------------------------
// CLI options, model specs, suites, methods, and JSON output structs
// ---------------------------------------------------------------------------

struct CliOptions {
  std::string audit_dir{"docs/profiling"};
  std::string out_path;
  std::string model_filter{"all"};  // olmoe | qwen3 | all
  std::string suite_filter{"all"};  // real | zipf | all | chunks
  std::string counts_path;          // measured expert counts for the chunks suite
  int warmup_iters{8};
  int measure_iters{31};
  bool warmup_overridden{false};
  bool iters_overridden{false};
  bool smoke{false};
  bool profile{false};
  bool shuffle{true};
};

struct ModelSpec {
  std::string name;  // "olmoe" | "qwen3"
  std::string audit_filename;
  int experts{0};
  int hidden{0};
  int intermediate{0};
  bool asym{false};
  bool norm_topk_prob{false};
  std::uint32_t model_seed{0};
};

enum class Method : int {
  kBaryteAtomic = 0,
  kBaryteDet = 1,
  kBaryteGraphAtomic = 2,
  kBaryteGraphDet = 3,
  kPhase2NaiveW4A16 = 4,
  kPaddedW4A16 = 5,
  kPaddedBatchedFp16 = 6,
};

const char* method_name(Method m) noexcept {
  switch (m) {
    case Method::kBaryteAtomic:
      return "baryte_4stage_atomic";
    case Method::kBaryteDet:
      return "baryte_4stage_det";
    case Method::kBaryteGraphAtomic:
      return "baryte_4stage_graph_atomic";
    case Method::kBaryteGraphDet:
      return "baryte_4stage_graph_det";
    case Method::kPhase2NaiveW4A16:
      return "phase2_naive_w4a16";
    case Method::kPaddedW4A16:
      return "padded_w4a16";
    case Method::kPaddedBatchedFp16:
      return "padded_batched_fp16";
  }
  return "unknown";
}

struct ShapePlan {
  std::string suite;   // "real" | "zipf" | "chunks"
  std::string regime;  // e.g. "real_L12_med", "zipf_s1.0", "collapse"
  int batch_size{0};
  std::vector<std::int32_t> target_ids;
  RoutingStats stats;
  std::vector<__half> h_x;
  std::vector<__half> h_ref_out;  // Cached baryte_4stage_det reference output
};

struct WorkItem {
  std::size_t shape_idx{0};
  Method method{Method::kBaryteAtomic};
};

struct ReadControlRecord {
  std::string label;
  std::size_t bytes{0};
  double median_ms{0.0};
  double p95_ms{0.0};
  double achieved_bw_gbps{0.0};
};

struct ParityReport {
  double max_rel_rmse{0.0};
  double min_cos{1.0};
  bool ok{true};
  std::string detail;
};

struct CaseRecord {
  std::string model;
  int experts{0};
  int hidden{0};
  int intermediate{0};
  bool asym{false};
  bool norm_topk_prob{false};
  std::string suite;
  std::string regime;
  int batch_size{0};
  RoutingStats stats;
  std::string method;
  int eval_order{0};
  std::size_t shape_order{0};
  int method_order{0};
  std::size_t bytes_moved{0};
  double flops{0.0};
  double median_ms{0.0};
  double p95_ms{0.0};
  double min_ms{0.0};
  double mean_ms{0.0};
  double max_ms{0.0};
  double achieved_bw_gbps{0.0};
  double pct_peak_dram_bw{0.0};
  double achieved_tflops{0.0};
  std::string regime_bound;
  ParityReport parity;
};

// ---------------------------------------------------------------------------
// Scale-aware W4A16 parity verification
// ---------------------------------------------------------------------------

inline std::uint16_t half_to_bits(const __half& h) noexcept {
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

ParityReport verify_parity(const std::vector<__half>& actual, const std::vector<__half>& ref,
                           int num_tokens, int hidden, bool require_bitwise) {
  BARYTE_CHECK(static_cast<int>(actual.size()) == num_tokens * hidden &&
                   static_cast<int>(ref.size()) == num_tokens * hidden,
               "verify_parity size mismatch");

  ParityReport rep{};
  double worst_rel_rmse = 0.0;
  double worst_cos = 1.0;
  std::size_t elem_violations = 0;
  std::size_t bitwise_diffs = 0;
  double worst_elem_diff = 0.0;
  int worst_tok = -1;

  for (int t = 0; t < num_tokens; ++t) {
    const std::size_t base = static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden);
    double sq_err = 0.0;
    double sq_ref = 0.0;
    double sq_act = 0.0;
    double dot = 0.0;

    for (int c = 0; c < hidden; ++c) {
      const float a = __half2float(actual[base + static_cast<std::size_t>(c)]);
      const float r = __half2float(ref[base + static_cast<std::size_t>(c)]);
      if (!std::isfinite(a) || !std::isfinite(r)) {
        rep.max_rel_rmse = std::numeric_limits<double>::quiet_NaN();
        rep.min_cos = std::numeric_limits<double>::quiet_NaN();
        rep.ok = false;
        rep.detail = "non-finite value at token " + std::to_string(t) + " col " +
                     std::to_string(c);
        return rep;
      }
      if (half_to_bits(actual[base + static_cast<std::size_t>(c)]) !=
          half_to_bits(ref[base + static_cast<std::size_t>(c)])) {
        ++bitwise_diffs;
      }
      const double da = static_cast<double>(a);
      const double dr = static_cast<double>(r);
      const double diff = da - dr;
      sq_err += diff * diff;
      sq_ref += dr * dr;
      sq_act += da * da;
      dot += da * dr;
    }

    const double rms_ref = std::sqrt(sq_ref / static_cast<double>(hidden));
    const double rmse = std::sqrt(sq_err / static_cast<double>(hidden));
    const double rel_rmse = rmse / (std::max)(rms_ref, 1e-6);
    const double denom = std::sqrt(sq_act) * std::sqrt(sq_ref);
    const double cos_sim = (denom > 1e-12) ? (std::min)(1.0, dot / denom) : 1.0;

    if (rel_rmse > worst_rel_rmse) {
      worst_rel_rmse = rel_rmse;
      worst_tok = t;
    }
    if (cos_sim < worst_cos) {
      worst_cos = cos_sim;
    }

    for (int c = 0; c < hidden; ++c) {
      const double a = static_cast<double>(__half2float(actual[base + static_cast<std::size_t>(c)]));
      const double r = static_cast<double>(__half2float(ref[base + static_cast<std::size_t>(c)]));
      const double err = std::abs(a - r);
      const double tol = 0.004 + 0.008 * (std::max)(std::abs(r), rms_ref);
      if (err > tol) {
        ++elem_violations;
        if (err > worst_elem_diff) {
          worst_elem_diff = err;
        }
      }
    }
  }

  rep.max_rel_rmse = worst_rel_rmse;
  rep.min_cos = worst_cos;
  // W4A16 scale-aware parity thresholds: rel_rmse <= 3e-3, cos >= 0.9998.
  const bool metrics_ok =
      (worst_rel_rmse <= 3e-3) && (worst_cos >= 0.9998) && (elem_violations == 0);
  const bool bit_ok = !require_bitwise || (bitwise_diffs == 0);
  rep.ok = metrics_ok && bit_ok;
  if (!rep.ok) {
    std::ostringstream oss;
    oss << "max_rel_rmse=" << worst_rel_rmse << " (tok " << worst_tok << "), min_cos=" << worst_cos
        << ", elem_violations=" << elem_violations << " (worst_diff=" << worst_elem_diff << ")"
        << ", bitwise_diffs=" << bitwise_diffs;
    rep.detail = oss.str();
  }
  return rep;
}

// ---------------------------------------------------------------------------
// Per-model GPU resource container (freed completely between models!)
// ---------------------------------------------------------------------------

struct ModelContext {
  ModelSpec spec;
  W4A16PackedShape gu_shape;
  W4A16PackedShape dn_shape;

  // Shared router + W4A16 stacked weights
  DeviceBuffer d_router_w;  // [E, H] __half
  DeviceBuffer d_gu_q;      // [E, gu_qweight_words] uint32
  DeviceBuffer d_gu_s;      // [E, gu_scales_elems] __half
  DeviceBuffer d_gu_z;      // [E, gu_zeros_words] uint32 (if asym)
  DeviceBuffer d_dn_q;      // [E, dn_qweight_words] uint32
  DeviceBuffer d_dn_s;      // [E, dn_scales_elems] __half
  DeviceBuffer d_dn_z;      // [E, dn_zeros_words] uint32 (if asym)

  // Dequantized FP16 weights for padded_batched_fp16 (allocated only when needed)
  DeviceBuffer d_gu_fp16;   // [E, 2*I, H] __half
  DeviceBuffer d_dn_fp16;   // [E, H, I] __half

  // Reusable input/output + 4-stage workspace
  DeviceBuffer d_x;         // [max_B, H] __half
  DeviceBuffer d_out;       // [max_B, H] __half
  DeviceBuffer d_fwd_ws;    // max moe_w4a16_forward_workspace_bytes

  // Reusable routing / align / Phase 2 / padded scratch (zero mallocs inside timing)
  DeviceBuffer d_router_logits;    // [max_B, E] __half
  DeviceBuffer d_topk_w;           // [max_B, 8] float
  DeviceBuffer d_topk_ids;         // [max_B, 8] int32
  DeviceBuffer d_expert_counts;    // [E] int32
  DeviceBuffer d_expert_offsets;   // [E + 1] int32
  DeviceBuffer d_gather_indices;   // [8 * max_B] int32
  DeviceBuffer d_tile_queue;       // [moe_tile_capacity(max_B, E)] TileDesc
  DeviceBuffer d_total_tiles;      // [1] int32
  DeviceBuffer d_grouped_tok_ids;  // [8 * max_B] int32
  DeviceBuffer d_grouped_w;        // [8 * max_B] float
  DeviceBuffer d_accum_f32;        // [max_B, H] float
  DeviceBuffer d_expert_io;        // [max_B, H] __half
  DeviceBuffer d_expert_gu;        // [max_B, 2*I] __half
  DeviceBuffer d_expert_act;       // [max_B, I] __half
  DeviceBuffer d_w4a16_ws;         // max Split-K workspace across m in [1, max_B]

  // Padded scratch (d_padded_io aliases padded_in and padded_out)
  DeviceBuffer d_padded_io;        // [E, max_m_pad, H] __half
  DeviceBuffer d_padded_gu;        // [E, max_m_pad, 2*I] __half
  DeviceBuffer d_padded_act;       // [E, max_m_pad, I] __half

  // Pre-allocated pinned & host buffers for Phase 2 naive loop
  PinnedBuffer h_topk_ids_pin;
  PinnedBuffer h_topk_w_pin;
  PinnedBuffer h_grouped_tok_ids_pin;
  PinnedBuffer h_grouped_w_pin;
  std::vector<std::int32_t> h_counts;
  std::vector<std::int32_t> h_offsets;
  std::vector<std::int32_t> h_cursor;

  ModelContext(const ModelSpec& model_spec, int max_batch, int max_m_pad, int sm_count,
               bool alloc_baselines, bool alloc_padded, cudaStream_t stream)
      : spec(model_spec),
        gu_shape(compute_w4a16_packed_shape(2 * model_spec.intermediate, model_spec.hidden,
                                            kW4A16GroupSize)),
        dn_shape(compute_w4a16_packed_shape(model_spec.hidden, model_spec.intermediate,
                                            kW4A16GroupSize)) {
    const std::size_t e = static_cast<std::size_t>(spec.experts);
    const std::size_t h = static_cast<std::size_t>(spec.hidden);
    const std::size_t inter = static_cast<std::size_t>(spec.intermediate);
    const std::size_t max_b = static_cast<std::size_t>(max_batch);

    // 1. Router weight [E, H]
    const auto h_router =
        build_router_weight_f16(spec.experts, spec.hidden, 0xA511E9B3u ^ spec.model_seed);
    d_router_w.allocate(h_router.size() * sizeof(__half));
    d_router_w.copy_from_host_async(h_router.data(), d_router_w.size_bytes(), stream);

    // 2. Stacked W4A16 weights (gate_up + down)
    const std::size_t gu_q_total = e * static_cast<std::size_t>(gu_shape.qweight_words);
    const std::size_t gu_s_total = e * static_cast<std::size_t>(gu_shape.scales_elems);
    const std::size_t gu_z_total = e * static_cast<std::size_t>(gu_shape.zeros_words);
    d_gu_q.allocate(gu_q_total * sizeof(std::uint32_t));
    d_gu_s.allocate(gu_s_total * sizeof(__half));
    launch_fill_words(d_gu_q.data_as<std::uint32_t>(), gu_q_total, 3501u + spec.model_seed, stream);
    launch_fill_scales(d_gu_s.data_as<__half>(), gu_s_total, 3502u + spec.model_seed, stream);
    if (spec.asym) {
      d_gu_z.allocate(gu_z_total * sizeof(std::uint32_t));
      launch_fill_zeros(d_gu_z.data_as<std::uint32_t>(), gu_z_total, 3503u + spec.model_seed,
                        stream);
    }

    const std::size_t dn_q_total = e * static_cast<std::size_t>(dn_shape.qweight_words);
    const std::size_t dn_s_total = e * static_cast<std::size_t>(dn_shape.scales_elems);
    const std::size_t dn_z_total = e * static_cast<std::size_t>(dn_shape.zeros_words);
    d_dn_q.allocate(dn_q_total * sizeof(std::uint32_t));
    d_dn_s.allocate(dn_s_total * sizeof(__half));
    launch_fill_words(d_dn_q.data_as<std::uint32_t>(), dn_q_total, 3511u + spec.model_seed, stream);
    launch_fill_scales(d_dn_s.data_as<__half>(), dn_s_total, 3512u + spec.model_seed, stream);
    if (spec.asym) {
      d_dn_z.allocate(dn_z_total * sizeof(std::uint32_t));
      launch_fill_zeros(d_dn_z.data_as<std::uint32_t>(), dn_z_total, 3513u + spec.model_seed,
                        stream);
    }

    // 3. Input / output & 4-stage forward workspace
    d_x.allocate(max_b * h * sizeof(__half));
    d_out.allocate(max_b * h * sizeof(__half));
    const std::size_t ws_det = moe_w4a16_forward_workspace_bytes(
        max_batch, spec.experts, spec.hidden, spec.intermediate, MoeDownReduceMode::kDeterministic);
    const std::size_t ws_atm = moe_w4a16_forward_workspace_bytes(
        max_batch, spec.experts, spec.hidden, spec.intermediate, MoeDownReduceMode::kAtomic);
    d_fwd_ws.allocate((std::max)(ws_det, ws_atm));

    // 4. Stage 1/2 verification buffers (also reused by padded baselines)
    const std::size_t max_assign = max_b * static_cast<std::size_t>(kTopK);
    const int max_cap = moe_tile_capacity(max_batch, spec.experts);
    d_topk_w.allocate(max_assign * sizeof(float));
    d_topk_ids.allocate(max_assign * sizeof(std::int32_t));
    d_expert_counts.allocate(e * sizeof(std::int32_t));
    d_expert_offsets.allocate((e + 1) * sizeof(std::int32_t));
    d_gather_indices.allocate(max_assign * sizeof(std::int32_t));
    d_tile_queue.allocate(static_cast<std::size_t>(max_cap) * sizeof(TileDesc));
    d_total_tiles.allocate(sizeof(std::int32_t));

    if (alloc_baselines) {
      // 5. Phase 2 naive buffers
      d_router_logits.allocate(max_b * e * sizeof(__half));
      d_grouped_tok_ids.allocate(max_assign * sizeof(std::int32_t));
      d_grouped_w.allocate(max_assign * sizeof(float));
      d_accum_f32.allocate(max_b * h * sizeof(float));
      d_expert_io.allocate(max_b * h * sizeof(__half));
      d_expert_gu.allocate(max_b * (2 * inter) * sizeof(__half));
      d_expert_act.allocate(max_b * inter * sizeof(__half));

      std::size_t max_w4a16_ws = 0;
      for (int m = 1; m <= max_batch; ++m) {
        max_w4a16_ws = (std::max)(
            max_w4a16_ws,
            w4a16_gemm_workspace_bytes(m, 2 * spec.intermediate, spec.hidden, kW4A16GroupSize, 0,
                                       sm_count));
        max_w4a16_ws = (std::max)(
            max_w4a16_ws,
            w4a16_gemm_workspace_bytes(m, spec.hidden, spec.intermediate, kW4A16GroupSize, 0,
                                       sm_count));
      }
      if (max_w4a16_ws > 0) {
        d_w4a16_ws.allocate(max_w4a16_ws);
      }

      h_topk_ids_pin.allocate(max_assign * sizeof(std::int32_t));
      h_topk_w_pin.allocate(max_assign * sizeof(float));
      h_grouped_tok_ids_pin.allocate(max_assign * sizeof(std::int32_t));
      h_grouped_w_pin.allocate(max_assign * sizeof(float));
      h_counts.assign(e, 0);
      h_offsets.assign(e + 1, 0);
      h_cursor.assign(e, 0);

    }

    if (alloc_padded) {
      // 6. Padded scratch buffers (sized to actual max_m_pad <= 256; padded_out aliases padded_in)
      const std::size_t mp = static_cast<std::size_t>((std::max)(max_m_pad, 1));
      d_padded_io.allocate(e * mp * h * sizeof(__half));
      d_padded_gu.allocate(e * mp * (2 * inter) * sizeof(__half));
      d_padded_act.allocate(e * mp * inter * sizeof(__half));

      // 7. Pre-dequantized FP16 weights for padded_batched_fp16
      d_gu_fp16.allocate(e * (2 * inter) * h * sizeof(__half));
      d_dn_fp16.allocate(e * h * inter * sizeof(__half));
      for (int exp = 0; exp < spec.experts; ++exp) {
        const std::size_t eu = static_cast<std::size_t>(exp);
        launch_w4a16_dequant_f16(
            d_gu_q.data_as<std::uint32_t>() + eu * static_cast<std::size_t>(gu_shape.qweight_words),
            d_gu_s.data_as<__half>() + eu * static_cast<std::size_t>(gu_shape.scales_elems),
            spec.asym ? (d_gu_z.data_as<std::uint32_t>() +
                         eu * static_cast<std::size_t>(gu_shape.zeros_words))
                      : nullptr,
            d_gu_fp16.data_as<__half>() + eu * (2 * inter) * h, 2 * spec.intermediate, spec.hidden,
            kW4A16GroupSize, spec.asym, stream);
        launch_w4a16_dequant_f16(
            d_dn_q.data_as<std::uint32_t>() + eu * static_cast<std::size_t>(dn_shape.qweight_words),
            d_dn_s.data_as<__half>() + eu * static_cast<std::size_t>(dn_shape.scales_elems),
            spec.asym ? (d_dn_z.data_as<std::uint32_t>() +
                         eu * static_cast<std::size_t>(dn_shape.zeros_words))
                      : nullptr,
            d_dn_fp16.data_as<__half>() + eu * h * inter, spec.hidden, spec.intermediate,
            kW4A16GroupSize, spec.asym, stream);
      }
    }

    BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  MoeW4A16Forward make_forward_args(int tokens, MoeDownReduceMode mode) {
    MoeW4A16Forward args{};
    args.hidden_states = d_x.data_as<__half>();
    args.router_weight = d_router_w.data_as<__half>();
    args.gate_up_qweight = d_gu_q.data_as<std::uint32_t>();
    args.gate_up_scales = d_gu_s.data_as<__half>();
    args.gate_up_zeros = spec.asym ? d_gu_z.data_as<std::uint32_t>() : nullptr;
    args.down_qweight = d_dn_q.data_as<std::uint32_t>();
    args.down_scales = d_dn_s.data_as<__half>();
    args.down_zeros = spec.asym ? d_dn_z.data_as<std::uint32_t>() : nullptr;
    args.out = d_out.data_as<__half>();
    args.workspace = d_fwd_ws.data();
    args.workspace_bytes = d_fwd_ws.size_bytes();
    args.tokens = tokens;
    args.experts = spec.experts;
    args.hidden = spec.hidden;
    args.intermediate = spec.intermediate;
    args.norm_topk_prob = spec.norm_topk_prob;
    args.mode = mode;
    return args;
  }

  void run_phase2_naive_w4a16(cublasHandle_t cublas, int tokens, cudaStream_t stream) {
    const int e_cnt = spec.experts;
    const int h = spec.hidden;
    const int inter = spec.intermediate;
    const int assign = tokens * kTopK;

    // 1. Router GEMM + Top-k softmax + D2H + host sync
    launch_cublas_linear_f16(cublas, d_x.data_as<__half>(), d_router_w.data_as<__half>(), nullptr,
                             d_router_logits.data_as<__half>(), tokens, e_cnt, h, stream);
    launch_ref_topk_softmax_f16(d_router_logits.data_as<__half>(), d_topk_w.data_as<float>(),
                                d_topk_ids.data_as<std::int32_t>(), tokens, e_cnt, kTopK,
                                spec.norm_topk_prob, stream);

    auto* h_ids = h_topk_ids_pin.data_as<std::int32_t>();
    auto* h_w = h_topk_w_pin.data_as<float>();
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(h_ids, d_topk_ids.data(),
                                      static_cast<std::size_t>(assign) * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToHost, stream));
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(h_w, d_topk_w.data(),
                                      static_cast<std::size_t>(assign) * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(stream));

    // 2. Host CSR bucketing (zero heap allocations)
    std::fill_n(h_counts.begin(), static_cast<std::size_t>(e_cnt), 0);
    for (int i = 0; i < assign; ++i) {
      const int e = h_ids[i];
      BARYTE_CHECK(e >= 0 && e < e_cnt, "phase2_naive_w4a16: topk_id out of range");
      ++h_counts[static_cast<std::size_t>(e)];
    }
    h_offsets[0] = 0;
    for (int e = 0; e < e_cnt; ++e) {
      h_offsets[static_cast<std::size_t>(e + 1)] =
          h_offsets[static_cast<std::size_t>(e)] + h_counts[static_cast<std::size_t>(e)];
    }
    std::fill_n(h_cursor.begin(), static_cast<std::size_t>(e_cnt), 0);
    auto* h_g_tok = h_grouped_tok_ids_pin.data_as<std::int32_t>();
    auto* h_g_w = h_grouped_w_pin.data_as<float>();
    for (int t = 0; t < tokens; ++t) {
      const int base = t * kTopK;
      for (int k = 0; k < kTopK; ++k) {
        const int idx = base + k;
        const std::size_t e = static_cast<std::size_t>(h_ids[idx]);
        const int dst = h_offsets[e] + h_cursor[e]++;
        h_g_tok[dst] = t;
        h_g_w[dst] = h_w[idx];
      }
    }

    // 3. H2D grouped routing + zero FP32 accum
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(d_grouped_tok_ids.data(), h_g_tok,
                                      static_cast<std::size_t>(assign) * sizeof(std::int32_t),
                                      cudaMemcpyHostToDevice, stream));
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(d_grouped_w.data(), h_g_w,
                                      static_cast<std::size_t>(assign) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    BARYTE_CUDA_CHECK(
        cudaMemsetAsync(d_accum_f32.data(), 0,
                        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(h) *
                            sizeof(float),
                        stream));

    // 4. Per-expert loop (exact Phase 2 transformer_layer.cu sequence)
    const auto* gu_q_base = d_gu_q.data_as<std::uint32_t>();
    const auto* gu_s_base = d_gu_s.data_as<__half>();
    const auto* gu_z_base = spec.asym ? d_gu_z.data_as<std::uint32_t>() : nullptr;
    const auto* dn_q_base = d_dn_q.data_as<std::uint32_t>();
    const auto* dn_s_base = d_dn_s.data_as<__half>();
    const auto* dn_z_base = spec.asym ? d_dn_z.data_as<std::uint32_t>() : nullptr;

    for (int e = 0; e < e_cnt; ++e) {
      const int count = h_counts[static_cast<std::size_t>(e)];
      if (count == 0) {
        continue;
      }
      const int start = h_offsets[static_cast<std::size_t>(e)];
      const std::size_t eu = static_cast<std::size_t>(e);
      const std::int32_t* tok_ptr = d_grouped_tok_ids.data_as<std::int32_t>() + start;
      const float* w_ptr = d_grouped_w.data_as<float>() + start;

      launch_ref_moe_gather_f16(d_x.data_as<__half>(), tok_ptr, d_expert_io.data_as<__half>(),
                                count, h, stream);
      launch_w4a16_linear(
          d_expert_io.data_as<__half>(),
          gu_q_base + eu * static_cast<std::size_t>(gu_shape.qweight_words),
          gu_s_base + eu * static_cast<std::size_t>(gu_shape.scales_elems),
          spec.asym ? (gu_z_base + eu * static_cast<std::size_t>(gu_shape.zeros_words)) : nullptr,
          nullptr, d_expert_gu.data_as<__half>(), count, 2 * inter, h, kW4A16GroupSize, spec.asym,
          d_w4a16_ws.data(), d_w4a16_ws.size_bytes(), stream);
      launch_swiglu_interleaved_f16(d_expert_gu.data_as<__half>(), d_expert_act.data_as<__half>(),
                                    count, inter, stream);
      launch_w4a16_linear(
          d_expert_act.data_as<__half>(),
          dn_q_base + eu * static_cast<std::size_t>(dn_shape.qweight_words),
          dn_s_base + eu * static_cast<std::size_t>(dn_shape.scales_elems),
          spec.asym ? (dn_z_base + eu * static_cast<std::size_t>(dn_shape.zeros_words)) : nullptr,
          nullptr, d_expert_io.data_as<__half>(), count, h, inter, kW4A16GroupSize, spec.asym,
          d_w4a16_ws.data(), d_w4a16_ws.size_bytes(), stream);
      launch_ref_moe_scatter_add_f16_to_f32(d_expert_io.data_as<__half>(), tok_ptr, w_ptr,
                                            d_accum_f32.data_as<float>(), count, h, stream);
    }

    launch_cast_f32_to_f16(d_accum_f32.data_as<float>(), d_out.data_as<__half>(),
                           static_cast<std::int64_t>(tokens) * h, stream);
  }

  void run_padded_w4a16(int tokens, int m_pad, cudaStream_t stream) {
    const int e_cnt = spec.experts;
    const int h = spec.hidden;
    const int inter = spec.intermediate;

    // 1. Fast GPU Stage 1 + Stage 2 routing & grouping (zero host sync; optimistic exact M_pad)
    launch_moe_router_topk_f16(d_x.data_as<__half>(), d_router_w.data_as<__half>(),
                               d_topk_w.data_as<float>(), d_topk_ids.data_as<std::int32_t>(),
                               d_expert_counts.data_as<std::int32_t>(), tokens, h, e_cnt,
                               spec.norm_topk_prob, stream);
    launch_moe_align_plan(d_topk_ids.data_as<std::int32_t>(),
                          d_expert_counts.data_as<std::int32_t>(),
                          d_expert_offsets.data_as<std::int32_t>(),
                          d_gather_indices.data_as<std::int32_t>(),
                          d_tile_queue.data_as<TileDesc>(), d_total_tiles.data_as<std::int32_t>(),
                          tokens, e_cnt, stream);

    // 2. Pad all E experts into [E, M_pad, H] (zeros in pad rows)
    BARYTE_CHECK(h % 8 == 0, "run_padded_w4a16 requires hidden_size divisible by 8");
    BARYTE_CHECK(m_pad >= 1, "run_padded_w4a16 requires m_pad >= 1");
    const int hidden_vec8 = h / 8;
    padded_gather_f16_kernel<<<dim3(static_cast<unsigned int>(m_pad),
                                    static_cast<unsigned int>(e_cnt)),
                               kHelperBlock, 0, stream>>>(
        d_x.data_as<uint4>(), d_expert_offsets.data_as<std::int32_t>(),
        d_gather_indices.data_as<std::int32_t>(), d_padded_io.data_as<uint4>(), m_pad, hidden_vec8);
    BARYTE_CUDA_CHECK_LAST();

    // 3. Gate+Up W4A16 across ALL E experts at M_pad
    const auto* gu_q_base = d_gu_q.data_as<std::uint32_t>();
    const auto* gu_s_base = d_gu_s.data_as<__half>();
    const auto* gu_z_base = spec.asym ? d_gu_z.data_as<std::uint32_t>() : nullptr;
    const auto* dn_q_base = d_dn_q.data_as<std::uint32_t>();
    const auto* dn_s_base = d_dn_s.data_as<__half>();
    const auto* dn_z_base = spec.asym ? d_dn_z.data_as<std::uint32_t>() : nullptr;

    const std::size_t in_stride = static_cast<std::size_t>(m_pad) * static_cast<std::size_t>(h);
    const std::size_t gu_stride =
        static_cast<std::size_t>(m_pad) * static_cast<std::size_t>(2 * inter);
    const std::size_t act_stride =
        static_cast<std::size_t>(m_pad) * static_cast<std::size_t>(inter);

    for (int e = 0; e < e_cnt; ++e) {
      const std::size_t eu = static_cast<std::size_t>(e);
      launch_w4a16_linear(
          d_padded_io.data_as<__half>() + eu * in_stride,
          gu_q_base + eu * static_cast<std::size_t>(gu_shape.qweight_words),
          gu_s_base + eu * static_cast<std::size_t>(gu_shape.scales_elems),
          spec.asym ? (gu_z_base + eu * static_cast<std::size_t>(gu_shape.zeros_words)) : nullptr,
          nullptr, d_padded_gu.data_as<__half>() + eu * gu_stride, m_pad, 2 * inter, h,
          kW4A16GroupSize, spec.asym, d_w4a16_ws.data(), d_w4a16_ws.size_bytes(), stream);
    }

    // 4. Single fused SwiGLU launch across all E * M_pad rows
    launch_swiglu_interleaved_f16(d_padded_gu.data_as<__half>(), d_padded_act.data_as<__half>(),
                                  static_cast<std::int64_t>(e_cnt) * m_pad, inter, stream);

    // 5. Down W4A16 across ALL E experts (output aliases dead d_padded_io)
    for (int e = 0; e < e_cnt; ++e) {
      const std::size_t eu = static_cast<std::size_t>(e);
      launch_w4a16_linear(
          d_padded_act.data_as<__half>() + eu * act_stride,
          dn_q_base + eu * static_cast<std::size_t>(dn_shape.qweight_words),
          dn_s_base + eu * static_cast<std::size_t>(dn_shape.scales_elems),
          spec.asym ? (dn_z_base + eu * static_cast<std::size_t>(dn_shape.zeros_words)) : nullptr,
          nullptr, d_padded_io.data_as<__half>() + eu * in_stride, m_pad, h, inter, kW4A16GroupSize,
          spec.asym, d_w4a16_ws.data(), d_w4a16_ws.size_bytes(), stream);
    }

    // 6. Unpad weighted scatter-reduce of live rows + FP16 cast
    BARYTE_CUDA_CHECK(
        cudaMemsetAsync(d_accum_f32.data(), 0,
                        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(h) *
                            sizeof(float),
                        stream));
    padded_scatter_add_f16_to_f32_kernel<<<
        dim3(static_cast<unsigned int>((h + kHelperBlock - 1) / kHelperBlock),
             static_cast<unsigned int>(e_cnt)),
        kHelperBlock, 0, stream>>>(
        d_padded_io.data_as<__half>(), d_expert_offsets.data_as<std::int32_t>(),
        d_gather_indices.data_as<std::int32_t>(), d_topk_w.data_as<float>(),
        d_accum_f32.data_as<float>(), m_pad, h);
    BARYTE_CUDA_CHECK_LAST();
    launch_cast_f32_to_f16(d_accum_f32.data_as<float>(), d_out.data_as<__half>(),
                           static_cast<std::int64_t>(tokens) * h, stream);
  }

  void run_padded_batched_fp16(cublasHandle_t cublas, int tokens, int m_pad, cudaStream_t stream) {
    const int e_cnt = spec.experts;
    const int h = spec.hidden;
    const int inter = spec.intermediate;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // 1. Fast GPU Stage 1 + Stage 2 routing & grouping
    launch_moe_router_topk_f16(d_x.data_as<__half>(), d_router_w.data_as<__half>(),
                               d_topk_w.data_as<float>(), d_topk_ids.data_as<std::int32_t>(),
                               d_expert_counts.data_as<std::int32_t>(), tokens, h, e_cnt,
                               spec.norm_topk_prob, stream);
    launch_moe_align_plan(d_topk_ids.data_as<std::int32_t>(),
                          d_expert_counts.data_as<std::int32_t>(),
                          d_expert_offsets.data_as<std::int32_t>(),
                          d_gather_indices.data_as<std::int32_t>(),
                          d_tile_queue.data_as<TileDesc>(), d_total_tiles.data_as<std::int32_t>(),
                          tokens, e_cnt, stream);

    // 2. Pad all E experts into [E, M_pad, H]
    BARYTE_CHECK(h % 8 == 0, "run_padded_batched_fp16 requires hidden_size divisible by 8");
    BARYTE_CHECK(m_pad >= 1, "run_padded_batched_fp16 requires m_pad >= 1");
    const int hidden_vec8 = h / 8;
    padded_gather_f16_kernel<<<dim3(static_cast<unsigned int>(m_pad),
                                    static_cast<unsigned int>(e_cnt)),
                               kHelperBlock, 0, stream>>>(
        d_x.data_as<uint4>(), d_expert_offsets.data_as<std::int32_t>(),
        d_gather_indices.data_as<std::int32_t>(), d_padded_io.data_as<uint4>(), m_pad, hidden_vec8);
    BARYTE_CUDA_CHECK_LAST();

    // 3. Single strided-batched cuBLAS FP16 GEMM for gate_up:
    //    Row-major C_e[M_pad, 2*I] = A_e[M_pad, H] @ W_e[2*I, H]^T
    BARYTE_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    BARYTE_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * inter, m_pad, h, &alpha, d_gu_fp16.data_as<__half>(),
        CUDA_R_16F, h, static_cast<long long>(2 * inter) * h, d_padded_io.data_as<__half>(),
        CUDA_R_16F, h, static_cast<long long>(m_pad) * h, &beta, d_padded_gu.data_as<__half>(),
        CUDA_R_16F, 2 * inter, static_cast<long long>(m_pad) * (2 * inter), e_cnt,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 4. Single fused SwiGLU launch across all E * M_pad rows
    launch_swiglu_interleaved_f16(d_padded_gu.data_as<__half>(), d_padded_act.data_as<__half>(),
                                  static_cast<std::int64_t>(e_cnt) * m_pad, inter, stream);

    // 5. Single strided-batched cuBLAS FP16 GEMM for down (writes into dead d_padded_io):
    //    Row-major C_e[M_pad, H] = A_e[M_pad, I] @ W_e[H, I]^T
    BARYTE_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, h, m_pad, inter, &alpha, d_dn_fp16.data_as<__half>(),
        CUDA_R_16F, inter, static_cast<long long>(h) * inter, d_padded_act.data_as<__half>(),
        CUDA_R_16F, inter, static_cast<long long>(m_pad) * inter, &beta,
        d_padded_io.data_as<__half>(), CUDA_R_16F, h, static_cast<long long>(m_pad) * h, e_cnt,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 6. Unpad weighted scatter-reduce of live rows + FP16 cast
    BARYTE_CUDA_CHECK(
        cudaMemsetAsync(d_accum_f32.data(), 0,
                        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(h) *
                            sizeof(float),
                        stream));
    padded_scatter_add_f16_to_f32_kernel<<<
        dim3(static_cast<unsigned int>((h + kHelperBlock - 1) / kHelperBlock),
             static_cast<unsigned int>(e_cnt)),
        kHelperBlock, 0, stream>>>(
        d_padded_io.data_as<__half>(), d_expert_offsets.data_as<std::int32_t>(),
        d_gather_indices.data_as<std::int32_t>(), d_topk_w.data_as<float>(),
        d_accum_f32.data_as<float>(), m_pad, h);
    BARYTE_CUDA_CHECK_LAST();
    launch_cast_f32_to_f16(d_accum_f32.data_as<float>(), d_out.data_as<__half>(),
                           static_cast<std::int64_t>(tokens) * h, stream);
  }
};

// ---------------------------------------------------------------------------
// Shape plan builders (real audit layers + synthetic Zipf & collapse)
// ---------------------------------------------------------------------------

// Top-8 routes with exactly these expert counts. Each token takes the eight experts with the most
// assignments left, which always works out for counts that came from top-8 routing.
std::vector<std::int32_t> routes_from_counts(std::vector<int> counts, int tokens,
                                             std::uint32_t seed) {
  std::vector<std::int32_t> experts(counts.size()), order(static_cast<std::size_t>(tokens));
  std::iota(experts.begin(), experts.end(), 0);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 rng(seed);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * kTopK);
  for (const int t : order) {
    std::partial_sort(experts.begin(), experts.begin() + kTopK, experts.end(),
                      [&](int a, int b) { return counts[a] != counts[b] ? counts[a] > counts[b] : a < b; });
    for (int k = 0; k < kTopK; ++k) {
      BARYTE_CHECK(--counts[experts[k]] >= 0, "Expert counts do not come from top-8 routing");
      ids[static_cast<std::size_t>(t) * kTopK + k] = experts[k];
    }
  }
  BARYTE_CHECK(std::all_of(counts.begin(), counts.end(), [](int c) { return c == 0; }),
               "Expert counts do not add up to eight per token");
  return ids;
}

std::vector<ShapePlan> build_shapes_for_model(const ModelSpec& model, const CliOptions& opts) {
  std::vector<ShapePlan> shapes;
  const std::filesystem::path audit_path =
      std::filesystem::path(opts.audit_dir) / model.audit_filename;

  auto add_shape = [&](const std::string& suite, const std::string& regime, int b,
                       std::vector<std::int32_t> target_ids, std::uint32_t x_seed) {
    ShapePlan sp{};
    sp.suite = suite;
    sp.regime = regime;
    sp.batch_size = b;
    sp.stats = compute_routing_stats(target_ids, b, model.experts);
    sp.h_x = build_routed_hidden_f16(target_ids, b, model.experts, model.hidden, x_seed);
    sp.target_ids = std::move(target_ids);
    shapes.push_back(std::move(sp));
  };

  if (opts.suite_filter == "chunks") {
    // One `layer,tokens,count_0,...` row per prefill chunk of a real prompt.
    std::ifstream in(opts.counts_path);
    BARYTE_CHECK(in.is_open(), "Cannot open --counts file: " + opts.counts_path);
    for (std::string line; std::getline(in, line);) {
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream fields(line);
      int layer = 0, tokens = 0;
      std::vector<int> counts(static_cast<std::size_t>(model.experts));
      fields >> layer >> tokens;
      for (int& c : counts) fields >> c;
      BARYTE_CHECK(static_cast<bool>(fields) && tokens > 0, "Malformed --counts row: " + line);
      add_shape("chunks", "real_L" + std::to_string(layer), tokens,
                routes_from_counts(counts, tokens, static_cast<std::uint32_t>(layer * 8191 + tokens)),
                static_cast<std::uint32_t>(0xC4A7u + layer * 131 + tokens));
    }
    BARYTE_CHECK(!shapes.empty(), "--counts file is empty");
    return shapes;
  }

  const bool want_real = (opts.suite_filter == "all" || opts.suite_filter == "real");
  const bool want_zipf = (opts.suite_filter == "all" || opts.suite_filter == "zipf");

  if (opts.profile) {
    // Key SM89 ncu profile shapes: real_med at B in {1, 16, 64, 256}
    const int med_layer = (model.name == "olmoe") ? 12 : 36;
    const std::string med_name = (model.name == "olmoe") ? "real_L12_med" : "real_L36_med";
    const auto probs = load_real_expert_probs(audit_path, med_layer, model.experts);
    for (int b : {1, 16, 64, 256}) {
      const std::uint64_t route_seed = make_real_route_seed(model.experts, med_layer, b);
      auto ids = sample_weighted_topk_without_replacement(probs, b, route_seed);
      add_shape("real", med_name, b, std::move(ids),
                static_cast<std::uint32_t>(route_seed ^ 0x51F2A3C7u));
    }
    return shapes;
  }

  if (opts.smoke) {
    if (want_real) {
      const int med_layer = (model.name == "olmoe") ? 12 : 36;
      const std::string med_name = (model.name == "olmoe") ? "real_L12_med" : "real_L36_med";
      const auto probs = load_real_expert_probs(audit_path, med_layer, model.experts);
      for (int b : {1, 16}) {
        const std::uint64_t route_seed = make_real_route_seed(model.experts, med_layer, b);
        auto ids = sample_weighted_topk_without_replacement(probs, b, route_seed);
        add_shape("real", med_name, b, std::move(ids),
                  static_cast<std::uint32_t>(route_seed ^ 0x51F2A3C7u));
      }
    }
    if (want_zipf) {
      const int b = 16;
      auto ids = make_collapse_routes(b);
      add_shape("zipf", "collapse", b, std::move(ids),
                0xC011A95Eu ^ model.model_seed ^ static_cast<std::uint32_t>(b));
    }
    return shapes;
  }

  if (want_real) {
    struct RealRegime {
      std::string label;
      int layer;
      std::vector<int> batches;
    };
    std::vector<RealRegime> regimes;
    if (model.name == "olmoe") {
      regimes.push_back({"real_L12_med", 12, {1, 4, 8, 16, 32, 64, 128, 256}});
      regimes.push_back({"real_L6_max", 6, {1, 4, 8, 16, 32, 64, 128, 256}});
      regimes.push_back({"real_L3_min", 3, {16, 32, 64, 128, 256}});
    } else {
      regimes.push_back({"real_L36_med", 36, {1, 4, 8, 16, 32, 64, 128, 256}});
      regimes.push_back({"real_L30_max", 30, {1, 4, 8, 16, 32, 64, 128, 256}});
      regimes.push_back({"real_L0_min", 0, {16, 32, 64, 128, 256}});
    }

    for (const auto& reg : regimes) {
      const auto probs = load_real_expert_probs(audit_path, reg.layer, model.experts);
      for (int b : reg.batches) {
        const std::uint64_t route_seed = make_real_route_seed(model.experts, reg.layer, b);
        auto ids = sample_weighted_topk_without_replacement(probs, b, route_seed);
        add_shape("real", reg.label, b, std::move(ids),
                  static_cast<std::uint32_t>(route_seed ^ 0x51F2A3C7u));
      }
    }
  }

  if (want_zipf) {
    struct ZipfSpec {
      std::string label;
      double s;
    };
    const std::vector<ZipfSpec> zipfs = {
        {"zipf_s0.0", 0.0}, {"zipf_s0.5", 0.5}, {"zipf_s1.0", 1.0},
        {"zipf_s1.5", 1.5}, {"zipf_s2.0", 2.0},
    };
    const std::vector<int> zipf_batches = {1, 8, 16, 32, 64, 128, 256};

    for (const auto& z : zipfs) {
      const auto probs = make_zipf_probs(model.experts, z.s);
      for (int b : zipf_batches) {
        const std::uint64_t route_seed = make_zipf_route_seed(model.experts, z.s, b);
        auto ids = sample_weighted_topk_without_replacement(probs, b, route_seed);
        add_shape("zipf", z.label, b, std::move(ids),
                  static_cast<std::uint32_t>(route_seed ^ 0x7A3D19B5u));
      }
    }
    for (int b : zipf_batches) {
      auto ids = make_collapse_routes(b);
      add_shape("zipf", "collapse", b, std::move(ids),
                0xC011A95Eu ^ model.model_seed ^ static_cast<std::uint32_t>(b * 37));
    }
  }

  return shapes;
}

// ---------------------------------------------------------------------------
// JSON serialization matching exact D3.5 crossover study schema
// ---------------------------------------------------------------------------

std::string escape_json_str(const std::string& input) {
  std::ostringstream oss;
  for (const char ch : input) {
    switch (ch) {
      case '"':
        oss << "\\\"";
        break;
      case '\\':
        oss << "\\\\";
        break;
      case '\n':
        oss << "\\n";
        break;
      case '\r':
        oss << "\\r";
        break;
      case '\t':
        oss << "\\t";
        break;
      default:
        oss << ch;
        break;
    }
  }
  return oss.str();
}

std::string format_crossover_json(const RooflineSpec& spec,
                                  const std::vector<ReadControlRecord>& controls,
                                  const std::vector<CaseRecord>& records) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(6);
  oss << "{\n";
  oss << "  \"device\": {\n";
  oss << "    \"name\": \"" << escape_json_str(spec.device_name) << "\",\n";
  oss << "    \"compute_major\": " << spec.compute_major << ",\n";
  oss << "    \"compute_minor\": " << spec.compute_minor << ",\n";
  oss << "    \"sm_count\": " << spec.multiprocessor_count << ",\n";
  oss << "    \"l2_cache_bytes\": " << spec.l2_cache_bytes << ",\n";
  oss << "    \"peak_dram_bw_gbps\": " << spec.peak_dram_bw_gbps << ",\n";
  oss << "    \"peak_fp16_tc_fp32_acc_tflops\": " << spec.peak_fp16_tc_fp32_acc_tflops << "\n";
  oss << "  },\n";

  oss << "  \"read_controls\": [\n";
  for (std::size_t i = 0; i < controls.size(); ++i) {
    const auto& rc = controls[i];
    oss << "    {\n";
    oss << "      \"label\": \"" << escape_json_str(rc.label) << "\",\n";
    oss << "      \"bytes\": " << rc.bytes << ",\n";
    oss << "      \"median_ms\": " << rc.median_ms << ",\n";
    oss << "      \"p95_ms\": " << rc.p95_ms << ",\n";
    oss << "      \"achieved_bw_gbps\": " << rc.achieved_bw_gbps << "\n";
    oss << "    }" << (i + 1 < controls.size() ? "," : "") << "\n";
  }
  oss << "  ],\n";

  oss << "  \"cases\": [\n";
  for (std::size_t i = 0; i < records.size(); ++i) {
    const auto& r = records[i];
    oss << "    {\n";
    oss << "      \"model\": \"" << escape_json_str(r.model) << "\",\n";
    oss << "      \"experts\": " << r.experts << ",\n";
    oss << "      \"hidden\": " << r.hidden << ",\n";
    oss << "      \"intermediate\": " << r.intermediate << ",\n";
    oss << "      \"asym\": " << (r.asym ? "true" : "false") << ",\n";
    oss << "      \"norm_topk_prob\": " << (r.norm_topk_prob ? "true" : "false") << ",\n";
    oss << "      \"suite\": \"" << escape_json_str(r.suite) << "\",\n";
    oss << "      \"regime\": \"" << escape_json_str(r.regime) << "\",\n";
    oss << "      \"batch_size\": " << r.batch_size << ",\n";
    oss << "      \"active_experts\": " << r.stats.active_experts << ",\n";
    oss << "      \"tallest_bucket\": " << r.stats.tallest_bucket << ",\n";
    oss << "      \"mean_bucket\": " << r.stats.mean_bucket << ",\n";
    oss << "      \"live_tiles\": " << r.stats.live_tiles << ",\n";
    oss << "      \"pad_waste_ratio\": " << r.stats.pad_waste_ratio << ",\n";
    oss << "      \"method\": \"" << escape_json_str(r.method) << "\",\n";
    oss << "      \"eval_order\": " << r.eval_order << ",\n";
    oss << "      \"bytes_moved\": " << r.bytes_moved << ",\n";
    oss << "      \"flops\": " << r.flops << ",\n";
    oss << "      \"median_ms\": " << r.median_ms << ",\n";
    oss << "      \"p95_ms\": " << r.p95_ms << ",\n";
    oss << "      \"min_ms\": " << r.min_ms << ",\n";
    oss << "      \"mean_ms\": " << r.mean_ms << ",\n";
    oss << "      \"max_ms\": " << r.max_ms << ",\n";
    oss << "      \"achieved_bw_gbps\": " << r.achieved_bw_gbps << ",\n";
    oss << "      \"pct_peak_dram_bw\": " << r.pct_peak_dram_bw << ",\n";
    oss << "      \"achieved_tflops\": " << r.achieved_tflops << ",\n";
    oss << "      \"regime_bound\": \"" << escape_json_str(r.regime_bound) << "\",\n";
    oss << "      \"parity_max_rel_rmse\": " << r.parity.max_rel_rmse << ",\n";
    oss << "      \"parity_min_cos\": " << r.parity.min_cos << ",\n";
    oss << "      \"parity_ok\": " << (r.parity.ok ? "true" : "false") << "\n";
    oss << "    }" << (i + 1 < records.size() ? "," : "") << "\n";
  }
  oss << "  ]\n";
  oss << "}\n";
  return oss.str();
}

// ---------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------

void print_usage() {
  std::cerr << "Usage: baryte_bench_moe_crossover [options]\n"
            << "  --audit-dir <dir>         Directory containing audit JSONs (default: docs/profiling)\n"
            << "  --out <path>              Write JSON output to file instead of stdout\n"
            << "  --model olmoe|qwen3|all   Model filter (default: all)\n"
            << "  --suite real|zipf|all     Suite filter (default: all)\n"
            << "  --suite chunks --counts <csv>\n"
            << "                            Four-stage op vs Phase 2 on the expert counts of real prefill\n"
            << "                            chunks, from baryte_bench_chunked_prefill (one --model only)\n"
            << "  --warmup <int>            Warmup iterations per point (default: 8)\n"
            << "  --iters <int>             Measured L2-flushed samples per point (default: 31)\n"
            << "  --smoke                   Tiny fast subset (warmup=2, iters=5)\n"
            << "  --profile                 SM89 ncu profile subset (warmup=0, iters=1, unshuffled)\n"
            << "  --no-shuffle              Disable deterministic evaluation-order shuffling\n"
            << "  -h, --help                Show this help\n";
}

CliOptions parse_cli(int argc, char** argv) {
  CliOptions opts{};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string("Missing value for ") + flag);
      }
      return argv[++i];
    };
    if (arg == "--audit-dir") {
      opts.audit_dir = need_value("--audit-dir");
    } else if (arg == "--out") {
      opts.out_path = need_value("--out");
    } else if (arg == "--model") {
      opts.model_filter = need_value("--model");
      BARYTE_CHECK(opts.model_filter == "olmoe" || opts.model_filter == "qwen3" ||
                       opts.model_filter == "all",
                   "--model must be one of: olmoe, qwen3, all");
    } else if (arg == "--suite") {
      opts.suite_filter = need_value("--suite");
      BARYTE_CHECK(opts.suite_filter == "real" || opts.suite_filter == "zipf" ||
                       opts.suite_filter == "all" || opts.suite_filter == "chunks",
                   "--suite must be one of: real, zipf, all, chunks");
    } else if (arg == "--counts") {
      opts.counts_path = need_value("--counts");
    } else if (arg == "--warmup") {
      opts.warmup_iters = std::stoi(need_value("--warmup"));
      opts.warmup_overridden = true;
      BARYTE_CHECK(opts.warmup_iters >= 0, "--warmup must be >= 0");
    } else if (arg == "--iters") {
      opts.measure_iters = std::stoi(need_value("--iters"));
      opts.iters_overridden = true;
      BARYTE_CHECK(opts.measure_iters >= 1, "--iters must be >= 1");
    } else if (arg == "--smoke") {
      opts.smoke = true;
    } else if (arg == "--profile") {
      opts.profile = true;
    } else if (arg == "--no-shuffle") {
      opts.shuffle = false;
    } else if (arg == "-h" || arg == "--help") {
      print_usage();
      std::exit(0);
    } else {
      throw std::runtime_error("Unknown CLI option: " + arg);
    }
  }
  BARYTE_CHECK((opts.suite_filter == "chunks") == !opts.counts_path.empty(),
               "--suite chunks and --counts go together");
  BARYTE_CHECK(opts.suite_filter != "chunks" ||
                   (opts.model_filter != "all" && !opts.profile && !opts.smoke),
               "--suite chunks needs one --model and neither --profile nor --smoke");
  if (opts.profile) {
    if (!opts.warmup_overridden) {
      opts.warmup_iters = 0;
    }
    if (!opts.iters_overridden) {
      opts.measure_iters = 1;
    }
    opts.shuffle = false;
  } else if (opts.smoke) {
    if (!opts.warmup_overridden) {
      opts.warmup_iters = 2;
    }
    if (!opts.iters_overridden) {
      opts.measure_iters = 5;
    }
  }
  return opts;
}

ReadControlRecord measure_read_control(const std::string& label, int warmup, int iters,
                                       const RooflineSpec& spec, L2CacheFlusher& flusher,
                                       CudaStream& stream) {
  BenchConfig cfg{label, std::to_string(flusher.size_bytes()), warmup, iters, false,
                  flusher.size_bytes(), 0.0};
  const BenchResult res =
      run_benchmark(cfg, spec, flusher, stream, [&](cudaStream_t s) { flusher.flush(s); });
  ReadControlRecord rec{};
  rec.label = label;
  rec.bytes = flusher.size_bytes();
  rec.median_ms = res.median_ms;
  rec.p95_ms = res.p95_ms;
  rec.achieved_bw_gbps = res.roofline.achieved_bw_gbps;
  return rec;
}

// ---------------------------------------------------------------------------
// Run one complete model sweep (all buffers freed upon scope exit)
// ---------------------------------------------------------------------------

void run_model_sweep(const ModelSpec& model, std::uint32_t model_order, const CliOptions& opts,
                     const RooflineSpec& spec, L2CacheFlusher& flusher, CudaStream& stream,
                     CublasHandle& cublas, std::vector<ReadControlRecord>& read_controls,
                     std::vector<CaseRecord>& all_records) {
  std::vector<ShapePlan> shapes = build_shapes_for_model(model, opts);
  if (shapes.empty()) {
    return;
  }

  int max_batch = 1;
  int max_m_pad = 1;
  for (const auto& sp : shapes) {
    max_batch = (std::max)(max_batch, sp.batch_size);
    max_m_pad = (std::max)(max_m_pad, sp.stats.tallest_bucket);
  }

  const bool chunks = opts.suite_filter == "chunks";
  const std::vector<Method> methods =
      chunks ? std::vector<Method>{Method::kBaryteAtomic, Method::kBaryteDet,
                                   Method::kPhase2NaiveW4A16}
      : opts.profile
          ? std::vector<Method>{Method::kBaryteAtomic, Method::kBaryteDet}
          : std::vector<Method>{Method::kBaryteAtomic,     Method::kBaryteDet,
                                Method::kBaryteGraphAtomic, Method::kBaryteGraphDet,
                                Method::kPhase2NaiveW4A16,  Method::kPaddedW4A16,
                                Method::kPaddedBatchedFp16};

  const bool alloc_baselines = !opts.profile;
  const bool alloc_padded = alloc_baselines && !chunks;
  ModelContext ctx(model, max_batch, max_m_pad, spec.multiprocessor_count, alloc_baselines,
                   alloc_padded, stream.get());

  // Pre-verify exact router routing (ids == target_ids) and align_plan live tile count,
  // and cache the deterministic reference output for every shape outside timing.
  const cudaStream_t st = stream.get();
  for (auto& sp : shapes) {
    const int b = sp.batch_size;
    const std::size_t x_bytes =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(model.hidden) * sizeof(__half);
    ctx.d_x.copy_from_host_async(sp.h_x.data(), x_bytes, st);

    launch_moe_router_topk_f16(ctx.d_x.data_as<__half>(), ctx.d_router_w.data_as<__half>(),
                               ctx.d_topk_w.data_as<float>(),
                               ctx.d_topk_ids.data_as<std::int32_t>(),
                               ctx.d_expert_counts.data_as<std::int32_t>(), b, model.hidden,
                               model.experts, model.norm_topk_prob, st);
    launch_moe_align_plan(ctx.d_topk_ids.data_as<std::int32_t>(),
                          ctx.d_expert_counts.data_as<std::int32_t>(),
                          ctx.d_expert_offsets.data_as<std::int32_t>(),
                          ctx.d_gather_indices.data_as<std::int32_t>(),
                          ctx.d_tile_queue.data_as<TileDesc>(),
                          ctx.d_total_tiles.data_as<std::int32_t>(), b, model.experts, st);

    std::vector<std::int32_t> got_ids(static_cast<std::size_t>(b) * kTopK, -1);
    std::int32_t got_tiles = -1;
    ctx.d_topk_ids.copy_to_host_async(got_ids.data(), got_ids.size() * sizeof(std::int32_t), st);
    ctx.d_total_tiles.copy_to_host_async(&got_tiles, sizeof(std::int32_t), st);
    stream.synchronize();

    for (std::size_t idx = 0; idx < sp.target_ids.size(); ++idx) {
      if (got_ids[idx] != sp.target_ids[idx]) {
        std::ostringstream oss;
        oss << "Exact router verification failed for " << model.name << " " << sp.regime
            << " B=" << b << " at token=" << (idx / kTopK) << " rank=" << (idx % kTopK)
            << ": expected expert " << sp.target_ids[idx] << ", got " << got_ids[idx];
        throw std::runtime_error(oss.str());
      }
    }
    BARYTE_CHECK(got_tiles == sp.stats.live_tiles,
                 "align_plan live_tiles mismatch for " + model.name + " " + sp.regime +
                     " B=" + std::to_string(b) + ": expected " +
                     std::to_string(sp.stats.live_tiles) + ", got " + std::to_string(got_tiles));

    if (!opts.profile) {
      BARYTE_CUDA_CHECK(cudaMemsetAsync(ctx.d_out.data(), 0xFF, x_bytes, st));
      const auto fwd_ref = ctx.make_forward_args(b, MoeDownReduceMode::kDeterministic);
      launch_moe_w4a16_forward(fwd_ref, st);
      sp.h_ref_out.resize(static_cast<std::size_t>(b) * static_cast<std::size_t>(model.hidden));
      ctx.d_out.copy_to_host_async(sp.h_ref_out.data(), x_bytes, st);
      stream.synchronize();
    }
  }

  // Build worklist and shuffle deterministically across (regime, B, method)
  std::vector<WorkItem> work;
  work.reserve(shapes.size() * methods.size());
  for (std::size_t si = 0; si < shapes.size(); ++si) {
    for (Method m : methods) {
      work.push_back({si, m});
    }
  }
  if (opts.shuffle) {
    std::mt19937 rng(kShuffleSeedBase + model_order);
    std::shuffle(work.begin(), work.end(), rng);
  }

  // Start-of-model read-only streaming control (warms GPU clocks + tracks thermal state)
  if (!opts.profile) {
    const int rc_warm = opts.smoke ? 10 : (model_order == 0 ? 500 : 100);
    const int rc_iters = opts.smoke ? 15 : 51;
    read_controls.push_back(
        measure_read_control(model.name + "_start", rc_warm, rc_iters, spec, flusher, stream));
  }

  std::vector<CaseRecord> model_records;
  model_records.reserve(work.size());
  std::vector<__half> h_got_out;

  for (std::size_t wi = 0; wi < work.size(); ++wi) {
    const auto& item = work[wi];
    const auto& sp = shapes[item.shape_idx];
    const int b = sp.batch_size;
    const std::size_t x_bytes =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(model.hidden) * sizeof(__half);

    ctx.d_x.copy_from_host_async(sp.h_x.data(), x_bytes, st);
    // Poison output buffer before every benchmark point to catch stale/no-op writes.
    BARYTE_CUDA_CHECK(cudaMemsetAsync(ctx.d_out.data(), 0xFF, x_bytes, st));
    stream.synchronize();

    const std::size_t weight_bytes =
        (static_cast<std::size_t>(sp.stats.active_experts) * 3ULL *
         static_cast<std::size_t>(model.hidden) * static_cast<std::size_t>(model.intermediate) *
         (model.asym ? 133ULL : 132ULL)) /
        256ULL;
    const std::size_t bytes_moved =
        4ULL * static_cast<std::size_t>(b) * static_cast<std::size_t>(model.hidden) +
        2ULL * static_cast<std::size_t>(model.experts) * static_cast<std::size_t>(model.hidden) +
        weight_bytes;
    const double flops = 2.0 * static_cast<double>(b) * static_cast<double>(model.experts) *
                             static_cast<double>(model.hidden) +
                         48.0 * static_cast<double>(b) * static_cast<double>(model.hidden) *
                             static_cast<double>(model.intermediate);

    const std::string shape_tag = model.name + "_" + sp.regime + "_B" + std::to_string(b);
    BenchConfig cfg{method_name(item.method), shape_tag, opts.warmup_iters, opts.measure_iters,
                    true, bytes_moved, flops};

    CapturedGraph graph;
    std::function<void(cudaStream_t)> fn;
    const MoeW4A16Forward fwd_atomic = ctx.make_forward_args(b, MoeDownReduceMode::kAtomic);
    const MoeW4A16Forward fwd_det = ctx.make_forward_args(b, MoeDownReduceMode::kDeterministic);

    switch (item.method) {
      case Method::kBaryteAtomic:
        fn = [&](cudaStream_t s) { launch_moe_w4a16_forward(fwd_atomic, s); };
        break;
      case Method::kBaryteDet:
        fn = [&](cudaStream_t s) { launch_moe_w4a16_forward(fwd_det, s); };
        break;
      case Method::kBaryteGraphAtomic:
        graph.capture(st, [&](cudaStream_t s) { launch_moe_w4a16_forward(fwd_atomic, s); });
        fn = [&](cudaStream_t s) { graph.launch(s); };
        break;
      case Method::kBaryteGraphDet:
        graph.capture(st, [&](cudaStream_t s) { launch_moe_w4a16_forward(fwd_det, s); });
        fn = [&](cudaStream_t s) { graph.launch(s); };
        break;
      case Method::kPhase2NaiveW4A16:
        fn = [&](cudaStream_t s) { ctx.run_phase2_naive_w4a16(cublas.get(), b, s); };
        break;
      case Method::kPaddedW4A16:
        fn = [&](cudaStream_t s) { ctx.run_padded_w4a16(b, sp.stats.tallest_bucket, s); };
        break;
      case Method::kPaddedBatchedFp16:
        fn = [&](cudaStream_t s) {
          ctx.run_padded_batched_fp16(cublas.get(), b, sp.stats.tallest_bucket, s);
        };
        break;
    }

    const BenchResult res = run_benchmark(cfg, spec, flusher, stream, fn);

    ParityReport parity{};
    if (!opts.profile) {
      h_got_out.resize(static_cast<std::size_t>(b) * static_cast<std::size_t>(model.hidden));
      ctx.d_out.copy_to_host_async(h_got_out.data(), x_bytes, st);
      stream.synchronize();
      const bool require_bitwise =
          (item.method == Method::kBaryteDet || item.method == Method::kBaryteGraphDet);
      parity = verify_parity(h_got_out, sp.h_ref_out, b, model.hidden, require_bitwise);
      if (!parity.ok) {
        std::ostringstream oss;
        oss << "Parity verification failed for " << model.name << " " << sp.regime << " B=" << b
            << " method=" << method_name(item.method) << ": " << parity.detail;
        throw std::runtime_error(oss.str());
      }
    }

    CaseRecord rec{};
    rec.model = model.name;
    rec.experts = model.experts;
    rec.hidden = model.hidden;
    rec.intermediate = model.intermediate;
    rec.asym = model.asym;
    rec.norm_topk_prob = model.norm_topk_prob;
    rec.suite = sp.suite;
    rec.regime = sp.regime;
    rec.batch_size = b;
    rec.stats = sp.stats;
    rec.method = method_name(item.method);
    rec.eval_order = static_cast<int>(wi);
    rec.shape_order = item.shape_idx;
    rec.method_order = static_cast<int>(item.method);
    rec.bytes_moved = res.bytes_moved;
    rec.flops = res.flops;
    rec.median_ms = res.median_ms;
    rec.p95_ms = res.p95_ms;
    rec.min_ms = res.min_ms;
    rec.mean_ms = res.mean_ms;
    rec.max_ms = res.max_ms;
    rec.achieved_bw_gbps = res.roofline.achieved_bw_gbps;
    rec.pct_peak_dram_bw = res.roofline.pct_peak_dram_bw;
    rec.achieved_tflops = res.roofline.achieved_tflops;
    rec.regime_bound = res.roofline.regime;
    rec.parity = parity;
    model_records.push_back(std::move(rec));
  }

  // End-of-model read-only streaming control to detect thermal throttling across the sweep
  if (!opts.profile) {
    const int rc_warm = opts.smoke ? 10 : 50;
    const int rc_iters = opts.smoke ? 15 : 51;
    read_controls.push_back(
        measure_read_control(model.name + "_end", rc_warm, rc_iters, spec, flusher, stream));
  }

  // Sort output records deterministically by (shape_order, method_order) while preserving eval_order
  std::sort(model_records.begin(), model_records.end(),
            [](const CaseRecord& a, const CaseRecord& b) {
              if (a.shape_order != b.shape_order) {
                return a.shape_order < b.shape_order;
              }
              return a.method_order < b.method_order;
            });

  for (auto& rec : model_records) {
    all_records.push_back(std::move(rec));
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const CliOptions opts = parse_cli(argc, argv);
    const DeviceInfo dev_info = query_device_info(0);
    const RooflineSpec spec = RooflineSpec::from_device_info(dev_info);

    CudaStream stream;
    CublasHandle cublas;
    L2CacheFlusher flusher(spec.l2_cache_bytes);

    std::vector<ModelSpec> models;
    if (opts.model_filter == "all" || opts.model_filter == "olmoe") {
      models.push_back({"olmoe", "olmoe_1b_7b_audit.json", 64, 2048, 1024, false, false, 1001u});
    }
    if (opts.model_filter == "all" || opts.model_filter == "qwen3") {
      models.push_back({"qwen3", "qwen3_30b_a3b_audit.json", 128, 2048, 768, true, true, 2002u});
    }

    std::vector<ReadControlRecord> read_controls;
    std::vector<CaseRecord> records;

    for (std::size_t mi = 0; mi < models.size(); ++mi) {
      // ModelContext lives strictly inside run_model_sweep so all weights & scratch are freed
      // before transitioning from OLMoE to Qwen3 (keeps peak VRAM ~1.9 GiB < 4.5 GB budget).
      run_model_sweep(models[mi], static_cast<std::uint32_t>(mi), opts, spec, flusher, stream,
                      cublas, read_controls, records);
    }

    const std::string json_out = format_crossover_json(spec, read_controls, records);
    if (!opts.out_path.empty()) {
      const std::filesystem::path out_p(opts.out_path);
      if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path());
      }
      std::ofstream ofs(out_p, std::ios::binary);
      BARYTE_CHECK(ofs.is_open(), "Failed to open output JSON file: " + opts.out_path);
      ofs << json_out;
      BARYTE_CHECK(ofs.good(), "Failed while writing output JSON file: " + opts.out_path);
      std::cerr << "Wrote " << records.size() << " benchmark cases to " << opts.out_path << "\n";
    } else {
      std::cout << json_out;
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "ERROR: " << ex.what() << "\n";
    return 1;
  }
}
