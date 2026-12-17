# D3.5 · Four-Stage W4A16 Sparse-MoE End-to-End Pipeline & Real-Routing Crossover Study

**Baryte's fused four-stage zero-host-sync W4A16 MoE pipeline (`baryte::moe_w4a16_forward`) beats every non-Baryte baseline across all 126 real-routing and synthetic Zipf/collapse shapes (`B = 1..256`) on both Ada (`SM 8.9`) and Turing (`SM 7.5`)—achieving `1.58×–2.30×` over zero-host-sync Triton 3.2.0 (`SM 7.5`), `1.18×–4.19×` over C++ Phase 2 per-expert W4A16, `1.41×–32.14×` over padded W4A16, `1.68×–50.66×` over single-launch padded batched FP16 (`cublasGemmStridedBatchedEx`), and `2.71×–27.72×` (`5.81×–27.51×` on real routing) over Hugging Face-style PyTorch eager FP16.**

Across the full four-stage pipeline on stable Turing (`SM 7.5`), bitwise-deterministic reduction (`deterministic=True`) has a median overhead of just **`+0.6%`** (`1.006×` over `atomic`; range `0.925×–1.067×` across all 126 shapes) because Stages 1–3 account for `~65%–68%` of total latency and dilute Stage 4's deterministic staging cost. On Ada (`SM 8.9`), steady-state Nsight Compute places deterministic overhead at `~0%` for `B = 1` decode and `+5.2%` at `B = 256` (`2322.4 vs 2208.4 µs` OLMoE, `2472.3 vs 2350.1 µs` Qwen3).

Crucially, **no grouped-vs-padded crossover occurs for `B <= 256` on any real layer or synthetic skew regime (`s = 0.0..2.0`, `collapse`) on either GPU.** Even under idealized uniform routing (`zipf_s0.0`, `pad_waste = 1.41×–1.81×`), single-launch `padded_batched_fp16` remains `1.68×–1.78×` slower on OLMoE (`E=64`) and `2.40×–2.75×` slower on Qwen3 (`E=128`) at `B = 256`, linearly extrapolating to an idealized uniform crossover only at `B* ≈ 670–700` (OLMoE) and `B* ≈ 1,250–1,700` (Qwen3). On real model layers (`2.90×–9.21×` skew), `pad_waste` stays `3.06×–8.25×` under IID sampling—and `6.96×–11.6×` on consecutive-token audit windows—keeping grouped execution permanently ahead throughout realistic inference batch sizes.

---

## 1. Public `torch.library` & Layer 1 Surface

Deliverable D3.5 composes the verified Stages 1–4 (`D3.1` router/top-8, `D3.2` align/plan, `D3.3` fused W4A16 gate+up+SwiGLU, `D3.4` W4A16 down+weighted scatter-reduce) behind a single zero-host-sync, zero-allocation entry point with **zero new device kernels**:

* **Layer 1 C++/CUDA (`csrc/kernels/moe/moe_forward.{h,cu}`, zero PyTorch dependency):**
  * `moe_w4a16_forward_workspace_bytes(tokens, experts, hidden, intermediate, mode)` computes the exact 256-byte-sliced contiguous workspace required for all intermediate Stage 1–4 buffers (`topk_weights`, `topk_ids`, `expert_counts`, `expert_offsets`, `gather`, `queue`, `total`, `grouped_act`, and Stage 4's `down_ws`), returning `0` for `tokens == 0`.
  * `launch_moe_w4a16_forward(const MoeW4A16Forward& args, cudaStream_t stream)` validates alignment (`>= 16 B` workspace and weights/scales), bounds/overflows, and non-aliasing (`out` vs `hidden_states` vs `workspace`), handles `tokens == 0` as a clean pointer-free no-op, carves disjoint 256-byte-offset slices from `args.workspace`, and launches Stages `1 -> 2 -> 3 -> 4` sequentially on `stream` with **zero host syncs and zero host allocations** (100% CUDA-Graph capturable: `5` graph nodes in deterministic mode / `6` in atomic mode for `T <= 8`, `+1` router histogram memset node for `T > 8`).
* **PyTorch `torch.library` op (`python/baryte_ops/csrc/ops.cpp`, `python/baryte_ops/__init__.py`):**
  * Schema: `baryte::moe_w4a16_forward(Tensor hidden_states, Tensor router_weight, Tensor gate_up_qweight, Tensor gate_up_scales, Tensor? gate_up_qzeros, Tensor down_qweight, Tensor down_scales, Tensor? down_qzeros, int intermediate_size, bool norm_topk_prob=False, bool deterministic=False) -> Tensor`.
  * Wrapper: `baryte_ops.moe_w4a16_forward(...)` with matching `@torch.library.register_fake`, independent optional `gate_up_qzeros`/`down_qzeros` (`SYM`, `ASYM`, or mixed), and a single contiguous workspace byte tensor allocated when `T > 0`.
* **Architectural boundaries preserved:** `csrc/kernels/moe/align_plan.h` (`TileDesc`) and `csrc/runtime/model/transformer_layer.*` remain completely untouched pending Phase 5 end-to-end runtime integration.

---

## 2. Methodology & Honest Routing Calibration

### Hardware, L2 Flushing, Shuffling & Thermal Controls

All timed sweeps were executed with **100% exclusive GPU ownership**, L2 cache flushing (`64 MiB` clean read-only stream before every measured iteration: `2.67×` AD107 `24 MiB` L2 and `11.6×` TU102 `5.5 MiB` L2), deterministic evaluation-order shuffling across `(regime, B, method)` (`seed = 3505/3506`), `8` warmup iterations + `31` CUDA-event samples per point, and `64 MiB` streaming read-control probes (`500/100` warmup + `51` iters at start; `50` warmup + `51` iters at end) to expose any laptop thermal throttling directly.

| Arch | Device | Peak DRAM BW | Peak FP16 TC (FP32 acc) | Driver | Model | Start Ctrl (GB/s) | End Ctrl (GB/s) | Drift (%) | Mean Ctrl (GB/s) |
|---|---|---:|---:|---|---|---:|---:|---:|---:|
| `sm_89` | RTX 4050 Laptop (20 SMs, 24 MiB L2) | `192.02 GB/s` | `16.44 TFLOPS` | C++ (`sm89_cpp`) | `olmoe` | `186.18` | `125.79` | **`-32.44%`** | `155.99` |
| `sm_89` | RTX 4050 Laptop (20 SMs, 24 MiB L2) | `192.02 GB/s` | `16.44 TFLOPS` | C++ (`sm89_cpp`) | `qwen3` | `162.62` | `185.65` | `+14.16%` | `174.14` |
| `sm_89` | RTX 4050 Laptop (20 SMs, 24 MiB L2) | `192.02 GB/s` | `16.44 TFLOPS` | Py (`sm89_py`) | `olmoe` | `149.97` | `149.68` | `-0.19%` | `149.82` |
| `sm_89` | RTX 4050 Laptop (20 SMs, 24 MiB L2) | `192.02 GB/s` | `16.44 TFLOPS` | Py (`sm89_py`) | `qwen3` | `157.92` | `170.67` | `+8.07%` | `164.29` |
| `sm_75` | RTX 2080 Ti 22 GB (68 SMs, 5.5 MiB L2) | `616.00 GB/s` | `56.92* / 53.80 TFLOPS` | C++ (`sm75_cpp`) | `olmoe` | `553.48` | `555.39` | `+0.34%` | `554.44` |
| `sm_75` | RTX 2080 Ti 22 GB (68 SMs, 5.5 MiB L2) | `616.00 GB/s` | `56.92* / 53.80 TFLOPS` | C++ (`sm75_cpp`) | `qwen3` | `565.73` | `549.71` | `-2.83%` | `557.72` |
| `sm_75` | RTX 2080 Ti 22 GB (68 SMs, 5.5 MiB L2) | `616.00 GB/s` | `56.92* / 53.80 TFLOPS` | Py (`sm75_py`) | `olmoe` | `524.55` | `544.15` | `+3.74%` | `534.35` |
| `sm_75` | RTX 2080 Ti 22 GB (68 SMs, 5.5 MiB L2) | `616.00 GB/s` | `56.92* / 53.80 TFLOPS` | Py (`sm75_py`) | `qwen3` | `542.74` | `528.52` | `-2.62%` | `535.63` |

*\*Note:* `baryte_bench_moe_crossover` derives `56.92 TFLOPS` from the live RTX 2080 Ti driver boost clock (`DeviceInfo`), whereas `roofline.py` uses the static `RTX_2080_TI_SPEC` preset (`53.80 TFLOPS`). On the thermally constrained RTX 4050 Laptop (`sm89_cpp`), power/thermal throttling caused `olmoe_end` read-control bandwidth to dip `-32.4%` (`186.18 -> 125.79 GB/s`) before recovering during `qwen3`; shuffling prevented systematic bias toward any single method, and because mean read-control (`155.99 GB/s`) sits below peak boost (`186.2 GB/s`), individual boost-clock OLMoE points report `> 100%` of mean read-control while staying strictly `<= 91.8%` of theoretical `192.02 GB/s` DRAM peak. For clock-clean relative comparisons (`Det / Atom`, `Graph` gain, Python overhead), the desktop RTX 2080 Ti (`sm75_cpp`, drift `-2.8%..+0.3%`) and steady-state SM 8.9 Nsight Compute measurements are authoritative.

### Compulsory Bytes, Useful FLOPs & Common Roofline Denominator

Both C++ (`bench_moe_crossover.cu`) and Python (`bench_moe_baselines.py`) evaluate every baseline on the **exact same compulsory algorithmic payload and useful FLOPs** so effective `GB/s` and `TFLOP/s` are strictly apples-to-apples (penalizing padded baselines for redundant zero rows and FP16 baselines for `4×` wider weights):

```text
bytes_moved = 4*T*H + 2*E*H + (active_experts * 3 * H * I * (133 if asym else 132)) / 256
useful_flops = 2*T*E*H + 48*T*H*I
```

| Model | E | H | I | Format | `norm_topk_prob` | Unique W4A16 Expert Bytes (`active = E`) | FP16 Dequant Weight Footprint |
|---|---:|---:|---:|---|---|---:|---:|
| **OLMoE-1B-7B** | 64 | 2048 | 1024 | `W4A16_SYM` (`132/256 B/elem`) | `false` | `207.62 MB` (`3.24 MB/expert`) | `768 MiB` |
| **Qwen3-30B-A3B** | 128 | 2048 | 768 | `W4A16_ASYM` (`133/256 B/elem`) | `true` | `313.79 MB` (`2.45 MB/expert`) | `1,152 MiB` |

### Real-Routing Sampler & Audit `batch_regimes` Comparison

Both C++ and Python draw identical `target_ids[T, 8]` via a shared deterministic unsigned 64-bit `SplitMix64` exponential-race without-replacement sampler (`key_e = -ln(u_e) / p_e`, tie-broken by smaller `e`) over real per-layer histograms from `docs/profiling/olmoe_1b_7b_audit.json` (`3,342` tokens across diverse domains) and `docs/profiling/qwen3_30b_a3b_audit.json` (`3,081` tokens). Merging all 4 SM89+SM75 JSONs in `analyze_moe_crossover.py` verified **0 routing-signature mismatches across all 3,654 cases**.

**Important IID vs. sequential-window honesty check:** Comparing our IID without-replacement draws against the logged consecutive-token prompt windows (`routing.batch_regimes`) in both audit JSONs shows that real sequential prompts exhibit strong **temporal burst correlation** (consecutive tokens in code/math/prose cluster onto the same hot experts):

| Model & Layer | Global Skew / Gini | `B=16` Audit Window (`busy_mean` / `tallest_mean`) | `B=16` IID Sample (`active` / `tallest`) | `B=64` Audit Window (`busy_mean` / `tallest_mean` / `pad_waste`) | `B=64` IID Sample (`active` / `tallest` / `pad_waste`) |
|---|---|---|---|---|---|
| OLMoE L3 (`min`) | `4.30×` / `0.409` | `39.6 / 12.8` | `49 / 7` | `55.0 / 49.3` (`6.17×`) | `61 / 34` (`4.25×`) |
| OLMoE L12 (`med`) | `5.45×` / `0.507` | `33.9 / 14.3` | `46 / 11` | `47.9 / 55.7` (`6.96×`) | `61 / 40` (`5.00×`) |
| OLMoE L6 (`max`) | `5.89×` / `0.536` | `32.8 / 14.9` | `41 / 11` | `47.7 / 57.7` (`7.21×`) | `59 / 38` (`4.75×`) |
| Qwen3 L0 (`min`) | `2.90×` / `0.286` | `63.1 / 7.2` | `69 / 6` | `97.5 / 24.8` (`6.19×`) | `117 / 16` (`4.00×`) |
| Qwen3 L36 (`med`) | `6.25×` / `0.477` | `40.9 / 12.7` | `68 / 6` | `67.8 / 46.2` (`11.55×`) | `107 / 23` (`5.75×`) |
| Qwen3 L30 (`max`) | `9.21×` / `0.640` | `27.3 / 14.9` | `59 / 7` | `45.1 / 56.1` (`14.03×`) | `99 / 33` (`8.25×`) |

Because real sequential prompt windows activate **fewer unique experts** (reducing Baryte's compulsory weight reads) while building **taller hot buckets** (`1.4×–2.0×` higher `pad_waste`), our IID `real_*` benchmark is **conservative** for grouped execution; real sequential prefill sits between our `real_*` curves and our `zipf_s1.5..s2.0` curves, widening Baryte's advantage over padded baselines even further.

### Exact Router Construction & Outside-Timing Parity Gate

To run the full 4-stage pipeline (including Stage 1 `moe_router_topk`) on exact target histograms without cuBLAS-vs-ordered-FP32 near-tie drift or GPU framebuffer zero-compression artifacts, we construct dense non-zero FP16 `router_weight[E, H]` (`W[e, e] = 1.0`, off-diagonal `±1/2048`) and `x[T, H]` (`x[t, e] = 1.5 - 0.125 * rank` for chosen experts, `0.0` for unselected `k < E`, and exact dyadic `{-4..-1, +1..+4} / 8` for `k >= E`). Every product is an exact multiple of `2^-14` (`|sum| < 2.5`), making FP32 dot products 100% associative across all reduction trees while keeping top-8 logits in `[0.625, 1.5]` (`1 FP16 ULP <= 2^-10`) and separating adjacent ranks by `~17σ` per-logit (`~12σ` pairwise difference; `~84σ` vs unselected).

Every benchmark point verifies `ids == target_ids` and `live_tiles` plus scale-aware W4A16 parity (`max_rel_rmse <= 3e-3`, `min_cos >= 0.9998`, plus bitwise identity on `det`/`graph_det`) outside timing:
* `sm89_cpp.json`: **882/882 `parity_ok: true`** (`max_rel_rmse = 0.001053`, `min_cos = 0.9999990`)
* `sm89_py.json`: **882/882 `parity_ok: true`** (`max_rel_rmse = 0.000655`, `min_cos = 0.9999997`)
* `sm75_cpp.json`: **882/882 `parity_ok: true`** (`max_rel_rmse = 0.001080`, `min_cos = 0.9999990`)
* `sm75_py.json`: **1,008/1,008 `parity_ok: true`** (`max_rel_rmse = 0.000619`, `min_cos = 0.9999996`, including all 126 Triton 3.2.0 cases)

### Baselines Compared (Non-Strawman Design)

| Method | Layer | Implementation Details |
|---|---|---|
| `baryte_4stage_atomic` / `det` | C++ L1 | `launch_moe_w4a16_forward` (`kAtomic` / `kDeterministic`), single workspace, zero host sync. |
| `baryte_4stage_graph_*` | C++ L1 | Pre-captured `cudaGraphExec_t` replay of `launch_moe_w4a16_forward`. |
| `baryte_ops_*` / `graph_*` | Python | `baryte_ops.moe_w4a16_forward` eager and `torch.cuda.CUDAGraph` replay. |
| `phase2_naive_w4a16` | C++ L1 | Exact Phase 2 `transformer_layer.cu` sequence (pre-allocated pinned D2H/H2D CSR bucketing + per-expert `launch_w4a16_linear` + `swiglu_interleaved` + scatter-add; zero mallocs). |
| `padded_w4a16` | C++ L1 | Optimistic lower bound: fast Stage 1+2 + **exact `M_pad = tallest_bucket` given free (zero D2H sync)** + custom CUDA padded gather + `E` × `launch_w4a16_linear` + single-launch SwiGLU + CUDA scatter-add. |
| `padded_batched_fp16` | C++ L1 | Optimistic lower bound: fast Stage 1+2 + **exact `M_pad = tallest_bucket` given free (zero D2H sync)** + CUDA padded gather + **single-launch `cublasGemmStridedBatchedEx`** on pre-dequantized FP16 weights (`gate_up`, `down`) + single-launch SwiGLU + CUDA scatter-add (`7` launches total). |
| `phase2_py_w4a16` | Python | Per-expert Python loop calling `baryte_ops.w4a16_linear`. |
| `padded_bmm_fp16` | Python | PyTorch `moe_router_topk` + `counts.max().item()` + padded `torch.bmm` on FP16 weights. |
| `pytorch_eager_fp16` | Python | Canonical Hugging Face `OlmoeSparseMoeBlock`/`Qwen3MoeSparseMoeBlock` eager loop (`F.one_hot`, `torch.where`, per-expert `F.linear`). |
| `triton_w4a16_moe` (`SM 7.5`) | Triton 3.2 | **Zero-host-sync** SM75-safe grouped W4A16 MoE using Baryte's `moe_router_topk` + `moe_align_plan` + fixed-grid `@triton.jit` (`BLOCK_M=16, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=2`, early-exit `pid_m >= total_tiles`, grouped coalesced `gu_out`, single-kernel `ops.swiglu_fused`, FP32 `dn_slots` weighted store + slot sum). |

---

## 3. Real-Routing Batch Sweeps (`B = 1..256`)

All latencies below are medians in `µs` (with `P95` shown for `baryte_4stage_det`). Speedup columns divide baseline median by `baryte_4stage_det` (`> 1.00×` = Baryte faster). `gDet` is `baryte_4stage_graph_det`; `Phase2` is C++ `phase2_naive_w4a16`; `PadW4` is `padded_w4a16`; `PadFP16` is C++ `padded_batched_fp16`; `PyEager` is `pytorch_eager_fp16`; `Triton` is `triton_w4a16_moe`.

### SM 8.9 (RTX 4050 Laptop) — Real Routing

#### OLMoE-1B-7B (`E=64, H=2048, I=1024, SYM`) — `real_L12_med` (`5.45×` skew) & `real_L6_max` (`5.89×` skew)

| Regime | B | Act / Tall / Waste | Det µs (P95) | gDet µs | GB/s (`%Pk / %RC`) | TFLOP/s | Det/Atm | Phase2 / Det | PadW4 / Det | PadFP16 / Det | PyEager / Det |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `real_L12_med` | 1 | `8 / 1 / 8.00×` | `180.2` (`195.6`) | `167.9` | `145.5` (`75.8% / 93.3%`) | `0.56` | `0.98×` | `2.37×` | `10.74×` | `28.14×` | `14.16×` |
| `real_L12_med` | 4 | `21 / 4 / 8.00×` | `420.9` (`480.3`) | `440.3` | `162.6` (`84.7% / 104.2%`) | `0.96` | `1.01×` | `2.18×` | `5.11×` | `10.53×` | `17.39×` |
| `real_L12_med` | 8 | `34 / 6 / 6.00×` | `640.0` (`705.0`) | `702.5` | `172.9` (`90.0% / 110.8%`) | `1.26` | `1.02×` | `2.13×` | `3.53×` | `6.95×` | `18.62×` |
| `real_L12_med` | 16 | `46 / 11 / 5.50×` | `970.8` (`1024.5`) | `854.0` | `154.1` (`80.3% / 98.8%`) | `1.66` | `1.15×` | `2.09×` | `2.47×` | `4.73×` | `16.13×` |
| `real_L12_med` | 32 | `54 / 18 / 4.50×` | `1042.4` (`1089.0`) | `1040.4` | `168.6` (`87.8% / 108.1%`) | `3.10` | `0.96×` | `2.60×` | `2.81×` | `4.50×` | `16.63×` |
| `real_L12_med` | 64 | `61 / 40 / 5.00×` | `1395.7` (`1457.7`) | `1449.0` | `142.3` (`74.1% / 91.3%`) | `4.63` | `1.10×` | `2.15×` | `3.30×` | `4.00×` | `15.16×` |
| `real_L12_med` | 128 | `62 / 68 / 4.25×` | `2044.9` (`2284.5`) | `1834.0` | `99.0` (`51.6% / 63.5%`) | `6.32` | `1.07×` | `1.52×` | `3.68×` | `3.59×` | `9.67×` |
| `real_L12_med` | 256 | `64 / 139 / 4.34×` | `3221.5` (`3705.3`) | `3297.3` | `65.2` (`33.9% / 41.8%`) | `8.02` | `0.97×` | `1.22×` | `3.07×` | `3.21×` | `6.96×` |
| `real_L6_max` | 1 | `8 / 1 / 8.00×` | `170.0` (`237.1`) | `166.9` | `154.3` (`80.3% / 98.9%`) | `0.59` | `0.89×` | `2.61×` | `10.02×` | `26.25×` | `14.93×` |
| `real_L6_max` | 4 | `27 / 2 / 4.00×` | `498.7` (`527.4`) | `490.5` | `176.2` (`91.8% / 113.0%`) | `0.81` | `0.87×` | `2.63×` | `4.02×` | `8.80×` | `16.66×` |
| `real_L6_max` | 8 | `30 / 5 / 5.00×` | `557.1` (`607.2`) | `546.8` | `175.3` (`91.3% / 112.4%`) | `1.45` | `0.99×` | `3.52×` | `3.62×` | `9.09×` | `17.54×` |
| `real_L6_max` | 16 | `41 / 11 / 5.50×` | `767.0` (`846.8`) | `761.9` | `173.9` (`90.6% / 111.5%`) | `2.11` | `0.96×` | `2.76×` | `2.71×` | `5.98×` | `17.30×` |
| `real_L6_max` | 32 | `52 / 22 / 5.50×` | `1305.6` (`1387.0`) | `1069.1` | `129.6` (`67.5% / 83.1%`) | `2.47` | `1.31×` | `2.07×` | `2.02×` | `3.58×` | `12.64×` |
| `real_L6_max` | 64 | `59 / 38 / 4.75×` | `1266.7` (`1330.2`) | `1278.0` | `151.7` (`79.0% / 97.3%`) | `5.10` | `0.95×` | `2.39×` | `3.24×` | `3.87×` | `15.05×` |
| `real_L6_max` | 128 | `62 / 72 / 4.50×` | `1681.4` (`1772.5`) | `2129.9` | `120.4` (`62.7% / 77.2%`) | `7.68` | `0.95×` | `1.96×` | `4.06×` | `4.02×` | `11.99×` |
| `real_L6_max` | 256 | `64 / 153 / 4.78×` | `2912.3` (`3057.2`) | `3119.1` | `72.1` (`37.5% / 46.2%`) | `8.87` | `0.79×` | `1.40×` | `3.49×` | `3.39×` | `7.60×` |

*OLMoE `real_L3_min` (`4.30×` skew, `B=16..256` on SM 8.9):* `det` runs `1025.0 -> 3543.0 µs` (`171.5 GB/s` peak at `B=32`), beating `Phase2` by `1.18×–2.83×`, `PadW4` by `1.97×–3.65×`, `PadFP16` by `2.04×–4.97×`, and `PyEager` by `5.81×–16.91×` (lowest margins at `B=256` where `pad_waste = 3.94×`).

#### Qwen3-30B-A3B (`E=128, H=2048, I=768, ASYM`) — `real_L36_med` (`6.25×` skew) & `real_L30_max` (`9.21×` skew)

| Regime | B | Act / Tall / Waste | Det µs (P95) | gDet µs | GB/s (`%Pk / %RC`) | TFLOP/s | Det/Atm | Phase2 / Det | PadW4 / Det | PadFP16 / Det | PyEager / Det |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `real_L36_med` | 1 | `8 / 1 / 16.00×` | `155.6` (`173.6`) | `139.3` | `129.4` (`67.4% / 74.3%`) | `0.49` | `0.98×` | `2.56×` | `18.97×` | `48.63×` | `17.82×` |
| `real_L36_med` | 4 | `25 / 2 / 8.00×` | `376.8` (`395.3`) | `358.4` | `164.1` (`85.5% / 94.2%`) | `0.81` | `1.04×` | `3.15×` | `9.45×` | `20.14×` | `23.67×` |
| `real_L36_med` | 8 | `45 / 4 / 8.00×` | `715.8` (`790.0`) | `622.6` | `154.9` (`80.7% / 89.0%`) | `0.85` | `1.04×` | `2.70×` | `5.54×` | `9.36×` | `22.78×` |
| `real_L36_med` | 16 | `68 / 6 / 6.00×` | `955.4` (`1025.5`) | `956.4` | `175.2` (`91.2% / 100.6%`) | `1.27` | `1.00×` | `2.83×` | `4.16×` | `7.07×` | `27.51×` |
| `real_L36_med` | 32 | `89 / 11 / 5.50×` | `1258.5` (`1339.9`) | `1252.4` | `174.0` (`90.6% / 99.9%`) | `1.93` | `0.89×` | `2.77×` | `3.00×` | `6.22×` | `26.22×` |
| `real_L36_med` | 64 | `107 / 23 / 5.75×` | `1645.6` (`1914.4`) | `1516.5` | `160.0` (`83.3% / 91.9%`) | `2.96` | `1.09×` | `2.70×` | `3.18×` | `4.93×` | `25.20×` |
| `real_L36_med` | 128 | `118 / 50 / 6.25×` | `1993.7` (`2225.2`) | `2776.1` | `145.9` (`76.0% / 83.8%`) | `4.88` | `0.80×` | `2.39×` | `3.79×` | `4.28×` | `20.05×` |
| `real_L36_med` | 256 | `123 / 85 / 5.31×` | `2575.4` (`2778.1`) | `3294.2` | `118.1` (`61.5% / 67.8%`) | `7.56` | `0.94×` | `2.45×` | `5.13×` | `4.13×` | `17.25×` |
| `real_L30_max` | 1 | `8 / 1 / 16.00×` | `157.7` (`164.4`) | `145.4` | `127.7` (`66.5% / 73.4%`) | `0.48` | `0.96×` | `2.68×` | `18.67×` | `41.98×` | `16.79×` |
| `real_L30_max` | 4 | `24 / 4 / 16.00×` | `451.6` (`461.8`) | `368.6` | `131.5` (`68.5% / 75.5%`) | `0.67` | `1.25×` | `2.25×` | `8.08×` | `16.95×` | `16.35×` |
| `real_L30_max` | 8 | `37 / 5 / 10.00×` | `591.9` (`645.1`) | `589.8` | `154.2` (`80.3% / 88.6%`) | `1.03` | `0.83×` | `2.88×` | `7.06×` | `11.33×` | `19.91×` |
| `real_L30_max` | 16 | `59 / 7 / 7.00×` | `834.6` (`917.5`) | `821.2` | `174.1` (`90.7% / 100.0%`) | `1.46` | `0.93×` | `2.84×` | `4.78×` | `9.26×` | `24.50×` |
| `real_L30_max` | 32 | `72 / 18 / 9.00×` | `1052.7` (`1222.1`) | `1042.4` | `168.4` (`87.7% / 96.7%`) | `2.31` | `1.01×` | `2.82×` | `5.11×` | `8.39×` | `22.88×` |
| `real_L30_max` | 64 | `99 / 33 / 8.25×` | `1515.5` (`1755.1`) | `1567.7` | `160.8` (`83.8% / 92.4%`) | `3.21` | `0.79×` | `2.98×` | `4.92×` | `4.85×` | `24.59×` |
| `real_L30_max` | 128 | `105 / 63 / 7.88×` | `2221.1` (`2676.2`) | `2081.8` | `116.6` (`60.7% / 67.0%`) | `4.38` | `1.07×` | `2.44×` | `3.12×` | `3.69×` | `18.76×` |
| `real_L30_max` | 256 | `115 / 132 / 8.25×` | `3990.5` (`4317.2`) | `3342.3` | `71.3` (`37.1% / 40.9%`) | `4.88` | `1.36×` | `1.56×` | `3.92×` | `3.45×` | `10.31×` |

*Qwen3 `real_L0_min` (`2.90×` skew, `B=16..256` on SM 8.9):* `det` runs `1413.1 -> 3076.1 µs` (`172.0 GB/s` peak at `B=32`), beating `Phase2` by `1.79×–2.81×`, `PadW4` by `1.97×–3.09×`, `PadFP16` by `2.50×–4.78×`, and `PyEager` by `14.26×–24.00×`.

### SM 7.5 (RTX 2080 Ti 22 GB) — Real Routing (Including Zero-Host-Sync Triton 3.2.0)

#### OLMoE-1B-7B (`E=64, H=2048, I=1024, SYM`) — `real_L12_med` & `real_L6_max`

| Regime | B | Act / Tall / Waste | Det µs (P95) | gDet µs | GB/s (`%Pk / %RC`) | TFLOP/s | Det/Atm | Triton / Det | Phase2 / Det | PadW4 / Det | PadFP16 / Det | PyEager / Det |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `real_L12_med` | 1 | `8 / 1 / 8.00×` | `75.8` (`77.5`) | `73.3` | `346.1` (`56.2% / 62.4%`) | `1.33` | `1.06×` | `1.70×` | `2.32×` | `9.14×` | `18.65×` | `13.86×` |
| `real_L12_med` | 4 | `21 / 4 / 8.00×` | `151.6` (`155.0`) | `152.1` | `451.3` (`73.3% / 81.4%`) | `2.66` | `1.02×` | `1.72×` | `2.43×` | `5.77×` | `9.75×` | `17.96×` |
| `real_L12_med` | 8 | `34 / 6 / 6.00×` | `229.4` (`234.7`) | `224.4` | `482.3` (`78.3% / 87.0%`) | `3.52` | `1.02×` | `1.64×` | `2.72×` | `4.89×` | `6.49×` | `16.81×` |
| `real_L12_med` | 16 | `46 / 11 / 5.50×` | `303.2` (`309.7`) | `303.5` | `493.4` (`80.1% / 89.0%`) | `5.33` | `1.01×` | `1.67×` | `2.93×` | `4.07×` | `4.99×` | `18.96×` |
| `real_L12_med` | 32 | `54 / 18 / 4.50×` | `368.4` (`373.1`) | `371.7` | `477.0` (`77.4% / 86.0%`) | `8.77` | `1.00×` | `1.66×` | `2.96×` | `3.91×` | `4.20×` | `18.46×` |
| `real_L12_med` | 64 | `61 / 40 / 5.00×` | `459.3` (`463.8`) | `456.8` | `432.6` (`70.2% / 78.0%`) | `14.06` | `1.00×` | `1.64×` | `2.95×` | `4.33×` | `3.57×` | `16.93×` |
| `real_L12_med` | 128 | `62 / 68 / 4.25×` | `597.0` (`602.9`) | `604.0` | `339.1` (`55.1% / 61.2%`) | `21.64` | `1.01×` | `1.74×` | `2.67×` | `5.98×` | `3.27×` | `13.77×` |
| `real_L12_med` | 256 | `64 / 139 / 4.34×` | `901.5` (`909.1`) | `906.8` | `232.9` (`37.8% / 42.0%`) | `28.66` | `1.01×` | `1.89×` | `2.41×` | `5.40×` | `4.06×` | `9.01×` |
| `real_L6_max` | 1 | `8 / 1 / 8.00×` | `75.9` (`81.4`) | `75.6` | `345.3` (`56.1% / 62.3%`) | `1.33` | `0.99×` | `1.77×` | `2.32×` | `9.15×` | `18.58×` | `12.38×` |
| `real_L6_max` | 4 | `27 / 2 / 4.00×` | `188.4` (`192.6`) | `189.6` | `466.4` (`75.7% / 84.1%`) | `2.14` | `1.00×` | `1.70×` | `2.61×` | `4.01×` | `7.77×` | `15.91×` |
| `real_L6_max` | 8 | `30 / 5 / 5.00×` | `213.2` (`218.0`) | `210.9` | `457.9` (`74.3% / 82.6%`) | `3.79` | `1.01×` | `1.65×` | `2.52×` | `5.30×` | `6.96×` | `18.25×` |
| `real_L6_max` | 16 | `41 / 11 / 5.50×` | `278.6` (`284.0`) | `276.2` | `478.8` (`77.7% / 86.4%`) | `5.80` | `1.02×` | `1.66×` | `3.23×` | `4.37×` | `5.44×` | `18.86×` |
| `real_L6_max` | 32 | `52 / 22 / 5.50×` | `358.4` (`362.2`) | `356.6` | `472.2` (`76.7% / 85.2%`) | `9.01` | `1.00×` | `1.69×` | `2.95×` | `4.02×` | `4.36×` | `18.07×` |
| `real_L6_max` | 64 | `59 / 38 / 4.75×` | `462.0` (`468.8`) | `459.2` | `416.0` (`67.5% / 75.0%`) | `13.98` | `1.01×` | `1.63×` | `2.90×` | `4.35×` | `3.55×` | `16.17×` |
| `real_L6_max` | 128 | `62 / 72 / 4.50×` | `593.2` (`598.0`) | `587.8` | `341.3` (`55.4% / 61.6%`) | `21.78` | `1.03×` | `1.74×` | `2.87×` | `5.99×` | `3.33×` | `12.62×` |
| `real_L6_max` | 256 | `64 / 153 / 4.78×` | `899.2` (`908.3`) | `916.1` | `233.5` (`37.9% / 42.1%`) | `28.73` | `1.01×` | `1.92×` | `2.46×` | `5.70×` | `4.02×` | `9.00×` |

*OLMoE `real_L3_min` (`4.30×` skew, `B=16..256` on SM 7.5):* `det` runs `323.6 -> 938.0 µs` (`492.8 GB/s` = `88.9%` read-ctrl at `B=32`), beating `Triton` by `1.63×–1.87×`, `Phase2` by `2.35×–3.09×`, `PadW4` by `3.32×–4.40×`, `PadFP16` by `2.27×–4.62×`, and `PyEager` by `8.56×–18.84×`.

#### Qwen3-30B-A3B (`E=128, H=2048, I=768, ASYM`) — `real_L36_med` & `real_L30_max`

| Regime | B | Act / Tall / Waste | Det µs (P95) | gDet µs | GB/s (`%Pk / %RC`) | TFLOP/s | Det/Atm | Triton / Det | Phase2 / Det | PadW4 / Det | PadFP16 / Det | PyEager / Det |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `real_L36_med` | 1 | `8 / 1 / 16.00×` | `67.6` (`69.6`) | `65.4` | `298.1` (`48.4% / 53.4%`) | `1.12` | `0.97×` | `2.05×` | `2.64×` | `19.42×` | `31.18×` | `13.94×` |
| `real_L36_med` | 4 | `25 / 2 / 8.00×` | `146.6` (`154.4`) | `147.5` | `422.0` (`68.5% / 75.7%`) | `2.07` | `0.98×` | `1.75×` | `3.10×` | `10.19×` | `15.78×` | `21.44×` |
| `real_L36_med` | 8 | `45 / 4 / 8.00×` | `235.4` (`241.3`) | `233.9` | `471.2` (`76.5% / 84.5%`) | `2.58` | `0.99×` | `1.67×` | `3.24×` | `7.47×` | `9.95×` | `23.73×` |
| `real_L36_med` | 16 | `68 / 6 / 6.00×` | `337.9` (`342.9`) | `340.5` | `495.2` (`80.4% / 88.8%`) | `3.60` | `1.00×` | `1.73×` | `3.43×` | `6.34×` | `6.98×` | `24.73×` |
| `real_L36_med` | 32 | `89 / 11 / 5.50×` | `442.0` (`443.2`) | `446.1` | `495.4` (`80.4% / 88.8%`) | `5.50` | `0.99×` | `1.70×` | `3.67×` | `4.94×` | `5.45×` | `22.33×` |
| `real_L36_med` | 64 | `107 / 23 / 5.75×` | `543.0` (`548.0`) | `543.7` | `485.0` (`78.7% / 87.0%`) | `8.96` | `1.00×` | `1.64×` | `3.90×` | `5.39×` | `4.60×` | `22.28×` |
| `real_L36_med` | 128 | `118 / 50 / 6.25×` | `680.0` (`684.4`) | `679.9` | `427.7` (`69.4% / 76.7%`) | `14.31` | `1.02×` | `1.64×` | `3.64×` | `5.39×` | `3.94×` | `20.40×` |
| `real_L36_med` | 256 | `123 / 85 / 5.31×` | `897.7` (`904.0`) | `896.7` | `338.8` (`55.0% / 60.7%`) | `21.68` | `1.00×` | `1.84×` | `3.41×` | `7.86×` | `3.42×` | `16.74×` |
| `real_L30_max` | 1 | `8 / 1 / 16.00×` | `67.6` (`69.6`) | `62.4` | `298.1` (`48.4% / 53.4%`) | `1.12` | `0.98×` | `2.02×` | `2.34×` | `19.17×` | `31.19×` | `15.58×` |
| `real_L30_max` | 4 | `24 / 4 / 16.00×` | `150.0` (`154.0`) | `142.9` | `395.8` (`64.3% / 71.0%`) | `2.03` | `1.00×` | `1.70×` | `2.91×` | `11.66×` | `15.63×` | `20.09×` |
| `real_L30_max` | 8 | `37 / 5 / 10.00×` | `202.2` (`206.6`) | `202.4` | `451.6` (`73.3% / 81.0%`) | `3.01` | `1.00×` | `1.81×` | `3.26×` | `10.43×` | `11.63×` | `22.98×` |
| `real_L30_max` | 16 | `59 / 7 / 7.00×` | `307.2` (`311.6`) | `300.4` | `472.9` (`76.8% / 84.8%`) | `3.96` | `1.02×` | `1.62×` | `3.27×` | `7.27×` | `7.72×` | `23.38×` |
| `real_L30_max` | 32 | `72 / 18 / 9.00×` | `375.8` (`382.3`) | `378.7` | `471.7` (`76.6% / 84.6%`) | `6.47` | `1.00×` | `1.63×` | `3.62×` | `7.39×` | `6.54×` | `23.90×` |
| `real_L30_max` | 64 | `99 / 33 / 8.25×` | `534.9` (`540.7`) | `534.6` | `455.6` (`74.0% / 81.7%`) | `9.10` | `1.01×` | `1.67×` | `3.58×` | `6.86×` | `4.79×` | `23.08×` |
| `real_L30_max` | 128 | `105 / 63 / 7.88×` | `641.0` (`647.2`) | `641.6` | `404.0` (`65.6% / 72.4%`) | `15.18` | `1.01×` | `1.74×` | `3.45×` | `6.11×` | `4.31×` | `21.15×` |
| `real_L30_max` | 256 | `115 / 132 / 8.25×` | `883.8` (`887.2`) | `884.7` | `321.9` (`52.3% / 57.7%`) | `22.02` | `1.01×` | `1.82×` | `3.24×` | `10.48×` | `6.07×` | `16.55×` |

*Qwen3 `real_L0_min` (`2.90×` skew, `B=16..256` on SM 7.5):* `det` runs `342.0 -> 934.8 µs` (`497.8 GB/s` = `89.3%` read-ctrl at `B=32`), beating `Triton` by `1.64×–1.77×`, `Phase2` by `3.28×–4.06×`, `PadW4` by `3.90×–6.35×`, `PadFP16` by `2.88×–6.91×`, and `PyEager` by `16.64×–24.97×`.

---

## 4. Synthetic Zipf Skew Sweep & Grouped-vs-Padded Crossover Study

We sweep `p_e ∝ (e + 1)^(-s)` for `s ∈ {0.0, 0.5, 1.0, 1.5, 2.0}` plus full routing `collapse` (all tokens route to experts `0..7`, `active = 8`, `tallest = B`) across `B ∈ {1, 8, 16, 32, 64, 128, 256}`. Cells below show `baryte_4stage_det` latency (`µs`) and exact `PadFP16 / Det` (and `PadW4 / Det`) speedup ratios at key `(B, s)` grid points.

### 2D `(B, Skew)` Crossover Matrix — SM 7.5 (Clock-Stable RTX 2080 Ti)

| Model | Regime | `B=1` (`Det µs`, `PadFP16/Det`) | `B=16` (`Act/Tall/Waste`, `Det µs`, `PadFP16/Det`) | `B=64` (`Act/Tall/Waste`, `Det µs`, `PadFP16/Det`) | `B=128` (`Act/Tall/Waste`, `Det µs`, `PadFP16/Det`) | `B=256` (`Act/Tall/Waste`, `Det µs`, `PadFP16/Det`, `PadW4/Det`, `Triton/Det`) |
|---|---|---:|---|---|---|---|
| **OLMoE** (`E=64`) | `zipf_s0.0` (uniform) | `75.5` (`18.68×`) | `56/5/2.50×`, `366.6` (`4.06×`) | `64/16/2.00×`, `437.7` (`3.51×`) | `64/27/1.69×`, `626.0` (`2.53×`) | `64/45/1.41×`, `937.2` (**`1.78×`**, `2.19×`, `1.77×`) |
| **OLMoE** (`E=64`) | `zipf_s0.5` | `75.8` (`18.64×`) | `52/10/5.00×`, `340.0` (`4.43×`) | `64/23/2.88×`, `453.9` (`3.45×`) | `64/50/3.12×`, `600.6` (`2.79×`) | `64/113/3.53×`, `991.2` (`2.10×`, `3.81×`, `1.72×`) |
| **OLMoE** (`E=64`) | `zipf_s1.0` | `77.6` (`18.19×`) | `44/14/7.00×`, `292.6` (`5.23×`) | `62/59/7.38×`, `466.4` (`3.65×`) | `63/110/6.88×`, `610.8` (`3.33×`) | `64/234/7.31×`, `900.3` (`4.11×`, `5.78×`, `1.88×`) |
| **OLMoE** (`E=64`) | `zipf_s1.5` | `75.8` (`18.66×`) | `40/16/8.00×`, `270.3` (`5.65×`) | `56/64/8.00×`, `430.3` (`3.97×`) | `63/128/8.00×`, `614.5` (`3.40×`) | `64/256/8.00×`, `874.5` (`4.30×`, `5.95×`, `1.95×`) |
| **OLMoE** (`E=64`) | `zipf_s2.0` | `76.4` (`18.48×`) | `28/16/8.00×`, `200.7` (`7.66×`) | `51/64/8.00×`, `428.0` (`4.00×`) | `53/128/8.00×`, `557.1` (`3.76×`) | `61/256/8.00×`, `889.7` (`4.34×`, `5.83×`, `1.97×`) |
| **OLMoE** (`E=64`) | `collapse` | `76.0` (`18.59×`) | `8/16/8.00×`, `85.7` (`17.95×`) | `8/64/8.00×`, `183.2` (`9.36×`) | `8/128/8.00×`, `329.6` (`6.36×`) | `8/256/8.00×`, `604.2` (`6.13×`, `9.10×`, **`2.30×`**) |
| **Qwen3** (`E=128`) | `zipf_s0.0` (uniform) | `67.6` (`31.24×`) | `79/3/3.00×`, `388.9` (`6.00×`) | `127/9/2.25×`, `632.8` (`3.78×`) | `128/14/1.75×`, `667.6` (`3.65×`) | `128/29/1.81×`, `931.1` (**`2.75×`**, `3.20×`, `1.75×`) |
| **Qwen3** (`E=128`) | `zipf_s0.5` | `65.6` (`32.17×`) | `76/5/5.00×`, `370.7` (`6.35×`) | `122/21/5.25×`, `612.7` (`4.06×`) | `128/39/4.88×`, `706.6` (`3.70×`) | `128/79/4.94×`, `922.1` (`3.27×`, `7.80×`, `1.71×`) |
| **Qwen3** (`E=128`) | `zipf_s1.0` | `67.6` (`31.19×`) | `55/13/13.00×`, `287.1` (`8.45×`) | `105/51/12.75×`, `550.5` (`4.86×`) | `118/105/13.12×`, `700.7` (`4.45×`) | `127/211/13.19×`, `919.6` (`6.05×`, `10.82×`, `1.78×`) |
| **Qwen3** (`E=128`) | `zipf_s1.5` | `67.6` (`31.17×`) | `43/16/16.00×`, `237.6` (`10.28×`) | `75/64/16.00×`, `438.5` (`6.27×`) | `102/128/16.00×`, `647.0` (`5.00×`) | `118/256/16.00×`, `919.5` (`6.37×`, `10.99×`, `1.84×`) |
| **Qwen3** (`E=128`) | `zipf_s2.0` | `68.1` (`30.99×`) | `31/16/16.00×`, `178.2` (`13.69×`) | `59/64/16.00×`, `370.7` (`7.43×`) | `67/128/16.00×`, `508.9` (`6.39×`) | `95/256/16.00×`, `819.2` (`7.06×`, `12.01×`, `1.99×`) |
| **Qwen3** (`E=128`) | `collapse` | `67.9` (`31.03×`) | `8/16/16.00×`, `76.6` (`31.89×`) | `8/64/16.00×`, `158.1` (`17.38×`) | `8/128/16.00×`, `273.8` (`11.80×`) | `8/256/16.00×`, `519.3` (`10.86×`, `19.13×`, `2.17×`) |

### 2D `(B, Skew)` Crossover Matrix — SM 8.9 (RTX 4050 Laptop)

| Model | Regime | `B=1` (`Det µs`, `PadFP16/Det`) | `B=16` (`Det µs`, `PadFP16/Det`) | `B=64` (`Det µs`, `PadFP16/Det`) | `B=128` (`Det µs`, `PadFP16/Det`) | `B=256` (`Det µs`, `PadFP16/Det`, `PadW4/Det`, `Phase2/Det`) |
|---|---|---:|---:|---:|---:|---|
| **OLMoE** (`E=64`) | `zipf_s0.0` | `181.2` (`28.05×`) | `1025.0` (`5.03×`) | `1218.6` (`3.82×`) | `1802.2` (`2.64×`) | `3397.6` (**`1.68×`**, **`1.41×`**, **`1.18×`**) |
| **OLMoE** (`E=64`) | `zipf_s0.5` | `177.2` (`25.03×`) | `1085.4` (`4.21×`) | `1323.0` (`3.58×`) | `2158.6` (`2.64×`) | `2874.4` (`2.54×`, `2.75×`, `1.43×`) |
| **OLMoE** (`E=64`) | `zipf_s1.0` | `171.0` (`25.92×`) | `809.0` (`5.70×`) | `1330.2` (`3.82×`) | `2133.0` (`3.41×`) | `2851.8` (`4.45×`, `4.64×`, `1.44×`) |
| **OLMoE** (`E=64`) | `zipf_s1.5` | `172.0` (`26.39×`) | `758.8` (`6.88×`) | `1819.6` (`2.81×`) | `1916.9` (`4.12×`) | `2969.6` (`4.20×`, `4.55×`, `1.38×`) |
| **OLMoE** (`E=64`) | `zipf_s2.0` | `172.0` (`25.76×`) | `532.5` (`8.69×`) | `1524.7` (`3.38×`) | `1587.2` (`4.53×`) | `2741.2` (`4.57×`, `4.83×`, `1.47×`) |
| **OLMoE** (`E=64`) | `collapse` | `172.0` (`29.86×`) | `179.2` (`25.45×`) | `447.5` (`11.44×`) | `1186.8` (`7.07×`) | `1431.6` (`8.63×`, `9.85×`, `1.48×`) |
| **Qwen3** (`E=128`) | `zipf_s0.0` | `145.4` (`46.52×`) | `1256.4` (`5.31×`) | `3031.0` (`2.25×`) | `2225.2` (`3.14×`) | `3019.8` (**`2.40×`**, `1.78×`, `2.30×`) |
| **Qwen3** (`E=128`) | `zipf_s0.5` | `169.0` (`40.73×`) | `1077.2` (`6.25×`) | `2452.5` (`2.89×`) | `2447.4` (`3.22×`) | `2982.9` (`4.02×`, `4.25×`, `2.20×`) |
| **Qwen3** (`E=128`) | `zipf_s1.0` | `155.6` (`48.03×`) | `860.2` (`8.02×`) | `1550.3` (`5.42×`) | `2155.5` (`4.33×`) | `2781.2` (`6.61×`, `7.98×`, `2.19×`) |
| **Qwen3** (`E=128`) | `zipf_s1.5` | `141.3` (`50.66×`) | `772.1` (`8.98×`) | `1160.2` (`7.92×`) | `2815.0` (`3.90×`) | `3055.6` (`6.20×`, `6.99×`, `1.97×`) |
| **Qwen3** (`E=128`) | `zipf_s2.0` | `185.3` (`35.82×`) | `1001.5` (`6.92×`) | `957.4` (`8.10×`) | `1735.7` (`6.89×`) | `2731.0` (`8.27×`, `8.62×`, `1.92×`) |
| **Qwen3** (`E=128`) | `collapse` | `160.8` (`42.04×`) | `178.2` (`39.03×`) | `389.1` (`22.71×`) | `948.2` (`11.72×`) | `1379.3` (`15.45×`, `17.44×`, **`1.20×`**) |

### Honest Crossover & Unfavorable-Regime Analysis

1. **Where `padded_batched_fp16` closes in (and extrapolated crossover `B*`):**
   * At `B <= 64`, `padded_batched_fp16` is strictly DRAM-bound reading `100%` of all `E` FP16 weights (`768 MiB` OLMoE, `1,152 MiB` Qwen3 — `3.88×` larger than W4A16) regardless of `active_experts`, producing flat `~1.4–1.6 ms` (`SM 7.5`) / `~4.4–5.1 ms` (`SM 8.9`) floors on OLMoE and `~2.1–2.5 ms` (`SM 7.5`) / `~6.7–7.8 ms` (`SM 8.9`) floors on Qwen3.
   * Only under **idealized uniform routing (`zipf_s0.0`) at `B = 128..256`**—where `pad_waste` drops to `1.41×–1.81×` and all `E` experts are active—does `padded_batched_fp16`'s superior large-tile FP16 cuBLAS compute slope (`0.67 µs/tok` on OLMoE SM 7.5 vs Baryte's `2.43 µs/tok`) begin closing the gap (`3.51× -> 2.53× -> 1.78×` on SM 7.5; `3.82× -> 2.64× -> 1.68×` on SM 8.9). Linear extrapolation of `B=128 -> 256` slopes puts the idealized uniform (`s=0.0`) crossover at **`B* ≈ 670–700`** for OLMoE (`E=64`, `M_per_expert ≈ 84`) and **`B* ≈ 1,250–1,700`** for Qwen3 (`E=128`), where `padded_batched_fp16`'s `~1.2×` uniform waste finally loses less compute than Baryte's live INT4 dequant + 16-row `TileDesc` weight reloading.
   * As soon as routing has realistic skew (`s >= 0.5` or any real OLMoE/Qwen3 layer), `M_pad` grows proportionally to `skew × mean_bucket`, inflating `padded_batched_fp16`'s compute slope by `3×–8×` and **preventing any crossover** (`PadFP16 / Det >= 2.04×` on OLMoE `L3_min` and `>= 3.21×` on `L12_med` / `L36_med` at `B = 256`).
2. **Where `phase2_naive_w4a16` closes in (`1.18×–1.45×` at `B = 256` and `collapse`):**
   * On `SM 8.9`, the closest non-Baryte-4stage baseline anywhere in the entire 3,654-case matrix is C++ `phase2_naive_w4a16` at **`1.18×`** (`olmoe zipf_s0.0 B=256`, `real_L3_min B=256`), **`1.20×`** (`qwen3 collapse B=256`), and **`1.22×`** (`olmoe real_L12_med B=256`); on `SM 7.5`, `phase2_naive_w4a16` closes to **`1.36×`** (`olmoe collapse B=256`) and **`1.45×`** (`qwen3 collapse B=256`).
   * **Root cause:** Baryte Stages 3 & 4 fix `kMoeTileRows = 16`, so when a single expert accumulates `64–256` tokens, its W4A16 weights are reloaded `ceil(M / 16)` times from L2/DRAM. In contrast, Phase 2's `launch_w4a16_linear` dispatches `D2.3`/`D2.4`'s `64×64`/`64×128`/`128×128` GEMM tiles (`4×–8×` higher weight reuse per CTA), which eventually amortizes Phase 2's D2H sync and per-expert launch overhead when only `8` hot experts carry `256` rows each. Supporting a `32`- or `64`-row `TileDesc` path for prefill `B >= 256` is the single clearest future compute optimization identified by this study.
3. **Where `baryte_4stage_atomic` beats `baryte_4stage_det`:**
   * On `SM 7.5` (`collapse B=128..256`), `atomic` beats `det` by `5%–6.7%` (`486.5 vs 519.3 µs` Qwen3 `collapse B=256`) because `16 MiB` of deterministic `[256, 8, 2048]` FP32 partial staging is a larger fraction of the fast `~0.5 ms` collapsed kernel time. On `SM 8.9` steady-state NCU at `B=256`, `atomic` beats `det` by `5.2%` (`2208.4 vs 2322.4 µs` OLMoE, `2350.1 vs 2472.3 µs` Qwen3).

---

## 5. Full 4-Stage Atomic vs. Deterministic, CUDA Graphs & Python Dispatch

Comparing all four Baryte execution surfaces (`C++ eager`, `C++ CUDA Graph`, `Python baryte_ops eager`, `Python baryte_ops CUDA Graph`) on clock-stable `SM 7.5` (`real_L12_med` and `real_L36_med`):

| Model (`SM 7.5`) | B | `cpp_atm` (µs) | `cpp_det` (µs) | `Det / Atm` | `cpp_gdet` (µs) | Graph Gain (`det/gdet`) | `py_det` (µs) | `py_det / cpp_det` | `py_gdet` (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMoE `real_L12_med` | 1 | `71.7` | `75.8` | `1.06×` | `73.3` | `1.03×` | `70.7` | `0.93×` | `73.6` |
| OLMoE `real_L12_med` | 4 | `148.1` | `151.6` | `1.02×` | `152.1` | `1.00×` | `150.1` | `0.99×` | `149.5` |
| OLMoE `real_L12_med` | 16 | `301.1` | `303.2` | `1.01×` | `303.5` | `1.00×` | `303.9` | `1.00×` | `305.1` |
| OLMoE `real_L12_med` | 64 | `458.5` | `459.3` | `1.00×` | `456.8` | `1.01×` | `460.7` | `1.00×` | `463.1` |
| OLMoE `real_L12_med` | 256 | `888.5` | `901.5` | `1.01×` | `906.8` | `0.99×` | `899.1` | `1.00×` | `906.4` |
| Qwen3 `real_L36_med` | 1 | `69.6` | `67.6` | `0.97×` | `65.4` | `1.03×` | `64.6` | `0.96×` | `64.5` |
| Qwen3 `real_L36_med` | 4 | `149.0` | `146.6` | `0.98×` | `147.5` | `0.99×` | `147.6` | `1.01×` | `149.6` |
| Qwen3 `real_L36_med` | 16 | `339.3` | `337.9` | `1.00×` | `340.5` | `0.99×` | `337.6` | `1.00×` | `340.0` |
| Qwen3 `real_L36_med` | 64 | `540.5` | `543.0` | `1.00×` | `543.7` | `1.00×` | `542.7` | `1.00×` | `546.6` |
| Qwen3 `real_L36_med` | 256 | `895.0` | `897.7` | `1.00×` | `896.7` | `1.00×` | `905.0` | `1.01×` | `903.2` |

Key observations:
* **Full-pipeline `Det / Atm` dilution:** Across all 126 shapes on `SM 7.5`, `Det / Atm` spans `0.925×–1.067×` with median **`1.006×`** (`0.97×–1.02×` across `B=4..256` real routing). Because bitwise-deterministic mode costs `< 2%` end-to-end on real routing (`~5%` on SM 8.9 at `B=256`) while eliminating 100% of run-to-run FP16 bit flips, `deterministic=True` is cheap enough to recommend as the default for reproducible decode and moderate-batch serving.
* **CUDA Graph launch savings:** Most pronounced on Windows WDDM (`SM 8.9`) at `B = 1`, where `baryte_4stage_graph_det` saves `12–16 µs` (`1.07×–1.12×`: `167.9 vs 180.2 µs` OLMoE, `139.3 vs 155.6 µs` Qwen3); on Linux `SM 7.5`, single-layer graph replay saves `2–5 µs` at `B = 1` (`1.03×–1.08×`: `73.3 vs 75.8 µs` OLMoE `L12`, `62.4 vs 67.6 µs` Qwen3 `L30`), which compounds across 16–48 transformer layers during full-model decode.
* **Zero Python per-stage overhead:** Wrapping all four stages into one `baryte::moe_w4a16_forward` C++ op keeps `baryte_ops_det` within **`±1%`** of raw C++ `baryte_4stage_det` across `B = 4..256` on Linux `SM 7.5`. (On Windows `SM 8.9`, PyTorch eager showed occasional `1.4×–1.9×` latency spikes at `B=32..256` due to WDDM + laptop thermal throttling in the separate Python sweep; `baryte_ops_graph_det` closed most of that gap.)

---

## 6. SM 8.9 Nsight Compute Per-Stage Breakdown (and Standing SM 7.5 Policy)

Nsight Compute 2024.1.1 captured all **104 profiled kernel launches** (`16` pre-verify Stage 1–2 checks across `8` shapes + `88` profiled 4-stage kernels: `8` atomic × `6` + `8` det × `5`) across OLMoE `real_L12_med` and Qwen3 `real_L36_med` at `B ∈ {1, 16, 64, 256}` in both `atomic` and `det` modes (`--clock-control none --cache-control all`). Recall on AD107 (RTX 4050 Laptop):
* `dram__throughput.avg.pct_of_peak_sustained_elapsed` saturates the 96-bit GDDR6 bus at **`~45%–48.3%`** verbatim NCU.
* `sm__pipe_tensor_cycles_active` for FP32-accumulate `mma.m16n8k16.f32.f16.f16.f32` has an exact **`50.0%`** hardware ceiling on consumer Ada.

| Model & B | Mode | Total NCU µs | S1 Router µs (%) | S2 Align µs (%) | S3 GateUp µs (%) | S4 Down µs (%) | S4 Aux µs (%) | S3/S4 Regs | S3/S4 Occ % | S3/S4 DRAM % | S3/S4 TC % | S3/S4 LongSB % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMoE `B=1` | `atomic` | `231.6` | `11.4` (`4.9%`) | `3.0` (`1.3%`) | `140.1` (`60.5%`) | `72.8` (`31.4%`) | `4.3` (`1.8%`) | `122/120` | `32.9/32.8` | `47.0/45.6` | `0.0/0.0` | `90.0/87.4` |
| OLMoE `B=1` | `det` | `185.4` | `8.8` (`4.7%`) | `2.5` (`1.4%`) | `112.4` (`60.6%`) | `59.1` (`31.9%`) | `2.6` (`1.4%`) | `122/120` | `32.8/32.7` | `46.0/44.1` | `0.0/0.0` | `87.1/83.4` |
| OLMoE `B=16` | `atomic` | `1011.5` | `10.0` (`1.0%`) | `2.6` (`0.3%`) | `619.2` (`61.2%`) | `375.0` (`37.1%`) | `4.6` (`0.5%`) | `122/120` | `33.1/33.1` | `48.2/48.2` | `3.1/2.6` | `82.6/77.1` |
| OLMoE `B=16` | `det` | `969.3` | `9.8` (`1.0%`) | `2.6` (`0.3%`) | `627.6` (`64.7%`) | `320.8` (`33.1%`) | `8.6` (`0.9%`) | `122/120` | `33.0/33.1` | `48.3/47.5` | `3.2/3.0` | `81.5/80.5` |
| OLMoE `B=64` | `atomic` | `1384.0` | `10.0` (`0.7%`) | `4.3` (`0.3%`) | `913.9` (`66.0%`) | `448.3` (`32.4%`) | `7.5` (`0.6%`) | `122/120` | `33.0/33.1` | `47.7/47.4` | `13.2/13.4` | `72.1/69.8` |
| OLMoE `B=64` | `det` | `1254.8` | `9.5` (`0.8%`) | `4.3` (`0.3%`) | `798.1` (`63.6%`) | `418.6` (`33.4%`) | `24.3` (`1.9%`) | `122/120` | `32.7/32.7` | `47.6/46.5` | `16.0/15.5` | `54.9/64.9` |
| OLMoE `B=256` | `atomic` | `2208.4` | `12.7` (`0.6%`) | `5.2` (`0.2%`) | `1436.7` (`65.1%`) | `733.5` (`33.2%`) | `20.4` (`0.9%`) | `122/120` | `29.4/30.4` | `44.6/41.8` | `27.8/27.9` | `40.5/41.7` |
| OLMoE `B=256` | `det` | `2322.4` | `12.6` (`0.5%`) | `5.1` (`0.2%`) | `1436.6` (`61.9%`) | `776.9` (`33.5%`) | `91.1` (`3.9%`) | `122/120` | `29.3/31.8` | `44.6/43.3` | `27.8/26.1` | `39.3/47.5` |
| Qwen3 `B=1` | `atomic` | `133.3` | `10.7` (`8.0%`) | `3.1` (`2.3%`) | `74.9` (`56.2%`) | `40.9` (`30.7%`) | `3.7` (`2.8%`) | `127/128` | `31.7/32.5` | `45.7/42.1` | `0.0/0.0` | `79.6/77.7` |
| Qwen3 `B=1` | `det` | `133.9` | `11.7` (`8.8%`) | `3.0` (`2.2%`) | `75.4` (`56.3%`) | `41.2` (`30.8%`) | `2.6` (`1.9%`) | `127/128` | `31.6/32.5` | `45.4/41.7` | `0.0/0.0` | `77.0/76.9` |
| Qwen3 `B=16` | `atomic` | `931.9` | `11.9` (`1.3%`) | `2.8` (`0.3%`) | `605.6` (`65.0%`) | `306.9` (`32.9%`) | `4.7` (`0.5%`) | `127/128` | `33.0/33.1` | `48.1/47.8` | `1.6/1.4` | `75.0/73.0` |
| Qwen3 `B=16` | `det` | `994.8` | `13.0` (`1.3%`) | `2.8` (`0.3%`) | `657.7` (`66.1%`) | `313.6` (`31.5%`) | `7.7` (`0.8%`) | `127/128` | `33.1/33.0` | `48.3/47.3` | `1.3/1.4` | `71.8/73.1` |
| Qwen3 `B=64` | `atomic` | `1486.2` | `14.1` (`0.9%`) | `4.8` (`0.3%`) | `967.5` (`65.1%`) | `492.7` (`33.2%`) | `7.2` (`0.5%`) | `127/128` | `33.1/33.1` | `48.0/47.6` | `10.8/10.9` | `71.8/65.1` |
| Qwen3 `B=64` | `det` | `1533.7` | `12.8` (`0.8%`) | `4.5` (`0.3%`) | `967.7` (`63.1%`) | `524.0` (`34.2%`) | `24.6` (`1.6%`) | `127/128` | `33.1/32.4` | `48.0/46.1` | `10.5/14.0` | `72.3/60.4` |
| Qwen3 `B=256` | `atomic` | `2350.1` | `22.5` (`1.0%`) | `5.6` (`0.2%`) | `1505.7` (`64.1%`) | `798.4` (`34.0%`) | `18.0` (`0.8%`) | `127/128` | `32.5/33.3` | `47.3/46.4` | `23.7/21.2` | `52.5/58.0` |
| Qwen3 `B=256` | `det` | `2472.3` | `24.2` (`1.0%`) | `6.2` (`0.2%`) | `1502.7` (`60.8%`) | `847.6` (`34.3%`) | `91.6` (`3.7%`) | `127/128` | `32.5/33.3` | `47.4/46.7` | `23.3/20.6` | `54.5/59.1` |

*Per-stage insight:*
* **Stages 1 + 2 (`router_topk` + `align_plan`)** consume only `11.3–14.7 µs` at `B = 1` (`6.1%–11.0%` of total time) and drop to **`<= 1.6%` (`12.4–30.4 µs`) for `B >= 16`**.
* **Stages 3 + 4 (`gate_up_swiglu` + `down_scatter`)** account for **`95%–98%`** of runtime at `B >= 16` (`~64%` Stage 3 + `~33%` Stage 4, matching their exact `2:1` weight/FLOP ratio!). They saturate the AD107 96-bit DRAM bus (`45.4%–48.3%` NCU DRAM) at `B = 1..64` (`70%–90%` long-scoreboard stall) and transition smoothly into mixed memory/TC execution at `B = 256` (`27.8%` TC on OLMoE = `55.6%` of AD107 FP32-acc peak; `23.3%` on Qwen3).
* **Stage 4 auxiliary (`segmented_reduce` vs `zero_accum + cast_f32_to_f16`):** `segmented_reduce` runs at `91.9%–92.4%` occupancy and `47.8%–48.0%` DRAM saturation at `B = 256`, adding only `91.1–91.6 µs` (`3.7%–3.9%` of total 4-stage time).
* **Standing SM 7.5 profiling policy:** The shared Turing host's driver restricts GPU performance counters to administrators (`RmProfilingAdminOnly: 1`; see [SM75 hardware counters](moe_align_plan.md#sm75-hardware-counters)), so hardware performance counters (`ncu`) are **not measured** on SM 7.5 and are never inferred from SM 8.9. SM 7.5 verification relies on exclusive CUDA-event sweeps (Section 3–4), `cuobjdump -res-usage` static spill/register checks (`STACK:0, LOCAL:0` across all compiled objects), and `nsys` timeline traces (Section 8).

---

## 7. External Baseline Availability & SM 7.5 Compatibility Matrix

Environment probes ran automatically inside `bench_moe_baselines.py` on both machines:

| Framework / Baseline | Local Windows (`SM 8.9`) | Remote RTX 2080 Ti (`SM 7.5`) | Status & Technical Notes |
|---|---|---|---|
| **PyTorch Eager FP16** (`2.6.0+cu124`) | Installed & benchmarked | Installed & benchmarked | Canonical HF loop; `2.71×–27.72×` slower overall (`5.81×–27.51×` on real routing) than Baryte across both GPUs due to per-expert launch/masking overhead and FP16 weight traffic. |
| **Triton W4A16 MoE** (`triton 3.2.0`) | Not installed (`triton_available: false`) | **Installed, verified & benchmarked** | Zero-host-sync SM75-safe grouped W4A16 kernel (`BLOCK_M=16, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=2`) sharing Baryte's `moe_router_topk`, `moe_align_plan`, and `swiglu_fused`. **126/126 cases passed `assert_w4a16_parity`** (`max_rel_rmse <= 0.000619`). Baryte leads **`1.58×–2.30×` (median `1.73×`)** thanks to fused Gate+Up+SwiGLU epilogue (eliminating `[8*T, 2*I]` DRAM round-trip), dual-regime GEMV (`M <= 4`) + Tensor-Core GEMM (`M = 5..16`) dispatch, and PTX `lop3.b32` magic-bias dequant directly in MMA operand-B register layout. |
| **vLLM** | Not installed (`null`) | Not installed (`null`) | Not benchmarked in D3.5 (scheduled for Phase 5 end-to-end serving `D5.3`). Note: vLLM's Marlin W4A16 MoE kernel requires **`SM >= 8.0`** (Ampere/Ada) and cannot execute natively on Turing `SM 7.5`, where vLLM falls back to Triton/dequant paths. |
| **llama.cpp** (`llama-bench` / `llama-cli`) | Not installed (`null`) | Not installed (`null`) | Not benchmarked in D3.5; deferred to Phase 5 `D5.3` full-model serving benchmarks (`OLMoE-1B-7B` & `Qwen3-30B-A3B`). |
| **SGLang** | Not installed (`null`) | Not installed (`null`) | Not installed on either machine in D3.5. |

---

## 8. Verification Gate & Reproduction

### Verification Summary (Dual-GPU, Zero Warnings, Zero Spills)

| Check | Local Windows (`SM 8.9`, MSVC + CUDA 12.4) | Remote Linux (`SM 7.5`, GCC 13.4 + CUDA 12.4) |
|---|---|---|
| Clean Release build (`-DCMAKE_CUDA_ARCHITECTURES="75;89"`) | **0 warnings** (`92/92` targets, `sm_75` + `sm_89` cubins verified via `cuobjdump -lelf`) | **0 warnings** (`91/91` targets) |
| `cuobjdump -res-usage` (`moe_forward.cu.o*`, `bench_moe_crossover.cu.o*`) | **`STACK:0, LOCAL:0`** on `sm_75` & `sm_89` (`moe_forward`: 0 device kernels; 5 bench helpers: `REG:8–48`) | **`STACK:0, LOCAL:0`** on `sm_75` & `sm_89` |
| Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`, `initcheck`, `--error-exitcode 77`) | **0 errors / 0 hazards** on `MoeForward.*` (`12/12` tests) | **0 errors / 0 hazards** on `MoeForward.*` (`12/12` tests) |
| Full CTest | **102/102 passed** (`24.28s`) | **102/102 passed** (`48.55s`) |
| Full Pytest (`test_moe_forward.py`, `test_moe_crossover_tools.py`, full suite) | **1,560 passed, 16 skipped, 0 failed** (`186.80s`) | **1,560 passed, 16 skipped, 0 failed** (`95.10s`, on-disk `--basetemp`) |
| Nsight Systems (`nsys --cuda-graph-trace=node`) | — (unprivileged Windows host) | Confirmed 4-stage graph replays (`MoeForward.AtomicSymE64Graph`, `DetSymE64Graph`) execute strictly custom kernels with **0 cuBLAS** and **0 intervening host syncs/D2H copies** |
| Timed Benchmark Parity (`sm89_cpp`, `sm89_py`, `sm75_cpp`, `sm75_py`) | **1,764/1,764 `parity_ok: true`** (`max_rel_rmse <= 0.001053`) | **1,890/1,890 `parity_ok: true`** (`max_rel_rmse <= 0.001080`, incl. Triton 3.2.0) |

### Reproduction Commands

```powershell
# --- Local Windows (PowerShell 5.1, SM 8.9) ---
cmake -S . -B build-d35 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;89"
cmake --build build-d35 -j 4
ctest --test-dir build-d35 --output-on-failure

$env:PYTHONUTF8 = '1'
$env:BARYTE_OPS_LIB = (Resolve-Path 'build-d35\python\baryte_ops\_baryte_ops.dll').Path
python -m pytest -q

foreach ($tool in @('memcheck','racecheck','synccheck','initcheck')) {
  compute-sanitizer --tool $tool --error-exitcode 77 build-d35\baryte_moe_kernels_tests.exe --gtest_filter='MoeForward.*'
}

build-d35\baryte_bench_moe_crossover.exe --out sm89_cpp.json
python benchmarks/micro/bench_moe_baselines.py --out sm89_py.json

& 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2024.1.1\target\windows-desktop-win7-x64\ncu.exe' `
  --clock-control none --cache-control all --csv --page raw --kernel-name-base function `
  --kernel-name 'regex:moe_router|moe_align|moe_gate_up|moe_down_scatter|zero_accum|cast_f32_to_f16|segmented_reduce' `
  --metrics launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,gpu__time_duration.sum `
  --log-file sm89_ncu.csv build-d35\baryte_bench_moe_crossover.exe --profile --out sm89_profile.json
```

```bash
# --- Remote Linux (RTX 2080 Ti, SM 7.5) ---
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;89" \
  -DPython3_EXECUTABLE="$(command -v python)"
cmake --build build -j 8
ctest --test-dir build --output-on-failure

BARYTE_OPS_LIB="$PWD/build/python/baryte_ops/lib_baryte_ops.so" \
  python -m pytest -q --basetemp "$PWD/pytest_tmp"
rm -rf "$PWD/pytest_tmp"

for tool in memcheck racecheck synccheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 77 \
    build/baryte_moe_kernels_tests --gtest_filter='MoeForward.*'
done

nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --export=sqlite -o build/d35_graph_trace \
  build/baryte_moe_kernels_tests --gtest_filter='MoeForward.AtomicSymE64Graph:MoeForward.DetSymE64Graph'

./build/baryte_bench_moe_crossover --out sm75_cpp.json
BARYTE_OPS_LIB="$PWD/build/python/baryte_ops/lib_baryte_ops.so" \
  python benchmarks/micro/bench_moe_baselines.py --out sm75_py.json

# Merge & analyze all dual-GPU sweeps
python benchmarks/micro/analyze_moe_crossover.py sm89_cpp.json sm89_py.json sm75_cpp.json sm75_py.json \
  --markdown-out crossover_tables.md --json-out crossover_summary.json
```
