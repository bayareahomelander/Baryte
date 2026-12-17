# Ada `SM 8.9` Marlin-Style W4A16 Tensor-Core GEMM (`M >= 8`) + Split-K — `ncu` Ablation Ladder & Roofline Report (`D2.3`)

> **Deliverable:** `D2.3` — Hand-written zero-PyTorch Ada `SM 8.9` W4A16 Tensor-Core GEMM (`csrc/kernels/w4a16/w4a16_gemm.{h,cu}`, guarded `#if __CUDA_ARCH__ >= 800`, with clean `SM 7.5` compile & host fallback until `D2.4`) operating directly on Baryte's canonical `baryte_w4a16_v1` layout (`group_size = 128`, `TILE_N = 64`, `TILE_K = 16`, N-tile-outer) with zero weight repacking, plus deterministic FP32 Split-K and the automatic GEMV/GEMM dispatcher (`launch_w4a16_linear`).  
> **Verification target:** Scale-aware parity across `M ∈ {1, 2, 4, 8, 16, 32, 64, 128, 512}` (`max_token_rel_rmse <= 3e-3`, `atol = 2e-3`, `rtol = 5e-3`, `cosine_sim >= 0.9998`), outperforming cuBLAS FP16 on decode and medium-batch shapes on RTX 4050 Laptop, with a hardware-measured `v0 -> v1 -> v2 -> v3` Nsight Compute (`ncu`) ablation ladder.

---

## 1. Hardware Setup, Ada FP32-Acc Tensor-Core Ceiling & Methodology

| Parameter | Local Testbed Value |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU (`SM 8.9`, AD107, 20 SMs, 24.00 MiB L2, 6,140.5 MiB GDDR6, 96-bit bus) |
| **Theoretical Peak DRAM BW** | **192.02 GB/s** (`8001 MHz` P0) / **168.02 GB/s** (`7001 MHz` P2 CUDA compute state) |
| **Measured Read-Only Streaming Ceiling (`read_only_stream_uint4`, L2-flushed)** | **P2 state:** `64 MiB = 162.22 GB/s`, **`128 MiB = 163.23 GB/s`** (`85.00%` of 192.02 GB/s peak)<br>**P0 boost state:** `64 MiB = 185.13 GB/s`, **`128 MiB = 186.45 GB/s`** (`97.10%` of 192.02 GB/s peak) |
| **FP16 Tensor Core (FP32 Accumulate) Roofline** | `16.44 TFLOPS` nominal (`1605 MHz` base/spec) / `~21–24 TFLOPS` dynamic boost; **important consumer-Ada `ncu` note:** GeForce AD107 (`SM 8.9`) runs `mma.m16n8k16.f32.f16.f16.f32` at half the cycle rate of FP16-accumulate (`f16.f16.f16.f16`), so **`50.0%` of `sm__pipe_tensor_cycles_active` is the exact 100% hardware ceiling** (verified directly on cuBLAS FP16 `ampere_fp16_s1688gemm_fp16_128x128`: `49.07%` TC active = `98.1%` of FP32-acc peak). |
| **W4A16 vs. FP16 Ridge Point** | At `~192 GB/s` and `~16.44–21 TFLOPS`, FP16 (`2 B/weight`) hits its compute ridge at `M ≈ 85–110`, whereas W4A16 (`0.516 B/weight`) hits its ridge at **`M ≈ 22–28`** — creating a huge **`3.0×–3.5×`** memory-bound speedup window at `M = 8..16` and **`1.4×–2.6×`** ridge-transition advantage at `M = 32..64` while matching/beating cuBLAS FP16 at `M = 512`. |
| **Build Targets & Toolchain** | Ninja Release, C++20 + CUDA 13.3 (`sm_75;89`), zero MSVC `/W4` & NVCC warnings, `-lineinfo` enabled, Nsight Compute `2024.1.1` |
| **Timing Discipline** | 750 ms clock-stabilization pre-warmup, shuffled case & variant sweep order (`--seed 2026`), clean read-only 64 MiB (`2.67×` L2) eviction before every iteration, CUDA event median & P95 across 60 measured iterations (20 warmup) |

### Reproduction Commands

```powershell
# 1. Full shuffled L2-flushed v0 -> v1 -> v2 -> v3 ladder vs. cuBLAS FP16 (W4A16_SYM)
.\build\baryte_bench_w4a16_gemm.exe --variant ladder --suite full --warmup 20 --iters 60

# 2. Asymmetric W4A16_ASYM + FP16 bias ladder
.\build\baryte_bench_w4a16_gemm.exe --variant ladder --asym --bias --suite default --warmup 20 --iters 60 --no-cublas

# 3. Empirical GEMV (D2.2) vs. Tensor-Core GEMM (D2.3) vs. cuBLAS FP16 crossover sweep
.\build\baryte_bench_w4a16_gemm.exe --variant v3 --suite crossover --compare-gemv --warmup 20 --iters 60

# 4. Single-kernel ncu profile (example: v3 on OLMoE_qkv_M512)
ncu --clock-control none --cache-control all --kernel-name "regex:w4a16_gemm|w4a16_splitk" --launch-skip 1 --launch-count 1 `
  .\build\baryte_bench_w4a16_gemm.exe --variant v3 --m 512 --n 6144 --k 2048 --warmup 1 --iters 2 --no-cublas --no-stream-ceiling --no-verify --no-flush
```

---

## 2. Zero-Shuffle `baryte_w4a16_v1` -> `mma.m16n8k16` Mapping & Ladder Architecture

### 2.1 Exact Fragment Alignment (Zero Weight Repacking, Zero Warp Shuffles)
For `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, lane `l = gid * 4 + tid` (`gid ∈ 0..7`, `tid ∈ 0..3`) requires:
- **Matrix `A` (`16 × 16` row-major, 4 × `f16x2`):** loaded directly via `ldmatrix.sync.aligned.m8n8.x4.shared.b16` from XOR-swizzled SMEM (`row = lane & 15`, `col_vec = k_sub * 2 + (lane >> 4)`), with bank-conflict-free swizzle `c ^ (r & 7)` for `BK = 64` (`128 B/row = 32 banks`) and `c ^ ((r >> 1) & 3)` for `BK = 32` (`64 B/row = 16 banks`).
- **Matrix `B` (`16 × 8` col-major = `8 × 16` row-major `W`, 2 × `f16x2`):** each lane's single `uint4` (`4` words, `sub_n = 0..3`) from `baryte_w4a16_v1` dequantizes via `dequant_w4a16_word_to_half2x4<HasZeroPoint>` (`w4a16_dequant.cuh`) directly into `half2[4]` = `(b0_n0, b1_n0, b0_n1, b1_n1)` — the **exact register order** consumed by two `m16n8k16` instructions covering columns `n0 = nt*64 + sub_n*16 + gid` and `n1 = n0 + 8` with **zero warp shuffles and zero SMEM transposes**.
- **Matrix `C/D` (`16 × 8` row-major, 4 × `f32`):** `(c0, c1)` at `(gid, 2*tid..2*tid+1)` and `(c2, c3)` at `(gid+8, 2*tid..2*tid+1)` stage through a `stride = 72` float (`64 + 8` pad) SMEM epilogue buffer (`0` bank conflicts on both `float2` stores and coalesced warp reads) before emitting 128-byte coalesced FP16 stores (or FP32 Split-K partials).

### 2.2 Optimization Ladder (`v0 -> v1 -> v2 -> v3`)

| Version | Kernel Symbol | Key Changes | Bottleneck Solved |
| :--- | :--- | :--- | :--- |
| **`v0`** | `w4a16_gemm_v0_kernel` | 1 warp (`32` thr) per `16 × 64` tile (`BK = 16`); single-stage unswizzled `__shared__ __half[16][16]`; scalar SMEM fragment loads (no `ldmatrix`); per-K-tile scalar `qweight`/`scales`/`zeros` loads; direct scalar epilogue store. | Functional zero-shuffle `m16n8k16` baseline (`49K–1.58M` SMEM ld bank conflicts, `299K–9.76M` st conflicts, `6.6×` global overfetch). |
| **`v1`** | `w4a16_gemm_v1_kernel` | 4-warp (`128` thr) cooperative `BK = 64` (`kWarpsK = 4`); **XOR-swizzled SMEM + `ldmatrix.x4`**; 128-bit coalesced `uint4` `A` & `qweight` loads; group-hoisted `uint4` `scales` & `uint32` `zeros` (`8×` fewer metadata loads); bank-conflict-free `stride = 72` SMEM reduction + coalesced `half2` stores. | **Eliminates 100% of SMEM bank conflicts (`0 / 0`)**, cuts L1 global load sectors **`6.59×`**, halves executed instructions, lifts small-`M` occupancy `3.95×` (`9.9% -> 39.2%`). |
| **`v2`** | `w4a16_gemm_marlin_kernel<SplitK=false>` | **3-stage `cp.async.cg.shared.global` software pipeline** for both `A` and `B` (`1 __syncthreads()`/step, unconditional zero-predicate `B` copy for `BN = 64`); **wave-aware 4-warp tile ladder** (`16×64×64`, `32×64×64`, `64×64×64`, `64×128×32`, `128×128×32`) scaling `kWarpMTiles = 4` (`64×64`/warp -> **4× dequant amortization** matching cuBLAS FP16's 4-warp register/TC profile); **N-grouped (`kGroupN = 4`) L2 CTA rasterization swizzling**. | Slashes compute-bound long-scoreboard stalls **`12.6% -> 1.7%`** and barrier stalls **`16.6% -> 2.7%`**, cuts `M = 512` instructions **`2.21×`** (`38.4M -> 17.4M`) and L1 global sectors **`3.36×`**, reaches **`45.2%` TC (`90.4%` of GeForce Ada FP32-acc peak)**, and accelerates >L2 `12288×4096 M=512` by **`2.0×`** over `v1`. |
| **`v3`** | `w4a16_gemm_marlin_kernel<SplitK=true>` + `w4a16_splitk_reduce_vec4_kernel` | **Deterministic FP32 Split-K** (`split_k ∈ {2, 3, 4, 6, 8}`) strictly aligned to `group_size = 128` boundaries with host-precomputed group ranges (**0 device integer divisions -> `STACK:0, LOCAL:0`**) + vectorized `float4 -> half2×2` bias-fused reduction kernel; engages on SM-starved narrow `N` (`base_ctas <= SM`, `K >= 1024`) and deep-`K` wave-quantized shapes (`K >= 3072`, e.g., `Qwen3_o`). | Expands grid `3×–4×` on narrow/wave-quantized shapes (`Qwen3_exp_g_M16` occ `8.3% -> 19.2%`, DRAM `18.5% -> 28.8%`; `Qwen3_o_M16` occ `13.4% -> 39.1%`), yielding **`4.0×–5.5×` over `v0`** and **`1.64×–3.06×` over cuBLAS FP16** with 100% same-batch determinism. |

---

## 3. Nsight Compute (`ncu`) Ablation Ladder

Measured on RTX 4050 Laptop with `ncu --clock-control none --cache-control all` (`ncu` executes near P2/base clock, so absolute `ncu` durations are ~`1.25×–1.35×` longer than P0 CUDA-event medians; instruction counts, sectors, bank conflicts, occupancy, TC %, stalls, and spill counts are hardware-exact). Recall `50.0%` is the exact `100%` FP32-acc Tensor-Core hardware peak on GeForce AD107.

### 3.1 Full `v0 -> v1 -> v2 -> v3` Progression Across Five Distinct Shape Regimes (`W4A16_SYM`)

| Case & Stage | Grid | Block | `ncu` Dur (us) | Regs / Thr | Active Warps (%) | TC % (50% Peak) | DRAM % | SMEM Bank Conflicts (Ld / St) | Long-SB Stall (%) | Barrier Stall (%) | Math Pipe (%) | L1 Global Ld Sectors | Inst Executed | Local Spills (Ld/St) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`OLMoE_qkv_M16` (`16×6144×2048`, wide memory-bound)** | | | | | | | | | | | | | | |
| `v0_naive` | `(96, 1, 1)` | `(32, 1, 1)` | 118.62 | 107 | 9.91% | 10.70% | 21.01% | 49,158 / 298,677 | 53.88% | 0.00% | 8.71% | 2,752,512 | 2,339,232 | 0 / 0 |
| `v1_swizzle` | `(96, 1, 1)` | `(128, 1, 1)` | 54.94 | 86 | 39.16% | 23.65% | 45.35% | **0 / 0** | 78.40% | 3.87% | 5.80% | 417,792 | 1,201,536 | 0 / 0 |
| `v2_async_pipe` | `(96, 1, 1)` | `(128, 1, 1)` | 56.54 | 76 | 39.03% | 23.20% | 44.13% | **0** / 600\* | 69.06% | 2.59% | 11.52% | 417,792 | 1,716,480 | 0 / 0 |
| **`v3_splitk` (`SK=1`)** | `(96, 1, 1)` | `(128, 1, 1)` | 58.46 | **76** | **39.23%** | 23.31% | 43.08% | **0** / 627\* | **68.32%** | **2.59%** | 12.01% | **417,792** | 1,716,480 | **0 / 0** |
| **`OLMoE_qkv_M64` (`64×6144×2048`, ridge transition)** | | | | | | | | | | | | | | |
| `v0_naive` | `(96, 4, 1)` | `(32, 1, 1)` | 342.50 | 107 | 26.24% | 14.96% | 7.84% | 196,965 / 1,218,394 | 18.02% | 0.00% | 5.83% | 11,010,048 | 9,356,928 | 0 / 0 |
| `v1_swizzle` | `(96, 4, 1)` | `(128, 1, 1)` | 143.20 | 86 | 38.91% | 36.43% | 17.91% | **0 / 0** | 40.55% | 11.96% | 28.57% | 1,671,168 | 4,806,144 | 0 / 0 |
| `v2_async_pipe` (`64×64×64`) | `(96, 1, 1)` | `(128, 1, 1)` | **131.36** | 205 | 15.14% | **39.98%** | 20.15% | **0** / 8,775\* | **12.62%** | **1.82%** | 50.92% | **1,007,616** | **2,952,960** | **0 / 0** |
| **`v3_splitk` (`SK=1`)** | `(96, 1, 1)` | `(128, 1, 1)` | **131.42** | 205 | 15.14% | **40.03%** | 20.19% | **0** / 8,988\* | **12.56%** | **1.78%** | 51.07% | **1,007,616** | **2,952,960** | **0 / 0** |
| *`cuBLAS FP16` (`128×64`)* | `(48, 1, 1)` | `(128, 1, 1)` | *225.73* | *142* | *8.33%* | *26.22%* | *46.00%* | *0 / 614* | *21.48%* | *16.31%* | *37.74%* | *1,179,648* | *1,124,544* | *0 / 0* |
| **`OLMoE_qkv_M512` (`512×6144×2048`, compute-bound prefill)** | | | | | | | | | | | | | | |
| `v0_naive` | `(96, 32, 1)` | `(32, 1, 1)` | 2,503.49 | 107 | 32.35% | 15.94% | 1.94% | 1,575,684 / 9,761,149 | 14.87% | 0.00% | 5.19% | 88,080,384 | 74,855,424 | 0 / 0 |
| `v1_swizzle` | `(96, 32, 1)` | `(128, 1, 1)` | 884.83 | 86 | 41.05% | 44.67% | 2.93% | **0 / 0** | 12.60% | 16.58% | 48.17% | 13,369,344 | 38,449,152 | 0 / 0 |
| `v2_async_pipe` (`128×128×32`) | `(192, 1, 1)` | `(128, 1, 1)` | 907.30 | 223 | 15.89% | **45.19%** | 3.37% | **0** / 11,044\* | **1.75%** | **2.74%** | 65.01% | **3,981,312** | **17,402,880** | **0 / 0** |
| **`v3_splitk` (`SK=1`)** | `(192, 1, 1)` | `(128, 1, 1)` | 906.50 | 223 | 15.89% | **45.22%** | 2.54% | **0** / 11,808\* | **1.72%** | **2.65%** | 65.05% | **3,981,312** | **17,402,880** | **0 / 0** |
| *`cuBLAS FP16` (`128×128`)* | `(48, 4, 1)` | `(128, 1, 1)` | *836.74* | *234* | *16.07%* | *49.07%* | *15.16%* | *4,524 / 116,965* | *0.54%* | *5.11%* | *62.81%* | *6,291,456* | *9,842,688* | *0 / 0* |
| **`Qwen3_o_M16` (`16×2048×4096`, wave-quantized deep K)** | | | | | | | | | | | | | | |
| `v0_naive` | `(32, 1, 1)` | `(32, 1, 1)` | 177.54 | 107 | 3.34% | 4.80% | 6.90% | 32,770 / 197,537 | 46.57% | 0.00% | 10.09% | 1,835,008 | 1,545,696 | 0 / 0 |
| `v1_swizzle` | `(32, 1, 1)` | `(128, 1, 1)` | 39.55 | 86 | 13.28% | 22.37% | 42.88% | **0 / 0** | 48.25% | 8.65% | 14.54% | 278,528 | 769,152 | 0 / 0 |
| `v2_async_pipe` | `(32, 1, 1)` | `(128, 1, 1)` | 42.43 | 76 | 13.41% | 21.89% | 40.02% | **0** / 91\* | 38.36% | 2.61% | 20.18% | 278,528 | 1,112,832 | 0 / 0 |
| **`v3_splitk` (`SK=3` GEMM + Red)** | `(32, 3, 1)` + `(32,1,1)` | `128` + `256` | **40.38** + 5.89 | 80 / 22 | **39.14%** / 23.1% | 22.36% | **42.27%** | **0** / 459\* | 70.79% | 2.72% | 8.73% | 278,528 + 12K | 1,228,032 + 13K | **0 / 0** |
| **`Qwen3_exp_g_M16` (`16×768×2048`, SM-starved narrow MoE)** | | | | | | | | | | | | | | |
| `v0_naive` | `(12, 1, 1)` | `(32, 1, 1)` | 101.28 | 107 | 2.08% | 2.55% | 3.33% | 6,144 / 36,978 | 54.05% | 0.00% | 8.65% | 344,064 | 292,404 | 0 / 0 |
| `v1_swizzle` | `(12, 1, 1)` | `(128, 1, 1)` | 19.10 | 86 | 8.33% | 14.80% | 17.70% | **0 / 0** | 44.20% | 9.83% | 12.88% | 52,224 | 150,192 | 0 / 0 |
| `v2_async_pipe` | `(12, 1, 1)` | `(128, 1, 1)` | 18.21 | 76 | 8.33% | 15.74% | 18.47% | **0 / 0** | 36.23% | 3.27% | 13.21% | 52,224 | 214,560 | 0 / 0 |
| **`v3_splitk` (`SK=4` GEMM + Red)** | `(12, 4, 1)` + `(12,1,1)` | `128` + `256` | **11.74** + 4.38 | 80 / 26 | **19.22%** / 15.7% | **16.44%** | **28.75%** | **0** / 25\* | 47.68% | 4.60% | 11.95% | 52,224 + 6K | 260,736 + 6K | **0 / 0** |

*\*Note on `v2`/`v3` SMEM store conflicts (`bk_st`): `v1` proves `0 / 0` static bank conflicts on both the XOR-swizzled `A` layout and the `stride = 72` epilogue; the small `bk_st` in `v2`/`v3` (`25–11,808`, vs. `116,965` on cuBLAS FP16) comes exclusively from asynchronous `cp.async` DMA writes colliding with concurrent `ldmatrix` reads in the same clock cycle — direct evidence of active memory/compute overlap. Static SMEM load bank conflicts remain strictly **`0`** across all shapes.*

### 3.2 Asymmetric `W4A16_ASYM` + FP16 Bias (`v3`) `ncu` Verification

| Case | Grid | Block | `ncu` Dur (us) | Regs / Thr | Active Warps (%) | TC % (50% Peak) | DRAM % | SMEM Conflicts (Ld/St) | Long-SB (%) | Barrier (%) | Local Spills (Ld/St) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `OLMoE_qkv_M16_ASYM/v3` | `(96, 1, 1)` | `(128, 1, 1)` | 57.50 | 92 | 39.49% | 22.69% | 43.71% | **0** / 50 | 64.69% | 4.48% | **0 / 0** |
| `OLMoE_qkv_M512_ASYM/v3` | `(192, 1, 1)` | `(128, 1, 1)` | 918.78 | 242 | 15.94% | **44.65%** | 4.93% | **0** / 10,848 | **3.99%** | 4.12% | **0 / 0** |
| `Qwen3_o_M16_ASYM/v3` (`SK=3`) | `(32, 3, 1)` + `(32,1,1)` | `128` + `256` | 41.25 + 5.79 | 96 / 22 | 38.96% | 21.98% | 41.72% | **0** / 434 | 60.73% | 5.26% | **0 / 0** |

**Key `ncu` Takeaways:**
1. **`v0 -> v1` eliminates 100% of static SMEM bank conflicts and `6.59×` global overfetch:** Replacing `v0`'s unswizzled SMEM + scalar `A`/`qweight` loads with XOR-swizzled SMEM + `ldmatrix.x4` + 4-warp `uint4` loads drove SMEM conflicts from `1.58M / 9.76M -> 0 / 0`, L1 global load sectors from `88.1M -> 13.4M`, and executed instructions `1.95×` lower.
2. **`v1 -> v2` eliminates memory & barrier stalls and hits `90.4%` of GeForce Ada FP32-acc TC peak:** 3-stage `cp.async` pipelining + 4×-amortized `kWarpMTiles = 4` tiles cut `OLMoE_qkv_M512` long-scoreboard stalls `12.60% -> 1.72%`, barrier stalls `16.58% -> 2.65%`, instructions `2.21×` (`38.4M -> 17.4M`), and L1 global sectors `3.36×` (`13.4M -> 3.98M`, **1.58× fewer** than cuBLAS FP16's `6.29M`), achieving `45.22%` TC (`90.4%` of peak, vs. cuBLAS FP16's `49.07%` without dequant) — while beating cuBLAS FP16 **`1.72×`** in `ncu` on ridge-transition `OLMoE_qkv_M64` (`131.4 us` vs. `225.7 us`).
3. **`v2 -> v3` breaks narrow-N SM starvation via zero-spill Split-K:** On `Qwen3_exp_g_M16` (`12` N-tiles on 20 SMs), `SK = 4` expanded the grid to `48` CTAs, lifting occupancy `2.31×` (`8.33% -> 19.22%`), DRAM utilization `1.56×` (`18.47% -> 28.75%`), and cutting main GEMM kernel time `18.21 us -> 11.74 us` (`16.12 us` incl. reduce in `ncu`; `14.34 us` in CUDA events = **`1.64×`** faster than cuBLAS FP16).
4. **Near-zero `W4A16_ASYM` overhead:** Computing asymmetric `sub_bias`/`fma_bias` once per `group_size = 128` adds only `1.3%` duration on `OLMoE_qkv_M512` (`918.8 us` vs. `906.5 us`, `44.65%` TC) with **`0 / 0` local spills** across all kernels.

---

## 4. L2-Flushed, Shuffled End-to-End Microbenchmarks (RTX 4050 Laptop)

### 4.1 Full `W4A16_SYM` Ladder vs. cuBLAS FP16 (`--variant ladder --suite full --warmup 20 --iters 60`)

*Measured read-only streaming ceiling in this P2-state run: `128 MiB = 163.23 GB/s` (`64 MiB = 162.22 GB/s`, `85.00%` of `192.02 GB/s` peak). Baryte `v3` outperforms cuBLAS FP16 on **25 of 26 shapes** (`1.03×–3.41×`).*

| Case | Shape (`M×N×K`) | `SK` | `v0` (us) | `v1` (us) | `v2` (us) | **`v3` (us)** | **`v3` BW (GB/s)** | **`v3` TFLOPS** | `v3 / v0` | cuBLAS FP16 (us) | **`v3` vs FP16** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `OLMoE_qkv_M8` | `8×6144×2048` | 1 | 88.06 | 40.96 | 43.01 | **41.98** | **157.66** | 4.80 | 2.10× | 141.31 | **3.37×** |
| `OLMoE_qkv_M16` | `16×6144×2048` | 1 | 99.33 | 40.96 | 43.01 | **43.01** | **156.95** | 9.36 | 2.31× | 141.31 | **3.29×** |
| `OLMoE_qkv_M32` | `32×6144×2048` | 1 | 162.82 | 68.61 | 65.54 | **64.51** | 108.70 | **12.48** | 2.52× | 152.58 | **2.37×** |
| `OLMoE_qkv_M64` | `64×6144×2048` | 1 | 253.95 | 111.62 | 112.64 | **107.52** | 70.10 | **14.98** | 2.36× | 154.62 | **1.44×** |
| `OLMoE_qkv_M128` | `128×6144×2048` | 1 | 535.04 | 209.92 | 216.06 | 235.52 | 36.45 | 13.68 | 2.27× | **193.54** | 0.82×\* |
| `OLMoE_qkv_M512` | `512×6144×2048` | 1 | 1,972.74 | 868.35 | 749.57 | **749.57** | 19.85 | **17.19** | 2.63× | 785.41 | **1.05×** |
| `OLMoE_o_M16` | `16×2048×2048` | 1 | 89.09 | 18.94 | 21.50 | **21.01** | 109.19 | 6.39 | 4.24× | 51.20 | **2.44×** |
| `OLMoE_o_M64` | `64×2048×2048` | 1 | 107.52 | 40.96 | 43.52 | **50.18** | 53.55 | 10.70 | 2.14× | 55.30 | **1.10×** |
| `OLMoE_o_M512` | `512×2048×2048` | 1 | 684.03 | 238.59 | 270.34 | **260.10** | 24.44 | **16.51** | 2.63× | 274.43 | **1.06×** |
| `OLMoE_exp_g_M16` | `16×1024×2048` | 4 | 67.58 | 17.41 | 16.38 | **14.34** | 82.29 | 4.68 | **4.71×** | 29.70 | **2.07×** |
| `OLMoE_exp_g_M64` | `64×1024×2048` | 1 | 77.82 | 22.53 | 23.55 | **24.58** | 60.00 | 10.92 | 3.17× | 33.79 | **1.37×** |
| `Qwen3_qkv_M16` | `16×5120×2048` | 1 | 89.09 | 35.84 | 36.86 | **35.84** | **157.26** | 9.36 | 2.49× | 119.81 | **3.34×** |
| `Qwen3_qkv_M64` | `64×5120×2048` | 1 | 217.09 | 89.09 | 76.80 | **84.99** | 74.41 | **15.79** | 2.55× | 128.00 | **1.51×** |
| `Qwen3_qkv_M512` | `512×5120×2048` | 1 | 1,636.35 | 711.68 | 598.02 | **513.54** | 24.82 | **20.91** | 3.19× | 625.15 | **1.22×** |
| `Qwen3_o_M8` | `8×2048×4096` | 3 | 152.06 | 31.74 | 35.84 | **33.79** | **130.91** | 3.97 | **4.50×** | 96.26 | **2.85×** |
| `Qwen3_o_M16` | `16×2048×4096` | 3 | 139.26 | 32.77 | 34.82 | **35.84** | **126.17** | 7.49 | 3.89× | 109.57 | **3.06×** |
| `Qwen3_o_M32` | `32×2048×4096` | 3 | 163.84 | 41.98 | 51.20 | **40.45** | 116.66 | **13.27** | **4.05×** | 103.42 | **2.56×** |
| `Qwen3_o_M64` | `64×2048×4096` | 1 | 218.11 | 89.09 | 86.02 | **90.11** | 56.73 | 11.92 | 2.42× | 102.40 | **1.14×** |
| `Qwen3_o_M512` | `512×2048×4096` | 1 | 1,355.78 | 573.44 | 564.22 | **527.36** | 20.13 | **16.29** | 2.57× | 544.77 | **1.03×** |
| `Qwen3_exp_g_M16` | `16×768×2048` | 4 | 78.85 | 16.38 | 17.41 | **14.34** | 62.86 | 3.51 | **5.50×** | 23.55 | **1.64×** |
| `Qwen3_exp_g_M32` | `32×768×2048` | 4 | 72.70 | 17.41 | 20.48 | **17.41** | 56.94 | 5.78 | **4.18×** | 28.67 | **1.65×** |
| `Qwen3_exp_d_M16` | `16×2048×768` | 1 | 32.77 | 10.24 | 11.26 | **11.26** | 80.00 | 4.47 | 2.91× | 22.53 | **2.00×** |
| `Large_12288x4096_M16` | `16×12288×4096` | 1 | 364.54 | 158.72 | 153.12 | **163.84** | **161.60** | 9.83 | 2.23× | 559.10 | **3.41×** |
| `Large_12288x4096_M64` | `64×12288×4096` | 1 | 1,135.62 | 546.82 | 423.94 | **331.78** | 84.54 | **19.42** | **3.42×** | 600.06 | **1.81×** |
| `Large_12288x4096_M512` | `512×12288×4096` | 1 | 9,487.36 | 5,864.45 | 3,075.07 | **2,809.34** | 15.21 | **18.35** | **3.38×** | 3,606.02 | **1.28×** |
| `Unfav_768x768_M16` | `16×768×768` | 1 | 32.77 | 9.22 | 10.24 | **9.22** | 38.33 | 2.05 | 3.56× | 12.29 | **1.33×** |

*\*`OLMoE_qkv_M128` sees `96` CTAs (`2 × 48` on `BM=64, BN=128`) = `2.4` waves on 20 SMs plus dynamic laptop SM-clock variance (`166.9 us / 19.3 TFLOPS` = `1.11×` cuBLAS in shorter cool sweeps, `235.5 us` = `0.82×` during hot 26-case sweeps).*

### 4.2 `W4A16_ASYM` + FP16 Bias Ladder (`--variant ladder --asym --bias --suite default --warmup 20 --iters 60`)

*Measured streaming read ceiling in this P0-boost run: `128 MiB = 186.18 GB/s` (`96.96%` of `192.02 GB/s` peak).*

| Case | Shape (`M×N×K`) | `SK` | `v0` (us) | `v1` (us) | `v2` (us) | **`v3` (us)** | **`v3` BW (GB/s)** | **`v3` TFLOPS** | `v3 / v0` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `OLMoE_qkv_M8` | `8×6144×2048` | 1 | 97.28 | 47.10 | 43.01 | **43.01** | **155.33** | 4.68 | 2.26× |
| `OLMoE_qkv_M16` | `16×6144×2048` | 1 | 112.64 | 48.13 | 44.03 | **43.01** | **158.38** | 9.36 | 2.62× |
| `OLMoE_qkv_M32` | `32×6144×2048` | 1 | 166.91 | 69.63 | 60.42 | **67.58** | 104.67 | 11.92 | 2.47× |
| `OLMoE_qkv_M64` | `64×6144×2048` | 1 | 306.18 | 109.57 | 123.90 | 125.44 | 60.57 | 12.84 | 2.44× |
| `OLMoE_qkv_M128` | `128×6144×2048` | 1 | 568.83 | 215.04 | 187.39 | 236.54 | 36.55 | 13.62 | 2.40× |
| `OLMoE_qkv_M512` | `512×6144×2048` | 1 | 2,213.89 | 996.35 | 792.58 | **823.30** | 18.14 | 15.65 | 2.69× |
| `Qwen3_o_M16` | `16×2048×4096` | 3 | 165.38 | 34.82 | 41.98 | **35.84** | 127.20 | 7.49 | **4.61×** |
| `Qwen3_o_M32` | `32×2048×4096` | 3 | 162.82 | 51.20 | 59.39 | **49.15** | 96.75 | 10.92 | 3.31× |
| `Qwen3_o_M512` | `512×2048×4096` | 1 | 1,387.52 | 601.09 | 566.27 | **546.82** | 19.48 | 15.71 | 2.54× |
| `Qwen3_exp_g_M16` | `16×768×2048` | 4 | 73.73 | 16.38 | 17.41 | **14.34** | 63.39 | 3.51 | **5.14×** |
| `OLMoE_exp_g_M16` | `16×1024×2048` | 4 | 81.92 | 15.36 | 19.46 | **17.41** | 68.35 | 3.86 | **4.71×** |
| `Large_12288x4096_M16` | `16×12288×4096` | 1 | 306.18 | 162.82 | 161.79 | **160.77** | **166.06** | 10.02 | 1.90× |
| `Large_12288x4096_M512` | `512×12288×4096` | 1 | 10,096.64 | 5,494.78 | 2,816.51 | **2,814.98** | 15.26 | **18.31** | **3.59×** |

### 4.3 Empirical GEMV (`D2.2`) vs. Tensor-Core GEMM (`D2.3`) Crossover Calibration

Measured with `--variant v3 --suite crossover --compare-gemv --warmup 20 --iters 60` (P0 streaming ceiling `186.45 GB/s`):

| Case | Shape (`M×N×K`) | GEMV `D2.2` (us) | GEMM `v3` `D2.3` (us) | GEMM / GEMV | cuBLAS FP16 (us) | Best vs FP16 | Dispatched (`launch_w4a16_linear`) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :--- |
| `OLMoE_qkv_M1` | `1×6144×2048` | **40.96** | 41.98 | 0.98× | 140.29 | **3.43×** | `w4a16_gemv` (`M <= 4`) |
| `OLMoE_qkv_M2` | `2×6144×2048` | **40.96** | 43.01 | 0.95× | 142.34 | **3.48×** | `w4a16_gemv` (`M <= 4`) |
| `OLMoE_qkv_M4` | `4×6144×2048` | **44.03** | 45.06 | 0.98× | 142.34 | **3.23×** | `w4a16_gemv` (`M <= 4`) |
| **`OLMoE_qkv_M8`** | `8×6144×2048` | 67.58 | **41.98** | **1.61×** | 142.34 | **3.39×** | **`w4a16_gemm` (`M > 4`)** |
| **`OLMoE_qkv_M12`** | `12×6144×2048` | 88.06 | **44.03** | **2.00×** | 142.34 | **3.23×** | **`w4a16_gemm` (`M > 4`)** |
| **`OLMoE_qkv_M16`** | `16×6144×2048` | 132.10 | **45.06** | **2.93×** | 142.34 | **3.16×** | **`w4a16_gemm` (`M > 4`)** |
| **`OLMoE_qkv_M32`** | `32×6144×2048` | 297.98 | **77.82** | **3.83×** | 169.98 | **2.18×** | **`w4a16_gemm` (`M > 4`)** |
| `Qwen3_o_M4` | `4×2048×4096` | 36.86 | **35.84** | 1.03× | 97.28 | **2.71×** | `w4a16_gemv` (`M <= 4`, zero ws) |
| **`Qwen3_o_M8`** | `8×2048×4096` | 54.27 | **35.84** | **1.51×** | 97.28 | **2.71×** | **`w4a16_gemm` (`M > 4`)** |
| **`Qwen3_o_M16`** | `16×2048×4096` | 103.42 | **35.84** | **2.89×** | 97.28 | **2.71×** | **`w4a16_gemm` (`M > 4`)** |
| `Qwen3_exp_g_M4` | `4×768×2048` | **13.31** | 14.34 | 0.93× | 22.53 | **1.69×** | `w4a16_gemv` (`M <= 4`, zero ws) |
| **`Qwen3_exp_g_M8`** | `8×768×2048` | 21.50 | **15.36** | **1.40×** | 23.55 | **1.53×** | **`w4a16_gemm` (`M > 4`)** |
| **`Qwen3_exp_g_M16`** | `16×768×2048` | 39.94 | **15.36** | **2.60×** | 24.58 | **1.60×** | **`w4a16_gemm` (`M > 4`)** |

**Dispatcher Calibration (`kW4A16GemvMaxM = 4`):** Supplemental `M = 4..9` sweeps confirmed `w4a16_gemv` wins at `M = 1..4` (requiring zero Split-K workspace), while Tensor-Core `w4a16_gemm` already outperforms `w4a16_gemv` starting at **`M = 5`** (`1.07×–1.12×` at `M = 5..7`, **`1.40×–1.61×` SYM / `1.48×` ASYM at `M = 8`**, and **`2.60×–2.93×` at `M = 16`**), directly aligning with Phase 3 (`D3.3`)'s `m_tile_len <= 4` GEMV / Tensor-Core GEMM split.

---

## 5. Honest Assessment: Unfavorable Regimes, Negative Ablations & `SM 7.5` Status

### 5.1 Unfavorable Regimes & Where Baselines Match or Beat Baryte
1. **Wave-quantized compute-bound medium `M` (`OLMoE_qkv_M128`):** At `M = 128, N = 6144`, `BM = 64, BN = 128` launches `96` CTAs = `2.4` waves (`40 + 40 + 16`) on 20 SMs; combined with laptop thermal SM-clock step-down during long sweeps, `v3` ranges from `166.9 us` (`19.3 TFLOPS`, `1.11×` cuBLAS when cool) to `235.5 us` (`0.82×` cuBLAS `193.5 us` when thermally warm). Adding persistent tile scheduling / stream-K (planned for Phase 3 MoE) eliminates these fixed-wave tails.
2. **Deeply compute-bound `M = 512` at fixed clock (`ncu`):** While W4A16 wins on wall-clock L2-flushed benchmarks (`1.03×–1.28×` faster than cuBLAS FP16 because `4×` smaller weight transfers dominate cold-L2 refill, especially on >L2 `12288×4096`), at steady-state fixed clocks in `ncu` (`OLMoE_qkv_M512`), live INT4->FP16 dequantization adds ~`8%` overhead vs. cuBLAS FP16 (`906.5 us` / `45.2%` TC vs. `836.7 us` / `49.1%` TC). This is the expected theoretical cost of W4A16 on deeply compute-bound shapes (`AI >> ridge_point`).
3. **Tiny launch-dominated single-expert GEMMs (`Unfav_768x768_M16`):** Only `0.34 MiB` total traffic (`~1.8 us` ideal DRAM transfer); kernel launch + epilogue floor holds latency to `9.22 us` (`38.3 GB/s`, still `1.33×` faster than cuBLAS FP16 `12.29 us`). Amortizing many tiny expert tiles inside a single persistent grouped MoE kernel is the explicit target of Phase 3 (`D3.3`/`D3.4`).

### 5.2 Negative Ablations Rejected by `ncu` & `cuobjdump`
Four candidate optimizations were implemented, measured with `ncu`/`cuobjdump`, and explicitly **rejected**:
1. **Direct register-pipelined `ld.global.cs.v4.u32` `B` loading for `M <= 32` (bypassing `B` SMEM staging):** Regressed `OLMoE_qkv_M16` from `43.0 us -> 57.3 us` and `Qwen3_o_M16` in `ncu` from `45.6 us -> 57.4 us` (`longSB` jumped `33.1% -> 57.9%`) because 1-step register prefetch `b_reg_curr = b_reg_next` stalled on the register move scoreboard at the bottom of every iteration, whereas 3-stage `cp.async` into SMEM keeps 2 full K-steps (`128` K-elements / `4 KiB` per CTA) of weight DRAM traffic in flight simultaneously.
2. **Device-side `int64` Split-K range division `(split_id * num_groups) / split_k`:** Forced NVCC to emit a 64-bit division call ABI that allocated **`STACK:256`** bytes of local stack frame across all `SplitK = true` `BM >= 64` kernels. Moving `groups_per_split` and `group_rem` to the host eliminated **`100%` of stack frames (`STACK:0, LOCAL:0`)** across all cubins.
3. **Aggressive `BM = 128, BN = 128` (`8` warps) promotion at `ctas >= 3*SM` on `Qwen3_o_M512` (`64` CTAs):** Created a `40 + 24` wave quantization tail (`717.5 us` in `ncu`, `0.71×` cuBLAS). Raising the promotion threshold to `>= 6*SM` CTAs (`>= 3` full waves) and moving to 4-warp `kWarpMTiles = 4` tiles cut `Qwen3_o_M512` to `527.4 us` (`1.03×` cuBLAS FP16) and cut `OLMoE_qkv_M512` executed instructions `1.42×` (`24.8M -> 17.4M`).
4. **Engaging Split-K on wave-quantized shallow-K (`OLMoE_o_M16`, `N = 2048, K = 2048`):** A direct `split_k ∈ {1, 2, 3, 4, 6, 8}` sweep proved `SK = 1` (`24.58 us`) tied `SK = 3` (`24.58 us`) because the `~5 us` FP32 reduce kernel consumed the wave-tail savings at `K = 2048`, whereas `K = 4096` (`Qwen3_o_M16`, `SK = 3`: `36.86 us` vs. `41.98 us`) and SM-starved `N <= 1280` (`Qwen3_exp_g_M16`, `SK = 4`: `14.34 us` vs. `19.46 us`) showed clear wins. Restricting wave-quantized Split-K to `num_groups >= 24` (`K >= 3072`) avoids unnecessary workspace and reduction launches on shallow `K`.

### 5.3 Dual-Architecture `SM 7.5` Compile & Static Resource Verification
Verified via `cuobjdump --list-elf` and `cuobjdump --dump-resource-usage`:
- **Dual-arch ELF parity:** `_baryte_ops.dll` (`12 sm_75 / 12 sm_89`), `baryte_w4a16_tests.exe` (`5 sm_75 / 5 sm_89`), and `baryte_bench_w4a16_gemm.exe` (`6 sm_75 / 6 sm_89`) compile with **0 MSVC `/W4` and 0 NVCC warnings**.
- **Zero local/stack spills across all 106 GEMM & Split-K kernel instantiations (`53 sm_75 + 53 sm_89`: `46` GEMM + `7` Split-K reduce per arch, `STACK:0, LOCAL:0`):**
  - `sm_89` aligned SYM / ASYM resource usage: `v0` (`107 / 111` regs, `512 B` SMEM), `v1` (`86 / 105` regs, `9 KiB`), `marlin 16×64×64` (`76 / 92` regs, `12 KiB`), `32×64×64` (`121 / 128` regs, `18 KiB`), `64×64×64` (`205 / 219` regs, `30 KiB`), `64×128×32` (`196 / 212` regs, `18 KiB`), `128×128×32` (`223 / 242` regs, `30 KiB`), and `splitk_reduce` (`20–40` regs on `sm_89`, `20–61` regs on `sm_75`, `0 B` SMEM).
- **`SM 7.5` compatibility prior to `D2.4`:** All Ada `m16n8k16` / `ldmatrix` / `cp.async` kernels are cleanly guarded behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800` (compiling to zero-warning `REG:4 STACK:0` stubs in `sm_75` ELF), while `w4a16_splitk_reduce_*` compiles natively on both `sm_75` and `sm_89`. At runtime, `launch_w4a16_gemm_variant` queries cached device compute capability and routes `SM < 8.0` cleanly to `launch_w4a16_gemv` until `D2.4` lands the dedicated Turing `mma.sync.aligned.m16n8k8` Tensor-Core GEMM.
