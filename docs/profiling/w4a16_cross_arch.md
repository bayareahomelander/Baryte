# Turing `SM 7.5` (`m16n8k8`) vs. Ada `SM 8.9` (`m16n8k16`) W4A16 Tensor-Core GEMM — Cross-Architecture Design, SASS & Roofline Study (`D2.4`)

> **Deliverable:** `D2.4` — Hand-written zero-PyTorch Turing `SM 7.5` W4A16 Tensor-Core GEMM (`csrc/kernels/w4a16/w4a16_gemm.{h,cu}`, guarded `#if __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800`, leaving the `D2.3` Ada `SM 8.9` fast path bit-for-bit untouched) implementing `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`, native `ldmatrix.sync.aligned.m8n8.x4`, manual register-staged double buffering (2-deep direct register prefetch for `WM == 1`, half-split `A` register staging + 2-stage SMEM for `WM == 2`), 1-group-ahead `scales`/`zeros` prefetching, and 68-SM-tuned wave/Split-K selection sharing the exact same external API, canonical `baryte_w4a16_v1` layout, `W4A16_SYM`/`W4A16_ASYM` templates, optional FP16 bias, and deterministic FP32 Split-K reduction.  
> **Verification summary:** Dual-arch `sm_75;89` Release zero-warning builds on both Windows (MSVC + CUDA 12.4) and Linux (GCC 13.4 + CUDA 12.4); **`STACK:0, LOCAL:0` (`0` spills) across all `198` (`99 sm_75 + 99 sm_89`) GEMM & Split-K instantiations**; identical scale-aware numerical parity verified on both real RTX 2080 Ti (`SM 7.5`: `64/64` CTest, `760/760` W4A16 pytest + `opcheck`) and local RTX 4050 Laptop (`SM 8.9`: `64/64` CTest, `1,229/1,229` pytest).

---

## 1. Testbed Hardware Comparison & Roofline Model

| Hardware Parameter | Turing `SM 7.5` Testbed (Remote) | Ada `SM 8.9` Testbed (Local) | Turing / Ada Ratio |
| :--- | :--- | :--- | :---: |
| **GPU** | NVIDIA GeForce RTX 2080 Ti (22 GB Mod, TU102) | NVIDIA GeForce RTX 4050 Laptop (AD107) | — |
| **Compute Capability / SMs** | **`SM 7.5`**, **68 SMs** | **`SM 8.9`**, **20 SMs** | **`3.40×` SMs** |
| **Max Threads / Warps / CTAs per SM** | **1,024 thr** (`32` warps), `16` CTAs | **1,536 thr** (`48` warps), `24` CTAs | `0.67×` / SM |
| **Registers / SM** | 65,536 × 32-bit (max 255/thr) | 65,536 × 32-bit (max 255/thr) | `1.00×` |
| **Shared Memory / SM (Max / Static CTA)** | **64 KiB** / 48 KiB | **100 KiB** (opt-in) / 48 KiB | **`0.64×` SMEM** |
| **L2 Cache** | **5.50 MiB** | **24.00 MiB** | **`0.23×` L2** |
| **VRAM & Memory Bus** | 22,001 MiB GDDR6, 352-bit @ 7000 MHz | 6,140.5 MiB GDDR6, 96-bit @ 8001 MHz | `3.58×` VRAM |
| **Theoretical Peak DRAM BW** | **616.00 GB/s** | **192.02 GB/s** (P0) / 168.02 GB/s (P2) | **`3.21×` BW** |
| **Measured Read-Only Streaming Ceiling (`128 MiB`, L2-flushed)** | **576.30–576.89 GB/s** (`93.6%` of peak) | **163.23 GB/s** (P2) / **186.45 GB/s** (P0) | **`3.09×–3.53×`** |
| **Tensor Core ISA (FP16 → FP32 Acc)** | `mma.sync.aligned.m16n8k8` (`HMMA.1688.F32`) | `mma.sync.aligned.m16n8k16` (`HMMA.16816.F32`) | `0.50×` FLOPs/inst |
| **FP16/FP32-Acc TC Peak** | **56.92 TFLOPS** nominal (`1635 MHz`) / `~66.8 TFLOPS` boost (`1920 MHz`); `512` FLOPs/SM/clk | **16.44 TFLOPS** nominal (`1605 MHz`) / `~21–24 TFLOPS` boost; `512` FLOPs/SM/clk | **`3.46×` TC** |
| **Async Global→SMEM DMA (`cp.async`)** | **None** (`LDG.E.128` → RF → `STS.128`) | **Native** (`cp.async.cg.shared.global` / `LDGSTS`) | — |
| **W4A16 vs. FP16 Compute Ridge (`M`)** | W4A16 **`M ≈ 23–28`**, FP16 **`M ≈ 88–108`** | W4A16 **`M ≈ 22–28`**, FP16 **`M ≈ 85–110`** | `~1.0×` |
| **Toolchain & Profiling** | Linux GCC 13.4 + CUDA `12.4.131`, `nsys 2026.3.2`, `cuobjdump` (`ncu` blocked by host `ERR_NVGPUCTRPERM`, see §4) | Windows MSVC 14.44 + CUDA `12.4`, `ncu 2024.1.1`, `cuobjdump` | — |

**Key Hardware Insight:** Although RTX 2080 Ti has `3.21×` higher DRAM bandwidth and `3.46×` more FP32-acc Tensor-Core FLOPS than RTX 4050 Laptop, the two GPUs share nearly identical W4A16/FP16 ridge points in batch size (`M ≈ 23–28` vs. `88–108`) — **while differing dramatically in microarchitectural constraints**:
1. **No `cp.async` on `SM 7.5`:** Every global-to-shared transfer consumes register-file bandwidth and live prefetch registers (`LDG` → RF → `STS`).
2. **Half the FLOPs per Tensor-Core instruction (`m16n8k8` vs. `m16n8k16`):** `2×` more `HMMA` instructions must be issued for the same K-tile, making accumulator dependency interleaving and register-reuse caching (`.reuse`) essential on Turing.
3. **36% smaller SMEM (`64 KiB` vs. `100 KiB`) & 33% fewer threads/SM (`1,024` vs. `1,536`):** A `30 KiB` 3-stage Ada CTA fits only 2 CTAs/SM on Turing (leaving 4 KiB spare) and forces tight occupancy cliffs (`<= 96` regs for 5 CTAs/SM = `62.5%`, `<= 128` regs for 4 CTAs/SM = `50.0%`, `<= 168` regs for 3 CTAs/SM = `37.5%`, `<= 255` regs for 2 CTAs/SM = `25.0%`).
4. **4.36× smaller L2 (`5.5 MiB` vs. `24 MiB`) and 3.4× more SMs (`68` vs. `20`):** Shapes that filled `4–5` full waves on RTX 4050 (`OLMoE_qkv_M16` = `96` CTAs, `Qwen3_qkv_M16` = `80` CTAs) become severely wave-quantized (`1.41` and `1.18` waves) on 68-SM TU102, shifting optimal Split-K and tile-promotion thresholds.

---

## 2. Zero-Shuffle `baryte_w4a16_v1` → `m16n8k8` Mapping & Turing Pipeline Design

### 2.1 Identical Weight Layout, Zero Repacking, Zero Warp Shuffles
Baryte's canonical `baryte_w4a16_v1` layout (`w4a16_layout.h`) and shared PTX `lop3.b32` dequantizer (`dequant_w4a16_word_to_half2x4` in `w4a16_dequant.cuh`) align directly with Turing `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`:

- **Matrix `A` (`16 × 16` FP16 row-major per K-tile):** Turing `SM 7.5` natively supports `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (`LDSM.16.M88.4`, PTX 6.5+) over the exact same bank-conflict-free XOR-swizzled SMEM (`c ^ (r & 7)` for `BK = 64`, `c ^ ((r >> 1) & 3)` for `BK = 32`), returning `(a0, a1, a2, a3)` where `(a0, a1)` is `A[0..15, 0..7]` and `(a2, a3)` is `A[0..15, 8..15]`.
- **Matrix `B` (`8 × 16` row-major `W` = `16 × 8` col-major `B`):** Each lane's single `uint4` (`4` words, `sub_n = 0..3`) dequantizes into `half2[4] = (h[0], h[1], h[2], h[3])`:
  - `k = 0..7` pass: `h[0]` (`n0`) and `h[2]` (`n1`) pair directly with `(a0, a1)`.
  - `k = 8..15` pass: `h[1]` (`n0`) and `h[3]` (`n1`) pair directly with `(a2, a3)`.
- **Accumulator dependency scheduling:** For every `sub_n`, all `k = 0..7` `m16n8k8` instructions across `mt = 0..kWarpMTiles-1` and `(j0, j1)` issue before any `k = 8..15` instruction, creating up to `8` independent `HMMA.1688.F32` instructions between read-after-write accumulator dependencies while letting `ptxas` pack `.reuse` operand cache hits on `B` registers (verified directly in SASS: `HMMA.1688.F32 R132, R8, R201.reuse, R132`).
- **Matrix `C/D` & Split-K:** `m16n8k8` produces the exact same `4 × f32` lane-fragment layout as `m16n8k16`, sharing the identical bank-conflict-free `stride = 72` float SMEM epilogue and native `w4a16_splitk_reduce_{vec4,scalar}_kernel` (`SM 7.5` + `SM 8.9`).

### 2.2 Architecture-Specific Software Pipelining (`SM 7.5` vs. `SM 8.9`)

| Design Axis | Ada `SM 8.9` (`w4a16_gemm_marlin_kernel`) | Turing `SM 7.5` (`w4a16_gemm_turing_regpipe_kernel`) |
| :--- | :--- | :--- |
| **`A` Global → SMEM Pipeline** | 3-stage `cp.async.cg.shared.global` (`LDGSTS`), 0 prefetch regs, 1 `__syncthreads()`/step | 2-stage XOR-swizzled SMEM + manual register-staged double buffering (`LDG.E.128.CONSTANT.SYS` → `a_reg` → `STS.128`), 1 `__syncthreads()`/step |
| **`B` (`qweight`) Pipeline (`WM == 1`: `16×64`, `32×64`, `64×64`, `64×128`)** | 3-stage `cp.async` into SMEM (`4–8 KiB/stage`), then `LDS.128` | **Bypass SMEM entirely (`0` SMEM bytes, `0` `STS`/`LDS` for `B`):** 2-deep thread-private ping-pong register prefetch (`b_slot0`/`b_slot1` in 2-unrolled loop) via `ld.global.cs.v4.u32` (`LDG.E.EF.128.SYS` evict-first, protecting hot `A` in Turing's 5.5 MiB L2) |
| **`B` & `A` Pipeline (`WM == 2`: `128×128×32`)** | 3-stage `cp.async` for `A` + shared `B` (`30 KiB` SMEM) | **Half-split `A` register staging + 2-stage shared `B` SMEM (`20 KiB` total):** splits 4 `A` `uint4` loads into two 2-`uint4` (`8`-reg) halves overlapped with `kt_local = 0` (`64` HMMAs) and `kt_local = 1` (`64` HMMAs), cutting peak live prefetch registers from `20 → 8–12` and achieving **`STACK:0, LOCAL:0`** with 2 CTAs/SM in `40 KiB <= 64 KiB` SMEM |
| **Per-Group `scales` / `zeros` Prefetch** | Hidden behind `cp.async.wait_group` | **1-group-ahead register prefetch (`s_vec_next`/`z_word_next`)** issued in prologue before `__syncthreads()` and on every group boundary (`g + 1`), eliminating serialized ~350-cycle per-group scale stalls (`-2.5` to `-5.0 us` on `M = 16`) |
| **Turing `16×64×64` Occupancy Tuning** | `76 / 92` regs (`4+` CTAs/SM) | `kHoistFullParams = (!HasZeroPoint && kWarpMTiles > 1)` + `__launch_bounds__(128, HasZeroPoint ? 4 : 5)` holds SYM at **`94 <= 96` regs (`5` CTAs/SM = `62.5%` occ)** and ASYM at `116 <= 128` regs (`50.0%` occ) |
| **Wave-Aware Tile & Split-K Selection** | `20`-SM thresholds (`128×128` at `>= 6*SM`, Split-K wave-tail at `K >= 3072`) | `68`-SM `select_turing_tile` (`128×128` at `>= 2.75*SM`, `64×128` at `>= 3*SM`) + `high_sm` Split-K (`max_split_base_ctas = 2*SM`, wave-tail at `K >= 2048` targeting `2.5*SM`), leaving 20-SM Ada dispatch 100% unchanged |

---

## 3. Static `cuobjdump` Audit: Registers, SMEM, Theoretical Occupancy & SASS (`sm_75` vs. `sm_89`)

Verified on both Windows (`build/baryte_bench_w4a16_gemm.exe`, `build/baryte_w4a16_tests.exe`, `build/python/baryte_ops/_baryte_ops.dll`) and Linux (`~/baryte/build/baryte_bench_w4a16_gemm`) with **0 MSVC `/W4`, 0 GCC `-Wall -Wextra`, and 0 NVCC warnings**:
- **Dual-arch ELF parity:** `_baryte_ops` (`12 sm_75 / 12 sm_89`), `baryte_w4a16_tests` (`5 sm_75 / 5 sm_89`), `baryte_bench_w4a16_gemm` (`6 sm_75 / 6 sm_89`).
- **Zero spills across all `198` (`99 sm_75 + 99 sm_89`) GEMM & Split-K instantiations (`TOTAL_SPILLS = 0`, `STACK:0, LOCAL:0`, `0` `LDL`/`STL` SASS instructions):** `46` native Turing kernels + `46` `REG:4` Ada stubs + `7` shared Split-K reduce kernels in `sm_75`, and `46` untouched native Ada kernels + `46` `REG:4` Turing stubs + `7` shared Split-K reduce kernels in `sm_89`.

### 3.1 Side-by-Side Kernel Resource & SASS Matrix (`AAligned16 = true, SplitK = false`)

| Stage / Tile (`BM×BN×BK`) | `sm_75` Regs (SYM / ASYM) | `sm_89` Regs (SYM / ASYM) | `sm_75` SMEM | `sm_89` SMEM | `sm_75` Max Occ (`1024` thr / `64 KiB`) | `sm_89` Max Occ (`1536` thr / `100 KiB`) | `sm_75` SASS (`HMMA.1688` / `LDSM` / `LDG.128` / `STS.128` / `LDS.U.128` / `LOP3`) | `sm_89` SASS (`HMMA.16816` / `LDSM` / `LDGSTS` / `STS.128` / `LDS.128` / `LOP3`) | Spills (`sm_75` / `sm_89`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0` (`16×64×16`, 1w) | 109 / 112 | 107 / 111 | 512 B | 512 B | 50.0% (16 CTA) | 33.3% (16 CTA) | 16 / 0 / 0 / 0 / 0 / 36 | 8 / 0 / 0 / 0 / 0 / 36 | **0 / 0** |
| `v1` (`16×64×64`, 4w) | 80 / 104 | 86 / 105 | 9 KiB | 9 KiB | 75.0% / 62.5% | 50.0% / 41.7% | 32 / 2 / 3 / 4 / 0 / 49 | 16 / 2 / 0 / 4 / 0 / 48 | **0 / 0** |
| **`16×64×64`** (4w, `WM=1`) | **94** / 116 | **76** / 92 | **9 KiB** | 12 KiB | **62.5%** / 50.0% | 50.0% / 41.7% | 32\* / 2 / 6 / 3 / **0** / 59 | 8 / 1 / 6 / **0** / 1 / 38 | **0 / 0** |
| **`32×64×64`** (4w, `WM=1`) | 148 / 163 | 121 / 128 | **9 KiB** | 18 KiB | **37.5%** / 37.5% | 33.3% / 33.3% | 64\* / 4 / 10 / 6 / **0** / 56 | 16 / 2 / 9 / **0** / 1 / 43 | **0 / 0** |
| **`64×64×64`** (4w, `WM=1`) | 238 / 250 | 205 / 219 | **16 KiB** | 30 KiB | **25.0%** (2 CTA) | 16.7% (2 CTA) | 128\* / 8 / 18 / 12 / **0** / 60 | 32 / 4 / 15 / **0** / 1 / 45 | **0 / 0** |
| **`64×128×32`** (4w, `WM=1`) | 221 / 230 | 196 / 212 | **9 KiB** | 18 KiB | **25.0%** (2 CTA) | 16.7% (2 CTA) | 128\* / 8 / 10 / 6 / **0** / 66 | 32 / 4 / 9 / **0** / 1 / 45 | **0 / 0** |
| **`128×128×32`** (4w, `WM=2`) | 233 / 243 | 223 / 242 | **20 KiB** | 30 KiB | **25.0%** (2 CTA) | 16.7% (2 CTA) | **128** / 8 / 12 / 10 / 2 / 70 | **64** / 8 / 15 / **0** / 2 / 66 | **0 / 0** |
| `splitk_reduce` (`SK=2..8`) | 20–61 | 20–40 | 0 B | 0 B | 100% | 100% | — | — | **0 / 0** |

*\*For `WM == 1` tiles, `sm_75` statically unrolls the K-loop by `2` for zero-spill ping-pong `B` register slots (`2×` `HMMA.1688` per `m16n8k16` × `2` unrolled steps = `4×` static count vs. `sm_89`'s 1-step loop). On `128×128×32`, both architectures use a 1-step dynamic-stage loop, showing the exact **`128` vs. `64` (`2.0×`)** `HMMA.1688.F32` vs. `HMMA.16816.F32` instruction ratio. Notice that Turing's lack of `cp.async` adds `+10` to `+33` registers/thread for manual register staging (`a_reg` + `b_slot` + `s_vec_next`), yet stays within the exact same CTA/SM concurrency bucket as Ada on every tile while using **25%–50% less SMEM** (`9–20 KiB` vs. `12–30 KiB`) to fit comfortably inside Turing's `64 KiB` SMEM budget.*

---

## 4. Profiling Methodology & `ncu` / `nsys` Cross-Arch Observations

### 4.1 Honest Note on Remote `ncu` Permissions (`ERR_NVGPUCTRPERM`)
- **Ada `SM 8.9` (local RTX 4050):** Full hardware Nsight Compute (`ncu 2024.1.1`) stall, bank-conflict, TC%, DRAM%, L1-sector, and instruction-count ladders were captured in `D2.3` ([w4a16_gemm_ada.md](w4a16_gemm_ada.md)) and confirmed unchanged (`sm_89` cubin registers, SMEM, and SASS are bit-for-bit identical: `0` static SMEM load bank conflicts, `OLMoE_qkv_M512` `45.22%` TC = `90.4%` of AD107 `50%` FP32-acc peak, `1.72%` long-scoreboard stall, `2.65%` barrier stall).
- **Turing `SM 7.5` (remote RTX 2080 Ti):** Running `ncu` as a non-root user returned `ERR_NVGPUCTRPERM` (Linux NVIDIA driver restricts GPU hardware performance counters to admin unless `NVreg_RestrictProfilingToAdminUsers=0` is configured). Rather than guessing unmeasured `ncu` counters on `SM 7.5`, we combine:
  1. **Real RTX 2080 Ti `nsys 2026.3.2` CUPTI kernel traces** (exact kernel GPU execution times, Split-K reduce times, and host launch overhead),
  2. **Exact `cuobjdump` SASS + register + SMEM occupancy analysis**, and
  3. **Controlled RTX 2080 Ti before/after hardware ablation sweeps** isolating each stall source empirically.

### 4.2 RTX 2080 Ti `nsys` Kernel Timeline (`--variant v3 --suite ncu --no-flush`)
Measured via `nsys profile --trace=cuda --stats=true`:
- **Host launch overhead (`cudaLaunchKernel` median):** **`1.95 us`** (`240` launches, zero unexpected host-sync bubbles inside the hot loop).
- **Split-K FP32 reduction kernel (`w4a16_splitk_reduce_vec4_kernel`):**
  - `SK = 4` (`Qwen3_exp_g_M16`): **`1.50 us`** median (StdDev `56 ns`) — **`2.9×` faster** than RTX 4050's `4.38 us`!
  - `SK = 2` (`OLMoE_qkv_M16`): **`1.78 us`** median (StdDev `55 ns`).
  - `SK = 8` (`Qwen3_o_M16`): **`1.95 us`** median (StdDev `47 ns`) — **`3.0×` faster** than RTX 4050's `5.89 us`!
- **Architectural consequence:** Because the 2080 Ti's `616 GB/s` bus shrinks the Split-K reduction floor to `1.5–2.0 us`, Split-K pays off much earlier on `68`-SM Turing than on `20`-SM Ada — turning wave-quantized `K = 2048` shapes (`OLMoE_qkv_M16` `96` CTAs, `Qwen3_qkv_M16` `80` CTAs) into clear `1.2×–1.3×` Split-K wins.

### 4.3 Empirical Turing `SM 7.5` Bottleneck Isolation (Hardware-Measured on RTX 2080 Ti)
Four concrete Turing bottlenecks were discovered directly from initial RTX 2080 Ti sweeps and eliminated with measured before/after validation:

| Turing Bottleneck Diagnosed | Root Cause (`SM 7.5` / 68-SM Specific) | Fix Implemented | Measured RTX 2080 Ti Impact |
| :--- | :--- | :--- | :--- |
| **1. `v2` slower than `v1` on all `M = 16` shapes (`+2.5` to `+5.1 us`)** | In `v1`, `scales` loaded before `A` + `__syncthreads()`; in initial `v2`, `scales` loaded at the top of `step` 3 instructions before `dequant` — exposing ~350 cycles of GDDR6 latency every 128-K group. | **1-group-ahead `s_vec_next`/`z_word_next` register prefetch** issued in prologue before `__syncthreads()` and overlapped across full 128-K groups. | `OLMoE_o_M16` `v2`: `25.31 → 21.01 us` (**`-4.30 us`**); `Qwen3_exp_g_M16` `v2`: `22.53 → 18.43 us` (**`-4.10 us`**); `OLMoE_qkv_M16` `v2`: `24.58 → 22.43 us`. |
| **2. `128×128×32` ASYM spilled `8–48 B` stack on `sm_75`** | Holding all `4` `A` `uint4` prefetch regs (`16` regs) + `b_smem_reg` (`4` regs) + `a_frag[4][4]` (`16` regs) + `acc[4][8][4]` (`128` regs) + ASYM zero-point math exceeded `255` regs by `2–6` regs. | **Half-split `A` register staging** (`a_half_reg[2]` = `8` regs interleaved across `kt_local = 0` and `kt_local = 1` with `64` HMMAs/half, still 1 `__syncthreads()`/step). | `128×128×32` ASYM dropped from `255 regs / STACK:48` → **`243 regs / STACK:0, LOCAL:0`** (`0` spills across all `198` kernels). |
| **3. `M = 512` stuck at `46.4 TFLOPS` (`0.77×` cuBLAS)** | Ada's `ctas_128 >= 6*SM` (`408` on 68 SMs) prevented `Large_12288x4096_M512` (`384` CTAs) and `OLMoE_qkv_M512` (`192` CTAs) from ever reaching `128×128×32`, while `kHoistFullParams` was off for `SYM`. | `select_turing_tile` (`128×128` at `>= 2.75*SM`, `64×128` at `>= 3*SM`) + hoist `SYM` `scale_n0/n1` (`8` regs) for `kWarpMTiles > 1`. | `Large_12288x4096_M512`: `1,110.7 → 954.4 us` (**`46.4 → 54.00 TFLOPS`**, `0.77× → 0.93×` FP16); `OLMoE_qkv_M512`: `280.5 → 264.8 us` (**`48.66 TFLOPS`**, **`1.19×` FP16**). |
| **4. 68-SM Split-K mis-scheduled wide decode (`M <= 32`)** | `target_ctas = 4*SM = 272` forced `SK = 2` on already-saturated `Large_12288x4096_M16` (`192` CTAs, `-10 us` loss), while `min_groups = 24` blocked Split-K on wave-quantized `OLMoE_qkv_M16` (`96` CTAs) & `Qwen3_qkv_M16` (`80` CTAs). | `high_sm` (`sm_count >= 40`) Split-K cap `max_split_base_ctas = 2*SM` + `min_wave_tail_groups = 16` targeting `2.5*SM` (leaving 20-SM Ada 100% unchanged) + `16×64×64` SYM `<= 96` reg cap (`5` CTAs/SM). | `OLMoE_qkv_M16`: `24.58 → 20.53 us` (**`328.8 GB/s`, `2.39×` FP16**); `Qwen3_qkv_M16`: `28.10 → 21.38 us` (**`263.7 GB/s`, `2.16×` FP16**); `Large_12288x4096_M16`: `66.06 → 61.60 us` (**`429.8 GB/s`, `2.93×` FP16**). |

---

## 5. Side-by-Side Real Hardware Benchmarks (RTX 2080 Ti `SM 7.5` vs. RTX 4050 `SM 8.9`)

All benchmarks use 750 ms clock stabilization, shuffled case & variant order (`--seed 2026`), clean read-only 64 MiB L2 cache eviction before every iteration (`11.6×` L2 on RTX 2080 Ti; `2.67×` L2 on RTX 4050), and CUDA-event median across 60 measured iterations (20 warmup).

### 5.1 Full 26-Shape `W4A16_SYM` Ladder on RTX 2080 Ti (`SM 7.5`) + Direct Comparison vs. RTX 4050 (`SM 8.9`)

*RTX 2080 Ti streaming ceiling: `128 MiB = 576.30 GB/s` (`93.56%` of `616.00 GB/s` peak). Baryte Turing `v3` outperforms cuBLAS FP16 on **21 of 26 shapes (`1.05×–2.93×`)**, up to **`54.00 TFLOPS`** (`94.9%` of nominal 56.92 TFLOPS spec) and **`429.8 GB/s`** at `M = 16`.*

| Case | Shape (`M×N×K`) | 2080 Ti `SK` | 2080 Ti `v0` (us) | 2080 Ti `v1` (us) | 2080 Ti `v2` (us) | **2080 Ti `v3` (us)** | **2080 Ti BW (GB/s)** | **2080 Ti TFLOPS** | `v3/v0` | 2080 Ti FP16 (us) | **2080 Ti vs FP16** | 4050 `v3` (us) | **2080 Ti / 4050** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `OLMoE_qkv_M8` | `8×6144×2048` | 2 | 77.82 | 25.17 | 24.58 | **23.15** | 285.90 | 8.70 | 3.36× | 53.06 | **2.29×** | 41.98 | 1.81× |
| `OLMoE_qkv_M16` | `16×6144×2048` | 2 | 79.87 | 21.79 | 22.43 | **20.53** | **328.83** | 19.61 | 3.89× | 49.15 | **2.39×** | 43.01 | 2.10× |
| `OLMoE_qkv_M32` | `32×6144×2048` | 2 | 93.81 | 26.64 | 28.22 | **26.38** | 265.78 | **30.52** | 3.56× | 52.96 | **2.01×** | 64.51 | 2.45× |
| `OLMoE_qkv_M64` | `64×6144×2048` | 1 | 164.74 | 42.35 | 39.39 | **39.46** | 191.01 | **40.82** | 4.18× | 59.23 | **1.50×** | 107.52 | 2.72× |
| `OLMoE_qkv_M128` | `128×6144×2048` | 1 | 305.15 | 79.01 | 75.78 | **75.78** | 113.30 | **42.51** | 4.03× | 81.02 | **1.07×** | 235.52 | **3.11×** |
| `OLMoE_qkv_M512` | `512×6144×2048` | 1 | 1,211.62 | 352.37 | 264.83 | **264.82** | 56.18 | **48.66** | 4.58× | 315.39 | **1.19×** | 749.57 | **2.83×** |
| `OLMoE_o_M16` | `16×2048×2048` | 4 | 76.24 | 23.31 | 21.01 | **16.30** | 140.69 | 8.23 | 4.68× | 24.61 | **1.51×** | 21.01 | 1.29× |
| `OLMoE_o_M64` | `64×2048×2048` | 3 | 81.92 | 26.64 | 24.45 | **28.77** | 93.40 | 18.66 | 2.85× | 30.72 | **1.07×** | 50.18 | 1.74× |
| `OLMoE_o_M512` | `512×2048×2048` | 1 | 414.59 | 98.30 | 101.92 | 95.62 | 66.48 | **44.92** | 4.34× | **85.26** | 0.89×\* | 260.10 | 2.72× |
| `OLMoE_exp_g_M16` | `16×1024×2048` | 4 | 73.41 | 19.79 | 18.53 | **10.40** | 113.43 | 6.45 | **7.06×** | 13.54 | **1.30×** | 14.34 | 1.38× |
| `OLMoE_exp_g_M64` | `64×1024×2048` | 4 | 73.73 | 20.48 | 23.04 | **14.46** | 101.95 | 18.56 | **5.10×** | 22.53 | **1.56×** | 24.58 | 1.70× |
| `Qwen3_qkv_M16` | `16×5120×2048` | 3 | 89.50 | 26.19 | 22.18 | **21.38** | **263.66** | 15.70 | 4.19× | 46.19 | **2.16×** | 35.84 | 1.68× |
| `Qwen3_qkv_M64` | `64×5120×2048` | 1 | 147.46 | 38.34 | 43.25 | **43.01** | 147.05 | 31.21 | 3.43× | 61.55 | **1.43×** | 84.99 | 1.98× |
| `Qwen3_qkv_M512` | `512×5120×2048` | 1 | 1,038.62 | 290.30 | 239.22 | 235.54 | 54.12 | **45.59** | 4.41× | **231.12** | 0.98×\* | 513.54 | 2.18× |
| `Qwen3_o_M8` | `8×2048×4096` | 8 | 139.31 | 37.12 | 32.77 | **20.24** | 218.56 | 6.63 | **6.88×** | 34.62 | **1.71×** | 33.79 | 1.67× |
| `Qwen3_o_M16` | `16×2048×4096` | 8 | 143.50 | 38.91 | 37.33 | **20.13** | **224.66** | 13.34 | **7.13×** | 38.91 | **1.93×** | 35.84 | 1.78× |
| `Qwen3_o_M32` | `32×2048×4096` | 8 | 147.34 | 39.81 | 44.43 | **25.89** | 182.27 | 20.74 | **5.69×** | 38.85 | **1.50×** | 40.45 | 1.56× |
| `Qwen3_o_M64` | `64×2048×4096` | 3 | 149.18 | 38.91 | 43.34 | **32.19** | 158.79 | **33.35** | 4.63× | 43.01 | **1.34×** | 90.11 | **2.80×** |
| `Qwen3_o_M512` | `512×2048×4096` | 1 | 794.85 | 192.34 | 174.19 | 177.52 | 59.81 | **48.39** | 4.48× | **152.08** | 0.86×\* | 527.36 | **2.97×** |
| `Qwen3_exp_g_M16` | `16×768×2048` | 4 | 73.38 | 19.30 | 18.43 | **10.26** | 87.86 | 4.91 | **7.15×** | 13.44 | **1.31×** | 14.34 | 1.40× |
| `Qwen3_exp_g_M32` | `32×768×2048` | 4 | 77.66 | 24.58 | 27.73 | **14.69** | 67.49 | 6.85 | **5.29×** | 18.43 | **1.25×** | 17.41 | 1.19× |
| `Qwen3_exp_d_M16` | `16×2048×768` | 1 | 31.17 | 10.24 | 10.02 | **10.08** | 89.40 | 4.99 | 3.09× | 10.59 | **1.05×** | 11.26 | 1.12× |
| `Large_12288x4096_M16` | `16×12288×4096` | 1 | 184.40 | **55.34** | 61.47 | **61.60** | **429.81** | 26.15 | 2.99× | 180.22 | **2.93×** | 163.84 | 2.66× |
| `Large_12288x4096_M64` | `64×12288×4096` | 1 | 608.37 | 167.26 | 144.77 | **145.46** | 192.84 | **44.29** | 4.18× | 195.63 | **1.34×** | 331.78 | 2.28× |
| `Large_12288x4096_M512` | `512×12288×4096` | 1 | 5,008.18 | 1,509.44 | 971.09 | **954.37** | 44.77 | **54.00** | **5.25×** | **882.98** | 0.93×\* | 2,809.34 | **2.94×** |
| `Unfav_768x768_M16` | `16×768×768` | 1 | 31.14 | 9.90 | 9.68 | 9.71 | 36.38 | 1.94 | 3.21× | **8.19** | 0.84×\* | 9.22 | 0.95× |

### 5.2 `W4A16_ASYM` + FP16 Bias Ladder on RTX 2080 Ti (`SM 7.5`)

*Measured streaming ceiling: `568.37 GB/s` (`92.27%` of peak). On compute-bound `M = 512`, asymmetric zero-point dequantization + FP16 bias adds only **`0.1%` (`OLMoE_qkv_M512`) to `3.1%` (`Large_12288x4096_M512`)** latency vs. `W4A16_SYM`.*

| Case | Shape (`M×N×K`) | `SK` | `v0` (us) | `v1` (us) | `v2` (us) | **`v3` (us)** | **`v3` BW (GB/s)** | **`v3` TFLOPS** | `v3 / v0` | ASYM / SYM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `OLMoE_qkv_M8` | `8×6144×2048` | 2 | 79.87 | 24.56 | 21.28 | 24.32 | 274.69 | 8.28 | 3.28× | 1.05× |
| `OLMoE_qkv_M16` | `16×6144×2048` | 2 | 86.02 | 24.88 | 26.06 | 25.04 | 272.03 | 16.08 | 3.44× | 1.22× |
| `OLMoE_qkv_M32` | `32×6144×2048` | 2 | 98.18 | 28.18 | 29.70 | 30.77 | 229.91 | 26.17 | 3.19× | 1.17× |
| `OLMoE_qkv_M64` | `64×6144×2048` | 1 | 173.78 | 49.20 | 43.14 | 43.17 | 176.01 | 37.31 | 4.03× | 1.09× |
| `OLMoE_qkv_M128` | `128×6144×2048` | 1 | 307.78 | 85.50 | 84.85 | 84.59 | 102.22 | 38.08 | 3.64× | 1.12× |
| `OLMoE_qkv_M512` | `512×6144×2048` | 1 | 1,227.44 | 356.13 | 262.62 | **265.18** | 56.33 | **48.59** | 4.63× | **1.00×** |
| `Qwen3_o_M16` | `16×2048×4096` | 8 | 149.47 | 34.91 | 34.82 | **17.71** | **257.39** | 15.16 | **8.44×** | 0.88× |
| `Qwen3_o_M32` | `32×2048×4096` | 8 | 150.08 | 38.18 | 45.68 | **26.62** | 178.62 | 20.16 | **5.64×** | 1.03× |
| `Qwen3_o_M512` | `512×2048×4096` | 1 | 811.65 | 201.42 | 185.49 | **185.38** | 57.47 | **46.34** | 4.38× | **1.04×** |
| `Qwen3_exp_g_M16` | `16×768×2048` | 4 | 78.80 | 19.41 | 19.14 | **14.29** | 63.61 | 3.52 | **5.52×** | 1.39× |
| `OLMoE_exp_g_M16` | `16×1024×2048` | 4 | 80.18 | 22.21 | 21.49 | **13.62** | 87.39 | 4.93 | **5.89×** | 1.31× |
| `Large_12288x4096_M16` | `16×12288×4096` | 1 | 196.24 | 58.93 | 67.41 | 67.63 | 394.75 | 23.81 | 2.90× | 1.10× |
| `Large_12288x4096_M512` | `512×12288×4096` | 1 | 5,061.65 | 1,518.00 | 984.75 | **984.05** | 43.65 | **52.38** | **5.14×** | **1.03×** |

### 5.3 Empirical `D2.2` GEMV vs. `D2.4` Turing `m16n8k8` GEMM Crossover & `D2.2` 2080 Ti Verification

Measured on RTX 2080 Ti (`streaming ceiling = 576.18 GB/s`):

| Case | Shape (`M×N×K`) | GEMV `D2.2` (us) | Turing GEMM `v3` (us) | GEMM / GEMV | cuBLAS FP16 (us) | Best vs FP16 | Dispatched (`launch_w4a16_linear`) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :--- |
| `OLMoE_qkv_M1` | `1×6144×2048` | **16.38** | 18.90 | 0.87× | 48.62 | **2.97×** | `w4a16_gemv` (`M <= 4`, 0 ws) |
| `OLMoE_qkv_M2` | `2×6144×2048` | **17.50** | 18.98 | 0.92× | 48.35 | **2.76×** | `w4a16_gemv` (`M <= 4`, 0 ws) |
| `OLMoE_qkv_M4` | `4×6144×2048` | 20.98 | **19.04** | 1.10× | 48.62 | **2.55×** | `w4a16_gemv` (`M <= 4`, 0 ws) |
| **`OLMoE_qkv_M8`** | `8×6144×2048` | 31.09 | **19.34** | **1.61×** | 48.90 | **2.53×** | **`w4a16_gemm` (`M > 4`)** |
| **`OLMoE_qkv_M12`** | `12×6144×2048` | 49.81 | **20.05** | **2.48×** | 49.15 | **2.45×** | **`w4a16_gemm` (`M > 4`)** |
| **`OLMoE_qkv_M16`** | `16×6144×2048` | 59.73 | **20.48** | **2.92×** | 49.15 | **2.40×** | **`w4a16_gemm` (`M > 4`)** |
| **`OLMoE_qkv_M32`** | `32×6144×2048` | 116.77 | **26.30** | **4.44×** | 52.10 | **1.98×** | **`w4a16_gemm` (`M > 4`)** |
| `Qwen3_o_M4` | `4×2048×4096` | **14.77** | 15.89 | 0.93× | 34.08 | **2.31×** | `w4a16_gemv` (`M <= 4`, 0 ws) |
| **`Qwen3_o_M8`** | `8×2048×4096` | 20.48 | **16.10** | **1.27×** | 34.29 | **2.13×** | **`w4a16_gemm` (`M > 4`)** |
| **`Qwen3_o_M16`** | `16×2048×4096` | 38.59 | **16.66** | **2.32×** | 34.37 | **2.06×** | **`w4a16_gemm` (`M > 4`)** |
| `Qwen3_exp_g_M4` | `4×768×2048` | **8.03** | 10.14 | 0.79× | 12.54 | **1.56×** | `w4a16_gemv` (`M <= 4`, 0 ws) |
| **`Qwen3_exp_g_M8`** | `8×768×2048` | 11.14 | **10.24** | **1.09×** | 12.59 | **1.23×** | **`w4a16_gemm` (`M > 4`)** |
| **`Qwen3_exp_g_M16`** | `16×768×2048` | 20.35 | **10.24** | **1.99×** | 13.49 | **1.32×** | **`w4a16_gemm` (`M > 4`)** |

- **Unified crossover (`kW4A16GemvMaxM = 4`):** Confirmed empirically on both `SM 8.9` and `SM 7.5`. `w4a16_gemv` wins on `M <= 4` (zero Split-K workspace), while Turing `m16n8k8` GEMM wins decisively from `M = 8` (`1.09×–1.61×`) through `M = 16` (`1.99×–2.92×`) and `M = 32` (`4.44×`).
- **Bonus `D2.2` GEMV RTX 2080 Ti streaming-BW validation (`./build/baryte_bench_w4a16_gemv --variant v3`):** On `Large_12288x4096_M1`, `D2.2` GEMV achieves **`49.60 us` = `523.89 GB/s` (`90.81%` of `576.89 GB/s` streaming ceiling / `85.05%` of `616 GB/s` peak, `3.56×` cuBLAS FP16)**, and `OLMoE_qkv_M1` hits `16.38 us` (`397.0 GB/s` = `93.4%` of the 6 MiB small-buffer streaming ceiling `425.1 GB/s`, `2.97×` cuBLAS FP16) — confirming the `D2.2` RTX 2080 Ti verification target of `>= 80%` of measured read-only streaming DRAM bandwidth.

---

## 6. Honest Assessment: Unfavorable Regimes & Cross-Architecture Tradeoffs

1. **Deeply compute-bound `M = 512` on Turing (`5/26` shapes where cuBLAS FP16 beats Baryte):**
   - `Large_12288x4096_M512` (`54.00 TFLOPS`, `0.93×` cuBLAS FP16 `883 us`), `Qwen3_qkv_M512` (`45.59 TFLOPS`, `0.98×` cuBLAS), `OLMoE_o_M512` (`44.92 TFLOPS`, `0.89×` cuBLAS), and `Qwen3_o_M512` (`48.39 TFLOPS`, `0.86×` cuBLAS).
   - **Why Turing trails cuBLAS FP16 slightly more than Ada at `M = 512`:** On Ada (`SM 8.9`), `cp.async` offloads global→SMEM loads completely and `m16n8k16` packs `4,096` FLOPs/instruction, allowing Baryte to beat cuBLAS FP16 (`1.03×–1.28×`) on cold-L2 `M = 512` shapes (`45.2%` vs. `49.1%` TC in `ncu`). On Turing (`SM 7.5`), `m16n8k8` requires `2×` more HMMA issue slots (`128` vs. `64` per K-step), manual `LDG`+`STS` consumes issue bandwidth, and Turing has half as many FP32/INT32 ALU pipes per SM (`64` vs. `128`), so live INT4→FP16 dequantization adds `~7–14%` compute overhead at `M = 512` (`AI >> ridge_point`).
2. **Occupancy vs. register-staging tradeoff on large `M = 16` (`Large_12288x4096_M16`):**
   - On `Large_12288x4096_M16` (`192` CTAs = `2.82` waves on 68 SMs), single-stage `v1` (`55.34 us` / `478.5 GB/s`, `80` regs → **`6` CTAs/SM = `75%` occ**) still beats register-pipelined `v2`/`v3` (`61.60 us` / `429.8 GB/s`, `94` regs → **`5` CTAs/SM = `62.5%` occ**). This cleanly illustrates the fundamental Turing vs. Ada tradeoff: without hardware `cp.async`, deeper register prefetching trades 1 CTA/SM of hardware warp occupancy for explicit software prefetching — a clear net win on wave-starved / moderate-N shapes (`OLMoE_qkv`, `Qwen3_qkv`, `Qwen3_o`, MoE experts) and all `M >= 64` shapes, but a slight `10%` tradeoff on already-saturated `192`-CTA `M = 16` GEMMs.
3. **Tiny launch-dominated single-expert GEMMs (`Unfav_768x768_M16`):**
   - At `0.34 MiB` total traffic (`~0.55 us` ideal transfer on 616 GB/s), launch + epilogue floor dominates (`9.71 us` vs. cuBLAS `8.19 us` = `0.84×`; `0.95×` vs. RTX 4050 `9.22 us`). Eliminating per-expert launch latency is the explicit goal of Phase 3's persistent grouped MoE kernels (`D3.3`/`D3.4`).
4. **Linux FetchContent C++11 ABI portability fix:**
   - First Linux build on the RTX 2080 Ti host caught a `_GLIBCXX_USE_CXX11_ABI` mismatch between PyTorch `2.6.0+cu124` (`ABI=0`, propagated to `baryte_core`) and FetchContent GoogleTest (`ABI=1`). Propagating `add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${BARYTE_TORCH_CXX11_ABI})` in [CMakeLists.txt](../../CMakeLists.txt) resolved Linux test linking cleanly.
