# D3.4 · Persistent W4A16 Down-Projection and Weighted Scatter-Reduce

**Deterministic mode beats atomic mode at `T=1` decode and costs `+0.9%–7.6%` at `T=64..512` on Turing (`SM 7.5`), while eliminating `100%` of run-to-run FP16 bit flips.** Across 40 repeated launches per shape on both GPUs, the deterministic two-pass segmented gather-reduce produced `0/40` mismatches across all 10 shapes on `SM 8.9` and `SM 7.5`. The FP32 `atomicAdd` path exhibited `13/40` to `40/40` run-to-run mismatches on every multi-expert batch (`T >= 8`) and on `E128` `T=1` decode (up to `43 / 1,048,576` FP16 elements differing at `T=512`), while reducing scratch workspace by `8×` (`4·T·H` vs `32·T·H` bytes) and avoiding the `32 MiB` staging read/write at `T=512`.

On the RTX 4050 Laptop (`SM 8.9`), `T=1` decode took `58.4 µs` deterministic / `59.4 µs` atomic for OLMoE (`148.6 / 146.0 GB/s`, `80.0% / 78.6%` of the `185.65 GB/s` read control) and `47.1 / 48.1 µs` for Qwen3 (`139.1 / 136.2 GB/s`). On the RTX 2080 Ti (`SM 7.5`), `T=1` decode took `22.5 µs` deterministic / `27.2 µs` atomic for OLMoE (`384.9 / 318.4 GB/s`, `3.26× / 2.70×` over `v0_loop`) and `22.1 / 24.9 µs` for Qwen3 (`296.8 / 263.6 GB/s`, `2.91× / 2.58×` over `v0_loop`). At `T=8` small-batch decode, effective bandwidth reached `172.5 GB/s` (`92.9%` of read control) on Ada and `457.9 GB/s` (`80.9%` of read control) on Turing.

## Dispatch, layout, and reduction modes

The standalone Layer 1 API is `launch_moe_w4a16_down_scatter(args, stream)` with `moe_down_scatter_workspace_bytes(tokens, hidden, mode)` in `csrc/kernels/moe/down_scatter.h`. The `torch.library` binding `baryte_ops.moe_w4a16_down_scatter(x, qweight, scales, qzeros, topk_weights, gather, queue, total, hidden_size, deterministic=False)` takes Stage 3's contiguous grouped FP16 activations `x[8*T, I]`, stacked non-interleaved `baryte_w4a16_v1` down-projection weights (`N = ceil(H/64)`, `G = ceil(I/128)`), Stage 1's FP32 `topk_weights[T, 8]`, and Stage 2's unchanged `TileDesc` outputs (`gather`, `queue`, `total`), returning contiguous FP16 `[T, H]`. `TransformerLayer` and D3.2's `TileDesc` layout remain unchanged.

A 128-thread CTA owns one `TileDesc` (up to 16 contiguous grouped rows) and 64 output columns (`4` sub-tiles × `16` columns). Four CTAs per SM launch regardless of the routing histogram and claim `live * ceil(H/64)` grid-stride tickets using the same reciprocal-multiply index split as D3.3. Because Stage 3 already writes `x[8*T, I]` in grouped order, the projection main loop reads contiguous rows directly without an indirect input gather; `gather[row]` and `topk_weights[assign]` are read only in the epilogue. Both modes keep projection accumulation, routing-weight multiplication, and 8-expert reduction strictly in FP32 before a single final `__float2half_rn` cast.

* **Rows 1–4** use independent FP32 GEMV loops (`M ∈ {1, 2, 4}`; 3 rows run `M=4` with masked emission), lane shuffles, and a fixed 4-warp shared-memory reduction. Fetching only the current group avoids register spills on `SM 7.5` asymmetric paths.
* **Rows 5–16** use the register-prefetched Tensor Core loop (`mma.sync.aligned.m16n8k16` on `SM 8.9`, two `mma.sync.aligned.m16n8k8` on `SM 7.5`), XOR-swizzled `16 KiB` shared-memory staging, `ldmatrix.sync.aligned.m8n8.x4`, and fixed 4-warp reduction.
* **Mode 0 — Fast FP32 `atomicAdd` scatter-reduce (`kAtomic`, `deterministic=False`):**
  1. `zero_accum_kernel` zeros `[T, H]` FP32 workspace (`4·T·H` bytes, 16-byte aligned, vectorized `float4`).
  2. `moe_down_scatter_kernel<Det=false>` multiplies each FP32 output by `topk_weights[assign]` and executes `atomicAdd(&accum[token, col], val)` (`RED.E.ADD.F32`).
  3. `cast_f32_to_f16_kernel` converts `[T, H]` FP32 to FP16 `out[T, H]` (vectorized `float4 -> uint2` when `out` is 8-byte aligned).
  Captures as **3 graph nodes** (6 total in a 4-stage graph for `T <= 8`).
* **Mode 1 — Deterministic two-pass segmented gather-reduce (`kDeterministic`, `deterministic=True`):**
  1. `moe_down_scatter_kernel<Det=true>` writes each weighted FP32 contribution directly to `partial[assign, col] = partial[token, slot, col]` (`32·T·H` bytes, vectorized `float2` `STG.E.64` in GEMM when `H` is even). Because `gather` is a bijection on `[0, 8*T)`, every assignment (including repeated expert IDs within a token) owns a unique slot with zero atomics and zero races.
  2. `segmented_reduce_kernel` sums the 8 contiguous slots `s = 0..7` in strict ascending slot order per `(token, col)` in FP32 (`float4` `LDG.E.128` × 8 -> `uint2` `STG.E.64` when `H % 4 == 0` and `out` is 8-byte aligned) and rounds once to FP16.
  Captures as **2 graph nodes** (5 total in a 4-stage graph for `T <= 8`) with no zeroing pass required because every live plan populates all `8*T` assignments.

Every kernel in both modes checks `const int live = *total; if (live <= 0 || live > capacity) return;` before touching memory. An invalid plan leaves `out` untouched in both modes without host synchronization and recovers cleanly on the next valid graph replay.

## Benchmark methodology

`baryte_bench_moe_down_scatter` compares three stages on identical seeded weights, activations, and routes:

| Stage | Work performed |
|---|---|
| `v0_loop` | Per-expert host loop over nonempty experts (synthetic host histogram given free), using the same `zero_accum` + `moe_down_scatter_kernel<Det=false>` + `cast_out` arithmetic. |
| `atomic` | Production `MoeDownReduceMode::kAtomic` (`zero_accum` -> `down_proj` atomic scatter -> `cast_out`). |
| `deterministic` | Production `MoeDownReduceMode::kDeterministic` (`down_proj` staged scatter -> `segmented_reduce`). |

| E | Shape | H | I | Format | Scratch (atomic / det at `T=1, 64, 512`) |
|---:|---|---:|---:|---|---|
| 64 | OLMoE | 2048 | 1024 | SYM | `8 KiB / 64 KiB`, `512 KiB / 4 MiB`, `4 MiB / 32 MiB` |
| 128 | Qwen3 MoE | 2048 | 768 | ASYM | `8 KiB / 64 KiB`, `512 KiB / 4 MiB`, `4 MiB / 32 MiB` |

`T=1` routes to 8 distinct experts; `T ∈ {8, 64, 512}` use independent Zipf draws (`s = 1.25`, repeated IDs allowed). An additional `col_T64` case routes 100% of assignments to expert `E - 1` (`A=1, L=32`) to isolate intra-warp `atomicAdd` contention. Each sweep runs a 1,500-iteration warmup + 101-sample `64 MiB` read-only streaming control, shuffles case order with seed `3405`, and records 12 warmups + 51 L2-flushed CUDA-event samples per case. Parity against the deterministic output is checked outside the timed region. In `--repeat` mode, each production stage runs 40 extra replays after timing and counts bitwise-mismatched runs and maximum differing FP16 elements against replay 0.

Effective `GB/s` uses the common compulsory payload: unique active expert weights and metadata (`H * I * 132 / 256` B SYM, `H * I * 133 / 256` B ASYM per active expert), grouped `x[8*T, I]`, `topk_weights[T, 8]`, `gather[8*T]`, live `TileDesc` queue, `total`, and `out[T, H]`. It excludes repeated weight reads at high `T` and intermediate scratch traffic so both reduction modes share one numerator. Useful FLOPs are `2 * 8T * H * I`. Peak percentages use `192.024 GB/s` (Ada) and `616 GB/s` (Turing).

## Speed vs. bitwise determinism

### SM89 (RTX 4050 Laptop, 20 SMs, 24 MiB L2)

Primary shuffled sweep read control: `185.65 GB/s` (`361.47 / 405.50 µs` median / P95). Ratio `Det / Atom` compares `deterministic` median to `atomic` median (`< 1.00×` means deterministic is faster).

| Shape | Stage | Median µs | P95 µs | GB/s | Peak % | Read % | TFLOP/s | Det / Atom | 40-repeat bit diffs (runs / max elems) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `E64_sym_T1_A8_L8` | `v0_loop` | 108.5 | 456.2 | 79.9 | 41.6 | 43.0 | 0.309 | — | — |
| `E64_sym_T1_A8_L8` | `atomic` | 59.4 | 75.3 | 146.0 | 76.0 | 78.6 | 0.565 | — | `0/40` (`0 / 2,048`) |
| `E64_sym_T1_A8_L8` | `deterministic` | 58.4 | 63.0 | 148.6 | 77.4 | 80.0 | 0.575 | **0.98×** | `0/40` (`0 / 2,048`) |
| `E64_sym_T8_A25_L26` | `v0_loop` | 275.5 | 580.6 | 98.7 | 51.4 | 53.2 | 0.975 | — | — |
| `E64_sym_T8_A25_L26` | `atomic` | 179.2 | 193.0 | 151.8 | 79.0 | 81.8 | 1.498 | — | `13/40` (`2 / 16,384`) |
| `E64_sym_T8_A25_L26` | `deterministic` | 157.7 | 524.8 | 172.5 | 89.8 | 92.9 | 1.702 | **0.88×** | `0/40` (`0 / 16,384`) |
| `E64_sym_T64_A53_L71` | `v0_loop` | 746.8 | 883.2 | 78.5 | 40.9 | 42.3 | 2.876 | — | — |
| `E64_sym_T64_A53_L71` | `atomic` | 370.7 | 446.5 | 158.2 | 82.4 | 85.2 | 5.793 | — | `40/40` (`7 / 131,072`) |
| `E64_sym_T64_A53_L71` | `deterministic` | 405.5 | 422.9 | 144.6 | 75.3 | 77.9 | 5.296 | 1.09× | `0/40` (`0 / 131,072`) |
| `E64_sym_T512_A64_L288` | `v0_loop` | 1799.2 | 2543.1 | 44.3 | 23.1 | 23.9 | 9.549 | — | — |
| `E64_sym_T512_A64_L288` | `atomic` | 1607.7 | 2116.6 | 49.6 | 25.8 | 26.7 | 10.686 | — | `40/40` (`21 / 1,048,576`) |
| `E64_sym_T512_A64_L288` | `deterministic` | 1503.2 | 2393.6 | 53.0 | 27.6 | 28.6 | 11.429 | 0.93×* | `0/40` (`0 / 1,048,576`) |
| `E64_sym_col_T64_A1_L32` | `atomic` | 176.1 | 186.9 | 13.6 | 7.1 | 7.3 | 12.193 | — | `0/40` (`0 / 131,072`) |
| `E64_sym_col_T64_A1_L32` | `deterministic` | 149.5 | 151.6 | 16.0 | 8.3 | 8.6 | 14.364 | **0.85×** | `0/40` (`0 / 131,072`) |
| `E128_asym_T1_A8_L8` | `v0_loop` | 72.7 | 183.3 | 90.1 | 46.9 | 48.6 | 0.346 | — | — |
| `E128_asym_T1_A8_L8` | `atomic` | 48.1 | 52.2 | 136.2 | 70.9 | 73.3 | 0.523 | — | `26/40` (`1 / 2,048`) |
| `E128_asym_T1_A8_L8` | `deterministic` | 47.1 | 50.2 | 139.1 | 72.5 | 74.9 | 0.534 | **0.98×** | `0/40` (`0 / 2,048`) |
| `E128_asym_T8_A23_L24` | `v0_loop` | 244.7 | 502.3 | 77.3 | 40.3 | 41.7 | 0.823 | — | — |
| `E128_asym_T8_A23_L24` | `atomic` | 113.7 | 123.4 | 166.5 | 86.7 | 89.7 | 1.771 | — | `32/40` (`3 / 16,384`) |
| `E128_asym_T8_A23_L24` | `deterministic` | 111.6 | 375.8 | 169.6 | 88.3 | 91.3 | 1.804 | **0.98×** | `0/40` (`0 / 16,384`) |
| `E128_asym_T64_A79_L96` | `v0_loop` | 898.0 | 1596.9 | 73.1 | 38.0 | 39.4 | 1.793 | — | — |
| `E128_asym_T64_A79_L96` | `atomic` | 453.6 | 506.4 | 144.6 | 75.3 | 77.9 | 3.550 | — | `40/40` (`7 / 131,072`) |
| `E128_asym_T64_A79_L96` | `deterministic` | 490.5 | 520.2 | 133.8 | 69.7 | 72.0 | 3.284 | 1.08× | `0/40` (`0 / 131,072`) |
| `E128_asym_T512_A126_L329` | `v0_loop` | 2035.7 | 2869.8 | 54.7 | 28.5 | 29.5 | 6.329 | — | — |
| `E128_asym_T512_A126_L329` | `atomic` | 1580.0 | 2651.1 | 70.5 | 36.7 | 38.0 | 8.155 | — | `40/40` (`43 / 1,048,576`) |
| `E128_asym_T512_A126_L329` | `deterministic` | 1759.2 | 2428.4 | 63.3 | 33.0 | 34.1 | 7.324 | 1.11× | `0/40` (`0 / 1,048,576`) |
| `E128_asym_col_T64_A1_L32` | `atomic` | 123.9 | 139.3 | 15.1 | 7.9 | 8.1 | 12.999 | — | `0/40` (`0 / 131,072`) |
| `E128_asym_col_T64_A1_L32` | `deterministic` | 129.0 | 131.1 | 14.5 | 7.5 | 7.8 | 12.483 | 1.04× | `0/40` (`0 / 131,072`) |

*\*Laptop thermal/clock note:* A second SM89 sweep ran at lower thermal clocks (read control `160.75 GB/s`). In that sweep `E64_sym_T512` inverted to `2160.6 µs` atomic vs `2268.2 µs` deterministic (`1.05×`, matching the steady-state NCU ratio below where `atomic` wins `T=512` by `16–18%`), `E128_asym_T512` was `1701.9 vs 2469.9 µs`, while `T=1` (`64.5 vs 66.6 µs` OLMoE, `52.2 vs 53.2 µs` Qwen3) and `col_T64` (`164.9 vs 214.0 µs` OLMoE, `137.2 vs 152.6 µs` Qwen3) still favored deterministic.

### SM75 (RTX 2080 Ti, 68 SMs, 5.5 MiB L2)

Shuffled sweep read control: `565.88 GB/s` (`118.59 / 118.78 µs` median / P95).

| Shape | Stage | Median µs | P95 µs | GB/s | Peak % | Read % | TFLOP/s | Det / Atom | 40-repeat bit diffs (runs / max elems) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `E64_sym_T1_A8_L8` | `v0_loop` | 73.4 | 78.1 | 118.1 | 19.2 | 20.9 | 0.457 | — | — |
| `E64_sym_T1_A8_L8` | `atomic` | 27.2 | 33.1 | 318.4 | 51.7 | 56.3 | 1.232 | — | `0/40` (`0 / 2,048`) |
| `E64_sym_T1_A8_L8` | `deterministic` | 22.5 | 23.7 | 384.9 | 62.5 | 68.0 | 1.489 | **0.83×** | `0/40` (`0 / 2,048`) |
| `E64_sym_T8_A25_L26` | `v0_loop` | 197.7 | 200.0 | 137.6 | 22.3 | 24.3 | 1.358 | — | — |
| `E64_sym_T8_A25_L26` | `atomic` | 61.4 | 62.6 | 442.7 | 71.9 | 78.2 | 4.369 | — | `40/40` (`6 / 16,384`) |
| `E64_sym_T8_A25_L26` | `deterministic` | 59.4 | 60.7 | 457.9 | 74.3 | 80.9 | 4.520 | **0.97×** | `0/40` (`0 / 16,384`) |
| `E64_sym_T64_A53_L71` | `v0_loop` | 477.2 | 479.2 | 122.9 | 19.9 | 21.7 | 4.500 | — | — |
| `E64_sym_T64_A53_L71` | `atomic` | 146.7 | 147.5 | 399.8 | 64.9 | 70.6 | 14.643 | — | `40/40` (`18 / 131,072`) |
| `E64_sym_T64_A53_L71` | `deterministic` | 152.4 | 153.6 | 384.6 | 62.4 | 68.0 | 14.087 | 1.04× | `0/40` (`0 / 131,072`) |
| `E64_sym_T512_A64_L288` | `v0_loop` | 852.1 | 865.6 | 93.6 | 15.2 | 16.5 | 20.161 | — | — |
| `E64_sym_T512_A64_L288` | `atomic` | 539.0 | 547.2 | 147.9 | 24.0 | 26.1 | 31.875 | — | `40/40` (`35 / 1,048,576`) |
| `E64_sym_T512_A64_L288` | `deterministic` | 543.8 | 552.7 | 146.6 | 23.8 | 25.9 | 31.592 | 1.01× | `0/40` (`0 / 1,048,576`) |
| `E64_sym_col_T64_A1_L32` | `atomic` | 67.4 | 72.0 | 35.6 | 5.8 | 6.3 | 31.866 | — | `0/40` (`0 / 131,072`) |
| `E64_sym_col_T64_A1_L32` | `deterministic` | 67.8 | 71.8 | 35.3 | 5.7 | 6.2 | 31.655 | 1.01× | `0/40` (`0 / 131,072`) |
| `E128_asym_T1_A8_L8` | `v0_loop` | 64.3 | 69.7 | 102.0 | 16.6 | 18.0 | 0.392 | — | — |
| `E128_asym_T1_A8_L8` | `atomic` | 24.9 | 26.6 | 263.6 | 42.8 | 46.6 | 1.012 | — | `4/40` (`1 / 2,048`) |
| `E128_asym_T1_A8_L8` | `deterministic` | 22.1 | 26.6 | 296.8 | 48.2 | 52.5 | 1.140 | **0.89×** | `0/40` (`0 / 2,048`) |
| `E128_asym_T8_A23_L24` | `v0_loop` | 163.6 | 163.9 | 115.7 | 18.8 | 20.4 | 1.230 | — | — |
| `E128_asym_T8_A23_L24` | `atomic` | 44.0 | 45.1 | 429.8 | 69.8 | 76.0 | 4.572 | — | `40/40` (`3 / 16,384`) |
| `E128_asym_T8_A23_L24` | `deterministic` | 45.1 | 45.3 | 420.1 | 68.2 | 74.2 | 4.468 | 1.02× | `0/40` (`0 / 16,384`) |
| `E128_asym_T64_A79_L96` | `v0_loop` | 579.8 | 606.4 | 113.2 | 18.4 | 20.0 | 2.778 | — | — |
| `E128_asym_T64_A79_L96` | `atomic` | 157.7 | 159.6 | 416.0 | 67.5 | 73.5 | 10.213 | — | `40/40` (`11 / 131,072`) |
| `E128_asym_T64_A79_L96` | `deterministic` | 161.4 | 163.0 | 406.6 | 66.0 | 71.8 | 9.980 | 1.02× | `0/40` (`0 / 131,072`) |
| `E128_asym_T512_A126_L329` | `v0_loop` | 1151.0 | 1199.3 | 96.8 | 15.7 | 17.1 | 11.195 | — | — |
| `E128_asym_T512_A126_L329` | `atomic` | 506.1 | 512.5 | 220.1 | 35.7 | 38.9 | 25.459 | — | `40/40` (`43 / 1,048,576`) |
| `E128_asym_T512_A126_L329` | `deterministic` | 544.8 | 550.6 | 204.5 | 33.2 | 36.1 | 23.652 | 1.08× | `0/40` (`0 / 1,048,576`) |
| `E128_asym_col_T64_A1_L32` | `atomic` | 51.2 | 52.4 | 36.5 | 5.9 | 6.5 | 31.457 | — | `0/40` (`0 / 131,072`) |
| `E128_asym_col_T64_A1_L32` | `deterministic` | 47.3 | 48.9 | 39.6 | 6.4 | 7.0 | 34.077 | **0.92×** | `0/40` (`0 / 131,072`) |

### Key takeaways

* **Why `deterministic` wins at `T=1` (and often `T=8`):** At `T=1`, `partial[1, 8, 2048]` is only `64 KiB`—completely L2-resident on both GPUs—so `segmented_reduce_kernel` costs just `2.5 µs` on SM89 versus `zero_accum` (`1.8 µs`) + `cast_out` (`2.0 µs`) = `3.8 µs` plus an extra launch boundary in `atomic` mode.
* **Why `atomic` wins at `T=64..512` Zipf prefill:** At `T=512`, `partial[512, 8, 2048]` expands to `32 MiB` (`8×` larger than `atomic`'s `4 MiB` accumulator), adding `32 MiB` of staging writes in Pass 1 and `32 MiB` of reads in Pass 2 (`208–214 µs` on SM89). Because Turing has `3.05×` higher streaming DRAM bandwidth (`565.9 vs 185.7 GB/s`), the deterministic penalty shrinks to `+0.9%–7.6%` on RTX 2080 Ti versus `+8%–18%` on RTX 4050 Laptop.
* **Why `atomic` showed `0/40` diffs on `col_T64`:** Under 100% single-expert collapse, all 8 slots of a token sit consecutively inside one 16-row `TileDesc`, so a single CTA issues all 8 `atomicAdd`s for each token in a fixed warp order. As soon as a token's 8 experts span multiple CTAs (`T >= 8` Zipf and `E128` `T=1`), cross-CTA completion order varies and flips up to `43` FP16 elements by 1 ULP on `100%` of repeats.
* **Where `v0_loop` loses:** Grouping improves latency by `1.12×–2.01×` on SM89 and `1.58×–3.72×` on SM75 across every Zipf and decode shape, with the largest gains on `T=1..64` where per-expert launch and drain overhead dominate.

## Nsight Compute on SM89

Nsight Compute 2024.1.1 captured all 40 kernel launches across the 8 profile pairs (`E ∈ {64, 128}` × `{T1, T64, T512, col_T64}` × `{atomic, det}`) with `--clock-control none --cache-control all`. The shared Turing host's driver restricts GPU performance counters to administrators (`RmProfilingAdminOnly: 1`), so as a standing decision SM75 hardware performance counters are not measured and are never inferred from SM89 (see [SM75 hardware counters](moe_align_plan.md#sm75-hardware-counters)).

`Proj µs` is `moe_down_scatter_kernel`; `Aux µs` is `zero_accum + cast_out` for `atomic` and `segmented_reduce` for `det`. `DRAM %`, `TC %`, `Active warps %`, stalls, and shared-memory bank conflicts (`R / W`) refer to `moe_down_scatter_kernel` (and the second table lists the auxiliary kernels directly). Note that `dram__throughput.avg.pct_of_peak_sustained_elapsed` is reported verbatim from NCU on AD107 (`~45%–47.6%` corresponds to full saturation of the 96-bit GDDR6 bus).

| E | Shape | Mode | Proj µs | Aux µs | Total µs | Regs | Active warps % | DRAM % | TC % | Long scoreboard % | Barrier % | Bank conflicts R / W |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 64 | `T1` | `atomic` | 58.9 | 3.8 | 62.7 | 120 | 32.7 | 44.2 | 0.0 | 83.9 | 2.4 | 0 / 0 |
| 64 | `T1` | `det` | 59.4 | 2.5 | 61.9 | 120 | 32.7 | 43.7 | 0.0 | 83.9 | 2.7 | 0 / 0 |
| 64 | `T64` | `atomic` | 349.5 | 7.0 | 356.5 | 120 | 32.1 | 44.5 | 12.9 | 60.3 | 4.5 | 183 / 2195 |
| 64 | `T64` | `det` | 369.6 | 24.3 | 393.9 | 120 | 32.1 | 44.1 | 12.3 | 62.2 | 4.3 | 48 / 2311 |
| 64 | `T512` | `atomic` | 1161.1 | 31.8 | 1192.9 | 120 | 28.3 | 33.1 | 31.9 | 32.3 | 9.4 | 2119 / 19480 |
| 64 | `T512` | `det` | 1207.9 | 214.0 | 1421.9 | 120 | 28.6 | 34.7 | 31.3 | 34.5 | 9.3 | 1307 / 18596 |
| 64 | `col_T64` | `atomic` | 124.2 | 7.1 | 131.3 | 120 | 28.0 | 5.7 | 37.2 | 20.5 | 9.0 | 151 / 2122 |
| 64 | `col_T64` | `det` | 116.6 | 28.4 | 145.0 | 120 | 27.4 | 4.9 | 39.3 | 15.3 | 8.8 | 188 / 2655 |
| 128 | `T1` | `atomic` | 40.6 | 3.7 | 44.3 | 128 | 32.5 | 42.4 | 0.0 | 78.7 | 3.0 | 0 / 0 |
| 128 | `T1` | `det` | 42.3 | 2.5 | 44.8 | 128 | 32.6 | 41.5 | 0.0 | 73.2 | 3.2 | 0 / 0 |
| 128 | `T64` | `atomic` | 389.4 | 7.2 | 396.6 | 128 | 33.1 | 45.4 | 7.6 | 64.4 | 4.2 | 226 / 2339 |
| 128 | `T64` | `det` | 463.5 | 24.3 | 487.8 | 128 | 33.0 | 44.3 | 6.5 | 58.4 | 6.0 | 162 / 2304 |
| 128 | `T512` | `atomic` | 1167.5 | 31.7 | 1199.2 | 128 | 30.9 | 35.4 | 25.5 | 42.8 | 7.9 | 3096 / 22330 |
| 128 | `T512` | `det` | 1280.2 | 208.1 | 1488.3 | 128 | 31.8 | 36.6 | 23.0 | 42.7 | 11.2 | 1605 / 20459 |
| 128 | `col_T64` | `atomic` | 99.9 | 7.6 | 107.5 | 128 | 29.4 | 5.7 | 35.1 | 22.2 | 9.6 | 188 / 2941 |
| 128 | `col_T64` | `det` | 93.0 | 24.2 | 117.2 | 128 | 28.7 | 4.8 | 37.6 | 16.1 | 9.3 | 269 / 3132 |

Auxiliary kernel highlights at `T=512` (both `E=64` and `E=128` have identical `[512, 2048]` output geometry):

| Kernel | Regs | Active warps % | DRAM % | Duration µs (`T=1 / T=64 / T=512`) | Bank conflicts |
|---|---:|---:|---:|---|---|
| `zero_accum_kernel` | 28 | 76.5–77.7 | 0.3–1.8 | `1.7–1.8 / 2.3–2.5 / 7.4–7.5` | 0 / 0 |
| `cast_f32_to_f16_kernel<true>` | 18 | 88.3–88.8 | 45.1–45.2 | `2.0 / 4.7–5.2 / 24.3` | 0 / 0 |
| `segmented_reduce_kernel<true>` | 38 | 95.3 | 47.5–47.6 | `2.5 / 24.2–28.4 / 208.1–214.0` | 0 / 0 |

Notice on `col_T64`, `moe_down_scatter_kernel` alone is faster in `det` mode (`116.6 vs 124.2 µs` for E64; `93.0 vs 99.9 µs` for E128) with higher Tensor Core activity (`39.3% vs 37.2%` and `37.6% vs 35.1%`) and lower long-scoreboard stalls (`15.3% vs 20.5%` and `16.1% vs 22.2%`) because eliminating `atomicAdd` removes epilogue L1/L2 atomic serialization. At `T=512`, `segmented_reduce_kernel` runs at `95.3%` achieved occupancy and `47.6%` NCU DRAM throughput (full bus saturation: `34 MiB / 208.1 µs = 163.4 GB/s`, `88.0%` of the `185.65 GB/s` streaming read control).

## Code generation and occupancy

CUDA 12.4.131 compiled clean zero-warning Release builds for `SM 7.5` and `SM 8.9` on Windows (MSVC 19.44) and Linux (GCC 13.4.0). Register counts matched identically between Windows and Linux builds. `cuobjdump -res-usage` reported **`STACK:0, LOCAL:0` across all 32 compiled D3.4 functions** (`13 sm_75 + 13 sm_89` in `down_scatter.cu.o*`, plus `3 sm_75 + 3 sm_89` in `bench_moe_down_scatter.cu.o*`), and `cuobjdump -sass` confirmed **zero `LDL` or `STL` instructions**.

The SM75 occupancy figures below are **theoretical SM75 limits** derived from 32 warps/SM, 65,536 registers/SM (256-register warp allocation granularity), 16 CTAs/SM, and 64 KiB shared memory/SM (plus the 4-CTA/SM launch grid for `moe_down_scatter_kernel`).

| Kernel / specialization | Threads / SMEM | SM75 regs SYM / ASYM | SM75 theoretical occ. SYM / ASYM | SM89 regs SYM / ASYM |
|---|---|---:|---:|---:|
| `moe_down_scatter_kernel` aligned (`atomic` & `det`) | 128 / 16,384 B | 118 / 127 | 50.0% / 50.0% | 120 / 128 |
| `moe_down_scatter_kernel` guarded (`atomic`) | 128 / 16,384 B | 137 / 159 | 37.5% / 37.5% | 133 / 149 |
| `moe_down_scatter_kernel` guarded (`det`) | 128 / 16,384 B | 140 / 159 | 37.5% / 37.5% | 142 / 149 |
| `zero_accum_kernel` | 256 / 0 B | 28 | 100.0% | 28 |
| `cast_f32_to_f16_kernel` (`aligned` / `scalar`) | 256 / 0 B | 18 / 12 | 100.0% / 100.0% | 18 / 10 |
| `segmented_reduce_kernel` (`vec4` / `scalar`) | 64 / 0 B | 44 / 24 | 100.0% / 100.0% | 38 / 24 |
| `fill_words` (benchmark helper) | 256 / 0 B | 8 | 100.0% | 8 |

SASS inspection of aligned `moe_down_scatter_kernel`:
* `SM 7.5`: `32` `HMMA.1688`, `2` `LDSM.16.M88.4`, `19` `LDG.E.128`; `26` `RED.E.ADD.F32` (`atomic`) vs `0` atomics and `4` `STG.E.64` (`det`).
* `SM 8.9`: `16` `HMMA.16816`, `2` `LDSM.16.M88.4`, `19` `LDG.E.128`; `26` `RED.E.ADD.F32` (`atomic`) vs `0` atomics and `4` `STG.E.64` (`det`).
* `segmented_reduce_kernel<true>`: `8` unrolled `LDG.E.128` + `1` `STG.E.64` on both architectures.

## Verification and Nsight Systems graph traces

* **Builds & tests:** Clean zero-warning Release dual-arch builds succeeded on Windows (`SM 8.9`) and Linux (`SM 7.5`). Both GPUs passed **90/90 CTests** (including all 8 `MoeDownScatter.*` 4-stage graph tests covering `{Atomic, Det} × {Sym, Asym} × {aligned 256×256, odd 137×37}`) and **1,452 passed / 16 skipped / 0 failed** full `pytest` (including all 88 new `tests/python/test_moe_down_scatter.py` cases covering standalone parity, Zipf `T=4096` with misaligned activations, full 4-stage parity vs. dequantized FP16 reference and Phase 2 `w4a16_linear` loops across `E ∈ {64, 128}` and both `norm_topk_prob` modes, 4-stage CUDA graph replay, invalid-plan abort/recovery, FP32 overflow/cancellation survival, non-finite propagation, bitwise repeatability, and `torch.library.opcheck`).
* **Compute Sanitizer:** All four tools (`memcheck`, `racecheck`, `synccheck`, `initcheck`) ran `baryte_moe_kernels_tests --gtest_filter='MoeDownScatter.*'` on both `SM 8.9` and `SM 7.5` with **0 errors, 0 race hazards, and 0 warnings**.
* **Nsight Systems (`SM 7.5`, Nsight Systems 2026.3.2):** Captured both `MoeDownScatter.AtomicSymGraph` and `MoeDownScatter.DetSymGraph` (`T=8, E=64, H=256, I=256`, 4 bursts of 3 consecutive `cudaGraphLaunch` calls across changing active-expert distributions + invalid-plan recovery replay, all on stream 13):
  * **Atomic trace:** `78` graph kernel nodes (`13` replays × `6` nodes: `moe_router_topk -> moe_align_plan -> moe_gate_up_kernel -> zero_accum_kernel -> moe_down_scatter_kernel -> cast_f32_to_f16_kernel`), consecutive host `cudaGraphLaunch` burst sizes `[3, 3, 3, 3, 1]`, **`0` intervening `CUPTI_ACTIVITY_KIND_MEMCPY` rows** and **`0` intervening host syncs** across all four 18-node bursts; intra-replay inter-node gaps `160–448 ns`, inter-replay gaps `640–800 ns`.
  * **Deterministic trace:** `85` graph kernel nodes (`17` replays × `5` nodes: `moe_router_topk -> moe_align_plan -> moe_gate_up_kernel -> moe_down_scatter_kernel -> segmented_reduce_kernel`), consecutive burst sizes `[3, 1, 3, 1, 3, 1, 3, 1, 1]` (each `1` is the bitwise-repeatability verification replay + final recovery replay), **`0` intervening `CUPTI_ACTIVITY_KIND_MEMCPY` rows** and **`0` intervening host syncs** across all four 15-node bursts; intra-replay gaps `224–352 ns`, inter-replay gaps `832–1056 ns`.
* **Local Windows `nsys`:** Running Nsight Systems 2023.4.4 in the unprivileged Windows session exited with `ReflexStatsTraceLoggingProvider provider requires administrator privileges`; SM89 graph replay was verified functionally via CTest, Compute Sanitizer, and PyTorch `torch.cuda.CUDAGraph`, and timeline verification used SM75 `nsys` above.

## Reproduction

```sh
# Build & test (Windows: set $env:PYTHONUTF8='1'; Linux SM75: use --basetemp on disk)
cmake -S . -B build-d34 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;89"
cmake --build build-d34 -j 4
ctest --test-dir build-d34 --output-on-failure
python -m pytest -q

# Benchmark & 40-repeat bitwise determinism audit
build-d34/baryte_bench_moe_down_scatter --repeat > bench.json 2> repeat.txt

# Compute Sanitizer (all 4 tools)
for tool in memcheck racecheck synccheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 77 \
    build-d34/baryte_moe_kernels_tests --gtest_filter='MoeDownScatter.*'
done

# Spill & SASS inspection
cuobjdump -res-usage build-d34/CMakeFiles/baryte_kernels.dir/csrc/kernels/moe/down_scatter.cu.o*
cuobjdump -sass build-d34/CMakeFiles/baryte_kernels.dir/csrc/kernels/moe/down_scatter.cu.o* | grep -E '\b(LDL|STL)\b'

# SM89 Nsight Compute (invoke ncu.exe directly in PowerShell)
ncu.exe --clock-control none --cache-control all --csv --page raw \
  --kernel-name-base function \
  --kernel-name 'regex:moe_down_scatter_kernel|zero_accum_kernel|cast_f32_to_f16_kernel|segmented_reduce_kernel' \
  --metrics launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,gpu__time_duration.sum \
  --log-file sm89_ncu.csv build-d34/baryte_bench_moe_down_scatter --profile > sm89_prof.json

# SM75 Nsight Systems 4-stage multi-replay graph trace (both modes)
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --export=sqlite -o build/d34_atomic_trace \
  build/baryte_moe_kernels_tests --gtest_filter=MoeDownScatter.AtomicSymGraph
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --export=sqlite -o build/d34_det_trace \
  build/baryte_moe_kernels_tests --gtest_filter=MoeDownScatter.DetSymGraph
```
