# D3.1 fused MoE router

## Contract and verification

`launch_moe_router_topk_f16` accepts contiguous FP16 activations [T,H] and router weights [E,H]. It produces FP32 probabilities [T,8], int32 IDs [T,8] and int32 counts [E]. T=1–8 captures as one kernel. Larger calls capture an asynchronous histogram memset and one kernel. The C++ test inspects the actual CUDA graph, launches it twice and checks the outputs. Empty input only resets the histogram. The standalone operator is available as `baryte_ops.moe_router_topk`. The Phase 2 runtime still uses the reference route until the rest of the GPU pipeline is available.

Each warp computes 16 expert projections with FP32 accumulation, rounds to FP16, and stages scores in shared memory. No [T,E] scores reach global memory. One warp per row performs FP32 softmax, selects the eight largest probabilities with lower expert ID winning ties, and optionally normalizes their mass. Selection after division preserves ties from underflow. NaN, +Inf or all −Inf scores give eight NaNs with IDs 0–7. Mixed finite and −Inf scores preserve masking. Warps increment a block histogram. One-block calls write all bins directly. Multi-block calls merge nonempty bins with integer atomics.

Run `python -m pytest tests/python/test_moe_router_topk.py` and `ctest --test-dir build -R MoeRouterTopkTest`. Both GPUs ran PyTorch 2.6.0+cu124. For H=2048, E in {64,128}, both normalization settings and **every T from 1 through 2048**, two suites require equality of all weights, IDs and histogram bins. Neither uses a numerical tolerance.

* Same-shape `F.linear` on dense random dyadic inputs has exactly representable partial sums. This isolates the router from changes in the cuBLAS reduction order.
* For dense Gaussian FP16 inputs, use a fixed `torch.bmm` of 32 batches of 64 rows and compare each prefix. Both suites disable reduced-precision FP16 reductions and use FP32 softmax, stable descending sort and optional top-eight normalization.

**Reference sensitivity.** Arbitrary eager `F.linear` dispatches can produce different FP16 logits. For the Gaussian fixture on SM75, a single 2048-row `F.linear` changed two of 16,384 selected slots at each expert count versus the fixed projection even with reduced-precision reductions disabled. At E=64 the maximum unnormalized probability difference was 0.000284. On Ada an exploratory sweep also found changes when varying T or enabling reduced-precision reductions. Exact parity refers to the specified reference geometry. It does not guarantee bitwise equality with every cuBLAS algorithm.

## Reproduction

Build Release with CUDA 12.4 and `BARYTE_BUILD_BENCHMARKS=ON`, then run `build/baryte_bench_moe_router` for JSON or add `--profile` for one fused sample per shape. The benchmark shuffles cases with a seeded generator, warms clocks with 1,500 streaming reads, and uses 30 warmups and 101 CUDA-event samples per case. A 64 MiB read evicts at least twice L2 before each timed sample. For E=64 normalization is off, for E=128 it is on. H=2048 throughout.

The baseline is cuBLAS FP16 linear, reference softmax/top-k and a separate histogram. Timings include any count reset required by each path. Latencies are **median / P95**. Speedup divides baseline median by fused median. Fused effective bandwidth uses useful bytes `2H(T+E) + 64T + 4E`. Actual DRAM traffic depends on cache reuse, repeated loads and atomics. TFLOPS count only `2TEH` useful projection operations.

## Vectorized router follow-up

Both models use H=2048. With 16-byte aligned inputs the kernel reads
eight FP16 values per thread per load. It prefetches 64-element K slices
in registers, stages them in shared memory with an XOR column swizzle and
loads MMA fragments via `ldmatrix`. Both targets use the same staging
strategy. SM75 uses two K=8 MMA instructions per K=16 step. SM89 uses one.
All paths preserve the ordered FP32 accumulation and round logits once.

* T=1 uses a dedicated Tensor Core GEMV path. A single block caches the
  activation vector once. Each warp streams 16 weight rows independently
  and broadcasts the input across the MMA columns. Only one column is
  stored. This still spends arithmetic on redundant columns.
* T=2–511 uses eight rows per block. At T=512 the tile grows to 16 rows,
  giving 32 blocks at T=512 even for E=128. At T=1024 it grows to 32 rows
  to reuse weights. Prefetch depth is three K slices for GEMV and the
  eight-row kernel, two otherwise.
* Other shapes and alignments retain the pair-load and scalar paths.
  T=1–8 always overwrites every histogram bin from one block, including
  zero bins. The empty and multi-block paths retain the asynchronous reset.

### Current measurements

The same benchmark and useful-byte convention above apply. Each latency
cell gives median/P95. The original fused kernel lost 8/10 comparisons on
Ada and 9/10 on Turing. In this sweep the vectorized path won 10/10 and
8/10 respectively. The two Turing losses were both single-token runs.
Short Turing runs varied across sweeps. Even with prefetching, one block
can only use one SM, and useful bandwidth at T=1 remains well below the
project's streaming target. These are standalone results.

#### RTX 4050 Laptop, SM89

Streaming read measured 161.82 GB/s against 192.024 GB/s peak.

| E | T | Baseline µs | Fused µs | Speedup | GB/s | % peak | % read | TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 17.41/20.48 | 11.26/12.29 | 1.55× | 23.66 | 12.3 | 14.6 | 0.023 |
| 64 | 8 | 26.62/28.67 | 12.29/13.31 | 2.17× | 24.06 | 12.5 | 14.9 | 0.171 |
| 64 | 64 | 23.55/24.58 | 14.34/15.36 | 1.64× | 36.87 | 19.2 | 22.8 | 1.170 |
| 64 | 512 | 45.06/47.10 | 25.60/26.62 | 1.76× | 93.45 | 48.7 | 57.8 | 5.243 |
| 64 | 2048 | 118.78/121.86 | 71.68/72.70 | 1.66× | 122.52 | 63.8 | 75.7 | 7.490 |
| 128 | 1 | 18.43/20.48 | 15.36/16.38 | 1.20× | 34.44 | 17.9 | 21.3 | 0.034 |
| 128 | 8 | 22.53/23.55 | 14.34/14.34 | 1.57× | 38.93 | 20.3 | 24.1 | 0.293 |
| 128 | 64 | 25.60/26.62 | 16.38/17.41 | 1.56× | 48.28 | 25.1 | 29.8 | 2.048 |
| 128 | 512 | 59.39/61.44 | 32.77/33.79 | 1.81× | 81.02 | 42.2 | 50.1 | 8.192 |
| 128 | 2048 | 186.43/190.46 | 101.38/103.42 | 1.84× | 89.22 | 46.5 | 55.1 | 10.592 |

#### RTX 2080 Ti, SM75

Streaming read measured 549.42 GB/s against 616 GB/s peak.

| E | T | Baseline µs | Fused µs | Speedup | GB/s | % peak | % read | TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 15.39/16.26 | 15.58/21.34 | 0.99× | 17.10 | 2.8 | 3.1 | 0.017 |
| 64 | 8 | 24.67/29.12 | 14.05/14.34 | 1.76× | 21.05 | 3.4 | 3.8 | 0.149 |
| 64 | 64 | 25.50/30.24 | 17.89/23.97 | 1.43× | 29.55 | 4.8 | 5.4 | 0.938 |
| 64 | 512 | 34.66/38.91 | 21.79/22.53 | 1.59× | 109.78 | 17.8 | 20.0 | 6.159 |
| 64 | 2048 | 54.05/55.04 | 37.44/42.88 | 1.44× | 234.56 | 38.1 | 42.7 | 14.340 |
| 128 | 1 | 16.48/17.47 | 20.48/22.53 | 0.80× | 25.83 | 4.2 | 4.7 | 0.026 |
| 128 | 8 | 25.98/30.56 | 18.69/19.74 | 1.39× | 29.86 | 4.8 | 5.4 | 0.224 |
| 128 | 64 | 24.99/30.72 | 19.81/20.48 | 1.26× | 39.94 | 6.5 | 7.3 | 1.694 |
| 128 | 512 | 32.77/33.18 | 24.58/24.80 | 1.33× | 108.02 | 17.5 | 19.7 | 10.923 |
| 128 | 2048 | 96.29/97.34 | 45.47/50.75 | 2.12× | 198.90 | 32.3 | 36.2 | 23.613 |

### Tuning and counters

Selected Ada trials, median/P95 µs. These are separate runs with different
clock and scheduling conditions. The benchmark retains the final kernel
and reference. The original is available at `6cfe4bf`.

| Version | Change | T=1 E=64 | T=8 E=128 | T=512 E=128 | T=2048 E=128 |
|---|---|---:|---:|---:|---:|
| v6 | Original, fresh run | 21.50/22.53 | 29.70/30.72 | 65.54/333.82 | 223.23/499.71 |
| v7 | Vector staging, eight or sixteen rows, direct single-block counts | 10.24/11.26 | 13.31/14.34 | 29.70/30.72 | 95.23/96.26 |
| v8 | Eight experts per GEMV warp, deeper prefetch, 32-row prefill | 9.22/10.24 | 14.34/15.36 | 31.74/33.79 | 104.45/107.52 |
| v9 | Shared GEMV/GEMM loop, rejected due to 160–240 B/thread of stack in GEMM | 11.26/11.26 | 32.77/32.77 | 65.54/67.52 | 138.27/142.34 |
| v10 | Separate loops, 16 experts per GEMV warp, tuned depth | 11.26/12.29 | 14.34/14.34 | 32.77/33.79 | 101.38/103.42 |

The local dual-architecture binary reports zero stack and local bytes
for all variants. Register pairs below are SM75/SM89 from `cuobjdump`.
Shared memory is bytes per block. Other columns are SM89 measurements
from Nsight Compute 2024.1.1 with `--profile` and a filter on
`moe_router_topk`. Conflict counts are shared loads/stores per launch.

| E | T | Regs | Shared B | Occupancy | Long scoreboard | Barrier | Conflicts |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 90/76 | 12816 | 8.31% | 29.46% | 10.84% | 0/0 |
| 64 | 8 | 114/113 | 11648 | 8.31% | 19.57% | 14.71% | 0/0 |
| 64 | 64 | 114/113 | 11648 | 8.31% | 20.09% | 14.72% | 0/0 |
| 64 | 512 | 96/96 | 14848 | 13.32% | 17.78% | 12.50% | 0/0 |
| 64 | 2048 | 126/124 | 21248 | 24.93% | 7.95% | 13.28% | 137/5901 |
| 128 | 1 | 90/92 | 21520 | 16.63% | 36.52% | 12.84% | 0/0 |
| 128 | 8 | 114/113 | 22144 | 16.64% | 9.27% | 16.89% | 0/0 |
| 128 | 64 | 114/113 | 22144 | 16.63% | 7.28% | 17.51% | 0/0 |
| 128 | 512 | 96/96 | 27392 | 26.91% | 11.86% | 17.36% | 0/0 |
| 128 | 2048 | 100/96 | 37888 | 29.29% | 2.22% | 12.55% | 427/32773 |

Ada long-scoreboard stalls fell from 63–84% to 2–37%, at the cost of
more registers, barriers and shared-memory conflicts at T=2048.
On SM75, all ten packed `--profile` cases ran and the Linux binary's
static resource counts matched the table. The repaired `ncu` launcher
reached the driver, which denied counter access (`ERR_NVGPUCTRPERM`).
SM75 occupancy, stalls and bank conflicts are not measured. See
[SM75 hardware counters](moe_align_plan.md#sm75-hardware-counters)
for why they are out of scope.

On SM75, Nsight Systems 2026.3.2 confirmed 12 single-block replays with
one kernel each and four multi-block replays with a reset and a kernel.
Each pair of launches ran without intervening host synchronization.
The graph tests poison the counts before capture. The Python tests change
the winning set on replay, exercise an eighth-place tie and FP16 overflow,
and check recovery against PyTorch.

## Original measurements at 816b5cd

### RTX 4050 Laptop, SM 8.9

Measured streaming read **161.82 GB/s** from the 64 MiB flush kernel. Peak **192.024 GB/s**.

| E | T | Baseline µs | Fused µs | Speedup | GB/s | % peak | % read | TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 17.41 / 18.43 | 21.50 / 23.55 | 0.81× | 12.40 | 6.5 | 7.7 | 0.012 |
| 64 | 8 | 26.62 / 27.65 | 25.60 / 26.62 | 1.04× | 11.55 | 6.0 | 7.1 | 0.082 |
| 64 | 64 | 24.58 / 25.60 | 26.62 / 27.65 | 0.92× | 19.86 | 10.3 | 12.3 | 0.630 |
| 64 | 512 | 45.06 / 46.08 | 58.37 / 60.42 | 0.77× | 40.99 | 21.3 | 25.3 | 2.300 |
| 64 | 2048 | 118.78 / 120.83 | 158.72 / 161.79 | 0.75× | 55.33 | 28.8 | 34.2 | 3.383 |
| 128 | 1 | 20.48 / 21.50 | 24.58 / 25.60 | 0.83× | 21.52 | 11.2 | 13.3 | 0.021 |
| 128 | 8 | 22.53 / 22.59 | 29.70 / 30.72 | 0.76× | 18.79 | 9.8 | 11.6 | 0.141 |
| 128 | 64 | 25.60 / 26.62 | 30.72 / 30.72 | 0.83× | 25.75 | 13.4 | 15.9 | 1.092 |
| 128 | 512 | 63.49 / 67.58 | 67.58 / 69.63 | 0.94× | 39.28 | 20.5 | 24.3 | 3.972 |
| 128 | 2048 | 219.14 / 221.18 | 183.30 / 190.46 | 1.20× | 49.34 | 25.7 | 30.5 | 5.858 |

### RTX 2080 Ti, SM 7.5

Measured streaming read **566.03 GB/s** from the 64 MiB flush kernel. Peak **616 GB/s**.

| E | T | Baseline µs | Fused µs | Speedup | GB/s | % peak | % read | TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 15.26 / 16.22 | 19.49 / 20.45 | 0.78× | 13.68 | 2.2 | 2.4 | 0.013 |
| 64 | 8 | 17.95 / 18.43 | 24.48 / 24.70 | 0.73× | 12.08 | 2.0 | 2.1 | 0.086 |
| 64 | 64 | 24.80 / 29.44 | 24.58 / 25.63 | 1.01× | 21.51 | 3.5 | 3.8 | 0.683 |
| 64 | 512 | 28.74 / 29.82 | 33.22 / 34.43 | 0.87× | 72.02 | 11.7 | 12.7 | 4.041 |
| 64 | 2048 | 54.14 / 55.30 | 80.26 / 81.38 | 0.67× | 109.43 | 17.8 | 19.3 | 6.689 |
| 128 | 1 | 16.64 / 17.66 | 25.63 / 26.56 | 0.65× | 20.64 | 3.4 | 3.6 | 0.020 |
| 128 | 8 | 25.82 / 30.50 | 33.89 / 34.82 | 0.76× | 16.47 | 2.7 | 2.9 | 0.124 |
| 128 | 64 | 20.29 / 20.48 | 34.46 / 34.82 | 0.59× | 22.95 | 3.7 | 4.1 | 0.974 |
| 128 | 512 | 32.51 / 32.90 | 70.56 / 71.68 | 0.46× | 37.62 | 6.1 | 6.6 | 3.804 |
| 128 | 2048 | 96.26 / 97.34 | 116.22 / 116.74 | 0.83× | 77.82 | 12.6 | 13.7 | 9.239 |

The reference wins 8/10 shapes on Ada and 9/10 on Turing. At T=1 the fused projection has just one CTA and computes eight columns even for a single token. At T=512, E=128 the larger tile launches only 16 blocks on 68 SMs on Turing. The small Turing win at T=64, E=64 is within 1% and should be treated as a tie. No end-to-end speedup is implied.

### Original Ada optimization ladder

Separate tuning runs, median / P95 µs. The final sweep uses the longer streaming warmup above. Earlier runs used 200 streaming reads and the same timed sample count. Treat small differences across runs with caution.

| Version | Change | T=1, E=64 | T=2048, E=128 |
|---|---|---:|---:|
| v0 | cuBLAS + reference + histogram | 17.41 / 18.43 | 219.14 / 221.18 |
| v1 | Fused, scalar half loads from an offset input, 8 rows | 51.20 / 53.25 | 737.28 / 1110.02 |
| v2 | Aligned pair loads, 4-way K unroll, 8 rows | 36.86 / 37.89 | 320.51 / 342.02 |
| v3 | 16-way unroll trial, rejected | 39.94 / 40.96 | 352.26 / 356.35 |
| v4 | H=2048 specialization, Ada integer warp max, 8-way unroll | 23.55 / 24.58 | 320.51 / 330.75 |
| v5 | Reuse W across 16 rows for T≥512, 4-way unroll | 23.55 / 24.58 | 237.57 / 238.59 |
| v6 | Keep 16 rows at E=64 and use 32 at E=128 for large prefills | 21.50 / 23.55 | 183.30 / 190.46 |

The original microbenchmark retained v0, the unaligned fallback and the v6 packed path. The fallback also handles odd hidden sizes. Intermediate tuning variants are historical measurements.

### Original profiler checks

Nsight Compute 2024.1.1 on Ada, filtered to `moe_router_topk` with the benchmark's `--profile` option. All ten profiles reported **zero shared load and store bank conflicts**. Long scoreboard was the leading measured stall, consistent with waiting for global loads. Occupancy is active warps as a percentage of peak on active SMs. The single-CTA cases leave most SMs idle.

| E | T | Registers/thread | Achieved occupancy | Long scoreboard | Wait | Barrier |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 38 | 8.32% | 78.57% | 8.81% | 4.53% |
| 64 | 8 | 38 | 8.32% | 72.80% | 13.03% | 0.59% |
| 64 | 64 | 38 | 8.32% | 73.01% | 12.93% | 0.33% |
| 64 | 512 | 42 | 13.61% | 80.03% | 8.55% | 0.15% |
| 64 | 2048 | 42 | 52.13% | 81.45% | 3.17% | 0.23% |
| 128 | 1 | 42 | 16.64% | 79.78% | 7.24% | 5.65% |
| 128 | 8 | 42 | 16.65% | 84.02% | 7.09% | 0.35% |
| 128 | 64 | 42 | 16.65% | 83.66% | 7.02% | 0.50% |
| 128 | 512 | 72 | 16.66% | 69.52% | 9.40% | 0.27% |
| 128 | 2048 | 72 | 46.88% | 63.41% | 3.86% | 3.51% |

`cuobjdump` on the local dual-architecture object shows HMMA.1688.F32 on SM75 and HMMA.16816.F32 on SM89, with zero stack and local bytes for all specializations. Packed SM75 variants use 65 registers/thread except the 32-row prefill at 70. Turing hardware counter data was not collected.

Nsight Systems 2023.4.4 with `--trace=cuda --cuda-graph-trace=node` on the C++ graph test (T=19, H=16, E=128) showed two replays on the same stream, each a reset followed by one kernel. There was no intervening memcpy or host synchronization. CPU graph launch API durations were 58.18 and 8.25 µs, with GPU kernel durations 4.07 and 3.55 µs. These two traced launches check ordering only. The test uploads, downloads and synchronizes outside the replays.
