# D3.2 GPU MoE alignment and tile planning

`launch_moe_align_plan` takes D3.1's contiguous int32 expert IDs [T,8] and
histogram [E] on the caller's stream, with E equal to 64 or 128. The C++
caller supplies four disjoint device outputs. The standalone
`baryte_ops.moe_align_plan(ids, counts)` allocates them from shapes alone.

| Output | int32 layout | Interpretation |
|---|---|---|
| `expert_offsets` | [E+1] | Expert e owns the half-open interval from offset e to offset e+1. The last offset is 8T. |
| `gather_indices` | [8T] | Stable permutation of flattened assignments. For value a, read activation row `a // 8` and routing weight `weights[a // 8, a % 8]`. |
| `queue` | [capacity,3] | Each `TileDesc` contains expert ID, absolute start in the gather array and live row count. |
| `total_tiles` | scalar | Number of live descriptors. A negative value signals invalid device inputs. |

## Queue contract

Each descriptor covers up to 16 consecutive rows of one expert. The same M
partition can serve different projection widths. A consumer can map work
index `i` to descriptor `i / n_tiles` and column tile `i % n_tiles` for its
own number of column tiles. The queue contains each assignment exactly once.
It leaves tails unpadded, including lengths 5 through 7.

For a fixed projection width and reduction dimension, live row count is the
LPT cost estimate. Larger tiles come first. Equal lengths use ascending
expert ID and then ascending gather start. Actual costs depend on the
consumer's GEMV and GEMM implementations.

Keep the 16-row logical partition and the 12-byte, three-int32 descriptor.
A consumer can evaluate grouping consecutive full tiles of the same expert
for prefill, provided each tile is claimed exactly once. A 16-byte descriptor
would require a different tensor stride and one third more queue storage.
Any such change should be justified by consumer measurements, including
the GEMV/GEMM crossover for tails of five through seven rows.

Let A = 8T. The first tile per active expert needs one assignment, and
each additional tile needs 16 more. The exact worst-case capacity is
`min(A, floor((A + 15E) / 16))`. Use `moe_tile_capacity(T, E)` to allocate
it before capture. At T=4096 and E=128 the four outputs take 157,608 bytes
in total. The planner never reads or copies the hidden states.

All outputs are overwritten on each replay, including zeros after the live
queue. T=0 gives zero offsets and zero tiles. Out-of-range IDs or a
histogram inconsistent with the IDs give a tile count of −1, zero offsets,
an empty queue cleared to zero and gather indices of −1. Check the signed
count on device before consuming a plan.

## Implementation

One thread block handles the entire plan. Each warp counts a contiguous
run of assignments in its own shared histogram. The kernel checks these
counts against the router before computing prefix sums. A scan across
experts gives both assignment starts and full-tile boundaries. A scan
across warps within each expert gives disjoint scatter ranges. Matching
lanes advance one cursor per expert in input order, preserving routing
slots even for repeated IDs.

Full tiles use a parallel upper-bound search over the cumulative number of
full tiles. This distributes even the single-expert case across the block.
Each expert has at most one partial tile. Warp ballots record which tails
reach each length, so a tail's rank counts longer tails plus equal tails
with smaller IDs. All scratch storage is local to the block. The single
block limits prefill parallelism to one SM. Runtime integration and
end-to-end performance measurements remain separate.

## Verification

Run `ctest --test-dir build -R MoeAlignPlanTest --output-on-failure` and
`python -m pytest -q tests/python/test_moe_align_plan.py` with a Release build.
The CPU oracle uses a stable sort of all assignments and an independent
enumeration and lexicographic sort of the tiles. Seeded fuzzing covers
every T from 1 through 4096 at each E. Additional fixtures cover T=0,
all tail lengths, Zipf skew, maximum queue capacity and complete collapse.
Collapse uses synthetic IDs because D3.1 selects eight distinct experts.

The C++ capture test inspects the graph node type and count. At T=272,
E=128, it alternates between balanced and collapsed routing on device,
producing 256, 136 and 256 live tiles. Device-to-device copies outside the
graph replace the input and save each output. The host reads back the
snapshots together after the last replay. Python tests also capture D3.1
and D3.2 together and change the winning experts between replays. The
invalid-input tests include T=0 with a nonzero count and a transfer
between expert 32 and the last expert that preserves the histogram sum.
Each failure must clear the plan, and the next valid replay must recover.

### Hardware results

With CUDA 12.4 and PyTorch 2.6.0+cu124, the RTX 4050 Laptop (SM89) and
RTX 2080 Ti (SM75) each passed both planner GTests and all 42 planner
pytest cases. Compute Sanitizer 2024.1.1 reported zero errors or hazards
on the C++ replay test under memcheck, racecheck, synccheck and initcheck
on each GPU.

On SM75, Nsight Systems 2026.3.2 showed three launches of the same
`moe_align_plan` graph node on stream 13. The only copies between launches
were device-to-device. The trace showed one stream synchronization before
capture and one after the final readback. Reproduce from the repository
root with the following command.

```sh
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --export=sqlite -o build/replay build/baryte_moe_kernels_tests \
  --gtest_filter=MoeAlignPlanTest.SingleKernelReplaysChangingRoutesWithoutHostRoundTrip
```

On SM89, Nsight Systems 2023.4.4 required an elevated PowerShell session
for the Windows Reflex provider. The capture succeeded with the same
options and the Windows test executable. All three launches used the
same planner node on stream 13, with a single 512-thread block per launch.
The six asynchronous device-to-device copies staged inputs and saved
snapshots. The only device-to-host copy followed the final snapshot.
The stream synchronized before capture and after readback. A context
synchronization also occurred during teardown.

| Trace | Three graph launch API durations (µs) | Three GPU kernel durations (µs) |
|---|---|---|
| SM75 | 14.16, 3.32, 2.42 | 7.10, 5.02, 6.62 |
| SM89 | 345.50, 12.53, 16.12 | 7.46, 4.80, 6.85 |

Neither trace contains a host synchronization or a readback between
replays. On Windows there was a 344 µs gap between the first kernel
ending and its snapshot copy starting. No intervening CUDA synchronization
call appears in that interval. These traces verify ordering only.

## Standalone benchmark

Build with `BARYTE_BUILD_BENCHMARKS=ON` and run from the repository root.

```sh
cmake --build build --target baryte_bench_moe_align_plan
build/baryte_bench_moe_align_plan
build/baryte_bench_moe_align_plan --graph
ncu --csv --page raw --kernel-name-base function --kernel-name moe_align_plan \
  --metrics launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct \
  build/baryte_bench_moe_align_plan --profile
```

The sweep shuffles 28 cases with a fixed seed. It compares independent
Zipf draws (exponent 1.25, repeated IDs allowed) with all assignments
going to the last expert. Input generation, allocation, capture, graph
instantiation and a check of the final live tile count are outside the
timed interval. The benchmark warms clocks with 1,500 streaming reads,
then takes 30 warmups and 101 CUDA-event samples per case. Each sample
starts after a 64 MiB read, exceeding twice the L2 capacity on both GPUs.
`--profile` emits one direct launch per case for hardware counters.

Latency cells below give median/P95 in µs. The default times one direct
launch. `--graph` captures 20 sequential planner calls with the same
addresses in one graph. Its JSON reports the whole replay in ms. The
graph columns divide both percentiles by 20. Later nodes may reuse hot
data, and all nodes share one launch. Those figures measure amortized
cost, so they should not be used as standalone cold latency.

GB/s and the two percentages use direct Zipf medians. Logical bytes are
`4 * (16T + 2E + 2 + 3 * capacity)`, counting each input and output once
including the cleared tail. Actual traffic depends on cache hits and the
second ID pass. The planner uses integer operations only, hence zero
floating-point TFLOPS. The single block limits bandwidth even at T=4096.

### RTX 4050 Laptop, SM89

Measured streaming read was 183.70 GB/s, against 192.024 GB/s peak.

| E | T | Zipf | Collapse | Graph Zipf | Graph collapse | GB/s | % peak | % read |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 5.12/5.12 | 5.12/6.14 | 1.79/1.84 | 1.74/1.79 | 0.13 | 0.07 | 0.07 |
| 64 | 8 | 5.12/5.12 | 5.12/5.12 | 1.84/1.84 | 1.74/1.79 | 0.35 | 0.18 | 0.19 |
| 64 | 64 | 6.14/7.17 | 6.14/6.18 | 2.87/2.92 | 2.66/2.71 | 0.93 | 0.48 | 0.51 |
| 64 | 65 | 5.12/6.14 | 5.12/6.14 | 2.36/2.41 | 2.25/2.36 | 1.13 | 0.59 | 0.61 |
| 64 | 512 | 9.18/9.22 | 8.19/8.19 | 4.71/4.76 | 3.94/3.99 | 4.04 | 2.10 | 2.20 |
| 64 | 2048 | 23.55/24.58 | 20.48/21.50 | 15.97/16.03 | 13.11/13.21 | 6.14 | 3.20 | 3.34 |
| 64 | 4096 | 41.98/43.01 | 35.84/36.86 | 29.85/29.95 | 24.01/24.06 | 6.86 | 3.57 | 3.73 |
| 128 | 1 | 5.12/5.12 | 5.12/5.12 | 1.84/1.89 | 1.79/1.89 | 0.23 | 0.12 | 0.13 |
| 128 | 8 | 5.12/5.12 | 5.12/5.12 | 1.89/1.95 | 1.79/1.84 | 0.45 | 0.24 | 0.25 |
| 128 | 64 | 6.14/7.17 | 6.14/6.14 | 3.02/3.02 | 2.66/2.76 | 1.13 | 0.59 | 0.62 |
| 128 | 65 | 6.14/6.14 | 5.18/6.14 | 2.66/2.71 | 2.36/2.56 | 1.14 | 0.59 | 0.62 |
| 128 | 512 | 9.22/9.22 | 8.19/8.22 | 5.02/5.07 | 4.04/4.10 | 4.16 | 2.16 | 2.26 |
| 128 | 2048 | 23.55/24.58 | 20.48/21.50 | 16.28/16.33 | 13.21/13.21 | 6.19 | 3.22 | 3.37 |
| 128 | 4096 | 43.01/43.01 | 35.84/36.86 | 30.57/30.62 | 24.12/24.12 | 6.72 | 3.50 | 3.66 |

### RTX 2080 Ti, SM75

Measured streaming read was 565.12 GB/s, against 616 GB/s peak.

| E | T | Zipf | Collapse | Graph Zipf | Graph collapse | GB/s | % peak | % read |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 4.58/5.57 | 4.74/12.29 | 2.04/2.05 | 1.86/1.92 | 0.15 | 0.02 | 0.03 |
| 64 | 8 | 4.61/5.60 | 4.42/5.41 | 2.08/2.12 | 1.88/1.92 | 0.39 | 0.06 | 0.07 |
| 64 | 64 | 6.24/7.17 | 6.08/6.14 | 3.34/3.38 | 3.14/3.17 | 0.92 | 0.15 | 0.16 |
| 64 | 65 | 5.63/6.14 | 5.57/6.14 | 2.87/2.88 | 2.68/2.74 | 1.03 | 0.17 | 0.18 |
| 64 | 512 | 10.05/10.24 | 12.13/16.38 | 5.75/5.80 | 5.49/5.53 | 3.69 | 0.60 | 0.65 |
| 64 | 2048 | 26.56/26.62 | 24.19/24.58 | 20.11/20.18 | 19.65/19.67 | 5.44 | 0.88 | 0.96 |
| 64 | 4096 | 47.33/48.48 | 43.01/44.06 | 37.11/37.24 | 36.45/36.52 | 6.08 | 0.99 | 1.08 |
| 128 | 1 | 8.38/10.24 | 4.61/5.57 | 1.99/2.04 | 1.99/2.03 | 0.14 | 0.02 | 0.03 |
| 128 | 8 | 4.77/5.66 | 4.58/5.57 | 2.25/2.26 | 2.08/2.13 | 0.48 | 0.08 | 0.09 |
| 128 | 64 | 9.57/13.34 | 8.83/12.29 | 3.43/3.70 | 3.00/3.05 | 0.73 | 0.12 | 0.13 |
| 128 | 65 | 5.70/6.14 | 5.57/6.14 | 3.01/3.07 | 2.96/2.97 | 1.23 | 0.20 | 0.22 |
| 128 | 512 | 10.02/10.24 | 8.86/9.82 | 6.43/6.45 | 5.89/5.94 | 3.83 | 0.62 | 0.68 |
| 128 | 2048 | 26.72/27.97 | 26.21/26.62 | 20.58/20.68 | 19.71/19.76 | 5.46 | 0.89 | 0.97 |
| 128 | 4096 | 54.85/56.99 | 42.88/43.17 | 38.18/38.30 | 36.66/36.72 | 5.27 | 0.86 | 0.93 |

### Resource use and limits

`cuobjdump --dump-resource-usage` on the dual-architecture Release
executable showed zero stack and local bytes for all eight variants.
Occupancy is the achieved fraction of peak warps on the **active SM**
across the SM89 Nsight Compute 2024.1.1 sweep. On SM75, `cuobjdump` on
the Linux Release binary confirmed the same register and shared memory
counts as the SM75 cubin in the dual-architecture build. Achieved
occupancy on SM75 is not measured; see
[SM75 hardware counters](#sm75-hardware-counters).

| E | T | Threads | SM75 regs/thread | SM89 regs/thread | Shared B | SM89 occupancy |
|---:|---|---:|---:|---:|---:|---:|
| 64 | 1–64 | 128 | 34 | 34 | 1688 | 7.71–8.13% |
| 128 | 1–64 | 128 | 33 | 33 | 3376 | 7.74–8.13% |
| 64 | 65–4096 | 512 | 56 | 40 | 4760 | 30.93–33.16% |
| 128 | 65–4096 | 512 | 55 | 40 | 9520 | 31.79–33.20% |

The switch to 512 threads explains the step at T=65. At T=4096, E=128,
SM89 Zipf routing had 964 shared load and 960 store bank conflicts with
53.28% long-scoreboard stalls. Collapse had zero conflicts and 59.86%
long-scoreboard stalls. Zipf was slower than collapse at this size on
both GPUs. At T=512, E=64 the direct SM75 collapse case was slower
than Zipf, with a P95 of 16.38 µs. No end-to-end speedup is inferred.

### SM75 hardware counters

The Linux CUDA 12.4 environment installed Nsight Compute under
`nsight-compute/2024.1.1`. Its `bin/ncu` launcher looks for
`nsight-compute-2024.1.1` at the environment root. A relative symlink
from that name to the installed directory restored `ncu --version`.

Both standalone `--profile` sweeps completed on the RTX 2080 Ti. With
`ncu`, driver 595.91.07 returned `ERR_NVGPUCTRPERM` for both kernels
and collected zero samples. The host reports `RmProfilingAdminOnly: 1`
in `/proc/driver/nvidia/params`, which limits
[GPU performance counters](https://developer.nvidia.com/ERR_NVGPUCTRPERM)
to administrators. This restriction did not affect CUDA event timing or
the Nsight Systems replay trace.

This project has no administrator access to that shared host, so SM75
hardware counters are out of scope. SM75 results rely on CUDA event
timing and effective bandwidth, Nsight Systems traces, SASS and static
resource counts, and explicitly labeled theoretical occupancy. Achieved
occupancy, warp stalls, bank conflicts and DRAM traffic on SM75 are not
measured and are not inferred from SM89.
