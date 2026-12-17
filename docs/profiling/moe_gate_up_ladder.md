# D3.3 · Persistent W4A16 Gate + Up and SwiGLU

**GEMV through four rows, Tensor Cores from five.** In the 24 uniform-tail
comparisons, the GEMM-only path won every median against an exact-length
GEMV path. The descriptor stays at 16 rows and 12 bytes.

On the RTX 4050 Laptop, v4 took 115.7 µs for one OLMoE token and 89.1 µs
for Qwen3. The RTX 2080 Ti took 38.9 and 32.1 µs. Relative to the naive
loop the six v4 medians improved by 1.12–1.92× on Ada and 1.72–4.49× on
Turing. Grouping produced most of the decode improvement. LPT and fusion
did not win uniformly.

## Dispatch and layout

The standalone Layer 1 API is `launch_moe_w4a16_gate_up_swiglu(args, stream)`.
The corresponding `baryte_ops.moe_w4a16_gate_up_swiglu` call takes the input,
packed weights, scales, optional zeros, the last three outputs of
`moe_align_plan` and the logical intermediate width I. It produces contiguous
FP16 `[8*T, I]`. The runtime and down projection are separate work.

A 128-thread CTA owns one descriptor and 32 output columns. Four CTAs per
SM launch regardless of the route histogram. Each reads the GPU live count,
then takes grid-stride tickets through `live * ceil(I/32)` work items. The
high half of a reciprocal multiply plus one correction gives the descriptor
and column tile. This needs no mutable cursor, reset, staging allocation or
host count. A nonpositive or over-capacity count stops the CTA before queue
access. A failed plan leaves output untouched, so consumers must honor the
same count. The Python allocation is uninitialized in that case.

For row r in a descriptor, the source is
`x[gather[gather_begin + r] >> 3]` and the destination row is
`gather_begin + r`. Empty experts have no work. Inactive fragment rows
reuse a valid input and never store. The four warps split each 128-element
quantization group into pairs of 16-wide stripes, 64 elements apart.
Each v1 packed word yields one gate/up pair for the same intermediate
column. The final partial block of eight requires independent gate and up
padding. Misaligned activations or H outside a multiple of 128 use guarded
scalar loads. The canonical packed weights and scales require 16-byte
alignment.

* **Rows 1–4** use independent FP32 GEMV loops for 1, 2 or 4 rows, with
  lane shuffles and a fixed four-warp sum. Three rows use the four-row
  loop with a masked store.
* **Rows 5–16** use a register-prefetched Tensor Core loop. The next group's
  activations, packed weights, scales and optional zeros overlap current
  computation. A 16 KiB shared union holds the XOR-swizzled input and then
  the warp partials. Each row pair of gate/up accumulators stays in FP32
  through the ordered reduction and SwiGLU. Only final results round to FP16.
  Prefetching the next weight group in GEMV as well cost 8 bytes of stack in
  the SM75 asymmetric path. That experiment was rejected.

## Ablations and timing method

| Version | Work performed |
|---|---|
| v0 | Host loop over nonempty experts, one GEMM launch per expert, then one global FP32-pair SwiGLU pass. The synthetic histogram and expert offsets are given to the loop for free. |
| v1 | One grouped GEMM over expert-order descriptors, then the same SwiGLU pass. |
| v2 | Same kernel with D3.2's longest-first queue. |
| v3 | Longest-first queue with GEMV for small tiles, then the same SwiGLU pass. |
| v4 | Production dispatch, with SwiGLU in registers and no intermediate global pairs. |

All stages include the indirect gather. The loop baseline uses the same
projection math and grid as v1 to isolate grouping. Queue construction,
allocation, initialization and checking each variant against v4 are outside
the events. v0–v3 include the activation launch. These are synthetic D3.3
measurements. They exclude router, planner and down projection time.

| E | Shape | H | I | Format |
|---:|---|---:|---:|---|
| 64 | OLMoE | 2048 | 1024 | SYM |
| 128 | Qwen3 MoE | 2048 | 768 | ASYM |

T=1 uses eight distinct experts. Larger batches use independent Zipf draws
with exponent 1.25 and repeated IDs allowed. Active counts distinct experts
and live counts unpadded descriptors. Ties retain expert order. Inputs,
weights and routes are seeded independently of sweep order.

Each sweep starts with 1,500 streaming reads and 101 control samples. Cases
are shuffled with seed 3305. Each has 12 warmups and 51 CUDA-event samples,
each following a 64 MiB read-only L2 flush (24 MiB L2 on Ada, 5.5 MiB on
Turing). Laptop clocks can change within a sweep. Small differences, including
v1 versus v2 at T=1 with identical queues, indicate timing variation.

GB/s is effective compulsory payload per median second. Count each active
expert's packed weights and metadata once, plus x, output, gather, live queue
and count. For SYM and ASYM, bytes per active expert are respectively
`H * I * 132/128` and `H * I * 133/128`. The common numerator excludes
repeated reads and temporary pairs. At T=512 a hot expert can have many
descriptors, so this metric can substantially understate physical traffic.
Peak and read percentages use 192.024 / 616 GB/s device peaks and the
respective streaming controls. Useful projection work is `4 * 8T * H * I`
FLOPs, excluding inactive rows, unpacking and the nonlinearity.

### SM89 ladder

The read control delivered 185.75 GB/s at 361.28 / 385.02 µs median / P95.

| E | T | Active / live | Stage | Median µs | P95 µs | GB/s | Peak % | Read % | TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 8 / 8 | v0 | 155.6 | 157.7 | 111.3 | 58.0 | 59.9 | 0.431 |
| 64 | 1 | 8 / 8 | v1 | 120.8 | 121.9 | 143.4 | 74.7 | 77.2 | 0.555 |
| 64 | 1 | 8 / 8 | v2 | 148.5 | 159.2 | 116.7 | 60.8 | 62.8 | 0.452 |
| 64 | 1 | 8 / 8 | v3 | 117.8 | 126.0 | 147.1 | 76.6 | 79.2 | 0.570 |
| 64 | 1 | 8 / 8 | v4 | 115.7 | 134.1 | 149.7 | 78.0 | 80.6 | 0.580 |
| 64 | 64 | 56 / 75 | v0 | 1199.1 | 1593.9 | 102.1 | 53.2 | 55.0 | 3.582 |
| 64 | 64 | 56 / 75 | v1 | 896.0 | 1079.3 | 136.6 | 71.2 | 73.6 | 4.793 |
| 64 | 64 | 56 / 75 | v2 | 945.2 | 1508.4 | 129.5 | 67.5 | 69.7 | 4.544 |
| 64 | 64 | 56 / 75 | v3 | 907.3 | 1258.5 | 134.9 | 70.3 | 72.6 | 4.734 |
| 64 | 64 | 56 / 75 | v4 | 907.3 | 1336.8 | 134.9 | 70.3 | 72.6 | 4.734 |
| 64 | 512 | 64 / 286 | v0 | 3185.7 | 3728.9 | 46.7 | 24.3 | 25.2 | 10.786 |
| 64 | 512 | 64 / 286 | v1 | 3062.8 | 4017.7 | 48.6 | 25.3 | 26.2 | 11.218 |
| 64 | 512 | 64 / 286 | v2 | 3292.2 | 3951.1 | 45.2 | 23.6 | 24.4 | 10.437 |
| 64 | 512 | 64 / 286 | v3 | 3026.9 | 3969.0 | 49.2 | 25.6 | 26.5 | 11.351 |
| 64 | 512 | 64 / 286 | v4 | 2855.9 | 3114.0 | 52.1 | 27.2 | 28.1 | 12.031 |
| 128 | 1 | 8 / 8 | v0 | 162.8 | 190.5 | 80.4 | 41.9 | 43.3 | 0.309 |
| 128 | 1 | 8 / 8 | v1 | 92.2 | 102.4 | 142.0 | 74.0 | 76.5 | 0.546 |
| 128 | 1 | 8 / 8 | v2 | 88.1 | 93.2 | 148.5 | 77.4 | 80.0 | 0.571 |
| 128 | 1 | 8 / 8 | v3 | 89.1 | 97.3 | 146.9 | 76.5 | 79.1 | 0.565 |
| 128 | 1 | 8 / 8 | v4 | 89.1 | 91.1 | 146.9 | 76.5 | 79.1 | 0.565 |
| 128 | 64 | 80 / 96 | v0 | 1674.2 | 2113.0 | 78.7 | 41.0 | 42.4 | 1.924 |
| 128 | 64 | 80 / 96 | v1 | 931.8 | 1314.8 | 141.4 | 73.7 | 76.1 | 3.457 |
| 128 | 64 | 80 / 96 | v2 | 953.3 | 1545.2 | 138.2 | 72.0 | 74.4 | 3.379 |
| 128 | 64 | 80 / 96 | v3 | 923.6 | 1253.9 | 142.7 | 74.3 | 76.8 | 3.488 |
| 128 | 64 | 80 / 96 | v4 | 870.4 | 1480.2 | 151.4 | 78.9 | 81.5 | 3.701 |
| 128 | 512 | 126 / 332 | v0 | 3872.8 | 4990.0 | 55.3 | 28.8 | 29.8 | 6.654 |
| 128 | 512 | 126 / 332 | v1 | 2829.3 | 3296.3 | 75.8 | 39.5 | 40.8 | 9.108 |
| 128 | 512 | 126 / 332 | v2 | 3217.4 | 4202.0 | 66.6 | 34.7 | 35.9 | 8.009 |
| 128 | 512 | 126 / 332 | v3 | 3087.4 | 4007.4 | 69.4 | 36.2 | 37.4 | 8.347 |
| 128 | 512 | 126 / 332 | v4 | 3237.9 | 4071.9 | 66.2 | 34.5 | 35.6 | 7.959 |

### SM75 ladder

The read control delivered 566.03 GB/s at 118.56 / 118.78 µs median / P95.

| E | T | Active / live | Stage | Median µs | P95 µs | GB/s | Peak % | Read % | TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 8 / 8 | v0 | 122.9 | 125.2 | 141.0 | 22.9 | 24.9 | 0.546 |
| 64 | 1 | 8 / 8 | v1 | 38.2 | 38.9 | 453.7 | 73.7 | 80.2 | 1.758 |
| 64 | 1 | 8 / 8 | v2 | 41.6 | 46.2 | 416.4 | 67.6 | 73.6 | 1.613 |
| 64 | 1 | 8 / 8 | v3 | 40.5 | 46.7 | 427.6 | 69.4 | 75.5 | 1.657 |
| 64 | 1 | 8 / 8 | v4 | 38.9 | 42.4 | 445.2 | 72.3 | 78.6 | 1.725 |
| 64 | 64 | 56 / 75 | v0 | 847.9 | 858.9 | 144.4 | 23.4 | 25.5 | 5.066 |
| 64 | 64 | 56 / 75 | v1 | 283.9 | 288.3 | 431.2 | 70.0 | 76.2 | 15.128 |
| 64 | 64 | 56 / 75 | v2 | 295.4 | 299.9 | 414.4 | 67.3 | 73.2 | 14.540 |
| 64 | 64 | 56 / 75 | v3 | 294.9 | 300.9 | 415.1 | 67.4 | 73.3 | 14.564 |
| 64 | 64 | 56 / 75 | v4 | 272.3 | 280.0 | 449.6 | 73.0 | 79.4 | 15.774 |
| 64 | 512 | 64 / 286 | v0 | 1458.8 | 1478.5 | 102.1 | 16.6 | 18.0 | 23.554 |
| 64 | 512 | 64 / 286 | v1 | 900.2 | 909.3 | 165.4 | 26.9 | 29.2 | 38.171 |
| 64 | 512 | 64 / 286 | v2 | 985.8 | 996.1 | 151.1 | 24.5 | 26.7 | 34.855 |
| 64 | 512 | 64 / 286 | v3 | 963.0 | 973.8 | 154.6 | 25.1 | 27.3 | 35.678 |
| 64 | 512 | 64 / 286 | v4 | 850.3 | 860.8 | 175.1 | 28.4 | 30.9 | 40.410 |
| 128 | 1 | 8 / 8 | v0 | 123.2 | 126.1 | 106.3 | 17.2 | 18.8 | 0.409 |
| 128 | 1 | 8 / 8 | v1 | 32.8 | 37.4 | 398.7 | 64.7 | 70.4 | 1.533 |
| 128 | 1 | 8 / 8 | v2 | 34.8 | 38.8 | 376.0 | 61.0 | 66.4 | 1.446 |
| 128 | 1 | 8 / 8 | v3 | 33.2 | 38.2 | 394.5 | 64.0 | 69.7 | 1.517 |
| 128 | 1 | 8 / 8 | v4 | 32.1 | 34.8 | 408.3 | 66.3 | 72.1 | 1.570 |
| 128 | 64 | 80 / 96 | v0 | 1230.8 | 1256.9 | 107.1 | 17.4 | 18.9 | 2.617 |
| 128 | 64 | 80 / 96 | v1 | 280.6 | 288.1 | 469.6 | 76.2 | 83.0 | 11.478 |
| 128 | 64 | 80 / 96 | v2 | 289.3 | 295.1 | 455.5 | 73.9 | 80.5 | 11.133 |
| 128 | 64 | 80 / 96 | v3 | 287.0 | 293.3 | 459.2 | 74.5 | 81.1 | 11.223 |
| 128 | 64 | 80 / 96 | v4 | 274.1 | 277.0 | 480.8 | 78.1 | 84.9 | 11.751 |
| 128 | 512 | 126 / 332 | v0 | 2403.5 | 2431.0 | 89.2 | 14.5 | 15.8 | 10.722 |
| 128 | 512 | 126 / 332 | v1 | 829.9 | 839.6 | 258.3 | 41.9 | 45.6 | 31.053 |
| 128 | 512 | 126 / 332 | v2 | 892.2 | 903.4 | 240.2 | 39.0 | 42.4 | 28.885 |
| 128 | 512 | 126 / 332 | v3 | 882.2 | 891.5 | 243.0 | 39.4 | 42.9 | 29.212 |
| 128 | 512 | 126 / 332 | v4 | 802.2 | 810.2 | 267.2 | 43.4 | 47.2 | 32.124 |

## Where earlier stages won

* On Ada, v1 beat v4 for E64/T64 (896.0 vs 907.3 µs) and E128/T512
  (2829.3 vs 3237.9 µs). At E128/T1 v2 led v4 by about 1 µs. At E128/T512
  v3 also beat v4 by 150.5 µs. Longest-first order separates partial
  descriptors from their expert's full tiles, and the GEMM cost changes
  little between five and sixteen live rows. Length is an imperfect cost
  proxy. These measurements do not establish a single cause.
* On Turing v1 won E64/T1 by 0.7 µs. v4 won the other five shapes. At
  E64/T512 the final kernel reached 40.41 useful TFLOP/s. Comparing v1
  and v2, the LPT ordering lost at all four skewed shapes on this GPU.
* The tables use the first complete sweep of the verified binaries. Two
  further Ada sweeps showed substantial laptop variation. E128/T512 v1
  vs v4 was 2824.2 vs 3057.7 µs and 3253.2 vs 2999.3 µs. E64/T64 v4
  ranged from 897.0 to 1271.8 µs across all three sweeps. At T=1 the v4
  ranges were 114.7–116.7 µs for E64 and 87.0–93.2 µs for E128.

## Tail crossover

The tail sweep gives every expert exactly M rows, with T = E × M / 8.
Both isolated probes are fused, use the same four-warp split, and share
the production gather and dequantization. The v4 column measures the
actual combined kernel separately. Time cells show median / P95. Bandwidth
and TFLOP/s refer to v4. The median GEMV/GEMM time ratio was 1.32–1.84
on Ada and 1.20–1.60 on Turing.

The read control is a separate run at the start of each sweep. Ratios above
100% compare effective payload with that sample. The Ada tail run's control
was 162.62 GB/s versus 185.75 GB/s in the main run. The maximum effective
bandwidth in the tails was 183.7 GB/s on Ada and 554.2 GB/s on Turing,
below both theoretical peaks.

### SM89 tail probes

The read control delivered 162.62 GB/s at 412.67 / 597.95 µs median / P95.

| E | Format | M | GEMV µs | GEMM µs | v4 µs | v4 GB/s | Peak % | Read % | TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | asym | 5 | 1023.0 / 1111.6 | 766.0 / 965.1 | 766.0 / 976.9 | 183.1 | 95.4 | 112.6 | 3.505 |
| 64 | asym | 6 | 1229.8 / 1598.0 | 769.0 / 1067.5 | 870.4 / 923.1 | 161.4 | 84.0 | 99.2 | 3.701 |
| 64 | asym | 7 | 1334.3 / 1670.7 | 768.0 / 1234.4 | 768.0 / 1342.0 | 183.1 | 95.3 | 112.6 | 4.893 |
| 64 | sym | 5 | 1065.0 / 1176.1 | 759.8 / 1126.4 | 758.8 / 1356.3 | 183.5 | 95.6 | 112.8 | 3.538 |
| 64 | sym | 6 | 1124.4 / 1526.8 | 760.8 / 1132.0 | 758.8 / 1188.9 | 183.7 | 95.7 | 113.0 | 4.245 |
| 64 | sym | 7 | 1287.2 / 1706.5 | 759.8 / 1055.2 | 761.9 / 947.2 | 183.2 | 95.4 | 112.6 | 4.933 |
| 128 | asym | 5 | 1714.2 / 2113.5 | 1303.6 / 1612.8 | 1146.9 / 1802.2 | 183.5 | 95.6 | 112.9 | 3.511 |
| 128 | asym | 6 | 1874.9 / 2343.9 | 1152.0 / 1602.0 | 1154.0 / 1551.4 | 182.6 | 95.1 | 112.3 | 4.187 |
| 128 | asym | 7 | 1948.7 / 2638.3 | 1163.3 / 1666.6 | 1162.2 / 1740.3 | 181.6 | 94.6 | 111.7 | 4.850 |
| 128 | sym | 5 | 1654.8 / 2125.8 | 1164.3 / 1614.8 | 1151.0 / 1319.9 | 181.5 | 94.5 | 111.6 | 3.498 |
| 128 | sym | 6 | 1851.4 / 2347.5 | 1142.8 / 1779.2 | 1138.7 / 1699.8 | 183.7 | 95.7 | 113.0 | 4.243 |
| 128 | sym | 7 | 2108.4 / 2554.4 | 1145.9 / 1539.1 | 1296.4 / 1682.9 | 161.6 | 84.1 | 99.4 | 4.348 |

### SM75 tail probes

The read control delivered 547.99 GB/s at 122.46 / 124.93 µs median / P95.

| E | Format | M | GEMV µs | GEMM µs | v4 µs | v4 GB/s | Peak % | Read % | TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | asym | 5 | 315.4 / 317.0 | 258.9 / 262.1 | 258.1 / 262.2 | 543.5 | 88.2 | 99.2 | 10.400 |
| 64 | asym | 6 | 342.0 / 346.5 | 259.9 / 262.1 | 260.0 / 262.2 | 540.2 | 87.7 | 98.6 | 12.391 |
| 64 | asym | 7 | 396.9 / 399.4 | 260.0 / 263.4 | 260.1 / 262.6 | 540.6 | 87.8 | 98.7 | 14.449 |
| 64 | sym | 5 | 304.9 / 308.9 | 254.0 / 258.0 | 256.8 / 260.7 | 542.1 | 88.0 | 98.9 | 10.452 |
| 64 | sym | 6 | 337.8 / 342.0 | 256.0 / 259.9 | 254.0 / 258.0 | 548.9 | 89.1 | 100.2 | 12.684 |
| 64 | sym | 7 | 372.7 / 377.5 | 258.0 / 261.4 | 257.4 / 261.4 | 542.1 | 88.0 | 98.9 | 14.598 |
| 128 | asym | 5 | 474.6 / 476.1 | 381.0 / 385.3 | 383.0 / 386.2 | 549.7 | 89.2 | 100.3 | 10.514 |
| 128 | asym | 6 | 510.5 / 514.3 | 380.3 / 385.0 | 381.1 / 384.8 | 553.1 | 89.8 | 100.9 | 12.679 |
| 128 | asym | 7 | 608.6 / 612.2 | 381.1 / 385.5 | 384.7 / 389.0 | 548.6 | 89.1 | 100.1 | 14.653 |
| 128 | sym | 5 | 490.9 / 493.9 | 378.0 / 382.6 | 377.9 / 382.8 | 552.9 | 89.8 | 100.9 | 10.656 |
| 128 | sym | 6 | 523.6 / 527.8 | 378.9 / 382.1 | 377.5 / 381.0 | 554.2 | 90.0 | 101.1 | 12.801 |
| 128 | sym | 7 | 557.1 / 561.9 | 380.4 / 383.2 | 380.6 / 386.1 | 550.3 | 89.3 | 100.4 | 14.810 |

## Nsight Compute on SM89

Nsight Compute 2024.1.1 recorded 390 kernel launches in profile mode.
The projection column sums per-expert launches for v0. All percentages
are projection metrics, weighted by kernel duration for v0. Conflicts
are summed shared load / store counts. Activation is the separate
epilogue duration. v4 contains that work in the projection. Regs are per
thread. DRAM is the profiler's sustained-throughput percentage, TC is
tensor pipe activity, and stalls are percentages per active warp. The
CUDA-event medians above are the timing comparison. Counter replay and
cache control change timing, particularly for the loop baseline.

At T=1 the dual paths show zero tensor activity. Long scoreboard stalls
are high (74.2% and 68.5% for v4), consistent with waiting for weight
loads. At T=512 the v4 tensor pipe reaches 37.9% and 27.9% activity.
The mixed workloads retain measurable shared-memory conflicts. No
SM75 hardware counters were requested.

| E | T | Stage | Projection µs | Activation µs | Regs | Active warps % | DRAM % | TC % | Long scoreboard % | Barrier % | Bank conflicts R / W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | v0 | 139.4 | 2.0 | 104 | 21.0 | 37.7 | 27.0 | 31.8 | 6.2 | 0 / 0 |
| 64 | 1 | v1 | 102.9 | 2.0 | 104 | 32.6 | 43.9 | 23.8 | 76.7 | 3.2 | 0 / 170 |
| 64 | 1 | v2 | 118.3 | 2.0 | 104 | 32.6 | 43.7 | 20.4 | 65.2 | 4.1 | 0 / 114 |
| 64 | 1 | v3 | 109.8 | 2.0 | 122 | 32.8 | 44.3 | 0.0 | 77.0 | 0.5 | 0 / 0 |
| 64 | 1 | v4 | 166.5 | — | 122 | 32.6 | 45.6 | 0.0 | 74.2 | 0.9 | 0 / 0 |
| 64 | 64 | v0 | 1183.6 | 23.9 | 104 | 22.3 | 32.3 | 30.7 | 30.9 | 7.3 | 1126 / 1326 |
| 64 | 64 | v1 | 744.9 | 24.1 | 104 | 30.9 | 45.1 | 27.9 | 66.1 | 7.7 | 1408 / 2708 |
| 64 | 64 | v2 | 764.4 | 24.1 | 104 | 31.0 | 45.3 | 27.5 | 63.3 | 7.9 | 1315 / 2537 |
| 64 | 64 | v3 | 799.8 | 24.0 | 122 | 31.4 | 45.7 | 11.0 | 59.6 | 5.1 | 1179 / 1955 |
| 64 | 64 | v4 | 752.4 | — | 122 | 30.5 | 45.0 | 12.8 | 58.8 | 3.9 | 390 / 2176 |
| 64 | 512 | v0 | 2502.1 | 239.6 | 104 | 24.9 | 16.8 | 37.3 | 15.1 | 9.6 | 13493 / 12491 |
| 64 | 512 | v1 | 2861.3 | 199.6 | 104 | 25.6 | 32.7 | 39.5 | 11.4 | 10.8 | 2738 / 9701 |
| 64 | 512 | v2 | 2176.8 | 209.8 | 104 | 26.7 | 37.9 | 36.0 | 24.3 | 10.9 | 13700 / 18273 |
| 64 | 512 | v3 | 2270.6 | 200.4 | 122 | 26.7 | 36.1 | 36.7 | 11.8 | 9.8 | 13631 / 15384 |
| 64 | 512 | v4 | 2335.7 | — | 122 | 25.3 | 31.9 | 37.9 | 12.0 | 8.9 | 3606 / 16801 |
| 128 | 1 | v0 | 133.5 | 1.9 | 115 | 21.4 | 26.7 | 31.0 | 17.0 | 7.0 | 0 / 0 |
| 128 | 1 | v1 | 89.3 | 2.0 | 115 | 31.4 | 46.0 | 20.2 | 61.5 | 3.2 | 0 / 76 |
| 128 | 1 | v2 | 84.4 | 2.0 | 115 | 31.7 | 44.9 | 22.0 | 64.0 | 3.3 | 0 / 162 |
| 128 | 1 | v3 | 74.9 | 2.0 | 126 | 31.5 | 45.8 | 0.0 | 78.9 | 0.5 | 0 / 0 |
| 128 | 1 | v4 | 86.4 | — | 127 | 31.6 | 44.3 | 0.0 | 68.5 | 0.7 | 0 / 0 |
| 128 | 64 | v0 | 1399.4 | 18.4 | 115 | 22.0 | 27.1 | 31.4 | 15.6 | 7.2 | 567 / 600 |
| 128 | 64 | v1 | 1146.0 | 18.5 | 115 | 32.1 | 43.4 | 26.8 | 50.4 | 6.9 | 647 / 2470 |
| 128 | 64 | v2 | 771.3 | 18.5 | 115 | 32.0 | 46.0 | 27.1 | 57.1 | 6.7 | 691 / 2287 |
| 128 | 64 | v3 | 788.5 | 18.6 | 126 | 31.9 | 45.9 | 9.1 | 64.7 | 3.4 | 817 / 1489 |
| 128 | 64 | v4 | 761.5 | — | 127 | 31.8 | 45.7 | 9.9 | 69.8 | 3.3 | 294 / 1350 |
| 128 | 512 | v0 | 3088.3 | 169.7 | 115 | 23.4 | 20.0 | 34.4 | 12.3 | 8.7 | 7868 / 12012 |
| 128 | 512 | v1 | 2140.4 | 141.8 | 115 | 28.8 | 39.0 | 31.7 | 18.3 | 9.4 | 8421 / 15383 |
| 128 | 512 | v2 | 2184.8 | 146.5 | 115 | 29.0 | 39.0 | 32.0 | 17.3 | 10.0 | 8826 / 15931 |
| 128 | 512 | v3 | 2256.6 | 143.2 | 126 | 28.4 | 37.7 | 30.9 | 23.1 | 9.3 | 9079 / 17571 |
| 128 | 512 | v4 | 2126.3 | — | 127 | 28.0 | 37.5 | 27.9 | 17.1 | 8.8 | 4061 / 14713 |

## Code generation and occupancy

CUDA 12.4.131 compiled a clean Ninja Release build for SM75 and SM89 on
Windows. The SM75 Linux build used the same CUDA compiler. The Linux
SM75 register counts matched the Windows SM75 cubins. Each grouped
specialization uses 128 threads and 16,384 bytes of static shared memory.
The following occupancy figures are **theoretical SM75** limits from
32 warps, 65,536 registers, 256-register warp allocation granularity and
64 KiB shared memory per SM. The four-CTA grid per SM also caps residency.

| Path | SM75 regs/thread SYM / ASYM | SM75 theoretical occupancy SYM / ASYM | SM89 regs/thread SYM / ASYM |
|---|---:|---:|---:|
| v0–v2 GEMM | 107 / 118 | 50% / 50% | 104 / 115 |
| v3 dual | 122 / 126 | 50% / 50% | 122 / 126 |
| v4 aligned | 122 / 125 | 50% / 50% | 122 / 127 |
| v4 guarded | 140 / 150 | 37.5% / 37.5% | 146 / 147 |
| GEMM-only fused | 110 / 120 | 50% / 50% | 104 / 117 |
| GEMV-only M5 | 129 / 151 | 37.5% / 37.5% | 129 / 145 |
| GEMV-only M6 | 147 / 160 | 37.5% / 37.5% | 147 / 160 |
| GEMV-only M7 | 161 / 203 | 37.5% / 25% | 162 / 211 |

`cuobjdump` reported zero stack and local bytes across all 36 code objects
(4 production and 14 benchmark functions per architecture). SASS had no
`LDL` or `STL`. Benchmark initialization and standalone activation use 8
and 15 registers on SM75, 8 and 16 on SM89. Production includes
`LDG.E.128`, `FFMA`, two `LDSM.16.M88.4` sites and 32 `HMMA.1688` sites
on SM75 or 16 `HMMA.16816` sites on SM89. SM75 executes two K8 MMAs for
each K16 fragment. There is no asynchronous-copy requirement on Turing.

For each shared slab `x[16][8]` of `uint4`, lane l supplies row `l & 15`
and vector `(2*warp + (l >> 4)) ^ (row & 7)`. Lanes 16–31 therefore name
rows 0–15 and the second eight-column half before swizzling. All 32
addresses are 16-byte aligned in the initialized slab, even for an M5
tail. A CTA barrier separates writes, matrix loads and reuse for reduction.

## Verification and graph trace

* A fresh dual-architecture Windows Release build completed without warnings.
  Both GPUs passed 82/82 CTests, including four D3.3 tests, and 24/24 new
  pytest cases. Tests use both formats, both model shapes, odd widths and
  hidden sizes, misaligned x, all tail lengths, empty batches and experts,
  collapse, Zipf to T=4096, nonfinite propagation, bitwise repeatability,
  opcheck and invalid-plan abort/recovery. One test uses an up projection
  of 131072 and a finite final result to detect premature FP16 rounding.
* The reference independently sorts assignments, dequantizes FP16 weights,
  computes FP32 projections and applies FP32 SiLU × up. Each finite row
  must have relative RMSE ≤ 0.003 and cosine ≥ 0.9998. Elementwise limits
  use atol 0.002 and rtol 0.005.
* Windows pytest passed 1,352 with 16 skips in Python UTF-8 mode. The
  default CP1252 CLI subprocess could not print Δ in the existing quant
  study. On SM75, 1,351 passed with 16 skips and the known BF16 mini-OLMoE
  margin failure (0.078125 vs 0.07421875, tolerance 0.003). The parent
  `e64e001` rebuilt on the same GPU reproduced it with byte-identical
  saved logits (SHA-256
  `bc0f9a6634474b258648024f9272d37478694fee57cefbbf6722389bcbaff7c6`).
  Both Linux builds emitted the same eight GCC class-memaccess warnings
  in the existing layout, tensor conversion and loader test code.
* Compute Sanitizer memcheck, racecheck, synccheck and initcheck each
  ran all four D3.3 C++ graph tests on each GPU. Zero errors, zero
  race hazards and zero race warnings.
* Nsight Systems on SM75 captured four bursts of three replays at T=8,
  H=256, I=160. Each replay on stream 13 contained exactly router →
  planner → gate/up, with 36 total graph kernel nodes. The three host
  `cudaGraphLaunch` calls in each burst were consecutive. No memory
  copies occurred in any nine-node interval. Inter-node gaps inside a
  replay were 160–224 ns. Gaps between replays in a burst were 544–640 ns
  except for one 1.920 µs gap. No host synchronization intervened.
  The test uploads new inputs and checks output between bursts.

## Reproduction

Run in an activated CUDA 12.4 build environment with PyTorch 2.6.0+cu124
and the repository's test dependencies. Set `$env:PYTHONUTF8='1'` in
PowerShell for the Windows CLI tests. On the SM75 host select architecture 75 and
limit parallel compilation to five jobs. The tests locate CLI binaries
relative to the source root, so these commands use a fresh checkout and
a build directory named `build`.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;89"
cmake --build build -j 4
ctest --test-dir build --output-on-failure
python -m pytest -q
build/baryte_bench_moe_gate_up > ladder.json
build/baryte_bench_moe_gate_up --tails > tails.json
for tool in memcheck racecheck synccheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 77 \
    build/baryte_moe_kernels_tests --gtest_filter='MoeGateUp.*'
done
for obj in build/CMakeFiles/baryte_kernels.dir/csrc/kernels/moe/gate_up_swiglu.cu.o* \
           build/CMakeFiles/baryte_bench_moe_gate_up.dir/benchmarks/micro/bench_moe_gate_up.cu.o*; do
  cuobjdump -res-usage "$obj"
  cuobjdump -sass "$obj"
done
```

Use the Nsight Compute executable on SM89. Invoke `ncu.exe` directly
on Windows to pass the regex alternation through the shell.

```sh
ncu --clock-control none --cache-control all --csv --page raw \
  --kernel-name-base function --kernel-name 'regex:moe_gate_up_kernel|separate_swiglu' \
  --metrics launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,gpu__time_duration.sum \
  --log-file ladder.csv build/baryte_bench_moe_gate_up --profile > prof.json
```

The replay capture used Nsight Systems 2026.3.2 on SM75.

```sh
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --export=sqlite -o d33trace build/baryte_moe_kernels_tests --gtest_filter=MoeGateUp.SymGraph
```

Inspect the captured nodes in order and join the runtime API names on
`CUPTI_ACTIVITY_KIND_RUNTIME.nameId = StringIds.id`. For each group
of three graph launches check the intervening API calls and the
`CUPTI_ACTIVITY_KIND_MEMCPY` rows over the nine-node GPU interval.

```sql
SELECT k.correlationId, k.streamId, s.value, k.start, k.end,
       k.start - lag(k.end) OVER (ORDER BY k.start) AS gap_ns
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
WHERE k.graphNodeId > 0 ORDER BY k.start
```
