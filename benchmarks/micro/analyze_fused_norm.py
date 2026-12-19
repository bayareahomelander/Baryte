"""Compare complete layer replays in a node-level Nsight Systems SQLite export.

Example (use a separate output per model and batch size):

    nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
        -o olmoe-8 ./build/baryte_bench_fused_norm --trace olmoe 8
    python benchmarks/micro/analyze_fused_norm.py olmoe-8.sqlite

Each sample spans the first kernel start through the last kernel end of one
cudaGraphLaunch. This includes gaps inside the layer and excludes L2 eviction.
"""

import argparse
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median


def analyze(db: sqlite3.Connection) -> None:
    launches = {}
    for name, corr in db.execute(
        "SELECT s.value, r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
        "JOIN StringIds s ON r.nameId = s.id ORDER BY r.start"
    ):
        if name.startswith("cudaGraphLaunch"):
            launches[corr] = []
        elif "Synchronize" in name and launches and len(launches) < 202:
            raise ValueError("Host synchronization between layer submissions")
    if len(launches) != 202:
        raise ValueError(f"Expected 202 graph launches, found {len(launches)}")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE name LIKE 'CUPTI_ACTIVITY_KIND_MEMCPY%'"
    ).fetchone():
        raise ValueError("Unexpected memory copies during layer replay")

    streams = set()
    for corr, stream, name, start, end in db.execute(
        "SELECT k.correlationId, k.streamId, s.value, k.start, k.end "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id "
        "ORDER BY k.start"
    ):
        if corr in launches:
            launches[corr].append((name, start, end))
            streams.add(stream)
        elif name != "l2_flush_read_kernel":
            raise ValueError(f"Unexpected kernel outside the layer graph: {name}")
    if len(streams) != 1:
        raise ValueError("Expected all layers on a single stream")

    samples = defaultdict(list)
    sequences = {}
    for nodes in launches.values():
        names = [name for name, _, _ in nodes]
        fused = "qk_norm_rope_scatter_kernel" in names
        if not names or names != sequences.setdefault(fused, names):
            raise ValueError("Empty or inconsistent layer graph")
        samples[fused].append((nodes[-1][2] - nodes[0][1]) / 1000)
    for fused in (False, True):
        if len(samples[fused]) != 101:
            raise ValueError("Expected 101 samples of each variant")

    # Require the same projections, attention, MoE and final residual.
    baseline = ",".join(sequences[False])
    expected = baseline.replace(
        "qk_norm_f16_kernel,rope_f16_table_warp_vec2_kernel,kv_cache_append_kernel",
        "qk_norm_rope_scatter_kernel",
    ).replace("vector_add_f16_kernel,rmsnorm_f16_vec2_kernel", "residual_rmsnorm_kernel")
    if expected != ",".join(sequences[True]) or len(sequences[False]) - len(sequences[True]) != 3:
        raise ValueError("Unexpected difference between unfused and fused layer graphs")

    for fused, label in [(False, "unfused"), (True, "fused")]:
        times = sorted(samples[fused])
        print(f"{label} nodes={len(sequences[fused])} n={len(times)} "
              f"median_us={median(times):.3f} p95_us={times[95]:.3f}")
    reduction = 1 - median(samples[True]) / median(samples[False])
    print(f"median_reduction_pct={100 * reduction:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    for trace in parser.parse_args().traces:
        print(trace.name)
        with closing(sqlite3.connect(trace.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            analyze(db)
