"""Check that a traced decode forward launches kernels and nothing else.

Example, on a real W4A16 checkpoint with a raw int32 token file:

    nsys profile --trace=cuda --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
        -o paged ./build/baryte_bench_paged_forward --trace paged_fp16 --batches 8 \
        --model-dir <dir> --tokens <file>
    python benchmarks/micro/analyze_paged_forward.py paged.sqlite

Add --replay 1 to trace the same forward from a CUDA graph, and --cuda-graph-trace=node to see its
kernels. They all belong to one launch call then.

The capture holds several forwards back to back. Everything up to the last kernel launch belongs to
them. Prints one JSON object and fails if the host waited, any memory was copied or a kernel is not
Baryte's own, such as those of cuBLAS. Use --allow-sync to only report, for the contiguous reference.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

FORWARDS = 4
COPY_KINDS = {1: "h2d", 2: "d2h", 8: "d2d", 10: "p2p"}


def analyze(db: sqlite3.Connection, allow_sync: bool = False) -> dict:
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise ValueError("The trace has no kernels")
    kernels = db.execute(
        "SELECT start, end, correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    ).fetchall()
    launched = {corr for _, _, corr in kernels}
    calls = db.execute(
        "SELECT s.value, r.start, r.end, r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
        "JOIN StringIds s ON r.nameId = s.id"
    ).fetchall()
    launches = [(start, end) for _, start, end, corr in calls if corr in launched]
    if len(launches) != len(launched):
        raise ValueError(f"Found {len(launches)} launch calls, but kernels from {len(launched)}")
    if (len(kernels) % FORWARDS or len(launches) % FORWARDS) and not allow_sync:
        raise ValueError(f"{len(kernels)} kernels from {len(launches)} calls are not {FORWARDS} forwards")
    last = max(launches)[0]
    inside = [name for name, start, _, corr in calls if start < last and corr not in launched]
    waits = [name for name in inside if "Synchronize" in name or "Wait" in name]
    copies = {}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for kind, count, size in db.execute(
            "SELECT copyKind, COUNT(*), SUM(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind"
        ):
            copies[COPY_KINDS.get(kind, str(kind))] = {"count": count, "bytes": size}
    allocations = [name for name in inside if "Malloc" in name or "Free" in name]
    names = db.execute(
        "SELECT s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName = s.id"
    )
    foreign = Counter(name for (name,) in names if "baryte::" not in name)
    busy = sum(end - start for start, end, _ in kernels)
    span = max(end for _, end, _ in kernels) - kernels[0][0]
    return {
        "forwards": FORWARDS,
        "kernels_per_forward": len(kernels) / FORWARDS,
        "foreign_kernels": dict(foreign),
        "launch_calls_per_forward": len(launches) / FORWARDS,
        "launch_us_per_forward": sum(end - start for start, end in launches) / FORWARDS / 1e3,
        "host_waits": len(waits),
        "copies": copies,
        "device_allocations": len(allocations),
        "other_calls": sorted(set(inside)),
        "gpu_span_ms_per_forward": span / FORWARDS / 1e6,
        "gpu_idle_pct": 100 * (span - busy) / span,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--allow-sync", action="store_true")
    args = parser.parse_args()
    with closing(sqlite3.connect(f"file:{args.trace}?mode=ro", uri=True)) as db:
        report = analyze(db, args.allow_sync)
    print(json.dumps(report, indent=2))
    clean = not (report["host_waits"] or report["copies"] or report["device_allocations"]
                 or report["foreign_kernels"])
    return 0 if clean or args.allow_sync else 1


if __name__ == "__main__":
    raise SystemExit(main())
