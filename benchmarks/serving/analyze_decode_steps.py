"""Check in an Nsight Systems trace that no decode step waits for the host.

Example, on a real W4A16 checkpoint with a raw int32 token file:

    nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=graph \
        --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
        -o steps ./build/baryte_bench_decode_steps --mode trace --rows 16 \
        --model-dir <dir> --tokens <file>
    python benchmarks/serving/analyze_decode_steps.py steps.sqlite

A step begins on the device with the upload of its batch and ends with token selection. It waited for
the host if its first launch call came after the step before it had ended. Prints one JSON object and
fails if any step did, or if anything was copied to the host. Use --allow-waits to only report.

The kernels inside a graph only show up with --cuda-graph-trace=node. It then also fails if one of them is
not Baryte's own, such as those of cuBLAS. Otherwise `foreign_kernels` is null, as the trace cannot tell.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
from collections import Counter
from contextlib import closing
from pathlib import Path

# The capture starts and ends in the middle of the queue.
MARGIN = 2
AROUND = ("upload_kernel", "select_token_kernel", "copy")  # what a step runs besides its forward


def analyze(db: sqlite3.Connection) -> dict:
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}

    def rows(kind: str, columns: str) -> list[tuple]:
        table = f"CUPTI_ACTIVITY_KIND_{kind}"
        return db.execute(f"SELECT {columns} FROM {table}").fetchall() if table in tables else []

    names = dict(db.execute("SELECT id, value FROM StringIds"))
    # Device work as (start, end, correlation ID, name). A graph counts as one piece.
    kernels = rows("KERNEL", "start, end, correlationId, shortName, demangledName")
    graphs = rows("GRAPH_TRACE", "start, end, correlationId")
    foreign = Counter(names[full] for *_, full in kernels if "baryte::" not in names[full])
    work = [(s, e, c, names[n]) for s, e, c, n, _ in kernels]
    work += [(s, e, c, "graph") for s, e, c in graphs]
    work += [(s, e, c, "memset") for s, e, c in rows("MEMSET", "start, end, correlationId")]
    copies = rows("MEMCPY", "start, end, correlationId, copyKind")
    work += [(s, e, c, "copy") for s, e, c, _ in copies]
    work.sort()
    calls = {c: (s, e, names[n]) for s, e, c, n in rows("RUNTIME", "start, end, correlationId, nameId")}

    begins = [i for i, w in enumerate(work) if w[3] == "upload_kernel"]
    steps = [work[a:b] for a, b in zip(begins, begins[1:])]
    forwards = [[w for w in s if w[3] not in AROUND] for s in steps]
    if len(steps) < 2 * MARGIN + 2 or not all(forwards):
        raise ValueError("The trace does not hold a run of decode steps")
    if any(w[2] not in calls for s in steps for w in s):
        raise ValueError("The trace is missing launch calls")

    leads, between, idle, launches, launch_us, spans = [], [], [], [], [], []
    for i in range(MARGIN + 1, len(steps) - MARGIN):
        before, step = steps[i - 1], steps[i]
        launched = {w[2] for w in step}
        leads.append(max(e for _, e, _, _ in before) - min(calls[c][0] for c in launched))
        # Selection and upload run between two forwards. The rest of that time the device does nothing.
        start, end = forwards[i - 1][-1][1], forwards[i][0][0]
        between.append(end - start)
        idle.append(end - start - sum(e - s for s, e, _, n in before + step if n in AROUND and start <= s < end))
        launches.append(len(launched))
        launch_us.append(sum(calls[c][1] - calls[c][0] for c in launched) / 1e3)
        spans.append(step[0][0] - before[0][0])
    first, last = steps[MARGIN][0][0], steps[-MARGIN][0][0]
    waits = Counter(n.split("_v")[0] for s, _, n in calls.values()
                    if first <= s <= last and ("Synchronize" in n or "WaitEvent" in n))
    count = len(leads)
    return {
        "steps": count,
        "from_graphs": sum(f[0][3] == "graph" for f in forwards[MARGIN + 1 : len(steps) - MARGIN]),
        "step_ms_p50": statistics.median(spans) / 1e6,
        "launched_ahead_ms_min": min(leads) / 1e6,
        "launched_ahead_ms_p50": statistics.median(leads) / 1e6,
        "steps_that_waited_for_the_host": sum(lead <= 0 for lead in leads),
        "between_forwards_us_p50": statistics.median(between) / 1e3,
        "between_forwards_us_max": max(between) / 1e3,
        "device_idle_between_forwards_us_p50": statistics.median(idle) / 1e3,
        "foreign_kernels": None if graphs else dict(foreign),
        "launch_calls_per_step": statistics.median(launches),
        "launch_us_per_step": statistics.median(launch_us),
        "host_waits_per_step": {n: k / (len(steps) - 2 * MARGIN) for n, k in sorted(waits.items())},
        "copies_to_host": sum(kind == 2 for *_, kind in copies),
        "copies": len(copies),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--allow-waits", action="store_true")
    args = parser.parse_args()
    with closing(sqlite3.connect(f"file:{args.trace}?mode=ro", uri=True)) as db:
        report = analyze(db)
    print(json.dumps(report, indent=2))
    clean = not (report["steps_that_waited_for_the_host"] or report["copies_to_host"]
                 or report["foreign_kernels"])
    return 0 if clean or args.allow_waits else 1


if __name__ == "__main__":
    raise SystemExit(main())
