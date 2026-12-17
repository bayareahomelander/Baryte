"""Crossover analyzer and Markdown report generator for D3.5 MoE benchmarks."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_ZIPF_RE = re.compile(r"^zipf_s([0-9]+(?:\.[0-9]+)?)$")

GROUPED_CANDIDATES = (
    "baryte_4stage_det",
    "baryte_4stage_atomic",
    "baryte_4stage_graph_det",
    "baryte_4stage_graph_atomic",
    "baryte_ops_det",
    "baryte_ops_atomic",
    "baryte_ops_graph_det",
    "baryte_ops_graph_atomic",
)

PADDED_CANDIDATES = (
    "padded_batched_fp16",
    "padded_bmm_fp16",
    "padded_w4a16",
)


def _extract_model_read_control_gbps(
    read_controls: list[dict[str, Any]], model: str
) -> tuple[float | None, float | None, float | None]:
    """Returns `(start_gbps, end_gbps, mean_gbps)` for a model from `read_controls`."""
    start_val = None
    end_val = None
    all_vals: list[float] = []
    for rc in read_controls:
        label = str(rc.get("label", ""))
        bw = rc.get("achieved_bw_gbps")
        if bw is None:
            continue
        bw_f = float(bw)
        all_vals.append(bw_f)
        if label == f"{model}_start":
            start_val = bw_f
        elif label == f"{model}_end":
            end_val = bw_f

    specific = [v for v in (start_val, end_val) if v is not None]
    if specific:
        mean_val = sum(specific) / len(specific)
    elif all_vals:
        mean_val = sum(all_vals) / len(all_vals)
    else:
        mean_val = None
    return start_val, end_val, mean_val


def load_benchmark_files(paths: Sequence[Path | str]) -> dict[str, Any]:
    """Loads and normalizes one or more C++/Python MoE benchmark JSON outputs."""
    run_summaries: list[dict[str, Any]] = []
    merged_cases: dict[tuple[str, str, str, str, int, str], dict[str, Any]] = {}

    for raw_path in paths:
        path = Path(raw_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        dev = payload.get("device", {})
        major = int(dev.get("compute_major", 0))
        minor = int(dev.get("compute_minor", 0))
        arch = f"sm_{major}{minor}" if major > 0 else "unknown"
        peak_bw = float(dev.get("peak_dram_bw_gbps", 0.0))
        read_controls = payload.get("read_controls", [])
        if not isinstance(read_controls, list):
            read_controls = []

        env = payload.get("environment", {})
        models_in_file = sorted(
            {str(c.get("model", "")) for c in payload.get("cases", []) if c.get("model")}
        )
        rc_by_model: dict[str, dict[str, float | None]] = {}
        for m in models_in_file:
            s_bw, e_bw, m_bw = _extract_model_read_control_gbps(read_controls, m)
            drift_pct = (
                ((e_bw - s_bw) / s_bw) * 100.0
                if (s_bw is not None and e_bw is not None and s_bw > 0.0)
                else None
            )
            rc_by_model[m] = {
                "start_gbps": s_bw,
                "end_gbps": e_bw,
                "mean_gbps": m_bw,
                "drift_pct": drift_pct,
            }

        run_summaries.append(
            {
                "source": str(path),
                "arch": arch,
                "device_name": str(dev.get("name", "")),
                "peak_dram_bw_gbps": peak_bw,
                "peak_fp16_tc_fp32_acc_tflops": float(
                    dev.get("peak_fp16_tc_fp32_acc_tflops", 0.0)
                ),
                "read_controls_by_model": rc_by_model,
                "environment": env,
                "num_cases": len(payload.get("cases", [])),
            }
        )

        for raw_case in payload.get("cases", []):
            case = dict(raw_case)
            model = str(case["model"])
            suite = str(case["suite"])
            regime = str(case["regime"])
            batch_size = int(case["batch_size"])
            method = str(case["method"])
            _, _, rc_mean = _extract_model_read_control_gbps(read_controls, model)
            achieved_bw = float(case.get("achieved_bw_gbps", 0.0))
            pct_rc = (
                (100.0 * achieved_bw / rc_mean)
                if (rc_mean is not None and rc_mean > 0.0)
                else None
            )
            case["arch"] = arch
            case["device_name"] = str(dev.get("name", ""))
            case["peak_dram_bw_gbps"] = peak_bw
            case["read_ctrl_gbps"] = rc_mean
            case["pct_read_ctrl_bw"] = pct_rc
            case["source"] = str(path)
            merged_cases[(arch, model, suite, regime, batch_size, method)] = case

    return {
        "runs": run_summaries,
        "cases": list(merged_cases.values()),
    }


def _pick_first_present(
    by_method: dict[str, dict[str, Any]], candidates: Sequence[str]
) -> dict[str, Any] | None:
    for name in candidates:
        if name in by_method:
            return by_method[name]
    return None


def compute_speedup_records(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Computes per-(arch, model, suite, regime, batch_size) baseline speedup ratios vs Baryte."""
    grouped: dict[tuple[str, str, str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for c in cases:
        key = (
            str(c["arch"]),
            str(c["model"]),
            str(c["suite"]),
            str(c["regime"]),
            int(c["batch_size"]),
        )
        grouped[key][str(c["method"])] = c

    records: list[dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        arch, model, suite, regime, b = key
        by_m = grouped[key]
        baryte_det = _pick_first_present(
            by_m,
            ("baryte_4stage_det", "baryte_ops_det", "baryte_4stage_graph_det", "baryte_ops_graph_det"),
        )
        baryte_atomic = _pick_first_present(
            by_m,
            (
                "baryte_4stage_atomic",
                "baryte_ops_atomic",
                "baryte_4stage_graph_atomic",
                "baryte_ops_graph_atomic",
            ),
        )
        if baryte_det is None and baryte_atomic is None:
            continue

        ref_det_ms = float(baryte_det["median_ms"]) if baryte_det is not None else None
        ref_atomic_ms = float(baryte_atomic["median_ms"]) if baryte_atomic is not None else None

        def ratio(method_names: Sequence[str], denom_ms: float | None) -> float | None:
            if denom_ms is None or denom_ms <= 0.0:
                return None
            hit = _pick_first_present(by_m, method_names)
            if hit is None:
                return None
            return float(hit["median_ms"]) / denom_ms

        sample = next(iter(by_m.values()))
        routing_sigs = {
            (int(c["active_experts"]), int(c["tallest_bucket"])) for c in by_m.values()
        }
        if len(routing_sigs) != 1:
            raise ValueError(
                f"Merged methods for {key} have mismatched routing stats: {sorted(routing_sigs)}"
            )
        records.append(
            {
                "arch": arch,
                "model": model,
                "suite": suite,
                "regime": regime,
                "batch_size": b,
                "active_experts": int(sample["active_experts"]),
                "tallest_bucket": int(sample["tallest_bucket"]),
                "pad_waste_ratio": float(sample["pad_waste_ratio"]),
                "baryte_det_ms": ref_det_ms,
                "baryte_atomic_ms": ref_atomic_ms,
                "det_over_atomic": (
                    (ref_det_ms / ref_atomic_ms)
                    if (ref_det_ms is not None and ref_atomic_ms is not None and ref_atomic_ms > 0.0)
                    else None
                ),
                "phase2_over_baryte_det": ratio(
                    ("phase2_naive_w4a16", "phase2_cpp_w4a16", "phase2_py_w4a16"), ref_det_ms
                ),
                "phase2_cpp_over_baryte_det": ratio(
                    ("phase2_naive_w4a16", "phase2_cpp_w4a16"), ref_det_ms
                ),
                "phase2_py_over_baryte_det": ratio(("phase2_py_w4a16",), ref_det_ms),
                "padded_w4a16_over_baryte_det": ratio(("padded_w4a16",), ref_det_ms),
                "padded_fp16_over_baryte_det": ratio(
                    ("padded_batched_fp16", "padded_bmm_fp16"), ref_det_ms
                ),
                "pytorch_eager_over_baryte_det": ratio(("pytorch_eager_fp16",), ref_det_ms),
                "triton_over_baryte_det": ratio(("triton_w4a16_moe",), ref_det_ms),
                "graph_det_speedup": (
                    (
                        ref_det_ms
                        / float(
                            _pick_first_present(
                                by_m, ("baryte_4stage_graph_det", "baryte_ops_graph_det")
                            )["median_ms"]
                        )
                    )
                    if (
                        ref_det_ms is not None
                        and _pick_first_present(
                            by_m, ("baryte_4stage_graph_det", "baryte_ops_graph_det")
                        )
                        is not None
                    )
                    else None
                ),
            }
        )
    return records


def _find_1d_crossovers(
    points: list[tuple[float, dict[str, Any], dict[str, Any]]],
    axis_name: str,
) -> dict[str, Any]:
    """Finds bracketed & linearly interpolated crossover along a sorted 1D axis `(x, grouped_case, padded_case)`."""
    points_sorted = sorted(points, key=lambda item: item[0])
    xs = [p[0] for p in points_sorted]
    # diff > 0 => padded_ms > grouped_ms => grouped is faster
    diffs = [float(p[2]["median_ms"]) - float(p[1]["median_ms"]) for p in points_sorted]
    ratios = [
        float(p[2]["median_ms"]) / max(float(p[1]["median_ms"]), 1e-12) for p in points_sorted
    ]

    crossings: list[dict[str, Any]] = []
    for i in range(len(points_sorted) - 1):
        x0, g0, p0 = points_sorted[i]
        x1, g1, p1 = points_sorted[i + 1]
        d0, d1 = diffs[i], diffs[i + 1]
        if d0 == 0.0 and d1 == 0.0:
            continue
        if d0 == 0.0 and d1 != 0.0:
            crossings.append(
                {
                    "bracket": [x0, x0],
                    "cross_value": x0,
                    "direction": "padded_overtakes_grouped" if d1 < 0.0 else "grouped_overtakes_padded",
                    "interpolated_tallest_bucket": float(g0["tallest_bucket"]),
                    "interpolated_pad_waste_ratio": float(g0["pad_waste_ratio"]),
                }
            )
            continue
        if i == len(points_sorted) - 2 and d1 == 0.0 and d0 != 0.0:
            crossings.append(
                {
                    "bracket": [x1, x1],
                    "cross_value": x1,
                    "direction": "padded_overtakes_grouped" if d0 > 0.0 else "grouped_overtakes_padded",
                    "interpolated_tallest_bucket": float(g1["tallest_bucket"]),
                    "interpolated_pad_waste_ratio": float(g1["pad_waste_ratio"]),
                }
            )
            continue
        if (d0 > 0.0 and d1 < 0.0) or (d0 < 0.0 and d1 > 0.0):
            frac = (-d0) / (d1 - d0)
            x_cross = x0 + frac * (x1 - x0)
            tall_cross = float(g0["tallest_bucket"]) + frac * (
                float(g1["tallest_bucket"]) - float(g0["tallest_bucket"])
            )
            waste_cross = float(g0["pad_waste_ratio"]) + frac * (
                float(g1["pad_waste_ratio"]) - float(g0["pad_waste_ratio"])
            )
            direction = (
                "padded_overtakes_grouped" if d0 > 0.0 else "grouped_overtakes_padded"
            )
            crossings.append(
                {
                    "bracket": [x0, x1],
                    "cross_value": x_cross,
                    "direction": direction,
                    "interpolated_tallest_bucket": tall_cross,
                    "interpolated_pad_waste_ratio": waste_cross,
                }
            )

    if crossings:
        status = crossings[0]["direction"]
    elif all(d == 0.0 for d in diffs):
        status = "tied"
    elif all(d >= 0.0 for d in diffs):
        status = "always_grouped_faster"
    elif all(d <= 0.0 for d in diffs):
        status = "always_padded_faster"
    else:
        status = "tied"

    return {
        "axis": axis_name,
        "min_axis": xs[0],
        "max_axis": xs[-1],
        "status": status,
        "crossings": crossings,
        "min_padded_over_grouped": min(ratios),
        "max_padded_over_grouped": max(ratios),
    }


def find_batch_crossovers(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detects grouped-vs-padded batch-size crossovers per `(arch, model, suite, regime, grouped, padded)`."""
    by_slice: dict[tuple[str, str, str, str], dict[int, dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for c in cases:
        s_key = (str(c["arch"]), str(c["model"]), str(c["suite"]), str(c["regime"]))
        by_slice[s_key][int(c["batch_size"])][str(c["method"])] = c

    results: list[dict[str, Any]] = []
    for s_key in sorted(by_slice.keys()):
        arch, model, suite, regime = s_key
        b_map = by_slice[s_key]
        present_methods = {m for b_dict in b_map.values() for m in b_dict.keys()}
        grouped_methods = [m for m in GROUPED_CANDIDATES if m in present_methods]
        padded_methods = [m for m in PADDED_CANDIDATES if m in present_methods]

        for gm in grouped_methods:
            for pm in padded_methods:
                pts = [
                    (float(b), b_map[b][gm], b_map[b][pm])
                    for b in sorted(b_map.keys())
                    if gm in b_map[b] and pm in b_map[b]
                ]
                if len(pts) < 2:
                    continue
                summary = _find_1d_crossovers(pts, "batch_size")
                results.append(
                    {
                        "arch": arch,
                        "model": model,
                        "suite": suite,
                        "regime": regime,
                        "grouped_method": gm,
                        "padded_method": pm,
                        **summary,
                    }
                )
    return results


def find_zipf_crossovers(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detects grouped-vs-padded Zipf-skew `s` crossovers at each fixed `(arch, model, batch_size)`."""
    by_slice: dict[tuple[str, str, int], dict[float, dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for c in cases:
        if str(c["suite"]) != "zipf":
            continue
        m = _ZIPF_RE.match(str(c["regime"]))
        if not m:
            continue
        skew = float(m.group(1))
        s_key = (str(c["arch"]), str(c["model"]), int(c["batch_size"]))
        by_slice[s_key][skew][str(c["method"])] = c

    results: list[dict[str, Any]] = []
    for s_key in sorted(by_slice.keys()):
        arch, model, b = s_key
        skew_map = by_slice[s_key]
        present_methods = {m for d in skew_map.values() for m in d.keys()}
        grouped_methods = [m for m in GROUPED_CANDIDATES if m in present_methods]
        padded_methods = [m for m in PADDED_CANDIDATES if m in present_methods]

        for gm in grouped_methods:
            for pm in padded_methods:
                pts = [
                    (s, skew_map[s][gm], skew_map[s][pm])
                    for s in sorted(skew_map.keys())
                    if gm in skew_map[s] and pm in skew_map[s]
                ]
                if len(pts) < 2:
                    continue
                summary = _find_1d_crossovers(pts, "zipf_skew")
                results.append(
                    {
                        "arch": arch,
                        "model": model,
                        "batch_size": b,
                        "grouped_method": gm,
                        "padded_method": pm,
                        **summary,
                    }
                )
    return results


def analyze_reports(paths: Sequence[Path | str]) -> dict[str, Any]:
    """Full structured crossover analysis across all loaded JSON files."""
    loaded = load_benchmark_files(paths)
    cases = loaded["cases"]
    return {
        "runs": loaded["runs"],
        "cases": cases,
        "speedups": compute_speedup_records(cases),
        "batch_crossovers": find_batch_crossovers(cases),
        "zipf_crossovers": find_zipf_crossovers(cases),
    }


def _fmt_opt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:{fmt}}{suffix}"


def render_markdown_report(analysis: dict[str, Any]) -> str:
    """Renders structured Markdown tables suitable for `docs/profiling/moe_crossover.md`."""
    lines: list[str] = ["# MoE Four-Stage Crossover Analysis", ""]

    # 1. Hardware & Read-Control Summary
    lines.extend(["## 1. Hardware & Streaming Read-Control Calibration", ""])
    lines.append(
        "| Arch | Device | Peak DRAM BW (GB/s) | Model | Start Ctrl (GB/s) | End Ctrl (GB/s) | Drift (%) | Source |"
    )
    lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |")
    for run in analysis["runs"]:
        rc_map = run.get("read_controls_by_model", {})
        if not rc_map:
            lines.append(
                f"| {run['arch']} | {run['device_name']} | {run['peak_dram_bw_gbps']:.2f} | - | - | - | - | `{Path(run['source']).name}` |"
            )
            continue
        for model, rc in sorted(rc_map.items()):
            lines.append(
                "| "
                + " | ".join(
                    [
                        run["arch"],
                        run["device_name"],
                        f"{run['peak_dram_bw_gbps']:.2f}",
                        model,
                        _fmt_opt(rc.get("start_gbps"), ".2f"),
                        _fmt_opt(rc.get("end_gbps"), ".2f"),
                        _fmt_opt(rc.get("drift_pct"), "+.2f", "%"),
                        f"`{Path(run['source']).name}`",
                    ]
                )
                + " |"
            )
    lines.append("")

    # 2. Per-Case Roofline & Latency Table
    lines.extend(["## 2. Per-Regime Latency & Roofline Metrics", ""])
    lines.append(
        "| Arch | Model | Regime | B | Active | Tallest | PadWaste | Method | Median (ms) | P95 (ms) | BW (GB/s) | % Peak BW | % ReadCtrl | TFLOP/s |"
    )
    lines.append(
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    sorted_cases = sorted(
        analysis["cases"],
        key=lambda c: (
            str(c["arch"]),
            str(c["model"]),
            str(c["suite"]),
            str(c["regime"]),
            int(c["batch_size"]),
            str(c["method"]),
        ),
    )
    for c in sorted_cases:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(c["arch"]),
                    str(c["model"]),
                    str(c["regime"]),
                    str(c["batch_size"]),
                    str(c["active_experts"]),
                    str(c["tallest_bucket"]),
                    f"{float(c['pad_waste_ratio']):.2f}x",
                    f"`{c['method']}`",
                    f"{float(c['median_ms']):.4f}",
                    f"{float(c['p95_ms']):.4f}",
                    f"{float(c['achieved_bw_gbps']):.2f}",
                    f"{float(c['pct_peak_dram_bw']):.1f}%",
                    _fmt_opt(c.get("pct_read_ctrl_bw"), ".1f", "%"),
                    f"{float(c['achieved_tflops']):.3f}",
                ]
            )
            + " |"
        )
    lines.append("")

    # 3. Speedup Summary Table
    lines.extend(["## 3. Speedups vs `baryte_det`", ""])
    lines.append(
        "| Arch | Model | Regime | B | Baryte Det (ms) | Det/Atomic | Phase2/Det | PadW4A16/Det | PadFP16/Det | PyEager/Det | Triton/Det |"
    )
    lines.append(
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for r in analysis["speedups"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["arch"]),
                    str(r["model"]),
                    str(r["regime"]),
                    str(r["batch_size"]),
                    _fmt_opt(r.get("baryte_det_ms"), ".4f"),
                    _fmt_opt(r.get("det_over_atomic"), ".2f", "x"),
                    _fmt_opt(r.get("phase2_over_baryte_det"), ".2f", "x"),
                    _fmt_opt(r.get("padded_w4a16_over_baryte_det"), ".2f", "x"),
                    _fmt_opt(r.get("padded_fp16_over_baryte_det"), ".2f", "x"),
                    _fmt_opt(r.get("pytorch_eager_over_baryte_det"), ".2f", "x"),
                    _fmt_opt(r.get("triton_over_baryte_det"), ".2f", "x"),
                ]
            )
            + " |"
        )
    lines.append("")

    # 4. Grouped-vs-Padded Crossover Points (Batch Size)
    lines.extend(["## 4. Grouped-vs-Padded Batch-Size Crossovers", ""])
    lines.append(
        "| Arch | Model | Regime | Grouped | Padded | Status | Bracket B | Interp B* | Interp Tallest | Interp PadWaste | Padded/Grouped Range |"
    )
    lines.append(
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |"
    )
    for x in analysis["batch_crossovers"]:
        if x["crossings"]:
            c0 = x["crossings"][0]
            bracket = f"[{c0['bracket'][0]:.0f}, {c0['bracket'][1]:.0f}]"
            cross_v = f"{c0['cross_value']:.1f}"
            tall_v = f"{c0['interpolated_tallest_bucket']:.1f}"
            waste_v = f"{c0['interpolated_pad_waste_ratio']:.2f}x"
        else:
            bracket = "-"
            cross_v = "-"
            tall_v = "-"
            waste_v = "-"
        rng = f"{x['min_padded_over_grouped']:.2f}x..{x['max_padded_over_grouped']:.2f}x"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(x["arch"]),
                    str(x["model"]),
                    str(x["regime"]),
                    f"`{x['grouped_method']}`",
                    f"`{x['padded_method']}`",
                    str(x["status"]),
                    bracket,
                    cross_v,
                    tall_v,
                    waste_v,
                    rng,
                ]
            )
            + " |"
        )
    lines.append("")

    # 5. Grouped-vs-Padded Zipf Skew Crossovers
    if analysis["zipf_crossovers"]:
        lines.extend(["## 5. Grouped-vs-Padded Zipf-Skew Crossovers", ""])
        lines.append(
            "| Arch | Model | B | Grouped | Padded | Status | Bracket s | Interp s* | Padded/Grouped Range |"
        )
        lines.append(
            "| :--- | :--- | ---: | :--- | :--- | :--- | :--- | ---: | :--- |"
        )
        for x in analysis["zipf_crossovers"]:
            if x["crossings"]:
                c0 = x["crossings"][0]
                bracket = f"[{c0['bracket'][0]:.1f}, {c0['bracket'][1]:.1f}]"
                cross_v = f"{c0['cross_value']:.2f}"
            else:
                bracket = "-"
                cross_v = "-"
            rng = f"{x['min_padded_over_grouped']:.2f}x..{x['max_padded_over_grouped']:.2f}x"
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(x["arch"]),
                        str(x["model"]),
                        str(x["batch_size"]),
                        f"`{x['grouped_method']}`",
                        f"`{x['padded_method']}`",
                        str(x["status"]),
                        bracket,
                        cross_v,
                        rng,
                    ]
                )
                + " |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze D3.5 MoE crossover JSON reports and emit Markdown tables"
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more JSON outputs from bench_moe_crossover or bench_moe_baselines.py",
    )
    parser.add_argument(
        "--markdown-out",
        type=str,
        default=None,
        help="Optional path to write Markdown summary tables",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write structured JSON analysis",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    analysis = analyze_reports(args.inputs)
    md = render_markdown_report(analysis)

    if args.markdown_out:
        out_md = Path(args.markdown_out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md + "\n", encoding="utf-8")
    else:
        print(md)

    if args.json_out:
        out_js = Path(args.json_out)
        out_js.parent.mkdir(parents=True, exist_ok=True)
        out_js.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
