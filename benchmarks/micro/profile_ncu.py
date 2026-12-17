"""Nsight Compute (`ncu`) CLI wrapper and CSV parser for Baryte kernels."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_METRICS = (
    "gpu__time_duration.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "launch__registers_per_thread",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem",
)


def find_ncu_binary() -> Path:
    """Finds the `ncu` executable on PATH or standard Windows NVIDIA installation paths."""
    for name in ("ncu", "ncu.bat", "ncu.exe"):
        resolved = shutil.which(name)
        if resolved:
            return Path(resolved)

    if sys.platform == "win32":
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        nvidia_root = Path(program_files) / "NVIDIA Corporation"
        if nvidia_root.is_dir():
            for install_dir in sorted(nvidia_root.glob("Nsight Compute*"), reverse=True):
                for candidate in (
                    install_dir / "ncu.bat",
                    install_dir / "ncu.exe",
                    install_dir / "target" / "windows-desktop-win7-x64" / "ncu.exe",
                ):
                    if candidate.is_file():
                        return candidate

    raise FileNotFoundError(
        "Could not locate Nsight Compute (`ncu`). Ensure it is on PATH or installed under NVIDIA Corporation."
    )


def _parse_numeric(raw_value: str) -> int | float | str:
    cleaned = raw_value.strip().replace(",", "")
    if not cleaned:
        return ""
    try:
        if "." not in cleaned and "e" not in cleaned.lower():
            return int(cleaned)
        return float(cleaned)
    except ValueError:
        return raw_value.strip()


def parse_ncu_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parses `ncu --csv` output into one record per profiled kernel launch."""
    lines = csv_text.splitlines()
    header_idx = None
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith('"ID",') or stripped.startswith("ID,"):
            header_idx = idx
            break
    if header_idx is None:
        return []

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for row in reader:
        launch_id = (row.get("ID") or "").strip()
        kernel_name = (row.get("Kernel Name") or "").strip()
        block_size = (row.get("Block Size") or "").strip()
        grid_size = (row.get("Grid Size") or "").strip()
        metric_name = (row.get("Metric Name") or "").strip()
        metric_unit = (row.get("Metric Unit") or "").strip()
        metric_val = _parse_numeric(row.get("Metric Value") or "")

        if not kernel_name or not metric_name:
            continue

        key = (launch_id, kernel_name, block_size, grid_size)
        if key not in grouped:
            grouped[key] = {
                "id": _parse_numeric(launch_id),
                "kernel_name": kernel_name,
                "block_size": block_size,
                "grid_size": grid_size,
                "metrics": {},
                "units": {},
            }
        grouped[key]["metrics"][metric_name] = metric_val
        grouped[key]["units"][metric_name] = metric_unit

    return list(grouped.values())


def format_ncu_markdown(records: list[dict[str, Any]]) -> str:
    """Formats parsed `ncu` kernel records into a concise Markdown summary table."""
    if not records:
        return "_No kernel records parsed from ncu CSV output._"

    lines = [
        "| ID | Kernel | Grid | Block | Duration | DRAM % Peak | SM % Peak | Regs/Thr | Occupancy % |",
        "| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rec in records:
        m = rec["metrics"]
        u = rec["units"]
        dur = m.get("gpu__time_duration.sum", "-")
        dur_unit = u.get("gpu__time_duration.sum", "")
        dur_str = f"{dur} {dur_unit}".strip() if dur != "-" else "-"
        dram_pct = m.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", "-")
        sm_pct = m.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", "-")
        regs = m.get("launch__registers_per_thread", "-")
        occ = m.get("sm__warps_active.avg.pct_of_peak_sustained_active", "-")
        lines.append(
            f"| {rec['id']} | `{rec['kernel_name']}` | {rec['grid_size']} | {rec['block_size']} | "
            f"{dur_str} | {dram_pct} | {sm_pct} | {regs} | {occ} |"
        )
    return "\n".join(lines)


def _strip_double_dash(cmd: list[str]) -> list[str]:
    return cmd[1:] if cmd and cmd[0] == "--" else cmd


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Nsight Compute (`ncu`) on a Baryte binary/command and summarize metrics."
    )
    parser.add_argument("--kernel-name", type=str, default=None, help="Regex/name filter (`-k`)")
    parser.add_argument("--launch-skip", type=int, default=0, help="Launches to skip (`-s`)")
    parser.add_argument("--launch-count", type=int, default=None, help="Launches to profile (`-c`)")
    parser.add_argument(
        "--metrics",
        type=str,
        default=",".join(DEFAULT_METRICS),
        help="Comma-separated ncu metrics list",
    )
    parser.add_argument(
        "--output-rep",
        type=Path,
        default=None,
        help="Optional `.ncu-rep` output path; exports CSV via `ncu --import` after capture",
    )
    parser.add_argument("--csv-out", type=Path, default=None, help="Optional raw CSV output path")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional parsed JSON output path")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to profile after `--`")
    args = parser.parse_args()

    target_cmd = _strip_double_dash(args.cmd)
    if not target_cmd:
        parser.error("Provide a target command after `--`.")

    ncu_bin = find_ncu_binary()
    common_flags = ["--metrics", args.metrics, "--launch-skip", str(args.launch_skip)]
    if args.kernel_name:
        common_flags.extend(["--kernel-name", args.kernel_name])
    if args.launch_count is not None:
        common_flags.extend(["--launch-count", str(args.launch_count)])

    if args.output_rep is not None:
        rep_path = args.output_rep
        if rep_path.suffix != ".ncu-rep":
            rep_path = rep_path.with_suffix(".ncu-rep")
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_stem = rep_path.with_suffix("")

        capture_cmd = [str(ncu_bin), "-f", "-o", str(rep_stem), *common_flags, *target_cmd]
        capture = subprocess.run(capture_cmd, capture_output=True, text=True)
        if capture.returncode != 0:
            sys.stdout.write(capture.stdout)
            sys.stderr.write(capture.stderr)
            return capture.returncode

        if not rep_path.is_file() or rep_path.stat().st_size == 0:
            sys.stderr.write(f"Error: expected non-empty report at {rep_path}\n")
            return 1

        export_cmd = [str(ncu_bin), "--import", str(rep_path), "--csv"]
        exported = subprocess.run(export_cmd, capture_output=True, text=True)
        if exported.returncode != 0:
            sys.stdout.write(exported.stdout)
            sys.stderr.write(exported.stderr)
            return exported.returncode
        csv_text = exported.stdout
    else:
        run_cmd = [str(ncu_bin), "--csv", *common_flags, *target_cmd]
        res = subprocess.run(run_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            sys.stdout.write(res.stdout)
            sys.stderr.write(res.stderr)
            return res.returncode
        csv_text = res.stdout

    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        args.csv_out.write_text(csv_text, encoding="utf-8")

    records = parse_ncu_csv(csv_text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    print(format_ncu_markdown(records))
    if args.output_rep is not None:
        print(f"\nSaved Nsight Compute report: {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
