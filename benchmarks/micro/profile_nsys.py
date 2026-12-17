"""Nsight Systems (`nsys`) CLI wrapper for timeline and host-sync bubble analysis."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_nsys_binary() -> Path:
    """Finds the `nsys` executable on PATH or standard Windows NVIDIA installation paths."""
    for name in ("nsys", "nsys.exe"):
        resolved = shutil.which(name)
        if resolved:
            return Path(resolved)

    if sys.platform == "win32":
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        nvidia_root = Path(program_files) / "NVIDIA Corporation"
        if nvidia_root.is_dir():
            for pattern in (
                "Nsight Systems*/target-windows-x64/nsys.exe",
                "Nsight Compute*/host/target-windows-x64/nsys.exe",
            ):
                matches = sorted(nvidia_root.glob(pattern), reverse=True)
                for candidate in matches:
                    if candidate.is_file():
                        return candidate

    raise FileNotFoundError(
        "Could not locate Nsight Systems (`nsys`). Ensure it is on PATH or installed under NVIDIA Corporation."
    )


def _strip_double_dash(cmd: list[str]) -> list[str]:
    return cmd[1:] if cmd and cmd[0] == "--" else cmd


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Nsight Systems (`nsys profile`) on a Baryte command and verify output."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build/nsys_profile"),
        help="Output prefix path (`.nsys-rep` appended automatically if omitted)",
    )
    parser.add_argument(
        "--trace",
        type=str,
        default="cuda,nvtx",
        help="Trace domains (`--trace=...`)",
    )
    parser.add_argument(
        "--sample",
        choices=("none", "process-tree"),
        default="none",
        help="CPU sampling mode (default: none so non-admin Windows captures work cleanly)",
    )
    parser.add_argument(
        "--stats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate summary SQLite stats after capture",
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to profile after `--`")
    args = parser.parse_args()

    target_cmd = _strip_double_dash(args.cmd)
    if not target_cmd:
        parser.error("Provide a target command after `--`.")

    nsys_bin = find_nsys_binary()

    out_prefix = args.output
    if out_prefix.suffix == ".nsys-rep":
        rep_path = out_prefix
        out_prefix = out_prefix.with_suffix("")
    else:
        rep_path = out_prefix.with_suffix(".nsys-rep")

    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    nsys_cmd = [
        str(nsys_bin),
        "profile",
        f"--trace={args.trace}",
        f"--sample={args.sample}",
    ]
    if args.sample == "none":
        nsys_cmd.append("--cpuctxsw=none")
    nsys_cmd.extend(
        [
            "--force-overwrite=true",
            f"--stats={'true' if args.stats else 'false'}",
            "-o",
            str(out_prefix),
            *target_cmd,
        ]
    )
    res = subprocess.run(nsys_cmd, capture_output=True, text=True)
    if res.stdout:
        sys.stdout.write(res.stdout)
    if res.stderr:
        sys.stderr.write(res.stderr)
    if res.returncode != 0:
        combined = f"{res.stdout or ''}\n{res.stderr or ''}".lower()
        if sys.platform == "win32" and "requires administrator privileges" in combined:
            sys.stderr.write(
                "\nHint: On Windows, Nsight Systems (`nsys`) requires an elevated (Administrator) shell.\n"
            )
        return res.returncode

    if not rep_path.is_file() or rep_path.stat().st_size == 0:
        sys.stderr.write(f"Error: expected non-empty Nsight Systems report at {rep_path}\n")
        return 1

    print(f"\nSaved Nsight Systems report: {rep_path} ({rep_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
