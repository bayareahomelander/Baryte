"""Tests for D0.3 roofline calculator, Nsight wrappers, and copy bandwidth gate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.micro import profile_ncu, profile_nsys, roofline


def test_roofline_turing_and_ada() -> None:
    assert roofline.RTX_2080_TI_SPEC.peak_dram_bw_gbps == pytest.approx(616.0)
    assert roofline.RTX_4050_LAPTOP_SPEC.peak_dram_bw_gbps == pytest.approx(192.02)

    mem = roofline.evaluate_roofline(
        median_ms=1.0,
        bytes_moved=308_000_000,
        flops=0.0,
        spec=roofline.RTX_2080_TI_SPEC,
    )
    assert mem.regime == "memory-bound"
    assert mem.achieved_bw_gbps == pytest.approx(308.0, rel=1e-6)
    assert mem.pct_peak_dram_bw == pytest.approx(50.0, rel=1e-6)

    comp = roofline.evaluate_roofline(
        median_ms=1.0,
        bytes_moved=1_000_000,
        flops=200_000_000.0,
        spec=roofline.RTX_2080_TI_SPEC,
    )
    assert comp.regime == "compute-bound"
    assert comp.arithmetic_intensity == pytest.approx(200.0)

    md = roofline.format_markdown_table(
        [
            {
                "name": "copy_uint4_kernel",
                "shape": "64.0 MiB",
                "median_ms": 0.8,
                "p95_ms": 0.9,
                "achieved_bw_gbps": 160.0,
                "pct_peak_dram_bw": 83.3,
                "achieved_tflops": 0.0,
                "registers_per_thread": 16,
                "occupancy_pct": 85.0,
                "regime": "memory-bound",
            }
        ]
    )
    assert "copy_uint4_kernel" in md
    assert "160.00" in md


def test_parse_ncu_csv_sample() -> None:
    sample_csv = "\n".join(
        [
            "==PROF== Connected to process 1234",
            '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Section Name","Metric Name","Metric Unit","Metric Value"',
            '"0","1234","baryte_bench_copy.exe","127.0.0.1","copy_uint4_kernel","1","13","(256, 1, 1)","(640, 1, 1)","Command line profiler metrics","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","89.42"',
            '"0","1234","baryte_bench_copy.exe","127.0.0.1","copy_uint4_kernel","1","13","(256, 1, 1)","(640, 1, 1)","Command line profiler metrics","launch__registers_per_thread","register/thread","24"',
            '"0","1234","baryte_bench_copy.exe","127.0.0.1","copy_uint4_kernel","1","13","(256, 1, 1)","(640, 1, 1)","Command line profiler metrics","sm__warps_active.avg.pct_of_peak_sustained_active","%","91.10"',
        ]
    )
    records = profile_ncu.parse_ncu_csv(sample_csv)
    assert len(records) == 1
    rec = records[0]
    assert rec["kernel_name"] == "copy_uint4_kernel"
    assert rec["metrics"]["dram__throughput.avg.pct_of_peak_sustained_elapsed"] == pytest.approx(89.42)
    assert rec["metrics"]["launch__registers_per_thread"] == 24
    assert rec["metrics"]["sm__warps_active.avg.pct_of_peak_sustained_active"] == pytest.approx(91.10)

    md = profile_ncu.format_ncu_markdown(records)
    assert "`copy_uint4_kernel`" in md
    assert "89.42" in md


def test_nsight_binaries_discoverable() -> None:
    assert profile_ncu.find_ncu_binary().is_file()
    assert profile_nsys.find_nsys_binary().is_file()


def test_bench_copy_json_and_bandwidth_gate() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    bin_name = "baryte_bench_copy.exe" if sys.platform == "win32" else "baryte_bench_copy"
    exe = repo_root / "build" / bin_name
    if not exe.is_file():
        pytest.skip(f"Missing {exe}")

    proc = subprocess.run(
        [str(exe), "--mb", "32", "--warmup", "2", "--iters", "5", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert len(payload["results"]) == 2
    assert payload["pct_measured_peak_bw"] >= 85.0
