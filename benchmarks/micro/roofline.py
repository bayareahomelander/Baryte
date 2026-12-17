"""Hardware roofline calculator and Markdown reporter for SM 7.5 and SM 8.9."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RooflineSpec:
    """Hardware ceiling specification for roofline analysis."""

    device_name: str
    compute_major: int
    compute_minor: int
    multiprocessor_count: int
    l2_cache_bytes: int
    peak_dram_bw_gbps: float
    peak_fp16_tc_fp32_acc_tflops: float
    peak_fp32_tflops: float

    @property
    def ridge_point_flops_per_byte(self) -> float:
        if self.peak_dram_bw_gbps <= 0.0:
            return 0.0
        return (self.peak_fp16_tc_fp32_acc_tflops * 1e3) / self.peak_dram_bw_gbps


RTX_2080_TI_SPEC = RooflineSpec(
    device_name="NVIDIA GeForce RTX 2080 Ti",
    compute_major=7,
    compute_minor=5,
    multiprocessor_count=68,
    l2_cache_bytes=5767168,  # 5.5 MiB
    peak_dram_bw_gbps=616.0,
    peak_fp16_tc_fp32_acc_tflops=53.8,
    peak_fp32_tflops=13.45,
)

RTX_4050_LAPTOP_SPEC = RooflineSpec(
    device_name="NVIDIA GeForce RTX 4050 Laptop GPU",
    compute_major=8,
    compute_minor=9,
    multiprocessor_count=20,
    l2_cache_bytes=25165824,  # 24.0 MiB
    peak_dram_bw_gbps=192.02,
    peak_fp16_tc_fp32_acc_tflops=16.44,
    peak_fp32_tflops=8.22,
)


@dataclass(frozen=True)
class RooflineMetrics:
    """Evaluated roofline metrics for a single kernel execution."""

    achieved_bw_gbps: float
    pct_peak_dram_bw: float
    achieved_tflops: float
    pct_peak_tflops: float
    arithmetic_intensity: float
    ridge_point_flops_per_byte: float
    regime: str
    pct_roofline_ceiling: float


def evaluate_roofline(
    median_ms: float,
    bytes_moved: int,
    flops: float,
    spec: RooflineSpec,
) -> RooflineMetrics:
    """Evaluates achieved DRAM bandwidth, TFLOPS, and roofline regime."""
    if median_ms <= 0.0:
        raise ValueError(f"median_ms must be positive, got {median_ms}")
    if bytes_moved < 0 or flops < 0.0:
        raise ValueError("bytes_moved and flops must be non-negative")

    seconds = median_ms / 1000.0
    achieved_bw_gbps = (float(bytes_moved) / seconds) / 1e9
    pct_peak_dram_bw = (
        100.0 * achieved_bw_gbps / spec.peak_dram_bw_gbps
        if spec.peak_dram_bw_gbps > 0.0
        else 0.0
    )

    achieved_tflops = (float(flops) / seconds) / 1e12
    pct_peak_tflops = (
        100.0 * achieved_tflops / spec.peak_fp16_tc_fp32_acc_tflops
        if spec.peak_fp16_tc_fp32_acc_tflops > 0.0
        else 0.0
    )

    arithmetic_intensity = float(flops) / float(bytes_moved) if bytes_moved > 0 else 0.0
    ridge = spec.ridge_point_flops_per_byte

    if flops > 0.0 and ridge > 0.0 and arithmetic_intensity >= ridge:
        regime = "compute-bound"
        pct_roofline_ceiling = pct_peak_tflops
    else:
        regime = "memory-bound"
        pct_roofline_ceiling = pct_peak_dram_bw

    return RooflineMetrics(
        achieved_bw_gbps=achieved_bw_gbps,
        pct_peak_dram_bw=pct_peak_dram_bw,
        achieved_tflops=achieved_tflops,
        pct_peak_tflops=pct_peak_tflops,
        arithmetic_intensity=arithmetic_intensity,
        ridge_point_flops_per_byte=ridge,
        regime=regime,
        pct_roofline_ceiling=pct_roofline_ceiling,
    )


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Formats benchmark/roofline rows into a Markdown table."""
    headers = [
        "Benchmark",
        "Shape",
        "Median (ms)",
        "P95 (ms)",
        "BW (GB/s)",
        "% Peak BW",
        "TFLOPS",
        "Regs/Thr",
        "Occupancy %",
        "Regime",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r.get("name", "")),
                    str(r.get("shape", "")),
                    f"{float(r['median_ms']):.4f}" if "median_ms" in r else "-",
                    f"{float(r['p95_ms']):.4f}" if "p95_ms" in r else "-",
                    f"{float(r['achieved_bw_gbps']):.2f}" if "achieved_bw_gbps" in r else "-",
                    f"{float(r['pct_peak_dram_bw']):.2f}%" if "pct_peak_dram_bw" in r else "-",
                    f"{float(r['achieved_tflops']):.3f}" if "achieved_tflops" in r else "-",
                    str(r.get("registers_per_thread", "-")),
                    (
                        f"{float(r['occupancy_pct']):.2f}%"
                        if "occupancy_pct" in r and r["occupancy_pct"] is not None
                        else "-"
                    ),
                    str(r.get("regime", "-")),
                ]
            )
            + " |"
        )
    return "\n".join(lines)
