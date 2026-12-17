"""Unit tests for D3.5 MoE routing sampler, exact router, cost formulas, and crossover analyzer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from benchmarks.micro import analyze_moe_crossover as analyzer
from benchmarks.micro import bench_moe_baselines as baselines

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OLMOE_AUDIT = _REPO_ROOT / "docs" / "profiling" / "olmoe_1b_7b_audit.json"
_QWEN3_AUDIT = _REPO_ROOT / "docs" / "profiling" / "qwen3_30b_a3b_audit.json"


def _has_baryte_ops() -> bool:
    try:
        import baryte_ops  # noqa: F401

        return True
    except Exception:
        return False


def _has_moe_w4a16_forward() -> bool:
    try:
        import baryte_ops

        return hasattr(baryte_ops, "moe_w4a16_forward")
    except Exception:
        return False


@pytest.mark.parametrize(
    "audit_path,layer_idx,expected_len,expected_skew",
    [
        (_OLMOE_AUDIT, 12, 64, 5.453022),
        (_OLMOE_AUDIT, 6, 64, 5.886296),
        (_OLMOE_AUDIT, 3, 64, 4.299222),
        (_QWEN3_AUDIT, 36, 128, 6.252515),
        (_QWEN3_AUDIT, 30, 128, 9.207400),
        (_QWEN3_AUDIT, 0, 128, 2.902954),
    ],
)
def test_load_audit_counts_and_without_replacement_sampling(
    audit_path: Path, layer_idx: int, expected_len: int, expected_skew: float
) -> None:
    counts = baselines.load_audit_expert_counts(audit_path, layer_idx)
    assert len(counts) == expected_len
    assert all(c >= 0 for c in counts)
    assert sum(counts) > 0 and sum(1 for c in counts if c > 0) >= 8
    skew = max(counts) / (sum(counts) / len(counts))
    assert skew == pytest.approx(expected_skew, rel=1e-4)

    zero_experts = {idx for idx, c in enumerate(counts) if c == 0}
    for num_tokens in (1, 16, 64):
        ids_a = baselines.sample_topk_without_replacement(counts, num_tokens, seed=3500 + layer_idx)
        ids_b = baselines.sample_topk_without_replacement(counts, num_tokens, seed=3500 + layer_idx)
        assert ids_a.shape == (num_tokens, 8)
        assert ids_a.dtype == torch.int32
        assert torch.equal(ids_a, ids_b)
        assert (ids_a >= 0).all() and (ids_a < expected_len).all()
        if zero_experts:
            assert all(int(eid) not in zero_experts for eid in ids_a.reshape(-1).tolist())
        # Every token must have 8 distinct experts (without replacement).
        sorted_ids = torch.sort(ids_a, dim=1).values
        assert (sorted_ids[:, 1:] > sorted_ids[:, :-1]).all()

    assert baselines.sample_topk_without_replacement(counts, 0, seed=1).shape == (0, 8)


@pytest.mark.parametrize("experts", [64, 128])
def test_zipf_and_collapse_monotonicity(experts: int) -> None:
    batch_size = 256
    skews = [0.0, 0.5, 1.0, 1.5, 2.0]
    tallest_vals: list[int] = []
    waste_vals: list[float] = []
    active_vals: list[int] = []

    for s in skews:
        ids = baselines.sample_topk_without_replacement(
            baselines.zipf_weights(experts, s), batch_size, seed=3600 + experts
        )
        stats = baselines.compute_routing_stats(ids, experts)
        tallest_vals.append(stats["tallest_bucket"])
        waste_vals.append(stats["pad_waste_ratio"])
        active_vals.append(stats["active_experts"])

    col_ids = baselines.make_collapse_targets(batch_size)
    col_stats = baselines.compute_routing_stats(col_ids, experts)
    assert col_stats["active_experts"] == 8
    assert col_stats["tallest_bucket"] == batch_size
    assert col_stats["mean_bucket"] == pytest.approx((8 * batch_size) / experts)
    assert col_stats["pad_waste_ratio"] == pytest.approx(experts / 8.0)

    # Tallest bucket and padding waste increase across s=0.0 -> 2.0 -> collapse.
    assert tallest_vals[0] < tallest_vals[2] < tallest_vals[-1] <= col_stats["tallest_bucket"]
    assert waste_vals[0] < waste_vals[2] < waste_vals[-1] <= col_stats["pad_waste_ratio"]
    assert active_vals[-1] <= active_vals[0]


@pytest.mark.parametrize("experts", [64, 128])
def test_exact_router_construction_fp64_and_fp16(experts: int) -> None:
    hidden = 2048
    tokens = 64
    w = baselines.zipf_weights(experts, 1.0)
    target_ids = baselines.sample_topk_without_replacement(w, tokens, seed=3550 + experts)
    x, router_w = baselines.build_exact_router_inputs(target_ids, experts, hidden, seed=3551 + experts)

    assert x.shape == (tokens, hidden) and x.dtype == torch.float16
    assert router_w.shape == (experts, hidden) and router_w.dtype == torch.float16
    # Verify non-zero-compressed construction: no all-zero 64-element cache-line chunks in router_w.
    chunks = router_w.view(experts, -1, 64)
    assert (chunks.abs().sum(dim=-1) > 0).all()

    logits_fp64 = (x.double() @ router_w.double().T).half()
    probs_fp64 = F.softmax(logits_fp64.float(), dim=-1)
    _, ids_fp64 = torch.topk(probs_fp64, 8, dim=-1, sorted=True)
    assert torch.equal(ids_fp64.int(), target_ids)

    logits_fp16 = (x.float() @ router_w.float().T).half()
    probs_fp16 = F.softmax(logits_fp16.float(), dim=-1)
    _, ids_fp16 = torch.topk(probs_fp16, 8, dim=-1, sorted=True)
    assert torch.equal(ids_fp16.int(), target_ids)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and _has_baryte_ops()),
    reason="CUDA and built baryte_ops extension required",
)
@pytest.mark.parametrize("experts,norm_topk", [(64, False), (128, True)])
def test_exact_router_matches_baryte_ops_cuda(experts: int, norm_topk: bool) -> None:
    import baryte_ops

    prev_reduced = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    try:
        tokens, hidden = 32, 2048
        target_ids = baselines.sample_topk_without_replacement(
            baselines.zipf_weights(experts, 1.5), tokens, seed=3560 + experts
        )
        x, router_w = baselines.build_exact_router_inputs(
            target_ids, experts, hidden, seed=3561 + experts, device="cuda"
        )
        w_baryte, ids_baryte, counts_baryte = baryte_ops.moe_router_topk(x, router_w, norm_topk)
        assert torch.equal(ids_baryte.cpu(), target_ids)

        logits_pt = F.linear(x, router_w)
        w_ref, ids_ref = baryte_ops.ref_topk_softmax(logits_pt, 8, norm_topk)
        assert torch.equal(ids_ref.cpu(), target_ids)
        torch.testing.assert_close(w_baryte, w_ref, rtol=1e-5, atol=1e-6)
        expected_counts = torch.bincount(target_ids.reshape(-1).cuda(), minlength=experts).int()
        assert torch.equal(counts_baryte, expected_counts)
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prev_reduced


def test_compulsory_bytes_and_useful_flops() -> None:
    # OLMoE: E=64, H=2048, I=1024, asym=False
    b_olmoe_1 = baselines.compulsory_bytes_moved(1, 64, 2048, 1024, 8, False)
    assert b_olmoe_1 == 4 * 2048 + 2 * 64 * 2048 + (8 * 3 * 2048 * 1024 * 132) // 256
    assert baselines.useful_flops(1, 64, 2048, 1024) == pytest.approx(
        2.0 * 64 * 2048 + 48.0 * 2048 * 1024
    )

    # Qwen3: E=128, H=2048, I=768, asym=True
    b_qwen_16 = baselines.compulsory_bytes_moved(16, 128, 2048, 768, 45, True)
    assert b_qwen_16 == 4 * 16 * 2048 + 2 * 128 * 2048 + (45 * 3 * 2048 * 768 * 133) // 256
    assert baselines.useful_flops(16, 128, 2048, 768) == pytest.approx(
        2.0 * 16 * 128 * 2048 + 48.0 * 16 * 2048 * 768
    )


@pytest.mark.parametrize("asym", [False, True])
def test_triton_w4a16_pack_roundtrip(asym: bool) -> None:
    n, k = 128, 256
    g = k // 128
    gen = torch.Generator(device="cpu").manual_seed(3570 + int(asym))
    q_nk = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.uint8)
    s_ng = (torch.rand((n, g), generator=gen) * 0.0025 + 0.0025).half()
    z_ng = torch.randint(5, 12, (n, g), generator=gen, dtype=torch.uint8) if asym else None

    q_pk, s_gn, z_gn = baselines.pack_triton_w4a16_weight(q_nk, s_ng, z_ng)
    assert q_pk.shape == (k // 8, n) and q_pk.dtype == torch.int32
    assert s_gn.shape == (g, n) and s_gn.dtype == torch.float16
    if asym:
        assert z_gn is not None and z_gn.shape == (g, n) and z_gn.dtype == torch.uint8
    else:
        assert z_gn is None

    # Unpack and compare exact dequantized FP16 matrix.
    shifts = (torch.arange(8, dtype=torch.int32) * 4).view(1, 8, 1)
    q_unpk = ((q_pk.unsqueeze(1) >> shifts) & 0xF).reshape(k, n)
    z_eff = z_gn.to(torch.int32) if z_gn is not None else torch.full((g, n), 8, dtype=torch.int32)
    w_reconstructed = (q_unpk.view(g, 128, n) - z_eff.unsqueeze(1)).half() * s_gn.unsqueeze(1)
    w_reconstructed = w_reconstructed.reshape(k, n).T

    z_ref = z_ng.to(torch.int32) if z_ng is not None else torch.full((n, g), 8, dtype=torch.int32)
    w_ref = (q_nk.to(torch.int32).view(n, g, 128) - z_ref.unsqueeze(-1)).half() * s_ng.unsqueeze(-1)
    w_ref = w_ref.reshape(n, k)
    assert torch.equal(w_reconstructed, w_ref)


def test_analyze_moe_crossover_tables_and_crossovers(tmp_path: Path) -> None:
    def make_case(
        model: str,
        suite: str,
        regime: str,
        b: int,
        method: str,
        median_ms: float,
        bw_gbps: float,
        tallest: int,
        pad_waste: float,
    ) -> dict[str, object]:
        return {
            "model": model,
            "experts": 64,
            "hidden": 2048,
            "intermediate": 1024,
            "asym": False,
            "norm_topk_prob": False,
            "suite": suite,
            "regime": regime,
            "batch_size": b,
            "active_experts": min(64, 8 * b),
            "tallest_bucket": tallest,
            "mean_bucket": (8.0 * b) / 64.0,
            "live_tiles": 16,
            "pad_waste_ratio": pad_waste,
            "method": method,
            "bytes_moved": 100_000_000,
            "flops": 1e11,
            "median_ms": median_ms,
            "p95_ms": median_ms * 1.05,
            "achieved_bw_gbps": bw_gbps,
            "pct_peak_dram_bw": 100.0 * bw_gbps / 192.02,
            "achieved_tflops": 1.0,
            "parity_max_rel_rmse": 1e-4,
            "parity_min_cos": 0.99999,
            "parity_ok": True,
        }

    # C++ fixture on SM89 with batch-size crossover between B=32 and B=64:
    # B=32: baryte=2.0, padded_fp16=3.0 (grouped wins); B=64: baryte=4.0, padded_fp16=3.0 (padded wins)
    # Linear crossover at exact B = 48.0!
    cpp_payload = {
        "device": {
            "name": "NVIDIA GeForce RTX 4050 Laptop GPU",
            "compute_major": 8,
            "compute_minor": 9,
            "sm_count": 20,
            "l2_cache_bytes": 25165824,
            "peak_dram_bw_gbps": 192.02,
            "peak_fp16_tc_fp32_acc_tflops": 16.44,
        },
        "read_controls": [
            {"label": "olmoe_start", "bytes": 67108864, "median_ms": 0.4, "p95_ms": 0.41, "achieved_bw_gbps": 168.0},
            {"label": "olmoe_end", "bytes": 67108864, "median_ms": 0.4, "p95_ms": 0.41, "achieved_bw_gbps": 160.0},
        ],
        "cases": [
            make_case("olmoe", "real", "real_L12_med", 32, "baryte_4stage_atomic", 1.8, 130.0, 24, 6.0),
            make_case("olmoe", "real", "real_L12_med", 32, "baryte_4stage_det", 2.0, 120.0, 24, 6.0),
            make_case("olmoe", "real", "real_L12_med", 32, "phase2_naive_w4a16", 6.0, 40.0, 24, 6.0),
            make_case("olmoe", "real", "real_L12_med", 32, "padded_w4a16", 5.0, 48.0, 24, 6.0),
            make_case("olmoe", "real", "real_L12_med", 32, "padded_batched_fp16", 3.0, 80.0, 24, 6.0),
            make_case("olmoe", "real", "real_L12_med", 64, "baryte_4stage_atomic", 3.8, 110.0, 48, 6.0),
            make_case("olmoe", "real", "real_L12_med", 64, "baryte_4stage_det", 4.0, 100.0, 48, 6.0),
            make_case("olmoe", "real", "real_L12_med", 64, "padded_batched_fp16", 3.0, 133.0, 48, 6.0),
            # Zipf skew crossover at B=64 between s=0.0 (padded wins) and s=1.0 (grouped wins) -> s*=0.5
            make_case("olmoe", "zipf", "zipf_s0.0", 64, "baryte_4stage_det", 4.0, 100.0, 12, 1.5),
            make_case("olmoe", "zipf", "zipf_s0.0", 64, "padded_batched_fp16", 3.0, 130.0, 12, 1.5),
            make_case("olmoe", "zipf", "zipf_s1.0", 64, "baryte_4stage_det", 4.0, 100.0, 40, 5.0),
            make_case("olmoe", "zipf", "zipf_s1.0", 64, "padded_batched_fp16", 5.0, 80.0, 40, 5.0),
        ],
    }

    # Python/Triton fixture on SM75
    py_payload = {
        "device": {
            "name": "NVIDIA GeForce RTX 2080 Ti",
            "compute_major": 7,
            "compute_minor": 5,
            "sm_count": 68,
            "l2_cache_bytes": 5767168,
            "peak_dram_bw_gbps": 616.0,
            "peak_fp16_tc_fp32_acc_tflops": 53.8,
        },
        "read_controls": [
            {"label": "olmoe_start", "bytes": 67108864, "median_ms": 0.12, "p95_ms": 0.13, "achieved_bw_gbps": 560.0},
            {"label": "olmoe_end", "bytes": 67108864, "median_ms": 0.12, "p95_ms": 0.13, "achieved_bw_gbps": 560.0},
        ],
        "cases": [
            make_case("olmoe", "real", "real_L12_med", 32, "baryte_ops_det", 1.0, 420.0, 24, 6.0),
            make_case("olmoe", "real", "real_L12_med", 32, "pytorch_eager_fp16", 8.0, 52.5, 24, 6.0),
            make_case("olmoe", "real", "real_L12_med", 32, "triton_w4a16_moe", 2.5, 168.0, 24, 6.0),
        ],
    }

    cpp_json = tmp_path / "sm89_cpp.json"
    py_json = tmp_path / "sm75_py.json"
    cpp_json.write_text(json.dumps(cpp_payload), encoding="utf-8")
    py_json.write_text(json.dumps(py_payload), encoding="utf-8")

    md_out = tmp_path / "summary.md"
    js_out = tmp_path / "summary.json"
    rc = analyzer.main([str(cpp_json), str(py_json), "--markdown-out", str(md_out), "--json-out", str(js_out)])
    assert rc == 0
    assert md_out.is_file()
    assert js_out.is_file()

    analysis = json.loads(js_out.read_text(encoding="utf-8"))
    # Verify read-control % calculation (mean of 168 & 160 = 164 GB/s)
    sm89_b32_det = next(
        c
        for c in analysis["cases"]
        if c["arch"] == "sm_89" and c["batch_size"] == 32 and c["method"] == "baryte_4stage_det"
    )
    assert sm89_b32_det["pct_read_ctrl_bw"] == pytest.approx(100.0 * 120.0 / 164.0)

    # Verify speedups
    sp_sm89_32 = next(
        r
        for r in analysis["speedups"]
        if r["arch"] == "sm_89" and r["regime"] == "real_L12_med" and r["batch_size"] == 32
    )
    assert sp_sm89_32["det_over_atomic"] == pytest.approx(2.0 / 1.8)
    assert sp_sm89_32["phase2_over_baryte_det"] == pytest.approx(3.0)
    assert sp_sm89_32["padded_w4a16_over_baryte_det"] == pytest.approx(2.5)
    assert sp_sm89_32["padded_fp16_over_baryte_det"] == pytest.approx(1.5)

    sp_sm75_32 = next(
        r
        for r in analysis["speedups"]
        if r["arch"] == "sm_75" and r["regime"] == "real_L12_med" and r["batch_size"] == 32
    )
    assert sp_sm75_32["pytorch_eager_over_baryte_det"] == pytest.approx(8.0)
    assert sp_sm75_32["triton_over_baryte_det"] == pytest.approx(2.5)

    # Verify batch-size crossover at B=48.0
    b_cross = next(
        x
        for x in analysis["batch_crossovers"]
        if x["arch"] == "sm_89"
        and x["regime"] == "real_L12_med"
        and x["grouped_method"] == "baryte_4stage_det"
        and x["padded_method"] == "padded_batched_fp16"
    )
    assert b_cross["status"] == "padded_overtakes_grouped"
    assert b_cross["crossings"][0]["bracket"] == [32.0, 64.0]
    assert b_cross["crossings"][0]["cross_value"] == pytest.approx(48.0)
    assert b_cross["crossings"][0]["interpolated_tallest_bucket"] == pytest.approx(36.0)

    # Verify Zipf skew crossover at s=0.5
    z_cross = next(
        x
        for x in analysis["zipf_crossovers"]
        if x["arch"] == "sm_89"
        and x["batch_size"] == 64
        and x["grouped_method"] == "baryte_4stage_det"
        and x["padded_method"] == "padded_batched_fp16"
    )
    assert z_cross["status"] == "grouped_overtakes_padded"
    assert z_cross["crossings"][0]["bracket"] == [0.0, 1.0]
    assert z_cross["crossings"][0]["cross_value"] == pytest.approx(0.5)

    md_text = md_out.read_text(encoding="utf-8")
    assert "Grouped-vs-Padded Batch-Size Crossovers" in md_text
    assert "Grouped-vs-Padded Zipf-Skew Crossovers" in md_text
    assert "`baryte_4stage_det`" in md_text
    assert "`triton_w4a16_moe`" in md_text


def test_analyzer_tie_and_mismatch_edge_cases() -> None:
    def pt(x: float, g_ms: float, p_ms: float, active: int = 16, tallest: int = 8):
        g = {
            "median_ms": g_ms,
            "tallest_bucket": tallest,
            "pad_waste_ratio": 2.0,
            "active_experts": active,
        }
        p = {
            "median_ms": p_ms,
            "tallest_bucket": tallest,
            "pad_waste_ratio": 2.0,
            "active_experts": active,
        }
        return (x, g, p)

    # Consecutive zero ties must not emit a bogus crossing at x=1; flat zero -> tied.
    flat_zero = analyzer._find_1d_crossovers([pt(1, 2.0, 2.0), pt(2, 2.0, 2.0), pt(4, 2.0, 2.0)], "batch_size")
    assert flat_zero["status"] == "tied"
    assert flat_zero["crossings"] == []

    # Consecutive zero ties followed by drop emits crossing at x=2, not x=1.
    delayed = analyzer._find_1d_crossovers([pt(1, 2.0, 2.0), pt(2, 2.0, 2.0), pt(4, 3.0, 2.0)], "batch_size")
    assert delayed["status"] == "padded_overtakes_grouped"
    assert len(delayed["crossings"]) == 1
    assert delayed["crossings"][0]["cross_value"] == 2.0

    # Trailing zero tie emits crossing at x=4.
    trailing = analyzer._find_1d_crossovers([pt(1, 1.0, 2.0), pt(4, 2.0, 2.0)], "batch_size")
    assert trailing["status"] == "padded_overtakes_grouped"
    assert len(trailing["crossings"]) == 1
    assert trailing["crossings"][0]["cross_value"] == 4.0

    # Mismatched routing stats across merged methods must fail loudly.
    bad_cases = [
        {
            "arch": "sm_89",
            "model": "olmoe",
            "suite": "real",
            "regime": "real_L12_med",
            "batch_size": 16,
            "method": "baryte_4stage_det",
            "median_ms": 1.0,
            "active_experts": 40,
            "tallest_bucket": 10,
            "pad_waste_ratio": 5.0,
        },
        {
            "arch": "sm_89",
            "model": "olmoe",
            "suite": "real",
            "regime": "real_L12_med",
            "batch_size": 16,
            "method": "baryte_ops_det",
            "median_ms": 1.0,
            "active_experts": 42,
            "tallest_bucket": 11,
            "pad_waste_ratio": 5.5,
        },
    ]
    with pytest.raises(ValueError, match="mismatched routing stats"):
        analyzer.compute_speedup_records(bad_cases)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and _has_moe_w4a16_forward()),
    reason="CUDA and built baryte_ops.moe_w4a16_forward required",
)
def test_smoke_baseline_suite_with_moe_w4a16_forward(tmp_path: Path) -> None:
    out_json = tmp_path / "smoke.json"
    rc = baselines.main(
        [
            "--model",
            "olmoe",
            "--suite",
            "real",
            "--smoke",
            "--no-triton",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload["read_controls"]) == 2
    assert len(payload["cases"]) > 0
    assert all(c["parity_ok"] for c in payload["cases"])
