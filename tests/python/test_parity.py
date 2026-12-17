"""Tests for `eval.parity` scale-aware per-token metrics and threshold assertions."""

from __future__ import annotations

import math

import pytest
import torch

from eval.parity import (
    assert_fp16_layer_parity,
    assert_fp16_parity,
    assert_greedy_parity,
    assert_parity,
    assert_w4a16_parity,
    compute_parity,
    logit_elem_bound,
    top2_lowest_index,
)


def test_exact_match_and_kl() -> None:
    ref = torch.tensor([[1.0, 2.0, -0.5], [0.25, -1.5, 3.0]], dtype=torch.float16)
    report = assert_fp16_parity(ref.clone(), ref, compute_kl=True, max_kl=0.0)
    assert report.all_finite
    assert report.max_abs_err == 0.0
    assert report.mean_abs_err == 0.0
    assert report.rmse == 0.0
    assert report.max_token_rel_rmse == 0.0
    assert report.elem_tol_violations == 0
    assert report.cosine_sim == pytest.approx(1.0, abs=1e-12)
    assert report.kl_div == 0.0


def test_scale_aware_large_residual_and_tiny_block_outputs() -> None:
    # Realistic large residual magnitude (32.0, where 1 FP16 ULP = 0.03125), including a
    # zero-crossing channel (r=0.01) whose cancellation error scales with token rms_t:
    # fixed max_abs <= 1e-3 would fail, but scale-aware FP16 parity passes.
    ref_large = torch.full((4, 128), 32.0, dtype=torch.float32)
    ref_large[0, 0] = 0.01
    act_large = ref_large + 0.03125  # rel_rmse = 0.03125 / 32 = 9.77e-4 <= 2e-3
    report_large = assert_fp16_parity(act_large, ref_large, label="large_residual")
    assert report_large.max_abs_err == pytest.approx(0.03125)
    assert report_large.max_token_rel_rmse < 1e-3
    assert report_large.elem_tol_violations == 0

    # Tiny block output (rms = 1e-3) with 10% error (1e-4):
    # fixed max_abs <= 1e-3 would miss it, but per-token rel_rmse = 0.10 catches it.
    ref_tiny = torch.full((4, 128), 1e-3, dtype=torch.float32)
    act_tiny = ref_tiny * 1.10
    with pytest.raises(AssertionError, match="max_token_rel_rmse"):
        assert_fp16_parity(act_tiny, ref_tiny, label="tiny_block_10pct_err")


def test_per_token_outlier_and_elementwise_spike_caught() -> None:
    # 63 exact tokens + 1 token with 5% error -> cosine_sim stays > 0.9999,
    # yet per-token rel_rmse catches the corrupted token.
    ref = torch.ones((64, 128), dtype=torch.float32)
    act = ref.clone()
    act[37] *= 1.05
    rep = compute_parity(act, ref, atol=1e-3, rtol=2e-3)
    assert rep.cosine_sim > 0.9999
    assert rep.max_token_rel_rmse == pytest.approx(0.05, rel=1e-6)
    with pytest.raises(AssertionError, match="max_token_rel_rmse"):
        assert_fp16_layer_parity(act, ref)

    # Single element spike exceeding atol + rtol * |r| while token rel_rmse stays small.
    act_spike = ref.clone()
    act_spike[0, 0] += 0.01  # rel_rmse = 0.01 / sqrt(128) = 8.8e-4 <= 2e-3, but > 1e-3 + 2e-3*1
    with pytest.raises(AssertionError, match="elem_tol_violations"):
        assert_fp16_parity(act_spike, ref)

    # W4A16 tolerances allow 2.5e-3 rel error that FP16 rejects, and reject 5e-3.
    w4_ok = ref + 2.5e-3
    with pytest.raises(AssertionError, match="max_token_rel_rmse"):
        assert_fp16_parity(w4_ok, ref)
    assert_w4a16_parity(w4_ok, ref)
    with pytest.raises(AssertionError, match="max_token_rel_rmse"):
        assert_w4a16_parity(ref + 5e-3, ref)


def test_non_finite_rejected() -> None:
    ref = torch.zeros((4,), dtype=torch.float32)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad = torch.tensor([0.0, bad_val, 0.0, 0.0], dtype=torch.float32)
        with pytest.raises(AssertionError, match="non-finite"):
            assert_parity(bad, ref)
        with pytest.raises(AssertionError, match="non-finite"):
            assert_parity(ref, bad)


def test_analytical_kl_divergence() -> None:
    # Two-class logits [0, 0] -> p_ref = [0.5, 0.5]; [log(3), 0] -> p_act = [0.75, 0.25].
    # KL(p_ref || p_act) = 0.5 * ln(0.5 / 0.75) + 0.5 * ln(0.5 / 0.25) = 0.5 * ln(4 / 3).
    ref = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    act = torch.tensor([[math.log(3.0), 0.0]], dtype=torch.float64)
    report = compute_parity(act, ref, compute_kl=True)
    expected_kl = 0.5 * math.log(4.0 / 3.0)
    assert report.kl_div is not None
    assert report.kl_div == pytest.approx(expected_kl, rel=1e-12, abs=1e-12)


_GREEDY_TOL = {"atol": 2e-3, "rtol": 5e-3}


def _logit_rows(*rows: list[float], vocab: int = 16) -> torch.Tensor:
    """Stacks FP32 logit rows padded with -1.0, a value below every tested top-2 logit."""
    out = torch.full((len(rows), vocab), -1.0, dtype=torch.float32)
    for i, vals in enumerate(rows):
        out[i, : len(vals)] = torch.tensor(vals, dtype=torch.float32)
    return out


def _sampler_record(logits: torch.Tensor) -> tuple[list[int], list[dict[str, float]]]:
    """Greedy IDs and sampler-style top-2 records that describe each logit row exactly."""
    ids: list[int] = []
    steps: list[dict[str, float]] = []
    for row in logits:
        t1, t2 = top2_lowest_index(row)
        ids.append(t1)
        steps.append(
            {
                "top1_id": t1,
                "top1_logit": float(row[t1].item()),
                "top2_id": t2,
                "top2_logit": float(row[t2].item()),
                "margin": float((row[t1] - row[t2]).item()),
            }
        )
    return ids, steps


def test_top2_lowest_index_breaks_ties_to_lowest_index() -> None:
    assert top2_lowest_index(torch.tensor([2.0, 2.25, 2.25, -1.0])) == (1, 2)
    assert top2_lowest_index(torch.tensor([5.0, 3.0, 3.0, 5.0])) == (0, 3)
    assert top2_lowest_index(torch.tensor([1.0, float("-inf"), float("-inf")])) == (0, 1)
    with pytest.raises(ValueError, match="NaN"):
        top2_lowest_index(torch.tensor([1.0, float("nan")]))


def test_logit_elem_bound_matches_assert_parity_bound() -> None:
    # rms([3, 4]) = sqrt(12.5); the bound uses max(|ref|, rms) exactly like `compute_parity`.
    ref = torch.tensor([3.0, 4.0], dtype=torch.float32)
    rms = math.sqrt(12.5)
    assert logit_elem_bound(ref, 0, atol=1e-3, rtol=1e-2) == pytest.approx(1e-3 + 1e-2 * rms)
    assert logit_elem_bound(ref, 1, atol=1e-3, rtol=1e-2) == pytest.approx(1e-3 + 1e-2 * 4.0)


@pytest.mark.parametrize(
    ("actual", "reference"),
    [
        pytest.param([2.25, 2.0], [2.25, 2.0], id="identical"),
        # The SM75 mini-OLMoE case: the reference runner-up moved two FP16 ULPs (2^-8 at logits near 2).
        pytest.param([2.11328125, 2.03515625], [2.11328125, 2.0390625], id="two-ulp-margin-drift"),
        pytest.param([2.0, 2.25, 2.25], [2.0, 2.25, 2.25], id="lowest-index-tie"),
    ],
)
def test_greedy_parity_accepts_drift_within_parity_bound(
    actual: list[float], reference: list[float]
) -> None:
    act = _logit_rows(actual)
    ids, steps = _sampler_record(act)
    assert assert_greedy_parity(ids, steps, act, _logit_rows(reference), **_GREEDY_TOL) == []


def test_greedy_parity_accepts_and_reports_fp16_near_tie_flip() -> None:
    # The reference top-2 sit one FP16 ULP apart, so the actual run may legitimately pick either token.
    act = _logit_rows([2.24609375, 2.25])
    ids, steps = _sampler_record(act)
    with pytest.warns(UserWarning, match="near-tie"):
        near_ties = assert_greedy_parity(
            ids, steps, act, _logit_rows([2.25, 2.248046875]), **_GREEDY_TOL
        )
    assert len(near_ties) == 1


@pytest.mark.parametrize(
    ("actual", "reference", "match"),
    [
        pytest.param([2.0, 3.0], [3.0, 2.0], "outside the FP16 near-tie bound", id="greedy-mismatch"),
        pytest.param([3.0, 2.9], [3.0, 2.0], "exceeds the parity-derived bound", id="margin-drift"),
    ],
)
def test_greedy_parity_rejects_disagreement_beyond_parity_bound(
    actual: list[float], reference: list[float], match: str
) -> None:
    act = _logit_rows(actual)
    ids, steps = _sampler_record(act)
    with pytest.raises(AssertionError, match=match):
        assert_greedy_parity(ids, steps, act, _logit_rows(reference), **_GREEDY_TOL)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        pytest.param("margin", 0.25 + 2.0**-9, "sampler logits/margin", id="margin-off-by-one-ulp"),
        pytest.param("top2_logit", 2.0 + 2.0**-9, "sampler logits/margin", id="top2-logit"),
        pytest.param("top2_id", 2, "sampler ids", id="top2-id"),
    ],
)
def test_greedy_parity_requires_exact_sampler_diagnostics(
    field: str, value: float, match: str
) -> None:
    act = _logit_rows([2.25, 2.0, 2.0])
    ids, steps = _sampler_record(act)
    steps[0][field] = value
    with pytest.raises(AssertionError, match=match):
        assert_greedy_parity(ids, steps, act, act.clone(), **_GREEDY_TOL)


def test_greedy_parity_rejects_mismatched_lengths() -> None:
    act = _logit_rows([2.25, 2.0], [2.0, 1.0])
    ids, steps = _sampler_record(act)
    with pytest.raises(ValueError, match="one step record"):
        assert_greedy_parity(ids[:1], steps, act, act.clone(), **_GREEDY_TOL)
