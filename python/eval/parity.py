"""Shared scale-aware numerical parity metrics and assertions against PyTorch/HF references."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ParityReport:
    """Summary metrics comparing an implementation tensor against a reference tensor."""

    max_abs_err: float
    mean_abs_err: float
    rmse: float
    max_token_rel_rmse: float
    cosine_sim: float
    kl_div: float | None
    num_elements: int
    all_finite: bool
    elem_tol_violations: int = 0
    max_elem_tol_ratio: float | None = None


def compute_parity(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    compute_kl: bool = False,
    rel_rmse_eps: float = 1e-6,
    atol: float | None = None,
    rtol: float | None = None,
) -> ParityReport:
    """Computes float64 scale-aware per-token and elementwise parity metrics."""
    if actual.shape != reference.shape:
        raise ValueError(
            f"Shape mismatch: actual={tuple(actual.shape)} vs reference={tuple(reference.shape)}"
        )
    if not math.isfinite(rel_rmse_eps) or rel_rmse_eps <= 0.0:
        raise ValueError(f"rel_rmse_eps must be finite and > 0, got {rel_rmse_eps}")
    if atol is not None and (not math.isfinite(atol) or atol < 0.0):
        raise ValueError(f"atol must be finite and >= 0, got {atol}")
    if rtol is not None and (not math.isfinite(rtol) or rtol < 0.0):
        raise ValueError(f"rtol must be finite and >= 0, got {rtol}")

    check_elem = (atol is not None) or (rtol is not None)
    num_elements = actual.numel()
    act = actual.detach().to(device="cpu", dtype=torch.float64)
    ref = reference.detach().to(device="cpu", dtype=torch.float64)

    all_finite = bool(torch.isfinite(act).all().item() and torch.isfinite(ref).all().item())
    if num_elements == 0:
        return ParityReport(
            max_abs_err=0.0,
            mean_abs_err=0.0,
            rmse=0.0,
            max_token_rel_rmse=0.0,
            cosine_sim=1.0,
            kl_div=0.0 if compute_kl else None,
            num_elements=0,
            all_finite=all_finite,
            elem_tol_violations=0,
            max_elem_tol_ratio=0.0 if check_elem else None,
        )

    if not all_finite:
        return ParityReport(
            max_abs_err=math.inf,
            mean_abs_err=math.inf,
            rmse=math.inf,
            max_token_rel_rmse=math.inf,
            cosine_sim=0.0,
            kl_div=math.inf if compute_kl else None,
            num_elements=num_elements,
            all_finite=False,
            elem_tol_violations=num_elements if check_elem else 0,
            max_elem_tol_ratio=math.inf if check_elem else None,
        )

    diff = act - ref
    abs_diff = diff.abs()
    max_abs_err = float(abs_diff.max().item())
    mean_abs_err = float(abs_diff.mean().item())
    rmse = float(torch.sqrt((diff * diff).mean()).item())

    # Per-token relative RMSE along the last dimension: max_t(rmse_t / max(rms_t, eps))
    if act.ndim <= 1:
        diff_2d = diff.reshape(1, -1)
        ref_2d = ref.reshape(1, -1)
    else:
        diff_2d = diff.reshape(-1, act.shape[-1])
        ref_2d = ref.reshape(-1, ref.shape[-1])
    rmse_t = torch.sqrt((diff_2d * diff_2d).mean(dim=-1))
    rms_t = torch.sqrt((ref_2d * ref_2d).mean(dim=-1))
    rel_rmse_t = rmse_t / torch.clamp(rms_t, min=rel_rmse_eps)
    max_token_rel_rmse = float(rel_rmse_t.max().item())

    elem_tol_violations = 0
    max_elem_tol_ratio: float | None = None
    if check_elem:
        eff_atol = 0.0 if atol is None else float(atol)
        eff_rtol = 0.0 if rtol is None else float(rtol)
        ref_scale = torch.maximum(ref_2d.abs(), rms_t.unsqueeze(-1))
        bound = eff_atol + eff_rtol * ref_scale
        abs_diff_2d = diff_2d.abs()
        elem_tol_violations = int((abs_diff_2d > bound).sum().item())
        zero_bound = bound == 0.0
        safe_bound = torch.where(zero_bound, torch.ones_like(bound), bound)
        ratio = torch.where(
            zero_bound,
            torch.where(
                abs_diff_2d == 0.0,
                torch.zeros_like(abs_diff_2d),
                torch.full_like(abs_diff_2d, math.inf),
            ),
            abs_diff_2d / safe_bound,
        )
        max_elem_tol_ratio = float(ratio.max().item())

    act_flat = act.reshape(-1)
    ref_flat = ref.reshape(-1)
    act_norm = float(torch.linalg.vector_norm(act_flat).item())
    ref_norm = float(torch.linalg.vector_norm(ref_flat).item())
    if act_norm == 0.0 and ref_norm == 0.0:
        cosine_sim = 1.0
    elif act_norm == 0.0 or ref_norm == 0.0:
        cosine_sim = 0.0
    else:
        cosine_sim = float((torch.dot(act_flat, ref_flat) / (act_norm * ref_norm)).item())

    kl_div: float | None = None
    if compute_kl:
        if act.ndim == 0 or act.shape[-1] == 0:
            raise ValueError("Cannot compute KL divergence on scalar or zero-width last dimension")
        log_p_ref = F.log_softmax(ref, dim=-1)
        log_p_act = F.log_softmax(act, dim=-1)
        p_ref = log_p_ref.exp()
        kl_per_token = (p_ref * (log_p_ref - log_p_act)).sum(dim=-1)
        kl_div = max(0.0, float(kl_per_token.mean().item()))

    return ParityReport(
        max_abs_err=max_abs_err,
        mean_abs_err=mean_abs_err,
        rmse=rmse,
        max_token_rel_rmse=max_token_rel_rmse,
        cosine_sim=cosine_sim,
        kl_div=kl_div,
        num_elements=num_elements,
        all_finite=all_finite,
        elem_tol_violations=elem_tol_violations,
        max_elem_tol_ratio=max_elem_tol_ratio,
    )


def assert_parity(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    atol: float = 1e-3,
    rtol: float = 2e-3,
    max_token_rel_rmse: float | None = 2e-3,
    rel_rmse_eps: float = 1e-6,
    min_cosine_sim: float = 0.9999,
    max_abs_tol: float | None = None,
    max_rmse: float | None = None,
    max_kl: float | None = None,
    compute_kl: bool = False,
    label: str = "",
) -> ParityReport:
    """Asserts scale-aware per-token and elementwise numerical parity against `reference`."""
    need_kl = compute_kl or (max_kl is not None)
    report = compute_parity(
        actual,
        reference,
        compute_kl=need_kl,
        rel_rmse_eps=rel_rmse_eps,
        atol=atol,
        rtol=rtol,
    )

    failures: list[str] = []
    if not report.all_finite:
        failures.append("non-finite values detected")
    if max_token_rel_rmse is not None and report.max_token_rel_rmse > max_token_rel_rmse:
        failures.append(
            f"max_token_rel_rmse={report.max_token_rel_rmse:.6g} > {max_token_rel_rmse:.6g}"
        )
    if report.elem_tol_violations > 0:
        failures.append(
            f"elem_tol_violations={report.elem_tol_violations} "
            f"(max_ratio={report.max_elem_tol_ratio:.6g} > 1 for atol={atol:.6g}, rtol={rtol:.6g})"
        )
    if max_abs_tol is not None and report.max_abs_err > max_abs_tol:
        failures.append(f"max_abs_err={report.max_abs_err:.6g} > {max_abs_tol:.6g}")
    if report.cosine_sim < min_cosine_sim:
        failures.append(f"cosine_sim={report.cosine_sim:.8f} < {min_cosine_sim:.8f}")
    if max_rmse is not None and report.rmse > max_rmse:
        failures.append(f"rmse={report.rmse:.6g} > {max_rmse:.6g}")
    if max_kl is not None and (report.kl_div is None or report.kl_div > max_kl):
        failures.append(f"kl_div={report.kl_div} > {max_kl:.6g}")

    if failures:
        prefix = f"[{label}] " if label else ""
        raise AssertionError(
            f"{prefix}Parity check failed ({'; '.join(failures)}). "
            f"Report: max_token_rel_rmse={report.max_token_rel_rmse:.6g}, "
            f"max_abs={report.max_abs_err:.6g}, mean_abs={report.mean_abs_err:.6g}, "
            f"rmse={report.rmse:.6g}, elem_violations={report.elem_tol_violations}, "
            f"cosine_sim={report.cosine_sim:.8f}, kl_div={report.kl_div}"
        )
    return report


def assert_fp16_parity(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    atol: float = 1e-3,
    rtol: float = 2e-3,
    max_token_rel_rmse: float | None = 2e-3,
    min_cosine_sim: float = 0.9999,
    **kwargs,
) -> ParityReport:
    """Standard Baryte scale-aware FP16 single-op parity gate."""
    return assert_parity(
        actual,
        reference,
        atol=atol,
        rtol=rtol,
        max_token_rel_rmse=max_token_rel_rmse,
        min_cosine_sim=min_cosine_sim,
        **kwargs,
    )


def assert_fp16_layer_parity(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    atol: float = 1e-3,
    rtol: float = 5e-3,
    max_token_rel_rmse: float | None = 2e-3,
    min_cosine_sim: float = 0.9999,
    **kwargs,
) -> ParityReport:
    """Standard Baryte scale-aware FP16 multi-layer chain parity gate."""
    return assert_parity(
        actual,
        reference,
        atol=atol,
        rtol=rtol,
        max_token_rel_rmse=max_token_rel_rmse,
        min_cosine_sim=min_cosine_sim,
        **kwargs,
    )


def assert_w4a16_parity(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    atol: float = 2e-3,
    rtol: float = 5e-3,
    max_token_rel_rmse: float | None = 3e-3,
    min_cosine_sim: float = 0.9998,
    **kwargs,
) -> ParityReport:
    """Standard Baryte scale-aware W4A16 parity gate."""
    return assert_parity(
        actual,
        reference,
        atol=atol,
        rtol=rtol,
        max_token_rel_rmse=max_token_rel_rmse,
        min_cosine_sim=min_cosine_sim,
        **kwargs,
    )


def top2_lowest_index(row: torch.Tensor) -> tuple[int, int]:
    """Returns the top-1 and top-2 indices of a 1-D tensor; the lowest index wins every tie.

    This matches Baryte's sampler and `torch.argmax`, which both return the first maximal index.
    """
    if row.dim() != 1 or row.numel() < 2:
        raise ValueError(f"top2_lowest_index needs a 1-D tensor with >= 2 elements, got {tuple(row.shape)}")
    if bool(torch.isnan(row).any()):
        raise ValueError("top2_lowest_index received NaN logits")
    idx = torch.arange(row.numel(), device=row.device)
    top1 = int(idx[row == row.max()][0].item())
    others = idx != top1
    top2 = int(idx[others & (row == row[others].max())][0].item())
    return top1, top2


def logit_elem_bound(reference_row: torch.Tensor, idx: int, *, atol: float, rtol: float) -> float:
    """Per-element bound `atol + rtol * max(|ref[idx]|, rms(ref))` that `assert_parity` enforces on one row."""
    ref = reference_row.double()
    rms = float(torch.sqrt((ref * ref).mean()).item())
    return atol + rtol * max(abs(float(ref[idx].item())), rms)


def _round_to_fp32(value: float) -> float:
    return float(torch.tensor(value, dtype=torch.float32).item())


def assert_greedy_parity(
    actual_ids: Sequence[int],
    actual_steps: Sequence[Mapping[str, Any]],
    actual_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    label: str = "",
) -> list[str]:
    """Checks a greedy rollout's top-2 diagnostics exactly and its agreement with a teacher-forced reference.

    `actual_steps[s]` holds the sampler's `top1_id`, `top1_logit`, `top2_id`, `top2_logit` and `margin` for
    step `s`. They must describe `actual_logits[s]` exactly in FP32 under the lowest-index tie rule (the CLI
    prints 9 significant digits, which round-trips FP32). `reference_logits` must come from the reference
    teacher-forced on `actual_ids`, so both rows of a step share one prefix, and both tensors must already
    pass `assert_parity` with the same `atol` and `rtol`.

    Every logit then lies within its elementwise bound, so a top-2 margin can move by at most the bound on
    the top-1 logit plus the larger bound on either runner-up. A greedy token can differ from the reference
    argmax only when the reference gap between the two tokens is within their combined bound: an FP16
    near-tie. Accepted near-tie flips are emitted as a `UserWarning` and returned.
    """
    num_steps = len(actual_ids)
    shapes_ok = (
        actual_logits.dim() == 2
        and actual_logits.shape == reference_logits.shape
        and len(actual_steps) == num_steps == actual_logits.shape[0]
    )
    if not shapes_ok:
        raise ValueError(
            f"assert_greedy_parity needs one step record and one [vocab] logit row per token: "
            f"{num_steps} ids, {len(actual_steps)} steps, logits {tuple(actual_logits.shape)} "
            f"vs reference {tuple(reference_logits.shape)}"
        )

    failures: list[str] = []
    near_ties: list[str] = []
    diag_lines: list[str] = []
    for s_idx in range(num_steps):
        a_tok = int(actual_ids[s_idx])
        step = actual_steps[s_idx]
        a_row = actual_logits[s_idx].float()
        r_row = reference_logits[s_idx].float()
        a1, a2 = top2_lowest_index(a_row)
        r1, r2 = top2_lowest_index(r_row)
        a_margin = float((a_row[a1] - a_row[a2]).item())
        r_margin = float((r_row[r1] - r_row[r2]).item())
        diag_lines.append(
            f"step={s_idx}: actual={a_tok} (top1={step['top1_id']}:{step['top1_logit']:.5f}, "
            f"top2={step['top2_id']}:{step['top2_logit']:.5f}, margin={step['margin']:.6f}) "
            f"vs reference={r1} (margin={r_margin:.6f})"
        )

        if (a_tok, int(step["top1_id"]), int(step["top2_id"])) != (a1, a1, a2):
            failures.append(
                f"step={s_idx}: sampler ids token={a_tok} top1={step['top1_id']} top2={step['top2_id']} "
                f"!= dumped-logit top-2 ({a1}, {a2})"
            )
        reported = tuple(_round_to_fp32(step[key]) for key in ("top1_logit", "top2_logit", "margin"))
        dumped = (float(a_row[a1].item()), float(a_row[a2].item()), a_margin)
        if reported != dumped:
            failures.append(f"step={s_idx}: sampler logits/margin {reported} != dumped logits {dumped}")

        def bound(i: int) -> float:
            return logit_elem_bound(r_row, i, atol=atol, rtol=rtol)

        if a_tok == r1:
            tol = bound(r1) + max(bound(r2), bound(a2))
            if abs(a_margin - r_margin) > tol:
                failures.append(
                    f"step={s_idx}: margin {a_margin:.6f} vs reference {r_margin:.6f} exceeds the "
                    f"parity-derived bound {tol:.6f}"
                )
        else:
            gap = float((r_row[r1] - r_row[a_tok]).item())
            tol = bound(r1) + bound(a_tok)
            if gap > tol:
                failures.append(
                    f"step={s_idx}: greedy mismatch outside the FP16 near-tie bound "
                    f"(reference gap {gap:.6f} > {tol:.6f})"
                )
            else:
                near_ties.append(
                    f"step={s_idx}: actual={a_tok} vs reference={r1}, reference gap {gap:.6f} <= "
                    f"bound {tol:.6f}"
                )

    prefix = f"[{label}] " if label else ""
    if failures:
        raise AssertionError(
            f"{prefix}Greedy parity check failed:\n"
            + "\n".join(failures)
            + "\nPer-step diagnostics:\n"
            + "\n".join(diag_lines)
        )
    if near_ties:
        warnings.warn(
            f"{prefix}accepted FP16 near-tie greedy flips:\n" + "\n".join(near_ties), stacklevel=2
        )
    return near_ties
