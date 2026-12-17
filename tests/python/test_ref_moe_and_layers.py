"""PyTorch parity, opcheck, validation, and C++20 TransformerLayer tests for D1.4."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

import baryte_ops
from eval.parity import assert_fp16_parity
from tools.generate_mini_moe import (
    _init_deterministic_fp16_weights,
    build_preset_model,
    generate_mini_moe_fixture,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required for MoE and layer tests"
)


def _rand_f16(
    shape: tuple[int, ...],
    *,
    seed: int = 42,
    low: float = -0.5,
    high: float = 0.5,
) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (
        low + (high - low) * torch.rand(shape, device="cuda", dtype=torch.float32, generator=gen)
    ).to(torch.float16)


def _verify_layers_bin_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    bin_name = "baryte_verify_layers.exe" if sys.platform == "win32" else "baryte_verify_layers"
    candidates = [
        repo_root / "build" / bin_name,
        repo_root / "build" / "Release" / bin_name,
        repo_root / "build" / "Debug" / bin_name,
    ]
    for exe in candidates:
        if exe.is_file():
            return exe
    pytest.skip(f"Missing {bin_name}; build `baryte_verify_layers` first")


def _ref_topk_softmax_torch(
    router_logits: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    probs = F.softmax(router_logits.float(), dim=-1)
    sorted_probs, sorted_ids = torch.sort(probs, dim=-1, descending=True, stable=True)
    weights = sorted_probs[..., :top_k]
    ids = sorted_ids[..., :top_k]
    if norm_topk_prob:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids.to(torch.int32)


def _ref_moe_torch(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
) -> torch.Tensor:
    orig_shape = hidden_states.shape
    h_dim = orig_shape[-1]
    x = hidden_states.reshape(-1, h_dim)
    num_tokens = x.shape[0]
    if num_tokens == 0:
        return torch.empty_like(hidden_states)

    router_logits = F.linear(x, router_weight)
    topk_weights, topk_ids = _ref_topk_softmax_torch(router_logits, top_k, norm_topk_prob)

    out = torch.zeros((num_tokens, h_dim), dtype=torch.float32, device=x.device)
    num_experts = w_gate.shape[0]
    for expert_idx in range(num_experts):
        token_mask = topk_ids == expert_idx
        if not token_mask.any():
            continue
        tok_indices, slot_indices = torch.where(token_mask)
        x_e = x[tok_indices]
        gate = F.linear(x_e, w_gate[expert_idx])
        up = F.linear(x_e, w_up[expert_idx])
        act = (F.silu(gate.float()) * up.float()).to(torch.float16)
        down = F.linear(act, w_down[expert_idx]).float()
        w = topk_weights[tok_indices, slot_indices].unsqueeze(-1)
        out.index_add_(0, tok_indices, down * w)

    return out.to(torch.float16).reshape(orig_shape)


# ---------------------------------------------------------------------------
# 1. ref_topk_softmax tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 33])
@pytest.mark.parametrize("num_experts", [4, 16, 17, 64, 128, 257])
@pytest.mark.parametrize("top_k_req", [1, 4, 8, -1])
@pytest.mark.parametrize("norm_topk_prob", [False, True])
def test_ref_topk_softmax_parity(
    num_tokens: int,
    num_experts: int,
    top_k_req: int,
    norm_topk_prob: bool,
) -> None:
    top_k = num_experts if top_k_req == -1 else top_k_req
    if top_k > num_experts:
        pytest.skip("top_k > num_experts")

    # Use distinct values to avoid random ties in FP16
    logits = _rand_f16((num_tokens, num_experts), seed=100 + num_tokens + num_experts, low=-4.0, high=4.0)
    if num_tokens > 0:
        offsets = torch.linspace(0.0, 0.25, num_experts, device="cuda", dtype=torch.float16)
        logits = (logits + offsets.unsqueeze(0)).contiguous()

    actual_w, actual_ids = baryte_ops.ref_topk_softmax(logits, top_k, norm_topk_prob=norm_topk_prob)
    ref_w, ref_ids = _ref_topk_softmax_torch(logits, top_k, norm_topk_prob)

    assert actual_w.shape == (num_tokens, top_k)
    assert actual_ids.shape == (num_tokens, top_k)
    assert actual_w.dtype == torch.float32
    assert actual_ids.dtype == torch.int32

    if num_tokens > 0:
        assert torch.equal(actual_ids, ref_ids)
        torch.testing.assert_close(actual_w, ref_w, atol=1e-5, rtol=1e-5)


def test_ref_topk_softmax_3d_noncontig_extreme_and_ties() -> None:
    # 3D [B, S, E] + non-contiguous sliced input
    base = _rand_f16((2, 5, 20), seed=201, low=-3.0, high=3.0)
    logits_nc = base[:, :, ::2]  # [2, 5, 10], non-contiguous
    assert not logits_nc.is_contiguous()
    actual_w, actual_ids = baryte_ops.ref_topk_softmax(logits_nc, 4, True)
    ref_w, ref_ids = _ref_topk_softmax_torch(logits_nc.contiguous(), 4, True)
    assert actual_w.shape == (2, 5, 4)
    assert actual_ids.shape == (2, 5, 4)
    assert torch.equal(actual_ids, ref_ids)
    torch.testing.assert_close(actual_w, ref_w, atol=1e-5, rtol=1e-5)

    # Extreme logits (+/-50.0) overflow safety
    extreme = torch.tensor(
        [[-50.0, 50.0, 49.0, -50.0, 0.0], [50.0, 50.0, -50.0, -50.0, 50.0]],
        device="cuda",
        dtype=torch.float16,
    )
    ext_w, ext_ids = baryte_ops.ref_topk_softmax(extreme, 3, norm_topk_prob=True)
    assert torch.isfinite(ext_w).all()
    ref_ext_w, ref_ext_ids = _ref_topk_softmax_torch(extreme, 3, True)
    assert torch.equal(ext_ids, ref_ext_ids)
    torch.testing.assert_close(ext_w, ref_ext_w, atol=1e-5, rtol=1e-5)

    # Exact ties: deterministic smallest-index tie-breaking
    tied = torch.tensor(
        [
            [1.0, 2.0, 2.0, 2.0, 0.5, 2.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        device="cuda",
        dtype=torch.float16,
    )
    tie_w, tie_ids = baryte_ops.ref_topk_softmax(tied, 3, norm_topk_prob=False)
    expected_ids = torch.tensor([[1, 2, 3], [0, 1, 2]], device="cuda", dtype=torch.int32)
    assert torch.equal(tie_ids, expected_ids)
    assert torch.isfinite(tie_w).all()


def test_ref_topk_softmax_validation_and_opcheck() -> None:
    logits = _rand_f16((3, 8), seed=301)
    torch.library.opcheck(torch.ops.baryte.ref_topk_softmax, (logits, 4, False))
    torch.library.opcheck(torch.ops.baryte.ref_topk_softmax, (logits.unsqueeze(0), 2, True))

    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_topk_softmax(logits.cpu(), 4)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_topk_softmax(logits.float(), 4)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_topk_softmax(logits[0], 4)  # 1D
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_topk_softmax(logits, 0)  # top_k < 1
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_topk_softmax(logits, 9)  # top_k > E


@pytest.mark.parametrize("num_experts", [64, 4100])
@pytest.mark.parametrize("norm_topk_prob", [False, True])
def test_ref_topk_softmax_nan_inf_and_neg_inf_masking(
    num_experts: int, norm_topk_prob: bool
) -> None:
    top_k = 4
    logits = torch.zeros((4, num_experts), device="cuda", dtype=torch.float16)
    logits[0, num_experts - 1] = float("nan")
    logits[1, 7] = float("inf")
    logits[2, :] = float("-inf")
    logits[3, :] = float("-inf")
    logits[3, 5] = 1.0
    logits[3, 19] = 2.0

    actual_w, actual_ids = baryte_ops.ref_topk_softmax(
        logits, top_k, norm_topk_prob=norm_topk_prob
    )
    ref_w, ref_ids = _ref_topk_softmax_torch(logits, top_k, norm_topk_prob)

    # Rows 0 (NaN), 1 (+inf), 2 (all -inf): all weights must be NaN; IDs valid [0..top_k-1].
    assert torch.isnan(actual_w[:3]).all()
    assert torch.isnan(ref_w[:3]).all()
    expected_nan_ids = torch.arange(top_k, device="cuda", dtype=torch.int32).unsqueeze(0).expand(3, -1)
    assert torch.equal(actual_ids[:3], expected_nan_ids)

    # Row 3 (-inf + finite): finite exact softmax matching PyTorch.
    assert torch.isfinite(actual_w[3]).all()
    assert torch.equal(actual_ids[3], ref_ids[3])
    torch.testing.assert_close(actual_w[3], ref_w[3], atol=1e-5, rtol=1e-5)


def test_ref_moe_fp16_propagates_nan() -> None:
    x = _rand_f16((3, 32), seed=610)
    x[1, 5] = float("nan")
    rw = _rand_f16((8, 32), seed=611)
    wg = _rand_f16((8, 16, 32), seed=612)
    wu = _rand_f16((8, 16, 32), seed=613)
    wd = _rand_f16((8, 32, 16), seed=614)
    out = baryte_ops.ref_moe_fp16(x, rw, wg, wu, wd, top_k=2, norm_topk_prob=True)
    assert torch.isfinite(out[0]).all()
    assert torch.isnan(out[1]).all()
    assert torch.isfinite(out[2]).all()


# ---------------------------------------------------------------------------
# 2. ref_moe_fp16 tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [0, 1, 8, 37])
@pytest.mark.parametrize("norm_topk_prob", [False, True])
def test_ref_moe_fp16_parity(num_tokens: int, norm_topk_prob: bool) -> None:
    h_dim, i_dim, num_experts, top_k = 64, 48, 8, 4
    x = _rand_f16((num_tokens, h_dim), seed=400 + num_tokens)
    rw = _rand_f16((num_experts, h_dim), seed=401)
    wg = _rand_f16((num_experts, i_dim, h_dim), seed=402)
    wu = _rand_f16((num_experts, i_dim, h_dim), seed=403)
    wd = _rand_f16((num_experts, h_dim, i_dim), seed=404)

    out = baryte_ops.ref_moe_fp16(x, rw, wg, wu, wd, top_k, norm_topk_prob=norm_topk_prob)
    assert out.shape == x.shape
    assert out.dtype == torch.float16

    if num_tokens > 0:
        ref = _ref_moe_torch(x, rw, wg, wu, wd, top_k, norm_topk_prob)
        assert_fp16_parity(out, ref, label=f"ref_moe(T={num_tokens},norm={norm_topk_prob})")


def test_ref_moe_fp16_3d_odd_collapse_and_noncontig() -> None:
    # 3D [B, S, H] with odd shapes (H=131, I=97, E=13, top_k=5)
    b, s, h_dim, i_dim, num_experts, top_k = 2, 5, 131, 97, 13, 5
    x = _rand_f16((b, s, h_dim), seed=501)
    rw = _rand_f16((num_experts, h_dim), seed=502)
    wg = _rand_f16((num_experts, i_dim, h_dim), seed=503)
    wu = _rand_f16((num_experts, i_dim, h_dim), seed=504)
    wd = _rand_f16((num_experts, h_dim, i_dim), seed=505)

    out = baryte_ops.ref_moe_fp16(x, rw, wg, wu, wd, top_k, True)
    ref = _ref_moe_torch(x, rw, wg, wu, wd, top_k, True)
    assert out.shape == (b, s, h_dim)
    assert_fp16_parity(out, ref, label="ref_moe_3d_odd")

    # Single-expert collapse (100% of tokens route to expert 3)
    x_col = _rand_f16((12, h_dim), seed=506).abs() + 0.1
    rw_col = torch.full((num_experts, h_dim), -1.0, device="cuda", dtype=torch.float16)
    rw_col[3].fill_(2.0)
    out_col = baryte_ops.ref_moe_fp16(x_col, rw_col, wg, wu, wd, 1, norm_topk_prob=False)
    ref_col = _ref_moe_torch(x_col, rw_col, wg, wu, wd, 1, False)
    assert_fp16_parity(out_col, ref_col, label="ref_moe_collapse")

    # Non-contiguous inputs
    x_nc = _rand_f16((s, b, h_dim), seed=507).transpose(0, 1)
    assert not x_nc.is_contiguous()
    out_nc = baryte_ops.ref_moe_fp16(x_nc, rw, wg, wu, wd, top_k, norm_topk_prob=False)
    ref_nc = _ref_moe_torch(x_nc.contiguous(), rw, wg, wu, wd, top_k, False)
    assert out_nc.is_contiguous()
    assert_fp16_parity(out_nc, ref_nc, label="ref_moe_nc")


def test_ref_moe_fp16_validation_and_opcheck() -> None:
    x = _rand_f16((4, 32), seed=601)
    rw = _rand_f16((6, 32), seed=602)
    wg = _rand_f16((6, 16, 32), seed=603)
    wu = _rand_f16((6, 16, 32), seed=604)
    wd = _rand_f16((6, 32, 16), seed=605)

    torch.library.opcheck(torch.ops.baryte.ref_moe_fp16, (x, rw, wg, wu, wd, 2, False))
    torch.library.opcheck(torch.ops.baryte.ref_moe_fp16, (x.unsqueeze(0), rw, wg, wu, wd, 3, True))

    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_moe_fp16(x.cpu(), rw.cpu(), wg.cpu(), wu.cpu(), wd.cpu(), 2)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_moe_fp16(x.float(), rw.float(), wg.float(), wu.float(), wd.float(), 2)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_moe_fp16(x[0], rw, wg, wu, wd, 2)  # 1D hidden_states
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_moe_fp16(x, rw[:, :16], wg, wu, wd, 2)  # router H mismatch
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_moe_fp16(x, rw, wg, wu[:, :8, :], wd, 2)  # w_up I mismatch
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_moe_fp16(x, rw, wg, wu, wd[:, :, :8], 2)  # w_down I mismatch
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_moe_fp16(x, rw, wg, wu, wd, 0)  # top_k < 1
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_moe_fp16(x, rw, wg, wu, wd, 7)  # top_k > E


@pytest.mark.parametrize(
    "preset,norm_topk_prob",
    [("mini-olmoe", False), ("mini-qwen3-moe", True)],
)
def test_ref_moe_fp16_hf_block_parity(preset: str, norm_topk_prob: bool) -> None:
    cfg, model = build_preset_model(preset)
    _init_deterministic_fp16_weights(model, seed=123)
    model = model.to(device="cuda", dtype=torch.float16).eval()

    moe_block = model.model.layers[0].mlp
    rw = moe_block.gate.weight.detach().contiguous()
    wg = torch.stack([e.gate_proj.weight.detach() for e in moe_block.experts], dim=0).contiguous()
    wu = torch.stack([e.up_proj.weight.detach() for e in moe_block.experts], dim=0).contiguous()
    wd = torch.stack([e.down_proj.weight.detach() for e in moe_block.experts], dim=0).contiguous()

    x = _rand_f16((2, 7, cfg.hidden_size), seed=700)
    with torch.inference_mode():
        hf_out, _ = moe_block(x)
    baryte_out = baryte_ops.ref_moe_fp16(
        x, rw, wg, wu, wd, cfg.num_experts_per_tok, norm_topk_prob=norm_topk_prob
    )
    assert_fp16_parity(
        baryte_out,
        hf_out,
        atol=1e-3,
        rtol=2e-3,
        max_token_rel_rmse=2e-3,
        min_cosine_sim=0.9999,
        label=f"hf_moe_block({preset})",
    )


# ---------------------------------------------------------------------------
# 3. End-to-end pure C++20 TransformerLayer HF parity via baryte_verify_layers
# ---------------------------------------------------------------------------


def _assert_verify_layers_report(
    report: dict,
    *,
    num_layers: int,
    expect_decode: bool,
    expected_batch_size: int | None = None,
    expected_prefill_seq_len: int | None = None,
    expected_decode_steps: int | None = None,
    expect_final_norm: bool = True,
    min_cosine: float = 0.9999,
    max_token_rel_rmse: float = 2e-3,
) -> None:
    assert report["num_layers"] == num_layers
    assert report["final_norm_applied"] is expect_final_norm
    if expected_batch_size is not None:
        assert report["batch_size"] == expected_batch_size
    if expected_prefill_seq_len is not None:
        assert report["prefill_seq_len"] == expected_prefill_seq_len
    if expected_decode_steps is not None:
        assert report["decode_steps"] == expected_decode_steps
    assert len(report["prefill_layers"]) == num_layers
    for idx, layer in enumerate(report["prefill_layers"]):
        assert layer["layer"] == idx
        for mode in ("isolated", "chained"):
            assert layer[mode]["all_finite"] is True
            assert layer[mode]["cosine_sim"] >= min_cosine
            assert layer[mode]["max_token_rel_rmse"] <= max_token_rel_rmse
            assert layer[mode]["elem_tol_violations"] == 0

    if expect_decode:
        assert len(report["decode_layers"]) == num_layers
        for idx, layer in enumerate(report["decode_layers"]):
            assert layer["layer"] == idx
            assert layer["chained"]["all_finite"] is True
            assert layer["chained"]["cosine_sim"] >= min_cosine
            assert layer["chained"]["max_token_rel_rmse"] <= max_token_rel_rmse
            assert layer["chained"]["elem_tol_violations"] == 0


@pytest.mark.parametrize("preset", ["mini-olmoe", "mini-qwen3-moe"])
def test_cpp_transformer_layers_hf_parity(tmp_path: Path, preset: str) -> None:
    exe = _verify_layers_bin_path()
    fixture_dir = tmp_path / preset
    generate_mini_moe_fixture(preset, fixture_dir, seed=42, seq_len=8, device="cuda")

    # 1. Default reference_io.safetensors (prefill isolated + chained, final model.norm applied)
    proc_prefill = subprocess.run(
        [str(exe), "--model-dir", str(fixture_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    prefill_report = json.loads(proc_prefill.stdout)
    _assert_verify_layers_report(
        prefill_report, num_layers=2, expect_decode=False, expect_final_norm=True
    )

    # 2. Extended reference_io with 1-token autoregressive decode hidden states + raw pre-norm hooks
    _, model = build_preset_model(preset)
    weights = load_file(str(fixture_dir / "model.safetensors"))
    model.load_state_dict(weights, strict=True)
    model = model.to(device="cuda", dtype=torch.float16).eval()

    ref_io = load_file(str(fixture_dir / "reference_io.safetensors"))
    input_ids = ref_io["input_ids"].to("cuda")
    decode_input_id = ref_io["decode_input_id"].to("cuda")

    raw_outputs: dict[str, dict[int, torch.Tensor]] = {"prefill": {}, "decode": {}}
    capture_phase = ["prefill"]
    hooks = []
    for idx, layer_mod in enumerate(model.model.layers):
        def _make_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                raw_outputs[capture_phase[0]][layer_idx] = (
                    hidden.detach().to("cpu").contiguous()
                )
            return _hook

        hooks.append(layer_mod.register_forward_hook(_make_hook(idx)))

    try:
        with torch.inference_mode():
            capture_phase[0] = "prefill"
            prefill_out = model(
                input_ids=input_ids,
                use_cache=True,
                output_hidden_states=True,
            )
            capture_phase[0] = "decode"
            decode_out = model(
                input_ids=decode_input_id,
                past_key_values=prefill_out.past_key_values,
                use_cache=True,
                output_hidden_states=True,
            )
    finally:
        for h in hooks:
            h.remove()

    extended_ref = dict(ref_io)
    extended_ref["hidden_states.embed"] = prefill_out.hidden_states[0].detach().to("cpu").contiguous()
    extended_ref["hidden_states.layer_0"] = prefill_out.hidden_states[1].detach().to("cpu").contiguous()
    extended_ref["hidden_states.layer_1"] = prefill_out.hidden_states[2].detach().to("cpu").contiguous()
    extended_ref["decode_hidden_states.layer_0"] = (
        decode_out.hidden_states[1].detach().to("cpu").contiguous()
    )
    extended_ref["decode_hidden_states.layer_1"] = (
        decode_out.hidden_states[2].detach().to("cpu").contiguous()
    )

    ref_with_decode = fixture_dir / "ref_with_decode.safetensors"
    save_file(extended_ref, str(ref_with_decode))

    proc_full = subprocess.run(
        [str(exe), "--model-dir", str(fixture_dir), "--ref-io", str(ref_with_decode)],
        capture_output=True,
        text=True,
        check=True,
    )
    full_report = json.loads(proc_full.stdout)
    _assert_verify_layers_report(
        full_report, num_layers=2, expect_decode=True, expect_final_norm=True
    )

    # 3. --no-final-norm verification against raw pre-norm HF model.layers[i] forward hooks
    raw_ref = {
        "input_ids": ref_io["input_ids"].contiguous(),
        "decode_input_id": ref_io["decode_input_id"].contiguous(),
        "hidden_states.embed": prefill_out.hidden_states[0].detach().to("cpu").contiguous(),
        "hidden_states.layer_0": raw_outputs["prefill"][0],
        "hidden_states.layer_1": raw_outputs["prefill"][1],
        "decode_hidden_states.layer_0": raw_outputs["decode"][0],
        "decode_hidden_states.layer_1": raw_outputs["decode"][1],
    }
    ref_raw_prenorm = fixture_dir / "ref_raw_prenorm.safetensors"
    save_file(raw_ref, str(ref_raw_prenorm))

    proc_raw = subprocess.run(
        [
            str(exe),
            "--model-dir",
            str(fixture_dir),
            "--ref-io",
            str(ref_raw_prenorm),
            "--no-final-norm",
            "--atol",
            "1e-3",
            "--rtol",
            "2e-3",
            "--max-token-rel-rmse",
            "2e-3",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    raw_report = json.loads(proc_raw.stdout)
    _assert_verify_layers_report(
        raw_report,
        num_layers=2,
        expect_decode=True,
        expected_decode_steps=1,
        expect_final_norm=False,
        max_token_rel_rmse=2e-3,
    )


@pytest.mark.parametrize("preset", ["mini-olmoe", "mini-qwen3-moe"])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16])
def test_cpp_transformer_layers_multiprompt_multistep_fp16_and_bf16(
    tmp_path: Path, preset: str, weight_dtype: torch.dtype
) -> None:
    exe = _verify_layers_bin_path()
    dtype_tag = "bf16" if weight_dtype == torch.bfloat16 else "fp16"
    model_dir = tmp_path / f"{preset}_{dtype_tag}"
    model_dir.mkdir(parents=True, exist_ok=True)

    cfg, model = build_preset_model(preset)
    weights_f16 = _init_deterministic_fp16_weights(model, seed=101)
    # Use realistic residual scale (~0.25) and 4-topic expert specialization (all 16 experts active
    # across overlapping 8-expert subsets) so 156 random tokens avoid degenerate 1-ULP top-8 ties
    # where even HF FP16 diverges from HF FP32.
    emb = weights_f16["model.embed_tokens.weight"].float() * 12.5
    block = cfg.hidden_size // 4
    for tok in range(cfg.vocab_size):
        topic = tok % 4
        emb[tok, topic * block : (topic + 1) * block] += 0.35
    weights_f16["model.embed_tokens.weight"] = emb.to(torch.float16).contiguous()
    for name in list(weights_f16.keys()):
        if name.endswith("mlp.gate.weight"):
            gw = weights_f16[name].float().clone()
            for topic in range(4):
                for k in range(cfg.num_experts_per_tok):
                    e = (topic * 4 + k) % cfg.num_experts
                    gw[e, topic * block : (topic + 1) * block] += 0.05
            weights_f16[name] = gw.to(torch.float16).contiguous()
    saved_weights = {
        k: v.to(dtype=weight_dtype).contiguous() for k, v in weights_f16.items()
    }
    cfg.to_json_file(str(model_dir / "config.json"))
    save_file(saved_weights, str(model_dir / "model.safetensors"))

    # Match Baryte's on-load BF16 -> FP16 conversion in HF reference.
    model.load_state_dict({k: v.to(dtype=torch.float16) for k, v in saved_weights.items()}, strict=True)
    model = model.to(device="cuda", dtype=torch.float16).eval()

    batch_size = 3
    prefill_len = 48
    decode_steps = 4
    gen = torch.Generator(device="cpu").manual_seed(2025)
    input_ids_cpu = torch.randint(0, cfg.vocab_size, (batch_size, prefill_len), generator=gen, dtype=torch.long)
    decode_ids_cpu = torch.randint(0, cfg.vocab_size, (batch_size, decode_steps), generator=gen, dtype=torch.long)

    with torch.inference_mode():
        prefill_out = model(
            input_ids=input_ids_cpu.to("cuda"),
            use_cache=True,
            output_hidden_states=True,
        )
        past_kv = prefill_out.past_key_values
        decode_layer_steps: list[list[torch.Tensor]] = [[], []]
        for step in range(decode_steps):
            step_ids = decode_ids_cpu[:, step : step + 1].to("cuda")
            step_out = model(
                input_ids=step_ids,
                past_key_values=past_kv,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = step_out.past_key_values
            decode_layer_steps[0].append(step_out.hidden_states[1].detach().to("cpu"))
            decode_layer_steps[1].append(step_out.hidden_states[2].detach().to("cpu"))

    ref_tensors = {
        "input_ids": input_ids_cpu.contiguous(),
        "decode_input_id": decode_ids_cpu.contiguous(),
        "hidden_states.embed": prefill_out.hidden_states[0].detach().to("cpu").contiguous(),
        "hidden_states.layer_0": prefill_out.hidden_states[1].detach().to("cpu").contiguous(),
        "hidden_states.layer_1": prefill_out.hidden_states[2].detach().to("cpu").contiguous(),
        "decode_hidden_states.layer_0": torch.cat(decode_layer_steps[0], dim=1).contiguous(),
        "decode_hidden_states.layer_1": torch.cat(decode_layer_steps[1], dim=1).contiguous(),
    }
    save_file(ref_tensors, str(model_dir / "reference_io.safetensors"))

    proc = subprocess.run(
        [str(exe), "--model-dir", str(model_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    _assert_verify_layers_report(
        report,
        num_layers=2,
        expect_decode=True,
        expected_batch_size=batch_size,
        expected_prefill_seq_len=prefill_len,
        expected_decode_steps=decode_steps,
        expect_final_norm=True,
    )

    # For BF16 checkpoints, also confirm overflow (|w| > 65504) in final norm fails loudly.
    if weight_dtype == torch.bfloat16:
        bad_dir = tmp_path / f"{preset}_bf16_overflow"
        bad_dir.mkdir(parents=True, exist_ok=True)
        cfg.to_json_file(str(bad_dir / "config.json"))
        bad_weights = dict(saved_weights)
        bad_norm = bad_weights["model.norm.weight"].clone()
        bad_norm[0] = torch.tensor(65536.0, dtype=torch.bfloat16)
        bad_weights["model.norm.weight"] = bad_norm
        save_file(bad_weights, str(bad_dir / "model.safetensors"))
        save_file(ref_tensors, str(bad_dir / "reference_io.safetensors"))
        bad_proc = subprocess.run(
            [str(exe), "--model-dir", str(bad_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_proc.returncode != 0
        assert "65504" in bad_proc.stderr


def test_cpp_transformer_layers_mixed_dense_and_moe_parity(tmp_path: Path) -> None:
    exe = _verify_layers_bin_path()
    mixed_dir = tmp_path / "mixed-qwen3-moe"
    mixed_dir.mkdir(parents=True, exist_ok=True)

    cfg = Qwen3MoeConfig(
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=1024,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        num_experts=16,
        num_experts_per_tok=8,
        decoder_sparse_step=1,
        mlp_only_layers=[0],
        norm_topk_prob=True,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(cfg)
    weights = _init_deterministic_fp16_weights(model, seed=77)

    cfg.to_json_file(str(mixed_dir / "config.json"))
    save_file(weights, str(mixed_dir / "model.safetensors"))

    model = model.to(device="cuda", dtype=torch.float16).eval()
    gen = torch.Generator(device="cpu").manual_seed(777)
    input_ids_cpu = torch.randint(0, cfg.vocab_size, (1, 8), generator=gen, dtype=torch.long)
    decode_id_cpu = torch.randint(0, cfg.vocab_size, (1, 1), generator=gen, dtype=torch.long)

    with torch.inference_mode():
        prefill_out = model(
            input_ids=input_ids_cpu.to("cuda"),
            use_cache=True,
            output_hidden_states=True,
        )
        decode_out = model(
            input_ids=decode_id_cpu.to("cuda"),
            past_key_values=prefill_out.past_key_values,
            use_cache=True,
            output_hidden_states=True,
        )

    ref_tensors = {
        "input_ids": input_ids_cpu.contiguous(),
        "decode_input_id": decode_id_cpu.contiguous(),
        "hidden_states.embed": prefill_out.hidden_states[0].detach().to("cpu").contiguous(),
        "hidden_states.layer_0": prefill_out.hidden_states[1].detach().to("cpu").contiguous(),
        "hidden_states.layer_1": prefill_out.hidden_states[2].detach().to("cpu").contiguous(),
        "decode_hidden_states.layer_0": decode_out.hidden_states[1].detach().to("cpu").contiguous(),
        "decode_hidden_states.layer_1": decode_out.hidden_states[2].detach().to("cpu").contiguous(),
    }
    save_file(ref_tensors, str(mixed_dir / "reference_io.safetensors"))

    proc = subprocess.run(
        [str(exe), "--model-dir", str(mixed_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    _assert_verify_layers_report(report, num_layers=2, expect_decode=True)
