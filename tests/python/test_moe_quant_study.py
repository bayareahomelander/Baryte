"""Offline unit and end-to-end tests for the MoE Quantization Sensitivity Suite (D2.5)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from eval.moe_quant_study import (
    _compute_routing_flip_metrics,
    _partition_expert_buckets,
    compute_model_weight_bytes,
    crosscheck_baryte_generate,
    dequant_w8_symmetric,
    dequantize_w4_rtn,
    dequantize_w8_symmetric,
    evaluate_hidden_states_ppl_and_kl,
    find_baryte_generate_bin,
    format_markdown_report,
    quantize_gptq_w4a16,
    quantize_w8_symmetric,
    run_moe_quant_study,
)
from tools.generate_mini_moe import build_preset_model
from tools.model_config import parse_model_config
from tools.repack_w4a16 import dequant_raw_w4a16


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _init_deterministic_fp16_ckpt(
    out_dir: Path,
    model: torch.nn.Module,
    cfg: object,
    *,
    seed: int = 42,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    state_dict: dict[str, torch.Tensor] = {}
    for name in sorted(model.state_dict().keys()):
        param = model.state_dict()[name]
        if "norm" in name and name.endswith(".weight"):
            t = 1.0 + 0.05 * torch.randn(param.shape, generator=gen, dtype=torch.float32)
        else:
            t = 0.03 * torch.randn(param.shape, generator=gen, dtype=torch.float32)
        state_dict[name] = t.to(dtype=torch.float16).contiguous()
    cfg.to_json_file(str(out_dir / "config.json"))  # type: ignore[attr-defined]
    save_file(state_dict, str(out_dir / "model.safetensors"))
    return out_dir


def _build_mixed_dense_moe_qwen3_ckpt(out_dir: Path, *, seed: int = 123) -> Path:
    """Creates a 2-layer mini-Qwen3-MoE with layer 0 dense (`mlp_only_layers=[0]`) and layer 1 MoE."""
    cfg = Qwen3MoeConfig(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=4,
        decoder_sparse_step=1,
        mlp_only_layers=[0],
        norm_topk_prob=True,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(cfg)
    return _init_deterministic_fp16_ckpt(out_dir, model, cfg, seed=seed)


# ---------------------------------------------------------------------------
# 1. GPTQ Symmetric & Asymmetric Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("symmetric", [True, False], ids=["sym", "asym"])
def test_gptq_lowers_output_mse_vs_rtn_on_correlated_inputs(symmetric: bool) -> None:
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(2025)
    n_out, k_in, num_samples = 128, 256, 512

    # Strongly correlated activations: shared low-rank factors + heterogeneous channel scales
    factors = torch.randn((num_samples, 16), generator=gen, dtype=torch.float32)
    mixing = torch.randn((16, k_in), generator=gen, dtype=torch.float32)
    ch_scale = torch.linspace(0.2, 4.0, k_in)
    x = ((factors @ mixing + 0.1 * torch.randn((num_samples, k_in), generator=gen)) * ch_scale).to(
        device=dev, dtype=torch.float16
    )
    w = (0.15 * torch.randn((n_out, k_in), generator=gen, dtype=torch.float32)).to(
        device=dev, dtype=torch.float16
    )

    y_ref = F.linear(x.float(), w.float())

    w_rtn = dequantize_w4_rtn(w, symmetric=symmetric)
    mse_rtn = float((y_ref - F.linear(x.float(), w_rtn.float())).pow(2).mean().item())

    q_nk, sc_ng, z_ng, meta = quantize_gptq_w4a16(w, x, symmetric=symmetric)
    assert meta["fallback_rtn"] is False
    assert meta["num_samples"] == num_samples
    w_gptq = dequant_raw_w4a16(q_nk, sc_ng, z_ng)
    assert torch.isfinite(w_gptq).all().item()

    mse_gptq = float((y_ref - F.linear(x.float(), w_gptq.float())).pow(2).mean().item())
    assert mse_gptq < mse_rtn * 0.85, (
        f"Expected GPTQ (sym={symmetric}) to beat RTN on correlated inputs: "
        f"gptq_mse={mse_gptq:.6g} vs rtn_mse={mse_rtn:.6g}"
    )


@pytest.mark.parametrize("symmetric", [True, False], ids=["sym", "asym"])
def test_gptq_cold_expert_zero_and_rank_deficient_inputs(symmetric: bool) -> None:
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(77)
    w = (0.1 * torch.randn((64, 200), generator=gen, dtype=torch.float32)).to(
        device=dev, dtype=torch.float16
    )

    # Case 1: 0-token cold expert -> clean RTN fallback
    x_empty = torch.empty((0, 200), device=dev, dtype=torch.float16)
    q0, s0, z0, meta0 = quantize_gptq_w4a16(w, x_empty, symmetric=symmetric)
    assert meta0["fallback_rtn"] is True
    assert meta0["num_samples"] == 0
    w_gptq0 = dequant_raw_w4a16(q0, s0, z0)
    w_rtn = dequantize_w4_rtn(w, symmetric=symmetric)
    assert torch.equal(w_gptq0, w_rtn)

    # Case 2: rank-1 (N=1) severely rank-deficient cold expert -> finite, no crash
    x_one = torch.randn((1, 200), generator=gen, dtype=torch.float32).to(
        device=dev, dtype=torch.float16
    )
    q1, s1, z1, meta1 = quantize_gptq_w4a16(w, x_one, symmetric=symmetric)
    assert meta1["num_samples"] == 1
    w_gptq1 = dequant_raw_w4a16(q1, s1, z1)
    assert w_gptq1.shape == w.shape
    assert torch.isfinite(w_gptq1).all().item()

    # Case 3: all-zero activations -> clean RTN fallback
    x_zero = torch.zeros((4, 200), device=dev, dtype=torch.float16)
    qz, sz, zz, metaz = quantize_gptq_w4a16(w, x_zero, symmetric=symmetric)
    assert metaz["fallback_rtn"] is True
    assert torch.equal(dequant_raw_w4a16(qz, sz, zz), w_rtn)


# ---------------------------------------------------------------------------
# 2. W8 Quantization Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [128, None], ids=["w8_g128", "w8_per_channel"])
def test_w8_quantization_accuracy_and_beats_w4(group_size: int | None) -> None:
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(99)
    w = (0.08 * torch.randn((128, 300), generator=gen, dtype=torch.float32)).to(
        device=dev, dtype=torch.float16
    )
    q_w8, sc_w8 = quantize_w8_symmetric(w, group_size=group_size)
    assert q_w8.dtype == torch.int8
    assert sc_w8.dtype == torch.float16
    w_w8 = dequant_w8_symmetric(q_w8, sc_w8, group_size=group_size)
    assert torch.equal(w_w8, dequantize_w8_symmetric(w, group_size=group_size))

    w_w4 = dequantize_w4_rtn(w, symmetric=False)
    ref_norm = float(torch.linalg.vector_norm(w.float()).item())
    rel_w8 = float(torch.linalg.vector_norm((w_w8 - w).float()).item()) / ref_norm
    rel_w4 = float(torch.linalg.vector_norm((w_w4 - w).float()).item()) / ref_norm

    assert rel_w8 < 0.02, f"W8 rel_rmse too high: {rel_w8}"
    assert rel_w8 < rel_w4 * 0.25, f"Expected W8 ({rel_w8}) << W4 ({rel_w4})"


# ---------------------------------------------------------------------------
# 3. Exact PPL & KL Computation Sanity + Routing Flip Sanity
# ---------------------------------------------------------------------------


def test_ppl_and_kl_exact_sanity() -> None:
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(321)
    num_seqs, seq_len, hidden_size, vocab_size = 3, 12, 64, 128
    eval_tokens = torch.randint(0, vocab_size, (num_seqs, seq_len), generator=gen, dtype=torch.long)
    h_ref = (0.5 * torch.randn((num_seqs, seq_len, hidden_size), generator=gen)).to(torch.float16)
    h_pert = (h_ref.float() + 0.1 * torch.randn_like(h_ref, dtype=torch.float32)).to(torch.float16)
    h_nan = h_ref.clone()
    h_nan[0, 0, 0] = float("nan")

    norm_w = torch.ones((hidden_size,), dtype=torch.float16)
    lm_w = (0.2 * torch.randn((vocab_size, hidden_size), generator=gen)).to(torch.float16)

    cfg = parse_model_config(
        {
            "model_type": "olmoe",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "intermediate_size": 128,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 64,
        }
    )

    res = evaluate_hidden_states_ppl_and_kl(
        {"fp16_ref": h_ref, "fp16_copy": h_ref.clone(), "perturbed": h_pert, "corrupted": h_nan},
        "fp16_ref",
        eval_tokens,
        norm_w,
        lm_w,
        cfg,
        dev,
        token_chunk_size=5,
    )

    # Identical copy must give exact KL == 0 and identical PPL
    assert res["fp16_ref"]["all_finite"] is True
    assert res["fp16_copy"]["all_finite"] is True
    assert res["fp16_copy"]["kl_div"] == pytest.approx(0.0, abs=1e-12)
    assert res["fp16_copy"]["ppl"] == pytest.approx(res["fp16_ref"]["ppl"], rel=1e-12)
    assert res["fp16_copy"]["top1_agreement"] == pytest.approx(1.0)

    # Perturbed copy must have positive finite KL
    assert res["perturbed"]["all_finite"] is True
    assert res["perturbed"]["kl_div"] > 0.0
    assert math.isfinite(res["perturbed"]["ppl"])

    # Corrupted tensor must propagate non-finite loudly
    assert res["corrupted"]["all_finite"] is False
    assert math.isinf(res["corrupted"]["ppl"])
    assert math.isinf(res["corrupted"]["kl_div"])


def test_routing_flip_metrics_exact() -> None:
    ref = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int64)
    # Identical
    m_same = _compute_routing_flip_metrics(ref, ref)
    assert m_same["topk_set_flip_rate"] == 0.0
    assert m_same["token_any_flip_rate"] == 0.0
    assert m_same["rank1_flip_rate"] == 0.0
    assert m_same["mean_jaccard"] == 1.0

    # Token 0 swaps rank-1/rank-2 (same set -> 0 set flip, 1 rank-1 flip);
    # Token 1 replaces 2 of 4 experts (0.5 set flip, 0 rank-1 flip, Jaccard = 2/6 = 1/3).
    cand = torch.tensor([[1, 0, 2, 3], [4, 5, 8, 9]], dtype=torch.int64)
    m = _compute_routing_flip_metrics(cand, ref)
    assert m["topk_set_flip_rate"] == pytest.approx(0.25)
    assert m["token_any_flip_rate"] == pytest.approx(0.5)
    assert m["rank1_flip_rate"] == pytest.approx(0.5)
    assert m["mean_jaccard"] == pytest.approx(0.5 * (1.0 + 1.0 / 3.0))


def test_hot_mid_cold_bucket_partitioning() -> None:
    counts = [100, 5, 50, 20, 1, 80, 30, 10, 90, 2, 40, 15, 70, 3, 60, 25]
    buckets = _partition_expert_buckets(counts)
    assert len(buckets) == 16
    assert sum(1 for v in buckets.values() if v == "hot") == 4
    assert sum(1 for v in buckets.values() if v == "mid") == 8
    assert sum(1 for v in buckets.values() if v == "cold") == 4
    # Top 4 counts are indices 0 (100), 8 (90), 5 (80), 12 (70)
    assert {e for e, b in buckets.items() if b == "hot"} == {0, 8, 5, 12}
    # Bottom 4 counts are indices 4 (1), 9 (2), 13 (3), 1 (5)
    assert {e for e, b in buckets.items() if b == "cold"} == {4, 9, 13, 1}


# ---------------------------------------------------------------------------
# 4. End-to-End Study Tests (mini-olmoe + mixed dense/MoE mini-qwen3-moe)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_kind", ["mini-olmoe", "mixed-qwen3-moe"])
def test_all_three_ablations_end_to_end(tmp_path: Path, model_kind: str) -> None:
    ckpt_dir = tmp_path / model_kind
    if model_kind == "mini-olmoe":
        cfg, model = build_preset_model("mini-olmoe")
        _init_deterministic_fp16_ckpt(ckpt_dir, model, cfg, seed=55)
    else:
        _build_mixed_dense_moe_qwen3_ckpt(ckpt_dir, seed=88)

    report = run_moe_quant_study(
        ckpt_dir,
        ablations=("cold_expert", "router", "mixed_precision"),
        dataset="synthetic",
        eval_seq_len=16,
        max_eval_seqs=3,
        calib_seq_len=12,
        standard_calib_seqs=2,
        balanced_calib_seqs=6,
        microbatch_size=2,
        awq_n_grid=4,
        seed=17,
    )

    assert report["schema_version"] == "baryte_moe_quant_study_v1"
    assert report["dataset"]["name"] == "synthetic"
    assert report["runtime"]["wall_time_sec"] > 0.0

    # --- Ablation 1 checks ---
    ce = report["ablations"]["cold_expert"]
    assert "standard" in ce["calibration_coverage"]
    assert "balanced" in ce["calibration_coverage"]
    for c_key in ("standard", "balanced"):
        cov = ce["calibration_coverage"][c_key]
        assert cov["num_moe_layers"] >= 1
        assert 0.0 <= cov["mean_gini"] <= 1.0
        assert 0.0 <= cov["mean_normalized_entropy"] <= 1.0 + 1e-6

    expected_ce_variants = (
        "fp16_ref",
        "rtn_sym",
        "rtn_asym",
        "awq_asym_standard",
        "awq_asym_balanced",
        "gptq_sym_standard",
        "gptq_sym_balanced",
        "gptq_asym_standard",
        "gptq_asym_balanced",
    )
    for v_name in expected_ce_variants:
        assert v_name in ce["variants"], f"Missing variant {v_name}"
        v = ce["variants"][v_name]
        assert v["all_finite"] is True
        assert math.isfinite(v["ppl"]) and v["ppl"] > 0.0
        assert math.isfinite(v["kl_div"]) and v["kl_div"] >= 0.0
        if v_name == "fp16_ref":
            assert v["kl_div"] == pytest.approx(0.0, abs=1e-12)
        else:
            assert set(v["eval_buckets"].keys()) == {"hot", "mid", "cold"}
            for b_stats in v["eval_buckets"].values():
                assert b_stats["expert_instances"] >= 1
                assert b_stats["weight_rel_rmse"] is not None
                assert math.isfinite(b_stats["weight_rel_rmse"])

    # --- Ablation 2 checks ---
    rt = report["ablations"]["router"]
    for body in ("fp16", "w4_asym"):
        fp32_v = rt["variants"][f"{body}_body__router_fp32"]
        assert fp32_v["local_flip_mean"]["topk_set_flip_rate"] == 0.0
        assert fp32_v["local_flip_mean"]["rank1_flip_rate"] == 0.0
        assert fp32_v["local_flip_mean"]["mean_jaccard"] == 1.0
        assert fp32_v["e2e_flip_mean"]["topk_set_flip_rate"] == 0.0
        for r_mode in ("fp32", "fp16", "w4_sym", "w4_asym"):
            v = rt["variants"][f"{body}_body__router_{r_mode}"]
            assert v["all_finite"] is True
            assert math.isfinite(v["ppl"]) and v["ppl"] > 0.0
            assert math.isfinite(v["kl_div"]) and v["kl_div"] >= 0.0
            for grp in ("local_flip_mean", "e2e_flip_mean"):
                assert 0.0 <= v[grp]["topk_set_flip_rate"] <= 1.0
                assert 0.0 <= v[grp]["token_any_flip_rate"] <= 1.0
                assert 0.0 <= v[grp]["rank1_flip_rate"] <= 1.0
                assert 0.0 <= v[grp]["mean_jaccard"] <= 1.0

    # --- Ablation 3 checks ---
    mp = report["ablations"]["mixed_precision"]
    mp_v = mp["variants"]
    for k in (
        "fp16_ref",
        "all_w4_sym",
        "all_w4_asym",
        "layer0_fp16",
        "layer0_w8",
        "last_layer_fp16",
        "last_layer_w8",
        "first_last_fp16",
        "attn_fp16",
        "attn_w8",
        "hot_experts_fp16",
        "hot_experts_w8",
        "cold_experts_fp16",
    ):
        assert k in mp_v, f"Missing mixed_precision config {k}"
        assert mp_v[k]["all_finite"] is True
        assert math.isfinite(mp_v[k]["ppl"]) and mp_v[k]["ppl"] > 0.0
        assert math.isfinite(mp_v[k]["kl_div"]) and mp_v[k]["kl_div"] >= 0.0

    # Exact VRAM ordering invariants
    assert mp_v["all_w4_sym"]["weight_bytes"] < mp_v["all_w4_asym"]["weight_bytes"]
    assert mp_v["all_w4_asym"]["delta_mib_vs_w4_baseline"] == pytest.approx(0.0, abs=1e-12)
    assert mp_v["all_w4_asym"]["weight_bytes"] < mp_v["attn_w8"]["weight_bytes"]
    assert mp_v["attn_w8"]["weight_bytes"] < mp_v["attn_fp16"]["weight_bytes"]
    assert mp_v["attn_fp16"]["weight_bytes"] < mp_v["fp16_ref"]["weight_bytes"]
    assert mp_v["layer0_w8"]["weight_bytes"] < mp_v["layer0_fp16"]["weight_bytes"]
    assert mp_v["hot_experts_w8"]["weight_bytes"] < mp_v["hot_experts_fp16"]["weight_bytes"]
    assert mp_v["hot_experts_fp16"]["weight_bytes"] == mp_v["cold_experts_fp16"]["weight_bytes"]

    # Markdown formatter sanity
    md = format_markdown_report(report)
    assert "Ablation 1" in md
    assert "Ablation 2" in md
    assert "Ablation 3" in md


# ---------------------------------------------------------------------------
# 5. CLI Subprocess Execution Test
# ---------------------------------------------------------------------------


def test_cli_subprocess_synthetic(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "mini_olmoe_cli"
    cfg, model = build_preset_model("mini-olmoe")
    _init_deterministic_fp16_ckpt(ckpt_dir, model, cfg, seed=101)

    out_json = tmp_path / "study_out.json"
    out_md = tmp_path / "study_out.md"
    script_path = Path(__file__).resolve().parents[2] / "python" / "eval" / "moe_quant_study.py"

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--model-dir",
            str(ckpt_dir),
            "--dataset",
            "synthetic",
            "--ablations",
            "router,mixed_precision",
            "--eval-seq-len",
            "12",
            "--max-eval-seqs",
            "2",
            "--calib-seq-len",
            "8",
            "--standard-calib-seqs",
            "2",
            "--balanced-calib-seqs",
            "4",
            "--router-bodies",
            "fp16",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert out_json.is_file()
    assert out_md.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "baryte_moe_quant_study_v1"
    assert set(payload["ablations"].keys()) == {"router", "mixed_precision"}
    md_text = out_md.read_text(encoding="utf-8")
    assert "Ablation 2" in md_text
    assert "Ablation 3" in md_text


# ---------------------------------------------------------------------------
# 6. C++ `baryte_generate` Cross-Check Hook Test (when binary is present)
# ---------------------------------------------------------------------------


def test_crosscheck_baryte_generate_fp16_checkpoint(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for baryte_generate cross-check")
    try:
        bin_path = find_baryte_generate_bin()
    except FileNotFoundError:
        pytest.skip("baryte_generate binary not built")

    ckpt_dir = tmp_path / "mini_olmoe_cc"
    cfg, model = build_preset_model("mini-olmoe")
    _init_deterministic_fp16_ckpt(ckpt_dir, model, cfg, seed=73)

    res = crosscheck_baryte_generate(
        ckpt_dir,
        [5, 19, 42, 107, 88, 12],
        max_new_tokens=4,
        baryte_bin=bin_path,
        device="cuda",
    )
    assert res["parity"]["all_finite"] is True
    assert res["parity"]["cosine_sim"] >= 0.9999
    assert res["parity"]["max_token_rel_rmse"] <= 2e-3
    assert res["parity"]["kl_div"] is not None and res["parity"]["kl_div"] <= 1e-4
    assert res["greedy_exact_match"] is True
    assert res["continuation_ppl"]["rel_diff"] <= 1e-3


def test_crosscheck_baryte_generate_w4a16_checkpoint(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for baryte_generate W4A16 cross-check")
    try:
        bin_path = find_baryte_generate_bin()
    except FileNotFoundError:
        pytest.skip("baryte_generate binary not built")

    from tools.quantize_w4a16 import quantize_checkpoint_dir

    fp16_dir = tmp_path / "mini_olmoe_fp16"
    w4_dir = tmp_path / "mini_olmoe_w4_interleaved"
    cfg, model = build_preset_model("mini-olmoe")
    _init_deterministic_fp16_ckpt(fp16_dir, model, cfg, seed=79)
    quantize_checkpoint_dir(
        fp16_dir,
        w4_dir,
        method="rtn_asym",
        interleave_gate_up=True,
        device="cuda",
    )

    res = crosscheck_baryte_generate(
        w4_dir,
        [5, 19, 42, 107, 88, 12],
        max_new_tokens=4,
        baryte_bin=bin_path,
        device="cuda",
    )
    assert res["parity"]["all_finite"] is True
    assert res["parity"]["cosine_sim"] >= 0.9998
    assert res["parity"]["max_token_rel_rmse"] <= 3e-3
    assert res["parity"]["kl_div"] is not None and res["parity"]["kl_div"] <= 1e-3
    assert res["greedy_exact_match"] is True
    assert res["continuation_ppl"]["rel_diff"] <= 5e-3
