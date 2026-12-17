"""End-to-end W4A16 execution tests for Deliverable D2.5.

Verifies the full pipeline:
  FP16/HF Quant -> quantize_w4a16.py / repack_w4a16.py -> C++ baryte_verify_layers & baryte_generate
against exact dequantized-FP16 Hugging Face reference models across OLMoE, Qwen3-MoE,
mixed dense+MoE, interleaved gate_up, mixed-precision fp16_modules, and HF AWQ/GPTQ repacking.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    OlmoeConfig,
    OlmoeForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from eval.parity import assert_greedy_parity, assert_w4a16_parity
from tools.generate_mini_moe import build_preset_model
from tools.quantize_w4a16 import (
    quantize_checkpoint_dir,
    quantize_rtn_asymmetric,
    quantize_rtn_symmetric,
)
from tools.repack_w4a16 import (
    AWQ_ORDER,
    W4A16_GROUP_SIZE,
    deinterleave_gate_up,
    dequant_w4a16_tensor,
    repack_checkpoint_dir,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required for W4A16 E2E tests"
)

# Elementwise logit tolerance shared by the W4A16 parity gate and the greedy/margin bounds derived from it.
_LOGIT_ATOL = 2e-3
_LOGIT_RTOL = 5e-3


def _find_cpp_bin(name: str) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    bin_name = f"{name}.exe" if sys.platform == "win32" else name
    for candidate in (
        repo_root / "build" / bin_name,
        repo_root / "build" / "Release" / bin_name,
        repo_root / "build" / "Debug" / bin_name,
    ):
        if candidate.is_file():
            return candidate
    pytest.skip(f"Missing {bin_name}; build `{name}` first")


def _init_weights(
    model: torch.nn.Module,
    *,
    seed: int,
    save_dtype: torch.dtype = torch.float16,
    tied: bool = False,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    state_dict: dict[str, torch.Tensor] = {}
    for name in sorted(model.state_dict().keys()):
        if tied and name == "lm_head.weight":
            continue
        param = model.state_dict()[name]
        if "norm" in name and name.endswith(".weight"):
            t = 1.0 + 0.05 * torch.randn(param.shape, generator=gen, dtype=torch.float32)
        else:
            t = 0.03 * torch.randn(param.shape, generator=gen, dtype=torch.float32)
        state_dict[name] = t.to(dtype=save_dtype).contiguous()

    if tied:
        load_dict = dict(state_dict)
        load_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]
        model.load_state_dict(load_dict, strict=True)
        model.tie_weights()
    else:
        model.load_state_dict(state_dict, strict=True)
    return state_dict


def _build_fp16_checkpoint(
    out_dir: Path,
    *,
    preset: str = "mini-olmoe",
    seed: int = 42,
    tied: bool = False,
    mlp_only_layers: list[int] | None = None,
    attention_bias: bool = False,
) -> tuple[torch.nn.Module, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if mlp_only_layers is not None or attention_bias:
        assert preset == "mini-qwen3-moe"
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
            mlp_only_layers=mlp_only_layers or [],
            norm_topk_prob=True,
            attention_bias=attention_bias,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            max_position_embeddings=256,
            tie_word_embeddings=tied,
        )
        model = Qwen3MoeForCausalLM(cfg)
    else:
        cfg, model = build_preset_model(preset)
        if tied:
            cfg.tie_word_embeddings = True
            model = (
                OlmoeForCausalLM(cfg)
                if cfg.model_type == "olmoe"
                else Qwen3MoeForCausalLM(cfg)
            )

    saved_state = _init_weights(model, seed=seed, save_dtype=torch.float16, tied=tied)
    cfg.to_json_file(str(out_dir / "config.json"))
    save_file(saved_state, str(out_dir / "model.safetensors"))
    return model, cfg


def _load_all_safetensors(model_dir: Path) -> dict[str, torch.Tensor]:
    single = model_dir / "model.safetensors"
    if single.is_file():
        return load_file(str(single))
    index_path = model_dir / "model.safetensors.index.json"
    assert index_path.is_file(), f"No safetensors found in {model_dir}"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    tensors: dict[str, torch.Tensor] = {}
    for shard_name in sorted(set(weight_map.values())):
        tensors.update(load_file(str(model_dir / shard_name)))
    return tensors


def _extract_linear_fp16(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    out_features: int,
    in_features: int,
    group_size: int,
) -> torch.Tensor:
    if f"{prefix}.weight" in tensors:
        return tensors[f"{prefix}.weight"].to(torch.float16).contiguous()
    qw = tensors[f"{prefix}.qweight"]
    sc = tensors[f"{prefix}.scales"]
    qz = tensors.get(f"{prefix}.qzeros")
    return dequant_w4a16_tensor(
        qw.cuda(),
        sc.cuda(),
        None if qz is None else qz.cuda(),
        out_features,
        in_features,
        group_size=group_size,
    ).cpu()


def _load_dequantized_hf_model(w4a16_dir: Path) -> tuple[torch.nn.Module, Any, dict[str, Any]]:
    """Constructs an HF model loaded with the EXACT dequantized FP16 weights from a `baryte_w4a16_v1` dir."""
    raw_cfg = json.loads((w4a16_dir / "config.json").read_text(encoding="utf-8"))
    quant_cfg = json.loads((w4a16_dir / "baryte_quant.json").read_text(encoding="utf-8"))
    tensors = _load_all_safetensors(w4a16_dir)

    model_type = raw_cfg["model_type"]
    if model_type == "olmoe":
        hf_cfg = OlmoeConfig.from_dict(raw_cfg)
        hf_model = OlmoeForCausalLM(hf_cfg)
    elif model_type == "qwen3_moe":
        hf_cfg = Qwen3MoeConfig.from_dict(raw_cfg)
        hf_model = Qwen3MoeForCausalLM(hf_cfg)
    else:
        raise ValueError(f"Unsupported model_type={model_type!r}")

    group_size = int(quant_cfg["group_size"])
    interleaved = bool(quant_cfg.get("interleaved_gate_up", False))
    h = int(hf_cfg.hidden_size)
    head_dim = int(getattr(hf_cfg, "head_dim", h // hf_cfg.num_attention_heads))
    q_dim = int(hf_cfg.num_attention_heads) * head_dim
    kv_dim = int(hf_cfg.num_key_value_heads) * head_dim
    mlp_only_layers = set(int(x) for x in (raw_cfg.get("mlp_only_layers") or []))

    hf_state: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": tensors["model.embed_tokens.weight"].to(torch.float16),
        "model.norm.weight": tensors["model.norm.weight"].to(torch.float16),
    }
    if bool(raw_cfg.get("tie_word_embeddings", False)):
        hf_state["lm_head.weight"] = hf_state["model.embed_tokens.weight"]
    else:
        hf_state["lm_head.weight"] = _extract_linear_fp16(
            tensors, "lm_head", int(hf_cfg.vocab_size), h, group_size
        )

    for l_idx in range(int(hf_cfg.num_hidden_layers)):
        lp = f"model.layers.{l_idx}"
        hf_state[f"{lp}.input_layernorm.weight"] = tensors[f"{lp}.input_layernorm.weight"].to(
            torch.float16
        )
        hf_state[f"{lp}.post_attention_layernorm.weight"] = tensors[
            f"{lp}.post_attention_layernorm.weight"
        ].to(torch.float16)
        hf_state[f"{lp}.self_attn.q_norm.weight"] = tensors[f"{lp}.self_attn.q_norm.weight"].to(
            torch.float16
        )
        hf_state[f"{lp}.self_attn.k_norm.weight"] = tensors[f"{lp}.self_attn.k_norm.weight"].to(
            torch.float16
        )

        w_qkv = _extract_linear_fp16(
            tensors, f"{lp}.self_attn.qkv_proj", q_dim + 2 * kv_dim, h, group_size
        )
        wq, wk, wv = torch.split(w_qkv, [q_dim, kv_dim, kv_dim], dim=0)
        hf_state[f"{lp}.self_attn.q_proj.weight"] = wq.contiguous()
        hf_state[f"{lp}.self_attn.k_proj.weight"] = wk.contiguous()
        hf_state[f"{lp}.self_attn.v_proj.weight"] = wv.contiguous()
        if f"{lp}.self_attn.qkv_proj.bias" in tensors:
            b_qkv = tensors[f"{lp}.self_attn.qkv_proj.bias"].to(torch.float16)
            bq, bk, bv = torch.split(b_qkv, [q_dim, kv_dim, kv_dim], dim=0)
            hf_state[f"{lp}.self_attn.q_proj.bias"] = bq.contiguous()
            hf_state[f"{lp}.self_attn.k_proj.bias"] = bk.contiguous()
            hf_state[f"{lp}.self_attn.v_proj.bias"] = bv.contiguous()

        hf_state[f"{lp}.self_attn.o_proj.weight"] = _extract_linear_fp16(
            tensors, f"{lp}.self_attn.o_proj", h, q_dim, group_size
        )
        if f"{lp}.self_attn.o_proj.bias" in tensors:
            hf_state[f"{lp}.self_attn.o_proj.bias"] = tensors[f"{lp}.self_attn.o_proj.bias"].to(
                torch.float16
            )

        is_moe = (l_idx not in mlp_only_layers) and int(hf_cfg.num_experts) > 0
        if is_moe:
            num_experts = int(hf_cfg.num_experts)
            i_moe = int(getattr(hf_cfg, "moe_intermediate_size", hf_cfg.intermediate_size))
            hf_state[f"{lp}.mlp.gate.weight"] = _extract_linear_fp16(
                tensors, f"{lp}.mlp.gate", num_experts, h, group_size
            )

            if interleaved:
                gu_p = f"{lp}.mlp.experts.gate_up_proj"
                if f"{gu_p}.weight" in tensors:
                    gu_stack = tensors[f"{gu_p}.weight"].to(torch.float16)
                    for e_idx in range(num_experts):
                        wg, wu = deinterleave_gate_up(gu_stack[e_idx])
                        hf_state[f"{lp}.mlp.experts.{e_idx}.gate_proj.weight"] = wg
                        hf_state[f"{lp}.mlp.experts.{e_idx}.up_proj.weight"] = wu
                else:
                    qw_s = tensors[f"{gu_p}.qweight"]
                    sc_s = tensors[f"{gu_p}.scales"]
                    qz_s = tensors.get(f"{gu_p}.qzeros")
                    for e_idx in range(num_experts):
                        w_gu = dequant_w4a16_tensor(
                            qw_s[e_idx].cuda(),
                            sc_s[e_idx].cuda(),
                            None if qz_s is None else qz_s[e_idx].cuda(),
                            2 * i_moe,
                            h,
                            group_size=group_size,
                        ).cpu()
                        wg, wu = deinterleave_gate_up(w_gu)
                        hf_state[f"{lp}.mlp.experts.{e_idx}.gate_proj.weight"] = wg
                        hf_state[f"{lp}.mlp.experts.{e_idx}.up_proj.weight"] = wu
            else:
                for proj in ("gate_proj", "up_proj"):
                    pp = f"{lp}.mlp.experts.{proj}"
                    if f"{pp}.weight" in tensors:
                        w_s = tensors[f"{pp}.weight"].to(torch.float16)
                        for e_idx in range(num_experts):
                            hf_state[f"{lp}.mlp.experts.{e_idx}.{proj}.weight"] = w_s[
                                e_idx
                            ].contiguous()
                    else:
                        qw_s = tensors[f"{pp}.qweight"]
                        sc_s = tensors[f"{pp}.scales"]
                        qz_s = tensors.get(f"{pp}.qzeros")
                        for e_idx in range(num_experts):
                            hf_state[f"{lp}.mlp.experts.{e_idx}.{proj}.weight"] = (
                                dequant_w4a16_tensor(
                                    qw_s[e_idx].cuda(),
                                    sc_s[e_idx].cuda(),
                                    None if qz_s is None else qz_s[e_idx].cuda(),
                                    i_moe,
                                    h,
                                    group_size=group_size,
                                ).cpu()
                            )

            dp = f"{lp}.mlp.experts.down_proj"
            if f"{dp}.weight" in tensors:
                d_s = tensors[f"{dp}.weight"].to(torch.float16)
                for e_idx in range(num_experts):
                    hf_state[f"{lp}.mlp.experts.{e_idx}.down_proj.weight"] = d_s[
                        e_idx
                    ].contiguous()
            else:
                qw_s = tensors[f"{dp}.qweight"]
                sc_s = tensors[f"{dp}.scales"]
                qz_s = tensors.get(f"{dp}.qzeros")
                for e_idx in range(num_experts):
                    hf_state[f"{lp}.mlp.experts.{e_idx}.down_proj.weight"] = (
                        dequant_w4a16_tensor(
                            qw_s[e_idx].cuda(),
                            sc_s[e_idx].cuda(),
                            None if qz_s is None else qz_s[e_idx].cuda(),
                            h,
                            i_moe,
                            group_size=group_size,
                        ).cpu()
                    )
        else:
            inter = int(hf_cfg.intermediate_size)
            for proj, out_d, in_d in (
                ("gate_proj", inter, h),
                ("up_proj", inter, h),
                ("down_proj", h, inter),
            ):
                hf_state[f"{lp}.mlp.{proj}.weight"] = _extract_linear_fp16(
                    tensors, f"{lp}.mlp.{proj}", out_d, in_d, group_size
                )

    hf_model.load_state_dict(hf_state, strict=True)
    if bool(raw_cfg.get("tie_word_embeddings", False)):
        hf_model.tie_weights()
    return hf_model, hf_cfg, quant_cfg


def _hf_greedy_rollout(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    forced_ids: list[int] | None = None,
) -> tuple[list[int], torch.Tensor]:
    """Runs HF greedy decoding, returning per-step argmax IDs and step logits.

    With `forced_ids` (Baryte's own greedy tokens), HF is teacher-forced on those tokens so every step's
    logits share Baryte's prefix. The returned IDs remain HF's own per-step argmax.
    """
    if forced_ids is not None and len(forced_ids) != max_new_tokens:
        raise ValueError(f"forced_ids must hold {max_new_tokens} tokens, got {len(forced_ids)}")
    model = model.to(device="cuda", dtype=torch.float16).eval()
    generated: list[int] = []
    step_logits: list[torch.Tensor] = []
    with torch.inference_mode():
        inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        out = model(input_ids=inp, use_cache=True)
        past_kv = out.past_key_values
        logits = out.logits[0, -1, :]
        for step in range(max_new_tokens):
            step_logits.append(logits.detach().float().cpu())
            next_id = int(logits.argmax(dim=-1).item())
            generated.append(next_id)
            if step + 1 < max_new_tokens:
                feed_id = next_id if forced_ids is None else forced_ids[step]
                dec_in = torch.tensor([[feed_id]], dtype=torch.long, device="cuda")
                out = model(input_ids=dec_in, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                logits = out.logits[0, -1, :]
    return generated, torch.stack(step_logits, dim=0)


def _run_json_cli(bin_path: Path, args: list[str]) -> dict[str, Any]:
    proc = subprocess.run([str(bin_path), *args], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"{bin_path.name} failed (rc={proc.returncode})\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return json.loads(proc.stdout)


def _verify_w4a16_layers_and_generate(
    w4a16_dir: Path,
    *,
    fp16_weight_bytes: int | None,
    expected_quant_method: str,
    prompt_ids: list[int],
    max_new_tokens: int = 6,
    run_verify_layers: bool = True,
    check_determinism: bool = False,
    label: str = "",
) -> dict[str, Any]:
    hf_model, hf_cfg, _ = _load_dequantized_hf_model(w4a16_dir)
    hf_model = hf_model.to(device="cuda", dtype=torch.float16).eval()

    # 1) Optional C++ baryte_verify_layers parity against dequantized-FP16 HF hidden states
    if run_verify_layers:
        verify_bin = _find_cpp_bin("baryte_verify_layers")
        prefill_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        decode_ids = torch.tensor([[17, 29]], dtype=torch.long, device="cuda")
        with torch.inference_mode():
            p_out = hf_model(
                input_ids=prefill_ids, use_cache=True, output_hidden_states=True
            )
            past_kv = p_out.past_key_values
            dec_layers: list[list[torch.Tensor]] = [
                [] for _ in range(int(hf_cfg.num_hidden_layers))
            ]
            for s in range(decode_ids.shape[1]):
                d_out = hf_model(
                    input_ids=decode_ids[:, s : s + 1],
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_kv = d_out.past_key_values
                for l_idx in range(int(hf_cfg.num_hidden_layers)):
                    dec_layers[l_idx].append(d_out.hidden_states[l_idx + 1].detach().cpu())

        ref_tensors: dict[str, torch.Tensor] = {
            "input_ids": prefill_ids.cpu().contiguous(),
            "decode_input_id": decode_ids.cpu().contiguous(),
            "hidden_states.embed": p_out.hidden_states[0].detach().cpu().contiguous(),
        }
        for l_idx in range(int(hf_cfg.num_hidden_layers)):
            ref_tensors[f"hidden_states.layer_{l_idx}"] = (
                p_out.hidden_states[l_idx + 1].detach().cpu().contiguous()
            )
            ref_tensors[f"decode_hidden_states.layer_{l_idx}"] = torch.cat(
                dec_layers[l_idx], dim=1
            ).contiguous()

        ref_io_path = w4a16_dir / "ref_io_dequant_fp16.safetensors"
        save_file(ref_tensors, str(ref_io_path))
        v_report = _run_json_cli(
            verify_bin,
            [
                "--model-dir",
                str(w4a16_dir),
                "--ref-io",
                str(ref_io_path),
                "--max-token-rel-rmse",
                "3e-3",
                "--atol",
                "2e-3",
                "--rtol",
                "5e-3",
                "--min-cosine",
                "0.9998",
            ],
        )
        assert v_report["quant_format"] == "baryte_w4a16_v1"
        assert v_report["quant_method"] == expected_quant_method
        assert v_report["final_norm_applied"] is True
        assert v_report["prefill_seq_len"] == len(prompt_ids)
        assert v_report["decode_steps"] == 2
        for layer_rep in v_report["prefill_layers"]:
            for mode in ("isolated", "chained"):
                assert layer_rep[mode]["all_finite"] is True
                assert layer_rep[mode]["cosine_sim"] >= 0.9998
                assert layer_rep[mode]["max_token_rel_rmse"] <= 3e-3
                assert layer_rep[mode]["elem_tol_violations"] == 0
        for layer_rep in v_report["decode_layers"]:
            assert layer_rep["chained"]["all_finite"] is True
            assert layer_rep["chained"]["cosine_sim"] >= 0.9998
            assert layer_rep["chained"]["max_token_rel_rmse"] <= 3e-3
            assert layer_rep["chained"]["elem_tol_violations"] == 0

    # 2) C++ baryte_generate greedy run, then the dequantized-FP16 HF reference teacher-forced on its tokens
    gen_bin = _find_cpp_bin("baryte_generate")
    logits_dump = w4a16_dir / "baryte_w4a16_logits.safetensors"
    gen_args = [
        "--model-dir",
        str(w4a16_dir),
        "--token-ids",
        ",".join(str(x) for x in prompt_ids),
        "--max-new-tokens",
        str(max_new_tokens),
        "--ignore-eos",
        "--telemetry",
        "--dump-logits",
        str(logits_dump),
    ]
    payload = _run_json_cli(gen_bin, gen_args)

    assert payload["quant_format"] == "baryte_w4a16_v1"
    assert payload["quant_method"] == expected_quant_method
    assert payload["kv_cache_bytes"] > 0
    if fp16_weight_bytes is not None:
        assert payload["weight_bytes"] < fp16_weight_bytes

    _, hf_logits = _hf_greedy_rollout(
        hf_model, prompt_ids, max_new_tokens, forced_ids=payload["generated_token_ids"]
    )
    del hf_model
    torch.cuda.empty_cache()

    baryte_logits = load_file(str(logits_dump))["step_logits"]
    assert baryte_logits.shape == hf_logits.shape
    parity_label = label or expected_quant_method
    assert_w4a16_parity(
        baryte_logits,
        hf_logits,
        atol=_LOGIT_ATOL,
        rtol=_LOGIT_RTOL,
        max_token_rel_rmse=3e-3,
        min_cosine_sim=0.9998,
        compute_kl=True,
        label=parity_label,
    )

    # Exact top-2 diagnostics, plus greedy and margin agreement with HF within the parity bound
    assert_greedy_parity(
        payload["generated_token_ids"],
        payload["steps"],
        baryte_logits,
        hf_logits,
        atol=_LOGIT_ATOL,
        rtol=_LOGIT_RTOL,
        label=parity_label,
    )

    telem = payload["telemetry"]
    assert telem["embed_out"]["nonfinite_count"] == 0
    assert telem["final_norm_out"]["nonfinite_count"] == 0
    assert telem["logits"]["nonfinite_count"] == 0

    if check_determinism:
        logits_dump_2 = w4a16_dir / "baryte_w4a16_logits_rep.safetensors"
        gen_args_2 = list(gen_args)
        gen_args_2[-1] = str(logits_dump_2)
        payload_2 = _run_json_cli(gen_bin, gen_args_2)
        assert payload_2["generated_token_ids"] == payload["generated_token_ids"]
        baryte_logits_2 = load_file(str(logits_dump_2))["step_logits"]
        assert torch.equal(baryte_logits, baryte_logits_2)

    return payload


@pytest.mark.parametrize(
    ("method", "expected_quant_method"),
    [
        ("rtn_sym", "w4a16_sym"),
        ("rtn_asym", "w4a16_asym"),
        ("awq_local", "w4a16_asym"),
    ],
)
def test_w4a16_mini_olmoe_quantize_verify_and_generate_e2e(
    tmp_path: Path, method: str, expected_quant_method: str
) -> None:
    fp16_dir = tmp_path / "mini_olmoe_fp16"
    _build_fp16_checkpoint(fp16_dir, preset="mini-olmoe", seed=42)
    fp16_gen = _run_json_cli(
        _find_cpp_bin("baryte_generate"),
        [
            "--model-dir",
            str(fp16_dir),
            "--token-ids",
            "5,19,42,107,255,88,12,301,9,17,31,55",
            "--max-new-tokens",
            "2",
            "--ignore-eos",
        ],
    )
    assert fp16_gen["quant_format"] == "fp16"
    assert fp16_gen["quant_method"] == "fp16"
    assert fp16_gen["kv_cache_bytes"] > 0

    w4_dir = tmp_path / f"mini_olmoe_{method}"
    quantize_checkpoint_dir(
        fp16_dir,
        w4_dir,
        method=method,
        interleave_gate_up=False,
        calib_seq_len=16,
        calib_batch_size=2,
        device="cuda",
    )

    _verify_w4a16_layers_and_generate(
        w4_dir,
        fp16_weight_bytes=fp16_gen["weight_bytes"],
        expected_quant_method=expected_quant_method,
        prompt_ids=[5, 19, 42, 107, 255, 88, 12, 301, 9, 17, 31, 55],
        max_new_tokens=6,
        run_verify_layers=True,
        check_determinism=(method == "awq_local"),
        label=f"mini-olmoe-{method}",
    )


@pytest.mark.parametrize(
    ("method", "symmetric_override", "interleave_gate_up", "expected_quant_method"),
    [
        ("rtn_sym", None, False, "w4a16_sym"),
        ("rtn_sym", None, True, "w4a16_sym"),
        ("awq_local", False, True, "w4a16_asym"),
    ],
)
def test_w4a16_qwen3_mixed_dense_moe_and_interleaved_e2e(
    tmp_path: Path,
    method: str,
    symmetric_override: bool | None,
    interleave_gate_up: bool,
    expected_quant_method: str,
) -> None:
    fp16_dir = tmp_path / "mini_qwen3_mixed_fp16"
    _build_fp16_checkpoint(
        fp16_dir,
        preset="mini-qwen3-moe",
        seed=77,
        mlp_only_layers=[0],
        attention_bias=True,
    )
    fp16_gen = _run_json_cli(
        _find_cpp_bin("baryte_generate"),
        [
            "--model-dir",
            str(fp16_dir),
            "--token-ids",
            "3,14,15,92,65,35,89,79,32,38,46,26",
            "--max-new-tokens",
            "1",
            "--ignore-eos",
        ],
    )

    w4_dir = tmp_path / f"mini_qwen3_{method}_inter{int(interleave_gate_up)}"
    quantize_checkpoint_dir(
        fp16_dir,
        w4_dir,
        method=method,
        symmetric_override=symmetric_override,
        interleave_gate_up=interleave_gate_up,
        calib_seq_len=16,
        calib_batch_size=2,
        device="cuda",
    )

    payload = _verify_w4a16_layers_and_generate(
        w4_dir,
        fp16_weight_bytes=fp16_gen["weight_bytes"],
        expected_quant_method=expected_quant_method,
        prompt_ids=[3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46, 26],
        max_new_tokens=5,
        run_verify_layers=True,
        check_determinism=interleave_gate_up,
        label=f"mini-qwen3-{method}-inter{int(interleave_gate_up)}",
    )
    assert payload["telemetry"]["layers"][0]["is_moe"] is False
    assert payload["telemetry"]["layers"][1]["is_moe"] is True


@pytest.mark.parametrize(
    ("name", "fp16_modules"),
    [
        ("fp16_attn_w4_experts", ["embed_tokens", "lm_head", "router", "self_attn"]),
        ("w4_router_w4_experts", ["embed_tokens", "lm_head"]),
        (
            "fp16_layer0_w4_layer1",
            [
                "embed_tokens",
                "lm_head",
                "model.layers.0.self_attn.qkv_proj",
                "model.layers.0.self_attn.o_proj",
                "model.layers.0.mlp.gate",
                "model.layers.0.mlp.experts.gate_proj",
                "model.layers.0.mlp.experts.down_proj",
            ],
        ),
        ("w4_untied_lm_head", ["embed_tokens", "router"]),
    ],
)
def test_w4a16_mixed_precision_configurations_e2e(
    tmp_path: Path, name: str, fp16_modules: list[str]
) -> None:
    fp16_dir = tmp_path / "mini_olmoe_fp16"
    _build_fp16_checkpoint(fp16_dir, preset="mini-olmoe", seed=101, tied=False)
    fp16_size = (fp16_dir / "model.safetensors").stat().st_size

    w4_dir = tmp_path / f"mini_olmoe_{name}"
    quantize_checkpoint_dir(
        fp16_dir,
        w4_dir,
        method="rtn_asym",
        interleave_gate_up=False,
        fp16_modules=fp16_modules,
        device="cuda",
    )

    _verify_w4a16_layers_and_generate(
        w4_dir,
        fp16_weight_bytes=fp16_size,
        expected_quant_method="w4a16_asym",
        prompt_ids=[11, 22, 33, 44, 55, 66, 77, 88, 99, 10, 20, 30],
        max_new_tokens=5,
        run_verify_layers=True,
        check_determinism=False,
        label=f"mixed-{name}",
    )


def _pack_hf_awq_linear(
    q_nk: torch.Tensor, scales_ng: torch.Tensor, zeros_ng: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = q_nk.shape
    q_kn = q_nk.T.to(torch.int64).contiguous()
    q_words = torch.zeros((k, n // 8), dtype=torch.int64)
    for nibble_idx, col_slot in enumerate(AWQ_ORDER):
        q_words |= (q_kn[:, col_slot::8] & 0xF) << (4 * nibble_idx)
    qweight = q_words.to(torch.int32).contiguous()
    scales = scales_ng.T.to(torch.float16).contiguous()

    z_gn = zeros_ng.T.to(torch.int64).contiguous()
    z_words = torch.zeros((z_gn.shape[0], n // 8), dtype=torch.int64)
    for nibble_idx, col_slot in enumerate(AWQ_ORDER):
        z_words |= (z_gn[:, col_slot::8] & 0xF) << (4 * nibble_idx)
    qzeros = z_words.to(torch.int32).contiguous()
    return qweight, scales, qzeros


def _pack_hf_gptq_sym_linear(
    q_nk: torch.Tensor, scales_ng: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = q_nk.shape
    q_kn = q_nk.T.to(torch.int64).contiguous()
    q_words = torch.zeros((k // 8, n), dtype=torch.int64)
    for i in range(8):
        q_words |= (q_kn[i::8, :] & 0xF) << (4 * i)
    qweight = q_words.to(torch.int32).contiguous()
    scales = scales_ng.T.to(torch.float16).contiguous()

    num_groups = k // W4A16_GROUP_SIZE
    zp_nib = 7  # GPTQ v1 stores zero_point - 1 = 7 for symmetric zp = 8
    z_word_u32 = sum(zp_nib << (4 * i) for i in range(8))
    qzeros = torch.full((num_groups, n // 8), z_word_u32, dtype=torch.int64).to(torch.int32)
    g_idx = (torch.arange(k, dtype=torch.int32) // W4A16_GROUP_SIZE).contiguous()
    return qweight, scales, qzeros, g_idx


@pytest.mark.parametrize(
    ("hf_mode", "interleave_gate_up", "expected_quant_method"),
    [
        ("awq", False, "w4a16_asym"),
        ("awq", True, "w4a16_asym"),
        ("gptq_sym", False, "w4a16_sym"),
        ("gptq_sym", True, "w4a16_sym"),
    ],
)
def test_repack_hf_awq_and_gptq_to_baryte_generate_parity(
    tmp_path: Path, hf_mode: str, interleave_gate_up: bool, expected_quant_method: str
) -> None:
    fp16_dir = tmp_path / "mini_olmoe_fp16"
    _build_fp16_checkpoint(fp16_dir, preset="mini-olmoe", seed=202)
    fp16_size = (fp16_dir / "model.safetensors").stat().st_size

    hf_quant_dir = tmp_path / f"hf_{hf_mode}"
    hf_quant_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((fp16_dir / "config.json").read_text(encoding="utf-8"))
    if hf_mode == "awq":
        raw_cfg["quantization_config"] = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": W4A16_GROUP_SIZE,
            "zero_point": True,
            "version": "gemm",
            "modules_to_not_convert": ["lm_head", "mlp.gate"],
        }
    else:
        raw_cfg["quantization_config"] = {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": W4A16_GROUP_SIZE,
            "desc_act": False,
            "sym": True,
            "checkpoint_format": "gptq",
        }
    (hf_quant_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    src_tensors = load_file(str(fp16_dir / "model.safetensors"))
    out_tensors: dict[str, torch.Tensor] = {}
    for name, tensor in src_tensors.items():
        is_quant_target = (
            name.endswith(".weight")
            and tensor.dim() == 2
            and (".self_attn." in name or ".mlp.experts." in name)
            and not name.endswith(("_norm.weight", "layernorm.weight"))
        )
        if not is_quant_target:
            out_tensors[name] = tensor
            continue

        prefix = name[: -len(".weight")]
        if hf_mode == "awq":
            q_nk, s_ng, z_ng = quantize_rtn_asymmetric(tensor)
            qw, sc, qz = _pack_hf_awq_linear(q_nk, s_ng, z_ng)
            out_tensors[f"{prefix}.qweight"] = qw
            out_tensors[f"{prefix}.scales"] = sc
            out_tensors[f"{prefix}.qzeros"] = qz
        else:
            q_nk, s_ng = quantize_rtn_symmetric(tensor)
            qw, sc, qz, g_idx = _pack_hf_gptq_sym_linear(q_nk, s_ng)
            out_tensors[f"{prefix}.qweight"] = qw
            out_tensors[f"{prefix}.scales"] = sc
            out_tensors[f"{prefix}.qzeros"] = qz
            out_tensors[f"{prefix}.g_idx"] = g_idx

    save_file(out_tensors, str(hf_quant_dir / "model.safetensors"))

    repacked_dir = tmp_path / f"baryte_{hf_mode}_inter{int(interleave_gate_up)}"
    repack_checkpoint_dir(
        hf_quant_dir,
        repacked_dir,
        interleave_gate_up=interleave_gate_up,
        device="cuda",
    )

    _verify_w4a16_layers_and_generate(
        repacked_dir,
        fp16_weight_bytes=fp16_size,
        expected_quant_method=expected_quant_method,
        prompt_ids=[4, 8, 15, 16, 23, 42, 108, 215, 312, 501],
        max_new_tokens=5,
        run_verify_layers=False,
        check_determinism=True,
        label=f"repack-{hf_mode}-inter{int(interleave_gate_up)}",
    )
