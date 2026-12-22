"""End-to-end tests of the paged KV runtime path through `baryte_generate --kv`.

The paged path is checked against the C++ contiguous path, teacher-forced on the paged run's greedy
tokens. The mini presets have 16 experts, which the four-stage MoE op does not support, so they run its
reference fallback. The 64- and 128-expert variants run the op itself and are also checked against the
Hugging Face model with the same dequantized weights.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_w4a16_e2e import (
    _build_fp16_checkpoint,
    _find_cpp_bin,
    _hf_greedy_rollout,
    _load_dequantized_hf_model,
    _run_json_cli,
)
from transformers import OlmoeConfig, OlmoeForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from eval.parity import assert_fp16_layer_parity, assert_greedy_parity, assert_w4a16_parity
from tools.quantize_w4a16 import quantize_checkpoint_dir

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required for paged forward tests"
)

_PROMPT = [(37 * i + 11 * (i // 7)) % 1024 for i in range(45)]
_NEW_TOKENS = 24


def _build_large_moe(out_dir: Path, family: str, *, seed: int) -> None:
    """Writes an FP16 checkpoint with a real expert count: OLMoE 64 or Qwen3 128 after a dense layer.

    Embeddings and router rows share one set of directions, and embeddings outweigh what the layers add,
    so each token clearly prefers eight experts. With an unstructured router, many tokens would sit on a
    top-8 tie that rounding can break either way.
    """
    common = dict(
        vocab_size=1024,
        hidden_size=512,
        num_experts_per_tok=8,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    if family == "olmoe":
        experts, moe_layers = 64, (0, 1)
        cfg = OlmoeConfig(
            **common, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=4, num_experts=experts, norm_topk_prob=False, rms_norm_eps=1e-5,
            rope_theta=10000.0,
        )
        model = OlmoeForCausalLM(cfg)
    else:
        experts, moe_layers = 128, (1,)
        cfg = Qwen3MoeConfig(
            **common, intermediate_size=1024, moe_intermediate_size=256, num_hidden_layers=2,
            num_attention_heads=16, num_key_value_heads=2, head_dim=128, num_experts=experts,
            decoder_sparse_step=1, mlp_only_layers=[0], norm_topk_prob=True, attention_bias=True,
            rms_norm_eps=1e-6, rope_theta=1000000.0,
        )
        model = Qwen3MoeForCausalLM(cfg)

    gen = torch.Generator().manual_seed(seed)
    centroids = torch.nn.functional.normalize(torch.randn(experts, 512, generator=gen), dim=-1)
    state = {}
    for name, param in sorted(model.state_dict().items()):
        noise = torch.randn(param.shape, generator=gen)
        if name == "model.embed_tokens.weight":
            # Token t leans on experts t, t+1, ..., t+7 with falling weight, and on nothing else.
            pull = sum((1.0 - 0.08 * k) * centroids[(torch.arange(1024) + k) % experts] for k in range(8))
            value = 12.0 * pull + 0.01 * noise
        elif name.endswith("mlp.gate.weight"):
            value = 0.5 * centroids + 0.0005 * noise
        elif "norm" in name and name.endswith(".weight"):
            value = 1.0 + 0.05 * noise
        else:
            value = 0.03 * noise
        state[name] = value.to(torch.float16).contiguous()
    model.load_state_dict(state, strict=True)
    out_dir.mkdir(parents=True)
    cfg.to_json_file(str(out_dir / "config.json"))
    save_file(state, str(out_dir / "model.safetensors"))


def _generate(model_dir: Path, out: Path, *extra: str) -> tuple[dict[str, Any], torch.Tensor]:
    payload = _run_json_cli(
        _find_cpp_bin("baryte_generate"),
        [
            "--model-dir", str(model_dir), "--token-ids", ",".join(map(str, _PROMPT)),
            "--max-new-tokens", str(_NEW_TOKENS), "--ignore-eos", "--dump-logits", str(out), *extra,
        ],
    )
    return payload, load_file(str(out))["step_logits"]


def _forced(payload: dict[str, Any]) -> tuple[str, str]:
    return "--force-token-ids", ",".join(map(str, payload["generated_token_ids"]))


def _check(paged: tuple[dict[str, Any], torch.Tensor], reference: torch.Tensor, *, quantized: bool,
           label: str) -> None:
    payload, logits = paged
    if quantized:
        assert_w4a16_parity(logits, reference, atol=2e-3, rtol=5e-3, label=label)
    else:
        assert_fp16_layer_parity(logits, reference, atol=1e-3, rtol=5e-3, label=label)
    assert_greedy_parity(
        payload["generated_token_ids"], payload["steps"], logits, reference,
        atol=2e-3 if quantized else 1e-3, rtol=5e-3, label=label,
    )


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("paged")
    out: dict[str, Path] = {}

    def quantize(name: str, source: Path, **kwargs: Any) -> None:
        quantize_checkpoint_dir(source, root / name, device="cuda", calib_seq_len=16,
                                calib_batch_size=2, **kwargs)
        out[name] = root / name

    for preset in ("mini-olmoe", "mini-qwen3-moe"):
        _build_fp16_checkpoint(root / f"{preset}-fp16", preset=preset, seed=42)
        out[f"{preset}-fp16"] = root / f"{preset}-fp16"
        quantize(f"{preset}-w4", root / f"{preset}-fp16", method="rtn_asym")
    for family in ("olmoe", "qwen3"):
        _build_large_moe(root / f"{family}-src", family, seed=7)
        quantize(f"{family}-large-sym", root / f"{family}-src", method="rtn_sym")
        quantize(f"{family}-large-asym", root / f"{family}-src", method="rtn_asym")
    quantize("qwen3-large-interleaved", root / "qwen3-src", method="rtn_asym", interleave_gate_up=True)
    return out


_MODELS = [
    "mini-olmoe-fp16", "mini-olmoe-w4", "mini-qwen3-moe-fp16", "mini-qwen3-moe-w4", "olmoe-large-sym",
    "olmoe-large-asym", "qwen3-large-sym", "qwen3-large-asym", "qwen3-large-interleaved",
]


@pytest.mark.parametrize("name", _MODELS)
def test_paged_fp16_matches_contiguous_and_hf(
    checkpoints: dict[str, Path], tmp_path: Path, name: str
) -> None:
    model_dir = checkpoints[name]
    quantized = not name.endswith("fp16")
    paged = _generate(model_dir, tmp_path / "paged.safetensors", "--kv", "fp16")
    assert paged[0]["kv_format"] == "fp16"
    assert paged[0]["uses_fused_moe"] is ("large" in name)

    contiguous, reference = _generate(model_dir, tmp_path / "ref.safetensors", *_forced(paged[0]))
    assert contiguous["kv_format"] == "contiguous" and contiguous["uses_fused_moe"] is False
    _check(paged, reference, quantized=quantized, label=f"{name} vs contiguous")

    if "large" in name:
        hf = _load_dequantized_hf_model(model_dir)[0]
        _, reference = _hf_greedy_rollout(
            hf, _PROMPT, _NEW_TOKENS, forced_ids=paged[0]["generated_token_ids"]
        )
        _check(paged, reference, quantized=quantized, label=f"{name} vs HF")


@pytest.mark.parametrize("name", ["olmoe-large-asym", "qwen3-large-sym"])
def test_chunked_prefill_matches_whole_prompt(
    checkpoints: dict[str, Path], tmp_path: Path, name: str
) -> None:
    model_dir = checkpoints[name]
    whole = _generate(model_dir, tmp_path / "whole.safetensors", "--kv", "fp16")
    _, chunked = _generate(
        model_dir, tmp_path / "chunked.safetensors", "--kv", "fp16", "--prefill-chunk", "7", *_forced(whole[0])
    )
    _check(whole, chunked, quantized=True, label=f"{name} chunked")


@pytest.mark.parametrize("name", ["olmoe-large-asym", "qwen3-large-sym"])
def test_quantized_kv_generation(
    checkpoints: dict[str, Path], tmp_path: Path, name: str
) -> None:
    model_dir = checkpoints[name]
    fp16 = _generate(model_dir, tmp_path / "fp16.safetensors", "--kv", "fp16")
    forced = _forced(fp16[0])
    # The whole run fits in a 128-token window, so KIVI still reads every key and value as FP16.
    _, windowed = _generate(model_dir, tmp_path / "window.safetensors", "--kv", "kivi", *forced)
    _check(fp16, windowed, quantized=True, label=f"{name} inside the window")

    errors = {}
    for kv, window in (("int8", "0"), ("kivi", "16"), ("int4", "0")):
        args = ("--kv", kv, "--kv-window", window, "--prefill-chunk", "16")
        payload, logits = _generate(model_dir, tmp_path / f"{kv}.safetensors", *args, *forced)
        assert payload["kv_window"] == int(window) and payload["prefill_chunk"] == 16
        assert torch.isfinite(logits).all()
        repeat, again = _generate(model_dir, tmp_path / f"{kv}2.safetensors", *args, *forced)
        assert repeat["steps"] == payload["steps"] and torch.equal(logits, again)
        errors[kv] = float((logits - fp16[1]).norm() / fp16[1].norm())
    # A quantized cache must differ from FP16 KV, or it was not used, and more bits must help.
    assert 0 < errors["int8"] < errors["int4"], errors
    assert 0 < errors["kivi"] < errors["int4"], errors


def test_generate_rejects_bad_kv_options(checkpoints: dict[str, Path]) -> None:
    model_dir = checkpoints["mini-olmoe-w4"]
    base = [str(_find_cpp_bin("baryte_generate")), "--model-dir", str(model_dir), "--token-ids", "1,2,3"]
    for extra, message in (
        (["--kv", "int2"], "Unknown --kv format"),
        (["--kv", "fp16", "--kv-window", "16"], "--kv-window needs a quantized"),
        (["--kv-window", "16"], "--kv-window needs a quantized"),
        (["--kv", "kivi", "--kv-window", "24"], "Invalid"),
        (["--prefill-chunk", "0"], "--prefill-chunk must be > 0"),
        (["--max-new-tokens", "4", "--force-token-ids", "5,6"], "--force-token-ids needs a token"),
    ):
        proc = subprocess.run([*base, *extra], capture_output=True, text=True, check=False)
        assert proc.returncode != 0 and message in proc.stderr, (extra, proc.stderr)
