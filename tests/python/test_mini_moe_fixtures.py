"""Tests for HF config parser and deterministic 2-layer mini-MoE reference fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, OlmoeForCausalLM, Qwen3MoeForCausalLM

from eval.parity import assert_fp16_parity
from tools.generate_mini_moe import generate_mini_moe_fixture
from tools.model_config import load_model_config, parse_model_config

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required for FP16 HF reference verification"
)

MAX_LOCAL_FIXTURE_BYTES = 300 * 1024 * 1024


@pytest.mark.parametrize("preset", ["mini-olmoe", "mini-qwen3-moe"])
def test_mini_moe_fixture_generation_and_reload_parity(tmp_path: Path, preset: str) -> None:
    fixture_dir = tmp_path / preset
    manifest = generate_mini_moe_fixture(preset, fixture_dir, seed=77, seq_len=8, device="cuda")

    assert manifest["total_bytes"] < MAX_LOCAL_FIXTURE_BYTES
    assert manifest["total_bytes"] < 60 * 1024 * 1024

    cfg = load_model_config(fixture_dir)
    assert cfg.num_hidden_layers == 2
    assert cfg.head_dim == 128
    assert cfg.num_experts == 16
    assert cfg.num_experts_per_tok == 8
    assert cfg.moe_intermediate_size == 256

    if preset == "mini-olmoe":
        assert cfg.model_type == "olmoe"
        assert not cfg.qk_norm_per_head
        assert not cfg.norm_topk_prob
        assert cfg.gqa_group_size == 1
        assert cfg.q_dim == 512
        assert cfg.q_norm_dim == 512
        assert cfg.k_norm_dim == 512
        model_cls = OlmoeForCausalLM
    else:
        assert cfg.model_type == "qwen3_moe"
        assert cfg.qk_norm_per_head
        assert cfg.norm_topk_prob
        assert cfg.gqa_group_size == 8
        assert cfg.q_dim == 2048
        assert cfg.q_norm_dim == 128
        assert cfg.k_norm_dim == 128
        model_cls = Qwen3MoeForCausalLM

    hf_cfg = AutoConfig.from_pretrained(str(fixture_dir))
    model = model_cls(hf_cfg)
    model.load_state_dict(load_file(str(fixture_dir / "model.safetensors")), strict=True)
    model = model.to(device="cuda", dtype=torch.float16).eval()

    ref_io = load_file(str(fixture_dir / "reference_io.safetensors"))
    input_ids = ref_io["input_ids"].to("cuda")
    decode_input_id = ref_io["decode_input_id"].to("cuda")

    with torch.inference_mode():
        prefill_out = model(input_ids=input_ids, use_cache=True, output_hidden_states=True)
        decode_out = model(
            input_ids=decode_input_id,
            past_key_values=prefill_out.past_key_values,
            use_cache=True,
        )

    assert_fp16_parity(
        prefill_out.hidden_states[1],
        ref_io["hidden_states.layer_0"],
        compute_kl=False,
        label=f"{preset}.layer_0",
    )
    assert_fp16_parity(
        prefill_out.logits,
        ref_io["prefill_logits"],
        compute_kl=True,
        max_kl=1e-4,
        label=f"{preset}.prefill_logits",
    )
    assert_fp16_parity(
        decode_out.logits,
        ref_io["decode_logits"],
        compute_kl=True,
        max_kl=1e-4,
        label=f"{preset}.decode_logits",
    )

    assert torch.equal(
        prefill_out.logits[:, -1, :].argmax(dim=-1).cpu(), ref_io["prefill_next_token"]
    )
    assert torch.equal(
        decode_out.logits[:, -1, :].argmax(dim=-1).cpu(), ref_io["decode_next_token"]
    )


def test_mini_moe_deterministic_weights(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    manifest_a = generate_mini_moe_fixture("mini-qwen3-moe", dir_a, seed=123, seq_len=4, device="cuda")
    manifest_b = generate_mini_moe_fixture("mini-qwen3-moe", dir_b, seed=123, seq_len=4, device="cuda")

    assert (
        manifest_a["files"]["model.safetensors"]["sha256"]
        == manifest_b["files"]["model.safetensors"]["sha256"]
    )
    assert json.loads((dir_a / "manifest.json").read_text(encoding="utf-8"))["seed"] == 123


def test_model_config_strict_validation() -> None:
    valid_raw = {
        "model_type": "olmoe",
        "vocab_size": 1024,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
        "clip_qkv": None,
        "rope_scaling": None,
        "rope_parameters": None,
    }
    cfg = parse_model_config(valid_raw)
    assert cfg.rope_theta == 10000.0

    # Missing, null, or non-positive rope_theta rejected.
    no_rope = {k: v for k, v in valid_raw.items() if k != "rope_theta"}
    with pytest.raises(ValueError, match="rope_theta"):
        parse_model_config(no_rope)
    with pytest.raises(ValueError, match="rope_theta"):
        parse_model_config({**valid_raw, "rope_theta": None})
    with pytest.raises(ValueError, match="rope_theta"):
        parse_model_config({**valid_raw, "rope_theta": 0.0})

    # Non-null unsupported modifiers rejected.
    for key, bad_val in (
        ("clip_qkv", 8.0),
        ("rope_scaling", {"type": "linear", "factor": 2.0}),
        ("rope_parameters", {"rope_theta": 10000.0}),
    ):
        with pytest.raises(ValueError, match=key):
            parse_model_config({**valid_raw, key: bad_val})

    # Zero num_key_value_heads and out-of-int32-range integers rejected.
    with pytest.raises(ValueError, match="num_key_value_heads"):
        parse_model_config({**valid_raw, "num_key_value_heads": 0})
    with pytest.raises(ValueError, match="32-bit int"):
        parse_model_config({**valid_raw, "vocab_size": 5_000_000_000})
