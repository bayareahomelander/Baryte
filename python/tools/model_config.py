"""Unified Hugging Face config.json parser for OLMoE and Qwen3-MoE."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_MODEL_TYPES = frozenset({"olmoe", "qwen3_moe"})
UNSUPPORTED_NON_NULL_MODIFIERS = ("clip_qkv", "rope_scaling", "rope_parameters")
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


@dataclass(frozen=True)
class ModelConfig:
    """Unified architectural specification for Baryte-supported Sparse-MoE models."""

    model_type: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    moe_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    norm_topk_prob: bool
    qk_norm_per_head: bool
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    decoder_sparse_step: int
    attention_bias: bool
    hidden_act: str

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def q_norm_dim(self) -> int:
        return self.head_dim if self.qk_norm_per_head else self.q_dim

    @property
    def k_norm_dim(self) -> int:
        return self.head_dim if self.qk_norm_per_head else self.kv_dim


def _require_int32(raw: dict[str, Any], key: str) -> int:
    if key not in raw or raw[key] is None:
        raise ValueError(f"ModelConfig requires integer field {key!r}")
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"ModelConfig field {key!r} must be an integer, got {val!r}")
    if val < _INT32_MIN or val > _INT32_MAX:
        raise ValueError(f"ModelConfig integer field {key!r} out of 32-bit int range: {val}")
    return val


def _optional_int32(raw: dict[str, Any], key: str, default: int) -> int:
    if key not in raw or raw[key] is None:
        return default
    return _require_int32(raw, key)


def _require_positive_float(raw: dict[str, Any], key: str) -> float:
    if key not in raw or raw[key] is None:
        raise ValueError(f"ModelConfig requires explicit non-null {key!r}")
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"ModelConfig field {key!r} must be a number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"ModelConfig field {key!r} must be finite and positive, got {val!r}")
    return fval


def parse_model_config(raw: dict[str, Any]) -> ModelConfig:
    """Parses and validates a Hugging Face `config.json` dictionary."""
    model_type = raw.get("model_type")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type={model_type!r}; expected one of {sorted(SUPPORTED_MODEL_TYPES)}"
        )

    for modifier in UNSUPPORTED_NON_NULL_MODIFIERS:
        if raw.get(modifier) is not None:
            raise ValueError(f"Unsupported non-null ModelConfig modifier {modifier!r}")

    vocab_size = _require_int32(raw, "vocab_size")
    hidden_size = _require_int32(raw, "hidden_size")
    num_hidden_layers = _require_int32(raw, "num_hidden_layers")
    num_attention_heads = _require_int32(raw, "num_attention_heads")
    num_key_value_heads = _optional_int32(raw, "num_key_value_heads", num_attention_heads)

    if raw.get("head_dim") is not None:
        head_dim = _require_int32(raw, "head_dim")
    else:
        if num_attention_heads <= 0 or hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"num_attention_heads ({num_attention_heads}) when head_dim is omitted"
            )
        head_dim = hidden_size // num_attention_heads

    intermediate_size = _require_int32(raw, "intermediate_size")
    if model_type == "olmoe":
        moe_intermediate_size = intermediate_size
    else:
        if "moe_intermediate_size" not in raw or raw["moe_intermediate_size"] is None:
            raise ValueError("qwen3_moe config requires `moe_intermediate_size`")
        moe_intermediate_size = _require_int32(raw, "moe_intermediate_size")

    num_experts = _require_int32(raw, "num_experts")
    num_experts_per_tok = _require_int32(raw, "num_experts_per_tok")
    norm_topk_prob = bool(raw.get("norm_topk_prob", False))
    qk_norm_per_head = model_type == "qwen3_moe"

    raw_eps = raw.get("rms_norm_eps")
    if raw_eps is None:
        rms_norm_eps = 1e-6 if model_type == "qwen3_moe" else 1e-5
    else:
        if isinstance(raw_eps, bool) or not isinstance(raw_eps, (int, float)):
            raise ValueError(f"ModelConfig field 'rms_norm_eps' must be a number, got {raw_eps!r}")
        rms_norm_eps = float(raw_eps)
    if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0.0:
        raise ValueError(f"ModelConfig field 'rms_norm_eps' must be finite and positive, got {rms_norm_eps!r}")

    rope_theta = _require_positive_float(raw, "rope_theta")
    max_position_embeddings = _require_int32(raw, "max_position_embeddings")
    tie_word_embeddings = bool(raw.get("tie_word_embeddings", False))
    decoder_sparse_step = _optional_int32(raw, "decoder_sparse_step", 1)
    attention_bias = bool(raw.get("attention_bias", False))
    hidden_act = str(raw.get("hidden_act", "silu"))

    if (
        vocab_size <= 0
        or hidden_size <= 0
        or num_hidden_layers <= 0
        or head_dim <= 0
        or intermediate_size <= 0
        or moe_intermediate_size <= 0
        or max_position_embeddings <= 0
    ):
        raise ValueError("ModelConfig dimensions must be positive")
    if num_attention_heads <= 0 or num_key_value_heads <= 0:
        raise ValueError("num_attention_heads and num_key_value_heads must be positive")
    if num_attention_heads % num_key_value_heads != 0:
        raise ValueError(
            f"num_attention_heads ({num_attention_heads}) must be divisible by "
            f"num_key_value_heads ({num_key_value_heads})"
        )
    if num_attention_heads * head_dim > _INT32_MAX:
        raise ValueError("ModelConfig num_attention_heads * head_dim overflows 32-bit int")
    if num_experts <= 0 or not (1 <= num_experts_per_tok <= num_experts):
        raise ValueError(
            f"num_experts_per_tok ({num_experts_per_tok}) must satisfy 1 <= k <= num_experts ({num_experts})"
        )
    if decoder_sparse_step <= 0:
        raise ValueError("decoder_sparse_step must be positive")
    if hidden_act != "silu":
        raise ValueError(f"Unsupported hidden_act={hidden_act!r}; Baryte expects 'silu'")

    return ModelConfig(
        model_type=model_type,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        moe_intermediate_size=moe_intermediate_size,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        norm_topk_prob=norm_topk_prob,
        qk_norm_per_head=qk_norm_per_head,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        max_position_embeddings=max_position_embeddings,
        tie_word_embeddings=tie_word_embeddings,
        decoder_sparse_step=decoder_sparse_step,
        attention_bias=attention_bias,
        hidden_act=hidden_act,
    )


def load_model_config(path: str | Path) -> ModelConfig:
    """Loads and parses `config.json` from a file path or model directory."""
    target = Path(path)
    if target.is_dir():
        target = target / "config.json"
    if not target.is_file():
        raise FileNotFoundError(f"Config file not found: {target}")
    with target.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return parse_model_config(raw)
