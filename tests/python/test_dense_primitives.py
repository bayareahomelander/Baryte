"""PyTorch numerical parity, HF module parity, opcheck, and validation tests for D1.2."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn.functional as F
from transformers.models.olmoe import OlmoeConfig
from transformers.models.olmoe.modeling_olmoe import (
    OlmoeRMSNorm,
    OlmoeRotaryEmbedding,
    apply_rotary_pos_emb as olmoe_apply_rotary_pos_emb,
)
from transformers.models.qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeRMSNorm,
    Qwen3MoeRotaryEmbedding,
    apply_rotary_pos_emb as qwen3_apply_rotary_pos_emb,
)

import baryte_ops
from eval.parity import assert_fp16_parity

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required for dense primitive tests"
)


def _rand_f16(
    shape: tuple[int, ...],
    *,
    seed: int = 42,
    low: float = -0.9,
    high: float = 0.9,
) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (low + (high - low) * torch.rand(shape, device="cuda", dtype=torch.float32, generator=gen)).to(
        torch.float16
    )


def _randn_f16(shape: tuple[int, ...], *, seed: int = 42, std: float = 0.25) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (std * torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen)).to(
        torch.float16
    )


def _norm_weight_f16(shape: tuple[int, ...], *, seed: int = 100) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (1.0 + 0.03 * torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen)).to(
        torch.float16
    )


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms * weight.float()).to(torch.float16)


def _ref_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    half_dim = rotary_dim // 2
    idx = torch.arange(half_dim, device=q.device, dtype=torch.float64)
    inv_freq = 1.0 / (rope_theta ** ((2.0 * idx) / float(rotary_dim)))
    angles = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    cos = torch.cos(angles).to(torch.float32)[:, None, :]
    sin = torch.sin(angles).to(torch.float32)[:, None, :]

    def _apply(t: torch.Tensor) -> torch.Tensor:
        t_rot = t[..., :rotary_dim].float()
        t_pass = t[..., rotary_dim:]
        x0 = t_rot[..., :half_dim]
        x1 = t_rot[..., half_dim:]
        y0 = x0 * cos - x1 * sin
        y1 = x1 * cos + x0 * sin
        rotated = torch.cat([y0, y1], dim=-1).to(torch.float16)
        if rotary_dim < t.shape[-1]:
            return torch.cat([rotated, t_pass], dim=-1)
        return rotated

    return _apply(q), _apply(k)


# ---------------------------------------------------------------------------
# 1. RMSNorm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [1, 7, 19])
@pytest.mark.parametrize("hidden_size", [1, 3, 7, 13, 63, 127, 255, 512, 1025, 2048])
@pytest.mark.parametrize("eps", [1e-5, 1e-6])
def test_rmsnorm_parity(tokens: int, hidden_size: int, eps: float) -> None:
    x = _rand_f16((tokens, hidden_size), seed=10 + tokens + hidden_size)
    weight = _norm_weight_f16((hidden_size,), seed=20 + hidden_size)

    out = baryte_ops.rmsnorm(x, weight, eps=eps)
    ref = _ref_rmsnorm(x, weight, eps=eps)
    assert out.shape == x.shape
    assert out.dtype == torch.float16
    assert_fp16_parity(out, ref, label=f"rmsnorm({tokens},{hidden_size})")


def test_rmsnorm_3d_empty_and_non_contiguous() -> None:
    # 3D batch input
    x3 = _rand_f16((2, 7, 512), seed=31)
    w = _norm_weight_f16((512,), seed=32)
    assert_fp16_parity(baryte_ops.rmsnorm(x3, w, eps=1e-5), _ref_rmsnorm(x3, w, 1e-5))

    # Non-contiguous transposed input
    x_nc = _rand_f16((63, 7), seed=33).t()
    w_nc = _norm_weight_f16((63,), seed=34)
    assert not x_nc.is_contiguous()
    out_nc = baryte_ops.rmsnorm(x_nc, w_nc, eps=1e-5)
    assert out_nc.is_contiguous()
    assert_fp16_parity(out_nc, _ref_rmsnorm(x_nc, w_nc, 1e-5))

    # Empty input (T=0)
    x_empty = torch.empty((0, 512), device="cuda", dtype=torch.float16)
    out_empty = baryte_ops.rmsnorm(x_empty, w, eps=1e-5)
    assert out_empty.shape == (0, 512)
    assert out_empty.dtype == torch.float16


def _assert_hf_rmsnorm_parity(
    out: torch.Tensor,
    x: torch.Tensor,
    hf_mod: torch.nn.Module,
    label: str,
) -> None:
    # Single-rounding reference via real HF module executed in FP32 and cast once to FP16.
    hf_f32 = copy.deepcopy(hf_mod).float()
    ref_single_round = hf_f32(x.float()).to(torch.float16)
    assert_fp16_parity(out, ref_single_round, label=f"{label}_fp32_ref")

    # Direct FP16 HF module casts normalized hidden_states to FP16 before weight multiplication,
    # introducing up to 1 FP16 ULP (2^-9 = 0.001953125 when |out| >= 2.0) of double-rounding.
    ref_hf_f16 = hf_mod(x)
    assert_fp16_parity(
        out,
        ref_hf_f16,
        max_abs_tol=2e-3,
        min_cosine_sim=0.9999,
        label=f"{label}_hf_f16",
    )


@pytest.mark.parametrize("hidden_size,eps", [(512, 1e-5), (2048, 1e-5)])
def test_rmsnorm_huggingface_olmoe_parity(hidden_size: int, eps: float) -> None:
    hf_norm = OlmoeRMSNorm(hidden_size, eps=eps).to(device="cuda", dtype=torch.float16).eval()
    with torch.no_grad():
        hf_norm.weight.copy_(_norm_weight_f16((hidden_size,), seed=41))
        x = _rand_f16((1, 7, hidden_size), seed=42)
        out = baryte_ops.rmsnorm(x, hf_norm.weight, eps=eps)
        _assert_hf_rmsnorm_parity(out, x, hf_norm, f"hf_olmoe_rmsnorm({hidden_size})")


@pytest.mark.parametrize("hidden_size,eps", [(512, 1e-6), (2048, 1e-6)])
def test_rmsnorm_huggingface_qwen3_parity(hidden_size: int, eps: float) -> None:
    hf_norm = Qwen3MoeRMSNorm(hidden_size, eps=eps).to(device="cuda", dtype=torch.float16).eval()
    with torch.no_grad():
        hf_norm.weight.copy_(_norm_weight_f16((hidden_size,), seed=43))
        x = _rand_f16((1, 7, hidden_size), seed=44)
        out = baryte_ops.rmsnorm(x, hf_norm.weight, eps=eps)
        _assert_hf_rmsnorm_parity(out, x, hf_norm, f"hf_qwen3_rmsnorm({hidden_size})")


# ---------------------------------------------------------------------------
# 2. QKNorm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tokens,hq,hkv,head_dim,per_head,eps",
    [
        # Realistic OLMoE (full-dim q_norm/k_norm)
        (1, 4, 4, 128, False, 1e-5),
        (7, 16, 16, 128, False, 1e-5),
        # Realistic Qwen3-MoE (per-head q_norm/k_norm)
        (1, 16, 2, 128, True, 1e-6),
        (19, 32, 4, 128, True, 1e-6),
        # Odd / non-power-of-two shapes
        (7, 3, 5, 13, False, 1e-5),
        (19, 5, 3, 63, True, 1e-6),
        (3, 1, 1, 1, True, 1e-5),
    ],
)
@pytest.mark.parametrize("as_3d", [False, True])
def test_qk_norm_parity(
    tokens: int,
    hq: int,
    hkv: int,
    head_dim: int,
    per_head: bool,
    eps: float,
    as_3d: bool,
) -> None:
    q_shape = (tokens, hq, head_dim) if as_3d else (tokens, hq * head_dim)
    k_shape = (tokens, hkv, head_dim) if as_3d else (tokens, hkv * head_dim)
    qw_shape = (head_dim,) if per_head else (hq * head_dim,)
    kw_shape = (head_dim,) if per_head else (hkv * head_dim,)

    q = _rand_f16(q_shape, seed=50 + tokens + hq)
    k = _rand_f16(k_shape, seed=60 + tokens + hkv)
    qw = _norm_weight_f16(qw_shape, seed=70 + head_dim)
    kw = _norm_weight_f16(kw_shape, seed=80 + head_dim)

    q_out, k_out = baryte_ops.qk_norm(q, k, qw, kw, hq, hkv, head_dim, eps=eps, per_head=per_head)
    assert q_out.shape == q_shape
    assert k_out.shape == k_shape

    if per_head:
        q_ref = _ref_rmsnorm(q.view(tokens, hq, head_dim), qw, eps).view(q_shape)
        k_ref = _ref_rmsnorm(k.view(tokens, hkv, head_dim), kw, eps).view(k_shape)
    else:
        q_ref = _ref_rmsnorm(q.view(tokens, hq * head_dim), qw, eps).view(q_shape)
        k_ref = _ref_rmsnorm(k.view(tokens, hkv * head_dim), kw, eps).view(k_shape)

    assert_fp16_parity(q_out, q_ref, label="qk_norm_q")
    assert_fp16_parity(k_out, k_ref, label="qk_norm_k")


def test_qk_norm_huggingface_empty_and_non_contiguous() -> None:
    # HF OLMoE full-dim QK norm + HF Qwen3 per-head QK norm
    q_olmoe = _rand_f16((7, 512), seed=91)
    k_olmoe = _rand_f16((7, 512), seed=92)
    hf_q = OlmoeRMSNorm(512, eps=1e-5).to(device="cuda", dtype=torch.float16).eval()
    hf_k = OlmoeRMSNorm(512, eps=1e-5).to(device="cuda", dtype=torch.float16).eval()
    with torch.no_grad():
        hf_q.weight.copy_(_norm_weight_f16((512,), seed=93))
        hf_k.weight.copy_(_norm_weight_f16((512,), seed=94))
        qo, ko = baryte_ops.qk_norm(
            q_olmoe, k_olmoe, hf_q.weight, hf_k.weight, 4, 4, 128, eps=1e-5, per_head=False
        )
        _assert_hf_rmsnorm_parity(qo, q_olmoe, hf_q, "hf_olmoe_q_norm")
        _assert_hf_rmsnorm_parity(ko, k_olmoe, hf_k, "hf_olmoe_k_norm")

    q_qwen = _rand_f16((7, 16, 128), seed=95)
    k_qwen = _rand_f16((7, 2, 128), seed=96)
    hf_qh = Qwen3MoeRMSNorm(128, eps=1e-6).to(device="cuda", dtype=torch.float16).eval()
    hf_kh = Qwen3MoeRMSNorm(128, eps=1e-6).to(device="cuda", dtype=torch.float16).eval()
    with torch.no_grad():
        hf_qh.weight.copy_(_norm_weight_f16((128,), seed=97))
        hf_kh.weight.copy_(_norm_weight_f16((128,), seed=98))
        qo, ko = baryte_ops.qk_norm(
            q_qwen, k_qwen, hf_qh.weight, hf_kh.weight, 16, 2, 128, eps=1e-6, per_head=True
        )
        _assert_hf_rmsnorm_parity(qo, q_qwen, hf_qh, "hf_qwen3_q_norm")
        _assert_hf_rmsnorm_parity(ko, k_qwen, hf_kh, "hf_qwen3_k_norm")

    # Non-contiguous
    q_nc = _rand_f16((128, 7), seed=99).t()
    k_nc = _rand_f16((128, 7), seed=100).t()
    assert not q_nc.is_contiguous()
    qo_nc, ko_nc = baryte_ops.qk_norm(
        q_nc, k_nc, hf_qh.weight, hf_kh.weight, 1, 1, 128, eps=1e-6, per_head=True
    )
    assert qo_nc.is_contiguous() and ko_nc.is_contiguous()
    assert_fp16_parity(qo_nc, _ref_rmsnorm(q_nc, hf_qh.weight, 1e-6))
    assert_fp16_parity(ko_nc, _ref_rmsnorm(k_nc, hf_kh.weight, 1e-6))

    # Empty T=0
    q_empty = torch.empty((0, 4, 128), device="cuda", dtype=torch.float16)
    k_empty = torch.empty((0, 4, 128), device="cuda", dtype=torch.float16)
    qo_e, ko_e = baryte_ops.qk_norm(
        q_empty, k_empty, hf_q.weight, hf_k.weight, 4, 4, 128, eps=1e-5, per_head=False
    )
    assert qo_e.shape == (0, 4, 128)
    assert ko_e.shape == (0, 4, 128)


# ---------------------------------------------------------------------------
# 3. RoPE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tokens,hq,hkv,head_dim,rotary_dim,theta",
    [
        (1, 4, 4, 128, None, 10000.0),       # OLMoE decode
        (19, 16, 16, 128, None, 10000.0),    # OLMoE prefill
        (1, 32, 4, 128, None, 1000000.0),    # Qwen3-MoE decode
        (7, 16, 2, 128, None, 1000000.0),    # Qwen3-MoE prefill
        (7, 5, 3, 20, 10, 10000.0),          # Partial RoPE + odd rotary_dim/2 + odd heads
        (5, 3, 2, 128, 64, 1000000.0),       # Partial RoPE with head_dim=128
    ],
)
def test_rope_parity(
    tokens: int,
    hq: int,
    hkv: int,
    head_dim: int,
    rotary_dim: int | None,
    theta: float,
) -> None:
    q = _rand_f16((tokens, hq, head_dim), seed=110 + tokens + hq, low=-0.5, high=0.5)
    k = _rand_f16((tokens, hkv, head_dim), seed=120 + tokens + hkv, low=-0.5, high=0.5)
    positions = torch.arange(tokens, device="cuda", dtype=torch.int64) * 13 + 2

    q_out, k_out = baryte_ops.rope(q, k, positions, rope_theta=theta, rotary_dim=rotary_dim)
    rdim = head_dim if rotary_dim is None else rotary_dim
    q_ref, k_ref = _ref_rope(q, k, positions, rdim, theta)

    assert_fp16_parity(q_out, q_ref, label=f"rope_q({tokens},{head_dim},{rdim})")
    assert_fp16_parity(k_out, k_ref, label=f"rope_k({tokens},{head_dim},{rdim})")
    if rdim < head_dim:
        assert torch.equal(q_out[..., rdim:], q[..., rdim:])
        assert torch.equal(k_out[..., rdim:], k[..., rdim:])


def test_rope_huggingface_parity() -> None:
    tokens = 11
    positions_1d = torch.arange(tokens, device="cuda", dtype=torch.int64) * 5 + 1
    position_ids = positions_1d.unsqueeze(0)

    # OLMoE (theta=10000.0)
    olmoe_cfg = OlmoeConfig(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=4,
        rope_theta=10000.0,
        max_position_embeddings=256,
    )
    olmoe_rope = OlmoeRotaryEmbedding(olmoe_cfg, device="cuda")
    q_ol = _rand_f16((tokens, 4, 128), seed=131, low=-0.5, high=0.5)
    k_ol = _rand_f16((tokens, 4, 128), seed=132, low=-0.5, high=0.5)
    cos_ol, sin_ol = olmoe_rope(q_ol.unsqueeze(0), position_ids)
    q_ol_ref, k_ol_ref = olmoe_apply_rotary_pos_emb(
        q_ol.unsqueeze(0), k_ol.unsqueeze(0), cos_ol, sin_ol, unsqueeze_dim=2
    )
    q_ol_out, k_ol_out = baryte_ops.rope(q_ol, k_ol, positions_1d, rope_theta=10000.0)
    assert_fp16_parity(q_ol_out, q_ol_ref.squeeze(0), label="hf_olmoe_rope_q")
    assert_fp16_parity(k_ol_out, k_ol_ref.squeeze(0), label="hf_olmoe_rope_k")

    # Qwen3-MoE (theta=1000000.0)
    qwen_cfg = Qwen3MoeConfig(
        hidden_size=512,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        rope_theta=1000000.0,
        max_position_embeddings=256,
    )
    qwen_rope = Qwen3MoeRotaryEmbedding(qwen_cfg, device="cuda")
    q_qw = _rand_f16((tokens, 16, 128), seed=133, low=-0.5, high=0.5)
    k_qw = _rand_f16((tokens, 2, 128), seed=134, low=-0.5, high=0.5)
    cos_qw, sin_qw = qwen_rope(q_qw.unsqueeze(0), position_ids)
    q_qw_ref, k_qw_ref = qwen3_apply_rotary_pos_emb(
        q_qw.unsqueeze(0), k_qw.unsqueeze(0), cos_qw, sin_qw, unsqueeze_dim=2
    )
    q_qw_out, k_qw_out = baryte_ops.rope(q_qw, k_qw, positions_1d, rope_theta=1000000.0)
    assert_fp16_parity(q_qw_out, q_qw_ref.squeeze(0), label="hf_qwen3_rope_q")
    assert_fp16_parity(k_qw_out, k_qw_ref.squeeze(0), label="hf_qwen3_rope_k")


def test_rope_empty_and_non_contiguous() -> None:
    q_nc = _rand_f16((4, 7, 128), seed=141, low=-0.5, high=0.5).transpose(0, 1)
    k_nc = _rand_f16((2, 7, 128), seed=142, low=-0.5, high=0.5).transpose(0, 1)
    pos_nc = torch.arange(14, device="cuda", dtype=torch.int64)[::2]
    assert not q_nc.is_contiguous() and not pos_nc.is_contiguous()

    qo, ko = baryte_ops.rope(q_nc, k_nc, pos_nc, rope_theta=10000.0)
    q_ref, k_ref = _ref_rope(q_nc, k_nc, pos_nc, 128, 10000.0)
    assert qo.is_contiguous() and ko.is_contiguous()
    assert_fp16_parity(qo, q_ref)
    assert_fp16_parity(ko, k_ref)

    q_empty = torch.empty((0, 4, 128), device="cuda", dtype=torch.float16)
    k_empty = torch.empty((0, 2, 128), device="cuda", dtype=torch.float16)
    pos_empty = torch.empty((0,), device="cuda", dtype=torch.int64)
    qo_e, ko_e = baryte_ops.rope(q_empty, k_empty, pos_empty)
    assert qo_e.shape == (0, 4, 128)
    assert ko_e.shape == (0, 2, 128)


@pytest.mark.parametrize(
    "tokens,hq,hkv,head_dim,rotary_dim,theta",
    [
        (1, 16, 16, 128, 128, 10000.0),      # OLMoE decode (1 warp/block vec2)
        (17, 32, 4, 128, 128, 1000000.0),    # Qwen3 prefill (4 warps/block vec2)
        (7, 5, 3, 20, 10, 10000.0),          # Partial + odd half_dim (scalar path)
        (5, 3, 2, 128, 64, 1000000.0),       # Partial head_dim=128
    ],
)
def test_rope_precomputed_tables_parity_and_exact_match(
    tokens: int,
    hq: int,
    hkv: int,
    head_dim: int,
    rotary_dim: int,
    theta: float,
) -> None:
    max_seq_len = 512
    cos_tbl, sin_tbl = baryte_ops.build_rope_tables(max_seq_len, rotary_dim, rope_theta=theta)
    assert cos_tbl.shape == (max_seq_len, rotary_dim // 2)
    assert sin_tbl.shape == (max_seq_len, rotary_dim // 2)
    assert cos_tbl.dtype == torch.float32 and sin_tbl.dtype == torch.float32

    q = _rand_f16((tokens, hq, head_dim), seed=145 + tokens + hq, low=-0.5, high=0.5)
    k = _rand_f16((tokens, hkv, head_dim), seed=146 + tokens + hkv, low=-0.5, high=0.5)
    positions = (torch.arange(tokens, device="cuda", dtype=torch.int64) * 19 + 3) % max_seq_len

    q_otf, k_otf = baryte_ops.rope(q, k, positions, rope_theta=theta, rotary_dim=rotary_dim)
    q_tbl, k_tbl = baryte_ops.rope_with_tables(q, k, positions, cos_tbl, sin_tbl)

    # Precomputed FP64->FP32 table lookup must match on-the-fly FP64 RoPE bit-for-bit.
    assert torch.equal(q_tbl, q_otf)
    assert torch.equal(k_tbl, k_otf)


def test_rope_tables_oob_nan_and_opcheck() -> None:
    max_seq_len = 32
    cos_tbl, sin_tbl = baryte_ops.build_rope_tables(max_seq_len, 64, rope_theta=10000.0)
    q = _rand_f16((3, 4, 128), seed=147, low=-0.5, high=0.5)
    k = _rand_f16((3, 2, 128), seed=148, low=-0.5, high=0.5)
    positions = torch.tensor([-1, 7, max_seq_len], device="cuda", dtype=torch.int64)

    q_out, k_out = baryte_ops.rope_with_tables(q, k, positions, cos_tbl, sin_tbl)
    assert torch.isnan(q_out[0, :, :64]).all() and torch.isnan(q_out[2, :, :64]).all()
    assert torch.isnan(k_out[0, :, :64]).all() and torch.isnan(k_out[2, :, :64]).all()
    assert torch.equal(q_out[0, :, 64:], q[0, :, 64:])
    assert torch.isfinite(q_out[1]).all() and torch.isfinite(k_out[1]).all()

    # torch.library opcheck on both new precomputed-table ops
    c_op = torch.empty((16, 32), device="cuda", dtype=torch.float32)
    s_op = torch.empty((16, 32), device="cuda", dtype=torch.float32)
    torch.library.opcheck(torch.ops.baryte.build_rope_tables, (c_op, s_op, 10000.0))

    valid_pos = torch.tensor([0, 3, 15], device="cuda", dtype=torch.int64)
    torch.library.opcheck(
        torch.ops.baryte.rope_with_tables,
        (q, k, valid_pos, cos_tbl, sin_tbl),
    )


# ---------------------------------------------------------------------------
# 4. SwiGLU & SwiGLU Fused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(1,), (7,), (13,), (19, 63), (7, 127), (4, 255), (3, 1025), (8, 512)])
def test_swiglu_and_fused_parity(shape: tuple[int, ...]) -> None:
    gate = _rand_f16(shape, seed=150 + len(shape) + shape[-1], low=-1.0, high=1.0)
    up = _rand_f16(shape, seed=160 + len(shape) + shape[-1], low=-1.0, high=1.0)
    ref = (F.silu(gate.float()) * up.float()).to(torch.float16)

    out = baryte_ops.swiglu(gate, up)
    assert out.shape == shape
    assert_fp16_parity(out, ref, label=f"swiglu{shape}")

    gate_up = torch.cat([gate, up], dim=-1)
    out_fused = baryte_ops.swiglu_fused(gate_up)
    assert out_fused.shape == shape
    assert_fp16_parity(out_fused, ref, label=f"swiglu_fused{shape}")


def test_swiglu_empty_and_non_contiguous() -> None:
    gate_nc = _rand_f16((13, 7), seed=171, low=-1.0, high=1.0).t()
    up_nc = _rand_f16((13, 7), seed=172, low=-1.0, high=1.0).t()
    assert not gate_nc.is_contiguous()
    out = baryte_ops.swiglu(gate_nc, up_nc)
    assert out.is_contiguous()
    assert_fp16_parity(out, (F.silu(gate_nc.float()) * up_nc.float()).to(torch.float16))

    gu_slice = _rand_f16((7, 26), seed=173, low=-1.0, high=1.0)[::2, :]
    assert not gu_slice.is_contiguous()
    g_part, u_part = gu_slice.chunk(2, dim=-1)
    assert_fp16_parity(
        baryte_ops.swiglu_fused(gu_slice),
        (F.silu(g_part.float()) * u_part.float()).to(torch.float16),
    )

    e_g = torch.empty((0, 256), device="cuda", dtype=torch.float16)
    e_u = torch.empty((0, 256), device="cuda", dtype=torch.float16)
    e_gu = torch.empty((0, 512), device="cuda", dtype=torch.float16)
    assert baryte_ops.swiglu(e_g, e_u).shape == (0, 256)
    assert baryte_ops.swiglu_fused(e_gu).shape == (0, 256)


# ---------------------------------------------------------------------------
# 5. Embedding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hidden_size", [1, 3, 7, 13, 63, 127, 255, 512, 1025, 2048])
@pytest.mark.parametrize("id_dtype", [torch.int64, torch.int32])
def test_embedding_parity(hidden_size: int, id_dtype: torch.dtype) -> None:
    vocab_size = 64
    weight = _rand_f16((vocab_size, hidden_size), seed=180 + hidden_size)
    token_ids = torch.tensor([0, 7, 63, 15, 31, 42, 1], device="cuda", dtype=id_dtype)

    out = baryte_ops.embedding(weight, token_ids)
    ref = F.embedding(token_ids.long(), weight)
    assert out.shape == (7, hidden_size)
    assert_fp16_parity(out, ref, label=f"embedding({hidden_size},{id_dtype})")

    # OOB token IDs are safely zeroed rather than faulting
    oob_ids = torch.tensor([-1, 0, vocab_size, 63, 999], device="cuda", dtype=id_dtype)
    out_oob = baryte_ops.embedding(weight, oob_ids)
    assert torch.equal(out_oob[0], torch.zeros(hidden_size, device="cuda", dtype=torch.float16))
    assert torch.equal(out_oob[2], torch.zeros(hidden_size, device="cuda", dtype=torch.float16))
    assert torch.equal(out_oob[4], torch.zeros(hidden_size, device="cuda", dtype=torch.float16))
    assert torch.equal(out_oob[1], weight[0])
    assert torch.equal(out_oob[3], weight[63])


def test_embedding_2d_empty_and_non_contiguous() -> None:
    weight_nc = _rand_f16((127, 32), seed=191).t()  # [32, 127] non-contiguous
    ids_2d = torch.tensor([[1, 5, 31], [0, 12, 7]], device="cuda", dtype=torch.int64)
    ids_nc = ids_2d[:, ::2]
    assert not weight_nc.is_contiguous() and not ids_nc.is_contiguous()

    out = baryte_ops.embedding(weight_nc, ids_nc)
    assert out.is_contiguous()
    assert out.shape == (2, 2, 127)
    assert_fp16_parity(out, F.embedding(ids_nc, weight_nc))

    empty_ids = torch.empty((0,), device="cuda", dtype=torch.int64)
    out_e = baryte_ops.embedding(weight_nc.contiguous(), empty_ids)
    assert out_e.shape == (0, 127)


# ---------------------------------------------------------------------------
# 6. Linear FP16 & GEMM FP16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 13, 17),
        (7, 33, 65),
        (19, 127, 259),
        (1, 512, 512),     # mini-olmoe decode
        (8, 2048, 512),    # mini-qwen3-moe Q proj
        (8, 512, 2048),    # OLMoE-1B-7B down proj / Qwen3-30B-A3B kv proj
        (4, 4096, 2048),   # Qwen3-30B-A3B Q proj
    ],
)
@pytest.mark.parametrize("with_bias", [False, True])
def test_linear_fp16_parity(m: int, n: int, k: int, with_bias: bool) -> None:
    x = _randn_f16((m, k), seed=200 + m + k, std=0.25)
    weight = _randn_f16((n, k), seed=210 + n + k, std=0.02)
    bias = _randn_f16((n,), seed=220 + n, std=0.1) if with_bias else None

    out = baryte_ops.linear_fp16(x, weight, bias=bias)
    ref = F.linear(x.float(), weight.float(), bias.float() if bias is not None else None).to(
        torch.float16
    )
    assert out.shape == (m, n)
    assert_fp16_parity(out, ref, label=f"linear_fp16({m},{n},{k},bias={with_bias})")


def test_linear_fp16_3d_empty_and_non_contiguous() -> None:
    x_nc = _randn_f16((512, 2, 7), seed=231, std=0.25).permute(1, 2, 0)  # [2, 7, 512]
    w_nc = _randn_f16((512, 256), seed=232, std=0.02).t()               # [256, 512]
    b = _randn_f16((256,), seed=233, std=0.1)
    assert not x_nc.is_contiguous() and not w_nc.is_contiguous()

    out = baryte_ops.linear_fp16(x_nc, w_nc, bias=b)
    ref = F.linear(x_nc.float(), w_nc.float(), b.float()).to(torch.float16)
    assert out.is_contiguous() and out.shape == (2, 7, 256)
    assert_fp16_parity(out, ref)

    x_empty = torch.empty((0, 512), device="cuda", dtype=torch.float16)
    out_empty = baryte_ops.linear_fp16(x_empty, w_nc.contiguous(), bias=b)
    assert out_empty.shape == (0, 256)


@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("m,n,k", [(1, 13, 17), (7, 33, 65), (19, 127, 259)])
def test_gemm_fp16_all_transposes(
    trans_a: bool, trans_b: bool, m: int, n: int, k: int
) -> None:
    scale = 0.25 / math.sqrt(float(k))
    a_shape = (k, m) if trans_a else (m, k)
    b_shape = (n, k) if trans_b else (k, n)
    a = _randn_f16(a_shape, seed=240 + m + n, std=scale)
    b = _randn_f16(b_shape, seed=250 + n + k, std=scale)
    c = _randn_f16((m, n), seed=260 + m + k, std=0.25)
    c_snapshot = c.clone()

    alpha = 1.25
    beta = -0.5
    out = baryte_ops.gemm_fp16(
        a, b, trans_a=trans_a, trans_b=trans_b, alpha=alpha, beta=beta, c=c
    )
    assert torch.equal(c, c_snapshot), "gemm_fp16 must not mutate input tensor c"

    a_op = a.float().t() if trans_a else a.float()
    b_op = b.float().t() if trans_b else b.float()
    ref = (alpha * (a_op @ b_op) + beta * c.float()).to(torch.float16)
    assert_fp16_parity(out, ref, label=f"gemm({m},{n},{k},ta={trans_a},tb={trans_b})")


def test_gemm_fp16_empty_k0_and_non_contiguous() -> None:
    # Non-contiguous inputs
    a_nc = _randn_f16((33, 7), seed=271, std=0.1).t()   # [7, 33]
    b_nc = _randn_f16((19, 33), seed=272, std=0.1).t()  # [33, 19]
    assert not a_nc.is_contiguous() and not b_nc.is_contiguous()
    out_nc = baryte_ops.gemm_fp16(a_nc, b_nc)
    assert out_nc.is_contiguous()
    assert_fp16_parity(out_nc, (a_nc.float() @ b_nc.float()).to(torch.float16))

    # k == 0 with beta == 0 and beta != 0
    a_k0 = torch.empty((7, 0), device="cuda", dtype=torch.float16)
    b_k0 = torch.empty((0, 13), device="cuda", dtype=torch.float16)
    out_k0 = baryte_ops.gemm_fp16(a_k0, b_k0)
    assert torch.equal(out_k0, torch.zeros((7, 13), device="cuda", dtype=torch.float16))

    c_k0 = _randn_f16((7, 13), seed=273, std=0.5)
    out_k0_beta = baryte_ops.gemm_fp16(a_k0, b_k0, beta=-0.5, c=c_k0)
    assert_fp16_parity(out_k0_beta, (-0.5 * c_k0.float()).to(torch.float16))

    # m == 0 and n == 0
    assert baryte_ops.gemm_fp16(
        torch.empty((0, 17), device="cuda", dtype=torch.float16),
        torch.empty((17, 13), device="cuda", dtype=torch.float16),
    ).shape == (0, 13)
    assert baryte_ops.gemm_fp16(
        torch.empty((7, 17), device="cuda", dtype=torch.float16),
        torch.empty((17, 0), device="cuda", dtype=torch.float16),
    ).shape == (7, 0)


# ---------------------------------------------------------------------------
# 7. torch.library.opcheck for all 8 ops
# ---------------------------------------------------------------------------


def test_all_ops_torch_library_opcheck() -> None:
    x = _rand_f16((4, 64), seed=301)
    w = _norm_weight_f16((64,), seed=302)
    torch.library.opcheck(torch.ops.baryte.rmsnorm, (x, w, 1e-5))

    q3 = _rand_f16((4, 4, 32), seed=303)
    k3 = _rand_f16((4, 2, 32), seed=304)
    qw_full = _norm_weight_f16((128,), seed=305)
    kw_full = _norm_weight_f16((64,), seed=306)
    qw_head = _norm_weight_f16((32,), seed=307)
    kw_head = _norm_weight_f16((32,), seed=308)
    torch.library.opcheck(
        torch.ops.baryte.qk_norm, (q3, k3, qw_full, kw_full, 4, 2, 32, 1e-5, False)
    )
    torch.library.opcheck(
        torch.ops.baryte.qk_norm, (q3, k3, qw_head, kw_head, 4, 2, 32, 1e-6, True)
    )

    pos = torch.arange(4, device="cuda", dtype=torch.int64)
    torch.library.opcheck(torch.ops.baryte.rope, (q3, k3, pos, 16, 10000.0))

    g = _rand_f16((4, 32), seed=309)
    u = _rand_f16((4, 32), seed=310)
    torch.library.opcheck(torch.ops.baryte.swiglu, (g, u))

    gu = _rand_f16((4, 64), seed=311)
    torch.library.opcheck(torch.ops.baryte.swiglu_fused, (gu,))

    emb_w = _rand_f16((16, 32), seed=312)
    ids64 = torch.tensor([1, 3, 7, 15], device="cuda", dtype=torch.int64)
    ids32 = torch.tensor([1, 3, 7, 15], device="cuda", dtype=torch.int32)
    torch.library.opcheck(torch.ops.baryte.embedding, (emb_w, ids64))
    torch.library.opcheck(torch.ops.baryte.embedding, (emb_w, ids32))

    lin_w = _randn_f16((32, 64), seed=313, std=0.02)
    lin_b = _randn_f16((32,), seed=314, std=0.1)
    torch.library.opcheck(torch.ops.baryte.linear_fp16, (x, lin_w, None))
    torch.library.opcheck(torch.ops.baryte.linear_fp16, (x, lin_w, lin_b))

    a = _randn_f16((4, 16), seed=315, std=0.1)
    b = _randn_f16((16, 8), seed=316, std=0.1)
    c = _randn_f16((4, 8), seed=317, std=0.1)
    torch.library.opcheck(torch.ops.baryte.gemm_fp16, (a, b, False, False, 1.0, 0.0, None))
    torch.library.opcheck(torch.ops.baryte.gemm_fp16, (a, b, False, False, 1.5, -0.5, c))


# ---------------------------------------------------------------------------
# 8. Input validation error tests
# ---------------------------------------------------------------------------


def test_validation_errors() -> None:
    # RMSNorm: CPU, dtype, shape mismatch
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.rmsnorm(torch.randn(4, 16, dtype=torch.float16), torch.ones(16, dtype=torch.float16))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.rmsnorm(
            torch.randn(4, 16, device="cuda", dtype=torch.float32),
            torch.ones(16, device="cuda", dtype=torch.float32),
        )
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.rmsnorm(
            torch.randn(4, 16, device="cuda", dtype=torch.float16),
            torch.ones(32, device="cuda", dtype=torch.float16),
        )

    # QKNorm: token mismatch, weight shape mismatch, CPU
    q = _rand_f16((4, 4, 16))
    k = _rand_f16((4, 2, 16))
    qw = _norm_weight_f16((64,))
    kw = _norm_weight_f16((32,))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.qk_norm(q.cpu(), k.cpu(), qw.cpu(), kw.cpu(), 4, 2, 16)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.qk_norm(q, _rand_f16((3, 2, 16)), qw, kw, 4, 2, 16, per_head=False)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.qk_norm(q, k, qw, kw, 4, 2, 16, per_head=True)

    # RoPE: odd rotary_dim, rotary_dim > head_dim, wrong positions dtype, theta <= 0
    pos = torch.arange(4, device="cuda", dtype=torch.int64)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.rope(q, k, pos, rotary_dim=7)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.rope(q, k, pos, rotary_dim=32)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.rope(q, k, pos.to(torch.int32), rotary_dim=16)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.rope(q, k, pos, rope_theta=0.0, rotary_dim=16)

    # SwiGLU / SwiGLU fused: shape mismatch, odd last dim, dtype
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.swiglu(_rand_f16((4, 16)), _rand_f16((4, 32)))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.swiglu_fused(_rand_f16((4, 15)))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.swiglu_fused(torch.randn(4, 16, device="cuda", dtype=torch.float32))

    # Embedding: bad token_ids dtype, non-2D weight, CPU
    emb_w = _rand_f16((16, 8))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.embedding(emb_w, torch.zeros(4, device="cuda", dtype=torch.float32))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.embedding(_rand_f16((16,)), torch.zeros(4, device="cuda", dtype=torch.int64))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.embedding(emb_w.cpu(), torch.zeros(4, dtype=torch.int64))

    # Linear FP16: K mismatch, bad bias shape, dtype
    x = _rand_f16((4, 16))
    w = _rand_f16((8, 16))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.linear_fp16(x, _rand_f16((8, 12)))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.linear_fp16(x, w, bias=_rand_f16((10,)))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.linear_fp16(x.float(), w.float())

    # GEMM FP16: beta != 0 without c, K mismatch, c shape mismatch, CPU
    a = _rand_f16((4, 16))
    b = _rand_f16((16, 8))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.gemm_fp16(a, b, beta=0.5, c=None)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.gemm_fp16(a, _rand_f16((12, 8)))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.gemm_fp16(a, b, beta=1.0, c=_rand_f16((4, 10)))
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.gemm_fp16(a.cpu(), b.cpu())
