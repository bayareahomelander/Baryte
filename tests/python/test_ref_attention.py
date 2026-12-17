"""PyTorch numerical parity, autoregressive decode loop, opcheck, and validation tests for D1.3."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import baryte_ops
from eval.parity import assert_fp16_parity

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required for reference attention tests"
)


def _detect_sdpa_enable_gqa() -> bool:
    try:
        q_probe = torch.empty((1, 2, 1, 1), dtype=torch.float32)
        k_probe = torch.empty((1, 1, 1, 1), dtype=torch.float32)
        F.scaled_dot_product_attention(q_probe, k_probe, k_probe, enable_gqa=True)
        return True
    except (TypeError, RuntimeError):
        return False


_SDPA_SUPPORTS_ENABLE_GQA = _detect_sdpa_enable_gqa()


def _rand_f16(
    shape: tuple[int, ...],
    *,
    seed: int = 42,
    low: float = -0.5,
    high: float = 0.5,
) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (low + (high - low) * torch.rand(shape, device="cuda", dtype=torch.float32, generator=gen)).to(
        torch.float16
    )


def _sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    past_len: int = 0,
    scale: float = 0.0,
    causal: bool = True,
    dtype: torch.dtype = torch.float32,
    use_enable_gqa: bool = False,
) -> torch.Tensor:
    """Computes SDPA reference matching Baryte's [..., T, H, D] layout and past_len causal semantics."""
    squeezed = q.dim() == 3
    q4 = q.unsqueeze(0) if squeezed else q
    k4 = k.unsqueeze(0) if squeezed else k
    v4 = v.unsqueeze(0) if squeezed else v

    q_len = q4.shape[1]
    kv_len = k4.shape[1]
    num_q_heads = q4.shape[2]
    num_kv_heads = k4.shape[2]
    head_dim = q4.shape[3]

    if q_len == 0 or kv_len == 0:
        out = torch.zeros_like(q4, dtype=torch.float16)
        return out.squeeze(0) if squeezed else out

    # [B, T, H, D] -> [B, H, T, D]
    qh = q4.transpose(1, 2).to(dtype)
    kh = k4.transpose(1, 2).to(dtype)
    vh = v4.transpose(1, 2).to(dtype)

    resolved_scale = (1.0 / math.sqrt(float(head_dim))) if scale <= 0.0 else float(scale)

    sdpa_kwargs: dict[str, object] = {"scale": resolved_scale}
    if num_q_heads != num_kv_heads:
        if use_enable_gqa and _SDPA_SUPPORTS_ENABLE_GQA:
            sdpa_kwargs["enable_gqa"] = True
        else:
            repeat_factor = num_q_heads // num_kv_heads
            kh = kh.repeat_interleave(repeat_factor, dim=1)
            vh = vh.repeat_interleave(repeat_factor, dim=1)

    if causal:
        if past_len == 0 and q_len == kv_len:
            sdpa_kwargs["is_causal"] = True
        else:
            q_pos = past_len + torch.arange(q_len, device=q.device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos
            sdpa_kwargs["attn_mask"] = attn_mask
            sdpa_kwargs["is_causal"] = False
    else:
        sdpa_kwargs["is_causal"] = False

    out = F.scaled_dot_product_attention(qh, kh, vh, **sdpa_kwargs)
    out = out.transpose(1, 2).contiguous().to(torch.float16)
    return out.squeeze(0) if squeezed else out


def _assert_attention_parity(
    actual: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    past_len: int = 0,
    scale: float = 0.0,
    causal: bool = True,
    label: str = "",
) -> None:
    ref_fp32 = _sdpa_reference(
        q, k, v, past_len=past_len, scale=scale, causal=causal, dtype=torch.float32
    )
    assert_fp16_parity(actual, ref_fp32, label=f"{label}_fp32")

    ref_fp16 = _sdpa_reference(
        q, k, v, past_len=past_len, scale=scale, causal=causal, dtype=torch.float16
    )
    assert_fp16_parity(actual, ref_fp16, label=f"{label}_fp16")

    if _SDPA_SUPPORTS_ENABLE_GQA and q.shape[-2] != k.shape[-2]:
        ref_gqa = _sdpa_reference(
            q,
            k,
            v,
            past_len=past_len,
            scale=scale,
            causal=causal,
            dtype=torch.float32,
            use_enable_gqa=True,
        )
        assert_fp16_parity(actual, ref_gqa, label=f"{label}_enable_gqa")


# ---------------------------------------------------------------------------
# 1. Prefill attention parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "batch_size,q_len,kv_len,past_len,hq,hkv,head_dim,causal",
    [
        # OLMoE-1B-7B geometry (16/16 MHA, D=128)
        (1, 1, 1, 0, 16, 16, 128, True),
        (1, 19, 19, 0, 16, 16, 128, True),
        (3, 65, 65, 0, 16, 16, 128, True),
        # Qwen3-30B-A3B geometry (32/4 GQA, D=128)
        (1, 7, 7, 0, 32, 4, 128, True),
        (3, 19, 129, 110, 32, 4, 128, True),
        (1, 7, 513, 506, 32, 4, 128, True),
        # Odd / non-power-of-two head_dim, odd GQA, MQA, non-causal, large head_dim=320
        (1, 7, 17, 10, 9, 3, 64, True),
        (3, 19, 19, 0, 8, 2, 65, True),
        (1, 7, 17, 0, 8, 1, 96, False),
        (3, 19, 33, 14, 12, 4, 130, True),
        (1, 7, 17, 10, 8, 2, 320, True),
        (1, 7, 17, 0, 16, 16, 128, False),
    ],
)
@pytest.mark.parametrize("as_3d", [False, True])
def test_ref_prefill_attention_parity(
    batch_size: int,
    q_len: int,
    kv_len: int,
    past_len: int,
    hq: int,
    hkv: int,
    head_dim: int,
    causal: bool,
    as_3d: bool,
) -> None:
    if as_3d and batch_size != 1:
        pytest.skip("3D unbatched tensors correspond to batch_size=1")

    q_shape = (q_len, hq, head_dim) if as_3d else (batch_size, q_len, hq, head_dim)
    kv_shape = (kv_len, hkv, head_dim) if as_3d else (batch_size, kv_len, hkv, head_dim)

    q = _rand_f16(q_shape, seed=10 + q_len + head_dim)
    k = _rand_f16(kv_shape, seed=20 + kv_len + head_dim)
    v = _rand_f16(kv_shape, seed=30 + kv_len + head_dim)

    out = baryte_ops.ref_prefill_attention(q, k, v, past_len=past_len, causal=causal)
    assert out.shape == q_shape
    assert out.dtype == torch.float16
    assert out.is_contiguous()
    _assert_attention_parity(
        out,
        q,
        k,
        v,
        past_len=past_len,
        causal=causal,
        label=f"prefill(B={batch_size},Q={q_len},KV={kv_len},P={past_len},Hq={hq},Hkv={hkv},D={head_dim},c={causal},3d={as_3d})",
    )


def test_ref_prefill_custom_scale_non_contiguous_and_empty() -> None:
    # Custom scale
    q = _rand_f16((2, 7, 16, 128), seed=41)
    k = _rand_f16((2, 17, 4, 128), seed=42)
    v = _rand_f16((2, 17, 4, 128), seed=43)
    out_scale = baryte_ops.ref_prefill_attention(q, k, v, past_len=10, scale=0.05, causal=True)
    _assert_attention_parity(out_scale, q, k, v, past_len=10, scale=0.05, causal=True, label="prefill_scale")

    # Non-contiguous 4D inputs
    q_nc = _rand_f16((2, 16, 7, 128), seed=44).transpose(1, 2)
    k_nc = _rand_f16((2, 4, 17, 128), seed=45).transpose(1, 2)
    v_nc = _rand_f16((2, 4, 17, 128), seed=46).transpose(1, 2)
    assert not q_nc.is_contiguous() and not k_nc.is_contiguous() and not v_nc.is_contiguous()
    out_nc = baryte_ops.ref_prefill_attention(q_nc, k_nc, v_nc, past_len=10, causal=True)
    assert out_nc.is_contiguous()
    _assert_attention_parity(out_nc, q_nc, k_nc, v_nc, past_len=10, causal=True, label="prefill_nc")

    # Empty q_len == 0
    q_empty = torch.empty((2, 0, 16, 128), device="cuda", dtype=torch.float16)
    out_q0 = baryte_ops.ref_prefill_attention(q_empty, k, v, past_len=0, causal=True)
    assert out_q0.shape == (2, 0, 16, 128)
    assert out_q0.dtype == torch.float16

    # Empty kv_len == 0 -> exact zeros
    k_empty = torch.empty((2, 0, 4, 128), device="cuda", dtype=torch.float16)
    v_empty = torch.empty((2, 0, 4, 128), device="cuda", dtype=torch.float16)
    out_kv0 = baryte_ops.ref_prefill_attention(q, k_empty, v_empty, past_len=0, causal=True)
    assert torch.equal(out_kv0, torch.zeros_like(q))


# ---------------------------------------------------------------------------
# 2. Decode attention parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "batch_size,kv_len,kv_stride,hq,hkv,head_dim",
    [
        # Short kv_len (< num_warps) & OLMoE / Qwen3 geometries
        (1, 1, 16, 16, 16, 128),
        (3, 3, 16, 32, 4, 128),
        (1, 17, 32, 16, 16, 128),
        (3, 129, 256, 32, 4, 128),
        (1, 513, 600, 32, 4, 128),
        # Odd / non-power-of-two head_dim and large head_dim=320
        (1, 17, 17, 9, 3, 64),
        (3, 17, 32, 8, 2, 65),
        (1, 129, 150, 8, 1, 96),
        (3, 17, 32, 12, 4, 130),
        (1, 17, 32, 8, 2, 320),
    ],
)
@pytest.mark.parametrize("as_3d", [False, True])
def test_ref_decode_attention_parity(
    batch_size: int,
    kv_len: int,
    kv_stride: int,
    hq: int,
    hkv: int,
    head_dim: int,
    as_3d: bool,
) -> None:
    if as_3d and batch_size != 1:
        pytest.skip("2D/3D unbatched decode corresponds to batch_size=1")

    q_shape = (hq, head_dim) if as_3d else (batch_size, hq, head_dim)
    cache_shape = (kv_stride, hkv, head_dim) if as_3d else (batch_size, kv_stride, hkv, head_dim)

    q = _rand_f16(q_shape, seed=50 + kv_len + head_dim)
    # Fill unused suffix [kv_len:kv_stride] with NaN to ensure kernel never reads past kv_len
    k_cache = torch.full(cache_shape, float("nan"), device="cuda", dtype=torch.float16)
    v_cache = torch.full(cache_shape, float("nan"), device="cuda", dtype=torch.float16)

    k_active = _rand_f16(
        (kv_len, hkv, head_dim) if as_3d else (batch_size, kv_len, hkv, head_dim),
        seed=60 + kv_len + head_dim,
    )
    v_active = _rand_f16(
        (kv_len, hkv, head_dim) if as_3d else (batch_size, kv_len, hkv, head_dim),
        seed=70 + kv_len + head_dim,
    )
    if as_3d:
        k_cache[:kv_len].copy_(k_active)
        v_cache[:kv_len].copy_(v_active)
    else:
        k_cache[:, :kv_len].copy_(k_active)
        v_cache[:, :kv_len].copy_(v_active)

    out = baryte_ops.ref_decode_attention(q, k_cache, v_cache, kv_len=kv_len)
    assert out.shape == q_shape
    assert out.dtype == torch.float16

    q_prefill = q.unsqueeze(0) if as_3d else q.unsqueeze(1)
    _assert_attention_parity(
        out.unsqueeze(0) if as_3d else out.unsqueeze(1),
        q_prefill,
        k_active,
        v_active,
        past_len=0,
        causal=False,
        label=f"decode(B={batch_size},KV={kv_len}/{kv_stride},Hq={hq},Hkv={hkv},D={head_dim},3d={as_3d})",
    )


def test_ref_decode_default_kv_len_custom_scale_non_contiguous_and_empty() -> None:
    # Default kv_len=-1 reads full kv_stride
    q = _rand_f16((2, 16, 128), seed=81)
    k = _rand_f16((2, 19, 4, 128), seed=82)
    v = _rand_f16((2, 19, 4, 128), seed=83)
    out_def = baryte_ops.ref_decode_attention(q, k, v, scale=0.07)
    _assert_attention_parity(
        out_def.unsqueeze(1),
        q.unsqueeze(1),
        k,
        v,
        past_len=0,
        scale=0.07,
        causal=False,
        label="decode_default_len_scale",
    )

    # Non-contiguous inputs
    q_nc = _rand_f16((16, 2, 128), seed=84).transpose(0, 1)
    k_nc = _rand_f16((2, 4, 24, 128), seed=85).transpose(1, 2)
    v_nc = _rand_f16((2, 4, 24, 128), seed=86).transpose(1, 2)
    assert not q_nc.is_contiguous() and not k_nc.is_contiguous()
    out_nc = baryte_ops.ref_decode_attention(q_nc, k_nc, v_nc, kv_len=17)
    assert out_nc.is_contiguous()
    _assert_attention_parity(
        out_nc.unsqueeze(1),
        q_nc.unsqueeze(1),
        k_nc[:, :17].contiguous(),
        v_nc[:, :17].contiguous(),
        past_len=0,
        causal=False,
        label="decode_nc",
    )

    # kv_len == 0 -> exact zeros
    out_zero = baryte_ops.ref_decode_attention(q, k, v, kv_len=0)
    assert torch.equal(out_zero, torch.zeros_like(q))


# ---------------------------------------------------------------------------
# 3. KV-cache append + multi-step autoregressive decode loop
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("as_3d", [False, True])
def test_kv_cache_append_standalone(as_3d: bool) -> None:
    b, max_seq, hkv, d = 2, 24, 4, 65
    k_cache = torch.full(
        (max_seq, hkv, d) if as_3d else (b, max_seq, hkv, d),
        -7.0,
        device="cuda",
        dtype=torch.float16,
    )
    v_cache = torch.full_like(k_cache, 9.0)

    k_new_nc = _rand_f16((hkv, 5, d) if as_3d else (b, hkv, 5, d), seed=91).transpose(-3, -2)
    v_new_nc = _rand_f16((hkv, 5, d) if as_3d else (b, hkv, 5, d), seed=92).transpose(-3, -2)
    assert not k_new_nc.is_contiguous() and not v_new_nc.is_contiguous()

    ret = baryte_ops.kv_cache_append(k_new_nc, v_new_nc, k_cache, v_cache, past_len=7)
    assert ret is None

    if as_3d:
        assert torch.equal(k_cache[:7], torch.full((7, hkv, d), -7.0, device="cuda", dtype=torch.float16))
        assert torch.equal(k_cache[7:12], k_new_nc.contiguous())
        assert torch.equal(k_cache[12:], torch.full((max_seq - 12, hkv, d), -7.0, device="cuda", dtype=torch.float16))
        assert torch.equal(v_cache[7:12], v_new_nc.contiguous())
    else:
        assert torch.equal(k_cache[:, :7], torch.full((b, 7, hkv, d), -7.0, device="cuda", dtype=torch.float16))
        assert torch.equal(k_cache[:, 7:12], k_new_nc.contiguous())
        assert torch.equal(k_cache[:, 12:], torch.full((b, max_seq - 12, hkv, d), -7.0, device="cuda", dtype=torch.float16))
        assert torch.equal(v_cache[:, 7:12], v_new_nc.contiguous())

    # Empty append T=0 is a valid no-op
    k_empty = torch.empty((0, hkv, d) if as_3d else (b, 0, hkv, d), device="cuda", dtype=torch.float16)
    v_empty = torch.empty_like(k_empty)
    baryte_ops.kv_cache_append(k_empty, v_empty, k_cache, v_cache, past_len=12)


@pytest.mark.parametrize("hq,hkv", [(16, 16), (32, 4)])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_autoregressive_prefill_and_8_decode_steps(
    hq: int,
    hkv: int,
    batch_size: int,
) -> None:
    head_dim = 128
    t_prefill = 13
    decode_steps = 8
    max_seq_len = 32  # Strictly > t_prefill + decode_steps

    # Pre-allocate caches with NaNs to verify out-of-window slots are never read
    k_cache = torch.full((batch_size, max_seq_len, hkv, head_dim), float("nan"), device="cuda", dtype=torch.float16)
    v_cache = torch.full((batch_size, max_seq_len, hkv, head_dim), float("nan"), device="cuda", dtype=torch.float16)

    q_prefill = _rand_f16((batch_size, t_prefill, hq, head_dim), seed=101 + hq + batch_size)
    k_prefill = _rand_f16((batch_size, t_prefill, hkv, head_dim), seed=102 + hkv + batch_size)
    v_prefill = _rand_f16((batch_size, t_prefill, hkv, head_dim), seed=103 + hkv + batch_size)

    baryte_ops.kv_cache_append(k_prefill, v_prefill, k_cache, v_cache, past_len=0)
    out_prefill = baryte_ops.ref_prefill_attention(
        q_prefill,
        k_cache[:, :t_prefill],
        v_cache[:, :t_prefill],
        past_len=0,
        causal=True,
    )
    _assert_attention_parity(
        out_prefill,
        q_prefill,
        k_prefill,
        v_prefill,
        past_len=0,
        causal=True,
        label=f"ar_prefill(Hq={hq},Hkv={hkv},B={batch_size})",
    )

    for step in range(decode_steps):
        past_len = t_prefill + step
        kv_len = past_len + 1
        seed_base = 200 + step * 10 + hq + batch_size

        q_step = _rand_f16((batch_size, hq, head_dim), seed=seed_base + 1)
        k_step = _rand_f16((batch_size, 1, hkv, head_dim), seed=seed_base + 2)
        v_step = _rand_f16((batch_size, 1, hkv, head_dim), seed=seed_base + 3)

        baryte_ops.kv_cache_append(k_step, v_step, k_cache, v_cache, past_len=past_len)
        out_step = baryte_ops.ref_decode_attention(q_step, k_cache, v_cache, kv_len=kv_len)

        _assert_attention_parity(
            out_step.unsqueeze(1),
            q_step.unsqueeze(1),
            k_cache[:, :kv_len].contiguous(),
            v_cache[:, :kv_len].contiguous(),
            past_len=0,
            causal=False,
            label=f"ar_decode(Hq={hq},Hkv={hkv},B={batch_size},step={step})",
        )


# ---------------------------------------------------------------------------
# 4. torch.library.opcheck
# ---------------------------------------------------------------------------


def test_attention_ops_torch_library_opcheck() -> None:
    q4 = _rand_f16((2, 5, 8, 64), seed=301)
    k4 = _rand_f16((2, 9, 2, 64), seed=302)
    v4 = _rand_f16((2, 9, 2, 64), seed=303)
    torch.library.opcheck(torch.ops.baryte.ref_prefill_attention, (q4, k4, v4, 4, 0.0, True))

    q3 = _rand_f16((5, 4, 64), seed=304)
    k3 = _rand_f16((5, 4, 64), seed=305)
    v3 = _rand_f16((5, 4, 64), seed=306)
    torch.library.opcheck(torch.ops.baryte.ref_prefill_attention, (q3, k3, v3, 0, 0.125, False))

    qd3 = _rand_f16((2, 8, 64), seed=307)
    kc4 = _rand_f16((2, 16, 2, 64), seed=308)
    vc4 = _rand_f16((2, 16, 2, 64), seed=309)
    torch.library.opcheck(torch.ops.baryte.ref_decode_attention, (qd3, kc4, vc4, 9, 0.0))

    qd2 = _rand_f16((4, 64), seed=310)
    kc3 = _rand_f16((12, 4, 64), seed=311)
    vc3 = _rand_f16((12, 4, 64), seed=312)
    torch.library.opcheck(torch.ops.baryte.ref_decode_attention, (qd2, kc3, vc3, -1, 0.125))

    kn4 = _rand_f16((2, 3, 2, 64), seed=313)
    vn4 = _rand_f16((2, 3, 2, 64), seed=314)
    torch.library.opcheck(torch.ops.baryte.kv_cache_append, (kn4, vn4, kc4.clone(), vc4.clone(), 4))

    kn3 = _rand_f16((3, 4, 64), seed=315)
    vn3 = _rand_f16((3, 4, 64), seed=316)
    torch.library.opcheck(torch.ops.baryte.kv_cache_append, (kn3, vn3, kc3.clone(), vc3.clone(), 2))


# ---------------------------------------------------------------------------
# 5. Input validation error tests
# ---------------------------------------------------------------------------


def test_attention_validation_errors() -> None:
    q = _rand_f16((2, 4, 8, 64), seed=401)
    k = _rand_f16((2, 4, 2, 64), seed=402)
    v = _rand_f16((2, 4, 2, 64), seed=403)

    # ref_prefill_attention validation
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_prefill_attention(q.cpu(), k.cpu(), v.cpu())
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_prefill_attention(q.float(), k.float(), v.float())
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_prefill_attention(_rand_f16((2, 4, 7, 64)), k, v)  # Hq % Hkv != 0
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_prefill_attention(q, k, v, past_len=-1)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_prefill_attention(q, k, v, scale=-0.1)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_prefill_attention(q, k, _rand_f16((2, 5, 2, 64)))  # k/v mismatch
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_prefill_attention(q[0], k, v)  # rank mismatch

    # ref_decode_attention validation
    qd = _rand_f16((2, 8, 64), seed=404)
    kc = _rand_f16((2, 16, 2, 64), seed=405)
    vc = _rand_f16((2, 16, 2, 64), seed=406)

    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_decode_attention(qd.cpu(), kc.cpu(), vc.cpu())
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_decode_attention(qd.float(), kc.float(), vc.float())
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_decode_attention(_rand_f16((2, 7, 64)), kc, vc)  # Hq % Hkv != 0
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_decode_attention(qd, kc, vc, kv_len=17)  # kv_len > kv_stride
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_decode_attention(qd, kc, vc, kv_len=-2)  # invalid negative kv_len
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.ref_decode_attention(qd, kc, vc, scale=-0.5)

    # kv_cache_append validation
    kn = _rand_f16((2, 4, 2, 64), seed=407)
    vn = _rand_f16((2, 4, 2, 64), seed=408)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.kv_cache_append(kn.cpu(), vn.cpu(), kc.cpu(), vc.cpu(), 0)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.kv_cache_append(kn.float(), vn.float(), kc.float(), vc.float(), 0)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.kv_cache_append(kn, vn, kc, vc, past_len=-1)
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.kv_cache_append(kn, vn, kc, vc, past_len=13)  # 13 + 4 > 16 overflow
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.kv_cache_append(
            kn, vn, kc.transpose(1, 2), vc, past_len=0
        )  # non-contiguous k_cache
    with pytest.raises((RuntimeError, ValueError)):
        baryte_ops.kv_cache_append(
            kn, vn, kc, vc.transpose(1, 2), past_len=0
        )  # non-contiguous v_cache
