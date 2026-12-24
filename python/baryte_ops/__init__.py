"""Thin PyTorch torch.library bindings for Baryte Layer 1 CUDA kernels."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch

_LIB_NAME = "_baryte_ops.dll" if sys.platform == "win32" else "lib_baryte_ops.so"


def _resolve_library_path() -> Path:
    env_override = os.environ.get("BARYTE_OPS_LIB")
    if env_override:
        candidate = Path(env_override).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"BARYTE_OPS_LIB points to missing library: {candidate}"
        )

    package_dir = Path(__file__).resolve().parent
    repo_root = package_dir.parent.parent
    candidates = [
        repo_root / "build" / "python" / "baryte_ops" / _LIB_NAME,
        repo_root / "build" / _LIB_NAME,
        repo_root / "build" / "Release" / _LIB_NAME,
        repo_root / "build" / "Debug" / _LIB_NAME,
        package_dir / _LIB_NAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate `{_LIB_NAME}`. Build the CMake target `baryte_ops_ext` first "
        f"or set BARYTE_OPS_LIB. Searched:\n  - {searched}"
    )


_LIBRARY_PATH = _resolve_library_path()
torch.ops.load_library(str(_LIBRARY_PATH))

from .output_projection import output_projection
from .quantized_kv import allocate_quantized_kv, quantized_attention, quantized_scatter
from .select_token import select_tokens


@torch.library.register_fake("baryte::vector_add")
def _vector_add_fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    torch._check(a.is_cuda and b.is_cuda, lambda: "baryte::vector_add requires CUDA tensors")
    torch._check(
        a.device == b.device,
        lambda: "baryte::vector_add tensors must be on the same CUDA device",
    )
    torch._check(a.shape == b.shape, lambda: "baryte::vector_add input shapes must match")
    torch._check(a.dtype == b.dtype, lambda: "baryte::vector_add input dtypes must match")
    torch._check(
        a.dtype in (torch.float32, torch.float16),
        lambda: "baryte::vector_add supports float32 and float16 only",
    )
    return torch.empty_like(a)


@torch.library.register_fake("baryte::rmsnorm")
def _rmsnorm_fake(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    torch._check(
        x.is_cuda and weight.is_cuda,
        lambda: "baryte::rmsnorm requires CUDA tensors",
    )
    torch._check(
        x.device == weight.device,
        lambda: "baryte::rmsnorm tensors must be on the same CUDA device",
    )
    torch._check(
        x.dtype == torch.float16 and weight.dtype == torch.float16,
        lambda: "baryte::rmsnorm requires float16 tensors",
    )
    torch._check(x.dim() >= 1, lambda: "baryte::rmsnorm requires x.dim() >= 1")
    torch._check(weight.dim() == 1, lambda: "baryte::rmsnorm requires 1D weight")
    torch._check(x.shape[-1] > 0, lambda: "baryte::rmsnorm requires hidden_size > 0")
    torch._check(
        x.shape[-1] == weight.shape[0],
        lambda: "baryte::rmsnorm x.size(-1) must match weight.size(0)",
    )
    torch._check(eps >= 0.0, lambda: "baryte::rmsnorm requires eps >= 0")
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.register_fake("baryte::residual_rmsnorm")
def _residual_rmsnorm_fake(x, residual, weight, eps):
    out = _rmsnorm_fake(x, weight, eps)
    torch._check(x.shape == residual.shape and x.dtype == residual.dtype)
    torch._check(x.device == residual.device and math.isfinite(eps))
    torch._check(all(t.is_contiguous() for t in (x, residual, weight)))
    torch._check(x.shape[-1] % 8 == 0 and x.shape[-1] <= 4096)
    return torch.empty_like(x), out


@torch.library.register_fake("baryte::qk_norm_rope_scatter")
def _qk_norm_rope_scatter_fake(qkv, qw, kw, positions, cos, sin, slots, cache, eps, per_head):
    torch._check(qkv.is_cuda and math.isfinite(eps) and eps >= 0)
    for t in (qw, kw, positions, cos, sin, slots, cache):
        torch._check(t.device == qkv.device and t.is_contiguous())
    torch._check(qkv.dtype == qw.dtype == kw.dtype == cache.dtype == torch.float16)
    torch._check(positions.dtype == torch.int64 and slots.dtype == torch.int32)
    torch._check(cos.dtype == sin.dtype == torch.float32)
    torch._check(cache.ndim == 5 and cache.shape[0] == 2 and cache.shape[1] > 0)
    torch._check(cache.shape[2] == 16 and cache.shape[4] == 128)
    torch._check(qkv.ndim == 3 and qkv.shape[2] == 128 and qkv.stride()[1:] == (128, 1))
    torch._check(qkv.stride(0) >= qkv.shape[1] * 128 and qkv.stride(0) % 2 == 0)
    kv = cache.shape[3]
    q = qkv.shape[1] - 2 * kv
    torch._check(kv > 0 and 0 < q <= (32767 if per_head else 32) and q % kv == 0)
    torch._check(qw.shape == (128 if per_head else q * 128,))
    torch._check(kw.shape == (128 if per_head else kv * 128,))
    torch._check(positions.shape == slots.shape == (qkv.shape[0],))
    torch._check(cos.ndim == 2 and cos.shape == sin.shape and cos.shape[1] == 64)
    torch._check(cos.shape[0] > 0)
    return qkv.new_empty((qkv.shape[0], q, 128))


@torch.library.register_fake("baryte::qk_norm")
def _qk_norm_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    per_head: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch._check(
        q.is_cuda and k.is_cuda and q_weight.is_cuda and k_weight.is_cuda,
        lambda: "baryte::qk_norm requires CUDA tensors",
    )
    torch._check(
        q.device == k.device
        and q.device == q_weight.device
        and q.device == k_weight.device,
        lambda: "baryte::qk_norm tensors must be on the same CUDA device",
    )
    torch._check(
        q.dtype == torch.float16
        and k.dtype == torch.float16
        and q_weight.dtype == torch.float16
        and k_weight.dtype == torch.float16,
        lambda: "baryte::qk_norm requires float16 tensors",
    )
    torch._check(
        num_q_heads > 0 and num_kv_heads > 0 and head_dim > 0,
        lambda: "baryte::qk_norm requires positive num_q_heads, num_kv_heads, and head_dim",
    )
    torch._check(eps >= 0.0, lambda: "baryte::qk_norm requires eps >= 0")
    torch._check(q.dim() in (2, 3), lambda: "baryte::qk_norm requires q to be 2D or 3D")
    torch._check(k.dim() in (2, 3), lambda: "baryte::qk_norm requires k to be 2D or 3D")

    num_tokens = q.shape[0]
    torch._check(
        k.shape[0] == num_tokens,
        lambda: "baryte::qk_norm q and k token count must match",
    )
    if q.dim() == 2:
        torch._check(
            q.shape[1] == num_q_heads * head_dim,
            lambda: "baryte::qk_norm 2D q shape must be [T, num_q_heads * head_dim]",
        )
    else:
        torch._check(
            q.shape[1] == num_q_heads and q.shape[2] == head_dim,
            lambda: "baryte::qk_norm 3D q shape must be [T, num_q_heads, head_dim]",
        )

    if k.dim() == 2:
        torch._check(
            k.shape[1] == num_kv_heads * head_dim,
            lambda: "baryte::qk_norm 2D k shape must be [T, num_kv_heads * head_dim]",
        )
    else:
        torch._check(
            k.shape[1] == num_kv_heads and k.shape[2] == head_dim,
            lambda: "baryte::qk_norm 3D k shape must be [T, num_kv_heads, head_dim]",
        )

    torch._check(
        q_weight.dim() == 1 and k_weight.dim() == 1,
        lambda: "baryte::qk_norm requires 1D q_weight and k_weight",
    )
    expected_q_w = head_dim if per_head else (num_q_heads * head_dim)
    expected_k_w = head_dim if per_head else (num_kv_heads * head_dim)
    torch._check(
        q_weight.shape[0] == expected_q_w,
        lambda: "baryte::qk_norm q_weight length mismatch",
    )
    torch._check(
        k_weight.shape[0] == expected_k_w,
        lambda: "baryte::qk_norm k_weight length mismatch",
    )
    return (
        torch.empty(q.shape, dtype=q.dtype, device=q.device),
        torch.empty(k.shape, dtype=k.dtype, device=k.device),
    )


@torch.library.register_fake("baryte::rope")
def _rope_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch._check(
        q.is_cuda and k.is_cuda and positions.is_cuda,
        lambda: "baryte::rope requires CUDA tensors",
    )
    torch._check(
        q.device == k.device and q.device == positions.device,
        lambda: "baryte::rope tensors must be on the same CUDA device",
    )
    torch._check(
        q.dtype == torch.float16 and k.dtype == torch.float16,
        lambda: "baryte::rope requires float16 q and k tensors",
    )
    torch._check(
        positions.dtype == torch.int64,
        lambda: "baryte::rope requires int64 positions tensor",
    )
    torch._check(
        q.dim() == 3 and k.dim() == 3,
        lambda: "baryte::rope requires 3D q and k tensors [T, H, D]",
    )
    torch._check(
        positions.dim() == 1,
        lambda: "baryte::rope requires 1D positions tensor [T]",
    )
    num_tokens = q.shape[0]
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    head_dim = q.shape[2]
    torch._check(
        k.shape[0] == num_tokens and positions.shape[0] == num_tokens,
        lambda: "baryte::rope q, k, and positions token counts must match",
    )
    torch._check(
        k.shape[2] == head_dim,
        lambda: "baryte::rope q and k head_dim must match",
    )
    torch._check(
        num_q_heads > 0 and num_kv_heads >= 0 and head_dim > 0,
        lambda: "baryte::rope requires num_q_heads > 0, num_kv_heads >= 0, and head_dim > 0",
    )
    torch._check(
        rotary_dim > 0 and (rotary_dim % 2) == 0 and rotary_dim <= head_dim,
        lambda: "baryte::rope requires even rotary_dim in (0, head_dim]",
    )
    torch._check(rope_theta > 0.0, lambda: "baryte::rope requires rope_theta > 0.0")
    return (
        torch.empty(q.shape, dtype=q.dtype, device=q.device),
        torch.empty(k.shape, dtype=k.dtype, device=k.device),
    )


@torch.library.register_fake("baryte::build_rope_tables")
def _build_rope_tables_fake(
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    rope_theta: float,
) -> None:
    torch._check(
        cos_table.is_cuda and sin_table.is_cuda,
        lambda: "baryte::build_rope_tables requires CUDA tensors",
    )
    torch._check(
        cos_table.device == sin_table.device,
        lambda: "baryte::build_rope_tables tensors must be on the same CUDA device",
    )
    torch._check(
        cos_table.dtype == torch.float32 and sin_table.dtype == torch.float32,
        lambda: "baryte::build_rope_tables requires float32 tensors",
    )
    torch._check(
        cos_table.is_contiguous() and sin_table.is_contiguous(),
        lambda: "baryte::build_rope_tables requires contiguous cos_table and sin_table",
    )
    torch._check(
        cos_table.dim() == 2 and sin_table.dim() == 2,
        lambda: "baryte::build_rope_tables requires 2D tables [max_seq_len, rotary_dim / 2]",
    )
    torch._check(
        cos_table.shape == sin_table.shape,
        lambda: "baryte::build_rope_tables cos_table and sin_table shapes must match",
    )
    torch._check(
        cos_table.shape[1] > 0,
        lambda: "baryte::build_rope_tables requires rotary_dim / 2 > 0",
    )
    torch._check(
        math.isfinite(rope_theta) and rope_theta > 0.0,
        lambda: "baryte::build_rope_tables requires finite rope_theta > 0.0",
    )


@torch.library.register_fake("baryte::rope_with_tables")
def _rope_with_tables_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch._check(
        q.is_cuda and k.is_cuda and positions.is_cuda and cos_table.is_cuda and sin_table.is_cuda,
        lambda: "baryte::rope_with_tables requires CUDA tensors",
    )
    torch._check(
        q.device == k.device
        and q.device == positions.device
        and q.device == cos_table.device
        and q.device == sin_table.device,
        lambda: "baryte::rope_with_tables tensors must be on the same CUDA device",
    )
    torch._check(
        q.dtype == torch.float16 and k.dtype == torch.float16,
        lambda: "baryte::rope_with_tables requires float16 q and k tensors",
    )
    torch._check(
        positions.dtype == torch.int64,
        lambda: "baryte::rope_with_tables requires int64 positions tensor",
    )
    torch._check(
        cos_table.dtype == torch.float32 and sin_table.dtype == torch.float32,
        lambda: "baryte::rope_with_tables requires float32 cos_table and sin_table",
    )
    torch._check(
        q.dim() == 3 and k.dim() == 3,
        lambda: "baryte::rope_with_tables requires 3D q and k tensors [T, H, D]",
    )
    torch._check(
        positions.dim() == 1,
        lambda: "baryte::rope_with_tables requires 1D positions tensor [T]",
    )
    torch._check(
        cos_table.dim() == 2 and sin_table.dim() == 2 and cos_table.shape == sin_table.shape,
        lambda: "baryte::rope_with_tables requires matching 2D tables [max_seq_len, rotary_dim / 2]",
    )
    num_tokens = q.shape[0]
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    head_dim = q.shape[2]
    rotary_dim = cos_table.shape[1] * 2
    torch._check(
        k.shape[0] == num_tokens and positions.shape[0] == num_tokens,
        lambda: "baryte::rope_with_tables q, k, and positions token counts must match",
    )
    torch._check(
        k.shape[2] == head_dim,
        lambda: "baryte::rope_with_tables q and k head_dim must match",
    )
    torch._check(
        num_q_heads > 0 and num_kv_heads >= 0 and head_dim > 0,
        lambda: (
            "baryte::rope_with_tables requires num_q_heads > 0, "
            "num_kv_heads >= 0, and head_dim > 0"
        ),
    )
    torch._check(
        0 < rotary_dim <= head_dim,
        lambda: "baryte::rope_with_tables requires 0 < rotary_dim <= head_dim",
    )
    if num_tokens > 0:
        torch._check(
            cos_table.shape[0] > 0,
            lambda: "baryte::rope_with_tables requires max_seq_len > 0 for non-empty input",
        )
    return (
        torch.empty(q.shape, dtype=q.dtype, device=q.device),
        torch.empty(k.shape, dtype=k.dtype, device=k.device),
    )


@torch.library.register_fake("baryte::swiglu")
def _swiglu_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    torch._check(
        gate.is_cuda and up.is_cuda,
        lambda: "baryte::swiglu requires CUDA tensors",
    )
    torch._check(
        gate.device == up.device,
        lambda: "baryte::swiglu tensors must be on the same CUDA device",
    )
    torch._check(
        gate.dtype == torch.float16 and up.dtype == torch.float16,
        lambda: "baryte::swiglu requires float16 tensors",
    )
    torch._check(
        gate.shape == up.shape,
        lambda: "baryte::swiglu gate and up shapes must match",
    )
    return torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)


@torch.library.register_fake("baryte::swiglu_fused")
def _swiglu_fused_fake(gate_up: torch.Tensor) -> torch.Tensor:
    torch._check(gate_up.is_cuda, lambda: "baryte::swiglu_fused requires a CUDA tensor")
    torch._check(
        gate_up.dtype == torch.float16,
        lambda: "baryte::swiglu_fused requires a float16 tensor",
    )
    torch._check(gate_up.dim() >= 1, lambda: "baryte::swiglu_fused requires gate_up.dim() >= 1")
    torch._check(
        (gate_up.shape[-1] % 2) == 0,
        lambda: "baryte::swiglu_fused last dimension must be even",
    )
    out_shape = (*gate_up.shape[:-1], gate_up.shape[-1] // 2)
    return torch.empty(out_shape, dtype=gate_up.dtype, device=gate_up.device)


@torch.library.register_fake("baryte::embedding")
def _embedding_fake(weight: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    torch._check(
        weight.is_cuda and token_ids.is_cuda,
        lambda: "baryte::embedding requires CUDA tensors",
    )
    torch._check(
        weight.device == token_ids.device,
        lambda: "baryte::embedding tensors must be on the same CUDA device",
    )
    torch._check(
        weight.dtype == torch.float16,
        lambda: "baryte::embedding requires float16 weight",
    )
    torch._check(weight.dim() == 2, lambda: "baryte::embedding requires 2D weight [V, H]")
    torch._check(
        token_ids.dtype in (torch.int64, torch.int32),
        lambda: "baryte::embedding requires int64 or int32 token_ids",
    )
    out_shape = (*token_ids.shape, weight.shape[1])
    return torch.empty(out_shape, dtype=weight.dtype, device=weight.device)


@torch.library.register_fake("baryte::linear_fp16")
def _linear_fp16_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    torch._check(
        x.is_cuda and weight.is_cuda,
        lambda: "baryte::linear_fp16 requires CUDA tensors",
    )
    torch._check(
        x.device == weight.device,
        lambda: "baryte::linear_fp16 tensors must be on the same CUDA device",
    )
    torch._check(
        x.dtype == torch.float16 and weight.dtype == torch.float16,
        lambda: "baryte::linear_fp16 requires float16 x and weight",
    )
    torch._check(x.dim() >= 1, lambda: "baryte::linear_fp16 requires x.dim() >= 1")
    torch._check(weight.dim() == 2, lambda: "baryte::linear_fp16 requires 2D weight [N, K]")
    torch._check(
        x.shape[-1] == weight.shape[1],
        lambda: "baryte::linear_fp16 x.size(-1) must match weight.size(1)",
    )
    if bias is not None:
        torch._check(bias.is_cuda, lambda: "baryte::linear_fp16 requires CUDA bias")
        torch._check(
            bias.device == x.device,
            lambda: "baryte::linear_fp16 bias must be on the same CUDA device",
        )
        torch._check(
            bias.dtype == torch.float16,
            lambda: "baryte::linear_fp16 requires float16 bias",
        )
        torch._check(
            bias.dim() == 1 and bias.shape[0] == weight.shape[0],
            lambda: "baryte::linear_fp16 bias must be 1D with length weight.size(0)",
        )
    out_shape = (*x.shape[:-1], weight.shape[0])
    return torch.empty(out_shape, dtype=x.dtype, device=x.device)


@torch.library.register_fake("baryte::gemm_fp16")
def _gemm_fp16_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = False,
    alpha: float = 1.0,
    beta: float = 0.0,
    c: torch.Tensor | None = None,
) -> torch.Tensor:
    del alpha
    torch._check(a.is_cuda and b.is_cuda, lambda: "baryte::gemm_fp16 requires CUDA tensors")
    torch._check(
        a.device == b.device,
        lambda: "baryte::gemm_fp16 tensors must be on the same CUDA device",
    )
    torch._check(
        a.dtype == torch.float16 and b.dtype == torch.float16,
        lambda: "baryte::gemm_fp16 requires float16 tensors",
    )
    torch._check(
        a.dim() == 2 and b.dim() == 2,
        lambda: "baryte::gemm_fp16 requires 2D tensors a and b",
    )
    m = a.shape[1] if trans_a else a.shape[0]
    k_a = a.shape[0] if trans_a else a.shape[1]
    k_b = b.shape[1] if trans_b else b.shape[0]
    n = b.shape[0] if trans_b else b.shape[1]
    torch._check(k_a == k_b, lambda: "baryte::gemm_fp16 inner dimensions must match")

    if c is not None:
        torch._check(c.is_cuda, lambda: "baryte::gemm_fp16 requires CUDA tensor c")
        torch._check(
            c.device == a.device,
            lambda: "baryte::gemm_fp16 c must be on the same CUDA device",
        )
        torch._check(
            c.dtype == torch.float16,
            lambda: "baryte::gemm_fp16 requires float16 tensor c",
        )
        torch._check(
            c.dim() == 2 and c.shape[0] == m and c.shape[1] == n,
            lambda: "baryte::gemm_fp16 c shape must be [m, n]",
        )
    else:
        torch._check(beta == 0.0, lambda: "baryte::gemm_fp16 requires c when beta != 0.0")

    return torch.empty((m, n), dtype=a.dtype, device=a.device)


@torch.library.register_fake("baryte::paged_attention")
def _paged_attention_fake(q, cache, block_tables, seq_lens, cu_seqlens_q=None):
    torch._check(q.is_cuda and q.is_contiguous() and q.dtype == torch.float16)
    torch._check(q.ndim == 3 and q.shape[0] > 0 and 0 < q.shape[1] <= 32767 and q.shape[2] == 128)
    for t in (cache, block_tables, seq_lens):
        torch._check(t.device == q.device and t.is_contiguous())
    torch._check(cache.dtype == torch.float16 and cache.ndim == 5)
    torch._check(cache.shape[0] == 2 and cache.shape[1] > 0 and cache.shape[2] == 16)
    torch._check(cache.shape[4] == 128 and q.shape[1] in (cache.shape[3], 8 * cache.shape[3]))
    torch._check(block_tables.dtype == seq_lens.dtype == torch.int32)
    torch._check(block_tables.ndim == 2 and block_tables.shape[1] > 0)
    torch._check(seq_lens.shape == (block_tables.shape[0],) and seq_lens.shape[0] > 0)
    if cu_seqlens_q is None:
        torch._check(q.shape[0] == seq_lens.shape[0])
    else:
        torch._check(cu_seqlens_q.device == q.device and cu_seqlens_q.is_contiguous())
        torch._check(cu_seqlens_q.dtype == torch.int32 and cu_seqlens_q.shape == (seq_lens.shape[0] + 1,))
    return q.new_empty(q.shape)


@torch.library.register_fake("baryte::ref_prefill_attention")
def _ref_prefill_attention_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    past_len: int = 0,
    scale: float = 0.0,
    causal: bool = True,
) -> torch.Tensor:
    del causal
    torch._check(
        q.is_cuda and k.is_cuda and v.is_cuda,
        lambda: "baryte::ref_prefill_attention requires CUDA tensors",
    )
    torch._check(
        q.device == k.device and q.device == v.device,
        lambda: "baryte::ref_prefill_attention tensors must be on the same CUDA device",
    )
    torch._check(
        q.dtype == torch.float16
        and k.dtype == torch.float16
        and v.dtype == torch.float16,
        lambda: "baryte::ref_prefill_attention requires float16 tensors",
    )
    torch._check(
        q.dim() in (3, 4),
        lambda: "baryte::ref_prefill_attention requires q to be 3D [T, H, D] or 4D [B, T, H, D]",
    )
    torch._check(
        k.dim() == q.dim() and v.dim() == q.dim(),
        lambda: "baryte::ref_prefill_attention q, k, and v ranks must match",
    )
    torch._check(
        k.shape == v.shape,
        lambda: "baryte::ref_prefill_attention k and v shapes must match",
    )
    if q.dim() == 4:
        torch._check(
            k.shape[0] == q.shape[0],
            lambda: "baryte::ref_prefill_attention batch size mismatch between q and k/v",
        )
    num_q_heads = q.shape[-2]
    head_dim = q.shape[-1]
    num_kv_heads = k.shape[-2]
    torch._check(
        head_dim > 0 and k.shape[-1] == head_dim,
        lambda: "baryte::ref_prefill_attention requires matching positive head_dim",
    )
    torch._check(
        num_q_heads > 0 and num_kv_heads > 0,
        lambda: "baryte::ref_prefill_attention requires positive num_q_heads and num_kv_heads",
    )
    torch._check(
        (num_q_heads % num_kv_heads) == 0,
        lambda: "baryte::ref_prefill_attention num_q_heads must be divisible by num_kv_heads",
    )
    torch._check(
        past_len >= 0,
        lambda: "baryte::ref_prefill_attention requires past_len >= 0",
    )
    torch._check(
        math.isfinite(scale) and scale >= 0.0,
        lambda: "baryte::ref_prefill_attention requires finite scale >= 0.0",
    )
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


@torch.library.register_fake("baryte::ref_decode_attention")
def _ref_decode_attention_fake(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_len: int = -1,
    scale: float = 0.0,
) -> torch.Tensor:
    torch._check(
        q.is_cuda and k_cache.is_cuda and v_cache.is_cuda,
        lambda: "baryte::ref_decode_attention requires CUDA tensors",
    )
    torch._check(
        q.device == k_cache.device and q.device == v_cache.device,
        lambda: "baryte::ref_decode_attention tensors must be on the same CUDA device",
    )
    torch._check(
        q.dtype == torch.float16
        and k_cache.dtype == torch.float16
        and v_cache.dtype == torch.float16,
        lambda: "baryte::ref_decode_attention requires float16 tensors",
    )
    torch._check(
        (q.dim() == 2 and k_cache.dim() == 3 and v_cache.dim() == 3)
        or (q.dim() == 3 and k_cache.dim() == 4 and v_cache.dim() == 4),
        lambda: (
            "baryte::ref_decode_attention requires unbatched (2D q, 3D cache) "
            "or batched (3D q, 4D cache) tensors"
        ),
    )
    torch._check(
        k_cache.shape == v_cache.shape,
        lambda: "baryte::ref_decode_attention k_cache and v_cache shapes must match",
    )
    if q.dim() == 3:
        torch._check(
            k_cache.shape[0] == q.shape[0],
            lambda: "baryte::ref_decode_attention batch size mismatch between q and k_cache/v_cache",
        )
    num_q_heads = q.shape[-2]
    head_dim = q.shape[-1]
    kv_stride = k_cache.shape[-3]
    num_kv_heads = k_cache.shape[-2]
    torch._check(
        head_dim > 0 and k_cache.shape[-1] == head_dim,
        lambda: "baryte::ref_decode_attention requires matching positive head_dim",
    )
    torch._check(
        num_q_heads > 0 and num_kv_heads > 0,
        lambda: "baryte::ref_decode_attention requires positive num_q_heads and num_kv_heads",
    )
    torch._check(
        (num_q_heads % num_kv_heads) == 0,
        lambda: "baryte::ref_decode_attention num_q_heads must be divisible by num_kv_heads",
    )
    torch._check(
        math.isfinite(scale) and scale >= 0.0,
        lambda: "baryte::ref_decode_attention requires finite scale >= 0.0",
    )
    torch._check(
        kv_len == -1 or (0 <= kv_len <= kv_stride),
        lambda: "baryte::ref_decode_attention kv_len must be -1 or satisfy 0 <= kv_len <= kv_stride",
    )
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


@torch.library.register_fake("baryte::kv_cache_append")
def _kv_cache_append_fake(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    past_len: int,
) -> None:
    torch._check(
        k_new.is_cuda and v_new.is_cuda and k_cache.is_cuda and v_cache.is_cuda,
        lambda: "baryte::kv_cache_append requires CUDA tensors",
    )
    torch._check(
        k_new.device == v_new.device
        and k_new.device == k_cache.device
        and k_new.device == v_cache.device,
        lambda: "baryte::kv_cache_append tensors must be on the same CUDA device",
    )
    torch._check(
        k_new.dtype == torch.float16
        and v_new.dtype == torch.float16
        and k_cache.dtype == torch.float16
        and v_cache.dtype == torch.float16,
        lambda: "baryte::kv_cache_append requires float16 tensors",
    )
    torch._check(
        k_cache.is_contiguous() and v_cache.is_contiguous(),
        lambda: "baryte::kv_cache_append k_cache and v_cache must be contiguous",
    )
    torch._check(
        k_new.dim() in (3, 4)
        and v_new.dim() == k_new.dim()
        and k_cache.dim() == k_new.dim()
        and v_cache.dim() == k_new.dim(),
        lambda: "baryte::kv_cache_append requires all tensors to be 3D [T, Hkv, D] or 4D [B, T, Hkv, D]",
    )
    torch._check(
        k_new.shape == v_new.shape,
        lambda: "baryte::kv_cache_append k_new and v_new shapes must match",
    )
    torch._check(
        k_cache.shape == v_cache.shape,
        lambda: "baryte::kv_cache_append k_cache and v_cache shapes must match",
    )
    if k_new.dim() == 4:
        torch._check(
            k_cache.shape[0] == k_new.shape[0],
            lambda: "baryte::kv_cache_append batch size mismatch between k_new/v_new and caches",
        )
    num_tokens = k_new.shape[-3]
    num_kv_heads = k_new.shape[-2]
    head_dim = k_new.shape[-1]
    max_seq_len = k_cache.shape[-3]
    torch._check(
        k_cache.shape[-2] == num_kv_heads and k_cache.shape[-1] == head_dim,
        lambda: "baryte::kv_cache_append num_kv_heads and head_dim must match caches",
    )
    torch._check(
        past_len >= 0,
        lambda: "baryte::kv_cache_append requires past_len >= 0",
    )
    torch._check(
        past_len <= max_seq_len and num_tokens <= (max_seq_len - past_len),
        lambda: "baryte::kv_cache_append past_len + num_tokens exceeds max_seq_len",
    )


@torch.library.register_fake("baryte::moe_router_topk")
def _moe_router_topk_fake(
    hidden_states: torch.Tensor, router_weight: torch.Tensor, norm_topk_prob: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del norm_topk_prob
    x = hidden_states
    torch._check(x.is_cuda and x.device == router_weight.device)
    torch._check(x.dtype == router_weight.dtype == torch.float16)
    torch._check(x.dim() == 2 and router_weight.dim() == 2)
    tokens, hidden = x.shape
    experts = router_weight.shape[0]
    torch._check(hidden == router_weight.shape[1])
    torch._check(hidden > 0)
    torch._check(hidden <= 2**31 - 16)
    torch._check(tokens <= (2**31 - 1) // 8)
    torch._check((experts == 64) | (experts == 128))
    return (
        x.new_empty((tokens, 8), dtype=torch.float32),
        x.new_empty((tokens, 8), dtype=torch.int32),
        x.new_empty((experts,), dtype=torch.int32),
    )


@torch.library.register_fake("baryte::moe_align_plan")
def _moe_align_plan_fake(
    topk_ids: torch.Tensor, expert_counts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ids, counts = topk_ids, expert_counts
    torch._check(ids.is_cuda and ids.device == counts.device)
    torch._check(ids.dtype == counts.dtype == torch.int32)
    torch._check(ids.dim() == 2 and counts.dim() == 1)
    torch._check(ids.shape[1] == 8)
    torch._check(ids.is_contiguous() and counts.is_contiguous())
    size, experts = ids.numel(), counts.shape[0]
    torch._check(size <= 2**31 - 1)
    torch._check((experts == 64) | (experts == 128))
    capacity = torch.sym_min(size, experts + (size - experts) // 16)
    return (
        ids.new_empty((experts + 1,)),
        ids.new_empty((size,)),
        ids.new_empty((capacity, 3)),
        ids.new_empty(()),
    )


@torch.library.register_fake("baryte::moe_w4a16_gate_up_swiglu")
def _moe_gate_up_fake(x, qweight, scales, qzeros, gather, queue, total, intermediate_size):
    torch._check(x.is_cuda and x.dim() == 2 and qweight.dim() == 4)
    t, h = x.shape
    e = qweight.shape[0]
    torch._check((e == 64) | (e == 128))
    torch._check(8 * t <= 2**31 - 1)
    torch._check((h > 0) & (h <= 2**31 - 128))
    torch._check((intermediate_size > 0) & (intermediate_size <= 2**31 - 32))
    n, groups = (intermediate_size + 31) // 32, (h + 127) // 128
    capacity = torch.sym_min(8 * t, e + (8 * t - e) // 16)
    torch._check(n * capacity <= 2**31 - 1)

    def check(a, dtype, shape):
        torch._check(a.device == x.device and a.dtype == dtype and a.is_contiguous())
        torch._check(a.dim() == len(shape))
        for actual, expected in zip(a.shape, shape):
            torch._check(actual == expected)

    check(x, torch.float16, (t, h))
    check(qweight, torch.int32, (e, n, 8 * groups, 128))
    check(scales, torch.float16, (e, n, groups, 64))
    if qzeros is not None:
        check(qzeros, torch.int32, (e, n, groups, 8))
    check(gather, torch.int32, (8 * t,))
    check(queue, torch.int32, (capacity, 3))
    check(total, torch.int32, ())
    return x.new_empty((8 * t, intermediate_size))


@torch.library.register_fake("baryte::moe_w4a16_down_scatter")
def _moe_down_scatter_fake(
    x,
    qweight,
    scales,
    qzeros,
    topk_weights,
    gather,
    queue,
    total,
    hidden_size,
    deterministic=False,
):
    del deterministic
    torch._check(
        x.is_cuda and x.dim() == 2 and qweight.dim() == 4 and topk_weights.dim() == 2
    )
    t = topk_weights.shape[0]
    intermediate = x.shape[1]
    e = qweight.shape[0]
    torch._check((e == 64) | (e == 128))
    torch._check(8 * t <= 2**31 - 1)
    torch._check((hidden_size > 0) & (hidden_size <= 2**31 - 64))
    torch._check((intermediate > 0) & (intermediate <= 2**31 - 128))
    n, groups = (hidden_size + 63) // 64, (intermediate + 127) // 128
    capacity = torch.sym_min(8 * t, e + (8 * t - e) // 16)
    torch._check(n * capacity <= 2**31 - 1)

    def check(a, dtype, shape):
        torch._check(a.device == x.device and a.dtype == dtype and a.is_contiguous())
        torch._check(a.dim() == len(shape))
        for actual, expected in zip(a.shape, shape):
            torch._check(actual == expected)

    check(x, torch.float16, (8 * t, intermediate))
    check(qweight, torch.int32, (e, n, 8 * groups, 128))
    check(scales, torch.float16, (e, n, groups, 64))
    if qzeros is not None:
        check(qzeros, torch.int32, (e, n, groups, 8))
    check(topk_weights, torch.float32, (t, 8))
    check(gather, torch.int32, (8 * t,))
    check(queue, torch.int32, (capacity, 3))
    check(total, torch.int32, ())
    return x.new_empty((t, hidden_size))


@torch.library.register_fake("baryte::moe_w4a16_forward")
def _moe_w4a16_forward_fake(
    hidden_states,
    router_weight,
    gate_up_qweight,
    gate_up_scales,
    gate_up_qzeros,
    down_qweight,
    down_scales,
    down_qzeros,
    intermediate_size,
    norm_topk_prob=False,
    deterministic=False,
):
    del norm_topk_prob, deterministic
    torch._check(
        hidden_states.is_cuda and hidden_states.dim() == 2 and router_weight.dim() == 2
    )
    t, h = hidden_states.shape
    e = router_weight.shape[0]
    torch._check((e == 64) | (e == 128))
    torch._check(8 * t <= 2**31 - 1)
    torch._check((h > 0) & (h <= 2**31 - 128))
    torch._check((intermediate_size > 0) & (intermediate_size <= 2**31 - 128))
    n_gu, g_gu = (intermediate_size + 31) // 32, (h + 127) // 128
    n_dn, g_dn = (h + 63) // 64, (intermediate_size + 127) // 128
    capacity = torch.sym_min(8 * t, e + (8 * t - e) // 16)
    torch._check(n_gu * capacity <= 2**31 - 1)
    torch._check(n_dn * capacity <= 2**31 - 1)

    def check(a, dtype, shape):
        torch._check(
            a.device == hidden_states.device and a.dtype == dtype and a.is_contiguous()
        )
        torch._check(a.dim() == len(shape))
        for actual, expected in zip(a.shape, shape):
            torch._check(actual == expected)

    check(hidden_states, torch.float16, (t, h))
    check(router_weight, torch.float16, (e, h))
    check(gate_up_qweight, torch.int32, (e, n_gu, 8 * g_gu, 128))
    check(gate_up_scales, torch.float16, (e, n_gu, g_gu, 64))
    if gate_up_qzeros is not None:
        check(gate_up_qzeros, torch.int32, (e, n_gu, g_gu, 8))
    check(down_qweight, torch.int32, (e, n_dn, 8 * g_dn, 128))
    check(down_scales, torch.float16, (e, n_dn, g_dn, 64))
    if down_qzeros is not None:
        check(down_qzeros, torch.int32, (e, n_dn, g_dn, 8))
    return hidden_states.new_empty((t, h))


@torch.library.register_fake("baryte::ref_topk_softmax")
def _ref_topk_softmax_fake(
    router_logits: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    del norm_topk_prob
    torch._check(
        router_logits.is_cuda,
        lambda: "baryte::ref_topk_softmax requires a CUDA tensor",
    )
    torch._check(
        router_logits.dtype == torch.float16,
        lambda: "baryte::ref_topk_softmax requires a float16 tensor",
    )
    torch._check(
        router_logits.dim() >= 2,
        lambda: "baryte::ref_topk_softmax requires router_logits.dim() >= 2",
    )
    num_experts = router_logits.shape[-1]
    torch._check(
        num_experts >= 1,
        lambda: "baryte::ref_topk_softmax requires num_experts >= 1",
    )
    torch._check(
        1 <= top_k <= num_experts,
        lambda: "baryte::ref_topk_softmax requires 1 <= top_k <= num_experts",
    )
    out_shape = (*router_logits.shape[:-1], top_k)
    return (
        torch.empty(out_shape, dtype=torch.float32, device=router_logits.device),
        torch.empty(out_shape, dtype=torch.int32, device=router_logits.device),
    )


@torch.library.register_fake("baryte::ref_moe_fp16")
def _ref_moe_fp16_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = False,
) -> torch.Tensor:
    del norm_topk_prob
    torch._check(
        hidden_states.is_cuda
        and router_weight.is_cuda
        and w_gate.is_cuda
        and w_up.is_cuda
        and w_down.is_cuda,
        lambda: "baryte::ref_moe_fp16 requires CUDA tensors",
    )
    torch._check(
        hidden_states.device == router_weight.device
        and hidden_states.device == w_gate.device
        and hidden_states.device == w_up.device
        and hidden_states.device == w_down.device,
        lambda: "baryte::ref_moe_fp16 tensors must be on the same CUDA device",
    )
    torch._check(
        hidden_states.dtype == torch.float16
        and router_weight.dtype == torch.float16
        and w_gate.dtype == torch.float16
        and w_up.dtype == torch.float16
        and w_down.dtype == torch.float16,
        lambda: "baryte::ref_moe_fp16 requires float16 tensors",
    )
    torch._check(
        hidden_states.dim() >= 2,
        lambda: "baryte::ref_moe_fp16 requires hidden_states.dim() >= 2",
    )
    torch._check(
        router_weight.dim() == 2,
        lambda: "baryte::ref_moe_fp16 requires 2D router_weight [E, H]",
    )
    torch._check(
        w_gate.dim() == 3 and w_up.dim() == 3 and w_down.dim() == 3,
        lambda: "baryte::ref_moe_fp16 requires 3D expert weights",
    )
    hidden_size = hidden_states.shape[-1]
    num_experts = router_weight.shape[0]
    moe_intermediate_size = w_gate.shape[1]
    torch._check(
        hidden_size >= 1 and num_experts >= 1 and moe_intermediate_size >= 1,
        lambda: (
            "baryte::ref_moe_fp16 requires positive hidden_size, num_experts, and "
            "moe_intermediate_size"
        ),
    )
    torch._check(
        router_weight.shape[1] == hidden_size,
        lambda: "baryte::ref_moe_fp16 router_weight shape must be [E, H]",
    )
    torch._check(
        w_gate.shape[0] == num_experts and w_gate.shape[2] == hidden_size,
        lambda: "baryte::ref_moe_fp16 w_gate shape must be [E, I, H]",
    )
    torch._check(
        w_up.shape[0] == num_experts
        and w_up.shape[1] == moe_intermediate_size
        and w_up.shape[2] == hidden_size,
        lambda: "baryte::ref_moe_fp16 w_up shape must be [E, I, H]",
    )
    torch._check(
        w_down.shape[0] == num_experts
        and w_down.shape[1] == hidden_size
        and w_down.shape[2] == moe_intermediate_size,
        lambda: "baryte::ref_moe_fp16 w_down shape must be [E, H, I]",
    )
    torch._check(
        1 <= top_k <= num_experts,
        lambda: "baryte::ref_moe_fp16 requires 1 <= top_k <= num_experts",
    )
    return torch.empty(hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device)


def _w4a16_packed_dims(out_features: int, in_features: int, group_size: int) -> tuple[int, int, int]:
    num_n_tiles = (out_features + 63) // 64
    num_groups = (in_features + group_size - 1) // group_size
    num_k_tiles = (num_groups * group_size) // 16
    return num_n_tiles, num_k_tiles, num_groups


@torch.library.register_fake("baryte::w4a16_pack")
def _w4a16_pack_fake(
    q_nk: torch.Tensor,
    scales_ng: torch.Tensor,
    zeros_ng: torch.Tensor | None = None,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch._check(
        q_nk.is_cuda and scales_ng.is_cuda,
        lambda: "baryte::w4a16_pack requires CUDA tensors",
    )
    torch._check(
        q_nk.device == scales_ng.device,
        lambda: "baryte::w4a16_pack tensors must be on the same CUDA device",
    )
    torch._check(q_nk.dtype == torch.uint8, lambda: "baryte::w4a16_pack requires uint8 q_nk")
    torch._check(
        scales_ng.dtype == torch.float16,
        lambda: "baryte::w4a16_pack requires float16 scales_ng",
    )
    torch._check(
        q_nk.dim() == 2 and scales_ng.dim() == 2,
        lambda: "baryte::w4a16_pack requires 2D q_nk [N, K] and scales_ng [N, num_groups]",
    )
    torch._check(group_size == 128, lambda: "baryte::w4a16_pack requires group_size == 128")
    out_features, in_features = q_nk.shape[0], q_nk.shape[1]
    torch._check(
        out_features > 0 and in_features > 0,
        lambda: "baryte::w4a16_pack requires positive out_features and in_features",
    )
    num_n_tiles, num_k_tiles, num_groups = _w4a16_packed_dims(
        out_features, in_features, group_size
    )
    torch._check(
        scales_ng.shape[0] == out_features and scales_ng.shape[1] == num_groups,
        lambda: "baryte::w4a16_pack scales_ng shape must be [out_features, num_groups]",
    )
    if zeros_ng is not None:
        torch._check(
            zeros_ng.is_cuda and zeros_ng.device == q_nk.device,
            lambda: "baryte::w4a16_pack zeros_ng must be on the same CUDA device",
        )
        torch._check(
            zeros_ng.dtype == torch.uint8,
            lambda: "baryte::w4a16_pack requires uint8 zeros_ng",
        )
        torch._check(
            zeros_ng.dim() == 2
            and zeros_ng.shape[0] == out_features
            and zeros_ng.shape[1] == num_groups,
            lambda: "baryte::w4a16_pack zeros_ng shape must be [out_features, num_groups]",
        )
    qweight = torch.empty((num_n_tiles, num_k_tiles, 128), dtype=torch.int32, device=q_nk.device)
    scales = torch.empty((num_n_tiles, num_groups, 64), dtype=torch.float16, device=q_nk.device)
    qzeros = (
        torch.empty((num_n_tiles, num_groups, 8), dtype=torch.int32, device=q_nk.device)
        if zeros_ng is not None
        else torch.empty((0,), dtype=torch.int32, device=q_nk.device)
    )
    return qweight, scales, qzeros


@torch.library.register_fake("baryte::w4a16_unpack_raw")
def _w4a16_unpack_raw_fake(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    out_features: int,
    in_features: int,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch._check(
        qweight.is_cuda and scales.is_cuda,
        lambda: "baryte::w4a16_unpack_raw requires CUDA tensors",
    )
    torch._check(
        qweight.device == scales.device,
        lambda: "baryte::w4a16_unpack_raw tensors must be on the same CUDA device",
    )
    torch._check(
        qweight.dtype == torch.int32,
        lambda: "baryte::w4a16_unpack_raw requires int32 qweight",
    )
    torch._check(
        scales.dtype == torch.float16,
        lambda: "baryte::w4a16_unpack_raw requires float16 scales",
    )
    torch._check(
        out_features > 0 and in_features > 0,
        lambda: "baryte::w4a16_unpack_raw requires positive out_features and in_features",
    )
    torch._check(group_size == 128, lambda: "baryte::w4a16_unpack_raw requires group_size == 128")
    num_n_tiles, num_k_tiles, num_groups = _w4a16_packed_dims(
        out_features, in_features, group_size
    )
    torch._check(
        qweight.dim() == 3
        and qweight.shape[0] == num_n_tiles
        and qweight.shape[1] == num_k_tiles
        and qweight.shape[2] == 128,
        lambda: "baryte::w4a16_unpack_raw qweight shape mismatch",
    )
    torch._check(
        scales.dim() == 3
        and scales.shape[0] == num_n_tiles
        and scales.shape[1] == num_groups
        and scales.shape[2] == 64,
        lambda: "baryte::w4a16_unpack_raw scales shape mismatch",
    )
    if qzeros is not None:
        torch._check(
            qzeros.is_cuda and qzeros.device == qweight.device,
            lambda: "baryte::w4a16_unpack_raw qzeros must be on the same CUDA device",
        )
        torch._check(
            qzeros.dtype == torch.int32,
            lambda: "baryte::w4a16_unpack_raw requires int32 qzeros",
        )
        torch._check(
            qzeros.dim() == 3
            and qzeros.shape[0] == num_n_tiles
            and qzeros.shape[1] == num_groups
            and qzeros.shape[2] == 8,
            lambda: "baryte::w4a16_unpack_raw qzeros shape mismatch",
        )
    return (
        torch.empty((out_features, in_features), dtype=torch.uint8, device=qweight.device),
        torch.empty((out_features, num_groups), dtype=torch.float16, device=qweight.device),
        torch.empty((out_features, num_groups), dtype=torch.uint8, device=qweight.device),
    )


@torch.library.register_fake("baryte::w4a16_dequant_f16")
def _w4a16_dequant_f16_fake(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    out_features: int,
    in_features: int,
    group_size: int = 128,
) -> torch.Tensor:
    torch._check(
        qweight.is_cuda and scales.is_cuda,
        lambda: "baryte::w4a16_dequant_f16 requires CUDA tensors",
    )
    torch._check(
        qweight.device == scales.device,
        lambda: "baryte::w4a16_dequant_f16 tensors must be on the same CUDA device",
    )
    torch._check(
        qweight.dtype == torch.int32,
        lambda: "baryte::w4a16_dequant_f16 requires int32 qweight",
    )
    torch._check(
        scales.dtype == torch.float16,
        lambda: "baryte::w4a16_dequant_f16 requires float16 scales",
    )
    torch._check(
        out_features > 0 and in_features > 0,
        lambda: "baryte::w4a16_dequant_f16 requires positive out_features and in_features",
    )
    torch._check(group_size == 128, lambda: "baryte::w4a16_dequant_f16 requires group_size == 128")
    num_n_tiles, num_k_tiles, num_groups = _w4a16_packed_dims(
        out_features, in_features, group_size
    )
    torch._check(
        qweight.dim() == 3
        and qweight.shape[0] == num_n_tiles
        and qweight.shape[1] == num_k_tiles
        and qweight.shape[2] == 128,
        lambda: "baryte::w4a16_dequant_f16 qweight shape mismatch",
    )
    torch._check(
        scales.dim() == 3
        and scales.shape[0] == num_n_tiles
        and scales.shape[1] == num_groups
        and scales.shape[2] == 64,
        lambda: "baryte::w4a16_dequant_f16 scales shape mismatch",
    )
    if qzeros is not None:
        torch._check(
            qzeros.is_cuda and qzeros.device == qweight.device,
            lambda: "baryte::w4a16_dequant_f16 qzeros must be on the same CUDA device",
        )
        torch._check(
            qzeros.dtype == torch.int32,
            lambda: "baryte::w4a16_dequant_f16 requires int32 qzeros",
        )
        torch._check(
            qzeros.dim() == 3
            and qzeros.shape[0] == num_n_tiles
            and qzeros.shape[1] == num_groups
            and qzeros.shape[2] == 8,
            lambda: "baryte::w4a16_dequant_f16 qzeros shape mismatch",
        )
    return torch.empty((out_features, in_features), dtype=torch.float16, device=qweight.device)


@torch.library.register_fake("baryte::w4a16_gemv")
def _w4a16_gemv_fake(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_features: int = -1,
    group_size: int = 128,
) -> torch.Tensor:
    torch._check(
        x.is_cuda and qweight.is_cuda and scales.is_cuda,
        lambda: "baryte::w4a16_gemv requires CUDA tensors",
    )
    torch._check(
        x.device == qweight.device and x.device == scales.device,
        lambda: "baryte::w4a16_gemv tensors must be on the same CUDA device",
    )
    torch._check(x.dtype == torch.float16, lambda: "baryte::w4a16_gemv requires float16 x")
    torch._check(
        qweight.dtype == torch.int32, lambda: "baryte::w4a16_gemv requires int32 qweight"
    )
    torch._check(
        scales.dtype == torch.float16, lambda: "baryte::w4a16_gemv requires float16 scales"
    )
    torch._check(x.dim() >= 1, lambda: "baryte::w4a16_gemv requires x.dim() >= 1")
    torch._check(qweight.dim() == 3, lambda: "baryte::w4a16_gemv requires 3D qweight")
    torch._check(scales.dim() == 3, lambda: "baryte::w4a16_gemv requires 3D scales")
    torch._check(group_size == 128, lambda: "baryte::w4a16_gemv requires group_size == 128")

    in_features = x.shape[-1]
    resolved_out = (qweight.shape[0] * 64) if out_features == -1 else out_features
    torch._check(
        resolved_out > 0 and in_features > 0,
        lambda: "baryte::w4a16_gemv requires positive out_features and in_features",
    )
    num_n_tiles, num_k_tiles, num_groups = _w4a16_packed_dims(
        resolved_out, in_features, group_size
    )
    torch._check(
        qweight.shape[0] == num_n_tiles
        and qweight.shape[1] == num_k_tiles
        and qweight.shape[2] == 128,
        lambda: "baryte::w4a16_gemv qweight shape mismatch",
    )
    torch._check(
        scales.shape[0] == num_n_tiles
        and scales.shape[1] == num_groups
        and scales.shape[2] == 64,
        lambda: "baryte::w4a16_gemv scales shape mismatch",
    )
    if qzeros is not None:
        torch._check(
            qzeros.is_cuda and qzeros.device == x.device,
            lambda: "baryte::w4a16_gemv qzeros must be on the same CUDA device",
        )
        torch._check(
            qzeros.dtype == torch.int32, lambda: "baryte::w4a16_gemv requires int32 qzeros"
        )
        torch._check(
            qzeros.dim() == 3
            and qzeros.shape[0] == num_n_tiles
            and qzeros.shape[1] == num_groups
            and qzeros.shape[2] == 8,
            lambda: "baryte::w4a16_gemv qzeros shape mismatch",
        )
    if bias is not None:
        torch._check(
            bias.is_cuda and bias.device == x.device,
            lambda: "baryte::w4a16_gemv bias must be on the same CUDA device",
        )
        torch._check(
            bias.dtype == torch.float16, lambda: "baryte::w4a16_gemv requires float16 bias"
        )
        torch._check(
            bias.dim() == 1 and bias.shape[0] == resolved_out,
            lambda: "baryte::w4a16_gemv bias must be 1D with length out_features",
        )
    out_shape = (*x.shape[:-1], resolved_out)
    return torch.empty(out_shape, dtype=x.dtype, device=x.device)


def _check_w4a16_matmul_fake(
    op_name: str,
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    bias: torch.Tensor | None,
    out_features: int,
    group_size: int,
) -> torch.Tensor:
    torch._check(
        x.is_cuda and qweight.is_cuda and scales.is_cuda,
        lambda: f"{op_name} requires CUDA tensors",
    )
    torch._check(
        x.device == qweight.device and x.device == scales.device,
        lambda: f"{op_name} tensors must be on the same CUDA device",
    )
    torch._check(x.dtype == torch.float16, lambda: f"{op_name} requires float16 x")
    torch._check(qweight.dtype == torch.int32, lambda: f"{op_name} requires int32 qweight")
    torch._check(scales.dtype == torch.float16, lambda: f"{op_name} requires float16 scales")
    torch._check(x.dim() >= 1, lambda: f"{op_name} requires x.dim() >= 1")
    torch._check(qweight.dim() == 3, lambda: f"{op_name} requires 3D qweight")
    torch._check(scales.dim() == 3, lambda: f"{op_name} requires 3D scales")
    torch._check(group_size == 128, lambda: f"{op_name} requires group_size == 128")

    in_features = x.shape[-1]
    resolved_out = (qweight.shape[0] * 64) if out_features == -1 else out_features
    torch._check(
        resolved_out > 0 and in_features > 0,
        lambda: f"{op_name} requires positive out_features and in_features",
    )
    num_n_tiles, num_k_tiles, num_groups = _w4a16_packed_dims(
        resolved_out, in_features, group_size
    )
    torch._check(
        qweight.shape[0] == num_n_tiles
        and qweight.shape[1] == num_k_tiles
        and qweight.shape[2] == 128,
        lambda: f"{op_name} qweight shape mismatch",
    )
    torch._check(
        scales.shape[0] == num_n_tiles
        and scales.shape[1] == num_groups
        and scales.shape[2] == 64,
        lambda: f"{op_name} scales shape mismatch",
    )
    if qzeros is not None:
        torch._check(
            qzeros.is_cuda and qzeros.device == x.device,
            lambda: f"{op_name} qzeros must be on the same CUDA device",
        )
        torch._check(qzeros.dtype == torch.int32, lambda: f"{op_name} requires int32 qzeros")
        torch._check(
            qzeros.dim() == 3
            and qzeros.shape[0] == num_n_tiles
            and qzeros.shape[1] == num_groups
            and qzeros.shape[2] == 8,
            lambda: f"{op_name} qzeros shape mismatch",
        )
    if bias is not None:
        torch._check(
            bias.is_cuda and bias.device == x.device,
            lambda: f"{op_name} bias must be on the same CUDA device",
        )
        torch._check(bias.dtype == torch.float16, lambda: f"{op_name} requires float16 bias")
        torch._check(
            bias.dim() == 1 and bias.shape[0] == resolved_out,
            lambda: f"{op_name} bias must be 1D with length out_features",
        )
    out_shape = (*x.shape[:-1], resolved_out)
    return torch.empty(out_shape, dtype=x.dtype, device=x.device)


@torch.library.register_fake("baryte::w4a16_gemm")
def _w4a16_gemm_fake(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_features: int = -1,
    group_size: int = 128,
    split_k: int = 0,
) -> torch.Tensor:
    torch._check(0 <= split_k <= 65535, lambda: "baryte::w4a16_gemm requires split_k >= 0")
    return _check_w4a16_matmul_fake(
        "baryte::w4a16_gemm", x, qweight, scales, qzeros, bias, out_features, group_size
    )


@torch.library.register_fake("baryte::w4a16_linear")
def _w4a16_linear_fake(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_features: int = -1,
    group_size: int = 128,
) -> torch.Tensor:
    return _check_w4a16_matmul_fake(
        "baryte::w4a16_linear", x, qweight, scales, qzeros, bias, out_features, group_size
    )


def library_path() -> Path:
    """Returns the filesystem path of the loaded `_baryte_ops` shared library."""
    return _LIBRARY_PATH


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Adds two CUDA float32 or float16 tensors elementwise via `torch.ops.baryte.vector_add`."""
    return torch.ops.baryte.vector_add(a, b)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Applies FP16 RMSNorm over the last dimension of `x` with FP32 accumulation."""
    return torch.ops.baryte.rmsnorm(x, weight, eps)


def residual_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the FP16 residual sum and its RMSNorm.

    Inputs must be contiguous and 16-byte aligned with width a multiple of 8 up to 4096.
    """
    return torch.ops.baryte.residual_rmsnorm(x, residual, weight, eps)


def qk_norm_rope_scatter(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    eps: float = 1e-5,
    per_head: bool = False,
) -> torch.Tensor:
    """Return rotated Q and write K/V into cache [2, blocks, 16, KV, 128].

    QKV is packed [T, Q + 2*KV, 128] with optional trailing row padding.
    Supply unique writable int32 slots. Invalid slots or positions yield NaN
    queries and skip both writes for that token.
    """
    return torch.ops.baryte.qk_norm_rope_scatter(
        qkv, qw, kw, positions, cos, sin, slots, cache, eps, per_head
    )


def qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-5,
    per_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies FP16 Q/K RMSNorm (full-dim or per-head) via a single fused kernel."""
    return torch.ops.baryte.qk_norm(
        q, k, q_weight, k_weight, num_q_heads, num_kv_heads, head_dim, eps, per_head
    )


def rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    rope_theta: float = 10000.0,
    rotary_dim: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies NeoX-style FP16 RoPE to 3D `q` and `k` tensors (`[T, H, D]`)."""
    resolved_rotary_dim = (q.shape[-1] if q.dim() >= 1 else 0) if rotary_dim is None else rotary_dim
    return torch.ops.baryte.rope(q, k, positions, resolved_rotary_dim, rope_theta)


def build_rope_tables(
    max_seq_len: int,
    rotary_dim: int,
    rope_theta: float = 10000.0,
    *,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precomputes FP32 RoPE cos/sin tables `[max_seq_len, rotary_dim // 2]` in FP64 on CUDA."""
    if max_seq_len < 0:
        raise ValueError("build_rope_tables requires max_seq_len >= 0")
    if rotary_dim <= 0 or (rotary_dim % 2) != 0:
        raise ValueError("build_rope_tables requires positive even rotary_dim")
    half_dim = rotary_dim // 2
    cos_table = torch.empty((max_seq_len, half_dim), dtype=torch.float32, device=device)
    sin_table = torch.empty((max_seq_len, half_dim), dtype=torch.float32, device=device)
    torch.ops.baryte.build_rope_tables(cos_table, sin_table, float(rope_theta))
    return cos_table, sin_table


def rope_with_tables(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies NeoX-style FP16 RoPE using precomputed FP32 cos/sin tables `[max_seq_len, rotary_dim // 2]`."""
    return torch.ops.baryte.rope_with_tables(q, k, positions, cos_table, sin_table)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Computes `silu(gate) * up` on FP16 CUDA tensors in FP32 precision."""
    return torch.ops.baryte.swiglu(gate, up)


def swiglu_fused(gate_up: torch.Tensor) -> torch.Tensor:
    """Computes SwiGLU from a concatenated `[..., 2 * intermediate_size]` tensor."""
    return torch.ops.baryte.swiglu_fused(gate_up)


def embedding(weight: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Gathers FP16 embedding rows for `int64` or `int32` token IDs."""
    return torch.ops.baryte.embedding(weight, token_ids)


def linear_fp16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes `x @ weight.T (+ bias)` in FP16 with FP32 Tensor Core accumulation."""
    return torch.ops.baryte.linear_fp16(x, weight, bias)


def gemm_fp16(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    alpha: float = 1.0,
    beta: float = 0.0,
    c: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes row-major `alpha * op(a) @ op(b) + beta * c` in FP16 with FP32 accumulation."""
    return torch.ops.baryte.gemm_fp16(a, b, trans_a, trans_b, alpha, beta, c)


def paged_attention(
    q: torch.Tensor,
    cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal FP16 attention over a scattered cache [2, blocks, 16, KV, 128].

    Each packed query chunk is the suffix of its row's total KV length.
    Omit cumulative query offsets for one-token-per-sequence decode.
    """
    return torch.ops.baryte.paged_attention(q, cache, block_tables, seq_lens, cu_seqlens_q)


def ref_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    past_len: int = 0,
    scale: float = 0.0,
    causal: bool = True,
) -> torch.Tensor:
    """Computes reference FP16 MHA/GQA prefill attention with FP32 online softmax."""
    return torch.ops.baryte.ref_prefill_attention(q, k, v, past_len, scale, causal)


def ref_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    kv_len: int = -1,
    scale: float = 0.0,
) -> torch.Tensor:
    """Computes reference FP16 MHA/GQA single-token decode attention over a contiguous KV cache."""
    return torch.ops.baryte.ref_decode_attention(q, k_cache, v_cache, kv_len, scale)


def kv_cache_append(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    past_len: int,
) -> None:
    """Appends `k_new` and `v_new` into pre-allocated contiguous `k_cache` and `v_cache` at `past_len`."""
    torch.ops.baryte.kv_cache_append(k_new, v_new, k_cache, v_cache, past_len)


def moe_router_topk(
    hidden_states: torch.Tensor, router_weight: torch.Tensor, norm_topk_prob: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route FP16 [T,H] through [E,H] and return weights, expert IDs and counts."""
    return torch.ops.baryte.moe_router_topk(hidden_states, router_weight, norm_topk_prob)


def moe_align_plan(
    topk_ids: torch.Tensor, expert_counts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plan contiguous int32 [T,8] IDs and [E] counts from moe_router_topk.

    Returns offsets [E+1], stable flattened assignment IDs [8*T], a fixed
    capacity queue [capacity,3] of (expert, gather start, rows) and a scalar
    live tile count. Divide assignment IDs by 8 to gather activation rows.
    Invalid expert IDs or inconsistent counts set the tile count to -1.
    """
    return torch.ops.baryte.moe_align_plan(topk_ids, expert_counts)


def moe_w4a16_gate_up_swiglu(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    gather: torch.Tensor,
    queue: torch.Tensor,
    total: torch.Tensor,
    intermediate_size: int,
) -> torch.Tensor:
    """Project x[T,H] with stacked block-8 interleaved W4A16 expert weights.

    Pass the last three outputs of moe_align_plan for this batch. The result
    is grouped FP16 [8*T, intermediate_size]. A negative total aborts on the
    GPU and leaves the result undefined. Consumers must check the same total.
    """
    return torch.ops.baryte.moe_w4a16_gate_up_swiglu(
        x, qweight, scales, qzeros, gather, queue, total, intermediate_size
    )


def moe_w4a16_down_scatter(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    topk_weights: torch.Tensor,
    gather: torch.Tensor,
    queue: torch.Tensor,
    total: torch.Tensor,
    hidden_size: int,
    deterministic: bool = False,
) -> torch.Tensor:
    """Project grouped activations x[8*T,I] with stacked W4A16 down weights and weighted-reduce.

    Pass Stage 1 topk_weights[T,8] and Stage 2 gather, queue, total for the same batch.
    Returns FP16 [T, hidden_size]. When deterministic=False, uses fast FP32 atomicAdd
    scatter-reduce; when deterministic=True, uses deterministic two-pass segmented
    gather-reduce over slots 0..7. A negative total aborts on the GPU and leaves the
    allocation uninitialized.
    """
    return torch.ops.baryte.moe_w4a16_down_scatter(
        x,
        qweight,
        scales,
        qzeros,
        topk_weights,
        gather,
        queue,
        total,
        hidden_size,
        deterministic,
    )


def moe_w4a16_forward(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    gate_up_qweight: torch.Tensor,
    gate_up_scales: torch.Tensor,
    gate_up_qzeros: torch.Tensor | None,
    down_qweight: torch.Tensor,
    down_scales: torch.Tensor,
    down_qzeros: torch.Tensor | None,
    intermediate_size: int,
    norm_topk_prob: bool = False,
    deterministic: bool = False,
) -> torch.Tensor:
    """Runs the 4-stage zero-host-sync W4A16 Sparse-MoE forward pass.

    Composes router_topk -> align_plan -> gate_up_swiglu -> down_scatter using
    a single contiguous workspace with zero host syncs. Returns FP16 [T, H].
    """
    return torch.ops.baryte.moe_w4a16_forward(
        hidden_states,
        router_weight,
        gate_up_qweight,
        gate_up_scales,
        gate_up_qzeros,
        down_qweight,
        down_scales,
        down_qzeros,
        intermediate_size,
        norm_topk_prob,
        deterministic,
    )


def ref_topk_softmax(
    router_logits: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes FP32 softmax over experts and selects deterministic top-k weights and IDs."""
    return torch.ops.baryte.ref_topk_softmax(router_logits, top_k, norm_topk_prob)


def ref_moe_fp16(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = False,
) -> torch.Tensor:
    """Computes reference FP16 Sparse-MoE layer output with FP32 routing and accumulation."""
    return torch.ops.baryte.ref_moe_fp16(
        hidden_states, router_weight, w_gate, w_up, w_down, top_k, norm_topk_prob
    )


def w4a16_pack(
    q_nk: torch.Tensor,
    scales_ng: torch.Tensor,
    zeros_ng: torch.Tensor | None = None,
    *,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Packs `[N, K]` 4-bit weights, `[N, G]` FP16 scales, and optional `[N, G]` zero-points into `baryte_w4a16_v1`."""
    qweight, scales, qzeros = torch.ops.baryte.w4a16_pack(q_nk, scales_ng, zeros_ng, group_size)
    return qweight, scales, (None if zeros_ng is None else qzeros)


def w4a16_unpack_raw(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    out_features: int,
    in_features: int,
    *,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpacks `baryte_w4a16_v1` tensors back into `(q_nk [N, K], scales_ng [N, G], zeros_ng [N, G])`."""
    return torch.ops.baryte.w4a16_unpack_raw(
        qweight, scales, qzeros, out_features, in_features, group_size
    )


def w4a16_dequant_f16(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    out_features: int,
    in_features: int,
    *,
    group_size: int = 128,
) -> torch.Tensor:
    """Dequantizes `baryte_w4a16_v1` packed weights into `[N, K]` FP16 using PTX `lop3.b32` magic-bias."""
    return torch.ops.baryte.w4a16_dequant_f16(
        qweight, scales, qzeros, out_features, in_features, group_size
    )


def w4a16_gemv(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    out_features: int | None = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Computes `x @ dequant(W)^T (+ bias)` using Baryte's hand-written W4A16 GEMV kernel (`M <= 8`)."""
    resolved_out = -1 if out_features is None else int(out_features)
    return torch.ops.baryte.w4a16_gemv(
        x, qweight, scales, qzeros, bias, resolved_out, group_size
    )


def w4a16_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    out_features: int | None = None,
    group_size: int = 128,
    split_k: int = 0,
) -> torch.Tensor:
    """Computes `x @ dequant(W)^T (+ bias)` using Baryte's Ada `SM 8.9` Marlin-style W4A16 Tensor-Core GEMM."""
    resolved_out = -1 if out_features is None else int(out_features)
    return torch.ops.baryte.w4a16_gemm(
        x, qweight, scales, qzeros, bias, resolved_out, group_size, int(split_k)
    )


def w4a16_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    out_features: int | None = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Computes `x @ dequant(W)^T (+ bias)` via Baryte's automatic W4A16 GEMV/GEMM dispatcher."""
    resolved_out = -1 if out_features is None else int(out_features)
    return torch.ops.baryte.w4a16_linear(
        x, qweight, scales, qzeros, bias, resolved_out, group_size
    )


__all__ = [
    "build_rope_tables",
    "embedding",
    "gemm_fp16",
    "kv_cache_append",
    "library_path",
    "linear_fp16",
    "qk_norm",
    "qk_norm_rope_scatter",
    "residual_rmsnorm",
    "paged_attention",
    "allocate_quantized_kv",
    "quantized_attention",
    "quantized_scatter",
    "ref_decode_attention",
    "ref_moe_fp16",
    "ref_prefill_attention",
    "ref_topk_softmax",
    "moe_router_topk",
    "moe_align_plan",
    "moe_w4a16_down_scatter",
    "moe_w4a16_forward",
    "moe_w4a16_gate_up_swiglu",
    "rmsnorm",
    "rope",
    "rope_with_tables",
    "select_tokens",
    "swiglu",
    "swiglu_fused",
    "vector_add",
    "w4a16_dequant_f16",
    "w4a16_gemm",
    "w4a16_gemv",
    "w4a16_linear",
    "w4a16_pack",
    "w4a16_unpack_raw",
]
