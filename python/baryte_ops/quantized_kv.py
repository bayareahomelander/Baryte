"""Caller-owned single-layer quantized pages and packed causal suffix operations."""

from __future__ import annotations

import math

import torch

RECORD_BYTES = {"int8": 4224, "int4": 2176, "kivi": 2624}


def allocate_quantized_kv(
    format: str, blocks: int, kv_heads: int, sequences: int, window: int = 0,
    max_chunk: int = 1, *, device="cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate (physical records, row-local FP16 rings) outside capture.

    The newest window tokens and the remainder of their oldest page stay in
    FP16. Set window=0 for ordinary per-token quantization. Kivi always stages
    the incomplete page. Copy the ring on fork, reorder it with batch rows
    and provide exclusive writable pages for each append.
    """
    if (format not in RECORD_BYTES or min(blocks, kv_heads, sequences, max_chunk) < 1
            or window < 0 or window % 16):
        raise ValueError("Invalid KV format, dimensions or window")
    pages = (window + max_chunk + 30) // 16 if window or format == "kivi" else 0
    records = torch.empty((blocks, kv_heads, RECORD_BYTES[format]), device=device, dtype=torch.uint8)
    recent = torch.empty((sequences, 2, pages, 16, kv_heads, 128), device=device, dtype=torch.half)
    return records, recent


def _batch(x, records, recent, tables, lengths, window, offsets, scatter):
    torch._check(x.is_cuda and x.dtype == torch.half and x.is_contiguous())
    torch._check(x.ndim == 3 and x.shape[0] > 0 and x.shape[-1] == 128)
    for t in records, recent, tables, lengths:
        torch._check(t.device == x.device and t.is_contiguous())
    torch._check(records.ndim == 3 and records.dtype == torch.uint8)
    blocks, kv, size = records.shape
    q = x.shape[1] - (2 * kv if scatter else 0)
    torch._check(blocks > 0 and 0 < q <= 32767 and q in (kv, 8 * kv))
    torch._check(size in RECORD_BYTES.values() and window >= 0 and window % 16 == 0)
    torch._check(tables.dtype == lengths.dtype == torch.int32 and tables.ndim == 2)
    rows, stride = tables.shape
    torch._check(rows > 0 and stride > 0 and lengths.shape == (rows,))
    torch._check(recent.ndim == 6 and recent.dtype == torch.half)
    pages = recent.shape[2]
    torch._check(recent.shape == (rows, 2, pages, 16, kv, 128))
    torch._check(pages > window // 16 or (not window and size != RECORD_BYTES["kivi"]))
    if offsets is None:
        torch._check(rows == x.shape[0])
    else:
        torch._check(offsets.device == x.device and offsets.is_contiguous())
        torch._check(offsets.dtype == torch.int32 and offsets.shape == (rows + 1,))
    return q, kv


@torch.library.register_fake("baryte::quantized_scatter")
def _scatter_fake(qkv, qw, kw, positions, cos, sin, records, recent, block_tables,
                  seq_lens, window, eps, per_head, cu_seqlens_q=None):
    q, kv = _batch(qkv, records, recent, block_tables, seq_lens, window, cu_seqlens_q, True)
    for t in qw, kw, positions, cos, sin:
        torch._check(t.device == qkv.device and t.is_contiguous())
    torch._check(math.isfinite(eps) and eps >= 0 and (per_head or q <= 32))
    torch._check(qw.dtype == kw.dtype == torch.half)
    torch._check(qw.shape == (128 if per_head else q * 128,))
    torch._check(kw.shape == (128 if per_head else kv * 128,))
    torch._check(positions.dtype == torch.long and positions.shape == (qkv.shape[0],))
    torch._check(cos.dtype == sin.dtype == torch.float32 and cos.ndim == 2)
    torch._check(cos.shape == sin.shape and cos.shape[1] == 64 and cos.shape[0] > 0)
    return qkv.new_empty((qkv.shape[0], q, 128))


@torch.library.register_fake("baryte::quantized_attention")
def _attention_fake(q, records, recent, block_tables, seq_lens, window, cu_seqlens_q=None):
    _batch(q, records, recent, block_tables, seq_lens, window, cu_seqlens_q, False)
    return torch.empty_like(q)


def quantized_scatter(qkv, qw, kw, positions, cos, sin, records, recent, block_tables,
                      seq_lens, window, eps, per_head, cu_seqlens_q=None):
    """Normalize/rotate packed QKV, append KV in place and return FP16 Q.

    seq_lens includes the suffix. Positions index RoPE, while the table and
    lengths select the physical slots. Use the same window for every call.
    """
    return torch.ops.baryte.quantized_scatter(
        qkv, qw, kw, positions, cos, sin, records, recent, block_tables, seq_lens,
        window, eps, per_head, cu_seqlens_q,
    )


def quantized_attention(q, records, recent, block_tables, seq_lens, window, cu_seqlens_q=None):
    """Causal MHA or 8:1 GQA on the most recently appended packed suffix."""
    return torch.ops.baryte.quantized_attention(
        q, records, recent, block_tables, seq_lens, window, cu_seqlens_q,
    )
