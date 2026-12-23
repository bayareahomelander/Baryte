"""Greedy and temperature, top-k and top-p token selection from FP16 logits."""

from __future__ import annotations

import torch


@torch.library.register_fake("baryte::select_tokens")
def _select_tokens_fake(logits, temperature, top_k, top_p, draw):
    torch._check(logits.is_cuda and logits.is_contiguous() and logits.dtype == torch.half)
    torch._check(logits.ndim == 2 and 0 < logits.shape[1] < 1 << 24)
    rows = logits.shape[0]
    torch._check(all(len(p) == rows for p in (temperature, top_k, top_p, draw)))
    return (logits.new_empty((rows,), dtype=torch.int32),
            logits.new_empty((rows, 2), dtype=torch.int32),
            logits.new_empty((rows, 2), dtype=torch.float32))


def select_tokens(logits, temperature=0.0, top_k=0, top_p=1.0, draw=0.0):
    """Pick one token per row. Returns (tokens, top-2 IDs, top-2 logits).

    Parameters are scalars or one value per row. Temperature 0 takes the largest
    logit. Otherwise the token is where the running probability passes ``draw``,
    in rank order after top_k or top_p and in ID order without them. Equal logits
    rank by ascending ID. A row with a NaN, a +Inf or nothing finite gives -1.
    """
    rows = logits.shape[0]
    per_row = [list(p) if isinstance(p, (list, tuple)) else [p] * rows
               for p in (temperature, top_k, top_p, draw)]
    return torch.ops.baryte.select_tokens(logits, *per_row)
