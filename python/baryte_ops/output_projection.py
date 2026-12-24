"""FP16 projection from hidden states to logits."""

from __future__ import annotations

import torch


@torch.library.register_fake("baryte::output_projection")
def _output_projection_fake(x, weight):
    for t in x, weight:
        torch._check(t.is_cuda and t.device == x.device and t.is_contiguous())
        torch._check(t.ndim == 2 and t.dtype == torch.half)
    torch._check(x.shape[1] == weight.shape[1] and x.shape[1] > 0 and x.shape[1] % 256 == 0)
    return x.new_empty((x.shape[0], weight.shape[0]))


def output_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``x @ weight.T`` for few rows of x and a weight larger than any cache.

    x is [M, K] and weight [N, K], both FP16 with K a multiple of 256. Sums are FP32.
    Every row of the result depends on its row of x alone, bit for bit.
    """
    return torch.ops.baryte.output_projection(x, weight)
