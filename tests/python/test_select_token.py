"""GPU token selection against a PyTorch reference in FP64."""

import math
import random

import pytest
import torch

import baryte_ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def reference(row, temperature, top_k, top_p, draw):
    """Token and distance of the draw to the nearest border between two tokens."""
    logits = row.double()
    if temperature == 0:
        return int(torch.sort(logits, descending=True, stable=True).indices[0]), 1.0
    ids = torch.arange(len(logits), device=row.device)
    ranked = 0 < top_k < int(torch.isfinite(logits).sum()) or top_p < 1
    if ranked:
        logits, ids = torch.sort(logits, descending=True, stable=True)
    p = torch.softmax(logits / temperature, 0)
    if ranked and top_k > 0:
        p[top_k:] = 0
        p = p / p.sum()
    if top_p < 1:
        before = p.cumsum(0) - p
        p = torch.where(before < top_p, p, 0.0)
        p = p / p.sum()
    running = p.cumsum(0)
    at = int(torch.searchsorted(running, draw, right=True).clamp(max=int(p.nonzero().max())))
    return int(ids[at]), float((running - draw).abs().min())


def make_logits(rows, vocab, kind, gen):
    x = 3 * torch.randn(rows, vocab, generator=gen, device="cuda")
    if kind == "ties":
        x = x.round()
    elif kind == "masked":
        hidden = torch.rand(rows, vocab, generator=gen, device="cuda") < 0.9
        hidden[:, vocab // 2] = False
        x = x.masked_fill(hidden, -math.inf)
    return x.half()


@pytest.mark.parametrize("kind", ["spread", "ties", "masked"])
@pytest.mark.parametrize("vocab", [2, 100, 50304, 151936])
def test_matches_pytorch(vocab, kind):
    gen = torch.Generator("cuda").manual_seed(vocab)
    rng = random.Random(vocab)
    rows = 96
    logits = make_logits(rows, vocab, kind, gen)
    params = [(rng.choice([0.0, 0.2, 0.7, 1.0, 2.0]), rng.choice([0, 0, 1, 5, 50]),
               rng.choice([1.0, 1.0, 0.95, 0.5, 0.05]), rng.random()) for _ in range(rows)]
    tokens, top_ids, top_logits = baryte_ops.select_tokens(logits, *map(list, zip(*params)))

    best = torch.sort(logits.float(), dim=1, descending=True, stable=True)
    assert torch.equal(top_ids, best.indices[:, :2].int())
    assert torch.equal(top_logits, best.values[:, :2])
    borders = 0
    for i, p in enumerate(params):
        want, distance = reference(logits[i], *p)
        if int(tokens[i]) != want:
            # Probabilities are rounded to about 1e-7, so only a draw this close to a border may differ.
            assert distance < 1e-6, (i, p, int(tokens[i]), want, distance)
            borders += 1
    assert borders <= 1


def test_frequencies_follow_the_distribution():
    logits = torch.tensor([[1.0, 2.0, 0.5, 2.0, -1.0, 0.0, -math.inf, 1.5]], device="cuda").half()
    n = 20000
    tokens, _, _ = baryte_ops.select_tokens(logits.expand(n, -1).contiguous(), 0.8, 0, 1.0,
                                            [(i + 0.5) / n for i in range(n)])
    counts = torch.bincount(tokens.long(), minlength=8).double() / n
    want = torch.softmax(logits[0].double() / 0.8, 0)
    assert (counts - want).abs().max() <= 1 / n


def test_unusable_rows_and_arguments():
    logits = torch.zeros(4, 10, device="cuda").half()
    logits[0, 9] = math.nan
    logits[1, 0] = math.inf
    logits[2] = -math.inf
    for temperature in (0.0, 1.0):
        tokens, _, _ = baryte_ops.select_tokens(logits, temperature, draw=0.55)
        assert tokens.tolist() == [-1, -1, -1, 5 if temperature else 0]
    for bad in ({"temperature": -1.0}, {"top_p": 0.0}, {"top_k": -1}, {"draw": 1.0}, {"draw": [0.0]}):
        with pytest.raises(RuntimeError):
            baryte_ops.select_tokens(logits, **bad)


def test_opcheck():
    logits = torch.randn(3, 64, device="cuda").half()
    args = (logits, [0.0, 1.0, 0.5], [0, 4, 0], [1.0, 1.0, 0.9], [0.0, 0.3, 0.7])
    torch.library.opcheck(torch.ops.baryte.select_tokens, args)
