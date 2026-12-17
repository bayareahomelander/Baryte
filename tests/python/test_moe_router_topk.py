"""D3.1 fused router. All probability comparisons are exact, including normalization."""

import pytest
import torch
import torch.nn.functional as F

import baryte_ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
HALF = dict(device="cuda", dtype=torch.float16)


@pytest.fixture
def fp32_accumulation():
    # cuBLAS may otherwise truncate partial sums to FP16 before the final cast.
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_fp16_reduced_precision_reduction
    matmul.allow_fp16_reduced_precision_reduction = False
    try:
        yield
    finally:
        matmul.allow_fp16_reduced_precision_reduction = previous


def reference(logits, normalize):
    probs = F.softmax(logits.float(), dim=1)
    p, ids = torch.sort(probs, dim=1, descending=True, stable=True)
    weights, ids = p[:, :8], ids[:, :8]
    if normalize:
        weights = weights / weights.sum(dim=1, keepdim=True)
    counts = torch.zeros(logits.size(1), device="cuda", dtype=torch.int32)
    flat = ids.flatten()
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    return weights, ids.int(), counts


def check(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("experts", [64, 128])
def test_every_token_count(experts, fp32_accumulation):
    # Dense, exactly representable dyadic partial sums isolate the fused
    # operation from cuBLAS changing split-K and summation order with T.
    gen = torch.Generator(device="cuda").manual_seed(3100 + experts)
    x = torch.randint(-8, 9, (2048, 2048), generator=gen, **HALF) / 4
    w = torch.randint(-8, 9, (experts, 2048), generator=gen, **HALF) / 256
    # Batch the comparison flags to avoid synchronizing after every launch.
    passed = []
    for t in range(1, 2049):
        logits = F.linear(x[:t], w)
        for normalize in (False, True):
            actual = baryte_ops.moe_router_topk(x[:t], w, normalize)
            expected = reference(logits, normalize)
            passed.append(torch.stack([(a == b).all() for a, b in zip(actual, expected)]))
    flags = torch.stack(passed).view(2048, 2, 3).cpu()
    if not flags.all():
        row, norm, field = (~flags).nonzero()[0].tolist()
        pytest.fail(f"T={row + 1}, norm={norm}, mismatch in {('weights', 'ids', 'counts')[field]}")


@pytest.mark.parametrize("experts", [64, 128])
@pytest.mark.parametrize("normalize", [False, True])
def test_dense_fp16_projection(experts, normalize, fp32_accumulation):
    gen = torch.Generator(device="cuda").manual_seed(3123)
    x = torch.randn(2048, 2048, generator=gen, **HALF)
    w = torch.randn(experts, 2048, generator=gen, **HALF) / 2048**0.5
    # Fix the PyTorch projection geometry. On both SM75 and SM89, batching
    # 64-row GEMMs avoids cuBLAS split-K changes with the prefix length.
    logits = torch.bmm(x.view(32, 64, 2048), w.T.expand(32, -1, -1)).view(2048, experts)
    weights, ids, _ = reference(logits, normalize)
    rows = torch.zeros_like(logits, dtype=torch.int32)
    counts = rows.scatter_(1, ids.long(), 1).cumsum(0, dtype=torch.int32)
    passed = []
    for t in range(1, 2049):
        a, b, c = baryte_ops.moe_router_topk(x[:t], w, normalize)
        passed.append((a == weights[:t]).all() & (b == ids[:t]).all() & (c == counts[t - 1]).all())
    flags = torch.stack(passed).cpu()
    if not flags.all():
        t = int((~flags).nonzero()[0, 0]) + 1
        check(baryte_ops.moe_router_topk(x[:t], w, normalize), reference(logits[:t], normalize))
        pytest.fail(f"Non-reproducible mismatch at T={t}")


@pytest.mark.parametrize("experts", [64, 128])
@pytest.mark.parametrize("normalize", [False, True])
def test_ties_underflow_nonfinite_and_masking(experts, normalize):
    # H=1 directly controls logits, including zero-probability ties across lanes.
    x = torch.ones(9, 1, **HALF)
    w = torch.zeros(experts, 1, **HALF)
    for values in (0.0, -float("inf"), 65504.0):
        w.fill_(values)
        check(baryte_ops.moe_router_topk(x, w, normalize), reference(F.linear(x, w), normalize))
    w.fill_(-float("inf"))
    w[[1, 31, 32, 45, 62, 63]] = 2
    w[17] = -200
    for value in (1.0, float("nan"), float("inf")):
        w[-1] = value
        check(baryte_ops.moe_router_topk(x, w, normalize), reference(F.linear(x, w), normalize))
    # One bad activation must not poison neighboring tokens in the same tile.
    w.fill_(1)
    x[3] = float("nan")
    x[7] = float("inf")
    check(baryte_ops.moe_router_topk(x, w, normalize), reference(F.linear(x, w), normalize))


@pytest.mark.parametrize("hidden", [1, 7, 16, 33, 129])
def test_layouts_and_tails(hidden):
    x = torch.arange(17 * hidden + 1, **HALF)[1:].view(17, hidden).remainder_(7)
    w = torch.arange(hidden * 64, **HALF).view(hidden, 64).remainder_(5).t()
    check(baryte_ops.moe_router_topk(x, w), reference(F.linear(x, w), False))


@pytest.mark.parametrize("offset", [1, 2])
def test_unaligned_router_input_or_weight(offset):
    # A contiguous slice may only have 2- or 4-byte alignment at H=2048.
    def matrix(rows, start):
        values = torch.arange(rows * 2048 + start, device="cuda", dtype=torch.int32)
        return (values.remainder(7) - 3).half()[start:].view(rows, 2048)

    for a, b in ((offset, 0), (0, offset)):
        x, w = matrix(9, a), matrix(64, b)
        for t in (1, 8, 9):
            check(baryte_ops.moe_router_topk(x[:t], w), reference(F.linear(x[:t], w), False))


def test_graph_replay_replaces_histogram():
    x = torch.ones(257, 16, **HALF)
    w = torch.arange(128, **HALF)[:, None].expand(-1, 16).contiguous() / 128
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = baryte_ops.moe_router_topk(x, w, True)
    for value in (1, -1, 0, 1):
        x.fill_(value)
        g.replay()
        check(out, reference(F.linear(x, w), True))


@pytest.mark.parametrize("experts", [64, 128])
@pytest.mark.parametrize("tokens", [1, 8, 9, 513, 1025])
def test_vector_router_replay_cutoff_and_overflow(experts, tokens):
    # Seven winners, then a tie across lanes for the eighth slot. Change
    # the winning set, overflow one projection, and restore the original.
    x = torch.zeros(tokens, 2048, **HALF)
    w = torch.zeros(experts, 2048, **HALF)
    w[1:8, 0] = 3
    w[[31, 32], 0] = 2
    w[-8:, 0] = -1
    w[-1, 1] = 65504
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = baryte_ops.moe_router_topk(x, w, True)
    for value, scale in [(1, 0), (-1, 0), (1, 2), (1, -2), (1, 0)]:
        x[:, 0] = value
        x[-1, 1] = scale
        g.replay()
        check(out, reference(F.linear(x, w), True))


def test_opcheck_empty_and_validation():
    x = torch.ones(5, 64, **HALF)
    w = torch.ones(64, 64, **HALF)
    torch.library.opcheck(torch.ops.baryte.moe_router_topk, (x, w, True))
    weights, ids, counts = baryte_ops.moe_router_topk(x[:0], w)
    assert weights.shape == ids.shape == (0, 8)
    assert counts.shape == (64,) and not counts.any()
    for a, b in ((x.cpu(), w), (x.float(), w), (x, w.float()), (x[0], w),
                 (x, w[0]), (x, w[:63]), (x, w[:, :-1]), (x[:, :0], w[:, :0])):
        with pytest.raises((RuntimeError, ValueError)):
            baryte_ops.moe_router_topk(a, b)
