"""D3.3 parity against dequantized FP16 expert weights, with FP32 SwiGLU."""

import pytest
import torch
import torch.nn.functional as F

import baryte_ops as ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def inputs(t, e, h, width, asym, offset=0):
    gen = torch.Generator(device="cuda").manual_seed(3300 + t)
    n, g = (width + 31) // 32, (h + 127) // 128

    def words(*shape):
        return torch.randint(-(2**31), 2**31, shape, generator=gen, device="cuda", dtype=torch.int32)

    # Randomize even padded nibbles. Neither K nor N padding may leak into a live output.
    q = words(e, n, g * 8, 128)
    s = torch.rand((e, n, g, 64), generator=gen, device="cuda").add_(0.25).mul_(0.01).half()
    z = words(e, n, g, 8) if asym else None
    x = torch.randn(t * h + offset, generator=gen, device="cuda").half()[offset:].view(t, h)
    return x, q, s, z


def plan(ids, e):
    counts = torch.bincount(ids.flatten(), minlength=e).int()
    return ops.moe_align_plan(ids, counts)


def check(args, ids, width, actual):
    x, q, scales, zeros = args
    assert actual.shape == (ids.numel(), width)
    assert actual.dtype == torch.float16 and actual.is_contiguous()
    if not ids.numel():
        return
    # Independent stable grouping, including repeated slots and empty experts.
    flat = ids.flatten()
    index = flat.argsort(stable=True) >> 3
    counts = flat.bincount(minlength=len(q)).tolist()
    ref = torch.empty_like(actual, dtype=torch.float32)
    start = 0
    for expert, count in enumerate(counts):
        if not count:
            continue
        stop = start + count
        w = ops.w4a16_dequant_f16(
            q[expert], scales[expert], None if zeros is None else zeros[expert],
            q.shape[1] * 64, x.shape[1],
        )
        projection = x[index[start:stop]].float() @ w.float().T
        gate, up = projection.view(count, -1, 2, 8).unbind(2)
        ref[start:stop] = (F.silu(gate) * up).reshape(count, -1)[:, :width]
        start = stop
    y = actual.float()
    assert torch.isfinite(y).all() and torch.isfinite(ref).all()
    torch.testing.assert_close(y, ref, rtol=5e-3, atol=2e-3)
    err = (y - ref).square().mean(1).sqrt()
    rms = ref.square().mean(1).sqrt()
    assert (err / rms.clamp_min(1e-6)).max() <= 3e-3
    assert F.cosine_similarity(y, ref, dim=1).min() >= 0.9998


@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("e,h,width", [(64, 2048, 1024), (128, 2048, 768), (64, 141, 37)])
def test_parity(asym, e, h, width):
    for t in (0, 1, 37, 129):
        args = inputs(t, e, h, width, asym)
        gen = torch.Generator(device="cuda").manual_seed(3301)
        ids = torch.randint(e, (t, 8), device="cuda", dtype=torch.int32, generator=gen)
        if t == 1:
            ids[0] = torch.arange(e - 8, e, device="cuda")
        if t == 37:
            ids.fill_(e - 1)
        if t == 129:
            # All 16 tile lengths and repeated tiles, scattered across tokens.
            flat = torch.arange(1, 17, device="cuda", dtype=torch.int32)
            tail = flat.repeat_interleave(flat.long())
            ids.view(-1)[:len(tail)] = tail
            ids.view(-1)[len(tail):] = e - 1
            ids = ids.flatten()[torch.randperm(t * 8, generator=gen, device="cuda")].view(t, 8)
        call = (*args, *plan(ids, e)[1:], width)
        out = ops.moe_w4a16_gate_up_swiglu(*call)
        check(args, ids, width, out)
        assert torch.equal(out.view(torch.int16), ops.moe_w4a16_gate_up_swiglu(*call).view(torch.int16))


@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("h,width,offset", [(128, 29, 1), (255, 40, 0), (256, 65, 0)])
def test_zipf_prefill(asym, h, width, offset):
    t, e = 4096, 128
    args = inputs(t, e, h, width, asym, offset)
    p = torch.arange(1, e + 1, device="cuda").float().pow(-1.25)
    gen = torch.Generator(device="cuda").manual_seed(3302)
    ids = torch.multinomial(p, 8 * t, replacement=True, generator=gen).int().view(t, 8)
    out = ops.moe_w4a16_gate_up_swiglu(*args, *plan(ids, e)[1:], width)
    check(args, ids, width, out)


@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("e", [64, 128])
def test_router_plan_graph(asym, e):
    t, h, width = 33, 256, 67
    args = inputs(t, e, h, width, asym)
    x = args[0]
    w = torch.eye(h, device="cuda", dtype=x.dtype).repeat_interleave(8, dim=0)[:e]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, ids, counts = ops.moe_router_topk(x, w, True)
        _, gather, queue, total = ops.moe_align_plan(ids, counts)
        y = ops.moe_w4a16_gate_up_swiglu(*args, gather, queue, total, width)
    lengths = set()
    for active in (1, e // 8, 3, 1):
        x.zero_()
        x[torch.arange(t), torch.arange(t) % active] = 1
        graph.replay()
        check(args, ids, width, y)
        lengths.add(total.item())
        before = y.clone()
        graph.replay()
        assert torch.equal(before.view(torch.int16), y.view(torch.int16))
    assert len(lengths) > 1


@pytest.mark.parametrize("asym", [False, True])
def test_invalid_plan_aborts_and_recovers(asym):
    args = inputs(5, 64, 129, 33, asym)
    ids = torch.zeros(5, 8, device="cuda", dtype=torch.int32)
    counts = torch.bincount(ids.flatten(), minlength=64).int()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, gather, queue, total = ops.moe_align_plan(ids, counts)
        y = ops.moe_w4a16_gate_up_swiglu(*args, gather, queue, total, 33)
    for valid in (True, False, True):
        y.fill_(42)
        counts[0] = 40 if valid else 39
        graph.replay()
        if valid:
            check(args, ids, 33, y)
        else:
            assert total.item() == -1 and (y == 42).all()


@pytest.mark.parametrize("asym", [False, True])
def test_opcheck_and_validation(asym):
    ids = torch.arange(24, device="cuda", dtype=torch.int32).view(3, 8)
    args = (*inputs(3, 64, 128, 48, asym), *plan(ids, 64)[1:], 48)
    torch.library.opcheck(torch.ops.baryte.moe_w4a16_gate_up_swiglu, args)
    x, q, s, z, gather, queue, total, _ = args
    for i, value in [(0, x.float()), (1, q[:, :1]), (2, s.cpu()), (3, q),
                     (4, gather[:-1]), (5, queue.T), (6, total.view(1)), (7, 0), (7, 65)]:
        with pytest.raises((RuntimeError, ValueError)):
            ops.moe_w4a16_gate_up_swiglu(*args[:i], value, *args[i + 1:])


@pytest.mark.parametrize("t", [1, 16])
def test_fp32_projection_survives_half_overflow(t):
    # The up projection is 131072, outside FP16. The gate is 0.125, so
    # applying SwiGLU before rounding gives a finite, representable result.
    x = torch.full((t, 128), 8, dtype=torch.float16, device="cuda")
    q = torch.full((64, 128), 9, dtype=torch.uint8, device="cuda")
    s = torch.full((4, 2, 8), 128, dtype=x.dtype, device="cuda")
    s[:, 0] = 1 / 8192
    qw, sc, _ = ops.w4a16_pack(q, s.view(64, 1))
    ids = torch.arange(8, device="cuda", dtype=torch.int32).repeat(t, 1)
    args = x, qw.repeat(64, 1, 1, 1), sc.repeat(64, 1, 1, 1), None
    out = ops.moe_w4a16_gate_up_swiglu(*args, *plan(ids, 64)[1:], 32)
    check(args, ids, 32, out)


@pytest.mark.parametrize("t", [1, 16])
def test_nonfinite_activation(t):
    args = inputs(t, 64, 128, 32, False)
    args[0][0, 0] = float("nan")
    ids = torch.arange(8, device="cuda", dtype=torch.int32).repeat(t, 1)
    out = ops.moe_w4a16_gate_up_swiglu(*args, *plan(ids, 64)[1:], 32)
    assert torch.isnan(out[::t]).all()
    assert torch.isfinite(out.view(8, t, -1)[:, 1:]).all()
