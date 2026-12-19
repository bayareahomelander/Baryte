"""Fused auxiliary ops against Phase 1 and independent FP32 PyTorch arithmetic."""

import pytest
import torch

import baryte_ops as ops
from eval.parity import assert_fp16_parity

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def check(x, ref):
    assert_fp16_parity(x.flatten(1), ref.flatten(1), max_token_rel_rmse=1e-3)


def norm(x, w, eps):
    f = x.float().reshape(-1, w.numel())
    inv = torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)
    return (w.float() * (f * inv)).half().view_as(x)


@pytest.mark.parametrize("width", [8, 136, 512, 2048, 4096])
@pytest.mark.parametrize("tokens", [0, 1, 17, 129])
def test_residual_rmsnorm(tokens, width):
    rng = torch.Generator(device="cuda").manual_seed(4200 + width)
    x = torch.randn(tokens, width, generator=rng, device="cuda").half()
    residual = torch.randn(x.shape, generator=rng, device="cuda").half()
    w = torch.randn(width, generator=rng, device="cuda").half()
    x[::3] *= 32
    x[1::3] *= 1e-4
    residual[1::3] *= 1e-4
    residual[2::5] = -x[2::5]
    eps = 1e-6
    s, y = ops.residual_rmsnorm(x, residual, w, eps)
    phase1 = ops.vector_add(x, residual)
    assert torch.equal(s, phase1) and torch.equal(s, x + residual)
    check(y, ops.rmsnorm(phase1, w, eps))
    check(y, norm(x + residual, w, eps))
    assert torch.equal(y, ops.residual_rmsnorm(x, residual, w, eps)[1])


def inputs(tokens=17, q=16, kv=16, per_head=False, pad=0):
    g = torch.Generator(device="cuda").manual_seed(42 + q + tokens)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=g).half()

    qkv = rand(tokens, q + 2 * kv + pad, 128)[:, : q + 2 * kv]
    qkv[1::4] *= 32
    qkv[2::4] *= 1e-4
    qw = 1 + 0.2 * rand(128 if per_head else q * 128)
    kw = 1 + 0.2 * rand(128 if per_head else kv * 128)
    positions = torch.randint(32768, (tokens,), device="cuda", generator=g)
    if tokens:
        positions[0], positions[-1] = 0, 32767
    cos, sin = ops.build_rope_tables(32768, 128, 1e6 if per_head else 10000.0)
    blocks = 2 + tokens // 16
    slots = torch.randperm(blocks * 16, generator=g, device="cuda", dtype=torch.int32)[:tokens]
    cache = rand(2, blocks, 16, kv, 128)
    return qkv, qw, kw, positions, cos, sin, slots, cache, 1e-6, per_head


def verify(args, out, before):
    qkv, qw, kw, pos, cos, sin, slots, cache, eps, per_head = args
    kv = cache.shape[3]
    q = qkv.shape[1] - 2 * kv
    x, y, v = qkv.split([q, kv, kv], dim=1)
    q1, k1 = ops.qk_norm(x, y, qw, kw, q, kv, 128, eps, per_head)
    q1, k1 = ops.rope_with_tables(q1, k1, pos, cos, sin)

    def rotate(z):
        a, b = z.float().chunk(2, dim=-1)
        c, s = cos[pos, None], sin[pos, None]
        return torch.cat((a * c - b * s, b * c + a * s), dim=-1).half()

    k_cache, v_cache = cache.flatten(1, 2)
    k = k_cache[slots]
    check(out, q1)
    check(k, k1)
    check(out, rotate(norm(x, qw, eps)))
    check(k, rotate(norm(y, kw, eps)))
    assert torch.equal(v_cache[slots], v)
    untouched = torch.ones(len(k_cache), device="cuda", dtype=torch.bool)
    untouched[slots] = False
    assert torch.equal(cache.flatten(1, 2)[:, untouched], before.flatten(1, 2)[:, untouched])


@pytest.mark.parametrize("tokens", [0, 1, 15, 16, 17, 65])
@pytest.mark.parametrize("q,kv,per_head", [
    (4, 4, False), (16, 16, False), (16, 2, True), (32, 4, True),
    (6, 2, False), (24, 8, False),
])
def test_qk_norm_rope_scatter(tokens, q, kv, per_head):
    args = inputs(tokens, q, kv, per_head, pad=1 if tokens == 17 else 0)
    src, before = args[0].clone(), args[7].clone()
    out = ops.qk_norm_rope_scatter(*args)
    verify(args, out, before)
    assert torch.equal(args[0], src)
    written = args[7].clone()
    assert torch.equal(ops.qk_norm_rope_scatter(*args), out)
    assert torch.equal(args[7], written)


@pytest.mark.parametrize("per_head", [False, True])
def test_graph_changes_inputs_positions_and_slots(per_head):
    args = inputs(17, 16, 2, per_head)
    qkv, qw, _, positions, _, _, slots, cache, eps, _ = args
    x = qkv[:, 0].contiguous()
    residual = x.clone()
    w = qw[:128]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        s, y = ops.residual_rmsnorm(x, residual, w, eps)
        out = ops.qk_norm_rope_scatter(*args)
    for i in range(3):
        x.mul_(-0.5)
        qkv.add_(0.01)
        positions.add_(i + 1).remainder_(32768)
        slots.add_(13).remainder_(cache.shape[1] * 16)
        before = cache.clone()
        graph.replay()
        assert torch.equal(s, x + residual)
        check(y, norm(x + residual, w, eps))
        verify(args, out, before)


def test_bad_device_indices_do_not_write_or_read_out_of_bounds():
    args = inputs(5)
    _, _, _, pos, _, _, slots, cache, *_ = args
    before = cache.clone()
    pos[0], pos[1] = -1, 32768
    slots[2], slots[3] = -1, cache.shape[1] * 16
    out = ops.qk_norm_rope_scatter(*args)
    assert out[:4].isnan().all() and out[4].isfinite().all()
    before.flatten(1, 2)[:, slots[4]] = cache.flatten(1, 2)[:, slots[4]]
    assert torch.equal(cache, before)


def test_nonfinite_and_overflow_propagation():
    x = torch.zeros((2, 128), device="cuda", dtype=torch.half)
    x[0, 0], x[1, 0] = 65504, float("nan")
    s, y = ops.residual_rmsnorm(x, x, torch.ones_like(x[0]))
    assert s[0, 0].isinf() and y[0, 0].isnan() and y[1].isnan().all()
    args = inputs(2, 16, 2, True)
    qkv, *_, slots, cache, _, _ = args
    qkv[0, 1, 3] = float("nan")
    qkv[1, 16, 7] = float("inf")
    qkv[0, 18, 9] = float("-inf")
    out = ops.qk_norm_rope_scatter(*args)
    assert out[0, 1].isnan().all() and out[0, 0].isfinite().all()
    k, v = cache.flatten(1, 2)
    assert k[slots[1], 0, 7].isnan() and v[slots[0], 0, 9].isneginf()


def test_opcheck_and_invalid_arguments():
    args = inputs(3, 4, 2, True)
    qkv, qw, kw, pos, cos, sin, slots, cache, eps, _ = args
    x = qkv[:, 0].contiguous()
    torch.library.opcheck(torch.ops.baryte.residual_rmsnorm, (x, x.clone(), qw, eps))
    torch.library.opcheck(torch.ops.baryte.qk_norm_rope_scatter, args)
    for i, bad in [
        (0, qkv.transpose(1, 2)), (0, qkv.float()), (1, qw[:-1]), (2, kw.cpu()),
        (3, pos.int()), (4, cos[:1]), (5, sin.half()), (6, slots.long()), (6, slots[1:]),
        (7, cache[:, :, :8]), (7, cache[0]), (7, cache.float()), (8, -1.0),
        (8, float("nan")), (9, False),
    ]:
        with pytest.raises((RuntimeError, ValueError)):
            ops.qk_norm_rope_scatter(*args[:i], bad, *args[i + 1 :])
    for bad in (x.float(), x[:, :-1], x.cpu(), x.T):
        with pytest.raises((RuntimeError, ValueError)):
            ops.residual_rmsnorm(x, bad, qw)
    with pytest.raises((RuntimeError, ValueError)):
        ops.residual_rmsnorm(x, x, qw, float("inf"))
