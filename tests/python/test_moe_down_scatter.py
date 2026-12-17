"""D3.4 parity, determinism, graph replay, and full 4-stage MoE verification."""

import pytest
import torch
import torch.nn.functional as F

import baryte_ops as ops
from eval.parity import assert_w4a16_parity as assert_block_w4a16_parity

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def make_down_inputs(t, e, h, width, asym, offset=0, seed=3400):
    gen = torch.Generator(device="cuda").manual_seed(seed + t)
    n, g = (h + 63) // 64, (width + 127) // 128

    def words(*shape):
        return torch.randint(-(2**31), 2**31, shape, generator=gen, device="cuda", dtype=torch.int32)

    # Randomize padded nibbles too; neither K nor N padding may leak into live outputs.
    q = words(e, n, g * 8, 128)
    s = torch.rand((e, n, g, 64), generator=gen, device="cuda").add_(0.25).mul_(0.01).half()
    z = words(e, n, g, 8) if asym else None
    x = torch.randn(8 * t * width + offset, generator=gen, device="cuda").half()[offset:].view(8 * t, width)
    weights = torch.rand((t, 8), generator=gen, device="cuda", dtype=torch.float32)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return x, q, s, z, weights


def make_four_stage_weights(e, h, width, asym, seed=3450, dyadic_router=False):
    gen = torch.Generator(device="cuda").manual_seed(seed + e + h + width + int(asym))

    def words(*shape):
        return torch.randint(-(2**31), 2**31, shape, generator=gen, device="cuda", dtype=torch.int32)

    if dyadic_router:
        router = (
            torch.randint(-8, 9, (e, h), generator=gen, device="cuda", dtype=torch.float16)
            / 256.0
        )
    else:
        router = (
            torch.randn((e, h), generator=gen, device="cuda") / (h**0.5)
        ).half()
    n_gu, g_gu = (width + 31) // 32, (h + 127) // 128
    q_gu = words(e, n_gu, g_gu * 8, 128)
    s_gu = torch.rand((e, n_gu, g_gu, 64), generator=gen, device="cuda").add_(0.25).mul_(0.01).half()
    z_gu = words(e, n_gu, g_gu, 8) if asym else None

    n_dn, g_dn = (h + 63) // 64, (width + 127) // 128
    q_dn = words(e, n_dn, g_dn * 8, 128)
    s_dn = torch.rand((e, n_dn, g_dn, 64), generator=gen, device="cuda").add_(0.25).mul_(0.01).half()
    z_dn = words(e, n_dn, g_dn, 8) if asym else None
    return router, (q_gu, s_gu, z_gu), (q_dn, s_dn, z_dn)


def plan(ids, e):
    counts = torch.bincount(ids.flatten(), minlength=e).int()
    return ops.moe_align_plan(ids, counts)


def assert_single_op_parity(actual, ref):
    y = actual.float()
    assert torch.isfinite(y).all() and torch.isfinite(ref).all()
    torch.testing.assert_close(y, ref, rtol=5e-3, atol=2e-3)
    err = (y - ref).square().mean(1).sqrt()
    rms = ref.square().mean(1).sqrt()
    assert (err / rms.clamp_min(1e-6)).max() <= 3e-3
    assert F.cosine_similarity(y, ref, dim=1).min() >= 0.9998


def ref_down_scatter(args, ids, hidden):
    x, q, scales, zeros, weights = args
    t = weights.shape[0]
    ref = torch.zeros((t, hidden), device=x.device, dtype=torch.float32)
    if t == 0:
        return ref
    flat = ids.flatten()
    order = flat.argsort(stable=True)
    counts = flat.bincount(minlength=len(q)).tolist()
    flat_w = weights.flatten()
    start = 0
    for expert, count in enumerate(counts):
        if not count:
            continue
        stop = start + count
        w = ops.w4a16_dequant_f16(
            q[expert],
            scales[expert],
            None if zeros is None else zeros[expert],
            hidden,
            x.shape[1],
        )
        proj = x[start:stop].float() @ w.float().T
        assigns = order[start:stop]
        tokens = assigns >> 3
        ref.index_add_(0, tokens, proj * flat_w[assigns].unsqueeze(1))
        start = stop
    return ref


def ref_phase2_naive_w4a16_moe(x, router, gu_weights, dn_weights, width, norm_topk_prob):
    """Phase 2 naive per-expert W4A16 MoE using dequantized FP16 expert weights."""
    t, h = x.shape
    e = router.shape[0]
    if t == 0:
        return torch.empty((0, h), device=x.device, dtype=torch.float32)
    q_gu, s_gu, z_gu = gu_weights
    q_dn, s_dn, z_dn = dn_weights
    # Compute router logits in FP64 before the single FP16 cast to isolate projection/reduction
    # parity from cuBLAS vs. ordered-FP32 rounding drift on large logits.
    logits = (x.double() @ router.double().T).half()
    weights, ids = ops.ref_topk_softmax(logits, 8, norm_topk_prob)
    out = torch.zeros((t, h), device=x.device, dtype=torch.float32)
    for expert in range(e):
        mask = ids == expert
        if not mask.any():
            continue
        tok_idx, slot_idx = mask.nonzero(as_tuple=True)
        w_gu = ops.w4a16_dequant_f16(
            q_gu[expert],
            s_gu[expert],
            None if z_gu is None else z_gu[expert],
            q_gu.shape[1] * 64,
            h,
        )
        proj = x[tok_idx].float() @ w_gu.float().T
        gate, up = proj.view(len(tok_idx), -1, 2, 8).unbind(2)
        act = (F.silu(gate) * up).reshape(len(tok_idx), -1)[:, :width].half()
        w_dn = ops.w4a16_dequant_f16(
            q_dn[expert],
            s_dn[expert],
            None if z_dn is None else z_dn[expert],
            h,
            width,
        )
        down = act.float() @ w_dn.float().T
        out.index_add_(0, tok_idx, down * weights[tok_idx, slot_idx].unsqueeze(1))
    return out


def check_down(args, ids, hidden, actual):
    t = args[4].shape[0]
    assert actual.shape == (t, hidden)
    assert actual.dtype == torch.float16 and actual.is_contiguous()
    if t == 0:
        return
    ref = ref_down_scatter(args, ids, hidden)
    assert_single_op_parity(actual, ref)


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("e,h,width", [(64, 2048, 1024), (128, 2048, 768), (64, 141, 37)])
def test_down_parity(deterministic, asym, e, h, width):
    for t in (0, 1, 37, 129):
        args = make_down_inputs(t, e, h, width, asym)
        gen = torch.Generator(device="cuda").manual_seed(3401)
        ids = torch.randint(e, (t, 8), device="cuda", dtype=torch.int32, generator=gen)
        if t == 1:
            ids[0] = torch.arange(e - 8, e, device="cuda")
        if t == 37:
            ids.fill_(e - 1)
        if t == 129:
            flat = torch.arange(1, 17, device="cuda", dtype=torch.int32)
            tail = flat.repeat_interleave(flat.long())
            ids.view(-1)[: len(tail)] = tail
            ids.view(-1)[len(tail) :] = e - 1
            ids = ids.flatten()[torch.randperm(t * 8, generator=gen, device="cuda")].view(t, 8)
        call = (*args, *plan(ids, e)[1:], h, deterministic)
        out = ops.moe_w4a16_down_scatter(*call)
        check_down(args, ids, h, out)
        if deterministic:
            out2 = ops.moe_w4a16_down_scatter(*call)
            assert torch.equal(out.view(torch.int16), out2.view(torch.int16))


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("width,h,offset", [(128, 29, 1), (255, 67, 0), (256, 130, 0)])
def test_zipf_prefill(deterministic, asym, width, h, offset):
    t, e = 4096, 128
    args = make_down_inputs(t, e, h, width, asym, offset)
    p = torch.arange(1, e + 1, device="cuda").float().pow(-1.25)
    gen = torch.Generator(device="cuda").manual_seed(3402)
    ids = torch.multinomial(p, 8 * t, replacement=True, generator=gen).int().view(t, 8)
    out = ops.moe_w4a16_down_scatter(*args, *plan(ids, e)[1:], h, deterministic)
    check_down(args, ids, h, out)
    if deterministic:
        out2 = ops.moe_w4a16_down_scatter(*args, *plan(ids, e)[1:], h, deterministic)
        assert torch.equal(out.view(torch.int16), out2.view(torch.int16))


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("norm_topk_prob", [False, True])
@pytest.mark.parametrize(
    "e,h,width",
    [(64, 2048, 1024), (128, 2048, 768), (64, 141, 37), (128, 137, 133)],
)
def test_four_stage_moe_parity(deterministic, asym, norm_topk_prob, e, h, width):
    router, gu_w, dn_w = make_four_stage_weights(e, h, width, asym)
    for t in (0, 1, 33):
        gen = torch.Generator(device="cuda").manual_seed(3410 + t)
        x = torch.randn((t, h), generator=gen, device="cuda").half()
        weights, ids, counts = ops.moe_router_topk(x, router, norm_topk_prob)
        _, gather, queue, total = ops.moe_align_plan(ids, counts)
        act = ops.moe_w4a16_gate_up_swiglu(x, *gu_w, gather, queue, total, width)
        out = ops.moe_w4a16_down_scatter(
            act, *dn_w, weights, gather, queue, total, h, deterministic
        )
        assert out.shape == (t, h) and out.dtype == torch.float16 and out.is_contiguous()
        if t == 0:
            continue
        ref = ref_phase2_naive_w4a16_moe(x, router, gu_w, dn_w, width, norm_topk_prob)
        assert_block_w4a16_parity(out, ref)
        if deterministic:
            out2 = ops.moe_w4a16_down_scatter(
                act, *dn_w, weights, gather, queue, total, h, deterministic
            )
            assert torch.equal(out.view(torch.int16), out2.view(torch.int16))


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("e,h,width", [(64, 2048, 1024), (128, 2048, 768)])
def test_four_stage_vs_phase2_w4a16_linear(deterministic, asym, e, h, width):
    """Compare full 4-stage pipeline directly against Phase 2 per-expert w4a16_linear loop."""
    router, gu_w, dn_w = make_four_stage_weights(
        e, h, width, asym, seed=3490, dyadic_router=True
    )
    q_gu, s_gu, z_gu = gu_w
    q_dn, s_dn, z_dn = dn_w
    if asym:
        # Keep realistic zero-centered asymmetric scales so Phase 2's extra intermediate
        # FP16 roundings (before SwiGLU and before scatter-add) stay well-conditioned.
        s_gu = s_gu * 0.5
        s_dn = s_dn * 0.5
        gu_w = (q_gu, s_gu, z_gu)
        dn_w = (q_dn, s_dn, z_dn)
    t = 17
    gen = torch.Generator(device="cuda").manual_seed(3491)
    x = torch.randint(-8, 9, (t, h), generator=gen, device="cuda", dtype=torch.float16) / 4.0

    # 4-stage zero-host-sync pipeline
    weights, ids, counts = ops.moe_router_topk(x, router, e == 128)
    _, gather, queue, total = ops.moe_align_plan(ids, counts)
    act = ops.moe_w4a16_gate_up_swiglu(x, *gu_w, gather, queue, total, width)
    out = ops.moe_w4a16_down_scatter(act, *dn_w, weights, gather, queue, total, h, deterministic)

    # Check against dequantized FP32 reference first.
    fp32_ref = ref_phase2_naive_w4a16_moe(x, router, gu_w, dn_w, width, e == 128)
    assert_block_w4a16_parity(out, fp32_ref)

    # Phase 2 naive per-expert W4A16 loop using ops.w4a16_linear
    ref_logits = ops.linear_fp16(x, router)
    ref_weights, ref_ids = ops.ref_topk_softmax(ref_logits, 8, e == 128)
    assert torch.equal(ids, ref_ids)
    phase2 = torch.zeros((t, h), device="cuda", dtype=torch.float32)
    for expert in range(e):
        mask = ref_ids == expert
        if not mask.any():
            continue
        tok_idx, slot_idx = mask.nonzero(as_tuple=True)
        gu_out = ops.w4a16_linear(
            x[tok_idx],
            q_gu[expert],
            s_gu[expert],
            None if z_gu is None else z_gu[expert],
            out_features=2 * width,
        )
        gate, up = gu_out.view(len(tok_idx), -1, 2, 8).unbind(2)
        exp_act = (F.silu(gate.float()) * up.float()).reshape(len(tok_idx), -1).half()
        dn_out = ops.w4a16_linear(
            exp_act,
            q_dn[expert],
            s_dn[expert],
            None if z_dn is None else z_dn[expert],
            out_features=h,
        )
        phase2.index_add_(0, tok_idx, dn_out.float() * ref_weights[tok_idx, slot_idx].unsqueeze(1))
    assert_block_w4a16_parity(out, phase2)


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("e", [64, 128])
def test_four_stage_graph_replay(deterministic, asym, e):
    t, h, width = 33, 256, 133
    router, gu_w, dn_w = make_four_stage_weights(e, h, width, asym, seed=3460)
    router = torch.eye(h, device="cuda", dtype=torch.float16).repeat_interleave(8, dim=0)[:e]
    x = torch.zeros((t, h), device="cuda", dtype=torch.float16)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids, counts = ops.moe_router_topk(x, router, True)
        _, gather, queue, total = ops.moe_align_plan(ids, counts)
        act = ops.moe_w4a16_gate_up_swiglu(x, *gu_w, gather, queue, total, width)
        y = ops.moe_w4a16_down_scatter(
            act, *dn_w, weights, gather, queue, total, h, deterministic
        )

    lengths = set()
    for active in (1, e // 8, 3, 1):
        x.zero_()
        x[torch.arange(t), torch.arange(t) % active] = 1
        graph.replay()
        ref = ref_phase2_naive_w4a16_moe(x, router, gu_w, dn_w, width, True)
        assert_block_w4a16_parity(y, ref)
        lengths.add(total.item())
        if deterministic:
            before = y.clone()
            graph.replay()
            assert torch.equal(before.view(torch.int16), y.view(torch.int16))
    assert len(lengths) > 1


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("asym", [False, True])
def test_invalid_plan_aborts_and_recovers(deterministic, asym):
    t, e, h, width = 5, 64, 137, 129
    args = make_down_inputs(t, e, h, width, asym, seed=3470)
    ids = torch.zeros((t, 8), device="cuda", dtype=torch.int32)
    counts = torch.bincount(ids.flatten(), minlength=e).int()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, gather, queue, total = ops.moe_align_plan(ids, counts)
        y = ops.moe_w4a16_down_scatter(*args, gather, queue, total, h, deterministic)
    for valid in (True, False, True):
        y.fill_(42)
        counts[0] = 8 * t if valid else 8 * t - 1
        graph.replay()
        if valid:
            check_down(args, ids, h, y)
        else:
            assert total.item() == -1 and (y == 42).all()


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("asym", [False, True])
def test_opcheck_and_validation(deterministic, asym):
    ids = torch.arange(24, device="cuda", dtype=torch.int32).view(3, 8)
    args = (*make_down_inputs(3, 64, 128, 128, asym), *plan(ids, 64)[1:], 128, deterministic)
    torch.library.opcheck(torch.ops.baryte.moe_w4a16_down_scatter, args)
    x, q, s, z, w, gather, queue, total, _, _ = args
    for i, value in [
        (0, x.float()),
        (0, x[:-1]),
        (1, q[:, :1]),
        (2, s.cpu()),
        (3, q),
        (4, w.half()),
        (4, w[:, :4]),
        (5, gather[:-1]),
        (6, queue.T),
        (7, total.view(1)),
        (8, 0),
        (8, 129),
    ]:
        with pytest.raises((RuntimeError, ValueError)):
            ops.moe_w4a16_down_scatter(*args[:i], value, *args[i + 1 :])


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("t", [1, 16])
def test_fp32_accumulation_survives_half_overflow(deterministic, t):
    # Each expert down-projection is 131072 (outside FP16), weighted by 0.125 -> 16384 per slot,
    # with alternating +0.125 / -0.125 cancelling cleanly in FP32 to a small finite result.
    x = torch.full((8 * t, 128), 8, dtype=torch.float16, device="cuda")
    q = torch.full((64, 128), 9, dtype=torch.uint8, device="cuda")
    s = torch.full((64, 1), 128, dtype=torch.float16, device="cuda")
    qw, sc, _ = ops.w4a16_pack(q, s)
    ids = torch.arange(8, device="cuda", dtype=torch.int32).repeat(t, 1)
    weights = torch.tensor(
        [0.125, -0.125, 0.125, -0.125, 0.125, -0.125, 0.25, -0.125],
        device="cuda",
        dtype=torch.float32,
    ).repeat(t, 1)
    args = x, qw.repeat(64, 1, 1, 1), sc.repeat(64, 1, 1, 1), None, weights
    out = ops.moe_w4a16_down_scatter(*args, *plan(ids, 64)[1:], 64, deterministic)
    check_down(args, ids, 64, out)


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("t", [1, 16])
def test_nonfinite_propagation(deterministic, t):
    # Non-finite activation on token 0 contaminates only token 0.
    args = make_down_inputs(t, 64, 128, 128, False, seed=3480)
    ids = torch.arange(8, device="cuda", dtype=torch.int32).repeat(t, 1)
    _, gather, queue, total = plan(ids, 64)
    # Row 0 belongs to expert 0, token 0 (stable sort puts token 0 first in expert 0).
    args[0][0, 0] = float("nan")
    out = ops.moe_w4a16_down_scatter(*args, gather, queue, total, 128, deterministic)
    assert torch.isnan(out[0]).all()
    if t > 1:
        assert torch.isfinite(out[1:]).all()

    # Non-finite routing weight on token 0 contaminates only token 0.
    args2 = make_down_inputs(t, 64, 128, 128, True, seed=3481)
    args2[4][0, 3] = float("nan")
    out2 = ops.moe_w4a16_down_scatter(*args2, gather, queue, total, 128, deterministic)
    assert torch.isnan(out2[0]).all()
    if t > 1:
        assert torch.isfinite(out2[1:]).all()
