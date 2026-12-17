"""D3.5 fused 4-stage W4A16 MoE forward op verification, graph replay, and opcheck."""

import pytest
import torch
import torch.nn.functional as F

import baryte_ops as ops
from eval.parity import assert_w4a16_parity as assert_block_w4a16_parity

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def make_moe_weights(e, h, width, gu_asym, dn_asym, seed=3500, dyadic_router=False):
    gen = torch.Generator(device="cuda").manual_seed(
        seed + e + h + width + int(gu_asym) * 2 + int(dn_asym)
    )

    def words(*shape):
        return torch.randint(
            -(2**31), 2**31, shape, generator=gen, device="cuda", dtype=torch.int32
        )

    if dyadic_router:
        router = (
            torch.randint(-8, 9, (e, h), generator=gen, device="cuda", dtype=torch.float16)
            / 256.0
        )
    else:
        router = (torch.randn((e, h), generator=gen, device="cuda") / (h**0.5)).half()

    n_gu, g_gu = (width + 31) // 32, (h + 127) // 128
    q_gu = words(e, n_gu, g_gu * 8, 128)
    s_gu = torch.rand((e, n_gu, g_gu, 64), generator=gen, device="cuda").add_(0.25).mul_(0.01).half()
    z_gu = words(e, n_gu, g_gu, 8) if gu_asym else None

    n_dn, g_dn = (h + 63) // 64, (width + 127) // 128
    q_dn = words(e, n_dn, g_dn * 8, 128)
    s_dn = torch.rand((e, n_dn, g_dn, 64), generator=gen, device="cuda").add_(0.25).mul_(0.01).half()
    z_dn = words(e, n_dn, g_dn, 8) if dn_asym else None
    return router, (q_gu, s_gu, z_gu), (q_dn, s_dn, z_dn)


def ref_dequant_fp32_moe(x, router, gu_weights, dn_weights, width, norm_topk_prob):
    """Dequantized FP32 reference MoE with FP64->FP16 router logits."""
    t, h = x.shape
    e = router.shape[0]
    if t == 0:
        return torch.empty((0, h), device=x.device, dtype=torch.float32)
    q_gu, s_gu, z_gu = gu_weights
    q_dn, s_dn, z_dn = dn_weights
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


def four_stage_individual(x, router, gu_weights, dn_weights, width, norm_topk_prob, deterministic):
    weights, ids, counts = ops.moe_router_topk(x, router, norm_topk_prob)
    _, gather, queue, total = ops.moe_align_plan(ids, counts)
    act = ops.moe_w4a16_gate_up_swiglu(x, *gu_weights, gather, queue, total, width)
    return ops.moe_w4a16_down_scatter(
        act, *dn_weights, weights, gather, queue, total, x.shape[1], deterministic
    )


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize(
    "gu_asym,dn_asym",
    [(False, False), (True, True), (True, False), (False, True)],
)
@pytest.mark.parametrize("norm_topk_prob", [False, True])
@pytest.mark.parametrize(
    "e,h,width",
    [(64, 2048, 1024), (128, 2048, 768), (64, 141, 37), (128, 137, 133)],
)
def test_moe_forward_parity(deterministic, gu_asym, dn_asym, norm_topk_prob, e, h, width):
    router, gu_w, dn_w = make_moe_weights(e, h, width, gu_asym, dn_asym)
    for t in (0, 1, 7, 33, 129):
        gen = torch.Generator(device="cuda").manual_seed(3510 + t)
        x = torch.randn((t, h), generator=gen, device="cuda").half()
        out = ops.moe_w4a16_forward(
            x, router, *gu_w, *dn_w, width, norm_topk_prob, deterministic
        )
        assert out.shape == (t, h)
        assert out.dtype == torch.float16 and out.is_contiguous()
        if t == 0:
            continue
        ref = ref_dequant_fp32_moe(x, router, gu_w, dn_w, width, norm_topk_prob)
        assert_block_w4a16_parity(out, ref)

        if deterministic:
            out2 = ops.moe_w4a16_forward(
                x, router, *gu_w, *dn_w, width, norm_topk_prob, True
            )
            assert torch.equal(out.view(torch.int16), out2.view(torch.int16))
            indiv = four_stage_individual(x, router, gu_w, dn_w, width, norm_topk_prob, True)
            assert torch.equal(out.view(torch.int16), indiv.view(torch.int16))


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("e,h,width", [(64, 2048, 1024), (128, 2048, 768)])
def test_moe_forward_vs_phase2_w4a16_linear(deterministic, asym, e, h, width):
    """Compare fused moe_w4a16_forward directly against Phase 2 per-expert w4a16_linear loop."""
    router, gu_w, dn_w = make_moe_weights(
        e, h, width, asym, asym, seed=3520, dyadic_router=True
    )
    q_gu, s_gu, z_gu = gu_w
    q_dn, s_dn, z_dn = dn_w
    if asym:
        s_gu = s_gu * 0.5
        s_dn = s_dn * 0.5
        gu_w = (q_gu, s_gu, z_gu)
        dn_w = (q_dn, s_dn, z_dn)

    t = 17
    norm_topk_prob = e == 128
    gen = torch.Generator(device="cuda").manual_seed(3521)
    x = torch.randint(-8, 9, (t, h), generator=gen, device="cuda", dtype=torch.float16) / 4.0

    out = ops.moe_w4a16_forward(
        x, router, *gu_w, *dn_w, width, norm_topk_prob, deterministic
    )

    fp32_ref = ref_dequant_fp32_moe(x, router, gu_w, dn_w, width, norm_topk_prob)
    assert_block_w4a16_parity(out, fp32_ref)

    ref_logits = ops.linear_fp16(x, router)
    ref_weights, ref_ids = ops.ref_topk_softmax(ref_logits, 8, norm_topk_prob)
    _, ids, _ = ops.moe_router_topk(x, router, norm_topk_prob)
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
        phase2.index_add_(
            0, tok_idx, dn_out.float() * ref_weights[tok_idx, slot_idx].unsqueeze(1)
        )
    assert_block_w4a16_parity(out, phase2)


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("e", [64, 128])
def test_moe_forward_graph_replay(deterministic, asym, e):
    t, h, width = 33, 256, 133
    _, gu_w, dn_w = make_moe_weights(e, h, width, asym, asym, seed=3530)
    router = torch.eye(h, device="cuda", dtype=torch.float16).repeat_interleave(8, dim=0)[:e]
    x = torch.zeros((t, h), device="cuda", dtype=torch.float16)

    # Warmup once before capture so allocator / CUDA context are initialized.
    _ = ops.moe_w4a16_forward(x, router, *gu_w, *dn_w, width, True, deterministic)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = ops.moe_w4a16_forward(x, router, *gu_w, *dn_w, width, True, deterministic)

    for active in (1, e // 8, 3, 1):
        x.zero_()
        x[torch.arange(t), torch.arange(t) % active] = 1
        graph.replay()
        ref = ref_dequant_fp32_moe(x, router, gu_w, dn_w, width, True)
        assert_block_w4a16_parity(y, ref)
        if deterministic:
            before = y.clone()
            graph.replay()
            assert torch.equal(before.view(torch.int16), y.view(torch.int16))


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_moe_forward_nonfinite_propagation(deterministic, bad_val):
    t, e, h, width = 8, 64, 256, 128
    router, gu_w, dn_w = make_moe_weights(e, h, width, False, False, seed=3540)
    gen = torch.Generator(device="cuda").manual_seed(3541)
    x = torch.randn((t, h), generator=gen, device="cuda").half()
    x[0, 0] = bad_val
    out = ops.moe_w4a16_forward(x, router, *gu_w, *dn_w, width, True, deterministic)
    assert torch.isnan(out[0]).all()
    assert torch.isfinite(out[1:]).all()


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("gu_asym,dn_asym", [(False, False), (True, True), (True, False)])
def test_moe_forward_opcheck_and_validation(deterministic, gu_asym, dn_asym):
    t, e, h, width = 3, 64, 128, 128
    router, gu_w, dn_w = make_moe_weights(e, h, width, gu_asym, dn_asym, seed=3550)
    gen = torch.Generator(device="cuda").manual_seed(3551)
    x = torch.randn((t, h), generator=gen, device="cuda").half()
    args = (x, router, *gu_w, *dn_w, width, False, deterministic)
    torch.library.opcheck(torch.ops.baryte.moe_w4a16_forward, args)

    q_gu, s_gu, z_gu = gu_w
    q_dn, s_dn, z_dn = dn_w
    bad_cases = [
        (0, x.float()),                   # wrong dtype
        (0, x.T),                         # non-contiguous
        (0, x.cpu()),                     # CPU device
        (0, x.unsqueeze(0)),              # wrong rank
        (1, router[:32].contiguous()),    # unsupported expert count (32)
        (1, router[:, :-1].contiguous()), # hidden dim mismatch
        (2, q_gu[:, :1].contiguous()),    # wrong gate_up_qweight shape
        (3, s_gu.float()),                # wrong gate_up_scales dtype
        (5, q_dn[:, :, :1].contiguous()), # wrong down_qweight shape
        (6, s_dn.cpu()),                  # wrong down_scales device
        (8, 0),                           # invalid intermediate_size
        (8, 129),                         # intermediate_size mismatches packed weights
    ]
    if z_gu is not None:
        bad_cases.append((4, z_gu.float()))
        bad_cases.append((4, q_gu))
    else:
        bad_cases.append((4, q_gu))
    if z_dn is not None:
        bad_cases.append((7, z_dn.float()))
        bad_cases.append((7, q_dn))
    else:
        bad_cases.append((7, q_dn))

    for i, value in bad_cases:
        with pytest.raises((RuntimeError, ValueError)):
            ops.moe_w4a16_forward(*args[:i], value, *args[i + 1 :])
