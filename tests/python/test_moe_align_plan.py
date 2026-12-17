"""D3.2 integer parity, including synthetic routes impossible for top-8 selection."""

import numpy as np
import pytest
import torch

import baryte_ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def check_plan(ids, experts, outputs=None):
    flat = ids.ravel()
    counts = np.bincount(flat, minlength=experts).astype(np.int32)
    if outputs is None:
        outputs = baryte_ops.moe_align_plan(
            torch.from_numpy(ids).cuda(), torch.from_numpy(counts).cuda()
        )
    assert all(x.is_cuda and x.dtype == torch.int32 and x.is_contiguous() for x in outputs)
    offsets, gather, queue, total = (x.cpu().numpy() for x in outputs)
    starts = np.concatenate(([0], counts.cumsum()))
    np.testing.assert_array_equal(offsets, starts)
    # A stable argsort is the entire permutation of distinct (token, slot)
    # assignments, even when all eight slots point to the same expert.
    np.testing.assert_array_equal(gather, np.argsort(flat, kind="stable"))

    # Enumerate the exact unpadded partition in expert order on the CPU.
    tiles = (counts + 15) // 16
    expert = np.repeat(np.arange(experts), tiles)
    ordinal = np.arange(expert.size) - (tiles.cumsum() - tiles)[expert]
    begin = starts[expert] + ordinal * 16
    length = np.minimum(16, starts[expert + 1] - begin)
    expected = np.column_stack((expert, begin, length))
    order = np.lexsort((begin, expert, -length))
    assert total.shape == () and total == len(expected)
    assert queue.shape == (min(ids.size, (ids.size + 15 * experts) // 16), 3)
    np.testing.assert_array_equal(queue[:total], expected[order])
    assert not queue[total:].any()


@pytest.mark.parametrize("experts", [64, 128])
def test_fuzz_every_token_count(experts):
    rng = np.random.default_rng(3200 + experts)
    for t in range(1, 4097):
        shape = (t, 8)
        population = rng.permutation(experts).astype(np.int32)
        mode = rng.integers(4)
        if mode == 0:  # Uniform, with replacement
            ids = rng.integers(experts, size=shape, dtype=np.int32)
        elif mode == 1:  # Zipf over a random subset, including cold experts
            active = rng.integers(1, experts + 1)
            p = np.arange(1, active + 1) ** -rng.uniform(0.7, 2.5)
            ids = rng.choice(population[:active], size=shape, p=p / p.sum())
        elif mode == 2:  # Eight distinct slots, including many tied counts
            first = rng.integers(experts, size=(t, 1))
            ids = population[(first + np.arange(8)) % experts]
        else:  # Long runs and arbitrary transitions across warp boundaries
            runs = rng.integers(1, 65)
            ids = np.repeat(rng.choice(population, size=(t * 8 + runs - 1) // runs), runs)
            ids = ids[:t * 8].reshape(shape)
        try:
            check_plan(ids, experts)
        except AssertionError as err:
            raise AssertionError(f"T={t}, E={experts}, mode={mode}") from err


@pytest.mark.parametrize("experts", [64, 128])
@pytest.mark.parametrize("tokens", [0, 1, 2, 15, 16, 17, 63, 64, 65, 4095, 4096])
def test_collapse_zipf_and_capacity_extremes(tokens, experts):
    rng = np.random.default_rng(3220 + tokens)
    shape = (tokens, 8)
    for target in (0, experts // 2, experts - 1):
        check_plan(np.full(shape, target, dtype=np.int32), experts)
    p = np.arange(1, experts + 1) ** -1.25
    check_plan(rng.choice(experts, size=shape, p=p / p.sum()).astype(np.int32), experts)
    # One row per expert first, then all remaining rows to one expert.
    ids = np.zeros(tokens * 8, dtype=np.int32)
    n = min(ids.size, experts)
    ids[:n] = np.arange(n)
    check_plan(ids.reshape(shape), experts)


@pytest.mark.parametrize("experts", [64, 128])
def test_every_tail_length_and_cross_warp_ties(experts):
    counts = np.arange(experts) % 16 + 16 * (np.arange(experts) % 3)
    ids = np.repeat(np.arange(experts, dtype=np.int32), counts)
    np.random.default_rng(3230).shuffle(ids)
    check_plan(ids.reshape(-1, 8), experts)


@pytest.mark.parametrize("experts", [64, 128])
@pytest.mark.parametrize("tokens", [1, 64, 65, 4096])
def test_router_to_planner_graph_replay(tokens, experts):
    # Exact projections with a different winning set for each feature.
    x = torch.zeros(tokens, 16, device="cuda", dtype=torch.float16)
    w = torch.eye(16, device="cuda", dtype=x.dtype).repeat_interleave(8, dim=0)[:experts]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, ids, counts = baryte_ops.moe_router_topk(x, w, True)
        outputs = baryte_ops.moe_align_plan(ids, counts)
    # Change the first winning group too, so T=1 also exercises fresh IDs.
    for groups, first in ((experts // 8, 0), (1, experts // 8 - 1), (3, 1), (experts // 8, 0)):
        features = first + torch.arange(tokens, device="cuda") % groups
        x.zero_().scatter_(1, features[:, None], 1)
        graph.replay()
        expected = (first + np.arange(tokens)[:, None] % groups) * 8 + np.arange(8)
        np.testing.assert_array_equal(ids.cpu().numpy(), expected)
        check_plan(expected, experts, outputs)


def test_invalid_device_data_and_recovery_in_same_graph():
    ids = torch.zeros((65, 8), device="cuda", dtype=torch.int32)
    counts = ids.new_zeros(64)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = baryte_ops.moe_align_plan(ids, counts)
    for bad_id, count in [(0, 520), (-1, 519), (64, 520), (1, 520), (0, -1), (0, 2**31 - 1),
                          (0, 519), (0, 520)]:
        ids[-1, -1] = bad_id
        counts[0] = count
        graph.replay()
        if bad_id == 0 and count == 520:
            check_plan(ids.cpu().numpy(), 64, outputs)
        else:
            offsets, gather, queue, total = outputs
            assert total.item() == -1
            assert not offsets.any() and not queue.any() and (gather == -1).all()


@pytest.mark.parametrize("experts", [64, 128])
@pytest.mark.parametrize("tokens", [0, 1, 65])
def test_bad_high_expert_count_and_recovery(tokens, experts):
    ids = torch.full((tokens, 8), experts - 1, device="cuda", dtype=torch.int32)
    counts = ids.new_zeros(experts)
    counts[-1] = ids.numel()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = baryte_ops.moe_align_plan(ids, counts)
    for corrupt in (False, True, False):
        # For nonempty inputs move one assignment between bins without
        # changing the sum. For T=0 even a single nonzero bin is invalid.
        counts[32] = int(corrupt)
        counts[-1] = ids.numel() - int(corrupt and tokens > 0)
        graph.replay()
        if corrupt:
            offsets, gather, queue, total = outputs
            assert total.item() == -1
            assert not offsets.any() and not queue.any() and (gather == -1).all()
        else:
            check_plan(ids.cpu().numpy(), experts, outputs)


def test_opcheck_and_validation():
    ids = torch.zeros(5, 8, device="cuda", dtype=torch.int32)
    counts = ids.new_zeros(64)
    counts[0] = ids.numel()
    torch.library.opcheck(torch.ops.baryte.moe_align_plan, (ids, counts))
    for a, b in ((ids.cpu(), counts), (ids, counts.cpu()), (ids.long(), counts),
                 (ids, counts.float()), (ids[0], counts), (ids[:, :7], counts),
                 (ids, counts[None]), (ids, counts[:63]), (ids.t().contiguous().t(), counts),
                 (ids, counts.repeat(2)[::2])):
        with pytest.raises((RuntimeError, ValueError)):
            baryte_ops.moe_align_plan(a, b)
