"""FP16 paged MHA and GQA against independent, contiguous PyTorch SDPA."""

from itertools import accumulate

import pytest
import torch
import torch.nn.functional as F

import baryte_ops as ops
from eval.parity import assert_fp16_parity

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
MODELS = [(16, 16), (32, 4)]


def i32(data):
    return torch.tensor(data, dtype=torch.int32, device="cuda")


def inputs(model, lengths, chunks=None, *, shared=0, capacity=None, seed=43):
    heads, kv = model
    pages = [(n + 15) // 16 for n in lengths]
    stride = capacity or max(pages)
    blocks = len(lengths) * stride + 3
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randperm(blocks, generator=g, device="cuda", dtype=torch.int32)
    table = ids[: blocks - 3].reshape(len(lengths), stride).clone()
    table[1:, :shared] = table[0, :shared].clone()
    cache = torch.randn(2, blocks, 16, kv, 128, generator=g, device="cuda", dtype=torch.half)
    for i, (n, count) in enumerate(zip(lengths, pages)):
        table[i, count:] = -1
        if n % 16:
            cache[:, table[i, count - 1], n % 16 :] = torch.nan
    offsets = None if chunks is None else i32(list(accumulate(chunks, initial=0)))
    tokens = len(lengths) if chunks is None else sum(chunks)
    query = torch.randn(tokens, heads, 128, generator=g, device="cuda", dtype=torch.half)
    return query, cache, table, i32(lengths), offsets


def sdpa(args, dtype=torch.float32):
    q, cache, tables, lengths, offsets = args
    ends = offsets.tolist() if offsets is not None else list(range(len(lengths) + 1))
    outputs = []
    for i, n in enumerate(lengths.tolist()):
        a, b = ends[i : i + 2]
        if a == b:
            continue
        pages = tables[i, : (n + 15) // 16].long()
        k, v = cache.index_select(1, pages).flatten(1, 2)[:, :n]
        # Broadcast each KV head over its queries, avoiding a materialized
        # eightfold repeat of the long cache.
        kv = k.shape[1]
        query = q[a:b].view(b - a, kv, -1, 128).permute(1, 2, 0, 3)
        visible = torch.arange(n - (b - a), n, device=q.device)
        mask = torch.arange(n, device=q.device)[None, :] <= visible[:, None]
        out = F.scaled_dot_product_attention(
            query.to(dtype),
            k.transpose(0, 1)[:, None].to(dtype),
            v.transpose(0, 1)[:, None].to(dtype),
            attn_mask=mask,
        )
        outputs.append(out.permute(2, 0, 1, 3).reshape_as(q[a:b]))
    return torch.cat(outputs)


def check(actual, reference):
    # Apply the project checker per head, plus the raw elementwise bound.
    report = assert_fp16_parity(actual, reference)
    torch.testing.assert_close(actual.float(), reference.float(), atol=1e-3, rtol=2e-3)
    return report


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("length", [
    1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 257,
    511, 1024, 2049, 4095, 8192, 16385, 32767, 32768,
])
@pytest.mark.parametrize("prefill", [False, True])
def test_context_range(model, length, prefill):
    chunks = [min(length, 17)] if prefill else None
    args = inputs(model, [length], chunks, seed=length)
    out = ops.paged_attention(*args)
    check(out, sdpa(args))
    check(out, sdpa(args, torch.float16))
    assert torch.equal(out, ops.paged_attention(*args))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("chunks", [None, [1, 33, 0, 5, 129]])
def test_fragmented_shared_prefix(model, chunks):
    args = inputs(model, [33, 101, 64, 1025, 305], chunks, shared=2)
    check(ops.paged_attention(*args), sdpa(args))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("prefill", [False, True])
def test_graph_replay_changes_tables_lengths_and_offsets(model, prefill):
    def batch(lengths, chunks, seed):
        return inputs(model, lengths, chunks if prefill else None, capacity=257, seed=seed)

    args = batch([4097, 73, 15], [15, 1, 1], 3)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ops.paged_attention(*args)
    for replay in [
        batch([4097, 73, 15], [15, 1, 1], 3),
        batch([1, 19, 65], [1, 0, 16], 4),
        batch([17, 4096, 507], [3, 13, 1], 5),
    ]:
        for dst, src in zip(args, replay):
            if dst is not None:
                dst.copy_(src)
        graph.replay()
        check(out, sdpa(replay))
        assert torch.equal(out, ops.paged_attention(*replay))


@pytest.mark.parametrize("model", MODELS)
def test_scatter_to_attention_chunks(model):
    heads, kv = model
    per_head = kv != heads
    g = torch.Generator(device="cuda").manual_seed(431)
    cache = torch.full((2, 10, 16, kv, 128), torch.nan, dtype=torch.half, device="cuda")
    table = i32([[3, 8, 1, 7, 4], [9, 2, 0, 5, 6]])
    cos, sin = ops.build_rope_tables(80, 128, 1e6 if per_head else 10000.0)
    qw = torch.ones(128 if per_head else 128 * heads, dtype=torch.half, device="cuda")
    kw = torch.ones(128 if per_head else 128 * kv, dtype=torch.half, device="cuda")
    lengths = [0, 0]
    for chunks in ([15, 17], [34, 7], [16, 39], [1, 1]):
        slots, pos = [], []
        for i, count in enumerate(chunks):
            p = torch.arange(lengths[i], lengths[i] + count, device="cuda")
            slots.append(16 * table[i, p // 16] + p % 16)
            pos.append(p)
            lengths[i] += count
        x = torch.randn(sum(chunks), heads + 2 * kv, 128, generator=g, dtype=torch.half, device="cuda")
        q = ops.qk_norm_rope_scatter(
            x, qw, kw, torch.cat(pos), cos, sin, torch.cat(slots).int(), cache, 1e-6, per_head
        )
        offsets = None if chunks == [1, 1] else i32([0, chunks[0], sum(chunks)])
        args = q, cache, table, i32(lengths), offsets
        check(ops.paged_attention(*args), sdpa(args))


@pytest.mark.parametrize("model", [(1, 1), (8, 1)])
def test_extreme_logits_and_unequal_partition_masses(model):
    args = inputs(model, [2049], [3])
    q, cache, tables, *_ = args
    q.fill_(1)
    cache[0].fill_(-100)
    cache[0, tables[0, 1]] = 100
    cache[0, tables[0, -1], 0] = 100
    check(ops.paged_attention(*args), sdpa(args))


@pytest.mark.parametrize("model", [(1, 1), (8, 1)])
@pytest.mark.parametrize("split", [False, True])
def test_causal_nonfinite_and_invalid_metadata(model, split):
    args = inputs(model, [17, 15], [3, 1], capacity=20 if split else 2)
    q, cache, tables, lengths, offsets = args
    expected = ops.paged_attention(*args)
    for plane, poison in [(0, torch.nan), (0, -torch.inf), (1, torch.inf)]:
        x = cache[plane, tables[0, 1], 0]
        saved = x.clone()
        x.fill_(poison)
        out = ops.paged_attention(*args)
        assert torch.equal(out[:2], expected[:2]) and torch.equal(out[3], expected[3])
        assert not out[2].isfinite().any()
        x.copy_(saved)
    q[1, 0, 0] = torch.nan
    assert ops.paged_attention(*args)[1, 0].isnan().all()
    q[1, 0, 0] = 0
    for bad in [-1, cache.shape[1], 2**31 - 1]:
        tables[0, 1] = bad
        out = ops.paged_attention(*args)
        assert out[:2].isfinite().all() and out[2].isnan().all() and out[3].isfinite().all()
    for bad in [0, -1, 2, tables.shape[1] * 16 + 1]:
        lengths[0] = bad
        assert ops.paged_attention(*args)[:3].isnan().all()
    offsets[-1] = 999
    assert ops.paged_attention(*args).isnan().all()


@pytest.mark.parametrize("length", [2, 17, 63, 65, 513, 32768])
def test_gqa_large_opposing_values(length):
    args = inputs((32, 4), [length], [min(length, 9)])
    args[1][1].mul_(64)
    check(ops.paged_attention(*args), sdpa(args))


@pytest.mark.parametrize("model", MODELS)
def test_full_chunks_and_cached_long_suffix(model):
    args = inputs(model, [257, 32768], [257, 65])
    check(ops.paged_attention(*args), sdpa(args))


@pytest.mark.parametrize("chunks", [None, [3, 1]])
def test_opcheck_and_validation(chunks):
    args = inputs((8, 1), [67, 3], chunks)
    torch.library.opcheck(torch.ops.baryte.paged_attention, args)
    q, cache, table, lengths, _ = args
    for i, bad in [
        (0, q.float()), (0, q[:, :2].contiguous()), (0, q[..., :64].contiguous()),
        (0, q.cpu()), (1, cache.float()), (1, cache[0]), (1, cache.transpose(1, 2)),
        (2, table.long()), (2, table[:, :0]), (2, table.cpu()), (3, lengths[:1]),
        (3, lengths.long()), (4, lengths), (4, i32([0, 1, 2]).long()), (4, lengths.cpu()),
        (4, None if chunks else i32([1])),
    ]:
        with pytest.raises((RuntimeError, ValueError)):
            ops.paged_attention(*args[:i], bad, *args[i + 1 :])
