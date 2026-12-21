"""Check stored bytes and attention against independent affine quantization and SDPA."""

from itertools import accumulate

import pytest
import torch
import torch.nn.functional as F

import baryte_ops as ops
from eval.parity import assert_fp16_parity

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
FORMATS = [("int8", 0), ("int4", 0), ("int4", 32), ("kivi", 0), ("kivi", 32)]
MODELS = [(16, 16), (32, 4)]


def i32(data):
    return torch.tensor(data, dtype=torch.int32, device="cuda")


def affine(x, bits, channel=False):
    """[pages, heads, tokens, channels] -> packed bytes, parameters, decoded FP16."""
    axis = -2 if channel else -1
    levels = 2**bits - 1
    lo = x.amin(axis, keepdim=True).float()
    hi = x.amax(axis, keepdim=True).float()
    # A Python scalar divisor can become a rounded FP32 reciprocal and
    # move an exact half-way result up one ULP. Round the quotient to
    # FP32 before the independent nearest-even FP16 conversion.
    step = ((hi - lo).double() / levels).float().half()
    step = torch.where(step.float() * levels + lo > 65504,
                       torch.nextafter(step, torch.zeros_like(step)), step)
    step = torch.where((step == 0) & (hi > lo), 2**-24, step).float()
    code = ((x.float() - lo) / torch.where(step > 0, step, 1)).round().clamp(0, levels)
    value = (code * step + lo).half()
    groups = code.byte().unflatten(-1, (16, 4, 2)).transpose(-1, -2).flatten(-3)
    if bits == 4:
        groups = groups[..., ::2] | (groups[..., 1::2] << 4)
    params = torch.cat([step, lo], dim=axis).half().contiguous().view(torch.uint8)
    return groups.flatten(2), params.flatten(2), value


def expected(k, v, fmt):
    n, kv, _ = k.shape

    def pages(x):
        return F.pad(x, (0, 0, 0, 0, 0, -n % 16)).view(-1, 16, kv, 128).transpose(1, 2)

    bits = 8 if fmt == "int8" else 4
    kc, kp, kd = affine(pages(k), bits, fmt == "kivi")
    vc, vp, vd = affine(pages(v), bits)
    records = torch.cat([kc, vc, kp, vp], -1)
    return records, torch.stack([kd, vd]).transpose(2, 3).flatten(1, 2)[:, :n]


def sample(n, heads, kv, seed=44, scale=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(n, heads + 2 * kv, 128, device="cuda", generator=g, dtype=torch.half)
    x[:, -kv:] *= scale
    per_head = heads != kv
    qw = torch.ones(128 if per_head else heads * 128, dtype=torch.half, device="cuda")
    kw = torch.ones(128 if per_head else kv * 128, dtype=torch.half, device="cuda")
    kw[3::128] = 5
    pos = torch.arange(n, device="cuda")
    cos, sin = ops.build_rope_tables(n, 128, 1e6 if per_head else 1e4)
    return x, qw, kw, pos, cos, sin


def reference(inputs, heads, kv):
    x, qw, kw, pos, cos, sin = inputs
    q, k, v = x.split([heads, kv, kv], dim=1)
    q, k = ops.qk_norm(q, k, qw, kw, heads, kv, 128, 1e-6, heads != kv)
    q, k = ops.rope_with_tables(q, k, pos, cos, sin)
    return q, k, v


def sdpa(q, k, v):
    kv = k.shape[1]
    query = q.view(len(q), kv, -1, 128).permute(1, 2, 0, 3)
    mask = torch.arange(len(k), device="cuda") <= torch.arange(len(k)-len(q), len(k), device="cuda")[:, None]
    out = F.scaled_dot_product_attention(
        query.float(), k.transpose(0, 1)[:, None].float(), v.transpose(0, 1)[:, None].float(),
        attn_mask=mask,
    )
    return out.permute(2, 0, 1, 3).reshape_as(q)


def check(actual, ref):
    assert_fp16_parity(actual, ref)
    torch.testing.assert_close(actual.float(), ref.float(), atol=1e-3, rtol=2e-3)


def check_chunks(out, q, original, decoded, fmt, window, start, end):
    # Split SDPA at each change in the quantized prefix. A single causal
    # mask on the final compressed cache would leak future Key extrema.
    while start < end:
        stop = min(end, (start // 16 + 1) * 16 - 1)
        if stop == start:
            stop = min(end, start + 16)
        cold = max(0, (start + 1 - window) // 16 * 16)
        if not window and fmt != "kivi":
            cold = stop
        k, v = torch.cat([decoded[:, :cold], original[:, cold:stop]], dim=1)
        check(out[:stop-start], sdpa(q[start:stop], k, v))
        out = out[stop-start:]
        start = stop


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("fmt,window", FORMATS)
@pytest.mark.parametrize("scale", [1, 64])
def test_packed_bytes_transitions_and_causal_chunks(fmt, window, model, scale):
    heads, kv = model
    chunks = [1, 14, 1, 1, 15, 15, 1, 17, 61, 33, 1, 96]
    n = sum(chunks)
    args = sample(n, heads, kv, scale=scale)
    q, k, v = reference(args, heads, kv)
    packed, decoded = expected(k, v, fmt)
    original = torch.stack((k, v))
    blocks = n // 16 + 3
    table = ((torch.arange(n // 16, device="cuda", dtype=torch.int32) * 7 + 3) % blocks)[None]
    cache = ops.allocate_quantized_kv(fmt, blocks, kv, 1, window, max(chunks))
    cache[0].fill_(213)
    cache[1].fill_(torch.nan)
    start = 0
    for size in chunks:
        end = start + size
        x, qw, kw, pos, cos, sin = args
        offsets = i32([0, size]) if size > 1 else None
        meta = *cache, table, i32([end]), window
        query = ops.quantized_scatter(x[start:end], qw, kw, pos[start:end], cos, sin,
                                      *meta, 1e-6, heads != kv, offsets)
        assert torch.equal(query, q[start:end])
        out = ops.quantized_attention(query, *meta, offsets)
        check_chunks(out, q, original, decoded, fmt, window, start, end)
        assert torch.equal(out, ops.quantized_attention(query, *meta, offsets))
        start = end
    torch.testing.assert_close(cache[0][table[0]], packed, rtol=0, atol=0)
    unused = torch.ones(blocks, device="cuda", dtype=torch.bool)
    unused[table] = False
    assert (cache[0][unused] == 213).all()


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("fmt,window", [("int8", 0), ("int4", 0), ("kivi", 128)])
def test_long_fragmented_decode(model, fmt, window):
    heads, kv = model
    n = 32768
    args = sample(n, heads, kv)
    table = (torch.arange(n // 16, device="cuda", dtype=torch.int32) * 151 % (n // 16))[None]
    cache = ops.allocate_quantized_kv(fmt, n // 16, kv, 1, window, 512)
    x, qw, kw, pos, cos, sin = args
    for end in range(512, n + 1, 512):
        s = slice(end - 512, end)
        meta = *cache, table, i32([end]), window
        query = ops.quantized_scatter(x[s], qw, kw, pos[s], cos, sin,
                                      *meta, 1e-6, heads != kv, i32([0, 512]))
    out = ops.quantized_attention(query[-1:], *meta)
    q, k, v = reference(args, heads, kv)
    # Bound peak VRAM by decoding the independent reference in stripes.
    for start in range(0, n - window, 1024):
        s = slice(start, min(n - window, start + 1024))
        _, decoded = expected(k[s], v[s], fmt)
        k[s], v[s] = decoded
    check(out, sdpa(q[-1:], k, v))


@pytest.mark.parametrize("fmt,window", FORMATS)
@pytest.mark.parametrize("group", [1, 8])
def test_graph_replay_and_shared_pages(fmt, window, group):
    """Append variable suffixes to pre-existing shared prefix on each replay."""
    heads, kv = 2 * group, 2
    x, qw, kw, pos, cos, sin = sample(131, heads, kv)
    records, recent = ops.allocate_quantized_kv(fmt, 24, kv, 3, window, 64)
    prefix = i32([[2, 13, 4, 9, -1, -1, -1, -1]])
    ops.quantized_scatter(x[:64], qw, kw, pos[:64], cos, sin, records, recent[:1], prefix,
                          i32([64]), window, 1e-6, group == 8, i32([0, 64]))
    source = records[prefix[0, :4]].clone()
    base = recent[0].clone()
    tables = prefix.repeat(3, 1)
    lengths, offsets = i32([70, 70, 70]), i32([0, 6, 12, 18])
    positions = pos[64:82].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        args = records, recent, tables, lengths, window
        q = ops.quantized_scatter(x[64:82], qw, kw, positions, cos, sin,
                                  *args, 1e-6, group == 8, offsets)
        out = ops.quantized_attention(q, *args, offsets)
    for chunks in ([1, 16, 1], [0, 1, 17], [7, 6, 5], [18, 0, 0]):
        recent.copy_(base[None].expand_as(recent))
        ids = i32([[1, 11], [15, 6], [16, 0]])
        tables[:, 4:6] = ids.roll(chunks[0] % 3, dims=0)
        lengths.copy_(i32(chunks) + 64)
        bounds = list(accumulate(chunks, initial=0))
        offsets.copy_(i32(bounds))
        positions.copy_(torch.cat([pos[64:64+n] for n in chunks]))
        graph.replay()
        for a, b in zip(bounds, bounds[1:]):
            if a == b:
                continue
            inp = (torch.cat([x[:64], x[64+a:64+b]]), qw, kw, pos[:64+b-a], cos, sin)
            qr, k, v = reference(inp, heads, kv)
            _, decoded = expected(k, v, fmt)
            assert torch.equal(q[a:b], qr[64:])
            check_chunks(out[a:b], qr, torch.stack((k, v)), decoded, fmt, window, 64, len(k))
        assert torch.equal(source, records[prefix[0, :4]])


@pytest.mark.parametrize("fmt,window", FORMATS)
def test_no_future_leak_and_nonfinite(fmt, window):
    # Change all future extrema on a completed page. Earlier queries must
    # see the original FP16 partial page (or independent per-token codes).
    args = sample(96, 8, 1)
    cache = ops.allocate_quantized_kv(fmt, 6, 1, 1, window, 96)
    meta = *cache, i32([[4, 3, 0, 1, 5, 2]]), i32([96]), window
    cu = i32([0, 96])

    def run():
        q = ops.quantized_scatter(*args, *meta, 1e-6, True, cu)
        return ops.quantized_attention(q, *meta, cu)

    before = run()
    args[0][13:16, -2:] *= -32
    after = run()
    assert torch.equal(before[:13], after[:13])
    assert torch.isfinite(after).all() and not torch.equal(before[16:], after[16:])
    args[0][13, -1, 4] = torch.inf
    poisoned = run()
    assert torch.isfinite(poisoned[:13]).all()
    assert not torch.isfinite(poisoned[-1]).all()
    args[0][13, -1, 4] = 1
    args[0][14, -2, 3] = torch.nan
    assert torch.isnan(run()[-1]).all()


def test_kivi_halfway_step():
    # The 32K sweep found this post-RoPE range. Its exact /15 lies between
    # FP16 steps. The lower one has the even significand. One code flips
    # if the step rounds up, despite identical FP16 Keys.
    args = sample(16, 8, 1)
    x, qw, kw, pos, cos, sin = args
    pos.zero_()
    x[:, 8].zero_()
    # Set equal-norm signed permutations so normalization is exact.
    x[:, 8, 1] = 8
    x[0, 8, 0] = -8
    kw[0] = 1.3310546875 / 8
    # Use the RoPE pair to supply the positive endpoint from channel 64.
    x[1:, 8, 64] = -8
    kw[64] = 0.028045654296875 / 8
    pos[1:] = 1
    cos[1, 0], sin[1, 0] = 0, 1
    records, recent = ops.allocate_quantized_kv("kivi", 1, 1, 1, 0, 16)
    ops.quantized_scatter(x, qw, kw, pos, cos, sin, records, recent, i32([[0]]),
                          i32([16]), 0, 0., True, i32([0, 16]))
    keys = recent[0, 0, 0]
    assert keys[:, 0, 0].tolist() == [-1.3310546875] + [0.028045654296875] * 15
    assert records[0, 0, 2048:2050].view(torch.half).item() == 0.090576171875
    packed, _ = expected(keys, x[:, 9:], "kivi")
    assert torch.equal(records, packed)


@pytest.mark.parametrize("fmt,window", FORMATS)
def test_affine_extremes(fmt, window):
    args = sample(64, 1, 1)
    x = args[0]
    x[:, 0].zero_()
    x[:, 2].fill_(0.25)
    x[0, 2, :2] = torch.tensor([65504., -65504.])
    x[1, 2, 1] = 0
    x[1, 2, 2] = 2**-24
    x[2, 2].zero_()
    x[2, 2, 0] = 2**-24
    cache = ops.allocate_quantized_kv(fmt, 4, 1, 1, window, 64)
    meta = *cache, i32([[0, 1, 2, 3]]), i32([64]), window
    q = ops.quantized_scatter(*args, *meta, 1e-6, False, i32([0, 64]))
    packed, decoded = expected(*reference(args, 1, 1)[1:], fmt)
    assert torch.equal(cache[0], packed)
    out = ops.quantized_attention(q[-1:], *meta)
    check(out, decoded[1].float().mean(0, keepdim=True))


@pytest.mark.parametrize("fmt,window", FORMATS)
def test_invalid_metadata_and_shapes(fmt, window):
    args = sample(33, 8, 1)
    records, recent = ops.allocate_quantized_kv(fmt, 3, 1, 1, window, 33)
    table, lengths, offsets = i32([[0, 1, 2]]), i32([33]), i32([0, 33])
    meta = records, recent, table, lengths, window

    def scatter():
        return ops.quantized_scatter(*args, *meta, 1e-6, True, offsets)

    q = scatter()
    table[0, 1] = -1
    saved = records[1].clone()
    assert torch.isnan(scatter()[16:32]).all() and torch.equal(saved, records[1])
    assert torch.isnan(ops.quantized_attention(q, *meta, offsets)[16:]).all()
    table[0, 1] = 1
    args[3][5] = -1
    poisoned = scatter()
    assert torch.isnan(poisoned[5]).all()
    out = ops.quantized_attention(poisoned, *meta, offsets)
    assert torch.isfinite(out[:5]).all() and torch.isnan(out[5:]).all()
    args[3][5] = 5
    lengths.fill_(49)
    assert torch.isnan(scatter()).all()
    lengths.fill_(33)
    offsets[0] = 1
    assert torch.isnan(ops.quantized_attention(q, *meta, offsets)).all()
    offsets[0] = 0
    with pytest.raises((RuntimeError, ValueError)):
        ops.quantized_attention(q, records[..., :-1], recent, table, lengths, window, offsets)
    with pytest.raises((RuntimeError, ValueError)):
        ops.quantized_attention(q, records, recent, table, lengths, -16, offsets)
    with pytest.raises((RuntimeError, ValueError)):
        ops.quantized_attention(q, records, recent, table.long(), lengths, window, offsets)
    if fmt == "kivi" and not window:
        tiny = recent[:, :, :window//16+1].contiguous()
        small = records, tiny, table, lengths, window
        assert torch.isnan(ops.quantized_scatter(*args, *small, 1e-6, True, offsets)).all()


@pytest.mark.parametrize("fmt,window", FORMATS)
def test_opcheck(fmt, window):
    args = sample(17, 8, 1)
    cache = ops.allocate_quantized_kv(fmt, 2, 1, 1, window, 17)
    meta = *cache, i32([[1, 0]]), i32([17]), window
    cu = i32([0, 17])
    inputs = *args, *meta, 1e-6, True, cu
    q = ops.quantized_scatter(*inputs)
    torch.library.opcheck(torch.ops.baryte.quantized_scatter.default, inputs)
    torch.library.opcheck(torch.ops.baryte.quantized_attention.default, (q, *meta, cu))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("fmt,window", FORMATS)
def test_independent_scatter_oracle(model, fmt, window):
    # Powers of two make the RMS reduction and NeoX products exact before
    # the final rounding. Compare every byte without using other CUDA ops
    # from this library as the reference.
    heads, kv = model
    n = 64
    x, qw, kw, positions, _, _ = sample(n, heads, kv)
    positions = positions.flip(0)
    phase = torch.arange(n, device="cuda", dtype=torch.float64)[:, None] * (
        10000. ** (-torch.arange(64, device="cuda", dtype=torch.float64) / 64)
    )
    cos, sin = phase.cos().float(), phase.sin().float()
    x[:, :heads+kv].masked_fill_(x[:, :heads+kv] == 0, 1)
    x[:, :heads].sign_().mul_(2)
    x[:, heads:heads+kv].sign_().mul_(0.5)
    kw[3::128] = 8
    qw[::3] = 0.5

    def transform(t, weight):
        u = t.float().view(-1, len(weight))
        z = (u * torch.rsqrt(u.square().mean(-1, keepdim=True)) * weight).half().view_as(t)
        a, b = z.float().chunk(2, -1)
        c, s = cos[positions, None], sin[positions, None]
        return torch.cat((a*c - b*s, b*c + a*s), dim=-1).half()

    q, k, v = x.split((heads, kv, kv), 1)
    qr, kr = transform(q, qw), transform(k, kw)
    packed, decoded = expected(kr, v, fmt)
    records, recent = ops.allocate_quantized_kv(fmt, 4, kv, 1, window, n)
    table = i32([[3, 1, 0, 2]])
    meta = records, recent, table, i32([n]), window
    offsets = i32([0, n])
    query = ops.quantized_scatter(x, qw, kw, positions, cos, sin, *meta, 0., heads != kv, offsets)
    assert torch.equal(query, qr)
    assert torch.equal(records[table[0]], packed)
    if recent.numel():
        assert torch.equal(recent[0, :, :4].flatten(1, 2), torch.stack((kr, v)))
    out = ops.quantized_attention(query, *meta, offsets)
    check_chunks(out, qr, torch.stack((kr, v)), decoded, fmt, window, 0, n)
