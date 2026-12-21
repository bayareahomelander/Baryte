"""Check compressed records and both attention paths at every prefix through 32K.

Run this extended sweep separately from pytest with the project's python
directory on PYTHONPATH. It reuses the small tests' affine reference.
"""

import torch
import torch.nn.functional as F

import baryte_ops as ops
from eval.parity import assert_fp16_parity
from test_quantized_kv import expected, i32, reference, sample


@torch.inference_mode()
def verify(heads: int, kv: int, fmt: str, window: int) -> None:
    length, chunk, batch = 32768, 64, 8
    g = torch.Generator(device="cuda").manual_seed(4402)
    pages = torch.randperm(length // 16, generator=g, device="cuda", dtype=torch.int32)
    table = pages.repeat(batch, 1)
    records, recent = ops.allocate_quantized_kv(fmt, len(pages), kv, batch, window, chunk)
    x, qw, kw, pos, cos, sin = inputs = sample(length, heads, kv)
    qr, k, v = reference(inputs, heads, kv)

    # Quantize in stripes to bound temporary memory. Keep the FP32 reference
    # in logical order and change each page at its first compressed query.
    original = torch.stack([k.transpose(0, 1), v.transpose(0, 1)]).contiguous()
    decoded = torch.empty_like(original)
    packed = torch.empty_like(records)
    for t in range(0, length, 256):
        packed[t // 16 : (t + 256) // 16], strip = expected(k[t:t+256], v[t:t+256], fmt)
        decoded[:, :, t:t+256] = strip.transpose(1, 2)
    del k, v, strip
    history = (original if window else decoded).float()
    keys, values = history[:, :, None]
    lengths = torch.arange(1, length + 1, dtype=torch.int32, device="cuda")
    offsets = i32([0, chunk])
    reports = {"decode": [], "prefill": []}
    torch.cuda.reset_peak_memory_stats()
    compressed = 0
    for start in range(0, length, chunk):
        end = start + chunk
        lens = lengths[start:end]
        meta = records, recent[:1], table[:1], lens[-1:], window
        q = ops.quantized_scatter(
            x[start:end], qw, kw, pos[start:end], cos, sin, *meta, 1e-6, heads != kv, offsets,
        )
        torch.testing.assert_close(q, qr[start:end], rtol=0, atol=0)
        span = slice(start // 16, end // 16)
        torch.testing.assert_close(records[pages[span].long()], packed[span], rtol=0, atol=0)
        prefill = ops.quantized_attention(q, *meta, offsets)
        if recent.numel():
            recent[1:].copy_(recent[:1].expand_as(recent[1:]))
        decode = torch.cat([
            ops.quantized_attention(q[i:i+batch], records, recent, table, lens[i:i+batch], window)
            for i in range(0, chunk, batch)
        ])

        # Round up the reference width to limit allocator fragmentation.
        width = ((end + 1023) // 1024) * 1024
        refs = []
        a = start
        while a < end:
            stop = end
            if window:
                # With W a multiple of 16 the boundary changes at visible
                # lengths 16, 32, ... . Query index a sees a + 1 tokens.
                boundary = max(0, (a + 1 - window) // 16 * 16)
                if boundary > compressed:
                    history[:, :, compressed:boundary].copy_(decoded[:, :, compressed:boundary])
                    compressed = boundary
                stop = min(end, ((a + 1) // 16 + 1) * 16 - 1)
            query = qr[a:stop].view(stop - a, kv, -1, 128).permute(1, 2, 0, 3).float()
            mask = lengths[None, :width] <= lengths[a:stop, None]
            group = 2 if heads != kv else kv
            ref = torch.cat([
                F.scaled_dot_product_attention(
                    query[j:j+group], keys[j:j+group, :, :width], values[j:j+group, :, :width],
                    attn_mask=mask,
                )
                for j in range(0, kv, group)
            ])
            refs.append(ref.permute(2, 0, 1, 3).reshape(stop - a, heads, 128))
            a = stop
        ref = torch.cat(refs)
        for name, out in (("prefill", prefill), ("decode", decode)):
            label = f"{heads}:{kv} {fmt} {name} prefixes {start + 1}-{end}"
            reports[name].append(assert_fp16_parity(out, ref, label=label))
            torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=2e-3, msg=label)
    for name, stats in reports.items():
        print(
            f"{heads}:{kv} {fmt} {name} lengths=1..{length} "
            f"max_abs={max(r.max_abs_err for r in stats):.6g} "
            f"max_rel_rmse={max(r.max_token_rel_rmse for r in stats):.6g} "
            f"min_cos={min(r.cosine_sim for r in stats):.9f} "
            f"peak_reserved_MiB={torch.cuda.max_memory_reserved() / 2**20:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    for heads, kv in ((32, 4), (16, 16)):
        for fmt, window in (("kivi", 128), ("int8", 0), ("int4", 0)):
            torch.cuda.empty_cache()
            verify(heads, kv, fmt, window)
