"""Exhaustive SDPA check of every visible prefix, using bounded-size query chunks.

Run with the project's python directory on PYTHONPATH. Each contiguous
reference chunk is compared with both a multi-query prefill and groups of
eight one-token decode requests sharing the same fragmented physical pages.
"""

import torch
import torch.nn.functional as F

from baryte_ops import paged_attention
from eval.parity import assert_fp16_parity


@torch.inference_mode()
def verify(heads: int, kv: int) -> None:
    length, chunk, batch = 32768, 64, 8
    g = torch.Generator(device="cuda").manual_seed(4303)
    pages = torch.randperm(length // 16, generator=g, device="cuda", dtype=torch.int32)
    table = pages.repeat(batch, 1)
    cache = torch.randn(2, length // 16, 16, kv, 128, generator=g, device="cuda", dtype=torch.half)
    k, v = cache.index_select(1, pages.long()).flatten(1, 2).float()
    keys, values = k.transpose(0, 1)[:, None], v.transpose(0, 1)[:, None]
    offsets = torch.tensor([0, chunk], device="cuda", dtype=torch.int32)
    lengths = torch.arange(1, length + 1, device="cuda", dtype=torch.int32)
    reports = {"decode": [], "prefill": []}
    torch.cuda.reset_peak_memory_stats()
    for end in range(chunk, length + 1, chunk):
        start = end - chunk
        q = torch.randn(chunk, heads, 128, generator=g, device="cuda", dtype=torch.half)
        lens = lengths[start:end]
        # Round the reference width up to limit allocator fragmentation.
        width = ((end + 2047) // 2048) * 2048
        mask = lengths[None, :width] <= lens[:, None]
        ref = F.scaled_dot_product_attention(
            q.float().view(chunk, kv, -1, 128).permute(1, 2, 0, 3),
            keys[:, :, :width],
            values[:, :, :width],
            attn_mask=mask,
        ).permute(2, 0, 1, 3).reshape_as(q)
        prefill = paged_attention(q, cache, table[:1], lens[-1:], offsets)
        decode = torch.cat([
            paged_attention(q[i : i + batch], cache, table, lens[i : i + batch])
            for i in range(0, chunk, batch)
        ])
        for name, out in (("prefill", prefill), ("decode", decode)):
            label = f"{heads}:{kv} {name} prefixes {start + 1}-{end}"
            reports[name].append(assert_fp16_parity(out, ref, label=label))
            torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=2e-3, msg=label)
    for name, stats in reports.items():
        print(
            f"{heads}:{kv} {name} lengths=1..{length} "
            f"max_abs={max(r.max_abs_err for r in stats):.6g} "
            f"max_rel_rmse={max(r.max_token_rel_rmse for r in stats):.6g} "
            f"min_cos={min(r.cosine_sim for r in stats):.9f} "
            f"peak_reserved_MiB={torch.cuda.max_memory_reserved() / 2**20:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    verify(32, 4)
    verify(16, 16)
