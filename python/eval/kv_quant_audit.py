"""Standalone Layer 1 KV quality and allocation audit on packed Qwen3-30B-A3B."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import baryte_ops as ops
from baryte_ops.quantized_kv import RECORD_BYTES
from tools.model_config import parse_model_config
from tools.repack_w4a16 import _SafetensorsSource

# Quantization is the only experimental variable. The matched window
# ablation isolates the choice of axis from the recent-token benefit.
MODES = {"fp16": ("fp16", 0), "int8": ("int8", 0), "int4": ("int4", 0),
         "kivi": ("kivi", 128), "int4_recent": ("int4", 128)}
CHUNK = 512


def interleave(gate, up):
    """Lossless block-eight repack of stacked experts. No floating-point requantization."""
    def unpack(w):
        return ops.w4a16_unpack_raw(*(t.flatten(0, 1) for t in w), 128 * 768, 2048)

    def weave(a, b):
        return torch.stack((a.view(-1, 8, a.size(1)), b.view(-1, 8, b.size(1))), 1).flatten(0, 2)

    packed = ops.w4a16_pack(*(weave(a, b) for a, b in zip(unpack(gate), unpack(up))))
    return tuple(t.unflatten(0, (128, -1)) for t in packed)


def load_weights(directory):
    cfg = parse_model_config(json.loads((directory / "config.json").read_text()))
    manifest = json.loads((directory / "baryte_quant.json").read_text())
    if (manifest["format"] != "baryte_w4a16_v1" or not manifest["has_zero_point"]
            or manifest["group_size"] != 128 or cfg.model_type != "qwen3_moe"
            or cfg.attention_bias or not cfg.norm_topk_prob or cfg.decoder_sparse_step != 1
            or (cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads,
                cfg.num_key_value_heads, cfg.head_dim, cfg.num_experts,
                cfg.num_experts_per_tok, cfg.moe_intermediate_size)
            != (48, 2048, 32, 4, 128, 128, 8, 768)):
        raise ValueError("Expected asymmetric packed Qwen3-30B-A3B with separate gate/up")
    layers = []
    # Each shard is memory mapped. Only the GPU keeps a complete checkpoint.
    with _SafetensorsSource(directory) as src:
        def load(key):
            return src.get(key).cuda()

        def linear(prefix):
            return tuple(load(prefix + "." + name) for name in ("qweight", "scales", "qzeros"))

        embed, head, norm = map(load, ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"))
        for i in range(48):
            lp = f"model.layers.{i}."
            ex = lp + "mlp.experts."
            layers.append((
                load(lp + "input_layernorm.weight"), load(lp + "post_attention_layernorm.weight"),
                load(lp + "self_attn.q_norm.weight"), load(lp + "self_attn.k_norm.weight"),
                linear(lp + "self_attn.qkv_proj"), linear(lp + "self_attn.o_proj"),
                load(lp + "mlp.gate.weight"),
                interleave(linear(ex + "gate_proj"), linear(ex + "up_proj")),
                linear(ex + "down_proj"),
            ))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print("weights", torch.cuda.memory_allocated(), "bytes, free/total", torch.cuda.mem_get_info())
    return cfg, embed, head, norm, layers


def i32(t):
    return torch.tensor(t, dtype=torch.int32, device="cuda")


def evaluate(weights, tokens, suffixes, mode):
    """Stream the full hidden states through all layers, sharing only completed prefix pages."""
    cfg, embed, head, norm, layers = weights
    fmt, window = MODES[mode]
    n = len(tokens)
    rows = len(suffixes) if suffixes else 1
    tail = len(suffixes[0]) if suffixes else 0
    if n % 16 or tail % 16 or n + tail > cfg.max_position_embeddings:
        raise ValueError("Expected page-aligned input within native context")
    tokens = tokens + [t for s in suffixes for t in s]
    hidden = embed[torch.tensor(tokens, device="cuda")]
    blocks = (n + rows * tail) // 16
    table = torch.arange(n // 16, dtype=torch.int32, device="cuda")[None]
    if fmt == "fp16":
        cache = torch.empty((2, blocks, 16, 4, 128), dtype=torch.half, device="cuda")
    else:
        records, ring = ops.allocate_quantized_kv(fmt, blocks, 4, rows, window, CHUNK)

    cos, sin = ops.build_rope_tables(n + tail, 128, cfg.rope_theta)
    pos = torch.arange(n + tail, device="cuda")
    steps = []
    for a in range(0, n, CHUNK):
        b = min(n, a + CHUNK)
        steps.append((slice(a, b), pos[a:b], pos[a:b].int(), table, i32([b]), i32([0, b-a])))
    if tail:
        private = torch.arange(n // 16, blocks, device="cuda", dtype=torch.int32).view(rows, -1)
        fork = torch.cat((table.expand(rows, -1), private), dim=1)
        slots = torch.arange(n, n + rows * tail, device="cuda", dtype=torch.int32)
        steps.append((slice(n, None), pos[n:].repeat(rows), slots, fork,
                      i32([n + tail] * rows), i32(list(range(0, rows * tail + 1, tail)))))

    eps = cfg.rms_norm_eps
    start = time.monotonic()
    for i, (ln1, ln2, qw, kw, qkv_proj, o_proj, router, gu, down) in enumerate(layers):
        for sl, positions, slots, tables, lengths, offsets in steps:
            h = hidden[sl]
            x = ops.rmsnorm(h, ln1, eps)
            qkv = ops.w4a16_linear(x, *qkv_proj, out_features=5120).view(-1, 40, 128)
            if fmt == "fp16":
                q = ops.qk_norm_rope_scatter(qkv, qw, kw, positions, cos, sin, slots, cache, eps, True)
                out = ops.paged_attention(q, cache, tables, lengths, offsets)
            else:
                if len(tables) > 1 and ring.numel():
                    ring[1:].copy_(ring[:1].expand_as(ring[1:]))
                meta = records, ring[:len(tables)], tables, lengths, window
                q = ops.quantized_scatter(qkv, qw, kw, positions, cos, sin, *meta, eps, True, offsets)
                out = ops.quantized_attention(q, *meta, offsets)
            proj = ops.w4a16_linear(out.flatten(1), *o_proj, out_features=2048)
            residual, x = ops.residual_rmsnorm(proj, h, ln2, eps)
            h.copy_(residual + ops.moe_w4a16_forward(x, router, *gu, *down, 768, True, True))
        if (i + 1) % 12 == 0:
            if not torch.isfinite(hidden).all():
                raise ArithmeticError(f"Nonfinite hidden state at layer {i}")
            print(mode, n + tail, i + 1, round(time.monotonic() - start, 2), "s")
    final = hidden[n + tail - 1::tail].contiguous() if tail else hidden[:-1]
    return ops.rmsnorm(final, norm, eps)


def score(head, ref, actual, labels):
    totals = torch.zeros(3, device="cuda", dtype=torch.float64)
    predictions = []
    targets = torch.tensor(labels, device="cuda")
    for idx in range(0, len(labels), 128):
        s = slice(idx, idx + 128)
        p = F.linear(ref[s], head).float().log_softmax(-1)
        q = F.linear(actual[s], head).float().log_softmax(-1)
        pred = q.argmax(-1)
        predictions.append(pred)
        totals[0] += F.nll_loss(q, targets[s], reduction="none").double().sum()
        totals[1] += (p.exp() * (p - q)).sum(-1).double().sum()
        totals[2] += (pred == p.argmax(-1)).sum()
    nll, kl, agreement = (totals / len(labels)).tolist()
    if not all(map(math.isfinite, (nll, kl))):
        raise ArithmeticError("Nonfinite logits")
    pred = torch.cat(predictions)
    return dict(tokens=len(labels), nll=nll, ppl=math.exp(nll), kl=kl, agreement=agreement,
                correct=int((pred == targets).sum())), pred.tolist()


def needles(tokenizer, haystack, length, seed):
    """32 independent completion queries on one shared multi-needle context."""
    cities = ("Paris Tokyo Rome London Berlin Sydney Madrid Toronto Seattle Beijing Moscow Cairo "
              "Chicago Boston Dubai Shanghai Athens Vienna Milan Seoul Lisbon Amsterdam Bangkok "
              "Dublin Denver Miami Houston Dallas Vancouver Oslo Prague Mumbai").split()
    words = ("blue gold green white gray yellow black red silver purple brown orange pink cyan ruby lime "
             "rose sand diamond iron apple book glass paper cloud spring summer winter sun light night river").split()
    rng = random.Random(seed)
    rng.shuffle(words)
    rng.shuffle(cities)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prefix = encode("<|im_start|>user\nRemember the secret passwords in this document.\n\n")
    body = length - 64
    depths, answers, tails = [], [], []
    for i, (city, word) in enumerate(zip(cities, words, strict=True)):
        at = (2 * i + 1) * body // (2 * len(cities))
        depths.append(at)
        phrase = f"The secret password for {city} is **"
        answer = encode(word)
        if len(answer) != 1 or encode(phrase + word) != encode(phrase) + answer:
            raise ValueError(f"Expected a single answer token for {word}")
        answers.append(answer[0])
        prefix.extend(haystack[len(prefix):at])
        prefix.extend(encode(f"\n\nThe secret password for {city} is {word}.\n\n"))
        question = encode(f"\n\nWhat is the secret password for {city}?<|im_end|>\n"
                          f"<|im_start|>assistant\n<think>\n\n</think>\n\n{phrase}")
        tails.append(haystack[body:body+64-len(question)] + question)
    prefix.extend(haystack[len(prefix):body])
    if len(prefix) != body or any(len(t) != 64 for t in tails):
        raise ValueError("Insufficient haystack or invalid suffix")
    return prefix, tails, answers, depths


def quality(weights, args):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rows = pq.read_table(args.wikitext, columns=["text"]).column(0).to_pylist()
    ids = tok.encode("\n".join(rows), add_special_tokens=False, verbose=False)
    head = weights[2]
    modes = list(dict.fromkeys(["fp16", *args.modes]))
    for length in args.lengths:
        if length:
            tokens, suffixes, labels, depths = needles(tok, ids[8192:], length, args.seed + length)
            for mode in modes:
                h = evaluate(weights, tokens, suffixes, mode)
                if mode == "fp16":
                    ref = h
                metrics, pred = score(head, ref, h, labels)
                print(json.dumps(dict(mode=mode, length=length, depths=depths, labels=labels,
                                      predictions=pred, **metrics)))
            continue

        # Disjoint blocks, reset context at each boundary. Pad only the
        # final partial page and never score padding or a cross-block pair.
        limit = 8192 * args.wiki_blocks if args.wiki_blocks else len(ids)
        wiki = ids[:limit]
        totals = {mode: dict(nll=0., kl=0., agreement=0.) for mode in modes}
        count = 0
        for start in range(0, len(wiki) - 1, 8192):
            tokens = wiki[start:start + 8192]
            labels = tokens[1:]
            tokens += [0] * (-len(tokens) % 16)
            count += len(labels)
            for mode in modes:
                h = evaluate(weights, tokens, [], mode)[:len(labels)]
                if mode == "fp16":
                    ref = h
                metrics, _ = score(head, ref, h, labels)
                for key in totals[mode]:
                    totals[mode][key] += metrics[key] * len(labels)
                print(json.dumps(dict(mode=mode, start=start, **metrics)))
        for mode, sums in totals.items():
            means = {k: v / count for k, v in sums.items()}
            print(json.dumps(dict(mode=mode, length=0, tokens=count,
                                  ppl=math.exp(means["nll"]), **means)))


def capacity(weights, mode, budget_mib):
    """Fill and query every physical page with all model weights resident.

    This is a bounded pool experiment. The fixed KV budget leaves unallocated
    device headroom for the allocator, CUDA context and temporary workspace.
    """
    cfg, _, _, _, layers = weights
    fmt, window = MODES[mode]
    batch = 8
    chunk = 256
    pages = (window + chunk + 30) // 16 if window else 0
    ring_bytes = 48 * batch * pages * 16 * 4 * 128 * 4
    record = 8192 if fmt == "fp16" else RECORD_BYTES[fmt]
    per_block = 48 * 4 * record + 4  # all KV heads plus physical page ID
    available = budget_mib * 2**20 - ring_bytes - batch * 4
    stride = min(available // (batch * per_block), cfg.max_position_embeddings // 16)
    if stride < 1:
        raise ValueError("Budget too small")
    blocks = stride * batch
    length = stride * 16
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if free < (budget_mib + 384) * 2**20:
        raise RuntimeError("Insufficient free device memory for pool and scratch")
    torch.cuda.reset_peak_memory_stats()
    if fmt == "fp16":
        pool = torch.empty((48, 2, blocks, 16, 4, 128), dtype=torch.half, device="cuda")
    else:
        pool = torch.empty((48, blocks, 4, record), dtype=torch.uint8, device="cuda")
        ring = torch.empty((48, batch, 2, pages, 16, 4, 128), dtype=torch.half, device="cuda")
    table = torch.randperm(blocks, dtype=torch.int32, device="cuda").view(batch, stride)
    lengths = i32([length] * batch)
    allocated = pool.nbytes + table.nbytes + lengths.nbytes + ring_bytes
    if allocated > budget_mib * 2**20 or allocated + batch * per_block <= budget_mib * 2**20:
        raise AssertionError("Unexpected page budget")
    cos, sin = ops.build_rope_tables(length, 128, cfg.rope_theta)
    # Constant V on each head makes every layer checkable after Split-K.
    # K and Q exercise real, layer-specific normalization and RoPE.
    x = torch.randn(batch * chunk, 40, 128, device="cuda", dtype=torch.half)
    x[:, -4:] = 0.5
    eps = cfg.rms_norm_eps
    outputs = []
    for start in range(0, length, chunk):
        end = min(start + chunk, length)
        size = end - start
        lengths.fill_(end)
        offsets = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * size
        pos = torch.arange(start, end, device="cuda").repeat(batch)
        slots = (table[:, start//16:end//16, None] * 16
                 + torch.arange(16, dtype=torch.int32, device="cuda")).flatten()
        for i, layer in enumerate(layers):
            qkv = x[:batch * size]
            args = qkv, layer[2], layer[3], pos, cos, sin
            if fmt == "fp16":
                q = ops.qk_norm_rope_scatter(*args, slots, pool[i], eps, True)
                if end == length:
                    outputs.append(ops.paged_attention(q[size-1::size].contiguous(), pool[i], table, lengths))
            else:
                meta = pool[i], ring[i], table, lengths, window
                q = ops.quantized_scatter(*args, *meta, eps, True, offsets)
                if end == length:
                    outputs.append(ops.quantized_attention(q[size-1::size].contiguous(), *meta))
    result = torch.stack(outputs)
    torch.testing.assert_close(result, torch.full_like(result, 0.5), rtol=2e-3, atol=1e-3)
    print(json.dumps(dict(mode=mode, rows=batch, tokens=length*batch, length=length,
                          pool_bytes=pool.nbytes, ring_bytes=ring_bytes, table_bytes=table.nbytes,
                          lengths_bytes=lengths.nbytes, total_bytes=allocated,
                          free_before=free, free_after=torch.cuda.mem_get_info()[0],
                          peak_reserved=torch.cuda.max_memory_reserved())))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--capacity-mib", type=int)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--wikitext", type=Path)
    parser.add_argument("--wiki-blocks", type=int, default=0, help="0 scores the entire test split")
    parser.add_argument("--seed", type=int, default=4401)
    parser.add_argument("--lengths", type=int, nargs="+", default=[0, 16384, 32768],
                        help="0 evaluates WikiText, other lengths evaluate retrieval")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["int4", "kivi", "int8", "int4_recent"])
    args = parser.parse_args()
    if not args.capacity_mib and not (args.tokenizer and args.wikitext):
        parser.error("Quality requires --tokenizer and --wikitext")
    if args.wiki_blocks < 0 or (args.capacity_mib is not None and args.capacity_mib <= 0):
        parser.error("Expected nonnegative block count and positive capacity budget")
    torch.manual_seed(args.seed)
    weights = load_weights(args.checkpoint)
    if args.capacity_mib:
        for mode in ("fp16", "int8", "int4", "kivi"):
            capacity(weights, mode, args.capacity_mib)
    else:
        quality(weights, args)
    print("peak reserved", torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    main()
