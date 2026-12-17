"""Python & SM75-safe Triton MoE baseline benchmark suite and routing sampler (D3.5)."""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.metadata
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(_REPO_ROOT), str(_REPO_ROOT / "python")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from benchmarks.micro.roofline import (  # noqa: E402
    RTX_2080_TI_SPEC,
    RTX_4050_LAPTOP_SPEC,
    RooflineSpec,
    evaluate_roofline,
)
from eval.parity import assert_w4a16_parity, compute_parity  # noqa: E402
from tools.repack_w4a16 import (  # noqa: E402
    W4A16_GROUP_SIZE,
    deinterleave_gate_up,
    interleave_gate_up,
)

TOP_K = 8
L2_FLUSH_BYTES = 64 * 1024 * 1024

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "olmoe": {
        "model": "olmoe",
        "experts": 64,
        "hidden": 2048,
        "intermediate": 1024,
        "asym": False,
        "norm_topk_prob": False,
        "audit_file": "olmoe_1b_7b_audit.json",
        "real_regimes": [
            ("real_L12_med", 12, [1, 4, 8, 16, 32, 64, 128, 256]),
            ("real_L6_max", 6, [1, 4, 8, 16, 32, 64, 128, 256]),
            ("real_L3_min", 3, [16, 32, 64, 128, 256]),
        ],
    },
    "qwen3": {
        "model": "qwen3",
        "experts": 128,
        "hidden": 2048,
        "intermediate": 768,
        "asym": True,
        "norm_topk_prob": True,
        "audit_file": "qwen3_30b_a3b_audit.json",
        "real_regimes": [
            ("real_L36_med", 36, [1, 4, 8, 16, 32, 64, 128, 256]),
            ("real_L30_max", 30, [1, 4, 8, 16, 32, 64, 128, 256]),
            ("real_L0_min", 0, [16, 32, 64, 128, 256]),
        ],
    },
}

ZIPF_BATCH_SIZES = [1, 8, 16, 32, 64, 128, 256]
ZIPF_REGIMES: list[tuple[str, float | None]] = [
    ("zipf_s0.0", 0.0),
    ("zipf_s0.5", 0.5),
    ("zipf_s1.0", 1.0),
    ("zipf_s1.5", 1.5),
    ("zipf_s2.0", 2.0),
    ("collapse", None),
]

ALL_METHODS = (
    "baryte_ops_atomic",
    "baryte_ops_det",
    "baryte_ops_graph_atomic",
    "baryte_ops_graph_det",
    "phase2_py_w4a16",
    "padded_bmm_fp16",
    "pytorch_eager_fp16",
    "triton_w4a16_moe",
)

# Lazy Triton probe & compiled kernel cache
try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    _TRITON_IMPORT_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover - platform dependent
    triton = None  # type: ignore
    tl = None  # type: ignore
    _TRITON_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"


def _get_baryte_ops():
    import baryte_ops

    return baryte_ops


# ---------------------------------------------------------------------------
# Routing sampler, exact router construction, and roofline cost formulas
# ---------------------------------------------------------------------------


def load_audit_expert_counts(audit_path: Path, layer_idx: int) -> list[int]:
    """Loads `layers[layer_idx].routing.all.expert_counts` from a real-model audit JSON."""
    payload = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    layers = payload.get("layers")
    if not isinstance(layers, list):
        raise ValueError(f"Audit JSON missing 'layers' list: {audit_path}")
    target_layer = None
    for entry in layers:
        if isinstance(entry, dict) and entry.get("layer") == layer_idx:
            target_layer = entry
            break
    if target_layer is None:
        raise ValueError(f"Layer {layer_idx} not found in audit JSON: {audit_path}")

    counts = (
        target_layer.get("routing", {}).get("all", {}).get("expert_counts")
    )
    if not isinstance(counts, list) or not counts:
        raise ValueError(
            f"Missing routing.all.expert_counts for layer {layer_idx} in {audit_path}"
        )
    out = [int(c) for c in counts]
    if any(c < 0 for c in out):
        raise ValueError(f"Negative expert count in layer {layer_idx} of {audit_path}")
    if sum(1 for c in out if c > 0) < TOP_K:
        raise ValueError(
            f"Layer {layer_idx} in {audit_path} has fewer than {TOP_K} positive-count experts"
        )
    return out


def zipf_weights(num_experts: int, skew: float) -> list[float]:
    """Returns unnormalized Zipf weights `(e + 1)^(-skew)` for `e in 0..E-1`."""
    if num_experts < TOP_K:
        raise ValueError(f"num_experts must be >= {TOP_K}, got {num_experts}")
    if not math.isfinite(skew) or skew < 0.0:
        raise ValueError(f"Zipf skew must be finite and >= 0, got {skew}")
    return [math.pow(float(e + 1), -skew) for e in range(num_experts)]


_MASK64 = 0xFFFFFFFFFFFFFFFF
_INV_2_53 = 1.0 / 9007199254740992.0


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def sample_topk_without_replacement(
    weights: Sequence[float],
    num_tokens: int,
    *,
    top_k: int = TOP_K,
    seed: int = 3500,
) -> torch.Tensor:
    """Deterministic weighted top-k sampling without replacement via SplitMix64 keys `-ln(u) / p_e`.

    Matches `baryte::bench::sample_weighted_topk_without_replacement` bit-for-bit across C++ and Python.
    """
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    num_experts = len(weights)
    if num_experts < top_k:
        raise ValueError(f"Need at least {top_k} experts, got {num_experts}")

    w_list = [float(v) for v in weights]
    if any((not math.isfinite(v) or v < 0.0) for v in w_list):
        raise ValueError("Routing weights must be finite and non-negative")
    positive = sum(1 for v in w_list if v > 0.0)
    if positive < top_k:
        raise ValueError(f"Need at least {top_k} positive weights, got {positive}")
    if num_tokens == 0:
        return torch.empty((0, top_k), dtype=torch.int32)

    total_w = sum(w_list)
    probs = [v / total_w for v in w_list]
    seed_u64 = int(seed) & _MASK64
    rows: list[list[int]] = []
    for t in range(num_tokens):
        t_mix = seed_u64 ^ ((t * 0x9E3779B97F4A7C15) & _MASK64)
        scored: list[tuple[float, int]] = []
        for e, p_e in enumerate(probs):
            if p_e > 0.0:
                z = _splitmix64(t_mix ^ ((e * 0xD1B54A32D192ED03) & _MASK64))
                u = ((z >> 11) + 0.5) * _INV_2_53
                key = -math.log(u) / p_e
            else:
                key = float("inf")
            scored.append((key, e))
        scored.sort(key=lambda item: (item[0], item[1]))
        rows.append([e for _, e in scored[:top_k]])
    return torch.tensor(rows, dtype=torch.int32)


def make_collapse_targets(num_tokens: int, *, top_k: int = TOP_K) -> torch.Tensor:
    """All tokens route identically to experts `0..top_k-1` (`active=8, tallest=num_tokens`)."""
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
    if num_tokens == 0:
        return torch.empty((0, top_k), dtype=torch.int32)
    return (
        torch.arange(top_k, dtype=torch.int32)
        .unsqueeze(0)
        .expand(num_tokens, top_k)
        .contiguous()
    )


def compute_routing_stats(target_ids: torch.Tensor, num_experts: int) -> dict[str, Any]:
    """Computes `active_experts`, `tallest_bucket`, `mean_bucket`, `live_tiles`, and `pad_waste_ratio`."""
    flat = target_ids.reshape(-1).to(torch.int64)
    counts = torch.bincount(flat, minlength=num_experts)
    total_assigns = int(flat.numel())
    active_experts = int((counts > 0).sum().item())
    tallest_bucket = int(counts.max().item()) if total_assigns > 0 else 0
    mean_bucket = float(total_assigns) / float(num_experts)
    live_tiles = int(((counts + 15) // 16).sum().item())
    pad_waste_ratio = (
        float(num_experts * tallest_bucket) / float(total_assigns)
        if total_assigns > 0
        else 1.0
    )
    return {
        "active_experts": active_experts,
        "tallest_bucket": tallest_bucket,
        "mean_bucket": mean_bucket,
        "live_tiles": live_tiles,
        "pad_waste_ratio": pad_waste_ratio,
    }


def build_exact_router_inputs(
    target_ids: torch.Tensor,
    num_experts: int,
    hidden: int,
    *,
    seed: int = 3501,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Constructs order-independent, non-zero-compressed FP16 `(x, router_weight)`.

    Guarantees `moe_router_topk`, `F.linear`, and FP64 reference produce identical
    `topk_ids == target_ids` without GPU framebuffer zero-compression artifacts.
    """
    if target_ids.dim() != 2 or target_ids.shape[1] != TOP_K:
        raise ValueError(f"Expected target_ids [T, {TOP_K}], got {tuple(target_ids.shape)}")
    if hidden < num_experts:
        raise ValueError(f"hidden ({hidden}) must be >= num_experts ({num_experts})")

    num_tokens = target_ids.shape[0]
    if num_tokens > 0:
        # Ensure without-replacement distinctness per token.
        sorted_ids = torch.sort(target_ids.to(torch.int64), dim=1).values
        if (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any().item():
            raise ValueError("target_ids must contain distinct experts per token")
        if (sorted_ids < 0).any().item() or (sorted_ids >= num_experts).any().item():
            raise ValueError("target_ids out of range [0, num_experts)")

    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    # W[e, e] = 1.0 and off-diagonal +/- (1 / 2048) keep top-8 logits in [0.625, 1.5]
    # with zero all-zero cache lines and <= 2^-10 FP16 ULP perturbation.
    signs = torch.randint(0, 2, (num_experts, hidden), generator=gen, device=dev, dtype=torch.int32) * 2 - 1
    router_weight = signs.to(torch.float16) / 2048.0
    diag_idx = torch.arange(num_experts, device=dev)
    router_weight[diag_idx, diag_idx] = 1.0

    x = torch.zeros((num_tokens, hidden), device=dev, dtype=torch.float16)
    if num_tokens > 0:
        ids_dev = target_ids.to(device=dev, dtype=torch.int64)
        tok_range = torch.arange(num_tokens, device=dev)
        for rank in range(TOP_K):
            x[tok_range, ids_dev[:, rank]] = 1.5 - 0.125 * float(rank)
        if hidden > num_experts:
            tail_lut = torch.tensor(
                [-0.5, -0.375, -0.25, -0.125, 0.125, 0.25, 0.375, 0.5],
                device=dev,
                dtype=torch.float16,
            )
            tail_idx = torch.randint(
                0,
                8,
                (num_tokens, hidden - num_experts),
                generator=gen,
                device=dev,
                dtype=torch.int64,
            )
            x[:, num_experts:] = tail_lut[tail_idx]
    return x.contiguous(), router_weight.contiguous()


def compulsory_bytes_moved(
    tokens: int,
    experts: int,
    hidden: int,
    intermediate: int,
    active_experts: int,
    asym: bool,
) -> int:
    """Computes compulsory MoE payload bytes (identical to C++ `bench_moe_crossover.cu`)."""
    weight_num = 133 if asym else 132
    return (
        4 * tokens * hidden
        + 2 * experts * hidden
        + (active_experts * 3 * hidden * intermediate * weight_num) // 256
    )


def useful_flops(
    tokens: int,
    experts: int,
    hidden: int,
    intermediate: int,
) -> float:
    """Computes useful MoE FLOPs (identical to C++ `bench_moe_crossover.cu`)."""
    return 2.0 * float(tokens) * float(experts) * float(hidden) + 48.0 * float(tokens) * float(
        hidden
    ) * float(intermediate)


# ---------------------------------------------------------------------------
# L2 Cache Flusher, Read-Control Calibration, and Timing Helpers
# ---------------------------------------------------------------------------


def compute_percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Linearly interpolated percentile matching `baryte::bench::compute_percentile`."""
    if not sorted_values:
        raise ValueError("compute_percentile requires non-empty values")
    if not (0.0 <= quantile <= 1.0):
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = quantile * float(len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - float(lo)
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


class L2CacheFlusher:
    """64 MiB clean read-only reduction buffer to evict L2 cache lines between timed iterations."""

    def __init__(self, device: torch.device | str = "cuda", num_bytes: int = L2_FLUSH_BYTES) -> None:
        dev = torch.device(device)
        n_floats = max(1, (num_bytes + 3) // 4)
        self.num_bytes = n_floats * 4
        # Pseudo-random non-constant floats in [1.0, 2.0) to avoid framebuffer compression.
        raw = torch.arange(n_floats, device=dev, dtype=torch.int32)
        bits = ((raw * 1664525 + 1013904223) & 0x007FFFFF) | 0x3F800000
        self.buffer = bits.view(torch.float32).contiguous()
        self.sink = torch.empty((1,), device=dev, dtype=torch.float32)

    def flush(self) -> None:
        torch.sum(self.buffer, dim=0, keepdim=True, out=self.sink)


def time_cuda_fn(
    fn: Callable[[], Any],
    flusher: L2CacheFlusher,
    *,
    warmup: int,
    iters: int,
) -> dict[str, float]:
    """Times `fn()` using CUDA events with per-iteration L2 cache flushing."""
    for _ in range(warmup):
        flusher.flush()
        fn()
    torch.cuda.synchronize()

    start_evt = torch.cuda.Event(enable_timing=True)
    stop_evt = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        flusher.flush()
        start_evt.record()
        fn()
        stop_evt.record()
        stop_evt.synchronize()
        samples.append(float(start_evt.elapsed_time(stop_evt)))

    samples.sort()
    return {
        "min_ms": float(samples[0]),
        "median_ms": compute_percentile(samples, 0.5),
        "mean_ms": float(sum(samples) / len(samples)),
        "p95_ms": compute_percentile(samples, 0.95),
        "max_ms": float(samples[-1]),
    }


def measure_read_control(
    label: str,
    flusher: L2CacheFlusher,
    *,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    """Measures clean 64 MiB read-only streaming DRAM bandwidth for thermal-drift calibration."""
    for _ in range(warmup):
        flusher.flush()
    torch.cuda.synchronize()

    start_evt = torch.cuda.Event(enable_timing=True)
    stop_evt = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        start_evt.record()
        flusher.flush()
        stop_evt.record()
        stop_evt.synchronize()
        samples.append(float(start_evt.elapsed_time(stop_evt)))

    samples.sort()
    median_ms = compute_percentile(samples, 0.5)
    p95_ms = compute_percentile(samples, 0.95)
    bw_gbps = (float(flusher.num_bytes) / (median_ms / 1000.0)) / 1e9
    return {
        "label": label,
        "bytes": int(flusher.num_bytes),
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "achieved_bw_gbps": bw_gbps,
    }


# ---------------------------------------------------------------------------
# Triton W4A16 Weight Packing & SM75-safe Grouped W4A16 MoE Kernel
# ---------------------------------------------------------------------------


def pack_triton_w4a16_weight(
    q_nk: torch.Tensor,
    scales_ng: torch.Tensor,
    zeros_ng: torch.Tensor | None,
    *,
    group_size: int = W4A16_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Packs `[N, K]` INT4 weights into `[K // 8, N]` int32 + `[K // G, N]` scales/zeros."""
    if q_nk.dim() != 2 or scales_ng.dim() != 2:
        raise ValueError("pack_triton_w4a16_weight expects 2D q_nk and scales_ng")
    n, k = q_nk.shape
    if k % group_size != 0 or k % 8 != 0:
        raise ValueError(f"K ({k}) must be divisible by group_size ({group_size}) and 8")
    num_groups = k // group_size
    if scales_ng.shape != (n, num_groups):
        raise ValueError(
            f"scales_ng shape {tuple(scales_ng.shape)} != ({n}, {num_groups})"
        )
    if zeros_ng is not None and zeros_ng.shape != (n, num_groups):
        raise ValueError(
            f"zeros_ng shape {tuple(zeros_ng.shape)} != ({n}, {num_groups})"
        )

    q_kn = q_nk.T.contiguous().view(k // 8, 8, n).to(torch.int32)
    shifts = (torch.arange(8, device=q_nk.device, dtype=torch.int32) * 4).view(1, 8, 1)
    q_packed = ((q_kn & 0xF) << shifts).sum(dim=1, dtype=torch.int32).contiguous()
    s_gn = scales_ng.T.to(torch.float16).contiguous()
    z_gn = None if zeros_ng is None else zeros_ng.T.to(torch.uint8).contiguous()
    return q_packed, s_gn, z_gn


def moe_align_block_size_torch(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size_m: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Aligns sorted `(token * top_k + slot)` indices to `block_size_m` blocks, skipping empty experts."""
    device = topk_ids.device
    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    total_assigns = int(flat_ids.numel())
    counts = torch.bincount(flat_ids, minlength=num_experts)
    blocks_per_exp = (counts + block_size_m - 1) // block_size_m
    total_blocks = int(blocks_per_exp.sum().item())
    if total_blocks == 0:
        return (
            torch.empty((0,), device=device, dtype=torch.int32),
            torch.empty((0,), device=device, dtype=torch.int32),
            0,
        )

    block_offsets = torch.zeros(num_experts + 1, device=device, dtype=torch.int64)
    torch.cumsum(blocks_per_exp, dim=0, out=block_offsets[1:])
    expert_ids = torch.repeat_interleave(
        torch.arange(num_experts, device=device, dtype=torch.int32),
        blocks_per_exp,
        output_size=total_blocks,
    )

    order = torch.argsort(flat_ids, stable=True)
    sorted_exp = flat_ids[order]
    exp_offsets = torch.zeros(num_experts + 1, device=device, dtype=torch.int64)
    torch.cumsum(counts, dim=0, out=exp_offsets[1:])
    pos_in_exp = torch.arange(total_assigns, device=device, dtype=torch.int64) - exp_offsets[sorted_exp]
    dst_idx = block_offsets[sorted_exp] * block_size_m + pos_in_exp

    sorted_token_ids = torch.full(
        (total_blocks * block_size_m,), total_assigns, device=device, dtype=torch.int32
    )
    sorted_token_ids[dst_idx] = order.to(torch.int32)
    return sorted_token_ids, expert_ids, total_blocks


if triton is not None:

    @triton.jit
    def _triton_w4a16_moe_gemm_kernel(
        a_ptr,
        b_ptr,
        s_ptr,
        z_ptr,
        c_ptr,
        topk_weights_ptr,
        gather_ptr,
        queue_ptr,
        total_ptr,
        N,
        K,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_se,
        stride_sk,
        stride_sn,
        stride_ze,
        stride_zk,
        stride_zn,
        stride_cm,
        stride_cn,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        IS_STAGE1: tl.constexpr,
        MUL_ROUTED_WEIGHT: tl.constexpr,
        HAS_ZEROS: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

        total_tiles = tl.load(total_ptr)
        if pid_m >= total_tiles:
            return

        expert_id = tl.load(queue_ptr + pid_m * 3 + 0)
        gather_begin = tl.load(queue_ptr + pid_m * 3 + 1)
        m_tile_len = tl.load(queue_ptr + pid_m * 3 + 2)

        offs_m = tl.arange(0, BLOCK_SIZE_M)
        m_mask = offs_m < m_tile_len
        safe_m = tl.where(m_mask, offs_m, 0)
        grouped_row = gather_begin + safe_m

        assign_id = tl.load(gather_ptr + grouped_row, mask=m_mask, other=0)
        safe_assign = tl.where(m_mask, assign_id, 0)
        if IS_STAGE1:
            offs_a_row = safe_assign // 8
        else:
            offs_a_row = grouped_row

        offs_n_raw = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        n_mask = offs_n_raw < N
        offs_n = offs_n_raw % N

        b_expert_ptr = b_ptr + expert_id.to(tl.int64) * stride_be
        s_expert_ptr = s_ptr + expert_id.to(tl.int64) * stride_se
        z_expert_ptr = z_ptr + expert_id.to(tl.int64) * stride_ze

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        shifts = (tl.arange(0, 8) * 4)[None, :, None]
        num_k_iters = tl.cdiv(K, BLOCK_SIZE_K)

        for k_iter in range(0, num_k_iters):
            k_base = k_iter * BLOCK_SIZE_K
            offs_k = k_base + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = (
                a_ptr
                + offs_a_row[:, None].to(tl.int64) * stride_am
                + offs_k[None, :].to(tl.int64) * stride_ak
            )
            a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)

            offs_kp = (k_base // 8) + tl.arange(0, BLOCK_SIZE_K // 8)
            b_ptrs = (
                b_expert_ptr
                + offs_kp[:, None].to(tl.int64) * stride_bk
                + offs_n[None, :].to(tl.int64) * stride_bn
            )
            q_packed = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
            q_nibbles = (q_packed[:, None, :] >> shifts) & 0xF
            q_nibbles = tl.reshape(q_nibbles, (BLOCK_SIZE_K, BLOCK_SIZE_N))

            g = k_base // 128
            s_g = tl.load(
                s_expert_ptr + g * stride_sk + offs_n.to(tl.int64) * stride_sn,
                mask=n_mask,
                other=0.0,
            )
            if HAS_ZEROS:
                z_g = tl.load(
                    z_expert_ptr + g * stride_zk + offs_n.to(tl.int64) * stride_zn,
                    mask=n_mask,
                    other=0,
                ).to(tl.int32)
                w = (q_nibbles - z_g[None, :]).to(tl.float16) * s_g[None, :]
            else:
                w = (q_nibbles - 8).to(tl.float16) * s_g[None, :]

            acc = tl.dot(a, w, acc)

        if MUL_ROUTED_WEIGHT:
            w_tok = tl.load(topk_weights_ptr + safe_assign, mask=m_mask, other=0.0)
            acc = acc * w_tok[:, None]

        if IS_STAGE1:
            offs_c_row = grouped_row
            out_val = acc.to(tl.float16)
        else:
            offs_c_row = safe_assign
            out_val = acc

        c_ptrs = (
            c_ptr
            + offs_c_row[:, None].to(tl.int64) * stride_cm
            + offs_n[None, :].to(tl.int64) * stride_cn
        )
        tl.store(c_ptrs, out_val, mask=m_mask[:, None] & n_mask[None, :])


def run_triton_w4a16_moe(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    w_gu_q: torch.Tensor,
    w_gu_s: torch.Tensor,
    w_gu_z: torch.Tensor | None,
    w_dn_q: torch.Tensor,
    w_dn_s: torch.Tensor,
    w_dn_z: torch.Tensor | None,
    *,
    intermediate: int,
    norm_topk_prob: bool,
) -> torch.Tensor:
    """Runs zero-host-sync SM75-safe Triton W4A16 grouped MoE using Baryte align_plan + swiglu_fused."""
    if triton is None:
        raise RuntimeError(f"Triton is not available: {_TRITON_IMPORT_ERROR}")

    ops = _get_baryte_ops()
    t, h = x.shape
    if t == 0:
        return torch.empty((0, h), device=x.device, dtype=torch.float16)

    weights, ids, counts = ops.moe_router_topk(x, router_weight, norm_topk_prob)
    _, gather, queue, total = ops.moe_align_plan(ids, counts)
    capacity = int(queue.shape[0])
    topk_weights_flat = weights.contiguous().view(-1)

    block_m = 16
    block_n = 64
    block_k = 32
    num_valid = t * TOP_K

    gu_out = torch.empty((num_valid, 2 * intermediate), device=x.device, dtype=torch.float16)
    z_gu_ref = w_gu_z if w_gu_z is not None else w_gu_s
    grid_gu = (capacity * triton.cdiv(2 * intermediate, block_n),)
    _triton_w4a16_moe_gemm_kernel[grid_gu](
        x,
        w_gu_q,
        w_gu_s,
        z_gu_ref,
        gu_out,
        topk_weights_flat,
        gather,
        queue,
        total,
        2 * intermediate,
        h,
        x.stride(0),
        x.stride(1),
        w_gu_q.stride(0),
        w_gu_q.stride(1),
        w_gu_q.stride(2),
        w_gu_s.stride(0),
        w_gu_s.stride(1),
        w_gu_s.stride(2),
        z_gu_ref.stride(0),
        z_gu_ref.stride(1),
        z_gu_ref.stride(2),
        gu_out.stride(0),
        gu_out.stride(1),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        IS_STAGE1=True,
        MUL_ROUTED_WEIGHT=False,
        HAS_ZEROS=(w_gu_z is not None),
        num_warps=4,
        num_stages=2,
    )

    act = ops.swiglu_fused(gu_out)

    dn_slots = torch.empty((num_valid, h), device=x.device, dtype=torch.float32)
    z_dn_ref = w_dn_z if w_dn_z is not None else w_dn_s
    grid_dn = (capacity * triton.cdiv(h, block_n),)
    _triton_w4a16_moe_gemm_kernel[grid_dn](
        act,
        w_dn_q,
        w_dn_s,
        z_dn_ref,
        dn_slots,
        topk_weights_flat,
        gather,
        queue,
        total,
        h,
        intermediate,
        act.stride(0),
        act.stride(1),
        w_dn_q.stride(0),
        w_dn_q.stride(1),
        w_dn_q.stride(2),
        w_dn_s.stride(0),
        w_dn_s.stride(1),
        w_dn_s.stride(2),
        z_dn_ref.stride(0),
        z_dn_ref.stride(1),
        z_dn_ref.stride(2),
        dn_slots.stride(0),
        dn_slots.stride(1),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        IS_STAGE1=False,
        MUL_ROUTED_WEIGHT=True,
        HAS_ZEROS=(w_dn_z is not None),
        num_warps=4,
        num_stages=2,
    )
    return dn_slots.view(t, TOP_K, h).sum(dim=1).half().contiguous()


# ---------------------------------------------------------------------------
# Baseline Implementations & Reference
# ---------------------------------------------------------------------------


def run_phase2_py_w4a16(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    q_gu: torch.Tensor,
    s_gu: torch.Tensor,
    z_gu: torch.Tensor | None,
    q_dn: torch.Tensor,
    s_dn: torch.Tensor,
    z_dn: torch.Tensor | None,
    *,
    intermediate: int,
    norm_topk_prob: bool,
) -> torch.Tensor:
    """Phase 2 per-expert `baryte_ops.w4a16_linear` loop with interleaved SwiGLU."""
    ops = _get_baryte_ops()
    t, h = x.shape
    num_experts = router_weight.shape[0]
    weights, ids, counts = ops.moe_router_topk(x, router_weight, norm_topk_prob)
    counts_list = counts.tolist()
    flat = ids.reshape(-1)
    order = flat.argsort(stable=True)

    out = torch.zeros((t, h), device=x.device, dtype=torch.float32)
    start = 0
    for expert, count in enumerate(counts_list):
        if count == 0:
            continue
        stop = start + count
        assigns = order[start:stop]
        tok_idx = assigns >> 3
        slot_idx = assigns & 7
        gu_out = ops.w4a16_linear(
            x[tok_idx],
            q_gu[expert],
            s_gu[expert],
            None if z_gu is None else z_gu[expert],
            out_features=2 * intermediate,
        )
        gate, up = gu_out.view(count, -1, 2, 8).unbind(2)
        exp_act = (F.silu(gate.float()) * up.float()).reshape(count, -1).half()
        dn_out = ops.w4a16_linear(
            exp_act,
            q_dn[expert],
            s_dn[expert],
            None if z_dn is None else z_dn[expert],
            out_features=h,
        )
        out.index_add_(0, tok_idx, dn_out.float() * weights[tok_idx, slot_idx].unsqueeze(1))
        start = stop
    return out.half()


def run_padded_bmm_fp16(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    w_gu_cat: torch.Tensor,  # [E, 2*I, H]
    w_dn_f16: torch.Tensor,  # [E, H, I]
    *,
    intermediate: int,
    norm_topk_prob: bool,
) -> torch.Tensor:
    """PyTorch padded batched FP16 `torch.bmm` over all E experts padded to `M_pad = max_bucket`."""
    ops = _get_baryte_ops()
    t, h = x.shape
    num_experts = router_weight.shape[0]
    weights, ids, counts = ops.moe_router_topk(x, router_weight, norm_topk_prob)
    m_pad = max(1, int(counts.max().item()))

    flat_ids = ids.reshape(-1).to(torch.int64)
    order = torch.argsort(flat_ids, stable=True)
    sorted_experts = flat_ids[order]
    offsets = torch.zeros(num_experts + 1, device=x.device, dtype=torch.int64)
    torch.cumsum(counts.to(torch.int64), dim=0, out=offsets[1:])
    pos_in_expert = torch.arange(TOP_K * t, device=x.device, dtype=torch.int64) - offsets[sorted_experts]

    x_pad = torch.zeros((num_experts, m_pad, h), device=x.device, dtype=torch.float16)
    tok_idx = order >> 3
    x_pad[sorted_experts, pos_in_expert] = x[tok_idx]

    gu = torch.bmm(x_pad, w_gu_cat.transpose(1, 2))
    gate = gu[:, :, :intermediate].float()
    up = gu[:, :, intermediate:].float()
    act = (F.silu(gate) * up).half()
    dn = torch.bmm(act, w_dn_f16.transpose(1, 2))

    live_dn = dn[sorted_experts, pos_in_expert].float()
    slot_idx = order & 7
    live_w = weights[tok_idx, slot_idx].unsqueeze(1)
    out = torch.zeros((t, h), device=x.device, dtype=torch.float32)
    out.index_add_(0, tok_idx, live_dn * live_w)
    return out.half()


def run_pytorch_eager_fp16(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    w_gu_cat: torch.Tensor,  # [E, 2*I, H]
    w_dn_f16: torch.Tensor,  # [E, H, I]
    *,
    intermediate: int,
    norm_topk_prob: bool,
) -> torch.Tensor:
    """Standard Hugging Face style PyTorch eager per-expert FP16 MoE loop."""
    t, h = x.shape
    num_experts = router_weight.shape[0]
    router_logits = F.linear(x, router_weight)
    routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(routing_weights, TOP_K, dim=-1, sorted=True)
    if norm_topk_prob:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    expert_mask = F.one_hot(topk_ids.long(), num_classes=num_experts).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    out = torch.zeros((t, h), device=x.device, dtype=torch.float32)
    for expert_idx in expert_hit:
        e = int(expert_idx[0].item())
        slot_idx, tok_idx = torch.where(expert_mask[e])
        current_state = x[tok_idx]
        gate_out = F.linear(current_state, w_gu_cat[e, :intermediate, :])
        up_out = F.linear(current_state, w_gu_cat[e, intermediate:, :])
        act = F.silu(gate_out.float()) * up_out.float()
        down_out = F.linear(act.half(), w_dn_f16[e]).float()
        out.index_add_(0, tok_idx, down_out * topk_weights[tok_idx, slot_idx].unsqueeze(-1))
    return out.half()


def ref_w4a16_moe_fp32(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    q_gu: torch.Tensor,
    s_gu: torch.Tensor,
    z_gu: torch.Tensor | None,
    q_dn: torch.Tensor,
    s_dn: torch.Tensor,
    z_dn: torch.Tensor | None,
    *,
    intermediate: int,
    norm_topk_prob: bool,
) -> torch.Tensor:
    """FP32 dequantized reference MoE matching Baryte's FP64 router & W4A16 dequantized weights."""
    ops = _get_baryte_ops()
    t, h = x.shape
    logits = (x.double() @ router_weight.double().T).half()
    weights, ids = ops.ref_topk_softmax(logits, TOP_K, norm_topk_prob)
    flat = ids.reshape(-1)
    order = flat.argsort(stable=True)
    counts = flat.bincount(minlength=router_weight.shape[0]).tolist()

    out = torch.zeros((t, h), device=x.device, dtype=torch.float32)
    start = 0
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        stop = start + count
        assigns = order[start:stop]
        tok_idx = assigns >> 3
        slot_idx = assigns & 7

        w_gu = ops.w4a16_dequant_f16(
            q_gu[expert],
            s_gu[expert],
            None if z_gu is None else z_gu[expert],
            2 * intermediate,
            h,
        )
        proj = x[tok_idx].float() @ w_gu.float().T
        gate, up = proj.view(count, -1, 2, 8).unbind(2)
        act = (F.silu(gate) * up).reshape(count, -1)[:, :intermediate].half()

        w_dn = ops.w4a16_dequant_f16(
            q_dn[expert],
            s_dn[expert],
            None if z_dn is None else z_dn[expert],
            h,
            intermediate,
        )
        down = act.float() @ w_dn.float().T
        out.index_add_(0, tok_idx, down * weights[tok_idx, slot_idx].unsqueeze(1))
        start = stop
    return out


# ---------------------------------------------------------------------------
# Environment Probes & Model Fixture Construction
# ---------------------------------------------------------------------------


def _probe_pkg_version(module_name: str, dist_name: str | None = None) -> str | None:
    try:
        mod = importlib.import_module(module_name)
        ver = getattr(mod, "__version__", None)
        if ver is not None:
            return str(ver)
    except Exception:
        pass
    if dist_name:
        try:
            return importlib.metadata.version(dist_name)
        except Exception:
            pass
    return None


def probe_environment(device_index: int = 0) -> tuple[dict[str, Any], RooflineSpec, dict[str, Any]]:
    """Probes GPU roofline specs and installed Python/CLI baseline versions."""
    props = torch.cuda.get_device_properties(device_index)
    name = str(props.name)
    major = int(props.major)
    minor = int(props.minor)
    sm_count = int(props.multi_processor_count)
    l2_bytes = int(getattr(props, "L2_cache_size", 0))

    if major == 8 and minor == 9 and "4050" in name:
        spec = RTX_4050_LAPTOP_SPEC
    elif major == 7 and minor == 5 and "2080" in name:
        spec = RTX_2080_TI_SPEC
    else:
        spec = RooflineSpec(
            device_name=name,
            compute_major=major,
            compute_minor=minor,
            multiprocessor_count=sm_count,
            l2_cache_bytes=l2_bytes,
            peak_dram_bw_gbps=0.0,
            peak_fp16_tc_fp32_acc_tflops=0.0,
            peak_fp32_tflops=0.0,
        )

    device_json = {
        "name": spec.device_name,
        "compute_major": spec.compute_major,
        "compute_minor": spec.compute_minor,
        "sm_count": spec.multiprocessor_count,
        "l2_cache_bytes": spec.l2_cache_bytes,
        "peak_dram_bw_gbps": spec.peak_dram_bw_gbps,
        "peak_fp16_tc_fp32_acc_tflops": spec.peak_fp16_tc_fp32_acc_tflops,
    }

    llama_bench = shutil.which("llama-bench") or shutil.which("llama-bench.exe")
    triton_ver = _probe_pkg_version("triton", "triton")
    env_json = {
        "gpu_name": name,
        "sm_arch": f"sm_{major}{minor}",
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "triton_version": triton_ver,
        "triton_available": triton is not None,
        "triton_import_error": _TRITON_IMPORT_ERROR,
        "vllm_version": _probe_pkg_version("vllm", "vllm"),
        "sglang_version": _probe_pkg_version("sglang", "sglang"),
        "llama_cpp_version": _probe_pkg_version("llama_cpp", "llama-cpp-python"),
        "llama_bench_path": llama_bench,
        "read_controls": {},
    }
    return device_json, spec, env_json


def _build_model_weights(
    spec_dict: dict[str, Any],
    *,
    need_fp16: bool,
    need_triton: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Generates well-conditioned W4A16 weights once per model and converts cleanly for each baseline."""
    ops = _get_baryte_ops()
    e = int(spec_dict["experts"])
    h = int(spec_dict["hidden"])
    inter = int(spec_dict["intermediate"])
    asym = bool(spec_dict["asym"])
    g_h = (h + W4A16_GROUP_SIZE - 1) // W4A16_GROUP_SIZE
    g_i = (inter + W4A16_GROUP_SIZE - 1) // W4A16_GROUP_SIZE

    seed = 3510 if spec_dict["model"] == "olmoe" else 3520
    gen = torch.Generator(device=device).manual_seed(seed)

    q_gu_list, s_gu_list, z_gu_list = [], [], []
    q_dn_list, s_dn_list, z_dn_list = [], [], []
    w_gu_cat = torch.empty((e, 2 * inter, h), device=device, dtype=torch.float16) if need_fp16 else None
    w_dn_f16 = torch.empty((e, h, inter), device=device, dtype=torch.float16) if need_fp16 else None

    tr_gu_q = torch.empty((e, h // 8, 2 * inter), device=device, dtype=torch.int32) if need_triton else None
    tr_gu_s = torch.empty((e, g_h, 2 * inter), device=device, dtype=torch.float16) if need_triton else None
    tr_gu_z = torch.empty((e, g_h, 2 * inter), device=device, dtype=torch.uint8) if (need_triton and asym) else None

    tr_dn_q = torch.empty((e, inter // 8, h), device=device, dtype=torch.int32) if need_triton else None
    tr_dn_s = torch.empty((e, g_i, h), device=device, dtype=torch.float16) if need_triton else None
    tr_dn_z = torch.empty((e, g_i, h), device=device, dtype=torch.uint8) if (need_triton and asym) else None

    for expert in range(e):
        qg = torch.randint(0, 16, (inter, h), generator=gen, device=device, dtype=torch.uint8)
        qu = torch.randint(0, 16, (inter, h), generator=gen, device=device, dtype=torch.uint8)
        sg = (torch.rand((inter, g_h), generator=gen, device=device) * 0.0025 + 0.0025).half()
        su = (torch.rand((inter, g_h), generator=gen, device=device) * 0.0025 + 0.0025).half()
        zg = torch.randint(5, 12, (inter, g_h), generator=gen, device=device, dtype=torch.uint8) if asym else None
        zu = torch.randint(5, 12, (inter, g_h), generator=gen, device=device, dtype=torch.uint8) if asym else None

        q_gu_int = interleave_gate_up(qg, qu)
        s_gu_int = interleave_gate_up(sg, su)
        z_gu_int = interleave_gate_up(zg, zu) if asym else None
        qw_gu, sc_gu, qz_gu = ops.w4a16_pack(q_gu_int, s_gu_int, z_gu_int)
        q_gu_list.append(qw_gu)
        s_gu_list.append(sc_gu)
        if asym:
            z_gu_list.append(qz_gu)

        if need_fp16 and w_gu_cat is not None:
            deq_gu = ops.w4a16_dequant_f16(qw_gu, sc_gu, qz_gu, 2 * inter, h)
            g_f16, u_f16 = deinterleave_gate_up(deq_gu)
            w_gu_cat[expert, :inter, :].copy_(g_f16)
            w_gu_cat[expert, inter:, :].copy_(u_f16)

        if need_triton and tr_gu_q is not None and tr_gu_s is not None:
            q_cat = torch.cat([qg, qu], dim=0)
            s_cat = torch.cat([sg, su], dim=0)
            z_cat = torch.cat([zg, zu], dim=0) if asym else None
            tq, ts, tz = pack_triton_w4a16_weight(q_cat, s_cat, z_cat)
            tr_gu_q[expert].copy_(tq)
            tr_gu_s[expert].copy_(ts)
            if asym and tr_gu_z is not None and tz is not None:
                tr_gu_z[expert].copy_(tz)

        qd = torch.randint(0, 16, (h, inter), generator=gen, device=device, dtype=torch.uint8)
        sd = (torch.rand((h, g_i), generator=gen, device=device) * 0.0025 + 0.0025).half()
        zd = torch.randint(5, 12, (h, g_i), generator=gen, device=device, dtype=torch.uint8) if asym else None

        qw_dn, sc_dn, qz_dn = ops.w4a16_pack(qd, sd, zd)
        q_dn_list.append(qw_dn)
        s_dn_list.append(sc_dn)
        if asym:
            z_dn_list.append(qz_dn)

        if need_fp16 and w_dn_f16 is not None:
            w_dn_f16[expert].copy_(ops.w4a16_dequant_f16(qw_dn, sc_dn, qz_dn, h, inter))

        if need_triton and tr_dn_q is not None and tr_dn_s is not None:
            tq, ts, tz = pack_triton_w4a16_weight(qd, sd, zd)
            tr_dn_q[expert].copy_(tq)
            tr_dn_s[expert].copy_(ts)
            if asym and tr_dn_z is not None and tz is not None:
                tr_dn_z[expert].copy_(tz)

    return {
        "q_gu": torch.stack(q_gu_list, dim=0).contiguous(),
        "s_gu": torch.stack(s_gu_list, dim=0).contiguous(),
        "z_gu": torch.stack(z_gu_list, dim=0).contiguous() if asym else None,
        "q_dn": torch.stack(q_dn_list, dim=0).contiguous(),
        "s_dn": torch.stack(s_dn_list, dim=0).contiguous(),
        "z_dn": torch.stack(z_dn_list, dim=0).contiguous() if asym else None,
        "w_gu_cat": w_gu_cat,
        "w_dn_f16": w_dn_f16,
        "tr_gu_q": tr_gu_q,
        "tr_gu_s": tr_gu_s,
        "tr_gu_z": tr_gu_z,
        "tr_dn_q": tr_dn_q,
        "tr_dn_s": tr_dn_s,
        "tr_dn_z": tr_dn_z,
    }


def _verify_parity_metrics(actual: torch.Tensor, ref: torch.Tensor, label: str) -> tuple[float, float, bool]:
    min_cos = float(F.cosine_similarity(actual.float(), ref.float(), dim=1).min().item())
    try:
        report = assert_w4a16_parity(actual, ref, label=label)
        return float(report.max_token_rel_rmse), min_cos, True
    except AssertionError as exc:
        report = compute_parity(actual, ref, atol=2e-3, rtol=5e-3)
        print(f"WARNING: {exc}", file=sys.stderr)
        return float(report.max_token_rel_rmse), min_cos, False


# ---------------------------------------------------------------------------
# Benchmark Driver
# ---------------------------------------------------------------------------


def _build_regime_schedule(
    spec_dict: dict[str, Any],
    suite: str,
    audit_dir: Path,
    smoke: bool,
) -> list[tuple[str, str, int, torch.Tensor]]:
    """Builds `(suite, regime, batch_size, target_ids)` work items for one model."""
    e = int(spec_dict["experts"])
    items: list[tuple[str, str, int, torch.Tensor]] = []

    if suite in ("real", "all"):
        audit_path = audit_dir / spec_dict["audit_file"]
        for regime_name, layer_idx, batch_sizes in spec_dict["real_regimes"]:
            counts = load_audit_expert_counts(audit_path, layer_idx)
            if len(counts) != e:
                raise ValueError(
                    f"Expected {e} experts in {audit_path} layer {layer_idx}, got {len(counts)}"
                )
            b_list = [1, 16] if smoke else batch_sizes
            for b in b_list:
                seed = 3500 + e * 100 + layer_idx * 17 + b
                target_ids = sample_topk_without_replacement(counts, b, seed=seed)
                items.append(("real", regime_name, b, target_ids))
            if smoke:
                break

    if suite in ("zipf", "all"):
        b_list = [16] if smoke else ZIPF_BATCH_SIZES
        for regime_name, skew in ZIPF_REGIMES:
            if smoke and regime_name not in ("zipf_s1.0", "collapse"):
                continue
            for b in b_list:
                if skew is None:
                    target_ids = make_collapse_targets(b)
                else:
                    seed = 3600 + e * 100 + int(round(skew * 10)) * 17 + b
                    target_ids = sample_topk_without_replacement(
                        zipf_weights(e, skew), b, seed=seed
                    )
                items.append(("zipf", regime_name, b, target_ids))

    return items


def run_benchmark_suite(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for bench_moe_baselines.py")

    ops = _get_baryte_ops()
    prev_reduced = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    try:
        device = torch.device("cuda:0")
        device_json, roofline_spec, env_json = probe_environment(0)
        flusher = L2CacheFlusher(device=device)

        warmup = 2 if args.smoke else args.warmup
        iters = 5 if args.smoke else args.iters

        selected_methods = list(args.methods) if args.methods else list(ALL_METHODS)
        if args.no_triton or triton is None:
            selected_methods = [m for m in selected_methods if m != "triton_w4a16_moe"]

        baryte_fwd_methods = {
            "baryte_ops_atomic",
            "baryte_ops_det",
            "baryte_ops_graph_atomic",
            "baryte_ops_graph_det",
        }
        if any(m in baryte_fwd_methods for m in selected_methods) and not hasattr(
            ops, "moe_w4a16_forward"
        ):
            raise RuntimeError(
                "baryte_ops.moe_w4a16_forward is not available in the loaded extension; "
                "build D3.5 (baryte_ops_ext) or omit baryte_ops_* methods via --methods"
            )

        models = ["olmoe", "qwen3"] if args.model == "all" else [args.model]
        if args.smoke and args.model == "all":
            models = ["olmoe"]

        audit_dir = Path(args.audit_dir)
        if not audit_dir.is_absolute():
            audit_dir = _REPO_ROOT / audit_dir

        read_controls: list[dict[str, Any]] = []
        all_cases: list[dict[str, Any]] = []

        need_fp16 = any(m in ("padded_bmm_fp16", "pytorch_eager_fp16") for m in selected_methods)
        need_triton = "triton_w4a16_moe" in selected_methods

        for model_idx, model_name in enumerate(models):
            spec_dict = MODEL_SPECS[model_name]
            e = int(spec_dict["experts"])
            h = int(spec_dict["hidden"])
            inter = int(spec_dict["intermediate"])
            asym = bool(spec_dict["asym"])
            norm_topk = bool(spec_dict["norm_topk_prob"])

            weights = _build_model_weights(
                spec_dict, need_fp16=need_fp16, need_triton=need_triton, device=device
            )

            rc_start_warm = 10 if args.smoke else (500 if model_idx == 0 else 100)
            rc_end_warm = 10 if args.smoke else 50
            rc_iters = 15 if args.smoke else 51

            rc_start = measure_read_control(
                f"{model_name}_start", flusher, warmup=rc_start_warm, iters=rc_iters
            )
            read_controls.append(rc_start)
            env_json["read_controls"][f"{model_name}_start_gbps"] = rc_start["achieved_bw_gbps"]

            regime_items = _build_regime_schedule(spec_dict, args.suite, audit_dir, args.smoke)

            # Precompute inputs, exact-router assertions, and FP32 references per (suite, regime, B).
            prepared_inputs: dict[tuple[str, str, int], dict[str, Any]] = {}
            work_queue: list[tuple[str, str, int, str]] = []
            for suite_name, regime_name, b, target_ids in regime_items:
                rseed = 3700 + e * 31 + b + sum(ord(c) for c in regime_name)
                x, router_weight = build_exact_router_inputs(
                    target_ids, e, h, seed=rseed, device=device
                )
                target_dev = target_ids.to(device=device)

                # Verify exact router construction outside timing for both baryte_ops and PyTorch.
                _, ids_baryte, _ = ops.moe_router_topk(x, router_weight, norm_topk)
                if not torch.equal(ids_baryte, target_dev):
                    raise AssertionError(
                        f"moe_router_topk mismatch on {model_name}/{regime_name}/B={b}"
                    )
                logits_pt = F.linear(x, router_weight)
                probs_pt = F.softmax(logits_pt, dim=-1, dtype=torch.float32)
                _, ids_pt = torch.topk(probs_pt, TOP_K, dim=-1, sorted=True)
                if not torch.equal(ids_pt.int(), target_dev):
                    raise AssertionError(
                        f"F.linear topk mismatch on {model_name}/{regime_name}/B={b}"
                    )

                ref_out = ref_w4a16_moe_fp32(
                    x,
                    router_weight,
                    weights["q_gu"],
                    weights["s_gu"],
                    weights["z_gu"],
                    weights["q_dn"],
                    weights["s_dn"],
                    weights["z_dn"],
                    intermediate=inter,
                    norm_topk_prob=norm_topk,
                )
                stats = compute_routing_stats(target_ids, e)
                prepared_inputs[(suite_name, regime_name, b)] = {
                    "x": x,
                    "router_weight": router_weight,
                    "ref_out": ref_out,
                    "stats": stats,
                }
                for method in selected_methods:
                    work_queue.append((suite_name, regime_name, b, method))

            if not args.no_shuffle:
                rng = random.Random(3505 if model_name == "olmoe" else 3506)
                rng.shuffle(work_queue)

            for suite_name, regime_name, b, method in work_queue:
                prep = prepared_inputs[(suite_name, regime_name, b)]
                x = prep["x"]
                router_weight = prep["router_weight"]
                ref_out = prep["ref_out"]
                stats = prep["stats"]

                graph_obj = None
                x_graph = None
                y_graph = None

                if method == "baryte_ops_atomic":
                    def fn() -> torch.Tensor:
                        return ops.moe_w4a16_forward(
                            x,
                            router_weight,
                            weights["q_gu"],
                            weights["s_gu"],
                            weights["z_gu"],
                            weights["q_dn"],
                            weights["s_dn"],
                            weights["z_dn"],
                            inter,
                            norm_topk,
                            False,
                        )
                elif method == "baryte_ops_det":
                    def fn() -> torch.Tensor:
                        return ops.moe_w4a16_forward(
                            x,
                            router_weight,
                            weights["q_gu"],
                            weights["s_gu"],
                            weights["z_gu"],
                            weights["q_dn"],
                            weights["s_dn"],
                            weights["z_dn"],
                            inter,
                            norm_topk,
                            True,
                        )
                elif method in ("baryte_ops_graph_atomic", "baryte_ops_graph_det"):
                    det_flag = method == "baryte_ops_graph_det"
                    x_graph = x.clone()
                    # Warm up allocator/kernels once outside capture.
                    _ = ops.moe_w4a16_forward(
                        x_graph,
                        router_weight,
                        weights["q_gu"],
                        weights["s_gu"],
                        weights["z_gu"],
                        weights["q_dn"],
                        weights["s_dn"],
                        weights["z_dn"],
                        inter,
                        norm_topk,
                        det_flag,
                    )
                    torch.cuda.synchronize()
                    graph_obj = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph_obj):
                        y_graph = ops.moe_w4a16_forward(
                            x_graph,
                            router_weight,
                            weights["q_gu"],
                            weights["s_gu"],
                            weights["z_gu"],
                            weights["q_dn"],
                            weights["s_dn"],
                            weights["z_dn"],
                            inter,
                            norm_topk,
                            det_flag,
                        )

                    def fn() -> torch.Tensor:
                        assert graph_obj is not None and y_graph is not None
                        graph_obj.replay()
                        return y_graph
                elif method == "phase2_py_w4a16":
                    def fn() -> torch.Tensor:
                        return run_phase2_py_w4a16(
                            x,
                            router_weight,
                            weights["q_gu"],
                            weights["s_gu"],
                            weights["z_gu"],
                            weights["q_dn"],
                            weights["s_dn"],
                            weights["z_dn"],
                            intermediate=inter,
                            norm_topk_prob=norm_topk,
                        )
                elif method == "padded_bmm_fp16":
                    def fn() -> torch.Tensor:
                        return run_padded_bmm_fp16(
                            x,
                            router_weight,
                            weights["w_gu_cat"],
                            weights["w_dn_f16"],
                            intermediate=inter,
                            norm_topk_prob=norm_topk,
                        )
                elif method == "pytorch_eager_fp16":
                    def fn() -> torch.Tensor:
                        return run_pytorch_eager_fp16(
                            x,
                            router_weight,
                            weights["w_gu_cat"],
                            weights["w_dn_f16"],
                            intermediate=inter,
                            norm_topk_prob=norm_topk,
                        )
                elif method == "triton_w4a16_moe":
                    def fn() -> torch.Tensor:
                        return run_triton_w4a16_moe(
                            x,
                            router_weight,
                            weights["tr_gu_q"],
                            weights["tr_gu_s"],
                            weights["tr_gu_z"],
                            weights["tr_dn_q"],
                            weights["tr_dn_s"],
                            weights["tr_dn_z"],
                            intermediate=inter,
                            norm_topk_prob=norm_topk,
                        )
                else:
                    raise ValueError(f"Unknown method: {method}")

                timing = time_cuda_fn(fn, flusher, warmup=warmup, iters=iters)
                if y_graph is not None:
                    y_graph.fill_(float("nan"))
                actual_out = fn()
                torch.cuda.synchronize()
                max_rel_rmse, min_cos, parity_ok = _verify_parity_metrics(
                    actual_out, ref_out, f"{model_name}/{regime_name}/B={b}/{method}"
                )

                if graph_obj is not None:
                    del graph_obj, x_graph, y_graph

                b_moved = compulsory_bytes_moved(
                    b, e, h, inter, stats["active_experts"], asym
                )
                flops_val = useful_flops(b, e, h, inter)
                rm = evaluate_roofline(timing["median_ms"], b_moved, flops_val, roofline_spec)

                all_cases.append(
                    {
                        "model": model_name,
                        "experts": e,
                        "hidden": h,
                        "intermediate": inter,
                        "asym": asym,
                        "norm_topk_prob": norm_topk,
                        "suite": suite_name,
                        "regime": regime_name,
                        "batch_size": b,
                        "active_experts": stats["active_experts"],
                        "tallest_bucket": stats["tallest_bucket"],
                        "mean_bucket": stats["mean_bucket"],
                        "live_tiles": stats["live_tiles"],
                        "pad_waste_ratio": stats["pad_waste_ratio"],
                        "method": method,
                        "bytes_moved": b_moved,
                        "flops": flops_val,
                        "median_ms": timing["median_ms"],
                        "p95_ms": timing["p95_ms"],
                        "min_ms": timing["min_ms"],
                        "mean_ms": timing["mean_ms"],
                        "max_ms": timing["max_ms"],
                        "achieved_bw_gbps": rm.achieved_bw_gbps,
                        "pct_peak_dram_bw": rm.pct_peak_dram_bw,
                        "achieved_tflops": rm.achieved_tflops,
                        "regime_bound": rm.regime,
                        "parity_max_rel_rmse": max_rel_rmse,
                        "parity_min_cos": min_cos,
                        "parity_ok": parity_ok,
                    }
                )

            rc_end = measure_read_control(
                f"{model_name}_end", flusher, warmup=rc_end_warm, iters=rc_iters
            )
            read_controls.append(rc_end)
            env_json["read_controls"][f"{model_name}_end_gbps"] = rc_end["achieved_bw_gbps"]

            # Free per-model VRAM before next model (strictly < 4.0 GB budget).
            del prepared_inputs, weights
            gc.collect()
            torch.cuda.empty_cache()

        return {
            "device": device_json,
            "environment": env_json,
            "read_controls": read_controls,
            "cases": all_cases,
        }
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prev_reduced


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baryte D3.5 Python & SM75-safe Triton MoE baseline benchmark suite"
    )
    parser.add_argument(
        "--model",
        choices=("olmoe", "qwen3", "all"),
        default="all",
        help="Model shape(s) to benchmark",
    )
    parser.add_argument(
        "--suite",
        choices=("real", "zipf", "all"),
        default="all",
        help="Routing regime suite(s) to run",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=ALL_METHODS,
        default=None,
        help="Subset of baseline methods to execute",
    )
    parser.add_argument("--audit-dir", type=str, default="docs/profiling")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=31)
    parser.add_argument("--smoke", action="store_true", help="Run small quick verification sweep")
    parser.add_argument("--no-triton", action="store_true", help="Disable Triton baseline")
    parser.add_argument("--no-shuffle", action="store_true", help="Disable deterministic case shuffle")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path (default: stdout)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run_benchmark_suite(args)
    text = json.dumps(payload, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)

    if any(not c["parity_ok"] for c in payload["cases"]):
        print("ERROR: One or more benchmark cases failed W4A16 parity!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
