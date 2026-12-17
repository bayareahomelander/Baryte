"""Layer-by-layer streaming real-model diagnostic audit (strictly <= 6 GB VRAM).

Supports `olmoe` (e.g. `OLMoE-1B-7B-0125-Instruct`) and `qwen3_moe` (e.g. `Qwen3-30B-A3B`)
checkpoints by memory-mapping safetensors shards and materializing only one decoder layer on
GPU at a time.

Measures:
  (a) BF16 vs. FP16 activation peak magnitudes (`rms`, `max |x|`, `p99.9 |x|`, overflow/non-finite
      detection per sub-block), weight BF16->FP16 safety, layer drift, and router agreement.
  (b) Real per-layer expert routing histograms (`busy_experts`, `tallest_bucket`, skew, entropy,
      Gini, cold-expert counts, and batch-size B=1..64 regime profiles) across WikiText-style,
      ShareGPT-style, and code prompts.
  (c) Key (pre-RoPE & post-RoPE) and Value channel-wise vs. token-wise outlier ratios and
      simulated per-channel vs. per-token asymmetric INT4 quantization error to ground D4.4 KIVI KV.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from eval.parity import compute_parity
from tools.model_config import ModelConfig, load_model_config

FP16_MAX_FINITE = 65504.0
FP16_MIN_NORMAL = 2.0**-14

# Deterministic, self-contained multi-domain prompt suite (~180-320 tokens each; 12 prompts total).
DEFAULT_PROMPTS: dict[str, list[dict[str, str]]] = {
    "wikitext": [
        {
            "id": "wiki_astrophysics",
            "text": (
                "Neutron stars are the collapsed cores of massive supergiant stars whose total mass "
                "prior to core collapse lay between roughly ten and twenty-five solar masses. Except "
                "for black holes and certain hypothetical quark stars, neutron stars are the smallest "
                "and densest directly observed stellar remnants, typically packing 1.4 to 2.1 solar "
                "masses into a sphere with a radius near twelve kilometers. Beneath a crystalline "
                "iron-group crust only a few hundred meters thick, increasing Fermi energy drives "
                "inverse beta decay, converting protons and electrons into a neutron-rich superfluid "
                "interspersed with superconducting proton currents. Rapid conservation of angular "
                "momentum during collapse can spin newly formed pulsars to periods of milliseconds, "
                "while magnetic flux freezing amplifies surface dipole fields to ten to the twelve "
                "gauss or, in magnetars, beyond ten to the fifteen gauss. Radio timing observations "
                "of binary pulsars such as PSR B1913+16 provided the first empirical confirmation "
                "of orbital energy loss via gravitational radiation predicted by general relativity, "
                "and multi-messenger observations of GW170817 tightly constrained the high-density "
                "nuclear equation of state and the rapid neutron-capture synthesis of heavy elements."
            ),
        },
        {
            "id": "wiki_architecture",
            "text": (
                "Modern graphics processing units achieve high arithmetic throughput by trading "
                "single-thread latency-hiding structures such as large out-of-order reorder buffers "
                "and branch predictors for massive thread-level parallelism across streaming "
                "multiprocessors. Warps of thirty-two threads execute in lockstep and are scheduled "
                "across register-resident contexts so long-latency off-chip DRAM transactions can be "
                "hidden behind arithmetic instructions from ready warps. In large language model "
                "inference, autoregressive token generation at small batch sizes exhibits low "
                "arithmetic intensity because each matrix-vector product reads gigabytes of model "
                "weights from high-bandwidth memory to perform only a handful of floating-point "
                "operations per weight byte. Consequently, performance is governed by effective "
                "memory bandwidth and L2 cache residency rather than tensor-core peak FLOPS. Sparse "
                "mixture-of-experts architectures decouple total parameter capacity from per-token "
                "compute by activating only a small top-k subset of feed-forward experts per token, "
                "but fine-grained expert counts introduce irregular token scattering, wave "
                "quantization, and dynamic routing skew across layers and workload domains."
            ),
        },
        {
            "id": "wiki_biology",
            "text": (
                "Ribosomes are ribonucleoprotein complexes that catalyze protein synthesis across all "
                "domains of cellular life by translating messenger RNA codons into polypeptide chains. "
                "In bacteria, the 70S ribosome comprises a small 30S subunit that decodes base pairing "
                "between mRNA codons and transfer RNA anticodons and a large 50S subunit housing the "
                "peptidyl transferase center. High-resolution cryo-electron microscopy established "
                "that peptide bond formation is catalyzed directly by ribosomal RNA rather than "
                "ribosomal proteins, confirming the ribosome as a ribozyme. Translation proceeds "
                "through initiation, elongation, termination, and recycling, driven by GTP-hydrolyzing "
                "elongation factors EF-Tu and EF-G that enforce kinetic proofreading and ratchet the "
                "mRNA-tRNA complex precisely three nucleotides per cycle. Nascent polypeptides exit "
                "through a narrow hydrophobic tunnel where co-translational folding begins and signal "
                "recognition particles can arrest elongation to target secretory proteins to the "
                "endoplasmic reticulum translocon channel."
            ),
        },
        {
            "id": "wiki_history",
            "text": (
                "The Hanseatic League was a commercial and defensive confederation of merchant guilds "
                "and market towns that dominated maritime trade along the coasts of Northern Europe "
                "from the late twelfth through the sixteenth century. Centered on Lubeck, Hamburg, "
                "Bremen, and Danzig, the League established permanent extraterritorial trading posts "
                "known as Kontore in Novgorod, Bergen, Bruges, and the Steelyard in London. By "
                "standardizing maritime law, negotiating collective customs privileges, and deploying "
                "flat-bottomed cogs capable of carrying bulky timber, grain, salted herring, wax, and "
                "furs across the Baltic and North Seas, Hanseatic merchants lowered transaction risk "
                "across fragmented feudal jurisdictions. Although the League lacked a centralized "
                "treasury or standing army, periodic assemblies called Hansetage coordinated trade "
                "embargoes and naval blockades against rival monarchies until the rise of unified "
                "territorial states, Dutch bulk carriers, and Atlantic trade routes eroded its "
                "monopoly in the early modern era."
            ),
        },
    ],
    "sharegpt": [
        {
            "id": "chat_gpu_roofline",
            "text": (
                "User: I am profiling a custom FP16 matrix-vector multiplication kernel on an Ada "
                "Lovelace GPU with 192 GB/s theoretical peak DRAM bandwidth. My kernel runs at 115 "
                "GB/s when reading a 32 MB weight matrix, and Nsight Compute reports high long "
                "scoreboard stalls and only 35% achieved occupancy. What should I inspect first to "
                "push this closer to 85% of streaming bandwidth?\n\n"
                "Assistant: Start by separating three bottlenecks: memory coalescing, in-flight "
                "memory transactions, and register pressure. First, verify that adjacent lanes in a "
                "warp issue contiguous 128-bit `uint4` loads so every 128-byte cache line is fully "
                "utilized with zero wasted sectors. Second, 35% occupancy with high long-scoreboard "
                "stalls usually means too few active warps per SM to saturate the memory pipeline "
                "(Little's Law requires bytes_in_flight >= bandwidth * latency). Check registers per "
                "thread in Nsight Compute; reducing register usage or unrolling loads to issue 2-4 "
                "independent 128-bit loads per warp before consuming them dramatically increases "
                "memory-level parallelism. Third, confirm your benchmark flushes the 24 MB L2 cache "
                "between timed iterations and compare against a pure read-only streaming benchmark "
                "ceiling rather than theoretical pin bandwidth."
            ),
        },
        {
            "id": "chat_kv_quant",
            "text": (
                "User: Why do people quantize Key caches per-channel and Value caches per-token in "
                "4-bit KV cache compression? Isn't per-token simpler to compute on the fly during "
                "autoregressive decode?\n\n"
                "Assistant: Per-token quantization is indeed simpler to compute online because every "
                "new token vector immediately yields its own scale and zero-point, which is why it "
                "works well for Values: Value outliers tend to concentrate within specific tokens "
                "(such as sink tokens or punctuation) rather than fixed hidden dimensions. Keys, "
                "however, exhibit persistent channel-wise outliers: a handful of fixed feature "
                "dimensions maintain 5x to 20x larger magnitudes across almost every token in the "
                "sequence. If you apply per-token 4-bit quantization to Keys, those few outlier "
                "channels stretch the dynamic range for the entire head dimension, crushing all "
                "normal channels into only two or three quantization bins and degrading attention "
                "dot products. Grouping recent tokens in a small FP16 residual window lets you flush "
                "completed blocks into per-channel quantized Keys while keeping decode latency low."
            ),
        },
        {
            "id": "chat_sql_debug",
            "text": (
                "User: My PostgreSQL analytics query joins an `events` table with 80 million rows "
                "against a `users` table on `user_id` and filters `created_at >= now() - interval "
                "'7 days'`, yet `EXPLAIN ANALYZE` still chooses a parallel sequential scan on "
                "`events` instead of my composite index `(user_id, created_at)`. Why?\n\n"
                "Assistant: Column order in a B-tree index is the culprit. With `(user_id, "
                "created_at)`, rows are sorted primarily by `user_id`, so rows from the last seven "
                "days are scattered across nearly every leaf page of the index unless `user_id` is "
                "also constrained by a selective equality predicate. Create an index leading with "
                "`created_at`—such as `(created_at, user_id)` or a BRIN index on `created_at` if the "
                "table is append-only—and run `ANALYZE events` so the planner's histogram reflects "
                "the true 7-day selectivity. Also check whether `work_mem` is large enough for a "
                "single-pass hash join on `users` without spilling batches to disk."
            ),
        },
        {
            "id": "chat_math_deriv",
            "text": (
                "User: Derive why numerically stable softmax subtracts the row maximum before "
                "exponentiating, and explain what goes wrong in FP16 if you skip that step or if a "
                "single input entry is NaN.\n\n"
                "Assistant: Softmax is shift-invariant because adding any constant c to every logit "
                "multiplies both numerator and denominator by exp(c), which cancels algebraically: "
                "exp(z_i - m) / sum_j exp(z_j - m) = exp(z_i) / sum_j exp(z_j). Choosing m = max_j z_j "
                "guarantees z_i - m <= 0, so every exponential lies in [0, 1] and the denominator is "
                "at least 1, eliminating both overflow and simultaneous underflow to 0/0. In IEEE "
                "FP16, exp(x) overflows to +Inf as soon as x > 11.09, so unshifted logits easily "
                "produce Inf / Inf = NaN. Conversely, if an input contains NaN, a naive max reduction "
                "using `fmaxf` silently drops NaN and masks upstream corruption; you must explicitly "
                "propagate NaN during the reduction."
            ),
        },
    ],
    "code": [
        {
            "id": "code_cuda_rmsnorm",
            "text": (
                "```cpp\n"
                "#include <cuda_fp16.h>\n"
                "#include <cstdint>\n\n"
                "template <int kBlockSize>\n"
                "__global__ void rmsnorm_f16_kernel(\n"
                "    const __half* __restrict__ x,\n"
                "    const __half* __restrict__ weight,\n"
                "    __half* __restrict__ out,\n"
                "    std::int64_t hidden_size,\n"
                "    float eps) {\n"
                "  constexpr int kWarps = kBlockSize / 32;\n"
                "  __shared__ float smem[kWarps];\n"
                "  const std::int64_t row = blockIdx.x;\n"
                "  const __half* row_x = x + row * hidden_size;\n"
                "  __half* row_out = out + row * hidden_size;\n"
                "  float local_sq = 0.0f;\n"
                "  for (std::int64_t i = threadIdx.x; i < hidden_size; i += kBlockSize) {\n"
                "    const float v = __half2float(row_x[i]);\n"
                "    local_sq = fmaf(v, v, local_sq);\n"
                "  }\n"
                "  for (int off = 16; off > 0; off >>= 1) {\n"
                "    local_sq += __shfl_down_sync(0xffffffffu, local_sq, off);\n"
                "  }\n"
                "  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = local_sq;\n"
                "  __syncthreads();\n"
                "  float total = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;\n"
                "  if (threadIdx.x < 32) {\n"
                "    for (int off = 16; off > 0; off >>= 1) {\n"
                "      total += __shfl_down_sync(0xffffffffu, total, off);\n"
                "    }\n"
                "    if (threadIdx.x == 0) smem[0] = rsqrtf(total / float(hidden_size) + eps);\n"
                "  }\n"
                "  __syncthreads();\n"
                "  const float inv_rms = smem[0];\n"
                "  for (std::int64_t i = threadIdx.x; i < hidden_size; i += kBlockSize) {\n"
                "    row_out[i] = __float2half(__half2float(row_x[i]) * inv_rms * __half2float(weight[i]));\n"
                "  }\n"
                "}\n"
                "```\n"
            ),
        },
        {
            "id": "code_python_paged_kv",
            "text": (
                "```python\n"
                "from dataclasses import dataclass, field\n\n"
                "@dataclass\n"
                "class BlockPool:\n"
                "    num_blocks: int\n"
                "    free_blocks: list[int] = field(init=False)\n"
                "    ref_counts: list[int] = field(init=False)\n\n"
                "    def __post_init__(self) -> None:\n"
                "        self.free_blocks = list(range(self.num_blocks - 1, -1, -1))\n"
                "        self.ref_counts = [0] * self.num_blocks\n\n"
                "    def allocate(self) -> int:\n"
                "        if not self.free_blocks:\n"
                "            raise MemoryError('KV block pool exhausted')\n"
                "        blk = self.free_blocks.pop()\n"
                "        self.ref_counts[blk] = 1\n"
                "        return blk\n\n"
                "    def fork(self, block_ids: list[int]) -> list[int]:\n"
                "        for blk in block_ids:\n"
                "            assert self.ref_counts[blk] > 0\n"
                "            self.ref_counts[blk] += 1\n"
                "        return list(block_ids)\n\n"
                "    def release(self, block_ids: list[int]) -> None:\n"
                "        for blk in block_ids:\n"
                "            self.ref_counts[blk] -= 1\n"
                "            if self.ref_counts[blk] == 0:\n"
                "                self.free_blocks.append(blk)\n"
                "```\n"
            ),
        },
        {
            "id": "code_cpp_lpt_scheduler",
            "text": (
                "```cpp\n"
                "#include <algorithm>\n"
                "#include <cstdint>\n"
                "#include <vector>\n\n"
                "struct TileDesc {\n"
                "  std::int32_t expert_id;\n"
                "  std::int32_t token_offset;\n"
                "  std::int32_t m_len;\n"
                "  std::int32_t n_block;\n"
                "};\n\n"
                "std::vector<TileDesc> build_lpt_tiles(\n"
                "    const std::vector<std::int32_t>& expert_offsets,\n"
                "    std::int32_t tile_m,\n"
                "    std::int32_t num_n_blocks) {\n"
                "  std::vector<TileDesc> tiles;\n"
                "  const std::int32_t num_experts = static_cast<std::int32_t>(expert_offsets.size()) - 1;\n"
                "  for (std::int32_t e = 0; e < num_experts; ++e) {\n"
                "    const std::int32_t start = expert_offsets[e];\n"
                "    const std::int32_t count = expert_offsets[e + 1] - start;\n"
                "    for (std::int32_t m = 0; m < count; m += tile_m) {\n"
                "      const std::int32_t len = std::min(tile_m, count - m);\n"
                "      for (std::int32_t nb = 0; nb < num_n_blocks; ++nb) {\n"
                "        tiles.push_back(TileDesc{e, start + m, len, nb});\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "  std::stable_sort(tiles.begin(), tiles.end(), [](const TileDesc& a, const TileDesc& b) {\n"
                "    return a.m_len > b.m_len;\n"
                "  });\n"
                "  return tiles;\n"
                "}\n"
                "```\n"
            ),
        },
        {
            "id": "code_python_quant_unpack",
            "text": (
                "```python\n"
                "import torch\n\n"
                "def quantize_asymmetric_int4(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n"
                "    x_f32 = x.float()\n"
                "    x_min = x_f32.amin(dim=dim, keepdim=True)\n"
                "    x_max = x_f32.amax(dim=dim, keepdim=True)\n"
                "    scale = torch.clamp((x_max - x_min) / 15.0, min=1e-8)\n"
                "    q = torch.clamp(torch.round((x_f32 - x_min) / scale), 0.0, 15.0)\n"
                "    deq = q * scale + x_min\n"
                "    return deq, scale, x_min\n\n"
                "def relative_rmse(actual: torch.Tensor, ref: torch.Tensor) -> float:\n"
                "    diff = actual.double() - ref.double()\n"
                "    num = torch.sqrt((diff * diff).mean()).item()\n"
                "    den = max(torch.sqrt((ref.double() ** 2).mean()).item(), 1e-8)\n"
                "    return num / den\n"
                "```\n"
            ),
        },
    ],
}


@dataclass
class SubBlockAccumulator:
    total_elements: int = 0
    sum_sq: float = 0.0
    max_abs: float = 0.0
    nonfinite_count: int = 0
    gt_fp16_max_count: int = 0
    p999_samples: list[float] | None = None

    def __post_init__(self) -> None:
        if self.p999_samples is None:
            self.p999_samples = []

    def update(self, tensor: torch.Tensor) -> None:
        if tensor.numel() == 0:
            return
        t = tensor.detach().float()
        finite_mask = torch.isfinite(t)
        nonfinite = int((~finite_mask).sum().item())
        self.nonfinite_count += nonfinite
        self.total_elements += int(t.numel())

        if nonfinite == t.numel():
            return

        abs_t = torch.where(finite_mask, t.abs(), torch.zeros_like(t))
        self.max_abs = max(self.max_abs, float(abs_t.max().item()))
        self.gt_fp16_max_count += int((abs_t > FP16_MAX_FINITE).sum().item())
        self.sum_sq += float((abs_t.double() * abs_t.double()).sum().item())

        # Record per-call 99.9th percentile of |x| cleanly on GPU (bounded memory).
        flat = abs_t.reshape(-1)
        if flat.numel() > 1_000_000:
            stride = max(1, flat.numel() // 500_000)
            flat = flat[::stride]
        k = max(1, min(flat.numel(), int(math.ceil(0.999 * flat.numel()))))
        p999_val = float(torch.kthvalue(flat, k).values.item())
        assert self.p999_samples is not None
        self.p999_samples.append(p999_val)

    def summarize(self) -> dict[str, Any]:
        rms = math.sqrt(self.sum_sq / self.total_elements) if self.total_elements > 0 else 0.0
        p999_max = max(self.p999_samples) if self.p999_samples else 0.0
        return {
            "rms": rms,
            "max_abs": self.max_abs,
            "p999_abs": p999_max,
            "nonfinite_count": self.nonfinite_count,
            "gt_fp16_max_count": self.gt_fp16_max_count,
            "total_elements": self.total_elements,
        }


class SafetensorsShardReader:
    """Memory-mapped single-file or multi-shard safetensors tensor loader."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._handles: dict[Path, Any] = {}
        self._weight_map: dict[str, Path] = {}

        index_path = model_dir / "model.safetensors.index.json"
        single_path = model_dir / "model.safetensors"
        if index_path.is_file():
            raw = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = raw.get("weight_map", {})
            if not weight_map:
                raise ValueError(f"Empty weight_map in {index_path}")
            for name, rel_file in weight_map.items():
                shard_path = (model_dir / rel_file).resolve()
                if not shard_path.is_file():
                    raise FileNotFoundError(f"Missing shard referenced by index: {shard_path}")
                self._weight_map[name] = shard_path
        elif single_path.is_file():
            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    self._weight_map[key] = single_path
        else:
            raise FileNotFoundError(
                f"Neither model.safetensors.index.json nor model.safetensors found in {model_dir}"
            )

    def __enter__(self) -> SafetensorsShardReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._handles.clear()

    def has_tensor(self, name: str) -> bool:
        return name in self._weight_map

    def get_tensor(self, name: str, *, device: str | torch.device = "cpu") -> torch.Tensor:
        if name not in self._weight_map:
            raise KeyError(f"Missing tensor {name!r} in {self.model_dir}")
        shard_path = self._weight_map[name]
        handle = self._handles.get(shard_path)
        if handle is None:
            handle = safe_open(str(shard_path), framework="pt", device="cpu")
            self._handles[shard_path] = handle
        t = handle.get_tensor(name)
        if str(device) != "cpu":
            t = t.to(device=device, non_blocking=False)
        return t


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    in_dtype = x.dtype
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return weight * (xf * inv_rms).to(in_dtype)


def _apply_neox_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies NeoX-style rotary embeddings to `q, k` of shape `[1, n_heads, seq_len, head_dim]`."""
    seq_len = q.shape[2]
    head_dim = q.shape[3]
    half_dim = head_dim // 2
    device = q.device

    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float64) / head_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float64)
    freqs = torch.outer(positions, inv_freq)  # [S, half_dim]
    cos = torch.cos(freqs).to(dtype=torch.float32)[None, None, :, :]
    sin = torch.sin(freqs).to(dtype=torch.float32)[None, None, :, :]

    def _rotate(t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        x1 = tf[..., :half_dim]
        x2 = tf[..., half_dim:]
        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        return torch.cat((out1, out2), dim=-1).to(t.dtype)

    return _rotate(q), _rotate(k)


def _check_weight_bf16_to_fp16(
    weights: dict[str, torch.Tensor],
) -> dict[str, Any]:
    max_abs = 0.0
    overflow_count = 0
    nonfinite_count = 0
    subnormal_count = 0
    total_elems = 0
    for t in weights.values():
        tf = t.detach().float()
        total_elems += int(tf.numel())
        finite_mask = torch.isfinite(tf)
        nonfinite_count += int((~finite_mask).sum().item())
        abs_t = torch.where(finite_mask, tf.abs(), torch.zeros_like(tf))
        max_abs = max(max_abs, float(abs_t.max().item()))
        overflow_count += int((abs_t > FP16_MAX_FINITE).sum().item())
        subnormal_count += int(((abs_t > 0.0) & (abs_t < FP16_MIN_NORMAL)).sum().item())
    return {
        "total_elements": total_elems,
        "max_abs": max_abs,
        "overflow_gt_fp16_max": overflow_count,
        "nonfinite_count": nonfinite_count,
        "subnormal_count": subnormal_count,
    }


def _compute_kv_outlier_metrics(
    per_prompt_tensors: list[torch.Tensor],
) -> dict[str, float]:
    """Computes channel-wise vs. token-wise outlier ratios and simulated INT4 quant errors.

    Each item in `per_prompt_tensors` has shape `[seq_len, num_kv_heads, head_dim]` (CPU FP32).
    """
    concat = torch.cat(per_prompt_tensors, dim=0).float()  # [T_all, H_kv, D]
    eps = 1e-8

    # 1) Channel-wise stats across tokens (dim=0): shape [H_kv, D]
    chan_rms = torch.sqrt((concat * concat).mean(dim=0))
    chan_max = concat.abs().amax(dim=0)
    chan_rms_ratio = chan_rms.amax(dim=-1) / torch.clamp(chan_rms.median(dim=-1).values, min=eps)
    chan_max_ratio = chan_max.amax(dim=-1) / torch.clamp(chan_max.median(dim=-1).values, min=eps)

    # 2) Token-wise stats across channels (dim=-1): shape [T_all, H_kv]
    tok_rms = torch.sqrt((concat * concat).mean(dim=-1))
    tok_max = concat.abs().amax(dim=-1)
    tok_rms_ratio = tok_rms.amax(dim=0) / torch.clamp(tok_rms.median(dim=0).values, min=eps)
    tok_max_ratio = tok_max.amax(dim=0) / torch.clamp(tok_max.median(dim=0).values, min=eps)

    # 3) Per-sequence asymmetric dynamic range & simulated 4-bit (0..15) quantization error
    #    Evaluated per prompt (matching real per-sequence KV cache quantization in D4.4).
    chan_ranges: list[float] = []
    tok_ranges: list[float] = []
    chan_sq_err = 0.0
    tok_sq_err = 0.0
    ref_sq_sum = 0.0

    for seq_t in per_prompt_tensors:
        x = seq_t.float()  # [S, H_kv, D]
        ref_sq_sum += float((x.double() * x.double()).sum().item())

        # Per-channel asymmetric INT4 (along token axis dim=0, per head & channel)
        c_min = x.amin(dim=0, keepdim=True)
        c_max = x.amax(dim=0, keepdim=True)
        c_range = c_max - c_min
        chan_ranges.append(float(c_range.mean().item()))
        c_scale = torch.clamp(c_range / 15.0, min=eps)
        c_deq = torch.clamp(torch.round((x - c_min) / c_scale), 0.0, 15.0) * c_scale + c_min
        chan_sq_err += float(((c_deq.double() - x.double()) ** 2).sum().item())

        # Per-token asymmetric INT4 (along channel axis dim=-1, per token & head)
        t_min = x.amin(dim=-1, keepdim=True)
        t_max = x.amax(dim=-1, keepdim=True)
        t_range = t_max - t_min
        tok_ranges.append(float(t_range.mean().item()))
        t_scale = torch.clamp(t_range / 15.0, min=eps)
        t_deq = torch.clamp(torch.round((x - t_min) / t_scale), 0.0, 15.0) * t_scale + t_min
        tok_sq_err += float(((t_deq.double() - x.double()) ** 2).sum().item())

    denom = math.sqrt(max(ref_sq_sum, eps))
    int4_chan_rel_rmse = math.sqrt(chan_sq_err) / denom
    int4_tok_rel_rmse = math.sqrt(tok_sq_err) / denom
    mean_c_range = sum(chan_ranges) / max(len(chan_ranges), 1)
    mean_t_range = sum(tok_ranges) / max(len(tok_ranges), 1)

    return {
        "channel_rms_max_over_median_mean": float(chan_rms_ratio.mean().item()),
        "channel_rms_max_over_median_max": float(chan_rms_ratio.max().item()),
        "channel_maxabs_max_over_median_mean": float(chan_max_ratio.mean().item()),
        "channel_maxabs_max_over_median_max": float(chan_max_ratio.max().item()),
        "token_rms_max_over_median_mean": float(tok_rms_ratio.mean().item()),
        "token_rms_max_over_median_max": float(tok_rms_ratio.max().item()),
        "token_maxabs_max_over_median_mean": float(tok_max_ratio.mean().item()),
        "token_maxabs_max_over_median_max": float(tok_max_ratio.max().item()),
        "mean_asym_range_per_channel": mean_c_range,
        "mean_asym_range_per_token": mean_t_range,
        "asym_range_tok_over_chan": mean_t_range / max(mean_c_range, eps),
        "int4_per_channel_rel_rmse": int4_chan_rel_rmse,
        "int4_per_token_rel_rmse": int4_tok_rel_rmse,
        "int4_err_tok_over_chan": int4_tok_rel_rmse / max(int4_chan_rel_rmse, eps),
    }


def _summarize_routing_histogram(counts: list[int], num_tokens: int) -> dict[str, Any]:
    num_experts = len(counts)
    total_assign = sum(counts)
    busy = sum(1 for c in counts if c > 0)
    tallest = max(counts) if counts else 0
    mean_load = (total_assign / num_experts) if num_experts > 0 else 0.0
    skew = (tallest / mean_load) if mean_load > 0.0 else 0.0
    cold_lt_10pct = sum(1 for c in counts if c < 0.1 * mean_load)
    cold_lt_1pct = sum(1 for c in counts if c < 0.01 * mean_load)
    zero_experts = sum(1 for c in counts if c == 0)

    # Normalized Shannon entropy in [0, 1] (1.0 = perfectly uniform)
    entropy = 0.0
    if total_assign > 0 and num_experts > 1:
        for c in counts:
            if c > 0:
                p = c / total_assign
                entropy -= p * math.log(p)
        norm_entropy = entropy / math.log(num_experts)
    else:
        norm_entropy = 0.0

    # Gini coefficient in [0, 1] (0.0 = perfectly uniform)
    if total_assign > 0 and num_experts > 0:
        sorted_c = sorted(counts)
        weighted_sum = sum((i + 1) * c for i, c in enumerate(sorted_c))
        gini = (2.0 * weighted_sum) / (num_experts * total_assign) - (num_experts + 1.0) / num_experts
    else:
        gini = 0.0

    return {
        "routed_tokens": num_tokens,
        "total_assignments": total_assign,
        "busy_experts": busy,
        "zero_experts": zero_experts,
        "cold_experts_lt_10pct_mean": cold_lt_10pct,
        "cold_experts_lt_1pct_mean": cold_lt_1pct,
        "tallest_bucket": tallest,
        "mean_bucket": mean_load,
        "tallest_over_mean_skew": skew,
        "normalized_entropy": norm_entropy,
        "gini": gini,
        "expert_counts": counts,
    }


def _compute_batch_regime_stats(
    topk_ids_all: torch.Tensor,
    num_experts: int,
    batch_sizes: tuple[int, ...] = (1, 4, 8, 16, 32, 64),
) -> dict[str, dict[str, float]]:
    """Chunks real token routing assignments into batches of size B to measure busy_experts/tallest."""
    total_tokens = int(topk_ids_all.shape[0])
    out: dict[str, dict[str, float]] = {}
    for b in batch_sizes:
        n_chunks = total_tokens // b
        if n_chunks == 0:
            continue
        busy_list: list[int] = []
        tallest_list: list[int] = []
        for idx in range(n_chunks):
            chunk = topk_ids_all[idx * b : (idx + 1) * b].reshape(-1)
            hist = torch.bincount(chunk, minlength=num_experts)
            busy_list.append(int((hist > 0).sum().item()))
            tallest_list.append(int(hist.max().item()))
        busy_sorted = sorted(busy_list)
        tallest_sorted = sorted(tallest_list)
        p95_idx = min(len(busy_sorted) - 1, int(math.floor(0.95 * (len(busy_sorted) - 1))))
        out[str(b)] = {
            "num_windows": float(n_chunks),
            "busy_mean": sum(busy_list) / len(busy_list),
            "busy_median": float(busy_sorted[len(busy_sorted) // 2]),
            "busy_p95": float(busy_sorted[p95_idx]),
            "tallest_mean": sum(tallest_list) / len(tallest_list),
            "tallest_median": float(tallest_sorted[len(tallest_sorted) // 2]),
            "tallest_p95": float(tallest_sorted[p95_idx]),
        }
    return out


def _load_layer_weights(
    reader: SafetensorsShardReader,
    config: ModelConfig,
    layer_idx: int,
    is_moe: bool,
    *,
    device: str,
) -> dict[str, torch.Tensor]:
    prefix = f"model.layers.{layer_idx}."
    names = [
        prefix + "input_layernorm.weight",
        prefix + "post_attention_layernorm.weight",
        prefix + "self_attn.q_proj.weight",
        prefix + "self_attn.k_proj.weight",
        prefix + "self_attn.v_proj.weight",
        prefix + "self_attn.o_proj.weight",
        prefix + "self_attn.q_norm.weight",
        prefix + "self_attn.k_norm.weight",
    ]
    for opt_bias in (
        prefix + "self_attn.q_proj.bias",
        prefix + "self_attn.k_proj.bias",
        prefix + "self_attn.v_proj.bias",
        prefix + "self_attn.o_proj.bias",
    ):
        if config.attention_bias or reader.has_tensor(opt_bias):
            names.append(opt_bias)

    if is_moe:
        names.append(prefix + "mlp.gate.weight")
        for e in range(config.num_experts):
            ep = f"{prefix}mlp.experts.{e}."
            names.append(ep + "gate_proj.weight")
            names.append(ep + "up_proj.weight")
            names.append(ep + "down_proj.weight")
    else:
        names.append(prefix + "mlp.gate_proj.weight")
        names.append(prefix + "mlp.up_proj.weight")
        names.append(prefix + "mlp.down_proj.weight")

    return {name: reader.get_tensor(name, device=device) for name in names}


@torch.inference_mode()
def _forward_single_layer(
    hidden: torch.Tensor,
    weights: dict[str, torch.Tensor],
    config: ModelConfig,
    layer_idx: int,
    is_moe: bool,
    accum: dict[str, SubBlockAccumulator],
    *,
    collect_kv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Runs one decoder layer on `[1, S, H]` and records per-sub-block activation stats."""
    prefix = f"model.layers.{layer_idx}."
    bsz, seq_len, hidden_size = hidden.shape
    assert bsz == 1

    # 1) Input RMSNorm
    norm1 = _rms_norm(hidden, weights[prefix + "input_layernorm.weight"], config.rms_norm_eps)
    accum["input_norm"].update(norm1)

    # 2) Q, K, V projections
    q = F.linear(
        norm1,
        weights[prefix + "self_attn.q_proj.weight"],
        weights.get(prefix + "self_attn.q_proj.bias"),
    )
    k = F.linear(
        norm1,
        weights[prefix + "self_attn.k_proj.weight"],
        weights.get(prefix + "self_attn.k_proj.bias"),
    )
    v = F.linear(
        norm1,
        weights[prefix + "self_attn.v_proj.weight"],
        weights.get(prefix + "self_attn.v_proj.bias"),
    )
    accum["q_proj"].update(q)
    accum["k_proj"].update(k)
    accum["v_proj"].update(v)

    # 3) QK-Norm (OLMoE full-width vs Qwen3-MoE per-head)
    if config.qk_norm_per_head:
        q = q.view(bsz, seq_len, config.num_attention_heads, config.head_dim)
        k = k.view(bsz, seq_len, config.num_key_value_heads, config.head_dim)
        q = _rms_norm(q, weights[prefix + "self_attn.q_norm.weight"], config.rms_norm_eps)
        k = _rms_norm(k, weights[prefix + "self_attn.k_norm.weight"], config.rms_norm_eps)
        accum["q_norm"].update(q)
        accum["k_norm"].update(k)
        q_heads = q.transpose(1, 2)  # [1, n_q, S, d]
        k_heads = k.transpose(1, 2)  # [1, n_kv, S, d]
    else:
        q = _rms_norm(q, weights[prefix + "self_attn.q_norm.weight"], config.rms_norm_eps)
        k = _rms_norm(k, weights[prefix + "self_attn.k_norm.weight"], config.rms_norm_eps)
        accum["q_norm"].update(q)
        accum["k_norm"].update(k)
        q_heads = q.view(bsz, seq_len, config.num_attention_heads, config.head_dim).transpose(1, 2)
        k_heads = k.view(bsz, seq_len, config.num_key_value_heads, config.head_dim).transpose(1, 2)

    v_heads = v.view(bsz, seq_len, config.num_key_value_heads, config.head_dim).transpose(1, 2)

    k_pre_rope_cpu = k_heads[0].transpose(0, 1).detach().float().cpu() if collect_kv else None

    # 4) NeoX RoPE
    q_heads, k_heads = _apply_neox_rope(q_heads, k_heads, config.rope_theta)

    kv_tuple = None
    if collect_kv:
        assert k_pre_rope_cpu is not None
        k_post_rope_cpu = k_heads[0].transpose(0, 1).detach().float().cpu()  # [S, n_kv, d]
        v_cpu = v_heads[0].transpose(0, 1).detach().float().cpu()
        kv_tuple = (k_pre_rope_cpu, k_post_rope_cpu, v_cpu)

    # 5) Causal SDPA (with GQA repeat when needed)
    if config.gqa_group_size > 1:
        k_attn = k_heads.repeat_interleave(config.gqa_group_size, dim=1)
        v_attn = v_heads.repeat_interleave(config.gqa_group_size, dim=1)
    else:
        k_attn = k_heads
        v_attn = v_heads

    attn_out = F.scaled_dot_product_attention(q_heads, k_attn, v_attn, is_causal=(seq_len > 1))
    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, config.q_dim)
    accum["attn_out"].update(attn_out)

    # 6) Output projection + residual
    o_out = F.linear(
        attn_out,
        weights[prefix + "self_attn.o_proj.weight"],
        weights.get(prefix + "self_attn.o_proj.bias"),
    )
    accum["o_proj"].update(o_out)

    h = hidden + o_out
    accum["post_attn_residual"].update(h)

    # 7) Post-attention RMSNorm
    norm2 = _rms_norm(h, weights[prefix + "post_attention_layernorm.weight"], config.rms_norm_eps)
    accum["post_attn_norm"].update(norm2)

    # 8) Sparse-MoE or Dense MLP
    topk_ids_cpu: torch.Tensor | None = None
    if is_moe:
        x_flat = norm2.view(-1, hidden_size)
        router_logits = F.linear(x_flat, weights[prefix + "mlp.gate.weight"])
        accum["router_logits"].update(router_logits)

        probs = F.softmax(router_logits.float(), dim=-1)
        sorted_probs, sorted_ids = torch.sort(probs, dim=-1, descending=True, stable=True)
        topk_w = sorted_probs[:, : config.num_experts_per_tok]
        topk_ids = sorted_ids[:, : config.num_experts_per_tok]
        if config.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        topk_w = topk_w.to(x_flat.dtype)
        topk_ids_cpu = topk_ids.detach().to(dtype=torch.int64, device="cpu")

        moe_out = torch.zeros_like(x_flat)
        for e in range(config.num_experts):
            mask = topk_ids == e
            if not mask.any():
                continue
            tok_idx, slot_idx = torch.where(mask)
            x_e = x_flat[tok_idx]
            ep = f"{prefix}mlp.experts.{e}."
            g = F.linear(x_e, weights[ep + "gate_proj.weight"])
            u = F.linear(x_e, weights[ep + "up_proj.weight"])
            act = F.silu(g) * u
            accum["moe_swiglu"].update(act)
            d = F.linear(act, weights[ep + "down_proj.weight"])
            w_e = topk_w[tok_idx, slot_idx].unsqueeze(-1)
            moe_out.index_add_(0, tok_idx, (d * w_e).to(moe_out.dtype))

        mlp_out = moe_out.view(bsz, seq_len, hidden_size)
        accum["moe_out"].update(mlp_out)
    else:
        g = F.linear(norm2, weights[prefix + "mlp.gate_proj.weight"])
        u = F.linear(norm2, weights[prefix + "mlp.up_proj.weight"])
        act = F.silu(g) * u
        accum["moe_swiglu"].update(act)
        mlp_out = F.linear(act, weights[prefix + "mlp.down_proj.weight"])
        accum["moe_out"].update(mlp_out)

    layer_out = h + mlp_out
    accum["layer_out"].update(layer_out)
    return layer_out, topk_ids_cpu, kv_tuple


def _is_moe_layer(raw_cfg: dict[str, Any], config: ModelConfig, layer_idx: int) -> bool:
    mlp_only = raw_cfg.get("mlp_only_layers") or []
    if layer_idx in mlp_only:
        return False
    return config.decoder_sparse_step > 0 and ((layer_idx + 1) % config.decoder_sparse_step == 0)


def _new_layer_accumulators() -> dict[str, SubBlockAccumulator]:
    names = (
        "input_norm",
        "q_proj",
        "k_proj",
        "v_proj",
        "q_norm",
        "k_norm",
        "attn_out",
        "o_proj",
        "post_attn_residual",
        "post_attn_norm",
        "router_logits",
        "moe_swiglu",
        "moe_out",
        "layer_out",
    )
    return {name: SubBlockAccumulator() for name in names}


def _tokenize_prompts(
    prompts_by_domain: dict[str, list[dict[str, str]]],
    tokenizer: Any | None,
    vocab_size: int,
    max_seq_len: int,
    synthetic_seq_len: int = 32,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seed = 2026
    for domain, entries in prompts_by_domain.items():
        for entry in entries:
            if tokenizer is not None:
                ids = tokenizer.encode(entry["text"], add_special_tokens=True)
                ids = [int(x) for x in ids[:max_seq_len]]
            else:
                gen = torch.Generator(device="cpu").manual_seed(seed)
                seed += 1
                ids = (
                    torch.randint(0, vocab_size, (min(synthetic_seq_len, max_seq_len),), generator=gen)
                    .tolist()
                )
            if not ids:
                raise ValueError(f"Prompt {entry['id']!r} encoded to 0 tokens")
            items.append({"domain": domain, "id": entry["id"], "token_ids": ids})
    return items


@torch.inference_mode()
def run_streaming_audit(
    model_dir: str | Path,
    *,
    model_label: str | None = None,
    prompts_by_domain: dict[str, list[dict[str, str]]] | None = None,
    tokenized_prompts: list[dict[str, Any]] | None = None,
    device: str = "cuda",
    max_seq_len: int = 512,
    use_tokenizer: bool = True,
    include_last_logits: bool = False,
) -> dict[str, Any]:
    """Runs the layer-by-layer streaming BF16-vs-FP16 / routing / KV-outlier diagnostic audit."""
    t_start = time.perf_counter()
    model_path = Path(model_dir)
    raw_cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    config = load_model_config(model_path)

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for audit_real_model, but CUDA is unavailable")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    if tokenized_prompts is None:
        tokenizer = AutoTokenizer.from_pretrained(str(model_path)) if use_tokenizer else None
        prompt_items = _tokenize_prompts(
            prompts_by_domain or DEFAULT_PROMPTS,
            tokenizer,
            config.vocab_size,
            max_seq_len=max_seq_len,
        )
    else:
        prompt_items = tokenized_prompts

    total_tokens = sum(len(p["token_ids"]) for p in prompt_items)
    domain_names = sorted({p["domain"] for p in prompt_items})
    tokens_by_domain = {
        d: sum(len(p["token_ids"]) for p in prompt_items if p["domain"] == d) for d in domain_names
    }

    with SafetensorsShardReader(model_path) as reader:
        # 1) Stream `embed_tokens`
        embed_w_raw = reader.get_tensor("model.embed_tokens.weight", device=device)
        embed_w_stats = _check_weight_bf16_to_fp16({"model.embed_tokens.weight": embed_w_raw})
        embed_w_bf16 = embed_w_raw.to(dtype=torch.bfloat16)
        embed_w_fp16 = embed_w_raw.to(dtype=torch.float16)
        del embed_w_raw

        embed_bf16_acc = SubBlockAccumulator()
        embed_fp16_acc = SubBlockAccumulator()
        h_bf16_list: list[torch.Tensor] = []
        h_fp16_list: list[torch.Tensor] = []

        for p in prompt_items:
            ids_t = torch.tensor([p["token_ids"]], dtype=torch.long, device=device)
            eb = F.embedding(ids_t, embed_w_bf16)
            ef = F.embedding(ids_t, embed_w_fp16)
            embed_bf16_acc.update(eb)
            embed_fp16_acc.update(ef)
            h_bf16_list.append(eb.cpu())
            h_fp16_list.append(ef.cpu())

        del embed_w_bf16, embed_w_fp16
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        # 2) Stream decoder layers 0 .. L-1 one at a time
        layer_reports: list[dict[str, Any]] = []
        global_weight_overflows = embed_w_stats["overflow_gt_fp16_max"]
        global_weight_nonfinite = embed_w_stats["nonfinite_count"]
        global_weight_max_abs = embed_w_stats["max_abs"]
        global_weight_subnormals = embed_w_stats["subnormal_count"]

        for l_idx in range(config.num_hidden_layers):
            is_moe = _is_moe_layer(raw_cfg, config, l_idx)
            raw_layer_w = _load_layer_weights(reader, config, l_idx, is_moe, device=device)
            w_stats = _check_weight_bf16_to_fp16(raw_layer_w)
            global_weight_overflows += w_stats["overflow_gt_fp16_max"]
            global_weight_nonfinite += w_stats["nonfinite_count"]
            global_weight_max_abs = max(global_weight_max_abs, w_stats["max_abs"])
            global_weight_subnormals += w_stats["subnormal_count"]

            # 2a) BF16 pass (reference activation peaks, real routing histograms, K/V outliers)
            bf16_w = {k: v.to(dtype=torch.bfloat16) for k, v in raw_layer_w.items()}
            bf16_acc = _new_layer_accumulators()
            next_h_bf16: list[torch.Tensor] = []
            bf16_topk_per_prompt: list[torch.Tensor] = []
            k_pre_list: list[torch.Tensor] = []
            k_post_list: list[torch.Tensor] = []
            v_list: list[torch.Tensor] = []

            for p_idx in range(len(prompt_items)):
                h_in = h_bf16_list[p_idx].to(device=device, dtype=torch.bfloat16)
                h_out, topk_ids, kv_tuple = _forward_single_layer(
                    h_in, bf16_w, config, l_idx, is_moe, bf16_acc, collect_kv=True
                )
                next_h_bf16.append(h_out.cpu())
                if topk_ids is not None:
                    bf16_topk_per_prompt.append(topk_ids)
                assert kv_tuple is not None
                k_pre_list.append(kv_tuple[0])
                k_post_list.append(kv_tuple[1])
                v_list.append(kv_tuple[2])

            del bf16_w
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

            # 2b) FP16 pass (activation peaks, overflow check, BF16-vs-FP16 drift & router agree)
            fp16_w = {k: v.to(dtype=torch.float16) for k, v in raw_layer_w.items()}
            del raw_layer_w
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

            fp16_acc = _new_layer_accumulators()
            next_h_fp16: list[torch.Tensor] = []
            fp16_topk_per_prompt: list[torch.Tensor] = []

            for p_idx in range(len(prompt_items)):
                h_in = h_fp16_list[p_idx].to(device=device, dtype=torch.float16)
                h_out, topk_ids, _ = _forward_single_layer(
                    h_in, fp16_w, config, l_idx, is_moe, fp16_acc, collect_kv=False
                )
                next_h_fp16.append(h_out.cpu())
                if topk_ids is not None:
                    fp16_topk_per_prompt.append(topk_ids)

            del fp16_w
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            gc.collect()

            h_bf16_list = next_h_bf16
            h_fp16_list = next_h_fp16

            # Compare BF16 vs FP16 layer outputs across all tokens
            cat_bf16 = torch.cat([x[0] for x in h_bf16_list], dim=0)
            cat_fp16 = torch.cat([x[0] for x in h_fp16_list], dim=0)
            layer_parity = compute_parity(cat_fp16, cat_bf16)

            # Routing histograms & BF16-vs-FP16 router agreement
            routing_report: dict[str, Any] | None = None
            if is_moe:
                all_bf16_topk = torch.cat(bf16_topk_per_prompt, dim=0)  # [T_all, k]
                all_fp16_topk = torch.cat(fp16_topk_per_prompt, dim=0)

                # Per-domain and combined counts
                by_domain: dict[str, Any] = {}
                for dom in domain_names:
                    dom_chunks = [
                        bf16_topk_per_prompt[i]
                        for i, p in enumerate(prompt_items)
                        if p["domain"] == dom
                    ]
                    dom_cat = torch.cat(dom_chunks, dim=0)
                    dom_counts = torch.bincount(
                        dom_cat.reshape(-1), minlength=config.num_experts
                    ).tolist()
                    by_domain[dom] = _summarize_routing_histogram(dom_counts, int(dom_cat.shape[0]))

                all_counts = torch.bincount(
                    all_bf16_topk.reshape(-1), minlength=config.num_experts
                ).tolist()
                combined_hist = _summarize_routing_histogram(all_counts, int(all_bf16_topk.shape[0]))

                # Exact top-1 match & top-k set overlap between BF16 and FP16 streams
                top1_match = float((all_bf16_topk[:, 0] == all_fp16_topk[:, 0]).float().mean().item())
                bf16_oh = F.one_hot(all_bf16_topk, num_classes=config.num_experts).sum(dim=1) > 0
                fp16_oh = F.one_hot(all_fp16_topk, num_classes=config.num_experts).sum(dim=1) > 0
                set_overlap = float(
                    ((bf16_oh & fp16_oh).sum(dim=-1).float() / float(config.num_experts_per_tok))
                    .mean()
                    .item()
                )

                routing_report = {
                    "all": combined_hist,
                    "by_domain": by_domain,
                    "batch_regimes": _compute_batch_regime_stats(all_bf16_topk, config.num_experts),
                    "bf16_vs_fp16_top1_match": top1_match,
                    "bf16_vs_fp16_topk_set_overlap": set_overlap,
                }

            kv_report = {
                "k_pre_rope": _compute_kv_outlier_metrics(k_pre_list),
                "k_post_rope": _compute_kv_outlier_metrics(k_post_list),
                "v": _compute_kv_outlier_metrics(v_list),
            }

            layer_reports.append(
                {
                    "layer": l_idx,
                    "is_moe": is_moe,
                    "weights_bf16_to_fp16": w_stats,
                    "activations_bf16": {k: v.summarize() for k, v in bf16_acc.items()},
                    "activations_fp16": {k: v.summarize() for k, v in fp16_acc.items()},
                    "bf16_vs_fp16_layer_out": {
                        "all_finite": layer_parity.all_finite,
                        "cosine_sim": layer_parity.cosine_sim,
                        "max_token_rel_rmse": layer_parity.max_token_rel_rmse,
                        "max_abs_err": layer_parity.max_abs_err,
                        "rmse": layer_parity.rmse,
                    },
                    "routing": routing_report,
                    "kv_outliers": kv_report,
                }
            )

        # 3) Stream final RMSNorm + `lm_head`
        norm_w_raw = reader.get_tensor("model.norm.weight", device=device)
        lm_name = "model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight"
        lm_w_raw = reader.get_tensor(lm_name, device=device)
        head_w_stats = _check_weight_bf16_to_fp16(
            {"model.norm.weight": norm_w_raw, lm_name: lm_w_raw}
        )
        global_weight_overflows += head_w_stats["overflow_gt_fp16_max"]
        global_weight_nonfinite += head_w_stats["nonfinite_count"]
        global_weight_max_abs = max(global_weight_max_abs, head_w_stats["max_abs"])
        global_weight_subnormals += head_w_stats["subnormal_count"]

        norm_w_bf16 = norm_w_raw.to(dtype=torch.bfloat16)
        lm_w_bf16 = lm_w_raw.to(dtype=torch.bfloat16)
        norm_w_fp16 = norm_w_raw.to(dtype=torch.float16)
        lm_w_fp16 = lm_w_raw.to(dtype=torch.float16)
        del norm_w_raw, lm_w_raw

        final_norm_bf16_acc = SubBlockAccumulator()
        final_norm_fp16_acc = SubBlockAccumulator()
        logits_bf16_acc = SubBlockAccumulator()
        logits_fp16_acc = SubBlockAccumulator()

        last_logits_bf16: list[torch.Tensor] = []
        last_logits_fp16: list[torch.Tensor] = []
        next_token_matches = 0
        prompt_next_tokens: list[dict[str, Any]] = []

        for p_idx, p in enumerate(prompt_items):
            hb = h_bf16_list[p_idx].to(device=device, dtype=torch.bfloat16)
            hf = h_fp16_list[p_idx].to(device=device, dtype=torch.float16)

            nb = _rms_norm(hb, norm_w_bf16, config.rms_norm_eps)
            nf = _rms_norm(hf, norm_w_fp16, config.rms_norm_eps)
            final_norm_bf16_acc.update(nb)
            final_norm_fp16_acc.update(nf)

            # Evaluate next-token logits on the final token of each prompt (keeps VRAM tiny)
            lb = F.linear(nb[:, -1:, :], lm_w_bf16)
            lf = F.linear(nf[:, -1:, :], lm_w_fp16)
            logits_bf16_acc.update(lb)
            logits_fp16_acc.update(lf)

            lb_1d = lb[0, 0].detach().float().cpu()
            lf_1d = lf[0, 0].detach().float().cpu()
            last_logits_bf16.append(lb_1d)
            last_logits_fp16.append(lf_1d)

            top2_b = torch.topk(lb_1d, k=2)
            top2_f = torch.topk(lf_1d, k=2)
            b_id = int(top2_b.indices[0].item())
            f_id = int(top2_f.indices[0].item())
            if b_id == f_id:
                next_token_matches += 1
            prompt_next_tokens.append(
                {
                    "id": p["id"],
                    "domain": p["domain"],
                    "seq_len": len(p["token_ids"]),
                    "bf16_top1": b_id,
                    "bf16_margin": float((top2_b.values[0] - top2_b.values[1]).item()),
                    "fp16_top1": f_id,
                    "fp16_margin": float((top2_f.values[0] - top2_f.values[1]).item()),
                    "match": b_id == f_id,
                }
            )

        del norm_w_bf16, lm_w_bf16, norm_w_fp16, lm_w_fp16
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    logits_parity = compute_parity(
        torch.stack(last_logits_fp16, dim=0),
        torch.stack(last_logits_bf16, dim=0),
        compute_kl=True,
    )

    peak_vram_mib = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if device.startswith("cuda") else 0.0
    )
    elapsed_sec = time.perf_counter() - t_start

    # Compute global summaries across layers
    global_bf16_max_abs = max(
        embed_bf16_acc.max_abs,
        final_norm_bf16_acc.max_abs,
        logits_bf16_acc.max_abs,
        max(
            max(sub["max_abs"] for sub in lr["activations_bf16"].values())
            for lr in layer_reports
        ),
    )
    global_fp16_max_abs = max(
        embed_fp16_acc.max_abs,
        final_norm_fp16_acc.max_abs,
        logits_fp16_acc.max_abs,
        max(
            max(sub["max_abs"] for sub in lr["activations_fp16"].values())
            for lr in layer_reports
        ),
    )
    global_fp16_nonfinite = (
        embed_fp16_acc.nonfinite_count
        + final_norm_fp16_acc.nonfinite_count
        + logits_fp16_acc.nonfinite_count
        + sum(
            sum(sub["nonfinite_count"] for sub in lr["activations_fp16"].values())
            for lr in layer_reports
        )
    )
    global_bf16_gt_fp16_max = (
        embed_bf16_acc.gt_fp16_max_count
        + final_norm_bf16_acc.gt_fp16_max_count
        + logits_bf16_acc.gt_fp16_max_count
        + sum(
            sum(sub["gt_fp16_max_count"] for sub in lr["activations_bf16"].values())
            for lr in layer_reports
        )
    )

    result: dict[str, Any] = {
        "model_label": model_label or model_path.name,
        "model_type": config.model_type,
        "config": {
            "num_hidden_layers": config.num_hidden_layers,
            "hidden_size": config.hidden_size,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "num_experts": config.num_experts,
            "num_experts_per_tok": config.num_experts_per_tok,
            "moe_intermediate_size": config.moe_intermediate_size,
            "vocab_size": config.vocab_size,
            "norm_topk_prob": config.norm_topk_prob,
            "qk_norm_per_head": config.qk_norm_per_head,
            "tie_word_embeddings": config.tie_word_embeddings,
        },
        "runtime": {
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
            "peak_vram_mib": peak_vram_mib,
            "elapsed_sec": elapsed_sec,
            "num_prompts": len(prompt_items),
            "total_tokens": total_tokens,
            "tokens_by_domain": tokens_by_domain,
        },
        "summary": {
            "weights_max_abs": global_weight_max_abs,
            "weights_overflow_gt_fp16_max": global_weight_overflows,
            "weights_nonfinite": global_weight_nonfinite,
            "weights_subnormal_count": global_weight_subnormals,
            "bf16_global_max_abs": global_bf16_max_abs,
            "bf16_global_gt_fp16_max_count": global_bf16_gt_fp16_max,
            "fp16_global_max_abs": global_fp16_max_abs,
            "fp16_global_nonfinite_count": global_fp16_nonfinite,
            "final_logits_bf16_vs_fp16": {
                "all_finite": logits_parity.all_finite,
                "cosine_sim": logits_parity.cosine_sim,
                "max_token_rel_rmse": logits_parity.max_token_rel_rmse,
                "max_abs_err": logits_parity.max_abs_err,
                "kl_div": logits_parity.kl_div,
                "next_token_greedy_match_rate": next_token_matches / max(len(prompt_items), 1),
                "next_token_matches": next_token_matches,
                "num_prompts": len(prompt_items),
            },
        },
        "embed_out": {
            "bf16": embed_bf16_acc.summarize(),
            "fp16": embed_fp16_acc.summarize(),
        },
        "final_norm_out": {
            "bf16": final_norm_bf16_acc.summarize(),
            "fp16": final_norm_fp16_acc.summarize(),
        },
        "logits_out": {
            "bf16": logits_bf16_acc.summarize(),
            "fp16": logits_fp16_acc.summarize(),
        },
        "prompt_next_tokens": prompt_next_tokens,
        "layers": layer_reports,
    }
    if include_last_logits:
        result["last_logits_bf16"] = torch.stack(last_logits_bf16, dim=0)
        result["last_logits_fp16"] = torch.stack(last_logits_fp16, dim=0)
    return result


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Layer-by-layer streaming BF16/FP16, routing, and KV outlier diagnostic audit."
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
        help="Path to local Hugging Face checkpoint directory (config.json + safetensors)",
    )
    parser.add_argument(
        "--model-label",
        default=None,
        help="Human-readable checkpoint label stored in JSON metadata (defaults to directory name)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path to save full JSON diagnostic report",
    )
    parser.add_argument(
        "--prompts-json",
        type=Path,
        default=None,
        help="Optional JSON file mapping domain -> list of {id, text} prompt entries",
    )
    parser.add_argument("--device", default="cuda", help="Execution device (default: cuda)")
    parser.add_argument("--max-seq-len", type=int, default=512, help="Max tokens per prompt")
    parser.add_argument(
        "--no-tokenizer",
        action="store_true",
        help="Use deterministic synthetic token IDs instead of loading a tokenizer (for mini-models)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    prompts = None
    if args.prompts_json is not None:
        prompts = json.loads(args.prompts_json.read_text(encoding="utf-8"))

    report = run_streaming_audit(
        args.model_dir,
        model_label=args.model_label,
        prompts_by_domain=prompts,
        device=args.device,
        max_seq_len=args.max_seq_len,
        use_tokenizer=not args.no_tokenizer,
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    r = report["runtime"]
    fl = s["final_logits_bf16_vs_fp16"]
    print(
        f"Audit complete: model={report['model_type']} layers={report['config']['num_hidden_layers']} "
        f"tokens={r['total_tokens']} peak_vram={r['peak_vram_mib']:.1f} MiB "
        f"elapsed={r['elapsed_sec']:.1f}s"
    )
    print(
        f"  Weights: max|w|={s['weights_max_abs']:.4f}, >65504={s['weights_overflow_gt_fp16_max']}, "
        f"nonfinite={s['weights_nonfinite']}, subnormals={s['weights_subnormal_count']}"
    )
    print(
        f"  Activations: BF16 max|x|={s['bf16_global_max_abs']:.2f} (>65504={s['bf16_global_gt_fp16_max_count']}), "
        f"FP16 max|x|={s['fp16_global_max_abs']:.2f} (nonfinite={s['fp16_global_nonfinite_count']})"
    )
    print(
        f"  Final logits (FP16 vs BF16): cos={fl['cosine_sim']:.6f}, "
        f"rel_rmse={fl['max_token_rel_rmse']:.5f}, kl={fl['kl_div']:.6g}, "
        f"greedy_match={fl['next_token_matches']}/{fl['num_prompts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
