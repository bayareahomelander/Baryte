"""Reproducible MoE Quantization Sensitivity Suite (Baryte Deliverable D2.5).

Implements a memory-bounded, layer-by-layer streaming evaluation harness (<= 4 GB VRAM,
<= 3-4 GiB host RAM) supporting `olmoe` (e.g., OLMoE-1B-7B) and `qwen3_moe` (e.g., Qwen3-30B-A3B)
models across all three required D2.5 scientific ablations:

  1. Cold-Expert Calibration Collapse (`cold_expert`):
     RTN vs. AWQ vs. GPTQ (desc_act=False, group_size=128) across hot/mid/cold expert buckets
     under narrow single-domain (`standard`) vs. diverse multi-domain (`balanced`) calibration.
  2. Router Precision Sensitivity (`router`):
     FP32 vs. FP16 vs. W4A16-sym vs. W4A16-asym router gate precision on both FP16 and W4A16
     model bodies, measuring top-k set flip rate, rank-1 flip rate, Jaccard similarity, PPL, and KL.
  3. Mixed-Precision Layer Sensitivity (`mixed_precision`):
     Targeted FP16 / W8-g128 upgrades (layer 0, last layer, first+last, attention projections,
     hottest 12.5% experts, coldest 12.5% experts) vs. all-W4A16 baseline, reporting exact
     `baryte_w4a16_v1` VRAM overhead and PPL/KL reduction per +100 MiB.

Also includes a real-engine C++ cross-check hook (`crosscheck_baryte_generate`) verifying
`baryte_generate --dump-logits` against a Python dequantized-FP16 reference on `baryte_w4a16_v1`
checkpoints.

Dependencies: Python stdlib + torch, transformers, safetensors, huggingface_hub, numpy.
Does NOT require `datasets`, `pyarrow`, or `scipy`.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

try:
    from eval.parity import ParityReport, compute_parity
    from tools.audit_real_model import (
        DEFAULT_PROMPTS,
        _apply_neox_rope,
        _rms_norm,
        _summarize_routing_histogram,
    )
    from tools.model_config import ModelConfig, parse_model_config
    from tools.quantize_w4a16 import (
        quantize_rtn_asymmetric,
        quantize_rtn_symmetric,
        quantize_weight,
        search_awq_channel_scales,
        search_best_clip_ratio,
    )
    from tools.repack_w4a16 import (
        W4A16_GROUP_SIZE,
        W4A16_SCALES_PER_TILE,
        W4A16_WORDS_PER_TILE,
        W4A16_ZERO_WORDS_PER_TILE,
        _SafetensorsSource,
        compute_packed_dims,
        deinterleave_gate_up,
        dequant_raw_w4a16,
        dequant_w4a16_tensor,
        to_fp16_checked,
    )
except ImportError:
    _py_root = str(Path(__file__).resolve().parents[1])
    if _py_root not in sys.path:
        sys.path.insert(0, _py_root)
    from eval.parity import ParityReport, compute_parity
    from tools.audit_real_model import (
        DEFAULT_PROMPTS,
        _apply_neox_rope,
        _rms_norm,
        _summarize_routing_histogram,
    )
    from tools.model_config import ModelConfig, parse_model_config
    from tools.quantize_w4a16 import (
        quantize_rtn_asymmetric,
        quantize_rtn_symmetric,
        quantize_weight,
        search_awq_channel_scales,
        search_best_clip_ratio,
    )
    from tools.repack_w4a16 import (
        W4A16_GROUP_SIZE,
        W4A16_SCALES_PER_TILE,
        W4A16_WORDS_PER_TILE,
        W4A16_ZERO_WORDS_PER_TILE,
        _SafetensorsSource,
        compute_packed_dims,
        deinterleave_gate_up,
        dequant_raw_w4a16,
        dequant_w4a16_tensor,
        to_fp16_checked,
    )

SUPPORTED_ABLATIONS = ("cold_expert", "router", "mixed_precision")
W8_GROUP_SIZE = 128
_SAFE_FP16_FOLD_LIMIT = 60000.0


# ---------------------------------------------------------------------------
# Resource & System Telemetry
# ---------------------------------------------------------------------------


def get_peak_rss_mib() -> float:
    """Returns best-effort process peak resident set size (RSS) in MiB."""
    if sys.platform == "win32":
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
        return 0.0

    try:
        import resource

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    except Exception:
        return 0.0


def get_peak_vram_mib(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


# ---------------------------------------------------------------------------
# Dataset Loading (WikiText-2 without datasets/pyarrow/scipy, text-file, synthetic)
# ---------------------------------------------------------------------------


def _http_get_json(url: str, *, retries: int = 5, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "baryte-moe-quant-study/1.0",
            "Accept": "application/json",
        },
    )
    delay = 1.0
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                raise
            if attempt + 1 < retries:
                time.sleep(delay)
                delay = min(delay * 2.0, 16.0)
    raise RuntimeError(f"Failed HTTP GET after {retries} retries: {url}") from last_err


def _fetch_wikitext2_via_pyarrow(split: str) -> str | None:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None

    rel_path = f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
    local_file = hf_hub_download(
        repo_id="Salesforce/wikitext",
        filename=rel_path,
        repo_type="dataset",
    )
    table = pq.read_table(local_file, columns=["text"])
    rows = table.column("text").to_pylist()
    return "\n".join(str(r) for r in rows if r is not None)


def _fetch_wikitext2_via_zip(split: str) -> str | None:
    """Downloads the canonical `wikitext-2-raw-v1.zip` via huggingface_hub (1 file, stdlib zipfile)."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None

    split_map = {
        "train": "wiki.train.raw",
        "test": "wiki.test.raw",
        "validation": "wiki.valid.raw",
    }
    target_name = split_map[split]
    try:
        zip_path = hf_hub_download(
            repo_id="ggml-org/ci",
            filename="wikitext-2-raw-v1.zip",
            repo_type="dataset",
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.endswith(target_name):
                    return zf.read(member).decode("utf-8")
    except Exception:
        return None
    return None


def _fetch_wikitext2_via_datasets_server(
    split: str,
    *,
    max_pages: int | None = None,
    page_size: int = 100,
) -> str:
    """Fetches Salesforce/wikitext wikitext-2-raw-v1 rows using pure stdlib HTTP."""
    base = "https://datasets-server.huggingface.co/rows"
    params = urllib.parse.urlencode(
        {
            "dataset": "Salesforce/wikitext",
            "config": "wikitext-2-raw-v1",
            "split": split,
            "offset": 0,
            "length": page_size,
        }
    )
    first = _http_get_json(f"{base}?{params}")
    total_rows = int(first.get("num_rows_total", 0))
    if total_rows <= 0:
        raise RuntimeError(f"Unexpected empty response from datasets-server for split={split!r}")

    def _extract_rows(payload: dict[str, Any]) -> list[str]:
        out: list[str] = []
        for item in payload.get("rows", []):
            row = item.get("row", {})
            txt = row.get("text")
            if isinstance(txt, str):
                out.append(txt)
        return out

    all_offsets = list(range(0, total_rows, page_size))
    if max_pages is not None and len(all_offsets) > max_pages:
        # Always include offset 0 (first article for narrow standard calibration) plus
        # uniformly strided pages across the full split for diverse balanced calibration.
        step = (len(all_offsets) - 1) / float(max(1, max_pages - 1))
        chosen_idx = sorted({min(len(all_offsets) - 1, int(round(i * step))) for i in range(max_pages)})
        offsets = [all_offsets[i] for i in chosen_idx]
    else:
        offsets = all_offsets

    texts: list[str] = _extract_rows(first)
    for offset in offsets:
        if offset == 0:
            continue
        p = urllib.parse.urlencode(
            {
                "dataset": "Salesforce/wikitext",
                "config": "wikitext-2-raw-v1",
                "split": split,
                "offset": offset,
                "length": page_size,
            }
        )
        payload = _http_get_json(f"{base}?{p}")
        texts.extend(_extract_rows(payload))
    return "\n".join(texts)


def load_wikitext2_split_text(
    split: str,
    *,
    cache_dir: Path,
    max_train_pages: int = 40,
) -> str:
    """Loads WikiText-2 raw split text, caching plain text on disk for instant reuse."""
    if split not in ("train", "test", "validation"):
        raise ValueError(f"Unsupported WikiText-2 split={split!r}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"wikitext2_raw_{split}.txt"
    if cache_file.is_file() and cache_file.stat().st_size > 0:
        return cache_file.read_text(encoding="utf-8")

    text = _fetch_wikitext2_via_pyarrow(split)
    if text is None:
        text = _fetch_wikitext2_via_zip(split)
    if text is None:
        max_pages = None if split == "test" else max_train_pages
        text = _fetch_wikitext2_via_datasets_server(split, max_pages=max_pages)

    if not text.strip():
        raise RuntimeError(f"Fetched empty WikiText-2 text for split={split!r}")
    cache_file.write_text(text, encoding="utf-8")
    return text


def _chunk_token_ids(
    token_ids: list[int],
    seq_len: int,
    max_seqs: int,
) -> torch.Tensor:
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if len(token_ids) < seq_len:
        raise ValueError(
            f"Not enough tokens ({len(token_ids)}) to form even one chunk of seq_len={seq_len}"
        )
    num_chunks = min(max_seqs, len(token_ids) // seq_len)
    usable = token_ids[: num_chunks * seq_len]
    return torch.tensor(usable, dtype=torch.long).view(num_chunks, seq_len).contiguous()


def _select_diverse_chunks(
    candidate_chunks: list[list[int]],
    num_select: int,
    *,
    greedy_vocab_coverage: bool = True,
) -> torch.Tensor:
    """Selects `num_select` chunks maximizing unique token diversity across domains."""
    if not candidate_chunks:
        raise ValueError("candidate_chunks must be non-empty")
    if len(candidate_chunks) <= num_select:
        return torch.tensor(candidate_chunks, dtype=torch.long).contiguous()
    if not greedy_vocab_coverage:
        step = len(candidate_chunks) / float(num_select)
        chosen = [candidate_chunks[min(len(candidate_chunks) - 1, int(i * step))] for i in range(num_select)]
        return torch.tensor(chosen, dtype=torch.long).contiguous()

    chunk_sets = [set(c) for c in candidate_chunks]
    seen_tokens: set[int] = set()
    chosen_indices: list[int] = []
    remaining = set(range(len(candidate_chunks)))

    for _ in range(num_select):
        best_idx = -1
        best_gain = -1
        for idx in sorted(remaining):
            gain = len(chunk_sets[idx] - seen_tokens)
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        chosen_indices.append(best_idx)
        remaining.remove(best_idx)
        seen_tokens.update(chunk_sets[best_idx])

    return torch.tensor([candidate_chunks[i] for i in chosen_indices], dtype=torch.long).contiguous()


@dataclass
class EvalDatasets:
    eval_tokens: torch.Tensor  # [N_eval, S_eval]
    standard_calib_tokens: torch.Tensor  # [N_std, S_cal]
    balanced_calib_tokens: torch.Tensor  # [N_bal, S_cal]
    dataset_name: str
    meta: dict[str, Any]


def prepare_datasets(
    *,
    dataset: str,
    model_dir: Path,
    cfg: ModelConfig,
    eval_seq_len: int = 512,
    max_eval_seqs: int = 64,
    calib_seq_len: int = 128,
    standard_calib_seqs: int = 4,
    balanced_calib_seqs: int = 32,
    cache_dir: Path | None = None,
    text_file: Path | None = None,
    seed: int = 42,
    greedy_coverage: bool = True,
) -> EvalDatasets:
    """Loads/tokenizes evaluation and calibration token tensors for the study."""
    if eval_seq_len < 2 or calib_seq_len < 2:
        raise ValueError("eval_seq_len and calib_seq_len must be >= 2")
    if eval_seq_len > cfg.max_position_embeddings:
        raise ValueError(
            f"eval_seq_len ({eval_seq_len}) exceeds model max_position_embeddings "
            f"({cfg.max_position_embeddings})"
        )
    if calib_seq_len > cfg.max_position_embeddings:
        raise ValueError(
            f"calib_seq_len ({calib_seq_len}) exceeds model max_position_embeddings "
            f"({cfg.max_position_embeddings})"
        )

    if dataset == "synthetic":
        gen = torch.Generator(device="cpu").manual_seed(seed)
        eval_toks = torch.randint(
            0, cfg.vocab_size, (max_eval_seqs, eval_seq_len), generator=gen, dtype=torch.long
        )
        # Standard calibration: narrow low-diversity token subset to induce realistic routing skew.
        narrow_vocab = max(4, min(cfg.vocab_size, max(8, cfg.vocab_size // 32)))
        std_toks = torch.randint(
            0, narrow_vocab, (standard_calib_seqs, calib_seq_len), generator=gen, dtype=torch.long
        )
        # Balanced calibration: full-vocabulary diverse token sequences.
        bal_toks = torch.randint(
            0, cfg.vocab_size, (balanced_calib_seqs, calib_seq_len), generator=gen, dtype=torch.long
        )
        return EvalDatasets(
            eval_tokens=eval_toks,
            standard_calib_tokens=std_toks,
            balanced_calib_tokens=bal_toks,
            dataset_name="synthetic",
            meta={
                "seed": seed,
                "narrow_vocab_size": narrow_vocab,
                "eval_shape": list(eval_toks.shape),
                "standard_calib_shape": list(std_toks.shape),
                "balanced_calib_shape": list(bal_toks.shape),
            },
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)

    if text_file is not None:
        raw_text = text_file.read_text(encoding="utf-8")
        if not raw_text.strip():
            raise ValueError(f"Provided --text-file is empty: {text_file}")
        # Split local text file 50/50 (or reuse full text if short) for train/test.
        split_pt = len(raw_text) // 2
        train_text = raw_text[:split_pt] if split_pt > 2000 else raw_text
        test_text = raw_text[split_pt:] if split_pt > 2000 else raw_text
        ds_label = f"text_file:{text_file.name}"
    elif dataset == "wikitext2":
        resolved_cache = cache_dir or (Path.home() / ".cache" / "baryte" / "datasets")
        test_text = load_wikitext2_split_text("test", cache_dir=resolved_cache)
        train_text = load_wikitext2_split_text("train", cache_dir=resolved_cache)
        ds_label = "wikitext2"
    else:
        raise ValueError(f"Unsupported dataset={dataset!r}; expected 'wikitext2' or 'synthetic'")

    test_ids: list[int] = tokenizer.encode(test_text, add_special_tokens=False)
    eval_toks = _chunk_token_ids(test_ids, eval_seq_len, max_eval_seqs)

    # Standard calibration: narrow prefix from the start of train_text (single article / domain).
    train_ids: list[int] = tokenizer.encode(train_text, add_special_tokens=False)
    std_toks = _chunk_token_ids(train_ids, calib_seq_len, standard_calib_seqs)

    # Balanced calibration: combine diverse strided WikiText train chunks + DEFAULT_PROMPTS
    # across wikitext, sharegpt, and code domains, then apply diversity selection.
    pool: list[list[int]] = []

    # 1) Multi-domain DEFAULT_PROMPTS (wikitext + sharegpt + code)
    domain_streams: dict[str, list[int]] = {}
    for domain, prompts in DEFAULT_PROMPTS.items():
        dom_text = "\n\n".join(p["text"] for p in prompts)
        dom_ids = tokenizer.encode(dom_text, add_special_tokens=False)
        domain_streams[domain] = dom_ids
        for start in range(0, len(dom_ids) - calib_seq_len + 1, calib_seq_len):
            pool.append(dom_ids[start : start + calib_seq_len])

    # 2) Strided chunks across the entire train_ids stream (spanning distinct Wikipedia articles)
    n_train_chunks = len(train_ids) // calib_seq_len
    if n_train_chunks > 0:
        target_wiki_pool = max(balanced_calib_seqs * 3, 64)
        stride = max(1, n_train_chunks // target_wiki_pool)
        for c_idx in range(0, n_train_chunks, stride):
            s = c_idx * calib_seq_len
            pool.append(train_ids[s : s + calib_seq_len])

    if len(pool) < balanced_calib_seqs:
        # Repeat/stride with smaller offset if source text was very short.
        for start in range(0, max(1, len(train_ids) - calib_seq_len + 1), max(1, calib_seq_len // 2)):
            if start + calib_seq_len <= len(train_ids):
                pool.append(train_ids[start : start + calib_seq_len])
            if len(pool) >= balanced_calib_seqs:
                break

    bal_toks = _select_diverse_chunks(
        pool, balanced_calib_seqs, greedy_vocab_coverage=greedy_coverage
    )
    return EvalDatasets(
        eval_tokens=eval_toks,
        standard_calib_tokens=std_toks,
        balanced_calib_tokens=bal_toks,
        dataset_name=ds_label,
        meta={
            "total_test_tokens": len(test_ids),
            "total_train_tokens": len(train_ids),
            "eval_shape": list(eval_toks.shape),
            "standard_calib_shape": list(std_toks.shape),
            "balanced_calib_shape": list(bal_toks.shape),
            "balanced_pool_size": len(pool),
            "greedy_vocab_coverage": greedy_coverage,
        },
    )


# ---------------------------------------------------------------------------
# Quantization Algorithms: W4 RTN, W8 (group-128 & per-channel), GPTQ, AWQ
# ---------------------------------------------------------------------------


def dequantize_w4_rtn(
    weight: torch.Tensor,
    *,
    symmetric: bool,
    group_size: int = W4A16_GROUP_SIZE,
    clip_ratio: float = 1.0,
) -> torch.Tensor:
    q_nk, scales_ng, zeros_ng = quantize_weight(
        weight, symmetric=symmetric, group_size=group_size, clip_ratio=clip_ratio
    )
    return dequant_raw_w4a16(q_nk, scales_ng, zeros_ng, group_size=group_size)


def quantize_w8_symmetric(
    weight: torch.Tensor,
    *,
    group_size: int | None = W8_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 quantization (`q in [-127, 127]`), group-wise or per-output-channel."""
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    w32 = weight.to(dtype=torch.float32)

    if group_size is None:
        max_abs = w32.abs().amax(dim=-1)
        scales_f16 = (max_abs / 127.0).to(dtype=torch.float16)
        nonzero = scales_f16 > 0
        safe_s = torch.where(nonzero, scales_f16.to(torch.float32), torch.ones_like(max_abs))
        q = torch.where(
            nonzero.unsqueeze(-1),
            torch.round(w32 / safe_s.unsqueeze(-1)).clamp(-127.0, 127.0),
            torch.zeros_like(w32),
        ).to(dtype=torch.int8)
        return q.contiguous(), scales_f16.contiguous()

    if group_size <= 0:
        raise ValueError(f"group_size must be positive or None, got {group_size}")
    num_groups = (in_features + group_size - 1) // group_size
    padded_k = num_groups * group_size
    if padded_k != in_features:
        w32 = F.pad(w32, (0, padded_k - in_features), value=0.0)
    w_g = w32.view(out_features, num_groups, group_size)
    max_abs = w_g.abs().amax(dim=-1)
    scales_f16 = (max_abs / 127.0).to(dtype=torch.float16)
    nonzero = scales_f16 > 0
    safe_s = torch.where(nonzero, scales_f16.to(torch.float32), torch.ones_like(max_abs))
    q_g = torch.where(
        nonzero.unsqueeze(-1),
        torch.round(w_g / safe_s.unsqueeze(-1)).clamp(-127.0, 127.0),
        torch.zeros_like(w_g),
    )
    q_nk = q_g.to(dtype=torch.int8).reshape(out_features, padded_k)[:, :in_features].contiguous()
    return q_nk, scales_f16.contiguous()


def dequant_w8_symmetric(
    q_nk: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int | None = W8_GROUP_SIZE,
) -> torch.Tensor:
    if group_size is None:
        return (q_nk.to(torch.float32) * scales.to(torch.float32).unsqueeze(-1)).to(
            torch.float16
        ).contiguous()
    in_features = int(q_nk.shape[1])
    group_idx = torch.arange(in_features, device=q_nk.device) // group_size
    s_exp = scales[:, group_idx].to(torch.float32)
    return (q_nk.to(torch.float32) * s_exp).to(torch.float16).contiguous()


def dequantize_w8_symmetric(
    weight: torch.Tensor,
    *,
    group_size: int | None = W8_GROUP_SIZE,
) -> torch.Tensor:
    q_nk, scales = quantize_w8_symmetric(weight, group_size=group_size)
    return dequant_w8_symmetric(q_nk, scales, group_size=group_size)


def compute_gptq_hinv(
    act_in: torch.Tensor,
    *,
    damp_percent: float = 0.01,
    min_samples: int = 1,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Computes upper-triangular Cholesky factor `U` of `H^{-1}` (`U^T U = H^{-1}`) for GPTQ."""
    if act_in.numel() == 0:
        return None, {"fallback_rtn": True, "num_samples": 0, "damp_used": 0.0, "cholesky_retries": 0}
    in_features = int(act_in.shape[-1])
    x = act_in.reshape(-1, in_features).to(dtype=torch.float32)
    num_samples = int(x.shape[0])
    if num_samples < min_samples:
        return None, {
            "fallback_rtn": True,
            "num_samples": num_samples,
            "damp_used": 0.0,
            "cholesky_retries": 0,
        }

    # H = (2 / N) * X^T X
    h_mat = (x.T @ x) * (2.0 / float(num_samples))
    h_mat = 0.5 * (h_mat + h_mat.T)
    diag = torch.diagonal(h_mat)
    mean_diag = float(diag.mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 0.0:
        return None, {
            "fallback_rtn": True,
            "num_samples": num_samples,
            "damp_used": 0.0,
            "cholesky_retries": 0,
        }

    cur_damp = max(damp_percent * mean_diag, 1e-6 * mean_diag)
    retries = 0
    hinv_u: torch.Tensor | None = None
    for _ in range(7):
        h_d = h_mat.clone()
        h_d.diagonal().add_(cur_damp)
        try:
            chol_l = torch.linalg.cholesky(h_d)
            h_inv = torch.cholesky_inverse(chol_l)
            h_inv = 0.5 * (h_inv + h_inv.T)
            u_cand = torch.linalg.cholesky(h_inv, upper=True)
            if torch.isfinite(u_cand).all().item():
                hinv_u = u_cand
                break
        except RuntimeError:
            pass
        cur_damp = max(cur_damp * 10.0, 1e-4)
        retries += 1

    if hinv_u is None:
        return None, {
            "fallback_rtn": True,
            "num_samples": num_samples,
            "damp_used": cur_damp,
            "cholesky_retries": retries,
        }
    return hinv_u, {
        "fallback_rtn": False,
        "num_samples": num_samples,
        "damp_used": cur_damp,
        "cholesky_retries": retries,
    }


def _compute_group_params(
    w_group: torch.Tensor,
    *,
    symmetric: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Computes Baryte-exact FP16 scale, safe FP32 scale, and optional uint8 zero-point for a group.

    Works on both 2D `[N, G_len]` and 3D `[B, N, G_len]` group slices.
    """
    if symmetric:
        max_abs = w_group.abs().amax(dim=-1)
        scales_f16 = (max_abs / 7.0).to(dtype=torch.float16)
        nonzero = scales_f16 > 0
        safe_s = torch.where(nonzero, scales_f16.to(torch.float32), torch.ones_like(max_abs))
        return scales_f16, safe_s, None

    zeros_ref = torch.zeros(w_group.shape[:-1], dtype=torch.float32, device=w_group.device)
    w_min = torch.minimum(w_group.amin(dim=-1), zeros_ref)
    w_max = torch.maximum(w_group.amax(dim=-1), zeros_ref)
    span = w_max - w_min
    scales_f16 = (span / 15.0).to(dtype=torch.float16)
    nonzero = scales_f16 > 0
    safe_s = torch.where(nonzero, scales_f16.to(torch.float32), torch.ones_like(span))
    zp_f = torch.where(nonzero, torch.round(-w_min / safe_s).clamp(0.0, 15.0), zeros_ref)
    return scales_f16, safe_s, zp_f.to(dtype=torch.uint8)


def quantize_gptq_w4a16_batched(
    weights_bnk: torch.Tensor,
    hinv_bkk: torch.Tensor,
    *,
    symmetric: bool = True,
    group_size: int = W4A16_GROUP_SIZE,
    block_size: int = W4A16_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Batched GPU-accelerated GPTQ (`desc_act=False`, `group_size=128`) over `[B, N, K]`.

    Amortizes Python/CUDA launch overhead across `B` experts simultaneously using `baddbmm_`.
    """
    if weights_bnk.dim() != 3 or hinv_bkk.dim() != 3:
        raise ValueError(
            f"Expected 3D weights [B, N, K] and hinv [B, K, K], got "
            f"{tuple(weights_bnk.shape)} and {tuple(hinv_bkk.shape)}"
        )
    batch_size, out_features, in_features = (
        int(weights_bnk.shape[0]),
        int(weights_bnk.shape[1]),
        int(weights_bnk.shape[2]),
    )
    if tuple(hinv_bkk.shape) != (batch_size, in_features, in_features):
        raise ValueError(
            f"hinv_bkk shape mismatch: got {tuple(hinv_bkk.shape)}, "
            f"expected {(batch_size, in_features, in_features)}"
        )
    if group_size != W4A16_GROUP_SIZE:
        raise ValueError(f"Unsupported group_size={group_size}; expected {W4A16_GROUP_SIZE}")
    if block_size <= 0 or (group_size % block_size) != 0:
        raise ValueError(f"block_size ({block_size}) must divide group_size ({group_size})")

    num_groups = (in_features + group_size - 1) // group_size
    device = weights_bnk.device

    w_work = weights_bnk.to(device=device, dtype=torch.float32).clone()
    hinv_u = hinv_bkk.to(device=device, dtype=torch.float32)
    q_bnk = torch.empty((batch_size, out_features, in_features), dtype=torch.uint8, device=device)
    scales_bng = torch.empty(
        (batch_size, out_features, num_groups), dtype=torch.float16, device=device
    )
    zeros_bng = (
        None
        if symmetric
        else torch.empty((batch_size, out_features, num_groups), dtype=torch.uint8, device=device)
    )

    hinv_diag = torch.diagonal(hinv_u, dim1=1, dim2=2)  # [B, K]
    inv_hinv_diag = torch.where(
        torch.isfinite(hinv_diag) & (hinv_diag.abs() > 1e-12),
        1.0 / torch.where(hinv_diag.abs() > 1e-12, hinv_diag, torch.ones_like(hinv_diag)),
        torch.zeros_like(hinv_diag),
    )
    zero_bn = torch.zeros((batch_size, out_features), dtype=torch.float32, device=device)

    cur_group = -1
    cur_scale_f32 = torch.ones((batch_size, out_features), dtype=torch.float32, device=device)
    cur_inv_scale_f32 = torch.ones((batch_size, out_features), dtype=torch.float32, device=device)
    cur_nonzero = torch.zeros((batch_size, out_features), dtype=torch.bool, device=device)
    cur_zp_f32: torch.Tensor | None = None

    for i1 in range(0, in_features, block_size):
        i2 = min(i1 + block_size, in_features)
        count = i2 - i1
        w1 = w_work[:, :, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = hinv_u[:, i1:i2, i1:i2]
        inv_diag1 = inv_hinv_diag[:, i1:i2]

        for j in range(count):
            col_idx = i1 + j
            g_idx = col_idx // group_size
            if g_idx != cur_group:
                cur_group = g_idx
                g_start = g_idx * group_size
                g_end = min(g_start + group_size, in_features)
                if g_start >= i1:
                    g_slice = w1[:, :, (g_start - i1) : min(g_end, i2) - i1]
                    if g_end > i2:
                        g_slice = torch.cat((g_slice, w_work[:, :, i2:g_end]), dim=2)
                else:
                    g_slice = w_work[:, :, g_start:g_end]

                s_f16, safe_s, z_u8 = _compute_group_params(g_slice, symmetric=symmetric)
                scales_bng[:, :, g_idx] = s_f16
                cur_nonzero = s_f16 > 0
                cur_scale_f32 = safe_s
                cur_inv_scale_f32 = torch.where(cur_nonzero, 1.0 / safe_s, zero_bn)
                if zeros_bng is not None:
                    assert z_u8 is not None
                    zeros_bng[:, :, g_idx] = z_u8
                    cur_zp_f32 = z_u8.to(torch.float32)

            w_col = w1[:, :, j]
            if symmetric:
                q_signed = torch.round(w_col * cur_inv_scale_f32).clamp(-8.0, 7.0)
                q_u8 = (q_signed + 8.0).to(dtype=torch.uint8)
                w_deq = q_signed * cur_scale_f32
            else:
                assert cur_zp_f32 is not None
                q_u = torch.where(
                    cur_nonzero,
                    (torch.round(w_col * cur_inv_scale_f32) + cur_zp_f32).clamp(0.0, 15.0),
                    zero_bn,
                )
                q_u8 = q_u.to(dtype=torch.uint8)
                w_deq = (q_u - cur_zp_f32) * cur_scale_f32

            q_bnk[:, :, col_idx] = q_u8
            err_col = (w_col - w_deq) * inv_diag1[:, j].unsqueeze(1)
            err1[:, :, j] = err_col
            if j + 1 < count:
                w1[:, :, j + 1 :].baddbmm_(
                    err_col.unsqueeze(2), hinv1[:, j : j + 1, j + 1 :], alpha=-1.0
                )

        if i2 < in_features:
            w_work[:, :, i2:].baddbmm_(err1, hinv_u[:, i1:i2, i2:], alpha=-1.0)

    return q_bnk, scales_bng, zeros_bng


def quantize_gptq_w4a16(
    weight: torch.Tensor,
    act_in: torch.Tensor | None = None,
    *,
    symmetric: bool = True,
    group_size: int = W4A16_GROUP_SIZE,
    block_size: int = W4A16_GROUP_SIZE,
    damp_percent: float = 0.01,
    min_samples: int = 1,
    precomputed_hinv: tuple[torch.Tensor | None, dict[str, Any]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    """Pure-PyTorch GPU-accelerated GPTQ (`desc_act=False`, `group_size=128`, sym or asym).

    Returns `(q_nk [N, K] uint8, scales_ng [N, G] fp16, zeros_ng [N, G] uint8 | None, stats)`.
    Falls back cleanly to RTN on 0-token cold experts or unrecoverable Cholesky failures.
    """
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
    if group_size != W4A16_GROUP_SIZE:
        raise ValueError(f"Unsupported group_size={group_size}; expected {W4A16_GROUP_SIZE}")
    if block_size <= 0 or (group_size % block_size) != 0:
        raise ValueError(f"block_size ({block_size}) must divide group_size ({group_size})")

    device = weight.device
    if precomputed_hinv is not None:
        hinv_u, meta = precomputed_hinv
        meta = dict(meta)
    else:
        if act_in is None:
            hinv_u, meta = None, {
                "fallback_rtn": True,
                "num_samples": 0,
                "damp_used": 0.0,
                "cholesky_retries": 0,
            }
        else:
            hinv_u, meta = compute_gptq_hinv(
                act_in.to(device=device), damp_percent=damp_percent, min_samples=min_samples
            )

    if hinv_u is None:
        q_nk, scales_ng, zeros_ng = quantize_weight(
            weight, symmetric=symmetric, group_size=group_size
        )
        return q_nk, scales_ng, zeros_ng, meta

    q_b, s_b, z_b = quantize_gptq_w4a16_batched(
        weight.unsqueeze(0),
        hinv_u.unsqueeze(0),
        symmetric=symmetric,
        group_size=group_size,
        block_size=block_size,
    )
    q_nk = q_b[0]
    scales_ng = s_b[0]
    zeros_ng = None if z_b is None else z_b[0]

    # Guard against numerical blowup on pathological rank-deficient inputs
    if not torch.isfinite(scales_ng).all().item():
        q_nk, scales_ng, zeros_ng = quantize_weight(
            weight, symmetric=symmetric, group_size=group_size
        )
        meta["fallback_rtn"] = True
        meta["nonfinite_guard_triggered"] = True
    return q_nk, scales_ng, zeros_ng, meta


def _safe_fold_scales(
    w_div: torch.Tensor,
    w_mul: torch.Tensor,
    scales: torch.Tensor,
    *,
    div_axis: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Applies AWQ scale folding with FP16 range clamping to prevent overflow on extreme inputs."""
    s = scales.to(torch.float32).clamp(min=0.05, max=20.0)
    # Ensure neither multiplied nor divided tensor exceeds FP16 safe bound.
    w_mul_f32 = w_mul.to(torch.float32)
    w_div_f32 = w_div.to(torch.float32)

    mul_max = w_mul_f32.abs().amax(dim=0)  # [K]
    max_s = torch.where(mul_max > 0, _SAFE_FP16_FOLD_LIMIT / mul_max, torch.full_like(mul_max, 20.0))

    if div_axis == 0 and w_div_f32.dim() == 1:
        div_max = w_div_f32.abs()
    elif div_axis == 0:
        div_max = w_div_f32.abs().amax(dim=1)
    else:
        div_max = w_div_f32.abs().amax(dim=0)
    min_s = torch.where(div_max > 0, div_max / _SAFE_FP16_FOLD_LIMIT, torch.full_like(div_max, 0.05))
    s = torch.minimum(torch.maximum(s, min_s), max_s).clamp(min=0.05, max=20.0)

    if w_div_f32.dim() == 1:
        w_div_new = (w_div_f32 / s).to(torch.float16)
    elif div_axis == 0:
        w_div_new = (w_div_f32 / s.unsqueeze(1)).to(torch.float16)
    else:
        w_div_new = (w_div_f32 / s.unsqueeze(0)).to(torch.float16)
    w_mul_new = (w_mul_f32 * s.unsqueeze(0)).to(torch.float16)
    return w_div_new, w_mul_new, s


# ---------------------------------------------------------------------------
# Exact Model Weight VRAM Accounting (`baryte_w4a16_v1` + W8 + FP16)
# ---------------------------------------------------------------------------


def linear_weight_bytes(
    out_features: int,
    in_features: int,
    dtype_mode: str,
    *,
    group_size: int = W4A16_GROUP_SIZE,
) -> int:
    """Returns exact packed weight bytes for a 2D linear `[N, K]` under Baryte's layouts."""
    if dtype_mode == "fp16":
        return out_features * in_features * 2
    if dtype_mode in ("w4_sym", "w4_asym"):
        dims = compute_packed_dims(out_features, in_features, group_size=group_size)
        qweight_b = dims.num_n_tiles * dims.num_k_tiles * W4A16_WORDS_PER_TILE * 4
        scales_b = dims.num_n_tiles * dims.num_groups * W4A16_SCALES_PER_TILE * 2
        qzeros_b = (
            dims.num_n_tiles * dims.num_groups * W4A16_ZERO_WORDS_PER_TILE * 4
            if dtype_mode == "w4_asym"
            else 0
        )
        return qweight_b + scales_b + qzeros_b
    if dtype_mode == "w8_g128":
        num_groups = (in_features + W8_GROUP_SIZE - 1) // W8_GROUP_SIZE
        return out_features * in_features * 1 + out_features * num_groups * 2
    if dtype_mode == "w8_per_channel":
        return out_features * in_features * 1 + out_features * 2
    raise ValueError(f"Unsupported linear dtype_mode={dtype_mode!r}")


def _is_moe_layer(raw_cfg: dict[str, Any], cfg: ModelConfig, layer_idx: int) -> bool:
    mlp_only = raw_cfg.get("mlp_only_layers") or []
    if layer_idx in mlp_only or cfg.num_experts <= 0:
        return False
    return cfg.decoder_sparse_step > 0 and ((layer_idx + 1) % cfg.decoder_sparse_step == 0)


@dataclass(frozen=True)
class LayerPrecisionPolicy:
    """Precision policy per projection within a single layer (for Ablation 3 & general eval)."""

    attn_mode: str  # "fp16" | "w4_sym" | "w4_asym" | "w8_g128" | "w8_per_channel"
    router_mode: str  # "fp32" | "fp16" | "w4_sym" | "w4_asym"
    dense_mlp_mode: str
    default_expert_mode: str
    upgraded_experts: frozenset[int] = frozenset()
    upgraded_expert_mode: str = "fp16"

    def expert_mode(self, expert_idx: int) -> str:
        if expert_idx in self.upgraded_experts:
            return self.upgraded_expert_mode
        return self.default_expert_mode


def compute_model_weight_bytes(
    cfg: ModelConfig,
    raw_cfg: dict[str, Any],
    layer_policies: list[LayerPrecisionPolicy],
) -> dict[str, int]:
    """Computes exact model weight footprint in bytes across all components."""
    if len(layer_policies) != cfg.num_hidden_layers:
        raise ValueError("layer_policies length must equal num_hidden_layers")

    h = cfg.hidden_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim
    qkv_dim = q_dim + 2 * kv_dim

    embed_bytes = cfg.vocab_size * h * 2
    lm_head_bytes = 0 if cfg.tie_word_embeddings else (cfg.vocab_size * h * 2)
    norms_bytes = h * 2  # final model.norm.weight
    attn_bytes = 0
    router_bytes = 0
    mlp_bytes = 0

    for l_idx, pol in enumerate(layer_policies):
        # RMSNorms: input_ln, post_attn_ln, q_norm, k_norm
        norms_bytes += (h + h + cfg.q_norm_dim + cfg.k_norm_dim) * 2
        if cfg.attention_bias:
            attn_bytes += (qkv_dim + h) * 2
        attn_bytes += linear_weight_bytes(qkv_dim, h, pol.attn_mode)
        attn_bytes += linear_weight_bytes(h, q_dim, pol.attn_mode)

        if _is_moe_layer(raw_cfg, cfg, l_idx):
            r_storage_mode = "fp16" if pol.router_mode in ("fp32", "fp16") else pol.router_mode
            router_bytes += linear_weight_bytes(cfg.num_experts, h, r_storage_mode)
            i_moe = cfg.moe_intermediate_size
            for e in range(cfg.num_experts):
                e_mode = pol.expert_mode(e)
                mlp_bytes += linear_weight_bytes(i_moe, h, e_mode)  # gate
                mlp_bytes += linear_weight_bytes(i_moe, h, e_mode)  # up
                mlp_bytes += linear_weight_bytes(h, i_moe, e_mode)  # down
        else:
            inter = cfg.intermediate_size
            mlp_bytes += linear_weight_bytes(inter, h, pol.dense_mlp_mode)
            mlp_bytes += linear_weight_bytes(inter, h, pol.dense_mlp_mode)
            mlp_bytes += linear_weight_bytes(h, inter, pol.dense_mlp_mode)

    total = embed_bytes + lm_head_bytes + norms_bytes + attn_bytes + router_bytes + mlp_bytes
    return {
        "total_bytes": total,
        "embed_bytes": embed_bytes,
        "lm_head_bytes": lm_head_bytes,
        "norms_bytes": norms_bytes,
        "attn_bytes": attn_bytes,
        "router_bytes": router_bytes,
        "mlp_expert_bytes": mlp_bytes,
    }


# ---------------------------------------------------------------------------
# Streaming Layer Primitives & Exact FP64 PPL / KL Evaluator
# ---------------------------------------------------------------------------


@dataclass
class _LayerFP16Weights:
    ln1_w: torch.Tensor
    ln2_w: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    w_qkv: torch.Tensor
    qkv_bias: torch.Tensor | None
    w_o: torch.Tensor
    o_bias: torch.Tensor | None
    is_moe: bool
    router_w: torch.Tensor | None
    # MoE experts: lists of length E (or None when dense)
    experts_gate: list[torch.Tensor] | None
    experts_up: list[torch.Tensor] | None
    experts_down: list[torch.Tensor] | None
    # Dense MLP (or None when MoE)
    dense_gate: torch.Tensor | None
    dense_up: torch.Tensor | None
    dense_down: torch.Tensor | None


def _load_layer_fp16(
    src: _SafetensorsSource,
    cfg: ModelConfig,
    raw_cfg: dict[str, Any],
    layer_idx: int,
    device: torch.device,
) -> _LayerFP16Weights:
    lp = f"model.layers.{layer_idx}"
    ln1_w = to_fp16_checked(src.get(f"{lp}.input_layernorm.weight"), f"{lp}.ln1").to(device)
    ln2_w = to_fp16_checked(src.get(f"{lp}.post_attention_layernorm.weight"), f"{lp}.ln2").to(device)
    q_norm_w = to_fp16_checked(src.get(f"{lp}.self_attn.q_norm.weight"), f"{lp}.q_norm").to(device)
    k_norm_w = to_fp16_checked(src.get(f"{lp}.self_attn.k_norm.weight"), f"{lp}.k_norm").to(device)

    w_q = to_fp16_checked(src.get(f"{lp}.self_attn.q_proj.weight"), f"{lp}.q_proj").to(device)
    w_k = to_fp16_checked(src.get(f"{lp}.self_attn.k_proj.weight"), f"{lp}.k_proj").to(device)
    w_v = to_fp16_checked(src.get(f"{lp}.self_attn.v_proj.weight"), f"{lp}.v_proj").to(device)
    w_qkv = torch.cat((w_q, w_k, w_v), dim=0).contiguous()
    del w_q, w_k, w_v

    w_o = to_fp16_checked(src.get(f"{lp}.self_attn.o_proj.weight"), f"{lp}.o_proj").to(device)

    qb_name = f"{lp}.self_attn.q_proj.bias"
    kb_name = f"{lp}.self_attn.k_proj.bias"
    vb_name = f"{lp}.self_attn.v_proj.bias"
    qkv_bias: torch.Tensor | None = None
    if cfg.attention_bias or src.has(qb_name) or src.has(kb_name) or src.has(vb_name):
        qb = (
            to_fp16_checked(src.get(qb_name), qb_name)
            if src.has(qb_name)
            else torch.zeros((cfg.q_dim,), dtype=torch.float16)
        )
        kb = (
            to_fp16_checked(src.get(kb_name), kb_name)
            if src.has(kb_name)
            else torch.zeros((cfg.kv_dim,), dtype=torch.float16)
        )
        vb = (
            to_fp16_checked(src.get(vb_name), vb_name)
            if src.has(vb_name)
            else torch.zeros((cfg.kv_dim,), dtype=torch.float16)
        )
        qkv_bias = torch.cat((qb, kb, vb), dim=0).to(device)

    ob_name = f"{lp}.self_attn.o_proj.bias"
    o_bias: torch.Tensor | None = None
    if cfg.attention_bias or src.has(ob_name):
        o_bias = to_fp16_checked(src.get(ob_name), ob_name).to(device)

    is_moe = _is_moe_layer(raw_cfg, cfg, layer_idx)
    if is_moe:
        router_w = to_fp16_checked(src.get(f"{lp}.mlp.gate.weight"), f"{lp}.router").to(device)
        e_gate: list[torch.Tensor] = []
        e_up: list[torch.Tensor] = []
        e_down: list[torch.Tensor] = []
        for e in range(cfg.num_experts):
            ep = f"{lp}.mlp.experts.{e}"
            e_gate.append(to_fp16_checked(src.get(f"{ep}.gate_proj.weight"), f"{ep}.gate").to(device))
            e_up.append(to_fp16_checked(src.get(f"{ep}.up_proj.weight"), f"{ep}.up").to(device))
            e_down.append(to_fp16_checked(src.get(f"{ep}.down_proj.weight"), f"{ep}.down").to(device))
        return _LayerFP16Weights(
            ln1_w=ln1_w,
            ln2_w=ln2_w,
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            w_qkv=w_qkv,
            qkv_bias=qkv_bias,
            w_o=w_o,
            o_bias=o_bias,
            is_moe=True,
            router_w=router_w,
            experts_gate=e_gate,
            experts_up=e_up,
            experts_down=e_down,
            dense_gate=None,
            dense_up=None,
            dense_down=None,
        )

    dg = to_fp16_checked(src.get(f"{lp}.mlp.gate_proj.weight"), f"{lp}.dense_gate").to(device)
    du = to_fp16_checked(src.get(f"{lp}.mlp.up_proj.weight"), f"{lp}.dense_up").to(device)
    dd = to_fp16_checked(src.get(f"{lp}.mlp.down_proj.weight"), f"{lp}.dense_down").to(device)
    return _LayerFP16Weights(
        ln1_w=ln1_w,
        ln2_w=ln2_w,
        q_norm_w=q_norm_w,
        k_norm_w=k_norm_w,
        w_qkv=w_qkv,
        qkv_bias=qkv_bias,
        w_o=w_o,
        o_bias=o_bias,
        is_moe=False,
        router_w=None,
        experts_gate=None,
        experts_up=None,
        experts_down=None,
        dense_gate=dg,
        dense_up=du,
        dense_down=dd,
    )


def _dequant_by_mode(weight: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "fp16":
        return weight
    if mode == "w4_sym":
        return dequantize_w4_rtn(weight, symmetric=True, group_size=W4A16_GROUP_SIZE)
    if mode == "w4_asym":
        return dequantize_w4_rtn(weight, symmetric=False, group_size=W4A16_GROUP_SIZE)
    if mode == "w8_g128":
        return dequantize_w8_symmetric(weight, group_size=W8_GROUP_SIZE)
    if mode == "w8_per_channel":
        return dequantize_w8_symmetric(weight, group_size=None)
    raise ValueError(f"Unsupported weight mode={mode!r}")


@torch.inference_mode()
def _run_attention_batched(
    hidden_cpu: torch.Tensor,  # [N, S, H] fp16 CPU
    ln1_w: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    w_qkv: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    w_o: torch.Tensor,
    o_bias: torch.Tensor | None,
    ln2_w: torch.Tensor,
    cfg: ModelConfig,
    device: torch.device,
    *,
    microbatch_size: int = 4,
    collect_attn_inputs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Runs attention + post-attention RMSNorm in sequence microbatches.

    Returns `(h_after_attn_cpu [N, S, H], norm2_dev [N*S, H], x_ln1_dev | None, x_o_dev | None)`.
    """
    num_seqs, seq_len, hidden_size = hidden_cpu.shape
    h_after_list: list[torch.Tensor] = []
    norm2_list: list[torch.Tensor] = []
    x_ln1_list: list[torch.Tensor] = []
    x_o_list: list[torch.Tensor] = []

    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim
    head_dim = cfg.head_dim

    for start in range(0, num_seqs, microbatch_size):
        end = min(start + microbatch_size, num_seqs)
        h_in = hidden_cpu[start:end].to(device=device, dtype=torch.float16)
        bsz = h_in.shape[0]

        x_ln1 = _rms_norm(h_in, ln1_w, cfg.rms_norm_eps)
        if collect_attn_inputs:
            x_ln1_list.append(x_ln1.reshape(-1, hidden_size))

        qkv = F.linear(x_ln1, w_qkv, qkv_bias)
        q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)

        if cfg.qk_norm_per_head:
            q = _rms_norm(
                q.view(bsz, seq_len, cfg.num_attention_heads, head_dim), q_norm_w, cfg.rms_norm_eps
            ).transpose(1, 2)
            k = _rms_norm(
                k.view(bsz, seq_len, cfg.num_key_value_heads, head_dim), k_norm_w, cfg.rms_norm_eps
            ).transpose(1, 2)
        else:
            q = (
                _rms_norm(q, q_norm_w, cfg.rms_norm_eps)
                .view(bsz, seq_len, cfg.num_attention_heads, head_dim)
                .transpose(1, 2)
            )
            k = (
                _rms_norm(k, k_norm_w, cfg.rms_norm_eps)
                .view(bsz, seq_len, cfg.num_key_value_heads, head_dim)
                .transpose(1, 2)
            )
        v = v.view(bsz, seq_len, cfg.num_key_value_heads, head_dim).transpose(1, 2)

        q, k = _apply_neox_rope(q, k, cfg.rope_theta)
        if cfg.gqa_group_size > 1:
            k_rep = k.repeat_interleave(cfg.gqa_group_size, dim=1)
            v_rep = v.repeat_interleave(cfg.gqa_group_size, dim=1)
        else:
            k_rep, v_rep = k, v

        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(seq_len > 1))
        x_o = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, q_dim)
        if collect_attn_inputs:
            x_o_list.append(x_o.reshape(-1, q_dim))

        o_out = F.linear(x_o, w_o, o_bias)
        h_post = h_in + o_out
        norm2 = _rms_norm(h_post, ln2_w, cfg.rms_norm_eps)

        h_after_list.append(h_post.to("cpu"))
        norm2_list.append(norm2.reshape(-1, hidden_size))

    h_after_cpu = torch.cat(h_after_list, dim=0).contiguous()
    norm2_dev = torch.cat(norm2_list, dim=0).contiguous()
    x_ln1_dev = torch.cat(x_ln1_list, dim=0).contiguous() if collect_attn_inputs else None
    x_o_dev = torch.cat(x_o_list, dim=0).contiguous() if collect_attn_inputs else None
    return h_after_cpu, norm2_dev, x_ln1_dev, x_o_dev


@torch.inference_mode()
def _route_tokens(
    x_flat: torch.Tensor,
    router_w: torch.Tensor,
    cfg: ModelConfig,
    *,
    router_mode: str = "fp16",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes `(topk_ids [T, K] int64, topk_w [T, K] fp32)` using stable descending sort."""
    if router_mode == "fp32":
        logits = F.linear(x_flat.to(torch.float32), router_w.to(torch.float32))
    elif router_mode == "fp16":
        logits = F.linear(x_flat.to(torch.float16), router_w.to(torch.float16)).to(torch.float32)
    elif router_mode == "w4_sym":
        rw_q = dequantize_w4_rtn(router_w, symmetric=True, group_size=W4A16_GROUP_SIZE)
        logits = F.linear(x_flat.to(torch.float16), rw_q).to(torch.float32)
    elif router_mode == "w4_asym":
        rw_q = dequantize_w4_rtn(router_w, symmetric=False, group_size=W4A16_GROUP_SIZE)
        logits = F.linear(x_flat.to(torch.float16), rw_q).to(torch.float32)
    else:
        raise ValueError(f"Unsupported router_mode={router_mode!r}")

    probs = F.softmax(logits, dim=-1)
    sorted_probs, sorted_ids = torch.sort(probs, dim=-1, descending=True, stable=True)
    topk_w = sorted_probs[:, : cfg.num_experts_per_tok]
    topk_ids = sorted_ids[:, : cfg.num_experts_per_tok]
    if cfg.norm_topk_prob:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
    return topk_ids, topk_w


def _compute_routing_flip_metrics(
    ids_cand: torch.Tensor,
    ids_ref: torch.Tensor,
) -> dict[str, float]:
    """Computes exact top-k set flip rate, token any-flip rate, rank-1 flip rate, and Jaccard."""
    if ids_cand.shape != ids_ref.shape or ids_cand.dim() != 2:
        raise ValueError(f"Shape mismatch: {tuple(ids_cand.shape)} vs {tuple(ids_ref.shape)}")
    num_tokens, k = int(ids_cand.shape[0]), int(ids_cand.shape[1])
    if num_tokens == 0:
        return {
            "topk_set_flip_rate": 0.0,
            "token_any_flip_rate": 0.0,
            "rank1_flip_rate": 0.0,
            "mean_jaccard": 1.0,
            "num_tokens": 0,
        }
    c = ids_cand.to(torch.int64)
    r = ids_ref.to(torch.int64)
    # Since top-k expert IDs per token are unique, element-in-set matches give exact |S_c ∩ S_r|.
    in_ref = (c.unsqueeze(2) == r.unsqueeze(1)).any(dim=2)  # [T, K]
    overlap = in_ref.to(torch.float64).sum(dim=1)  # [T]
    topk_set_flip_rate = float((1.0 - overlap / float(k)).mean().item())
    token_any_flip_rate = float((overlap < float(k)).to(torch.float64).mean().item())
    rank1_flip_rate = float((c[:, 0] != r[:, 0]).to(torch.float64).mean().item())
    jaccard = overlap / (2.0 * float(k) - overlap)
    mean_jaccard = float(jaccard.mean().item())
    return {
        "topk_set_flip_rate": topk_set_flip_rate,
        "token_any_flip_rate": token_any_flip_rate,
        "rank1_flip_rate": rank1_flip_rate,
        "mean_jaccard": mean_jaccard,
        "num_tokens": num_tokens,
    }


@torch.inference_mode()
def evaluate_hidden_states_ppl_and_kl(
    hidden_by_variant: dict[str, torch.Tensor],
    ref_variant_name: str,
    eval_tokens: torch.Tensor,
    final_norm_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    cfg: ModelConfig,
    device: torch.device,
    *,
    token_chunk_size: int = 256,
) -> dict[str, dict[str, Any]]:
    """Computes exact FP64 Perplexity and KL(P_ref || P_var) without materializing full logits."""
    num_seqs, seq_len = eval_tokens.shape
    if seq_len < 2:
        raise ValueError(f"eval_tokens seq_len must be >= 2 for PPL, got {seq_len}")
    pred_len = seq_len - 1
    total_pred_tokens = num_seqs * pred_len

    norm_w_dev = final_norm_w.to(device=device, dtype=torch.float16)
    head_w_dev = lm_head_w.to(device=device, dtype=torch.float16)

    nll_sums: dict[str, float] = {k: 0.0 for k in hidden_by_variant}
    kl_sums: dict[str, float] = {k: 0.0 for k in hidden_by_variant}
    top1_hits: dict[str, int] = {k: 0 for k in hidden_by_variant}
    all_finite: dict[str, bool] = {k: True for k in hidden_by_variant}

    ref_hidden = hidden_by_variant[ref_variant_name]

    for seq_idx in range(num_seqs):
        targets_seq = eval_tokens[seq_idx, 1:].to(device=device, dtype=torch.long)
        for t0 in range(0, pred_len, token_chunk_size):
            t1 = min(t0 + token_chunk_size, pred_len)
            tgt = targets_seq[t0:t1]

            h_ref = ref_hidden[seq_idx, t0:t1, :].to(device=device, dtype=torch.float16)
            if not torch.isfinite(h_ref).all().item():
                all_finite[ref_variant_name] = False
                continue
            h_ref = _rms_norm(h_ref, norm_w_dev, cfg.rms_norm_eps)
            logits_ref = F.linear(h_ref, head_w_dev).to(torch.float64)
            if not torch.isfinite(logits_ref).all().item():
                all_finite[ref_variant_name] = False
                continue
            log_p_ref = F.log_softmax(logits_ref, dim=-1)
            p_ref = log_p_ref.exp()
            ref_top1 = logits_ref.argmax(dim=-1)

            nll_sums[ref_variant_name] += float(
                F.nll_loss(log_p_ref, tgt, reduction="sum").item()
            )
            top1_hits[ref_variant_name] += int(tgt.numel())

            for name, h_cpu in hidden_by_variant.items():
                if name == ref_variant_name:
                    continue
                if not all_finite[name]:
                    continue
                h_v = h_cpu[seq_idx, t0:t1, :].to(device=device, dtype=torch.float16)
                if not torch.isfinite(h_v).all().item():
                    all_finite[name] = False
                    continue
                h_v = _rms_norm(h_v, norm_w_dev, cfg.rms_norm_eps)
                logits_v = F.linear(h_v, head_w_dev).to(torch.float64)
                if not torch.isfinite(logits_v).all().item():
                    all_finite[name] = False
                    continue
                log_p_v = F.log_softmax(logits_v, dim=-1)
                nll_sums[name] += float(F.nll_loss(log_p_v, tgt, reduction="sum").item())
                kl_chunk = (p_ref * (log_p_ref - log_p_v)).sum().item()
                kl_sums[name] += float(kl_chunk)
                top1_hits[name] += int((logits_v.argmax(dim=-1) == ref_top1).sum().item())

    del norm_w_dev, head_w_dev

    results: dict[str, dict[str, Any]] = {}
    ref_ppl = math.inf
    if all_finite[ref_variant_name]:
        ref_nll = nll_sums[ref_variant_name] / float(total_pred_tokens)
        ref_ppl = math.exp(min(ref_nll, 700.0))

    for name in hidden_by_variant:
        if not all_finite[name]:
            results[name] = {
                "all_finite": False,
                "mean_nll": math.inf,
                "ppl": math.inf,
                "delta_ppl_vs_fp16": math.inf,
                "kl_div": math.inf,
                "top1_agreement": 0.0,
                "num_eval_tokens": total_pred_tokens,
            }
            continue
        mean_nll = nll_sums[name] / float(total_pred_tokens)
        ppl = math.exp(min(mean_nll, 700.0))
        kl = 0.0 if name == ref_variant_name else max(0.0, kl_sums[name] / float(total_pred_tokens))
        results[name] = {
            "all_finite": True,
            "mean_nll": mean_nll,
            "ppl": ppl,
            "delta_ppl_vs_fp16": ppl - ref_ppl if math.isfinite(ref_ppl) else math.inf,
            "kl_div": kl,
            "top1_agreement": float(top1_hits[name]) / float(total_pred_tokens),
            "num_eval_tokens": total_pred_tokens,
        }
    return results


# ---------------------------------------------------------------------------
# Helper: Load Embeddings & Final Head
# ---------------------------------------------------------------------------


def _load_embed_hidden(
    src: _SafetensorsSource,
    tokens: torch.Tensor,
) -> torch.Tensor:
    embed_w = to_fp16_checked(src.get("model.embed_tokens.weight"), "model.embed_tokens.weight")
    h = F.embedding(tokens.to("cpu", dtype=torch.long), embed_w).contiguous()
    del embed_w
    return h


def _load_final_head(src: _SafetensorsSource, cfg: ModelConfig) -> tuple[torch.Tensor, torch.Tensor]:
    norm_w = to_fp16_checked(src.get("model.norm.weight"), "model.norm.weight")
    if cfg.tie_word_embeddings or not src.has("lm_head.weight"):
        lm_w = to_fp16_checked(src.get("model.embed_tokens.weight"), "model.embed_tokens.weight")
    else:
        lm_w = to_fp16_checked(src.get("lm_head.weight"), "lm_head.weight")
    return norm_w, lm_w


# ---------------------------------------------------------------------------
# Ablation 1: Cold-Expert Calibration Collapse
# ---------------------------------------------------------------------------


class _BucketErrorAccumulator:
    """Tracks per-bucket output MSE / relative RMSE and weight relative RMSE."""

    def __init__(self) -> None:
        self.out_sq_err: float = 0.0
        self.out_sq_ref: float = 0.0
        self.out_elems: int = 0
        self.out_tokens: int = 0
        self.w_sq_err: float = 0.0
        self.w_sq_ref: float = 0.0
        self.expert_count: int = 0

    def update_weight(self, w_q: torch.Tensor, w_ref: torch.Tensor) -> None:
        diff = w_q.to(torch.float32) - w_ref.to(torch.float32)
        self.w_sq_err += float((diff * diff).sum().item())
        self.w_sq_ref += float((w_ref.to(torch.float32) ** 2).sum().item())

    def update_output(self, y_q: torch.Tensor, y_ref: torch.Tensor, num_tokens: int) -> None:
        diff = y_q.to(torch.float32) - y_ref.to(torch.float32)
        self.out_sq_err += float((diff * diff).sum().item())
        self.out_sq_ref += float((y_ref.to(torch.float32) ** 2).sum().item())
        self.out_elems += int(diff.numel())
        self.out_tokens += int(num_tokens)

    def summarize(self) -> dict[str, Any]:
        out_rel_rmse = (
            math.sqrt(self.out_sq_err / max(self.out_sq_ref, 1e-12)) if self.out_elems > 0 else None
        )
        out_mse = (self.out_sq_err / float(self.out_elems)) if self.out_elems > 0 else None
        w_rel_rmse = (
            math.sqrt(self.w_sq_err / max(self.w_sq_ref, 1e-12)) if self.w_sq_ref > 0.0 else None
        )
        return {
            "expert_instances": self.expert_count,
            "eval_routed_tokens": self.out_tokens,
            "output_rel_rmse": out_rel_rmse,
            "output_mse": out_mse,
            "weight_rel_rmse": w_rel_rmse,
        }


def _partition_expert_buckets(eval_counts: list[int]) -> dict[int, str]:
    """Partitions experts into hot (top 25%), mid (middle 50%), and cold (bottom 25%)."""
    num_experts = len(eval_counts)
    ranked = sorted(range(num_experts), key=lambda e: (-eval_counts[e], e))
    n_hot = max(1, num_experts // 4)
    n_cold = max(1, num_experts // 4)
    if n_hot + n_cold > num_experts:
        n_cold = max(0, num_experts - n_hot)
    buckets: dict[int, str] = {}
    for rank, e_idx in enumerate(ranked):
        if rank < n_hot:
            buckets[e_idx] = "hot"
        elif rank >= num_experts - n_cold:
            buckets[e_idx] = "cold"
        else:
            buckets[e_idx] = "mid"
    return buckets


def _calib_coverage_bucket(count: int) -> str:
    if count <= 0:
        return "calib_zero"
    if count < 8:
        return "calib_low_lt8"
    return "calib_warm_ge8"


def _summarize_calib_coverage(per_layer_counts: list[list[int]], num_tokens: int) -> dict[str, Any]:
    if not per_layer_counts:
        return {
            "num_moe_layers": 0,
            "calib_tokens": num_tokens,
            "total_expert_slots": 0,
            "zero_calib_experts": 0,
            "zero_calib_fraction": 0.0,
            "low_calib_experts_lt8": 0,
            "low_calib_fraction_lt8": 0.0,
            "min_tokens_per_expert": 0,
            "median_tokens_per_expert": 0.0,
            "mean_tokens_per_expert": 0.0,
            "max_tokens_per_expert": 0,
            "mean_gini": 0.0,
            "mean_normalized_entropy": 0.0,
            "per_layer": [],
        }
    all_counts: list[int] = []
    ginis: list[float] = []
    entropies: list[float] = []
    per_layer_summaries: list[dict[str, Any]] = []
    for l_idx, counts in enumerate(per_layer_counts):
        all_counts.extend(counts)
        hist = _summarize_routing_histogram(counts, num_tokens)
        ginis.append(float(hist["gini"]))
        entropies.append(float(hist["normalized_entropy"]))
        per_layer_summaries.append(
            {
                "layer": l_idx,
                "zero_experts": int(hist["zero_experts"]),
                "low_experts_lt8": sum(1 for c in counts if c < 8),
                "min_count": min(counts),
                "max_count": max(counts),
                "gini": float(hist["gini"]),
                "normalized_entropy": float(hist["normalized_entropy"]),
            }
        )
    sorted_all = sorted(all_counts)
    mid = len(sorted_all) // 2
    median_val = (
        float(sorted_all[mid])
        if (len(sorted_all) % 2 == 1)
        else 0.5 * (sorted_all[mid - 1] + sorted_all[mid])
    )
    total_slots = len(all_counts)
    zero_total = sum(1 for c in all_counts if c == 0)
    low_total = sum(1 for c in all_counts if c < 8)
    return {
        "num_moe_layers": len(per_layer_counts),
        "calib_tokens": num_tokens,
        "total_expert_slots": total_slots,
        "zero_calib_experts": zero_total,
        "zero_calib_fraction": float(zero_total) / float(max(total_slots, 1)),
        "low_calib_experts_lt8": low_total,
        "low_calib_fraction_lt8": float(low_total) / float(max(total_slots, 1)),
        "min_tokens_per_expert": sorted_all[0],
        "median_tokens_per_expert": median_val,
        "mean_tokens_per_expert": float(sum(all_counts)) / float(max(total_slots, 1)),
        "max_tokens_per_expert": sorted_all[-1],
        "mean_gini": sum(ginis) / float(len(ginis)),
        "mean_normalized_entropy": sum(entropies) / float(len(entropies)),
        "per_layer": per_layer_summaries,
    }


@torch.inference_mode()
def run_ablation_cold_expert(
    src: _SafetensorsSource,
    cfg: ModelConfig,
    raw_cfg: dict[str, Any],
    datasets: EvalDatasets,
    device: torch.device,
    *,
    microbatch_size: int = 4,
    awq_n_grid: int = 16,
    gptq_damp: float = 0.01,
    methods: tuple[str, ...] = ("rtn_sym", "rtn_asym", "awq_asym", "gptq_sym", "gptq_asym"),
) -> tuple[dict[str, Any], torch.Tensor, dict[int, list[int]]]:
    """Runs Ablation 1 (Cold-Expert Calibration Collapse).

    Returns `(ablation_report, fp16_final_hidden_cpu, eval_routing_counts_by_layer)`.
    """
    # Build list of (variant_name, method, calib_tag)
    variant_specs: list[tuple[str, str, str | None]] = [("fp16_ref", "fp16", None)]
    for m in methods:
        if m in ("rtn_sym", "rtn_asym"):
            variant_specs.append((m, m, None))
        elif m in ("awq_sym", "awq_asym", "gptq_sym", "gptq_asym"):
            variant_specs.append((f"{m}_standard", m, "standard"))
            variant_specs.append((f"{m}_balanced", m, "balanced"))
        else:
            raise ValueError(f"Unsupported cold_expert method={m!r}")

    embed_eval = _load_embed_hidden(src, datasets.eval_tokens)
    hidden_eval: dict[str, torch.Tensor] = {
        v_name: embed_eval.clone() for v_name, _, _ in variant_specs
    }
    del embed_eval

    calib_hidden: dict[str, torch.Tensor] = {
        "standard": _load_embed_hidden(src, datasets.standard_calib_tokens),
        "balanced": _load_embed_hidden(src, datasets.balanced_calib_tokens),
    }

    calib_counts_per_layer: dict[str, list[list[int]]] = {"standard": [], "balanced": []}
    eval_routing_counts: dict[int, list[int]] = {}

    bucket_names = ("hot", "mid", "cold")
    calib_bucket_names = ("calib_zero", "calib_low_lt8", "calib_warm_ge8")
    eval_bucket_acc: dict[str, dict[str, _BucketErrorAccumulator]] = {
        v_name: {b: _BucketErrorAccumulator() for b in bucket_names}
        for v_name, _, _ in variant_specs
        if v_name != "fp16_ref"
    }
    calib_bucket_acc: dict[str, dict[str, _BucketErrorAccumulator]] = {
        v_name: {b: _BucketErrorAccumulator() for b in calib_bucket_names}
        for v_name, _, _ in variant_specs
        if v_name != "fp16_ref"
    }
    method_stats: dict[str, dict[str, int]] = {
        v_name: {
            "rtn_fallback_experts": 0,
            "low_sample_experts_lt8": 0,
            "calibrated_experts": 0,
            "cholesky_retries": 0,
        }
        for v_name, _, _ in variant_specs
        if v_name != "fp16_ref"
    }

    h = cfg.hidden_size

    for l_idx in range(cfg.num_hidden_layers):
        lw = _load_layer_fp16(src, cfg, raw_cfg, l_idx, device)

        # 1) Propagate FP16 calibration hidden states (`standard` and `balanced`) through layer l
        calib_ctx: dict[str, dict[str, Any]] = {}
        for c_tag in ("standard", "balanced"):
            h_post_c, norm2_c, x_ln1_c, x_o_c = _run_attention_batched(
                calib_hidden[c_tag],
                lw.ln1_w,
                lw.q_norm_w,
                lw.k_norm_w,
                lw.w_qkv,
                lw.qkv_bias,
                lw.w_o,
                lw.o_bias,
                lw.ln2_w,
                cfg,
                device,
                microbatch_size=microbatch_size,
                collect_attn_inputs=True,
            )
            if lw.is_moe:
                assert lw.router_w is not None and lw.experts_gate is not None
                assert lw.experts_up is not None and lw.experts_down is not None
                topk_ids_c, topk_w_c = _route_tokens(norm2_c, lw.router_w, cfg, router_mode="fp16")
                moe_acc_c = torch.zeros_like(norm2_c, dtype=torch.float32)
                e_x_in: list[torch.Tensor] = []
                e_swiglu: list[torch.Tensor] = []
                counts_c: list[int] = []
                for e in range(cfg.num_experts):
                    tok_idx, slot_idx = torch.where(topk_ids_c == e)
                    cnt = int(tok_idx.numel())
                    counts_c.append(cnt)
                    if cnt == 0:
                        e_x_in.append(torch.empty((0, h), dtype=torch.float16, device=device))
                        e_swiglu.append(
                            torch.empty((0, cfg.moe_intermediate_size), dtype=torch.float16, device=device)
                        )
                        continue
                    x_e = norm2_c[tok_idx]
                    g_e = F.linear(x_e, lw.experts_gate[e])
                    u_e = F.linear(x_e, lw.experts_up[e])
                    sw_e = (F.silu(g_e.float()) * u_e.float()).to(torch.float16)
                    y_e = F.linear(sw_e, lw.experts_down[e]).to(torch.float32)
                    w_tok = topk_w_c[tok_idx, slot_idx].unsqueeze(-1)
                    moe_acc_c.index_add_(0, tok_idx, y_e * w_tok)
                    e_x_in.append(x_e)
                    e_swiglu.append(sw_e)

                calib_counts_per_layer[c_tag].append(counts_c)
                calib_hidden[c_tag] = (
                    h_post_c + moe_acc_c.view_as(h_post_c).to(torch.float16).to("cpu")
                ).contiguous()
                calib_ctx[c_tag] = {
                    "x_ln1": x_ln1_c,
                    "x_o": x_o_c,
                    "x_ln2": norm2_c,
                    "e_x_in": e_x_in,
                    "e_swiglu": e_swiglu,
                    "counts": counts_c,
                }
            else:
                assert lw.dense_gate is not None and lw.dense_up is not None and lw.dense_down is not None
                g_c = F.linear(norm2_c, lw.dense_gate)
                u_c = F.linear(norm2_c, lw.dense_up)
                sw_c = (F.silu(g_c.float()) * u_c.float()).to(torch.float16)
                y_c = F.linear(sw_c, lw.dense_down)
                calib_hidden[c_tag] = (h_post_c + y_c.view_as(h_post_c).to("cpu")).contiguous()
                calib_ctx[c_tag] = {
                    "x_ln1": x_ln1_c,
                    "x_o": x_o_c,
                    "x_ln2": norm2_c,
                    "dense_swiglu": sw_c,
                }

        # 2) Run FP16 reference on eval tokens and capture exact per-expert eval inputs & outputs
        h_post_ref, norm2_ref, _, _ = _run_attention_batched(
            hidden_eval["fp16_ref"],
            lw.ln1_w,
            lw.q_norm_w,
            lw.k_norm_w,
            lw.w_qkv,
            lw.qkv_bias,
            lw.w_o,
            lw.o_bias,
            lw.ln2_w,
            cfg,
            device,
            microbatch_size=microbatch_size,
        )
        ref_expert_eval_x: list[torch.Tensor] = []
        ref_expert_eval_y: list[torch.Tensor] = []
        expert_eval_bucket: dict[int, str] = {}
        if lw.is_moe:
            assert lw.router_w is not None and lw.experts_gate is not None
            assert lw.experts_up is not None and lw.experts_down is not None
            topk_ids_ref, topk_w_ref = _route_tokens(norm2_ref, lw.router_w, cfg, router_mode="fp16")
            moe_ref = torch.zeros_like(norm2_ref, dtype=torch.float32)
            eval_counts_l: list[int] = []
            for e in range(cfg.num_experts):
                tok_idx, slot_idx = torch.where(topk_ids_ref == e)
                cnt = int(tok_idx.numel())
                eval_counts_l.append(cnt)
                if cnt == 0:
                    ref_expert_eval_x.append(torch.empty((0, h), dtype=torch.float16, device=device))
                    ref_expert_eval_y.append(torch.empty((0, h), dtype=torch.float16, device=device))
                    continue
                x_e = norm2_ref[tok_idx]
                g_e = F.linear(x_e, lw.experts_gate[e])
                u_e = F.linear(x_e, lw.experts_up[e])
                sw_e = (F.silu(g_e.float()) * u_e.float()).to(torch.float16)
                y_e = F.linear(sw_e, lw.experts_down[e])
                w_tok = topk_w_ref[tok_idx, slot_idx].unsqueeze(-1)
                moe_ref.index_add_(0, tok_idx, y_e.to(torch.float32) * w_tok)
                # Keep a bounded sample (up to 512 tokens) on GPU for local expert MSE diagnostics
                if cnt > 512:
                    step = max(1, cnt // 512)
                    ref_expert_eval_x.append(x_e[::step][:512])
                    ref_expert_eval_y.append(y_e[::step][:512])
                else:
                    ref_expert_eval_x.append(x_e)
                    ref_expert_eval_y.append(y_e)
            eval_routing_counts[l_idx] = eval_counts_l
            expert_eval_bucket = _partition_expert_buckets(eval_counts_l)
            hidden_eval["fp16_ref"] = (
                h_post_ref + moe_ref.view_as(h_post_ref).to(torch.float16).to("cpu")
            ).contiguous()
            del moe_ref, topk_ids_ref, topk_w_ref
        else:
            assert lw.dense_gate is not None and lw.dense_up is not None and lw.dense_down is not None
            g_r = F.linear(norm2_ref, lw.dense_gate)
            u_r = F.linear(norm2_ref, lw.dense_up)
            sw_r = (F.silu(g_r.float()) * u_r.float()).to(torch.float16)
            y_r = F.linear(sw_r, lw.dense_down)
            hidden_eval["fp16_ref"] = (h_post_ref + y_r.view_as(h_post_ref).to("cpu")).contiguous()
        del h_post_ref, norm2_ref

        # Precompute shared GPTQ Hessians per calibration set; store expert H^{-1} matrices on CPU
        # so multi-calibration sweeps stay well under 4 GB VRAM on 6 GB GPUs (no WDDM paging).
        def _offload_hinv(
            pair: tuple[torch.Tensor | None, dict[str, Any]],
        ) -> tuple[torch.Tensor | None, dict[str, Any]]:
            h_u, meta = pair
            return (None if h_u is None else h_u.to("cpu"), meta)

        gptq_cache: dict[str, dict[str, Any]] = {}
        need_gptq = any(m in ("gptq_sym", "gptq_asym") for _, m, _ in variant_specs)
        if need_gptq:
            for c_tag in ("standard", "balanced"):
                ctx = calib_ctx[c_tag]
                entry: dict[str, Any] = {
                    "hinv_qkv": _offload_hinv(compute_gptq_hinv(ctx["x_ln1"], damp_percent=gptq_damp)),
                    "hinv_o": _offload_hinv(compute_gptq_hinv(ctx["x_o"], damp_percent=gptq_damp)),
                }
                if lw.is_moe:
                    entry["hinv_e_in"] = [
                        _offload_hinv(compute_gptq_hinv(ctx["e_x_in"][e], damp_percent=gptq_damp))
                        for e in range(cfg.num_experts)
                    ]
                    entry["hinv_e_down"] = [
                        _offload_hinv(compute_gptq_hinv(ctx["e_swiglu"][e], damp_percent=gptq_damp))
                        for e in range(cfg.num_experts)
                    ]
                else:
                    entry["hinv_dense_in"] = _offload_hinv(
                        compute_gptq_hinv(ctx["x_ln2"], damp_percent=gptq_damp)
                    )
                    entry["hinv_dense_down"] = _offload_hinv(
                        compute_gptq_hinv(ctx["dense_swiglu"], damp_percent=gptq_damp)
                    )
                gptq_cache[c_tag] = entry
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # 3) Run every quantized variant through layer l
        for v_name, method, c_tag in variant_specs:
            if v_name == "fp16_ref":
                continue

            symmetric = method in ("rtn_sym", "awq_sym", "gptq_sym")
            ln1_v = lw.ln1_w
            ln2_v = lw.ln2_w
            router_v = lw.router_w
            s_mlp_v: torch.Tensor | None = None

            # Quantize Attention projections
            if method in ("rtn_sym", "rtn_asym"):
                w_qkv_q = dequantize_w4_rtn(lw.w_qkv, symmetric=symmetric)
                w_o_q = dequantize_w4_rtn(lw.w_o, symmetric=symmetric)
            elif method in ("awq_sym", "awq_asym"):
                assert c_tag is not None
                ctx = calib_ctx[c_tag]
                s_qkv = search_awq_channel_scales(
                    [lw.w_qkv], ctx["x_ln1"], symmetric=symmetric, n_grid=awq_n_grid
                )
                ln1_v, w_qkv_scaled, _ = _safe_fold_scales(lw.ln1_w, lw.w_qkv, s_qkv, div_axis=0)
                w_qkv_q = dequantize_w4_rtn(w_qkv_scaled, symmetric=symmetric)
                o_clip = search_best_clip_ratio(lw.w_o, ctx["x_o"], symmetric=symmetric)
                w_o_q = dequantize_w4_rtn(lw.w_o, symmetric=symmetric, clip_ratio=o_clip)
            elif method in ("gptq_sym", "gptq_asym"):
                assert c_tag is not None
                g_c = gptq_cache[c_tag]
                q_qkv, s_qkv_g, z_qkv_g, _ = quantize_gptq_w4a16(
                    lw.w_qkv, symmetric=symmetric, precomputed_hinv=g_c["hinv_qkv"]
                )
                w_qkv_q = dequant_raw_w4a16(q_qkv, s_qkv_g, z_qkv_g)
                q_o, s_o_g, z_o_g, _ = quantize_gptq_w4a16(
                    lw.w_o, symmetric=symmetric, precomputed_hinv=g_c["hinv_o"]
                )
                w_o_q = dequant_raw_w4a16(q_o, s_o_g, z_o_g)
            else:
                raise ValueError(f"Unknown method={method!r}")

            # Optional AWQ shared ln2 scaling (matching quantize_w4a16.py)
            if method in ("awq_sym", "awq_asym"):
                assert c_tag is not None
                ctx = calib_ctx[c_tag]
                if lw.is_moe:
                    assert lw.experts_gate is not None and lw.experts_up is not None and lw.router_w is not None
                    # Choose up to 8 active calibration experts (or first 8 if all zero)
                    active_es = [e for e, cnt in enumerate(ctx["counts"]) if cnt > 0][:8]
                    if not active_es:
                        active_es = list(range(min(cfg.num_experts, 8)))
                    sample_ws = []
                    for e_s in active_es:
                        sample_ws.append(lw.experts_gate[e_s])
                        sample_ws.append(lw.experts_up[e_s])
                    s_mlp_raw = search_awq_channel_scales(
                        sample_ws, ctx["x_ln2"], symmetric=symmetric, n_grid=awq_n_grid
                    )
                    # Fold safely into ln2_v and router_v
                    ln2_v, router_v, s_mlp_v = _safe_fold_scales(
                        lw.ln2_w, lw.router_w, s_mlp_raw, div_axis=0
                    )
                else:
                    assert lw.dense_gate is not None and lw.dense_up is not None
                    s_mlp_raw = search_awq_channel_scales(
                        [lw.dense_gate, lw.dense_up],
                        ctx["x_ln2"],
                        symmetric=symmetric,
                        n_grid=awq_n_grid,
                    )
                    ln2_v, _, s_mlp_v = _safe_fold_scales(
                        lw.ln2_w, lw.dense_gate, s_mlp_raw, div_axis=0
                    )

            h_post_v, norm2_v, _, _ = _run_attention_batched(
                hidden_eval[v_name],
                ln1_v,
                lw.q_norm_w,
                lw.k_norm_w,
                w_qkv_q,
                lw.qkv_bias,
                w_o_q,
                lw.o_bias,
                ln2_v,
                cfg,
                device,
                microbatch_size=microbatch_size,
            )
            del w_qkv_q, w_o_q

            if lw.is_moe:
                assert router_v is not None and lw.experts_gate is not None
                assert lw.experts_up is not None and lw.experts_down is not None
                topk_ids_v, topk_w_v = _route_tokens(norm2_v, router_v, cfg, router_mode="fp16")
                moe_v = torch.zeros_like(norm2_v, dtype=torch.float32)

                # Chunked expert loop: batches GPTQ across up to 8-16 active experts at a time
                # (10-16x faster while capping temporary VRAM <= ~256 MiB even on 30B MoE).
                expert_chunk = 8 if h >= 2048 else 16
                for e_start in range(0, cfg.num_experts, expert_chunk):
                    e_end = min(e_start + expert_chunk, cfg.num_experts)
                    chunk_gptq_gu: dict[int, tuple[torch.Tensor, torch.Tensor, dict[str, Any]]] = {}
                    chunk_gptq_dn: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}

                    if method in ("gptq_sym", "gptq_asym"):
                        assert c_tag is not None
                        g_c = gptq_cache[c_tag]
                        i_moe = lw.experts_gate[0].shape[0]

                        # Batched gate+up GPTQ for active experts in this chunk
                        active_in_e: list[int] = []
                        active_in_w: list[torch.Tensor] = []
                        active_in_h: list[torch.Tensor] = []
                        for e in range(e_start, e_end):
                            h_in, st_in = g_c["hinv_e_in"][e]
                            if h_in is None:
                                wg_q = dequantize_w4_rtn(lw.experts_gate[e], symmetric=symmetric)
                                wu_q = dequantize_w4_rtn(lw.experts_up[e], symmetric=symmetric)
                                chunk_gptq_gu[e] = (wg_q, wu_q, dict(st_in))
                            else:
                                active_in_e.append(e)
                                active_in_w.append(
                                    torch.cat((lw.experts_gate[e], lw.experts_up[e]), dim=0)
                                )
                                active_in_h.append(h_in.to(device=device))

                        if active_in_e:
                            q_b, s_b, z_b = quantize_gptq_w4a16_batched(
                                torch.stack(active_in_w, dim=0),
                                torch.stack(active_in_h, dim=0),
                                symmetric=symmetric,
                            )
                            for b_i, e in enumerate(active_in_e):
                                _, st_in = g_c["hinv_e_in"][e]
                                st_copy = dict(st_in)
                                if not torch.isfinite(s_b[b_i]).all().item():
                                    wg_q = dequantize_w4_rtn(lw.experts_gate[e], symmetric=symmetric)
                                    wu_q = dequantize_w4_rtn(lw.experts_up[e], symmetric=symmetric)
                                    st_copy["fallback_rtn"] = True
                                else:
                                    w_gu_q = dequant_raw_w4a16(
                                        q_b[b_i], s_b[b_i], None if z_b is None else z_b[b_i]
                                    )
                                    wg_q, wu_q = w_gu_q[:i_moe], w_gu_q[i_moe:]
                                chunk_gptq_gu[e] = (wg_q, wu_q, st_copy)
                            del q_b, s_b, z_b
                        del active_in_w, active_in_h

                        # Batched down_proj GPTQ for active experts in this chunk
                        active_dn_e: list[int] = []
                        active_dn_w: list[torch.Tensor] = []
                        active_dn_h: list[torch.Tensor] = []
                        for e in range(e_start, e_end):
                            h_dn, st_dn = g_c["hinv_e_down"][e]
                            if h_dn is None:
                                wd_q = dequantize_w4_rtn(lw.experts_down[e], symmetric=symmetric)
                                chunk_gptq_dn[e] = (wd_q, dict(st_dn))
                            else:
                                active_dn_e.append(e)
                                active_dn_w.append(lw.experts_down[e])
                                active_dn_h.append(h_dn.to(device=device))

                        if active_dn_e:
                            q_b, s_b, z_b = quantize_gptq_w4a16_batched(
                                torch.stack(active_dn_w, dim=0),
                                torch.stack(active_dn_h, dim=0),
                                symmetric=symmetric,
                            )
                            for b_i, e in enumerate(active_dn_e):
                                _, st_dn = g_c["hinv_e_down"][e]
                                st_copy = dict(st_dn)
                                if not torch.isfinite(s_b[b_i]).all().item():
                                    wd_q = dequantize_w4_rtn(lw.experts_down[e], symmetric=symmetric)
                                    st_copy["fallback_rtn"] = True
                                else:
                                    wd_q = dequant_raw_w4a16(
                                        q_b[b_i], s_b[b_i], None if z_b is None else z_b[b_i]
                                    )
                                chunk_gptq_dn[e] = (wd_q, st_copy)
                            del q_b, s_b, z_b
                        del active_dn_w, active_dn_h

                    for e in range(e_start, e_end):
                        wg_ref = lw.experts_gate[e]
                        wu_ref = lw.experts_up[e]
                        wd_ref = lw.experts_down[e]

                        calib_cnt = calib_ctx[c_tag]["counts"][e] if c_tag is not None else 0
                        s_down_used: torch.Tensor | None = None

                        if method in ("rtn_sym", "rtn_asym"):
                            wg_q = dequantize_w4_rtn(wg_ref, symmetric=symmetric)
                            wu_q = dequantize_w4_rtn(wu_ref, symmetric=symmetric)
                            wd_q = dequantize_w4_rtn(wd_ref, symmetric=symmetric)
                        elif method in ("awq_sym", "awq_asym"):
                            assert c_tag is not None
                            ctx = calib_ctx[c_tag]
                            x_e_cal = ctx["e_x_in"][e]
                            sw_e_cal = ctx["e_swiglu"][e]
                            if s_mlp_v is not None:
                                wg_s = (wg_ref.float() * s_mlp_v.unsqueeze(0)).clamp(
                                    -_SAFE_FP16_FOLD_LIMIT, _SAFE_FP16_FOLD_LIMIT
                                ).to(torch.float16)
                                wu_s = (wu_ref.float() * s_mlp_v.unsqueeze(0)).clamp(
                                    -_SAFE_FP16_FOLD_LIMIT, _SAFE_FP16_FOLD_LIMIT
                                ).to(torch.float16)
                                x_e_scaled_cal = (
                                    (x_e_cal.float() / s_mlp_v.unsqueeze(0)).to(torch.float16)
                                    if x_e_cal.shape[0] > 0
                                    else x_e_cal
                                )
                            else:
                                wg_s, wu_s, x_e_scaled_cal = wg_ref, wu_ref, x_e_cal

                            if calib_cnt == 0:
                                method_stats[v_name]["rtn_fallback_experts"] += 1
                                wg_q = dequantize_w4_rtn(wg_s, symmetric=symmetric)
                                wu_q = dequantize_w4_rtn(wu_s, symmetric=symmetric)
                                wd_q = dequantize_w4_rtn(wd_ref, symmetric=symmetric)
                            else:
                                if calib_cnt < 8:
                                    method_stats[v_name]["low_sample_experts_lt8"] += 1
                                else:
                                    method_stats[v_name]["calibrated_experts"] += 1
                                s_down_raw = search_awq_channel_scales(
                                    [wd_ref], sw_e_cal, symmetric=symmetric, n_grid=awq_n_grid
                                )
                                wu_s2, wd_s, s_down_used = _safe_fold_scales(
                                    wu_s, wd_ref, s_down_raw, div_axis=0
                                )
                                g_clip = search_best_clip_ratio(
                                    wg_s, x_e_scaled_cal, symmetric=symmetric
                                )
                                u_clip = search_best_clip_ratio(
                                    wu_s2, x_e_scaled_cal, symmetric=symmetric
                                )
                                wg_q = dequantize_w4_rtn(wg_s, symmetric=symmetric, clip_ratio=g_clip)
                                wu_q = dequantize_w4_rtn(wu_s2, symmetric=symmetric, clip_ratio=u_clip)
                                wd_q = dequantize_w4_rtn(wd_s, symmetric=symmetric)
                        else:  # gptq_sym / gptq_asym
                            wg_q, wu_q, st_in = chunk_gptq_gu.pop(e)
                            wd_q, st_dn = chunk_gptq_dn.pop(e)
                            method_stats[v_name]["cholesky_retries"] += int(
                                st_in.get("cholesky_retries", 0) + st_dn.get("cholesky_retries", 0)
                            )
                            if st_in.get("fallback_rtn") or st_dn.get("fallback_rtn"):
                                method_stats[v_name]["rtn_fallback_experts"] += 1
                            elif calib_cnt < 8:
                                method_stats[v_name]["low_sample_experts_lt8"] += 1
                            else:
                                method_stats[v_name]["calibrated_experts"] += 1

                        # Record apples-to-apples local expert reconstruction errors per bucket
                        e_bkt = expert_eval_bucket[e]
                        c_bkt = _calib_coverage_bucket(calib_cnt) if c_tag is not None else None
                        accs = [eval_bucket_acc[v_name][e_bkt]]
                        if c_bkt is not None:
                            accs.append(calib_bucket_acc[v_name][c_bkt])
                        # Undo any exact folding to compare effective weight distortion fairly
                        wg_eff = wg_q if s_mlp_v is None else (wg_q.float() / s_mlp_v.unsqueeze(0))
                        wu_eff = wu_q.float()
                        if s_mlp_v is not None:
                            wu_eff = wu_eff / s_mlp_v.unsqueeze(0)
                        if s_down_used is not None:
                            wu_eff = wu_eff * s_down_used.unsqueeze(1)
                        wd_eff = (
                            wd_q if s_down_used is None else (wd_q.float() / s_down_used.unsqueeze(0))
                        )
                        for acc in accs:
                            acc.expert_count += 1
                            acc.update_weight(wg_eff, wg_ref)
                            acc.update_weight(wu_eff, wu_ref)
                            acc.update_weight(wd_eff, wd_ref)

                        x_ref_e = ref_expert_eval_x[e]
                        if x_ref_e.shape[0] > 0:
                            x_in_local = (
                                (x_ref_e.float() / s_mlp_v.unsqueeze(0)).to(torch.float16)
                                if s_mlp_v is not None
                                else x_ref_e
                            )
                            g_loc = F.linear(x_in_local, wg_q)
                            u_loc = F.linear(x_in_local, wu_q)
                            sw_loc = (F.silu(g_loc.float()) * u_loc.float()).to(torch.float16)
                            y_loc = F.linear(sw_loc, wd_q)
                            y_ref_e = ref_expert_eval_y[e]
                            for acc in accs:
                                acc.update_output(y_loc, y_ref_e, int(x_ref_e.shape[0]))

                        # Propagate variant's own eval tokens through quantized expert e
                        tok_idx, slot_idx = torch.where(topk_ids_v == e)
                        if tok_idx.numel() > 0:
                            x_v_e = norm2_v[tok_idx]
                            g_v = F.linear(x_v_e, wg_q)
                            u_v = F.linear(x_v_e, wu_q)
                            sw_v = (F.silu(g_v.float()) * u_v.float()).to(torch.float16)
                            y_v = F.linear(sw_v, wd_q).to(torch.float32)
                            w_tok = topk_w_v[tok_idx, slot_idx].unsqueeze(-1)
                            moe_v.index_add_(0, tok_idx, y_v * w_tok)

                        del wg_q, wu_q, wd_q

                hidden_eval[v_name] = (
                    h_post_v + moe_v.view_as(h_post_v).to(torch.float16).to("cpu")
                ).contiguous()
                del moe_v, topk_ids_v, topk_w_v
            else:
                assert lw.dense_gate is not None and lw.dense_up is not None and lw.dense_down is not None
                if method in ("rtn_sym", "rtn_asym"):
                    dg_q = dequantize_w4_rtn(lw.dense_gate, symmetric=symmetric)
                    du_q = dequantize_w4_rtn(lw.dense_up, symmetric=symmetric)
                    dd_q = dequantize_w4_rtn(lw.dense_down, symmetric=symmetric)
                elif method in ("awq_sym", "awq_asym"):
                    assert c_tag is not None
                    ctx = calib_ctx[c_tag]
                    dg_s = (
                        (lw.dense_gate.float() * s_mlp_v.unsqueeze(0)).to(torch.float16)
                        if s_mlp_v is not None
                        else lw.dense_gate
                    )
                    du_s = (
                        (lw.dense_up.float() * s_mlp_v.unsqueeze(0)).to(torch.float16)
                        if s_mlp_v is not None
                        else lw.dense_up
                    )
                    s_dn = search_awq_channel_scales(
                        [lw.dense_down], ctx["dense_swiglu"], symmetric=symmetric, n_grid=awq_n_grid
                    )
                    du_s2, dd_s, _ = _safe_fold_scales(du_s, lw.dense_down, s_dn, div_axis=0)
                    dg_q = dequantize_w4_rtn(dg_s, symmetric=symmetric)
                    du_q = dequantize_w4_rtn(du_s2, symmetric=symmetric)
                    dd_q = dequantize_w4_rtn(dd_s, symmetric=symmetric)
                else:
                    assert c_tag is not None
                    g_c = gptq_cache[c_tag]
                    w_gu = torch.cat((lw.dense_gate, lw.dense_up), dim=0)
                    q_gu, s_gu, z_gu, _ = quantize_gptq_w4a16(
                        w_gu, symmetric=symmetric, precomputed_hinv=g_c["hinv_dense_in"]
                    )
                    w_gu_q = dequant_raw_w4a16(q_gu, s_gu, z_gu)
                    inter = lw.dense_gate.shape[0]
                    dg_q, du_q = w_gu_q[:inter], w_gu_q[inter:]
                    q_d, s_d, z_d, _ = quantize_gptq_w4a16(
                        lw.dense_down, symmetric=symmetric, precomputed_hinv=g_c["hinv_dense_down"]
                    )
                    dd_q = dequant_raw_w4a16(q_d, s_d, z_d)

                g_v = F.linear(norm2_v, dg_q)
                u_v = F.linear(norm2_v, du_q)
                sw_v = (F.silu(g_v.float()) * u_v.float()).to(torch.float16)
                y_v = F.linear(sw_v, dd_q)
                hidden_eval[v_name] = (h_post_v + y_v.view_as(h_post_v).to("cpu")).contiguous()
                del dg_q, du_q, dd_q

            del h_post_v, norm2_v

        del lw, calib_ctx, ref_expert_eval_x, ref_expert_eval_y, gptq_cache
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del calib_hidden

    final_norm_w, lm_head_w = _load_final_head(src, cfg)
    ppl_kl = evaluate_hidden_states_ppl_and_kl(
        hidden_eval,
        "fp16_ref",
        datasets.eval_tokens,
        final_norm_w,
        lm_head_w,
        cfg,
        device,
    )
    del final_norm_w, lm_head_w

    fp16_final_hidden = hidden_eval["fp16_ref"]
    del hidden_eval
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    variant_reports: dict[str, Any] = {}
    for v_name, method, c_tag in variant_specs:
        entry = {
            "method": method,
            "calibration": c_tag or "none",
            **ppl_kl[v_name],
        }
        if v_name != "fp16_ref":
            entry["eval_buckets"] = {
                b: eval_bucket_acc[v_name][b].summarize() for b in bucket_names
            }
            if c_tag is not None:
                entry["calib_coverage_buckets"] = {
                    b: calib_bucket_acc[v_name][b].summarize() for b in calib_bucket_names
                }
            entry["calibration_stats"] = method_stats[v_name]
        variant_reports[v_name] = entry

    report = {
        "calibration_coverage": {
            "standard": _summarize_calib_coverage(
                calib_counts_per_layer["standard"], int(datasets.standard_calib_tokens.numel())
            ),
            "balanced": _summarize_calib_coverage(
                calib_counts_per_layer["balanced"], int(datasets.balanced_calib_tokens.numel())
            ),
        },
        "variants": variant_reports,
    }
    return report, fp16_final_hidden, eval_routing_counts


# ---------------------------------------------------------------------------
# Ablation 2: Router Precision Sensitivity
# ---------------------------------------------------------------------------


@torch.inference_mode()
def run_ablation_router(
    src: _SafetensorsSource,
    cfg: ModelConfig,
    raw_cfg: dict[str, Any],
    datasets: EvalDatasets,
    device: torch.device,
    *,
    microbatch_size: int = 4,
    bodies: tuple[str, ...] = ("fp16", "w4_asym"),
    router_modes: tuple[str, ...] = ("fp32", "fp16", "w4_sym", "w4_asym"),
    cached_fp16_hidden: torch.Tensor | None = None,
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Runs Ablation 2 (Router Precision Sensitivity) on FP16 and/or W4A16 bodies."""
    embed_eval = _load_embed_hidden(src, datasets.eval_tokens)
    hidden_eval: dict[str, torch.Tensor] = {}
    variants: list[tuple[str, str, str]] = []  # (name, body_mode, router_mode)

    for body in bodies:
        for r_mode in router_modes:
            v_name = f"{body}_body__router_{r_mode}"
            variants.append((v_name, body, r_mode))
            hidden_eval[v_name] = embed_eval.clone()

    need_separate_fp16_ref = ("fp16_body__router_fp16" not in hidden_eval) and (
        cached_fp16_hidden is None
    )
    if need_separate_fp16_ref:
        hidden_eval["fp16_ref"] = embed_eval.clone()
    del embed_eval

    per_layer_local_flips: dict[str, list[dict[str, Any]]] = {v[0]: [] for v in variants}
    per_layer_e2e_flips: dict[str, list[dict[str, Any]]] = {v[0]: [] for v in variants}

    for l_idx in range(cfg.num_hidden_layers):
        lw = _load_layer_fp16(src, cfg, raw_cfg, l_idx, device)

        # Pre-dequantize body weights once per body mode for layer l
        body_weights: dict[str, dict[str, Any]] = {}
        for body in set(bodies) | ({"fp16"} if need_separate_fp16_ref else set()):
            if body == "fp16":
                body_weights[body] = {
                    "w_qkv": lw.w_qkv,
                    "w_o": lw.w_o,
                    "e_gate": lw.experts_gate,
                    "e_up": lw.experts_up,
                    "e_down": lw.experts_down,
                    "d_gate": lw.dense_gate,
                    "d_up": lw.dense_up,
                    "d_down": lw.dense_down,
                }
            else:
                body_weights[body] = {
                    "w_qkv": _dequant_by_mode(lw.w_qkv, body),
                    "w_o": _dequant_by_mode(lw.w_o, body),
                    "e_gate": (
                        [_dequant_by_mode(w, body) for w in lw.experts_gate]
                        if lw.experts_gate is not None
                        else None
                    ),
                    "e_up": (
                        [_dequant_by_mode(w, body) for w in lw.experts_up]
                        if lw.experts_up is not None
                        else None
                    ),
                    "e_down": (
                        [_dequant_by_mode(w, body) for w in lw.experts_down]
                        if lw.experts_down is not None
                        else None
                    ),
                    "d_gate": (
                        _dequant_by_mode(lw.dense_gate, body) if lw.dense_gate is not None else None
                    ),
                    "d_up": (
                        _dequant_by_mode(lw.dense_up, body) if lw.dense_up is not None else None
                    ),
                    "d_down": (
                        _dequant_by_mode(lw.dense_down, body) if lw.dense_down is not None else None
                    ),
                }

        # Run FP32-router reference FIRST for each body so we have reference `norm2` and `topk_ids`
        ref_norm2_by_body: dict[str, torch.Tensor] = {}
        ref_topk_by_body: dict[str, torch.Tensor] = {}

        ordered_variants = sorted(variants, key=lambda x: (x[1], 0 if x[2] == "fp32" else 1))
        if need_separate_fp16_ref:
            ordered_variants = [("fp16_ref", "fp16", "fp16")] + ordered_variants

        for v_name, body, r_mode in ordered_variants:
            bw = body_weights[body]
            h_post_v, norm2_v, _, _ = _run_attention_batched(
                hidden_eval[v_name],
                lw.ln1_w,
                lw.q_norm_w,
                lw.k_norm_w,
                bw["w_qkv"],
                lw.qkv_bias,
                bw["w_o"],
                lw.o_bias,
                lw.ln2_w,
                cfg,
                device,
                microbatch_size=microbatch_size,
            )

            if lw.is_moe:
                assert lw.router_w is not None
                topk_ids_v, topk_w_v = _route_tokens(norm2_v, lw.router_w, cfg, router_mode=r_mode)

                if v_name != "fp16_ref":
                    if r_mode == "fp32":
                        ref_norm2_by_body[body] = norm2_v.clone()
                        ref_topk_by_body[body] = topk_ids_v.clone()
                        zero_flips = _compute_routing_flip_metrics(topk_ids_v, topk_ids_v)
                        per_layer_local_flips[v_name].append({"layer": l_idx, **zero_flips})
                        per_layer_e2e_flips[v_name].append({"layer": l_idx, **zero_flips})
                    else:
                        if body in ref_norm2_by_body:
                            loc_ids, _ = _route_tokens(
                                ref_norm2_by_body[body], lw.router_w, cfg, router_mode=r_mode
                            )
                            loc_m = _compute_routing_flip_metrics(loc_ids, ref_topk_by_body[body])
                            e2e_m = _compute_routing_flip_metrics(topk_ids_v, ref_topk_by_body[body])
                            per_layer_local_flips[v_name].append({"layer": l_idx, **loc_m})
                            per_layer_e2e_flips[v_name].append({"layer": l_idx, **e2e_m})

                moe_v = torch.zeros_like(norm2_v, dtype=torch.float32)
                for e in range(cfg.num_experts):
                    tok_idx, slot_idx = torch.where(topk_ids_v == e)
                    if tok_idx.numel() == 0:
                        continue
                    x_e = norm2_v[tok_idx]
                    g_e = F.linear(x_e, bw["e_gate"][e])
                    u_e = F.linear(x_e, bw["e_up"][e])
                    sw_e = (F.silu(g_e.float()) * u_e.float()).to(torch.float16)
                    y_e = F.linear(sw_e, bw["e_down"][e]).to(torch.float32)
                    w_tok = topk_w_v[tok_idx, slot_idx].unsqueeze(-1)
                    moe_v.index_add_(0, tok_idx, y_e * w_tok)
                hidden_eval[v_name] = (
                    h_post_v + moe_v.view_as(h_post_v).to(torch.float16).to("cpu")
                ).contiguous()
                del moe_v, topk_ids_v, topk_w_v
            else:
                g_v = F.linear(norm2_v, bw["d_gate"])
                u_v = F.linear(norm2_v, bw["d_up"])
                sw_v = (F.silu(g_v.float()) * u_v.float()).to(torch.float16)
                y_v = F.linear(sw_v, bw["d_down"])
                hidden_eval[v_name] = (h_post_v + y_v.view_as(h_post_v).to("cpu")).contiguous()
            del h_post_v, norm2_v

        del lw, body_weights, ref_norm2_by_body, ref_topk_by_body
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if cached_fp16_hidden is not None and "fp16_body__router_fp16" not in hidden_eval:
        hidden_eval["fp16_ref"] = cached_fp16_hidden
        ref_name = "fp16_ref"
    elif "fp16_body__router_fp16" in hidden_eval:
        ref_name = "fp16_body__router_fp16"
    else:
        ref_name = "fp16_ref"

    final_norm_w, lm_head_w = _load_final_head(src, cfg)
    ppl_kl = evaluate_hidden_states_ppl_and_kl(
        hidden_eval,
        ref_name,
        datasets.eval_tokens,
        final_norm_w,
        lm_head_w,
        cfg,
        device,
    )
    del final_norm_w, lm_head_w

    fp16_out = hidden_eval.get("fp16_body__router_fp16", hidden_eval.get("fp16_ref"))
    del hidden_eval
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _avg_flips(layer_rows: list[dict[str, Any]]) -> dict[str, float]:
        if not layer_rows:
            return {
                "topk_set_flip_rate": 0.0,
                "token_any_flip_rate": 0.0,
                "rank1_flip_rate": 0.0,
                "mean_jaccard": 1.0,
            }
        n = float(len(layer_rows))
        return {
            "topk_set_flip_rate": sum(r["topk_set_flip_rate"] for r in layer_rows) / n,
            "token_any_flip_rate": sum(r["token_any_flip_rate"] for r in layer_rows) / n,
            "rank1_flip_rate": sum(r["rank1_flip_rate"] for r in layer_rows) / n,
            "mean_jaccard": sum(r["mean_jaccard"] for r in layer_rows) / n,
        }

    variant_reports: dict[str, Any] = {}
    for v_name, body, r_mode in variants:
        variant_reports[v_name] = {
            "body_precision": body,
            "router_precision": r_mode,
            **ppl_kl[v_name],
            "local_flip_mean": _avg_flips(per_layer_local_flips[v_name]),
            "e2e_flip_mean": _avg_flips(per_layer_e2e_flips[v_name]),
            "per_layer_local_flips": per_layer_local_flips[v_name],
            "per_layer_e2e_flips": per_layer_e2e_flips[v_name],
        }

    return {"reference_variant": ref_name, "variants": variant_reports}, fp16_out


# ---------------------------------------------------------------------------
# Ablation 3: Mixed-Precision Layer Sensitivity
# ---------------------------------------------------------------------------


def _build_mixed_precision_policies(
    cfg: ModelConfig,
    raw_cfg: dict[str, Any],
    eval_routing_counts: dict[int, list[int]],
    *,
    expert_upgrade_fraction: float = 0.125,
) -> dict[str, list[LayerPrecisionPolicy]]:
    """Constructs all Ablation 3 mixed-precision configurations."""
    num_layers = cfg.num_hidden_layers
    last_layer = num_layers - 1
    k_upgrade = max(1, int(round(expert_upgrade_fraction * cfg.num_experts)))

    hot_by_layer: dict[int, frozenset[int]] = {}
    cold_by_layer: dict[int, frozenset[int]] = {}
    for l_idx in range(num_layers):
        if _is_moe_layer(raw_cfg, cfg, l_idx):
            counts = eval_routing_counts.get(l_idx, [0] * cfg.num_experts)
            ranked = sorted(range(cfg.num_experts), key=lambda e: (-counts[e], e))
            hot_by_layer[l_idx] = frozenset(ranked[:k_upgrade])
            cold_by_layer[l_idx] = frozenset(ranked[-k_upgrade:])
        else:
            hot_by_layer[l_idx] = frozenset()
            cold_by_layer[l_idx] = frozenset()

    def _uniform(mode: str) -> list[LayerPrecisionPolicy]:
        return [
            LayerPrecisionPolicy(
                attn_mode=mode,
                router_mode="fp16",
                dense_mlp_mode=mode,
                default_expert_mode=mode,
            )
            for _ in range(num_layers)
        ]

    def _upgrade_layers(target_layers: set[int], up_mode: str) -> list[LayerPrecisionPolicy]:
        return [
            LayerPrecisionPolicy(
                attn_mode=up_mode if l in target_layers else "w4_asym",
                router_mode="fp16",
                dense_mlp_mode=up_mode if l in target_layers else "w4_asym",
                default_expert_mode=up_mode if l in target_layers else "w4_asym",
            )
            for l in range(num_layers)
        ]

    def _upgrade_attn(up_mode: str) -> list[LayerPrecisionPolicy]:
        return [
            LayerPrecisionPolicy(
                attn_mode=up_mode,
                router_mode="fp16",
                dense_mlp_mode="w4_asym",
                default_expert_mode="w4_asym",
            )
            for _ in range(num_layers)
        ]

    def _upgrade_experts(
        expert_sets: dict[int, frozenset[int]], up_mode: str
    ) -> list[LayerPrecisionPolicy]:
        return [
            LayerPrecisionPolicy(
                attn_mode="w4_asym",
                router_mode="fp16",
                dense_mlp_mode="w4_asym",
                default_expert_mode="w4_asym",
                upgraded_experts=expert_sets[l],
                upgraded_expert_mode=up_mode,
            )
            for l in range(num_layers)
        ]

    return {
        "fp16_ref": _uniform("fp16"),
        "all_w4_sym": _uniform("w4_sym"),
        "all_w4_asym": _uniform("w4_asym"),
        "layer0_fp16": _upgrade_layers({0}, "fp16"),
        "layer0_w8": _upgrade_layers({0}, "w8_g128"),
        "last_layer_fp16": _upgrade_layers({last_layer}, "fp16"),
        "last_layer_w8": _upgrade_layers({last_layer}, "w8_g128"),
        "first_last_fp16": _upgrade_layers({0, last_layer}, "fp16"),
        "attn_fp16": _upgrade_attn("fp16"),
        "attn_w8": _upgrade_attn("w8_g128"),
        "hot_experts_fp16": _upgrade_experts(hot_by_layer, "fp16"),
        "hot_experts_w8": _upgrade_experts(hot_by_layer, "w8_g128"),
        "cold_experts_fp16": _upgrade_experts(cold_by_layer, "fp16"),
    }


@torch.inference_mode()
def run_ablation_mixed_precision(
    src: _SafetensorsSource,
    cfg: ModelConfig,
    raw_cfg: dict[str, Any],
    datasets: EvalDatasets,
    device: torch.device,
    *,
    microbatch_size: int = 4,
    eval_routing_counts: dict[int, list[int]] | None = None,
    cached_fp16_hidden: torch.Tensor | None = None,
    expert_upgrade_fraction: float = 0.125,
) -> dict[str, Any]:
    """Runs Ablation 3 (Mixed-Precision Layer Sensitivity) with exact VRAM byte accounting."""
    # If we don't yet have per-layer FP16 eval routing counts, collect them in a quick FP16 pass
    # (which also gives us cached_fp16_hidden so we don't duplicate work!).
    routing_counts = dict(eval_routing_counts) if eval_routing_counts is not None else {}
    fp16_hidden_final = cached_fp16_hidden
    if fp16_hidden_final is None or any(
        _is_moe_layer(raw_cfg, cfg, l) and l not in routing_counts
        for l in range(cfg.num_hidden_layers)
    ):
        h_fp16 = _load_embed_hidden(src, datasets.eval_tokens)
        for l_idx in range(cfg.num_hidden_layers):
            lw = _load_layer_fp16(src, cfg, raw_cfg, l_idx, device)
            h_post, norm2, _, _ = _run_attention_batched(
                h_fp16,
                lw.ln1_w,
                lw.q_norm_w,
                lw.k_norm_w,
                lw.w_qkv,
                lw.qkv_bias,
                lw.w_o,
                lw.o_bias,
                lw.ln2_w,
                cfg,
                device,
                microbatch_size=microbatch_size,
            )
            if lw.is_moe:
                assert lw.router_w is not None and lw.experts_gate is not None
                assert lw.experts_up is not None and lw.experts_down is not None
                topk_ids, topk_w = _route_tokens(norm2, lw.router_w, cfg, router_mode="fp16")
                moe_out = torch.zeros_like(norm2, dtype=torch.float32)
                counts_l: list[int] = []
                for e in range(cfg.num_experts):
                    tok_idx, slot_idx = torch.where(topk_ids == e)
                    counts_l.append(int(tok_idx.numel()))
                    if tok_idx.numel() == 0:
                        continue
                    x_e = norm2[tok_idx]
                    g_e = F.linear(x_e, lw.experts_gate[e])
                    u_e = F.linear(x_e, lw.experts_up[e])
                    sw_e = (F.silu(g_e.float()) * u_e.float()).to(torch.float16)
                    y_e = F.linear(sw_e, lw.experts_down[e]).to(torch.float32)
                    moe_out.index_add_(0, tok_idx, y_e * topk_w[tok_idx, slot_idx].unsqueeze(-1))
                routing_counts[l_idx] = counts_l
                h_fp16 = (h_post + moe_out.view_as(h_post).to(torch.float16).to("cpu")).contiguous()
            else:
                assert lw.dense_gate is not None and lw.dense_up is not None and lw.dense_down is not None
                g_e = F.linear(norm2, lw.dense_gate)
                u_e = F.linear(norm2, lw.dense_up)
                sw_e = (F.silu(g_e.float()) * u_e.float()).to(torch.float16)
                y_e = F.linear(sw_e, lw.dense_down)
                h_fp16 = (h_post + y_e.view_as(h_post).to("cpu")).contiguous()
            del lw, h_post, norm2
            if device.type == "cuda":
                torch.cuda.empty_cache()
        fp16_hidden_final = h_fp16

    policies_by_name = _build_mixed_precision_policies(
        cfg, raw_cfg, routing_counts, expert_upgrade_fraction=expert_upgrade_fraction
    )

    # Stream all non-fp16 variants together (reusing fp16_hidden_final!)
    active_names = [n for n in policies_by_name if n != "fp16_ref"]
    embed_eval = _load_embed_hidden(src, datasets.eval_tokens)
    hidden_eval: dict[str, torch.Tensor] = {n: embed_eval.clone() for n in active_names}
    del embed_eval

    for l_idx in range(cfg.num_hidden_layers):
        lw = _load_layer_fp16(src, cfg, raw_cfg, l_idx, device)

        # Cache per-mode quantized attention weights for layer l (at most 4 modes!)
        attn_modes_needed = {policies_by_name[n][l_idx].attn_mode for n in active_names}
        qkv_by_mode = {m: _dequant_by_mode(lw.w_qkv, m) for m in attn_modes_needed}
        o_by_mode = {m: _dequant_by_mode(lw.w_o, m) for m in attn_modes_needed}

        # Precompute per-mode dense MLP weights if dense layer
        dense_by_mode: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if not lw.is_moe:
            assert lw.dense_gate is not None and lw.dense_up is not None and lw.dense_down is not None
            d_modes = {policies_by_name[n][l_idx].dense_mlp_mode for n in active_names}
            for m in d_modes:
                dense_by_mode[m] = (
                    _dequant_by_mode(lw.dense_gate, m),
                    _dequant_by_mode(lw.dense_up, m),
                    _dequant_by_mode(lw.dense_down, m),
                )

        # Precompute per-expert mode cache on demand? Even better: for MoE layers, we loop
        # over variants; to avoid re-quantizing the same expert 10x in the same mode, we can
        # run attention for all variants, then for each expert e dequantize only the distinct
        # modes needed for expert e (at most 4: fp16, w4_asym, w4_sym, w8_g128), OR cache
        # per-expert on the fly! Let's check memory:
        # If we run variant-by-variant for attention, wait: keeping 12 variants' norm2 on GPU
        # would be 12 * 128 MiB = 1.5 GB! Better: keep `h_post` and `topk` on CPU per variant
        # OR simply quantize on the fly per variant (dequant_raw_w4a16 on GPU takes ~0.05 ms
        # per expert -> 64 * 12 * 0.05 ms = 38 ms per layer!).
        # Wait: let's check! 64 experts × 3 projections × 0.05 ms = ~10 ms per variant per layer!
        # Across 16 layers × 12 variants = ~1.9 seconds total, with ZERO extra GPU memory!
        # Let's do variant-by-variant with cached attention weights -> peak VRAM stays ~1.1 GB!
        for v_name in active_names:
            pol = policies_by_name[v_name][l_idx]
            h_post_v, norm2_v, _, _ = _run_attention_batched(
                hidden_eval[v_name],
                lw.ln1_w,
                lw.q_norm_w,
                lw.k_norm_w,
                qkv_by_mode[pol.attn_mode],
                lw.qkv_bias,
                o_by_mode[pol.attn_mode],
                lw.o_bias,
                lw.ln2_w,
                cfg,
                device,
                microbatch_size=microbatch_size,
            )

            if lw.is_moe:
                assert lw.router_w is not None and lw.experts_gate is not None
                assert lw.experts_up is not None and lw.experts_down is not None
                topk_ids_v, topk_w_v = _route_tokens(
                    norm2_v, lw.router_w, cfg, router_mode=pol.router_mode
                )
                moe_v = torch.zeros_like(norm2_v, dtype=torch.float32)
                for e in range(cfg.num_experts):
                    tok_idx, slot_idx = torch.where(topk_ids_v == e)
                    if tok_idx.numel() == 0:
                        continue
                    e_mode = pol.expert_mode(e)
                    wg_q = _dequant_by_mode(lw.experts_gate[e], e_mode)
                    wu_q = _dequant_by_mode(lw.experts_up[e], e_mode)
                    wd_q = _dequant_by_mode(lw.experts_down[e], e_mode)
                    x_e = norm2_v[tok_idx]
                    g_e = F.linear(x_e, wg_q)
                    u_e = F.linear(x_e, wu_q)
                    sw_e = (F.silu(g_e.float()) * u_e.float()).to(torch.float16)
                    y_e = F.linear(sw_e, wd_q).to(torch.float32)
                    moe_v.index_add_(0, tok_idx, y_e * topk_w_v[tok_idx, slot_idx].unsqueeze(-1))
                    del wg_q, wu_q, wd_q
                hidden_eval[v_name] = (
                    h_post_v + moe_v.view_as(h_post_v).to(torch.float16).to("cpu")
                ).contiguous()
                del moe_v, topk_ids_v, topk_w_v
            else:
                dg_q, du_q, dd_q = dense_by_mode[pol.dense_mlp_mode]
                g_v = F.linear(norm2_v, dg_q)
                u_v = F.linear(norm2_v, du_q)
                sw_v = (F.silu(g_v.float()) * u_v.float()).to(torch.float16)
                y_v = F.linear(sw_v, dd_q)
                hidden_eval[v_name] = (h_post_v + y_v.view_as(h_post_v).to("cpu")).contiguous()
            del h_post_v, norm2_v

        del lw, qkv_by_mode, o_by_mode, dense_by_mode
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert fp16_hidden_final is not None
    hidden_eval["fp16_ref"] = fp16_hidden_final
    final_norm_w, lm_head_w = _load_final_head(src, cfg)
    ppl_kl = evaluate_hidden_states_ppl_and_kl(
        hidden_eval,
        "fp16_ref",
        datasets.eval_tokens,
        final_norm_w,
        lm_head_w,
        cfg,
        device,
    )
    del final_norm_w, lm_head_w, hidden_eval
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Exact VRAM accounting & efficiency metrics vs `all_w4_asym` baseline
    base_bytes_info = compute_model_weight_bytes(cfg, raw_cfg, policies_by_name["all_w4_asym"])
    base_mib = base_bytes_info["total_bytes"] / (1024.0 * 1024.0)
    base_ppl = ppl_kl["all_w4_asym"]["ppl"]
    base_kl = ppl_kl["all_w4_asym"]["kl_div"]

    variant_reports: dict[str, Any] = {}
    for v_name, pols in policies_by_name.items():
        b_info = compute_model_weight_bytes(cfg, raw_cfg, pols)
        w_mib = b_info["total_bytes"] / (1024.0 * 1024.0)
        delta_mib = w_mib - base_mib
        overhead_pct = (100.0 * delta_mib / base_mib) if base_mib > 0.0 else 0.0

        v_ppl = ppl_kl[v_name]["ppl"]
        v_kl = ppl_kl[v_name]["kl_div"]
        ppl_red = (base_ppl - v_ppl) if (math.isfinite(base_ppl) and math.isfinite(v_ppl)) else None
        kl_red = (base_kl - v_kl) if (math.isfinite(base_kl) and math.isfinite(v_kl)) else None
        ppl_red_per_100 = (
            (ppl_red / (delta_mib / 100.0)) if (ppl_red is not None and delta_mib > 1e-9) else None
        )
        kl_red_per_100 = (
            (kl_red / (delta_mib / 100.0)) if (kl_red is not None and delta_mib > 1e-9) else None
        )

        variant_reports[v_name] = {
            **ppl_kl[v_name],
            "weight_bytes": b_info["total_bytes"],
            "weight_mib": w_mib,
            "weight_breakdown_bytes": b_info,
            "delta_mib_vs_w4_baseline": delta_mib,
            "vram_overhead_pct": overhead_pct,
            "ppl_reduction_vs_w4_baseline": ppl_red,
            "ppl_reduction_per_100mib": ppl_red_per_100,
            "kl_reduction_per_100mib": kl_red_per_100,
        }

    return {
        "baseline_variant": "all_w4_asym",
        "expert_upgrade_fraction": expert_upgrade_fraction,
        "experts_upgraded_per_moe_layer": max(1, int(round(expert_upgrade_fraction * cfg.num_experts))),
        "variants": variant_reports,
    }


# ---------------------------------------------------------------------------
# Real-Engine C++ Cross-Check Hook (`baryte_generate` vs Python Dequant Ref)
# ---------------------------------------------------------------------------


def find_baryte_generate_bin(explicit_path: Path | None = None) -> Path:
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Specified --baryte-bin not found: {explicit_path}")
        return explicit_path
    repo_root = Path(__file__).resolve().parents[2]
    bin_name = "baryte_generate.exe" if sys.platform == "win32" else "baryte_generate"
    for candidate in (
        repo_root / "build" / bin_name,
        repo_root / "build" / "Release" / bin_name,
        repo_root / "build" / "Debug" / bin_name,
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate {bin_name} under {repo_root / 'build'}; pass --baryte-bin explicitly."
    )


def _dequant_baryte_linear_from_src(
    src: _SafetensorsSource,
    prefix: str,
    out_features: int,
    in_features: int,
    device: torch.device,
) -> torch.Tensor:
    if src.has(f"{prefix}.weight"):
        return to_fp16_checked(src.get(f"{prefix}.weight"), f"{prefix}.weight").to(device)
    qw = src.get(f"{prefix}.qweight").to(device)
    sc = src.get(f"{prefix}.scales").to(device)
    qz = src.get(f"{prefix}.qzeros").to(device) if src.has(f"{prefix}.qzeros") else None
    return dequant_w4a16_tensor(qw, sc, qz, out_features, in_features, group_size=W4A16_GROUP_SIZE)


@torch.inference_mode()
def _python_dequant_forward_logits(
    ckpt_dir: Path,
    token_seq: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Runs Python dequantized-FP16 reference on a `baryte_w4a16_v1` or HF FP16 checkpoint.

    Returns logits `[len(token_seq), vocab_size]` in FP32 on CPU.
    """
    raw_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg = parse_model_config(raw_cfg)
    quant_manifest_path = ckpt_dir / "baryte_quant.json"
    qmanifest = (
        json.loads(quant_manifest_path.read_text(encoding="utf-8"))
        if quant_manifest_path.is_file()
        else {}
    )
    is_baryte_packed = qmanifest.get("format") == "baryte_w4a16_v1"
    interleaved_gu = bool(qmanifest.get("interleaved_gate_up", False))

    toks = torch.tensor([token_seq], dtype=torch.long)  # [1, S]
    with _SafetensorsSource(ckpt_dir) as src:
        hidden_cpu = _load_embed_hidden(src, toks)  # [1, S, H]
        h = cfg.hidden_size
        q_dim = cfg.q_dim
        kv_dim = cfg.kv_dim
        qkv_dim = q_dim + 2 * kv_dim

        for l_idx in range(cfg.num_hidden_layers):
            lp = f"model.layers.{l_idx}"
            ln1_w = to_fp16_checked(src.get(f"{lp}.input_layernorm.weight"), f"{lp}.ln1").to(device)
            ln2_w = to_fp16_checked(src.get(f"{lp}.post_attention_layernorm.weight"), f"{lp}.ln2").to(
                device
            )
            q_norm_w = to_fp16_checked(src.get(f"{lp}.self_attn.q_norm.weight"), f"{lp}.q_norm").to(
                device
            )
            k_norm_w = to_fp16_checked(src.get(f"{lp}.self_attn.k_norm.weight"), f"{lp}.k_norm").to(
                device
            )

            if is_baryte_packed and (
                src.has(f"{lp}.self_attn.qkv_proj.weight")
                or src.has(f"{lp}.self_attn.qkv_proj.qweight")
            ):
                w_qkv = _dequant_baryte_linear_from_src(
                    src, f"{lp}.self_attn.qkv_proj", qkv_dim, h, device
                )
                qkv_bias = (
                    to_fp16_checked(src.get(f"{lp}.self_attn.qkv_proj.bias"), f"{lp}.qkv_bias").to(
                        device
                    )
                    if src.has(f"{lp}.self_attn.qkv_proj.bias")
                    else None
                )
            else:
                w_q = _dequant_baryte_linear_from_src(src, f"{lp}.self_attn.q_proj", q_dim, h, device)
                w_k = _dequant_baryte_linear_from_src(src, f"{lp}.self_attn.k_proj", kv_dim, h, device)
                w_v = _dequant_baryte_linear_from_src(src, f"{lp}.self_attn.v_proj", kv_dim, h, device)
                w_qkv = torch.cat((w_q, w_k, w_v), dim=0).contiguous()
                qb_n = f"{lp}.self_attn.q_proj.bias"
                kb_n = f"{lp}.self_attn.k_proj.bias"
                vb_n = f"{lp}.self_attn.v_proj.bias"
                if cfg.attention_bias or src.has(qb_n) or src.has(kb_n) or src.has(vb_n):
                    qb = (
                        to_fp16_checked(src.get(qb_n), qb_n)
                        if src.has(qb_n)
                        else torch.zeros((q_dim,), dtype=torch.float16)
                    )
                    kb = (
                        to_fp16_checked(src.get(kb_n), kb_n)
                        if src.has(kb_n)
                        else torch.zeros((kv_dim,), dtype=torch.float16)
                    )
                    vb = (
                        to_fp16_checked(src.get(vb_n), vb_n)
                        if src.has(vb_n)
                        else torch.zeros((kv_dim,), dtype=torch.float16)
                    )
                    qkv_bias = torch.cat((qb, kb, vb), dim=0).to(device)
                else:
                    qkv_bias = None

            w_o = _dequant_baryte_linear_from_src(src, f"{lp}.self_attn.o_proj", h, q_dim, device)
            o_bias = (
                to_fp16_checked(src.get(f"{lp}.self_attn.o_proj.bias"), f"{lp}.o_bias").to(device)
                if src.has(f"{lp}.self_attn.o_proj.bias")
                else None
            )

            h_post, norm2, _, _ = _run_attention_batched(
                hidden_cpu,
                ln1_w,
                q_norm_w,
                k_norm_w,
                w_qkv,
                qkv_bias,
                w_o,
                o_bias,
                ln2_w,
                cfg,
                device,
                microbatch_size=1,
            )

            if _is_moe_layer(raw_cfg, cfg, l_idx):
                router_w = _dequant_baryte_linear_from_src(
                    src, f"{lp}.mlp.gate", cfg.num_experts, h, device
                )
                topk_ids, topk_w = _route_tokens(norm2, router_w, cfg, router_mode="fp16")
                moe_out = torch.zeros_like(norm2, dtype=torch.float32)
                i_moe = cfg.moe_intermediate_size

                stacked_gu_q = src.has(f"{lp}.mlp.experts.gate_up_proj.qweight")
                stacked_gu_f = src.has(f"{lp}.mlp.experts.gate_up_proj.weight")
                stacked_g_q = src.has(f"{lp}.mlp.experts.gate_proj.qweight")
                stacked_g_f = src.has(f"{lp}.mlp.experts.gate_proj.weight")
                stacked_d_q = src.has(f"{lp}.mlp.experts.down_proj.qweight")
                stacked_d_f = src.has(f"{lp}.mlp.experts.down_proj.weight")

                gu_qw = src.get(f"{lp}.mlp.experts.gate_up_proj.qweight") if stacked_gu_q else None
                gu_sc = src.get(f"{lp}.mlp.experts.gate_up_proj.scales") if stacked_gu_q else None
                gu_qz = (
                    src.get(f"{lp}.mlp.experts.gate_up_proj.qzeros")
                    if stacked_gu_q and src.has(f"{lp}.mlp.experts.gate_up_proj.qzeros")
                    else None
                )
                gu_fp = src.get(f"{lp}.mlp.experts.gate_up_proj.weight") if stacked_gu_f else None

                g_qw = src.get(f"{lp}.mlp.experts.gate_proj.qweight") if stacked_g_q else None
                g_sc = src.get(f"{lp}.mlp.experts.gate_proj.scales") if stacked_g_q else None
                g_qz = (
                    src.get(f"{lp}.mlp.experts.gate_proj.qzeros")
                    if stacked_g_q and src.has(f"{lp}.mlp.experts.gate_proj.qzeros")
                    else None
                )
                g_fp = src.get(f"{lp}.mlp.experts.gate_proj.weight") if stacked_g_f else None

                u_qw = src.get(f"{lp}.mlp.experts.up_proj.qweight") if stacked_g_q else None
                u_sc = src.get(f"{lp}.mlp.experts.up_proj.scales") if stacked_g_q else None
                u_qz = (
                    src.get(f"{lp}.mlp.experts.up_proj.qzeros")
                    if stacked_g_q and src.has(f"{lp}.mlp.experts.up_proj.qzeros")
                    else None
                )
                u_fp = src.get(f"{lp}.mlp.experts.up_proj.weight") if stacked_g_f else None

                d_qw = src.get(f"{lp}.mlp.experts.down_proj.qweight") if stacked_d_q else None
                d_sc = src.get(f"{lp}.mlp.experts.down_proj.scales") if stacked_d_q else None
                d_qz = (
                    src.get(f"{lp}.mlp.experts.down_proj.qzeros")
                    if stacked_d_q and src.has(f"{lp}.mlp.experts.down_proj.qzeros")
                    else None
                )
                d_fp = src.get(f"{lp}.mlp.experts.down_proj.weight") if stacked_d_f else None

                for e in range(cfg.num_experts):
                    tok_idx, slot_idx = torch.where(topk_ids == e)
                    if tok_idx.numel() == 0:
                        continue
                    if stacked_gu_q:
                        assert gu_qw is not None and gu_sc is not None
                        w_gu = dequant_w4a16_tensor(
                            gu_qw[e].to(device),
                            gu_sc[e].to(device),
                            None if gu_qz is None else gu_qz[e].to(device),
                            2 * i_moe,
                            h,
                        )
                        wg, wu = (
                            deinterleave_gate_up(w_gu)
                            if interleaved_gu
                            else (w_gu[:i_moe], w_gu[i_moe:])
                        )
                    elif stacked_gu_f:
                        assert gu_fp is not None
                        w_gu = to_fp16_checked(gu_fp[e], f"{lp}.e{e}.gu").to(device)
                        wg, wu = (
                            deinterleave_gate_up(w_gu)
                            if interleaved_gu
                            else (w_gu[:i_moe], w_gu[i_moe:])
                        )
                    elif stacked_g_q:
                        assert g_qw is not None and g_sc is not None and u_qw is not None and u_sc is not None
                        wg = dequant_w4a16_tensor(
                            g_qw[e].to(device),
                            g_sc[e].to(device),
                            None if g_qz is None else g_qz[e].to(device),
                            i_moe,
                            h,
                        )
                        wu = dequant_w4a16_tensor(
                            u_qw[e].to(device),
                            u_sc[e].to(device),
                            None if u_qz is None else u_qz[e].to(device),
                            i_moe,
                            h,
                        )
                    elif stacked_g_f:
                        assert g_fp is not None and u_fp is not None
                        wg = to_fp16_checked(g_fp[e], f"{lp}.e{e}.g").to(device)
                        wu = to_fp16_checked(u_fp[e], f"{lp}.e{e}.u").to(device)
                    else:
                        wg = _dequant_baryte_linear_from_src(
                            src, f"{lp}.mlp.experts.{e}.gate_proj", i_moe, h, device
                        )
                        wu = _dequant_baryte_linear_from_src(
                            src, f"{lp}.mlp.experts.{e}.up_proj", i_moe, h, device
                        )

                    if stacked_d_q:
                        assert d_qw is not None and d_sc is not None
                        wd = dequant_w4a16_tensor(
                            d_qw[e].to(device),
                            d_sc[e].to(device),
                            None if d_qz is None else d_qz[e].to(device),
                            h,
                            i_moe,
                        )
                    elif stacked_d_f:
                        assert d_fp is not None
                        wd = to_fp16_checked(d_fp[e], f"{lp}.e{e}.d").to(device)
                    else:
                        wd = _dequant_baryte_linear_from_src(
                            src, f"{lp}.mlp.experts.{e}.down_proj", h, i_moe, device
                        )

                    x_e = norm2[tok_idx]
                    g_e = F.linear(x_e, wg)
                    u_e = F.linear(x_e, wu)
                    sw_e = (F.silu(g_e.float()) * u_e.float()).to(torch.float16)
                    y_e = F.linear(sw_e, wd).to(torch.float32)
                    moe_out.index_add_(0, tok_idx, y_e * topk_w[tok_idx, slot_idx].unsqueeze(-1))

                hidden_cpu = (
                    h_post + moe_out.view_as(h_post).to(torch.float16).to("cpu")
                ).contiguous()
            else:
                inter = cfg.intermediate_size
                dg = _dequant_baryte_linear_from_src(src, f"{lp}.mlp.gate_proj", inter, h, device)
                du = _dequant_baryte_linear_from_src(src, f"{lp}.mlp.up_proj", inter, h, device)
                dd = _dequant_baryte_linear_from_src(src, f"{lp}.mlp.down_proj", h, inter, device)
                g_v = F.linear(norm2, dg)
                u_v = F.linear(norm2, du)
                sw_v = (F.silu(g_v.float()) * u_v.float()).to(torch.float16)
                y_v = F.linear(sw_v, dd)
                hidden_cpu = (h_post + y_v.view_as(h_post).to("cpu")).contiguous()

        norm_w = to_fp16_checked(src.get("model.norm.weight"), "model.norm.weight").to(device)
        if cfg.tie_word_embeddings or (
            not src.has("lm_head.weight") and not src.has("lm_head.qweight")
        ):
            lm_w = to_fp16_checked(
                src.get("model.embed_tokens.weight"), "model.embed_tokens.weight"
            ).to(device)
        else:
            lm_w = _dequant_baryte_linear_from_src(src, "lm_head", cfg.vocab_size, h, device)

        h_final = _rms_norm(hidden_cpu[0].to(device=device, dtype=torch.float16), norm_w, cfg.rms_norm_eps)
        logits = F.linear(h_final, lm_w).to(device="cpu", dtype=torch.float32)
        return logits


def crosscheck_baryte_generate(
    checkpoint_dir: str | Path,
    prompt_token_ids: list[int],
    *,
    max_new_tokens: int = 8,
    baryte_bin: Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Cross-checks C++ `baryte_generate` against Python dequantized-FP16 reference.

    Runs `baryte_generate --dump-logits`, runs the Python dequantized reference on the
    exact same sequence (`prompt + cpp_generated[:-1]`), and reports scale-aware parity,
    KL-divergence, step-by-step greedy match, and continuation PPL agreement.
    """
    ckpt_path = Path(checkpoint_dir)
    bin_path = find_baryte_generate_bin(baryte_bin)
    work_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    with tempfile.TemporaryDirectory(prefix="baryte_crosscheck_") as td:
        dump_path = Path(td) / "cpp_step_logits.safetensors"
        cmd = [
            str(bin_path),
            "--model-dir",
            str(ckpt_path),
            "--token-ids",
            ",".join(str(t) for t in prompt_token_ids),
            "--max-new-tokens",
            str(max_new_tokens),
            "--ignore-eos",
            "--dump-logits",
            str(dump_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"baryte_generate failed (rc={proc.returncode})\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        cpp_payload = json.loads(proc.stdout)
        cpp_step_logits = load_file(str(dump_path))["step_logits"].to(torch.float32)

    cpp_gen_ids: list[int] = [int(t) for t in cpp_payload["generated_token_ids"]]
    full_seq = list(prompt_token_ids) + cpp_gen_ids[:-1]
    py_all_logits = _python_dequant_forward_logits(ckpt_path, full_seq, work_device)
    prompt_len = len(prompt_token_ids)
    py_step_logits = py_all_logits[prompt_len - 1 : prompt_len - 1 + max_new_tokens]

    report: ParityReport = compute_parity(
        cpp_step_logits,
        py_step_logits,
        compute_kl=True,
        atol=2e-3,
        rtol=5e-3,
    )
    py_step_greedy = py_step_logits.argmax(dim=-1).tolist()
    step_matches = [int(a == b) for a, b in zip(cpp_gen_ids, py_step_greedy)]

    # Continuation perplexity agreement on the generated tokens
    tgt = torch.tensor(cpp_gen_ids, dtype=torch.long)
    cpp_nll = float(F.cross_entropy(cpp_step_logits.to(torch.float64), tgt).item())
    py_nll = float(F.cross_entropy(py_step_logits.to(torch.float64), tgt).item())
    cpp_ppl = math.exp(min(cpp_nll, 700.0))
    py_ppl = math.exp(min(py_nll, 700.0))

    return {
        "checkpoint_dir": str(ckpt_path),
        "baryte_bin": str(bin_path),
        "prompt_len": prompt_len,
        "max_new_tokens": max_new_tokens,
        "cpp_generated_token_ids": cpp_gen_ids,
        "py_teacher_forced_top1_ids": py_step_greedy,
        "greedy_exact_match": all(m == 1 for m in step_matches),
        "greedy_match_rate": float(sum(step_matches)) / float(max(len(step_matches), 1)),
        "parity": {
            "all_finite": report.all_finite,
            "max_abs_err": report.max_abs_err,
            "mean_abs_err": report.mean_abs_err,
            "rmse": report.rmse,
            "max_token_rel_rmse": report.max_token_rel_rmse,
            "cosine_sim": report.cosine_sim,
            "kl_div": report.kl_div,
            "elem_tol_violations": report.elem_tol_violations,
        },
        "continuation_ppl": {
            "cpp_ppl": cpp_ppl,
            "py_ppl": py_ppl,
            "abs_diff": abs(cpp_ppl - py_ppl),
            "rel_diff": abs(cpp_ppl - py_ppl) / max(py_ppl, 1e-12),
        },
    }


# ---------------------------------------------------------------------------
# Full Study Orchestrator & Markdown Formatter
# ---------------------------------------------------------------------------


def run_moe_quant_study(
    model_dir: str | Path,
    *,
    ablations: tuple[str, ...] = SUPPORTED_ABLATIONS,
    dataset: str = "wikitext2",
    text_file: Path | None = None,
    cache_dir: Path | None = None,
    eval_seq_len: int = 512,
    max_eval_seqs: int = 64,
    calib_seq_len: int = 128,
    standard_calib_seqs: int = 4,
    balanced_calib_seqs: int = 32,
    microbatch_size: int = 4,
    awq_n_grid: int = 16,
    gptq_damp: float = 0.01,
    cold_methods: tuple[str, ...] = ("rtn_sym", "rtn_asym", "awq_asym", "gptq_sym", "gptq_asym"),
    router_bodies: tuple[str, ...] = ("fp16", "w4_asym"),
    expert_upgrade_fraction: float = 0.125,
    seed: int = 42,
    greedy_coverage: bool = True,
    device: str | None = None,
    verify_baryte_checkpoint: Path | None = None,
    baryte_bin: Path | None = None,
    verify_max_new_tokens: int = 8,
) -> dict[str, Any]:
    """Runs the selected D2.5 MoE quantization sensitivity ablations and returns a JSON report."""
    for ab in ablations:
        if ab not in SUPPORTED_ABLATIONS:
            raise ValueError(f"Unsupported ablation={ab!r}; expected subset of {SUPPORTED_ABLATIONS}")

    t_start = time.perf_counter()
    m_dir = Path(model_dir)
    raw_cfg = json.loads((m_dir / "config.json").read_text(encoding="utf-8"))
    cfg = parse_model_config(raw_cfg)

    work_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if work_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(work_device)

    datasets = prepare_datasets(
        dataset=dataset,
        model_dir=m_dir,
        cfg=cfg,
        eval_seq_len=eval_seq_len,
        max_eval_seqs=max_eval_seqs,
        calib_seq_len=calib_seq_len,
        standard_calib_seqs=standard_calib_seqs,
        balanced_calib_seqs=balanced_calib_seqs,
        cache_dir=cache_dir,
        text_file=text_file,
        seed=seed,
        greedy_coverage=greedy_coverage,
    )

    ablation_results: dict[str, Any] = {}
    cached_fp16_hidden: torch.Tensor | None = None
    cached_eval_routing: dict[int, list[int]] | None = None

    with _SafetensorsSource(m_dir) as src:
        if "cold_expert" in ablations:
            t0 = time.perf_counter()
            cold_rep, cached_fp16_hidden, cached_eval_routing = run_ablation_cold_expert(
                src,
                cfg,
                raw_cfg,
                datasets,
                work_device,
                microbatch_size=microbatch_size,
                awq_n_grid=awq_n_grid,
                gptq_damp=gptq_damp,
                methods=cold_methods,
            )
            cold_rep["wall_time_sec"] = time.perf_counter() - t0
            ablation_results["cold_expert"] = cold_rep

        if "router" in ablations:
            t0 = time.perf_counter()
            router_rep, fp16_h = run_ablation_router(
                src,
                cfg,
                raw_cfg,
                datasets,
                work_device,
                microbatch_size=microbatch_size,
                bodies=router_bodies,
                cached_fp16_hidden=cached_fp16_hidden,
            )
            if cached_fp16_hidden is None and fp16_h is not None:
                cached_fp16_hidden = fp16_h
            router_rep["wall_time_sec"] = time.perf_counter() - t0
            ablation_results["router"] = router_rep

        if "mixed_precision" in ablations:
            t0 = time.perf_counter()
            mixed_rep = run_ablation_mixed_precision(
                src,
                cfg,
                raw_cfg,
                datasets,
                work_device,
                microbatch_size=microbatch_size,
                eval_routing_counts=cached_eval_routing,
                cached_fp16_hidden=cached_fp16_hidden,
                expert_upgrade_fraction=expert_upgrade_fraction,
            )
            mixed_rep["wall_time_sec"] = time.perf_counter() - t0
            ablation_results["mixed_precision"] = mixed_rep

    crosscheck_result: dict[str, Any] | None = None
    if verify_baryte_checkpoint is not None:
        prompt_ids = datasets.eval_tokens[0, : min(16, int(datasets.eval_tokens.shape[1]))].tolist()
        crosscheck_result = crosscheck_baryte_generate(
            verify_baryte_checkpoint,
            prompt_ids,
            max_new_tokens=verify_max_new_tokens,
            baryte_bin=baryte_bin,
            device=str(work_device),
        )

    device_name = (
        torch.cuda.get_device_name(work_device) if work_device.type == "cuda" else "cpu"
    )
    return {
        "schema_version": "baryte_moe_quant_study_v1",
        "model": {
            "model_dir": str(m_dir),
            "model_type": cfg.model_type,
            "num_hidden_layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "num_experts": cfg.num_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "vocab_size": cfg.vocab_size,
        },
        "dataset": {
            "name": datasets.dataset_name,
            **datasets.meta,
        },
        "runtime": {
            "device": str(work_device),
            "device_name": device_name,
            "peak_vram_mib": get_peak_vram_mib(work_device),
            "peak_host_rss_mib": get_peak_rss_mib(),
            "wall_time_sec": time.perf_counter() - t_start,
        },
        "ablations": ablation_results,
        "baryte_crosscheck": crosscheck_result,
    }


def _fmt_float(val: float | None, fmt: str = ".4f") -> str:
    if val is None:
        return "-"
    if not math.isfinite(val):
        return "inf"
    return format(val, fmt)


def format_markdown_report(report: dict[str, Any]) -> str:
    """Formats a `run_moe_quant_study` report dictionary into concise Markdown tables."""
    lines: list[str] = []
    m = report["model"]
    d = report["dataset"]
    rt = report["runtime"]

    lines.append(f"# MoE Quantization Sensitivity Study — `{m['model_type']}`")
    lines.append("")
    lines.append(
        f"- **Model:** `{m['model_dir']}` (`L={m['num_hidden_layers']}`, `H={m['hidden_size']}`, "
        f"`E={m['num_experts']}`, `top_k={m['num_experts_per_tok']}`)"
    )
    lines.append(
        f"- **Dataset:** `{d['name']}` (`eval={d['eval_shape']}`, "
        f"`std_calib={d['standard_calib_shape']}`, `bal_calib={d['balanced_calib_shape']}`)"
    )
    lines.append(
        f"- **Runtime:** `{rt['device_name']}` | Peak VRAM: `{rt['peak_vram_mib']:.1f} MiB` | "
        f"Peak Host RSS: `{rt['peak_host_rss_mib']:.1f} MiB` | Wall Time: `{rt['wall_time_sec']:.2f}s`"
    )
    lines.append("")

    ablations = report.get("ablations", {})

    if "cold_expert" in ablations:
        ce = ablations["cold_expert"]
        lines.append("## Ablation 1 — Cold-Expert Calibration Collapse")
        lines.append("")
        lines.append("### Calibration Expert Coverage")
        lines.append(
            "| Calib Set | Tokens | Zero-Token Experts | <8 Token Experts | Min / Med / Max | Gini | Norm Entropy |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---:|")
        for c_name in ("standard", "balanced"):
            cc = ce["calibration_coverage"][c_name]
            lines.append(
                f"| `{c_name}` | {cc['calib_tokens']} | "
                f"{cc['zero_calib_experts']}/{cc['total_expert_slots']} ({100*cc['zero_calib_fraction']:.1f}%) | "
                f"{cc['low_calib_experts_lt8']}/{cc['total_expert_slots']} ({100*cc['low_calib_fraction_lt8']:.1f}%) | "
                f"{cc['min_tokens_per_expert']} / {cc['median_tokens_per_expert']:.1f} / {cc['max_tokens_per_expert']} | "
                f"{cc['mean_gini']:.4f} | {cc['mean_normalized_entropy']:.4f} |"
            )
        lines.append("")
        lines.append("### End-to-End PPL, KL, and Per-Bucket Expert Output Rel-RMSE")
        lines.append(
            "| Variant | Calib | PPL | ΔPPL | KL vs FP16 | Hot Rel-RMSE | Mid Rel-RMSE | Cold Rel-RMSE | RTN Fallbacks |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for v_name, v in ce["variants"].items():
            eb = v.get("eval_buckets", {})
            st = v.get("calibration_stats", {})
            hot_r = eb.get("hot", {}).get("output_rel_rmse") if eb else None
            mid_r = eb.get("mid", {}).get("output_rel_rmse") if eb else None
            cold_r = eb.get("cold", {}).get("output_rel_rmse") if eb else None
            fb = st.get("rtn_fallback_experts", 0) if st else 0
            lines.append(
                f"| `{v_name}` | `{v['calibration']}` | {_fmt_float(v['ppl'], '.4f')} | "
                f"{_fmt_float(v['delta_ppl_vs_fp16'], '+.4f')} | {_fmt_float(v['kl_div'], '.5f')} | "
                f"{_fmt_float(hot_r, '.4f')} | {_fmt_float(mid_r, '.4f')} | {_fmt_float(cold_r, '.4f')} | {fb} |"
            )
        lines.append("")

    if "router" in ablations:
        rt_ab = ablations["router"]
        lines.append("## Ablation 2 — Router Precision Sensitivity")
        lines.append("")
        lines.append(
            "| Variant | Body | Router | Local Top-k Flip | E2E Top-k Flip | Local Rank-1 Flip | Local Jaccard | PPL | KL vs FP16 |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        for v_name, v in rt_ab["variants"].items():
            lf = v["local_flip_mean"]
            ef = v["e2e_flip_mean"]
            lines.append(
                f"| `{v_name}` | `{v['body_precision']}` | `{v['router_precision']}` | "
                f"{100*lf['topk_set_flip_rate']:.2f}% | {100*ef['topk_set_flip_rate']:.2f}% | "
                f"{100*lf['rank1_flip_rate']:.2f}% | {lf['mean_jaccard']:.4f} | "
                f"{_fmt_float(v['ppl'], '.4f')} | {_fmt_float(v['kl_div'], '.5f')} |"
            )
        lines.append("")

    if "mixed_precision" in ablations:
        mp = ablations["mixed_precision"]
        lines.append("## Ablation 3 — Mixed-Precision Layer Sensitivity")
        lines.append("")
        lines.append(
            "| Config | Weight MiB | ΔMiB vs W4 | Overhead % | PPL | ΔPPL vs FP16 | KL vs FP16 | PPL Red / +100 MiB |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for v_name, v in mp["variants"].items():
            lines.append(
                f"| `{v_name}` | {v['weight_mib']:.2f} | {v['delta_mib_vs_w4_baseline']:+.2f} | "
                f"{v['vram_overhead_pct']:+.2f}% | {_fmt_float(v['ppl'], '.4f')} | "
                f"{_fmt_float(v['delta_ppl_vs_fp16'], '+.4f')} | {_fmt_float(v['kl_div'], '.5f')} | "
                f"{_fmt_float(v['ppl_reduction_per_100mib'], '.4f')} |"
            )
        lines.append("")

    cc = report.get("baryte_crosscheck")
    if cc is not None:
        p = cc["parity"]
        cp = cc["continuation_ppl"]
        lines.append("## Real-Engine C++ Cross-Check (`baryte_generate`)")
        lines.append("")
        lines.append(
            f"- **Checkpoint:** `{cc['checkpoint_dir']}` | **Greedy Exact Match:** `{cc['greedy_exact_match']}` "
            f"({100*cc['greedy_match_rate']:.1f}%)"
        )
        lines.append(
            f"- **Logit Parity:** `max_token_rel_rmse={p['max_token_rel_rmse']:.5f}`, "
            f"`cosine_sim={p['cosine_sim']:.6f}`, `kl_div={p['kl_div']:.6f}`"
        )
        lines.append(
            f"- **Continuation PPL:** C++ `{cp['cpp_ppl']:.4f}` vs Python `{cp['py_ppl']:.4f}` "
            f"(rel diff `{100*cp['rel_diff']:.4f}%`)"
        )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Layer-by-layer streaming MoE Quantization Sensitivity Suite (Baryte D2.5)."
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="FP16/BF16 HF model directory")
    parser.add_argument(
        "--ablations",
        type=str,
        default="all",
        help="Comma-separated list from {cold_expert,router,mixed_precision} or 'all'",
    )
    parser.add_argument(
        "--dataset",
        choices=["wikitext2", "synthetic"],
        default="wikitext2",
        help="Evaluation dataset ('wikitext2' or offline 'synthetic')",
    )
    parser.add_argument(
        "--text-file",
        type=Path,
        default=None,
        help="Optional local plain-text file overriding WikiText-2 download",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Cache directory for plain-text WikiText-2 splits",
    )
    parser.add_argument("--eval-seq-len", type=int, default=512, help="Eval sequence chunk length")
    parser.add_argument("--max-eval-seqs", type=int, default=64, help="Max eval sequence chunks")
    parser.add_argument("--calib-seq-len", type=int, default=128, help="Calibration sequence length")
    parser.add_argument(
        "--standard-calib-seqs", type=int, default=4, help="Number of narrow standard calib chunks"
    )
    parser.add_argument(
        "--balanced-calib-seqs", type=int, default=32, help="Number of diverse balanced calib chunks"
    )
    parser.add_argument(
        "--microbatch-size", type=int, default=4, help="Attention microbatch size in sequences"
    )
    parser.add_argument("--awq-n-grid", type=int, default=16, help="AWQ grid search steps")
    parser.add_argument("--gptq-damp", type=float, default=0.01, help="GPTQ Hessian damping ratio")
    parser.add_argument(
        "--cold-methods",
        type=str,
        default="rtn_sym,rtn_asym,awq_asym,gptq_sym,gptq_asym",
        help="Comma-separated methods for Ablation 1",
    )
    parser.add_argument(
        "--router-bodies",
        type=str,
        default="fp16,w4_asym",
        help="Comma-separated body precisions for Ablation 2 (fp16, w4_asym, w4_sym)",
    )
    parser.add_argument(
        "--expert-upgrade-fraction",
        type=float,
        default=0.125,
        help="Fraction of hot/cold experts upgraded per layer in Ablation 3 (default 0.125 = 12.5%%)",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic dataset")
    parser.add_argument(
        "--no-greedy-coverage",
        action="store_true",
        help="Disable greedy vocab diversity selection for balanced calibration",
    )
    parser.add_argument("--device", type=str, default=None, help="Execution device (cuda or cpu)")
    parser.add_argument(
        "--verify-baryte-checkpoint",
        type=Path,
        default=None,
        help="Optional `baryte_w4a16_v1` checkpoint dir to cross-check against C++ baryte_generate",
    )
    parser.add_argument(
        "--baryte-bin", type=Path, default=None, help="Optional explicit path to baryte_generate"
    )
    parser.add_argument(
        "--verify-max-new-tokens",
        type=int,
        default=8,
        help="Number of decode steps for C++ cross-check",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Path to write JSON report")
    parser.add_argument(
        "--output-md", type=Path, default=None, help="Optional path to write Markdown summary"
    )
    args = parser.parse_args()

    if args.ablations.strip().lower() == "all":
        ablation_tuple = SUPPORTED_ABLATIONS
    else:
        ablation_tuple = tuple(a.strip() for a in args.ablations.split(",") if a.strip())

    cold_methods = tuple(m.strip() for m in args.cold_methods.split(",") if m.strip())
    router_bodies = tuple(b.strip() for b in args.router_bodies.split(",") if b.strip())

    report = run_moe_quant_study(
        args.model_dir,
        ablations=ablation_tuple,
        dataset=args.dataset,
        text_file=args.text_file,
        cache_dir=args.cache_dir,
        eval_seq_len=args.eval_seq_len,
        max_eval_seqs=args.max_eval_seqs,
        calib_seq_len=args.calib_seq_len,
        standard_calib_seqs=args.standard_calib_seqs,
        balanced_calib_seqs=args.balanced_calib_seqs,
        microbatch_size=args.microbatch_size,
        awq_n_grid=args.awq_n_grid,
        gptq_damp=args.gptq_damp,
        cold_methods=cold_methods,
        router_bodies=router_bodies,
        expert_upgrade_fraction=args.expert_upgrade_fraction,
        seed=args.seed,
        greedy_coverage=not args.no_greedy_coverage,
        device=args.device,
        verify_baryte_checkpoint=args.verify_baryte_checkpoint,
        baryte_bin=args.baryte_bin,
        verify_max_new_tokens=args.verify_max_new_tokens,
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = format_markdown_report(report)
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md + "\n", encoding="utf-8")

    print(md)


if __name__ == "__main__":
    main()
