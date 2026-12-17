"""Lightweight pure-PyTorch layer-by-layer streaming W4A16 quantizer (RTN sym/asym & local AWQ).

Runs comfortably inside <= 6 GB VRAM locally on `mini-olmoe`, `mini-qwen3-moe`, and full
`OLMoE-1B-7B-0125-Instruct`, emitting directly into Baryte's canonical `baryte_w4a16_v1` format.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

from safetensors.torch import save_file

import torch
import torch.nn.functional as F

try:
    from tools.model_config import ModelConfig, parse_model_config
    from tools.repack_w4a16 import (
        W4A16_BITS,
        W4A16_FORMAT_NAME,
        W4A16_GATE_UP_INTERLEAVE_BLOCK,
        W4A16_GROUP_SIZE,
        W4A16_SYM_ZERO_POINT,
        W4A16_TILE_K,
        W4A16_TILE_N,
        _SafetensorsSource,
        dequant_raw_w4a16,
        interleave_gate_up as _interleave_gate_up_rows,
        pack_w4a16_tensor,
        save_baryte_w4a16_checkpoint,
        to_fp16_checked,
    )
except ImportError:
    _py_root = str(Path(__file__).resolve().parents[1])
    if _py_root not in sys.path:
        sys.path.insert(0, _py_root)
    from tools.model_config import ModelConfig, parse_model_config
    from tools.repack_w4a16 import (
        W4A16_BITS,
        W4A16_FORMAT_NAME,
        W4A16_GATE_UP_INTERLEAVE_BLOCK,
        W4A16_GROUP_SIZE,
        W4A16_SYM_ZERO_POINT,
        W4A16_TILE_K,
        W4A16_TILE_N,
        _SafetensorsSource,
        dequant_raw_w4a16,
        interleave_gate_up as _interleave_gate_up_rows,
        pack_w4a16_tensor,
        save_baryte_w4a16_checkpoint,
        to_fp16_checked,
    )

SUPPORTED_METHODS = ("rtn_sym", "rtn_asym", "awq_local")


def quantize_rtn_symmetric(
    weight: torch.Tensor,
    *,
    group_size: int = W4A16_GROUP_SIZE,
    clip_ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-wise symmetric INT4 RTN quantization (`q in [0, 15]`, implicit `zp = 8`)."""
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
    if group_size != W4A16_GROUP_SIZE:
        raise ValueError(f"Unsupported group_size={group_size}; expected {W4A16_GROUP_SIZE}")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    num_groups = (in_features + group_size - 1) // group_size
    padded_k = num_groups * group_size

    w32 = weight.to(dtype=torch.float32)
    if padded_k != in_features:
        w32 = F.pad(w32, (0, padded_k - in_features), value=0.0)
    w_g = w32.view(out_features, num_groups, group_size)

    max_abs = w_g.abs().amax(dim=-1) * float(clip_ratio)
    scales_f16 = (max_abs / 7.0).to(dtype=torch.float16)
    nonzero = scales_f16 > 0
    safe_scales = torch.where(nonzero, scales_f16.to(dtype=torch.float32), torch.ones_like(max_abs))

    q_signed = torch.where(
        nonzero.unsqueeze(-1),
        torch.round(w_g / safe_scales.unsqueeze(-1)).clamp(-8.0, 7.0),
        torch.zeros_like(w_g),
    )
    q_nk = (q_signed + float(W4A16_SYM_ZERO_POINT)).to(dtype=torch.uint8).reshape(
        out_features, padded_k
    )[:, :in_features].contiguous()
    return q_nk, scales_f16.contiguous()


def quantize_rtn_asymmetric(
    weight: torch.Tensor,
    *,
    group_size: int = W4A16_GROUP_SIZE,
    clip_ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group-wise asymmetric INT4 RTN quantization (`q, zp in [0, 15]`, `w ~ (q - zp) * scale`)."""
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
    if group_size != W4A16_GROUP_SIZE:
        raise ValueError(f"Unsupported group_size={group_size}; expected {W4A16_GROUP_SIZE}")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    num_groups = (in_features + group_size - 1) // group_size
    padded_k = num_groups * group_size

    w32 = weight.to(dtype=torch.float32)
    if padded_k != in_features:
        w32 = F.pad(w32, (0, padded_k - in_features), value=0.0)
    w_g = w32.view(out_features, num_groups, group_size)

    zeros_ref = torch.zeros((out_features, num_groups), dtype=torch.float32, device=w32.device)
    w_min = torch.minimum(w_g.amin(dim=-1) * float(clip_ratio), zeros_ref)
    w_max = torch.maximum(w_g.amax(dim=-1) * float(clip_ratio), zeros_ref)
    span = w_max - w_min

    scales_f16 = (span / 15.0).to(dtype=torch.float16)
    nonzero = scales_f16 > 0
    safe_scales = torch.where(nonzero, scales_f16.to(dtype=torch.float32), torch.ones_like(span))

    zp_f = torch.where(
        nonzero,
        torch.round(-w_min / safe_scales).clamp(0.0, 15.0),
        zeros_ref,
    )
    zeros_ng = zp_f.to(dtype=torch.uint8)

    q_u = torch.where(
        nonzero.unsqueeze(-1),
        (torch.round(w_g / safe_scales.unsqueeze(-1)) + zp_f.unsqueeze(-1)).clamp(0.0, 15.0),
        torch.zeros_like(w_g),
    )
    q_nk = q_u.to(dtype=torch.uint8).reshape(out_features, padded_k)[:, :in_features].contiguous()
    return q_nk, scales_f16.contiguous(), zeros_ng.contiguous()


def quantize_weight(
    weight: torch.Tensor,
    *,
    symmetric: bool,
    group_size: int = W4A16_GROUP_SIZE,
    clip_ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if symmetric:
        q_nk, scales_ng = quantize_rtn_symmetric(
            weight, group_size=group_size, clip_ratio=clip_ratio
        )
        return q_nk, scales_ng, None
    q_nk, scales_ng, zeros_ng = quantize_rtn_asymmetric(
        weight, group_size=group_size, clip_ratio=clip_ratio
    )
    return q_nk, scales_ng, zeros_ng


def search_awq_channel_scales(
    weights: list[torch.Tensor],
    act_in: torch.Tensor,
    *,
    symmetric: bool = False,
    group_size: int = W4A16_GROUP_SIZE,
    n_grid: int = 16,
    max_calib_rows: int = 128,
) -> torch.Tensor:
    """Grid-searches AWQ per-input-channel scales minimizing `||X W^T - (X/s) Q(W*s)^T||^2`."""
    in_features = int(weights[0].shape[1])
    device = weights[0].device
    if act_in.numel() == 0:
        return torch.ones((in_features,), dtype=torch.float32, device=device)

    x = act_in.reshape(-1, in_features).to(device=device, dtype=torch.float32)
    if x.shape[0] > max_calib_rows:
        step = max(1, x.shape[0] // max_calib_rows)
        x = x[::step][:max_calib_rows]

    x_mean = x.abs().mean(dim=0).clamp(min=1e-4)
    w_f32_list = [w.to(device=device, dtype=torch.float32) for w in weights]
    ref_outs = [x @ w.T for w in w_f32_list]

    best_err = float("inf")
    best_scales = torch.ones((in_features,), dtype=torch.float32, device=device)

    for step_idx in range(n_grid + 1):
        alpha = step_idx / float(n_grid)
        scales = x_mean.pow(alpha)
        s_min = scales.min().clamp(min=1e-6)
        s_max = scales.max().clamp(min=1e-6)
        scales = (scales / torch.sqrt(s_max * s_min)).clamp(min=0.05, max=20.0)
        inv_scales = 1.0 / scales
        x_scaled = x * inv_scales.unsqueeze(0)

        total_err = 0.0
        for w_f32, ref_y in zip(w_f32_list, ref_outs):
            w_scaled = w_f32 * scales.unsqueeze(0)
            q_nk, sc_ng, z_ng = quantize_weight(
                w_scaled, symmetric=symmetric, group_size=group_size
            )
            w_deq = dequant_raw_w4a16(q_nk, sc_ng, z_ng, group_size=group_size).to(torch.float32)
            err = (ref_y - (x_scaled @ w_deq.T)).pow(2).mean().item()
            total_err += err

        if total_err < best_err:
            best_err = total_err
            best_scales = scales

    return best_scales


def search_best_clip_ratio(
    weight: torch.Tensor,
    act_in: torch.Tensor,
    *,
    symmetric: bool = False,
    group_size: int = W4A16_GROUP_SIZE,
    candidates: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85),
    max_calib_rows: int = 128,
) -> float:
    """Selects output-MSE-optimal clipping ratio for projections without fusible upstream scales."""
    if act_in.numel() == 0:
        return 1.0
    in_features = int(weight.shape[1])
    device = weight.device
    x = act_in.reshape(-1, in_features).to(device=device, dtype=torch.float32)
    if x.shape[0] > max_calib_rows:
        step = max(1, x.shape[0] // max_calib_rows)
        x = x[::step][:max_calib_rows]
    w_f32 = weight.to(device=device, dtype=torch.float32)
    ref_y = x @ w_f32.T

    best_ratio = 1.0
    best_err = float("inf")
    for ratio in candidates:
        q_nk, sc_ng, z_ng = quantize_weight(
            w_f32, symmetric=symmetric, group_size=group_size, clip_ratio=ratio
        )
        w_deq = dequant_raw_w4a16(q_nk, sc_ng, z_ng, group_size=group_size).to(torch.float32)
        err = (ref_y - (x @ w_deq.T)).pow(2).mean().item()
        if err < best_err:
            best_err = err
            best_ratio = ratio
    return best_ratio


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.to(torch.float32)
    rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x32 * rms).to(weight.dtype) * weight


def _apply_neox_rope(
    q: torch.Tensor, k: torch.Tensor, seq_len: int, head_dim: int, rope_theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    device = q.device
    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, half_dim, dtype=torch.float64, device=device) * 2.0 / head_dim)
    )
    pos = torch.arange(seq_len, dtype=torch.float64, device=device)
    angles = torch.outer(pos, inv_freq)
    cos = torch.cos(angles).to(dtype=torch.float32)[None, None, :, :]
    sin = torch.sin(angles).to(dtype=torch.float32)[None, None, :, :]

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t32 = t.to(torch.float32)
        t1 = t32[..., :half_dim]
        t2 = t32[..., half_dim:]
        out = torch.cat((t1 * cos - t2 * sin, t2 * cos + t1 * sin), dim=-1)
        return out.to(t.dtype)

    return _rot(q), _rot(k)


def _is_moe_layer(cfg: ModelConfig, layer_idx: int, mlp_only_layers: set[int]) -> bool:
    if layer_idx in mlp_only_layers or cfg.num_experts <= 0:
        return False
    return cfg.decoder_sparse_step > 0 and ((layer_idx + 1) % cfg.decoder_sparse_step == 0)


def _should_keep_fp16(module_name: str, fp16_set: set[str]) -> bool:
    if module_name in fp16_set:
        return True
    if "router" in fp16_set and module_name.endswith(".mlp.gate"):
        return True
    if "self_attn" in fp16_set and ".self_attn." in module_name:
        return True
    if "experts" in fp16_set and ".mlp.experts." in module_name:
        return True
    return False


def _pack_and_store(
    out_tensors: dict[str, torch.Tensor],
    dst_prefix: str,
    weight_f16: torch.Tensor,
    *,
    symmetric: bool,
    keep_fp16: bool,
    clip_ratio: float = 1.0,
) -> None:
    if keep_fp16:
        out_tensors[f"{dst_prefix}.weight"] = to_fp16_checked(weight_f16, dst_prefix).to("cpu")
        return
    q_nk, scales_ng, zeros_ng = quantize_weight(
        weight_f16, symmetric=symmetric, group_size=W4A16_GROUP_SIZE, clip_ratio=clip_ratio
    )
    qw, sc, qz = pack_w4a16_tensor(q_nk, scales_ng, zeros_ng, group_size=W4A16_GROUP_SIZE)
    out_tensors[f"{dst_prefix}.qweight"] = qw.to("cpu")
    out_tensors[f"{dst_prefix}.scales"] = sc.to("cpu")
    if qz is not None:
        out_tensors[f"{dst_prefix}.qzeros"] = qz.to("cpu")


class _StreamingShardWriter:
    """Flushes quantized safetensors shards incrementally to disk to bound host CPU RAM."""

    def __init__(
        self,
        output_dir: Path,
        raw_config: dict[str, Any],
        quant_manifest: dict[str, Any],
        max_shard_size_bytes: int | None,
    ) -> None:
        self._output_dir = output_dir
        self._raw_config = raw_config
        self._quant_manifest = quant_manifest
        self._max_shard_bytes = max_shard_size_bytes
        self._metadata = {
            "baryte_format": str(quant_manifest["format"]),
            "baryte_quant_method": str(quant_manifest["quant_method"]),
        }
        self._cur_shard: dict[str, torch.Tensor] = {}
        self._cur_bytes = 0
        self._total_bytes = 0
        self._flushed_shards: list[tuple[Path, list[str]]] = []
        if max_shard_size_bytes is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)

    def _flush_current_shard(self) -> None:
        if not self._cur_shard:
            return
        idx = len(self._flushed_shards) + 1
        tmp_path = self._output_dir / f".baryte_shard_tmp_{idx:05d}.safetensors"
        save_file(self._cur_shard, str(tmp_path), metadata=self._metadata)
        self._flushed_shards.append((tmp_path, list(self._cur_shard.keys())))
        self._cur_shard.clear()
        self._cur_bytes = 0
        gc.collect()

    def add_batch(self, tensors: dict[str, torch.Tensor]) -> None:
        if self._max_shard_bytes is None:
            for k, v in tensors.items():
                self._cur_shard[k] = v
                self._total_bytes += v.numel() * v.element_size()
            tensors.clear()
            return

        for name in sorted(tensors.keys()):
            t = tensors.pop(name)
            t_bytes = t.numel() * t.element_size()
            if self._cur_shard and (self._cur_bytes + t_bytes) > self._max_shard_bytes:
                self._flush_current_shard()
            self._cur_shard[name] = t
            self._cur_bytes += t_bytes
            self._total_bytes += t_bytes

        if self._cur_bytes >= self._max_shard_bytes:
            self._flush_current_shard()

    def finalize(self) -> dict[str, Any]:
        if self._max_shard_bytes is None:
            return save_baryte_w4a16_checkpoint(
                self._output_dir,
                self._raw_config,
                self._cur_shard,
                self._quant_manifest,
                max_shard_size_bytes=None,
            )

        self._flush_current_shard()
        with (self._output_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(self._raw_config, f, indent=2)
            f.write("\n")
        with (self._output_dir / "baryte_quant.json").open("w", encoding="utf-8") as f:
            json.dump(self._quant_manifest, f, indent=2)
            f.write("\n")

        num_shards = len(self._flushed_shards)
        if num_shards == 1:
            tmp_path, _ = self._flushed_shards[0]
            final_path = self._output_dir / "model.safetensors"
            tmp_path.replace(final_path)
            return {"shards": ["model.safetensors"], "total_bytes": self._total_bytes}

        weight_map: dict[str, str] = {}
        shard_names: list[str] = []
        for idx, (tmp_path, keys) in enumerate(self._flushed_shards, start=1):
            fname = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
            tmp_path.replace(self._output_dir / fname)
            shard_names.append(fname)
            for k in keys:
                weight_map[k] = fname

        index_payload = {
            "metadata": {"total_size": self._total_bytes},
            "weight_map": weight_map,
        }
        with (self._output_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
            json.dump(index_payload, f, indent=2)
            f.write("\n")
        return {"shards": shard_names, "total_bytes": self._total_bytes}


def quantize_checkpoint_dir(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    method: str = "rtn_asym",
    symmetric_override: bool | None = None,
    interleave_gate_up: bool = False,
    fp16_modules: list[str] | None = None,
    calib_token_ids: torch.Tensor | None = None,
    calib_seq_len: int = 32,
    calib_batch_size: int = 2,
    calib_seed: int = 1234,
    device: str | None = None,
    max_shard_size_gb: float | None = None,
) -> dict[str, Any]:
    """Streams an FP16/BF16 HF checkpoint layer-by-layer and writes a `baryte_w4a16_v1` checkpoint."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported quantization method={method!r}; expected one of {SUPPORTED_METHODS}")

    if method == "rtn_sym":
        symmetric = True
    elif method == "rtn_asym":
        symmetric = False
    else:
        symmetric = bool(symmetric_override) if symmetric_override is not None else False

    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    with (in_dir / "config.json").open("r", encoding="utf-8") as f:
        raw_config = json.load(f)

    cfg = parse_model_config(raw_config)
    mlp_only_layers = set(int(x) for x in (raw_config.get("mlp_only_layers") or []))
    work_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    resolved_fp16 = list(fp16_modules) if fp16_modules is not None else [
        "embed_tokens",
        "lm_head",
        "router",
    ]
    if "embed_tokens" not in resolved_fp16:
        resolved_fp16.insert(0, "embed_tokens")
    fp16_set = set(resolved_fp16)

    if work_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(work_device)

    quant_manifest: dict[str, Any] = {
        "format": W4A16_FORMAT_NAME,
        "quant_method": "w4a16_sym" if symmetric else "w4a16_asym",
        "source_format": method,
        "bits": W4A16_BITS,
        "group_size": W4A16_GROUP_SIZE,
        "has_zero_point": not symmetric,
        "desc_act": False,
        "tile_k": W4A16_TILE_K,
        "tile_n": W4A16_TILE_N,
        "fused_qkv": True,
        "stacked_experts": True,
        "interleaved_gate_up": interleave_gate_up,
        "gate_up_interleave_block": W4A16_GATE_UP_INTERLEAVE_BLOCK,
        "fp16_modules": resolved_fp16,
    }
    max_shard_bytes = (
        int(max_shard_size_gb * (1024**3)) if max_shard_size_gb is not None else None
    )
    writer = _StreamingShardWriter(out_dir, raw_config, quant_manifest, max_shard_bytes)
    out_tensors: dict[str, torch.Tensor] = {}

    with _SafetensorsSource(in_dir) as src, torch.inference_mode():
        embed_w = to_fp16_checked(src.get("model.embed_tokens.weight"), "model.embed_tokens.weight")
        out_tensors["model.embed_tokens.weight"] = embed_w
        out_tensors["model.norm.weight"] = to_fp16_checked(
            src.get("model.norm.weight"), "model.norm.weight"
        )

        # Prepare streaming calibration hidden states if using activation-aware AWQ-local.
        hidden_cpu: torch.Tensor | None = None
        if method == "awq_local":
            if calib_token_ids is None:
                gen = torch.Generator(device="cpu").manual_seed(calib_seed)
                toks = torch.randint(
                    0, cfg.vocab_size, (calib_batch_size, calib_seq_len), generator=gen, dtype=torch.long
                )
            else:
                toks = calib_token_ids.to(device="cpu", dtype=torch.long)
                if toks.dim() == 1:
                    toks = toks.unsqueeze(0)
            hidden_cpu = F.embedding(toks, embed_w).contiguous()

        del embed_w

        if not cfg.tie_word_embeddings:
            lm_w = to_fp16_checked(src.get("lm_head.weight"), "lm_head.weight")
            _pack_and_store(
                out_tensors,
                "lm_head",
                lm_w.to(work_device),
                symmetric=symmetric,
                keep_fp16=_should_keep_fp16("lm_head", fp16_set),
            )
            del lm_w
        writer.add_batch(out_tensors)
        src.close()

        h = cfg.hidden_size
        q_dim = cfg.q_dim
        kv_dim = cfg.kv_dim
        head_dim = cfg.head_dim

        for l_idx in range(cfg.num_hidden_layers):
            lp = f"model.layers.{l_idx}"
            ln1_w = to_fp16_checked(
                src.get(f"{lp}.input_layernorm.weight"), f"{lp}.input_layernorm.weight"
            ).to(work_device)
            ln2_w = to_fp16_checked(
                src.get(f"{lp}.post_attention_layernorm.weight"),
                f"{lp}.post_attention_layernorm.weight",
            ).to(work_device)
            q_norm_w = to_fp16_checked(
                src.get(f"{lp}.self_attn.q_norm.weight"), f"{lp}.self_attn.q_norm.weight"
            ).to(work_device)
            k_norm_w = to_fp16_checked(
                src.get(f"{lp}.self_attn.k_norm.weight"), f"{lp}.self_attn.k_norm.weight"
            ).to(work_device)

            w_q = to_fp16_checked(src.get(f"{lp}.self_attn.q_proj.weight"), f"{lp}.q_proj").to(
                work_device
            )
            w_k = to_fp16_checked(src.get(f"{lp}.self_attn.k_proj.weight"), f"{lp}.k_proj").to(
                work_device
            )
            w_v = to_fp16_checked(src.get(f"{lp}.self_attn.v_proj.weight"), f"{lp}.v_proj").to(
                work_device
            )
            w_qkv = torch.cat((w_q, w_k, w_v), dim=0).contiguous()
            del w_q, w_k, w_v

            w_o = to_fp16_checked(src.get(f"{lp}.self_attn.o_proj.weight"), f"{lp}.o_proj").to(
                work_device
            )

            qb_name = f"{lp}.self_attn.q_proj.bias"
            kb_name = f"{lp}.self_attn.k_proj.bias"
            vb_name = f"{lp}.self_attn.v_proj.bias"
            qkv_bias: torch.Tensor | None = None
            if cfg.attention_bias or src.has(qb_name) or src.has(kb_name) or src.has(vb_name):
                qb = (
                    to_fp16_checked(src.get(qb_name), qb_name)
                    if src.has(qb_name)
                    else torch.zeros((q_dim,), dtype=torch.float16)
                )
                kb = (
                    to_fp16_checked(src.get(kb_name), kb_name)
                    if src.has(kb_name)
                    else torch.zeros((kv_dim,), dtype=torch.float16)
                )
                vb = (
                    to_fp16_checked(src.get(vb_name), vb_name)
                    if src.has(vb_name)
                    else torch.zeros((kv_dim,), dtype=torch.float16)
                )
                qkv_bias = torch.cat((qb, kb, vb), dim=0).to(work_device)
                out_tensors[f"{lp}.self_attn.qkv_proj.bias"] = qkv_bias.to("cpu")

            ob_name = f"{lp}.self_attn.o_proj.bias"
            o_bias: torch.Tensor | None = None
            if cfg.attention_bias or src.has(ob_name):
                o_bias = to_fp16_checked(src.get(ob_name), ob_name).to(work_device)
                out_tensors[ob_name] = o_bias.to("cpu")

            # Optional calibration forward pass through Attention to gather AWQ activations
            x_ln1: torch.Tensor | None = None
            x_o: torch.Tensor | None = None
            x_ln2: torch.Tensor | None = None
            h_after_attn: torch.Tensor | None = None

            if method == "awq_local":
                assert hidden_cpu is not None
                h_in = hidden_cpu.to(work_device)
                bsz, seq_len, _ = h_in.shape
                x_ln1 = _rmsnorm(h_in, ln1_w, cfg.rms_norm_eps)
                qkv_act = F.linear(x_ln1, w_qkv, qkv_bias)
                q_act, k_act, v_act = torch.split(qkv_act, [q_dim, kv_dim, kv_dim], dim=-1)
                if cfg.qk_norm_per_head:
                    q_act = _rmsnorm(
                        q_act.view(bsz, seq_len, cfg.num_attention_heads, head_dim),
                        q_norm_w,
                        cfg.rms_norm_eps,
                    ).transpose(1, 2)
                    k_act = _rmsnorm(
                        k_act.view(bsz, seq_len, cfg.num_key_value_heads, head_dim),
                        k_norm_w,
                        cfg.rms_norm_eps,
                    ).transpose(1, 2)
                else:
                    q_act = _rmsnorm(q_act, q_norm_w, cfg.rms_norm_eps).view(
                        bsz, seq_len, cfg.num_attention_heads, head_dim
                    ).transpose(1, 2)
                    k_act = _rmsnorm(k_act, k_norm_w, cfg.rms_norm_eps).view(
                        bsz, seq_len, cfg.num_key_value_heads, head_dim
                    ).transpose(1, 2)
                v_act = v_act.view(bsz, seq_len, cfg.num_key_value_heads, head_dim).transpose(1, 2)
                q_act, k_act = _apply_neox_rope(q_act, k_act, seq_len, head_dim, cfg.rope_theta)
                if cfg.gqa_group_size > 1:
                    k_rep = k_act.repeat_interleave(cfg.gqa_group_size, dim=1)
                    v_rep = v_act.repeat_interleave(cfg.gqa_group_size, dim=1)
                else:
                    k_rep, v_rep = k_act, v_act
                attn_out = F.scaled_dot_product_attention(q_act, k_rep, v_rep, is_causal=True)
                x_o = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, q_dim)
                h_after_attn = h_in + F.linear(x_o, w_o, o_bias)
                x_ln2 = _rmsnorm(h_after_attn, ln2_w, cfg.rms_norm_eps)

                if not _should_keep_fp16(f"{lp}.self_attn.qkv_proj", fp16_set):
                    s_qkv = search_awq_channel_scales(
                        [w_qkv], x_ln1, symmetric=symmetric, group_size=W4A16_GROUP_SIZE
                    )
                    ln1_w = to_fp16_checked(ln1_w.to(torch.float32) / s_qkv, f"{lp}.ln1_awq")
                    w_qkv = to_fp16_checked(
                        w_qkv.to(torch.float32) * s_qkv.unsqueeze(0), f"{lp}.qkv_awq"
                    )

                o_clip = 1.0
                if not _should_keep_fp16(f"{lp}.self_attn.o_proj", fp16_set):
                    o_clip = search_best_clip_ratio(
                        w_o, x_o, symmetric=symmetric, group_size=W4A16_GROUP_SIZE
                    )
                del h_in, qkv_act, q_act, k_act, v_act, k_rep, v_rep, attn_out
            else:
                o_clip = 1.0

            out_tensors[f"{lp}.input_layernorm.weight"] = ln1_w.to("cpu")
            out_tensors[f"{lp}.self_attn.q_norm.weight"] = q_norm_w.to("cpu")
            out_tensors[f"{lp}.self_attn.k_norm.weight"] = k_norm_w.to("cpu")
            _pack_and_store(
                out_tensors,
                f"{lp}.self_attn.qkv_proj",
                w_qkv,
                symmetric=symmetric,
                keep_fp16=_should_keep_fp16(f"{lp}.self_attn.qkv_proj", fp16_set),
            )
            _pack_and_store(
                out_tensors,
                f"{lp}.self_attn.o_proj",
                w_o,
                symmetric=symmetric,
                keep_fp16=_should_keep_fp16(f"{lp}.self_attn.o_proj", fp16_set),
                clip_ratio=o_clip,
            )
            del ln1_w, q_norm_w, k_norm_w, w_qkv, w_o, x_ln1, x_o

            # MLP / Sparse-MoE block
            if _is_moe_layer(cfg, l_idx, mlp_only_layers):
                router_w = to_fp16_checked(src.get(f"{lp}.mlp.gate.weight"), f"{lp}.mlp.gate").to(
                    work_device
                )

                # For AWQ-local, compute routing decisions + optional shared ln2 scaling
                tok_expert_ids: torch.Tensor | None = None
                tok_expert_weights: torch.Tensor | None = None
                x_ln2_flat: torch.Tensor | None = None
                moe_accum: torch.Tensor | None = None
                s_mlp: torch.Tensor | None = None

                if method == "awq_local":
                    assert x_ln2 is not None and h_after_attn is not None
                    x_ln2_flat = x_ln2.reshape(-1, h)
                    router_logits = F.linear(x_ln2_flat.to(torch.float32), router_w.to(torch.float32))
                    probs = F.softmax(router_logits, dim=-1)
                    tok_expert_weights, tok_expert_ids = torch.topk(
                        probs, k=cfg.num_experts_per_tok, dim=-1
                    )
                    if cfg.norm_topk_prob:
                        tok_expert_weights = tok_expert_weights / tok_expert_weights.sum(
                            dim=-1, keepdim=True
                        )
                    moe_accum = torch.zeros_like(x_ln2_flat, dtype=torch.float32)

                    # Search shared ln2 AWQ scale on a sample of active experts (memory bounded)
                    if not _should_keep_fp16(f"{lp}.mlp.experts.gate_proj", fp16_set):
                        sample_experts = min(cfg.num_experts, 8)
                        sample_ws: list[torch.Tensor] = []
                        for e_idx in range(sample_experts):
                            sample_ws.append(
                                to_fp16_checked(
                                    src.get(f"{lp}.mlp.experts.{e_idx}.gate_proj.weight"),
                                    f"{lp}.e{e_idx}.gate",
                                ).to(work_device)
                            )
                            sample_ws.append(
                                to_fp16_checked(
                                    src.get(f"{lp}.mlp.experts.{e_idx}.up_proj.weight"),
                                    f"{lp}.e{e_idx}.up",
                                ).to(work_device)
                            )
                        s_mlp = search_awq_channel_scales(
                            sample_ws, x_ln2_flat, symmetric=symmetric, group_size=W4A16_GROUP_SIZE
                        )
                        del sample_ws
                        ln2_w = to_fp16_checked(ln2_w.to(torch.float32) / s_mlp, f"{lp}.ln2_awq")
                        router_w = to_fp16_checked(
                            router_w.to(torch.float32) * s_mlp.unsqueeze(0), f"{lp}.router_awq"
                        )

                out_tensors[f"{lp}.post_attention_layernorm.weight"] = ln2_w.to("cpu")
                _pack_and_store(
                    out_tensors,
                    f"{lp}.mlp.gate",
                    router_w,
                    symmetric=symmetric,
                    keep_fp16=_should_keep_fp16(f"{lp}.mlp.gate", fp16_set),
                )
                del ln2_w, router_w

                keep_gu_fp16 = _should_keep_fp16(
                    f"{lp}.mlp.experts.gate_up_proj" if interleave_gate_up else f"{lp}.mlp.experts.gate_proj",
                    fp16_set,
                )
                keep_down_fp16 = _should_keep_fp16(f"{lp}.mlp.experts.down_proj", fp16_set)
                gate_qw_l: list[torch.Tensor] = []
                gate_sc_l: list[torch.Tensor] = []
                gate_qz_l: list[torch.Tensor] = []
                up_qw_l: list[torch.Tensor] = []
                up_sc_l: list[torch.Tensor] = []
                up_qz_l: list[torch.Tensor] = []
                gu_qw_l: list[torch.Tensor] = []
                gu_sc_l: list[torch.Tensor] = []
                gu_qz_l: list[torch.Tensor] = []
                down_qw_l: list[torch.Tensor] = []
                down_sc_l: list[torch.Tensor] = []
                down_qz_l: list[torch.Tensor] = []
                fp16_gate_l: list[torch.Tensor] = []
                fp16_up_l: list[torch.Tensor] = []
                fp16_gu_l: list[torch.Tensor] = []
                fp16_down_l: list[torch.Tensor] = []

                for e_idx in range(cfg.num_experts):
                    wg = to_fp16_checked(
                        src.get(f"{lp}.mlp.experts.{e_idx}.gate_proj.weight"),
                        f"{lp}.e{e_idx}.gate",
                    ).to(work_device)
                    wu = to_fp16_checked(
                        src.get(f"{lp}.mlp.experts.{e_idx}.up_proj.weight"), f"{lp}.e{e_idx}.up"
                    ).to(work_device)
                    wd = to_fp16_checked(
                        src.get(f"{lp}.mlp.experts.{e_idx}.down_proj.weight"),
                        f"{lp}.e{e_idx}.down",
                    ).to(work_device)

                    # Propagate calibration activations through original expert before scaling
                    if method == "awq_local":
                        assert (
                            x_ln2_flat is not None
                            and tok_expert_ids is not None
                            and tok_expert_weights is not None
                            and moe_accum is not None
                        )
                        match_tok, match_slot = torch.where(tok_expert_ids == e_idx)
                        x_down_e = torch.empty((0, cfg.moe_intermediate_size), device=work_device)
                        if match_tok.numel() > 0:
                            x_e = x_ln2_flat[match_tok]
                            g_act = F.linear(x_e, wg)
                            u_act = F.linear(x_e, wu)
                            swiglu_act = (F.silu(g_act.to(torch.float32)) * u_act.to(torch.float32)).to(
                                torch.float16
                            )
                            x_down_e = swiglu_act
                            y_e = F.linear(swiglu_act, wd).to(torch.float32)
                            w_tok = tok_expert_weights[match_tok, match_slot].unsqueeze(-1)
                            moe_accum.index_add_(0, match_tok, y_e * w_tok)

                        if s_mlp is not None:
                            wg = to_fp16_checked(
                                wg.to(torch.float32) * s_mlp.unsqueeze(0), f"{lp}.e{e_idx}.gate_awq"
                            )
                            wu = to_fp16_checked(
                                wu.to(torch.float32) * s_mlp.unsqueeze(0), f"{lp}.e{e_idx}.up_awq"
                            )
                        if not keep_down_fp16 and x_down_e.shape[0] > 0:
                            s_down = search_awq_channel_scales(
                                [wd], x_down_e, symmetric=symmetric, group_size=W4A16_GROUP_SIZE
                            )
                            wu = to_fp16_checked(
                                wu.to(torch.float32) / s_down.unsqueeze(1), f"{lp}.e{e_idx}.up_dn"
                            )
                            wd = to_fp16_checked(
                                wd.to(torch.float32) * s_down.unsqueeze(0), f"{lp}.e{e_idx}.down_dn"
                            )

                    if keep_gu_fp16:
                        if interleave_gate_up:
                            fp16_gu_l.append(_interleave_gate_up_rows(wg, wu).to("cpu"))
                        else:
                            fp16_gate_l.append(wg.to("cpu"))
                            fp16_up_l.append(wu.to("cpu"))
                    else:
                        qg, sg, zg = quantize_weight(
                            wg, symmetric=symmetric, group_size=W4A16_GROUP_SIZE
                        )
                        qu, su, zu = quantize_weight(
                            wu, symmetric=symmetric, group_size=W4A16_GROUP_SIZE
                        )
                        if interleave_gate_up:
                            q_gu = _interleave_gate_up_rows(qg, qu)
                            s_gu = _interleave_gate_up_rows(sg, su)
                            z_gu = None if zg is None else _interleave_gate_up_rows(zg, zu)
                            qw, sc, qz = pack_w4a16_tensor(
                                q_gu, s_gu, z_gu, group_size=W4A16_GROUP_SIZE
                            )
                            gu_qw_l.append(qw.to("cpu"))
                            gu_sc_l.append(sc.to("cpu"))
                            if qz is not None:
                                gu_qz_l.append(qz.to("cpu"))
                        else:
                            qw_g, sc_g, qz_g = pack_w4a16_tensor(
                                qg, sg, zg, group_size=W4A16_GROUP_SIZE
                            )
                            qw_u, sc_u, qz_u = pack_w4a16_tensor(
                                qu, su, zu, group_size=W4A16_GROUP_SIZE
                            )
                            gate_qw_l.append(qw_g.to("cpu"))
                            gate_sc_l.append(sc_g.to("cpu"))
                            up_qw_l.append(qw_u.to("cpu"))
                            up_sc_l.append(sc_u.to("cpu"))
                            if qz_g is not None and qz_u is not None:
                                gate_qz_l.append(qz_g.to("cpu"))
                                up_qz_l.append(qz_u.to("cpu"))

                    if keep_down_fp16:
                        fp16_down_l.append(wd.to("cpu"))
                    else:
                        qd, sd, zd = quantize_weight(
                            wd, symmetric=symmetric, group_size=W4A16_GROUP_SIZE
                        )
                        qw_d, sc_d, qz_d = pack_w4a16_tensor(
                            qd, sd, zd, group_size=W4A16_GROUP_SIZE
                        )
                        down_qw_l.append(qw_d.to("cpu"))
                        down_sc_l.append(sc_d.to("cpu"))
                        if qz_d is not None:
                            down_qz_l.append(qz_d.to("cpu"))

                    del wg, wu, wd

                if keep_gu_fp16:
                    if interleave_gate_up:
                        out_tensors[f"{lp}.mlp.experts.gate_up_proj.weight"] = torch.stack(
                            fp16_gu_l, dim=0
                        ).contiguous()
                    else:
                        out_tensors[f"{lp}.mlp.experts.gate_proj.weight"] = torch.stack(
                            fp16_gate_l, dim=0
                        ).contiguous()
                        out_tensors[f"{lp}.mlp.experts.up_proj.weight"] = torch.stack(
                            fp16_up_l, dim=0
                        ).contiguous()
                else:
                    if interleave_gate_up:
                        out_tensors[f"{lp}.mlp.experts.gate_up_proj.qweight"] = torch.stack(
                            gu_qw_l, dim=0
                        ).contiguous()
                        out_tensors[f"{lp}.mlp.experts.gate_up_proj.scales"] = torch.stack(
                            gu_sc_l, dim=0
                        ).contiguous()
                        if gu_qz_l:
                            out_tensors[f"{lp}.mlp.experts.gate_up_proj.qzeros"] = torch.stack(
                                gu_qz_l, dim=0
                            ).contiguous()
                    else:
                        out_tensors[f"{lp}.mlp.experts.gate_proj.qweight"] = torch.stack(
                            gate_qw_l, dim=0
                        ).contiguous()
                        out_tensors[f"{lp}.mlp.experts.gate_proj.scales"] = torch.stack(
                            gate_sc_l, dim=0
                        ).contiguous()
                        out_tensors[f"{lp}.mlp.experts.up_proj.qweight"] = torch.stack(
                            up_qw_l, dim=0
                        ).contiguous()
                        out_tensors[f"{lp}.mlp.experts.up_proj.scales"] = torch.stack(
                            up_sc_l, dim=0
                        ).contiguous()
                        if gate_qz_l:
                            out_tensors[f"{lp}.mlp.experts.gate_proj.qzeros"] = torch.stack(
                                gate_qz_l, dim=0
                            ).contiguous()
                            out_tensors[f"{lp}.mlp.experts.up_proj.qzeros"] = torch.stack(
                                up_qz_l, dim=0
                            ).contiguous()

                if keep_down_fp16:
                    out_tensors[f"{lp}.mlp.experts.down_proj.weight"] = torch.stack(
                        fp16_down_l, dim=0
                    ).contiguous()
                else:
                    out_tensors[f"{lp}.mlp.experts.down_proj.qweight"] = torch.stack(
                        down_qw_l, dim=0
                    ).contiguous()
                    out_tensors[f"{lp}.mlp.experts.down_proj.scales"] = torch.stack(
                        down_sc_l, dim=0
                    ).contiguous()
                    if down_qz_l:
                        out_tensors[f"{lp}.mlp.experts.down_proj.qzeros"] = torch.stack(
                            down_qz_l, dim=0
                        ).contiguous()

                if method == "awq_local":
                    assert h_after_attn is not None and moe_accum is not None
                    hidden_cpu = (
                        h_after_attn + moe_accum.view_as(h_after_attn).to(torch.float16)
                    ).to("cpu")
            else:
                wg = to_fp16_checked(src.get(f"{lp}.mlp.gate_proj.weight"), f"{lp}.gate_proj").to(
                    work_device
                )
                wu = to_fp16_checked(src.get(f"{lp}.mlp.up_proj.weight"), f"{lp}.up_proj").to(
                    work_device
                )
                wd = to_fp16_checked(src.get(f"{lp}.mlp.down_proj.weight"), f"{lp}.down_proj").to(
                    work_device
                )

                if method == "awq_local":
                    assert x_ln2 is not None and h_after_attn is not None
                    g_act = F.linear(x_ln2, wg)
                    u_act = F.linear(x_ln2, wu)
                    swiglu_act = (F.silu(g_act.to(torch.float32)) * u_act.to(torch.float32)).to(
                        torch.float16
                    )
                    hidden_cpu = (h_after_attn + F.linear(swiglu_act, wd)).to("cpu")

                    if not _should_keep_fp16(f"{lp}.mlp.gate_proj", fp16_set):
                        s_mlp = search_awq_channel_scales(
                            [wg, wu], x_ln2, symmetric=symmetric, group_size=W4A16_GROUP_SIZE
                        )
                        ln2_w = to_fp16_checked(ln2_w.to(torch.float32) / s_mlp, f"{lp}.ln2_awq")
                        wg = to_fp16_checked(
                            wg.to(torch.float32) * s_mlp.unsqueeze(0), f"{lp}.gate_awq"
                        )
                        wu = to_fp16_checked(
                            wu.to(torch.float32) * s_mlp.unsqueeze(0), f"{lp}.up_awq"
                        )
                    if not _should_keep_fp16(f"{lp}.mlp.down_proj", fp16_set):
                        s_down = search_awq_channel_scales(
                            [wd], swiglu_act, symmetric=symmetric, group_size=W4A16_GROUP_SIZE
                        )
                        wu = to_fp16_checked(
                            wu.to(torch.float32) / s_down.unsqueeze(1), f"{lp}.up_dn"
                        )
                        wd = to_fp16_checked(
                            wd.to(torch.float32) * s_down.unsqueeze(0), f"{lp}.down_dn"
                        )

                out_tensors[f"{lp}.post_attention_layernorm.weight"] = ln2_w.to("cpu")
                _pack_and_store(
                    out_tensors,
                    f"{lp}.mlp.gate_proj",
                    wg,
                    symmetric=symmetric,
                    keep_fp16=_should_keep_fp16(f"{lp}.mlp.gate_proj", fp16_set),
                )
                _pack_and_store(
                    out_tensors,
                    f"{lp}.mlp.up_proj",
                    wu,
                    symmetric=symmetric,
                    keep_fp16=_should_keep_fp16(f"{lp}.mlp.up_proj", fp16_set),
                )
                _pack_and_store(
                    out_tensors,
                    f"{lp}.mlp.down_proj",
                    wd,
                    symmetric=symmetric,
                    keep_fp16=_should_keep_fp16(f"{lp}.mlp.down_proj", fp16_set),
                )
                del ln2_w, wg, wu, wd

            del x_ln2, h_after_attn
            writer.add_batch(out_tensors)
            src.close()
            if work_device.type == "cuda":
                torch.cuda.empty_cache()

    gc.collect()
    peak_vram_mib = (
        torch.cuda.max_memory_allocated(work_device) / (1024.0 * 1024.0)
        if work_device.type == "cuda"
        else 0.0
    )

    save_info = writer.finalize()
    return {
        "manifest": quant_manifest,
        "peak_vram_mib": peak_vram_mib,
        **save_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Layer-by-layer streaming W4A16 quantizer emitting Baryte canonical checkpoints."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Source FP16/BF16 HF directory")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Destination Baryte W4A16 directory"
    )
    parser.add_argument(
        "--method",
        choices=list(SUPPORTED_METHODS),
        default="rtn_asym",
        help="Quantization algorithm (rtn_sym, rtn_asym, or awq_local)",
    )
    parser.add_argument(
        "--symmetric",
        action="store_true",
        help="Use symmetric INT4 (HasZeroPoint=False) with awq_local",
    )
    parser.add_argument(
        "--interleave-gate-up",
        action="store_true",
        help="Interleave MoE W_gate/W_up in blocks of 8 rows into gate_up_proj (for Phase 3 D3.3)",
    )
    parser.add_argument(
        "--fp16-modules",
        type=str,
        default="embed_tokens,lm_head,router",
        help="Comma-separated list of module names/categories to preserve in FP16",
    )
    parser.add_argument(
        "--calib-seq-len",
        type=int,
        default=32,
        help="Sequence length for awq_local calibration prompts",
    )
    parser.add_argument(
        "--calib-batch-size",
        type=int,
        default=2,
        help="Batch size for awq_local calibration prompts",
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Execution device (cuda or cpu)"
    )
    parser.add_argument(
        "--max-shard-size-gb",
        type=float,
        default=None,
        help="Optional max safetensors shard size in GiB",
    )
    args = parser.parse_args()

    fp16_list = [m.strip() for m in args.fp16_modules.split(",") if m.strip()]
    result = quantize_checkpoint_dir(
        args.input_dir,
        args.output_dir,
        method=args.method,
        symmetric_override=True if args.symmetric else None,
        interleave_gate_up=args.interleave_gate_up,
        fp16_modules=fp16_list,
        calib_seq_len=args.calib_seq_len,
        calib_batch_size=args.calib_batch_size,
        device=args.device,
        max_shard_size_gb=args.max_shard_size_gb,
    )
    size_mb = result["total_bytes"] / (1024.0 * 1024.0)
    print(
        f"Quantized {args.input_dir} -> {args.output_dir} "
        f"({result['manifest']['quant_method']}, method={args.method}, "
        f"interleaved_gate_up={result['manifest']['interleaved_gate_up']}, "
        f"{size_mb:.2f} MiB, peak_vram={result['peak_vram_mib']:.1f} MiB, "
        f"shards={len(result['shards'])})"
    )


if __name__ == "__main__":
    main()
