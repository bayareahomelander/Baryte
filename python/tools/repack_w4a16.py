"""Offline canonical W4A16 (`baryte_w4a16_v1`) packer, unpacker, and AWQ/GPTQ repacker."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

try:
    from tools.model_config import ModelConfig, parse_model_config
except ImportError:
    _py_root = str(Path(__file__).resolve().parents[1])
    if _py_root not in sys.path:
        sys.path.insert(0, _py_root)
    from tools.model_config import ModelConfig, parse_model_config

W4A16_FORMAT_NAME = "baryte_w4a16_v1"
W4A16_BITS = 4
W4A16_GROUP_SIZE = 128
W4A16_TILE_K = 16
W4A16_TILE_N = 64
W4A16_SUBTILE_N = 16
W4A16_WORDS_PER_TILE = 128
W4A16_SCALES_PER_TILE = 64
W4A16_ZERO_WORDS_PER_TILE = 8
W4A16_SYM_ZERO_POINT = 8
W4A16_GATE_UP_INTERLEAVE_BLOCK = 8

# AutoAWQ GEMM int32 packing order: nibble i (bits 4*i..4*i+3) stores column 8*col + AWQ_ORDER[i].
AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
# Inverse map: logical column 8*col + j resides at nibble AWQ_REVERSE_ORDER[j].
AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)

_FP16_MAX_FINITE = 65504.0


@dataclass(frozen=True)
class PackedDims:
    out_features: int
    in_features: int
    group_size: int
    padded_n: int
    padded_k: int
    num_n_tiles: int
    num_k_tiles: int
    num_groups: int


def compute_packed_dims(
    out_features: int, in_features: int, group_size: int = W4A16_GROUP_SIZE
) -> PackedDims:
    if out_features <= 0 or in_features <= 0:
        raise ValueError(
            f"out_features ({out_features}) and in_features ({in_features}) must be positive"
        )
    if group_size != W4A16_GROUP_SIZE:
        raise ValueError(
            f"Unsupported group_size={group_size}; Baryte canonical layout requires {W4A16_GROUP_SIZE}"
        )
    num_n_tiles = (out_features + W4A16_TILE_N - 1) // W4A16_TILE_N
    num_groups = (in_features + group_size - 1) // group_size
    padded_n = num_n_tiles * W4A16_TILE_N
    padded_k = num_groups * group_size
    num_k_tiles = padded_k // W4A16_TILE_K
    return PackedDims(
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        padded_n=padded_n,
        padded_k=padded_k,
        num_n_tiles=num_n_tiles,
        num_k_tiles=num_k_tiles,
        num_groups=num_groups,
    )


def to_fp16_checked(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """Converts float tensor to contiguous FP16, failing loudly on non-finite or |x| > 65504."""
    if not tensor.is_floating_point():
        raise ValueError(f"Tensor {name!r} must be floating point, got {tensor.dtype}")
    if tensor.dtype == torch.float16:
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"FP16 tensor {name!r} contains non-finite values")
        return tensor.contiguous()
    t32 = tensor.to(dtype=torch.float32)
    if not torch.isfinite(t32).all().item():
        raise ValueError(f"Tensor {name!r} contains non-finite values")
    max_abs = t32.abs().max().item() if t32.numel() > 0 else 0.0
    if max_abs > _FP16_MAX_FINITE:
        raise ValueError(
            f"Tensor {name!r} max |x|={max_abs} exceeds FP16 max finite ({_FP16_MAX_FINITE})"
        )
    return t32.to(dtype=torch.float16).contiguous()


def interleave_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Interleaves `gate` and `up` (`[I, cols]`) in blocks of 8 rows into `[2 * I, cols]`."""
    if gate.shape != up.shape or gate.dim() != 2:
        raise ValueError(
            f"interleave_gate_up requires matching 2D tensors, got {tuple(gate.shape)} vs {tuple(up.shape)}"
        )
    inter, cols = gate.shape
    if inter <= 0 or (inter % W4A16_GATE_UP_INTERLEAVE_BLOCK) != 0:
        raise ValueError(
            f"interleave_gate_up requires positive intermediate_size divisible by "
            f"{W4A16_GATE_UP_INTERLEAVE_BLOCK}, got {inter}"
        )
    blocks = inter // W4A16_GATE_UP_INTERLEAVE_BLOCK
    g_b = gate.contiguous().view(blocks, W4A16_GATE_UP_INTERLEAVE_BLOCK, cols)
    u_b = up.contiguous().view(blocks, W4A16_GATE_UP_INTERLEAVE_BLOCK, cols)
    return torch.stack((g_b, u_b), dim=1).reshape(2 * inter, cols).contiguous()


_interleave_gate_up_rows = interleave_gate_up


def deinterleave_gate_up(interleaved: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of `interleave_gate_up`: splits `[2 * I, cols]` back into `(gate, up)`."""
    if interleaved.dim() != 2 or (interleaved.shape[0] % (2 * W4A16_GATE_UP_INTERLEAVE_BLOCK)) != 0:
        raise ValueError(
            f"deinterleave_gate_up requires 2D tensor with dim 0 divisible by "
            f"{2 * W4A16_GATE_UP_INTERLEAVE_BLOCK}, got {tuple(interleaved.shape)}"
        )
    inter = interleaved.shape[0] // 2
    cols = interleaved.shape[1]
    blocks = inter // W4A16_GATE_UP_INTERLEAVE_BLOCK
    split = interleaved.contiguous().view(blocks, 2, W4A16_GATE_UP_INTERLEAVE_BLOCK, cols)
    gate = split[:, 0].reshape(inter, cols).contiguous()
    up = split[:, 1].reshape(inter, cols).contiguous()
    return gate, up


def pack_w4a16_tensor(
    q_nk: torch.Tensor,
    scales_ng: torch.Tensor,
    zeros_ng: torch.Tensor | None = None,
    *,
    group_size: int = W4A16_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Packs `[N, K]` 4-bit weights, `[N, G]` FP16 scales, and optional `[N, G]` zeros into `baryte_w4a16_v1`."""
    if q_nk.dim() != 2:
        raise ValueError(f"q_nk must be 2D [N, K], got {tuple(q_nk.shape)}")
    out_features, in_features = int(q_nk.shape[0]), int(q_nk.shape[1])
    dims = compute_packed_dims(out_features, in_features, group_size)

    if q_nk.is_floating_point() or q_nk.dtype == torch.bool:
        raise ValueError(f"q_nk must be an integer tensor, got {q_nk.dtype}")
    q_i64 = q_nk.to(dtype=torch.int64)
    if (q_i64 < 0).any().item() or (q_i64 > 15).any().item():
        raise ValueError("q_nk values must lie in [0, 15]")

    if scales_ng.shape != (out_features, dims.num_groups):
        raise ValueError(
            f"scales_ng shape mismatch: got {tuple(scales_ng.shape)}, "
            f"expected {(out_features, dims.num_groups)}"
        )
    s_f16 = to_fp16_checked(scales_ng, "scales_ng")

    has_zero_point = zeros_ng is not None
    z_i64: torch.Tensor | None = None
    if has_zero_point:
        assert zeros_ng is not None
        if zeros_ng.is_floating_point() or zeros_ng.dtype == torch.bool:
            raise ValueError(f"zeros_ng must be an integer tensor, got {zeros_ng.dtype}")
        if zeros_ng.shape != (out_features, dims.num_groups):
            raise ValueError(
                f"zeros_ng shape mismatch: got {tuple(zeros_ng.shape)}, "
                f"expected {(out_features, dims.num_groups)}"
            )
        z_i64 = zeros_ng.to(dtype=torch.int64)
        if (z_i64 < 0).any().item() or (z_i64 > 15).any().item():
            raise ValueError("zeros_ng values must lie in [0, 15]")

    device = q_nk.device
    pad_q = 0 if has_zero_point else W4A16_SYM_ZERO_POINT
    if dims.padded_n != out_features or dims.padded_k != in_features:
        q_pad = torch.full((dims.padded_n, dims.padded_k), pad_q, dtype=torch.int64, device=device)
        q_pad[:out_features, :in_features] = q_i64
    else:
        q_pad = q_i64.contiguous()

    # Reshape [N_pad, K_pad] -> [num_n_tiles, sub_n(4), n_half(2), gid(8), num_k_tiles, k_half(2), tid(4), k_pair(2)]
    # Permute -> [num_n_tiles, num_k_tiles, gid(8), tid(4), sub_n(4), k_pair(2), n_half(2), k_half(2)]
    # Last 3 axes flattened to 8 nibbles match `pack_w4a16_word` exactly:
    #   0:(n0,k0), 1:(n0,k2), 2:(n1,k0), 3:(n1,k2), 4:(n0,k1), 5:(n0,k3), 6:(n1,k1), 7:(n1,k3)
    q_nibbles = (
        q_pad.view(dims.num_n_tiles, 4, 2, 8, dims.num_k_tiles, 2, 4, 2)
        .permute(0, 4, 3, 6, 1, 7, 2, 5)
        .reshape(dims.num_n_tiles, dims.num_k_tiles, W4A16_WORDS_PER_TILE, 8)
    )
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=device)
    qweight_i64 = (q_nibbles << shifts).sum(dim=-1)
    qweight = qweight_i64.to(dtype=torch.int32).contiguous()

    # Scales: [N_pad, num_groups] -> [num_n_tiles, j(8), gid(8), num_groups]
    # Permute -> [num_n_tiles, num_groups, gid(8), j(8)] -> [num_n_tiles, num_groups, 64]
    if dims.padded_n != out_features:
        s_pad = torch.zeros((dims.padded_n, dims.num_groups), dtype=torch.float16, device=device)
        s_pad[:out_features, :] = s_f16
    else:
        s_pad = s_f16
    scales = (
        s_pad.view(dims.num_n_tiles, 8, 8, dims.num_groups)
        .permute(0, 3, 2, 1)
        .reshape(dims.num_n_tiles, dims.num_groups, W4A16_SCALES_PER_TILE)
        .contiguous()
    )

    qzeros: torch.Tensor | None = None
    if has_zero_point:
        assert z_i64 is not None
        if dims.padded_n != out_features:
            z_pad = torch.zeros((dims.padded_n, dims.num_groups), dtype=torch.int64, device=device)
            z_pad[:out_features, :] = z_i64
        else:
            z_pad = z_i64.contiguous()
        z_nibbles = z_pad.view(dims.num_n_tiles, 8, 8, dims.num_groups).permute(0, 3, 2, 1)
        qzeros = (z_nibbles << shifts).sum(dim=-1).to(dtype=torch.int32).contiguous()

    return qweight, scales, qzeros


def unpack_w4a16_tensor(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    out_features: int,
    in_features: int,
    *,
    group_size: int = W4A16_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpacks canonical `baryte_w4a16_v1` tensors back to `(q_nk [N, K], scales_ng [N, G], zeros_ng [N, G])`."""
    dims = compute_packed_dims(out_features, in_features, group_size)
    if qweight.dtype != torch.int32 or qweight.shape != (
        dims.num_n_tiles,
        dims.num_k_tiles,
        W4A16_WORDS_PER_TILE,
    ):
        raise ValueError(
            f"qweight dtype/shape mismatch: got {qweight.dtype} {tuple(qweight.shape)}, "
            f"expected int32 {(dims.num_n_tiles, dims.num_k_tiles, W4A16_WORDS_PER_TILE)}"
        )
    if scales.dtype != torch.float16 or scales.shape != (
        dims.num_n_tiles,
        dims.num_groups,
        W4A16_SCALES_PER_TILE,
    ):
        raise ValueError(
            f"scales dtype/shape mismatch: got {scales.dtype} {tuple(scales.shape)}, "
            f"expected float16 {(dims.num_n_tiles, dims.num_groups, W4A16_SCALES_PER_TILE)}"
        )

    device = qweight.device
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=device)
    qw_u32 = qweight.to(dtype=torch.int64) & 0xFFFFFFFF
    q_nibbles = ((qw_u32.unsqueeze(-1) >> shifts) & 0xF).to(dtype=torch.uint8)
    # Inverse of permute(0, 4, 3, 6, 1, 7, 2, 5):
    # [nt, kt, gid(8), tid(4), sub_n(4), k_pair(2), n_half(2), k_half(2)]
    # -> [nt, sub_n(4), n_half(2), gid(8), kt, k_half(2), tid(4), k_pair(2)]
    q_pad = (
        q_nibbles.view(dims.num_n_tiles, dims.num_k_tiles, 8, 4, 4, 2, 2, 2)
        .permute(0, 4, 6, 2, 1, 7, 3, 5)
        .reshape(dims.padded_n, dims.padded_k)
    )
    q_nk = q_pad[:out_features, :in_features].contiguous()

    scales_pad = (
        scales.view(dims.num_n_tiles, dims.num_groups, 8, 8)
        .permute(0, 3, 2, 1)
        .reshape(dims.padded_n, dims.num_groups)
    )
    scales_ng = scales_pad[:out_features, :].contiguous()

    if qzeros is not None:
        if qzeros.dtype != torch.int32 or qzeros.shape != (
            dims.num_n_tiles,
            dims.num_groups,
            W4A16_ZERO_WORDS_PER_TILE,
        ):
            raise ValueError(
                f"qzeros dtype/shape mismatch: got {qzeros.dtype} {tuple(qzeros.shape)}, "
                f"expected int32 {(dims.num_n_tiles, dims.num_groups, W4A16_ZERO_WORDS_PER_TILE)}"
            )
        qz_u32 = qzeros.to(dtype=torch.int64) & 0xFFFFFFFF
        z_nibbles = ((qz_u32.unsqueeze(-1) >> shifts) & 0xF).to(dtype=torch.uint8)
        z_pad = z_nibbles.permute(0, 3, 2, 1).reshape(dims.padded_n, dims.num_groups)
        zeros_ng = z_pad[:out_features, :].contiguous()
    else:
        zeros_ng = torch.full(
            (out_features, dims.num_groups), W4A16_SYM_ZERO_POINT, dtype=torch.uint8, device=device
        )

    return q_nk, scales_ng, zeros_ng


def dequant_w4a16_tensor(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    out_features: int,
    in_features: int,
    *,
    group_size: int = W4A16_GROUP_SIZE,
) -> torch.Tensor:
    """Reference dequantization of `baryte_w4a16_v1` packed weights into `[N, K]` FP16."""
    q_nk, scales_ng, zeros_ng = unpack_w4a16_tensor(
        qweight, scales, qzeros, out_features, in_features, group_size=group_size
    )
    return dequant_raw_w4a16(q_nk, scales_ng, zeros_ng, group_size=group_size)


def dequant_raw_w4a16(
    q_nk: torch.Tensor,
    scales_ng: torch.Tensor,
    zeros_ng: torch.Tensor | None,
    *,
    group_size: int = W4A16_GROUP_SIZE,
) -> torch.Tensor:
    """Reference FP16 dequantization from logical `(q_nk [N, K], scales_ng [N, G], zeros_ng)`."""
    out_features, in_features = int(q_nk.shape[0]), int(q_nk.shape[1])
    group_idx = torch.arange(in_features, device=q_nk.device) // group_size
    s_exp = scales_ng[:, group_idx].to(dtype=torch.float32)
    if zeros_ng is None:
        diff = q_nk.to(dtype=torch.float32) - float(W4A16_SYM_ZERO_POINT)
    else:
        z_exp = zeros_ng[:, group_idx].to(dtype=torch.float32)
        diff = q_nk.to(dtype=torch.float32) - z_exp
    return (diff * s_exp).to(dtype=torch.float16).contiguous()


def unpack_awq_linear(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    *,
    group_size: int = W4A16_GROUP_SIZE,
    zero_point: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Unpacks Hugging Face AutoAWQ (`version='gemm'`) tensors into logical `(q_nk, scales_ng, zeros_ng)`."""
    if group_size != W4A16_GROUP_SIZE:
        raise ValueError(f"Unsupported AWQ group_size={group_size}; expected {W4A16_GROUP_SIZE}")
    if qweight.dim() != 2 or qweight.dtype != torch.int32:
        raise ValueError(
            f"AWQ qweight must be 2D int32 [K, N//8], got {qweight.dtype} {tuple(qweight.shape)}"
        )
    in_features = int(qweight.shape[0])
    out_features = int(qweight.shape[1]) * 8
    if in_features <= 0 or (in_features % group_size) != 0:
        raise ValueError(
            f"AWQ in_features ({in_features}) must be positive and divisible by group_size ({group_size})"
        )
    num_groups = in_features // group_size

    if scales.shape != (num_groups, out_features):
        raise ValueError(
            f"AWQ scales shape mismatch: got {tuple(scales.shape)}, expected {(num_groups, out_features)}"
        )
    scales_ng = to_fp16_checked(scales, "awq.scales").T.contiguous()

    device = qweight.device
    rev_shifts = torch.tensor(
        [4 * slot for slot in AWQ_REVERSE_ORDER], dtype=torch.int64, device=device
    )
    qw_u32 = qweight.to(dtype=torch.int64) & 0xFFFFFFFF
    q_kn = ((qw_u32.unsqueeze(-1) >> rev_shifts) & 0xF).reshape(in_features, out_features)
    q_nk = q_kn.T.to(dtype=torch.uint8).contiguous()

    if zero_point:
        if qzeros is None:
            raise ValueError("AWQ asymmetric checkpoint (zero_point=True) is missing qzeros")
        if qzeros.dtype != torch.int32 or qzeros.shape != (num_groups, out_features // 8):
            raise ValueError(
                f"AWQ qzeros dtype/shape mismatch: got {qzeros.dtype} {tuple(qzeros.shape)}, "
                f"expected int32 {(num_groups, out_features // 8)}"
            )
        qz_u32 = qzeros.to(dtype=torch.int64) & 0xFFFFFFFF
        z_gn = ((qz_u32.unsqueeze(-1) >> rev_shifts) & 0xF).reshape(num_groups, out_features)
        zeros_ng = z_gn.T.to(dtype=torch.uint8).contiguous()
    else:
        zeros_ng = None

    return q_nk, scales_ng, zeros_ng


def unpack_gptq_symmetric_linear(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    g_idx: torch.Tensor | None = None,
    *,
    group_size: int = W4A16_GROUP_SIZE,
    checkpoint_format: str = "gptq",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpacks Hugging Face GPTQ symmetric (`sym=True, desc_act=False`) tensors into `(q_nk, scales_ng)`."""
    if group_size != W4A16_GROUP_SIZE:
        raise ValueError(f"Unsupported GPTQ group_size={group_size}; expected {W4A16_GROUP_SIZE}")
    if checkpoint_format not in ("gptq", "gptq_v2"):
        raise ValueError(
            f"Unsupported GPTQ checkpoint_format={checkpoint_format!r}; expected 'gptq' or 'gptq_v2'"
        )
    if qweight.dim() != 2 or qweight.dtype != torch.int32:
        raise ValueError(
            f"GPTQ qweight must be 2D int32 [K//8, N], got {qweight.dtype} {tuple(qweight.shape)}"
        )

    in_features = int(qweight.shape[0]) * 8
    out_features = int(qweight.shape[1])
    if in_features <= 0 or (in_features % group_size) != 0:
        raise ValueError(
            f"GPTQ in_features ({in_features}) must be positive and divisible by group_size ({group_size})"
        )
    if out_features <= 0:
        raise ValueError(f"GPTQ out_features must be positive, got {out_features}")
    num_groups = in_features // group_size

    if scales.shape != (num_groups, out_features):
        raise ValueError(
            f"GPTQ scales shape mismatch: got {tuple(scales.shape)}, expected {(num_groups, out_features)}"
        )
    scales_ng = to_fp16_checked(scales, "gptq.scales").T.contiguous()

    if g_idx is not None:
        if g_idx.dim() != 1 or g_idx.shape[0] != in_features:
            raise ValueError(
                f"GPTQ g_idx shape mismatch: got {tuple(g_idx.shape)}, expected {(in_features,)}"
            )
        expected_g_idx = torch.arange(in_features, dtype=torch.int64, device=g_idx.device) // group_size
        if not torch.equal(g_idx.to(dtype=torch.int64), expected_g_idx):
            raise ValueError(
                "GPTQ checkpoint has non-sequential / permuted g_idx (desc_act=True). "
                "Baryte explicitly rejects desc_act=True row permutations."
            )

    if qzeros is not None:
        if (out_features % 8) != 0 or qzeros.dtype != torch.int32 or qzeros.shape != (
            num_groups,
            out_features // 8,
        ):
            raise ValueError(
                f"GPTQ qzeros dtype/shape mismatch: got {qzeros.dtype} {tuple(qzeros.shape)}, "
                f"expected int32 {(num_groups, out_features // 8)}"
            )
        expected_nibble = 7 if checkpoint_format == "gptq" else W4A16_SYM_ZERO_POINT
        expected_word = sum(expected_nibble << (4 * i) for i in range(8))
        # Compare as unsigned 32-bit bits to avoid signed int32 literal mismatch for 0x88888888.
        qz_u32 = qzeros.to(dtype=torch.int64) & 0xFFFFFFFF
        if not (qz_u32 == expected_word).all().item():
            raise ValueError(
                f"GPTQ symmetric checkpoint has non-symmetric qzeros (expected uniform "
                f"0x{expected_word:08X} for checkpoint_format={checkpoint_format!r})"
            )

    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=qweight.device)
    qw_u32 = qweight.to(dtype=torch.int64) & 0xFFFFFFFF
    # qweight [K//8, N] -> [K//8, 8, N] -> [K, N] -> transpose [N, K]
    q_kn = ((qw_u32.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(in_features, out_features)
    q_nk = q_kn.T.to(dtype=torch.uint8).contiguous()
    return q_nk, scales_ng


class _SafetensorsSource:
    """Read-only lazy tensor accessor over a single or sharded safetensors directory."""

    def __init__(self, model_dir: Path) -> None:
        self._dir = model_dir
        self._tensor_to_file: dict[str, Path] = {}
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            with index_path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            weight_map = raw.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Empty or invalid weight_map in {index_path}")
            base_resolved = model_dir.resolve()
            for tname, rel in weight_map.items():
                rel_p = Path(rel)
                if rel_p.is_absolute() or ".." in rel_p.parts:
                    raise ValueError(f"Shard path {rel!r} escapes model directory")
                lexical_path = Path(os.path.normpath(str(base_resolved / rel_p)))
                try:
                    lexical_path.relative_to(base_resolved)
                except ValueError as exc:
                    raise ValueError(f"Shard path {rel!r} escapes model directory") from exc
                self._tensor_to_file[tname] = model_dir / rel_p
        else:
            single = model_dir / "model.safetensors"
            if single.is_file():
                shard_files = [single]
            else:
                shard_files = sorted(model_dir.glob("model-*.safetensors"))
            if not shard_files:
                raise FileNotFoundError(f"No safetensors files found in {model_dir}")
            for sf in shard_files:
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        if key in self._tensor_to_file:
                            raise ValueError(f"Duplicate tensor {key!r} across shards")
                        self._tensor_to_file[key] = sf
        self._handles: dict[Path, Any] = {}

    def __enter__(self) -> _SafetensorsSource:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self._handles.clear()

    def has(self, name: str) -> bool:
        return name in self._tensor_to_file

    def get(self, name: str) -> torch.Tensor:
        if name not in self._tensor_to_file:
            raise KeyError(f"Missing tensor {name!r} in {self._dir}")
        path = self._tensor_to_file[name]
        handle = self._handles.get(path)
        if handle is None:
            handle = safe_open(str(path), framework="pt", device="cpu")
            self._handles[path] = handle
        return handle.get_tensor(name)


def validate_hf_quant_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Validates Hugging Face `quantization_config` for supported AWQ or GPTQ symmetric checkpoints."""
    qcfg = raw_config.get("quantization_config")
    if not isinstance(qcfg, dict):
        raise ValueError("Source config.json does not contain a valid `quantization_config` object")

    quant_method = str(qcfg.get("quant_method", "")).lower()
    bits = qcfg.get("bits")
    if isinstance(bits, bool) or bits != W4A16_BITS:
        raise ValueError(f"Unsupported bit width bits={bits!r}; Baryte requires bits == {W4A16_BITS}")
    group_size = qcfg.get("group_size")
    if isinstance(group_size, bool) or group_size != W4A16_GROUP_SIZE:
        raise ValueError(
            f"Unsupported group_size={group_size!r}; Baryte requires group_size == {W4A16_GROUP_SIZE}"
        )

    if quant_method == "awq":
        version = str(qcfg.get("version", "gemm")).lower()
        if version != "gemm":
            raise ValueError(
                f"Unsupported AWQ version={version!r}; Baryte repacker supports AWQ version='gemm' only"
            )
        zero_point = bool(qcfg.get("zero_point", True))
        return {
            "source_format": "awq",
            "quant_method": "w4a16_asym" if zero_point else "w4a16_sym",
            "has_zero_point": zero_point,
            "checkpoint_format": "awq_gemm",
            "modules_to_not_convert": list(qcfg.get("modules_to_not_convert") or []),
        }

    if quant_method == "gptq":
        desc_act = qcfg.get("desc_act", False)
        if not isinstance(desc_act, bool):
            raise ValueError(f"GPTQ desc_act must be a boolean, got {desc_act!r}")
        if desc_act:
            raise ValueError(
                "Unsupported GPTQ checkpoint with desc_act=True: activation-order row permutations "
                "break coalesced group-scale loading and are explicitly rejected by Baryte"
            )
        sym = qcfg.get("sym", True)
        if not isinstance(sym, bool) or not sym:
            raise ValueError(
                "Unsupported GPTQ asymmetric checkpoint (sym=False); Baryte supports GPTQ "
                "symmetric (sym=True, desc_act=False) or AWQ asymmetric checkpoints"
            )
        ckpt_fmt = str(qcfg.get("checkpoint_format", "gptq")).lower()
        if ckpt_fmt not in ("gptq", "gptq_v2"):
            raise ValueError(
                f"Unsupported GPTQ checkpoint_format={ckpt_fmt!r}; expected 'gptq' or 'gptq_v2'"
            )
        return {
            "source_format": "gptq_sym",
            "quant_method": "w4a16_sym",
            "has_zero_point": False,
            "checkpoint_format": ckpt_fmt,
            "modules_to_not_convert": list(qcfg.get("modules_to_not_convert") or []),
        }

    raise ValueError(
        f"Unsupported quantization_config.quant_method={quant_method!r}; expected 'awq' or 'gptq'"
    )


def save_baryte_w4a16_checkpoint(
    output_dir: Path,
    raw_config: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    quant_manifest: dict[str, Any],
    *,
    max_shard_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Saves `config.json`, `baryte_quant.json`, and single or sharded `.safetensors`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "baryte_format": str(quant_manifest["format"]),
        "baryte_quant_method": str(quant_manifest["quant_method"]),
    }

    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(raw_config, f, indent=2)
        f.write("\n")
    with (output_dir / "baryte_quant.json").open("w", encoding="utf-8") as f:
        json.dump(quant_manifest, f, indent=2)
        f.write("\n")

    total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    if max_shard_size_bytes is None or total_bytes <= max_shard_size_bytes:
        save_file(tensors, str(output_dir / "model.safetensors"), metadata=metadata)
        return {"shards": ["model.safetensors"], "total_bytes": total_bytes}

    # Sharded output when requested for multi-GB models.
    shards: list[dict[str, torch.Tensor]] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for name in sorted(tensors.keys()):
        t = tensors[name]
        t_bytes = t.numel() * t.element_size()
        if cur_shard and (cur_bytes + t_bytes) > max_shard_size_bytes:
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[name] = t
        cur_bytes += t_bytes
    if cur_shard:
        shards.append(cur_shard)

    weight_map: dict[str, str] = {}
    shard_names: list[str] = []
    num_shards = len(shards)
    for idx, shard_dict in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
        save_file(shard_dict, str(output_dir / fname), metadata=metadata)
        shard_names.append(fname)
        for k in shard_dict:
            weight_map[k] = fname

    index_payload = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map,
    }
    with (output_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
        json.dump(index_payload, f, indent=2)
        f.write("\n")

    return {"shards": shard_names, "total_bytes": total_bytes}


def _unpack_source_linear(
    src: _SafetensorsSource,
    prefix: str,
    meta: dict[str, Any],
    expected_out: int,
    expected_in: int,
) -> tuple[bool, tuple[torch.Tensor, ...]]:
    """Returns `(is_quantized, payload)` where payload is `(q_nk, scales_ng, zeros_ng)` or `(fp16_w,)`."""
    qw_name = f"{prefix}.qweight"
    fp16_name = f"{prefix}.weight"
    has_q = src.has(qw_name)
    has_f = src.has(fp16_name)
    if has_q and has_f:
        raise ValueError(f"Ambiguous source module {prefix!r}: contains both .qweight and .weight")
    if not has_q and not has_f:
        raise KeyError(f"Missing weight for source module {prefix!r}")

    if has_f:
        w = to_fp16_checked(src.get(fp16_name), fp16_name)
        if tuple(w.shape) != (expected_out, expected_in):
            raise ValueError(
                f"FP16 weight {fp16_name!r} shape mismatch: got {tuple(w.shape)}, "
                f"expected {(expected_out, expected_in)}"
            )
        return False, (w,)

    qw = src.get(qw_name)
    sc = src.get(f"{prefix}.scales")
    qz_name = f"{prefix}.qzeros"
    qz = src.get(qz_name) if src.has(qz_name) else None

    if meta["source_format"] == "awq":
        q_nk, scales_ng, zeros_ng = unpack_awq_linear(
            qw, sc, qz, group_size=W4A16_GROUP_SIZE, zero_point=meta["has_zero_point"]
        )
    else:
        g_idx_name = f"{prefix}.g_idx"
        g_idx = src.get(g_idx_name) if src.has(g_idx_name) else None
        q_nk, scales_ng = unpack_gptq_symmetric_linear(
            qw,
            sc,
            qz,
            g_idx,
            group_size=W4A16_GROUP_SIZE,
            checkpoint_format=meta["checkpoint_format"],
        )
        zeros_ng = None

    if tuple(q_nk.shape) != (expected_out, expected_in):
        raise ValueError(
            f"Unpacked W4A16 weight {prefix!r} shape mismatch: got {tuple(q_nk.shape)}, "
            f"expected {(expected_out, expected_in)}"
        )
    return True, (q_nk, scales_ng, zeros_ng)


def _store_packed_linear(
    out_tensors: dict[str, torch.Tensor],
    dst_prefix: str,
    q_nk: torch.Tensor,
    scales_ng: torch.Tensor,
    zeros_ng: torch.Tensor | None,
    device: torch.device,
) -> None:
    qw, sc, qz = pack_w4a16_tensor(
        q_nk.to(device),
        scales_ng.to(device),
        None if zeros_ng is None else zeros_ng.to(device),
        group_size=W4A16_GROUP_SIZE,
    )
    out_tensors[f"{dst_prefix}.qweight"] = qw.to("cpu")
    out_tensors[f"{dst_prefix}.scales"] = sc.to("cpu")
    if qz is not None:
        out_tensors[f"{dst_prefix}.qzeros"] = qz.to("cpu")


def _is_moe_layer(cfg: ModelConfig, layer_idx: int, mlp_only_layers: set[int]) -> bool:
    if layer_idx in mlp_only_layers or cfg.num_experts <= 0:
        return False
    return cfg.decoder_sparse_step > 0 and ((layer_idx + 1) % cfg.decoder_sparse_step == 0)


def repack_checkpoint_dir(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    interleave_gate_up: bool = False,
    device: str | None = None,
    max_shard_size_gb: float | None = None,
) -> dict[str, Any]:
    """Repacks an HF AWQ or GPTQ-symmetric MoE checkpoint directory into `baryte_w4a16_v1`."""
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    with (in_dir / "config.json").open("r", encoding="utf-8") as f:
        raw_config = json.load(f)

    cfg = parse_model_config(raw_config)
    qmeta = validate_hf_quant_config(raw_config)
    mlp_only_layers = set(int(x) for x in (raw_config.get("mlp_only_layers") or []))
    pack_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    out_tensors: dict[str, torch.Tensor] = {}
    fp16_modules: list[str] = ["embed_tokens"]

    with _SafetensorsSource(in_dir) as src:
        out_tensors["model.embed_tokens.weight"] = to_fp16_checked(
            src.get("model.embed_tokens.weight"), "model.embed_tokens.weight"
        )
        out_tensors["model.norm.weight"] = to_fp16_checked(
            src.get("model.norm.weight"), "model.norm.weight"
        )
        if not cfg.tie_word_embeddings:
            is_q, payload = _unpack_source_linear(
                src, "lm_head", qmeta, cfg.vocab_size, cfg.hidden_size
            )
            if is_q:
                _store_packed_linear(out_tensors, "lm_head", payload[0], payload[1], payload[2], pack_device)
            else:
                out_tensors["lm_head.weight"] = payload[0]
                fp16_modules.append("lm_head")

        h = cfg.hidden_size
        q_dim = cfg.q_dim
        kv_dim = cfg.kv_dim
        qkv_dim = q_dim + 2 * kv_dim

        for l_idx in range(cfg.num_hidden_layers):
            lp = f"model.layers.{l_idx}"
            out_tensors[f"{lp}.input_layernorm.weight"] = to_fp16_checked(
                src.get(f"{lp}.input_layernorm.weight"), f"{lp}.input_layernorm.weight"
            )
            out_tensors[f"{lp}.post_attention_layernorm.weight"] = to_fp16_checked(
                src.get(f"{lp}.post_attention_layernorm.weight"),
                f"{lp}.post_attention_layernorm.weight",
            )
            out_tensors[f"{lp}.self_attn.q_norm.weight"] = to_fp16_checked(
                src.get(f"{lp}.self_attn.q_norm.weight"), f"{lp}.self_attn.q_norm.weight"
            )
            out_tensors[f"{lp}.self_attn.k_norm.weight"] = to_fp16_checked(
                src.get(f"{lp}.self_attn.k_norm.weight"), f"{lp}.self_attn.k_norm.weight"
            )

            # Fused QKV projection
            q_is_q, q_pay = _unpack_source_linear(src, f"{lp}.self_attn.q_proj", qmeta, q_dim, h)
            k_is_q, k_pay = _unpack_source_linear(src, f"{lp}.self_attn.k_proj", qmeta, kv_dim, h)
            v_is_q, v_pay = _unpack_source_linear(src, f"{lp}.self_attn.v_proj", qmeta, kv_dim, h)
            if not (q_is_q == k_is_q == v_is_q):
                raise ValueError(
                    f"Layer {l_idx} has mixed quantized/FP16 q/k/v projections; cannot fuse QKV"
                )
            if q_is_q:
                q_nk = torch.cat((q_pay[0], k_pay[0], v_pay[0]), dim=0)
                s_ng = torch.cat((q_pay[1], k_pay[1], v_pay[1]), dim=0)
                z_ng = (
                    None
                    if q_pay[2] is None
                    else torch.cat((q_pay[2], k_pay[2], v_pay[2]), dim=0)
                )
                _store_packed_linear(
                    out_tensors, f"{lp}.self_attn.qkv_proj", q_nk, s_ng, z_ng, pack_device
                )
            else:
                out_tensors[f"{lp}.self_attn.qkv_proj.weight"] = torch.cat(
                    (q_pay[0], k_pay[0], v_pay[0]), dim=0
                ).contiguous()
                fp16_modules.append(f"{lp}.self_attn.qkv_proj")

            # Optional fused QKV bias
            qb_name = f"{lp}.self_attn.q_proj.bias"
            kb_name = f"{lp}.self_attn.k_proj.bias"
            vb_name = f"{lp}.self_attn.v_proj.bias"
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
                out_tensors[f"{lp}.self_attn.qkv_proj.bias"] = torch.cat((qb, kb, vb), dim=0)
                assert out_tensors[f"{lp}.self_attn.qkv_proj.bias"].shape == (qkv_dim,)

            # O projection
            o_is_q, o_pay = _unpack_source_linear(src, f"{lp}.self_attn.o_proj", qmeta, h, q_dim)
            if o_is_q:
                _store_packed_linear(
                    out_tensors, f"{lp}.self_attn.o_proj", o_pay[0], o_pay[1], o_pay[2], pack_device
                )
            else:
                out_tensors[f"{lp}.self_attn.o_proj.weight"] = o_pay[0]
                fp16_modules.append(f"{lp}.self_attn.o_proj")
            ob_name = f"{lp}.self_attn.o_proj.bias"
            if cfg.attention_bias or src.has(ob_name):
                out_tensors[ob_name] = to_fp16_checked(src.get(ob_name), ob_name)

            # MLP / Sparse-MoE
            if _is_moe_layer(cfg, l_idx, mlp_only_layers):
                r_is_q, r_pay = _unpack_source_linear(
                    src, f"{lp}.mlp.gate", qmeta, cfg.num_experts, h
                )
                if r_is_q:
                    _store_packed_linear(
                        out_tensors, f"{lp}.mlp.gate", r_pay[0], r_pay[1], r_pay[2], pack_device
                    )
                else:
                    out_tensors[f"{lp}.mlp.gate.weight"] = r_pay[0]
                    if "router" not in fp16_modules:
                        fp16_modules.append("router")

                i_moe = cfg.moe_intermediate_size
                if interleave_gate_up:
                    gu_qw_list: list[torch.Tensor] = []
                    gu_sc_list: list[torch.Tensor] = []
                    gu_qz_list: list[torch.Tensor] = []
                    gu_fp16_list: list[torch.Tensor] = []
                    gu_is_q: bool | None = None
                    for e_idx in range(cfg.num_experts):
                        g_q, g_pay = _unpack_source_linear(
                            src, f"{lp}.mlp.experts.{e_idx}.gate_proj", qmeta, i_moe, h
                        )
                        u_q, u_pay = _unpack_source_linear(
                            src, f"{lp}.mlp.experts.{e_idx}.up_proj", qmeta, i_moe, h
                        )
                        if g_q != u_q:
                            raise ValueError(
                                f"Layer {l_idx} expert {e_idx} has mixed gate/up precision"
                            )
                        if gu_is_q is None:
                            gu_is_q = g_q
                        elif gu_is_q != g_q:
                            raise ValueError(
                                f"Layer {l_idx} has mixed quantized/FP16 experts across gate_up_proj"
                            )
                        if g_q:
                            gu_q_nk = _interleave_gate_up_rows(g_pay[0], u_pay[0])
                            gu_s_ng = _interleave_gate_up_rows(g_pay[1], u_pay[1])
                            gu_z_ng = (
                                None
                                if g_pay[2] is None
                                else _interleave_gate_up_rows(g_pay[2], u_pay[2])
                            )
                            qw, sc, qz = pack_w4a16_tensor(
                                gu_q_nk.to(pack_device),
                                gu_s_ng.to(pack_device),
                                None if gu_z_ng is None else gu_z_ng.to(pack_device),
                                group_size=W4A16_GROUP_SIZE,
                            )
                            gu_qw_list.append(qw.to("cpu"))
                            gu_sc_list.append(sc.to("cpu"))
                            if qz is not None:
                                gu_qz_list.append(qz.to("cpu"))
                        else:
                            gu_fp16_list.append(_interleave_gate_up_rows(g_pay[0], u_pay[0]))

                    if gu_is_q:
                        out_tensors[f"{lp}.mlp.experts.gate_up_proj.qweight"] = torch.stack(
                            gu_qw_list, dim=0
                        ).contiguous()
                        out_tensors[f"{lp}.mlp.experts.gate_up_proj.scales"] = torch.stack(
                            gu_sc_list, dim=0
                        ).contiguous()
                        if gu_qz_list:
                            out_tensors[f"{lp}.mlp.experts.gate_up_proj.qzeros"] = torch.stack(
                                gu_qz_list, dim=0
                            ).contiguous()
                    else:
                        out_tensors[f"{lp}.mlp.experts.gate_up_proj.weight"] = torch.stack(
                            gu_fp16_list, dim=0
                        ).contiguous()
                        fp16_modules.append(f"{lp}.mlp.experts.gate_up_proj")
                else:
                    for proj_name, out_d, in_d in (("gate_proj", i_moe, h), ("up_proj", i_moe, h)):
                        _repack_stacked_expert_proj(
                            src,
                            out_tensors,
                            fp16_modules,
                            lp,
                            proj_name,
                            cfg.num_experts,
                            out_d,
                            in_d,
                            qmeta,
                            pack_device,
                        )

                _repack_stacked_expert_proj(
                    src,
                    out_tensors,
                    fp16_modules,
                    lp,
                    "down_proj",
                    cfg.num_experts,
                    h,
                    i_moe,
                    qmeta,
                    pack_device,
                )
            else:
                inter = cfg.intermediate_size
                for proj_name, out_d, in_d in (
                    ("gate_proj", inter, h),
                    ("up_proj", inter, h),
                    ("down_proj", h, inter),
                ):
                    p_is_q, p_pay = _unpack_source_linear(
                        src, f"{lp}.mlp.{proj_name}", qmeta, out_d, in_d
                    )
                    if p_is_q:
                        _store_packed_linear(
                            out_tensors,
                            f"{lp}.mlp.{proj_name}",
                            p_pay[0],
                            p_pay[1],
                            p_pay[2],
                            pack_device,
                        )
                    else:
                        out_tensors[f"{lp}.mlp.{proj_name}.weight"] = p_pay[0]
                        fp16_modules.append(f"{lp}.mlp.{proj_name}")

    quant_manifest: dict[str, Any] = {
        "format": W4A16_FORMAT_NAME,
        "quant_method": qmeta["quant_method"],
        "source_format": qmeta["source_format"],
        "bits": W4A16_BITS,
        "group_size": W4A16_GROUP_SIZE,
        "has_zero_point": qmeta["has_zero_point"],
        "desc_act": False,
        "tile_k": W4A16_TILE_K,
        "tile_n": W4A16_TILE_N,
        "fused_qkv": True,
        "stacked_experts": True,
        "interleaved_gate_up": interleave_gate_up,
        "gate_up_interleave_block": W4A16_GATE_UP_INTERLEAVE_BLOCK,
        "fp16_modules": fp16_modules,
    }

    max_shard_bytes = (
        int(max_shard_size_gb * (1024**3)) if max_shard_size_gb is not None else None
    )
    save_info = save_baryte_w4a16_checkpoint(
        out_dir, raw_config, out_tensors, quant_manifest, max_shard_size_bytes=max_shard_bytes
    )
    return {
        "manifest": quant_manifest,
        **save_info,
    }


def _repack_stacked_expert_proj(
    src: _SafetensorsSource,
    out_tensors: dict[str, torch.Tensor],
    fp16_modules: list[str],
    layer_prefix: str,
    proj_name: str,
    num_experts: int,
    out_dim: int,
    in_dim: int,
    qmeta: dict[str, Any],
    pack_device: torch.device,
) -> None:
    qw_list: list[torch.Tensor] = []
    sc_list: list[torch.Tensor] = []
    qz_list: list[torch.Tensor] = []
    fp16_list: list[torch.Tensor] = []
    proj_is_q: bool | None = None

    for e_idx in range(num_experts):
        is_q, pay = _unpack_source_linear(
            src, f"{layer_prefix}.mlp.experts.{e_idx}.{proj_name}", qmeta, out_dim, in_dim
        )
        if proj_is_q is None:
            proj_is_q = is_q
        elif proj_is_q != is_q:
            raise ValueError(
                f"{layer_prefix}.mlp.experts.{proj_name} has mixed quantized/FP16 experts"
            )
        if is_q:
            qw, sc, qz = pack_w4a16_tensor(
                pay[0].to(pack_device),
                pay[1].to(pack_device),
                None if pay[2] is None else pay[2].to(pack_device),
                group_size=W4A16_GROUP_SIZE,
            )
            qw_list.append(qw.to("cpu"))
            sc_list.append(sc.to("cpu"))
            if qz is not None:
                qz_list.append(qz.to("cpu"))
        else:
            fp16_list.append(pay[0])

    dst = f"{layer_prefix}.mlp.experts.{proj_name}"
    if proj_is_q:
        out_tensors[f"{dst}.qweight"] = torch.stack(qw_list, dim=0).contiguous()
        out_tensors[f"{dst}.scales"] = torch.stack(sc_list, dim=0).contiguous()
        if qz_list:
            out_tensors[f"{dst}.qzeros"] = torch.stack(qz_list, dim=0).contiguous()
    else:
        out_tensors[f"{dst}.weight"] = torch.stack(fp16_list, dim=0).contiguous()
        fp16_modules.append(dst)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repack Hugging Face AWQ or GPTQ-symmetric checkpoints into Baryte canonical W4A16 format."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Source HF AWQ/GPTQ directory")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Destination Baryte W4A16 directory"
    )
    parser.add_argument(
        "--interleave-gate-up",
        action="store_true",
        help="Interleave MoE W_gate/W_up in blocks of 8 rows into gate_up_proj (for Phase 3 D3.3)",
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Packing device (cuda or cpu; defaults to cuda if available)"
    )
    parser.add_argument(
        "--max-shard-size-gb",
        type=float,
        default=None,
        help="Optional max safetensors shard size in GiB (omit for single model.safetensors)",
    )
    args = parser.parse_args()

    result = repack_checkpoint_dir(
        args.input_dir,
        args.output_dir,
        interleave_gate_up=args.interleave_gate_up,
        device=args.device,
        max_shard_size_gb=args.max_shard_size_gb,
    )
    size_mb = result["total_bytes"] / (1024.0 * 1024.0)
    print(
        f"Repacked {args.input_dir} -> {args.output_dir} "
        f"({result['manifest']['quant_method']}, source={result['manifest']['source_format']}, "
        f"interleaved_gate_up={result['manifest']['interleaved_gate_up']}, "
        f"{size_mb:.2f} MiB, shards={len(result['shards'])})"
    )


if __name__ == "__main__":
    main()
