"""Verification tests for D2.1 canonical W4A16 layout, AWQ/GPTQ repacking, local quantizer, and C++ loader."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

import baryte_ops
from tools.generate_mini_moe import generate_mini_moe_fixture
from tools.quantize_w4a16 import (
    quantize_checkpoint_dir,
    quantize_rtn_asymmetric,
    quantize_rtn_symmetric,
    search_awq_channel_scales,
)
from tools.repack_w4a16 import (
    AWQ_ORDER,
    W4A16_GROUP_SIZE,
    W4A16_SYM_ZERO_POINT,
    deinterleave_gate_up,
    dequant_raw_w4a16,
    dequant_w4a16_tensor,
    interleave_gate_up,
    pack_w4a16_tensor,
    repack_checkpoint_dir,
    unpack_awq_linear,
    unpack_gptq_symmetric_linear,
    unpack_w4a16_tensor,
    validate_hf_quant_config,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for W4A16 GPU tests")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CPP_TEST_BIN = (
    _REPO_ROOT / "build" / ("baryte_w4a16_tests.exe" if sys.platform == "win32" else "baryte_w4a16_tests")
)


def _pack_hf_awq_linear(
    q_nk: torch.Tensor, scales_ng: torch.Tensor, zeros_ng: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Packs logical `(q_nk [N, K], scales_ng [N, G], zeros_ng [N, G])` into HF AutoAWQ `gemm` tensors."""
    n, k = q_nk.shape
    assert n % 8 == 0 and k % W4A16_GROUP_SIZE == 0
    q_kn = q_nk.T.to(torch.int64).contiguous()  # [K, N]
    q_words = torch.zeros((k, n // 8), dtype=torch.int64)
    for nibble_idx, col_slot in enumerate(AWQ_ORDER):
        q_words |= (q_kn[:, col_slot::8] & 0xF) << (4 * nibble_idx)
    qweight = q_words.to(torch.int32).contiguous()
    scales = scales_ng.T.to(torch.float16).contiguous()

    qzeros: torch.Tensor | None = None
    if zeros_ng is not None:
        z_gn = zeros_ng.T.to(torch.int64).contiguous()
        z_words = torch.zeros((z_gn.shape[0], n // 8), dtype=torch.int64)
        for nibble_idx, col_slot in enumerate(AWQ_ORDER):
            z_words |= (z_gn[:, col_slot::8] & 0xF) << (4 * nibble_idx)
        qzeros = z_words.to(torch.int32).contiguous()
    return qweight, scales, qzeros


def _pack_hf_gptq_sym_linear(
    q_nk: torch.Tensor, scales_ng: torch.Tensor, *, checkpoint_format: str = "gptq"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packs logical `(q_nk [N, K], scales_ng [N, G])` into HF GPTQ symmetric tensors."""
    n, k = q_nk.shape
    assert n % 8 == 0 and k % W4A16_GROUP_SIZE == 0
    q_kn = q_nk.T.to(torch.int64).contiguous()  # [K, N]
    q_words = torch.zeros((k // 8, n), dtype=torch.int64)
    for i in range(8):
        q_words |= (q_kn[i::8, :] & 0xF) << (4 * i)
    qweight = q_words.to(torch.int32).contiguous()
    scales = scales_ng.T.to(torch.float16).contiguous()

    num_groups = k // W4A16_GROUP_SIZE
    zp_nib = 7 if checkpoint_format == "gptq" else W4A16_SYM_ZERO_POINT
    z_word_u32 = sum(zp_nib << (4 * i) for i in range(8))
    qzeros = torch.full((num_groups, n // 8), z_word_u32, dtype=torch.int64).to(torch.int32)
    g_idx = (torch.arange(k, dtype=torch.int32) // W4A16_GROUP_SIZE).contiguous()
    return qweight, scales, qzeros, g_idx


def _run_cpp_loader_check(checkpoint_dir: Path) -> None:
    if not _CPP_TEST_BIN.is_file():
        pytest.skip(f"C++ test binary not built at {_CPP_TEST_BIN}")
    env = os.environ.copy()
    env["BARYTE_TEST_W4A16_DIR"] = str(checkpoint_dir)
    proc = subprocess.run(
        [str(_CPP_TEST_BIN), "--gtest_filter=W4A16LoaderTest.ExternalCheckpointDirIfConfigured"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"C++ loader verification failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.parametrize(
    ("out_features", "in_features"),
    [
        (64, 128),
        (256, 512),
        (768, 2048),
        (1536, 512),
        # Non-square & unaligned padding edge cases
        (17, 130),
        (73, 256),
        (128, 192),
    ],
)
@pytest.mark.parametrize("has_zero_point", [False, True])
def test_canonical_pack_unpack_dequant_cpu_gpu_exact(
    out_features: int, in_features: int, has_zero_point: bool
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(out_features * 31 + in_features + int(has_zero_point))
    num_groups = (in_features + W4A16_GROUP_SIZE - 1) // W4A16_GROUP_SIZE
    q_nk = torch.randint(0, 16, (out_features, in_features), generator=gen, dtype=torch.uint8)
    scales_ng = (
        0.5 * torch.randn((out_features, num_groups), generator=gen, dtype=torch.float32)
    ).to(torch.float16)
    zeros_ng = (
        torch.randint(0, 16, (out_features, num_groups), generator=gen, dtype=torch.uint8)
        if has_zero_point
        else None
    )

    # Python CPU pack vs CUDA kernel pack: must be bit-identical
    py_qw, py_sc, py_qz = pack_w4a16_tensor(q_nk, scales_ng, zeros_ng)
    gpu_qw, gpu_sc, gpu_qz = baryte_ops.w4a16_pack(
        q_nk.cuda(), scales_ng.cuda(), None if zeros_ng is None else zeros_ng.cuda()
    )
    assert torch.equal(py_qw, gpu_qw.cpu())
    assert torch.equal(py_sc.view(torch.int16), gpu_sc.cpu().view(torch.int16))
    if has_zero_point:
        assert py_qz is not None and gpu_qz is not None
        assert torch.equal(py_qz, gpu_qz.cpu())
    else:
        assert py_qz is None and gpu_qz is None

    # CPU unpack and GPU unpack: zero bit mismatches
    py_u_q, py_u_s, py_u_z = unpack_w4a16_tensor(py_qw, py_sc, py_qz, out_features, in_features)
    gpu_u_q, gpu_u_s, gpu_u_z = baryte_ops.w4a16_unpack_raw(
        gpu_qw, gpu_sc, gpu_qz, out_features, in_features
    )
    expected_z = (
        zeros_ng
        if has_zero_point
        else torch.full((out_features, num_groups), W4A16_SYM_ZERO_POINT, dtype=torch.uint8)
    )
    assert torch.equal(py_u_q, q_nk)
    assert torch.equal(gpu_u_q.cpu(), q_nk)
    assert torch.equal(py_u_s.view(torch.int16), scales_ng.view(torch.int16))
    assert torch.equal(gpu_u_s.cpu().view(torch.int16), scales_ng.view(torch.int16))
    assert torch.equal(py_u_z, expected_z)
    assert torch.equal(gpu_u_z.cpu(), expected_z)

    # PTX lop3.b32 magic-bias GPU dequant == reference FP16 dequant bitwise
    ref_f16 = dequant_raw_w4a16(q_nk, scales_ng, zeros_ng)
    py_f16 = dequant_w4a16_tensor(py_qw, py_sc, py_qz, out_features, in_features)
    gpu_f16 = baryte_ops.w4a16_dequant_f16(gpu_qw, gpu_sc, gpu_qz, out_features, in_features).cpu()
    assert torch.equal(py_f16.view(torch.int16), ref_f16.view(torch.int16))
    assert torch.equal(gpu_f16.view(torch.int16), ref_f16.view(torch.int16))


@pytest.mark.parametrize("has_zero_point", [False, True])
def test_torch_library_opcheck_w4a16_ops(has_zero_point: bool) -> None:
    gen = torch.Generator(device="cpu").manual_seed(99 + int(has_zero_point))
    n, k = 128, 256
    g = k // W4A16_GROUP_SIZE
    q_nk = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.uint8).cuda()
    s_ng = torch.randn((n, g), generator=gen, dtype=torch.float32).to(torch.float16).cuda()
    z_ng = torch.randint(0, 16, (n, g), generator=gen, dtype=torch.uint8).cuda() if has_zero_point else None

    torch.library.opcheck(torch.ops.baryte.w4a16_pack, (q_nk, s_ng, z_ng, W4A16_GROUP_SIZE))
    qw, sc, qz = baryte_ops.w4a16_pack(q_nk, s_ng, z_ng)
    torch.library.opcheck(
        torch.ops.baryte.w4a16_unpack_raw, (qw, sc, qz, n, k, W4A16_GROUP_SIZE)
    )
    torch.library.opcheck(
        torch.ops.baryte.w4a16_dequant_f16, (qw, sc, qz, n, k, W4A16_GROUP_SIZE)
    )


@pytest.mark.parametrize("has_zero_point", [False, True])
def test_interleaved_gate_up_roundtrip_exact(has_zero_point: bool) -> None:
    gen = torch.Generator(device="cpu").manual_seed(2025 + int(has_zero_point))
    inter, hidden = 256, 512
    g = hidden // W4A16_GROUP_SIZE
    q_g = torch.randint(0, 16, (inter, hidden), generator=gen, dtype=torch.uint8)
    q_u = torch.randint(0, 16, (inter, hidden), generator=gen, dtype=torch.uint8)
    s_g = torch.randn((inter, g), generator=gen, dtype=torch.float32).to(torch.float16)
    s_u = torch.randn((inter, g), generator=gen, dtype=torch.float32).to(torch.float16)
    z_g = torch.randint(0, 16, (inter, g), generator=gen, dtype=torch.uint8) if has_zero_point else None
    z_u = torch.randint(0, 16, (inter, g), generator=gen, dtype=torch.uint8) if has_zero_point else None

    q_gu = interleave_gate_up(q_g, q_u)
    s_gu = interleave_gate_up(s_g, s_u)
    z_gu = None if z_g is None else interleave_gate_up(z_g, z_u)

    qw, sc, qz = baryte_ops.w4a16_pack(
        q_gu.cuda(), s_gu.cuda(), None if z_gu is None else z_gu.cuda()
    )
    unp_q, unp_s, unp_z = baryte_ops.w4a16_unpack_raw(qw, sc, qz, 2 * inter, hidden)
    deq_gu = baryte_ops.w4a16_dequant_f16(qw, sc, qz, 2 * inter, hidden).cpu()

    rec_qg, rec_qu = deinterleave_gate_up(unp_q.cpu())
    rec_sg, rec_su = deinterleave_gate_up(unp_s.cpu())
    rec_zg, rec_zu = deinterleave_gate_up(unp_z.cpu())
    rec_fg, rec_fu = deinterleave_gate_up(deq_gu)

    assert torch.equal(rec_qg, q_g)
    assert torch.equal(rec_qu, q_u)
    assert torch.equal(rec_sg.view(torch.int16), s_g.view(torch.int16))
    assert torch.equal(rec_su.view(torch.int16), s_u.view(torch.int16))
    if has_zero_point:
        assert torch.equal(rec_zg, z_g)
        assert torch.equal(rec_zu, z_u)
    assert torch.equal(rec_fg.view(torch.int16), dequant_raw_w4a16(q_g, s_g, z_g).view(torch.int16))
    assert torch.equal(rec_fu.view(torch.int16), dequant_raw_w4a16(q_u, s_u, z_u).view(torch.int16))


def test_awq_and_gptq_unpack_and_loud_rejections() -> None:
    gen = torch.Generator(device="cpu").manual_seed(314)
    n, k = 192, 384
    g = k // W4A16_GROUP_SIZE
    q_nk = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.uint8)
    s_ng = (0.2 * torch.randn((n, g), generator=gen, dtype=torch.float32)).to(torch.float16)
    z_ng = torch.randint(0, 16, (n, g), generator=gen, dtype=torch.uint8)

    # AWQ asymmetric exact round-trip -> canonical pack -> GPU PTX dequant
    awq_qw, awq_sc, awq_qz = _pack_hf_awq_linear(q_nk, s_ng, z_ng)
    u_q, u_s, u_z = unpack_awq_linear(awq_qw, awq_sc, awq_qz, zero_point=True)
    assert torch.equal(u_q, q_nk)
    assert torch.equal(u_s.view(torch.int16), s_ng.view(torch.int16))
    assert u_z is not None and torch.equal(u_z, z_ng)
    c_qw, c_sc, c_qz = pack_w4a16_tensor(u_q, u_s, u_z)
    gpu_deq = baryte_ops.w4a16_dequant_f16(c_qw.cuda(), c_sc.cuda(), c_qz.cuda(), n, k).cpu()
    assert torch.equal(gpu_deq.view(torch.int16), dequant_raw_w4a16(q_nk, s_ng, z_ng).view(torch.int16))

    # GPTQ symmetric (v1 qzeros=7+1=8 AND v2 qzeros=8) exact round-trip
    for ckpt_fmt in ("gptq", "gptq_v2"):
        g_qw, g_sc, g_qz, g_idx = _pack_hf_gptq_sym_linear(q_nk, s_ng, checkpoint_format=ckpt_fmt)
        gq, gs = unpack_gptq_symmetric_linear(
            g_qw, g_sc, g_qz, g_idx, checkpoint_format=ckpt_fmt
        )
        assert torch.equal(gq, q_nk)
        assert torch.equal(gs.view(torch.int16), s_ng.view(torch.int16))
        c_qw, c_sc, c_qz = pack_w4a16_tensor(gq, gs, None)
        assert c_qz is None
        gpu_deq = baryte_ops.w4a16_dequant_f16(c_qw.cuda(), c_sc.cuda(), None, n, k).cpu()
        assert torch.equal(
            gpu_deq.view(torch.int16), dequant_raw_w4a16(q_nk, s_ng, None).view(torch.int16)
        )

    # Loud rejections
    g_qw, g_sc, g_qz, g_idx = _pack_hf_gptq_sym_linear(q_nk, s_ng, checkpoint_format="gptq")
    bad_g_idx = g_idx.flip(0)
    with pytest.raises(ValueError, match="desc_act"):
        unpack_gptq_symmetric_linear(g_qw, g_sc, g_qz, bad_g_idx)

    bad_qz = g_qz.clone()
    bad_qz[0, 0] = 0x12345678
    with pytest.raises(ValueError, match="non-symmetric"):
        unpack_gptq_symmetric_linear(g_qw, g_sc, bad_qz, g_idx, checkpoint_format="gptq")

    with pytest.raises(ValueError, match="desc_act=True"):
        validate_hf_quant_config(
            {"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": True, "sym": True}}
        )
    with pytest.raises(ValueError, match="sym=False"):
        validate_hf_quant_config(
            {"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": False, "sym": False}}
        )
    with pytest.raises(ValueError, match="bit width"):
        validate_hf_quant_config(
            {"quantization_config": {"quant_method": "awq", "bits": 8, "group_size": 128, "version": "gemm"}}
        )
    with pytest.raises(ValueError, match="group_size"):
        validate_hf_quant_config(
            {"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 64, "version": "gemm"}}
        )
    with pytest.raises(ValueError, match="version"):
        validate_hf_quant_config(
            {"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "version": "marlin"}}
        )


def _build_synthetic_hf_quant_checkpoint(
    fp16_dir: Path, dst_dir: Path, *, mode: str
) -> None:
    """Converts an FP16 mini-MoE fixture into a genuine HF AWQ or GPTQ-symmetric checkpoint."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    with (fp16_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    if mode == "awq":
        cfg["quantization_config"] = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": 128,
            "zero_point": True,
            "version": "gemm",
            "modules_to_not_convert": ["lm_head", "mlp.gate"],
        }
    elif mode == "gptq_sym":
        cfg["quantization_config"] = {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 128,
            "desc_act": False,
            "sym": True,
            "checkpoint_format": "gptq",
        }
    else:
        raise ValueError(mode)

    with (dst_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    src_tensors = load_file(str(fp16_dir / "model.safetensors"))
    out_tensors: dict[str, torch.Tensor] = {}
    for name, tensor in src_tensors.items():
        is_quant_target = (
            name.endswith(".weight")
            and tensor.dim() == 2
            and (
                ".self_attn." in name
                or ".mlp.experts." in name
                or name.endswith((".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight"))
            )
            and not name.endswith(("_norm.weight", "layernorm.weight"))
        )
        if not is_quant_target:
            out_tensors[name] = tensor
            continue

        prefix = name[: -len(".weight")]
        if mode == "awq":
            q_nk, s_ng, z_ng = quantize_rtn_asymmetric(tensor)
            qw, sc, qz = _pack_hf_awq_linear(q_nk, s_ng, z_ng)
            out_tensors[f"{prefix}.qweight"] = qw
            out_tensors[f"{prefix}.scales"] = sc
            assert qz is not None
            out_tensors[f"{prefix}.qzeros"] = qz
        else:
            q_nk, s_ng = quantize_rtn_symmetric(tensor)
            qw, sc, qz, g_idx = _pack_hf_gptq_sym_linear(q_nk, s_ng, checkpoint_format="gptq")
            out_tensors[f"{prefix}.qweight"] = qw
            out_tensors[f"{prefix}.scales"] = sc
            out_tensors[f"{prefix}.qzeros"] = qz
            out_tensors[f"{prefix}.g_idx"] = g_idx

    save_file(out_tensors, str(dst_dir / "model.safetensors"))


@pytest.mark.parametrize(
    ("mode", "interleave_gate_up"),
    [("awq", False), ("awq", True), ("gptq_sym", False), ("gptq_sym", True)],
)
def test_repack_awq_and_gptq_full_checkpoint_and_cpp_loader(
    tmp_path: Path, mode: str, interleave_gate_up: bool
) -> None:
    fp16_dir = tmp_path / "mini_olmoe_fp16"
    generate_mini_moe_fixture("mini-olmoe", fp16_dir, seed=42, seq_len=4)

    hf_quant_dir = tmp_path / f"hf_{mode}"
    _build_synthetic_hf_quant_checkpoint(fp16_dir, hf_quant_dir, mode=mode)

    repacked_dir = tmp_path / f"baryte_{mode}_inter{int(interleave_gate_up)}"
    res = repack_checkpoint_dir(
        hf_quant_dir, repacked_dir, interleave_gate_up=interleave_gate_up, device="cuda"
    )
    manifest = res["manifest"]
    assert manifest["format"] == "baryte_w4a16_v1"
    assert manifest["desc_act"] is False
    assert manifest["interleaved_gate_up"] is interleave_gate_up
    assert manifest["quant_method"] == ("w4a16_asym" if mode == "awq" else "w4a16_sym")

    # Verify exact dequant parity on fused QKV & expert weights against original HF quantized source
    repacked = load_file(str(repacked_dir / "model.safetensors"))
    src_hf = load_file(str(hf_quant_dir / "model.safetensors"))
    p = "model.layers.0.self_attn"
    if mode == "awq":
        ref_parts = [
            dequant_raw_w4a16(*unpack_awq_linear(src_hf[f"{p}.{k}.qweight"], src_hf[f"{p}.{k}.scales"], src_hf[f"{p}.{k}.qzeros"]))
            for k in ("q_proj", "k_proj", "v_proj")
        ]
    else:
        ref_parts = [
            dequant_raw_w4a16(
                *unpack_gptq_symmetric_linear(
                    src_hf[f"{p}.{k}.qweight"], src_hf[f"{p}.{k}.scales"], src_hf[f"{p}.{k}.qzeros"], src_hf[f"{p}.{k}.g_idx"]
                ),
                None,
            )
            for k in ("q_proj", "k_proj", "v_proj")
        ]
    ref_qkv = torch.cat(ref_parts, dim=0)
    qz = repacked.get(f"{p}.qkv_proj.qzeros")
    gpu_qkv = baryte_ops.w4a16_dequant_f16(
        repacked[f"{p}.qkv_proj.qweight"].cuda(),
        repacked[f"{p}.qkv_proj.scales"].cuda(),
        None if qz is None else qz.cuda(),
        ref_qkv.shape[0],
        ref_qkv.shape[1],
    ).cpu()
    assert torch.equal(gpu_qkv.view(torch.int16), ref_qkv.view(torch.int16))

    # Cross-language check: C++ loader loads every layer cleanly & runs GPU dequant
    _run_cpp_loader_check(repacked_dir)


@pytest.mark.parametrize(
    ("preset", "method", "interleave_gate_up", "shard_gb"),
    [
        ("mini-olmoe", "rtn_sym", False, None),
        ("mini-olmoe", "awq_local", True, None),
        ("mini-qwen3-moe", "rtn_asym", False, 0.005),  # exercises sharded safetensors + index.json
        ("mini-qwen3-moe", "awq_local", True, None),
    ],
)
def test_local_streaming_quantizer_and_cpp_loader_roundtrip(
    tmp_path: Path, preset: str, method: str, interleave_gate_up: bool, shard_gb: float | None
) -> None:
    fp16_dir = tmp_path / f"{preset}_fp16"
    generate_mini_moe_fixture(preset, fp16_dir, seed=77, seq_len=8)
    fp16_size = (fp16_dir / "model.safetensors").stat().st_size

    out_dir = tmp_path / f"{preset}_{method}_inter{int(interleave_gate_up)}"
    res = quantize_checkpoint_dir(
        fp16_dir,
        out_dir,
        method=method,
        interleave_gate_up=interleave_gate_up,
        calib_seq_len=16,
        calib_batch_size=2,
        device="cuda",
        max_shard_size_gb=shard_gb,
    )

    assert res["manifest"]["format"] == "baryte_w4a16_v1"
    assert res["manifest"]["interleaved_gate_up"] is interleave_gate_up
    assert res["total_bytes"] < fp16_size * 0.55  # substantial compression vs FP16
    assert res["peak_vram_mib"] < 1024.0  # well below 6 GB local VRAM budget
    if shard_gb is not None:
        assert len(res["shards"]) >= 2
        assert (out_dir / "model.safetensors.index.json").is_file()

    # Check cosine similarity of dequantized o_proj vs original FP16 weights
    fp16_tensors = load_file(str(fp16_dir / "model.safetensors"))
    if (out_dir / "model.safetensors").is_file():
        q_tensors = load_file(str(out_dir / "model.safetensors"))
    else:
        q_tensors = {}
        for sf in res["shards"]:
            q_tensors.update(load_file(str(out_dir / sf)))

    orig_o = fp16_tensors["model.layers.0.self_attn.o_proj.weight"]
    qz = q_tensors.get("model.layers.0.self_attn.o_proj.qzeros")
    deq_o = baryte_ops.w4a16_dequant_f16(
        q_tensors["model.layers.0.self_attn.o_proj.qweight"].cuda(),
        q_tensors["model.layers.0.self_attn.o_proj.scales"].cuda(),
        None if qz is None else qz.cuda(),
        orig_o.shape[0],
        orig_o.shape[1],
    ).cpu()
    cos_sim = torch.nn.functional.cosine_similarity(
        orig_o.float().flatten(), deq_o.float().flatten(), dim=0
    ).item()
    assert cos_sim > 0.99

    # Cross-language C++ loader verification on Python-quantized checkpoint (single & sharded!)
    _run_cpp_loader_check(out_dir)


def test_awq_channel_scale_search_reduces_outlier_mse() -> None:
    """Verifies AWQ activation-aware scaling improves MSE over plain RTN under salient channels."""
    gen = torch.Generator(device="cpu").manual_seed(123)
    n, k = 128, 256
    w = (0.05 * torch.randn((n, k), generator=gen)).to(torch.float16).cuda()
    x = torch.randn((64, k), generator=gen, dtype=torch.float32).cuda()
    # Inject strong activation outliers on 4 channels (classic LLM outlier geometry)
    x[:, [3, 41, 130, 211]] *= 25.0

    ref_y = x @ w.float().T
    q_rtn, s_rtn, z_rtn = quantize_rtn_asymmetric(w)
    w_rtn = dequant_raw_w4a16(q_rtn, s_rtn, z_rtn).float()
    rtn_mse = (ref_y - (x @ w_rtn.T)).pow(2).mean().item()

    scales = search_awq_channel_scales([w], x, symmetric=False)
    q_awq, s_awq, z_awq = quantize_rtn_asymmetric((w.float() * scales.unsqueeze(0)).to(torch.float16))
    w_awq = dequant_raw_w4a16(q_awq, s_awq, z_awq).float()
    awq_mse = (ref_y - ((x / scales.unsqueeze(0)) @ w_awq.T)).pow(2).mean().item()

    assert awq_mse < rtn_mse
