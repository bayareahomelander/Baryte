"""Scale-aware numerical parity, edge-case, and opcheck tests for D2.2 W4A16 GEMV."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import baryte_ops
from eval.parity import assert_w4a16_parity

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for W4A16 GEMV tests"
)


def _make_packed_w4a16(
    out_features: int,
    in_features: int,
    *,
    has_zero_point: bool,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Generates random canonical packed W4A16 weights and their exact dequantized FP16 matrix."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    num_groups = (in_features + 127) // 128
    q_nk = torch.randint(0, 16, (out_features, in_features), generator=gen, dtype=torch.uint8).cuda()
    scales_ng = (
        (torch.rand((out_features, num_groups), generator=gen, dtype=torch.float32) * 0.24 + 0.01)
        * torch.where(
            torch.randint(0, 2, (out_features, num_groups), generator=gen) == 0,
            torch.tensor(-1.0),
            torch.tensor(1.0),
        )
    ).to(dtype=torch.float16, device="cuda")
    zeros_ng = (
        torch.randint(0, 16, (out_features, num_groups), generator=gen, dtype=torch.uint8).cuda()
        if has_zero_point
        else None
    )

    qweight, scales, qzeros = baryte_ops.w4a16_pack(q_nk, scales_ng, zeros_ng, group_size=128)
    w_dequant = baryte_ops.w4a16_dequant_f16(
        qweight, scales, qzeros, out_features, in_features, group_size=128
    )
    return qweight, scales, qzeros, w_dequant


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize(
    ("out_features", "in_features"),
    [
        (768, 2048),   # Qwen3 expert gate/up (num_n_tiles=12 -> kGids=1, kWarps=4)
        (1024, 2048),  # OLMoE expert gate/up (num_n_tiles=16 -> kGids=1, kWarps=4)
        (2048, 768),   # Qwen3 expert down    (num_n_tiles=32, num_groups=6 -> kGids=2, kWarps=2)
        (2048, 2048),  # OLMoE o_proj         (num_n_tiles=32, num_groups=16 -> kGids=2, kWarps=4)
        (2048, 4096),  # Qwen3 o_proj         (num_n_tiles=32, num_groups=32 -> kGids=2, kWarps=4)
        (5120, 2048),  # Qwen3 fused qkv_proj (num_n_tiles=80 -> kGids=8, kWarps=4)
        (6144, 2048),  # OLMoE fused qkv_proj (num_n_tiles=96 -> kGids=8, kWarps=4)
    ],
)
@pytest.mark.parametrize("has_zero_point", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_w4a16_gemv_llm_shapes_parity(
    m: int,
    out_features: int,
    in_features: int,
    has_zero_point: bool,
    with_bias: bool,
) -> None:
    seed = 1000 + m * 31 + out_features + in_features + int(has_zero_point) * 7 + int(with_bias) * 13
    qweight, scales, qzeros, w_dequant = _make_packed_w4a16(
        out_features, in_features, has_zero_point=has_zero_point, seed=seed
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    x = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.5).to(
        dtype=torch.float16, device="cuda"
    )
    bias = (
        (torch.randn((out_features,), generator=gen, dtype=torch.float32) * 0.25).to(
            dtype=torch.float16, device="cuda"
        )
        if with_bias
        else None
    )

    out = baryte_ops.w4a16_gemv(x, qweight, scales, qzeros, bias)
    ref_fp32 = F.linear(
        x.float(), w_dequant.float(), bias.float() if bias is not None else None
    ).to(torch.float16)
    ref_cublas = baryte_ops.linear_fp16(x, w_dequant, bias)

    assert out.shape == (m, out_features)
    assert out.dtype == torch.float16
    assert_w4a16_parity(
        out,
        ref_fp32,
        label=f"w4a16_gemv_fp32ref_M{m}_N{out_features}_K{in_features}_zp{int(has_zero_point)}_b{int(with_bias)}",
    )
    assert_w4a16_parity(
        out,
        ref_cublas,
        label=f"w4a16_gemv_cublas_M{m}_N{out_features}_K{in_features}_zp{int(has_zero_point)}_b{int(with_bias)}",
    )


@pytest.mark.parametrize("m", [1, 2, 5, 8])
@pytest.mark.parametrize(
    ("out_features", "in_features"),
    [
        (17, 130),
        (65, 131),  # odd N and odd K (tests unaligned row stride for M > 1)
        (73, 255),
        (128, 192),  # K % 16 == 0, K % 128 != 0
        (31, 129),
        (64, 128),  # minimal aligned tile
    ],
)
@pytest.mark.parametrize("has_zero_point", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_w4a16_gemv_odd_and_padded_shapes_parity(
    m: int,
    out_features: int,
    in_features: int,
    has_zero_point: bool,
    with_bias: bool,
) -> None:
    seed = 5000 + m * 17 + out_features * 3 + in_features + int(has_zero_point) * 11
    qweight, scales, qzeros, w_dequant = _make_packed_w4a16(
        out_features, in_features, has_zero_point=has_zero_point, seed=seed
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    x = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.5).to(
        dtype=torch.float16, device="cuda"
    )
    bias = (
        (torch.randn((out_features,), generator=gen, dtype=torch.float32) * 0.25).to(
            dtype=torch.float16, device="cuda"
        )
        if with_bias
        else None
    )

    out = baryte_ops.w4a16_gemv(
        x, qweight, scales, qzeros, bias, out_features=out_features, group_size=128
    )
    ref = F.linear(
        x.float(), w_dequant.float(), bias.float() if bias is not None else None
    ).to(torch.float16)

    assert out.shape == (m, out_features)
    assert_w4a16_parity(
        out,
        ref,
        label=f"w4a16_gemv_odd_M{m}_N{out_features}_K{in_features}_zp{int(has_zero_point)}",
    )


def test_w4a16_gemv_ranks_empty_noncontiguous_and_multichunk() -> None:
    out_features, in_features = 192, 256
    qweight, scales, qzeros, w_dequant = _make_packed_w4a16(
        out_features, in_features, has_zero_point=True, seed=9101
    )
    bias = torch.randn((out_features,), dtype=torch.float16, device="cuda") * 0.2

    # 1D input [K] -> [N]
    x_1d = torch.randn((in_features,), dtype=torch.float16, device="cuda") * 0.5
    out_1d = baryte_ops.w4a16_gemv(x_1d, qweight, scales, qzeros, bias)
    ref_1d = F.linear(x_1d.float(), w_dequant.float(), bias.float()).to(torch.float16)
    assert out_1d.shape == (out_features,)
    assert_w4a16_parity(out_1d, ref_1d, label="w4a16_gemv_1d")

    # 3D input [2, 3, K] -> [2, 3, N]
    x_3d = torch.randn((2, 3, in_features), dtype=torch.float16, device="cuda") * 0.5
    out_3d = baryte_ops.w4a16_gemv(x_3d, qweight, scales, qzeros, bias)
    ref_3d = F.linear(x_3d.float(), w_dequant.float(), bias.float()).to(torch.float16)
    assert out_3d.shape == (2, 3, out_features)
    assert_w4a16_parity(out_3d, ref_3d, label="w4a16_gemv_3d")

    # Empty batch [0, K] -> [0, N]
    x_empty = torch.empty((0, in_features), dtype=torch.float16, device="cuda")
    out_empty = baryte_ops.w4a16_gemv(x_empty, qweight, scales, qzeros, bias)
    assert out_empty.shape == (0, out_features)
    assert out_empty.dtype == torch.float16

    # Non-contiguous strided slice
    x_wide = torch.randn((4, in_features * 2), dtype=torch.float16, device="cuda") * 0.5
    x_nc = x_wide[:, ::2]
    assert not x_nc.is_contiguous()
    out_nc = baryte_ops.w4a16_gemv(x_nc, qweight, scales, qzeros, bias)
    ref_nc = F.linear(x_nc.float(), w_dequant.float(), bias.float()).to(torch.float16)
    assert_w4a16_parity(out_nc, ref_nc, label="w4a16_gemv_noncontiguous")

    # Multi-chunk M = 11 (8 + 3)
    x_11 = torch.randn((11, in_features), dtype=torch.float16, device="cuda") * 0.5
    out_11 = baryte_ops.w4a16_gemv(x_11, qweight, scales, qzeros, bias)
    ref_11 = F.linear(x_11.float(), w_dequant.float(), bias.float()).to(torch.float16)
    assert_w4a16_parity(out_11, ref_11, label="w4a16_gemv_M11")


def test_w4a16_gemv_determinism_and_nan_inf_propagation() -> None:
    out_features, in_features = 512, 512
    qweight, scales, qzeros, _ = _make_packed_w4a16(
        out_features, in_features, has_zero_point=True, seed=9202
    )
    x = torch.randn((4, in_features), dtype=torch.float16, device="cuda") * 0.5

    y1 = baryte_ops.w4a16_gemv(x, qweight, scales, qzeros)
    y2 = baryte_ops.w4a16_gemv(x, qweight, scales, qzeros)
    assert torch.equal(y1, y2), "Same-batch W4A16 GEMV must be bitwise deterministic"

    x_bad = x.clone()
    x_bad[1, 13] = float("nan")
    x_bad[2, 200] = float("inf")
    y_bad = baryte_ops.w4a16_gemv(x_bad, qweight, scales, qzeros)
    assert torch.equal(y_bad[0], y1[0])
    assert torch.isnan(y_bad[1]).all()
    assert not torch.isfinite(y_bad[2]).all()
    assert torch.equal(y_bad[3], y1[3])


def test_w4a16_gemv_opcheck_and_validation() -> None:
    # 1. Symmetric aligned (default out_features=-1)
    qw_s, sc_s, _, _ = _make_packed_w4a16(128, 256, has_zero_point=False, seed=9301)
    x_s = torch.randn((3, 256), dtype=torch.float16, device="cuda") * 0.5
    torch.library.opcheck(
        torch.ops.baryte.w4a16_gemv,
        (x_s, qw_s, sc_s, None, None, -1, 128),
    )

    # 2. Asymmetric unaligned with explicit out_features + bias
    qw_a, sc_a, qz_a, _ = _make_packed_w4a16(73, 130, has_zero_point=True, seed=9302)
    x_a = torch.randn((4, 130), dtype=torch.float16, device="cuda") * 0.5
    bias_a = torch.randn((73,), dtype=torch.float16, device="cuda") * 0.2
    torch.library.opcheck(
        torch.ops.baryte.w4a16_gemv,
        (x_a, qw_a, sc_a, qz_a, bias_a, 73, 128),
    )

    # 3. Reject invalid group_size, shape mismatches, and wrong dtypes loudly.
    with pytest.raises(RuntimeError, match="group_size"):
        baryte_ops.w4a16_gemv(x_s, qw_s, sc_s, group_size=64)
    with pytest.raises(RuntimeError, match="qweight shape"):
        baryte_ops.w4a16_gemv(torch.randn((1, 512), dtype=torch.float16, device="cuda"), qw_s, sc_s)
    with pytest.raises(RuntimeError, match="bias"):
        baryte_ops.w4a16_gemv(
            x_s, qw_s, sc_s, bias=torch.randn((64,), dtype=torch.float16, device="cuda")
        )
    with pytest.raises(RuntimeError, match="float16"):
        baryte_ops.w4a16_gemv(x_s.float(), qw_s, sc_s)
