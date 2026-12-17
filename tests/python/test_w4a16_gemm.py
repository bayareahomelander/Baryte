"""Scale-aware numerical parity, Split-K, dispatcher, and opcheck tests for D2.3 W4A16 GEMM."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import baryte_ops
from eval.parity import assert_w4a16_parity

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for W4A16 GEMM tests"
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


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 32, 64, 128, 512])
@pytest.mark.parametrize(
    ("out_features", "in_features"),
    [
        (768, 2048),   # Qwen3 expert gate/up (SM-starved -> Split-K)
        (1024, 2048),  # OLMoE expert gate/up (SM-starved -> Split-K)
        (2048, 768),   # Qwen3 expert down
        (2048, 2048),  # OLMoE o_proj
        (2048, 4096),  # Qwen3 o_proj (wave-quantized deep K -> Split-K at M<=32)
        (5120, 2048),  # Qwen3 fused qkv_proj
        (6144, 2048),  # OLMoE fused qkv_proj (all Marlin tiles M=1..512)
    ],
)
@pytest.mark.parametrize("has_zero_point", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_w4a16_gemm_and_linear_llm_shapes_parity(
    m: int,
    out_features: int,
    in_features: int,
    has_zero_point: bool,
    with_bias: bool,
) -> None:
    seed = 2000 + m * 37 + out_features + in_features + int(has_zero_point) * 7 + int(with_bias) * 13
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

    out_gemm = baryte_ops.w4a16_gemm(x, qweight, scales, qzeros, bias)
    out_linear = baryte_ops.w4a16_linear(x, qweight, scales, qzeros, bias)
    ref_fp32 = F.linear(
        x.float(), w_dequant.float(), bias.float() if bias is not None else None
    ).to(torch.float16)
    ref_cublas = baryte_ops.linear_fp16(x, w_dequant, bias)

    assert out_gemm.shape == (m, out_features)
    assert out_gemm.dtype == torch.float16
    assert out_linear.shape == (m, out_features)
    assert out_linear.dtype == torch.float16

    tag = f"M{m}_N{out_features}_K{in_features}_zp{int(has_zero_point)}_b{int(with_bias)}"
    assert_w4a16_parity(out_gemm, ref_fp32, label=f"w4a16_gemm_fp32ref_{tag}")
    assert_w4a16_parity(out_gemm, ref_cublas, label=f"w4a16_gemm_cublas_{tag}")
    assert_w4a16_parity(out_linear, ref_fp32, label=f"w4a16_linear_fp32ref_{tag}")
    assert_w4a16_parity(out_linear, ref_cublas, label=f"w4a16_linear_cublas_{tag}")


@pytest.mark.parametrize("m", [1, 7, 16, 33, 65, 129])
@pytest.mark.parametrize(
    ("out_features", "in_features"),
    [
        (17, 130),
        (65, 131),   # odd N and odd K (unaligned A + scalar Split-K reduce)
        (73, 255),
        (192, 512),  # odd num_n_tiles=3 (tests BN=128 tail masking)
        (128, 192),  # K % 16 == 0, K % 128 != 0
        (31, 129),
        (64, 128),   # minimal aligned tile
    ],
)
@pytest.mark.parametrize("has_zero_point", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_w4a16_gemm_odd_and_padded_shapes_parity(
    m: int,
    out_features: int,
    in_features: int,
    has_zero_point: bool,
    with_bias: bool,
) -> None:
    seed = 7000 + m * 19 + out_features * 3 + in_features + int(has_zero_point) * 11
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

    out_gemm = baryte_ops.w4a16_gemm(
        x, qweight, scales, qzeros, bias, out_features=out_features, group_size=128
    )
    out_lin = baryte_ops.w4a16_linear(
        x, qweight, scales, qzeros, bias, out_features=out_features, group_size=128
    )
    ref = F.linear(
        x.float(), w_dequant.float(), bias.float() if bias is not None else None
    ).to(torch.float16)

    assert out_gemm.shape == (m, out_features)
    assert out_lin.shape == (m, out_features)
    assert_w4a16_parity(
        out_gemm,
        ref,
        label=f"w4a16_gemm_odd_M{m}_N{out_features}_K{in_features}_zp{int(has_zero_point)}",
    )
    assert_w4a16_parity(
        out_lin,
        ref,
        label=f"w4a16_linear_odd_M{m}_N{out_features}_K{in_features}_zp{int(has_zero_point)}",
    )


@pytest.mark.parametrize("split_k", [1, 2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("has_zero_point", [False, True])
def test_w4a16_gemm_explicit_split_k_parity(split_k: int, has_zero_point: bool) -> None:
    # 7 groups (896) tests non-divisible split_k partitions across all reduce paths.
    for m, out_features, in_features in [(16, 256, 896), (25, 65, 640), (64, 192, 1024)]:
        seed = 8100 + split_k * 23 + m + out_features + int(has_zero_point)
        qweight, scales, qzeros, w_dequant = _make_packed_w4a16(
            out_features, in_features, has_zero_point=has_zero_point, seed=seed
        )
        gen = torch.Generator(device="cpu").manual_seed(seed + 1)
        x = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.5).to(
            dtype=torch.float16, device="cuda"
        )
        bias = (torch.randn((out_features,), generator=gen, dtype=torch.float32) * 0.2).to(
            dtype=torch.float16, device="cuda"
        )
        out = baryte_ops.w4a16_gemm(
            x,
            qweight,
            scales,
            qzeros,
            bias,
            out_features=out_features,
            group_size=128,
            split_k=split_k,
        )
        ref = F.linear(x.float(), w_dequant.float(), bias.float()).to(torch.float16)
        assert_w4a16_parity(
            out, ref, label=f"w4a16_gemm_sk{split_k}_M{m}_N{out_features}_K{in_features}"
        )


def test_w4a16_gemm_ranks_empty_and_noncontiguous() -> None:
    out_features, in_features = 192, 512
    qweight, scales, qzeros, w_dequant = _make_packed_w4a16(
        out_features, in_features, has_zero_point=True, seed=9401
    )
    bias = torch.randn((out_features,), dtype=torch.float16, device="cuda") * 0.2

    # 1D input [K] -> [N]
    x_1d = torch.randn((in_features,), dtype=torch.float16, device="cuda") * 0.5
    out_1d = baryte_ops.w4a16_gemm(x_1d, qweight, scales, qzeros, bias)
    ref_1d = F.linear(x_1d.float(), w_dequant.float(), bias.float()).to(torch.float16)
    assert out_1d.shape == (out_features,)
    assert_w4a16_parity(out_1d, ref_1d, label="w4a16_gemm_1d")

    # 3D input [4, 5, K] -> [4, 5, N] (M=20)
    x_3d = torch.randn((4, 5, in_features), dtype=torch.float16, device="cuda") * 0.5
    out_3d = baryte_ops.w4a16_gemm(x_3d, qweight, scales, qzeros, bias)
    out_3d_lin = baryte_ops.w4a16_linear(x_3d, qweight, scales, qzeros, bias)
    ref_3d = F.linear(x_3d.float(), w_dequant.float(), bias.float()).to(torch.float16)
    assert out_3d.shape == (4, 5, out_features)
    assert_w4a16_parity(out_3d, ref_3d, label="w4a16_gemm_3d")
    assert_w4a16_parity(out_3d_lin, ref_3d, label="w4a16_linear_3d")

    # Empty batch [0, K] -> [0, N]
    x_empty = torch.empty((0, in_features), dtype=torch.float16, device="cuda")
    out_empty = baryte_ops.w4a16_gemm(x_empty, qweight, scales, qzeros, bias)
    out_empty_lin = baryte_ops.w4a16_linear(x_empty, qweight, scales, qzeros, bias)
    assert out_empty.shape == (0, out_features) and out_empty.dtype == torch.float16
    assert out_empty_lin.shape == (0, out_features) and out_empty_lin.dtype == torch.float16

    # Non-contiguous strided slice
    x_wide = torch.randn((16, in_features * 2), dtype=torch.float16, device="cuda") * 0.5
    x_nc = x_wide[:, ::2]
    assert not x_nc.is_contiguous()
    out_nc = baryte_ops.w4a16_gemm(x_nc, qweight, scales, qzeros, bias)
    ref_nc = F.linear(x_nc.float(), w_dequant.float(), bias.float()).to(torch.float16)
    assert_w4a16_parity(out_nc, ref_nc, label="w4a16_gemm_noncontiguous")


def test_w4a16_gemm_determinism_and_nan_inf_propagation() -> None:
    out_features, in_features = 512, 1024
    qweight, scales, qzeros, _ = _make_packed_w4a16(
        out_features, in_features, has_zero_point=True, seed=9502
    )
    x = torch.randn((24, in_features), dtype=torch.float16, device="cuda") * 0.5

    for sk in (1, 4):
        y1 = baryte_ops.w4a16_gemm(x, qweight, scales, qzeros, split_k=sk)
        y2 = baryte_ops.w4a16_gemm(x, qweight, scales, qzeros, split_k=sk)
        assert torch.equal(y1, y2), f"Same-batch W4A16 GEMM (split_k={sk}) must be deterministic"

        x_bad = x.clone()
        x_bad[3, 13] = float("nan")
        x_bad[17, 600] = float("inf")
        y_bad = baryte_ops.w4a16_gemm(x_bad, qweight, scales, qzeros, split_k=sk)
        assert torch.equal(y_bad[0], y1[0])
        assert torch.isnan(y_bad[3]).all()
        assert not torch.isfinite(y_bad[17]).all()
        assert torch.equal(y_bad[23], y1[23])


def test_w4a16_gemm_and_linear_opcheck_and_validation() -> None:
    # 1. Symmetric aligned GEMM + linear (both GEMV and GEMM dispatcher branches)
    qw_s, sc_s, _, _ = _make_packed_w4a16(256, 512, has_zero_point=False, seed=9601)
    x_small = torch.randn((2, 512), dtype=torch.float16, device="cuda") * 0.5
    x_med = torch.randn((16, 512), dtype=torch.float16, device="cuda") * 0.5
    torch.library.opcheck(
        torch.ops.baryte.w4a16_gemm,
        (x_med, qw_s, sc_s, None, None, -1, 128, 0),
    )
    torch.library.opcheck(
        torch.ops.baryte.w4a16_gemm,
        (x_med, qw_s, sc_s, None, None, -1, 128, 3),
    )
    torch.library.opcheck(
        torch.ops.baryte.w4a16_linear,
        (x_small, qw_s, sc_s, None, None, -1, 128),
    )
    torch.library.opcheck(
        torch.ops.baryte.w4a16_linear,
        (x_med, qw_s, sc_s, None, None, -1, 128),
    )

    # 2. Asymmetric unaligned with explicit out_features + bias + explicit Split-K
    qw_a, sc_a, qz_a, _ = _make_packed_w4a16(73, 258, has_zero_point=True, seed=9602)
    x_a = torch.randn((19, 258), dtype=torch.float16, device="cuda") * 0.5
    bias_a = torch.randn((73,), dtype=torch.float16, device="cuda") * 0.2
    torch.library.opcheck(
        torch.ops.baryte.w4a16_gemm,
        (x_a, qw_a, sc_a, qz_a, bias_a, 73, 128, 2),
    )
    torch.library.opcheck(
        torch.ops.baryte.w4a16_linear,
        (x_a, qw_a, sc_a, qz_a, bias_a, 73, 128),
    )

    # 3. Loud rejections for invalid args
    with pytest.raises(RuntimeError, match="group_size"):
        baryte_ops.w4a16_gemm(x_med, qw_s, sc_s, group_size=64)
    with pytest.raises(RuntimeError, match="split_k"):
        baryte_ops.w4a16_gemm(x_med, qw_s, sc_s, split_k=-1)
    with pytest.raises(RuntimeError, match="qweight shape"):
        baryte_ops.w4a16_linear(
            torch.randn((16, 1024), dtype=torch.float16, device="cuda"), qw_s, sc_s
        )
    with pytest.raises(RuntimeError, match="bias"):
        baryte_ops.w4a16_linear(
            x_med, qw_s, sc_s, bias=torch.randn((64,), dtype=torch.float16, device="cuda")
        )
    with pytest.raises(RuntimeError, match="float16"):
        baryte_ops.w4a16_gemm(x_med.float(), qw_s, sc_s)
