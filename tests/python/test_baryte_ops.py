"""Tests for the thin torch.library CUDA bindings in `baryte_ops`."""

from __future__ import annotations

import pytest
import torch

import baryte_ops

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required for baryte_ops tests"
)


def test_library_loaded() -> None:
    lib_path = baryte_ops.library_path()
    assert lib_path.is_file()
    assert hasattr(torch.ops.baryte, "vector_add")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape", [(100003,), (7, 19, 33), (0,)])
def test_vector_add_parity(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    gen = torch.Generator(device="cuda").manual_seed(1234)
    a = torch.randn(shape, device="cuda", dtype=dtype, generator=gen)
    b = torch.randn(shape, device="cuda", dtype=dtype, generator=gen)

    out_wrapper = baryte_ops.vector_add(a, b)
    out_op = torch.ops.baryte.vector_add(a, b)
    ref = a + b

    assert out_wrapper.shape == shape
    assert out_wrapper.dtype == dtype
    assert torch.equal(out_wrapper, out_op)
    torch.testing.assert_close(out_wrapper, ref, atol=1e-5, rtol=1e-5)


def test_vector_add_non_contiguous() -> None:
    a = torch.arange(24, device="cuda", dtype=torch.float32).reshape(4, 6).t()
    b = torch.arange(24, device="cuda", dtype=torch.float32).reshape(4, 6).t() * 2.0
    assert not a.is_contiguous()

    out = baryte_ops.vector_add(a, b)
    assert out.is_contiguous()
    torch.testing.assert_close(out, a + b, atol=1e-6, rtol=1e-6)


def test_vector_add_opcheck_and_fake_tensor() -> None:
    a = torch.randn(128, device="cuda", dtype=torch.float16)
    b = torch.randn(128, device="cuda", dtype=torch.float16)
    torch.library.opcheck(torch.ops.baryte.vector_add, (a, b))


def test_vector_add_validation_errors() -> None:
    a_cpu = torch.randn(16, dtype=torch.float32)
    b_cpu = torch.randn(16, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="CUDA"):
        baryte_ops.vector_add(a_cpu, b_cpu)

    a_f32 = torch.randn(16, device="cuda", dtype=torch.float32)
    b_f16 = torch.randn(16, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="dtypes"):
        baryte_ops.vector_add(a_f32, b_f16)

    b_bad_shape = torch.randn(32, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="shapes"):
        baryte_ops.vector_add(a_f32, b_bad_shape)
