"""The FP16 output projection against PyTorch in FP32."""

import math

import pytest
import torch

import baryte_ops
from eval.parity import assert_fp16_parity

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def rand(shape, scale, seed):
    gen = torch.Generator("cuda").manual_seed(seed)
    return (scale * torch.randn(shape, generator=gen, device="cuda")).half()


def reference(x, weight, rows=8192):
    """FP32 in blocks of vocabulary, as the FP32 weight of a large one would not fit next to the rest."""
    x = x.float()
    return torch.cat([(x @ part.float().T).half() for part in weight.split(rows)], dim=1)


@pytest.fixture(scope="module", params=[50304, 151936], ids=["olmoe", "qwen3"])
def projection(request):
    weight = rand((request.param, 2048), 0.05, request.param)
    x = rand((128, 2048), 2.0, 1)
    yield x, weight, reference(x, weight)


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16, 32, 64, 128])
def test_matches_pytorch(projection, rows):
    x, weight, want = projection
    out = baryte_ops.output_projection(x[:rows], weight)
    report = assert_fp16_parity(out, want[:rows], max_token_rel_rmse=5e-4, label=f"{rows} rows")
    print(f"rel_rmse {report.max_token_rel_rmse:.2e} max_abs {report.max_abs_err:.2e}")


def test_rows_do_not_depend_on_the_batch(projection):
    x, weight, _ = projection
    want = baryte_ops.output_projection(x, weight)
    for rows in (1, 3, 16, 17, 33, 48, 49, 65, 81, 97, 113):
        first = (7 * rows) % (129 - rows)
        out = baryte_ops.output_projection(x[first:first + rows].clone(), weight)
        assert torch.equal(out, want[first:first + rows]), rows


@pytest.mark.parametrize("vocab,hidden", [(1, 256), (7, 512), (129, 256), (1000, 768), (5003, 2048), (40000, 256)])
def test_other_shapes(vocab, hidden):
    weight = rand((vocab, hidden), 0.3, vocab)
    for rows in (1, 5, 20, 50, 70, 90, 100, 128, 129, 300):
        x = rand((rows, hidden), 1.0, rows)
        out = baryte_ops.output_projection(x, weight)
        assert out.shape == (rows, vocab)
        assert_fp16_parity(out, reference(x, weight), label=f"{rows} x {vocab} x {hidden}")
    assert baryte_ops.output_projection(rand((0, hidden), 1.0, 1), weight).shape == (0, vocab)


def test_non_finite_rows_stay_alone():
    weight = rand((3000, 512), 0.1, 5)
    x = rand((40, 512), 1.0, 6)
    want = baryte_ops.output_projection(x, weight)
    x[3] = math.nan
    x[17, 511] = math.nan
    x[39, 0] = math.inf
    out = baryte_ops.output_projection(x, weight)
    bad = torch.zeros(40, dtype=torch.bool, device="cuda")
    bad[[3, 17, 39]] = True
    assert torch.equal(out[~bad], want[~bad])
    assert out[[3, 17]].isnan().all() and not out[39].isfinite().any()


def test_large_sums_do_not_overflow():
    # Partial sums of up to 2.5e5 leave the FP16 range, the results are back in it.
    x = torch.full((2, 2048), 16.0, device="cuda").half()
    weight = torch.full((100, 2048), 16.0, device="cuda").half()
    weight[:, 1024:] = -16.0
    weight[:, 0] = 24.0
    assert torch.equal(baryte_ops.output_projection(x, weight), torch.full((2, 100), 128.0, device="cuda").half())


def test_bad_arguments():
    x, weight = rand((2, 256), 1.0, 1), rand((64, 256), 1.0, 2)
    for bad_x, bad_weight in ((x[:, :128].clone(), weight[:, :128].clone()), (x, weight[:, :128].clone()),
                              (x.float(), weight), (x.cpu(), weight), (x[0], weight), (x, weight.T)):
        with pytest.raises((RuntimeError, NotImplementedError)):
            baryte_ops.output_projection(bad_x, bad_weight)


def test_opcheck():
    torch.library.opcheck(torch.ops.baryte.output_projection, (rand((3, 256), 1.0, 1), rand((70, 256), 1.0, 2)))
