"""python tests/compact_check.py : int8 weight storage and layers that run in pieces (CPU, no weights)."""
from unittest import mock

import torch

from kandinsky3d.nn.layers.common import Linear
from kandinsky3d.utils import torch_utils
from kandinsky3d.utils.compact import compact_linears


def test_compact_linears():
    torch.manual_seed(0)
    for layer in (torch.nn.Linear(300, 400), Linear(300, 400, bias=True)):
        layer.weight.data[7] = 0                    # an empty row has no scale
        layer.weight.data[9] *= 1e-4                # a faint row keeps its own
        model, x = torch.nn.Sequential(layer, torch.nn.Linear(4, 4)), torch.randn(50, 300)
        small, want = model[1].weight, layer(x).detach()
        before = sum(p.nbytes for p in layer.parameters())
        compact_linears(model)
        assert layer.weight.dtype == torch.int8 and model[1].weight is small
        assert sum(t.nbytes for t in (*layer.parameters(), *layer.buffers())) < 0.27 * before
        got = layer(x)
        assert torch.equal(got[:, 7], want[:, 7])
        error = (got - want).norm(dim=0) / (want - layer.bias).norm(dim=0).clamp_min(1e-9)
        assert error[torch.arange(400) != 7].max() < 0.02
        weight = layer.weight
        compact_linears(model)                      # a second call changes nothing
        assert layer.weight is weight


def test_bfloat16_through_float16():
    """Cards with slow bfloat16 get the same answer, also for values far outside the range of float16."""
    torch.manual_seed(0)
    layer = torch.nn.Linear(300, 400, dtype=torch.bfloat16)
    x = torch.randn(2, 50, 300) * torch.logspace(-6, 7, 50)[:, None]
    x[0, 3], x[:, :, 5] = 0, x[:, :, 5] * 1000      # an empty row, and one channel that dominates
    x = x.to(torch.bfloat16)
    compact_linears(layer)
    weight = layer.weight.double() * layer.weight_scale.double()
    want = x.double() @ weight.T + layer.bias.double()
    size = x.double().abs() @ weight.abs().T + layer.bias.double().abs()   # rounding errors grow with the summands
    errors = {}
    for choice in ("native", "float16"):
        with mock.patch.dict("os.environ", KANDINSKY3D_ROCM_BF16=choice), torch.no_grad():
            got = layer(x)
        assert got.dtype == torch.bfloat16 and got.isfinite().all()
        errors[choice] = ((got.double() - want).abs() / size).max().item()
    print("bfloat16 product, largest relative error:", {name: f"{error:.2g}" for name, error in errors.items()})
    assert errors["float16"] <= max(errors["native"], 2**-9)


class Card(torch.Tensor):
    is_cuda = True   # by_rows asks for free memory only for tensors on the card


def test_by_rows():
    x, calls = torch.randn(2, 1000, 6), []

    def double(part):
        calls.append(part.shape[-2])
        return torch.cat([part, part], -1).as_subclass(torch.Tensor)

    for room, pieces in ((10 * x.nbytes, 1), (5 * x.nbytes, None), (0, None)):
        calls.clear()
        with mock.patch.object(torch_utils, "cuda_workspace", return_value=room):
            out = torch_utils.by_rows(double, x.as_subclass(Card), 10)
        assert torch.equal(out.as_subclass(torch.Tensor), torch.cat([x, x], -1))
        assert sum(calls) == 1000 and (len(calls) == 1 if pieces else 1 < len(calls) <= 67), calls


if __name__ == "__main__":
    test_compact_linears()
    test_by_rows()
    test_bfloat16_through_float16()
    print("ALL OK")
