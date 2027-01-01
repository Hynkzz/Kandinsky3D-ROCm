"""Keep large weight matrices as int8 with one scale per row: half the memory of fp16 or bf16.

The matrices are widened again just before each layer runs, so the computation keeps its type and
nothing has to be calibrated. One scale per row stays closer to the original weights than fp8 does:
about 1% against 3% mean error on both Kandinsky3D models.
"""
import os

import torch
import torch.nn.functional as F

from .torch_utils import by_rows


def slow_bfloat16(device) -> bool:
    """RX 5000 and 6000 multiply bfloat16 matrices about four times slower than float16."""
    choice = os.environ.get("KANDINSKY3D_ROCM_BF16", "auto")   # auto, native or float16
    if choice != "auto" or device.type != "cuda":
        return choice == "float16"
    return bool(torch.version.hip) and torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx10")


def _through_float16(self, x):
    """A bfloat16 product computed in float16: every row goes in divided by its largest value, so nothing overflows."""
    weight = self.weight.to(torch.float16).div_(128)   # exact, and at most 1

    def rows(x):
        x = x.float()
        largest = x.abs().amax(-1, keepdim=True).clamp_min_(1e-30)
        out = F.linear(x.div_(largest).to(torch.float16), weight).float()
        out.mul_(largest).mul_(self.weight_scale.T * 128)
        if self.bias is not None:
            out.add_(self.bias)
        return out.to(torch.bfloat16)

    # working memory in units of x: x and out in float32, out in float16 and bfloat16
    return by_rows(rows, x, 4 + 4 * self.weight.shape[0] / self.weight.shape[1])


def _forward(self, x):
    dtype = x.dtype
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
    if dtype == torch.bfloat16 and not torch.is_grad_enabled() and slow_bfloat16(x.device):
        with torch.autocast(x.device.type, enabled=False):
            return _through_float16(self, x.to(dtype))
    weight = self.weight.to(dtype).mul_(self.weight_scale.to(dtype))
    return F.linear(x.to(dtype), weight, None if self.bias is None else self.bias.to(dtype))


@torch.no_grad()
def compact_linears(module, min_size: int = 1 << 16):
    """Store the weight of every linear layer in ``module`` as int8. Inference only."""
    from kandinsky3d.nn.layers.common import Linear

    for layer in module.modules():
        if type(layer) not in (torch.nn.Linear, Linear) or layer.weight.numel() < min_size or "weight_scale" in layer._buffers:
            continue
        weight = layer.weight.data
        scale = weight.float().abs().amax(1, keepdim=True).div_(127)
        rows = torch.empty(weight.shape, dtype=torch.int8, device=weight.device)
        for start in range(0, len(weight), 1024):   # small pieces, so file backed weights need little extra memory
            part = slice(start, start + 1024)
            rows[part] = (weight[part].float() / scale[part].clamp_min(1e-30)).round_().to(torch.int8)
        layer.weight = torch.nn.Parameter(rows, requires_grad=False)
        layer.register_buffer("weight_scale", scale)
        layer.forward = _forward.__get__(layer)
    return module
