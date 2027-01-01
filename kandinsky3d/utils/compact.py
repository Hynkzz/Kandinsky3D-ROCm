"""Keep large weight matrices as int8 with one scale per row: half the memory of fp16 or bf16.

The matrices are widened again just before each layer runs, so the computation keeps its type and
nothing has to be calibrated. One scale per row stays closer to the original weights than fp8 does:
about 1% against 3% mean error on both Kandinsky3D models.
"""
import torch
import torch.nn.functional as F


def _forward(self, x):
    dtype = x.dtype
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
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
