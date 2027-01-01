# Modified for AMD ROCm support in 2027, see README_ROCM.md
import functools
import gc
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F


def cuda_workspace(device):
    """Bytes available for new tensors, including cached blocks and a 5% safety margin."""
    free, total = torch.cuda.mem_get_info(device)
    capacity = min(free + torch.cuda.memory_reserved(device),
                   int(total * torch.cuda.get_per_process_memory_fraction(device)))
    return max(0, capacity * 19 // 20 - torch.cuda.memory_allocated(device))


def by_rows(function, x, expansion):
    """``function(x)`` for a function that treats every row (dim -2) on its own.

    Runs in pieces when working memory of ``expansion`` times ``x`` is not available.
    """
    rows = x.shape[-2]
    need = expansion * x.nbytes
    room = cuda_workspace(x.device) if x.is_cuda else need
    if need <= room or rows < 2:
        return function(x)
    step = min(max(rows // 64, int(rows * (room - x.nbytes) / (2 * need)), 1), rows)
    out = None
    for start in range(0, rows, step):
        part = function(x.narrow(-2, start, min(step, rows - start)))
        if out is None:
            out = part.new_empty(*part.shape[:-2], rows, part.shape[-1])
        out.narrow(-2, start, part.shape[-2]).copy_(part)
        del part
    return out


def flush(*, generation: int = 2) -> None:
    """Collect the requested GC generation and release unused CUDA cache blocks."""
    gc.collect(generation)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def upload_tensors(tensors: dict, device) -> dict:
    """Copy named host tensors to ``device`` and return them under the same names.

    ROCm registers the pages of every pageable source tensor with the driver and keeps them
    resident. Once the registered weights reach the driver's system memory limit, later calls
    fail, including kernel loads ("no kernel image is available"). Copying through two small
    pinned buffers leaves the weights file backed, so the kernel can drop them again.
    """
    if not torch.version.hip or torch.device(device).type != "cuda":
        return {name: tensor.to(device, non_blocking=True) for name, tensor in tensors.items()}
    size = 32 << 20
    staging = [torch.empty(size, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    pending = [None, None]
    slot, used, out = 0, 0, {}

    def rotate():
        nonlocal slot, used
        pending[slot] = torch.cuda.current_stream(device).record_event()
        slot, used = 1 - slot, 0
        if pending[slot] is not None:
            pending[slot].synchronize()

    for name, tensor in tensors.items():
        if tensor.device.type != "cpu" or tensor.is_pinned() or not tensor.numel():
            out[name] = tensor.to(device, non_blocking=True)
            continue
        source = tensor.detach().contiguous()
        target = torch.empty(source.shape, dtype=source.dtype, device=device)
        raw, dest = source.reshape(-1).view(torch.uint8), target.view(-1).view(torch.uint8)
        start = 0
        while start < len(raw):
            if used == size:
                rotate()
            count = min(size - used, len(raw) - start)
            part = staging[slot][used:used + count]
            part.copy_(raw[start:start + count])
            dest[start:start + count].copy_(part, non_blocking=True)
            start, used = start + count, used + count
        out[name] = target
    torch.cuda.current_stream(device).synchronize()
    return out


def _tensors(module) -> dict:
    return {**dict(module.named_parameters()), **dict(module.named_buffers())}


def module_size(module) -> int:
    """Bytes of all parameters and buffers."""
    return sum(tensor.nbytes for tensor in _tensors(module).values())


def blocks_to_stream(module, device, workspace: int) -> list:
    """Blocks of ``module`` that cannot stay on the card if ``workspace`` bytes have to remain free.

    Empty when the whole module fits, and for modules without a list of independent blocks.
    """
    room = cuda_workspace(device) - workspace
    if module_size(module) <= room:
        return []
    lists = [part for part in module.modules() if isinstance(part, torch.nn.ModuleList) and len(part)]
    if not lists:
        return []
    blocks = list(max(lists, key=module_size))
    if len({id(t) for block in blocks for t in _tensors(block).values()}) != sum(len(_tensors(b)) for b in blocks):
        return []  # blocks that share weights cannot come and go on their own
    sizes = [module_size(block) for block in blocks]
    # Outside the list everything stays, and one streamed block at a time needs a place.
    room -= module_size(module) - sum(sizes) + max(sizes)
    for index, size in enumerate(sizes):
        room -= size
        if room < 0:
            return blocks[index:]
    return []


@contextmanager
def stream_blocks(blocks, device):
    """Load each block just before it runs and free it right after. Inference only: changed buffers are dropped."""
    handles, loaded = [], {}

    def load(block, *_):
        tensors = _tensors(block)
        loaded[block] = [(tensor, tensor.data) for tensor in tensors.values()]
        for name, value in upload_tensors({name: tensor.data for name, tensor in tensors.items()}, device).items():
            tensors[name].data = value

    def free(block, *_):
        for tensor, host in loaded.pop(block, ()):
            tensor.data = host

    try:
        for block in blocks:
            handles.append(block.register_forward_pre_hook(load))
            handles.append(block.register_forward_hook(free, always_call=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
        for block in list(loaded):
            free(block)


def _conv_in_strips(conv, source, height: int, rows: int):
    """Apply ``conv`` to an image of which ``source(start, stop)`` returns some rows.

    Strips overlap by the kernel radius, so each output value is computed from the same inputs.
    """
    (ph, pw), out = conv.padding, None
    for start in range(0, height, rows):
        stop = min(start + rows, height)
        strip = source(max(0, start - ph), min(height, stop + ph))
        strip = F.pad(strip, (pw, pw, max(0, ph - start), max(0, stop + ph - height)))
        part = F.conv2d(strip.to(conv.weight.dtype), conv.weight, conv.bias)
        if out is None:
            out = part.new_empty((*part.shape[:-2], height, part.shape[-1]))
        out[..., start:stop, :] = part
        del strip, part
    return out


def _strip_rows(conv, channels: int, width: int, batch: int, limit: int) -> int:
    (kh, kw), size = conv.kernel_size, conv.weight.element_size()
    return max(16, limit // max(batch * channels * width * kh * kw * size, 1))


def _same_size(conv) -> bool:
    return (type(conv) is torch.nn.Conv2d and conv.stride == (1, 1) and conv.dilation == (1, 1)
            and conv.groups == 1 and conv.padding_mode == "zeros" and not isinstance(conv.padding, str)
            and conv.kernel_size == tuple(2 * p + 1 for p in conv.padding))


def limit_conv_workspace(module, limit: int = 1 << 29) -> None:
    """Run large unit-stride 2D convolutions of ``module`` in horizontal strips on ROCm.

    The ROCm convolution library unfolds the whole input for some sizes: one 3x3 layer of the
    1536x1024 texture decoder asks for 13.5 GB.
    """
    if not torch.version.hip:
        return

    def forward(self, x):
        rows = _strip_rows(self, x.shape[1], x.shape[-1], x.shape[0], limit)
        if rows >= x.shape[-2]:
            return self._conv_forward(x, self.weight, self.bias)
        return _conv_in_strips(self, lambda start, stop: x[..., start:stop, :], x.shape[-2], rows)

    for layer in module.modules():
        if _same_size(layer):
            layer.forward = forward.__get__(layer)


def limit_image_workspace(vae, limit: int = 1 << 28) -> None:
    """Let the widest blocks of a Diffusers image VAE run in strips when the card is short of memory.

    Unlike tiled decoding this leaves no seams: group normalization still uses the whole image.
    Blocks that fit keep their usual path.
    """
    from diffusers.models.resnet import ResnetBlock2D
    from diffusers.models.upsampling import Upsample2D

    def normalized(norm, x):
        """Rows of ``silu(norm(x))``, computed on demand."""
        batch, channels, height, width = x.shape
        groups, count = norm.num_groups, channels // norm.num_groups * height * width
        strips = [x[..., i:i + 64, :] for i in range(0, height, 64)]
        mean = sum(s.float().reshape(batch, groups, -1).sum(-1, keepdim=True).double() for s in strips) / count
        mean = mean.float()
        var = sum((s.float().reshape(batch, groups, -1) - mean).square_().sum(-1, keepdim=True).double() for s in strips)
        scale = (var / count + norm.eps).rsqrt().float()
        mean, scale = (t.expand(-1, -1, channels // groups).reshape(batch, channels, 1, 1) for t in (mean, scale))
        gain, shift = (t.float().view(1, -1, 1, 1) for t in (norm.weight, norm.bias))

        def rows(start, stop):
            return F.silu((x[..., start:stop, :].float() - mean).mul_(scale).mul_(gain).add_(shift), inplace=True)

        return rows

    def convolve(norm, conv, x):
        rows = _strip_rows(conv, x.shape[1], x.shape[-1], x.shape[0], limit)
        return _conv_in_strips(conv, normalized(norm, x), x.shape[-2], rows)

    def resnet(self, x, temb=None, *args, **kwargs):
        widest = max(self.out_channels / self.in_channels, 1)
        if temb is not None or not x.is_cuda or cuda_workspace(x.device) >= 7 * widest * x.nbytes:
            return type(self).forward(self, x, temb, *args, **kwargs)
        hidden = convolve(self.norm1, self.conv1, x)
        hidden = convolve(self.norm2, self.conv2, hidden)
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return hidden.add_(x).div_(self.output_scale_factor)

    def upsample(self, x, output_size=None, *args, **kwargs):
        if output_size is not None or not x.is_cuda or cuda_workspace(x.device) >= 16 * x.nbytes:
            return type(self).forward(self, x, output_size, *args, **kwargs)

        def rows(start, stop):   # nearest neighbour: output row i shows input row i // 2
            part = x[..., start // 2:(stop + 1) // 2, :].repeat_interleave(2, -1).repeat_interleave(2, -2)
            return part[..., start % 2:start % 2 + stop - start, :]

        return _conv_in_strips(self.conv, rows, 2 * x.shape[-2],
                               _strip_rows(self.conv, x.shape[1], 2 * x.shape[-1], x.shape[0], limit))

    for layer in vae.modules():
        if (type(layer) is ResnetBlock2D and layer.upsample is None and layer.downsample is None
                and layer.time_emb_proj is None and isinstance(layer.nonlinearity, torch.nn.SiLU)
                and _same_size(layer.conv1) and _same_size(layer.conv2)):
            layer.forward = resnet.__get__(layer)
        elif (type(layer) is Upsample2D and layer.use_conv and layer.interpolate and layer.norm is None
                and not layer.use_conv_transpose and _same_size(layer.conv)):
            layer.forward = upsample.__get__(layer)


def enable_staged_model_offload(pipe, gpu_id: int = 0, workspace: int = 0) -> None:
    """``enable_model_cpu_offload`` with :func:`upload_tensors`: one model on the card at a time.

    A model that leaves less than ``workspace`` bytes free streams part of its blocks.

    The host copies stay where they are (often file backed), so unloading frees the card
    without writing anything back. Inference only: changes made on the card are dropped.
    """
    from accelerate.hooks import ModelHook, add_hook_to_module
    from accelerate.utils import send_to_device

    device, hooks = torch.device("cuda", gpu_id), []

    class StagedOffload(ModelHook):
        execution_device = device

        def __init__(self, module):
            self.tensors = _tensors(module)
            self.host = {name: tensor.data for name, tensor in self.tensors.items()}
            self.loaded, self.stream = False, None

        def unload(self):
            if self.loaded:
                self.stream.__exit__(None, None, None)
                for name, tensor in self.tensors.items():
                    tensor.data = self.host[name]
                self.loaded = False

        def pre_forward(self, module, *args, **kwargs):
            if not self.loaded:
                for hook in hooks:
                    hook.unload()
                flush()
                blocks = blocks_to_stream(module, device, workspace)
                later = {id(tensor) for block in blocks for tensor in _tensors(block).values()}
                now = {name: host for name, host in self.host.items() if id(self.tensors[name]) not in later}
                for name, value in upload_tensors(now, device).items():
                    self.tensors[name].data = value
                self.stream = stream_blocks(blocks, device)
                self.stream.__enter__()
                self.loaded = True
            return send_to_device(args, device), send_to_device(kwargs, device)

        def detach_hook(self, module):
            self.unload()
            return module

    pipe.remove_all_hooks()
    for name in dict.fromkeys(pipe.model_cpu_offload_seq.split("->")):
        module = getattr(pipe, name, None)
        if not isinstance(module, torch.nn.Module):
            continue
        module.cpu()
        hooks.append(StagedOffload(module))
        add_hook_to_module(module, hooks[-1])


def stage_timed(label: str):
    """Decorator: print ``label: <seconds>s`` after the wrapped callable returns."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            started = time.time()
            try:
                return fn(*args, **kwargs)
            finally:
                print(f"{label}: {time.time() - started}s")

        return wrapper

    return decorate


def cuda_inference_amp_dtype(parameter_dtype: torch.dtype) -> torch.dtype:
    """Use geometry weight precision for CUDA AMP; fp32 weights infer in fp16."""
    if parameter_dtype in (torch.float16, torch.bfloat16):
        return parameter_dtype
    return torch.float16
