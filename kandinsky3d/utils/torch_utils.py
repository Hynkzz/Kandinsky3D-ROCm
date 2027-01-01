# Modified for AMD ROCm support in 2027, see README_ROCM.md
import functools
import gc
import time

import torch


def cuda_workspace(device):
    """Bytes available for new tensors, including cached blocks and a 5% safety margin."""
    free, total = torch.cuda.mem_get_info(device)
    capacity = min(free + torch.cuda.memory_reserved(device),
                   int(total * torch.cuda.get_per_process_memory_fraction(device)))
    return max(0, capacity * 19 // 20 - torch.cuda.memory_allocated(device))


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


def limit_conv_workspace(module, limit: int = 1 << 29) -> None:
    """Run large unit-stride 2D convolutions of ``module`` in horizontal strips on ROCm.

    The ROCm convolution library unfolds the whole input for some sizes: one 3x3 layer of the
    1536x1024 texture decoder asks for 13.5 GB. Strips overlap by the kernel radius, so each
    output value is computed from the same inputs.
    """
    if not torch.version.hip:
        return

    def forward(self, x):
        (kh, kw), (ph, pw), height = self.kernel_size, self.padding, x.shape[-2]
        per_row = x.shape[0] * x.shape[1] * x.shape[-1] * kh * kw * x.element_size()
        rows = max(16, limit // max(per_row, 1))
        if rows >= height:
            return self._conv_forward(x, self.weight, self.bias)
        out = None
        for start in range(0, height, rows):
            stop = min(start + rows, height)
            top, bottom = max(0, ph - start), max(0, stop + ph - height)
            strip = x[..., max(0, start - ph):min(height, stop + ph), :]
            part = torch.nn.functional.conv2d(
                torch.nn.functional.pad(strip, (pw, pw, top, bottom)), self.weight, self.bias)
            if out is None:
                out = part.new_empty((*part.shape[:-2], height, part.shape[-1]))
            out[..., start:stop, :] = part
        return out

    for layer in module.modules():
        if (type(layer) is torch.nn.Conv2d and layer.stride == (1, 1) and layer.dilation == (1, 1)
                and layer.groups == 1 and layer.padding_mode == "zeros" and not isinstance(layer.padding, str)
                and layer.kernel_size == tuple(2 * p + 1 for p in layer.padding)):
            layer.forward = forward.__get__(layer)


def enable_staged_model_offload(pipe, gpu_id: int = 0) -> None:
    """``enable_model_cpu_offload`` with :func:`upload_tensors`: one model on the card at a time.

    The host copies stay where they are (often file backed), so unloading frees the card
    without writing anything back. Inference only: changes made on the card are dropped.
    """
    from accelerate.hooks import ModelHook, add_hook_to_module
    from accelerate.utils import send_to_device

    device, hooks = torch.device("cuda", gpu_id), []

    class StagedOffload(ModelHook):
        execution_device = device

        def __init__(self, module):
            self.tensors = {**dict(module.named_parameters()), **dict(module.named_buffers())}
            self.host = {name: tensor.data for name, tensor in self.tensors.items()}
            self.loaded = False

        def unload(self):
            if self.loaded:
                for name, tensor in self.tensors.items():
                    tensor.data = self.host[name]
                self.loaded = False

        def pre_forward(self, module, *args, **kwargs):
            if not self.loaded:
                for hook in hooks:
                    hook.unload()
                flush()
                for name, value in upload_tensors(self.host, device).items():
                    self.tensors[name].data = value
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
