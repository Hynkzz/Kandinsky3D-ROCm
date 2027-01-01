"""python tests/rocm_speed_check.py : how fast this card runs what the models spend their time on (about a minute, no weights).

Prints the card, the memory and the speeds, and nothing about the person or the files on the computer.
"""
import platform
import sys
import time

import psutil
import torch
import torch.nn.functional as F

from kandinsky3d.runtime import flash_attn_backend as attention
from kandinsky3d.utils.compact import compact_linears, slow_bfloat16

D = torch.device("cuda")


def speed(work, run, seconds=2.0):
    """TFLOP (or GB) per second: repeats until the clock speed of the card has settled."""
    run()
    torch.cuda.synchronize()
    start, count = time.perf_counter(), 0
    while time.perf_counter() - start < seconds:
        run()
        torch.cuda.synchronize()
        count += 1
    return work * count / (time.perf_counter() - start)


def measure(name, unit, work, run):
    try:
        value = speed(work, run)
        print(f"{name:42s} {value:8.2f} {unit}", flush=True)
        return value
    except RuntimeError as error:
        print(f"{name:42s} failed: {str(error).splitlines()[0][:120]}", flush=True)
    finally:
        torch.cuda.empty_cache()


@torch.no_grad()
def main():
    free, total = torch.cuda.mem_get_info(D)
    memory = psutil.virtual_memory()
    print(f"{platform.system()} {platform.release()}, Python {platform.python_version()}, PyTorch {torch.__version__}")
    print(f"{torch.cuda.get_device_name(D)} ({getattr(torch.cuda.get_device_properties(D), 'gcnArchName', 'not ROCm')}), "
          f"{free / 2**30:.1f} of {total / 2**30:.1f} GB free; system memory {memory.available / 2**30:.1f} of {memory.total / 2**30:.1f} GB free")
    print(f"attention: {'PyTorch' if attention.has_fused_sdpa(D) else 'kernel of this repository'}")
    rates = {}
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        x, w = torch.randn(8192, 4096, device=D).to(dtype), torch.randn(4096, 4096, device=D).to(dtype)
        rates[dtype] = measure(f"linear layer {str(dtype)[6:]}", "TFLOP/s", 2 * 8192 * 4096**2 / 1e12, lambda: F.linear(x, w))
        del x, w
    x, layer = torch.randn(8192, 4096, device=D).to(torch.bfloat16), compact_linears(torch.nn.Linear(4096, 4096).to(D, torch.bfloat16))
    rates["int8"] = measure(f"int8 layer through {'float16' if slow_bfloat16(D) else 'bfloat16'}", "TFLOP/s", 2 * 8192 * 4096**2 / 1e12, lambda: layer(x))
    del x, layer
    for name, heads, width, tokens, dtype in (("detail shape", 12, 144, 32768, torch.float16), ("rough shape", 12, 96, 7471, torch.float16),
                                              ("texture", 32, 128, 6144, torch.bfloat16)):
        q, k, v = torch.randn(3, 1, heads, tokens, width, device=D).to(dtype).unbind(0)
        with attention.sdpa_context(D):
            rates[name] = measure(f"attention, {name} model", "TFLOP/s", 4 * heads * width * tokens**2 / 1e12,
                                  lambda: F.scaled_dot_product_attention(q, k, v))
        del q, k, v
    x, w = torch.randn(1, 512, 256, 256, device=D).half(), torch.randn(512, 512, 3, 3, device=D).half()
    for dtype in (torch.float16, torch.bfloat16):
        x, w = x.to(dtype), w.to(dtype)
        measure(f"image layer 3x3 {str(dtype)[6:]}", "TFLOP/s", 2 * 512 * 512 * 9 * 256**2 / 1e12, lambda: F.conv2d(x, w, padding=1))
    host = torch.ones(1 << 28, dtype=torch.uint8)
    pinned = torch.ones(1 << 28, dtype=torch.uint8, pin_memory=True)
    measure("copy to the card", "GB/s", 2**28 / 1e9, lambda: host.to(D))
    measure("copy to the card, pinned memory", "GB/s", 2**28 / 1e9, lambda: pinned.to(D))
    if rates[torch.float16] and rates["detail shape"]:
        # One pass of the detail model: 48 blocks at 32768 tokens, 1728 wide. 30 steps take about 45 passes.
        seconds = 48 * (7.42 / rates["detail shape"] + 3.13 / rates[torch.float16])
        print(f"estimate for the detail stage: {seconds:.0f} s per pass, {45 * seconds / 60:.0f} minutes for 30 steps")
    if rates["int8"] and rates["texture"]:
        seconds = 81 / rates["int8"] + 23.7 / rates["texture"]   # two passes per step
        print(f"estimate for the texture model with int8 weights: {seconds:.0f} s per pass, {40 * seconds / 60:.0f} minutes for 20 steps")


if __name__ == "__main__":
    sys.exit(main())
