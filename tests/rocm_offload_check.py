"""python tests/rocm_offload_check.py : staged model offload gives the same result as keeping the models on the card, and only one model is loaded at a time."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusers import AutoencoderKL, DiffusionPipeline
from kandinsky3d.utils.torch_utils import enable_staged_model_offload, limit_conv_workspace


class Net(torch.nn.Sequential):
    device = property(lambda self: next(self.parameters()).device)


class Pipe(DiffusionPipeline):
    model_cpu_offload_seq = "vae->transformer->vae"

    def __init__(self, vae, transformer):
        super().__init__()
        self.register_modules(vae=vae, transformer=transformer)

    @torch.no_grad()
    def __call__(self, x):
        x = self.vae.encode(x.to(self._execution_device)).latent_dist.mode()
        for _ in range(3):
            x = self.transformer(x)
        return self.vae.decode(x).sample, torch.cuda.memory_allocated()


torch.manual_seed(1)
net = Net(*(torch.nn.Conv2d(4, 4, 1) for _ in range(3)), torch.nn.BatchNorm2d(4)).eval()
net.ballast = torch.nn.Parameter(torch.zeros(64 << 20), requires_grad=False)
vae = AutoencoderKL(block_out_channels=(32, 64), down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2, latent_channels=4).eval()
pipe, x = Pipe(vae, net), torch.randn(1, 3, 64, 64)
enable_staged_model_offload(pipe)
first, held = pipe(x)
again, _ = pipe(x)
device = str(pipe._execution_device)
host = all(h.device.type == "cpu" for m in (vae, net) for h in m._hf_hook.host.values())
pipe.remove_all_hooks()
for m in (vae, net):
    m._hf_hook = None; del m._hf_hook
    for name, t in [*m.named_parameters(), *m.named_buffers()]:
        t.data = t.data.to("cuda")
want, _ = pipe(x)
checks = {"same result": torch.equal(first, want), "repeatable": torch.equal(first, again), "device": device == "cuda:0",
          "host copies kept": host, "transformer unloaded for decode": held < 200 << 20}
for k, hw, dtype in ((3, (97, 64), torch.float32), (1, (64, 33), torch.float32), (5, (130, 40), torch.float32), (3, (128, 128), torch.bfloat16)):
    conv = torch.nn.Conv2d(16, 24, k, padding=k // 2, device="cuda", dtype=dtype)
    data = torch.randn(2, 16, *hw, device="cuda", dtype=dtype)
    with torch.no_grad():
        whole = conv(data)
        limit_conv_workspace(conv, limit=1)   # forces 16-row strips
        parts = conv(data)
    checks[f"strips {k}x{k} {hw} {str(dtype)[6:]}"] = "forward" in vars(conv) and parts.shape == whole.shape and \
        (parts - whole).abs().max().item() < (1e-5 if dtype == torch.float32 else 0.05)
for name, ok in checks.items():
    print(f"{name}: {'ok' if ok else 'BAD'}")
print("ALL OK" if all(checks.values()) else "FAILED"); sys.exit(not all(checks.values()))
