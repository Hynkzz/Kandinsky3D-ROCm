"""python tests/image_decoder_check.py [HEIGHT WIDTH] : the texture decoder in strips against the usual way (random weights, latent size 48 32 by default)."""
import sys
import time
from unittest import mock

import torch
from diffusers import AutoencoderKL

from kandinsky3d.utils import torch_utils

torch.manual_seed(3)
torch.backends.cudnn.allow_tf32 = False   # NVIDIA cards round float32 convolutions to 10 bits otherwise
height, width = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (48, 32)
wide = (128, 512, 1024, 1024)
vae = AutoencoderKL(down_block_types=["DownEncoderBlock2D"] * 4, up_block_types=["UpDecoderBlock2D"] * 4, block_out_channels=wide,
                    layers_per_block=3, latent_channels=16, mid_block_add_attention=False, use_quant_conv=False, use_post_quant_conv=False)
vae = vae.to("cuda", torch.bfloat16).eval()
torch_utils.limit_conv_workspace(vae)
torch_utils.limit_image_workspace(vae)
z = torch.randn(1, 16, height, width, device="cuda", dtype=torch.bfloat16)


@torch.no_grad()
def decode(room, dtype):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    with mock.patch.object(torch_utils, "cuda_workspace", return_value=room), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype != torch.float32):
        out = vae.to(dtype).decode(z.to(dtype)).sample.float()
    torch.cuda.synchronize()
    return out, torch.cuda.max_memory_allocated() / 2**30, time.time() - start


decode(1 << 60, torch.bfloat16)
bad, exact = 0, None
for dtype in (torch.float32, torch.bfloat16):
    (usual, high, t1), (strips, low, t2) = decode(1 << 60, dtype), decode(0, dtype)
    exact = usual if exact is None else exact
    error, rounding = (((a - b).norm() / exact.norm()).item() for a, b in ((usual, strips), (usual, exact)))
    limit = max(1e-4, 1.5 * rounding)   # strips may differ by what bfloat16 rounding changes anyway
    bad += not error < limit
    print(f"{str(dtype)[6:]:9s} {'ok ' if error < limit else 'BAD'} difference {error:.2g} (limit {limit:.2g}), {high:.2f} GB in {t1:.2f} s, in strips {low:.2f} GB in {t2:.2f} s")
print("ALL OK" if not bad else "FAILED")
sys.exit(bool(bad))
