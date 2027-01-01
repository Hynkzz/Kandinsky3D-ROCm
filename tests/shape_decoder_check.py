"""Checks that the shape decoder gives the same result when a nearly full card makes it work in pieces. Needs a card, no weights."""
import sys

import torch

from kandinsky3d.nn.vae import inference_stack as stack
from kandinsky3d.nn.vae.inference_stack import FFN, SparseUpsample, sp

D, failed = torch.device("cuda"), []
torch.manual_seed(7)
side = 12 if "--small" in sys.argv else 48   # --small: for emulated cards
cells = torch.stack(torch.meshgrid(*[torch.arange(side)] * 3, indexing="ij"), -1).view(-1, 3)
cells = cells[torch.rand(len(cells)) < 0.5]
coords = torch.cat([torch.zeros_like(cells[:, :1]), cells], 1).int().to(D)
kept = torch.nonzero(torch.rand(8 * len(coords), device=D) < 0.4)[:, 0]
kept = kept[torch.randperm(len(kept), device=D)]   # the decoder sorts children by place, so parents come in any order
children = torch.zeros(len(kept), 4, dtype=torch.int32, device=D)
workspace = stack.cuda_workspace


def both(function):
    """The result with plenty of room and the result with almost none."""
    results = []
    for room in (workspace, lambda device: 1 << 20):
        stack.cuda_workspace = room
        stack.by_rows.__globals__["cuda_workspace"] = room
        results.append(function().double())
    return results


for dtype, limit in ((torch.float32, 1e-5), (torch.float16, 5e-3)):
    features = torch.randn(len(coords), 128, device=D, dtype=dtype)
    up = SparseUpsample(128, 64).to(D, dtype)
    ffn = FFN(128).to(D, dtype)

    def upsample():
        x = sp.SparseTensor(features, coords)
        x.register_spatial_cache("up_widx", kept)
        x.register_spatial_cache("up_coords", children)
        return up(x).feats

    with torch.no_grad():
        for name, function in (("upsample", upsample), ("feed-forward", lambda: ffn(features))):
            a, b = both(function)
            error = ((a - b).abs().max() / a.abs().max()).item()
            ok = a.shape == b.shape and error <= limit
            print(f"{name:13s} {str(dtype)[6:]:8s} {'ok ' if ok else 'BAD'} {len(a)} rows, largest difference {error:.2g}", flush=True)
            if not ok:
                failed.append(name)
print("ALL OK" if not failed else f"FAILED {failed}")
sys.exit(bool(failed))
