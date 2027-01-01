"""python tests/rocm_triton_check.py [--small] : Triton kernels, attention fallback and sparse convolution against plain PyTorch references (no weights)."""
import sys

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from kandinsky3d.ops import decode_ops, grid, rope
from kandinsky3d.runtime.flash_attn_backend import flash_backend, sdpa_context, windowed_sdpa

D, FAIL = torch.device("cuda"), []
SMALL = "--small" in sys.argv   # for emulated cards
torch.manual_seed(3)


def report(name, ok, note=""):
    print(f"{name:26s} {'ok ' if ok else 'BAD'} {note}", flush=True)
    if not ok:
        FAIL.append(name)


@triton.jit
def _bits(x, pop, ffs, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(x + i, i < n, 0)
    tl.store(pop + i, decode_ops._popc(v), i < n)
    tl.store(ffs + i, decode_ops._ffs(v), i < n)


x = torch.randint(-(2**31), 2**31 - 1, (100000,), dtype=torch.int32, device=D)
x[:40] = torch.tensor([0, 1, -1, -(2**31)] + [1 << k for k in range(31)] + [3, 12, 48, 96, 6], dtype=torch.int32, device=D)
p, f = torch.empty_like(x), torch.empty_like(x)
_bits[(triton.cdiv(len(x), 256),)](x, p, f, len(x), 256)
xs = x.cpu().numpy().astype(np.int64) & 0xFFFFFFFF
report("popc", np.array_equal(p.cpu().numpy(), [bin(v).count("1") for v in xs]))
report("ffs", np.array_equal(f.cpu().numpy(), [(int(v) & -int(v)).bit_length() for v in xs]))

q, pos = torch.randn(3000, 12, 144, device=D).half(), torch.rand(3000, 3, device=D) * 2 - 1
a, b = rope.cached_rope(q, pos, 100.0, {}), rope.rope_nd(q[None], pos[None], 100.0)[0]
report("cached_rope = rope_nd", (a - b).abs().max() < 2e-3, f"max {(a - b).abs().max():.2g}")

keys = torch.randint(0, 64**3, (5000,), device=D).unique()
xyz = torch.stack([keys // 4096, keys // 64 % 64, keys % 64], 1)
off = torch.tensor([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)], device=D)
c = xyz[:, None] + off
want = (c[..., 0] * 65 + c[..., 1]) * 65 + c[..., 2]
got = grid.cell_keys_to_corner_keys(keys, 64)
report("cell_keys_to_corner_keys", torch.equal(got.sort(1).values, want.sort(1).values), "same order" if torch.equal(got, want) else "other order")
w = grid.corner_keys_to_world(want.reshape(-1), 64, [-1.0] * 3, [1.0] * 3)
report("corner_keys_to_world", (w - (c.reshape(-1, 3) / 32.0 - 1)).abs().max() < 1e-6)

q, k, v = (torch.randn(1, 12, n, 96, device=D) for n in ((300, 200, 200) if SMALL else (4096, 3000, 3000)))
ref = F.softmax(q.double() @ k.double().transpose(-1, -2) / 96**0.5, -1) @ v.double()
with sdpa_context(D, dense=True):
    out = F.scaled_dot_product_attention(q.half(), k.half(), v.half())
report("sdpa fp16", (out.double() - ref).abs().max() < 5e-3, f"max {(out.double() - ref).abs().max():.2g}, backend {flash_backend('DIT')}")
N1, N2 = (110, 300) if SMALL else (1100, 3000)
qkv, cu = torch.randn(N2, 3, 8, 48, device=D).half(), torch.tensor([0, N1, N1, N2], device=D)
out, ref = windowed_sdpa(qkv, cu, 64), []
for lo, hi in ((0, N1), (N1, N2)):
    q, k, v = qkv[lo:hi].double().permute(1, 2, 0, 3)
    far = (torch.arange(hi - lo, device=D)[:, None] - torch.arange(hi - lo, device=D)).abs() > 64
    ref.append((F.softmax((q @ k.transpose(-1, -2) / 48**0.5).masked_fill(far, -torch.inf), -1) @ v).transpose(0, 1))
report("windowed_sdpa", (out.double() - torch.cat(ref)).abs().max() < 5e-3)

import flex_gemm  # noqa: E402

flex_gemm.ops.spconv.set_algorithm(flex_gemm.ops.spconv.Algorithm.MASKED_IMPLICIT_GEMM)
R, C = (12, 32) if SMALL else (40, 128)
idx = (torch.rand(R, R, R, device=D) < 0.3).nonzero().int()
coords = torch.cat([torch.zeros(len(idx), 1, dtype=torch.int32, device=D), idx], 1)
feats, W, B = torch.randn(len(idx), C, device=D).half(), (torch.randn(C, 3, 3, 3, C, device=D) * 0.02).half(), torch.randn(C, device=D).half()
runs = []
for _ in range(5):
    o, cache = flex_gemm.ops.spconv.sparse_submanifold_conv3d(feats, coords, (1, R, R, R, C), W, B, neighbor_cache=None)
    runs.append(o)
dense = torch.zeros(1, C, R, R, R, device=D)
i = idx.long()
dense[0][:, i[:, 0], i[:, 1], i[:, 2]] = feats.float().T
ref = F.conv3d(dense, W.float().permute(0, 4, 1, 2, 3), B.float(), padding=1)[0][:, i[:, 0], i[:, 1], i[:, 2]].T
e = (runs[0].float() - ref).abs().max()
report("flex_gemm sparse conv", e < 0.02 * ref.std() + 5e-3, f"{len(idx)} voxels, max {e:.2g}")
report("flex_gemm repeatable", all(torch.equal(runs[0], r) for r in runs))
print(torch.cuda.get_device_name(0), "ALL OK" if not FAIL else "FAILED " + ", ".join(FAIL))
sys.exit(bool(FAIL))
