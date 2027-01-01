"""python tests/rocm_attention_check.py : our own attention for RDNA1/RDNA2 against an exact float64 reference (no weights)."""
import sys

import torch
import torch.nn.functional as F

from kandinsky3d.runtime import flash_attn_backend as attention

D, FAIL = torch.device("cuda"), []
torch.manual_seed(5)


def exact(q, k, v, window=-1):
    q, k, v = (t.double().cpu() for t in (q, k, v))
    s = q @ k.mT / q.shape[-1] ** 0.5
    if window >= 0:
        i = torch.arange(q.shape[-2])
        s = s.masked_fill((i[:, None] - i).abs() > window, -torch.inf)
    return torch.softmax(s, -1) @ v


def report(name, got, ref, tol):
    error = (got.double().cpu() - ref).abs().max().item() if got is not None else float("nan")
    ok = error <= tol
    print(f"{name:44s} {'ok ' if ok else 'BAD'} max error {error:.2g}", flush=True)
    if not ok:
        FAIL.append(name)


rand = lambda *s, d=torch.float16: torch.randn(*s, device=D, dtype=torch.float32).to(d)  # noqa: E731
for width in (48, 64, 96, 128, 144):
    for dtype, tol in ((torch.float16, 2e-3), (torch.bfloat16, 2e-2)):
        for m, n in ((130, 200), (64, 1), (1, 65)):
            q, k, v = rand(1, 2, m, width, d=dtype), rand(1, 2, n, width, d=dtype), rand(1, 2, n, width, d=dtype)
            report(f"{width} {str(dtype)[6:]} {m}x{n}", attention.dot2_attention(q, k, v), exact(q, k, v), tol)
q = rand(2, 300, 3, 4, 48)   # rows of a packed q, k, v projection, two sequences at once
q, k, v = q.unbind(2)
q, k, v = (t.transpose(1, 2) for t in (q, k, v))
report("48 packed rows, batch 2", attention.dot2_attention(q, k, v), exact(q, k, v), 2e-3)
for window in (0, 5, 70, 1000):
    report(f"48 window {window}", attention.dot2_attention(q, k, v, window=window), exact(q, k, v, window), 2e-3)
large = [t * 1e6 for t in (rand(1, 1, 90, 128, d=torch.bfloat16) * 1e-9, rand(1, 1, 80, 128, d=torch.bfloat16), rand(1, 1, 80, 128, d=torch.bfloat16))]
report("128 bf16 beyond the fp16 range", attention.dot2_attention(*large) * 1e-6, exact(*large) * 1e-6, 2e-2)
q, k, v = rand(1, 2, 90, 80), rand(1, 2, 70, 80), rand(1, 2, 70, 80)   # no kernel for this width
with attention.OwnAttention():
    report("80 wide, chunked float32", F.scaled_dot_product_attention(q, k, v), exact(q, k, v), 2e-3)
print("PyTorch's own fused attention on this card:", attention.has_fused_sdpa(D))
print(torch.cuda.get_device_name(0), "ALL OK" if not FAIL else "FAILED " + ", ".join(FAIL))
sys.exit(bool(FAIL))
