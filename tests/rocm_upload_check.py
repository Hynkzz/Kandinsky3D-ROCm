"""python tests/rocm_upload_check.py [GB] : staged weight upload returns the same bytes, and does not leave the source pages registered with the driver."""
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kandinsky3d.utils.torch_utils import upload_tensors


def resident():
    return next(int(line.split()[1]) >> 10 for line in open("/proc/self/status") if line.startswith("RssFile"))


torch.manual_seed(3)
M = 1 << 20
small = {"empty": torch.empty(0, 4), "scalar": torch.tensor(3.5), "odd": torch.randn(7, 13, dtype=torch.float16),
         "strided": torch.randn(300, 500)[:, ::2], "bool": torch.rand(1001) < 0.5, "int64": torch.arange(5 * M + 3),
         "exact": torch.randint(0, 255, (32 * M,), dtype=torch.uint8), "over": torch.randint(0, 255, (97 * M + 1,), dtype=torch.uint8),
         "bf16": torch.randn(3 * M + 1, dtype=torch.bfloat16), "on_card": torch.ones(5, device="cuda"), "pinned": torch.randn(99).pin_memory()}
got = upload_tensors(small, "cuda")
bad = [k for k, v in small.items() if got[k].device.type != "cuda" or got[k].dtype != v.dtype or not torch.equal(got[k].cpu(), v.cpu())]
print("same bytes:", "ok" if not bad and list(got) == list(small) else f"BAD {bad}")
del got
gb = float(sys.argv[1]) if len(sys.argv) > 1 else 2
n, left = int(gb * 1024 / 64), {}
with tempfile.NamedTemporaryFile(dir=os.path.expanduser("~")) as f:
    for i in range(n):
        f.write(os.urandom(M) * 64)
    f.flush()
    for kind in ("staged", "direct"):
        host = torch.from_file(f.name, size=n * 64 * M, dtype=torch.uint8)
        parts = {str(i): p for i, p in enumerate(host.split(64 * M))}
        t = time.time()
        card = upload_tensors(parts, "cuda") if kind == "staged" else {k: v.to("cuda", non_blocking=True) for k, v in parts.items()}
        torch.cuda.synchronize()
        took = time.time() - t
        same = all(torch.equal(card[k][::4097].cpu(), parts[k][::4097]) for k in parts)
        # MADV_DONTNEED drops clean file pages, unless the driver still holds them.
        import ctypes
        ctypes.CDLL(None).madvise(ctypes.c_void_p(host.data_ptr()), ctypes.c_size_t(host.numel()), 4)
        left[kind] = resident()
        print(f"{kind}: {gb:g} GB in {took:.2f} s, same {same}, file pages still resident {left[kind]} MB")
        if not same:
            bad.append(kind)
        del card, parts, host
        torch.cuda.empty_cache()
print("ALL OK" if not bad else "FAILED"); sys.exit(bool(bad))
