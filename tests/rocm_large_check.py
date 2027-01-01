"""python tests/rocm_large_check.py : PyTorch operations at the sizes the decoder uses. Several ROCm releases return silently wrong results above 2^19 or 2^20 rows."""
import sys

import torch

D, FAIL = torch.device("cuda"), []
torch.manual_seed(5)


def report(name, bad, n):
    print(f"{name:30s} {'ok ' if not bad else 'BAD'} {bad} of {n} wrong", flush=True)
    if bad:
        FAIL.append(name)


for n in (524288, 524289, 1100000, 3000000):
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x, w = torch.randn(n, 64, device=D, dtype=dtype), torch.randn(64, 64, device=D, dtype=dtype)
        for kind in ("matmul", "linear"):
            f = (lambda a: a @ w) if kind == "matmul" else (lambda a: torch.nn.functional.linear(a, w, w[0]))
            got, want = f(x), torch.cat([f(c) for c in x.split(200000)])
            limit = 1e-3 if dtype == torch.float32 else 0.3
            report(f"{kind} {str(dtype)[6:]} {n}", int((~((got.float() - want.float()).abs() < limit)).any(1).sum()), n)
        del x, got, want
for n in (1000000, 1100000, 5000000, 20000000):
    for name, k in (("int64", torch.randint(0, 2**36, (n,), device=D)), ("int32", torch.randint(0, 2**30, (n,), device=D, dtype=torch.int32)), ("float32", torch.rand(n, device=D))):
        bad = {"sort": 0, "sort index": 0, "unique": 0, "unique inverse": 0}
        ref = k.cpu().sort().values
        for _ in range(3):
            v, i = k.sort()
            bad["sort"] = max(bad["sort"], int((v.cpu() != ref).sum()))
            bad["sort index"] = max(bad["sort index"], int((k[i] != v).sum()))
            if name != "float32":
                u, inv = torch.unique(k, sorted=True, return_inverse=True)
                r = torch.unique_consecutive(ref)
                bad["unique"] = max(bad["unique"], int((u.cpu() != r).sum()) if len(u) == len(r) else n)
                bad["unique inverse"] = max(bad["unique inverse"], int((u[inv] != k).sum()))
        for op, b in bad.items():
            report(f"{op} {name} {n}", b, n)
    m = torch.rand(n, device=D) < 0.3
    report(f"nonzero {n}", int((m.nonzero().flatten().cpu() != m.cpu().nonzero().flatten()).sum()), n)
    c = torch.randint(0, 5, (n,), device=D)
    report(f"cumsum {n}", int((c.cumsum(0).cpu() != c.cpu().cumsum(0)).sum()), n)
    s = torch.zeros(1000, device=D, dtype=torch.int64).scatter_add_(0, k_ := torch.randint(0, 1000, (n,), device=D), c)
    report(f"scatter_add {n}", int((s.cpu() != torch.zeros(1000, dtype=torch.int64).scatter_add_(0, k_.cpu(), c.cpu())).sum()), 1000)
print(torch.cuda.get_device_name(0), "ALL OK" if not FAIL else f"FAILED {len(FAIL)}")
sys.exit(bool(FAIL))
