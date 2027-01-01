"""Checks the native kernels without model weights.

python tests/rocm_ops_check.py OUT.npz            run every kernel three times, compare with CPU references, save the results
python tests/rocm_ops_check.py --diff A.npz B.npz  compare two saved runs (for example ROCm and CUDA)
Options after OUT.npz: --small (little inputs, for emulated cards), --only NAME,NAME (kernels whose name starts so)
"""
import sys

import numpy as np

CORNERS = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)])


def diff(a, b):
    a, b, bad = np.load(a), np.load(b), 0
    for k in a.files:
        if k not in b.files:
            continue
        x, y = a[k], b[k]
        if x.shape != y.shape:
            print(f"{k:28s} shape {x.shape} / {y.shape}")
            bad += 1
            continue
        d = np.abs(x.astype(np.float64) - y.astype(np.float64))
        n = int((d > 0).sum())
        print(f"{k:28s} {'identical' if not n else f'{n / d.size:.2%} differ, max {d.max():.3g}, mean {d.mean():.3g}'}")
    return bad


if sys.argv[1] == "--diff":
    sys.exit(diff(*sys.argv[2:4]) > 0)

import torch  # noqa: E402
import libmesh, librepair_ops, librope, libsparse  # noqa: E402,E401
import trimesh  # noqa: E402
from scipy.ndimage import binary_dilation, label  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from kandinsky3d.runtime.mesh_utils import fps_large  # noqa: E402

D = torch.device("cuda")
SMALL = "--small" in sys.argv
ONLY = tuple(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else ("",)
OUT, FAIL = {}, []


def gpu(x, t=None):
    return torch.as_tensor(np.ascontiguousarray(x), device=D, dtype=t).contiguous()


def rows(x):
    x = np.asarray(x)
    return x[np.lexsort(x.T[::-1])] if len(x) else x


def run(name, fn, check=None):
    """Three runs must agree; a wrong but stable answer is caught by check or by --diff."""
    if not name.startswith(ONLY):
        return
    try:
        r = [[t.cpu().numpy() if torch.is_tensor(t) else np.asarray(t) for t in fn()] for _ in range(3)]
        same = all(len(a) == len(b) and all(np.array_equal(x, y, equal_nan=x.dtype.kind == "f") for x, y in zip(a, b)) for a, b in ((r[0], r[1]), (r[0], r[2])))
        for i, x in enumerate(r[0]):
            OUT[f"{name}.{i}"] = x
        note = check(*r[0]) if check else "no CPU reference"
        ok = note is None or not str(note).startswith("BAD")
        print(f"{name:24s} {'ok ' if ok else 'BAD'} {'repeatable' if same else 'NOT repeatable'}  {note or ''}", flush=True)
        if not ok or not same:
            FAIL.append(name)
    except Exception as e:  # keep going: one report for every kernel
        print(f"{name:24s} ERROR {type(e).__name__}: {str(e)[:300]}", flush=True)
        FAIL.append(name)


def close(ref, tol):
    def f(x, *_):
        e = np.abs(x.astype(np.float64) - ref).max() if x.shape == ref.shape else np.inf
        return f"{'' if e <= tol else 'BAD '}max error {e:.3g}"
    return f


rng = np.random.default_rng(7)
size = lambda full, small: small if SMALL else full  # noqa: E731
half = lambda *s: rng.normal(size=s).astype(np.float16)  # noqa: E731

# --- librope
R = size(500, 60)
x, pos = half(2, R, 4, 48), rng.uniform(-1, 1, (2, R, 3)).astype(np.float32)
Q = 8
inv = np.exp(-np.log(100.0) * np.arange(Q) / Q)
ang = pos.astype(np.float64)[:, :, None, :, None] * inv
u = x.astype(np.float64).reshape(2, R, 4, 3, 2, Q)
ref = np.stack([u[..., 0, :] * np.cos(ang) - u[..., 1, :] * np.sin(ang), u[..., 1, :] * np.cos(ang) + u[..., 0, :] * np.sin(ang)], -2).reshape(x.shape)


def rope():
    a, o = gpu(x), torch.empty(x.shape, device=D, dtype=torch.float16)
    librope.rope_nd(a, gpu(pos), 100.0, 1.0, o)
    return [o]


run("rope_nd", rope, close(ref, 4e-3))
for w in (48, 768, 1536):
    a, s, b = half(3, size(700, 40), w), half(w), half(w)
    z = a.astype(np.float64)
    rms = z / np.sqrt((z**2).mean(-1, keepdims=True) + 1e-6)
    c = z - z.mean(-1, keepdims=True)
    lay = c / np.sqrt((c**2).mean(-1, keepdims=True) + 1e-6)
    run(f"rms_norm_{w}", lambda: [librope.rms_norm(gpu(a), gpu(s), 1e-6)], close(rms * s, 0.02))
    run(f"layer_norm_{w}", lambda: [librope.layer_norm(gpu(a), gpu(s), gpu(b), 1e-6)], close(lay * s + b, 0.02))
g, v = half(3, size(700, 40), 768), half(3, size(700, 40), 768)
zg = g.astype(np.float64)
run("swiglu", lambda: [librope.swiglu(gpu(g), gpu(v))], close(zg / (1 + np.exp(-zg)) * v, 0.02))

# --- libmesh
vox = np.unique(rng.integers(0, 128, (size(60000, 3000), 3)), axis=0).astype(np.int32)


def greedy(n):
    best, out = np.full(len(vox), np.iinfo(np.int64).max), [0]
    for _ in range(n - 1):
        best = np.minimum(best, ((vox - vox[out[-1]]).astype(np.int64) ** 2).sum(1))
        out.append(int(best.argmax()))
    return np.array(out)


picks = size(1024, 64)
general = []


def farthest_points():
    """As in mesh_processor.py: AMD's Windows driver has no cooperative launch, the kernel then returns nothing and PyTorch does the work."""
    found = libmesh.voxel_fps(gpu(vox), picks, 128)
    if not found.numel():
        general.append(1)
        found = fps_large((gpu(vox).float() + 0.5) / 128 * 2 - 1, n_fps=picks)
    return [found]


run("voxel_fps", farthest_points, lambda x: close(greedy(picks), 0)(x) + (", general PyTorch path" if general else ""))
pts = rng.random((size(200000, 4000), 3)).astype(np.float32)
grid = np.zeros((64,) * 3, bool)
grid[tuple(np.floor(pts * 64).astype(int).T)] = True
run("voxels_from_points", lambda: [libmesh.voxels_from_points(gpu(pts), 64).reshape(64, 64, 64).int()], close(grid.astype(int), 0))
ball = trimesh.creation.icosphere(subdivisions=size(5, 4), radius=0.37)
tri = (ball.vertices + 0.5)[ball.faces].astype(np.float32)


def shell(x):
    r = np.linalg.norm((np.indices((128,) * 3).reshape(3, -1).T + 0.5) / 128 - 0.5, axis=1).reshape((128,) * 3)
    x = x.reshape((128,) * 3) > 0
    far, miss = (x & (abs(r - 0.37) > 0.9 / 128)).sum(), (~x & (abs(r - 0.37) < 0.3 / 128)).sum()
    return f"{'BAD ' if far or miss else ''}{x.sum()} voxels, {far} far from the surface, {miss} missing"


run("voxels_from_triangles", lambda: [libmesh.voxels_from_triangles(gpu(tri), 128, 1e-6).int()], shell)
co = np.c_[np.zeros(3000, int), rng.integers(0, 64, (3000, 3))].astype(np.int32)
co = np.unique(co, axis=0)
occ = np.zeros((64,) * 3, bool)
occ[tuple(co[:, 1:].T)] = True
run("dilate_coords", lambda: [libmesh.dilate_coords(gpu(co), 1, 1, 64).int()],
    lambda y: f"{'' if np.array_equal(y.reshape((64,) * 3) > 0, binary_dilation(occ, np.ones((3,) * 3))) else 'BAD '}{int((y > 0).sum())} voxels")
two = trimesh.util.concatenate([ball, ball.copy().apply_translation([2, 0, 0])])
run("oriented_components", lambda: [libmesh.get_oriented_components(gpu(two.vertices, torch.float32), gpu(two.faces, torch.int32), np.pi - 1e-6)],
    lambda y: f"{'' if len(np.unique(y)) == 2 and len(np.unique(y[:len(ball.faces)])) == 1 else 'BAD '}{len(np.unique(y))} parts")
N = size(96, 24)
P = np.stack(np.meshgrid(*[np.linspace(-1, 1, N + 1)] * 3, indexing="ij"), -1)
sdf = np.linalg.norm(P, axis=-1) - 0.7
base = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), -1).reshape(-1, 1, 3) + CORNERS
cube = base @ np.array([(N + 1) ** 2, N + 1, 1])


def solid(r, tol):
    def f(v, t, *_):
        m = trimesh.Trimesh(v, t, process=False)
        e = np.abs(np.linalg.norm(v[np.unique(t)], axis=1) - r).max()
        good = m.is_watertight and m.is_winding_consistent and e < tol and abs(abs(m.volume) / (4 / 3 * np.pi * r**3) - 1) < 0.02
        return f"{'' if good else 'BAD '}{len(t)} faces, closed {m.is_watertight}, winding {m.is_winding_consistent}, radius error {e:.2g}, volume {m.volume:.4f}"
    return f


fmc = lambda: list(libmesh.fmc_forward(gpu(P.reshape(-1, 3), torch.float32), gpu(sdf.reshape(-1), torch.float32), gpu(cube, torch.int64), 0.0))[:2]  # noqa: E731
run("fmc", fmc, solid(0.7, 0.01))
big = trimesh.creation.icosphere(subdivisions=size(7, 4), radius=0.7)
goal, round_error = size(5000, 500), size(0.01, 0.03)
for wave in (True, False):
    run(f"simplify_{'multi' if wave else 'single'}", lambda: list(libmesh.simplify(gpu(big.vertices, torch.float32), gpu(big.faces, torch.int32), goal, 2 * goal, -1.0, wave, 0))[:2], solid(0.7, round_error))
# A rough surface: the strict normal limit alone stops far above the target here
rough = big.vertices * (1 + 0.004 * np.random.default_rng(0).normal(size=(len(big.vertices), 1)))
run("simplify_rough", lambda: list(libmesh.simplify(gpu(rough, torch.float32), gpu(big.faces, torch.int32), goal, 512, -1.0, True, 0))[:2],
    lambda v, t, *_: f"{'BAD ' if len(t) > goal else ''}target {goal}, {solid(0.7, 0.03)(v, t)}".replace(f"target {goal}, BAD", f"BAD target {goal},"))

# --- libsparse
pc, qs = rng.random((size(50000, 2000), 3)).astype(np.float32), rng.random((size(20000, 500), 3)).astype(np.float32)
tree, near = cKDTree(pc), size(0.05, 0.15)
dist = tree.query(qs, k=8, distance_upper_bound=near)


def knn(*r):
    idx = next(a for a in r if a.dtype.kind == "i")
    idx = idx.reshape(len(qs), -1)
    bad = 0
    for i in range(len(qs)):
        want = dist[1][i][np.isfinite(dist[0][i])]
        have = idx[i][(idx[i] >= 0) & (idx[i] < len(pc))]
        bad += set(want.tolist()) != set(have.tolist())
    return f"{'' if bad <= 2 else 'BAD '}{bad} of {len(qs)} queries differ from the KD-tree"


run("pcd_knn", lambda: [a for a in (lambda r: r if isinstance(r, (list, tuple)) else [r])(libsparse.pcd_knn(gpu(qs), gpu(pc), 8, near))], knn)

# The field decoder: a thin shell of active voxels on the 1024 lattice, queried at voxel corners
F = 1024
n = rng.normal(size=(size(400000, 20000), 3))
vx = np.unique(np.floor((n / np.linalg.norm(n, axis=1, keepdims=True) * size(0.08, 0.02) + 1) * F / 2).astype(np.int32), axis=0)
corner = np.unique(vx[rng.integers(0, len(vx), size(60000, 1500))] + rng.integers(0, 2, (size(60000, 1500), 3)), axis=0)
ps, cs = ((vx + 0.5) / F * 2 - 1).astype(np.float32), (corner / F * 2 - 1).astype(np.float32)
reach, unit = 3 * (1 - 1e-6) * np.sqrt(3) / F, lambda a: gpu((a + 1) / 2, torch.float32)
qf, kf, vf = (gpu(rng.normal(size=(len(a), 96)).astype(np.float16)) for a in (cs, ps, ps))
wt = gpu(rng.normal(size=(4, 3, 39, 24)) * 0.1, torch.float32)
for K, r in ((32, 0.006), (32, 0.0)):
    run(f"pcd_knn_{K}_{r:g}", lambda: list(libsparse.pcd_knn(unit(cs[:20000]), unit(ps), K, r)))
attend = lambda K, r: libsparse.pcd_attn(unit(cs), qf.float(), unit(ps), kf.float(), vf.float(), wt, K, r / 2, F / 3 ** 0.5, r)  # noqa: E731
run("pcd_attn", lambda: [attend(16, 0.01)])


def mark():
    used = torch.zeros(len(ps), dtype=torch.int32, device=D)
    libsparse._CornerSupportTree(unit(ps)).mark(unit(cs[::7]), used, reach / 2)
    return [used]


run("corner_support", mark)


def lattice():
    from kandinsky3d.ops.decode_ops import _STENCIL
    st = gpu(np.array([[(*r[:3], 0 if r[3] < 27 else 127) for r in s] for s in _STENCIL]), torch.int8)
    bits, base, table, invalid = libsparse._lattice_index(gpu(np.c_[np.zeros(len(vx), np.int32), vx]), wt, F / 3 ** 0.5, reach)
    out = libsparse._lattice_attention(gpu(cs), st, bits, base, 0, gpu(ps), qf, kf, vf, table)
    return [out, bits, base * (bits != 0), table, invalid]


run("lattice_attention", lattice, lambda y, *_: f"{close(attend(32, reach).cpu().numpy().astype(np.float64), 0.02)(y)} against pcd_attn, mean size {np.abs(y).mean():.3g}")

# --- librepair_ops
hole = trimesh.Trimesh(ball.vertices, ball.faces[np.linalg.norm(ball.triangles_center - [0, 0, 0.37], axis=1) > 0.1], process=False)
e = hole.edges
key, n = np.unique(np.sort(e, 1), axis=0, return_counts=True)
run("boundary_edges", lambda: [rows(librepair_ops.boundary_edges_cuda(gpu(hole.faces, torch.int64)).cpu().numpy())],
    lambda y: f"{'' if np.array_equal(np.unique(np.sort(y, 1), axis=0), key[n == 1]) else 'BAD '}{len(y)} edges")
o = rng.uniform(-1, 1, (size(20000, 500), 3))
o /= np.linalg.norm(o, axis=1, keepdims=True)
d = rng.uniform(-0.3, 0.3, (len(o), 3)) - o
d /= np.linalg.norm(d, axis=1, keepdims=True)
run("trace_mesh_rays", lambda: [a for a in (lambda r: r if isinstance(r, (list, tuple)) else [r])(librepair_ops.trace_mesh_rays(
    gpu(ball.vertices[ball.faces], torch.float64), gpu(o), gpu(d), torch.full((len(o),), -1, device=D, dtype=torch.int64), 1e-6, 10.0, 3))])
cell = librepair_ops.cell_repair
M = size(48, 16)
occupied = binary_dilation(rng.random((M,) * 3) < 0.10, np.ones((2,) * 3))
filled = occupied.copy()
part = np.argwhere(filled)[::7]
masks = rng.integers(1, 255, len(part))
pk = part @ np.array([M * M, M, 1])


def regions(starts, ends, roots, *_):
    lab, k = label(~filled, np.ones((3,) * 3))
    return f"{len(starts)} empty runs, {len(np.unique(roots))} regions (CPU without partial cells: {k})"


run("cell_background", lambda: list(cell.background(gpu(filled.reshape(-1)), gpu(pk, torch.int64), gpu(masks, torch.int32), M)), regions)
cells = size(4000, 400)
q = rng.integers(0, cells, (size(1500, 150), 8))


def parts(y):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    k, lab = connected_components(sp.coo_matrix((np.ones(q.size - len(q)), (np.repeat(q[:, 0], 7), q[:, 1:].reshape(-1))), shape=(cells,) * 2), directed=False)
    pair = np.unique(np.c_[lab, y], axis=0)
    return f"{'' if len(pair) == k == len(np.unique(y)) else 'BAD '}{k} components"


run("cell_components", lambda: [cell.cell_components(gpu(q, torch.int64), cells)], parts)
np.savez_compressed(sys.argv[1], **OUT)
print(f"{torch.cuda.get_device_name(0)}: {'ALL OK' if not FAIL else 'FAILED ' + ', '.join(FAIL)}")
sys.exit(bool(FAIL))
