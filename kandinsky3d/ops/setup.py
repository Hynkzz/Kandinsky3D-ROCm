# Modified for AMD ROCm support in 2027, see README_ROCM.md
"""Build the four inference modules against the active PyTorch and its CUDA or ROCm toolkit."""

import os
import re
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
ROCM = torch.version.hip is not None
if not ROCM and "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
arch = os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
# Keep wheels built for different Torch, CUDA or GPU versions distinct.
torch_version = torch.__version__.split("+")[0].replace(".", "")
abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
if ROCM:
    gfx = os.environ.get("PYTORCH_ROCM_ARCH") or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if re.search(r"\bgfx9", gfx):
        raise SystemExit("The kernels assume 32-lane waves. gfx9 (Vega, Instinct) uses 64 and would give wrong results.")
    gpu = "rocm" + "".join(torch.version.hip.split(".")[:2]) + f".abi{abi}." + re.sub("[^a-z0-9]", "", gfx.lower())
else:
    gpu = "cu" + torch.version.cuda.replace(".", "") + f".abi{abi}.sm" + re.sub("[^a-z0-9]", "", arch.lower())


def host_source(folder, file):
    """On Windows, give C++ files that include HIP headers to hipcc: the Microsoft compiler cannot read them."""
    path = ROOT / folder / file
    if not ROCM or os.name != "nt" or path.suffix != ".cpp" or "<torch/extension.h>" not in path.read_text("utf-8"):
        return file
    copy = path.with_name(path.stem + "_host.cu")
    copy.write_text(path.read_text("utf-8"), "utf-8")
    return str(Path(file).with_name(copy.name))


def extension(name, folder, files, *, includes=(), flags=None):
    files = [host_source(folder, file) for file in files]
    return CUDAExtension(
        name,
        sources=[os.path.normpath(f"{folder}/{file}") for file in files],
        include_dirs=[str(ROOT / path) for path in (folder, *includes)],
        extra_compile_args=flags or {},
    )


setup(
    name="kandinsky3d-ops",
    license="Apache-2.0",
    version=f"0.1.5+torch{torch_version}.{gpu}",
    install_requires=[f"torch=={torch.__version__}"],
    packages=[],
    ext_modules=[
        extension("libmesh", "libmesh", ["fmc.cu", "simplify.cu", "geo.cu", "fps.cu", "libmesh.cpp"]),
        extension(
            "libsparse",
            "libsparse",
            ["../libmesh/bvh.cu", "pcd_attn.cu", "lattice_field.cu", "libsparse.cpp"],
            includes=("libmesh",),
        ),
        extension("librope", "curope", ["rope.cu"]),
        extension(
            "librepair_ops",
            "librepair_ops",
            ["bvh.cu", "intersect.cu", "repair.cu", "cell_background.cu", "cell_bk.cpp"],
            flags={"cxx": ["-O2"], "nvcc": ["-O1"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
