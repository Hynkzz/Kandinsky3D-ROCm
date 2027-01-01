#!/bin/bash
# install_rocm.sh : Kandinsky3D on an AMD GPU (Linux). No sudo and no system ROCm: the SDK comes from AMD's pip index into ./.venv
#   ./install_rocm.sh                    detects the GPU
#   GPU_ARCH=gfx1100 ./install_rocm.sh   sets it by hand (RX 7900; gfx1201 = RX 9070, gfx1032 = RX 6600, gfx1030 = RX 6800/6900 ...)
# Needs: the amdgpu kernel driver, your user in the "render" group, uv (https://docs.astral.sh/uv/), git, about 25 GB for the environment.
set -euo pipefail; cd "$(dirname "$0")"; ROOT=$PWD; VENV=${VENV:-$ROOT/.venv}; PY=$VENV/bin/python
INDEX=https://stable.repo.amd.com/rocm/whl-next/; ROCM=10.2.0; TORCH=2.15.0+rocm$ROCM; VISION=0.29.2+rocm$ROCM; TRITON=3.9.0+git0a6e13e6.rocm$ROCM
FLEX=6dd94a859c26ee8246888502eada3dd8ad85532e   # first FlexGEMM main with the upstream ROCm fixes; upstream Kandinsky3D pins an older commit

if [ -z "${GPU_ARCH:-}" ]; then
  GPU_ARCH=$(./scripts/pick_gpu.sh | cut -d" " -f2)
  [ -n "$GPU_ARCH" ] || { echo "No AMD GPU found in /sys/class/kfd. Set GPU_ARCH by hand." >&2; exit 1; }
fi
# Triton 3.9 dropped RDNA1 and RDNA2 (RX 5000 and 6000), so these cards keep the last version that knows them
case $GPU_ARCH in gfx10*) TRITON=3.8.0+git669b31ac.rocm10.1.0;; esac
export GPU_ARCH; echo "==> GPU $GPU_ARCH"
case $GPU_ARCH in gfx9*) echo "The kernels assume 32-lane waves. gfx9 (Vega, Instinct) uses 64 and would give wrong results." >&2; exit 1;; esac

[ -x "$PY" ] || uv venv -q -p 3.12 "$VENV"
echo "==> PyTorch $TORCH"   # one resolver run with exact pins: a second run without them swaps torch and triton for the CUDA builds on PyPI
uv pip install -q -p "$PY" --index-url $INDEX --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  "torch[device-$GPU_ARCH]==$TORCH" "torchvision[device-$GPU_ARCH]==$VISION" "rocm[libraries,devel,device-$GPU_ARCH]==$ROCM" "triton==$TRITON" \
  "setuptools>=77.0.3,<81" wheel ninja packaging psutil pybind11 numpy==2.1.3 scipy==1.15.1 trimesh==4.6.2 mapbox-earcut==2.0.0 libigl==2.6.1 opencv-python-headless==4.11.0.86 \
  diffusers==0.35.1 transformers==4.57.6 timm==1.0.22 "kornia>=0.8.2" huggingface-hub==0.35.3 accelerate==1.12.0 einops==0.8.1 safetensors OpenEXR==3.5.5 xatlas==0.0.9
"$VENV/bin/rocm-sdk" init >/dev/null; echo "$GPU_ARCH" > "$VENV/gpu_arch"
set +u; source "$VENV/bin/activate"; source ./env_rocm.sh; set -u
export BUILD_TARGET=rocm GPU_ARCHS=$GPU_ARCH FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-4}

echo "==> FlexGEMM"
B=$(mktemp -d); trap 'rm -rf "$B"' EXIT
git clone -q https://github.com/JeffreyXiang/FlexGEMM "$B/FlexGEMM"; git -C "$B/FlexGEMM" checkout -q $FLEX
sed -i 's/-std=c++17/-std=c++20/g' "$B/FlexGEMM/setup.py"   # torch 2.15 headers need C++20
HOME=$VENV uv pip install -q -p "$PY" --no-build-isolation --no-deps --no-cache --reinstall "$B/FlexGEMM"

echo "==> Kandinsky3D kernels"
rm -rf kandinsky3d/ops/build
uv pip install -q -p "$PY" --no-build-isolation --no-deps --no-cache --reinstall ./kandinsky3d/ops ./kandinsky3d
python tests/rocm_ops_check.py "$B/ops.npz"; python tests/rocm_triton_check.py 2>/dev/null
case $GPU_ARCH in gfx10*) python tests/rocm_attention_check.py;; esac
python tests/rocm_download_check.py
echo "Done: source .venv/bin/activate; source env_rocm.sh; python generate.py image.png mesh.glb"
