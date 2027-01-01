# Kandinsky3D on AMD GPUs (ROCm)

This is [ai-forever/Kandinsky3D](https://github.com/ai-forever/Kandinsky3D) with the changes needed to
generate geometry and textures on an AMD GPU under Linux. The model and the weights are unchanged, and the
kernels give the same results as before on NVIDIA.
It is a community port and is not affiliated with the original authors.

## Install

You need the in-kernel `amdgpu` driver, your user in the `render` group, `git` and [uv](https://docs.astral.sh/uv/).
The install took about three and a half minutes on a fast connection.
No sudo and no system-wide ROCm: PyTorch and the ROCm SDK come from AMD's pip index into `./.venv`.

```sh
./install_rocm.sh                     # detects the GPU, builds the kernels, runs the checks
source .venv/bin/activate; source env_rocm.sh
python generate.py input.png output.glb
```

Textures need Blender 4.1, which `scripts/download_blender.sh` fetches. Blender itself needs `libGL` and `libXxf86vm`
from your distribution. With less than 32 GB of system memory, make the half-size copy of the weights first:

```sh
bash scripts/download_blender.sh
python scripts/convert_texture_weights.py weights/tex-bf16     # once; downloads 26 GB, writes 13 GB
python generate_texture.py input.png output.glb textured/ --model weights/tex-bf16
```

Meshes above about 150,000 faces take long to unwrap. `generate.py --max-faces 150000` gives a suitable one.

The image must be an RGBA cut-out, as upstream. The DINOv3 encoder (`facebook/dinov3-vith16plus-pretrain-lvd1689m`)
is gated on Hugging Face: accept its license there first, or pass a local copy with `--dino DIRECTORY`.

## Results

Measured with `generate.py` at its default settings on an RX 9070 XT (16 GB) in a machine with 16 GB of system memory
and 32 GB of swap:

| Input | Time, including loading | Peak card memory | Lowest free system memory |
|---|---|---|---|
| Car 1, 594,890 faces | 548 s (other work was running) | 15.8 GB | 6.7 GB |
| Car 2, 599,406 faces | 489 s | 15.9 GB | 7.4 GB |
| Car 3, 596,518 faces | 477 s | 15.9 GB | 8.2 GB |
| Car 3 with `--max-faces 150000`, fresh install | 508 s | 13.6 GB | 8.9 GB |

* Most of the time is the 30-step detail stage, about 12 to 13 s per step.
* Peak card memory includes blocks that PyTorch keeps cached. The card is nearly full, so close other programs that use it.
* Repeatable: two separate full runs of car 1 with the same seed gave the same file, byte for byte.
* Output is not identical to an NVIDIA run: the overall shape and the level of detail look the same, small features differ.

`generate_texture.py` at its default settings, including loading:

| Input | Time | Peak card memory |
|---|---|---|
| Car 1, 147,318 faces | 145 s | 14.5 GB |
| Car 3, 147,880 faces | 135 s | 14.4 GB |

Body colour, tyres, windows, lamps and plates landed in the right places on both cars. Some dark streaks and smeared spots
remain where the six views do not agree. The result was not compared with an NVIDIA run, so these may or may not be specific to this port.

## What was changed

| Part | Change |
|---|---|
| `ops/curope` | The `kandi` attention kernel is NVIDIA assembly (tensor cores), so it is left out. Attention uses PyTorch SDPA. |
| `runtime/flash_attn_backend.py` | RDNA 4 reports compute capability (12, 0), the same number as an RTX 50 card, which selected the NVIDIA kernel. ROCm is now checked first. |
| `ops/libmesh/vec_math.h` | New. HIP vector types already have operators, so `cutil_math.h` clashes with them. On ROCm this small header replaces it. |
| lane masks | 64-bit masks for the cross-lane instructions, as HIP requires. |
| `cuda::atomic_ref` | libcu++ is not available on ROCm. Compiler atomics do the same relaxed load and store. |
| `ops/decode_ops.py` | Triton has `popc` and `ffs` only in its CUDA library. Plain integer forms work on both. |
| `utils/torch_utils.py` | Weights reach the card through two 32 MB pinned buffers. See below. |
| `limit_conv_workspace` | The ROCm convolution library asked for 13.5 GB for one layer of the texture decoder. Large layers now run in overlapping strips. |
| `generate_texture.py` | `--offload model` uses the staged copy on ROCm. |
| `uv_utils.py` | The 2D `np.cross` was removed from recent NumPy, so the product is written out. |
| FlexGEMM | Its current `main` has ROCm support; the installer builds that commit as C++20. |

### "no kernel image is available for execution on the device"

On a machine with 16 GB of system memory the first full runs stopped with this error in the last stage, while the
kernel binary was fine and the card had 10 GB free. The kernel log showed the reason: `amdgpu: SVM mapping failed,
exceeds resident system memory limit`. Copying the 13.7 GB of weights straight to the card left about that much system
memory resident, and after that even a 5 KB kernel could not be loaded. With the staged copy the message is gone and
about 9 GB of system memory stays free. If you see this error in another project, look at `journalctl -k`.

## Checks

`tests/rocm_ops_check.py` runs the native kernels three times each and compares them with CPU references.
`tests/rocm_triton_check.py` does the same for the Triton kernels, attention and the sparse convolution. `tests/rocm_upload_check.py` and
`tests/rocm_offload_check.py` cover the staged copy, `tests/rocm_large_check.py` looks for wrong results in very large
matrix products and sorts. None of them needs weights.

On an NVIDIA RTX 4060 the changed kernels give output identical to the original code in all 27 saved results.
The generation pipeline itself was not run on that card.

Comparing the RTX 4060 with the RX 9070 XT: all mesh, voxel, nearest-neighbour and
ray kernels give identical output on both cards. RMS norm, layer norm and SwiGLU differ in the last bit of about 0.01 % of values.

## Limits

* Only GPUs with 32-lane waves (RDNA). Vega and Instinct (`gfx9`) use 64 lanes; the installer stops there.
* Tested on one card, an RX 9070 XT (`gfx1201`), on Ubuntu 26.04. Reports from other cards are welcome.
* Windows, the ComfyUI nodes and `--remove-background` have not been tested.
* Cards with less than 16 GB have not been tested. The geometry stage nearly fills 16 GB.

## License

Apache License 2.0, as upstream; `kandinsky3d/ops/libmesh/cutil_math.h` keeps its NVIDIA notice and is not compiled on ROCm.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The weights and DINOv3 have their own licenses.
