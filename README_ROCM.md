# Kandinsky3D on AMD GPUs (ROCm)

This is [ai-forever/Kandinsky3D](https://github.com/ai-forever/Kandinsky3D) with the changes needed to
generate geometry and textures on an AMD GPU under Linux, and a first version for Windows. The model and the weights are unchanged, and the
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

Or do both steps with one command. The back picture is optional:

```sh
python generate_textured.py front.png chair.glb --back-image back.png --tex-model weights/tex-bf16
```

![A barber chair generated and painted from two pictures](assets/image-to-textured.jpg)

This chair took 11 minutes on an RX 9070 XT and has 98,852 faces. The shape comes from the front picture alone, so the column under the seat is
invented and the lever on the side is missing. The back picture is only used for painting. The untextured mesh is saved as well, as
`chair_mesh.glb`, and it stays there if the painting fails.

The image must be an RGBA cut-out, as upstream. The DINOv3 encoder (`facebook/dinov3-vith16plus-pretrain-lvd1689m`)
is gated on Hugging Face: accept its license there first, or pass a local copy with `--dino DIRECTORY`.

## Cards

| Card | State |
|---|---|
| RX 9070 XT (`gfx1201`), 16 GB | Used for everything in this file |
| RX 6600, 6600 XT, 6650 XT (`gfx1032`), 8 GB | RX 6650 XT, Windows 11: all attention, Triton and kernel checks pass. First model, the barber chair with 15 steps: 66 minutes, peak 6.9 GB, before the detail model got int8 weights. Textures not tried yet |
| Other RDNA 1 to 4 cards | The installer knows them. Not tested |

**RX 5000 and 6000.** PyTorch has no fast attention for these cards, so this repository brings its own kernel (`ops/curope/attention_dot2.cuh`),
adapted from [flash-attention-rdna2](https://github.com/2kiss/flash-attention-rdna2). AMD's Triton 3.9 for Linux cannot compile for them either,
and the Linux installer takes 3.8. `tests/rocm_speed_check.py` measures the speed of your card and estimates the time for the slowest stage.

**8 GB cards.** Part of the model waits in system memory and large layers run in pieces when the card is nearly full. Cards with enough memory
take the same path as before. Measured on an 8 GB NVIDIA RTX 4060 (laptop), which allows comparing with the full weights:

* Geometry: 22 minutes with 30 steps in the detail stage (full weights), 13 minutes (int8) with `--steps 15`. Peak 6.3 GB.
* Textures, default 20 steps: 4 minutes 15 seconds.

If the detail model does not fit, `generate.py` converts its weights to int8 while loading them onto the card (4 instead of 8 GB, no system memory needed).
The barber chair then moved by 0.12% of its height on average, as much as two samplings of one mesh differ. `--weights full` keeps the original weights
and loads the blocks that do not fit for every pass.

If the texture model does not fit, `generate_texture.py` stores its weights as int8 (6 instead of 12 GB). On the barber chair the base colour of the six views then
differs by 1.0 of 255 on average from the full weights; plain fp8 differs by 2.9. This is one object with 10 steps. `--weights full` keeps the original weights.
Cards of the RX 5000 and 6000 series always use int8 here, because their bfloat16 products are slow (RX 6650 XT: 3.3 against 13.9 TFLOP/s in float16):
the int8 layers compute in float16, with every row scaled so that nothing overflows. On the chair this changed the result no more than int8 itself.
`generate.py --steps 15` halves the time of the slowest stage. On the barber chair the surface moved by about 0.15% of its height on average, close to the
0.12% that the measurement itself gives for two samplings of one mesh, and no difference was visible. This is one object.

## Status

| Feature | Status | Time on an RX 9070 XT |
|---|---|---|
| Geometry, image to mesh | Working | about 8 minutes |
| Textures: base colour, metallic, roughness | Working | about 2 minutes |
| Repeatable results with `--seed` | Working, byte for byte | |
| Second picture from behind, `--back-image` | Working | about 40 s more |
| One command for both, `generate_textured.py` | Working | about 11 minutes |
| ComfyUI nodes, `--remove-background`, Windows | Not tested | |

## A second picture from behind

Upstream paints from one picture, so the model has to invent the back. This fork accepts a picture of the back as well:

```sh
python generate_texture.py front.png output.glb textured/ --model weights/tex-bf16 --back-image back.png
```

![A barber chair painted from one and from two pictures](assets/back-image.jpg)

Mean difference from the original base colour, seen from three directions behind the chair: 63 of 255 with one picture (seven seeds, 34 to 81)
and 26 with two (five seeds, 22 to 29). From the front it is 22 in both cases. The picture shows seed 42. This is a single object, so take it
as an example, not as a benchmark.

* The pictures do not have to be exactly opposite. The camera directions are found by comparing outlines and are printed.
* In every step the model is asked once per picture. Each part of the surface follows the picture that faces it, with a soft change in between.
* If both pictures show the same side, the run stops with an error. If the outlines do not clearly tell
  front from back, as with a simple symmetric chair, you get a warning instead. Then look at the result.
* Small print, such as the text on a label, stays unreadable, and the colour can shift a little: the black leather above came out dark blue.
* Without `--back-image` the output is byte for byte the same as before.

The chair is [Barber Shop Chair 01](https://polyhaven.com/a/BarberShopChair_01) from Poly Haven (CC0).

## Leather or wood that comes out as metal

`--material-guidance 3` (default 1.5) makes the model follow the picture more closely for metal and roughness. Mean error against the original
maps, out of 255:

| | Barber chair, 4 runs | [School chair](https://polyhaven.com/a/SchoolChair_01), 2 runs |
|---|---|---|
| Metal | 105 → 87 | 5.2 → 4.7 |
| Roughness | 52 → 61 | 51 → 45 |
| Base colour | 34 → 35 | 25 → 25 |

Metal got better in all six runs, the base colour slightly worse in five of them, so the default is unchanged. A back picture helps more: on the barber chair the
metal error fell from 123 (five seeds) to 62 (five seeds).

## System use

Measured on an RX 9070 XT (16 GB, 304 W limit), Ryzen 5 7500F, 16 GB of system memory and
32 GB of swap. All runs use the default settings and include loading.

| | Geometry, 600,000 faces | Geometry, `--max-faces 80000` | Textures, 80,000 to 150,000 faces |
|---|---|---|---|
| Time | 466 to 478 s | 473 to 476 s | 116 to 135 s |
| Peak card memory | 14.2 to 15.8 GB | 13.5 GB | 14.4 GB |
| Lowest free system memory | 7.6 to 8.0 GB | 7.7 to 8.0 GB | 10.6 to 11.6 GB |
| Highest swap use | 4.2 to 5.7 GB | 5.4 to 6.2 GB | 0.2 to 1.4 GB |
| Card load, average | 84 to 86 % | 83 to 84 % | 51 to 59 % |
| Board power, average | 255 W | 256 W | 190 W |
| Highest edge / hot spot temperature | 62 / 88 °C | 62 / 88 °C | 62 / 86 °C |
| Energy | 33 to 34 Wh | 33 Wh | 6 Wh |

* Peak card memory includes blocks that PyTorch keeps cached. The card is nearly full, so close other programs that use it.
* Averaged over 10 seconds the board power stays at or below the 304 W limit. Single readings of the sensor go above 400 W.
* The 30-step detail stage takes 355 s of the 478 s, the coarse stage 50 s, decoding 15 s.
* System memory fills up while the weights load. That is why the swap setting under "Lost pages" matters.

## Comparison with NVIDIA

Textures: two chairs from the public [kandinsky3d-eval](https://github.com/mvp18/kandinsky3d-eval) set were painted on an
NVIDIA A100 with the original code (PyTorch 2.7.1). The RX 9070 XT then started from the noise and the encoded inputs recorded
on the A100, so only the arithmetic differs.

| Difference between the cards | Office chair | Dining chair |
|---|---|---|
| Output of each of the 28 transformer blocks, first step | 0.5 to 1.2 % | 0.5 to 1.1 % |
| Latents after 20 steps | 2.8 % | 1.5 % |
| Base colour of the six views, mean | 0.20 of 255 | 0.07 of 255 |
| Roughness and metallic of the six views, mean | 0.40 of 255 | 0.18 of 255 |

* This is the size of 16-bit rounding: against a 32-bit CPU reference one transformer step is off by 1.27 % on the card
  and by 1.22 % with 16-bit arithmetic on the CPU. For the office chair the network was also run in 32-bit for all 20 steps:
  the latents of the RX 9070 XT are 4.2 % away from that result, those of the A100 5.4 %.
* Speckles in the roughness and metallic maps, and cloth painted as metal, appear on both cards in the same places.
* The same `--seed` gives different noise in PyTorch 2.7 and 2.15, so equal seeds do not give equal pictures across versions.
* Sampling 20 steps with encoding and decoding took 77 s, against 33 to 38 s on the A100.
  The 30-step detail stage of the geometry took 356 s, against 204 s on the A100.

Geometry: an object made from the same photo with the same seed on an A100 and on the RX 9070 XT differs by 0.28 % of its length
on average. Two seeds on the RX 9070 XT differ by 0.35 %. Both meshes are closed.

## What was changed

| Part | Change |
|---|---|
| `ops/curope` | The `kandi` attention kernel is NVIDIA assembly (tensor cores), so it is left out. Attention uses PyTorch SDPA. |
| `runtime/flash_attn_backend.py` | RDNA 4 reports compute capability (12, 0), the same number as an RTX 50 card, which selected the NVIDIA kernel. ROCm is now checked first. |
| `ops/libmesh/vec_math.h` | New. HIP vector types already have operators, so `cutil_math.h` clashes with them. On ROCm this small header replaces it. |
| lane masks | 64-bit masks for the cross-lane instructions, as HIP requires. |
| `cuda::atomic_ref` | libcu++ is not available on ROCm. Compiler atomics do the same relaxed load and store. |
| `ops/decode_ops.py` | Triton has `popc` and `ffs` only in its CUDA library. ROCm gets plain integer forms; CUDA keeps its own. |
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

### Lost pages

While checking this port, a traced run came back with old data in 59 % to 83 % of the pages of five tensors. The
computation was right, and there was no error. For copies above 64 KiB ROCm maps the program's own memory into the card. On
the tested kernels (Ubuntu 7.0.0-48 and 7.0.0-56) the pages the card writes are not marked as changed, so a page that still has a
copy in the swap file can be dropped and read back with its old content. This needs a system that swaps, which a
16 GB machine does while the weights are loading.

`env_rocm.sh`, the package and `generate_texture.py` set `GPU_PINNED_MIN_XFER_SIZE=1048576`, which makes ROCm copy through its own buffer.
ROCm reads the setting once, at the first use of the card. If your own script calls something like `torch.cuda.is_available()`
before it imports `kandinsky3d`, source `env_rocm.sh` or set the variable yourself first.
`tests/rocm_download_check.py` provokes the problem on purpose: on Ubuntu 7.0.0-56, 795 of 800 copies were wrong without
the setting and none of 800 with it. The setting makes large copies slower (1 GB from the card: 6 instead of 38 GB/s,
to the card: 19 instead of 39 GB/s). The run times above include it. The same may affect other PyTorch programs on ROCm. The kernel bug is tracked in
[drm/amd#6003](https://gitlab.freedesktop.org/drm/amd/-/issues/6003).

## Checks

`tests/rocm_ops_check.py` runs the native kernels three times each and compares them with CPU references.
`tests/rocm_triton_check.py` does the same for the Triton kernels, attention and the sparse convolution. `tests/rocm_upload_check.py` and
`tests/rocm_offload_check.py` cover the staged copy, `tests/rocm_large_check.py` looks for wrong results in very large
matrix products and sorts. `tests/back_image_check.py` covers the camera search of `--back-image`. None of them needs weights.

On an NVIDIA RTX 4060 the native kernels give output identical to the original code in all 38 saved results, and the Triton check passes.
The generation pipeline itself was not run on that card.

Comparing the RTX 4060 with the RX 9070 XT: all mesh, voxel, nearest-neighbour and
ray kernels give identical output on both cards. RMS norm, layer norm and SwiGLU differ in the last bit of about 0.01 % of values.
The point attention of the field decoder differs by at most 0.000013.

`tests/rocm_attention_check.py` compares the attention kernel for RDNA 1 and 2 with an exact result, `tests/image_decoder_check.py`
the texture decoder in strips with the usual way, and `tests/compact_check.py` the int8 weights. `--small` shortens the first two checks for emulated cards.

## Limits

* Only GPUs with 32-lane waves (RDNA). Vega and Instinct (`gfx9`) use 64 lanes; the installer and the kernel build stop there.
* Tested on one card, an RX 9070 XT (`gfx1201`), on Ubuntu 26.04. Reports from other cards are welcome.
* The ComfyUI nodes and `--remove-background` have not been tested.
* Textures need Blender 4.1. Blender 4.5 renders no surface normals here, and the run stops with a message.

## License

Apache License 2.0, as upstream; `kandinsky3d/ops/libmesh/cutil_math.h` keeps its NVIDIA notice and is not compiled on ROCm.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The weights and DINOv3 have their own licenses.
