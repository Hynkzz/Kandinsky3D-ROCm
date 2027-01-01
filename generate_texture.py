#!/usr/bin/env python3
# Modified for AMD ROCm support in 2027, see README_ROCM.md
"""Texture a mesh using a Kandinsky3D texture model.

Example:
    python generate_texture.py ./reference.png ./input_mesh.glb ./outputs/textured \
        --model /path/to/texture-snapshot
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import warnings

# ROCm reads this once, at the first call that touches the card. See "Lost pages" in README_ROCM.md.
os.environ.setdefault("GPU_PINNED_MIN_XFER_SIZE", "1048576")

import torch
import trimesh
from PIL import Image


LARGE_MESH_FACE_WARNING = 150_000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="RGBA reference image, or RGB with --remove-background.")
    parser.add_argument("mesh", type=Path, help="Input mesh (GLB/GLTF/OBJ/PLY...).")
    parser.add_argument("--back-image", type=Path, default=None,
                        help="Optional second picture of the same object, taken from behind.")
    parser.add_argument("output", type=Path, help="Directory where textured_mesh.glb will be saved.")
    parser.add_argument(
        "--model",
        default="ai-forever/Kandinsky3D-tex",
        help="Hub ID or local texture snapshot directory (default: ai-forever/Kandinsky3D-tex).",
    )
    parser.add_argument("--blender", type=Path, default=None,
                        help="Optional Blender executable; otherwise use BLENDER_PATH or PATH.")
    parser.add_argument("--remove-background", action="store_true",
                        help="Run the pinned RMBG model on RGB input before texturing.")
    parser.add_argument("--offload", choices=("model", "sequential", "none"), default="model",
                        help="Model placement strategy. Sequential uses less VRAM but runs slower.")
    parser.add_argument("--weights", choices=("auto", "full", "int8"), default="auto",
                        help="int8 halves the texture model (12 to 6 GB) and changes colours by about 1 of 255. "
                             "auto: int8 if the full model does not fit on the card.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Repeatable result. Without it every run uses new random noise.")
    parser.add_argument("--material-guidance", type=float, default=None,
                        help="Guidance for metal and roughness (default: 1.5). Try 3 if other materials come out as metal.")
    return parser


def prepare_conditioning_image(image: Image.Image, *, remove_background: bool,
                               background_remover=None) -> Image.Image:
    """Preserve RGBA alpha, or explicitly remove the background from RGB input."""
    if image.mode != "RGBA":
        if not remove_background:
            raise ValueError(
                "Texture conditioning expects an RGBA image with a supplied alpha mask; "
                "pass --remove-background for RGB input."
            )
        if background_remover is None:
            raise ValueError("RGB background removal requires an RMBG background remover")
        image = background_remover(image.convert("RGB"))
    return image.convert("RGBA")


# Memory the texture model needs besides its weights; on smaller cards part of its blocks comes from system memory.
TEXTURE_WORKSPACE = 3 << 29


def configure_weights(pipe, weights: str, *, gpu_id: int = 0) -> None:
    from kandinsky3d.utils.compact import compact_linears, slow_bfloat16
    from kandinsky3d.utils.torch_utils import cuda_workspace, module_size

    device = torch.device("cuda", gpu_id)
    fits = module_size(pipe.transformer) + TEXTURE_WORKSPACE <= cuda_workspace(device)
    # RX 5000 and 6000 are also faster this way, because int8 layers avoid their slow bfloat16 products
    if weights == "int8" or (weights == "auto" and (not fits or slow_bfloat16(device))):
        print("Texture model: int8 weights")
        compact_linears(pipe.transformer)


def configure_offload(pipe, mode: str, *, gpu_id: int = 0) -> None:
    if mode == "model":
        # Diffusers' own offloading keeps the texture model on the card while the image decoder runs.
        from kandinsky3d.utils.torch_utils import enable_staged_model_offload

        enable_staged_model_offload(pipe, gpu_id, workspace=TEXTURE_WORKSPACE)
    elif mode == "sequential":
        pipe.enable_sequential_cpu_offload(gpu_id=gpu_id)
    elif mode == "none":
        pipe.to("cuda")
    else:
        raise ValueError(f"Unknown offload mode: {mode}")


def warn_if_mesh_large(face_count: int) -> None:
    if face_count > LARGE_MESH_FACE_WARNING:
        warnings.warn(
            f"Input mesh has {face_count:,} faces. UV preparation may be slow; "
            "generate a lower-face-count mesh with generate.py --max-faces. "
            "The texture pipeline will preserve this mesh topology.",
            RuntimeWarning,
            stacklevel=2,
        )


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    elif isinstance(loaded, trimesh.Scene):
        mesh = loaded.to_geometry()
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError(f"No triangle mesh geometry found in {path}")
    else:
        raise TypeError(f"Unsupported mesh object from {path}: {type(loaded).__name__}")
    if not len(mesh.vertices) or not len(mesh.faces):
        raise ValueError(f"Mesh has no vertices or faces: {path}")
    return mesh


def _load_background_remover(device: str):
    from kandinsky3d.background_removal import (
        RMBGBackgroundRemover,
        RMBG_MODEL_ID,
        RMBG_REVISION,
    )

    return RMBGBackgroundRemover.from_pretrained(
        RMBG_MODEL_ID,
        revision=RMBG_REVISION,
        device=device,
        trust_remote_code=True,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    image_path = args.image.expanduser().resolve()
    mesh_path = args.mesh.expanduser().resolve()
    model_id = os.path.expanduser(args.model)
    output_dir = args.output.expanduser().resolve()
    blender_path = args.blender.expanduser().resolve() if args.blender else None

    inputs = [("Image", image_path), ("Mesh", mesh_path)]
    if args.back_image:
        inputs.append(("Back image", args.back_image.expanduser().resolve()))
    for label, path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for texture generation")
    if blender_path is not None:
        if not blender_path.is_file() or not os.access(blender_path, os.X_OK):
            raise FileNotFoundError(f"Blender executable not found or not executable: {blender_path}")
        os.environ["BLENDER_PATH"] = str(blender_path)

    with Image.open(image_path) as source:
        image = source.copy()
    back_image = None
    if args.back_image:
        with Image.open(args.back_image.expanduser()) as source:
            back_image = source.copy()
    background_remover = None
    if args.remove_background and any(i is not None and i.mode != "RGBA" for i in (image, back_image)):
        remover_device = "cuda" if torch.cuda.is_available() else "cpu"
        background_remover = _load_background_remover(remover_device)
    image = prepare_conditioning_image(
        image, remove_background=args.remove_background, background_remover=background_remover,
    )
    if back_image is not None:
        back_image = prepare_conditioning_image(
            back_image, remove_background=args.remove_background, background_remover=background_remover,
        )
    if background_remover is not None:
        background_remover.model.to("cpu")
        del background_remover
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    mesh = load_mesh(mesh_path)
    warn_if_mesh_large(len(mesh.faces))

    from kandinsky3d.pipelines.kandinsky3d_texture import Kandinsky3DTexturePipeline

    pipe = Kandinsky3DTexturePipeline.from_pretrained(
        model_id, torch_dtype=torch.bfloat16,
    )
    configure_weights(pipe, args.weights)
    configure_offload(pipe, args.offload)

    generator = None
    if args.seed is not None:
        torch.manual_seed(args.seed)  # the image encoder draws from the global generator
        generator = torch.Generator("cpu").manual_seed(args.seed)
    textured = pipe(image, mesh, back_image=back_image, material_guidance_scale=args.material_guidance,
                    generator=generator)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "textured_mesh.glb"
    textured.mesh.export(str(output_path), file_type="glb")
    print(f"Saved textured mesh: {output_path}")


if __name__ == "__main__":
    main()
