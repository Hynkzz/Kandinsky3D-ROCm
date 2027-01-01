"""Generate a GLB mesh from a single image."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image",
        help="Input RGBA image with transparent background, or RGB image with --remove-background",
    )
    parser.add_argument("output", help="Output GLB path")
    parser.add_argument(
        "--model",
        default="ai-forever/Kandinsky3D-geo",
        help="Hub ID or local geometry snapshot directory (default: ai-forever/Kandinsky3D-geo)",
    )
    parser.add_argument("--dino", help="Optional DINO encoder ID or local snapshot directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-faces",
        type=int,
        default=None,
        help="Override the pipeline face limit and simplify the output mesh to this target.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Steps of the detail stage, which takes most of the time (default: 30). Fewer are faster and less exact.",
    )
    parser.add_argument(
        "--weights",
        choices=("auto", "full", "int8"),
        default="auto",
        help="Weights of the shape models; auto takes int8 if the full model does not fit on the card.",
    )
    parser.add_argument(
        "--remove-background",
        action="store_true",
        help="Run the pinned RMBG model on RGB input before geometry generation.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_faces is not None and args.max_faces <= 0:
        parser.error("--max-faces must be a positive integer")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be a positive integer")

    from kandinsky3d import Kandinsky3DGeometryPipeline
    import torch
    from PIL import Image

    options = {"dino_model_id": args.dino} if args.dino else {}
    pipe = Kandinsky3DGeometryPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, **options
    )
    pipe.transformer_weights = args.weights
    if args.max_faces is not None:
        pipe.postprocess["n_faces"] = args.max_faces
    with Image.open(args.image) as source:
        image = source.convert("RGB" if args.remove_background else "RGBA")
        mesh = pipe(
            image, seed=args.seed, num_inference_steps=args.steps, remove_background=args.remove_background
        ).meshes[0]
    output_path = Path(args.output)
    if not output_path.suffix:
        output_path = output_path.with_suffix(".glb")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="glb")
    print(f"Mesh saved to: {output_path}")
    print(f"{len(mesh.faces)} faces, peak card memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
