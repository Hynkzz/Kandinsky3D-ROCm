"""Generate a textured GLB from a single image, or from a front and a back image.

Runs generate.py and generate_texture.py one after the other. Each one is its own process,
so the card and the system memory are free again before the second model loads.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from PIL import Image

ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, help="RGBA image with transparent background, or RGB with --remove-background.")
    parser.add_argument("output", type=Path, help="Output GLB path. The untextured mesh is kept beside it as NAME_mesh.glb.")
    parser.add_argument("--back-image", type=Path, help="Optional second picture of the same object, taken from behind.")
    parser.add_argument("--max-faces", type=int, default=100_000, help="Face count of the model (default: 100000).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remove-background", action="store_true", help="Cut the object out of RGB images first.")
    parser.add_argument("--geo-model", default="ai-forever/Kandinsky3D-geo", help="Hub ID or local directory.")
    parser.add_argument("--tex-model", default="ai-forever/Kandinsky3D-tex", help="Hub ID or local directory.")
    parser.add_argument("--dino", help="Optional DINO encoder ID or local directory.")
    parser.add_argument("--blender", type=Path, help="Optional Blender executable; otherwise BLENDER_PATH or PATH.")
    parser.add_argument("--offload", choices=("model", "sequential", "none"), default="model",
                        help="Model placement while texturing.")
    parser.add_argument("--weights", choices=("auto", "full", "int8"), default="auto",
                        help="Texture model weights; auto takes int8 if the full model does not fit on the card.")
    parser.add_argument("--steps", type=int, help="Steps of the detail stage (default: 30). Fewer are faster and less exact.")
    parser.add_argument("--material-guidance", type=float,
                        help="Guidance for metal and roughness (default: 1.5). Try 3 if other materials come out as metal.")
    return parser


def has_alpha(parser: argparse.ArgumentParser, path: Path, remove_background: bool) -> bool:
    if not path.is_file():
        parser.error(f"image not found: {path}")
    with Image.open(path) as image:
        alpha = image.mode == "RGBA"
    if not alpha and not remove_background:
        parser.error(f"{path} has no transparent background; cut the object out or pass --remove-background")
    return alpha


def run(script: str, *arguments) -> None:
    start = time.time()
    subprocess.run([sys.executable, str(ROOT / script), *map(str, arguments)], check=True)
    print(f"{script} took {time.time() - start:.0f} s", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Find mistakes now and not after the minutes the geometry takes.
    if args.max_faces <= 0:
        parser.error("--max-faces must be a positive integer")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be a positive integer")
    front_alpha = has_alpha(parser, args.image, args.remove_background)
    if args.back_image:
        has_alpha(parser, args.back_image, args.remove_background)
    from kandinsky3d.rendering.blender import resolve_blender

    try:
        blender = resolve_blender(str(args.blender) if args.blender else None)
    except FileNotFoundError as error:
        parser.error(str(error))

    output = args.output.expanduser().resolve().with_suffix(".glb")
    mesh = output.with_name(f"{output.stem}_mesh.glb")
    output.parent.mkdir(parents=True, exist_ok=True)
    options = ["--dino", args.dino] if args.dino else []
    if args.steps is not None:
        options += ["--steps", args.steps]
    if args.remove_background and not front_alpha:
        options.append("--remove-background")
    run("generate.py", args.image, mesh, "--model", args.geo_model, "--max-faces", args.max_faces,
        "--seed", args.seed, *options)

    options = ["--back-image", args.back_image] if args.back_image else []
    if args.material_guidance is not None:
        options += ["--material-guidance", args.material_guidance]
    if args.remove_background:
        options.append("--remove-background")
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        try:
            run("generate_texture.py", args.image, mesh, folder, "--model", args.tex_model, "--blender", blender,
                "--offload", args.offload, "--weights", args.weights, "--seed", args.seed, *options)
        except subprocess.CalledProcessError as error:
            sys.exit(f"Texturing failed (code {error.returncode}). The untextured mesh is saved: {mesh}")
        shutil.move(Path(folder) / "textured_mesh.glb", output)
    print(f"Textured model saved to: {output}")


if __name__ == "__main__":
    main()
