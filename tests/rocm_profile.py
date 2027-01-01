"""python tests/rocm_profile.py LATENTS.pt [--dino DIR] [--model DIR] : where the time goes while a shape is made (ten to twenty minutes).

Needs the shape model. LATENTS.pt holds the saved latents of one chair, so only the parts of interest run: the rough
decoder twice (the first time includes compiling), one step of the detail model, the detail decoder and the clean-up.
Prints functions, times and the card, and nothing about the person or the files on the computer.
"""
import argparse
import cProfile
import os
import pstats
import time
from pathlib import Path

os.environ["CUDA_LAUNCH_BLOCKING"] = os.environ["HIP_LAUNCH_BLOCKING"] = "1"   # every function waits for its own kernels

import psutil  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from kandinsky3d import Kandinsky3DGeometryPipeline  # noqa: E402
from kandinsky3d.mesh_processor import finalize_detail_mesh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Stop(Exception):
    pass


def profiled(title, run, lines=22):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    profile, start = cProfile.Profile(), time.time()
    out = profile.runcall(run)
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    print(f"\n== {title}: {time.time() - start:.1f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, reserved "
          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GB, card free {free / 2**30:.1f} GB, system memory free {psutil.virtual_memory().available / 2**30:.1f} GB")
    stats = pstats.Stats(profile).stats
    print("   own s  total s    calls  function")
    for (file, line, name), (_, calls, own, whole, _) in sorted(stats.items(), key=lambda item: -item[1][2])[:lines]:
        print(f"{own:8.2f} {whole:8.2f} {calls:8d}  {Path(file).name + ':' + str(line) + ' ' if line else ''}{name}"[:150])
    return out


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("latents")
    parser.add_argument("--dino")
    parser.add_argument("--model", default="ai-forever/Kandinsky3D-geo")
    args = parser.parse_args()
    device = torch.device("cuda")
    saved = {name: value.to(device, torch.float32) for name, value in torch.load(args.latents).items()}
    start = time.time()
    pipe = Kandinsky3DGeometryPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, **({"dino_model_id": args.dino} if args.dino else {}))
    pipe.set_progress_bar_config(disable=True)
    print(f"{torch.cuda.get_device_name()}, models loaded in {time.time() - start:.0f} s")

    conditions, encode = [], pipe.encode_image

    def encode_and_keep(*inputs):
        conditions.append(encode(*inputs))
        return conditions[-1]

    def stop(*_, **__):
        raise Stop

    pipe.encode_image, pipe.sample_coarse = encode_and_keep, stop
    with Image.open(ROOT / "assets/rocm/chair.png") as image:
        try:
            pipe(image.convert("RGBA"), seed=42)
        except Stop:
            pass

    profiled("rough decoder, first time", lambda: pipe.decode_coarse(saved["coarse"]), 14)
    vertices, faces = profiled("rough decoder, second time", lambda: pipe.decode_coarse(saved["coarse"]))
    profiled("anchors", lambda: pipe.prepare_detail_points(vertices, faces), 8)
    del vertices, faces
    print(f"\ndetail model: {'int8' if pipe._stage_plan(pipe.transformer)[1] else 'full'} weights")
    profiled("one step of the detail model, two passes", lambda: pipe.sample_detail(conditions[0], saved["anchors"], num_inference_steps=1))
    vertices, faces = profiled("detail decoder", lambda: pipe._decode_detail_vae(saved["detail"], saved["anchors"]), 30)
    profiled("clean-up of the surface", lambda: finalize_detail_mesh(vertices, faces, postprocess=pipe.postprocess))


if __name__ == "__main__":
    main()
