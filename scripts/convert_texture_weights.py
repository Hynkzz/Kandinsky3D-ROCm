"""python scripts/convert_texture_weights.py OUTPUT_DIR [HUB_ID_OR_DIR]

Write a bfloat16 copy of the texture model (about 13 GB instead of 26 GB). The pipeline runs in
bfloat16 anyway. With the smaller copy the weights stay file backed, so a machine with 16 GB of
system memory does not have to convert them in memory on every start.
Use it with: python generate_texture.py image.png mesh.glb OUTPUT --model OUTPUT_DIR
"""
import json
from pathlib import Path
import shutil
import sys

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
import torch


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    target = Path(sys.argv[1])
    source = Path(sys.argv[2] if len(sys.argv) == 3 else "ai-forever/Kandinsky3D-tex")
    source = source if source.is_dir() else Path(snapshot_download(str(source)))
    for path in sorted(p for p in source.rglob("*") if p.is_file() and ".cache" not in p.parts):
        out = target / path.relative_to(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix != ".safetensors":
            shutil.copyfile(path, out)
            continue
        with safe_open(path, "pt") as weights:
            tensors = {}
            for name in weights.keys():
                tensor = weights.get_tensor(name)
                tensors[name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
        save_file(tensors, out, metadata={"format": "pt"})
        print(f"{out}: {len(tensors)} tensors, {out.stat().st_size >> 20} MB", flush=True)
    for index in target.rglob("*.safetensors.index.json"):
        data = json.loads(index.read_text(encoding="utf-8"))
        data.setdefault("metadata", {})["total_size"] = sum(
            (index.parent / name).stat().st_size for name in set(data["weight_map"].values()))
        index.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Done: {target}")


if __name__ == "__main__":
    main()
