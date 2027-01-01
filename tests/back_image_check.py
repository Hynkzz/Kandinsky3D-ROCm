"""Checks the camera search of --back-image on a simple chair. Needs a GPU, no weights and no Blender."""

import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kandinsky3d.reference_view import back_weights, find_views  # noqa: E402
from kandinsky3d.texture_projection import blender_normalized_geometry  # noqa: E402


def box(size, center):
    return trimesh.creation.box(extents=size, transform=trimesh.transformations.translation_matrix(center))


def picture(vertices, faces, azimuth, elevation, distance=2.3):
    """Outline of the mesh as an RGBA image, drawn triangle by triangle."""
    a, e = np.radians(azimuth), np.radians(elevation)
    toward = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0])
    zoom = 300 * distance / (distance - vertices @ toward)
    points = np.stack([256 + vertices @ right * zoom, 256 - vertices @ np.cross(toward, right) * zoom], axis=1)
    image = Image.new("RGBA", (512, 512))
    draw = ImageDraw.Draw(image)
    for triangle in points[faces]:
        draw.polygon([tuple(p) for p in triangle], fill=(128, 128, 128, 255))
    return image


parts = [box((.5, .05, .5), (0, .45, 0)), box((.5, .55, .05), (0, .75, -.225)), box((.05, .2, .4), (.225, .55, 0))]
parts += [box((.05, .45, .05), (x, .225, z)) for x in (-.2, .2) for z in (-.2, .2)]
chair = trimesh.util.concatenate(parts)
vertices = blender_normalized_geometry(chair)[0]
bad = 0
for azimuth in range(0, 360, 60):
    wanted = (azimuth, azimuth + 180)
    views = find_views(chair, *(picture(vertices, chair.faces, a, 12) for a in wanted), "cuda")
    found = [np.degrees(np.arctan2(d[1], d[0])) % 360 for d, _ in views]
    ok = all(abs((f - w + 180) % 360 - 180) <= 10 for f, w in zip(found, wanted))
    bad += not ok
    print("ok " if ok else "BAD", f"front from {azimuth}, found {found[0]:.0f} and {found[1]:.0f}")
try:
    find_views(chair, picture(vertices, chair.faces, 300, 12), picture(vertices, chair.faces, 300, 30), "cuda")
    bad += 1
    print("BAD two pictures of the same side were accepted")
except ValueError:
    print("ok  two pictures of the same side are refused")
item = {"depth": np.ones((1, 3)), "position": np.array([[[-1., 0, 0], [0, 0, 0], [1, 0, 0]]])}
share = back_weights([item], np.array([1., 0, 0]), np.array([-1., 0, 0]))[0][0, 0]
ok = np.allclose(share, [1, .5, 0])
bad += not ok
print("ok " if ok else "BAD", "share of the back picture:", share.tolist())
sys.exit(bool(bad))
