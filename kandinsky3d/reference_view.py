"""Find where a picture was taken from, and share the surface between two pictures."""

import warnings

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from .texture_projection import blender_normalized_geometry

GRID = 96


def _outline(x, y, grid):
    """Filled outline of a point set on a small grid, framed by its bounding box."""
    low_x, high_x, low_y, high_y = x.min(), x.max(), y.min(), y.max()
    scale = (grid - 6) / torch.maximum(high_x - low_x, high_y - low_y)
    column = ((x - (low_x + high_x) / 2) * scale + grid / 2).long().clamp(0, grid - 1)
    row = ((y - (low_y + high_y) / 2) * scale + grid / 2).long().clamp(0, grid - 1)
    cells = torch.zeros(grid * grid, device=x.device)
    cells[row * grid + column] = 1
    cells = F.max_pool2d(cells.view(1, 1, grid, grid), 3, 1, 1)
    return -F.max_pool2d(-cells, 3, 1, 1)[0, 0] > 0


def _overlap(points, target, azimuth, elevation, distances):
    """Best overlap of the two outlines for one camera direction, in degrees."""
    a, e = np.radians(azimuth), np.radians(elevation)
    right = points.new_tensor([-np.sin(a), np.cos(a), 0])
    toward = points.new_tensor([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    x, y, z = points @ right, points @ torch.linalg.cross(toward, right), points @ toward
    best = 0.0
    for distance in distances:
        zoom = distance / (distance - z)
        outline = _outline(x * zoom, -y * zoom, len(target))
        best = max(best, ((outline & target).sum() / (outline | target).sum()).item())
    return best


def _candidates(points, image, count=6):
    """The most likely (overlap, azimuth, elevation) of an RGBA image, one per side of the mesh."""
    row, column = np.nonzero(np.asarray(image.convert("RGBA"))[..., 3] > 128)
    row, column = (torch.as_tensor(v, dtype=torch.float32, device=points.device) for v in (row, column))
    target = _outline(column, row, GRID)
    coarse = [max((_overlap(points, target, a, e, (1.3, 1.8, 3.0, 50.0)), a, e) for e in range(-10, 41, 5))
              for a in range(0, 360, 5)]
    peaks = [c for i, c in enumerate(coarse) if c[0] >= max(coarse[i - 1][0], coarse[(i + 1) % len(coarse)][0])]
    # Opposite sides of a symmetric object differ little: compare the best ones again in finer steps.
    target = _outline(column, row, 2 * GRID)
    distances = (1.2, 1.4, 1.6, 1.9, 2.3, 2.8, 3.5, 5.0, 10.0, 50.0)
    return [max((_overlap(points, target, a + i, e + j, distances), a + i, e + j)
                for i in (-3, 0, 3) for j in (-3, 0, 3)) for _, a, e in sorted(peaks, reverse=True)[:count]]


def find_views(mesh, front, back, device):
    """Camera directions of a front and a back picture relative to the mesh, and their outline overlaps.

    Only the outlines are compared. The two pictures are solved together, at least 90 degrees apart.
    """
    solid = trimesh.Trimesh(blender_normalized_geometry(mesh)[0], mesh.faces, process=False)
    points = torch.as_tensor(trimesh.sample.sample_surface(solid, 120_000, seed=0)[0], dtype=torch.float32, device=device)
    first, second = _candidates(points, front), _candidates(points, back)
    opposite = lambda a, b: abs((a[1] - b[1] + 180) % 360 - 180) >= 90
    pairs = [(f[0] + b[0], f, b) for f in first for b in second if opposite(f, b)]
    # Above zero if one picture alone would rather sit on the side of the other one.
    conflict = max(first)[0] + max(second)[0] - max(pairs)[0] if pairs else 1.0
    if conflict > 0.05:
        raise ValueError("The front and the back image seem to show the same side of the object.")
    swapped = max((pair[0] for pair in pairs if opposite(pair[1], max(pairs)[1])), default=0)
    if conflict > 0 or max(pairs)[0] - swapped < 0.04:
        warnings.warn("The outlines do not clearly tell the front of this object from its back. "
                      "Check that the two images show opposite sides and ended up in the right places.")
    views = []
    for overlap, azimuth, elevation in max(pairs)[1:]:
        a, e = np.radians(azimuth), np.radians(elevation)
        views.append((np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]), overlap))
    return views


def back_weights(rendered, front, back, blend=0.15):
    """How much every pixel of the six views follows the back image: 0 in front, 1 behind.

    The change runs through the middle of the object, across the line between the two cameras.
    """
    axis = np.asarray(back) - np.asarray(front)
    axis = axis / np.linalg.norm(axis)
    surfaces = [item["depth"] > 0 for item in rendered]
    along = [item["position"] @ axis for item in rendered]
    values = np.concatenate([a[s] for a, s in zip(along, surfaces)])
    low, high = values.min(), values.max()
    weights = []
    for value, surface in zip(along, surfaces):
        ramp = np.clip(((value - low) / (high - low) - 0.5) / (2 * blend) + 0.5, 0, 1)
        ramp = np.where(surface, ramp * ramp * (3 - 2 * ramp), 0)
        weights.append(np.stack([ramp, surface]).astype(np.float32))
    return weights
