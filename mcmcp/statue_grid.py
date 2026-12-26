"""Mesh (.glb) -> Minecraft block grid, for !statue.

Voxelizes a textured or untextured 3D model into a block grid, maps surface
colours to Minecraft blocks, and provides utilities for colour checks.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import trimesh

from . import blocks as blocklib, build, colours, config, preview, statue_eyes
from .errors import BuildError

SURFACE_SPACING = 0.3  # blocks between surface samples, so every bit of surface lands in a block
NEAR = 0.02            # a piece this close to the body (share of its size) belongs to it
BIG_PIECE = 0.1        # a piece with this share of the biggest one's surface always stays
MIN_AREA = 0.05        # a block holds at least this much surface (square blocks); less only grazes a corner


def surface_samples(tris: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points spread evenly over triangles (n, 3, 3), at most about `spacing` apart, sharp tips included, and
    at least one each. Returns (triangle index, barycentric coordinates (k, 3), the area each point stands for).
    The triangle a, b, c lies on its longest edge a-b (x along it, y = 0 there and 1 at c) and is cut into
    strips along that edge. Each strip is cut into columns, with a point halfway up each column."""
    edges = np.linalg.norm(np.roll(tris, -1, axis=1) - tris, axis=2)
    order = (edges.argmax(axis=1)[:, None] + np.arange(3)) % 3
    a, b, c = np.moveaxis(np.take_along_axis(tris, order[:, :, None], axis=1), 1, 0)
    length = np.maximum(edges.max(axis=1), 1e-12)
    height = np.linalg.norm(np.cross(b - a, c - a), axis=1) / length
    foot = np.clip(np.einsum("ij,ij->i", b - a, c - a) / length, 0, length)  # the x of c

    rows = np.maximum(1, np.ceil(height / spacing)).astype(np.int64)
    tri = np.repeat(np.arange(len(tris)), rows)
    low = (np.arange(len(tri)) - np.repeat(np.cumsum(rows) - rows, rows)) / rows[tri]
    width = (1 - low) * length[tri]  # of the strip at its lower side
    steps = np.maximum(1, np.ceil(width / spacing)).astype(np.int64)
    row = np.repeat(np.arange(len(tri)), steps)
    tri, low, width = tri[row], low[row], (width / steps)[row]
    x = foot[tri] * low + (np.arange(len(row)) - np.repeat(np.cumsum(steps) - steps, steps) + 0.5) * width
    # A column ends at the next strip or where the triangle does.
    side = np.minimum(x / np.maximum(foot[tri], 1e-12), (length[tri] - x) / np.maximum(length[tri] - foot[tri], 1e-12))
    high = np.clip(side, low, low + 1 / rows[tri])
    y = (low + high) / 2
    u = (x - foot[tri] * y) / length[tri]
    bary = np.empty((len(tri), 3))
    np.put_along_axis(bary, order[tri], np.stack([1 - u - y, u, y], axis=1), axis=1)
    area = (high - low) * width
    area *= (length * height / 2 / np.maximum(np.bincount(tri, area, len(tris)), 1e-12))[tri]  # exact in total
    return tri, bary, area


def _load_parts(glb: Path | str) -> list[trimesh.Trimesh]:
    """The meshes of a .glb file in their place in the scene, Z up."""
    try:
        scene = trimesh.load(str(glb), force="scene")
    except Exception as e:
        raise BuildError(f"Couldn't read the mesh: {e}") from e
    turn = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])  # Y-up -> Z-up
    parts = []
    for name in scene.graph.nodes_geometry:
        matrix, geometry = scene.graph[name]
        part = scene.geometry[geometry]
        if isinstance(part, trimesh.Trimesh) and len(part.faces):
            part = part.copy()
            part.apply_transform(turn @ matrix)
            parts.append(part)
    if not parts:
        raise BuildError("No solid geometry in the mesh")
    return parts


def _drop_specks(parts: list[trimesh.Trimesh]) -> None:
    """Removes stray specks. The body is the piece with the most surface and every piece that touches it
    or a piece of it (by their bounds, within NEAR of its size); of the rest only big pieces stay.
    Pieces = vertices joined by edges, with the seams between them welded."""
    starts = np.cumsum([0] + [len(p.vertices) for p in parts])
    welded = trimesh.Trimesh(
        np.vstack([p.vertices for p in parts]),
        np.vstack([p.faces + start for p, start in zip(parts, starts)]),
        process=False,
    )
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    piece_of = trimesh.graph.connected_component_labels(welded.edges_unique, node_count=len(welded.vertices))
    count = piece_of.max() + 1
    if count == 1:
        return
    piece = piece_of[welded.faces[:, 0]]
    area = np.bincount(piece, welded.area_faces, count)
    lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(lo, piece_of, welded.vertices)
    np.maximum.at(hi, piece_of, welded.vertices)

    keep = area >= max(area.max() * BIG_PIECE, 1e-12)
    keep[area.argmax()] = True
    margin = (hi[keep].max(axis=0) - lo[keep].min(axis=0)).max() * NEAR
    new = keep
    while new.any():
        body_lo, body_hi = lo[keep].min(axis=0) - margin, hi[keep].max(axis=0) + margin
        new = ~keep & np.all((hi >= body_lo) & (lo <= body_hi), axis=1)
        keep = keep | new
    ends = np.cumsum([len(p.faces) for p in parts])
    for part, mask in zip(parts, np.split(keep[piece], ends[:-1])):
        if not mask.all():
            part.update_faces(mask)
            part.remove_unreferenced_vertices()


def glb_to_grid(
    glb: Path | str,
    limits: tuple[int, int, int],
    height: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Turns a .glb mesh into a block grid (the build.voxelize format: uint8, 0 = air,
    palette[0] == "minecraft:air").
    - Small pieces away from the body (stray specks) are dropped.
    - glTF Y-up becomes Z-up, so the glTF front (+Z) is the build's front (-Y).
    - One uniform scale: `height` blocks tall (default config.STATUE_HEIGHT), capped by limits.
    - Every bit of surface becomes a block, then enclosed space is filled, so thin open
      surfaces (cloth, ribbons, staffs) and meshes that aren't watertight still come out solid.
      Fully see-through parts of a texture (around hair, lace) are left out; glass is built.
    - Each block gets the closest block colour to the average of the surface in it. Blocks that nobody can
      see are all the most common block, which places much faster.
      A mesh without texture or colours is all white concrete.
    - With config.STATUE_EYES, statue_eyes paints the eyes it finds on the front (sharper than the average).
    Raises BuildError if the file can't be read or has no geometry."""
    parts = _load_parts(glb)
    _drop_specks(parts)
    parts = [p for p in parts if len(p.faces)]
    lo = np.min([p.bounds[0] for p in parts], axis=0)
    extent = np.maximum(np.max([p.bounds[1] for p in parts], axis=0) - lo, 1e-9)
    scale = min((height or config.STATUE_HEIGHT) / extent[2], *(np.asarray(limits) / extent))
    for part in parts:
        part.apply_translation(-lo)
        part.apply_scale(scale)

    points, rgb, areas, coloured = [], [], [], False
    for part in parts:
        tri, bary, area = surface_samples(part.triangles, SURFACE_SPACING)
        rgba = statue_eyes.surface_colours(part, tri, bary)
        coloured |= rgba is not None
        if rgba is None:
            rgba = np.full((len(tri), 4), 255, np.uint8)
        seen = rgba[:, 3] > 0
        points.append(np.einsum("ij,ijk->ik", bary[seen], part.triangles[tri[seen]]))
        rgb.append(rgba[seen, :3])
        areas.append(area[seen])
    points, rgb, areas = np.concatenate(points), np.concatenate(rgb), np.concatenate(areas)
    if len(points) == 0:
        raise BuildError("The mesh is completely see-through")

    dims = np.clip(np.ceil(extent * scale - 1e-6).astype(int), 1, limits)
    cells = np.ravel_multi_index(np.clip(points.astype(int), 0, dims - 1).T, dims)
    area = np.bincount(cells, areas, int(np.prod(dims)))
    solid = area.reshape(dims) >= min(MIN_AREA, area.max())
    filled = ndimage.binary_fill_holes(solid)
    if not coloured:
        return filled.astype(np.uint8), ["minecraft:air", "minecraft:white_concrete"]

    visible = build.exposed(filled)  # always cells with surface: filled ones are closed in
    at = np.flatnonzero(visible)
    mean = np.stack([np.bincount(cells, areas * rgb[:, i], area.size)[at] for i in range(3)], axis=1) / area[at, None]
    ids, labs = blocklib.common_blocks()
    index = colours.nearest_rgb(mean, labs)
    used, value = np.unique(index, return_inverse=True)
    grid = np.where(filled, np.uint8(np.bincount(value.ravel()).argmax() + 1), np.uint8(0))
    grid[visible] = value.ravel() + 1
    palette = ["minecraft:air"] + [ids[i] for i in used]
    if config.STATUE_EYES:
        grid, palette, _ = statue_eyes.paint_eyes(grid, palette, parts)
    return grid, palette


def block_lines(grid: np.ndarray, palette: list[str]) -> list[str]:
    """Summary of the visible blocks: count and height range (10th-90th percentile of z), most first."""
    grid = np.where(build.exposed(grid > 0), grid, 0)
    Z = grid.shape[2] if grid.ndim == 3 else 1
    denom = max(Z - 1, 1)
    items: list[tuple[int, str]] = []
    for i in range(1, len(palette)):
        pts = np.argwhere(grid == i)
        n = len(pts)
        if n == 0:
            continue
        lo, hi = np.percentile(pts[:, 2], [10, 90]) / denom * 100
        items.append((n, f"{palette[i]}: {n} blocks, height {lo:.0f}-{hi:.0f}%"))
    items.sort(key=lambda t: (-t[0], t[1]))
    return [text for _, text in items]


def apply_swaps(palette: list[str], swaps: dict[str, str]) -> tuple[list[str], int]:
    """Replace block IDs in palette based on swaps dictionary.

    A swap applies only if:
    - old id is in palette (and not at index 0)
    - new id is in blocks.common_blocks()
    - not blocklib.is_banned(new_id)

    Returns (new_palette, count_of_applied_swaps).
    """
    if not palette:
        return [], 0
    if not swaps:
        return list(palette), 0

    allowed = blocklib.common_blocks()[0]
    valid_swaps: dict[str, str] = {}
    for old_id, new_id in swaps.items():
        if not isinstance(old_id, str) or not isinstance(new_id, str):
            continue
        if old_id not in palette[1:]:
            continue
        if new_id not in allowed:
            continue
        if blocklib.is_banned(new_id):
            continue
        valid_swaps[old_id] = new_id

    new_palette = [palette[0]] + [valid_swaps.get(b, b) for b in palette[1:]]
    return new_palette, len(valid_swaps)


def views_png(grid: np.ndarray, palette: list[str]) -> bytes:
    """Render front, side, and back views side by side as PNG bytes for colour check."""
    if grid.ndim != 3:
        raise ValueError(f"Expected 3D grid, got shape {grid.shape}")

    pal_rgb = np.array(
        [[30, 30, 30]] + [blocklib.block_color(b) for b in palette[1:]],
        dtype=np.float32,
    )
    views = []
    # front (as the image), side, back
    for ax, rev, flip in ((1, False, False), (0, True, False), (1, True, True)):
        v = preview.render_view(grid, pal_rgb, ax, rev)
        views.append(v[:, ::-1] if flip else v)

    H = max(v.shape[0] for v in views)
    cell = 6
    W = sum(v.shape[1] for v in views) * cell + 40
    canvas = Image.new("RGB", (W, H * cell), (30, 30, 30))
    x = 0
    for v in views:
        im = Image.fromarray(v).resize((v.shape[1] * cell, v.shape[0] * cell), Image.NEAREST)
        canvas.paste(im, (x, H * cell - im.height))
        x += im.width + 20

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()
