"""Preview images (isometric screenshot and mesh views) and GLB export."""
from __future__ import annotations

import functools
import io
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from . import blocks as blocklib
from .scad import Meshes

BG_COLOR = (30, 30, 30)
PAD = 12
LABEL_COLOR = (220, 220, 220)
LIGHT_DIR = np.array([-0.5, -0.5, 1.0], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def palette_colours(palette: list[str]) -> np.ndarray:
    """The colour of every palette entry (n, 3); air is the background."""
    return np.array(
        [BG_COLOR if n == 0 or b == blocklib.AIR else blocklib.block_color(b) for n, b in enumerate(palette)],
        dtype=np.float32,
    )


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


_AO_NEIGHBOURS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                  (-1, -1, 0.5), (-1, 1, 0.5), (1, -1, 0.5), (1, 1, 0.5)]  # (da, db, weight)


def render_view(
    grid: np.ndarray,
    palette_rgb: np.ndarray,
    proj_axis: int,
    reverse_proj: bool = False,
) -> np.ndarray:
    """Renders a single orthographic view of shape (H, W, 3), one pixel per cell. Farther cells are
    darker, and so is a cell next to cells that stand in front of it (ambient occlusion, as with the
    game's smooth lighting), so relief shows in the flat views."""
    v = np.moveaxis(grid, proj_axis, -1)
    if reverse_proj:
        v = v[:, :, ::-1]

    D = v.shape[-1]
    solid = v > 0
    has_solid = np.any(solid, axis=-1)
    first_idx = np.argmax(solid, axis=-1)
    block_val = np.take_along_axis(v, first_idx[..., None], axis=-1).squeeze(-1)

    depth = np.where(has_solid, first_idx.astype(np.float32), np.inf)
    padded = np.pad(depth, 1, constant_values=np.inf)
    occlusion = np.zeros(depth.shape, dtype=np.float32)
    for da, db, w in _AO_NEIGHBOURS:
        nb = padded[1 + da : 1 + da + depth.shape[0], 1 + db : 1 + db + depth.shape[1]]
        with np.errstate(invalid="ignore"):  # air next to air: inf - inf, counted as 0
            diff = np.nan_to_num(depth - nb, nan=0.0, neginf=0.0, posinf=0.0)
        occlusion += w * np.clip(diff, 0, 3) / 3
    shade = (1.0 - 0.6 * (first_idx.astype(np.float32) / max(D - 1, 1))) * np.clip(1.0 - 0.09 * occlusion, 0.45, 1.0)

    base_rgb = palette_rgb[block_val]
    shaded_rgb = base_rgb * shade[..., None]
    clipped_rgb = np.clip(np.round(shaded_rgb), 0, 255).astype(np.uint8)

    bg_color = np.array([30, 30, 30], dtype=np.uint8)
    view_rgb = np.where(has_solid[..., None], clipped_rgb, bg_color)

    # Transpose (A, B) to (B, A) and flip rows so up in image is +z (for top: +y)
    view_2d = np.transpose(view_rgb, (1, 0, 2))[::-1, :, :]

    return view_2d


def orthographic(grid: np.ndarray, palette: list[str]) -> Image.Image:
    """Three orthographic views (front, side, top) side by side."""
    palette_rgb = palette_colours(palette)
    front_px = render_view(grid, palette_rgb, proj_axis=1, reverse_proj=False)
    side_px = render_view(grid, palette_rgb, proj_axis=0, reverse_proj=True)
    top_px = render_view(grid, palette_rgb, proj_axis=2, reverse_proj=True)

    cell = max(4, min(16, 400 // max(grid.shape)))  # px per block: small builds drawn bigger
    views = [np.repeat(np.repeat(v, cell, axis=0), cell, axis=1) for v in (front_px, side_px, top_px)]
    pad = 12
    max_h = max(v.shape[0] for v in views)
    canvas_h = max_h + 2 * pad
    canvas_w = sum(v.shape[1] for v in views) + pad * (len(views) + 1)
    canvas = np.full((canvas_h, canvas_w, 3), 30, dtype=np.uint8)

    x = pad
    for v in views:
        h, w = v.shape[:2]
        y = pad + (max_h - h) // 2
        canvas[y : y + h, x : x + w] = v
        x += w + pad

    return Image.fromarray(canvas)


def _text_height(draw: ImageDraw.ImageDraw, text: str) -> int:
    bbox = draw.textbbox((0, 0), text)
    return bbox[3] - bbox[1]


def _shape_mask(block_id: str) -> np.ndarray | None:
    """(2, 2, 2) bool mask over a cell's sub-cells [dx, dy, dz] for a slab or stairs; None for a full block.

    States are in design space: north = +Y, east = +X. Missing states default to a bottom slab or
    bottom stairs facing north.
    """
    base = blocklib.base_id(block_id)
    is_slab, is_stairs = base.endswith("_slab"), base.endswith("_stairs")
    if not (is_slab or is_stairs):
        return None
    states = blocklib.states(block_id)
    mask = np.zeros((2, 2, 2), dtype=bool)
    if is_slab:
        kind = states.get("type")
        if kind == "double":
            mask[:] = True
        else:
            mask[:, :, 1 if kind == "top" else 0] = True
        return mask
    top = states.get("half") == "top"
    mask[:, :, 1 if top else 0] = True
    side = mask[:, :, 0 if top else 1]  # the half-height step on the facing side
    facing = states.get("facing")
    if facing == "south":
        side[:, 0] = True
    elif facing == "east":
        side[1, :] = True
    elif facing == "west":
        side[0, :] = True
    else:
        side[:, 1] = True
    return mask


def _upsample_shapes(grid: np.ndarray, palette: list[str]) -> np.ndarray | None:
    """Grid at 2x resolution where slabs and stairs keep their shape; None if the grid has none."""
    shaped = np.zeros(256, dtype=bool)
    keep = np.ones((256, 2, 2, 2), dtype=bool)
    for i, block_id in enumerate(palette[:256]):
        mask = _shape_mask(block_id)
        if mask is not None:
            shaped[i] = True
            keep[i] = mask
    xs, ys, zs = np.nonzero(shaped[grid])
    if len(xs) == 0:
        return None
    big = grid.repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)
    vals = grid[xs, ys, zs]
    for dx in range(2):
        for dy in range(2):
            for dz in range(2):
                gone = ~keep[vals, dx, dy, dz]
                big[2 * xs[gone] + dx, 2 * ys[gone] + dy, 2 * zs[gone] + dz] = 0
    return big


# Corners of a cube's three visible faces around its front bottom corner (u right, v down), in units of the cell size.
_FACES = {
    "top": ((0, -1), (1, -1.5), (0, -2), (-1, -1.5)),
    "left": ((0, 0), (-1, -0.5), (-1, -1.5), (0, -1)),
    "front": ((0, 0), (1, -0.5), (1, -1.5), (0, -1)),
}
_SHADE = {"top": 1.0, "left": 0.8, "front": 0.65}
_OUTLINE_SHADE = 0.5
_PIXELS_AT_ONCE = 4_000_000  # caps the memory while drawing


@functools.lru_cache(maxsize=512)
def _face_sprite(face: str, s: float, fu: float, fv: float, outline: bool, half: bool, corner: int) -> np.ndarray:
    """The pixels of one face as rows (du, dv, is outline), relative to the whole part of its position;
    fu and fv are the fractions. On a 2x grid (half) only the edges on whole-block borders are outlined:
    corner says which corner of the face is the block's corner."""
    pad = int(2 * s) + 2
    img = Image.new("L", (2 * pad + 1, 2 * pad + 1), 0)
    draw = ImageDraw.Draw(img)
    poly = [(pad + fu + u * s, pad + fv + v * s) for u, v in _FACES[face]]
    draw.polygon(poly, fill=1, outline=2 if outline and not half else 1)
    if outline and half:
        draw.line([poly[corner - 1], poly[corner], poly[(corner + 1) % 4]], fill=2)
    pixels = np.asarray(img)
    dv, du = np.nonzero(pixels)
    return np.stack([du - pad, dv - pad, pixels[dv, du] == 2], axis=1)


def _render_blocks_view(grid: np.ndarray, palette_rgb: np.ndarray, s: float, half: bool = False) -> Image.Image:
    """Render a single 2:1 dimetric view of a block grid.

    half: the grid is a 2x upsample from _upsample_shapes (s is the size of a sub-cell).
    """
    X, Y, Z = grid.shape
    if X == 0 or Y == 0 or Z == 0:
        return Image.new("RGB", (1, 1), BG_COLOR)

    solid = np.pad(grid > 0, 1)
    here = solid[1:-1, 1:-1, 1:-1]
    visible = {
        "top": here & ~solid[1:-1, 1:-1, 2:],
        "left": here & ~solid[:-2, 1:-1, 1:-1],
        "front": here & ~solid[1:-1, :-2, 1:-1],
    }
    width = max(1, int(math.ceil((X + Y) * s))) + 1
    height = max(1, int(math.ceil((0.5 * (X + Y) + Z) * s))) + 1
    outline = s * (2 if half else 1) >= 4

    # Every visible face: which pixels it covers, in which of the colours below, and how near it is.
    colours = np.concatenate(
        [np.clip(np.rint(palette_rgb * shade), 0, 255) for shade in (*_SHADE.values(), _OUTLINE_SHADE)]
        + [np.array([BG_COLOR])]
    ).astype(np.uint8)
    n = len(palette_rgb)
    corners = np.array([0, 1, 3, 2])  # by 2 * (b & 1) + (a & 1), a and b being the face's two axes
    order, sprite_of, pos, colour = [], [], [], []
    sprites: list[np.ndarray] = []
    for f, (face, mask) in enumerate(visible.items()):
        x, y, z = np.nonzero(mask)
        if len(x) == 0:
            continue
        u = (x - y + Y) * s
        v = (0.5 * (X + Y) + Z) * s - ((x + y) * 0.5 + z) * s
        a, b = {"top": (x, y), "left": (y, z), "front": (x, z)}[face]
        corner = corners[2 * (b & 1) + (a & 1)] if half else np.zeros(len(x), dtype=int)
        iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
        # Positions are whole quarters of a pixel, so there are at most 64 different sprites.
        kind = ((u - iu) * 4).astype(int) * 16 + ((v - iv) * 4).astype(int) * 4 + corner
        used = np.flatnonzero(np.bincount(kind, minlength=64))
        number = np.zeros(64, dtype=int)
        number[used] = len(sprites) + np.arange(len(used))
        sprite_of.append(number[kind])
        sprites += [_face_sprite(face, s, k // 16 / 4, k // 4 % 4 / 4, outline, half, k % 4) for k in used.tolist()]
        pos.append(iv * width + iu)
        colour.append(grid[x, y, z].astype(int) + f * n)
        order.append((z - x - y) * 3 + f)  # nearer cells later; one cell's faces in this order
    if not order:
        return Image.new("RGB", (width, height), BG_COLOR)

    drawn = np.argsort(np.concatenate(order), kind="stable")
    sprite_of, pos, colour = (np.concatenate(q)[drawn] for q in (sprite_of, pos, colour))
    most = max(len(sprite) for sprite in sprites)
    size = width * height
    # Sprites as equal rows of pixel offsets, filled up with offsets that land on a spare pixel at the end.
    offsets = np.full((len(sprites), most), 2 * size)
    lines = np.zeros((len(sprites), most), dtype=bool)
    for i, sprite in enumerate(sprites):
        offsets[i, : len(sprite)] = sprite[:, 1] * width + sprite[:, 0]
        lines[i, : len(sprite)] = sprite[:, 2] != 0
    canvas = np.full(size + 1, 4 * n)
    step = max(1, _PIXELS_AT_ONCE // most)
    for i in range(0, len(pos), step):
        kind, c = sprite_of[i : i + step], colour[i : i + step, None]
        pixels = np.minimum(pos[i : i + step, None] + offsets[kind], size)
        canvas[pixels] = np.where(lines[kind], c % n + 3 * n, c)  # a pixel drawn twice keeps the last face
    return Image.fromarray(colours[canvas[:size]].reshape(height, width, 3))


def blocks_png(grid: np.ndarray, palette: list[str]) -> bytes:
    """Render isometric (front-left, back-right) and orthographic views to PNG."""
    if grid.ndim != 3:
        raise ValueError(f"Expected 3D grid, got shape {grid.shape}")

    X, Y, Z = grid.shape
    span_u = max(X + Y, 1)
    span_v = max(0.5 * (X + Y) + Z, 1.0)
    s = max(1, min(int(800 / span_u), int(800 / span_v)))

    palette_rgb = palette_colours(palette)

    # Slabs and stairs: draw from a 2x grid at half the pixel size. Too small to show at s == 1.
    big = _upsample_shapes(grid, palette) if s >= 2 else None
    if big is None:
        view_fl = _render_blocks_view(grid, palette_rgb, s)
        view_br = _render_blocks_view(grid[::-1, ::-1, :], palette_rgb, s)
    else:
        view_fl = _render_blocks_view(big, palette_rgb, s / 2, half=True)
        view_br = _render_blocks_view(big[::-1, ::-1, :], palette_rgb, s / 2, half=True)

    strip_img = orthographic(grid, palette)

    top_w = PAD + view_fl.width + PAD + view_br.width + PAD
    avail_w = top_w - 2 * PAD
    if strip_img.width > avail_w:
        scale = avail_w / strip_img.width
        new_h = max(1, int(round(strip_img.height * scale)))
        strip_img = strip_img.resize((avail_w, new_h), Image.Resampling.BILINEAR)

    dummy = Image.new("RGB", (1, 1))
    d = ImageDraw.Draw(dummy)
    label_h = _text_height(d, "front-left")
    label_gap = 4

    label1_y = PAD
    img1_y = label1_y + label_h + label_gap
    top_h = max(view_fl.height, view_br.height)

    label2_y = img1_y + top_h + PAD
    img2_y = label2_y + label_h + label_gap
    sheet_h = img2_y + strip_img.height + PAD
    sheet_w = top_w

    canvas = Image.new("RGB", (sheet_w, sheet_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    x1 = PAD
    x2 = PAD + view_fl.width + PAD
    draw.text((x1, label1_y), "front-left", fill=LABEL_COLOR)
    draw.text((x2, label1_y), "back-right", fill=LABEL_COLOR)
    canvas.paste(view_fl, (x1, img1_y))
    canvas.paste(view_br, (x2, img1_y))

    x3 = PAD
    draw.text((x3, label2_y), "front / side / top", fill=LABEL_COLOR)
    canvas.paste(strip_img, (x3, img2_y))

    return _png(canvas)


def _render_mesh_view(
    tris: np.ndarray,
    base_colors: np.ndarray,
    s: float,
) -> Image.Image:
    """Render a single dimetric view of 3D triangles."""
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(e1, e2)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    normals = normals / norm

    dot_c = normals[:, 0] + normals[:, 1] - normals[:, 2]
    facing = dot_c < -1e-6
    if not np.any(facing):
        return Image.new("RGB", (1, 1), BG_COLOR)

    f_tris = tris[facing]
    f_normals = normals[facing]
    f_colors = base_colors[facing]

    u_proj = (f_tris[:, :, 0] - f_tris[:, :, 1]) * s
    v_proj = -((f_tris[:, :, 0] + f_tris[:, :, 1]) * 0.5 + f_tris[:, :, 2]) * s

    min_u = np.min(u_proj)
    max_u = np.max(u_proj)
    min_v = np.min(v_proj)
    max_v = np.max(v_proj)

    offset_u = -min_u
    offset_v = -min_v

    u_screen = u_proj + offset_u
    v_screen = v_proj + offset_v

    view_w = max(1, int(math.ceil(max_u - min_u))) + 1
    view_h = max(1, int(math.ceil(max_v - min_v))) + 1

    centroids = np.mean(f_tris, axis=1)
    depths = centroids[:, 0] + centroids[:, 1] - centroids[:, 2]
    order = np.argsort(-depths)

    n_dot_l = np.sum(f_normals * LIGHT_DIR, axis=1)
    shades = 0.35 + 0.65 * np.maximum(0.0, n_dot_l)
    lit_colors = np.clip(np.round(f_colors * shades[:, None]), 0, 255).astype(np.uint8)

    img = Image.new("RGB", (view_w, view_h), BG_COLOR)
    draw = ImageDraw.Draw(img)

    for idx in order:
        pts = [(u_screen[idx, k], v_screen[idx, k]) for k in range(3)]
        col = (int(lit_colors[idx, 0]), int(lit_colors[idx, 1]), int(lit_colors[idx, 2]))
        draw.polygon(pts, fill=col)

    return img


def mesh_png(meshes: Meshes, blocks: dict[str, str]) -> bytes:
    """Render the meshes from front-left and back-right to PNG, each part in its block's colour."""
    parts = [part for part in blocks if part in meshes]
    loaded_tris = [meshes[part] for part in parts]
    loaded_colors = [
        np.tile(np.array(blocklib.block_color(blocks[part]), dtype=np.float32), (len(meshes[part]), 1)) for part in parts
    ]

    dummy = Image.new("RGB", (1, 1))
    d = ImageDraw.Draw(dummy)
    label_h = _text_height(d, "mesh front-left")
    label_gap = 4

    if not loaded_tris:
        canvas = Image.new("RGB", (400, 200), BG_COLOR)
        draw = ImageDraw.Draw(canvas)
        draw.text((PAD, PAD), "mesh front-left", fill=LABEL_COLOR)
        draw.text((200 + PAD, PAD), "mesh back-right", fill=LABEL_COLOR)
        return _png(canvas)

    all_tris = np.vstack(loaded_tris)
    all_colors = np.vstack(loaded_colors)

    all_verts = all_tris.reshape(-1, 3)
    min_b = np.min(all_verts, axis=0)
    max_b = np.max(all_verts, axis=0)
    center = (min_b + max_b) / 2.0
    cx, cy = center[0], center[1]

    tris_fl = all_tris
    tris_br = np.copy(all_tris)
    tris_br[:, :, 0] = 2.0 * cx - all_tris[:, :, 0]
    tris_br[:, :, 1] = 2.0 * cy - all_tris[:, :, 1]

    verts_fl = tris_fl.reshape(-1, 3)
    u_fl = verts_fl[:, 0] - verts_fl[:, 1]
    v_fl = -(0.5 * (verts_fl[:, 0] + verts_fl[:, 1]) + verts_fl[:, 2])
    span_u_fl = np.max(u_fl) - np.min(u_fl)
    span_v_fl = np.max(v_fl) - np.min(v_fl)

    verts_br = tris_br.reshape(-1, 3)
    u_br = verts_br[:, 0] - verts_br[:, 1]
    v_br = -(0.5 * (verts_br[:, 0] + verts_br[:, 1]) + verts_br[:, 2])
    span_u_br = np.max(u_br) - np.min(u_br)
    span_v_br = np.max(v_br) - np.min(v_br)

    span_u = max(span_u_fl, span_u_br, 1e-6)
    span_v = max(span_v_fl, span_v_br, 1e-6)
    s = min(800.0 / span_u, 800.0 / span_v)

    view_fl = _render_mesh_view(tris_fl, all_colors, s)
    view_br = _render_mesh_view(tris_br, all_colors, s)

    sheet_w = PAD + view_fl.width + PAD + view_br.width + PAD
    top_h = max(view_fl.height, view_br.height)
    sheet_h = PAD + label_h + label_gap + top_h + PAD

    canvas = Image.new("RGB", (sheet_w, sheet_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    x1 = PAD
    x2 = PAD + view_fl.width + PAD
    label_y = PAD
    img_y = label_y + label_h + label_gap

    draw.text((x1, label_y), "mesh front-left", fill=LABEL_COLOR)
    draw.text((x2, label_y), "mesh back-right", fill=LABEL_COLOR)
    canvas.paste(view_fl, (x1, img_y))
    canvas.paste(view_br, (x2, img_y))

    return _png(canvas)


def export_glb(meshes: Meshes, blocks: dict[str, str], path: Path) -> None:
    """Export the parts as a coloured glTF scene in GLB format."""
    scene = trimesh.Scene()
    for part, block in blocks.items():
        if part in meshes:
            tris = meshes[part]
            mesh = trimesh.Trimesh(tris.reshape(-1, 3), np.arange(3 * len(tris)).reshape(-1, 3))  # merges the corners
            colour = np.array([*blocklib.block_color(block), 255], dtype=np.uint8)
            mesh.visual.vertex_colors = np.tile(colour, (len(mesh.vertices), 1))
            scene.add_geometry(mesh, node_name=part, geom_name=part)
    path.write_bytes(scene.export(file_type="glb"))
