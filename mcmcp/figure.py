"""Posing, face stamping, colour mapping, and review previews for figure builds."""
from __future__ import annotations

import functools
import io
import logging
import math
import re
from typing import Any, NamedTuple

import numpy as np
from PIL import Image, ImageDraw
from trimesh.transformations import rotation_matrix as rot

from . import blocks as blocklib, build, colours, preview, voxel
from .scad import Meshes

logger = logging.getLogger("mcmcp")

_COLOURS = [
    "white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
    "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black",
]

# colors.py candidates WITHOUT "obsidian" (dark navy must not match obsidian)
CANDIDATES: list[str] = (
    [f"{c}_concrete" for c in _COLOURS]
    + [f"{c}_wool" for c in _COLOURS]
    + [f"{c}_terracotta" for c in _COLOURS]
    + ["terracotta"]
    + [
        "quartz_block", "smooth_quartz", "calcite", "snow_block",
        "sandstone", "smooth_sandstone", "red_sandstone", "smooth_red_sandstone", "end_stone",
        "oak_planks", "spruce_planks", "birch_planks", "jungle_planks", "acacia_planks",
        "dark_oak_planks", "mangrove_planks", "cherry_planks", "bamboo_planks", "crimson_planks", "warped_planks",
        "stone", "smooth_stone", "andesite", "polished_andesite", "diorite", "polished_diorite",
        "granite", "polished_granite", "deepslate", "polished_deepslate", "blackstone", "polished_blackstone",
        "tuff", "polished_tuff", "stone_bricks", "bricks", "mud_bricks", "packed_mud", "clay",
        "nether_bricks", "red_nether_bricks", "iron_block", "gold_block", "waxed_copper_block",
        "waxed_exposed_copper", "waxed_weathered_copper", "waxed_oxidized_copper",
        "lapis_block", "diamond_block", "emerald_block", "amethyst_block", "prismarine",
        "prismarine_bricks", "dark_prismarine", "purpur_block", "packed_ice", "blue_ice",
        "moss_block", "honeycomb_block", "nether_wart_block", "warped_wart_block",
    ]
)

TURN: dict[str, int] = {
    "front": 0,
    "slight": 20,
    "three-quarter": 45,
    "side": 90,
    "three-quarter back": 135,
    "back": 180,
}

LEAN: dict[str, int] = {
    "none": 0,
    "slight": 10,
    "strong": 20,
}



@functools.cache
def _candidates() -> tuple[list[str], np.ndarray]:
    """The CANDIDATES that have a known colour, with their CIELAB colours."""
    table = blocklib.colour_table()
    ids = ["minecraft:" + b for b in CANDIDATES if "minecraft:" + b in table]
    return ids, colours.rgb_to_lab(np.array([table[b] for b in ids]))


@functools.cache
def nearest(hex_colour: str) -> str:
    """Find the CANDIDATES block whose average texture colour is closest to hex_colour (CIEDE2000)."""
    h = hex_colour.lstrip("#")
    ids, labs = _candidates()
    return ids[int(colours.nearest_rgb(np.array([[int(h[i : i + 2], 16) for i in (0, 2, 4)]]), labs)[0])]


def apply_colors(data: dict, blocks: dict[str, str]) -> None:
    """Apply colors from parsed JSON data to blocks dict in-place."""
    if not isinstance(data, dict):
        return
    colors = data.get("colors")
    if not isinstance(colors, dict):
        return
    for part, colour in colors.items():
        if part in blocks and isinstance(colour, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", colour):
            try:
                old = blocks[part]
                new = nearest(colour)
                blocks[part] = new
                logger.info("Colour %s: %s %s -> %s", part, colour, old, new)
            except Exception:
                pass


class Posed(NamedTuple):
    heads: list[str]           # the head parts, or all parts when the pose names none
    centre: np.ndarray | None  # the posed face centre (design coordinates), None without a face
    tilt: float                # head tilt in degrees (0 without a pose)
    head_R: np.ndarray         # 3x3 rotation the head went through (identity without a pose)

    def scaled(self, scale: float, origin: np.ndarray) -> Posed:
        """The same after build.fit scaled the meshes down from origin."""
        if self.centre is None or scale == 1.0:
            return self
        return self._replace(centre=origin + scale * (self.centre - origin))


def degrees(value: Any, table: dict[str, int], what: str) -> float:
    """A pose word (or a number of degrees) as degrees; unknown words are 0."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if value in table:
        return float(table[value])
    logger.warning("pose %s: unknown %r, using 0", what, value)
    return 0.0


def sign(side: Any, what: str) -> int:
    """+1 for 'right', -1 for 'left'."""
    if side in ("right", "left"):
        return 1 if side == "right" else -1
    if side is not None:
        logger.warning("pose %s: unknown side %r, using right", what, side)
    return 1


def pose_meshes(
    meshes: Meshes,
    pose: dict,
    face_centre: Any = None,
) -> tuple[Meshes, Posed]:
    """The meshes turned, leaned and tilted as the pose dict says, and where that puts the head."""
    meshes = dict(meshes)
    body = pose.get("body") or {}
    head = pose.get("head") or {}
    head_parts_req = pose.get("head_parts") or []
    heads = [p for p in head_parts_req if p in meshes]
    for p in head_parts_req:
        if p not in meshes:
            logger.warning("pose: head part %r has no mesh, ignored", p)

    lo, hi = build.bounds(meshes)
    ground0 = lo[2]
    body_yaw = sign(body.get("toward"), "body.toward") * degrees(body.get("turn"), TURN, "body.turn")
    head_yaw = sign(head.get("toward"), "head.toward") * degrees(head.get("turn"), TURN, "head.turn")
    lean = sign(body.get("lean_toward"), "body.lean_toward") * degrees(body.get("lean"), LEAN, "body.lean")
    tilt = sign(head.get("tilt_toward"), "head.tilt_toward") * degrees(head.get("tilt"), LEAN, "head.tilt")
    rel = (head_yaw - body_yaw + 180) % 360 - 180
    if rel == -180:
        rel = 180.0
    if abs(rel) > 120:
        logger.warning("pose: the head is turned %.0f degrees from the body", rel)

    Z, Y = [0, 0, 1], [0, 1, 0]

    def apply(M: np.ndarray, names: list[str]) -> None:
        for n in names:
            meshes[n] = meshes[n] @ M[:3, :3].T + M[:3, 3]

    def move(M: np.ndarray, p: np.ndarray | list[float]) -> np.ndarray:
        return (M @ [*p, 1])[:3]

    if heads:
        hlo, hhi = build.bounds({n: meshes[n] for n in heads})
        neck = np.array(pose.get("neck") or [(hlo[0] + hhi[0]) / 2, (hlo[1] + hhi[1]) / 2, hlo[2]], dtype=float)
    else:
        neck = np.zeros(3)

    centre = None if face_centre is None else np.array(face_centre, dtype=float)
    M1 = rot(math.radians(body_yaw), Z, (lo + hi) / 2)
    apply(M1, list(meshes))
    neck1 = move(M1, neck)
    head_Ms = [M1]  # the transforms the head went through, in order
    if heads:
        M2 = rot(math.radians(rel), Z, neck1)
        apply(M2, heads)
        head_Ms.append(M2)
    lo2, hi2 = build.bounds(meshes)
    M3 = rot(math.radians(lean), Y, [(lo2[0] + hi2[0]) / 2, (lo2[1] + hi2[1]) / 2, lo2[2]])
    apply(M3, list(meshes))
    head_Ms.append(M3)
    if heads:
        M4 = rot(math.radians(tilt - lean), Y, move(M3, neck1))
        apply(M4, heads)
        head_Ms.append(M4)
    dz = ground0 - build.bounds(meshes)[0][2]
    meshes = {name: m + [0, 0, dz] for name, m in meshes.items()}
    if centre is not None:
        for M in head_Ms:
            centre = move(M, centre)
        centre[2] += dz

    logger.info(
        "pose: body yaw %.0f lean %.0f, head yaw %.0f (rel %.0f) tilt %.0f, neck %s, head parts %s",
        body_yaw,
        lean,
        head_yaw,
        rel,
        tilt,
        np.round(neck, 1).tolist(),
        heads,
    )
    head_R = np.linalg.multi_dot(head_Ms[::-1])[:3, :3] if len(head_Ms) > 1 else head_Ms[0][:3, :3]
    return meshes, Posed(heads or list(meshes), centre, tilt, head_R)


def pose_parts(meshes: Meshes, pose: dict | None, face: dict | None) -> tuple[Meshes, Posed]:
    """The posed meshes (the same ones without a pose) and where the head and its face are."""
    centre = None
    if isinstance(face, dict):
        c = face.get("center")
        if isinstance(c, (list, tuple)) and len(c) == 3:
            try:
                centre = np.array([float(x) for x in c])
            except (ValueError, TypeError):
                centre = None
    if pose:
        return pose_meshes(meshes, pose, face_centre=centre)
    return meshes, Posed(heads=list(meshes), centre=centre, tilt=0.0, head_R=np.eye(3))


def paint_face(
    grid: np.ndarray,
    palette: list[str],
    offset: np.ndarray | tuple[int, int, int] | list[int],
    scale: float,
    face: dict,
    posed: Posed,
    meshes: Meshes,
) -> list[tuple[int, int, int, str]]:
    """Stamp the face grid on the frontmost head voxels around the posed face centre. meshes, scale and
    posed are the design's after build.fit. Changes grid and palette; returns the painted cells."""
    if (
        not isinstance(face, dict)
        or not isinstance(posed, Posed)
        or posed.centre is None
    ):
        logger.warning("face: invalid face data or missing posed face centre")
        return []

    rows = face.get("rows")
    key = face.get("key")
    if (
        not isinstance(rows, list)
        or len(rows) == 0
        or not all(isinstance(r, str) for r in rows)
        or not isinstance(key, dict)
    ):
        logger.warning("face: missing or invalid rows/key")
        return []

    ids: dict[str, str] = {}
    for ch, val in key.items():
        if not (isinstance(ch, str) and len(ch) == 1 and isinstance(val, str)):
            logger.warning("face: invalid key entry %r: %r, skipped", ch, val)
            continue
        if re.fullmatch(r"#[0-9a-fA-F]{6}", val):
            ids[ch] = nearest(val)
        elif re.fullmatch(r"(minecraft:)?[a-z0-9_]+", val):
            ids[ch] = val if val.startswith("minecraft:") else f"minecraft:{val}"
        else:
            logger.warning("face: invalid key value %r for %r, skipped", val, ch)

    W = max(len(r) for r in rows)
    H = len(rows)
    if W == 0:
        logger.warning("face: rows are empty")
        return []
    rows_padded = [r.ljust(W, ".") for r in rows]

    centre = posed.centre
    R = posed.head_R
    cx, cy, cz = centre
    phi = math.radians(posed.tilt)
    n = R @ np.array([0.0, -1.0, 0.0])
    a = R @ np.array([1.0, 0.0, 0.0])
    b = R @ np.array([0.0, 0.0, 1.0])
    attached = n[1] < -0.5
    inv = np.linalg.inv([[a[0], b[0]], [a[2], b[2]]]) if attached else None
    w = math.ceil(math.hypot(W, H) / 2 * max(1.0, scale)) + 2

    cells = []  # (i, j, k, block id, gap)
    off_0, off_1, off_2 = int(offset[0]), int(offset[1]), int(offset[2])
    for X in range(math.floor(cx - w), math.ceil(cx + w) + 1):
        for Z in range(math.floor(cz - w), math.ceil(cz + w) + 1):
            i, k = X - off_0, Z - off_2
            if not (0 <= i < grid.shape[0] and 0 <= k < grid.shape[2]):
                continue
            dX, dZ = X + 0.5 - cx, Z + 0.5 - cz
            if attached:
                u, v = inv @ [dX, dZ]
            else:
                u = dX * math.cos(phi) - dZ * math.sin(phi)
                v = dX * math.sin(phi) + dZ * math.cos(phi)
            c = math.floor(u / scale + W / 2)
            r = math.floor(H / 2 - v / scale)
            if not (0 <= c < W and 0 <= r < H) or rows_padded[r][c] not in ids:
                continue
            solid = np.nonzero(grid[i, :, k])[0]
            if len(solid):
                j = int(solid[0])
                gap = abs(off_1 + j + 0.5 - (cy + u * a[1] + v * b[1])) if attached else 0.0
                cells.append((i, j, k, ids[rows_padded[r][c]], gap))

    if not cells:
        logger.info(
            "face: %s mode, painted 0 cells, 0 skipped as not head, 0 skipped by depth",
            "attached" if attached else "view",
        )
        return []

    # A hair behind the centres and to both sides, for heads with a face exactly on block centres.
    pts = np.array([[off_0 + i + 0.5, off_1 + j + 0.5, off_2 + k + 0.5] for i, j, k, _, _ in cells])
    inside = np.zeros(len(cells), dtype=bool)
    for name in posed.heads:
        if name in meshes:
            for dx in (-voxel.NUDGE, voxel.NUDGE):
                inside |= voxel.contains(meshes[name], pts + [dx, voxel.NUDGE, voxel.NUDGE])

    painted: list[tuple[int, int, int, str]] = []
    deep = 0
    palette_full_warned = False

    for (i, j, k, block, gap), ok in zip(cells, inside):
        if not ok:
            continue
        if gap > 3:
            deep += 1
            continue
        if block not in palette:
            if len(palette) >= 256:
                if not palette_full_warned:
                    logger.warning("face: palette full (256 blocks), skipping face blocks")
                    palette_full_warned = True
                continue
            palette.append(block)
        grid[i, j, k] = palette.index(block)
        painted.append((i, j, k, block))

    logger.info(
        "face: %s mode, painted %d cells, %d skipped as not head, %d skipped by depth",
        "attached" if attached else "view",
        len(painted),
        int((~inside).sum()),
        deep,
    )
    return painted


def restore_face(
    grid: np.ndarray,
    palette: list[str],
    boxes: list,
    painted: list,
) -> tuple[np.ndarray, list]:
    """Restore painted cells after smooth and drop boxes in front of them."""
    for i, j, k, block in painted:
        if block in palette:
            grid[i, j, k] = palette.index(block)
    kept_boxes = [
        b
        for b in boxes
        if not any(
            b[0] <= i <= b[3] and b[2] <= k <= b[5] and b[1] <= j
            for i, j, k, _ in painted
        )
    ]
    return grid, kept_boxes


def head_closeup(
    grid: np.ndarray,
    palette: list[str],
    offset: np.ndarray | tuple[int, int, int] | list[int],
    posed: Posed,
    meshes: Meshes,
) -> bytes | None:
    """The front view of the head region (~600 px tall) as PNG bytes."""
    heads = {name: meshes[name] for name in posed.heads if name in meshes}
    if not heads:
        return None
    head_lo, head_hi = build.bounds(heads)
    off = np.asarray(offset)
    lo = head_lo - 3 - off
    hi = head_hi + 3 - off
    i0, i1 = max(0, math.floor(lo[0])), min(grid.shape[0], math.ceil(hi[0]))
    k0, k1 = max(0, math.floor(lo[2])), min(grid.shape[2], math.ceil(hi[2]))
    if i0 >= i1 or k0 >= k1:
        return None

    subgrid = grid[i0:i1, :, k0:k1]
    if subgrid.size == 0 or not np.any(subgrid > 0):
        return None

    rgb = np.array(
        [[30, 30, 30] if n == 0 else blocklib.block_color(b) for n, b in enumerate(palette)],
        dtype=np.float32,
    )
    view = preview.render_view(subgrid, rgb, proj_axis=1)
    if view.shape[0] == 0 or view.shape[1] == 0:
        return None

    cell = max(1, round(600 / view.shape[0]))
    img = Image.fromarray(np.repeat(np.repeat(view, cell, axis=0), cell, axis=1), mode="RGB")
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def zoomed_reference(box: Any, ref_png: bytes) -> bytes | None:
    """Crop the reference to box [x0, y0, x1, y1] (fractions across from left, up from bottom),
    padded by 30% of box size on each side and clamped, scaled to ~600px tall."""
    if not (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(isinstance(v, (int, float)) for v in box)
    ):
        logger.warning("invalid face box %r, skipped", box)
        return None

    x0, y0, x1, y1 = box
    min_x, max_x = min(x0, x1), max(x0, x1)
    min_y, max_y = min(y0, y1), max(y0, y1)
    if min_x >= max_x or min_y >= max_y or min_x < 0 or min_y < 0 or max_x > 1 or max_y > 1:
        logger.warning("invalid face box %r, skipped", box)
        return None

    try:
        with Image.open(io.BytesIO(ref_png)) as img:
            W, H = img.size
            left_col, right_col = min_x * W, max_x * W
            top_row, bottom_row = (1.0 - max_y) * H, (1.0 - min_y) * H
            bw, bh = right_col - left_col, bottom_row - top_row
            pad_x, pad_y = 0.3 * bw, 0.3 * bh
            c_left = max(0, int(round(left_col - pad_x)))
            c_right = min(W, int(round(right_col + pad_x)))
            c_top = max(0, int(round(top_row - pad_y)))
            c_bottom = min(H, int(round(bottom_row + pad_y)))
            if c_right <= c_left or c_bottom <= c_top:
                logger.warning("face box %r cropped to empty, skipped", box)
                return None
            cropped = img.crop((c_left, c_top, c_right, c_bottom))
            scale = 600.0 / cropped.height
            new_w = max(1, round(cropped.width * scale))
            scaled = cropped.resize((new_w, 600), Image.LANCZOS)
            out = io.BytesIO()
            scaled.save(out, format="PNG")
            return out.getvalue()
    except Exception as e:
        logger.warning("failed to crop reference image: %s", e)
        return None


def composite(preview_png: bytes, panels: list[tuple[str, bytes]] | bytes | bytearray) -> bytes:
    """The preview on the left, then panels on the right (top-aligned, labelled), on the preview's dark background."""
    if isinstance(panels, (bytes, bytearray)):
        panels = [("head close-up (front)", panels)]

    try:
        left = Image.open(io.BytesIO(preview_png)).convert("RGB")
    except Exception:
        return preview_png

    images: list[tuple[str, Image.Image]] = []
    for lbl, png in panels:
        if png:
            try:
                img = Image.open(io.BytesIO(png)).convert("RGB")
                images.append((lbl, img))
            except Exception:
                pass

    if not images:
        return preview_png

    pad = 12
    total_w = left.width + pad + sum(img.width + pad for _, img in images) + pad
    max_h = max([left.height] + [img.height + 3 * pad for _, img in images])
    canvas = Image.new("RGB", (total_w, max_h), (30, 30, 30))
    canvas.paste(left, (0, 0))
    draw = ImageDraw.Draw(canvas)
    x = left.width + 2 * pad
    for label, img in images:
        draw.text((x, pad), label, fill=(235, 235, 235))
        canvas.paste(img, (x, 3 * pad))
        x += img.width + pad
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()

