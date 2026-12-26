"""Meshes of a design -> block grid -> /fill boxes -> world coordinates. Pure geometry, no RCON.

Design axes: X = right, Y = away from the player (the front is at y=0), Z = up; 1 unit = 1 block.
Minecraft: Y is up. Player yaw 0 = south (+Z), 90 = west, 180 = north, 270 / -90 = east.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import blocks as blocklib, voxel
from .errors import BuildError
from .scad import Meshes

Box = tuple[int, int, int, int, int, int, int]  # x1, y1, z1, x2, y2, z2 (inclusive), palette index
DetailBox = tuple[int, int, int, int, int, int, str]  # the same with a block string, e.g. "minecraft:lantern[hanging=true]"

FORWARD_VECTORS: dict[str, tuple[int, int, int]] = {
    "south": (0, 0, 1),
    "west": (-1, 0, 0),
    "north": (0, 0, -1),
    "east": (1, 0, 0),
}


def bounds(meshes: Meshes) -> tuple[np.ndarray, np.ndarray]:
    """Min and max corner of all meshes together."""
    return (
        np.min([m.min(axis=(0, 1)) for m in meshes.values()], axis=0),
        np.max([m.max(axis=(0, 1)) for m in meshes.values()], axis=0),
    )


def fit(meshes: Meshes, limits: tuple[int, int, int]) -> tuple[Meshes, float, np.ndarray]:
    """The meshes scaled down together if they are larger than limits (wide_x, deep_y, tall_z), the scale
    (1.0 if they fit) and the grid origin they were scaled from (the floor of their min corner)."""
    if not meshes:
        raise BuildError("No solid geometry to voxelize")
    lo, hi = bounds(meshes)
    origin = np.floor(lo)
    # Measured from the grid origin, so the scaled design never needs more than limit cells on any axis.
    scale = float(min(1.0, np.min(np.asarray(limits, dtype=float) / np.maximum(hi - origin, 1e-9))))
    if scale < 1.0:
        meshes = {name: origin + scale * (m - origin) for name, m in meshes.items()}
    return meshes, scale, origin


def voxelize(
    meshes: Meshes,
    blocks: dict[str, str],
    scale: float = 1.0,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Turn the meshes (from fit, with its scale) into one shared block grid of shape (X, Y, Z).
    blocks maps parts to block ids; a later part overrides an earlier one.
    Returns (grid, palette, offset): 0 = air, i = palette[i], palette[0] == "minecraft:air";
    offset = design coordinates of the cell grid[0, 0, 0]."""
    parts = [part for part in blocks if part in meshes]
    if not parts:
        raise BuildError("No solid geometry to voxelize")
    palette = [blocklib.AIR, *dict.fromkeys(blocks[part] for part in parts)]
    if len(palette) > 256:
        raise BuildError("Too many distinct block types (max 255)")

    lo, hi = bounds({part: meshes[part] for part in parts})
    mid = voxel.middle(lo, hi)
    origin = np.floor(lo).astype(int)
    grid = np.zeros(np.maximum(np.ceil(hi).astype(int) - origin, 1), dtype=np.uint8)
    for part in parts:
        tris = meshes[part]
        a = np.maximum(np.floor(tris.min(axis=(0, 1))).astype(int) - 1, origin)
        b = np.minimum(np.ceil(tris.max(axis=(0, 1))).astype(int) + 1, origin + grid.shape)
        solid = voxel.solid_cells(tris, a, b, mid)
        # A design that was scaled down has thinner walls, so thinner ones are kept.
        solid |= voxel.lost_cells(tris, solid, a, mid, voxel.MIN_THICK * scale)
        i, j, k = a - origin
        grid[i : i + solid.shape[0], j : j + solid.shape[1], k : k + solid.shape[2]][solid] = palette.index(blocks[part])

    grid = drop_floaters(grid)
    solid = grid > 0
    if not solid.any():
        raise BuildError("No solid blocks in voxelized geometry")
    spans = []
    for axis in range(3):
        used = np.flatnonzero(solid.any(axis=tuple(a for a in range(3) if a != axis)))
        spans.append(slice(int(used[0]), int(used[-1]) + 1))
    return grid[tuple(spans)].copy(), palette, origin + [s.start for s in spans]


FLOATER_MAX_BLOCKS = 200    # floating clusters up to this many blocks are dropped,
FLOATER_MAX_SHARE = 0.005   # if they are also at most this share of the whole build


def drop_floaters(grid: np.ndarray) -> np.ndarray:
    """Drop small clusters of blocks that touch neither the main build nor the bottom layer:
    misplaced windows, trims and spikes that would hang in the air. Blocks touching at an
    edge or corner count as connected; the largest cluster is always kept."""
    labels, n = ndimage.label(grid > 0, structure=np.ones((3, 3, 3)))
    if n < 2:
        return grid
    sizes = np.bincount(labels.ravel())
    ground = np.nonzero(np.any(grid > 0, axis=(0, 1)))[0][0]
    drop = sizes <= min(FLOATER_MAX_BLOCKS, FLOATER_MAX_SHARE * sizes[1:].sum())
    drop[0] = False                               # air
    drop[np.argmax(sizes[1:]) + 1] = False        # the main build
    drop[np.unique(labels[:, :, ground])] = False  # anything standing on the bottom layer
    out = grid.copy()
    out[drop[labels]] = 0
    return out


# The 8 sample points of a cell: sub-cell centres, index = 4 * ix + 2 * iy + iz (iz 0 = low half).
_SAMPLES = np.array([(x, y, z) for x in (0.25, 0.75) for y in (0.25, 0.75) for z in (0.25, 0.75)])
_LOW = _SAMPLES[:, 2] < 0.5
_SIDES = {  # design space: north = +Y, south = -Y, east = +X, west = -X
    "north": _SAMPLES[:, 1] > 0.5,
    "south": _SAMPLES[:, 1] < 0.5,
    "east": _SAMPLES[:, 0] > 0.5,
    "west": _SAMPLES[:, 0] < 0.5,
}
# (is stairs, block state, samples the shape fills); slabs come first so they win ties.
# Stairs facing F are a slab plus the other half on side F: they rise toward F.
_SHAPES = [(False, "type=bottom", _LOW), (False, "type=top", ~_LOW)]
for _half, _slab in (("bottom", _LOW), ("top", ~_LOW)):
    _SHAPES += [(True, f"facing={f},half={_half}", _slab | side) for f, side in _SIDES.items()]
_TEMPLATES = np.array([mask for _, _, mask in _SHAPES])
_IS_STAIRS = np.array([stairs for stairs, _, _ in _SHAPES])


def exposed(solid: np.ndarray) -> np.ndarray:
    """The solid cells with at least one face to the air (everything outside the grid is air)."""
    return solid & _touches(~solid, True)


def _touches(mask: np.ndarray, outside: bool) -> np.ndarray:
    """The cells with a face neighbour in mask; outside says whether cells beyond the grid count as in it."""
    padded = np.pad(mask, 1, constant_values=outside)
    out = np.zeros_like(mask)
    for axis in range(3):
        for side in (slice(None, -2), slice(2, None)):
            out |= padded[tuple(side if a == axis else slice(1, -1) for a in range(3))]
    return out


def _merge_runs(cells: np.ndarray, kinds: np.ndarray) -> list[tuple[int, int, int, int, int, int, int]]:
    """Merge cells (n, 3) of the same kind that touch along one axis into (x1, y1, z1, x2, y2, z2, kind)
    boxes, along whichever of the three axes gives the fewest boxes."""
    best = None
    for axis in range(3):
        a, b = (c for c in range(3) if c != axis)
        order = np.lexsort((cells[:, axis], cells[:, b], cells[:, a], kinds))
        c, k = cells[order], kinds[order]
        start = np.ones(len(c), dtype=bool)
        start[1:] = (
            (k[1:] != k[:-1]) | (c[1:, a] != c[:-1, a]) | (c[1:, b] != c[:-1, b]) | (c[1:, axis] != c[:-1, axis] + 1)
        )
        first = np.nonzero(start)[0]
        if best is None or len(first) < len(best[1]):
            best = (c, k, first)
    c, k, first = best
    last = np.append(first[1:], len(c)) - 1
    return [(*map(int, c[i]), *map(int, c[j]), int(k[i])) for i, j in zip(first, last)]


def _sample_parts(meshes: list[np.ndarray], cells: np.ndarray, offset: np.ndarray, shape: tuple) -> np.ndarray:
    """Whether each of the 8 sample points of each cell is inside each mesh, as (meshes, cells, 8)."""
    lo, hi = np.min([m.min(axis=(0, 1)) for m in meshes], axis=0), np.max([m.max(axis=(0, 1)) for m in meshes], axis=0)
    mid = voxel.middle(lo, hi)
    # All sample coordinates of the grid per axis: two per cell. The points below are indices into them.
    axes = []
    for a in range(3):
        pair = [voxel.samples(int(offset[a]), int(offset[a]) + shape[a], mid[a], q) for q in (0.25, 0.75)]
        axes.append(np.stack(pair, axis=1).ravel())
    ijk = (2 * cells[:, None, :] + (_SAMPLES > 0.5)).reshape(-1, 3)
    hits = np.zeros((len(meshes), len(ijk)), dtype=bool)
    for m, tris in enumerate(meshes):
        near = np.ones(len(ijk), dtype=bool)
        first, last = [], []
        for a in range(3):
            first.append(np.searchsorted(axes[a], tris[:, :, a].min(), "left"))
            last.append(np.searchsorted(axes[a], tris[:, :, a].max(), "right"))
            near &= (ijk[:, a] >= first[a]) & (ijk[:, a] < last[a])
        if near.any():
            i, j, k = ijk[near].T
            cols = voxel.Columns(tris, axes[0][first[0] : last[0]], axes[1][first[1] : last[1]])
            hits[m, near] = cols.inside(i - first[0], j - first[1], axes[2][k])
    return hits.reshape(len(meshes), len(cells), 8)


def smooth(
    meshes: Meshes,
    blocks: dict[str, str],
    grid: np.ndarray,
    palette: list[str],
    offset: np.ndarray,
) -> tuple[np.ndarray, list[DetailBox]]:
    """Turn cells on sloped or curved surfaces into stairs and slabs. meshes and blocks as for voxelize,
    grid, palette and offset from it. Each solid cell with an air neighbour and each air cell with a
    solid neighbour is sampled at its 8 sub-cell centres and gets the slab or stairs that fits them
    best, if that is at most 1 sample off and clearly better than what the cell is now. Blocks without
    slab or stairs variants stay as they are.
    Returns (grid with the solid cells that became shapes set to air, boxes in grid coordinates with
    states, e.g. "minecraft:stone_brick_stairs[facing=north,half=bottom]")."""
    parts = [part for part in blocks if part in meshes]  # a later part overrides an earlier one
    variants = blocklib.stair_slab_variants()
    none = (None, None)
    pal_pairs = [variants.get(blocklib.base_id(b), none) for b in palette]
    part_pairs = [variants.get(blocklib.base_id(blocks[p]), none) for p in parts]
    mats = list(dict.fromkeys(pal_pairs + part_pairs))  # distinct (slab, stairs) pairs
    if all(m == none for m in mats):
        return grid.copy(), []
    pal_mat = np.array([mats.index(m) for m in pal_pairs])
    part_mat = np.array([mats.index(m) for m in part_pairs])
    slab_ok = np.array([m[0] is not None for m in mats])
    stairs_ok = np.array([m[1] is not None for m in mats])

    solid = grid > 0
    has_variant = np.array([m != none for m in pal_pairs])
    cand = (exposed(solid) & has_variant[grid]) | (~solid & _touches(solid, False))
    cells = np.argwhere(cand)
    if len(cells) == 0:
        return grid.copy(), []

    hits = _sample_parts([meshes[part] for part in parts], cells, np.asarray(offset), grid.shape)
    sampled = hits.any(axis=0)

    # Material: a solid cell's current block, else the part holding most samples (ties: later part).
    was_solid = solid[tuple(cells.T)]
    part_of = len(parts) - 1 - np.argmax(hits.sum(axis=2)[::-1], axis=0)
    material = np.where(was_solid, pal_mat[grid[tuple(cells.T)]], part_mat[part_of])

    # Best shape per cell, ruling out shapes the material has no block for.
    dist = (sampled[:, None, :] != _TEMPLATES).sum(axis=2)
    dist[~stairs_ok[material][:, None] & _IS_STAIRS] = 99
    dist[~slab_ok[material][:, None] & ~_IS_STAIRS] = 99
    best = dist.argmin(axis=1)
    best_dist = dist.min(axis=1)
    now = np.where(was_solid, 8 - sampled.sum(axis=1), sampled.sum(axis=1))  # distance of the cell as it is
    change = (best_dist <= 1) & (best_dist < now)

    out = grid.copy()
    cells = cells[change]
    out[tuple(cells[was_solid[change]].T)] = 0
    if len(cells) == 0:
        return out, []

    # A "kind" is a (material, shape) pair; neighbouring cells of one kind become one box.
    kinds = material[change] * len(_SHAPES) + best[change]
    result = []
    for x1, y1, z1, x2, y2, z2, kind in _merge_runs(cells, kinds):
        slab, stairs = mats[kind // len(_SHAPES)]
        is_stairs, state, _ = _SHAPES[kind % len(_SHAPES)]
        result.append((x1, y1, z1, x2, y2, z2, f"{stairs if is_stairs else slab}[{state}]"))
    return out, result


MIX_MIN_BASE = 0.7  # the base block keeps at least this share of a mixed surface
MIX_MAX_TONE = 60   # variants further than this (RGB distance) from the base's colour are dropped
MIX_PATCH = 3       # variants come in patches of this many blocks per side, not single specks


def _mix_weights(base: str, variants: dict[str, float]) -> dict[str, float]:
    """Weights for one mix: variants whose colour is far from the base's are dropped (unknown
    colours are kept), and the base keeps at least MIX_MIN_BASE. Empty if nothing is left to mix."""
    colours = blocklib.colour_table()
    base_rgb = colours.get(base)
    weights = {}
    for var_id, weight in variants.items():
        rgb = colours.get(var_id)
        if var_id != base and base_rgb and rgb and np.linalg.norm(np.subtract(rgb, base_rgb)) > MIX_MAX_TONE:
            continue
        weights[var_id] = float(weight)
    others = sum(w for v, w in weights.items() if v != base)
    if others == 0:
        return {}
    weights[base] = max(weights.get(base, 0.0), others * MIX_MIN_BASE / (1 - MIX_MIN_BASE))
    return weights


def apply_mix(
    grid: np.ndarray,
    palette: list[str],
    mix: dict[str, dict[str, float]],
    seed: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Apply texture mixes to surface cells of the grid.
    Returns (new_grid, new_palette). Inputs are not mutated."""
    new_grid = grid.copy()
    new_palette = list(palette)
    palette_map = {b: i for i, b in enumerate(new_palette)}

    surface = exposed(new_grid > 0)
    rng = np.random.default_rng(seed)

    for base_block, variants in mix.items():
        if base_block not in palette_map:
            continue
        weights = _mix_weights(base_block, variants)
        if not weights:
            continue

        for var_id in weights:
            if var_id not in palette_map:
                if len(new_palette) >= 256:
                    raise BuildError("Too many distinct block types (max 255)")
                palette_map[var_id] = len(new_palette)
                new_palette.append(var_id)

        coords = np.argwhere(surface & (new_grid == palette_map[base_block]))
        if len(coords) == 0:
            continue

        # One draw per MIX_PATCH-sized patch, so weathering shows as patches rather than specks.
        _, patch = np.unique(np.ravel_multi_index((coords // MIX_PATCH).T, grid.shape), return_inverse=True)
        patch = patch.ravel()
        var_indices = np.array([palette_map[v] for v in weights], dtype=new_grid.dtype)
        probs = np.array(list(weights.values())) / sum(weights.values())
        draws = rng.choice(var_indices, size=patch.max() + 1, p=probs)[patch]
        new_grid[tuple(coords.T)] = draws

    return new_grid, new_palette


def split_box(box: Box, max_volume: int) -> list[Box]:
    """Halve a box along its longest side until every piece has at most max_volume blocks."""
    x1, y1, z1, x2, y2, z2, val = box
    vol = (x2 - x1 + 1) * (y2 - y1 + 1) * (z2 - z1 + 1)
    if vol <= max_volume:
        return [box]

    dx = x2 - x1 + 1
    dy = y2 - y1 + 1
    dz = z2 - z1 + 1

    if dx >= dy and dx >= dz:
        mid = x1 + dx // 2
        b1 = (x1, y1, z1, mid - 1, y2, z2, val)
        b2 = (mid, y1, z1, x2, y2, z2, val)
    elif dy >= dz:
        mid = y1 + dy // 2
        b1 = (x1, y1, z1, x2, mid - 1, z2, val)
        b2 = (x1, mid, z1, x2, y2, z2, val)
    else:
        mid = z1 + dz // 2
        b1 = (x1, y1, z1, x2, y2, mid - 1, val)
        b2 = (x1, y1, mid, x2, y2, z2, val)

    return split_box(b1, max_volume) + split_box(b2, max_volume)


def boxes(grid: np.ndarray, max_volume: int) -> list[Box]:
    """Merge same-value cells into boxes in grid coordinates, each at most max_volume blocks, bottom
    layer first. Air is skipped."""
    X, Y, Z = grid.shape
    cells = np.ascontiguousarray(grid.transpose(2, 1, 0))  # z, y, x: the order the boxes start in
    todo = cells > 0
    # How far the same value goes on along x, from each cell.
    ends = np.ones(cells.shape, dtype=bool)
    ends[:, :, :-1] = cells[:, :, :-1] != cells[:, :, 1:]
    stops = np.flatnonzero(ends)
    result: list[Box] = []
    open_cells = todo.ravel()  # a view: boxes clear it as they are taken
    starts = np.flatnonzero(open_cells)
    lengths = stops[np.searchsorted(stops, starts)] - starts + 1
    for start, length in zip(starts.tolist(), lengths.tolist()):
        if not open_cells[start]:
            continue
        z, rest = divmod(start, X * Y)
        y, x = divmod(rest, X)
        val = int(cells[z, y, x])
        row = todo[z, y, x : x + length]
        if not row.all():  # part of the run belongs to an earlier box
            length = int(row.argmin())
        x2 = x + length
        y2 = y + 1
        while y2 < Y and (cells[z, y2, x:x2] == val).all() and todo[z, y2, x:x2].all():
            y2 += 1
        z2 = z + 1
        while z2 < Z and (cells[z2, y:y2, x:x2] == val).all() and todo[z2, y:y2, x:x2].all():
            z2 += 1
        todo[z:z2, y:y2, x:x2] = False
        result.extend(split_box((x, y, z, x2 - 1, y2 - 1, z2 - 1, val), max_volume))
    return result


def facing_from_yaw(yaw: float) -> str:
    """Snap a Minecraft yaw to "south", "west", "north" or "east"."""
    return ["south", "west", "north", "east"][int(round(yaw / 90)) % 4]


def to_world(
    x: int,
    y: int,
    z: int,
    size_x: int,
    origin: tuple[int, int, int],
    facing: str,
    gap: int,
) -> tuple[int, int, int]:
    """Design cell -> Minecraft block position. origin is the player's feet block."""
    if facing not in FORWARD_VECTORS:
        raise ValueError(f"Unknown facing: {facing!r}")
    fx, fy, fz = FORWARD_VECTORS[facing]
    rx, rz = -fz, fx

    ox, oy, oz = origin
    dx = x - size_x // 2
    dy = gap + y

    wx = ox + rx * dx + fx * dy
    wy = oy + z
    wz = oz + rz * dx + fz * dy
    return (int(wx), int(wy), int(wz))


def box_to_world(
    box: Box,
    size_x: int,
    origin: tuple[int, int, int],
    facing: str,
    gap: int,
) -> tuple[int, int, int, int, int, int]:
    """Design box -> Minecraft (x1, y1, z1, x2, y2, z2) with x1<=x2, y1<=y2, z1<=z2."""
    bx1, by1, bz1, bx2, by2, bz2, _val = box
    w1_x, w1_y, w1_z = to_world(bx1, by1, bz1, size_x, origin, facing, gap)
    w2_x, w2_y, w2_z = to_world(bx2, by2, bz2, size_x, origin, facing, gap)
    return (
        min(w1_x, w2_x),
        min(w1_y, w2_y),
        min(w1_z, w2_z),
        max(w1_x, w2_x),
        max(w1_y, w2_y),
        max(w1_z, w2_z),
    )


def detail_boxes(
    details: list[DetailBox | tuple[int, int, int, str]],
    offset: np.ndarray | tuple[int, int, int],
    shape: tuple[int, int, int],
) -> list[DetailBox]:
    """Convert details to grid coordinates, cut to the grid and one block around it, expand doors, and
    apply persistent leaves."""
    X, Y, Z = shape
    off_x, off_y, off_z = int(offset[0]), int(offset[1]), int(offset[2])
    result: list[DetailBox] = []

    for item in details:
        if len(item) == 4:
            x1, y1, z1, block = item
            x2, y2, z2 = x1, y1, z1
        elif len(item) == 7:
            x1, y1, z1, x2, y2, z2, block = item
        else:
            continue

        gx1 = int(x1) - off_x
        gy1 = int(y1) - off_y
        gz1 = int(z1) - off_z
        gx2 = int(x2) - off_x
        gy2 = int(y2) - off_y
        gz2 = int(z2) - off_z
        gx1, gy1, gx2, gy2 = max(gx1, -1), max(gy1, -1), min(gx2, X), min(gy2, Y)
        if gx1 > gx2 or gy1 > gy2:
            continue

        base_id = block.split("[", 1)[0]
        if base_id.endswith("_door"):
            # Doors: bottom layer at gz1 with half=lower, upper layer at gz1+1 with half=upper.
            # z2 is ignored. If upper layer is outside z range [0, Z], drop the door.
            if gz1 < 0 or gz1 + 1 > Z:
                continue
            lower_b = blocklib.with_persistent_leaves(blocklib.set_state(block, "half", "lower"))
            upper_b = blocklib.with_persistent_leaves(blocklib.set_state(block, "half", "upper"))
            result.append((gx1, gy1, gz1, gx2, gy2, gz1, lower_b))
            result.append((gx1, gy1, gz1 + 1, gx2, gy2, gz1 + 1, upper_b))
        else:
            gz1, gz2 = max(gz1, 0), min(gz2, Z)
            if gz1 > gz2:
                continue
            b = blocklib.with_persistent_leaves(block)
            result.append((gx1, gy1, gz1, gx2, gy2, gz2, b))

    return result


def stamp_details(
    grid: np.ndarray,
    palette: list[str],
    dboxes: list[DetailBox],
    *,
    preserve_states: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Stamp detail boxes into a copy of grid, clipped to grid bounds.

    Previews keep states only for slabs and stairs; schematic exports request all
    states so the placed block is represented exactly.
    """
    new_grid = grid.copy()
    new_palette = list(palette)
    palette_map = {b: i for i, b in enumerate(new_palette)}

    X, Y, Z = new_grid.shape

    for x1, y1, z1, x2, y2, z2, block in dboxes:
        cx1 = max(0, x1)
        cx2 = min(X - 1, x2)
        cy1 = max(0, y1)
        cy2 = min(Y - 1, y2)
        cz1 = max(0, z1)
        cz2 = min(Z - 1, z2)

        if cx1 > cx2 or cy1 > cy2 or cz1 > cz2:
            continue

        base_id = block.split("[", 1)[0]
        if base_id == "minecraft:air":  # cuts a hole
            new_grid[cx1 : cx2 + 1, cy1 : cy2 + 1, cz1 : cz2 + 1] = 0
            continue
        entry = block if preserve_states or base_id.endswith(("_slab", "_stairs")) else base_id
        if entry not in palette_map:
            if len(new_palette) >= 256:
                raise BuildError("Too many distinct block types (max 255)")
            palette_map[entry] = len(new_palette)
            new_palette.append(entry)
        val = palette_map[entry]

        new_grid[cx1 : cx2 + 1, cy1 : cy2 + 1, cz1 : cz2 + 1] = val

    return new_grid, new_palette
