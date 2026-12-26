"""In-game hologram preview for !design: block display entities showing where and how a build will go.

Every entity is a live thing the server must track and send to clients, so the hologram is capped at a
small number of entities. Big designs are shown in coarser k x k x k cubes instead of full detail.
"""
from __future__ import annotations

from itertools import permutations
import re

import numpy as np

from . import build, config

GHOST_TAG = "mcmcp_ghost"


def player_tag(player: str) -> str:
    """Per-player entity tag, so one player's hologram can be removed without touching others."""
    return f"{GHOST_TAG}_{player.strip().lower()}"


def kill_command(player: str | None = None) -> str:
    """Command to kill the hologram entities (only one player's if player is given)."""
    cmd = f"kill @e[type=minecraft:block_display,tag={GHOST_TAG}"
    if player:
        cmd += f",tag={player_tag(player)}"
    return cmd + "]"


def killed_count(reply: str) -> int:
    """Entities killed according to a /kill reply; 0 if none."""
    m = re.search(r"Killed (\d+) entities", reply)
    if m:
        return int(m.group(1))
    return 1 if re.search(r"Killed (?!\d)\S", reply) else 0


def coarsen(grid: np.ndarray, k: int) -> np.ndarray:
    """Grid of k x k x k cells. A cell is solid if any voxel in it is; its block is the most common
    among its visible voxels (hidden voxels only break ties and decide cells with no visible voxel)."""
    if k == 1:
        return grid
    shape = tuple(-(-n // k) for n in grid.shape)
    x, y, z = np.nonzero(grid)
    out = np.zeros(shape, dtype=grid.dtype)
    if len(x) == 0:
        return out
    weight = np.where(build.exposed(grid > 0)[x, y, z], k**3 + 1, 1)
    # Votes per (cell, block), then the block with the most votes in each cell (ties: the first in the palette).
    votes, voter = np.unique(np.ravel_multi_index((x // k, y // k, z // k), shape) * 65536 + grid[x, y, z], return_inverse=True)
    total = np.bincount(voter.ravel(), weights=weight)
    cell, block = np.divmod(votes, 65536)
    order = np.lexsort((block, -total, cell))
    cell, block = cell[order], block[order]
    first = np.append(True, cell[1:] != cell[:-1])
    out.reshape(-1)[cell[first]] = block[first]
    return out


def _merged(grid: np.ndarray, hidden: np.ndarray, axes: tuple[int, int, int]) -> np.ndarray:
    """The solid cells as boxes, rows (x1, y1, z1, x2, y2, z2, value): merged into runs along the first
    axis, then equal runs along the second, then equal sheets along the third. Nobody sees the hidden
    cells, so they take the value next to them instead of starting boxes of their own."""
    a, b, c = axes
    cells = grid.transpose(c, b, a)
    n, m = cells.shape[2], cells.shape[1]
    flat = cells.reshape(-1).astype(np.int64)
    shown = np.where(hidden.transpose(c, b, a).reshape(-1), 0, np.arange(len(flat)))
    flat = flat[np.maximum.accumulate(shown)]  # a hidden cell always has a cell before it in its row
    new = np.ones(len(flat) + 1, dtype=bool)
    new[1:-1] = flat[1:] != flat[:-1]
    new[:-1][::n] = True
    starts = np.flatnonzero(new)
    starts, ends = starts[:-1], starts[1:] - 1
    solid = flat[starts] > 0
    starts, ends = starts[solid], ends[solid]
    row = starts // n
    lo, hi = np.zeros((3, len(starts)), dtype=np.int64), np.zeros((3, len(starts)), dtype=np.int64)
    lo[a], hi[a], value = starts % n, ends % n, flat[starts]
    lo[b] = hi[b] = row % m
    lo[c] = hi[c] = row // m
    for along, other in ((b, c), (c, b)):
        fixed = [lo[a], hi[a], lo[other], hi[other], value]
        order = np.lexsort((lo[along], *fixed))
        lo, hi, value = lo[:, order], hi[:, order], value[order]
        fixed = np.stack([lo[a], hi[a], lo[other], hi[other], value])
        joined = (fixed[:, 1:] == fixed[:, :-1]).all(axis=0) & (lo[along, 1:] == hi[along, :-1] + 1)
        first = np.append(True, ~joined)
        last = np.append(~joined, True)
        lo, hi, value = lo[:, first], np.where(np.arange(3)[:, None] == along, hi[:, last], hi[:, first]), value[first]
    return np.concatenate([lo, hi, value[None]]).T


def ghost_boxes(grid: np.ndarray, max_entities: int) -> tuple[int, list[build.Box]]:
    """Smallest k whose coarsened grid can be shown with at most max_entities boxes, with those boxes in grid
    coordinates. Their hidden inside may have a different block than the grid."""
    if not grid.any():
        return 1, []
    limit = np.array(grid.shape) - 1
    k = 1
    while True:
        coarse = coarsen(grid, k)
        hidden = (coarse > 0) & ~build.exposed(coarse > 0)
        orders = permutations(range(3))
        found = _merged(coarse, hidden, next(orders))
        if len(found) <= 3 * max_entities:  # with far more, no other order gets below it either
            found = min((found, *(_merged(coarse, hidden, axes) for axes in orders)), key=len)
        if len(found) <= max_entities or max(coarse.shape) == 1:
            break
        k += 1
    found[:, :3] *= k
    found[:, 3:6] = np.minimum((found[:, 3:6] + 1) * k - 1, limit)
    return k, [tuple(box) for box in found.tolist()]


def summon_commands(
    boxes: list[build.Box],
    palette: list[str],
    size_x: int,
    origin: tuple[int, int, int],
    facing: str,
    dim: str,
    player: str,
    inflate: float = 0.0,
) -> list[str]:
    """One block_display summon per box, scaled to the box and placed at its lowest world corner.
    inflate: blocks added on every side, so a hologram over an existing block does not flicker."""
    tags = f'"{GHOST_TAG}","{player_tag(player)}"'
    cmds: list[str] = []
    for box in boxes:
        x1, y1, z1, x2, y2, z2 = build.box_to_world(box, size_x, origin, facing, config.GAP)
        block = palette[box[6]].split("[", 1)[0]
        pos = f"{x1}.0 {y1}.0 {z1}.0"
        scale = f"{x2 - x1 + 1}f,{y2 - y1 + 1}f,{z2 - z1 + 1}f"
        if inflate:
            pos = f"{x1 - inflate} {y1 - inflate} {z1 - inflate}"
            scale = ",".join(f"{hi - lo + 1 + 2 * inflate}f" for lo, hi in ((x1, x2), (y1, y2), (z1, z2)))
        cmds.append(
            f"execute in {dim} run summon minecraft:block_display {pos} "
            f'{{Tags:[{tags}],block_state:{{Name:"{block}"}},brightness:{{sky:15,block:15}},view_range:4f,'
            f"transformation:{{left_rotation:[0f,0f,0f,1f],right_rotation:[0f,0f,0f,1f],translation:[0f,0f,0f],"
            f"scale:[{scale}]}}}}"
        )
    return cmds
