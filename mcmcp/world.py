"""The world around a build, over RCON: where a player stands, free space, height limits, loaded chunks."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
import math
import re

import numpy as np

from . import build, config
from .build import DetailBox
from .rcon import Rcon

logger = logging.getLogger("mcmcp")


def parse_pos_reply(reply: str) -> tuple[float, float, float]:
    """Extracts (x, y, z) position coordinates from a 'data get entity ... Pos' reply."""
    if "no entity was found" in reply.lower():
        raise ValueError("No entity was found")
    m = re.search(
        r"\[\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)[dfDF]?\s*,\s*"
        r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)[dfDF]?\s*,\s*"
        r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)[dfDF]?\s*\]",
        reply,
    )
    if not m:
        raise ValueError(f"Could not parse Pos from reply: {reply!r}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def parse_rotation_reply(reply: str) -> tuple[float, float]:
    """Extracts (yaw, pitch) from a 'data get entity ... Rotation' reply."""
    if "no entity was found" in reply.lower():
        raise ValueError("No entity was found")
    m = re.search(
        r"\[\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)[dfDF]?\s*,\s*"
        r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)[dfDF]?\s*\]",
        reply,
    )
    if not m:
        raise ValueError(f"Could not parse Rotation from reply: {reply!r}")
    return float(m.group(1)), float(m.group(2))


def parse_dimension_reply(reply: str) -> str:
    """Extracts dimension string from a 'data get entity ... Dimension' reply."""
    if "no entity was found" in reply.lower():
        raise ValueError("No entity was found")
    m = re.search(r'"([^"]+)"', reply)
    if not m:
        raise ValueError(f"Could not parse Dimension from reply: {reply!r}")
    return m.group(1)


def player_spot(rcon: Rcon, player: str) -> tuple[tuple[int, int, int], str, str]:
    """Where the player stands and looks: (origin, facing, dim)."""
    pos_reply = rcon.command(f"data get entity {player} Pos")
    rot_reply = rcon.command(f"data get entity {player} Rotation")
    dim_reply = rcon.command(f"data get entity {player} Dimension")

    pos = parse_pos_reply(pos_reply)
    rot = parse_rotation_reply(rot_reply)
    dim = parse_dimension_reply(dim_reply)

    origin = (math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
    return origin, build.facing_from_yaw(rot[0]), dim


def world_top(dim: str) -> int:
    """The y of the highest block of a dimension."""
    return 319 if dim in ("minecraft:overworld", "overworld") else 255


def world_limits(origin_y: int, dim: str) -> tuple[int, int, int]:
    """(wide, deep, tall) build limits: MAX_SIDE across (the build's chunks are force-loaded
    while it is placed) and from the player's feet to the top of the world."""
    tall = world_top(dim) - origin_y
    if tall < 1:
        raise ValueError("Too close to the top of the world.")
    return config.MAX_SIDE, config.MAX_SIDE, tall


def room_check_commands(
    dim: str,
    x1: int,
    y1: int,
    z1: int,
    x2: int,
    y2: int,
    z2: int,
) -> list[str]:
    """Generates read-only 'execute if blocks' commands to verify the area is free.

    Compares against an all-air reference region at the top of the world.
    Walks up from min_y in slabs ensuring no slab overlaps its reference.
    Returns an empty list if any slab cannot be checked (e.g. reaches the top).
    """
    min_x, max_x = min(x1, x2), max(x1, x2)
    min_y, max_y = min(y1, y2), max(y1, y2)
    min_z, max_z = min(z1, z2), max(z1, z2)

    top = world_top(dim)

    layer_area = (max_x - min_x + 1) * (max_z - min_z + 1)
    if layer_area <= 0:
        return []

    commands: list[str] = []
    cur_y = min_y
    while cur_y <= max_y:
        h = min(32768 // layer_area, (top - cur_y + 1) // 2)
        if h < 1:
            return []
        slab_y2 = min(max_y, cur_y + h - 1)
        h_prime = slab_y2 - cur_y + 1
        ry = top - h_prime + 1
        cmd = (
            f"execute in {dim} if blocks {min_x} {cur_y} {min_z} {max_x} {slab_y2} {max_z} "
            f"{min_x} {ry} {min_z} all"
        )
        commands.append(cmd)
        cur_y = slab_y2 + 1

    return commands


def check_room(rcon: Rcon, dim: str, world_boxes: list[tuple[int, int, int, int, int, int]]) -> str:
    """Checks if world boxes are free. Returns 'ok', 'blocked', or 'not_loaded'."""
    for box in world_boxes:
        cmds = room_check_commands(dim, *box)
        if not cmds:
            return "blocked"
        for cmd in cmds:
            reply = rcon.command(cmd)
            if "Test passed" not in reply:
                return "not_loaded" if "not loaded" in reply.lower() else "blocked"
    return "ok"


def start_room_free(rcon: Rcon, origin: tuple[int, int, int], facing: str, dim: str) -> bool:
    """Quick free-space check before designing: tests one START_ROOM cube (z from 1)."""
    S = config.START_ROOM
    return check_grid_room(rcon, origin, facing, dim, (S, S, S)) == "ok"


def check_grid_room(
    rcon: Rcon,
    origin: tuple[int, int, int],
    facing: str,
    dim: str,
    grid_shape: tuple[int, int, int],
    grow: int = 0,
) -> str:
    """check_room for the whole bounding box of a grid, without its ground layer, grown by `grow`
    blocks to the sides and up."""
    sx, sy, sz = grid_shape
    box = (-grow, -grow, 1, sx - 1 + grow, sy - 1 + grow, max(1, sz - 1 + grow), 0)
    return check_room(rcon, dim, [build.box_to_world(box, sx, origin, facing, config.GAP)])


def check_design_room(
    rcon: Rcon,
    origin: tuple[int, int, int],
    facing: str,
    dim: str,
    grid: np.ndarray,
    dboxes: list[DetailBox],
) -> tuple[str, bool]:
    """check_room for the blocks of a design, and whether the ring around it is free too. Everything
    around the build is tested in a few big boxes first; only if something is there, block by block."""
    status = check_grid_room(rcon, origin, facing, dim, grid.shape, grow=1)
    if status != "blocked":
        return status, status == "ok"
    boxes = [build.box_to_world(b, grid.shape[0], origin, facing, config.GAP) for b in room_boxes(grid, dboxes)]
    return check_room(rcon, dim, boxes), False


def room_boxes(grid: np.ndarray, dboxes: list[DetailBox]) -> list[build.Box]:
    """Every cell that a design needs free, as boxes in grid coordinates: its blocks and details (which
    may stick out by one block), but not the ground layer."""
    needed = np.pad(grid > 0, 1)
    for x1, y1, z1, x2, y2, z2, block in dboxes:
        if block != "minecraft:air":
            needed[x1 + 1 : x2 + 2, y1 + 1 : y2 + 2, z1 + 1 : z2 + 2] = True
    needed[:, :, :2] = False
    return [
        (x1 - 1, y1 - 1, z1 - 1, x2 - 1, y2 - 1, z2 - 1, v)
        for x1, y1, z1, x2, y2, z2, v in build.boxes(needed.astype(np.uint8), 32768)
    ]


def forceload_commands(
    dim: str,
    action: str,
    grid_shape: tuple[int, int, int],
    origin: tuple[int, int, int],
    facing: str,
) -> list[str]:
    """'forceload add/remove' commands for every chunk under the build and its scaffolding ring,
    one command per chunk row (the game allows 256 chunks per command)."""
    sx, sy, _ = grid_shape
    x1, _, z1, x2, _, z2 = build.box_to_world((-1, -1, 0, sx, sy, 0, 0), sx, origin, facing, config.GAP)
    cx1, cx2 = min(x1, x2) // 16, max(x1, x2) // 16
    cz1, cz2 = min(z1, z2) // 16, max(z1, z2) // 16
    return [
        f"execute in {dim} run forceload {action} {cx1 * 16} {cz * 16} {cx2 * 16} {cz * 16}"
        for cz in range(cz1, cz2 + 1)
    ]


@contextmanager
def forceloaded(
    rcon: Rcon,
    dim: str,
    grid_shape: tuple[int, int, int],
    origin: tuple[int, int, int],
    facing: str,
) -> Iterator[None]:
    """Keeps the chunks under a build loaded while the with block runs."""
    try:
        for cmd in forceload_commands(dim, "add", grid_shape, origin, facing):
            rcon.command(cmd)
        yield
    finally:
        for cmd in forceload_commands(dim, "remove", grid_shape, origin, facing):
            try:
                rcon.command(cmd)
            except Exception as e:  # the other rows are still released
                logger.warning("Couldn't release chunks (%s): %s", cmd, e)
