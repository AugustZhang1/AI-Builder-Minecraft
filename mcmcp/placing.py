"""Putting designs into the world over RCON: placing the blocks and showing hologram previews."""
from __future__ import annotations

from collections.abc import Callable
import logging
import time
from typing import Any

import numpy as np

from . import animate, blocks as blocklib, build, config, ghost
from .build import DetailBox
from .chat import send_message
from .errors import PlacementError
from .rcon import Rcon
from .state import PREVIEWS, STOP, Design, PendingEdit, Preview, player_key
from .world import check_design_room, forceloaded, world_limits

logger = logging.getLogger("mcmcp")

CHUNK_LOAD_SECONDS = 30  # how long placing waits for the build's chunks to load or generate


def _volume(box: tuple) -> int:
    return (box[3] - box[0] + 1) * (box[4] - box[1] + 1) * (box[5] - box[2] + 1)


def _seconds(volume: int) -> float:
    """How long a /fill of this many blocks may take of the placing time."""
    return max(config.MIN_COMMAND_DELAY, volume / config.BLOCKS_PER_SECOND)


def estimate_seconds(fill_boxes: list[build.Box]) -> float:
    """How long placing the boxes takes on a server that keeps up."""
    return sum(_seconds(_volume(box)) for box in fill_boxes)


def format_estimate(seconds: float) -> str:
    """Format seconds as 'about N minutes' (>= 90 s) or 'about N seconds'."""
    return f"about {round(seconds / 60)} minutes" if seconds >= 90 else f"about {round(seconds)} seconds"


class Pacer:
    """Rate limit for placement commands. Waits add up and are slept once they reach one
    game tick, since short sleeps round up to about 15 ms on Windows."""

    def __init__(self) -> None:
        self.owed = 0.0
        self.last = time.perf_counter()

    def wait(self, vol: int) -> bool:
        """Call after each command, with its number of blocks. Returns True if STOP was set."""
        now = time.perf_counter()
        spent, self.last = now - self.last, now
        # A server that is slow to answer is busy: it gets a break as long as it took.
        rest = spent if spent > config.SLOW_REPLY else 0.0
        self.owed = max(0.0, self.owed + max(_seconds(vol) - spent, rest))
        if self.owed < 0.05:
            return STOP.is_set()
        stopped = STOP.wait(self.owed)
        self.owed, self.last = 0.0, time.perf_counter()
        return stopped


def block_rejected(reply: str) -> bool:
    """True if the server refused a command's block (a parse error: unknown block or state).
    Replies are checked by content, not by how they start: all RCON connections share one
    reply buffer, so another RCON client's output can be mixed into ours."""
    return "<--[HERE]" in reply


class Filler:
    """Places boxes of blocks with /fill, turned to the build's direction."""

    def __init__(self, rcon: Rcon, size_x: int, origin: tuple[int, int, int], facing: str, dim: str) -> None:
        self.rcon, self.size_x, self.origin, self.facing, self.dim = rcon, size_x, origin, facing, dim
        self.placed = 0  # blocks so far
        self.swaps: dict[str, str | None] = {}  # refused block -> what is placed instead (None: nothing)

    def fill(self, box: tuple, block: str, replace_refused: bool) -> int:
        """Fill a box (design coordinates) and return its number of blocks. A block the server refuses is
        tried under its other name, and then as the nearest plain block if replace_refused is set."""
        choices = [self.swaps.get(block, block)]
        if block not in self.swaps:
            base = blocklib.base_id(block)
            if base in blocklib.OTHER_NAMES:
                choices.append(blocklib.OTHER_NAMES[base] + block[len(base):])
            if replace_refused:
                choices += [blocklib.nearest_common(block), config.FALLBACK_BLOCK]
        corners = " ".join(map(str, build.box_to_world((*box[:6], 0), self.size_x, self.origin, self.facing, config.GAP)))
        for choice in choices:
            if choice is None:
                return 0
            state = blocklib.rotate_state(choice, self.facing)
            reply = self.rcon.command(f"execute in {self.dim} run fill {corners} {state}")
            if "not loaded" in reply.lower():
                raise PlacementError(
                    f"Stopped after {self.placed:,} blocks: the build area is no longer loaded. Stay close to it."
                )
            if not block_rejected(reply):
                if choice != block and block not in self.swaps:
                    logger.warning("The server doesn't know %s; placing %s instead", block, choice)
                    self.swaps[block] = choice
                count = 0 if choice == blocklib.AIR else _volume(box)  # air cuts openings, it is not a block
                self.placed += count
                return count
            logger.warning("Block %s refused by the server: %s", state, reply.strip())
        self.swaps[block] = None
        return 0


def place_grid(
    filler: Filler,
    grid: np.ndarray,
    palette: list[str],
    send: Callable[[str], Any],
    driver: Callable[[list[build.Box], Callable[[build.Box], int]], Any] | None = None,
) -> None:
    """Places a block grid with /fill commands, bottom layer first.
    With a driver (the build animation), driver(boxes, place_one) decides the order and the
    pace; place_one(box) places one box and returns its block count."""
    total = int(np.count_nonzero(grid))
    if total == 0:
        return
    names = [blocklib.with_persistent_leaves(blocklib.stand_in(b) if blocklib.is_banned(b) else b) for b in palette]
    milestones = [25, 50, 75]
    done = 0

    def place_one(box: build.Box) -> int:
        nonlocal done
        filler.fill(box, names[box[6]], replace_refused=True)
        done += _volume(box)
        passed = [m for m in milestones if done * 100 >= m * total]
        if passed:
            del milestones[: len(passed)]
            send(f"Placing blocks... {passed[-1]}%")
        return _volume(box)

    boxes = build.boxes(grid, config.FILL_MAX_VOLUME)
    if driver is not None:
        driver(boxes, place_one)
        return
    pacer = Pacer()
    for box in boxes:
        if STOP.is_set() or pacer.wait(place_one(box)):
            break


def place_details(filler: Filler, dboxes: list[DetailBox]) -> None:
    """Places detail boxes in list order. Blocks the server refuses are left out."""
    pacer = Pacer()
    for box in dboxes:
        if STOP.is_set():
            break
        filler.fill(box, box[6], replace_refused=False)
        if pacer.wait(_volume(box)):
            break


def detail_block_count(dboxes: list[DetailBox]) -> int:
    return sum(_volume(box) for box in dboxes if box[6] != blocklib.AIR)


def place_design(
    rcon: Rcon,
    player: str,
    design: Design,
    origin: tuple[int, int, int],
    facing: str,
    dim: str,
    start_time: float,
    crew: animate.Crew | None = None,
    summon_crew: bool = False,
) -> None:
    """Force-loads the build's chunks (so it can be bigger than the render distance), places it,
    and always releases the chunks again.
    summon_crew: summon the builder crew once the chunks are force-loaded, for !place whose spot
    can be far from the player; it is removed again before the chunks are released."""
    shape = design[0].shape
    with forceloaded(rcon, dim, shape, origin, facing):
        summoned: animate.Crew | None = None
        try:
            if summon_crew:
                rcon.command(animate.kill_crew_command())
                summoned = crew = animate.Crew(rcon, dim, player, origin, facing, config.CREW_SIZE)
                crew.summon(shape[0])
            _place_loaded(rcon, player, design, origin, facing, dim, start_time, crew)
        finally:
            if summoned is not None:
                summoned.remove()


def _place_loaded(
    rcon: Rcon,
    player: str,
    design: Design,
    origin: tuple[int, int, int],
    facing: str,
    dim: str,
    start_time: float,
    crew: animate.Crew | None,
) -> None:
    """Room check, placing and completion messages.
    With a crew (the build animation), scaffolding goes up first if the ring around the build is
    free too, the crew places the build tile by tile, and the scaffolding comes down again before
    the detail blocks."""
    grid, palette, dboxes = design
    send = lambda msg: send_message(rcon, player, msg)
    X, Y, Z = grid.shape

    status, ring_free = check_design_room(rcon, origin, facing, dim, grid, dboxes)
    deadline = time.monotonic() + CHUNK_LOAD_SECONDS
    while status == "not_loaded" and time.monotonic() < deadline:  # force-loaded chunks take a moment
        time.sleep(0.25)
        status, ring_free = check_design_room(rcon, origin, facing, dim, grid, dboxes)
    if status == "not_loaded":
        send("Part of the build area didn't load in time. Type !place to try again.")
        return
    if status == "blocked":
        send(f"The design ({X}x{Y}x{Z}) is blocked here. Move to open ground and type !place.")
        return

    total_blocks = int(np.count_nonzero(grid)) + detail_block_count(dboxes)
    send(f"Placing {total_blocks:,} blocks...")

    driver = None
    scaffold: animate.Scaffold | None = None
    if crew is not None:
        if ring_free:
            scaffold = animate.Scaffold(rcon, dim, origin, facing, grid.shape)
            scaffold.raise_(STOP.wait)
        driver = lambda boxes, place_one: crew.build(grid.shape, boxes, place_one, STOP.wait)
    filler = Filler(rcon, X, origin, facing, dim)
    try:
        place_grid(filler, grid, palette, send, driver=driver)
    finally:
        if scaffold is not None:
            scaffold.lower()
    if not STOP.is_set():
        place_details(filler, dboxes)

    if STOP.is_set():
        send(f"Stopped after {filler.placed:,} blocks.")
    else:
        minutes, seconds = divmod(int(time.time() - start_time), 60)
        send(f"Done: {total_blocks:,} blocks in {minutes}m {seconds}s.")


def clear_preview(rcon: Rcon, player: str) -> None:
    """Removes the player's ghost preview, if any. Entities in unloaded chunks can't be killed,
    so if some are left the preview's chunks are force-loaded until they are gone (or
    config.GHOST_CLEAR_SECONDS pass)."""
    key = player_key(player)
    p = PREVIEWS.get(key)
    if p is None:
        return
    kill = ghost.kill_command(player)
    killed = ghost.killed_count(rcon.command(kill))
    if killed < p.count:
        with forceloaded(rcon, p.dim, p.shape, p.origin, p.facing):
            deadline = time.monotonic() + config.GHOST_CLEAR_SECONDS
            while killed < p.count and time.monotonic() < deadline:
                time.sleep(0.25)
                killed += ghost.killed_count(rcon.command(kill))
    PREVIEWS.pop(key, None)  # only now: if a command failed, the record stays for a later retry


def clear_edit(rcon: Rcon, player: str) -> None:
    """Removes the player's hologram if it shows an !edit, so that !place means their design again."""
    shown = PREVIEWS.get(player_key(player))
    if shown is not None and shown.edit is not None:
        clear_preview(rcon, player)


def show_hologram(
    rcon: Rcon,
    player: str,
    grid: np.ndarray,
    palette: list[str],
    origin: tuple[int, int, int],
    facing: str,
    dim: str,
    inflate: float = 0.0,
    edit: PendingEdit | None = None,
) -> tuple[int, bool]:
    """Summons the hologram of a block grid and keeps it in PREVIEWS (inflate: see ghost.summon_commands;
    edit: the !edit it shows).
    Returns (the size of its cubes in blocks, whether part of it could not be shown)."""
    k, boxes = ghost.ghost_boxes(grid, config.GHOST_MAX_ENTITIES)
    pacer = Pacer()
    shown = 0
    whole = False
    try:
        for cmd in ghost.summon_commands(boxes, palette, grid.shape[0], origin, facing, dim, player, inflate):
            shown += "Summoned" in rcon.command(cmd)
            pacer.wait(1)
        whole = True
    finally:  # also after an error, so that what is there can be removed again
        PREVIEWS[player_key(player)] = Preview(origin, facing, dim, grid.shape, shown, edit, whole)
    return k, shown < len(boxes)


def show_preview(
    rcon: Rcon,
    player: str,
    design: Design,
    origin: tuple[int, int, int],
    facing: str,
    dim: str,
) -> None:
    """Replaces the player's ghost preview with a hologram of the design at origin and tells them."""
    clear_preview(rcon, player)
    k, cut = show_hologram(rcon, player, *build.stamp_details(*design), origin, facing, dim)
    X, Y, Z = design[0].shape
    send_message(
        rcon,
        player,
        f"Preview: {X}x{Y}x{Z}"
        + (f" in {k}-block cubes" if k > 1 else "")
        + ("; part of it is too far away to show" if cut else "")
        + ".",
    )
    send_message(
        rcon,
        player,
        "Type !place to build it there, !move to move it to where you stand, "
        "!designfix <changes> to change it, !interior to furnish the inside, or !designstop to remove it.",
    )


def design_preview(key: str) -> Preview | None:
    """The player's design preview. An !edit hologram is not one: its spot is the edited box."""
    p = PREVIEWS.get(key)
    return None if p is None or p.edit is not None else p


def misfit(grid: np.ndarray, origin: tuple[int, int, int], dim: str) -> str | None:
    """Why the grid can't go at origin (too close to the world top or too big), or None if it fits."""
    try:
        w, d, t = world_limits(origin[1], dim)
    except ValueError as e:
        return str(e)
    X, Y, Z = grid.shape
    if X > w or Y > d or Z > t:
        return f"The design ({X}x{Y}x{Z}) does not fit here (limits {w}x{d}x{t})."
    return None
