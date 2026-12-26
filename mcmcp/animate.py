"""Animated construction helpers for !design: corner markers, scaffolding, and armor-stand crew."""
from __future__ import annotations

from collections.abc import Callable
import logging
import math
import threading
import time

import numpy as np

from . import build, config
from .rcon import Rcon

logger = logging.getLogger(__name__)

CREW_TAG = "mcmcp_crew"
SURVEY_SECONDS = 2.0
SCAFFOLD_SPACING = 8
SCAFFOLD_LAYER_SECONDS = 0.1
MAX_SCAFFOLD_SECONDS = 5  # for putting it up, and again for taking it down
CREW_COLOURS = (0xD87F33, 0x835432, 0x3C44AA)  # orange, brown, blue workwear

TILE_MAX = 8
STEP_SECONDS = 0.2      # one hop of every builder
MAX_BUILD_SECONDS = 60  # builders carry more tiles per hop on big builds, to finish in about this time
MAX_POOFS = 4           # particle clouds per landing
MIN_CREW = 3
MAX_CREW = 8
TILES_PER_WORKER = 30
CREW_MARKER = True

CREW_YAWS = {
    "south": 0,
    "west": 90,
    "north": 180,
    "east": -90,
}


def _send(rcon: Rcon, command: str) -> str:
    """Runs a command of the animation. A failed one is logged and never stops a build."""
    try:
        return rcon.command(command)
    except Exception as e:
        logger.warning("Animation command failed: %s", e)
        return ""


def kill_crew_command() -> str:
    """Command to kill all MCMCP crew armor stands across all dimensions."""
    return f"kill @e[type=minecraft:armor_stand,tag={CREW_TAG}]"


def corner_particle_commands(
    dim: str,
    origin: tuple[int, int, int],
    facing: str,
    size: int,
) -> list[str]:
    """Commands marking the 4 ground corners of the plot with happy villager particles."""
    corners = [(0, 0), (size - 1, 0), (0, size - 1), (size - 1, size - 1)]
    cmds: list[str] = []
    for x, y in corners:
        wx, wy, wz = build.to_world(x, y, 0, size, origin, facing, config.GAP)
        cmd = (
            f"execute in {dim} run particle minecraft:happy_villager "
            f"{wx + 0.5} {wy + 1} {wz + 0.5} 0 1 0 0 10"
        )
        cmds.append(cmd)
    return cmds


class Survey:
    """Daemon thread that periodically sends survey commands (e.g. corner particles)."""

    def __init__(self, rcon: Rcon, commands: list[str], interval: float = SURVEY_SECONDS) -> None:
        self.rcon = rcon
        self.commands = list(commands)
        self.interval = interval
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            self.stop()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _send_all(self) -> None:
        for cmd in self.commands:
            _send(self.rcon, cmd)

    def _run(self) -> None:
        self._send_all()
        while not self._stop_event.wait(self.interval):
            self._send_all()

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t and t.is_alive():
            if threading.current_thread() != t:
                t.join(timeout=1.0)


def scaffold_columns(shape: tuple[int, int, int]) -> list[tuple[int, int]]:
    """Design (x, y) cells on the ring 1 block outside the grid footprint."""
    sx, sy, _sz = shape
    cols = [(-1, -1), (sx, -1), (-1, sy), (sx, sy)]
    cols += [(x, y) for x in range(-1, sx + 1, SCAFFOLD_SPACING) for y in (-1, sy)]
    cols += [(x, y) for y in range(-1, sy + 1, SCAFFOLD_SPACING) for x in (-1, sx)]
    return list(dict.fromkeys(cols))


class Scaffold:
    """Temporary scaffolding ring raised bottom-up and lowered top-down."""

    def __init__(
        self,
        rcon: Rcon,
        dim: str,
        origin: tuple[int, int, int],
        facing: str,
        shape: tuple[int, int, int],
    ) -> None:
        self.rcon = rcon
        self.dim = dim
        self.origin = origin
        self.facing = facing
        self.shape = shape
        self.columns: list[tuple[int, int]] = []
        steps = MAX_SCAFFOLD_SECONDS / SCAFFOLD_LAYER_SECONDS
        self.layers = max(1, math.ceil(shape[2] / steps))  # how many go up or down at a time

    def _fill(self, box: tuple[int, int, int, int, int, int], block: str, replace: str) -> str:
        """Fills a box of design cells where the block to replace is."""
        corners = build.box_to_world((*box, 0), self.shape[0], self.origin, self.facing, config.GAP)
        return _send(self.rcon, f"execute in {self.dim} run fill {' '.join(map(str, corners))} {block} replace {replace}")

    def raise_(self, wait: Callable[[float], bool]) -> None:
        """Raise scaffolding columns bottom-up where they have ground to stand on."""
        self.columns = []
        for x, y in scaffold_columns(self.shape):
            wx, wy, wz = build.to_world(x, y, 0, self.shape[0], self.origin, self.facing, config.GAP)
            ground = _send(self.rcon, f"execute in {self.dim} if block {wx} {wy - 1} {wz} #minecraft:replaceable")
            if ground.startswith("Test passed"):
                continue  # nothing to stand on
            for free in ("minecraft:air", "minecraft:short_grass"):
                if self._fill((x, y, 0, x, y, 0), "minecraft:scaffolding[distance=0]", free).startswith("Successfully"):
                    self.columns.append((x, y))
                    break
        top = self.shape[2] - 1
        for z in range(1, top + 1, self.layers) if self.columns else ():
            for x, y in self.columns:
                box = (x, y, z, x, y, min(top, z + self.layers - 1))
                self._fill(box, "minecraft:scaffolding[distance=0]", "minecraft:air")
            if wait(SCAFFOLD_LAYER_SECONDS):
                return

    def lower(self) -> None:
        """Tear down scaffolding top-down; safe to call anytime."""
        if not self.columns:
            return
        sx, sy, sz = self.shape
        for z in range(sz - 1, 0, -self.layers):
            low = max(1, z - self.layers + 1)
            for x1, y1, x2, y2 in ((-1, -1, sx, -1), (-1, sy, sx, sy), (-1, -1, -1, sy), (sx, -1, sx, sy)):
                self._fill((x1, y1, low, x2, y2, z), "minecraft:air", "minecraft:scaffolding")
            time.sleep(SCAFFOLD_LAYER_SECONDS)
        for x, y in self.columns:  # the ground layer was not checked: there may be scaffolding of a player
            self._fill((x, y, 0, x, y, 0), "minecraft:air", "minecraft:scaffolding")


def tiles(boxes: list[build.Box]) -> list[build.Box]:
    """Cut placement boxes into 1-high tiles of at most TILE_MAX x TILE_MAX, sorted by z."""
    result = [
        (x, y, z, min(x + TILE_MAX - 1, x2), min(y + TILE_MAX - 1, y2), z, val)
        for x1, y1, z1, x2, y2, z2, val in boxes
        for z in range(z1, z2 + 1)
        for y in range(y1, y2 + 1, TILE_MAX)
        for x in range(x1, x2 + 1, TILE_MAX)
    ]
    return sorted(result, key=lambda b: b[2])


def crew_size(n_tiles: int) -> int:
    """How many builders a build with this many tiles gets."""
    return max(MIN_CREW, min(MAX_CREW, math.ceil(n_tiles / TILES_PER_WORKER)))


def tile_top_centre(
    tile: build.Box,
    sx: int,
    origin: tuple[int, int, int],
    facing: str,
) -> tuple[float, float, float]:
    """World coordinate of the top centre of a 1-high design tile."""
    x1, y1, z1, x2, _, z2 = build.box_to_world(tile, sx, origin, facing, config.GAP)
    return (x1 + x2) / 2.0 + 0.5, float(y1 + 1), (z1 + z2) / 2.0 + 0.5


class Crew:
    """Armor stand construction crew that poses and builds block designs."""

    def __init__(
        self,
        rcon: Rcon,
        dim: str,
        player: str,
        origin: tuple[int, int, int],
        facing: str,
        size: int = 3,
    ) -> None:
        self.rcon = rcon
        self.dim = dim
        self.player = player
        self.origin = origin
        self.facing = facing
        self.size = size
        self.front_yaw = float(CREW_YAWS[facing])
        self.spots: list[tuple[float, float, float]] = []      # where each member was summoned
        self.positions: list[tuple[float, float, float]] = []  # where each member is
        self.yaws: list[float] = []
        self.arm_up: list[bool] = []

    def summon_command(self, i: int, x: float, y: float, z: float, yaw: float) -> str:
        """Command to summon armor stand for crew member i."""
        colour = CREW_COLOURS[i % len(CREW_COLOURS)]

        def clothes(dye: str) -> list[str]:
            worn = f'count:1,components:{{"minecraft:dyed_color":{dye}}}'
            return [f'{{id:"leather_{piece}",{worn}}}' for piece in ("boots", "leggings", "chestplate")]

        old, new = clothes(f"{{rgb:{colour}}}"), clothes(str(colour))
        head = f'{{id:"player_head",count:1,components:{{"minecraft:profile":{{name:"{self.player}"}}}}}}'
        tool = '{id:"iron_pickaxe",count:1}'
        return (
            f"execute in {self.dim} run summon minecraft:armor_stand {x} {y} {z} "
            f'{{Tags:["{CREW_TAG}","{CREW_TAG}_{i}"],{"Marker:1b," if CREW_MARKER else ""}Invulnerable:1b,NoGravity:1b,'
            f"ShowArms:1b,NoBasePlate:1b,DisabledSlots:4144959,Rotation:[{yaw}f,0f],"
            f"ArmorItems:[{','.join(old)},{head}],HandItems:[{tool},{{}}],"  # up to Minecraft 1.21.4
            f"equipment:{{feet:{new[0]},legs:{new[1]},chest:{new[2]},head:{head},mainhand:{tool}}}}}"  # from 1.21.5
        )

    def summon(self, plot_size: int, size: int | None = None) -> None:
        """Summon crew members facing the build along the front of the plot (more of them, if there are
        some already)."""
        self.size = size or self.size
        for i in range(len(self.spots), self.size):
            x = round(i * (plot_size - 1) / (self.size - 1)) if self.size > 1 else 0
            wx, wy, wz = build.to_world(x, -2, 0, plot_size, self.origin, self.facing, config.GAP)
            spot = (wx + 0.5, float(wy), wz + 0.5)
            self.spots.append(spot)
            self.positions.append(spot)
            self.yaws.append(self.front_yaw)
            self.arm_up.append(False)
            _send(self.rcon, self.summon_command(i, *spot, self.front_yaw))

    def _move(self, i: int, spot: tuple[float, float, float]) -> None:
        self.positions[i] = spot
        x, y, z = spot
        _send(self.rcon, f"execute in {self.dim} run tp @e[tag={CREW_TAG}_{i},limit=1] {x} {y} {z} {self.yaws[i]} 0")

    def _pose(self, i: int, pose: str) -> None:
        _send(self.rcon, f"execute in {self.dim} run data merge entity @e[tag={CREW_TAG}_{i},limit=1] {{Pose:{{{pose}}}}}")

    def _poof(self, spot: tuple[float, float, float]) -> None:
        x, y, z = spot
        _send(self.rcon, f"execute in {self.dim} run particle minecraft:poof {x} {y} {z} 0.4 0.4 0.4 0.02 8")

    def _land(self, i: int, job: list[build.Box], centres: np.ndarray, place_one: Callable[[build.Box], int]) -> int:
        """Member i comes down on the first tile of its job and places all of them."""
        self._move(i, tuple(centres[0].tolist()))
        placed = sum(place_one(tile) for tile in job)
        for spot in centres[:MAX_POOFS].tolist():
            self._poof(tuple(spot))
        self._pose(i, f"RightArm:[{-40 if self.arm_up[i] else -110}f,0f,0f]")
        self.arm_up[i] = not self.arm_up[i]
        return placed

    def _lift(self, i: int, target: np.ndarray) -> None:
        """Member i hops halfway to its next tile, turned toward it."""
        x, y, z = self.positions[i]
        tx, ty, tz = target.tolist()
        if (tx, tz) != (x, z):
            self.yaws[i] = math.degrees(math.atan2(x - tx, tz - z)) + 0.0
        self._move(i, ((x + tx) / 2, max(y, ty) + 1.0, (z + tz) / 2))

    def build(
        self,
        shape: tuple[int, int, int],
        boxes: list[build.Box],
        place_one: Callable[[build.Box], int],
        wait: Callable[[float], bool],
    ) -> bool:
        """The whole crew places the boxes tile by tile, layer by layer. In every step each member lands
        with its tiles and hops toward the nearest ones left. Returns True if stopped."""
        todo = tiles(boxes)
        self.summon(shape[0], max(self.size, crew_size(len(todo))))
        batch = max(1, math.ceil(len(todo) * STEP_SECONDS / MAX_BUILD_SECONDS / self.size))  # tiles per hop
        centres = np.array([tile_top_centre(t, shape[0], self.origin, self.facing) for t in todo]).reshape(-1, 3)
        layer = np.array([t[2] for t in todo])
        left = np.arange(len(todo))
        jobs: list[tuple[int, np.ndarray]] = []  # (member, its tiles), in the air

        while len(left) or jobs:
            started = time.monotonic()
            placed = 0
            for i, job in jobs:
                placed += self._land(i, [todo[t] for t in job], centres[job], place_one)
            jobs = []
            for i in range(self.size):
                if len(left) == 0:
                    break
                here = np.flatnonzero(layer[left] == layer[left[0]])  # the lowest layer with tiles left
                distance = ((centres[left[here]] - self.positions[i]) ** 2).sum(axis=1)
                nearest = here[np.argsort(distance, kind="stable")[:batch]]
                jobs.append((i, left[nearest]))
                left = np.delete(left, nearest)
                self._lift(i, centres[jobs[-1][1][0]])
            pause = max(STEP_SECONDS, placed / config.BLOCKS_PER_SECOND) - (time.monotonic() - started)
            if wait(max(0.0, pause)):
                return True

        for i, spot in enumerate(self.spots):  # back to the front, cheering
            self.yaws[i] = self.front_yaw
            self._move(i, spot)
            self._pose(i, "RightArm:[-150f,0f,0f],LeftArm:[-150f,0f,0f]")
            self._poof(spot)
        return wait(1.0)

    def remove(self) -> None:
        """Kill all crew armor stands."""
        _send(self.rcon, kill_crew_command())
