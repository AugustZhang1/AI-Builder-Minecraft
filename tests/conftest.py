"""Shared test helpers: a small pretend Minecraft world behind an Rcon-like object, and simple meshes."""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_TEMP = Path(tempfile.mkdtemp(prefix="mcmcp-tests-"))  # before mcmcp.config is imported: it reads these
for _name in ("WORK", "SERVER", "STATUE", "MODEL"):
    os.environ[f"MCMCP_{_name}_DIR"] = str(_TEMP / _name.lower())

from mcmcp import chat, commands, config, state  # noqa: E402
from mcmcp.rcon import RconError  # noqa: E402

GROUND = -61  # the y of the pretend world's grass; players stand on it


class World:
    """An Rcon stand-in that keeps the blocks, holograms and builders in memory, and answers the commands
    the builder uses the way a server does."""

    def __init__(self) -> None:
        self.blocks: dict[tuple[int, int, int], str] = {}
        self.entities: list[tuple[str, str]] = []  # (type, the whole summon command)
        self.loaded: set[str] = set()
        self.commands: list[str] = []
        self.said: list[str] = []
        self.unknown: set[str] = set()  # block ids this server doesn't have
        self.fail = ""  # a command with this text gets no reply
        self.pos, self.yaw, self.dim = (0.5, float(GROUND + 1), 0.5), 0.0, "minecraft:overworld"

    def block(self, x: int, y: int, z: int) -> str:
        return self.blocks.get((x, y, z), "minecraft:grass_block" if y == GROUND else "minecraft:air")

    def command(self, cmd: str) -> str:
        assert len(cmd.encode("utf-8")) <= 1400, "too long for one RCON packet"
        self.commands.append(cmd)
        if self.fail and self.fail in cmd:
            raise RconError("no reply from the server")
        body = re.sub(r"^execute in \S+ (?:run )?", "", cmd)
        word = body.split()[0]
        return getattr(self, f"_{word}", lambda body: "")(body)

    def _data(self, body: str) -> str:
        if body.endswith(" Pos"):
            return "Steve has the following entity data: [{}d, {}d, {}d]".format(*self.pos)
        if body.endswith(" Rotation"):
            return f"Steve has the following entity data: [{self.yaw}f, 0.0f]"
        if body.endswith(" Dimension"):
            return f'Steve has the following entity data: "{self.dim}"'
        return ""

    def _if(self, body: str) -> str:
        words = body.split()
        if words[1] == "block":
            free = self.block(*map(int, words[2:5])) == "minecraft:air"
        else:
            x1, y1, z1, x2, y2, z2 = map(int, words[2:8])
            free = not any(
                x1 <= x <= x2 and y1 <= y <= y2 and z1 <= z <= z2 for x, y, z in self.blocks
            ) and not y1 <= GROUND <= y2
        return "Test passed" if free else "Test failed"

    def _fill(self, body: str) -> str:
        m = re.fullmatch(r"fill ((?:-?\d+ ){6})(\S+?)(?: replace (\S+))?", body)
        assert m, f"not a /fill the server takes: {body}"
        block, replace = m[2], m[3]
        if block.split("[")[0] in self.unknown:
            return f"Unknown block type '{block}'...{block}<--[HERE]"
        x1, y1, z1, x2, y2, z2 = map(int, m[1].split())
        assert (x2 - x1 + 1) * (y2 - y1 + 1) * (z2 - z1 + 1) <= 32768
        count = 0
        for x in range(x1, x2 + 1):
            for y in range(y1, y2 + 1):
                for z in range(z1, z2 + 1):
                    if replace and self.block(x, y, z).split("[")[0] != replace:
                        continue
                    count += 1
                    if block == "minecraft:air":
                        self.blocks.pop((x, y, z), None)
                    else:
                        self.blocks[x, y, z] = block
        return f"Successfully filled {count} block(s)" if count else "No blocks were filled"

    def _summon(self, body: str) -> str:
        self.entities.append((body.split()[1], body))
        return "Summoned new thing"

    def _kill(self, body: str) -> str:
        kind = re.search(r"type=([\w:]+)", body)[1]
        tags = re.findall(r"tag=(\w+)", body)
        gone = [e for e in self.entities if e[0] == kind and all(f'"{t}"' in e[1] for t in tags)]
        self.entities = [e for e in self.entities if e not in gone]
        return f"Killed {len(gone)} entities" if len(gone) != 1 else "Killed Thing"

    def _forceload(self, body: str) -> str:
        _, action, area = body.split(maxsplit=2)
        self.loaded.add(area) if action == "add" else self.loaded.discard(area)
        return ""

    def _tellraw(self, body: str) -> str:
        self.said.append(re.search(r'"text": "(.*?)", "color"', body)[1])
        return ""


@pytest.fixture
def world() -> World:
    return World()


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    """Every test starts with nothing remembered, its own folders, and no waiting."""
    for memory in (state.LAST_DESIGNS, state.LAST_SOURCES, state.PREVIEWS, state.EDIT_CORNERS):
        memory.clear()
    state.STOP.clear()
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "SETTINGS_FILE", tmp_path / "work" / "settings.json")
    monkeypatch.setattr(config, "SERVER_DIR", tmp_path / "server")
    monkeypatch.setattr(config, "OPS_FILE", tmp_path / "ops.json")
    monkeypatch.setattr(config, "BLOCKS_PER_SECOND", 10**9)
    monkeypatch.setattr(config, "MIN_COMMAND_DELAY", 0.0)
    monkeypatch.setattr(config, "STATUE_DIR", tmp_path / "statues")
    monkeypatch.setattr(config, "STATUE_EYES", False)  # its models would be downloaded
    monkeypatch.setattr(chat, "listener", None)
    config.OPS_FILE.write_text('[{"name": "Steve"}]')


@pytest.fixture
def say(world):
    """say("!command") runs a chat command for Steve, waits for it, and returns the new messages."""
    import threading

    lock = threading.Lock()

    def run(message: str, player: str = "Steve", wait: bool = True) -> list[str]:
        before = len(world.said)
        commands.handle_chat_line(player, message, world, lock)
        if wait:
            assert lock.acquire(timeout=30), "the command did not finish"
            lock.release()
        return world.said[before:]

    run.lock = lock
    return run


def cuboid(x1, y1, z1, x2, y2, z2) -> np.ndarray:
    """A closed box as triangles (12, 3, 3) that face outward."""
    import trimesh

    box = trimesh.creation.box(bounds=[(x1, y1, z1), (x2, y2, z2)])
    return np.array(box.triangles, dtype=np.float64)


def answer(blocks: str, scad: str) -> str:
    """An AI answer with a design."""
    return f"```json\n{blocks}\n```\n\n```openscad\n{scad}\n```\n"
