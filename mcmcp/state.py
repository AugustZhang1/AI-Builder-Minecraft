"""What the running service remembers about its players: designs, previews, selections. The keys are player_key(name)."""
from __future__ import annotations

from pathlib import Path
import threading
from typing import NamedTuple

import numpy as np

from .build import DetailBox
from .region import Box as WorldBox

Design = tuple[np.ndarray, list[str], list[DetailBox]]  # block grid, palette, stairs/slabs and detail blocks

STOP = threading.Event()  # set by !designstop; the running step ends at its next check


class Preview(NamedTuple):
    """A player's ghost preview in the world."""

    origin: tuple[int, int, int]
    facing: str
    dim: str
    shape: tuple[int, int, int]  # the design grid's shape
    count: int                   # entities summoned
    edit: PendingEdit | None = None  # the !edit it shows, which lives only as long as its hologram
    whole: bool = True           # False if an error came while it was summoned


class Source(NamedTuple):
    """What !designfix needs to change a player's last design."""

    description: str
    image_png: bytes | None
    limits: tuple[int, int, int]
    dir: Path  # the design's folder, with its response.txt and preview.png


class PendingEdit(NamedTuple):
    """An !edit shown as a hologram, waiting for !place."""

    dim: str
    box: WorldBox                # the selection in the world
    grid: np.ndarray             # the blocks read at !edit
    palette: list[str]
    new_grid: np.ndarray         # the same with the AI's edits
    new_palette: list[str]
    changed: np.ndarray          # the cells that differ


LAST_DESIGNS: dict[str, Design] = {}
LAST_SOURCES: dict[str, Source] = {}
PREVIEWS: dict[str, Preview] = {}
EDIT_CORNERS: dict[str, dict[int, tuple[tuple[int, int, int], str]]] = {}  # {1 or 2: (block, dimension)}


def player_key(player: str) -> str:
    """The player's key in the dicts above."""
    return player.strip().lower()
