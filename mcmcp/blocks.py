"""Block ids and states: colours, stairs and slabs of a block, turning states to the build's direction."""
from __future__ import annotations

import functools
import hashlib
import json
import re

import numpy as np

from . import colours, config

AIR = "minecraft:air"

CLOCKWISE = ["north", "east", "south", "west"]
QUARTER_TURNS = {facing: k for k, facing in enumerate(CLOCKWISE)}  # clockwise, from design space to the world

# Blocks that face north when no facing is given (and signs, banners and heads with rotation=0).
_FACES_NORTH_RE = re.compile(
    r"minecraft:(?:\w+_(?:stairs|door|trapdoor|fence_gate|bed|glazed_terracotta|button|chest|shelf|golem_statue"
    r"|wall_(?:sign|hanging_sign|banner|head|skull|fan|torch))"
    r"|(?:chipped_|damaged_)?anvil|barrel|bee_nest|beehive|bell|big_dripleaf(?:_stem)?|small_dripleaf|blast_furnace"
    r"|calibrated_sculk_sensor|(?:soul_)?campfire|carved_pumpkin|chest|chiseled_bookshelf|cocoa|comparator"
    r"|decorated_pot|dispenser|dried_ghast|dropper|furnace|grindstone|jack_o_lantern|ladder|leaf_litter|lectern"
    r"|lever|loom|pink_petals|(?:sticky_)?piston|repeater|smoker|stonecutter|tripwire_hook|wall_torch|wildflowers)"
)
_ROTATES_RE = re.compile(r"minecraft:\w+_(?:banner|head|sign|skull)")  # after _FACES_NORTH_RE: not the wall ones


def base_id(block: str) -> str:
    """The id without its states."""
    return block.split("[", 1)[0]


def states(block: str) -> dict[str, str]:
    """The states written in a block string, in order."""
    inside = block.partition("[")[2].rstrip("]")
    pairs = (part.partition("=") for part in inside.split(","))
    return {key.strip(): value.strip() for key, sep, value in pairs if sep}


def with_states(base: str, new: dict[str, str]) -> str:
    """A block string from an id and its states."""
    return f"{base}[{','.join(f'{k}={v}' for k, v in new.items())}]" if new else base


def set_state(block: str, key: str, value: str) -> str:
    """Set one block state, replacing any existing value for key."""
    new = states(block)
    new.pop(key, None)
    return with_states(base_id(block), {**new, key: value})


def with_persistent_leaves(block: str) -> str:
    """Leaves get persistent=true so they don't decay."""
    return set_state(block, "persistent", "true") if base_id(block).endswith("_leaves") else block


def _turned(value: str, k: int) -> str:
    """The value with every compass word in it turned, e.g. ascending_east or north_up."""
    return "_".join(CLOCKWISE[(QUARTER_TURNS[w] + k) % 4] if w in QUARTER_TURNS else w for w in value.split("_"))


def rotate_state(block: str, facing: str) -> str:
    """Rotate block states from design space (north = away from the player) to the world direction facing.
    A block that faces north by default gets its turned facing written out."""
    if facing not in QUARTER_TURNS:
        raise ValueError(f"Unknown facing: {facing!r}")
    k = QUARTER_TURNS[facing]
    base, old = base_id(block), states(block)
    if k == 0:
        return block
    if "facing" not in old and _FACES_NORTH_RE.fullmatch(base):
        old["facing"] = "north"
    elif "rotation" not in old and "facing" not in old and _ROTATES_RE.fullmatch(base):
        old["rotation"] = "0"
    new = {}
    for key, value in old.items():
        if key in QUARTER_TURNS:  # sides of fences, panes, walls, vines
            key = _turned(key, k)
        elif key in ("facing", "orientation"):
            value = _turned(value, k)
        elif key == "shape" and base.endswith("rail"):
            value = _turned(value, k)
            value = {"south_north": "north_south", "west_east": "east_west", "east_south": "south_east",
                     "west_south": "south_west", "west_north": "north_west", "east_north": "north_east"}.get(value, value)
        elif key == "axis" and k % 2:
            value = {"x": "z", "z": "x"}.get(value, value)
        elif key == "rotation" and value.isdigit():
            value = str((int(value) + 4 * k) % 16)
        new[key] = value
    return with_states(base, new)


@functools.cache
def colour_table() -> dict[str, list[int]]:
    """Block id -> average texture colour (block_colors.json)."""
    return json.loads(config.BLOCK_COLORS_FILE.read_text(encoding="utf-8"))


def block_color(block: str) -> tuple[int, int, int]:
    """Average texture colour of a block; unknown ids get a stable made-up colour."""
    base = base_id(block)  # states don't change the colour
    rgb = colour_table().get(base) or hashlib.md5(base.encode("utf-8")).digest()[:3]
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


@functools.cache
def stair_slab_variants() -> dict[str, tuple[str | None, str | None]]:
    """Full block id -> (slab id, stairs id) for the blocks that have at least one of them,
    guessed from the ids in block_colors.json (stone_bricks -> stone_brick_slab, oak_planks -> oak_slab)."""
    ids = set(colour_table())
    variants = {}
    for block in ids - {"minecraft:bamboo", "minecraft:bamboo_block"}:  # the plant and the log, not the planks
        stems = [block, block.removesuffix("s"), block.removesuffix("_planks"), block.removesuffix("_block")]
        slab = next((f"{s}_slab" for s in stems if f"{s}_slab" in ids), None)
        stairs = next((f"{s}_stairs" for s in stems if f"{s}_stairs" in ids), None)
        if slab or stairs:
            variants[block] = (slab, stairs)
    return variants


# Blocks whose id changed between Minecraft versions: the other name is tried when a server refuses one.
OTHER_NAMES = {"minecraft:chain": "minecraft:iron_chain", "minecraft:iron_chain": "minecraft:chain"}

_STAND_INS = {
    "sand": "smooth_sandstone", "suspicious_sand": "smooth_sandstone", "red_sand": "smooth_red_sandstone",
    "gravel": "andesite", "suspicious_gravel": "andesite", "water": "light_blue_stained_glass",
    "powder_snow": "snow_block", "bedrock": "cobbled_deepslate", "reinforced_deepslate": "chiseled_deepslate",
    "pointed_dripstone": "dripstone_block", "dragon_egg": "obsidian", "barrier": "glass", "tnt": "red_concrete",
    "lava": "orange_stained_glass", "fire": "orange_stained_glass", "soul_fire": "light_blue_stained_glass",
}


def is_banned(block: str) -> bool:
    """Whether a block is never placed (config.BANNED_BLOCKS and every concrete powder, which falls)."""
    base = base_id(block).strip()
    return base in config.BANNED_BLOCKS or base.endswith("_concrete_powder")


def stand_in(block: str) -> str:
    """The look-alike that is placed instead of a banned block."""
    name = base_id(block).removeprefix("minecraft:")
    if name.endswith("_concrete_powder"):
        return "minecraft:" + name.removesuffix("_powder")
    return "minecraft:" + _STAND_INS[name] if name in _STAND_INS else config.FALLBACK_BLOCK


def nearest_common(block: str) -> str:
    """The block of palette.json with the closest colour, for a block that the server doesn't know."""
    if base_id(block) not in colour_table():
        return config.FALLBACK_BLOCK
    ids, labs = common_blocks()
    return ids[int(colours.nearest_rgb(np.array([block_color(block)]), labs)[0])]


@functools.cache
def common_blocks() -> tuple[list[str], np.ndarray]:
    """The full, plain blocks of palette.json and their CIELAB colours (k, 3)."""
    table = json.loads(config.PALETTE_FILE.read_text(encoding="utf-8"))
    return list(table), colours.rgb_to_lab(np.array(list(table.values())))
