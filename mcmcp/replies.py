"""Reading the AI's answers. Small slips are repaired or left out; what can't be used raises BadReply."""
from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, NamedTuple

from . import blocks as blocklib, figure
from .build import DetailBox
from .errors import BadReply

logger = logging.getLogger("mcmcp")

MAX_PARTS = 40  # the prompt asks for at most 16; each one is a render of its own
MAX_DETAIL_BOX = 256  # blocks in one detail box, as the prompt says: enough for a carpet, not for a whole wall
PART_RE = re.compile(r"^[a-z0-9_]{1,32}$")
BLOCK_ID_RE = re.compile(r"^minecraft:[a-z0-9_]+$")
DETAIL_RE = re.compile(r"^minecraft:[a-z0-9_]+(\[[a-z0-9_]+=[a-z0-9_]+(,[a-z0-9_]+=[a-z0-9_]+)*\])?$")
FENCE_RE = re.compile(r"```([a-zA-Z0-9_-]*)[^\S\r\n]*\r?\n([\s\S]*?)(?:```|\Z)")
KEEP_RE = re.compile(r"\bKEEP\b")  # the exact word the review asks for
PICK_RE = re.compile(r"\b(?i:pick):?\s+\**([AB])\b")  # "PICK A" or "PICK B" (the letter in capitals)
_STRING = r'"(?:\\.|[^"\\])*"'
_COMMENT_RE = re.compile(_STRING + r"|//[^\n]*|/\*[\s\S]*?\*/")
_TRAILING_COMMA_RE = re.compile(_STRING + r"|,(?=\s*[}\]])")


class Reply(NamedTuple):
    """A design from the AI."""

    scad: str
    blocks: dict[str, str]  # part name -> block id; later parts win where they overlap
    mix: dict[str, dict[str, float]]
    details: list[DetailBox]
    raw: str  # the whole answer
    pose: dict | None = None  # how the figure turns and leans, and its face (figure.py)
    face: dict | None = None


def fences(text: str) -> list[tuple[str, str]]:
    """The fenced blocks of an answer as (language, content); a last one that was not closed counts too."""
    return [(lang.lower(), content) for lang, content in FENCE_RE.findall(text)]


def load_json(text: str) -> Any:
    """json.loads that also takes comments and trailing commas. Raises ValueError."""
    try:
        return json.loads(text)
    except ValueError:
        keep_strings = lambda m: m.group(0) if m.group(0).startswith('"') else ""
        return json.loads(_TRAILING_COMMA_RE.sub(keep_strings, _COMMENT_RE.sub(keep_strings, text)))


def keeps(answer: str) -> bool:
    """Whether a review says to keep the build as it is."""
    return KEEP_RE.search(FENCE_RE.sub("", answer)) is not None  # not inside a design's code


def picked(answer: str) -> int | None:
    """Which design the answer picks: 0 (A), 1 (B) or None."""
    m = PICK_RE.search(FENCE_RE.sub("", answer))  # not inside a design's code
    return None if m is None else "AB".index(m.group(1))


def parse_design(raw: str) -> Reply:
    """The design in an answer: the last json block with "blocks", and the last openscad block."""
    found = fences(raw)
    data = error = None
    for lang, content in found:
        if lang in ("json", "jsonc", "json5"):
            try:
                loaded = load_json(content)
            except ValueError as exc:
                error = exc
                continue
            if isinstance(loaded, dict) and isinstance(loaded.get("blocks"), dict):
                data = loaded
    if data is None:
        raise BadReply(f"Invalid JSON in ```json block: {error}" if error else
                       "No ```json block with a \"blocks\" object in the answer", raw)
    codes = [content.strip() for lang, content in found if lang in ("openscad", "scad") and content.strip()]
    if not codes:
        raise BadReply("No ```openscad block in the answer", raw)

    blocks: dict[str, str] = {}
    for part, block in data["blocks"].items():
        block = _block_id(block)
        if not PART_RE.match(part):
            raise BadReply(f"Invalid part name {part!r}: must match {PART_RE.pattern}", raw)
        if block is None:
            raise BadReply(f"Invalid block id {data['blocks'][part]!r} for part {part!r}", raw)
        blocks[part] = blocklib.stand_in(block) if blocklib.is_banned(block) else block
    code = next((c for c in reversed(codes) if all(_mentions(c, p) for p in blocks)), codes[-1])
    unused = [part for part in blocks if not _mentions(code, part)]
    if unused:
        logger.warning("Parts without code left out: %s", unused)
        blocks = {part: block for part, block in blocks.items() if part not in unused}
    if not 1 <= len(blocks) <= MAX_PARTS:
        raise BadReply(f"Expected 1-{MAX_PARTS} parts that the OpenSCAD code uses, got {len(blocks)}", raw)
    figure.apply_colors(data, blocks)
    pose, face = (value if isinstance(value, dict) and value else None for value in (data.get("pose"), data.get("face")))
    return Reply(code, blocks, parse_mix(data.get("mix", {})), parse_details(data.get("details", [])), raw, pose, face)


def _mentions(code: str, part: str) -> bool:
    return re.search(rf"\b{part}\b", code) is not None


def _block_id(block: Any) -> str | None:
    """A block for a part as a plain id: a missing "minecraft:" is added and states are taken off."""
    if not isinstance(block, str):
        return None
    block = blocklib.base_id(block).strip().lower()
    block = block if ":" in block else f"minecraft:{block}"
    return block if BLOCK_ID_RE.match(block) else None


def parse_mix(raw: Any) -> dict[str, dict[str, float]]:
    """Parse and validate texture mixes. An invalid mix is dropped and logged."""
    if not isinstance(raw, dict):
        logger.warning("Invalid mix: expected object/dict, got %s", type(raw).__name__)
        return {}

    result: dict[str, dict[str, float]] = {}
    for base_id, variants in raw.items():
        if not isinstance(base_id, str) or not BLOCK_ID_RE.match(base_id):
            logger.warning("Dropping mix: invalid base block id %r", base_id)
            continue
        if blocklib.is_banned(base_id):
            logger.warning("Dropping mix: banned base block id %r", base_id)
            continue
        if not isinstance(variants, dict):
            logger.warning("Dropping mix for %r: variants must be a dict, got %s", base_id, type(variants).__name__)
            continue
        if not (1 <= len(variants) <= 6):
            logger.warning("Dropping mix for %r: expected 1-6 variants, got %d", base_id, len(variants))
            continue

        valid = True
        parsed_variants: dict[str, float] = {}
        for var_id, weight in variants.items():
            if not isinstance(var_id, str) or not BLOCK_ID_RE.match(var_id):
                logger.warning("Dropping mix for %r: invalid variant id %r", base_id, var_id)
                valid = False
                break
            if blocklib.is_banned(var_id):
                logger.warning("Dropping mix for %r: banned variant id %r", base_id, var_id)
                valid = False
                break
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight <= 0 or not math.isfinite(weight):
                logger.warning("Dropping mix for %r: invalid weight %r for variant %r", base_id, weight, var_id)
                valid = False
                break
            parsed_variants[var_id] = float(weight)

        if valid:
            result[base_id] = parsed_variants

    return result


def parse_details(raw: Any, max_volume: int | None = MAX_DETAIL_BOX) -> list[DetailBox]:
    """Parse and validate detail blocks/boxes. Invalid entries are dropped and logged.
    max_volume is the biggest box allowed (None = no limit)."""
    if not isinstance(raw, list):
        logger.warning("Invalid details: expected list, got %s", type(raw).__name__)
        return []

    result: list[DetailBox] = []
    for entry in raw:
        if not isinstance(entry, (list, tuple)):
            logger.warning("Dropping detail entry: expected list/tuple, got %s", type(entry).__name__)
            continue

        if len(entry) == 4:
            x, y, z, block = entry
            x1 = x2 = x
            y1 = y2 = y
            z1 = z2 = z
        elif len(entry) == 7:
            x1, y1, z1, x2, y2, z2, block = entry
        else:
            logger.warning("Dropping detail entry: expected 4 or 7 elements, got %d", len(entry))
            continue

        coords = tuple(int(c) if isinstance(c, float) and c.is_integer() else c for c in (x1, y1, z1, x2, y2, z2))
        x1, y1, z1, x2, y2, z2 = coords
        if any(isinstance(c, bool) or not isinstance(c, int) for c in coords):
            logger.warning("Dropping detail entry: coordinates must be ints (no bools): %r", coords)
            continue

        if z1 < 0 or z2 < 0:
            logger.warning("Dropping detail entry: z coordinates must be >= 0: z1=%r, z2=%r", z1, z2)
            continue

        if not isinstance(block, str):
            logger.warning("Dropping detail entry: block must be a string, got %s", type(block).__name__)
            continue

        clean_block = re.sub(r"\s+", "", block)
        if ":" not in clean_block:
            clean_block = f"minecraft:{clean_block}"
        if not DETAIL_RE.match(clean_block):
            logger.warning("Dropping detail entry: block %r does not match DETAIL_RE", clean_block)
            continue

        if blocklib.is_banned(clean_block):
            logger.warning("Dropping detail entry: banned block %r", clean_block)
            continue

        sx1, sx2 = min(x1, x2), max(x1, x2)
        sy1, sy2 = min(y1, y2), max(y1, y2)
        sz1, sz2 = min(z1, z2), max(z1, z2)

        volume = (sx2 - sx1 + 1) * (sy2 - sy1 + 1) * (sz2 - sz1 + 1)
        if max_volume is not None and volume > max_volume:
            logger.warning("Dropping detail entry: box volume %d exceeds %d blocks", volume, max_volume)
            continue

        result.append((sx1, sy1, sz1, sx2, sy2, sz2, clean_block))

    return result


def parse_edits(answer: str) -> list[DetailBox]:
    """The edits in the last json block of an answer that furnishes or edits a build."""
    blocks = [content for lang, content in fences(answer) if lang == "json"]
    if not blocks:
        raise BadReply("No ```json block in the reply", answer)
    try:
        data = load_json(blocks[-1])
    except ValueError as exc:
        raise BadReply(f"Invalid JSON in the reply: {exc}", answer) from exc
    if not isinstance(data, dict) or not isinstance(data.get("edits"), list):
        raise BadReply('The JSON block has no "edits" list', answer)
    return parse_details(data["edits"], max_volume=None)


def parse_swaps(text: str) -> dict[str, str]:
    """Parse block swaps from LLM response.

    Finds the last {...} object without nested braces in the text and parses
    it as JSON. Only str -> str pairs are kept. Returns {} if none or invalid.
    """
    matches = re.findall(r"\{[^{}]*\}", text)
    if not matches:
        return {}
    try:
        data = json.loads(matches[-1])
    except (json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}


def parse_review(text: str) -> list[str]:
    """Parse shape review bullet points from LLM response.

    Takes lines starting with '- ' (after stripping whitespace), removes
    the '- ' and strips, drops empty items, keeps at most 5, and cuts
    each to 200 characters at a word (ending in "..."). Other text is ignored.
    """
    reviews: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("- "):
            continue
        item = line[2:].strip()
        if not item:
            continue
        reviews.append(item if len(item) <= 200 else item[:197].rsplit(" ", 1)[0] + "...")
        if len(reviews) == 5:
            break
    return reviews
