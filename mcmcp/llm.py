"""What the AI is asked: a design, its review, a pick between two, the inside of a build, statue checks."""
from __future__ import annotations

from collections.abc import Callable
import io
import logging
from pathlib import Path
import threading
from typing import Any

from PIL import Image

from . import cli, config
from .build import DetailBox
from .cli import Doc
from .errors import BadReply, LlmError
from .replies import Reply, keeps, parse_design, parse_edits, parse_review, parse_swaps, picked

logger = logging.getLogger("mcmcp")

Limits = tuple[int, int, int]
OnText = Callable[[str], Any] | None
Stop = threading.Event | None

PROMPT_FILE = Path(__file__).resolve().parent / "prompt.md"
DESIGN_RULES = (
    "Reply only with the two fenced blocks described in the instructions, or with KEEP when asked to review, "
    "or with PICK A or PICK B (then the corrected design, if it needs one) when asked to pick."
)

REVIEW_TEXT = (
    "Your design was built. The image is a preview of the result as blocks: "
    "two angled views, then front, side and top views (the player sees the front). "
    "Check it against the request (and the reference image, if any): "
    "1. Does it look like the subject: silhouette, proportions, signature features? "
    "2. Anything broken: a part missing, floating pieces, parts poking through each other, "
    "features merged into blobs, faces or windows that don't read, accidental faces? "
    "3. Large flat single-colour areas, or neighbouring parts in the same tone? "
    "If nothing is clearly wrong, reply with exactly KEEP. "
    "Otherwise fix the 1-3 biggest problems and reply with the complete corrected design "
    "in the same two fenced blocks (same rules and limits), keeping everything that already works."
)

FIGURE_REVIEW_TEXT = (
    "Your design was built. The image shows a preview of the result as blocks: two angled views, then front, side and "
    "top views (the player sees the front), and on the right a close-up of the head from the front. "
    "The builder has already applied your \"pose\" and stamped your \"face\". "
    "Compare the front view and the close-up with the reference image (or the request, if there is none), point by point: "
    "1. Body: does it turn and lean the way the image shows? "
    "2. Head: does it turn and tilt the way the image shows? "
    "3. Face (the close-up): are the eyes, brows and mouth on the face where the image has them, "
    "not on the hair or off its edge, readable, with the right expression? "
    "When a zoomed reference face is shown, compare the close-up with it: eyelids, gaze, brows, mouth corners and markings. "
    "4. Arms, hands, legs and held things: where the image has them? "
    "5. Silhouette, proportions and signature features: anything broken, floating or merged into blobs? "
    "Then check the component inventory at the top of your code, item by item: is every listed component built and showing? "
    "First write one short line per point: what the image shows, and what the build shows. "
    "Then, if all five match and nothing from the inventory is missing, end with exactly KEEP. Otherwise fix the 1-3 "
    "biggest problems (a missing component, a wrong turn, lean or tilt in \"pose\", the face in \"face\") and reply "
    "with the complete corrected design in the same two fenced blocks (same rules and limits), keeping everything "
    "that already works."
)

FIX_TEXT = (
    "Your design was built. The image is a preview of the result as blocks: "
    "two angled views, then front, side and top views (the player sees the front). "
    "The player wants these changes: {feedback}\n"
    "Make them and reply with the complete changed design in the same two fenced blocks "
    "(same rules and limits), keeping everything else as it is."
)


PICK_TEXT = (
    "Two designs were built from this request: design A and design B. "
    "The images are previews of the results as blocks, A first and then B: "
    "each has two angled views, then front, side and top views (the player sees the front). "
    "Pick the one that best matches the request (and the reference image, if any): "
    "the subject's silhouette, proportions and signature features, nothing broken or floating, "
    "no large flat single-colour areas. "
    "Reply with exactly PICK A or PICK B on the first line. "
    "If the design you picked has clear problems, follow with the complete corrected design "
    "in the same two fenced blocks (same rules and limits), keeping everything that already works. "
    "Otherwise reply with only the PICK line."
)

STATUE_TIMEOUT = 300  # seconds for a check of a statue

COLOUR_CHECK_TEXT = """You check the colours of a Minecraft statue made from a picture.
A 3D model was generated from the reference picture and turned into blocks, each block the nearest colour of the
model's texture. The texture is often darker, duller or tinted, so whole areas can end up in the wrong block.
Compare the statue with the reference, area by area (hair, skin, clothes, legs, shoes, accessories), and replace
each block that gives an area the wrong colour or hue with a block that matches the reference.
First write one short line per area: the colour in the reference, the colour on the statue, and the blocks there.
Then end with a JSON object mapping block ids to replacement block ids, e.g.
{"minecraft:nether_bricks": "minecraft:gray_concrete"}. Replacements must come from the allowed list. Replace a
block when its area's colour or hue clearly differs from the reference (too dark, too dull, wrong tint all count);
a swap changes every block of that id, so check the block isn't also used in an area that is right. End with {} if
the colours are right."""

STATUE_REVIEW_TEXT = """You check the shape of a Minecraft statue made from a 3D model of the reference picture.
You get the reference and the statue as blocks (front as in the picture, side, back).
Compare the shape with the picture: missing or extra parts (limbs, hands, hair, accessories), stumps or lumps that
are not in the picture, wrong lengths (hair, cloak, sleeves), wrong pose. Ignore colours (checked separately),
blockiness, and parts the picture does not show.
Reply with up to 5 lines, each starting with "- ", most important first, each one short and concrete (what and where,
e.g. "- The right hand is missing."). If the shape matches, reply only "- Looks right."."""

INTERIOR_TEXT = """You furnish the inside of a Minecraft build.
You get the build's description, the player's request, a picture of the outside, and one text map per layer
(z up, z = 0 is ground level) in grid coordinates.
Map symbols: a letter is a locked block of the outer shell (see the legend), . is outside, o is a gap in the shell
(a door or window opening), _ is inside space that will be empty: whatever was there is removed, so it is all yours.
The top row of a map is north (+Y, away from the player); the bottom row is the front (y = 0, where the player stands).
The ground floor (z = 0) is kept; replace it with edits if the rooms need another floor.

Plan the rooms first, in the same reply and before the JSON block. Write one short line per area with its floor and
coordinates, usable size, purpose, focal piece, and access route. Choose rooms in this order: the player's request,
the build's purpose, the available geometry, then these examples. Reserve the entrance, a connecting path, and stairs
or ladders before furniture. Scale the room list to the space: a small castle may only need a hall and storage, and a
small ship may combine crew sleeping and eating on one deck. If the description is missing or vague, infer conservatively
from the outside picture.
Examples are suggestions, not a fixed checklist: a castle may have a great hall with throne, kitchen, armory, chapel,
guard rooms, bedchambers, or cellar; a pirate ship a captain's cabin with map table, crew bunks, galley, cargo hold,
or gun deck; a tavern a bar with tables and guest rooms; a wizard tower library, brewing, enchanting, and a bedroom by
floor; a shop or bakery a counter front with oven or workshop behind and a home above; a church pews, aisle, and altar;
a lighthouse winding stairs, storage landings, and lamp room; a house living and kitchen, bedrooms, and bathroom.
Public below and private above is a house default, not a rule.

Reuse the exterior palette. Add characteristic clutter such as castle banners and stone hearths, ship timber bunks,
barrels and cargo, or cottage warm wood, rugs and cupboards. Do not put modern items such as a fridge or TV in a
historical build unless requested. Every purposeful room gets a focal piece and furniture that fits its size; keep paths
clear and do not leave walls bare. There is no fixed piece count.
Use these short, verified recipes and exact states: stair chairs or sofas with trapdoor arms; *_slab[type=top] tables on
fences or stairs; barrel and trapdoor cupboards; water_cauldron[level=3] sinks; furnace or smoker stoves; campfire
hearths; chain[axis=y] with lantern[hanging=true] chandeliers; fence plus lantern lamps; bookshelf walls; and a bed
with a nightstand. A door is ONE lower entry (the code adds the upper half); a bed is two entries, part=foot and
part=head. Place supports before dependent blocks. Use no entities. Light every floor area with lanterns, glowstone,
shroomlight, or campfires; do not use bare torches as the main light.

Build floors, ceilings, internal walls, stairs between floors with holes cut for them, doors, furniture and lights.
Connect the rooms to the o openings. Nothing floats. Leave the shell as it is, except to fix it: you may add a missing
door, a window or a stairwell (edits may replace shell blocks; minecraft:air cuts an opening).
Write block states as if the player faces north: north = +Y, south = -Y (the front), east = +X, west = -X.
Use only real Minecraft block ids and states. No fluids, fire, TNT, sand, gravel, concrete powder, command blocks,
spawners, portals or bedrock.
Edits are placed in order and a later edit replaces an earlier one (e.g. a floor, then minecraft:air for a stair hole).
Order the edits: floors, walls and stairs first, then furniture, then lanterns and carpets.
While working, write a few short progress lines starting with "// > " (they are shown to the player).
Reply with ONE ```json block: {"edits": [[x1,y1,z1,x2,y2,z2,"minecraft:block[state]"], [x,y,z,"minecraft:block"], ...]}
in grid coordinates (boxes are inclusive).
If the build has no room for an inside (a statue, a solid sculpture), reply {"edits": []} and one line saying why."""


INTERIOR_REVIEW_TEXT = (
    "This is one review pass over your first reply. Read the original maps and design, your room plan and edits, the "
    "cutaway, and the advisory warnings. Return a COMPLETE corrected edits list for the ORIGINAL design and maps, not "
    "a patch on top of the first reply. Preserve good work, fix every warning you can, and keep paths and access "
    "usable. Your room plan lines must still come before the JSON block.\n\nAdvisory warnings:\n{warnings}"
)

REPAIR_TEXT = (
    "Your design could not be built. The error: {error}\n"
    "Find the cause, fix it, and reply with the complete corrected design in the same two fenced blocks "
    "(same rules and limits), keeping everything else as it is."
)


def _request(description: str, limits: Limits, image_png: bytes | None) -> list[str | Doc]:
    """The player's request, with the reference image if there is one."""
    wide, deep, tall = limits
    text = description.strip()
    text = f"Design: {text}" if text or not image_png else "Build what is shown in the image."
    text += (
        f"\nLimits: up to {wide} blocks wide (X), {deep} deep (Y) and {tall} tall (Z). "
        "Build at the size the description asks for; if it gives none, pick a size that suits the subject."
    )
    return [Doc("ref.png", "The reference image", image_png), text] if image_png else [text]


def _ask_designer(provider: str, content: list[str | Doc], work_dir: Path | None, on_text: OnText, stop: Stop) -> str:
    """Asks with the design instructions of prompt.md."""
    return cli.ask(
        provider, PROMPT_FILE.read_text(encoding="utf-8"), content,
        rules=DESIGN_RULES, work_dir=work_dir, on_text=on_text, stop=stop,
    )


def _thumbnail(png: bytes) -> bytes:
    """A preview image scaled down to config.IMAGE_MAX_SIDE, as PNG."""
    with Image.open(io.BytesIO(png)) as img:
        img = img.convert("RGB")
        img.thumbnail((config.IMAGE_MAX_SIDE, config.IMAGE_MAX_SIDE))
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()


def design(
    description: str,
    limits: Limits,
    image_png: bytes | None = None,
    provider: str = "claude",
    work_dir: Path | None = None,
    on_text: OnText = None,
    stop: Stop = None,
) -> Reply:
    """A new design. Raises BadReply if the answer has none that can be used."""
    return parse_design(_ask_designer(provider, _request(description, limits, image_png), work_dir, on_text, stop))


def repair(
    description: str,
    limits: Limits,
    raw: str,
    error: str,
    image_png: bytes | None = None,
    provider: str = "claude",
    on_text: OnText = None,
    stop: Stop = None,
) -> Reply:
    """A corrected version of a design (its whole answer in raw) that failed with this error."""
    content = [
        *_request(description, limits, image_png),
        Doc("design.txt", "Your design", raw),
        REPAIR_TEXT.format(error=error[-1500:]),
    ]
    return parse_design(_ask_designer(provider, content, None, on_text, stop))


def review(
    description: str,
    limits: Limits,
    raw: str,
    preview_png: bytes,
    image_png: bytes | None = None,
    provider: str = "claude",
    on_text: OnText = None,
    stop: Stop = None,
    feedback: str | None = None,
    figure: bool = False,
) -> Reply | None:
    """Reviews the build preview and either returns None (KEEP) or a corrected design.
    With feedback the AI makes the player's changes instead; a KEEP reply still returns None.
    figure: the design has a "pose" or "face", and the preview shows the head close up."""
    if feedback and feedback.strip():
        task = FIX_TEXT.format(feedback=feedback.strip())
    else:
        task = FIGURE_REVIEW_TEXT if figure else REVIEW_TEXT
    answer = _ask_designer(provider, [
        *_request(description, limits, image_png),
        Doc("design.txt", "Your design", raw),
        Doc("preview.png", "The preview image", _thumbnail(preview_png)),
        task,
    ], None, on_text, stop)
    return None if "```" not in answer and keeps(answer) else parse_design(answer)


def pick(
    description: str,
    limits: Limits,
    designs: list[tuple[str, bytes]],
    image_png: bytes | None = None,
    provider: str = "claude",
    stop: Stop = None,
) -> tuple[int, Reply | None]:
    """Picks the better of two built designs, [(raw_a, preview_png_a), (raw_b, preview_png_b)].
    Returns (index, revised): index 0 (A) or 1 (B), revised None or the picked design corrected."""
    answer = _ask_designer(provider, [
        *_request(description, limits, image_png),
        *(Doc(f"design_{i}.txt", f"Design {i.upper()}", raw) for i, (raw, _) in zip("ab", designs)),
        *(Doc(f"preview_{i}.png", f"The preview image of design {i.upper()}", _thumbnail(png),
              f"Preview of design {i.upper()}:") for i, (_, png) in zip("ab", designs)),
        PICK_TEXT,
    ], None, None, stop)
    index = picked(answer)
    if index is None:
        raise BadReply("No PICK A or PICK B in the reply", answer)
    if "```" not in answer:
        return index, None
    try:
        return index, parse_design(answer)
    except LlmError as exc:
        logger.warning("Ignoring the corrected design of the pick: %s", exc)
        return index, None


def interior(
    description: str,
    request: str,
    maps_text: str,
    preview_png: bytes,
    work_dir: Path,
    review: tuple[str, bytes, str] | None = None,
    provider: str = "claude",
    on_text: OnText = None,
    stop: Stop = None,
) -> tuple[list[DetailBox], str]:
    """Furnishes the inside of a build. Returns (edits, the whole answer).
    review: (the first answer, its cutaway picture, warnings); the edits then replace the first ones."""
    content: list[str | Doc] = [
        Doc("interior-preview.png", "The picture of the outside", preview_png, "The outside of the build:"),
        f"Description of the build:\n{description.strip()}",
        f"The player's request:\n{request.strip()}",
        Doc("interior-maps.txt", "The size, legend and layer maps", maps_text),
    ]
    if review is not None:
        first, cutaway, warnings = review
        content += [
            Doc("interior-first-reply.txt", "Your first reply (including its room plan)", first),
            Doc("interior-cutaway.png", "The cutaway of the build with it", cutaway, "Candidate cutaway:"),
            INTERIOR_REVIEW_TEXT.format(warnings=warnings or "none"),
        ]
    answer = cli.ask(
        provider, INTERIOR_TEXT, content, work_dir=work_dir, on_text=on_text, stop=stop,
        rules="Reply with the room plan lines, then ONE json fence with the edits list.",
    )
    return parse_edits(answer), answer


def colour_check(
    reference_png: bytes, statue_png: bytes, block_lines: list[str], allowed: list[str], stop: Stop = None
) -> dict[str, str]:
    """Checks the colours of a statue against its picture (always with Claude).
    Returns block swaps, old id -> new id."""
    return parse_swaps(_ask_statue(COLOUR_CHECK_TEXT, reference_png, statue_png, stop, (
        "Blocks used (most first; height 0% = feet, 100% = top of the head):\n"
        + "\n".join(block_lines)
        + "\n\nAllowed replacement blocks:\n"
        + ", ".join(allowed)
    )))


def statue_review(reference_png: bytes, statue_png: bytes, stop: Stop = None) -> list[str]:
    """What is wrong with the shape of a statue, compared with its picture (always with Claude)."""
    return parse_review(_ask_statue(STATUE_REVIEW_TEXT, reference_png, statue_png, stop))


def _ask_statue(instructions: str, reference_png: bytes, statue_png: bytes, stop: Stop, *more: str) -> str:
    about = "The statue as blocks: front (as in the picture), side, back:"
    return cli.ask("claude", instructions, [
        Doc("reference.png", "The reference picture", reference_png, "Reference picture:"),
        Doc("statue.png", "The picture of the statue", statue_png, about),
        *more,
    ], rules="", stop=stop, timeout=STATUE_TIMEOUT)
