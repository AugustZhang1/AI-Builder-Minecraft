"""!pos1, !pos2, !edit and !editundo: changing any build in a selected box of the world."""
from __future__ import annotations

import logging
import time

import numpy as np

from . import config, edit_ops, edit_prompt, edit_undo, pipeline, region
from .chat import error_line, send_message
from .errors import LlmStopped
from .placing import Filler, clear_preview, place_details, show_hologram
from .rcon import Rcon
from .replies import keeps
from .settings import PROVIDER_NAMES, get_provider, get_review
from .state import EDIT_CORNERS, PREVIEWS, STOP, PendingEdit, player_key
from .world import forceloaded, player_spot

logger = logging.getLogger("mcmcp")

EDIT_INFLATE = 0.01  # the hologram of a change is this much bigger than the block it covers


def edit_box(key: str) -> tuple[region.Box, str] | str:
    """The player's selection as (box, dim), or the message saying why there is none."""
    corners = EDIT_CORNERS.get(key, {})
    if 1 not in corners or 2 not in corners:
        return "Mark both corners first: stand in one and type !pos1, then !pos2 in the opposite one."
    (a, dim_a), (b, dim_b) = corners[1], corners[2]
    if dim_a != dim_b:
        return "The two corners are in different dimensions."
    box = (*(min(p, q) for p, q in zip(a, b)), *(max(p, q) for p, q in zip(a, b)))
    X, Y, Z = box[3] - box[0] + 1, box[5] - box[2] + 1, box[4] - box[1] + 1
    if X * Y * Z > config.EDIT_MAX_CELLS:
        return f"The box ({X}x{Y}x{Z}) is too big: at most {config.EDIT_MAX_CELLS:,} blocks."
    return box, dim_a


def edit_origin(box: region.Box) -> tuple[int, int, int]:
    """The origin that puts a design facing north exactly on the box, so the placing and hologram
    code for designs works on a selection: world = (x1 + x, y1 + z, z2 - y)."""
    return (box[0] + (box[3] - box[0] + 1) // 2, box[1], box[5] + config.GAP)


def run_pos(rcon: Rcon, player: str, corner: int) -> None:
    """!pos1 / !pos2: remembers the block the player stands in as a corner of their selection."""
    try:
        pos, _, dim = player_spot(rcon, player)
    except Exception as e:
        logger.exception("Position failed for player %s: %s", player, e)
        send_message(rcon, player, "Couldn't read your position.")
        return
    key = player_key(player)
    EDIT_CORNERS.setdefault(key, {})[corner] = (pos, dim)
    msg = f"Corner {corner} set to {pos[0]} {pos[1]} {pos[2]}."
    found = edit_box(key)
    if not isinstance(found, str):
        box = found[0]
        msg += f" Box: {box[3] - box[0] + 1}x{box[5] - box[2] + 1}x{box[4] - box[1] + 1}. Type !edit <changes>."
    elif len(EDIT_CORNERS[key]) == 2:
        msg += " " + found
    send_message(rcon, player, msg)


def read_selection(dim: str, box: region.Box) -> region.Snapshot:
    """Saves the world and reads the box from its region files. The save has its own RCON
    connection, because it can take longer than the shared one waits."""
    saver = Rcon(*config.rcon_settings(), timeout=120.0)
    try:
        saver.command("save-all flush")
    finally:
        saver.close()
    try:
        return region.read_box(config.world_dir(), dim, box)
    except region.RegionError:
        time.sleep(1)  # the files may still be written
        return region.read_box(config.world_dir(), dim, box)


def run_edit(rcon: Rcon, player: str, changes: str) -> None:
    """Has the AI change the build in the player's selection and shows the changes as a hologram."""
    send = lambda msg: send_message(rcon, player, msg)
    key = player_key(player)
    try:
        found = edit_box(key)
        if isinstance(found, str):
            send(found)
            return
        box, dim = found
        provider = get_provider()
        name = PROVIDER_NAMES[provider]
        send(f"Reading the build, then changing it with {name}...")
        snap = read_selection(dim, box)
        if not snap.grid.any():
            send("There are no blocks in the box.")
            return

        out_dir = pipeline.new_folder(player, "edit")
        edit_prompt.write_scan(out_dir, snap.grid, snap.palette, snap.locked)
        (out_dir / "request.txt").write_text(
            f"Player: {player}\nProvider: {provider}\nDimension: {dim}\nBox: {box}\nChanges: {changes}\n",
            encoding="utf-8",
        )
        if STOP.is_set():
            send("Stopped.")
            return

        def ask(review: str | None = None) -> str:
            return pipeline.ask_with_progress(send, name, lambda on_text: edit_prompt.ask(
                changes, out_dir, review=review, on_text=on_text, stop=STOP, provider=provider
            ))

        def apply(raw: str) -> tuple[np.ndarray, list[str], np.ndarray]:
            return edit_ops.apply_ops(snap.grid, snap.palette, edit_ops.parse_ops(raw, snap.grid.shape), snap.locked)

        raw = ask()
        result = apply(raw)
        if get_review() and result[2].any() and not STOP.is_set():
            try:
                edit_prompt.write_result(out_dir, result[0], result[1])
                review_raw = ask(raw)
                if not keeps(review_raw):
                    result = apply(review_raw)
            except LlmStopped:
                raise
            except Exception as e:
                logger.warning("Edit review failed; keeping the first result: %s", e)

        new_grid, new_palette, changed = result
        count = int(changed.sum())
        if STOP.is_set():
            send("Stopped.")
            return
        if count == 0:
            send("The AI changed nothing.")
            return

        clear_preview(rcon, player)
        ghost_grid, ghost_palette = edit_ops.ghost_design(new_grid, new_palette, changed)
        _, cut = show_hologram(
            rcon, player, ghost_grid, ghost_palette, edit_origin(box), "north", dim, inflate=EDIT_INFLATE,
            edit=PendingEdit(dim, box, snap.grid, snap.palette, new_grid, new_palette, changed),
        )
        send(
            f"{count:,} blocks change (red glass = removed)"
            + ("; part of it is too far away to show" if cut else "")
            + ". Type !place to apply it or !designstop to drop it."
        )

    except LlmStopped:
        send("Stopped.")
    except (region.RegionError, edit_ops.EditError) as e:
        logger.warning("Edit failed for player %s: %s", player, e)
        send(f"Edit failed: {error_line(e)}")
    except Exception as e:
        logger.exception("Edit failed for player %s: %s", player, e)
        send(f"Edit failed: {error_line(e)}")


def place_changes(
    rcon: Rcon, dim: str, box: region.Box, grid: np.ndarray, palette: list[str], changed: np.ndarray
) -> int:
    """Places the changed cells of grid into the selection, with its chunks force-loaded.
    Returns the number of changed cells (callers check STOP for a run cut short)."""
    origin = edit_origin(box)
    dboxes = edit_ops.change_boxes(grid, palette, changed, config.FILL_MAX_VOLUME)
    with forceloaded(rcon, dim, grid.shape, origin, "north"):
        place_details(Filler(rcon, grid.shape[0], origin, "north", dim), dboxes)
    return int(changed.sum())


def run_edit_place(rcon: Rcon, player: str) -> None:
    """!place on an !edit hologram: saves the undo, then places the changed blocks."""
    try:
        shown = PREVIEWS.get(player_key(player))
        edit = shown.edit if shown is not None else None
        if shown is None or edit is None:
            send_message(rcon, player, "No edit to place. Use !edit first.")
            return
        if not shown.whole:
            send_message(rcon, player, "The hologram of that edit failed. Use !edit again, or !designstop to remove it.")
            return
        edit_undo.save(player, edit_undo.Undo(edit.dim, edit.box, edit.grid, edit.palette, edit.changed))
        clear_preview(rcon, player)
        count = place_changes(rcon, edit.dim, edit.box, edit.new_grid, edit.new_palette, edit.changed)
        if STOP.is_set():
            send_message(rcon, player, "Stopped. Type !editundo to take back what was placed.")
        else:
            send_message(rcon, player, f"Done: {count:,} blocks changed. Type !editundo to take it back.")
    except Exception as e:
        logger.exception("Edit place failed for player %s: %s", player, e)
        send_message(rcon, player, f"Edit failed: {error_line(e)} Type !editundo to take back what was placed.")


def run_edit_undo(rcon: Rcon, player: str) -> None:
    """!editundo: puts the original blocks back on the cells the last placed !edit changed."""
    try:
        try:
            undo = edit_undo.load(player)
        except FileNotFoundError:
            send_message(rcon, player, "Nothing to undo.")
            return
        except ValueError:
            send_message(rcon, player, "The undo could not be loaded.")
            return
        count = place_changes(rcon, undo.dim, undo.box, undo.grid, undo.palette, undo.changed)
        if STOP.is_set():
            send_message(rcon, player, "Stopped. Type !editundo again to finish it.")
            return
        edit_undo.clear(player)
        send_message(rcon, player, f"Undone: {count:,} blocks put back.")
    except Exception as e:
        logger.exception("Edit undo failed for player %s: %s", player, e)
        send_message(rcon, player, f"Undo failed: {error_line(e)}")
