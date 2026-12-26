"""The chat commands that work on a player's design: !design, !designfix, !interior, !place, !move, !load."""
from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import time

from . import animate, build, config, interior, llm, pipeline, preview, saves
from .chat import error_line, send_message
from .errors import LlmStopped
from .images import load_image_png
from .placing import clear_edit, clear_preview, design_preview, misfit, place_design, show_preview
from .rcon import Rcon
from .replies import Reply
from .settings import get_animate, get_best, get_provider, get_review
from .state import LAST_DESIGNS, LAST_SOURCES, PREVIEWS, STOP, Design, Source, player_key
from .world import player_spot, start_room_free, world_limits

logger = logging.getLogger("mcmcp")


def run_build(
    rcon: Rcon,
    player: str,
    description: str,
    image_url: str | None = None,
    reply: Reply | None = None,
    ai: str | None = None,
    best: bool | None = None,
    preview: bool = False,
) -> None:
    """Executes the full in-game design and build pipeline.
    reply: a ready design, so the AI is not asked.
    best: two designs and the AI keeps the better one (default: the !designbest setting).
    preview: show a preview instead of building."""
    start_time = time.time()
    send = lambda msg: send_message(rcon, player, msg)
    key = player_key(player)
    crew: animate.Crew | None = None
    survey: animate.Survey | None = None
    try:
        origin, facing, dim = player_spot(rcon, player)
        clear_preview(rcon, player)  # a new design replaces the old preview
        try:
            limits = world_limits(origin[1], dim)
        except ValueError as e:
            send(str(e))
            return
        if not start_room_free(rcon, origin, facing, dim):  # before the AI is asked
            send("Not enough room here. Stand on open, flat ground and try again.")
            return

        # Animation: builders stand at the start plot and its corners are marked while the AI designs
        if get_animate():
            rcon.command(animate.kill_crew_command())
            crew = animate.Crew(rcon, dim, player, origin, facing, config.CREW_SIZE)
            crew.summon(config.START_ROOM)
            survey = animate.Survey(rcon, animate.corner_particle_commands(dim, origin, facing, config.START_ROOM))
            survey.start()

        provider = (ai or get_provider()).lower()
        request = pipeline.Request(description, limits, None, provider)
        best = (get_best() if best is None else best) and reply is None
        w, d, t = limits
        send(
            f"Designing {'two versions ' if best else ''}with {request.provider_name} (up to {w}x{d}x{t}). "
            "This takes a few minutes..."
        )
        if image_url:
            try:
                request = request._replace(image_png=load_image_png(image_url))
            except Exception as e:
                logger.warning("Couldn't load image %s: %s", image_url, e)
                send("Couldn't load that image.")
                return

        build_dir = pipeline.new_folder(player)
        request_file = build_dir / "request.txt"
        request_file.write_text(
            f"Player: {player}\nProvider: {provider}\nLimits: {w}x{d}x{t}\nImage: {image_url or ''}\n"
            f"Description: {description}\n",
            encoding="utf-8",
        )
        if reply is not None:
            built = pipeline.build_design(reply, limits, build_dir)
        elif best:
            built, note = pipeline.make_best(request, build_dir, send)
            with request_file.open("a", encoding="utf-8") as f:
                f.write(f"Picked: {note}\n")
        else:
            built = pipeline.make(request, build_dir, send)
        if survey is not None:
            survey.stop()
        if built.skipped:
            send("Scaled the design down to fit; skipped the detail blocks.")

        # Keep it for !place and !designfix
        LAST_DESIGNS[key] = built.design
        if reply is None:
            LAST_SOURCES[key] = Source(description, request.image_png, limits, built.dir)
        if STOP.is_set():
            send("Stopped. Type !place to build it.")
        elif preview:
            show_preview(rcon, player, built.design, origin, facing, dim)
        else:
            place_design(rcon, player, built.design, origin, facing, dim, start_time, crew=crew)

    except LlmStopped:
        send("Stopped.")
    except Exception as e:
        logger.exception("Build failed for player %s: %s", player, e)
        send(f"Build failed: {error_line(e)}")
    finally:
        # Errors, refusals and !designstop all end here, so nothing is left behind.
        if survey is not None:
            survey.stop()
        if crew is not None:
            crew.remove()


def _show_again(rcon: Rcon, player: str, design: Design) -> None:
    """Keeps a changed design and shows it where its preview is, or where the player stands."""
    key = player_key(player)
    LAST_DESIGNS[key] = design
    p = design_preview(key)
    origin, facing, dim = (p.origin, p.facing, p.dim) if p is not None else player_spot(rcon, player)
    show_preview(rcon, player, design, origin, facing, dim)


def run_fix(rcon: Rcon, player: str, changes: str) -> None:
    """Asks the AI to change the player's last design as they describe, then shows the new
    version as a preview where the old preview was (or where they stand)."""
    send = lambda msg: send_message(rcon, player, msg)
    key = player_key(player)
    try:
        src = LAST_SOURCES.get(key)
        if src is None:
            send("No design to change. Use !design first.")
            return
        request = pipeline.Request(src.description, src.limits, src.image_png, get_provider())
        send(f"Changing the design with {request.provider_name}...")
        raw = (src.dir / "response.txt").read_text(encoding="utf-8")
        picture = (src.dir / "preview.png").read_bytes()
        repair_request = request._replace(description=f"{src.description}\nChanges the player asked for: {changes}")
        reply = pipeline.corrected(repair_request, send, lambda on_text: llm.review(
            src.description, src.limits, raw, picture, image_png=src.image_png,
            provider=request.provider, on_text=on_text, stop=STOP, feedback=changes,
        ))
        if reply is None:
            send("The AI kept the design as it is.")
            return

        out_dir = pipeline.new_folder(player, "fix")
        (out_dir / "request.txt").write_text(
            f"Player: {player}\nProvider: {request.provider}\nFix of: {src.dir}\nChanges: {changes}\n", encoding="utf-8"
        )
        send("Rendering...")
        built = pipeline.build_design(reply, src.limits, out_dir, pipeline.repairer(repair_request, send))
        if built.skipped:
            send("Scaled the design down to fit; skipped the detail blocks.")
        LAST_SOURCES[key] = src._replace(dir=out_dir)
        if STOP.is_set():
            LAST_DESIGNS[key] = built.design
            clear_edit(rcon, player)
            send("Stopped. Type !place to build it.")
            return
        _show_again(rcon, player, built.design)

    except LlmStopped:
        send("Stopped.")
    except Exception as e:
        logger.exception("Fix failed for player %s: %s", player, e)
        send(f"Fix failed: {error_line(e)}")


def furnish(
    design: Design,
    out_dir: Path,
    ask: Callable[..., tuple[list, str]],
    review: bool,
) -> Design | str:
    """Furnishes the inside of a design with the AI, with one optional review round.
    ask(maps, picture, review) asks the AI and returns (edits, raw reply). Writes the maps, replies and
    pictures to out_dir. Returns the new design, or a message saying why there is none."""
    inside = interior.analyze(*design)
    if isinstance(inside, str):
        return inside
    maps = interior.maps_text(inside)
    (out_dir / "interior-maps.txt").write_text(maps, encoding="utf-8")
    outside_png = preview.blocks_png(*build.stamp_details(*design))
    if STOP.is_set():
        raise LlmStopped("Stopped")

    edits, raw = ask(maps, outside_png, None)
    (out_dir / "candidate-response.txt").write_text(raw, encoding="utf-8")
    candidate = interior.apply(*design, inside, edits)
    if candidate is None:
        return "The AI left the inside as it is."

    floating, far = interior.checks(*candidate, inside, edits)
    dark = interior.dark_spots(*candidate, inside)
    warning = f"{floating} floating blocks; {far} edit cells far outside the shell; {dark} dark spots"
    logger.info("Interior checks: %s", warning)
    chosen, chosen_raw, cutaway = candidate, raw, None
    try:  # pictures never fail a build
        (out_dir / "candidate-preview.png").write_bytes(preview.blocks_png(*build.stamp_details(*candidate)))
        cutaway = interior.cutaways_png(*candidate, inside.free)
        (out_dir / "candidate-cutaway.png").write_bytes(cutaway)
    except Exception as e:
        logger.warning("Failed to draw the interior: %s", e)

    if review and cutaway is not None and not STOP.is_set():
        try:
            better_edits, better_raw = ask(maps, outside_png, (raw, cutaway, warning))
            (out_dir / "review-response.txt").write_text(better_raw, encoding="utf-8")
            better = interior.apply(*design, inside, better_edits) if better_edits else None
            if better is not None:
                cutaway = interior.cutaways_png(*better, inside.free)
                chosen, chosen_raw = better, better_raw
        except LlmStopped:
            raise
        except Exception as e:
            logger.warning("Interior review failed; keeping the first version: %s", e)

    (out_dir / "response.txt").write_text(chosen_raw, encoding="utf-8")
    try:
        (out_dir / "preview.png").write_bytes(preview.blocks_png(*build.stamp_details(*chosen)))
        if cutaway is not None:
            (out_dir / "cutaway.png").write_bytes(cutaway)
    except Exception as e:
        logger.warning("Failed to draw the interior: %s", e)
    return chosen


def run_interior(rcon: Rcon, player: str, request: str) -> None:
    """Furnishes the inside of the player's last design and shows a preview."""
    send = lambda msg: send_message(rcon, player, msg)
    key = player_key(player)
    try:
        design = LAST_DESIGNS.get(key)
        if design is None:
            send("No design to furnish. Use !design first.")
            return
        src = LAST_SOURCES.get(key)  # statues have none
        description = src.description if src else ""
        request = request or interior.DEFAULT_REQUEST
        provider = get_provider()
        name = pipeline.Request(description, (0, 0, 0), None, provider).provider_name
        send(f"Redoing the inside with {name}...")
        out_dir = pipeline.new_folder(player, "interior")
        (out_dir / "interior-request.txt").write_text(
            f"Player: {player}\nRequest: {request}\nFrom: {src.dir if src else '-'}\n", encoding="utf-8"
        )

        def ask(maps, picture, review):
            return pipeline.ask_with_progress(send, name, lambda on_text: llm.interior(
                description, request, maps, picture, on_text=on_text, stop=STOP,
                work_dir=out_dir, provider=provider, review=review,
            ))

        furnished = furnish(design, out_dir, ask, get_review())
        if isinstance(furnished, str):
            send(furnished)
            return
        if STOP.is_set():
            send("Stopped.")
            return
        _show_again(rcon, player, furnished)  # LAST_SOURCES stays: !designfix reads the design's own response.txt
        send("Note: !designfix starts again from the design and drops this inside.")

    except LlmStopped:
        send("Stopped.")
    except Exception as e:
        logger.exception("Interior failed for player %s: %s", player, e)
        send(f"Interior failed: {error_line(e)}")


def run_place(rcon: Rcon, player: str) -> None:
    """Builds the player's last design: where their preview is, or else at their current
    position and facing."""
    start_time = time.time()
    key = player_key(player)
    try:
        design = LAST_DESIGNS.get(key)
        if design is None:
            send_message(rcon, player, "No saved design. Use !design first.")
            return
        p = PREVIEWS.get(key)
        origin, facing, dim = (p.origin, p.facing, p.dim) if p is not None else player_spot(rcon, player)
        problem = misfit(design[0], origin, dim)
        if problem:
            send_message(rcon, player, problem)
            return
        clear_preview(rcon, player)
        place_design(rcon, player, design, origin, facing, dim, start_time, summon_crew=get_animate())
    except Exception as e:
        logger.exception("Place failed for player %s: %s", player, e)
        send_message(rcon, player, f"Build failed: {error_line(e)}")


def run_move(rcon: Rcon, player: str) -> None:
    """Moves the player's preview (or shows one) to where they stand, facing where they look."""
    try:
        design = LAST_DESIGNS.get(player_key(player))
        if design is None:
            send_message(rcon, player, "No saved design. Use !design first.")
            return
        origin, facing, dim = player_spot(rcon, player)
        problem = misfit(design[0], origin, dim)
        if problem:
            send_message(rcon, player, problem)
            return
        show_preview(rcon, player, design, origin, facing, dim)
    except Exception as e:
        logger.exception("Move failed for player %s: %s", player, e)
        send_message(rcon, player, f"Move failed: {error_line(e)}")


def run_load(rcon: Rcon, player: str, name: str) -> None:
    """Loads a saved design and shows it at the player's current spot."""
    try:
        design = saves.load(name)
    except FileNotFoundError:
        send_message(rcon, player, f"No saved design called {name}.")
        return
    except (ValueError, OSError):
        send_message(rcon, player, "That saved design could not be loaded.")
        return
    LAST_DESIGNS[player_key(player)] = design
    LAST_SOURCES.pop(player_key(player), None)
    run_move(rcon, player)
