"""!pixelart and !statue: builds made from a picture or a 3D mesh."""
from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
from PIL import Image

from . import blocks as blocklib, build, config, llm, pipeline, pixelart, preview, statue, statue_grid
from .chat import Heartbeat, error_line, send_message
from .errors import LlmStopped
from .images import download_image, png_from_bytes
from .placing import Filler, clear_preview, estimate_seconds, format_estimate, place_grid, show_preview
from .rcon import Rcon
from .settings import get_statue_check
from .state import LAST_DESIGNS, LAST_SOURCES, STOP, player_key
from .world import check_grid_room, player_spot, start_room_free, world_limits, world_top

logger = logging.getLogger("mcmcp")

Send = Callable[[str], Any]


# ---- Pixel art ----


def run_pixelart(rcon: Rcon, player: str, source: str, width: int | None = None) -> None:
    """Builds a picture as a flat wall in front of the player."""
    start_time = time.time()
    send = lambda msg: send_message(rcon, player, msg, prefix="[pixelart]")
    try:
        origin, facing, dim = player_spot(rcon, player)
        try:
            raw_bytes = download_image(source)
            img = pixelart.native_image(raw_bytes, config.PIXELART_MAX_SIDE)
        except pixelart.PixelArtError as e:
            send(str(e))
            return
        except Exception as e:
            logger.warning("Couldn't load image %s: %s", source, e)
            send("Couldn't load that image.")
            return

        fits = lambda w, h: check_grid_room(rcon, origin, facing, dim, (w, 1, h)) == "ok"
        (w, h), free = _picture_size(img, width, world_top(dim) - origin[1], fits)
        if not free:
            send(f"Not enough room for a {w}x{h} picture here. Face open space and try again.")
            return

        grid, palette = pixelart.image_to_grid(img, w)
        build_dir = pipeline.new_folder(player, "pixelart")
        suffix = Path(source.split("?")[0]).suffix
        (build_dir / f"source{suffix if 1 < len(suffix) <= 5 else '.png'}").write_bytes(raw_bytes)
        (build_dir / "preview.png").write_bytes(pixelart.preview_png(grid, palette))

        eta = format_estimate(estimate_seconds(build.boxes(grid, config.FILL_MAX_VOLUME)))
        send(f"Pixel art: {w}x{h}, {np.count_nonzero(grid):,} blocks, {len(palette) - 1} colours. Placing ({eta})...")
        filler = Filler(rcon, w, origin, facing, dim)
        place_grid(filler, grid, palette, send)
        if STOP.is_set():
            send(f"Stopped after {filler.placed:,} blocks.")
        else:
            minutes, seconds = divmod(int(time.time() - start_time), 60)
            send(f"Done: {filler.placed:,} blocks in {minutes}m {seconds}s.")

    except Exception as e:
        logger.exception("Pixel art failed for player %s: %s", player, e)
        send(f"Pixel art failed: {error_line(e)}")


def _picture_size(
    img: Image.Image, width: int | None, max_height: int, fits: Callable[[int, int], bool]
) -> tuple[tuple[int, int], bool]:
    """The size to build a picture at, and whether it fits there: the wanted width, or else the
    biggest that fits, tried in steps from the picture's own size down."""
    if width is not None:
        w, h = pixelart.fit_size(img, width)
        return (w, h), h <= max_height and fits(w, h)
    wanted = img.width
    w, h = pixelart.fit_size(img, wanted)
    if h > max_height >= 1:
        wanted = max(1, wanted * max_height // h)
        w, h = pixelart.fit_size(img, wanted)
        while h > max_height and wanted > 1:
            wanted -= 1
            w, h = pixelart.fit_size(img, wanted)
    while h <= max_height and wanted >= config.PIXELART_MIN_WIDTH:
        w, h = pixelart.fit_size(img, wanted)
        if fits(w, h):
            return (w, h), True
        wanted = int(wanted * 0.8)
    return (w, h), False


# ---- Statues ----


def make_statue(
    source: str,
    limits: tuple[int, int, int],
    work_dir: Path,
    send: Send,
    *,
    model: str | None = None,
    height: int | None = None,
    reference: str | None = None,
    check: bool = False,
    local_files: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Makes a statue's block grid from a picture (through a 3D model generator) or a mesh.
    With check and a picture, the AI checks the colours and the shape against it.
    local_files: source and reference may be paths; never for chat commands."""
    glb_path, reference_png = _get_mesh(source, model, reference, work_dir, send, local_files)
    from_picture = reference_png is not None
    if reference and not from_picture:
        if not check:
            send("The AI check is off (!statuecheck on), so the picture was not used.")
        else:
            try:
                reference_png = png_from_bytes(_fetch(reference, config.IMAGE_MAX_BYTES, local_files))
            except Exception as e:
                logger.warning("Reference picture failed: %s", e)
                send("Couldn't get the picture; building without the AI check.")
    _raise_if_stopped()

    grid, palette = statue_grid.glb_to_grid(glb_path, limits, height=height)
    _raise_if_stopped()
    if reference_png is not None and check:
        palette = _check_statue(grid, palette, reference_png, send)
        _raise_if_stopped()

    (work_dir / "preview.png").write_bytes(preview.blocks_png(grid, palette))
    (work_dir / "request.txt").write_text(
        f"Source: {source}\n"
        f"Reference: {reference or 'none'}\n"
        f"Check: {'on' if check else 'off'}\n"
        f"Model: {(model or config.STATUE_MODEL) if from_picture else 'none (mesh)'}\n"
        f"Limits: {'x'.join(map(str, limits))}\n"
        f"Height: {height or config.STATUE_HEIGHT}\n",
        encoding="utf-8",
    )
    return grid, palette


def _raise_if_stopped() -> None:
    if STOP.is_set():
        raise statue.StatueStopped("Stopped.")


def _is_link(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def _fetch(source: str, max_bytes: int, local_files: bool) -> bytes:
    if not local_files and not _is_link(source):
        raise statue.StatueError("Only links work here.")
    return download_image(source, max_bytes=max_bytes)


def _get_mesh(
    source: str, model: str | None, reference: str | None, work_dir: Path, send: Send, local_files: bool
) -> tuple[Path, bytes | None]:
    """The statue's mesh as a file in work_dir, and the picture if it was generated from one."""
    glb_path = work_dir / "model.glb"
    if not _is_link(source) and not (local_files and Path(source).is_file()):
        mesh_path = statue.find_mesh(source)
        if mesh_path is None:
            raise statue.StatueError(f"Unknown mesh: {source}.")
        shutil.copyfile(mesh_path, glb_path)
        return glb_path, None

    data = _fetch(source, config.MESH_MAX_BYTES, local_files)
    if statue.is_glb(data):
        glb_path.write_bytes(data)
        return glb_path, None
    if reference is not None:
        raise statue.StatueError("A reference picture only goes with a mesh.")
    if len(data) > config.IMAGE_MAX_BYTES:
        raise statue.StatueError(f"Image exceeds maximum size of {config.IMAGE_MAX_BYTES} bytes")
    picture = png_from_bytes(data)
    name = (model or config.STATUE_MODEL).lower()
    shown = statue.MODELS[name][0].split(" (")[0] if name in statue.MODELS else name
    send(f"Making a 3D model with {shown} (1-3 minutes)...")
    heartbeat = Heartbeat(send, shown, config.HEARTBEAT_SECONDS)
    heartbeat.start()
    try:
        glb_path = statue.generate(name, picture, work_dir, stop=STOP)
    finally:
        heartbeat.stop()
    saved_name = statue.save_mesh(glb_path)
    send(f"Saved as {saved_name}; !statue {saved_name} builds it again without using the quota.")
    return glb_path, picture


def _check_statue(grid: np.ndarray, palette: list[str], reference_png: bytes, send: Send) -> list[str]:
    """Has the AI compare a statue with its picture: swaps blocks that have the wrong colour, and
    reports what is wrong with the shape. Returns the new palette."""
    statue_png = statue_grid.views_png(grid, palette)
    send("Checking the colours...")
    try:
        lines = statue_grid.block_lines(grid, palette)
        swaps = llm.colour_check(reference_png, statue_png, lines, sorted(blocklib.common_blocks()[0]), stop=STOP)
        palette, count = statue_grid.apply_swaps(palette, swaps)
        send(f"Colours checked: {count} blocks swapped.")
    except LlmStopped:
        raise
    except Exception as e:
        logger.warning("Colour check failed: %s", e)
        send("Colour check failed; kept the model's colours.")
    _raise_if_stopped()

    send("Checking the shape...")
    try:
        found = llm.statue_review(reference_png, statue_png, stop=STOP)
        for line in found:
            send(f"AI check: {line}")
        if any(line.strip().rstrip(".").lower() != "looks right" for line in found):
            send("To fix the shape, generate it again or edit the mesh.")
    except LlmStopped:
        raise
    except Exception as e:
        logger.warning("Shape check failed: %s", e)
        send("Shape check failed; skipped.")
    return palette


def run_statue(
    rcon: Rcon,
    player: str,
    source: str,
    model: str | None = None,
    height: int | None = None,
    reference_url: str | None = None,
    local_files: bool = False,
) -> None:
    """Makes a statue and shows it as a preview in front of the player.
    local_files: source and reference_url may be paths; never for chat commands."""
    send = lambda msg: send_message(rcon, player, msg, prefix="[statue]")
    key = player_key(player)
    try:
        origin, facing, dim = player_spot(rcon, player)
        clear_preview(rcon, player)
        try:
            limits = world_limits(origin[1], dim)
        except ValueError as e:
            send(str(e))
            return
        if not start_room_free(rcon, origin, facing, dim):
            send("Not enough room here. Stand on open, flat ground and try again.")
            return
        _raise_if_stopped()

        grid, palette = make_statue(
            source, limits, pipeline.new_folder(player, "statue"), send,
            model=model, height=height, reference=reference_url, check=get_statue_check(),
            local_files=local_files,
        )
        LAST_DESIGNS[key] = (grid, palette, [])
        LAST_SOURCES.pop(key, None)  # !designfix can't change a statue
        show_preview(rcon, player, LAST_DESIGNS[key], origin, facing, dim)

    except (statue.StatueStopped, LlmStopped):
        send("Stopped.")
    except statue.StatueError as e:
        send(str(e))
    except Exception as e:
        logger.exception("Statue failed for player %s: %s", player, e)
        send(f"Statue failed: {error_line(e)}")
