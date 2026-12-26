"""The command-line runs without a player: design, pixel art and statue, with preview images instead of blocks."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from . import build, config, design_runs, interior, llm, pipeline, pixelart, schem
from .image_runs import make_statue
from .images import download_image, load_image_png
from .placing import detail_block_count, estimate_seconds, format_estimate, place_design
from .rcon import Rcon
from .replies import Reply, parse_edits
from .settings import get_review, get_statue_check
from .state import Design
from .world import player_spot


def load_design_files(scad_file: str, blocks_file: str) -> Reply:
    """A design from a design.scad and a blocks.json on disk."""
    data = json.loads(Path(blocks_file).read_text(encoding="utf-8"))
    return pipeline.load_reply(Path(scad_file).read_text(encoding="utf-8"), data)


def run_offline_build(
    description: str,
    image_url: str | None = None,
    size: int | None = None,
    reply: Reply | None = None,
    ai: str | None = None,
    best: bool = False,
    interior_request: str | None = None,
    interior_reply: str | None = None,
    player: str | None = None,
    schem_file: str | None = None,
) -> None:
    """Executes design, rendering, voxelization, and previews without RCON, printing results and timings.
    reply: a ready design, so the AI is not asked.
    best: two designs at the same time and the AI keeps the better one."""
    started = time.time()
    size = size or config.MAX_SIDE
    image_png = load_image_png(image_url) if image_url else None
    request = pipeline.Request(description, (size, size, size), image_png, ai.lower() if ai else "gemini")
    build_dir = pipeline.new_folder("offline")
    timings: list[tuple[str, float]] = []

    def timed(name: str, step, *args):
        t0 = time.time()
        result = step(*args)
        timings.append((name, time.time() - t0))
        return result

    note = ""
    if best and reply is None:
        results = timed("Design", pipeline.design_two, request, print)
        versions = timed("Build (A and B)", pipeline.build_versions, results, request.limits, build_dir, print)
        built, note = timed("Pick", pipeline.choose_version, request, versions, build_dir, print)
    else:
        ready = reply is not None
        reply = reply or timed("Design", pipeline.design, request, print)
        repair = None if ready else pipeline.repairer(request, print)
        built = timed("Build + previews", pipeline.build_design, reply, request.limits, build_dir, repair)
        if get_review() and not ready:
            built = timed("Review", pipeline.review_design, request, built, print)

    design = built.design
    if interior_request is not None or interior_reply:
        furnished = offline_interior(request, interior_request or "", design, build_dir, interior_reply)
        design = furnished or design
        if player and furnished:
            rcon = Rcon(*config.rcon_settings())
            origin, facing, dim = player_spot(rcon, player)
            place_design(rcon, player, design, origin, facing, dim, time.time())
    if schem_file:
        schem.write_schem(schem_file, *design)
        print(f"Schematic: {schem_file}")

    grid, _, dboxes = design
    print(f"Block count: {np.count_nonzero(grid) + detail_block_count(dboxes)}")
    print(f"Detail boxes: {len(dboxes)}" + (" (skipped: design was scaled down)" if built.skipped else ""))
    print(f"Grid size: {grid.shape}")
    print("Previews: preview.png, mesh.png, mesh.glb")
    print(f"Folder: {build_dir}")
    if built.dir != build_dir:
        print(f"Chosen design: {built.dir}")
    if note:
        print(f"Picked: {note}")
    print("Timings:")
    for name, seconds in [*timings, ("Total", time.time() - started)]:
        print(f"  {name}: {seconds:.2f}s")


def offline_interior(
    request: pipeline.Request, wish: str, design: Design, build_dir: Path, reply_file: str | None
) -> Design | None:
    """Furnishes a design, with the AI or from a saved reply. Files go to build_dir/interior.
    None if nothing was furnished."""
    out_dir = build_dir / "interior"
    out_dir.mkdir(exist_ok=True)

    def ask(maps, picture, review):
        if reply_file:
            raw = Path(reply_file).read_text(encoding="utf-8")
            return parse_edits(raw), raw
        return llm.interior(
            request.description, wish or interior.DEFAULT_REQUEST, maps, picture,
            work_dir=out_dir, provider=request.provider, review=review,
        )

    furnished = design_runs.furnish(design, out_dir, ask, get_review() and not reply_file)
    if isinstance(furnished, str):
        print(furnished)
        return None
    print(f"Interior files: {out_dir}")
    return furnished


def run_offline_pixelart(source: str, width: int | None = None) -> None:
    """Processes pixel art offline without RCON."""
    img = pixelart.native_image(download_image(source), config.PIXELART_MAX_SIDE)
    w, h = pixelart.fit_size(img, width if width is not None else img.width)
    grid, palette = pixelart.image_to_grid(img, w)
    fill_boxes = build.boxes(grid, config.FILL_MAX_VOLUME)
    preview_path = pipeline.new_folder("pixelart") / "preview.png"
    preview_path.write_bytes(pixelart.preview_png(grid, palette))

    print(f"Native size: {img.width}x{img.height}")
    print(f"Final size: {w}x{h}")
    print(f"Block count: {np.count_nonzero(grid)}")
    print(f"Colour count: {len(palette) - 1}")
    print(f"Fill boxes: {len(fill_boxes)}")
    print(f"ETA: {format_estimate(estimate_seconds(fill_boxes))}")
    print(f"Preview: {preview_path}")


def run_offline_statue(
    source: str,
    model: str | None = None,
    size: int | None = None,
    height: int | None = None,
    reference: str | None = None,
    check: bool | None = None,
) -> None:
    """Processes a 3D statue offline without RCON."""
    size = size or config.MAX_SIDE
    work_dir = pipeline.new_folder("statue")
    grid, _ = make_statue(
        source, (size, size, size), work_dir, print, model=model, height=height, reference=reference,
        check=get_statue_check() if check is None else check, local_files=True,
    )
    print(f"Block count: {np.count_nonzero(grid)}")
    print(f"Grid size: {grid.shape}")
    print(f"Preview: {work_dir / 'preview.png'}")
