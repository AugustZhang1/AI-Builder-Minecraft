"""From the AI's reply to blocks: rendering, voxelizing, previews, and the AI's review of its own design."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import itertools
import json
import logging
from pathlib import Path
import threading
from typing import Any, NamedTuple
import zlib

import numpy as np

from . import build, cli, config, figure, llm, preview, scad
from .build import DetailBox
from .chat import Heartbeat, Narrator
from .errors import BadReply, BuildError, LlmStopped
from .replies import Reply, parse_design
from .scad import Meshes
from .settings import PROVIDER_NAMES, get_review
from .state import STOP, Design

logger = logging.getLogger("mcmcp")

_FOR_PEOPLE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mesh-preview")  # files nothing waits for


class Request(NamedTuple):
    """What a design is made from; the same for its reviews and repairs."""

    description: str
    limits: tuple[int, int, int]
    image_png: bytes | None = None
    provider: str = "claude"

    @property
    def provider_name(self) -> str:
        return PROVIDER_NAMES.get(self.provider, self.provider.capitalize())


class Built(NamedTuple):
    """A design as blocks, with its folder and the reply it came from."""

    grid: np.ndarray
    palette: list[str]
    dboxes: list[DetailBox]
    skipped: bool  # the design was scaled down, so its detail blocks were left out
    reply: Reply
    dir: Path

    @property
    def design(self) -> Design:
        return self.grid, self.palette, self.dboxes


def new_folder(*labels: str) -> Path:
    """A new folder in config.WORK_DIR named after the time and the labels."""
    config.WORK_DIR.mkdir(parents=True, exist_ok=True)
    name = "-".join([datetime.now().strftime("%Y%m%d-%H%M%S"), *labels])
    for n in itertools.count(1):  # numbered if another run made one in the same second
        folder = config.WORK_DIR / (name if n == 1 else f"{name}-{n}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise AssertionError("unreachable")


def voxelize_design(reply: Reply, meshes: Meshes, limits: tuple[int, int, int], build_dir: Path) -> Built:
    """Turn the part meshes into blocks: pose them, voxelize, stamp the face, add stairs and slabs on
    slopes, apply texture mixes, map the details; and save the previews.
    A bad "pose" or "face" is skipped, it never fails the build. Details are skipped if the design had
    to be scaled down."""
    blocks, pose, face = reply.blocks, reply.pose, reply.face
    posed = None
    if pose or face:
        try:
            meshes, posed = figure.pose_parts(meshes, pose, face)
        except Exception as e:
            logger.warning("Pose skipped: %s", e)
    meshes, scale, origin = build.fit(meshes, limits)
    grid, palette, offset = build.voxelize(meshes, blocks, scale)
    painted = []
    if face and posed is not None:
        posed = posed.scaled(scale, origin)
        try:
            painted = figure.paint_face(grid, palette, offset, scale, face, posed, meshes)
        except Exception as e:
            logger.warning("Face skipped: %s", e)
    shaped: list[DetailBox] = []  # stairs and slabs; the AI's details go after them and win
    if config.SMOOTH:
        try:  # smoothing never fails a build
            smoothed, new_shaped = build.smooth(meshes, blocks, grid, palette, offset)
            if painted:  # the face stays on top: its cells set again, no stairs or slabs in front of it
                smoothed, new_shaped = figure.restore_face(smoothed, palette, new_shaped, painted)
            grid, shaped = smoothed, new_shaped
        except Exception as e:
            logger.warning("Stairs and slabs skipped: %s", e)
    if reply.mix:
        grid, palette = build.apply_mix(grid, palette, reply.mix, zlib.crc32(reply.scad.encode("utf-8")))
    skipped = scale < 1.0 and bool(reply.details)
    dboxes = shaped + ([] if skipped else build.detail_boxes(reply.details, offset, grid.shape))

    stamped = build.stamp_details(grid, palette, dboxes)

    def write_closeup() -> None:  # the head from the front, for the review
        if posed is not None and posed.centre is not None:
            png = figure.head_closeup(*stamped, offset, posed, meshes)
            if png:
                (build_dir / "closeup.png").write_bytes(png)

    def write_mesh_views() -> None:
        (build_dir / "mesh.png").write_bytes(preview.mesh_png(meshes, blocks))
        preview.export_glb(meshes, blocks, build_dir / "mesh.glb")

    def save(name: str, make: Callable[[], Any]) -> None:  # previews never fail a build
        try:
            make()
        except Exception as e:
            logger.warning("Failed to write %s: %s", name, e)

    save("preview.png", lambda: (build_dir / "preview.png").write_bytes(preview.blocks_png(*stamped)))
    save("closeup.png", write_closeup)
    _FOR_PEOPLE.submit(save, "the mesh views", write_mesh_views)
    return Built(grid, palette, dboxes, skipped, reply, build_dir)


def build_design(
    reply: Reply,
    limits: tuple[int, int, int],
    out_dir: Path,
    repair: Callable[[str, str], Reply] | None = None,
) -> Built:
    """Save, render and voxelize a design in out_dir. If its code can't be rendered or gives no blocks,
    repair(raw, error) is asked once for a corrected design."""
    save_design(out_dir, reply)
    try:
        return voxelize_design(reply, scad.render_parts(reply.scad, list(reply.blocks), out_dir), limits, out_dir)
    except BuildError as e:
        if repair is None or STOP.is_set():
            raise
        logger.warning("Design can't be built, asking for a correction: %s", e)
        (out_dir / "failed-response.txt").write_text(reply.raw, encoding="utf-8")
        return build_design(repair(reply.raw, str(e)), limits, out_dir)


def save_design(out_dir: Path, reply: Reply) -> None:
    """Writes response.txt, design.scad and blocks.json of a design to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"blocks": reply.blocks, "mix": reply.mix, "details": reply.details}
    data.update({k: v for k, v in (("pose", reply.pose), ("face", reply.face)) if v})
    (out_dir / "response.txt").write_text(reply.raw, encoding="utf-8")
    (out_dir / "design.scad").write_text(reply.scad, encoding="utf-8")
    (out_dir / "blocks.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_reply(scad_text: str, data: Any) -> Reply:
    """A design from a saved design.scad and the JSON of its blocks.json (or only a part -> block object)."""
    if not isinstance(data, dict):
        raise BuildError("The blocks file must hold a JSON object")
    if "blocks" not in data:
        data = {"blocks": data}
    return parse_design(f"```json\n{json.dumps(data)}\n```\n```openscad\n{scad_text}\n```\n")


def ask_with_progress(send: Callable[[str], Any], name: str, ask: Callable[[Callable[[str], None]], Any]) -> Any:
    """Runs ask(on_text) with a "still thinking" message now and then until the AI's first narration."""
    heartbeat = Heartbeat(send, name, config.HEARTBEAT_SECONDS)
    narrator = Narrator(send, on_first=heartbeat.stop)
    heartbeat.start()
    try:
        result = ask(narrator.feed)
    finally:
        heartbeat.stop()
    narrator.flush()
    return result


def design(request: Request, send: Callable[[str], Any]) -> Reply:
    """Asks the AI for a design, narrating its progress. If the answer can't be used, asks once for a
    corrected one."""
    return corrected(request, send, lambda on_text: llm.design(
        request.description, request.limits, image_png=request.image_png,
        on_text=on_text, provider=request.provider, stop=STOP,
    ))


def corrected(request: Request, send: Callable[[str], Any], ask: Callable[[Callable[[str], None]], Any]) -> Any:
    """ask_with_progress for a design; an answer that can't be used goes back once with the error."""
    try:
        return ask_with_progress(send, request.provider_name, ask)
    except BadReply as e:
        if STOP.is_set():
            raise
        logger.warning("Unusable design, asking for a correction: %s", e)
        return repairer(request, send)(e.raw, str(e))


def repairer(request: Request, send: Callable[[str], Any]) -> Callable[[str, str], Reply]:
    """The repair function for build_design."""
    def repair(raw: str, error: str) -> Reply:
        send("The design has a mistake; asking for a corrected one...")
        return ask_with_progress(send, request.provider_name, lambda on_text: llm.repair(
            request.description, request.limits, raw, error, image_png=request.image_png,
            on_text=on_text, provider=request.provider, stop=STOP,
        ))
    return repair


def _review_picture(built: Built, image_png: bytes | None) -> bytes:
    """The preview for the AI's review; with a close-up of the head (and the reference face) for a figure."""
    picture = (built.dir / "preview.png").read_bytes()
    face = built.reply.face
    if not (built.reply.pose or face):
        return picture
    try:
        panels: list[tuple[str, bytes]] = []
        closeup = built.dir / "closeup.png"
        if closeup.exists():
            panels.append(("head close-up (front)", closeup.read_bytes()))
        box = face.get("box") if face else None
        if image_png and box:
            zoomed = figure.zoomed_reference(box, image_png)
            if zoomed:
                panels.append(("reference face (zoomed)", zoomed))
        if panels:
            picture = figure.composite(picture, panels)
            (built.dir / "review_input.png").write_bytes(picture)
    except Exception as e:
        logger.warning("Review composite skipped: %s", e)
    return picture


def review_design(request: Request, built: Built, send: Callable[[str], Any]) -> Built:
    """Asks the AI to check a preview of its build once. Returns the improved build, or the same one if
    the AI keeps it or the review fails."""
    try:
        send("Checking the design...")
        picture = _review_picture(built, request.image_png)
        heartbeat = Heartbeat(send, request.provider_name, config.HEARTBEAT_SECONDS)
        heartbeat.start()
        try:
            reply = llm.review(
                request.description, request.limits, built.reply.raw, picture,
                image_png=request.image_png, provider=request.provider, stop=STOP,
                figure=bool(built.reply.pose or built.reply.face),
            )
        finally:
            heartbeat.stop()
        if reply is None:
            send("Review: kept the design.")
            return built
        improved = build_design(reply, request.limits, built.dir / "review")
        send("Review: improved the design.")
        return improved
    except Exception as e:
        if STOP.is_set():
            logger.info("Review stopped: %s", e)
        else:
            logger.warning("Review failed: %s", e)
            send("Review failed; building the first design.")
        return built


def make(request: Request, build_dir: Path, send: Callable[[str], Any]) -> Built:
    """One design: the AI's design, built, and its review if that is on."""
    reply = design(request, send)
    send("Rendering...")
    built = build_design(reply, request.limits, build_dir, repairer(request, send))
    if get_review() and not STOP.is_set():
        built = review_design(request, built, send)
    return built


# ---- Best of 2 ----


def design_two(request: Request, send: Callable[[str], Any]) -> list[Any]:
    """Runs two llm.design calls at the same time, each in its own work folder. Only the first
    narrates; the heartbeat runs until both are done. Returns [a, b]: a reply, or the exception if
    that design failed."""
    heartbeat = Heartbeat(send, request.provider_name, config.HEARTBEAT_SECONDS)
    narrator = Narrator(send)
    results: list[Any] = [None, None]

    def work(i: int) -> None:
        try:
            results[i] = llm.design(
                request.description,
                request.limits,
                image_png=request.image_png,
                on_text=narrator.feed if i == 0 else None,
                provider=request.provider,
                work_dir=cli.WORK_DIR / "ab"[i],
                stop=STOP,
            )
        except Exception as e:
            results[i] = e

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in (0, 1)]
    heartbeat.start()
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        heartbeat.stop()
    narrator.flush()
    return results


def build_versions(
    results: list[Any], limits: tuple[int, int, int], build_dir: Path, send: Callable[[str], Any]
) -> dict[str, Built]:
    """Builds the designs from design_two: A in build_dir, B in build_dir/b. Returns the ones that
    worked by their letter; if none did, raises A's error."""
    versions: dict[str, Built] = {}
    failed: list[str] = []
    first_error: Exception | None = None
    for label, result, folder in zip("AB", results, (build_dir, build_dir / "b")):
        if versions and STOP.is_set():
            break  # !designstop: one version is enough
        try:
            if isinstance(result, Exception):
                raise result
            versions[label] = build_design(result, limits, folder)
        except Exception as e:
            logger.warning("Version %s failed: %s", label, e)
            if not isinstance(e, LlmStopped):
                failed.append(label)
            first_error = first_error or e
    if not versions:
        raise first_error or RuntimeError("No design")
    if failed:
        send(f"Version {failed[0]} failed; using version {next(iter(versions))}.")
    return versions


def choose_version(
    request: Request, versions: dict[str, Built], build_dir: Path, send: Callable[[str], Any]
) -> tuple[Built, str]:
    """Asks the AI to pick the better of two versions (and fix it) instead of the review round.
    With only one version (or after !designstop) that one goes through the normal review round.
    If the pick fails, A is used. Returns (the final build, a note about the pick)."""
    label, built = next(iter(versions.items()))
    if len(versions) == 1 or STOP.is_set():
        if get_review() and not STOP.is_set():
            built = review_design(request, built, send)
        return built, f"{label} (not compared)"

    send("Comparing the two versions...")
    heartbeat = Heartbeat(send, request.provider_name, config.HEARTBEAT_SECONDS)
    heartbeat.start()
    try:
        index, revised = llm.pick(
            request.description,
            request.limits,
            [(v.reply.raw, (v.dir / "preview.png").read_bytes()) for v in versions.values()],
            image_png=request.image_png,
            provider=request.provider,
            stop=STOP,
        )
    except Exception as e:
        if STOP.is_set():
            logger.info("Pick stopped: %s", e)
            return built, "A (stopped)"
        logger.warning("Pick failed: %s", e)
        send("Picking failed; building version A.")
        return built, "A (the pick failed)"
    finally:
        heartbeat.stop()

    label, built = list(versions.items())[index]
    if revised is None:
        send(f"Picked version {label}.")
        return built, label
    try:
        improved = build_design(revised, request.limits, build_dir / "review")
    except Exception as e:
        logger.warning("Improved version failed: %s", e)
        send(f"Picked version {label}; the improvement failed.")
        return built, f"{label} (the improvement failed)"
    send(f"Picked version {label} and improved it.")
    return improved, f"{label} (improved)"


def make_best(request: Request, build_dir: Path, send: Callable[[str], Any]) -> tuple[Built, str]:
    """Two designs at the same time, and the AI keeps (and may improve) the better one."""
    results = design_two(request, send)
    send("Rendering...")
    versions = build_versions(results, request.limits, build_dir, send)
    return choose_version(request, versions, build_dir, send)
