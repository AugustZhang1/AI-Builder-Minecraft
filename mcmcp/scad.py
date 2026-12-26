"""Run OpenSCAD: a design's code -> one triangle mesh per part."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import os
from pathlib import Path
import re
import subprocess
import uuid

import numpy as np

from . import config
from .errors import BuildError

logger = logging.getLogger("mcmcp")

Meshes = dict[str, np.ndarray]  # part -> its triangles, float array (n, 3, 3)

FORBIDDEN_RE = re.compile(r"\b(?:import\s*\(|include[\s>]*<|use[\s>]*<|surface\s*\()")
STRING_OR_COMMENT_RE = re.compile(r'"(?:\\[\s\S]|[^"\\])*(?:"|\\?\Z)|//[^\n]*|/\*[\s\S]*?(?:\*/|\Z)')
PART_NAME_RE = re.compile(r"[a-z0-9_]{1,32}")

_STL_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attributes", "<u2")])


def read_stl(path: Path) -> np.ndarray:
    """The triangles (n, 3, 3) of a binary or ASCII STL file."""
    data = path.read_bytes()
    if len(data) >= 84 and len(data) == 84 + 50 * int.from_bytes(data[80:84], "little"):
        return np.frombuffer(data, dtype=_STL_RECORD, offset=84)["corners"].astype(np.float64)
    corners = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
    return np.array(corners, dtype="S32").astype(np.float64).reshape(-1, 3, 3)


def _render_part(name: str, build_dir: Path) -> np.ndarray | None:
    """Export one part (-D part="name") to <name>.stl and read it. None if the part is empty."""
    stl = build_dir / f"{name}.stl"
    stl.unlink(missing_ok=True)
    cmd = [item.replace("{cwd}", str(build_dir)) for item in config.OPENSCAD_CMD]
    container = None
    if len(cmd) > 1 and cmd[1] == "run":  # docker run: named, so that a timeout can stop the container too
        container = f"mcmcp-{uuid.uuid4().hex[:12]}"
        cmd[2:2] = ["--name", container]
    cmd += ["--backend=manifold", "--export-format", "binstl", "-D", f'part="{name}"', "-o", stl.name, "design.scad"]
    try:
        proc = subprocess.run(
            cmd,
            cwd=build_dir,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=config.OPENSCAD_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        if container:
            subprocess.run([cmd[0], "kill", container], capture_output=True, timeout=30, check=False)
        raise BuildError(f"OpenSCAD timed out rendering part {name!r}") from None
    except OSError as e:
        raise BuildError(f"Failed to execute OpenSCAD for part {name!r}: {e}") from e

    output = proc.stdout or ""
    if "Current top level object is empty" not in output:
        if proc.returncode != 0:
            tail = "\n".join(output.strip().splitlines()[-10:]) or f"exit code {proc.returncode}"
            raise BuildError(f"OpenSCAD failed on part {name!r} (exit code {proc.returncode}):\n{tail}")
        if stl.exists():
            triangles = read_stl(stl)
            if len(triangles):
                return triangles
    logger.warning("Part %r is empty", name)
    return None


def render_parts(scad_text: str, parts: list[str], build_dir: Path) -> Meshes:
    """Write design.scad into build_dir and render its parts, a few at a time.
    Returns part -> triangles in the order of parts; parts that render empty are left out."""
    if FORBIDDEN_RE.search(STRING_OR_COMMENT_RE.sub(" ", scad_text.replace("\ufeff", ""))):  # import/**/( is an import too
        raise BuildError("OpenSCAD code contains forbidden construct (import, include, use, or surface)")
    for name in parts:
        if not PART_NAME_RE.fullmatch(name):
            raise BuildError(f"Invalid part name {name!r}: must match ^[a-z0-9_]{{1,32}}$")

    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "design.scad").write_text(scad_text, encoding="utf-8")

    pool = ThreadPoolExecutor(max_workers=max(1, min(config.OPENSCAD_JOBS, os.cpu_count() or 1)))
    try:
        jobs = {name: pool.submit(_render_part, name, build_dir) for name in parts}
        meshes = {name: job.result() for name, job in jobs.items()}
    finally:
        pool.shutdown(cancel_futures=True)  # after an error, the parts still waiting are not rendered
    return {name: mesh for name, mesh in meshes.items() if mesh is not None}
