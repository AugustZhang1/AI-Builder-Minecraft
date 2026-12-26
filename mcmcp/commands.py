"""The chat commands: who may use them, how their arguments are read, and what they run."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import json
import logging
from pathlib import Path
import threading
from typing import Any, NamedTuple

from . import config, saves, schem, statue
from .chat import (
    HELP_LINES,
    error_line,
    parse_command,
    parse_pixelart_command,
    parse_statue_command,
    parse_word_command,
    send_message,
)
from .design_runs import run_build, run_fix, run_interior, run_load, run_move, run_place
from .edit_runs import edit_box, run_edit, run_edit_place, run_edit_undo, run_pos
from .image_runs import run_pixelart, run_statue
from .placing import clear_preview
from .rcon import Rcon
from .settings import (
    PROVIDER_NAMES,
    get_animate,
    get_best,
    get_provider,
    get_review,
    get_statue_check,
    save_setting,
)
from .state import LAST_DESIGNS, LAST_SOURCES, PREVIEWS, STOP, player_key

logger = logging.getLogger("mcmcp")

BUSY = "A build is already running. Try again when it finishes."
BAD_NAME = "Invalid name. Use lowercase letters, digits, _ or -, up to 32 characters."


def is_op(player: str, ops_file: Path | None = None) -> bool:
    """Checks ops.json for the player name (case-insensitive)."""
    ops_file = ops_file or config.OPS_FILE
    try:
        data = json.loads(ops_file.read_text(encoding="utf-8"))
        return any(player_key(op.get("name", "")) == player_key(player) for op in data if isinstance(op, dict))
    except FileNotFoundError:
        return False
    except Exception as e:
        logger.warning("Failed to read ops file %s: %s", ops_file, e)
        return False


class Call(NamedTuple):
    """One command typed by a player."""

    rcon: Rcon | None
    player: str
    word: str  # the command, e.g. "!design"
    message: str
    lock: threading.Lock
    prefix: str = "[design]"

    @property
    def key(self) -> str:
        return player_key(self.player)

    @property
    def arg(self) -> str | None:
        """What was typed after the command."""
        return parse_word_command(self.message, self.word)[1]

    def send(self, msg: str) -> None:
        send_message(self.rcon, self.player, msg, prefix=self.prefix)

    def start(self, run: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Runs run(rcon, player, ...) in the background, one at a time."""
        if not self.lock.acquire(blocking=False):
            self.send(BUSY)
            return
        STOP.clear()  # here, before the next chat line is read: a quick !designstop must not get lost

        def worker() -> None:
            try:
                run(self.rcon, self.player, *args, **kwargs)
            except Exception as e:  # what a run doesn't handle itself, e.g. a lost connection
                logger.exception("%s failed for player %s: %s", self.word, self.player, e)
                self.send(f"{self.word} failed: {error_line(e)}")
            finally:
                self.lock.release()

        threading.Thread(target=worker, daemon=True).start()


# ---- Designs ----


def _design(call: Call) -> None:
    _, description, image_url = parse_command(call.message)
    logger.info("Command from %s: desc=%r img=%r", call.player, description, image_url)
    if not description and not image_url:
        call.send("Usage: !design <description>  or  !design <image link> <description>")
        return
    call.start(run_build, description, image_url=image_url, preview=True)


def _fix(call: Call) -> None:
    if call.arg is None:
        call.send("Usage: !designfix <changes>, e.g. !designfix make the roof taller")
    elif call.key not in LAST_SOURCES:
        call.send("No design to change. Use !design first.")
    else:
        call.start(run_fix, call.arg)


def _interior(call: Call) -> None:
    if call.key not in LAST_DESIGNS:
        call.send("No design to furnish. Use !design first.")
    else:
        call.start(run_interior, call.arg or "")


def _move(call: Call) -> None:
    if call.key not in LAST_DESIGNS:
        call.send("No saved design. Use !design first.")
    else:
        call.start(run_move)


def _place(call: Call) -> None:
    shown = PREVIEWS.get(call.key)
    if shown is not None and shown.edit is not None:
        call.start(run_edit_place)
    elif call.key not in LAST_DESIGNS:
        call.send("No saved design. Use !design first.")
    else:
        call.start(run_place)


def _remove_preview(rcon: Rcon, player: str) -> None:
    clear_preview(rcon, player)
    send_message(rcon, player, "Preview removed.")


def _stop(call: Call) -> None:
    if call.lock.locked():
        STOP.set()
        call.send("Stopping...")
    elif call.key in PREVIEWS:
        call.start(_remove_preview)
    else:
        call.send("Nothing is running.")


# ---- Saved designs ----


def _save(call: Call) -> None:
    name = call.arg and call.arg.lower()
    design = LAST_DESIGNS.get(call.key)
    if name is None:
        call.send("Usage: !save <name>")
    elif not saves.valid_name(name):
        call.send(BAD_NAME)
    elif design is None:
        call.send("No design to save. Use !design first.")
    else:
        try:
            replaced = saves.save(name, design)
        except OSError:
            logger.exception("Could not save design %s", name)
            call.send("Could not save that design.")
            return
        call.send(f"Saved design '{name}'" + (" (overwrote the old save)." if replaced else "."))


def _load(call: Call) -> None:
    name = call.arg and call.arg.lower()
    if name is None:
        call.send("Usage: !load <name>")
    elif not saves.valid_name(name):
        call.send(BAD_NAME)
    else:
        call.start(run_load, name)


def _saves(call: Call) -> None:
    if call.arg is not None:
        call.send("Usage: !saves")
        return
    try:
        names = saves.list_saved()
    except OSError:
        call.send("Could not list saved designs.")
        return
    line = "Saved designs: " + (", ".join(names) if names else "none.")
    if len(line) > 240:
        line = line[:230].rsplit(", ", 1)[0] + ", ..."
    call.send(line)


def _export(call: Call) -> None:
    design = LAST_DESIGNS.get(call.key)
    if design is None:
        call.send("No design to export. Use !design first.")
        return
    try:
        filename = f"{call.player}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.schem"
        count = schem.write_schem(config.WORK_DIR / "schematics" / filename, *design)
        x, y, z = design[0].shape
        call.send(f"Exported {filename} ({x}x{z}x{y}, {count:,} blocks).")
    except Exception:
        logger.exception("Schematic export failed for player %s", call.player)
        call.send("Couldn't export that design.")


# ---- Changing a build in the world ----


def _pos(call: Call) -> None:
    run_pos(call.rcon, call.player, int(call.word[-1]))


def _edit(call: Call) -> None:
    if call.arg is None:
        call.send("Usage: !edit <changes>, e.g. !edit add a chimney (after !pos1 and !pos2)")
        return
    found = edit_box(call.key)
    if isinstance(found, str):
        call.send(found)
    else:
        call.start(run_edit, call.arg)


def _edit_undo(call: Call) -> None:
    call.start(run_edit_undo)


# ---- Pictures and statues ----


def _pixelart(call: Call) -> None:
    call = call._replace(prefix="[pixelart]")
    _, url, width = parse_pixelart_command(call.message)
    if not url:
        call.send("Usage: !pixelart <image link> [width]")
    else:
        call.start(run_pixelart, url, width=width)


def _statue(call: Call) -> None:
    call = call._replace(prefix="[statue]")
    _, source, model, height, reference = parse_statue_command(call.message)
    if source is None:
        call.send(
            "Usage: !statue <image link> [model] [height]  or  !statue <mesh> [image link] [height]  or  !statue list"
        )
    elif source == "list":
        for name, (description, _) in statue.MODELS.items():
            call.send(f"{name}{' (default)' if name == config.STATUE_MODEL else ''} - {description}")
        call.send("Mesh files: " + (", ".join(statue.mesh_files()) or "none (put .glb files in statues/)"))
    elif model is not None and model not in statue.MODELS:
        call.send(f"Unknown model: {model}. !statue list shows them.")
    elif not source.startswith(("http://", "https://")) and statue.find_mesh(source) is None:
        call.send(f"No mesh file called {source}. !statue list shows them.")
    else:
        call.start(run_statue, source, model=model, height=height, reference_url=reference)


# ---- Settings ----


def _switch(setting: str, get: Callable[[], bool], label: str) -> Callable[[Call], None]:
    """The handler of an on/off setting."""
    def handle(call: Call) -> None:
        choice = call.arg and call.arg.lower()
        if choice is None:
            call.send(f"{label}: {'on' if get() else 'off'}.")
        elif choice in ("on", "off"):
            save_setting(setting, choice == "on")
            call.send(f"{label} turned {choice}.")
        else:
            call.send(f"Usage: {call.word} on|off")
    return handle


def _ai(call: Call) -> None:
    choice = call.arg and call.arg.lower()
    if choice is None:
        call.send(f"AI: {PROVIDER_NAMES[get_provider()]}")
    elif choice in PROVIDER_NAMES:
        save_setting("provider", choice)
        call.send(f"AI set to {PROVIDER_NAMES[choice]}.")
    else:
        call.send("Usage: !designai claude|gemini")


HANDLERS: dict[str, Callable[[Call], None]] = {
    "!design": _design,
    "!designfix": _fix,
    "!interior": _interior,
    "!pos1": _pos,
    "!pos2": _pos,
    "!edit": _edit,
    "!editundo": _edit_undo,
    "!move": _move,
    "!place": _place,
    "!save": _save,
    "!load": _load,
    "!saves": _saves,
    "!export": _export,
    "!pixelart": _pixelart,
    "!statue": _statue,
    "!statuecheck": _switch("statue_check", get_statue_check, "Statue check"),
    "!designstop": _stop,
    "!designai": _ai,
    "!designanim": _switch("animate", get_animate, "Builder animation"),
    "!designreview": _switch("review", get_review, "Design review"),
    "!designbest": _switch("best", get_best, "Best of 2 designs"),
}
NO_ARGUMENTS = {"!pos1", "!pos2", "!editundo", "!move", "!place", "!export", "!designstop", "!designhelp"}
PREFIXES = {"!pixelart": "[pixelart]", "!statue": "[statue]"}


def handle_chat_line(player: str, message: str, rcon: Rcon | None, build_lock: threading.Lock) -> None:
    """Runs the command in a chat message, if there is one."""
    words = message.split(maxsplit=1)
    word = words[0].lower() if words else ""
    if word in NO_ARGUMENTS and len(words) > 1:
        return  # just chat
    if word == "!designhelp":  # anyone may ask; the commands stay op-only
        for line in HELP_LINES:
            send_message(rcon, player, line)
        return
    handler = HANDLERS.get(word)
    if handler is None:
        return
    if not is_op(player):
        send_message(rcon, player, f"Only ops can use {word}.", prefix=PREFIXES.get(word, "[design]"))
        return
    handler(Call(rcon, player, word, message, build_lock))
