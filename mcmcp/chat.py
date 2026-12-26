"""Reading commands from the server log and talking to players: chat lines, narration and progress messages."""
from __future__ import annotations

from collections.abc import Callable, Iterator
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, BinaryIO

from . import config, statue
from .rcon import Rcon

logger = logging.getLogger("mcmcp")

# Anchored to the line's own "[time] [thread/LEVEL]: " header: text a player controls (/me, item
# and mob names in death messages) can hold "]: <SomeOp> !design ..." further along the line.
CHAT_RE = re.compile(r"^(?:\[[^\]]*\] ?)+: (?:\[Not Secure\] )?<([A-Za-z0-9_]{3,16})> (.*)$")
URL_RE = re.compile(r"https?://\S+")
FRANK_RE = re.compile(r"\bfrank\b", re.IGNORECASE)
NARRATION_RE = re.compile(r"^\s*//\s*>\s*(.+?)\s*$")


HELP_LINES = (
    "Commands (ops only):",
    "!design <description> - the AI designs it and shows you a preview to place",
    "!design <image link> <description> - the same, using the picture as a reference",
    "!designfix <changes> - the AI changes your last design, e.g. !designfix make the roof taller",
    "!interior [what you want] - the AI furnishes the inside of your last design, e.g. !interior a cozy two-room cottage",
    "!pos1, !pos2 - mark the two corners of a box around any build, at the block you stand in",
    "!edit <changes> - the AI changes the build in that box and shows the changes, e.g. !edit add a chimney",
    "!editundo - takes back your last placed !edit",
    "!move - moves the preview to where you stand, facing where you look",
    "!place - builds the preview where it is (or your last design where you stand)",
    "!save <name> - saves your last design for later",
    "!load <name> - loads a saved design and shows its preview",
    "!saves - lists your saved designs",
    "!export - saves your last design as a schematic file (.schem)",
    "!pixelart <image link> [width] - builds the picture as a flat wall (no AI)",
    "!statue <image or mesh> [model] [height] - builds a 3D statue (height 40-256 blocks, default 180)",
    "!statue <mesh link or name> <image link> [height] - a mesh with its picture, for !statuecheck",
    "!statue list - shows 3D models and saved mesh files",
    "!statuecheck [on|off] - shows or switches the AI's check of a statue against its picture",
    "!designstop - stops the build that is running, or removes your preview",
    "!designai [claude|gemini] - shows or switches the AI",
    "!designanim [on|off] - shows or switches the builder crew animation",
    "!designreview [on|off] - shows or switches the AI's check of its own build",
    "!designbest [on|off] - makes two designs, keeps the better one (about twice the AI usage)",
    "!designhelp - shows this list",
)


MAX_MESSAGE_BYTES = 600  # longer messages are cut: a command must fit into one RCON packet
LOG_POLL_SECONDS = 0.1   # how often the server log is checked for new lines

listener: Callable[[str], Any] | None = None  # also gets every message sent (MCP mode)


def tail_log(log_path: Path) -> Iterator[str]:
    """Yields the lines that are added to log_path from now on, also after the server rotates or
    restarts the log."""
    from_end = log_path.exists()
    while True:
        try:
            f = open(log_path, "rb")
        except OSError:
            time.sleep(LOG_POLL_SECONDS)
            continue
        with f:
            if from_end:
                f.seek(0, os.SEEK_END)
            from_end = False
            yield from _lines_until_replaced(f, log_path)


def _lines_until_replaced(f: BinaryIO, log_path: Path) -> Iterator[str]:
    """The complete lines of an open log as they are written, until another file takes its place."""
    buf = b""
    replaced = False
    while True:
        chunk = f.read()
        if chunk:
            *lines, buf = (buf + chunk).split(b"\n")
            for line in lines:
                yield line.decode("utf-8", errors="replace").rstrip("\r")
        elif replaced:
            return
        else:
            time.sleep(LOG_POLL_SECONDS)
            try:
                now = log_path.stat()
            except OSError:
                continue  # the log is being rotated; the next pass sees the new file
            if not os.path.samestat(now, os.fstat(f.fileno())):
                replaced = True  # one more read, for lines written just before
            elif now.st_size < f.tell():
                f.seek(0)  # the log was emptied
                buf = b""


def parse_chat_line(line: str) -> tuple[str, str] | None:
    """Extracts (player, message) from a vanilla 1.21.1 log line, or None."""
    m = CHAT_RE.search(line)
    if not m:
        return None
    return m.group(1), m.group(2)


def sanitize_frank(text: str) -> str:
    """Replaces the word 'frank' (case-insensitive) with 'Fr*nk'."""
    return FRANK_RE.sub("Fr*nk", text)


def send_message(
    rcon: Rcon | None,
    player: str | None,
    msg: str,
    prefix: str = "[design]",
) -> None:
    """Sends a gold tellraw message to the player, sanitizing 'frank'."""
    if listener is not None:
        listener(msg)
    text = f"{prefix} {sanitize_frank(msg)}"
    if not rcon or not player:
        logger.info("[tellraw -> %s] %s", player or "<no-player>", text)
        return
    text = text.encode("utf-8", errors="replace")[:MAX_MESSAGE_BYTES].decode("utf-8", errors="ignore")
    try:
        rcon.command(f"tellraw {player} " + json.dumps({"text": text, "color": "gold"}, ensure_ascii=False))
    except Exception as e:
        logger.warning("Failed to send tellraw to %s: %s", player, e)


def error_line(e: Exception) -> str:
    """First line of an error message, at most 100 characters."""
    message = str(e).strip()
    line = message.splitlines()[0] if message else type(e).__name__
    return line[:97] + "..." if len(line) > 100 else line


class Heartbeat:
    """Daemon thread that periodically sends a heartbeat status message."""

    def __init__(
        self,
        send: Callable[[str], Any],
        name: str,
        interval: float | int = config.HEARTBEAT_SECONDS,
    ) -> None:
        self.send = send
        self.name = name
        self.interval = interval
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            self.stop()
        self._stop_event.clear()
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.wait(self.interval):
            elapsed = max(0, int(time.time() - self._start_time))
            mins = elapsed // 60
            secs = elapsed % 60
            time_str = f"{mins}m {secs}s" if mins > 0 else f"{secs}s"
            try:
                self.send(f"{self.name} is thinking... ({time_str})")
            except Exception as e:
                logger.warning("Heartbeat send failed: %s", e)

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t and t.is_alive():
            if threading.current_thread() != t:
                t.join(timeout=1.0)


class Narrator:
    """Parses streaming code chunks for narration comments (// > text) and sends them."""

    def __init__(
        self,
        send: Callable[[str], Any],
        on_first: Callable[[], Any] | None = None,
    ) -> None:
        self.send = send
        self.on_first = on_first
        self._buf = ""
        self._first = True

    def feed(self, chunk: str) -> None:
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._process_line(line.rstrip("\r"))

    def flush(self) -> None:
        if self._buf:
            line = self._buf.rstrip("\r")
            self._buf = ""
            self._process_line(line)

    def _process_line(self, line: str) -> None:
        m = NARRATION_RE.match(line)
        if m:
            text = m.group(1)[:100]
            if self._first:
                self._first = False
                if self.on_first:
                    try:
                        self.on_first()
                    except Exception as e:
                        logger.warning("Error in on_first callback: %s", e)
            self.send(text)


# ---- Commands with arguments ----


def parse_word_command(message: str, word: str) -> tuple[bool, str | None]:
    """Parses `word [arg]` (case-insensitive). Returns (is_command, arg_or_None)."""
    msg = message.strip()
    n = len(word)
    if not (msg.lower().startswith(word) and (len(msg) == n or msg[n].isspace())):
        return False, None
    arg = msg[n:].strip()
    return True, arg if arg else None


def parse_command(message: str) -> tuple[bool, str, str | None]:
    """Parses a message for the !design command.

    Returns (is_command, description, image_url).
    If message is not a !design command, returns (False, "", None).
    """
    msg = message.strip()
    if not (msg.lower().startswith("!design") and (len(msg) == 7 or msg[7].isspace())):
        return False, "", None

    rest = msg[7:].strip()
    match = URL_RE.search(rest)
    if match:
        image_url = match.group(0)
        desc = (rest[:match.start()] + " " + rest[match.end():]).strip()
        desc = re.sub(r"\s+", " ", desc).strip()
    else:
        image_url = None
        desc = rest

    return True, desc, image_url


def parse_pixelart_command(message: str) -> tuple[bool, str | None, int | None]:
    """Parses a message for the !pixelart command.

    Returns (is_command, image_url_or_None, width_or_None).
    If it is a !pixelart command but has invalid arguments, returns (True, None, None).
    """
    msg = message.strip()
    if not (msg.lower().startswith("!pixelart") and (len(msg) == 9 or msg[9].isspace())):
        return False, None, None

    rest = msg[9:].strip()
    match = URL_RE.search(rest)
    if not match:
        return True, None, None

    url = match.group(0)
    tokens = (rest[:match.start()] + " " + rest[match.end():]).split()
    if not tokens:
        return True, url, None
    if len(tokens) == 1:
        try:
            val = int(tokens[0])
            if val > 0:
                return True, url, val
            return True, None, None
        except ValueError:
            return True, None, None

    return True, None, None


def parse_statue_command(
    message: str,
) -> tuple[bool, str | None, str | None, int | None, str | None]:
    """Parses a message for the !statue command.

    Returns (is_command, source_or_None, model_or_None, height_or_None, reference_url_or_None).
    """
    msg = message.strip()
    if not (msg.lower().startswith("!statue") and (len(msg) == 7 or msg[7].isspace())):
        return False, None, None, None, None

    rest = msg[7:].strip()
    if not rest:
        return True, None, None, None, None

    urls = URL_RE.findall(rest)
    if len(urls) > 2:
        return True, None, None, None, None

    if len(urls) == 2:
        source = urls[0]
        reference_url = urls[1]
        tokens = URL_RE.sub(" ", rest).split()
        if len(tokens) > 2:
            return True, None, None, None, None
        model: str | None = None
        height: int | None = None
        for tok in tokens:
            if tok.isdigit():
                if height is not None:
                    return True, None, None, None, None
                h_val = int(tok)
                if not (40 <= h_val <= 256):
                    return True, None, None, None, None
                height = h_val
            else:
                if model is not None:
                    return True, None, None, None, None
                model = tok.lower()
        return True, source, model, height, reference_url

    if len(urls) == 1:
        the_url = urls[0]
        tokens = URL_RE.sub(" ", rest).split()
        if len(tokens) > 2:
            return True, None, None, None, None
        height: int | None = None
        non_digit_tokens: list[str] = []
        for tok in tokens:
            if tok.isdigit():
                if height is not None:
                    return True, None, None, None, None
                h_val = int(tok)
                if not (40 <= h_val <= 256):
                    return True, None, None, None, None
                height = h_val
            else:
                non_digit_tokens.append(tok)

        if len(non_digit_tokens) > 1:
            return True, None, None, None, None

        if len(non_digit_tokens) == 1:
            tok = non_digit_tokens[0]
            if tok.lower() in statue.MODELS:
                return True, the_url, tok.lower(), height, None
            else:
                return True, tok, None, height, the_url

        return True, the_url, None, height, None

    tokens = rest.split()
    if len(tokens) == 1:
        tok = tokens[0]
        if tok.lower() == "list":
            return True, "list", None, None, None
        return True, tok, None, None, None

    if len(tokens) == 2:
        name, h_tok = tokens
        if name.lower() == "list":
            return True, None, None, None, None
        if not h_tok.isdigit():
            return True, None, None, None, None
        h_val = int(h_tok)
        if not (40 <= h_val <= 256):
            return True, None, None, None, None
        return True, name, None, h_val, None

    return True, None, None, None, None
