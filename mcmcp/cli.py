"""Running the AI command-line programs (claude and agy) and getting their answer as text."""
from __future__ import annotations

import base64
from collections.abc import Callable, Iterator
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
from typing import Any, NamedTuple

from . import config
from .errors import LlmError, LlmStopped

logger = logging.getLogger("mcmcp")

WORK_DIR = Path(tempfile.gettempdir()) / "mcmcp-cli"


class Doc(NamedTuple):
    """Something the AI has to look at: a text or a PNG picture."""

    name: str           # its file name (Gemini gets it as a file)
    about: str          # what it is, e.g. "The reference image"
    data: str | bytes
    label: str = ""     # the line before it for Claude, which gets it in the message


def claude_command(prompt_file: Path, tools: str = "") -> list[str]:
    """The argv for the claude CLI, with the instructions in prompt_file."""
    exe = shutil.which("claude")
    if exe is None:
        raise LlmError("`claude` CLI executable not found on PATH")
    return [
        exe, "-p",
        "--model", config.CLAUDE_MODEL,
        "--effort", config.CLAUDE_EFFORT,
        "--system-prompt-file", str(prompt_file),
        "--tools", tools,
        "--strict-mcp-config",
        "--setting-sources", "",
        "--no-session-persistence",
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--include-partial-messages",
        "--verbose",
    ]


def gemini_command(prompt: str) -> list[str]:
    """The argv for the agy CLI."""
    exe = shutil.which("agy")
    if exe is None:
        raise LlmError("`agy` CLI not found on PATH")
    return [exe, "-p", prompt, "--model", config.GEMINI_MODEL, "--output-format", "stream-json", "--sandbox"]


def claude_message(content: list[str | Doc]) -> str:
    """The stream-json line with the task for the claude CLI."""
    parts: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
        elif isinstance(item.data, str):
            parts.append({"type": "text", "text": f"{item.label or item.about + ':'}\n{item.data}"})
        else:
            if item.label:
                parts.append({"type": "text", "text": item.label})
            image = base64.b64encode(item.data).decode("ascii")
            parts.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}})
    return json.dumps({"type": "user", "message": {"role": "user", "content": parts}}) + "\n"


def gemini_prompt(prompt_file: Path, content: list[str | Doc], rules: str, work: Path) -> str:
    """The prompt for the agy CLI. Everything long goes in files: on the command line it can pass
    Windows' length limit."""
    texts = []
    for item in content:
        if isinstance(item, str):
            texts.append(item)
        else:
            path = work / item.name
            path.write_bytes(item.data.encode("utf-8") if isinstance(item.data, str) else item.data)
            texts.append(f"{item.about} is the file {path}. Look at it first.")
    return "\n\n".join([
        f"Your instructions are the file {prompt_file}. Read all of it first and follow it exactly.",
        "Do not use any tools, except to read the files named here. "
        f"Do not run commands, and do not create, edit or delete files. {rules}",
        *texts,
    ])


def ask(
    provider: str,
    instructions: str,
    content: list[str | Doc],
    *,
    rules: str,
    work_dir: Path | None = None,
    on_text: Callable[[str], Any] | None = None,
    stop: threading.Event | None = None,
    timeout: float = config.CLAUDE_TIMEOUT,
    read_files: bool = False,
) -> str:
    """Asks an AI and returns its whole answer; on_text gets it piece by piece as it arrives.
    rules: what the answer may be, in a sentence (for Gemini, which tends to add more).
    work_dir: the folder for its files (default WORK_DIR); calls that run at the same time need
    different ones. read_files: Claude may read files in it (Gemini always may).
    Raises LlmStopped if stop gets set, and LlmError if the call fails or the answer is empty."""
    if provider not in config.PROVIDERS:
        raise LlmError(f"Unknown provider: {provider!r}. Must be one of {config.PROVIDERS}")
    try:
        work = (work_dir or WORK_DIR).resolve()
        work.mkdir(parents=True, exist_ok=True)
        prompt_file = work / "instructions.md"
        prompt_file.write_text(instructions, encoding="utf-8")
        if provider == "claude":
            cmd, stdin = claude_command(prompt_file, "Read" if read_files else ""), claude_message(content)
        else:
            cmd, stdin = gemini_command(gemini_prompt(prompt_file, content, rules, work)), None
        chunks = []
        for chunk in run(cmd, stdin, work, timeout, provider=provider, stop=stop):
            chunks.append(chunk)
            if on_text:
                on_text(chunk)
    except LlmError:
        raise
    except Exception as exc:
        raise LlmError(f"The AI call failed: {exc}") from exc
    answer = "".join(chunks)
    if not answer.strip():
        raise LlmError("The AI gave no answer")
    return answer


def _claude_delta(event: dict) -> str | None:
    """Extracts text delta from a stream-json event or raises LlmError on error events."""
    if not isinstance(event, dict):
        return None

    if event.get("type") == "result" and event.get("is_error"):
        err = event.get("result") or event.get("error") or "Unknown error"
        raise LlmError(f"claude: {err}")

    if event.get("type") == "stream_event":
        inner = event.get("event")
        delta = inner.get("delta") if isinstance(inner, dict) else None
        if not delta and isinstance(event.get("delta"), dict):
            delta = event.get("delta")
        if isinstance(delta, dict) and delta.get("type") == "text_delta":
            return delta.get("text")

    return None


def _agy_delta(event: dict) -> str | None:
    """Extracts text delta from an agy stream-json event or raises LlmError on error results."""
    if not isinstance(event, dict):
        return None

    evt_type = event.get("event")

    if evt_type == "result":
        res = event.get("result")
        if isinstance(res, dict):
            status = res.get("status")
            if status != "SUCCESS":
                err = res.get("error") or status or "Unknown error"
                raise LlmError(f"gemini: {err}")
        return None

    if evt_type == "step_update":
        step = event.get("step_update")
        if isinstance(step, dict) and step.get("step_type") == "agent_response":
            delta = step.get("text_delta")
            if isinstance(delta, str):
                return delta

    return None


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Kills the process and any child processes."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def run(
    cmd: list[str],
    stdin_payload: str | None,
    work: Path,
    timeout: float,
    provider: str = "claude",
    stop: threading.Event | None = None,
) -> Iterator[str]:
    """Runs a CLI command (Claude or Gemini) and yields text chunks as they arrive.
    Handles process lifecycle, timeouts (raises LlmError), stop events (raises LlmStopped),
    and error exit codes (raises LlmError)."""
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("ANTHROPIC_AUTH_TOKEN", None)

    stdin_mode = subprocess.PIPE if stdin_payload is not None else subprocess.DEVNULL
    delta_fn = _claude_delta if provider == "claude" else _agy_delta
    cli_name = provider
    display_name = "Claude" if provider == "claude" else "Gemini"

    popen_kwargs: dict[str, Any] = {
        "cwd": work,
        "env": env,
        "stdin": stdin_mode,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)

    timed_out = False

    def on_timeout():
        nonlocal timed_out
        timed_out = True
        _kill_process_tree(proc)

    timer = threading.Timer(timeout, on_timeout)
    timer.start()

    stopped = False
    if stop is not None:
        def watch_stop():
            nonlocal stopped
            while proc.poll() is None:
                if stop.wait(0.5):
                    stopped = True
                    _kill_process_tree(proc)
                    return

        threading.Thread(target=watch_stop, daemon=True).start()

    feeder = None
    if stdin_payload is not None:
        def feed_stdin():
            try:
                if proc.stdin:
                    proc.stdin.write(stdin_payload.encode("utf-8"))
                    proc.stdin.flush()
            except OSError:
                pass
            finally:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                except OSError:
                    pass

        feeder = threading.Thread(target=feed_stdin, daemon=True)
        feeder.start()

    last_noise = ""
    try:
        if proc.stdout:
            for raw_line in iter(proc.stdout.readline, b""):
                line_str = raw_line.decode("utf-8", errors="replace").strip()
                if not line_str:
                    continue
                try:
                    event = json.loads(line_str)
                except json.JSONDecodeError:
                    last_noise = line_str or last_noise
                    continue

                if isinstance(event, dict):
                    chunk = delta_fn(event)
                    if chunk:
                        yield chunk

        proc.wait()
    finally:
        timer.cancel()
        if feeder is not None:
            feeder.join(timeout=2.0)
        _kill_process_tree(proc)

    if stopped:
        raise LlmStopped(f"{display_name} stopped")

    if timed_out:
        raise LlmError(f"{display_name} CLI timed out after {timeout}s")

    if proc.returncode != 0:
        noise = f": {last_noise[-300:]}" if last_noise else ""
        raise LlmError(f"{cli_name} exited with code {proc.returncode}{noise}")
