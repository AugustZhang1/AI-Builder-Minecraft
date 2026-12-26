import json
import os
import threading
import time

import pytest

from mcmcp import chat


@pytest.mark.parametrize("line, want", [
    ("[12:00:00] [Server thread/INFO]: <Steve> !design a house", ("Steve", "!design a house")),
    ("[12:00:00] [Server thread/INFO]: [Not Secure] <Steve> hi", ("Steve", "hi")),
    ("[26Dec2026 12:00:00.000] [Server thread/INFO] [net.minecraft/]: <Alex_1> !place", ("Alex_1", "!place")),
    ("[12:00:00] [Server thread/INFO]: Steve joined the game", None),
    ("[12:00:00] [Server thread/INFO]: [Rcon] <Steve> !design x", None),
    ("[12:00:00] [Server thread/INFO]: * Steve <Alex> !place", None),
])
def test_chat_lines(line, want):
    assert chat.parse_chat_line(line) == want


def test_design_command():
    assert chat.parse_command("!design a red house") == (True, "a red house", None)
    assert chat.parse_command("!DESIGN https://x.y/a.png  like this") == (True, "like this", "https://x.y/a.png")
    assert chat.parse_command("!designfix x")[0] is False


def test_pixelart_and_statue_commands():
    assert chat.parse_pixelart_command("!pixelart http://a/b.png 40") == (True, "http://a/b.png", 40)
    assert chat.parse_pixelart_command("!pixelart http://a/b.png big") == (True, None, None)
    assert chat.parse_statue_command("!statue knight 90")[:4] == (True, "knight", None, 90)
    assert chat.parse_statue_command("!statue knight 9000")[1] is None


def test_messages_fit_into_one_command(world):
    chat.send_message(world, "Steve", "é" * 2000)
    assert len(world.commands[0].encode()) < 1400
    json.loads(world.commands[0].split(" ", 2)[2])
    chat.send_message(world, "Steve", "half an emoji: \ud83d")
    assert "half an emoji" in world.said[-1]


@pytest.fixture
def tail(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "LOG_POLL_SECONDS", 0.01)
    log, lines = tmp_path / "latest.log", []
    log.write_bytes(b"old line\n")
    threading.Thread(target=lambda: [lines.append(x) for x in chat.tail_log(log)], daemon=True).start()
    time.sleep(0.1)

    def wait(count):
        end = time.time() + 5
        while len(lines) < count and time.time() < end:
            time.sleep(0.01)
        return [line.strip() for line in lines]

    return log, wait


def test_new_log_lines_arrive_whole(tail):
    log, wait = tail
    with log.open("ab") as f:
        f.write("caf".encode()), f.flush(), time.sleep(0.05)
        f.write("é one\ntwo\n".encode()), f.flush()
    assert wait(2) == ["café one", "two"]


@pytest.mark.skipif(os.name == "nt", reason="an open file can't be replaced on Windows")
def test_a_new_log_is_followed_and_nothing_is_lost(tail):
    log, wait = tail
    with log.open("ab") as f:
        f.write(b"last of the old\n")
    log.rename(log.with_name("old.log"))
    log.write_bytes(b"first of the new\n")
    assert wait(2) == ["last of the old", "first of the new"]


def test_narration_lines_are_told():
    told = []
    n = chat.Narrator(told.append)
    for piece in ("// > Lay", "ing the floor\nmodule x() {}\n// note\n", "// > The roof"):
        n.feed(piece)
    n.flush()
    assert told == ["Laying the floor", "The roof"]
