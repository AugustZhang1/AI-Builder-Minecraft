"""The outside programs: stand-in scripts take the place of claude, agy, docker and OpenSCAD."""
import json
import os
import shutil
import sys
import threading
import time

import numpy as np
import pytest

from mcmcp import cli, config, scad
from mcmcp.errors import BuildError, LlmError, LlmStopped

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in programs are scripts with a #! line")


@pytest.fixture
def program(tmp_path, monkeypatch):
    """program(name, code) puts a Python script called name first on PATH."""
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")

    def make(name, code):
        path = folder / name
        path.write_text(f"#!{sys.executable}\nimport json, os, sys, time\n{code}")
        path.chmod(0o755)
        return path

    return make


CLAUDE = """
message = json.loads(sys.stdin.readline())["message"]["content"]
prompt = open(sys.argv[sys.argv.index("--system-prompt-file") + 1]).read()
say = lambda t: print(json.dumps({"type": "stream_event", "event": {"delta": {"type": "text_delta", "text": t}}}), flush=True)
"""


def ask(tmp_path, provider="claude", content=("the task",), **kwargs):
    return cli.ask(provider, "the rules", list(content), rules="Only text.", work_dir=tmp_path / "w", **kwargs)


def test_claude_gets_the_task_and_streams_the_answer(program, tmp_path):
    program("claude", CLAUDE + """
say(prompt + "|"); say(" ".join(m["type"] for m in message) + "|" + message[0]["text"])
say("|" + str("ANTHROPIC_API_KEY" in os.environ))
print("not json"); print(json.dumps({"type": "result", "is_error": False}))
""")
    os.environ["ANTHROPIC_API_KEY"] = "test"
    try:
        pieces = []
        picture = cli.Doc("a.png", "The picture", b"PNG", label="Look:")
        text = ask(tmp_path, content=("the task", picture), on_text=pieces.append)
    finally:
        del os.environ["ANTHROPIC_API_KEY"]
    assert text == "the rules|text text image|the task|False", "the subscription is used, not an API key"
    assert "".join(pieces) == text and len(pieces) == 3


@pytest.mark.parametrize("code, message", [
    ('print(json.dumps({"type": "result", "is_error": True, "result": "limit reached"}))', "limit reached"),
    ('print("boom"); sys.exit(3)', "code 3: boom"),
    ("pass", "no answer"),
])
def test_claude_errors(program, tmp_path, code, message):
    program("claude", CLAUDE + code)
    with pytest.raises(LlmError, match=message):
        ask(tmp_path)


def test_claude_can_be_stopped_and_times_out(program, tmp_path):
    program("claude", CLAUDE + 'say("x"); time.sleep(20)')
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    started = time.time()
    with pytest.raises(LlmStopped):
        ask(tmp_path, stop=stop)
    with pytest.raises(LlmError, match="timed out"):
        ask(tmp_path, timeout=0.3)
    assert time.time() - started < 5


def test_gemini_reads_the_task_from_files(program, tmp_path):
    program("agy", """
prompt = sys.argv[sys.argv.index("-p") + 1]
say = lambda **k: print(json.dumps({"event": "step_update", "step_update": k}), flush=True)
say(step_type="tool", text_delta="no"); say(step_type="agent_response", text_delta=prompt)
print(json.dumps({"event": "result", "result": {"status": "SUCCESS"}}))
""")
    text = ask(tmp_path, "gemini", ("the task", cli.Doc("code.txt", "The code", "é" * 9000)))
    folder = tmp_path / "w"
    assert str(folder / "instructions.md") in text and str(folder / "code.txt") in text and "the task" in text
    assert "Only text." in text and len(text) < 2000, "long texts are files: Windows limits the command line"
    assert (folder / "code.txt").read_text(encoding="utf-8") == "é" * 9000


def test_gemini_errors(program, tmp_path):
    program("agy", 'print(json.dumps({"event": "result", "result": {"status": "ERROR", "error": "quota"}}))')
    with pytest.raises(LlmError, match="quota"):
        ask(tmp_path, "gemini")


# ---- OpenSCAD ----

FAKE_DOCKER = """
log = open(os.path.join(os.path.dirname(__file__), "docker.log"), "a")
log.write(json.dumps(sys.argv[1:]) + "\\n"); log.close()
if sys.argv[1] == "run":
    if 'part="slow"' in sys.argv: time.sleep(20)
    if 'part="none"' in sys.argv: print("Current top level object is empty."); sys.exit(1)
    if 'part="bad"' in sys.argv: print("ERROR: Parser error: syntax error in line 3"); sys.exit(1)
    open(sys.argv[sys.argv.index("-o") + 1], "w").write(
        "solid x\\nfacet normal 0 0 1\\nouter loop\\nvertex 0 0 0\\nvertex 1 0 0\\nvertex 0 1.5e0 0\\nendloop\\nendfacet\\nendsolid")
"""


@pytest.fixture
def docker(program, monkeypatch):
    path = program("docker", FAKE_DOCKER)
    monkeypatch.setattr(config, "OPENSCAD_CMD", [
        "docker", "run", "--rm", "-v", "{cwd}:/w", "-w", "/w", "openscad/openscad:dev", "openscad"])
    return lambda: [json.loads(line) for line in path.with_name("docker.log").read_text().splitlines()]


def test_docker_gets_the_build_folder(docker, tmp_path):
    meshes = scad.render_parts("cube(1);", ["a", "none", "b"], tmp_path / "out")
    assert list(meshes) == ["a", "b"]
    assert np.allclose(meshes["a"], [[[0, 0, 0], [1, 0, 0], [0, 1.5, 0]]])
    call = docker()[0]
    assert call[:2] == ["run", "--name"] and "--rm" in call and f"{(tmp_path / 'out').resolve()}:/w" in call
    assert call.index("openscad/openscad:dev") < call.index("openscad") < call.index("-D")


def test_a_render_that_takes_too_long_stops_its_container(docker, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OPENSCAD_TIMEOUT", 0.5)
    with pytest.raises(BuildError, match="timed out"):
        scad.render_parts("cube(1);", ["slow"], tmp_path)
    run, kill = docker()
    assert kill == ["kill", run[2]]


def test_render_errors_tell_the_ai_what_is_wrong(docker, tmp_path):
    with pytest.raises(BuildError, match="part 'bad'.*\n.*line 3"):
        scad.render_parts("cube(1", ["bad"], tmp_path)
    for code in ('import("x.stl");', "include <a.scad>", 'surface(file = "x");', 'import/* */("x.stl");',
                 'import // x\n("x.stl");', "use <a.scad>", 'x = "/*"; import("x.stl"); // */',
                 'a = "\\\n"; import("x.stl"); b = "";', 'import\ufeff("x.stl");'):
        with pytest.raises(BuildError, match="forbidden"):
            scad.render_parts(code, ["a"], tmp_path)


@pytest.mark.skipif(not os.environ.get("MCMCP_OPENSCAD") and not shutil.which("openscad"), reason="needs OpenSCAD")
def test_the_real_openscad(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OPENSCAD_CMD", [os.environ.get("MCMCP_OPENSCAD") or "openscad"])
    code = 'part = "all";\nmodule a() { cube([2, 3, 4]); }\nmodule b() { }\nif (part == "a") a();\nif (part == "b") b();'
    meshes = scad.render_parts(code, ["a", "b"], tmp_path)
    assert list(meshes) == ["a"]
    assert meshes["a"].reshape(-1, 3).max(axis=0).tolist() == [2, 3, 4]
