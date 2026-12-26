"""Chat commands from start to end: a pretend world, a pretend AI, and boxes instead of OpenSCAD renders."""
import json
import re
import time

import numpy as np
import pytest

from conftest import GROUND, World, answer, cuboid
from mcmcp import build, cli, config, image_runs, pipeline, placing, saves, scad, state
from mcmcp.errors import BuildError, LlmStopped

HOUSE = answer(json.dumps({
    "blocks": {"walls": "minecraft:stone_bricks", "roof": "minecraft:oak_planks"},
    "details": [[2, -1, 1, "minecraft:wall_torch[facing=south]"], [4, 0, 1, "minecraft:oak_door[facing=north]"]],
}), "// > Raising the walls\nmodule walls() {}\n// > Putting on the roof\nmodule roof() {}")
MESHES = {"walls": cuboid(0, 0, 0, 9, 7, 5), "roof": cuboid(-1, -1, 5, 10, 8, 6), "gold": cuboid(0, 0, 0, 5, 5, 5)}
GOLD = answer('{"blocks": {"gold": "minecraft:gold_block"}}', "module gold() {}")


class Ai:
    """Answers design, review... calls from a list, and remembers what it was asked."""

    def __init__(self):
        self.answers, self.asked = [], []

    def ask(self, provider, instructions, content, *, on_text=None, stop=None, **_):
        self.asked.append((provider, instructions, content))
        reply = self.answers.pop(0)
        if reply == "wait for the stop":
            assert stop.wait(10)
            raise LlmStopped("Stopped")
        if isinstance(reply, Exception):
            raise reply
        if on_text:
            for i in range(0, len(reply), 50):
                on_text(reply[i : i + 50])
        return reply

    def text(self, i=-1) -> str:
        return "\n".join(c if isinstance(c, str) else str(c.data) for c in self.asked[i][2])


@pytest.fixture
def ai(monkeypatch):
    fake = Ai()
    monkeypatch.setattr(cli, "ask", fake.ask)

    def render(code, parts, folder):
        if "BROKEN" in code:
            raise BuildError("OpenSCAD failed on part 'walls': syntax error")
        return {part: MESHES[part] for part in parts}

    monkeypatch.setattr(scad, "render_parts", render)
    config.WORK_DIR.mkdir(parents=True, exist_ok=True)
    config.SETTINGS_FILE.write_text('{"animate": false, "review": false}')
    return fake


def expected(design, origin, facing) -> dict:
    """The world blocks a design should give."""
    grid, palette, dboxes = design
    want = {}
    for x, y, z in np.argwhere(grid > 0).tolist():
        want[build.to_world(x, y, z, grid.shape[0], origin, facing, config.GAP)] = palette[grid[x, y, z]]
    for x1, y1, z1, x2, y2, z2, block in dboxes:
        for x in range(x1, x2 + 1):
            for y in range(y1, y2 + 1):
                for z in range(z1, z2 + 1):
                    want[build.to_world(x, y, z, grid.shape[0], origin, facing, config.GAP)] = block
    return want


def same(world, want) -> bool:
    base = lambda b: b.split("[")[0]
    return {p: base(b) for p, b in world.blocks.items()} == {p: base(b) for p, b in want.items()}


@pytest.mark.parametrize("yaw, facing", [(0, "south"), (90, "west"), (180, "north"), (-90, "east")])
def test_design_and_place(world, ai, say, yaw, facing):
    world.yaw = yaw
    ai.answers = [HOUSE]
    said = say("!design a small house")
    assert "a small house" in ai.text(0) and ai.asked[0][0] == "claude"
    assert "[design] Raising the walls" in said and any("Preview: 11x9x6" in line for line in said), said
    assert world.entities and not world.blocks, "only a hologram so far"
    said = say("!place")
    assert re.search(r"Done: [\d,]+ blocks", said[-1]) and not world.entities and not world.loaded
    assert same(world, expected(state.LAST_DESIGNS["steve"], (0, GROUND + 1, 0), facing))
    torch = next(b for b in world.blocks.values() if "wall_torch" in b)
    assert torch == f"minecraft:wall_torch[facing={ {'south': 'north', 'north': 'south', 'east': 'west', 'west': 'east'}[facing]}]"


def test_an_unreadable_answer_and_a_broken_design_are_sent_back(world, ai, say):
    ai.answers = ["no design", HOUSE]
    assert any("Preview" in line for line in say("!design a house"))
    ai.answers = [HOUSE.replace("module walls", "BROKEN module walls"), HOUSE]
    assert any("Preview" in line for line in say("!design a house"))
    assert "syntax error" in ai.text() and "BROKEN" in ai.text()
    ai.answers = ["no design", "still none"]
    said = say("!design a house")
    assert "failed" in said[-1] and not ai.answers


def test_review_can_improve_the_design(world, ai, say):
    say("!designreview on")
    ai.answers = [HOUSE, "KEEP"]
    assert "[design] Review: kept the design." in say("!design a house")
    ai.answers = [HOUSE, GOLD]
    assert any("Preview: 5x5x5" in line for line in say("!design a house"))
    ai.answers = [HOUSE, "nonsense"]
    assert any("Preview: 11x9x6" in line for line in say("!design a house")), "a bad review keeps the design"


def test_fix(world, ai, say):
    assert "No design" in say("!designfix taller")[0]
    ai.answers = [HOUSE, GOLD]
    say("!design a house")
    world.pos = (500.5, float(GROUND + 1), 0.5)
    say("!designfix make it gold")
    assert "make it gold" in ai.text() and state.PREVIEWS["steve"].origin == (0, GROUND + 1, 0)
    assert state.LAST_DESIGNS["steve"][1] == ["minecraft:air", "minecraft:gold_block"]


def test_best_of_two(world, ai, say):
    say("!designbest on")
    ai.answers = [GOLD, GOLD, "PICK B"]
    assert "[design] Picked version B." in say("!design a cube")
    ai.answers = [GOLD, "nothing", "KEEP"]
    assert any("Version" in line and "failed" in line for line in say("!design a cube"))


def test_stop(world, ai, say):
    ai.answers = ["wait for the stop"]
    say("!design a house", wait=False)
    assert "already running" in say("!design another", wait=False)[-1]
    assert say("!designstop")[-1] == "[design] Stopped."
    ai.answers = [HOUSE]
    say("!design a house")
    say("!designstop")
    assert not world.entities and "Nothing is running" in say("!designstop")[-1]


def test_a_stop_right_after_the_command_counts(world, ai, say):
    ai.answers = ["wait for the stop"] * 20
    for _ in range(20):
        say("!design a house", wait=False)
        assert say("!designstop")[-1] == "[design] Stopped."


def test_move_and_blocked_ground(world, ai, say):
    ai.answers = [HOUSE]
    say("!design a house")
    world.blocks[30, GROUND + 3, 6] = "minecraft:stone"
    world.pos = (30.5, float(GROUND + 1), 0.5)
    say("!move")
    assert "blocked" in say("!place")[-1] and len(world.blocks) == 1
    assert "Not enough room" in say("!design x")[-1] and not ai.answers


def test_save_load_export(world, ai, say):
    ai.answers = [HOUSE]
    say("!design a house")
    design = state.LAST_DESIGNS["steve"]
    assert "Saved" in say("!save My_House")[0] and "overwrote" in say("!save my_house")[0]
    assert "Invalid" in say("!save ../x")[0] and "my_house" in say("!saves")[0]
    state.LAST_DESIGNS.clear()
    say("!load my_house")
    loaded = state.LAST_DESIGNS["steve"]
    assert (loaded[0] == design[0]).all() and list(loaded[1]) == design[1] and loaded[2] == design[2]
    assert "No saved design called" in say("!load other")[0]
    assert "Exported" in say("!export")[0] and list((config.WORK_DIR / "schematics").glob("*.schem"))


def test_interior(world, ai, say, monkeypatch):
    meshes = {"walls": np.concatenate([cuboid(0, 0, 0, 12, 12, 8), cuboid(1, 1, 1, 11, 11, 7)[:, ::-1]])}
    monkeypatch.setattr(scad, "render_parts", lambda *a: meshes)
    ai.answers = [answer('{"blocks": {"walls": "minecraft:stone"}}', "module walls() {}"),
                  '```json\n{"edits": [[5, 5, 1, "minecraft:crafting_table"]]}\n```']
    say("!design a room")
    say("!interior a workshop")
    assert "a workshop" in ai.text()
    grid, palette, dboxes = state.LAST_DESIGNS["steve"]
    stamped, names = build.stamp_details(grid, palette, dboxes)
    assert names[stamped[5, 5, 1]] == "minecraft:crafting_table"


def test_unknown_blocks_get_another_name_or_colour(world, ai, say):
    world.unknown = {"minecraft:chain", "minecraft:pale_oak_planks", "minecraft:new_lamp"}
    ai.answers = [answer(
        '{"blocks": {"gold": "minecraft:pale_oak_planks"}, "details": [[0, 0, 4, "minecraft:chain[axis=y]"], '
        '[1, 0, 4, "minecraft:new_lamp"]]}', "module gold() {}")]
    say("!design x")
    assert "Done" in say("!place")[-1]
    placed = set(world.blocks.values())
    assert "minecraft:iron_chain[axis=y]" in placed and len(world.blocks) == 125
    assert len(placed) == 2 and not placed & world.unknown


def test_builders_build_the_same_thing_and_leave_nothing(world, ai, say, monkeypatch):
    monkeypatch.setattr(state.STOP, "wait", lambda timeout=None: state.STOP.is_set())
    monkeypatch.setattr("mcmcp.animate.time.sleep", lambda s: None)
    say("!designanim on")
    ai.answers = [HOUSE]
    say("!design a house")
    assert "Done" in say("!place")[-1]
    assert any("scaffolding" in c for c in world.commands) and any("armor_stand" in c for c in world.commands)
    assert not world.entities
    assert same(world, expected(state.LAST_DESIGNS["steve"], (0, GROUND + 1, 0), "south"))


def test_only_ops_and_help(world, say):
    assert "Only ops" in say("!design a house", player="Alex")[0]
    assert len(say("!designhelp", player="Alex")) > 3
    assert say("hello") == [] and say("!designer x") == [] and say("!place here please") == []


@pytest.mark.parametrize("word, get", [("!designanim", "animate"), ("!designreview", "review"),
                                       ("!designbest", "best"), ("!statuecheck", "statue_check")])
def test_switches(world, say, word, get):
    say(f"{word} on")
    assert json.loads(config.SETTINGS_FILE.read_text())[get] is True
    say(f"{word} OFF")
    assert json.loads(config.SETTINGS_FILE.read_text())[get] is False and "off" in say(word)[0]
    assert "Usage" in say(f"{word} maybe")[0]


def test_pixelart(world, say, monkeypatch):
    import io

    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (12, 10, 3), dtype=np.uint8)).save(buffer, "PNG")
    monkeypatch.setattr(image_runs, "download_image", lambda source: buffer.getvalue())
    said = say("!pixelart http://x.y/a.png")
    assert "Done: 120 blocks" in said[-1] and len(world.blocks) == 120
    assert {z for _, _, z in world.blocks} == {config.GAP}, "one flat wall"


# ---- Placing ----


def test_the_pace(monkeypatch):
    monkeypatch.setattr(config, "BLOCKS_PER_SECOND", 1000)
    pacer, started = placing.Pacer(), time.perf_counter()
    for _ in range(30):
        pacer.wait(10)
    assert 0.2 < time.perf_counter() - started < 0.6
    assert placing.estimate_seconds([(0, 0, 0, 9, 9, 9, 1)]) == pytest.approx(1.0)


def test_unloaded_chunks_stop_the_build():
    class Unloaded(World):
        def _fill(self, body):
            return "That position is not loaded"

    filler = placing.Filler(Unloaded(), 5, (0, 0, 0), "south", "minecraft:overworld")
    with pytest.raises(placing.PlacementError, match="no longer loaded"):
        filler.fill((0, 0, 0, 1, 1, 1), "minecraft:stone", True)


def test_saved_designs_are_checked(tmp_path):
    config.WORK_DIR.mkdir(parents=True, exist_ok=True)
    grid = np.ones((2, 2, 2), dtype=np.uint8)
    saves.save("ok", (grid, ["minecraft:air", "minecraft:stone"], []))
    path = next(config.WORK_DIR.rglob("ok*"))
    path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        saves.load("ok")


def test_runs_in_the_same_second_get_their_own_folders():
    folders = {pipeline.new_folder("offline") for _ in range(5)}
    assert len(folders) == 5 and all(f.is_dir() for f in folders)
