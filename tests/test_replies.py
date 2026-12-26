import pytest

from conftest import answer
from mcmcp import replies
from mcmcp.errors import BadReply

CODE = 'part = "all";\nmodule walls() { cube(5); }\nif (part == "all" || part == "walls") walls();'


def test_a_clean_answer():
    r = replies.parse_design(answer('{"blocks": {"walls": "minecraft:stone"}, "details": [[1, 0, 2, "minecraft:lantern"]]}', CODE))
    assert r.blocks == {"walls": "minecraft:stone"} and r.scad == CODE
    assert r.details == [(1, 0, 2, 1, 0, 2, "minecraft:lantern")]


@pytest.mark.parametrize("data", [
    '{"blocks": {"walls": "stone",},}',
    '{"blocks": {"walls": "minecraft:stone"} // the walls\n}',
    '{/* two */ "blocks": {"walls": "minecraft:stone[axis=y]"}}',
    '{"blocks": {"walls": "minecraft:stone", "ghost": "minecraft:glass"}}',
])
def test_small_slips_are_repaired(data):
    assert replies.parse_design(answer(data, CODE)).blocks == {"walls": "minecraft:stone"}


def test_comment_marks_inside_strings_stay():
    assert replies.load_json('{"a": "http://x/*y*/", "b": [1, 2,],}') == {"a": "http://x/*y*/", "b": [1, 2]}


def test_the_last_design_counts_and_a_missing_last_fence_is_fine():
    raw = answer('{"blocks": {"walls": "minecraft:dirt"}}', "old walls") + answer('{"blocks": {"walls": "minecraft:stone"}}', CODE)
    r = replies.parse_design("Here you go:\n" + raw.rstrip().removesuffix("```"))
    assert r.blocks == {"walls": "minecraft:stone"} and r.scad == CODE


def test_banned_blocks_are_swapped():
    r = replies.parse_design(answer('{"blocks": {"walls": "minecraft:sand"}}', CODE))
    assert r.blocks["walls"] != "minecraft:sand"


@pytest.mark.parametrize("raw", [
    "Sorry, I can't.",
    answer('{"blocks": {"walls": ', CODE),
    answer('{"blocks": {"walls": 5}}', CODE),
    answer('{"blocks": {"Bad Name": "minecraft:stone"}}', CODE),
    '```json\n{"blocks": {"walls": "minecraft:stone"}}\n```',
    answer('{"blocks": {"other": "minecraft:stone"}}', CODE),
])
def test_unusable_answers_keep_the_text_for_the_repair(raw):
    with pytest.raises(BadReply) as error:
        replies.parse_design(raw)
    assert error.value.raw == raw


def test_details_drop_only_the_bad_entries():
    good = [0, 0, 0, "oak_stairs[facing=north, half=top]"]
    bad = [[0, 0, -1, "minecraft:lantern"], [0, 0, 0.5, "minecraft:lantern"], [0, 0, "minecraft:lantern"], "x",
           [0, 0, 0, 30, 30, 0, "minecraft:stone_slab"], [0, 0, 0, "minecraft:tnt"], [0, 0, 0, "minecraft:a b{}"],
           [True, 0, 0, "minecraft:lantern"]]
    assert replies.parse_details([good, *bad, [0.0, 1, 2, "minecraft:lantern"]]) == [
        (0, 0, 0, 0, 0, 0, "minecraft:oak_stairs[facing=north,half=top]"), (0, 1, 2, 0, 1, 2, "minecraft:lantern")]


def test_a_carpet_of_a_big_room_is_kept():
    assert replies.parse_details([[0, 0, 1, 15, 15, 1, "minecraft:red_carpet"]])


def test_mixes_drop_only_the_bad_ones():
    good = {"minecraft:stone": 6, "minecraft:andesite": 2.5}
    raw = {"minecraft:stone": good, "minecraft:dirt": {"minecraft:dirt": 10**400}, "minecraft:clay": {"minecraft:clay": -1},
           "minecraft:oak_planks": {"minecraft:sand": 1}, "bad": good, "minecraft:tuff": 3}
    assert replies.parse_mix(raw) == {"minecraft:stone": good}


def test_keep_and_pick():
    assert replies.keeps("KEEP") and not replies.keeps("I would keep the roof")
    assert replies.picked("PICK B") == 1 and replies.picked("pick: **A**") == 0
    assert replies.picked("```openscad\n// PICK A\n```") is None
