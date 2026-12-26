import numpy as np
import pytest

from mcmcp import blocks, build, colours


def test_ciede2000_matches_the_published_pairs():
    pairs = [  # Sharma, Wu, Dalal (2005), table 1
        ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
        ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
        ((50.0, 2.49, -0.001), (50.0, -2.49, 0.0009), 7.1792),
        ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
        ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
        ((22.7233, 20.0904, -46.694), (23.0331, 14.973, -42.5619), 2.0373),
        ((2.0776, 0.0795, -1.135), (0.9033, -0.0636, -0.5514), 0.9082),
    ]
    a, b, want = (np.array(column) for column in zip(*pairs))
    assert np.allclose(colours.ciede2000(a, b), want, atol=1e-4)


def test_nearest_is_the_best_of_the_whole_palette():
    rng = np.random.default_rng(1)
    lab = colours.rgb_to_lab(rng.integers(0, 256, (200, 3)))
    palette = colours.rgb_to_lab(rng.integers(0, 256, (150, 3)))
    found = colours.nearest(lab, palette)
    distance = colours.ciede2000(lab[:, None], palette[None])
    assert np.allclose(distance[np.arange(200), found], distance.min(axis=1))


def test_srgb_round_trip():
    rgb = np.arange(256)
    assert np.allclose(colours.linear_to_srgb(colours.srgb_to_linear(rgb)), rgb, atol=0.51)


@pytest.mark.parametrize("block, facing, want", [
    ("minecraft:oak_stairs[facing=north]", "north", "north"),
    ("minecraft:oak_stairs[facing=north]", "south", "south"),
    ("minecraft:oak_stairs[facing=east]", "south", "west"),
    ("minecraft:oak_stairs[facing=north]", "east", "east"),
    ("minecraft:oak_stairs[facing=west]", "west", "south"),
])
def test_facing_turns_with_the_player(block, facing, want):
    assert blocks.states(blocks.rotate_state(block, facing))["facing"] == want


def test_axis_and_sides_turn_with_the_player():
    assert blocks.states(blocks.rotate_state("minecraft:oak_log[axis=x]", "east"))["axis"] == "z"
    assert blocks.states(blocks.rotate_state("minecraft:oak_log[axis=y]", "east"))["axis"] == "y"
    fence = blocks.states(blocks.rotate_state("minecraft:oak_fence[north=true,east=false]", "east"))
    assert fence["east"] == "true" and fence["south"] == "false"


def test_blocks_turn_like_cells():
    """A stair that points at the next cell in the design still points at it in the world."""
    step = {"north": (0, 1), "east": (1, 0), "south": (0, -1), "west": (-1, 0)}
    world_step = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}
    for facing in blocks.CLOCKWISE:
        for direction, (dx, dy) in step.items():
            a = build.to_world(5, 5, 0, 11, (0, 0, 0), facing, 3)
            b = build.to_world(5 + dx, 5 + dy, 0, 11, (0, 0, 0), facing, 3)
            turned = blocks.states(blocks.rotate_state(f"minecraft:oak_stairs[facing={direction}]", facing))["facing"]
            assert (b[0] - a[0], b[2] - a[2]) == world_step[turned]


def test_banned_blocks_get_a_stand_in():
    for block in ("minecraft:sand", "minecraft:lava", "minecraft:tnt", "minecraft:red_concrete_powder"):
        assert blocks.is_banned(block)
        assert not blocks.is_banned(blocks.stand_in(block))
    assert blocks.stand_in("minecraft:red_concrete_powder") == "minecraft:red_concrete"
    assert not blocks.is_banned("minecraft:stone")


def test_nearest_common_keeps_the_colour():
    near = blocks.nearest_common("minecraft:red_wool")
    r, g, b = blocks.block_color(near)
    assert r > 2 * g and r > 2 * b
