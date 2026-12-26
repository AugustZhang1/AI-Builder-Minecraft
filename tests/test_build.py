import numpy as np
import pytest

from conftest import cuboid
from mcmcp import build


def refill(boxes, shape):
    grid = np.zeros(shape, dtype=np.uint16)
    for x1, y1, z1, x2, y2, z2, v in boxes:
        part = grid[x1 : x2 + 1, y1 : y2 + 1, z1 : z2 + 1]
        assert not part.any(), "boxes overlap"
        part[:] = v
    return grid


@pytest.mark.parametrize("seed", range(20))
def test_boxes_rebuild_the_grid(seed):
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 4, rng.integers(1, 12, 3)).astype(np.uint8)
    grid = np.repeat(np.repeat(grid, 3, axis=0), 2, axis=2)
    boxes = build.boxes(grid, 20)
    assert (refill(boxes, grid.shape) == grid).all()
    assert all((b[3] - b[0] + 1) * (b[4] - b[1] + 1) * (b[5] - b[2] + 1) <= 20 for b in boxes)
    heights = [b[2] for b in build.boxes(grid, 10**6)]
    assert heights == sorted(heights), "bottom layer first"


def test_a_solid_box_is_one_fill():
    assert build.boxes(np.ones((9, 8, 7), dtype=np.uint8), 4096) == [(0, 0, 0, 8, 7, 6, 1)]


@pytest.mark.parametrize("yaw, facing", [(0, "south"), (90, "west"), (180, "north"), (-90, "east"), (-179, "north"), (44, "south")])
def test_facing(yaw, facing):
    assert build.facing_from_yaw(yaw) == facing


def test_the_front_faces_the_player():
    for facing, axis, sign in (("south", 2, 1), ("north", 2, -1), ("east", 0, 1), ("west", 0, -1)):
        near = build.to_world(5, 0, 0, 11, (100, 64, 100), facing, 3)
        assert (near[axis] - 100) * sign == 3 and near[2 - axis] == 100


def test_floating_blocks_are_dropped_but_not_a_second_big_piece():
    grid = np.zeros((20, 20, 20), dtype=np.uint8)
    grid[:8, :8, :8] = 1
    grid[12:, 12:, 12:] = 1
    grid[0, 19, 19] = 1
    left = build.drop_floaters(grid)
    assert left[0, 19, 19] == 0 and left.sum() == 2 * 8**3


def test_doors_get_both_halves_and_long_rows_are_cut_to_the_build():
    boxes = build.detail_boxes(
        [(2, 0, 1, "minecraft:oak_door[facing=north]"), (-9, -1, 3, 30, -1, 3, "minecraft:oak_slab"),
         (40, 0, 0, "minecraft:lantern")], (0, 0, 0), (10, 5, 6))
    assert boxes[0] == (2, 0, 1, 2, 0, 1, "minecraft:oak_door[facing=north,half=lower]")
    assert boxes[1] == (2, 0, 2, 2, 0, 2, "minecraft:oak_door[facing=north,half=upper]")
    assert boxes[2][:6] == (-1, -1, 3, 10, -1, 3) and len(boxes) == 3


def test_mix_keeps_the_shape_and_mostly_the_base_block():
    grid = np.ones((30, 30, 5), dtype=np.uint8)
    mixed, palette = build.apply_mix(grid, ["minecraft:air", "minecraft:stone_bricks"], {"minecraft:stone_bricks": {
        "minecraft:stone_bricks": 6, "minecraft:cracked_stone_bricks": 2, "minecraft:mossy_stone_bricks": 2}}, 7)
    names = np.array(palette)[mixed]
    assert (mixed > 0).all()
    share = (names[:, :, -1] == "minecraft:stone_bricks").mean()
    assert 0.5 < share < 0.85
    assert set(names[1:-1, 1:-1, 1:-1].ravel()) == {"minecraft:stone_bricks"}


def test_slopes_get_stairs():
    ramp = cuboid(0, 0, 0, 12, 12, 1)
    ramp[:, :, 2] = np.where(ramp[:, :, 2] > 0, 1 + ramp[:, :, 1], 0)  # rises toward +y
    meshes, blocks = {"roof": ramp}, {"roof": "minecraft:oak_planks"}
    grid, palette, offset = build.voxelize(meshes, blocks, 1.0)
    _, shaped = build.smooth(meshes, blocks, grid, palette, offset)
    kinds = {box[6].split(",half")[0] for box in shaped}
    assert any("oak_stairs[facing=north" in kind for kind in kinds)
    assert not any("facing=south" in kind for kind in kinds)
