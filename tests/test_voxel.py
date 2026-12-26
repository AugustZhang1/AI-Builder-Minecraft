import numpy as np
import pytest
import trimesh

from conftest import cuboid
from mcmcp import build, voxel


def blocks_of(*meshes: np.ndarray) -> tuple[np.ndarray, tuple]:
    grid, _, offset = build.voxelize({f"p{i}": m for i, m in enumerate(meshes)},
                                     {f"p{i}": f"minecraft:b{i}" for i in range(len(meshes))}, 1.0)
    return grid, tuple(int(v) for v in offset)


def test_a_box_on_whole_numbers_is_exact():
    grid, offset = blocks_of(cuboid(-3, 2, 0, 4, 5, 6))
    assert grid.shape == (7, 3, 6) and grid.all() and offset == (-3, 2, 0)


@pytest.mark.parametrize("size", [1, 2, 3, 5])
def test_a_box_between_the_blocks_keeps_its_size(size):
    """Centred on a block edge, both faces lie on block centres: neither vanishes nor grows by two."""
    far = 20
    grid, _ = blocks_of(cuboid(-far, 0, 0, far, 1, 1), cuboid(far - 0.5 - size, 0, 1, far - 0.5, 1, 4))
    assert (grid[:, 0, 2] > 0).sum() == size


@pytest.mark.parametrize("low", [0.0, 0.2, 0.25, 0.5, 0.6, 0.9])
@pytest.mark.parametrize("thick", [0.6, 0.8, 1.0])
def test_thin_walls_do_not_vanish(low, thick):
    grid, _ = blocks_of(cuboid(-5, -5, 0, 5, 5, 1), cuboid(-4, low, 1, 4, low + thick, 5))
    wall = grid[1:9, :, 1:5] > 0
    assert (wall.sum(axis=1) >= 1).all(), "a hole in the wall"
    assert wall.sum(axis=1).max() == 1


def test_thin_rods_do_not_vanish():
    rod = trimesh.creation.cylinder(radius=0.45, height=10, sections=16)
    rod.apply_translation([2.0, 3.0, 6.0])
    grid, _ = blocks_of(cuboid(-5, -5, 0, 5, 5, 1), np.asarray(rod.triangles))
    assert ((grid[:, :, 1:11] > 0).sum(axis=(0, 1)) >= 1).all()


def test_round_shapes_have_no_nubs_and_are_mirrored():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=6.5)
    grid, _ = blocks_of(np.asarray(ball.triangles) + [0, 0, 6.5])
    solid = grid > 0
    for axis in range(3):
        first = solid.take(0, axis=axis)
        assert first.sum() != 1, "a lone block on the side"
    assert (solid == solid[::-1]).all() and (solid == solid[:, ::-1]).all()


def test_a_round_tower_on_a_block_centre_has_no_lone_blocks():
    tower = trimesh.creation.cylinder(radius=5, height=6, sections=64)
    tower.apply_translation([0.5, 0.5, 3])
    grid, _ = blocks_of(np.asarray(tower.triangles))
    layer = grid[:, :, 2] > 0
    assert min(layer[0].sum(), layer[-1].sum(), layer[:, 0].sum(), layer[:, -1].sum()) > 1


def test_mirrored_parts_come_out_mirrored():
    """Their faces lie on block centres, where a plain test would round both the same way."""
    grid, _ = blocks_of(cuboid(-8, 0, 0, 8, 4, 1), cuboid(-6.5, 0, 1, -4.5, 4, 5), cuboid(4.5, 0, 1, 6.5, 4, 5))
    solid = grid > 0
    assert (solid == solid[::-1]).all() and solid[:, 0, 2].sum() == 4


def test_points_inside_match_the_winding_number():
    knot = trimesh.creation.torus(major_radius=5, minor_radius=2)
    rng = np.random.default_rng(0)
    lines = rng.uniform(-8, 8, (2, 80))  # few different x and y, as in a grid
    pts = np.stack([rng.choice(lines[0], 5000), rng.choice(lines[1], 5000), rng.uniform(-8, 8, 5000)], axis=1)
    rho = np.hypot(pts[:, 0], pts[:, 1])
    depth = np.hypot(rho - 5, pts[:, 2])
    sure = np.abs(depth - 2) > 0.1  # the mesh is not perfectly round
    assert (voxel.contains(np.asarray(knot.triangles), pts)[sure] == (depth < 2)[sure]).all()


def test_later_parts_win():
    grid, _ = blocks_of(cuboid(0, 0, 0, 3, 3, 3), cuboid(1, 1, 1, 2, 2, 2))
    assert grid[1, 1, 1] == 2 and (grid == 1).sum() == 26


def test_too_big_designs_are_scaled_to_fit():
    meshes, scale, _ = build.fit({"p": cuboid(0, 0, 0, 100, 10, 10)}, (50, 50, 50))
    assert scale == pytest.approx(0.5)
    grid, _, _ = build.voxelize(meshes, {"p": "minecraft:stone"}, scale)
    assert grid.shape == (50, 5, 5)
