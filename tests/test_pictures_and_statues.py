import gzip
import io
from itertools import permutations

import numpy as np
from PIL import Image
import pytest
from scipy import ndimage
import trimesh

from mcmcp import build, ghost, images, pixelart, preview, schem, statue_grid


def png(image: Image.Image, kind="PNG", **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, kind, **options)
    return buffer.getvalue()


@pytest.fixture
def sprite() -> Image.Image:
    return Image.fromarray(np.random.default_rng(5).integers(0, 256, (20, 16, 3), dtype=np.uint8))


@pytest.mark.parametrize("k", [2, 3, 8, 32])
def test_enlarged_sprites_go_back_to_their_pixels(sprite, k):
    big = sprite.resize((16 * k, 20 * k), Image.Resampling.NEAREST)
    small = pixelart.native_image(png(big), 512)
    assert small.size == (16, 20) and (np.array(small.convert("RGB")) == np.array(sprite)).all()


def test_jpeg_sprites_are_found_too(sprite):
    big = sprite.resize((16 * 40, 20 * 40), Image.Resampling.NEAREST)
    assert pixelart.native_image(png(big, "JPEG", quality=85), 512).size == (16, 20)


def test_a_smooth_photo_is_not_a_sprite():
    y, x = np.mgrid[0:480, 0:640]
    photo = np.stack([x * 255 // 640, y * 255 // 480, (x + y) * 255 // 1120], axis=2).astype(np.uint8)
    assert pixelart.native_image(png(Image.fromarray(photo)), 512).size == (512, 384)


def test_phone_photos_stand_upright():
    y, x = np.mgrid[0:300, 0:400]
    picture = Image.fromarray(np.stack([x * 255 // 400, y * 255 // 300, x // 4], axis=2).astype(np.uint8))
    exif = Image.Exif()
    exif[0x0112] = 6  # turned by 90 degrees
    data = png(picture, "JPEG", exif=exif)
    assert pixelart.native_image(data, 512).size == (300, 400)
    w, h = Image.open(io.BytesIO(images.png_from_bytes(data))).size
    assert w / h == pytest.approx(0.75, abs=0.01)


def test_pixels_become_blocks_the_right_way_up():
    picture = Image.new("RGB", (8, 8), "white")
    picture.putpixel((0, 0), (0, 0, 0))
    grid, palette = pixelart.image_to_grid(picture, 8)
    assert grid.shape == (8, 1, 8)
    dark = palette[grid[0, 0, 7]]
    assert dark != palette[grid[1, 0, 7]] and sum(pixelart.blocklib.block_color(dark)) < 120


# ---- Statues ----


def glb(path, *meshes) -> str:
    trimesh.Scene(list(meshes)).export(str(path))
    return str(path)


def coloured(mesh, colour):
    mesh.visual = trimesh.visual.ColorVisuals(mesh, face_colors=np.tile([*colour, 255], (len(mesh.faces), 1)))
    return mesh


def test_a_statue_has_the_asked_height_and_colours_and_is_repeatable(tmp_path):
    body = coloured(trimesh.creation.box(extents=(2, 6, 2)), (170, 40, 35))
    path = glb(tmp_path / "a.glb", body)
    grid, palette = statue_grid.glb_to_grid(path, (100, 100, 60))[:2]
    again = statue_grid.glb_to_grid(path, (100, 100, 60))[0]
    assert grid.shape[2] == 60 and (grid == again).all()
    names = np.array(palette)[grid[build.exposed(grid > 0)]]
    values, counts = np.unique(names, return_counts=True)
    r, g, b = statue_grid.blocklib.block_color(values[counts.argmax()])
    assert r > 1.8 * max(g, b)
    assert len(build.boxes(grid, 4096)) < 60, "the hidden inside is one kind of block"


def test_surface_samples_leave_no_gaps():
    rng = np.random.default_rng(0)
    tris = rng.uniform(0, 5, (120, 3, 3))
    tris[60:, 2] = tris[60:, 0] + rng.uniform(0, 1, (60, 1)) * (tris[60:, 1] - tris[60:, 0]) + rng.normal(0, 0.05, (60, 3))
    tris[110:] *= 0.01
    tri, bary, area = statue_grid.surface_samples(tris, 0.3)
    assert bary.min() >= 0 and np.allclose(bary.sum(axis=1), 1)
    exact = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) / 2
    assert np.allclose(np.bincount(tri, area, len(tris)), exact)
    points = np.einsum("ij,ijk->ik", bary, tris[tri])
    anywhere = rng.dirichlet([0.5, 0.5, 0.5], 500)  # corners included
    for i, corners in enumerate(tris):
        apart = np.linalg.norm((anywhere @ corners)[:, None] - points[tri == i], axis=2)
        assert apart.min(axis=1).max() < 0.3, i


def test_statues_are_solid_at_every_height(tmp_path):
    file = glb(tmp_path / "egg.glb", trimesh.creation.uv_sphere(1, count=(16, 24)).apply_scale((1, 2, 1)))
    for height in range(20, 111, 5):
        grid, _ = statue_grid.glb_to_grid(file, (200, 200, 200), height)
        assert grid[tuple(s // 2 for s in grid.shape)] and (grid == ndimage.binary_fill_holes(grid)).all(), height
        assert 0.47 < grid.astype(bool).mean() < 0.72, height  # an ellipsoid takes up 52% of its box


def test_a_figure_in_pieces_stays_whole_but_specks_go(tmp_path):
    parts = [trimesh.creation.box(extents=(2, 2, 2), transform=trimesh.transformations.translation_matrix((0, y, 0)))
             for y in (0, 2.01, 4.02)]
    speck = trimesh.creation.icosphere(radius=0.05)
    speck.apply_translation((30, 0, 0))
    grid = statue_grid.glb_to_grid(glb(tmp_path / "b.glb", *parts, speck), (200, 200, 60))[0]
    assert grid.shape[2] == 60 and grid.shape[0] < 25
    assert (grid > 0).any(axis=(0, 1)).all()


# ---- Holograms, pictures of builds, schematics ----


@pytest.mark.parametrize("seed", range(6))
def test_holograms_show_every_visible_block(seed):
    rng = np.random.default_rng(seed)
    grid = np.where(rng.random((9, 8, 10)) < 0.6, rng.integers(1, 4, (9, 8, 10)), 0).astype(np.uint8)
    k, boxes = ghost.ghost_boxes(grid, 10**6)
    shown = np.zeros_like(grid)
    for x1, y1, z1, x2, y2, z2, v in boxes:
        assert not shown[x1 : x2 + 1, y1 : y2 + 1, z1 : z2 + 1].any()
        shown[x1 : x2 + 1, y1 : y2 + 1, z1 : z2 + 1] = v
    seen = build.exposed(grid > 0)
    assert k == 1 and ((shown > 0) == (grid > 0)).all() and (shown[seen] == grid[seen]).all()


@pytest.mark.parametrize("seed", [2, 3, 11, 14])
def test_holograms_use_the_best_merge_order(seed):
    grid = np.random.default_rng(seed).integers(0, 2, (5, 5, 5), dtype=np.uint8)
    solid = np.zeros(grid.shape, dtype=bool)
    counts = [len(ghost._merged(grid, solid, order)) for order in permutations(range(3))]
    assert counts[0] > min(counts) and ghost.ghost_boxes(grid, min(counts))[0] == 1


def test_big_holograms_stay_under_the_limit():
    grid = np.random.default_rng(1).integers(0, 3, (40, 40, 40)).astype(np.uint8)
    k, boxes = ghost.ghost_boxes(grid, 300)
    assert k > 1 and 0 < len(boxes) <= 300
    assert max(b[3] for b in boxes) <= 39


def test_pictures_are_drawn():
    grid = np.zeros((6, 6, 6), dtype=np.uint8)
    grid[1:5, 1:5, :4] = 1
    picture = Image.open(io.BytesIO(preview.blocks_png(grid, ["minecraft:air", "minecraft:gold_block"])))
    colours = np.array(picture.convert("RGB")).reshape(-1, 3)
    assert ((colours[:, 0] > 150) & (colours[:, 2] < 110)).sum() > 100, "gold is to be seen"


def test_schematics_hold_the_blocks(tmp_path):
    grid = np.zeros((3, 4, 5), dtype=np.uint8)
    grid[1, 2, 3] = 1
    count = schem.write_schem(tmp_path / "x.schem", grid, ["minecraft:air", "minecraft:stone"],
                              [(0, 0, 0, 1, 0, 0, "minecraft:oak_stairs[facing=north,half=top]"),
                               (0, 1, 0, 0, 1, 0, "minecraft:lantern[hanging=true]")])
    data = gzip.decompress((tmp_path / "x.schem").read_bytes())
    assert count == 4 and b"minecraft:lantern[hanging=true]" in data
    assert b"minecraft:oak_stairs[facing=north,half=top]" in data and b"minecraft:stone" in data


@pytest.mark.parametrize("value", [0, 1, 127, 128, 300, 16383, 16384, 65535])
def test_varints(value):
    data, number = schem._varints(np.array([value, 5])), 0
    for i, byte in enumerate(data):
        number |= (byte & 127) << (7 * i)
        if byte < 128:
            break
    assert number == value and data[i + 1 :] == b"\x05"


@pytest.mark.parametrize("k", [2, 3, 8])
def test_sprites_with_flat_areas(k):
    face = np.full((32, 32, 3), 255, np.uint8)
    face[4:28, 4:28] = 250, 210, 60
    face[10:14, 9:12] = face[10:14, 20:23] = face[20:23, 9:23] = 20
    flag = np.repeat(np.array([[200, 40, 40], [255, 255, 255]] * 8, np.uint8), 24, axis=0).reshape(16, 24, 3)
    for small, kinds in ((face, ("PNG", "JPEG")), (flag, ("PNG",))):
        h, w = small.shape[:2]
        big = Image.fromarray(small).resize((w * k, h * k), Image.Resampling.NEAREST)
        for kind in kinds:
            assert pixelart.native_image(png(big, kind, quality=90), 512).size == (w, h), kind


def with_material(**options):
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    ball = trimesh.creation.icosphere(2)
    ball.visual = TextureVisuals(uv=np.zeros((len(ball.vertices), 2)), material=PBRMaterial(**options))
    return ball


BLUE = {"baseColorTexture": Image.new("RGBA", (8, 8), (0, 0, 255, 100))}


@pytest.mark.parametrize("options, block", [
    ({"metallicFactor": 0.5}, "white_concrete"),
    ({**BLUE, "alphaMode": "BLEND"}, "blue"),
    ({**BLUE, "alphaMode": "MASK", "alphaCutoff": 0.3}, "blue"),
    ({**BLUE, "alphaMode": "MASK"}, None),
    (BLUE, "blue"),
])
def test_statue_materials(tmp_path, options, block):
    file = glb(tmp_path / "ball.glb", with_material(**options))
    if block is None:
        with pytest.raises(build.BuildError, match="see-through"):
            statue_grid.glb_to_grid(file, (64, 64, 64), 20)
    else:
        _, palette = statue_grid.glb_to_grid(file, (64, 64, 64), 20)
        assert len(palette) == 2 and block in palette[1]


def test_eyes_are_looked_for_on_a_partly_uncoloured_statue():
    from mcmcp import statue_eyes

    red, plain = with_material(baseColorFactor=[200, 30, 30, 255]), with_material(metallicFactor=0.5)
    plain.apply_translation((3, 0, 0))
    picture, hit = statue_eyes._render([red, plain], -1, 4, -1, 1, 8)
    assert hit[8, 8] and hit[8, 32] and (picture[8, 32] == 255).all() and picture[8, 8, 0] > picture[8, 8, 1]


def test_vertex_colours_do_not_make_a_statue_see_through(tmp_path):
    ball = trimesh.creation.icosphere(2)
    ball.visual.vertex_colors = np.tile([200, 30, 30, 0], (len(ball.vertices), 1))
    _, palette = statue_grid.glb_to_grid(glb(tmp_path / "ball.glb", ball), (64, 64, 64), 20)
    assert len(palette) == 2 and "red" in palette[1]
