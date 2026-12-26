"""Image -> flat block picture (no AI). Grid format matches build.voxelize: shape (W, 1, H),
0 = air, palette[0] == "minecraft:air", z = 0 is the bottom row of the picture.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

from . import blocks as blocklib, colours


class PixelArtError(Exception):
    pass


def _steps(arr: np.ndarray) -> list[np.ndarray]:
    """How much the brightness and opacity change from each row to the next, and from each column to the
    next. Not the colour itself: JPEG often stores that in cells of 2 pixels, also for a photo."""
    steps = [np.zeros(arr.shape[axis] - 1) for axis in (0, 1)]
    light = np.zeros(arr.shape[:2], dtype=np.float32)
    for channel, weight in enumerate((0.299, 0.587, 0.114)):
        light += arr[..., channel] * np.float32(weight)
    for plane in (light, arr[..., 3].astype(np.float32)):
        for axis in (0, 1):
            # A strip at a time: a photo from a phone would take a lot of memory.
            for strip in np.array_split(plane, max(1, plane.shape[1 - axis] // 256), axis=1 - axis):
                steps[axis] += np.abs(np.diff(strip, axis=axis)).sum(axis=1 - axis)
    return steps


def _steps_at_borders(steps: np.ndarray, k: int) -> bool:
    """Whether the picture changes at the borders of k-pixel cells and hardly inside them, as in an
    enlarged sprite; in a photo it changes everywhere."""
    borders = steps[k - 1 :: k]
    inside = (steps.sum() - borders.sum()) / max(1, len(steps) - len(borders))
    return inside == 0 or borders.mean() > 4 * inside


def _even(cells: np.ndarray) -> np.ndarray | None:
    """The colour of each cell (n, texels, 4) as (n, 4), or None if one is not even: at least 85% of its
    texels within 48 of its median colour (JPEG blurs the edges) and all or none of them see-through."""
    opaque = cells[..., 3] >= 128
    if not np.all(opaque.all(axis=1) | ~opaque.any(axis=1)):
        return None
    median = np.median(cells[..., :3], axis=1, keepdims=True)
    close = np.all(np.abs(cells[..., :3] - median) <= 48, axis=2)
    if not np.all(close.mean(axis=1) >= 0.85):
        return None
    return np.concatenate([median[:, 0], cells[:, 0, 3:]], axis=1).astype(np.uint8)


def native_image(image_bytes: bytes, max_side: int) -> Image.Image:
    """Open an image as RGBA. If it is an upscaled sprite, shrink it back to its original
    pixels; trim fully transparent borders; downscale (keeping aspect) if a side > max_side."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as raw_img:
            try:
                raw_img.seek(0)
            except (AttributeError, EOFError):
                pass
            img = ImageOps.exif_transpose(raw_img).convert("RGBA")
    except Exception as e:
        raise PixelArtError(f"Cannot open image: {e}") from e

    arr = np.array(img, dtype=np.uint8)
    if arr.size == 0 or not np.any(arr[:, :, 3] >= 128):
        raise PixelArtError("Image has no opaque pixel")

    h, w = arr.shape[:2]

    # Sprite detection on the untrimmed image: the largest cell size that divides it into even cells. The
    # sprite keeps at least 8 pixels on its shorter side, so flat-colour images are not collapsed.
    steps = _steps(arr)
    for k in range(min(64, h // 8, w // 8), 1, -1):
        if h % k or w % k or not all(_steps_at_borders(d, k) for d in steps):
            continue
        cells = arr.reshape(h // k, k, w // k, k, 4).transpose(0, 2, 1, 3, 4).reshape(-1, k * k, 4)
        sprite = _even(cells)
        if sprite is not None:
            arr = sprite.reshape(h // k, w // k, 4)
            break

    # Trim fully transparent border rows/columns (alpha < 128)
    opaque_mask = arr[:, :, 3] >= 128
    if not np.any(opaque_mask):
        raise PixelArtError("Image has no opaque pixel after sprite detection")

    rows = np.any(opaque_mask, axis=1)
    cols = np.any(opaque_mask, axis=0)
    rmin = int(np.argmax(rows))
    rmax = len(rows) - 1 - int(np.argmax(rows[::-1]))
    cmin = int(np.argmax(cols))
    cmax = len(cols) - 1 - int(np.argmax(cols[::-1]))
    arr = arr[rmin : rmax + 1, cmin : cmax + 1, :]

    img = Image.fromarray(arr)

    # Downscale if longest side > max_side keeping aspect
    cur_max = max(img.width, img.height)
    if cur_max > max_side:
        scale = max_side / cur_max
        new_w = max(1, round(img.width * scale))
        new_h = max(1, round(img.height * scale))
        img = img.resize((new_w, new_h), resample=Image.Resampling.BOX)

    final_arr = np.array(img, dtype=np.uint8)
    if not np.any(final_arr[:, :, 3] >= 128):
        raise PixelArtError("Image has no opaque pixel after downscaling")

    return img


def fit_size(img: Image.Image, width: int) -> tuple[int, int]:
    """(width, height) of the picture in blocks for a given width, keeping the aspect ratio."""
    width = max(1, width)
    height = max(1, round(width * img.height / img.width))
    return width, height


def image_to_grid(img: Image.Image, width: int) -> tuple[np.ndarray, list[str]]:
    """Resize to `width` blocks wide and map every opaque pixel to the closest block colour."""
    w, h = fit_size(img, width)
    if w == img.width:
        resized = img.convert("RGBA")
    elif w < img.width:
        resized = img.resize((w, h), resample=Image.Resampling.BOX).convert("RGBA")
    else:
        resized = img.resize((w, h), resample=Image.Resampling.NEAREST).convert("RGBA")

    arr = np.array(resized, dtype=np.uint8)
    alpha = arr[:, :, 3]
    opaque_mask = alpha >= 128

    if not np.any(opaque_mask):
        raise PixelArtError("Image has no opaque pixel")

    palette_blocks, palette_lab = blocklib.common_blocks()
    nearest_indices = colours.nearest_rgb(arr[opaque_mask, :3], palette_lab)

    unique_indices, inverse = np.unique(nearest_indices, return_inverse=True)
    used_palette = ["minecraft:air"] + [palette_blocks[i] for i in unique_indices]

    dtype = np.uint16 if len(used_palette) > 255 else np.uint8
    block_grid_2d = np.zeros((h, w), dtype=dtype)
    block_grid_2d[opaque_mask] = (inverse + 1).astype(dtype)

    grid = np.zeros((w, 1, h), dtype=dtype)
    # x is col, z is h - 1 - row
    grid[:, 0, :] = np.flipud(block_grid_2d).T

    return grid, used_palette


def preview_png(grid: np.ndarray, palette: list[str]) -> bytes:
    """A PNG of the block picture (W, 1, H), each block drawn as an 8x8 swatch."""
    swatches = np.array([[0, 0, 0, 0]] + [[*blocklib.block_color(b), 255] for b in palette[1:]], dtype=np.uint8)
    img = Image.fromarray(swatches[grid[:, 0, ::-1].T])
    buf = io.BytesIO()
    img.resize((img.width * 8, img.height * 8), Image.Resampling.NEAREST).save(buf, format="PNG")
    return buf.getvalue()
