"""Fetching pictures and meshes, and pictures as PNG for the AI."""
from __future__ import annotations

import io
from pathlib import Path
import urllib.request

from PIL import Image, ImageOps

from . import config


def download_image(source: str, max_bytes: int = config.IMAGE_MAX_BYTES) -> bytes:
    """Downloads or reads an image into raw bytes (URL or local path)."""
    path = Path(source)
    if path.is_file():
        data = path.read_bytes()
        if len(data) > max_bytes:
            raise ValueError(f"Image exceeds maximum size ({len(data)} > {max_bytes})")
        return data

    req = urllib.request.Request(
        source,
        headers={"User-Agent": "mcmcp/1.0 (AI-Builder-Minecraft)"},
    )
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        data_arr = bytearray()
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            data_arr.extend(chunk)
            if len(data_arr) > max_bytes:
                raise ValueError(f"Image exceeds maximum size of {max_bytes} bytes")
        return bytes(data_arr)


def png_from_bytes(data: bytes) -> bytes:
    """Converts raw image bytes to PNG bytes: transparent pixels white, the longest side
    config.IMAGE_MAX_SIDE (smaller images enlarged, larger ones shrunk)."""
    with Image.open(io.BytesIO(data)) as img:
        rgba = ImageOps.exif_transpose(img).convert("RGBA")
        img = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img.alpha_composite(rgba)
        img = img.convert("RGB")
        longest = max(img.size)
        if longest < config.IMAGE_MAX_SIDE and longest > 0:
            scale = config.IMAGE_MAX_SIDE / longest
            new_size = (round(img.width * scale), round(img.height * scale))
            img = img.resize(new_size, Image.LANCZOS)
        else:
            img.thumbnail((config.IMAGE_MAX_SIDE, config.IMAGE_MAX_SIDE))
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()


def load_image_png(source: str) -> bytes:
    """Downloads or reads an image as PNG bytes: transparent pixels white, the longest side
    config.IMAGE_MAX_SIDE (smaller images enlarged, larger ones shrunk)."""
    return png_from_bytes(download_image(source))
