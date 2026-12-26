"""Colour matching: sRGB -> CIELAB and the nearest colour by CIEDE2000, which follows what people see
much better than plain Lab distance (that turns blues purple and skin tones orange)."""
from __future__ import annotations

import numpy as np

_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_D65 = np.array([0.95047, 1.00000, 1.08883])
_DELTA = 6.0 / 29.0
SHORTLIST = 32  # candidates (by plain Lab distance) that get the exact CIEDE2000 comparison


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """sRGB values of 0-255 as linear light, 0-1."""
    v = np.asarray(rgb, dtype=np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear light, 0-1, as sRGB values of 0-255."""
    v = np.asarray(linear, dtype=np.float64)
    return 255.0 * np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 0.0031308) ** (1 / 2.4) - 0.055)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an sRGB array (..., 3) in [0, 255] to CIELAB (D65)."""
    t = srgb_to_linear(rgb) @ _SRGB_TO_XYZ.T / _D65
    f = np.where(t > _DELTA**3, np.cbrt(t), t / (3.0 * _DELTA**2) + 4.0 / 29.0)
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 colour difference of two CIELAB arrays (..., 3) that broadcast against each other."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, dtype=np.float64), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(lab2, dtype=np.float64), -1, 0)
    c_mean7 = ((np.hypot(a1, b1) + np.hypot(a2, b2)) / 2) ** 7
    G = 0.5 * (1 - np.sqrt(c_mean7 / (c_mean7 + 25.0**7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1, C2 = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    grey = C1 * C2 == 0
    dh = np.where(grey, 0.0, (h2 - h1 + 180) % 360 - 180)
    dL, dC = L2 - L1, C2 - C1
    dH = 2 * np.sqrt(C1 * C2) * np.sin(np.radians(dh / 2))
    L, C = (L1 + L2) / 2, (C1 + C2) / 2
    total, far = h1 + h2, np.abs(h1 - h2) > 180
    h = np.where(grey, total, np.where(far, (total + np.where(total < 360, 360, -360)) / 2, total / 2))
    T = (1 - 0.17 * np.cos(np.radians(h - 30)) + 0.24 * np.cos(np.radians(2 * h))
         + 0.32 * np.cos(np.radians(3 * h + 6)) - 0.20 * np.cos(np.radians(4 * h - 63)))
    L50 = (L - 50) ** 2
    SL, SC, SH = 1 + 0.015 * L50 / np.sqrt(20 + L50), 1 + 0.045 * C, 1 + 0.015 * C * T
    RT = -2 * np.sqrt(C**7 / (C**7 + 25.0**7)) * np.sin(np.radians(60 * np.exp(-(((h - 275) / 25) ** 2))))
    dL, dC, dH = dL / SL, dC / SC, dH / SH
    return np.sqrt(np.maximum(dL**2 + dC**2 + dH**2 + RT * dC * dH, 0.0))


def nearest(lab: np.ndarray, palette_lab: np.ndarray) -> np.ndarray:
    """Index of the closest palette colour (k, 3) for each colour (n, 3), both CIELAB."""
    lab = np.asarray(lab, dtype=np.float64)
    result = np.empty(len(lab), dtype=np.int64)
    for i in range(0, len(lab), 16384):
        chunk = lab[i : i + 16384, None, :]
        if len(palette_lab) > SHORTLIST:
            plain = ((chunk - palette_lab) ** 2).sum(axis=2)
            short = np.sort(np.argpartition(plain, SHORTLIST, axis=1)[:, :SHORTLIST], axis=1)
        else:
            short = np.broadcast_to(np.arange(len(palette_lab)), (len(chunk), len(palette_lab)))
        best = ciede2000(chunk, palette_lab[short]).argmin(axis=1)
        result[i : i + len(chunk)] = short[np.arange(len(chunk)), best]
    return result


def nearest_rgb(rgb: np.ndarray, palette_lab: np.ndarray) -> np.ndarray:
    """nearest() for sRGB colours (n, 3) of 0-255, each distinct colour matched once."""
    rgb = np.clip(np.rint(np.asarray(rgb, dtype=np.float64)), 0, 255).astype(np.int64).reshape(-1, 3)
    codes, inverse = np.unique(rgb @ [65536, 256, 1], return_inverse=True)
    distinct = np.stack([codes >> 16, (codes >> 8) & 255, codes & 255], axis=1)
    return nearest(rgb_to_lab(distinct), palette_lab)[inverse.ravel()]
