"""Tileable surface textures for material kinds.

``make_maps`` builds, for a textured kind, a colour map and a height map that repeat
seamlessly in both directions, so they can be laid over a surface many times without
a visible seam. Everything is periodic by construction: noise is FFT-filtered white
noise, cells and dots sit on lattices that wrap around, and patterns such as bricks,
slabs and weave use whole numbers of periods per tile.

Pure numpy; Pillow is imported only to save PNG files. The result depends on ``seed``
only, so the same request always gives the same maps.
"""
from __future__ import annotations

import os

import numpy as np

TEXTURED_KINDS: tuple[str, ...] = (
    'wood', 'brushed_metal', 'metal', 'stone', 'concrete', 'marble', 'brick', 'paving',
    'grass', 'ground', 'foliage', 'fabric', 'leather',
)

_MIN_SIZE = 64


# --------------------------------------------------------------------------- helpers

def _base_color(color) -> np.ndarray:
    """'#rrggbb' or an (r, g, b) sequence of floats in 0..1 to a float triple in 0..1."""
    if isinstance(color, str):
        digits = color.strip().lstrip('#')
        if len(digits) != 6 or any(ch not in '0123456789abcdefABCDEF' for ch in digits):
            raise ValueError(f'colour must be #rrggbb, got {color!r}')
        return np.array([int(digits[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)
    arr = np.asarray(color, dtype=np.float64).reshape(-1)
    if arr.size < 3 or not np.all(np.isfinite(arr[:3])):
        raise ValueError('colour needs three finite components')
    return np.clip(arr[:3], 0.0, 1.0)


def _uv(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centre coordinates in tile units: u along x, v along y."""
    axis = (np.arange(size) + 0.5) / size
    return np.meshgrid(axis, axis)


def _noise(rng, size: int, lo: float, hi: float, falloff: float = 1.5,
           stretch: tuple[float, float] = (1.0, 1.0), angle: float = 0.0) -> np.ndarray:
    """Periodic gaussian noise with zero mean and unit standard deviation.

    The amplitude spectrum is flat between ``lo`` and ``hi`` cycles per tile, falls off
    as f**-``falloff`` above ``hi`` and as f**2 below ``lo``. ``stretch=(sx, sy)``
    lengthens the features along x / y; ``angle`` (radians) turns that frame first.
    """
    spec = np.fft.rfft2(rng.standard_normal((size, size)))
    fx = (np.fft.rfftfreq(size) * size)[None, :]
    fy = (np.fft.fftfreq(size) * size)[:, None]
    if angle:
        c, s = np.cos(angle), np.sin(angle)
        fx, fy = fx * c + fy * s, fy * c - fx * s
    f = np.sqrt((fx * stretch[0]) ** 2 + (fy * stretch[1]) ** 2)
    f[0, 0] = 1.0
    amp = (f / lo) ** 2 / (1.0 + (f / lo) ** 2) / (1.0 + (f / hi) ** 2) ** (falloff / 2.0)
    amp[0, 0] = 0.0
    out = np.fft.irfft2(spec * amp, s=(size, size))
    out -= out.mean()
    return out / (out.std() + 1e-12)


def _soft(n: np.ndarray) -> np.ndarray:
    """Unit-variance noise to a bounded value in -1..1."""
    return np.tanh(0.8 * n)


def _smooth(a: float, b: float, x: np.ndarray) -> np.ndarray:
    """Smoothstep from 0 at ``a`` to 1 at ``b`` (``a`` may be larger than ``b``)."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _level_distance(field: np.ndarray) -> np.ndarray:
    """Approximate distance in pixels to the zero level set of a smooth periodic field."""
    gy = (np.roll(field, -1, 0) - np.roll(field, 1, 0)) * 0.5
    gx = (np.roll(field, -1, 1) - np.roll(field, 1, 1)) * 0.5
    return np.abs(field) / (np.hypot(gx, gy) + 1e-9)


def _lines(field: np.ndarray, width: float) -> np.ndarray:
    """Thin lines (1 on the line, fading to 0 at ``width`` pixels) along the zero level set of ``field``."""
    return np.clip(1.0 - _level_distance(field) / width, 0.0, 1.0)


def _worley(rng, cells: int, u: np.ndarray, v: np.ndarray, jitter: float = 0.8):
    """Periodic cellular noise on a ``cells`` x ``cells`` jittered lattice.

    Returns (f1, f2, cid): distances in cell units to the nearest and second nearest
    feature point, and the wrapped index of the nearest cell.
    """
    base = np.arange(cells) + 0.5
    pts = (np.stack(np.meshgrid(base, base), axis=-1) + (rng.random((cells, cells, 2)) - 0.5) * jitter) / cells
    x = (np.mod(u, 1.0) + 0.5 / cells) * cells           # half a cell on: the tile edge runs mid-cell,
    y = (np.mod(v, 1.0) + 0.5 / cells) * cells           # not along a cell border where the cells crease
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    f1 = np.full(x.shape, 9.0)
    f2 = np.full(x.shape, 9.0)
    cid = np.zeros(x.shape, np.int64)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx = (ix + ox) % cells
            cy = (iy + oy) % cells
            px = pts[cy, cx, 0] * cells + (ix + ox - cx)
            py = pts[cy, cx, 1] * cells + (iy + oy - cy)
            d = np.hypot(px - x, py - y)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            cid = np.where(closer, cy * cells + cx, cid)
            f1 = np.where(closer, d, f1)
    return f1, f2, cid


def _dots(rng, cells: int, u: np.ndarray, v: np.ndarray, r_lo: float, r_hi: float,
          present: float, soft: float = 0.08, jitter: float = 0.85):
    """Round dots scattered over the tile: one candidate per cell of a ``cells`` lattice.

    Radii are in cell units; ``present`` is the share of cells that carry a dot.
    Returns (mask, tone, dome): soft disc mask 0..1, a random tone -1..1 per dot and a
    rounded profile that is 1 at the dot centre.
    """
    f1, _, cid = _worley(rng, cells, u, v, jitter)
    count = cells * cells
    radius = rng.uniform(r_lo, r_hi, count) * (rng.random(count) < present)
    tone = rng.uniform(-1.0, 1.0, count)
    r = radius[cid]
    mask = _smooth(soft, 0.0, f1 - r)
    dome = np.sqrt(np.clip(1.0 - (f1 / np.maximum(r, 1e-6)) ** 2, 0.0, 1.0)) * mask
    return mask, tone[cid], dome


def _bond(u: np.ndarray, v: np.ndarray, cols: int, rows: int, power: float = 6.0):
    """Running-bond layout: ``cols`` x ``rows`` blocks per tile, odd rows shifted half a block.

    Returns (distance to the block edge in pixels with rounded corners, row index, column index).
    """
    size = u.shape[0]
    width, height = size / cols, size / rows
    row = np.floor(v * rows).astype(np.int64)
    fv = v * rows - row
    cu = u * cols + (row % 2) * 0.5
    col = np.floor(cu).astype(np.int64) % cols
    fu = cu - np.floor(cu)
    dx = np.maximum(np.minimum(fu, 1.0 - fu) * width, 1e-3)
    dy = np.maximum(np.minimum(fv, 1.0 - fv) * height, 1e-3)
    return (dx ** -power + dy ** -power) ** (-1.0 / power), row, col


# --------------------------------------------------------------------------- kinds

def _wood(rng, size, base):
    v = _uv(size)[1]
    rings = 12
    # Irregular spacing: rings of uneven width, a whole number of them per tile.
    knots = np.concatenate([[0.0], np.cumsum(rng.uniform(0.7, 1.3, rings))])
    knots /= knots[-1]
    # The lines wander slowly along the grain, by a few percent of the tile height at most, and stay
    # parallel to x; neighbouring lines drift a little against each other.
    wave = _noise(rng, size, 0.3, 1.0, 3.0, stretch=(1.0, 2.5))
    drift = _noise(rng, size, 0.5, 2.0, 3.0)
    pos = np.mod(v + 0.008 * wave + 0.003 * drift, 1.0)
    idx = np.clip(np.searchsorted(knots, pos, side='right') - 1, 0, rings - 1)
    span = knots[idx + 1] - knots[idx]
    d = pos - knots[idx] - 0.5 * span                # distance from the line centre, in tile heights
    # Each growth line is a thin dark streak, 1/40 to 1/30 of the tile height wide, a few 1/27 to 1/24,
    # soft on one side and sharper on the other.
    width = rng.uniform(1 / 42, 1 / 30, rings)
    width = np.where(rng.random(rings) < 0.2, rng.uniform(1 / 27, 1 / 24, rings), width)
    depth = rng.uniform(0.6, 1.0, rings)
    hw = width[idx]
    band = _smooth(-hw, 0.5 * hw, d) * (1.0 - _smooth(0.5 * hw, hw, d))
    along = 0.8 + 0.2 * _soft(_noise(rng, size, 0.8, 3.0, 3.0, stretch=(8.0, 1.0)))     # lines thin out along the grain
    ring = 1.0 - 1.5 * band * depth[idx] * along                                          # +1 early wood .. dark line
    fibre = _soft(_noise(rng, size, 12.0, size / 3.0, 0.5, stretch=(80.0, 1.0)))
    streak = _soft(_noise(rng, size, 6.0, 60.0, 1.0, stretch=(60.0, 1.0)))
    low = _soft(_noise(rng, size, 0.8, 3.0, 2.0, stretch=(4.0, 1.0)))
    pores = _smooth(1.4, 2.3, _noise(rng, size, 30.0, size / 2.4, 0.0, stretch=(9.0, 1.0)))
    g = np.clip(0.80 * ring + 0.25 * fibre + 0.12 * streak + 0.05 * low - 0.18 * pores, -1.0, 1.0)
    col = base * (1.0 + 0.26 * g[..., None] * np.array([1.06, 1.0, 0.84]))
    hgt = 0.5 * ring + 0.4 * fibre + 0.15 * streak - 0.3 * pores
    return col, hgt, 26.0


def _brushed_metal(rng, size, base):
    fine = _noise(rng, size, 24.0, size / 2.2, 0.6, stretch=(48.0, 1.0))
    broad = _noise(rng, size, 4.0, 40.0, 1.5, stretch=(30.0, 1.0))
    g = _soft(0.7 * fine + 0.3 * broad)
    return base * (1.0 + 0.06 * g[..., None]), g, 7.0


def _metal(rng, size, base):
    g = _soft(_noise(rng, size, 3.0, 30.0, 1.4))
    return base * (1.0 + 0.04 * g[..., None]), 0.5 * g, 3.0


def _stone(rng, size, base):
    px = size / 512.0
    u, v = _uv(size)
    lo = _soft(_noise(rng, size, 1.5, 6.0, 1.6))
    mid = _soft(_noise(rng, size, 6.0, 40.0, 1.2))
    hi = _soft(_noise(rng, size, 40.0, size / 3.0, 0.5))
    mott = np.clip(0.6 * lo + 0.5 * mid, -1.0, 1.0)
    speck, speck_tone, _ = _dots(rng, 40, u, v, 0.10, 0.24, 0.55)
    field = _noise(rng, size, 1.2, 3.5, 1.5) + 0.10 * _noise(rng, size, 10.0, 60.0, 1.5)
    mask = _smooth(0.3, 0.9, _noise(rng, size, 1.0, 2.5, 1.5))
    crack = _lines(field, 1.25 * px) * mask
    g = np.clip(0.55 * mott + 0.16 * hi + 0.42 * speck * speck_tone - 1.0 * crack, -1.0, 1.0)
    col = base * (1.0 + 0.20 * g[..., None] * np.array([1.05, 1.0, 0.92]))
    hgt = 0.6 * mott + 0.2 * hi + 0.3 * speck * speck_tone - 1.0 * crack
    return col, hgt, 30.0


def _concrete(rng, size, base):
    px = size / 512.0
    u, v = _uv(size)
    grain = _soft(_noise(rng, size, size / 14.0, size / 2.3, 0.2))
    mid = _soft(_noise(rng, size, 4.0, 28.0, 1.2))
    stain = _smooth(0.1, 1.0, _noise(rng, size, 0.8, 2.6, 2.5))
    pit, _, _ = _dots(rng, 46, u, v, 0.09, 0.20, 0.40)
    g = np.clip(0.45 * grain + 0.25 * mid - 0.40 * stain - 0.55 * pit, -1.0, 1.0)
    col = base * (1.0 + 0.105 * g[..., None])
    hgt = 0.5 * grain + 0.2 * mid - 1.0 * pit
    return col, hgt, 20.0


def _marble(rng, size, base):
    # Veins follow the zero lines of noise stretched along a slanted direction: long, roughly
    # parallel bands that fade in and out, with a second, finer set crossing them.
    slant = 0.5
    n = _noise(rng, size, 0.7, 2.4, 3.0, stretch=(6.0, 1.0), angle=slant) + 0.05 * _noise(rng, size, 2.5, 9.0, 2.5)
    s = np.abs(n)
    fade = _smooth(-0.5, 0.8, _noise(rng, size, 0.8, 2.5, 2.5))
    vein = (0.65 * np.exp(-(s / 0.30) ** 2) + 0.35 * np.exp(-(s / 0.07) ** 2)) * (0.3 + 0.7 * fade)
    n2 = _noise(rng, size, 1.0, 3.0, 3.0, stretch=(6.0, 1.0), angle=slant - 1.1)
    vein2 = np.exp(-(np.abs(n2) / 0.07) ** 2) * _smooth(0.1, 1.0, _noise(rng, size, 0.8, 2.5, 2.5))
    cloud = _soft(_noise(rng, size, 1.5, 9.0, 1.5))
    pale = min(0.5, 0.06 / max(1.0 - float(base.max()), 1e-3))      # paler veins: a little on light marble, strong on dark
    dark = 0.20 * vein + 0.035 * cloud
    col = base * (1.0 - dark[..., None] * np.array([1.05, 1.0, 0.95])) + pale * vein2[..., None] * (1.0 - base)
    hgt = -0.7 * vein + 0.5 * vein2 + 0.2 * cloud
    return col, hgt, 3.0


def _brick(rng, size, base):
    px = size / 512.0
    u, v = _uv(size)
    cols, rows = 2, 6
    d, row, col_idx = _bond(u, v, cols, rows, power=6.0)
    d = d + 0.6 * px * _noise(rng, size, 6.0, 30.0, 1.3)
    joint = 3.4 * px
    face = _smooth(joint - 0.8 * px, joint + 1.6 * px, d)
    tone = rng.uniform(-1.0, 1.0, (rows, cols))[row, col_idx]
    warm = rng.uniform(-1.0, 1.0, (rows, cols))[row, col_idx]
    mott = _soft(_noise(rng, size, 4.0, 40.0, 1.4))
    grain = _soft(_noise(rng, size, size / 10.0, size / 2.2, 0.2))
    spot, spot_tone, _ = _dots(rng, 34, u, v, 0.10, 0.22, 0.22)
    rim = 1.0 - _smooth(joint, joint + 9.0 * px, d)
    g = np.clip(0.12 * tone + 0.07 * mott + 0.035 * grain - 0.07 * spot * (0.5 + 0.5 * spot_tone) - 0.05 * rim, -1.0, 1.0)
    brick_col = base * (1.0 + g[..., None]) * (1.0 + 0.035 * warm[..., None] * np.array([1.0, 0.0, -1.0]))
    mortar_col = np.array([0.74, 0.72, 0.69]) * (1.0 + 0.025 * grain + 0.04 * mott)[..., None]
    col = brick_col * face[..., None] + mortar_col * (1.0 - face[..., None])
    hgt = face * (0.75 + 0.10 * tone + 0.10 * mott + 0.05 * grain - 0.05 * spot) + (1.0 - face) * 0.06 * grain
    return col, hgt, 36.0


def _paving(rng, size, base):
    px = size / 512.0
    u, v = _uv(size)
    cols, rows = 2, 2
    d, row, col_idx = _bond(u, v, cols, rows, power=8.0)
    d = d + 0.4 * px * _noise(rng, size, 4.0, 20.0, 1.3)
    joint = 2.0 * px
    face = _smooth(joint - 0.7 * px, joint + 1.2 * px, d)
    tone = rng.uniform(-1.0, 1.0, (rows, cols))[row, col_idx]
    warm = rng.uniform(-1.0, 1.0, (rows, cols))[row, col_idx]
    mott = _soft(_noise(rng, size, 3.0, 30.0, 1.3))
    grain = _soft(_noise(rng, size, size / 10.0, size / 2.3, 0.2))
    rim = 1.0 - _smooth(joint, joint + 7.0 * px, d)
    g = np.clip(0.08 * tone + 0.06 * mott + 0.035 * grain - 0.05 * rim, -1.0, 1.0)
    slab_col = base * (1.0 + g[..., None]) * (1.0 + 0.02 * warm[..., None] * np.array([1.0, 0.0, -1.0]))
    joint_col = (0.35 * base + 0.65 * np.array([0.10, 0.095, 0.09])) * (1.0 + 0.08 * grain)[..., None]
    col = slab_col * face[..., None] + joint_col * (1.0 - face[..., None])
    hgt = face * (0.8 + 0.07 * tone + 0.08 * mott + 0.05 * grain) + (1.0 - face) * 0.04 * grain
    return col, hgt, 34.0


def _grass(rng, size, base):
    px = size / 512.0
    count = 10000
    steps = 16
    x0 = rng.random(count) * size
    y0 = rng.random(count) * size
    lean = _noise(rng, size, 1.0, 4.0, 1.5)             # blades in a patch lean the same way
    ang = 0.5 * np.pi + 1.3 * lean[y0.astype(np.int64), x0.astype(np.int64)] + rng.normal(0.0, 0.55, count)
    bend = rng.normal(0.0, 0.5, count)
    bend = np.where(np.abs(bend) < 1e-3, 1e-3, bend)
    length = rng.uniform(14.0, 32.0, count) * px
    lift = rng.uniform(0.30, 1.0, count)
    tone_id = np.floor(rng.random(count) * 4095.0).astype(np.int64)
    w0 = 1.5 * px
    radius = max(1, int(np.ceil(1.7 * w0)))
    offs = np.arange(-radius, radius + 1)
    ox, oy = np.meshgrid(offs, offs)
    ox = ox.reshape(1, -1)
    oy = oy.reshape(1, -1)
    # One integer per pixel packs the blade height (high bits) and the blade tone (low bits),
    # so a single running maximum leaves the topmost blade's height and tone behind.
    buf = np.zeros(size * size, dtype=np.int64)
    for k in range(steps):
        t = (k + 0.5) / steps
        a = ang + bend * t
        x = x0 + length * (np.sin(a) - np.sin(ang)) / bend
        y = y0 - length * (np.cos(a) - np.cos(ang)) / bend
        ix = np.floor(x).astype(np.int64)[:, None]
        iy = np.floor(y).astype(np.int64)[:, None]
        d2 = (ix + ox - x[:, None]) ** 2 + (iy + oy - y[:, None]) ** 2
        val = lift[:, None] * (0.30 + 0.70 * t) - 0.5 * d2 / (w0 * (1.0 - 0.8 * t)) ** 2
        key = np.floor(np.maximum(val, 0.0) * 1023.0).astype(np.int64) * 4096 + tone_id[:, None]
        idx = ((iy + oy) % size) * size + (ix + ox) % size
        np.maximum.at(buf, idx.reshape(-1), key.reshape(-1))
    height = (buf // 4096).reshape(size, size) / 1023.0
    tone = (buf % 4096).reshape(size, size) / 4095.0
    cover = _smooth(0.02, 0.22, height)
    val = 0.72 + 0.50 * height + 0.16 * (tone - 0.5)
    yellow = np.clip(0.5 * (tone - 0.45) + 0.5 * (height - 0.5), -0.5, 0.6)
    blade_col = base * val[..., None] * (1.0 + yellow[..., None] * np.array([0.55, 0.10, -0.9]))
    under = _soft(_noise(rng, size, 8.0, 60.0, 1.0))
    under_col = base * (0.52 + 0.08 * under)[..., None]
    col = under_col * (1.0 - cover[..., None]) + blade_col * cover[..., None]
    patch = _soft(_noise(rng, size, 1.5, 5.0, 1.5))
    col = col * (1.0 + 0.06 * patch)[..., None]
    return col, height + 0.04 * under, 40.0


def _ground(rng, size, base):
    px = size / 512.0
    u, v = _uv(size)
    fbm = _soft(_noise(rng, size, 2.0, size / 5.0, 1.1))
    fine = _soft(_noise(rng, size, size / 12.0, size / 2.3, 0.3))
    soil = np.clip(0.62 * fbm + 0.25 * fine, -1.0, 1.0)
    wu = u + 0.006 * _noise(rng, size, 6.0, 30.0, 1.2)
    wv = v + 0.006 * _noise(rng, size, 6.0, 30.0, 1.2)
    peb, peb_tone, peb_dome = _dots(rng, 13, wu, wv, 0.16, 0.40, 0.5, soft=0.04)
    grit, grit_tone, _ = _dots(rng, 40, u, v, 0.10, 0.22, 0.45)
    soil_col = base * (1.0 + 0.20 * soil)[..., None]
    grey = np.array([0.52, 0.50, 0.47])
    peb_col = (0.45 * base + 0.55 * grey) * ((1.0 + 0.14 * peb_tone) * (0.80 + 0.20 * peb_dome))[..., None]
    col = soil_col * (1.0 - peb[..., None]) + peb_col * peb[..., None]
    col = col * (1.0 + 0.07 * grit * grit_tone)[..., None]
    hgt = 0.45 * fbm + 0.2 * fine + 1.0 * peb_dome + 0.25 * grit
    return col, hgt, 30.0


def _foliage(rng, size, base):
    px = size / 512.0
    u, v = _uv(size)
    wu = u + 0.012 * _noise(rng, size, 3.0, 14.0, 1.3)
    wv = v + 0.012 * _noise(rng, size, 3.0, 14.0, 1.3)
    cells = 10
    f1, f2, cid = _worley(rng, cells, wu, wv, 0.75)
    edge = (f2 - f1) * size / cells
    gap = 1.0 - _smooth(0.5 * px, 6.0 * px, edge)
    dome = np.clip(1.0 - f1 / 0.75, 0.0, 1.0)
    tone = rng.uniform(-1.0, 1.0, cells * cells)[cid]
    mid = _soft(_noise(rng, size, 3.0, 14.0, 1.4))
    fine = _soft(_noise(rng, size, 24.0, size / 3.0, 0.6))
    g = np.clip(0.42 * tone + 0.30 * (2.0 * dome - 1.0) + 0.22 * mid + 0.10 * fine - 0.85 * gap, -1.0, 1.0)
    col = base * (1.0 + 0.21 * g[..., None] * np.array([1.08, 1.0, 0.82]))
    hgt = 0.7 * dome + 0.3 * tone - 0.8 * gap + 0.1 * fine
    return col, hgt, 30.0


def _fabric(rng, size, base):
    u, v = _uv(size)
    n = 32                                             # threads per tile in each direction
    t = u * n + 0.25                                   # a quarter thread on: the tile edge runs mid-thread
    s = v * n + 0.25
    i = np.floor(t).astype(np.int64)
    j = np.floor(s).astype(np.int64)
    ft = t - i - 0.5
    fs = s - j - 0.5
    parity = np.where((i + j) % 2 == 0, 1.0, -1.0)     # +1: the vertical thread is on top in this cell
    pw = np.sqrt(np.clip(1.0 - (ft / 0.44) ** 2, 0.0, 1.0))   # cross-section of the vertical thread
    pf = np.sqrt(np.clip(1.0 - (fs / 0.44) ** 2, 0.0, 1.0))   # cross-section of the horizontal thread
    hw = pw * (0.55 + 0.45 * parity * np.cos(np.pi * fs))     # it rises over one crossing and dips under the next
    hf = pf * (0.55 - 0.45 * parity * np.cos(np.pi * ft))
    warp_top = hw >= hf
    height = np.maximum(hw, hf)
    tone = np.where(warp_top, -0.3 + 0.5 * rng.uniform(-1.0, 1.0, n)[i % n],
                    0.3 + 0.5 * rng.uniform(-1.0, 1.0, n)[j % n])
    along_v = _soft(_noise(rng, size, size / 10.0, size / 2.4, 0.3, stretch=(1.0, 14.0)))
    along_u = _soft(_noise(rng, size, size / 10.0, size / 2.4, 0.3, stretch=(14.0, 1.0)))
    fibre = np.where(warp_top, along_v, along_u)
    g = np.clip(0.85 * (2.0 * height - 1.0) + 0.30 * tone + 0.22 * fibre, -1.0, 1.0)
    col = base * (1.0 + 0.12 * g[..., None])
    return col, height + 0.05 * fibre, 26.0


def _leather(rng, size, base):
    px = size / 512.0
    u, v = _uv(size)
    wu = u + 0.004 * _noise(rng, size, 4.0, 20.0, 1.3)
    wv = v + 0.004 * _noise(rng, size, 4.0, 20.0, 1.3)
    cells = 26
    f1, f2, cid = _worley(rng, cells, wu, wv, 0.8)
    edge = (f2 - f1) * size / cells
    crease = 1.0 - _smooth(0.0, 2.4 * px, edge)
    dome = _smooth(0.0, 8.0 * px, edge)
    g1, g2, _ = _worley(rng, 64, u, v, 0.8)
    crease2 = (1.0 - _smooth(0.0, 1.3 * px, (g2 - g1) * size / 64.0)) * dome
    tone = rng.uniform(-1.0, 1.0, cells * cells)[cid]
    grain = _soft(_noise(rng, size, 40.0, size / 2.5, 0.5))
    g = np.clip(-0.85 * crease - 0.40 * crease2 + 0.16 * tone + 0.16 * grain + 0.14 * (2.0 * dome - 1.0), -1.0, 1.0)
    col = base * (1.0 + 0.11 * g[..., None])
    hgt = 0.55 * dome - 0.9 * crease - 0.45 * crease2 + 0.10 * grain + 0.08 * tone
    return col, hgt, 24.0


_BUILDERS = {
    'wood': _wood,
    'brushed_metal': _brushed_metal,
    'metal': _metal,
    'stone': _stone,
    'concrete': _concrete,
    'marble': _marble,
    'brick': _brick,
    'paving': _paving,
    'grass': _grass,
    'ground': _ground,
    'foliage': _foliage,
    'fabric': _fabric,
    'leather': _leather,
}


def _finish(col: np.ndarray, hgt: np.ndarray, base: np.ndarray, hstd: float):
    """Centre the colour on the base colour and the height on 128, then to uint8."""
    col = col - col.mean(axis=(0, 1)) + base
    for _ in range(3):
        col = np.clip(col, 0.0, 1.0)
        col = col + (base - col.mean(axis=(0, 1)))
    col = np.clip(col, 0.0, 1.0)
    h = hgt - hgt.mean()
    h = h / (h.std() + 1e-12)
    h = hstd * 3.0 * np.tanh(h / 3.0)                    # soft limit at +/- 3 standard deviations
    h = h - h.mean() + 128.0
    return np.rint(col * 255.0).astype(np.uint8), np.rint(np.clip(h, 0.0, 255.0)).astype(np.uint8)


# --------------------------------------------------------------------------- public API

def make_maps(kind: str, color, size: int = 512, seed: int = 1) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (color_map, height_map) for a material kind, or None when the kind has no pattern.

    color_map: uint8 array (size, size, 3), sRGB. height_map: uint8 array (size, size), 128 = the
    surface's mean level, brighter = raised. Both tile seamlessly in x and y.
    ``color`` is '#rrggbb' or an (r, g, b) sequence of floats in 0..1: it is the material's base
    colour and the texture's average colour stays on it. ``size`` is at least 64 pixels.
    """
    builder = _BUILDERS.get(str(kind).strip().lower())
    if builder is None:
        return None
    size = int(size)
    if size < _MIN_SIZE:
        raise ValueError(f'size must be at least {_MIN_SIZE} pixels, got {size}')
    base = _base_color(color)
    col, hgt, hstd = builder(np.random.default_rng(seed), size, base)
    return _finish(col, hgt, base, hstd)


def save_maps(kind: str, color, out_dir: str, name: str, size: int = 512, seed: int = 1) -> dict | None:
    """Write <out_dir>/<name>_color.png and <out_dir>/<name>_height.png (creating out_dir) and
    return {'color': <abs path>, 'height': <abs path>}; None when the kind has no pattern."""
    maps = make_maps(kind, color, size=size, seed=seed)
    if maps is None:
        return None
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    color_path = os.path.abspath(os.path.join(out_dir, f'{name}_color.png'))
    height_path = os.path.abspath(os.path.join(out_dir, f'{name}_height.png'))
    Image.fromarray(maps[0]).save(color_path)
    Image.fromarray(maps[1]).save(height_path)
    return {'color': color_path, 'height': height_path}
