"""Frame finishing (后期) and contact sheets for rendered pictures.

Pure numpy plus Pillow; nothing else from spatial3d. ``grade`` finishes one
rendered frame with a soft bloom from its brightest parts, a gentle vignette,
monochrome film grain and a saturation trim. ``contact_sheet`` lays animation
frames out in a grid. The finishing pass is meant to be subtle: every stage is
skipped at its neutral value, so a neutral call returns the input untouched.
"""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = ['grade', 'contact_sheet']

# Rec. 709 luminance weights, applied to the display-encoded values.
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

BLOOM_THRESHOLD = 0.75        # luminance where the glow starts
BLOOM_LEVELS = 4              # blur scales, each twice as wide as the one before
BLOOM_SIGMA = 1.5             # Gaussian sigma on a level, in that level's pixels
BLOOM_WEIGHTS = (0.4, 0.3, 0.2, 0.1)
VIGNETTE_INNER = 0.40         # radius (1 = corner) inside which nothing changes
GRAIN_GAIN = 0.6              # noise RMS per unit of grain: 0.015 is about 2.3 of 255 levels
GRAIN_SHADOW = 0.55           # grain in blacks and whites relative to mid-tones

SHEET_GAP = 8
SHEET_LABEL_PAD = 4
SHEET_BACKGROUND = (24, 26, 30)
SHEET_LABEL = (226, 229, 234)
# Font files looked up by name through the platform's font lookup, so labels
# with non-Latin text render; Pillow's built-in font is the last resort.
FONT_NAMES = ('msyh.ttc', 'simhei.ttf', 'simsun.ttc', 'PingFang.ttc', 'STHeiti Medium.ttc',
              'NotoSansCJK-Regular.ttc', 'wqy-microhei.ttc', 'Arial Unicode.ttf')


def grade(src: str, dst: str, *, bloom: float = 0.2, vignette: float = 0.3, grain: float = 0.015,
          saturation: float = 1.0, seed: int = 0) -> dict:
    """Finish a rendered frame and save it as a PNG (RGB, 8-bit).

    bloom: 0..1, strength of a soft glow taken from the brightest parts (threshold around 0.75
           luminance, blurred with a large radius, added back with a screen blend so highlights
           never clip to flat white).
    vignette: 0..1, smooth darkening toward the corners; the centre of the frame is not touched.
    grain: 0..0.05, amount of monochrome film grain (luminance only, a little stronger in mid-tones).
    saturation: 1 leaves colour unchanged, above 1 is more vivid, 0 is greyscale.
    seed: makes the grain reproducible.
    Returns {'width': int, 'height': int, 'meanLuminanceBefore': float, 'meanLuminanceAfter': float,
             'clippedFraction': float}  (clipped = pixels at 0 or 255 in any channel).

    The stages run in the order saturation, bloom, vignette, grain. Each one is skipped at its
    neutral value (bloom 0, vignette 0, grain 0, saturation 1), so a neutral call writes the input
    pixels back unchanged. Amounts are clamped to the ranges above. Mean luminance is in 0..1.
    """
    bloom = float(np.clip(bloom, 0.0, 1.0))
    vignette = float(np.clip(vignette, 0.0, 1.0))
    grain = float(np.clip(grain, 0.0, 0.05))
    saturation = max(0.0, float(saturation))

    arr = np.asarray(_load_rgb(src))
    height, width = arr.shape[:2]
    x = arr.astype(np.float32) * (1.0 / 255.0)
    before = float((x @ LUMA).mean())

    if bloom == 0.0 and vignette == 0.0 and grain == 0.0 and saturation == 1.0:
        out = arr.copy()
        after = before
    else:
        if saturation != 1.0:
            x = _saturate(x, saturation)
        if bloom > 0.0:
            x = _bloom(x, bloom)
        if vignette > 0.0:
            x = _vignette(x, vignette)
        if grain > 0.0:
            x = _grain(x, grain, seed)
        out = np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)
        after = float((out.astype(np.float32) * (1.0 / 255.0) @ LUMA).mean())

    _save_png(out, dst)
    return {
        'width': int(width),
        'height': int(height),
        'meanLuminanceBefore': before,
        'meanLuminanceAfter': after,
        'clippedFraction': float(((out == 0) | (out == 255)).any(axis=2).mean()),
    }


def contact_sheet(paths: list[str], dst: str, *, columns: int = 0, labels: list[str] | None = None,
                  max_width: int = 2048) -> dict:
    """Lay frames out in a grid and save one PNG. columns 0 means: len(paths) when there are 4 or
    fewer, otherwise ceil(sqrt(n)). Each cell keeps its aspect ratio; a label, when given, is drawn
    under its cell. Returns {'width': int, 'height': int, 'columns': int, 'rows': int, 'cells': int}.

    A cell is as large as the largest frame (scaled down together when the sheet would be wider
    than max_width); a smaller frame sits centred in its cell and is never enlarged. An explicit
    column count is capped at the number of frames. ``labels`` must have one entry per frame.
    """
    paths = [os.fspath(p) for p in paths]
    count = len(paths)
    if count == 0:
        raise ValueError('contact_sheet needs at least one frame')
    if labels is not None and len(labels) != count:
        raise ValueError(f'{len(labels)} labels for {count} frames; give one label per frame')
    if columns < 0:
        raise ValueError('columns cannot be negative')
    if columns == 0:
        columns = count if count <= 4 else _ceil_sqrt(count)
    columns = max(1, min(int(columns), count))
    rows = -(-count // columns)

    frames = [_load_rgb(p) for p in paths]
    gap = SHEET_GAP
    widest = max(frame.width for frame in frames)
    avail = max(int(max_width) - (columns + 1) * gap, columns)
    scale = min(1.0, avail / float(columns * widest))
    sizes = [(max(1, int(math.floor(frame.width * scale + 1e-6))),
              max(1, int(math.floor(frame.height * scale + 1e-6)))) for frame in frames]
    cell_w = max(size[0] for size in sizes)
    cell_h = max(size[1] for size in sizes)
    font_size = int(min(20, max(10, round(cell_w / 18.0))))
    font = _font(font_size)
    label_h = (getattr(font, 'size', None) or font_size) + 2 * SHEET_LABEL_PAD
    label_h = label_h if labels is not None else 0
    width = columns * cell_w + (columns + 1) * gap
    height = rows * (cell_h + label_h) + (rows + 1) * gap

    sheet = Image.new('RGB', (width, height), SHEET_BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for k, (frame, size) in enumerate(zip(frames, sizes)):
        if size != frame.size:
            frame = frame.resize(size, Image.LANCZOS)
        left = gap + (k % columns) * (cell_w + gap)
        top = gap + (k // columns) * (cell_h + label_h + gap)
        sheet.paste(frame, (left + (cell_w - size[0]) // 2, top + (cell_h - size[1]) // 2))
        if labels is not None:
            draw.text((left, top + cell_h + SHEET_LABEL_PAD), _fit(str(labels[k]), font, cell_w),
                      fill=SHEET_LABEL, font=font)

    _save_png(np.asarray(sheet), dst)
    return {'width': int(width), 'height': int(height), 'columns': int(columns), 'rows': int(rows),
            'cells': int(count)}


# ---------------------------------------------------------------- finishing stages

def _saturate(img: np.ndarray, saturation: float) -> np.ndarray:
    """Scale each pixel's distance from its own luminance."""
    lum = (img @ LUMA)[..., None]
    return lum + (img - lum) * saturation


def _bloom(img: np.ndarray, strength: float) -> np.ndarray:
    """Screen-blend a wide, soft glow of the brightest parts back onto the frame."""
    height, width = img.shape[:2]
    lum = img @ LUMA
    knee = np.clip((lum - BLOOM_THRESHOLD) / (1.0 - BLOOM_THRESHOLD), 0.0, 1.0)
    bright = img * (knee * knee)[..., None]       # soft knee: a bright wall glows less than a highlight
    # The glow is built on a reduced copy: four blur scales, each twice as wide as the last.
    base = _downsample(bright, max(1, min(height, width) // 128))
    level = base
    glow = np.zeros_like(base)
    weight = 0.0
    for i in range(BLOOM_LEVELS):
        if i > 0 and min(level.shape[:2]) < 2:
            break
        level = _gauss(level, BLOOM_SIGMA)
        glow += BLOOM_WEIGHTS[i] * _upsample(level, base.shape[0], base.shape[1])
        weight += BLOOM_WEIGHTS[i]
        if i + 1 < BLOOM_LEVELS:
            level = _downsample(level, 2)
    glow = _upsample(glow / weight, height, width)
    # Screen blend, in place on the temporary glow buffer (which also overwrites ``img``).
    glow *= strength
    np.subtract(1.0, glow, out=glow)
    np.subtract(1.0, img, out=img)
    np.multiply(img, glow, out=glow)
    np.subtract(1.0, glow, out=glow)
    return glow


def _vignette(img: np.ndarray, strength: float) -> np.ndarray:
    """Multiply by a factor that is 1 in the centre and 1 - strength in the corners."""
    height, width = img.shape[:2]
    y = (np.arange(height, dtype=np.float32) + 0.5) / height * 2.0 - 1.0
    x = (np.arange(width, dtype=np.float32) + 0.5) / width * 2.0 - 1.0
    radius = np.sqrt((x[None, :] ** 2 + y[:, None] ** 2) * 0.5)       # 0 in the centre, 1 in the corners
    t = np.clip((radius - VIGNETTE_INNER) / (1.0 - VIGNETTE_INNER), 0.0, 1.0)
    return img * (1.0 - strength * t * t)[..., None]


def _grain(img: np.ndarray, amount: float, seed: int) -> np.ndarray:
    """Add one noise field to all three channels, strongest in the mid-tones."""
    height, width = img.shape[:2]
    noise = np.random.default_rng(int(seed) % (1 << 64)).standard_normal((height, width), dtype=np.float32)
    if height > 2 and width > 2:
        noise = _soften(noise)                 # slightly soft, like film rather than sensor noise
    spread = float(noise.std())
    if spread > 1e-6:
        noise /= spread
    lum = np.clip(img @ LUMA, 0.0, 1.0)
    weight = GRAIN_SHADOW + (1.0 - GRAIN_SHADOW) * 4.0 * lum * (1.0 - lum)
    return img + (amount * GRAIN_GAIN * weight * noise)[..., None]


def _downsample(a: np.ndarray, f: int) -> np.ndarray:
    """Area average of an (H, W, C) array over f x f blocks; edges are replicated to fill the last blocks."""
    height, width = a.shape[:2]
    pad_h, pad_w = -height % f, -width % f
    if pad_h or pad_w:
        a = np.pad(a, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
    return a.reshape(a.shape[0] // f, f, a.shape[1] // f, f, a.shape[2]).mean(axis=(1, 3))


def _upsample(a: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bilinear resize of an (H, W, C) array, pixel centres aligned."""
    src_h, src_w = a.shape[:2]
    x = np.clip((np.arange(width, dtype=np.float32) + 0.5) * (src_w / width) - 0.5, 0, src_w - 1)
    x0 = np.floor(x).astype(np.intp)
    x1 = np.minimum(x0 + 1, src_w - 1)
    fx = (x - x0)[None, :, None]
    a = a[:, x0] * (1.0 - fx) + a[:, x1] * fx            # across first, while the array is small
    y = np.clip((np.arange(height, dtype=np.float32) + 0.5) * (src_h / height) - 0.5, 0, src_h - 1)
    y0 = np.floor(y).astype(np.intp)
    y1 = np.minimum(y0 + 1, src_h - 1)
    fy = (y - y0)[:, None, None]
    return a[y0] * (1.0 - fy) + a[y1] * fy


def _gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of an (H, W, C) array; edges are replicated."""
    r = max(1, int(math.ceil(3.0 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    kernel = (kernel / kernel.sum()).astype(np.float32)
    for axis in (0, 1):
        pad = [[0, 0], [0, 0], [0, 0]]
        pad[axis] = [r, r]
        padded = np.pad(a, pad, mode='edge')
        out = np.zeros_like(a)
        length = a.shape[axis]
        for i, k in enumerate(kernel):
            window = [slice(None), slice(None), slice(None)]
            window[axis] = slice(i, i + length)
            out += k * padded[tuple(window)]
        a = out
    return a


def _soften(noise: np.ndarray) -> np.ndarray:
    """[1 2 1] / 4 blur along both axes of an (H, W) array."""
    p = np.pad(noise, 1, mode='edge')
    noise = (p[:-2, 1:-1] + 2.0 * p[1:-1, 1:-1] + p[2:, 1:-1]) * 0.25
    p = np.pad(noise, 1, mode='edge')
    return (p[1:-1, :-2] + 2.0 * p[1:-1, 1:-1] + p[1:-1, 2:]) * 0.25


# ---------------------------------------------------------------- files and text

def _load_rgb(path: str) -> Image.Image:
    """Open an image file as 8-bit RGB. Alpha is dropped; 16-bit grey is scaled to 8 bit."""
    with Image.open(path) as im:
        if im.mode.startswith('I;16'):
            grey = np.clip(np.rint(np.asarray(im).astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
            return Image.fromarray(np.repeat(grey[..., None], 3, axis=2))
        return im.convert('RGB')


def _save_png(arr: np.ndarray, path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(arr)).save(path, format='PNG')


def _font(size: int):
    for name in FONT_NAMES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                           # Pillow older than 10.1
        return ImageFont.load_default()


def _fit(text: str, font, width: int) -> str:
    """Shorten ``text`` with an ellipsis until it fits ``width`` pixels."""
    if font.getlength(text) <= width:
        return text
    while len(text) > 1 and font.getlength(text + '…') > width:
        text = text[:-1]
    return text + '…'


def _ceil_sqrt(n: int) -> int:
    root = math.isqrt(n)
    return root if root * root == n else root + 1
