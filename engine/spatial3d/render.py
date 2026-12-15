"""Software renderer: multi-view images of a scene for a model to look at.

A numpy z-buffer with flat shading, crease and boundary edges, a ground grid
with shadows, object labels and issue markers. Pillow draws the lines and
text. Every view is drawn in the engine's Z-up frame.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import topology
from .geometry import nice_step
from .scene import DEFAULT_PALETTE

ORTHO = {
    'front': ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0), 'FRONT  camera at -Y, X right, Z up'),
    'back': ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 'BACK  camera at +Y, X left, Z up'),
    'right': ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 'RIGHT  camera at +X, Y right, Z up'),
    'left': ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 'LEFT  camera at -X, Y left, Z up'),
    'top': ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), 'TOP  looking down, X right, Y up'),
    'bottom': ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), 'BOTTOM  looking up, X right, Y up'),
}
PERSPECTIVE = {
    'persp_front': ((1.0, -1.35, 0.85), 'PERSPECTIVE  from front-right'),
    'persp_back': ((-1.0, 1.35, 0.85), 'PERSPECTIVE  from back-left'),
}
VIEWS = list(ORTHO) + list(PERSPECTIVE)
DEFAULT_VIEWS = ['front', 'right', 'back', 'left', 'top', 'bottom', 'persp_front', 'persp_back']
MODES = ('shaded', 'height', 'normal', 'wire')

BACKGROUND = (244, 245, 247)
GROUND_LINE = (120, 124, 130)
GROUND_MAJOR = (176, 180, 186)
GROUND_MINOR = (212, 215, 220)
GROUND_AXIS = (140, 144, 150)
EDGE_CREASE = (38, 40, 46)
EDGE_BOUNDARY = (220, 40, 40)
EDGE_NONMANIFOLD = (190, 40, 190)
EDGE_WIRE = (70, 74, 82)
AXIS_COLORS = {'X': (214, 69, 65), 'Y': (52, 150, 88), 'Z': (50, 110, 205)}
LIGHT = np.array([0.42, 0.28, -1.0])
LIGHT = LIGHT / np.linalg.norm(LIGHT)

HEIGHT_STOPS = np.array([[0.23, 0.30, 0.75], [0.20, 0.63, 0.83], [0.30, 0.73, 0.38],
                         [0.96, 0.82, 0.25], [0.89, 0.26, 0.20]])


def height_color(t: np.ndarray) -> np.ndarray:
    """Blue (low) through green and yellow to red (high) for t in 0..1."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0) * (len(HEIGHT_STOPS) - 1)
    i = np.minimum(t.astype(np.int64), len(HEIGHT_STOPS) - 2)
    f = (t - i)[:, None]
    return HEIGHT_STOPS[i] * (1 - f) + HEIGHT_STOPS[i + 1] * f


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class Camera:
    """Orthographic or perspective camera looking at a box from direction ``direction``."""

    def __init__(self, kind: str, direction, up, lo: np.ndarray, hi: np.ndarray, size: int,
                 fov: float = 30.0, margin: float = 0.1):
        d = np.asarray(direction, dtype=np.float64)
        d = d / np.linalg.norm(d)
        f = -d
        r = np.cross(f, np.asarray(up, dtype=np.float64))
        r = r / np.linalg.norm(r)
        u = np.cross(r, f)
        self.kind = kind
        self.size = size
        self.r, self.u, self.f, self.d = r, u, f, d
        centre = 0.5 * (lo + hi)
        radius = max(0.5 * float(np.linalg.norm(hi - lo)), 1e-9)
        self.centre = centre
        self.radius = radius
        self.near = radius * 0.02
        if kind == 'ortho':
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            cr = (corners - centre) @ r
            cu = (corners - centre) @ u
            half = max(float(cr.max()), float(-cr.min()), float(cu.max()), float(-cu.min())) * (1 + margin)
            self.scale = (size / 2) / max(half, 1e-12)
            self.focal = 0.0
            self.position = centre + d * (radius * 2 + 1)
        else:
            self.scale = 0.0
            self.focal = (size / 2) / np.tan(np.radians(fov) / 2)
            self.position = centre + d * (radius * (1 + margin) / np.sin(np.radians(fov) / 2))

    def project(self, p: np.ndarray):
        """World points to (x right, y down, depth along the view direction)."""
        q = np.asarray(p, dtype=np.float64) - self.position
        depth = q @ self.f
        if self.kind == 'ortho':
            x = (q @ self.r) * self.scale + self.size / 2
            y = self.size / 2 - (q @ self.u) * self.scale
        else:
            zs = np.maximum(depth, self.near)
            x = self.size / 2 + (q @ self.r) / zs * self.focal
            y = self.size / 2 - (q @ self.u) / zs * self.focal
        return x, y, depth

    def segment(self, a: np.ndarray, b: np.ndarray):
        """Project a world segment, clipping it against the near plane. Returns None when invisible."""
        pa = np.asarray(a, dtype=np.float64) - self.position
        pb = np.asarray(b, dtype=np.float64) - self.position
        za, zb = float(pa @ self.f), float(pb @ self.f)
        if za < self.near and zb < self.near:
            return None
        if za < self.near:
            pa = pa + (pb - pa) * ((self.near - za) / (zb - za))
        elif zb < self.near:
            pb = pb + (pa - pb) * ((self.near - zb) / (za - zb))
        if self.kind == 'ortho':
            return ((pa @ self.r) * self.scale + self.size / 2, self.size / 2 - (pa @ self.u) * self.scale,
                    (pb @ self.r) * self.scale + self.size / 2, self.size / 2 - (pb @ self.u) * self.scale)
        return (self.size / 2 + (pa @ self.r) / (pa @ self.f) * self.focal,
                self.size / 2 - (pa @ self.u) / (pa @ self.f) * self.focal,
                self.size / 2 + (pb @ self.r) / (pb @ self.f) * self.focal,
                self.size / 2 - (pb @ self.u) / (pb @ self.f) * self.focal)


class Geometry:
    """Everything the renderer needs about a scene, computed once."""

    def __init__(self, scene, crease_deg: float = 30.0):
        self.scene = scene
        self.objects = scene.objects
        v, f, owner, color = scene.arrays()
        self.v, self.f, self.owner, self.color = v, f, owner, color
        if len(f) == 0:
            self.normal = np.zeros((0, 3))
            self.centroid = np.zeros((0, 3))
            self.area = np.zeros(0)
        else:
            p = v[f]
            cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            area2 = np.linalg.norm(cr, axis=1)
            self.normal = cr / np.maximum(area2, 1e-300)[:, None]
            self.area = 0.5 * area2
            self.centroid = p.mean(axis=1)
        self.edge_a, self.edge_b, self.edge_kind = self._edges(crease_deg)

    def _edges(self, crease_deg: float):
        starts_a, starts_b, kinds = [], [], []
        for o in self.objects:
            if len(o.f) == 0:
                continue
            weld_id, first = topology.exact_weld(o.v)
            vw = o.v[first]
            fw = weld_id[o.f]
            t = len(fw)
            directed = np.concatenate([fw[:, [0, 1]], fw[:, [1, 2]], fw[:, [2, 0]]])
            face_of = np.tile(np.arange(t, dtype=np.int64), 3)
            und = np.sort(directed, axis=1)
            order = np.lexsort((und[:, 1], und[:, 0]))
            und_s = und[order]
            face_s = face_of[order]
            fresh = np.ones(len(und_s), dtype=bool)
            fresh[1:] = (und_s[1:] != und_s[:-1]).any(axis=1)
            starts = np.flatnonzero(fresh)
            counts = np.diff(np.append(starts, len(und_s)))
            edges = und_s[starts]
            kind = np.full(len(edges), 3, dtype=np.int64)  # 3: smooth, drawn in wire mode only
            kind[counts == 1] = 0
            kind[counts > 2] = 2
            manifold = np.flatnonzero(counts == 2)
            if len(manifold):
                p = vw[fw]
                cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
                n = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-300)[:, None]
                f1 = face_s[starts[manifold]]
                f2 = face_s[starts[manifold] + 1]
                sharp = np.abs(np.einsum('ij,ij->i', n[f1], n[f2])) < np.cos(np.radians(crease_deg))
                kind[manifold[sharp]] = 1
            starts_a.append(vw[edges[:, 0]])
            starts_b.append(vw[edges[:, 1]])
            kinds.append(kind)
        if not starts_a:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
        return np.vstack(starts_a), np.vstack(starts_b), np.concatenate(kinds)

    def shading(self, cam: Camera):
        """Per-triangle light intensity and normals turned toward the camera."""
        n = self.normal
        if cam.kind == 'ortho':
            facing = n @ cam.d
        else:
            facing = np.einsum('ij,ij->i', n, cam.position - self.centroid)
        n = np.where(facing[:, None] < 0, -n, n)
        key = -0.45 * cam.r + 0.65 * cam.u - 0.60 * cam.f
        fill = 0.65 * cam.r + 0.10 * cam.u - 0.45 * cam.f
        key /= np.linalg.norm(key)
        fill /= np.linalg.norm(fill)
        intensity = 0.34 + 0.60 * np.clip(n @ key, 0, 1) + 0.14 * np.clip(n @ fill, 0, 1)
        return np.clip(intensity, 0, 1.05), n

    def colors(self, mode: str, cam: Camera, z_lo: float, z_hi: float) -> np.ndarray:
        intensity, n = self.shading(cam)
        if mode == 'wire':
            return np.ones((len(self.f), 3))
        if mode == 'normal':
            return n * 0.5 + 0.5
        if mode == 'height':
            span = max(z_hi - z_lo, 1e-12)
            return height_color((self.centroid[:, 2] - z_lo) / span) * (0.72 + 0.28 * intensity)[:, None]
        return np.clip(self.color * intensity[:, None], 0, 1)


def rasterize(cam: Camera, v: np.ndarray, f: np.ndarray, rgb: np.ndarray, ids: np.ndarray,
              img: np.ndarray, zbuf: np.ndarray, idbuf: np.ndarray | None) -> None:
    """Z-buffer fill of triangles into ``img`` (uint8 HxWx3), ``zbuf`` and optional ``idbuf``."""
    if len(f) == 0:
        return
    size = img.shape[0]
    x, y, z = cam.project(v)
    xs, ys, zs = x[f], y[f], z[f]
    inside = ((xs.max(axis=1) >= -0.5) & (xs.min(axis=1) <= size - 0.5)
              & (ys.max(axis=1) >= -0.5) & (ys.min(axis=1) <= size - 0.5) & (zs.min(axis=1) > cam.near))
    if not inside.any():
        return
    rgb8 = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
    mn_x = np.clip(np.floor(xs.min(axis=1)).astype(np.int64), 0, size - 1)
    mx_x = np.clip(np.ceil(xs.max(axis=1)).astype(np.int64), 0, size - 1)
    mn_y = np.clip(np.floor(ys.min(axis=1)).astype(np.int64), 0, size - 1)
    mx_y = np.clip(np.ceil(ys.max(axis=1)).astype(np.int64), 0, size - 1)
    tiny = inside & ((mx_x - mn_x + 1) * (mx_y - mn_y + 1) <= 4)
    if tiny.any():
        px = np.clip(np.round(xs[tiny].mean(axis=1)).astype(np.int64), 0, size - 1)
        py = np.clip(np.round(ys[tiny].mean(axis=1)).astype(np.int64), 0, size - 1)
        pz = zs[tiny].mean(axis=1)
        key = py * size + px
        order = np.lexsort((pz, key))
        first = np.empty(len(order), dtype=bool)
        first[0] = True
        first[1:] = key[order][1:] != key[order][:-1]
        pick = order[first]
        px, py, pz = px[pick], py[pick], pz[pick]
        better = pz < zbuf[py, px]
        zbuf[py[better], px[better]] = pz[better]
        img[py[better], px[better]] = rgb8[tiny][pick][better]
        if idbuf is not None:
            idbuf[py[better], px[better]] = ids[tiny][pick][better]
    for t in np.flatnonzero(inside & ~tiny):
        x0, x1, x2 = xs[t]
        y0, y1, y2 = ys[t]
        ax, bx, ay, by = mn_x[t], mx_x[t], mn_y[t], mx_y[t]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        gx = np.arange(ax, bx + 1)[None, :]
        gy = np.arange(ay, by + 1)[:, None]
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / den
        w2 = 1 - w0 - w1
        mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not mask.any():
            continue
        depth = w0 * zs[t, 0] + w1 * zs[t, 1] + w2 * zs[t, 2]
        sub = zbuf[ay:by + 1, ax:bx + 1]
        visible = mask & (depth < sub)
        if not visible.any():
            continue
        sub[visible] = depth[visible]
        img[ay:by + 1, ax:bx + 1][visible] = rgb8[t]
        if idbuf is not None:
            idbuf[ay:by + 1, ax:bx + 1][visible] = ids[t]


def _draw_ground(draw: ImageDraw.ImageDraw, cam: Camera, view: str, lo: np.ndarray, hi: np.ndarray,
                 ground: float, step: float, size: int, ss: int) -> None:
    if view in ('front', 'back', 'left', 'right'):
        if view in ('front', 'back'):
            a, b = np.array([lo[0] - step, 0.0, ground]), np.array([hi[0] + step, 0.0, ground])
        else:
            a, b = np.array([0.0, lo[1] - step, ground]), np.array([0.0, hi[1] + step, ground])
        seg = cam.segment(a, b)
        if seg is not None:
            draw.line([(seg[0], seg[1]), (seg[2], seg[3])], fill=GROUND_LINE, width=max(2, 2 * ss))
        font = _font(11 * ss)
        k0 = int(np.ceil((lo[2] - ground) / step - 1e-9))
        k1 = int(np.floor((hi[2] - ground) / step + 1e-9))
        label_every = 1 if k1 - k0 <= 10 else 5
        for k in range(k0, k1 + 1):
            z = ground + k * step
            _, y, _ = cam.project(np.array([0.0, 0.0, z]))
            major = k % 5 == 0
            tick = (12 if major else 6) * ss
            draw.line([(0, y), (tick, y)], fill=GROUND_LINE, width=max(1, ss))
            if k % label_every == 0 or major:
                draw.text((tick + 3 * ss, y - 7 * ss), f'{z:.3g}', fill=(90, 94, 100), font=font)
        return
    if view == 'bottom':
        return
    x0, x1 = np.floor(lo[0] / step) * step, np.ceil(hi[0] / step) * step
    y0, y1 = np.floor(lo[1] / step) * step, np.ceil(hi[1] / step) * step
    if (x1 - x0) / step > 400 or (y1 - y0) / step > 400:
        return
    for axis in (0, 1):
        a0, a1 = (x0, x1) if axis == 0 else (y0, y1)
        b0, b1 = (y0, y1) if axis == 0 else (x0, x1)
        count = int(round((a1 - a0) / step))
        for i in range(count + 1):
            value = a0 + i * step
            k = int(round(value / step))
            if value == 0:
                color, width = GROUND_AXIS, max(1, 2 * ss)
            elif k % 5 == 0:
                color, width = GROUND_MAJOR, max(1, ss)
            else:
                color, width = GROUND_MINOR, max(1, ss)
            p, q = ((value, b0, ground), (value, b1, ground)) if axis == 0 else ((b0, value, ground), (b1, value, ground))
            seg = cam.segment(np.array(p), np.array(q))
            if seg is not None:
                draw.line([(seg[0], seg[1]), (seg[2], seg[3])], fill=color, width=width)


def _draw_shadows(arr: np.ndarray, cam: Camera, geom: Geometry, ground: float, size: int, ss: int) -> None:
    if cam.d[2] <= 1e-6 or len(geom.f) == 0:
        return
    p = geom.v[geom.f]
    above = p[:, :, 2] > ground
    h = (p[:, :, 2] - ground) / (-LIGHT[2])
    s = (p + h[:, :, None] * LIGHT).reshape(-1, 3)
    x, y, _ = cam.project(s)
    x = x.reshape(-1, 3)
    y = y.reshape(-1, 3)
    mask = Image.new('L', (size, size), 0)
    pen = ImageDraw.Draw(mask)
    for t in np.flatnonzero(above.all(axis=1)):
        pen.polygon([(x[t, 0], y[t, 0]), (x[t, 1], y[t, 1]), (x[t, 2], y[t, 2])], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1.0, 1.2 * ss)))
    m = np.asarray(mask, dtype=np.float32) / 255.0
    arr[:] = (arr * (1 - 0.30 * m[:, :, None])).astype(np.uint8)


def _draw_edges(draw: ImageDraw.ImageDraw, cam: Camera, geom: Geometry, mode: str, zbuf: np.ndarray,
                size: int, ss: int) -> None:
    if len(geom.edge_kind) == 0:
        return
    keep = np.ones(len(geom.edge_kind), dtype=bool) if mode == 'wire' else geom.edge_kind < 3
    if not keep.any():
        return
    x0, y0, z0 = cam.project(geom.edge_a[keep])
    x1, y1, z1 = cam.project(geom.edge_b[keep])
    kind = geom.edge_kind[keep]
    samples = 8
    t = np.linspace(0, 1, samples)[None, :]
    sx = x0[:, None] + (x1 - x0)[:, None] * t
    sy = y0[:, None] + (y1 - y0)[:, None] * t
    sz = z0[:, None] + (z1 - z0)[:, None] * t
    ix = np.round(sx).astype(np.int64)
    iy = np.round(sy).astype(np.int64)
    ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size) & (sz > cam.near)
    zb = zbuf[np.clip(iy, 0, size - 1), np.clip(ix, 0, size - 1)]
    visible = ok & (sz <= zb + cam.radius * 0.012)
    show = (visible.sum(axis=1) >= 0.55 * samples) & (np.hypot(x1 - x0, y1 - y0) >= 1.0)
    colors = (EDGE_BOUNDARY, EDGE_CREASE, EDGE_NONMANIFOLD, EDGE_WIRE)
    widths = (max(2, 2 * ss), max(1, int(round(1.2 * ss))), max(2, 2 * ss), max(1, ss))
    for i in np.flatnonzero(show):
        k = int(kind[i])
        draw.line([(x0[i], y0[i]), (x1[i], y1[i])], fill=colors[k], width=widths[k])


def _draw_labels(draw: ImageDraw.ImageDraw, cam: Camera, geom: Geometry, size: int, ss: int, limit: int = 24) -> None:
    font = _font(13 * ss)
    for i, o in enumerate(geom.objects[:limit]):
        lo, hi = o.bbox()
        x, y, z = cam.project(np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), hi[2]]))
        if not (0 <= x < size and 0 <= y < size and z > cam.near):
            continue
        text = f'[{i}]'
        width = draw.textlength(text, font=font)
        left = min(max(x - width / 2, 3 * ss), size - width - 3 * ss)
        top = y - 22 * ss if y - 22 * ss >= 0 else y + 5 * ss
        box = [left - 3 * ss, top, left + width + 3 * ss, top + 17 * ss]
        draw.rectangle(box, fill=(255, 255, 255), outline=(70, 74, 80))
        draw.text((left, top + ss), text, fill=(20, 22, 26), font=font)


def _draw_markers(draw: ImageDraw.ImageDraw, cam: Camera, issues, size: int, ss: int, limit: int = 12) -> None:
    font = _font(12 * ss)
    r = 7 * ss
    for it in list(issues or [])[:limit]:
        location = it.get('location')
        if location is None:
            continue
        x, y, z = cam.project(np.asarray(location, dtype=np.float64))
        if not (0 <= x < size and 0 <= y < size and z > cam.near):
            continue
        color = (220, 40, 40) if it.get('severity') == 'error' else (214, 128, 16)
        draw.ellipse([x - r, y - r, x + r, y + r], outline=color, width=max(2, 2 * ss))
        text = str(it.get('code', ''))
        width = draw.textlength(text, font=font)
        left = x + r + 3 * ss
        if left + width > size - 2 * ss:
            left = x - r - 3 * ss - width
        top = min(max(y - r, 2 * ss), size - 16 * ss)
        draw.text((max(left, 2 * ss), top), text, fill=color, font=font)


def _draw_axes(draw: ImageDraw.ImageDraw, cam: Camera, size: int, ss: int) -> None:
    font = _font(12 * ss)
    ox, oy = 34 * ss, size - 30 * ss
    length = 26 * ss
    for k, name in enumerate('XYZ'):
        vec = np.zeros(3)
        vec[k] = 1.0
        dx = float(vec @ cam.r)
        dy = -float(vec @ cam.u)
        ex, ey = ox + dx * length, oy + dy * length
        draw.line([(ox, oy), (ex, ey)], fill=AXIS_COLORS[name], width=max(2, 2 * ss))
        draw.text((ex + 3 * ss, ey - 7 * ss), name, fill=AXIS_COLORS[name], font=font)


def render_view(geom: Geometry, view: str, mode: str, size: int, ss: int, ground: float, step: float,
                lo: np.ndarray, hi: np.ndarray, issues=None, labels: bool = True):
    """Render one view. Returns (PIL image, object-id buffer at render resolution, title)."""
    big = size * ss
    if view in ORTHO:
        direction, up, title = ORTHO[view]
        cam = Camera('ortho', direction, up, lo, hi, big)
    else:
        direction, title = PERSPECTIVE[view]
        cam = Camera('persp', direction, (0.0, 0.0, 1.0), lo, hi, big)
    image = Image.new('RGB', (big, big), BACKGROUND)
    draw = ImageDraw.Draw(image)
    _draw_ground(draw, cam, view, lo, hi, ground, step, big, ss)
    arr = np.asarray(image).copy()
    _draw_shadows(arr, cam, geom, ground, big, ss)
    zbuf = np.full((big, big), np.inf, dtype=np.float32)
    idbuf = np.full((big, big), -1, dtype=np.int32)
    z_lo = min(float(geom.v[:, 2].min()) if len(geom.v) else ground, ground)
    z_hi = max(float(geom.v[:, 2].max()) if len(geom.v) else ground, ground + 1e-9)
    rasterize(cam, geom.v, geom.f, geom.colors(mode, cam, z_lo, z_hi), geom.owner, arr, zbuf, idbuf)
    image = Image.fromarray(arr)
    draw = ImageDraw.Draw(image)
    _draw_edges(draw, cam, geom, mode, zbuf, big, ss)
    if labels:
        _draw_labels(draw, cam, geom, big, ss)
    _draw_markers(draw, cam, issues, big, ss)
    _draw_axes(draw, cam, big, ss)
    if ss > 1:
        image = image.resize((size, size), Image.LANCZOS)
    return image, idbuf, title


def frame_box(scene, ground: float, focus: str | None):
    """The box a view is framed on: the whole scene, or one object with padding."""
    lo, hi = scene.bbox()
    if focus:
        obj = scene.find(focus)
        if obj is not None and len(obj.v):
            lo, hi = obj.bbox()
            pad = max(0.3 * float(np.linalg.norm(hi - lo)), 0.1 * float(np.linalg.norm(scene.bbox()[1] - scene.bbox()[0])))
            lo, hi = lo - pad, hi + pad
    lo = lo.copy()
    hi = hi.copy()
    if lo[2] > ground:
        lo[2] = ground
    if lo[2] > hi[2]:
        hi[2] = lo[2] + 1e-6
    lo[2] -= 0.04 * (hi[2] - lo[2])
    return lo, hi


def contact_sheet(tiles, size: int, cols: int = 4, legend=None) -> Image.Image:
    """Lay out (image, title) tiles in a grid with a title strip over each."""
    count = len(tiles)
    cols = max(1, min(cols, count))
    rows = int(np.ceil(count / cols))
    title_h = 24
    pad = 6
    legend_h = 44 if legend is not None else 0
    width = cols * (size + pad) + pad
    height = rows * (size + title_h + pad) + pad + legend_h
    sheet = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = _font(14)
    for k, (image, title) in enumerate(tiles):
        x = pad + (k % cols) * (size + pad)
        y = pad + (k // cols) * (size + title_h + pad)
        draw.text((x + 2, y + 3), title, fill=(40, 44, 50), font=font)
        sheet.paste(image, (x, y + title_h))
    if legend is not None:
        z_lo, z_hi, ground = legend
        top = rows * (size + title_h + pad) + pad + 8
        bar_w = min(360, width - 2 * pad)
        x0 = pad + 4
        for i in range(bar_w):
            c = height_color(np.array([i / max(bar_w - 1, 1)]))[0]
            draw.line([(x0 + i, top), (x0 + i, top + 12)], fill=tuple(int(round(v * 255)) for v in c))
        draw.rectangle([x0 - 1, top - 1, x0 + bar_w, top + 13], outline=(90, 94, 100))
        draw.text((x0 + bar_w + 10, top - 2), f'height  z = {z_lo:.3g} (blue)  to  {z_hi:.3g} (red);  ground z = {ground:.3g}',
                  fill=(40, 44, 50), font=font)
    return sheet


def render_scene(scene, views=None, mode: str = 'shaded', resolution: int = 512, ground: float = 0.0,
                 issues=None, focus: str | None = None):
    """Render the requested views and return (contact sheet, list of view titles, Geometry)."""
    views = list(views or DEFAULT_VIEWS)
    unknown = [v for v in views if v not in VIEWS]
    if unknown:
        raise ValueError(f'unknown view(s) {unknown}; choose from {VIEWS}')
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}; choose from {MODES}')
    if focus is not None and scene.find(focus) is None:
        names = ', '.join(o.name for o in scene.objects[:20]) or 'none'
        raise ValueError(f'no object named "{focus}" to focus on; the model has: {names}')
    geom = Geometry(scene)
    ss = 2 if len(geom.f) <= 60_000 else 1
    lo, hi = frame_box(scene, ground, focus)
    step = nice_step(max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])), 10)
    tiles = []
    for view in views:
        image, _, title = render_view(geom, view, mode, resolution, ss, ground, step, lo, hi, issues)
        tiles.append((image, title))
    legend = None
    if mode == 'height':
        z_lo = min(float(geom.v[:, 2].min()) if len(geom.v) else ground, ground)
        z_hi = max(float(geom.v[:, 2].max()) if len(geom.v) else ground, ground)
        legend = (z_lo, z_hi, ground)
    return contact_sheet(tiles, resolution, legend=legend), [t for _, t in tiles], geom


def silhouette_ids(scene, view: str, size: int = 256, ground: float = 0.0) -> np.ndarray:
    """Object-id buffer of one orthographic view at ``size`` pixels (for shape metrics)."""
    geom = Geometry(scene)
    lo, hi = frame_box(scene, ground, None)
    direction, up, _ = ORTHO[view]
    cam = Camera('ortho', direction, up, lo, hi, size, margin=0.02)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    zbuf = np.full((size, size), np.inf, dtype=np.float32)
    idbuf = np.full((size, size), -1, dtype=np.int32)
    rasterize(cam, geom.v, geom.f, np.ones((len(geom.f), 3)), geom.owner, img, zbuf, idbuf)
    return idbuf
