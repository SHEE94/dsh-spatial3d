"""Geometric measurements and spatial queries (all vectorised, numpy only)."""
from __future__ import annotations

import numpy as np


def nice_step(span: float, target: float = 10.0) -> float:
    """A 1/2/2.5/5 x 10^k step that divides ``span`` into roughly ``target`` parts."""
    if not np.isfinite(span) or span <= 0:
        return 1.0
    raw = span / max(target, 1e-9)
    mag = 10.0 ** np.floor(np.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0):
        if raw <= m * mag * (1 + 1e-9):
            return float(m * mag)
    return float(10.0 * mag)


def grid_residuals(v: np.ndarray, step: float) -> np.ndarray:
    """Per-vertex distance to the nearest grid point (worst axis)."""
    return (np.abs(v / step - np.round(v / step)) * step).max(axis=1)


def infer_grid(v: np.ndarray, tol: float, threshold: float = 0.85):
    """Find the largest round step on which most vertices sit.

    Returns ``(step, fraction)`` or ``(None, best_fraction)`` when no step
    carries at least ``threshold`` of the vertices.
    """
    if len(v) == 0:
        return None, 0.0
    extent = float(np.max(v.max(axis=0) - v.min(axis=0)))
    if extent <= 0:
        return None, 0.0
    steps = []
    k = int(np.floor(np.log10(extent))) + 1
    for power in range(k, k - 12, -1):
        for m in (5.0, 2.5, 2.0, 1.0):
            step = m * 10.0 ** power
            if step <= extent / 2:
                steps.append(step)
    best = (None, 0.0)
    for step in steps:
        if step < 6 * tol:
            # Below this every point is "on the grid" by definition, which says nothing.
            break
        frac = float((grid_residuals(v, step) <= tol).mean())
        if frac > best[1]:
            best = (step, frac)
        if frac >= threshold:
            return step, frac
    return best


def frame_axes(v: np.ndarray, f: np.ndarray):
    """Principal face directions of a part, for detecting a slight rotation off the axes.

    Uses the area-weighted structure tensor of the face normals. A direction is
    reported only when its weight is clearly distinct from the others, because
    two equal weights mean the pair spans a plane in which any direction is as
    good as another (a cylinder about its axis, a cube). Each entry is
    ``(unit direction, degrees to the nearest world axis, weight share)``.
    """
    if len(f) == 0:
        return []
    p = v[f]
    cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(cr, axis=1)
    total_area = area.sum()
    if total_area <= 0:
        return []
    n = cr / np.maximum(area, 1e-300)[:, None]
    w = area / total_area
    m = np.einsum('t,ti,tj->ij', w, n, n)
    evals, evecs = np.linalg.eigh(m)
    total = float(evals.sum())
    if total <= 0:
        return []
    result = []
    for k in range(3):
        if evals[k] < 0.06 * total:
            continue
        # Eigenvalues are sorted; each outer one is nearest to the middle one.
        if k == 0:
            gap = evals[1] - evals[0]
        elif k == 2:
            gap = evals[2] - evals[1]
        else:
            gap = min(evals[1] - evals[0], evals[2] - evals[1])
        if gap < 0.06 * total:
            continue
        d = evecs[:, k].copy()
        j = int(np.argmax(np.abs(d)))
        if d[j] < 0:
            d = -d
        angle = float(np.degrees(np.arccos(min(1.0, abs(d[j])))))
        result.append((d, angle, float(evals[k] / total)))
    return result


def sample_surface(v: np.ndarray, f: np.ndarray, n: int, seed: int = 7) -> np.ndarray:
    """``n`` area-weighted random points on the surface (deterministic for a given seed)."""
    if len(f) == 0:
        return v[:n]
    p = v[f]
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    total = area.sum()
    if total <= 0:
        return p.reshape(-1, 3)[:n]
    idx = rng.choice(len(f), size=n, p=area / total)
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    a, b, c = 1 - r1, r1 * (1 - r2), r1 * r2
    return a[:, None] * p[idx, 0] + b[:, None] * p[idx, 1] + c[:, None] * p[idx, 2]


class AxisGrid:
    """Uniform grid over a triangle set, for ray queries along one world axis.

    ``axis=2`` answers "what is below this point"; the other axes are used to
    estimate how deep a point sits inside a solid.
    """

    def __init__(self, v: np.ndarray, f: np.ndarray, axis: int = 2, max_cells: int = 160):
        self.axis = axis
        ua, ub = (axis + 1) % 3, (axis + 2) % 3
        self.ua, self.ub = ua, ub
        tri = v[f]
        a, b = tri[:, :, ua], tri[:, :, ub]
        lo_a, hi_a = a.min(axis=1), a.max(axis=1)
        lo_b, hi_b = b.min(axis=1), b.max(axis=1)
        self.origin_a = float(lo_a.min())
        self.origin_b = float(lo_b.min())
        span_a = max(float(hi_a.max()) - self.origin_a, 1e-12)
        span_b = max(float(hi_b.max()) - self.origin_b, 1e-12)
        cell = float(np.sqrt(span_a * span_b / max(len(f) / 3.0, 1.0)))
        cell = max(cell, max(span_a, span_b) / max_cells, 1e-12)
        self.cell = cell
        self.na = int(np.ceil(span_a / cell)) + 1
        self.nb = int(np.ceil(span_b / cell)) + 1
        ca0 = np.clip(np.floor((lo_a - self.origin_a) / cell).astype(np.int64), 0, self.na - 1)
        ca1 = np.clip(np.floor((hi_a - self.origin_a) / cell).astype(np.int64), 0, self.na - 1)
        cb0 = np.clip(np.floor((lo_b - self.origin_b) / cell).astype(np.int64), 0, self.nb - 1)
        cb1 = np.clip(np.floor((hi_b - self.origin_b) / cell).astype(np.int64), 0, self.nb - 1)
        w = ca1 - ca0 + 1
        h = cb1 - cb0 + 1
        counts = w * h
        tri_idx = np.repeat(np.arange(len(f), dtype=np.int64), counts)
        starts = np.cumsum(counts) - counts
        offs = np.arange(int(counts.sum())) - np.repeat(starts, counts)
        key = (ca0[tri_idx] + offs % w[tri_idx]) * self.nb + (cb0[tri_idx] + offs // w[tri_idx])
        order = np.argsort(key, kind='stable')
        self.key = key[order]
        self.tri_idx = tri_idx[order]
        v0 = tri[:, 0]
        e1 = tri[:, 1] - v0
        e2 = tri[:, 2] - v0
        self.v0a, self.v0b, self.v0c = v0[:, ua], v0[:, ub], v0[:, axis]
        self.e1a, self.e1b, self.e1c = e1[:, ua], e1[:, ub], e1[:, axis]
        self.e2a, self.e2b, self.e2c = e2[:, ua], e2[:, ub], e2[:, axis]
        self.det = self.e1a * self.e2b - self.e1b * self.e2a
        scale = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
        self.usable = np.abs(self.det) > 1e-6 * np.maximum(scale, 1e-300)

    def hits(self, pa: np.ndarray, pb: np.ndarray, pc: np.ndarray):
        """Crossings of axis-parallel lines through (pa, pb): (query index, triangle index, coordinate)."""
        empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0))
        if len(pa) == 0 or len(self.key) == 0:
            return empty
        ca = np.clip(np.floor((pa - self.origin_a) / self.cell).astype(np.int64), 0, self.na - 1)
        cb = np.clip(np.floor((pb - self.origin_b) / self.cell).astype(np.int64), 0, self.nb - 1)
        qkey = ca * self.nb + cb
        left = np.searchsorted(self.key, qkey, 'left')
        right = np.searchsorted(self.key, qkey, 'right')
        cnt = right - left
        total = int(cnt.sum())
        if total == 0:
            return empty
        q = np.repeat(np.arange(len(pa), dtype=np.int64), cnt)
        starts = np.cumsum(cnt) - cnt
        offs = np.arange(total) - np.repeat(starts, cnt)
        t = self.tri_idx[np.repeat(left, cnt) + offs]
        keep = self.usable[t]
        q, t = q[keep], t[keep]
        qa = pa[q] - self.v0a[t]
        qb = pb[q] - self.v0b[t]
        det = self.det[t]
        s = (qa * self.e2b[t] - qb * self.e2a[t]) / det
        u = (self.e1a[t] * qb - self.e1b[t] * qa) / det
        inside = (s >= -1e-9) & (u >= -1e-9) & (s + u <= 1 + 1e-9)
        coord = self.v0c[t] + s * self.e1c[t] + u * self.e2c[t]
        return q[inside], t[inside], coord[inside]

    def _plane(self, pts: np.ndarray):
        return pts[:, self.ua], pts[:, self.ub], pts[:, self.axis]

    def below(self, pts: np.ndarray, tol: float):
        """Nearest surface at or below each point along the axis.

        Returns ``(distance, surface coordinate)``; the distance is ``inf``
        where there is nothing below.
        """
        dist = np.full(len(pts), np.inf)
        hz = np.full(len(pts), np.nan)
        pa, pb, pc = self._plane(pts)
        q, _, z = self.hits(pa, pb, pc)
        if len(q) == 0:
            return dist, hz
        d = pc[q] - z
        valid = d >= -tol
        q, z, d = q[valid], z[valid], np.maximum(d[valid], 0.0)
        np.minimum.at(dist, q, d)
        nearest = d <= dist[q] + 1e-12
        hz[q[nearest]] = z[nearest]
        return dist, hz

    def crossings_above(self, pts: np.ndarray) -> np.ndarray:
        """Number of surface crossings above each point (odd means inside a closed mesh)."""
        rng = np.random.default_rng(20260101)
        pa, pb, pc = self._plane(pts)
        jitter = rng.uniform(-1.0, 1.0, size=(len(pts), 2)) * (self.cell * 1e-6)
        q, _, z = self.hits(pa + jitter[:, 0], pb + jitter[:, 1], pc)
        counts = np.zeros(len(pts), dtype=np.int64)
        np.add.at(counts, q[z > pc[q]], 1)
        return counts

    def distance_to_surface(self, pts: np.ndarray, tol: float) -> np.ndarray:
        """Shortest distance to the surface along the axis, up or down."""
        down, _ = self.below(pts, tol)
        pa, pb, pc = self._plane(pts)
        q, _, z = self.hits(pa, pb, pc)
        up = np.full(len(pts), np.inf)
        above = z > pc[q]
        if above.any():
            np.minimum.at(up, q[above], z[above] - pc[q[above]])
        return np.minimum(down, up)


def exit_distance(grids: dict[int, AxisGrid], pts: np.ndarray, tol: float) -> np.ndarray:
    """Shortest distance from each point to the surface of a solid, along any world axis."""
    depth = np.full(len(pts), np.inf)
    for grid in grids.values():
        depth = np.minimum(depth, grid.distance_to_surface(pts, tol))
    return depth


# The six axis-aligned moves, in the order ``exit_moves`` returns them: +x, -x, +y, -y, +z, -z.
EXIT_DIRECTIONS = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                            [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])


def exit_moves(grids: dict[int, AxisGrid], pts: np.ndarray, tol: float) -> np.ndarray:
    """How far every point inside a solid must move along each axis direction to get out.

    Returns an array of shape (6, n) in the order of ``EXIT_DIRECTIONS``; ``inf`` where a ray
    meets no surface. Moving the whole object by the largest of a row clears the solid that way.
    """
    out = np.full((6, len(pts)), np.inf)
    for axis, grid in grids.items():
        down, _ = grid.below(pts, tol)
        pa, pb, pc = grid._plane(pts)
        q, _t, z = grid.hits(pa, pb, pc)
        up = np.full(len(pts), np.inf)
        above = z > pc[q]
        if above.any():
            np.minimum.at(up, q[above], z[above] - pc[q[above]])
        out[2 * axis] = up
        out[2 * axis + 1] = down
    return out
