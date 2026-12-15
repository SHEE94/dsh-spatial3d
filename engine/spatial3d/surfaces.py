"""Freeform surfaces, quick: interpolation through a grid of control points.

A sculpted shape — a car hood, a shell, a sail — is a surface through control points,
not a stack of boxes. ``surface(grid)`` takes a (rows, cols, 3) array of points and
returns a smooth mesh (Catmull-Rom in both directions); ``solidify`` gives it thickness
so it becomes a closed solid that the analyser and the renderer accept.

    from spatial3d import surfaces as sf, kit as k
    s = k.Scene()
    grid = [[(x, y, 0.3 * math.sin(x) * math.cos(y)) for x in ...] for y in ...]
    hood = sf.surface(grid, res=8, name='hood', color='#8899aa')
    hood = sf.solidify(hood, 0.02, name='hood')
    k.finish(s.add(hood), s.material('paint', 'carpaint', '#8899aa'))
"""
from __future__ import annotations

import numpy as np

from .scene import Mesh

__all__ = ['catmull_rom', 'surface', 'solidify', 'loft', 'vertex_normals', 'surface_area',
           'surface_position']


def catmull_rom(points, closed: bool = False, per_segment: int = 8) -> np.ndarray:
    """A smooth curve through the points (Catmull-Rom, so it passes through every one)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n < 2:
        return pts.copy()
    per = max(2, int(per_segment))
    if n == 2:
        ts = np.linspace(0.0, 1.0, per + 1)
        return pts[0] * (1 - ts)[:, None] + pts[1] * ts[:, None]
    out = []
    stops = n if closed else n - 1
    for i in range(stops):
        p0 = pts[(i - 1) % n] if closed else pts[max(i - 1, 0)]
        p1 = pts[i % n]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n] if closed else pts[min(i + 2, n - 1)]
        ts = np.linspace(0.0, 1.0, per, endpoint=False)[:, None]
        t2 = ts * ts
        t3 = t2 * ts
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * ts + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(pts[-1][None, :])
    return np.vstack(out)


def surface(grid, res: int = 8, closed_u: bool = False, closed_v: bool = False,
            name: str = 'surface', color=None) -> Mesh:
    """A smooth surface through a grid of points (rows x cols x 3).

    ``res`` is the number of samples per control segment in each direction.
    """
    grid = np.asarray(grid, dtype=np.float64)
    if grid.ndim != 3 or grid.shape[2] != 3:
        raise ValueError('grid must be (rows, cols, 3)')
    rows, cols = grid.shape[:2]
    if rows < 2 or cols < 2:
        raise ValueError('a surface needs at least 2 x 2 control points')
    along_v = np.array([catmull_rom(grid[i], closed=closed_v, per_segment=res) for i in range(rows)])
    new_cols = along_v.shape[1]
    columns = [catmull_rom(along_v[:, j, :], closed=closed_u, per_segment=res) for j in range(new_cols)]
    g = np.stack(columns, axis=1)
    nu, nv = g.shape[0], g.shape[1]
    v = g.reshape(-1, 3)
    faces = []
    for i in range(nu if closed_u else nu - 1):
        i2 = (i + 1) % nu
        for j in range(nv if closed_v else nv - 1):
            j2 = (j + 1) % nv
            a = i * nv + j
            b = i * nv + j2
            c = i2 * nv + j2
            d = i2 * nv + j
            faces.append((a, b, c))
            faces.append((a, c, d))
    return Mesh(v, np.asarray(faces, dtype=np.int64), name, color=color)


def vertex_normals(mesh) -> np.ndarray:
    """Area-weighted vertex normals of a mesh (normalised)."""
    v = np.asarray(mesh.v, dtype=np.float64)
    f = np.asarray(mesh.f)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    face_n = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], face_n)
    length = np.linalg.norm(n, axis=1)
    return n / np.maximum(length, 1e-12)[:, None]


def solidify(mesh, thickness: float, name: str | None = None, color=None) -> Mesh:
    """Give a surface thickness: offset copies and side walls at the open boundary."""
    v = np.asarray(mesh.v, dtype=np.float64)
    f = np.asarray(mesh.f)
    n = vertex_normals(mesh)
    half = float(thickness) / 2.0
    top = v + n * half
    bottom = v - n * half
    total = len(v)
    wall = []
    edges = {}
    for tri in f:
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            key = (min(a, b), max(a, b))
            edges.setdefault(key, []).append((a, b))
    for key, uses in edges.items():
        if len(uses) != 1:
            continue
        a, b = uses[0]
        wall.append((a, b + total, b))
        wall.append((a, a + total, b + total))
    faces = np.vstack([f, f[:, ::-1] + total, np.asarray(wall, dtype=np.int64)]) if wall else \
        np.vstack([f, f[:, ::-1] + total])
    solid = Mesh(np.vstack([top, bottom]), faces, name or mesh.name, color=color if color is not None else mesh.color)
    try:
        from .kit import _positive_volume
        solid = _positive_volume(solid)
    except Exception:
        pass
    return solid


def loft(curves, res: int = 8, closed: bool = False, name: str = 'loft', color=None) -> Mesh:
    """A surface ruled through a list of section curves (each an (n, 3) array).

    With ``closed=True`` each section is a closed ring and the result is a tube.
    """
    curves = [np.asarray(c, dtype=np.float64).reshape(-1, 3) for c in curves]
    if len(curves) < 2:
        raise ValueError('loft needs at least two sections')
    count = len(curves[0])
    if any(len(c) != count for c in curves):
        raise ValueError('all sections of a loft need the same number of points')
    return surface(np.stack(curves), res=res, closed_v=closed, name=name, color=color)


def surface_area(mesh) -> float:
    """Area of the triangles of a mesh (works for open surfaces too)."""
    v = np.asarray(mesh.v, dtype=np.float64)
    f = np.asarray(mesh.f)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def surface_position(mesh, others=(), ground: float = 0.0) -> dict:
    """Where a surface sits in space: bounding box, height over the ground, nearest
    neighbour among ``others`` and any overlap — a quick "is it where I meant" check.
    """
    from . import precision

    v = np.asarray(mesh.v, dtype=np.float64)
    lo, hi = v.min(axis=0), v.max(axis=0)
    answer = {
        'name': str(getattr(mesh, 'name', '')),
        'centre': ((lo + hi) / 2.0).round(4).tolist(),
        'min': lo.round(4).tolist(), 'max': hi.round(4).tolist(),
        'size': (hi - lo).round(4).tolist(),
        'ground_gap': round(float(lo[2] - ground), 5),
        'area': round(surface_area(mesh), 5),
        'nearest': None, 'overlaps': [],
    }
    if others:
        nearest = None
        step = max(1, len(v) // 120)
        sample = v[::step]
        diag = float(np.linalg.norm(hi - lo))
        for other in others:
            ov = np.asarray(other.v, dtype=np.float64)
            bvh = precision.BVH(ov, np.asarray(other.f))
            best = float('inf')
            for point in sample:
                d, hit = bvh.nearest(point, max_dist=best)
                if hit is not None and d < best:
                    best = float(d)
            if best == float('inf'):
                best = float(np.linalg.norm(
                    np.maximum(np.maximum(ov.min(0) - hi, lo - ov.max(0)), 0.0)))
            name = str(getattr(other, 'name', ''))
            if nearest is None or best < nearest[1]:
                nearest = (name, best)
            if best < 0.25 * diag:
                hits = precision.interference(mesh, other, samples=600)
                if hits['pairs']:
                    answer['overlaps'].append(name)
        if nearest is not None:
            answer['nearest'] = {'object': nearest[0], 'gap': round(nearest[1], 5)}
    return answer
