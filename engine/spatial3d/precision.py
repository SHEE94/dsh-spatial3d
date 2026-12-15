"""Precise spatial probes: exact triangle tests, contact area, containment,
surface support, occlusion and joint sweeps.

The analyser answers "does anything float or intersect at all" by sampling the
distance field. This module answers the next tier of questions with real geometry:

  * BVH over triangles: an O(log n) acceleration for ray casts and AABB queries
  * exact triangle-triangle tests: which triangles actually cross, and an estimated
    overlapping volume (the penetration depth problem)
  * self-intersection inside one mesh
  * contact area between two parts (sampled on the surface, measured in units^2)
  * containment: is a part wholly inside another body
  * support on a height field (terrain), not only the z = 0 plane
  * tipping angle from the centre of mass and the support polygon
  * occlusion from a camera, and a camera stuck inside a part
  * joint sweep: rotate a limb over a range of angles and count collisions
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ['BVH', 'self_intersections', 'interference', 'contact_area', 'containment',
           'surface_support', 'occlusion', 'camera_inside', 'tipping_angle', 'joint_sweep',
           'coplanar_overlap', 'tolerance_report', 'mass_properties', 'collision_proxy',
           'clearance', 'passage', 'frame_collisions', 'convex_hull', 'convex_decomposition',
           'posed', 'sweep_frames', 'aperture', 'semantic_report']


# -- geometry helpers -----------------------------------------------------------------

def _arrays(mesh):
    """(vertices, faces) from a Mesh object or from a (v, f) tuple."""
    if isinstance(mesh, (tuple, list)):
        v, f = mesh
    else:
        v, f = mesh.v, mesh.f
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    return v, f


def _seg_tri(p, q, a, b, c, eps=1e-9):
    """Does segment p->q cross triangle (a,b,c)?"""
    d = q - p
    e1 = b - a
    e2 = c - a
    h = np.cross(d, e2)
    det = float(e1 @ h)
    if abs(det) < 1e-14:
        return False
    inv = 1.0 / det
    s = p - a
    u = inv * float(s @ h)
    if u < -eps or u > 1.0 + eps:
        return False
    qv = np.cross(s, e1)
    v = inv * float(d @ qv)
    if v < -eps or u + v > 1.0 + eps:
        return False
    t = inv * float(e2 @ qv)
    return -eps <= t <= 1.0 + eps


def _tri_tri(t1, t2):
    """Two triangles intersect when an edge of one pierces the other."""
    for i in range(3):
        if _seg_tri(t1[i], t1[(i + 1) % 3], t2[0], t2[1], t2[2]):
            return True
        if _seg_tri(t2[i], t2[(i + 1) % 3], t1[0], t1[1], t1[2]):
            return True
    return False


def _point_tri(p, a, b, c):
    """Closest distance from a point to a triangle (Ericson's region test)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(ab @ ap)
    d2 = float(ac @ ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(ap))
    bp = p - b
    d3 = float(ab @ bp)
    d4 = float(ac @ bp)
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(bp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return float(np.linalg.norm(p - (a + ab * v)))
    cp = p - c
    d5 = float(ab @ cp)
    d6 = float(ac @ cp)
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(cp))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return float(np.linalg.norm(p - (a + ac * w)))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return float(np.linalg.norm(p - (b + (c - b) * w)))
    denom = 1.0 / (va + vb + vc)
    return float(np.linalg.norm(p - (a + ab * (vb * denom) + ac * (vc * denom))))


def _ray_aabb(lo, hi, origin, direction):
    tmin, tmax = -1e30, 1e30
    for i in range(3):
        d = direction[i]
        if abs(d) < 1e-15:
            if origin[i] < lo[i] or origin[i] > hi[i]:
                return False
        else:
            a = (lo[i] - origin[i]) / d
            b = (hi[i] - origin[i]) / d
            if a > b:
                a, b = b, a
            tmin = max(tmin, a)
            tmax = min(tmax, b)
            if tmin > tmax:
                return False
    return True


class BVH:
    """A bounding-volume hierarchy over the triangles of one mesh."""

    def __init__(self, v, f, leaf_size: int = 8):
        self.v = np.asarray(v, dtype=np.float64)
        self.f = np.asarray(f, dtype=np.int64)
        self.tris = self.v[self.f]
        self.lo = self.tris.min(axis=1)
        self.hi = self.tris.max(axis=1)
        self.centre = self.tris.mean(axis=1)
        self.leaf_size = leaf_size
        self.nodes: list[dict] = []
        self.root = self._build(np.arange(len(self.f))) if len(self.f) else -1

    def _build(self, idx):
        lo = self.lo[idx].min(axis=0)
        hi = self.hi[idx].max(axis=0)
        node = {'lo': lo, 'hi': hi, 'left': -1, 'right': -1, 'idx': None}
        handle = len(self.nodes)
        self.nodes.append(node)
        if len(idx) <= self.leaf_size or np.allclose(lo, hi):
            node['idx'] = idx
            return handle
        axis = int(np.argmax(hi - lo))
        order = np.argsort(self.centre[idx, axis])
        mid = len(idx) // 2
        node['left'] = self._build(idx[order[:mid]])
        node['right'] = self._build(idx[order[mid:]])
        return handle

    def query(self, lo, hi):
        """Triangles whose bounding box overlaps the box (lo, hi)."""
        out = []
        if self.root < 0:
            return out
        stack = [self.root]
        while stack:
            nd = self.nodes[stack.pop()]
            if np.any(nd['lo'] > hi) or np.any(nd['hi'] < lo):
                continue
            if nd['idx'] is not None:
                out.extend(nd['idx'].tolist())
            else:
                stack.append(nd['left'])
                stack.append(nd['right'])
        return out

    def raycast(self, origin, direction, max_t: float = float('inf')):
        """Nearest hit along a ray -> (t, triangle index) or (None, None)."""
        if self.root < 0:
            return None, None
        origin = np.asarray(origin, dtype=np.float64)
        direction = np.asarray(direction, dtype=np.float64)
        best_t, best_i = max_t, None
        stack = [self.root]
        while stack:
            nd = self.nodes[stack.pop()]
            if not _ray_aabb(nd['lo'], nd['hi'], origin, direction):
                continue
            if nd['idx'] is None:
                stack.append(nd['left'])
                stack.append(nd['right'])
            else:
                for ti in nd['idx']:
                    a, b, c = self.tris[ti]
                    e1 = b - a
                    e2 = c - a
                    h = np.cross(direction, e2)
                    det = float(e1 @ h)
                    if abs(det) < 1e-14:
                        continue
                    inv = 1.0 / det
                    s = origin - a
                    u = inv * float(s @ h)
                    if u < -1e-9 or u > 1.0 + 1e-9:
                        continue
                    qv = np.cross(s, e1)
                    v = inv * float(direction @ qv)
                    if v < -1e-9 or u + v > 1.0 + 1e-9:
                        continue
                    t = inv * float(e2 @ qv)
                    if 1e-9 < t < best_t:
                        best_t, best_i = t, int(ti)
        return (best_t, best_i) if best_i is not None else (None, None)

    def ray_count(self, origin, direction):
        """How many triangles a ray hits (odd count means the point is inside)."""
        if self.root < 0:
            return 0
        origin = np.asarray(origin, dtype=np.float64)
        direction = np.asarray(direction, dtype=np.float64)
        count = 0
        stack = [self.root]
        while stack:
            nd = self.nodes[stack.pop()]
            if not _ray_aabb(nd['lo'], nd['hi'], origin, direction):
                continue
            if nd['idx'] is None:
                stack.append(nd['left'])
                stack.append(nd['right'])
            else:
                for ti in nd['idx']:
                    a, b, c = self.tris[ti]
                    e1 = b - a
                    e2 = c - a
                    h = np.cross(direction, e2)
                    det = float(e1 @ h)
                    if abs(det) < 1e-14:
                        continue
                    inv = 1.0 / det
                    s = origin - a
                    u = inv * float(s @ h)
                    if u < 0.0 or u > 1.0:
                        continue
                    qv = np.cross(s, e1)
                    v = inv * float(direction @ qv)
                    if v < 0.0 or u + v > 1.0:
                        continue
                    if inv * float(e2 @ qv) > 1e-9:
                        count += 1
        return count

    def nearest(self, point, max_dist: float = float('inf')):
        """Distance from a point to the closest triangle -> (distance, triangle)."""
        if self.root < 0:
            return max_dist, None
        point = np.asarray(point, dtype=np.float64)
        best, best_i = max_dist, None
        stack = [self.root]
        while stack:
            nd = self.nodes[stack.pop()]
            gap = nd['lo'] - point
            over = point - nd['hi']
            dx = np.maximum(np.maximum(gap, over), 0.0)
            if float(np.linalg.norm(dx)) > best:
                continue
            if nd['idx'] is None:
                stack.append(nd['left'])
                stack.append(nd['right'])
            else:
                for ti in nd['idx']:
                    dd = _point_tri(point, *self.tris[ti])
                    if dd < best:
                        best, best_i = dd, int(ti)
        return best, best_i


def _bvh(mesh):
    v, f = _arrays(mesh)
    return BVH(v, f)


def _intersections(ba: BVH, bb: BVH, limit: int = 200000) -> int:
    """Count the intersecting triangle pairs of two meshes through their BVHs."""
    if ba.root < 0 or bb.root < 0:
        return 0
    count = 0
    stack = [(ba.root, bb.root)]
    while stack:
        i, j = stack.pop()
        na, nb = ba.nodes[i], bb.nodes[j]
        if np.any(na['lo'] > nb['hi']) or np.any(nb['lo'] > na['hi']):
            continue
        if na['idx'] is not None and nb['idx'] is not None:
            for ti in na['idx']:
                t1 = ba.tris[ti]
                for tj in nb['idx']:
                    if _tri_tri(t1, bb.tris[tj]):
                        count += 1
                        if count >= limit:
                            return count
        elif na['idx'] is not None:
            stack.append((i, nb['left']))
            stack.append((i, nb['right']))
        elif nb['idx'] is not None:
            stack.append((na['left'], j))
            stack.append((na['right'], j))
        else:
            for ci in (na['left'], na['right']):
                for cj in (nb['left'], nb['right']):
                    stack.append((ci, cj))
    return count


def _points_inside(bvh: BVH, points) -> np.ndarray:
    """Which points are inside the (closed) mesh: odd ray crossings."""
    direction = np.array([0.5773502691896258, 0.5773502691896258, 0.5773502691896258])
    return np.array([bvh.ray_count(p, direction) % 2 == 1 for p in points], dtype=bool)


# -- the probes -----------------------------------------------------------------------

def self_intersections(mesh, limit: int = 500) -> dict:
    """Faces of the same mesh crossing each other (adjacent faces are skipped)."""
    v, f = _arrays(mesh)
    bvh = BVH(v, f)
    if bvh.root < 0:
        return {'count': 0, 'pairs': [], 'checked': 0}
    pairs = []
    stack = [(bvh.root, bvh.root)]
    while stack and len(pairs) < limit:
        i, j = stack.pop()
        if i > j:
            continue
        na, nb = bvh.nodes[i], bvh.nodes[j]
        if i != j and (np.any(na['lo'] > nb['hi']) or np.any(nb['lo'] > na['hi'])):
            continue
        if na['idx'] is not None and nb['idx'] is not None:
            for ti in na['idx']:
                for tj in nb['idx']:
                    if ti >= tj:
                        continue
                    if np.intersect1d(f[ti], f[tj]).size:
                        continue
                    if _tri_tri(bvh.tris[ti], bvh.tris[tj]):
                        pairs.append((int(ti), int(tj)))
                        if len(pairs) >= limit:
                            break
                if len(pairs) >= limit:
                    break
        elif na['idx'] is not None:
            stack.append((i, nb['left']))
            stack.append((i, nb['right']))
        elif nb['idx'] is not None:
            stack.append((na['left'], j))
            stack.append((na['right'], j))
        else:
            stack.append((na['left'], nb['left']))
            stack.append((na['left'], nb['right']))
            stack.append((na['right'], nb['left']))
            stack.append((na['right'], nb['right']))
    return {'count': len(pairs), 'pairs': pairs[:20], 'checked': int(len(f))}


def interference(mesh_a, mesh_b, samples: int = 3000, seed: int = 0) -> dict:
    """Do the surfaces actually cross (exact triangle test), and how big is the overlap.

    Returns the number of crossing triangle pairs and an estimate of the intersecting
    volume (Monte Carlo over the intersection of the bounding boxes).
    """
    va, fa = _arrays(mesh_a)
    vb, fb = _arrays(mesh_b)
    ba = BVH(va, fa)
    bb = BVH(vb, fb)
    pairs = _intersections(ba, bb)
    out = {'pairs': int(pairs), 'penetrating': pairs > 0, 'volume': 0.0, 'ratio': 0.0}
    if not pairs:
        return out
    lo = np.maximum(ba.lo.min(axis=0), bb.lo.min(axis=0))
    hi = np.minimum(ba.hi.max(axis=0), bb.hi.max(axis=0))
    span = hi - lo
    if np.any(span <= 0):
        return out
    rng = np.random.default_rng(seed)
    pts = lo + rng.random((samples, 3)) * span
    inside = _points_inside(ba, pts) & _points_inside(bb, pts)
    hits = int(inside.sum())
    volume = float(span.prod()) * hits / samples
    small = min(float(span.prod()), 1e-12)
    out['volume'] = round(volume, 6)
    out['ratio'] = round(volume / max(float(span.prod()), small), 4)
    out['samples_inside'] = hits
    p_inside = hits / float(samples)
    out['sigma'] = round(float(span.prod()) * math.sqrt(max(p_inside * (1.0 - p_inside), 0.0) / samples), 6)
    return out


def _surface_points(mesh, samples: int, rng, tol: float = 1e-12):
    v, f = _arrays(mesh)
    tris = v[f]
    a = tris[:, 0]
    e1 = tris[:, 1] - a
    e2 = tris[:, 2] - a
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    total = float(area.sum())
    if total <= tol:
        return np.zeros((0, 3)), 0.0
    choice = rng.choice(len(f), size=samples, p=area / total)
    u = rng.random(samples)
    w = rng.random(samples)
    over = u + w > 1.0
    u[over] = 1.0 - u[over]
    w[over] = 1.0 - w[over]
    pts = a[choice] + e1[choice] * u[:, None] + e2[choice] * w[:, None]
    return pts, total


def contact_area(mesh_a, mesh_b, tol: float | None = None, samples: int = 800, seed: int = 0) -> dict:
    """How much surface of A actually touches B (units^2), and where.

    Samples the surface of the smaller part and counts the area within ``tol`` of the
    other part. This turns "touching" into "touching on one square centimetre".
    """
    va, fa = _arrays(mesh_a)
    vb, fb = _arrays(mesh_b)
    ba = BVH(va, fa)
    bb = BVH(vb, fb)
    if tol is None:
        diag = float(np.linalg.norm(np.concatenate([va, vb]).max(0) - np.concatenate([va, vb]).min(0)))
        tol = diag / 1000.0
    rng = np.random.default_rng(seed)
    pts, total = _surface_points(mesh_a, samples, rng)
    if not len(pts):
        return {'area': 0.0, 'fraction': 0.0, 'centroid': None, 'tol': tol}
    touched = []
    for p in pts:
        d, hit = bb.nearest(p, max_dist=tol)
        if hit is not None:
            touched.append(p)
    if not touched:
        return {'area': 0.0, 'fraction': 0.0, 'centroid': None, 'tol': tol}
    area = total * len(touched) / samples
    centroid = np.mean(touched, axis=0).round(5).tolist()
    p_touch = len(touched) / float(samples)
    return {'area': round(area, 6), 'fraction': round(len(touched) / samples, 4),
            'centroid': centroid, 'tol': round(tol, 6),
            'sigma': round(total * math.sqrt(max(p_touch * (1.0 - p_touch), 0.0) / samples), 6)}


def containment(inner, outer, samples: int = 300, seed: int = 0) -> dict:
    """Is one part wholly inside another (a bearing inside a hub, a core inside a case)."""
    vi, fi = _arrays(inner)
    vo, fo = _arrays(outer)
    if np.any(vi.min(axis=0) < vo.min(axis=0) - 1e-6) or np.any(vi.max(axis=0) > vo.max(axis=0) + 1e-6):
        return {'contained': False, 'fraction': 0.0}
    rng = np.random.default_rng(seed)
    pts, total = _surface_points(inner, samples, rng)
    if not len(pts):
        return {'contained': False, 'fraction': 0.0}
    outer_bvh = BVH(vo, fo)
    inside = _points_inside(outer_bvh, pts)
    fraction = float(inside.mean()) if len(inside) else 0.0
    return {'contained': fraction > 0.995, 'fraction': round(fraction, 4)}


def surface_support(meshes, height=None, ground: float = 0.0, tol: float | None = None) -> dict:
    """Where does each part sit on a (possibly curved) surface.

    ``height(x, y) -> z`` is a height field (the terrain's surface_height); without it
    the floor is the plane z = ground. Returns, per part, the gap (positive = floats)
    and the deepest dip below the surface.
    """
    out = []
    for mesh in meshes:
        v = np.asarray(mesh.v if not isinstance(mesh, (tuple, list)) else mesh[0], dtype=float)
        if tol is None:
            diag = float(np.linalg.norm(v.max(0) - v.min(0)))
            tol = diag / 1000.0
        z = v[:, 2]
        if height is None:
            surf = np.full(len(v), float(ground))
        else:
            surf = np.array([float(height(float(p[0]), float(p[1]))) for p in v])
        delta = z - surf
        gap = float(delta.min())
        dip = float(np.max(surf - z)) if len(v) else 0.0
        state = 'grounded' if gap <= tol else 'floating'
        if dip > tol:
            state = 'sunk'
        out.append({'object': getattr(mesh, 'name', ''), 'state': state,
                    'gap': round(gap, 5), 'dip': round(dip, 5)})
    return {'objects': out}


def occlusion(meshes, camera, samples: int = 150, seed: int = 0) -> dict:
    """How much of each part is visible from a camera position (which parts are hidden?)."""
    camera = np.asarray(camera, dtype=np.float64)
    bvhs = [BVH(*_arrays(m)) for m in meshes]
    rng = np.random.default_rng(seed)
    out = []
    for index, mesh in enumerate(meshes):
        pts, total = _surface_points(mesh, samples, rng)
        if not len(pts):
            out.append({'object': getattr(mesh, 'name', ''), 'visible': 0.0})
            continue
        seen = 0
        for p in pts:
            d = camera - p
            dist = float(np.linalg.norm(d))
            if dist < 1e-9:
                continue
            d = d / dist
            start = p + d * 1e-6
            blocked = False
            for j, bvh in enumerate(bvhs):
                if j == index:
                    continue
                t, _hit = bvh.raycast(start, d, max_t=dist - 1e-6)
                if t is not None:
                    blocked = True
                    break
            if not blocked:
                seen += 1
        out.append({'object': getattr(mesh, 'name', ''), 'visible': round(seen / len(pts), 3)})
    return {'camera': [round(float(c), 4) for c in camera], 'objects': out}


def camera_inside(meshes, camera) -> list[str]:
    """Names of the parts the camera sits inside of (a classic framing bug)."""
    camera = np.asarray(camera, dtype=np.float64)
    names = []
    for mesh in meshes:
        bvh = BVH(*_arrays(mesh))
        if bvh.root < 0:
            continue
        if _points_inside(bvh, camera[None, :])[0]:
            names.append(getattr(mesh, 'name', ''))
    return names


def tipping_angle(mesh, ground: float | None = None) -> dict:
    """At what slope angle the part tips over (from its centre of mass and footprint)."""
    from .quality import _volume_centroid, _convex_hull

    v = np.asarray(mesh.v, dtype=np.float64)
    info = _volume_centroid(mesh)
    if info is None or len(v) < 4:
        return {'angle': None}
    centroid, volume = info
    bottom = float(v[:, 2].min()) if ground is None else float(ground)
    height = float(centroid[2]) - bottom
    if height <= 1e-9:
        return {'angle': None}
    span = float(v[:, 2].max() - bottom)
    band = max(span * 0.004, 1e-6)
    contact = v[v[:, 2] <= bottom + band]
    hull = _convex_hull(contact[:, :2])
    if len(hull) < 3:
        return {'angle': None}
    # distance from the centroid projection to the nearest hull edge
    px, py = float(centroid[0]), float(centroid[1])
    best = float('inf')
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        ex, ey = x2 - x1, y2 - y1
        length = math.hypot(ex, ey)
        if length < 1e-12:
            continue
        dist = abs(ex * (py - y1) - ey * (px - x1)) / length
        # only edges the centroid is inside of count
        best = min(best, dist)
    if best == float('inf'):
        return {'angle': None}
    angle = math.degrees(math.atan2(best, height))
    return {'angle': round(angle, 2), 'height': round(height, 4), 'margin': round(best, 4)}


def _clip_area(t1, t2, n):
    """Area of the overlap of two coplanar triangles (clip the first by the second)."""
    u = t1[1] - t1[0]
    length = float(np.linalg.norm(u))
    if length < 1e-12:
        return 0.0
    u = u / length
    v = np.cross(n, u)

    def to2d(tri):
        return [(float(p @ u), float(p @ v)) for p in tri]

    subject = to2d(t1)
    clip = to2d(t2)

    # ensure the clip triangle is counter-clockwise
    def signed2(poly):
        return sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                   for i in range(len(poly)))

    if signed2(clip) < 0:
        clip = clip[::-1]
    for i in range(3):
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % 3]
        out = []
        if not subject:
            break
        for j, (px, py) in enumerate(subject):
            qx, qy = subject[(j + 1) % len(subject)]
            sp = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            sq = (bx - ax) * (qy - ay) - (by - ay) * (qx - ax)
            if sp >= 0:
                out.append((px, py))
            if (sp > 0 > sq) or (sq > 0 > sp):
                t = sp / (sp - sq)
                out.append((px + (qx - px) * t, py + (qy - py) * t))
        subject = out
    if len(subject) < 3:
        return 0.0
    return abs(signed2(subject)) / 2.0


def coplanar_overlap(mesh_a, mesh_b, tol: float | None = None) -> dict:
    """Same-facing coplanar triangles of two parts: exact z-fighting area (units^2).

    Faces that share a plane with the same normal overlap on screen and flicker.
    Face-to-face contact (opposite normals) is fine and is not counted.
    """
    va, fa = _arrays(mesh_a)
    vb, fb = _arrays(mesh_b)
    if tol is None:
        diag = float(np.linalg.norm(np.concatenate([va, vb]).max(0) - np.concatenate([va, vb]).min(0)))
        tol = max(diag / 1000.0, 1e-6)
    bb = BVH(vb, fb)
    total, pairs = 0.0, 0
    for ti in range(len(fa)):
        t1 = va[fa[ti]]
        n1 = np.cross(t1[1] - t1[0], t1[2] - t1[0])
        a1 = float(np.linalg.norm(n1)) / 2.0
        if a1 < 1e-12:
            continue
        n1 = n1 / (2.0 * a1)
        for tj in bb.query(t1.min(0) - tol, t1.max(0) + tol):
            t2 = vb[fb[tj]]
            n2 = np.cross(t2[1] - t2[0], t2[2] - t2[0])
            a2 = float(np.linalg.norm(n2)) / 2.0
            if a2 < 1e-12:
                continue
            n2 = n2 / (2.0 * a2)
            if float(n1 @ n2) < 1.0 - 1e-6:      # same facing only
                continue
            d = float(n1 @ t1[0])
            if float(np.abs(t2 @ n1 - d).max()) > tol:
                continue
            area = _clip_area(t1, t2, n1)
            if area > tol * tol:
                total += area
                pairs += 1
    return {'pairs': pairs, 'area': round(total, 6)}


def tolerance_report(meshes, unit_name: str = 'm', limit: float = 0.02) -> dict:
    """What the analyser's relative tolerance means in absolute units.

    ``tolerance = diagonal / 1000`` is relative, so on a 30 m scene it is 3-4 cm: two
    parts with a 3 cm gap count as touching. This reports the absolute number, and
    flags when it is coarser than ``limit`` (0.02 m by default).
    """
    vs = np.vstack([np.asarray((m[0] if isinstance(m, (tuple, list)) else m.v), float) for m in meshes])
    diag = float(np.linalg.norm(vs.max(0) - vs.min(0)))
    tol = diag / 1000.0
    return {'diagonal': round(diag, 4), 'tolerance': round(tol, 5), 'unit': unit_name,
            'coarse': bool(tol > limit), 'limit': limit}


def mass_properties(mesh, density: float = 1.0) -> dict:
    """Volume, mass, centre of mass and the inertia tensor of a closed mesh.

    Tetrahedra from the origin: the signed volume, the second moment integral
    ∫ x xᵀ dV, then the tensor about the centre of mass. For a 1 m cube it gives
    mass 1 and 1/6 on every diagonal.
    """
    v, f = _arrays(mesh)
    tris = v[f].astype(np.float64)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    six = np.einsum('ij,ij->i', a, np.cross(b, c))
    vol = float(six.sum()) / 6.0
    if abs(vol) < 1e-12:
        return {'volume': 0.0, 'mass': 0.0, 'centroid': None, 'inertia': None}
    s = a + b + c
    tet = six / 6.0
    C = np.zeros((3, 3))
    for i in range(len(tris)):
        C += tet[i] / 20.0 * (np.outer(a[i], a[i]) + np.outer(b[i], b[i])
                              + np.outer(c[i], c[i]) + np.outer(s[i], s[i]))
    centroid = (tet[:, None] * (s / 4.0)).sum(axis=0) / vol
    Cc = C - vol * np.outer(centroid, centroid)
    inertia = (np.trace(Cc) * np.eye(3) - Cc) * density
    overall = float(np.linalg.det(inertia))
    principal = np.linalg.eigvalsh(inertia) if overall >= -1e-12 else np.linalg.eigvalsh(inertia)
    mass = abs(vol) * density
    return {'volume': round(abs(vol), 6), 'mass': round(mass, 6), 'centroid': centroid.round(5).tolist(),
            'inertia': [[round(float(x), 6) for x in row] for row in inertia],
            'principal': [round(float(x), 6) for x in np.sort(np.abs(principal))],
            'density': density}


def collision_proxy(mesh, cells: int = 8) -> dict:
    """A cheap collision proxy for physics: the solid part of the mesh cut into boxes.

    Voxelize the bounding box (the longest side split into ``cells``), keep the cells
    whose centre is inside the mesh, then merge runs along x. Boxes are convex, so the
    result is a compound box collider — far cheaper than a triangle mesh.
    """
    v, f = _arrays(mesh)
    bvh = BVH(v, f)
    if bvh.root < 0:
        return {'boxes': [], 'count': 0}
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    size = hi - lo
    step = float(size.max()) / max(int(cells), 1)
    if step <= 0:
        return {'boxes': [], 'count': 0}
    dims = np.maximum(np.ceil(size / step).astype(int), 1)
    nx, ny, nz = (int(d) for d in dims)
    occ = np.zeros((nx, ny, nz), dtype=bool)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                p = lo + (np.array([i + 0.5, j + 0.5, k + 0.5]) * step)
                if bvh.ray_count(p, np.array([1.0, 0.0001, 0.00007])) % 2 == 1:
                    occ[i, j, k] = True
    boxes = []
    for j in range(ny):
        for k in range(nz):
            i = 0
            while i < nx:
                if not occ[i, j, k]:
                    i += 1
                    continue
                start = i
                while i < nx and occ[i, j, k]:
                    i += 1
                boxes.append({
                    'lo': [round(float(lo[0] + start * step), 5), round(float(lo[1] + j * step), 5),
                           round(float(lo[2] + k * step), 5)],
                    'hi': [round(float(lo[0] + i * step), 5), round(float(lo[1] + (j + 1) * step), 5),
                           round(float(lo[2] + (k + 1) * step), 5)],
                })
    volume = sum((box['hi'][0] - box['lo'][0]) * (box['hi'][1] - box['lo'][1]) * (box['hi'][2] - box['lo'][2])
                 for box in boxes)
    return {'boxes': boxes, 'count': len(boxes), 'cells': [nx, ny, nz], 'volume': round(volume, 5)}


def clearance(meshes, a, b, samples: int = 64) -> dict:
    """The nearest surface distance along a line (a doorway, a walkway, a grip gap)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    bvhs = [BVH(*_arrays(m)) for m in meshes]
    best = float('inf')
    where = None
    for s in np.linspace(0.0, 1.0, int(samples) + 1):
        p = a + (b - a) * s
        for bvh in bvhs:
            if bvh.root < 0:
                continue
            d, hit = bvh.nearest(p, max_dist=best)
            if hit is not None and d < best:
                best, where = float(d), p.copy()
    if where is None:
        return {'distance': None, 'at': None, 'clear': None}
    return {'distance': round(best, 5), 'at': where.round(4).tolist()}


def passage(meshes, a, b, radius: float, samples: int = 64) -> dict:
    """Can a body of this radius pass along the line a -> b (door, corridor, grip)?"""
    got = clearance(meshes, a, b, samples=samples)
    if got['distance'] is None:
        return {'clear': True, 'distance': None, 'radius': radius}
    return {'clear': bool(got['distance'] >= radius), 'distance': got['distance'],
            'radius': radius, 'at': got['at']}


def frame_collisions(frames) -> dict:
    """Collisions frame by frame for an animation.

    ``frames`` is a list of poses; each pose is a list of parts (same order each frame).
    Every pair of parts is tested with the exact triangle predicate per frame.
    """
    report = []
    for index, meshes in enumerate(frames):
        bvhs = [BVH(*_arrays(m)) for m in meshes]
        names = [str(getattr(m, 'name', i)) for i, m in enumerate(meshes)]
        hits = []
        for i in range(len(meshes)):
            for j in range(i + 1, len(meshes)):
                n = _intersections(bvhs[i], bvhs[j])
                if n:
                    hits.append({'a': names[i], 'b': names[j], 'pairs': int(n)})
        report.append({'frame': index, 'hits': hits})
    return {'frames': report, 'colliding': any(item['hits'] for item in report),
            'colliding_frames': [item['frame'] for item in report if item['hits']]}


def convex_hull(points):
    """3-D convex hull of a point cloud (incremental), returns vertices, faces, volume."""
    pts = np.unique(np.round(np.asarray(points, dtype=np.float64), 9), axis=0)
    if len(pts) < 4:
        return {'vertices': pts, 'faces': [], 'volume': 0.0}
    i0 = int(np.argmin(pts[:, 0]))
    d = np.linalg.norm(pts - pts[i0], axis=1)
    i1 = int(np.argmax(d))
    if d[i1] < 1e-12:
        return {'vertices': pts, 'faces': [], 'volume': 0.0}
    line = pts[i1] - pts[i0]
    cross = np.cross(pts - pts[i0], line)
    d2 = np.linalg.norm(cross, axis=1) / (np.linalg.norm(line) or 1.0)
    i2 = int(np.argmax(d2))
    normal = np.cross(pts[i1] - pts[i0], pts[i2] - pts[i0])
    length = float(np.linalg.norm(normal))
    if length < 1e-12:
        return {'vertices': pts, 'faces': [], 'volume': 0.0}
    normal /= length
    d3 = np.abs((pts - pts[i0]) @ normal)
    i3 = int(np.argmax(d3))
    if d3[i3] < 1e-12:
        return {'vertices': pts, 'faces': [], 'volume': 0.0}
    ids = [i0, i1, i2, i3]
    faces = []
    for missing in range(4):
        tri = [ids[k] for k in range(4) if k != missing]
        a, b, c = pts[tri[0]], pts[tri[1]], pts[tri[2]]
        if float(np.dot(np.cross(b - a, c - a), pts[ids[missing]] - a)) > 0:
            tri = [tri[0], tri[2], tri[1]]
        faces.append(tuple(tri))
    initial = set(ids)
    for pi in range(len(pts)):
        if pi in initial:
            continue
        p = pts[pi]
        visible = []
        for fi, (a, b, c) in enumerate(faces):
            if float(np.dot(np.cross(pts[b] - pts[a], pts[c] - pts[a]), p - pts[a])) > 1e-12:
                visible.append(fi)
        if not visible:
            continue
        visible_set = set(visible)
        edges = {}
        for fi in visible:
            a, b, c = faces[fi]
            for u, v in ((a, b), (b, c), (c, a)):
                edges[(u, v)] = edges.get((u, v), 0) + 1
        boundary = []
        for (u, v) in edges:
            if (v, u) not in edges and edges[(u, v)] == 1:
                boundary.append((u, v))
        faces = [face for fi, face in enumerate(faces) if fi not in visible_set]
        for (u, v) in boundary:
            faces.append((u, v, pi))
    faces = [tuple(int(x) for x in face) for face in faces]
    if not faces:
        return {'vertices': pts, 'faces': [], 'volume': 0.0}
    volume = 0.0
    for a, b, c in faces:
        volume += float(np.dot(pts[a], np.cross(pts[b], pts[c]))) / 6.0
    if volume < 0:
        faces = [(a, c, b) for a, b, c in faces]
        volume = -volume
    return {'vertices': pts.round(5).tolist(), 'faces': faces, 'volume': round(volume, 6)}


def convex_decomposition(mesh, max_parts: int = 4, samples: int = 1200, seed: int = 0) -> dict:
    """Approximate convex decomposition: cluster surface points, hull each cluster.

    Each piece is a real convex hull (incremental 3D hull, no scipy). The sum of the
    hull volumes is compared with the mesh volume: 1.0 means the pieces are tight.
    """
    v, f = _arrays(mesh)
    rng = np.random.default_rng(seed)
    pts, total = _surface_points(mesh, samples, rng)
    if not len(pts):
        return {'parts': [], 'count': 0, 'solidity': None}
    volume = abs(float(np.einsum('ij,ij->i', v[f][:, 0], np.cross(v[f][:, 1], v[f][:, 2])).sum())) / 6.0
    k = max(1, min(int(max_parts), len(pts)))
    centres = pts[rng.choice(len(pts), k, replace=False)].copy()
    for _ in range(12):
        d = ((pts[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        for i in range(k):
            got = labels == i
            if got.any():
                centres[i] = pts[got].mean(axis=0)
    parts = []
    for i in range(k):
        got = labels == i
        if int(got.sum()) < 4:
            continue
        hull = convex_hull(pts[got])
        if hull['volume'] <= 0:
            continue
        parts.append({'volume': hull['volume'], 'vertices': hull['vertices'], 'faces': hull['faces']})
    hull_sum = sum(p['volume'] for p in parts)
    return {'parts': parts, 'count': len(parts), 'volume': round(volume, 6),
            'hull_volume': round(hull_sum, 6),
            'solidity': round(volume / hull_sum, 4) if hull_sum > 0 else None}


def posed(mesh, pivot=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), deg: float = 0.0):
    """A copy of the mesh rotated by ``deg`` around a pivot (for building animation frames)."""
    from types import SimpleNamespace

    v, f = _arrays(mesh)
    pivot = np.asarray(pivot, dtype=np.float64)
    k = np.asarray(axis, dtype=np.float64)
    k = k / (np.linalg.norm(k) or 1.0)
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    d = v - pivot
    rv = pivot + d * c + np.cross(k, d) * s + np.outer(d @ k, k) * (1.0 - c)
    return SimpleNamespace(name=str(getattr(mesh, 'name', 'part')), v=rv, f=f)


def sweep_frames(meshes, moving, pivot, axis, angles):
    """A list of posed frames for ``frame_collisions``: only the ``moving`` indices rotate."""
    moving_set = set(moving)
    frames = []
    for angle in angles:
        frame = []
        for index, mesh in enumerate(meshes):
            frame.append(posed(mesh, pivot, axis, angle) if index in moving_set else mesh)
        frames.append(frame)
    return frames


def aperture(meshes, point, normal, span: float | None = None, cells: int = 48) -> dict:
    """Largest inscribed radius of an opening (doorway, window, corridor mouth).

    Cuts a grid through the plane at ``point`` with normal ``normal``. A cell is open
    when a ray along the normal from there hits nothing. The largest distance from an
    open cell to a blocked one is the radius of the biggest ball that can pass.
    """
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / (np.linalg.norm(normal) or 1.0)
    point = np.asarray(point, dtype=np.float64)
    bvhs = [BVH(*_arrays(m)) for m in meshes]
    if span is None:
        vs = np.vstack([_arrays(m)[0] for m in meshes])
        span = float(np.linalg.norm(vs.max(0) - vs.min(0))) * 0.55
    helper = np.array([1.0, 0.0, 0.0]) if abs(normal[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    u = np.cross(normal, helper)
    u = u / (np.linalg.norm(u) or 1.0)
    v = np.cross(normal, u)
    step = 2.0 * span / (cells - 1)
    blocked = np.zeros((cells, cells), dtype=bool)
    for i, x in enumerate(np.linspace(-span, span, cells)):
        for j, y in enumerate(np.linspace(-span, span, cells)):
            p = point + u * x + v * y
            hit = False
            for bvh in bvhs:
                t, _tri = bvh.raycast(p, normal)
                if t is not None:
                    hit = True
                    break
            blocked[i, j] = hit
    free = ~blocked
    if not free.any():
        return {'radius': 0.0, 'center': point.round(4).tolist(), 'open': 0.0, 'blocked': True}
    if blocked.any():
        bi, bj = np.where(blocked)
        fi, fj = np.where(free)
        best_at = None
        for i, j in zip(fi, fj):
            d = float(np.sqrt(((bi - i) ** 2 + (bj - j) ** 2)).min()) * step
            if d > 0 and (best_at is None or d > best_at[0]):
                best_at = (d, i, j)
        if best_at is None:
            return {'radius': 0.0, 'center': point.round(4).tolist(), 'open': 0.0, 'blocked': True}
        i, j = best_at[1], best_at[2]
        x, y = -span + i * step, -span + j * step
        centre = point + u * x + v * y
        return {'radius': round(float(best_at[0]), 4), 'center': centre.round(4).tolist(),
                'open': round(float(free.mean()), 3), 'blocked': False}
    return {'radius': round(span, 4), 'center': point.round(4).tolist(), 'open': 1.0, 'blocked': False}


def semantic_report(meshes, person: float = 0.3) -> dict:
    """Name-driven checks: a part called door/gate must let a person through; a part
    called walkway/corridor must have that much clearance along its length."""
    findings = []
    for mesh in meshes:
        name = str(getattr(mesh, 'name', '')).lower()
        v = np.asarray(mesh.v, dtype=np.float64)
        if len(v) == 0:
            continue
        extent = v.max(0) - v.min(0)
        if any(word in name for word in ('door', 'gate', '门')):
            axis = int(np.argmin(extent))
            normal = np.zeros(3)
            normal[axis] = 1.0
            centre = (v.min(0) + v.max(0)) / 2.0
            span = float(min(extent[(axis + 1) % 3], extent[(axis + 2) % 3])) * 0.48
            got = aperture(meshes, centre, normal, span=span)
            if got['radius'] < person:
                findings.append({'object': str(getattr(mesh, 'name', '')), 'issue': 'door_too_narrow',
                                 'detail': f'opening radius {got["radius"]:.2f} is under {person}'})
            else:
                findings.append({'object': str(getattr(mesh, 'name', '')), 'issue': 'door_ok',
                                 'detail': f'opening radius {got["radius"]:.2f}'})
        elif any(word in name for word in ('walkway', 'corridor', 'path', '过道', '走道')):
            axis = int(np.argmax(extent))
            a = v.mean(0)
            b = a.copy()
            b[axis] = v[:, axis].max()
            a[axis] = v[:, axis].min()
            others = [m for m in meshes if m is not mesh]
            got = clearance(others, a, b)
            if got['distance'] is not None and got['distance'] < person:
                findings.append({'object': str(getattr(mesh, 'name', '')), 'issue': 'walkway_narrow',
                                 'detail': f'clearance {got["distance"]:.2f} along the path is under {person}'})
    return {'findings': findings}


def joint_sweep(rotating, static, pivot, axis, angles) -> dict:
    """Rotate a limb around a pivot over a range of angles and count real collisions.

    ``rotating`` and ``static`` are lists of meshes; ``angles`` are degrees. Each step
    rotates the limb vertices (Rodrigues) and tests its triangles against the static
    ones with the exact predicate. Returns which angles collide and how many pairs.
    """
    pivot = np.asarray(pivot, dtype=np.float64)
    k = np.asarray(axis, dtype=np.float64)
    k = k / (np.linalg.norm(k) or 1.0)
    rot_v = [_arrays(m) for m in rotating]
    static_bvhs = [BVH(*_arrays(m)) for m in static]
    hits = []
    for angle in angles:
        a = math.radians(float(angle))
        c, s = math.cos(a), math.sin(a)
        outer = None
        for v, f in rot_v:
            d = v - pivot
            rv = pivot + d * c + np.cross(k, d) * s + np.outer(d @ k, k) * (1.0 - c)
            bvh_rot = BVH(rv, f)
            for bvh_static in static_bvhs:
                n = _intersections(bvh_rot, bvh_static)
                if n:
                    outer = (outer or 0) + n
        hits.append({'angle': float(angle), 'pairs': int(outer or 0)})
    return {'sweep': hits, 'collides': any(h['pairs'] for h in hits)}
