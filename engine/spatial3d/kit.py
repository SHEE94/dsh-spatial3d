"""A small procedural modelling kit.

Primitives are watertight, consistently wound and outward-facing, so a model
built from them passes the topology checks unless something is wrong with the
placement. Everything is Z-up: the ground is z = 0, and ``pos`` names where the
anchor of a primitive goes (``anchor='bottom'`` by default, so ``pos=(x, y, 0)``
puts a solid on the ground without computing half its height).

    from spatial3d import kit as k
    s = k.Scene()
    s.add(k.box((1.2, 0.8, 0.04), pos=(0, 0, 0.70), name='top', color='#8b5a2b'))
    scene = s
"""
from __future__ import annotations

import numpy as np

from .io import save as _save
from .looks import STYLES
from .materials import KINDS, normalize as _normalize_material
from .scene import DEFAULT_PALETTE, Mesh, Scene as _Scene, rgb

PALETTES = {
    'warm-wood': ['#8b5a2b', '#c49a6c', '#e6d3b3', '#3f2a1d', '#d9a441'],
    'nordic': ['#f2efe9', '#d8d2c5', '#9aa5a8', '#4a5a5e', '#e0a96d'],
    'terracotta': ['#c8553d', '#e07a5f', '#f2cc8f', '#3d405b', '#81b29a'],
    'forest': ['#2f5d50', '#5b8c5a', '#a3c9a8', '#e7f0d8', '#d4a373'],
    'ocean': ['#1d3557', '#457b9d', '#a8dadc', '#f1faee', '#e63946'],
    'pastel': ['#f7b7a3', '#f9dcc4', '#fde2e4', '#cdeac0', '#b5ead7'],
    'mono-blue': ['#0b2545', '#134074', '#8da9c4', '#eef4ed', '#f2a65a'],
    'neon': ['#0d0221', '#261447', '#ff007f', '#00f5d4', '#fee440'],
    'grayscale': ['#1a1a1a', '#4d4d4d', '#8c8c8c', '#c9c9c9', '#f2f2f2'],
}


def palette(name: str) -> list[np.ndarray]:
    """A curated five-colour palette by name; see ``PALETTES`` for the names."""
    return [rgb(c) for c in PALETTES[name]]


def _anchor(v: np.ndarray, pos, anchor: str) -> np.ndarray:
    lo, hi = v.min(axis=0), v.max(axis=0)
    mid = 0.5 * (lo + hi)
    if anchor == 'bottom':
        base = np.array([mid[0], mid[1], lo[2]])
    elif anchor == 'top':
        base = np.array([mid[0], mid[1], hi[2]])
    elif anchor == 'center':
        base = mid
    elif anchor == 'origin':
        base = np.zeros(3)
    else:
        raise ValueError("anchor must be 'bottom', 'top', 'center' or 'origin'")
    return v - base + np.asarray(pos, dtype=np.float64).reshape(3)


def _outward(v: np.ndarray, f: list, center: np.ndarray) -> np.ndarray:
    """Flip triangles of a convex solid so that every normal points away from ``center``."""
    faces = np.asarray(f, dtype=np.int64).reshape(-1, 3)
    p = v[faces]
    normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    facing = np.einsum('ij,ij->i', normals, p.mean(axis=1) - center)
    faces[facing < 0] = faces[facing < 0][:, ::-1]
    return faces


def _positive_volume(mesh: Mesh) -> Mesh:
    """Flip a closed, consistently wound solid whose volume comes out negative."""
    if mesh.signed_volume() < 0:
        mesh.flip()
    return mesh


def box(size, pos=(0, 0, 0), anchor: str = 'bottom', name: str = 'box', color=None) -> Mesh:
    """Axis-aligned box of ``size=(x, y, z)``."""
    sx, sy, sz = (float(s) for s in size)
    if min(sx, sy, sz) <= 0:
        raise ValueError('box size must be positive')
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    v = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                  [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], dtype=np.float64)
    f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return Mesh(_anchor(v, pos, anchor), _outward(v, f, np.zeros(3)), name, color=color)


def bevel_box(size, bevel: float = 0.02, pos=(0, 0, 0), anchor: str = 'bottom', name: str = 'bevel_box', color=None) -> Mesh:
    """Box with chamfered edges and corners; catches light far better than a plain box."""
    sx, sy, sz = (float(s) for s in size)
    b = float(bevel)
    if min(sx, sy, sz) <= 0:
        raise ValueError('box size must be positive')
    if b <= 0 or b >= 0.5 * min(sx, sy, sz):
        raise ValueError('bevel must be positive and smaller than half the shortest side')
    h = np.array([sx / 2, sy / 2, sz / 2])
    verts: list[list[float]] = []
    index: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    for sx_ in (-1, 1):
        for sy_ in (-1, 1):
            for sz_ in (-1, 1):
                signs = (sx_, sy_, sz_)
                ids = []
                for axis in range(3):
                    p = [signs[k] * (h[k] if k == axis else h[k] - b) for k in range(3)]
                    ids.append(len(verts))
                    verts.append(p)
                index[signs] = tuple(ids)
    faces: list[list[int]] = []
    for axis in range(3):
        others = [k for k in range(3) if k != axis]
        for sign in (-1, 1):
            quad = []
            for u, w in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                signs = [0, 0, 0]
                signs[axis] = sign
                signs[others[0]] = u
                signs[others[1]] = w
                quad.append(index[tuple(signs)][axis])
            faces.append([quad[0], quad[1], quad[2]])
            faces.append([quad[0], quad[2], quad[3]])
    for axis in range(3):
        others = [k for k in range(3) if k != axis]
        for u in (-1, 1):
            for w in (-1, 1):
                signs = [0, 0, 0]
                signs[others[0]] = u
                signs[others[1]] = w
                a = list(signs)
                a[axis] = -1
                b_ = list(signs)
                b_[axis] = 1
                ia, ib = index[tuple(a)], index[tuple(b_)]
                quad = [ia[others[0]], ib[others[0]], ib[others[1]], ia[others[1]]]
                faces.append([quad[0], quad[1], quad[2]])
                faces.append([quad[0], quad[2], quad[3]])
    for signs, ids in index.items():
        faces.append(list(ids))
    v = np.asarray(verts, dtype=np.float64)
    return Mesh(_anchor(v, pos, anchor), _outward(v, faces, np.zeros(3)), name, color=color)


def cylinder(radius, height, pos=(0, 0, 0), anchor: str = 'bottom', segments: int = 24,
             radius_top=None, name: str = 'cylinder', color=None) -> Mesh:
    """Cylinder or cone frustum along Z. ``radius_top=0`` makes a cone."""
    r0 = float(radius)
    r1 = float(radius if radius_top is None else radius_top)
    h = float(height)
    if r0 <= 0 or r1 < 0 or h <= 0:
        raise ValueError('radius and height must be positive')
    seg = max(3, int(segments))
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ring0 = np.stack([r0 * np.cos(ang), r0 * np.sin(ang), np.zeros(seg)], axis=1)
    verts = [ring0]
    faces: list[list[int]] = []
    if r1 > 0:
        verts.append(np.stack([r1 * np.cos(ang), r1 * np.sin(ang), np.full(seg, h)], axis=1))
        for i in range(seg):
            a, b = i, (i + 1) % seg
            faces.append([a, b, seg + b])
            faces.append([a, seg + b, seg + a])
        for i in range(1, seg - 1):
            faces.append([seg, seg + i, seg + i + 1])
    else:
        verts.append(np.array([[0.0, 0.0, h]]))
        for i in range(seg):
            faces.append([i, (i + 1) % seg, seg])
    for i in range(1, seg - 1):
        faces.append([0, i + 1, i])
    return Mesh(_anchor(np.vstack(verts), pos, anchor), np.asarray(faces, dtype=np.int64), name, color=color)


def cone(radius, height, pos=(0, 0, 0), anchor: str = 'bottom', segments: int = 24, name: str = 'cone', color=None) -> Mesh:
    """Cone with its base on the anchor plane."""
    return cylinder(radius, height, pos, anchor, segments, radius_top=0.0, name=name, color=color)


def sphere(radius, pos=(0, 0, 0), anchor: str = 'bottom', segments: int = 24, rings: int = 12,
           name: str = 'sphere', color=None) -> Mesh:
    """UV sphere."""
    r = float(radius)
    if r <= 0:
        raise ValueError('radius must be positive')
    seg = max(3, int(segments))
    rg = max(2, int(rings))
    theta = np.linspace(0, np.pi, rg + 1)[1:-1]
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    verts = [np.array([[0.0, 0.0, r]])]
    for t in theta:
        verts.append(np.stack([r * np.sin(t) * np.cos(ang), r * np.sin(t) * np.sin(ang), np.full(seg, r * np.cos(t))], axis=1))
    verts.append(np.array([[0.0, 0.0, -r]]))
    bottom = 1 + (rg - 1) * seg
    faces: list[list[int]] = []
    for i in range(seg):
        faces.append([0, 1 + i, 1 + (i + 1) % seg])
        faces.append([bottom, 1 + (rg - 2) * seg + (i + 1) % seg, 1 + (rg - 2) * seg + i])
    for k in range(rg - 2):
        base, lower = 1 + k * seg, 1 + (k + 1) * seg
        for i in range(seg):
            a, b = base + i, base + (i + 1) % seg
            c, d = lower + (i + 1) % seg, lower + i
            faces.append([a, d, c])
            faces.append([a, c, b])
    v = np.vstack(verts)
    return Mesh(_anchor(v, pos, anchor), _outward(v, faces, np.zeros(3)), name, color=color)


def torus(major_radius, minor_radius, pos=(0, 0, 0), anchor: str = 'bottom', segments: int = 32,
          tube_segments: int = 12, name: str = 'torus', color=None) -> Mesh:
    """Torus lying in the XY plane."""
    big, small = float(major_radius), float(minor_radius)
    if small <= 0 or big <= small:
        raise ValueError('need major_radius > minor_radius > 0')
    seg, tube = max(3, int(segments)), max(3, int(tube_segments))
    u = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    w = np.linspace(0, 2 * np.pi, tube, endpoint=False)
    uu, ww = np.meshgrid(u, w, indexing='ij')
    ring = big + small * np.cos(ww)
    v = np.stack([ring * np.cos(uu), ring * np.sin(uu), small * np.sin(ww)], axis=-1).reshape(-1, 3)
    faces = []
    for i in range(seg):
        for j in range(tube):
            a = i * tube + j
            b = ((i + 1) % seg) * tube + j
            c = ((i + 1) % seg) * tube + (j + 1) % tube
            d = i * tube + (j + 1) % tube
            faces.append([a, b, c])
            faces.append([a, c, d])
    return _positive_volume(Mesh(_anchor(v, pos, anchor), np.asarray(faces, dtype=np.int64), name, color=color))


def _triangulate(pts: np.ndarray) -> list[tuple[int, int, int]]:
    """Ear clipping of a simple counter-clockwise polygon."""
    def area2(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    idx = list(range(len(pts)))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < 100_000:
        guard += 1
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if area2(a, b, c) <= 1e-14:
                continue
            blocked = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = pts[j]
                if area2(a, b, p) >= -1e-14 and area2(b, c, p) >= -1e-14 and area2(c, a, p) >= -1e-14:
                    blocked = True
                    break
            if blocked:
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def prism(points, height, pos=(0, 0, 0), anchor: str = 'bottom', name: str = 'prism', color=None) -> Mesh:
    """Extrude a simple XY polygon (list of (x, y)) upward by ``height``."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError('a polygon needs at least three points')
    signed = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
    if abs(signed) < 1e-14:
        raise ValueError('polygon has no area')
    if signed < 0:
        pts = pts[::-1]
    n = len(pts)
    h = float(height)
    if h <= 0:
        raise ValueError('height must be positive')
    v = np.vstack([np.column_stack([pts, np.zeros(n)]), np.column_stack([pts, np.full(n, h)])])
    faces: list[list[int]] = []
    for i in range(n):
        a, b = i, (i + 1) % n
        faces.append([a, b, n + b])
        faces.append([a, n + b, n + a])
    for i0, i1, i2 in _triangulate(pts):
        faces.append([n + i0, n + i1, n + i2])
        faces.append([i0, i2, i1])
    return _positive_volume(Mesh(_anchor(v, pos, anchor), np.asarray(faces, dtype=np.int64), name, color=color))


def lathe(profile, pos=(0, 0, 0), anchor: str = 'bottom', segments: int = 24, cap: bool = True,
          name: str = 'lathe', color=None) -> Mesh:
    """Revolve a profile of (radius, z) points around the Z axis.

    List the profile from bottom to top along the outside. A point with radius 0
    becomes a pole; open ends are capped when ``cap`` is true.
    """
    prof = np.asarray(profile, dtype=np.float64).reshape(-1, 2)
    if len(prof) < 2:
        raise ValueError('a profile needs at least two points')
    seg = max(3, int(segments))
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    verts: list[np.ndarray] = []
    rows: list[list[int]] = []
    count = 0
    for r, z in prof:
        if r < 0:
            raise ValueError('profile radius must not be negative')
        if r < 1e-12:
            rows.append([count] * seg)
            count += 1
            verts.append(np.array([[0.0, 0.0, z]]))
        else:
            rows.append(list(range(count, count + seg)))
            count += seg
            verts.append(np.stack([r * np.cos(ang), r * np.sin(ang), np.full(seg, z)], axis=1))
    faces: list[list[int]] = []
    for lower, upper in zip(rows[:-1], rows[1:]):
        for i in range(seg):
            a, b = lower[i], lower[(i + 1) % seg]
            c, d = upper[(i + 1) % seg], upper[i]
            if a == b and c == d:
                continue
            if a == b:
                faces.append([a, c, d])
            elif c == d:
                faces.append([a, b, c])
            else:
                faces.append([a, b, c])
                faces.append([a, c, d])
    if cap:
        if prof[0, 0] > 1e-12:
            for i in range(1, seg - 1):
                faces.append([rows[0][0], rows[0][i + 1], rows[0][i]])
        if prof[-1, 0] > 1e-12:
            for i in range(1, seg - 1):
                faces.append([rows[-1][0], rows[-1][i], rows[-1][i + 1]])
    v = np.vstack(verts)
    mesh = Mesh(_anchor(v, pos, anchor), np.asarray(faces, dtype=np.int64), name, color=color)
    return _positive_volume(mesh) if cap else mesh


def plane(size, pos=(0, 0, 0), anchor: str = 'bottom', name: str = 'plane', color=None) -> Mesh:
    """Flat rectangle in the XY plane facing up (an open surface, not a solid)."""
    sx, sy = (float(s) for s in size)
    if sx <= 0 or sy <= 0:
        raise ValueError('plane size must be positive')
    v = np.array([[-sx / 2, -sy / 2, 0], [sx / 2, -sy / 2, 0], [sx / 2, sy / 2, 0], [-sx / 2, sy / 2, 0]], dtype=np.float64)
    return Mesh(_anchor(v, pos, anchor), np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64), name, color=color)


def tube(path, radius, segments: int = 12, cap: bool = True, name: str = 'tube', color=None) -> Mesh:
    """Sweep a circle along a polyline (list of (x, y, z)); for pipes, cables, handles and rails."""
    pts = np.asarray(path, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 2:
        raise ValueError('a tube path needs at least two points')
    r = float(radius)
    if r <= 0:
        raise ValueError('radius must be positive')
    seg = max(3, int(segments))
    tangents = np.diff(pts, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1), 1e-300)[:, None]
    directions = np.vstack([tangents[:1], tangents[:-1] + tangents[1:], tangents[-1:]])
    directions /= np.maximum(np.linalg.norm(directions, axis=1), 1e-300)[:, None]
    helper = np.array([0.0, 0.0, 1.0]) if abs(directions[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    normal = np.cross(directions[0], helper)
    normal /= np.linalg.norm(normal)
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    rings = []
    for p, d in zip(pts, directions):
        normal = normal - d * (normal @ d)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            helper = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            normal = np.cross(d, helper)
            norm = np.linalg.norm(normal)
        normal = normal / norm
        binormal = np.cross(d, normal)
        rings.append(p + r * (np.cos(ang)[:, None] * normal + np.sin(ang)[:, None] * binormal))
    v = np.vstack(rings)
    faces: list[list[int]] = []
    for k in range(len(pts) - 1):
        for i in range(seg):
            a, b = k * seg + i, k * seg + (i + 1) % seg
            c, d = (k + 1) * seg + (i + 1) % seg, (k + 1) * seg + i
            faces.append([a, b, c])
            faces.append([a, c, d])
    if cap:
        last = (len(pts) - 1) * seg
        for i in range(1, seg - 1):
            faces.append([0, i + 1, i])
            faces.append([last, last + i, last + i + 1])
    mesh = Mesh(v, np.asarray(faces, dtype=np.int64), name, color=color)
    return _positive_volume(mesh) if cap else mesh


# -- mesh helpers --------------------------------------------------------------

def move(mesh: Mesh, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> Mesh:
    """Translate in place and return the mesh."""
    return mesh.translate(dx, dy, dz)


def rotate(mesh: Mesh, axis, degrees: float, pivot=None) -> Mesh:
    """Rotate in place about 'x', 'y', 'z' or a vector; ``pivot`` defaults to the mesh centre."""
    if pivot is None:
        lo, hi = mesh.bbox()
        pivot = 0.5 * (lo + hi)
    return mesh.rotate(axis, degrees, pivot)


def scale(mesh: Mesh, sx, sy=None, sz=None, pivot=None) -> Mesh:
    """Scale in place; ``pivot`` defaults to the mesh centre."""
    if pivot is None:
        lo, hi = mesh.bbox()
        pivot = 0.5 * (lo + hi)
    return mesh.scale(sx, sy, sz, pivot)


def copy(mesh: Mesh) -> Mesh:
    return mesh.copy()


def mirror(mesh: Mesh, axis: str = 'x', plane: float = 0.0) -> Mesh:
    """Return a mirrored copy across the plane ``axis = plane``."""
    out = mesh.copy()
    index = 'xyz'.index(axis)
    out.v[:, index] = 2 * plane - out.v[:, index]
    return out.flip()


def paint(mesh: Mesh, color) -> Mesh:
    """Give the whole mesh one colour, in place."""
    mesh.color = rgb(color)
    mesh.face_colors = None
    return mesh


def material(name: str, kind: str = 'plastic', color=None, **params) -> dict:
    """Declare a material: ``k.material('top', 'wood', '#8b5a2b')``.

    ``kind`` is one of the names in ``k.MATERIAL_KINDS`` (plastic, wood, metal, glass, fabric ...);
    every kind has defaults for roughness, metallic and texture scale, which any keyword
    (``roughness``, ``metallic``, ``scale``, ``bump``, ``coat``, ``sheen``, ``transmission``,
    ``emission``, ``texture``) overrides. Leave ``color`` out to let each mesh keep its own
    colour. The result is a dict; hand it to ``k.finish(mesh, material)``.
    """
    return _normalize_material({'name': name, 'kind': kind, 'color': color, **params})


def finish(mesh: Mesh, mat) -> Mesh:
    """Give a mesh its material, in place: ``k.finish(top, wood)``. ``mat`` is a material dict
    from ``k.material`` or a material name declared with ``scene.material(...)``."""
    mesh.material = mat['name'] if isinstance(mat, dict) else str(mat)
    if isinstance(mat, dict) and mat.get('kind'):
        mesh.material_kind = str(mat['kind'])
    return mesh


def join(*meshes, name: str = 'joined') -> Mesh:
    """Combine meshes into one object (they keep their colours as per-face colours)."""
    flat: list[Mesh] = []
    for m in meshes:
        if isinstance(m, (list, tuple)):
            flat.extend(m)
        else:
            flat.append(m)
    if not flat:
        raise ValueError('join needs at least one mesh')
    vs, fs, cols = [], [], []
    base = 0
    for m in flat:
        vs.append(m.v)
        fs.append(m.f + base)
        base += len(m.v)
        cols.append(m.face_colors_or_uniform())
    return Mesh(np.vstack(vs), np.vstack(fs), name, face_colors=np.vstack(cols))


def bounds(meshes) -> tuple[float, float, float, float, float, float]:
    """(min_x, min_y, min_z, max_x, max_y, max_z) of one mesh, a list of meshes or a scene."""
    if isinstance(meshes, Mesh):
        lo, hi = meshes.bbox()
    elif isinstance(meshes, Scene):
        lo, hi = meshes._scene.bbox()
    else:
        los, his = zip(*[m.bbox() for m in meshes])
        lo, hi = np.min(los, axis=0), np.max(his, axis=0)
    return (float(lo[0]), float(lo[1]), float(lo[2]), float(hi[0]), float(hi[1]), float(hi[2]))


class Rig:
    """A skeleton: bones with a head and a tail, each optionally under a parent bone.

    ``rig = s.rig('arm'); rig.bone('upper', (0, 0, 1.0), (0, 0, 0.5)); rig.bone('lower', (0, 0, 0.5), (0, 0, 0.0), parent='upper')``
    """

    def __init__(self, name: str):
        self.name = str(name)
        self.bones: list[dict] = []

    def bone(self, name: str, head, tail, parent: str | None = None, roll: float = 0.0) -> dict:
        """Add a bone from ``head`` to ``tail`` (points in scene space); ``parent`` names an existing bone."""
        if any(b['name'] == name for b in self.bones):
            raise ValueError(f'rig "{self.name}" already has a bone named "{name}"')
        if parent is not None and not any(b['name'] == parent for b in self.bones):
            raise ValueError(f'rig "{self.name}" has no bone named "{parent}" to use as a parent')
        head = [float(x) for x in np.asarray(head, dtype=np.float64).reshape(3)]
        tail = [float(x) for x in np.asarray(tail, dtype=np.float64).reshape(3)]
        if float(np.linalg.norm(np.subtract(tail, head))) < 1e-9:
            raise ValueError(f'bone "{name}" has no length: head and tail are the same point')
        entry = {'name': str(name), 'head': head, 'tail': tail, 'parent': parent, 'roll': float(roll)}
        self.bones.append(entry)
        return entry

    def __repr__(self) -> str:
        return f'<Rig {self.name!r}: {len(self.bones)} bones>'


class Scene:
    """A model under construction. ``scene = Scene()`` then ``scene.add(mesh)``.

    Besides geometry a scene can carry what makes it a finished picture: materials, lights,
    a camera, an environment, a style, skeletons and animation. Everything is optional; what is
    left out is chosen from the model when the scene is finished.
    """

    def __init__(self, name: str = 'scene'):
        self.name = name
        self._scene = _Scene()
        self.materials: dict[str, dict] = {}
        self.lights: list[dict] = []
        self.camera: dict | None = None
        self.environment: dict | None = None
        self.style: str | None = None
        self.rigs: list[Rig] = []
        self.bindings: list[dict] = []
        self.tracks: list[dict] = []
        self.frame_range: tuple[int, int] | None = None

    def add(self, *meshes, name: str | None = None):
        """Add one or more meshes; returns the first one so it can be adjusted further."""
        flat: list[Mesh] = []
        for m in meshes:
            if isinstance(m, (list, tuple)):
                flat.extend(m)
            elif isinstance(m, Scene):
                flat.extend(self._absorb(m))
            else:
                flat.append(m)
        if not flat:
            raise ValueError('add needs at least one mesh')
        used = {o.name for o in self._scene.objects}
        for i, m in enumerate(flat):
            wanted = name if (name and len(flat) == 1) else m.name
            if not wanted or wanted in used:
                stem = wanted or 'object'
                k = 2
                while f'{stem}.{k}' in used:
                    k += 1
                wanted = f'{stem}.{k}'
            used.add(wanted)
            m.name = wanted
            self._scene.objects.append(m)
        return flat[0]

    def _absorb(self, other: 'Scene') -> list[Mesh]:
        """Take over the materials, rigs, animation and staging of a scene that is added;
        returns copies of its meshes that the extras refer to."""
        self.materials.update(other.materials)
        self.lights.extend(other.lights)
        self.camera = self.camera or other.camera
        self.environment = self.environment or other.environment
        self.style = self.style or other.style
        self.frame_range = self.frame_range or other.frame_range
        names = {r.name for r in self.rigs}
        for rig in other.rigs:
            if rig.name not in names:
                self.rigs.append(rig)
        copies = [o.copy() for o in other._scene.objects]
        moved = {id(original): copy for original, copy in zip(other._scene.objects, copies)}
        for binding in other.bindings:
            self.bindings.append({**binding, 'object': moved.get(id(binding['object']), binding['object'])})
        for track in other.tracks:
            target = track['target']
            if isinstance(target, Mesh):
                target = moved.get(id(target), target)
            self.tracks.append({**track, 'target': target})
        return copies

    # -- materials ------------------------------------------------------------
    def material(self, name: str, kind: str | None = None, color=None, **params) -> dict:
        """Declare a material on this scene, or fetch one already declared.

        ``s.material('steel', 'metal', '#3a3d42')`` declares it; ``s.material('steel')`` hands
        back the declaration made earlier, so several meshes can share it. Declaring a name
        again with a kind replaces the earlier declaration, and a dict handed out before
        changes with it. Meshes use a material by name through ``k.finish(mesh, material)``.
        """
        existing = self.materials.get(name)
        if kind is None:
            if existing is None:
                raise ValueError(f'no material named "{name}" is declared; '
                                 f'declare it with s.material("{name}", kind, color)')
            return existing
        spec = material(name, kind, color, **params)
        if existing is None:
            self.materials[name] = spec
            return spec
        existing.clear()
        existing.update(spec)
        return existing

    # -- staging --------------------------------------------------------------
    def light(self, kind: str = 'AREA', azimuth: float = -45.0, elevation: float = 45.0, energy: float = 500.0,
              color='#ffffff', size: float = 1.0, role: str = 'key', angle: float = 2.0) -> dict:
        """Add a light. ``azimuth`` 0 is in front of the model, positive turns toward +x;
        ``elevation`` is degrees above the horizon. For AREA lights ``energy`` is in watts at a
        scene radius of 1 and ``size`` is relative to the scene radius; for SUN lights ``energy``
        is in W/m2 and ``angle`` is the angular size in degrees. Explicit lights replace the
        lights of the chosen style."""
        if kind not in ('AREA', 'SUN'):
            raise ValueError("light kind must be 'AREA' or 'SUN'")
        entry = {'role': role, 'type': kind, 'azimuth': float(azimuth), 'elevation': float(elevation),
                 'energy': float(energy), 'color': str(color), 'size': float(size), 'angle': float(angle)}
        self.lights.append(entry)
        return entry

    def set_camera(self, azimuth: float = -30.0, elevation: float = 15.0, fov: float = 35.0, margin: float = 1.5,
                   blur: float = 3.0, target=None) -> dict:
        """Place the camera: ``azimuth`` 0 looks at the model from the front, positive turns toward
        +x; ``fov`` is the horizontal field of view in degrees; ``margin`` > 1 leaves space around
        the model; ``blur`` 0..5 is background blur; ``target`` is the point to look at (default:
        the centre of the model)."""
        self.camera = {'azimuth': float(azimuth), 'elevation': float(elevation), 'fov': float(fov),
                       'margin': float(margin), 'blur': float(blur),
                       'target': None if target is None else [float(x) for x in np.asarray(target, dtype=np.float64).reshape(3)]}
        return self.camera

    def set_environment(self, kind: str = 'studio', **params) -> dict:
        """Set the surroundings: 'studio' (even light, ``color``, ``strength``), 'interior'
        (warm ambient), 'night' (dark blue) or 'sky' (physical sky; ``sun_elevation``,
        ``sun_rotation``, ``strength``)."""
        if kind not in ('studio', 'interior', 'night', 'sky'):
            raise ValueError("environment kind must be 'studio', 'interior', 'night' or 'sky'")
        self.environment = {'kind': kind, **params}
        return self.environment

    def set_style(self, name: str) -> str:
        """Choose the look: one of ``k.STYLES`` or 'auto' to let the scene decide."""
        if name != 'auto' and name not in STYLES:
            raise ValueError(f'unknown style {name!r}; choose from auto, {", ".join(STYLES)}')
        self.style = name
        return name

    # -- skeleton and animation -------------------------------------------------
    def rig(self, name: str) -> Rig:
        """Create a skeleton; see ``k.Rig``."""
        if any(r.name == name for r in self.rigs):
            raise ValueError(f'the scene already has a rig named "{name}"')
        rig = Rig(name)
        self.rigs.append(rig)
        return rig

    def bind(self, mesh: Mesh, rig: Rig, weights='auto') -> dict:
        """Skin a mesh to a rig. ``weights='auto'`` blends each vertex between nearby bones,
        ``'rigid'`` makes every vertex follow its nearest bone only, and a dict such as
        ``{'upper': 1.0}`` gives the whole mesh to the named bones."""
        if rig not in self.rigs:
            raise ValueError(f'rig "{rig.name}" is not part of this scene; create it with scene.rig(...)')
        if not isinstance(weights, str) and not isinstance(weights, dict):
            raise ValueError("weights must be 'auto', 'rigid' or a dict of bone name to weight")
        if isinstance(weights, dict):
            unknown = [b for b in weights if b not in {bone['name'] for bone in rig.bones}]
            if unknown:
                raise ValueError(f'rig "{rig.name}" has no bone(s) named {", ".join(unknown)}')
        self.bindings = [b for b in self.bindings if b['object'] is not mesh]
        entry = {'object': mesh, 'rig': rig, 'weights': weights}
        self.bindings.append(entry)
        return entry

    def _track(self, target, channel: str, keys: list[dict], interpolation: str) -> dict:
        existing = next((t for t in self.tracks if t['target'] is target and t['channel'] == channel), None)
        if existing is None:
            existing = {'target': target, 'channel': channel, 'keys': [], 'interpolation': interpolation}
            self.tracks.append(existing)
        existing['interpolation'] = interpolation
        existing['keys'].extend(keys)
        existing['keys'].sort(key=lambda k: k['frame'])
        frames = [k['frame'] for k in existing['keys']]
        lo, hi = min(frames), max(frames)
        if self.frame_range is None:
            self.frame_range = (lo, hi)
        else:
            self.frame_range = (min(self.frame_range[0], lo), max(self.frame_range[1], hi))
        return existing

    def key(self, target, channel: str, frame: int, value, interpolation: str = 'bezier') -> dict:
        """Set one key of an animation track. ``target`` is a mesh (the whole object moves) or a
        ``(rig, bone_name)`` pair. ``channel`` is 'location' (offset in scene units), 'rotation'
        (degrees about x, y, z; for a bone, about the bone's own axes, where y runs along the
        bone) or 'scale' (factors). ``interpolation`` is 'bezier' (eased) or 'linear'."""
        if channel not in ('location', 'rotation', 'scale'):
            raise ValueError("channel must be 'location', 'rotation' or 'scale'")
        if interpolation not in ('bezier', 'linear'):
            raise ValueError("interpolation must be 'bezier' or 'linear'")
        if not isinstance(target, Mesh) and not (isinstance(target, tuple) and len(target) == 2
                                                 and isinstance(target[0], Rig) and isinstance(target[1], str)):
            raise ValueError('target must be a mesh or a (rig, bone name) pair')
        if isinstance(target, tuple) and target[1] not in {b['name'] for b in target[0].bones}:
            raise ValueError(f'rig "{target[0].name}" has no bone named "{target[1]}"')
        numbers = [float(x) for x in np.asarray(value, dtype=np.float64).reshape(-1)]
        if len(numbers) != 3:
            raise ValueError(f'{channel} needs three numbers')
        return self._track(target, channel, [{'frame': int(frame), 'value': numbers}], interpolation)

    def spin(self, mesh: Mesh, axis: str = 'z', turns: float = 1.0, frames: int = 120, start: int = 1) -> dict:
        """Turn a mesh around its own vertical axis (or 'x'/'y') over ``frames`` frames."""
        value = [0.0, 0.0, 0.0]
        value['xyz'.index(axis)] = 360.0 * float(turns)
        return self._track(mesh, 'rotation', [{'frame': int(start), 'value': [0.0, 0.0, 0.0]},
                                              {'frame': int(start) + int(frames), 'value': value}], 'linear')

    def bob(self, mesh: Mesh, height: float = 0.2, frames: int = 60, start: int = 1) -> dict:
        """Move a mesh up and down once over ``frames`` frames."""
        mid = int(start) + int(frames) // 2
        return self._track(mesh, 'location', [{'frame': int(start), 'value': [0.0, 0.0, 0.0]},
                                              {'frame': mid, 'value': [0.0, 0.0, float(height)]},
                                              {'frame': int(start) + int(frames), 'value': [0.0, 0.0, 0.0]}], 'bezier')

    def wave(self, rig: Rig, bone: str, axis: str = 'x', degrees: float = 30.0, frames: int = 60,
             cycles: int = 1, start: int = 1) -> dict:
        """Swing a bone back and forth about one of its own axes ('x', 'y' or 'z') over ``frames`` frames."""
        index = 'xyz'.index(axis)
        steps = max(2, 2 * int(cycles))
        keys = []
        for i in range(steps + 1):
            value = [0.0, 0.0, 0.0]
            value[index] = float(degrees) * (1 if i % 2 else 0) if i not in (0, steps) else 0.0
            keys.append({'frame': int(start) + int(round(int(frames) * i / steps)), 'value': value})
        return self._track((rig, bone), 'rotation', keys, 'bezier')

    def frames(self, start: int, end: int) -> tuple[int, int]:
        """Declare the animation range in frames (the default is the span of the keys)."""
        self.frame_range = (int(start), int(end))
        return self.frame_range

    @property
    def objects(self) -> list[Mesh]:
        return self._scene.objects

    def __len__(self) -> int:
        return len(self._scene.objects)

    def __repr__(self) -> str:
        c = self._scene.counts()
        return f'<Scene {self.name!r}: {c["objects"]} objects, {c["triangles"]} triangles>'


def save(scene, path: str) -> str:
    """Write a kit Scene (or a list of meshes) to .obj, .stl, .ply, .off, .gltf or .glb."""
    if isinstance(scene, Scene):
        out = scene._scene
    elif isinstance(scene, Mesh):
        out = _Scene([scene])
    else:
        out = _Scene(list(scene))
    return _save(out, path)


MATERIAL_KINDS = tuple(sorted(KINDS))
STYLE_NAMES = tuple(STYLES)
