"""Core data structures: triangle meshes and scenes in a Z-up, world-space frame.

Every mesh is stored as world-space vertices plus triangle indices. File formats
that carry a node hierarchy or a Y-up convention are baked into this frame when
they are loaded, so every analysis works in one coordinate system: X right,
Y back, Z up, ground at z = 0 unless the caller says otherwise.
"""
from __future__ import annotations

import re

import numpy as np

# Categorical colours for objects that carry no colour of their own.
DEFAULT_PALETTE = np.array([
    [0.35, 0.56, 0.86],
    [0.93, 0.60, 0.24],
    [0.36, 0.72, 0.52],
    [0.84, 0.38, 0.44],
    [0.58, 0.48, 0.84],
    [0.88, 0.78, 0.32],
    [0.30, 0.72, 0.78],
    [0.72, 0.52, 0.38],
    [0.62, 0.70, 0.34],
    [0.80, 0.56, 0.76],
], dtype=np.float64)

_HEX = re.compile(r'^#?([0-9a-fA-F]{6})$')


def rgb(value) -> np.ndarray:
    """Convert '#rrggbb', '#rgb' or an (r, g, b) sequence to a float RGB triple in 0..1."""
    if isinstance(value, str):
        match = _HEX.match(value.strip())
        if match is None:
            raise ValueError(f'colour must be #rrggbb, got {value!r}')
        digits = match.group(1)
        return np.array([int(digits[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        raise ValueError('colour needs three components')
    return np.clip(arr[:3], 0.0, 1.0)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def rotation_matrix(axis: str, degrees: float) -> np.ndarray:
    """Right-handed rotation matrix about 'x', 'y' or 'z'."""
    t = np.radians(degrees)
    c, s = np.cos(t), np.sin(t)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    if axis == 'z':
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(f'axis must be x, y or z, got {axis!r}')


def axis_angle_matrix(axis, degrees: float) -> np.ndarray:
    """Right-handed rotation about an arbitrary unit vector."""
    v = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        return np.eye(3)
    x, y, z = v / norm
    t = np.radians(degrees)
    c, s = np.cos(t), np.sin(t)
    k = 1 - c
    return np.array([
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
    ], dtype=np.float64)


class Mesh:
    """One named triangle mesh in world space.

    ``color`` is the uniform display colour, ``face_colors`` an optional
    per-triangle override and ``vertex_colors`` an optional per-vertex colour.
    """

    __slots__ = ('v', 'f', 'name', 'color', 'face_colors', 'vertex_colors', 'material', 'material_kind')

    def __init__(self, v, f, name: str = '', color=None, face_colors=None, vertex_colors=None, material=None,
                 material_kind=None):
        self.v = np.ascontiguousarray(np.asarray(v, dtype=np.float64).reshape(-1, 3))
        self.f = np.ascontiguousarray(np.asarray(f, dtype=np.int64).reshape(-1, 3))
        self.name = name or ''
        self.color = None if color is None else rgb(color)
        self.face_colors = None if face_colors is None else np.asarray(face_colors, dtype=np.float64).reshape(-1, 3)
        self.vertex_colors = None if vertex_colors is None else np.asarray(vertex_colors, dtype=np.float64).reshape(-1, 3)
        self.material = material
        self.material_kind = material_kind
        if len(self.f) and (self.f.min() < 0 or self.f.max() >= len(self.v)):
            raise ValueError(f'mesh "{self.name}" has a face index outside its vertex list')

    # -- basics ---------------------------------------------------------------
    @property
    def n_vertices(self) -> int:
        return len(self.v)

    @property
    def n_faces(self) -> int:
        return len(self.f)

    def copy(self) -> 'Mesh':
        return Mesh(self.v.copy(), self.f.copy(), self.name,
                    None if self.color is None else self.color.copy(),
                    None if self.face_colors is None else self.face_colors.copy(),
                    None if self.vertex_colors is None else self.vertex_colors.copy(),
                    self.material, self.material_kind)

    def bbox(self):
        """Return (min, max) corner arrays; (inf, -inf) for an empty mesh."""
        if len(self.v) == 0:
            return np.full(3, np.inf), np.full(3, -np.inf)
        return self.v.min(axis=0), self.v.max(axis=0)

    def tri_data(self):
        """Return (points, e1, e2, unit normals, areas) for every triangle."""
        p = self.v[self.f]
        e1 = p[:, 1] - p[:, 0]
        e2 = p[:, 2] - p[:, 0]
        cr = np.cross(e1, e2)
        area2 = np.linalg.norm(cr, axis=1)
        normals = cr / np.maximum(area2, 1e-300)[:, None]
        return p, e1, e2, normals, 0.5 * area2

    def area(self) -> float:
        if len(self.f) == 0:
            return 0.0
        return float(self.tri_data()[4].sum())

    def signed_volume(self) -> float:
        if len(self.f) == 0:
            return 0.0
        p = self.v[self.f]
        return float(np.einsum('ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)

    def surface_centroid(self) -> np.ndarray:
        if len(self.f) == 0:
            return np.zeros(3)
        p, _, _, _, a = self.tri_data()
        total = a.sum()
        if total <= 0:
            return p.reshape(-1, 3).mean(axis=0)
        return (p.mean(axis=1) * a[:, None]).sum(axis=0) / total

    def face_colors_or_uniform(self) -> np.ndarray:
        """Per-triangle colours (T, 3), falling back to the uniform colour."""
        if self.face_colors is not None and len(self.face_colors) == len(self.f):
            return self.face_colors
        if self.vertex_colors is not None and len(self.vertex_colors) == len(self.v):
            return self.vertex_colors[self.f].mean(axis=1)
        return np.tile(self.color if self.color is not None else DEFAULT_PALETTE[0], (len(self.f), 1))

    # -- transforms (in place, chainable) -------------------------------------
    def translate(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> 'Mesh':
        self.v = self.v + np.array([dx, dy, dz], dtype=np.float64)
        return self

    def rotate(self, axis, degrees: float, pivot=(0.0, 0.0, 0.0)) -> 'Mesh':
        """Rotate about 'x'/'y'/'z' or an arbitrary vector, around ``pivot``."""
        r = rotation_matrix(axis, degrees) if isinstance(axis, str) else axis_angle_matrix(axis, degrees)
        c = np.asarray(pivot, dtype=np.float64).reshape(3)
        self.v = (self.v - c) @ r.T + c
        return self

    def scale(self, sx, sy=None, sz=None, pivot=(0.0, 0.0, 0.0)) -> 'Mesh':
        if sy is None:
            sy = sx
        if sz is None:
            sz = sx
        s = np.array([sx, sy, sz], dtype=np.float64)
        c = np.asarray(pivot, dtype=np.float64).reshape(3)
        self.v = (self.v - c) * s + c
        if s[0] * s[1] * s[2] < 0:
            self.f = self.f[:, ::-1].copy()
        return self

    def apply_matrix(self, m) -> 'Mesh':
        m = np.asarray(m, dtype=np.float64).reshape(4, 4)
        self.v = self.v @ m[:3, :3].T + m[:3, 3]
        if np.linalg.det(m[:3, :3]) < 0:
            self.f = self.f[:, ::-1].copy()
        return self

    def flip(self) -> 'Mesh':
        self.f = self.f[:, ::-1].copy()
        return self


class Scene:
    """A list of meshes plus what is known about how the file described them."""

    def __init__(self, objects=None, source_format: str = '', up: str = 'z', unit=None, warnings=None):
        self.objects: list[Mesh] = list(objects or [])
        self.source_format = source_format
        self.up = up
        self.unit = unit
        self.warnings: list[str] = list(warnings or [])

    def copy(self) -> 'Scene':
        return Scene([o.copy() for o in self.objects], self.source_format, self.up, self.unit, list(self.warnings))

    def names(self) -> list[str]:
        return [o.name for o in self.objects]

    def find(self, name: str):
        """Return the object with this exact name, else None."""
        for o in self.objects:
            if o.name == name:
                return o
        return None

    def bbox(self):
        if not self.objects:
            return np.zeros(3), np.zeros(3)
        los, his = zip(*[o.bbox() for o in self.objects if len(o.v)])
        if not los:
            return np.zeros(3), np.zeros(3)
        return np.min(los, axis=0), np.max(his, axis=0)

    def counts(self) -> dict:
        return {
            'objects': len(self.objects),
            'vertices': int(sum(o.n_vertices for o in self.objects)),
            'triangles': int(sum(o.n_faces for o in self.objects)),
        }

    def arrays(self):
        """Concatenated triangles: V, F (re-indexed), object index per triangle, colour per triangle."""
        if not self.objects:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        vs, fs, owner, colors = [], [], [], []
        base = 0
        for i, o in enumerate(self.objects):
            if len(o.f) == 0:
                continue
            vs.append(o.v)
            fs.append(o.f + base)
            base += len(o.v)
            owner.append(np.full(len(o.f), i, dtype=np.int64))
            colors.append(o.face_colors_or_uniform())
        if not vs:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        return np.vstack(vs), np.vstack(fs), np.concatenate(owner), np.vstack(colors)
