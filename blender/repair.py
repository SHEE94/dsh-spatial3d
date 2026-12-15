"""Repair a glTF or GLB file in Blender so that the repaired file keeps its look.

    blender -b --factory-startup --python repair.py -- spec.json

The spec names the input, the output and the operations:

    {"path": "C:/models/lamp.glb", "out": "C:/models/lamp.fixed.glb", "operations": ["weld", "clean"],
     "objects": [], "eps": null, "grid": null, "axis": "z", "mode": null, "translate": null,
     "rotate": null, "scale": null, "maxPerimeter": null, "target": null, "ground": 0.0, "tolerance": 0.001}

What decides the repair is the engine (spatial3d.repair): its apply_operations runs on the scene the
engine itself reads from the file, and its log is printed unchanged. This script only carries the
same changes over to Blender's meshes, where the materials, textures, UVs, vertex colours and
normals live. Nothing is rebuilt from arrays: every face keeps the corners it had.

A "part" is one engine object: one material group of one glTF node. Each part is worked on as its
own Blender mesh, and the parts are put back on the file's own objects at the end.

On success one line "RESULT {json}" is printed; on failure "ERROR: ..." and exit code 2.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import traceback

import bmesh
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# The engine sits next to the bundle and is imported, not changed: leave no __pycache__ behind.
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', 'engine')))

from spatial3d import io as model_io  # noqa: E402
from spatial3d import repair as engine_repair  # noqa: E402
from spatial3d import topology  # noqa: E402
from spatial3d.analyze import analyze  # noqa: E402
from spatial3d.scene import Mesh  # noqa: E402

# Face attribute that ties an engine triangle to a Blender polygon across edits.
FACE_TAG = '_s3d_face'
RIGGED = ('repairing a rigged file is not supported: the skeleton would be lost. '
          'Rebuild the model from its script (spatial3d_build) instead.')
# glTF is Y-up; Blender and the engine show it Z-up.
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


class RepairError(Exception):
    """A failure whose message is meant for the caller."""


# -- small mesh helpers ----------------------------------------------------------------------

def local_coords(mesh) -> np.ndarray:
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', co)
    return co.reshape(-1, 3).astype(np.float64)


def polygon_vertices(mesh) -> np.ndarray:
    """Corner vertex index of every polygon; only valid while every polygon is a triangle."""
    values = np.empty(len(mesh.polygons) * 3, dtype=np.int32)
    mesh.polygons.foreach_get('vertices', values)
    return values.reshape(-1, 3).astype(np.int64)


def loop_starts(mesh) -> np.ndarray:
    values = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get('loop_start', values)
    return values.astype(np.int64)


def face_ids(mesh) -> np.ndarray:
    values = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.attributes[FACE_TAG].data.foreach_get('value', values)
    return values.astype(np.int64)


def layer_values(layer, size: int) -> np.ndarray:
    """All values of a UV or colour layer, as (n, 2) or (n, 4) floats."""
    values = np.empty(len(layer.data) * size, dtype=np.float32)
    layer.data.foreach_get('uv' if size == 2 else 'color', values)
    return values.reshape(-1, size)


@contextlib.contextmanager
def edit(mesh):
    """Open a mesh for editing; the result is written back when the block finishes."""
    bmesh_data = bmesh.new()
    bmesh_data.from_mesh(mesh, use_shape_key=mesh.shape_keys is not None, shape_key_index=0)
    try:
        yield bmesh_data
    except BaseException:
        bmesh_data.free()
        raise
    bmesh_data.to_mesh(mesh)
    bmesh_data.free()
    mesh.update()


def flip_faces(mesh, polygons, reset_normals: bool = True) -> None:
    """Turn polygons around, keeping UVs and colours on their corners.

    A custom normal is stored relative to the face it sits on, so a face that is simply turned
    around would show a shading normal from nowhere. It is set again: kept when it already
    disagreed with the old winding, mirrored when it agreed.
    """
    polygons = [int(p) for p in polygons]
    if not polygons:
        return
    custom = reset_normals and mesh.has_custom_normals
    if custom:
        normals = np.empty(len(mesh.loops) * 3, dtype=np.float32)
        mesh.corner_normals.foreach_get('vector', normals)
        normals = normals.reshape(-1, 3)
        facing = np.empty(len(mesh.polygons) * 3, dtype=np.float32)
        mesh.polygons.foreach_get('normal', facing)
        facing = facing.reshape(-1, 3)
        starts = loop_starts(mesh)
        for polygon in polygons:
            for corner in range(3):
                at = starts[polygon] + corner
                if float(normals[at] @ facing[polygon]) > 0.0:
                    normals[at] = -normals[at]
    with edit(mesh) as bmesh_data:
        bmesh_data.faces.ensure_lookup_table()
        bmesh.ops.reverse_faces(bmesh_data, faces=[bmesh_data.faces[p] for p in polygons])
    if custom:
        mesh.normals_split_custom_set(normals.tolist())


# -- the file as the engine sees it ------------------------------------------------------------

def node_matrix(node: dict) -> np.ndarray:
    """The local matrix of a glTF node, composed the way the engine composes it."""
    fn = getattr(model_io, '_node_matrix', None)
    if fn is not None:
        return np.asarray(fn(node), dtype=np.float64)
    if 'matrix' in node:
        return np.asarray(node['matrix'], dtype=np.float64).reshape(4, 4).T
    matrix = np.eye(4)
    if 'translation' in node:
        matrix[:3, 3] = node['translation']
    if 'rotation' in node:
        x, y, z, w = node['rotation']
        matrix[:3, :3] = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
    if 'scale' in node:
        matrix[:3, :3] = matrix[:3, :3] @ np.diag(node['scale'])
    return matrix


def read_plan(path: str, up: str) -> list[dict]:
    """For every engine object: the glTF node and primitive it comes from, and where Blender keeps it.

    ``v0..v1`` and ``p0..p1`` are the vertex and triangle ranges the primitive occupies in the
    mesh Blender's importer builds for the node.
    """
    gltf, _ = model_io._gltf_json(path)
    nodes = gltf.get('nodes', [])
    scenes = gltf.get('scenes', [])
    meshes = gltf.get('meshes', [])
    accessors = gltf.get('accessors', [])
    roots = scenes[gltf.get('scene', 0)].get('nodes', []) if scenes else list(range(len(nodes)))
    change = np.eye(4)
    change[:3, :3] = Y_UP_TO_Z_UP
    plan: list[dict] = []

    def visit(index: int, parent: np.ndarray, depth: int) -> None:
        if depth > 256 or index >= len(nodes):
            return
        node = nodes[index]
        world = parent @ node_matrix(node)
        if 'mesh' in node and node['mesh'] < len(meshes):
            mesh = meshes[node['mesh']]
            base = node.get('name') or mesh.get('name') or f'node{index}'
            first_vertex = first_triangle = 0
            for k, prim in enumerate(mesh.get('primitives', [])):
                attrs = prim.get('attributes', {})
                count = accessors[attrs['POSITION']]['count'] if 'POSITION' in attrs else 0
                triangles = 0
                if prim.get('mode', 4) == 4 and 'POSITION' in attrs:
                    triangles = (accessors[prim['indices']]['count'] if 'indices' in prim else count) // 3
                if triangles > 0:
                    plan.append({
                        'name': base if k == 0 else f'{base}.{k}', 'base': base, 'primitive': k,
                        'v0': first_vertex, 'v1': first_vertex + count,
                        'p0': first_triangle, 'p1': first_triangle + triangles,
                        # mesh-local (Blender, Z-up) -> engine world
                        'frame': (world @ change.T) if up == 'z' else (change @ world @ change.T),
                        # mesh-local -> Blender world, the node at rest
                        'rest': change @ world @ change.T,
                    })
                first_vertex += count
                first_triangle += triangles
        for child in node.get('children', []):
            visit(child, world, depth + 1)

    for root in roots:
        visit(root, np.eye(4), 0)
    seen: dict[str, int] = {}
    for entry in plan:
        seen[entry['name']] = seen.get(entry['name'], 0) + 1
        if seen[entry['name']] > 1:
            entry['name'] = f'{entry["name"]}.{seen[entry["name"]]}'
    return plan


class Part:
    """One engine object: a material group of one glTF node, as a Blender mesh of its own.

    Engine vertex ``k`` is mesh vertex ``vmap[k]``; mesh vertex ``b`` stands for engine vertex
    ``bmap[b]``. Several mesh vertices may stand for one engine vertex: the engine merges vertices
    that share a position, Blender keeps a UV seam apart, and both describe the same surface.
    """

    def __init__(self, name, mesh, host, entry, fids):
        self.name = name
        self.mesh = mesh
        self.host = host
        self.primitive = entry.get('primitive')
        self.frame = entry['frame']
        self.rest = entry['rest']
        self.to_local = np.linalg.inv(self.frame)
        # A mirrored node turns every triangle around as the engine reads it.
        self.mirrored = bool(np.linalg.det(self.frame[:3, :3]) < 0)
        self.fids = np.asarray(fids, dtype=np.int64)
        count = len(mesh.vertices)
        self.vmap = np.arange(count, dtype=np.int64)
        self.bmap = np.arange(count, dtype=np.int64)

    def polygons(self) -> np.ndarray:
        """Polygon index in the mesh for every engine face, in engine order."""
        ids = face_ids(self.mesh)
        if len(ids) == 0:
            return np.zeros(0, dtype=np.int64)
        lookup = np.full(int(ids.max()) + 1, -1, dtype=np.int64)
        lookup[ids] = np.arange(len(ids))
        return lookup[self.fids]

    def local(self, world: np.ndarray) -> np.ndarray:
        return world @ self.to_local[:3, :3].T + self.to_local[:3, 3]

    def write_positions(self, world: np.ndarray) -> None:
        local = self.local(world[self.bmap])
        self.mesh.vertices.foreach_set('co', np.ascontiguousarray(local, dtype=np.float32).ravel())
        self.mesh.update()

    def corners(self, faces: np.ndarray):
        """How the mesh lists every engine face.

        ``faces`` are the engine's triangles in engine vertex numbers. Returns ``(backwards,
        perm)``: ``backwards[fi]`` is true when the mesh runs face ``fi`` against the engine's
        winding (a mirrored node), and ``perm[fi, j]`` is the mesh corner that carries the
        engine's corner ``j``.
        """
        mesh_corners = polygon_vertices(self.mesh)[self.polygons()]
        at_mesh = self.bmap[mesh_corners]
        want = np.asarray(faces, dtype=np.int64)
        rows = np.arange(len(want))[:, None]
        backwards = np.zeros(len(want), dtype=bool)
        perm = np.zeros((len(want), 3), dtype=np.int64)
        found = np.zeros(len(want), dtype=bool)
        for shift in range(3):
            along = (shift + np.arange(3)) % 3
            against = (shift + 2 - np.arange(3)) % 3
            same = ~found & (at_mesh[rows, along[None, :]] == want).all(axis=1)
            turned = ~found & ~same & (at_mesh[rows, against[None, :]] == want).all(axis=1)
            perm[same] = along
            perm[turned] = against
            backwards |= turned
            found |= same | turned
        if not found.all():
            at = int(np.flatnonzero(~found)[0])
            raise RepairError(f'{self.name}: Blender and the engine no longer agree on face {at} '
                              f'(Blender has {at_mesh[at].tolist()}, the engine {want[at].tolist()})')
        return backwards, perm

    def check(self, obj, scale: float) -> None:
        """The mesh must still be the engine object: same vertices, same triangles, same places."""
        mesh = self.mesh
        if len(mesh.vertices) != len(self.bmap) or len(mesh.polygons) != len(self.fids):
            raise RepairError(f'{self.name}: Blender and the engine no longer agree on the mesh '
                              f'({len(mesh.vertices)} vertices and {len(mesh.polygons)} faces here, '
                              f'{len(self.bmap)} and {len(self.fids)} expected)')
        limit = 1e-4 * max(scale, 1.0)
        co = local_coords(mesh)
        if len(co) and np.abs(co - self.local(obj.v[self.bmap])).max() > limit:
            raise RepairError(f'{self.name}: vertex positions drifted from the engine')
        if len(self.fids):
            mesh_corners = polygon_vertices(mesh)[self.polygons()]
            _backwards, perm = self.corners(obj.f)
            got = co[mesh_corners[np.arange(len(perm))[:, None], perm]]
            want = self.local(obj.v[obj.f])
            off = np.abs(got - want).max(axis=(1, 2))
            if off.max() > limit:
                at = int(np.argmax(off))
                raise RepairError(f'{self.name}: faces drifted from the engine (face {at}: '
                                  f'{np.round(got[at], 4).tolist()} instead of {np.round(want[at], 4).tolist()})')


def find_host(entry: dict, obj, meshes: list) -> object:
    """The imported mesh object that holds this primitive, proved by comparing positions."""
    scale = float(np.abs(obj.v).max()) if len(obj.v) else 1.0
    pattern = re.compile(re.escape(entry['base']) + r'(\.\d{3})?')
    for candidate in meshes:
        if pattern.fullmatch(candidate.name) is None:
            continue
        mesh = candidate.data
        if len(mesh.vertices) < entry['v1'] or len(mesh.polygons) < entry['p1']:
            continue
        co = local_coords(mesh)[entry['v0']:entry['v1']]
        world = co @ entry['frame'][:3, :3].T + entry['frame'][:3, 3]
        if np.abs(world - obj.v).max() > 1e-4 * max(scale, 1.0):
            continue
        corners = polygon_vertices(mesh)[entry['p0']:entry['p1']] - entry['v0']
        wanted = obj.v[obj.f]
        if np.linalg.det(entry['frame'][:3, :3]) < 0:
            corners = corners[:, ::-1]
        if np.abs(world[corners] - wanted).max() > 1e-4 * max(scale, 1.0):
            continue
        return candidate
    raise RepairError(f'{entry["name"]}: Blender\'s import of "{entry["base"]}" does not match the file')


def extract_part(host, entry: dict, name: str, first_fid: int) -> object:
    """A copy of the node's mesh holding only this primitive's triangles and vertices."""
    mesh = host.data.copy()
    mesh.name = f'{name}@repair'
    with edit(mesh) as bmesh_data:
        bmesh_data.verts.index_update()
        # Hold on to the vertices of this primitive before anything is deleted: deleting
        # renumbers the rest.
        outside = [v for v in bmesh_data.verts if not entry['v0'] <= v.index < entry['v1']]
        dead = [face for i, face in enumerate(bmesh_data.faces) if not entry['p0'] <= i < entry['p1']]
        if dead:
            bmesh.ops.delete(bmesh_data, geom=dead, context='FACES')
        loose_edges = [edge for edge in bmesh_data.edges if not edge.link_faces]
        if loose_edges:
            bmesh.ops.delete(bmesh_data, geom=loose_edges, context='EDGES')
        outside = [v for v in outside if v.is_valid]
        if outside:
            bmesh.ops.delete(bmesh_data, geom=outside, context='VERTS')
    if len(mesh.vertices) != entry['v1'] - entry['v0'] or len(mesh.polygons) != entry['p1'] - entry['p0']:
        raise RepairError(f'{name}: Blender\'s import of "{entry["base"]}" does not match the file')
    if any(p.loop_total != 3 for p in mesh.polygons):
        raise RepairError(f'{name}: Blender imported faces that are not triangles')
    material = None
    if len(mesh.materials):
        used = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get('material_index', used)
        material = mesh.materials[int(used[0])] if len(used) else mesh.materials[0]
    mesh.materials.clear()
    if material is not None:
        mesh.materials.append(material)
    mesh.polygons.foreach_set('material_index', np.zeros(len(mesh.polygons), dtype=np.int32))
    tag = mesh.attributes.new(FACE_TAG, 'INT', 'FACE')
    tag.data.foreach_set('value', np.arange(first_fid, first_fid + len(mesh.polygons), dtype=np.int32))
    mesh.update()
    return mesh


# -- the engine's weld grouping ----------------------------------------------------------------

def _weld_by_probe(weld, v: np.ndarray, eps: float):
    """Read the grouping out of the engine's own weld, by asking it to weld one probe face per vertex.

    Every probe face joins vertex ``i`` to two far-away anchor vertices, so no face collapses and
    the corner that survives on each face is the cluster of its vertex.
    """
    count = len(v)
    far = float(np.abs(v).max()) + 4.0 * eps + 1.0
    probe = Mesh(np.vstack([v, [[far, 0.0, 0.0], [far, 4.0 * eps + 1.0, 0.0]]]),
                 np.column_stack([np.arange(count), np.full(count, count), np.full(count, count + 1)]))
    weld(probe, eps)
    if len(probe.f) != count or len(probe.v) < 2:
        return None
    inverse = np.asarray(probe.f[:, 0], dtype=np.int64)
    kept = np.full(int(inverse.max()) + 1, count, dtype=np.int64)
    np.minimum.at(kept, inverse, np.arange(count))
    if not np.array_equal(v[kept], probe.v[:len(kept)]):
        return None
    return inverse, kept


def _weld_by_cells(v: np.ndarray, eps: float):
    """The same grouping computed here: vertices closer than eps are joined, transitively."""
    count = len(v)
    key = np.floor(v / eps).astype(np.int64)
    key -= key.min(axis=0)
    dims = key.max(axis=0) + 1
    flat = key[:, 0] + key[:, 1] * dims[0] + key[:, 2] * dims[0] * dims[1]
    order = np.argsort(flat)
    sorted_flat = flat[order]
    parent = list(range(count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                shifted = flat + dx + dy * dims[0] + dz * dims[0] * dims[1]
                left = np.searchsorted(sorted_flat, shifted, 'left')
                right = np.searchsorted(sorted_flat, shifted, 'right')
                hits = right - left
                total = int(hits.sum())
                if total == 0:
                    continue
                i = np.repeat(np.arange(count), hits)
                starts = np.cumsum(hits) - hits
                offs = np.arange(total) - np.repeat(starts, hits)
                j = order[np.repeat(left, hits) + offs]
                close = (j > i) & (np.linalg.norm(v[i] - v[j], axis=1) <= eps)
                for a, b in zip(i[close].tolist(), j[close].tolist()):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    roots = np.fromiter((find(i) for i in range(count)), dtype=np.int64, count=count)
    _, inverse = np.unique(roots, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1).astype(np.int64)
    kept = np.full(int(inverse.max()) + 1, count, dtype=np.int64)
    np.minimum.at(kept, inverse, np.arange(count))
    return inverse, kept


def weld_clusters(v: np.ndarray, eps: float):
    """``(cluster of every vertex, the vertex kept for every cluster)`` as the engine's weld decides it."""
    if len(v) == 0 or eps <= 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    weld = getattr(engine_repair, '_weld', None)
    if weld is not None:
        found = _weld_by_probe(weld, v, eps)
        if found is not None:
            return found
    return _weld_by_cells(v, eps)


# -- one operation on one part -----------------------------------------------------------------

def kept_faces(after, part) -> np.ndarray:
    """The face ids the engine kept, read from the tags it carried along."""
    colors = after.face_colors
    if colors is None or len(colors) != len(after.f):
        raise RepairError(f'{part.name}: the engine did not report which faces it kept')
    return np.rint(colors[:, 0]).astype(np.int64)


def weld_by_position(v: np.ndarray):
    """The engine's exact weld as the engine applies it: nothing changes unless positions repeat.

    ``(id of every vertex after the weld, the vertex that stands for each id)``.
    """
    weld_id, first = topology.exact_weld(v)
    if len(first) == len(v):
        return np.arange(len(v), dtype=np.int64), np.arange(len(v), dtype=np.int64)
    return weld_id, first


def uv_signatures(mesh) -> np.ndarray:
    """One number per vertex that is equal exactly when the UVs at its corners are the same set.

    A vertex at a UV seam has corners with different UVs; two such vertices may only be merged
    when every layer agrees, corner for corner.
    """
    count = len(mesh.vertices)
    signature = np.zeros(count, dtype=np.uint64)
    if count == 0 or len(mesh.loops) == 0:
        return signature
    owner = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get('vertex_index', owner)
    for layer in mesh.uv_layers:
        bits = layer_values(layer, 2).astype(np.float32).view(np.uint32).astype(np.uint64)
        mixed = (bits[:, 0] * np.uint64(0x9E3779B97F4A7C15)) ^ (bits[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F))
        mixed ^= mixed >> np.uint64(29)
        mixed *= np.uint64(0xBF58476D1CE4E5B9)
        mixed ^= mixed >> np.uint64(32)
        np.add.at(signature, owner, mixed)
    return signature


def keep_faces(part: Part, keep: np.ndarray) -> None:
    """Leave only the faces the engine kept, in the engine's order."""
    ids = face_ids(part.mesh)
    gone = np.flatnonzero(~np.isin(ids, keep))
    if len(gone):
        with edit(part.mesh) as bmesh_data:
            bmesh_data.faces.ensure_lookup_table()
            bmesh.ops.delete(bmesh_data, geom=[bmesh_data.faces[int(p)] for p in gone], context='FACES')
    left = face_ids(part.mesh)
    place = np.searchsorted(keep, left)
    inside = place < len(keep)
    same = len(left) == len(keep) and bool(inside.all()) and np.array_equal(keep[place], left)
    if not same:
        raise RepairError(f'{part.name}: the faces left in Blender are not the faces the engine kept')
    part.fids = keep


def apply_weld(part: Part, before_v: np.ndarray, after, distance: float) -> None:
    inverse, kept = weld_clusters(before_v, distance)
    if len(kept) != len(after.v):
        raise RepairError('weld: the engine and Blender disagree on which vertices to merge')
    mesh = part.mesh
    cluster = inverse[part.bmap]
    # The engine merges every vertex of a cluster. Blender merges two mesh vertices only when
    # their UVs agree as well, so a seam in the texture stays a seam; the first vertex of each
    # (cluster, UV) group stands for the group.
    signature = uv_signatures(mesh)
    order = np.lexsort((np.arange(len(cluster)), signature, cluster))
    fresh = np.ones(len(order), dtype=bool)
    fresh[1:] = (cluster[order[1:]] != cluster[order[:-1]]) | (signature[order[1:]] != signature[order[:-1]])
    into = np.empty(len(cluster), dtype=np.int64)
    into[order] = order[np.flatnonzero(fresh)][np.cumsum(fresh) - 1]
    stays = into == np.arange(len(into))
    if not stays.all():
        with edit(mesh) as bmesh_data:
            bmesh_data.verts.ensure_lookup_table()
            movers = np.flatnonzero(~stays)
            bmesh.ops.weld_verts(bmesh_data, targetmap={bmesh_data.verts[int(b)]: bmesh_data.verts[int(into[b])]
                                                         for b in movers})
    # The vertices that stay keep their order; the engine's vertex k is now mesh vertex rank(into[vmap[k]]).
    part.vmap = (np.cumsum(stays) - 1)[into[part.vmap[kept]]]
    part.bmap = cluster[stays]
    # A face the engine dropped (two corners in one cluster) may still stand in Blender when
    # its corners sit on a UV seam.
    keep_faces(part, kept_faces(after, part))


def apply_clean(part: Part, before_f: np.ndarray, after) -> None:
    keep = kept_faces(after, part)
    position = {int(fid): i for i, fid in enumerate(part.fids)}
    used = np.zeros(len(part.vmap), dtype=bool)
    used[before_f[[position[int(fid)] for fid in keep]].reshape(-1)] = True
    keep_faces(part, keep)
    mesh = part.mesh
    # What stands after the faces are gone is what the remaining faces use: a mesh vertex that
    # only held dropped faces at a UV seam is loose and goes, even when its engine vertex stays.
    stays = np.zeros(len(mesh.vertices), dtype=bool)
    if len(mesh.polygons):
        stays[polygon_vertices(mesh).reshape(-1)] = True
    with edit(mesh) as bmesh_data:
        loose = [v for v in bmesh_data.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bmesh_data, geom=loose, context='VERTS')
    mesh_rank = np.cumsum(stays) - 1
    engine_rank = np.cumsum(used) - 1
    bmap = np.full(len(part.bmap), -1, dtype=np.int64)
    bmap[stays] = engine_rank[part.bmap[stays]]
    vmap = np.full(len(after.v), -1, dtype=np.int64)
    vmap[bmap[stays]] = mesh_rank[stays]
    part.bmap = bmap[stays]
    part.vmap = vmap


def apply_fill_holes(part: Part, before_v: np.ndarray, before_f: np.ndarray, after, first_fid: int) -> int:
    weld_id, first = weld_by_position(before_v)
    part.vmap = part.vmap[first]
    part.bmap = weld_id[part.bmap]
    old = len(before_f)
    if len(after.f) < old or not np.array_equal(after.f[:old], weld_id[before_f]):
        bad = np.flatnonzero((after.f[:old] != weld_id[before_f]).any(axis=1)) if len(after.f) >= old else np.zeros(1, dtype=np.int64)
        raise RepairError(f'fill_holes: {part.name}: the engine changed faces it should have kept '
                          f'(face {int(bad[0])}: {after.f[int(bad[0])].tolist()} instead of {weld_id[before_f][int(bad[0])].tolist()})')
    new_faces = after.f[old:]
    if len(new_faces) == 0:
        return first_fid
    welded_faces = weld_id[before_f]
    boundary = {(int(a), int(b)) for a, b in topology.analyze(before_v[first], welded_faces, 1e-9, deep=False)['boundary_edges'].tolist()}
    owner: dict[tuple[int, int], int] = {}
    for fi, (a, b, c) in enumerate(welded_faces.tolist()):
        for u, w in ((a, b), (b, c), (c, a)):
            if (min(u, w), max(u, w)) in boundary:
                owner[(u, w)] = fi
    mesh = part.mesh
    polygons = part.polygons()
    backwards, perm = part.corners(welded_faces)
    # Corner j of engine face fi, as the mesh numbers it.
    corners = polygon_vertices(mesh)[polygons]
    loops = loop_starts(mesh)[polygons][:, None] + np.arange(3)[None, :]
    smooth = np.empty(len(mesh.polygons), dtype=bool)
    mesh.polygons.foreach_get('use_smooth', smooth)
    smooth = smooth[polygons]
    uv_values = [(layer.name, layer_values(layer, 2)) for layer in mesh.uv_layers]
    color_values = [(layer.name, layer.data_type, layer_values(layer, 4))
                    for layer in mesh.color_attributes if layer.domain == 'CORNER']
    fid = first_fid
    with edit(mesh) as bmesh_data:
        tag = bmesh_data.faces.layers.int[FACE_TAG]
        uv_layers = [bmesh_data.loops.layers.uv[name] for name, _ in uv_values]
        color_layers = [(bmesh_data.loops.layers.color if kind == 'BYTE_COLOR' else bmesh_data.loops.layers.float_color)[name]
                        for name, kind, _ in color_values]
        bmesh_data.verts.ensure_lookup_table()
        for a, b, c in new_faces.tolist():
            # Each new face runs along a boundary edge against the face that owns it; it takes
            # that face's vertex and UV at both ends, so the texture carries on across the patch.
            found = []
            for x, y in ((a, b), (b, c), (c, a)):
                fi = owner.get((y, x))
                if fi is None:
                    hits = np.argwhere(welded_faces == x)
                    if len(hits) == 0:
                        raise RepairError('fill_holes: a patch vertex belongs to no face')
                    fi, j = int(hits[0, 0]), int(hits[0, 1])
                else:
                    j = int(np.flatnonzero(welded_faces[fi] == x)[0])
                k = int(perm[fi, j])
                found.append((int(corners[fi, k]), int(loops[fi, k]), bool(smooth[fi])))
            # The patch is listed against the grain when the face it is sewn to is.
            if backwards[fi]:
                found = [found[0], found[2], found[1]]
            try:
                face = bmesh_data.faces.new([bmesh_data.verts[v] for v, _, _ in found])
            except ValueError as error:
                raise RepairError(f'fill_holes: Blender cannot add a face that is already there ({error})') from None
            face.smooth = found[0][2]
            face[tag] = fid
            for loop, (_, source, _smooth) in zip(face.loops, found):
                for layer, (_, values) in zip(uv_layers, uv_values):
                    loop[layer].uv = tuple(float(x) for x in values[source])
                for layer, (_, _, values) in zip(color_layers, color_values):
                    loop[layer] = tuple(float(x) for x in values[source])
            fid += 1
    part.fids = np.concatenate([part.fids, np.arange(first_fid, fid, dtype=np.int64)])
    return fid


def apply_flips(part: Part, before_f: np.ndarray, after_f: np.ndarray, welded: np.ndarray | None = None) -> None:
    """Turn around the faces the engine turned around."""
    old = before_f if welded is None else welded[before_f]
    same = (after_f == old).all(axis=1)
    turned = (after_f == old[:, ::-1]).all(axis=1) & ~same
    if not (turned | same).all():
        raise RepairError('the engine reordered faces in a way this repair does not know')
    # A mesh face that already runs against the engine's winding (a mirrored node) shows the
    # engine's turn and stays as it is.
    backwards, _ = part.corners(old)
    flip_faces(part.mesh, part.polygons()[turned & ~backwards])


def apply_merge(parts: dict, selected: list, joined, scale: float) -> Part:
    """Join the selected parts into one mesh, in the frame of the first."""
    base = parts[selected[0]]
    if any(part.mesh.shape_keys is not None for part in (parts[o] for o in selected)):
        raise RepairError('merge: joining objects that carry shape keys (morph targets) is not supported, '
                          'because the targets would be lost')
    materials: list = []
    fids, vmap, bmap = [], [], []
    # The engine numbers the merged vertices by its own vertex counts; the mesh by its own
    # (a UV seam leaves Blender with more vertices than the engine has).
    mesh_offset = 0
    engine_offset = 0
    result = bmesh.new()
    for obj in selected:
        part = parts[obj]
        mesh = part.mesh
        if part is not base:
            mesh = part.mesh.copy()
            relative = base.to_local @ part.frame
            co = local_coords(mesh) @ relative[:3, :3].T + relative[:3, 3]
            mesh.vertices.foreach_set('co', np.ascontiguousarray(co, dtype=np.float32).ravel())
            mesh.update()
        # In the merged mesh every face must run the way the engine lists it: the base may be a
        # mirrored node, the others may be mirrored against it. Custom normals are stored
        # relative to the face, so they follow by themselves.
        backwards, _ = part.corners(obj.f)
        if backwards.any():
            flip_faces(mesh, part.polygons()[backwards], reset_normals=False)
        material = mesh.materials[0] if len(mesh.materials) else None
        if not any(material is known for known in materials):
            materials.append(material)
        slot = next(i for i, known in enumerate(materials) if known is material)
        before = len(result.faces)
        result.from_mesh(mesh)
        faces = list(result.faces)
        for face in faces[before:]:
            face.material_index = slot
        if mesh is not part.mesh:
            bpy.data.meshes.remove(mesh)
        fids.append(part.fids)
        vmap.append(part.vmap + mesh_offset)
        bmap.append(part.bmap + engine_offset)
        mesh_offset += len(part.mesh.vertices)
        engine_offset += len(obj.v)
    mesh = bpy.data.meshes.new(f'{joined.name}@repair')
    result.to_mesh(mesh)
    result.free()
    for material in materials:
        mesh.materials.append(material)
    mesh.update()
    part = Part(joined.name, mesh, base.host, {'frame': base.frame, 'rest': base.rest}, np.concatenate(fids))
    # True when the merged part is the node's first material group: it then keeps the node's name.
    part.merged_first = base.primitive == 0
    part.vmap, part.bmap = np.concatenate(vmap), np.concatenate(bmap)
    part.check(joined, scale)
    return part


# -- the run -----------------------------------------------------------------------------------

def read_spec(argv: list[str]) -> dict:
    if not argv:
        raise RepairError('usage: blender -b --factory-startup --python repair.py -- spec.json')
    with open(argv[0], 'r', encoding='utf-8') as handle:
        spec = json.load(handle)
    if not isinstance(spec, dict) or not spec.get('path') or not spec.get('out'):
        raise RepairError('the spec needs "path" (the model to repair) and "out" (the file to write)')
    return spec


def targets(objects: list, names):
    """The objects an operation applies to, as the engine picks them."""
    if not names:
        return list(objects), []
    wanted = set(names)
    found = [o for o in objects if o.name in wanted]
    return found, sorted(wanted - {o.name for o in found})


def run_operations(spec: dict, shadow, parts: list, scale: float, tol: float, ground: float) -> list[str]:
    operations = [str(op) for op in spec.get('operations') or []]
    if not operations:
        raise RepairError(f'give at least one operation; choose from {", ".join(engine_repair.OPERATIONS)}')
    options = {
        'ground': ground, 'tol': tol, 'eps': spec.get('eps'), 'grid': spec.get('grid'),
        'names': list(spec.get('objects') or []) or None, 'axis': spec.get('axis') or 'z', 'mode': spec.get('mode'),
        'translate': spec.get('translate'), 'rotate': spec.get('rotate'), 'scale': spec.get('scale'),
        'max_perimeter': spec.get('maxPerimeter'), 'target': spec.get('target'),
    }
    log: list[str] = []
    next_fid = int(max((int(fid) for part in parts for fid in part.fids), default=-1)) + 1
    for op in operations:
        if op not in engine_repair.OPERATIONS:
            raise RepairError(f'unknown operation {op!r}; choose from {list(engine_repair.OPERATIONS)}')
        by_object = {obj: part for obj, part in zip(shadow.objects, parts)}
        before = {obj: (obj.v.copy(), obj.f.copy()) for obj in shadow.objects}
        selected, missing = targets(shadow.objects, options['names'])
        # The engine does the repair and writes the log line; Blender follows.
        try:
            log.extend(engine_repair.apply_operations(shadow, [op], **options))
        except ValueError as error:
            raise RepairError(str(error)) from None
        if not missing:
            if op == 'weld':
                distance = options['eps'] if options['eps'] is not None else tol
                for obj in selected:
                    apply_weld(by_object[obj], before[obj][0], obj, distance)
            elif op == 'clean':
                for obj in selected:
                    apply_clean(by_object[obj], before[obj][1], obj)
            elif op == 'fill_holes':
                for obj in selected:
                    next_fid = apply_fill_holes(by_object[obj], before[obj][0], before[obj][1], obj, next_fid)
            elif op == 'fix_normals':
                for obj in selected:
                    weld_id, first = weld_by_position(before[obj][0])
                    part = by_object[obj]
                    part.vmap, part.bmap = part.vmap[first], weld_id[part.bmap]
                    apply_flips(part, before[obj][1], obj.f, weld_id)
            elif op == 'transform':
                for obj in selected:
                    apply_flips(by_object[obj], before[obj][1], obj.f)
            elif op == 'merge' and len(selected) >= 2:
                joined = apply_merge(by_object, selected, shadow.objects[-1], scale)
                parts[:] = [by_object[obj] for obj in shadow.objects[:-1]] + [joined]
                by_object = {obj: part for obj, part in zip(shadow.objects, parts)}
        for obj, part in by_object.items():
            part.write_positions(obj.v)
            part.check(obj, scale)
    return log


def claim_name(obj, name: str) -> None:
    other = bpy.data.objects.get(name)
    if other is not None and other is not obj:
        other.name = f'{name}_'
    obj.name = name


def clone_object(host):
    """A second object with the same place, parent and animation as ``host``."""
    clone = bpy.data.objects.new(host.name, host.data)
    for collection in host.users_collection:
        collection.objects.link(clone)
    clone.parent = host.parent
    clone.matrix_parent_inverse = host.matrix_parent_inverse.copy()
    clone.matrix_world = host.matrix_world.copy()
    if host.animation_data is not None and host.animation_data.action is not None:
        data = clone.animation_data_create()
        data.action = host.animation_data.action
        if hasattr(data, 'action_slot') and hasattr(host.animation_data, 'action_slot'):
            data.action_slot = host.animation_data.action_slot
    return clone


def build_mesh(obj, group: list) -> object:
    """Give the object one mesh made of its parts, each face on the slot of its own material."""
    result = bmesh.new()
    materials: list = []
    keyed: list = []
    for part in group:
        offset = len(result.verts)
        if part.mesh.shape_keys is not None:
            keyed.append((part, offset))
        base = len(materials)
        if len(part.mesh.materials) > 1:
            # Only a merged part has several materials; its faces already point at the right slots.
            materials.extend(part.mesh.materials)
        else:
            material = part.mesh.materials[0] if len(part.mesh.materials) else None
            if not any(material is known for known in materials):
                materials.append(material)
            base = next(i for i, known in enumerate(materials) if known is material)
        before = len(result.faces)
        result.from_mesh(part.mesh)
        faces = list(result.faces)
        for face in faces[before:]:
            face.material_index += base
    mesh = bpy.data.meshes.new(obj.name)
    result.to_mesh(mesh)
    result.free()
    for material in materials:
        mesh.materials.append(material)
    mesh.update()
    old = obj.data
    obj.data = mesh
    if keyed:
        # Shape keys are copied by hand: a mesh read into bmesh without them loses them.
        names = [block.name for block in keyed[0][0].mesh.shape_keys.key_blocks]
        rest = local_coords(mesh)
        for name in names:
            key = obj.shape_key_add(name=name, from_mix=False)
            values = rest.copy()
            for part, offset in keyed:
                block = part.mesh.shape_keys.key_blocks.get(name)
                if block is None:
                    continue
                count = len(part.mesh.vertices)
                co = np.empty(count * 3, dtype=np.float32)
                block.data.foreach_get('co', co)
                values[offset:offset + count] = co.reshape(-1, 3)
            key.data.foreach_set('co', np.ascontiguousarray(values, dtype=np.float32).ravel())
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return mesh


def split_runs(group: list) -> list:
    """The parts of one node that can share an object.

    The engine names the primitives of a node "<node>", "<node>.1", "<node>.2", so only a run that
    starts at the first primitive keeps its names when it shares an object. Any other part needs an
    object of its own, named after it.
    """
    runs: list = []
    for part in group:
        if runs and runs[-1][0].primitive == 0 and part.primitive == runs[-1][-1].primitive + 1:
            runs[-1].append(part)
        else:
            runs.append([part])
    return runs


def assemble(parts: list, joined: Part | None) -> list:
    """Put the parts back on the file's objects. One object per glTF node; the merged part comes last."""
    by_host: dict = {}
    for part in parts:
        by_host.setdefault(part.host, []).append(part)
    final: list = []          # (object, its parts, the name the engine expects for it)
    placed = set()
    for part in parts:
        if part is joined or part.host in placed:
            continue
        placed.add(part.host)
        runs = split_runs(by_host[part.host])
        final.append((part.host, runs[0], runs[0][0].name))
        for run in runs[1:]:
            clone = clone_object(part.host)
            for member in run:
                member.host = clone
            final.append((clone, run, run[0].name))
    if joined is not None:
        host = joined.host
        others = [part for part in by_host[host] if part is not joined]
        if not others:
            final = [item for item in final if item[0] is not host]
            final.append((host, [joined], joined.name))
        elif joined.merged_first:
            # The merged part takes the node's name; the node's other materials ride along behind it,
            # where the engine still reads them as "<node>.1", "<node>.2".
            final = [item for item in final if item[0] is not host]
            ride = []
            for part in others:
                if part.primitive != len(ride) + 1:
                    break
                ride.append(part)
            final.append((host, [joined] + ride, joined.name))
        else:
            clone = clone_object(host)
            joined.host = clone
            final.append((clone, [joined], joined.name))
    for obj, _group, name in final:
        claim_name(obj, name)
    for obj, group, _name in final:
        build_mesh(obj, group)
    return [obj for obj, _group, _name in final]


def check_rest_pose(objects: list, parts: list) -> None:
    """The engine reads a node's own transform and ignores animation; the export must be in that pose."""
    rest = {part.host: part.rest for part in parts}
    scene = bpy.context.scene
    frame = scene.frame_current
    for attempt in range(2):
        bpy.context.view_layer.update()
        off = [obj for obj in objects
               if np.abs(np.array(obj.matrix_world, dtype=np.float64) - rest[obj]).max() > 1e-4]
        if not off:
            return
        if attempt > 0 or not any(obj.animation_data is not None and obj.animation_data.action is not None for obj in off):
            names = ', '.join(obj.name for obj in off)
            raise RepairError(f'{names}: Blender shows the object away from the pose the file stores, '
                              'so the repaired file would not be read at the same place')
        # Animated: look for the frame that shows the stored pose.
        found = False
        for candidate in range(scene.frame_start, scene.frame_end + 1):
            scene.frame_set(candidate)
            if all(np.abs(np.array(obj.matrix_world, dtype=np.float64) - rest[obj]).max() <= 1e-4 for obj in off):
                found = True
                break
        if not found:
            scene.frame_set(frame)
            names = ', '.join(obj.name for obj in off)
            raise RepairError(f'{names}: the animation never shows the pose the file stores, '
                              'so the repaired file could not be read at the same place')


def export(path: str, tangents: bool) -> None:
    for mesh in bpy.data.meshes:
        if FACE_TAG in mesh.attributes:
            mesh.attributes.remove(mesh.attributes[FACE_TAG])
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    options = {
        'filepath': path, 'check_existing': False, 'export_format': 'GLB', 'use_selection': False,
        'export_apply': False, 'export_yup': True, 'export_materials': 'EXPORT', 'export_image_format': 'AUTO',
        'export_texcoords': True, 'export_normals': True, 'export_tangents': tangents,
        'export_cameras': True, 'export_lights': True, 'export_animations': True, 'export_skins': True,
        'export_morph': True, 'export_extras': False, 'export_attributes': False,
        'export_vertex_color': 'ACTIVE', 'export_all_vertex_colors': True,
        'export_active_vertex_color_when_no_material': True,
    }
    names = {p.identifier for p in bpy.ops.export_scene.gltf.get_rna_type().properties}
    bpy.ops.export_scene.gltf(**{k: v for k, v in options.items() if k in names or k == 'filepath'})


def main() -> None:
    spec = read_spec(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    path = os.path.abspath(spec['path'])
    out = os.path.abspath(spec['out'])
    if not os.path.isfile(path):
        raise RepairError(f'file not found: {path}')
    if model_io.gltf_features(path)['skins'] > 0:
        raise RepairError(RIGGED)
    up = spec.get('up') if spec.get('up') in ('y', 'z') else 'auto'
    ground = spec.get('ground', 'auto')
    if not isinstance(ground, (int, float)) or isinstance(ground, bool):
        if ground not in ('auto', 'lowest'):
            raise RepairError(f'ground must be "auto", "lowest" or a number, got {ground!r}')
    shadow = model_io.load(path, up=up)
    before = analyze(shadow, path=path, ground=ground, tolerance=spec.get('tolerance'), deep=False)
    tol = float(spec['tolerance']) if spec.get('tolerance') is not None else before['tolerance']
    plan = read_plan(path, up)
    if ([entry['name'] for entry in plan] != [obj.name for obj in shadow.objects]
            or any(len(o.v) != e['v1'] - e['v0'] or len(o.f) != e['p1'] - e['p0'] for o, e in zip(shadow.objects, plan))):
        raise RepairError('the file was read differently by the engine and by Blender')

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path, merge_vertices=False)
    bpy.context.view_layer.update()
    if any(obj.type == 'ARMATURE' for obj in bpy.data.objects):
        raise RepairError(RIGGED)
    imported = [obj for obj in bpy.data.objects if obj.type == 'MESH']
    scale = max(float(np.abs(shadow.bbox()[1] - shadow.bbox()[0]).max()), 1e-9)

    parts: list[Part] = []
    first_fid = 0
    for entry, obj in zip(plan, shadow.objects):
        host = find_host(entry, obj, imported)
        mesh = extract_part(host, entry, entry['name'], first_fid)
        part = Part(entry['name'], mesh, host, entry, np.arange(first_fid, first_fid + len(mesh.polygons)))
        part.check(obj, scale)
        parts.append(part)
        first_fid += len(mesh.polygons)
    # Every engine face carries its id as a colour tag, so the engine's own functions can say
    # which faces survived an operation.
    for obj, part in zip(shadow.objects, parts):
        obj.face_colors = np.repeat(part.fids.reshape(-1, 1).astype(np.float64), 3, axis=1)

    log = run_operations(spec, shadow, parts, scale, tol, before['ground'])
    merged = parts[-1] if len(parts) != len(plan) else None
    objects = assemble(parts, merged)
    for obj in list(bpy.data.objects):
        # Meshes the importer added on its own (a bone shape, for instance) are not part of the model.
        if obj.type == 'MESH' and obj not in objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    check_rest_pose(objects, parts)
    gltf, _ = model_io._gltf_json(path)
    tangents = any('TANGENT' in prim.get('attributes', {})
                   for mesh in gltf.get('meshes', []) for prim in mesh.get('primitives', []))
    export(out, tangents)
    features = model_io.gltf_features(out)
    after = analyze(shadow, path=out, ground=ground, tolerance=tol)
    report = {
        'before': {'errors': before['summary']['error'], 'warnings': before['summary']['warning'],
                   'info': before['summary']['info'], 'ground': before['ground'], 'tolerance': before['tolerance']},
        'after': {'text': after['text'], 'errors': after['summary']['error'],
                  'warnings': after['summary']['warning'], 'info': after['summary']['info']},
    }
    print('RESULT ' + json.dumps({'log': log, 'format': 'gltf' if out.lower().endswith('.gltf') else 'glb',
                                  'features': features, 'report': report}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (RepairError, model_io.LoadError) as error:
        sys.stderr.write(f'ERROR: {error}\n')
        sys.stderr.flush()
        sys.exit(2)
    except Exception as error:  # noqa: BLE001 - the caller shows the message
        traceback.print_exc()
        sys.stderr.write(f'ERROR: {type(error).__name__}: {error}\n')
        sys.stderr.flush()
        sys.exit(2)
