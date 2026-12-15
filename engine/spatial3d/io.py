"""File format readers and writers: OBJ/MTL, STL, PLY, OFF, glTF and GLB.

Readers bake node transforms into world space and convert Y-up files (glTF) to
the engine's Z-up frame. Triangle soups without shared indices (STL, and PLY
or OBJ files written that way) are kept as they are: the topology analysis
welds identical positions itself so that seams can still be reported.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import struct
from urllib.parse import unquote

import numpy as np

from .scene import Mesh, Scene, linear_to_srgb, rgb, srgb_to_linear

MAX_TRIANGLES = 2_000_000

FORMATS = {'.obj': 'obj', '.stl': 'stl', '.ply': 'ply', '.off': 'off', '.gltf': 'gltf', '.glb': 'glb'}


class LoadError(Exception):
    """The file cannot be read as a 3D model."""


def sniff(path: str) -> str:
    """Identify a format from the first bytes when the extension is unknown."""
    with open(path, 'rb') as fh:
        head = fh.read(256)
    if head[:4] == b'glTF':
        return 'glb'
    if head.lstrip()[:3] == b'ply':
        return 'ply'
    if head.lstrip()[:3] == b'OFF':
        return 'off'
    text = head.decode('utf-8', 'replace')
    if re.search(r'^\s*(solid|facet|vertex)\b', text, re.M):
        return 'stl'
    if re.search(r'^\s*(v|f|o|g|mtllib|usemtl)\s', text, re.M):
        return 'obj'
    raise LoadError(f'cannot identify the 3D format of "{path}"')


def load(path: str, up: str = 'auto') -> Scene:
    """Load a model file into a Z-up scene.

    ``up`` is 'auto' (glTF is Y-up, everything else Z-up), 'y' or 'z'.
    """
    if not os.path.isfile(path):
        raise LoadError(f'file not found: {path}')
    ext = os.path.splitext(path)[1].lower()
    fmt = FORMATS.get(ext)
    if fmt is None:
        fmt = sniff(path)
    reader = {'obj': _read_obj, 'stl': _read_stl, 'ply': _read_ply, 'off': _read_off,
              'gltf': _read_gltf, 'glb': _read_gltf}[fmt]
    scene = reader(path)
    scene.source_format = fmt
    if up not in ('auto', 'y', 'z'):
        raise LoadError(f'up must be auto, y or z, got {up!r}')
    axis = ('y' if fmt in ('gltf', 'glb') else 'z') if up == 'auto' else up
    scene.up = axis
    if axis == 'y':
        for o in scene.objects:
            o.v = np.stack([o.v[:, 0], -o.v[:, 2], o.v[:, 1]], axis=1)
    for o in scene.objects:
        if len(o.v) and not np.isfinite(o.v).all():
            raise LoadError(f'object "{o.name}" has non-finite vertex coordinates')
    total = sum(len(o.f) for o in scene.objects)
    if total > MAX_TRIANGLES:
        raise LoadError(f'{total} triangles exceed the {MAX_TRIANGLES} limit')
    if total == 0:
        raise LoadError('the file contains no triangles')
    return scene


# --------------------------------------------------------------------------- OBJ

def _read_mtl(path: str) -> dict[str, np.ndarray]:
    colors: dict[str, np.ndarray] = {}
    if not os.path.isfile(path):
        return colors
    name = None
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        for raw in fh:
            parts = raw.split()
            if len(parts) < 2:
                continue
            if parts[0] == 'newmtl':
                name = parts[1]
            elif parts[0] == 'Kd' and name and len(parts) >= 4:
                try:
                    colors[name] = rgb([float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError:
                    pass
    return colors


def _read_obj(path: str) -> Scene:
    verts: list[tuple[float, float, float]] = []
    vcols: list[tuple[float, float, float]] = []
    groups: dict[str, dict] = {}
    order: list[str] = []
    current = ''
    current_mat = None
    mtllibs: list[str] = []
    warnings: list[str] = []
    stem = os.path.splitext(os.path.basename(path))[0]

    def group(name: str) -> dict:
        if name not in groups:
            groups[name] = {'tris': [], 'mats': []}
            order.append(name)
        return groups[name]

    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line[0] == '#':
                continue
            parts = line.split()
            head = parts[0]
            try:
                if head == 'v':
                    if len(parts) < 4:
                        continue
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
                    if len(parts) >= 7:
                        vcols.append((float(parts[4]), float(parts[5]), float(parts[6])))
                elif head == 'f':
                    n = len(verts)
                    idx = []
                    for tok in parts[1:]:
                        i = int(tok.split('/')[0])
                        idx.append(i - 1 if i > 0 else n + i)
                    if len(idx) < 3:
                        continue
                    g = group(current)
                    for k in range(1, len(idx) - 1):
                        g['tris'].append((idx[0], idx[k], idx[k + 1]))
                        g['mats'].append(current_mat)
                elif head in ('o', 'g'):
                    current = line.split(None, 1)[1].strip() if len(parts) > 1 else ''
                elif head == 'usemtl':
                    current_mat = line.split(None, 1)[1].strip() if len(parts) > 1 else None
                elif head == 'mtllib':
                    if len(parts) > 1:
                        mtllibs.append(line.split(None, 1)[1].strip())
            except ValueError as error:
                raise LoadError(f'{path}: line {lineno}: {error}') from error
    if not verts:
        raise LoadError('OBJ file has no vertices')

    materials: dict[str, np.ndarray] = {}
    base = os.path.dirname(path)
    for lib in mtllibs:
        materials.update(_read_mtl(os.path.join(base, lib)))
    v = np.asarray(verts, dtype=np.float64)
    vc = np.asarray(vcols, dtype=np.float64) if len(vcols) == len(verts) else None
    objects: list[Mesh] = []
    for key in order:
        g = groups[key]
        if not g['tris']:
            continue
        tris = np.asarray(g['tris'], dtype=np.int64)
        if tris.min() < 0 or tris.max() >= len(v):
            raise LoadError(f'object "{key or stem}" references a vertex outside the file')
        used, inverse = np.unique(tris.reshape(-1), return_inverse=True)
        faces = inverse.reshape(-1, 3)
        mats = g['mats']
        face_colors = None
        uniform = None
        material = None
        if any(m is not None for m in mats):
            cols = np.array([materials.get(m, np.array([0.7, 0.7, 0.7])) if m is not None else np.array([0.7, 0.7, 0.7])
                             for m in mats], dtype=np.float64)
            rounded = np.round(cols, 3)
            if len(np.unique(rounded, axis=0)) == 1:
                uniform = cols[0]
                material = next(m for m in mats if m is not None)
            else:
                face_colors = cols
        elif vc is not None:
            face_colors = vc[tris].mean(axis=1)
        objects.append(Mesh(v[used], faces, key or stem, color=uniform, face_colors=face_colors, material=material))
    if not objects:
        raise LoadError('OBJ file has no faces')
    if not any(o.name for o in objects):
        warnings.append('OBJ file names no objects; using the file name')
    return Scene(objects, warnings=warnings)


def _write_obj(scene: Scene, path: str) -> None:
    stem = os.path.splitext(os.path.basename(path))[0]
    mtl_name = f'{stem}.mtl'
    materials: dict[str, np.ndarray] = {}
    lines: list[str] = ['# written by spatial3d']
    offset = 0
    for index, o in enumerate(scene.objects):
        lines.append(f'o {o.name or f"object{index}"}')
        lines.extend(f'v {x:.6g} {y:.6g} {z:.6g}' for x, y, z in o.v)
        if o.face_colors is not None and len(o.face_colors) == len(o.f):
            keys = []
            for c in o.face_colors:
                key = 'm%02x%02x%02x' % tuple(int(round(float(x) * 255)) for x in np.clip(c, 0, 1))
                materials.setdefault(key, np.clip(c, 0, 1))
                keys.append(key)
            lines.append('s off')
            for (a, b, c), key in zip(o.f + offset + 1, keys):
                lines.append(f'usemtl {key}')
                lines.append(f'f {a} {b} {c}')
        else:
            if o.color is not None:
                key = 'm%02x%02x%02x' % tuple(int(round(float(x) * 255)) for x in np.clip(o.color, 0, 1))
                materials.setdefault(key, np.clip(o.color, 0, 1))
                lines.append(f'usemtl {key}')
            lines.extend(f'f {a} {b} {c}' for a, b, c in o.f + offset + 1)
        offset += len(o.v)
    if materials:
        lines.insert(1, f'mtllib {mtl_name}')
        with open(os.path.join(os.path.dirname(path), mtl_name), 'w', encoding='utf-8') as fh:
            for key, c in materials.items():
                fh.write(f'newmtl {key}\nKd {c[0]:.6g} {c[1]:.6g} {c[2]:.6g}\n')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


# --------------------------------------------------------------------------- STL

def _read_stl(path: str) -> Scene:
    with open(path, 'rb') as fh:
        data = fh.read()
    name = os.path.splitext(os.path.basename(path))[0]
    if len(data) >= 84:
        count = struct.unpack('<I', data[80:84])[0]
        if count > 0 and 84 + 50 * count == len(data):
            dtype = np.dtype([('n', '<f4', (3,)), ('v', '<f4', (3, 3)), ('attr', '<u2')])
            recs = np.frombuffer(data, dtype=dtype, count=count, offset=84)
            tris = recs['v'].astype(np.float64).reshape(-1, 3)
            return Scene([Mesh(tris, np.arange(len(tris)).reshape(-1, 3), name)])
    text = data.decode('utf-8', 'replace')
    found = re.findall(r'vertex\s+(\S+)\s+(\S+)\s+(\S+)', text)
    if len(found) < 3:
        raise LoadError('STL file has no triangles')
    tris = np.asarray(found, dtype=np.float64)
    tris = tris[:len(tris) - len(tris) % 3]
    return Scene([Mesh(tris, np.arange(len(tris)).reshape(-1, 3), name)])


def _write_stl(scene: Scene, path: str) -> None:
    v, f, _, _ = scene.arrays()
    p = v[f]
    normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]
    dtype = np.dtype([('n', '<f4', (3,)), ('v', '<f4', (3, 3)), ('attr', '<u2')])
    recs = np.zeros(len(f), dtype=dtype)
    recs['n'] = normals
    recs['v'] = p
    with open(path, 'wb') as fh:
        fh.write(b'spatial3d'.ljust(80, b'\0'))
        fh.write(struct.pack('<I', len(f)))
        fh.write(recs.tobytes())


# --------------------------------------------------------------------------- PLY

_PLY_TYPES = {
    'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1', 'short': 'i2', 'int16': 'i2',
    'ushort': 'u2', 'uint16': 'u2', 'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
    'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
}
_STRUCT = {'i1': 'b', 'u1': 'B', 'i2': 'h', 'u2': 'H', 'i4': 'i', 'u4': 'I', 'f4': 'f', 'f8': 'd'}


def _read_ply(path: str) -> Scene:
    with open(path, 'rb') as fh:
        data = fh.read()
    pos = 0
    fmt = None
    elements: list[dict] = []
    while True:
        try:
            nl = data.index(b'\n', pos)
        except ValueError as error:
            raise LoadError('PLY header is incomplete') from error
        line = data[pos:nl].decode('ascii', 'replace').strip()
        pos = nl + 1
        parts = line.split()
        if not parts:
            continue
        if parts[0] == 'format':
            fmt = parts[1]
        elif parts[0] == 'element':
            elements.append({'name': parts[1], 'count': int(parts[2]), 'props': []})
        elif parts[0] == 'property' and elements:
            if parts[1] == 'list':
                elements[-1]['props'].append(('list', parts[4], parts[2], parts[3]))
            else:
                elements[-1]['props'].append(('scalar', parts[2], parts[1]))
        elif parts[0] == 'end_header':
            break
    if fmt not in ('ascii', 'binary_little_endian', 'binary_big_endian'):
        raise LoadError(f'unsupported PLY format {fmt!r}')
    body = data[pos:]
    endian = '<' if fmt != 'binary_big_endian' else '>'
    vertices = None
    colors = None
    faces: list[tuple[int, int, int]] = []
    if fmt == 'ascii':
        tokens = body.split()
        cursor = 0
        for el in elements:
            if el['name'] == 'vertex':
                names = [p[1] for p in el['props'] if p[0] == 'scalar']
                rows = np.array([tokens[cursor + i * len(names): cursor + (i + 1) * len(names)]
                                 for i in range(el['count'])], dtype=np.float64).reshape(el['count'], len(names))
                cursor += el['count'] * len(names)
                lookup = {n.lower(): i for i, n in enumerate(names)}
                if not all(k in lookup for k in ('x', 'y', 'z')):
                    raise LoadError('PLY vertex element has no x/y/z')
                vertices = rows[:, [lookup['x'], lookup['y'], lookup['z']]]
                ci = [lookup.get(k) for k in ('red', 'green', 'blue')]
                if all(i is not None for i in ci):
                    colors = rows[:, ci]
            elif el['name'] == 'face':
                for _ in range(el['count']):
                    n = int(tokens[cursor])
                    idx = [int(t) for t in tokens[cursor + 1: cursor + 1 + n]]
                    cursor += 1 + n
                    for k in range(1, n - 1):
                        faces.append((idx[0], idx[k], idx[k + 1]))
            else:
                for _ in range(el['count']):
                    for p in el['props']:
                        cursor += int(tokens[cursor]) + 1 if p[0] == 'list' else 1
    else:
        cursor = 0
        for el in elements:
            props = el['props']
            if all(p[0] == 'scalar' for p in props):
                dtype = np.dtype([(p[1], endian + _PLY_TYPES[p[2]]) for p in props])
                if cursor + dtype.itemsize * el['count'] > len(body):
                    raise LoadError('PLY body is truncated')
                rows = np.frombuffer(body, dtype=dtype, count=el['count'], offset=cursor)
                cursor += dtype.itemsize * el['count']
                if el['name'] == 'vertex':
                    names = [p[1].lower() for p in props]
                    if not all(k in names for k in ('x', 'y', 'z')):
                        raise LoadError('PLY vertex element has no x/y/z')
                    vertices = np.stack([rows['x'], rows['y'], rows['z']], axis=1).astype(np.float64)
                    ci = [next((i for i, n in enumerate(names) if n in (k, k[0])), None) for k in ('red', 'green', 'blue')]
                    if all(i is not None for i in ci):
                        cols = np.stack([rows[props[i][1]] for i in ci], axis=1).astype(np.float64)
                        for i in ci:
                            code = _PLY_TYPES[props[i][2]]
                            if code[0] in 'iu':
                                cols[:, ci.index(i)] /= float(np.iinfo(np.dtype(code)).max)
                        colors = cols
            else:
                for _ in range(el['count']):
                    for p in props:
                        if p[0] == 'scalar':
                            cursor += struct.calcsize(endian + _STRUCT[_PLY_TYPES[p[2]]])
                        else:
                            count_code = _STRUCT[_PLY_TYPES[p[2]]]
                            item_code = _STRUCT[_PLY_TYPES[p[3]]]
                            if cursor + struct.calcsize(endian + count_code) > len(body):
                                raise LoadError('PLY body is truncated')
                            n = struct.unpack_from(endian + count_code, body, cursor)[0]
                            cursor += struct.calcsize(endian + count_code)
                            size = struct.calcsize(endian + item_code) * n
                            if cursor + size > len(body):
                                raise LoadError('PLY body is truncated')
                            vals = struct.unpack_from(endian + f'{n}{item_code}', body, cursor)
                            cursor += size
                            if el['name'] == 'face' and p[1] in ('vertex_indices', 'vertex_index'):
                                for k in range(1, n - 1):
                                    faces.append((vals[0], vals[k], vals[k + 1]))
    if vertices is None or not faces:
        raise LoadError('PLY file has no vertex or face element')
    f = np.asarray(faces, dtype=np.int64)
    if f.min() < 0 or f.max() >= len(vertices):
        raise LoadError('PLY face references a vertex outside the file')
    name = os.path.splitext(os.path.basename(path))[0]
    return Scene([Mesh(vertices, f, name, vertex_colors=colors)])


def _write_ply(scene: Scene, path: str) -> None:
    v, f, _, colors = scene.arrays()
    per_face = len(scene.objects) > 1 or any(o.face_colors is not None for o in scene.objects)
    soup = per_face and len(np.unique(np.round(colors, 2), axis=0)) > 1
    if soup:
        v = v[f].reshape(-1, 3)
        cols = np.repeat(colors, 3, axis=0)
        f = np.arange(len(v)).reshape(-1, 3)
    else:
        cols = np.tile(colors[0] if len(colors) else np.array([0.7, 0.7, 0.7]), (len(v), 1))
    cols8 = np.clip(np.round(cols * 255), 0, 255).astype(np.uint8)
    vertex = np.zeros(len(v), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                     ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    vertex['x'], vertex['y'], vertex['z'] = v[:, 0], v[:, 1], v[:, 2]
    vertex['red'], vertex['green'], vertex['blue'] = cols8[:, 0], cols8[:, 1], cols8[:, 2]
    face = np.zeros(len(f), dtype=[('n', 'u1'), ('a', '<i4'), ('b', '<i4'), ('c', '<i4')])
    face['n'] = 3
    face['a'], face['b'], face['c'] = f[:, 0], f[:, 1], f[:, 2]
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\n'
              f'element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n')
    with open(path, 'wb') as fh:
        fh.write(header.encode('ascii'))
        fh.write(vertex.tobytes())
        fh.write(face.tobytes())


# --------------------------------------------------------------------------- OFF

def _read_off(path: str) -> Scene:
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        tokens = []
        for line in fh:
            line = line.split('#', 1)[0]
            tokens.extend(line.split())
    if not tokens or tokens[0] != 'OFF':
        raise LoadError('OFF file must start with OFF')
    cursor = 1
    if len(tokens) >= 4 and re.fullmatch(r'\d+', tokens[1]):
        nv, nf = int(tokens[1]), int(tokens[2])
        cursor = 4
    else:
        nv = int(tokens[cursor])
        nf = int(tokens[cursor + 1])
        cursor += 3
    try:
        verts = np.asarray(tokens[cursor: cursor + 3 * nv], dtype=np.float64).reshape(nv, 3)
        cursor += 3 * nv
        faces = []
        for _ in range(nf):
            n = int(tokens[cursor])
            idx = [int(t) for t in tokens[cursor + 1: cursor + 1 + n]]
            cursor += 1 + n
            for k in range(1, n - 1):
                faces.append((idx[0], idx[k], idx[k + 1]))
    except (ValueError, IndexError) as error:
        raise LoadError(f'OFF file is malformed: {error}') from error
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if f.min() < 0 or f.max() >= nv:
        raise LoadError('OFF face references a vertex outside the file')
    return Scene([Mesh(verts, f, os.path.splitext(os.path.basename(path))[0])])


def _write_off(scene: Scene, path: str) -> None:
    v, f, _, _ = scene.arrays()
    lines = ['OFF', f'{len(v)} {len(f)} 0']
    lines.extend(f'{x:.6g} {y:.6g} {z:.6g}' for x, y, z in v)
    lines.extend(f'3 {a} {b} {c}' for a, b, c in f)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


# --------------------------------------------------------------------------- glTF

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}


def _accessor(gltf: dict, buffers: list[bytes], index: int) -> np.ndarray:
    acc = gltf['accessors'][index]
    view = gltf['bufferViews'][acc['bufferView']]
    dtype = np.dtype(_CT[acc['componentType']])
    ncomp = _NC[acc['type']]
    offset = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
    stride = view.get('byteStride')
    item = dtype.itemsize * ncomp
    buf = buffers[view['buffer']]
    if stride and stride != item:
        raw = np.frombuffer(buf, dtype=np.uint8, count=stride * (acc['count'] - 1) + item, offset=offset)
        picks = np.arange(acc['count'])[:, None] * stride + np.arange(item)[None, :]
        arr = raw[picks].copy().view(dtype).reshape(acc['count'], ncomp)
    else:
        arr = np.frombuffer(buf, dtype=dtype, count=acc['count'] * ncomp, offset=offset).reshape(acc['count'], ncomp)
    if acc.get('normalized') and dtype.kind in 'iu':
        arr = arr.astype(np.float64) / float(np.iinfo(dtype).max)
    return arr


def _node_matrix(node: dict) -> np.ndarray:
    if 'matrix' in node:
        return np.asarray(node['matrix'], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    if 'translation' in node:
        m[:3, 3] = node['translation']
    if 'rotation' in node:
        x, y, z, w = node['rotation']
        m[:3, :3] = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
    if 'scale' in node:
        m[:3, :3] = m[:3, :3] @ np.diag(node['scale'])
    return m


def _gltf_json(path: str) -> dict:
    """The JSON part of a .gltf or .glb file."""
    with open(path, 'rb') as fh:
        raw = fh.read()
    if raw[:4] == b'glTF':
        offset = 12
        gltf = None
        bin_chunk = b''
        while offset + 8 <= len(raw):
            length, kind = struct.unpack('<I4s', raw[offset:offset + 8])
            chunk = raw[offset + 8: offset + 8 + length]
            offset += 8 + length
            if kind == b'JSON':
                gltf = json.loads(chunk.decode('utf-8'))
            elif kind == b'BIN\x00':
                bin_chunk = chunk
        if gltf is None:
            raise LoadError('GLB file has no JSON chunk')
        return gltf, bin_chunk
    try:
        return json.loads(raw.decode('utf-8')), b''
    except ValueError as error:
        raise LoadError(f'glTF file is not valid JSON: {error}') from error


def gltf_features(path: str) -> dict:
    """What a glTF or GLB file carries besides plain geometry: materials, images, skins, animations,
    and how many primitives carry normals or texture coordinates (which a bare rewrite would drop)."""
    gltf, _bin = _gltf_json(path)
    primitives = [prim for mesh in gltf.get('meshes', []) for prim in mesh.get('primitives', [])]
    return {'materials': len(gltf.get('materials', [])), 'images': len(gltf.get('images', [])),
            'skins': len(gltf.get('skins', [])), 'animations': len(gltf.get('animations', [])),
            'normals': sum(1 for prim in primitives if 'NORMAL' in prim.get('attributes', {})),
            'uvs': sum(1 for prim in primitives if 'TEXCOORD_0' in prim.get('attributes', {}))}


def _texture_color(gltf: dict, buffers: list[bytes], base: str, reference: dict, seen: dict):
    """The average colour of the image a material uses as its base colour, or None."""
    try:
        source = gltf['textures'][reference['index']]['source']
    except (KeyError, IndexError, TypeError):
        return None
    if source not in seen:
        seen[source] = None
        images = gltf.get('images') or []
        image = images[source] if isinstance(source, int) and 0 <= source < len(images) else None
        data = None
        if image is not None:
            if 'bufferView' in image:
                view = gltf['bufferViews'][image['bufferView']]
                chunk = buffers[view['buffer']]
                start = view.get('byteOffset', 0)
                data = chunk[start:start + view['byteLength']]
            elif str(image.get('uri', '')).startswith('data:'):
                data = base64.b64decode(image['uri'].split(',', 1)[1])
            elif image.get('uri'):
                data = os.path.join(base, unquote(image['uri']))
        try:
            from PIL import Image
            with Image.open(io.BytesIO(data) if isinstance(data, bytes) else data) as picture:
                small = picture.convert('RGB').resize((16, 16))
                seen[source] = np.asarray(small, dtype=np.float64).reshape(-1, 3).mean(axis=0) / 255.0
        except Exception:  # noqa: BLE001 - an image the engine cannot read simply has no colour to offer
            seen[source] = None
    return seen[source]


def _read_gltf(path: str) -> Scene:
    base = os.path.dirname(path)
    gltf, bin_chunk = _gltf_json(path)
    warnings: list[str] = []
    buffers: list[bytes] = []
    for i, b in enumerate(gltf.get('buffers', [])):
        uri = b.get('uri')
        try:
            if uri is None:
                buffers.append(bin_chunk)
            elif uri.startswith('data:'):
                buffers.append(base64.b64decode(uri.split(',', 1)[1]))
            else:
                with open(os.path.join(base, unquote(uri)), 'rb') as fh:
                    buffers.append(fh.read())
        except (OSError, ValueError) as error:
            raise LoadError(f'glTF buffer {i} cannot be read: {error}') from error
    nodes = gltf.get('nodes', [])
    scenes = gltf.get('scenes', [])
    scene_index = gltf.get('scene', 0)
    roots = scenes[scene_index].get('nodes', []) if scenes else list(range(len(nodes)))
    materials = gltf.get('materials', [])
    seen: dict = {}
    objects: list[Mesh] = []

    def visit(index: int, parent: np.ndarray, depth: int) -> None:
        if depth > 256 or index >= len(nodes):
            return
        node = nodes[index]
        world = parent @ _node_matrix(node)
        if 'mesh' in node and node['mesh'] < len(gltf.get('meshes', [])):
            mesh = gltf['meshes'][node['mesh']]
            base_name = node.get('name') or mesh.get('name') or f'node{index}'
            for k, prim in enumerate(mesh.get('primitives', [])):
                mode = prim.get('mode', 4)
                if mode != 4:
                    warnings.append(f'primitive {base_name}[{k}] uses mode {mode}; only triangles are read')
                    continue
                attrs = prim.get('attributes', {})
                if 'POSITION' not in attrs:
                    continue
                pos = _accessor(gltf, buffers, attrs['POSITION']).astype(np.float64)
                if 'indices' in prim:
                    idx = _accessor(gltf, buffers, prim['indices']).astype(np.int64).reshape(-1)
                else:
                    idx = np.arange(len(pos), dtype=np.int64)
                idx = idx[:len(idx) - len(idx) % 3].reshape(-1, 3)
                if len(idx) == 0:
                    continue
                if idx.min() < 0 or idx.max() >= len(pos):
                    raise LoadError(f'primitive {base_name}[{k}] indexes outside its vertices')
                hom = np.concatenate([pos, np.ones((len(pos), 1))], axis=1) @ world.T
                verts = hom[:, :3]
                if np.linalg.det(world[:3, :3]) < 0:
                    idx = idx[:, ::-1]
                color = None
                face_colors = None
                material = None
                material_kind = None
                mat_index = prim.get('material')
                if mat_index is not None and mat_index < len(materials):
                    mat = materials[mat_index]
                    material = mat.get('name')
                    material_kind = (mat.get('extras') or {}).get('spatial3d_kind')
                    if material and material.endswith('@export'):
                        # The exporter marks its own copy; the name the user gave is the name.
                        material = material[:-len('@export')]
                    pbr = mat.get('pbrMetallicRoughness', {})
                    factor = pbr.get('baseColorFactor')
                    if factor:
                        color = linear_to_srgb(np.asarray(factor[:3], dtype=np.float64))
                    if color is None and 'baseColorTexture' in pbr:
                        color = _texture_color(gltf, buffers, base, pbr['baseColorTexture'], seen)
                if 'COLOR_0' in attrs:
                    vc = _accessor(gltf, buffers, attrs['COLOR_0']).astype(np.float64)[:, :3]
                    face_colors = linear_to_srgb(vc[idx].mean(axis=1))
                    color = None
                if 'extensions' in prim or any('extensions' in a for a in [prim.get('attributes', {})]):
                    warnings.append(f'primitive {base_name}[{k}] uses extensions that were not applied')
                objects.append(Mesh(verts, idx, base_name if k == 0 else f'{base_name}.{k}',
                                    color=color, face_colors=face_colors, material=material,
                                    material_kind=material_kind))
        for child in node.get('children', []):
            visit(child, world, depth + 1)

    for root in roots:
        visit(root, np.eye(4), 0)
    if not objects:
        raise LoadError('glTF file contains no triangle meshes')
    if len(set(o.name for o in objects)) < len(objects):
        seen: dict[str, int] = {}
        for o in objects:
            seen[o.name] = seen.get(o.name, 0) + 1
            if seen[o.name] > 1:
                o.name = f'{o.name}.{seen[o.name]}'
    return Scene(objects, warnings=warnings)


def _material_extras(obj) -> dict:
    """Carry the material kind into the glTF file, so a round trip keeps it.

    glTF has no field for "this is wood"; the standard extra ``KHR_materials_unlit`` is not
    what we want either. The kind travels in a vendor key next to the name.
    """
    kind = getattr(obj, 'material_kind', None)
    return {'extras': {'spatial3d_kind': kind}} if kind else {}


def _write_glb(scene: Scene, path: str) -> None:
    chunks: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []
    materials: list[dict] = []
    meshes: list[dict] = []
    nodes: list[dict] = []
    offset = 0

    def add_view(data: bytes, target: int) -> int:
        nonlocal offset
        pad = (-len(data)) % 4
        views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data), 'target': target})
        chunks.append(data + b'\0' * pad)
        offset += len(data) + pad
        return len(views) - 1

    for i, o in enumerate(scene.objects):
        v = np.stack([o.v[:, 0], o.v[:, 2], -o.v[:, 1]], axis=1).astype(np.float32)
        f = o.f.astype(np.uint32)
        primitive: dict = {'attributes': {'POSITION': len(accessors)}}
        accessors.append({'bufferView': add_view(v.tobytes(), 34962), 'componentType': 5126, 'count': len(v),
                          'type': 'VEC3', 'min': v.min(axis=0).tolist(), 'max': v.max(axis=0).tolist()})
        per_face = o.face_colors is not None and len(o.face_colors) == len(o.f)
        if per_face and len(np.unique(np.round(o.face_colors, 2), axis=0)) > 1:
            soup = v[o.f].reshape(-1, 3)
            cols = srgb_to_linear(np.repeat(o.face_colors, 3, axis=0))
            rgba = np.concatenate([cols, np.ones((len(cols), 1))], axis=1).astype(np.float32)
            accessors[-1] = {'bufferView': add_view(soup.tobytes(), 34962), 'componentType': 5126, 'count': len(soup),
                             'type': 'VEC3', 'min': soup.min(axis=0).tolist(), 'max': soup.max(axis=0).tolist()}
            primitive['attributes']['COLOR_0'] = len(accessors)
            accessors.append({'bufferView': add_view(rgba.tobytes(), 34962), 'componentType': 5126,
                              'count': len(rgba), 'type': 'VEC4'})
            f = np.arange(len(soup), dtype=np.uint32).reshape(-1, 3)
            primitive['material'] = len(materials)
            materials.append({'name': f'{o.name or i}-vertex-color', 'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1]}})
        else:
            primitive['indices'] = len(accessors)
            accessors.append({'bufferView': add_view(f.reshape(-1).tobytes(), 34963), 'componentType': 5125,
                              'count': int(f.size), 'type': 'SCALAR'})
            c = o.face_colors[0] if per_face else (o.color if o.color is not None else np.array([0.7, 0.7, 0.7]))
            primitive['material'] = len(materials)
            materials.append({'name': o.material or f'{o.name or i}-material',
                              'pbrMetallicRoughness': {'baseColorFactor': [*srgb_to_linear(c).tolist(), 1.0]},
                              **_material_extras(o)})
        meshes.append({'name': o.name or f'object{i}', 'primitives': [primitive]})
        nodes.append({'name': o.name or f'object{i}', 'mesh': i})
    gltf = {'asset': {'version': '2.0', 'generator': 'spatial3d'}, 'scene': 0,
            'scenes': [{'nodes': list(range(len(nodes)))}], 'nodes': nodes, 'meshes': meshes,
            'materials': materials, 'accessors': accessors, 'bufferViews': views,
            'buffers': [{'byteLength': offset}]}
    json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    json_bytes += b' ' * ((-len(json_bytes)) % 4)
    bin_bytes = b''.join(chunks)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<4sII', b'glTF', 2, total))
        fh.write(struct.pack('<I4s', len(json_bytes), b'JSON'))
        fh.write(json_bytes)
        fh.write(struct.pack('<I4s', len(bin_bytes), b'BIN\x00'))
        fh.write(bin_bytes)


# --------------------------------------------------------------------------- save

def save(scene: Scene, path: str) -> str:
    """Write a scene; the format follows the extension. Returns the format name."""
    ext = os.path.splitext(path)[1].lower()
    fmt = FORMATS.get(ext)
    if fmt is None:
        raise LoadError(f'cannot write "{ext}"; use .obj, .stl, .ply, .off, .gltf or .glb')
    writer = {'obj': _write_obj, 'stl': _write_stl, 'ply': _write_ply, 'off': _write_off,
              'glb': _write_glb, 'gltf': _write_glb}[fmt]
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)
    writer(scene, path)
    return fmt
