"""Deterministic repairs: weld, clean, fill holes, fix normals, snap, drop, align, straighten, transform, merge.

Every operation works on a copy of the scene and reports what it changed, so
the caller can compare the inspection before and after.
"""
from __future__ import annotations

import numpy as np

from . import topology
from .distances import mesh_distance
from .geometry import EXIT_DIRECTIONS, frame_axes
from .relations import placement
from .scene import axis_angle_matrix, Mesh

OPERATIONS = ('weld', 'clean', 'fill_holes', 'fix_normals', 'snap_grid', 'drop_to_ground', 'align',
              'snap_rotation', 'transform', 'merge', 'snap', 'separate')
AXES = {'x': 0, 'y': 1, 'z': 2}


def _targets(scene, names):
    """Objects an operation applies to: the named ones, or every object when none are named."""
    if not names:
        return list(scene.objects), []
    wanted = set(names)
    found = [o for o in scene.objects if o.name in wanted]
    missing = sorted(wanted - {o.name for o in found})
    return found, missing


def _weld(mesh, eps: float) -> tuple[int, int]:
    v = mesh.v
    n = len(v)
    if n == 0 or eps <= 0:
        return 0, 0
    key = np.floor(v / eps).astype(np.int64)
    key -= key.min(axis=0)
    dims = key.max(axis=0) + 1
    flat = key[:, 0] + key[:, 1] * dims[0] + key[:, 2] * dims[0] * dims[1]
    order = np.argsort(flat)
    sorted_flat = flat[order]
    parent = list(range(n))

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
                cnt = right - left
                total = int(cnt.sum())
                if total == 0:
                    continue
                if total > 4_000_000:
                    raise ValueError('weld would compare more than 4 million vertex pairs; use a smaller eps')
                i = np.repeat(np.arange(n), cnt)
                starts = np.cumsum(cnt) - cnt
                offs = np.arange(total) - np.repeat(starts, cnt)
                j = order[np.repeat(left, cnt) + offs]
                # Each pair of cells is searched in both directions; keep one of the two orderings.
                close = (j > i) & (np.linalg.norm(v[i] - v[j], axis=1) <= eps)
                for a, b in zip(i[close].tolist(), j[close].tolist()):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    unique, inverse = np.unique(roots, return_inverse=True)
    faces = np.asarray(inverse).reshape(-1)[mesh.f]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    mesh.v = v[unique]
    mesh.f = faces[keep]
    mesh.vertex_colors = None
    if mesh.face_colors is not None and len(mesh.face_colors) == len(keep):
        mesh.face_colors = mesh.face_colors[keep]
    return n - len(unique), int((~keep).sum())


def _compact(mesh) -> int:
    if len(mesh.f) == 0:
        removed = len(mesh.v)
        mesh.v = mesh.v[:0]
        mesh.vertex_colors = None
        return removed
    used = np.zeros(len(mesh.v), dtype=bool)
    used[mesh.f.reshape(-1)] = True
    remap = np.cumsum(used) - 1
    mesh.v = mesh.v[used]
    mesh.f = remap[mesh.f]
    if mesh.vertex_colors is not None and len(mesh.vertex_colors) == len(used):
        mesh.vertex_colors = mesh.vertex_colors[used]
    return int((~used).sum())


def _clean(mesh, tol: float) -> dict:
    v, f = mesh.v, mesh.f
    p = v[f]
    area2 = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    extent = float(np.max(v.max(axis=0) - v.min(axis=0))) if len(v) else 0.0
    ok = ((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
          & (area2 > (max(extent, tol) * 1e-7) ** 2))
    degenerate = int((~ok).sum())
    f = f[ok]
    if mesh.face_colors is not None and len(mesh.face_colors) == len(ok):
        mesh.face_colors = mesh.face_colors[ok]
    _, first, counts = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    duplicates = int(len(f) - len(first))
    keep = np.sort(first)
    mesh.f = f[keep]
    if mesh.face_colors is not None and len(mesh.face_colors) == len(f):
        mesh.face_colors = mesh.face_colors[keep]
    loose = _compact(mesh)
    return {'degenerate': degenerate, 'duplicates': duplicates, 'loose': loose}


def _triangulate_ring(pts: np.ndarray, normal: np.ndarray) -> list[tuple[int, int, int]]:
    """Ear clipping of a planar ring in 3D, counter-clockwise about ``normal``."""
    def area2(a, b, c):
        return float(np.dot(np.cross(b - a, c - a), normal))

    idx = list(range(len(pts)))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < 100_000:
        guard += 1
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if area2(a, b, c) <= 1e-16:
                continue
            blocked = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                q = pts[j]
                if area2(a, b, q) >= -1e-16 and area2(b, c, q) >= -1e-16 and area2(c, a, q) >= -1e-16:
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


def _fill_holes(mesh, max_perimeter: float | None, max_loops: int = 500) -> tuple[int, int]:
    weld_id, first = topology.exact_weld(mesh.v)
    if len(first) != len(mesh.v):
        mesh.v = mesh.v[first]
        mesh.f = weld_id[mesh.f]
        mesh.vertex_colors = None
    v, f = mesh.v, mesh.f
    if len(f) == 0:
        return 0, 0
    topo = topology.analyze(v, f, 1e-9, deep=False)
    boundary = topo['boundary_edges']
    if len(boundary) == 0 or len(boundary) > 100_000:
        return 0, 0
    boundary_set = {(int(a), int(b)) for a, b in boundary.tolist()}
    directed: dict[tuple[int, int], int] = {}
    for fi, (a, b, c) in enumerate(f.tolist()):
        for u, w in ((a, b), (b, c), (c, a)):
            if (min(u, w), max(u, w)) in boundary_set:
                directed[(u, w)] = fi
    loops = topology.boundary_loops_for_repair(v, boundary)
    new_v: list[np.ndarray] = []
    new_f: list[tuple[int, int, int]] = []
    new_colors: list[np.ndarray] = []
    base = mesh.face_colors.mean(axis=0) if mesh.face_colors is not None and len(mesh.face_colors) else (
        mesh.color if mesh.color is not None else np.array([0.7, 0.7, 0.7]))
    filled = 0
    for ring, closed in loops:
        if not closed or len(ring) < 3 or filled >= max_loops:
            continue
        pts = v[np.asarray(ring, dtype=np.int64)]
        seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        if max_perimeter is not None and float(seg.sum()) > max_perimeter:
            continue
        newell = np.zeros(3)
        for i in range(len(pts)):
            newell += np.cross(pts[i] - pts[(i + 1) % len(pts)], pts[i] + pts[(i + 1) % len(pts)])
        if np.linalg.norm(newell) < 1e-20:
            continue
        # New faces must run along each boundary edge against the direction of the face that owns it.
        forward = (ring[0], ring[1]) in directed
        ordered = pts if not forward else pts[::-1]
        ordered_ring = ring if not forward else ring[::-1]
        normal = newell if not forward else -newell
        for i0, i1, i2 in _triangulate_ring(ordered, normal):
            new_f.append((ordered_ring[i0], ordered_ring[i1], ordered_ring[i2]))
            new_colors.append(base)
        filled += 1
    if not new_f:
        return 0, 0
    mesh.v = np.vstack([v, np.asarray(new_v).reshape(-1, 3)])
    mesh.f = np.vstack([f, np.asarray(new_f, dtype=np.int64)])
    if mesh.face_colors is not None:
        mesh.face_colors = np.vstack([mesh.face_colors, np.asarray(new_colors)])
    return filled, len(new_f)


def _fix_normals(mesh) -> tuple[int, int]:
    weld_id, first = topology.exact_weld(mesh.v)
    if len(first) != len(mesh.v):
        mesh.v = mesh.v[first]
        mesh.f = weld_id[mesh.f]
        mesh.vertex_colors = None
    v, f = mesh.v, mesh.f
    t = len(f)
    if t == 0:
        return 0, 0
    faces = f.copy()
    across: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(faces.tolist()):
        for u, w in ((a, b), (b, c), (c, a)):
            across.setdefault((min(u, w), max(u, w)), []).append(fi)
    neighbours: list[list[tuple[int, tuple[int, int]]]] = [[] for _ in range(t)]
    for (lo, hi), owners in across.items():
        if len(owners) == 2:
            neighbours[owners[0]].append((owners[1], (lo, hi)))
            neighbours[owners[1]].append((owners[0], (lo, hi)))

    def direction(fi: int, edge: tuple[int, int]) -> bool:
        a, b, c = faces[fi]
        for u, w in ((a, b), (b, c), (c, a)):
            if (min(u, w), max(u, w)) == edge:
                return u < w
        return False

    visited = np.zeros(t, dtype=bool)
    flipped = 0
    for start in range(t):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        while stack:
            fi = stack.pop()
            for other, edge in neighbours[fi]:
                if visited[other]:
                    continue
                visited[other] = True
                if direction(fi, edge) == direction(other, edge):
                    faces[other] = faces[other][::-1]
                    flipped += 1
                stack.append(other)
    # Orient every island outward.
    topo = topology.analyze(v, faces, 1e-9, deep=False)
    island = topo['face_island']
    reoriented = 0
    extent3 = float(np.max(v.max(axis=0) - v.min(axis=0))) ** 3 if len(v) else 0.0
    for k in range(int(topo['islands'])):
        sel = np.flatnonzero(island == k)
        if len(sel) == 0:
            continue
        pts = v[faces[sel]].reshape(-1, 3)
        centre = pts.mean(axis=0)
        tri = v[faces[sel]] - centre
        volume = float(np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum())
        if abs(volume) > 1e-9 * max(extent3, 1e-300):
            outward = volume > 0
        else:
            # A flat open sheet has no volume: let its farthest face decide.
            far = int(np.argmax(np.linalg.norm(tri.mean(axis=1) - centre, axis=1)))
            normal = np.cross(tri[far, 1] - tri[far, 0], tri[far, 2] - tri[far, 0])
            outward = float(normal @ (tri[far].mean(axis=0) - centre)) >= 0
        if not outward:
            faces[sel] = faces[sel][:, ::-1]
            reoriented += 1
    mesh.f = faces
    return flipped, reoriented


def _size(o) -> float:
    lo, hi = o.bbox()
    return float(np.linalg.norm(hi - lo))


def _direction_text(vector) -> str:
    for name, d in zip(('+x', '-x', '+y', '-y', '+z', '-z'), EXIT_DIRECTIONS):
        if np.allclose(d, vector):
            return name
    return '(' + ', '.join(f'{float(x):.3g}' for x in vector) + ')'


def _move_damage(scene, mover: int, shift, tol: float, ground: float) -> int:
    """How many errors the scene has after this move: the move that breaks nothing is preferred."""
    o = scene.objects[mover]
    o.translate(*shift)
    try:
        topos = [_quick_topology(q) for q in scene.objects]
        _places, issues = placement(scene, topos, tol, ground)
        return sum(1 for it in issues if it['severity'] == 'error')
    finally:
        o.translate(-shift[0], -shift[1], -shift[2])


def _separate(scene, names, tol: float, ground: float) -> list[str]:
    """Move objects out of each other: the smallest axis-aligned shift that clears the overlap
    without leaving something sunk or in the air.

    Moving one object by ``v`` and the other by ``-v`` separate a pair the same way, so both
    sides are tried and the move that breaks nothing wins (a lamp shade is lifted off its pole
    rather than pushing the pole through its base).
    """
    allowed = None if not names else set(names)
    lines: list[str] = []
    for _pass in range(10):
        topos = [_quick_topology(o) for o in scene.objects]
        places, _ = placement(scene, topos, tol, ground)
        records: dict[tuple[int, int], dict[int, dict]] = {}
        for i, place in enumerate(places):
            for pen in place['penetrating']:
                j = int(pen['index'])
                records.setdefault((min(i, j), max(i, j)), {})[i] = pen
        moved = False
        for (a, b), owners in records.items():
            options = []
            for owner, pen in owners.items():
                other = b if owner == a else a
                unit = np.asarray(pen['exit'], dtype=np.float64)
                shift = unit * float(pen['shift']) * (1.0 + 1e-6)
                options.append((owner, shift))
                options.append((other, -shift))
            if allowed is not None:
                options = [c for c in options if scene.objects[c[0]].name in allowed]
            if not options:
                continue
            scored = []
            seen = set()
            for mover, shift in options:
                mark = (mover, tuple(np.round(shift, 9)))
                if mark in seen:
                    continue
                seen.add(mark)
                if float(np.linalg.norm(shift)) <= tol:
                    continue
                cost = _move_damage(scene, mover, shift, tol, ground)
                scored.append((cost, _size(scene.objects[mover]), mover, shift))
            if not scored:
                continue
            scored.sort(key=lambda item: (item[0], item[1]))
            _cost, _weight, mover, shift = scored[0]
            scene.objects[mover].translate(*shift)
            other_name = scene.objects[b if mover == a else a].name
            lines.append(f"separate: moved {scene.objects[mover].name} by {float(np.linalg.norm(shift)):.4g} along "
                         f"{_direction_text(np.asarray(shift) / max(float(np.linalg.norm(shift)), 1e-30))} out of {other_name}")
            moved = True
        if not moved:
            break
    if not lines:
        lines.append('separate: nothing overlaps')
    return lines


def _nearest_other(scene, i: int, tol: float):
    """The object closest to object i (by surface distance), or None."""
    o = scene.objects[i]
    if len(o.f) == 0:
        return None
    candidates = []
    for j, other in enumerate(scene.objects):
        if j == i or len(other.f) == 0:
            continue
        candidates.append(j)
    best = None
    for j in candidates:
        other = scene.objects[j]
        lo, hi = o.bbox()
        olo, ohi = other.bbox()
        low = float(np.linalg.norm(np.maximum(np.maximum(lo - ohi, olo - hi), 0.0)))
        if best is not None and low >= best[0]:
            continue
        d, _pa, _pb = mesh_distance(o.v, o.f, other.v, other.f)
        if best is None or d < best[0]:
            best = (d, j)
    return None if best is None else best[1]


def _snap(scene, names, target, mode, tol: float, ground: float) -> list[str]:
    """Attach objects to a target exactly: close the gap, or lift out of an overlap."""
    mode = mode or 'nearest'
    if mode not in ('nearest', 'on', 'center'):
        raise ValueError("snap mode must be 'nearest', 'on' or 'center'")
    objs = scene.objects
    by_name = {o.name: i for i, o in enumerate(objs)}
    if target is not None and target not in by_name:
        raise ValueError(f'snap: no object named "{target}"')
    topos = [_quick_topology(o) for o in objs]
    places, _ = placement(scene, topos, tol, ground)
    if names:
        movers = [i for i, o in enumerate(objs) if o.name in set(names)]
    else:
        if mode != 'nearest':
            raise ValueError("snap with mode 'on' or 'center' needs objects: name the objects to move")
        movers = [i for i, o in enumerate(objs)
                  if places[i]['penetrating'] or (places[i]['state'] == 'floating' and places[i]['floatingAbove'])]
    if not movers:
        return ['snap: nothing to snap']
    lines: list[str] = []
    for i in movers:
        o = objs[i]
        place = places[i]
        j = by_name[target] if target is not None else None
        if j is None:
            if place['penetrating']:
                j = max(place['penetrating'], key=lambda p: p['depth'])['index']
            elif place['state'] == 'floating' and place['floatingAbove']:
                j = place['floatingAbove']['index']
            elif names:
                j = _nearest_other(scene, i, tol)
            if j is None:
                lines.append(f'snap: {o.name} already touches what is nearest; nothing to do')
                continue
        if j == i:
            continue
        other = objs[j]
        if mode == 'nearest':
            own = next((p for p in place['penetrating'] if p['index'] == j), None)
            if own is None:
                # The other side of the same overlap: moving this object by the opposite shift
                # separates the two exactly as well.
                other_pen = next((p for p in places[j]['penetrating'] if p['index'] == i), None)
                if other_pen is not None:
                    own = {'exit': [-float(x) for x in other_pen['exit']], 'shift': float(other_pen['shift'])}
            if own is not None:
                shift = np.asarray(own['exit'], dtype=np.float64) * float(own['shift']) * (1.0 + 1e-6)
                o.translate(*shift)
                lines.append(f'snap: moved {o.name} by {float(own["shift"]):.4g} along {_direction_text(own["exit"])} '
                             f'out of {other.name}, to touch it')
                continue
            d, pa, pb = mesh_distance(o.v, o.f, other.v, other.f)
            if d <= tol:
                lines.append(f'snap: {o.name} already touches {other.name}')
                continue
            shift = np.asarray(pb, dtype=np.float64) - np.asarray(pa, dtype=np.float64)
            o.translate(*shift)
            lines.append(f'snap: moved {o.name} by {float(d):.4g} to touch {other.name}')
        elif mode == 'on':
            lo, hi = o.bbox()
            olo, ohi = other.bbox()
            dz = float(ohi[2] - lo[2])
            if abs(dz) <= tol:
                lines.append(f'snap: {o.name} already sits on top of {other.name}')
                continue
            o.translate(0.0, 0.0, dz)
            lines.append(f'snap: put {o.name} on top of {other.name} (moved {abs(dz):.4g} '
                         f'{"up" if dz > 0 else "down"})')
        else:
            lo, hi = o.bbox()
            olo, ohi = other.bbox()
            dx = float(0.5 * (olo[0] + ohi[0]) - 0.5 * (lo[0] + hi[0]))
            dy = float(0.5 * (olo[1] + ohi[1]) - 0.5 * (lo[1] + hi[1]))
            if abs(dx) <= tol and abs(dy) <= tol:
                lines.append(f'snap: {o.name} is already centred on {other.name}')
                continue
            o.translate(dx, dy, 0.0)
            lines.append(f'snap: centred {o.name} on {other.name} in x and y (moved {dx:.4g}, {dy:.4g})')
    return lines


def apply_operations(scene, operations, *, ground: float = 0.0, tol: float = 1e-3, eps=None, grid=None,
                     names=None, axis: str = 'z', mode: str | None = None, translate=None, rotate=None,
                     scale=None, max_perimeter=None, target=None):
    """Apply ``operations`` in order to ``scene`` in place and return a log of what changed."""
    log: list[str] = []
    for op in operations:
        if op not in OPERATIONS:
            raise ValueError(f'unknown operation {op!r}; choose from {list(OPERATIONS)}')
        selected, missing = _targets(scene, names)
        if missing:
            log.append(f'{op}: no object named {", ".join(missing)}; skipped')
            continue
        if op == 'weld':
            distance = eps if eps is not None else tol
            merged = collapsed = 0
            for o in selected:
                a, b = _weld(o, distance)
                merged += a
                collapsed += b
            log.append(f'weld (eps {distance:.4g}): merged {merged} vertices, removed {collapsed} collapsed faces')
        elif op == 'clean':
            totals = {'degenerate': 0, 'duplicates': 0, 'loose': 0}
            for o in selected:
                for k, n in _clean(o, tol).items():
                    totals[k] += n
            log.append(f'clean: removed {totals["degenerate"]} degenerate, {totals["duplicates"]} duplicate faces and '
                       f'{totals["loose"]} loose vertices')
        elif op == 'fill_holes':
            loops = tris = 0
            for o in selected:
                a, b = _fill_holes(o, max_perimeter)
                loops += a
                tris += b
            log.append(f'fill_holes: closed {loops} loop(s) with {tris} new faces'
                       + (' (no open loops found)' if loops == 0 else ''))
        elif op == 'fix_normals':
            flipped = reoriented = 0
            for o in selected:
                a, b = _fix_normals(o)
                flipped += a
                reoriented += b
            log.append(f'fix_normals: flipped {flipped} face(s) for consistent winding, turned {reoriented} part(s) outward')
        elif op == 'snap_grid':
            if grid is None or grid <= 0:
                raise ValueError('snap_grid needs a positive grid step')
            count = 0
            for o in selected:
                snapped = np.round(o.v / grid) * grid
                count += int((np.abs(snapped - o.v) > 1e-12).any(axis=1).sum())
                o.v = snapped
            log.append(f'snap_grid ({grid:.4g}): moved {count} vertices onto the grid')
        elif op == 'drop_to_ground':
            topos = [_quick_topology(o) for o in scene.objects]
            places, _ = placement(scene, topos, tol, ground)
            chosen = {id(o) for o in selected}
            moved = []
            for i, (o, place) in enumerate(zip(scene.objects, places)):
                if id(o) not in chosen or place['state'] != 'floating' or place['restingOn'] or place.get('floatsWith'):
                    continue
                # Objects joined to this one move with it, so a table keeps its top on its legs.
                group = [j for j, other in enumerate(places) if other.get('groupRoot') == i]
                if not all(id(scene.objects[j]) in chosen for j in group):
                    group = [i]
                above = place['floatingAbove']
                if mode == 'ground' or above is None:
                    drop = place['gap']
                    landed = 'on the ground'
                else:
                    drop = above['distance']
                    landed = f'onto {above["object"]}'
                for j in group:
                    scene.objects[j].translate(0, 0, -drop)
                moved.append(f'{o.name} by {drop:.4g} {landed}')
            log.append('drop_to_ground: ' + (', '.join(moved) if moved else 'nothing was floating'))
        elif op == 'snap':
            log.extend(_snap(scene, names, target, mode, tol, ground))
        elif op == 'separate':
            log.extend(_separate(scene, names, tol, ground))
        elif op == 'align':
            if axis not in AXES:
                raise ValueError("align needs axis 'x', 'y' or 'z'")
            if len(selected) < 2:
                log.append('align: needs at least two objects; skipped')
                continue
            k = AXES[axis]
            how = mode or 'center'
            if how not in ('center', 'min', 'max'):
                raise ValueError("align mode must be 'center', 'min' or 'max'")

            def value(o):
                lo, hi = o.bbox()
                return {'center': 0.5 * (lo[k] + hi[k]), 'min': lo[k], 'max': hi[k]}[how]

            target = float(np.mean([value(o) for o in selected]))
            for o in selected:
                delta = target - value(o)
                shift = [0.0, 0.0, 0.0]
                shift[k] = delta
                o.translate(*shift)
            log.append(f'align: moved {len(selected)} objects so their {how} {axis.upper()} equals {target:.4g}')
        elif op == 'snap_rotation':
            turned = []
            for o in selected:
                for label, vertex_ids, centre in _islands(o):
                    moved = False
                    for _ in range(2):
                        axes = frame_axes(o.v, o.f[vertex_ids['faces']])
                        if not axes:
                            break
                        direction, angle, _ = max(axes, key=lambda a: a[1])
                        if not 0.05 < angle < 15.0:
                            break
                        nearest = np.zeros(3)
                        nearest[int(np.argmax(np.abs(direction)))] = np.sign(direction[int(np.argmax(np.abs(direction)))])
                        axis_vec = np.cross(direction, nearest)
                        r = axis_angle_matrix(axis_vec, angle)
                        o.v[vertex_ids['vertices']] = (o.v[vertex_ids['vertices']] - centre) @ r.T + centre
                        moved = True
                    if moved:
                        turned.append(label)
            log.append('snap_rotation: straightened ' + (', '.join(turned) if turned else 'nothing (no part was slightly rotated)'))
        elif op == 'transform':
            for o in selected:
                lo, hi = o.bbox()
                pivot = 0.5 * (lo + hi)
                if scale is not None:
                    s = scale if isinstance(scale, (list, tuple)) else [scale] * 3
                    o.scale(float(s[0]), float(s[1]), float(s[2]), pivot)
                if rotate is not None:
                    o.rotate(rotate['axis'], float(rotate['degrees']), rotate.get('pivot', pivot))
                if translate is not None:
                    o.translate(float(translate[0]), float(translate[1]), float(translate[2]))
            log.append(f'transform: applied to {len(selected)} object(s)')
        elif op == 'merge':
            if len(selected) < 2:
                log.append('merge: needs at least two objects; skipped')
                continue
            vs, fs, cols = [], [], []
            base = 0
            for m in selected:
                vs.append(m.v)
                fs.append(m.f + base)
                base += len(m.v)
                cols.append(m.face_colors_or_uniform())
            joined = Mesh(np.vstack(vs), np.vstack(fs), selected[0].name, face_colors=np.vstack(cols))
            scene.objects = [o for o in scene.objects if o not in selected] + [joined]
            log.append(f'merge: combined {len(selected)} objects into "{joined.name}"')
    return log


def _quick_topology(o):
    weld_id, first = topology.exact_weld(o.v)
    return topology.analyze(o.v[first], weld_id[o.f], 1e-9, deep=False)


def _islands(o):
    """Yield (label, {'faces': face ids, 'vertices': vertex ids}, centre) for each connected part."""
    topo = _quick_topology(o)
    island = topo['face_island']
    count = int(topo['islands'])
    for k in range(count):
        faces = np.flatnonzero(island == k)
        if len(faces) == 0:
            continue
        vertices = np.unique(o.f[faces].reshape(-1))
        centre = 0.5 * (o.v[vertices].min(axis=0) + o.v[vertices].max(axis=0))
        label = f'{o.name}#{k + 1}' if count > 1 else o.name
        yield label, {'faces': faces, 'vertices': vertices}, centre
