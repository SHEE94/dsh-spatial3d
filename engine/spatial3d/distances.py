"""Surface distances between the parts of a model: what touches, what leaves a gap, what overlaps.

A part is one connected island of an object, so a gap or an overlap between two pieces of the
same mesh is found as well. Overlaps use the same sampling test as the inspection report;
gaps use the closest points between the two triangle sets.
"""
from __future__ import annotations

import numpy as np

from . import topology
from .relations import build_parts, placement
from .scene import Mesh, Scene

EPS = 1e-30


def _closest_on_triangles(points: np.ndarray, tri: np.ndarray):
    """Closest point on every triangle for every point.

    ``points`` is (n, 3) and ``tri`` is (m, 3, 3). Returns ``(distance, closest)`` of shapes
    (n, m) and (n, m, 3): the distance from each point to each triangle and the point on it.
    """
    a, b, c = tri[None, :, 0, :], tri[None, :, 1, :], tri[None, :, 2, :]
    p = points[:, None, :]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    nn = np.maximum((normal * normal).sum(-1), EPS)
    t = ((p - a) * normal).sum(-1) / nn
    q = p - t[..., None] * normal
    v0, v1, v2 = ab, ac, q - a
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    denom = d00 * d11 - d01 * d01
    safe = np.where(np.abs(denom) > EPS, denom, 1.0)
    along = (d11 * d20 - d01 * d21) / safe
    across = (d00 * d21 - d01 * d20) / safe
    inside = (np.abs(denom) > EPS) & (along >= 0.0) & (across >= 0.0) & (along + across <= 1.0)
    best = np.where(inside, t * t * nn, np.inf)
    point = q.copy()
    for s, e in ((a, b), (b, c), (c, a)):
        seg = e - s
        length = np.maximum((seg * seg).sum(-1), EPS)
        u = np.clip(((p - s) * seg).sum(-1) / length, 0.0, 1.0)
        foot = s + u[..., None] * seg
        gap = ((p - foot) ** 2).sum(-1)
        closer = gap < best
        best = np.where(closer, gap, best)
        point = np.where(closer[..., None], foot, point)
    return np.sqrt(np.maximum(best, 0.0)), point


def _closest_between_segments(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray):
    """Closest points between the segments ``p1-q1`` (n) and ``p2-q2`` (m): (distance, c1, c2)."""
    d1, d2 = q1 - p1, q2 - p2
    r = p1[:, None, :] - p2[None, :, :]
    a = (d1 * d1).sum(-1)[:, None]
    e = (d2 * d2).sum(-1)[None, :]
    f = (d2[None, :, :] * r).sum(-1)
    c = (d1[:, None, :] * r).sum(-1)
    b = (d1[:, None, :] * d2[None, :, :]).sum(-1)
    denom = a * e - b * b
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(denom > EPS, np.clip((b * f - c * e) / np.where(denom > EPS, denom, 1.0), 0.0, 1.0), 0.0)
        t = (b * s + f) / e
        low = t < 0.0
        s = np.where(low, np.clip(-c / a, 0.0, 1.0), s)
        t = np.where(low, 0.0, t)
        high = t > 1.0
        s = np.where(high, np.clip((b - c) / a, 0.0, 1.0), s)
        t = np.where(high, 1.0, t)
        point_e = e <= EPS
        s = np.where(point_e, np.clip(-c / a, 0.0, 1.0), s)
        t = np.where(point_e, 0.0, t)
        point_a = a <= EPS
        s = np.where(point_a, 0.0, s)
        t = np.where(point_a, np.clip(f / e, 0.0, 1.0), t)
    c1 = p1[:, None, :] + s[..., None] * d1[:, None, :]
    c2 = p2[None, :, :] + t[..., None] * d2[None, :, :]
    return np.sqrt(np.maximum(((c1 - c2) ** 2).sum(-1), 0.0)), c1, c2


def _edges(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The three edges of every triangle, as two endpoint arrays."""
    tri = v[f]
    return tri.reshape(-1, 3), np.roll(tri, -1, axis=1).reshape(-1, 3)


def mesh_distance(va: np.ndarray, fa: np.ndarray, vb: np.ndarray, fb: np.ndarray, chunk: int = 96):
    """Closest distance between two triangle sets and the two closest points (``pa`` on the first, ``pb`` on the second)."""
    best = np.inf
    pa = pb = None
    tri_b = vb[fb].astype(np.float64)
    tri_a = va[fa].astype(np.float64)
    for source_v, source_tri, flip in ((va, tri_b, False), (vb, tri_a, True)):
        for start in range(0, len(source_v), chunk):
            block = np.asarray(source_v[start:start + chunk], dtype=np.float64)
            dist, foot = _closest_on_triangles(block, source_tri)
            flat = int(np.argmin(dist))
            i, j = divmod(flat, dist.shape[1])
            if dist[i, j] < best:
                best = float(dist[i, j])
                if flip:
                    pb, pa = block[i], foot[i, j]
                else:
                    pa, pb = block[i], foot[i, j]
    ea, eb = _edges(va, fa), _edges(vb, fb)
    if len(ea[0]) and len(eb[0]):
        for start in range(0, len(ea[0]), chunk):
            dist, c1, c2 = _closest_between_segments(ea[0][start:start + chunk], ea[1][start:start + chunk], eb[0], eb[1])
            flat = int(np.argmin(dist))
            i, j = divmod(flat, dist.shape[1])
            if dist[i, j] < best:
                best = float(dist[i, j])
                pa, pb = c1[i, j], c2[i, j]
    return best, np.asarray(pa), np.asarray(pb)


def part_geometries(scene, topos):
    """One small mesh per part: compact vertices, its triangles, label and where it came from."""
    parts = build_parts(scene, topos)
    meshes, meta = [], []
    for p in parts:
        o = scene.objects[p['object']]
        f = o.f[p['faces']]
        if len(f) == 0:
            continue
        used = np.unique(f.reshape(-1))
        remap = np.full(len(o.v), -1, dtype=np.int64)
        remap[used] = np.arange(len(used), dtype=np.int64)
        meshes.append(Mesh(o.v[used], remap[f], p['label']))
        meta.append({'label': p['label'], 'object': o.name, 'object_index': int(p['object']),
                     'island': int(p['island']), 'lo': p['lo'], 'hi': p['hi'], 'size': p['size']})
    return (Scene(meshes) if meshes else None), meta


def _box_gap(a, b) -> float:
    (lo_a, hi_a), (lo_b, hi_b) = a, b
    axis = np.maximum(np.maximum(lo_a - hi_b, lo_b - hi_a), 0.0)
    return float(np.linalg.norm(axis))


def measure(scene, topos, tol: float, within: float | None = None, ground: float = 0.0,
            objects: list[str] | None = None, max_pairs: int = 200):
    """Distances and contact between the parts of a scene.

    Returns a dict: ``pairs`` (each with ``state``: 'touching' exactly, 'penetrating' or 'gap',
    and ``contact``: whether the two surfaces meet), ``nearest`` (for every part its closest
    other part), ``summary`` counts, ``tolerance`` and ``within``. When ``objects`` is given the
    report is a contact check of those parts against each other: every pair among them is
    listed whatever the distance, so a far apart pair still says "gap, N apart".
    """
    lo, hi = scene.bbox()
    diag = float(np.linalg.norm(hi - lo)) if len(scene.objects) else 0.0
    if within is None:
        within = max(25.0 * tol, 0.05 * diag) if diag > 0 else 0.0
    parts_scene, meta = part_geometries(scene, topos)
    pairs: list[dict] = []
    nearest: dict[str, dict] = {}
    query = None
    if parts_scene is not None and len(parts_scene.objects) >= 2:
        names = {str(x) for x in objects} if objects else None
        query = sorted(names) if names else None
        keep = [i for i, m in enumerate(meta) if names is None or m['label'] in names or m['object'] in names]
        if names is not None:
            parts_scene = Scene([parts_scene.objects[i] for i in keep])
            meta = [meta[i] for i in keep]
        count = len(meta)
        if count >= 2:
            ptopos = []
            for m in parts_scene.objects:
                if len(m.f):
                    # A file with split vertices (flat-shaded export, STL) is closed only after welding.
                    weld_id, first = topology.exact_weld(m.v)
                    ptopos.append(topology.analyze(m.v[first], weld_id[m.f], tol, deep=False))
                else:
                    ptopos.append(topology.analyze(m.v, m.f, tol, deep=False))
            places, _issues = placement(parts_scene, ptopos, tol, ground)
            overlap: dict[tuple[int, int], dict] = {}
            for i, place in enumerate(places):
                for pen in place['penetrating']:
                    j = int(pen['index'])
                    key = (min(i, j), max(i, j))
                    if key not in overlap or pen['depth'] > overlap[key]['depth']:
                        overlap[key] = {'depth': float(pen['depth']), 'fraction': float(pen['fraction']),
                                        'by': i, 'location': pen['location']}
            boxes = [(m['lo'], m['hi']) for m in meta]

            def exact(i: int, j: int):
                return mesh_distance(parts_scene.objects[i].v, parts_scene.objects[i].f,
                                     parts_scene.objects[j].v, parts_scene.objects[j].f)

            for i in range(count):
                for j in range(i + 1, count):
                    key = (i, j)
                    if key in overlap:
                        rec = overlap[key]
                        pairs.append({'a': meta[i]['label'], 'b': meta[j]['label'], 'kind': 'overlap',
                                      'state': 'penetrating', 'contact': True,
                                      'distance': 0.0, 'depth': rec['depth'], 'fraction': rec['fraction'],
                                      'inside': meta[rec['by']]['label'], 'location': rec['location']})
                        continue
                    if names is None and _box_gap(boxes[i], boxes[j]) > within:
                        continue
                    d, pa, pb = exact(i, j)
                    if names is None and d > within:
                        continue
                    pairs.append({'a': meta[i]['label'], 'b': meta[j]['label'],
                                  'kind': 'touching' if d <= tol else 'gap',
                                  'state': 'touching' if d <= tol else 'gap', 'contact': d <= tol,
                                  'distance': 0.0 if d <= tol else float(d),
                                  'size_a': [round(float(x), 4) for x in (boxes[i][1] - boxes[i][0])],
                                  'size_b': [round(float(x), 4) for x in (boxes[j][1] - boxes[j][0])],
                                  'near_a': [round(float(x), 4) for x in pa],
                                  'near_b': [round(float(x), 4) for x in pb],
                                  'vector': [round(float(x), 4) for x in (pb - pa)]})
            # Nearest neighbour of every part; a part that touches or overlaps something is done already.
            for i in range(count):
                matched = [p for p in pairs if p['a'] == meta[i]['label'] or p['b'] == meta[i]['label']]
                if matched:
                    hit = sorted(matched, key=lambda p: (0 if p['kind'] == 'overlap' else 1, p.get('depth', 0) * -1))[0]
                    other = hit['b'] if hit['a'] == meta[i]['label'] else hit['a']
                    nearest[meta[i]['label']] = {'other': other, 'kind': hit['kind'], 'distance': hit['distance']}
                else:
                    order = sorted(range(count), key=lambda j: _box_gap(boxes[i], boxes[j]))[:12]
                    best = None
                    for j in order:
                        if j == i:
                            continue
                        if best is not None and _box_gap(boxes[i], boxes[j]) >= best['distance']:
                            break
                        d, _pa, _pb = exact(i, j)
                        cand = {'other': meta[j]['label'], 'kind': 'touching' if d <= tol else 'gap', 'distance': float(d)}
                        if best is None or d < best['distance']:
                            best = cand
                    if best is not None:
                        nearest[meta[i]['label']] = best
    rank = {'overlap': 0, 'gap': 1, 'touching': 2}
    pairs.sort(key=lambda p: (rank[p['kind']], -(p.get('depth', 0) if p['kind'] == 'overlap' else p['distance'])))
    if len(pairs) > max_pairs:
        pairs = pairs[:max_pairs]
    summary = {'touching': sum(1 for p in pairs if p['kind'] == 'touching'),
               'gaps': sum(1 for p in pairs if p['kind'] == 'gap'),
               'overlaps': sum(1 for p in pairs if p['kind'] == 'overlap'),
               'collisions': sum(1 for p in pairs if p['kind'] == 'overlap'), 'parts': len(meta)}
    return {'tolerance': float(tol), 'within': float(within), 'pairs': pairs, 'nearest': nearest,
            'summary': summary, 'objects': query,
            'text': distance_text(pairs, nearest, summary, tol, within, query=query)}


def _xyz(values) -> str:
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    return '(' + ', '.join(f'{(0.0 if abs(x) < 1e-12 else x):.3g}' for x in a[:3]) + ')'


def _neg_xyz(values) -> str:
    return _xyz(-np.asarray(values, dtype=np.float64))


def distance_text(pairs, nearest, summary, tol: float, within: float, query=None) -> str:
    """The report the model reads: whether two parts are in contact, and how.

    TOUCHING is in contact exactly right (no gap, no overlap); PENETRATING is in contact but
    clipping through; GAP is not in contact, with the distance between them.
    """
    lines = [f'CONTACT AND DISTANCE between parts: surfaces closer than {tol:.4g} count as touching; '
             f'gaps are listed up to {within:.4g}.']
    if query:
        lines.append(f'CONTACT CHECK of {", ".join(query)}: every pair among these parts is listed, whatever the distance.')
    collisions = [p for p in pairs if p['kind'] == 'overlap']
    if collisions:
        lines.append('COLLISION: yes, ' + str(len(collisions)) + ' pair(s) overlap (clipping): '
                     + ', '.join(f"{p['a']} <-> {p['b']}" for p in collisions[:8]))
    else:
        lines.append('COLLISION: none, no pair overlaps.')
    lines.append('States: TOUCHING = in contact, exactly right (no gap, no overlap); '
                 'PENETRATING = in contact but clipping; GAP = not in contact.')
    if not pairs:
        lines.append('No part is touching, within the gap limit, or overlapping another.')
        return '\n'.join(lines)
    for kind in ('overlap', 'gap', 'touching'):
        group = [p for p in pairs if p['kind'] == kind]
        if not group:
            continue
        lines.append({'overlap': 'PENETRATING (in contact, clipping):',
                      'gap': 'GAP (not in contact):',
                      'touching': 'TOUCHING (in contact, exactly right):'}[kind])
        for p in group:
            if kind == 'overlap':
                lines.append(f"  {p['a']} <-> {p['b']}: PENETRATING (in contact, clipping), overlap about {p['depth']:.4g} deep "
                             f"({100 * p['fraction']:.0f}% of {p['inside']} is inside the other), near {_xyz(p['location'])}")
            elif kind == 'gap':
                lines.append(f"  {p['a']} <-> {p['b']}: GAP (not in contact), {p['distance']:.4g} apart; moving {p['b']} by {_neg_xyz(p['vector'])} "
                             f"closes it; nearest points {_xyz(p['near_a'])} and {_xyz(p['near_b'])}")
            else:
                lines.append(f"  {p['a']} <-> {p['b']}: TOUCHING (in contact, exactly right: no gap, no overlap), "
                             f"contact at {_xyz(p['near_a'])}")
    loose = sorted(((name, rec) for name, rec in nearest.items() if rec['kind'] == 'gap'),
                   key=lambda item: -item[1]['distance'])[:10]
    if loose:
        lines.append('NOT IN CONTACT with anything (closest neighbour of each such part):')
        for name, rec in loose:
            lines.append(f"  {name}: nearest is {rec['other']} at {rec['distance']:.4g}")
    lines.append(f"SUMMARY {summary['touching']} touching (in contact, exactly right), {summary['gaps']} gap(s) (not in contact), "
                 f"{summary['overlaps']} penetrating (in contact, clipping), {summary['parts']} part(s).")
    return '\n'.join(lines)


def gap_issues(scene, topos, tol: float, gap_limit: float | None, ground: float = 0.0, max_findings: int = 10):
    """Issues for pairs of parts that are close but not joined (a gap no bigger than ``gap_limit``).

    A gap only counts as a join that was left unfinished when it is small next to the parts
    themselves: the distance has to stay inside a tenth of the smaller part's extent along the
    direction the two parts are separated in. A door panel that stands a hand's width in front
    of a deck is not a missing join, it is a door panel.
    """
    if gap_limit is None or gap_limit <= 0:
        return []
    report = measure(scene, topos, tol, within=gap_limit, ground=ground)
    issues = []
    for p in report['pairs']:
        if p['kind'] != 'gap':
            continue
        vector = np.abs(np.asarray(p.get('vector', [0.0, 0.0, 0.0]), dtype=np.float64))
        axis = int(np.argmax(vector)) if float(vector.sum()) > 0 else 2
        size_a = p.get('size_a') or [0.0, 0.0, 0.0]
        size_b = p.get('size_b') or [0.0, 0.0, 0.0]
        along = min(float(size_a[axis]), float(size_b[axis]))
        if along > 0 and p['distance'] > 0.1 * along:
            continue
        issues.append({'severity': 'warning', 'code': 'gap', 'object': p['a'], 'other': p['b'],
                       'message': (f"{p['a']} and {p['b']} are {p['distance']:.4g} apart without touching; "
                                   f"move {p['b']} by {_neg_xyz(p['vector'])} to close the gap"),
                       'location': p['near_a'], 'magnitude': p['distance']})
    issues.sort(key=lambda i: -i['magnitude'])
    return issues[:max_findings]
