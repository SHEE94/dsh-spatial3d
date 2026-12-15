"""Topology analysis on position-welded meshes.

Models written by language models are often triangle soups: every face has its
own vertices, or two parts that should be one solid are split along a seam.
Analysing the raw index buffer would report every triangle edge as an open
boundary, so everything here first welds vertices that sit at identical
positions and then looks at the welded mesh. Vertices that are merely close
(within the tolerance) stay separate, which is what makes hairline cracks
visible.
"""
from __future__ import annotations

import numpy as np


def exact_weld(v: np.ndarray):
    """Merge vertices at identical positions.

    Returns ``(weld_id, first)``: the welded index of every vertex and, for
    each welded index, one original vertex that represents it.
    """
    if len(v) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    lo = v.min(axis=0)
    extent = float(np.max(v.max(axis=0) - lo))
    q = max(extent * 1e-9, 1e-12)
    keys = np.round((v - lo) / q).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return np.asarray(inverse).reshape(-1).astype(np.int64), np.asarray(first).reshape(-1).astype(np.int64)


def weld_positions(v: np.ndarray, weld_id: np.ndarray, first: np.ndarray) -> np.ndarray:
    return v[first]


def analyze(vw: np.ndarray, fw: np.ndarray, tol: float, max_items: int = 8, deep: bool = True) -> dict:
    """Topology facts of one welded mesh.

    ``vw`` are welded vertex positions, ``fw`` welded triangle indices and
    ``tol`` the length tolerance of the scene. ``max_items`` bounds the example
    lists. Set ``deep`` to False to skip the slower searches (boundary loops,
    cracks, T-junctions).
    """
    t = len(fw)
    out: dict = {
        'vertices': int(len(vw)), 'faces': int(t), 'edges': 0,
        'boundary_edges': np.zeros((0, 2), dtype=np.int64),
        'nonmanifold_edges': np.zeros((0, 2), dtype=np.int64),
        'flipped_edges': 0, 'flipped_edge_ids': np.zeros((0, 2), dtype=np.int64),
        'degenerate_faces': 0, 'degenerate_face_ids': np.zeros(0, dtype=np.int64),
        'duplicate_faces': 0, 'loose_vertices': 0,
        'islands': 0, 'face_island': np.zeros(t, dtype=np.int64),
        'closed': t > 0, 'euler': 0,
        'holes': [], 'cracks': [], 't_junctions': [],
    }
    if t == 0:
        out['loose_vertices'] = int(len(vw))
        return out

    # Directed edges with their face, and the undirected key used for grouping.
    directed = np.concatenate([fw[:, [0, 1]], fw[:, [1, 2]], fw[:, [2, 0]]])
    face_of = np.tile(np.arange(t, dtype=np.int64), 3)
    und = np.sort(directed, axis=1)
    order = np.lexsort((und[:, 1], und[:, 0]))
    und_s = und[order]
    face_s = face_of[order]
    ascending = directed[order, 0] == und_s[:, 0]
    fresh = np.ones(len(und_s), dtype=bool)
    fresh[1:] = (und_s[1:] != und_s[:-1]).any(axis=1)
    starts = np.flatnonzero(fresh)
    counts = np.diff(np.append(starts, len(und_s)))
    out['edges'] = int(len(starts))
    # One integer per directed-edge row, sorted: a lookup table from an edge to its faces.
    out['_ekey'] = und_s[:, 0] * len(vw) + und_s[:, 1]
    out['_face_s'] = face_s

    boundary = starts[counts == 1]
    nonmanifold = starts[counts > 2]
    manifold = starts[counts == 2]
    out['boundary_edges'] = und_s[boundary]
    out['nonmanifold_edges'] = und_s[nonmanifold]
    out['unique_edges'] = und_s[starts]
    out['edge_counts'] = counts
    out['edge_faces'] = np.stack([face_s[starts], face_s[np.minimum(starts + 1, len(face_s) - 1)]], axis=1)

    # Two faces that traverse a shared edge in the same direction disagree on winding.
    same = ascending[manifold] == ascending[manifold + 1]
    out['flipped_edges'] = int(same.sum())
    out['flipped_edge_ids'] = und_s[manifold][same]
    out['manifold_edges'] = und_s[manifold]
    out['manifold_face_pairs'] = np.stack([face_s[manifold], face_s[manifold + 1]], axis=1)

    # Degenerate faces: a repeated vertex, or no area at all.
    p = vw[fw]
    area2 = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    extent = float(np.max(vw.max(axis=0) - vw.min(axis=0))) if len(vw) else 0.0
    tiny = (extent * 1e-7) ** 2
    degenerate = (fw[:, 0] == fw[:, 1]) | (fw[:, 1] == fw[:, 2]) | (fw[:, 0] == fw[:, 2]) | (area2 <= tiny)
    out['degenerate_faces'] = int(degenerate.sum())
    out['degenerate_face_ids'] = np.flatnonzero(degenerate)
    out['face_areas'] = 0.5 * area2

    _, face_counts = np.unique(np.sort(fw, axis=1), axis=0, return_counts=True)
    out['duplicate_faces'] = int((face_counts - 1).sum())

    used = np.zeros(len(vw), dtype=bool)
    used[fw.reshape(-1)] = True
    out['loose_vertices'] = int((~used).sum())

    # Connected islands.
    parent = list(range(len(vw)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in fw.tolist():
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra
        ra = find(a)
        rc = find(c)
        if ra != rc:
            parent[rc] = ra
    roots = np.fromiter((find(i) for i in range(len(vw))), dtype=np.int64, count=len(vw))
    _, face_island = np.unique(roots[fw[:, 0]], return_inverse=True)
    face_island = np.asarray(face_island).reshape(-1)
    out['islands'] = int(face_island.max() + 1)
    out['face_island'] = face_island
    out['closed'] = bool(len(boundary) == 0 and len(nonmanifold) == 0 and out['degenerate_faces'] == 0)
    out['euler'] = int(len(vw) - out['loose_vertices'] - len(starts) + t)

    if deep:
        loops = _trace_loops(out['boundary_edges']) if len(out['boundary_edges']) <= 200_000 else []
        out['holes'] = _describe_loops(vw, loops, max_items)
        out['cracks'] = _find_cracks(vw, out['boundary_edges'], tol, max_items) if len(out['boundary_edges']) <= 100_000 else []
        out['t_junctions'] = _find_t_junctions(vw, fw, out['unique_edges'], out['_ekey'], face_s, len(vw), tol, max_items)
    return out


def _trace_loops(edges: np.ndarray) -> list[tuple[list[int], bool]]:
    """Walk boundary edges into vertex loops; each entry is (ring, closed).

    A vertex where two holes touch is visited twice; the part of the walk
    between the two visits is then split off as its own loop.
    """
    adjacency: dict[int, list[int]] = {}
    for a, b in edges.tolist():
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    used: set[tuple[int, int]] = set()
    loops: list[tuple[list[int], bool]] = []
    for a, b in edges.tolist():
        first = (a, b) if a < b else (b, a)
        if first in used:
            continue
        used.add(first)
        walk = [a]
        position = {a: 0}
        cur = b
        while True:
            if cur in position:
                p = position[cur]
                loops.append((walk[p:], True))
                for vertex in walk[p + 1:]:
                    del position[vertex]
                # Keep the repeated vertex: the walk continues from it along its next free edge.
                walk = walk[:p + 1]
            else:
                position[cur] = len(walk)
                walk.append(cur)
            nxt = None
            for cand in adjacency[cur]:
                key = (cur, cand) if cur < cand else (cand, cur)
                if key not in used:
                    used.add(key)
                    nxt = cand
                    break
            if nxt is None:
                break
            cur = nxt
        if len(walk) > 1:
            loops.append((walk, False))
    return loops


def _describe_loops(v: np.ndarray, loops: list[tuple[list[int], bool]], max_items: int) -> list[dict]:
    described = []
    for loop, closed in loops:
        pts = v[np.asarray(loop, dtype=np.int64)]
        seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1) if closed else np.linalg.norm(np.diff(pts, axis=0), axis=1)
        described.append({
            'vertices': len(loop), 'closed': bool(closed and len(loop) >= 3), 'perimeter': float(seg.sum()),
            'center': pts.mean(axis=0), 'size': pts.max(axis=0) - pts.min(axis=0),
            'min_edge': float(seg.min()) if len(seg) else 0.0,
        })
    described.sort(key=lambda h: -h['perimeter'])
    return described[:max_items]


def _find_cracks(v: np.ndarray, boundary: np.ndarray, tol: float, max_items: int) -> list[dict]:
    """Boundary edges that face a near-identical boundary edge across a hairline gap."""
    if len(boundary) < 2 or tol <= 0:
        return []
    a = v[boundary[:, 0]]
    b = v[boundary[:, 1]]
    mid = 0.5 * (a + b)
    order = np.argsort(mid[:, 0])
    mid_s = mid[order]
    pairs: list[tuple[int, int, float]] = []
    for i in range(len(boundary)):
        x = mid[i, 0]
        lo = np.searchsorted(mid_s[:, 0], x - tol, 'left')
        hi = np.searchsorted(mid_s[:, 0], x + tol, 'right')
        for j in order[lo:hi]:
            if j <= i:
                continue
            if np.linalg.norm(mid[i] - mid[j]) > tol:
                continue
            gap = 0.5 * (np.linalg.norm(a[i] - a[j]) + np.linalg.norm(b[i] - b[j]))
            if gap <= tol:
                pairs.append((i, int(j), float(gap)))
    if not pairs:
        return []
    cracks = []
    for i, j, gap in pairs[:max_items]:
        cracks.append({'location': mid[i], 'gap': gap, 'length': float(np.linalg.norm(b[i] - a[i]))})
    total_length = float(sum(np.linalg.norm(b[i] - a[i]) for i, _, _ in pairs))
    return [{'pairs': len(pairs), 'total_length': total_length, 'max_gap': max(p[2] for p in pairs), 'examples': cracks}]


def _find_t_junctions(v: np.ndarray, fw: np.ndarray, edges: np.ndarray, ekey: np.ndarray, face_s: np.ndarray,
                      nverts: int, tol: float, max_items: int, max_edges: int = 150_000) -> list[dict]:
    """T-junctions: a vertex that lies on an edge shared with no face of its own.

    The vertex must also be joined to both ends of that edge, which is what
    makes the edge a crack: one side runs A-B in one piece, the other side runs
    A-V-B in two.
    """
    if len(edges) == 0 or len(v) < 4 or tol <= 0:
        return []
    if len(edges) > max_edges:
        step = int(np.ceil(len(edges) / max_edges))
        edges = edges[::step]

    def has_edge(p: int, q: int) -> bool:
        key = min(p, q) * nverts + max(p, q)
        at = int(np.searchsorted(ekey, key, 'left'))
        return at < len(ekey) and int(ekey[at]) == key

    a = v[edges[:, 0]]
    b = v[edges[:, 1]]
    ab = b - a
    length2 = (ab * ab).sum(axis=1)
    length = np.sqrt(length2)
    cell = max(float(np.median(length)), tol * 20.0, 1e-12)
    origin = v.min(axis=0) - cell
    vk = np.floor((v - origin) / cell).astype(np.int64)
    dims = vk.max(axis=0) + 1
    vkey = vk[:, 0] + vk[:, 1] * dims[0] + vk[:, 2] * dims[0] * dims[1]
    srt = np.argsort(vkey)
    vkey_s = vkey[srt]
    lo = np.maximum(np.floor((np.minimum(a, b) - tol - origin) / cell).astype(np.int64), 0)
    hi = np.minimum(np.floor((np.maximum(a, b) + tol - origin) / cell).astype(np.int64), dims - 1)
    hits: list[dict] = []
    seen: set[tuple[int, int, int]] = set()
    offsets = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.int64)
    for e in range(len(edges)):
        if length[e] <= 4 * tol:
            continue
        nx = int(hi[e, 0] - lo[e, 0] + 1)
        ny = int(hi[e, 1] - lo[e, 1] + 1)
        nz = int(hi[e, 2] - lo[e, 2] + 1)
        if nx * ny * nz <= 64:
            ix = lo[e, 0] + (np.arange(nx * ny) % nx)
            iy = lo[e, 1] + (np.arange(nx * ny) // nx)
            keys = (ix + iy * dims[0])[None, :] + (np.arange(nz) * dims[0] * dims[1])[:, None]
            key_groups = [keys.reshape(-1)]
        else:
            # A long edge: walk it in half-cell steps and take the cells around each step.
            n = int(np.ceil(length[e] / (cell * 0.5)))
            pts = a[e] + ((np.arange(n) + 0.5) / n)[:, None] * ab[e]
            base = np.floor((pts - cell * 0.5000001 - origin) / cell).astype(np.int64)
            cells = np.clip(base[:, None, :] + offsets[None, :, :], 0, dims - 1)
            keys = cells[..., 0] + cells[..., 1] * dims[0] + cells[..., 2] * dims[0] * dims[1]
            key_groups = [np.unique(keys)]
        for keys in key_groups:
            left = np.searchsorted(vkey_s, keys, 'left')
            right = np.searchsorted(vkey_s, keys, 'right')
            if not (right > left).any():
                continue
            cand = np.concatenate([srt[l:r] for l, r in zip(left, right) if r > l])
            p = v[cand]
            t = ((p - a[e]) @ ab[e]) / length2[e]
            proj = a[e] + t[:, None] * ab[e]
            dist = np.linalg.norm(p - proj, axis=1)
            mask = ((t > 0) & (t < 1) & (dist <= tol)
                    & (np.linalg.norm(p - a[e], axis=1) > tol) & (np.linalg.norm(p - b[e], axis=1) > tol))
            for vi in cand[mask].tolist():
                ea, eb = int(edges[e, 0]), int(edges[e, 1])
                key = (vi, ea, eb)
                if key in seen:
                    continue
                edge_key = ea * nverts + eb
                left = int(np.searchsorted(ekey, edge_key, 'left'))
                right = int(np.searchsorted(ekey, edge_key, 'right'))
                if any(vi in fw[f] for f in face_s[left:right]):
                    continue
                if not has_edge(ea, vi) or not has_edge(eb, vi):
                    continue
                seen.add(key)
                hits.append({'location': v[vi], 'edge': [a[e], b[e]], 'distance': float(np.linalg.norm(v[vi] - (a[e] + ((v[vi] - a[e]) @ ab[e]) / length2[e] * ab[e])))})
                if len(hits) >= 2000:
                    break
            if len(hits) >= 2000:
                return hits[:max_items]
    hits.sort(key=lambda h: -h['distance'])
    return hits[:max_items]


def boundary_loops_for_repair(vw: np.ndarray, boundary: np.ndarray) -> list[tuple[list[int], bool]]:
    """Boundary loops as (vertex ring, closed), used by hole filling."""
    return _trace_loops(boundary)
