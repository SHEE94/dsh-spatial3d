"""Spatial relations between parts: what rests on what, what floats, what penetrates,
and which faces are almost flush but not quite.

A "part" is one connected island of an object, so a table built from a top and
four legs is five parts even when the file stores it as one object.
"""
from __future__ import annotations

import numpy as np

from .geometry import EXIT_DIRECTIONS, AxisGrid, exit_distance, exit_moves, frame_axes, grid_residuals, infer_grid

NEAR_FACTOR = 10.0
SKEW_MIN_DEG = 0.05
SKEW_MAX_DEG = 15.0
SIZE_BAND = 0.05


def vec(a, digits: int = 4) -> list[float]:
    return [round(float(x), digits) for x in np.asarray(a).reshape(-1)]


def build_parts(scene, topos) -> list[dict]:
    """Connected parts of every object, with bounding box and area."""
    parts: list[dict] = []
    for oi, (o, topo) in enumerate(zip(scene.objects, topos)):
        island = topo['face_island']
        groups = [np.arange(len(o.f), dtype=np.int64)] if topo['islands'] <= 1 else [
            np.flatnonzero(island == k) for k in range(int(topo['islands']))]
        multi = len(groups) > 1
        for k, faces in enumerate(groups):
            if len(faces) == 0:
                continue
            pts = o.v[o.f[faces]].reshape(-1, 3)
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            parts.append({
                'object': oi, 'island': k, 'faces': faces,
                'label': f'{o.name}#{k + 1}' if multi else o.name,
                'lo': lo, 'hi': hi, 'size': hi - lo,
                'area': float(topo['face_areas'][faces].sum()),
                'skew': 0.0,
            })
    return parts


def placement(scene, topos, tol: float, ground: float, max_samples: int = 400):
    """Where every object sits relative to the ground and to the other objects."""
    objs = scene.objects
    boxes = [o.bbox() for o in objs]
    grids = [{axis: AxisGrid(o.v, o.f, axis) for axis in range(3)} if len(o.f) else None for o in objs]
    rng = np.random.default_rng(11)
    samples = []
    for o in objs:
        pts = np.vstack([o.v, o.v[o.f].mean(axis=1)]) if len(o.f) else o.v
        if len(pts) > max_samples:
            pts = pts[rng.choice(len(pts), max_samples, replace=False)]
        samples.append(pts)

    results: list[dict] = []
    issues: list[dict] = []
    for i, o in enumerate(objs):
        lo, hi = boxes[i]
        gap = float(lo[2] - ground)
        state = 'grounded' if abs(gap) <= tol else ('floating' if gap > 0 else 'sunk')
        info = {'state': state, 'gap': gap, 'bottom': float(lo[2]), 'restingOn': [],
                'floatingAbove': None, 'penetrating': [], 'touching': [],
                'held': state != 'floating', 'groupRoot': None, 'floatsWith': None, 'heldBy': None}
        for j, other in enumerate(objs):
            if j == i or grids[j] is None:
                continue
            olo, ohi = boxes[j]
            if olo[0] > hi[0] + tol or ohi[0] < lo[0] - tol or olo[1] > hi[1] + tol or ohi[1] < lo[1] - tol:
                continue
            if olo[2] > hi[2] + tol:
                continue
            pts = samples[i]
            inside = np.zeros(len(pts), dtype=bool)
            if topos[j]['closed'] and min(hi[2], ohi[2]) - max(lo[2], olo[2]) > tol:
                inside = (grids[j][2].crossings_above(pts) % 2) == 1
                # The parity test cannot tell a coincident face from a real overlap: a sample
                # that sits exactly on the other's surface has the crossing at its own height,
                # so the ray above it enters the solid. Such a sample is touching, not inside.
                on_surface = np.zeros(len(pts), dtype=bool)
                for axis in range(3):
                    gap_to_surface = grids[j][axis].distance_to_surface(pts, tol)
                    on_surface |= np.isfinite(gap_to_surface) & (gap_to_surface <= tol)
                inside &= ~on_surface
                n_in = int(inside.sum())
                if n_in >= max(2, int(0.01 * len(pts))):
                    moves = exit_moves(grids[j], pts[inside], tol)
                    depth = moves.min(axis=0)
                    k = int(np.argmax(depth))
                    clearing = moves.max(axis=1)
                    d = int(np.argmin(clearing))
                    at = pts[inside][k]
                    centre = 0.5 * (boxes[j][0] + boxes[j][1]) - 0.5 * (lo + hi)
                    similar = clearing <= clearing[d] * (1.0 + 1e-9) + 1e-12
                    if similar.sum() > 1 and float(EXIT_DIRECTIONS[d] @ centre) > 0:
                        # Ties (a leg just as deep in a table top as out of its top): leave towards
                        # the side away from the other object's centre.
                        opposite = [x for x in np.flatnonzero(similar) if float(EXIT_DIRECTIONS[x] @ centre) < 0]
                        if opposite:
                            d = int(min(opposite, key=lambda x: clearing[x]))
                    info['penetrating'].append({
                        'object': other.name, 'index': j, 'fraction': n_in / len(pts),
                        'depth': float(depth[k]), 'location': vec(at),
                        'exit': EXIT_DIRECTIONS[d].tolist(), 'shift': float(clearing[d]),
                    })
            q = pts[(pts[:, 2] >= olo[2] - tol) & ~inside]
            n_contact, level, n_tested = 0, None, 0
            if len(q):
                dist, hz = grids[j][2].below(q, tol)
                contact = dist <= tol
                n_contact = int(contact.sum())
                n_tested = len(q)
                if n_contact:
                    level = float(np.median(hz[contact]))
                if n_contact < max(2, int(0.01 * len(q))) and np.isfinite(dist).any():
                    k = int(np.argmin(dist))
                    current = info['floatingAbove']
                    if current is None or dist[k] < current['distance']:
                        info['floatingAbove'] = {'object': other.name, 'index': j,
                                                 'distance': float(dist[k]), 'location': vec(q[k])}
            # Thin supports under a large object leave none of the object's own samples above
            # them, so the other object's points at this object's underside are tested as well.
            if grids[i] is not None:
                q2 = samples[j]
                band = ((q2[:, 2] >= lo[2] - tol) & (q2[:, 2] <= lo[2] + tol)
                        & (q2[:, 0] >= lo[0] - tol) & (q2[:, 0] <= hi[0] + tol)
                        & (q2[:, 1] >= lo[1] - tol) & (q2[:, 1] <= hi[1] + tol))
                if band.any():
                    # `below` ignores points that sit inside the solid (their nearest surface is
                    # further down than the tolerance), so no separate inside test is needed.
                    q2 = q2[band]
                    dist2, _ = grids[i][2].below(q2, tol)
                    n_contact += int((dist2 <= tol).sum())
                    n_tested += len(q2)
                if n_contact >= max(2, int(0.01 * max(n_tested, 1))):
                    at = float(lo[2]) if level is None else level
                    # Contact at this object's own underside means it rests there. Contact at its top
                    # means the other object is the one resting on it (a leg under a table top).
                    if abs(at - float(lo[2])) <= tol:
                        info['restingOn'].append({'object': other.name, 'index': j, 'level': at, 'samples': n_contact})
                    info['touching'].append({'object': other.name, 'index': j, 'axis': 2,
                                             'samples': n_contact})
            # Side contact: a pane on a wall, a lantern on a bracket. Such a part neither rests
            # on anything nor stands on the ground, but it is attached to the other object.
            for axis in (0, 1):
                band = ((pts[:, axis] >= olo[axis] - tol) & (pts[:, axis] <= ohi[axis] + tol))
                if not band.any():
                    continue
                near = grids[j][axis].distance_to_surface(pts[band], tol)
                hits = int(np.count_nonzero(np.isfinite(near) & (near <= tol)))
                if hits:
                    info['touching'].append({'object': other.name, 'index': j, 'axis': axis, 'samples': hits})
        results.append(info)

        if state == 'sunk':
            issues.append({'severity': 'error', 'code': 'sunk', 'object': o.name, 'index': i,
                           'message': f'{o.name} extends {-gap:.4g} below the ground plane (z={ground:.4g})',
                           'location': vec([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]])})
        for pen in info['penetrating']:
            issues.append({'severity': 'error', 'code': 'penetration', 'object': o.name, 'index': i,
                           'message': (f'{o.name} penetrates {pen["object"]}: {100 * pen["fraction"]:.1f}% of its surface '
                                       f'is inside, about {pen["depth"]:.4g} deep'),
                           'location': pen['location']})

    # An object that rests on another, or passes into it, is joined to it: a lamp shade pushed
    # onto its pole is held by the pole, not floating. Joined objects form a group; the group is
    # held up when any member stands on the ground. Otherwise the whole group floats and the
    # lowest member is the one reported, so one cause gives one error.
    count = len(objs)
    parent = list(range(count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, info in enumerate(results):
        joined = ([r['index'] for r in info['restingOn']] + [p['index'] for p in info['penetrating']]
                  + [t['index'] for t in info.get('touching', [])])
        for other in joined:
            a, b = find(i), find(other)
            if a != b:
                parent[max(a, b)] = min(a, b)
    groups: dict[int, list[int]] = {}
    for i in range(count):
        groups.setdefault(find(i), []).append(i)
    for members in groups.values():
        held = any(results[m]['held'] for m in members)
        lowest = min(members, key=lambda m: (float(boxes[m][0][2]), m))
        for m in members:
            results[m]['held'] = held
            if held and not results[m]['restingOn'] and not results[m]['penetrating']:
                # Held through the others: they rest on this object, pass into it, or touch it.
                through = [objs[j].name for j in members if j != m and (
                    any(p['index'] == m for p in results[j]['penetrating'])
                    or any(r['index'] == m for r in results[j]['restingOn'])
                    or any(t['index'] == m for t in results[j].get('touching', [])))]
                results[m]['heldBy'] = ', '.join(through) or None
            if held or m == lowest:
                continue
            results[m]['floatsWith'] = objs[lowest].name
        if held:
            continue
        results[lowest]['groupRoot'] = lowest
        for m in members:
            if m != lowest:
                results[m]['groupRoot'] = lowest
        o, info = objs[lowest], results[lowest]
        gap = info['gap']
        above = info['floatingAbove']
        others = [objs[m].name for m in members if m != lowest]
        tail = f'; {", ".join(others)} are attached to it and float with it' if others else ''
        if above is not None and above['distance'] <= NEAR_FACTOR * tol:
            message = (f'{o.name} hovers {above["distance"]:.4g} above {above["object"]} without touching it '
                       f'(the gap should be 0 if it rests there)')
            location = above['location']
        elif above is not None:
            message = (f'{o.name} floats {gap:.4g} above the ground and {above["distance"]:.4g} above '
                       f'{above["object"]}; nothing touches it')
            location = above['location']
        else:
            message = f'{o.name} floats {gap:.4g} above the ground with nothing below it'
            location = vec([0.5 * (boxes[lowest][0][0] + boxes[lowest][1][0]),
                            0.5 * (boxes[lowest][0][1] + boxes[lowest][1][1]), boxes[lowest][0][2]])
        issues.append({'severity': 'error', 'code': 'floating', 'object': o.name, 'index': lowest,
                       'message': message + tail, 'location': location})
    return results, issues


def planar_patches(v: np.ndarray, f: np.ndarray, tol: float, min_area: float) -> list[dict]:
    """Flat face groups of a part, each with a canonical normal, plane offset, area and centre."""
    if len(f) == 0:
        return []
    p = v[f]
    cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area2 = np.linalg.norm(cr, axis=1)
    keep = area2 > 0
    if not keep.any():
        return []
    n = cr[keep] / area2[keep][:, None]
    area = 0.5 * area2[keep]
    c = p[keep].mean(axis=1)
    dominant = np.argmax(np.abs(n), axis=1)
    sign = np.sign(n[np.arange(len(n)), dominant])
    sign[sign == 0] = 1.0
    nc = n * sign[:, None]
    d = (nc * c).sum(axis=1)
    keys = np.round(nc * 50.0).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    patches: list[dict] = []
    for g in range(int(inverse.max()) + 1):
        sel = np.flatnonzero(inverse == g)
        if len(sel) == 0:
            continue
        sel = sel[np.argsort(d[sel])]
        cuts = np.flatnonzero(np.diff(d[sel]) > tol) + 1
        for chunk in np.split(sel, cuts):
            total = float(area[chunk].sum())
            if total < min_area:
                continue
            w = area[chunk] / total
            nn = (nc[chunk] * w[:, None]).sum(axis=0)
            norm = np.linalg.norm(nn)
            if norm < 1e-9:
                continue
            nn = nn / norm
            dom = int(np.argmax(np.abs(nn)))
            if nn[dom] < 0:
                nn = -nn
            patches.append({'n': nn, 'd': float((d[chunk] * w).sum()), 'area': total,
                            'center': (c[chunk] * w[:, None]).sum(axis=0),
                            'raw': (n[chunk] * w[:, None]).sum(axis=0)})
    return patches


def _normal_key(n: np.ndarray) -> tuple[int, ...]:
    return tuple(int(x) for x in np.round(n * 50.0))


def near_misses(parts: list[dict], scene, tol: float, max_items: int) -> list[dict]:
    """Pairs of flat, axis-aligned faces on different parts that are almost coplanar but off by more than the tolerance.

    Chamfers and other sloped faces are left out: two 45-degree bevels on different
    parts are parallel by construction and are never meant to be flush.
    """
    patches = []
    for part in parts:
        o = scene.objects[part['object']]
        patches.append(planar_patches(o.v, o.f[part['faces']], tol, max(0.01 * part['area'], tol * tol)))
    centres = np.array([0.5 * (p['lo'] + p['hi']) for p in parts]) if parts else np.zeros((0, 3))
    radii = np.array([0.5 * float(np.linalg.norm(p['size'])) for p in parts]) if parts else np.zeros(0)
    found: list[dict] = []
    for a in range(len(parts)):
        for b in range(a + 1, len(parts)):
            reach = 1.5 * 2.0 * min(radii[a], radii[b])
            if float(np.linalg.norm(centres[a] - centres[b])) > reach + radii[a] + radii[b]:
                continue
            index: dict[tuple[int, ...], list[dict]] = {}
            for q in patches[b]:
                index.setdefault(_normal_key(q['n']), []).append(q)
            for p in patches[a]:
                if float(np.abs(p['n']).max()) < 0.9:
                    continue
                # Only faces that point the same way can be meant to be flush; the opposite
                # side of a neighbouring part shares the key but is never a slip.
                cands = [q for q in index.get(_normal_key(p['n']), [])
                         if float(np.dot(p['raw'], q['raw'])) >= 0.9]
                if not cands:
                    continue
                best = min(cands, key=lambda q: abs(q['d'] - p['d']))
                delta = p['d'] - best['d']
                small, large = min(p['area'], best['area']), max(p['area'], best['area'])
                if abs(delta) <= tol or small < 0.2 * large:
                    continue
                # An offset only looks like a slip when it is small compared with the faces themselves.
                if abs(delta) > max(3.0 * tol, 0.05 * float(np.sqrt(small))):
                    continue
                if float(np.linalg.norm(p['center'] - best['center'])) > reach:
                    continue
                found.append({
                    'severity': 'warning', 'code': 'near_miss',
                    'object': parts[a]['label'], 'other': parts[b]['label'],
                    'delta': float(delta), 'area_a': p['area'], 'area_b': best['area'], 'normal': p['n'],
                    'level': 0.5 * (p['d'] + best['d']),
                    'location': vec(0.5 * (p['center'] + best['center'])),
                    'magnitude': abs(delta),
                })
    found.sort(key=lambda m: -m['magnitude'])
    return found[:max_items]


def alignment(scene, parts: list[dict], tol: float, grid, max_items: int):
    """Grid snapping, slight rotations, near-flush faces and inconsistent sizes."""
    issues: list[dict] = []
    per_object: list[dict] = [{} for _ in scene.objects]
    issues.extend(_grid_issues(scene, parts, tol, grid, per_object))

    for part in parts:
        o = scene.objects[part['object']]
        axes = frame_axes(o.v, o.f[part['faces']])
        if not axes:
            continue
        direction, angle, _ = max(axes, key=lambda a: a[1])
        part['skew'] = angle
        part['skew_axis'] = direction
        if SKEW_MIN_DEG < angle < SKEW_MAX_DEG and part['area'] >= 0.02 * max(o.area(), 1e-300):
            centre = 0.5 * (part['lo'] + part['hi'])
            issues.append({
                'severity': 'warning', 'code': 'skew', 'object': part['label'], 'index': part['object'],
                'message': (f'{part["label"]} is rotated {angle:.3g} degrees off the world axes '
                            f'(axis {vec(direction, 3)})'),
                'location': vec(centre), 'magnitude': angle,
            })

    for miss in near_misses(parts, scene, tol, max_items):
        axis_index = int(np.argmax(np.abs(miss['normal'])))
        axis = 'XYZ'[axis_index]
        direction = '+' if miss['normal'][axis_index] > 0 else '-'
        side = 'further' if miss['delta'] > 0 else 'closer'
        miss['message'] = (f'{miss["object"]} face {direction}{axis} (area {miss["area_a"]:.3g}) is {abs(miss["delta"]):.4g} '
                           f'{side} than {miss["other"]} face {direction}{axis} (area {miss["area_b"]:.3g}) '
                           f'at {axis.lower()}={miss["level"]:.4g}')
        issues.append(miss)

    issues.extend(part_size_mismatches(parts, tol, max_items))
    return per_object, issues


def axis_aligned_share(o, faces: np.ndarray) -> float:
    """Share of a part's surface whose faces are within two degrees of a world axis."""
    p = o.v[o.f[faces]]
    cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area2 = np.linalg.norm(cr, axis=1)
    total = float(area2.sum())
    if total <= 0:
        return 0.0
    aligned = np.abs(cr).max(axis=1) >= np.cos(np.radians(2.0)) * area2
    return float(area2[aligned].sum() / total)


def _grid_issues(scene, parts: list[dict], tol: float, grid, per_object: list[dict]) -> list[dict]:
    """Vertices (when a grid is given) or box extents (when one is inferred) that miss the grid."""
    issues: list[dict] = []
    if grid is not None:
        for i, o in enumerate(scene.objects):
            if len(o.v) == 0:
                continue
            res = grid_residuals(o.v, grid)
            off = res > tol
            per_object[i]['grid'] = {'step': float(grid), 'inferred': False, 'basis': 'vertices',
                                     'offGrid': int(off.sum()), 'maxOff': float(res.max())}
            if off.any():
                k = int(np.argmax(res))
                issues.append({
                    'severity': 'warning', 'code': 'off_grid', 'object': o.name, 'index': i,
                    'message': (f'{o.name}: {int(off.sum())} of {len(o.v)} vertices are off the '
                                f'{grid:.4g} grid by up to {res.max():.4g} (e.g. at {vec(o.v[k])})'),
                    'location': vec(o.v[k]), 'magnitude': float(res.max()),
                })
        return issues

    boxy = [p for p in parts if axis_aligned_share(scene.objects[p['object']], p['faces']) >= 0.9]
    if not boxy:
        return issues
    extents = np.array([np.concatenate([p['lo'], p['hi']]) for p in boxy])
    step, _ = infer_grid(extents, tol)
    if step is None:
        return issues
    for part in boxy:
        ext = np.concatenate([part['lo'], part['hi']])
        res = np.abs(ext / step - np.round(ext / step)) * step
        off = res > tol
        if any(np.all(np.abs(ext / sub - np.round(ext / sub)) * sub <= tol)
               for sub in (step / 2, step / 2.5, step / 4, step / 5) if sub >= 4 * tol):
            continue  # placed on a deliberate finer grid
        entry = per_object[part['object']].setdefault('grid', {'step': float(step), 'inferred': True, 'basis': 'extents',
                                                              'offGrid': 0, 'maxOff': 0.0})
        entry['offGrid'] += int(off.sum())
        entry['maxOff'] = max(entry['maxOff'], float(res.max()))
        if off.any():
            k = int(np.argmax(res))
            axis = 'XYZ'[k % 3]
            value = ext[k]
            issues.append({
                'severity': 'warning', 'code': 'off_grid', 'object': part['label'], 'index': part['object'],
                'message': (f'{part["label"]} is off the {step:.4g} grid: its {"min" if k < 3 else "max"} {axis} '
                            f'is {value:.4g}, {res[k]:.4g} from the grid point {round(value / step) * step:.4g}'),
                'location': vec(0.5 * (part['lo'] + part['hi'])), 'magnitude': float(res.max()),
            })
    return issues


def part_size_mismatches(parts: list[dict], tol: float, max_items: int) -> list[dict]:
    """Groups of parts that look like copies of each other but differ slightly in size."""
    n = len(parts)
    if n < 2 or n > 600:
        return []
    dims = np.array([np.sort(p['size'])[::-1] for p in parts])
    order = np.argsort(dims[:, 0])
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ii in range(n):
        a = int(order[ii])
        for jj in range(ii + 1, n):
            b = int(order[jj])
            if dims[b, 0] > dims[a, 0] * (1 + SIZE_BAND) + tol:
                break
            diff = np.abs(dims[a] - dims[b])
            if np.all(diff <= tol):
                continue
            if np.any(diff > SIZE_BAND * np.maximum(dims[a], dims[b]) + tol):
                continue
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    found: list[dict] = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        d = dims[members]
        spread = d.max(axis=0) - d.min(axis=0)
        k = int(np.argmax(spread))
        labels = [parts[m]['label'] for m in members]
        names = ', '.join(labels[:6]) + (f' and {len(labels) - 6} more' if len(labels) > 6 else '')
        found.append({
            'severity': 'warning', 'code': 'size_mismatch', 'object': labels[0], 'other': labels[1],
            'index': parts[members[0]]['object'],
            'message': (f'{names} look like copies but differ in size by up to {spread[k]:.4g} along {"XYZ"[k]} '
                        f'({d[:, k].min():.4g} to {d[:, k].max():.4g})'),
            'location': vec(0.5 * (parts[members[0]]['lo'] + parts[members[0]]['hi'])),
            'magnitude': float(spread.max()),
        })
    found.sort(key=lambda m: -m['magnitude'])
    return found[:max_items]
