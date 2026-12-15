"""A quality gate past "it is not broken": how the thing reads, not just whether it fits.

The checks that came before answer "is it valid": no holes, nothing floating, nothing
cutting into anything. These answer "would a person look at it and believe it", in
six groups:

  1. ``pixel_report``     - read the finished picture: exposure, contrast, clipping,
                             sharpness.
  2. ``stability_report`` / ``coplanar_report`` - will it topple; is the contact wide
                             enough; do two faces sit exactly on each other (z-fight).
  3. ``repetition_report`` / ``detail_report`` / ``visibility_report`` / ``scale_report``
                          - the copy-paste look, detail only on one side, parts too
                             small to see, parts out of scale with what they claim.
  4. ``material_report`` / ``texture_scale_report`` - metal that is not metallic,
                             glass that is not transparent, the same wood at two sizes.
  5. ``budget_report`` / ``naming_report`` / ``auto_polish`` - triangle budget, naming
                             lint, and the build-fix-recheck loop.
  6. ``routing.route_bundle`` - several cables laid as a parallel bundle.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    'pixel_report', 'stability_report', 'coplanar_report', 'repetition_report',
    'detail_report', 'visibility_report', 'scale_report', 'material_report',
    'texture_scale_report', 'budget_report', 'naming_report', 'auto_polish',
    'gate', 'gate_text',
]

# The size of a real thing, as a sanity anchor for parts that are named after one.
SCALE_REFERENCES = {
    'door': 2.05, 'window': 1.2, 'chair': 0.9, 'table': 0.75, 'person': 1.7,
    'human': 1.7, 'mug': 0.09, 'cup': 0.09, 'bottle': 0.25, 'book': 0.22,
    'car': 1.45, 'house': 6.0, 'cabin': 3.0, 'tree': 6.0, 'pine': 5.0,
}


# -- 1. the picture ------------------------------------------------------------------

def pixel_report(image_path: str) -> dict:
    """Measure a rendered picture for the things a glance catches: exposure, contrast,
    clipping and sharpness.

    These are the measurements the geometry budget cannot make: a model can be
    perfectly built and still come out as a grey blob.
    """
    from PIL import Image

    image = Image.open(image_path).convert('RGB')
    array = np.asarray(image, dtype=np.float64) / 255.0
    lum = 0.2126 * array[..., 0] + 0.7152 * array[..., 1] + 0.0722 * array[..., 2]
    top = array.max(axis=2)
    bottom = array.min(axis=2)
    sat = np.where(top > 1e-6, (top - bottom) / np.maximum(top, 1e-6), 0.0)

    lap = (4.0 * lum[1:-1, 1:-1] - lum[:-2, 1:-1] - lum[2:, 1:-1]
           - lum[1:-1, :-2] - lum[1:-1, 2:])
    report = {
        'width': int(image.width), 'height': int(image.height),
        'mean': round(float(lum.mean()), 4), 'contrast': round(float(lum.std()), 4),
        'high_clip': round(float((lum > 0.98).mean()), 4),
        'low_clip': round(float((lum < 0.02).mean()), 4),
        'saturation_clip': round(float((sat > 0.95).mean()), 4),
        'saturation_mean': round(float(sat.mean()), 4),
        'sharpness': round(float(lap.var()), 6),
    }
    flags: list[dict] = []
    if report['high_clip'] > 0.10:
        flags.append({'code': 'overexposed', 'message': f'{100 * report["high_clip"]:.0f}% of the picture is white; '
                                                         'lower the exposure or the light energy'})
    if report['mean'] < 0.06 or report['low_clip'] > 0.55:
        flags.append({'code': 'underexposed', 'message': 'the picture is crushed to black; raise exposure or add a fill light'})
    if report['contrast'] < 0.055:
        flags.append({'code': 'low_contrast', 'message': 'the picture is flat: everything sits at the same brightness'})
    if report['sharpness'] < 8e-5:
        flags.append({'code': 'blurry', 'message': 'the frame is soft; lower the blur or focus on the subject'})
    if report['saturation_clip'] > 0.10:
        flags.append({'code': 'colour_clipping', 'message': f'{100 * report["saturation_clip"]:.0f}% of the picture is '
                                                            'fully saturated; pull the saturation back'})
    report['flags'] = flags
    return report


def pixel_text(report: dict) -> str:
    lines = [f"PICTURE: {report['width']}x{report['height']}  mean {report['mean']:.2f}  contrast "
             f"{report['contrast']:.2f}  sharpness {report['sharpness']:.5f}"]
    lines.append('  clipping: high %.1f%%  low %.1f%%  saturation %.1f%%' % (
        100 * report['high_clip'], 100 * report['low_clip'], 100 * report['saturation_clip']))
    for flag in report['flags']:
        lines.append(f"  [{flag['code']}] {flag['message']}")
    if not report['flags']:
        lines.append('  the picture measures fine')
    return '\n'.join(lines)


# -- 2. stability, contact, coplanar faces --------------------------------------------

def _volume_centroid(mesh):
    """Volume centroid of a closed mesh, or None when it has no volume."""
    v = np.asarray(mesh.v, dtype=np.float64)
    f = np.asarray(mesh.f)
    if len(f) == 0:
        return None
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    six = np.einsum('ij,ij->i', a, np.cross(b, c))
    total = float(six.sum())
    if abs(total) < 1e-12:
        return None
    centroid = ((a + b + c) * six[:, None]).sum(axis=0) / (4.0 * total)
    return centroid, abs(total) / 6.0


def _convex_hull(points):
    """Monotone-chain convex hull of 2-D points, counter-clockwise."""
    pts = sorted({(round(float(p[0]), 6), round(float(p[1]), 6)) for p in points})
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _inside_hull(point, hull):
    """Is a 2-D point inside (or on) a convex hull?"""
    if len(hull) < 3:
        return False
    x, y = float(point[0]), float(point[1])
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) < -1e-9:
            return False
    return True


def stability_report(meshes, tol: float | None = None, ground: float = 0.0) -> dict:
    """Will the part stand: is its centre of mass over its footprint, and how wide is that
    footprint?

    A part that stands on a needle looks ready to fall even if it is mathematically at
    rest. The check comes from the body itself: the centroid of its volume, and the
    convex hull of the vertices that touch what is below. Only parts that stand on the
    ground are judged: anything hung on another part (a clamp on a pipe, a lamp on a
    wall) is held by it, not standing.
    """
    findings: list[dict] = []
    if not meshes:
        return {'findings': findings}
    all_v = np.vstack([np.asarray(m.v) for m in meshes])
    span = float(np.linalg.norm(all_v.max(axis=0) - all_v.min(axis=0)))
    if tol is None:
        tol = span / 1000.0
    for mesh in meshes:
        v = np.asarray(mesh.v, dtype=np.float64)
        if len(v) == 0:
            continue
        if float(v[:, 2].min()) > float(ground) + tol * 3.0:
            continue
        info = _volume_centroid(mesh)
        if info is None:
            continue
        centroid, volume = info
        if volume <= 0:
            continue
        bottom = float(v[:, 2].min())
        height = float(v[:, 2].max()) - bottom
        if height <= tol:
            continue
        band = max(tol * 2.0, height * 0.004)
        contact = v[v[:, 2] <= bottom + band]
        if len(contact) < 3:
            continue
        hull = _convex_hull(contact[:, :2])
        if len(hull) < 3:
            continue
        hull_area = 0.0
        for i in range(len(hull)):
            x1, y1 = hull[i]
            x2, y2 = hull[(i + 1) % len(hull)]
            hull_area += x1 * y2 - x2 * y1
        hull_area = abs(hull_area) / 2.0
        bbox_area = float((v[:, 0].max() - v[:, 0].min()) * (v[:, 1].max() - v[:, 1].min()))
        # An object whose underside slopes (a terrain, a river ribbon) has no flat
        # footprint to stand on: its lowest vertices are only one end of it, and the
        # test does not apply.
        if bbox_area > 0 and hull_area < 0.05 * bbox_area:
            continue
        across = float(min(v[:, 0].max() - v[:, 0].min(), v[:, 1].max() - v[:, 1].min()))
        foot = max(hull[i][0] for i in range(len(hull))) - min(h[0] for h in hull)
        foot = max(foot, max(h[1] for h in hull) - min(h[1] for h in hull))
        if not _inside_hull(centroid[:2], hull):
            offset = float(np.linalg.norm(centroid[:2] - np.mean(contact[:, :2], axis=0)))
            findings.append({'object': mesh.name, 'issue': 'topples',
                             'detail': f'the centre of mass sits {offset:.4g} outside the footprint; it would tip over'})
        elif across > 0 and foot / across < 0.12:
            findings.append({'object': mesh.name, 'issue': 'point_contact',
                             'detail': f'stands on {100 * foot / across:.0f}% of its width - looks like it would fall'})
    return {'findings': findings}


def coplanar_report(meshes, tol: float = 1e-3, max_faces: int = 600) -> dict:
    """Faces of two different parts that lie in exactly the same plane and overlap.

    That is z-fighting: two surfaces at the same depth, fighting for the same pixel.
    The ordinary checks treat touching as good; this catches the one touching that is
    not good.
    """
    entries = []
    for mesh in meshes:
        v = np.asarray(mesh.v, dtype=np.float64)
        f = np.asarray(mesh.f)
        if len(f) == 0:
            continue
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        normal = np.cross(b - a, c - a)
        area = 0.5 * np.linalg.norm(normal, axis=1)
        keep = area > max(1e-12, (tol ** 2) * 0.01)
        if not keep.any():
            continue
        normal = normal[keep] / (2.0 * area[keep])[:, None]
        centroid = (a[keep] + b[keep] + c[keep]) / 3.0
        area_kept = area[keep]
        order = np.argsort(-area_kept)[:max_faces]
        entries.append((mesh.name, normal[order], centroid[order], area_kept[order],
                        v.min(axis=0), v.max(axis=0), float(area_kept.sum())))

    findings: list[dict] = []
    for i in range(len(entries)):
        name_i, normal_i, centroid_i, area_i, lo_i, hi_i, total_i = entries[i]
        for j in range(i + 1, len(entries)):
            name_j, normal_j, centroid_j, area_j, lo_j, hi_j, _total_j = entries[j]
            if np.any(lo_i > hi_j + tol) or np.any(lo_j > hi_i + tol):
                continue
            # group both face sets by plane: normal rounded, distance to the origin rounded
            def plane_keys(normals, centroids):
                keys = {}
                for n, c in zip(normals, centroids):
                    key = (round(float(n[0]), 2), round(float(n[1]), 2), round(float(n[2]), 2))
                    keys.setdefault(key, []).append((n, c))
                return keys

            keys_i = plane_keys(normal_i, centroid_i)
            keys_j = plane_keys(normal_j, centroid_j)
            hit = 0
            for key, list_i in keys_i.items():
                if key not in keys_j:
                    continue
                for n_i, c_i in list_i:
                    d_i = float(np.dot(n_i, c_i))
                    for n_j, c_j in keys_j[key]:
                        if abs(float(np.dot(n_j, c_j)) - d_i) > tol * 2.0:
                            continue
                        # same plane: do two triangle centroids fall close enough to overlap?
                        delta = c_j - c_i
                        in_plane = delta - n_i * float(np.dot(n_i, delta))
                        if float(np.linalg.norm(in_plane)) < 0.25 * math.sqrt(max(total_i, 1e-12)):
                            hit += 1
            if hit:
                findings.append({'object': name_i, 'other': name_j, 'issue': 'coplanar',
                                 'detail': f'{hit} face pair(s) lie in the same plane; they will z-fight'})
    return {'findings': findings}


# -- 3. repetition, detail spread, visibility, scale ----------------------------------

def repetition_report(meshes) -> dict:
    """The copy-paste look: many identical parts at even spacing, or a perfectly mirrored
    layout."""
    findings: list[dict] = []
    groups: dict[tuple, list[int]] = {}
    for index, mesh in enumerate(meshes):
        v = np.asarray(mesh.v)
        size = np.round(v.max(axis=0) - v.min(axis=0), 2)
        key = (tuple(float(s) for s in size), int(len(np.asarray(mesh.f))))
        groups.setdefault(key, []).append(index)

    for key, members in groups.items():
        if len(members) < 4:
            continue
        centres = np.array([np.asarray(meshes[i].v).mean(axis=0) for i in members])
        # nearest-neighbour spacing
        d = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        nearest = d.min(axis=1)
        mean = float(nearest.mean())
        if mean > 1e-9 and float(nearest.std()) / mean < 0.10:
            findings.append({'issue': 'clone_row', 'count': len(members),
                             'detail': f'{len(members)} identical parts at even spacing ({mean:.3g}) - '
                                       'vary size, angle or spacing so it does not read as a copy-paste'})

    # Symmetry about x = 0: how much of the point set has a mirror partner?
    pts = np.vstack([np.asarray(m.v) for m in meshes])
    if len(pts) > 12:
        rounded = {tuple(np.round(p, 3)) for p in pts}
        mirrored = sum(1 for p in pts if tuple(np.round([-p[0], p[1], p[2]], 3)) in rounded)
        fraction = mirrored / len(pts)
        if fraction > 0.95 and len(meshes) >= 4:
            findings.append({'issue': 'symmetric', 'fraction': round(fraction, 3),
                             'detail': 'the layout is a perfect mirror image; break it a little or it reads as a template'})
    return {'findings': findings}


def detail_report(meshes) -> dict:
    """Is the detail on one side only? Counts the other parts by the side of the main body
    they sit on."""
    if len(meshes) < 4:
        return {'sides': {}, 'findings': []}
    areas = []
    for mesh in meshes:
        v = np.asarray(mesh.v)
        areas.append(float(np.prod(np.maximum(v.max(axis=0) - v.min(axis=0), 0))))
    main = int(np.argmax(areas))
    v = np.asarray(meshes[main].v)
    centre = (v.min(axis=0) + v.max(axis=0)) / 2.0
    span = np.maximum(v.max(axis=0) - v.min(axis=0), 1e-9)

    # When the biggest piece is a whole landscape (a terrain, a floor) every side of it
    # is "the scene", not a side of an object: the check is about product and character
    # models, not about landscapes.
    everything = np.vstack([np.asarray(m.v) for m in meshes])
    scene_xy = float((everything[:, 0].max() - everything[:, 0].min())
                     * (everything[:, 1].max() - everything[:, 1].min()))
    main_xy = float((v[:, 0].max() - v[:, 0].min()) * (v[:, 1].max() - v[:, 1].min()))
    if scene_xy > 0 and main_xy > 0.6 * scene_xy and len(meshes) > 12:
        return {'sides': {}, 'findings': []}
    # The biggest piece is only "the body" if it also holds most of the volume: in an
    # assembly of several bodies the biggest one is just one of them.
    total_volume = float(sum(areas)) or 1.0
    if areas[main] / total_volume < 0.45:
        return {'sides': {}, 'findings': []}

    sides = {'+x': 0, '-x': 0, '+y': 0, '-y': 0, '+z': 0, '-z': 0}
    for index, mesh in enumerate(meshes):
        if index == main:
            continue
        c = np.asarray(mesh.v).mean(axis=0)
        rel = (c - centre) / span
        axis = int(np.argmax(np.abs(rel)))
        if abs(rel[axis]) < 0.08:
            continue
        sign = '+' if rel[axis] > 0 else '-'
        sides[sign + 'xyz'[axis]] += 1
    findings = []
    values = list(sides.values())
    if max(values) >= 3 and min(values) == 0:
        empty = [k for k, count in sides.items() if count == 0]
        findings.append({'issue': 'one_sided',
                         'detail': f'details only on some sides - nothing at {", ".join(empty)}; '
                                   'add a little detail to the other sides'})
    return {'sides': sides, 'findings': findings}


def visibility_report(meshes, diagonal: float | None = None, min_share: float = 0.006) -> dict:
    """Parts so small that at normal framing they are only a few pixels across."""
    if not meshes:
        return {'findings': []}
    v = np.vstack([np.asarray(m.v) for m in meshes])
    if diagonal is None:
        diagonal = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    if diagonal <= 0:
        return {'findings': []}
    tiny = []
    for mesh in meshes:
        p = np.asarray(mesh.v)
        size = float(np.linalg.norm(p.max(axis=0) - p.min(axis=0)))
        if size < min_share * diagonal:
            tiny.append((mesh.name, round(size / diagonal, 4)))
    findings = []
    if len(tiny) >= 3:
        findings.append({'issue': 'too_small', 'parts': tiny[:10],
                         'detail': f'{len(tiny)} part(s) are under {100 * min_share:.1f}% of the scene - '
                                   'they will be a few pixels and not read at all'})
    return {'findings': findings, 'tiny': tiny}


def scale_report(meshes) -> dict:
    """Compare named parts with the real thing they are named after."""
    findings = []
    for mesh in meshes:
        name = str(mesh.name).lower()
        # Only a part named after the thing itself counts: "door_3" yes,
        # "pine_0_trunk" is a piece of a tree, not a tree.
        base = name.rstrip('0123456789_')
        if base not in SCALE_REFERENCES:
            continue
        v = np.asarray(mesh.v)
        height = float(v[:, 2].max() - v[:, 2].min())
        real = SCALE_REFERENCES[base]
        if height > 0:
            ratio = height / real
            if ratio > 2.0 or ratio < 0.5:
                findings.append({'object': mesh.name, 'issue': 'off_scale',
                                 'detail': f'"{base}" is {height:.2g} units tall, a real one is about {real:g}'})
    return {'findings': findings}


# -- 4. materials ----------------------------------------------------------------------

def material_report(scene) -> dict:
    """Are the materials physically sensible, and are there too many of them?"""
    materials = getattr(scene, 'materials', None) or {}
    findings: list[dict] = []
    if not materials:
        return {'findings': findings, 'count': 0}
    for name, mat in materials.items():
        kind = str(mat.get('kind', '')).lower()
        roughness = float(mat.get('roughness', 0.5))
        metallic = float(mat.get('metallic', 0.0))
        transmission = float(mat.get('transmission', 0.0))
        emission = float(mat.get('emission', 0.0))
        if kind in ('metal', 'brushed_metal', 'chrome', 'gold') and roughness > 0.75:
            findings.append({'material': name, 'issue': 'metal_dull',
                             'detail': f'{kind} with roughness {roughness:.2f}: it will look like painted plastic'})
        if kind == 'wood' and metallic > 0.3:
            findings.append({'material': name, 'issue': 'wood_metallic',
                             'detail': 'wood with metallic set will not read as wood'})
        if kind == 'glass' and transmission < 0.2:
            findings.append({'material': name, 'issue': 'glass_opaque',
                             'detail': 'glass without transmission is an opaque slab'})
        if kind == 'emission' and emission <= 0.0:
            findings.append({'material': name, 'issue': 'emission_dark',
                             'detail': 'an emission material with no emission will not glow'})
    count = len(materials)
    if count > 16:
        findings.append({'issue': 'too_many_materials',
                         'detail': f'{count} materials in one model; each one is a draw call - keep it under about 16'})
    return {'findings': findings, 'count': count}


def texture_scale_report(scene) -> dict:
    """The same kind of material at two very different texture scales reads as two
    different materials."""
    materials = getattr(scene, 'materials', None) or {}
    by_kind: dict[str, list[tuple[str, float]]] = {}
    for name, mat in materials.items():
        scale = mat.get('scale')
        if scale is None:
            continue
        try:
            by_kind.setdefault(str(mat.get('kind', '')), []).append((name, float(scale)))
        except (TypeError, ValueError):
            continue
    findings = []
    for kind, items in by_kind.items():
        if len(items) < 2:
            continue
        values = [s for _n, s in items]
        if min(values) > 0 and max(values) / min(values) > 2.0:
            findings.append({'issue': 'texture_scale', 'kind': kind,
                             'detail': f'{kind} texture scale runs {min(values):g} to {max(values):g}; '
                                       'the same material will read as two different ones'})
    return {'findings': findings}


# -- 5. budget, naming, the polishing loop ---------------------------------------------

def budget_report(meshes, total_limit: int = 250000) -> dict:
    """Triangle budget: how much geometry there is, and whether one part eats it all."""
    triangles = [int(len(np.asarray(m.f))) for m in meshes]
    total = int(sum(triangles))
    finding = []
    if total > total_limit:
        finding.append({'issue': 'heavy', 'detail': f'{total} triangles - over the {total_limit} budget'})
    if len(meshes) > 4 and total > 0:
        top = max(triangles)
        if top / total > 0.75:
            name = meshes[int(np.argmax(triangles))].name
            finding.append({'issue': 'one_object_heavy',
                            'detail': f'{name} is {100 * top / total:.0f}% of all triangles'})
    return {'triangles': total, 'objects': len(meshes), 'findings': finding}


def naming_report(meshes) -> dict:
    """Naming lint: duplicate names, unnamed parts, placeholder names."""
    names = [str(m.name or '') for m in meshes]
    seen: dict[str, int] = {}
    for name in names:
        seen[name] = seen.get(name, 0) + 1
    duplicates = sorted(name for name, count in seen.items() if count > 1)
    empty = [i for i, name in enumerate(names) if not name.strip()]
    generic = [name for name in names if name.strip().lower() in
               ('cube', 'box', 'mesh', 'object', 'part', 'item', 'shape', 'solid', 'body', 'piece')]
    findings = []
    if duplicates:
        findings.append({'issue': 'duplicate_names', 'names': duplicates[:8],
                         'detail': f'{len(duplicates)} name(s) are shared by several parts: {", ".join(duplicates[:5])}'})
    if empty:
        findings.append({'issue': 'unnamed', 'detail': f'{len(empty)} part(s) have no name'})
    if generic:
        findings.append({'issue': 'generic_names', 'names': generic[:8],
                         'detail': f'{len(generic)} part(s) still carry a placeholder name'})
    return {'findings': findings, 'count': len(names)}


def auto_polish(meshes, ground: float = 0.0, rounds: int = 3) -> dict:
    """Build-fix-recheck until the report is clean.

    Each round runs the analysis, then fixes what the engine can fix on its own:
    ``separate`` pulls overlapping parts apart, ``drop_to_ground`` lands floating ones,
    and ``intent.settle`` closes the hairline gaps. It repeats while something changes.
    """
    from .analyze import analyze
    from .scene import Scene as Plain
    from . import repair, intent

    history: list[list[str]] = []
    rounds_used = 0
    for _ in range(max(1, int(rounds))):
        plain = Plain(meshes)
        report = analyze(plain, ground=ground, max_findings=80)
        errors = [i for i in report['issues'] if i.get('severity') == 'error']
        rounds_used += 1
        if not errors:
            break
        codes = {i.get('code') for i in errors}
        ops = []
        if 'penetration' in codes:
            ops.append('separate')
        if 'floating' in codes:
            ops.append('drop_to_ground')
        log: list[str] = []
        if ops:
            log = list(repair.apply_operations(plain, ops, ground=ground, tol=float(report['tolerance'])))
        settled = intent.settle(plain.objects, ground=ground)
        if settled.get('count'):
            log.append(f"settle: closed {settled['count']} seam(s)")
        history.append(log)
        if not log:
            break
    return {'rounds': rounds_used, 'history': history}


# -- the gate ------------------------------------------------------------------------

def gate(scene, image: str | None = None, ground: float = 0.0) -> dict:
    """Run every quality check on a built scene and say what stands out.

    ``scene`` is a kit Scene (as a builder leaves it) or a list of meshes. ``image`` is
    the finished picture, if there is one: without it the pixel checks are skipped.
    """
    from .brief import split_scene

    if isinstance(scene, (list, tuple)):
        meshes = list(scene)
        kit_scene = None
    elif hasattr(scene, 'materials') and hasattr(scene, '_scene'):
        kit_scene = scene
        meshes, _rest = split_scene(scene)
    else:
        kit_scene = None
        meshes = list(getattr(scene, 'objects', scene))

    checks = {
        'stability': stability_report(meshes, ground=ground),
        'coplanar': coplanar_report(meshes),
        'repetition': repetition_report(meshes),
        'detail': detail_report(meshes),
        'visibility': visibility_report(meshes),
        'scale': scale_report(meshes),
        'budget': budget_report(meshes),
        'naming': naming_report(meshes),
        'materials': material_report(kit_scene) if kit_scene is not None else {'findings': []},
        'texture_scale': texture_scale_report(kit_scene) if kit_scene is not None else {'findings': []},
    }
    flags: list[str] = []
    for name, result in checks.items():
        for finding in result.get('findings', []):
            flags.append(finding.get('code') or finding.get('issue') or name)
    picture = pixel_report(image) if image else None
    if picture:
        flags.extend(flag['code'] for flag in picture['flags'])
    return {'checks': checks, 'picture': picture, 'flags': flags}


def gate_text(answer: dict) -> str:
    """The gate as a short report."""
    lines = [f'QUALITY GATE: {len(answer["flags"])} flag(s)']
    if answer.get('picture'):
        lines.append(pixel_text(answer['picture']))
    for name, result in answer['checks'].items():
        findings = result.get('findings', [])
        if not findings:
            continue
        lines.append(f'{name}:')
        for finding in findings:
            who = finding.get('object') or finding.get('material') or ''
            lead = f'{who}: ' if who else ''
            lines.append(f'  [{finding.get("issue", "?")}] {lead}{finding.get("detail", "")}')
    if not answer['flags']:
        lines.append('  no quality flag: the model passes')
    return '\n'.join(lines)
