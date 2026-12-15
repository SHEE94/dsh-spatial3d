"""Scene inspection: runs every spatial check and renders the report.

The report is one dictionary with a ``text`` field (the lines the model reads)
and structured fields for programmatic use.
"""
from __future__ import annotations

import numpy as np

from . import topology
from .relations import alignment, build_parts, placement, vec

DEFAULT_REL_TOLERANCE = 1e-3
SEVERITY_RANK = {'error': 0, 'warning': 1, 'info': 2}
SEVERITY_PLURAL = {'error': 'errors', 'warning': 'warnings', 'info': 'info'}


def _num(x: float, digits: int = 4) -> str:
    return f'{float(x):.{digits}g}'


def _xyz(a, digits: int = 3) -> str:
    return '(' + ', '.join(_num(x, digits) for x in np.asarray(a).reshape(-1)) + ')'


def analyze(scene, path: str = '', ground='auto', grid=None, tolerance=None, objects=None,
            max_findings: int = 30, deep: bool = True, gap=None) -> dict:
    """Inspect a scene and return the full report.

    ``ground`` is 'auto' (z = 0), 'lowest' (the lowest point of the scene) or a
    number. ``tolerance`` is the length below which two positions count as the
    same place; the default is one thousandth of the scene diagonal. ``gap`` is
    the distance up to which two parts that do not touch are reported as a gap:
    None means auto (one hundredth of the diagonal, never under 25 tolerances),
    0 turns the check off, a number sets it.
    """
    lo, hi = scene.bbox()
    diagonal = float(np.linalg.norm(hi - lo))
    tol = float(tolerance) if tolerance is not None else max(diagonal * DEFAULT_REL_TOLERANCE, 1e-9)
    if isinstance(ground, str):
        ground_z = float(lo[2]) if ground == 'lowest' else 0.0
        ground_assumed = ground != 'lowest'
    else:
        ground_z = float(ground)
        ground_assumed = False

    topos: list[dict] = []
    unwelded: list[int] = []
    welded_positions: list = []
    for o in scene.objects:
        weld_id, first = topology.exact_weld(o.v)
        welded_positions.append(o.v[first])
        topos.append(topology.analyze(o.v[first], weld_id[o.f], tol, deep=deep))
        unwelded.append(int(len(o.v) - len(first)))

    parts = build_parts(scene, topos)
    placements, placement_issues = placement(scene, topos, tol, ground_z)
    alignments, alignment_issues = alignment(scene, parts, tol, grid, max_findings)

    issues: list[dict] = list(placement_issues) + list(alignment_issues)
    gap_limit = None
    gap_value = gap
    if isinstance(gap_value, str):
        text = gap_value.strip().lower()
        if text in ('off', 'none', ''):
            gap_value = 0.0
        elif text == 'auto':
            gap_value = None
        else:
            try:
                gap_value = float(text) if text not in ('', 'none') else 0.0
            except ValueError:
                raise ValueError(f"gap must be a distance, 'auto' or 'off', got {gap!r}") from None
    if gap_value is None:
        # How close two parts have to be before the report calls it a gap that was left
        # unfinished: a quarter of a percent of the model size at least, up to a percent of the
        # diagonal. `gap_issues` then keeps only the gaps that are small next to the parts.
        gap_limit = max(25.0 * tol, 0.01 * diagonal) if diagonal > 0 else None
    else:
        gap_limit = float(gap_value) if float(gap_value) > 0 else None
    if gap_limit:
        from .distances import gap_issues
        extra = gap_issues(scene, topos, tol, gap_limit, ground=ground_z, max_findings=max_findings)
        for item in extra:
            item.setdefault('objects', [str(item['object']).split('#', 1)[0], str(item['other']).split('#', 1)[0]])
        issues.extend(extra)
    entries: list[dict] = []
    for i, (o, topo) in enumerate(zip(scene.objects, topos)):
        olo, ohi = o.bbox()
        closed = bool(topo['closed'])
        entry = {
            'index': i, 'name': o.name, 'triangles': int(len(o.f)), 'vertices': int(len(o.v)),
            'parts': int(topo['islands']), 'min': vec(olo), 'max': vec(ohi), 'size': vec(ohi - olo),
            'center': vec(0.5 * (olo + ohi)), 'area': round(o.area(), 6),
            'volume': round(abs(o.signed_volume()), 6) if closed else None,
            'closed': closed,
            'color': None if o.color is None else vec(o.color, 3),
            'material': o.material,
            'placement': placements[i], 'alignment': alignments[i],
            'topology': {
                'openEdges': int(len(topo['boundary_edges'])),
                'holes': int(sum(1 for h in topo['holes'] if h['closed'])),
                'nonManifoldEdges': int(len(topo['nonmanifold_edges'])),
                'flippedEdges': int(topo['flipped_edges']),
                'degenerateFaces': int(topo['degenerate_faces']),
                'duplicateFaces': int(topo['duplicate_faces']),
                'looseVertices': int(topo['loose_vertices']),
                'unweldedVertices': unwelded[i],
                'crackPairs': int(topo['cracks'][0]['pairs']) if topo['cracks'] else 0,
                'tJunctions': int(len(topo['t_junctions'])),
                'euler': int(topo['euler']),
            },
        }
        entries.append(entry)
        issues.extend(_topology_issues(o, i, topo, welded_positions[i], unwelded[i], scene.source_format, tol, max_findings))

    selected = None if objects is None else set(objects)
    if selected is not None:
        issues = [it for it in issues if it.get('object') in selected or it.get('other') in selected
                  or any(name in selected for name in it.get('objects', []))]
        shown = [e for e in entries if e['name'] in selected]
        missing = sorted(selected - {e['name'] for e in entries})
    else:
        shown = entries
        missing = []

    issues.sort(key=lambda it: (SEVERITY_RANK[it['severity']], -float(it.get('magnitude', 0.0))))
    total = {k: sum(1 for it in issues if it['severity'] == k) for k in SEVERITY_RANK}
    truncated = max(0, len(issues) - max_findings)
    issues = issues[:max_findings]

    counts = scene.counts()
    notes: list[str] = list(scene.warnings)
    if ground_assumed and lo[2] > tol and not any(p['state'] == 'grounded' for p in placements):
        notes.append('No object touches z=0. If this asset is centred on the origin instead of standing on '
                     'the ground, inspect it again with ground="lowest".')
    if scene.source_format in ('stl', 'ply', 'off'):
        notes.append(f'{scene.source_format.upper()} stores no unit; sizes are in file units.')
    if missing:
        notes.append(f'No object named: {", ".join(missing)}.')

    report = {
        'file': path, 'format': scene.source_format, 'upAxis': scene.up,
        'ground': round(ground_z, 6), 'groundAssumed': ground_assumed,
        'tolerance': tol, 'unit': scene.unit,
        'extent': {'min': vec(lo), 'max': vec(hi), 'size': vec(hi - lo), 'diagonal': round(diagonal, 6)},
        'counts': {**counts, 'parts': len(parts)},
        'objects': shown,
        'issues': issues,
        'summary': {**total, 'shown': len(issues), 'omitted': truncated},
        'notes': notes,
    }
    report['text'] = render_text(report)
    return report


def _topology_issues(o, index: int, topo: dict, vw, unwelded: int, fmt: str, tol: float, max_items: int) -> list[dict]:
    issues: list[dict] = []
    name = o.name

    def add(severity: str, code: str, message: str, location=None, magnitude: float = 0.0) -> None:
        item = {'severity': severity, 'code': code, 'object': name, 'index': index, 'message': message}
        if location is not None:
            item['location'] = vec(location)
        if magnitude:
            item['magnitude'] = float(magnitude)
        issues.append(item)

    holes = topo['holes']
    closed_holes = [h for h in holes if h['closed']]
    chains = [h for h in holes if not h['closed']]
    open_edges = int(len(topo['boundary_edges']))
    if closed_holes:
        biggest = closed_holes[0]
        add('error', 'hole',
            f'{name} has {len(closed_holes)} open hole(s) (missing faces); largest perimeter {_num(biggest["perimeter"])}, '
            f'{biggest["vertices"]} vertices, centre {_xyz(biggest["center"])}, size {_xyz(biggest["size"])}',
            biggest['center'], biggest['perimeter'])
        for h in closed_holes[1:max_items]:
            add('error', 'hole',
                f'{name}: hole with perimeter {_num(h["perimeter"])}, centre {_xyz(h["center"])}',
                h['center'], h['perimeter'])
    if chains:
        add('error', 'open_boundary',
            f'{name} has {len(chains)} open edge chain(s) that do not close into a loop '
            f'({open_edges} open edges in total)',
            chains[0]['center'], chains[0]['perimeter'])
    if open_edges and not holes:
        add('error', 'open_boundary', f'{name} has {open_edges} open edges (boundary not traced)', None, float(open_edges))
    if len(topo['nonmanifold_edges']):
        edge = topo['nonmanifold_edges'][0]
        mid = 0.5 * (vw[edge[0]] + vw[edge[1]])
        add('error', 'non_manifold',
            f'{name} has {len(topo["nonmanifold_edges"])} non-manifold edge(s) shared by more than two faces '
            f'(e.g. at {_xyz(mid)})',
            mid, float(len(topo['nonmanifold_edges'])))
    if topo['cracks']:
        crack = topo['cracks'][0]
        add('warning', 'crack',
            f'{name} has {crack["pairs"]} hairline crack edge pair(s) (gap up to {_num(crack["max_gap"])}, '
            f'total length {_num(crack["total_length"])}); weld nearby vertices',
            crack['examples'][0]['location'] if crack['examples'] else None, crack['total_length'])
    if topo['t_junctions']:
        tj = topo['t_junctions'][0]
        add('warning', 't_junction',
            f'{name} has {len(topo["t_junctions"])} T-junction(s): a vertex lies on an edge without being part of it '
            f'(e.g. {_xyz(tj["location"])}), which leaves a hairline gap',
            tj['location'], float(len(topo['t_junctions'])))
    if topo['flipped_edges']:
        edge = topo['flipped_edge_ids'][0]
        mid = 0.5 * (vw[edge[0]] + vw[edge[1]])
        add('warning', 'flipped_normals',
            f'{name} has {topo["flipped_edges"]} edge(s) whose two faces disagree on winding (inconsistent normals)',
            mid, float(topo['flipped_edges']))
    if topo['degenerate_faces']:
        face = topo['degenerate_face_ids'][0]
        add('warning', 'degenerate_face',
            f'{name} has {topo["degenerate_faces"]} zero-area or collapsed face(s)',
            o.v[o.f[face]].mean(axis=0), float(topo['degenerate_faces']))
    if topo['duplicate_faces']:
        add('warning', 'duplicate_face', f'{name} has {topo["duplicate_faces"]} duplicate face(s)',
            None, float(topo['duplicate_faces']))
    if unwelded and fmt != 'stl':
        add('info', 'unwelded_seam',
            f'{name} repeats {unwelded} vertex position(s) as separate vertices; topology was analysed after welding them',
            None, float(unwelded))
    if topo['loose_vertices']:
        add('info', 'loose_vertex', f'{name} has {topo["loose_vertices"]} vertex(ices) no face uses',
            None, float(topo['loose_vertices']))
    return issues


def render_text(report: dict) -> str:
    """Render the report as compact lines."""
    counts = report['counts']
    ext = report['extent']
    lines = [
        f'FILE {report["file"]} [{report["format"]}, up axis {report["upAxis"].upper()} shown as Z]  '
        f'objects {counts["objects"]}, parts {counts["parts"]}, triangles {counts["triangles"]}, vertices {counts["vertices"]}',
        f'SCENE size {_xyz(ext["size"])}, min {_xyz(ext["min"])}, max {_xyz(ext["max"])}; '
        f'ground z={_num(report["ground"])}{" (assumed)" if report["groundAssumed"] else ""}; '
        f'tolerance {_num(report["tolerance"])}',
    ]
    if report['objects']:
        lines.append('OBJECTS')
        for e in report['objects']:
            lines.append(' ' + _object_line(e))
    else:
        lines.append('OBJECTS none matched')
    summary = report['summary']
    if report['issues']:
        head = ', '.join(f'{summary[k]} {SEVERITY_PLURAL[k]}' for k in SEVERITY_RANK if summary[k])
        lines.append(f'ISSUES {head}' + (f' (showing {summary["shown"]}, {summary["omitted"]} more omitted)' if summary['omitted'] else ''))
        for it in report['issues']:
            lines.append(f' [{it["severity"]}] {it["code"]}: {it["message"]}')
    else:
        lines.append('ISSUES none')
    for note in report['notes']:
        lines.append(f'NOTE {note}')
    return '\n'.join(lines)


def _object_line(e: dict) -> str:
    place = e['placement']
    topo = e['topology']
    bits = [f'[{e["index"]}] {e["name"]}: {e["triangles"]} tris, {e["parts"]} part(s), size {_xyz(e["size"])}, '
            f'centre {_xyz(e["center"])}']
    if place['state'] == 'grounded':
        bits.append('on ground')
    elif place['state'] == 'sunk':
        bits.append(f'SUNK {-place["gap"]:.4g} below ground')
    elif place['restingOn']:
        bits.append('rests on ' + ', '.join(r['object'] for r in place['restingOn']))
    elif place.get('touching'):
        bits.append('attached to ' + ', '.join(sorted({t['object'] for t in place['touching']})))
    elif place['penetrating']:
        bits.append('attached to ' + ', '.join(p['object'] for p in place['penetrating']))
    elif place.get('floatsWith'):
        bits.append(f'floats with {place["floatsWith"]}')
    elif place.get('heldBy'):
        bits.append(f'held by {place["heldBy"]}')
    else:
        bits.append(f'FLOATS {place["gap"]:.4g} above ground')
    if place['penetrating']:
        bits.append('penetrates ' + ', '.join(f'{p["object"]} ({100 * p["fraction"]:.0f}%)' for p in place['penetrating']))
    defects = []
    if topo['holes']:
        defects.append(f'{topo["holes"]} hole(s)')
    if topo['nonManifoldEdges']:
        defects.append(f'{topo["nonManifoldEdges"]} non-manifold edge(s)')
    if topo['flippedEdges']:
        defects.append(f'{topo["flippedEdges"]} flipped edge(s)')
    if topo['crackPairs']:
        defects.append(f'{topo["crackPairs"]} crack pair(s)')
    if topo['tJunctions']:
        defects.append(f'{topo["tJunctions"]} T-junction(s)')
    if topo['degenerateFaces']:
        defects.append(f'{topo["degenerateFaces"]} degenerate face(s)')
    if topo['duplicateFaces']:
        defects.append(f'{topo["duplicateFaces"]} duplicate face(s)')
    bits.append('closed' if e['closed'] and not defects else ('defects: ' + ', '.join(defects) if defects else 'open'))
    grid = e['alignment'].get('grid')
    if grid and grid['offGrid']:
        unit = 'vertex(ices)' if grid.get('basis') == 'vertices' else 'extent value(s)'
        bits.append(f'{grid["offGrid"]} {unit} off the {_num(grid["step"])} grid')
    if e['volume'] is not None:
        bits.append(f'volume {_num(e["volume"])}')
    return '; '.join(bits)
