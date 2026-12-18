"""Command-line entry the DSH plugin calls: one JSON object on stdout per command.

This is the spatial-perception half of the plugin: it looks at a model and measures it,
and it repairs what the measurements find. It never builds a model.

    python -m spatial3d.cli inspect model.glb
    python -m spatial3d.cli distances model.glb
    python -m spatial3d.cli aesthetics model.glb
    python -m spatial3d.cli quality model.glb
    python -m spatial3d.cli render model.glb --out sheet.png --views front right top persp_front
    python -m spatial3d.cli repair in.obj out.glb --ops weld,fill_holes,drop_to_ground

Failures print ``ERROR: ...`` on stderr and exit with code 2.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import io as model_io
from . import topology
from .distances import measure
from .analyze import analyze
from .aesthetics import assess
from .render import MODES, VIEWS, render_scene
from .repair import OPERATIONS, apply_operations
from .scene import Scene as _Scene, rgb


class CommandError(Exception):
    """A failure whose message is meant for the model."""


def _white_scene(scene):
    """A copy of the scene with every object painted plain clay, for the views that go with a white model."""
    white = _Scene([o.copy() for o in scene.objects])
    clay = rgb('#e9e6e1')
    for o in white.objects:
        o.color = clay
        o.face_colors = None
        o.vertex_colors = None
    return white


def _ground(value):
    if value in (None, 'auto'):
        return 'auto'
    if value == 'lowest':
        return 'lowest'
    try:
        return float(value)
    except (TypeError, ValueError):
        raise CommandError(f'ground must be "auto", "lowest" or a number, got {value!r}') from None


def _load(path: str, up: str = 'auto'):
    try:
        return model_io.load(path, up=up)
    except model_io.LoadError as error:
        raise CommandError(str(error)) from None


def _counts(summary: dict) -> dict:
    return {'errors': int(summary['error']), 'warnings': int(summary['warning']), 'info': int(summary['info'])}


def cmd_inspect(args) -> dict:
    scene = _load(args.path, args.up)
    report = analyze(scene, path=args.path, ground=_ground(args.ground), grid=args.grid, tolerance=args.tolerance,
                     objects=args.objects or None, max_findings=args.max_findings, gap=args.gap)
    result = {'text': report['text'], **_counts(report['summary']), 'ground': report['ground'],
              'tolerance': report['tolerance']}
    if args.aesthetics:
        look = assess(scene, report['tolerance'], report['ground'])
        result['text'] += '\n' + '\n'.join(look['text'])
        result['aestheticFlags'] = [f['code'] for f in look['flags']]
    return result


def cmd_aesthetics(args) -> dict:
    scene = _load(args.path, args.up)
    report = analyze(scene, path=args.path, ground=_ground(args.ground), tolerance=args.tolerance, deep=False)
    look = assess(scene, report['tolerance'], report['ground'])
    return {'text': '\n'.join(look['text']), 'flags': [f['code'] for f in look['flags']]}


def cmd_quality(args) -> dict:
    """The quality gate: stability, repetition, materials, naming, budget and the picture."""
    from . import quality
    scene = _load(args.path, args.up)
    answer = quality.gate(scene, image=getattr(args, 'image', None))
    return {'text': quality.gate_text(answer), 'flags': answer['flags']}


def _part_topos(scene, tol):
    """The topology of every object, in the form relations and distances expect."""
    topos = []
    for o in scene.objects:
        if len(o.f) == 0:
            topos.append(topology.analyze(o.v, o.f, tol, deep=False))
            continue
        weld_id, first = topology.exact_weld(o.v)
        topos.append(topology.analyze(o.v[first], weld_id[o.f], tol, deep=False))
    return topos


def cmd_distances(args) -> dict:
    scene = _load(args.path, args.up)
    report = analyze(scene, path=args.path, ground=_ground(args.ground), tolerance=args.tolerance, deep=False)
    tol = float(report['tolerance'])
    if args.within is not None and args.within <= 0:
        raise CommandError('--within must be a positive distance')
    found = measure(scene, _part_topos(scene, tol), tol, within=args.within, ground=report['ground'],
                    objects=args.objects or None)
    return {'text': found['text'], 'tolerance': found['tolerance'], 'within': found['within'], **_dist_counts(found['summary'])}


def _dist_counts(summary: dict) -> dict:
    return {'touching': int(summary['touching']), 'gaps': int(summary['gaps']),
            'overlaps': int(summary['overlaps']), 'collisions': int(summary.get('collisions', summary['overlaps'])),
            'parts': int(summary['parts'])}


def cmd_render(args) -> dict:
    scene = _load(args.path, args.up)
    report = analyze(scene, path=args.path, ground=_ground(args.ground), tolerance=args.tolerance)
    views = args.views or ['front', 'right', 'top', 'persp_front']
    unknown = [v for v in views if v not in VIEWS]
    if unknown:
        raise CommandError(f'unknown view(s) {", ".join(unknown)}; choose from {", ".join(VIEWS)}')
    try:
        sheet, titles, _ = render_scene(_white_scene(scene) if args.whitebox else scene, views=views, mode=args.mode,
                                        resolution=args.resolution,
                                        ground=report['ground'], issues=report['issues'] if args.mark_issues else None,
                                        focus=args.focus)
    except ValueError as error:
        raise CommandError(str(error)) from None
    sheet.save(args.out, format='PNG')
    text = (f'Rendered {len(views)} view(s) of {args.path} in {args.mode} mode: {sheet.size[0]}x{sheet.size[1]} px. '
            f'Views: {", ".join(titles)}. Object numbers match the inspection report; '
            f'{"issue markers are drawn" if args.mark_issues else "no issue markers"}.')
    return {'text': text, 'views': titles, 'width': sheet.size[0], 'height': sheet.size[1],
            'errors': int(report['summary']['error']), 'warnings': int(report['summary']['warning'])}


def cmd_repair(args) -> dict:
    ops = [op.strip() for op in (args.ops or '').split(',') if op.strip()]
    if not ops:
        raise CommandError(f'give at least one operation; choose from {", ".join(OPERATIONS)}')
    unknown = [op for op in ops if op not in OPERATIONS]
    if unknown:
        raise CommandError(f'unknown operation(s) {", ".join(unknown)}; choose from {", ".join(OPERATIONS)}')
    scene = _load(args.path, args.up)
    ground = _ground(args.ground)
    before = analyze(scene, path=args.path, ground=ground, tolerance=args.tolerance, deep=False)
    tol = args.tolerance if args.tolerance is not None else before['tolerance']
    ground_z = before['ground']
    rotate = None
    if args.rotate_axis is not None:
        rotate = {'axis': args.rotate_axis, 'degrees': args.rotate_degrees if args.rotate_degrees is not None else 0.0}
    try:
        log = apply_operations(scene, ops, ground=ground_z, tol=tol, eps=args.eps, grid=args.grid,
                               names=args.objects or None, axis=args.axis, mode=args.mode,
                               translate=args.translate, rotate=rotate, scale=args.scale,
                               max_perimeter=args.max_perimeter, target=args.target)
    except ValueError as error:
        raise CommandError(str(error)) from None
    try:
        fmt = model_io.save(scene, args.out)
    except model_io.LoadError as error:
        raise CommandError(str(error)) from None
    after = analyze(scene, path=args.out, ground=ground, tolerance=tol)
    text = (f'Before: {before["summary"]["error"]} error(s), {before["summary"]["warning"]} warning(s).\n'
            + '\n'.join(log)
            + f'\nAfter: {after["summary"]["error"]} error(s), {after["summary"]["warning"]} warning(s).\n'
            + after['text'])
    return {'text': text, 'log': log, 'format': fmt, **_counts(after['summary'])}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='spatial3d')
    sub = parser.add_subparsers(dest='command', required=True)

    def common(p, ground=True):
        p.add_argument('path')
        p.add_argument('--up', default='auto', choices=['auto', 'y', 'z'], help='up axis of the file')
        p.add_argument('--tolerance', type=float, default=None)
        if ground:
            p.add_argument('--ground', default='auto')

    p = sub.add_parser('inspect')
    common(p)
    p.add_argument('--grid', type=float, default=None)
    p.add_argument('--objects', nargs='*', default=None)
    p.add_argument('--max-findings', type=int, default=30)
    p.add_argument('--gap', default=None,
                   help="report a gap between parts no bigger than this distance; default auto (1%% of the diagonal), "
                        "0 turns it off")
    p.add_argument('--aesthetics', action='store_true')
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser('aesthetics')
    common(p)
    p.set_defaults(func=cmd_aesthetics)

    p = sub.add_parser('quality', help='the quality gate: stability, repetition, materials, naming, budget, picture')
    common(p)
    p.add_argument('--image', default=None, help='path of a rendered picture to measure as well')
    p.set_defaults(func=cmd_quality)

    p = sub.add_parser('render')
    common(p)
    p.add_argument('--out', required=True)
    p.add_argument('--views', nargs='*', default=None)
    p.add_argument('--mode', default='shaded', choices=list(MODES))
    p.add_argument('--resolution', type=int, default=448)
    p.add_argument('--focus', default=None)
    p.add_argument('--mark-issues', action='store_true')
    p.add_argument('--whitebox', action='store_true', help='paint every object plain clay in the sheet')
    p.set_defaults(func=cmd_render)

    p = sub.add_parser('repair')
    common(p)
    p.add_argument('out')
    p.add_argument('--ops', required=True)
    p.add_argument('--objects', nargs='*', default=None)
    p.add_argument('--eps', type=float, default=None)
    p.add_argument('--grid', type=float, default=None)
    p.add_argument('--axis', default='z', choices=['x', 'y', 'z'])
    p.add_argument('--mode', default=None)
    p.add_argument('--translate', type=float, nargs=3, default=None)
    p.add_argument('--rotate-axis', default=None)
    p.add_argument('--rotate-degrees', type=float, default=None)
    p.add_argument('--scale', type=float, nargs=3, default=None)
    p.add_argument('--max-perimeter', type=float, default=None)
    p.add_argument('--target', default=None, help='snap: the object to snap to')
    p.set_defaults(func=cmd_repair)

    p = sub.add_parser('distances')
    common(p)
    p.add_argument('--within', type=float, default=None, help='list gaps up to this distance; default 5%% of the model diagonal')
    p.add_argument('--objects', nargs='*', default=None)
    p.set_defaults(func=cmd_distances)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = args.func(args)
    except CommandError as error:
        sys.stderr.write(f'ERROR: {error}\n')
        return 2
    except Exception as error:  # noqa: BLE001 - keep the plugin's contract: a message, not a traceback
        sys.stderr.write(f'ERROR: {type(error).__name__}: {error}\n')
        return 2
    sys.stdout.write(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
