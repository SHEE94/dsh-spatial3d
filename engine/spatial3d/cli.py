"""Command-line entry the DSH plugin calls: one JSON object on stdout per command.

    python -m spatial3d.cli inspect model.glb
    python -m spatial3d.cli render model.glb --out sheet.png --views front,right,top,persp_front
    python -m spatial3d.cli repair in.obj out.glb --ops weld,fill_holes,drop_to_ground
    python -m spatial3d.cli build script.py out.glb --image sheet.png
    python -m spatial3d.cli aesthetics model.glb
    python -m spatial3d.cli stage model.glb --out-dir work --image sheet.png --style auto
    python -m spatial3d.cli grade beauty_raw.png --out beauty.png --style interior

Failures print ``ERROR: ...`` on stderr and exit with code 2.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import traceback

import numpy as np

from . import io as model_io
from . import topology
from .distances import measure
from .analyze import analyze
from .aesthetics import assess
from .looks import STYLES
from .render import DEFAULT_VIEWS, MODES, VIEWS, render_scene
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


def cmd_fallback(args) -> dict:
    """No Blender: draw a preview with the Python renderer and write a three.js viewer."""
    from . import fallback
    scene = _load(args.path, args.up)
    result = {'text': '', 'image': None, 'viewer': None}
    if args.out:
        got = fallback.render_preview(scene, args.out, views=[args.view], resolution=args.resolution)
        result['image'] = got['image']
    if args.html and os.path.splitext(args.path)[1].lower() == '.glb':
        got = fallback.viewer_html(args.path, args.html, motion=args.motion)
        result['viewer'] = got['html']
        result['motion'] = got['motion']
    result['text'] = fallback.fallback_report(result['image'], result['viewer'], motion=result.get('motion'))
    return result


def cmd_three(args) -> dict:
    """Write a three.js page that builds the model in JavaScript (modelling, not only viewing)."""
    from . import threejs
    scene = _load(args.path, args.up)
    got = threejs.build_html(scene, args.out, title=args.title or os.path.basename(args.path),
                             motion=args.motion)
    return {'text': (f"three.js 建模页：{args.out}（{got['parts']} 个部件，运动 {got['motion']}）；"
                     "几何直接在 JS 里用 BufferGeometry 构造，可改可扩展。"), **got}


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


def cmd_brief(args) -> dict:
    """Turn a plain request into a brief an agent can build from."""
    from .prompting import brief_text, build_brief, starter_script
    found = build_brief(args.request, style=args.style)
    found['script'] = starter_script(found)
    return {'text': brief_text(found), 'style': found['style'], 'subject': found['subject'] or '',
            'palette': [entry['color'] for entry in found['palette']],
            'materials': [f"{m['kind']} {m['color']}" for m in found['materials']],
            'lights': [f"{l['role']} {l['kind']} {l['azimuth']}/{l['elevation']} {l['energy']} {l['color']}"
                       for l in found['lighting']],
            'camera': found['camera'], 'parts': found['parts'], 'notes': found['notes'],
            'checklist': found['checklist'], 'glossary': [f"{g['words']} -> {g['term']}" for g in found['glossary']],
            'suggestions': found['suggestions'], 'script': found['script'],
            'design': found.get('design', {}), 'designText': found.get('designText', '')}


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


def _run_script(path: str) -> tuple[object, str]:
    from . import kit
    with open(path, 'r', encoding='utf-8') as fh:
        source = fh.read()
    namespace = {'k': kit, 'np': np, 'scene': None, '__name__': '__spatial3d_build__'}
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            exec(compile(source, path, 'exec'), namespace)  # noqa: S102 - running the model's own modelling script
    except Exception:  # noqa: BLE001 - the traceback is the result the model needs
        raise CommandError('the build script raised:\n' + traceback.format_exc(limit=8)) from None
    scene = namespace.get('scene')
    if scene is None:
        raise CommandError("the build script must leave the finished model in a variable named 'scene' "
                           "(a k.Scene, a list of meshes, or one mesh)")
    return scene, buffer.getvalue()


def _carry_look(scene, built):
    """Keep the light, camera and material plan of a built scene with the plain scene.

    The taste checks look at these: a scene lit by one lamp, shot dead on or built from a
    single material reads worse than the geometry alone can show.
    """
    scene.lights = list(getattr(built, 'lights', []) or [])
    scene.camera = getattr(built, 'camera', None)
    scene.materials = dict(getattr(built, 'materials', {}) or {})
    scene.style = getattr(built, 'style', None)
    return scene


def cmd_build(args) -> dict:
    from . import kit
    scene_value, script_output = _run_script(args.script)
    try:
        fmt = kit.save(scene_value, args.out)
    except (model_io.LoadError, ValueError) as error:
        raise CommandError(f'could not save the scene: {error}') from None
    scene = _load(args.out)
    _carry_look(scene, scene_value)
    report = analyze(scene, path=args.out, ground=_ground(args.ground), tolerance=args.tolerance)
    look = assess(scene, report['tolerance'], report['ground'])
    text = report['text'] + '\n' + '\n'.join(look['text'])
    result = {'text': text, 'scriptOutput': script_output[-8000:], 'format': fmt,
              'aestheticFlags': [f['code'] for f in look['flags']], **_counts(report['summary'])}
    if args.image:
        views = args.views or ['front', 'right', 'top', 'persp_front']
        unknown = [v for v in views if v not in VIEWS]
        if unknown:
            raise CommandError(f'unknown view(s) {", ".join(unknown)}; choose from {", ".join(VIEWS)}')
        sheet, titles, _ = render_scene(scene, views=views, mode=args.mode, resolution=args.resolution,
                                        ground=report['ground'], issues=report['issues'])
        sheet.save(args.image, format='PNG')
        result['views'] = titles
    return result


def _overrides(values) -> list[dict]:
    parsed = []
    for raw in values or []:
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as error:
            raise CommandError(f'--override is not valid JSON: {error}') from None
        if not isinstance(item, dict):
            raise CommandError('--override must be a JSON object')
        parsed.append(item)
    return parsed


def cmd_stage(args) -> dict:
    """Inspect a model (or the scene a build script leaves), draw the view sheet and write the brief for Blender."""
    from .brief import build_brief, split_scene, summary_lines
    os.makedirs(args.out_dir, exist_ok=True)
    script_output = ''
    label = args.path
    if args.script:
        from . import kit
        value, script_output = _run_script(args.script)
        meshes, _extras = split_scene(value)
        scene = _carry_look(_Scene(meshes), value)
        if args.out:
            try:
                kit.save(value, args.out)
                _load(args.out)
            except (model_io.LoadError, ValueError) as error:
                raise CommandError(f'could not save the scene: {error}') from None
            label = args.out
    else:
        scene = _load(args.path, args.up)
        value = scene
    import_path, features = None, None
    if not args.script and os.path.splitext(args.path)[1].lower() in ('.glb', '.gltf'):
        try:
            features = model_io.gltf_features(args.path)
        except model_io.LoadError as error:
            raise CommandError(str(error)) from None
        # Skeletons, animation and images survive only when Blender reads the file itself.
        if features['skins'] or features['animations'] or features['images']:
            import_path = args.path
    report = analyze(scene, path=label, ground=_ground(args.ground), tolerance=args.tolerance)
    look = assess(scene, report['tolerance'], report['ground'])
    result = {'scriptOutput': script_output[-8000:], 'aestheticFlags': [f['code'] for f in look['flags']],
              **_counts(report['summary'])}
    if args.image:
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
        sheet.save(args.image, format='PNG')
        result['views'] = titles
    frames = [int(x) for x in args.frames.split(',')] if args.frames else None
    try:
        staged = build_brief(value, args.out_dir, style=args.style, whitebox=args.whitebox, overrides=_overrides(args.override),
                             width=args.width, height=args.height, samples=args.samples, frames=frames,
                             export_glb=args.export_glb, export_blend=args.export_blend,
                             import_path=import_path, features=features)
    except ValueError as error:
        raise CommandError(str(error)) from None
    brief = staged['brief']
    result.update({'text': report['text'] + '\n' + '\n'.join(look['text']) + '\n' + '\n'.join(summary_lines(staged)),
                   'briefPath': staged['path'], 'style': brief['style']['name'], 'styleLabel': brief['style']['label'],
                   'whitebox': brief['whitebox'], 'frames': brief['render']['frames'],
                   'objects': len(brief['objects']), 'animated': bool(brief['animations'])})
    return result


def cmd_grade(args) -> dict:
    """Finish one rendered frame, or lay several graded frames out as one strip."""
    from .grade import contact_sheet, grade as grade_frame
    preset = STYLES.get(args.style, STYLES['studio'])['render']
    params = {key: (preset[key] if getattr(args, key) is None else getattr(args, key))
              for key in ('bloom', 'vignette', 'grain', 'saturation')}
    try:
        if args.frames:
            paths = [p for p in args.frames.split(',') if p]
            labels = [x for x in (args.labels or '').split(',') if x] or None
            graded = []
            for i, path in enumerate(paths):
                target = f'{os.path.splitext(args.out)[0]}-frame{i:02d}.png'
                grade_frame(path, target, seed=i, **params)
                graded.append(target)
            stats = contact_sheet(graded, args.out, labels=labels)
            for path in graded:
                os.remove(path)
            text = f'Graded {len(paths)} frame(s) and laid them out as {stats["columns"]}x{stats["rows"]} in {args.out}.'
        else:
            stats = grade_frame(args.raw, args.out, **params)
            text = (f'Graded {args.raw} into {args.out} ({stats["width"]}x{stats["height"]} px); '
                    f'mean luminance {stats["meanLuminanceBefore"]:.3f} -> {stats["meanLuminanceAfter"]:.3f}.')
    except (OSError, ValueError) as error:
        raise CommandError(str(error)) from None
    return {'text': text, 'path': args.out, **stats}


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

    p = sub.add_parser('fallback', help='no Blender: Python preview picture and a three.js viewer page')
    common(p)
    p.add_argument('--out', default=None, help='where to save the Python preview PNG')
    p.add_argument('--html', default=None, help='where to save the three.js viewer page (GLB only)')
    p.add_argument('--view', default='persp_front')
    p.add_argument('--motion', default='turntable',
                   choices=['turntable', 'orbit', 'explode', 'bob', 'none'],
                   help='animation of the three.js page')
    p.add_argument('--resolution', type=int, default=1024)
    p.set_defaults(func=cmd_fallback)

    p = sub.add_parser('three', help='write a three.js page that builds the model in JavaScript from its vertices')
    common(p)
    p.add_argument('--out', required=True, help='where to save the three.js modelling page')
    p.add_argument('--title', default=None)
    p.add_argument('--motion', default='turntable', choices=['turntable', 'orbit', 'explode', 'bob', 'none'])
    p.set_defaults(func=cmd_three)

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

    p = sub.add_parser('build')
    p.add_argument('script')
    p.add_argument('out')
    p.add_argument('--image', default=None)
    p.add_argument('--views', nargs='*', default=None)
    p.add_argument('--mode', default='shaded', choices=list(MODES))
    p.add_argument('--resolution', type=int, default=448)
    p.add_argument('--tolerance', type=float, default=None)
    p.add_argument('--ground', default='auto')
    p.set_defaults(func=cmd_build)

    p = sub.add_parser('brief', help='turn a plain request into a modelling brief')
    p.add_argument('request', help='what the user asked for, in their own words')
    p.add_argument('--style', default=None, help='force a style instead of choosing one')
    p.set_defaults(func=cmd_brief)

    p = sub.add_parser('stage')
    p.add_argument('path', nargs='?', default=None, help='model file; omit with --script')
    p.add_argument('--script', default=None, help='build script to run instead of reading a model file')
    p.add_argument('--out', default=None, help='with --script: also save the plain model here')
    p.add_argument('--out-dir', required=True, help='directory for brief.json, geometry.npz and textures')
    p.add_argument('--image', default=None, help='where to save the sheet of diagnostic views')
    p.add_argument('--views', nargs='*', default=None)
    p.add_argument('--mode', default='shaded', choices=list(MODES))
    p.add_argument('--resolution', type=int, default=448)
    p.add_argument('--focus', default=None)
    p.add_argument('--mark-issues', action='store_true')
    p.add_argument('--up', default='auto', choices=['auto', 'y', 'z'])
    p.add_argument('--ground', default='auto')
    p.add_argument('--tolerance', type=float, default=None)
    p.add_argument('--style', default='auto')
    p.add_argument('--whitebox', action='store_true')
    p.add_argument('--override', action='append', default=None, help='material override as JSON; repeatable')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--samples', type=int, default=None)
    p.add_argument('--frames', default=None, help='comma-separated frame numbers to render')
    p.add_argument('--export-glb', default=None)
    p.add_argument('--export-blend', default=None)
    p.set_defaults(func=cmd_stage)

    p = sub.add_parser('grade')
    p.add_argument('raw', nargs='?', default=None, help='rendered frame; omit with --frames')
    p.add_argument('--out', required=True)
    p.add_argument('--style', default='studio')
    p.add_argument('--frames', default=None, help='comma-separated frames to grade and lay out as one strip')
    p.add_argument('--labels', default=None, help='comma-separated label per frame')
    for key in ('bloom', 'vignette', 'grain', 'saturation'):
        p.add_argument(f'--{key}', type=float, default=None)
    p.set_defaults(func=cmd_grade)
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
