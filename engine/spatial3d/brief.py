"""Scene description ("brief") for the Blender finish stage.

The host engine decides everything that does not need Blender: which material each object gets,
which textures to generate, which style fits the scene, where lights and camera go, and how
skeletons and animation are laid out. Blender then builds exactly what the brief says. Geometry
travels in a compressed ``.npz`` next to the brief, because Blender's Python has numpy.
"""
from __future__ import annotations

import copy
import json
import os
import re
import zlib

import numpy as np

from . import __version__, textures
from .looks import STYLES, WHITEBOX_STYLE, choose_style
from .materials import guess, hex_color, matches, normalize, rgb
from .rigging import auto_weights, fixed_weights
from .scene import Mesh, Scene as _Scene, srgb_to_linear

BRIEF_VERSION = 1
# Materials whose pattern has a direction; the texture is turned so it follows the object's long side.
ANISOTROPIC = ('wood', 'brushed_metal', 'fabric')
ENVIRONMENTS = {
    'studio': {'kind': 'studio', 'color': '#dfe4ea', 'strength': 0.45},
    'interior': {'kind': 'interior', 'color': '#f1e2cf', 'strength': 0.35},
    'night': {'kind': 'night', 'color': '#101a30', 'strength': 0.18},
    'sky': {'kind': 'sky', 'sun_elevation': 35, 'sun_rotation': -50, 'strength': 0.25},
}
GROUND_WORDS = ('ground', 'terrain', 'floor', 'paving', 'pavement', 'grass', 'lawn', 'plane', 'base', 'platform',
                'slab', 'road', 'sand', 'soil', 'field', '地', '地面', '地形', '草坪', '铺地', '地板', '底座', '平台')


def _no_extras() -> dict:
    return {'materials': {}, 'lights': [], 'camera': None, 'environment': None, 'style': None,
            'rigs': [], 'bindings': [], 'tracks': [], 'frame_range': None}


def split_scene(value) -> tuple[list[Mesh], dict]:
    """Meshes and the staging extras of a kit Scene, a plain Scene, a list of meshes or one mesh."""
    from . import kit
    if isinstance(value, kit.Scene):
        extras = {'materials': value.materials, 'lights': value.lights, 'camera': value.camera,
                  'environment': value.environment, 'style': value.style, 'rigs': value.rigs,
                  'bindings': value.bindings, 'tracks': value.tracks, 'frame_range': value.frame_range}
        return list(value._scene.objects), extras
    if isinstance(value, Mesh):
        return [value], _no_extras()
    if isinstance(value, _Scene):
        return list(value.objects), _no_extras()
    return list(value), _no_extras()


def object_color(mesh: Mesh):
    """The mesh's display colour as an RGB triple, or None when it has none."""
    if mesh.color is not None:
        return np.asarray(mesh.color, dtype=np.float64)
    if mesh.face_colors is not None and len(mesh.face_colors) == len(mesh.f):
        return mesh.face_colors.mean(axis=0)
    if mesh.vertex_colors is not None and len(mesh.vertex_colors) == len(mesh.v):
        return mesh.vertex_colors.mean(axis=0)
    return None


def weld(v: np.ndarray, f: np.ndarray, tol: float):
    """Merge vertices closer than ``tol`` and drop faces that collapse.

    Returns ``(vertices, faces, first, keep)``: ``first`` maps every old vertex to its merged
    vertex (or -1 when no face uses it), ``keep`` marks the faces that survived.
    """
    if len(v) == 0 or len(f) == 0:
        return v, f, np.full(len(v), -1, dtype=np.int64), np.zeros(len(f), dtype=bool)
    keys = np.round(v / tol).astype(np.int64)
    _, first_index, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    merged = inverse.reshape(-1)[f]
    keep = (merged[:, 0] != merged[:, 1]) & (merged[:, 1] != merged[:, 2]) & (merged[:, 0] != merged[:, 2])
    faces = merged[keep]
    used = np.unique(faces)
    remap = np.full(len(first_index), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    first = remap[inverse.reshape(-1)]
    return v[first_index][used], remap[faces], first, keep


def _safe(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', name).strip('._') or 'material'


def _texture_maps(spec: dict, out_dir: str, cache: dict, size: int):
    """Colour (and height) texture for a material: the user's image, or a generated one."""
    if spec.get('texture'):
        path = os.path.abspath(spec['texture'])
        if not os.path.isfile(path):
            raise ValueError(f'material "{spec["name"]}": texture file not found: {spec["texture"]}')
        return {'color': path}
    kind = spec['kind']
    if kind not in textures.TEXTURED_KINDS:
        return None
    hex_value = hex_color(spec['color'])
    key = (kind, hex_value)
    if key not in cache:
        seed = zlib.crc32(f'{kind}{hex_value}'.encode('utf8')) % 9973 + 1
        maps = textures.save_maps(kind, hex_value, os.path.join(out_dir, 'textures'), f'{kind}-{hex_value[1:]}',
                                  size=size, seed=seed)
        if maps is not None:
            maps = {name: os.path.relpath(path, out_dir).replace(os.sep, '/') for name, path in maps.items()}
        cache[key] = maps
    return cache[key]


def _resolve_materials(meshes: list[Mesh], extras: dict, overrides):
    """One finished material per object: declared, overridden or guessed."""
    declared = {name: {k: v for k, v in spec.items() if k != 'color_given'}
                for name, spec in extras['materials'].items()}
    pending = []
    for mesh in meshes:
        colour = object_color(mesh)
        name = mesh.material
        if name and name in declared:
            spec = dict(declared[name])
            why, guessed = f'declared as "{name}"', False
        elif mesh.material_kind:
            # The file says what it is made of; the name only has to identify it.
            spec = {'name': name or mesh.material_kind, 'kind': mesh.material_kind}
            why, guessed = f'the file says it is {mesh.material_kind}', False
        else:
            kind, why = guess(name or mesh.name, colour)
            spec = {'name': name or kind, 'kind': kind}
            guessed = True
            if name:
                why = f'"{name}" is not declared; {why}'
        pending.append({'mesh': mesh, 'spec': spec, 'why': why, 'guessed': guessed, 'color': colour,
                        'forced': False})

    names = {m.name for m in meshes}
    for override in overrides or []:
        patch = {key: value for key, value in override.items() if key not in ('object', 'material', 'name')}
        if 'object' in override:
            if override['object'] not in names:
                raise ValueError(f'material override names object "{override["object"]}", which is not in the model; '
                                 f'objects: {", ".join(sorted(names))}')
            targets = [p for p in pending if p['mesh'].name == override['object']]
        elif 'material' in override:
            targets = [p for p in pending if p['spec'].get('name') == override['material']]
            if not targets:
                raise ValueError(f'material override names material "{override["material"]}", which no object uses')
        else:
            targets = pending
        for entry in targets:
            entry['spec'].update(patch)
            if 'color' in patch:
                # An override that names a colour means it: the object's own colour steps aside.
                entry['forced'] = True
            if 'name' in override:
                entry['spec']['name'] = override['name']
            entry['why'] = 'set by the material override'
            entry['guessed'] = False

    final, assign, by_key = {}, [], {}
    for entry in pending:
        spec = dict(entry['spec'])
        given = spec.pop('color', None)
        spec.pop('color_given', None)
        # An object that has a colour of its own keeps it, unless an override named another
        # one; the material's colour is the fallback for the objects that have none. A model
        # where every part is forced to one material colour loses its palette.
        if entry['forced'] and given is not None:
            colour = given
        else:
            colour = entry['color'] if entry['color'] is not None else given
        spec['color'] = None if colour is None else hex_color(rgb(colour))
        base = str(spec.get('name') or spec['kind'])
        key = (base, spec['color'])
        if key not in by_key:
            full = normalize({**spec, 'name': base})
            full.pop('color_given', None)
            name = base if base not in final else f'{base}-{hex_color(full["color"])[1:]}'
            full['name'] = name
            final[name] = full
            by_key[key] = name
        assign.append({'object': entry['mesh'].name, 'material': by_key[key], 'why': entry['why'],
                       'guessed': entry['guessed']})
    return final, assign


def _merge_lights(own: list[dict] | None, preset: list[dict]) -> list[dict]:
    """The model's own lights, topped up with the style's fill and rim.

    A script that declares one key light should still get the depth of a three-point
    setup: the light it names wins, the roles it leaves out come from the style.
    """
    own = list(own or [])
    if not own:
        return list(preset)
    roles = {str(light.get('role', '')).lower() for light in own}
    if len(own) >= 3:
        return own
    topped = list(own)
    for light in preset:
        role = str(light.get('role', '')).lower()
        if role and role not in roles:
            topped.append(copy.deepcopy(light))
            roles.add(role)
    return topped


def _backdrop_materials(backdrop: dict, materials: dict, cache: dict, out_dir: str, size: int) -> None:
    """Materials the staging needs (floor, wall, ground), added to the material table."""
    wanted = []
    if backdrop['kind'] == 'cyc':
        wanted.append(('backdrop', {'kind': 'matte', 'color': backdrop['color'],
                                    'roughness': backdrop.get('roughness', 0.7)}))
    elif backdrop['kind'] == 'room':
        wanted.append(('backdrop_floor', {'kind': backdrop.get('floor', 'wood'),
                                          'color': backdrop.get('floor_color', '#9a6b45')}))
        wanted.append(('backdrop_wall', {'kind': 'matte', 'color': backdrop.get('wall', '#efe6da'), 'roughness': 0.85}))
    elif backdrop['kind'] == 'ground':
        wanted.append(('backdrop_ground', {'kind': backdrop.get('material', 'ground'), 'color': backdrop['color'],
                                           'fade': backdrop.get('fade'), 'scale': backdrop.get('scale')}))
    for name, spec in wanted:
        full = normalize({'name': name, **spec})
        full.pop('color_given', None)
        full['role'] = 'backdrop'
        full['maps'] = _texture_maps(full, out_dir, cache, size)
        materials[name] = full


def _convert_track(track: dict, meshes: list[Mesh]) -> dict:
    target = track['target']
    if isinstance(target, Mesh):
        if not any(m is target for m in meshes):
            raise ValueError(f'animation targets "{target.name}", which is not part of the scene')
        where = {'object': target.name}
    else:
        rig, bone = target
        where = {'rig': rig.name, 'bone': bone}
    keys = []
    for key in track['keys']:
        value = [float(x) for x in key['value']]
        if track['channel'] == 'rotation':
            value = [float(np.radians(x)) for x in value]
        keys.append({'frame': int(key['frame']), 'value': value})
    return {**where, 'channel': track['channel'], 'keys': keys, 'interpolation': track.get('interpolation', 'bezier')}


def is_ground(name: str, area: float, total_area: float, lo, hi, scene_lo, scene_height: float) -> bool:
    """Whether an object is the ground the rest stands on: by name, or a wide flat slab under everything."""
    if matches(name, GROUND_WORDS):
        return True
    horizontal = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    return (total_area > 0 and area / total_area >= 0.6 and horizontal > 0
            and float(hi[2] - lo[2]) <= 0.03 * horizontal
            and float(lo[2] - scene_lo[2]) <= 0.02 * max(scene_height, 1e-9))


def build_brief(value, out_dir: str, *, style: str = 'auto', whitebox: bool = False, overrides=None,
                width: int = 1280, height: int = 720, samples: int | None = None, frames=None,
                export_glb: str | None = None, export_blend: str | None = None, texture_size: int = 512,
                import_path: str | None = None, features: dict | None = None) -> dict:
    """Write ``brief.json``, ``geometry.npz`` and textures into ``out_dir`` and describe the result.

    ``value`` is a kit Scene, a plain Scene, a list of meshes or one mesh. ``style`` is 'auto',
    'clay' (a white model) or a style name; ``overrides`` is a list of material dicts, each
    naming an ``object`` or a ``material`` (or neither, for every object). With ``import_path``
    the file already carries materials, skeletons or animation that the host would lose, so
    Blender imports the file itself and only the staging is described here.
    """
    meshes, extras = split_scene(value)
    if not meshes or not any(len(m.v) and len(m.f) for m in meshes):
        raise ValueError('the model has no geometry to finish')
    os.makedirs(out_dir, exist_ok=True)

    los, his = zip(*[m.bbox() for m in meshes if len(m.v)])
    lo, hi = np.min(los, axis=0), np.max(his, axis=0)
    radius = max(float(np.linalg.norm(hi - lo)) / 2.0, 1e-6)
    arrays: dict[str, np.ndarray] = {}
    entries, live = [], []
    tol = max(1e-7, 1e-6 * radius)
    total_area = float(sum(m.area() for m in meshes))
    for index, mesh in enumerate([] if import_path else meshes):
        v, f, first, keep = weld(np.asarray(mesh.v, dtype=np.float64), np.asarray(mesh.f, dtype=np.int64), tol)
        if len(f) == 0:
            continue
        v_key, f_key = f'o{index}_v', f'o{index}_f'
        arrays[v_key] = v.astype(np.float32)
        arrays[f_key] = f.astype(np.int32)
        entry = {'name': mesh.name or f'object{index}', 'v': v_key, 'f': f_key, 'triangles': int(len(f)),
                 'vertex_colors': None, 'face_colors': None, 'skin': None, 'staging': False}
        if mesh.face_colors is not None and len(mesh.face_colors) == len(mesh.f):
            arrays[f'o{index}_fc'] = srgb_to_linear(mesh.face_colors[keep]).astype(np.float32)
            entry['face_colors'] = f'o{index}_fc'
        elif mesh.vertex_colors is not None and len(mesh.vertex_colors) == len(mesh.v):
            arrays[f'o{index}_vc'] = srgb_to_linear(mesh.vertex_colors[first]).astype(np.float32)
            entry['vertex_colors'] = f'o{index}_vc'
        blo, bhi = v.min(axis=0), v.max(axis=0)
        entry['origin'] = [float(0.5 * (blo[0] + bhi[0])), float(0.5 * (blo[1] + bhi[1])), float(blo[2])]
        entry['grain_axis'] = int(np.argmax(bhi - blo))
        entry['staging'] = is_ground(entry['name'], float(mesh.area()), total_area, blo, bhi, lo, float(hi[2] - lo[2]))
        entries.append(entry)
        live.append((mesh, entry, v))

    materials, assign = _resolve_materials([mesh for mesh, _entry, _v in live], extras, None if import_path else overrides)
    for item, (_mesh, entry, _v) in zip(assign, live):
        entry['material'] = item['material']
        entry['grain_axis'] = entry['grain_axis'] if materials[item['material']]['kind'] in ANISOTROPIC else 0

    hint = WHITEBOX_STYLE if whitebox else (style if style not in (None, '', 'auto') else (extras['style'] or 'auto'))
    if hint not in STYLES and hint != 'auto':
        raise ValueError(f'unknown style {hint!r}; choose from auto, {", ".join(STYLES)}')
    environment_hint = extras['environment']['kind'] if extras['environment'] else None
    if entries:
        style_names = [e['name'] for e in entries]
        style_kinds = [materials[e['material']]['kind'] for e in entries]
    else:
        # Blender imports the file itself, so there are no staged objects; the file still says
        # what its objects are called and what they are made of, and that is what the look is
        # chosen from.
        style_names = [m.name for m in meshes]
        style_kinds = [(m.material_kind or guess(m.material or m.name, object_color(m))[0]) for m in meshes]
    style_name, reasons = choose_style(style_names, [float(m.area()) for m in meshes], hi - lo,
                                       style_kinds, environment_hint, hint)
    whitebox = whitebox or style_name == WHITEBOX_STYLE
    preset = copy.deepcopy(STYLES[style_name])
    if whitebox:
        preset['override_material'] = 'clay'
        if 'clay' not in materials:
            clay = normalize({'name': 'clay', 'kind': 'clay'})
            clay.pop('color_given', None)
            clay['maps'] = None
            materials['clay'] = clay

    world = preset['world']
    if extras['environment']:
        world = {**copy.deepcopy(ENVIRONMENTS[extras['environment']['kind']]),
                 **{k: v for k, v in extras['environment'].items() if k != 'kind'}}
    lights = _merge_lights(extras['lights'], preset['lights'])
    camera = {**preset['camera'], **(extras['camera'] or {})}
    backdrop = preset['backdrop']
    cache: dict = {}
    import_overrides = []
    if import_path:
        # The file keeps its own materials; an override replaces one of them by name in Blender.
        names = {mesh.name for mesh in meshes}
        for i, override in enumerate(overrides or []):
            if override.get('object') and override['object'] not in names:
                raise ValueError(f'material override names object "{override["object"]}", which is not in the model; '
                                 f'objects: {", ".join(sorted(names))}')
            patch = {key: value for key, value in override.items() if key not in ('object', 'material', 'name')}
            spec = normalize({'name': override.get('name') or f'override{i + 1}', **patch})
            spec.pop('color_given', None)
            spec['maps'] = _texture_maps(spec, out_dir, cache, texture_size)
            materials[spec['name']] = spec
            import_overrides.append({'object': override.get('object'), 'material': override.get('material'),
                                     'spec': spec['name']})
    if not whitebox:
        for spec in materials.values():
            spec['maps'] = _texture_maps(spec, out_dir, cache, texture_size)
        _backdrop_materials(backdrop, materials, cache, out_dir, texture_size)

    rigs = [{'name': rig.name, 'bones': rig.bones} for rig in extras['rigs']]
    rig_bones = {rig.name: rig.bones for rig in extras['rigs']}
    skins = []
    for binding in extras['bindings']:
        mesh = binding['object']
        if not any(m is mesh for m in meshes):
            raise ValueError(f'mesh "{mesh.name}" is bound to rig "{binding["rig"].name}" but is not part of the scene')
        found = [(entry, v) for m, entry, v in live if m is mesh]
        if not found:
            raise ValueError(f'mesh "{mesh.name}" is bound to rig "{binding["rig"].name}" but has no faces left')
        entry, v = found[0]
        bones = rig_bones[binding['rig'].name]
        if isinstance(binding['weights'], dict):
            bi, bw = fixed_weights(len(v), bones, binding['weights'])
        else:
            bi, bw = auto_weights(v, bones, binding['weights'])
        arrays[f'{entry["v"]}_bi'] = bi
        arrays[f'{entry["v"]}_bw'] = bw
        entry['skin'] = binding['rig'].name
        skins.append({'object': mesh.name, 'rig': binding['rig'].name, 'indices': f'{entry["v"]}_bi',
                      'weights': f'{entry["v"]}_bw'})

    tracks = [_convert_track(track, meshes) for track in extras['tracks']]
    all_frames = [key['frame'] for track in tracks for key in track['keys']]
    frame_range = extras['frame_range']
    if frame_range is None and all_frames:
        frame_range = (min(all_frames), max(all_frames))
    if frames is None:
        if import_path:
            frames = []  # Blender looks at the file's own animation and chooses
        elif frame_range and frame_range[1] > frame_range[0]:
            frames = sorted({int(round(frame_range[0] + (frame_range[1] - frame_range[0]) * i / 3)) for i in range(4)})
        else:
            frames = [1]
    frames = [int(x) for x in frames]

    geometry_name = None
    if arrays:
        geometry_name = 'geometry.npz'
        np.savez_compressed(os.path.join(out_dir, geometry_name), **arrays)
    brief = {
        'version': BRIEF_VERSION,
        'generator': f'spatial3d {__version__}',
        'scene': {'name': str(getattr(value, 'name', '') or 'scene'),
                  'min': [float(x) for x in lo], 'max': [float(x) for x in hi],
                  'center': [float(x) for x in 0.5 * (lo + hi)], 'radius': radius, 'ground': float(lo[2])},
        'geometry': geometry_name,
        'import': None if not import_path else {'path': os.path.abspath(import_path), 'features': features or {},
                                                'overrides': import_overrides},
        'objects': entries,
        'materials': materials,
        'style': {'name': style_name, 'label': preset['label'], 'summary': preset['summary'], 'reasons': reasons},
        'whitebox': bool(whitebox),
        'override_material': preset.get('override_material'),
        'environment': world,
        'lights': lights,
        'camera': camera,
        'backdrop': backdrop,
        'rigs': rigs,
        'skins': skins,
        'animations': tracks,
        'frame_range': None if frame_range is None else [int(frame_range[0]), int(frame_range[1])],
        'render': {'width': int(width), 'height': int(height),
                   'samples': int(samples if samples is not None else preset['render']['samples']),
                   'frames': frames, 'out': 'beauty_raw'},
        'style_render': {'look': preset['render']['look'], 'exposure': preset['render']['exposure'],
                         'target': preset['render'].get('target', 0.45)},
        'grade': {key: preset['render'][key] for key in ('bloom', 'vignette', 'grain', 'saturation')},
        'exports': {'glb': os.path.abspath(export_glb) if export_glb else None,
                    'blend': os.path.abspath(export_blend) if export_blend else None},
    }
    path = os.path.join(out_dir, 'brief.json')
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(brief, handle, ensure_ascii=False, indent=1)
    return {'path': path, 'brief': brief, 'assign': assign, 'imported': bool(import_path)}


def summary_lines(result: dict) -> list[str]:
    """A short text account of a brief: the look, why it was chosen, and what each object is made of."""
    brief = result['brief']
    style = brief['style']
    lines = [f'Look: {style["label"]} ({style["name"]}) - {style["summary"]}',
             f'Chosen because {"; ".join(style["reasons"])}.']
    if brief['whitebox']:
        lines.append('White model: every object is plain clay, as requested.')
    elif result.get('imported'):
        features = brief['import']['features']
        lines.append(f'Materials: kept from the file ({features.get("materials", 0)} material(s), '
                     f'{features.get("images", 0)} texture(s)).')
        for override in brief['import'].get('overrides') or []:
            spec = brief['materials'][override['spec']]
            target = override.get('object') or override.get('material') or 'every object'
            lines.append(f'  override: {target} -> {spec["name"]}: {spec["kind"]}, {hex_color(spec["color"])}')
    else:
        lines.append('Materials:')
        grouped: dict[str, list[dict]] = {}
        for item in result['assign']:
            grouped.setdefault(item['material'], []).append(item)
        for name, items in grouped.items():
            spec = brief['materials'][name]
            shown = ', '.join(item['object'] for item in items[:4])
            more = f' and {len(items) - 4} more' if len(items) > 4 else ''
            lines.append(f'  {shown}{more} -> {spec["name"]}: {spec["kind"]}, {hex_color(spec["color"])}'
                         f' - {items[0]["why"]}')
    if brief['rigs']:
        bones = sum(len(rig['bones']) for rig in brief['rigs'])
        skinned = [skin['object'] for skin in brief['skins']]
        lines.append(f'Skeleton: {", ".join(rig["name"] for rig in brief["rigs"])} ({bones} bone(s)); '
                     f'skinned: {", ".join(skinned) if skinned else "none"}.')
    if brief['animations']:
        span = brief['frame_range']
        lines.append(f'Animation: {len(brief["animations"])} track(s)'
                     + (f', frames {span[0]}-{span[1]}' if span else '')
                     + f'; rendered at frame(s) {", ".join(str(f) for f in brief["render"]["frames"])}.')
    elif result.get('imported'):
        features = brief['import']['features']
        if features.get('skins'):
            lines.append(f'Skeleton: {features["skins"]} skin(s) kept from the file.')
        if features.get('animations'):
            lines.append(f'Animation: {features["animations"]} clip(s) kept from the file.')
    return lines
