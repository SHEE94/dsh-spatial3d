"""Aesthetic proxies: properties that can be measured and that make a model read as designed.

These are measurements and rule-based flags, not a judgement of beauty. They
answer questions a model cannot answer by reading coordinates: is there a
restrained palette with an accent, do edges catch light, is the silhouette
plain or busy, is the arrangement balanced.
"""
from __future__ import annotations

import numpy as np

from . import topology
from .render import silhouette_ids
from .scene import Scene, srgb_to_linear

ANGLE_BUCKETS = ((0, 30), (30, 60), (60, 80), (80, 100), (100, 181))
BUCKET_NAMES = ('smooth', 'chamfer', 'sloped', 'right-angle', 'acute')
MAX_OBJECTS = 4


_KIND_WORDS = (
    ('wood', ('wood', 'oak', 'pine', 'timber', 'plank', '木')),
    ('metal', ('metal', 'steel', 'iron', 'bronze', 'brass', 'aluminium', 'aluminum', '钢', '铁', '金属')),
    ('gold', ('gold', 'gilt', '金')),
    ('glass', ('glass', 'window', 'lens', '玻璃')),
    ('fabric', ('fabric', 'cloth', 'curtain', 'cushion', 'pillow', '布')),
    ('stone', ('stone', 'rock', 'marble', 'granite', '石')),
    ('water', ('water', 'river', 'sea', '水')),
    ('foliage', ('leaf', 'leaves', 'foliage', 'canopy', 'tree', 'grass', '叶', '树')),
    ('emission', ('glow', 'emission', 'lamp', 'light', 'lantern', '灯')),
    ('rubber', ('rubber', 'tire', 'tyre', '轮胎')),
    ('carpaint', ('paint', 'car', '车')),
    ('ceramic', ('ceramic', 'tile', '瓷')),
    ('concrete', ('concrete', 'cement', '混凝土')),
)


def _guess_kind(name):
    """A rough material kind from a part's name, enough to tell one material from many."""
    low = str(name or '').lower()
    for kind, words in _KIND_WORDS:
        if any(word in low for word in words):
            return kind
    return 'plastic'


def _num(x: float, digits: int = 3) -> str:
    return f'{float(x):.{digits}g}'


def _hex(c: np.ndarray) -> str:
    return '#%02x%02x%02x' % tuple(int(round(float(x) * 255)) for x in np.clip(c, 0, 1))


def _rgb_to_hsv(c: np.ndarray):
    c = np.asarray(c, dtype=np.float64).reshape(-1, 3)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    mx = c.max(axis=1)
    mn = c.min(axis=1)
    d = mx - mn
    safe = np.where(d > 1e-12, d, 1.0)
    rc = (mx - r) / safe
    gc = (mx - g) / safe
    bc = (mx - b) / safe
    h = np.where(mx == r, bc - gc, np.where(mx == g, 2.0 + rc - bc, 4.0 + gc - rc))
    h = np.where(d > 1e-12, (h / 6.0) % 1.0, 0.0)
    s = np.where(mx > 1e-12, d / np.where(mx > 1e-12, mx, 1.0), 0.0)
    return h * 360.0, s, mx


def _rgb_to_lab(c: np.ndarray) -> np.ndarray:
    lin = srgb_to_linear(np.asarray(c, dtype=np.float64).reshape(-1, 3))
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def _hue_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _hue_relation(hues: list[float]) -> str:
    if not hues:
        return 'none'
    if len(hues) == 1:
        return 'monochrome'
    gaps = [_hue_gap(a, b) for i, a in enumerate(hues) for b in hues[i + 1:]]
    spread = max(gaps)
    if spread <= 40:
        return 'analogous'
    if len(hues) == 2:
        if 150 <= spread <= 210:
            return 'complementary'
        if 100 <= spread < 150 or 210 < spread <= 260:
            return 'split-complementary'
        return 'unrelated'
    if all(abs(g - 120) <= 25 for g in gaps):
        return 'triadic'
    if spread <= 70:
        return 'analogous family'
    return 'mixed'


def palette(scene: Scene, colors: np.ndarray, areas: np.ndarray, owner: np.ndarray, tol: float) -> dict:
    """Colours in use, their surface shares, hue structure and contrast."""
    total = float(areas.sum())
    uncoloured = [o.name for o in scene.objects if o.color is None and o.face_colors is None and o.vertex_colors is None]
    out: dict = {'uncoloured': uncoloured, 'colours': [], 'hues': [], 'relation': 'none',
                 'accent': None, 'lightnessRange': 0.0, 'touching': None}
    if total <= 0 or len(colors) == 0:
        return out
    q = np.round(np.clip(colors, 0, 1) * 255).astype(np.int64)
    keys = q[:, 0] * 65536 + q[:, 1] * 256 + q[:, 2]
    unique, inverse = np.unique(keys, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    shares = np.bincount(inverse, weights=areas, minlength=len(unique)) / total
    rgb = np.stack([(unique // 65536) % 256, (unique // 256) % 256, unique % 256], axis=1) / 255.0
    h, s, v = _rgb_to_hsv(rgb)
    lab = _rgb_to_lab(rgb)
    # Greys, near-black and near-white only: a pure saturated colour has full value and is not neutral.
    neutral = (s < 0.15) | (v < 0.12)
    entries = []
    for i in np.argsort(-shares):
        entries.append({'hex': _hex(rgb[i]), 'share': float(shares[i]), 'hue': float(h[i]), 'saturation': float(s[i]),
                        'value': float(v[i]), 'lightness': float(lab[i, 0]), 'neutral': bool(neutral[i])})
    out['colours'] = entries
    chromatic = [e for e in entries if not e['neutral'] and e['share'] >= 0.005]
    hues = sorted({round(e['hue'] / 5.0) * 5.0 % 360.0 for e in chromatic})
    out['hues'] = hues
    out['relation'] = _hue_relation(hues)
    significant = [e for e in entries if e['share'] >= 0.02]
    if significant:
        ls = [e['lightness'] for e in significant]
        out['lightnessRange'] = float(max(ls) - min(ls))
    accents = [e for e in chromatic if 0.02 <= e['share'] <= 0.2 and e['saturation'] >= 0.35]
    if accents:
        out['accent'] = max(accents, key=lambda e: e['saturation'])

    # Contrast between objects that touch or overlap in space.
    means = []
    for i in range(len(scene.objects)):
        sel = owner == i
        if sel.any() and areas[sel].sum() > 0:
            means.append((colors[sel] * areas[sel][:, None]).sum(axis=0) / areas[sel].sum())
        else:
            means.append(np.array([0.7, 0.7, 0.7]))
    boxes = [o.bbox() for o in scene.objects]
    worst = None
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if not (np.all(a[0] <= b[1] + tol) and np.all(b[0] <= a[1] + tol)):
                continue
            dl = float(abs(_rgb_to_lab(means[i][None])[0, 0] - _rgb_to_lab(means[j][None])[0, 0]))
            if worst is None or dl < worst['delta']:
                worst = {'a': scene.objects[i].name, 'b': scene.objects[j].name, 'delta': dl}
    out['touching'] = worst
    return out


def edge_profile(scene: Scene) -> dict:
    """Edge length by dihedral angle: smooth, chamfer, sloped, right-angle, acute."""
    buckets = np.zeros(len(ANGLE_BUCKETS))
    for o in scene.objects:
        if len(o.f) == 0:
            continue
        weld_id, first = topology.exact_weld(o.v)
        vw = o.v[first]
        fw = weld_id[o.f]
        t = len(fw)
        directed = np.concatenate([fw[:, [0, 1]], fw[:, [1, 2]], fw[:, [2, 0]]])
        face_of = np.tile(np.arange(t, dtype=np.int64), 3)
        und = np.sort(directed, axis=1)
        order = np.lexsort((und[:, 1], und[:, 0]))
        und_s = und[order]
        face_s = face_of[order]
        fresh = np.ones(len(und_s), dtype=bool)
        fresh[1:] = (und_s[1:] != und_s[:-1]).any(axis=1)
        starts = np.flatnonzero(fresh)
        counts = np.diff(np.append(starts, len(und_s)))
        m = starts[counts == 2]
        if len(m) == 0:
            continue
        p = vw[fw]
        cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-300)[:, None]
        cosang = np.clip(np.einsum('ij,ij->i', n[face_s[m]], n[face_s[m + 1]]), -1.0, 1.0)
        ang = np.degrees(np.arccos(cosang))
        length = np.linalg.norm(vw[und_s[m, 0]] - vw[und_s[m, 1]], axis=1)
        for k, (lo, hi) in enumerate(ANGLE_BUCKETS):
            buckets[k] += float(length[(ang >= lo) & (ang < hi)].sum())
    total = float(buckets.sum())
    return {'length': total, 'shares': [float(b / total) if total > 0 else 0.0 for b in buckets]}


def _hull_perimeter(points: np.ndarray) -> float:
    pts = sorted({(int(x), int(y)) for x, y in points})
    if len(pts) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[int, int]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[int, int]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    return float(np.linalg.norm(np.roll(hull, -1, axis=0) - hull, axis=1).sum())


def silhouette(mask: np.ndarray) -> dict:
    """Symmetry, complexity and fill of a binary silhouette."""
    if not mask.any():
        return {'symmetry': 0.0, 'complexity': 1.0, 'fill': 0.0}
    rows, cols = np.flatnonzero(mask.any(axis=1))[0], np.flatnonzero(mask.any(axis=0))[0]
    rows_hi, cols_hi = np.flatnonzero(mask.any(axis=1))[-1], np.flatnonzero(mask.any(axis=0))[-1]
    box = mask[rows:rows_hi + 1, cols:cols_hi + 1]
    union = (box | box[:, ::-1]).sum()
    sym = float((box & box[:, ::-1]).sum() / union) if union else 0.0
    padded = np.pad(mask, 1)
    perimeter = 0
    for axis in (0, 1):
        perimeter += int((padded[1:, :] != padded[:-1, :]).sum()) if axis == 0 else int((padded[:, 1:] != padded[:, :-1]).sum())
    edge = np.zeros_like(mask)
    edge[1:, :] |= mask[1:, :] != mask[:-1, :]
    edge[:-1, :] |= mask[:-1, :] != mask[1:, :]
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    edge[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    hull = _hull_perimeter(np.argwhere(edge))
    # An outline is never simpler than its hull; a ratio below 1 comes from pixelation
    # or from separate parts whose outlines the hull spans.
    complexity = max(1.0, perimeter / hull) if hull > 0 else 1.0
    fill = float(box.sum() / box.size)
    return {'symmetry': sym, 'complexity': float(complexity), 'fill': fill}


def _gap(lo_a, hi_a, lo_b, hi_b) -> float:
    gap = np.maximum(np.maximum(lo_a - hi_b, lo_b - hi_a), 0.0)
    return float(np.linalg.norm(gap))


def composition(scene: Scene, tol: float, ground: float, deep: bool) -> dict:
    """Footprint use, balance and spacing of a multi-object arrangement."""
    boxes = [o.bbox() for o in scene.objects]
    out: dict = {'objects': len(boxes), 'coverage': None, 'offset': None, 'minGap': None}
    if len(boxes) < 2:
        return out
    smallest = None
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            gap = _gap(boxes[i][0], boxes[i][1], boxes[j][0], boxes[j][1])
            if gap > tol and (smallest is None or gap < smallest['gap']):
                smallest = {'gap': gap, 'a': scene.objects[i].name, 'b': scene.objects[j].name}
    out['minGap'] = smallest
    if deep:
        ids = silhouette_ids(scene, 'top', 256, ground)
        mask = ids >= 0
        if mask.any():
            rows = np.flatnonzero(mask.any(axis=1))
            cols = np.flatnonzero(mask.any(axis=0))
            box = mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
            out['coverage'] = float(box.sum() / box.size)
            ys, xs = np.nonzero(box)
            cx = xs.mean() - (box.shape[1] - 1) / 2
            cy = ys.mean() - (box.shape[0] - 1) / 2
            out['offset'] = float(np.hypot(cx, cy) / max(np.hypot(box.shape[0], box.shape[1]), 1e-9))
    return out


def assess(scene: Scene, tol: float, ground: float, deep: bool = True) -> dict:
    """Measure the aesthetic proxies of a scene and collect rule-based flags."""
    v, f, owner, colors = scene.arrays()
    p = v[f] if len(f) else np.zeros((0, 3, 3))
    areas = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) if len(f) else np.zeros(0)
    total_area = float(areas.sum())
    lo, hi = scene.bbox()
    size = hi - lo
    diagonal = float(np.linalg.norm(size))

    by_area = sorted(range(len(scene.objects)), key=lambda i: -float(areas[owner == i].sum()) if (owner == i).any() else 0.0)
    proportion = []
    for i in by_area[:MAX_OBJECTS]:
        o = scene.objects[i]
        olo, ohi = o.bbox()
        s = ohi - olo
        share = float(areas[owner == i].sum() / total_area) if total_area > 0 else 0.0
        proportion.append({'name': o.name, 'size': [float(x) for x in s], 'share': share,
                           'slenderness': float(s.max() / max(s.min(), 1e-300))})

    pal = palette(scene, colors, areas, owner, tol)
    edges = edge_profile(scene)

    shapes = []
    if deep:
        for i in by_area[:3]:
            o = scene.objects[i]
            if len(o.f) == 0:
                continue
            single = Scene([o.copy()])
            entry = {'name': o.name}
            for view, key in (('front', 'front'), ('right', 'side')):
                entry[key] = silhouette(silhouette_ids(single, view, 256, float(o.bbox()[0][2])) >= 0)
            shapes.append(entry)
        if len(f):
            whole = {'name': scene.objects[0].name if len(scene.objects) == 1 else 'scene', 'whole': True}
            for view, key in (('front', 'front'), ('right', 'side')):
                whole[key] = silhouette(silhouette_ids(scene, view, 256, ground) >= 0)
            shapes.insert(0, whole)
    comp = composition(scene, tol, ground, deep)

    flags: list[dict] = []

    def flag(code: str, message: str) -> None:
        flags.append({'code': code, 'message': message})

    if pal['uncoloured']:
        flag('uncoloured', f'{len(pal["uncoloured"])} object(s) have no colour ({", ".join(pal["uncoloured"][:4])}); '
                            'give each a colour, e.g. from k.palette(name)')
    chromatic = [c for c in pal['colours'] if not c['neutral'] and c['share'] >= 0.005]
    # Shades of the same material are not a busy palette: what makes a palette busy is
    # having many hues, not having a few tones of each colour.
    if len(pal['hues']) > 5 or len(chromatic) > 8:
        flag('busy_palette', f'{len(pal["colours"])} colours in {len(pal["hues"])} hues; a restrained palette is 2-4 hues plus neutrals')
    significant = [c for c in pal['colours'] if c['share'] >= 0.02]
    if len(significant) <= 1:
        flag('one_colour', 'the model is a single colour; give the structure a second tone and add one saturated accent, '
                           'or the parts will read as one mass')
    if len(pal['hues']) == 1 and pal['hues'][0] < 1e-6 and len(pal['colours']) >= 3:
        flag('monochrome', 'every colour sits on the same hue; add a complementary or split accent for depth')
    if chromatic and float(np.mean([c['saturation'] for c in chromatic])) > 0.8:
        flag('garish', 'chromatic colours are all highly saturated; lower the saturation of the larger areas')
    if pal['lightnessRange'] < 22 and len(pal['colours']) > 1:
        flag('flat_values', f'lightness range is only {pal["lightnessRange"]:.0f}; spread values so forms separate')
    touching = pal['touching']
    if touching is not None and touching['delta'] < 14:
        flag('low_contrast', f'{touching["a"]} and {touching["b"]} touch but differ by only {touching["delta"]:.0f} in lightness; '
                             'they will read as one mass')
    if not chromatic and pal['colours']:
        flag('no_accent', 'every colour is neutral; add one saturated accent on a small part')

    sharp = 1.0 - edges['shares'][0]
    if edges['length'] > 0 and edges['shares'][3] > 0.5:
        flag('hard_edges', f'{100 * edges["shares"][3]:.0f}% of edge length is 90-degree corners with no bevel; '
                           'bevelled edges catch light (k.bevel_box, or k.cylinder instead of a box post)')
    if edges['length'] > 0 and edges['shares'][4] > 0.25:
        flag('acute_edges', f'{100 * edges["shares"][4]:.0f}% of edge length meets at angles sharper than 100 degrees; '
                            'these read as thin blades')

    for entry in proportion:
        if entry['slenderness'] > 50 and entry['share'] > 0.02:
            flag('sliver', f'{entry["name"]} is {entry["slenderness"]:.0f} times longer than it is thick; '
                           'check that this slenderness is intended')
    if shapes and shapes[0].get('whole'):
        main = shapes[0]
        if main['front']['complexity'] < 1.06 and main['side']['complexity'] < 1.06 and main['front']['fill'] > 0.85:
            flag('plain_silhouette', 'the whole model is a convex block from the front and the side; add secondary forms '
                                     '(a back, legs, a base, a handle) so it has a recognisable outline')
    if comp['coverage'] is not None:
        if comp['coverage'] < 0.15 and comp['objects'] >= 3:
            flag('sparse', f'objects cover only {100 * comp["coverage"]:.0f}% of their ground footprint; the arrangement looks scattered')
        if comp['offset'] is not None and comp['offset'] > 0.2:
            flag('unbalanced', f'the visual mass sits {100 * comp["offset"]:.0f}% off the centre of the footprint')
    if comp['minGap'] is not None and diagonal > 0 and comp['minGap']['gap'] < 0.02 * diagonal:
        flag('cramped', f'{comp["minGap"]["a"]} and {comp["minGap"]["b"]} are only {comp["minGap"]["gap"]:.3g} apart '
                        f'({100 * comp["minGap"]["gap"] / diagonal:.1f}% of the scene size)')

    # How much the scene says about itself: parts, materials, light and camera.
    if len(scene.objects) < 3:
        flag('too_simple', f'the model has only {len(scene.objects)} object(s); a model needs a body, a structure and a '
                           'small accent before it reads as a designed thing')
    elif len(scene.objects) < 8:
        # A handful of parts can look right and still read as a diagram; the small parts are
        # what make a model worth a second look.
        flag('few_parts', f'the model is made of {len(scene.objects)} parts; a model that looks designed has more '
                          'than that - a base, a body, and small parts like frames, handles, trims or fittings')
    materials = getattr(scene, 'materials', None) or {}
    kinds = {str(spec.get('kind', '')) for spec in materials.values() if isinstance(spec, dict)}
    if not kinds:
        # A file that was not built here carries material names, not kinds; the name still says
        # what the part is made of, which is enough to tell one material from many.
        for obj in scene.objects:
            if obj.material_kind:
                kinds.add(str(obj.material_kind))
            elif obj.material:
                kinds.add(_guess_kind(obj.material))
    if kinds and len(kinds) < 2:
        flag('one_material', f'only one material kind is used ({", ".join(sorted(kinds))}); a body, a structure and an accent '
                             'material separate the parts')
    lights = list(getattr(scene, 'lights', []) or [])
    if len(lights) == 1:
        flag('flat_lighting', 'there is only one light; add a fill and a rim so the form reads in the round')
    elif lights:
        roles = {str(light.get('role', '')).lower() for light in lights}
        if 'rim' not in roles and all(float(light.get('elevation', 0.0)) > 55.0 for light in lights):
            flag('flat_lighting', 'every light is high overhead, so nothing casts a readable shadow; lower the key light')
        if len(lights) > 1 and all(float(light.get('elevation', 0.0)) > 60.0 for light in lights):
            flag('top_light', 'all the light comes from straight above; the model will look flat')
    camera = getattr(scene, 'camera', None)
    if camera:
        azimuth = float(camera.get('azimuth', 0.0)) % 90.0
        if min(azimuth, 90.0 - azimuth) < 6.0:
            flag('dead_on_camera', 'the camera looks straight at the model; a three-quarter view shows the form and depth')
        if float(camera.get('fov', 35.0)) > 40.0:
            flag('wide_angle', f'the field of view is {float(camera.get("fov", 35.0)):.0f} degrees, which distorts the edges; '
                               '30 to 35 degrees keeps the proportions')
        if float(camera.get('elevation', 15.0)) > 32.0:
            flag('high_camera', 'the camera looks down on the model; a lower angle shows the silhouette')
        if float(camera.get('margin', 1.5)) > 1.8:
            flag('small_subject', 'the model sits far back in the frame; bring the margin down to about 1.3')
    emissive = sum(1 for spec in materials.values()
                   if isinstance(spec, dict) and str(spec.get('kind', '')) == 'emission')
    if not emissive and not materials:
        glowing = set()
        for obj in scene.objects:
            if not obj.material:
                continue
            kind = obj.material_kind or _guess_kind(obj.material)
            if kind == 'emission':
                glowing.add(obj.name)
        emissive = len(glowing)
        material_count = len({o.material for o in scene.objects if o.material})
    else:
        material_count = len(materials)
    if emissive and material_count and emissive >= max(2, int(0.4 * material_count)):
        flag('emission_overload', f'{emissive} of {material_count} materials glow; light comes from one or two '
                                  'parts, the rest should be lit by the lamps')

    result = {
        'sceneSize': [float(x) for x in size], 'proportion': proportion, 'palette': pal, 'edges': edges,
        'silhouette': shapes, 'composition': comp, 'flags': flags,
    }
    result['text'] = _text(result)
    return result


def _text(r: dict) -> list[str]:
    size = r['sceneSize']
    largest = max(max(size), 1e-300)
    lines = ['AESTHETICS (measurements and rule-based flags, not a judgement of beauty)']
    lines.append(f' proportion: scene W:D:H = {_num(size[0] / largest, 2)} : {_num(size[1] / largest, 2)} : '
                 f'{_num(size[2] / largest, 2)} ({_num(size[0])} x {_num(size[1])} x {_num(size[2])})')
    for e in r['proportion']:
        s = e['size']
        lines.append(f'   {e["name"]}: {_num(s[0])} x {_num(s[1])} x {_num(s[2])} '
                     f'(W/H {_num(s[0] / max(s[2], 1e-300), 2)}, D/W {_num(s[1] / max(s[0], 1e-300), 2)}), '
                     f'{100 * e["share"]:.0f}% of the surface')
    pal = r['palette']
    if pal['colours']:
        top = ', '.join(f'{c["hex"]} {100 * c["share"]:.0f}%' for c in pal['colours'][:6])
        hues = ', '.join(f'{h:.0f}°' for h in pal['hues'][:8])
        line = f' palette: {len(pal["colours"])} colour(s): {top}'
        if len(pal['colours']) > 6:
            line += f', +{len(pal["colours"]) - 6} more'
        lines.append(line)
        lines.append(f'   hues: {hues or "none (all neutral)"} ({pal["relation"]}); '
                     f'lightness range {pal["lightnessRange"]:.0f}'
                     + (f'; accent {pal["accent"]["hex"]}' if pal['accent'] else ''))
        if pal['touching'] is not None:
            lines.append(f'   touching objects: smallest lightness difference {pal["touching"]["delta"]:.0f} '
                         f'({pal["touching"]["a"]} / {pal["touching"]["b"]})')
    edges = r['edges']
    if edges['length'] > 0:
        lines.append(' edges: ' + ', '.join(f'{name} {100 * share:.0f}%' for name, share in zip(BUCKET_NAMES, edges['shares'])
                                          if share >= 0.005))
    for s in r['silhouette']:
        label = 'whole model' if s.get('whole') else s['name']
        lines.append(f' silhouette {label}: front symmetric {s["front"]["symmetry"]:.2f}, complexity '
                     f'{s["front"]["complexity"]:.2f}; side symmetric {s["side"]["symmetry"]:.2f}, complexity '
                     f'{s["side"]["complexity"]:.2f}')
    comp = r['composition']
    if comp['objects'] >= 2:
        parts = []
        if comp['coverage'] is not None:
            parts.append(f'ground footprint {100 * comp["coverage"]:.0f}% used')
            parts.append(f'mass {100 * comp["offset"]:.0f}% off centre')
        if comp['minGap'] is not None:
            parts.append(f'smallest gap {_num(comp["minGap"]["gap"])} ({comp["minGap"]["a"]} / {comp["minGap"]["b"]})')
        else:
            parts.append('all objects touch')
        lines.append(' composition: ' + '; '.join(parts))
    for fl in r['flags']:
        lines.append(f' [aesthetic] {fl["code"]}: {fl["message"]}')
    if not r['flags']:
        lines.append(' [aesthetic] no flags')
    return lines
