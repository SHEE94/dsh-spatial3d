"""Material kinds, their default parameters, and guesses from names and colours.

Pure data and rules, importable from Blender's Python as well as the host Python.
A material is a plain dict: ``name``, ``kind`` and the parameters the Blender
finish stage needs to build a shader for it.
"""
from __future__ import annotations

import numpy as np

# Parameters a kind implies when the caller leaves them out.
KINDS = {
    'plastic': {'roughness': 0.42, 'metallic': 0.0},
    'matte': {'roughness': 0.85, 'metallic': 0.0},
    'metal': {'roughness': 0.32, 'metallic': 1.0, 'bump': 0.04},
    'brushed_metal': {'roughness': 0.4, 'metallic': 1.0, 'bump': 0.06},
    'chrome': {'roughness': 0.06, 'metallic': 1.0, 'color': '#e8eaed'},
    'gold': {'roughness': 0.18, 'metallic': 1.0, 'color': '#f2c14e'},
    'wood': {'roughness': 0.5, 'metallic': 0.0, 'scale': 6.0, 'bump': 0.25},
    'stone': {'roughness': 0.85, 'metallic': 0.0, 'scale': 4.0, 'bump': 0.5},
    'concrete': {'roughness': 0.9, 'metallic': 0.0, 'scale': 2.5, 'bump': 0.3},
    'marble': {'roughness': 0.18, 'metallic': 0.0, 'scale': 1.5, 'bump': 0.05},
    'brick': {'roughness': 0.85, 'metallic': 0.0, 'scale': 3.0, 'bump': 0.6},
    'paving': {'roughness': 0.8, 'metallic': 0.0, 'scale': 2.0, 'bump': 0.5},
    'ceramic': {'roughness': 0.12, 'metallic': 0.0, 'coat': 0.6},
    'glass': {'roughness': 0.02, 'metallic': 0.0, 'transmission': 1.0, 'ior': 1.45},
    'fabric': {'roughness': 0.92, 'metallic': 0.0, 'sheen': 0.2, 'scale': 60.0, 'bump': 0.2},
    'leather': {'roughness': 0.48, 'metallic': 0.0, 'scale': 40.0, 'bump': 0.35},
    'rubber': {'roughness': 0.8, 'metallic': 0.0},
    'carpaint': {'roughness': 0.3, 'metallic': 0.5, 'coat': 1.0},
    'grass': {'roughness': 0.9, 'metallic': 0.0, 'scale': 12.0, 'bump': 0.8},
    'ground': {'roughness': 0.9, 'metallic': 0.0, 'scale': 2.0, 'bump': 0.4},
    'water': {'roughness': 0.03, 'metallic': 0.0, 'transmission': 0.9, 'ior': 1.33, 'scale': 1.5, 'bump': 0.15},
    'foliage': {'roughness': 0.6, 'metallic': 0.0, 'subsurface': 0.25, 'scale': 8.0},
    'skin': {'roughness': 0.5, 'metallic': 0.0, 'subsurface': 0.2},
    'emission': {'roughness': 0.5, 'metallic': 0.0, 'emission': 5.0},
    'paper': {'roughness': 0.8, 'metallic': 0.0},
    'clay': {'roughness': 0.9, 'metallic': 0.0, 'color': '#e9e6e1'},
}

FALLBACK_COLOR = '#c9c9c9'

# Names that say what a part is made of. English is matched on word boundaries,
# Chinese as plain substrings; the first kind whose words match wins.
NAME_KINDS = [
    ('water', ('water', 'river', 'lake', 'sea', 'pond', 'pool', 'ocean', 'waterfall', '水', '河', '湖', '海', '池', '瀑布')),
    ('glass', ('glass', 'window', 'lens', 'glazing', '玻璃', '窗', '镜片')),
    ('emission', ('lamp', 'bulb', 'light', 'led', 'neon', 'screen', 'glow', 'lantern', '灯', '屏幕', '发光', '霓虹')),
    ('grass', ('grass', 'lawn', 'meadow', 'turf', '草', '草地', '草坪')),
    ('foliage', ('leaf', 'leaves', 'foliage', 'tree', 'bush', 'shrub', 'plant', 'flower', 'canopy', 'hedge',
                 '树', '叶', '灌木', '植物', '花', '树冠')),
    ('wood', ('wood', 'wooden', 'timber', 'plank', 'oak', 'walnut', 'pine', 'birch', 'plywood', 'bark', 'log',
              '木', '木板', '树干', '原木')),
    ('marble', ('marble', 'granite', '大理石', '花岗岩')),
    ('brick', ('brick', 'brickwork', '砖')),
    ('concrete', ('concrete', 'cement', 'asphalt', '混凝土', '水泥', '沥青')),
    ('stone', ('stone', 'rock', 'boulder', 'cliff', 'pebble', 'slate', '石', '岩石', '石头', '悬崖')),
    ('paving', ('paving', 'pavement', 'sidewalk', 'path', 'pavement', '铺地', '人行道', '小路')),
    ('ground', ('ground', 'terrain', 'soil', 'dirt', 'sand', 'mud', '地面', '地形', '土', '沙', '泥')),
    ('leather', ('leather', 'suede', '皮', '皮革')),
    ('fabric', ('fabric', 'cloth', 'cushion', 'pillow', 'sofa', 'couch', 'curtain', 'rug', 'carpet', 'blanket',
                'mattress', 'towel', 'upholstery', '布', '垫', '抱枕', '沙发', '窗帘', '地毯', '毯', '床垫')),
    ('ceramic', ('ceramic', 'porcelain', 'cup', 'mug', 'plate', 'bowl', 'vase', 'teapot', 'tile', 'pottery',
                 '陶瓷', '瓷', '杯', '碗', '盘', '花瓶', '壶', '瓷砖')),
    ('gold', ('gold', 'brass', 'bronze', 'copper', '金', '铜', '黄铜')),
    ('chrome', ('chrome', 'mirror', 'silver', '镀铬', '镜', '银')),
    ('brushed_metal', ('brushed', 'aluminium', 'aluminum', 'stainless', '拉丝', '铝', '不锈钢')),
    ('metal', ('metal', 'steel', 'iron', 'pipe', 'rod', 'rail', 'railing', 'pole', 'bar', 'bracket', 'bolt', 'screw',
               'nut', 'gear', 'chain', 'wire', 'frame', 'handle', 'hinge', '金属', '钢', '铁', '管', '杆', '栏杆',
               '螺丝', '齿轮', '链条', '把手', '合页')),
    ('rubber', ('rubber', 'tire', 'tyre', 'gasket', '橡胶', '轮胎', '垫圈')),
    ('carpaint', ('car', 'truck', 'bus', 'vehicle', 'hood', 'bumper', 'fender', '车', '车身', '引擎盖', '保险杠')),
    ('skin', ('skin', 'face', 'hand', 'arm', 'leg', 'head', 'torso', '皮肤', '脸', '手', '头', '躯干')),
    ('paper', ('paper', 'book', 'card', 'cardboard', '纸', '书', '纸板')),
    ('clay', ('clay', 'plaster', 'gypsum', '黏土', '石膏')),
    ('plastic', ('plastic', 'toy', 'phone', 'keyboard', 'mouse', 'laptop', 'remote', 'speaker', 'headphone',
                 '塑料', '玩具', '手机', '键盘', '鼠标', '音箱', '耳机')),
    # Parts of furniture say what they are, not what they are made of: the colour decides.
    ('_furniture', ('table', 'desk', 'chair', 'stool', 'bench', 'shelf', 'bookcase', 'cabinet', 'wardrobe', 'bed',
                    'dresser', 'nightstand', 'top', 'seat', 'back', 'backrest', 'panel', 'board', 'drawer', 'door',
                    '桌', '书桌', '椅', '凳', '长凳', '书架', '柜', '衣柜', '床', '桌面', '座', '靠背', '板', '抽屉', '门')),
]

# Kinds a furniture part may be, by colour family.
FURNITURE_BY_COLOR = {'warm': 'wood', 'grey': 'metal', 'dark': 'metal', 'white': 'plastic'}

_HEX = None


def rgb(value) -> np.ndarray:
    """'#rrggbb' or an (r, g, b) sequence to a float triple in 0..1."""
    global _HEX
    if isinstance(value, str):
        if _HEX is None:
            import re
            _HEX = re.compile(r'^#?([0-9a-fA-F]{6})$')
        match = _HEX.match(value.strip())
        if match is None:
            raise ValueError(f'colour must be #rrggbb, got {value!r}')
        digits = match.group(1)
        return np.array([int(digits[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        raise ValueError('colour needs three components')
    return np.clip(arr[:3], 0.0, 1.0)


def hex_color(c) -> str:
    return '#%02x%02x%02x' % tuple(int(round(float(x) * 255)) for x in np.clip(np.asarray(c, dtype=np.float64).reshape(3), 0, 1))


def color_family(c) -> str:
    """'warm' (wood-like browns and tans), 'grey', 'dark', 'white' or 'chromatic'."""
    c = np.asarray(c, dtype=np.float64).reshape(3)
    mx, mn = float(c.max()), float(c.min())
    d = mx - mn
    if d < 0.08:
        if mx < 0.22:
            return 'dark'
        return 'white' if mx > 0.8 else 'grey'
    r, g, b = (float(x) for x in c)
    if r >= g >= b:
        hue = (60.0 * (g - b) / d) % 360.0
        sat = d / mx
        if 12.0 <= hue <= 48.0 and 0.2 <= sat <= 0.85 and 0.18 <= mx <= 0.9:
            return 'warm'
    return 'chromatic'


def matches(name: str, words) -> bool:
    """Whether a name contains one of the words (English on word boundaries, Chinese anywhere)."""
    lowered = str(name or '').lower()
    parts = {p for p in ''.join(ch if ch.isalnum() else ' ' for ch in lowered).split() if p}
    for word in words:
        if word.isascii():
            if word in parts:
                return True
        elif word in lowered:
            return True
    return False


def guess(name: str, color=None) -> tuple[str, str]:
    """Guess a material kind for a part and say why."""
    for kind, words in NAME_KINDS:
        if not matches(name, words):
            continue
        if kind == '_furniture':
            family = color_family(color) if color is not None else 'chromatic'
            chosen = FURNITURE_BY_COLOR.get(family)
            if chosen is not None:
                return chosen, f'the name "{name}" is a furniture part and its colour is {family}'
            if color is None:
                return 'wood', f'the name "{name}" is a furniture part with no colour, so wood is assumed'
            return 'plastic', f'the name "{name}" is a furniture part with no telling colour'
        return kind, f'the name "{name}" suggests {kind}'
    if color is not None:
        family = color_family(color)
        if family == 'warm':
            return 'wood', 'its brown tone suggests wood'
        if family == 'dark':
            return 'rubber', 'it is near black'
        if family == 'white':
            return 'ceramic', 'it is near white'
    return 'plastic', 'nothing about it suggests a particular material'


def normalize(spec: dict) -> dict:
    """Return a complete material dict: defaults of its kind filled in, values checked."""
    name = str(spec.get('name') or 'material')
    kind = str(spec.get('kind') or 'plastic').lower()
    if kind not in KINDS:
        raise ValueError(f'unknown material kind {kind!r}; choose from {", ".join(sorted(KINDS))}')
    defaults = KINDS[kind]
    # A material declared without a colour takes the colour of each mesh that uses it.
    given = spec.get('color')
    color = [float(x) for x in rgb(given)] if given is not None else list(rgb(defaults.get('color', FALLBACK_COLOR)))
    out = {
        'name': name,
        'kind': kind,
        'color': color,
        'color_given': given is not None,
        'roughness': float(spec.get('roughness', defaults.get('roughness', 0.5))),
        'metallic': float(spec.get('metallic', defaults.get('metallic', 0.0))),
        'scale': float(spec['scale']) if spec.get('scale') is not None
        else float(spec.get('scale', defaults.get('scale', 1.0))),
        'bump': float(spec.get('bump', defaults.get('bump', 0.0))),
        'coat': float(spec.get('coat', defaults.get('coat', 0.0))),
        'sheen': float(spec.get('sheen', defaults.get('sheen', 0.0))),
        'subsurface': float(spec.get('subsurface', defaults.get('subsurface', 0.0))),
        'transmission': float(spec.get('transmission', defaults.get('transmission', 0.0))),
        'ior': float(spec.get('ior', defaults.get('ior', 1.45))),
        'emission': float(spec.get('emission', defaults.get('emission', 0.0))),
        'texture': spec.get('texture') or None,
        'grain': str(spec.get('grain', 'auto')),
    }
    if out['texture'] is not None:
        out['texture'] = str(out['texture'])
    emission_color = spec.get('emission_color')
    out['emission_color'] = [float(x) for x in rgb(emission_color)] if emission_color is not None else list(out['color'])
    if spec.get('fade'):
        out['fade'] = str(spec['fade'])
    if spec.get('note'):
        out['note'] = str(spec['note'])
    return out


def kind_lines() -> list[str]:
    """One line per kind, for a report."""
    return [f'{kind}: roughness {values.get("roughness", 0.5)}, metallic {values.get("metallic", 0.0)}'
            for kind, values in KINDS.items()]
