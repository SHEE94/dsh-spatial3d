"""Look presets and automatic style selection.

Pure data and rules, importable from Blender's Python as well as the host
Python. A style is a recipe the finish stage follows: what the world looks
like, where the lights go, what the model stands on, how the camera frames it
and how the frame is finished. Which style a scene gets is decided from what
the scene is about (object names, materials, size, environment), so different
subjects come out in different looks instead of one white model.
"""
from __future__ import annotations

DEFAULT_STYLE = 'studio'
WHITEBOX_STYLE = 'clay'

STYLES = {
    'studio': {
        'label': 'Studio product shot',
        'summary': 'Soft three-point lighting on a seamless backdrop; suits objects, furniture and products.',
        'world': {'kind': 'studio', 'color': '#dfe4ea', 'strength': 0.35},
        'lights': [
            {'role': 'key', 'type': 'AREA', 'azimuth': -45, 'elevation': 48, 'energy': 200, 'size': 1.2, 'color': '#fff1e0'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 60, 'elevation': 24, 'energy': 45, 'size': 4.0, 'color': '#dbe7ff'},
            {'role': 'rim', 'type': 'AREA', 'azimuth': 160, 'elevation': 45, 'energy': 170, 'size': 0.8, 'color': '#ffffff'},
        ],
        'backdrop': {'kind': 'cyc', 'color': '#ebe7e1', 'roughness': 0.65},
        'camera': {'fov': 30, 'azimuth': -34, 'elevation': 14, 'margin': 1.35, 'blur': 4.5},
        'render': {'samples': 160, 'exposure': 0.0, 'look': 'AgX - Medium High Contrast', 'bloom': 0.12,
                   'vignette': 0.22, 'grain': 0.006, 'saturation': 1.0, 'target': 0.45},
    },
    'interior': {
        'label': 'Warm interior',
        'summary': 'Window-like warm key light in a simple room corner with a wooden floor; suits furniture and home scenes.',
        'world': {'kind': 'interior', 'color': '#f1e2cf', 'strength': 0.25},
        'lights': [
            {'role': 'key', 'type': 'AREA', 'azimuth': -68, 'elevation': 38, 'energy': 300, 'size': 2.2, 'color': '#ffe0b8'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 45, 'elevation': 18, 'energy': 50, 'size': 4.5, 'color': '#fff0dc'},
            {'role': 'rim', 'type': 'AREA', 'azimuth': 155, 'elevation': 42, 'energy': 110, 'size': 1.2, 'color': '#ffffff'},
        ],
        'backdrop': {'kind': 'room', 'floor': 'wood', 'wall': '#efe6da', 'floor_color': '#9a6b45'},
        'camera': {'fov': 36, 'azimuth': -30, 'elevation': 11, 'margin': 1.5, 'blur': 3.5},
        'render': {'samples': 192, 'exposure': 0.0, 'look': 'AgX - Base Contrast', 'bloom': 0.2,
                   'vignette': 0.3, 'grain': 0.007, 'saturation': 1.03, 'target': 0.45},
    },
    'architectural': {
        'label': 'Daylight architecture',
        'summary': 'Physical sky and sun on a paved ground with a long lens; suits buildings and large structures.',
        'world': {'kind': 'sky', 'sun_elevation': 36, 'sun_rotation': -55, 'strength': 0.9},
        'lights': [
            {'role': 'key', 'type': 'SUN', 'azimuth': -55, 'elevation': 34, 'energy': 4.2, 'angle': 1.5, 'color': '#fff2dc'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 40, 'elevation': 25, 'energy': 40, 'size': 12.0, 'color': '#d6e4f5'},
        ],
        'backdrop': {'kind': 'ground', 'material': 'ground', 'color': '#b9b4ab', 'fade': '#bcd6f0', 'scale': 0.35},
        'camera': {'fov': 32, 'azimuth': -38, 'elevation': 4, 'margin': 1.5, 'blur': 0.0},
        'render': {'samples': 192, 'exposure': 0.0, 'look': 'AgX - Medium High Contrast', 'bloom': 0.1,
                   'vignette': 0.2, 'grain': 0.005, 'saturation': 1.0, 'target': 0.5},
    },
    'nature': {
        'label': 'Golden-hour landscape',
        'summary': 'Low warm sun, physical sky and a grassy ground; suits terrain, plants, rocks and outdoor scenes.',
        'world': {'kind': 'sky', 'sun_elevation': 22, 'sun_rotation': -70, 'strength': 0.9,
                  'horizon': '#ffc887', 'zenith': '#4a7ab5'},
        'lights': [
            {'role': 'key', 'type': 'SUN', 'azimuth': -70, 'elevation': 22, 'energy': 4.5, 'angle': 3.0, 'color': '#ffd9b0'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 20, 'elevation': 28, 'energy': 55, 'size': 12.0, 'color': '#cfe0ff'},
            {'role': 'rim', 'type': 'AREA', 'azimuth': 145, 'elevation': 32, 'energy': 90, 'size': 8.0, 'color': '#ffe6c0'},
        ],
        'backdrop': {'kind': 'ground', 'material': 'grass', 'color': '#5f8a4a', 'fade': '#ffc887', 'scale': 0.6},
        'camera': {'fov': 33, 'azimuth': -28, 'elevation': 6, 'margin': 1.45, 'blur': 2.0},
        'render': {'samples': 192, 'exposure': 0.45, 'look': 'AgX - Punchy', 'bloom': 0.3,
                   'vignette': 0.3, 'grain': 0.007, 'saturation': 1.15, 'target': 0.42},
    },
    'character': {
        'label': 'Character portrait',
        'summary': 'Key, fill and a strong rim on a dark backdrop; suits characters, creatures, figures and statues.',
        'world': {'kind': 'studio', 'color': '#3b4048', 'strength': 0.2},
        'lights': [
            {'role': 'key', 'type': 'AREA', 'azimuth': -40, 'elevation': 40, 'energy': 220, 'size': 1.2, 'color': '#fff0e0'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 55, 'elevation': 10, 'energy': 40, 'size': 3.0, 'color': '#cfe0ff'},
            {'role': 'rim', 'type': 'AREA', 'azimuth': 150, 'elevation': 45, 'energy': 280, 'size': 0.8, 'color': '#ffffff'},
            {'role': 'top', 'type': 'AREA', 'azimuth': 5, 'elevation': 72, 'energy': 70, 'size': 3.0, 'color': '#fff6ec'},
        ],
        'backdrop': {'kind': 'cyc', 'color': '#30343a', 'roughness': 0.7},
        'camera': {'fov': 28, 'azimuth': -22, 'elevation': 8, 'margin': 1.4, 'blur': 5.0},
        'render': {'samples': 192, 'exposure': 0.0, 'look': 'AgX - High Contrast', 'bloom': 0.2,
                   'vignette': 0.35, 'grain': 0.007, 'saturation': 1.0, 'target': 0.42},
    },
    'vehicle': {
        'label': 'Showroom',
        'summary': 'Large overhead softbox on a dark reflective floor; suits cars, vehicles and machines.',
        'world': {'kind': 'studio', 'color': '#cdd5de', 'strength': 0.3},
        'lights': [
            {'role': 'key', 'type': 'AREA', 'azimuth': -28, 'elevation': 52, 'energy': 280, 'size': 3.0, 'color': '#ffffff'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 70, 'elevation': 15, 'energy': 60, 'size': 3.0, 'color': '#dde8ff'},
            {'role': 'rim', 'type': 'AREA', 'azimuth': 160, 'elevation': 30, 'energy': 220, 'size': 1.2, 'color': '#ffffff'},
        ],
        'backdrop': {'kind': 'cyc', 'color': '#23262b', 'roughness': 0.18},
        'camera': {'fov': 28, 'azimuth': -38, 'elevation': 8, 'margin': 1.45, 'blur': 2.5},
        'render': {'samples': 192, 'exposure': 0.0, 'look': 'AgX - Medium High Contrast', 'bloom': 0.15,
                   'vignette': 0.3, 'grain': 0.006, 'saturation': 1.0, 'target': 0.38},
    },
    'stylized': {
        'label': 'Soft toy-like',
        'summary': 'Bright, soft shadows on a pastel backdrop with a little extra colour; suits toys, games and playful scenes.',
        'world': {'kind': 'studio', 'color': '#fff3e4', 'strength': 0.7},
        'lights': [
            {'role': 'key', 'type': 'SUN', 'azimuth': -40, 'elevation': 55, 'energy': 2.2, 'angle': 9.0, 'color': '#fff6ea'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 45, 'elevation': 30, 'energy': 50, 'size': 5.0, 'color': '#ffffff'},
        ],
        'backdrop': {'kind': 'cyc', 'color': '#ffe7d2', 'roughness': 0.8},
        'camera': {'fov': 28, 'azimuth': -32, 'elevation': 20, 'margin': 1.4, 'blur': 3.0},
        'render': {'samples': 128, 'exposure': 0.0, 'look': 'AgX - Punchy', 'bloom': 0.2,
                   'vignette': 0.1, 'grain': 0.004, 'saturation': 1.12, 'target': 0.55},
    },
    'night': {
        'label': 'Night scene',
        'summary': 'Dark blue ambience with cool moonlight and glowing accents; suits night scenes and anything that glows.',
        'world': {'kind': 'night', 'color': '#101a30', 'strength': 0.12},
        'lights': [
            {'role': 'key', 'type': 'AREA', 'azimuth': -50, 'elevation': 60, 'energy': 40, 'size': 1.5, 'color': '#a9c4ff'},
            {'role': 'rim', 'type': 'AREA', 'azimuth': 150, 'elevation': 25, 'energy': 140, 'size': 1.0, 'color': '#6fa8ff'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': -20, 'elevation': 8, 'energy': 25, 'size': 2.0, 'color': '#ffb066'},
        ],
        'backdrop': {'kind': 'cyc', 'color': '#14171c', 'roughness': 0.35},
        'camera': {'fov': 33, 'azimuth': -32, 'elevation': 11, 'margin': 1.5, 'blur': 3.5},
        'render': {'samples': 256, 'exposure': 0.4, 'look': 'AgX - High Contrast', 'bloom': 0.5,
                   'vignette': 0.4, 'grain': 0.01, 'saturation': 1.0, 'target': 0.22},
    },
    'landscape': {
        'label': 'Clear day landscape',
        'summary': 'A bright sky and a clean sun over open country; suits mountains, grassland, desert and coastline scenes.',
        'world': {'kind': 'sky', 'sun_elevation': 32, 'sun_rotation': -50, 'strength': 1.15,
                  'horizon': '#dce9f5', 'zenith': '#3f7fd0'},
        'lights': [
            {'role': 'key', 'type': 'SUN', 'azimuth': -50, 'elevation': 32, 'energy': 4.2, 'angle': 1.6, 'color': '#fff6e8'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 30, 'elevation': 22, 'energy': 70, 'size': 14.0, 'color': '#dce9ff'},
            {'role': 'rim', 'type': 'AREA', 'azimuth': 145, 'elevation': 30, 'energy': 110, 'size': 10.0, 'color': '#ffeccf'},
        ],
        'backdrop': {'kind': 'ground', 'material': 'grass', 'color': '#6d8f56', 'fade': '#dce9f5', 'scale': 0.6},
        'camera': {'fov': 33, 'azimuth': -28, 'elevation': 6, 'margin': 1.14, 'blur': 2.0},
        'render': {'samples': 192, 'exposure': 0.35, 'look': 'AgX - Medium High Contrast', 'bloom': 0.2,
                   'vignette': 0.25, 'grain': 0.006, 'saturation': 1.1, 'target': 0.45},
    },
    'space': {
        'label': 'Deep space',
        'summary': 'One hard sun on a dark void with a cold blue rim; suits planets, orbits and anything floating in space.',
        'world': {'kind': 'night', 'color': '#070a16', 'strength': 0.08},
        'lights': [
            {'role': 'key', 'type': 'SUN', 'azimuth': -40, 'elevation': 30, 'energy': 6.0, 'angle': 2.0, 'color': '#fff4e2'},
            {'role': 'rim', 'type': 'AREA', 'azimuth': 150, 'elevation': 20, 'energy': 90, 'size': 6.0, 'color': '#7fb4ff'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 20, 'elevation': 12, 'energy': 30, 'size': 8.0, 'color': '#3a5f9a'},
        ],
        'backdrop': {'kind': 'cyc', 'color': '#080b16', 'roughness': 0.4},
        'camera': {'fov': 34, 'azimuth': -28, 'elevation': 10, 'margin': 1.06, 'blur': 3.0},
        'render': {'samples': 256, 'exposure': 0.35, 'look': 'AgX - High Contrast', 'bloom': 0.6,
                   'vignette': 0.45, 'grain': 0.008, 'saturation': 1.05, 'target': 0.25},
    },
    'game': {
        'label': 'Playable level',
        'summary': 'Bright sun, punchy colours and a clear blue sky; suits game levels and playable scenes.',
        'world': {'kind': 'sky', 'sun_elevation': 40, 'sun_rotation': -40, 'strength': 1.0,
                  'horizon': '#cfe6ff', 'zenith': '#3f7fd0'},
        'lights': [
            {'role': 'key', 'type': 'SUN', 'azimuth': -40, 'elevation': 48, 'energy': 3.0, 'angle': 8.0, 'color': '#fff6ea'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 50, 'elevation': 28, 'energy': 70, 'size': 6.0, 'color': '#ffffff'},
            {'role': 'rim', 'type': 'AREA', 'azimuth': 150, 'elevation': 32, 'energy': 90, 'size': 6.0, 'color': '#ffe9c4'},
        ],
        'backdrop': {'kind': 'cyc', 'color': '#dceaff', 'roughness': 0.75},
        'camera': {'fov': 34, 'azimuth': -35, 'elevation': 14, 'margin': 1.20, 'blur': 2.5},
        'render': {'samples': 160, 'exposure': 0.1, 'look': 'AgX - Punchy', 'bloom': 0.25,
                   'vignette': 0.18, 'grain': 0.004, 'saturation': 1.2, 'target': 0.5},
    },
    'clay': {
        'label': 'White model',
        'summary': 'Matte white clay under neutral light; only used when a white model is asked for.',
        'world': {'kind': 'studio', 'color': '#ffffff', 'strength': 0.5},
        'lights': [
            {'role': 'key', 'type': 'AREA', 'azimuth': -45, 'elevation': 50, 'energy': 200, 'size': 2.0, 'color': '#ffffff'},
            {'role': 'fill', 'type': 'AREA', 'azimuth': 60, 'elevation': 20, 'energy': 70, 'size': 4.0, 'color': '#ffffff'},
        ],
        'backdrop': {'kind': 'cyc', 'color': '#f0f0f0', 'roughness': 0.8},
        'camera': {'fov': 35, 'azimuth': -30, 'elevation': 18, 'margin': 1.4, 'blur': 0.0},
        'render': {'samples': 128, 'exposure': 0.0, 'look': 'AgX - Base Contrast', 'bloom': 0.0,
                   'vignette': 0.1, 'grain': 0.0, 'saturation': 1.0, 'target': 0.65},
        'override_material': 'clay',
    },
}

# Words in object names that say what a scene is about. English is matched on word
# boundaries, Chinese as plain substrings.
SUBJECTS = {
    'interior': ('chair', 'table', 'sofa', 'couch', 'desk', 'lamp', 'shelf', 'bookcase', 'bed', 'cabinet', 'stool',
                 'bench', 'wardrobe', 'rug', 'carpet', 'furniture', 'dresser', 'armchair', 'dining', 'kitchen',
                 '桌', '椅', '沙发', '柜', '床', '灯', '凳', '书架', '家具', '餐桌', '茶几'),
    'architectural': ('house', 'building', 'tower', 'bridge', 'wall', 'roof', 'door', 'window', 'room', 'villa',
                      'pavilion', 'temple', 'cathedral', 'stadium', 'skyscraper', 'apartment', 'facade', 'arch',
                      '建筑', '房', '楼', '塔', '桥', '墙', '屋顶', '门', '窗', '殿', '亭'),
    'nature': ('tree', 'rock', 'mountain', 'terrain', 'hill', 'river', 'lake', 'flower', 'grass', 'forest', 'island',
               'cliff', 'beach', 'bush', 'plant', 'leaf', 'leaves', 'trunk', 'pine', 'spruce', 'fir', 'moss',
               'boulder', 'valley', 'waterfall', 'cloud', 'woodland', 'meadow', 'cabin',
               '树', '石', '山', '地形', '河', '湖', '花', '草', '森林', '岛', '悬崖', '沙滩', '云', '叶', '林', '小屋'),
    'character': ('character', 'robot', 'figure', 'human', 'man', 'woman', 'girl', 'boy', 'animal', 'cat', 'dog',
                  'dragon', 'creature', 'monster', 'statue', 'doll', 'knight', 'wizard', 'hero', 'bust', 'avatar',
                  '角色', '人', '机器人', '动物', '猫', '狗', '龙', '雕像', '玩偶', '英雄'),
    'vehicle': ('car', 'truck', 'bus', 'bike', 'bicycle', 'motorcycle', 'plane', 'aircraft', 'ship', 'boat', 'train',
                'spaceship', 'rocket', 'helicopter', 'scooter', 'tank', 'drone',
                '车', '船', '飞机', '火箭', '列车', '摩托', '无人机'),
    'product': ('bottle', 'cup', 'mug', 'glass', 'box', 'phone', 'watch', 'camera', 'speaker', 'headphone', 'laptop',
                'keyboard', 'shoe', 'bag', 'perfume', 'cosmetic', 'jewelry', 'ring', 'vase', 'bowl', 'plate', 'teapot',
                'vessel', 'jar', 'can', 'gadget', 'device', 'earbud',
                '瓶', '杯', '盒', '手机', '手表', '相机', '音箱', '耳机', '鞋', '包', '香水', '首饰', '花瓶', '碗', '盘', '壶'),
    'stylized': ('toy', 'game', 'lowpoly', 'low-poly', 'cartoon', 'candy', 'playful', 'cute', 'block', 'brick',
                 '玩具', '游戏', '卡通', '积木', '糖果'),
    'space': ('planet', 'star', 'galaxy', 'nebula', 'orbit', 'satellite', 'moon', 'crater',
              'asteroid', 'celestial', 'universe', 'cosmos', 'ring', 'lighthouse',
              '星球', '星空', '宇宙', '银河', '月球', '卫星', '陨石', '星环', '灯塔', '星星'),
    'game': ('coin', 'checkpoint', 'platform', 'portal', 'spawn', 'level', 'flag', 'banner',
             'crate', 'powerup', 'coin', '金币', '关卡', '平台', '传送', '存档点', '旗', '道具'),
}

# Material kinds that point at a subject when names say nothing.
MATERIAL_SUBJECTS = {
    'nature': ('grass', 'ground', 'foliage', 'water'),
    'vehicle': ('carpaint',),
    'interior': ('fabric', 'leather', 'wood'),
    'product': ('glass', 'ceramic', 'chrome', 'gold'),
}

ENVIRONMENT_STYLES = {'night': 'night', 'sunset': 'nature', 'sunrise': 'nature', 'overcast': 'architectural',
                      'interior': 'interior', 'studio': 'studio', 'sky': 'architectural',
                      'space': 'space', 'void': 'space', 'game': 'game'}

GENERIC_NAMES = ('cube', 'box', 'mesh', 'object', 'part', 'item', 'shape', 'solid', 'body', 'piece', 'untitled',
                 'node', 'geometry', 'model', 'scene')

# Subjects that share a style: a product (cup, plate, vase) is shot in the studio look.
SUBJECT_STYLES = {'product': 'studio'}


def _matches(name: str, words) -> bool:
    lowered = name.lower()
    parts = [p for p in ''.join(c if c.isalnum() else ' ' for c in lowered).split() if p]
    for word in words:
        if word.isascii():
            if word in parts or (len(word) > 4 and word in lowered):
                return True
        elif word in lowered:
            return True
    return False


def choose_style(names, areas=None, size=None, materials=None, environment=None, hint=None):
    """Pick a style for a scene and say why.

    ``names`` are object names, ``areas`` their surface areas (for weighting),
    ``size`` the scene's bounding size, ``materials`` the material kinds in use,
    ``environment`` the environment the scene asks for and ``hint`` an explicit
    style ('auto' or None means choose).
    """
    if hint not in (None, '', 'auto') and hint in STYLES:
        return hint, [f'the scene asks for the "{hint}" style']
    names = [str(n or '') for n in names]
    areas = [float(a) for a in (areas if areas is not None else [1.0] * len(names))]
    total = sum(areas) or 1.0
    reasons = []

    scores = {}
    for subject, words in SUBJECTS.items():
        weight = sum(a for n, a in zip(names, areas) if _matches(n, words)) / total
        if weight > 0:
            scores[subject] = weight
            hits = sorted({n for n in names if _matches(n, words)})[:3]
            reasons.append(f'{subject}: {100 * weight:.0f}% of the surface is named like {", ".join(hits)}')

    kinds = [str(k) for k in (materials or [])]
    for subject, kinds_for in MATERIAL_SUBJECTS.items():
        if any(k in kinds_for for k in kinds):
            scores[subject] = scores.get(subject, 0.0) + 0.25
            reasons.append(f'{subject}: the scene uses {" or ".join(sorted(set(k for k in kinds if k in kinds_for)))} material')

    if scores:
        best = max(scores, key=lambda s: scores[s])
        if scores[best] >= 0.15:
            why = [r for r in reasons if r.startswith(best + ':')]
            return SUBJECT_STYLES.get(best, best), why or [f'{best} fits the scene best']

    env = str(environment or '').lower()
    if env in ENVIRONMENT_STYLES:
        return ENVIRONMENT_STYLES[env], [f'the scene asks for a "{env}" environment']

    largest = max(size) if size is not None and len(size) else 0.0
    generic = all(_matches(n, GENERIC_NAMES) or n == '' for n in names) if names else True
    if largest > 6.0:
        return 'architectural', [f'the scene is {largest:.0f} units across, which reads as a structure or a site']
    if generic:
        return DEFAULT_STYLE, ['the objects have no recognisable subject, so a neutral studio look is used']
    return DEFAULT_STYLE, ['no subject stood out, so a neutral studio look is used']


def style_lines() -> list[str]:
    """One line per style, for a report."""
    return [f'{key}: {value["summary"]}' for key, value in STYLES.items()]
