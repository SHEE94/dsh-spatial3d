"""Turning a one-line request into a scene plan, and then placing the parts by contact.

A request for "a mountain" is not a request for one triangle. It is a request for a
mountain: peaks, ridge rock, pines, shrubs, grass, wildflowers, a stream, maybe a
waterfall, birds in the air, a fallen log, mushrooms under the trees, stones at the
water's edge. This module is that list of what goes with what, the written plan that
comes out of it, and the two things that make the plan stick:

  * ``settle``  - takes the exact surface distances the engine already measures and
    moves the parts that were meant to join by exactly the vector that closes the gap;
  * ``review``  - looks at a built scene from above, below and all four sides and says
    what is left hanging, what cuts into what, where a seam is still open, and which
    parts are out of proportion to the rest.

Nothing here guesses from a string of coordinates: every "is it connected?" question is
answered by the triangles themselves (``distances.measure`` / ``relations.placement``).
"""
from __future__ import annotations

import math

import numpy as np

from . import kit as k
from .scenes import surface_height

__all__ = ['ELEMENTS', 'THEMES', 'decompose', 'plan_text', 'settle', 'review', 'review_text']


# -- what a scene is made of ---------------------------------------------------------

# One entry per kind of thing that can turn up in a scene. ``layer`` says when it
# comes into the plan, ``support`` where it has to stand, ``match`` how its parts are
# usually named (used to count what was actually built), and ``size`` the share of the
# scene's longest side a sane one takes.
ELEMENTS: dict[str, dict] = {
    'peak': {
        'label': '主峰', 'layer': 'skeleton', 'support': 'terrain',
        'why': '山的主角：几座有峰顶的主峰，先把轮廓立起来，别让山只是一块起伏的板',
        'count': (1, 5), 'match': ('peak', 'summit', 'mountain_ground', 'snowcap'), 'size': (0.2, 1.0)},
    'distant_ridge': {
        'label': '远山', 'layer': 'skeleton', 'support': 'terrain',
        'why': '主峰后面再压一层更矮更淡的山影，画面立刻有纵深',
        'count': (0, 3), 'match': ('ridge', 'distant', 'far'), 'size': (0.1, 0.6)},
    'ridge_rock': {
        'label': '山脊裸岩', 'layer': 'middle', 'support': 'terrain',
        'why': '山脊上的裸岩，给圆滑的山体一个硬转折，光才咬得住',
        'count': (4, 12), 'match': ('boulder', 'rock', 'stone', 'cliff'), 'size': (0.01, 0.12)},
    'pine': {
        'label': '松树', 'layer': 'middle', 'support': 'terrain',
        'why': '山坡上的针叶林，山的「活气」多半来自这里，大小要分出阶梯',
        'count': (8, 26), 'match': ('pine', 'fir', 'spruce', 'conifer'), 'size': (0.05, 0.25)},
    'broadleaf': {
        'label': '阔叶树', 'layer': 'middle', 'support': 'terrain',
        'why': '山脚的阔叶树，树冠圆钝，比松树柔和，和针叶林混种才不像种出来的',
        'count': (2, 8), 'match': ('tree', 'broadleaf', 'oak', 'maple'), 'size': (0.05, 0.3)},
    'bush': {
        'label': '灌木', 'layer': 'detail', 'support': 'terrain',
        'why': '树下的低层植被，把树脚和地面之间的空洞填掉',
        'count': (3, 10), 'match': ('bush', 'shrub'), 'size': (0.01, 0.08)},
    'grass': {
        'label': '草丛', 'layer': 'detail', 'support': 'terrain',
        'why': '近景的草簇，给画面一个尺度参照，也遮住地面的空白',
        'count': (8, 30), 'match': ('grass', 'tuft'), 'size': (0.005, 0.05)},
    'wildflower': {
        'label': '野花', 'layer': 'detail', 'support': 'terrain',
        'why': '一点亮色，就是「鸟语花香」里的花香：成簇出现，不要匀匀地撒',
        'count': (4, 16), 'match': ('flower', 'bloom', 'wildflower'), 'size': (0.002, 0.03)},
    'stream': {
        'label': '溪流', 'layer': 'middle', 'support': 'terrain',
        'why': '沿谷底走的活水，把视线带进山里去，也是全画面的冷色对比',
        'count': (0, 2), 'match': ('water', 'river', 'stream', 'pond', 'brook'), 'size': (0.02, 1.0)},
    'waterfall': {
        'label': '瀑布', 'layer': 'detail', 'support': 'terrain',
        'why': '山崖上的落差，画面里最响的一个细节，没有它山就是静的',
        'count': (0, 1), 'match': ('fall', 'waterfall', 'cascade'), 'size': (0.05, 0.4)},
    'bird': {
        'label': '飞鸟', 'layer': 'detail', 'support': 'sky',
        'why': '空中必须有东西，画面才不是死物；两三只疏疏地飞，最忌排成一行',
        'count': (0, 6), 'match': ('bird', 'raven', 'hawk', 'swallow'), 'size': (0.005, 0.04)},
    'log': {
        'label': '倒木枯枝', 'layer': 'detail', 'support': 'terrain',
        'why': '地上的老木头，添一点时间感；横着放，别竖得像根旗杆',
        'count': (0, 3), 'match': ('log', 'branch', 'driftwood'), 'size': (0.01, 0.12)},
    'mushroom': {
        'label': '蘑菇', 'layer': 'detail', 'support': 'terrain',
        'why': '树根下的小东西，凑近看有惊喜，也让镜头有前景',
        'count': (0, 6), 'match': ('mushroom', 'toadstool'), 'size': (0.002, 0.02)},
    'shore_stone': {
        'label': '水边石', 'layer': 'detail', 'support': 'terrain',
        'why': '水和陆地的交界要有东西交代，石头是天然的过渡',
        'count': (4, 14), 'match': ('shore_stone', 'stone', 'pebble', 'rock'), 'size': (0.005, 0.05)},
    'dune': {
        'label': '沙丘', 'layer': 'skeleton', 'support': 'terrain',
        'why': '沙丘要有脊线和背风的缓面，一眼看出是沙不是土',
        'count': (1, 9), 'match': ('dune', 'sand', 'desert'), 'size': (0.1, 1.0)},
    'cactus': {
        'label': '仙人掌', 'layer': 'middle', 'support': 'terrain',
        'why': '沙漠的主角植物，要有柱身和弯的手臂才像',
        'count': (2, 10), 'match': ('cactus', 'cacti'), 'size': (0.02, 0.15)},
    'dead_tree': {
        'label': '枯树', 'layer': 'middle', 'support': 'terrain',
        'why': '枯树的颜色比沙暗，给沙漠一点结构',
        'count': (0, 4), 'match': ('dead', 'dry_tree', 'trunk'), 'size': (0.02, 0.15)},
    'reef': {
        'label': '礁石', 'layer': 'middle', 'support': 'terrain',
        'why': '露在水面上的礁石，让海有骨头',
        'count': (2, 10), 'match': ('reef', 'rock', 'boulder'), 'size': (0.01, 0.12)},
    'wave': {
        'label': '浪花', 'layer': 'detail', 'support': 'terrain',
        'why': '岸边一条白色的浪花，海和岸才分得清',
        'count': (4, 20), 'match': ('wave', 'foam', 'surf'), 'size': (0.005, 0.08)},
    'driftwood': {
        'label': '浮木', 'layer': 'detail', 'support': 'terrain',
        'why': '斜插在沙滩里的浮木，是海岸线最有故事感的小道具',
        'count': (0, 5), 'match': ('driftwood', 'log'), 'size': (0.01, 0.1)},
    'star': {
        'label': '星', 'layer': 'detail', 'support': 'sky',
        'why': '星星要大小不一、分布不匀，最忌排成整齐的网格',
        'count': (6, 60), 'match': ('star',), 'size': (0.001, 0.03)},
    'crystal': {
        'label': '晶柱', 'layer': 'detail', 'support': 'terrain',
        'why': '地表下的晶体，给星球一个发光的小焦点',
        'count': (0, 8), 'match': ('crystal', 'shard', 'ice'), 'size': (0.01, 0.08)},
    'coin': {
        'label': '金币', 'layer': 'detail', 'support': 'terrain',
        'why': '沿路摆的金币是关卡的引导线，告诉玩家下一步往哪走',
        'count': (4, 16), 'match': ('coin',), 'size': (0.005, 0.04)},
    'flag': {
        'label': '检查点旗', 'layer': 'middle', 'support': 'terrain',
        'why': '旗子标出存档点，是关卡里最容易被记住的地标',
        'count': (1, 4), 'match': ('flag', 'banner', 'checkpoint'), 'size': (0.01, 0.1)},
    'portal': {
        'label': '传送门', 'layer': 'skeleton', 'support': 'terrain',
        'why': '发光的圆环是目的地，给关卡一个明确的终点',
        'count': (0, 1), 'match': ('portal', 'ring', 'gate'), 'size': (0.05, 0.4)},
    'housing': {
        'label': '外壳 / 机箱', 'layer': 'skeleton', 'support': 'terrain',
        'why': '外壳先定形，而且要分件（前壳、后壳、面板），一整块砖是没有细节可做的',
        'count': (1, 6), 'match': ('housing', 'case', 'shell', 'body', 'chassis'), 'size': (0.2, 1.0)},
    'panel': {
        'label': '面板 / 装甲板', 'layer': 'middle', 'support': 'terrain',
        'why': '贴在外壳上的分块板件，接缝和倒角让大面有层次，也是检修口的位置',
        'count': (2, 12), 'match': ('panel', 'plate', 'armor', 'cover', 'hatch'), 'size': (0.02, 0.4)},
    'vent': {
        'label': '散热格栅 / 通风孔', 'layer': 'detail', 'support': 'terrain',
        'why': '一排同一方向的窄格栅，是工业产品最容易认出「这是设备」的记号',
        'count': (1, 6), 'match': ('vent', 'grill', 'grille', 'fin', 'louver', 'radiator'), 'size': (0.01, 0.2)},
    'port': {
        'label': '接口 / 接头', 'layer': 'detail', 'support': 'terrain',
        'why': '接口要有形状：法兰盘、凸台、槽口，后面管子电缆就从这里接出去',
        'count': (1, 10), 'match': ('port', 'socket', 'connector', 'nozzle', 'flange', 'collar'), 'size': (0.01, 0.1)},
    'pipe': {
        'label': '管道', 'layer': 'middle', 'support': 'terrain',
        'why': '管道连接两个接口，必须真的从一个接口走到另一个接口，不能凭数字摆——用 routing.route 走线',
        'count': (1, 12), 'match': ('pipe', 'tube', 'hose', 'duct'), 'size': (0.01, 0.3)},
    'cable': {
        'label': '电缆 / 走线', 'layer': 'detail', 'support': 'terrain',
        'why': '线缆比管道更细更软，要成束、要留弯曲半径，不能穿进壳体——用 routing.connect 走',
        'count': (1, 14), 'match': ('cable', 'wire', 'harness', 'lead'), 'size': (0.002, 0.05)},
    'joint': {
        'label': '关节', 'layer': 'middle', 'support': 'terrain',
        'why': '机甲的关节要有球头或轴套，两根构件在这里接合，是动作发生的地方',
        'count': (2, 14), 'match': ('joint', 'hinge', 'pivot', 'ball', 'shoulder', 'elbow', 'knee'), 'size': (0.02, 0.15)},
    'bolt': {
        'label': '螺栓 / 铆钉', 'layer': 'detail', 'support': 'terrain',
        'why': '一圈螺栓把面板钉在壳体上，小东西最能把「这是真的机械」说出来',
        'count': (4, 30), 'match': ('bolt', 'rivet', 'screw', 'stud', 'nut'), 'size': (0.002, 0.02)},
    'screen': {
        'label': '屏幕', 'layer': 'middle', 'support': 'terrain',
        'why': '数码产品的屏幕是视觉焦点：发光的玻璃面，外面再压一圈边框',
        'count': (0, 2), 'match': ('screen', 'display', 'lcd', 'glass'), 'size': (0.05, 0.4)},
    'button': {
        'label': '按键', 'layer': 'detail', 'support': 'terrain',
        'why': '按键要单独做出凸出来的小圆柱或小方块，不要只是画在表面上的几个点',
        'count': (2, 12), 'match': ('button', 'key', 'switch', 'knob'), 'size': (0.002, 0.05)},
    'antenna': {
        'label': '天线 / 传感器', 'layer': 'detail', 'support': 'terrain',
        'why': '细长的一根天线或传感器，给轮廓加一个向上的剪影',
        'count': (0, 4), 'match': ('antenna', 'sensor', 'aerial', 'mast'), 'size': (0.02, 0.3)},
    'gauge': {
        'label': '仪表', 'layer': 'detail', 'support': 'terrain',
        'why': '圆表盘加指针，工业设备上的「眼睛」，是画面的小焦点',
        'count': (0, 4), 'match': ('gauge', 'dial', 'meter', 'indicator'), 'size': (0.01, 0.1)},
    'valve': {
        'label': '阀门', 'layer': 'detail', 'support': 'terrain',
        'why': '管道上要有阀门或法兰，不然管子是从墙里直接长出来的',
        'count': (0, 6), 'match': ('valve', 'flange', 'coupling'), 'size': (0.01, 0.1)},
}


# One theme per kind of request. ``elements`` is ordered from the big shapes down to
# the small ones; ``more`` are the questions the plan still leaves open, so the model
# (or the user) can keep thinking instead of stopping at the first answer.
THEMES: dict[str, dict] = {
    'terrain': {
        'label': '山川河流 / mountains and a river',
        'elements': ['peak', 'ridge_rock', 'pine', 'broadleaf', 'bush', 'grass', 'wildflower',
                     'stream', 'waterfall', 'bird', 'log', 'mushroom', 'shore_stone', 'distant_ridge'],
        'more': ['山后面要不要再压一层远山，让画面有第二层纵深？',
                 '要不要一条雾带横在山腰，把主峰和远山分开？',
                 '瀑布下面该有一个水潭，溅起的水花要不要也做上？',
                 '山上有没有一条小路或石阶，能把人引上去？',
                 '空中的鸟别排成一行，它们该落在什么高度、什么方向？']},
    'grass': {
        'label': '草地平原 / a grassland',
        'elements': ['broadleaf', 'bush', 'grass', 'wildflower', 'stream', 'shore_stone',
                     'log', 'bird', 'mushroom'],
        'more': ['要不要加一圈木栅栏和一间谷仓，把「牧场」这件事说清楚？',
                 '草地上有没有一条踩出来的小径？',
                 '风吹过的方向能不能从草的倒向上看出来？']},
    'desert': {
        'label': '沙漠 / a desert',
        'elements': ['dune', 'ridge_rock', 'cactus', 'dead_tree', 'shore_stone', 'log'],
        'more': ['要不要一座绿洲，让沙丘中间有一小片水？',
                 '沙丘背风面有没有阴影可以压住画面？',
                 '有没有骆驼或蜥蜴这样的小东西？']},
    'ocean': {
        'label': '森林海洋 / a coast where forest meets sea',
        'elements': ['reef', 'wave', 'pine', 'broadleaf', 'bush', 'grass', 'driftwood', 'bird', 'shore_stone'],
        'more': ['远处的海平线上要不要有一条船？',
                 '礁石上能不能站一只海鸟？',
                 '沙滩上的浮木是斜插的还是躺着的？']},
    'space': {
        'label': '宇宙星球 / a planet in space',
        'elements': ['peak', 'crystal', 'star', 'ridge_rock'],
        'more': ['要不要加一圈星环，把星球的轮廓拉宽？',
                 '远处的小卫星该放在哪一侧，才不会和星环撞在一起？',
                 '极冠的白色能不能再亮一点，做画面的高光？']},
    'galaxy': {
        'label': '星辰大海 / a sea of stars',
        'elements': ['star', 'reef', 'wave', 'pine', 'bird', 'shore_stone'],
        'more': ['银河要斜着穿过画面，不要横平竖直',
                 '月亮偏在一边，别放在正中',
                 '灯塔的灯光要不要在海面上拉出一条光路？']},
    'game': {
        'label': '游戏场景 / a game level',
        'elements': ['portal', 'flag', 'coin', 'broadleaf', 'grass', 'stone'],
        'more': ['玩家从左边出发、到传送门结束，这条路线一眼看得出来吗？',
                 '平台的间距是不是正好能跳过去——太远玩家会摔',
                 '金币的高度要不要沿着跳跃的抛物线排？']},
    'cabin': {
        'label': '林中小屋 / a small cabin',
        'elements': ['pine', 'bush', 'grass', 'wildflower', 'log', 'shore_stone', 'bird'],
        'more': ['要不要一条石板小径从门口通向画面外？',
                 '门边挂一盏灯，烟囱冒不冒烟？',
                 '屋子周围的树该有疏有密，不要围成一圈']},
    'nature': {
        'label': '自然景 / a piece of nature',
        'elements': [],
        'more': ['主角旁边能不能加一块石头或一丛草，把它从空背景里托出来？',
                 '远处要不要再放一层更淡的树影？']},
    'furniture': {
        'label': '家具 / a piece of furniture',
        'elements': [],
        'more': ['这件家具上有没有摆着的东西（书、杯子、台灯）？',
                 '脚下的地面要不要一块地毯或地台？',
                 '拉开一点距离再放一个配套的物件，组一个角落']},
    'product': {
        'label': '产品 / a product on a table',
        'elements': [],
        'more': ['台面是不是干净到能反光？',
                 '旁边放一样配件（杯垫、盒子、水珠），产品才不孤零零',
                 '外壳要分件（前壳/后壳/中框），每件之间留一道缝，别做成一整块',
                 '背面或侧面有没有接口、散热孔、铭牌这些「拆开才看得到」的东西？',
                 '内部（如果要做剖视）要有主板、芯片、电容、排线和散热片，并用 routing 把线接到接口上']},
    'character': {
        'label': '角色 / a character or robot',
        'elements': [],
        'more': ['手里或身上有没有一个能说故事的小道具？',
                 '脚下要不要一个底座或一片小地面？',
                 '机甲的关节要有球头或轴套，不是两根棍子直接插在一起',
                 '液压管、电缆要从一个接口真的走到另一个接口，用 routing.route 算，不要手填坐标',
                 '装甲板之间要有缝和螺栓，大面积光板会像玩具']},
    'yacht': {
        'label': '游艇 / a yacht',
        'elements': [],
        'more': ['甲板边缘的栏杆、锚、缆桩、防撞球这些小件做了吗？',
                 '舷窗是嵌进船壳里的，玻璃要不要有点反光？',
                 '船尾要不要留一条水痕，让人看出它在水里？']},
    'vehicle': {
        'label': '载具 / a vehicle',
        'elements': [],
        'more': ['车轮下的地面、车灯和仪表这些小东西做上了吗？',
                 '要不要扬起的尘土或尾迹来暗示速度？']},
    'toy': {
        'label': '玩具 / a playful toy',
        'elements': [],
        'more': ['有没有一个表情或图案让它有辨识度？',
                 '旁边能不能再加一个小配件凑成一套？']},
}


def _theme_for(subject: str | None) -> dict:
    if subject and subject in THEMES:
        return THEMES[subject]
    return {'label': '通用主体', 'elements': [], 'more': []}


def decompose(request: str) -> dict:
    """Read a plain request into a scene plan: what belongs in it, and why.

    The plan is a list of elements, each with a label, a reason it is there, how many
    of it a scene needs, and what it has to stand on. ``more`` is the list of questions
    the plan has not answered yet, so the work can keep going past the obvious.
    """
    from .prompting import detect_subject

    subject, hits = detect_subject(request)
    theme = _theme_for(subject)
    elements = []
    for key in theme['elements']:
        entry = ELEMENTS.get(key)
        if not entry:
            continue
        elements.append({
            'key': key, 'label': entry['label'], 'why': entry['why'],
            'layer': entry['layer'], 'support': entry['support'],
            'count': list(entry['count']), 'match': list(entry['match']),
        })
    label = theme['label']
    more = list(theme['more'])
    archetype_key = None
    if not elements:
        # No scene theme for this noun: fall back to its family (vessel, creature,
        # machine, structure, container, plant) and give the part grammar for that.
        # This is how a submarine, a bird or an alien gets a plan without a builder
        # of its own for every noun.
        from . import archetype as archetype_module
        archetype_key = archetype_module.archetype_for(request, subject)
        plan = archetype_module.plan_for(archetype_key)
        elements = [dict(entry) for entry in plan['elements']]
        label = plan['label']
        for question in plan['more']:
            if question not in more:
                more.append(question)
    return {
        'request': str(request or ''),
        'subject': subject,
        'theme': label,
        'archetype': archetype_key,
        'elements': elements,
        'more': more,
        'hits': list(hits),
    }


_LAYER_NAMES = {'skeleton': '骨架：先把大形立住', 'middle': '中层：撑起轮廓',
                'detail': '细节：近看才有东西'}


def plan_text(design: dict) -> str:
    """The scene plan in words, the way a person would plan a model out loud."""
    lines = [f'SCENE PLAN: {design["theme"]}']
    by_layer: dict[str, list[dict]] = {}
    for element in design['elements']:
        by_layer.setdefault(element['layer'], []).append(element)
    for layer in ('skeleton', 'middle', 'detail'):
        items = by_layer.get(layer)
        if not items:
            continue
        lines.append(_LAYER_NAMES[layer] + ':')
        for item in items:
            low, high = item['count']
            lines.append(f'  - {item["label"]} [{item["key"]}] x{low}..{high}: {item["why"]}')
    if design['more']:
        lines.append('KEEP THINKING (the plan is not closed yet):')
        for question in design['more']:
            lines.append(f'  - {question}')
    return '\n'.join(lines)


# -- placing by contact ---------------------------------------------------------------

def _xy_centre(mesh):
    lo, hi = mesh.v.min(axis=0), mesh.v.max(axis=0)
    return 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])


def _tolerance(mesh) -> float:
    """The same tolerance the checker uses: a thousandth of the piece's diagonal."""
    lo, hi = mesh.v.min(axis=0), mesh.v.max(axis=0)
    return float(np.linalg.norm(hi - lo)) / 1000.0


def on_ground(mesh, terrain, x: float, y: float, lift: float | None = None):
    """Move a part so it stands at (x, y) on a terrain mesh, measured from the mesh.

    The height is read off the triangles of the terrain with ``surface_height``, not
    from the height function that made it: the grid is sampled, so the two disagree
    between grid points, and a part placed by the function ends up hovering over a
    dip or sunk into a rise. This puts the lowest vertex ``lift`` above the triangle
    it stands on, and returns the mesh. ``lift`` defaults to a quarter of the checker's
    tolerance: enough that the bottom face does not lie exactly on the ground (which
    reads as clipping), and far enough inside the tolerance that it counts as touching.
    """
    top = surface_height(terrain, x, y)
    if top is None:
        raise ValueError(f'the terrain has no surface at ({x:.3f}, {y:.3f})')
    if lift is None:
        lift = 0.25 * _tolerance(terrain)
    cx, cy = _xy_centre(mesh)
    dz = top + lift - float(mesh.v[:, 2].min())
    return k.move(mesh, x - cx, y - cy, dz)


def on_top(mesh, support, lift: float = 0.0):
    """Set one part down on top of another so the two actually meet.

    The part is centred over the support's highest point in x, y and its lowest vertex
    is put exactly on the support's top face.
    """
    lo, hi = support.v.min(axis=0), support.v.max(axis=0)
    cx, cy = _xy_centre(mesh)
    mx, my = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
    dz = float(hi[2]) + lift - float(mesh.v[:, 2].min())
    return k.move(mesh, mx - cx, my - cy, dz)


def _plain_screen(meshes):
    from .scene import Scene as Plain
    plain = Plain(meshes)
    lo, hi = plain.bbox()
    diagonal = float(np.linalg.norm(hi - lo)) if len(plain.objects) else 0.0
    return plain, max(diagonal / 1000.0, 1e-9)


def _topologies(scene, tol):
    from . import topology
    out = []
    for o in scene.objects:
        weld_id, first = topology.exact_weld(o.v)
        out.append(topology.analyze(o.v[first], weld_id[o.f], tol, deep=False))
    return out


def settle(meshes, ground: float = 0.0, rounds: int = 2, gap_limit: float | None = None) -> dict:
    """Close the gaps between parts that were meant to join, and say what was moved.

    For every pair the engine reports as close but not touching, the measurement comes
    with the exact vector from one surface to the other. The second part is moved by
    exactly that vector, which puts the two surfaces in contact instead of leaving a
    hairline seam. A part that hovers a short way over something it should rest on is
    dropped onto it by the measured distance. Re-checks after each round so one move
    cannot silently open another.
    """
    from .distances import gap_issues, measure
    from .relations import placement

    moved: list[dict] = []
    for round_index in range(max(1, int(rounds))):
        plain, tol = _plain_screen(meshes)
        topos = _topologies(plain, tol)
        diagonal = float(np.linalg.norm(np.array(plain.bbox()[1]) - np.array(plain.bbox()[0])))
        limit = gap_limit if gap_limit is not None else max(25.0 * tol, 0.01 * diagonal)
        issues = gap_issues(plain, topos, tol, limit, ground=ground, max_findings=200)
        by_name = {}
        for mesh in meshes:
            by_name.setdefault(mesh.name, mesh)
        changed = 0
        if issues:
            pairs = measure(plain, topos, tol, within=limit, ground=ground)['pairs']
            vectors = {(p['a'], p['b']): p['vector'] for p in pairs if p['kind'] == 'gap'}
            for issue in issues:
                vector = vectors.get((issue['object'], issue['other']))
                target = by_name.get(issue['other'])
                if vector is None or target is None:
                    continue
                k.move(target, -vector[0], -vector[1], -vector[2])
                moved.append({'round': round_index + 1, 'object': issue['other'],
                              'onto': issue['object'], 'offset': [round(-v, 5) for v in vector]})
                changed += 1
        # A part hanging a hair above the thing it should rest on: drop it by the
        # measured distance, which is what makes the two surfaces actually meet.
        places, _flags = placement(plain, topos, tol, ground)
        for index, info in enumerate(places):
            if info.get('state') != 'floating' or info.get('held'):
                continue
            above = info.get('floatingAbove')
            if not above:
                continue
            distance = float(above.get('distance', 0.0))
            if 0.0 < distance <= limit:
                target = by_name.get(plain.objects[index].name)
                if target is None:
                    continue
                k.move(target, 0.0, 0.0, -distance)
                moved.append({'round': round_index + 1, 'object': plain.objects[index].name,
                              'onto': above.get('object'), 'offset': [0.0, 0.0, -round(distance, 5)]})
                changed += 1
        if not changed:
            break
    return {'moved': moved, 'count': len(moved)}


# -- the four-sided review ------------------------------------------------------------

def review(scene, design: dict | None = None, ground: float = 0.0, max_items: int = 40) -> dict:
    """Look at a built scene from above, below and all four sides, and say what is off.

    ``scene`` is a kit Scene (or a list of meshes). The answer is in five parts:
    ``above`` what is hanging in the air, ``below`` what is buried in the ground,
    ``sides`` where a seam is still open, ``scale`` parts out of proportion to the rest,
    and ``missing`` elements the plan asked for that were never built.
    """
    from .analyze import analyze
    from .scene import Scene as Plain

    if isinstance(scene, (list, tuple)):
        meshes = list(scene)
        plain = Plain(meshes)
    else:
        from .brief import split_scene
        meshes, _rest = split_scene(scene)
        plain = Plain(meshes)

    report = analyze(plain, ground=ground, max_findings=max_items)
    objects = report['objects']
    issues = report['issues']
    names = {entry['name'] for entry in objects}

    above, below, sides = [], [], []
    for entry in objects:
        placement = entry.get('placement') or {}
        state = placement.get('state')
        if state == 'floating' and not placement.get('held'):
            above.append({'object': entry['name'], 'gap': round(float(placement.get('gap', 0.0)), 4),
                          'over': placement.get('floatingAbove')})
        elif state == 'sunk':
            below.append({'object': entry['name'], 'gap': round(float(placement.get('gap', 0.0)), 4)})
        if placement.get('penetrating'):
            for hit in placement['penetrating']:
                below.append({'object': entry['name'], 'into': hit.get('object'),
                              'depth': round(float(hit.get('depth', 0.0)), 4)})
    for issue in issues:
        code = issue.get('code')
        if code == 'gap':
            sides.append({'object': issue.get('object'), 'other': issue.get('other'),
                          'distance': round(float(issue.get('magnitude', 0.0)), 4),
                          'message': issue.get('message', '')})
        elif code == 'near_miss':
            sides.append({'object': issue.get('object'), 'other': issue.get('other'),
                          'distance': round(float(issue.get('magnitude', 0.0)), 4),
                          'message': issue.get('message', '')})

    # Scale: a part is out of proportion when it takes more than half the scene itself,
    # or when two parts of the same family differ by more than a factor of three.
    lo = np.array(report['extent']['min'])
    hi = np.array(report['extent']['max'])
    longest = float(np.max(hi - lo)) if len(hi) else 0.0
    scale: list[dict] = []
    families: dict[str, list[tuple[str, float]]] = {}
    biggest = max((float(max(e['size'])) for e in objects), default=0.0)
    for entry in objects:
        name = entry['name']
        size = float(max(entry['size']))
        # The one biggest part (usually the terrain or the floor) is expected to be
        # big; anything else that takes over half the scene is out of proportion.
        if longest > 0 and size > 0.6 * longest and len(objects) > 1 and size < biggest:
            scale.append({'object': name, 'issue': 'oversized',
                          'detail': f'{size / longest:.2f} of the scene\'s longest side'})
        prefix = name.rsplit('_', 1)[0] if name.rsplit('_', 1)[-1].isdigit() else name
        families.setdefault(prefix, []).append((name, size))
    for prefix, items in families.items():
        if len(items) < 2:
            continue
        sizes = [s for _n, s in items]
        if min(sizes) > 0 and max(sizes) / min(sizes) > 3.0:
            scale.append({'issue': 'family-spread', 'family': prefix,
                          'detail': f'{prefix}: {max(sizes) / min(sizes):.1f}x between largest and smallest '
                                    f'({min(sizes):.3g} to {max(sizes):.3g})'})

    missing: list[dict] = []
    if design is not None:
        for element in design.get('elements', []):
            low = int(element['count'][0])
            if low <= 0:
                continue
            found = [n for n in names
                     if any(fragment in n.lower() for fragment in element['match'])]
            if len(found) < low:
                missing.append({'element': element['label'], 'key': element['key'],
                                'have': len(found), 'want': low,
                                'why': element['why']})

    counts = {
        'objects': len(objects),
        'above': len(above), 'below': len(below), 'sides': len(sides),
        'scale': len(scale), 'missing': len(missing),
    }
    return {'counts': counts, 'above': above, 'below': below, 'sides': sides,
            'scale': scale, 'missing': missing, 'extent': report['extent']}


def review_text(answer: dict) -> str:
    """The review as a short report, read top to bottom the way one would look at it."""
    counts = answer['counts']
    lines = [f'FOUR-SIDED REVIEW: {counts["objects"]} parts']
    lines.append('  above: ' + ('nothing hangs in the air' if not counts['above']
                                else f'{counts["above"]} part(s) float'))
    for item in answer['above'][:8]:
        above = item.get('over')
        tail = f' above {above}' if above else ''
        lines.append(f'    - {item["object"]}: {item["gap"]:.4g}{tail}')
    lines.append('  below: ' + ('nothing is buried' if not counts['below']
                                else f'{counts["below"]} part(s) cut into the ground or each other'))
    for item in answer['below'][:8]:
        if 'into' in item:
            lines.append(f'    - {item["object"]} cuts into {item["into"]} by {item["depth"]:.4g}')
        else:
            lines.append(f'    - {item["object"]} sits {item["gap"]:.4g} below the ground')
    lines.append('  sides: ' + ('every seam closes' if not counts['sides']
                                else f'{counts["sides"]} open seam(s)'))
    for item in answer['sides'][:8]:
        lines.append(f'    - {item["object"]} / {item["other"]}: {item["distance"]:.4g} apart')
    lines.append('  scale: ' + ('nothing stands out' if not counts['scale']
                                else f'{counts["scale"]} size signal(s)'))
    for item in answer['scale'][:8]:
        detail = item.get('detail') or ''
        who = item.get('object') or item.get('family') or ''
        lines.append(f'    - {who}: {detail}')
    if answer['missing']:
        lines.append('  plan: these were asked for and never built')
        for item in answer['missing'][:8]:
            lines.append(f'    - {item["element"]}: {item["have"]} built, want at least {item["want"]}')
    return '\n'.join(lines)
