"""What a thing is made of, without a builder for every noun.

There is a builder for a cabin, a chair, a bottle — and there will always be another
noun: a submarine, a bird, an alien. A builder per noun never ends. This module flips
it around: a small number of *archetypes* — vessel, creature, machine, structure,
container, plant — each a part grammar (body, head, limbs, windows, fins, roof …).
Any noun is read into one of them, and the plan tells the model what parts such a
thing has; the model composes them from the plain kit (boxes, lathes, tubes). No new
code per noun.

``archetype_for(request, subject=None)`` picks the family; ``plan_for(key)`` returns
the element list in the same shape ``intent.decompose`` already uses.
"""
from __future__ import annotations

import re

# Each archetype is a part grammar, ordered big -> small. Every element has the same
# fields intent.ELEMENTS has: label, why, layer, support, count, match.
ARCHETYPES: dict[str, dict] = {
    'vessel': {
        'label': '船 / 潜航器 / a vessel',
        'elements': [
            {'key': 'hull', 'label': '船壳', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 1],
             'why': '主体的量：船头尖、船尾宽，侧面有吃水线，横截面不是方盒子',
             'match': ['hull', 'body', 'shell', 'keel', '船壳', '船体']},
            {'key': 'deck', 'label': '甲板', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 2],
             'why': '甲板是上表面：比船壳窄一圈，前后分层，边缘留出栏杆的位置',
             'match': ['deck', 'floor', '甲板']},
            {'key': 'cabin', 'label': '船舱 / 指挥室', 'layer': 'middle', 'support': 'ground', 'count': [0, 2],
             'why': '甲板中部的凸起：前面是挡风玻璃，后面是舱门，这是船的「脸」',
             'match': ['cabin', 'cockpit', 'bridge', 'tower', '舱']},
            {'key': 'porthole', 'label': '舷窗', 'layer': 'detail', 'support': 'ground', 'count': [2, 8],
             'why': '侧面一排深色的窗，嵌进船壳里而不是贴在外面，是识别度最高的细节',
             'match': ['window', 'porthole', 'hatch', '舷窗', '窗']},
            {'key': 'propulsion', 'label': '推进器', 'layer': 'middle', 'support': 'ground', 'count': [1, 2],
             'why': '船尾的螺旋桨、推进器或舵，让人知道它靠什么动',
             'match': ['propeller', 'propulsion', 'rudder', 'engine', 'thruster', '桨', '舵']},
            {'key': 'fittings', 'label': '栏杆和系泊件', 'layer': 'detail', 'support': 'ground', 'count': [2, 10],
             'why': '甲板边缘的栏杆、锚、缆桩、防撞球——小东西最能把「这是船」说出来',
             'match': ['rail', 'anchor', 'cleat', 'fender', 'bollard', '栏杆', '锚']},
            {'key': 'waterline', 'label': '水线 / 航迹', 'layer': 'detail', 'support': 'ground', 'count': [0, 1],
             'why': '侧面的一条水线或船尾的水痕，让船看起来是在水里而不是摆在桌上',
             'match': ['waterline', 'wake', 'foam', '水线', '水痕']},
        ],
        'more': ['船头朝哪个方向？给一个微微侧过来的角度，让侧面和船头同时可见。',
                 '吃水线在哪里？船壳下半部分要不要换一种更深的反光？',
                 '要不要一条水痕或尾波？它把静止的模型变成「正在走」。'],
    },
    'vehicle': {
        'label': '车辆 / 飞行器 / a vehicle',
        'elements': [
            {'key': 'body', 'label': '车身 / 机身', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 1],
             'why': '流线主体：车头车尾要收，侧面有腰线，别做成一个方盒子',
             'match': ['body', 'hull', 'fuselage', '车身', '机身']},
            {'key': 'cabin', 'label': '座舱 / 车窗', 'layer': 'middle', 'support': 'ground', 'count': [1, 1],
             'why': '座舱比车身窄，车窗是深色玻璃，前后各一块',
             'match': ['cabin', 'window', 'cockpit', 'windshield', '座舱', '车窗']},
            {'key': 'wheel', 'label': '轮子 / 履带 / 起落架', 'layer': 'middle', 'support': 'ground', 'count': [2, 8],
             'why': '动力件：轮子有轮胎和轮毂两层，要真的贴地',
             'match': ['wheel', 'tyre', 'tire', 'track', 'gear', '轮', '履带']},
            {'key': 'light', 'label': '车灯', 'layer': 'detail', 'support': 'ground', 'count': [2, 4],
             'why': '两盏灯朝前，亮色或发光，是车最容易记住的地方',
             'match': ['light', 'lamp', 'headlight', '灯']},
            {'key': 'trim', 'label': '格栅 / 排气 / 尾翼', 'layer': 'detail', 'support': 'ground', 'count': [1, 4],
             'why': '进气格栅、排气口、保险杠、尾翼：小件把「这是什么车」说出来',
             'match': ['grill', 'grille', 'bumper', 'exhaust', 'spoiler', 'wing', '格栅', '排气', '尾翼']},
        ],
        'more': ['车头朝哪边？四分之三侧角能同时看到正面和侧面。',
                 '轮子有没有贴地？车轮和车身之间的缝隙会露馅。',
                 '要不要一点环境：地面反光、影子、车辙？'],
    },
    'creature': {
        'label': '生物 / a creature',
        'elements': [
            {'key': 'body', 'label': '躯干', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 1],
             'why': '主体量：一个前大后小的体块，别做成一个球，要有朝向',
             'match': ['body', 'torso', 'trunk', '躯干', '身体']},
            {'key': 'head', 'label': '头', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 1],
             'why': '头在身体的前上方，体积小于躯干，要和躯干之间有一道颈',
             'match': ['head', 'skull', '头']},
            {'key': 'eyes', 'label': '眼睛', 'layer': 'detail', 'support': 'ground', 'count': [2, 2],
             'why': '两只眼睛左右对称，凸出一点，深色高光——有没有神态全靠它',
             'match': ['eye', 'pupil', '眼']},
            {'key': 'beak', 'label': '喙 / 嘴', 'layer': 'detail', 'support': 'ground', 'count': [1, 1],
             'why': '头部前端的尖锥，上下两片分开做，比一个球更传神',
             'match': ['beak', 'bill', 'mouth', 'snout', '喙', '嘴']},
            {'key': 'limb', 'label': '四肢 / 翅膀 / 鳍', 'layer': 'middle', 'support': 'ground', 'count': [2, 4],
             'why': '成对出现，左右镜像；先定关节的位置，再往上长，动作才可信',
             'match': ['wing', 'leg', 'arm', 'fin', 'claw', 'foot', '翅', '腿', '爪']},
            {'key': 'tail', 'label': '尾巴', 'layer': 'middle', 'support': 'ground', 'count': [0, 1],
             'why': '尾巴给轮廓一个收尾，指向或上翘都行，别直直向后伸',
             'match': ['tail', '尾']},
            {'key': 'surface', 'label': '表面花纹 / 羽毛', 'layer': 'detail', 'support': 'ground', 'count': [0, 6],
             'why': '羽毛、鳞片、斑纹、鬃毛：几片小凸起就能让表面有方向',
             'match': ['feather', 'scale', 'fur', 'stripe', '羽', '鳞', '斑']},
        ],
        'more': ['它面朝哪边？头的朝向决定了整张图的视线。',
                 '它是站着的、飞着的还是游着的？姿势决定腿和翅膀怎么摆。',
                 '有没有一个能说故事的小东西：嘴里的果子、脚边的蛋、身上的背包？'],
    },
    'machine': {
        'label': '机械 / 机甲 / a machine',
        'elements': [
            {'key': 'body', 'label': '主体', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 1],
             'why': '躯干或机壳：一个能装下内部的大块，正面要留面板的位置',
             'match': ['body', 'hull', 'chassis', 'torso', '主体', '机身']},
            {'key': 'joint', 'label': '关节', 'layer': 'middle', 'support': 'ground', 'count': [2, 10],
             'why': '关节要有球头或轴套，两段构件在这里接合，别让两根棍直接插在一起',
             'match': ['joint', 'hinge', 'pivot', 'shoulder', 'elbow', '关节']},
            {'key': 'limb', 'label': '肢体 / 臂', 'layer': 'middle', 'support': 'ground', 'count': [2, 4],
             'why': '左右对称的两条，按「上臂—关节—前臂」分段做，末端有手或工具',
             'match': ['arm', 'leg', 'hand', 'claw', '臂', '腿']},
            {'key': 'sensor', 'label': '传感器 / 眼', 'layer': 'detail', 'support': 'ground', 'count': [1, 4],
             'why': '头部的发光眼或镜头，是机器唯一会「看」的地方，给它一点高光',
             'match': ['sensor', 'optic', 'eye', 'visor', 'lens', '传感器', '眼']},
            {'key': 'panel', 'label': '装甲板 / 面板', 'layer': 'detail', 'support': 'ground', 'count': [2, 10],
             'why': '分块的板件，接缝和倒角让大面有层次，也是检修口的位置',
             'match': ['panel', 'plate', 'armor', 'cover', '面板', '装甲']},
            {'key': 'vent', 'label': '散热格栅', 'layer': 'detail', 'support': 'ground', 'count': [1, 6],
             'why': '一排同方向的窄格栅，是「设备」最容易被认出的记号',
             'match': ['vent', 'grill', 'fin', '散热', '格栅']},
            {'key': 'cable', 'label': '线缆 / 管线', 'layer': 'detail', 'support': 'ground', 'count': [1, 8],
             'why': '用 routing.connect 从一个接口走到另一个接口，不要手填折线',
             'match': ['cable', 'wire', 'pipe', 'hose', '线', '管']},
        ],
        'more': ['它靠哪里动？腿部还是履带还是喷口——动力件要最粗壮。',
                 '脸上有没有一个发光点（眼、传感器、胸口灯）做视觉焦点？',
                 '表面有没有编号、警示条或磨损？几个小贴片就够。'],
    },
    'structure': {
        'label': '建筑 / 构筑物 / a structure',
        'elements': [
            {'key': 'body', 'label': '主体', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 2],
             'why': '墙体或塔身：先立一个大形，再在上面做门窗的开口',
             'match': ['wall', 'body', 'tower', 'shaft', '墙', '塔']},
            {'key': 'roof', 'label': '屋顶 / 顶盖', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 2],
             'why': '屋顶比墙挑出一圈檐口，斜面给人积水的坡度',
             'match': ['roof', 'tile', 'cap', '顶', '檐']},
            {'key': 'opening', 'label': '门窗', 'layer': 'middle', 'support': 'ground', 'count': [1, 8],
             'why': '门窗是凹进去的：外框、里面的玻璃或门板、上面的檐——不要贴在墙上',
             'match': ['window', 'door', 'arch', 'gate', '窗', '门']},
            {'key': 'base', 'label': '基座 / 台阶', 'layer': 'middle', 'support': 'ground', 'count': [1, 2],
             'why': '底部一圈石基或台阶，让建筑和地面之间有过渡',
             'match': ['base', 'step', 'plinth', 'stairs', '基座', '台阶']},
            {'key': 'detail', 'label': '装饰件', 'layer': 'detail', 'support': 'ground', 'count': [2, 12],
             'why': '柱子、栏板、灯、招牌、雨水管——细节把尺度定下来',
             'match': ['column', 'rail', 'lamp', 'sign', 'pipe', '柱', '灯', '招牌']},
        ],
        'more': ['从哪个角度看它最好看？四分之三侧角比正立面有体积。',
                 '门窗里有没有光源？亮起的窗是画面最抓眼的地方。',
                 '周围要不要一棵树、一段路或一块石头做环境？'],
    },
    'container': {
        'label': '容器 / 器物 / a container',
        'elements': [
            {'key': 'body', 'label': '主体', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 1],
             'why': '器物的身体：肩、颈、肚要分出来，不要一个圆柱了事',
             'match': ['body', 'bottle', 'cup', 'jar', 'body', '主体', '瓶', '杯']},
            {'key': 'opening', 'label': '口 / 盖', 'layer': 'middle', 'support': 'ground', 'count': [1, 1],
             'why': '口沿要有一圈厚度，盖子或塞子要单独一件，盖在口上而不是浮着',
             'match': ['lid', 'cap', 'mouth', 'neck', 'rim', '盖', '口']},
            {'key': 'detail', 'label': '装饰 / 标签', 'layer': 'detail', 'support': 'ground', 'count': [1, 4],
             'why': '一圈腰线、一张标签或一道凹槽，给光滑的表面一点结构',
             'match': ['label', 'stripe', 'band', 'tag', '标签', '花纹']},
            {'key': 'surface', 'label': '材质', 'layer': 'detail', 'support': 'ground', 'count': [0, 1],
             'why': '玻璃要透光、陶瓷要有一圈高光——材质本身就是细节',
             'match': ['glass', 'ceramic', 'metal', '釉', '玻璃']},
        ],
        'more': ['旁边要不要再放一个小配件（杯垫、盒子、水珠）？',
                 '顶上是不是反光的？给一个高光面提高质感。'],
    },
    'plant': {
        'label': '植物 / a plant',
        'elements': [
            {'key': 'trunk', 'label': '树干 / 茎', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 1],
             'why': '树干上细下粗、微微弯曲，不要笔直一根棍',
             'match': ['trunk', 'stem', 'branch', 'trunk', '树干', '茎']},
            {'key': 'crown', 'label': '树冠', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 3],
             'why': '树冠由几个团块叠成，不是一个球：大小错开，有缺口',
             'match': ['crown', 'leaf', 'leaves', 'canopy', '冠', '叶']},
            {'key': 'branch', 'label': '分枝', 'layer': 'middle', 'support': 'ground', 'count': [2, 6],
             'why': '从树干分出去，细一点、斜向上，把树冠和树干连起来',
             'match': ['branch', 'twig', '枝']},
            {'key': 'detail', 'label': '花果 / 落叶', 'layer': 'detail', 'support': 'ground', 'count': [0, 6],
             'why': '几朵花、几个果子或地上的落叶，让树有季节',
             'match': ['flower', 'fruit', 'leaf', '花', '果']},
        ],
        'more': ['这棵树的轮廓像什么？伞形、锥形还是垂下来的？',
                 '树根处要不要一丛草或两块石头？'],
    },
    'object': {
        'label': '通用物件 / a thing',
        'elements': [
            {'key': 'body', 'label': '主体', 'layer': 'skeleton', 'support': 'ground', 'count': [1, 1],
             'why': '先定主体量：它最大的一块是什么形状？',
             'match': ['body', 'main', '主体']},
            {'key': 'structure', 'label': '结构件', 'layer': 'middle', 'support': 'ground', 'count': [1, 4],
             'why': '支撑、把手、腿、盖——让主体不是孤零零一块的东西',
             'match': ['handle', 'leg', 'stand', 'frame', '把手', '腿', '支架']},
            {'key': 'detail', 'label': '细节', 'layer': 'detail', 'support': 'ground', 'count': [2, 8],
             'why': '缝、钉、边、纹理：小东西定尺度，也让光有地方停',
             'match': ['detail', 'trim', 'edge', '细节']},
            {'key': 'accent', 'label': '点缀', 'layer': 'detail', 'support': 'ground', 'count': [1, 2],
             'why': '一处亮色或发光，把视线抓过去',
             'match': ['accent', 'light', 'glow', '点缀']},
        ],
        'more': ['它的用途是什么？功能决定应该有哪些部件。',
                 '它放在哪里？需要一个台面、地面或底座吗？'],
    },
}


# Word fragments that point at a family. These are families, not nouns: any unknown
# noun can still be placed by how it looks or moves. Order matters: first hit wins.
_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ('vessel', ('艇', '船', '舰', '舟', '潜艇', '帆', 'yacht', 'boat', 'ship', 'vessel',
                'submarine', 'sailboat', 'ferry', 'canoe', 'kayak')),
    ('creature', ('鸟', '鱼', '猫', '狗', '兔', '龙', '兽', '虫', '蝶', '鹰', '雀', '鹅', '鸭', '企鹅',
                  '龙', '凤凰', '外星', '怪', '人', '羽', '鹦鹉', '鸽', '燕', '孔雀', '鹤', '狐', '狼',
                  '熊', '鹿', '马', '牛', '羊', '蛇', '蛙', '龟', '鲸', '鲨', '章鱼', '水母', '恐龙',
                  '独角兽', '麒麟', '精灵', 'bird', 'fish', 'cat', 'dog', 'alien', 'creature', 'animal',
                  'dragon', 'rabbit', 'owl', 'dinosaur', 'parrot', 'eagle', 'penguin', 'whale',
                  'shark', 'octopus', 'fox', 'wolf', 'bear', 'horse', 'snake', 'frog', 'turtle')),
    ('plant', ('树', '花', '草', '叶', '松', '竹', '梅', '仙人掌', '蘑菇', '盆景', '树',
               'tree', 'flower', 'plant', 'cactus', 'mushroom', 'bush')),
    ('structure', ('屋', '楼', '塔', '桥', '门', '墙', '房', '庙', '亭', '城墙', '钟楼',
                   'house', 'tower', 'bridge', 'building', 'hall', 'gate')),
    ('machine', ('机器人', '机甲', '机械', '发动机', '引擎', '机器', '装置', '车床',
                 'robot', 'mech', 'machine', 'engine', 'motor', 'gear')),
    ('container', ('瓶', '罐', '杯', '碗', '盒', '箱', '壶', '盆', '桶',
                   'bottle', 'cup', 'jar', 'box', 'bowl', 'jug', 'bucket')),
]


def archetype_for(request: str, subject: str | None = None) -> str:
    """Which family a request belongs to, from its words or its already known subject."""
    from_subject = {
        'vehicle': 'vehicle', 'character': 'machine', 'toy': 'object', 'product': 'container',
        'furniture': 'structure', 'cabin': 'structure', 'yacht': 'vessel',
    }
    if subject in from_subject:
        return from_subject[subject]
    text = str(request or '').lower()
    for key, words in _HINTS:
        if any(word in text for word in words):
            return key
    return 'object'


def plan_for(key: str) -> dict:
    """The element list and open questions for one archetype, in intent.decompose's shape."""
    entry = ARCHETYPES.get(key) or ARCHETYPES['object']
    return {'label': entry['label'], 'elements': list(entry['elements']), 'more': list(entry['more'])}
