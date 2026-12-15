"""Turning a plain request into a brief an agent can build from.

People do not know the vocabulary of 3D work: they say "一个看起来很高级的小木屋" and
mean material, light and composition. This module reads such a request, works out what
subject it is about, and writes it out again as a brief: the look, the palette, the
materials, the lighting, the camera and the things the model must contain to not look
cheap. It also hands back a starter script and a glossary of the 3D words it used.
"""
from __future__ import annotations

import re

# Words that point at a subject. English is matched on word boundaries, Chinese as substrings.
SUBJECTS: dict[str, dict] = {
    'cabin': {
        'label': '林中小屋 / a small cabin',
        'style': 'nature',
        'keywords': ('cabin', 'hut', 'house', 'cottage', 'lodge', 'shed', '木屋', '小屋', '屋', '房子', '木屋'),
        'palette': [('#8a5c36', '原木：墙和梁'), ('#4a3a2c', '深木：屋顶和门框'), ('#8d8a83', '石头：基座'),
                    ('#2f5d3a', '针叶：树冠'), ('#ffbf63', '暖光：窗和灯')],
        'materials': [('wood', '#8a5c36', '墙体、梁、门廊'), ('wood', '#4a3a2c', '屋顶和门框'),
                      ('stone', '#8d8a83', '基座'), ('foliage', '#2f5d3a', '树冠和灌木'),
                      ('emission', '#ffbf63', '窗玻璃和灯')],
        'lighting': [('SUN', -58.0, 38.0, 9.0, '#ffd4a0', 3.0, 'key'),
                     ('AREA', 20.0, 14.0, 70.0, '#bcd6ff', 8.0, 'fill'),
                     ('AREA', 140.0, 26.0, 150.0, '#ffe0b0', 8.0, 'rim')],
        'camera': {'azimuth': -30.0, 'elevation': 4.0, 'fov': 30.0, 'margin': 1.10, 'blur': 2.5,
                   'target': (0.0, -0.2, 2.0)},
        'parts': ['原木墙：一层一层横着码，转角处咬合，不要一个光溜溜的盒子',
                  '石基座：底下一圈粗石头，石头之间要有缝，像砌的',
                  '屋顶：一层压一层的瓦片，屋脊有一根压条，檐口有封边板',
                  '门廊：铺板的地台、两根柱子、中间一排栏杆、三级台阶',
                  '门：门框、两块凸起的门板、铰链和门把手',
                  '窗：窗框、窗台、横竖窗棂，里面的玻璃发光',
                  '门边挂一盏灯；墙上有一个石烟囱',
                  '周围：一条石板小径、一堆柴、几丛灌木、几块石头、七棵松树'],
    },
    'furniture': {
        'label': '家具 / a piece of furniture',
        'style': 'interior',
        'keywords': ('chair', 'table', 'stool', 'bench', 'sofa', 'couch', 'desk', 'shelf', 'cabinet', 'bed',
                     '桌', '椅', '沙发', '凳', '柜', '床', '书架', '家具'),
        'palette': [('#c49a6c', '主体：木头'), ('#8a5c36', '结构：深木'), ('#d9a441', '点缀：软垫'),
                    ('#3a3d42', '金属：脚和把手'), ('#efe6da', '背景：墙')],
        'materials': [('wood', '#c49a6c', '面板和桌面'), ('wood', '#8a5c36', '腿和框架'),
                      ('fabric', '#d9a441', '坐垫和靠背'), ('metal', '#3a3d42', '脚和把手')],
        'lighting': [('AREA', -60.0, 45.0, 260.0, '#ffe3bd', 1.8, 'key'),
                     ('AREA', 55.0, 20.0, 70.0, '#dbe7ff', 3.5, 'fill'),
                     ('AREA', 160.0, 35.0, 130.0, '#ffffff', 1.0, 'rim')],
        'camera': {'azimuth': -35.0, 'elevation': 14.0, 'fov': 33.0, 'margin': 1.35, 'blur': 3.0},
        'parts': ['四条腿或一个底座，结构要看得出来', '座面、靠背和围板分件，不要一个方块',
                  '软垫用布料材质，颜色和木头拉开', '把手、榫头等小配件给一点金属高光'],
    },
    'product': {
        'label': '产品 / a product on a table',
        'style': 'studio',
        'keywords': ('bottle', 'cup', 'mug', 'jar', 'can', 'phone', 'watch', 'camera', 'headphone', 'perfume',
                     'vase', 'bowl', 'plate', 'teapot', 'laptop', 'keyboard', 'mouse', 'tablet', 'device',
                     'gadget', 'electronics', 'appliance', 'machine', 'panel', 'toggle', 'knob',
                     '瓶', '杯', '罐', '手机', '手表', '相机', '音箱', '耳机', '香水', '花瓶', '碗', '盘', '壶',
                     '数码', '电子', '电脑', '键盘', '鼠标', '平板', '主板', '电路', '线缆', '接口',
                     '工业', '管道', '阀门', '管件', '设备', '仪器', '仪表', '开关', '按键'),
        'palette': [('#e8e2d8', '主面：陶瓷白'), ('#3a3d42', '细节：深灰'), ('#c08a3e', '点缀：香槟金'),
                    ('#6f7a6a', '点缀：苔绿'), ('#dfe4ea', '背景：冷灰')],
        'materials': [('ceramic', '#e8e2d8', '瓶身'), ('glass', '#cfe0e8', '透明部分'),
                      ('metal', '#c08a3e', '盖子和环'), ('rubber', '#3a3d42', '底座和按钮')],
        'lighting': [('AREA', -45.0, 45.0, 200.0, '#fff4e6', 1.2, 'key'),
                     ('AREA', 60.0, 20.0, 60.0, '#dbe7ff', 3.0, 'fill'),
                     ('AREA', 155.0, 35.0, 150.0, '#ffffff', 0.8, 'rim')],
        'camera': {'azimuth': -30.0, 'elevation': 12.0, 'fov': 30.0, 'margin': 1.4, 'blur': 4.0},
        'parts': ['主体轮廓要有转折（肩、颈、底）', '盖子、瓶口、标签或把手等次级形体',
                  '一个金属或玻璃的高光区', '底座或接触阴影把产品压在地上'],
    },
    'character': {
        'label': '角色 / a character or robot',
        'style': 'character',
        'keywords': ('robot', 'character', 'figure', 'human', 'man', 'woman', 'avatar', 'mech', 'droid',
                     'statue', 'armor', 'armour', 'exosuit', 'exo',
                     '角色', '机器人', '人偶', '雕像', '机甲', '机械', '装甲', '液压', '外骨骼'),
        'palette': [('#c8ccd2', '主面：浅金属'), ('#3a3d42', '关节：深灰'), ('#d85a2b', '点缀：橙红'),
                    ('#2b6f8f', '点缀：青蓝'), ('#30343a', '背景：暗灰')],
        'materials': [('metal', '#c8ccd2', '外壳板'), ('brushed_metal', '#3a3d42', '关节和轴'),
                      ('rubber', '#2b2b2e', '软管和线缆'), ('emission', '#2b6f8f', '眼睛和指示灯')],
        'lighting': [('AREA', -40.0, 40.0, 240.0, '#fff0e0', 1.2, 'key'),
                     ('AREA', 55.0, 12.0, 50.0, '#cfe0ff', 3.0, 'fill'),
                     ('AREA', 150.0, 45.0, 280.0, '#ffffff', 0.8, 'rim')],
        'camera': {'azimuth': -25.0, 'elevation': 10.0, 'fov': 30.0, 'margin': 1.4, 'blur': 5.0},
        'parts': ['头、躯干、四肢分开做，关节处用深色球或柱', '胸腔和背部有次级板件和管路',
                  '眼睛或指示灯用发光材质做焦点', '重心要站得住，一只脚在前'],
    },
    'yacht': {
        'label': '游艇 / a yacht',
        'style': 'studio',
        'keywords': ('yacht', 'sailboat', 'motorboat', 'speedboat', 'submarine', 'kayak', 'canoe', 'ferry',
                     'barge', 'cruiser', 'ship', 'boat',
                     '游艇', '快艇', '游轮', '邮轮', '帆船', '潜艇', '皮划艇', '独木舟', '摩托艇',
                     '渔船', '货轮', '驳船', '潜水艇', '潜航器', '艇', '船'),
        'palette': [('#eef1f4', '主色：船壳白'), ('#1f3a5f', '结构：深蓝舷侧'), ('#b98b4a', '点缀：柚木甲板'),
                    ('#8fa2b4', '结构：栏杆和金属件'), ('#26303a', '点缀：深色玻璃')],
        'materials': [('ceramic', '#eef1f4', '船壳'), ('wood', '#b98b4a', '甲板'),
                      ('metal', '#8fa2b4', '栏杆和配件'), ('glass', '#26303a', '舷窗和挡风玻璃')],
        'lighting': [('AREA', -30.0, 50.0, 260.0, '#ffffff', 2.6, 'key'),
                     ('AREA', 60.0, 16.0, 80.0, '#dce9ff', 3.5, 'fill'),
                     ('AREA', 160.0, 30.0, 180.0, '#ffffff', 1.6, 'rim')],
        'camera': {'azimuth': -36.0, 'elevation': 12.0, 'fov': 31.0, 'margin': 1.32, 'blur': 2.5},
        'parts': ['船壳是流线体：船头尖、船尾宽，侧面有水线',
                  '甲板分前后两层，边缘有栏杆',
                  '船舱和挡风玻璃，窗是深色的',
                  '船尾有推进器或桨，甲板上有锚和缆桩'],
    },
    'vehicle': {
        'label': '载具 / a vehicle',
        'style': 'vehicle',
        'keywords': ('car', 'truck', 'bus', 'bike', 'motorcycle', 'plane', 'train', 'rocket',
                     '车', '汽车', '卡车', '摩托', '飞机', '火车', '火箭'),
        'palette': [('#b4342c', '主色：车漆'), ('#1b1d21', '轮胎和底盘'), ('#b8bcc2', '玻璃与金属'),
                    ('#e0b23a', '点缀：车灯'), ('#23262b', '背景：暗灰')],
        'materials': [('carpaint', '#b4342c', '车身'), ('glass', '#b8bcc2', '车窗'),
                      ('rubber', '#1b1d21', '轮胎'), ('metal', '#8f959c', '轮毂和排气')],
        'lighting': [('AREA', -25.0, 55.0, 280.0, '#ffffff', 2.4, 'key'),
                     ('AREA', 70.0, 15.0, 80.0, '#dde8ff', 3.0, 'fill'),
                     ('AREA', 160.0, 30.0, 200.0, '#ffffff', 1.4, 'rim')],
        'camera': {'azimuth': -38.0, 'elevation': 9.0, 'fov': 30.0, 'margin': 1.4, 'blur': 2.5},
        'parts': ['车身是一个流线体，车头车尾要收', '四个轮子带轮毂，轮子贴在地面上',
                  '车窗、灯、进气口这些小形体给尺度', '车漆要有高光，底色要压住'],
    },
    'terrain': {
        'label': '山川河流 / mountains and a river',
        'style': 'landscape',
        'keywords': ('mountain', 'mountains', 'river', 'valley', 'landscape', 'canyon', 'terrain',
                     'peak', 'peaks', 'glacier', 'alpine', 'summit', 'mount',
                     '山川', '河流', '山谷', '山脉', '峡谷', '高山', '雪山', '地形', '群山', '山峰', '山峦', '山头'),
        'palette': [('#7a7466', '主色：山体岩石'), ('#4f93aa', '点缀：河水'), ('#e8eef2', '点缀：雪盖'),
                    ('#2f5d3a', '点缀：松林'), ('#9a958a', '结构：巨石')],
        'materials': [('ground', '#7a7466', '山体和地面'), ('stone', '#9a958a', '岩石和巨石'),
                      ('stone', '#e8eef2', '山顶的雪'), ('water', '#4f93aa', '河里的水'),
                      ('foliage', '#2f5d3a', '岸边的松树')],
        'lighting': [('SUN', -58.0, 24.0, 5.0, '#ffd9b0', 3.0, 'key'),
                     ('AREA', 20.0, 26.0, 60.0, '#cfe0ff', 12.0, 'fill'),
                     ('AREA', 140.0, 30.0, 100.0, '#ffe6c0', 10.0, 'rim')],
        'camera': {'azimuth': -22.0, 'elevation': 7.0, 'fov': 33.0, 'margin': 1.10, 'blur': 2.0,
                   'target': (0.0, 0.0, 5.0)},
        'parts': ['地形要有真正的山峰和山谷，不能是一块起伏的板',
                  '山脚要有一片能站东西的平地，石头和树都要落在地上',
                  '河要顺着谷底走，水面低于两岸，能看出是切进地形的',
                  '最高的几座山顶盖雪，坡上长松树，岸边有碎石',
                  '远处要淡下去，不要一堵墙一样的边缘'],
    },
    'grass': {
        'label': '草地平原 / a grassland',
        'style': 'landscape',
        'keywords': ('grassland', 'grass', 'meadow', 'prairie', 'pasture', 'ranch', 'farm', 'plain', 'fields',
                     '草地', '草坡', '草原', '平原', '牧场', '田野', '农场'),
        'palette': [('#6f8f4e', '主色：草坡'), ('#7fb257', '点缀：草簇'), ('#8a5c36', '结构：木栅栏'),
                    ('#9a958a', '点缀：石头'), ('#4f93aa', '点缀：溪水')],
        'materials': [('ground', '#6f8f4e', '草地'), ('foliage', '#7fb257', '草簇'),
                      ('wood', '#8a5c36', '栅栏、谷仓和树干'), ('stone', '#9a958a', '石头'),
                      ('water', '#4f93aa', '溪水'), ('foliage', '#2f5d3a', '树冠')],
        'lighting': [('SUN', -62.0, 20.0, 5.5, '#ffd9b0', 3.0, 'key'),
                     ('AREA', 20.0, 26.0, 60.0, '#cfe0ff', 12.0, 'fill'),
                     ('AREA', 145.0, 30.0, 95.0, '#ffe6c0', 10.0, 'rim')],
        'camera': {'azimuth': -28.0, 'elevation': 6.0, 'fov': 33.0, 'margin': 1.12, 'blur': 2.0,
                   'target': (0.0, 0.0, 2.0)},
        'parts': ['草地要有缓坡和远处的起伏，不要一张平板',
                  '围一圈木栅栏，柱子和横杆要分开做',
                  '几棵孤立的阔叶树，树冠是圆钝的一团',
                  '成片的草簇分几个色阶，不要一样绿',
                  '一条小溪或池塘，岸边有石头'],
    },
    'desert': {
        'label': '沙漠 / a desert',
        'style': 'landscape',
        'keywords': ('desert', 'dune', 'dunes', 'sahara', 'arid', 'oasis', 'badlands',
                     '沙漠', '沙丘', '戈壁', '荒漠', '绿洲'),
        'palette': [('#d9b880', '主色：沙'), ('#a06a44', '结构：岩石'), ('#7a5a3a', '点缀：枯木'),
                    ('#4a7a48', '点缀：仙人掌'), ('#e8c99a', '点缀：远处的沙')],
        'materials': [('ground', '#d9b880', '沙丘'), ('stone', '#a06a44', '风蚀岩'),
                      ('wood', '#7a5a3a', '枯树和枯骨'), ('foliage', '#4a7a48', '仙人掌')],
        'lighting': [('SUN', -52.0, 16.0, 6.0, '#ffd9a0', 2.0, 'key'),
                     ('AREA', 25.0, 22.0, 55.0, '#cfe0ff', 14.0, 'fill'),
                     ('AREA', 150.0, 26.0, 110.0, '#ffe0b0', 10.0, 'rim')],
        'camera': {'azimuth': -30.0, 'elevation': 5.0, 'fov': 33.0, 'margin': 1.12, 'blur': 2.0,
                   'target': (0.0, 0.0, 3.0)},
        'parts': ['沙丘要有脊线和背风的缓面，一眼看出是沙不是土',
                  '几座高瘦的风蚀岩，轮廓不能是球',
                  '仙人掌要有圆柱的身和弯的手臂',
                  '枯树和枯骨做点缀，颜色比沙子暗',
                  '远处的沙丘要更淡更矮，做出层次'],
    },
    'ocean': {
        'label': '森林海洋 / a coast where forest meets sea',
        'style': 'landscape',
        'keywords': ('ocean', 'sea', 'coast', 'coastline', 'shore', 'beach', 'lagoon', 'harbor',
                     'forest', 'seaside', 'island', 'bay',
                     '海洋', '大海', '海岸', '海边', '沙滩', '海岛', '海湾', '森林', '海滨'),
        'palette': [('#2f7a96', '主色：海水'), ('#d8c49a', '点缀：沙滩'), ('#2c5638', '结构：树林'),
                    ('#6d5238', '点缀：浮木'), ('#7f7c74', '点缀：礁石')],
        'materials': [('ground', '#4e6b3f', '岸上的林地'), ('ground', '#d8c49a', '沙滩'),
                      ('foliage', '#2c5638', '树冠'), ('wood', '#6d5238', '浮木'),
                      ('stone', '#7f7c74', '礁石'), ('water', '#2f7a96', '海水')],
        'lighting': [('SUN', -48.0, 18.0, 5.5, '#ffe0b8', 2.5, 'key'),
                     ('AREA', 30.0, 24.0, 55.0, '#cfe0ff', 14.0, 'fill'),
                     ('AREA', 155.0, 28.0, 120.0, '#ffe6c0', 10.0, 'rim')],
        'camera': {'azimuth': -42.0, 'elevation': 10.0, 'fov': 34.0, 'margin': 1.12, 'blur': 2.5,
                   'target': (0.0, 0.0, 2.5)},
        'parts': ['画面要同时有海和岸，一半一半是最差的',
                  '海面有缓慢的起伏，靠近岸边颜色变浅',
                  '沙滩上一排白色的浪花',
                  '岸上是密林，越靠海越密',
                  '海里有露出来的礁石，沙滩上有斜插的浮木'],
    },
    'space': {
        'label': '宇宙星球 / a planet in space',
        'style': 'space',
        'keywords': ('planet', 'space', 'orbit', 'cosmos', 'satellite', 'nebula', 'moon', 'asteroid',
                     'universe', 'celestial', 'galactic', 'rings', 'crater',
                     '宇宙', '星球', '行星', '太空', '卫星', '月球', '陨石', '星环'),
        'palette': [('#8a7f70', '主色：岩壳'), ('#b08a5a', '点缀：沙尘'), ('#e8f0f6', '点缀：冰冠'),
                    ('#7fb4ff', '结构：大气层'), ('#9aa3ad', '点缀：星环')],
        'materials': [('stone', '#8a7f70', '星球表面'), ('ground', '#b08a5a', '沙尘和高原'),
                      ('stone', '#e8f0f6', '极冠的冰'), ('emission', '#7fb4ff', '大气层'),
                      ('metal', '#9aa3ad', '星环')],
        'lighting': [('SUN', -40.0, 30.0, 6.0, '#fff4e2', 2.0, 'key'),
                     ('AREA', 150.0, 20.0, 90.0, '#7fb4ff', 6.0, 'rim'),
                     ('AREA', 20.0, 12.0, 30.0, '#3a5f9a', 8.0, 'fill')],
        'camera': {'azimuth': -28.0, 'elevation': 10.0, 'fov': 34.0, 'margin': 1.06, 'blur': 3.0,
                   'target': (0.0, 0.0, 3.0)},
        'parts': ['星球是一个圆球，表面要有凸起的高原和环形山，不要光溜溜一个球',
                  '南北两端有白色的极冠',
                  '外面套一层发光的稀薄大气',
                  '一圈倾斜的星环，环要有明暗分段',
                  '背景是深空，不能是灰底'],
    },
    'galaxy': {
        'label': '星辰大海 / a sea of stars',
        'style': 'night',
        'keywords': ('galaxy', 'stars', 'starry', 'milky', 'constellation', 'nebula', 'night sky',
                     'starlit', 'lighthouse',
                     '星辰', '星辰大海', '星海', '银河', '星空', '繁星', '夜空', '灯塔'),
        'palette': [('#16283f', '主色：夜海'), ('#eaf0ff', '点缀：星光'), ('#ffd9a0', '结构：灯塔灯'),
                    ('#3b3f46', '点缀：礁石'), ('#0a1020', '背景：夜空')],
        'materials': [('water', '#16283f', '夜里的海'), ('stone', '#3b3f46', '礁石'),
                      ('wood', '#5a4a3c', '灯塔塔身'), ('emission', '#ffd9a0', '灯塔的灯'),
                      ('emission', '#eaf0ff', '星星和月光')],
        'lighting': [('AREA', -40.0, 45.0, 30.0, '#8fb0ff', 1.5, 'key'),
                     ('AREA', 150.0, 25.0, 120.0, '#5f8fff', 1.0, 'rim'),
                     ('AREA', -15.0, 10.0, 40.0, '#ffd9a0', 2.0, 'fill')],
        'camera': {'azimuth': -34.0, 'elevation': 9.0, 'fov': 34.0, 'margin': 1.10, 'blur': 3.5,
                   'target': (0.0, 0.0, 3.0)},
        'parts': ['天上要有几十个大小不一、分布不匀的星，不要排成网格',
                  '一条银河斜着穿过画面，是密集的一串小星点',
                  '月亮偏在一边，不要在正中',
                  '海面要深，近黑发蓝',
                  '一座灯塔站在岸边，顶上的灯发光',
                  '从月亮到画面前方有一条月光落在海面上'],
    },
    'game': {
        'label': '游戏场景 / a game level',
        'style': 'game',
        'keywords': ('game', 'level', 'platformer', 'checkpoint', 'coin', 'portal', 'spawn',
                     '游戏', '关卡', '平台', '金币', '传送', '存档点'),
        'palette': [('#63a84a', '主色：草地'), ('#8d8a83', '结构：石台'), ('#e8b53a', '点缀：金币'),
                    ('#9a6b3c', '点缀：木板'), ('#66e0ff', '点缀：传送门')],
        'materials': [('foliage', '#63a84a', '草地'), ('stone', '#8d8a83', '石台和岩石'),
                      ('wood', '#9a6b3c', '木板和旗杆'), ('metal', '#e8b53a', '金币'),
                      ('emission', '#66e0ff', '传送门')],
        'lighting': [('SUN', -40.0, 48.0, 3.0, '#fff6ea', 8.0, 'key'),
                     ('AREA', 50.0, 28.0, 70.0, '#ffffff', 6.0, 'fill'),
                     ('AREA', 150.0, 32.0, 90.0, '#ffe9c4', 6.0, 'rim')],
        'camera': {'azimuth': -35.0, 'elevation': 14.0, 'fov': 34.0, 'margin': 1.20, 'blur': 2.5,
                   'target': (0.0, 0.0, 2.0)},
        'parts': ['一条能一眼看懂的路线：高台、跳台、再一个高台',
                  '每块台子之间要连得上，不能断开',
                  '台边有检查点旗，旗是三角的',
                  '金币浮在路径上方，扁圆的金色片',
                  '一座发光的传送门：圆环加中间的亮盘',
                  '台上有树，边缘有栅栏或小灯'],
    },
    'nature': {
        'label': '自然景 / a piece of nature',
        'style': 'nature',
        'keywords': ('tree', 'rock', 'lake', 'flower', 'bush', 'plant', 'cloud',
                     '树', '石头', '湖', '花', '灌木', '云'),
        'palette': [('#2f5d3a', '主色：叶绿'), ('#5a4230', '树干和土'), ('#8d8a83', '石头'),
                    ('#7d5f3c', '泥土小径'), ('#ffd9b0', '光：黄昏')],
        'materials': [('foliage', '#2f5d3a', '树冠和草'), ('wood', '#5a4230', '树干'),
                      ('stone', '#8d8a83', '岩石'), ('ground', '#7d5f3c', '地面')],
        'lighting': [('SUN', -70.0, 22.0, 4.5, '#ffd9b0', 3.0, 'key'),
                     ('AREA', 20.0, 25.0, 60.0, '#cfe0ff', 8.0, 'fill')],
        'camera': {'azimuth': -25.0, 'elevation': 9.0, 'fov': 35.0, 'margin': 1.45, 'blur': 2.5},
        'parts': ['地面要起伏，不要一块平板', '主角单独一棵或一块，和背景拉开',
                  '远处放层次不同的背景体', '光从侧后打过来，影子要有方向'],
    },
    'toy': {
        'label': '玩具 / a playful toy',
        'style': 'stylized',
        'keywords': ('toy', 'game', 'cartoon', 'cute', 'candy', 'block', 'lowpoly', 'low-poly', 'brick',
                     '玩具', '积木', '卡通', '可爱', '糖果', '游戏'),
        'palette': [('#f2c14e', '主色：明黄'), ('#e0655a', '点缀：珊瑚红'), ('#7fb2c9', '点缀：湖蓝'),
                    ('#f4efe6', '亮面：奶白'), ('#ffe7d2', '背景：暖粉')],
        'materials': [('matte', '#f2c14e', '主体'), ('plastic', '#e0655a', '次级形体'),
                      ('rubber', '#7fb2c9', '小配件')],
        'lighting': [('SUN', -40.0, 55.0, 2.6, '#fff6ea', 9.0, 'key'),
                     ('AREA', 50.0, 25.0, 60.0, '#ffffff', 4.0, 'fill')],
        'camera': {'azimuth': -30.0, 'elevation': 20.0, 'fov': 30.0, 'margin': 1.4, 'blur': 3.0},
        'parts': ['圆角外形，不要直角', '两三个颜色分区，主体色最大面积',
                  '表情或图案给一点识别度', '软阴影，背景干净'],
    },
}

# Modifiers that change the look whatever the subject is.
MODIFIERS = [
    ('night', ('night', '夜晚', '晚上', '夜色', '月光', '星星'), {
        'style': 'night',
        'notes': ['整体压暗', '窗、灯、屏幕用发光材质做光源', '加冷色月光做轮廓光'],
        'extra_materials': [('emission', '#ffcf8a', '灯光和窗户')]}),
    ('cute', ('cute', '可爱', '萌', '治愈', 'soft'), {
        'style': 'stylized',
        'notes': ['大圆角', '粉彩色，饱和度低一点', '柔和大面积柔光']}),
    ('scifi', ('sci-fi', 'scifi', 'cyberpunk', '赛博', '科幻', '未来', '机甲'), {
        'style': 'character',
        'notes': ['冷色金属加霓虹发光条', '暗背景加边缘光', '加一点雾感']}),
    ('rustic', ('rustic', '乡村', '原始', '手工', '旧', 'wooden', '木'), {
        'notes': ['粗糙木纹和低饱和度', '暖光加一点黄', '加磨损的边角']}),
    ('realistic', ('realistic', 'photoreal', '真实', '写实', '照片'), {
        'notes': ['物理材质和真实比例', '大面积柔光加小面积硬光', '贴图细节多一点']}),
    ('luxury', ('luxury', 'premium', '高端', '奢华', '精致'), {
        'notes': ['深色加金属或玻璃', '一盏强边缘光', '背景干净，构图留白']}),
]

# Plain words and the 3D word they stand for.
GLOSSARY = [
    ('木头、木质、原木', 'material "wood"', '木纹贴图 + 暖色 + 粗糙度 0.5'),
    ('金属、铁、钢', 'material "metal"', '高金属度 + 低粗糙度，边缘要有高光'),
    ('玻璃、水晶', 'material "glass"', '透明 + 折射'),
    ('石头、石材、岩石', 'material "stone"', '颗粒感贴图 + 高粗糙度'),
    ('布、绒、棉', 'material "fabric"', '高粗糙度 + 轻微光泽'),
    ('发光、灯、亮着', 'material "emission"', '自发光，是夜景的焦点'),
    ('晚上、夜景', 'style "night"', '压暗环境 + 暖光点缀'),
    ('黄昏、金色时段', 'style "nature"', '低角度暖阳 + 物理天空'),
    ('干净、影棚、白背景', 'style "studio"', '无缝背景 + 三点布光'),
    ('真实比例', 'metres', '一个模型里所有部件用同一个单位'),
    ('接地、不悬空', 'ground z = 0', '所有部件都站在 z = 0 或叠在别的部件上'),
    ('倒角、圆角', 'bevel_box', '大面用倒角长方体，棱边才接得住光'),
    ('三分之四视角', 'camera azimuth -30', '不正对着拍，形体才有厚度'),
    ('浅景深、虚化', 'camera blur', '背景虚化，主体跳出来'),
    ('贴图', 'texture', '程序生成的木纹、石纹、布纹'),
]

# When two modifiers both change the style, the stronger signal wins.
STYLE_PRIORITY = {'night': 30, 'scifi': 20, 'cute': 10}

# Things a model must have so it does not look cheap.
QUALITY_CHECKLIST = [
    '每个部件都要有 name 和 color；同一角色的部件用同一个材质。',
    '主体至少四五个次级形体（部件、把手、底座、接缝），不能是一个方块。',
    '大块面用 bevel_box 倒角，不要直角 box。',
    '至少三种材质：主体、结构、点缀；点缀用饱和色做视觉焦点。',
    '给出环境：地面、底座或背景物件，模型不要凭空悬着。',
    '相接的部件要精确贴合（差值小于 0.001），否则会被报成穿模或近失。',
    '相机用三分之四视角（azimuth 不为 0），主体不要正好在画面正中。',
    '给每个物体一个明确的英文名，风格就是靠名字和材质判断的。',
]

SUGGESTION_TEMPLATE = [
    '做一个「{subject}」，风格是「{style}」',
    '一个「{subject}」，{palette_note}，{light_note}',
    '帮我搭一个「{subject}」的模型，要有材质和灯光，最后给我成品图',
]


def _match(text: str, words) -> bool:
    lowered = text.lower()
    parts = [p for p in re.sub(r'[^\w\u4e00-\u9fff]+', ' ', lowered).split() if p]
    for word in words:
        if word.isascii():
            if word in parts or (len(word) > 4 and word in lowered):
                return True
        elif word in lowered:
            return True
    return False


# Words that hint at a subject but do not by themselves make the request about it.
# "平台" is a deck as often as it is a game platform; "peak" is a mountain peak but
# also a peak value; "space" is a gap. They only count when a strong word backs them
# up or when several of them point the same way. Without this a request for a yacht
# with a deck platform came out as a whole game level.
WEAK_KEYWORDS = {
    'game': ('level', 'platform', 'platformer', 'portal', 'spawn', 'coin', '平台', '金币', '传送', '存档点'),
    'terrain': ('mount', 'peak', 'peaks', 'summit', 'alpine', 'mountains'),
    'vehicle': ('tank', 'train', 'rocket'),
    'space': ('space', 'rings', 'crater'),
    'ocean': ('bay', 'forest', 'island', 'harbor'),
    'grass': ('plain', 'fields', 'farm', 'ranch', 'pasture'),
    'desert': ('arid',),
    'galaxy': ('stars', 'starry', 'milky', 'constellation', 'lighthouse'),
}


def detect_subject(request: str) -> tuple[str | None, list[str]]:
    """Which subject the request is about, and which words gave it away.

    When two subjects match the same number of words, the more specific one wins: a
    request that says both "galaxy" and "sea" is about the galaxy, not about the sea.
    """
    text = str(request or '')
    best, hits, best_score = None, [], (-1, -1)
    for key, entry in SUBJECTS.items():
        found = [w for w in entry['keywords'] if _match(text, (w,))]
        if not found:
            continue
        weak = WEAK_KEYWORDS.get(key, ())
        strong = [w for w in found if w not in weak]
        # One weak word is not enough to make the whole request about this subject.
        if not strong and len(found) < 2:
            continue
        score = (len(found), max(len(w) for w in found))
        if score > best_score:
            best, hits, best_score = key, found, score
    return best, hits


def detect_modifiers(request: str) -> list[tuple[str, dict, list[str]]]:
    """Which look modifiers the request asks for."""
    text = str(request or '')
    found = []
    for key, words, effect in MODIFIERS:
        hit = [w for w in words if _match(text, (w,))]
        if hit:
            found.append((key, effect, hit))
    return found


def _style_for(subject: str | None, modifiers, hint: str | None) -> tuple[str, list[str]]:
    reasons = []
    style = SUBJECTS[subject]['style'] if subject else 'studio'
    if subject:
        reasons.append(f'主体是{SUBJECTS[subject]["label"]}，默认用 "{style}" 风格')
    # The strongest signal wins: a time of day says more about the picture than a mood.
    ranked = sorted((m for m in modifiers if 'style' in m[1]),
                    key=lambda m: STYLE_PRIORITY.get(m[0], 0), reverse=True)
    for key, effect, hit in ranked[:1]:
        style = effect['style']
        reasons.append(f'你说要{"、".join(hit)}，换成 "{style}" 风格')
    for key, effect, hit in modifiers:
        if 'style' not in effect and effect.get('notes'):
            reasons.append(f'你说要{"、".join(hit)}：{"；".join(effect["notes"])}')
    if hint and hint not in ('', 'auto'):
        style = hint
        reasons.append(f'指定了 "{hint}" 风格')
    return style, reasons


def _palette_for(subject: str | None, modifiers) -> list[tuple[str, str]]:
    if subject:
        return list(SUBJECTS[subject]['palette'])
    return [('#c49a6c', '主体：木头'), ('#3a3d42', '结构：深灰'), ('#d9a441', '点缀：暖黄'),
            ('#e8e2d8', '亮面：米白'), ('#dfe4ea', '背景：冷灰')]


def _materials_for(subject: str | None, modifiers) -> list[dict]:
    materials: list[dict] = []
    if subject:
        for kind, color, use in SUBJECTS[subject]['materials']:
            materials.append({'kind': kind, 'color': color, 'use': use})
    else:
        materials = [{'kind': 'wood', 'color': '#c49a6c', 'use': '主体'},
                     {'kind': 'metal', 'color': '#3a3d42', 'use': '结构'},
                     {'kind': 'plastic', 'color': '#d9a441', 'use': '点缀'}]
    for _key, effect, _hit in modifiers:
        for kind, color, use in effect.get('extra_materials', []):
            materials.append({'kind': kind, 'color': color, 'use': use})
    return materials


def _lighting_for(subject: str | None, modifiers, style: str) -> list[dict]:
    if subject:
        raw = SUBJECTS[subject]['lighting']
    else:
        raw = [('AREA', -45.0, 45.0, 220.0, '#fff1e0', 1.4, 'key'),
               ('AREA', 60.0, 22.0, 60.0, '#dbe7ff', 3.0, 'fill'),
               ('AREA', 160.0, 38.0, 140.0, '#ffffff', 1.0, 'rim')]
    # A style the user asked for sets the light; the subject only sets it when the style
    # says nothing about it.
    if style in STYLE_LIGHTS:
        raw = STYLE_LIGHTS[style]
    lights = []
    for kind, azimuth, elevation, energy, color, size, role in raw:
        lights.append({'kind': kind, 'azimuth': azimuth, 'elevation': elevation, 'energy': energy,
                       'color': color, 'size': size, 'role': role})
    return lights


# Light and camera plans that belong to a style rather than to a subject.
STYLE_LIGHTS = {
    'night': [('AREA', -40.0, 35.0, 40.0, '#a9c4ff', 1.5, 'key'),
              ('AREA', 150.0, 25.0, 140.0, '#6fa8ff', 1.0, 'rim'),
              ('AREA', -20.0, 8.0, 25.0, '#ffb066', 2.0, 'fill')],
    'character': [('AREA', -40.0, 40.0, 240.0, '#fff0e0', 1.2, 'key'),
                  ('AREA', 55.0, 12.0, 50.0, '#cfe0ff', 3.0, 'fill'),
                  ('AREA', 150.0, 45.0, 280.0, '#ffffff', 0.8, 'rim')],
    'studio': [('AREA', -45.0, 48.0, 200.0, '#fff1e0', 1.2, 'key'),
               ('AREA', 60.0, 24.0, 45.0, '#dbe7ff', 4.0, 'fill'),
               ('AREA', 160.0, 45.0, 170.0, '#ffffff', 0.8, 'rim')],
    'stylized': [('SUN', -40.0, 55.0, 2.6, '#fff6ea', 9.0, 'key'),
                 ('AREA', 50.0, 25.0, 60.0, '#ffffff', 4.0, 'fill'),
                 ('AREA', 150.0, 30.0, 80.0, '#ffffff', 1.5, 'rim')],
    'landscape': [('SUN', -50.0, 32.0, 4.2, '#fff6e8', 1.6, 'key'),
                  ('AREA', 30.0, 22.0, 70.0, '#dce9ff', 14.0, 'fill'),
                  ('AREA', 145.0, 30.0, 110.0, '#ffeccf', 10.0, 'rim')],
    'space': [('SUN', -40.0, 30.0, 6.0, '#fff4e2', 2.0, 'key'),
              ('AREA', 150.0, 20.0, 90.0, '#7fb4ff', 6.0, 'rim'),
              ('AREA', 20.0, 12.0, 30.0, '#3a5f9a', 8.0, 'fill')],
    'game': [('SUN', -40.0, 48.0, 3.0, '#fff6ea', 8.0, 'key'),
             ('AREA', 50.0, 28.0, 70.0, '#ffffff', 6.0, 'fill'),
             ('AREA', 150.0, 32.0, 90.0, '#ffe9c4', 6.0, 'rim')],
}

STYLE_CAMERA = {
    'night': {'azimuth': -30.0, 'elevation': 10.0, 'fov': 32.0, 'margin': 1.4, 'blur': 4.0},
    'character': {'azimuth': -25.0, 'elevation': 10.0, 'fov': 30.0, 'margin': 1.4, 'blur': 5.0},
    'studio': {'azimuth': -34.0, 'elevation': 14.0, 'fov': 30.0, 'margin': 1.35, 'blur': 4.5},
    'stylized': {'azimuth': -32.0, 'elevation': 20.0, 'fov': 28.0, 'margin': 1.4, 'blur': 3.0},
    'vehicle': {'azimuth': -38.0, 'elevation': 8.0, 'fov': 28.0, 'margin': 1.45, 'blur': 2.5},
    'interior': {'azimuth': -30.0, 'elevation': 11.0, 'fov': 36.0, 'margin': 1.5, 'blur': 3.5},
    'architectural': {'azimuth': -38.0, 'elevation': 6.0, 'fov': 32.0, 'margin': 1.5, 'blur': 0.0},
    'nature': {'azimuth': -30.0, 'elevation': 4.0, 'fov': 30.0, 'margin': 1.14, 'blur': 2.0},
    'landscape': {'azimuth': -28.0, 'elevation': 6.0, 'fov': 33.0, 'margin': 1.14, 'blur': 2.0},
    'space': {'azimuth': -28.0, 'elevation': 10.0, 'fov': 34.0, 'margin': 1.06, 'blur': 3.0},
    'game': {'azimuth': -35.0, 'elevation': 14.0, 'fov': 34.0, 'margin': 1.20, 'blur': 2.5},
}


def _camera_for(subject: str | None, modifiers, style: str) -> dict:
    camera = dict(SUBJECTS[subject]['camera']) if subject else {
        'azimuth': -32.0, 'elevation': 14.0, 'fov': 32.0, 'margin': 1.4, 'blur': 3.5}
    if style in STYLE_CAMERA:
        merged = dict(STYLE_CAMERA[style])
        # The style sets the shot; the subject still says what the camera looks at.
        if 'target' in camera:
            merged['target'] = camera['target']
        camera = merged
    if any(key == 'cute' for key, _e, _h in modifiers):
        camera['elevation'] = max(camera['elevation'], 18.0)
    return camera


def _parts_for(subject: str | None) -> list[str]:
    if subject:
        return list(SUBJECTS[subject]['parts'])
    return ['主体分成几个能看出功能的部件', '加一个底座或支撑', '加一个小配件做视觉焦点',
            '给一个环境（地面或背景物件）']


# The subject builders that a starter script can call. Each one returns a model that is
# already finished: named parts, materials, colours and a light and camera plan.
BUILDERS = {
    'cabin': ('details', 'cabin', 'a log cabin with log walls, a shingled roof, a porch, lit windows, '
                               'a chimney, a path and pines around it'),
    'furniture': ('subjects', 'chair', 'a chair with turned legs, a slatted back, stretchers and a cushion'),
    'product': ('subjects', 'bottle', 'a perfume bottle with shoulders, a collar, a stopper and a label'),
    'character': ('subjects', 'robot', 'a toy robot with a visor, a chest panel, jointed arms and legs'),
    'vehicle': ('subjects', 'car', 'a small car with a cabin, windows, wheels with hubs and lit headlights'),
    'toy': ('subjects', 'toy', 'a stacking toy with colour zones and a face'),
    'terrain': ('scenes', 'mountain_river', 'a mountain valley with a river running through it, '
                                         'snow-capped peaks, conifers on the banks and boulders'),
    'grass': ('scenes_land', 'grassland', 'a rolling grassland with a stream, a wooden fence, '
                                          'broadleaf trees, grass tufts and a barn'),
    'desert': ('scenes_land', 'desert', 'dunes of sand with wind-carved rocks, cacti and dead trees'),
    'ocean': ('scenes_water', 'forest_sea', 'a coastline where a forest meets the sea, with waves, '
                                            'reefs and driftwood along the shore'),
    'space': ('scenes_sky', 'planet', 'a planet in space with ice caps, a glowing atmosphere '
                                      'and a tilted ring of debris'),
    'galaxy': ('scenes_water', 'starry_sea', 'a night sea under a sky of stars, with a moon path '
                                             'across the water and a lighthouse on the shore'),
    'game': ('scenes_sky', 'game_level', 'a platform game level of linked platforms, coins, '
                                         'checkpoint flags and a glowing portal'),
    'nature': ('details', 'cabin', 'a log cabin with log walls, a shingled roof, a porch, lit windows, '
                                   'a chimney, a path and pines around it'),
}

# The arguments a builder takes, in the order the signature expects them. The number is
# the place of the material in the brief's list; None means the builder makes its own.
BUILDER_ARGS = {
    'cabin': [('wood', 0), ('dark', 1), ('stone', 2), ('foliage', 3), ('glow', 4), ('metal', None)],
    'chair': [('wood', 0), ('dark', 1), ('fabric', 2), ('metal', 3)],
    'bottle': [('body', 0), ('glass', 1), ('metal', 2), ('accent', 3)],
    'robot': [('shell', 0), ('joint', 1), ('accent', None), ('glow', 3)],
    'car': [('paint', 0), ('glass', 1), ('rubber', 2), ('metal', 3)],
    'toy': [('main', 0), ('accent', 1), ('rubber', 2)],
    'mountain_river': [('ground', 0), ('rock', 1), ('snow', 2), ('water_mat', 3), ('foliage', 4)],
    'grassland': [('ground', 0), ('grass', 1), ('wood', 2), ('stone', 3), ('water_mat', 4),
                  ('foliage', 5)],
    'desert': [('sand', 0), ('rock', 1), ('wood', 2), ('cactus', 3)],
    'forest_sea': [('ground', 0), ('sand', 1), ('foliage', 2), ('wood', 3), ('rock', 4),
                   ('water_mat', 5)],
    'starry_sea': [('water_mat', 0), ('rock', 1), ('wood', 2), ('glow', 3), ('star_mat', 4)],
    'planet': [('rock', 0), ('dust', 1), ('ice', 2), ('glow', 3), ('metal', 4)],
    'game_level': [('grass', 0), ('stone', 1), ('wood', 2), ('gold', 3), ('glow', 4)],
}


def starter_script(brief: dict) -> str:
    """A runnable script that already builds a good model, not a set of blanks.

    The script calls one of the built-in builders, so the model that comes out has the
    parts, the materials and the light of the brief. Change what is written after the
    builder call to make it yours.
    """
    subject = brief.get('subject')
    builder = BUILDERS.get(subject)
    lines = ['from spatial3d import kit as k', '']
    if builder:
        module, function, description = builder
        lines.append(f'# {description}')
        lines.append(f'from spatial3d import {module} as {module}')
        lines.append('')
    lines.append('s = k.Scene()')
    lines.append('')
    lines.append('# --- materials ---')
    material_names: list[str] = []
    for index, material in enumerate(brief['materials']):
        name = f'mat{index + 1}'
        material_names.append(name)
        lines.append(f"{name} = s.material('{name}', '{material['kind']}', '{material['color']}')"
                     f"  # {material['use']}")
    lines.append('')
    lines.append('# --- lights ---')
    for light in brief['lighting']:
        size = f", size={light['size']}" if light['kind'] == 'AREA' else ''
        angle = f", angle={light['size']}" if light['kind'] == 'SUN' else ''
        lines.append(f"s.light('{light['kind']}', azimuth={light['azimuth']}, elevation={light['elevation']}, "
                     f"energy={light['energy']}, color='{light['color']}'{size}{angle}, role='{light['role']}')")
    lines.append('')
    lines.append('# --- camera ---')
    camera = brief['camera']
    target = camera.get('target')
    aim = f", target=({target[0]}, {target[1]}, {target[2]})" if target else ''
    lines.append(f"s.set_camera(azimuth={camera['azimuth']}, elevation={camera['elevation']}, "
                 f"fov={camera['fov']}, margin={camera['margin']}, blur={camera['blur']}{aim})")
    lines.append('')
    lines.append('# --- the model ---')
    if builder:
        module, function, _description = builder
        args = []
        for argument, index in BUILDER_ARGS.get(function, []):
            value = material_names[index] if index is not None and index < len(material_names) else 'None'
            args.append(f'{argument}={value}')
        lines.append(f'{module}.{function}(s, {", ".join(args)})')
        lines.append('')
        lines.append('# Change what you like: the parts are named, so you can move or replace one.')
        lines.append('# e.g. s.objects[3].color = "#d9a441"')
    else:
        for part in brief['parts']:
            lines.append(f'# TODO: {part}')
        lines.append('# Give every object a name and a colour, and finish it with a material, e.g.')
        lines.append("# k.finish(s.add(k.bevel_box((0.4, 0.4, 0.5), 0.01, pos=(0, 0, 0), name='part', color='#c49a6c')), mat1)")
    lines.append('')
    lines.append('scene = s')
    return '\n'.join(lines)


def build_brief(request: str, style: str | None = None) -> dict:
    """Read a plain request and write out a brief an agent can build from."""
    subject, subject_hits = detect_subject(request)
    modifiers = detect_modifiers(request)
    chosen_style, reasons = _style_for(subject, modifiers, style)
    palette = _palette_for(subject, modifiers)
    materials = _materials_for(subject, modifiers)
    lighting = _lighting_for(subject, modifiers, chosen_style)
    camera = _camera_for(subject, modifiers, chosen_style)
    parts = _parts_for(subject)
    notes = [note for _key, effect, _hit in modifiers for note in effect.get('notes', [])]
    subject_label = SUBJECTS[subject]['label'] if subject else '一个通用主体'
    from .intent import plan_text, decompose
    design = decompose(request)
    suggestions = [
        text.format(subject=subject_label.split(' / ')[0], style=chosen_style,
                    palette_note=palette[0][1], light_note=notes[0] if notes else '光线要有方向')
        for text in SUGGESTION_TEMPLATE
    ]
    return {
        'request': str(request or ''),
        'subject': subject,
        'subject_label': subject_label,
        'style': chosen_style,
        'reasons': reasons,
        'palette': [{'color': color, 'use': use} for color, use in palette],
        'materials': materials,
        'lighting': lighting,
        'camera': camera,
        'parts': parts,
        'notes': notes,
        'checklist': list(QUALITY_CHECKLIST),
        'glossary': [{'words': words, 'term': term, 'note': note} for words, term, note in GLOSSARY],
        'suggestions': suggestions,
        'hits': subject_hits,
        'modifiers': [key for key, _e, _h in modifiers],
        'design': design,
        'designText': plan_text(design),
        'script': '',
    }


def brief_text(brief: dict) -> str:
    """The brief in words, for the model to read."""
    lines = [f'YOUR REQUEST: {brief["request"]}', f'READ AS: {brief["subject_label"]}']
    for reason in brief['reasons']:
        lines.append(f'  - {reason}')
    lines.append(f'LOOK: style "{brief["style"]}".')
    lines.append('PALETTE: ' + '; '.join(f'{p["color"]} ({p["use"]})' for p in brief['palette']) + '.')
    lines.append('MATERIALS: ' + '; '.join(f'{m["kind"]} {m["color"]} for {m["use"]}' for m in brief['materials']) + '.')
    lines.append('LIGHTING: ' + '; '.join(
        f'{l["role"]} {l["kind"]} azimuth {l["azimuth"]}, elevation {l["elevation"]}, '
        f'energy {l["energy"]}, {l["color"]}' for l in brief['lighting']) + '.')
    camera = brief['camera']
    lines.append(f'CAMERA: azimuth {camera["azimuth"]}, elevation {camera["elevation"]}, fov {camera["fov"]}, '
                 f'margin {camera["margin"]}, blur {camera["blur"]}.')
    if brief['notes']:
        lines.append('NOTES: ' + '; '.join(brief['notes']) + '.')
    lines.append('THE MODEL MUST HAVE:')
    for part in brief['parts']:
        lines.append(f'  - {part}')
    design = brief.get('designText') or ''
    if design:
        lines.append(design)
    lines.append('QUALITY BAR (every model, whatever the subject):')
    for item in brief['checklist']:
        lines.append(f'  - {item}')
    lines.append('3D WORDS USED HERE:')
    for entry in brief['glossary']:
        lines.append(f'  - {entry["words"]} -> {entry["term"]} ({entry["note"]})')
    if brief['suggestions']:
        lines.append('IF THE USER WANTS TO ASK FOR MORE NEXT TIME:')
        for suggestion in brief['suggestions']:
            lines.append(f'  - {suggestion}')
    return '\n'.join(lines)
