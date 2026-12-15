---
name: spatial3d
description: 检查、渲染、搭建、修复 3D 模型，并把模型成品化（材质、贴图、灯光、骨骼、动画、唯美渲染），同时给出空间关系与外观测量。
whenToUse: 需要生成、修改、检查或美化 3D 模型（OBJ、STL、PLY、OFF、glTF、GLB），或需要判断模型有没有破洞、悬浮、穿模、未对齐，以及比例、配色、棱边、轮廓是否合理时。
---

# 3D 空间感知

工具：`spatial3d_brief`、`spatial3d_inspect`、`spatial3d_distances`、`spatial3d_render`、`spatial3d_build`、`spatial3d_finish`、`spatial3d_repair`、`spatial3d_aesthetics`。

## 工作流

1. 先把用户的说法翻译成建模简报：`spatial3d_brief`，参数是用户原话 `request`。它读出主体、风格、配色（每个颜色带用途）、材质、灯光、相机、模型必须有的部件、通用质量清单、3D 术语表，还给一段已经带好配色灯光的起始脚本。返回文本里还有一段 `SCENE PLAN`：把一句话拆成「骨架 / 中层 / 细节」三层元素、各自数量区间和「为什么要有它」，外加还没想完的 `KEEP THINKING` 提示（见下面「意图拆解与空间复查」）。用户的说法含糊、或者不知道 3D 术语时，先跑这一步；用户已经说清楚了（“夜晚的金属机器人”），也要跑，它会给出该有的部件和灯光角度。
2. 写脚本建模：`spatial3d_build`。脚本以 `from spatial3d import kit as k` 开头，把成品放进变量 `scene`。按简报里的配色、材质、灯光和相机写，部件清单逐条落实。它保存成品模型，并返回检查报告、外观测量、成品图（`pictures` 里 role 为 `beauty`）和多视角图（role 为 `views`）。
3. 先修 error：悬浮、穿模、破洞、开口边、非流形、沉入地面。报告里每条 issue 都带位置。warning 里的 `gap` 是两个部件几乎贴在一起却没碰到的缝，`snap` 能把它接上。
4. 再看图：成品图看材质、光影和整体效果；多视角图确认形状和比例；要在图上定位问题时用 `spatial3d_render` 并打开 `markIssues`。
5. 改脚本重建，直到 error 为 0，然后处理外观测量里的标记。标记就是审美门槛：`one_colour`、`one_material`、`too_simple`、`few_parts`、`plain_silhouette`、`busy_palette`、`low_contrast`、`cramped`、`flat_lighting`、`dead_on_camera`、`wide_angle`、`high_camera`、`small_subject`、`emission_overload` 这些都要改掉。
6. 已有文件：`spatial3d_inspect` 检查，`spatial3d_repair` 修复（结果另存到 `out`），`spatial3d_finish` 成品化。
7. 白模只在用户明确要求时用：`style: 'clay'` 或 `whitebox: true`。默认交付的是成品图，不是白模。

## 审美门槛

每个模型都要过这一关（`spatial3d_brief` 的 `checklist` 里是同一份）：

1. 每个部件都有 `name` 和 `color`，同一角色的部件共用一个材质。
2. 主体至少四五个次级形体（部件、把手、底座、接缝），不能是一个方块。
3. 大块面用 `bevel_box` 倒角，不要直角 `box`。
4. 至少三种材质：主体、结构、点缀；点缀用饱和色做视觉焦点。
5. 给出环境：地面、底座或背景物件，模型不要凭空悬着。
6. 相接的部件精确贴合（差值小于 0.001），否则会被报成穿模或近失。
7. 相机用三分之四视角（azimuth 不为 0），主体不要正好在画面正中；焦距 30 到 35 度。
8. 灯要有层次：一盏主光、一盏补光、一盏轮廓光；不要只有一盏顶光。

### 现成的细节库

引擎里带了一套做好了的零件和成品，别从零手搓：

- `from spatial3d import details`：零件级的做法。`details.cabin(scene, wood=..., dark=..., stone=..., foliage=..., glow=..., metal=...)` 一次建出林中小屋（约 190 个部件：原木墙、石基座、瓦垄屋顶、门廊、发光窗、门、灯笼、烟囱、石径、松树、柴堆）；`details.window`、`details.door`、`details.lantern`、`details.pine`、`details.rock`、`details.bush`、`details.woodpile` 等可以单独拿来用。
- `from spatial3d import subjects`：整件成品。`subjects.chair`、`subjects.bottle`、`subjects.robot`、`subjects.car`、`subjects.toy`，每个 20 到 30 个部件，关节精确、每件都有名字和配色。

### 现成的场景环境库

引擎里还带了一套整幅景观的 builder。它们不是一个小物件，是一片有地形、有水、有植被、有层次的场景。`spatial3d_brief` 认出主题时会直接给出调用它们的起始脚本。

- `from spatial3d import scenes`：`scenes.mountain_river(scene, ground=..., rock=..., snow=..., water_mat=..., foliage=...)` 建出山川河流：几座有平顶的山峰（顶上盖雪）、谷底一条会跌水的河、两岸的松树和碎石。
- `from spatial3d import scenes_land`：`scenes_land.grassland(scene, ground=..., grass=..., wood=..., stone=..., water_mat=..., foliage=...)` 是草地平原（缓坡、小溪、木栅栏、阔叶树、草簇、谷仓）；`scenes_land.desert(scene, sand=..., rock=..., wood=..., cactus=...)` 是沙漠（成片沙丘、风蚀岩、仙人掌、枯树）。
- `from spatial3d import scenes_water`：`scenes_water.forest_sea(scene, ground=..., sand=..., foliage=..., wood=..., rock=..., water_mat=...)` 是森林海洋（海岸线、浪花、密林、礁石、浮木）；`scenes_water.starry_sea(scene, water_mat=..., rock=..., wood=..., glow=..., star_mat=...)` 是星辰大海（夜空繁星、银河、月亮、海上灯塔和月光带）。
- `from spatial3d import scenes_sky`：`scenes_sky.planet(scene, rock=..., dust=..., ice=..., glow=..., metal=...)` 是宇宙星球（球体、地表凸起、极冠、大气层、倾斜星环）；`scenes_sky.game_level(scene, grass=..., stone=..., wood=..., gold=..., glow=...)` 是游戏场景（连成一条路的平台、金币、检查点旗、传送门）。

场景 builder 自带地形网格、水体、散布三样原语，也可以在自己的脚本里用：

- `scenes.terrain(scene, size=(w, h), height=None, resolution=48, material=None, name=..., color=None, bottom=0.0, clearance=0.2)`：用高度函数 `f(x, y) -> z` 造一块封闭的实心地形。
- `scenes.water(scene, size=..., level=..., bottom=..., swell=..., seed=...)`：一块封闭的水体。
- `scenes.ribbon(scene, path, half_width=..., level=..., bottom=..., material=None, name=...)`：沿 `[(x, y), ...]` 铺一条封闭的水带（河、路）。
- `scenes.surface_height(mesh, x, y)`：量地形网格在一点的真实高度。放在地上的石头、树、草必须用这个高度再加 0.02 到 0.04 的抬升，不能用自己写的解析高度函数，否则会陷进去或者浮空。
- `scenes.with_shelves(base, spots)`：在高度函数上挖出平地台，`spots` 是 `[(x, y, radius), ...]`，让东西站得住。
- `scenes.ground_height(base, size, falloff=..., clearance=...)`：给高度函数包一层，让地形边缘向地平线沉下去。
- `scenes.scatter_rocks(scene, spots, material, ...)`、`scenes.scatter_trees(scene, spots, material, ..., kind='conifer'|'broadleaf')`：`spots` 是 `[(x, y, z), ...]`，z 必须是底面高度。

`spatial3d_brief` 给的起始脚本就是调用这些 builder，脚本跑完直接得到一个有细节的模型。要改的是它的参数（尺寸、配色）和在它之后追加自己的零件，不要把一个 builder 拆成几个方盒子重写。

要额外加分，就在成品上加**视觉焦点**：一盏亮着的灯、一块亮色面板、一片反光金属、一朵红花。焦点是让人第一眼停下来的那个东西，缺了它再细的模型也只是「正确」。

用户不懂术语时，回答里把术语说成人话：说“木头材质”而不是只说 `wood`，说“窗户发光”而不是只说 `emission`。`spatial3d_brief` 的 `glossary` 里有对照。

不确定两个物体是否接触、是刚好贴上还是穿模、还是留着缝时，用 `spatial3d_distances`（带碰撞检测）。每一对部件给一个状态：

- `TOUCHING`：接触，刚刚好（无缝隙、无重叠），并给出接触点。
- `PENETRATING`：接触但穿模（碰撞），给出重叠深度、穿进去的比例和位置；报告开头有 `COLLISION: yes ...` 列出所有互相穿入的对（没有就写 `COLLISION: none`）。
- `GAP`：没有接触，给出距离、最近点，以及把它合上的移动向量。

`objects` 传对象名就是对这个组合做接触检查：名字里的物体之间每一对都会列出，不管离多远（远也照样报 `GAP` 和距离）；不传时只列 5% 对角线以内的缝隙（`within` 可改）和所有接触，同一个物体内部的各个连通块之间也比较。检查报告里的 `gap` warning 只报“本该接上却差了一点”的缝：缝隙要比两个部件在分开方向上的尺寸小得多（十分之一以内），门板离deck 十几厘米那种正常间距不算。

接缝的修法：`spatial3d_repair` 带 `objects` 和 `target` 跑 `snap`，把物体精确吸到目标上（`mode`: `nearest` 最近方向、`on` 放到目标顶上、`center` 在 x、y 上对中）；`separate` 把互相穿入的物体沿最短的轴向移出来，刚好碰到不再重叠。不带 `objects` 时 `snap`、`separate` 自动处理所有悬空或重叠的物体。

`spatial3d_render`、`spatial3d_build`、`spatial3d_finish` 的结果末尾有一行 `Result: finished ...; style ...; whitebox ...; errors ...; warnings ...; info ...`，用它判断是否出了成品图、用了哪种风格、还有几个 error。`spatial3d_render` 和 `spatial3d_finish` 不会改动输入文件；`spatial3d_build` 要求白模时，保存下来的模型也是白模，要成品模型就重新构建一次。

## 意图拆解与空间复查

用户说一句「画一座山峰」，不要只建一个山体。`spatial3d_brief` 的返回文本里有一段 `SCENE PLAN`（来自 `spatial3d.intent.decompose`），它把这句话拆成三层：

- 骨架（先把大形立住）：主峰、远山
- 中层（撑起轮廓）：山脊裸岩、松树、阔叶树、溪流
- 细节（近看才有东西）：灌木、草丛、野花、瀑布、飞鸟、倒木、蘑菇、水边石

每条都写了「为什么要有它」和该有多少个（`x1..5` 这样的区间）。后面还有一段 `KEEP THINKING`，列的是这个计划**还没回答**的问题（要不要雾带、瀑布下面要不要水潭、鸟该在什么高度）。把这些当提示，而不是当上限，按主题自由补充。

脚本里可以直接调：

```python
from spatial3d import intent

design = intent.decompose('画一座山峰')   # {'elements': [...], 'more': [...]}
print(intent.plan_text(design))          # 给人看的计划文本
```

**任何名词都有计划，不用为每个名词加一个 builder。** 没有专门场景主题的名词（游艇、潜水艇、小鸟、外星人、铁塔、咖啡杯、松树、机械臂……）会由 `spatial3d.archetype` 按**家族**给出部件语法：

- vessel（船 / 潜航器）：船壳、甲板、船舱、舷窗、推进器、栏杆和系泊件、水线
- creature（生物）：躯干、头、眼睛、喙、四肢/翅膀、尾巴、表面花纹
- vehicle（车辆 / 飞行器）：车身、座舱车窗、轮子/履带、车灯、格栅尾翼
- machine（机械 / 机甲）：主体、关节、肢体、传感器、装甲板、散热格栅、线缆
- structure（建筑）：主体、屋顶、门窗、基座、装饰件
- container（容器）：主体、口盖、装饰/标签、材质
- plant（植物）：树干、树冠、分枝、花果
- object（兜底）：主体、结构件、细节、点缀

每个元素都带「为什么要有它」和数量区间；`intent.decompose(req)['archetype']` 会告诉你命中了哪个家族。照表用 `k` 的原语搭即可 —— 家族是有限的，名词是无限的。

**摆放不要靠数字猜，靠几何判定。** 四件事分开做：

1. **落到地上**：`intent.on_ground(mesh, terrain, x, y, lift=0.02)` —— 高度是从地形的三角形量出来的（`surface_height`），不是从高度函数猜的。地是采样过的网格，解析高度在格点之间会差几厘米，用它放东西就会悬空或陷进去。
2. **摞到别的东西上**：`intent.on_top(mesh, support)` —— 把上面的部件最低点放到下面部件的顶面，x、y 对中。
3. **该接的接上**：`intent.settle(meshes)` —— 用引擎量出来的表面距离，把「本该接上却差一点」的缝按它给的方向向量移过去；悬在下面东西上方一点点的部件直接落下。返回 `moved` 清单，告诉你谁被移到谁身上、移了多少。
4. **四面复查**：`intent.review(meshes, design=design)` —— 从上面、下面、四边各看一遍，返回五类：
   - `above`：悬在半空、下面没东西托的
   - `below`：陷进地面、或和别的部件互相穿进去的
   - `sides`：该接没接、留了缝的接缝
   - `scale`：比例不对的（一件占了画面六成；同族部件相差三倍以上）
   - `missing`：拆解里写了、实际没建出来的元素

   `intent.review_text(answer)` 把它写成人话。有 `above`/`below`/`sides` 就改，改完再跑一遍，直到都清零。`scale` 里的 `family-spread` 往往说明同族部件尺寸没统一。

```python
meshes, _ = split_scene(s)
print(intent.review_text(intent.review(meshes, design=intent.decompose('画一座山峰'))))
report = intent.settle(meshes)     # 接缝补上
```

哪些东西必须严格吸附：屋顶在墙上、栏杆在柱子上、树在树干上、岩石在地面上、杯底在桌上。哪些只靠碰撞检测定位：散落的石头、草簇、树根、灌木——它们只要底面落在地面、彼此不穿模就行，不需要对齐到某个格点。相对大小拿 `size` 区间当参照：树占画面 5% 到 25%，岩块 1% 到 12%，飞鸟远小于树。

## 管道与走线

工业产品、数码产品、机甲的内部最常出错的就是管子和线：手填一条折线，看着对，实际上从壳体里穿过去、差一点没接上接口、或者拐了个比线还细的弯。`spatial3d.routing` 用算法走线，不靠目测：

- **接口** `routing.Port(position, direction, radius)`：一根管子从哪个面上的哪一点出去，`direction` 是那个面向外的法线。这是走线的起点和终点。
- **走线** `routing.route(start, start_dir, end, end_dir, obstacles=[...], radius=..., clearance=..., floor=0.0)`：
  - 从起点沿法线走一小段 lead 出去，终点也沿反向走一段 lead；
  - 在障碍物之间做带转弯代价的网格 A*：每一格离所有盒子至少 `radius + clearance`，拐一次弯算额外的长度，所以它自然走最少弯的路；
  - 返回 `{'points': [...], 'length': ..., 'bends': ..., 'blocked': bool}`。`floor=0.0` 让线不会从地下钻过去，而是绕到上面走。
- **障碍** `routing.obstacles_from(meshes, exclude=['接口所在的壳体名字'])`：把部件的包围盒拿来做障碍；`exclude` 用来跳过管子出发的那两个部件，否则起点就在它们的盒子里。
- **检查** `routing.check_path(points, radius, obstacles, clearance)`：把路径按半径加粗后逐点采样，返回会切进哪个盒子的哪一点；空列表就是干净的。
- **建出来** `routing.wire(scene, points, radius=..., material=..., name=..., color=...)`：把路径扫成一根封闭的实心管（`k.tube`）。`sockets=True` 会在两端各加一个稍粗的接头套；它和管子共用同一个端面，有时会被判成共面穿模，所以默认关掉。
- **一步做完** `routing.connect(scene, start, start_dir, end, end_dir, obstacles=..., radius=..., clearance=..., material=..., name=..., floor=...)`：走线 + 检查 + 建管，返回 `clear`（是否干净）、`points`、`meshes`。

```python
from spatial3d import routing
boxes = routing.obstacles_from(meshes, exclude=['tank_a', 'tank_b'])
r = routing.connect(s, (-1.5, -0.5, 0.5), (1, 0, 0), (0.5, -0.5, 0.5), (-1, 0, 0),
                    obstacles=boxes, radius=0.04, clearance=0.04, floor=0.0, name='fuel_line')
print(r['clear'], r['bends'], r['points'])
```

几条硬约定：

- 管子必须两端都落在接口上：`points[0]` 就是起点接口，`points[-1]` 就是终点接口；中间每一段都保持在 `radius + clearance` 之外。
- 别用手填的坐标去连管子；先用 `route` 拿到 `points`，再 `wire`。如果 `blocked` 是 True，说明两端被完全围住了，得把接口挪出来或加大 clearance。
- 走线完成后照常跑 `intent.review(meshes)`：管子如果切进壳体，会在 `below` 里以 `penetration` 报出来。
- 管道比线缆粗、转弯更硬；线缆可以细、可以成束。两者都遵循同一套 `routing` 接口。

## 质量门（quality gate）：几何没毛病之后再看什么

前面的检查回答「有没有错」，`spatial3d.quality` 回答「像不像、好不好看」。六组：

| 组 | 函数 | 抓什么 |
|---|---|---|
| 1 像素质检 | `quality.pixel_report(beauty.png)` | 曝光、对比度、过曝/死黑、饱和度溢出、模糊（拉普拉斯方差） |
| 2 稳定与接触 | `quality.stability_report(meshes)`、`quality.coplanar_report(meshes)` | 重心有没有落在支撑面里（会倒）、只靠针尖站立（接触宽度）、两个面落在同一平面（z-fighting） |
| 3 一眼假 | `quality.repetition_report` / `detail_report` / `visibility_report` / `scale_report` | 克隆成排、完美镜像对称、细节只在一边、小到看不见的部件、和真实尺寸对不上的部件 |
| 4 材质 | `quality.material_report(scene)`、`quality.texture_scale_report(scene)` | 金属粗糙度太高、木头带金属性、玻璃不透明、发光为 0、材质太多、同种材质贴图尺度差两倍以上 |
| 5 预算与规范 | `quality.budget_report`、`quality.naming_report`、`quality.auto_polish(meshes)` | 三角面超预算/单个物体吃光面数、重名/空名/占位名、自动打磨循环 |
| 6 走线 | `routing.route_bundle(...)`、`routing.wire(..., clamps=True)` | 多根线成束平行、等距不交叉；沿管放卡箍环 |

一条命令：

```bash
python -m spatial3d.cli quality model.glb --image beauty.png
```

脚本里：

```python
from spatial3d import quality
answer = quality.gate(s, image='.../beauty.png')   # 所有六组一起跑
print(quality.gate_text(answer))                    # 有 flag 就按提示改
print(quality.auto_polish(split_scene(s)[0]))       # 自动 separate/drop/settle 直到 0 error
```

`gate` 返回 `{'checks': {...}, 'picture': ..., 'flags': [...]}`；`flags` 为空就是过门。
**注意**：`gate` 里的 `stability` 跳过底面倾斜的物体（地形、河带），`detail_report` 跳过主件本身就是整块场景的情况——它们不是「物体」。`pixel_report` 需要一张已渲染的成品图。

## 自由曲面 `spatial3d.surfaces`

方块圆柱解决硬表面；有雕塑感的面（车壳、脸部、风帆、叶片）用控制点网格过样条，几行就出来：

| 函数 | 作用 |
|---|---|
| `surfaces.catmull_rom(points, closed=False, per_segment=8)` | 过每个控制点的平滑曲线（不是拟合，是穿过） |
| `surfaces.surface(grid, res=8, closed_u=False, closed_v=False)` | `(rows, cols, 3)` 控制点网格 → 双向 Catmull-Rom 平滑曲面，返回一个 Mesh（开放的曲面） |
| `surfaces.solidify(mesh, thickness)` | 给曲面厚度：上下面 + 边界侧墙 → 封闭实体，之后能被 analyze 当实体检查 |
| `surfaces.loft(curves, res=8, closed=False)` | 让若干条截面曲线围成一张面；`closed=True` 是环形截面 → 管 / 壳 |
| `surfaces.surface_area(mesh)` | 任意网格的表面积（开面也行） |
| `surfaces.surface_position(mesh, others, ground=0)` | **空间位置检测**：bbox、中心、尺寸、`ground_gap`（正=浮空 负=沉入）、到最近对象的 gap、与谁 overlap、表面积 |

```python
from spatial3d import surfaces as sf, kit as k
import math
xs = [i / 4 for i in range(5)]
grid = [[(x, y, 0.15 * math.sin(math.pi * x) * math.sin(math.pi * y)) for x in xs] for y in xs]
hood = sf.solidify(sf.surface(grid, res=6, name='hood', color='#8899aa'), 0.02, name='hood')
k.finish(s.add(hood), s.material('paint', 'carpaint', '#8899aa'))
print(sf.surface_position(hood, [body], ground=0))
```

`surface_position` 用的是 `precision` 的 BVH：每个顶点求到最近对象表面的距离；如果最近距离小于对角线的 1/4，再做精确三角求交判断是否 overlap。

## 精确空间探测 `spatial3d.precision`

`analyze` / `distances` 是采样估计；`precision` 处理「到底相交没有、接触多大、相机看不看得见」这类需要真几何的问题。带 BVH，不必每次扫全部三角面。

| 函数 | 回答什么 |
|---|---|
| `BVH(v, f)` | 三角面包围盒树：`raycast(origin, dir)`、`query(lo, hi)`、`nearest(point)` |
| `interference(a, b)` | 精确三角-三角求交：`pairs` 相交面对数、`penetrating`、`volume` 重叠体积（包围盒内蒙特卡洛） |
| `self_intersections(mesh)` | 同一网格里互相穿过的面（相邻面跳过） |
| `contact_area(a, b, tol)` | 真实接触面积（采样 A 表面、统计距 B 在 tol 内的比例 × 面积）和接触中心 |
| `containment(inner, outer)` | 一个零件是否被另一个完全包住（`fraction`）——表面不相交也能发现 |
| `surface_support(meshes, height=fn)` | 按高度场判支撑（地形 `surface_height`）：`gap` 悬空、`dip` 沉入 |
| `tipping_angle(mesh)` | 质心投影到支撑多边形边缘的距离 / 质心高度 → 会倒的倾角 |
| `occlusion(meshes, camera)` | 每个零件从相机看有多少可见比例（被谁挡住） |
| `camera_inside(meshes, camera)` | 相机在哪些零件内部（构图事故） |
| `joint_sweep(rotating, static, pivot, axis, angles)` | 关节转过一组角度时和静态件的真实碰撞（扫掠碰撞） |
| `mass_properties(mesh, density)` | 体积、质量、质心、转动惯量张量与三个主惯量（1 m 立方体 → 1/6） |
| `collision_proxy(mesh, cells=8)` | 体素化 + 沿 x 合并 → 一组凸盒子（compound box collider，给物理引擎的简化代理） |
| `convex_hull(points)` | 3D 凸包（增量算法，不依赖 scipy）：顶点、面、体积 |
| `convex_decomposition(mesh, max_parts=4)` | 表面点 k-means 聚类后每簇求凸包 → 真正的凸多面体分解；`solidity` = 网格体积 / 凸包体积和 |
| `posed(mesh, pivot, axis, deg)` / `sweep_frames(meshes, moving, pivot, axis, angles)` | 生成旋转后的姿态 / 一组动画帧，直接喂给 `frame_collisions` |
| `aperture(meshes, point, normal, span, cells)` | 在给定平面上切开一个网格，沿法线打射线：没被挡的格子组成开口；返回 inscribed 半径（能穿过的最大的球）与中心 |
| `semantic_report(meshes, person=0.3)` | 按名字走语义检查：`door*`/`gate*` 查开口半径，`walkway*`/`corridor*` 查沿长度方向的净空 |
| `interference(...)['sigma']` / `contact_area(...)['sigma']` | 采样估计的标准误（不是精确值，但知道误差有多大） |
| `clearance(meshes, a, b)` | 一条线段到最近表面的距离（门、过道、把手间隙） |
| `passage(meshes, a, b, radius)` | 半径为 radius 的球能不能沿 a→b 通过 |
| `frame_collisions(frames)` | 逐帧（每帧一张部件表）精确碰撞，返回 colliding_frames |

```python
from spatial3d import precision
print(precision.interference(a, b))          # {'pairs': 40, 'volume': 0.5, ...}
print(precision.contact_area(a, b)['area'])  # 接触面积
print(precision.occlusion(meshes, camera))   # [{'object': ..., 'visible': 0.87}, ...]
```

用途：`interference` 的重叠体积比 `analyze` 的穿透深度更能说明「这算不算穿模」；`contact_area` 里面积接近 0 的 touch 不算支撑；`surface_support` 用在斜坡/地形上；`tipping_angle` 判断会不会倒；`occlusion` 找被挡住的细节；`joint_sweep` 查关节活动范围内会不会撞到外壳。

## 没有 Blender 也要干活（兜底路径）

不能因为没装 Blender 就什么都不交。按用途分：

| 用户在做什么 | 用什么 | 怎么出结果 |
|---|---|---|
| 网页 / 交互展示 / 要有动作 | **three.js** | `spatial3d.fallback.viewer_html(model.glb, 'viewer.html', motion='explode')` 写一个单文件页面：GLB 内嵌，环境反射（RoomEnvironment）+ 软阴影 + OrbitControls + 运动模式 `turntable`（旋转展示）/ `orbit`（相机环绕）/ `explode`（部件散开再合拢）/ `bob`（漂浮）/ `none`（静止），空格暂停。three.js 自己也能做程序化建模和动画，不只是看图器 |
| 简单模型、只想看一眼 | **纯 Python** | `spatial3d.fallback.render_preview(scene, 'preview.png')`：用引擎自带的软件渲染器画一张三分之四视角的带阴影预览图，不需要 Blender |
| 电影级贴图、电影级打光的成品图 | **Blender** | 仍走 `spatial3d_build` / `spatial3d_finish`；没有 Blender 时工具会自动退到上面两条并说明。要动作不必等 Blender：three.js 兜底页本身有 `turntable` / `orbit` / `explode` / `bob` 四种运动；要建模用 `threejs.build_html`（见下） |

CLI：`python -m spatial3d.cli fallback model.glb --out preview.png --html viewer.html`。

**three.js 也能建模**：`spatial3d.threejs.build_html(scene, 'page.html', motion='explode')`（或 `python -m spatial3d.cli three model.glb --out page.html`）把模型的顶点、三角面、颜色、材质种类写进 JS，页面里用 `BufferGeometry` + `MeshStandardMaterial` 直接构造部件（环境反射、软阴影、四种运动都在），不是内嵌一个 GLB blob。改 JS 里的数字就是改模型；`threejs.build_js(scene)` 只吐模块代码，可放进已有的 three.js 项目。

工具行为：`spatial3d_build` / `spatial3d_render` / `spatial3d_finish` 在找不到 Blender 时**不再报错停住**——自动跑 `fallback` 命令，返回 Python 预览图（role beauty）和 three.js 看图页路径（`viewer` 字段），并在文字里写明「简单模型/网页用这些就够；动画和成品图需要 Blender」。消息里不要再叫用户「装好 Blender 再来一次」。

## 成品化

- **风格**：默认按场景内容自动选（家具室内、建筑、风景、角色、车辆、玩具、夜晚、太空、游戏、影棚），`style` 可以指定。结果里 "Look:" 一行写明用了哪种风格和原因。
- **布光**：脚本里写了 `s.light(...)` 就用脚本的，但缺的岗位（补光、轮廓光）会从风格里补上；所以只写一盏主光也能拍出有层次的画面。背景和天光都有渐变，地面会随距离化进天色，地平线不会出现硬边。
- **材质**：脚本里用 `s.material(name, kind, color)` 声明，`k.finish(mesh, material)` 给物体；没指定的按名字和颜色推断。种类见 `k.MATERIAL_KINDS`。声明时不给 `color`，物体保留自己的颜色。
- **材质颜色**：物体自己有颜色就用物体自己的，材质上写的颜色只兜底没有颜色的物体；所以同一个材质可以刷出深浅不同的几块木头，不会糊成一片。材质种类（wood、metal……）会写进 GLB，文件再读回来时还在。
- **重复使用材质**：`s.material('steel')` 取回已经声明的材质；同一个名字带着 `kind` 再声明一次，会替换之前的声明。
- **灯光、相机、环境**：`s.light(...)`、`s.set_camera(...)`、`s.set_environment(...)`、`s.set_style(...)`。不写就按风格来。
- **骨骼和动画**：`rig = s.rig('arm')`；`rig.bone(name, head, tail, parent)`；`s.bind(mesh, rig, weights)`；`s.key(target, channel, frame, value)`，或用 `s.spin`、`s.bob`、`s.wave`。有动画时成品图是四帧并排。
- **已有文件**：`spatial3d_finish` 的 `materials` 参数按物体名或材质名覆盖材质；文件自带骨骼、动画或贴图时会保留。
- **输出**：`<out>` 是成品 GLB（材质、贴图、骨骼、动画）；旁边的 `<out>.finish/` 里有 `beauty.png`、`views.png`、`scene.blend` 和贴图。

```python
from spatial3d import kit as k

s = k.Scene()
oak = s.material('oak', 'wood')
steel = s.material('steel', 'metal', '#3a3d42')
k.finish(s.add(k.bevel_box((0.40, 0.40, 0.04), 0.008, pos=(0, 0, 0.42), name='seat', color='#c49a6c')), oak)
for x, y in ((-0.16, -0.16), (0.16, -0.16), (-0.16, 0.16), (0.16, 0.16)):
    k.finish(s.add(k.cylinder(0.018, 0.42, pos=(x, y, 0), name='leg', color='#3a3d42')), steel)
k.finish(s.add(k.bevel_box((0.34, 0.34, 0.03), 0.01, pos=(0, 0, 0.46), name='cushion', color='#d9a441')),
         s.material('cloth', 'fabric'))
scene = s
```

```python
rig = s.rig('arm')
rig.bone('upper', (0.32, 0, 0.95), (0.32, 0, 1.45))
s.bind(arm, rig, weights={'upper': 1.0})     # 或 'auto'（按距离混合）、'rigid'（每个顶点跟最近的骨骼）
s.wave(rig, 'upper', axis='x', degrees=40, frames=60)
s.spin(fan, axis='z', turns=2, frames=120)
```

## 约定

- Z 轴朝上，地面是 z = 0；X 向右，Y 向里。
- `pos` 是锚点位置，默认 `anchor='bottom'`，即底面中心。`pos=(x, y, 0)` 就是放在地面上；叠放时 z 取下方物体的高度。
- 单位自定，整个模型要一致，建议用米。
- 每个物体给 `name` 和 `color`（`'#rrggbb'`，或 `k.palette('warm-wood')[0]`）。
- 相邻物体要么留出明显的缝，要么精确贴合；留着发丝缝会被报为 near_miss。
- 报告里的坐标都是 Z 轴朝上的场景坐标。

## kit API

所有基本体都是封闭实体，绕向一致、法线朝外。`pos`、`anchor`、`name`、`color` 的含义见上面的约定。

| 函数 | 作用 |
|---|---|
| `k.box(size, pos, anchor, name, color)` | 轴对齐长方体，`size=(x, y, z)` |
| `k.bevel_box(size, bevel, pos, anchor, name, color)` | 倒角长方体；棱边能接住光，比 `box` 好看 |
| `k.cylinder(radius, height, pos, anchor, segments, radius_top, name, color)` | 沿 Z 的圆柱；`radius_top=0` 是圆锥，小于 `radius` 是圆台 |
| `k.cone(radius, height, pos, anchor, segments, name, color)` | 圆锥 |
| `k.sphere(radius, pos, anchor, segments, rings, name, color)` | 经纬球 |
| `k.torus(major_radius, minor_radius, pos, anchor, segments, tube_segments, name, color)` | 躺在 XY 平面的圆环 |
| `k.prism(points, height, pos, anchor, name, color)` | 把 XY 平面上的简单多边形 `[(x, y), ...]` 向上拉伸 |
| `k.lathe(profile, pos, anchor, segments, cap, name, color)` | 把 `(半径, z)` 轮廓线绕 Z 轴旋转；从下到上沿外侧给点，半径 0 的点是极点 |
| `k.plane(size, pos, anchor, name, color)` | 朝上的矩形面片，是开口曲面而不是实体 |
| `k.tube(path, radius, segments, cap, name, color)` | 沿折线 `[(x, y, z), ...]` 扫掠圆截面：管子、线缆、把手、栏杆 |

| 辅助函数 | 作用 |
|---|---|
| `k.move(mesh, dx, dy, dz)` | 平移 |
| `k.rotate(mesh, axis, degrees, pivot=None)` | 绕 `'x'`、`'y'`、`'z'` 或一个向量旋转；`pivot` 默认物体中心 |
| `k.scale(mesh, sx, sy=None, sz=None, pivot=None)` | 缩放 |
| `k.copy(mesh)`、`k.mirror(mesh, axis='x', plane=0.0)` | 复制；关于 `axis = plane` 平面的镜像副本 |
| `k.paint(mesh, color)` | 整体上色 |
| `k.join(*meshes, name)` | 合并成一个物体 |
| `k.bounds(meshes)` | 返回 `(min_x, min_y, min_z, max_x, max_y, max_z)` |
| `k.palette(name)` | 五色配色；名字见 `k.PALETTES`：warm-wood、nordic、terracotta、forest、ocean、pastel、mono-blue、neon、grayscale |
| `k.material(name, kind, color, **params)` | 声明材质；`params` 可写 `roughness`、`metallic`、`scale`、`bump`、`coat`、`sheen`、`transmission`、`emission`、`texture` |
| `k.finish(mesh, material)` | 给物体指定材质 |

| Scene 方法 | 作用 |
|---|---|
| `s.material(name, kind, color, **params)` | 声明材质，物体按名字引用 |
| `s.set_style(name)` | 指定风格；`'auto'` 自动选；名字见 `k.STYLE_NAMES` |
| `s.light(kind, azimuth, elevation, energy, color, size, role)` | 加一盏灯；`'AREA'` 或 `'SUN'`；写了灯就替换风格的灯 |
| `s.set_camera(azimuth, elevation, fov, margin, blur, target)` | 相机位置和取景 |
| `s.set_environment(kind, **params)` | `'studio'`、`'interior'`、`'night'`、`'sky'` |
| `s.rig(name)`、`rig.bone(name, head, tail, parent)` | 骨骼 |
| `s.bind(mesh, rig, weights)` | 蒙皮；`weights` 是 `'auto'`、`'rigid'` 或 `{骨骼: 权重}` |
| `s.key(target, channel, frame, value)` | 关键帧；`target` 是物体或 `(rig, 骨骼名)`；`channel` 是 `'location'`、`'rotation'`（度）、`'scale'` |
| `s.spin`、`s.bob`、`s.wave` | 常用的旋转、上下移动、摆动动画 |

材质种类 `k.MATERIAL_KINDS`：plastic、matte、metal、brushed_metal、chrome、gold、wood、stone、concrete、marble、brick、paving、ceramic、glass、fabric、leather、rubber、carpaint、grass、ground、water、foliage、skin、emission、paper、clay。

## 报告里的 issue 代码

| 代码 | 级别 | 含义 | 处理 |
|---|---|---|---|
| `floating` | error | 物体悬空，下面没有任何东西托住 | 把底面放到地面或下方物体顶面；或 `drop_to_ground` |
| `penetration` | error | 两个物体互相穿插 | 调整位置或尺寸，让它们贴合而不重叠 |
| `sunk` | error | 物体伸到地面以下 | 抬高，或用 `ground` 确认地面高度 |
| `hole` | error | 封闭的破洞，缺面 | 补面；或 `fill_holes` |
| `open_boundary` | error | 开口边，没有闭合成环 | 网格没封闭，重建或补面 |
| `non_manifold` | error | 一条边被三个以上的面共用 | 重建这一部分 |
| `crack` | warning | 发丝裂缝：两条边几乎重合但没焊上 | `weld` |
| `t_junction` | warning | 一个顶点落在另一条边上，却不是它的端点 | 让相邻面的顶点对齐 |
| `flipped_normals` | warning | 相邻面的绕向不一致 | `fix_normals` |
| `degenerate_face`、`duplicate_face` | warning | 零面积面、重复面 | `clean` |
| `near_miss` | warning | 两个面几乎贴合，却留着缝 | 把其中一个移到精确贴合 |
| `gap` | warning | 两个部件之间有一条小缝（默认不超过 1% 对角线），没有碰到 | `spatial3d_repair` 用 `snap`，或按提示把其中一个移动那条向量 |
| `skew` | warning | 部件相对世界轴偏了 1 到 15 度 | 改脚本里的旋转；或 `snap_rotation` |
| `off_grid` | warning | 尺寸或位置不在网格上 | 修尺寸；或 `snap_grid` |
| `size_mismatch` | warning | 同组部件尺寸不一致，例如四条腿不一样长 | 统一参数 |
| `unwelded_seam`、`loose_vertex` | info | 重复顶点、没被面用到的顶点 | 一般不用管，STL 里常见 |

`spatial3d_repair` 的操作：`weld`、`clean`、`fill_holes`、`fix_normals`、`snap_grid`、`drop_to_ground`、`align`、`snap_rotation`、`transform`、`merge`、`snap`、`separate`。一次只修该修的物体时用 `objects` 指定名字。带贴图的 `.glb`/`.gltf` 由 Blender 修复，材质、贴图、UV、灯光和相机都保留；带骨骼的文件不能修，会提示从脚本重建；其他格式只保留颜色。

吸附与分离：

- `snap`：把 `objects` 里的物体吸附到 `target` 上（不写 `target` 就用它悬空的下面那个、穿进去的那个或最近的那个）。`mode='nearest'`（默认）沿最近的方向平移，直到表面刚好接触；重叠时沿最短的轴向退出来。`mode='on'` 把物体最低点放到目标顶面（x、y 不动）；`mode='center'` 在 x、y 上把物体对中到目标，z 不动。不带 `objects` 时自动处理所有悬空或重叠的物体。
- `separate`：把所有重叠的物体对分开：移动较小的那个，沿需要移动最少的轴向，刚好退到接触为止。给了 `objects` 就只移动其中的物体。`drop_to_ground` 处理悬空，`separate` 处理穿模。

`snap` 和 `separate` 按物体移动。用 `k.join` 合并成一个物体的几个连通块之间如果重叠，`spatial3d_distances` 会以 `名字#1`、`名字#2` 列出来，但修复要在建模脚本里把两块分开重建。

悬浮的判定：插进别的物体的物体算挂住，不算悬浮（灯罩套在灯杆上只报穿模）。互相接触或穿插的一组物体，只要有一个落在地面上，整组都不算悬浮；整组悬空时只报一次，位置是最低的那个物体。`drop_to_ground` 会把这一组一起放下。

## 外观测量

`spatial3d_aesthetics`（或 `spatial3d_inspect` 的 `aesthetics`）给出比例、配色、棱边、轮廓、构图五类测量，以及规则标记：

| 标记 | 含义 | 常见改法 |
|---|---|---|
| `uncoloured` | 有物体没上色 | 给每个物体 `color` |
| `one_colour` | 整个模型只有一个颜色 | 给结构换一个色调，再加一个饱和点缀 |
| `monochrome` | 所有颜色都在同一个色相上 | 加一个对比色或邻近色 |
| `busy_palette` | 颜色太多 | 收到 2 到 4 个色相加中性色 |
| `garish` | 彩色部分全部高饱和 | 降低大面积颜色的饱和度 |
| `flat_values` | 明度差太小 | 拉开明度 |
| `low_contrast` | 相邻物体的明度太接近 | 换色 |
| `no_accent` | 全是中性色 | 在小部件上加一个饱和色 |
| `too_simple` | 物体太少（少于三个） | 加次级形体、底座、配件 |
| `one_material` | 只用了一种材质 | 主体、结构、点缀各一种材质 |
| `flat_lighting` | 只有一盏灯，或灯全在头顶 | 加补光和轮廓光，主光放低 |
| `top_light` | 所有灯都在正上方 | 主光放低到 30 到 50 度 |
| `emission_overload` | 发光材质太多 | 只让一两个部件发光 |
| `dead_on_camera` | 相机正对着模型 | 改成三分之四视角（azimuth 不为 0） |
| `wide_angle` | 焦距超过 40 度，边缘变形 | 用 30 到 35 度 |
| `high_camera` | 相机俯视超过 32 度 | 放低机位 |
| `small_subject` | 主体在画面里太小 | 把 margin 收到 1.3 左右 |
| `hard_edges` | 大部分棱边是 90 度直角 | 用 `bevel_box`、`cylinder`，或加倒角 |
| `acute_edges` | 锐角太多 | 改形状 |
| `sliver` | 物体长度超过厚度的 50 倍 | 确认是否有意 |
| `plain_silhouette` | 整个模型从正面和侧面看都是凸块 | 加次要形体：靠背、腿、底座、把手 |
| `sparse` | 物体占地太散 | 收紧摆放 |
| `unbalanced` | 视觉重心偏离 | 调整位置 |
| `cramped` | 物体间距过小 | 留出间隙 |

## 限制

- 成品图由 Blender（Cycles）渲染。**找不到 Blender 不会干等**：`spatial3d_render` / `spatial3d_build` / `spatial3d_finish` 会自动跑 `fallback`，返回 Python 软件渲染的预览图（挂在 `beauty` 位置）和一份 three.js 页面路径（`viewer` 字段），`finished` 为 false、`fallback` 为 `"python"`；`spatial3d_finish` 不再直接报错，而是保存 plain geometry 并走同一套兜底（见「没有 Blender 也要干活」）。配置方式：插件的 `blenderPath` 设置或环境变量 `SPATIAL3D_BLENDER`。
- 兜底产物的质量：Python 预览是平涂着色的软件渲染（同多视角图）；three.js 页面有 PBR 材质、环境反射、软阴影和五种运动（`turntable` / `orbit` / `explode` / `bob` / `none`）。真正的程序化贴图、三方混合细节、电影级打光仍只在 Blender 路径里有。
- three.js 也能建模：`spatial3d.threejs.build_html(scene, out, motion=…)`（CLI `python -m spatial3d.cli three model.glb --out page.html`）把顶点、面、颜色、材质种类写进 JS，用 `BufferGeometry` + `MeshStandardMaterial` 在浏览器里直接构造几何；改 JS 里的数字就是改模型。`threejs.build_js(scene)` 只吐模块代码，可放进已有的 three.js 项目。
- 贴图是程序生成或用户提供的图片。GLB 里是基础色贴图和 PBR 参数；渲染时贴图在三个方向上混合的细节只保存在 `scene.blend` 里。
- 多视角图是软件光栅化加平涂着色；`height`、`normal`、`wire` 模式用于检查几何。
- 外观测量是启发式规则，不是审美判断。
- `spatial3d_build`、`spatial3d_finish` 和 `spatial3d_repair` 只能写到会话工作目录里面。
- `spatial3d_distances` 的表面距离是精确的（三角形之间的最近点）；重叠的深度是按轴方向采样估计的，和检查报告里的 `penetration` 一致。
