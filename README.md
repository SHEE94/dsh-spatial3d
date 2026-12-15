# 3D 空间感知（spatial3d）

给 DeepSeek Harness 的模型一套 3D 空间感知能力：检查模型哪里不对，用脚本搭建模型，修复常见缺陷，把模型成品化（材质、贴图、灯光、骨骼、动画），渲染成图来看，并测量比例、配色、棱边和轮廓。

几何部分由纯 Python 引擎（numpy 与 Pillow）完成；成品图由本机的 Blender（Cycles）渲染，再由引擎做后期。Blender 和 Python 都在运行时查找，不写死任何路径。

## 安装

这是一个 DeepSeek Harness 的插件 bundle（`package.json` 的 `dsh.bundle.patch` 指向 `cordis.patch.yml`）。目录自包含，不需要构建：`engine/` 和 `blender/` 已经随包带好。

- 在 DSH 里把这个本地目录作为插件 bundle 安装；
- 或按 link 方式加进 profile 的 `package.json`：`"@shee94/dsh-spatial3d": "link:<仓库目录>"`，然后在插件面板启用 `spatial3d`。

依赖：Node.js >= 22；Python 3，带 numpy 和 Pillow（默认用 DSH 自带的运行时）；Blender 4.2 及以上是可选的——不装也能用（Python 预览图 + three.js 页面兜底），装了才有 Cycles 成品图和动画。

## 工具

| 工具 | 作用 |
|---|---|
| `spatial3d_brief` | 提示词润色：把用户的话（中文或英文）翻译成建模简报——主体、风格、配色（每个颜色带用途）、材质、灯光、相机、模型必须有的部件、通用质量清单、3D 术语表，以及一段已经带好配色灯光的起始脚本 |
| `spatial3d_inspect` | 检查模型：破洞、开口边、未焊接的缝、悬浮、穿模、沉入地面、歪斜、偏离网格、尺寸不一致、部件之间没接上的小缝（`gap`）；返回逐物体报告和带位置的 issue 列表 |
| `spatial3d_distances` | 距离与碰撞检测：每对部件是 `TOUCHING`（接触，刚刚好）、`PENETRATING`（接触但穿模，带深度）还是 `GAP`（没接触，带到合上的距离和移动向量）；开头一行 `COLLISION` 说明有没有碰撞；传 `objects` 就对这几个物体互相做接触检查，不管多远都列出；同一个物体内部的连通块之间也比 |
| `spatial3d_render` | 渲染成品图：材质、贴图、灯光、背景，风格按场景内容自动选（家具室内、建筑、风景、角色、车辆、玩具、夜晚、影棚）；同时返回带 issue 标记的多视角图和检查报告 |
| `spatial3d_build` | 运行 Python 建模脚本，保存成品模型（GLB），返回检查报告、外观测量、成品图和多视角图 |
| `spatial3d_finish` | 把已有模型文件成品化，另存 GLB 和 Blender 场景；文件自带的骨骼、动画、贴图会保留；可按物体覆盖材质 |
| `spatial3d_repair` | 修复并另存：焊接、清理、补洞、修正法线、吸附网格、落地、对齐、摆正、变换、合并、吸附（`snap`：吸到目标上、放到顶上、对中，或自动接上所有悬空的物体）、分离（`separate`：把穿模的物体沿最短方向移出来）。带贴图的 GLB 由 Blender 修复，材质、贴图、UV、灯光和相机保留；带骨骼的文件会拒绝而不是悄悄丢掉骨骼 |
| `spatial3d_aesthetics` | 测量比例、配色、棱边、轮廓、构图、材质与灯光，给出规则标记（单一颜色、单一材质、部件太少、只有一盏灯、相机正对、视角过宽等） |

另有一个 `spatial3d` 技能，告诉模型建模工作流、审美门槛、kit API 和报告里各个代码的含义。

白模只在明确要求时才有：`style: 'clay'` 或 `whitebox: true`。

## 用法示例

建模脚本（`spatial3d_build` 的 `script` 参数）：

```python
from spatial3d import kit as k

s = k.Scene()
oak = s.material('oak', 'wood')
steel = s.material('steel', 'metal', '#3a3d42')
k.finish(s.add(k.bevel_box((0.40, 0.40, 0.04), 0.008, pos=(0, 0, 0.42), name='seat', color='#c49a6c')), oak)
for x, y in ((-0.16, -0.16), (0.16, -0.16), (-0.16, 0.16), (0.16, 0.16)):
    k.finish(s.add(k.cylinder(0.018, 0.42, pos=(x, y, 0), name='leg', color='#3a3d42')), steel)
scene = s
```

骨骼和动画：

```python
rig = s.rig('arm')
rig.bone('upper', (0.32, 0, 0.95), (0.32, 0, 1.45))
s.bind(arm, rig, weights={'upper': 1.0})
s.wave(rig, 'upper', axis='x', degrees=40, frames=60)
```

模型坐标是 Z 轴朝上，地面 z = 0；`pos` 默认指底面中心。

## 配置

Python 默认用 DSH 自带的运行时（带 numpy 和 Pillow）；Blender 默认按下面的顺序查找：环境变量 `SPATIAL3D_BLENDER`、`PATH`、各平台的常见安装位置、Windows 注册表。

两者都可以在 profile 的 `cordis.patch.yml` 里覆盖：

```yaml
- id: spatial3d
  config:
    pythonPath: C:\path\to\python.exe
    blenderPath: C:\path\to\blender.exe
    timeoutSeconds: 900
    blenderTimeoutSeconds: 600
```

| 配置项 | 环境变量 | 含义 |
|---|---|---|
| `pythonPath` | `SPATIAL3D_PYTHON` | 带 numpy 和 Pillow 的 Python 可执行文件 |
| `blenderPath` | `SPATIAL3D_BLENDER` | Blender 可执行文件（4.2 或更新） |
| `timeoutSeconds` | | 单次引擎运行的超时，默认 900 |
| `blenderTimeoutSeconds` | | 单次 Blender 运行的超时，默认 600 |

场景类模型（地形、陆地、海洋、星球）的几何检查耗时与地形网格面数成正比：地形分辨率和散件数量越大，越接近超时上限。需要更长时间时把 `timeoutSeconds` 调大；想更快可以先调低 builder 的 `resolution`。

找不到 Blender 时不会停住：`spatial3d_render`、`spatial3d_build` 和 `spatial3d_finish` 自动改走兜底——Python 软件渲染的预览图（`beauty`）加一份 three.js 页面（`viewer`），`finished` 为 false、`fallback` 为 `"python"`，并在文字里说明；`spatial3d_finish` 保存 plain geometry 而不是报错。Python 预览属于平涂着色的诊断图；three.js 页面有环境反射、软阴影和运动模式（`turntable` / `orbit` / `explode` / `bob` / `none`），可用 `python -m spatial3d.cli fallback model.glb --out preview.png --html viewer.html --motion explode` 单独生成。

three.js 也能建模：`python -m spatial3d.cli three model.glb --out page.html --motion explode` 生成的页面把顶点、面、颜色、材质种类写进 JS，用 `BufferGeometry` + `MeshStandardMaterial` 直接构造几何，改数字即改模型。

## 限制

- 贴图是程序生成或用户提供的图片。GLB 里是基础色贴图和 PBR 参数；渲染时贴图在三个方向上混合的细节只保存在 `scene.blend` 里。
- 外观测量是启发式规则，不是审美判断。
- `spatial3d_build`、`spatial3d_finish` 和 `spatial3d_repair` 只能写到会话工作目录里面。
- 渲染图先写到系统临时目录或输出旁边的 `.finish` 目录，再作为附件交给模型；当前模型不接受图片时，只返回文字和 PNG 路径。

## 目录

- `lib/`：宿主插件（`index.js`）、工具定义（`tools.js`）、Blender 查找（`blender.js`）、成品管线（`finish.js`）、Python 调用（`python.js`）
- `engine/spatial3d/`：Python 引擎（检查、修复、预测、建模、质量门、走线、three.js 导出）
- `blender/finish.py`：Blender 端的场景搭建、渲染和导出；`blender/repair.py`：Blender 端的修复
- `skills/spatial3d/SKILL.md`：技能正文（给模型看的用法与约定）
- `locale/`、`icon.svg`：插件面板里的标题、描述和图标
- `cordis.patch.yml`：bundle 的入口补丁（插件 id、默认配置项说明）
