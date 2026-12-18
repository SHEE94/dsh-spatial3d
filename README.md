# 3D 空间感知（spatial3d）

给 DeepSeek Harness 的 3D 空间感知插件：**检查、测量、查看和修复已有的 3D 模型**。它不创建模型，也不提供预制场景或预制主体——建模由 agent 自己来做。

几何检查由纯 Python 引擎（numpy 与 Pillow）完成，不需要 Blender。Blender 只在修复「带贴图 / 动画的 glTF」时用来保留那些数据。

## 安装

这是一个 DeepSeek Harness 的插件 bundle（`package.json` 的 `dsh.bundle.patch` 指向 `cordis.patch.yml`）。目录自包含，不需要构建：`engine/` 和 `blender/` 已经随包带好。

- 在 DSH 里把这个本地目录作为插件 bundle 安装；
- 或按 link 方式加进 profile 的 `package.json`：`"@shee94/dsh-spatial3d": "link:<仓库目录>"`，然后在插件面板启用 `spatial3d`。

依赖：Node.js >= 22；Python 3，带 numpy 和 Pillow（默认用 DSH 自带的运行时）。Blender 可选，只影响带贴图/动画 glTF 的修复路径。

## 工具

| 工具 | 作用 |
|---|---|
| `spatial3d_inspect` | 检查模型：破洞、开口边、未焊接的缝、悬浮、穿模、沉入地面、歪斜、偏离网格、尺寸不一致、部件之间没接上的小缝（`gap`）；返回逐物体报告和带位置的 issue 列表 |
| `spatial3d_distances` | 距离与碰撞：每对部件是 `TOUCHING`（刚好接触）、`PENETRATING`（穿模，带深度）还是 `GAP`（没接触，带到合上的距离和移动向量）；传 `objects` 只检查这些对象 |
| `spatial3d_render` | 用软件渲染器出多视角检查图（front / right / top / persp_front 等），模式 `shaded` / `height` / `normal` / `wire`，可开 `markIssues` 标出问题位置 |
| `spatial3d_repair` | 按测得的问题修几何并另存：焊接、清理、补洞、修法线、吸附网格、落地、对齐、摆正、变换、合并、吸附（`snap`）、分离（`separate`） |
| `spatial3d_aesthetics` | 量比例、配色、棱边、轮廓、构图、材质、灯光，给规则标记（启发式，不是审美判断） |

另有一个 `spatial3d` 技能，告诉模型检查流程、报告里各个代码的含义，以及精确探测 API。

## 质量门与精确探测

```bash
python -m spatial3d.cli quality model.glb --image beauty.png
python -m spatial3d.cli inspect model.glb
python -m spatial3d.cli distances model.glb
python -m spatial3d.cli render model.glb --out sheet.png --views front right top persp_front
python -m spatial3d.cli repair in.obj out.glb --ops weld,fill_holes,drop_to_ground
```

`spatial3d.quality`：像素质检、稳定性/接触/共面、重复感/细节分布/尺寸、材质合理性与贴图尺度、面数预算、命名。

`spatial3d.precision`：BVH 加速的精确三角求交、重叠体积、自相交、接触面积、包含关系、共面重叠、曲面支撑、倾倒角、遮挡与相机入体、关节扫掠与逐帧碰撞、质量与转动惯量、碰撞代理（体素凸盒子）、凸包/凸分解、净空/开口半径、按名字的门与过道检查。

## 配置

Python 默认用 DSH 自带的运行时（带 numpy 和 Pillow）；Blender 默认按「环境变量 `SPATIAL3D_BLENDER`、`PATH`、各平台常见安装位置、Windows 注册表」的顺序查找。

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

## 限制

- 外观测量是启发式规则，不是审美判断。
- 重叠体积、接触面积是采样估计（带 `sigma` 误差条），不是解析值。
- 带骨骼的文件拒绝修复（框架会丢）；带贴图/动画的 glTF 走 Blender 修复路径。
- `spatial3d_repair` 只能写到会话工作目录里面。

## 目录

- `lib/`：宿主插件（`index.js`）、工具定义（`tools.js`）、Blender 查找（`blender.js`）、Python 调用（`python.js`）
- `engine/spatial3d/`：Python 引擎（分析、测量、精确探测、渲染、修复、IO）
- `blender/finish.py`：Blender 端的场景搭建、渲染和导出；`blender/repair.py`：Blender 端保留贴图的修复
- `skills/spatial3d/SKILL.md`：技能正文（给模型看的用法与约定）
- `locale/`、`icon.svg`：插件面板里的标题、描述和图标
- `cordis.patch.yml`：bundle 的入口补丁（插件 id、默认配置项说明）
