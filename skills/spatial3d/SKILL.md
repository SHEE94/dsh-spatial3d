---
name: spatial3d
description: 检查、测量、查看和修复已有 3D 模型：破洞、悬浮、穿模、间隙、对齐、碰撞、距离、比例、配色、棱边、轮廓、质量门和精确几何探测。
whenToUse: 需要检查或测量已有的 3D 模型（OBJ、STL、PLY、OFF、glTF、GLB），判断有没有破洞、悬浮、穿模、未对齐，量距离、接触、遮挡、重心、稳定性、倾倒角，或要按测得的问题修几何时。不负责创建模型。
---

# 3D 空间感知（spatial3d）

这组工具只做**空间的感知与修复**，不替用户创建模型。建模由 agent 自己做（three.js / Blender / 纯 Python 都行）；模型怎么生成出来之后，用这里的工具检查、测量、看图、修复。

工具只有五个：`spatial3d_inspect`、`spatial3d_distances`、`spatial3d_render`、`spatial3d_repair`、`spatial3d_aesthetics`。

## 工作流

1. `spatial3d_inspect` 看模型有没有问题：破洞、开口边、未焊接的缝、悬浮、穿模、沉入地面、歪斜、偏离网格、尺寸不一致、部件之间没接上的小缝（`gap`）。返回逐物体报告和带位置的 issue 列表。
2. `spatial3d_distances` 量部件之间的距离：`TOUCHING`（刚好接触）、`PENETRATING`（穿模，带深度）、`GAP`（没接触，带闭合距离和移动向量）。传 `objects` 可只对这些对象做两两接触检查。
3. `spatial3d_render` 出多视角图看（software 渲染器，`shaded` / `height` / `normal` / `wire`），可开 `markIssues` 在图上标出问题位置。它只「看」，不改模型。
4. 要修就用 `spatial3d_repair`（结果另存到 `out`）：`weld`、`clean`、`fill_holes`、`fix_normals`、`snap_grid`、`drop_to_ground`、`align`、`snap_rotation`、`transform`、`merge`、`snap`、`separate`。
5. 修完再 `inspect`，直到 error 为 0；`aesthetics` 看比例、配色、棱边、轮廓、构图、灯光有没有规则标记。

## 工具说明

| 工具 | 作用 |
|---|---|
| `spatial3d_inspect` | 检查模型。可选 `aesthetics: true` 一起给出外观测量 |
| `spatial3d_distances` | 距离、接触与碰撞 |
| `spatial3d_render` | 画多视角检查图（PNG）：front / right / top / persp_front 等 |
| `spatial3d_repair` | 按测得的问题修几何并另存 |
| `spatial3d_aesthetics` | 测比例、配色、棱边、轮廓、构图、材质、灯光；启发式规则，不是审美判断 |

## 质量门（quality gate）

`python -m spatial3d.cli quality model.glb [--image beauty.png]`（或 Python 里 `from spatial3d import quality; quality.gate(scene, image=...)`）。
六组检查：像素质检（曝光/对比度/清晰度）、稳定与接触（重心、接触宽度、共面 z-fighting）、
一眼假（克隆成排、镜像对称、细节只在一边、过小的部件、尺寸与名称不符）、材质（金属粗糙度、玻璃透光、
材质太多、贴图尺度不一致）、预算与命名、走线（已随建模部分移除）。`gate_text(answer)` 出报告。

## 精确空间探测 `spatial3d.precision`

`analyze` / `distances` 是采样估计；`precision` 用BVH 做精确三角求交和真几何问题：

| 函数 | 回答什么 |
|---|---|
| `BVH(v, f)` | 三角面包围盒树：`raycast`、`ray_count`、`query`、`nearest` |
| `interference(a, b)` | 精确三角-三角求交：`pairs`、`penetrating`、`volume`（蒙特卡洛估计）与 `sigma` |
| `self_intersections(mesh)` | 同一网格内部自穿 |
| `contact_area(a, b, tol)` | 真实接触面积与接触中心（带 sigma） |
| `containment(inner, outer)` | 一个件是否被另一个完全包住 |
| `coplanar_overlap(a, b)` | 同向共面三角重叠面积（真 z-fighting） |
| `surface_support(meshes, height=fn)` | 按高度场（地形）判支撑：`gap` 悬空、`dip` 沉入 |
| `tipping_angle(mesh)` | 倾倒角（质心投影到支撑多边形边缘的距离 / 质心高度） |
| `occlusion(meshes, camera)` / `camera_inside` | 每个零件从相机的可见比例 / 相机在哪些件内部 |
| `joint_sweep(...)` / `frame_collisions(frames)` / `posed` / `sweep_frames` | 关节角度扫掠、逐帧碰撞、姿态生成 |
| `mass_properties(mesh, density)` | 体积、质量、质心、转动惯量张量、主惯量 |
| `collision_proxy(mesh, cells)` | 体素化合并成凸盒子（给物理引擎的碰撞代理） |
| `convex_hull(points)` / `convex_decomposition(mesh)` | 凸包 / 凸分解 |
| `clearance(meshes, a, b)` / `passage(meshes, a, b, radius)` | 一条线段的净空 / 某个半径的球能不能通过 |
| `aperture(meshes, point, normal)` / `semantic_report(meshes)` | 开口内切半径 / 按名字做的门、过道检查 |
| `tolerance_report(meshes)` | 对角线的 1/1000 容差换算成绝对尺寸，是否太粗 |

```python
from spatial3d import precision
print(precision.interference(a, b))    # {'pairs': 40, 'volume': 0.5, ...}
```

## 修复之后

- `spatial3d_repair` 写入 `out`，不改原文件（除非 `out` 就是原路径）。
- 带骨骼的文件拒绝修复（骨架会丢）；带贴图/动画的 glTF 会走 Blender 修复保留它们。
- 没有 Blender 时 repair 仍可走引擎路径（纯几何）。`spatial3d_render` 始终是 Python 软件渲染，不需要 Blender。

## 不做什么

- 不生成模型、不给起始脚本、不提供预制场景或预制主体。
- 不做成品化渲染（材质、贴图、灯光、动画渲染）。
