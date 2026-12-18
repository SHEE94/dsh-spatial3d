---
name: spatial3d
description: 检查、测量、查看和修复已有 3D 模型：破洞、悬浮、穿模、间隙、对齐、碰撞、距离、比例、配色、棱边、轮廓、质量门和精确几何探测。
whenToUse: 需要检查或测量一个已有的 3D 模型（OBJ、STL、PLY、OFF、glTF、GLB）有没有破洞、悬浮、穿模、未对齐，量距离、接触、遮挡、重心、稳定性、倾倒角，按测得的问题修几何，或看多视角检查图时。
---

# 3D 空间感知（spatial3d）

五个工具：`spatial3d_inspect`、`spatial3d_distances`、`spatial3d_render`、`spatial3d_repair`、`spatial3d_aesthetics`。

## 工作流

1. `spatial3d_inspect` —— 找出问题：破洞、开口边、未焊接的缝、悬浮、穿模、沉入地面、歪斜、偏离网格、尺寸不一致、部件之间没接上的小缝（`gap`）。返回逐物体报告和带位置的 issue 列表。
2. `spatial3d_distances` —— 量部件之间的距离：`TOUCHING`（刚好接触）、`PENETRATING`（穿模，带深度）、`GAP`（没接触，带闭合距离和移动向量）。传 `objects` 只对这些对象做两两接触检查。
3. `spatial3d_render` —— 出多视角检查图（`shaded` / `height` / `normal` / `wire`），可开 `markIssues` 把 issue 的位置画在图上。只「看」，不改模型。
4. 要修就用 `spatial3d_repair`（结果另存到 `out`，原文件不动）：
   `weld`、`clean`、`fill_holes`、`fix_normals`、`snap_grid`、`drop_to_ground`、`align`、`snap_rotation`、`transform`、`merge`、`snap`、`separate`。
5. 修完再 `inspect`，直到 error 为 0。`spatial3d_aesthetics` 量比例、配色、棱边、轮廓、构图、材质、灯光，给的标记是启发式规则，不是审美判断。

## 报告里的 code

| 严重度 | code | 含义 |
|---|---|---|
| error | `hole` | 缺面造成的洞（带周长、中心） |
| error | `open_boundary` | 有开口边（带边数） |
| error | `non_manifold` | 非流形边（被两个以上的面共用） |
| warning | `crack` | 窄裂缝 |
| warning | `t_junction` | T 型接缝 |
| warning | `flipped_normals` | 法线朝里 |
| warning | `degenerate_face` / `duplicate_face` | 退化面 / 重复面 |
| warning | `gaps` / `near_miss` | 两个部件几乎贴上却没碰到 / 差一点 |
| warning | `skew` | 相对世界轴歪了 |
| warning | `penetration` | 穿模（带深度） |
| info | `unwelded_seam` | 同一位置的顶点没焊在一起（拓扑已按焊后分析） |
| info | `loose_vertex` | 没有面用到的孤立顶点 |

放置状态在 `placement` 里：`grounded`（落地）、`floating`（悬空）、`sunk`（沉入地面）；另有 `restingOn`（靠在谁上面）、`held`（是否被别的部件托住/连着）。

修法对照：`hole` / `open_boundary` -> `fill_holes`；`unwelded_seam` -> `weld`；`flipped_normals` -> `fix_normals`；`degenerate_face` / `duplicate_face` -> `clean`；`floating` -> `drop_to_ground` 或 `snap`；`gap` -> `snap`；`penetration` -> `separate`；`skew` / 偏离轴 -> `snap_rotation` 或 `align`。

## 质量门（quality gate）

`python -m spatial3d.cli quality model.glb [--image beauty.png]`，或 `from spatial3d import quality; quality.gate(scene, image=...)`。
五组检查：像素质检（曝光、对比度、清晰度）、稳定与接触（重心、接触宽度、共面 z-fighting）、
重复感与细节分布（克隆成排、镜像对称、细节只在一边、过小的部件、尺寸与名称不符）、
材质（金属粗糙度、玻璃透光、材质太多、贴图尺度不一致）、预算与命名。`quality.gate_text(answer)` 出报告。

## 精确空间探测 `spatial3d.precision`

`analyze` / `distances` 是采样估计；`precision` 用 BVH 做精确三角求交和真几何问题：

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

## 修复的几条规矩

- `spatial3d_repair` 写 `out`，原文件不动（除非 `out` 就是原路径）。
- 带骨骼的文件不修（骨架会丢）；带贴图 / 动画的 glTF 走 Blender 修复以保留它们。
- `spatial3d_render` 是软件渲染的多视角检查图，出图不依赖 Blender。
