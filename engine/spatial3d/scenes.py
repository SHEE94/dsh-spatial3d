"""Scenes that are more than one object: land, water, sky and everything on them.

A cabin is a thing you can hold. A landscape is not - it is a ground, a horizon, a
middle distance and a foreground, and the picture only works when those four sit in the
right places. These builders make those scenes: mountains with a river running through
them, a grass slope, a shore where the forest meets the sea, a planet with a ring, a
level you can play.

Every builder here follows the same two rules the rest of the engine expects: the parts
touch but never overlap, and the scene stands on the ground at z = 0.

    from spatial3d import kit as k
    from spatial3d import scenes as sc

    s = k.Scene()
    sc.mountain_river(s)
    scene = s
"""
from __future__ import annotations

import math

import numpy as np

from . import kit as k
from .details import _box, _material, _put, _shade, _tint

__all__ = ['terrain', 'water', 'scatter_rocks', 'scatter_trees', 'mountain_river', 'grassland',
           'desert', 'forest_sea', 'planet', 'starry_sea', 'game_level']


# -- the ground -------------------------------------------------------------------

def _grid_solid(res, xs, ys, heights, bottom):
    """A grid of heights closed into a solid: the top surface, the four sides and a flat
    bottom. The bottom is the ground the scene stands on."""
    verts = np.zeros((res * res, 3), dtype=np.float64)
    for j in range(res):
        for i in range(res):
            verts[j * res + i] = (xs[i], ys[j], heights[j, i])
    faces: list[list[int]] = []
    for j in range(res - 1):
        for i in range(res - 1):
            a = j * res + i
            faces.append([a, a + 1, a + res + 1])
            faces.append([a, a + res + 1, a + res])
    # The boundary of the grid, in order around it.
    ring: list[int] = []
    ring.extend(range(0, res))                          # the near edge
    ring.extend(j * res + res - 1 for j in range(1, res))       # the right edge
    ring.extend((res - 1) * res + i for i in range(res - 2, -1, -1))   # the far edge
    ring.extend(j * res for j in range(res - 2, 0, -1))         # the left edge
    floor_start = len(verts)
    for index in ring:
        verts = np.vstack([verts, [[verts[index][0], verts[index][1], bottom]]])
    for n in range(len(ring)):
        nxt = (n + 1) % len(ring)
        a, b = ring[n], floor_start + n
        c, d = floor_start + nxt, ring[nxt]
        faces.append([a, b, c])
        faces.append([a, c, d])
    # The underside, fanned from the middle of the ground so that no two of its points
    # are ever on one straight line.
    centre = len(verts)
    verts = np.vstack([verts, [[0.5 * (xs[0] + xs[-1]), 0.5 * (ys[0] + ys[-1]), bottom]]])
    for n in range(len(ring)):
        nxt = (n + 1) % len(ring)
        faces.append([centre, floor_start + nxt, floor_start + n])
    return verts, np.array(faces, dtype=np.int64), 2 * (res - 1) * (res - 1)


def terrain(scene, size=(24.0, 24.0), height=None, resolution=48, material=None,
            name='terrain', color=None, bottom=0.0, clearance=0.2):
    """A ground of hills, built as one solid mesh from a height function.

    ``height`` is called with the x and y of each point and gives the height of the top
    surface there; the default is a flat ground. The mesh is closed underneath at
    ``bottom``, so the ground reads as a solid slab and not a sheet of paper, and that
    underside is what the rest of the scene stands on.

    The top surface is never allowed within ``clearance`` of the underside. Without
    that the rim of the ground would touch its own floor and the mesh would come apart
    along that line.
    """
    material = _material(scene, material, 'terrain', 'ground', '#5f8a4a')
    sx, sy = float(size[0]), float(size[1])
    res = max(3, int(resolution))
    xs = np.linspace(-sx / 2, sx / 2, res)
    ys = np.linspace(-sy / 2, sy / 2, res)
    floor = float(bottom) + float(clearance)
    heights = np.zeros((res, res), dtype=np.float64)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            z = float(height(x, y)) if height is not None else 0.0
            heights[j, i] = max(floor, z)
    verts, faces = _grid_solid(res, xs, ys, heights, float(bottom))[:2]
    mesh = k.Mesh(verts, faces, name)
    return _put(scene, mesh, material, color if color is not None else material.get('color'))


def ground_height(base, size, falloff=0.3, clearance=0.2):
    """The height function of a piece of ground, edge and all.

    ``base`` is the height of the land in the middle; ``falloff`` is the width of the
    border band in which the land sinks to the horizon. The result is the function to
    hand to ``terrain``, and also the function to measure heights with, so that things
    planted on the ground land on it.
    """
    sx, sy = float(size[0]), float(size[1])
    floor = float(clearance)

    def height(x, y):
        value = float(base(x, y)) * _edge_falloff(x / (sx / 2), y / (sy / 2), float(falloff))
        return max(floor, value)

    return height


def _edge_falloff(u, v, width):
    """1 in the middle of the ground, 0 at the border, smooth in between.

    ``u`` and ``v`` run from -1 to 1 across the ground; ``width`` is the fraction of
    the half-size that the border band takes.
    """
    edge = min(width, 0.95)
    d = min((1.0 - abs(u)) / (1.0 - edge), (1.0 - abs(v)) / (1.0 - edge))
    d = max(0.0, min(1.0, d))
    return d * d * (3.0 - 2.0 * d)


def water(scene, size=(24.0, 24.0), level=0.16, bottom=0.04, material=None, name='water',
          color=None, resolution=20, swell=0.0, seed=0):
    """A body of water: a solid slab whose top is at ``level`` and whose underside is at
    ``bottom``, so it rests on the ground instead of hovering over it. With ``swell`` the
    surface rises and falls in a slow wave."""
    material = _material(scene, material, 'water', 'water', '#3f7f96')
    sx, sy = float(size[0]), float(size[1])
    res = max(3, int(resolution))
    xs = np.linspace(-sx / 2, sx / 2, res)
    ys = np.linspace(-sy / 2, sy / 2, res)
    heights = np.zeros((res, res), dtype=np.float64)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            z = float(level)
            if swell:
                z += swell * (math.sin(x * 0.9 + seed) * 0.6 + math.cos(y * 1.1 - seed) * 0.4)
            heights[j, i] = z
    verts, faces = _grid_solid(res, xs, ys, heights, float(bottom))[:2]
    mesh = k.Mesh(verts, faces, name)
    return _put(scene, mesh, material, color if color is not None else material.get('color'))


def surface_height(mesh, x, y):
    """The height of the top surface of a terrain mesh at a point.

    The mesh is a grid, so the surface between two grid points is not the height the
    height function gave but a straight line between the two. Anything that stands on
    the ground has to use this number, or it will float over a dip or sink into a rise.
    """
    verts = mesh.v
    faces = mesh.f
    # Only the top surface counts: the walls and the underside are flat and would give
    # a wrong answer wherever they overlap the point. A top face points straight up.
    normal = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]],
                       verts[faces[:, 2]] - verts[faces[:, 0]])
    faces = faces[normal[:, 2] > 1e-9]
    if len(faces) == 0:
        return None
    a = verts[faces[:, 0]][:, :2]
    b = verts[faces[:, 1]][:, :2]
    c = verts[faces[:, 2]][:, :2]
    edge0 = b - a
    edge1 = c - a
    to_point = np.array([float(x), float(y)]) - a
    d00 = (edge0 * edge0).sum(axis=1)
    d01 = (edge0 * edge1).sum(axis=1)
    d11 = (edge1 * edge1).sum(axis=1)
    d20 = (to_point * edge0).sum(axis=1)
    d21 = (to_point * edge1).sum(axis=1)
    denom = d00 * d11 - d01 * d01
    good = np.abs(denom) > 1e-12
    denom = np.where(good, denom, 1.0)
    weight_b = (d11 * d20 - d01 * d21) / denom
    weight_c = (d00 * d21 - d01 * d20) / denom
    weight_a = 1.0 - weight_b - weight_c
    inside = good & (weight_a >= -1e-6) & (weight_b >= -1e-6) & (weight_c >= -1e-6)
    if not inside.any():
        return None
    heights = (weight_a * verts[faces[:, 0], 2] + weight_b * verts[faces[:, 1], 2]
               + weight_c * verts[faces[:, 2], 2])
    return float(heights[inside].max())


def _plateau(u, v, width):
    """1 in the middle of the ground, 0 at the border, smooth in between.

    ``u`` and ``v`` run from -1 to 1 across the ground. Unlike a plain ramp, the middle
    of the ground stays at full height and only the outer band falls away, so a big
    object in the middle of the ground keeps its size.
    """
    band = max(0.02, 1.0 - width)
    d = min(1.0, (1.0 - abs(u)) / band, (1.0 - abs(v)) / band)
    d = max(0.0, min(1.0, d))
    return d * d * (3.0 - 2.0 * d)


def with_shelves(base, spots):
    """A height function with flat shelves where things can stand.

    ``base`` is the height function of the land and ``spots`` a list of
    ``(x, y, radius)``. Inside the inner half of a shelf the land is exactly flat, at
    the lowest height the land had there, so a rock or a tree planted on it rests on it
    instead of cutting into a slope. The land around the shelf is never lower than the
    shelf, so the step up to it is always a ramp and never a hole.
    """
    levels = []
    for cx, cy, radius in spots:
        flat = radius * 0.5
        samples = [base(cx, cy)]
        for dx, dy in ((flat, 0.0), (-flat, 0.0), (0.0, flat), (0.0, -flat)):
            samples.append(base(cx + dx, cy + dy))
        levels.append((float(cx), float(cy), float(radius), float(flat), min(samples)))

    def height(x, y):
        value = float(base(x, y))
        for cx, cy, radius, flat, level in levels:
            distance = math.hypot(x - cx, y - cy)
            if distance >= radius:
                continue
            if distance <= flat:
                return level
            blend = 1.0 - (distance - flat) / (radius - flat)
            blend = blend * blend * (3.0 - 2.0 * blend)
            value = value * (1.0 - blend) + level * blend
        return value

    return height


def ribbon(scene, path, half_width=1.0, level=0.2, bottom=0.05, material=None,
           name='water', color=None):
    """A band of water that follows a path, as one solid.

    ``path`` is a list of ``(x, y)`` points; ``level`` and ``bottom`` are the height of
    the surface and of the underside at each point, either a number or a list of numbers
    one per point. The band is a closed solid, so it rests on the ground instead of
    floating over it.
    """
    material = _material(scene, material, 'water', 'water', '#3f7f96')
    points = [(float(x), float(y)) for x, y in path]
    count = len(points)
    tops = _as_list(level, count)
    bases = _as_list(bottom, count)
    verts: list[list[float]] = []
    for index, (x, y) in enumerate(points):
        for side in (-1, 1):
            verts.append([x + side * half_width, y, tops[index]])
    for index, (x, y) in enumerate(points):
        for side in (-1, 1):
            verts.append([x + side * half_width, y, bases[index]])
    floor = count * 2
    faces: list[list[int]] = []
    for index in range(count - 1):
        a = index * 2
        b = a + 1
        c = a + 3
        d = a + 2
        faces.append([a, b, c])
        faces.append([a, c, d])
        a = floor + index * 2
        b = a + 1
        c = a + 3
        d = a + 2
        faces.append([a, d, c])
        faces.append([a, c, b])
        # The left wall.
        la, lb = index * 2, floor + index * 2
        lc, ld = lb + 2, la + 2
        faces.append([la, lc, lb])
        faces.append([la, ld, lc])
        # The right wall.
        ra, rb = index * 2 + 1, floor + index * 2 + 1
        rc, rd = rb + 2, ra + 2
        faces.append([ra, rb, rc])
        faces.append([ra, rc, rd])
    # The two ends.
    for index, reverse in ((0, True), (count - 1, False)):
        lt, rt = index * 2, index * 2 + 1
        lb, rb = floor + index * 2, floor + index * 2 + 1
        if reverse:
            faces.append([lt, rb, rt])
            faces.append([lt, lb, rb])
        else:
            faces.append([lt, rt, rb])
            faces.append([lt, rb, lb])
    mesh = k.Mesh(np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64), name)
    return _put(scene, mesh, material, color if color is not None else material.get('color'))


def _as_list(value, count):
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return [float(value)] * count


# -- things that sit on the ground ------------------------------------------------

def snow_peak(scene, x, y, z, radius=0.9, height=2.4, material=None, name='snowpeak'):
    """A white cap standing on the flat top of a mountain.

    The cap is its own solid, so it rests on the summit instead of cutting into it, and
    the summit stays a sharp white peak rather than a white disc.
    """
    material = _material(scene, material, 'mountain_snow', 'stone', '#f2f6f8')
    profile = [(0.0, 0.0), (radius, 0.0), (radius * 0.74, height * 0.32),
               (radius * 0.42, height * 0.68), (radius * 0.15, height * 0.92),
               (0.0, height)]
    mesh = k.lathe(profile, pos=(x, y, z), segments=11, name=name)
    return _put(scene, mesh, material, material.get('color'))


def scatter_rocks(scene, spots, material, name='rock', radius=(0.25, 0.6), seed=0, squash=0.6):
    """Rocks at the given places, each a squat lathed blob with a few flat sides.

    A rock is never a sphere: it is wider than it is tall, and its sides are flat so the
    light breaks over it.
    """
    made = []
    for index, (x, y, z) in enumerate(spots):
        size = radius[0] + (radius[1] - radius[0]) * (0.5 + 0.5 * math.sin(index * 2.399 + seed))
        profile = [(0.0, 0.0), (size * 0.78, 0.0), (size, size * squash * 0.42),
                   (size * 0.86, size * squash * 0.82), (size * 0.42, size * squash),
                   (0.0, size * squash)]
        mesh = k.lathe(profile, pos=(x, y, z), segments=7, name=f'{name}_{index}')
        made.append(_put(scene, mesh, material, _shade(material.get('color'), index)))
    return {'objects': len(made)}


def scatter_trees(scene, spots, material, name='tree', height=(2.0, 3.4), seed=0, kind='conifer'):
    """Trees at the given places. A conifer is a stack of skirts; a broadleaf is a trunk
    with a rounded crown."""
    made = []
    for index, (x, y, z) in enumerate(spots):
        tall = height[0] + (height[1] - height[0]) * (0.5 + 0.5 * math.sin(index * 1.618 + seed))
        trunk_h = tall * (0.16 if kind == 'conifer' else 0.42)
        trunk_r = tall * 0.028
        made.append(_put(scene, k.cylinder(trunk_r, trunk_h, pos=(x, y, z), segments=7,
                                           name=f'{name}_{index}_trunk'), material,
                         _shade(material.get('color'), index)))
        if kind == 'conifer':
            crown = tall - trunk_h
            radius = tall * 0.26
            skirts = 7
            step = crown / skirts
            profile = [(0.0, 0.0), (trunk_r * 1.02, 0.0)]
            for i in range(skirts):
                r = radius * ((1.0 - i / skirts) ** 0.85)
                z0 = step * i
                profile.append((r * 0.9, z0 + step * 0.55))
                profile.append((r, z0 + step * 0.22))
                profile.append((r * 0.74, z0 + step * 0.78))
            profile.append((0.0, crown + step * 0.35))
            made.append(_put(scene, k.lathe(profile, pos=(x, y, z + trunk_h), segments=12,
                                             name=f'{name}_{index}_crown'), material,
                             _shade(material.get('color'), index)))
        else:
            crown = tall - trunk_h
            profile = [(0.0, 0.0), (tall * 0.13, crown * 0.18), (tall * 0.16, crown * 0.45),
                       (tall * 0.12, crown * 0.75), (tall * 0.05, crown * 0.95), (0.0, crown)]
            made.append(_put(scene, k.lathe(profile, pos=(x, y, z + trunk_h), segments=10,
                                             name=f'{name}_{index}_crown'), material,
                             _shade(material.get('color'), index)))
    return {'objects': len(made)}


def _report(scene, count: int) -> dict:
    """The small report each scene hands back."""
    lo, hi = scene._scene.bbox()
    size = hi - lo
    return {
        'objects': int(count),
        'height': round(float(size[2]), 6),
        'size': [round(float(x), 6) for x in size],
    }


# -- 1. mountains and a river --------------------------------------------------------

def mountain_river(scene, *, ground=None, rock=None, snow=None, water_mat=None,
                   foliage=None, size=(30.0, 26.0), seed=0):
    """A valley with a river running through it: peaks with snow on their flat tops, a
    river on the valley floor, conifers along the banks and boulders on the shore.

    The ground is one solid whose edges sink away to the horizon; the river is a second
    solid that lies in the channel cut into it, so the water sits in the land instead of
    floating over it.
    """
    ground = _material(scene, ground, 'mountain_ground', 'ground', '#97907d')
    rock = _material(scene, rock, 'mountain_rock', 'stone', '#9a958a')
    snow = _material(scene, snow, 'mountain_snow', 'stone', '#f2f6f8')
    water_mat = _material(scene, water_mat, 'river_water', 'water', '#4f93aa')
    foliage = _material(scene, foliage, 'mountain_foliage', 'foliage', '#2f5d3a')

    half = 2.0           # half the width of the river
    flat = 4.0           # the valley floor is flat for this far either side of the middle
    rise = 6.4           # and the banks reach full height this far out
    drops = (-5.0, 5.0)  # where the river steps down

    # The summits of the range: a centre, how wide the mountain is, how high it goes and
    # a phase that turns its outline so it is not a perfect cone. Every one of them keeps
    # clear of the valley, or the river would cut the mountain in half.
    peaks = [(-8.5, -4.0, 7.0, 18.0, 0.3),
             (7.0, -3.0, 6.5, 15.0, 1.9),
             (9.5, 6.5, 6.0, 12.5, 3.1),
             (-9.5, 7.0, 5.5, 11.0, 4.4),
             (7.5, -11.5, 5.5, 10.5, 2.5)]

    def centre(y):
        """The line of the river at this point along it."""
        return 0.9 * math.sin(y * 0.17) + 0.35 * math.sin(y * 0.37)

    def distance(x, y):
        return abs(x - centre(y))

    def bed_at(y):
        """The floor of the channel: it runs downhill and steps down twice."""
        value = 3.0 - 1.6 * (y + size[1] / 2) / size[1]
        for drop_at in drops:
            if y >= drop_at:
                value -= 0.24
        return max(0.12, value)

    def ridge(x, y):
        """The height of the land, ignoring the river.

        Every mountain has a flat top, the way a peak that has been worn down does. The
        snow lies on it.
        """
        total = 0.0
        crown = False
        for cx, cy, radius, height, phase in peaks:
            dx = x - cx
            dy = y - cy
            far = math.hypot(dx, dy)
            angle = math.atan2(dy, dx)
            edge = radius * (0.82 + 0.32 * math.sin(3.0 * angle + phase)
                             + 0.12 * math.sin(5.0 * angle - phase))
            if far >= edge:
                continue
            top = 0.19 * radius
            if far <= top:
                total += height
                crown = True
            else:
                slope = (edge - far) / (edge - top)
                total += height * (slope ** 2.0)
        if crown:
            # The top of a peak is dead flat, or the snow would not lie on it.
            return total
        detail = 0.35 * math.sin(x * 0.55 + y * 0.31) * math.cos(y * 0.42 - x * 0.18)
        return max(0.0, total + detail)

    def sink(x, y):
        """How far this point is from the middle of the land, as a factor from 0 to 1.

        The land sinks towards the horizon at the edges of the ground, so a landscape
        runs out into the distance instead of ending in a cliff. The middle of the ground
        stays at full height, so the mountains keep their size.
        """
        return _plateau(x / (size[0] / 2), y / (size[1] / 2), 0.72)

    def sink_x(x):
        """The same, but only across the land, so the valley floor stays level."""
        return _plateau(x / (size[0] / 2), 0.0, 0.72)

    def land(x, y):
        """The height of the land, with the river valley cut into it."""
        value = ridge(x, y) * sink(x, y)
        d = distance(x, y)
        floor = bed_at(y) * sink_x(x)
        if d >= rise:
            return max(value, floor)
        blend = (d - flat) / (rise - flat)
        blend = max(0.0, min(1.0, blend))
        blend = blend * blend * (3.0 - 2.0 * blend)
        return floor + blend * (max(value, floor) - floor)

    # The places where things will stand on the slopes: shelves of flat ground. A shelf
    # has to be wide enough that the ground mesh can actually hold it flat, or the thing
    # that stands on it cuts into the slope around it. There are only a few of them, or
    # they would flatten the mountains.
    candidates = []
    for index in range(14):
        x = -size[0] / 2 + 4.0 + (index * 4.7) % (size[0] - 8.0)
        y = -size[1] / 2 + 4.0 + (index * 3.9) % (size[1] - 8.0)
        if distance(x, y) > 7.2 and 1.6 < land(x, y) < 5.0:
            candidates.append((x, y, 2.2))
    height = with_shelves(land, candidates)

    ground_mesh = terrain(scene, size=size, height=height, resolution=96, material=ground,
                          name='mountain_ground', bottom=0.0, clearance=0.06)

    # The river: a band that follows the channel and steps down twice on its way.
    path: list[tuple[float, float]] = []
    step_y = -size[1] / 2 + 1.0
    while step_y < size[1] / 2 - 1.0:
        path.append((centre(step_y), step_y))
        step_y += 0.8
    # The water lies just clear of the bed, so it does not cut into it.
    beds = []
    for x, y in path:
        surface = surface_height(ground_mesh, x, y)
        beds.append((surface if surface is not None else bed_at(y)) + 0.03)
    levels = [b + 0.28 for b in beds]
    ribbon(scene, path, half_width=half, level=levels, bottom=beds,
           material=water_mat, name='river_water')

    # Boulders on the banks and on the shelves. Everything on the ground sits a hair
    # above it: a bottom face exactly on the ground would lie in the same plane as the
    # ground and the two would read as cutting into each other.
    rocks = []
    for index in range(18):
        y = -size[1] / 2 + 2.0 + index * (size[1] - 4.0) / 17
        side = -1 if index % 2 else 1
        px = centre(y) + side * (half + 0.35)
        z = surface_height(ground_mesh, px, y)
        if z is not None:
            rocks.append((px, y, z + 0.04))
    for index, (x, y, _radius) in enumerate(candidates):
        if index % 2:
            continue
        z = surface_height(ground_mesh, x, y)
        if z is not None:
            rocks.append((x, y, z + 0.04))
    scatter_rocks(scene, rocks, rock, name='boulder', radius=(0.24, 0.42), seed=seed)

    # Snow on the summits: a white cap standing on the flat top of each peak.
    caps = 0
    for index, (cx, cy, radius, height, phase) in enumerate(peaks[:3]):
        z = surface_height(ground_mesh, cx, cy)
        if z is None:
            continue
        snow_peak(scene, cx, cy, z, radius=0.62 + 0.08 * (index % 2), height=2.2 + 0.6 * (index % 3),
                  material=snow, name=f'snowcap_{index}')
        caps += 1

    # Conifers along the banks and on the shelves: they stand on flat ground, so the
    # trunk meets the ground instead of cutting into a slope.
    trees = []
    for index in range(26):
        y = -size[1] / 2 + 2.0 + index * (size[1] - 4.0) / 25
        side = -1 if index % 2 else 1
        px = centre(y) + side * (half + 1.05 + 0.35 * (index % 3))
        z = surface_height(ground_mesh, px, y)
        if z is None:
            continue
        trees.append((px, y, z + 0.03))
    for index, (x, y, _radius) in enumerate(candidates):
        if index % 2 == 0:
            continue
        z = surface_height(ground_mesh, x, y)
        if z is not None and z > 1.0:
            trees.append((x, y, z + 0.03))
    scatter_trees(scene, trees, foliage, name='pine', height=(1.8, 2.8), seed=seed, kind='conifer')

    return _report(scene, 3 + len(rocks) + caps + len(trees) * 2)
