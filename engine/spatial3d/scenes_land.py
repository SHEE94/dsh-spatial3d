"""Grassland and desert: two open landscapes that have to feel different.

A meadow and a dune field are both open ground, but they are not the same picture.
The meadow is green, soft and busy: the land rolls in slow swells, a pond lies in a
hollow with stones along its shore, a fence of rough posts and two rails holds a
pasture with a barn in it, and grass grows in clumps everywhere. The desert is the
opposite: warm sand in long dunes with a ridge, a slow windward slope and a steep slip
face, hoodoos of wind-cut rock, cacti with bent arms, dead wood and pale ripples on
the sand.

Both are built the same way, so the two can be compared side by side. The ground is
one solid whose edges sink away towards the horizon, and everything that stands on it
is placed on the *measured* height of that ground, a hair clear of it, so that nothing
cuts into the land and nothing hovers over it.

    from spatial3d import kit as k
    from spatial3d import scenes_land as sl

    s = k.Scene()
    sl.grassland(s)
    scene = s
"""
from __future__ import annotations

import math

import numpy as np

from . import kit as k
from .details import _box, _material, _put, _shade
from .scenes import ground_height, scatter_rocks, surface_height, terrain

__all__ = ['grassland', 'desert']

# How far a thing on the ground stands off the ground. A bottom face exactly on the
# ground would lie in the same plane as the ground and the two would read as cutting
# into each other.
LIFT = 0.015

# The colours of the grass clumps, from the darkest to the lightest.
GRASS_TONES = (0.78, 0.94, 1.08, 1.2)


# -- small helpers -----------------------------------------------------------------

def _report(scene, count: int) -> dict:
    """The small report each scene hands back."""
    lo, hi = scene._scene.bbox()
    size = hi - lo
    return {
        'objects': int(count),
        'height': round(float(size[2]), 6),
        'size': [round(float(x), 6) for x in size],
    }


def _smooth(t: float) -> float:
    """0 at 0, 1 at 1, and slow at both ends."""
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def _tone(color, factor: float):
    """The same colour, a little lighter or darker."""
    if color is None:
        return None
    arr = np.asarray(k.rgb(color), dtype=np.float64)
    return tuple(float(np.clip(c * factor, 0.0, 1.0)) for c in arr)


def _stand(mesh, x: float, y: float, foot: float, spread: float = 0.05,
           samples: int = 7, circular: bool = False):
    """The height to put a thing's foot at so that it rests on the ground.

    The ground is measured, not guessed. ``foot`` is the radius of the part that
    actually touches the ground. The height is the highest point under that foot,
    so the thing never cuts into the ground. But a thing only counts as resting when
    it touches along a line and not at one lonely corner, so the ground under the
    middle of the foot has to be as high as the ground under its edge: the inner
    ring may not be more than a hair lower than the outer one. ``None`` means the
    ground there will not take a foot of that size.
    """
    centre = surface_height(mesh, x, y)
    if centre is None:
        return None
    lo = hi = float(centre)
    inner = hi
    inner_radius = foot * 0.6
    for i in range(samples):
        for j in range(samples):
            px = x + (i / max(samples - 1, 1) * 2.0 - 1.0) * foot
            py = y + (j / max(samples - 1, 1) * 2.0 - 1.0) * foot
            if circular and math.hypot(px - x, py - y) > foot:
                continue
            z = surface_height(mesh, px, py)
            if z is None:
                return None
            z = float(z)
            lo = min(lo, z)
            hi = max(hi, z)
            if math.hypot(px - x, py - y) <= inner_radius:
                inner = max(inner, z)
    if hi - inner > 0.025:
        # The middle of the foot is lower than its edge: the thing would stand on
        # one corner and float on the rest.
        return None
    if hi - lo > spread:
        return None
    return hi + LIFT


def _find_stand(mesh, x: float, y: float, foot: float, spread: float = 0.05,
                seed: float = 0.0):
    """A place near a point where a foot of this size fits on even ground."""
    for i in range(9):
        angle = i * 2.399 + seed
        reach = 0.28 * i
        px = x + reach * math.cos(angle)
        py = y + reach * math.sin(angle)
        z = _stand(mesh, px, py, foot, spread)
        if z is not None:
            return px, py, z
    return None


def _pale_faces(mesh, center, radius: float, far: float = 1.1) -> None:
    """Give the ground a colour that pales towards the horizon.

    The colour of a face is a multiplier on the material's own colour, so the ground
    keeps its sand colour up close and washes out towards the horizon, which is what
    the far side of a dune field does.
    """
    faces = mesh.f
    points = mesh.v[faces].mean(axis=1)
    d = np.linalg.norm(points[:, :2] - np.asarray(center, dtype=np.float64)[:2], axis=1)
    t = np.clip(d / max(float(radius), 1e-9), 0.0, 1.0)
    mix = 1.0 + (float(far) - 1.0) * (t * t * (3.0 - 2.0 * t))
    mesh.face_colors = np.repeat(mix[:, None], 3, axis=1)


# -- the fence ----------------------------------------------------------------------

def _fence(scene, posts, wood, name='fence', post_w=0.13, post_h=0.95,
           rails=(0.30, 0.66), rail_t=0.055, rail_h=0.095) -> int:
    """A run of fence: a post every few paces and two rails between them.

    Each rail stops exactly at the face of the post it runs to, so the fence is a
    chain of parts that touch and never one that overlaps.
    """
    made = 0
    for index, (x, y, z) in enumerate(posts):
        made += 1
        _box(scene, (post_w, post_w, post_h), (x, y, z), wood, f'{name}_post_{index}',
             _shade(wood.get('color'), index), 0.012)
    for index in range(len(posts) - 1):
        x0, y0, z0 = posts[index]
        x1, y1, z1 = posts[index + 1]
        dx, dy = x1 - x0, y1 - y0
        span = math.hypot(dx, dy)
        if span <= post_w + 0.05:
            continue
        for level, offset in enumerate(rails):
            z = min(z0, z1) + offset
            if abs(dx) >= abs(dy):
                size = (span - post_w, rail_t, rail_h)
                pos = (0.5 * (x0 + x1), y0, z)
            else:
                size = (rail_t, span - post_w, rail_h)
                pos = (x0, 0.5 * (y0 + y1), z)
            made += 1
            _box(scene, size, pos, wood, f'{name}_rail_{index}_{level}',
                 _shade(wood.get('color'), index + level), 0.008)
    return made


def _loop_posts(x0, x1, y0, y1, step):
    """The posts of a rectangular fence, in order round it."""
    pts: list[tuple[float, float]] = []
    x = x0
    while x < x1 - 1e-9:
        pts.append((x, y0))
        x += step
    pts.append((x1, y0))
    y = y0
    while y < y1 - 1e-9:
        pts.append((x1, y))
        y += step
    pts.append((x1, y1))
    x = x1
    while x > x0 + 1e-9:
        pts.append((x, y1))
        x -= step
    pts.append((x0, y1))
    y = y1
    while y > y0 + 1e-9:
        pts.append((x0, y))
        y -= step
    if pts and abs(pts[0][0] - pts[-1][0]) < 1e-9 and abs(pts[0][1] - pts[-1][1]) < 1e-9:
        pts.pop()
    return pts


# -- the barn -----------------------------------------------------------------------

def _barn(scene, x, y, z, wood, dark, stone, name='barn') -> int:
    """A barn: a stone base, timber walls, a gable roof and a wide door."""
    width, depth, wall_h, wall_t = 3.3, 2.5, 1.5, 0.16
    plinth_h = 0.2
    roof_w, roof_d, ridge, ridge_w = width + 0.55, depth + 0.5, 1.2, 0.5
    made = 0

    made += 1
    _box(scene, (width + 0.3, depth + 0.3, plinth_h), (x, y, z), stone,
         f'{name}_plinth', _shade(stone.get('color'), 0), 0.02)
    base = z + plinth_h
    front, back = y - depth / 2 + wall_t / 2, y + depth / 2 - wall_t / 2
    left, right = x - width / 2 + wall_t / 2, x + width / 2 - wall_t / 2
    for label, size, pos in (('front', (width, wall_t, wall_h), (x, front, base)),
                             ('back', (width, wall_t, wall_h), (x, back, base)),
                             ('left', (wall_t, depth - 2 * wall_t, wall_h), (left, y, base)),
                             ('right', (wall_t, depth - 2 * wall_t, wall_h), (right, y, base))):
        made += 1
        _box(scene, size, pos, wood, f'{name}_wall_{label}', _shade(wood.get('color'), 0), 0.015)

    # The roof is one gabled solid whose underside is the plane the walls end on, so
    # the roof and the walls meet exactly and nothing of the roof hangs inside them.
    polygon = [(-roof_w / 2, 0.0), (roof_w / 2, 0.0), (ridge_w / 2, ridge), (-ridge_w / 2, ridge)]
    roof = k.prism(polygon, roof_d, pos=(0, 0, 0), anchor='bottom', name=f'{name}_roof')
    k.rotate(roof, 'x', 90, pivot=(0, 0, 0))
    k.move(roof, x, y + roof_d / 2, base + wall_h + ridge / 2)
    made += 1
    _put(scene, roof, dark, _shade(dark.get('color'), 0))

    made += 1
    _box(scene, (ridge_w + 0.12, roof_d, 0.11), (x, y, base + wall_h + ridge), dark,
         f'{name}_ridge', _shade(dark.get('color'), 1), 0.02)

    made += 1
    _box(scene, (0.95, 0.06, 1.22), (x - 0.55, y - depth / 2 - 0.03, base), dark,
         f'{name}_door', _shade(dark.get('color'), 2), 0.012)
    made += 1
    _box(scene, (0.46, 0.05, 0.4), (x + 0.72, y - depth / 2 - 0.025, base + 0.66), dark,
         f'{name}_window', _shade(dark.get('color'), 0), 0.01)
    return made


# -- trees and shrubs ---------------------------------------------------------------

def _broadleaf(scene, x, y, z, foliage, wood, name='tree', height=3.2, seed=0) -> int:
    """A broadleaf tree: a trunk and a blunt, round crown.

    The crown is a wide lump with a rounded top, not a cone and not a stack of skirts:
    the shape of an oak or a beech, not of a fir.
    """
    trunk_h = height * 0.44
    trunk_r = height * 0.035
    made = 0
    made += 1
    _put(scene, k.cylinder(trunk_r, trunk_h, pos=(x, y, z), segments=8,
                           name=f'{name}_trunk'), wood, _shade(wood.get('color'), seed))
    r = height * 0.3
    profile = [(0.0, 0.0), (r * 0.44, 0.0), (r * 0.76, r * 0.12), (r * 0.94, r * 0.28),
               (r * 1.0, r * 0.46), (r * 0.82, r * 0.58), (r * 0.96, r * 0.72),
               (r * 0.74, r * 0.86), (r * 0.52, r * 0.98), (r * 0.26, r * 1.1),
               (0.0, r * 1.14)]
    made += 1
    _put(scene, k.lathe(profile, pos=(x, y, z + trunk_h), segments=14,
                        name=f'{name}_crown'), foliage, _shade(foliage.get('color'), seed))
    return made


def _bush(scene, x, y, z, foliage, name='bush', radius=0.5, seed=0) -> int:
    """A low clump of leaves."""
    profile = [(0.0, 0.0), (radius * 0.55, 0.0), (radius * 0.92, radius * 0.22),
               (radius, radius * 0.5), (radius * 0.82, radius * 0.78),
               (radius * 0.42, radius * 0.98), (0.0, radius * 1.02)]
    _put(scene, k.lathe(profile, pos=(x, y, z), segments=11, name=name),
         foliage, _shade(foliage.get('color'), seed))
    return 1


# -- stones -------------------------------------------------------------------------

def _rock(scene, x, y, z, material, name, size: float, seed: int = 0, squash: float = 0.6) -> int:
    """A stone lying on the ground: a squat blob with flat sides.

    The foot of a stone is a disc of ``0.78 * size``, and that disc is what has to
    meet the ground, so the caller can measure the ground under it exactly.
    """
    profile = [(0.0, 0.0), (size * 0.78, 0.0), (size, size * squash * 0.42),
               (size * 0.86, size * squash * 0.82), (size * 0.42, size * squash),
               (0.0, size * squash)]
    _put(scene, k.lathe(profile, pos=(x, y, z), segments=7, name=name),
         material, _shade(material.get('color'), seed))
    return 1


def _rock_size(radius, index: int, seed: int) -> float:
    """The size of the stone with this number: the same spread the scene library uses."""
    lo, hi = float(radius[0]), float(radius[1])
    return lo + (hi - lo) * (0.5 + 0.5 * math.sin(index * 2.399 + seed))


# -- the grassland ------------------------------------------------------------------

def grassland(scene, *, ground=None, grass=None, wood=None, stone=None, water_mat=None,
              foliage=None, size=(32.0, 32.0), seed=0):
    """A meadow: rolling green ground, a pond, and a fenced pasture with a barn.

    The land is a plain that rolls in two slow swells and sinks away at the edges, so
    the horizon is a line of hills and not the edge of a table. A pond lies in a
    hollow on one side with stones along its shore; on the other side a flat pasture
    is ringed by a fence of posts and two rails, with a barn inside it. Broadleaf
    trees stand apart in the open, and grass grows in clumps over the whole ground.

    Every material may be left out, in which case one is made, or handed in as a
    material that is already declared.
    """
    ground = _material(scene, ground, 'grassland_ground', 'ground', '#7ba055')
    grass = _material(scene, grass, 'grass_tuft', 'grass', '#8ab558')
    wood = _material(scene, wood, 'fence_wood', 'wood', '#8a5c36')
    stone = _material(scene, stone, 'stone', 'stone', '#8d8a83')
    if water_mat is None:
        # Water that is only half see-through: a pond seen from above should be blue,
        # not a mirror of the sky.
        water_mat = scene.material('pond_water', 'water', '#2c6f93')
        water_mat['transmission'] = 0.35
        water_mat['roughness'] = 0.14
    else:
        water_mat = _material(scene, water_mat, 'pond_water', 'water', '#2c6f93')
    foliage = _material(scene, foliage, 'broadleaf', 'foliage', '#4e7a39')

    half_x, half_y = float(size[0]) / 2.0, float(size[1]) / 2.0
    pond_x, pond_y = -4.8, -2.2
    pond_flat, pond_shelf, pond_bank_r, pond_rim = 2.6, 3.0, 4.2, 5.0
    pond_floor, pond_bank = 1.0, 1.45
    pad_x, pad_y = 5.2, 0.0
    pad_rx, pad_ry = 4.4, 3.6
    pad_blend = 0.5

    def rolling(x, y):
        """The open ground: slow swells, smaller lumps, and far off a line of hills."""
        swell = 1.45 * math.sin(x * 0.105 + 0.9) * math.cos(y * 0.088 - 0.5)
        lumps = 0.7 * math.sin(x * 0.23 - 0.4) * math.cos(y * 0.19 + 1.1)
        ripple = 0.24 * math.sin((x * 0.5 + y * 0.4) * 0.38 + 1.4)
        small = 0.09 * math.sin(x * 0.62 + 0.3) * math.cos(y * 0.55 - 1.0)
        far = max(0.0, (y - 1.0) / 8.0)
        hills = 4.4 * _smooth(far) * (0.58 + 0.66 * math.sin(x * 0.13 + 1.2))
        return 1.85 + swell + lumps + ripple + small + hills

    def bowl(base):
        """The hollow the pond lies in: a flat floor, a flat bank, then the slope up."""
        def height(x, y):
            v = base(x, y)
            d = math.hypot(x - pond_x, y - pond_y)
            if d >= pond_rim:
                return v
            if d <= pond_flat:
                return pond_floor
            if d <= pond_shelf:
                t = (d - pond_flat) / (pond_shelf - pond_flat)
                return pond_floor + (pond_bank - pond_floor) * _smooth(t)
            if d <= pond_bank_r:
                return pond_bank
            t = (d - pond_bank_r) / (pond_rim - pond_bank_r)
            return pond_bank + (max(v, pond_bank) - pond_bank) * _smooth(t)
        return height

    def pasture(base):
        """A level field inside the rolling ground, for the fence and the barn."""
        samples = []
        for i in range(9):
            for j in range(7):
                samples.append(base(pad_x + (i / 8.0 * 2.0 - 1.0) * pad_rx * 0.85,
                                    pad_y + (j / 6.0 * 2.0 - 1.0) * pad_ry * 0.85))
        level = sorted(samples)[len(samples) // 2]

        def height(x, y):
            v = base(x, y)
            d = max(abs(x - pad_x) / pad_rx, abs(y - pad_y) / pad_ry)
            if d >= 1.0 + pad_blend:
                return v
            blend = 1.0 - _smooth((d - 1.0) / pad_blend)
            return level * blend + v * (1.0 - blend)
        return height

    land = pasture(bowl(ground_height(rolling, size, falloff=0.24, clearance=0.03)))

    # The ground itself. Its edges sink towards the horizon so the land does not end
    # in a wall, and its underside is the ground the whole scene stands on.
    ground_mesh = terrain(scene, size=size, height=land, resolution=72, material=ground,
                          name='grassland_ground', bottom=0.0, clearance=0.03)
    # The far ground pales towards the horizon, so the hills behind sit back in the
    # haze instead of standing out as hard shapes.
    _pale_faces(ground_mesh, (0.0, 0.0, 0.0), max(half_x, half_y), far=1.14)
    count = 1

    # The pond: a disc of water lying on the flat floor of the hollow.
    pond_z = _stand(ground_mesh, pond_x, pond_y, 2.0, spread=0.02, circular=True)
    if pond_z is not None:
        water = k.cylinder(2.15, 0.36, pos=(pond_x, pond_y, pond_z),
                           segments=36, name='pond_water')
        _put(scene, water, water_mat, water_mat.get('color'))
        count += 1

    # Stones along the shore of the pond, where the water meets the bank.
    shore = []
    for index in range(14):
        angle = 2.0 * math.pi * index / 14.0 + 0.2
        radius = 3.55 + 0.14 * math.sin(index * 2.1)
        x = pond_x + radius * math.cos(angle)
        y = pond_y + radius * math.sin(angle)
        size = _rock_size((0.14, 0.24), index, seed)
        z = _stand(ground_mesh, x, y, 0.78 * size, spread=0.06)
        if z is not None:
            shore.append((x, y, z, size))
    for index, (x, y, z, size) in enumerate(shore):
        count += _rock(scene, x, y, z, stone, f'shore_stone_{index}', size, seed + index, 0.55)

    # The pasture: a flat field with a fence round it and the barn inside.
    fence_x0, fence_x1 = pad_x - 3.6, pad_x + 3.6
    fence_y0, fence_y1 = pad_y - 2.8, pad_y + 2.8
    posts = []
    for px, py in _loop_posts(fence_x0, fence_x1, fence_y0, fence_y1, 2.2):
        z = _stand(ground_mesh, px, py, 0.08, spread=0.04)
        if z is not None:
            posts.append((px, py, z))
    count += _fence(scene, posts, wood)

    barn_x, barn_y = pad_x + 0.6, pad_y + 0.4
    barn_z = _stand(ground_mesh, barn_x, barn_y, 1.7, spread=0.05)
    if barn_z is not None:
        count += _barn(scene, barn_x, barn_y, barn_z, wood,
                       _material(scene, None, 'barn_dark', 'wood', '#5a3f2c'), stone)

    # Broadleaf trees, standing apart in the open ground.
    tree_spots = ((-12.0, -6.0), (-3.0, -8.0), (10.4, -6.0), (13.0, 2.0), (-12.6, 5.0),
                  (-6.5, -11.6))
    trees = []
    for index, (px, py) in enumerate(tree_spots):
        tall = 4.0 + 0.8 * (index % 3)
        foot = tall * 0.035
        spot = _find_stand(ground_mesh, px, py, foot, spread=0.05, seed=index * 1.7)
        if spot is None:
            continue
        if abs(spot[0] - barn_x) < 4.5 and abs(spot[1] - barn_y) < 4.0:
            continue
        trees.append((spot[0], spot[1], spot[2], tall))
    for index, (px, py, pz, tall) in enumerate(trees):
        count += _broadleaf(scene, px, py, pz, foliage, wood, f'tree_{index}',
                            height=tall, seed=seed + index)

    # Big stones out on the open ground, away from the pasture.
    boulder_spots = ((-13.4, -0.6), (13.6, 1.0), (-4.0, -12.4), (8.0, -12.0), (-13.0, 9.0))
    boulders = []
    for index, (px, py) in enumerate(boulder_spots):
        size = _rock_size((0.4, 0.7), index, seed + 5)
        spot = _find_stand(ground_mesh, px, py, 0.78 * size, spread=0.1, seed=index * 2.3)
        if spot is None:
            continue
        boulders.append((spot[0], spot[1], spot[2], size))
    for index, (px, py, pz, size) in enumerate(boulders):
        count += _rock(scene, px, py, pz, stone, f'boulder_{index}', size, seed + 5 + index, 0.52)

    # The places a clump of grass may not grow: in the pond, in the barn, against a
    # fence post or against a stone.
    bush_spots = ((pad_x - 2.8, pad_y - 1.6), (pad_x - 2.6, pad_y + 1.4),
                   (pad_x + 2.4, pad_y - 1.8))
    blocked: list[tuple[float, float, float]] = [(px, py, 0.55) for px, py, _z, _s in shore]
    blocked += [(px, py, 0.4) for px, py, _z in posts]
    blocked += [(px, py, 0.95) for px, py, _z, _h in trees]
    blocked += [(px, py, 1.1) for px, py, _z, _s in boulders]
    blocked += [(px, py, 0.75) for px, py in bush_spots]

    # Grass in clumps: several patches over the whole ground, each tuft standing on
    # ground that is flat enough for its foot.
    tuft_radius, tuft_height = 0.24, 0.8
    clusters = ((-9.4, 0.4, 2.4), (-3.0, -7.2, 2.4), (-8.4, -8.6, 2.0), (11.6, -6.0, 2.0),
                (1.6, -7.2, 2.4), (8.0, -8.6, 2.0), (-1.0, -2.0, 1.8), (13.4, 5.0, 1.8),
                (-11.0, 8.4, 1.8), (4.0, 9.0, 2.0), (-6.0, -12.0, 1.6), (9.0, 11.0, 1.6),
                (-12.6, -11.4, 1.8), (-5.0, -14.0, 1.8), (1.0, -13.4, 1.6),
                (-14.0, -4.0, 1.6), (-8.0, -4.6, 1.4), (3.4, -10.6, 1.6))
    rng = np.random.default_rng(seed + 17)
    placed: list[tuple[float, float]] = []
    tufts = 0
    for cx, cy, spread in clusters:
        for _ in range(160):
            if tufts >= 86:
                break
            px = cx + (rng.random() - 0.5) * 2.0 * spread
            py = cy + (rng.random() - 0.5) * 2.0 * spread
            if abs(px) > half_x - 1.5 or abs(py) > half_y - 1.5:
                continue
            if math.hypot(px - pond_x, py - pond_y) < 5.9:
                continue
            if abs(px - barn_x) < 2.3 and abs(py - barn_y) < 2.0:
                continue
            if any(math.hypot(px - bx, py - by) < keep for bx, by, keep in blocked):
                continue
            if any(math.hypot(px - qx, py - qy) < 0.68 for qx, qy in placed):
                continue
            z = _stand(ground_mesh, px, py, tuft_radius * 0.5, spread=0.035)
            if z is None:
                continue
            tone = GRASS_TONES[tufts % len(GRASS_TONES)]
            r = tuft_radius * (0.82 + 0.3 * ((tufts * 7) % 5) / 4.0)
            profile = [(0.0, 0.0), (r * 0.5, 0.0), (r * 0.8, tuft_height * 0.26),
                       (r, tuft_height * 0.54), (r * 0.76, tuft_height * 0.78),
                       (r * 0.38, tuft_height * 0.94), (0.0, tuft_height)]
            mesh = k.lathe(profile, pos=(px, py, z), segments=9,
                           name=f'grass_tuft_{tufts}')
            _put(scene, mesh, grass, _tone(grass.get('color'), tone))
            placed.append((px, py))
            tufts += 1
            count += 1
        if tufts >= 86:
            break

    # A few low bushes at the edge of the pasture.
    for index, (px, py) in enumerate(bush_spots):
        z = _stand(ground_mesh, px, py, 0.45, spread=0.07)
        if z is None:
            continue
        count += _bush(scene, px, py, z, foliage, f'bush_{index}', radius=0.52, seed=seed + index)

    # Wildflowers between the clumps of grass: small bright heads that give the
    # meadow a second colour and a sense of scale.
    flower_tones = ('#e8d44a', '#e8a0b4', '#f0f2e6', '#c86ad4')
    flowers = 0
    for _ in range(420):
        if flowers >= 34:
            break
        px = (rng.random() - 0.5) * 2.0 * (half_x - 2.0)
        py = (rng.random() - 0.5) * 2.0 * (half_y - 2.0)
        if math.hypot(px - pond_x, py - pond_y) < 5.6:
            continue
        if abs(px - barn_x) < 2.4 and abs(py - barn_y) < 2.1:
            continue
        if any(math.hypot(px - bx, py - by) < keep for bx, by, keep in blocked):
            continue
        if any(math.hypot(px - qx, py - qy) < 0.42 for qx, qy in placed):
            continue
        z = _stand(ground_mesh, px, py, 0.03, spread=0.02)
        if z is None:
            continue
        head = 0.085 + 0.035 * ((flowers * 5) % 3)
        profile = [(0.0, 0.0), (0.014, 0.0), (0.011, 0.12), (0.022, 0.15),
                   (head, 0.19), (head * 0.82, 0.235), (0.0, 0.245)]
        mesh = k.lathe(profile, pos=(px, py, z), segments=7,
                       name=f'wildflower_{flowers}')
        _put(scene, mesh, grass, flower_tones[flowers % len(flower_tones)])
        flowers += 1
        count += 1

    return _report(scene, count)


# -- the desert ---------------------------------------------------------------------

def _spire(scene, x, y, z, rock, name='spire', height=3.4, seed=0) -> int:
    """A wind-cut column of rock: tall, thin and irregular."""
    r = height * 0.12
    profile = [(0.0, 0.0), (r * 1.12, 0.0), (r * 1.04, height * 0.07),
               (r * 0.96, height * 0.16), (r * 1.0, height * 0.24),
               (r * 0.84, height * 0.33), (r * 0.9, height * 0.45),
               (r * 0.72, height * 0.57), (r * 0.78, height * 0.69),
               (r * 0.56, height * 0.8), (r * 0.37, height * 0.91),
               (r * 0.14, height), (0.0, height * 1.02)]
    _put(scene, k.lathe(profile, pos=(x, y, z), segments=9, name=name),
         rock, _shade(rock.get('color'), seed))
    return 1


def _cactus(scene, x, y, z, mat, name='cactus', height=1.9, seed=0) -> int:
    """A cactus: a ribbed column and two arms that reach out and turn up.

    Each arm leaves the trunk level with the sand and only then turns upwards, so it
    meets the trunk along a line instead of cutting into it.
    """
    r = height * 0.115
    profile = [(0.0, 0.0), (r, 0.0), (r, height * 0.72), (r * 0.93, height * 0.86),
               (r * 0.72, height * 0.95), (r * 0.36, height), (0.0, height * 1.02)]
    made = 0
    made += 1
    _put(scene, k.lathe(profile, pos=(x, y, z), segments=12, name=f'{name}_trunk'),
         mat, _shade(mat.get('color'), seed))
    arm_r = r * 0.5
    for index, (side, up) in enumerate(((1.0, 0.4), (-1.0, 0.58))):
        reach = height * 0.3
        elbow = (reach - r) * 0.45
        rise = height * 0.34
        z0 = z + height * up
        path = [(x + side * r, y, z0),
                (x + side * (r + elbow), y, z0),
                (x + side * (r + elbow), y, z0 + rise)]
        made += 1
        _put(scene, k.tube(path, arm_r, segments=14, cap=True,
                           name=f'{name}_arm_{index}'),
             mat, _shade(mat.get('color'), seed + index + 1))
    return made


def _dead_tree(scene, x, y, z, wood, name='dead_tree', height=2.4, seed=0) -> int:
    """A dead tree: a bare, leaning trunk and a few forks of dry wood."""
    r = height * 0.075
    profile = [(0.0, 0.0), (r * 1.15, 0.0), (r, height * 0.12), (r * 0.92, height * 0.34),
               (r * 0.86, height * 0.56), (r * 0.78, height * 0.72),
               (r * 0.6, height * 0.88), (r * 0.3, height), (0.0, height * 1.03)]
    made = 0
    made += 1
    _put(scene, k.lathe(profile, pos=(x, y, z), segments=7, name=f'{name}_trunk'),
         wood, _shade(wood.get('color'), seed))
    branch_r = r * 0.52
    for index, (angle, up, reach, rise) in enumerate(((0.0, 0.34, 0.9, 0.8),
                                                      (2.3, 0.46, 0.75, 0.66),
                                                      (4.4, 0.3, 0.7, 0.55))):
        dx, dy = math.cos(angle), math.sin(angle)
        start = (x + dx * r * 1.02, y + dy * r * 1.02, z + height * up)
        elbow = branch_r * 1.6
        path = [start,
                (start[0] + dx * elbow, start[1] + dy * elbow, start[2]),
                (start[0] + dx * (elbow + reach * 0.6), start[1] + dy * (elbow + reach * 0.6),
                 start[2] + rise * 0.75),
                (start[0] + dx * (elbow + reach * 0.6), start[1] + dy * (elbow + reach * 0.6),
                 start[2] + rise)]
        made += 1
        _put(scene, k.tube(path, branch_r, segments=14, cap=True,
                           name=f'{name}_branch_{index}'),
             wood, _shade(wood.get('color'), seed + index + 1))
    return made


def _scrub(scene, x, y, z, wood, name='dry_scrub', height=0.6, seed=0) -> int:
    """A dry bush: a knot of bleached twigs standing on nothing but sand."""
    made = 0
    made += 1
    profile = [(0.0, 0.0), (height * 0.09, 0.0), (height * 0.07, height * 0.3),
               (height * 0.05, height * 0.7), (0.0, height)]
    _put(scene, k.lathe(profile, pos=(x, y, z), segments=6, name=f'{name}_stem'),
         wood, _shade(wood.get('color'), seed))
    twig_r = height * 0.035
    for index, angle in enumerate((0.4, 1.9, 3.3, 4.7)):
        dx, dy = math.cos(angle), math.sin(angle)
        reach = height * (0.4 + 0.12 * (index % 3))
        path = [(x, y, z + height * 0.22),
                (x + dx * reach * 0.55, y + dy * reach * 0.55, z + height * 0.42),
                (x + dx * reach, y + dy * reach, z + height * 0.58)]
        made += 1
        _put(scene, k.tube(path, twig_r, segments=10, cap=True,
                           name=f'{name}_twig_{index}'),
             wood, _shade(wood.get('color'), seed + index + 1))
    return made


def desert(scene, *, sand=None, rock=None, wood=None, cactus=None,
           size=(32.0, 32.0), seed=0):
    """A dune field: long dunes, wind-cut spires of rock, cacti and dead wood.

    The sand runs in long dunes whose crests wander across the ground. Each dune has
    a slow windward slope and a steep slip face, and the sand between them lies flat
    enough for a cactus or a dead tree to stand on. Out of the sand rise columns of
    wind-cut rock; cacti stand with their arms turned up; dead wood and small stones
    are scattered about, and the far sand pales towards the horizon.

    Every material may be left out, in which case one is made, or handed in as a
    material that is already declared.
    """
    sand = _material(scene, sand, 'desert_sand', 'ground', '#d9b177')
    rock = _material(scene, rock, 'desert_rock', 'stone', '#a8703f')
    wood = _material(scene, wood, 'dead_wood', 'wood', '#7a6146')
    cactus = _material(scene, cactus, 'cactus', 'foliage', '#4f7a43')

    half_x, half_y = float(size[0]) / 2.0, float(size[1]) / 2.0

    def dune_profile(w: float) -> float:
        """The shape of one dune: flat trough, long slope, crest, steep slip face."""
        if w < 0.18:
            return 0.0
        if w < 0.62:
            return _smooth((w - 0.18) / 0.44)
        if w < 0.68:
            return 1.0
        return 1.0 - _smooth((w - 0.68) / 0.26)

    def drift(y: float) -> float:
        """How far the crest of the dunes has wandered at this point."""
        return 2.4 * math.sin(y * 0.13) + 1.3 * math.sin(y * 0.31 + 1.1)

    def phase(x: float, y: float) -> float:
        """How far along a dune the ground is at this point."""
        return (x - drift(y) + 6.56) / 8.0

    def rolling(x, y):
        swell = 0.42 * math.sin(x * 0.09 + 0.4) * math.cos(y * 0.08 - 0.8)
        ripple = 0.04 * math.sin((x * 0.8 + y * 0.6) * 0.5 + 2.0)
        amp = 2.35 + 0.55 * math.sin(y * 0.07 + 0.7)
        dunes = amp * dune_profile(phase(x, y) % 1.0)
        far = max(0.0, (y - 2.0) / 9.0)
        ridge = 2.2 * _smooth(far) * (0.6 + 0.55 * math.sin(x * 0.09 + 0.4))
        return 0.8 + dunes + swell + ripple + ridge

    land = ground_height(rolling, size, falloff=0.42, clearance=0.03)
    ground_mesh = terrain(scene, size=size, height=land, resolution=80, material=sand,
                          name='desert_ground', bottom=0.0, clearance=0.03)
    # The sand pales towards the horizon, so the far dunes sit back in the haze.
    _pale_faces(ground_mesh, (0.0, 0.0, 0.0), max(half_x, half_y), far=1.12)
    count = 1

    # The flat troughs between the dunes are where things can stand.
    def trough_x(y: float, which: int) -> float:
        """The middle of the flat sand in the trough with this number."""
        return drift(y) + which * 8.0 - 6.56

    def stand(x: float, y: float, foot: float, spread: float = 0.08):
        """The height to stand at, or None when the sand there is too steep."""
        if abs(x) > half_x - 2.0 or abs(y) > half_y - 2.0:
            return None
        return _stand(ground_mesh, x, y, foot, spread)

    occupied: list[tuple[float, float, float]] = []

    def clear_of_others(x: float, y: float, keep: float) -> bool:
        return not any(math.hypot(x - ox, y - oy) < keep for ox, oy, _k in occupied)

    # Hoodoos of wind-cut rock, standing out of the sand.
    spire_plan = ((0, 1.0), (1, 5.0), (2, 9.0), (1, -8.0), (0, 12.0), (2, -3.0),
                  (1, 10.5), (0, -3.5), (2, 12.5), (1, 0.5), (0, 8.5), (2, 4.0))
    for index, (which, y) in enumerate(spire_plan):
        x = trough_x(y, which)
        tall = 3.4 + 0.7 * (index % 3)
        z = stand(x, y, tall * 0.12 * 1.12, spread=0.14)
        if z is None or not clear_of_others(x, y, 1.5):
            continue
        occupied.append((x, y, 1.0))
        count += _spire(scene, x, y, z, rock, f'rock_spire_{index}',
                        height=tall, seed=seed + index)

    # Low mesas: broad, flat-topped blocks of rock between the spires.
    mesa_plan = ((1, -3.0), (2, 5.5), (0, 8.0), (1, 6.0), (2, -7.5))
    for index, (which, y) in enumerate(mesa_plan):
        x = trough_x(y, which)
        z = stand(x, y, 0.9, spread=0.14)
        if z is None or not clear_of_others(x, y, 2.4):
            continue
        occupied.append((x, y, 1.4))
        radius = 1.0 + 0.25 * (index % 3)
        profile = [(0.0, 0.0), (radius * 0.9, 0.0), (radius, radius * 0.16),
                   (radius * 0.82, radius * 0.52), (radius * 0.74, radius * 0.82),
                   (radius * 0.5, radius * 0.94), (0.0, radius * 0.96)]
        _put(scene, k.lathe(profile, pos=(x, y, z), segments=11,
                            name=f'rock_mesa_{index}'),
             rock, _shade(rock.get('color'), index + 1))
        count += 1

    # Cacti in the sand.
    cactus_plan = ((0, -5.0), (1, -1.0), (2, 2.0), (1, 7.5), (0, 10.5), (2, -10.0),
                    (1, -11.5), (0, 4.5), (2, 7.0), (1, -8.5), (0, -1.5), (2, -6.0),
                    (0, 2.5), (1, -4.0), (2, 10.0), (0, -8.5), (1, 12.5), (2, -11.5))
    for index, (which, y) in enumerate(cactus_plan):
        x = trough_x(y, which)
        tall = 1.7 + 0.35 * (index % 3)
        z = stand(x, y, tall * 0.115, spread=0.08)
        if z is None or not clear_of_others(x, y, 1.3):
            continue
        occupied.append((x, y, 0.7))
        count += _cactus(scene, x, y, z, cactus, f'cactus_{index}',
                         height=tall, seed=seed + index)

    # Dead wood, bleached by the sun.
    dead_plan = ((1, 3.5), (2, -4.5), (0, 6.5), (1, -6.0), (2, 12.0), (0, -9.0),
                 (2, 0.5), (0, 5.0), (1, -10.5))
    for index, (which, y) in enumerate(dead_plan):
        x = trough_x(y, which)
        tall = 2.2 + 0.3 * (index % 2)
        z = stand(x, y, tall * 0.075 * 1.15, spread=0.07)
        if z is None or not clear_of_others(x, y, 1.3):
            continue
        occupied.append((x, y, 0.7))
        count += _dead_tree(scene, x, y, z, wood, f'dead_tree_{index}',
                            height=tall, seed=seed + index)

    # Ripples in the sand: thin pale discs lying flat on the ground.
    ripples = 0
    for which in (0, 1, 2):
        for y in (-7.0, -2.0, 4.0, 8.5):
            x = trough_x(y, which)
            if not clear_of_others(x, y, 0.9):
                continue
            z = stand(x, y, 0.3, spread=0.08)
            if z is None:
                continue
            radius = 0.3 + 0.05 * ((ripples * 3) % 3)
            mesh = k.cylinder(radius, 0.035, pos=(x, y, z), segments=18,
                              name=f'sand_ripple_{ripples}')
            _put(scene, mesh, sand, _tone(sand.get('color'), 1.16))
            occupied.append((x, y, 0.55))
            ripples += 1
            count += 1

    # Small stones lying on the sand.
    rng = np.random.default_rng(seed + 31)
    pebbles = []
    for index in range(18):
        if len(pebbles) >= 14:
            break
        which = int(rng.integers(0, 3))
        y = -half_y + 3.0 + rng.random() * (2 * half_y - 6.0)
        x = trough_x(y, which) + (rng.random() - 0.5) * 2.4
        if not clear_of_others(x, y, 0.7):
            continue
        size = _rock_size((0.14, 0.28), index, seed + 3)
        z = stand(x, y, 0.78 * size, spread=0.09)
        if z is None:
            continue
        pebbles.append((x, y, z, size))
    for index, (px, py, pz, size) in enumerate(pebbles):
        count += _rock(scene, px, py, pz, rock, f'pebble_{index}', size, seed + 3 + index, 0.5)

    # Dry scrub: a low, bleached bush that has survived on nothing.
    scrub_plan = ((0, 2.5), (2, -8.0), (1, 9.0), (0, -7.0), (2, 10.0))
    for index, (which, y) in enumerate(scrub_plan):
        x = trough_x(y, which)
        if not clear_of_others(x, y, 0.9):
            continue
        z = stand(x, y, 0.06, spread=0.05)
        if z is None:
            continue
        occupied.append((x, y, 0.7))
        count += _scrub(scene, x, y, z, wood, f'dry_scrub_{index}',
                        height=0.55 + 0.1 * (index % 3), seed=seed + index)

    return _report(scene, count)
