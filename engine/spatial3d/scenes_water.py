"""The coast and the night sea: two views of water.

A coastline is two things at once: a line where the land stops and the sea begins, and
a place where you can stand and look at one while the other is behind you. The first
scene here is that place - a beach with surf on it, driftwood in the sand and a dense
forest of pines and oaks behind. The second is the same idea at night: a black sea, a
lighthouse on its reef, a moon with a path of light across the water, and a sky full of
stars.

Both scenes keep the two rules the rest of the engine expects: the parts touch but never
overlap, and the scene stands on the ground at z = 0. They also have to answer a harder
question - what holds up a star? The answer here is a solid panel of night sky that
stands on the ground behind the water; the stars, the moon and the far islands are
bumps on its face, so every one of them rests on something real.

    from spatial3d import kit as k
    from spatial3d import scenes_water as sw

    s = k.Scene()
    sw.forest_sea(s)
    scene = s
"""
from __future__ import annotations

import math
import random

import numpy as np

from . import kit as k
from .details import _box, _material, _put, _shade
from .scenes import (ground_height, scatter_rocks, scatter_trees, surface_height, terrain,
                     water, with_shelves)

__all__ = ['forest_sea', 'starry_sea']


# -- small helpers -----------------------------------------------------------------

def _smooth(t):
    """0 below 0, 1 above 1, and a soft curve in between."""
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def _swell(x, y, seed=0, amount=0.02):
    """The slow rise and fall of the water at one point."""
    return amount * (math.sin(x * 0.9 + seed) * 0.6 + math.cos(y * 1.1 - seed) * 0.4)


def _dome(radius, pos, segments=14, rings=6, name='dome'):
    """A half ball whose flat face lies in the plane ``y = pos[1]``, the dome facing -y.

    A dome is what a star on a wall is: it sits against the wall, its flat back glued
    to the surface and its round front standing out of it.
    """
    profile = [(0.0, 0.0)]
    for step in range(rings + 1):
        angle = math.pi / 2 * step / rings
        profile.append((radius * math.cos(angle), radius * math.sin(angle)))
    mesh = k.lathe(profile, pos=(0.0, 0.0, 0.0), anchor='origin', segments=segments, name=name)
    k.rotate(mesh, 'x', 90, pivot=(0.0, 0.0, 0.0))
    k.move(mesh, float(pos[0]), float(pos[1]), float(pos[2]))
    return mesh


def _tree(scene, x, y, z, tall, material, name, kind='conifer', index=0):
    """A tree: a trunk and a crown, standing on the ground at ``z``.

    A conifer is a stack of skirts, a broadleaf a trunk with a rounded crown. The
    shapes are drawn here rather than borrowed so that a wood of twenty-four trees
    stays light enough for the engine to compare every branch with the ground.
    """
    trunk_h = tall * (0.17 if kind == 'conifer' else 0.42)
    trunk_r = tall * 0.028
    trunk = k.cylinder(trunk_r, trunk_h, pos=(x, y, z), segments=7, name=f'{name}_trunk')
    _put(scene, trunk, material, _shade(material.get('color'), index))
    crown_h = tall - trunk_h
    if kind == 'conifer':
        radius = tall * 0.27
        skirts = 5
        step = crown_h / skirts
        profile = [(0.0, 0.0), (trunk_r * 1.05, 0.0)]
        for i in range(skirts):
            r = radius * ((1.0 - i / skirts) ** 0.8)
            z0 = step * i
            profile.append((r * 0.88, z0 + step * 0.58))
            profile.append((r, z0 + step * 0.24))
            profile.append((r * 0.72, z0 + step * 0.82))
        profile.append((0.0, crown_h + step * 0.3))
    else:
        profile = [(0.0, 0.0), (tall * 0.13, crown_h * 0.16), (tall * 0.17, crown_h * 0.46),
                   (tall * 0.13, crown_h * 0.74), (tall * 0.05, crown_h * 0.94), (0.0, crown_h)]
    crown = k.lathe(profile, pos=(x, y, z + trunk_h), segments=9, name=f'{name}_crown')
    _put(scene, crown, material, _shade(material.get('color'), index))
    return 2


def _slab_from_rows(rows, tops, bottoms, name):
    """A closed solid between two surfaces laid out on the same grid of points.

    ``rows`` is a list of rows of (x, y) points; ``tops`` and ``bottoms`` give the
    height of the upper and the lower surface at every point of that grid. The two
    surfaces are stitched together around the rim, so the result is one solid and not
    a sheet of paper.
    """
    nv = len(rows)
    nc = len(rows[0])
    verts: list[list[float]] = []
    for j in range(nv):
        for i in range(nc):
            x, y = rows[j][i]
            verts.append([float(x), float(y), float(tops[j][i])])
    for j in range(nv):
        for i in range(nc):
            x, y = rows[j][i]
            verts.append([float(x), float(y), float(bottoms[j][i])])
    off = nv * nc
    faces: list[list[int]] = []
    for j in range(nv - 1):
        for i in range(nc - 1):
            a = j * nc + i
            b = a + 1
            c = a + nc + 1
            d = a + nc
            faces.append([a, b, c])
            faces.append([a, c, d])
            faces.append([a + off, c + off, b + off])
            faces.append([a + off, d + off, c + off])
    ring: list[int] = []
    ring.extend(range(0, nc))
    ring.extend(j * nc + nc - 1 for j in range(1, nv))
    ring.extend((nv - 1) * nc + i for i in range(nc - 2, -1, -1))
    ring.extend(j * nc for j in range(nv - 2, 0, -1))
    for n in range(len(ring)):
        nxt = (n + 1) % len(ring)
        a, b = ring[n], off + ring[n]
        c, d = off + ring[nxt], ring[nxt]
        faces.append([a, b, c])
        faces.append([a, c, d])
    return k.Mesh(np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64), name)


def _report(scene, count: int) -> dict:
    """The small report each scene hands back."""
    lo, hi = scene._scene.bbox()
    size = hi - lo
    return {
        'objects': int(count),
        'height': round(float(size[2]), 6),
        'size': [round(float(x), 6) for x in size],
    }


# -- 1. the coast, where the forest meets the sea ------------------------------------

# The height of the water at rest. It is low on purpose: the sea has to run into the
# ground of the picture, not sit on a tray above it.
SEA_LEVEL = 0.12
# How far the water reaches past the waterline, in the units of the height function.
SHORE_REACH = 0.30
# How wide the pale band of shallow water along the beach is.
SHALLOW_BAND = 3.0
# The bed under the water: it falls away from the shore and then runs flat.
BED_SLOPE = 0.30
# How finely the ground and the water are cut up. The checks in the engine compare
# every part with every other one, so a mesh that is not finer than it needs to be
# costs minutes and buys nothing.
GROUND_RES = 28
SEA_RES_X = 40
SEA_RES_Y = 10
SHALLOW_ROWS = 5
BEACH_ROWS = 6
# The sea runs out past the edge of the land, so that the foreground of the picture is
# water and not the ground the scene stands on.
SEA_X0 = -34.0
SEA_X1 = 20.0
SEA_REACH_OUT = 30.0


def _shore(x):
    """The waterline at this x: a coast that crosses the scene and bends twice."""
    return (0.15 * x + 2.4 * math.sin(x * 0.19 + 0.5) + 0.9 * math.sin(x * 0.43 - 1.0))


def _shore(x):
    """The waterline at this x: a coast that crosses the scene and bends twice."""
    return (0.45 * x + 2.6 * math.sin(x * 0.17 + 0.6) + 1.1 * math.sin(x * 0.41 - 1.0))


def _coast_height(x, y, size, level, land_above):
    """The height of the ground at one point: sea floor in front, land behind."""
    q = _shore(x) - y
    if q >= 0.0:
        # The sea floor: a straight slope out of the water, then the deep flat.
        if q <= 0.5:
            return level - BED_SLOPE * q
        return max(0.02, level - BED_SLOPE * 0.5 - 0.08 * _smooth((q - 0.5) / 9.0))
    return level + land_above(x, y, -q)


def _coast_land_above(size, level):
    """The height of the land above the waterline, with its edges sinking away."""
    def above(x, y, d):
        if d <= 0.6:
            h = 0.22 * d
        elif d <= 3.5:
            h = 0.132 + 0.05 * (d - 0.6)
        else:
            hills = (0.95 * math.sin(x * 0.16 + 0.9) * math.cos(y * 0.13 - 0.3)
                     + 0.45 * math.sin(x * 0.37 - 1.4) * math.cos(y * 0.31 + 0.8))
            h = 0.257 + 0.19 * (d - 3.5) + hills * _smooth((d - 3.5) / 3.0)
        return max(0.0, h)

    base = ground_height(lambda x, y: above(x, y, max(0.0, y - _shore(x))), size,
                         falloff=0.26, clearance=0.02)
    return lambda x, y, d: base(x, y)


def forest_sea(scene, *, ground=None, sand=None, foliage=None, wood=None, rock=None,
               water_mat=None, size=(34.0, 34.0), seed=0):
    """A shore where a dense forest meets the sea.

    The land is one solid whose edges sink away to the horizon. The sea is a second
    solid that lies on the sea floor and stops short of the waterline, so the beach
    between them stays dry. Along that line the surf breaks in a row of white crests;
    behind it the sand carries driftwood, and further back the forest closes in, pines
    and oaks mixed, thickest near the water.
    """
    ground = _material(scene, ground, 'coast_ground', 'ground', '#4f7a3f')
    sand = _material(scene, sand, 'beach_sand', 'ground', '#d6bd93')
    foliage = _material(scene, foliage, 'coast_foliage', 'foliage', '#2f5d3a')
    wood = _material(scene, wood, 'driftwood', 'wood', '#8d7a5c')
    rock = _material(scene, rock, 'coast_rock', 'stone', '#8d8a83')
    if water_mat is None:
        water_mat = scene.material('sea_water', 'water', '#2f6f8c', transmission=0.4)
    foam_mat = _material(scene, None, 'surf_foam', 'matte', '#eef4f6')

    sx, sy = float(size[0]), float(size[1])
    level = SEA_LEVEL

    # -- the ground ---------------------------------------------------------------
    land_above = _coast_land_above(size, level)

    def height(x, y):
        return _coast_height(x, y, size, level, land_above)

    # The trees are picked out first: each one gets a flat shelf of its own, so that
    # it stands on level ground instead of cutting into a slope. They also keep their
    # distance from one another, so that no crown grows into another crown.
    rng = random.Random(seed + 5)
    conifers: list[tuple[float, float]] = []
    broadleaf: list[tuple[float, float]] = []
    placed: list[tuple[float, float]] = []
    tries = 0
    while len(conifers) + len(broadleaf) < 46 and tries < 4000:
        tries += 1
        x = rng.uniform(-sx / 2 + 1.2, sx / 2 - 1.2)
        line = _shore(x)
        # A distance inland that leans towards the water: most trees near the shore.
        d = 1.6 + 13.0 * rng.random() ** 1.5
        y = line + d
        if y > sy / 2 - 1.4:
            continue
        if height(x, y) < level + 0.5:
            continue
        if any(math.hypot(x - px, y - py) < 2.5 for px, py in placed):
            continue
        placed.append((x, y))
        (conifers if rng.random() < 0.64 else broadleaf).append((x, y))
    shelves = [(x, y, 1.25) for x, y in conifers + broadleaf]
    shelfed = with_shelves(height, shelves)
    ground_mesh = terrain(scene, size=size, height=shelfed, resolution=GROUND_RES,
                          material=ground, name='coast_ground', bottom=0.0, clearance=0.02)

    def bed(x, y):
        """The height of the ground, measured on the mesh that was actually built."""
        found = surface_height(ground_mesh, x, y)
        return found if found is not None else shelfed(x, y)

    def floor_at(x, y):
        """The height of the ground, measured on the mesh that was built.

        The sea floor and the beach are straight lines, so the mesh that was built
        agrees with the height function to the millimetre there, and the water and
        the sand can be laid on it. Everywhere else the measurement is the only
        height that can be trusted.
        """
        found = surface_height(ground_mesh, x, y)
        if found is not None:
            return found
        return shelfed(x, y)
    # -- the sea ------------------------------------------------------------------
    # The water lies on the sea floor and stops a little short of the waterline; the
    # wet sand in between is where the surf breaks. Farther out it runs on past the
    # edge of the land, so the foreground of the picture is water and not grass.
    reach = SHORE_REACH
    band = SHALLOW_BAND
    rows: list[list[tuple[float, float]]] = []
    tops: list[list[float]] = []
    bottoms: list[list[float]] = []
    res_x, res_y = SEA_RES_X, SEA_RES_Y
    for j in range(res_x):
        x = SEA_X0 + (SEA_X1 - SEA_X0) * j / (res_x - 1)
        edge = _shore(x) - reach - band
        row: list[tuple[float, float]] = []
        top: list[float] = []
        bot: list[float] = []
        # How far out to sea this column runs: near the left it reaches far enough to
        # fill the bottom of the picture, on the right it stops sooner.
        out = SEA_REACH_OUT - 0.75 * max(0.0, x)
        for i in range(res_y):
            # The columns are dense near the shore, where the floor changes fast.
            u = (i / (res_y - 1)) ** 1.6
            q = reach + band + (out - reach - band) * u
            y = _shore(x) - q
            row.append((x, y))
            top.append(level + _swell(x, y, seed, 0.018))
            bot.append(0.03)
        rows.append(row)
        tops.append(top)
        bottoms.append(bot)
    sea = _slab_from_rows(rows, tops, bottoms, 'sea_water')
    _put(scene, sea, water_mat, water_mat.get('color'))

    # A pale band of shallow water along the beach: the sea floor is close to the
    # surface there, so the light comes through and the water turns pale green.
    shallow_rows: list[list[tuple[float, float]]] = []
    shallow_tops: list[list[float]] = []
    shallow_bottoms: list[list[float]] = []
    for j in range(res_x):
        x = SEA_X0 + (SEA_X1 - SEA_X0) * j / (res_x - 1)
        edge = _shore(x) - reach
        row = []
        top = []
        bot = []
        for i in range(SHALLOW_ROWS):
            u = i / (SHALLOW_ROWS - 1)
            y = (edge - band) + band * u
            row.append((x, y))
            top.append(level + _swell(x, y, seed, 0.018))
            bot.append(max(0.05, floor_at(x, y) + 0.03))
        shallow_rows.append(row)
        shallow_tops.append(top)
        shallow_bottoms.append(bot)
    shallow = _slab_from_rows(shallow_rows, shallow_tops, shallow_bottoms, 'sea_shallow')
    _put(scene, shallow, scene.material('sea_shallow', 'water', '#63b6b4', transmission=0.5),
         _shade('#63b6b4', 0))

    # -- the sand of the beach ------------------------------------------------------
    # A strip of sand lying on the ground along the shore.
    sand_rows: list[list[tuple[float, float]]] = []
    sand_tops: list[list[float]] = []
    sand_bottoms: list[list[float]] = []
    for j in range(res_x):
        x = SEA_X0 + (SEA_X1 - SEA_X0) * j / (res_x - 1)
        line = _shore(x)
        row = []
        top = []
        bot = []
        for i in range(BEACH_ROWS):
            u = i / (BEACH_ROWS - 1)
            y = line + (reach + 3.4) * u
            row.append((x, y))
            base = floor_at(x, y)
            bot.append(base + 0.02)
            top.append(base + 0.07)
        sand_rows.append(row)
        sand_tops.append(top)
        sand_bottoms.append(bot)
    beach = _slab_from_rows(sand_rows, sand_tops, sand_bottoms, 'beach_sand')
    _put(scene, beach, sand, sand.get('color'))

    # -- the surf --------------------------------------------------------------------
    # A row of white crests along the waterline, each one riding on the water.
    rng = random.Random(seed + 17)
    made = 4
    placed = []
    for index in range(22):
        x = SEA_X0 + 3.0 + (SEA_X1 - SEA_X0 - 6.0) * (index + 0.5) / 22 + rng.uniform(-0.5, 0.5)
        line = _shore(x)
        y = line - rng.uniform(0.45, 1.15)
        z = level + _swell(x, y, seed, 0.018)
        width = rng.uniform(1.1, 2.1)
        half = width * 0.5
        # Two crests that sit on top of each other look like one, and cut into one another.
        if any(abs(x - px) < (half + ph) * 0.95 and abs(y - py) < 0.9 for px, py, ph in placed):
            continue
        placed.append((x, y, half))
        rise = half * 0.16
        mesh = k.sphere(half, pos=(x, y, z + 0.012 + rise), anchor='center', segments=12,
                        rings=7, name=f'wave_{index:02d}')
        k.scale(mesh, 1.0, 0.4, 0.16, pivot=(x, y, z + 0.012 + rise))
        _put(scene, mesh, foam_mat, _shade(foam_mat.get('color'), index))
        made += 1

    # -- the reef --------------------------------------------------------------------
    # Rocks in the water: they stand on the surface of the sea, the way a reef shows
    # itself above the swell.
    reef_spots = []
    for index in range(8):
        x = SEA_X0 + 6.0 + (SEA_X1 - SEA_X0 - 12.0) * (index + 0.35) / 8 + rng.uniform(-1.1, 1.1)
        line = _shore(x)
        y = line - rng.uniform(3.0, 7.0)
        z = level + _swell(x, y, seed, 0.018)
        reef_spots.append((x, y, z + 0.012))
    scatter_rocks(scene, reef_spots, rock, name='reef_rock', radius=(0.5, 1.1), seed=seed,
                  squash=0.8)

    # -- the driftwood ---------------------------------------------------------------
    # Sticks driven into the sand: each one stands up out of the beach at a slant.
    for index in range(6):
        x = -sx / 2 + 3.5 + (sx - 7.0) * (index + 0.5) / 6 + rng.uniform(-1.4, 1.4)
        line = _shore(x)
        y = line + rng.uniform(0.8, 3.2)
        z = floor_at(x, y) + 0.07
        length = rng.uniform(1.2, 2.0)
        lean = rng.uniform(16.0, 32.0)
        radius = 0.085
        # The foot of the stick rests on the sand; the round end of it is tilted, so it
        # is set a little above the sand to keep the two from cutting into each other.
        mesh = k.cylinder(radius, length, pos=(x, y, z + radius * math.sin(math.radians(lean)) + 0.01),
                          anchor='bottom', segments=8, name=f'driftwood_{index:02d}')
        k.rotate(mesh, 'x', lean, pivot=(x, y, z))
        k.rotate(mesh, 'z', rng.uniform(0.0, 180.0), pivot=(x, y, z))
        _put(scene, mesh, wood, _shade(wood.get('color'), index))
        made += 1

    # -- the forest --------------------------------------------------------------------
    # The trees stand on the land, thickest near the water, thinning as the ground
    # rises. Pines and oaks are mixed through the whole wood.
    pine_spots = []
    for x, y in conifers:
        z = bed(x, y)
        pine_spots.append((x, y, z + 0.015))
    oak_spots = []
    for x, y in broadleaf:
        z = bed(x, y)
        oak_spots.append((x, y, z + 0.015))
    for index, (x, y, z) in enumerate(pine_spots):
        tall = 3.6 + 1.9 * (0.5 + 0.5 * math.sin(index * 1.618 + seed))
        _tree(scene, x, y, z, tall, foliage, f'pine_{index}', kind='conifer', index=index)
    for index, (x, y, z) in enumerate(oak_spots):
        tall = 2.8 + 1.5 * (0.5 + 0.5 * math.sin(index * 2.13 + seed))
        _tree(scene, x, y, z, tall, foliage, f'oak_{index}', kind='broadleaf', index=index)

    # -- the light and the camera -----------------------------------------------------
    # A low sun over the water on the right, a cool sky on the left: the forest is
    # rim-lit and the sea carries the last of the day.
    scene.light('SUN', azimuth=58.0, elevation=13.0, energy=5.0, color='#ffcf95', angle=2.0,
                role='key')
    scene.light('AREA', azimuth=-120.0, elevation=26.0, energy=90.0, color='#a8c8f0', size=12.0,
                role='fill')
    scene.light('AREA', azimuth=120.0, elevation=34.0, energy=110.0, color='#ffe0b0', size=8.0,
                role='rim')
    scene.set_camera(azimuth=-40.0, elevation=23.0, fov=33.0, margin=1.1, blur=2.0,
                     target=(0.0, 0.0, 1.6))

    return _report(scene, made + 4 + len(pine_spots) * 2 + len(oak_spots) * 2 + len(reef_spots))


# -- 2. the starry sea, under a moon --------------------------------------------------

# The night sky is a solid panel that stands on the ground behind the water. The stars,
# the moon and the far islands are bumps on its face, so nothing floats.
SKY_FRONT = 15.5
SKY_BACK = 16.25
SKY_TOP = 15.0
SKY_HALF = 22.0
NIGHT_LEVEL = 0.16


def starry_sea(scene, *, water_mat=None, rock=None, wood=None, glow=None, star_mat=None,
               size=(34.0, 34.0), seed=0):
    """A black sea at night, with a lighthouse, a moon and a sky full of stars.

    The sky is a solid panel of night standing behind the water. The stars, the band of
    the milky way and the moon are half balls set against its face, so they rest on
    something solid instead of hanging in the air. On the water a pale path of light
    runs from the moon towards the shore, and a lighthouse keeps its lamp on a reef.
    """
    water_mat = _material(scene, water_mat, 'night_water', 'water', '#0b1a33')
    rock = _material(scene, rock, 'night_rock', 'stone', '#3b3f47')
    wood = _material(scene, wood, 'lighthouse_wood', 'wood', '#c8cdd4')
    glow = _material(scene, glow, 'lamp_glow', 'emission', '#ffd9a0')
    star_mat = _material(scene, star_mat, 'star_glow', 'emission', '#eaf2ff')
    sky_mat = _material(scene, None, 'night_sky', 'matte', '#0d1729')

    sx, sy = float(size[0]), float(size[1])
    level = NIGHT_LEVEL
    made = 0

    # -- the sea ---------------------------------------------------------------------
    sea = water(scene, size=(sx, SKY_FRONT + sy / 2), level=level, bottom=0.0,
                material=water_mat, name='night_sea', resolution=34, swell=0.026, seed=seed)
    k.move(sea, 0.0, (SKY_FRONT - sy / 2) / 2.0, 0.0)
    made += 1

    def surface(x, y):
        """The height of the water at one point."""
        return level + _swell(x, y, seed, 0.026)

    # -- the sky ----------------------------------------------------------------------
    # The panel stands from the waterline up into the night, its face turned to the
    # camera. Its front is exactly where the stars are set.
    sky = k.bevel_box((2 * SKY_HALF, SKY_BACK - SKY_FRONT, SKY_TOP), 0.05,
                      pos=(0.0, 0.5 * (SKY_FRONT + SKY_BACK), 0.0), name='night_sky')
    _put(scene, sky, sky_mat, sky_mat.get('color'))
    made += 1

    # The stars: many small half balls against the sky, uneven in size and never in a
    # grid. A denser band of tiny ones crosses the sky as the milky way.
    rng = random.Random(seed + 31)
    star_index = 0
    for _ in range(58):
        x = rng.uniform(-SKY_HALF + 0.8, SKY_HALF - 0.8)
        z = rng.uniform(1.6, SKY_TOP - 0.9)
        radius = rng.uniform(0.055, 0.16)
        mesh = _dome(radius, (x, SKY_FRONT, z), segments=10, rings=5, name=f'star_{star_index:02d}')
        _put(scene, mesh, star_mat, _shade(star_mat.get('color'), star_index))
        star_index += 1
        made += 1

    # The milky way: a band of tiny stars running diagonally across the sky.
    band_a = (-SKY_HALF + 1.0, 4.2)
    band_b = (SKY_HALF - 1.0, 12.4)
    for index in range(64):
        t = index / 63
        x = band_a[0] + (band_b[0] - band_a[0]) * t
        z = band_a[1] + (band_b[1] - band_a[1]) * t
        x += rng.uniform(-0.55, 0.55)
        z += rng.uniform(-0.75, 0.75)
        if not (-SKY_HALF + 0.5 < x < SKY_HALF - 0.5) or not (1.4 < z < SKY_TOP - 0.5):
            continue
        radius = rng.uniform(0.035, 0.085)
        mesh = _dome(radius, (x, SKY_FRONT, z), segments=8, rings=4,
                     name=f'milky_way_{index:02d}')
        _put(scene, mesh, star_mat, _shade(star_mat.get('color'), index))
        made += 1

    # The moon, high on one side of the sky.
    moon = _dome(1.15, (-12.4, SKY_FRONT, 10.6), segments=24, rings=10, name='moon')
    _put(scene, moon, star_mat, '#f6f2e2')
    made += 1

    # -- the lighthouse on its reef ------------------------------------------------------
    reef_x, reef_y = 9.6, 6.4
    reef_z = surface(reef_x, reef_y)
    reef_profile = [(0.0, 0.0), (1.55, 0.0), (1.75, 0.22), (1.45, 0.62),
                    (0.95, 0.95), (0.55, 1.15), (0.0, 1.2)]
    reef = k.lathe(reef_profile, pos=(reef_x, reef_y, reef_z + 0.035), segments=12,
                   name='reef_rock')
    _put(scene, reef, rock, _shade(rock.get('color'), 1))
    made += 1

    tower_base = reef_z + 0.035 + 1.2
    tower = k.cylinder(0.62, 3.6, pos=(reef_x, reef_y, tower_base), radius_top=0.42,
                       segments=16, name='lighthouse_tower')
    _put(scene, tower, wood, _shade(wood.get('color'), 0))
    made += 1

    gallery = k.cylinder(0.78, 0.18, pos=(reef_x, reef_y, tower_base + 3.6), segments=16,
                         name='lighthouse_gallery')
    _put(scene, gallery, wood, _shade(wood.get('color'), 1))
    made += 1

    lamp = k.cylinder(0.34, 0.72, pos=(reef_x, reef_y, tower_base + 3.78), segments=12,
                      name='lighthouse_lamp')
    _put(scene, lamp, glow, glow.get('color'))
    made += 1

    roof = k.cone(0.52, 0.62, pos=(reef_x, reef_y, tower_base + 4.5), segments=12,
                  name='lighthouse_roof')
    _put(scene, roof, rock, _shade(rock.get('color'), 0))
    made += 1

    # -- the far islands, layer on layer along the horizon --------------------------------
    for index, (ix, iw, ih) in enumerate(((-13.0, 1.9, 0.5), (-1.5, 2.4, 0.38), (14.5, 1.3, 0.28))):
        iz = surface(ix, SKY_FRONT - 1.6)
        profile = [(0.0, 0.0), (iw * 0.55, 0.0), (iw * 0.5, ih * 0.45),
                   (iw * 0.3, ih * 0.85), (0.0, ih)]
        island = k.lathe(profile, pos=(ix, SKY_FRONT - 1.6, iz + 0.035), segments=10,
                         name=f'far_island_{index}')
        _put(scene, island, rock, _shade('#2a3348', index))
        made += 1

    # -- the path of the moon on the water -----------------------------------------------
    # A run of pale patches from the moon towards the shore, each one riding on the
    # surface of the water and growing as it comes closer.
    moon_x, moon_y = -12.4, SKY_FRONT
    for index in range(13):
        t = (index + 1) / 13.0
        x = moon_x + (-8.6 - moon_x) * t
        y = moon_y + (-1.2 - moon_y) * t
        z = surface(x, y)
        length = 0.45 + 1.5 * t
        width = 0.22 + 0.55 * t
        mesh = k.cylinder(1.0, 0.05, pos=(x, y, z + 0.035), anchor='bottom', segments=14,
                          name=f'moon_path_{index:02d}')
        k.scale(mesh, width, length, 1.0, pivot=(x, y, z + 0.035))
        k.rotate(mesh, 'z', -28.0, pivot=(x, y, z + 0.035))
        _put(scene, mesh, _material(scene, None, 'moon_glitter', 'emission', '#9fc4ff'),
             _shade('#9fc4ff', index))
        made += 1

    # -- the light and the camera ---------------------------------------------------------
    scene.light('SUN', azimuth=-40.0, elevation=26.0, energy=1.6, color='#9fc0ff', angle=6.0,
                role='key')
    scene.light('AREA', azimuth=-30.0, elevation=42.0, energy=180.0, color='#dfe9ff', size=9.0,
                role='fill')
    scene.light('AREA', azimuth=150.0, elevation=16.0, energy=120.0, color='#ffb066', size=6.0,
                role='rim')
    scene.set_camera(azimuth=-32.0, elevation=12.0, fov=33.0, margin=1.12, blur=2.5,
                     target=(-1.5, 2.0, 1.6))

    return _report(scene, made)
