"""A planet in space and a level you can play.

Two scenes that are more than a shape: a world with a horizon and a world with a path.
The planet is a globe with continents and polar ice, a glowing rim of air, a wide ring
of banded dust and a few moons riding on it. The level is a stone path that climbs
over a meadow to a goal gate, with checkpoint flags, coins, a portal and trees.

Both follow the two rules the rest of the engine expects: the parts touch but never
overlap, and the scene stands on the ground at z = 0.

    from spatial3d import kit as k
    from spatial3d import scenes_sky as sky

    s = k.Scene()
    sky.planet(s)
    scene = s
"""
from __future__ import annotations

import math

import numpy as np

from . import kit as k
from .details import _box, _material, _put, _shade
from .scene import linear_to_srgb
from .scenes import ground_height, surface_height, terrain, with_shelves

__all__ = ['planet', 'game_level']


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


def _smooth(x: float) -> float:
    """0 below 0, 1 above 1, smooth in between."""
    x = max(0.0, min(1.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def _tilt_point(x: float, y: float, z: float, degrees: float):
    """A point of a tilted plane, in world space."""
    a = math.radians(degrees)
    return x, y * math.cos(a) - z * math.sin(a), y * math.sin(a) + z * math.cos(a)


def _band(r_inner: float, r_outer: float, thickness: float, segments: int, name: str):
    """A flat ring band: a flat top, a flat bottom and straight walls.

    The band is the profile of a rectangle revolved around the Z axis, so it is a
    closed solid and the top is a real flat surface other parts can stand on.
    """
    half = 0.5 * thickness
    profile = [(r_inner, -half), (r_outer, -half), (r_outer, half), (r_inner, half),
               (r_inner, -half)]
    mesh = k.lathe(profile, pos=(0.0, 0.0, 0.0), anchor='origin', segments=segments,
                   cap=False, name=name)
    if mesh.signed_volume() < 0:
        mesh.flip()
    return mesh


def _dome(base_radius: float, height: float, segments: int, name: str):
    """A dome with a flat bottom: the top of a sphere, cut off flat underneath.

    A sphere only touches a table at one point, which reads as a ball balanced on a
    table. Cutting the bottom flat makes a shape that stands on a surface.
    """
    base_radius = max(float(base_radius), 1e-4)
    height = max(float(height), 1e-4)
    sphere = 0.5 * (height + base_radius * base_radius / height)
    centre = 0.5 * (base_radius * base_radius / height - height)
    beta = math.acos(max(-1.0, min(1.0, centre / sphere)))
    profile = [(0.0, height)]
    steps = 7
    for i in range(1, steps):
        angle = beta * i / steps
        profile.append((sphere * math.sin(angle), sphere * math.cos(angle) - centre))
    profile.append((base_radius, 0.0))
    return k.lathe(profile, pos=(0.0, 0.0, 0.0), anchor='origin', segments=segments,
                   cap=True, name=name)


def _lump(profile: list[tuple[float, float]], segments: int, name: str):
    """A lumpy stone with a flat bottom: a lathe of a wobbly profile."""
    return k.lathe(profile, pos=(0.0, 0.0, 0.0), anchor='origin', segments=segments,
                   cap=True, name=name)


def _shell(radius_at, eps: float, thickness: float, segments: int, rings: int, name: str):
    """A thin skin over a globe: the surface of the globe and a layer just above it.

    It is one closed solid with a hollow inside, so the globe sits in the cavity and
    the shell rests on the globe instead of hanging in the air.
    """
    verts: list[list[float]] = []
    inner: list[list[int]] = []
    outer: list[list[int]] = []
    for j in range(rings):
        phi = math.pi * (j + 0.5) / rings
        row_in: list[int] = []
        row_out: list[int] = []
        for i in range(segments):
            theta = 2.0 * math.pi * i / segments
            r = radius_at(phi, theta) + eps
            row_in.append(len(verts))
            verts.append([r * math.sin(phi) * math.cos(theta),
                          r * math.sin(phi) * math.sin(theta),
                          r * math.cos(phi)])
            r += thickness
            row_out.append(len(verts))
            verts.append([r * math.sin(phi) * math.cos(theta),
                          r * math.sin(phi) * math.sin(theta),
                          r * math.cos(phi)])
        inner.append(row_in)
        outer.append(row_out)

    quads: list[list[int]] = []
    for j in range(rings - 1):
        for i in range(segments):
            n = (i + 1) % segments
            quads.append([outer[j][i], outer[j][n], outer[j + 1][n], outer[j + 1][i]])
            quads.append([inner[j][i], inner[j + 1][i], inner[j + 1][n], inner[j][n]])
    # The rims at the two poles close the skin.
    for i in range(segments):
        n = (i + 1) % segments
        quads.append([inner[0][i], outer[0][i], outer[0][n], inner[0][n]])
        last = rings - 1
        quads.append([inner[last][i], inner[last][n], outer[last][n], outer[last][i]])
    faces: list[list[int]] = []
    for a, b, c, d in quads:
        faces.append([a, b, c])
        faces.append([a, c, d])
    mesh = k.Mesh(np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64), name)
    if mesh.signed_volume() < 0:
        mesh.flip()
    return mesh


# -- the planet ---------------------------------------------------------------------

def _continents(seed: int):
    """The continents of a world: soft lumps on a sphere.

    A blob is (polar angle, azimuth, width, height). The height is a fraction of the
    planet's radius, so the same seed always gives the same world at any size.
    """
    blobs = [
        (0.72, 0.30, 0.40, 0.105),
        (0.95, 1.90, 0.34, 0.085),
        (1.28, 3.10, 0.38, 0.095),
        (1.05, 4.35, 0.30, 0.070),
        (1.90, 5.55, 0.34, 0.080),
        (1.85, 0.95, 0.36, 0.090),
        (2.05, 2.40, 0.32, 0.075),
        (2.35, 3.85, 0.30, 0.065),
        (2.65, 5.05, 0.34, 0.070),
        (2.20, 0.30, 0.26, 0.050),
        (1.15, 2.55, 0.24, 0.045),
        (2.60, 1.70, 0.24, 0.045),
    ]
    turn = 0.21 * float(seed)
    return [(phi, theta + turn, width, height) for phi, theta, width, height in blobs]


def _surface(radius: float, blobs, phi_cut: float):
    """The radius of the globe in every direction: the sphere plus its continents."""
    def lumps(phi: float, theta: float) -> float:
        total = 0.0
        for phi0, theta0, width, height in blobs:
            d_phi = (phi - phi0) / width
            d_theta = ((theta - theta0 + math.pi) % (2.0 * math.pi) - math.pi) / width
            # A bump that ends where it starts: the continents have a coast, not a
            # tail that fades into the sea for ever.
            d = math.hypot(d_phi, d_theta)
            if d < 1.0:
                total += height * (1.0 - d * d) ** 2
        return total

    def radius_at(phi: float, theta: float) -> float:
        edge = min(phi - phi_cut, (math.pi - phi_cut) - phi)
        if edge <= 0.0:
            return radius
        # The equator is kept smooth: the ring of air rests exactly there.
        belt = _smooth((abs(phi - math.pi / 2.0) - 0.12) / 0.26)
        return radius * (1.0 + lumps(phi, theta) * _smooth(edge / 0.25) * belt)

    return radius_at


def _paint_globe(mesh, radius: float, radius_at, top: float) -> None:
    """Colour the globe: sea in the low ground, land on the continents, sand on the tops.

    A vertex colour is a multiplier on the material's own colour, so the sea is the
    land colour pushed towards blue and the tops are the land colour warmed up. The
    colours are per vertex, so the shore of a continent is a soft line and not a
    staircase of triangles.
    """
    points = mesh.v
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = np.maximum(np.sqrt(x * x + y * y + z * z), 1e-9)
    phi = np.arccos(np.clip(z / r, -1.0, 1.0))
    theta = np.arctan2(y, x)
    height = np.array([radius_at(p, t) / radius - 1.0 for p, t in zip(phi, theta)])
    # The sea is the flat ground between the continents; land is everything that
    # stands above the shore line.
    f = np.clip((height / max(float(top), 1e-6) - 0.06) / 0.35, 0.0, 1.0)
    f = f * f * (3.0 - 2.0 * f)
    sea = np.array([0.08, 0.24, 0.90])
    land = np.array([1.00, 1.00, 1.00])
    tops = np.array([1.00, 0.97, 0.70])
    mult = sea + (land - sea) * f[:, None]
    mult = mult + (tops - land) * np.clip((f - 0.62) / 0.38, 0.0, 1.0)[:, None]
    # The multipliers live in linear light, the face colours in sRGB.
    mesh.vertex_colors = np.clip(linear_to_srgb(np.clip(mult, 0.0, 1.0)), 0.0, 1.0)


def _globe(radius: float, segments: int, rings: int, blobs, phi_cut: float, name: str):
    """A sphere with soft continents and a flat shelf at each pole.

    The shelves are where the ice caps sit: a cap that rests on a flat shelf touches
    over its whole base instead of balancing on one point.
    """
    radius_at = _surface(radius, blobs, phi_cut)
    z_cut = radius * math.cos(phi_cut)

    def surface(phi: float, theta: float):
        r = radius_at(phi, theta)
        return r * math.sin(phi), r * math.cos(phi)

    verts: list[list[float]] = [[0.0, 0.0, z_cut]]
    for j in range(rings):
        phi = phi_cut + (math.pi - 2.0 * phi_cut) * j / (rings - 1)
        for i in range(segments):
            theta = 2.0 * math.pi * i / segments
            r, z = surface(phi, theta)
            verts.append([r * math.cos(theta), r * math.sin(theta), z])
    verts.append([0.0, 0.0, -z_cut])

    bottom = 1 + rings * segments
    faces: list[list[int]] = []
    for i in range(segments):
        faces.append([0, 1 + i, 1 + (i + 1) % segments])
        faces.append([bottom, 1 + (rings - 1) * segments + (i + 1) % segments,
                      1 + (rings - 1) * segments + i])
    for j in range(rings - 1):
        base, lower = 1 + j * segments, 1 + (j + 1) * segments
        for i in range(segments):
            a, b = base + i, base + (i + 1) % segments
            c, d = lower + (i + 1) % segments, lower + i
            faces.append([a, d, c])
            faces.append([a, c, b])
    mesh = k.Mesh(np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64), name)
    if mesh.signed_volume() < 0:
        mesh.flip()
    return mesh, radius_at


def _ice_cap(radius: float, phi_cut: float, segments: int, name: str, south: bool = False):
    """A dome of ice that sits on the globe's polar shelf."""
    steps = 9
    profile: list[tuple[float, float]] = []
    for i in range(steps):
        phi = phi_cut * i / (steps - 1)
        profile.append((radius * math.sin(phi), radius * math.cos(phi)))
    if south:
        profile = [(r, -z) for r, z in reversed(profile)]
    return k.lathe(profile, pos=(0.0, 0.0, 0.0), anchor='origin', segments=segments,
                   cap=True, name=name)


def planet(scene, *, rock=None, dust=None, ice=None, glow=None, metal=None, radius=3.0, seed=0):
    """A planet in space: a globe with continents and polar ice, a glowing rim of air,
    a wide ring of banded dust, and moons and pieces of rock riding on the ring.

    The globe is one solid with a flat shelf at each pole; the ice caps are separate
    domes that rest on those shelves. The ring is a stack of flat bands tilted over the
    globe and it reaches the ground at its lowest point, so the whole picture stands on
    z = 0 and nothing hangs in the air.

    ``radius`` is the radius of the globe; the ring, the moons and the rock are all
    measured from it.
    """
    rock = _material(scene, rock, 'planet_rock', 'stone', '#63a05f')
    dust = _material(scene, dust, 'planet_dust', 'ground', '#c9a469')
    ice = _material(scene, ice, 'planet_ice', 'stone', '#e8f1f7')
    if glow is None:
        # The air around a world: glass that lets the world show through, with a
        # little light of its own so the limb of the planet glows.
        glow = scene.material('planet_air', 'glass', '#d6eeff', transmission=1.0,
                               roughness=0.02, emission=0.10)
    else:
        glow = _material(scene, glow, 'planet_air', 'glass', '#8fd0ff')
    metal = _material(scene, metal, 'planet_metal', 'metal', '#9aa6b4')

    R = max(float(radius), 0.6)
    # The ring leans away from the viewer, so it reads as the narrow ellipse that
    # makes a ringed planet look like a ringed planet.
    tilt = -32.0
    made = 0

    # -- the globe, its continents and its ice ------------------------------------
    phi_cut = 0.42
    blobs = _continents(seed)
    globe, radius_at = _globe(R, 72, 34, blobs, phi_cut, 'planet_body')
    _paint_globe(globe, R, radius_at, max(height for _, _, _, height in blobs))
    _put(scene, globe, rock, rock.get('color'))
    made += 1

    cap_north = _ice_cap(R, phi_cut, 72, 'planet_cap_north')
    _put(scene, cap_north, ice, ice.get('color'))
    made += 1

    cap_south = _ice_cap(R, phi_cut, 72, 'planet_cap_south', south=True)
    _put(scene, cap_south, ice, _shade(ice.get('color'), 1))
    made += 1

    # -- the air around the planet ---------------------------------------------------
    # A thin skin that follows the globe: it wraps the whole world and the planet
    # shows through it. The skin is what stands on the ground, so the globe rests
    # inside it and never hangs in the air.
    air = _shell(radius_at, 0.0025 * R, 0.022 * R, 72, 34, 'planet_atmosphere')
    low, _high = air.bbox()
    lift = -float(low[2])
    k.move(air, 0.0, 0.0, lift)
    _put(scene, air, glow, glow.get('color'))
    made += 1

    # The globe and its ice sit in the middle of that skin.
    k.move(globe, 0.0, 0.0, lift)
    k.move(cap_north, 0.0, 0.0, lift)
    k.move(cap_south, 0.0, 0.0, lift)

    # -- the ring ------------------------------------------------------------------
    half = 0.013 * R
    inner = 1.26 * R
    # The ring reaches the ground at its lowest point, so its size follows from the
    # tilt: the further it leans, the closer to the globe it can stay.
    lean = abs(math.sin(math.radians(tilt)))
    outer = (lift - half * abs(math.cos(math.radians(tilt)))) / lean
    gap = 0.002 * R
    count = 8
    step = (outer - inner) / count
    for i in range(count):
        r0 = inner + i * step + 0.5 * gap
        r1 = inner + (i + 1) * step - 0.5 * gap
        band = _band(r0, r1, 2.0 * half, 72, f'planet_ring_band_{i}')
        k.rotate(band, 'x', tilt, pivot=(0.0, 0.0, 0.0))
        k.move(band, 0.0, 0.0, lift)
        # The ring is banded: pale dust alternating with brighter ice, the way a
        # ring of ice and stone reads from a distance.
        material = ice if i % 2 else dust
        _put(scene, band, material, _shade(material.get('color'), i))
        made += 1

    # -- moons and rock riding on the ring ------------------------------------------
    span = outer - inner
    clearance = 0.0015 * R

    def ride(mesh, on_ring: float, angle: float):
        """Stand a part on the ring: it keeps the ring's tilt and rests on the band."""
        k.rotate(mesh, 'x', tilt, pivot=(0.0, 0.0, 0.0))
        a = math.radians(angle)
        x, y, z = _tilt_point(on_ring * math.cos(a), on_ring * math.sin(a),
                               half + clearance, tilt)
        k.move(mesh, x, y, z + lift)
        return mesh

    def apart(r1: float, a1: float, r2: float, a2: float) -> float:
        """The distance between two places on the ring."""
        return math.hypot(r1 - r2, 2.0 * math.sqrt(r1 * r2) * math.sin(math.radians(a1 - a2) / 2.0))

    taken: list[tuple[float, float, float]] = []

    def claim(t: float, angle: float, footprint: float):
        """A place on the ring for a rider, clear of everything already standing there."""
        room = (footprint + 0.02 * R) / span
        t = min(max(t, room), 1.0 - room)
        on_ring = inner + t * span
        a = angle
        for _ in range(64):
            if all(apart(on_ring, a, r2, a2) > footprint + f2 + 0.01 * R for r2, a2, f2 in taken):
                break
            a += 137.5
        taken.append((on_ring, a, footprint))
        return on_ring, a

    moons = [(0.26 * R, 0.36, 34.0), (0.20 * R, 0.60, 214.0), (0.16 * R, 0.78, 128.0)]
    for i, (size, t, angle) in enumerate(moons):
        footprint = 0.62 * size
        on_ring, a = claim(t, angle, footprint)
        moon = _dome(footprint, size, 28, f'moon_{i}')
        ride(moon, on_ring, a)
        _put(scene, moon, metal, _shade(metal.get('color'), i))
        made += 1

    rocks = [(0.075, 0.18, 12.0), (0.055, 0.24, 205.0), (0.062, 0.29, 66.0),
             (0.048, 0.35, 190.0), (0.066, 0.41, 152.0), (0.052, 0.47, 300.0),
             (0.044, 0.53, 100.0), (0.058, 0.60, 250.0), (0.050, 0.66, 340.0),
             (0.042, 0.71, 42.0), (0.047, 0.76, 215.0), (0.055, 0.81, 305.0),
             (0.040, 0.86, 95.0)]
    for i, (size, t, angle) in enumerate(rocks):
        size = size * R
        height = size * (1.1 + 0.35 * ((i % 3) - 1))
        profile = [(0.0, 0.0), (size * 0.92, 0.0), (size * 1.0, height * 0.34),
                   (size * 0.72, height * 0.72), (size * 0.34, height * 0.96), (0.0, height)]
        stone = _lump(profile, 9, f'ring_rock_{i}')
        on_ring, a = claim(t, angle, size)
        ride(stone, on_ring, a)
        _put(scene, stone, rock, _shade(rock.get('color'), i))
        made += 1

    return _report(scene, made)


# -- the level ----------------------------------------------------------------------

def _flag(scene, x, y, z, wood, cloth, name, width=0.72, height=0.46, thickness=0.03,
          pole_h=1.9):
    """A checkpoint: a pole with a pennant on it."""
    # The pole is a square post, so the pennant can lie flat against its face.
    pole_r = 0.06
    pole = _box(scene, (2 * pole_r, 2 * pole_r, pole_h), (x, y, z), wood,
                f'{name}_pole', wood.get('color'), 0.015)
    polygon = [(0.0, 0.0), (width, height * 0.42), (0.0, height)]
    pennant = k.prism(polygon, thickness, pos=(0.0, 0.0, 0.0), anchor='bottom',
                      name=f'{name}_pennant')
    k.rotate(pennant, 'x', 90, pivot=(0.0, 0.0, 0.0))
    # k.prism centres its polygon, so the pennant is shifted back to the post.
    k.move(pennant, x + width * 0.5, y + pole_r + thickness, z + pole_h - height - 0.1)
    _put(scene, pennant, cloth, cloth.get('color'))
    return 2


def _coin(scene, x, y, z, gold, name, radius=0.22):
    """A gold coin lying flat on a surface."""
    mesh = k.cylinder(radius, 0.05, pos=(x, y, z), segments=20, name=name)
    return _put(scene, mesh, gold, gold.get('color'))


def _fir(radius: float, height: float, name: str, segments: int = 10):
    """A fir tree: one lathe of a stepped cone, so the tiers are part of the tree."""
    profile = [(0.0, 0.0), (radius, 0.0),
               (radius * 0.30, height * 0.42),
               (radius * 0.62, height * 0.42),
               (radius * 0.20, height * 0.76),
               (radius * 0.38, height * 0.76),
               (0.0, height)]
    return k.lathe(profile, pos=(0.0, 0.0, 0.0), anchor='origin', segments=segments,
                   cap=True, name=name)


def game_level(scene, *, grass=None, stone=None, wood=None, gold=None, glow=None,
               size=(30.0, 30.0), seed=0):
    """A level you can play: stone platforms climbing over a meadow to a goal gate.

    The path reads from left to right: a low start, four stone platforms on their
    pillars, ramps of rock between them, checkpoint flags, coins on every platform,
    a glowing portal on the hill and a gate on the top. Trees, rocks and fences fill
    the meadow around it.

    Everything stands on the ground: the platforms rest on pillars that reach the
    meadow, and the ramps are wedges with a flat bottom on the ground.
    """
    grass = _material(scene, grass, 'level_grass', 'grass', '#6d9b52')
    stone = _material(scene, stone, 'level_stone', 'stone', '#9a958c')
    wood = _material(scene, wood, 'level_wood', 'wood', '#8a5c36')
    gold = _material(scene, gold, 'level_gold', 'gold', '#f2c14e')
    if glow is None:
        # The glowing parts of a level: the portal, the banner and the flags. A
        # little light of their own, not a lamp that blows out to white.
        glow = scene.material('level_glow', 'emission', '#7fe3ff', emission=1.5)
    else:
        glow = _material(scene, glow, 'level_glow', 'emission', '#7fe3ff')

    sx, sy = float(size[0]), float(size[1])
    made = 0

    # -- the land ------------------------------------------------------------------
    def land(x, y):
        """A meadow that stays flat and climbs into a hill at the far end."""
        t = max(0.0, min(1.0, (x - 0.22 * sx) / (0.30 * sx)))
        hill = 3.4 * (t ** 1.7)
        roll = 0.06 * math.sin(x * 0.42 + seed * 0.31) * math.cos(y * 0.37 + seed * 0.17)
        return 0.34 + hill + roll

    # The platforms and the things that stand on them get a flat shelf, so nothing
    # cuts into a slope.
    steps = [(-0.40, 0.95), (-0.24, 1.50), (-0.08, 2.05), (0.08, 2.60)]
    ramps = []
    for i in range(len(steps) - 1):
        x = steps[i][0] * sx
        nx = steps[i + 1][0] * sx
        ramps.append((0.5 * (x + nx), abs(nx - x) * 0.42, steps[i + 1][1]))
    shelves = [(x * sx, 0.0, 4.0) for x, _top in steps]
    shelves.append((0.38 * sx, 0.0, 6.0))       # the goal plateau
    shelves.append((0.28 * sx, 0.0, 3.0))       # the portal shelf
    shelves.extend((mid, 0.0, 3.0) for mid, _length, _top in ramps)
    height = with_shelves(ground_height(land, size, falloff=0.28), shelves)
    ground = terrain(scene, size=size, height=height, resolution=72, material=grass,
                     name='level_ground', bottom=0.0, clearance=0.2)
    made += 1

    def stand(x, y):
        """The height of the ground at a point, a hair above it."""
        z = surface_height(ground, x, y)
        return (z if z is not None else 0.0) + 0.015

    # -- the path: platform, pillar, ramp ------------------------------------------
    tops = []
    for i, (fx, top) in enumerate(steps):
        x = fx * sx
        base = stand(x, 0.0)
        pillar_h = max(top - 0.28 - base, 0.12)
        _box(scene, (0.9, 0.9, pillar_h), (x, 0.0, base), stone, f'platform_{i}_pillar',
             _shade(stone.get('color'), i), 0.03)
        made += 1
        slab_z = base + pillar_h
        _box(scene, (2.2, 2.2, 0.28), (x, 0.0, slab_z), stone, f'platform_{i}_slab',
             _shade(stone.get('color'), i + 1), 0.05)
        made += 1
        tops.append((x, slab_z + 0.28))

        # The ramp to the next platform: a wedge of rock with a flat bottom.
        if i + 1 < len(steps):
            mid, length, ntop = ramps[i]
            foot = stand(mid, 0.0)
            ramp_h = max(ntop - 0.28 - foot - 0.05, 0.2)
            polygon = [(0.0, 0.0), (length, 0.0), (length, ramp_h)]
            wedge = k.prism(polygon, 1.6, pos=(0.0, 0.0, 0.0), anchor='bottom',
                            name=f'ramp_{i}')
            k.rotate(wedge, 'x', 90, pivot=(0.0, 0.0, 0.0))
            # k.prism centres its polygon, so the wedge is lifted by half its height.
            k.move(wedge, mid, 0.8, foot + ramp_h * 0.5)
            _put(scene, wedge, stone, _shade(stone.get('color'), i + 2))
            made += 1

    # -- the goal: a plateau, a gate and a banner -----------------------------------
    goal_x = 0.38 * sx
    goal_ground = stand(goal_x, 0.0)
    for sign, label in ((-1, 'left'), (1, 'right')):
        _box(scene, (0.34, 0.34, 3.1), (goal_x + sign * 1.5, 0.0, goal_ground), wood,
             f'goal_post_{label}', wood.get('color'), 0.04)
        made += 1
    _box(scene, (3.7, 0.36, 0.36), (goal_x, 0.0, goal_ground + 3.1), wood, 'goal_beam',
         wood.get('color'), 0.04)
    made += 1
    _box(scene, (2.6, 0.08, 0.8), (goal_x, -0.14, goal_ground + 2.2), glow, 'goal_banner',
         glow.get('color'), 0.02)
    made += 1

    # -- the portal on the hill ------------------------------------------------------
    portal_x = 0.28 * sx
    portal_ground = stand(portal_x, 0.0)
    portal_r = 1.15
    ring = _band(portal_r - 0.17, portal_r + 0.17, 0.2, 48, 'portal_ring')
    k.rotate(ring, 'x', 90, pivot=(0.0, 0.0, 0.0))
    k.move(ring, portal_x, 0.0, portal_ground + portal_r + 0.17)
    _put(scene, ring, glow, glow.get('color'))
    made += 1
    membrane = k.cylinder(portal_r - 0.19, 0.05, pos=(0.0, 0.0, 0.0), anchor='center',
                          segments=40, name='portal_disc')
    k.rotate(membrane, 'x', 90, pivot=(0.0, 0.0, 0.0))
    k.move(membrane, portal_x, 0.0, portal_ground + portal_r + 0.17)
    _put(scene, membrane, glow, _shade(glow.get('color'), 1))
    made += 1

    # -- checkpoint flags and coins --------------------------------------------------
    for i, (x, top) in enumerate(tops):
        flag_x = x - 1.55
        made += _flag(scene, flag_x, 0.95, stand(flag_x, 0.95), wood, glow,
                      f'checkpoint_flag_{i}')
        for j in range(3):
            coin_x = x - 0.55 + j * 0.55
            made += 1
            _coin(scene, coin_x, -0.45 + 0.22 * (j % 2), top + 0.012, gold, f'coin_{i * 3 + j}')
    for j in range(4):
        made += 1
        _coin(scene, goal_x - 1.2 + j * 0.8, -0.9, goal_ground + 0.012, gold, f'coin_goal_{j}')

    # -- trees, rocks and fences around the path --------------------------------------
    foliage = _material(scene, None, 'level_foliage', 'foliage', '#3f6b3a')
    tree_spots = [(-0.46, 0.30), (-0.44, -0.34), (-0.31, 0.38), (-0.27, -0.42),
                  (-0.14, 0.30), (-0.10, -0.36), (0.01, 0.40), (0.07, -0.28),
                  (0.13, 0.34), (-0.38, -0.20), (-0.23, 0.21), (0.03, -0.44)]
    # The trees keep their distance from each other, so no two crowns can ever grow
    # into one another, whatever the seed says about their heights.
    trees: list[tuple[float, float, float]] = []
    clear = max(0.24 * sy, 5.0)
    for i, (fx, fy) in enumerate(tree_spots):
        tall = 2.1 + 0.5 * ((seed + i) % 3)
        trunk_h = tall * 0.36
        crown = _fir(tall * 0.34, tall - trunk_h, f'tree_{i}_crown')
        crown_r = tall * 0.34
        x, y = fx * sx, fy * sy
        spot = None
        for _ in range(48):
            clash = None
            for px, py, pc in trees:
                gap = crown_r + pc + 0.25
                d = math.hypot(x - px, y - py)
                if d < gap:
                    clash = (px, py, gap - d)
                    break
            if clash is None:
                spot = (x, y)
                break
            px, py, push = clash
            d = math.hypot(x - px, y - py)
            ux = (x - px) / d if d > 1e-6 else math.cos(i * 2.4)
            uy = (y - py) / d if d > 1e-6 else math.sin(i * 2.4)
            x = min(max(x + ux * push, -0.46 * sx), 0.46 * sx)
            y = min(max(y + uy * push, clear if y >= 0.0 else -clear), 0.46 * sy)
        if spot is None:
            continue
        x, y = spot
        trees.append((x, y, crown_r))
        z = stand(x, y)
        trunk_r = tall * 0.035
        trunk = k.cylinder(trunk_r, trunk_h, pos=(x, y, z), segments=8,
                           name=f'tree_{i}_trunk')
        _put(scene, trunk, wood, _shade(wood.get('color'), i))
        k.move(crown, x, y, z + trunk_h)
        _put(scene, crown, foliage, _shade(foliage.get('color'), i))
        made += 2

    # A fence along the start of the path: posts with a rail resting on their tops.
    posts = []
    for i in range(5):
        fx = -0.46 + i * 0.035
        x, y = fx * sx, -0.16 * sy
        posts.append((x, y, stand(x, y)))
    post_top = max(z for _x, _y, z in posts) + 0.95
    for i, (x, y, z) in enumerate(posts):
        _box(scene, (0.16, 0.16, post_top - z), (x, y, z), wood, f'fence_post_{i}',
             wood.get('color'), 0.02)
        made += 1
        if i:
            px, py, pz = posts[i - 1]
            _box(scene, (abs(x - px) + 0.16, 0.09, 0.12), ((x + px) * 0.5, (y + py) * 0.5,
                                                             post_top), wood,
                 f'fence_rail_{i}', wood.get('color'), 0.02)
            made += 1

    # A few boulders by the path.
    for i, (fx, fy) in enumerate(((-0.34, -0.12), (-0.10, 0.14), (0.06, -0.13), (0.16, 0.12))):
        x, y = fx * sx, fy * sy
        z = stand(x, y)
        profile = [(0.0, 0.0), (0.34, 0.0), (0.42, 0.16), (0.26, 0.34), (0.0, 0.40)]
        stone_blob = _lump(profile, 9, f'rock_{i}')
        k.move(stone_blob, x, y, z)
        _put(scene, stone_blob, stone, _shade(stone.get('color'), i))
        made += 1

    return _report(scene, made)
