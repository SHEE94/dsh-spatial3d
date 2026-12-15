"""Details that make a model worth looking at.

A model can be correct and still be dull. A cabin is a box with a roof on top: nothing is
wrong with it, and it does not catch the eye. What catches the eye is the small stuff -
the course of the logs, the tiles on the roof, the light behind the glass, the lantern by
the door, the path that leads to it.

These builders make that small stuff. A script can start from one of them and change the
parts it cares about, instead of drawing every board from nothing. Every builder here
keeps the two rules the rest of the engine expects: the parts touch but never overlap,
and the model stands on the ground at z = 0.

    from spatial3d import kit as k
    from spatial3d import details as d

    s = k.Scene()
    wood = s.material('wood', 'wood', '#8a5c36')
    d.cabin(s, wood=wood)
    scene = s
"""
from __future__ import annotations

import math

import numpy as np

from . import kit as k


# -- small helpers -----------------------------------------------------------------

def _material(scene, given, name: str, kind: str, color) -> dict:
    """The material to use: the one the caller passed, or a new one with a default."""
    if given is not None:
        return given
    return scene.material(name, kind, color)


def _tint(color, factor: float):
    """The same colour, a little lighter or darker, so a material is not one flat tone."""
    if color is None:
        return None
    return tuple(float(np.clip(c * factor, 0.0, 1.0)) for c in np.asarray(k.rgb(color), dtype=np.float64))


# Only a few shades per material: every shade would become another material in the file.
SHADES = (0.93, 1.0, 1.07)


def _shade(color, index: int = 0):
    """The colour of a part, a little different from its neighbours."""
    return _tint(color, SHADES[index % len(SHADES)])


def _put(scene, mesh, material, color=None):
    """Add a mesh to the scene, give it its material and its colour."""
    scene.add(mesh)
    if material is not None:
        k.finish(mesh, material)
    if color is not None:
        mesh.color = k.rgb(color)
    return mesh


def _box(scene, size, pos, material, name, color=None, bevel=0.02):
    """A chamfered box; the chamfer is what lets an edge catch the light."""
    bevel = min(float(bevel), 0.4 * min(float(s) for s in size))
    mesh = k.bevel_box(size, bevel, pos=pos, name=name) if bevel > 0 else k.box(size, pos=pos, name=name)
    return _put(scene, mesh, material, color)


def _slab(scene, width, length, thickness, angle, pos, material, name, color=None, bevel=0.01):
    """A flat slab lying on a slope; ``angle`` is the slope in degrees, positive means it
    rises towards +y."""
    mesh = k.bevel_box((width, length, thickness), bevel, anchor='center', name=name)
    k.rotate(mesh, 'x', angle, pivot=(0, 0, 0))
    k.move(mesh, pos[0], pos[1], pos[2])
    return _put(scene, mesh, material, color)


def _prism_yz(scene, polygon, thickness, pos, material, name, color=None):
    """A prism from a polygon in the Y-Z plane, extruded along X by ``thickness``."""
    # k.prism extrudes an XY polygon along Z and centres it on its own middle; a quarter
    # turn about Y puts the polygon in the Y-Z plane and the extrusion along X. The offsets
    # put the polygon back where it was asked for.
    px = [-z for y, z in polygon]
    py = [y for y, z in polygon]
    mid_px = 0.5 * (min(px) + max(px))
    mid_py = 0.5 * (min(py) + max(py))
    mesh = k.prism(list(zip(px, py)), thickness, anchor='bottom', name=name)
    k.rotate(mesh, 'y', 90, pivot=(0, 0, 0))
    k.move(mesh, pos[0], mid_py, -mid_px)
    return _put(scene, mesh, material, color)


# -- the pieces a cabin is made of --------------------------------------------------

def log_walls(scene, width=3.4, depth=2.8, wall_h=2.1, log_t=0.28, courses=None,
              wood=None, dark=None, base_z=0.0):
    """The walls of a log cabin: courses of hewn timber, four logs to a course.

    The front and back logs run the length of the cabin, the side logs run between them
    and butt against their ends. Every course is therefore a closed ring, the wall has no
    gaps, and no two logs ever overlap.
    """
    wood = _material(scene, wood, 'log_wood', 'wood', '#8a5c36')
    dark = _material(scene, dark, 'log_dark', 'wood', '#4a3a2c')
    count = courses if courses else max(4, int(round(wall_h / 0.21)))
    course_h = wall_h / count
    half_w, half_d = width / 2, depth / 2
    made = []
    z = base_z
    for i in range(count):
        material = wood if i % 2 == 0 else dark
        shade = 0.94 + 0.04 * (i % 3)
        for sign, label in ((-1, 'front'), (1, 'back')):
            mesh = k.bevel_box((width + 0.16, log_t, course_h), 0.02,
                               pos=(0, sign * (half_d - log_t / 2), z), name=f'log_{label}_{i:02d}')
            made.append(_put(scene, mesh, material, _shade(material.get('color'), i)))
        for sign, label in ((-1, 'left'), (1, 'right')):
            mesh = k.bevel_box((log_t, depth - 2 * log_t, course_h), 0.02,
                               pos=(sign * (half_w - log_t / 2), 0, z), name=f'log_{label}_{i:02d}')
            made.append(_put(scene, mesh, material, _shade(material.get('color'), i)))
        z += course_h
    return {'objects': len(made), 'height': wall_h, 'course_h': course_h}


def stone_plinth(scene, width=3.4, depth=2.8, height=0.3, stone=None, base_z=0.0):
    """A base of rough stones the walls stand on: the joints between the blocks do the work."""
    stone = _material(scene, stone, 'stone', 'stone', '#8d8a83')
    half_w, half_d = width / 2 + 0.14, depth / 2 + 0.14
    row_depth = 0.34
    made = []
    # The ring of blocks: the front and back rows run the full width, the side rows fill
    # the gap between them, so no block ever overlaps another. The widths vary, but the
    # blocks still touch, so the base has joints and no gaps.
    weights = (1.25, 0.8, 1.05, 0.95, 1.3, 0.75, 0.9)
    front_n = len(weights)
    span = 2 * half_w
    total = sum(weights)
    for sign, label in ((-1, 'front'), (1, 'back')):
        x = -half_w
        for i, weight in enumerate(weights):
            block = span * weight / total
            mesh = k.bevel_box((block, row_depth, height), 0.02,
                               pos=(x + block / 2, sign * (half_d - row_depth / 2), base_z),
                               name=f'plinth_{label}_{i}')
            made.append(_put(scene, mesh, stone, _shade(stone.get('color'), i)))
            x += block
    side_len = 2 * (half_d - row_depth)
    side_weights = (1.1, 0.9, 1.2, 0.8)
    side_total = sum(side_weights)
    for sign, label in ((-1, 'left'), (1, 'right')):
        y = -side_len / 2
        for i, weight in enumerate(side_weights):
            block = side_len * weight / side_total
            mesh = k.bevel_box((row_depth, block, height), 0.02,
                               pos=(sign * (half_w - row_depth / 2), y + block / 2, base_z),
                               name=f'plinth_{label}_{i}')
            made.append(_put(scene, mesh, stone, _shade(stone.get('color'), i)))
            y += block
    return {'objects': len(made), 'height': height}


def shingle_roof(scene, width=3.4, depth=2.8, wall_h=2.1, pitch=38.0, overhang=0.34, front_overhang=0.0,
                 gable_over=0.3, dark=None, base_z=0.0):
    """A pitched roof with a course of shingles on it and a ridge over the top.

    The underside of the roof is one plane that starts at the top of the walls, so the
    roof and the wall meet exactly. The shingles lie on that plane one course on top of
    the next, each one overhanging the course below it.
    """
    dark = _material(scene, dark, 'roof_shingle', 'wood', '#4a3a2c')
    angle = math.radians(pitch)
    tan_p, cos_p, sin_p = math.tan(angle), math.cos(angle), math.sin(angle)
    half_d = depth / 2
    wall_top = base_z + wall_h
    ridge_z = wall_top + half_d * tan_p
    roof_w = width + 2 * gable_over
    deck_t, course_t = 0.12, 0.045
    course_len, overlap = 0.36, 0.11
    step = course_len - overlap
    made = []
    for side, label in ((-1, 'front'), (1, 'back')):
        over = front_overhang if side < 0 else overhang
        eave_y = side * (half_d + over)
        eave_z = wall_top - over * tan_p
        length = abs(eave_y) / cos_p
        up = (-side * cos_p, sin_p)        # up the slope, in (y, z)
        normal = (side * sin_p, cos_p)      # out of the roof, in (y, z)
        tilt = -side * pitch                # the slab's own tilt
        mid = (eave_y / 2, (eave_z + ridge_z) / 2)
        centre = (mid[0] + deck_t / 2 * normal[0], mid[1] + deck_t / 2 * normal[1])
        made.append(_slab(scene, roof_w, length, deck_t, tilt, (0, centre[0], centre[1]), dark,
                          f'roof_deck_{label}', _shade(dark.get('color'), 0)))
        count = max(2, int((length - course_len) / step) + 1)
        for i in range(count):
            u0 = length - course_len - (count - 1 - i) * step
            offset = deck_t + i * course_t
            cy = eave_y + (u0 + course_len / 2) * up[0] + (offset + course_t / 2) * normal[0]
            cz = eave_z + (u0 + course_len / 2) * up[1] + (offset + course_t / 2) * normal[1]
            made.append(_slab(scene, roof_w - 0.01, course_len, course_t, tilt, (0, cy, cz), dark,
                              f'roof_shingle_{label}_{i:02d}', _shade(dark.get('color'), i)))
        # The board along the gable edge, following the slope.
        board = k.bevel_box((0.05, length * 0.99, 0.2), 0.012, anchor='center', name=f'roof_barge_{label}')
        k.rotate(board, 'x', tilt, pivot=(0, 0, 0))
        k.move(board, side * (roof_w / 2 + 0.025),
               centre[0] + (deck_t / 2 - 0.1) * normal[0], centre[1] + (deck_t / 2 - 0.1) * normal[1])
        made.append(_put(scene, board, dark, _shade(dark.get('color'), 1)))
    # The ridge: a beam along the top of both slopes.
    ridge = k.bevel_box((roof_w, 0.18, 0.14), 0.03, anchor='center', name='roof_ridge')
    k.move(ridge, 0, 0.0, ridge_z + 0.14)
    made.append(_put(scene, ridge, dark, _shade(dark.get('color'), 2)))
    return {'objects': len(made), 'ridge_z': ridge_z}


def gable_walls(scene, width=3.4, depth=2.8, wall_h=2.1, log_t=0.28, pitch=38.0, dark=None, base_z=0.0):
    """The two triangular walls that close the roof: boards cut to the slope of the roof."""
    dark = _material(scene, dark, 'gable_board', 'wood', '#5c4632')
    tan_p = math.tan(math.radians(pitch))
    half_w, half_d = width / 2, depth / 2
    wall_top = base_z + wall_h
    ridge_z = wall_top + half_d * tan_p
    yo = half_d - log_t
    side_z = wall_top + log_t * tan_p
    polygon = [(-yo, wall_top), (yo, wall_top), (yo, side_z), (0.0, ridge_z), (-yo, side_z)]
    made = []
    for sign, label in ((-1, 'left'), (1, 'right')):
        x0 = sign * (half_w - log_t) if sign > 0 else -half_w
        made.append(_prism_yz(scene, polygon, log_t, (x0, 0, 0), dark, f'gable_{label}',
                               _shade(dark.get('color'), 1)))
    return {'objects': len(made)}


def top_plates(scene, width=3.4, depth=2.8, wall_h=2.1, log_t=0.28, pitch=38.0, dark=None, base_z=0.0):
    """The triangular plate between the top of the wall and the underside of the roof."""
    dark = _material(scene, dark, 'top_plate', 'wood', '#4a3a2c')
    tan_p = math.tan(math.radians(pitch))
    half_w, half_d = width / 2, depth / 2
    wall_top = base_z + wall_h
    made = []
    for sign, label in ((-1, 'front'), (1, 'back')):
        y0 = sign * (half_d - log_t)
        y1 = sign * half_d
        polygon = [(y0, wall_top), (y1, wall_top), (y0, wall_top + log_t * tan_p)]
        made.append(_prism_yz(scene, polygon, width - 2 * log_t, (-(width - 2 * log_t) / 2, 0, 0), dark,
                               f'top_plate_{label}', _shade(dark.get('color'), 0)))
    return {'objects': len(made)}


def window(scene, pos, width=0.9, height=1.0, wall=None, glow=None, name='window', facing='front'):
    """A window with a frame, a sill, cross bars and a pane that glows."""
    wall = _material(scene, wall, 'window_frame', 'wood', '#3f3128')
    glow = _material(scene, glow, 'window_glow', 'emission', '#ffbf63')
    made = []
    t = 0.09
    x, y, z = pos
    # The frame stands around the opening; the pane fills the opening behind it and the
    # bars sit in front of the pane, so nothing overlaps anything.
    if facing == 'front':
        def place(size, dx, dz, mat, col, label):
            return _box(scene, size, (x + dx, y - 0.045, z + dz), mat, f'{name}_{label}', col, 0.012)
        made.append(place((width + 2 * t, t, t), 0, height / 2, wall, _shade(wall.get('color'), 0), 'sill'))
        made.append(place((width + 2 * t, t, t), 0, -height / 2 - t, wall, _shade(wall.get('color'), 0), 'head'))
        made.append(place((t, t, height + 2 * t), -width / 2 - t / 2, -height / 2 - t, wall,
                          _shade(wall.get('color'), 0), 'jamb_left'))
        made.append(place((t, t, height + 2 * t), width / 2 + t / 2, -height / 2 - t, wall,
                          _shade(wall.get('color'), 0), 'jamb_right'))
        made.append(place((width, 0.02, height), 0, -height / 2, glow, glow.get('color'), 'pane'))
        made.append(place((0.035, 0.035, height), 0, -height / 2, wall, _shade(wall.get('color'), 1), 'mullion_v'))
        made.append(place((width, 0.035, 0.035), 0, -height / 2, wall, _shade(wall.get('color'), 1), 'mullion_h'))
    else:
        def place(size, dy, dz, mat, col, label):
            return _box(scene, size, (x + 0.045, y + dy, z + dz), mat, f'{name}_{label}', col, 0.012)
        made.append(place((t, width + 2 * t, t), 0, height / 2, wall, _shade(wall.get('color'), 0), 'sill'))
        made.append(place((t, width + 2 * t, t), 0, -height / 2 - t, wall, _shade(wall.get('color'), 0), 'head'))
        made.append(place((t, t, height + 2 * t), -width / 2 - t / 2, -height / 2 - t, wall,
                          _shade(wall.get('color'), 0), 'jamb_left'))
        made.append(place((t, t, height + 2 * t), width / 2 + t / 2, -height / 2 - t, wall,
                          _shade(wall.get('color'), 0), 'jamb_right'))
        made.append(place((0.02, width, height), 0, -height / 2, glow, glow.get('color'), 'pane'))
        made.append(place((0.035, 0.035, height), 0, -height / 2, wall, _shade(wall.get('color'), 1), 'mullion_v'))
        made.append(place((0.035, width, 0.035), 0, -height / 2, wall, _shade(wall.get('color'), 1), 'mullion_h'))
    return {'objects': len(made)}


def round_window(scene, pos, radius=0.42, wall=None, glow=None, name='gable_window', facing='front'):
    """A round window in the gable: a ring, a cross and a pane that glows."""
    wall = _material(scene, wall, 'window_frame', 'wood', '#3f3128')
    glow = _material(scene, glow, 'window_glow', 'emission', '#ffbf63')
    x, y, z = pos
    made = []
    axis = 'x' if facing == 'front' else 'y'
    ring = k.torus(radius, 0.055, pos=(x, y, z), anchor='center', segments=28, name=f'{name}_ring')
    k.rotate(ring, axis, 90)
    made.append(_put(scene, ring, wall, _shade(wall.get('color'), 0)))
    pane = k.cylinder(radius - 0.06, 0.03, pos=(x, y, z), anchor='center', segments=28, name=f'{name}_pane')
    k.rotate(pane, axis, 90)
    made.append(_put(scene, pane, glow, glow.get('color')))
    for angle, label in ((0.0, 'h'), (90.0, 'v')):
        bar = k.box((radius * 2 - 0.11, 0.03, 0.035), pos=(x, y, z), anchor='center',
                    name=f'{name}_bar_{label}')
        k.rotate(bar, axis, 90)
        made.append(_put(scene, bar, wall, _shade(wall.get('color'), 1)))
    return {'objects': len(made)}


def door(scene, pos, width=0.86, height=1.44, wood=None, dark=None, metal=None, name='door'):
    """A door with a frame, raised panels, a handle and two hinge straps."""
    wood = _material(scene, wood, 'door_wood', 'wood', '#6b4529')
    dark = _material(scene, dark, 'door_frame', 'wood', '#3f3128')
    metal = _material(scene, metal, 'iron', 'metal', '#3a3d42')
    x, y, z = pos
    made = []
    t = 0.1
    made.append(_box(scene, (width, 0.06, height), (x, y - 0.03, z), wood,
                     f'{name}_panel', _shade(wood.get('color'), 0), 0.015))
    for i in range(2):
        made.append(_box(scene, (width - 0.26, 0.03, height / 2 - 0.16),
                         (x, y - 0.075, z + height * (0.08 + 0.46 * i)), dark,
                         f'{name}_panel_inset_{i}', _shade(dark.get('color'), 2), 0.01))
    made.append(_box(scene, (t, 0.12, height), (x - width / 2 - t / 2, y - 0.06, z),
                     dark, f'{name}_jamb_left', dark.get('color'), 0.015))
    made.append(_box(scene, (t, 0.12, height), (x + width / 2 + t / 2, y - 0.06, z),
                     dark, f'{name}_jamb_right', dark.get('color'), 0.015))
    made.append(_box(scene, (width + 2 * t, 0.12, t), (x, y - 0.06, z + height), dark,
                     f'{name}_lintel', dark.get('color'), 0.015))
    made.append(_box(scene, (width + 2 * t + 0.14, 0.18, 0.08), (x, y - 0.09, z + height + t),
                     dark, f'{name}_canopy', _shade(dark.get('color'), 0), 0.015))
    for i, dz in enumerate((0.2, height - 0.2)):
        made.append(_box(scene, (0.26, 0.035, 0.06), (x - width / 2 + 0.18, y - 0.0775, z + dz),
                         metal, f'{name}_hinge_{i}', metal.get('color'), 0.008))
    knob = k.sphere(0.055, pos=(x + width / 2 - 0.14, y - 0.115, z + height * 0.5 - 0.055),
                    segments=16, rings=8, name=f'{name}_handle')
    made.append(_put(scene, knob, metal, metal.get('color')))
    return {'objects': len(made)}


def lantern(scene, pos, metal=None, glow=None, name='lantern'):
    """A lamp by the door: a back plate, a glass box with the light in it and a little roof."""
    metal = _material(scene, metal, 'iron', 'metal', '#3a3d42')
    glow = _material(scene, glow, 'lamp_glow', 'emission', '#ffbf63')
    x, y, z = pos
    made = []
    made.append(_box(scene, (0.16, 0.04, 0.3), (x, y - 0.02, z), metal, f'{name}_plate', metal.get('color'), 0.01))
    made.append(_box(scene, (0.18, 0.18, 0.26), (x, y - 0.13, z), glow, f'{name}_glass', glow.get('color'), 0.015))
    made.append(_box(scene, (0.24, 0.24, 0.04), (x, y - 0.13, z + 0.26), metal, f'{name}_cap',
                     metal.get('color'), 0.01))
    made.append(_box(scene, (0.05, 0.05, 0.1), (x, y - 0.05, z + 0.3), metal, f'{name}_hook',
                     metal.get('color'), 0.008))
    return {'objects': len(made)}


def chimney(scene, pos, width=0.44, height=1.9, stone=None, base_z=0.0, name='chimney'):
    """A stack of stone against the gable wall."""
    stone = _material(scene, stone, 'stone', 'stone', '#8d8a83')
    x, y, z = pos
    made = []
    blocks = 6
    for i in range(blocks):
        h = height / blocks
        w = width * (1.0 - 0.03 * i)
        mesh = k.bevel_box((w, w * 0.8, h), 0.015, pos=(x, y, z + i * h), name=f'{name}_block_{i}')
        made.append(_put(scene, mesh, stone, _shade(stone.get('color'), i)))
    made.append(_box(scene, (width, width * 0.8 + 0.1, 0.08), (x, y, z + height), stone,
                     f'{name}_cap', _shade(stone.get('color'), 2), 0.015))
    return {'objects': len(made)}


def porch(scene, width=1.9, depth=1.1, wall_y=-1.4, deck_z=0.3, post_h=1.7,
          wood=None, dark=None, name='porch'):
    """The porch in front of the door: a deck, columns, a rail and the steps down."""
    wood = _material(scene, wood, 'porch_wood', 'wood', '#8a5c36')
    dark = _material(scene, dark, 'porch_dark', 'wood', '#4a3a2c')
    made = []
    board_t = 0.08
    boards = 8
    board_w = width / boards
    deck_y = wall_y - depth / 2
    for i in range(boards):
        x = -width / 2 + board_w * (i + 0.5)
        made.append(_box(scene, (board_w - 0.004, depth, board_t), (x, deck_y, deck_z),
                         wood, f'{name}_deck_board_{i}', _shade(wood.get('color'), i), 0.01))
    outer_y = wall_y - depth + 0.12
    # Two posts under the outer edge of the deck, down to the ground.
    for sign, label in ((-1, 'left'), (1, 'right')):
        made.append(_box(scene, (0.12, 0.12, deck_z), (sign * (width / 2 - 0.12), outer_y, 0),
                         dark, f'{name}_deck_post_{label}', dark.get('color'), 0.012))
    # The two porch columns.
    post_x = width / 2 - 0.1
    column_y = wall_y - depth + 0.15
    for sign, label in ((-1, 'left'), (1, 'right')):
        made.append(_box(scene, (0.14, 0.14, post_h), (sign * post_x, column_y, deck_z + board_t),
                         dark, f'{name}_column_{label}', dark.get('color'), 0.015))
    # The rail: balusters and a top rail between the columns.
    rail_h = post_h * 0.45
    for i in range(6):
        x = -post_x + 0.2 + i * (2 * post_x - 0.4) / 5
        made.append(_box(scene, (0.045, 0.045, rail_h), (x, column_y, deck_z + board_t),
                         wood, f'{name}_baluster_{i}', wood.get('color'), 0.008))
    made.append(_box(scene, (2 * post_x - 0.14, 0.09, 0.1), (0, column_y, deck_z + board_t + rail_h),
                     wood, f'{name}_rail', wood.get('color'), 0.012))
    # The steps down to the ground: each one is a block of its own that stands on the
    # ground, so none of them floats and none of them leans on another.
    step_w = 1.0
    step_d = 0.28
    top = deck_z + board_t
    for i in range(3):
        height_i = top - i * top / 3
        made.append(_box(scene, (step_w, step_d, height_i),
                         (0, wall_y - depth - step_d * (i + 0.5), 0), dark, f'{name}_step_{i}',
                         _shade(dark.get('color'), i), 0.012))
    return {'objects': len(made), 'deck_z': deck_z + board_t, 'column_y': column_y,
            'column_top': deck_z + board_t + post_h}


def porch_roof(scene, width=2.1, depth=1.1, wall_y=-1.4, top_z=2.4, dark=None, name='porch_roof'):
    """The canopy over the porch, tucked under the eave of the main roof."""
    dark = _material(scene, dark, 'porch_roof_wood', 'wood', '#4a3a2c')
    made = []
    made.append(_box(scene, (width, depth, 0.14), (0, wall_y - depth / 2, top_z - 0.14), dark,
                     f'{name}_board', dark.get('color'), 0.015))
    made.append(_box(scene, (width, 0.06, 0.22), (0, wall_y - depth - 0.03, top_z - 0.19), dark,
                     f'{name}_fascia', _shade(dark.get('color'), 1), 0.012))
    for sign, label in ((-1, 'left'), (1, 'right')):
        made.append(_box(scene, (0.06, depth, 0.22), (sign * (width / 2 + 0.03), wall_y - depth / 2, top_z - 0.19),
                         dark, f'{name}_fascia_{label}', _shade(dark.get('color'), 1), 0.012))
    return {'objects': len(made)}


# -- the world around it -------------------------------------------------------------

def pine(scene, pos, height=3.2, foliage=None, wood=None, name='pine', seed=0):
    """A conifer: a trunk and a crown of many skirts of needles.

    The outline of the crown tapers as it rises and each skirt steps out and back in
    again, so the tree has the serrated edge of a fir and not the smooth cone of a
    cartoon tree.
    """
    foliage = _material(scene, foliage, 'foliage', 'foliage', '#2f5d3a')
    wood = _material(scene, wood, 'trunk', 'wood', '#5a4230')
    x, y, z = pos
    made = []
    trunk_h = height * 0.14
    trunk_r = height * 0.024
    made.append(_put(scene, k.cylinder(trunk_r, trunk_h, pos=(x, y, z), segments=8,
                                       name=f'{name}_trunk'), wood, wood.get('color')))
    crown = height - trunk_h
    radius = height * 0.26
    skirts = 7
    profile = [(0.0, 0.0), (trunk_r * 1.02, 0.0)]
    step = crown / skirts
    for i in range(skirts):
        t = i / skirts
        r = radius * ((1.0 - t) ** 0.85)
        z0 = step * i
        # Out to the tip of the skirt, which hangs below its own branch, and back in.
        profile.append((r * 0.9, z0 + step * 0.55))
        profile.append((r, z0 + step * 0.22))
        profile.append((r * 0.74, z0 + step * 0.78))
    profile.append((0.0, crown + step * 0.35))
    made.append(_put(scene, k.lathe(profile, pos=(x, y, z + trunk_h), segments=14, name=f'{name}_crown'),
                     foliage, _shade(foliage.get('color'), seed)))
    return {'objects': len(made)}


def bush(scene, pos, radius=0.4, foliage=None, name='bush', seed=0):
    """A low clump of leaves: one rounded lump with a bump on it."""
    foliage = _material(scene, foliage, 'foliage', 'foliage', '#2f5d3a')
    x, y, z = pos
    profile = [(0.0, 0.0), (radius * 0.75, radius * 0.12), (radius, radius * 0.45),
               (radius * 0.85, radius * 0.8), (radius * 0.4, radius * 1.0), (0.0, radius * 1.05)]
    mesh = k.lathe(profile, pos=(0, 0, 0), anchor='bottom', name=name)
    k.scale(mesh, 1.2, 1.0, 0.85, pivot=(0, 0, 0))
    k.move(mesh, x, y, z)
    return {'objects': 1, 'mesh': _put(scene, mesh, foliage, _shade(foliage.get('color'), seed))}


def rock(scene, pos, size=0.35, stone=None, name='rock', seed=0):
    """A boulder: a sphere pushed out of shape."""
    stone = _material(scene, stone, 'stone', 'stone', '#8d8a83')
    x, y, z = pos
    mesh = k.sphere(size, pos=(0, 0, 0), anchor='center', segments=10, rings=6, name=name)
    k.scale(mesh, 1.0 + 0.3 * ((seed % 3) - 1), 0.85 + 0.2 * ((seed % 5) / 4), 0.6, pivot=(0, 0, 0))
    k.move(mesh, x, y, z + size * 0.6)
    return {'objects': 1, 'mesh': _put(scene, mesh, stone, _shade(stone.get('color'), seed))}


def stepping_stones(scene, path, radius=0.34, stone=None, name='stone'):
    """A path of flat stones that leads to the door."""
    stone = _material(scene, stone, 'stone', 'stone', '#8d8a83')
    made = []
    for i, (x, y) in enumerate(path):
        r = radius * (0.85 + 0.2 * (i % 3) / 2)
        mesh = k.cylinder(r, 0.07, pos=(x, y, 0.0), segments=9, name=f'{name}_{i}')
        k.scale(mesh, 1.0, 0.85, 1.0)
        made.append(_put(scene, mesh, stone, _shade(stone.get('color'), i)))
    return {'objects': len(made)}


def woodpile(scene, pos, length=0.9, wood=None, name='woodpile'):
    """A stack of cut logs against the wall."""
    wood = _material(scene, wood, 'log_wood', 'wood', '#8a5c36')
    x, y, z = pos
    made = []
    r = 0.1
    for row, count in ((0, 3), (1, 2)):
        for i in range(count):
            cx = x + (i - (count - 1) / 2) * 2 * r
            cz = z + r + row * r * 1.73
            mesh = k.cylinder(r, length, pos=(cx, y, cz), anchor='center', segments=10,
                              name=f'{name}_log_{row}_{i}')
            k.rotate(mesh, 'x', 90)
            made.append(_put(scene, mesh, wood, _shade(wood.get('color'), row + i)))
    return {'objects': len(made)}


# -- the cabin itself ----------------------------------------------------------------

def cabin(scene, *, wood=None, dark=None, stone=None, foliage=None, glow=None, metal=None,
          width=3.4, depth=2.8, wall_h=2.1, log_t=0.24, pitch=38.0, with_porch=True, trees=7, seed=0):
    """A log cabin in the woods, with the details that make it a place and not a shape.

    The walls are courses of timber that alternate direction, the roof is a pitch of
    shingles over a stone base, and there is a porch with a door, two lit windows, a
    lantern, a chimney, a path, a woodpile and a ring of pines around it.
    """
    wood = _material(scene, wood, 'log_wood', 'wood', '#8a5c36')
    dark = _material(scene, dark, 'roof_shingle', 'wood', '#4a3a2c')
    stone = _material(scene, stone, 'stone', 'stone', '#8d8a83')
    foliage = _material(scene, foliage, 'foliage', 'foliage', '#2f5d3a')
    glow = _material(scene, glow, 'window_glow', 'emission', '#ffbf63')
    metal = _material(scene, metal, 'iron', 'metal', '#3a3d42')

    half_w, half_d = width / 2, depth / 2
    base_h = 0.3
    wall_top = base_h + wall_h
    front = -half_d
    made = 0

    made += stone_plinth(scene, width, depth, base_h, stone, 0.0)['objects']
    made += log_walls(scene, width, depth, wall_h, log_t, None, wood, dark, base_h)['objects']
    made += gable_walls(scene, width, depth, wall_h, log_t, pitch, dark, base_h)['objects']
    made += top_plates(scene, width, depth, wall_h, log_t, pitch, dark, base_h)['objects']
    made += shingle_roof(scene, width, depth, wall_h, pitch, 0.34, 0.0, 0.3, dark, base_h)['objects']

    # The porch and the door on the front (-Y).
    porch_depth = 1.1
    if with_porch:
        made += porch(scene, 1.9, porch_depth, front, base_h, wall_top - 0.14 - base_h - 0.08, wood, dark)['objects']
        made += porch_roof(scene, 2.1, porch_depth + 0.15, front, wall_top, dark)['objects']
    door_z = base_h + 0.08
    made += door(scene, (0.0, front, door_z), 0.86, 1.44, wood, dark, metal)['objects']
    made += lantern(scene, (-0.72, front, door_z + 1.3), metal, glow)['objects']

    # Two windows in the front wall and one in the side.
    made += window(scene, (-1.12, front, base_h + 0.62), 0.78, 0.86, dark, glow, 'window_front_left')['objects']
    made += window(scene, (1.12, front, base_h + 0.62), 0.78, 0.86, dark, glow, 'window_front_right')['objects']
    made += window(scene, (half_w, 0.0, base_h + 0.62), 0.78, 0.86, dark, glow, 'window_side', facing='side')['objects']

    # The round window in the gable on the left, near the front.
    made += round_window(scene, (-half_w - 0.055, -0.05, wall_top + 0.38), 0.3, dark, glow,
                          facing='side')['objects']

    # A chimney against the gable wall on the left.
    made += chimney(scene, (-half_w - 0.23, 0.95, base_h), 0.44, wall_h + 0.1, stone, base_h)['objects']

    # The ground around the cabin.
    made += woodpile(scene, (-half_w - 0.44, -0.45, 0.0), 0.9, wood)['objects']
    path_y = front - porch_depth - 1.3
    made += stepping_stones(scene, [(0.0, path_y), (0.16, path_y - 0.55), (-0.14, path_y - 1.1),
                                     (0.06, path_y - 1.65)],
                           0.3, stone)['objects']
    for i in range(3):
        made += bush(scene, (-half_w - 1.25 - 0.6 * i, -1.3 + 0.75 * i, 0.0), 0.36, foliage,
                            f'bush_left_{i}', seed + i)['objects']
    for i in range(2):
        made += bush(scene, (half_w + 0.8, -0.7 + 0.8 * i, 0.0), 0.34, foliage,
                            f'bush_right_{i}', seed + i)['objects']
    for i, (rx, ry) in enumerate(((-1.8, -3.0), (-2.1, -2.4), (1.7, -3.1), (2.1, -2.5))):
        made += rock(scene, (rx, ry, 0.0), 0.22 + 0.04 * (i % 3), stone, f'rock_{i}', seed + i)['objects']

    # A grove of pines: they stand behind and beside the cabin, so the view of the door
    # is never blocked and the cabin stays the subject of the picture.
    spots = [(-3.4, 2.4), (-2.3, 3.4), (2.6, 3.1), (3.6, 1.9), (-4.2, 1.1), (4.3, -0.6), (-4.4, -1.9), (1.7, 4.1)]
    for i in range(min(trees, len(spots))):
        x, y = spots[i]
        made += pine(scene, (x, y, 0.0), 3.0 + 0.5 * ((seed + i) % 3), foliage, wood, f'pine_{i}', seed + i)['objects']

    return {'objects': made, 'height': wall_top + half_d * math.tan(math.radians(pitch)),
            'size': [width + 2.4, depth + 2.4, wall_top]}
