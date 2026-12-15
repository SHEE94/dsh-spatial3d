"""Ready-made showcase models: five subjects that read as designed objects.

Each function builds one model into a kit scene and hands back a small report::

    from spatial3d import kit as k
    from spatial3d.subjects import chair

    scene = k.Scene()
    report = chair(scene)
    report['objects']   # how many meshes were added
    report['height']    # how tall the model is, in units
    report['size']      # [x, y, z] of the bounding box

The five subjects are a dining chair, a perfume bottle, a friendly toy robot,
a small stylised car and a playful block toy.  They are built so that every
joint is exact: a leg ends exactly where the seat begins, a wheel rests on the
ground, nothing hovers and nothing overlaps.  Every part carries an English
name and a colour that follows its material, varied a little from part to part
so the model does not read flat.
"""
from __future__ import annotations

import numpy as np

from . import kit as k
from .scene import rgb as _rgb

__all__ = ['chair', 'bottle', 'robot', 'car', 'toy']

_SQRT2 = float(np.sqrt(2.0))


# -- small helpers ------------------------------------------------------------------

def _shade(color, factor: float):
    """A colour a little lighter or darker than the material it belongs to."""
    arr = np.asarray(_rgb(color), dtype=np.float64)
    factor = float(np.clip(float(factor), 0.9, 1.1))
    return tuple(float(x) for x in np.clip(arr * factor, 0.0, 1.0))


def _square_post(name, half_bottom: float, half_top: float, height: float, pos, color=None):
    """A square post that tapers from ``half_bottom`` to ``half_top``.

    It is lathed with four segments and turned 45 degrees, so the faces are
    parallel to the world axes and the joint with a flat neighbour is exact.
    """
    profile = [(half_bottom * _SQRT2, 0.0), (half_top * _SQRT2, float(height))]
    mesh = k.lathe(profile, pos=(0, 0, 0), segments=4, name=name, color=color)
    k.rotate(mesh, 'z', 45.0, pivot=(0, 0, 0))
    k.move(mesh, float(pos[0]), float(pos[1]), float(pos[2]))
    return mesh


def _prism_xz(profile, depth: float, name: str, color=None, center_y: float = 0.0):
    """A bar along Y whose cross section is the given XZ ``profile``.

    ``profile`` is a list of ``(x, z)`` points; the bar is centred on y = 0 and
    reaches ``depth`` in both Y directions.  It is the way to get a plate that
    lies on a slanted face, or a rail with an arched top.
    """
    pts = [(float(x), float(z)) for x, z in profile]
    mid_x = 0.5 * (min(p[0] for p in pts) + max(p[0] for p in pts))
    mid_z = 0.5 * (min(p[1] for p in pts) + max(p[1] for p in pts))
    mesh = k.prism(pts, float(depth), pos=(0, 0, 0), anchor='bottom', name=name, color=color)
    k.rotate(mesh, 'x', 90.0, pivot=(0, 0, 0))
    # the prism centres its own polygon, so the profile is put back where it was
    k.move(mesh, mid_x, float(depth) / 2.0 + float(center_y), mid_z)
    return mesh


def _tube_y(radius: float, length: float, pos, name: str, color=None, sign: int = -1):
    """A cylinder whose axis runs along Y, starting at the plane ``pos[1]``."""
    mesh = k.cylinder(radius, float(length), pos=(0, 0, 0), segments=20, name=name, color=color)
    k.rotate(mesh, 'x', 90.0 if sign < 0 else -90.0, pivot=(0, 0, 0))
    k.move(mesh, float(pos[0]), float(pos[1]), float(pos[2]))
    return mesh


class _Parts:
    """The parts of one model, with their materials and colours kept together."""

    def __init__(self, scene):
        self.scene = scene
        self.materials: dict[str, dict] = {}
        self.colors: dict[str, object] = {}
        self.count = 0

    def material(self, key: str, name: str, kind: str, color):
        """The material for a group of parts.

        ``color`` is either a colour or a material the caller declared earlier; a
        declared material is used as it is, so the model carries the caller's materials.
        """
        if isinstance(color, dict):
            spec = color
            color = spec.get('color')
            if color is None:
                color = '#ffffff'
        else:
            spec = self.scene.material(name, kind, color)
        self.materials[key] = spec
        self.colors[key] = color

    def add(self, mesh, key: str, shade: float = 1.0):
        """Colour a part a shade of its material, give it the material, add it."""
        k.paint(mesh, _shade(self.colors[key], shade))
        k.finish(mesh, self.materials[key])
        self.scene.add(mesh)
        self.count += 1
        return mesh


def _report(scene, count: int) -> dict:
    """The small report each subject hands back."""
    lo, hi = scene._scene.bbox()
    size = hi - lo
    return {
        'objects': int(count),
        'height': round(float(size[2]), 6),
        'size': [round(float(x), 6) for x in size],
    }


# -- 1. the chair ---------------------------------------------------------------------

def chair(scene, *, wood=None, dark=None, fabric=None, metal=None):
    """A dining chair: tapered legs, a dished seat with a cushion, slats and a curved rail.

    The legs are square and slightly tapered, the seat is a shallow dish that
    carries a fitted cushion, and the back is a ladder of six slats under an
    arched top rail.
    """
    wood = wood or '#8b5a2b'
    dark = dark or '#3f2a1d'
    fabric = fabric or '#c8553d'
    metal = metal or '#4a5a5e'

    p = _Parts(scene)
    p.material('wood', 'chair_wood', 'wood', wood)
    p.material('dark', 'chair_dark_wood', 'wood', dark)
    p.material('fabric', 'chair_fabric', 'fabric', fabric)
    p.material('metal', 'chair_metal', 'metal', metal)

    leg_x, leg_y = 0.175, 0.19
    leg_z0, leg_z1 = 0.012, 0.44
    half0, half1 = 0.021, 0.017
    seat_z = 0.44

    def leg_half(z: float) -> float:
        t = (z - leg_z0) / (leg_z1 - leg_z0)
        return half0 + (half1 - half0) * t

    # four tapered legs, each standing on a small metal foot
    for ix, sx in enumerate((-1, 1)):
        for iy, sy in enumerate((-1, 1)):
            x, y = sx * leg_x, sy * leg_y
            p.add(k.cylinder(half0 * _SQRT2, 0.012, pos=(x, y, 0.0), segments=20,
                             name=f'chair_foot_{ix * 2 + iy + 1}', color=None), 'metal', 0.94 + 0.03 * ix)
            p.add(_square_post(f'chair_leg_{"front" if sy < 0 else "back"}'
                               f'_{"left" if sx < 0 else "right"}',
                               half0, half1, leg_z1 - leg_z0, (x, y, leg_z0)), 'wood',
                 0.97 + 0.02 * (ix + iy))

    # stretchers between the legs
    rail_z0, rail_z1 = 0.13, 0.165
    inner = leg_x - leg_half(rail_z1)          # the inner face of a leg at the top of the rail
    rail_w = 0.030
    span = (leg_y - leg_half(rail_z1)) * 2.0
    for sx, side in ((-1, 'left'), (1, 'right')):
        p.add(k.box((rail_w, span, rail_z1 - rail_z0),
                    pos=(sx * (inner + rail_w / 2.0), 0.0, rail_z0),
                    name=f'chair_stretcher_{side}', color=None), 'wood', 0.95)
    rail_y0 = leg_y - leg_half(rail_z1)
    rail_y1 = leg_y + leg_half(rail_z0)
    for sy, side in ((-1, 'front'), (1, 'back')):
        p.add(k.box((inner * 2.0, rail_y1 - rail_y0, rail_z1 - rail_z0),
                    pos=(0.0, sy * (rail_y0 + rail_y1) / 2.0, rail_z0),
                    name=f'chair_stretcher_{side}', color=None), 'wood', 0.93)

    # the seat: a shallow dish with a fitted cushion
    p.add(k.bevel_box((0.46, 0.50, 0.05), bevel=0.014, pos=(0.0, 0.0, seat_z),
                       name='chair_seat', color=None), 'wood', 1.0)
    # A raised lip around the seat: the cushion sits inside it, so the two never touch.
    lip = [(0.184, 0.0), (0.184, 0.016), (0.171, 0.016), (0.171, 0.0), (0.0, 0.0)]
    p.add(k.lathe(lip, pos=(0.0, -0.04, 0.49), segments=20,
                  name='chair_seat_lip', color=None), 'wood', 1.04)
    # The cushion is a pad with a rolled edge, not a flat plate: it lies flat on the
    # board, swells in the middle and turns over at the rim.
    cushion = [(0.0, 0.0), (0.090, 0.0), (0.148, 0.0035), (0.161, 0.0130),
               (0.161, 0.0270), (0.148, 0.0370), (0.098, 0.0435), (0.040, 0.0465),
               (0.0, 0.0475)]
    p.add(k.lathe(cushion, pos=(0.0, -0.04, 0.4895), segments=20,
                  name='chair_cushion', color=None), 'fabric', 1.0)

    # the back: two posts, six slats and an arched top rail
    post_x, post_y = 0.185, 0.19
    for sx, side in ((-1, 'left'), (1, 'right')):
        p.add(_square_post(f'chair_back_post_{side}', 0.018, 0.018, 0.38,
                           (sx * post_x, post_y, 0.49)), 'dark', 1.0)
    for i, x in enumerate((-0.115, -0.069, -0.023, 0.023, 0.069, 0.115)):
        p.add(_square_post(f'chair_back_slat_{i + 1}', 0.016, 0.012, 0.27,
                           (x, post_y, 0.49)), 'dark', 0.93 + 0.02 * (i % 3))
    rail_profile = [(-0.167, 0.76), (0.167, 0.76), (0.167, 0.845), (0.084, 0.863),
                    (0.0, 0.87), (-0.084, 0.863), (-0.167, 0.845)]
    p.add(_prism_xz(rail_profile, 0.05, 'chair_top_rail', color=None, center_y=post_y), 'wood', 0.96)

    return _report(scene, p.count)


# -- 2. the perfume bottle -------------------------------------------------------------

def bottle(scene, *, body=None, glass=None, metal=None, accent=None):
    """A perfume bottle: a shaped flacon, a metal collar, a faceted glass stopper.

    The body is a square flacon with sloped shoulders; a front panel carries a
    label, a line of text and a medallion, and the neck carries a metal collar
    and a cut glass stopper.
    """
    body = body or '#e8d9c3'
    glass = glass or '#cfe6ef'
    metal = metal or '#c9a227'
    accent = accent or '#2f4858'

    p = _Parts(scene)
    p.material('body', 'bottle_body', 'glass', body)
    p.material('glass', 'bottle_glass', 'glass', glass)
    p.material('metal', 'bottle_metal', 'metal', metal)
    p.material('accent', 'bottle_accent', 'plastic', accent)

    # the base: a slab with a bead around it and a small step
    p.add(k.bevel_box((0.13, 0.09, 0.014), bevel=0.004, pos=(0.0, 0.0, 0.0),
                       name='bottle_base', color=None), 'accent', 1.0)
    for i, (sx, sy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        if sx:
            size = (0.0016, 0.072, 0.006)
            pos = (sx * 0.0658, 0.0, 0.004)
        else:
            size = (0.112, 0.0016, 0.006)
            pos = (0.0, sy * 0.0458, 0.004)
        p.add(k.box(size, pos=pos, name=f'bottle_base_bead_{i + 1}', color=None), 'metal', 1.0)
    p.add(k.bevel_box((0.112, 0.076, 0.008), bevel=0.003, pos=(0.0, 0.0, 0.014),
                       name='bottle_base_step', color=None), 'accent', 0.94)

    # the body of the flacon
    body_profile = [(-0.055, 0.022), (0.055, 0.022), (0.055, 0.150), (0.040, 0.195),
                    (0.022, 0.215), (-0.022, 0.215), (-0.040, 0.195), (-0.055, 0.150)]
    p.add(_prism_xz(body_profile, 0.07, 'bottle_body', color=None), 'body', 1.0)

    # the front panel and everything printed on it
    p.add(k.bevel_box((0.088, 0.0016, 0.088), bevel=0.0004, pos=(0.0, -0.0358, 0.085),
                       name='bottle_front_panel', color=None), 'accent', 1.0)
    p.add(k.bevel_box((0.062, 0.0012, 0.040), bevel=0.0003, pos=(0.0, -0.0372, 0.128),
                       name='bottle_label', color=None), 'body', 1.0)
    for i, z in enumerate((0.158, 0.134)):
        p.add(k.box((0.040, 0.0010, 0.004), pos=(0.0, -0.0383, z),
                    name=f'bottle_label_line_{i + 1}', color=None), 'metal', 1.0)
    p.add(_tube_y(0.007, 0.0016, (0.0, -0.0378, 0.147), 'bottle_medallion', sign=-1), 'metal', 1.0)
    for i, (sx, sz) in enumerate(((-1, 1), (1, 1), (-1, -1), (1, -1))):
        p.add(_tube_y(0.0035, 0.0016, (sx * 0.036, -0.0366, 0.129 + sz * 0.034),
                      f'bottle_panel_stud_{i + 1}', sign=-1), 'metal', 1.0)

    # panels on the sides and the back
    for sx, side in ((-1, 'left'), (1, 'right')):
        p.add(k.box((0.0014, 0.052, 0.070), pos=(sx * 0.0557, 0.0, 0.09),
                    name=f'bottle_side_panel_{side}', color=None), 'accent', 0.96)
    p.add(k.box((0.070, 0.0014, 0.080), pos=(0.0, 0.0357, 0.09),
                name='bottle_back_panel', color=None), 'accent', 0.92)

    # shoulder plate, neck, collar and the cut glass stopper
    p.add(k.bevel_box((0.040, 0.060, 0.006), bevel=0.002, pos=(0.0, 0.0, 0.215),
                       name='bottle_shoulder_plate', color=None), 'accent', 1.0)
    p.add(k.cylinder(0.016, 0.030, pos=(0.0, 0.0, 0.221), segments=24,
                     name='bottle_neck', color=None), 'body', 1.0)
    collar = [(0.016, 0.0), (0.026, 0.006), (0.025, 0.018), (0.020, 0.023)]
    p.add(k.lathe(collar, pos=(0.0, 0.0, 0.251), segments=24,
                  name='bottle_collar', color=None), 'metal', 1.0)
    p.add(k.cylinder(0.021, 0.003, pos=(0.0, 0.0, 0.274), segments=24,
                     name='bottle_collar_band', color=None), 'metal', 0.92)
    stopper = [(0.018, 0.0), (0.021, 0.010), (0.017, 0.032), (0.008, 0.055), (0.0, 0.068)]
    p.add(k.lathe(stopper, pos=(0.0, 0.0, 0.277), segments=6,
                  name='bottle_stopper', color=None), 'glass', 1.0)

    return _report(scene, p.count)


# -- 3. the toy robot ------------------------------------------------------------------

def robot(scene, *, shell=None, joint=None, accent=None, glow=None):
    """A friendly toy robot: a rounded head with a visor, a chest panel and a raised arm.

    The legs stand on both feet, the arms hang in segments of coaxial cylinders
    and one arm is lifted on a wedge shoulder so the joint stays exact.
    """
    shell = shell or '#e6e9ef'
    joint = joint or '#3b4a5a'
    accent = accent or '#f2b134'
    glow = glow or '#63d2ff'

    p = _Parts(scene)
    p.material('shell', 'robot_shell', 'plastic', shell)
    p.material('joint', 'robot_joint', 'metal', joint)
    p.material('accent', 'robot_accent', 'plastic', accent)
    p.material('glow', 'robot_glow', 'emission', glow)

    leg_x = 0.115

    # feet, shins, knees and thighs
    for i, sx in enumerate((-1, 1)):
        side = 'left' if sx < 0 else 'right'
        p.add(k.bevel_box((0.18, 0.24, 0.055), bevel=0.012, pos=(sx * leg_x, -0.01, 0.0),
                           name=f'robot_foot_{side}', color=None), 'accent', 0.95 + 0.04 * i)
        p.add(k.cylinder(0.042, 0.245, pos=(sx * leg_x, 0.0, 0.055), segments=20,
                         name=f'robot_shin_{side}', color=None), 'joint', 1.0)
        p.add(k.cylinder(0.052, 0.05, pos=(sx * leg_x, 0.0, 0.30), segments=20,
                         name=f'robot_knee_{side}', color=None), 'accent', 0.92 + 0.05 * i)
        p.add(k.cylinder(0.042, 0.21, pos=(sx * leg_x, 0.0, 0.35), segments=20,
                         name=f'robot_thigh_{side}', color=None), 'joint', 1.0)

    # pelvis and torso
    p.add(k.bevel_box((0.34, 0.22, 0.07), bevel=0.006, pos=(0.0, 0.0, 0.56),
                       name='robot_pelvis', color=None), 'joint', 1.0)
    p.add(k.bevel_box((0.36, 0.24, 0.29), bevel=0.014, pos=(0.0, 0.0, 0.63),
                       name='robot_torso', color=None), 'shell', 1.0)

    # chest panel and its light
    p.add(k.bevel_box((0.17, 0.006, 0.14), bevel=0.002, pos=(0.0, -0.123, 0.75),
                       name='robot_chest_panel', color=None), 'accent', 1.0)
    p.add(_tube_y(0.022, 0.008, (0.0, -0.126, 0.75), 'robot_chest_light', sign=-1), 'glow', 1.0)

    # the hanging arm
    p.add(k.bevel_box((0.07, 0.12, 0.07), bevel=0.006, pos=(-0.215, 0.0, 0.82),
                       name='robot_shoulder_pad_left', color=None), 'accent', 0.96)
    p.add(k.cylinder(0.028, 0.20, pos=(-0.215, 0.0, 0.62), segments=20,
                     name='robot_upper_arm_left', color=None), 'joint', 1.0)
    p.add(k.cylinder(0.033, 0.045, pos=(-0.215, 0.0, 0.575), segments=20,
                     name='robot_elbow_left', color=None), 'accent', 0.9)
    p.add(k.cylinder(0.026, 0.09, pos=(-0.215, 0.0, 0.485), segments=20,
                     name='robot_forearm_left', color=None), 'joint', 1.0)
    p.add(k.cylinder(0.033, 0.065, pos=(-0.215, 0.0, 0.42), segments=20,
                     name='robot_hand_left', color=None), 'shell', 1.0)

    # the raised arm: a wedge shoulder and a straight chain of cylinders
    angle = 30.0
    rad = np.radians(angle)
    v = np.array([np.sin(rad), -np.cos(rad)])             # from the shoulder down and out
    w = np.array([np.cos(rad), np.sin(rad)])              # across the shoulder
    shoulder = np.array([0.206, 0.86])

    def shoulder_point(sign: float, along: float) -> np.ndarray:
        return shoulder + sign * 0.030 * w + along * v

    p1 = shoulder_point(-1.0, 0.0)
    p2 = shoulder_point(1.0, 0.0)
    pad_profile = [(float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])),
                   (float(p2[0]), float(p2[1]) + 0.045), (float(p1[0]), float(p1[1]) + 0.045)]
    p.add(_prism_xz(pad_profile, 0.12, 'robot_shoulder_pad_right', color=None), 'accent', 0.96)

    def arm_profile(a, b, length: float, bulge: float = 0.0):
        c = a + v * length
        d = b + v * length
        return [(float(a[0]), float(a[1])), (float(b[0]), float(b[1])),
                (float(d[0] + bulge * w[0]), float(d[1] + bulge * w[1])),
                (float(c[0] + bulge * w[0]), float(c[1] + bulge * w[1]))]

    p.add(_prism_xz(arm_profile(p1, p2, 0.16), 0.09, 'robot_upper_arm_right', color=None),
          'joint', 1.0)
    elbow_a = p1 + v * 0.16
    elbow_b = p2 + v * 0.16
    p.add(_prism_xz(arm_profile(elbow_a, elbow_b, 0.05, bulge=0.013), 0.10,
                    'robot_elbow_right', color=None), 'accent', 0.9)
    fore_a = elbow_a + v * 0.05 + 0.013 * w
    fore_b = elbow_b + v * 0.05 + 0.013 * w
    p.add(_prism_xz(arm_profile(fore_a, fore_b, 0.13), 0.085, 'robot_forearm_right', color=None),
          'joint', 1.0)
    hand_a = fore_a + v * 0.13
    hand_b = fore_b + v * 0.13
    p.add(_prism_xz(arm_profile(hand_a, hand_b, 0.06, bulge=0.010), 0.095,
                    'robot_hand_right', color=None), 'shell', 1.0)

    # neck, head, visor and eyes
    p.add(k.cylinder(0.05, 0.045, pos=(0.0, 0.0, 0.92), segments=24,
                     name='robot_neck', color=None), 'joint', 1.0)
    p.add(k.bevel_box((0.26, 0.22, 0.17), bevel=0.018, pos=(0.0, 0.0, 0.965),
                       name='robot_head', color=None), 'shell', 1.0)
    p.add(k.bevel_box((0.19, 0.006, 0.09), bevel=0.002, pos=(0.0, -0.113, 1.012),
                       name='robot_visor', color=None), 'joint', 1.0)
    for i, sx in enumerate((-1, 1)):
        p.add(_tube_y(0.018, 0.012, (sx * 0.045, -0.116, 1.05),
                      f'robot_eye_{"left" if sx < 0 else "right"}', sign=-1), 'glow', 1.0)
    p.add(k.cylinder(0.007, 0.085, pos=(0.0, 0.03, 1.135), segments=12,
                     name='robot_antenna', color=None), 'joint', 1.0)
    p.add(k.cone(0.016, 0.038, pos=(0.0, 0.03, 1.22), segments=16,
                 name='robot_antenna_tip', color=None), 'accent', 1.0)

    return _report(scene, p.count)


# -- 4. the car -----------------------------------------------------------------------

def car(scene, *, paint=None, glass=None, rubber=None, metal=None):
    """A small stylised car: a rounded body, a cabin, four wheels and a roof rack.

    The body is a lower slab with a cabin on top, the wheels touch the ground
    at z = 0 and the lamps glow on the front face.
    """
    paint = paint or '#d1495b'
    glass = glass or '#8fc7d9'
    rubber = rubber or '#2b2b2e'
    metal = metal or '#b9bec6'

    p = _Parts(scene)
    p.material('paint', 'car_paint', 'carpaint', paint)
    p.material('glass', 'car_glass', 'glass', glass)
    p.material('rubber', 'car_rubber', 'rubber', rubber)
    p.material('metal', 'car_metal', 'metal', metal)

    # the lower body and the cabin on top of it
    p.add(k.bevel_box((1.40, 0.38, 0.19), bevel=0.03, pos=(0.0, 0.0, 0.14),
                       name='car_body', color=None), 'paint', 1.0)
    upper = [(0.65, 0.33), (0.62, 0.40), (0.20, 0.43), (0.03, 0.61), (-0.28, 0.61),
             (-0.41, 0.45), (-0.62, 0.43), (-0.65, 0.33)]
    p.add(_prism_xz(upper, 0.31, 'car_cabin', color=None), 'paint', 0.96)

    # the glass: side windows, windscreen and rear window
    for i, sy in enumerate((-1, 1)):
        side = 'left' if sy < 0 else 'right'
        profile = [(-0.27, 0.455), (0.0, 0.455), (0.0, 0.585), (-0.27, 0.585)]
        panel = _prism_xz(profile, 0.004, f'car_side_window_{side}', color=None)
        k.move(panel, 0.0, sy * 0.157, 0.0)
        p.add(panel, 'glass', 1.0)
    wind = [(0.175947, 0.455463), (0.107226, 0.528216),
            (0.110864, 0.531652), (0.179585, 0.458899)]
    p.add(_prism_xz(wind, 0.26, 'car_windscreen', color=None), 'glass', 1.0)
    rear = [(-0.302074, 0.582835), (-0.352529, 0.520743),
            (-0.356410, 0.523896), (-0.305955, 0.585988)]
    p.add(_prism_xz(rear, 0.26, 'car_rear_window', color=None), 'glass', 0.96)

    # the wheels and their hubs
    for i, sx in enumerate((-1, 1)):
        for j, sy in enumerate((-1, 1)):
            side = 'left' if sx < 0 else 'right'
            wheel = k.cylinder(0.155, 0.11, pos=(0.0, 0.0, 0.0), segments=28,
                               name=f'car_wheel_{side}', color=None)
            k.rotate(wheel, 'x', -90.0 if sy > 0 else 90.0, pivot=(0, 0, 0))
            k.move(wheel, sx * 0.44, sy * 0.19, 0.155)
            p.add(wheel, 'rubber', 0.96 + 0.02 * (i + j))
            hub = k.cylinder(0.07, 0.02, pos=(0.0, 0.0, 0.0), segments=20,
                             name=f'car_hub_{side}', color=None)
            k.rotate(hub, 'x', -90.0 if sy > 0 else 90.0, pivot=(0, 0, 0))
            k.move(hub, sx * 0.44, sy * 0.30, 0.155)
            p.add(hub, 'metal', 1.0)

    # lamps, bumpers and mirrors
    for i, sy in enumerate((-1, 1)):
        side = 'left' if sy < 0 else 'right'
        lamp = k.cylinder(0.036, 0.03, pos=(0.0, 0.0, 0.0), segments=20,
                          name=f'car_headlight_{side}', color=None)
        k.rotate(lamp, 'y', 90.0, pivot=(0, 0, 0))
        k.move(lamp, 0.70, sy * 0.09, 0.260)
        p.add(lamp, 'metal', 1.0)
        p.add(k.box((0.0014, 0.05, 0.05), pos=(-0.7007, sy * 0.10, 0.250),
                    name=f'car_tail_light_{side}', color=None), 'paint', 0.78)
    p.add(k.bevel_box((0.05, 0.34, 0.040), bevel=0.010, pos=(0.725, 0.0, 0.175),
                       name='car_bumper_front', color=None), 'metal', 1.0)
    p.add(k.bevel_box((0.05, 0.34, 0.040), bevel=0.010, pos=(-0.725, 0.0, 0.175),
                       name='car_bumper_rear', color=None), 'metal', 0.94)
    for i, sy in enumerate((-1, 1)):
        side = 'left' if sy < 0 else 'right'
        p.add(k.bevel_box((0.03, 0.012, 0.03), bevel=0.005, pos=(0.15, sy * 0.161, 0.44),
                           name=f'car_mirror_{side}', color=None), 'metal', 0.92)

    # the roof rack
    for i, sy in enumerate((-1, 1)):
        side = 'left' if sy < 0 else 'right'
        p.add(k.box((0.27, 0.03, 0.025), pos=(-0.125, sy * 0.135, 0.61),
                    name=f'car_roof_rail_{side}', color=None), 'metal', 0.96)
    for i, x in enumerate((-0.20, -0.125, -0.05)):
        p.add(k.box((0.03, 0.22, 0.02), pos=(x, 0.0, 0.61),
                    name=f'car_roof_bar_{i + 1}', color=None), 'metal', 1.0)

    return _report(scene, p.count)


# -- 5. the block toy -----------------------------------------------------------------

def toy(scene, *, main=None, accent=None, rubber=None):
    """A playful block toy: a round robot built from blocks, with a face and a hat.

    Three colour zones (the feet, the body and the head) carry the identity,
    and the eyes, cheeks, mouth and buttons give it a face.
    """
    main = main or '#4f9dde'
    accent = accent or '#f25f5c'
    rubber = rubber or '#ffd166'

    p = _Parts(scene)
    p.material('main', 'toy_main', 'plastic', main)
    p.material('accent', 'toy_accent', 'plastic', accent)
    p.material('rubber', 'toy_rubber', 'rubber', rubber)

    # feet and the wide base
    for i, sx in enumerate((-1, 1)):
        side = 'left' if sx < 0 else 'right'
        p.add(k.bevel_box((0.07, 0.09, 0.025), bevel=0.008, pos=(sx * 0.09, 0.0, 0.0),
                           name=f'toy_foot_{side}', color=None), 'accent', 0.94 + 0.04 * i)
    p.add(k.bevel_box((0.26, 0.20, 0.045), bevel=0.012, pos=(0.0, 0.0, 0.025),
                       name='toy_base', color=None), 'accent', 1.0)
    p.add(k.bevel_box((0.16, 0.14, 0.12), bevel=0.012, pos=(0.0, 0.0, 0.07),
                       name='toy_body', color=None), 'main', 1.0)
    p.add(k.bevel_box((0.15, 0.13, 0.12), bevel=0.012, pos=(0.0, 0.0, 0.19),
                       name='toy_head', color=None), 'main', 0.95)

    # the face
    for i, sx in enumerate((-1, 1)):
        side = 'left' if sx < 0 else 'right'
        p.add(_tube_y(0.021, 0.012, (sx * 0.038, -0.065, 0.262),
                      f'toy_eye_{side}', sign=-1), 'rubber', 1.0)
        p.add(_tube_y(0.011, 0.010, (sx * 0.052, -0.065, 0.228),
                      f'toy_cheek_{side}', sign=-1), 'accent', 0.95)
    p.add(k.bevel_box((0.044, 0.008, 0.012), bevel=0.003, pos=(0.0, -0.069, 0.222),
                       name='toy_mouth', color=None), 'accent', 0.9)

    # buttons on the body and arms at its sides
    for i, z in enumerate((0.105, 0.130, 0.155)):
        p.add(_tube_y(0.010, 0.008, (0.0, -0.070, z), f'toy_button_{i + 1}', sign=-1),
              'rubber', 1.0)
    for i, sx in enumerate((-1, 1)):
        side = 'left' if sx < 0 else 'right'
        arm = k.cylinder(0.020, 0.035, pos=(0.0, 0.0, 0.0), segments=16,
                         name=f'toy_arm_{side}', color=None)
        k.rotate(arm, 'y', 90.0 if sx > 0 else -90.0, pivot=(0, 0, 0))
        k.move(arm, sx * 0.080, 0.0, 0.135)
        p.add(arm, 'accent', 1.0)
        tip = k.cylinder(0.026, 0.020, pos=(0.0, 0.0, 0.0), segments=16,
                         name=f'toy_hand_{side}', color=None)
        k.rotate(tip, 'y', 90.0 if sx > 0 else -90.0, pivot=(0, 0, 0))
        k.move(tip, sx * 0.115, 0.0, 0.135)
        p.add(tip, 'rubber', 0.96)

    # the hat, its antenna and the little ball on top
    p.add(k.cylinder(0.080, 0.010, pos=(0.0, 0.0, 0.31), segments=28,
                     name='toy_hat_brim', color=None), 'accent', 1.0)
    p.add(k.cylinder(0.050, 0.045, pos=(0.0, 0.0, 0.32), segments=24,
                     name='toy_hat_crown', color=None), 'main', 0.95)
    p.add(k.cylinder(0.005, 0.035, pos=(0.0, 0.0, 0.365), segments=12,
                     name='toy_antenna', color=None), 'accent', 1.0)
    p.add(k.cone(0.013, 0.024, pos=(0.0, 0.0, 0.40), segments=16,
                 name='toy_antenna_tip', color=None), 'rubber', 1.0)

    # a tail and two little toes
    p.add(_tube_y(0.018, 0.03, (0.0, 0.10, 0.048), 'toy_tail', sign=1), 'rubber', 0.95)
    for i, sx in enumerate((-1, 1)):
        side = 'left' if sx < 0 else 'right'
        p.add(_tube_y(0.012, 0.010, (sx * 0.03, -0.10, 0.048),
                      f'toy_toe_{side}', sign=-1), 'rubber', 0.95)

    return _report(scene, p.count)
