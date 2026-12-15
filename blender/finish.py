"""Blender side of spatial3d: build the scene a brief describes, render it and export it.

    blender -b --factory-startup --python finish.py -- brief.json

Prints one line starting with "RESULT " holding a JSON object. On failure it prints the traceback,
writes "ERROR: ..." to stderr and exits with code 2. Only bpy, numpy and the standard library are
used, so it runs in any Blender 4.2 or newer without installing anything.

The brief is written by the host engine (spatial3d.brief). Everything here follows it: objects
and their materials and textures, the world, the backdrop, lights and camera, skeletons, skins and
animation, the render settings and what to export.
"""
import json
import math
import os
import sys
import time
import traceback

import bpy
import numpy as np
from mathutils import Vector

SHARP_ANGLE = math.radians(40.0)


def note(message):
    print(f'[spatial3d] {message}', flush=True)


def rgb(value):
    """'#rrggbb' or an (r, g, b) sequence to three floats in 0..1 (sRGB)."""
    if isinstance(value, str):
        digits = value.strip().lstrip('#')
        return tuple(int(digits[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return tuple(float(x) for x in value)


def lin(value):
    """sRGB values (0..1) to the linear values Blender's node inputs take."""
    c = np.asarray(rgb(value), dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def tone(color, factor):
    """A colour scaled by a factor and kept inside the range a colour socket accepts."""
    return tuple(min(1.0, max(0.0, float(c) * factor)) for c in color)


def direction(azimuth, elevation):
    """Unit vector from azimuth (0 = in front, positive toward +x) and elevation in degrees."""
    az, el = math.radians(azimuth), math.radians(elevation)
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def look_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()


def new_collection(name):
    collection = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(collection)
    return collection


# -- meshes ---------------------------------------------------------------------------

def make_mesh(name, v, f):
    """A triangle mesh from an (N, 3) vertex array and an (M, 3) index array."""
    mesh = bpy.data.meshes.new(name)
    v = np.ascontiguousarray(v, dtype=np.float32)
    f = np.ascontiguousarray(f, dtype=np.int32)
    mesh.vertices.add(len(v))
    mesh.vertices.foreach_set('co', v.ravel())
    mesh.loops.add(len(f) * 3)
    mesh.loops.foreach_set('vertex_index', f.ravel())
    mesh.polygons.add(len(f))
    mesh.polygons.foreach_set('loop_start', np.arange(0, len(f) * 3, 3, dtype=np.int32))
    try:
        mesh.polygons.foreach_set('loop_total', np.full(len(f), 3, dtype=np.int32))
    except Exception:  # noqa: BLE001 - older versions derive loop_total from loop_start
        pass
    mesh.update(calc_edges=True)
    try:
        mesh.shade_smooth()
        mesh.set_sharp_from_angle(angle=SHARP_ANGLE)
    except Exception:  # noqa: BLE001 - fall back to per-face smoothing flags
        mesh.polygons.foreach_set('use_smooth', np.ones(len(f), dtype=bool))
    return mesh


def set_colors(mesh, colors, per_face):
    """Store colours as the 'Color' attribute (linear floats), per face corner or per vertex."""
    count = len(mesh.polygons) if per_face else len(mesh.vertices)
    if len(colors) != count:
        return False
    domain = 'CORNER' if per_face else 'POINT'
    attr = mesh.color_attributes.new('Color', 'FLOAT_COLOR', domain)
    size = len(attr.data)
    rgba = np.ones((size, 4), dtype=np.float32)
    rgba[:, :3] = np.repeat(colors, 3, axis=0) if per_face else colors
    attr.data.foreach_set('color', rgba.ravel())
    mesh.color_attributes.active_color = attr
    mesh.color_attributes.render_color_index = list(mesh.color_attributes).index(attr)
    return True


def add_box_uv(mesh, grain_axis, scale):
    """UVs that follow the surface on every side, with U along the grain axis.

    This is the mapping the exported model uses: it is the same box mapping the render material
    applies in the shader, without the blend between sides.
    """
    count = len(mesh.vertices)
    co = np.empty(count * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    loops = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get('vertex_index', loops)
    normals = np.empty(len(mesh.polygons) * 3, dtype=np.float32)
    mesh.polygons.foreach_get('normal', normals)
    side = np.repeat(np.argmax(np.abs(normals.reshape(-1, 3)), axis=1), 3)
    other = [axis for axis in (0, 1, 2) if axis != grain_axis]
    # The in-plane axis that is not the grain axis; on the end faces (side == grain axis) the larger one.
    v_axis = np.where(side == grain_axis, other[1], np.where(side == other[0], other[1], other[0]))
    u = co[loops, grain_axis]
    v = co[loops, v_axis]
    layer = mesh.uv_layers.new(name='UVMap')
    layer.data.foreach_set('uv', (np.stack([u, v], axis=1) * scale).astype(np.float32).ravel())


# -- materials -----------------------------------------------------------------------

def load_image(path, base, colorspace):
    full = path if os.path.isabs(path) else os.path.join(base, path)
    image = bpy.data.images.load(full, check_existing=True)
    try:
        image.colorspace_settings.name = colorspace
    except Exception:  # noqa: BLE001 - keep the default colour space
        pass
    return image


def set_input(node, name, value):
    if name in node.inputs:
        node.inputs[name].default_value = value


def _triplanar(nt, image, grain_axis, scale, non_color):
    """Nodes that sample a texture on all three sides of an object, with U along the grain axis.

    Returns (colour socket, height socket). Each side uses the two in-plane coordinates; the
    three samples are blended by how much the surface faces each axis, so curved surfaces have no
    hard seam.
    """
    nodes, links = nt.nodes, nt.links
    coord = nodes.new('ShaderNodeTexCoord')
    pos = nodes.new('ShaderNodeSeparateXYZ')
    nor = nodes.new('ShaderNodeSeparateXYZ')
    links.new(coord.outputs['Object'], pos.inputs['Vector'])
    links.new(coord.outputs['Normal'], nor.inputs['Vector'])
    weights = []
    for axis in range(3):
        absolute = nodes.new('ShaderNodeMath')
        absolute.operation = 'ABSOLUTE'
        links.new(nor.outputs[axis], absolute.inputs[0])
        power = nodes.new('ShaderNodeMath')
        power.operation = 'POWER'
        power.inputs[1].default_value = 6.0
        links.new(absolute.outputs[0], power.inputs[0])
        weights.append(power)
    total = nodes.new('ShaderNodeMath')
    total.operation = 'ADD'
    links.new(weights[0].outputs[0], total.inputs[0])
    links.new(weights[1].outputs[0], total.inputs[1])
    total2 = nodes.new('ShaderNodeMath')
    total2.operation = 'ADD'
    links.new(total.outputs[0], total2.inputs[0])
    links.new(weights[2].outputs[0], total2.inputs[1])

    results = []
    for side in range(3):
        plane = [axis for axis in (0, 1, 2) if axis != side]
        if grain_axis == side:
            # The end faces: no grain direction in the plane, so use both in-plane axes.
            u_axis, v_axis = plane[0], plane[1]
        else:
            u_axis = grain_axis
            v_axis = plane[1] if plane[0] == grain_axis else plane[0]
        vector = nodes.new('ShaderNodeCombineXYZ')
        for slot, axis in ((0, u_axis), (1, v_axis)):
            scaled = nodes.new('ShaderNodeMath')
            scaled.operation = 'MULTIPLY'
            scaled.inputs[1].default_value = scale
            links.new(pos.outputs[axis], scaled.inputs[0])
            links.new(scaled.outputs[0], vector.inputs[slot])
        texture = nodes.new('ShaderNodeTexImage')
        texture.image = image
        if non_color:
            texture.image.colorspace_settings.name = 'Non-Color'
        links.new(vector.outputs['Vector'], texture.inputs['Vector'])
        results.append(texture.outputs['Color'])
    # Blend: first the x and y sides, then z.
    fy = nodes.new('ShaderNodeMath')
    fy.operation = 'DIVIDE'
    links.new(weights[1].outputs[0], fy.inputs[0])
    links.new(total.outputs[0], fy.inputs[1])
    fz = nodes.new('ShaderNodeMath')
    fz.operation = 'DIVIDE'
    links.new(weights[2].outputs[0], fz.inputs[0])
    links.new(total2.outputs[0], fz.inputs[1])
    first = nodes.new('ShaderNodeMix')
    first.data_type = 'RGBA'
    links.new(fy.outputs[0], first.inputs[0])
    links.new(results[0], first.inputs[6])
    links.new(results[1], first.inputs[7])
    second = nodes.new('ShaderNodeMix')
    second.data_type = 'RGBA'
    links.new(fz.outputs[0], second.inputs[0])
    links.new(first.outputs[2], second.inputs[6])
    links.new(results[2], second.inputs[7])
    return second.outputs[2]


def _principled(nt, spec, radius):
    nodes, links = nt.nodes, nt.links
    output = nodes.new('ShaderNodeOutputMaterial')
    bsdf = nodes.new('ShaderNodeBsdfPrincipled')
    links.new(bsdf.outputs['BSDF'], output.inputs['Surface'])
    set_input(bsdf, 'Base Color', (*lin(spec['color']), 1.0))
    set_input(bsdf, 'Roughness', float(spec['roughness']))
    set_input(bsdf, 'Metallic', float(spec['metallic']))
    set_input(bsdf, 'IOR', float(spec['ior']))
    set_input(bsdf, 'Coat Weight', float(spec['coat']))
    set_input(bsdf, 'Coat Roughness', 0.06)
    set_input(bsdf, 'Sheen Weight', float(spec['sheen']))
    set_input(bsdf, 'Sheen Roughness', 0.5)
    set_input(bsdf, 'Sheen Tint', (*lin(spec['color']), 1.0))
    set_input(bsdf, 'Subsurface Weight', float(spec['subsurface']))
    set_input(bsdf, 'Subsurface Scale', 0.02 * radius)
    set_input(bsdf, 'Transmission Weight', float(spec['transmission']))
    if float(spec['emission']) > 0:
        set_input(bsdf, 'Emission Color', (*lin(spec.get('emission_color', spec['color'])), 1.0))
        set_input(bsdf, 'Emission Strength', float(spec['emission']))
    return bsdf, output


def _shadow_pass(nt, bsdf, output):
    """Let light through glass and water: shadow rays see a clear pane instead of an opaque one."""
    nodes, links = nt.nodes, nt.links
    light_path = nodes.new('ShaderNodeLightPath')
    transparent = nodes.new('ShaderNodeBsdfTransparent')
    mix = nodes.new('ShaderNodeMixShader')
    links.new(light_path.outputs['Is Shadow Ray'], mix.inputs['Fac'])
    links.new(bsdf.outputs['BSDF'], mix.inputs[1])
    links.new(transparent.outputs['BSDF'], mix.inputs[2])
    links.new(mix.outputs['Shader'], output.inputs['Surface'])


def build_render_material(name, spec, base, radius, grain_axis=0, use_colors=False):
    """The material Cycles renders: triplanar texture, bump, optional vertex colours."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    bsdf, output = _principled(nt, spec, radius)
    maps = spec.get('maps') or {}
    color_socket = None
    if maps.get('color'):
        image = load_image(maps['color'], base, 'sRGB')
        color_socket = _triplanar(nt, image, grain_axis, float(spec['scale']), False)
        if maps.get('height') and float(spec['bump']) > 0:
            height_socket = _triplanar(nt, load_image(maps['height'], base, 'Non-Color'), grain_axis,
                                       float(spec['scale']), True)
            bump = nt.nodes.new('ShaderNodeBump')
            bump.inputs['Strength'].default_value = 1.0
            bump.inputs['Distance'].default_value = max(1e-5, float(spec['bump']) * 0.01 * radius)
            nt.links.new(height_socket, bump.inputs['Height'])
            nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    elif spec['kind'] == 'water':
        noise = nt.nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = 6.0 * float(spec['scale']) / max(radius, 1e-6)
        noise.inputs['Detail'].default_value = 3.0
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = float(spec['bump']) or 0.2
        bump.inputs['Distance'].default_value = 0.02 * radius
        nt.links.new(noise.outputs['Factor'], bump.inputs['Height'])
        nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    if use_colors:
        attribute = nt.nodes.new('ShaderNodeVertexColor')
        attribute.layer_name = 'Color'
        multiply = nt.nodes.new('ShaderNodeMix')
        multiply.data_type = 'RGBA'
        multiply.blend_type = 'MULTIPLY'
        multiply.inputs[0].default_value = 1.0
        if color_socket is not None:
            nt.links.new(color_socket, multiply.inputs[6])
        else:
            multiply.inputs[6].default_value = (*lin(spec['color']), 1.0)
        nt.links.new(attribute.outputs['Color'], multiply.inputs[7])
        color_socket = multiply.outputs[2]
    if color_socket is not None:
        nt.links.new(color_socket, bsdf.inputs['Base Color'])
    if float(spec['transmission']) > 0.5:
        _shadow_pass(nt, bsdf, output)
    return mat


def _fade_with_distance(nt, socket, color, start, end):
    """Blend a texture toward a flat colour far from the camera, so a tiled ground does not shimmer."""
    nodes, links = nt.nodes, nt.links
    camera = nodes.new('ShaderNodeCameraData')
    reach = nodes.new('ShaderNodeMapRange')
    reach.clamp = True
    reach.inputs['From Min'].default_value = start
    reach.inputs['From Max'].default_value = end
    links.new(camera.outputs['View Distance'], reach.inputs['Value'])
    mix = nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    links.new(reach.outputs['Result'], mix.inputs[0])
    links.new(socket, mix.inputs[6])
    mix.inputs[7].default_value = (*lin(color), 1.0)
    return mix.outputs[2]


def _backdrop_gradient(nt, bsdf, color, low, high, peak):
    """Give a flat backdrop a soft vertical gradient instead of one even colour.

    The backdrop's own colour stays the mid tone: a little darker at the near edge of the
    sweep, about a fifth brighter in the band that sits behind the subject and a little darker
    again towards the top. The height comes from the object's own coordinates, so the gradient
    follows the sweep wherever the camera stands.
    """
    nodes, links = nt.nodes, nt.links
    coord = nodes.new('ShaderNodeTexCoord')
    split = nodes.new('ShaderNodeSeparateXYZ')
    links.new(coord.outputs['Object'], split.inputs['Vector'])
    reach = nodes.new('ShaderNodeMapRange')
    reach.clamp = True
    reach.inputs['From Min'].default_value = low
    reach.inputs['From Max'].default_value = high
    links.new(split.outputs['Z'], reach.inputs['Value'])
    ramp = nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation = 'EASE'
    base = tuple(lin(color))
    stops = ramp.color_ramp.elements
    stops[0].position = 0.0
    stops[0].color = (*tone(base, 0.94), 1.0)
    stops[1].position = peak
    stops[1].color = (*tone(base, 1.22), 1.0)
    top = stops.new(1.0)
    top.color = (*tone(base, 0.88), 1.0)
    links.new(reach.outputs['Result'], ramp.inputs['Factor'])
    links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])


def _backdrop_depth(kind, radius):
    """How far the backdrop stands behind the model, in scene units."""
    if kind == 'room':
        return 4.0 * radius
    return 5.0 * radius


def _backdrop_band(brief, radius, depth):
    """The height of the backdrop the camera sees, in scene units.

    The camera looks down at the model from far enough back to fit it, so of the backdrop only
    the band between the floor and the top of the frame ever reaches the picture. The gradient
    has to live inside that band, or it is spent on a part of the sweep nobody sees.
    """
    camera = brief['camera']
    scene = brief['scene']
    render = brief['render']
    aspect = max(1e-3, float(render['width']) / float(render['height']))
    half_fov = math.radians(float(camera.get('fov', 35))) / 2.0
    elevation = math.radians(float(camera.get('elevation', 10)))
    margin = max(1.0, float(camera.get('margin', 1.5)))
    target = Vector(camera['target']) if camera.get('target') else Vector(scene['center'])
    half = 0.5 * (np.asarray(scene['max'], dtype=np.float64) - np.asarray(scene['min'], dtype=np.float64))
    view = direction(float(camera['azimuth']), float(camera.get('elevation', 10)))
    forward = -view
    right = forward.cross(Vector((0.0, 0.0, 1.0)))
    right.normalize()
    tan_h = math.tan(half_fov)
    tan_v = tan_h / aspect
    # the distance the camera keeps, worked out over the model's box as build_camera does
    spread = float(half[0] * abs(right.x) + half[1] * abs(right.y))
    height = float(half[2])
    depth_model = float(half[0] * abs(forward.x) + half[1] * abs(forward.y) + half[2] * abs(forward.z))
    distance = max(spread / (tan_h / margin), height / (tan_v / margin)) + depth_model
    eye = float(target.z) + distance * math.sin(elevation)
    reach = distance * math.cos(elevation) + depth
    top = eye - reach * math.tan(elevation - math.atan(tan_v))
    return max(top, 0.15 * radius)


_EXPORT_MATERIALS = {}


def build_export_material(name, spec, base, use_colors=False):
    """The material the exported GLB carries: texture through UVs, or plain factors.

    One Blender material per name, colour and vertex-colour setting is shared by every object
    that uses it, so a model with twenty legs does not export twenty copies of the same material.
    """
    key = (name, tuple(round(float(c), 4) for c in (spec.get('color') or (1.0, 1.0, 1.0))), bool(use_colors))
    existing = _EXPORT_MATERIALS.get(key)
    if existing is not None:
        return existing
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    # The kind travels with the material, so a file that comes back keeps it.
    if spec.get('kind'):
        mat['spatial3d_kind'] = str(spec['kind'])
    nt = mat.node_tree
    nt.nodes.clear()
    bsdf, output = _principled(nt, spec, 1.0)
    maps = spec.get('maps') or {}
    if use_colors:
        set_input(bsdf, 'Base Color', (1.0, 1.0, 1.0, 1.0))
    elif maps.get('color'):
        texture = nt.nodes.new('ShaderNodeTexImage')
        texture.image = load_image(maps['color'], base, 'sRGB')
        nt.links.new(texture.outputs['Color'], bsdf.inputs['Base Color'])
    _EXPORT_MATERIALS[key] = mat
    return mat


# -- world, backdrop, lights, camera -----------------------------------------------------

def build_world(env):
    world = bpy.data.worlds.new('World')
    world.use_nodes = True
    nt = world.node_tree
    background = nt.nodes['Background']
    kind = env.get('kind', 'studio')
    if kind == 'sky':
        # A clear sky: light at the horizon, deeper overhead; warm at the horizon when the sun is low.
        # The ramp is tight: a camera that looks near the horizon sees only the first slice of the
        # sky, so the horizon colour has to carry a visible gradient on its own.
        low_sun = float(env.get('sun_elevation', 35)) < 25
        horizon = env.get('horizon', '#ffc887' if low_sun else '#bcd6f0')
        zenith = env.get('zenith', '#3f7fd0' if low_sun else '#3f7fd0')
        # For a world shader the generated coordinates are the direction of the ray that
        # reached it, so its Z is the sine of the angle above the horizon: 0 at the
        # horizon, 1 straight up. A camera that stands near the ground only sees the
        # first few degrees of sky, so the ramp spans that slice: the horizon colour
        # reads as a glow and the blue only appears well up.
        coord = nt.nodes.new('ShaderNodeTexCoord')
        split = nt.nodes.new('ShaderNodeSeparateXYZ')
        nt.links.new(coord.outputs['Generated'], split.inputs['Vector'])
        rise = nt.nodes.new('ShaderNodeMapRange')
        rise.clamp = True
        rise.inputs['From Min'].default_value = 0.0
        rise.inputs['From Max'].default_value = 0.09
        nt.links.new(split.outputs['Z'], rise.inputs['Value'])
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.interpolation = 'EASE'
        stops = ramp.color_ramp.elements
        stops[0].position = 0.0
        stops[0].color = (*lin(horizon), 1.0)
        stops[1].position = 1.0
        stops[1].color = (*lin(zenith), 1.0)
        nt.links.new(rise.outputs['Result'], ramp.inputs['Factor'])
        nt.links.new(ramp.outputs['Color'], background.inputs['Color'])
    elif kind in ('studio', 'interior'):
        # A soft sky above the model: the environment colour a little darker below and about a
        # fifth brighter above, so the top of the model catches ambient light and the underside
        # stays dark. The strength is the one the brief gives.
        base = tuple(lin(env.get('color', '#dfe4ea')))
        coord = nt.nodes.new('ShaderNodeTexCoord')
        split = nt.nodes.new('ShaderNodeSeparateXYZ')
        nt.links.new(coord.outputs['Generated'], split.inputs['Vector'])
        rise = nt.nodes.new('ShaderNodeMapRange')
        rise.clamp = True
        rise.inputs['From Min'].default_value = -0.4
        rise.inputs['From Max'].default_value = 0.4
        nt.links.new(split.outputs['Z'], rise.inputs['Value'])
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color = (*tone(base, 0.9), 1.0)
        ramp.color_ramp.elements[1].color = (*tone(base, 1.2), 1.0)
        nt.links.new(rise.outputs['Result'], ramp.inputs['Factor'])
        nt.links.new(ramp.outputs['Color'], background.inputs['Color'])
    else:
        background.inputs['Color'].default_value = (*lin(env.get('color', '#dfe4ea')), 1.0)
    background.inputs['Strength'].default_value = float(env.get('strength', 0.4))
    bpy.context.scene.world = world
    return world


def _strip(profile, half_width, name):
    """A surface swept from a (y, z) profile across x, facing up and toward -y."""
    verts, faces = [], []
    for y, z in profile:
        verts.append((-half_width, y, z))
        verts.append((half_width, y, z))
    for i in range(len(profile) - 1):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2
        faces.append((a, b, c, d))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))
    return mesh


def build_backdrop(brief, base, stage):
    """The floor, sweep, walls or ground the model stands on, turned to face the camera."""
    backdrop = brief['backdrop']
    scene = brief['scene']
    radius = float(scene['radius'])
    center = scene['center']
    azimuth = float(brief['camera']['azimuth'])
    materials = brief['materials']
    kind = backdrop['kind']
    made = []
    # The band of the backdrop the camera sees: the gradient has to live inside it.
    band = _backdrop_band(brief, radius, _backdrop_depth(kind, radius))

    def place(mesh, name, material_name, grain_axis=0):
        obj = bpy.data.objects.new(name, mesh)
        obj.location = (center[0], center[1], scene['ground'])
        obj.rotation_euler = (0.0, 0.0, math.radians(azimuth))
        stage.objects.link(obj)
        if material_name in materials:
            spec = materials[material_name]
            mat = build_render_material(f'{material_name}@render', spec, base, radius, grain_axis)
            if kind == 'ground' and spec.get('maps'):
                # The ground runs to the horizon: fade its texture into the flat colour with distance.
                nt = mat.node_tree
                bsdf = next(node for node in nt.nodes if node.bl_idname == 'ShaderNodeBsdfPrincipled')
                source = bsdf.inputs['Base Color'].links[0].from_socket
                faded = _fade_with_distance(nt, source, spec.get('fade') or spec['color'],
                                            8.0 * radius, 45.0 * radius)
                nt.links.new(faded, bsdf.inputs['Base Color'])
            elif kind in ('cyc', 'room') and not spec.get('maps'):
                # A sweep or a wall of one even colour: let the light fall off across it, so the
                # model reads against a backdrop with depth instead of a flat card.
                nt = mat.node_tree
                bsdf = next(node for node in nt.nodes if node.bl_idname == 'ShaderNodeBsdfPrincipled')
                _backdrop_gradient(nt, bsdf, spec['color'], 0.0, band, 0.45)
            mesh.materials.append(mat)
        made.append(obj)
        return obj

    if kind == 'cyc':
        depth, curve, height, front = 5.0 * radius, 1.5 * radius, 8.0 * radius, 14.0 * radius
        profile = [(-front, 0.0), (depth - curve, 0.0)]
        for i in range(1, 17):
            t = math.radians(90.0 * i / 16)
            profile.append((depth - curve + curve * math.sin(t), curve - curve * math.cos(t)))
        profile.append((depth, height))
        place(_strip(profile, 16.0 * radius, 'Backdrop'), 'Backdrop', 'backdrop')
    elif kind == 'room':
        far, side, height = 4.0 * radius, 2.4 * radius, 5.0 * radius
        floor = _strip([(-14.0 * radius, 0.0), (far, 0.0)], 14.0 * radius, 'Floor')
        place(floor, 'Floor', 'backdrop_floor', grain_axis=1)
        back = _strip([(far, 0.0), (far, height)], 14.0 * radius, 'WallBack')
        place(back, 'WallBack', 'backdrop_wall')
        # The side wall stands at x = side and faces the room.
        verts = [(side, -14.0 * radius, 0.0), (side, far, 0.0), (side, far, height), (side, -14.0 * radius, height)]
        mesh = bpy.data.meshes.new('WallSide')
        mesh.from_pydata(verts, [], [(0, 3, 2, 1)])
        mesh.update()
        place(mesh, 'WallSide', 'backdrop_wall')
    elif kind == 'ground':
        size = 3000.0 * radius
        mesh = _strip([(-size, 0.0), (size, 0.0)], size, 'Ground')
        place(mesh, 'Ground', 'backdrop_ground')
    return made


def build_lights(brief, stage):
    scene = brief['scene']
    radius = float(scene['radius'])
    target = Vector(scene['center'])
    made = []
    for i, light in enumerate(brief['lights']):
        kind = light.get('type', 'AREA')
        data = bpy.data.lights.new(f'{light.get("role", "light")}{i}', kind)
        data.color = tuple(float(x) for x in lin(light.get('color', '#ffffff')))
        obj = bpy.data.objects.new(data.name, data)
        if kind == 'SUN':
            data.energy = float(light.get('energy', 3.0))
            data.angle = math.radians(float(light.get('angle', 2.0)))
            obj.location = target + direction(light['azimuth'], light['elevation']) * 4.0 * radius
        else:
            data.shape = 'DISK'
            data.size = max(1e-4, float(light.get('size', 1.0)) * radius)
            data.energy = float(light.get('energy', 500.0)) * radius * radius
            obj.location = target + direction(light['azimuth'], light['elevation']) * 2.5 * radius
        look_at(obj, target)
        stage.objects.link(obj)
        made.append(obj)
    return made


def build_camera(brief, points):
    """A camera that frames every vertex, from the azimuth and elevation the brief gives."""
    scene = brief['scene']
    radius = float(scene['radius'])
    spec = brief['camera']
    target = Vector(spec['target']) if spec.get('target') else Vector(scene['center'])
    data = bpy.data.cameras.new('Camera')
    data.sensor_width = 36.0
    data.lens = 18.0 / math.tan(math.radians(float(spec.get('fov', 35))) / 2.0)
    render = brief['render']
    aspect = float(render['width']) / float(render['height'])
    tan_h = 18.0 / data.lens
    tan_v = tan_h / aspect
    margin = max(1.0, float(spec.get('margin', 1.5)))
    view = direction(spec['azimuth'], spec['elevation'])  # from the target toward the camera
    forward = -view
    right = forward.cross(Vector((0.0, 0.0, 1.0)))
    right.normalize()
    up = right.cross(forward)
    relative = points - np.array(target, dtype=np.float64)
    x = relative @ np.array(right)
    y = relative @ np.array(up)
    depth = relative @ np.array(forward)
    # A point at lateral offset x and depth b along the view fits when distance >= |x| / tan + b.
    distance = float(np.max(np.maximum(np.abs(x) / (tan_h / margin), np.abs(y) / (tan_v / margin)) + depth))
    distance = max(distance, 1e-3)
    cam = bpy.data.objects.new('Camera', data)
    cam.location = target + view * distance
    look_at(cam, target)
    data.clip_start = max(1e-4, 0.01 * distance)
    data.clip_end = distance * 400.0 + 4000.0 * radius
    blur = float(spec.get('blur', 0.0))
    if blur > 0:
        data.dof.use_dof = True
        data.dof.focus_distance = distance
        # Aperture that gives a blur circle of blur percent of the sensor width for a far background.
        coc_mm = blur / 100.0 * data.sensor_width
        fstop = data.lens ** 2 / max(distance * 1000.0 * coc_mm, 1e-6)
        data.dof.aperture_fstop = min(32.0, max(1.4, fstop))
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


# -- skeleton and animation ---------------------------------------------------------------

def build_rigs(brief, model):
    made = {}
    for rig in brief['rigs']:
        armature = bpy.data.armatures.new(rig['name'])
        obj = bpy.data.objects.new(rig['name'], armature)
        model.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode='EDIT')
        for bone in rig['bones']:
            entry = armature.edit_bones.new(bone['name'])
            entry.head = bone['head']
            entry.tail = bone['tail']
            entry.roll = float(bone.get('roll', 0.0))
            if bone.get('parent'):
                entry.parent = armature.edit_bones[bone['parent']]
                entry.use_connect = False
        bpy.ops.object.mode_set(mode='OBJECT')
        made[rig['name']] = obj
    return made


def build_skins(brief, data, objects, rigs):
    for skin in brief['skins']:
        obj = objects[skin['object']]['obj']
        armature = rigs[skin['rig']]
        names = [bone.name for bone in armature.data.bones]
        indices = np.asarray(data[skin['indices']], dtype=np.int64)
        weights = np.asarray(data[skin['weights']], dtype=np.float64)
        for slot, name in enumerate(names):
            group = obj.vertex_groups.new(name=name)
            rows = np.nonzero((indices == slot) & (weights > 0))
            for vertex, weight in zip(rows[0].tolist(), weights[rows].tolist()):
                group.add([vertex], weight, 'REPLACE')
        modifier = obj.modifiers.new('Armature', 'ARMATURE')
        modifier.object = armature
        obj.parent = armature


def build_animations(brief, objects, rigs):
    scene = bpy.context.scene
    tracks = brief['animations']
    if not tracks:
        return
    edit = bpy.context.preferences.edit
    for track in tracks:
        try:
            edit.keyframe_new_interpolation_type = 'LINEAR' if track.get('interpolation') == 'linear' else 'BEZIER'
        except Exception:  # noqa: BLE001 - keep the default interpolation
            pass
        if 'object' in track:
            obj = objects[track['object']]
            rest = Vector(obj.location)
            target = obj
        else:
            target = rigs[track['rig']].pose.bones[track['bone']]
            target.rotation_mode = 'XYZ'
            rest = Vector((0.0, 0.0, 0.0))
        channel = track['channel']
        for key in track['keys']:
            value = key['value']
            if channel == 'rotation':
                target.rotation_euler = value
                target.keyframe_insert('rotation_euler', frame=key['frame'])
            elif channel == 'location':
                target.location = rest + Vector(value)
                target.keyframe_insert('location', frame=key['frame'])
            else:
                target.scale = value
                target.keyframe_insert('scale', frame=key['frame'])
    if brief.get('frame_range'):
        scene.frame_start, scene.frame_end = brief['frame_range']


# -- render and export ----------------------------------------------------------------------

def pick_device(scene):
    """Cycles on the GPU when one is there, otherwise on the CPU."""
    scene.render.engine = 'CYCLES'
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
    except Exception:  # noqa: BLE001 - Cycles is always bundled, but stay safe
        return 'CPU'
    for kind in ('OPTIX', 'CUDA', 'HIP', 'ONEAPI', 'METAL'):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(device.type == kind for device in prefs.devices):
                for device in prefs.devices:
                    device.use = device.type == kind
                scene.cycles.device = 'GPU'
                return kind
        except Exception:  # noqa: BLE001 - this backend is not available here
            continue
    try:
        prefs.compute_device_type = 'NONE'
    except Exception:  # noqa: BLE001
        pass
    scene.cycles.device = 'CPU'
    return 'CPU'


def setup_render(brief):
    scene = bpy.context.scene
    render = brief['render']
    device = pick_device(scene)
    cycles = scene.cycles
    cycles.samples = int(render['samples'])
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.02
    cycles.use_denoising = True
    for denoiser in ('OPENIMAGEDENOISE', 'OPTIX'):
        try:
            cycles.denoiser = denoiser
            break
        except Exception:  # noqa: BLE001 - try the next denoiser
            continue
    cycles.max_bounces = 8
    cycles.diffuse_bounces = 3
    cycles.glossy_bounces = 4
    cycles.transmission_bounces = 8
    cycles.caustics_reflective = False
    cycles.caustics_refractive = False
    cycles.sample_clamp_indirect = 8.0
    scene.render.resolution_x = int(render['width'])
    scene.render.resolution_y = int(render['height'])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.use_persistent_data = True
    scene.render.threads_mode = 'AUTO'
    style = brief.get('style_render') or {}
    try:
        scene.view_settings.view_transform = 'AgX'
        scene.view_settings.look = style.get('look', 'AgX - Base Contrast')
    except Exception:  # noqa: BLE001 - this version names its looks differently
        scene.view_settings.view_transform = 'Standard'
    scene.view_settings.exposure = float(style.get('exposure', 0.0))
    return device


def render_frames(brief, base, backdrop=()):
    scene = bpy.context.scene
    render = brief['render']
    target = float((brief.get('style_render') or {}).get('target', 0.0))
    wanted = [int(f) for f in render['frames']] or spread_frames(brief.get('frame_range'))
    frames = []
    for frame in wanted:
        scene.frame_set(int(frame))
        if len(frames) == 0 and target > 0:
            shift = auto_exposure(scene, base, target, backdrop)
            note(f'exposure adjusted by {shift:+.2f} stops to bring the subject to a brightness of {target}')
        path = os.path.join(base, f'{render.get("out", "beauty_raw")}_{int(frame):04d}.png')
        scene.render.filepath = path
        started = time.time()
        bpy.ops.render.render(write_still=True)
        frames.append({'frame': int(frame), 'path': path, 'seconds': round(time.time() - started, 2)})
        note(f'rendered frame {frame} in {frames[-1]["seconds"]} s')
    return frames


def spread_frames(frame_range):
    """Four evenly spaced frames across an animation, or the first frame when there is none."""
    if frame_range and int(frame_range[1]) > int(frame_range[0]):
        start, end = int(frame_range[0]), int(frame_range[1])
        return sorted({int(round(start + (end - start) * i / 3)) for i in range(4)})
    return [1]


def measure_brightness(path):
    """Mean display brightness (0..1) of what a PNG shows, read through Blender's image API."""
    image = bpy.data.images.load(path, check_existing=False)
    width, height = image.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    rgb = pixels.reshape(-1, 4)[:, :3]
    if len(rgb) == 0:
        return 0.0
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    lit = luma[luma > 0.03]
    return float(lit.mean()) if len(lit) else 0.0


def auto_exposure(scene, base, target, backdrop=()):
    """Render a small probe of the subject alone, then shift the exposure so it is neither washed
    out nor murky. The backdrop is left out of the probe: a dark or bright floor must not decide
    how the subject is exposed."""
    render, cycles = scene.render, scene.cycles
    keep = (render.resolution_percentage, cycles.samples, render.filepath)
    probe = os.path.join(base, 'exposure_probe.png')
    hidden = [obj for obj in backdrop if not obj.hide_render]
    for obj in hidden:
        obj.hide_render = True
    try:
        render.resolution_percentage = 25
        cycles.samples = 24
        render.filepath = probe
        bpy.ops.render.render(write_still=True)
        mean = measure_brightness(probe)
    except Exception as error:  # noqa: BLE001 - a failed probe must not stop the render
        note(f'exposure probe failed: {error}')
        mean = 0.0
    finally:
        render.resolution_percentage, cycles.samples, render.filepath = keep
        for obj in hidden:
            obj.hide_render = False
        if os.path.exists(probe):
            os.remove(probe)
    if mean <= 1e-4:
        return 0.0
    # Display brightness rises with roughly the cube root of the light, so a ratio of means is
    # worth about 1.8 stops per doubling.
    shift = float(np.clip(1.8 * math.log2(target / mean), -2.5, 3.0))
    scene.view_settings.exposure += shift
    return shift


def export_all(brief, base, objects, rigs, stage):
    """Save the .blend with the render materials, then export a GLB with portable materials."""
    exports = brief.get('exports') or {}
    result = {'glb': None, 'blend': None}
    if exports.get('blend'):
        try:
            bpy.ops.file.pack_all()
        except Exception:  # noqa: BLE001 - packing is a convenience
            pass
        bpy.ops.wm.save_as_mainfile(filepath=exports['blend'], check_existing=False, compress=True)
        result['blend'] = exports['blend']
    if exports.get('glb'):
        view_layer = bpy.context.view_layer
        for obj in view_layer.objects:
            obj.select_set(False)
        chosen = [item['obj'] for item in objects.values()] + list(rigs.values()) + list(stage)
        swap = []
        for item in objects.values():
            if item.get('native'):
                continue
            obj = item
            spec = obj['spec']
            mesh = obj['obj'].data
            has_colors = len(mesh.color_attributes) > 0
            material = build_export_material(f'{spec["name"]}@export', spec, base, has_colors)
            swap.append((mesh, list(mesh.materials), material))
            mesh.materials.clear()
            mesh.materials.append(material)
            add_box_uv(mesh, obj['grain_axis'], float(spec['scale']))
        for obj in chosen:
            obj.select_set(True)
        options = {'filepath': exports['glb'], 'export_format': 'GLB', 'use_selection': True,
                   'export_apply': False, 'export_yup': True, 'export_materials': 'EXPORT',
                   'export_image_format': 'AUTO', 'export_cameras': True, 'export_lights': True,
                   'export_skins': True, 'export_animations': True, 'export_extras': True}
        names = {p.identifier for p in bpy.ops.export_scene.gltf.get_rna_type().properties}
        if 'export_vertex_color' in names:
            options['export_vertex_color'] = 'ACTIVE'
        if 'export_active_vertex_color_when_no_material' in names:
            options['export_active_vertex_color_when_no_material'] = True
        bpy.ops.export_scene.gltf(**{k: v for k, v in options.items() if k in names or k == 'filepath'})
        result['glb'] = exports['glb']
        for mesh, original, _material in swap:
            mesh.materials.clear()
            for material in original:
                mesh.materials.append(material)
    return result


# -- main -----------------------------------------------------------------------------------

def build_objects(brief, data, base, model):
    radius = float(brief['scene']['radius'])
    override = brief.get('override_material')
    materials = brief['materials']
    objects, points = {}, []
    for entry in brief['objects']:
        v = np.asarray(data[entry['v']], dtype=np.float32)
        f = np.asarray(data[entry['f']], dtype=np.int32)
        origin = np.asarray(entry['origin'], dtype=np.float32)
        mesh = make_mesh(entry['name'], v - origin, f)
        obj = bpy.data.objects.new(entry['name'], mesh)
        obj.location = tuple(float(x) for x in origin)
        model.objects.link(obj)
        has_colors = False
        if entry.get('face_colors'):
            has_colors = set_colors(mesh, np.asarray(data[entry['face_colors']]), True)
        elif entry.get('vertex_colors'):
            has_colors = set_colors(mesh, np.asarray(data[entry['vertex_colors']]), False)
        if override and override in materials:
            spec = materials[override]
            mesh.materials.append(build_render_material(f'{override}@render', spec, base, radius))
            grain_axis = 0
        else:
            spec = materials[entry['material']]
            grain_axis = int(entry.get('grain_axis', 0))
            mesh.materials.append(build_render_material(f'{spec["name"]}@render', spec, base, radius, grain_axis, has_colors))
        objects[entry['name']] = {'obj': obj, 'spec': spec, 'grain_axis': grain_axis}
        if not entry.get('staging'):
            points.append(v)
    if not points:
        points = [np.asarray(data[entry['v']], dtype=np.float32) for entry in brief['objects']]
    all_points = np.vstack(points) if points else np.zeros((1, 3))
    if len(all_points) > 20000:
        all_points = all_points[np.linspace(0, len(all_points) - 1, 20000).astype(np.int64)]
    return objects, all_points


def import_model(path, model):
    """Import a file with Blender's own importer, keeping its materials, skeletons and animation."""
    before = set(bpy.data.objects)
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.glb', '.gltf'):
        options = {'filepath': path}
        names = {p.identifier for p in bpy.ops.import_scene.gltf.get_rna_type().properties}
        if 'disable_bone_shape' in names:
            options['disable_bone_shape'] = True
        bpy.ops.import_scene.gltf(**options)
    elif ext == '.obj':
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == '.fbx':
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        raise RuntimeError(f'Blender cannot import "{ext}" files here')
    new = [obj for obj in bpy.data.objects if obj not in before]
    # The importer adds helper meshes that are not part of the model: a shape for drawing the bones
    # sits in a collection it marks as not for export. Left alone it would be framed, rendered and exported.
    helpers = {pb.custom_shape for obj in new if obj.type == 'ARMATURE' for pb in obj.pose.bones if pb.custom_shape}
    helpers |= {obj for obj in new if obj.type == 'MESH'
                and any('not_exported' in c.name.lower() for c in obj.users_collection)}
    for obj in helpers:
        bpy.data.objects.remove(obj, do_unlink=True)
    new = [obj for obj in new if obj not in helpers]
    if not any(obj.type == 'MESH' for obj in new):
        raise RuntimeError(f'{os.path.basename(path)} holds no mesh that Blender can import')
    objects = {}
    for obj in new:
        for collection in list(obj.users_collection):
            collection.objects.unlink(obj)
        if obj.type in ('LIGHT', 'CAMERA'):
            # The staged lights and camera replace the ones in the file.
            bpy.data.objects.remove(obj)
            continue
        if obj.type == 'EMPTY' and not obj.children and obj.animation_data is None:
            # A placeholder the importer leaves for a light it could not rebuild: nothing to show or export.
            bpy.data.objects.remove(obj)
            continue
        model.objects.link(obj)
        if obj.type == 'MESH':
            objects[obj.name] = {'obj': obj, 'native': True}
    bpy.context.view_layer.update()
    points = []
    for item in objects.values():
        obj = item['obj']
        count = len(obj.data.vertices)
        if count == 0:
            continue
        co = np.empty(count * 3, dtype=np.float32)
        obj.data.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        if count > 20000:
            co = co[np.linspace(0, count - 1, 20000).astype(np.int64)]
        world = np.array(obj.matrix_world, dtype=np.float64)
        points.append(co @ world[:3, :3].T + world[:3, 3])
    starts, ends = [], []
    for action in bpy.data.actions:
        try:
            first, last = action.frame_range
            starts.append(first)
            ends.append(last)
        except Exception:  # noqa: BLE001 - no readable range on this action
            continue
    frame_range = [int(min(starts)), int(max(ends))] if starts else None
    return objects, np.vstack(points), frame_range


def apply_import_overrides(brief, objects, base, radius):
    """Replace materials on an imported model where the brief asks for it, and clay for a white model."""
    materials = brief['materials']
    wanted = list((brief.get('import') or {}).get('overrides') or [])
    if brief.get('override_material') and brief['override_material'] in materials:
        # Last wins, as when the model is built from a script: a white model is clay everywhere.
        wanted.append({'object': None, 'material': None, 'spec': brief['override_material'], 'color': True})
    for override in wanted:
        spec = materials[override['spec']]
        for name, item in objects.items():
            obj = item['obj']
            if override.get('object') and override['object'] != name:
                continue
            if override.get('material') and override['material'] not in [m.name for m in obj.data.materials if m]:
                continue
            color = spec['color']
            if not override.get('color'):
                # No colour given: keep the plain colour the object already had.
                current = next((m for m in obj.data.materials if m and m.use_nodes), None)
                node = next((n for n in current.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None) if current else None
                if node is not None and not node.inputs['Base Color'].is_linked:
                    color = [float(x) for x in node.inputs['Base Color'].default_value[:3]]
            mat = build_render_material(f'{spec["name"]}@render', {**spec, 'color': color}, base, radius)
            obj.data.materials.clear()
            obj.data.materials.append(mat)
            item.update({'native': False, 'spec': {**spec, 'color': color}, 'grain_axis': 0})


def main():
    argv = sys.argv[sys.argv.index('--') + 1:]
    if not argv:
        raise RuntimeError('usage: blender -b --python finish.py -- brief.json')
    brief_path = os.path.abspath(argv[0])
    base = os.path.dirname(brief_path)
    with open(brief_path, 'r', encoding='utf-8') as handle:
        brief = json.load(handle)
    if brief.get('version') != 1:
        raise RuntimeError(f'this Blender stage reads brief version 1, the file says {brief.get("version")!r}')
    started = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    model = new_collection('Model')
    stage = new_collection('Stage')
    radius = float(brief['scene']['radius'])
    build_world(brief['environment'])
    data = np.load(os.path.join(base, brief['geometry'])) if brief.get('geometry') else None
    try:
        if brief.get('import'):
            objects, points, frame_range = import_model(brief['import']['path'], model)
            apply_import_overrides(brief, objects, base, radius)
            brief['frame_range'] = frame_range
            rigs = {obj.name: obj for obj in model.objects if obj.type == 'ARMATURE'}
        else:
            objects, points = build_objects(brief, data, base, model)
            rigs = build_rigs(brief, model)
            build_skins(brief, data, objects, rigs)
            build_animations(brief, objects, rigs)
        staged = build_backdrop(brief, base, stage)
        camera = build_camera(brief, points)
        lights = build_lights(brief, stage)
        # Lights and camera travel with the model in the GLB; the backdrop stays behind.
        export_stage = lights + [camera]
        device = setup_render(brief)
        frames = render_frames(brief, base, staged)
        exports = export_all(brief, base, objects, rigs, export_stage)
    finally:
        if data is not None:
            data.close()
    triangles = sum(entry['triangles'] for entry in brief['objects']) or sum(
        len(item['obj'].data.polygons) for item in objects.values())
    note(f'finished in {time.time() - started:.1f} s')
    print('RESULT ' + json.dumps({
        'blender': bpy.app.version_string, 'engine': scene.render.engine, 'device': device,
        'objects': len(objects), 'triangles': int(triangles), 'backdrop': len(staged),
        'frames': frames, 'glb': exports['glb'], 'blend': exports['blend'],
        'seconds': round(time.time() - started, 2)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:  # noqa: BLE001 - the plugin shows the message to the model
        traceback.print_exc()
        sys.stderr.write(f'ERROR: {error}\n')
        sys.stderr.flush()
        sys.exit(2)
