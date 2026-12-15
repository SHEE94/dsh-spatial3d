"""Routing pipes and cables between two ports through empty space.

A wire is where numbers usually go wrong: a hand-written polyline looks right in the
script and then runs through the housing, misses the connector by a hand's width, or
bends tighter than the cable allows. This module lays a wire out the way a harness is
laid out in a real machine:

  * every connection starts and ends at a **port** - a point on a surface plus the
    direction the pipe leaves it;
  * the pipe leaves each port along its own direction for a short straight lead;
  * a search finds the way between the two leads through space that keeps a clearance
    from every other part, charging for every bend so it prefers the fewest elbows;
  * the result can be checked (``check_path``) and turned into a solid tube with
    sockets at both ends (``wire``), and ``connect`` does all three in one call.

``route`` returns the points of the path; ``check_path`` says whether a path of a
given radius clips anything; ``wire`` builds the tube; ``connect`` is the one call most
builders need.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from . import kit as k

__all__ = ['Port', 'route', 'check_path', 'wire', 'connect', 'obstacles_from']


class Port:
    """A connector: where a pipe leaves a surface, and which way it points out.

    ``position`` is the point on the surface, ``direction`` the outward normal there
    (any length - it is normalised), ``radius`` the pipe radius that fits it.
    """

    def __init__(self, position, direction, radius: float = 0.03):
        self.position = np.asarray(position, dtype=np.float64)
        self.direction = np.asarray(direction, dtype=np.float64)
        length = float(np.linalg.norm(self.direction))
        if length < 1e-9:
            raise ValueError('a port needs a direction to point out of the surface')
        self.direction = self.direction / length
        self.radius = float(radius)

    def at(self, distance: float):
        return self.position + self.direction * distance

    def __repr__(self):
        return (f'Port({[round(float(v), 3) for v in self.position]} -> '
                f'{[round(float(v), 3) for v in self.direction]})')


def obstacles_from(meshes, exclude=()):
    """Axis-aligned boxes of the parts a route has to keep clear of.

    ``meshes`` is a list of meshes (as ``split_scene`` returns) or a kit Scene.
    Names in ``exclude`` are left out, which is how a port's own housing is skipped so
    the lead can leave it.
    """
    if not isinstance(meshes, (list, tuple)):
        from .brief import split_scene
        meshes, _rest = split_scene(meshes)
    excluded = set(exclude or ())
    boxes = []
    for mesh in meshes:
        if mesh.name in excluded:
            continue
        lo = mesh.v.min(axis=0)
        hi = mesh.v.max(axis=0)
        boxes.append((np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)))
    return boxes


def _inflate(boxes, amount):
    return [(lo - amount, hi + amount) for lo, hi in boxes]


def _inside(point, boxes):
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    for lo, hi in boxes:
        if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and lo[2] <= z <= hi[2]:
            return True
    return False


_DIRECTIONS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def route(start, start_dir, end, end_dir, obstacles=(), radius: float = 0.03,
          clearance: float = 0.04, lead: float | None = None, bend: float | None = None,
          step: float | None = None, turn_cost: float = 1.5, max_cells: int = 120000,
          floor: float | None = None):
    """Find a path from one port to another that keeps clear of everything.

    ``start``/``end`` are points, ``start_dir``/``end_dir`` the outward direction at
    each; ``obstacles`` are ``(lo, hi)`` boxes (see ``obstacles_from``). The path
    leaves each port along its direction for ``lead``, then searches a grid for the way
    between the two leads through space that is at least ``radius + clearance`` from
    every box. A turn costs ``turn_cost`` times its length, so the path takes the
    fewest elbows it can.

    Returns ``{'points': [...], 'length': float, 'bends': int, 'blocked': bool}``;
    ``points`` is the polyline from the start port to the end port.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    sdir = np.asarray(start_dir, dtype=np.float64)
    edir = np.asarray(end_dir, dtype=np.float64)
    sdir = sdir / max(float(np.linalg.norm(sdir)), 1e-12)
    edir = edir / max(float(np.linalg.norm(edir)), 1e-12)

    if lead is None:
        lead = max(3.0 * clearance, 0.02)
    if bend is None:
        bend = None

    s1 = start + sdir * lead
    e1 = end + edir * lead

    blocked_boxes = _inflate(list(obstacles), float(radius) + float(clearance))
    lo = np.minimum(s1, e1)
    hi = np.maximum(s1, e1)
    # Anything standing between the two ports has to be inside the search box too, or
    # the search would have nowhere to go around it.
    for blo, bhi in obstacles:
        if np.all(blo <= hi) and np.all(bhi >= lo):
            lo = np.minimum(lo, blo)
            hi = np.maximum(hi, bhi)
    margin = max(float(lead) * 2.0, float(clearance) * 4.0)
    lo = lo - margin
    hi = hi + margin
    extent = hi - lo
    if step is None:
        step = max(float(np.max(extent)) / 28.0, float(radius) * 0.75, 1e-4)
    # keep the search bounded: coarsen the step if the box is too big for the budget
    counts = np.maximum(np.ceil(extent / step).astype(int) + 1, 2)
    while int(np.prod(counts)) > max_cells:
        step *= 1.25
        counts = np.maximum(np.ceil(extent / step).astype(int) + 1, 2)
    nx, ny, nz = int(counts[0]), int(counts[1]), int(counts[2])

    def centre(ix, iy, iz):
        return np.array([lo[0] + ix * step, lo[1] + iy * step, lo[2] + iz * step])

    def index(point):
        return tuple(int(np.clip(round((point[a] - lo[a]) / step), 0, counts[a] - 1)) for a in range(3))

    def is_blocked(point):
        if floor is not None and float(point[2]) < float(floor) + float(radius) + float(clearance):
            return True
        return _inside(point, blocked_boxes)

    start_idx = index(s1)
    goal_idx = index(e1)
    if is_blocked(centre(*start_idx)) or is_blocked(centre(*goal_idx)):
        return {'points': [start.tolist(), s1.tolist(), e1.tolist(), end.tolist()],
                'length': float(np.linalg.norm(e1 - s1) + 2 * lead), 'bends': 0, 'blocked': True}

    def heuristic(node):
        return (abs(node[0] - goal_idx[0]) + abs(node[1] - goal_idx[1]) + abs(node[2] - goal_idx[2])) * step

    # State: (ix, iy, iz, direction index). Direction is part of the state so a turn can
    # be charged for; a route that bends is longer than one that goes straight.
    start_node = (start_idx[0], start_idx[1], start_idx[2], -1)
    best = {start_node: 0.0}
    came = {}
    frontier = [(heuristic(start_idx), 0.0, start_node)]
    found = None
    while frontier:
        _f, cost, node = heapq.heappop(frontier)
        if best.get(node, float('inf')) < cost - 1e-12:
            continue
        ix, iy, iz, direction = node
        if (ix, iy, iz) == goal_idx:
            found = node
            break
        for d_index, (dx, dy, dz) in enumerate(_DIRECTIONS):
            jx, jy, jz = ix + dx, iy + dy, iz + dz
            if not (0 <= jx < nx and 0 <= jy < ny and 0 <= jz < nz):
                continue
            if is_blocked(centre(jx, jy, jz)):
                continue
            turn = 0.0 if direction in (-1, d_index) else step * turn_cost
            new_cost = cost + step + turn
            new_node = (jx, jy, jz, d_index)
            if new_cost < best.get(new_node, float('inf')) - 1e-12:
                best[new_node] = new_cost
                came[new_node] = node
                heapq.heappush(frontier, (new_cost + heuristic((jx, jy, jz)), new_cost, new_node))

    if found is None:
        return {'points': [start.tolist(), s1.tolist(), e1.tolist(), end.tolist()],
                'length': float(np.linalg.norm(e1 - s1) + 2 * lead), 'bends': 0, 'blocked': True}

    chain = [found]
    while chain[-1] in came:
        chain.append(came[chain[-1]])
    chain.reverse()
    grid_points = [centre(node[0], node[1], node[2]).tolist() for node in chain]
    # The first and last segments have to run exactly along the port direction; the
    # grid node nearest a port is up to half a cell off to the side.
    raw = [start.tolist(), s1.tolist()] + grid_points + [e1.tolist(), end.tolist()]

    points = _simplify(raw)
    if bend:
        points = _chamfer(points, bend)
    length = sum(float(np.linalg.norm(np.asarray(points[i + 1]) - np.asarray(points[i])))
                 for i in range(len(points) - 1))
    return {'points': points, 'length': round(length, 6), 'bends': max(0, len(points) - 2),
            'blocked': False}


def _simplify(points, eps: float = 1e-6):
    """Drop the points that sit in the middle of a straight run."""
    out: list[list[float]] = []
    for p in points:
        p = [float(v) for v in p]
        if out and float(np.linalg.norm(np.asarray(p) - np.asarray(out[-1]))) < eps:
            continue
        out.append(p)
    i = 1
    while i < len(out) - 1:
        a = np.asarray(out[i - 1])
        b = np.asarray(out[i])
        c = np.asarray(out[i + 1])
        ab = b - a
        bc = c - b
        cross = float(np.linalg.norm(np.cross(ab, bc)))
        if cross < eps * max(1.0, float(np.linalg.norm(ab))):
            out.pop(i)
        else:
            i += 1
    return out


def _chamfer(points, bend: float):
    """Cut each corner back by up to ``bend`` so the tube reads as a bent pipe."""
    if len(points) < 3 or bend <= 0:
        return points
    result = [points[0]]
    for i in range(1, len(points) - 1):
        prev = np.asarray(points[i - 1])
        corner = np.asarray(points[i])
        nxt = np.asarray(points[i + 1])
        a = prev - corner
        b = nxt - corner
        la = float(np.linalg.norm(a))
        lb = float(np.linalg.norm(b))
        cut = min(bend, la * 0.35, lb * 0.35)
        if cut < 1e-6:
            result.append(points[i])
            continue
        result.append((corner + a / la * cut).tolist())
        result.append((corner + b / lb * cut).tolist())
    result.append(points[-1])
    return result


def check_path(points, radius: float = 0.03, obstacles=(), clearance: float = 0.0,
               samples_per_segment: int = 24):
    """Say where a path of this radius would cut into an obstacle.

    Returns a list of ``{'segment', 'point', 'box'}``; empty means the path is clear.
    """
    boxes = _inflate(list(obstacles), float(radius) + float(clearance))
    hits = []
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        steps = max(2, int(samples_per_segment))
        for s in range(steps + 1):
            p = a + (b - a) * (s / steps)
            for j, (lo, hi) in enumerate(boxes):
                if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1] and lo[2] <= p[2] <= hi[2]:
                    hits.append({'segment': i, 'point': [round(float(v), 4) for v in p], 'box': j})
                    break
    return hits


def _path_boxes(points, thickness: float):
    """Thin boxes along a routed path, so the next cable in a bundle keeps off it."""
    boxes = []
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        boxes.append((np.minimum(a, b) - thickness, np.maximum(a, b) + thickness))
    return boxes


def route_bundle(scene, links, obstacles=(), radius: float = 0.03, clearance: float = 0.04,
                 spacing: float | None = None, material=None, name: str = 'cable',
                 color=None, floor: float | None = None, bend: float | None = None,
                 clamps: bool = False):
    """Lay several connections as one bundle: parallel runs, kept apart, turning together.

    ``links`` is a list of ``(start, start_dir, end, end_dir)``. The first cable is
    routed normally; every following one is routed with the earlier cables added as
    obstacles, so it cannot touch or cross them and it settles into a parallel run
    ``spacing`` away. Returns one route result per link, each with its own ``name``.
    """
    if spacing is None:
        spacing = 2.6 * radius
    extras = [(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
              for lo, hi in obstacles]
    results = []
    for index, link in enumerate(links):
        start, sdir, end, edir = link
        child = f'{name}_{index}'
        passed = route(start, sdir, end, edir, obstacles=extras, radius=radius,
                       clearance=clearance, bend=bend, floor=floor)
        hits = check_path(passed['points'], radius=radius, obstacles=obstacles, clearance=0.0)
        passed['clear'] = not hits and not passed.get('blocked')
        passed['hits'] = hits[:4]
        passed['name'] = child
        if passed['clear']:
            passed['meshes'] = wire(scene, passed['points'], radius=radius, material=material,
                                    name=child, color=color, sockets=False, clamps=clamps)
        else:
            passed['meshes'] = []
        results.append(passed)
        # the next cable has to keep off this one
        extras.extend(_path_boxes(passed['points'], radius + spacing * 0.5))
    return results


def _clamp_ring(scene, point, direction, radius, material, name, color):
    """A little ring around the pipe: the clamp that holds it to the frame."""
    from .details import _put

    direction = np.asarray(direction, dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if length < 1e-9:
        return None
    direction = direction / length
    ring = k.torus(radius * 1.7, radius * 0.7, pos=tuple(float(v) for v in point), segments=14,
                   tube_segments=8, name=name)
    up = np.array([0.0, 0.0, 1.0])
    axis = np.cross(up, direction)
    if float(np.linalg.norm(axis)) > 1e-6:
        angle = math.degrees(math.acos(max(-1.0, min(1.0, float(up @ direction)))))
        k.rotate(ring, tuple(float(v) for v in axis), angle, pivot=tuple(float(v) for v in point))
    elif float(up @ direction) < 0:
        k.rotate(ring, (1.0, 0.0, 0.0), 180.0, pivot=tuple(float(v) for v in point))
    _put(scene, ring, material, color if color is not None else material.get('color'))
    return ring


def wire(scene, points, radius: float = 0.03, material=None, name: str = 'cable',
         color: str | None = None, sockets: bool = False, segments: int = 10,
         clamps: bool = False):
    """Turn a path into a solid tube, optionally with a socket collar at each end and
    clamp rings along the run.

    The collar is a short thicker sleeve on the first and last lead, so the tube reads
    as a fitting plugged into the connector rather than a bare rod poked at it. The
    collar takes up the start of the lead and the tube begins where the collar ends,
    so the two meet face to face instead of one being buried in the other. A clamp is a
    ring around the pipe, touching it on the inside.
    """
    from .details import _material, _put

    material = _material(scene, material, name, 'metal', color or '#3a3d42')
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    made = []
    collars = []
    if sockets and len(pts) >= 2:
        first = pts[1] - pts[0]
        last = pts[-2] - pts[-1]
        first_len = float(np.linalg.norm(first))
        last_len = float(np.linalg.norm(last))
        if first_len > 1e-6 and last_len > 1e-6:
            cut_a = min(first_len * 0.55, radius * 3.2)
            cut_b = min(last_len * 0.55, radius * 3.2)
            collars.append((pts[0], pts[0] + first / first_len * cut_a))
            collars.append((pts[-1], pts[-1] + last / last_len * cut_b))
            pts = [pts[0] + first / first_len * cut_a] + pts[1:-1] + [pts[-1] + last / last_len * cut_b]
    tube = k.tube([tuple(float(v) for v in p) for p in pts], radius, segments=segments, cap=True,
                  name=name)
    _put(scene, tube, material, color if color is not None else material.get('color'))
    made.append(tube)
    for index, (a, b) in enumerate(collars):
        collar = k.tube([tuple(float(v) for v in a), tuple(float(v) for v in b)], radius * 1.55,
                        segments=segments, cap=True, name=f'{name}_socket_{index}')
        _put(scene, collar, material, color if color is not None else material.get('color'))
        made.append(collar)
    if clamps and len(pts) >= 2:
        for index in range(len(pts) - 1):
            a, b = pts[index], pts[index + 1]
            mid = (a + b) / 2.0
            ring = _clamp_ring(scene, mid, b - a, radius, material, f'{name}_clamp_{index}',
                               color if color is not None else material.get('color'))
            if ring is not None:
                made.append(ring)
    return made


def connect(scene, start, start_dir, end, end_dir, obstacles=(), radius: float = 0.03,
            clearance: float = 0.04, material=None, name: str = 'cable', color=None,
            sockets: bool = False, bend: float | None = None, floor: float | None = None):
    """Lay a tube from one port to another: route it, check it, build it.

    Returns the route dict plus ``'meshes'`` (the tube and its sockets) and
    ``'clear'`` (True when the path does not cut into anything). ``floor`` keeps the
    route above a ground plane: a cable will not dive under the floor to get around a
    wall, it goes over it.
    """
    passed = route(start, start_dir, end, end_dir, obstacles=obstacles, radius=radius,
                   clearance=clearance, bend=bend, floor=floor)
    hits = check_path(passed['points'], radius=radius, obstacles=obstacles, clearance=0.0)
    passed['clear'] = not hits and not passed.get('blocked')
    passed['hits'] = hits[:4]
    if passed['clear']:
        passed['meshes'] = wire(scene, passed['points'], radius=radius, material=material,
                                name=name, color=color, sockets=sockets)
    else:
        passed['meshes'] = []
    return passed
