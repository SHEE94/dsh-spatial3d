"""three.js as a modeller too, not only a viewer.

A model can leave as a page that *builds* the geometry in JavaScript: every part is a
BufferGeometry made from the vertices and faces right there in the script, with its own
material, lights, shadows, environment reflections and motion. Change a number, reload,
and you are modelling in three.js — no Blender round trip.

``scene_payload(scene)``  -> JSON-able list of parts (positions, indices, colour, kind)
``build_html(scene, out)`` -> a single file page that constructs the model in JS
``build_js(scene)``        -> just the module code, to drop into an existing three.js app
"""
from __future__ import annotations

import html
import json

__all__ = ['scene_payload', 'build_html', 'build_js', 'MOTIONS']

MOTIONS = ('turntable', 'orbit', 'explode', 'bob', 'none')

# glTF-like material kinds -> three.js MeshStandardMaterial numbers
_KINDS = {
    'metal': (0.25, 0.9), 'brushed_metal': (0.35, 0.9), 'chrome': (0.08, 1.0), 'gold': (0.2, 1.0),
    'glass': (0.05, 0.0), 'wood': (0.65, 0.0), 'stone': (0.8, 0.0), 'concrete': (0.85, 0.0),
    'marble': (0.3, 0.0), 'plastic': (0.45, 0.0), 'matte': (0.9, 0.0), 'ceramic': (0.2, 0.0),
    'fabric': (0.95, 0.0), 'leather': (0.6, 0.0), 'rubber': (0.9, 0.0), 'carpaint': (0.25, 0.4),
    'emission': (0.4, 0.0), 'foliage': (0.8, 0.0), 'water': (0.1, 0.0), 'glass_': (0.05, 0.0),
}


def _rgb(value):
    """A #rrggbb, [r,g,b] 0..1 or numpy array -> [r,g,b] in 0..1."""
    if value is None:
        return [0.6, 0.62, 0.65]
    try:
        if isinstance(value, str):
            text = value.lstrip('#')
            if len(text) == 6:
                return [int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
            return [0.6, 0.62, 0.65]
        if len(value) == 3:
            return [round(float(c), 4) for c in value]
        if len(value) == 4:
            return [round(float(c), 4) for c in value[:3]]
    except Exception:
        pass
    return [0.6, 0.62, 0.65]


def scene_payload(scene) -> list[dict]:
    """The parts of a model as plain JSON: vertices, triangle indices, colour and kind."""
    import numpy as np

    parts = []
    for mesh in getattr(scene, 'objects', scene):
        v = np.asarray(mesh.v, dtype=float)
        f = np.asarray(mesh.f, dtype=int)
        if len(v) == 0 or len(f) == 0:
            continue
        kind = str(getattr(mesh, 'material_kind', None) or getattr(mesh, 'material', None) or 'plastic')
        kind = kind.split('-')[0].replace(' ', '_')
        if kind not in _KINDS:
            kind = kind.lower()
        parts.append({
            'name': str(getattr(mesh, 'name', 'part') or 'part'),
            'v': [round(float(x), 5) for x in v.reshape(-1).tolist()],
            'f': [int(i) for i in f.reshape(-1).tolist()],
            'color': _rgb(getattr(mesh, 'color', None)),
            'kind': kind,
        })
    return parts


_JS = r'''
const PARTS = __PARTS__;
const KINDS = __KINDS__;
const MOTION = __MOTION__;
const group = new THREE.Group();
const parts = [];

for (const part of PARTS) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(part.v, 3));
  geo.setIndex(part.f);
  geo.computeVertexNormals();
  const [rough, metal] = KINDS[part.kind] || KINDS.plastic;
  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(part.color[0], part.color[1], part.color[2]),
    roughness: rough, metalness: metal,
    transparent: part.kind === 'glass', opacity: part.kind === 'glass' ? 0.45 : 1.0,
    emissive: part.kind === 'emission' ? new THREE.Color(part.color[0], part.color[1], part.color[2]) : 0x000000,
    emissiveIntensity: part.kind === 'emission' ? 1.2 : 0.0,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = part.name;
  mesh.castShadow = mesh.receiveShadow = true;
  group.add(mesh);
}
scene.add(group);

const box = new THREE.Box3().setFromObject(group);
const size = box.getSize(new THREE.Vector3());
const centre = box.getCenter(new THREE.Vector3());
const radius = Math.max(size.x, size.y, size.z) || 1;
camera.near = radius / 200; camera.far = radius * 200; camera.updateProjectionMatrix();
camera.position.set(centre.x + radius * 1.55, centre.y + radius * 0.8, centre.z + radius * 1.8);
controls.target.copy(centre); controls.update();

key.position.set(centre.x + radius * 1.2, centre.y + radius * 1.8, centre.z + radius * 1.4);
key.target.position.copy(centre); key.target.updateMatrixWorld();
ground.position.y = box.min.y; grid.position.y = box.min.y + 0.001;
key.shadow.camera.left = -radius * 1.6; key.shadow.camera.right = radius * 1.6;
key.shadow.camera.top = radius * 1.6; key.shadow.camera.bottom = -radius * 1.6;
key.shadow.camera.near = radius * 0.1; key.shadow.camera.far = radius * 12;
key.shadow.camera.updateProjectionMatrix();

for (const o of group.children) {
  parts.push({ mesh: o, base: o.position.clone(), dir: o.position.clone().sub(centre).normalize() });
}
window.__viewer = { scene, camera, renderer, controls, root: group, parts };
'''


def build_js(scene, motion: str = 'turntable', indent: str = '') -> str:
    """The three.js module code that builds this model from its numbers."""
    payload = json.dumps(scene_payload(scene), ensure_ascii=False, separators=(',', ':'))
    code = (_JS.replace('__PARTS__', payload)
            .replace('__KINDS__', json.dumps(_KINDS))
            .replace('__MOTION__', json.dumps(motion)))
    return code


_HTML = '''<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; background: #0d0f13; overflow: hidden; }
  canvas { display: block; }
  #hint { position: fixed; left: 14px; bottom: 12px; color: #93a0ae; font: 13px/1.5 system-ui, sans-serif; }
</style>
<script type="importmap">
{"imports": {"three": "https://unpkg.com/three@0.160.0/build/three.module.js",
             "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"}}
</script>
</head>
<body>
<div id="hint">__TITLE__ · __MOTION__ · 拖动旋转 滚轮缩放 空格暂停</div>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d0f13);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
const camera = new THREE.PerspectiveCamera(35, innerWidth / innerHeight, 0.01, 1000);
scene.add(new THREE.HemisphereLight(0xffffff, 0x2a2f38, 0.7));
const key = new THREE.DirectionalLight(0xfff3e0, 2.6);
key.castShadow = true; key.shadow.mapSize.set(2048, 2048); scene.add(key); scene.add(key.target);
const rim = new THREE.DirectionalLight(0x9fc4ff, 1.2); rim.position.set(-5, 3, -5); scene.add(rim);
const ground = new THREE.Mesh(new THREE.CircleGeometry(50, 64),
  new THREE.MeshStandardMaterial({ color: 0x141821, roughness: 0.95 }));
ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
const grid = new THREE.GridHelper(40, 80, 0x273244, 0x1a2230); grid.position.y = 0.001; scene.add(grid);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotate = false;

__BUILD__

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
let running = true, elapsed = 0, last = performance.now();
addEventListener('keydown', (e) => { if (e.code === 'Space') { running = !running; e.preventDefault(); } });
function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.min((now - last) / 1000, 0.05); last = now;
  if (running) elapsed += dt;
  if (MOTION === 'turntable') group.rotation.y += (running ? dt * 0.45 : 0);
  if (MOTION === 'bob') group.position.y = Math.sin(elapsed * 1.6) * radius * 0.04;
  if (MOTION === 'explode') {
    const spread = 0.5 - 0.5 * Math.cos(elapsed * 1.1);
    for (const p of parts) p.mesh.position.copy(p.base).addScaledVector(p.dir, spread * radius * 0.35);
  }
  if (MOTION === 'orbit') controls.autoRotate = true;
  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(loop);
</script>
</body>
</html>
'''


def build_html(scene, out_html: str, title: str = 'three.js model', motion: str = 'turntable') -> dict:
    """Write a single file three.js page that constructs the model from its vertices."""
    if motion not in MOTIONS:
        raise ValueError(f'unknown motion {motion!r}; choose from {", ".join(MOTIONS)}')
    page = (_HTML.replace('__TITLE__', html.escape(title))
            .replace('__MOTION__', html.escape(motion))
            .replace('__BUILD__', build_js(scene, motion=motion)))
    with open(out_html, 'w', encoding='utf-8') as handle:
        handle.write(page)
    return {'html': out_html, 'motion': motion, 'parts': len(scene_payload(scene)),
            'bytes': len(page), 'builder': 'three.js'}
