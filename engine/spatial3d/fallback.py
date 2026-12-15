"""No Blender? Still deliver something — and three.js is not only a viewer.

The full look (textures, lights, backdrop, animation) is Blender's job. When Blender
is not installed the plugin should not just stop:

  * a simple model still gets a Python-rendered picture (the software renderer that
    draws the view sheet, pointed at one three-quarter view);
  * a model for a web page still gets a single-file three.js page that loads the
    GLB: environment reflections, soft shadows, orbit controls — and motion:
    turntable, camera orbit, explode/reassemble, bob. Three.js can model and animate
    too; it is not only a still viewer;
  * photoreal materials, texture projection and cinematic frames still need Blender.
"""
from __future__ import annotations

import base64
import html
import json
import os

__all__ = ['render_preview', 'viewer_html', 'fallback_report', 'MOTIONS']

MOTIONS = ('turntable', 'orbit', 'explode', 'bob', 'none')


def render_preview(scene, out: str, views=('persp_front',), mode: str = 'shaded',
                   resolution: int = 1024, ground: str | float = 'auto') -> dict:
    """Draw a preview picture with the Python software renderer (no Blender)."""
    from .render import render_scene
    from .analyze import analyze

    report = analyze(scene, ground=ground)
    sheet, titles, _ = render_scene(scene, views=list(views), mode=mode, resolution=resolution,
                                    ground=float(report['ground']), issues=[])
    folder = os.path.dirname(os.path.abspath(out))
    if folder:
        os.makedirs(folder, exist_ok=True)
    sheet.save(out, format='PNG')
    return {'image': out, 'views': list(titles), 'renderer': 'python'}


_VIEWER_TEMPLATE = '''<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; background: #0d0f13; overflow: hidden; }
  canvas { display: block; }
  #hint { position: fixed; left: 14px; bottom: 12px; color: #93a0ae; font: 13px/1.5 system-ui, sans-serif; }
  #hint b { color: #dbe7f3; font-weight: 600; }
</style>
<script type="importmap">
{"imports": {"three": "https://unpkg.com/three@0.160.0/build/three.module.js",
             "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"}}
</script>
</head>
<body>
<div id="hint">__MODEL__ · __MOTION__ · 拖动旋转 滚轮缩放 空格暂停</div>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const motion = __MOTION__;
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
// an indoor light probe gives metals and glass something to reflect
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
const camera = new THREE.PerspectiveCamera(35, innerWidth / innerHeight, 0.01, 1000);

scene.add(new THREE.HemisphereLight(0xffffff, 0x2a2f38, 0.7));
const key = new THREE.DirectionalLight(0xfff3e0, 2.6);
key.position.set(4, 7, 5);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
scene.add(key);
scene.add(key.target);
const rim = new THREE.DirectionalLight(0x9fc4ff, 1.2); rim.position.set(-5, 3, -5); scene.add(rim);

const ground = new THREE.Mesh(
  new THREE.CircleGeometry(50, 64),
  new THREE.MeshStandardMaterial({ color: 0x141821, roughness: 0.95, metalness: 0.0 }));
ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
const grid = new THREE.GridHelper(40, 80, 0x273244, 0x1a2230); grid.position.y = 0.001; scene.add(grid);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotate = motion === 'orbit';
controls.autoRotateSpeed = 1.4;

let root = null, centre = new THREE.Vector3(), radius = 1;
const parts = [];
let running = true, elapsed = 0, last = performance.now();

new GLTFLoader().load(__SRC__, (gltf) => {
  root = gltf.scene;
  root.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  scene.add(root);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  centre = box.getCenter(new THREE.Vector3());
  radius = Math.max(size.x, size.y, size.z) || 1;
  camera.near = radius / 200; camera.far = radius * 200; camera.updateProjectionMatrix();
  camera.position.set(centre.x + radius * 1.55, centre.y + radius * 0.75, centre.z + radius * 1.85);
  controls.target.copy(centre); controls.update();
  key.target.position.copy(centre); key.target.updateMatrixWorld();
  ground.position.y = box.min.y; grid.position.y = box.min.y + 0.001;
  key.shadow.camera.left = -radius * 1.6; key.shadow.camera.right = radius * 1.6;
  key.shadow.camera.top = radius * 1.6; key.shadow.camera.bottom = -radius * 1.6;
  key.shadow.camera.near = radius * 0.1; key.shadow.camera.far = radius * 12;
  key.shadow.camera.updateProjectionMatrix();
  root.traverse((o) => {
    if (o.isMesh) parts.push({ mesh: o, base: o.position.clone(),
      dir: o.position.clone().sub(centre).normalize() });
  });
  window.__viewer = { scene, camera, renderer, controls, root, parts };
}, undefined, (error) => { document.getElementById('hint').textContent = 'load failed: ' + error; });

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
addEventListener('keydown', (e) => {
  if (e.code === 'Space') { running = !running; e.preventDefault(); }
});

function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.min((now - last) / 1000, 0.05); last = now;
  if (running) elapsed += dt;
  if (root) {
    if (motion === 'turntable') root.rotation.y += dt * 0.45 * (running ? 1 : 0);
    if (motion === 'bob') root.position.y = Math.sin(elapsed * 1.6) * radius * 0.04;
    if (motion === 'explode') {
      const spread = 0.5 - 0.5 * Math.cos(elapsed * 1.1);
      for (const p of parts) p.mesh.position.copy(p.base).addScaledVector(p.dir, spread * radius * 0.35);
    }
  }
  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(loop);
</script>
</body>
</html>
'''


def viewer_html(glb_path: str, out_html: str, title: str | None = None,
                motion: str = 'turntable') -> dict:
    """Write a single-file three.js page for the model (the GLB is embedded).

    ``motion`` picks the animation: 'turntable' (the model turns), 'orbit' (the camera
    circles), 'explode' (parts fly apart and come back), 'bob' (float), 'none' (still).
    The page adds environment reflections, soft shadows, orbit controls, and space
    freezes the motion.
    """
    if motion not in MOTIONS:
        raise ValueError(f'unknown motion {motion!r}; choose from {", ".join(MOTIONS)}')
    if not os.path.exists(glb_path):
        raise FileNotFoundError(glb_path)
    with open(glb_path, 'rb') as handle:
        payload = base64.b64encode(handle.read()).decode('ascii')
    name = os.path.basename(glb_path)
    source = 'data:model/gltf-binary;base64,' + payload
    page = (_VIEWER_TEMPLATE.replace('__TITLE__', html.escape(title or name))
            .replace('__MODEL__', html.escape(name))
            .replace('__MOTION__', json.dumps(motion))
            .replace('__SRC__', json.dumps(source)))
    folder = os.path.dirname(os.path.abspath(out_html))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(out_html, 'w', encoding='utf-8') as handle:
        handle.write(page)
    return {'html': out_html, 'glb': glb_path, 'bytes': len(page), 'motion': motion}


def fallback_report(image: str | None = None, viewer: str | None = None,
                    error: str | None = None, motion: str | None = None) -> str:
    """Say in plain words what was done without Blender and what still needs it."""
    lines = []
    if image:
        lines.append(f'预览图（Python 渲染）：{image}')
    if viewer:
        lines.append(f'three.js 页面（可动，{motion or "turntable"}）：{viewer}')
    if error:
        lines.append(f'Blender 不可用：{error}')
    lines.append('简单模型/网页用上面的交付就够；three.js 自己也能做动画和程序化建模；'
                 '要贴图、真实反射和电影级打光的成品图仍需 Blender。')
    return '\n'.join(lines)
