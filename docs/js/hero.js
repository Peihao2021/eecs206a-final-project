import * as THREE from './vendor/three.module.min.js';

/*
 * Hero: replay of a real simulated rollout. We ran our own executor (domino/executor.py) on the
 * MuJoCo twin (domino/backends/sim.py) for the 10-block "Temple" preset, with the lying stock
 * standing upright so the robot has to knock it over first, and recorded every body pose at 15 Hz.
 * Geometry (UR meshes, Hand-E, camera bracket, blocks, table) is exported from the same MuJoCo model.
 */
const canvas = document.getElementById('heroCanvas');
const hud = document.getElementById('heroHud');
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const SPEED = 4;
let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); }
catch (e) { canvas.style.display = 'none'; throw e; }
renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 50);
camera.up.set(0, 0, 1);               // MuJoCo / robot base_link frame: z up

scene.add(new THREE.HemisphereLight(0xd6e4ff, 0x1a1410, 1.1));
const key = new THREE.DirectionalLight(0xfff1d6, 2.6);
key.position.set(1.4, -1.0, 2.6); key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, { left: -0.9, right: 0.9, top: 0.9, bottom: -0.9, near: 0.5, far: 6 });
key.shadow.bias = -0.0002; key.shadow.normalBias = 0.0015;
key.target.position.set(0.4, 0, 0); scene.add(key); scene.add(key.target);
const rim = new THREE.DirectionalLight(0x6aa0ff, 1.0); rim.position.set(-1.4, 1.6, 1.0); scene.add(rim);

const b64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
const matCache = {};
function material(rgba, name) {
  const k = rgba.join(',');
  if (!matCache[k]) {
    const c = new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
    const lum = (rgba[0] + rgba[1] + rgba[2]) / 3;
    matCache[k] = new THREE.MeshStandardMaterial({ color: c, roughness: lum > 0.6 ? 0.4 : 0.6, metalness: lum > 0.6 ? 0.25 : 0.1, side: THREE.DoubleSide });
  }
  return matCache[k];
}
function geomMesh(g) {
  let geo;
  if (g.t === 'box') geo = new THREE.BoxGeometry(...g.size);
  else if (g.t === 'cyl') { geo = new THREE.CylinderGeometry(g.size[0], g.size[0], g.size[1], 40); geo.rotateX(Math.PI / 2); }
  else {
    geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(b64(g.v)), 3));
    geo.setIndex(new THREE.BufferAttribute(g.f32 ? new Uint32Array(b64(g.f)) : new Uint16Array(b64(g.f)), 1));
    if (g.n) geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(new Int8Array(b64(g.n))).map(v => v / 127), 3));
    else geo.computeVertexNormals();
  }
  const m = new THREE.Mesh(geo, material(g.rgba));
  m.position.set(...g.pos);
  m.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
  m.castShadow = true; m.receiveShadow = g.t !== 'mesh';   // curved robot meshes: no self-shadow acne
  if (g.t === 'box' && g.size[2] < 0.001) { m.castShadow = false; }  // flat outlines on the table
  return m;
}

let R = null, nodes = {}, P, Q, DUR = 1;
function build(data) {
  R = data;
  for (const [id, b] of Object.entries(data.bodies)) {
    const grp = new THREE.Group();
    grp.position.set(...b.pos); grp.quaternion.set(b.quat[1], b.quat[2], b.quat[3], b.quat[0]);
    b.geoms.forEach(g => {
      const m = geomMesh(g);
      if (b.name.startsWith('block_')) m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.25 })));
      grp.add(m);
    });
    if (b.name === 'world') grp.children.forEach(m => { if (m.geometry.parameters && m.geometry.parameters.depth > 0.02) m.castShadow = false; });
    scene.add(grp); nodes[id] = grp;
  }
  P = new Int16Array(b64(data.P)); Q = new Int16Array(b64(data.Q));
  DUR = (data.n - 1) / data.hz;
}

const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
function apply(t) {
  const x = Math.min(R.n - 1, t * R.hz), i0 = Math.floor(x), i1 = Math.min(R.n - 1, i0 + 1), a = x - i0;
  const nm = R.movers.length;
  R.movers.forEach((id, k) => {
    const o0 = (i0 * nm + k) * 3, o1 = (i1 * nm + k) * 3, r0 = (i0 * nm + k) * 4, r1 = (i1 * nm + k) * 4;
    const n = nodes[id]; if (!n) return;
    n.position.set(
      (P[o0] + (P[o1] - P[o0]) * a) * 5e-5, (P[o0 + 1] + (P[o1 + 1] - P[o0 + 1]) * a) * 5e-5, (P[o0 + 2] + (P[o1 + 2] - P[o0 + 2]) * a) * 5e-5);
    qa.set(Q[r0 + 1], Q[r0 + 2], Q[r0 + 3], Q[r0]).normalize();
    qb.set(Q[r1 + 1], Q[r1 + 2], Q[r1 + 3], Q[r1]).normalize();
    n.quaternion.slerpQuaternions(qa, qb, a);
  });
  // HUD: the executor's own on-screen labels from the rollout
  if (hud) {
    let ev = R.events[0];
    for (const e of R.events) { if (e[0] <= t) ev = e; else break; }
    const txt = ev[1] ? `${ev[1]} · ${ev[2]}` : 'Starting';
    if (hud.dataset.t !== txt) { hud.dataset.t = txt; hud.querySelector('.hl').textContent = txt; }
    hud.querySelector('.hb i').style.width = (100 * t / DUR).toFixed(2) + '%';
  }
}

/* ---------- camera, resize, loop ---------- */
let W = 1, H = 1;
const target = new THREE.Vector3(0.36, 0.08, 0.2);
function resize() {
  const r = canvas.getBoundingClientRect(); W = r.width; H = r.height;
  renderer.setSize(W, H, false); camera.aspect = W / H;
  if (W > 860) camera.setViewOffset(W, H, -W * 0.22, H * 0.02, W, H); else camera.clearViewOffset();
  camera.fov = W > 860 ? 30 : 38;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize); resize();
let mx = 0, my = 0;
addEventListener('pointermove', e => { mx = e.clientX / innerWidth - 0.5; my = e.clientY / innerHeight - 0.5; }, { passive: true });

const params = new URLSearchParams(location.search);
let visible = true, last = performance.now(), simT = +(params.get('t') || 0), ready = false;
const HOLD = 3;
new IntersectionObserver(es => { visible = es[0].isIntersecting; if (visible && ready) { last = performance.now(); requestAnimationFrame(frame); } }, { threshold: 0.01 }).observe(canvas);

function frame(now) {
  if (!visible) return;
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  simT = (simT + dt * SPEED) % (DUR + HOLD * SPEED);
  apply(reduce ? DUR : Math.min(simT, DUR));
  const az = -0.35 + (reduce ? 0 : Math.sin(now / 1000 * 0.06) * 0.2) + mx * 0.22;
  const dist = W > 860 ? 2.35 : 2.25;
  camera.position.set(target.x + Math.cos(az) * dist, target.y + Math.sin(az) * dist, 1.05 - my * 0.2);
  camera.lookAt(target);
  renderer.render(scene, camera);
  if (!reduce) requestAnimationFrame(frame);
}

(window.twinData = window.twinData || fetch('assets/rollout.json').then(r => r.json())).then(data => {
  build(data); ready = true; if (hud) hud.classList.add('on');
  last = performance.now(); requestAnimationFrame(frame);
});
