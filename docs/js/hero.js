import * as THREE from './vendor/three.module.min.js';

const canvas = document.getElementById('heroCanvas');
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); }
catch (e) { canvas.style.display = 'none'; throw e; }
renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.35;

const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x070b16, 60, 120);
const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 300);

/* units: 1 = 10 mm. Blocks 50 x 25 x 10 (thin) and 50 x 25 x 20 (thick). */
scene.add(new THREE.HemisphereLight(0xbcd4ff, 0x0a0f1f, 0.9));
const key = new THREE.DirectionalLight(0xfff1d6, 2.2);
key.position.set(-14, 30, 18); key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, { left: -30, right: 30, top: 30, bottom: -30, near: 1, far: 80 });
key.shadow.bias = -0.0004; key.shadow.radius = 4;
scene.add(key);
const rim = new THREE.DirectionalLight(0x4c8dff, 1.1); rim.position.set(20, 10, -20); scene.add(rim);

// table + mat
const table = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.MeshStandardMaterial({ color: 0x0d1428, roughness: 1 }));
table.rotation.x = -Math.PI / 2; table.receiveShadow = true; scene.add(table);
const grid = new THREE.GridHelper(120, 60, 0x23345f, 0x152040); grid.position.y = 0.01; grid.material.transparent = true; grid.material.opacity = 0.35; scene.add(grid);
const mat = new THREE.Mesh(new THREE.BoxGeometry(48, 0.2, 26), new THREE.MeshStandardMaterial({ color: 0x1d4f9c, roughness: 0.95 }));
mat.position.set(-6, 0.1, 0); mat.receiveShadow = true; scene.add(mat);
const plate = new THREE.Mesh(new THREE.BoxGeometry(16, 0.25, 13), new THREE.MeshStandardMaterial({ color: 0x1b2131, roughness: 0.8 }));
plate.position.set(4, 0.22, 0); plate.receiveShadow = true; scene.add(plate);
const MAT_TOP = 0.345;

function outline(w, d, x, z, color) {
  const pts = [[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2], [-w / 2, -d / 2]].map(([a, b]) => new THREE.Vector3(x + a, 0.23, z + b));
  const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color, dashSize: 0.6, gapSize: 0.4, transparent: true, opacity: 0.8 }));
  l.computeLineDistances(); scene.add(l);
}
outline(18, 20, -15, 0, 0x9fc0ff); // supply area
outline(16.6, 13.6, 4, 0, 0xfdb515); // build area

// ArUco-ish corner tag
const tagC = document.createElement('canvas'); tagC.width = tagC.height = 64; const tg = tagC.getContext('2d');
tg.fillStyle = '#fff'; tg.fillRect(0, 0, 64, 64); tg.fillStyle = '#000'; tg.fillRect(8, 8, 48, 48); tg.fillStyle = '#fff';
[[16, 16], [32, 16], [16, 32], [40, 40], [24, 40], [40, 24]].forEach(([x, y]) => tg.fillRect(x, y, 8, 8));
const tagTex = new THREE.CanvasTexture(tagC); tagTex.magFilter = THREE.NearestFilter; tagTex.colorSpace = THREE.SRGBColorSpace;
const tag = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 2.6), new THREE.MeshStandardMaterial({ map: tagTex, roughness: 0.9 }));
tag.rotation.x = -Math.PI / 2; tag.position.set(10.5, 0.36, -5); scene.add(tag);

// materials
const thickMat = () => new THREE.MeshStandardMaterial({ color: 0x4d535c, roughness: 0.55, metalness: 0.05, transparent: true });
const thinMat = () => new THREE.MeshStandardMaterial({ color: 0xa8673a, roughness: 0.6, metalness: 0.05, transparent: true });

// design: Capped double bridge. pose: size [x,y,z] (y up), target center, supply center
const BX = 4;
const design = [
  { size: [2, 5, 2.5], mat: 'thick', target: [BX - 4, MAT_TOP - 0.1 + 2.5, 0], supply: [-21, MAT_TOP + 2.5, 5.5] },
  { size: [2, 5, 2.5], mat: 'thick', target: [BX, MAT_TOP - 0.1 + 2.5, 0], supply: [-15.5, MAT_TOP + 2.5, 6.5] },
  { size: [2, 5, 2.5], mat: 'thick', target: [BX + 4, MAT_TOP - 0.1 + 2.5, 0], supply: [-10, MAT_TOP + 2.5, 5.2] },
  { size: [5, 1, 2.5], mat: 'thin', target: [BX - 2.5, MAT_TOP - 0.1 + 5.5, 0], supply: [-20, MAT_TOP + 0.5, -4] },
  { size: [5, 1, 2.5], mat: 'thin', target: [BX + 2.5, MAT_TOP - 0.1 + 5.5, 0], supply: [-13, MAT_TOP + 0.5, -5.5] },
  { size: [5, 1, 2.5], mat: 'thin', target: [BX, MAT_TOP - 0.1 + 6.5, 0], supply: [-16.5, MAT_TOP + 0.5, 0.5] },
];
const supplyYaw = [0.25, -0.35, 0.5, -0.2, 0.4, -0.55];
const blocks = design.map((d, i) => {
  const g = new THREE.BoxGeometry(...d.size);
  const m = new THREE.Mesh(g, d.mat === 'thick' ? thickMat() : thinMat());
  m.castShadow = m.receiveShadow = true;
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.35 }));
  m.add(edges); scene.add(m); return m;
});
// ghost of the design
const ghost = new THREE.Group();
design.forEach(d => {
  const e = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(...d.size)), new THREE.LineBasicMaterial({ color: 0xfdb515, transparent: true, opacity: 0.0 }));
  e.position.set(...d.target); ghost.add(e);
});
scene.add(ghost);

// placement-check ring
const ring = new THREE.Mesh(new THREE.RingGeometry(0.9, 1.05, 48), new THREE.MeshBasicMaterial({ color: 0x3ddc84, transparent: true, opacity: 0, side: THREE.DoubleSide }));
ring.rotation.x = -Math.PI / 2; scene.add(ring);

// gripper (Hand-E-like) + wrist camera
const gripper = new THREE.Group();
const dark = new THREE.MeshStandardMaterial({ color: 0x2a2f38, roughness: 0.4, metalness: 0.6 });
const alu = new THREE.MeshStandardMaterial({ color: 0xc9ced8, roughness: 0.35, metalness: 0.8 });
const body = new THREE.Mesh(new THREE.BoxGeometry(2.2, 3.2, 4.4), dark); body.position.y = 4.1; body.castShadow = true; gripper.add(body);
const flange = new THREE.Mesh(new THREE.CylinderGeometry(1.3, 1.3, 1.2, 32), alu); flange.position.y = 6.3; flange.castShadow = true; gripper.add(flange);
const wrist = new THREE.Mesh(new THREE.CylinderGeometry(1.25, 1.25, 40, 32), new THREE.MeshStandardMaterial({ color: 0x8b95a7, roughness: 0.4, metalness: 0.5 }));
wrist.position.y = 26.9; wrist.castShadow = true; gripper.add(wrist);
const camBody = new THREE.Mesh(new THREE.BoxGeometry(1.0, 1.0, 3.6), new THREE.MeshStandardMaterial({ color: 0x1a1d22, roughness: 0.5 }));
camBody.position.set(2.0, 5.2, 0); camBody.rotation.z = 0.25; camBody.castShadow = true; gripper.add(camBody);
const lens = new THREE.Mesh(new THREE.CircleGeometry(0.25, 20), new THREE.MeshBasicMaterial({ color: 0x3ad1d8 }));
lens.position.set(2.15, 4.69, 0.9); lens.rotation.x = -Math.PI / 2; lens.rotation.y = 0.25; gripper.add(lens);
const fingers = [-1, 1].map(s => {
  const f = new THREE.Mesh(new THREE.BoxGeometry(1.6, 2.6, 0.5), alu); f.castShadow = true; f.position.y = 1.3; gripper.add(f); f.userData.s = s; return f;
});
scene.add(gripper);
function setOpen(gap) { fingers.forEach(f => { f.position.z = f.userData.s * (gap / 2 + 0.25); }); }
setOpen(5);

/* ---------- timeline ---------- */
const HOME = new THREE.Vector3(-4, 16, 6);
const LIFT = 11;
const segs = []; // {t0,t1,from,to,gapFrom,gapTo,attach,release,ease,arc}
let T = 0;
function seg(dur, to, opts = {}) {
  const prev = segs.length ? segs[segs.length - 1] : { to: HOME.clone(), gapTo: 5, yawTo: 0 };
  segs.push({ t0: T, t1: T + dur, from: prev.to.clone(), to: to.clone(), gapFrom: prev.gapTo, gapTo: opts.gap ?? prev.gapTo, yawFrom: prev.yawTo, yawTo: opts.yaw ?? prev.yawTo, ...opts });
  T += dur;
}
const graspTcp = []; // per block: tcp at supply and at target
design.forEach((d, i) => {
  const upright = d.size[1] > 3;
  const off = upright ? (d.size[1] / 2 - 2.2) : -(d.size[1] / 2 - 0.25); // block center - tcp (y)
  const sp = new THREE.Vector3(...d.supply), tp = new THREE.Vector3(...d.target);
  const tcpS = sp.clone().setY(sp.y - off), tcpT = tp.clone().setY(tp.y - off);
  graspTcp.push({ tcpS, tcpT, off });
  const yawS = supplyYaw[i];
  const gripW = d.size[2];
  seg(0.75, tcpS.clone().setY(LIFT), { yaw: yawS, gap: 5, ease: 'io' });
  seg(0.45, tcpS, { ease: 'o' });
  seg(0.22, tcpS, { gap: gripW, attach: i });
  seg(0.45, tcpS.clone().setY(LIFT), { ease: 'io', carry: i });
  seg(0.95, tcpT.clone().setY(Math.max(LIFT, tcpT.y + 3)), { yaw: 0, ease: 'io', carry: i, arc: 2.5 });
  seg(0.55, tcpT, { ease: 'o', carry: i });
  seg(0.2, tcpT, { gap: 5, release: i });
  seg(0.35, tcpT.clone().setY(Math.max(LIFT - 2, tcpT.y + 4)), { ease: 'i' });
});
seg(0.9, HOME, { ease: 'io' });
const BUILD_END = T, HOLD = 2.8, FADE = 0.8, CYCLE = BUILD_END + HOLD + FADE + 0.6;

const ease = { io: k => k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2, o: k => 1 - Math.pow(1 - k, 3), i: k => k * k * k, l: k => k };
const tmp = new THREE.Vector3();

function placeSupply() {
  blocks.forEach((b, i) => { b.position.set(...design[i].supply); b.rotation.set(0, supplyYaw[i], 0); b.material.opacity = 1; });
}
placeSupply();

function evalAt(t) {
  // block states derived from timeline
  const state = design.map(() => 'supply');
  let cur = segs[segs.length - 1], k = 1;
  for (const s of segs) {
    if (t >= s.t1) { if (s.release !== undefined) state[s.release] = 'placed'; if (s.attach !== undefined) state[s.attach] = 'held'; continue; }
    if (t >= s.t0) { cur = s; k = (t - s.t0) / (s.t1 - s.t0); if (s.carry !== undefined || s.attach !== undefined) state[s.carry ?? s.attach] = s.attach !== undefined && k < 0.5 ? 'supply' : 'held'; if (s.release !== undefined) state[s.release] = k > 0.5 ? 'placed' : 'held'; }
    break;
  }
  if (t >= BUILD_END) { cur = segs[segs.length - 1]; k = 1; }
  const e = (ease[cur.ease] || ease.l)(Math.min(1, Math.max(0, k)));
  tmp.lerpVectors(cur.from, cur.to, e);
  if (cur.arc) tmp.y += Math.sin(Math.PI * e) * cur.arc;
  gripper.position.copy(tmp);
  const yaw = cur.yawFrom + (cur.yawTo - cur.yawFrom) * e;
  gripper.rotation.y = yaw;
  setOpen(cur.gapFrom + (cur.gapTo - cur.gapFrom) * Math.min(1, k * 1.4));

  blocks.forEach((b, i) => {
    const d = design[i];
    if (state[i] === 'supply') { b.position.set(...d.supply); b.rotation.set(0, supplyYaw[i], 0); }
    else if (state[i] === 'held') { b.position.set(tmp.x, tmp.y + graspTcp[i].off, tmp.z); b.rotation.set(0, yaw, 0); }
    else { b.position.set(...d.target); b.rotation.set(0, 0, 0); }
  });

  // check ring after each release
  ring.material.opacity = 0;
  segs.forEach(s => {
    if (s.release === undefined) return;
    const dt = t - s.t1;
    if (dt > 0 && dt < 0.9) {
      const p = design[s.release].target;
      ring.position.set(p[0], p[1] - design[s.release].size[1] / 2 + 0.05, p[2]);
      const kk = dt / 0.9; ring.scale.setScalar(1 + kk * 2.2); ring.material.opacity = 0.9 * (1 - kk);
    }
  });

  // ghost design visible at loop start, fading as build progresses
  const g = t < 1.2 ? Math.min(1, t / 0.5) * 0.7 : Math.max(0.12, 0.7 - (t - 1.2) * 0.25);
  ghost.children.forEach((c, i) => c.material.opacity = state[i] === 'placed' ? 0 : g);

  // fade out at the end of the cycle
  const fadeT = t - BUILD_END - HOLD;
  const op = fadeT > 0 ? Math.max(0, 1 - fadeT / FADE) : 1;
  blocks.forEach((b, i) => { if (state[i] === 'placed') b.material.opacity = op; else b.material.opacity = 1; b.children[0].material.opacity = 0.35 * b.material.opacity; });
  if (fadeT > FADE) blocks.forEach((b, i) => { b.position.set(...design[i].supply); b.rotation.set(0, supplyYaw[i], 0); b.material.opacity = Math.min(1, (fadeT - FADE) / 0.5); });
}

/* ---------- camera, resize, loop ---------- */
let W = 1, H = 1;
const target = new THREE.Vector3(-4, 3.5, 0);
function resize() {
  const r = canvas.getBoundingClientRect(); W = r.width; H = r.height;
  renderer.setSize(W, H, false); camera.aspect = W / H;
  const wide = W > 860;
  if (wide) camera.setViewOffset(W, H, -W * 0.16, -H * 0.03, W, H); else camera.clearViewOffset();
  camera.fov = wide ? 30 : 40;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize); resize();

let mx = 0, my = 0;
addEventListener('pointermove', e => { mx = e.clientX / innerWidth - 0.5; my = e.clientY / innerHeight - 0.5; }, { passive: true });

let visible = true, t0 = performance.now(), last = t0, simT = +(new URLSearchParams(location.search).get('t') || 0);
new IntersectionObserver(es => { visible = es[0].isIntersecting; if (visible) { last = performance.now(); requestAnimationFrame(frame); } }, { threshold: 0.01 }).observe(canvas);

function frame(now) {
  if (!visible) return;
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  simT = (simT + dt) % CYCLE;
  evalAt(reduce ? BUILD_END + 0.5 : simT);
  const a = (reduce ? 0 : now / 1000 * 0.06) + 0.75 + mx * 0.25;
  const R = W > 860 ? 54 : 72;
  camera.position.set(target.x + Math.sin(a) * R, 30 - my * 6, target.z + Math.cos(a) * R);
  camera.lookAt(target);
  renderer.render(scene, camera);
  if (!reduce) requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
