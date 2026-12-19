import * as THREE from './vendor/three.module.min.js';
import { isLight } from './theme.js';

/*
 * "Is this design buildable?" card.
 * Every number, message, gripper box and block trajectory comes from assets/buildability.json, which
 * was produced by running the repo's own verdict pipeline (generator.check: design rules ->
 * assembly.plan_assembly -> assembly.robust_check) on four designs. Gripper boxes are the Hand-E
 * collision boxes of the free-flying gripper at the grasp the planner chose, closed and fully open.
 * Block motion after each release is a recording of the same MuJoCo physics set-up as physics_check.
 * Everything is drawn to one common scale.
 */
const host = document.getElementById('buildCases');
if (host) fetch('assets/buildability.json').then(r => r.json()).then(init).catch(() => {});

const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const FIX = new URLSearchParams(location.search).get('bt');   // ?bt=seconds freezes the clock (for screenshots)
const VIEW_H = 200;                      // mm visible vertically in every panel (same scale for all)
const DESC = 0.8, OPEN = 0.22, RET = 0.55, HOLD = 3.2, PHYS_HZ = 50, LIFT = 70;
const COLORS = { thin: [0.525, 0.353, 0.227], thick: [0.40, 0.41, 0.44] };
const RED = new THREE.Color(0xff4d4d);
let gripEdge = null;   // shared edge material of the translucent Hand-E body
addEventListener('themechange', () => { if (gripEdge) gripEdge.color.set(isLight() ? 0x56627a : 0xaab6d0); });

function srgb(rgb) { return new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace); }
function setPose(o, p) { o.position.set(p[0], p[1], p[2]); o.quaternion.set(p[4], p[5], p[6], p[3]); }
function halfExt(b) {               // axis-aligned half extents of a block at its target pose
  const q = new THREE.Quaternion(b.pose[4], b.pose[5], b.pose[6], b.pose[3]);
  const m = new THREE.Matrix4().makeRotationFromQuaternion(q).elements;
  return [0, 1, 2].map(r => (Math.abs(m[r]) * b.dims[0] + Math.abs(m[4 + r]) * b.dims[1] + Math.abs(m[8 + r]) * b.dims[2]) / 2);
}
const ease = x => 1 - Math.pow(1 - Math.min(1, Math.max(0, x)), 3);

function label(n) {
  const c = document.createElement('canvas'); c.width = c.height = 64;
  const x = c.getContext('2d');
  x.fillStyle = 'rgba(8,12,24,.82)'; x.beginPath(); x.arc(32, 32, 28, 0, 7); x.fill();
  x.strokeStyle = 'rgba(255,255,255,.55)'; x.lineWidth = 3; x.stroke();
  x.fillStyle = '#fff'; x.font = '600 34px JetBrains Mono, monospace'; x.textAlign = 'center'; x.textBaseline = 'middle';
  x.fillText(String(n), 32, 34);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, transparent: true }));
  s.scale.set(11, 11, 1); s.renderOrder = 10;
  return s;
}

function init(D) {
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true }); } catch (e) { return; }
  renderer.setPixelRatio(1);
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.1;

  const panels = D.cases.map(c => makePanel(c, D));
  let last = performance.now();
  function loop(now) {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    panels.forEach(p => {
      if (!p.visible) return;
      p.t = FIX != null ? Math.min(+FIX, p.T - 0.01) : reduce ? p.T - 0.01 : (p.t + dt) % p.T;
      p.update(p.t);
      const w = p.canvas.width, h = p.canvas.height;
      const s = renderer.getSize(new THREE.Vector2());
      if (s.x !== w || s.y !== h) renderer.setSize(w, h, false);
      renderer.render(p.scene, p.camera);
      p.ctx.clearRect(0, 0, w, h); p.ctx.drawImage(renderer.domElement, 0, 0);
    });
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
}

function makePanel(c, D) {
  /* ---------- DOM ---------- */
  const el = document.createElement('figure');
  el.className = 'bc ' + (c.ok ? 'ok' : 'bad');
  const stageIdx = { rules: 0, assembly: 1, physics: 2, all: 3 }[c.stage];
  const checks = ['design rules', 'assembly order', `physics ±${D.tol_mm} mm`].map((n, i) =>
    `<span class="${i < stageIdx ? 'pass' : i === stageIdx ? 'fail' : 'skip'}">${i < stageIdx ? '✓' : i === stageIdx ? '✕' : '–'} ${n}</span>`).join('');
  el.innerHTML = `<div class="bc-view"><canvas></canvas><span class="bc-badge">${c.ok ? '✓ accepted' : '✕ rejected'}</span><span class="bc-ov"></span></div>
    <figcaption><b class="bc-title"></b><div class="bc-checks">${checks}</div><p class="bc-msg"></p><p class="bc-alt"></p></figcaption>`;
  el.querySelector('.bc-title').textContent = c.title;
  const msg = el.querySelector('.bc-msg'), alt = el.querySelector('.bc-alt'), ov = el.querySelector('.bc-ov');
  if (c.ok) {
    const ph = c.physics;
    msg.textContent = `Order ${c.order.join(' → ')}. Every placement keeps ${Math.min(...c.plan.map(s => s.clearance_mm))} mm of finger clearance; with every block misplaced by ${ph.tol_mm} mm the worst drift is ${ph.max_drift_mm.toFixed(2)} mm.`;
  } else {
    msg.textContent = '“' + c.errors[0].msg + '”';
  }
  if (c.alt) alt.textContent = `Same design with ${c.alt.label}: ${c.alt.ok ? 'accepted ✓' : 'rejected'}.`;
  else if (c.stage === 'rules') alt.textContent = `Rejected in the editor in ${Math.max(1, c.check_ms)} ms, before any planning. The replay shows what the physics would do.`;
  else if (c.ok) alt.textContent = `Assembly search ${Math.round(c.plan_ms)} ms, full check ${(c.check_ms / 1000).toFixed(1)} s.`;
  host.appendChild(el);
  const canvas = el.querySelector('canvas'), ctx = canvas.getContext('2d');

  /* ---------- scene ---------- */
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x20242c, 1.3));
  const key = new THREE.DirectionalLight(0xfff3e0, 2.2);
  key.position.set(160, -220, 420); key.castShadow = true; key.shadow.mapSize.set(1024, 1024);
  Object.assign(key.shadow.camera, { left: -200, right: 200, top: 200, bottom: -200, near: 10, far: 1200 });
  key.shadow.bias = -0.0004;
  scene.add(key, key.target);

  // build plate (the real one is 240 x 200 mm) with a 10 mm grid
  const plate = new THREE.Mesh(new THREE.BoxGeometry(240, 200, 3), new THREE.MeshStandardMaterial({ color: 0x1f3d8a, roughness: 0.85 }));
  plate.position.z = -1.5; plate.receiveShadow = true; scene.add(plate);
  const gp = [];
  for (let x = -120; x <= 120; x += 10) gp.push(x, -100, 0.05, x, 100, 0.05);
  for (let y = -100; y <= 100; y += 10) gp.push(-120, y, 0.05, 120, y, 0.05);
  const gg = new THREE.BufferGeometry(); gg.setAttribute('position', new THREE.Float32BufferAttribute(gp, 3));
  scene.add(new THREE.LineSegments(gg, new THREE.LineBasicMaterial({ color: 0x9db7ff, transparent: true, opacity: 0.16 })));

  // blocks, indexed by structure id
  const blocks = c.blocks.map((b, i) => {
    const mat = new THREE.MeshStandardMaterial({ color: srgb(COLORS[b.kind]), roughness: 0.55, metalness: 0.05, transparent: true });
    const m = new THREE.Mesh(new THREE.BoxGeometry(...b.dims), mat);
    m.castShadow = m.receiveShadow = true;
    m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.35 })));
    m.userData.base = mat.color.clone();
    const tag = label(i); scene.add(tag);
    scene.add(m);
    return { m, tag, pose: b.pose, top: halfExt(b)[2] + 2 };
  });
  // nominal targets as faint outlines (useful where blocks were deliberately misplaced)
  if (c.offsets) c.blocks.forEach(b => {
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(...b.dims)), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 }));
    setPose(e, b.pose); scene.add(e);
  });

  // gripper: Hand-E collision boxes, one group per placement step
  const gripMats = {
    body: new THREE.MeshStandardMaterial({ color: 0x8792a8, roughness: 0.6, metalness: 0.1, transparent: true, opacity: 0.22, depthWrite: false }),
    finger: new THREE.MeshStandardMaterial({ color: 0xc3c9d2, roughness: 0.35, metalness: 0.6, transparent: true }),
  };
  const gripper = new THREE.Group(); scene.add(gripper);
  const gboxes = c.grip[0].closed.map(b => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(...b.size), b.finger ? gripMats.finger.clone() : gripMats.body);
    m.castShadow = !!b.finger; gripper.add(m);
    if (!b.finger) m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), gripEdge = gripEdge || new THREE.LineBasicMaterial({ color: isLight() ? 0x56627a : 0xaab6d0, transparent: true, opacity: 0.35 })));
    return m;
  });

  // stair: centre of mass of the load carried by block 1, dropped onto block 0
  let comMark = null;
  if (c.stage === 'rules') {
    // block `err` and everything above it: their joint centre of mass must lie over the contact patch
    // between `err` and the block(s) it rests on (structure.validate, rule R5)
    const err = c.errors[0].block, eb = c.blocks[err], eh = halfExt(eb);
    const above = c.blocks.filter(b => b.pose[2] >= eb.pose[2] - 0.1);
    const com = [0, 1, 2].map(k => above.reduce((s, b) => s + b.pose[k], 0) / above.length);
    const base = eb.pose[2] - eh[2];
    let lo = [eb.pose[0] - eh[0], eb.pose[1] - eh[1]], hi = [eb.pose[0] + eh[0], eb.pose[1] + eh[1]];
    c.blocks.forEach(b => {
      const h = halfExt(b);
      if (Math.abs(b.pose[2] + h[2] - base) > 0.5) return;
      lo = [Math.max(lo[0], b.pose[0] - h[0]), Math.max(lo[1], b.pose[1] - h[1])];
      hi = [Math.min(hi[0], b.pose[0] + h[0]), Math.min(hi[1], b.pose[1] + h[1])];
    });
    const mk = (color, extra = {}) => Object.assign({ color, depthTest: false, transparent: true }, extra);
    comMark = new THREE.Group();
    const dot = new THREE.Mesh(new THREE.SphereGeometry(4, 20, 12), new THREE.MeshBasicMaterial(mk(0xff4d4d)));
    dot.position.set(...com);
    const lg = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...com), new THREE.Vector3(com[0], com[1], base)]);
    const line = new THREE.Line(lg, new THREE.LineDashedMaterial(mk(0xff4d4d, { dashSize: 3, gapSize: 2 })));
    line.computeLineDistances();
    const hit = new THREE.Mesh(new THREE.RingGeometry(3.5, 6, 28), new THREE.MeshBasicMaterial(mk(0xff4d4d, { side: THREE.DoubleSide })));
    hit.position.set(com[0], com[1], base + 0.2);
    const patch = new THREE.Mesh(new THREE.PlaneGeometry(hi[0] - lo[0], hi[1] - lo[1]), new THREE.MeshBasicMaterial(mk(0xfdb515, { opacity: 0.35, side: THREE.DoubleSide })));
    patch.position.set((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, base + 0.1);
    const edge = new THREE.LineSegments(new THREE.EdgesGeometry(patch.geometry), new THREE.LineBasicMaterial(mk(0xfdb515)));
    edge.position.copy(patch.position);
    [dot, line, hit, patch, edge].forEach(o => { o.renderOrder = 11; comMark.add(o); });
    scene.add(comMark);
  }

  /* ---------- camera: orthographic, same scale everywhere ---------- */
  const xs = c.blocks.map(b => b.pose[0]), ys = c.blocks.map(b => b.pose[1]);
  const ctr = new THREE.Vector3((Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2, 62);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 3000);
  camera.up.set(0, 0, 1);
  const dir = new THREE.Vector3(0.55, -1, 0.8).normalize();
  camera.position.copy(ctr).addScaledVector(dir, 900); camera.lookAt(ctr);
  key.target.position.copy(ctr);
  function size() {
    const r = canvas.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1);
    canvas.width = Math.max(2, Math.round(r.width * dpr)); canvas.height = Math.max(2, Math.round(r.height * dpr));
    const a = r.width / Math.max(1, r.height);
    camera.top = VIEW_H / 2; camera.bottom = -VIEW_H / 2; camera.left = -VIEW_H * a / 2; camera.right = VIEW_H * a / 2;
    camera.updateProjectionMatrix();
  }
  addEventListener('resize', size); size();

  /* ---------- timeline ---------- */
  const order = c.order, S = c.stages, nS = order.length;
  const PRO = c.stage === 'rules' ? 3.6 : 0;
  const starts = []; let T = PRO;
  S.forEach((st, k) => {
    starts.push(T);
    const phys = st.frames ? (st.frames.length - 1) / PHYS_HZ : 0;
    T += DESC + Math.max(OPEN + RET, phys) + (k === c.failed_stage ? 0.2 : 0);
  });
  const endBuild = T; T += HOLD;
  // blocks that end up displaced in a failing stage are tinted red
  const fallen = new Set();
  if (c.failed_stage != null) {
    const fr = S[c.failed_stage].frames, f0 = fr[0], f1 = fr[fr.length - 1];
    f1.forEach((p, j) => { if (Math.hypot(p[0] - f0[j][0], p[1] - f0[j][1], p[2] - f0[j][2]) > 3) fallen.add(order[j]); });
  }
  const hitBlock = c.stage === 'assembly' ? +((c.grip[nS - 1].why || '').split(' ')[1]) : null;
  let hitSide = null;                    // the finger (l / r) that ends up next to the block it hits
  if (hitBlock != null) {
    const hb = c.blocks[hitBlock].pose, d = n => { const p = c.grip[nS - 1].open.find(b => b.name === n).pose; return Math.hypot(p[0] - hb[0], p[1] - hb[1]); };
    hitSide = d('finger_l_pad') < d('finger_r_pad') ? 'finger_l' : 'finger_r';
  }

  function lerpBoxes(a, b, u, dz, op, red) {
    gboxes.forEach((m, j) => {
      const pa = a[j].pose, pb = b[j].pose;
      m.position.set(pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u, pa[2] + (pb[2] - pa[2]) * u + dz);
      m.quaternion.set(pa[4], pa[5], pa[6], pa[3]);
      m.material.opacity = m.material === gripMats.body ? 0.22 * op : op;
      if (m.material !== gripMats.body) m.material.color.set(red && hitSide && a[j].name.startsWith(hitSide) ? RED : 0xc3c9d2);
    });
    gripper.visible = op > 0.01;
  }

  function update(t) {
    blocks.forEach(b => { b.m.visible = false; b.tag.visible = false; b.m.material.color.copy(b.m.userData.base); b.m.material.opacity = 1; });
    gripper.visible = false;
    if (comMark) comMark.visible = false;
    ov.textContent = '';
    el.classList.toggle('done', t >= endBuild);

    if (t < PRO) {                                    // rules prologue: the design as drawn, and why R5 rejects it
      ov.textContent = 'Design rule R5: centre of mass vs. support';
      blocks.forEach((b, i) => {
        const a = ease((t - i * 0.3) / 0.4);
        if (a <= 0) return;
        b.m.visible = b.tag.visible = true; setPose(b.m, b.pose); b.m.position.z += (1 - a) * 25; b.m.material.opacity = a;
        b.tag.position.copy(b.m.position); b.tag.position.z += b.top;
      });
      if (t > 1.2) {
        comMark.visible = true;
        blocks[c.errors[0].block].m.material.color.lerp(RED, 0.55);
      }
      return;
    }
    if (c.stage === 'rules') ov.textContent = 'Physics replay, for illustration';

    let k = nS - 1;
    for (let i = 0; i < nS; i++) if (t >= starts[i]) k = i;
    const st = S[k], tau = t - starts[k];
    const show = (j, p) => { const b = blocks[order[j]]; b.m.visible = b.tag.visible = true; setPose(b.m, p); b.tag.position.copy(b.m.position); b.tag.position.z += b.top; };

    // blocks placed in earlier stages: last physics frame of the previous stage
    if (k > 0) S[k - 1].frames[S[k - 1].frames.length - 1].forEach((p, j) => show(j, p));
    const g = c.grip[k];
    if (tau < DESC) {                                 // carry the block down with closed fingers
      const dz = (1 - ease(tau / DESC)) * LIFT;
      const p = st.frames ? st.frames[0][k].slice() : c.blocks[order[k]].pose.slice();
      p[2] += dz; show(k, p);
      lerpBoxes(g.closed, g.closed, 0, dz, 1);
      return;
    }
    if (!st.frames) {                                 // assembly failure: the fingers open into a neighbour
      show(k, c.blocks[order[k]].pose);
      const u = ease((tau - DESC) / OPEN);
      lerpBoxes(g.closed, g.open, u, 0, 1, u >= 1);
      if (u >= 1) {
        blocks[hitBlock].m.material.color.lerp(RED, 0.6);
        ov.textContent = `Fully open fingers (${D.open_mm} mm) hit block ${hitBlock}`;
      }
      return;
    }
    const fr = st.frames, fi = Math.min(fr.length - 1, (tau - DESC) * PHYS_HZ);
    const i0 = Math.floor(fi), i1 = Math.min(fr.length - 1, i0 + 1), a = fi - i0;
    fr[i0].forEach((p0, j) => {
      const p1 = fr[i1][j];
      const q0 = new THREE.Quaternion(p0[4], p0[5], p0[6], p0[3]), q1 = new THREE.Quaternion(p1[4], p1[5], p1[6], p1[3]);
      q0.slerp(q1, a);
      const p = [p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a, p0[2] + (p1[2] - p0[2]) * a, q0.w, q0.x, q0.y, q0.z];
      show(j, p);
    });
    const u = (tau - DESC) / OPEN;
    if (u < 1) lerpBoxes(g.closed, g.open, ease(u), 0, 1);
    else { const r = (tau - DESC - OPEN) / RET; if (r < 1) lerpBoxes(g.open, g.open, 0, ease(r) * LIFT * 1.4, 1 - Math.max(0, r - 0.6) / 0.4); }
    if (k === c.failed_stage && tau - DESC > 0.35) {
      fallen.forEach(i => blocks[i].m.material.color.lerp(RED, Math.min(0.6, (tau - DESC - 0.35) * 1.5)));
      if (c.stage === 'physics') ov.textContent = `Every block misplaced by ${D.tol_mm} mm: collapses when block ${order[k]} is added`;
    }
  }

  const P = { canvas, ctx, scene, camera, update, T, t: 0, visible: false };
  new IntersectionObserver(es => { P.visible = es[0].isIntersecting; if (P.visible) size(); }, { threshold: 0.05 }).observe(el);
  return P;
}
