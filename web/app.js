import * as THREE from 'three';
import { bindWorkspaceEditor } from './workspace-editor.js';
const COLORS = {};
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

async function api(path, body) {
  const opt = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  let data = null;
  try { data = await r.json(); } catch (e) { /* no body */ }
  if (!r.ok) throw new Error((data && data.detail) || `${r.status} ${r.statusText}`);
  return data;
}

let toastTimer = null;
function toast(msg, isErr = false, ms = 3800) {
  const t = $('#toast');
  t.textContent = msg;
  t.className = isErr ? 'err' : '';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add('hidden'), ms);
}
const logEl = $('#log');
function logLine(text, cls = '') {
  const s = document.createElement('span');
  if (cls) s.className = cls;
  s.textContent = text + '\n';
  logEl.appendChild(s);
  logEl.scrollTop = logEl.scrollHeight;
}

// ------------------------------------------------------------------ state
let CFG = null;
let DIM = [50, 25, 10];
let PLATE = [240, 200];
const SNAP = 5;
const S = {
  blocks: [], sel: null, tool: null, kind: null, yaw: 0, history: [], check: null, tab: 'design',
  jobId: null, logNext: 0, jobState: 'idle', simVideo: null, simImage: null, status: null, connected: false, geomFilled: false,
};

function ext(orient, yaw, kind) {
  const [L, W, T] = CFG?.block_sets[kind]?.mm || DIM;
  const e = { flat: [L, W, T], side: [L, T, W], upright: [W, T, L] }[orient];
  return yaw === 90 ? [e[1], e[0], e[2]] : [e[0], e[1], e[2]];
}
const lo = (b) => { const e = ext(b.orient, b.yaw, b.kind); return [b.x - e[0] / 2, b.y - e[1] / 2, b.z - e[2] / 2]; };
const hi = (b) => { const e = ext(b.orient, b.yaw, b.kind); return [b.x + e[0] / 2, b.y + e[1] / 2, b.z + e[2] / 2]; };

function dropZ(orient, yaw, x, y, ignore, kind) {
  const e = ext(orient, yaw, kind);
  let top = 0;
  for (const b of S.blocks) {
    if (b.id === ignore) continue;
    const l = lo(b), h = hi(b);
    if (Math.min(x + e[0] / 2, h[0]) - Math.max(x - e[0] / 2, l[0]) > 1e-3 &&
        Math.min(y + e[1] / 2, h[1]) - Math.max(y - e[1] / 2, l[1]) > 1e-3) top = Math.max(top, h[2]);
  }
  return top + e[2] / 2;
}

function snapXY(orient, yaw, x, y, ignore, kind) {
  const e = ext(orient, yaw, kind);
  const out = [x, y];
  for (const ax of [0, 1]) {
    const o = 1 - ax;
    let v = Math.round((out[ax] - e[ax] / 2) / SNAP) * SNAP + e[ax] / 2;         // lattice
    let best = 4.5;
    for (const b of S.blocks) {
      if (b.id === ignore) continue;
      const eb = ext(b.orient, b.yaw, b.kind), c = [b.x, b.y];
      if (Math.abs(c[o] - out[o]) > (eb[o] + e[o]) / 2 + 12) continue;             // only nearby blocks attract
      const cands = [c[ax], c[ax] - eb[ax] / 2 + e[ax] / 2, c[ax] + eb[ax] / 2 - e[ax] / 2,
                     c[ax] + eb[ax] / 2 + e[ax] / 2, c[ax] - eb[ax] / 2 - e[ax] / 2];
      for (const cnd of cands) {
        const d = Math.abs(cnd - out[ax]);
        if (d < best) { best = d; v = cnd; }
      }
    }
    const lim = PLATE[ax] / 2 - e[ax] / 2;
    out[ax] = Math.max(-lim, Math.min(lim, v));
  }
  return out;
}

const hasOnTop = (id) => {
  const a = S.blocks.find((b) => b.id === id);
  if (!a) return false;
  const la = lo(a), ha = hi(a);
  return S.blocks.some((b) => {
    if (b.id === id) return false;
    const l = lo(b), h = hi(b);
    return Math.abs(l[2] - ha[2]) < 0.01 && Math.min(ha[0], h[0]) - Math.max(la[0], l[0]) > 1e-3 &&
           Math.min(ha[1], h[1]) - Math.max(la[1], l[1]) > 1e-3;
  });
};

// ------------------------------------------------------------------ three.js scene (z up, millimetres)
const canvas = $('#three');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(36, 1, 5, 6000);
camera.up.set(0, 0, 1);
camera.position.set(150, -300, 235);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0, 30);
controls.maxPolarAngle = Math.PI / 2 - 0.03;
controls.minDistance = 120; controls.maxDistance = 1400;
controls.update();

scene.add(new THREE.HemisphereLight(0xffffff, 0x39424f, 1.15));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(160, -220, 420);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -220, right: 220, top: 220, bottom: -220, near: 50, far: 900 });
scene.add(sun);

let plate = null;
const plateGroup = new THREE.Group();
scene.add(plateGroup);
function groundText(text, color = '#d9cdb8', px = 64, height = 13) {
  // text painted flat on the table (never hides the blocks)
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  ctx.font = `700 ${px}px sans-serif`;
  c.width = Math.ceil(ctx.measureText(text).width) + 24; c.height = px + 24;
  ctx.font = `700 ${px}px sans-serif`; ctx.fillStyle = color; ctx.textBaseline = 'middle';
  ctx.fillText(text, 12, c.height / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = 8;
  const m = new THREE.Mesh(new THREE.PlaneGeometry(height * c.width / c.height, height),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.8, depthWrite: false }));
  m.raycast = () => {};
  return m;
}
function buildPlate() {
  plateGroup.clear();
  const [w, h] = PLATE;
  plate = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshStandardMaterial({ color: 0x232a33, roughness: 0.95 }));
  plate.receiveShadow = true;
  plate.position.z = -0.05;
  plateGroup.add(plate);
  const table = new THREE.Mesh(new THREE.PlaneGeometry(w + 700, h + 700), new THREE.MeshStandardMaterial({ color: 0x7c6a52, roughness: 1 }));
  table.position.z = -0.4; table.receiveShadow = true;
  plateGroup.add(table);
  const mk = (step, color, op) => {
    const pts = [];
    for (let x = -w / 2; x <= w / 2 + 1e-6; x += step) pts.push(x, -h / 2, 0.05, x, h / 2, 0.05);
    for (let y = -h / 2; y <= h / 2 + 1e-6; y += step) pts.push(-w / 2, y, 0.05, w / 2, y, 0.05);
    const gm = new THREE.BufferGeometry();
    gm.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    plateGroup.add(new THREE.LineSegments(gm, new THREE.LineBasicMaterial({ color, transparent: true, opacity: op })));
  };
  mk(10, 0x55616f, 0.35); mk(50, 0x7d8b9c, 0.6);
  const lbl = groundText('▲  ROBOT  ▲');
  lbl.position.set(0, h / 2 + 14, -0.2);
  plateGroup.add(lbl);
  const l2 = groundText('front (you)', '#c9bda6', 64, 10);
  l2.position.set(0, -h / 2 - 11, -0.2);
  plateGroup.add(l2);
}

const blockGroup = new THREE.Group();
scene.add(blockGroup);
const MAT = {
  block: (kind) => new THREE.MeshStandardMaterial({ color: COLORS[kind], roughness: 0.55, metalness: 0.0 }),
  edge: new THREE.LineBasicMaterial({ color: 0x4b5563 }),
  edgeSel: new THREE.LineBasicMaterial({ color: 0x4f9cf9 }),
};
function makeMesh(b) {
  const e = ext(b.orient, b.yaw, b.kind);
  const gm = new THREE.BoxGeometry(e[0], e[1], e[2]);
  const m = new THREE.Mesh(gm, MAT.block(b.kind));
  m.castShadow = true; m.receiveShadow = true;
  m.position.set(b.x, b.y, b.z);
  m.userData.id = b.id;
  m.userData.kind = b.kind;
  const ed = new THREE.LineSegments(new THREE.EdgesGeometry(gm), MAT.edge);
  ed.raycast = () => {};
  m.add(ed);
  return m;
}
const ghost = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0x4f9cf9, transparent: true, opacity: 0.55 }));
ghost.visible = false;
scene.add(ghost);
let ghostSpec = null;
function showGhost(spec, ok = true) {
  ghostSpec = spec;
  if (!spec) { ghost.visible = false; return; }
  const e = ext(spec.orient, spec.yaw, spec.kind);
  ghost.scale.set(e[0], e[1], e[2]);
  ghost.position.set(spec.x, spec.y, spec.z);
  ghost.material.color.set(ok ? 0x4f9cf9 : 0xf2545b);
  ghost.visible = true;
}

function rebuildMeshes() {
  blockGroup.clear();
  for (const b of S.blocks) blockGroup.add(makeMesh(b));
  paintBlocks();
  const lab = $('#labels');
  lab.innerHTML = '';
  for (const b of S.blocks) { const d = document.createElement('div'); d.dataset.id = b.id; d.textContent = b.id; lab.appendChild(d); }
  $('#countLbl').textContent = CFG ? `${S.blocks.length} / ${CFG.max_blocks}` : '';
}
function paintBlocks(hover = null) {
  const bad = new Set((S.check && S.check.errors || []).map((e) => e.block).filter((v) => v !== null && v !== undefined));
  for (const m of blockGroup.children) {
    const id = m.userData.id;
    const sel = id === S.sel, isBad = bad.has(id), hov = id === hover;
    m.material.color.set(isBad ? 0xf7b0b3 : COLORS[m.userData.kind]);
    m.material.emissive.set(hov ? 0x2d6fd0 : sel ? 0x173a6b : 0x000000);
    m.children[0].material = sel || hov ? MAT.edgeSel : MAT.edge;
    m.material.opacity = (S.drag && S.drag.moved && S.drag.id === id) ? 0.25 : 1;
    m.material.transparent = m.material.opacity < 1;
  }
  for (const d of $$('#labels div')) d.className = bad.has(+d.dataset.id) ? 'err' : '';
}

function resize() {
  const r = $('#view').getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / Math.max(r.height, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
const v3 = new THREE.Vector3();
function frame() {
  controls.update();
  renderer.render(scene, camera);
  if (S.tab === 'design' || !isMediaVisible()) {
    const r = canvas.getBoundingClientRect();
    for (const d of $$('#labels div')) {
      const b = S.blocks.find((q) => q.id === +d.dataset.id);
      if (!b) continue;
      v3.set(b.x, b.y, hi(b)[2]).project(camera);
      d.style.left = `${(v3.x * 0.5 + 0.5) * r.width}px`;
      d.style.top = `${(-v3.y * 0.5 + 0.5) * r.height - 9}px`;
      d.style.display = v3.z < 1 ? '' : 'none';
    }
  }
  requestAnimationFrame(frame);
}
const isMediaVisible = () => $$('.media').some((m) => !m.classList.contains('hidden'));

$$('#viewBar button').forEach((b) => b.addEventListener('click', () => {
  const v = b.dataset.view;
  controls.target.set(0, 0, 30);
  if (v === 'top') camera.position.set(0, -1, 520);
  else if (v === 'front') camera.position.set(0, -480, 60);
  else camera.position.set(150, -300, 235);
  controls.update();
}));

// ------------------------------------------------------------------ editing
const raycaster = new THREE.Raycaster();
const ndc = new THREE.Vector2();
function pick(ev, excludeId = null) {
  const r = canvas.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const objs = blockGroup.children.filter((m) => m.userData.id !== excludeId);
  objs.push(plate);
  return raycaster.intersectObjects(objs, false)[0] || null;
}
function specFromHit(hit, orient, yaw, ignore, kind = S.kind) {
  const e = ext(orient, yaw, kind);
  let x = hit.point.x, y = hit.point.y;
  const n = hit.face ? hit.face.normal : { x: 0, y: 0, z: 1 };
  if (hit.object !== plate && Math.abs(n.z) < 0.5) { x += n.x * (e[0] / 2 + 0.01); y += n.y * (e[1] / 2 + 0.01); }
  [x, y] = snapXY(orient, yaw, x, y, ignore, kind);
  return { orient, yaw, kind, x, y, z: dropZ(orient, yaw, x, y, ignore, kind) };
}
function pushHistory() {
  S.history.push(JSON.stringify(structure()));
  if (S.history.length > 80) S.history.shift();
}
function remaining(kind) {
  return (CFG.inventory[kind] || 0) - S.blocks.filter(b => b.kind === kind).length;
}
let designRevision = 0;
function setBlocks(blocks, record = true) {
  const next = blocks.map((b, i) => {
    const kind = b.kind ?? CFG.default_kind;
    if (!Object.hasOwn(CFG.inventory, kind)) throw new Error(`Block ${i}: select the stock mode for ${kind} material.`);
    const yaw = ((Math.round(Number(b.yaw ?? 0)) % 180) + 180) % 180;
    if (!['upright', 'side', 'flat'].includes(b.orient) || ![0, 90].includes(yaw) ||
        ![b.x, b.y, b.z].every(v => v != null && Number.isFinite(Number(v)))) {
      throw new Error(`Block ${i}: invalid orientation or centre coordinates.`);
    }
    return { id: i, kind, orient: b.orient, yaw, x: +b.x, y: +b.y, z: +b.z };
  });
  if (record) pushHistory();
  ++designRevision;
  S.blocks = next;
  S.check = null;
  ++valSeq;
  if (S.sel !== null && S.sel >= S.blocks.length) S.sel = null;
  rebuildMeshes();
  renderVerdict();
  scheduleValidate();
}
function setTool(orient) {
  S.tool = orient;
  S.sel = null;
  $$('.tool').forEach((t) => t.classList.toggle('active', t.dataset.orient === orient));
  if (!orient) showGhost(null);
  paintBlocks();
  hint();
}
function hint() {
  const h = $('#viewHint');
  if (S.tab !== 'design') { h.textContent = ''; return; }
  h.textContent = S.tool ? `Placing ${S.kind} ${S.tool} blocks — click to drop, R rotates, Esc to finish`
    : 'Left-drag: orbit · right-drag: pan · wheel: zoom · drag a block to move it';
}

let down = null;
canvas.addEventListener('pointerdown', (ev) => {
  if (ev.button !== 0 || S.tab !== 'design') return;
  down = { x: ev.clientX, y: ev.clientY };
  if (!S.tool) {
    const hit = pick(ev);
    if (hit && hit.object !== plate) {
      S.sel = hit.object.userData.id;
      S.drag = { id: S.sel, moved: false, locked: hasOnTop(S.sel) };
      controls.enabled = false;
      canvas.setPointerCapture(ev.pointerId);
    }
    paintBlocks();
  }
});
canvas.addEventListener('pointermove', (ev) => {
  if (S.tab !== 'design') return;
  if (S.drag) {
    if (!S.drag.moved && Math.hypot(ev.clientX - down.x, ev.clientY - down.y) > 5) {
      if (S.drag.locked) { toast('This block carries other blocks — move those first.', true); S.drag = null; controls.enabled = true; return; }
      S.drag.moved = true;
      paintBlocks();
    }
    if (S.drag.moved) {
      const b = S.blocks.find((q) => q.id === S.drag.id);
      const hit = pick(ev, b.id);
      showGhost(hit ? specFromHit(hit, b.orient, b.yaw, b.id, b.kind) : null);
    }
  } else if (S.tool) {
    const hit = pick(ev);
    const full = CFG && remaining(S.kind) <= 0;
    showGhost(hit ? specFromHit(hit, S.tool, S.yaw, null) : null, !full);
  }
});
canvas.addEventListener('pointerup', (ev) => {
  if (ev.button !== 0 || S.tab !== 'design') return;
  const click = down && Math.hypot(ev.clientX - down.x, ev.clientY - down.y) <= 5;
  if (S.drag) {
    const d = S.drag;
    S.drag = null;
    controls.enabled = true;
    if (d.moved && ghostSpec) {
      const nb = S.blocks.map((b) => (b.id === d.id ? { ...b, ...ghostSpec } : b));
      showGhost(null);
      setBlocks(nb);
      S.sel = d.id;
    }
    showGhost(null);
    paintBlocks();
  } else if (S.tool && click && ghostSpec) {
    if (remaining(S.kind) <= 0) { toast(`All ${CFG.inventory[S.kind]} ${S.kind} blocks are already in the design.`, true); return; }
    setBlocks([...S.blocks, { ...ghostSpec }]);
    const hit = pick(ev);
    showGhost(hit ? specFromHit(hit, S.tool, S.yaw, null) : null);
  } else if (!S.tool && click) {
    const hit = pick(ev);
    if (!hit || hit.object === plate) { S.sel = null; paintBlocks(); }
  }
  down = null;
});
canvas.addEventListener('pointerleave', () => { if (S.tool) showGhost(null); });

function rotate() {
  if (S.tool) { S.yaw = S.yaw === 90 ? 0 : 90; if (ghostSpec) showGhost({ ...ghostSpec, yaw: S.yaw, z: dropZ(S.tool, S.yaw, ghostSpec.x, ghostSpec.y, null, S.kind) }); return; }
  if (S.sel === null) { S.yaw = S.yaw === 90 ? 0 : 90; return; }
  if (hasOnTop(S.sel)) { toast('This block carries other blocks — move those first.', true); return; }
  const b = S.blocks.find((q) => q.id === S.sel);
  const yaw = b.yaw === 90 ? 0 : 90;
  const [x, y] = snapXY(b.orient, yaw, b.x, b.y, b.id, b.kind);
  const sel = S.sel;
  setBlocks(S.blocks.map((q) => (q.id === b.id ? { ...q, yaw, x, y, z: dropZ(b.orient, yaw, x, y, b.id, b.kind) } : q)));
  S.sel = sel; paintBlocks();
}
function removeSel() {
  if (S.sel === null) return;
  if (hasOnTop(S.sel)) { toast('Remove the blocks resting on it first.', true); return; }
  const id = S.sel;
  S.sel = null;
  setBlocks(S.blocks.filter((b) => b.id !== id));
}
function undo() {
  if (!S.history.length) return;
  const prev = JSON.parse(S.history.pop());
  S.sel = null;
  setBlocks(prev.blocks, false);
  S.name = prev.name;
}
$$('.tool').forEach((t) => t.addEventListener('click', () => setTool(S.tool === t.dataset.orient ? null : t.dataset.orient)));
$('#rotBtn').addEventListener('click', rotate);
$('#delBtn').addEventListener('click', removeSel);
$('#undoBtn').addEventListener('click', undo);
$('#clearBtn').addEventListener('click', () => { S.sel = null; setBlocks([]); S.name = ''; });
window.addEventListener('keydown', (ev) => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName) || S.tab !== 'design') return;
  const k = ev.key.toLowerCase();
  if (k === 'u') setTool('upright'); else if (k === 's') setTool('side'); else if (k === 'f') setTool('flat');
  else if (k === 'r') rotate();
  else if (k === 'escape') { setTool(null); S.sel = null; paintBlocks(); }
  else if (k === 'delete' || k === 'backspace') { removeSel(); ev.preventDefault(); }
  else if (k === 'z' && (ev.ctrlKey || ev.metaKey)) { undo(); ev.preventDefault(); }
});

// ------------------------------------------------------------------ validation / plan
let valTimer = null, valSeq = 0;
function scheduleValidate() { clearTimeout(valTimer); valTimer = setTimeout(validate, 120); }
const structure = () => ({ name: S.name || '', blocks: S.blocks });
async function validate() {
  const seq = ++valSeq;
  if (!S.blocks.length) { S.check = null; renderVerdict(); return; }
  try {
    const res = await api('/api/validate', { structure: structure() });
    if (seq !== valSeq) return;
    S.check = res;
  } catch (e) {
    if (seq !== valSeq) return;
    S.check = { ok: false, errors: [{ block: null, msg: String(e.message) }], warnings: [] };
  }
  renderVerdict();
}
const MODE = { upright: 'place standing', side: 'place on edge', flat: 'place lying flat' };
const POSE = { upright: 'standing', side: 'on its long edge', flat: 'lying flat' };
// The stock a design needs when every block is picked in the pose it will rest in.
function directStock() {
  const need = {};
  for (const b of S.blocks) {
    const key = `${CFG.block_set === 'mixed' ? (b.kind || CFG.default_kind) + ' ' : ''}${POSE[b.orient]}`;
    need[key] = (need[key] || 0) + 1;
  }
  return Object.entries(need).sort().map(([what, n]) => `${n} ${what}`).join(' · ');
}
function appendMessages(parent, messages) {
  if (!messages.length) return;
  const ul = document.createElement('ul');
  for (const message of messages) {
    const li = document.createElement('li');
    li.textContent = message.msg;
    ul.appendChild(li);
  }
  parent.appendChild(ul);
}
function renderVerdict() {
  const v = $('#verdict'), pl = $('#planList');
  pl.innerHTML = '';
  const c = S.check;
  if (!c) { v.className = 'verdict'; v.textContent = S.blocks.length ? 'Checking structure…' : 'Add blocks, pick a preset or generate a structure.'; paintBlocks(); return; }
  if (c.ok) {
    v.className = 'verdict ok';
    const warnings = c.warnings || [];
    v.innerHTML = `<div class="t">✓ Buildable</div>${c.rules.count} blocks · ${c.rules.height_mm.toFixed(0)} mm tall · stable at every stage (physics check).`;
    const stock = document.createElement('div');
    stock.className = 'muted small';
    stock.textContent = `Stock for direct picks (add a spare of each): ${directStock()}`;
    v.appendChild(stock);
    appendMessages(v, warnings);
    for (const st of c.plan) {
      const li = document.createElement('li');
      li.innerHTML = `<span class="o">#${st.block} ${CFG.block_set === 'mixed' ? st.kind + ' ' : ''}${st.orient}</span><span class="m">${MODE[st.orient]}</span>`;
      li.addEventListener('mouseenter', () => paintBlocks(st.block));
      li.addEventListener('mouseleave', () => paintBlocks());
      pl.appendChild(li);
    }
  } else {
    v.className = 'verdict bad';
    v.innerHTML = '<div class="t">✗ Not buildable yet</div>';
    appendMessages(v, c.errors.slice(0, 6));
  }
  paintBlocks();
}

// ------------------------------------------------------------------ presets / generate / files
async function loadPreset(id) {
  const revision = ++designRevision;
  try {
    const s = await api(`/api/preset/${id}`);
    if (revision !== designRevision) return;
    setBlocks(s.blocks); S.name = s.name; setTool(null);
  } catch (e) { toast(e.message, true); }
}
$('#randBtn').addEventListener('click', async () => {
  const b = $('#randBtn'); b.disabled = true;
  const revision = ++designRevision;
  try {
    const n = $('#randN').value ? +$('#randN').value : null;
    const r = await api('/api/random', { n, seed: Math.floor(Math.random() * 1e9) });
    if (revision === designRevision) { setBlocks(r.structure.blocks); S.name = 'Random'; setTool(null); }
  } catch (e) { toast(e.message, true); }
  b.disabled = false;
});
$('#agentBtn').addEventListener('click', async () => {
  const b = $('#agentBtn'); b.disabled = true; b.textContent = '✨ thinking…';
  const revision = ++designRevision;
  $('#agentNote').textContent = '';
  try {
    const r = await api('/api/agent', { prompt: $('#agentPrompt').value, api_key: $('#agentKey').value });
    (r.log || []).forEach((l) => logLine('[agent] ' + l));
    if (revision !== designRevision) {
      $('#agentNote').textContent = 'Design changed while the agent was working.';
    } else if (!r.ok) { toast(r.error, true, 7000); $('#agentNote').textContent = r.error; } else {
      setBlocks(r.structure.blocks); S.name = r.structure.name; setTool(null);
      $('#agentNote').textContent = `“${r.structure.name}” — ${r.info.note || ''} (${r.info.model}, ${r.info.rounds} round${r.info.rounds > 1 ? 's' : ''})`;
      $('#agentKey').classList.add('hidden');
    }
  } catch (e) { toast(e.message, true, 7000); }
  b.disabled = false; b.textContent = '✨ Agent design';
});
$('#saveBtn').addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(structure(), null, 1)], { type: 'application/json' }));
  a.download = `${(S.name || 'structure').replace(/\W+/g, '_')}.json`;
  a.click();
});
$('#loadBtn').addEventListener('click', () => $('#fileIn').click());
$('#fileIn').addEventListener('change', async (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  try { const s = JSON.parse(await f.text()); setBlocks(s.blocks); S.name = s.name || ''; } catch (e) { toast(e.message, true); }
  ev.target.value = '';
});

// ------------------------------------------------------------------ tabs
function setTab(tab) {
  if (tab !== 'robot') workEditor.close();
  S.tab = tab;
  $$('#tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  $$('.tab').forEach((t) => t.classList.toggle('hidden', t.id !== `tab-${tab}`));
  updateView();
  hint();
  if (tab === 'sim') showSimulationStock();
  if (tab === 'robot' || tab === 'sim') refreshStatus();
}
function updateView() {
  const sim = S.tab === 'sim', rob = S.tab === 'robot';
  const simRunning = S.jobKind === 'sim' && S.jobState === 'running';
  $('#simStream').classList.toggle('hidden', !(sim && (simRunning || S.simImage)));
  $('#simVideo').classList.toggle('hidden', !(sim && !simRunning && S.simVideo));
  $('#camStream').classList.toggle('hidden', !(rob && S.connected));
  const media = isMediaVisible();
  $('#labels').classList.toggle('hidden', media);
  $('#viewBar').classList.toggle('hidden', media);
  if (!$('#simVideo').classList.contains('hidden')) $('#simVideo').play().catch(() => {});
  else $('#simVideo').pause();
}
$$('#tabs button').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));
$('#toSimBtn').addEventListener('click', () => { if (!S.check || !S.check.ok) { toast('Make the structure buildable first.', true); return; } setTab('sim'); });
$('#toRobotBtn').addEventListener('click', () => setTab('robot'));

// ------------------------------------------------------------------ simulation
$('#simSpeed').addEventListener('input', () => { $('#simSpeedLbl').textContent = `${$('#simSpeed').value}%`; });
async function startSim(twin = false) {
  if (!S.check || !S.check.ok) { toast('The structure is not buildable.', true); setTab('design'); return; }
  if (twin && !releaseTrimSaved()) return;
  const scanned = twin || $('#simTwin').checked;
  if (scanned && !S.status?.scan) { showSimulationStock(); return; }
  try {
    S.simVideo = null;
    S.simImage = null;
    $('#simResult').innerHTML = ''; $('#simSteps').innerHTML = ''; $('#toRobotBtn').classList.add('hidden');
    const stock = scanned ? { source: 'scan', scan_job: S.status.scan.job } : {
      source: 'random', blocks: +$('#simBlocks').value, seed: +$('#simSeed').value, stock_pose: $('#simStockPose').value
    };
    await api('/api/sim/start', { ...stock, structure: structure(), speed: +$('#simSpeed').value / 100,
      guard: $('#simGuard').checked, verify: $('#simVerify').checked, routes: $('#simRoutes').value, record_video: !twin });
    S.jobKind = 'sim'; S.jobState = 'running';
    $('#simStream').src = `/api/stream/sim?t=${Date.now()}`;
    updateView();
    pollJob();
  } catch (e) {
    if (scanned) refreshStatus();
    if (S.jobState !== 'running') {
      const status = $('#simStatus');
      const title = document.createElement('div');
      title.className = 't';
      title.textContent = 'Simulation did not start';
      status.className = 'verdict bad';
      status.replaceChildren(title, document.createTextNode(e.message));
    }
    toast(e.message, true, 6000);
  }
}
$('#simRun').addEventListener('click', () => startSim(false));

function renderSteps(el, steps, cur, wallTime = false) {
  el.innerHTML = '';
  (steps || []).forEach((st) => {
    const li = document.createElement('li');
    li.className = st.state || '';
    const label = document.createElement('span');
    label.className = 'o';
    label.textContent = `#${st.block} ${CFG.block_set === 'mixed' ? st.kind + ' ' : ''}${st.orient}`;
    const action = document.createElement('span');
    action.className = 'm';
    action.textContent = st.info?.reason || MODE[st.orient];
    const state = document.createElement('span');
    state.className = 'muted';
    // The report's historical plan_s field measures the entire wall-clock step, including execution and checks.
    const seconds = wallTime ? st.info?.plan_s : st.info?.robot_s;
    state.textContent = Number.isFinite(seconds) ? `${Math.round(seconds)}s` : (['skipped', 'failed'].includes(st.state) ? st.state : '');
    state.title = wallTime ? 'Elapsed time for this step' : 'Simulated robot motion';
    li.append(label, action, state);
    el.appendChild(li);
  });
}
function updateSim(j) {
  const st = $('#simStatus');
  const p = j.progress || {};
  if (j.state === 'running') {
    st.className = 'verdict run';
    const stage = p.steps ? `step ${Math.min((p.current ?? 0) + 1, p.steps.length)} / ${p.steps.length}${p.phase ? ' · ' + p.phase : ''}` : (p.stage || 'starting');
    st.innerHTML = `<div class="t">Simulating… ${stage}</div>`;
    appendRunStock(st, j);
  }
  renderSteps($('#simSteps'), p.steps, p.current);
}
function finishSim(j) {
  const st = $('#simStatus');
  const r = j.result;
  if (r && r.ok) {
    st.className = 'verdict ok';
    st.innerHTML = `<div class="t">✓ Simulation succeeded</div>${r.placement.length} blocks placed · simulation took ${j.elapsed.toFixed(0)} s · simulated robot motion ${r.report.robot_time.toFixed(0)} s`;
    $('#toRobotBtn').classList.remove('hidden');
  } else {
    st.className = 'verdict bad';
    const title = document.createElement('div');
    title.className = 't';
    title.textContent = `✗ ${j.state === 'stopped' ? 'Stopped' : 'Simulation failed'}`;
    st.replaceChildren(title, document.createTextNode(j.error || r?.report?.error || ''));
  }
  appendRunStock(st, j);
  if (r && r.placement && r.placement.length) {
    $('#simResult').innerHTML = '<table class="res"><tr><th>block</th><th>position error</th><th>angle error</th></tr>' +
      r.placement.map((e) => e.status === 'no_confirmed_placement'
        ? `<tr><td>#${e.block}</td><td colspan="2">No confirmed placement</td></tr>`
        : `<tr><td>#${e.block}</td><td>${e.pos_mm === null ? '–' : e.pos_mm.toFixed(2) + ' mm'}</td><td>${e.ang_deg === null ? '–' : e.ang_deg.toFixed(2) + '°'}</td></tr>`).join('') + '</table>';
  }
  S.simVideo = r?.video || null;
  S.simImage = r?.image || null;
  if (S.simVideo) $('#simVideo').src = S.simVideo;
  if (S.simImage) $('#simStream').src = S.simImage;
  else $('#simStream').removeAttribute('src');
  updateView();
}

// ------------------------------------------------------------------ jobs / log
let pollTimer = null;
function pollJob() { if (!pollTimer) pollTimer = setInterval(tickJob, 400); tickJob(); }
// Touch-off, jogging and "go to observe pose" move the arm without a job: keep Stop on screen while connected.
function showStop() { $('#stopBtn').classList.toggle('hidden', !(S.jobState === 'running' || S.connected)); }
async function tickJob() {
  let j;
  try { j = await api(`/api/job?since=${S.logNext}`); } catch (e) { return; }
  if (j.state === 'idle') { clearInterval(pollTimer); pollTimer = null; return; }
  if (j.id !== S.jobId) { S.jobId = j.id; S.logNext = 0; logLine(`── ${j.title} ──`, 'g'); return tickJob(); }
  for (const l of j.log) logLine(`${String(l.t.toFixed(1)).padStart(6)}s  ${l.text}`, /ERROR|FAILED/.test(l.text) ? 'e' : '');
  S.logNext = j.log_next;
  showQuestion(j.state === 'running' ? j.question : null);
  const was = S.jobState;
  S.jobKind = j.kind; S.jobState = j.state;
  const chip = $('#jobChip');
  chip.classList.remove('hidden');
  chip.className = 'chip ' + (j.state === 'running' ? 'run' : j.state === 'done' ? 'ok' : 'bad');
  chip.textContent = `${j.title}: ${j.state}${j.state === 'running' ? ` (${j.elapsed.toFixed(0)} s)` : ''}`;
  showStop();
  $('#logState').textContent = j.state === 'running' ? `· ${j.title}` : '';
  if (j.kind === 'sim') updateSim(j);
  if (j.kind === 'real') updateReal(j);
  if (j.kind === 'calib' && j.state === 'running') {
    const p = j.progress || {};
    const what = { probe: 'wrist wiggle', views: 'views around the tag', spin: 'spin check' }[p.stage] || '';
    $('#calibInfo').textContent = p.stage === 'table'
      ? 'Checking the tabletop around the calibration marker…'
      : p.total ? `moving… ${what} ${Math.min((p.done || 0) + 1, p.total)} / ${p.total}` : 'starting…';
  }
  if (j.state !== 'running') {
    clearInterval(pollTimer); pollTimer = null;
    if (was === 'running' || j.result || j.error) {
      if (j.kind === 'sim') finishSim(j);
      if (j.kind === 'real') finishReal(j);
      if (j.kind === 'calib') {
        if (j.state === 'done') {
          $('#calibInfo').textContent = j.result?.touch_carried
            ? 'Camera calibrated; the fingertip touch-off was carried over. Next: work areas or build.'
            : 'Camera calibrated. Next: fingertip touch-off.';
          toast($('#calibInfo').textContent, false, 6000);
        } else {
          const detail = j.error || 'The calibration was interrupted.';
          $('#calibInfo').textContent = `Calibration ${j.state}. ${detail} Use Pack latest task (ZIP) to save this run.`;
          toast(detail, true, 8000);
        }
      }
      if (j.kind === 'marker') { toast(j.error || 'Corner registered. Scan the table again.', !!j.error, 6500); }
      if (j.kind === 'scan') { const short = j.error || j.result?.inventory?.shortfall; if (short) toast(short, true, 12000); }
      refreshStatus();
    }
    updateView();
  }
}
// A running job can wait for the operator (e.g. a placement the wrist camera cannot confirm).
let askId = null;
function showQuestion(q) {
  const box = $('#askBox');
  if (!q) { box.classList.add('hidden'); askId = null; return; }
  if (q.id === askId) return;
  askId = q.id;
  $('#askTitle').textContent = q.title;
  $('#askText').textContent = q.text;
  $('#askBtns').replaceChildren(...q.options.map((o, i) => {
    const b = document.createElement('button');
    b.textContent = o.label;
    b.className = i === 0 ? 'go' : 'danger';
    b.addEventListener('click', async () => {
      try { await api('/api/job/answer', { id: q.id, choice: o.value }); box.classList.add('hidden'); }
      catch (e) { toast(e.message, true, 6000); }
    });
    return b;
  }));
  box.classList.remove('hidden');
  logLine(`>> waiting for you: ${q.title}`, 'e');
}
$('#stopBtn').addEventListener('click', async () => { try { await api('/api/stop', {}); toast('Stop requested.'); } catch (e) { toast(e.message, true); } });

// ------------------------------------------------------------------ real robot
async function act(path, body, okMsg) {
  try { const r = await api(path, body); if (okMsg) toast(okMsg); if (r && r.connected !== undefined) renderStatus(r); return r; } catch (e) { toast(e.message, true, 8000); logLine('ERROR: ' + e.message, 'e'); return null; }
}
let statusRequest = 0;
async function refreshStatus() {
  const request = ++statusRequest;
  try {
    const status = await api('/api/real/status');
    if (request === statusRequest) renderStatus(status);
  } catch (e) { /* server down */ }
}
function tick(id, state) { const t = $(`#tk-${id}`); if (t) t.className = 'tick' + (state ? ` ${state}` : ''); }
const trimInputs = { table: $('#trimTable'), stack: $('#trimStack') };
function showReleaseTrim(values) {
  if (!values || (S.savedTrim?.table === values.table && S.savedTrim?.stack === values.stack)) return;
  S.savedTrim = values;
  for (const [site, input] of Object.entries(trimInputs)) input.value = values[site];
}
function releaseTrimSaved() {
  const saved = Object.entries(trimInputs).every(([site, input]) => input.valueAsNumber === S.savedTrim?.[site]);
  if (!saved) toast('Save the release height adjustment before simulating or executing.', true);
  return saved;
}
$('#saveReleaseTrim').onclick = async () => {
  const values = {};
  for (const [site, input] of Object.entries(trimInputs)) {
    if (!input.reportValidity()) return;
    values[site] = input.valueAsNumber;
  }
  const res = await act('/api/real/release-trim', values);
  if (res) {
    showReleaseTrim(res.release_trim_mm);
    $('#releaseTrimNote').textContent = res.changed ? 'Saved. Run the simulation with this height.' : 'Saved.';
    refreshStatus();
  }
};
function markerText(check) {
  const stage = check.block == null ? check.phase : `block #${check.block}`;
  const delta = Number.isFinite(check.translation_mm) && Number.isFinite(check.yaw_deg)
    ? ` · XY ${check.translation_mm.toFixed(2)} mm · yaw ${check.yaw_deg.toFixed(2)}°` : '';
  return `${stage} · ${check.status}${delta} · ${check.message}`;
}
function renderStatus(st) {
  ++statusRequest;
  S.status = st;
  S.connected = !!st.connected;
  showStop();
  const busy = S.jobState === 'running';
  showReleaseTrim(st.release_trim_mm);
  $('#saveReleaseTrim').disabled = busy;
  $('#releaseHold').textContent = st.release_hold || '';
  $('#execBtn').disabled = busy || !!st.release_hold;
  $('#scanBtn').disabled = busy || !!st.release_hold;
  const done = (st.calibration && st.calibration.done) || {};
  const info = (st.calibration && st.calibration.info) || {};
  const b = st.bridge || {};
  const chips = [];
  const chip = (ok, text) => chips.push(`<span class="chip ${ok ? 'ok' : 'bad'}">${ok ? '✓' : '✗'} ${text}</span>`);
  if (!st.ros) chips.push('<span class="chip bad">ROS 2 not found in this terminal</span>');
  if (st.connected) {
    if (b.ok === false) chip(false, b.error || 'bridge error');
    else {
      chip(b.joint_age !== null && b.joint_age < 1, 'joint states');
      chip(!!b.controller, 'trajectory controller');
      chip(b.program_running !== false, b.program_running === null ? 'robot program (unknown)' : 'robot program running');
      chip(b.color_age !== null && b.color_age < 2, 'colour image');
      chip(b.depth_age !== null && b.depth_age < 2, b.depth_aligned ? 'aligned depth' : 'depth (not aligned)');
      chip(!!b.gripper, 'gripper service');
    }
  }
  $('#connChips').innerHTML = chips.join('');
  $('#connectBtn').textContent = st.connected ? 'Reconnect' : 'Connect';
  const healthy = st.connected && b.ok !== false && b.joint_age !== null && b.joint_age < 1 && b.controller && b.color_age !== null;
  tick('connect', healthy ? 'ok' : st.connected ? 'warn' : '');
  tick('gripper', done.gripper_axis ? 'ok' : st.connected ? 'warn' : '');
  tick('observe', done.observe ? 'ok' : '');
  tick('handeye', done.handeye ? 'ok' : '');
  tick('touch', done.touch ? 'ok' : done.handeye ? 'warn' : '');
  if (st.gripper) {
    const a = ((st.gripper.closing_axis_deg % 180) + 180) % 180;
    $('#dirInfo').textContent = done.gripper_axis
      ? `saved: the fingers close along the flange ${Math.abs(a - 90) < 45 ? 'x' : 'y'} axis (${a.toFixed(0)}°)` + (info.gripper_axis ? ` — you answered “${info.gripper_axis.answer === 'radial' ? 'one behind the other' : 'side by side'}”` : '')
      : 'not answered yet';
  }
  $('#forceNote').textContent = st.connected && !st.force
    ? `Waiting for wrist force on ${b.wrench_topic || '/force_torque_sensor_broadcaster/wrench'}. Auto touch needs current readings.`
    : 'Auto touch measures the table, approaches it and checks contact twice using wrist force.';
  tick('work', done.workspace ? 'ok' : done.table ? 'warn' : '');
  const pill = $('#gripState');
  const gripKnown = typeof st.gripper_closed === 'boolean';
  pill.textContent = gripKnown ? (st.gripper_closed ? 'closed' : 'open') : 'unknown';
  pill.disabled = busy || !st.connected || !gripKnown;
  $('#gripToggle').disabled = pill.disabled;
  if (st.release_hold) pill.disabled = true;
  $('#confirmGrip').classList.toggle('hidden', busy || !st.connected || (gripKnown && !st.release_hold));
  pill.classList.toggle('closed', !!st.gripper_closed);
  if (!S.geomFilled && st.gripper) {
    $('#g_open').value = (st.gripper.open_width * 1000).toFixed(1);
    $('#g_thick').value = (st.gripper.finger_thickness * 1000).toFixed(1);
    $('#g_width').value = (st.gripper.finger_width * 1000).toFixed(1);
    $('#g_len').value = (st.gripper.finger_length * 1000).toFixed(1);
    $('#g_axis').value = st.gripper.closing_axis_deg.toFixed(0);
    S.geomFilled = true;
  }
  if (info.handeye && done.handeye && !/moving|starting/.test($('#calibInfo').textContent)) {
    const h = info.handeye, t = h.tag || {};
    const robust = h.median_px !== undefined && h.median_px !== null;
    const good = robust ? h.median_px <= 3 : h.rms_px < 1.5 && h.spread_mm < 2.5;
    let txt = robust
      ? `<span style="color:var(--${good ? 'ok' : 'warn'})">${good ? '✓' : '⚠'} corner error median ${h.median_px.toFixed(2)} px</span> (${h.views} views)`
      : `<span style="color:var(--${good ? 'ok' : 'warn'})">${good ? '✓' : '⚠ loose:'} reprojection ${h.rms_px.toFixed(2)} px, spread ${h.spread_mm.toFixed(2)} mm</span> (${h.views} views)`;
    if (t.size) txt += `<br>tag ${(t.size * 1000).toFixed(1)} mm` + (t.size_motion ? ` · arm motion says ${(t.size_motion * 1000).toFixed(1)} mm` : '') + (t.scale_used ? ' <b>(using the motion estimate)</b>' : '');
    if (h.depth_ratio) txt += `<br>depth image reads ${((h.depth_ratio - 1) * 100).toFixed(1)} % vs. the tag` + (h.depth_fit ? ' — <b>corrected</b>' : ' — fine');
    if (h.lateral) txt += `<br>spin check: ${h.lateral.before_mm.toFixed(2)} → ${h.lateral.after_mm.toFixed(2)} mm`;
    if (info.table && info.table.depth_at_tag_mm !== undefined) txt += `<br>table at the tag: depth ${info.table.depth_at_tag_mm.toFixed(1)} mm / tag ${info.table.tag_z_mm.toFixed(1)} mm · tilt ${info.table.tilt_deg.toFixed(2)}°`;
    $('#calibInfo').innerHTML = txt;
  }
  if (info.touch && done.touch) $('#touchInfo').textContent = `gripper length flange → fingertip: ${info.touch.gripper_length_mm.toFixed(1)} mm (${info.touch.how || 'manual'})`;
  else if (done.handeye) $('#touchInfo').textContent = st.touch_ready ? 'Surface measured. Press Auto touch to check contact.' : 'Press Auto touch to calibrate the fingertips.';
  const ws = st.workspace;
  for (const opt of [$('#realVerify'), $('#simVerify')]) {
    if (ws?.corner_marker) opt.checked = true;
    opt.disabled = !!ws?.corner_marker;
    opt.parentElement.title = ws?.corner_marker
      ? 'After release the wrist checks the marker when visible. Block verification continues using depth when the marker is out of view.'
      : 'Use wrist depth to measure and correct each placement.';
  }
  $('#areaEdit').disabled = busy || !st.connected;
  $('#markerRegister').disabled = busy || !st.connected || !done.handeye || !done.touch || !done.workspace;
  $('#markerClear').disabled = busy || !st.connected || !ws?.corner_marker;
  // Status is polled repeatedly. Restore the saved values only when registration changes.
  const marker = ws?.corner_marker;
  const markerKey = marker ? JSON.stringify([marker.stamp, marker.corner, marker.size_mm, marker.mode]) : ws?.corner_marker_size_mm;
  if (ws && markerKey !== S.markerKey) {
    $('#markerSize').value = marker?.size_mm ?? ws.corner_marker_size_mm;
    if (marker) {
      $('#markerCorner').value = marker.corner;
      $('#markerMode').value = marker.mode || 'printed_corner';
      showMarkerMethod();
    }
  }
  S.markerKey = markerKey;
  if (busy || !st.connected) workEditor.close();
  if (!busy) $('#markerInfo').textContent = ws?.corner_marker
    ? `Registered · ID ${marker.marker_id} · ${marker.size_mm} mm · ${marker.mode === 'saved_area' ? 'tracking saved build area' : 'aligned corner ' + marker.corner}` + (st.last_marker_check ? ` · ${markerText(st.last_marker_check)}` : '')
    : 'No corner marker registered.';
  if (ws) {
    const f = (c) => `(${c[0].toFixed(3)}, ${c[1].toFixed(3)})`;
    $('#workInfo').innerHTML = `build ${f(ws.build.center)} · supply ${f(ws.supply.center)} (${ws.supply.size.map(v => Math.round(1000 * v)).join(' × ')} mm) · table z ${(ws.table_z * 1000).toFixed(1)} mm` +
      ((st.warnings || []).length ? `<br><span style="color:var(--warn)">${st.warnings.join('<br>')}</span>` : '');
  }
  if (st.scan) {
    $('#scanInfo').textContent = `${snapshotText(st.scan)} · ${st.scan.age.toFixed(0)} s ago`;
  }
  else {
    $('#scanInfo').textContent = st.scan_error ? `Last scan stopped. ${st.scan_error}` : '';
  }
  if (st.release_hold) {
    const info = $('#scanInfo');
    info.textContent = [`New scan blocked. ${st.release_hold}`, info.textContent].filter(Boolean).join(' · ');
  }
  showSimulationStock();
  $('#realSpeed').max = Math.round((st.max_speed || 1.0) * 100);
  if (st.connected && !$('#camStream').src.includes('/api/stream/camera')) $('#camStream').src = `/api/stream/camera?t=${Date.now()}`;
  updateView();
}
$('#connectBtn').addEventListener('click', async () => {
  const b = $('#connectBtn'); b.disabled = true; b.textContent = 'Connecting…';
  const r = await act('/api/real/connect', {});
  if (r) { $('#camStream').src = `/api/stream/camera?t=${Date.now()}`; if (r.fk_check_mm !== null && r.fk_check_mm !== undefined) { logLine(`kinematics check vs TF (base_link → wrist_3_link): ${r.fk_check_mm.toFixed(2)} mm`, r.fk_check_mm < 3 ? 'g' : 'e'); logLine(`gripper feedback (is something between the fingers?): ${r.gripper_feedback ? 'available' : 'not available - the camera check after every placement is used instead'}`); if (r.fk_check_mm > 6) toast(`Kinematic model is off by ${r.fk_check_mm.toFixed(1)} mm vs the robot TF — motions are blocked. See README.`, true, 12000); } else logLine('kinematics check skipped (TF base_link → wrist_3_link not available)'); }
  b.disabled = false; refreshStatus();
});
$('#gripToggle').addEventListener('click', () => {
  if (S.status?.release_hold && !window.confirm('Support the held block and clear the workspace before opening the gripper. Ready to open?')) return;
  act('/api/real/gripper', { action: 'toggle' });
});
$('#gripState').addEventListener('click', () => act('/api/real/gripper', { action: 'set', closed: !(S.status && S.status.gripper_closed) }));
$('#confirmGripOpen').addEventListener('click', () => act('/api/real/gripper', { action: 'set', closed: false }));
$('#confirmGripClosed').addEventListener('click', () => act('/api/real/gripper', { action: 'set', closed: true }));
$('#gripSave').addEventListener('click', () => act('/api/real/gripper', { action: 'geometry', open_width_mm: +$('#g_open').value,
  finger_thickness_mm: +$('#g_thick').value, finger_width_mm: +$('#g_width').value, finger_length_mm: +$('#g_len').value,
  closing_axis_deg: +$('#g_axis').value }, 'Gripper geometry saved.'));
$('#dirTang').addEventListener('click', () => act('/api/real/gripper', { action: 'direction', answer: 'tangential' }, 'Finger direction saved (side by side).'));
$('#dirRad').addEventListener('click', () => act('/api/real/gripper', { action: 'direction', answer: 'radial' }, 'Finger direction saved (one behind the other).'));
$('#alignBtn').addEventListener('click', async () => { if (await act('/api/real/gripper', { action: 'align' })) $('#alignAsk').classList.remove('hidden'); });
$('#alignYes').addEventListener('click', async () => { await act('/api/real/gripper', { action: 'axis_ok' }, 'Finger direction confirmed.'); $('#alignAsk').classList.add('hidden'); });
$('#alignNo').addEventListener('click', async () => { await act('/api/real/gripper', { action: 'rotate90' }, 'Closing axis rotated by 90°. Run the motion test again to verify.'); $('#alignAsk').classList.add('hidden'); S.geomFilled = false; });
$('#obsSave').addEventListener('click', () => act('/api/real/observe', { action: 'save' }, 'Observe pose saved.'));
$('#obsGo').addEventListener('click', () => act('/api/real/observe', { action: 'goto' }));
// Jog the arm to a better observe pose from the browser: freedrive is hard on a heavy arm.
const JOG = { w: { forward_mm: 1 }, s: { forward_mm: -1 }, a: { right_mm: -1 }, d: { right_mm: 1 },
              r: { up_mm: 1 }, f: { up_mm: -1 }, q: { yaw_deg: 1 }, e: { yaw_deg: -1 } };
const JOG_TURN = { 5: 3, 20: 10, 50: 15 };
let jogBusy = false;
function showView(view) {
  if (!view) return;
  const tilt = view.camera_tilt_deg < 3 ? 'looking straight down' : `tilted ${view.camera_tilt_deg.toFixed(0)}° from straight down`;
  $('#jogInfo').textContent = `Camera ${(view.camera_height_mm / 10).toFixed(1)} cm above the table, ${tilt}.`;
}
async function jogMove(body, button) {
  if (jogBusy) return;           // a held key repeats: drop presses until the current step has finished
  jogBusy = true;
  if (button) button.classList.add('active');
  try {
    const r = await api('/api/real/observe', body);
    renderStatus(r);
    showView(r.view);
  } catch (e) {
    if (!/still moving/.test(e.message)) { toast(e.message, true, 6000); logLine('ERROR: ' + e.message, 'e'); }
  } finally {
    jogBusy = false;
    if (button) button.classList.toggle('active', false);
  }
}
function jog(key) {
  const step = +$('#jogStep').value;
  const body = { action: 'jog' };
  for (const [name, sign] of Object.entries(JOG[key])) body[name] = sign * (name === 'yaw_deg' ? JOG_TURN[step] : step);
  jogMove(body, $(`.jogpad [data-jog="${key}"]`));
}
$$('.jogpad button').forEach((b) => b.addEventListener('click', () => jog(b.dataset.jog)));
$('#jogPointDown').addEventListener('click', () => jogMove({ action: 'point_down' }, $('#jogPointDown')));
$('#jogKeys').addEventListener('change', (ev) => $('#jogBox').classList.toggle('armed', ev.target.checked));
window.addEventListener('keydown', (ev) => {
  if (S.tab !== 'robot' || !$('#jogKeys').checked || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const el = document.activeElement;
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName) && el.id !== 'jogKeys') return;
  const k = ev.key.toLowerCase();
  if (k === 'escape') { api('/api/stop', {}).then(() => toast('Stop requested.')).catch((e) => toast(e.message, true)); return; }
  if (!JOG[k]) return;
  ev.preventDefault();
  jog(k);
});
$('#calibBtn').addEventListener('click', async () => {
  const input = $('#tagSize');
  if (input.validity.badInput || (input.value && !(input.valueAsNumber > 0))) {
    toast('Enter the measured black square side in millimetres, or leave it blank to estimate it.', true);
    input.focus();
    return;
  }
  const body = input.value ? { tag_size_mm: input.valueAsNumber } : {};
  if (await act('/api/real/calib/handeye', body)) { $('#calibInfo').textContent = 'starting…'; pollJob(); }
});
async function touch(btn, body) {
  const b = $(btn); b.disabled = true;
  const r = await act('/api/real/calib/touch', body);
  b.disabled = false;
  if (r && r.log) for (const l of r.log) logLine(l);
  if (r && r.msg) toast(r.msg, false, 6000);
  if (r && r.gripper_length_mm) toast(`Gripper length ${r.gripper_length_mm.toFixed(1)} mm saved.`, false, 5000);
  refreshStatus();
}
$('#tApproach').addEventListener('click', () => touch('#tApproach', { action: 'approach' }));
$('#tAuto').addEventListener('click', () => touch('#tAuto', { action: 'auto' }));
$$('.jog button').forEach((b) => b.addEventListener('click', () => act('/api/real/calib/touch', { action: 'jog', dz_mm: +b.dataset.dz })));
$('#tSet').addEventListener('click', () => touch('#tSet', { action: 'set' }));
async function packLabData(scope) {
  const buttons = [$('#bundleBtn'), $('#sessionBundleBtn')];
  const info = $('#bundleInfo');
  for (const button of buttons) button.disabled = true;
  info.textContent = 'Packing…';
  try {
    const r = await api('/api/real/bundle', { scope });
    const link = document.createElement('a');
    link.href = r.url;
    link.download = '';
    link.textContent = `Download ${r.job || r.session} (${r.size_mb.toFixed(1)} MB)`;
    const path = document.createElement('code');
    path.textContent = r.path;
    info.replaceChildren(link, document.createElement('br'), 'Saved on this computer as ', path);
  } catch (e) {
    info.textContent = e.message;
    toast(e.message, true, 8000);
  } finally {
    for (const button of buttons) button.disabled = false;
  }
}
$('#bundleBtn').addEventListener('click', () => packLabData('latest_job'));
$('#sessionBundleBtn').addEventListener('click', () => packLabData('session'));
const workEditor = bindWorkspaceEditor({ api, act, toast, defaultSupplySize: () => CFG.default_supply_size });
function scanLabel(timestamp) {
  if (!Number.isFinite(timestamp)) return 'Step 7 table scan';
  const captured = new Date(timestamp * 1000);
  return `Step 7 table scan · ${captured.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit' })}`;
}
function appendRunStock(element, job) {
  const source = job.result?.stock_source ?? job.progress?.stock_source;
  const line = document.createElement('div');
  line.className = 'muted small';
  if (source?.source === 'scan') line.textContent = `Used ${scanLabel(source.scanned_at)} · ${source.count} blocks`;
  else if (source?.source === 'random') line.textContent = `Used generated stock · ${source.count} blocks · ${source.starting_poses} starting poses · seed ${source.seed}`;
  else if (typeof job.result?.twin === 'boolean') line.textContent = job.result.twin ? 'Used the Step 7 table scan' : 'Used generated stock';
  if (line.textContent) element.append(line);
}
function snapshotText(scan) {
  if (!scan.counts) return scan.inventory ? `Scan inventory · ${inventoryText(scan.inventory)}` : `Scanned supply · ${scan.count} blocks`;
  const needed = {};
  for (const block of S.blocks) {
    const kind = block.kind || CFG.default_kind;
    needed[kind] = (needed[kind] || 0) + 1;
  }
  const kinds = new Set([...Object.keys(needed), ...Object.keys(scan.counts)]);
  const totals = [...kinds].map(k => `${k} ${scan.counts[k] || 0} scanned / ${needed[k] || 0} in current design`);
  if (scan.inventory?.unidentified_supply_regions) totals.push(`${scan.inventory.unidentified_supply_regions} unidentified supply regions`);
  if (scan.inventory?.shortfall) totals.push(`⚠ ${scan.inventory.shortfall}`);
  return `${scanLabel(scan.time)} · ${totals.join(' · ') || 'empty table'}`;
}
function showSimulationStock() {
  const scan = S.status?.scan;
  const twin = $('#simTwin').checked;
  $('#twinRow').classList.toggle('hidden', !scan && !twin);
  $('#simRun').disabled = twin && !scan;
  $('#simStockPose').disabled = twin;
  $('#simGeneratedStock').classList.toggle('hidden', twin);
  $('#simGeneratedPoses').classList.toggle('hidden', twin);
  const summary = $('#simScanSummary');
  summary.classList.toggle('hidden', !twin);
  if (twin) {
    summary.textContent = scan ? snapshotText(scan) : 'This scan is unavailable. Scan again in Step 7 or clear the option to generate a layout.';
  }
}
$('#simTwin').onchange = showSimulationStock;
$('#markerClear').onclick = () => act('/api/real/workspace/marker', { action: 'clear' }, 'Corner marker disabled.');
function showMarkerMethod() {
  const saved = $('#markerMode').value === 'saved_area';
  $('#markerSetupHint').textContent = saved
    ? 'Save the build area first. Fix the marker flat near the selected corner. Registration needs a view of the whole square to measure its offset and angle. Keep it fixed relative to the build area.'
    : 'Place the marker flat outside the selected corner. Align printed +X/+Y with the design axes and leave 5 mm from each black edge to the adjacent plate edge. Registration sets the build area from this fixture.';
  $('#markerRegister').textContent = saved ? 'Register marker for saved area' : 'Locate plate from marker';
}
$('#markerMode').onchange = showMarkerMethod;
$('#markerRegister').onclick = async () => {
  if (workEditor.active) { toast('Save or cancel the area preview first.', true); return; }
  const input = $('#markerSize'), size_mm = input.valueAsNumber, corner = $('#markerCorner').value;
  if (!Number.isFinite(size_mm) || size_mm <= 0) {
    toast('Enter a positive black square side in mm.', true);
    input.focus();
    return;
  }
  const mode = $('#markerMode').value;
  const method = mode === 'saved_area' ? 'The wrist will measure the marker relative to your saved build area.'
    : 'The printed axes and the 5 mm corner gap will set the build area position and heading.';
  if (!window.confirm(`Observe the ${size_mm} mm marker near ${corner}? ${method} Keep the workspace clear.`)) return;
  if (await act('/api/real/workspace/marker', {action:'register', corner, size_mm, mode})) pollJob();
};
$('#scanBtn').addEventListener('click', async () => {
  const params = { speed: +$('#realSpeed').value / 100, routes: $('#realRoutes').value };
  // Step 7 validates the design on the server even if the editor is still checking it.
  if (S.blocks.length && S.check?.ok !== false) params.structure = structure();
  if (await act('/api/real/scan', params)) pollJob();
});
$('#twinBtn').addEventListener('click', () => {
  if (!S.status || !S.status.scan) { toast('Scan the table first.', true); return; }
  if (!releaseTrimSaved()) return;
  $('#simTwin').checked = true;
  showSimulationStock();
  $('#simSpeed').value = $('#realSpeed').value;
  $('#simSpeedLbl').textContent = `${$('#simSpeed').value}%`;
  $('#simGuard').checked = $('#realGuard').checked;
  $('#simVerify').checked = $('#realVerify').checked;
  $('#simRoutes').value = $('#realRoutes').value;
  setTab('sim');
  startSim(true);
});
$('#realSpeed').addEventListener('input', () => { $('#realSpeedLbl').textContent = `${$('#realSpeed').value}%`; });
$('#execBtn').addEventListener('click', async () => {
  if (!S.check || !S.check.ok) { toast('The structure is not buildable.', true); return; }
  if (!releaseTrimSaved()) return;
  const turning = $('#realRoutes').value.split(',').includes('turn')
    ? '\n(turning tilts the wrist: the camera bracket comes closer to the table and the blocks)' : '';
  if (!window.confirm(`The real robot will start moving.\n\nPick routes: ${$('#realRoutes').selectedOptions[0].text}${turning}\n\n• leave correctly placed blocks on the build area for the wrist to check\n• nobody inside the workspace\n• one hand on the E-stop\n\nStart?`)) return;
  const body = { structure: structure(), speed: +$('#realSpeed').value / 100, verify: $('#realVerify').checked, guard: $('#realGuard').checked, routes: $('#realRoutes').value };
  let job;
  try {
    job = await api('/api/real/execute', body);
  } catch (e) {
    // The digital-twin rehearsal (②) is optional: Execute scans the table itself.
    if (!/simulate this structure/.test(e.message)
        || !window.confirm('There is no simulation with these settings yet (② Simulate with the scanned blocks).\n\nExecute without it? The run scans the table itself.')) {
      toast(e.message, true, 8000); logLine('ERROR: ' + e.message, 'e'); return;
    }
    job = await act('/api/real/execute', { ...body, skip_sim: true });
  }
  if (!job) return;
  $('#realResult').innerHTML = '';
  $('#runInventory').textContent = '';
  $('#placementCheck').textContent = '';
  pollJob();
});
function inventoryText(inventory) {
  const materials = Object.entries(inventory.by_kind).map(([kind, v]) => {
    const poses = Object.entries(v.poses).map(([pose, n]) => `${n} ${pose}`).join(', ');
    return `${kind} ${v.available} available${v.needed !== undefined ? ` / ${v.needed} needed` : ''}${poses ? ` (${poses})` : ''}`;
  });
  if (inventory.already_placed) materials.push(`${inventory.already_placed} already placed`);
  if (inventory.unconfirmed_targets?.length) {
    materials.push('unconfirmed occupied targets ' + inventory.unconfirmed_targets.map(i => '#' + i).join(', '));
  }
  if (inventory.unidentified_supply_regions) materials.push(`${inventory.unidentified_supply_regions} unidentified supply regions`);
  if (inventory.shortfall) materials.push(`⚠ ${inventory.shortfall}`);
  return materials.join(' · ');
}
function wristMeasurements(block) {
  if (!['ok', 'shifted', 'height'].includes(block.status)) return [];
  const view = block.views?.[block.decision_view];
  const pose = view || block;
  const values = [];
  if ((view || block.pose_verified !== false) && pose.offset_mm?.length === 2 &&
      pose.offset_mm.every(Number.isFinite) && Number.isFinite(pose.yaw_error_deg)) {
    values.push(`XY ${Math.hypot(...pose.offset_mm).toFixed(1)} mm`, `yaw ${Math.abs(pose.yaw_error_deg).toFixed(1)}°`);
  }
  if (block.height_referenced && Number.isFinite(block.top_dz_mm)) {
    values.push(`top ΔZ ${block.top_dz_mm.toFixed(1)} mm`);
    if (Number.isFinite(block.top_tilt_deg)) values.push(`top tilt ${block.top_tilt_deg.toFixed(1)}°`);
  }
  return values;
}
function updateReal(j) {
  const stock = j.progress?.inventory || j.result?.report?.inventory;
  $('#runInventory').textContent = stock ? `Execution scan · ${inventoryText(stock)}` : '';
  const z = j.progress?.release_height;
  const where = z?.release_site != null ? `block #${z.release_site}` : 'staging';
  $('#openingHeight').textContent = z ? `Last release · ${where} · fingertip Z in base frame · expected ${z.expected_open_z_mm.toFixed(1)} mm · measured ${z.measured_z_mm.toFixed(1)} mm` +
    (Number.isFinite(z.contact_z_mm) ? ` · contact ${z.contact_z_mm.toFixed(1)} mm` : '') : '';
  const check = j.progress?.placement_check;
  $('#placementCheck').textContent = check ? `Block #${check.block} · ${check.decision} · ` +
    check.views.map((v, i) => {
      const xy = v.offset_mm ? `XY ${Math.hypot(...v.offset_mm).toFixed(1)} mm` : '';
      const z = Number.isFinite(v.top_dz_mm) ? `top ΔZ ${v.top_dz_mm.toFixed(1)} mm` : '';
      return [`view ${i + 1} ${v.state}`, xy, z].filter(Boolean).join(', ');
    }).join(' / ') + (check.model ? ` · model (${check.model.views} view(s)): ` + (check.model.present === false ? 'absent'
      : `${check.model.kind || 'kind ?'}, lean ${Number(check.model.tilt_deg).toFixed(1)}°` +
        (check.model.confident ? '' : ', not sure')) : '') : '';
  if (j.progress?.build_marker) $('#markerInfo').textContent = markerText(j.progress.build_marker);
  renderSteps($('#realSteps'), (j.progress || {}).steps, (j.progress || {}).current, true); }
function finishReal(j) {
  const ok = j.result && j.result.ok;
  const result = document.createElement('div');
  result.className = `verdict ${ok ? 'ok' : 'bad'}`;
  const title = document.createElement('div');
  title.className = 't';
  title.textContent = ok ? '✓ Structure built' : `✗ ${j.state === 'stopped' ? 'Stopped' : 'Build incomplete'}`;
  result.append(title);
  if (!ok && j.error) result.append(document.createTextNode(j.error));
  if (!ok) {
    const resume = document.createElement('p');
    resume.textContent = 'Leave correctly placed blocks on the build area. After resolving the error, use ③ Execute with the same design. The wrist scans the table again and continues from the targets it can confirm.';
    result.append(resume);
  }
  if (Number.isFinite(j.elapsed)) {
    const timing = document.createElement('div');
    timing.textContent = `Execution elapsed ${Math.round(j.elapsed)} s`;
    const views = Object.values(j.progress?.camera_views || {});
    if (views.length) {
      const seconds = views.reduce((sum, v) => sum + v.wall_s, 0);
      const dedicated = j.progress.camera_views['look at the build corner marker']?.attempts || 0;
      timing.textContent += ` · moving to camera views and capturing: ${Math.round(seconds)} s · dedicated corner-marker visits: ${dedicated}`;
    }
    result.append(timing);
  }
  const checks = j.result?.report?.verify?.blocks || [];
  const hidden = checks.filter(b => b.status === 'occluded').map(b => '#' + b.block);
  const heightOnly = checks.filter(b => b.status === 'ok' && b.pose_verified === false &&
    !b.views?.[b.decision_view]?.offset_mm).map(b => '#' + b.block);
  if (hidden.length || heightOnly.length) {
    const visibility = document.createElement('div');
    visibility.textContent = [
      hidden.length ? `Covered at final check: ${hidden.join(', ')}` : '',
      heightOnly.length ? `Surface height confirmed, full pose unmeasured: ${heightOnly.join(', ')}` : '',
    ].filter(Boolean).join(' · ');
    result.append(visibility);
  }
  const rows = document.createElement('ul');
  for (const block of [...checks].sort((a, b) => a.block - b.block)) {
    const values = wristMeasurements(block);
    if (!values.length) continue;
    const row = document.createElement('li');
    row.textContent = `#${block.block} · ${values.join(' · ')}`;
    rows.append(row);
  }
  if (rows.childElementCount) {
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = 'Wrist measurements at last check';
    details.append(summary, rows);
    result.append(details);
  }
  $('#realResult').replaceChildren(result);
}
setInterval(() => { if (S.tab === 'robot' && S.connected && S.jobState !== 'running') refreshStatus(); }, 2500);

// ------------------------------------------------------------------ boot
(async function boot() {
  try {
    CFG = await api('/api/config');
  } catch (e) { toast('Cannot reach the server.', true, 10000); return; }
  DIM = CFG.block_mm; PLATE = CFG.build_size_mm;
  S.kind = CFG.default_kind;
  for (const [kind, spec] of Object.entries(CFG.block_sets)) {
    COLORS[kind] = new THREE.Color().setRGB(...spec.color, THREE.SRGBColorSpace).getHex();
  }
  if (CFG.block_set === 'mixed') {
    $('#materialRow').classList.remove('hidden');
    for (const kind of Object.keys(CFG.inventory)) {
      $('#material').add(new Option(`${kind} · ${CFG.block_sets[kind].mm[2]} mm`, kind));
    }
    $('#material').value = S.kind;
    $('#material').addEventListener('change', e => {
      S.kind = e.target.value;
      showGhost(null);
      hint();
    });
  }
  const sw = $('#blockSet');
  for (const name of CFG.block_modes) {
    const b = CFG.block_sets[name];
    const btn = document.createElement('button');
    btn.textContent = name;
    btn.title = b ? `Use ${b.mm.join(' × ')} mm blocks, up to ${b.max}` : 'Use both thicknesses in one structure';
    if (name === CFG.block_set) btn.classList.add('on');
    btn.disabled = !!CFG.block_set_locked;
    btn.addEventListener('click', async () => {
      if (name === CFG.block_set) return;
      try { await api('/api/blockset', { name }); window.location.reload(); } catch (e) { toast(e.message, true, 8000); }
    });
    sw.appendChild(btn);
  }
  buildPlate();
  resize();
  frame();
  const pr = $('#presets');
  for (const p of CFG.presets) {
    const b = document.createElement('button');
    b.textContent = `${p.title} (${p.count})`;
    b.addEventListener('click', () => loadPreset(p.id));
    pr.appendChild(b);
  }
  if (CFG.llm) $('#agentKey').classList.add('hidden');
  $('#simSpeed').value = Math.round(CFG.motion.speed * 100); $('#simSpeedLbl').textContent = `${$('#simSpeed').value}%`;
  $('#simBlocks').max = CFG.max_blocks;
  $('#simBlocks').value = CFG.max_blocks;
  $('#simGuard').checked = CFG.motion.guarded_place;
  $('#realGuard').checked = CFG.motion.guarded_place;
  const configured = [].concat(CFG.motion.routes || []).join(',').replace(/\s/g, '');
  if ([...$('#simRoutes').options].some((o) => o.value === configured)) $('#simRoutes').value = configured;
  for (const [site, input] of Object.entries(trimInputs)) {
    input.min = -CFG.motion.release_trim_limit_mm[site];
    input.max = CFG.motion.release_trim_limit_mm[site];
  }
  showReleaseTrim(CFG.motion.release_trim_mm);
  $('#randN').replaceChildren(new Option('auto size', ''));
  for (let n = 1; n <= CFG.max_blocks; n++) $('#randN').add(new Option(n, n));
  logLine(`ready · software ${CFG.software_revision || '?'} · OpenGL backend: ${CFG.gl || 'n/a'} · ROS 2: ${CFG.ros ? 'found' : 'not found (simulation only)'} · robot: ${CFG.robot_name}`);
  hint(); renderVerdict();
  await loadPreset('bridge');
  S.history = [];
  if (CFG.connected) refreshStatus();
  pollJob();
})();
