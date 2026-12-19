import * as THREE from './vendor/three.module.min.js';

/*
 * Pick-route viewer. Each clip is a recording of our executor (domino/executor.py) on the MuJoCo twin
 * building a one-block design with only the named route permitted, e.g. motion.routes = [same, knock]
 * with a standing supply block and a lying target. Robot meshes come from assets/rollout.json (the same
 * MuJoCo model as the hero); poses and the executor's own step labels come from assets/routes.json.
 */
const host = document.getElementById('routeView');
if (host) init();

const INFO = {
  same: 'The block already rests the way it will in the structure: one top-down pick, one top-down release.',
  turn: 'Pinch it with a pitched wrist and rotate it in the hand on the way: lying → standing.',
  knock: 'Push a standing block over on a free patch of the table, then pick it lying flat.',
  regrasp: 'Set it down on a free patch in another pose (here: standing), then pick it again with another grasp (here: a 35° side grasp).',
};
const SPEED = 2.2, HOLD = 1.2;
const b64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;

async function init() {
  const canvas = host.querySelector('canvas');
  const tabs = host.querySelector('.rv-tabs'), lab = host.querySelector('.rv-l'), bar = host.querySelector('.rv-bar i'), info = host.parentElement.querySelector('.rv-info');
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); } catch (e) { return; }
  renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.15;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 20); camera.up.set(0, 0, 1);
  scene.add(new THREE.HemisphereLight(0xd6e4ff, 0x1a1410, 1.15));
  const key = new THREE.DirectionalLight(0xfff1d6, 2.4);
  key.position.set(1.2, -0.8, 2.2); key.castShadow = true; key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { left: -0.8, right: 0.8, top: 0.8, bottom: -0.8, near: 0.5, far: 5 });
  key.shadow.bias = -0.0002; key.shadow.normalBias = 0.0015; key.target.position.set(0.4, -0.1, 0);
  scene.add(key, key.target);
  const rim = new THREE.DirectionalLight(0x6aa0ff, 0.9); rim.position.set(-1.2, 1.4, 1); scene.add(rim);

  const [twin, R] = await Promise.all([
    window.twinData || (window.twinData = fetch('assets/rollout.json').then(r => r.json())),
    fetch('assets/routes.json').then(r => r.json()),
  ]);

  /* robot + table from the twin model */
  const mats = {};
  const mat = rgba => mats[rgba] || (mats[rgba] = new THREE.MeshStandardMaterial({
    color: new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace), side: THREE.DoubleSide,
    roughness: (rgba[0] + rgba[1] + rgba[2]) / 3 > 0.6 ? 0.4 : 0.6, metalness: (rgba[0] + rgba[1] + rgba[2]) / 3 > 0.6 ? 0.25 : 0.1 }));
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
    const m = new THREE.Mesh(geo, mat(g.rgba));
    m.position.set(...g.pos); m.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
    m.castShadow = true; m.receiveShadow = g.t !== 'mesh';
    return m;
  }
  const nodes = {};
  for (const b of Object.values(twin.bodies)) {
    if (b.name.startsWith('block_')) continue;
    const grp = new THREE.Group();
    grp.position.set(...b.pos); grp.quaternion.set(b.quat[1], b.quat[2], b.quat[3], b.quat[0]);
    b.geoms.forEach(g => grp.add(geomMesh(g)));
    scene.add(grp); nodes[b.name] = grp;
  }

  /* clips */
  const clips = R.clips.map(c => {
    const blocks = {};
    for (const [name, b] of Object.entries(c.blocks)) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(...b.size), mat(b.rgba));
      m.castShadow = m.receiveShadow = true;
      m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.25 })));
      m.visible = false; scene.add(m); blocks[name] = m;
    }
    return { ...c, blocksMesh: blocks, P: new Int16Array(b64(c.P)), Q: new Int16Array(b64(c.Q)), dur: (c.n - 1) / R.hz };
  });
  tabs.innerHTML = clips.map((c, i) => `<button type="button" data-i="${i}">${c.name}</button>`).join('');

  let cur = 0, t = 0, auto = true;
  const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
  const tcp = new THREE.Vector3(), look = new THREE.Vector3(0.45, -0.15, 0.05);
  function select(i, manual) {
    clips[cur] && Object.values(clips[cur].blocksMesh).forEach(m => { m.visible = false; });
    cur = i; t = 0; if (manual) auto = false;
    Object.values(clips[cur].blocksMesh).forEach(m => { m.visible = true; });
    [...tabs.children].forEach((b, k) => b.classList.toggle('on', k === i));
    info.textContent = INFO[clips[i].name] + (clips[i].log.length ? '  Executor log: ' + clips[i].log.join(' · ') : '');
    apply(0, true);
  }
  tabs.addEventListener('click', e => { const b = e.target.closest('button'); if (b) select(+b.dataset.i, true); });

  function apply(time, snap) {
    const c = clips[cur], x = Math.min(c.n - 1, time * R.hz), i0 = Math.floor(x), i1 = Math.min(c.n - 1, i0 + 1), a = x - i0, nm = c.names.length;
    c.names.forEach((name, k) => {
      const n = nodes[name] || c.blocksMesh[name]; if (!n) return;
      const o0 = (i0 * nm + k) * 3, o1 = (i1 * nm + k) * 3, r0 = (i0 * nm + k) * 4, r1 = (i1 * nm + k) * 4;
      n.position.set((c.P[o0] + (c.P[o1] - c.P[o0]) * a) * 5e-5, (c.P[o0 + 1] + (c.P[o1 + 1] - c.P[o0 + 1]) * a) * 5e-5, (c.P[o0 + 2] + (c.P[o1 + 2] - c.P[o0 + 2]) * a) * 5e-5);
      qa.set(c.Q[r0 + 1], c.Q[r0 + 2], c.Q[r0 + 3], c.Q[r0]).normalize(); qb.set(c.Q[r1 + 1], c.Q[r1 + 2], c.Q[r1 + 3], c.Q[r1]).normalize();
      n.quaternion.slerpQuaternions(qa, qb, a);
    });
    let ev = c.events[0];
    for (const e of c.events) { if (e[0] <= time) ev = e; else break; }
    const txt = ev[0] && ev[1] ? (W < 500 ? ev[2] : `${ev[1].replace(/^Step 1\/1: /, '')} · ${ev[2]}`) : ev[1] || '';
    if (lab.textContent !== txt) lab.textContent = txt;
    bar.style.width = (100 * Math.min(1, time / c.dur)).toFixed(1) + '%';
    // camera follows the fingertips, smoothed
    nodes.hande.getWorldPosition(tcp); tcp.z -= 0.12;
    const blk = c.blocksMesh.block_0;                     // supply #0: the block this clip is about
    if (blk) tcp.lerp(blk.position, 0.45);
    tcp.z = Math.max(0.03, tcp.z);
    if (snap) look.copy(tcp); else look.lerp(tcp, 0.06);
  }

  let W = 1, H = 1;
  function resize() {
    const r = canvas.getBoundingClientRect(); W = r.width; H = r.height;
    renderer.setSize(W, H, false); camera.aspect = W / H; camera.updateProjectionMatrix();
  }
  addEventListener('resize', resize); resize();
  let visible = false, last = performance.now();
  new IntersectionObserver(es => { visible = es[0].isIntersecting; if (visible) { resize(); last = performance.now(); requestAnimationFrame(frame); } }, { threshold: 0.05 }).observe(host);
  const FIX = new URLSearchParams(location.search).get('rt');      // ?rt=clip:seconds (screenshots)
  if (FIX) { const [ci, s] = FIX.split(':'); select(+ci, true); t = +s; } else select(0);

  function frame(now) {
    if (!visible) return;
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    if (!FIX) t += dt * SPEED;
    const c = clips[cur];
    if (t > c.dur + HOLD * SPEED) { if (auto) select((cur + 1) % clips.length); else t = 0; }
    apply(Math.min(t, c.dur));
    // look back towards the robot from beyond the work area, a little to the side
    const az = Math.atan2(look.y, look.x) + 0.75, dist = W < 600 ? 0.95 : 0.78;
    camera.position.set(look.x + Math.cos(az) * dist, look.y + Math.sin(az) * dist, look.z + 0.38);
    camera.lookAt(look);
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
}
