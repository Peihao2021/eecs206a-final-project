import * as THREE from './vendor/three.module.min.js';

/*
 * IK card. assets/ik.json holds every closed-form solution that kinematics.UR.ik_flange returns for one
 * real TCP pose (a top-down 'top_W' pick of a standing thin block at the centre of the build plate),
 * what the planner does with each (joint window around seed_q, elbow_max_deg, PlanningWorld collision
 * check, then the ranking max|q - seed| + 0.2 * sum|q - seed|), and the MuJoCo link poses of each
 * branch. Meshes are the twin's, from assets/rollout.json. One WebGL renderer draws every tile.
 */
const host = document.getElementById('ikGrid');
if (host) init();

const b64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
const FIX = new URLSearchParams(location.search).get('ikt');     // ?ikt=seconds freezes the clock
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const deg = v => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(0);

async function init() {
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true }); } catch (e) { return; }
  renderer.setPixelRatio(1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.15;

  const [twin, D] = await Promise.all([
    window.twinData || (window.twinData = fetch('assets/rollout.json').then(r => r.json())),
    fetch('assets/ik.json').then(r => r.json()),
  ]);

  /* shared geometry (one per mesh), one scene per tile */
  const geoCache = new Map();
  function geometry(g) {
    if (geoCache.has(g)) return geoCache.get(g);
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
    geoCache.set(g, geo); return geo;
  }
  const mats = {};
  const mat = rgba => mats[rgba] || (mats[rgba] = new THREE.MeshStandardMaterial({
    color: new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace), side: THREE.DoubleSide,
    roughness: (rgba[0] + rgba[1] + rgba[2]) / 3 > 0.6 ? 0.4 : 0.6, metalness: (rgba[0] + rgba[1] + rgba[2]) / 3 > 0.6 ? 0.25 : 0.1 }));
  const bodyByName = {};
  Object.values(twin.bodies).forEach(b => { bodyByName[b.name] = b; });
  function bodyGroup(b, keep) {
    const grp = new THREE.Group();
    b.geoms.forEach(g => {
      if (keep && !keep(g)) return;
      const m = new THREE.Mesh(geometry(g), mat(g.rgba));
      m.position.set(...g.pos); m.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      grp.add(m);
    });
    return grp;
  }

  const ROBOT = ['shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'hande', 'finger_l', 'finger_r', 'wrist_camera'];
  const order = D.sols.map((s, i) => i).sort((a, b) => (D.sols[b].chosen - D.sols[a].chosen) || (D.sols[a].cost - D.sols[b].cost));
  const tiles = order.map((si, k) => {
    const s = D.sols[si];
    const el = document.createElement('figure');
    el.className = 'ikt ' + (s.chosen ? 'chosen' : 'rejected');
    el.innerHTML = `<div class="ikt-view"><canvas></canvas><span class="ikt-n">#${si + 1}</span></div>
      <figcaption><b></b><code></code><span class="ikt-why"></span></figcaption>`;
    el.querySelector('b').textContent = `elbow ${s.elbow} · ${s.wrist === 'flip' ? 'wrist flipped' : 'wrist not flipped'} · base ${deg(s.q_deg[0])}°`;
    el.querySelector('code').textContent = 'q = [' + s.q_deg.map(v => v.toFixed(0)).join(', ') + ']°';
    el.querySelector('.ikt-why').textContent = s.chosen ? `✓ chosen · cost ${s.cost.toFixed(2)} rad` : `✕ ${s.reason} · cost ${s.cost.toFixed(2)}`;
    host.appendChild(el);
    const canvas = el.querySelector('canvas');

    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xd6e4ff, 0x1a1410, 1.25));
    const key = new THREE.DirectionalLight(0xfff1d6, 2.3); key.position.set(1.2, -0.9, 2.2); scene.add(key);
    const rim = new THREE.DirectionalLight(0x6aa0ff, 0.9); rim.position.set(-1.2, 1.4, 1); scene.add(rim);
    const world = bodyGroup(bodyByName.world, g => g.t === 'box' && (g.size[2] > 0.001 || g.size[0] > 0.1));
    const wb = bodyByName.world; world.position.set(...wb.pos); world.quaternion.set(wb.quat[1], wb.quat[2], wb.quat[3], wb.quat[0]);
    scene.add(world);
    if (bodyByName.base) { const bb = bodyByName.base, g0 = bodyGroup(bb); g0.position.set(...bb.pos); g0.quaternion.set(bb.quat[1], bb.quat[2], bb.quat[3], bb.quat[0]); scene.add(g0); }
    ROBOT.forEach(n => {
      const b = bodyByName[n], p = s.bodies[n]; if (!b || !p) return;
      const grp = bodyGroup(b); grp.position.set(p[0], p[1], p[2]); grp.quaternion.set(p[4], p[5], p[6], p[3]); scene.add(grp);
    });
    const bp = D.block.pose;
    const blk = new THREE.Mesh(new THREE.BoxGeometry(...D.block.size), new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.525, 0.353, 0.227, THREE.SRGBColorSpace), roughness: 0.55 }));
    blk.position.set(bp[0], bp[1], bp[2]); blk.quaternion.set(bp[4], bp[5], bp[6], bp[3]);
    blk.add(new THREE.LineSegments(new THREE.EdgesGeometry(blk.geometry), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.3 })));
    scene.add(blk);
    // target TCP marker
    const tgt = new THREE.Mesh(new THREE.SphereGeometry(0.012, 16, 10), new THREE.MeshBasicMaterial({ color: 0xfdb515, transparent: true, depthTest: false }));
    tgt.position.set(...D.tcp); tgt.renderOrder = 5; scene.add(tgt);

    const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 20); camera.up.set(0, 0, 1);
    return { el, canvas, ctx: canvas.getContext('2d'), scene, camera, k, s, tgt };
  });

  const look = new THREE.Vector3(0.24, 0.08, 0.22);
  let visible = false, dirty = true, t0 = performance.now();
  function size() {
    tiles.forEach(T => {
      const r = T.canvas.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1);
      T.canvas.width = Math.max(2, Math.round(r.width * dpr)); T.canvas.height = Math.max(2, Math.round(r.height * dpr));
      T.camera.aspect = r.width / Math.max(1, r.height); T.camera.updateProjectionMatrix();
    });
    dirty = true;
  }
  addEventListener('resize', size);
  new IntersectionObserver(es => {
    const was = visible; visible = es[0].isIntersecting;
    if (visible && !was) { size(); t0 = performance.now(); host.classList.remove('settled'); requestAnimationFrame(frame); }
  }, { threshold: 0.1 }).observe(host);

  function frame(now) {
    if (!visible) return;
    const t = FIX != null ? +FIX : reduce ? 99 : (now - t0) / 1000;
    // sequence: tiles appear one by one, then the rejected ones dim and the chosen one lights up
    tiles.forEach(T => T.el.classList.toggle('in', t > 0.15 + T.k * 0.18));
    host.classList.toggle('settled', t > 0.4 + tiles.length * 0.18);
    const orbit = reduce || FIX != null ? 0 : Math.sin(now / 1000 * 0.25) * 0.18;
    const az = -0.55 + orbit, dist = 1.55;
    const size2 = renderer.getSize(new THREE.Vector2());
    tiles.forEach(T => {
      T.camera.position.set(look.x + Math.cos(az) * dist, look.y + Math.sin(az) * dist, look.z + 0.72);
      T.camera.lookAt(look);
      const w = T.canvas.width, h = T.canvas.height;
      if (size2.x !== w || size2.y !== h) { renderer.setSize(w, h, false); size2.set(w, h); }
      renderer.render(T.scene, T.camera);
      T.ctx.clearRect(0, 0, w, h); T.ctx.drawImage(renderer.domElement, 0, 0);
    });
    dirty = false;
    if (!reduce || t < 4) requestAnimationFrame(frame);
  }
}
