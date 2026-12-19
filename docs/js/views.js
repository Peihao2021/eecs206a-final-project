/*
 * Release check card. All numbers and images come from assets/views.json, recorded by running our
 * executor (Executor.check_placed / _observe_release / _corroborate_release / _agree_release) on the
 * MuJoCo twin: once with a clean release, once with the block knocked 7.8 mm / 6 deg off right after
 * release. Height maps are the wrist depth frames re-projected into the build frame at 1 mm per pixel.
 */
const host = document.getElementById('viewsViz');
if (host) fetch('assets/views.json').then(r => r.json()).then(init).catch(() => {});

const SVGNS = 'http://www.w3.org/2000/svg';
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const FIX = new URLSearchParams(location.search).get('vt');      // ?vt=seconds freezes the clock (screenshots)

function rect(cx, cy, yawDeg, L, W) {
  const a = yawDeg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return [[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]]
    .map(([x, y]) => `${(cx + c * x - s * y).toFixed(2)},${(-(cy + s * x + c * y)).toFixed(2)}`).join(' ');
}
const f1 = v => (Math.round(v * 10) / 10).toFixed(1);

function init(D) {
  const [L, W] = D.block_mm, [WX, WY] = D.window_mm;
  const S = D.shifted, O = D.ok;
  const off = m => Math.hypot(m.x, m.y);

  function panel(v, title, sub) {
    const el = document.createElement('div');
    el.className = 'vv-panel';
    el.innerHTML = `<div class="vv-h"><b>${title}</b><span>${sub}</span></div>
      <div class="vv-map"><img alt="" loading="lazy" hidden><svg viewBox="${-WX / 2} ${-WY / 2} ${WX} ${WY}" preserveAspectRatio="none"></svg>
      <span class="vv-read"></span></div>`;
    { const im = el.querySelector('img'); im.src = v.height; im.hidden = false; }
    const svg = el.querySelector('svg');
    const tgt = document.createElementNS(SVGNS, 'polygon');
    tgt.setAttribute('points', rect(0, 0, 0, L, W)); tgt.setAttribute('class', 'vv-tgt');
    const meas = document.createElementNS(SVGNS, 'polygon');
    meas.setAttribute('points', rect(v.measured.x, v.measured.y, v.measured.yaw, L, W)); meas.setAttribute('class', 'vv-meas');
    const ar = document.createElementNS(SVGNS, 'line');
    Object.entries({ x1: 0, y1: 0, x2: v.measured.x, y2: -v.measured.y, class: 'vv-arrow' }).forEach(([k, x]) => ar.setAttribute(k, x));
    const dot = document.createElementNS(SVGNS, 'circle');
    Object.entries({ cx: 0, cy: 0, r: 1.1, class: 'vv-c' }).forEach(([k, x]) => dot.setAttribute(k, x));
    svg.append(tgt, meas, ar, dot);
    const bad = v.state !== 'ok';
    el.classList.toggle('bad', bad);
    el.querySelector('.vv-read').textContent =
      `${f1(off(v.measured))} mm · ${f1(Math.abs(v.measured.yaw))}° → ${bad ? 'shifted' : 'placed'}`;
    return el;
  }

  host.innerHTML = `<div class="vv-tabs"><button type="button" data-s="shifted" class="on">released off target</button><button type="button" data-s="ok">released on target</button></div>
    <div class="vv-stage"></div>
    <div class="vv-agree"></div>
    <div class="vv-verdict"></div>`;
  const stage = host.querySelector('.vv-stage'), agree = host.querySelector('.vv-agree'), verdict = host.querySelector('.vv-verdict');
  const tabs = host.querySelector('.vv-tabs');
  let scen = 'shifted', t0 = performance.now(), auto = true;
  function build() {
    stage.innerHTML = ''; agree.innerHTML = ''; verdict.innerHTML = '';
    [...tabs.children].forEach(b => b.classList.toggle('on', b.dataset.s === scen));
    if (scen === 'shifted') {
      const [a, b] = S.views, g = S.agree;
      stage.append(panel(a, 'View 1', `camera above the target, ${Math.round(a.camera.z)} mm up`),
                   panel(b, 'View 2', `wrist slid ${Math.round(Math.hypot(b.camera.x - a.camera.x, b.camera.y - a.camera.y))} mm along the plate`));
      const rows = [
        ['cameras apart', `${Math.round(g.cam_dist_mm)} mm`, '≥ 30 mm', g.cam_dist_mm >= 30],
        ['same verdict', `${g.a} / ${g.b}`, 'both', g.a === g.b],
        ['positions differ', `${g.dpos_mm.toFixed(2)} mm`, '≤ 3.5 mm', g.dpos_mm <= 3.5],
        ['headings differ', `${g.dyaw_deg.toFixed(2)}°`, '≤ 4°', g.dyaw_deg <= 4],
      ];
      agree.innerHTML = '<b class="vv-at">Do the two views agree?</b>' + rows.map(([n, v, lim, ok]) =>
        `<div class="vv-row ${ok ? 'ok' : 'no'}"><span>${n}</span><code>${v}</code><em>${lim}</em><i>${ok ? '✓' : '✕'}</i></div>`).join('');
      const steps = S.retries.map((r, i) => `retry ${i + 1}: ${r === 'ok' ? 'placed ✓' : r.replace('ended up ', '').replace(' from its target in two views', '')}`);
      verdict.innerHTML = `<span class="vv-dec bad">“${S.decision}” → doing this step again</span><span class="vv-steps">${steps.join(' · ')}</span>`;
    } else {
      const a = O.views[0];
      stage.append(panel(a, 'View 1', `camera above the target, ${Math.round(a.camera.z)} mm up`));
      const ph = document.createElement('div'); ph.className = 'vv-panel vv-note';
      ph.innerHTML = `<b>No second view needed</b><p>Within ${D.tol_mm} mm and ${D.tol_deg}° the first view may accept the block. Only a repair needs two views at least 30 mm apart that agree, so one noisy frame can never make the robot pick up a good block.</p>`;
      stage.append(ph);
      verdict.innerHTML = `<span class="vv-dec ok">“check: block #0 matches its target, top -0.6 mm from design height”</span>`;
    }
    t0 = performance.now();
  }
  tabs.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; auto = false; scen = b.dataset.s; build(); });
  build();

  // timeline: reveal parts of the card one after another
  const SEQ = { shifted: 11, ok: 6 };
  let visible = false;
  new IntersectionObserver(es => { visible = es[0].isIntersecting; if (visible) { t0 = performance.now(); requestAnimationFrame(tick); } }, { threshold: 0.25 }).observe(host);
  function tick(now) {
    if (!visible) return;
    const t = FIX != null ? +FIX : reduce ? 99 : (now - t0) / 1000;
    const p = stage.children;
    const on = (el, at) => el && el.classList.toggle('in', t >= at);
    on(p[0], 0.1);
    if (p[0]) { p[0].classList.toggle('m', t >= 1.0); p[0].classList.toggle('r', t >= 1.8); }
    on(p[1], scen === 'shifted' ? 3.0 : 2.4);
    if (p[1] && scen === 'shifted') { p[1].classList.toggle('m', t >= 3.8); p[1].classList.toggle('r', t >= 4.4); }
    on(agree, 5.2);
    [...agree.querySelectorAll('.vv-row')].forEach((r, i) => on(r, 5.6 + i * 0.45));
    on(verdict, scen === 'shifted' ? 7.8 : 3.4);
    if (auto && FIX == null && !reduce && t > SEQ[scen]) { scen = scen === 'shifted' ? 'ok' : 'shifted'; build(); }
    requestAnimationFrame(tick);
  }
}
