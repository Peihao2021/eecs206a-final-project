/*
 * RRT-Connect card. Data: assets/rrt.json, recorded from domino/planner.py's RRT-Connect and _shortcut
 * (same logic, instrumented copy) in a PlanningWorld that holds the finished 10-block Temple. The trees
 * live in joint space; every node and edge is drawn where it puts the fingertips (TCP, forward kinematics).
 */
const canvas = document.getElementById('vizRRT2');
if (canvas) fetch('assets/rrt.json').then(r => r.json()).then(init).catch(() => {});

import { palette, onTheme } from './theme.js';
let GOLD, BLUE, CYAN, RED, GREEN, MUTED, AXIS, OBST, EDGE;
function colours(P = palette()) {
  ({ gold: GOLD, blue: BLUE, cyan: CYAN, red: RED, green: GREEN, muted: MUTED } = P);
  AXIS = P.light ? 'rgba(30,40,70,.28)' : 'rgba(255,255,255,.18)';
  OBST = P.light ? 'rgba(47,111,224,.10)' : 'rgba(76,141,255,.08)';
  EDGE = P.light ? 'rgba(0,0,0,.35)' : 'rgba(0,0,0,.5)';
}
colours(); onTheme(colours);

function init(D) {
  const ctx = canvas.getContext('2d');
  let W = 0, H = 0;
  function fit() {
    const r = canvas.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1);
    canvas.width = Math.max(10, r.width * dpr); canvas.height = Math.max(10, r.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); W = r.width; H = r.height;
  }
  fit(); addEventListener('resize', fit);

  // world extents (m)
  const X0 = 0.29, X1 = 0.69, Z0 = -0.01, Z1 = 0.235, Y0 = 0.07, Y1 = 0.33;
  function views() {
    const narrow = W < 640, pad = 14, top = narrow ? 106 : 58;
    if (narrow) {
      const h = (H - top - 58) / 2;
      return [{ k: 'side', x: pad, y: top, w: W - 2 * pad, h: h - 8 }, { k: 'top', x: pad, y: top + h + 8, w: W - 2 * pad, h: h - 8 }];
    }
    const w1 = (W - 3 * pad) * 0.58;
    return [{ k: 'side', x: pad, y: top, w: w1, h: H - top - 30 }, { k: 'top', x: 2 * pad + w1, y: top, w: W - 3 * pad - w1, h: H - top - 30 }];
  }
  function mapper(v) {
    const vx = v.k === 'side' ? [X0, X1, Z0, Z1] : [X0, X1, Y0, Y1];
    const s = Math.min(v.w / (vx[1] - vx[0]), v.h / (vx[3] - vx[2]));
    const ox = v.x + (v.w - s * (vx[1] - vx[0])) / 2, oy = v.y + v.h - (v.h - s * (vx[3] - vx[2])) / 2;
    return p => v.k === 'side' ? [ox + (p[0] - vx[0]) * s, oy - (p[2] - vx[2]) * s] : [ox + (p[0] - vx[0]) * s, oy - (p[1] - vx[2]) * s];
  }
  function poly(m, pts, upto) {
    const n = Math.max(1, Math.floor(upto));
    ctx.beginPath();
    pts.slice(0, n + 1).forEach((p, i) => { const q = m(p); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
    const f = upto - Math.floor(upto);
    if (f > 0 && n + 1 < pts.length) {
      const a = m(pts[n]), b = m(pts[n + 1]); ctx.lineTo(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f);
    }
    ctx.stroke();
  }

  // timeline [s]
  const T_STRAIGHT = 1.8, T_EDGE = 0.45, T_PATH = 1.3, T_SHORT = 1.3, T_HOLD = 3;
  const tTrees = T_STRAIGHT, tRaw = tTrees + D.edges.length * T_EDGE + 0.3, tShort = tRaw + T_PATH + 0.2, tEnd = tShort + T_SHORT + T_HOLD;
  let t0 = null, run = false;

  function draw(t) {
    ctx.clearRect(0, 0, W, H);
    for (const v of views()) {
      const m = mapper(v);
      ctx.font = '600 11px JetBrains Mono, monospace'; ctx.fillStyle = MUTED; ctx.textAlign = 'left';
      ctx.fillText(v.k === 'side' ? 'SIDE VIEW (x–z, base frame)' : 'TOP VIEW (x–y)', v.x + 2, v.y - 6);
      // table / plate
      ctx.strokeStyle = AXIS; ctx.lineWidth = 1;
      if (v.k === 'side') { const a = m([X0, 0, 0]), b = m([X1, 0, 0]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
      const pc = D.plate.center, ps = D.plate.size;
      if (v.k === 'top') {
        const a = m([pc[0] - ps[0] / 2, pc[1] + ps[1] / 2]), b = m([pc[0] + ps[0] / 2, pc[1] - ps[1] / 2]);
        ctx.fillStyle = OBST; ctx.fillRect(a[0], a[1], b[0] - a[0], b[1] - a[1]); ctx.strokeRect(a[0], a[1], b[0] - a[0], b[1] - a[1]);
      }
      // blocks of the finished Temple
      D.blocks.forEach(b => {
        const a = v.k === 'side' ? m([b.min[0], 0, b.max[2]]) : m([b.min[0], b.max[1]]);
        const c = v.k === 'side' ? m([b.max[0], 0, b.min[2]]) : m([b.max[0], b.min[1]]);
        ctx.fillStyle = b.kind === 'thin' ? 'rgba(160,104,64,.55)' : 'rgba(120,124,134,.55)';
        ctx.strokeStyle = EDGE;
        ctx.fillRect(a[0], a[1], c[0] - a[0], c[1] - a[1]); ctx.strokeRect(a[0], a[1], c[0] - a[0], c[1] - a[1]);
      });
      // straight joint-space line, blocked
      ctx.setLineDash([5, 4]); ctx.strokeStyle = RED; ctx.lineWidth = 1.6;
      poly(m, D.straight, Math.min(1, t / 1.0) * (D.straight.length - 1));
      ctx.setLineDash([]);
      if (t > 1.0 && D.hit) {
        const h = m(D.hit.at); ctx.strokeStyle = RED; ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(h[0] - 6, h[1] - 6); ctx.lineTo(h[0] + 6, h[1] + 6); ctx.moveTo(h[0] + 6, h[1] - 6); ctx.lineTo(h[0] - 6, h[1] + 6); ctx.stroke();
      }
      // trees
      ctx.lineWidth = 1.5;
      D.edges.forEach((e, i) => {
        const u = (t - tTrees - i * T_EDGE) / T_EDGE; if (u <= 0) return;
        ctx.strokeStyle = e.t === 0 ? BLUE : CYAN; ctx.globalAlpha = t > tShort ? 0.35 : 0.9;
        poly(m, e.pts, Math.min(1, u) * (e.pts.length - 1));
        if (u >= 1) { const q = m(e.pts[e.pts.length - 1]); ctx.fillStyle = ctx.strokeStyle; ctx.beginPath(); ctx.arc(q[0], q[1], 2.6, 0, 7); ctx.fill(); }
      });
      ctx.globalAlpha = 1;
      if (t > tRaw) { ctx.strokeStyle = GOLD; ctx.lineWidth = 2.4; ctx.globalAlpha = t > tShort ? 0.45 : 1; poly(m, D.raw, Math.min(1, (t - tRaw) / T_PATH) * (D.raw.length - 1)); ctx.globalAlpha = 1; }
      if (t > tShort) { ctx.strokeStyle = GREEN; ctx.lineWidth = 3; poly(m, D.short, Math.min(1, (t - tShort) / T_SHORT) * (D.short.length - 1)); }
      // start / goal
      [[D.start, BLUE, 'start'], [D.goal, CYAN, 'goal']].forEach(([p, c, l]) => {
        const q = m(p); ctx.fillStyle = c; ctx.beginPath(); ctx.arc(q[0], q[1], 5, 0, 7); ctx.fill();
        ctx.font = '600 11px JetBrains Mono, monospace'; ctx.textAlign = 'center'; ctx.fillText(l, q[0], q[1] + 17);
      });
    }
    // read-out
    const nodes = D.edges.filter((e, i) => t - tTrees - i * T_EDGE >= T_EDGE).length + 2;
    ctx.textAlign = 'left'; ctx.font = '600 11.5px JetBrains Mono, monospace';
    let line1, col;
    if (t < tTrees) { line1 = `straight joint line: ${D.hit ? D.hit.reason : 'blocked'}`; col = RED; }
    else if (t < tRaw) { line1 = `RRT-Connect · ${nodes} nodes in 2 trees · step 0.25 rad`; col = BLUE; }
    else if (t < tShort) { line1 = `connected after ${D.iters} iterations, ${D.ms_rrt} ms · ${D.raw_wp} waypoints · length ${D.len_raw} rad`; col = GOLD; }
    else { line1 = `after 150 shortcut passes (${D.ms_shortcut} ms) · length ${D.len_raw} → ${D.len_short} rad`; col = GREEN; }
    ctx.fillStyle = col;
    let y = W < 640 ? 46 : 22;
    if (W < 640) {                                   // wrap on narrow screens, keep clear of the replay button
      const parts = line1.split(' · ');
      ctx.fillText(parts[0], 14, y); y += 17;
      if (parts.length > 1) { ctx.fillText(parts.slice(1).join(' · '), 14, y); y += 17; }
    } else { ctx.fillText(line1, 14, y); y += 18; }
    ctx.fillStyle = MUTED; ctx.font = '500 11px JetBrains Mono, monospace';
    ctx.fillText(W < 640 ? 'fingertips of joint-space nodes' : `fingertips of joint-space nodes · finished Temple in the way`, 14, y);
    // legend
    const lg = [[RED, 'straight line'], [BLUE, 'start tree'], [CYAN, 'goal tree'], [GOLD, 'raw path'], [GREEN, 'shortcut path']];
    ctx.font = '500 11px JetBrains Mono, monospace';
    const wOf = l => ctx.measureText(l).width + 34;
    const rows = [[]]; let acc = 14;
    lg.forEach(item => { if (acc + wOf(item[1]) > W - 8 && rows[rows.length - 1].length) { rows.push([]); acc = 14; } rows[rows.length - 1].push(item); acc += wOf(item[1]); });
    rows.forEach((row, r) => {
      let x = 14; const y = H - 10 - (rows.length - 1 - r) * 16;
      row.forEach(([c, l]) => { ctx.fillStyle = c; ctx.fillRect(x, y - 5, 12, 3); ctx.fillStyle = MUTED; ctx.fillText(l, x + 16, y); x += wOf(l); });
    });
  }

  const FIX = new URLSearchParams(location.search).get('rrt');   // ?rrt=seconds freezes the clock (screenshots)
  function frame(now) {
    if (!run) return;
    if (t0 === null) t0 = now;
    const t = FIX != null ? +FIX : (now - t0) / 1000;
    draw(Math.min(t, tEnd));
    if (FIX == null && t > tEnd) t0 = now;
    requestAnimationFrame(frame);
  }
  new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting && !run) { run = true; fit(); requestAnimationFrame(frame); } else if (!e.isIntersecting) run = false;
  }), { threshold: 0.2 }).observe(canvas);
  const btn = canvas.parentElement.querySelector('[data-replay="rrt2"]');
  if (btn) btn.addEventListener('click', () => { t0 = null; });
}
