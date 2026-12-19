/*
 * Time-scaling card. assets/timescale.json holds one real run of planner.retime(): an RRT-Connect
 * path (planner.plan_joint) that takes the fingertips from one side of the finished Temple to the
 * other 4 cm above the table, at the default speed 0.5. Per node of the densified path: the speed cap
 * (joint speed and curvature bounds), the forward (acceleration) pass, the backward (deceleration)
 * pass and the final profile, all in rad/s of joint-space arc length; plus the resulting joint angles.
 */
const cv = document.getElementById('vizTS2');
if (cv) fetch('assets/timescale.json').then(r => r.json()).then(init).catch(() => {});

import { palette, onTheme } from './theme.js';
let GOLD, BLUE, CYAN, RED, MUTED, JC, GRID, CAP, CURSOR, FILL;
function colours(P = palette()) {
  ({ gold: GOLD, blue: BLUE, cyan: CYAN, red: RED, muted: MUTED, grid: GRID } = P);
  JC = [P.gold, P.blue, P.cyan, P.red, P.green, P.purple];
  CAP = P.light ? 'rgba(30,40,70,.55)' : 'rgba(200,210,235,.55)';
  CURSOR = P.light ? 'rgba(30,40,70,.5)' : 'rgba(255,255,255,.5)';
  FILL = P.light ? 'rgba(242,169,0,.16)' : 'rgba(253,181,21,.13)';
}
colours();
const YMAX = 1.0;

function init(D) {
  const ctx = cv.getContext('2d');
  let W = 0, H = 0;
  function fit() {
    const r = cv.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1);
    cv.width = Math.max(10, r.width * dpr); cv.height = Math.max(10, r.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); W = r.width; H = r.height;
    if (draw) draw(lastT);
  }
  let lastT = 0, draw = null;
  addEventListener('resize', fit);
  const S = D.s, sMax = S[S.length - 1], n = S.length;
  const capC = D.cap.map(v => Math.min(v, YMAX * 1.04));

  // phases (s): cap 0-1.2, forward 1.2-3.0, backward 3.0-4.8, final 4.8-5.6, joints 5.6-5.6+duration*1.5, hold
  const P1 = 1.2, P2 = 3.0, P3 = 4.8, P4 = 5.6, PJ = P4 + D.duration * 1.5, END = PJ + 2.5;
  let t0 = null, run = false;

  draw = function (t) {
    lastT = t;
    ctx.clearRect(0, 0, W, H);
    const L = 44, Rr = W - 12, top = W < 480 ? 56 : 42, mid = Math.round(H * 0.62), bot = H - 22;
    const X = s => L + (Rr - L) * s / sMax, Y = v => mid - (mid - top) * Math.min(v, YMAX * 1.04) / YMAX;
    ctx.font = '11px JetBrains Mono, monospace'; ctx.textBaseline = 'middle';
    // axes
    ctx.strokeStyle = GRID; ctx.lineWidth = 1;
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(Rr, Y(v)); ctx.stroke();
      ctx.fillStyle = MUTED; ctx.textAlign = 'right'; ctx.fillText(v.toFixed(2), L - 6, Y(v));
    }
    ctx.textAlign = 'left'; ctx.fillStyle = MUTED;
    ctx.fillText('ṡ [rad/s] along the joint-space path', L, 11);
    ctx.textAlign = 'right'; ctx.fillText(`arc length ${sMax.toFixed(2)} rad`, Rr, mid + 11);

    const line = (arr, upto, color, w, dash, from = 0) => {
      ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []);
      ctx.beginPath();
      let started = false;
      for (let i = from; i < n; i++) {
        if (upto !== undefined && (from === 0 ? i > upto : i < upto)) continue;
        const x = X(S[i]), y = Y(arr[i]);
        started ? ctx.lineTo(x, y) : ctx.moveTo(x, y); started = true;
      }
      ctx.stroke(); ctx.setLineDash([]);
    };
    // 1: speed cap
    const k1 = Math.min(n - 1, Math.floor(n * Math.min(1, t / P1)));
    line(capC, k1, CAP, 1.2, [4, 3]);
    for (let i = 0; i <= k1; i++) if (D.binding[i] === 'curv') {
      ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(X(S[i]), Y(capC[i]), 2.6, 0, 7); ctx.fill();
    }
    // 2: forward pass
    if (t > P1) {
      const k = Math.min(n - 1, Math.floor(n * Math.min(1, (t - P1) / (P2 - P1))));
      line(D.fwd, k, BLUE, 1.6, null, 0);
      if (t < P2) { ctx.fillStyle = BLUE; ctx.beginPath(); ctx.arc(X(S[k]), Y(D.fwd[k]), 4, 0, 7); ctx.fill(); }
    }
    // 3: backward pass (drawn from the right end leftwards)
    if (t > P2) {
      const k = Math.max(0, n - 1 - Math.floor(n * Math.min(1, (t - P2) / (P3 - P2))));
      ctx.strokeStyle = CYAN; ctx.lineWidth = 1.6; ctx.beginPath();
      for (let i = n - 1; i >= k; i--) { const x = X(S[i]), y = Y(D.bwd[i]); i === n - 1 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
      ctx.stroke();
      if (t < P3) { ctx.fillStyle = CYAN; ctx.beginPath(); ctx.arc(X(S[k]), Y(D.bwd[k]), 4, 0, 7); ctx.fill(); }
    }
    // 4: final = min of both
    if (t > P3) {
      const a = Math.min(1, (t - P3) / (P4 - P3));
      ctx.globalAlpha = a;
      ctx.fillStyle = FILL; ctx.beginPath(); ctx.moveTo(X(0), Y(0));
      for (let i = 0; i < n; i++) ctx.lineTo(X(S[i]), Y(D.v[i]));
      ctx.lineTo(X(sMax), Y(0)); ctx.fill();
      line(D.v, undefined, GOLD, 2.6);
      ctx.globalAlpha = 1;
    }
    // legend
    const lg = [['cap', CAP], ['curvature-bound', RED], ['forward', BLUE], ['backward', CYAN], ['final', GOLD]];
    ctx.textAlign = 'left'; let lx = L, ly = 27;
    lg.forEach(([name, c]) => {
      const w = ctx.measureText(name).width + 24;
      if (lx + w > (ly === 27 ? Rr - 84 : Rr)) { lx = L; ly += 13; }
      ctx.fillStyle = c; ctx.fillRect(lx, ly - 1, 9, 3); ctx.fillStyle = MUTED; ctx.fillText(name, lx + 12, ly); lx += w;
    });

    // joint angles over time, with a playhead
    const jt = Math.max(0, Math.min(D.duration, (t - P4) / 1.5));
    const TX = tt => L + (Rr - L) * tt / D.duration;
    const jtop = mid + 36, jh = bot - jtop;
    // each joint relative to its start angle, one common scale
    const q0 = D.q[0]; let lo = Infinity, hi = -Infinity;
    D.q.forEach(r => r.forEach((v, j) => { lo = Math.min(lo, v - q0[j]); hi = Math.max(hi, v - q0[j]); }));
    const JY = v => jtop + jh - jh * (v - lo) / (hi - lo);
    ctx.fillStyle = MUTED; ctx.textAlign = 'left';
    ctx.fillText(`joint angle change [°], 6 joints, ${D.duration.toFixed(2)} s`, L, jtop - 9);
    ctx.textAlign = 'right'; ctx.fillText(`${Math.round(hi)}°`, L - 6, jtop); ctx.fillText(`${Math.round(lo)}°`, L - 6, jtop + jh);
    for (let j = 0; j < 6; j++) {
      ctx.strokeStyle = JC[j]; ctx.globalAlpha = 0.85; ctx.lineWidth = 1.3; ctx.beginPath();
      D.t.forEach((tt, i) => { if (tt > jt) return; const x = TX(tt), y = JY(D.q[i][j] - q0[j]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    if (t > P4 && jt < D.duration) { ctx.strokeStyle = CURSOR; ctx.beginPath(); ctx.moveTo(TX(jt), jtop); ctx.lineTo(TX(jt), bot); ctx.stroke(); }
    ctx.textAlign = 'right'; ctx.fillStyle = MUTED; ctx.fillText('t [s]', Rr, bot + 11);
  };
  fit();

  function frame(now) {
    if (!run) return;
    if (t0 === null) t0 = now;
    const t = (now - t0) / 1000;
    last = Math.min(t, END); draw(last);
    if (t < END) requestAnimationFrame(frame); else run = false;
  }
  function start() { if (run) return; run = true; t0 = null; requestAnimationFrame(frame); }
  let last = 0;
  onTheme(P => { colours(P); draw(FIXT != null ? +FIXT : last); });
  const FIXT = new URLSearchParams(location.search).get('tst');
  const FIX = FIXT;
  if (FIX) { draw(+FIX); new IntersectionObserver(() => fit()).observe(cv); return; }
  new IntersectionObserver(es => es.forEach(e => { fit(); if (e.isIntersecting && t0 === null) start(); }), { threshold: 0.3 }).observe(cv);
  const rb = document.querySelector('[data-replay="ts2"]');
  if (rb) rb.addEventListener('click', () => { run = false; t0 = null; start(); });
  draw(0);
}
