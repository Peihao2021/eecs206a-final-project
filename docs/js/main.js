(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- nav, progress, active link ---------- */
  const nav = $('#nav'), bar = $('#progress');
  const links = $$('.nav-links a');
  const secs = links.map(a => $(a.getAttribute('href'))).filter(Boolean);
  function onScroll() {
    const y = scrollY, h = document.documentElement.scrollHeight - innerHeight;
    bar.style.width = (h > 0 ? (y / h) * 100 : 0) + '%';
    nav.classList.toggle('scrolled', y > 30);
    let cur = null;
    for (const s of secs) if (s.getBoundingClientRect().top < innerHeight * 0.35) cur = s;
    links.forEach(a => a.classList.toggle('active', cur && a.getAttribute('href') === '#' + cur.id));
  }
  addEventListener('scroll', onScroll, { passive: true }); onScroll();
  $('#navToggle').addEventListener('click', () => nav.classList.toggle('open'));
  links.forEach(a => a.addEventListener('click', () => nav.classList.remove('open')));

  /* ---------- reveal ---------- */
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
  }), { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });
  $$('.reveal, .card, .asm-steps').forEach(el => io.observe(el));

  /* ---------- counters ---------- */
  const cio = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    cio.unobserve(e.target);
    const el = e.target, to = +el.dataset.count, suf = el.dataset.suffix || '';
    if (reduce || to === 0) { el.textContent = to.toLocaleString() + suf; return; }
    const t0 = performance.now(), dur = 1500;
    (function tick(t) {
      const k = Math.min(1, (t - t0) / dur), e3 = 1 - Math.pow(1 - k, 3);
      el.textContent = Math.round(to * e3).toLocaleString() + suf;
      if (k < 1) requestAnimationFrame(tick);
    })(t0);
  }), { threshold: 0.6 });
  $$('[data-count]').forEach(el => cio.observe(el));

  /* ---------- lazy autoplay videos ---------- */
  const vio = new IntersectionObserver(es => es.forEach(e => {
    const v = e.target;
    if (e.isIntersecting) {
      if (v.dataset.src && !v.src) v.src = v.dataset.src;
      if (!reduce) v.play().catch(() => {});
    } else v.pause();
  }), { threshold: 0.35 });
  $$('video[data-src]').forEach(v => vio.observe(v));

  /* ---------- compare slider ---------- */
  $$('.compare-slider').forEach(box => {
    const top = $('.cmp-top', box), h = $('.cmp-handle', box);
    let drag = false, auto = true;
    const set = p => { p = Math.max(0, Math.min(1, p)); top.style.clipPath = `inset(0 0 0 ${p * 100}%)`; h.style.left = p * 100 + '%'; };
    const fromEv = e => { const r = box.getBoundingClientRect(); const x = (e.touches ? e.touches[0].clientX : e.clientX); set((x - r.left) / r.width); };
    box.addEventListener('pointerdown', e => { drag = true; auto = false; box.setPointerCapture(e.pointerId); fromEv(e); });
    box.addEventListener('pointermove', e => { if (drag) fromEv(e); });
    box.addEventListener('pointerup', () => drag = false);
    // gentle hint animation until the user touches it
    let t0 = null;
    const sio = new IntersectionObserver(es => { if (es[0].isIntersecting && !t0 && !reduce) { t0 = performance.now(); requestAnimationFrame(function a(t) { if (!auto) return; const k = (t - t0) / 1000; set(0.5 + 0.32 * Math.sin(k * 1.4)); if (k < 5.5) requestAnimationFrame(a); }); } });
    sio.observe(box);
  });

  /* ---------- lightbox ---------- */
  const lb = $('#lightbox'), lbImg = $('img', lb);
  const open = src => { lbImg.src = src; lb.classList.add('open'); };
  $('#pipelineFig').addEventListener('click', () => open('assets/img/pipeline.jpg'));
  $$('.gallery figure').forEach(f => f.addEventListener('click', () => open($('img', f).src)));
  lb.addEventListener('click', () => lb.classList.remove('open'));
  addEventListener('keydown', e => { if (e.key === 'Escape') lb.classList.remove('open'); });

  /* ---------- scrollytelling ---------- */
  const steps = $$('.scrolly-steps .step'), media = $$('.sm-img'), badge = $('#smBadge');
  const stio = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    const k = e.target.dataset.step;
    steps.forEach(s => s.classList.toggle('active', s === e.target));
    media.forEach(m => {
      const on = m.dataset.step === k;
      m.classList.toggle('active', on);
      if (m.tagName === 'VIDEO') { if (on) { m.preload = 'auto'; m.play().catch(() => {}); } else m.pause(); }
    });
    badge.textContent = String(+k + 1).padStart(2, '0');
  }), { rootMargin: '-45% 0px -45% 0px' });
  steps.forEach(s => stio.observe(s));

  /* ---------- assembly order mini-scenes ---------- */
  const scenes = $$('.asm-scene');
  const posts = [12, 42, 72], beams = [[8, 42], [50, 42]], cap = [29, 42];
  scenes.forEach((sc, i) => {
    let d = 0;
    posts.forEach(x => { const p = document.createElement('i'); p.className = 'p'; p.style.left = x + '%'; p.style.transitionDelay = (i * 0.7 + d++ * 0.12) + 's'; sc.appendChild(p); });
    if (i >= 1) beams.forEach(([x, w]) => { const b = document.createElement('i'); b.className = 'bm'; b.style.left = x + '%'; b.style.width = w + '%'; b.style.bottom = '62%'; b.style.transitionDelay = (i * 0.7 + d++ * 0.15) + 's'; sc.appendChild(b); });
    if (i >= 2) { const c = document.createElement('i'); c.className = 'bm'; c.style.left = cap[0] + '%'; c.style.width = cap[1] + '%'; c.style.bottom = '74%'; c.style.transitionDelay = (i * 0.7 + d * 0.15 + .2) + 's'; sc.appendChild(c); }
  });

  /* ---------- canvas helpers ---------- */
  function setup(id) {
    const c = document.getElementById(id); if (!c) return null;
    const ctx = c.getContext('2d');
    const fit = () => { const r = c.getBoundingClientRect(); const dpr = Math.min(2, devicePixelRatio || 1); c.width = Math.max(10, r.width * dpr); c.height = Math.max(10, r.height * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); c._w = r.width; c._h = r.height; };
    fit(); addEventListener('resize', fit);
    return { c, ctx, get w() { return c._w; }, get h() { return c._h; } };
  }
  function whenVisible(el, start, stop) {
    new IntersectionObserver(es => es.forEach(e => e.isIntersecting ? start() : stop && stop()), { threshold: 0.2 }).observe(el);
  }
  const GOLD = '#fdb515', BLUE = '#4c8dff', CYAN = '#3ad1d8', MUTED = '#6b7895', RED = '#ff6b6b', GREEN = '#3ddc84';

  /* ---------- IK: two branches, continuity pick ---------- */
  (function () {
    const S = setup('vizIK'); if (!S) return;
    const { ctx } = S; let run = false, t0 = 0, raf;
    const L1 = 1, L2 = 0.85;
    function ik(x, y, up) {
      const d2 = x * x + y * y, c2 = (d2 - L1 * L1 - L2 * L2) / (2 * L1 * L2);
      const q2 = (up ? -1 : 1) * Math.acos(Math.max(-1, Math.min(1, c2)));
      const q1 = Math.atan2(y, x) - Math.atan2(L2 * Math.sin(q2), L1 + L2 * Math.cos(q2));
      return [q1, q2];
    }
    function arm(base, sc, q, color, alpha, width) {
      const [bx, by] = base, e = [bx + sc * L1 * Math.cos(q[0]), by - sc * L1 * Math.sin(q[0])];
      const t = [e[0] + sc * L2 * Math.cos(q[0] + q[1]), e[1] - sc * L2 * Math.sin(q[0] + q[1])];
      ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(...e); ctx.lineTo(...t); ctx.stroke();
      ctx.fillStyle = color; [[bx, by], e].forEach(p => { ctx.beginPath(); ctx.arc(p[0], p[1], width * .9, 0, 7); ctx.fill(); });
      ctx.globalAlpha = 1; return t;
    }
    let last = null;
    function draw(t) {
      const w = S.w, h = S.h; ctx.clearRect(0, 0, w, h);
      const sc = Math.min(w * 0.26, h * 0.36), base = [w * 0.42, h * 0.8];
      ctx.strokeStyle = 'rgba(255,255,255,.12)'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, base[1]); ctx.lineTo(w, base[1]); ctx.stroke();
      const k = (t - t0) / 1000;
      const x = 0.9 * Math.cos(k * 0.6) + 0.2, y = 0.95 + 0.3 * Math.sin(k * 1.1);
      const qa = ik(x, y, true), qb = ik(x, y, false);
      if (!last) last = qa;
      const da = Math.abs(qa[0] - last[0]) + Math.abs(qa[1] - last[1]);
      const db = Math.abs(qb[0] - last[0]) + Math.abs(qb[1] - last[1]);
      const pick = da <= db ? qa : qb, other = da <= db ? qb : qa; last = pick;
      arm(base, sc, other, BLUE, 0.35, 5);
      const tip = arm(base, sc, pick, GOLD, 1, 7);
      ctx.strokeStyle = CYAN; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(tip[0], tip[1], 10, 0, 7); ctx.stroke();
      ctx.font = '12px JetBrains Mono, monospace'; ctx.fillStyle = GOLD; ctx.fillText('chosen: closest to seed', 14, 22);
      ctx.fillStyle = BLUE; ctx.fillText('other branch (rejected)', 14, 40);
      ctx.fillStyle = MUTED; ctx.fillText('target TCP', tip[0] + 14, tip[1] - 12);
      if (run) raf = requestAnimationFrame(draw);
    }
    whenVisible(S.c, () => { if (run) return; run = true; t0 = performance.now(); raf = requestAnimationFrame(draw); }, () => { run = false; cancelAnimationFrame(raf); });
  })();

  /* ---------- RRT-Connect live ---------- */
  (function () {
    const S = setup('vizRRT'); if (!S) return;
    const { ctx } = S; let raf, timer;
    const obs = [[0.22, 0.0, 0.07, 0.62], [0.42, 0.38, 0.07, 0.62], [0.62, 0.0, 0.07, 0.55], [0.80, 0.45, 0.06, 0.55]];
    const start = [0.08, 0.85], goal = [0.93, 0.15], STEP = 0.035;
    const free = p => p[0] >= 0 && p[0] <= 1 && p[1] >= 0 && p[1] <= 1 && !obs.some(o => p[0] > o[0] - 0.012 && p[0] < o[0] + o[2] + 0.012 && p[1] > o[1] - 0.012 && p[1] < o[1] + o[3] + 0.012);
    const edgeFree = (a, b) => { const n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.006); for (let i = 0; i <= n; i++) { const t = i / Math.max(1, n); if (!free([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])) return false; } return true; };
    let A, B, path, smooth, phase, swapped, iter, sc;
    function reset() { A = [{ p: start, par: -1 }]; B = [{ p: goal, par: -1 }]; path = null; smooth = null; phase = 'grow'; swapped = false; iter = 0; sc = 0; }
    const nearest = (T, q) => { let bi = 0, bd = 1e9; T.forEach((n, i) => { const d = (n.p[0] - q[0]) ** 2 + (n.p[1] - q[1]) ** 2; if (d < bd) { bd = d; bi = i; } }); return bi; };
    function extend(T, q) {
      const i = nearest(T, q), p = T[i].p, d = Math.hypot(q[0] - p[0], q[1] - p[1]);
      const n = d < STEP ? q : [p[0] + (q[0] - p[0]) * STEP / d, p[1] + (q[1] - p[1]) * STEP / d];
      if (!edgeFree(p, n)) return -1; T.push({ p: n, par: i }); return T.length - 1;
    }
    function connect(T, q) { let k; for (let s = 0; s < 200; s++) { k = extend(T, q); if (k < 0) return -1; const p = T[k].p; if (Math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-9) return k; } return -1; }
    const toRoot = (T, i) => { const out = []; while (i >= 0) { out.push(T[i].p); i = T[i].par; } return out; };
    function stepGrow() {
      iter++;
      let Ta = swapped ? B : A, Tb = swapped ? A : B;
      const q = Math.random() < 0.08 ? Tb[0].p : [Math.random(), Math.random()];
      const k = extend(Ta, q);
      if (k >= 0) {
        const j = connect(Tb, Ta[k].p);
        if (j >= 0) {
          const pa = toRoot(Ta, k).reverse(), pb = toRoot(Tb, j);
          path = swapped ? pb.slice().reverse().concat(pa.slice().reverse()) : pa.concat(pb);
          if (path[0] !== start) path = path.slice().reverse();
          if (path[0][0] !== start[0]) path.reverse();
          smooth = path.slice(); phase = 'smooth'; return;
        }
      }
      swapped = !swapped;
    }
    function stepSmooth() {
      for (let r = 0; r < 3; r++) {
        sc++;
        if (smooth.length < 3) continue;
        const i = Math.floor(Math.random() * (smooth.length - 2)), j = i + 2 + Math.floor(Math.random() * (smooth.length - i - 2));
        if (j < smooth.length && edgeFree(smooth[i], smooth[j])) smooth = smooth.slice(0, i + 1).concat(smooth.slice(j));
      }
      if (sc >= 150) phase = 'done';
    }
    function drawTree(T, col) {
      ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.globalAlpha = .7; ctx.beginPath();
      T.forEach(n => { if (n.par >= 0) { const p = T[n.par].p; ctx.moveTo(p[0] * S.w, p[1] * S.h); ctx.lineTo(n.p[0] * S.w, n.p[1] * S.h); } }); ctx.stroke(); ctx.globalAlpha = 1;
    }
    function drawPath(P, col, w, dash) { ctx.strokeStyle = col; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); P.forEach((p, i) => i ? ctx.lineTo(p[0] * S.w, p[1] * S.h) : ctx.moveTo(p[0] * S.w, p[1] * S.h)); ctx.stroke(); ctx.setLineDash([]); }
    function draw() {
      const w = S.w, h = S.h; ctx.clearRect(0, 0, w, h);
      obs.forEach(o => { ctx.fillStyle = 'rgba(255,107,107,.16)'; ctx.strokeStyle = 'rgba(255,107,107,.55)'; ctx.fillRect(o[0] * w, o[1] * h, o[2] * w, o[3] * h); ctx.strokeRect(o[0] * w, o[1] * h, o[2] * w, o[3] * h); });
      drawTree(A, BLUE); drawTree(B, CYAN);
      if (path) drawPath(path, 'rgba(253,181,21,.45)', 2, [5, 5]);
      if (smooth && phase !== 'grow') drawPath(smooth, GOLD, 3.5);
      [[start, GREEN, 'q_start'], [goal, RED, 'q_goal']].forEach(([p, c, l]) => { ctx.fillStyle = c; ctx.beginPath(); ctx.arc(p[0] * w, p[1] * h, 7, 0, 7); ctx.fill(); ctx.font = '12px JetBrains Mono, monospace'; ctx.fillText(l, p[0] * w + (p[0] > .5 ? -62 : 12), p[1] * h + (p[1] > .5 ? -12 : 22)); });
      ctx.font = '12px JetBrains Mono, monospace'; ctx.fillStyle = '#cfd6e6';
      const label = phase === 'grow' ? `growing two trees · iteration ${iter}` : phase === 'smooth' ? `connected · shortcut pass ${sc}/150` : `done · ${A.length + B.length} nodes · ${smooth.length - 1} segments after shortcutting`;
      ctx.fillText(label, 14, h - 14);
    }
    function loop() {
      if (phase === 'grow') { for (let i = 0; i < 2; i++) if (phase === 'grow') stepGrow(); }
      else if (phase === 'smooth') stepSmooth();
      draw();
      if (phase === 'done') { timer = setTimeout(() => { reset(); raf = requestAnimationFrame(loop); }, 3500); return; }
      if (iter > 4000) { reset(); }
      raf = requestAnimationFrame(loop);
    }
    let running = false;
    const go = () => { if (running) return; running = true; reset(); raf = requestAnimationFrame(loop); };
    const stop = () => { running = false; cancelAnimationFrame(raf); clearTimeout(timer); };
    whenVisible(S.c, go, stop);
    document.querySelector('[data-replay="rrt"]').addEventListener('click', () => { stop(); go(); });
    if (reduce) { stop(); reset(); while (phase !== 'done' && iter < 4000) phase === 'grow' ? stepGrow() : stepSmooth(); draw(); }
  })();

  /* ---------- time scaling ---------- */
  (function () {
    const S = setup('vizTS'); if (!S) return;
    const { ctx } = S; const N = 240;
    const cap = [], fw = [], bw = [];
    const A = 0.9;
    for (let i = 0; i < N; i++) {
      const s = i / (N - 1);
      let v = 1.0;
      [[0.3, 0.07, 0.45], [0.56, 0.05, 0.3], [0.76, 0.06, 0.5]].forEach(([c, wd, d]) => { v -= d * Math.exp(-((s - c) ** 2) / (2 * wd * wd)); });
      cap.push(v);
    }
    const ds = 1 / (N - 1);
    fw[0] = 0; for (let i = 1; i < N; i++) fw[i] = Math.min(cap[i], Math.sqrt(fw[i - 1] ** 2 + 2 * A * ds * 6));
    bw[N - 1] = 0; for (let i = N - 2; i >= 0; i--) bw[i] = Math.min(fw[i], Math.sqrt(bw[i + 1] ** 2 + 2 * A * ds * 6));
    let t0, raf, run = false;
    function curve(arr, upto, col, w, dash, fromEnd) {
      const W = S.w, H = S.h, px = s => 40 + s * (W - 60), py = v => H - 34 - v * (H - 90);
      ctx.strokeStyle = col; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath();
      const n = Math.floor(upto * (N - 1));
      if (!fromEnd) for (let i = 0; i <= n; i++) { const X = px(i / (N - 1)), Y = py(arr[i]); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      else for (let i = N - 1, k = 0; k <= n; i--, k++) { const X = px(i / (N - 1)), Y = py(arr[i]); k ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.setLineDash([]);
    }
    function draw(t) {
      const W = S.w, H = S.h; ctx.clearRect(0, 0, W, H);
      ctx.strokeStyle = 'rgba(255,255,255,.18)'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(40, 20); ctx.lineTo(40, H - 34); ctx.lineTo(W - 16, H - 34); ctx.stroke();
      ctx.font = '11px JetBrains Mono, monospace'; ctx.fillStyle = MUTED; ctx.fillText('ṡ', 22, 30); ctx.fillText('path parameter s →', W - 150, H - 14);
      const k = reduce ? 9 : ((t - t0) / 1000);
      const p1 = Math.min(1, k / 1.2), p2 = Math.min(1, Math.max(0, (k - 1.3) / 1.6)), p3 = Math.min(1, Math.max(0, (k - 3.0) / 1.6)), p4 = Math.min(1, Math.max(0, (k - 4.7) / 0.8));
      curve(cap, p1, 'rgba(255,255,255,.5)', 1.5, [5, 5]);
      if (p2 > 0) curve(fw, p2, BLUE, 2);
      if (p3 > 0) curve(bw, p3, CYAN, 2, null, true);
      if (p4 > 0) { ctx.globalAlpha = p4; curve(bw, 1, GOLD, 4); ctx.globalAlpha = 1; }
      const lg = [['speed cap', 'rgba(255,255,255,.6)'], ['forward pass', BLUE], ['backward pass', CYAN], ['final ṡ(s)', GOLD]];
      lg.forEach(([l, c], i) => { const x = 60 + (i % 2) * 130, y = 14 + Math.floor(i / 2) * 16; ctx.fillStyle = c; ctx.fillRect(x, y, 12, 3); ctx.fillStyle = '#cfd6e6'; ctx.fillText(l, x + 18, y + 5); });
      if (run && k < 6) raf = requestAnimationFrame(draw);
    }
    const go = () => { if (run) return; run = true; t0 = performance.now(); raf = requestAnimationFrame(draw); };
    const once = new IntersectionObserver(es => { if (es[0].isIntersecting) { go(); once.disconnect(); } }, { threshold: .4 }); once.observe(S.c);
    document.querySelector('[data-replay="ts"]').addEventListener('click', () => { run = false; cancelAnimationFrame(raf); go(); });
  })();

  /* ---------- two-view agreement ---------- */
  (function () {
    const S = setup('vizViews'); if (!S) return;
    const { ctx } = S; let raf, run = false, t0;
    function cam(x, y, col, label) {
      ctx.fillStyle = col; ctx.strokeStyle = col; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x - 18, y - 12, 36, 22, 5) : ctx.rect(x - 18, y - 12, 36, 22); ctx.fill();
      ctx.fillStyle = '#0a0f1f'; ctx.beginPath(); ctx.arc(x, y + 10, 7, 0, 7); ctx.fill();
      ctx.fillStyle = col; ctx.font = '11px JetBrains Mono, monospace'; ctx.fillText(label, x - 22, y - 20);
    }
    function draw(t) {
      const W = S.w, H = S.h; ctx.clearRect(0, 0, W, H);
      const k = reduce ? 10 : (t - t0) / 1000, ph = k % 8;
      const ty = H - 40, bx = W * 0.5;
      ctx.fillStyle = 'rgba(76,141,255,.15)'; ctx.fillRect(0, ty, W, 40);
      // target outline and actual (shifted) block
      ctx.setLineDash([5, 4]); ctx.strokeStyle = GREEN; ctx.lineWidth = 2; ctx.strokeRect(bx - 40, ty - 34, 80, 34); ctx.setLineDash([]);
      ctx.fillStyle = '#b0703f'; ctx.fillRect(bx - 40 + 16, ty - 34, 80, 34);
      ctx.font = '11px JetBrains Mono, monospace'; ctx.fillStyle = GREEN; ctx.fillText('expected', bx - 40, ty + 16);
      const c1 = [bx - 20, 46];
      const slide = Math.min(1, Math.max(0, (ph - 1.4) / 1.2));
      const c2 = [bx - 20 + slide * 150, 46];
      const rays = (c, col, a) => { ctx.globalAlpha = a; ctx.strokeStyle = col; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(c[0], c[1] + 14); ctx.lineTo(bx - 24, ty - 34); ctx.moveTo(c[0], c[1] + 14); ctx.lineTo(bx + 56, ty - 34); ctx.stroke(); ctx.globalAlpha = 1; };
      rays(c1, BLUE, ph > 0.4 ? .8 : 0);
      if (slide > 0) rays(c2, CYAN, slide);
      cam(c1[0], c1[1], BLUE, 'view 1');
      if (slide > 0) cam(c2[0], c2[1], CYAN, 'view 2');
      if (ph > 0.8) { ctx.fillStyle = BLUE; ctx.fillText('view 1: shifted?', 14, 22); }
      if (slide > 0.2) { ctx.strokeStyle = MUTED; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(c1[0], 82); ctx.lineTo(c2[0], 82); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = MUTED; ctx.fillText('≥ 3 cm apart (slide 55 mm)', (c1[0] + c2[0]) / 2 - 80, 98); }
      if (ph > 3) { ctx.fillStyle = CYAN; ctx.fillText('view 2: shifted, pose within 3.5 mm / 4°', 14, 40); }
      if (ph > 4) { const a = Math.min(1, (ph - 4) / .4); ctx.globalAlpha = a; ctx.fillStyle = GOLD; ctx.font = '600 13px Inter, sans-serif'; ctx.fillText('✓ views agree → re-grasp and re-place', W - 280, ty - 54); ctx.globalAlpha = 1; }
      if (run) raf = requestAnimationFrame(draw);
    }
    whenVisible(S.c, () => { if (run) return; run = true; t0 = performance.now(); raf = requestAnimationFrame(draw); }, () => { run = false; cancelAnimationFrame(raf); });
  })();
})();
