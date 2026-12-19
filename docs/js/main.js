(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- nav, progress, active link ---------- */
  const nav = $('#nav'), bar = $('#progress');
  const links = $$('.nav-links a');
  // multi-page site: the active link is the current page (set by data-page on <body>)
  const page = document.body.dataset.page;
  links.forEach(a => a.classList.toggle('active', a.dataset.page === page));
  function onScroll() {
    const y = scrollY, h = document.documentElement.scrollHeight - innerHeight;
    if (bar) bar.style.width = (h > 0 ? (y / h) * 100 : 0) + '%';
    nav.classList.toggle('scrolled', y > 30);
  }
  addEventListener('scroll', onScroll, { passive: true }); onScroll();
  $('#navToggle').addEventListener('click', () => nav.classList.toggle('open'));
  links.forEach(a => a.addEventListener('click', () => nav.classList.remove('open')));

  /* ---------- reveal ---------- */
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
  }), { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });
  $$('.reveal, .card').forEach(el => io.observe(el));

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
  const lb = $('#lightbox') || document.body.appendChild(Object.assign(document.createElement('div'), { className: 'lightbox', id: 'lightbox', innerHTML: '<img alt=""><button aria-label="Close">×</button>' })), lbImg = $('img', lb);
  const open = src => { lbImg.src = src; lb.classList.add('open'); };
  const pf = $('#pipelineFig'); if (pf) pf.addEventListener('click', () => open('assets/img/pipeline.jpg'));
  $$('.gallery figure, .steps3 figure, .before-after figure, .gr-fig').forEach(f => f.addEventListener('click', () => open($('img', f).src)));

  /* ---------- deep links into how.html: #stage-* falls back to the matching card ---------- */
  const STAGE_FALLBACK = { 'stage-design': 'card-buildable', 'stage-calibrate': 'card-calibration', 'stage-perceive': 'card-perception',
    'stage-plan': 'card-ik', 'stage-routes': 'card-routes', 'stage-verify': 'card-verify' };
  function followHash() {
    const id = decodeURIComponent(location.hash.slice(1));
    if (!id || document.getElementById(id)) return;
    const fb = document.getElementById(STAGE_FALLBACK[id] || '');
    if (fb) setTimeout(() => fb.scrollIntoView({ block: 'start' }), 60);
  }
  followHash(); addEventListener('hashchange', followHash);
  /* keep a deep-linked target in place while images and canvases above it finish loading */
  (function holdHash() {
    const id = decodeURIComponent(location.hash.slice(1));
    const el = id && (document.getElementById(id) || document.getElementById(STAGE_FALLBACK[id] || ''));
    if (!el) return;
    let user = false; const stop = () => { user = true; };
    ['wheel', 'touchstart', 'keydown', 'mousedown'].forEach(ev => addEventListener(ev, stop, { once: true, passive: true }));
    const fix = () => { if (!user) el.scrollIntoView({ block: 'start' }); };
    [150, 500, 1000, 1800, 3000].forEach(t => setTimeout(fix, t));
    addEventListener('load', fix);
  })();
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
    if (badge) badge.textContent = String(+k + 1).padStart(2, '0');
  }), { rootMargin: '-45% 0px -45% 0px' });
  steps.forEach(s => stio.observe(s));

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

})();
