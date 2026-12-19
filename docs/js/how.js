/* How it works: stage navigation that highlights the stage being read. */
(function () {
  const nav = document.getElementById('stageNav');
  if (!nav) return;
  const links = [...nav.querySelectorAll('a')];
  const stages = links.map(a => document.getElementById(a.dataset.stage));
  function update() {
    const y = innerHeight * 0.35;
    let cur = 0;
    stages.forEach((s, i) => { if (s && s.getBoundingClientRect().top <= y) cur = i; });
    links.forEach((a, i) => a.classList.toggle('on', i === cur));
    const on = links[cur];
    if (on && nav.scrollWidth > nav.clientWidth) {         // mobile: keep the active chip in view
      const l = on.offsetLeft - (nav.clientWidth - on.offsetWidth) / 2;
      if (Math.abs(nav.scrollLeft - l) > 4) nav.scrollLeft = l;
    }
  }
  addEventListener('scroll', update, { passive: true });
  addEventListener('resize', update);
  update();
})();
