/* Light / dark theme. The initial theme is set before first paint by the inline script in <head>;
 * this file wires the toggle and gives the canvas/WebGL visuals one place to read theme colours. */
export const isLight = () => document.documentElement.dataset.theme === 'light';
export const cssVar = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
/* Colours for drawings on the card stages (canvas 2D and three.js), per theme. */
export function palette() {
  const L = isLight();
  return {
    light: L,
    text: L ? '#1d2433' : '#e8edf7',
    muted: L ? '#4e586c' : '#9aa7c2',
    dim: L ? '#7a8396' : '#6b7895',
    grid: L ? 'rgba(30,40,70,.10)' : 'rgba(148,170,220,.12)',
    axis: L ? 'rgba(30,40,70,.35)' : 'rgba(200,210,235,.35)',
    panel: L ? 'rgba(255,255,255,.88)' : 'rgba(10,15,31,.78)',
    stage: L ? '#eef1f7' : '#0b1020',
    gold: L ? '#c98a00' : '#fdb515',
    goldText: L ? '#946200' : '#fdb515',
    blue: L ? '#2f6fe0' : '#4c8dff',
    cyan: L ? '#0f9aa3' : '#3ad1d8',
    red: L ? '#d64545' : '#ff6b6b',
    green: L ? '#1f9d5a' : '#3ddc84',
    purple: L ? '#6d4fd8' : '#9b7bff',
  };
}
export function onTheme(fn) { addEventListener('themechange', () => fn(palette())); }

const btn = document.getElementById('themeToggle');
if (btn) {
  const sync = () => btn.setAttribute('aria-label', isLight() ? 'Switch to dark theme' : 'Switch to light theme');
  sync();
  btn.addEventListener('click', () => {
    const next = isLight() ? 'dark' : 'light';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('theme', next); } catch (e) { /* private mode */ }
    sync();
    dispatchEvent(new CustomEvent('themechange', { detail: next }));
  });
  // follow the system setting while the visitor has not chosen
  matchMedia('(prefers-color-scheme: light)').addEventListener('change', e => {
    let saved = null; try { saved = localStorage.getItem('theme'); } catch (x) { /* ignore */ }
    if (saved) return;
    document.documentElement.dataset.theme = e.matches ? 'light' : 'dark'; sync();
    dispatchEvent(new CustomEvent('themechange', { detail: document.documentElement.dataset.theme }));
  });
}
