import { gaps, shift, type Pose, type Scene, type Vocab } from './core';
import { draw, fit, type Paths, type View } from './draw';
import type { Kind } from './worker';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const base = new URL('./', location.href).href, canvas = $<HTMLCanvasElement>('map'), g = canvas.getContext('2d')!;
const STOPS: (number | 'city')[] = [0, 25, 50, 100, 200, 400, 1000, 'city'];
declare const MODEL_BYTES: Record<Kind, number>;
const NAME: Record<Kind, string> = { fp32: '32-bit', bf16: 'bf16', bf16_mixed: 'bf16, repaired' };
const DIRECTION = 0.7, TURN = Math.PI / 2;

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
let scenes: Scene[] = [], vocab: Vocab, at = 0, kind: Kind = 'bf16', ref: Paths | null = null, cur: Paths | null = null, off: (number | null)[] = [], view: View | null = null, id = 0;
const waiting = new Map<number, (m: any) => void>(), refs = new Map<number, Paths>();
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
let playing = !still, clock = still ? 11 : 0, last = 0;

worker.onmessage = ({ data: m }) => {
  if (m.type === 'bytes') { if (!ref || !cur) $('status').textContent = m.n >= MODEL_BYTES[m.kind as Kind] ? 'Starting the model' : `Loading the ${NAME[m.kind as Kind]} model, ${(m.n / 1e6).toFixed(1)} of ${(MODEL_BYTES[m.kind as Kind] / 1e6).toFixed(1)} MB`; return; }
  waiting.get(m.id)?.(m); waiting.delete(m.id);
};
worker.onerror = () => { dead = true; for (const f of waiting.values()) f({ type: 'error', message: DEAD }); waiting.clear(); };
const DEAD = 'The model could not start in this browser. The measured results are below.';
let dead = false;
const ask = (frame: Pose, k: Kind) => new Promise<any>((done) => { if (dead) return done({ type: 'error', message: DEAD }); const n = ++id; waiting.set(n, done); worker.postMessage({ id: n, scene: scenes[at], frame, kind: k, vocab, base }); });

const frameOf = (s: Scene, stop: number | 'city'): Pose => (stop === 'city' ? [0, 0, 0] : stop === 0 ? s.origin : shift(s.origin, stop, DIRECTION, TURN));
const label = (stop: number | 'city') => (stop === 'city' ? 'city map' : `${stop.toLocaleString('en')} m`);
let ticket = 0;
async function update() {
  const mine = ++ticket, scene = at, s = scenes[at], stop = STOPS[+$<HTMLInputElement>('shift').value];
  $('far').textContent = label(stop); $('shift').setAttribute('aria-valuetext', label(stop));
  $('stage').setAttribute('aria-busy', 'true'); $('status').textContent = 'Predicting the next 5.5 seconds';
  cur = null; off = []; $('count').textContent = '…'; $('worst').textContent = '…';
  if (!refs.has(scene)) {
    ref = null;
    const r = await ask(s.origin, 'fp32');
    if (r.type === 'error') { if (mine === ticket) fail(r.message); return; }
    refs.set(scene, r.paths);
    if (mine !== ticket) return;
  }
  ref = refs.get(scene)!; resize();
  const r = await ask(frameOf(s, stop), kind);
  if (mine !== ticket) return;
  if (r.type === 'error') return fail(r.message);
  cur = r.paths; off = gaps(ref, cur!);
  const seen = off.filter((v) => v !== null) as number[], moved = seen.filter((v) => v > 1), n = moved.length;
  $('count').textContent = `${n} of ${seen.length}`;
  $('worst').textContent = n ? `${Math.max(...seen).toFixed(Math.max(...seen) < 10 ? 1 : 0)} m` : 'under 1 m';
  $('status').textContent = `${n} of ${seen.length} paths changed. Computed in your browser in ${(r.ms / 1000).toFixed(1)} s, ${NAME[kind]}, origin ${stop === 'city' ? `${(Math.hypot(s.origin[0], s.origin[1]) / 1000).toFixed(1)} km away, at the zero point of the city map` : stop === 0 ? 'at the recording car' : `${label(stop)} away and turned by 90°`}.`;
  $('stage').removeAttribute('aria-busy');
  if (!still) clock = 0;
}
function fail(m: string) { cur = null; off = []; $('count').textContent = '–'; $('worst').textContent = '–'; $('status').textContent = `${m} Reload the page to try again.`; $('stage').removeAttribute('aria-busy'); }
function resize() {
  const r = $('view').getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2);
  canvas.width = Math.round(r.width * d); canvas.height = Math.round(r.height * d); g.setTransform(d, 0, 0, d, 0, 0);
  if (ref) view = fit(scenes[at], ref, r.width, r.height);
}
function tick(now: number) {
  if (playing && now - last < 200) clock = clock > 13 ? 0 : clock + ((now - last) / 1000) * 2.2;
  last = now;
  if (ref && view) draw(g, view, scenes[at], ref, cur, off, Math.min(clock, 11)); else g.clearRect(0, 0, canvas.width, canvas.height);
  requestAnimationFrame(tick);
}
async function start() {
  const get = async (f: string) => { const r = await fetch(base + f); if (!r.ok) throw new Error('The scenes did not load.'); return r.json(); };
  [scenes, vocab] = await Promise.all([get('scenes.json'), get('vocab.json')]);
  $('scenes').replaceChildren(...scenes.map((s, i) => { const b = document.createElement('button'); b.textContent = s.title; b.ariaPressed = String(i === 0); b.onclick = () => { at = i; for (const c of $('scenes').children) c.ariaPressed = String(c === b); void update(); }; return b; }));
  for (const b of $('kinds').querySelectorAll('button')) b.onclick = () => { kind = b.dataset.kind as Kind; for (const c of $('kinds').querySelectorAll('button')) c.ariaPressed = String(c === b); void update(); };
  let timer = 0; $('shift').oninput = () => { $('far').textContent = label(STOPS[+$<HTMLInputElement>('shift').value]); clearTimeout(timer); timer = window.setTimeout(update, 120); };
  const play = $('play'); const name = () => { play.textContent = playing ? 'Pause' : 'Play'; }; name();
  play.onclick = () => { playing = !playing; if (playing && clock >= 11) clock = 0; name(); };
  new ResizeObserver(resize).observe($('view')); requestAnimationFrame(tick);
  await update();
}
start().catch((e) => fail(e.message));
