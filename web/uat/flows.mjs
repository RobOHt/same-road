// Drives the page like a visitor. node uat/flows.mjs <url> <desktop|phone> [out dir]   ENGINE=webkit|chromium
import pw from 'playwright-core';
import { mkdirSync } from 'node:fs';
const [url, size = 'desktop', out = '../docs/uat'] = process.argv.slice(2), engine = process.env.ENGINE ?? 'webkit';
const phone = size === 'phone';
mkdirSync(out, { recursive: true });
const b = await pw[engine].launch();
const c = await b.newContext(phone ? { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true } : { viewport: { width: 1280, height: 900 } });
const p = await c.newPage(), bad = [];
p.on('pageerror', (e) => bad.push(`page error: ${e.message}`));
p.on('console', (m) => m.type() === 'error' && bad.push(`console: ${m.text()}`));
p.on('response', (r) => r.status() >= 400 && bad.push(`${r.status()} ${r.url()}`));
const check = (ok, what) => { if (what !== 'a count is shown' || !ok) console.log(ok ? 'ok  ' : 'FAIL', what); if (!ok) bad.push(what); };
const press = (l) => (phone ? l.tap() : l.click());
const settled = async () => { await p.waitForTimeout(250);  await p.waitForFunction(() => !document.getElementById('stage').hasAttribute('aria-busy'), null, { timeout: 60000 }); const [n, of] = (await p.textContent('#count')).split(' of ').map(Number); check(n <= of, 'a count is shown'); return { n, of, status: await p.textContent('#status') }; };
const slide = async (v) => { await p.locator('#shift').evaluate((e, v) => { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); }, String(v)); return settled(); };
const kind = async (k) => { await press(p.locator(`[data-kind=${k}]`)); return settled(); };
const shot = (n) => p.screenshot({ path: `${out}/${engine}-${size}-${n}.png` });

const t0 = Date.now(); await p.goto(url); const first = await settled();
console.log(`first answer after ${((Date.now() - t0) / 1000).toFixed(1)} s, ${first.n} of ${first.of}`);
check(/Computed in your browser/.test(first.status), 'the first prediction is computed on load');
await p.waitForTimeout(1500); await shot('top');
const scenes = await p.locator('#scenes button').count(); check(scenes >= 3, `${scenes} scenes`);
let plain = 0, fixed = 0;
for (let i = 0; i < scenes; i++) {
  await press(p.locator('#scenes button').nth(i));
  await kind('fp32'); const a = await slide(4); check(a.n === 0, `scene ${i + 1}: 32-bit does not care about 200 m`);
  const r = await kind('bf16'); const f = await kind('bf16_mixed');
  console.log(`     bf16 ${r.n} of ${r.of}, repaired ${f.n}`); plain += r.n; fixed += f.n;
  check(f.n <= r.n, `scene ${i + 1}: the repair is no worse`);
}
check(plain > 3 * fixed && plain > 0, `over all scenes bf16 moves ${plain} paths and repaired ${fixed}`);
await kind('bf16'); const city = await slide(7); check(/km away/.test(city.status), 'raw city map'); await shot('city');
// a fast change of mind must end on the last choice
for (const v of [1, 3, 5, 0]) await p.locator('#shift').evaluate((e, v) => { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); }, String(v));
const last = await settled(); check(/at the recording car/.test(last.status), 'only the last of several quick choices counts');
const play = p.locator('#play'), before = await play.textContent(); await press(play); check((await play.textContent()) !== before, 'pause and play');
if (!phone) { await p.locator('#shift').focus(); await p.keyboard.press('ArrowRight'); await settled(); check((await p.textContent('#far')) === '25 m', 'the slider works from the keyboard'); }
check(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'no sideways scroll');
check(!(await p.content()).includes('{{'), 'no unfilled numbers');
check(await p.evaluate(async () => { await document.fonts.ready; return [...document.fonts].some((f) => f.family.includes('Overpass') && f.status === 'loaded'); }), 'the typeface loads');
for (const id of ['results', 'repair']) { await p.locator(`#${id}`).scrollIntoViewIfNeeded(); await p.evaluate((i) => document.getElementById(i).scrollIntoView(), id); await p.waitForTimeout(200); await shot(id); }
await p.screenshot({ path: `${out}/${engine}-${size}-full.png`, fullPage: true });
// what a visitor sees when things do not load
for (const [what, glob, act] of [['a missing model', '**/bf16_mixed.onnx', async (q) => { await q.locator('[data-kind=bf16_mixed]').click(); }], ['a blocked worker', '**/worker-*.js', async () => {}]]) {
  const q = await (await b.newContext()).newPage(); await q.route(glob, (r) => r.abort()); await q.goto(url);
  if (glob.includes('mixed')) await q.waitForFunction(() => /Computed/.test(document.getElementById('status').textContent), null, { timeout: 60000 });
  await act(q); const said = await q.waitForFunction(() => /Reload the page/.test(document.getElementById('status').textContent), null, { timeout: 20000 }).then(() => true, () => false);
  check(said && (await q.textContent('#count')) === '–', `${what} is reported and clears the score`); await q.close();
}
await b.close();
if (bad.length) { console.log('\n' + bad.join('\n')); process.exit(1); }
console.log('all flows pass');
