import { readFileSync, statSync } from 'node:fs';
import { defineConfig } from 'vite';

const dir = process.env.RESULTS ?? new URL('../results/', import.meta.url).pathname;
/** Fill {{pct expression}} in the page from the result files, so that the text cannot drift from the measurements. */
export function fill(html: string): string {
  const read = (n: string) => JSON.parse(readFileSync(`${dir}/${n}.json`, 'utf8'));
  const r = { a: read('fp32'), b: read('bf16'), c: read('mixed'), k: read('cause') };
  const show: Record<string, (v: number) => string> = {
    pct: (v) => (v === 0 ? '0%' : v < 0.0005 ? 'under 0.1%' : `${(v * 100).toFixed(1)}%`),
    n0: (v) => Math.round(v).toLocaleString('en'), n2: (v) => v.toFixed(2), n3: (v) => v.toFixed(3), w: (v) => String(Math.max(v * 100, 0.25).toFixed(2)),
  };
  const stops: [string, string][] = [['0', 'Not moved'], ['50', '50 m'], ['100', '100 m'], ['200', '200 m'], ['400', '400 m'], ['1000', '1,000 m'], ['city', 'Raw city map, km away']];
  const bars = stops.map(([k, l]) => `<div class="bar"><span>${l}</span><div>${[['plain', ''], ['mixed', 'ok']].map(([m, c]) => { const e = `a.open["${k}|bf16|${m}"].moving.flip`; return `<i class="${c}" style="--w:{{w ${e}}}">{{pct ${e}}}</i>`; }).join('')}</div></div>`).join('');
  const rows = [['a', '32-bit', '0|fp32|plain'], ['b', 'bf16', '0|bf16|plain'], ['c', 'bf16, repaired', '0|bf16|mixed']].map(([m, l, own]) => `<tr><td>${l}</td>${[own, '200|bf16|plain', '200|bf16|mixed'].map((k) => `<td>{{n3 ${m}.open["${k}"].all.nll}}</td>`).join('')}</tr>`).join('');
  return html.replace('<!--bars-->', bars).replace('<!--rows-->', rows).replace(/\{\{(\w+) (.+?)\}\}/g, (_, f, e) => {
    const v = new Function('a', 'b', 'c', 'k', `return ${e}`)(r.a, r.b, r.c, r.k);
    if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error(`No number for ${e}`);
    return show[f](v);
  });
}
export default defineConfig({
  base: './', define: { MODEL_BYTES: JSON.stringify(Object.fromEntries(['fp32', 'bf16', 'bf16_mixed'].map((k) => [k, statSync(new URL(`./public/models/${k}.onnx`, import.meta.url)).size]))) }, build: { target: 'es2022', assetsInlineLimit: 0, outDir: 'dist' }, worker: { format: 'es' },
  plugins: [{ name: 'fill', transformIndexHtml: { order: 'pre', handler: fill } },
    // the style sheet goes into the page, so that it never shows bare
    { name: 'inline-css', enforce: 'post', generateBundle(_, b) { for (const h of Object.values(b)) if (h.type === 'asset' && h.fileName.endsWith('.html')) for (const [k, c] of Object.entries(b)) if (k.endsWith('.css') && c.type === 'asset') { h.source = String(h.source).replace(new RegExp(`<link[^>]*${k.split('/').pop()!.replace(/[.]/g, '\\.')}[^>]*>`), () => `<style>${String(c.source).replace(/url\((["']?)\.?\/?(?!data:|https?:)/g, `url($1./assets/`)}</style>`); delete b[k]; } } }],
});
