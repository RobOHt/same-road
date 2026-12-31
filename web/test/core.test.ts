import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { describe, expect, it } from 'vitest';
import { fromFrame, inputs, rollout, shift, toFrame, STEPS, type Pose, type Scene, type Vocab } from '../src/core';
import { feeds } from '../src/model';

const dir = process.env.WEB_PUBLIC ?? new URL('../public', import.meta.url).pathname;
const read = (f: string) => JSON.parse(readFileSync(f, 'utf8'));
const scene: Scene = read(`${dir}/scenes.json`)[0], vocab: Vocab = read(`${dir}/vocab.json`);
const fx = read(process.env.FIXTURE ?? new URL('./fixture.json', import.meta.url).pathname);

describe('the page does what the Python code does', () => {
  it('goes into a frame and back', () => {
    const f: Pose = [3300.5, -1200.25, 2.4], p: Pose = [3310, -1190, 0.3], q = fromFrame(toFrame(p, f), f);
    expect(Math.hypot(q[0] - p[0], q[1] - p[1])).toBeLessThan(1e-9);
    expect(Math.hypot(...toFrame(shift(f, 250, 1, 0.5), f).slice(0, 2))).toBeCloseTo(250, 9);
  });
  it('builds the same inputs', () => {
    const x = inputs(scene, fx.frame, vocab);
    const far = (a: ArrayLike<number>, b: number[]) => { expect(a.length).toBe(b.length); return b.reduce((m, v, i) => Math.max(m, Math.abs(v - a[i])), 0); };
    expect(far(x.pose, fx.pose)).toBeLessThan(2e-3);
    // empty slots differ (Python keeps the size there), and the model never looks at them
    expect(far(x.feats, fx.feats.map((v: number, i: number) => (x.valid[Math.floor(i / 5)] ? v : 0)))).toBeLessThan(1e-3);
    expect(far(x.mpose, fx.mpose)).toBeLessThan(2e-3);
    const same = fx.prev.filter((v: number, i: number) => v === Number(x.prev[i])).length / fx.prev.length;
    expect(same).toBeGreaterThan(0.99);      // coordinates are rounded to 0.1 mm, so a tie may fall the other way
  });
  it('rolls out the same futures with the model', async () => {
    const ort = createRequire(import.meta.url)('onnxruntime-web'); ort.env.wasm.numThreads = 1;
    const s = await ort.InferenceSession.create(readFileSync(`${dir}/models/fp32.onnx`), { executionProviders: ['wasm'] });
    const { paths } = await rollout(scene, fx.frame, vocab, async (x) => (await s.run(feeds(ort, x))).logits.data);
    let worst = 0, n = 0;
    paths.forEach((p, a) => p?.forEach((q, t) => { const e = toFrame(q, fx.ego), r = fx.rollout[a][t]; n++; if (Math.hypot(e[0] - r[0], e[1] - r[1]) > 0.05) worst++; }));
    expect(paths.filter(Boolean).length).toBe(fx.live.filter(Boolean).length);
    expect(worst / n).toBeLessThan(0.02);
    expect(paths.find(Boolean)!.length).toBe(STEPS - 10);
  }, 60000);
});
