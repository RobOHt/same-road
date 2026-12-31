import * as ort from 'onnxruntime-web/wasm';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import { rollout, type Pose, type Scene, type Vocab } from './core';
import { feeds } from './model';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = { wasm: new URL(wasmUrl, self.location.href).href };
export type Kind = 'fp32' | 'bf16' | 'bf16_recentred' | 'bf16_split';
interface Job { id: number; scene: Scene; frame: Pose; kind: Kind; vocab: Vocab; base: string }
const sessions = new Map<Kind, Promise<ort.InferenceSession>>();
let latest = 0, chain: Promise<void> = Promise.resolve();

async function download(url: string, kind: Kind) {
  const r = await fetch(url);
  if (!r.ok || !r.body) throw new Error(`The model file did not load (${r.status}).`);
  const parts: Uint8Array[] = []; let n = 0;
  for (const rd = r.body.getReader(); ;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; postMessage({ type: 'bytes', kind, n }); }
  const all = new Uint8Array(n); let at = 0; for (const p of parts) { all.set(p, at); at += p.length; }
  return all;
}
function session(kind: Kind, base: string) {
  let s = sessions.get(kind);
  if (!s) { s = download(`${base}models/${kind}.onnx`, kind).then((b) => ort.InferenceSession.create(b, { executionProviders: ['wasm'] })); s.catch(() => sessions.delete(kind)); sessions.set(kind, s); }
  return s;
}
async function work({ id, scene, frame, kind, vocab, base }: Job) {
  if (id !== latest) return;
  try {
    const s = await session(kind, base), t0 = performance.now();
    if (id !== latest) return;
    const { paths, broken } = await rollout(scene, frame, vocab, async (x) => (await s.run(feeds(ort, x))).logits.data as Float32Array, 11, () => id === latest);
    if (id === latest) postMessage({ type: 'done', id, kind, paths, broken, ms: performance.now() - t0 });
  } catch (e) { postMessage({ type: 'error', id, message: e instanceof Error ? e.message : String(e) }); }
}
// jobs run one at a time, and a newer one ends the older one at its next half second
self.onmessage = (e: MessageEvent<Job>) => { latest = e.data.id; chain = chain.then(() => work(e.data)); };
