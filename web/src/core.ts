// The same steps as same_road/batch.py and evaluate.py: city poses -> a chosen frame -> model inputs -> rollout.
// All geometry before the model is float64, like in Python; the model itself takes float32.
export type Pose = [number, number, number];
export interface Scene {
  name: string; title: string; origin: Pose; cls: number[]; size: [number, number][];
  pose: (Pose | null)[][]; vel: [number, number][][];   // [agent][time]
  map: number[][];                                        // x, y, heading, then 8 features
}
export const STEPS = 22, NOW = 10, NONE = 512;
export type Vocab = Pose[][];

const wrap = (a: number) => { const t = 2 * Math.PI, m = (a + Math.PI) % t; return (m < 0 ? m + t : m) - Math.PI; };

export function toFrame(p: Pose, f: Pose): Pose {
  const dx = p[0] - f[0], dy = p[1] - f[1], c = Math.cos(f[2]), s = Math.sin(f[2]);
  return [dx * c + dy * s, -dx * s + dy * c, wrap(p[2] - f[2])];
}
export function fromFrame(p: Pose, f: Pose): Pose {
  const c = Math.cos(f[2]), s = Math.sin(f[2]);
  return [p[0] * c - p[1] * s + f[0], p[0] * s + p[1] * c + f[1], p[2] + f[2]];
}
/** Move a frame by some metres in a direction and turn it, both measured in the frame itself. */
export function shift(f: Pose, metres: number, direction: number, turn: number): Pose {
  return [f[0] + metres * Math.cos(f[2] + direction), f[1] + metres * Math.sin(f[2] + direction), f[2] + turn];
}

const HALF = [[2.3, 0.95], [0.95, 0.38], [0.35, 0.35]];
const corners = (m: Pose, [hx, hy]: number[]) => {
  const c = Math.cos(m[2]), s = Math.sin(m[2]), out: number[] = [];
  for (const [i, j] of [[1, 1], [1, -1], [-1, -1], [-1, 1]]) { const x = i * hx, y = j * hy; out.push(m[0] + x * c - y * s, m[1] + x * s + y * c); }
  return out;
};
export function encode(a: Pose, b: Pose, cls: number, vocab: Vocab): number {
  const m = corners(toFrame(b, a), HALF[cls]);
  let best = 0, d = Infinity;
  vocab[cls].forEach((v, i) => { const q = corners(v, HALF[cls]); let e = 0; for (let k = 0; k < 8; k++) e += (q[k] - m[k]) ** 2; if (e < d) { d = e; best = i; } });
  return best;
}

export interface Inputs {
  agents: number; pieces: number; pose: Float32Array; feats: Float32Array; cls: BigInt64Array; prev: BigInt64Array;
  valid: Uint8Array; mpose: Float32Array; mfeats: Float32Array; mvalid: Uint8Array;
}
/** Model inputs with history up to `upto` and nothing after it. */
export function inputs(s: Scene, frame: Pose, vocab: Vocab, upto = STEPS - 1): Inputs {
  const A = s.cls.length, M = s.map.length;
  const x: Inputs = {
    agents: A, pieces: M, pose: new Float32Array(A * STEPS * 3), feats: new Float32Array(A * STEPS * 5), cls: BigInt64Array.from(s.cls, BigInt),
    prev: new BigInt64Array(A * STEPS).fill(BigInt(NONE)), valid: new Uint8Array(A * STEPS), mpose: new Float32Array(M * 3), mfeats: new Float32Array(M * 8),
    mvalid: new Uint8Array(M).fill(1),
  };
  for (let a = 0; a < A; a++) for (let t = 0; t <= upto; t++) {
    const p = s.pose[a][t], i = a * STEPS + t;
    if (!p) continue;
    x.valid[i] = 1;
    x.pose.set(toFrame(p, frame), i * 3);
    const [vx, vy] = s.vel[a][t], c = Math.cos(p[2]), n = Math.sin(p[2]), lon = vx * c + vy * n, lat = -vx * n + vy * c;
    x.feats.set([Math.hypot(lon, lat) / 10, lon / 10, lat / 10, s.size[a][0] / 5, s.size[a][1] / 5], i * 5);
    const q = t ? s.pose[a][t - 1] : null;
    if (q) x.prev[i] = BigInt(encode(q, p, s.cls[a], vocab));
  }
  s.map.forEach((m, i) => { x.mpose.set(toFrame([m[0], m[1], m[2]], frame), i * 3); x.mfeats.set(m.slice(3), i * 8); });
  return x;
}

export type Run = (x: Inputs) => Promise<Float32Array>;   // logits, [agent][time][512]
/** Greedy closed loop from the present. Calls `each` after every half second with city poses, null for absent agents. */
export async function rollout(s: Scene, frame: Pose, vocab: Vocab, run: Run, steps = 11, each?: (paths: (Pose[] | null)[]) => boolean | void) {
  const x = inputs(s, frame, vocab, NOW), A = x.agents;
  const paths: (Pose[] | null)[] = s.pose.map((p) => (p[NOW] ? [p[NOW] as Pose] : null));
  let broken = 0;
  for (let t = NOW; t < NOW + steps; t++) {
    const logits = await run(x);
    for (let a = 0; a < A; a++) {
      const path = paths[a];
      if (!path) continue;
      const i = a * STEPS + t, j = i + 1;
      let best = 0, top = -Infinity, nan = false;
      for (let k = 0; k < 512; k++) { const v = logits[i * 512 + k]; if (v > top) { top = v; best = k; } else if (v !== v) nan = true; }
      if (nan) broken++;
      const m = vocab[s.cls[a]][best], px = x.pose[i * 3], py = x.pose[i * 3 + 1], h = x.pose[i * 3 + 2], c = Math.cos(h), n = Math.sin(h);
      const q: Pose = [px + c * m[0] - n * m[1], py + n * m[0] + c * m[1], h + m[2]];
      x.pose.set(q, j * 3); x.valid[j] = 1; x.prev[j] = BigInt(best);
      x.feats.set([Math.hypot(m[0], m[1]) / 5, m[0] / 5, m[1] / 5, x.feats[i * 5 + 3], x.feats[i * 5 + 4]], j * 5);
      path.push(fromFrame(q, frame));
    }
    if (each?.(paths) === false) break;
  }
  return { paths, broken };
}
/** The largest distance between two futures of each road user. */
export function gaps(a: (Pose[] | null)[], b: (Pose[] | null)[]): (number | null)[] {
  return a.map((p, i) => { const q = b[i]; if (!p || !q) return null; let g = 0; for (let t = 0; t < Math.min(p.length, q.length); t++) g = Math.max(g, Math.hypot(p[t][0] - q[t][0], p[t][1] - q[t][1])); return g; });
}
