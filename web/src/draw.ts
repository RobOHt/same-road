import { toFrame, type Pose, type Scene } from './core';
export interface View { w: number; h: number; k: number; cx: number; cy: number; frame: Pose }
export type Paths = (Pose[] | null)[];
const C = { road: '#33373f', cross: '#565c68', same: '#ffffff', off: '#ff5a36', ego: '#ffd400', past: '#8b93a3' };

/** A view of the scene in the ego car's frame, turned so that its long side lies along the canvas. */
export function fit(s: Scene, ref: Paths, w: number, h: number): View {
  const pts = ref.flatMap((p) => (p ? [p[0], p[p.length - 1]] : [])).map((p) => toFrame(p, s.origin));
  const mx = pts.reduce((a, p) => a + p[0], 0) / pts.length, my = pts.reduce((a, p) => a + p[1], 0) / pts.length;
  let xx = 0, yy = 0, xy = 0; for (const p of pts) { xx += (p[0] - mx) ** 2; yy += (p[1] - my) ** 2; xy += (p[0] - mx) * (p[1] - my); }
  const turn = 0.5 * Math.atan2(2 * xy, xx - yy) + (w < h ? -Math.PI / 2 : 0);
  const frame: Pose = [s.origin[0], s.origin[1], s.origin[2] + turn];
  const q = ref.flatMap((p) => (p ? [p[0], p[p.length - 1]] : [])).map((p) => toFrame(p, frame));
  const xs = q.map((p) => p[0]), ys = q.map((p) => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  return { w, h, k: Math.min(w / (x1 - x0 + 24), h / (y1 - y0 + 24)), cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, frame };
}
const xy = (v: View, p: Pose): Pose => { const q = toFrame(p, v.frame); return [v.w / 2 + (q[0] - v.cx) * v.k, v.h / 2 - (q[1] - v.cy) * v.k, -q[2]]; };

function at(path: Pose[], t: number): Pose {
  const i = Math.min(Math.floor(t), path.length - 1), j = Math.min(i + 1, path.length - 1), f = t - i, a = path[i], b = path[j];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + Math.atan2(Math.sin(b[2] - a[2]), Math.cos(b[2] - a[2])) * f];
}

export function draw(g: CanvasRenderingContext2D, v: View, s: Scene, ref: Paths, cur: Paths | null, off: (number | null)[], t: number) {
  g.clearRect(0, 0, v.w, v.h);
  g.lineCap = 'round';
  for (const m of s.map) {
    const [x, y, h] = xy(v, [m[0], m[1], m[2]]), l = (m[3] * 10 * v.k) / 2, crossing = m[9] === 1;
    g.strokeStyle = crossing ? C.cross : C.road; g.lineWidth = (crossing ? 2.5 : 3.4) * v.k;
    g.beginPath(); g.moveTo(x - Math.cos(h) * l, y - Math.sin(h) * l); g.lineTo(x + Math.cos(h) * l, y + Math.sin(h) * l); g.stroke();
  }
  const line = (p: Pose[], color: string, width: number, dash: number[] = []) => {
    g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.beginPath();
    p.forEach((q, i) => { const [x, y] = xy(v, q); if (i) g.lineTo(x, y); else g.moveTo(x, y); }); g.stroke(); g.setLineDash([]);
  };
  const box = (p: Pose, size: number[], color: string, fill: boolean) => {
    const [x, y, h] = xy(v, p), l = Math.max(size[0] * v.k, 5), w = Math.max(size[1] * v.k, 3.5);
    g.save(); g.translate(x, y); g.rotate(h); g.beginPath(); g.roundRect(-l / 2, -w / 2, l, w, Math.min(3, w / 3));
    if (fill) { g.fillStyle = color; g.fill(); } else { g.strokeStyle = color; g.lineWidth = 1.5; g.stroke(); } g.restore();
  };
  ref.forEach((p, i) => {
    if (!p) return;
    const wrong = cur && (off[i] ?? 0) > 1;
    line(p, wrong ? C.past : C.same, wrong ? 2 : 1.6, wrong ? [4, 5] : []);
    if (!wrong) box(at(p, t), s.size[i], C.same, true);
  });
  cur?.forEach((p, i) => { const r = ref[i]; if (p && r && (off[i] ?? 0) > 1) { box(at(r, t), s.size[i], C.past, false); line(p, C.off, 3); box(at(p, t), s.size[i], C.off, true); } });
  const [ex, ey] = xy(v, s.origin); g.strokeStyle = C.ego; g.lineWidth = 2; g.beginPath(); g.arc(ex, ey, 6, 0, 7); g.moveTo(ex - 11, ey); g.lineTo(ex + 11, ey); g.moveTo(ex, ey - 11); g.lineTo(ex, ey + 11); g.stroke();
}
