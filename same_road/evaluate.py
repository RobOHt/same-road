"""Does the prediction depend on where the origin is, and on the number type inside attention?

Every comparison uses the same weights, scenes and arithmetic outside the attention kernel.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .batch import NONE, features, make, prepare, to_frame
from .model import Config, DriveModel, Numerics

TYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
MODES = {"plain": {}, "recentred": dict(recentre=True), "split": dict(recentre=True, split=True),
         "map": dict(where=("map",)), "mixed": dict(where=("map",), recentre=True)}
SETTINGS = [("fp32", "plain"), ("fp32", "recentred")] + [("bf16", m) for m in MODES] + [("fp16", m) for m in ("plain", "recentred", "mixed")]
MOVING = 1.0  # m/s
BANDS = [0, 25, 50, 75, 100, 150, 1e9]


def load(run, device):
    ck = torch.load(Path(run) / "model.pt", map_location="cpu", weights_only=True)
    m = DriveModel(Config(**ck["config"])); m.load_state_dict(ck["model"])
    return m.to(device).eval(), np.load(Path(run) / "vocab.npy"), ck


def frames(d, idx, metres, seed):
    """The ego frame, moved by the given distance in a random direction and turned by a random angle."""
    rng = np.random.default_rng([seed, int(metres)])
    a, h = rng.uniform(-np.pi, np.pi, (2, len(d["origin"])))[:, idx]
    f = d["origin"][idx].copy()
    if metres:
        f += np.stack([metres * np.cos(a), metres * np.sin(a), h], -1)
    return f


@torch.no_grad()
def logits(model, d, idx, frame, num, device):
    x, y = make(d, idx, device, frame)
    return model(**x, num=num)[:, :, :-1].float(), y


class Tally:
    def __init__(self):
        self.r = []

    def add(self, l, ref, y, dist, scene, moving):
        ok = y >= 0
        p, q = l[ok].softmax(-1), ref[ok].softmax(-1)
        bad = ~torch.isfinite(l[ok]).all(-1)
        flip = (l[ok].argmax(-1) != ref[ok].argmax(-1)) | bad
        tv = torch.where(bad, 1.0, 0.5 * (p - q).abs().sum(-1))
        nll = -l[ok].log_softmax(-1).gather(-1, y[ok][:, None])[:, 0]
        s = scene[:, None, None].expand(ok.shape)[ok.cpu()]
        self.r.append(torch.stack([flip.float().cpu(), tv.cpu(), nll.cpu(), bad.float().cpu(), dist[ok.cpu()], s.float(), moving[ok.cpu()].float()]))

    def table(self):
        flip, tv, nll, bad, dist, scene, moving = torch.cat(self.r, 1).double().numpy()
        def row(m):
            if not m.any():
                return None
            return dict(n=int(m.sum()), scenes=len(np.unique(scene[m])), flip=float(flip[m].mean()), tv=float(tv[m].mean()),
                        nll=float(nll[m].mean()) if not bad[m].any() else None, bad=float(bad[m].mean()))
        # interval over scenes, because the states of one scene are not independent
        ids, inv = np.unique(scene, return_inverse=True)
        pick = np.random.default_rng(0).integers(len(ids), size=(1000, len(ids)))
        def interval(w):
            a, n = np.bincount(inv, flip * w), np.bincount(inv, w)
            return [float(v) for v in np.percentile(a[pick].sum(1) / np.maximum(n[pick].sum(1), 1), [2.5, 97.5])]
        return dict(all=row(flip >= 0), moving=row(moving > 0), flip_ci=interval(np.ones_like(flip)), moving_ci=interval((moving > 0) * 1.0),
                    bands=[row((dist >= lo) & (dist < hi)) for lo, hi in zip(BANDS, BANDS[1:])],
                    moving_bands=[row((moving > 0) & (dist >= lo) & (dist < hi)) for lo, hi in zip(BANDS, BANDS[1:])])


def open_loop(model, d, n, device, shifts, seed=0, batch=16):
    keys = [(s, t, m) for s in shifts for t, m in SETTINGS]
    tall = {k: Tally() for k in keys}
    for j in range(0, n, batch):
        idx = np.arange(j, min(n, j + batch))
        ref, y = logits(model, d, idx, None, Numerics(), device)
        dist = torch.from_numpy(np.hypot(*to_frame(d["pose"][idx], d["origin"][idx])[:, :, :-1, :2].transpose(3, 0, 1, 2)))
        fast = torch.from_numpy(np.hypot(*d["vel"][idx][:, :, :-1].transpose(3, 0, 1, 2)) > MOVING)
        for s, t, m in keys:
            f = np.zeros((len(idx), 3)) if s == "city" else frames(d, idx, s, seed)
            l, _ = logits(model, d, idx, f, Numerics(TYPES[t], **MODES[m]), device)
            tall[s, t, m].add(l, ref, y, dist, torch.from_numpy(idx), fast)
    return {f"{s}|{t}|{m}": v.table() for (s, t, m), v in tall.items()}


@torch.no_grad()
def rollout(model, d, idx, frame, num, vocab, device, start=10, steps=11):
    """Greedy closed loop from 5 s of history. Returns the poses back in the ego frame, in metres."""
    x, _ = make(d, idx, device, frame)
    voc = torch.from_numpy(vocab).float().to(device)[x["cls"]]
    size = np.broadcast_to(d["size"][idx][:, :, None], (*d["valid"][idx].shape, 2))
    alive = x["valid"][:, :, start].clone()
    x["valid"][:, :, start + 1:] = False
    for t in range(start, min(start + steps, x["pose"].shape[2] - 1)):
        a = model(**x, num=num)[:, :, t].nan_to_num(-1e9).argmax(-1)
        m = voc.gather(2, a[:, :, None, None].expand(-1, -1, 1, 3))[:, :, 0]
        p = x["pose"][:, :, t]
        c, s = p[..., 2].cos(), p[..., 2].sin()
        q = torch.stack([p[..., 0] + c * m[..., 0] - s * m[..., 1], p[..., 1] + s * m[..., 0] + c * m[..., 1], p[..., 2] + m[..., 2]], -1)
        x["pose"][:, :, t + 1] = torch.where(alive[..., None], q, x["pose"][:, :, t + 1])
        x["feats"][:, :, t + 1, 0] = m[..., :2].norm(dim=-1) * 2 / 10
        x["feats"][:, :, t + 1, 1:3] = m[..., :2] * 2 / 10
        x["feats"][:, :, t + 1, 3:] = x["feats"][:, :, t, 3:]
        x["prev"][:, :, t + 1], x["valid"][:, :, t + 1] = a, alive
    p = x["pose"].cpu().double().numpy()
    # frame coordinates -> city -> ego frame
    f = frame[:, None, None]
    c, s = np.cos(f[..., 2]), np.sin(f[..., 2])
    city = np.stack([p[..., 0] * c - p[..., 1] * s + f[..., 0], p[..., 0] * s + p[..., 1] * c + f[..., 1], p[..., 2] + f[..., 2]], -1)
    return to_frame(city, d["origin"][idx]), alive.cpu().numpy()


def closed_loop(model, d, n, vocab, device, batch=16):
    """The paper's figure 3 as a number: the same scene in the ego frame and turned by 90 degrees and moved by 100 m."""
    out = {}
    truth_err, cv_err = [], []
    for t, m in SETTINGS:
        gap, going = [], []
        for j in range(0, n, batch):
            idx = np.arange(j, min(n, j + batch))
            ego = d["origin"][idx]
            c, s = np.cos(ego[:, 2]), np.sin(ego[:, 2])
            moved = ego + np.stack([-100 * c, -100 * s, np.full(len(idx), -np.pi / 2)], -1)
            num = Numerics(TYPES[t], **MODES[m])
            a, live = rollout(model, d, idx, ego, num, vocab, device)
            b, _ = rollout(model, d, idx, moved, num, vocab, device)
            g = np.hypot(*(a - b)[..., :2].transpose(3, 0, 1, 2))
            gap.append(g[:, :, 11:][live].max(-1))
            going.append((np.hypot(*d["vel"][idx][:, :, 10].transpose(2, 0, 1)) > MOVING)[live])
            if (t, m) == ("fp32", "plain"):
                real = to_frame(d["pose"][idx], ego); ok = live[..., None] & d["valid"][idx][:, :, 11:]
                truth_err.append(np.hypot(*(a - real)[:, :, 11:, :2].transpose(3, 0, 1, 2))[ok])
                v = to_frame(d["pose"][idx], ego)[:, :, 10, 2]
                fe = features(d["pose"][idx], d["vel"][idx], d["size"][idx])[:, :, 10, 1:3] * 10
                vx, vy = fe[..., 0] * np.cos(v) - fe[..., 1] * np.sin(v), fe[..., 0] * np.sin(v) + fe[..., 1] * np.cos(v)
                k = np.arange(1, 12) * 0.5
                cv = real[:, :, 10:11, :2] + np.stack([vx[..., None] * k, vy[..., None] * k], -1)
                cv_err.append(np.hypot(*(cv - real[:, :, 11:, :2]).transpose(3, 0, 1, 2))[ok])
        g, go = np.concatenate(gap), np.concatenate(going)
        row = lambda g: dict(agents=len(g), median=float(np.median(g)), p90=float(np.percentile(g, 90)),
                             over_1m=float((g > 1).mean()), over_5m=float((g > 5).mean()))
        out[f"{t}|{m}"] = dict(all=row(g), moving=row(g[go]))
    out["ade_greedy"], out["ade_constant_velocity"] = float(np.concatenate(truth_err).mean()), float(np.concatenate(cv_err).mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run"); ap.add_argument("--data", default="data/test.npz"); ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--rollouts", type=int, default=64); ap.add_argument("--device", default="mps"); ap.add_argument("--out")
    ap.add_argument("--shifts", default="0,50,100,200,400,1000,city")
    a = ap.parse_args()
    t0 = time.time()
    model, vocab, ck = load(a.run, a.device)
    d = prepare(a.data, vocab)
    shifts = [s if s == "city" else int(s) for s in a.shifts.split(",")]
    r = dict(run=a.run, step=ck["step"], trained=ck.get("attention"), scenes=a.n, torch=torch.__version__,
             device=a.device, open=open_loop(model, d, a.n, a.device, shifts) if a.n else {})
    if a.rollouts:
        r["closed"] = closed_loop(model, d, a.rollouts, vocab, a.device)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(r, indent=1))
    for k, v in r["open"].items():
        print(f"{k:26s} flip {v['all']['flip']:.3f}  tv {v['all']['tv']:.3f}  nll {v['all']['nll'] or float('nan'):.3f}  by distance",
              " ".join(f"{b['flip']:.2f}" if b else "-" for b in v["bands"]))
    print(json.dumps(r.get("closed"), indent=0)); print(round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
