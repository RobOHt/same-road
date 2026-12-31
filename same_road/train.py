"""Train the small model on next-action prediction."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import actions
from .batch import make, prepare
from .model import Config, DriveModel, Numerics


def loss_of(model, x, y, **kw):
    logit = model(**x, **kw)[:, :, :-1]
    ok = y >= 0
    return F.cross_entropy(logit[ok], y[ok])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/train.npz"); ap.add_argument("--dev", default="data/dev.npz")
    ap.add_argument("--out", default="runs/main"); ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--blocks", type=int, default=4); ap.add_argument("--device", default="mps")
    ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attention", choices=["fp32", "bf16", "mixed"], default="fp32",
                    help="mixed: bf16 and recentred in the map attention, fp32 in the two small ones")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    d = prepare(a.data)
    vp = out / "vocab.npy"
    vocab = np.load(vp) if vp.exists() else actions.build({k: d[k][:8000] for k in ("pose", "valid", "cls")})
    np.save(vp, vocab)
    d["action"], dev = actions.encode(d, vocab), prepare(a.dev, vocab)
    c = Config(blocks=a.blocks, scale=a.scale)
    model = DriveModel(c).to(a.device)
    num = {"fp32": Numerics(), "bf16": Numerics(torch.bfloat16),
           "mixed": Numerics(torch.bfloat16, recentre=True, where=("map",))}[a.attention]
    print(f"{len(d['cls'])} scenes, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    decay = [p for p in model.parameters() if p.ndim > 1]; rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0}], lr=a.lr)
    warm = min(1000, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, i / a.steps))))
    t0, seen, log = time.time(), [], open(out / "log.jsonl", "a")
    for i in range(a.steps):
        x, y = make(d, rng.integers(len(d["cls"]), size=a.batch), a.device)
        l = loss_of(model, x, y, num=num)
        opt.zero_grad(set_to_none=True); l.backward()
        g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        seen.append(l.detach())
        every = max(1, min(500, a.steps // 4))
        if (i + 1) % every == 0:
            model.eval()
            with torch.no_grad():
                dl = np.mean([loss_of(model, *make(dev, np.arange(j, j + 16), a.device), num=num).item() for j in range(0, min(256, len(dev["cls"]) - 15), 16)])
            model.train()
            r = dict(step=i + 1, train=torch.stack(seen).mean().item(), dev=float(dl), grad=float(g), s=round(time.time() - t0))
            seen = []
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
            torch.save({"model": model.state_dict(), "config": c.__dict__, "attention": a.attention, "step": i + 1}, out / "model.pt")


if __name__ == "__main__":
    main()
