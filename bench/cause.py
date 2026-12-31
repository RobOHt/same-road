"""Which part does the damage? Put one part in bf16 and keep the rest in fp32.

First by number (distance terms, values, the rest), then by attention (map, agents, past), and last the
whole model under torch.autocast instead of the attention kernel alone.

python bench/cause.py runs/fp32 --data data/test.npz --n 64
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from same_road import model as M
from same_road.batch import prepare
from same_road.evaluate import MOVING, frames, load, logits
from same_road.model import Numerics

PARTS = ["nothing", "distance terms", "other query and key terms", "values", "everything"]


def patched(part, distance):
    r = lambda t: t.bfloat16().float()

    def attention(q, k, v, attn_mask=None, scale=None):
        a, b = distance, ~distance
        all_, d, o = part == "everything", part == "distance terms", part == "other query and key terms"
        near = (r(q[..., a]) @ r(k[..., a]).mT) if all_ or d else q[..., a] @ k[..., a].mT
        rest = (r(q[..., b]) @ r(k[..., b]).mT) if all_ or o else q[..., b] @ k[..., b].mT
        w = ((near + rest) * scale).masked_fill(~attn_mask, -torch.inf).softmax(-1)
        return w @ (r(v) if all_ or part == "values" else v)
    return attention


def changed(model, d, n, shift, device, num, part=None, distance=None, autocast=False):
    """Share of moving road users' predictions that differ from fp32 in the ego frame."""
    real, diff, total = M.F.scaled_dot_product_attention, 0, 0
    for j in range(0, n, 16):
        idx = np.arange(j, min(n, j + 16))
        ref, y = logits(model, d, idx, None, Numerics(), device)
        if part:
            M.F.scaled_dot_product_attention = patched(part, distance)
        try:
            with torch.autocast(device, torch.bfloat16, enabled=autocast):
                l, _ = logits(model, d, idx, frames(d, idx, shift, 0), num, device)
        finally:
            M.F.scaled_dot_product_attention = real
        ok = (y >= 0) & torch.from_numpy(np.hypot(*d["vel"][idx][:, :, :-1].transpose(3, 0, 1, 2)) > MOVING).to(device)
        diff += (l[ok].argmax(-1) != ref[ok].argmax(-1)).sum().item(); total += ok.sum().item()
    return diff / total, total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run"); ap.add_argument("--data", default="data/dev.npz"); ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--out")
    a = ap.parse_args()
    model, vocab, _ = load(a.run, a.device)
    d, c = prepare(a.data, vocab), model.c
    distance = torch.tensor(([False] * 4 + [True] * 4) * (c.mv // c.heads) + [False] * (c.s // c.heads))
    half, out = torch.bfloat16, dict(n=a.n, parts={}, kinds={}, autocast={})
    go = lambda *r, **k: changed(model, d, a.n, *r, **k)
    for part in PARTS:
        out["parts"][part], out["moving_states"] = go(200, a.device, Numerics(), part=part, distance=distance)
    for kind in ("map", "agents", "past"):
        out["kinds"][kind] = {str(s): go(s, a.device, Numerics(half, where=(kind,)))[0] for s in (0, 200)}
    for name, num in (("plain", Numerics(half)), ("recentred", Numerics(half, recentre=True)),
                      ("mixed", Numerics(half, recentre=True, where=("map",)))):
        out["autocast"][name] = {str(s): go(s, a.device, num, autocast=True)[0] for s in (0, 200)}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
