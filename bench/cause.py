"""Which part of attention does the damage? Round one part to bf16 and keep the rest in fp32.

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

    def attention(q, k, v, attn_mask=None):
        a, b = distance, ~distance
        all_, d, o = part == "everything", part == "distance terms", part == "other query and key terms"
        near = (r(q[..., a]) @ r(k[..., a]).mT) if all_ or d else q[..., a] @ k[..., a].mT
        rest = (r(q[..., b]) @ r(k[..., b]).mT) if all_ or o else q[..., b] @ k[..., b].mT
        w = ((near + rest) * q.shape[-1] ** -0.5).masked_fill(~attn_mask, -torch.inf).softmax(-1)
        return w @ (r(v) if all_ or part == "values" else v)
    return attention


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run"); ap.add_argument("--data", default="data/dev.npz"); ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--shift", type=int, default=200); ap.add_argument("--device", default="cpu"); ap.add_argument("--out")
    a = ap.parse_args()
    model, vocab, _ = load(a.run, a.device)
    d, c = prepare(a.data, vocab), model.c
    per_head = c.mv // c.heads
    distance = torch.tensor(([False] * 4 + [True] * 4) * per_head + [False] * (c.s // c.heads))
    real, out = M.F.scaled_dot_product_attention, {}
    for part in PARTS:
        same = total = 0
        for j in range(0, a.n, 16):
            idx = np.arange(j, min(a.n, j + 16))
            M.F.scaled_dot_product_attention = real
            ref, y = logits(model, d, idx, None, Numerics(), a.device)
            M.F.scaled_dot_product_attention = patched(part, distance)
            l, _ = logits(model, d, idx, frames(d, idx, a.shift, 0), Numerics(), a.device)
            fast = torch.from_numpy(np.hypot(*d["vel"][idx][:, :, :-1].transpose(3, 0, 1, 2)) > MOVING).to(a.device)
            ok = (y >= 0) & fast
            same += (l[ok].argmax(-1) == ref[ok].argmax(-1)).sum().item(); total += ok.sum().item()
        M.F.scaled_dot_product_attention = real
        out[part] = 1 - same / total
        print(f"rounded: {part:28s} changed {out[part]:.3f}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(n=a.n, shift=a.shift, moving_states=total, changed=out), indent=1))


if __name__ == "__main__":
    main()
