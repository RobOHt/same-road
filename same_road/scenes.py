"""Write chosen scenes, the action list and a check file for the web page."""
import argparse
import json
from pathlib import Path

import numpy as np

from .batch import make, prepare
from .evaluate import load, rollout
from .model import Numerics


def scene(d, i, title=""):
    keep, m = d["valid"][i].any(1), d["mvalid"][i]
    r = lambda x, n=3: np.round(x.astype(float), n).tolist()
    return dict(name=str(d["name"][i]), title=title, origin=[float(v) for v in d["origin"][i]], cls=d["cls"][i][keep].tolist(), size=r(d["size"][i][keep], 1),
                pose=[[r(p, 4) if ok else None for p, ok in zip(ps, oks)] for ps, oks in zip(d["pose"][i][keep], d["valid"][i][keep])],
                vel=r(d["vel"][i][keep]), map=r(np.concatenate([d["mpose"][i], d["mfeats"][i]], -1)[m], 4))


def rule(d, start=512, count=4, moving=8):
    """The first scenes after the scored ones with enough moving road users, so that nobody picks them by result."""
    out = []
    for i in range(start, len(d["cls"])):
        now = d["valid"][i][:, 10]
        go = int((now & (np.hypot(*d["vel"][i][:, 10].T) > 1)).sum())
        if go >= moving:
            out.append((i, f"{go} moving, {int(now.sum()) - go} still"))
        if len(out) == count:
            return out
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run"); ap.add_argument("--data", default="data/test.npz"); ap.add_argument("--pick", default="", help="index:title|index:title, or empty for the rule")
    ap.add_argument("--out", default="web/public"); ap.add_argument("--fixture", default="")
    a = ap.parse_args()
    model, vocab, _ = load(a.run, "cpu")
    d = prepare(a.data, vocab)
    picks = [p.split(":", 1) for p in a.pick.split("|")] if a.pick else rule(d)
    print("scenes", picks)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sc = [scene(d, int(i), t) for i, t in picks]
    (out / "scenes.json").write_text(json.dumps(sc, separators=(",", ":")))
    (out / "vocab.json").write_text(json.dumps(np.round(vocab, 5).tolist(), separators=(",", ":")))
    if a.fixture:
        i = int(picks[0][0]); f = d["origin"][[i]] + np.array([[120.0, -90.0, 0.8]])
        x, _ = make(d, [i], frame=f)
        p, live = rollout(model, d, np.array([i]), f, Numerics(), vocab, "cpu")
        keep = d["valid"][i].any(1)
        Path(a.fixture).write_text(json.dumps(dict(frame=f[0].tolist(), pose=x["pose"][0][keep].flatten().tolist(), feats=x["feats"][0][keep].flatten().tolist(),
            prev=x["prev"][0][keep].flatten().tolist(), mpose=x["mpose"][0][d["mvalid"][i]].flatten().tolist(),
            ego=d["origin"][i].tolist(), rollout=p[0][keep][:, 10:].tolist(), live=live[0][keep].tolist())))


if __name__ == "__main__":
    main()
