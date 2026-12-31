"""Argoverse 2 motion forecasting scenes as small arrays at 2 Hz.

Reads the official tar files as a stream, also when only their first part was downloaded.
Poses stay in the city frame (float64) so that the choice of origin is made later, on purpose.
"""
import argparse
import io
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

STEP = 5             # 10 Hz to 2 Hz
T = 22               # 11 s
AGENTS, MAPS = 32, 256
CLASS = {"vehicle": 0, "bus": 0, "motorcyclist": 1, "cyclist": 1, "pedestrian": 2}
SIZE = {"vehicle": (4.6, 1.9), "bus": (11.0, 2.7), "motorcyclist": (2.1, 0.8), "cyclist": (1.8, 0.7), "pedestrian": (0.7, 0.7)}
LANE = {"VEHICLE": 0, "BUS": 1, "BIKE": 2}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def parse_agents(raw):
    import pyarrow.parquet as pq
    t = pq.read_table(io.BytesIO(raw), columns=["track_id", "object_type", "timestep", "position_x", "position_y",
                                                "heading", "velocity_x", "velocity_y"]).to_pydict()
    tid, step = np.array(t["track_id"]), np.array(t["timestep"])
    keep = step % STEP == 0
    ids = [i for i in dict.fromkeys(tid[keep])]
    kind = dict(zip(t["track_id"], t["object_type"]))
    ids = [i for i in ids if kind[i] in CLASS]
    row = {i: n for n, i in enumerate(ids)}
    pose, vel, ok = np.zeros((len(ids), T, 3)), np.zeros((len(ids), T, 2)), np.zeros((len(ids), T), bool)
    x, y, h, vx, vy = (np.array(t[k]) for k in ("position_x", "position_y", "heading", "velocity_x", "velocity_y"))
    for j in np.flatnonzero(keep):
        n = row.get(tid[j])
        if n is not None and step[j] // STEP < T:
            k = step[j] // STEP
            pose[n, k], vel[n, k], ok[n, k] = (x[j], y[j], h[j]), (vx[j], vy[j]), True
    return ids, [kind[i] for i in ids], pose, vel, ok


def parse_map(raw, piece=10.0):
    """Lane centre lines cut into pieces of about 10 m, and pedestrian crossings."""
    m, out = json.loads(raw), []
    for lane in m["lane_segments"].values():
        pts = lane.get("centerline")
        if pts is None:      # AV2 motion maps have it; keep a fallback for the sensor maps
            continue
        p = np.array([[q["x"], q["y"]] for q in pts])
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        if d[-1] < 0.5:
            continue
        cuts = np.linspace(0, d[-1], max(1, round(d[-1] / piece)) + 1)
        at = lambda s: np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], -1)
        a, b, mid = at(cuts[:-1]), at(cuts[1:]), at((cuts[:-1] + cuts[1:]) / 2)
        h, h0, h1 = (np.arctan2(*(v - u).T[::-1]) for u, v in ((a, b), (a, mid), (mid, b)))
        kind = np.eye(3)[LANE.get(lane["lane_type"], 0)]
        for i in range(len(a)):
            out.append([*mid[i], h[i], np.hypot(*(b[i] - a[i])) / 10, wrap(h1[i] - h0[i]), *kind,
                        float(lane["is_intersection"]), 0.0, float(len(lane["successors"]) > 1)])
    for c in m.get("pedestrian_crossings", {}).values():
        e = [np.array([[q["x"], q["y"]] for q in c[k]]).mean(0) for k in ("edge1", "edge2")]
        l = [np.array([[q["x"], q["y"]] for q in c[k]]) for k in ("edge1", "edge2")]
        v = l[0][-1] - l[0][0]
        out.append([*np.mean(e, 0), np.arctan2(v[1], v[0]), np.hypot(*v) / 10, 0, 0, 0, 0, 0, 1.0, 0])
    return np.array(out, dtype=np.float64).reshape(-1, 11)


def convert(job):
    name, praw, mraw = job
    try:
        ids, kinds, pose, vel, ok = parse_agents(praw)
        av = ids.index("AV")
        origin = pose[av, 0].copy()
        d = np.where(ok, np.hypot(*(pose[..., :2] - origin[:2]).transpose(2, 0, 1)), np.inf).min(1)
        d[ok.sum(1) < 3] = np.inf
        d[av] = -1
        pick = [i for i in np.argsort(d, kind="stable")[:AGENTS] if np.isfinite(d[i])]
        n = len(pick)
        A = dict(pose=np.zeros((AGENTS, T, 3)), vel=np.zeros((AGENTS, T, 2), np.float32), valid=np.zeros((AGENTS, T), bool),
                 cls=np.zeros(AGENTS, np.int64), size=np.zeros((AGENTS, 2), np.float32))
        A["pose"][:n], A["vel"][:n], A["valid"][:n] = pose[pick], vel[pick], ok[pick]
        A["cls"][:n] = [CLASS[kinds[i]] for i in pick]
        A["size"][:n] = [SIZE[kinds[i]] for i in pick]
        lanes = parse_map(mraw)
        if not len(lanes):
            return None
        # distance to the ego's path, so that the map follows a fast car too
        path = pose[av][ok[av]][:, :2]
        near = np.argsort(np.hypot(*(lanes[:, None, :2] - path[None]).transpose(2, 0, 1)).min(1))[:MAPS]
        k = len(near)
        A["mpose"], A["mfeats"], A["mvalid"] = np.zeros((MAPS, 3)), np.zeros((MAPS, 8), np.float32), np.zeros(MAPS, bool)
        A["mpose"][:k], A["mfeats"][:k], A["mvalid"][:k] = lanes[near, :3], lanes[near, 3:], True
        A["origin"], A["name"] = origin, name
        return A
    except (KeyError, ValueError, OSError) as e:
        return f"{name}: {type(e).__name__} {e}"


def stream(path, limit):
    """Yield (scene id, parquet bytes, map bytes) and stop quietly where a partial download ends."""
    half, n = {}, 0
    try:
        with tarfile.open(path, "r|") as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith((".parquet", ".json")):
                    continue
                name, raw = Path(m.name).parent.name, tar.extractfile(m).read()
                if len(raw) < m.size:
                    return
                kind = m.name.endswith(".json")
                other = half.pop(name, None)
                if other is None:
                    half[name] = raw
                    continue
                yield (name, other, raw) if kind else (name, raw, other)
                n += 1
                if n >= limit:
                    return
    except (tarfile.ReadError, EOFError):
        return


def cut(path, n):
    """Split converted training scenes: the first n for training, the rest for development."""
    f = np.load(path)
    d = {k: f[k] for k in f.files}
    for name, part in (("train", slice(None, n)), ("dev", slice(n, None))):
        np.savez(Path(path).with_name(f"{name}.npz"), **{k: v[part] for k, v in d.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tar", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--cut", nargs=2, metavar=("FILE", "N"), help="split a converted file into train.npz and dev.npz"); ap.add_argument("--limit", type=int, default=10 ** 9)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cut:
        return cut(a.cut[0], int(a.cut[1]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows, bad = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        chunk = []
        def drain():
            for r in ex.map(convert, chunk, chunksize=16):
                (bad if isinstance(r, str) else rows if r else bad).append(r)
            chunk.clear()
        for job in stream(a.tar, a.limit):
            chunk.append(job)
            if len(chunk) >= 1024:
                drain()
        drain()
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez(a.out, **out)
    print(f"{len(rows)} scenes, {len(bad)} skipped", bad[:3])


if __name__ == "__main__":
    main()
