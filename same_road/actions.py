"""Discrete actions: 512 relative motions per class over half a second, picked with k-disks."""
import numpy as np

HALF = {0: (2.3, 0.95), 1: (0.95, 0.38), 2: (0.35, 0.35)}


def relative(a, b):
    """Motion from pose a to pose b in the frame of a."""
    d, c, s = b[..., :2] - a[..., :2], np.cos(a[..., 2]), np.sin(a[..., 2])
    h = (b[..., 2] - a[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return np.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c, h], -1)


def corners(m, half):
    """The four corners of a box moved by m, so that one distance covers place and heading."""
    c, s = np.cos(m[..., 2]), np.sin(m[..., 2])
    out = []
    for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        x, y = i * half[0], j * half[1]
        out += [m[..., 0] + x * c - y * s, m[..., 1] + x * s + y * c]
    return np.stack(out, -1).astype(np.float32) / 2      # so that the L2 norm is the RMS corner distance


def transitions(d):
    ok = d["valid"][:, :, :-1] & d["valid"][:, :, 1:]
    return relative(d["pose"][:, :, :-1], d["pose"][:, :, 1:]), ok


def build(d, n=512, seed=0):
    rng, m, ok = np.random.default_rng(seed), *transitions(d)
    out = []
    for c, half in HALF.items():
        pool = m[ok & (d["cls"][:, :, None] == c)]
        pool = pool[rng.permutation(len(pool))[:200_000]]
        pool = pool[(np.abs(pool[:, 0]) < 25) & (np.abs(pool[:, 1]) < 5)]
        # shrink the disk until it yields at least n motions
        for eps in np.geomspace(0.5, 0.005, 25):
            left, picks = pool, []
            while len(left) and len(picks) < n:
                p = left[rng.integers(len(left))]
                picks.append(p)
                left = left[np.linalg.norm(corners(left, half) - corners(p, half), axis=-1) > eps]
            if len(picks) >= n:
                break
        while len(picks) < n:
            picks.append(pool[rng.integers(len(pool))])
        out.append(np.stack(picks))
    return np.stack(out)


def encode(d, vocab, block=400_000):
    m, ok = transitions(d)
    out = np.full(ok.shape, -1, np.int16)
    for c, half in HALF.items():
        sel = ok & (d["cls"][:, :, None] == c)
        x, v = corners(m[sel], half), corners(vocab[c], half)
        near = [((x[i:i + block, None] - v[None]) ** 2).sum(-1).argmin(1) if len(x) < 4096 else
                (-2 * x[i:i + block] @ v.T + (v ** 2).sum(-1)).argmin(1) for i in range(0, len(x), block)]
        out[sel] = np.concatenate(near) if near else []
    return out
