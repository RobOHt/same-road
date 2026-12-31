"""Turn stored scenes into model inputs in a chosen coordinate frame."""
import numpy as np
import torch

from .actions import encode

NONE = 512


def prepare(path, vocab=None):
    f = np.load(path)
    d = {k: f[k] for k in f.files}
    if vocab is not None:
        d["action"] = encode(d, vocab)
    return d


def to_frame(p, frame):
    """Express city poses p (N, ..., 3) in frame (N, 3), still in float64."""
    f = frame.reshape(len(frame), *[1] * (p.ndim - 2), 3)
    d, c, s = p[..., :2] - f[..., :2], np.cos(f[..., 2]), np.sin(f[..., 2])
    h = (p[..., 2] - f[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return np.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c, h], -1)


def features(pose, vel, size):
    c, s = np.cos(pose[..., 2]), np.sin(pose[..., 2])
    lon, lat = vel[..., 0] * c + vel[..., 1] * s, -vel[..., 0] * s + vel[..., 1] * c
    size = np.broadcast_to(size[:, :, None], (*pose.shape[:3], 2))
    return np.concatenate([np.stack([np.hypot(lon, lat), lon, lat], -1) / 10, size / 5], -1)


def make(d, idx, device="cpu", frame=None, dtype=torch.float32):
    """Frame defaults to the ego's first pose, as in the paper. Pass (N, 3) city poses for any other."""
    idx = np.asarray(idx)
    frame = d["origin"][idx] if frame is None else frame
    valid = d["valid"][idx]
    pose = np.where(valid[..., None], to_frame(d["pose"][idx], frame), 0)
    mpose = np.where(d["mvalid"][idx][..., None], to_frame(d["mpose"][idx], frame), 0)
    act = d["action"][idx].astype(np.int64)
    prev = np.concatenate([np.full_like(act[:, :, :1], -1), act], -1)
    t = lambda x, ty=dtype: torch.from_numpy(np.ascontiguousarray(x)).to(ty).to(device)
    x = dict(pose=t(pose), feats=t(features(d["pose"][idx], d["vel"][idx], d["size"][idx])), cls=t(d["cls"][idx], torch.long),
             prev=t(np.where(prev < 0, NONE, prev), torch.long), valid=t(valid, torch.bool),
             mpose=t(mpose), mfeats=t(d["mfeats"][idx]), mvalid=t(d["mvalid"][idx], torch.bool))
    return x, t(act, torch.long)
