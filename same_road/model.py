"""An independent, small implementation of DriveGATr (Xu et al., CVPR 2026, arXiv 2604.01466).

Not the authors' code. What differs from the paper is listed in the README.
"""
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn

from . import algebra as ga


@dataclass
class Numerics:
    """How attention is computed. It never changes the weights or the exact-arithmetic result."""
    dtype: torch.dtype = torch.float32   # type of queries, keys and values inside the attention kernel
    recentre: bool = False               # move each attention call to a centre of its own, and balance r^2
    split: bool = False                  # carry distance terms and values as a coarse and a fine half (twice the width)
    where: tuple = ("map", "agents", "past")  # which attentions use dtype; the others stay in fp32
    fake: str = ""                       # "bf16" or "fp16": round by hand instead (for the browser export)


@dataclass
class Config:
    mv: int = 16
    s: int = 128
    heads: int = 8
    blocks: int = 4
    vocab: int = 512
    classes: int = 3
    agent_feats: int = 5
    map_feats: int = 8
    eps: float = 1e-3
    scale: float = 1.0    # metres per unit inside the algebra


class EquiLinear(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.w = nn.Parameter(torch.randn(cout, cin, 10) / (cin ** 0.5) * 0.6)
        self.bias = nn.Parameter(torch.zeros(cout))
        self.register_buffer("basis", ga.linear_basis(), persistent=False)
        self.cin, self.cout = cin, cout

    def forward(self, x):
        m = torch.einsum("oib,bkj->okij", self.w, self.basis).reshape(self.cout * 8, self.cin * 8)
        y = F.linear(x.flatten(-2), m).unflatten(-1, (self.cout, 8))
        return y + F.pad(self.bias[:, None], (0, 7))


class EquiNorm(nn.Module):
    def forward(self, x, eps=1e-6):
        return x / torch.sqrt(ga.inner(x, x).mean(-1, keepdim=True) + eps)[..., None]


BALANCE = 64.0  # a power of two, so that moving it from one factor to the other is exact


def distance_features(q, k, eps, balance=1.0):
    """phi(q) and psi(k) of eq. 16 and 17, whose product is minus the squared distance.

    r^2 * 1 can also be written (r^2 / 64) * 64. The product is the same number, but fp16 ends at
    65504, which r^2 reaches at 256 m and r^2 / 64 at 2 km.
    """
    q01, q20, q12 = q[..., 4], q[..., 5], q[..., 6]
    k01, k20, k12 = k[..., 4], k[..., 5], k[..., 6]
    nq, nk = q12 / (q12 * q12 + eps), k12 / (k12 * k12 + eps)
    phi = torch.stack([q12 * q12, q01 * q01 + q20 * q20, q01 * q12, q20 * q12], -1) * nq[..., None]
    phi = phi * phi.new_tensor([balance, 1 / balance, 1, 1])
    psi = torch.stack([-k01 * k01 - k20 * k20, -k12 * k12, 2 * k01 * k12, 2 * k20 * k12], -1) * nk[..., None]
    psi = psi * psi.new_tensor([1 / balance, balance, 1, 1])
    return phi, psi


def fake_round(x, kind):
    """Round float32 values to the nearest bf16 or fp16 value and return them as float32.

    ONNX Runtime Web has no bf16, so that one is done with float32 arithmetic (Veltkamp splitting).
    """
    if kind == "fp16":
        return x.half().float()
    c = x * 65537.0
    return c - (c - x)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c, self.h = c, c.heads
        self.nq, self.nk = EquiNorm(), EquiNorm()
        self.snq, self.snk = nn.LayerNorm(c.s), nn.LayerNorm(c.s)
        self.q, self.k, self.v, self.o = (EquiLinear(c.mv, c.mv) for _ in range(4))
        self.sq, self.sk, self.sv, self.so = (nn.Linear(c.s, c.s) for _ in range(4))
        nn.init.zeros_(self.o.w); nn.init.zeros_(self.so.weight); nn.init.zeros_(self.so.bias)

    def forward(self, qm, qs, km, ks, mask, centre, num: Numerics, qok=None, kok=None):
        """qm (B, Q, C, 8), km (B, K, C, 8), mask (B, Q or 1, K) True where allowed, centre (B, 2).

        qok and kok mark real tokens. Padding is masked out anyway, but its made-up position must not
        overflow a small number type, so it is set to zero.
        """
        qn, kn, qsn, ksn = self.nq(qm), self.nk(km), self.snq(qs), self.snk(ks)
        q, k, v = self.q(qn), self.k(kn), self.v(kn)
        if num.recentre:
            t = centre[:, None, None]
            q, k, v = (ga.translate(m, -t) for m in (q, k, v))
        if qok is not None:
            q = q * qok[..., None, None]
        if kok is not None:
            k, v = k * kok[..., None, None], v * kok[..., None, None]
        phi, psi = distance_features(q, k, self.c.eps, BALANCE if num.recentre else 1.0)
        heads = lambda mv, s: torch.cat([mv.unflatten(-2, (self.h, -1)).flatten(-2),
                                         s.unflatten(-1, (self.h, -1))], -1).transpose(1, 2)
        V = heads(v, self.sv(ksn))
        scale = V.shape[-1] ** -0.5
        if num.split:
            low = (lambda t: fake_round(t, num.fake)) if num.fake else (lambda t: t.to(num.dtype).to(t.dtype))
            # a b = (a1 + a2)(b1 + b2), with a1 the rounded value and a2 what rounding lost. a2 b2 is too small to matter.
            a, b, v1 = low(phi), low(psi), low(V)
            phi, psi = torch.cat([a, a, phi - a], -1), torch.cat([b, psi - b, b], -1)
            V = torch.cat([v1, V - v1], -1)
        Q = heads(torch.cat([q[..., ga.INNER], phi], -1), self.sq(qsn))
        K = heads(torch.cat([k[..., ga.INNER], psi], -1), self.sk(ksn))
        if num.split:      # fused kernels want one width for all three
            Q, K = (F.pad(t, (0, V.shape[-1] - t.shape[-1])) for t in (Q, K))
        m = mask[:, None]
        if num.fake:
            Q, K, V = (fake_round(t, num.fake) for t in (Q, K, V))
            logit = fake_round(Q @ K.transpose(-1, -2) * scale, num.fake)
            w = torch.softmax(logit.masked_fill(~m, -1e9), -1)
            out = fake_round(w @ V, num.fake)
        else:
            Q, K, V = (t.to(num.dtype) for t in (Q, K, V))
            out = F.scaled_dot_product_attention(Q, K, V, attn_mask=m, scale=scale).to(qm.dtype)
        if num.split:
            out = sum(out.chunk(2, -1))
        out = out.transpose(1, 2)
        n = 8 * self.c.mv // self.h
        om, os = out[..., :n].reshape(*qm.shape), out[..., n:].reshape(*qs.shape)
        if num.recentre:
            om = ga.translate(om, t)
        return qm + self.o(om), qs + self.so(os)


class EquiMLP(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n, self.sn = EquiNorm(), nn.LayerNorm(c.s)
        self.up, self.mid, self.down = EquiLinear(c.mv, 4 * c.mv), EquiLinear(2 * c.mv, 2 * c.mv), EquiLinear(2 * c.mv, c.mv)
        self.s = nn.Sequential(nn.Linear(c.s, 2 * c.s), nn.ReLU(), nn.Linear(2 * c.s, c.s))
        nn.init.zeros_(self.down.w); nn.init.zeros_(self.s[2].weight)

    def forward(self, m, s):
        w, x, y, z = self.up(self.n(m)).chunk(4, -2)
        h = self.mid(torch.cat([ga.geometric_product(w, x), ga.join(y, z)], -2))
        h = torch.relu(h[..., :1]) * h
        return m + self.down(h), s + self.s(self.sn(s))


class Adapter(nn.Module):
    """Equation 19: read the multivectors in each agent's own frame and add them to the scalars."""

    def __init__(self, c: Config):
        super().__init__()
        self.n = EquiNorm()
        self.f = nn.Sequential(nn.Linear(8 * c.mv, c.s), nn.ReLU(), nn.Linear(c.s, c.s))
        nn.init.zeros_(self.f[2].weight)

    def forward(self, m, s, pose):
        local = ga.rotate(ga.translate(self.n(m), -pose[..., None, :2]), -pose[..., None, 2])
        return s + self.f(torch.asinh(local).flatten(-2))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.to_map, self.to_agents, self.to_past = Attention(c), Attention(c), Attention(c)
        self.mlp, self.adapter = EquiMLP(c), Adapter(c)

    def forward(self, m, s, mm, ms, pose, valid, mvalid, causal, num):
        B, A, T = valid.shape
        c_s, c_t, c_a = centres(pose[..., :2], valid)
        at = lambda kind: num if kind in num.where else replace(num, dtype=torch.float32, fake="", split=False)

        flat = lambda x: x.transpose(1, 2).reshape(B, T * A, *x.shape[3:])
        back = lambda x: x.reshape(B, T, A, *x.shape[2:]).transpose(1, 2)
        # map attention: every agent state in the scene looks at the same map tokens
        fm, fs = self.to_map(flat(m), flat(s), mm, ms, mvalid[:, None], c_s, at("map"), flat(valid), mvalid)
        m, s = back(fm), back(fs)
        # agents of one time step
        per_t = lambda x: x.transpose(1, 2).reshape(B * T, A, *x.shape[3:])
        qm, qs = per_t(m), per_t(s)
        qm, qs = self.to_agents(qm, qs, qm, qs, _safe(per_t(valid)[:, None]), c_t.reshape(-1, 2), at("agents"),
                                per_t(valid), per_t(valid))
        m, s = back(qm.reshape(B, T * A, *qm.shape[2:])), back(qs.reshape(B, T * A, -1))
        # one agent over time
        qm, qs = m.reshape(B * A, T, *m.shape[3:]), s.reshape(B * A, T, -1)
        qm, qs = self.to_past(qm, qs, qm, qs, _safe(valid.reshape(B * A, 1, T) & causal), c_a.reshape(-1, 2), at("past"),
                              valid.reshape(B * A, T), valid.reshape(B * A, T))
        m, s = self.mlp(qm.reshape(m.shape), qs.reshape(s.shape))
        return m, self.adapter(m, s, pose)


def centres(xy, valid):
    """One centre per attention call, made only from what every query in the call may already know.

    xy (B, A, T, 2). Returns (B, 2) for the map, (B, T, 2) for the agents of a time step and (B, A, 2) for one
    agent over time. The last one is where the agent was first seen, so it never changes and keys can be cached.
    """
    w = valid.to(xy.dtype)
    mean = lambda w, dim: (xy * w[..., None]).sum(dim) / w.sum(dim).clamp(min=1)[..., None]
    first = valid & (valid.cumsum(2) == 1)
    start = valid & (torch.arange(valid.shape[2], device=valid.device) == valid.any(1).int().argmax(1)[:, None, None])
    return mean(start.to(xy.dtype), (1, 2)), mean(w, 1), mean(first.to(xy.dtype), 2)


def _safe(mask):
    """Rows with nothing to attend to would give NaN. Let them see everything; the loss ignores them."""
    return mask | ~mask.any(-1, keepdim=True)


class DriveModel(nn.Module):
    def __init__(self, c: Config = Config()):
        super().__init__()
        self.c = c
        mlp = lambda n: nn.Sequential(nn.Linear(n, c.s), nn.ReLU(), nn.Linear(c.s, c.s))
        self.agent, self.map = mlp(c.agent_feats), mlp(c.map_feats)
        self.cls, self.prev = nn.Embedding(c.classes, c.s), nn.Embedding(c.vocab + 1, c.s)
        self.am, self.mm = EquiLinear(2, c.mv), EquiLinear(2, c.mv)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.blocks))
        self.head = nn.Sequential(nn.LayerNorm(c.s), nn.Linear(c.s, c.s), nn.ReLU(), nn.Linear(c.s, c.classes * c.vocab))

    def encode(self, pose):
        x, y, th = pose.unbind(-1)
        return torch.stack([ga.point(x, y), ga.line_through(x, y, th)], -2)

    def forward(self, pose, feats, cls, prev, valid, mpose, mfeats, mvalid, num: Numerics = Numerics()):
        """pose (B, A, T, 3) and mpose (B, M, 3) are in metres and radians, in any one frame."""
        unit = pose.new_tensor([1 / self.c.scale, 1 / self.c.scale, 1.0])
        pose, mpose = pose * unit, mpose * unit
        T = pose.shape[2]
        s = self.agent(feats) + self.cls(cls)[:, :, None] + self.prev(prev)
        m, mm, ms = self.am(self.encode(pose)), self.mm(self.encode(mpose)), self.map(mfeats)
        causal = torch.ones(T, T, dtype=torch.bool, device=pose.device).tril()[None]
        for b in self.blocks:
            m, s = b(m, s, mm, ms, pose, valid, mvalid, causal, num)
        out = self.head(s).unflatten(-1, (self.c.classes, self.c.vocab))
        return out.gather(-2, cls[:, :, None, None, None].expand(*out.shape[:3], 1, self.c.vocab)).squeeze(-2)
