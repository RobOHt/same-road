import math
import torch
import pytest
from same_road import algebra as ga
from same_road.model import (Attention, Adapter, Config, DriveModel, EquiLinear, EquiMLP, EquiNorm, Numerics,
                             distance_features, fake_round)

torch.set_default_dtype(torch.float32)
R = lambda *s: torch.randn(*s, dtype=torch.float64)

# Table printed in the supplement of the paper, row times column.
PAPER = """1 e0 e1 e2 e01 e20 e12 e012
e0 0 e01 -e20 0 0 e012 0
e1 -e01 1 e12 -e0 e012 e2 e20
e2 e20 -e12 1 e012 e0 -e1 e01
e01 0 e0 e012 0 0 -e20 0
e20 0 e012 -e0 0 0 e01 0
e12 e012 -e2 e1 e20 -e01 -1 -e0
e012 0 e20 e01 0 0 -e0 0"""
NAMES = "1 e0 e1 e2 e01 e20 e12 e012".split()


def motion(m, th, t):
    return ga.translate(ga.rotate(m, th), t)


def test_product_table_matches_the_paper():
    for i, row in enumerate(PAPER.splitlines()):
        for j, cell in enumerate(row.split()):
            want = torch.zeros(8)
            if cell != "0":
                want[NAMES.index(cell.lstrip("-"))] = -1 if cell[0] == "-" else 1
            assert torch.equal(ga.GP[:, i, j], want), (NAMES[i], NAMES[j])


def test_motions_are_sandwich_products():
    a, b, th = 3.0, -4.0, 0.7
    x = R(20, 8)
    # Table 1: the translator is 1 - a/2 e01 + b/2 e20 and its inverse flips both signs
    u = torch.tensor([1, 0, 0, 0, -a / 2, b / 2, 0, 0], dtype=torch.float64)
    ui = torch.tensor([1, 0, 0, 0, a / 2, -b / 2, 0, 0], dtype=torch.float64)
    got = ga.geometric_product(ga.geometric_product(u.expand(20, 8), x), ui.expand(20, 8))
    assert torch.allclose(got, ga.translate(x, torch.tensor([a, b], dtype=torch.float64)))
    r = torch.tensor([math.cos(th / 2), 0, 0, 0, 0, 0, -math.sin(th / 2), 0], dtype=torch.float64)
    ri = r * torch.tensor([1, 1, 1, 1, 1, 1, -1, 1])
    got = ga.geometric_product(ga.geometric_product(r.expand(20, 8), x), ri.expand(20, 8))
    assert torch.allclose(got, ga.rotate(x, torch.tensor(th, dtype=torch.float64)))


def test_points_and_lines_move_like_points_and_lines():
    x, y, h = R(9), R(9), R(9)
    th, t = torch.tensor(1.1, dtype=torch.float64), torch.tensor([5.0, -2.0], dtype=torch.float64)
    nx, ny = x * th.cos() - y * th.sin() + 5, x * th.sin() + y * th.cos() - 2
    assert torch.allclose(motion(ga.point(x, y), th, t), ga.point(nx, ny))
    assert torch.allclose(motion(ga.line_through(x, y, h), th, t), ga.line_through(nx, ny, h + th))


def test_distance_features_give_minus_squared_distance():
    p, q = R(50, 2) * 30, R(50, 2) * 30
    phi, psi = distance_features(ga.point(*p.T), ga.point(*q.T), 0.0)
    assert torch.allclose((phi * psi).sum(-1), -((p - q) ** 2).sum(-1))


def test_balancing_is_exact_and_keeps_fp16_finite():
    p, q = torch.randn(500, 2) * 300, torch.randn(500, 2) * 300
    a = distance_features(ga.point(*p.T), ga.point(*q.T), 1e-3)
    b = distance_features(ga.point(*p.T), ga.point(*q.T), 1e-3, 64.0)
    assert torch.equal(a[0] * a[1], b[0] * b[1])
    assert a[0].half().isinf().any() and not b[0].half().isinf().any() and not b[1].half().isinf().any()


C = Config(blocks=2, vocab=32)


@pytest.mark.parametrize("name", ["linear", "norm", "mlp", "attention", "attention, recentred"])
def test_layers_are_equivariant(name):
    torch.manual_seed(1)
    th, t = torch.tensor(2.3, dtype=torch.float64), torch.tensor([31.0, -12.0], dtype=torch.float64)
    m, s, km, ks, centre = R(2, 7, 16, 8), R(2, 7, 128), R(2, 9, 16, 8), R(2, 9, 128), R(2, 2)
    mv = lambda x: motion(x, th, t)
    if name == "linear":
        f = EquiLinear(16, 16).double(); a, b = f(mv(m)), mv(f(m))
    elif name == "norm":
        f = EquiNorm(); a, b = f(mv(m)), mv(f(m))
    elif name == "mlp":
        f = EquiMLP(C).double(); torch.nn.init.normal_(f.down.w); a, b = f(mv(m), s)[0], mv(f(m, s)[0])
    else:
        f = Attention(C).double(); torch.nn.init.normal_(f.o.w); torch.nn.init.normal_(f.so.weight)
        num, mask = Numerics(torch.float64, "recentred" in name), torch.ones(2, 1, 9, dtype=torch.bool)
        rot = torch.stack([torch.stack([th.cos(), -th.sin()]), torch.stack([th.sin(), th.cos()])])
        a, sa = f(mv(m), s, mv(km), ks, mask, centre @ rot.T + t, num)
        o, so = f(m, s, km, ks, mask, centre, num)
        b = mv(o); assert torch.allclose(sa, so)
    assert torch.allclose(a, b, atol=1e-7)


def test_a_plain_linear_layer_fails_the_same_check():
    f, x, t = torch.nn.Linear(8, 8).double(), R(5, 8), torch.tensor([3.0, 1.0], dtype=torch.float64)
    assert not torch.allclose(f(ga.translate(x, t)), ga.translate(f(x), t), atol=1e-2)


def scene(A=5, T=6, M=11):
    torch.manual_seed(3)
    return dict(pose=R(2, A, T, 3) * torch.tensor([40, 40, 3.0]), feats=R(2, A, T, 5), cls=torch.randint(0, 3, (2, A)),
                prev=torch.randint(0, 33, (2, A, T)), valid=torch.rand(2, A, T) > 0.2, mpose=R(2, M, 3) * torch.tensor([60, 60, 3.0]),
                mfeats=R(2, M, 8), mvalid=torch.rand(2, M) > 0.1)


def trained_like():
    torch.manual_seed(0)
    f = DriveModel(C).double()
    for p in f.parameters():
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.05)
    return f


def move(s, th, t):
    def mv(p):
        x, y, h = p.unbind(-1)
        return torch.stack([x * math.cos(th) - y * math.sin(th) + t[0], x * math.sin(th) + y * math.cos(th) + t[1], h + th], -1)
    return {**s, "pose": mv(s["pose"]), "mpose": mv(s["mpose"])}


def test_splitting_is_far_closer_to_the_exact_answer():
    f, s = trained_like().float(), {k: v.float() if v.is_floating_point() else v for k, v in scene().items()}
    v, ref = s["valid"], None
    ref = f(**s)
    gap = lambda **k: (f(**s, num=Numerics(torch.bfloat16, **k)) - ref)[v].abs().mean()
    assert gap(recentre=True, split=True) < 0.5 * gap(recentre=True)
    fake = f(**s, num=Numerics(recentre=True, split=True, fake="bf16"))
    assert (fake - ref)[v].abs().mean() < 0.7 * gap(recentre=True)


@pytest.mark.parametrize("recentre", [False, True])
def test_whole_model_is_invariant_and_recentring_changes_nothing(recentre):
    f, s = trained_like(), scene()
    base = f(**s, num=Numerics(torch.float64))
    got = f(**move(s, 1.9, (300.0, -120.0)), num=Numerics(torch.float64, recentre))
    v = s["valid"]
    assert torch.allclose(got[v], base[v], atol=1e-6)


def test_padding_has_no_influence():
    f, s = trained_like(), scene()
    base = f(**s, num=Numerics(torch.float64))
    s2 = {k: v.clone() for k, v in s.items()}
    s2["pose"][~s["valid"]] = 1e4; s2["mpose"][~s["mvalid"]] = -1e4; s2["mfeats"][~s["mvalid"]] = 9
    for r in (False, True):
        got = f(**s2, num=Numerics(torch.float64, r))
        assert torch.allclose(got[s["valid"]], base[s["valid"]], atol=1e-7)


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_recentred_half_precision_ignores_the_origin_and_plain_does_not(dt):
    f, s = trained_like().float(), {k: v.float() if v.is_floating_point() else v for k, v in scene().items()}
    v = s["valid"]
    def gap(r):
        a, b = f(**s, num=Numerics(dt, r)), f(**move(s, 0.0, (200.0, 0.0)), num=Numerics(dt, r))
        return (a - b)[v].abs().mean().nan_to_num(1e3)
    assert gap(True) < 0.2 * gap(False)


@pytest.mark.parametrize("num", [Numerics(torch.float64), Numerics(torch.bfloat16), Numerics(torch.bfloat16, recentre=True),
                                 Numerics(torch.bfloat16, recentre=True, split=True),
                                 Numerics(torch.bfloat16, recentre=True, where=("map",))])
def test_the_future_does_not_leak_not_even_through_rounding(num):
    f, s = trained_like(), scene()
    if num.dtype != torch.float64:
        f, s = f.float(), {k: v.float() if v.is_floating_point() else v for k, v in s.items()}
    base = f(**s, num=num)
    s2 = {k: v.clone() for k, v in s.items()}
    s2["pose"][:, :, 4:] += 7; s2["feats"][:, :, 4:] += 1
    s2["valid"][:, :, 4:] = ~s2["valid"][:, :, 4:]
    v = s["valid"][:, :, :4]
    assert torch.allclose(f(**s2, num=num)[:, :, :4][v], base[:, :, :4][v], atol=1e-6)


@pytest.mark.parametrize("kind,dt", [("bf16", torch.bfloat16), ("fp16", torch.float16)])
def test_hand_rounding_equals_the_real_type(kind, dt):
    x = torch.randn(200000) * 10 ** (torch.rand(200000) * 6 - 2)
    assert torch.equal(fake_round(x, kind), x.to(dt).float())


def test_the_small_attentions_really_stay_in_fp32(monkeypatch):
    from same_road import model as M
    seen, real = [], M.F.scaled_dot_product_attention
    monkeypatch.setattr(M.F, "scaled_dot_product_attention", lambda q, *a, **k: seen.append((q.shape[-2], q.dtype)) or real(q, *a, **k))
    s = {k: v.float() if v.is_floating_point() else v for k, v in scene(A=5, T=6).items()}
    trained_like().float()(**s, num=Numerics(torch.bfloat16, recentre=True, where=("map",)))
    # queries: 30 agent states look at the map, 5 agents at each other, 6 steps at their past
    assert set(seen) == {(30, torch.bfloat16), (5, torch.float32), (6, torch.float32)}
