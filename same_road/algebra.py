"""The 2D projective geometric algebra R*(2,0,1) in the basis of the DriveGATr paper.

Component order: 1, e0, e1, e2, e01, e20, e12, e012. The product table is computed from
e0^2 = 0, e1^2 = e2^2 = 1 and anticommutation, not typed in, and a test compares it with
the table printed in the paper's supplement.
"""
import torch

BASIS = [(), (0,), (1,), (2,), (0, 1), (2, 0), (1, 2), (0, 1, 2)]
SQUARES = {0: 0, 1: 1, 2: 1}
GRADES = [0, 1, 1, 1, 2, 2, 2, 3]
INNER = [0, 2, 3, 6]  # the components without e0, which make up the invariant inner product


def _sort(word):
    """Reduce a word of basis vectors to (sign, sorted word)."""
    word, sign = list(word), 1
    changed = True
    while changed:
        changed = False
        for i in range(len(word) - 1):
            if word[i] == word[i + 1]:
                sign *= SQUARES[word[i]]
                del word[i : i + 2]
                changed = True
                break
            if word[i] > word[i + 1]:
                word[i], word[i + 1] = word[i + 1], word[i]
                sign, changed = -sign, True
    return sign, tuple(word)


_CANON = {_sort(b)[1]: (i, _sort(b)[0]) for i, b in enumerate(BASIS)}


def _table(wedge):
    t = torch.zeros(8, 8, 8)
    for i, a in enumerate(BASIS):
        for j, b in enumerate(BASIS):
            if wedge and set(a) & set(b):
                continue
            s, w = _sort(a + b)
            if s:
                k, sk = _CANON[w]
                t[k, i, j] = s * sk
    return t


GP = _table(False)
WEDGE = _table(True)
# Join(x, y) = (x* ^ y*)*, and the dual reverses the component order.
JOIN = WEDGE.flip(0, 1, 2)


def _bilinear(table, x, y):
    return torch.einsum("kij,...i,...j->...k", table.to(x), x, y)


def geometric_product(x, y):
    return _bilinear(GP, x, y)


def join(x, y):
    return _bilinear(JOIN, x, y)


def inner(x, y):
    return (x[..., INNER] * y[..., INNER]).sum(-1)


def point(x, y):
    z, o = torch.zeros_like(x), torch.ones_like(x)
    return torch.stack([z, z, z, z, y, x, o, z], -1)


def line_through(x, y, theta):
    """The line through (x, y) with direction theta, as a e1 + b e2 + c e0 with (a, b) its normal."""
    a, b, z = -torch.sin(theta), torch.cos(theta), torch.zeros_like(x)
    return torch.stack([z, -(a * x + b * y), a, b, z, z, z, z], -1)


def translate(m, t):
    """u m u^-1 for the translation by t = (a, b), written out so that it costs four additions."""
    a, b = t[..., 0], t[..., 1]
    s, e0, e1, e2, e01, e20, e12, e012 = m.unbind(-1)
    return torch.stack([s, e0 - a * e1 - b * e2, e1, e2, e01 + b * e12, e20 + a * e12, e12, e012], -1)


def rotate(m, theta):
    """u m u^-1 for the counterclockwise rotation by theta about the origin."""
    c, n = torch.cos(theta), torch.sin(theta)
    s, e0, e1, e2, e01, e20, e12, e012 = m.unbind(-1)
    return torch.stack([s, e0, c * e1 - n * e2, n * e1 + c * e2, c * e01 + n * e20, c * e20 - n * e01, e12, e012], -1)


def linear_basis():
    """The ten equivariant maps of eq. 13 as 8 x 8 matrices: <x>_k, e0 <x>_k and e012 <x>_k."""
    eye, grades = torch.eye(8), torch.tensor(GRADES)
    proj = [torch.diag((grades == k).float()) for k in range(4)]
    left = lambda b: torch.einsum("kij,i->kj", GP, eye[b])
    return torch.stack(proj + [left(1) @ proj[k] for k in range(3)] + [left(7) @ proj[k] for k in range(3)])
