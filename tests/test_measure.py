"""The measuring code: frames, the action list, and the count of changed predictions."""
import numpy as np
import torch

from same_road import actions, algebra as ga
from same_road.batch import to_frame
from same_road.evaluate import Tally, frames
from same_road.model import Config, EquiMLP


def test_to_frame_agrees_with_complex_numbers():
    rng = np.random.default_rng(0)
    p, f = rng.normal(size=(4, 7, 3)) * [500, 500, 2], rng.normal(size=(4, 3)) * [3000, 3000, 2]
    q = to_frame(p, f)
    z = ((p[..., 0] + 1j * p[..., 1]) - (f[:, None, 0] + 1j * f[:, None, 1])) * np.exp(-1j * f[:, None, 2])
    assert np.allclose(q[..., 0], z.real) and np.allclose(q[..., 1], z.imag)
    assert np.allclose(np.exp(1j * q[..., 2]), np.exp(1j * (p[..., 2] - f[:, None, 2])))


def test_frames_move_by_the_stated_distance_and_turn():
    d = dict(origin=np.random.default_rng(1).normal(size=(50, 3)) * 1000)
    f = frames(d, np.arange(50), 200, 0)
    assert np.allclose(np.hypot(*(f - d["origin"])[:, :2].T), 200)
    assert np.std(f[:, 2] - d["origin"][:, 2]) > 0.5
    assert np.array_equal(frames(d, np.arange(50), 0, 0), d["origin"])


def test_encode_picks_the_nearest_action():
    vocab = np.zeros((3, 4, 3)); vocab[:, :, 0] = [0, 2, 5, 9]
    pose = np.zeros((1, 3, 3, 3)); pose[0, :, 1, 0] = [2.2, 4.6, 8.0]; pose[0, :, 2, 0] = pose[0, :, 1, 0]
    d = dict(pose=pose, valid=np.ones((1, 3, 3), bool), cls=np.array([[0, 1, 2]]))
    assert actions.encode(d, vocab)[0].tolist() == [[1, 0], [2, 0], [3, 0]]


def test_tally_counts_changes_and_treats_nan_as_a_change():
    ref = torch.zeros(1, 1, 4, 3); ref[..., 0] = 5
    l = ref.clone(); l[0, 0, 1] = torch.tensor([0., 5, 0]); l[0, 0, 2] = float("nan")
    y = torch.tensor([[[0, 0, 0, -1]]]); t = Tally()
    t.add(l, ref, y, torch.zeros(1, 1, 4), torch.zeros(1), torch.tensor([[[True, True, False, False]]]))
    r = t.table()
    assert r["all"]["n"] == 3 and abs(r["all"]["flip"] - 2 / 3) < 1e-9 and abs(r["all"]["bad"] - 1 / 3) < 1e-9
    assert r["moving"]["n"] == 2 and r["moving"]["flip"] == 0.5


def test_join_of_two_points_is_the_line_through_them():
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([4.0, 6.0])
    line = ga.join(ga.point(*a), ga.point(*b))
    at = lambda p: (line[2] * p[0] + line[3] * p[1] + line[1]).abs()
    assert at(a) < 1e-5 and at(b) < 1e-5 and line[2:4].norm() > 1 and at(torch.zeros(2)) > 0.1


def test_the_gate_closes_on_negative_scalars():
    f = EquiMLP(Config()); seen = {}
    f.mid.register_forward_hook(lambda m, i, o: seen.update(mid=o))
    f.down.register_forward_hook(lambda m, i, o: seen.update(gated=i[0]))
    torch.manual_seed(0); f(torch.randn(2, 5, 16, 8), torch.randn(2, 5, 128))
    shut = seen["mid"][..., 0] < 0
    assert shut.any() and (seen["gated"][shut] == 0).all() and (seen["gated"][~shut] != 0).any()
