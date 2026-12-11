import numpy as np
import pytest

from step3v2_pass_success import GroupMax


class OldGroupMax:
    def __init__(self, grp: np.ndarray) -> None:
        self.order = np.argsort(grp, kind="stable")
        g = grp[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
        self.groups = g[self.starts]
        self.sizes = np.diff(np.r_[self.starts, len(g)])
        self.gid_sorted = np.repeat(np.arange(len(self.starts)), self.sizes)

    def max(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vs = v[self.order]
        mx = np.maximum.reduceat(vs, self.starts)
        hit = np.flatnonzero(vs >= np.repeat(mx, self.sizes))
        _, first = np.unique(self.gid_sorted[hit], return_index=True)
        return mx, self.order[hit[first]]

    def mean(self, v: np.ndarray) -> np.ndarray:
        return np.add.reduceat(v[self.order], self.starts) / self.sizes


def test_old_groupmax_crashes_on_empty_input() -> None:
    with pytest.raises(IndexError):
        OldGroupMax(np.zeros(0, np.int64))


def test_groupmax_on_empty_input_returns_empty_arrays() -> None:
    gm = GroupMax(np.zeros(0, np.int64))
    v = np.zeros(0)
    mx, arg = gm.max(v)
    for a in (gm.order, gm.starts, gm.groups, gm.sizes, gm.gid_sorted, mx, arg, gm.mean(v)):
        assert a.shape == (0,)
    assert gm.groups.dtype.kind == "i" and arg.dtype.kind == "i"


@pytest.mark.parametrize("seed", range(200))
def test_groupmax_matches_old_implementation_on_non_empty_input(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 400))
    grp = rng.integers(0, int(rng.integers(1, 60)), n)
    v = rng.random(n) if seed % 3 else rng.integers(0, 4, n).astype(float)
    new, old = GroupMax(grp), OldGroupMax(grp)
    for name in ("order", "starts", "groups", "sizes", "gid_sorted"):
        a, b = getattr(new, name), getattr(old, name)
        assert a.dtype == b.dtype and np.array_equal(a, b)
    (mx_n, arg_n), (mx_o, arg_o) = new.max(v), old.max(v)
    assert np.array_equal(mx_n, mx_o) and np.array_equal(arg_n, arg_o)
    assert np.array_equal(new.mean(v), old.mean(v))


def max_node_p(opt: np.ndarray, traj: np.ndarray, pr: np.ndarray, n: int, code: int) -> tuple[np.ndarray, np.ndarray]:
    m = traj == code
    gm = GroupMax(opt[m])
    mx, arg = gm.max(pr[m])
    pmax = np.zeros(n)
    pmax[gm.groups] = mx
    return pmax, np.flatnonzero(m)[arg]


def test_option_without_ground_nodes_scores_the_same_alone_and_with_an_in_pitch_option() -> None:
    rng = np.random.default_rng(0)
    lone_traj = np.ones(7, np.int64)
    other_traj = rng.integers(0, 2, 11)
    other_traj[0] = 0
    lone_pr, other_pr = rng.random(7), rng.random(11)
    alone = [max_node_p(np.zeros(7, np.int64), lone_traj, lone_pr, 1, c)[0] for c in (0, 1)]
    opt = np.r_[np.zeros(7, np.int64), np.ones(11, np.int64)]
    both = [max_node_p(opt, np.r_[lone_traj, other_traj], np.r_[lone_pr, other_pr], 2, c)[0] for c in (0, 1)]
    for c in (0, 1):
        assert both[c][0] == alone[c][0]
    assert alone[0][0] == 0.0 and alone[1][0] == lone_pr.max()
