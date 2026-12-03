import numpy as np
import pandas as pd
import pytest

import boot as B
from analytics_cup import params as P


def test_multiset_draws_only_training_matches_and_keeps_their_number():
    train = [11, 12, 13, 14, 15, 16]
    for b in range(1, 30):
        m = B.multiset(train, 7, 2, b)
        assert set(m) == set(train) and sum(m.values()) == len(train)
    assert B.multiset(train, 7, 2, 3) == B.multiset(train, 7, 2, 3)
    assert B.multiset(train, 7, 2, 3) != B.multiset(train, 7, 3, 3)
    assert B.multiset(train, 7, 2, 0) == {m: 1 for m in train}


def test_weights_and_copies_give_the_same_objective():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"match_id": rng.choice([1, 2, 3, 9], 300), "x": rng.normal(0, 1, 300)})
    d["y"] = (rng.uniform(0, 1, 300) < 1 / (1 + np.exp(-d["x"]))).astype(float)
    mult = {1: 2, 2: 0, 3: 1}
    w = B.row_weights(d["match_id"].to_numpy(), mult)
    assert (w[d["match_id"] == 9] == 0).all()
    r = B.repeat_rows(d, mult)

    def nll(beta: float, x: np.ndarray, y: np.ndarray, wt: np.ndarray) -> float:
        p = 1 / (1 + np.exp(-beta * x))
        return float(-(wt * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / wt.sum())

    for beta in (-1.0, 0.3, 2.0):
        assert nll(beta, d["x"].to_numpy(), d["y"].to_numpy(), w) == pytest.approx(
            nll(beta, r["x"].to_numpy(), r["y"].to_numpy(), np.ones(len(r))))
    p, y = B.repeat_xy(d["x"].to_numpy(), d["y"].to_numpy(), w)
    assert len(p) == len(r) and np.allclose(np.sort(p), np.sort(r["x"].to_numpy()))


def test_repeat_contest_keeps_arrays_aligned_and_series_by_level():
    D = pd.DataFrame({"match_id": [1, 1, 2, 3], "y": [1.0, 0.0, 1.0, 0.0]})
    A = {"x": np.arange(4)[:, None] * np.ones((4, 3))}
    D2, A2 = B.repeat_contest(D, A, {1: 0, 2: 3, 3: 1})
    assert D2["match_id"].tolist() == [2, 2, 2, 3]
    assert A2["x"][:, 0].tolist() == [2, 2, 2, 3]
    s = pd.Series([0, 1, 2], index=pd.MultiIndex.from_tuples([(1, "a"), (2, "b"), (3, "c")], names=["match_id", "e"]))
    assert B.repeat_series(s, {1: 2, 3: 1}).tolist() == [0, 0, 2]


def test_identity_gap_and_worker_split():
    assert B.max_rel_gap({"a": 1.01, "b": 2.0}, {"a": 1.0, "b": 2.0}) == pytest.approx(0.01)
    assert B.rep_lists(list(range(7)), 3) == [[0, 3, 6], [1, 4], [2, 5]]


def test_pool_validation_and_excluded_are_disjoint_and_cover_the_twenty_matches():
    pool, val, exc = set(P.WW3_POOL.value), set(P.WW3_VALIDATION.value), set(P.WW3_EXCLUDED.value)
    assert not (pool & val) and not (pool & exc) and not (val & exc)
    assert len(pool | val | exc) == 20
    assert P.WW3_PILOT_MATCH.value in pool
