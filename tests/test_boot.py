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


def _bundle(root, tag: str, fold: int) -> None:
    import boot_refit as R
    (root / "cache").mkdir(parents=True)
    for name in R.replicate_files(fold) + ("step3v9_tmodel.pkl", "step4_motion_model_f4.pkl"):
        (root / "cache" / name).write_bytes(f"{tag}:{name}".encode())


def test_replicate_bundle_carries_the_refitted_f_and_v(tmp_path):
    import boot_refit as R
    fold = 4
    _bundle(tmp_path / "base", "base", fold)
    rep = tmp_path / "rep"
    rep.mkdir()
    for name in R.replicate_files(fold):
        (rep / name).write_bytes(f"rep:{name}".encode())
    dst = R.replicate_bundle(tmp_path / "base", rep, tmp_path / "dst", fold)
    for name in (R.F_FILE, R.V2_FILE, R.V3_FILE, "step3v8_v7slim.pkl", f"step3v9_state{fold}.json"):
        assert (dst / "cache" / name).read_bytes() == f"rep:{name}".encode()
        assert (dst / "cache" / name).read_bytes() != (tmp_path / "base" / "cache" / name).read_bytes()
    assert (dst / "cache" / "step3v9_tmodel.pkl").read_bytes() == b"base:step3v9_tmodel.pkl"


def test_replicate_bundle_refuses_a_replicate_without_f_and_v(tmp_path):
    import boot_refit as R
    _bundle(tmp_path / "base", "base", 4)
    rep = tmp_path / "rep"
    rep.mkdir()
    for name in ("step3v8_v7slim.pkl", "step3v9_state4.json"):
        (rep / name).write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        R.replicate_bundle(tmp_path / "base", rep, tmp_path / "dst", 4)


def _v_data(rng: np.random.Generator) -> dict:
    n = 1200
    match = rng.choice([1, 2, 3, 4, 5, 6], n)
    X = pd.DataFrame(rng.normal(0, 1, (n, 3)), columns=["a", "b", "c"])
    y = X["a"] - 0.5 * X["b"] + 0.3 * (match % 2) + rng.normal(0, 0.3, n)
    return dict(match=match, fold=np.where(match == 6, 4, 0), y=y.to_numpy(), F2=X, F3=X.assign(d=X["a"] * X["c"]))


def test_fit_v_identity_reproduces_v10_and_a_multiset_changes_it():
    import boot_refit as R
    import step4_value as S4
    rng = np.random.default_rng(3)
    vin = _v_data(rng)
    tr = vin["fold"] != 4
    m2 = dict(cols=["a", "b", "c"], zgrid=None, zsmooth=None, mu=None, sd=None,
              model=S4.hgb("reg", 1, max_leaf_nodes=5, min_samples_leaf=20).fit(vin["F2"].loc[tr, ["a", "b", "c"]].to_numpy(),
                                                                             vin["y"][tr]))
    m3 = dict(cols=["a", "b", "c", "d"], r=2.0,
              model=S4.hgb("reg", 1, max_leaf_nodes=7, min_samples_leaf=50).fit(
                  vin["F3"].loc[tr, ["a", "b", "c", "d"]].to_numpy(), vin["y"][tr]))
    train = [1, 2, 3, 4, 5]
    r2, r3, gaps, _ = R.fit_v(vin, 4, B.multiset(train, 7, 4, 0), m2, m3)
    assert gaps == {"v2": 0.0, "v3": 0.0}
    assert r2["mu"] == pytest.approx(vin["F2"].loc[tr].mean().to_numpy())
    r2b, r3b, gapsb, _ = R.fit_v(vin, 4, {1: 3, 2: 0, 3: 1, 4: 0, 5: 1}, m2, m3)
    assert gapsb["v2"] > 0 and gapsb["v3"] > 0
    assert r2b["model"].get_params() == m2["model"].get_params() and r3b["cols"] == m3["cols"]


def test_f_rows_identity_is_the_v10_mask_and_the_v5_fit_matches_it():
    import boot_refit as R
    import step5_feasibility as F
    rng = np.random.default_rng(4)
    n, K, m = 300, 5, len(F.GN)
    G = rng.normal(0, 1, (n, K, m))
    M = rng.uniform(0, 1, (n, K)) > 0.2
    c = rng.integers(0, K, n)
    M[np.arange(n), c] = True
    fin = dict(G=G, M=M, c=c, ye=(rng.uniform(0, 1, n) < 0.9).astype(float), EV=rng.normal(0, 0.02, (n, K)),
               Z3=rng.normal(2, 1, (n, K)), match=rng.choice([1, 2, 3, 9], n), fit_ok=rng.uniform(0, 1, n) > 0.05)
    fin["fold"] = np.where(fin["match"] == 9, 4, 0)
    mask = fin["fit_ok"] & (fin["fold"] != 4)
    ref, _, _ = F.v5_fold_models(G, M, c, fin["ye"], fin["EV"], fin["Z3"], mask)
    rec, _ = R.fit_f(fin, 4, {1: 1, 2: 1, 3: 1})
    for k in ("mu", "sd", "M1_direct", "M2_joint", "M3_calmap"):
        assert np.array_equal(rec[k], ref[k])
    assert R.f_gap(rec, ref, "M1_direct") == 0
    idx = R.f_rows(fin, 4, {1: 2, 2: 0, 3: 1})
    assert not np.isin(fin["match"][idx], [2, 9]).any()
    assert (fin["match"][idx] == 1).sum() == 2 * (mask & (fin["match"] == 1)).sum()
    rec2, _ = R.fit_f(fin, 4, {1: 2, 2: 0, 3: 1})
    assert R.f_gap(rec2, ref, "M1_direct") > 0


def test_replicate_maps_resample_the_pool_and_keep_lomo():
    import boot_refit as R
    rng = np.random.default_rng(5)
    pool = list(P.WW3_POOL.value)
    rows = []
    for mi, mtc in enumerate(pool):
        p = rng.uniform(0.2, 0.95, 80)
        rows.append(pd.DataFrame(dict(match_id=mtc, p_success=p, praw=p, late=rng.normal(0, 1, 80),
                                      offc=rng.uniform(0, 5, 80), margin=rng.normal(0, 1, 80),
                                      succ=(rng.uniform(0, 1, 80) < p ** (1 + 0.1 * mi)).astype(float))))
    d = pd.concat(rows, ignore_index=True)
    m0 = R.replicate_maps(d, R.pool_multiset(0))
    assert sorted(int(k) for k in m0["lomo"]) == sorted(pool)
    mb = R.pool_multiset(3)
    assert sum(mb.values()) == len(pool) and mb != R.pool_multiset(0)
    m3 = R.replicate_maps(d, mb)
    assert sorted(int(k) for k in m3["lomo"]) == sorted(k for k, v in mb.items() if v > 0)
    assert m3["frozen"]["beta"] != m0["frozen"]["beta"]


def test_pool_map_seeds_never_collide_with_fold_replicate_seeds():
    from analytics_cup import params as P
    folds = {P.WW3_SEED.value + 1000 * k + b for k in range(5) for b in range(1, P.WW3_B.value + 1)}
    pool = {P.WW3_POOL_BOOT_SEED.value + b for b in range(1, P.WW3_B.value + 1)}
    assert not folds & pool
