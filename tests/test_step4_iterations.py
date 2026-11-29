from dataclasses import replace

import numpy as np
import pytest

import step4_value as S
from analytics_cup import params as P


def data(n: int = 3600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    return X, np.sin(X[:, 0]) + 0.3 * X[:, 1] + rng.normal(0, 0.3, n)


def test_early_stopping_that_reaches_the_cap_is_refused():
    X, y = data()
    m = S.hgb("reg", 0, max_leaf_nodes=7).set_params(max_iter=3, n_iter_no_change=50).fit(X, y)
    with pytest.raises(RuntimeError, match="cap"):
        S.check_stopped(m)


def test_early_stopping_before_the_cap_passes_and_no_early_stopping_is_not_checked():
    X, y = data()
    m = S.hgb("reg", 0, max_leaf_nodes=7).fit(X, y)
    assert m.n_iter_ < m.max_iter
    assert S.check_stopped(m) is m
    off = S.hgb("reg", 0, max_leaf_nodes=7).set_params(max_iter=3, early_stopping=False).fit(X, y)
    assert S.check_stopped(off) is off


def test_motion_models_use_their_own_cap_above_the_measured_early_stopping_points():
    assert all(hp["max_iter"] == P.STEP4_MOTION_HGB_MAX_ITER.value for hp in S.motion_hp_grid())
    assert P.STEP4_MOTION_HGB_MAX_ITER.tag == "NUMERIC"
    assert P.STEP4_MOTION_HGB_MAX_ITER.value > P.STEP4_HGB_MAX_ITER.value
    m = S.hgb("reg", 0, **S.motion_hp_grid()[0])
    assert m.max_iter == P.STEP4_MOTION_HGB_MAX_ITER.value


def test_motion_inner_cv_curves_extend_every_fold_to_the_longest_fit(monkeypatch):
    monkeypatch.setattr(P, "STEP4_MOTION_ES_PATIENCE", replace(P.STEP4_MOTION_ES_PATIENCE, value=40))
    X, y = data()
    g = np.repeat(np.arange(4), len(y) // 4)
    hp = dict(max_leaf_nodes=7, min_samples_leaf=20, max_iter=P.STEP4_MOTION_HGB_MAX_ITER.value)
    C, ns = S.inner_cv_curves(X, y, g, hp, 0)
    stops = []
    for k in range(4):
        tr, va = g != k, g == k
        m = S.hgb("reg", 0, **hp).set_params(n_iter_no_change=40).fit(X[tr], y[tr], X_val=X[va], y_val=y[va])
        stops.append(m.n_iter_)
    assert C.shape == (4, max(stops)) and np.array_equal(ns, np.full(4, len(y) // 4))
    k = int(np.argmin(stops))
    tr, va = g != k, g == k
    long = S.hgb("reg", 0, **hp).set_params(max_iter=max(stops), early_stopping=True, n_iter_no_change=max(stops))
    long.fit(X[tr], y[tr], X_val=X[va], y_val=y[va])
    assert C[k] == pytest.approx([float(np.mean((p - y[va]) ** 2)) for p in long.staged_predict(X[va])])


def curves_two_hp() -> dict:
    t = np.arange(1, 201, dtype=float)
    lv = np.array([[1.00, 1.10, 0.95, 1.05]]).T
    return {0: (lv + 0.004 + (t - 60) ** 2 / 1e5 + np.array([[0.01, -0.01, 0.008, -0.008]]).T, np.ones(4)),
            1: (lv + (t - 80) ** 2 / 1e5, np.ones(4))}


def test_motion_score_is_nested_each_fold_scored_at_the_iterations_the_other_folds_chose():
    C, ns = curves_two_hp()[0]
    sc = S.nested_curve_score(C, ns)
    t = C.mean(0).argmin()
    assert sc.losses == pytest.approx(tuple(C[:, t]))
    noisy = C.copy()
    noisy[0, 10] = 0.0
    nsc = S.nested_curve_score(noisy, ns)
    assert nsc.losses[0] == pytest.approx(noisy[0, np.delete(noisy, 0, 0).mean(0).argmin()])
    assert nsc.losses[0] > 0.0


def test_motion_pick_stops_each_grid_point_at_its_mean_curve_minimum_then_applies_the_paired_rule(rule, monkeypatch):
    monkeypatch.setattr(P, "STEP4_MOTION_ES_PATIENCE", replace(P.STEP4_MOTION_ES_PATIENCE, value=50))
    grid = [dict(max_leaf_nodes=lv, min_samples_leaf=100) for lv in (7, 15)]
    rule("argmin")
    i, its, sc = S.pick_motion(curves_two_hp(), grid)
    assert (i, its) == (1, {0: 60, 1: 80})
    rule("one_se")
    assert S.pick_motion(curves_two_hp(), grid)[0] == 0


def test_motion_pick_refuses_a_mean_curve_whose_minimum_is_not_followed_by_a_full_patience(monkeypatch):
    monkeypatch.setattr(P, "STEP4_MOTION_ES_PATIENCE", replace(P.STEP4_MOTION_ES_PATIENCE, value=30))
    grid = [dict(max_leaf_nodes=7, min_samples_leaf=100)]
    t = np.arange(1, 101, dtype=float)
    late = np.vstack([1.0 + (t - 90) ** 2 / 1e4 + j * 0.01 for j in range(3)])
    with pytest.raises(RuntimeError, match="PATIENCE"):
        S.pick_motion({0: (late, np.ones(3))}, grid)
    early = np.vstack([1.0 + (t - 50) ** 2 / 1e4 + j * 0.01 for j in range(3)])
    assert S.pick_motion({0: (early, np.ones(3))}, grid)[1] == {0: 50}


def test_final_fit_uses_the_selected_iterations_without_early_stopping():
    X, y = data()
    final = S.fit_iterations(X, y, dict(max_leaf_nodes=7, min_samples_leaf=20), 37, 0)
    assert final.n_iter_ == 37 and not final.early_stopping


def test_motion_fit_stage_runs_on_a_small_synthetic_motion_table(tmp_path, monkeypatch):
    import pandas as pd
    rng = np.random.default_rng(3)
    n = 2400
    M = pd.DataFrame({c: rng.normal(size=n).astype(np.float32) for c in S.MFEAT})
    M["role"] = rng.integers(0, 6, n).astype(np.float32)
    M["rank"] = rng.integers(0, 11, n).astype(np.float32)
    M["lofted"] = rng.integers(0, 2, n).astype(np.float32)
    M["T"] = rng.uniform(0.2, 2.0, n).astype(np.float32)
    for c in ("speed0", "d_dest", "d_path"):
        M[c] = np.abs(M[c]) * 5
    for t in S.MT:
        M[t] = M["T"] * M["v_par"] + rng.normal(0, 0.5, n)
    M["match_id"] = np.repeat(np.arange(8), n // 8)
    M["fold"] = M["match_id"] % 4
    M["event_id"], M["player_id"] = np.arange(n), 1
    monkeypatch.setattr(S, "CACHE", tmp_path)
    monkeypatch.setattr(S, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(S, "FOLD_ARG", "0")
    monkeypatch.setattr(P, "STEP4_MOTION_ES_PATIENCE", replace(P.STEP4_MOTION_ES_PATIENCE, value=300))
    monkeypatch.setattr(S, "MT", ["d_par"])
    M.to_parquet(tmp_path / "step4_motion_data.parquet")
    S.stage_motion_fit(0)
    ch = pd.read_csv(tmp_path / "step4_motion_choice_f0.csv")
    assert set(ch["target"]) == {"d_par"}
    hgb_rows = ch[ch["chosen"] == "hgb"]
    assert (hgb_rows["n_iter"] < P.STEP4_MOTION_HGB_MAX_ITER.value).all()
    assert {"inner_se_hgb_0", "inner_iter_hgb_0", "hgb_iterations_chosen", "selection_rule"} <= set(ch.columns)
    assert (tmp_path / "step4_motion_model_f0.pkl").exists()


def test_inner_cv_checks_every_inner_fit(monkeypatch):
    X, y = data()
    g = np.repeat(np.arange(4), len(y) // 4)
    seen = []
    monkeypatch.setattr(S, "check_stopped", lambda m: seen.append(m.n_iter_) or m)
    S.inner_cv("reg", X, y, g, dict(max_leaf_nodes=7, min_samples_leaf=20), 0)
    assert len(seen) == 4
