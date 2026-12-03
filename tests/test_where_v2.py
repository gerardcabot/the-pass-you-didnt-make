import numpy as np
import pandas as pd
import pytest
from scipy import stats

import where_v2 as V


def test_cr2_mean_with_singleton_clusters_is_hc2_with_n_minus_1_df():
    x = np.array([1.0, 2.0, 4.0, 7.0, 11.0])
    est, lo, hi = V.cr2_mean(x, np.arange(5))
    n = len(x)
    se = np.sqrt(((x - x.mean()) ** 2 / (1 - 1 / n)).sum()) / n
    t = stats.t.ppf(0.975, n - 1)
    assert est == pytest.approx(x.mean())
    assert lo == pytest.approx(x.mean() - t * se) and hi == pytest.approx(x.mean() + t * se)


def test_cr2_mean_uses_g_minus_1_df_and_cluster_sums():
    x = np.r_[np.full(30, 1.0), np.full(10, 3.0), np.full(20, 2.0)] + np.tile([0.1, -0.1], 30)
    cl = np.r_[np.zeros(30), np.ones(10), np.full(20, 2)]
    est, lo, hi = V.cr2_mean(x, cl)
    e = x - x.mean()
    n = len(x)
    v = sum(e[cl == g].sum() ** 2 / (1 - (cl == g).sum() / n) for g in range(3)) / n ** 2
    t = stats.t.ppf(0.975, 2)
    assert hi - est == pytest.approx(t * np.sqrt(v))
    assert est - lo == pytest.approx(t * np.sqrt(v))


def test_cr2_vcov_intercept_only_matches_the_closed_form_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(size=90)
    cl = np.repeat(np.arange(6), 15)
    V_ = V.cr2_vcov(np.ones((90, 1)), x - x.mean(), cl)
    _, lo, hi = V.cr2_mean(x, cl)
    t = stats.t.ppf(0.975, 5)
    assert np.sqrt(V_[0, 0]) * t == pytest.approx((hi - lo) / 2)


def test_logistic_fit_recovers_coefficients():
    rng = np.random.default_rng(1)
    n = 20000
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.uniform(0, 2, n)])
    beta = np.array([0.5, 1.5, -0.8])
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-X @ beta))).astype(float)
    assert np.allclose(V.logistic_fit(X, y), beta, atol=0.08)


def test_calibration_slope_cr2_covers_one_for_calibrated_p_and_rejects_overconfident_p():
    rng = np.random.default_rng(2)
    n = 8000
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < p).astype(float)
    cl = np.repeat(np.arange(8), n // 8)
    est, lo, hi = V.calibration_slope_cr2(p, y, cl)
    assert lo <= 1.0 <= hi
    z = np.log(p / (1 - p))
    est2, lo2, hi2 = V.calibration_slope_cr2(1 / (1 + np.exp(-2 * z)), y, cl)
    assert hi2 < 0.7 and est2 == pytest.approx(0.5, abs=0.08)


def test_ray_destination_projects_the_centre_on_the_release_ray():
    Dx, Dy, s = V.ray_destination(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]),
                                  np.array([0.0, np.pi / 2, 0.0]), np.array([10.0, 3.0, -5.0]),
                                  np.array([4.0, 12.0, 0.0]), 3.0)
    assert np.allclose(Dx[:2], [10.0, 0.0]) and np.allclose(Dy[:2], [0.0, 12.0]) and np.allclose(s[:2], [10.0, 12.0])
    assert np.isnan(Dx[2]) and np.isnan(Dy[2])


def test_defender_margin_is_first_defender_arrival_minus_receiver_arrival():
    x = np.array([0.0, 10.0, 20.0])
    y = np.zeros(3)
    v = np.zeros(3)
    m = V.defender_margin(0.3, 5.0, x, y, v, v, np.array([True, False, False]), np.array([True, True, True]),
                          recv_col=0, px=np.array([4.0]), py=np.array([0.0]))
    assert m[0] == pytest.approx((0.3 + 6.0 / 5.0) - (0.3 + 4.0 / 5.0))
    m2 = V.defender_margin(0.3, 5.0, x, y, v, v, np.array([True, False, False]), np.array([True, False, True]),
                           recv_col=0, px=np.array([4.0]), py=np.array([0.0]))
    assert m2[0] == pytest.approx((0.3 + 16.0 / 5.0) - (0.3 + 4.0 / 5.0))


def test_recal_design_and_identity_map():
    f = dict(p=np.array([0.2, 0.9]), praw=np.array([0.01, 0.5]), late=np.array([-1.0, 2.0]),
             offc=np.array([0.0, 7.0]), margin=np.array([1.0, -1.0]))
    X = V.recal_design(f, ("lp", "lpraw", "late_pos", "offc", "margin"))
    assert X.shape == (2, 6) and np.allclose(X[:, 0], 1.0)
    assert np.allclose(X[:, 1], np.log(f["p"] / (1 - f["p"])))
    assert np.allclose(X[:, 3], [0.0, 2.0])
    ident = np.r_[0.0, 1.0, np.zeros(4)]
    assert np.allclose(V.recal_apply(ident, X), f["p"])


def test_lomo_maps_never_see_the_held_out_match():
    rng = np.random.default_rng(3)
    n = 3000
    g = np.repeat(np.arange(3), n // 3)
    f = dict(p=rng.uniform(0.05, 0.95, n), praw=rng.uniform(0.001, 0.9, n), late=rng.normal(0, 1, n),
             offc=rng.uniform(0, 10, n), margin=rng.normal(0, 1, n))
    spec = ("lp", "late_pos")
    X = V.recal_design(f, spec)
    y = (rng.uniform(size=n) < f["p"]).astype(float)
    a = V.lomo_maps(X, y, g)
    y2 = y.copy()
    y2[g == 1] = 1 - y2[g == 1]
    b = V.lomo_maps(X, y2, g)
    assert np.allclose(a[1], b[1]) and not np.allclose(a[0], b[0])
    assert np.allclose(V.full_map(X[g != 1], y[g != 1]), a[1])


def test_ev_from_components_is_the_v1_formula():
    ev = V.ev_from_components(np.array([0.6]), np.array([0.9]), np.array([0.2]), np.array([-0.1]), np.array([0.05]))
    assert ev[0] == pytest.approx(0.9 * (0.6 * 0.2 + 0.4 * -0.1) + 0.1 * 0.05)


def test_recalibrated_node_values_change_only_p_and_ev():
    nodes = pd.DataFrame(dict(p_success=[0.3, 0.8], p_executable=[1.0, 0.5], v_success=[0.2, 0.1], v_loss=[-0.1, -0.2],
                              v_not_executed=[0.0, 0.01], praw=[0.01, 0.6], late=[2.0, -0.5], offc=[8.0, 0.5],
                              margin=[-1.0, 1.0]))
    beta = np.r_[0.0, 1.0, -0.5]
    out = V.recalibrate_nodes(nodes, beta, ("lp", "late_pos"))
    X = V.recal_design(dict(p=nodes["p_success"].to_numpy(), praw=nodes["praw"].to_numpy(), late=nodes["late"].to_numpy(),
                            offc=nodes["offc"].to_numpy(), margin=nodes["margin"].to_numpy()), ("lp", "late_pos"))
    assert np.allclose(out["p_v2"], V.recal_apply(beta, X))
    assert out["p_v2"].iloc[1] == pytest.approx(0.8)
    assert out["p_v2"].iloc[0] < 0.3
    assert np.allclose(out["ev_v2"], V.ev_from_components(out["p_v2"].to_numpy(), nodes["p_executable"].to_numpy(),
                                                          nodes["v_success"].to_numpy(), nodes["v_loss"].to_numpy(),
                                                          nodes["v_not_executed"].to_numpy()))


def dest_frame(n_per: int = 400, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ms = (11, 22, 33, 44, 55)
    p = rng.uniform(0.05, 0.95, n_per * len(ms))
    true = V.expit(0.5 + 0.8 * V.logit(p))
    return pd.DataFrame(dict(match_id=np.repeat(ms, n_per), event_id=[f"8_{i}" for i in range(len(p))], pt="int",
                             int_status="ok", limit=0, p_success=p, succ=(rng.uniform(size=len(p)) < true).astype(float),
                             praw=rng.uniform(0.001, 0.99, len(p)), late=rng.normal(0, 1, len(p)),
                             offc=rng.uniform(0, 20, len(p)), margin=rng.normal(1, 1, len(p))))


def test_fit_maps_give_each_pool_match_a_map_fitted_without_it():
    import where_v2_pretest as WP2
    d = dest_frame()
    maps = WP2.fit_maps(d, ("lp",), 0.01)
    assert maps["pool"] == [11, 22, 33, 44, 55] and set(maps["lomo"]) == {"11", "22", "33", "44", "55"}
    rest = d[d["match_id"] != 33]
    X = V.recal_design(WP2.dest_features(rest), ("lp",))
    assert np.allclose(maps["lomo"]["33"]["beta"], V.full_map(X, rest["succ"].to_numpy()))
    assert WP2.map_for(maps, 33) is maps["lomo"]["33"] and WP2.map_for(maps, 99) is maps["frozen"]
    s = maps["lomo"]["33"]["support"]
    assert s["praw_lo"] == pytest.approx(np.quantile(rest["praw"], 0.01))
    assert s["late_hi"] == pytest.approx(np.quantile(rest["late"], 0.99))
    assert s["offc_hi"] == pytest.approx(np.quantile(rest["offc"], 0.99))
    assert np.allclose(maps["frozen"]["beta"], [0.5, 0.8], atol=0.25)


def test_training_rows_refuse_missing_pool_matches_and_smoke_files(tmp_path):
    import where_v2_pretest as WP2
    (tmp_path / "dest").mkdir()
    d = dest_frame()
    for m, g in d.groupby("match_id"):
        g.to_parquet(tmp_path / "dest" / f"m{m}.parquet")
    assert len(WP2.training_rows(tmp_path, (11, 22))) == 800
    with pytest.raises(SystemExit):
        WP2.training_rows(tmp_path, (11, 77))
    d[d["match_id"] == 11].assign(limit=5).to_parquet(tmp_path / "dest" / "m11.parquet")
    with pytest.raises(SystemExit):
        WP2.training_rows(tmp_path, (11, 22))


def test_thresholds_use_the_fit_pool_without_the_match(tmp_path):
    import where_v2_pretest as WP2
    from analytics_cup import params as P
    (tmp_path / "realised").mkdir()
    pool = [int(m) for m in P.WHERE_V2_FIT_POOL.value]
    for k, m in enumerate(pool + [2006363]):
        pd.DataFrame(dict(match_id=m, travel=np.full(50, 10.0 + k), late=np.full(50, float(k)))).to_parquet(
            tmp_path / "realised" / f"m{m}.parquet")
    rmax, ql = WP2.thresholds(tmp_path, pool[-1])
    assert rmax == pytest.approx(10.0 + len(pool) - 2) and ql == pytest.approx(len(pool) - 2)
    rmax2, _ = WP2.thresholds(tmp_path, 2006363)
    assert rmax2 == pytest.approx(10.0 + len(pool) - 1)
    (tmp_path / "realised" / f"m{pool[0]}.parquet").unlink()
    with pytest.raises(SystemExit):
        WP2.thresholds(tmp_path, 2006363)


def screen_frame() -> tuple[pd.DataFrame, dict]:
    nx, ny = 7, 5
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    X, Y = (ix.ravel() - 3) * 2.0, (iy.ravel() - 2) * 2.0
    n = X.size
    s = pd.DataFrame(dict(node=np.arange(n), X=X, Y=Y, praw=np.full(n, 0.5), late=np.where(X > 3, 5.0, 0.0),
                          offc=np.abs(X), margin=np.ones(n), ix=ix.ravel(), iy=iy.ravel()))
    s.loc[0, "praw"] = 6e-5
    return s, dict(bx=0.0, by=0.0, L=105.0, Wd=68.0, shape=(nx, ny))


def test_lattice_masks_gate_off_half_and_score():
    import where_v2_pretest as WP2
    s, geo = screen_frame()
    m = WP2.lattice_masks(50.0, 1.0, None)(s, geo)
    assert m["off"].sum() == len(s) - 1 and m["score"].sum() == len(s)
    assert not m["gate"][s["late"].to_numpy() > 1.0].any()
    assert m["half"][0] and not m["gate"][0]
    sup = WP2.lattice_masks(50.0, 9.0, dict(praw_lo=0.0, late_hi=9.0, offc_hi=2.5))(s, geo)
    assert not sup["gate"][s["offc"].to_numpy() > 2.5].any() and sup["off"].sum() == m["off"].sum()


def test_pass_stats_argmax_edge_where_term_and_reception_feasibility():
    import where_v2_summary as S
    s, _ = screen_frame()
    rec = pd.Series(dict(match_id=1, event_id="8_1", bx=0.0, by=0.0, pitch_L=105.0, pitch_W=68.0, nx=7, ny=5, rmax=50.0,
                         q_late=1.0, D_x=0.0, D_y=0.0, D_praw=0.5, D_late=0.0, D_offc=0.0))
    aim = s[["node"]].assign(kind="aim", kernel="mid", ev_v2=-np.hypot(s["X"] - 2.0, s["Y"]), p_v2=0.5)
    team = pd.DataFrame(dict(kind="team", kernel="mid", node=-1, ev_v2=[-3.0, 5.0], p_v2=0.5, offside=[False, True],
                             is_receiver=[False, False]))
    out = S.pass_stats(rec, s, pd.concat([aim, team], ignore_index=True), None, ("mid",))
    best = int(s.index[(s["X"] == 2.0) & (s["Y"] == 0.0)][0])
    assert out["gate_mid_node"] == best and out["ev_team_mid"] == -3.0
    assert out["gate_mid_where_term"] == pytest.approx(3.0)
    assert out["gate_mid_edge"] and out["D_feas_gate"]
    assert out["off_mid_node"] == best and not out["off_mid_edge"]


def test_verdict_needs_every_gating_criterion_and_kernel():
    import where_v2_summary as S
    ks = ("lo", "mid", "up")
    rows = [("K1'_real_minus_placebo", k, 0, 0, 0, 1, 4, True) for k in ks]
    rows += [(c, "", 0, 0, 0, 1, 4, True) for c in ("K2a''", "K2b", "K5_D_feasible_gate", "N1")]
    rows += [("K3_edge_gate", k, 0, 0, 0, 1, 4, True) for k in ks]
    assert S.final(S.verdict(rows, ks)) == "GO"
    assert S.final(S.verdict(rows[1:], ks)) == "INCOMPLETE"
    bad = [r if r[0] != "K3_edge_gate" or r[1] != "up" else (*r[:-1], False) for r in rows]
    assert S.final(S.verdict(bad, ks)) == "NO-GO"


def test_k2a_double_prime_uses_each_matchs_map_at_the_intended_destination():
    import where_v2_pretest as WP2
    import where_v2_summary as S
    d = dest_frame()
    maps = WP2.fit_maps(d, ("lp",), 0.01)
    rows = {r[0]: r for r in S.dest_rows(d, maps)}
    assert rows["K2a''"][-1] is True
    raw = {r[0]: r for r in S.dest_rows(d, None)}
    assert raw["K2a''_citl_mean_succ_minus_p"][2] > 0.03 and raw["K2a''"][-1] is False


def test_run_problems_refuse_development_and_partial_runs():
    import where_v2_summary as S
    ms, ks = (1, 2), ("lo", "mid", "up")
    rec = pd.DataFrame(dict(match_id=[1, 1, 2], event_id=["a", "b", "c"], dev=False, identity=False, mode="refine",
                            kernels="lo,mid,up", n_pass_list=[2, 2, 1]))
    dest = pd.DataFrame(dict(match_id=[1, 2], limit=0))
    assert S.run_problems(rec, dest, ms, ks) == []
    assert S.run_problems(rec.iloc[1:], dest, ms, ks)
    assert S.run_problems(rec.assign(identity=True), dest, ms, ks)
    assert S.run_problems(rec.assign(mode="all"), dest, ms, ks)
    assert S.run_problems(rec, dest.iloc[:1], ms, ks)
