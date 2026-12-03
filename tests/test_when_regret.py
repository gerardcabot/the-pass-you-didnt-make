import numpy as np
import pandas as pd

from analytics_cup import params as P
from analytics_cup import when_regret as WR


def path(ev, t_release_index, frames=None, key="a", cluster="1_1", match_id=1, ev_chosen=None) -> WR.PossessionPath:
    ev = np.asarray(ev, float)
    frames = np.arange(100, 100 + len(ev)) if frames is None else np.asarray(frames)
    return WR.PossessionPath(key, cluster, 7, match_id, frames, ev, int(frames[t_release_index]),
                             float(ev[t_release_index] - 0.01 if ev_chosen is None else ev_chosen))


def test_total_regret_is_timing_plus_choice_at_k0():
    rng = np.random.default_rng(0)
    for i in range(20):
        p = path(rng.normal(size=int(rng.integers(1, 15))), 0, ev_chosen=float(rng.normal()))
        p = path(p.ev, int(rng.integers(len(p.ev))), ev_chosen=float(rng.normal()))
        assert abs(WR.total_regret(p) - (WR.timing_regret(p, 0) + WR.choice_regret(p))) < 1e-15


def test_timing_regret_is_zero_at_the_best_frame_and_falls_with_k():
    p = path([0.0, 0.1, 0.5, 0.2, 0.1, 0.0], 5)
    r = [WR.timing_regret(p, k) for k in range(6)]
    assert r[0] == 0.5 and r == sorted(r, reverse=True) and r[5] == 0.0
    assert WR.timing_regret(path([0.3], 0), 4) == 0.0


def test_release_tolerance_uses_frame_numbers_across_gaps():
    p = path([0.0, 0.9, 0.1], 2, frames=[10, 12, 20])
    assert WR.timing_regret(p, 4) == 0.9 - 0.1
    assert WR.timing_regret(p, 8) == 0.0


def test_random_release_regret_is_the_exact_mean_over_frames():
    p = path([0.0, 0.4, 0.1, 0.2], 3)
    manual = np.mean([WR.timing_regret(p, 1, float(f)) for f in p.frames])
    assert WR.random_release_regret(p, 1) == manual
    best_release = path([0.0, 0.1, 0.9], 2)
    assert WR.random_release_regret(best_release, 0) > WR.timing_regret(best_release, 0) == 0.0


def test_shifted_regret_is_nan_without_a_frame_in_the_window():
    p = path([0.1, 0.2, 0.3], 2)
    assert np.isnan(WR.shifted_regret(p, 0, 10))
    assert WR.shifted_regret(p, 0, -1) == 0.3 - 0.2


def test_subset_keeps_the_release_frame():
    p = path([0.1, 0.2, 0.3, 0.4, 0.5], 3)
    s = p.subset(np.array([True, False, True, False, True]))
    assert p.t_release in s.frames and s.n == 4


def test_build_paths_clusters_by_match_and_period_and_drops_unscored_releases():
    rel = pd.DataFrame({"possession": ["a", "a", "b", "b"], "match_id": 5, "period": [1, 1, 2, 2], "passer_id": 9,
                        "frame": [10, 11, 20, 21], "t_release": [11, 11, 22, 22], "ev_best": [0.1, 0.2, 0.3, 0.1],
                        "ev_chosen": [0.0, 0.15, 0.0, 0.0]})
    ps = WR.build_paths(rel)
    assert [p.key for p in ps] == ["5:a"] and ps[0].cluster == "5_1" and ps[0].ev_chosen == 0.15


def test_learned_bandwidth_is_the_largest_for_pure_noise_and_smaller_for_structure():
    rng = np.random.default_rng(1)
    frames = np.arange(40)
    structured = [path(np.sin(frames / 3) + rng.normal(0, 0.2, 40), 5, frames=frames, key=str(i)) for i in range(15)]
    noise = [path(rng.normal(0, 1, 40), 5, frames=frames, key=str(i)) for i in range(15)]
    assert WR.learn_bandwidth(noise) == max(P.WHEN_SMOOTH_BANDWIDTHS.value)
    assert WR.learn_bandwidth(structured) < max(P.WHEN_SMOOTH_BANDWIDTHS.value)


def test_block_length_is_one_for_white_noise_and_longer_for_persistent_noise():
    rng = np.random.default_rng(2)
    frames = np.arange(60)
    white = {str(i): (frames, rng.normal(size=60)) for i in range(40)}
    ar = {}
    for i in range(40):
        x = np.zeros(60)
        for t in range(1, 60):
            x[t] = 0.8 * x[t - 1] + rng.normal()
        ar[str(i)] = (frames, x)
    assert WR.learn_block_length(white) == 1
    assert WR.learn_block_length(ar) > 3


def test_block_noise_draws_consecutive_residuals_of_the_pool():
    pool = [np.arange(10.0), np.arange(100.0, 110.0)]
    n = WR.block_noise(7, pool, 3, 5, np.random.default_rng(0))
    assert n.shape == (5, 7)
    for row in n:
        for i in (0, 3):
            assert np.allclose(np.diff(row[i:i + 3]), 1.0)


def test_noise_null_is_zero_without_noise_and_grows_with_the_scale():
    rng = np.random.default_rng(3)
    p = path(np.sin(np.linspace(0, 3, 20)), 3)
    assert WR.null_regret(p, 2.0, 1, [np.zeros(10)], 1.0, 4, 50, rng)[0] == 0.0
    pool = [np.random.default_rng(4).normal(0, 0.1, 30)]
    m1 = WR.null_regret(p, 2.0, 1, pool, 1.0, 0, 400, np.random.default_rng(5))[0]
    m2 = WR.null_regret(p, 2.0, 1, pool, 2.0, 0, 400, np.random.default_rng(5))[0]
    assert 0 < m1 < m2
    assert WR.null_regret(path([0.1, 0.2], 1), 2.0, 1, pool, 1.0, 4, 10, rng) == (0.0, 0.0)


def test_cluster_weights_resample_whole_clusters():
    clusters = np.array(["a", "a", "b", "c", "c", "c"])
    w = WR.cluster_weights(clusters, 50, 0)
    assert w.shape == (50, 6)
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 3] == w[:, 4]).all() and (w[:, 3] == w[:, 5]).all()
    assert ((w[:, 0] + w[:, 2] + w[:, 3]) == 3).all()


def test_cluster_bootstrap_is_wider_than_the_possession_bootstrap_when_clusters_differ():
    rng = np.random.default_rng(6)
    clusters = np.repeat(np.arange(8), 50)
    x = rng.normal(0, 1.0, 8)[clusters] + rng.normal(0, 0.1, 400)
    iv = WR.bootstrap_intervals(x, clusters.astype(str))
    assert iv["cluster"].hi - iv["cluster"].lo > 3 * (iv["possession"].hi - iv["possession"].lo)
    assert iv["possession"].lo < iv["possession"].estimate < iv["possession"].hi


def test_w2_passes_for_a_timing_aware_passer_and_fails_for_a_timing_blind_one():
    rng = np.random.default_rng(7)
    aware = [path(rng.normal(size=10), 0, key=str(i), cluster=str(i % 4)) for i in range(80)]
    aware = [path(p.ev, int(np.argmax(p.ev)), key=p.key, cluster=p.cluster) for p in aware]
    blind = [path(p.ev, int(rng.integers(10)), key=p.key, cluster=p.cluster) for p in aware]
    assert WR.w2(aware, 0)["pass"] and not WR.w2(blind, 0)["pass"]


def test_calibration_slope_is_one_for_calibrated_probabilities():
    rng = np.random.default_rng(8)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    s = WR.weighted_calibration_slope(p, y, np.ones((1, p.size)))[0]
    assert abs(s - 1) < 0.05
    over = 1 / (1 + np.exp(-2.0 * WR.logit(p)))
    assert WR.weighted_calibration_slope(over, y, np.ones((1, p.size)))[0] < 0.7


def test_w4a_contains_zero_when_calibration_does_not_depend_on_hold_time():
    rng = np.random.default_rng(9)
    n = 3000
    p = rng.uniform(0.1, 0.9, n)
    y = (rng.uniform(size=n) < p).astype(float)
    r = WR.w4a(p, y, rng.uniform(0, 5, n), np.repeat(np.arange(30), 100).astype(str))
    assert r["pass"] and len(r["table"]) == 5


def test_support_limits_come_from_the_other_matches():
    f = pd.DataFrame({"match_id": [1] * 100 + [2] * 100, "x": list(range(100)) + list(range(1000, 1100))})
    lo, hi = WR.support_limits(f, 1)
    assert lo["x"] >= 1000
    flags = WR.out_of_support(pd.DataFrame({"x": [10.0, 1050.0]}), lo, hi)
    assert flags.tolist() == [True, False]


def test_w6_is_not_estimable_with_few_passers_and_positive_for_persistent_passers():
    rng = np.random.default_rng(10)
    few = pd.DataFrame({"passer_id": 1, "n_frames": 5, "r_t": rng.normal(size=10)})
    assert not WR.w6(few)["estimable"]
    rows = []
    for pid in range(40):
        rows += [{"passer_id": pid, "n_frames": 5, "r_t": pid / 10 + rng.normal(0, 0.3)} for _ in range(12)]
    r = WR.w6(pd.DataFrame(rows))
    assert r["estimable"] and r["pass"] and r["reliability"] > 0.5


def test_nw_compare_passes_for_identical_paths_and_fails_for_shifted_argmax():
    rng = np.random.default_rng(11)
    ps = [path(rng.normal(size=12), 3, key=str(i)) for i in range(60)]
    assert WR.nw_compare(ps, ps, 4)["pass"]
    moved = [path(np.roll(p.ev, 5), 3, key=p.key) for p in ps]
    assert not WR.nw_compare(ps, moved, 4)["pass"]


def test_nw_compare_frame_tolerance_accepts_argmax_one_frame_away_only_when_allowed():
    rng = np.random.default_rng(12)
    ps = [path(rng.normal(size=12), 3, key=str(i)) for i in range(60)]
    near = [path(np.roll(p.ev, 1), 3, key=p.key) for p in ps]
    within = WR.nw_compare(ps, near, 4, frame_tolerance=1)
    exact = WR.nw_compare(ps, near, 4, frame_tolerance=0)
    assert within["argmax_matched"] > exact["argmax_matched"]
    assert exact["argmax_matched"] == exact["argmax_identical"]
    assert within["argmax_matched"] == within["argmax_within_1"]


def test_frame_subsample_counts_from_t0_and_keeps_the_release():
    p = path(np.arange(9.0), 3)
    s = WR.frame_subsample([p], 2, {"a": 100})[0]
    assert s.frames.tolist() == [100, 102, 103, 104, 106, 108]


def test_possessions_with_the_same_event_id_in_two_matches_stay_separate():
    rel = pd.DataFrame({"possession": ["8_1"] * 4, "match_id": [1, 1, 2, 2], "period": 1, "passer_id": 9,
                        "frame": [10, 11, 500, 501], "t_release": [11, 11, 501, 501], "ev_best": [0.1, 0.2, 0.3, 0.1],
                        "ev_chosen": [0.0, 0.15, 0.0, 0.05]})
    ps = WR.build_paths(rel)
    assert sorted(p.match_id for p in ps) == [1, 2] and len({p.key for p in ps}) == 2
    assert {p.match_id: p.t_release for p in ps} == {1: 11, 2: 501}


def test_nw_compare_pairs_possessions_by_match_and_event_id():
    rel = pd.DataFrame({"possession": ["8_1"] * 4, "match_id": [1, 1, 2, 2], "period": 1, "passer_id": 9,
                        "frame": [10, 11, 10, 11], "t_release": 11, "ev_best": [0.9, 0.1, 0.1, 0.9],
                        "ev_chosen": 0.0})
    full = WR.build_paths(rel)
    swapped = WR.build_paths(rel.assign(ev_best=[0.1, 0.9, 0.9, 0.1]))
    r = WR.nw_compare(full, swapped, 0)
    assert r["n"] == 2 and r["argmax_identical"] == 0.0
    assert WR.nw_compare(full, full, 0)["argmax_identical"] == 1.0


def test_leave_one_out_residuals_keep_the_full_size_of_an_isolated_spike():
    frames = np.arange(30)
    ev = np.zeros(30)
    ev[15] = 1.0
    loo = WR.loo_residuals(frames, ev, 0.5)
    in_sample = ev - WR.smooth_path(frames, ev, 0.5)
    assert abs(loo[15] - 1.0) < 1e-12
    assert in_sample[15] < 0.85


def test_residual_series_uses_leave_one_out_residuals_by_default():
    rng = np.random.default_rng(13)
    p = path(rng.normal(0, 1, 25), 5)
    got = WR.residual_series([p], 0.5)[p.key][1]
    assert np.allclose(got, WR.loo_residuals(p.frames, p.ev, 0.5))
    old = WR.residual_series([p], 0.5, leave_out=False)[p.key][1]
    assert np.abs(got).mean() > 2 * np.abs(old).mean()


def test_null_table_with_leave_one_out_residuals_is_larger_than_the_in_sample_null():
    rng = np.random.default_rng(17)
    ps = [path(np.cumsum(rng.normal(0, 0.01, 20)) + rng.normal(0, 0.01, 20), 10, key=str(i), match_id=i % 2)
          for i in range(40)]
    loo = WR.null_table(ps, 2, scales=(1.0,), draws=50)
    old = WR.null_table(ps, 2, scales=(1.0,), draws=50, leave_out=False)
    assert loo["null_x1"].mean() > old["null_x1"].mean()
    assert (loo["r_t"] == old["r_t"]).all()


def test_residual_series_drops_frames_without_neighbours():
    p = path([0.1, 0.2, 0.3, 0.9], 1, frames=[10, 11, 12, 200])
    f, r = WR.residual_series([p], 0.5)[p.key]
    assert f.tolist() == [10, 11, 12] and np.isfinite(r).all()


def test_logistic_loglik_matches_a_direct_newton_fit_row_by_row():
    import statsmodels.api as sm
    rng = np.random.default_rng(14)
    x = np.column_stack([np.ones(800), rng.normal(size=800), rng.integers(0, 2, 800)])
    Y = (rng.uniform(size=(3, 800)) < 1 / (1 + np.exp(-(0.3 + 0.8 * x[:, 1])))).astype(float)
    got = WR.logistic_loglik(x, Y)
    want = [sm.GLM(y, x, family=sm.families.Binomial()).fit().llf for y in Y]
    assert np.allclose(got, want, atol=1e-6)


def hold_data(n: int, stratum0_slope: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n)
    hold = rng.uniform(0, 5, n)
    true_logit = np.where(hold < 1, stratum0_slope, 1.0) * WR.logit(p)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-true_logit))).astype(float)
    return p, y, hold


def test_w4a_joint_passes_when_calibration_does_not_depend_on_hold_time():
    p, y, hold = hold_data(3000, 1.0, 15)
    r = WR.w4a_joint(p, y, hold, sims=200, seed=1)
    assert r["pass"] and r["p_value"] > 0.05 and len(r["table"]) == P.WHEN_HOLD_STRATA.value


def test_w4a_joint_fails_when_one_hold_stratum_is_miscalibrated():
    p, y, hold = hold_data(3000, 0.3, 16)
    r = WR.w4a_joint(p, y, hold, sims=200, seed=1)
    assert not r["pass"] and r["p_value"] < 0.05


def test_w4a_joint_has_its_nominal_size_under_a_calibrated_null():
    passes = [WR.w4a_joint(*hold_data(1500, 1.0, 100 + i), sims=100, seed=i)["pass"] for i in range(40)]
    assert np.mean(passes) >= 0.85


def test_time_block_clusters_split_by_period_and_block_length():
    period = np.array([1, 1, 1, 2, 2])
    frame = np.array([0, 2999, 3000, 0, 2999])
    lab = WR.time_block_clusters(period, frame, 3000)
    assert lab[0] == lab[1] != lab[2]
    assert lab[3] == lab[4] != lab[0]


def test_cluster_t_interval_with_one_unit_per_cluster_is_the_classic_t_interval():
    from scipy import stats
    x = np.array([0.3, -0.1, 0.8, 0.2, 0.5, -0.4])
    iv = WR.cluster_t_interval(x, np.arange(6).astype(str))
    half = stats.t.ppf(0.975, 5) * x.std(ddof=1) / np.sqrt(6)
    assert abs(iv.estimate - x.mean()) < 1e-15
    assert abs(iv.lo - (x.mean() - half)) < 1e-12 and abs(iv.hi - (x.mean() + half)) < 1e-12


def test_cluster_t_interval_covers_about_95_percent_with_8_unequal_clusters():
    rng = np.random.default_rng(18)
    sizes = np.array([300, 450, 380, 520, 410, 290, 470, 400])
    clusters = np.repeat(np.arange(8), sizes).astype(str)
    hits = 0
    for _ in range(600):
        x = np.repeat(rng.normal(0, 0.5, 8), sizes) + rng.normal(0, 1.0, sizes.sum())
        iv = WR.cluster_t_interval(x, clusters)
        hits += iv.lo <= 0 <= iv.hi
    assert 0.92 <= hits / 600 <= 0.98


def test_cluster_t_interval_ignores_non_finite_values():
    x = np.array([0.1, np.nan, 0.3, 0.2, np.inf, 0.4])
    iv = WR.cluster_t_interval(x, np.array(["a", "a", "b", "b", "c", "c"]))
    assert np.isfinite([iv.estimate, iv.lo, iv.hi]).all() and abs(iv.estimate - 0.25) < 1e-15


def test_bootstrap_intervals_gate_on_the_cluster_t_interval():
    rng = np.random.default_rng(19)
    clusters = np.repeat(np.arange(8), 40).astype(str)
    x = rng.normal(size=320)
    iv = WR.bootstrap_intervals(x, clusters)
    assert iv["cluster"] == WR.cluster_t_interval(x, clusters)
    assert {"cluster", "cluster_bootstrap", "possession"} <= set(iv)


def test_coarse_constants_keep_h_and_rescale_block_and_pool_to_the_step():
    cons = {1: dict(h=0.5, block=5, pool=[np.arange(10.0)])}
    c = WR.coarse_constants(cons, 2)
    assert c[1]["h"] == 0.5 and c[1]["block"] == 3 and c[1]["pool"][0].tolist() == [0.0, 2.0, 4.0, 6.0, 8.0]


def four_frame_paths(n: int, seed: int) -> list[WR.PossessionPath]:
    rng = np.random.default_rng(seed)
    return [path(np.linspace(0, 1, 4) * rng.normal() + rng.normal(0, 0.05, 4), 3, key=str(i), cluster=str(i % 8),
                 match_id=i % 4) for i in range(n)]


def test_nw_population_compares_the_same_estimand_on_short_paths():
    ps = four_frame_paths(800, 20)
    coarse = WR.frame_subsample(ps, 2, {p.key: int(p.frames[0]) for p in ps})
    r = WR.nw_population(ps, coarse, 1, 2, draws=40)
    assert r["n"] == 800 and r["null_full"] > 0.005 and r["null_coarse"] > 0.005
    assert r["pass"]
    assert abs(r["w1_coarse"] - r["w1_full"].estimate) < 0.5 * (r["w1_full"].hi - r["w1_full"].lo)


def test_nw_population_uses_only_possessions_estimable_in_both():
    ps = four_frame_paths(40, 21) + [path([0.1, 0.9, 0.2], 2, key="short", cluster="0", match_id=0)]
    coarse = WR.frame_subsample(ps, 2, {p.key: int(p.frames[0]) for p in ps})
    assert WR.nw_population(ps, coarse, 1, 2, draws=10)["n"] == 40


def test_inside_is_true_only_within_the_bounds():
    iv = WR.Interval(1.0, 0.5, 1.5)
    assert WR.inside(1.2, iv) and WR.inside(0.5, iv) and not WR.inside(1.6, iv) and not WR.inside(np.nan, iv)
