import numpy as np
import pytest

import lcb as L
import where_aim as W
from analytics_cup import params as P


def _replicates(rng: np.random.Generator, n: int, b: int, sd_est: float, sd_boot: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """Point estimates around a true value of 0 and bootstrap replicates centred at each estimate."""
    e = rng.normal(0, sd_est, n)
    return e, e[:, None] + rng.normal(0, 1, (n, b)) * np.asarray(sd_boot)[:, None]


def test_paired_lcb_is_zero_for_the_chosen_option_and_cancels_shared_error():
    rng = np.random.default_rng(1)
    shared = rng.normal(0, 1, 200)
    E = np.vstack([5 + shared, 5.1 + shared, 4 + shared + rng.normal(0, 0.01, 200)])
    Lp = L.paired_lcb(E, 0, 0.05)
    assert Lp[0] == 0.0
    assert Lp[1] == pytest.approx(0.1)
    assert L.plain_lcb(E, 0.05)[1] < 4.0


def test_decomposition_telescopes_and_where_timing_nonneg():
    rng = np.random.default_rng(2)
    for _ in range(50):
        level = np.array(["C"] * 4 + ["W"] * 20 + ["T"] * 30 + ["X"] * 60)
        Lp = rng.normal(0, 1, len(level))
        Lp[0] = 0.0
        for order in ("space_first", "time_first"):
            d = L.decompose(Lp, level, order)
            assert d["R"] == pytest.approx(d["R_C"] + d["R_W"] + d["R_T"])
            assert d["R_W"] >= 0 and d["R_T"] >= 0 and d["R_C"] >= 0
        s = L.shapley(Lp, level)
        assert s["R"] == pytest.approx(s["R_C"] + s["R_W"] + s["R_T"])


def test_where_reference_is_not_the_point_max():
    """Pure noise: every option is truly as good as the chosen one (true regret 0). The v1 where-term (max of point
    estimates) is positive (winner's curse); the paired LCB reference shrinks to 0 as the level becomes conservative,
    and is never negative (the chosen option bounds it)."""
    rng = np.random.default_rng(3)
    grid = (0.5, 0.2, 0.05, 0.01, 0.001)
    sims = [_replicates(rng, 60, 2000, 1.0, np.full(60, 1.0)) for _ in range(100)]
    v1 = np.array([W.where_term(float(e[1:].max()), float(e[0])) for e, _ in sims])
    ref = np.array([[L.ref_max(L.paired_lcb(E, 0, a), np.ones(60, bool))[0] for _, E in sims] for a in grid])
    assert v1.mean() > 1.0
    assert (ref >= 0).all()
    assert np.all(np.diff(ref.mean(1)) <= 0)
    assert ref[0].mean() > 1.0
    assert ref[-1].mean() < 0.1


def test_sparse_options_get_wide_bounds_and_are_not_selected():
    rng = np.random.default_rng(4)
    e = np.array([0.0, 0.5, 2.0])
    E = e[:, None] + rng.normal(0, 1, (3, 1000)) * np.array([0.05, 0.05, 3.0])[:, None]
    Lp = L.paired_lcb(E, 0, 0.05)
    _, j = L.ref_max(Lp, np.ones(3, bool))
    assert j == 1


def test_pruned_max_equals_exhaustive_under_the_learned_delta():
    rng = np.random.default_rng(5)
    for _ in range(30):
        n = 80
        e, E = _replicates(rng, n, 200, 1.0, rng.uniform(0.1, 2.0, n))
        Lp = L.paired_lcb(E, 0, 0.1)
        delta = L.learn_delta(Lp, e - e[0], 0)
        full, j = L.ref_max(Lp, np.ones(n, bool))
        pr, jp, done = L.pruned_max(e, 0, lambda rows: E[rows], 0.1, delta)
        assert pr == pytest.approx(full) and jp == j
        assert len(done) <= n


def test_alpha_root_interior_and_edges():
    assert L.alpha_root((0.5, 0.4, 0.3), (-0.2, -0.1, 0.1)) == (pytest.approx(0.35), "interior")
    assert L.alpha_root((0.5, 0.4), (0.01, 0.2)) == (0.5, "edge_low")
    assert L.alpha_root((0.5, 0.4), (-0.3, -0.2)) == (0.4, "edge_high")


def test_holm_step_down():
    r = L.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}, 0.05)
    assert r == {"a": True, "c": False, "b": False, "d": False}
    assert L.holm({"a": 0.01, "b": 0.02}, 0.05) == {"a": True, "b": True}


def test_cr2_t_and_one_sided_p():
    rng = np.random.default_rng(6)
    cl = np.repeat(np.arange(11), 50)
    x = rng.normal(0, 1, len(cl)) + rng.normal(0, 0.3, 11)[cl]
    m, se, df = L.cr2_t(x, cl)
    assert df == 10 and se > 0
    assert L.one_sided_p(1.0, 0.1, 10) < 1e-4
    d, se2, df2, p = L.diff_of_means_p(x + 1, cl, x, cl)
    assert d == pytest.approx(1.0) and p < 0.01 and se2 > se


def test_tail_excess_and_conditional_pit_use_the_real_distribution():
    rng = np.random.default_rng(7)
    real = rng.normal(0, 1, 20000)
    assert abs(L.tail_excess(rng.normal(0, 1, 20000), real, 0.05).mean()) < 0.01
    assert L.tail_excess(rng.normal(1.5, 1, 20000), real, 0.05).mean() > 0.2
    w, rw = rng.uniform(0, 10, 5000), rng.uniform(0, 10, 50000)
    rv = rw * rng.uniform(0, 1, 50000)
    v = w * rng.uniform(0, 1, 5000)
    pit = L.conditional_pit(v, w, rv, rw, np.quantile(rw, [0.2, 0.4, 0.6, 0.8]))
    assert abs(np.mean(pit < 0.05) - 0.05) < 0.03


def test_k1_detects_an_informative_placement_and_is_null_on_a_blind_one():
    rng = np.random.default_rng(8)
    n = 4000
    cl = np.repeat(np.arange(11), n // 11 + 1)[:n]
    p_ref = rng.uniform(0.3, 0.9, n)
    p_ch = np.clip(p_ref + rng.normal(0, 0.15, n), 0.02, 0.98)
    c2, lo, hi, p = L.k1_gap(rng.uniform(0, 1, n) < p_ch, p_ref, p_ch, cl)
    assert lo > 0 and p < 0.01
    c2, lo, hi, p = L.k1_gap(rng.uniform(0, 1, n) < p_ref, p_ref, p_ch, cl)
    assert lo < 0 < hi


def test_akm_median_unbiased_and_hybrid_coverage():
    rng = np.random.default_rng(9)
    K, sims = 6, 400
    theta = np.array([0.0, 0.2, 0.4, 0.5, 0.5, 0.6])
    S = 0.3 ** 2 * (0.5 * np.eye(K) + 0.5)
    C = np.linalg.cholesky(S)
    above, cover = 0, 0
    for s in range(sims):
        y = theta + C @ rng.standard_normal(K)
        r = L.akm_winner(y, S, 0.05, 0.1, 2000, s, P.WW3_AKM_MAX_FLOATS.value)
        t = theta[r["winner"]]
        above += r["median_unbiased"] >= t
        cover += r["hybrid_lb"] <= t
        assert r["hybrid_lb"] >= r["proj_lb"] - 1e-12
    assert abs(above / sims - 0.5) < 0.08
    assert cover / sims >= 0.92


def test_learn_delta_ignores_the_chosen_option():
    Lp = np.array([0.0, -0.2, -0.1])
    gap = np.zeros(3)
    assert L.learn_delta(Lp, gap, 0) == pytest.approx(-0.1)
    with pytest.raises(ValueError):
        L.learn_delta(np.zeros(1), np.zeros(1), 0)


def test_akm_projection_chunks_reproduce_one_draw():
    rng = np.random.default_rng(10)
    X = rng.normal(0, 1, (40, 5))
    S = X @ X.T / 5
    one = L.akm_projection_c(S, 0.05, 3000, 3, 10 ** 9)
    assert L.akm_projection_c(S, 0.05, 3000, 3, 40 * 7) == pytest.approx(one)
    assert L.akm_projection_c(S, 0.05, 3000, 3, 1) == pytest.approx(one)
