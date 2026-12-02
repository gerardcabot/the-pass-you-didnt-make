import numpy as np
import pandas as pd

import where_aim as W


def sigma_fn(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.full_like(T, 1.5, dtype=float), np.full_like(T, 1.0, dtype=float)


def lattice() -> W.Lattice:
    return W.make_lattice((0.0, 0.0), (1.0, 0.0), np.array([0.0, 30.0]), np.array([-10.0, 10.0]), 0.5, 6.0, 20000)[0]


def test_kernel_weights_sum_to_one_and_constant_surface_is_constant():
    lat = lattice()
    k = W.Kernel(1.0, sigma_fn, 7)
    assert abs(k.gw.sum() - 1.0) < 1e-12
    surf = W.Surface(lat, dict(EV=np.full(lat.shape, 0.37)))
    al, cr = np.array([5.0, 20.0]), np.array([0.0, 3.0])
    out = W.kernel_average(surf, k, al, cr, np.array([1.0, 2.0]), ("EV",), 2000)
    assert np.allclose(out["EV"], 0.37)


def test_kernel_average_of_linear_surface_is_value_at_aim():
    lat = lattice()
    a, _ = np.meshgrid(lat.al_ax, lat.cr_ax, indexing="ij")
    surf = W.Surface(lat, dict(EV=0.01 * a))
    k = W.Kernel(0.5, sigma_fn, 7)
    out = W.kernel_average(surf, k, np.array([10.0]), np.array([0.0]), np.array([1.0]), ("EV",), 2000)
    assert abs(out["EV"][0] - 0.1) < 1e-9


def test_batches_do_not_change_result():
    lat = lattice()
    a, c = np.meshgrid(lat.al_ax, lat.cr_ax, indexing="ij")
    surf = W.Surface(lat, dict(EV=np.sin(a / 3) * np.cos(c / 2)))
    k = W.Kernel(1.0, sigma_fn, 7)
    rng = np.random.default_rng(0)
    al, cr = rng.uniform(0, 30, 300), rng.uniform(-8, 8, 300)
    T = np.ones(300)
    one = W.kernel_average(surf, k, al, cr, T, ("EV",), 100000)["EV"]
    many = W.kernel_average(surf, k, al, cr, T, ("EV",), 100)["EV"]
    assert np.allclose(one, many)


def test_edge_mask_and_feasible_region():
    f = np.zeros((7, 7), bool)
    f[2:5, 2:5] = True
    e = W.edge_mask(f)
    assert e.sum() == 8 and not e[3, 3]
    reach = np.ones((2, 2), bool)
    p_rec = np.array([[0.5, 1e-6], [0.5, 0.5]])
    p_oth = np.array([[0.1, 0.0], [0.9, 0.1]])
    late = np.array([[0.0, 0.0], [0.0, 5.0]])
    assert W.feasible_region(reach, p_rec, p_oth, 1e-4).tolist() == [[True, False], [False, True]]
    assert W.feasible_region(reach, p_rec, p_oth, 1e-4, late, 1.0).tolist() == [[True, False], [False, False]]


def test_lateness_and_lomo_threshold_leave_the_match_out():
    late = W.receiver_lateness(0.3, 5.0, 0.0, 0.0, 10.0, 0.0, np.array([13.0]), np.array([0.0]), np.array([1.0]))
    assert abs(late[0] - (0.3 + 10.0 / 5.0 - 1.0)) < 1e-12
    v = np.r_[np.zeros(50), np.full(50, 100.0)]
    m = np.r_[np.ones(50), np.full(50, 2)]
    q = W.lomo_quantiles(v, m, 0.99)
    assert q[1] == 100.0 and q[2] == 0.0


def test_evaluate_aims_prefers_high_value_inside_feasible_region():
    lat = lattice()
    a, c = np.meshgrid(lat.al_ax, lat.cr_ax, indexing="ij")
    ev = np.where(np.abs(c) < 1, a / 30.0, 0.0)
    ones = np.ones(lat.shape)
    p_rec = np.where(a < 20, 0.5, 0.0)
    out = W.evaluate_aims(lat, ev, ones * 0.5, p_rec, np.zeros(lat.shape), ones.astype(bool), ones, np.zeros(lat.shape),
                          dict(mid=W.Kernel(0.7, sigma_fn, 7)), 1e-4, None, 2000)
    assert out["status"] == "ok" and out["mid_aim_x"] < 20.5 and out["mid_aim_x"] > 10
    assert W.where_term(out["mid_ev_aim"], 0.2) == out["mid_ev_aim"] - 0.2


def test_batch_files_are_keyed_by_match_and_event_and_written_atomically(tmp_path):
    p1 = W.batch_path(tmp_path, 111, "8_595", None, 0)
    p2 = W.batch_path(tmp_path, 222, "8_595", None, 0)
    assert p1 != p2 and W.pass_key(111, "8_595") != W.pass_key(222, "8_595")
    W.atomic_write_parquet(pd.DataFrame(dict(match_id=[111], event_id=["8_595"], v=[1.0])), p1)
    W.atomic_write_parquet(pd.DataFrame(dict(match_id=[222], event_id=["8_595"], v=[2.0])), p2)
    assert p1.exists() and p2.exists() and not list(tmp_path.glob("*.tmp"))
    assert pd.read_parquet(p1)["v"].iloc[0] == 1.0 and pd.read_parquet(p2)["v"].iloc[0] == 2.0


def test_logistic_slope_recovers_calibrated_and_overconfident_p():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    assert abs(W.logistic_slope(p, y) - 1.0) < 0.06
    z = np.log(p / (1 - p))
    over = 1 / (1 + np.exp(-2 * z))
    assert W.logistic_slope(over, y) < 0.6


def test_cluster_bootstrap_resamples_whole_clusters():
    x = np.r_[np.zeros(50), np.ones(50)]
    cl = np.r_[np.zeros(50), np.ones(50)]
    est, lo, hi = W.cluster_bootstrap(lambda i: float(x[i].mean()), cl, 500, 0)
    assert est == 0.5 and lo == 0.0 and hi == 1.0


def test_split_half_reliability_high_for_stable_passers_nan_when_few():
    rng = np.random.default_rng(2)
    pas = np.repeat(np.arange(40), 12)
    v = np.repeat(rng.normal(size=40), 12) + 0.1 * rng.normal(size=480)
    assert W.split_half_reliability(pas, v, 0, 6, 30) > 0.9
    assert np.isnan(W.split_half_reliability(pas[:120], v[:120], 0, 6, 30))
