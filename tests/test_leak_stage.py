import numpy as np
import pandas as pd
import pytest

import run_all
import step3v9_leak as L
from analytics_cup import frames
from analytics_cup import params as P


def test_lagged_state_extrapolates_at_constant_velocity_within_the_period():
    xy = np.zeros((10, 2, 2), np.float32)
    xy[:, 0, 0] = np.arange(10)
    v = np.zeros((10, 2, 2))
    v[:, 0, 0] = P.TRACKING_FPS.value
    period = np.array([1.0] * 6 + [2.0] * 4)
    st = L.lagged(xy, v, period, 5, 2, np.array([0, 1]))
    assert st[0] == pytest.approx([3 + 2, 0, P.TRACKING_FPS.value, 0])
    assert np.isnan(L.lagged(xy, v, period, 7, 2, np.array([0]))).all()
    assert np.isnan(L.lagged(xy, v, period, 1, 2, np.array([0]))).all()


def states_and_table():
    S = pd.DataFrame({"match_id": 1, "event_id": "e", "player_id": [1, 2, 3],
                      "x_l4": [10.0, np.nan, 30.0], "y_l4": [1.0, 2.0, 3.0], "vx_l4": [0.5, 0.5, 0.5],
                      "vy_l4": [0.0, 0.0, 0.0]})
    t = pd.DataFrame({"match_id": 1, "event_id": "e", "player_id": [1, 2, 3, 4], "is_passer": [True, False, False, False],
                      "x": np.float32([0, 0, 0, 0]), "y": np.float32([0, 0, 0, 0]), "vx": [0.0] * 4, "vy": [0.0] * 4,
                      "dist": [0.0] * 4, "angle": [0.0] * 4})
    return S, t


def test_replace_state_keeps_players_without_a_finite_lagged_state():
    S, t = states_and_table()
    new, rows, share = L.replace_state(t, S, "lag4")
    assert share == pytest.approx(2 / 3)
    assert sorted(rows) == [0, 2]
    assert new["x"].tolist() == [10.0, 0.0, 30.0, 0.0] and new["vx"].tolist() == [0.5, 0.0, 0.5, 0.0]
    assert new["x"].dtype == np.float64 and t["x"].dtype == np.float32


def test_option_geometry_measures_every_option_from_the_variant_passer():
    S, t = states_and_table()
    pl, _, _ = L.replace_state(t, S, "lag4")
    op, _, _ = L.replace_state(t.drop(columns="is_passer"), S, "lag4")
    g = L.option_geometry(op, pl, 1)
    assert g.loc[2, "dist"] == pytest.approx(np.hypot(20.0, 2.0))
    assert g.loc[2, "angle"] == pytest.approx(np.degrees(np.arctan2(2.0, 20.0)))
    assert g.loc[1, "dist"] == pytest.approx(np.hypot(10.0, 1.0))
    assert g.loc[1, "angle"] == pytest.approx(np.degrees(np.arctan2(-1.0, -10.0)))


def test_cache_overlay_redirects_only_the_named_files(tmp_path):
    class Mod:
        CACHE = frames.V5CachePath(tmp_path)
    alt = tmp_path / "alt.parquet"
    with L.cache_overlay(Mod, {"step1c_players.parquet": alt}):
        assert Mod.CACHE / "step1_players.parquet" == alt
        assert Mod.CACHE / "step1_passes.parquet" == tmp_path / "step1c_passes.parquet"
    assert Mod.CACHE / "step1_players.parquet" == tmp_path / "step1c_players.parquet"


def test_per_pass_excess_and_d_shift():
    d = pd.DataFrame({"match_id": 1, "event_id": "e", "player_id": [1, 2, 3], "is_receiver": [True, False, False],
                      "f": 1.0, "V_success": [0.1, 0.2, 0.3], "V_loss_dest": -0.1, "V_feas": 0.0,
                      "pi": [0.5, 0.25, 0.25], "det0": [True, True, False], "D_ev": 0.0,
                      "is_option": [True, True, False], "p_base": [0.5, 0.5, 0.5], "p_lag4": [0.6, 0.45, 0.55]})
    T = L.per_pass(d, "lag4").iloc[0]
    assert T["dP_ch"] == pytest.approx(0.1) and T["dP_un"] == pytest.approx(0.0)
    assert T["excess"] == pytest.approx(0.1)
    assert T["excess_opt"] == pytest.approx(0.1 + 0.05)
    ev_b = 0.5 * np.array([0.1, 0.2, 0.3]) - 0.5 * 0.1
    ev_v = np.array([0.6, 0.45, 0.55]) * np.array([0.1, 0.2, 0.3]) - np.array([0.4, 0.55, 0.45]) * 0.1
    w = np.array([0.5, 0.25, 0.25])
    assert T["dD"] == pytest.approx((ev_v[0] - w @ ev_v) - (ev_b[0] - w @ ev_b))
    assert bool(T["det"])


def test_bootstrap_interval_covers_the_mean():
    x = np.random.default_rng(0).normal(0.004, 0.02, 2000)
    lo, hi = L.boot_ci(x, 500, np.random.default_rng(1), 0.95)
    assert lo < x.mean() < hi and hi - lo == pytest.approx(2 * 1.96 * 0.02 / np.sqrt(2000), rel=0.15)


def test_leak_stage_runs_after_every_result_stage_and_declares_its_outputs():
    names = [s for s, _ in run_all.STAGES]
    assert names[-2:] == ["leak", "bundle"]
    outs = [o for _, cmds in run_all.STAGES if _ == "leak" for c in cmds for o in c["outs"]]
    assert {"step3v9_leak_summary.csv", "step3v9_leak_p.parquet"} <= {o.rsplit("/", 1)[-1] for o in outs}
    assert set(P.LEAK_MATCHES.value) <= set(P.FAST_MATCHES.value)


def test_summary_of_a_subset_with_fewer_than_two_passes_is_a_row_without_estimates():
    T = pd.DataFrame({"excess": [0.1]}, index=pd.MultiIndex.from_tuples([(1, "e")], names=["match_id", "event_id"]))
    r = L.summarise(T, "lag4", "receiver extrapolated", 10, np.random.default_rng(0), 0.95)
    assert r == {"variant": "lag4", "subset": "receiver extrapolated", "n_pass": 1}
