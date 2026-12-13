import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import step3v4_pass_success as v4
import where_aim as W

ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ENV, BUNDLE_ENV = "AC_WHERE_SCRATCH", "AC_WHERE_BUNDLE"
QTH = {tr: dict(kappa=0.4, a_al=0.2, a_pe=-0.3, b_T=0.5, b_s=0.05, b_h=0.3, tau=0.9, omega=-1.5)
       for tr in ("ground", "lofted")}
BALLP = {"flight": {"ground": (0.44, 16.4), "lofted": (0.68, 20.5)}}


def option_frame(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(dict(x=rng.uniform(-45, 45, n), y=rng.uniform(-30, 30, n), vx=rng.normal(0, 3, n),
                             vy=rng.normal(0, 3, n), bx=rng.uniform(-40, 40, n), by=rng.uniform(-25, 25, n),
                             is_header=rng.integers(0, 2, n).astype(float), pitch_L=105.0, pitch_W=68.0))


@pytest.fixture
def ball_axes(monkeypatch: pytest.MonkeyPatch) -> None:
    def axes(x, y, vx, vy, bx, by):
        d = np.maximum(np.hypot(bx - x, by - y), 1e-9)
        return (bx - x) / d, (by - y) / d, np.hypot(vx, vy)
    monkeypatch.setattr(v4, "q_axes", axes)


def test_aim_nodes_at_the_q_centre_reproduce_the_v1_nodes(ball_axes):
    fr = option_frame(40)
    F = v4.q_inputs(fr)
    centres = {tr: v4.q_geometry(QTH[tr], F, BALLP["flight"][tr])[:3] for tr in QTH}
    a = v4.q_nodes(fr, QTH, BALLP, list(QTH))
    b = v4.q_nodes(fr, QTH, BALLP, list(QTH), centres=centres, q_scale=np.ones(len(fr)))
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_aim_kernel_scale_shrinks_node_offsets_around_the_aim(ball_axes):
    fr = option_frame(10, 1)
    ax, ay = np.full(10, 5.0), np.full(10, -3.0)
    T = {tr: BALLP["flight"][tr][0] + np.hypot(ax - fr["bx"], ay - fr["by"]).to_numpy() / BALLP["flight"][tr][1]
         for tr in QTH}
    centres = {tr: (ax, ay, T[tr]) for tr in QTH}
    one = v4.q_nodes(fr, QTH, BALLP, ["ground"], centres=centres, q_scale=np.ones(10))
    half = v4.q_nodes(fr, QTH, BALLP, ["ground"], centres=centres, q_scale=np.full(10, 0.5))
    assert np.allclose(half["tx"] - 5.0, 0.5 * (one["tx"] - 5.0))
    assert np.allclose(half["ty"] + 3.0, 0.5 * (one["ty"] + 3.0))
    assert np.allclose(np.bincount(one["opt"], one["w"]), 1.0)


def test_teammate_benchmark_ignores_offside_non_options():
    t = pd.DataFrame(dict(ev=[0.9, 0.2, 0.5, 0.7], offside=[True, False, True, False],
                          is_receiver=[False, False, True, False]))
    assert W.option_mask(t).tolist() == [False, True, True, True]
    assert W.best_option_ev(t["ev"].to_numpy(), W.option_mask(t)) == 0.7


def test_best_placed_receiver_does_not_depend_on_candidate_order():
    p = np.array([[0.2, 0.5, 0.5], [0.0, 0.0, 0.0], [0.3, 0.1, 0.2]])
    ids = np.array([30, 20, 10])
    j = W.best_placed(p, ids)
    assert ids[j].tolist() == [10, 10, 30]
    perm = np.array([2, 0, 1])
    jp = W.best_placed(p[:, perm], ids[perm])
    assert ids[perm][jp].tolist() == ids[j].tolist()


def test_trajectory_class_uses_the_release_prior_not_the_observed_class():
    pi, pg, pl = np.array([0.3, 0.3, 0.8]), np.array([0.5, 0.1, 0.5]), np.array([0.9, 0.5, 0.2])
    assert W.lofted_class(pi, pg, pl).tolist() == [False, True, True]
    assert np.allclose(W.mix_p(pi, pg, pl), (1 - pi) * pg + pi * pl)


def test_feasibility_of_the_real_destination_is_the_lattice_rule():
    X, Y = np.array([0.0, 60.0, 10.0, 10.0, 10.0]), np.array([0.0, 0.0, 0.0, 0.0, 40.0])
    p, late = np.array([0.5, 0.5, 1e-6, 0.5, 0.5]), np.array([0.0, 0.0, 0.0, 9.0, 0.0])
    f = W.feasible(X, Y, p, late, bx=0.0, by=0.0, L=105.0, Wd=68.0, rmax=50.0, eps=1e-4, q_late=1.0)
    assert f.tolist() == [True, False, False, False, False]
    off = W.feasible(X, Y, p, late, bx=0.0, by=0.0, L=105.0, Wd=68.0, rmax=50.0, eps=1e-4, q_late=None)
    assert off.tolist() == [True, False, False, True, False]


def test_edge_mask():
    f = np.zeros((7, 7), bool)
    f[2:5, 2:5] = True
    e = W.edge_mask(f)
    assert e.sum() == 8 and not e[3, 3]


def test_lateness_and_lomo_threshold_leave_the_match_out():
    late = W.receiver_lateness(0.3, 5.0, 0.0, 0.0, 10.0, 0.0, np.array([13.0]), np.array([0.0]), np.array([1.0]))
    assert abs(late[0] - (0.3 + 10.0 / 5.0 - 1.0)) < 1e-12
    v = np.r_[np.zeros(50), np.full(50, 100.0)]
    m = np.r_[np.ones(50), np.full(50, 2)]
    q = W.lomo_quantiles(v, m, 0.99)
    assert q[1] == 100.0 and q[2] == 0.0
    assert W.where_term(0.3, 0.2) == 0.3 - 0.2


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


@pytest.mark.skipif(not (os.environ.get(SCRATCH_ENV) and os.environ.get(BUNDLE_ENV)),
                    reason=f"{SCRATCH_ENV} (a COPY of <run>/mode2_raw/<match>) and {BUNDLE_ENV} (<run>/cache/model_bundle) not set")
def test_aims_at_teammate_destinations_reproduce_the_v1_option_ev(tmp_path):
    s = Path(os.environ[SCRATCH_ENV])
    env = dict(os.environ, OUTPUT_DIR=str(s / "outputs"), CACHE_DIR=str(s / "outputs" / "cache"),
               OPENDATA_DIR=str(s / "opendata"), POSE_DERIVED_DIR=str(s / "outputs" / "cache" / "pose_derived"),
               PYTHONPATH=os.pathsep.join(str(ROOT / d) for d in ("pipeline/lib", "pipeline", "src")))
    subprocess.run([sys.executable, str(ROOT / "pipeline" / "where_pretest.py"), "--stage", "accept", "--out", str(tmp_path),
                    "--bundle", os.environ[BUNDLE_ENV], "--limit", "20", "--chunk", "64"], env=env, check=True, cwd=ROOT)
    d = pd.concat([pd.read_parquet(p) for p in (tmp_path / "accept").glob("*.parquet")])
    assert len(d) >= 100
    assert float(d["d_ev"].abs().max()) < 1e-9


def test_k5_counts_passes_without_a_feasible_aim_as_failures():
    import where_pretest as WP
    d = pd.DataFrame(dict(match_id=[1, 1, 2, 2], off_status=["ok", "no_feasible", "ok", "ok"],
                          D_feas_on=[True, False, True, True], D_feas_off=[True, False, True, True],
                          D_best_placed=[True, False, True, True]))
    rows = {r[0]: r for r in WP.k5_rows(d, 0)}
    assert rows["K5_D_feasible_on"][2] == 0.75 and rows["K5_D_feasible_on"][5] == 4
    assert rows["K5_n_passes_no_feasible_aim"][2] == 1


REAL_SLICE_CHECK = """
import os, sys
import numpy as np
import where_options as WO
M = WO.load_match(os.environ["AC_WHERE_BUNDLE"])
v3 = M.modules["v3"]
cp = WO.completed_passes(M).merge(WO.option_rows(M)[WO.KEYS].drop_duplicates(), on=WO.KEYS)
row = cp.iloc[[0]]
rows = WO.option_rows(M, row)
first = rows.iloc[[0]]
pi_v1 = v3.traj_prior_apply(M.r_fold["pim"], rows)
pi_aim = np.array([WO.release_prior(M, first, rows["x"].to_numpy()[[j]], rows["y"].to_numpy()[[j]])[0]
                   for j in range(len(rows))])
assert np.allclose(pi_aim, pi_v1, rtol=0, atol=1e-12), (pi_aim, pi_v1)
bx, by = float(first["bx"].iloc[0]), float(first["by"].iloc[0])
near = WO.release_prior(M, first, np.array([bx + 5.0, bx + 40.0]), np.array([by, by]))
assert abs(near[0] - near[1]) > 1e-6, near
X, Y = np.array([bx + 5.0, bx + 20.0, 0.0]), np.array([by, by + 8.0, 0.0])
sc = WO.screen(M, rows, X, Y)
assert set(sc) >= {"recv", "p", "late", "lofted", "pi"} and np.all((sc["p"] >= 0) & (sc["p"] <= 1))
elig = ~rows["offside"].astype(bool) | rows["is_receiver"].astype(bool)
assert set(sc["recv"]) <= set(rows.loc[elig, "player_id"])
assert np.allclose(sc["pi"], WO.release_prior(M, first, X, Y))
D = (float(row["x_rec_event"].iloc[0]), float(row["y_rec_event"].iloc[0]))
out, nodes = WO.pass_aims(M, row, D, 50.0, 3.0, {0.95: 1.5})
assert out["accept_max_abs_dev"] < 1e-9 and out["off_status"] == "ok" and len(nodes)
sD = WO.screen(M, rows, np.array([D[0]]), np.array([D[1]]))
assert out["D_praw"] == float(sD["p"][0]) and out["D_late"] == float(sD["late"][0])
k2 = WO.observed_destination_aims(M, 12, 0)
assert len(k2) and k2["p_c7_obs"].between(0, 1).all() and k2["p_c7"].between(0, 1).all()
assert (k2["p_c7_obs"] - k2["p_c7"]).abs().max() > 1e-6
print("ok")
"""


@pytest.mark.skipif(not (os.environ.get(SCRATCH_ENV) and os.environ.get(BUNDLE_ENV)),
                    reason=f"{SCRATCH_ENV} and {BUNDLE_ENV} not set")
def test_release_prior_and_screen_on_a_real_pass():
    s = Path(os.environ[SCRATCH_ENV])
    env = dict(os.environ, OUTPUT_DIR=str(s / "outputs"), CACHE_DIR=str(s / "outputs" / "cache"),
               OPENDATA_DIR=str(s / "opendata"), POSE_DERIVED_DIR=str(s / "outputs" / "cache" / "pose_derived"),
               PYTHONPATH=os.pathsep.join(str(ROOT / d) for d in ("pipeline/lib", "pipeline", "src")))
    r = subprocess.run([sys.executable, "-c", REAL_SLICE_CHECK], env=env, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]


def placebo_frame() -> pd.DataFrame:
    return pd.DataFrame(dict(match_id=[1, 1, 1, 1, 2, 2], team_id=[7, 7, 7, 8, 7, 7],
                             x_att=[10.0, 12.0, 30.0, 10.5, 10.0, 11.0], abs_y=[5.0, 7.0, 5.0, 5.0, 5.0, 4.0],
                             passer_id=[100, 101, 102, 103, 100, 104], player_id=[200, 201, 202, 203, 200, 200]))


def test_placebo_pairs_respect_match_team_tolerance_and_distinct_players():
    import where_pretest as WP
    d = placebo_frame()
    assert WP.placebo_pairs(d, 5.0, 0).tolist() == [1, 0, -1, -1, -1, -1]
    assert WP.placebo_pairs(d, 1.0, 0).tolist() == [-1] * 6
    big = pd.concat([placebo_frame().assign(passer_id=lambda t: t["passer_id"] + 10 * i,
                                            player_id=lambda t: t["player_id"] + 10 * i) for i in range(5)],
                    ignore_index=True)
    assert WP.placebo_pairs(big, 5.0, 0).tolist() == WP.placebo_pairs(big, 5.0, 0).tolist()


def test_placebo_coordinates_are_already_attack_normalised():
    import where_pretest as WP
    a, b = WP.placebo_fields(30.0, 4.0, 1.0), WP.placebo_fields(-30.0, 4.0, -1.0)
    d = pd.DataFrame([dict(match_id=1, team_id=7, passer_id=1, player_id=2, **a),
                      dict(match_id=1, team_id=7, passer_id=3, player_id=4, **b)])
    assert WP.placebo_pairs(d, 5.0, 0).tolist() == [-1, -1]
    c = WP.placebo_fields(28.0, -3.0, -1.0)
    d = pd.DataFrame([dict(match_id=1, team_id=7, passer_id=1, player_id=2, **a),
                      dict(match_id=1, team_id=7, passer_id=3, player_id=4, **c)])
    assert WP.placebo_pairs(d, 5.0, 0).tolist() == [1, 0]


def complete_run() -> tuple[pd.DataFrame, pd.DataFrame]:
    from analytics_cup import params as P
    ms = list(P.WHERE_PRETEST_MATCHES.value)
    aims = pd.DataFrame([dict(match_id=m, event_id=f"8_{i}", limit=0, n_pass_list=2, q_late=1.0 + k, rmax=50.0)
                         for k, m in enumerate(ms) for i in range(2)])
    k2a = pd.DataFrame([dict(match_id=m, event_id=f"8_{i}", limit=0, n_pass_list=3) for m in ms for i in range(3)])
    return aims, k2a


def test_summary_refuses_partial_or_smoke_runs():
    import where_pretest as WP
    aims, k2a = complete_run()
    assert WP.run_problems(aims, k2a) == []
    assert WP.run_problems(aims.iloc[:-1], k2a)
    assert WP.run_problems(aims[aims["match_id"] != aims["match_id"].iloc[0]], k2a)
    assert WP.run_problems(aims.assign(limit=np.where(np.arange(len(aims)) == 0, 3, 0)), k2a)
    assert WP.run_problems(aims.assign(rmax=np.r_[49.0, np.full(len(aims) - 1, 50.0)]), k2a)
    q = aims["q_late"].to_numpy().copy()
    q[0] += 0.1
    assert WP.run_problems(aims.assign(q_late=q), k2a)
    assert WP.run_problems(aims, k2a.iloc[:-1])
    assert WP.run_problems(aims, None)
    assert WP.run_problems(aims.drop(columns=["limit"]), k2a)


def test_k1_prime_difference_is_real_minus_placebo_and_skips_unmatched():
    import where_pretest as WP
    d = placebo_frame().assign(on_mid_where_term=[0.5, 0.2, 0.9, 0.1, 0.3, 0.4], on_mid_ev_aim=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                               ev_best_team_mid=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    j = np.array([1, 0, -1, -1, -1, -1])
    x, cl = WP.k1_prime_diff(d, j, "mid", placebo_teammate=False)
    assert np.allclose(x, [0.3, -0.3]) and cl.tolist() == ["1", "1"]
    x, _ = WP.k1_prime_diff(d, j, "mid", placebo_teammate=True)
    assert np.allclose(x, [1.0 - 1.5, 2.0 - 0.5])


def test_k1_prime_rows_report_every_kernel_and_tolerance():
    import where_pretest as WP
    rng = np.random.default_rng(3)
    n = 240
    d = pd.DataFrame(dict(match_id=np.repeat(np.arange(6), n // 6), team_id=1, x_att=rng.uniform(0, 4, n),
                          abs_y=rng.uniform(0, 4, n), passer_id=np.arange(n), player_id=np.arange(n) + 1000))
    for k in ("lo", "mid", "up"):
        d[f"on_{k}_ev_aim"] = rng.normal(0.03, 0.01, n)
        d[f"ev_best_team_{k}"] = d[f"on_{k}_ev_aim"] - 0.01
        d[f"on_{k}_where_term"] = 0.01 + rng.normal(0, 1e-3, n)
    rows = {(r[0], r[1]): r for r in WP.k1_prime_rows(d, 0)}
    for k in ("lo", "mid", "up"):
        crit, kern, est, lo, hi, n_, ok = rows[("K1'_real_minus_placebo", k)]
        assert ok == (lo > 0 or hi < 0) and n_ > 0
    assert ("K1'_real_minus_placebo_tol3", "mid") in rows and ("K1'_real_minus_placebo_tol8", "mid") in rows
    assert ("K1'_placebo_teammate", "mid") in rows


def test_k2a_prime_needs_slope_and_calibration_in_the_large():
    import where_pretest as WP
    rng = np.random.default_rng(4)
    n = 6000
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < p).astype(float)
    good = pd.DataFrame(dict(match_id=np.repeat(np.arange(12), n // 12), succ=y, p_aim=p, p_c7=p))
    r = {x[0]: x for x in WP.k2a_prime_rows(good, 0)}
    assert r["K2a'"][6]
    bad = good.assign(p_aim=np.clip(p + 0.15, 0, 0.99))
    r = {x[0]: x for x in WP.k2a_prime_rows(bad, 0)}
    assert not r["K2a'_citl_mean_succ_minus_p"][6] and not r["K2a'"][6]


def test_observed_trajectory_component_picks_the_observed_class():
    pg, pl = np.array([0.2, 0.3, 0.4]), np.array([0.7, 0.8, 0.9])
    assert W.observed_trajectory_raw(pg, pl, np.array(["ground", "lofted", "ground"])).tolist() == [0.2, 0.8, 0.4]


def test_k2b_is_computed_on_the_c7_layer_and_gates_from_it_not_from_the_node_layer():
    import where_pretest as WP
    rng = np.random.default_rng(5)
    n = 6000
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < p).astype(float)
    d = pd.DataFrame(dict(match_id=np.repeat(np.arange(12), n // 12), succ=y, p_c7_obs=p))
    r = {x[0]: x for x in WP.k2b_rows(d, 0)}
    assert r["K2b"][6]
    z = np.log(p / (1 - p))
    over = d.assign(p_c7_obs=1 / (1 + np.exp(-2 * z)))
    assert not {x[0]: x for x in WP.k2b_rows(over, 0)}["K2b"][6]
    node_pass = pd.DataFrame(dict(criterion=["K2b_slope_observed_trajectory"], pass_=[True])).rename(columns={"pass_": "pass"})
    rows = WP.k2b_rows(over, 0)
    assert WP.gate_flags(rows, node_pass)["K2b"] is False
    assert WP.gate_flags([], node_pass)["K2b"] is None


def test_where_verdict_requires_every_gating_criterion():
    import where_pretest as WP
    ok = {c: True for c in WP.GATING}
    assert WP.where_verdict(ok) == "GO"
    assert WP.where_verdict({**ok, "K2a'": False}) == "NO-GO"
    assert WP.where_verdict({c: v for c, v in ok.items() if c != "K2b"}) == "INCOMPLETE"
