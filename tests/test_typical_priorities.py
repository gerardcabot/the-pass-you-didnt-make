import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import run_all
import typical_priorities as TP
from analytics_cup import dimensions as dims
from analytics_cup import evaluate as E
from analytics_cup import params as P
from conftest import ROOT
from test_evaluate import PASSES, RUN_ENV, Tree, build_tree, every_option, within_set_sd

STEM = P.API_POOLED_WEIGHTS_FILE.value
KEYS_OF_PASSES = sorted({(p["match_id"], p["event_id"]) for p in PASSES})


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    return build_tree(tmp_path)


def test_typical_is_the_option_the_normal_passer_most_likely_makes(tree: Tree) -> None:
    assert dims.resolve_priorities("typical") == {dims.log_pi_term(): 1.0}
    assert not dims.needs_scales(dims.resolve_priorities("typical"))
    for m, e in KEYS_OF_PASSES:
        t = E.evaluate_pass(int(m), e, priorities="typical", outputs=tree.outputs, opendata=tree.opendata)
        o = t["is_option"]
        np.testing.assert_allclose(t.loc[o, "priority_score"], np.log(t.loc[o, "pi"]), rtol=0, atol=1e-15)
        assert t.loc[~o, "priority_score"].isna().all()
        best = int(t["pi"].where(o).idxmax())
        assert t["is_best_priority"].sum() == 1 and bool(t.loc[best, "is_best_priority"])
        cost = t.loc[t["is_best_ev"], "ev"].iloc[0] - t.loc[best, "ev"]
        np.testing.assert_allclose(t["ev_cost"], cost, rtol=0, atol=0)
    named = E.evaluate_possession(1, 1, priorities="typical", outputs=tree.outputs, opendata=tree.opendata)
    explicit = E.evaluate_possession(1, 1, priorities={"log_pi": 1.0}, outputs=tree.outputs, opendata=tree.opendata)
    pd.testing.assert_frame_equal(named, explicit)


def test_typical_needs_no_file_of_the_pooled_weights(tree: Tree) -> None:
    assert not (tree.outputs / "cache" / f"{STEM}.json").exists()
    t = E.evaluate_pass(1, "8_3", priorities="typical", outputs=tree.outputs, opendata=tree.opendata)
    assert t["is_best_priority"].sum() == 1


def test_a_coach_preset_is_the_argmax_of_its_expected_objective_over_the_feasible_set(tree: Tree) -> None:
    assert P.API_COACH_PRESETS.value == {"progress": {"expected_progression": 1.0},
                                         "free_receiver": {"expected_space": 1.0}}
    assert not hasattr(P, "API_COACH_WEIGHT")
    objective = {"progress": lambda t: t["p_success"] * t["dim_progression"],
                 "free_receiver": lambda t: t["p_success"] * t["def_dist_at_reception_cv"]}
    for name in P.API_COACH_PRESETS.value:
        weights = dims.resolve_priorities(name)
        assert not dims.needs_scales(weights) and dims.log_pi_term() not in weights and "ev" not in weights
        for m, e in KEYS_OF_PASSES:
            t = E.evaluate_pass(int(m), e, priorities=name, outputs=tree.outputs, opendata=tree.opendata)
            o = t["is_option"]
            normal = int(t["pi"].where(o).idxmax())
            feasible = o & (t["ev"] >= t.loc[normal, "ev"])
            assert bool(feasible[normal])
            u = objective[name](t).where(feasible)
            np.testing.assert_allclose(t["priority_score"], u, rtol=0, atol=1e-15)
            assert t["is_best_priority"].sum() == 1 and bool(t.loc[int(u.idxmax()), "is_best_priority"])
            assert t.loc[t["is_best_priority"], "ev"].iloc[0] >= t.loc[normal, "ev"]


def toy_options() -> pd.DataFrame:
    rows = [dict(receiver_id=1, ev=0.020, p_success=0.95, dest_x=-45.0, dest_y=0.0, def_dist_at_reception_cv=40.0),
            dict(receiver_id=2, ev=0.10, p_success=0.95, dest_x=12.0, dest_y=0.0, def_dist_at_reception_cv=1.0),
            dict(receiver_id=3, ev=0.04, p_success=0.60, dest_x=40.0, dest_y=0.0, def_dist_at_reception_cv=4.0),
            dict(receiver_id=4, ev=0.03, p_success=0.90, dest_x=5.0, dest_y=0.0, def_dist_at_reception_cv=12.0),
            dict(receiver_id=5, ev=0.03 + 1e-15, p_success=0.80, dest_x=8.0, dest_y=0.0, def_dist_at_reception_cv=14.0),
            dict(receiver_id=6, ev=0.025, p_success=0.30, dest_x=45.0, dest_y=0.0, def_dist_at_reception_cv=30.0)]
    t = pd.DataFrame(rows).assign(match_id=1, event_id="8_1", ball_x=10.0, ball_y=0.0, goal_x=52.5, is_option=True,
                                  pi=[0.05, 0.25, 0.1, 0.4, 0.15, 0.05])
    t["is_best_ev"] = t["ev"] == t["ev"].max()
    t["chosen"] = t["receiver_id"] == 4
    return dims.add_dimension_columns(t)


def test_the_feasible_set_keeps_the_normal_choice_and_drops_the_keeper_like_option() -> None:
    t = toy_options()
    assert dims.normal_player_choice(t).tolist() == [False, False, False, True, False, False]
    assert dims.coach_feasible(t).tolist() == [False, True, True, True, True, False]


def test_the_coach_picks_its_objective_within_the_feasible_set_even_when_ev_is_lower() -> None:
    t = toy_options()
    progress = dims.add_priority_columns(t, dims.resolve_priorities("progress"))
    space = dims.add_priority_columns(t, dims.resolve_priorities("free_receiver"))
    np.testing.assert_allclose(progress["priority_score"], [np.nan, 0.95 * 2.0, 0.60 * 30.0, 0.90 * -5.0,
                                                            0.80 * -2.0, np.nan])
    np.testing.assert_allclose(space["priority_score"], [np.nan, 0.95, 2.4, 10.8, 11.2, np.nan])
    assert progress.loc[progress["is_best_priority"], "receiver_id"].tolist() == [3]
    assert space.loc[space["is_best_priority"], "receiver_id"].tolist() == [5]
    np.testing.assert_allclose(progress["ev_cost"], 0.10 - 0.04)
    np.testing.assert_allclose(space["ev_cost"], 0.10 - (0.03 + 1e-15))
    assert not progress["follows_priority"].any() and not space["follows_priority"].any()
    np.testing.assert_allclose(progress["ev_cost_of_choice_vs_priority"], 0.04 - 0.03)
    for out in (progress, space):
        pd.testing.assert_series_equal(out["ev"], t["ev"])
        assert out["is_best_ev"].tolist() == t["is_best_ev"].tolist()


def test_an_option_tied_with_the_normal_choice_within_round_off_is_feasible() -> None:
    t = toy_options()
    t.loc[t["receiver_id"] == 5, "ev"] = 0.03 - P.API_COACH_EV_TOL.value / 2
    assert bool(dims.coach_feasible(t)[t["receiver_id"] == 5].iloc[0])
    t.loc[t["receiver_id"] == 5, "ev"] = 0.03 - 2 * P.API_COACH_EV_TOL.value
    assert not bool(dims.coach_feasible(t)[t["receiver_id"] == 5].iloc[0])


def test_a_coach_objective_is_used_alone() -> None:
    with pytest.raises(ValueError, match="used alone"):
        dims.resolve_priorities({"expected_progression": 1.0, "ev": 1.0})
    with pytest.raises(ValueError, match="unknown dimension"):
        dims.resolve_priorities({"expected_pace": 1.0})
    assert set(P.API_COACH_OBJECTIVES.value) == {"expected_progression", "expected_space"}


def test_a_pass_without_pi_has_no_coach_best(tree: Tree) -> None:
    c = tree.outputs / "cache"
    o = pd.read_parquet(c / f"{P.API_OPTION_FILE.value}.parquet")
    o.loc[(o["match_id"] == 1) & (o["event_id"] == "8_3"), "pi"] = np.nan
    o.to_parquet(c / f"{P.API_OPTION_FILE.value}.parquet")
    ps = pd.read_parquet(c / f"{P.API_PASS_FILE.value}.parquet")
    sel = (ps["match_id"] == 1) & (ps["event_id"] == "8_3")
    ps.loc[sel, [c_ for c_ in ps.columns if c_.startswith(("EV_typical_", "D_"))]] = np.nan
    ps.to_parquet(c / f"{P.API_PASS_FILE.value}.parquet")
    for name in P.API_COACH_PRESETS.value:
        t = E.evaluate_pass(1, "8_3", priorities=name, outputs=tree.outputs)
        assert not t["is_best_priority"].any() and t["follows_priority"].isna().all()


def test_the_normal_player_and_the_coach_are_different_presets() -> None:
    typical = dims.resolve_priorities("typical")
    assert typical == {dims.log_pi_term(): 1.0}
    for name in P.API_COACH_PRESETS.value:
        assert not set(typical) & set(dims.resolve_priorities(name))
    assert not set(P.API_PRIORITY_PRESETS.value) & set(P.API_COACH_PRESETS.value)


@pytest.mark.parametrize("priorities", ["ev", "typical", "progress", "free_receiver",
                                        {"ev": 1.0, "receiver_pressure": -0.5, "progression": 0.5}])
def test_follows_priority_and_the_ev_cost_of_the_choice_against_the_priority(tree: Tree, priorities) -> None:
    for m, e in KEYS_OF_PASSES:
        t = E.evaluate_pass(int(m), e, priorities=priorities, outputs=tree.outputs, opendata=tree.opendata)
        best, chosen = t[t["is_best_priority"]].iloc[0], t[t["chosen"]].iloc[0]
        assert t["follows_priority"].nunique() == 1 and t["ev_cost_of_choice_vs_priority"].nunique() == 1
        assert bool(t["follows_priority"].iloc[0]) == (int(best["receiver_id"]) == int(chosen["receiver_id"]))
        np.testing.assert_allclose(t["ev_cost_of_choice_vs_priority"], best["ev"] - chosen["ev"], rtol=0, atol=0)
        np.testing.assert_allclose(t["ev_cost"], t.loc[t["is_best_ev"], "ev"].iloc[0] - best["ev"], rtol=0, atol=0)


def test_a_pass_without_a_best_option_has_no_compliance_value(tree: Tree) -> None:
    c = tree.outputs / "cache"
    o = pd.read_parquet(c / f"{P.API_OPTION_FILE.value}.parquet")
    o.loc[(o["match_id"] == 1) & (o["event_id"] == "8_3"), "pi"] = np.nan
    o.to_parquet(c / f"{P.API_OPTION_FILE.value}.parquet")
    ps = pd.read_parquet(c / f"{P.API_PASS_FILE.value}.parquet")
    sel = (ps["match_id"] == 1) & (ps["event_id"] == "8_3")
    ps.loc[sel, [c_ for c_ in ps.columns if c_.startswith(("EV_typical_", "D_"))]] = np.nan
    ps.to_parquet(c / f"{P.API_PASS_FILE.value}.parquet")
    t = E.evaluate_pass(1, "8_3", priorities="typical", outputs=tree.outputs)
    assert t["follows_priority"].isna().all() and t["ev_cost_of_choice_vs_priority"].isna().all()
    assert dims.priority_compliance(t, by=()).empty


def toy_table() -> pd.DataFrame:
    rows = []
    passes = [(1, "a", 7, 10, True, 0.00, 0.00), (1, "b", 7, 10, False, 0.02, 0.01),
              (2, "a", 7, 10, True, 0.01, -0.01), (2, "b", 7, 10, True, 0.03, 0.00),
              (3, "a", 7, 10, False, 0.00, 0.04), (3, "b", 8, 10, False, 0.05, 0.02),
              (4, "a", 9, 20, True, 0.01, 0.00)]
    for m, e, passer, team, follows, cost, gap in passes:
        for receiver in (1, 2, 3):
            rows.append(dict(match_id=m, event_id=e, passer_id=passer, team_id=team, receiver_id=receiver,
                             follows_priority=follows, ev_cost=cost, ev_cost_of_choice_vs_priority=gap))
    t = pd.DataFrame(rows)
    t["follows_priority"] = t["follows_priority"].astype("boolean")
    return t


def test_priority_compliance_counts_passes_and_averages_per_group() -> None:
    t = toy_table()
    by_passer = dims.priority_compliance(t, by=("passer_id",)).set_index("passer_id")
    assert list(by_passer.columns) == dims.COMPLIANCE_COLUMNS
    assert by_passer["n_passes"].to_dict() == {7: 5, 8: 1, 9: 1}
    assert by_passer["n_matches"].to_dict() == {7: 3, 8: 1, 9: 1}
    means = ["share_follows", "mean_ev_cost", "mean_ev_cost_of_choice_vs_priority"]
    np.testing.assert_allclose(by_passer.loc[7, means], [3 / 5, 0.06 / 5, 0.04 / 5], rtol=0, atol=1e-15)
    by_team = dims.priority_compliance(t, by=("team_id",)).set_index("team_id")
    assert by_team["n_passes"].to_dict() == {10: 6, 20: 1}
    np.testing.assert_allclose(by_team.loc[10, "share_follows"], 3 / 6, rtol=0, atol=1e-15)
    whole = dims.priority_compliance(t, by=())
    assert len(whole) == 1 and whole["n_passes"].iloc[0] == 7 and whole["n_matches"].iloc[0] == 4
    np.testing.assert_allclose(whole["share_follows"].iloc[0], 4 / 7, rtol=0, atol=1e-15)


def test_priority_compliance_interval_resamples_matches() -> None:
    t = toy_table()
    r = dims.priority_compliance(t, by=("passer_id",)).set_index("passer_id")
    assert (r["boot_b"] == P.STEP5_BOOT_B.value).all() and (r["ci_level"] == P.STEP5_CI_LEVEL.value).all()
    for c in ("share_follows", "mean_ev_cost", "mean_ev_cost_of_choice_vs_priority"):
        assert r.loc[[8, 9], [f"{c}_lo", f"{c}_hi"]].isna().all().all()
        assert r.loc[7, f"{c}_lo"] <= r.loc[7, c] <= r.loc[7, f"{c}_hi"]
    match_shares = [1 / 2, 2 / 2, 0 / 1]
    assert min(match_shares) <= r.loc[7, "share_follows_lo"] < r.loc[7, "share_follows_hi"] <= max(match_shares)
    pd.testing.assert_frame_equal(dims.priority_compliance(t, by=("passer_id",)),
                                  dims.priority_compliance(t, by=("passer_id",)))
    same = t.assign(follows_priority=pd.array([True] * len(t), dtype="boolean"))
    s = dims.priority_compliance(same, by=())
    assert s[["share_follows", "share_follows_lo", "share_follows_hi"]].iloc[0].tolist() == [1.0, 1.0, 1.0]


def test_priority_compliance_needs_pass_level_groups_and_the_priority_columns() -> None:
    t = toy_table()
    with pytest.raises(ValueError, match="pass level"):
        dims.priority_compliance(t, by=("receiver_id",))
    with pytest.raises(ValueError, match="follows_priority"):
        dims.priority_compliance(t.drop(columns="follows_priority"))


def test_priority_compliance_on_an_api_table(tree: Tree) -> None:
    t = pd.concat([E.evaluate_pass(int(m), e, priorities="progress", outputs=tree.outputs, opendata=tree.opendata)
                   for m, e in KEYS_OF_PASSES])
    r = dims.priority_compliance(t, by=("passer_id",))
    passes = t.drop_duplicates(["match_id", "event_id"])
    assert r["n_passes"].iloc[0] == len(KEYS_OF_PASSES) and r["n_matches"].iloc[0] == 2
    np.testing.assert_allclose(r["share_follows"].iloc[0], passes["follows_priority"].astype(float).mean())
    np.testing.assert_allclose(r["mean_ev_cost_of_choice_vs_priority"].iloc[0],
                               passes["ev_cost_of_choice_vs_priority"].mean())


def test_a_larger_weight_moves_the_best_option_towards_its_dimension(tree: Tree) -> None:
    for m, e in KEYS_OF_PASSES:
        t = E.evaluate_pass(int(m), e, priorities={"log_pi": 1.0, "progression": 1e6}, outputs=tree.outputs,
                            opendata=tree.opendata)
        o = t["is_option"]
        assert bool(t.loc[int(t["dim_progression"].where(o).idxmax()), "is_best_priority"])
        t = E.evaluate_pass(int(m), e, priorities={"log_pi": 1.0, "receiver_pressure": -1e6}, outputs=tree.outputs,
                            opendata=tree.opendata)
        assert bool(t.loc[int(t["dim_receiver_pressure"].where(o).idxmin()), "is_best_priority"])


def test_a_pass_without_pi_has_no_typical_best(tree: Tree) -> None:
    c = tree.outputs / "cache"
    o = pd.read_parquet(c / f"{P.API_OPTION_FILE.value}.parquet")
    o.loc[(o["match_id"] == 1) & (o["event_id"] == "8_3"), "pi"] = np.nan
    o.to_parquet(c / f"{P.API_OPTION_FILE.value}.parquet")
    ps = pd.read_parquet(c / f"{P.API_PASS_FILE.value}.parquet")
    sel = (ps["match_id"] == 1) & (ps["event_id"] == "8_3")
    ps.loc[sel, [c_ for c_ in ps.columns if c_.startswith(("EV_typical_", "D_"))]] = np.nan
    ps.to_parquet(c / f"{P.API_PASS_FILE.value}.parquet")
    t = E.evaluate_pass(1, "8_3", priorities="typical", outputs=tree.outputs)
    assert not t["is_best_priority"].any() and t["ev_cost"].isna().all()


def test_the_default_ev_preset_is_unchanged(tree: Tree) -> None:
    assert dims.resolve_priorities("ev") == {"ev": 1.0}
    assert E.evaluate_pass(1, "8_3", outputs=tree.outputs)["ev_cost"].eq(0.0).all()
    t = E.evaluate_pass(1, "8_3", priorities="ev", outputs=tree.outputs)
    assert t["is_best_priority"].tolist() == t["is_best_ev"].tolist()
    np.testing.assert_array_equal(t.loc[t["is_option"], "priority_score"], t.loc[t["is_option"], "ev"])
    with pytest.raises(ValueError, match=r"unknown priority preset.*free_receiver.*progress.*typical"):
        dims.resolve_priorities("attack")
    with pytest.raises(ValueError, match="unknown priority preset"):
        dims.resolve_priorities("pooled_weights")


def test_ev_next_to_log_pi_is_scaled_by_its_within_set_sd(tree: Tree) -> None:
    run = every_option(tree)
    s_ev = within_set_sd(run, "ev")
    w = {"log_pi": 0.5, "ev": 2.0}
    assert dims.needs_scales(w)
    t = E.evaluate_pass(1, "8_3", priorities=w, outputs=tree.outputs, opendata=tree.opendata)
    o = t["is_option"]
    np.testing.assert_allclose(t.loc[o, "priority_score"], (0.5 * np.log(t["pi"]) + 2.0 * t["ev"] / s_ev)[o],
                               rtol=1e-12)


def synthetic_design(rng: np.random.Generator, beta: np.ndarray, n: int, k: int, n_matches: int) -> dict:
    z = rng.normal(size=(n, k, len(beta)))
    mask = np.ones((n, k), dtype=bool)
    u = z @ beta + rng.gumbel(size=(n, k))
    return dict(Z=z, M=mask, ci=u.argmax(1), match=np.arange(n) % n_matches,
                scale={t: 1.0 for t in TP.TERMS})


def test_the_pooled_fit_recovers_the_weights_and_the_bootstrap_covers_them() -> None:
    beta = np.array([1.5, 0.5, -0.2, 0.25])
    d = synthetic_design(np.random.default_rng(1), beta, 4000, 6, 20)
    fitted, se = TP.fit(d)
    assert (np.abs(fitted - beta) < 4 * se).all()
    boot = TP.bootstrap(d, fitted, 60)
    table = TP.summarise(d, fitted, se, boot)
    assert table["term"].tolist() == TP.TERMS
    row = table.set_index("term")
    assert (row["ci_lo"] < row["beta_per_sd"]).all() and (row["beta_per_sd"] < row["ci_hi"]).all()
    np.testing.assert_allclose(row["weight"].dropna(), fitted[1:] / fitted[1], rtol=0, atol=1e-12)
    assert row.loc["ev", ["weight", "weight_lo", "weight_hi"]].tolist() == [1.0, 1.0, 1.0]
    assert (row["boot_b"] == 60).all() and (row["ci_level"] == P.STEP5_CI_LEVEL.value).all()
    assert (np.abs(row.loc[TP.DIMS[1:], "weight"] - (beta[2:] / beta[1])) < 0.35).all()


def test_the_bootstrap_is_reproducible_and_matches_are_the_resampling_unit() -> None:
    d = synthetic_design(np.random.default_rng(2), np.array([1.0, 0.4, 0.0, 0.2]), 600, 5, 6)
    start, _ = TP.fit(d)
    np.testing.assert_array_equal(TP.bootstrap(d, start, 5), TP.bootstrap(d, start, 5))
    all_in_one = dict(d, match=np.zeros(len(d["ci"]), dtype=int))
    np.testing.assert_allclose(TP.bootstrap(all_in_one, start, 3), np.tile(start, (3, 1)), atol=1e-6)


def test_the_written_files_are_what_the_api_reads(tmp_path: Path) -> None:
    beta = np.array([1.5, 0.5, -0.2, 0.25])
    d = synthetic_design(np.random.default_rng(3), beta, 800, 5, 8)
    fitted, se = TP.fit(d)
    table = TP.summarise(d, fitted, se, TP.bootstrap(d, fitted, 5))
    out, cache = tmp_path / "out", tmp_path / "out" / "cache"
    TP.write(table, out, cache)
    csv = pd.read_csv(out / f"{STEM}.csv")
    assert csv["term"].tolist() == TP.TERMS
    got = json.loads((cache / f"{STEM}.json").read_text(encoding="utf-8"))
    assert got["weights"]["ev"] == 1.0 and set(got["weights"]) == set(TP.DIMS)
    np.testing.assert_allclose([got["weights"][k] for k in TP.DIMS], fitted[1:] / fitted[1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(csv["weight"].dropna(), [got["weights"][k] for k in TP.DIMS], rtol=0, atol=1e-12)
    assert set(got["scales"]) == set(TP.TERMS)


def test_best_changes_counts_passes_whose_best_option_moves_away_from_the_best_by_ev() -> None:
    z = np.zeros((3, 3, len(TP.TERMS)))
    ev, prog = TP.TERMS.index("ev"), TP.TERMS.index("progression")
    z[0, :, ev], z[0, :, prog] = [1.0, 0.9, 0.0], [0.0, 1.0, 0.0]
    z[1, :, ev], z[1, :, prog] = [0.2, 1.0, 0.1], [0.0, 0.1, 5.0]
    z[2, :, ev], z[2, :, prog] = [0.5, 0.4, 0.3], [0.0, 0.0, 9.0]
    mask = np.array([[True, True, True], [True, True, True], [True, True, False]])
    weights = np.array([1.0 if d == "ev" else 0.5 if d == "progression" else 0.0 for d in TP.DIMS])
    assert TP.best_changes(z, mask, weights) == 2
    assert TP.best_changes(z, mask, np.array([1.0 if d == "ev" else 0.0 for d in TP.DIMS])) == 0


def test_the_table_reports_the_in_sample_share_of_passes_whose_best_option_changes() -> None:
    d = synthetic_design(np.random.default_rng(4), np.array([1.5, 0.5, -0.2, 0.25]), 500, 5, 5)
    fitted, se = TP.fit(d)
    table = TP.summarise(d, fitted, se, TP.bootstrap(d, fitted, 3))
    expected = TP.best_changes(d["Z"], d["M"], TP.ratios(fitted))
    assert table["n_best_changes"].eq(expected).all() and 0 < expected < 500
    np.testing.assert_allclose(table["share_best_changes"], expected / 500, rtol=0, atol=1e-15)


def commands() -> list[tuple[str, dict]]:
    return [(name, c) for name, cmds in run_all.STAGES for c in cmds]


def index_of(script: str, args: tuple[str, ...] = ()) -> int:
    return next(i for i, (_, c) in enumerate(commands()) if c["script"] == script and c["args"][:len(args)] == list(args))


def test_the_command_follows_every_producer_of_what_the_api_reads_and_declares_its_outputs() -> None:
    i = index_of("typical_priorities.py")
    for script, args in (("step5_v9_turn.py", ("--stage", "ev")), ("step4_value.py", ("--stage", "v3states")),
                         ("step5_gate.py", ("--stage", "pictx")), ("step5_v8_perception.py", ("--stage", "stats")),
                         ("step4_value.py", ("--stage", "all")), ("step1c_decision_dataset.py", ())):
        assert index_of(script, args) < i, script
    assert commands()[i][1]["outs"] == [f"{run_all.O}/{STEM}.csv", f"{run_all.C}/{STEM}.json"]
    assert [c["script"] for _, c in commands()].count("typical_priorities.py") == 1


def test_the_small_csv_is_whitelisted_and_the_cache_file_is_not() -> None:
    def ignored(path: str) -> bool:
        return subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0
    assert not ignored(f"outputs/{STEM}.csv")
    assert ignored(f"outputs/cache/{STEM}.json")
    for published in ("step3v9_leak_summary.csv", "continuation_pretest2_contrasts.csv", "team_weights_spread.csv"):
        assert not ignored(f"outputs/{published}")


def test_the_pooled_dimensions_are_registered_with_values_and_include_the_value_dimension() -> None:
    assert dims.value_dimension() in TP.DIMS
    for name in TP.DIMS:
        assert dims.DIMENSIONS[name].has_values


class PooledPasses:
    def __init__(self, x: np.ndarray, starts: np.ndarray, chosen_rows: np.ndarray, matches: np.ndarray) -> None:
        self.x, self.starts, self.chosen_rows, self.matches = x, starts, chosen_rows, matches
        self.sizes = np.diff(np.append(starts, len(x)))
        self.pass_of_row = np.repeat(np.arange(len(starts)), self.sizes)


def usable_passes(cache: Path) -> PooledPasses:
    t = E._match_table(cache, None)
    t = dims.add_dimension_columns(t.assign(passer_name=pd.NA, receiver_name=pd.NA,
                                            receiver_number=pd.NA)[E.BASE_COLUMNS])
    t = t.assign(logpi=np.log(t["pi"].where(t["is_option"])))
    columns = ["logpi", *[f"dim_{d}" for d in TP.DIMS]]
    rows, starts, chosen_rows, matches, n = [], [], [], [], 0
    for (match, _), g in t.groupby(["match_id", "event_id"], sort=False):
        chosen = g["chosen"].to_numpy(bool)
        option = g["is_option"].to_numpy(bool)
        if chosen.sum() != 1 or not option[chosen.argmax()] or option.sum() < 2:
            continue
        x = g.loc[option, columns].to_numpy(float)
        if not np.isfinite(x).all():
            continue
        starts.append(n)
        chosen_rows.append(n + int(np.flatnonzero(chosen[option])[0]))
        matches.append(int(match))
        rows.append(x)
        n += len(x)
    return PooledPasses(np.vstack(rows), np.array(starts), np.array(chosen_rows), np.array(matches))


def independent_scales(cache: Path, passes: PooledPasses) -> dict[str, float]:
    t = E._match_table(cache, None)
    t = dims.add_dimension_columns(t.assign(passer_name=pd.NA, receiver_name=pd.NA,
                                            receiver_number=pd.NA)[E.BASE_COLUMNS])
    logpi = passes.x[:, 0]
    mean = np.add.reduceat(logpi, passes.starts) / passes.sizes
    ss = ((logpi - mean[passes.pass_of_row]) ** 2).sum()
    scales = {"logpi": float(np.sqrt(ss / (passes.sizes - 1).sum()))}
    return scales | {d: within_set_sd(t, f"dim_{d}") for d in TP.DIMS}


def independent_pooled_logit(z: np.ndarray, passes: PooledPasses) -> np.ndarray:
    def negative_log_likelihood(b: np.ndarray) -> tuple[float, np.ndarray]:
        u = z @ b
        peak = np.maximum.reduceat(u, passes.starts)
        e = np.exp(u - peak[passes.pass_of_row])
        total = np.add.reduceat(e, passes.starts)
        p = e / total[passes.pass_of_row]
        value = -(u[passes.chosen_rows].sum() - (peak + np.log(total)).sum())
        gradient = -(z[passes.chosen_rows].sum(0) - (p[:, None] * z).sum(0))
        return value, gradient

    return minimize(negative_log_likelihood, np.zeros(z.shape[1]), jac=True, method="BFGS",
                    options=dict(gtol=1e-9, maxiter=500)).x


def test_the_independent_pooled_logit_recovers_known_coefficients_and_agrees_with_the_stage_fit() -> None:
    beta = np.array([1.5, 0.5, -0.2, 0.25])
    rng = np.random.default_rng(7)
    n, k = 3000, 6
    z = rng.normal(size=(n, k, len(beta)))
    chosen = (z @ beta + rng.gumbel(size=(n, k))).argmax(1)
    passes = PooledPasses(z.reshape(n * k, -1), np.arange(n) * k, np.arange(n) * k + chosen, np.zeros(n, dtype=int))
    independent = independent_pooled_logit(passes.x, passes)
    stage, _ = TP.fit(dict(Z=z, M=np.ones((n, k), dtype=bool), ci=chosen))
    np.testing.assert_allclose(independent, stage, rtol=0, atol=1e-7)
    assert (np.abs(independent - beta) < 0.1).all()


@pytest.mark.skipif(not os.environ.get(RUN_ENV), reason=f"{RUN_ENV} (output folder of a full run) not set")
def test_real_run_pooled_fit_equals_an_independent_conditional_logit_on_the_same_run() -> None:
    out = Path(os.environ[RUN_ENV])
    cache = out / "cache"
    passes = usable_passes(cache)
    scales = independent_scales(cache, passes)
    z = passes.x / np.array([scales[t] for t in TP.TERMS])
    beta = independent_pooled_logit(z, passes)
    d = TP.design(cache)
    assert len(d["ci"]) == len(passes.starts)
    for t in TP.TERMS:
        np.testing.assert_allclose(d["scale"][t], scales[t], rtol=1e-9)
    stage_beta, _ = TP.fit(d)
    np.testing.assert_allclose(stage_beta, beta, rtol=0, atol=1e-7)
    csv = pd.read_csv(out / f"{STEM}.csv").set_index("term")
    assert csv.index.tolist() == TP.TERMS
    np.testing.assert_allclose(csv["beta_per_sd"], beta, rtol=0, atol=1e-7)
    np.testing.assert_allclose(csv["scale"], [scales[t] for t in TP.TERMS], rtol=1e-9)
    assert csv["n_passes"].eq(len(passes.starts)).all()
    assert csv["n_matches"].eq(len(np.unique(passes.matches))).all()
    assert ((csv["ci_lo"] < csv["beta_per_sd"]) & (csv["beta_per_sd"] < csv["ci_hi"])).all()
    assert csv["boot_b"].eq(P.STEP5_BOOT_B.value).all() and csv["ci_level"].eq(P.STEP5_CI_LEVEL.value).all()
    assert csv["n_best_changes"].eq(TP.best_changes(d["Z"], d["M"], TP.ratios(beta))).all()
    got = json.loads((cache / f"{STEM}.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose([got["weights"][k] for k in TP.DIMS], beta[1:] / beta[1], rtol=0, atol=1e-6)
    assert got["weights"]["ev"] == 1.0
    np.testing.assert_allclose([got["scales"][t] for t in TP.TERMS], [scales[t] for t in TP.TERMS], rtol=1e-9)
