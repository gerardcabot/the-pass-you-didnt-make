import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

import step5_v7_battery as BT
from analytics_cup import animate as A
from analytics_cup import coach as C
from analytics_cup import dimensions as dims
from analytics_cup import evaluate as E
from analytics_cup import params as P
from analytics_cup.newmatch import MODE2_COLUMNS, Bundle, apply_priorities
from test_animate import EVENT, write_match
from test_evaluate import PASSES, Tree, build_tree

FEATURES = ["ev", "p_success", "progression", "receiver_pressure"]
TRUE = {"ev": 1.0, "p_success": 0.0, "progression": 0.8, "receiver_pressure": -0.6}
KEYS_OF_PASSES = sorted({(p["match_id"], p["event_id"]) for p in PASSES})


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    t = build_tree(tmp_path)
    write_match(t)
    return t


def synthetic_table(seed: int, n_passes: int, k: int = 8, n_matches: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_passes * k
    pi = rng.dirichlet(np.ones(k), size=n_passes).ravel()
    t = pd.DataFrame({
        "match_id": np.repeat(np.arange(n_passes) % n_matches + 1, k),
        "event_id": np.repeat([f"8_{i}" for i in range(n_passes)], k),
        "receiver_id": np.tile(np.arange(1, k + 1), n_passes),
        "is_option": True, "chosen": np.tile(np.arange(k) == 0, n_passes),
        "ev": rng.normal(0.02, 0.015, n), "pi": pi, "p_success": rng.uniform(0.3, 1.0, n),
        "def_dist_at_reception_cv": rng.gamma(2.0, 3.0, n) + 0.5,
        "ball_x": np.repeat(rng.uniform(-30, 30, n_passes), k), "ball_y": np.repeat(rng.uniform(-20, 20, n_passes), k),
        "goal_x": 52.5, "dest_x": rng.uniform(-45, 50, n), "dest_y": rng.uniform(-30, 30, n)})
    t["is_best_ev"] = dims.is_group_max(t, "ev")
    return dims.add_dimension_columns(t)


def true_model(table: pd.DataFrame, weights: dict[str, float] = TRUE, guard: bool = False) -> C.CoachModel:
    return C.CoachModel(weights=weights, scales=C.feature_scales(table, list(weights)), guard=guard, name="truth")


def test_a_declared_single_objective_with_the_guard_is_the_coach_preset(tree: Tree) -> None:
    every = pd.concat([E.evaluate_pass(int(m), e, outputs=tree.outputs, opendata=tree.opendata)
                       for m, e in KEYS_OF_PASSES])
    for objective, preset in (("expected_progression", "progress"), ("expected_space", "free_receiver")):
        model = C.declare_coach_model({objective: 1.0}, every, guard=True)
        for m, e in KEYS_OF_PASSES:
            mine = E.evaluate_pass(int(m), e, priorities=model, outputs=tree.outputs, opendata=tree.opendata)
            theirs = E.evaluate_pass(int(m), e, priorities=preset, outputs=tree.outputs, opendata=tree.opendata)
            assert mine.columns.tolist() == theirs.columns.tolist() + ["ev_cost_vs_normal"]
            pd.testing.assert_series_equal(mine["is_best_priority"], theirs["is_best_priority"])
            for c in ("ev_cost", "follows_priority", "ev_cost_of_choice_vs_priority"):
                pd.testing.assert_series_equal(mine[c], theirs[c])
            np.testing.assert_allclose(mine["priority_score"], theirs["priority_score"] / model.scales[objective],
                                       rtol=1e-12)


def test_the_utility_is_weights_per_within_set_sd_over_the_choice_set() -> None:
    t = synthetic_table(0, 60)
    w = {"ev": 1.0, "progression": 0.5, "space": 0.25}
    for guard in (True, False):
        model = C.declare_coach_model(w | {"p_success": 0.0}, t, guard=guard)
        assert model.weights == w
        s = {k: dims.pooled_within_set_sd(t.assign(_x=C.feature_values(t, k)), "_x") for k in w}
        assert model.scales == pytest.approx(s, rel=1e-12)
        u = t["dim_ev"] / s["ev"] + 0.5 * t["dim_progression"] / s["progression"] \
            + 0.25 * t["def_dist_at_reception_cv"] / s["space"]
        allowed = t["is_option"] & (dims.coach_feasible(t) if guard else True)
        out = C.coach_choice(t, model)
        np.testing.assert_allclose(out["priority_score"], u.where(allowed), rtol=1e-12)
        best = u.where(allowed).groupby([t["match_id"], t["event_id"]]).idxmax()
        assert set(out.index[out["is_best_priority"]]) == set(best)
    assert (C.coach_choice(t, C.declare_coach_model(w, t, guard=False))["ev_cost"] >= 0).all()


def test_evaluate_plot_compliance_and_mode2_take_a_coach_model(tree: Tree) -> None:
    every = pd.concat([E.evaluate_pass(int(m), e, outputs=tree.outputs, opendata=tree.opendata)
                       for m, e in KEYS_OF_PASSES])
    model = C.declare_coach_model({"progression": 1.0, "receiver_pressure": -1.0}, every, name="my coach")
    t = E.evaluate_possession(1, 1, priorities=model, outputs=tree.outputs, opendata=tree.opendata)
    ref = E.evaluate_possession(1, 1, priorities="progress", outputs=tree.outputs, opendata=tree.opendata)
    assert t.drop(columns="ev_cost_vs_normal").columns.tolist() == ref.columns.tolist()
    r = dims.priority_compliance(t, by=())
    assert r["n_passes"].iloc[0] == t.drop_duplicates(["match_id", "event_id"])["follows_priority"].notna().sum()
    direct = C.coach_choice(t.drop(columns=["possession_id", "pass_number"]), model)
    pd.testing.assert_series_equal(direct["is_best_priority"], t["is_best_priority"])
    rows = every[every["event_id"] == EVENT].assign(ev_fold_sd=0.0, d_pass_fold_sd=0.0, n_folds=1)
    mode2 = apply_priorities(rows, Bundle(Path("unused"), {}), model)
    assert mode2.columns.tolist()[-len(MODE2_COLUMNS):] == MODE2_COLUMNS
    pd.testing.assert_series_equal(mode2["is_best_priority"], C.coach_choice(rows, model)["is_best_priority"])


def test_the_animation_stars_the_coach_models_pick(tree: Tree) -> None:
    every = pd.concat([E.evaluate_pass(int(m), e, outputs=tree.outputs, opendata=tree.opendata)
                       for m, e in KEYS_OF_PASSES])
    model = C.declare_coach_model({"progression": 1.0}, every, guard=False, name="my coach")
    assert A._label(model) == ("my coach", "coach model, weights per within-set SD: progression +1")
    plan = A.animation_plan(1, EVENT, priorities=model, outputs=tree.outputs, opendata=tree.opendata)
    seg = plan[plan["stage"] == "priority"]
    best = E.evaluate_pass(1, EVENT, priorities=model, outputs=tree.outputs, opendata=tree.opendata)
    best = best[best["is_best_priority"]].iloc[0]
    assert seg.iloc[-1]["star_receiver_id"] == best["receiver_id"]
    assert (seg["priority"] == "my coach").all()


def test_the_fit_recovers_known_weights_and_its_intervals_cover_them() -> None:
    t = synthetic_table(1, 3000)
    truth = true_model(t)
    labels = C.simulate_coach_labels(t, truth, 3000, seed=2)
    fit = C.fit_coach_model(labels, t, FEATURES, guard=False)
    s = fit.summary().set_index("feature")
    w = pd.Series(TRUE)
    assert (np.abs(s["weight"] - w) < 4 * s["se"]).all()
    assert ((s["ci_lo"] < w) & (w < s["ci_hi"])).sum() >= 3
    assert fit.n_labels == 3000 and fit.n_matches == 20 and fit.penalty == P.API_COACH_FIT_PENALTY.value
    assert s["scale"].to_dict() == pytest.approx(truth.scales, rel=1e-12)
    agree = (C.coach_choice(t, fit)["is_best_priority"] == C.coach_choice(t, truth)["is_best_priority"]).mean()
    assert agree > 0.97


def test_the_unpenalised_fit_is_the_battery_conditional_logit() -> None:
    t = synthetic_table(3, 800)
    labels = C.simulate_coach_labels(t, true_model(t), 800, seed=4)
    fit = C.fit_coach_model(labels, t, FEATURES, guard=False, penalty="none")
    d = C.design(t, FEATURES, False)
    s = np.array([fit.scales[f] for f in FEATURES])
    pi, ci = C._label_slots(labels, d, t)
    beta, _, converged = BT.clogit(d.x[pi] / s, 0.0, d.mask[pi], ci)
    assert converged
    np.testing.assert_allclose([fit.weights[f] for f in FEATURES], beta, rtol=0, atol=1e-7)
    firth = C.fit_coach_model(labels, t, FEATURES, guard=False)
    assert np.max(np.abs(np.array(list(firth.weights.values())) - beta)) < 0.1


def test_firth_stays_finite_when_a_consistent_coach_separates_the_options() -> None:
    t = synthetic_table(5, 25)
    rule = true_model(t, {"progression": 1.0, "receiver_pressure": -1.0})
    labels = (C.coach_choice(t, rule).loc[lambda x: x["is_best_priority"], ["match_id", "event_id", "receiver_id"]])
    with pytest.raises(RuntimeError):
        C.fit_coach_model(labels, t, ["progression", "receiver_pressure"], guard=False, penalty="none")
    fit = C.fit_coach_model(labels, t, ["progression", "receiver_pressure"], guard=False)
    assert all(np.isfinite(v) for v in fit.weights.values())
    assert fit.weights["progression"] > 0 > fit.weights["receiver_pressure"]
    picks = C.coach_choice(t, fit)
    assert (picks.loc[picks["is_best_priority"], "receiver_id"].to_numpy() == labels["receiver_id"].to_numpy()).all()


def test_fewer_labels_give_wider_intervals_and_labels_needed_is_learned_by_simulation() -> None:
    t = synthetic_table(6, 1500)
    truth = true_model(t)
    power = C.label_power(t, truth, sizes=[40, 160, 640], reps=25, seed=7)
    assert power.columns.tolist() == C.POWER_COLUMNS
    width = power.pivot(index="n_labels", columns="feature", values="mean_ci_half_width")
    assert (width.diff().dropna() < 0).all().all()
    nonzero = power[power["true_weight"] != 0].pivot(index="n_labels", columns="feature", values="power")
    assert (nonzero.loc[640] >= nonzero.loc[40]).all()
    per_size = power.groupby("n_labels").first()
    assert per_size["agreement"].is_monotonic_increasing and (per_size["agreement_se"] > 0).all()
    assert per_size["self_agreement"].nunique() == 1 and 0 < per_size["self_agreement"].iloc[0] < 1
    q = student_t.ppf(0.5 + P.STEP5_CI_LEVEL.value / 2, per_size["n_fits"] - 1)
    upper = per_size["agreement"] + q * per_size["agreement_se"]
    reached = upper[upper >= P.API_COACH_STABILITY.value].index
    assert C.labels_needed(power) == (int(reached.min()) if len(reached) else None)
    zero = power[power["feature"] == "p_success"]
    assert zero["power"].isna().all() and (zero["share_excludes_zero"] <= 0.25).all()


def test_labels_needed_is_the_first_size_whose_recommendations_are_stable_whatever_the_power() -> None:
    target = P.API_COACH_STABILITY.value
    power = pd.DataFrame({"n_labels": np.repeat([10, 20, 40], 2), "true_weight": [1.0, 0.01] * 3,
                          "power": [0.9, 0.05] * 3,
                          "agreement": np.repeat([target - 0.2, target - 0.05, target + 0.01], 2),
                          "agreement_se": np.repeat([0.01, 0.01, 0.01], 2),
                          "n_fits": 50, "n_intervals": 50})
    assert C.labels_needed(power) == 40
    assert C.labels_needed(power[power["n_labels"] < 40]) is None
    assert C.labels_needed(power.assign(agreement_se=np.repeat([0.01, 0.03, 0.01], 2))) == 20
    failed = power.assign(n_fits=0, n_intervals=0, agreement=np.nan, agreement_se=np.nan)
    assert C.labels_needed(failed) == C.ALL_FAILED != C.NOT_IDENTIFIABLE
    assert C.labels_needed(power.assign(n_intervals=0)) == C.NOT_IDENTIFIABLE


def test_labels_from_one_match_have_weights_but_no_interval() -> None:
    t = synthetic_table(8, 300, n_matches=1)
    labels = C.simulate_coach_labels(t, true_model(t), 300, seed=9)
    fit = C.fit_coach_model(labels, t, FEATURES, guard=False)
    s = fit.summary()
    assert fit.n_matches == 1 and s["weight"].notna().all()
    assert s[["se", "ci_lo", "ci_hi"]].isna().all().all()


def test_a_saved_model_loads_back_and_recommends_the_same_options(tmp_path: Path) -> None:
    t = synthetic_table(10, 400, n_matches=1)
    fit = C.fit_coach_model(C.simulate_coach_labels(t, true_model(t), 200, seed=11), t, FEATURES, guard=True,
                            check=False)
    path = fit.save(tmp_path / "coach" / "model.json")
    assert json.loads(path.read_text())["se"]["ev"] is None
    back = C.CoachModel.load(path)
    assert back.weights == fit.weights and back.scales == fit.scales and back.guard is True
    assert back.name == "learned" and back.n_labels == 200 and np.isnan(back.se["ev"])
    pd.testing.assert_frame_equal(C.coach_choice(t, back), C.coach_choice(t, fit))
    declared = C.declare_coach_model({"progression": 2.0}, t)
    assert C.CoachModel.load(declared.save(tmp_path / "d.json")) == declared


def test_a_guarded_model_learns_over_every_option_and_recommends_within_the_feasible_set() -> None:
    t = synthetic_table(12, 1200)
    truth = true_model(t, guard=True)
    labels = C.simulate_coach_labels(t, truth, 600, seed=13)
    feasible = t[dims.coach_feasible(t)][["match_id", "event_id", "receiver_id"]]
    assert len(labels.merge(feasible)) < len(labels)
    fit = C.fit_coach_model(labels, t, FEATURES, guard=True, check=False)
    s = fit.summary().set_index("feature")
    assert ((s["ci_lo"] < pd.Series(TRUE)) & (pd.Series(TRUE) < s["ci_hi"])).sum() >= 3
    picks = C.coach_choice(t, fit)
    assert dims.coach_feasible(picks)[picks["is_best_priority"]].all()
    assert (picks["ev_cost_vs_normal"] <= 1e-12).all()
    four = C.simulate_coach_labels(t, truth, 100, matches=4, seed=14)
    assert four["match_id"].nunique() <= 4


@pytest.fixture
def labelled() -> tuple[pd.DataFrame, pd.DataFrame]:
    t = synthetic_table(15, 200)
    return t, C.simulate_coach_labels(t, true_model(t), 150, seed=16)


@pytest.mark.parametrize("change, message", [
    (lambda lab: lab.drop(columns="receiver_id"), "missing"),
    (lambda lab: pd.concat([lab, lab.iloc[:1]]), "one label per pass"),
    (lambda lab: lab.assign(event_id=lab["event_id"].where(lab.index > 0, "9_999")), "not in the table"),
    (lambda lab: lab.assign(receiver_id=lab["receiver_id"].where(lab.index > 0, 999)), "not a teammate row"),
    (lambda lab: lab.iloc[:0], "no labels"),
    (lambda lab: lab.assign(receiver_id=lab["receiver_id"].astype(float).where(lab.index > 0)), "missing values"),
])
def test_malformed_labels_raise(labelled, change, message) -> None:
    t, labels = labelled
    with pytest.raises(ValueError, match=message):
        C.fit_coach_model(change(labels), t, FEATURES, guard=False)


def test_labels_below_the_normal_players_ev_are_accepted_whatever_the_guard(labelled) -> None:
    t, _ = labelled
    infeasible = t[t["is_option"] & ~dims.coach_feasible(t)].drop_duplicates(["match_id", "event_id"])
    labels = infeasible[["match_id", "event_id", "receiver_id"]].head(60)
    assert P.API_COACH_MODEL_GUARD.value is False
    default = C.fit_coach_model(labels, t, FEATURES, check=False)
    assert default.n_labels == 60 and default.guard is False
    guarded = C.fit_coach_model(labels, t, FEATURES, guard=True, check=False)
    assert guarded.guard is True and guarded.weights == default.weights
    assert C.declare_coach_model({"ev": 1.0}, t).guard is False
    with pytest.raises(ValueError, match="outside the coach model's choice set"):
        C.fit_coach_model(labels, t.assign(is_option=t["receiver_id"] != labels["receiver_id"].iloc[0]), FEATURES,
                          check=False)


def test_a_coach_model_reports_its_ev_cost_against_the_best_and_the_normal_player() -> None:
    t = synthetic_table(30, 300)
    for guard in (False, True):
        out = C.coach_choice(t, C.declare_coach_model({"progression": 1.0}, t, guard=guard))
        keys = [out["match_id"], out["event_id"]]
        pick = out["ev"].where(out["is_best_priority"]).groupby(keys).transform("max")
        normal = out["ev"].where(dims.normal_player_choice(out)).groupby(keys).transform("max")
        best = out["ev"].where(out["is_best_ev"]).groupby(keys).transform("max")
        np.testing.assert_allclose(out["ev_cost_vs_normal"], normal - pick, rtol=0, atol=1e-15)
        np.testing.assert_allclose(out["ev_cost"], best - pick, rtol=0, atol=1e-15)
        assert (out["ev_cost_vs_normal"] > 0).any() != guard
        r = dims.priority_compliance(out, by=())
        assert {"mean_ev_cost_vs_normal", "mean_ev_cost_vs_normal_lo", "mean_ev_cost_vs_normal_hi"} <= set(r.columns)
        per_pass = out.drop_duplicates(["match_id", "event_id"])
        np.testing.assert_allclose(r["mean_ev_cost_vs_normal"], per_pass["ev_cost_vs_normal"].mean(), rtol=1e-12)
    preset = dims.add_priority_columns(t, dims.resolve_priorities("progress"))
    assert "ev_cost_vs_normal" not in preset.columns
    assert dims.priority_compliance(preset, by=()).columns.tolist() == dims.COMPLIANCE_COLUMNS


def test_label_power_with_labels_from_one_match_has_no_interval_and_no_labels_needed() -> None:
    import warnings
    t = synthetic_table(31, 400)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        power = C.label_power(t, true_model(t), sizes=[15], reps=5, matches=1, seed=1)
    for c in ("coverage", "power", "share_excludes_zero", "mean_ci_half_width"):
        assert power[c].isna().all(), c
    assert (power["n_intervals"] == 0).all() and power["mean_weight"].notna().all()
    assert C.labels_needed(power) == C.NOT_IDENTIFIABLE


def test_the_fit_warns_when_its_recommendations_are_unstable() -> None:
    t = synthetic_table(32, 3000)
    few = C.simulate_coach_labels(t, true_model(t), 12, seed=3)
    with pytest.warns(C.CoachLabelWarning, match="held-out passes"):
        fit = C.fit_coach_model(few, t, FEATURES)
    check = C.check_labels(fit, t, reps=40, seed=4)
    assert check.columns.tolist() == C.CHECK_COLUMNS and len(check) == 1
    r = check.iloc[0]
    assert r["n_labels"] == 12 and r["agreement_target"] == P.API_COACH_STABILITY.value
    assert r["agreement_now"] <= r["agreement_hi_now"] < r["agreement_target"]
    assert r["labels_needed"] is None or r["labels_needed"] > 12


def test_a_weight_near_zero_does_not_make_the_fit_warn() -> None:
    import warnings
    t = synthetic_table(32, 3000)
    labels = C.simulate_coach_labels(t, true_model(t, {"ev": 2.0, "progression": 2.0, "p_success": 0.0}), 400,
                                     seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", C.CoachLabelWarning)
        fit = C.fit_coach_model(labels, t, ["ev", "progression", "p_success"])
    s = fit.summary().set_index("feature")
    assert s.loc["p_success", "ci_lo"] < 0 < s.loc["p_success", "ci_hi"]
    np.testing.assert_allclose(s["ci_half_width"], (s["ci_hi"] - s["ci_lo"]) / 2)
    r = C.check_labels(fit, t, reps=40, seed=4).iloc[0]
    assert r["agreement_hi_now"] >= r["agreement_target"] and r["more_labels"] == 0


def test_the_check_simulates_the_match_structure_of_the_real_labels(monkeypatch, tmp_path: Path) -> None:
    t = synthetic_table(34, 2000)
    counts = {3: 30, 7: 12, 11: 6}
    picks = C.coach_choice(t, true_model(t)).loc[lambda x: x["is_best_priority"]]
    labels = pd.concat([picks[picks["match_id"] == m].head(c) for m, c in counts.items()])
    fit = C.fit_coach_model(labels[["match_id", "event_id", "receiver_id"]], t, FEATURES, check=False)
    assert fit.label_counts == counts
    assert C.CoachModel.load(fit.save(tmp_path / "m.json")).label_counts == counts
    drawn = []
    real = C._structured
    monkeypatch.setattr(C, "_structured", lambda d, c, k, rng: drawn.append(
        pd.Series(d.match[real(d, c, k, rng)]).value_counts().to_dict()) or real(d, c, k, rng))
    power = C.label_power(t, fit, sizes=[48, 96], reps=3, label_counts=counts, seed=2)
    assert drawn[:3] == [counts] * 3 and drawn[3:] == [{m: 2 * c for m, c in counts.items()}] * 3
    per_size = power.groupby("n_labels").first()
    assert (per_size["matches"] == 3).all()
    assert per_size[["agreement_same_matches", "agreement_other_matches"]].notna().all().all()
    np.testing.assert_allclose(per_size["agreement"], per_size["agreement_other_matches"])
    seen = []
    monkeypatch.setattr(C, "label_power", lambda *a, **k: seen.append(k) or power[power["n_labels"] == 48])
    r = C.check_labels(fit, t, reps=3).iloc[0]
    assert seen[0]["label_counts"] == counts and "matches" not in seen[0]
    assert np.isfinite(r["agreement_same_now"]) and r["agreement_now"] == r["agreement_other_now"]
    monkeypatch.undo()
    with pytest.raises(ValueError, match="whole multiple"):
        C.label_power(t, fit, sizes=[50], reps=1, label_counts=counts)
    with pytest.raises(ValueError, match="labels in match 3"):
        C.label_power(t, fit, reps=1, label_counts={3: 10_000})


def test_the_check_caps_a_match_with_more_labels_than_passes_with_two_options(recwarn) -> None:
    t = synthetic_table(36, 1200)
    in_match = t["match_id"] == 3
    keys = t.loc[in_match, "event_id"].drop_duplicates()
    single = t["event_id"].isin(keys.iloc[3:]) & (t["receiver_id"] > 1)
    t = t.assign(is_option=~single)
    counts = {3: 6, 7: 6, 11: 6}
    model = true_model(t)
    fit = C.CoachModel(model.weights, model.scales, model.guard, n_labels=18, n_matches=3, label_counts=counts)
    r = C.check_labels(fit, t, reps=4, seed=1).iloc[0]
    assert np.isfinite(r["agreement_now"])
    C._warn_short(C.check_labels(fit, t, reps=4, seed=1))
    assert not any("nan" in str(w.message) for w in recwarn.list)


def test_labels_needed_says_when_every_simulated_fit_failed() -> None:
    t = synthetic_table(33, 400)
    power = C.label_power(t, true_model(t), sizes=[1], reps=4, seed=1, penalty="none")
    assert (power["n_fits"] == 0).all() and (power["n_failed"] == 4).all()
    assert C.labels_needed(power) == C.ALL_FAILED


def test_the_fit_checks_labels_from_one_match_apart() -> None:
    t = synthetic_table(32, 3000)
    one = C.simulate_coach_labels(t, true_model(t, {"ev": 1.0}), 60, matches=1, seed=6)
    with pytest.warns(C.CoachLabelWarning, match="one match"):
        single = C.fit_coach_model(one, t, ["ev"])
    assert (C.check_labels(single, t, reps=5)["labels_needed"] == C.NOT_IDENTIFIABLE).all()


def test_the_option_table_of_a_match_or_of_the_run_is_public(tree: Tree) -> None:
    from analytics_cup import option_table
    one = option_table(1, outputs=tree.outputs, opendata=tree.opendata)
    ref = pd.concat([E.evaluate_pass(1, e, outputs=tree.outputs, opendata=tree.opendata)
                     for m, e in KEYS_OF_PASSES if m == 1], ignore_index=True)
    pd.testing.assert_frame_equal(one.sort_values(["event_id", "receiver_id"]).reset_index(drop=True),
                                  ref.sort_values(["event_id", "receiver_id"]).reset_index(drop=True))
    run = option_table(outputs=tree.outputs, opendata=tree.opendata, priorities="progress")
    assert set(zip(run["match_id"], run["event_id"])) == set(KEYS_OF_PASSES)
    assert run["receiver_name"].notna().any() and "follows_priority" in run.columns
    with pytest.raises(ValueError):
        option_table(99, outputs=tree.outputs, opendata=tree.opendata)


def test_bad_features_weights_and_penalties_raise(labelled) -> None:
    t, labels = labelled
    with pytest.raises(ValueError, match="unknown coach-model features"):
        C.fit_coach_model(labels, t, ["ev", "shirt_colour"], guard=False)
    with pytest.raises(ValueError, match="repeated"):
        C.fit_coach_model(labels, t, ["ev", "ev"], guard=False)
    with pytest.raises(ValueError, match="at least one feature"):
        C.fit_coach_model(labels, t, [], guard=False)
    with pytest.raises(ValueError, match="penalty"):
        C.fit_coach_model(labels, t, FEATURES, guard=False, penalty="ridge")
    with pytest.raises(ValueError, match="does not vary within option sets"):
        C.fit_coach_model(labels, t.assign(p_success=np.repeat(np.arange(200) / 200, 8)), FEATURES, guard=False)
    with pytest.raises(ValueError, match="non-zero weight"):
        C.declare_coach_model({"ev": 0.0}, t)
    with pytest.raises(ValueError, match="finite"):
        C.declare_coach_model({"ev": np.inf}, t)
    with pytest.raises(ValueError, match="scales"):
        C.CoachModel(weights={"ev": 1.0}, scales={"progression": 1.0})


def test_features_the_labels_cannot_identify_raise() -> None:
    t = synthetic_table(17, 100)
    collinear = t.assign(p_success=t["dim_ev"] * 3.0)
    labels = C.simulate_coach_labels(t, true_model(t, {"ev": 1.0}), 80, seed=18)
    with pytest.raises(ValueError, match="not identified"):
        C.fit_coach_model(labels, collinear, ["ev", "p_success"], guard=False)
    two_options = t.assign(is_option=(t["event_id"] != "8_0") | (t["receiver_id"] <= 2))
    one = pd.DataFrame({"match_id": [1], "event_id": ["8_0"], "receiver_id": [2]})
    with pytest.raises(ValueError, match="not identified"):
        C.fit_coach_model(one, two_options, FEATURES, guard=False)
    single = C.fit_coach_model(one, t, FEATURES, guard=False).summary()
    assert single["weight"].notna().all() and single["ci_lo"].isna().all()


def test_a_model_file_of_another_format_raises(tmp_path: Path) -> None:
    t = synthetic_table(20, 50)
    d = C.declare_coach_model({"ev": 1.0}, t).to_dict()
    (tmp_path / "m.json").write_text(json.dumps(d | {"format": 99}))
    with pytest.raises(ValueError, match="format"):
        C.CoachModel.load(tmp_path / "m.json")
    (tmp_path / "n.json").write_text(json.dumps({k: v for k, v in d.items() if k != "scales"}))
    with pytest.raises(ValueError, match="missing"):
        C.CoachModel.load(tmp_path / "n.json")


def test_the_coach_model_params_are_declared() -> None:
    for name in ("API_COACH_MODEL_FEATURES", "API_COACH_MODEL_DEFAULT_FEATURES", "API_COACH_MODEL_GUARD",
                 "API_COACH_MODEL_SCALE", "API_COACH_FIT_PENALTY", "API_COACH_SE", "API_COACH_STABILITY",
                 "API_COACH_SIM_SIZES", "API_COACH_SIM_REPS", "API_COACH_MODEL_FORMAT", "API_COACH_MAXIT",
                 "API_COACH_MAX_HALVINGS", "API_COACH_CHECK_REPS", "API_LABEL_MIN_LEAD_S", "API_LABEL_FREEZE_S",
                 "API_LABEL_SEED"):
        assert getattr(P, name).tag in P.TAGS
    assert set(P.API_COACH_MODEL_DEFAULT_FEATURES.value) <= set(C.coach_features())
    assert P.API_COACH_FIT_PENALTY.value in C.PENALTIES
