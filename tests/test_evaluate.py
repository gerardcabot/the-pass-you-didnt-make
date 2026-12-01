import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analytics_cup import dimensions as dims
from analytics_cup import evaluate as E
from analytics_cup import params as P
from conftest import ROOT

V, Q, QV = P.API_EV_VARIANT.value, P.STEP5_SUPPORT_Q_MAIN.value, P.STEP5_V2_VIABLE_Q_MAIN.value
RUN_ENV = "AC_TEST_RUN_OUTPUTS"
PRETEST_DIMS_ENV = "AC_TEST_PRETEST_DIMS"
HALF = {1: 52.5, 2: 53.0}


@dataclass
class Tree:
    outputs: Path
    opendata: Path
    options: pd.DataFrame
    nodes: np.ndarray


PASSES = [
    dict(match_id=1, event_id="8_1", passer_id=1, team_id=10, period=1, frame_start=100, frame=110, minute_start=1,
         pass_outcome="successful", chosen=2, verdict=1.0, few=1.0),
    dict(match_id=1, event_id="8_3", passer_id=1, team_id=10, period=1, frame_start=130, frame=140, minute_start=2,
         pass_outcome="unsuccessful", chosen=3, verdict=0.0, few=np.nan),
    dict(match_id=2, event_id="8_1", passer_id=1, team_id=10, period=1, frame_start=100, frame=110, minute_start=1,
         pass_outcome="successful", chosen=4, verdict=0.0, few=np.nan),
]
MATES, OPPONENTS = (2, 3, 4), (21, 22, 23)


def build_tree(root: Path) -> Tree:
    rng = np.random.default_rng(0)
    cache = root / "outputs" / "cache"
    cache.mkdir(parents=True)
    opt, prow = [], []
    for ps in PASSES:
        for k, pid in enumerate(MATES):
            offside = ps["event_id"] == "8_1" and ps["match_id"] == 1 and pid == 4
            opt.append(dict(match_id=ps["match_id"], event_id=ps["event_id"], player_id=pid,
                            is_receiver=pid == ps["chosen"], is_option=not offside, offside=offside,
                            x=float(5 * k), y=float(3 * k), p_step3=rng.uniform(0.3, 0.9),
                            p_step3_v5=rng.uniform(0.3, 0.9), f=rng.uniform(0.5, 1.0),
                            V_success=rng.uniform(0.0, 0.05), V_loss_dest=rng.uniform(-0.1, 0.0),
                            V_feas=rng.uniform(-0.05, 0.0), pi_raw=rng.uniform(0.1, 1.0), viable=k != 1))
    o = pd.DataFrame(opt)
    o["EV"] = (o["f"] * (o["p_step3"] * o["V_success"] + (1 - o["p_step3"]) * o["V_loss_dest"])
               + (1 - o["f"]) * o["V_feas"])
    o["pi_raw"] = np.where(o["is_option"], o["pi_raw"], 0.0)
    o["pi"] = o["pi_raw"] / o.groupby(["match_id", "event_id"])["pi_raw"].transform("sum")
    for ps in PASSES:
        g = o[(o["match_id"] == ps["match_id"]) & (o["event_id"] == ps["event_id"])]
        typ = float((g["pi"] * np.where(g["is_option"], g["EV"], 0.0)).sum())
        evc = float(g.loc[g["is_receiver"], "EV"].iloc[0])
        best = int(g.loc[g["EV"].where(g["is_option"]).idxmax(), "player_id"])
        prow.append({**{k: ps[k] for k in ("match_id", "event_id", "passer_id", "team_id", "period", "frame",
                                             "frame_start", "minute_start", "pass_outcome")},
                     f"EV_chosen_{V}": evc, f"EV_typical_{V}": typ, f"D_{V}": evc - typ, f"best_player_{V}": best,
                     f"verdict_{V}_q{Q:g}": ps["verdict"], f"ahogado_{V}_q{Q:g}_v{QV:g}": ps["few"]})
    pd.DataFrame(prow).to_parquet(cache / f"{P.API_PASS_FILE.value}.parquet")
    o.rename(columns={"EV": f"EV_{V}"})[E.OKEYS + ["is_receiver", "is_option", "offside", "viable", "x", "y", "pi",
                                                   f"EV_{V}"]].to_parquet(cache / f"{P.API_OPTION_FILE.value}.parquet")
    o[E.OKEYS + ["p_step3", "p_step3_v5", "f", "V_success", "V_loss_dest", "V_feas", "EV"]].to_parquet(
        cache / f"{P.API_VALUE_FILE.value}.parquet")
    dest = o[E.OKEYS].sort_values("match_id", ascending=False, kind="stable").reset_index(drop=True)
    dest["dest_x_v2"], dest["dest_y_v2"] = 10.0 + np.arange(len(dest)), -5.0 - np.arange(len(dest))
    dest["ball_x"] = np.where(dest["event_id"] == "8_1", -3.0, 4.0)
    dest["ball_y"] = np.where(dest["event_id"] == "8_1", 7.0, -2.0)
    dest.to_parquet(cache / f"{P.API_DEST_FILE.value}.parquet")
    nn = np.r_[0.05, rng.uniform(0.5, 15.0, len(o) - 1)]
    ctx = o[E.OKEYS].assign(nn_def_d=nn.astype(np.float32))
    ctx["d1a"] = -np.log(np.maximum(ctx["nn_def_d"].to_numpy(float), P.PI_CTX_FLOOR_M.value))
    ctx.iloc[::-1].to_parquet(cache / f"{P.PI_CTX_FILE.value}.parquet")
    meta = [dict(match_id=m, event_id=f"8_{k}", half_len=h) for m, h in HALF.items() for k in range(3)]
    pd.DataFrame(meta).to_parquet(cache / f"{P.API_GOAL_FILE.value}.parquet")
    st = pd.DataFrame({"opt_row": np.arange(len(dest)), "nn_def_d": 1.0 + np.arange(len(dest))})
    stem = P.API_STATE_GLOB.value.replace("*.parquet", "")
    st.iloc[::2].to_parquet(cache / f"{stem}0.parquet")
    st.iloc[1::2].to_parquet(cache / f"{stem}1.parquet")
    nodes = rng.uniform(0.0, 2.0, (len(o), 4)).astype(np.float32)
    np.savez_compressed(cache / P.API_TURN_FILE.value, match_id=o["match_id"].to_numpy(),
                        event_id=o["event_id"].to_numpy().astype(str), player_id=o["player_id"].to_numpy(),
                        **{P.API_TURN_VARIANT.value: nodes})
    pd.DataFrame([dict(match_id=1, event_id="8_1", passer_id=1, period=1, chosen_scanned=True, n_scanned=2)]).to_csv(
        root / "outputs" / P.API_PERCEPTION_FILE.value, index=False)
    pl = []
    for ps in PASSES:
        for pid in (1,) + MATES + OPPONENTS:
            k = MATES.index(pid) if pid in MATES else None
            pl.append(dict(match_id=ps["match_id"], event_id=ps["event_id"], player_id=pid, is_attacker=pid < 20,
                           is_passer=pid == 1, x=float(pid % 7) if k is None else float(5 * k),
                           y=float(pid % 5) if k is None else float(3 * k)))
    pd.DataFrame(pl).to_parquet(cache / f"{P.API_PLAYERS_FILE.value}.parquet")
    od = root / "opendata"
    md = od / "matches" / "1"
    md.mkdir(parents=True)
    players = [dict(id=p, short_name=f"P{p}", number=p, team_id=10 if p < 20 else 20) for p in (1,) + MATES + OPPONENTS]
    (md / "1_match.json").write_text(json.dumps(dict(pitch_length=105.0, pitch_width=68.0, players=players)))
    ev = pd.DataFrame([("8_0", 0, "player_possession", 10, 1, 80, 99, None),
                       ("7_0", 1, "passing_option", 10, 1, 85, 85, None),
                       ("8_1", 2, "player_possession", 10, 1, 100, 110, None),
                       ("8_3", 3, "player_possession", 10, 1, 130, 140, None),
                       ("8_2", 4, "player_possession", 20, 1, 150, 160, None),
                       ("8_4", 5, "player_possession", 10, 1, 170, 180, None),
                       ("8_5", 6, "player_possession", 10, 1, 190, 200, "throw_in_for")],
                      columns=["event_id", "index", "event_type", "team_id", "period", "frame_start", "frame_end",
                               "game_interruption_before"])
    ev.to_csv(md / "1_dynamic_events.csv", index=False)
    return Tree(root / "outputs", od, o, nodes)


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    return build_tree(tmp_path)


def test_one_row_per_teammate_with_the_documented_columns(tree):
    t = E.evaluate_pass(1, "8_1", outputs=tree.outputs, opendata=tree.opendata)
    assert list(t.columns) == E.BASE_COLUMNS + ["dim_ev", "dim_receiver_pressure", "dim_progression",
                                                "priority_score", "is_best_priority", "ev_cost", "follows_priority",
                                                "ev_cost_of_choice_vs_priority"]
    assert len(t) == len(MATES) and t["receiver_id"].tolist() == list(MATES)
    assert t["passer_name"].unique().tolist() == ["P1"] and t["receiver_name"].tolist() == ["P2", "P3", "P4"]
    assert t["receiver_number"].tolist() == list(MATES)


def test_values_come_from_the_cached_files(tree):
    t = E.evaluate_pass(1, "8_1", outputs=tree.outputs, opendata=tree.opendata)
    o = tree.options[(tree.options["match_id"] == 1) & (tree.options["event_id"] == "8_1")].reset_index(drop=True)
    np.testing.assert_allclose(t["ev"], o["EV"])
    np.testing.assert_allclose(t["p_success"], o["p_step3"])
    np.testing.assert_allclose(t["p_success_no_turn"], o["p_step3_v5"])
    np.testing.assert_allclose(t["pi"], o["pi"])
    chosen = t[t["chosen"]].iloc[0]
    assert chosen["receiver_id"] == 2
    assert chosen["d_if_chosen"] == pytest.approx(chosen["d_pass"])
    assert np.isnan(t.loc[~t["is_option"], "d_if_chosen"]).all()
    rows = np.flatnonzero((tree.options["match_id"] == 1) & (tree.options["event_id"] == "8_1"))
    np.testing.assert_allclose(t["turn_delay_s"], tree.nodes[rows].astype(float).mean(1))


def test_reception_point_and_defender_distance_follow_opt_row(tree):
    t = E.evaluate_pass(1, "8_3", outputs=tree.outputs, opendata=tree.opendata)
    dest = pd.read_parquet(tree.outputs / "cache" / f"{P.API_DEST_FILE.value}.parquet")
    dest["opt_row"] = np.arange(len(dest))
    exp = t[["receiver_id"]].merge(dest[(dest["match_id"] == 1) & (dest["event_id"] == "8_3")],
                                   left_on="receiver_id", right_on="player_id")
    np.testing.assert_allclose(t["def_dist_at_reception"], 1.0 + exp["opt_row"])
    np.testing.assert_allclose(t["dest_x"], exp["dest_x_v2"])


def test_best_option_excludes_options_outside_the_set(tree):
    t = E.evaluate_pass(1, "8_1", outputs=tree.outputs, opendata=tree.opendata)
    assert t["is_best_ev"].sum() == 1 and not t.loc[~t["is_option"], "is_best_ev"].any()
    assert t.loc[t["is_option"], "ev"].max() == t.loc[t["is_best_ev"], "ev"].iloc[0]
    assert t["is_best_priority"].tolist() == t["is_best_ev"].tolist()


def test_support_verdict_and_perception(tree):
    a = E.evaluate_pass(1, "8_1", outputs=tree.outputs, opendata=tree.opendata)
    b = E.evaluate_pass(1, "8_3", outputs=tree.outputs, opendata=tree.opendata)
    assert a["no_good_option"].all() and (a["no_good_option_kind"] == "few_viable_lines").all()
    assert not b["no_good_option"].any() and b["no_good_option_kind"].isna().all()
    assert a["perception_chosen_scanned"].all() and (a["perception_n_scanned"] == 2).all()
    assert b["perception_chosen_scanned"].isna().all() and b["perception_n_scanned"].isna().all()


def test_frame_selects_the_pass_whose_possession_holds_it(tree):
    t = E.evaluate_pass(1, frame=135, outputs=tree.outputs, opendata=tree.opendata)
    assert t["event_id"].unique().tolist() == ["8_3"]
    with pytest.raises(ValueError, match="nearest: event 8_3"):
        E.evaluate_pass(1, frame=150, outputs=tree.outputs)


def test_bad_requests_raise(tree):
    with pytest.raises(ValueError, match="not an open-play pass"):
        E.evaluate_pass(1, "8_2", outputs=tree.outputs)
    with pytest.raises(ValueError, match="exactly one"):
        E.evaluate_pass(1, "8_1", frame=105, outputs=tree.outputs)
    with pytest.raises(FileNotFoundError):
        E.evaluate_pass(1, "8_1", outputs=tree.outputs.parent / "nowhere")


def test_names_are_missing_without_the_open_data(tree, tmp_path):
    t = E.evaluate_pass(1, "8_1", outputs=tree.outputs, opendata=tmp_path / "empty")
    assert t["receiver_name"].isna().all() and t["receiver_number"].isna().all()


def test_inconsistent_files_are_refused(tree):
    f = tree.outputs / "cache" / f"{P.API_OPTION_FILE.value}.parquet"
    o = pd.read_parquet(f)
    o.loc[0, f"EV_{V}"] += 0.01
    o.to_parquet(f)
    with pytest.raises(RuntimeError, match="inconsistent"):
        E.evaluate_pass(1, "8_1", outputs=tree.outputs)


def test_missing_values_in_the_value_file_are_refused(tree):
    f = tree.outputs / "cache" / f"{P.API_VALUE_FILE.value}.parquet"
    v = pd.read_parquet(f)
    v.loc[1, "V_loss_dest"] = np.nan
    v.to_parquet(f)
    with pytest.raises(RuntimeError, match="v_loss"):
        E.evaluate_pass(1, "8_1", outputs=tree.outputs)


def test_a_rewritten_state_file_is_read_again(tree):
    before = E.evaluate_pass(1, "8_1", outputs=tree.outputs)["def_dist_at_reception"].to_numpy()
    for f in (tree.outputs / "cache").glob(P.API_STATE_GLOB.value):
        s = pd.read_parquet(f)
        s["nn_def_d"] += 100.0
        s.to_parquet(f)
        os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10**9))
    after = E.evaluate_pass(1, "8_1", outputs=tree.outputs)["def_dist_at_reception"].to_numpy()
    np.testing.assert_allclose(after, before + 100.0)


def test_api_imports_and_runs_without_opendata_dir(tree):
    code = ("import os, sys; os.environ.pop('OPENDATA_DIR', None); "
            "from analytics_cup import evaluate_pass; "
            f"t = evaluate_pass(1, '8_1', outputs={str(tree.outputs)!r}, opendata={str(tree.opendata)!r}); "
            "print(len(t), t['passer_name'].iloc[0], 'analytics_cup.config' in sys.modules)")
    env = {k: v for k, v in os.environ.items() if k != "OPENDATA_DIR"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tree.outputs,
                       env=dict(env, PYTHONPATH=str(ROOT / "src")))
    assert r.stdout.split() == [str(len(MATES)), "P1", "False"], r.stderr[-2000:]


def test_plot_refuses_a_table_from_another_run(tree):
    t = E.evaluate_pass(1, "8_1", outputs=tree.outputs, opendata=tree.opendata)
    t["x"] += 1.0
    with pytest.raises(ValueError, match="another outputs folder"):
        E.plot_pass(1, "8_1", table=t, outputs=tree.outputs, opendata=tree.opendata)


def test_a_rewritten_cache_file_is_read_again(tree):
    assert E.evaluate_pass(1, "8_3", outputs=tree.outputs)["perception_chosen_scanned"].isna().all()
    f = tree.outputs / P.API_PERCEPTION_FILE.value
    pd.concat([pd.read_csv(f, dtype={"event_id": str}),
               pd.DataFrame([dict(match_id=1, event_id="8_3", passer_id=1, period=1, chosen_scanned=False,
                                  n_scanned=0)])]).to_csv(f, index=False)
    os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10**9))
    t = E.evaluate_pass(1, "8_3", outputs=tree.outputs)
    assert not t["perception_chosen_scanned"].any() and (t["perception_n_scanned"] == 0).all()


def test_a_pass_without_choice_probabilities_has_no_d(tree):
    c = tree.outputs / "cache"
    o = pd.read_parquet(c / f"{P.API_OPTION_FILE.value}.parquet")
    o.loc[(o["match_id"] == 1) & (o["event_id"] == "8_3"), "pi"] = np.nan
    o.to_parquet(c / f"{P.API_OPTION_FILE.value}.parquet")
    ps = pd.read_parquet(c / f"{P.API_PASS_FILE.value}.parquet")
    ps.loc[(ps["match_id"] == 1) & (ps["event_id"] == "8_3"), [f"EV_typical_{V}", f"D_{V}"]] = np.nan
    ps.to_parquet(c / f"{P.API_PASS_FILE.value}.parquet")
    t = E.evaluate_pass(1, "8_3", outputs=tree.outputs)
    assert t["d_pass"].isna().all() and t["d_if_chosen"].isna().all() and t["is_best_ev"].sum() == 1


def test_possession_groups_by_team_period_and_interruptions(tree):
    p = E._possessions(tree.opendata, 1)
    got = dict(zip(p["event_id"], p["possession_id"], strict=True))
    assert got == {"8_0": 1, "8_1": 1, "8_3": 1, "8_2": 2, "8_4": 3, "8_5": 4}


def test_evaluate_possession_returns_every_evaluated_pass_in_order(tree):
    t = E.evaluate_possession(1, event_id="8_3", outputs=tree.outputs, opendata=tree.opendata)
    assert list(t.columns[:4]) == ["match_id", "event_id", "possession_id", "pass_number"]
    assert t.drop_duplicates("event_id")[["event_id", "pass_number"]].values.tolist() == [["8_1", 1], ["8_3", 2]]
    assert (t["possession_id"] == 1).all() and len(t) == 2 * len(MATES)
    same = E.evaluate_possession(1, 1, outputs=tree.outputs, opendata=tree.opendata)
    pd.testing.assert_frame_equal(t, same)
    for kw in (dict(event_id="8_0"), dict(frame=90), dict(frame=105)):
        pd.testing.assert_frame_equal(t, E.evaluate_possession(1, outputs=tree.outputs, opendata=tree.opendata, **kw))
    with pytest.raises(ValueError, match="not a player_possession"):
        E.evaluate_possession(1, event_id="7_0", outputs=tree.outputs, opendata=tree.opendata)
    with pytest.raises(ValueError, match="inside no player possession"):
        E.evaluate_possession(1, frame=120, outputs=tree.outputs, opendata=tree.opendata)
    with pytest.raises(ValueError, match="no pass evaluated"):
        E.evaluate_possession(1, 2, outputs=tree.outputs, opendata=tree.opendata)
    with pytest.raises(ValueError, match="no possession 9"):
        E.evaluate_possession(1, 9, outputs=tree.outputs, opendata=tree.opendata)


def test_priorities_validate_their_dimensions(tree, monkeypatch):
    monkeypatch.setattr(dims, "DIMENSIONS", dict(dims.DIMENSIONS))
    dims.register_dimension("pinning", "test only: placeholder without a function")
    with pytest.raises(ValueError, match="unknown priority preset"):
        E.evaluate_pass(1, "8_1", priorities="attack", outputs=tree.outputs)
    with pytest.raises(ValueError, match="placeholder"):
        E.evaluate_pass(1, "8_1", priorities={"ev": 1.0, "pinning": 0.5}, outputs=tree.outputs)
    with pytest.raises(ValueError, match="unknown dimension"):
        E.evaluate_pass(1, "8_1", priorities={"speed": 1.0}, outputs=tree.outputs)
    with pytest.raises(ValueError, match="non-zero"):
        E.evaluate_pass(1, "8_1", priorities={"ev": 0.0}, outputs=tree.outputs)


def within_set_sd(t: pd.DataFrame, col: str) -> float:
    ss, df = 0.0, 0
    for _, g in t[t["is_option"]].groupby(["match_id", "event_id"]):
        ss += float(((g[col] - g[col].mean()) ** 2).sum())
        df += len(g) - 1
    return float(np.sqrt(ss / df))


def every_option(tree: Tree) -> pd.DataFrame:
    return pd.concat([E.evaluate_pass(int(m), e, outputs=tree.outputs, opendata=tree.opendata)
                      for m, e in {(p["match_id"], p["event_id"]) for p in PASSES}])


def test_a_registered_dimension_becomes_a_column_and_can_carry_weight(tree, monkeypatch):
    monkeypatch.setattr(dims, "DIMENSIONS", dict(dims.DIMENSIONS))
    dims.register_dimension("depth", "test only: reception x", lambda t: t["dest_x"])
    t = E.evaluate_pass(1, "8_3", priorities={"depth": 1.0}, outputs=tree.outputs)
    assert "dim_depth" in t and "dim_pinning" not in t
    np.testing.assert_allclose(t["dim_depth"], t["dest_x"])
    assert t.loc[t["is_best_priority"], "dest_x"].iloc[0] == t["dest_x"].max()
    run = every_option(tree)
    ratio = within_set_sd(run, "ev") / within_set_sd(run, "dest_x")
    mixed = E.evaluate_pass(1, "8_3", priorities={"ev": 2.0, "depth": -1.0}, outputs=tree.outputs)
    np.testing.assert_allclose(mixed["priority_score"], 2.0 * mixed["ev"] - ratio * mixed["dest_x"])


def test_receiver_pressure_is_d1a_of_the_pi_ctx_file(tree):
    run = every_option(tree)
    ctx = pd.read_parquet(tree.outputs / "cache" / f"{P.PI_CTX_FILE.value}.parquet")
    got = run.merge(ctx, left_on=E.OKEYS[:2] + ["receiver_id"], right_on=E.OKEYS, validate="one_to_one")
    np.testing.assert_array_equal(got["def_dist_at_reception_cv"], got["nn_def_d"].astype(float))
    np.testing.assert_array_equal(got["dim_receiver_pressure"], got["d1a"])
    floor = got["nn_def_d"] < P.PI_CTX_FLOOR_M.value
    assert floor.sum() == 1 and (got.loc[floor, "dim_receiver_pressure"] == -np.log(P.PI_CTX_FLOOR_M.value)).all()


def test_progression_is_the_goal_distance_gained(tree):
    t = E.evaluate_pass(1, "8_1", outputs=tree.outputs, opendata=tree.opendata)
    assert (t["goal_x"] == HALF[1]).all() and (t["ball_x"] == -3.0).all() and (t["ball_y"] == 7.0).all()
    exp = np.hypot(52.5 + 3.0, 7.0) - np.hypot(52.5 - t["dest_x"], t["dest_y"])
    np.testing.assert_allclose(t["dim_progression"], exp, rtol=0, atol=1e-12)
    assert (E.evaluate_pass(2, "8_1", outputs=tree.outputs)["goal_x"] == HALF[2]).all()


def test_a_pi_ctx_file_from_another_floor_is_refused(tree):
    f = tree.outputs / "cache" / f"{P.PI_CTX_FILE.value}.parquet"
    c = pd.read_parquet(f)
    c["d1a"] = -np.log(c["nn_def_d"].astype(float))
    c.to_parquet(f)
    with pytest.raises(RuntimeError, match="receiver pressure"):
        E.evaluate_pass(1, "8_1", outputs=tree.outputs)


def test_default_priorities_rank_by_ev_alone(tree):
    for t in (every_option(tree), E.evaluate_possession(1, 1, outputs=tree.outputs, opendata=tree.opendata)):
        o = t["is_option"]
        np.testing.assert_array_equal(t.loc[o, "priority_score"], t.loc[o, "ev"])
        assert t.loc[~o, "priority_score"].isna().all()
        assert t["is_best_priority"].tolist() == t["is_best_ev"].tolist()
        assert (t["ev_cost"] == 0.0).all()


def test_preference_weights_use_within_set_sd_and_report_the_ev_cost(tree):
    run = every_option(tree)
    s = {c: within_set_sd(run, c) for c in ("ev", "dim_receiver_pressure", "dim_progression")}
    w = {"ev": 1.0, "receiver_pressure": -2.0, "progression": 0.5}
    for m, e in {(p["match_id"], p["event_id"]) for p in PASSES}:
        t = E.evaluate_pass(int(m), e, priorities=w, outputs=tree.outputs, opendata=tree.opendata)
        z = sum(w[k] * t[c] / s[c] for k, c in (("ev", "ev"), ("receiver_pressure", "dim_receiver_pressure"),
                                                  ("progression", "dim_progression")))
        o = t["is_option"]
        np.testing.assert_allclose(t.loc[o, "priority_score"], s["ev"] * z[o], rtol=1e-12)
        best = int(z.where(o).idxmax())
        assert t["is_best_priority"].sum() == 1 and bool(t.loc[best, "is_best_priority"])
        cost = t.loc[t["is_best_ev"], "ev"].iloc[0] - t.loc[best, "ev"]
        np.testing.assert_allclose(t["ev_cost"], cost, rtol=0, atol=0)
        assert (t["ev_cost"] >= 0).all()


def test_registry_rules():
    assert dims.DIMENSIONS["ev"].validated and dims.DIMENSIONS["ev"].has_values
    assert [n for n, d in dims.DIMENSIONS.items() if d.kind == "VALUE"] == ["ev"] and dims.value_dimension() == "ev"
    assert {n for n, d in dims.DIMENSIONS.items() if d.has_values} == {"ev", "receiver_pressure", "progression"}
    assert not any(d.validated for n, d in dims.DIMENSIONS.items() if n != "ev")
    with pytest.raises(ValueError, match="already registered"):
        dims.register_dimension("ev", "again", lambda t: t["ev"])
    with pytest.raises(ValueError, match="without a compute"):
        dims.register_dimension("x_new", "no function", validated=True)
    with pytest.raises(ValueError, match="must be validated"):
        dims.register_dimension("x_new", "unvalidated value", lambda t: t["ev"], kind="VALUE")
    with pytest.raises(ValueError, match="already the VALUE dimension"):
        dims.register_dimension("x_new", "second value", lambda t: t["ev"], validated=True, kind="VALUE")
    with pytest.raises(ValueError, match="kind"):
        dims.register_dimension("x_new", "bad kind", lambda t: t["ev"], kind="STYLE")
    assert "x_new" not in dims.DIMENSIONS
    tab = dims.dimension_table()
    assert set(tab["name"]) == set(dims.DIMENSIONS) and set(tab["kind"]) == {"VALUE", "PREFERENCE"}


def test_plot_pass_draws_the_pitch(tree):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = E.plot_pass(1, "8_1", outputs=tree.outputs, opendata=tree.opendata)
    assert "D = " in ax.get_title() and "no good option" in ax.get_title()
    plt.close(ax.figure)


def test_package_exports_resolve_lazily():
    import analytics_cup
    assert analytics_cup.evaluate_possession is E.evaluate_possession
    with pytest.raises(AttributeError):
        _ = analytics_cup.not_there


@pytest.mark.skipif(not os.environ.get(RUN_ENV), reason=f"{RUN_ENV} (output folder of a full run) not set")
def test_real_run_matches_the_frozen_profile_scores():
    out = Path(os.environ[RUN_ENV])
    ps = pd.read_parquet(out / "cache" / "profile_pass_scores_v9.parquet", columns=["match_id", "event_id", "Dturn"])
    mid = int(ps["match_id"].iloc[0])
    ref = ps[ps["match_id"] == mid].assign(event_id=lambda d: d["event_id"].astype(str)).set_index("event_id")["Dturn"]
    got = pd.concat([E.evaluate_pass(mid, e, outputs=out) for e in ref.index[:40]])
    d = got.drop_duplicates("event_id").set_index("event_id")["d_pass"]
    np.testing.assert_allclose(d, ref.loc[d.index], atol=P.STEP5_V5_EV_TOL.value)
    assert (got.groupby("event_id")["chosen"].sum() == 1).all()
    assert (got.groupby("event_id")["is_best_ev"].sum() == 1).all()


def real_options(out: Path) -> pd.DataFrame:
    return E._match_table(E._cache_dir(out), None).assign(
        passer_name=pd.NA, receiver_name=pd.NA, receiver_number=pd.NA)[E.BASE_COLUMNS].pipe(dims.add_dimension_columns)


@pytest.mark.skipif(not os.environ.get(RUN_ENV), reason=f"{RUN_ENV} (output folder of a full run) not set")
def test_real_run_receiver_pressure_is_d1a_of_the_ii2_success_state():
    out = Path(os.environ[RUN_ENV])
    st = pd.read_parquet(out / "cache" / P.PI_CTX_STATE_FILES.value[P.PI_CTX_STATES.value],
                         columns=E.OKEYS + ["nn_def_d"]).assign(event_id=lambda d: d["event_id"].astype(str))
    got = real_options(out).merge(st, left_on=E.OKEYS[:2] + ["receiver_id"], right_on=E.OKEYS, how="left",
                                  validate="one_to_one")
    d1a = -np.log(np.maximum(got["nn_def_d"].to_numpy(float), P.PI_CTX_FLOOR_M.value))
    np.testing.assert_array_equal(got["dim_receiver_pressure"], d1a)


@pytest.mark.skipif(not (os.environ.get(RUN_ENV) and os.environ.get(PRETEST_DIMS_ENV)),
                    reason=f"{RUN_ENV} and {PRETEST_DIMS_ENV} (work/dims.parquet of the choice-dims pretest) not set")
def test_real_run_dimensions_equal_the_pretest_where_its_inputs_agree():
    got = real_options(Path(os.environ[RUN_ENV]))
    pt = pd.read_parquet(os.environ[PRETEST_DIMS_ENV], columns=E.OKEYS + ["Dx", "Dy", "nn_def_d", "D2_prog"])
    m = got.merge(pt.assign(event_id=pt["event_id"].astype(str)), left_on=E.OKEYS[:2] + ["receiver_id"],
                  right_on=E.OKEYS, validate="one_to_one")
    same_dest = (m["Dx"] == m["dest_x"]) & (m["Dy"] == m["dest_y"])
    assert same_dest.any()
    np.testing.assert_allclose(m.loc[same_dest, "dim_progression"], m.loc[same_dest, "D2_prog"],
                               rtol=0, atol=P.STEP5_V5_EV_TOL.value)
    f32 = np.finfo(np.float32).eps * np.maximum(m["nn_def_d"], m["def_dist_at_reception_cv"])
    same_state = np.abs(m["nn_def_d"] - m["def_dist_at_reception_cv"]) <= f32
    assert same_state.any()
    pt_d1a = -np.log(np.maximum(m.loc[same_state, "nn_def_d"], P.PI_CTX_FLOOR_M.value))
    np.testing.assert_allclose(m.loc[same_state, "dim_receiver_pressure"], pt_d1a, rtol=0,
                               atol=float((f32 / m["def_dist_at_reception_cv"]).max()))
