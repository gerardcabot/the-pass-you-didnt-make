import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import lcb as L
import ww3 as X
import ww3_checks as C
import ww3_refreeze as RF
import ww3_run as R
import ww3_sens as S
import ww3_verdict as V
from analytics_cup import params as P

ROOT = Path(__file__).resolve().parents[1]
PHASE_A_COMMIT = "666756d"
from when_pretest import FEATURES


def _arr(rng: np.random.Generator, noise: float = 0.005, t_gain: float = 0.0, nf: int = 5, nt: int = 4, na: int = 12,
         b: int = 40) -> dict:
    frame = np.repeat(np.arange(100, 100 + nf), nt + na)
    kind = np.tile(np.r_[["team"] * nt, ["aim"] * na], nf)
    pid = np.tile(np.r_[np.arange(nt), np.full(na, 2)], nf)
    e = rng.normal(0, 0.02, len(frame))
    ch = (nf - 1) * (nt + na) + 1
    e[(frame == 100) & (kind == "team")] += t_gain
    E = e[:, None] + rng.normal(0, 1, (len(e), b)) * noise
    return dict(frame=frame, kind=kind, player_id=pid, opt=np.where(kind == "team", "t" + pid.astype(str),
                                                                     "a" + np.arange(len(e)).astype(str)),
                ev_v2=e, p_v2=np.full(len(e), 0.8), X=np.zeros(len(e)), Y=np.zeros(len(e)), scored=np.ones(len(e), bool),
                E=E, chosen=ch, placebo=-1, release=100 + nf - 1, placebo_frame=100 + nf - 1, t0=100, subset=True)


def test_boltzmann_lambda_recovers_a_known_lambda():
    rng = np.random.default_rng(0)
    sets = []
    for _ in range(600):
        e = rng.normal(0, 0.05, 8)
        p = np.exp(20 * e)
        sets.append((e, int(rng.choice(8, p=p / p.sum()))))
    fit = C.boltzmann_lambda(sets)
    assert fit["converged"] and abs(fit["lam"] - 20) < 3 * fit["se"]


def _a1(informative: bool, noise: float, alpha: float) -> dict:
    rng = np.random.default_rng(1)
    est, true, cl = [], [], []
    for g in range(6):
        for _ in range(5):
            a = _arr(rng, noise=noise)
            E = a["E"] if informative else rng.normal(0, noise, a["E"].shape)
            aim, frame = a["kind"] == "aim", a["frame"]
            e, t = C.a1_possession(E, a["ev_v2"], lambda j: X.levels(aim, frame, int(frame[j])), alpha, 10.0, 10, rng)
            est.append(e)
            true.append(t)
            cl.append(np.full(len(e), g))
    return C.k1b_a1(np.concatenate(est), np.concatenate(true), np.concatenate(cl))


def test_k1b_a1_gates_on_discrimination_not_on_the_conservative_bias():
    conservative = _a1(True, 0.01, 0.05)
    assert conservative["pass_"] and conservative["slope_ci"][0] > 0 and conservative["bias_ci"][1] < 0
    blind = _a1(False, 0.01, 0.05)
    assert not blind["pass_"] and blind["slope_ci"][0] <= 0


def test_randomized_pit_is_uniform_on_whole_frames():
    rng = np.random.default_rng(2)
    real = rng.integers(0, 40, 5000).astype(float)
    u = C.randomized_pit(rng.integers(0, 40, 20000).astype(float), real, rng.uniform(size=20000))
    assert abs(np.mean(u < 0.05) - 0.05) < 0.006 and abs(np.mean(u) - 0.5) < 0.01


def test_hold_tail_is_paired_with_the_possession_s_own_real_hold():
    rng = np.random.default_rng(2)
    real = rng.integers(0, 40, 5000).astype(float)
    cl = np.repeat(np.arange(10), 60)
    own_short = rng.integers(0, 3, 600).astype(float)
    at_release = C.hold_tail(own_short, own_short, real, cl, 0.05, "lower", rng)
    assert at_release["pass_"] and at_release["diff"] == 0 and at_release["share_selected"] > 0.05
    own = rng.integers(5, 40, 600).astype(float)
    early = C.hold_tail(np.zeros(600), own, real, cl, 0.05, "lower", rng)
    assert not early["pass_"] and early["diff"] == pytest.approx(1.0)
    assert C.hold_tail(np.zeros(600), own, real, cl, 0.05, "upper", rng)["pass_"]


def test_without_frames_matches_the_full_decomposition_and_flags_inexact_pruning():
    rng = np.random.default_rng(3)
    a = _arr(rng, t_gain=0.2)
    full = R.possession_stats(a, 0.25)
    red, exact = C.without(a, np.zeros(len(a["frame"]), bool), 0.25, 0.01)
    assert exact and red["R_T"] == pytest.approx(full["R_T"], abs=1e-12)
    red, exact = C.without(a, a["frame"] == 100, 0.25, 0.01)
    assert exact and red["R_T"] < full["R_T"]
    pr = dict(a, scored=a["scored"].copy())
    j = int(np.flatnonzero(a["frame"] == 100)[0])
    pr["scored"][j] = False
    pr["E"] = a["E"][pr["scored"]]
    _, exact = C.without(pr, a["frame"] == 101, 0.25, 0.01)
    assert not exact


def test_w4b_is_one_sided_and_nan_inputs_are_out_of_support():
    rng = np.random.default_rng(4)
    full, cl = rng.normal(1.0, 0.1, 120), np.repeat(np.arange(12), 10)
    assert C.not_below_own_ci(full, full * 0.999, cl)["pass_"]
    assert C.not_below_own_ci(full, full + 1.0, cl)["pass_"]
    assert not C.not_below_own_ci(full, full * 0.5, cl)["pass_"]
    rows = pd.DataFrame(dict(a=[0.0, np.nan, 2.0], b=[0.0, 0.0, 0.0]))
    bounds = dict(lo=dict(a=-1.0, b=-1.0), hi=dict(a=1.0, b=1.0))
    assert C.out_of_support(rows, bounds).tolist() == [False, True, True]


def test_paired_runs():
    main = {k: ((100, "t1"), 0.01 * k) for k in range(20)}
    same, d, only = C.paired(main, {**{k: v for k, v in main.items() if k}, 99: ((1, "a"), 0.0)})
    assert same.all() and np.allclose(d, 0) and only == [0, 99]
    assert V.equiv_rule(same, d, 0.05)["pass_"]
    moved = {k: ((101, "t1"), v[1]) if k % 3 == 0 else v for k, v in main.items()}
    assert not V.equiv_rule(*C.paired(main, moved)[:2], 0.05)["pass_"]


OLD = "A = Param(1, 'NUMERIC', 'a')\nB = Param((2, 3), 'REGLA', 'b')\nif A:\n    B = A\n"


@pytest.mark.parametrize("new, ok", [
    ("A = Param(1, 'NUMERIC', 'a')\nN = Param('x', 'REGLA', 'n' 'm')\nB = Param((2, 3), 'REGLA', 'b')\nif A:\n    B = A\n"
     "M = Param(0.5, 'REGLA', 'm')\n", True),
    (OLD.replace("(2, 3)", "(2, 4)"), False),
    (OLD + "A = Param(9, 'NUMERIC', 'a')\n", False),
    (OLD + "N = Param(len('x'), 'NUMERIC', 'n')\n", False),
    (OLD + "import os\n", False),
    (OLD.replace("if A:\n    B = A\n", ""), False),
])
def test_params_may_only_gain_new_literal_parameters(new, ok):
    assert (C.additions_only(OLD, new) == []) is ok


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def test_scoring_diff_accepts_the_allowlist_and_refuses_a_scoring_change(tmp_path):
    for f, s in (("src/analytics_cup/params.py", OLD), ("pipeline/ww3_run.py", "x = 1\n"),
                 ("pipeline/ww3_verdict.py", "v = 1\n")):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(s)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "a")
    old = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "pipeline/ww3_verdict.py").write_text("v = 2\n")
    (tmp_path / "pipeline/lib").mkdir()
    (tmp_path / "pipeline/lib/ww3_checks.py").write_text("c = 1\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_x.py").write_text("t = 1\n")
    (tmp_path / "notes.md").write_text("n\n")
    (tmp_path / "src/analytics_cup/params.py").write_text(OLD + "N = Param(1, 'REGLA', 'n')\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "b")
    free, add = P.WW3_REFREEZE_FREE.value, P.WW3_REFREEZE_ADDITIVE.value
    assert C.scoring_diff_problems(tmp_path, old, "HEAD", free, add) == []
    (tmp_path / "pipeline/ww3_run.py").write_text("x = 2\n")
    (tmp_path / "src/analytics_cup/params.py").write_text(OLD.replace("(2, 3)", "(2, 5)"))
    _git(tmp_path, "commit", "-qam", "c")
    probs = C.scoring_diff_problems(tmp_path, old, "HEAD", free, add)
    assert any(p.startswith("pipeline/ww3_run.py") for p in probs)
    assert any(p.startswith("src/analytics_cup/params.py") for p in probs)


GATE_4E_4F_FIXES = ("pipeline/step3v2_pass_success.py", "pipeline/step2_option_set.py")


def test_this_branch_changes_no_scoring_file_since_the_phase_a_commit():
    try:
        _git(ROOT, "cat-file", "-e", f"{PHASE_A_COMMIT}^{{commit}}")
    except subprocess.CalledProcessError:
        pytest.skip("phase A commit not in this clone")
    problems = C.scoring_diff_problems(ROOT, PHASE_A_COMMIT, "411b5fbd823ae075b26e3e162992c32f6f77ee2e",
                                       P.WW3_REFREEZE_FREE.value, P.WW3_REFREEZE_ADDITIVE.value)
    assert [p for p in problems if not any(f in p for f in GATE_4E_4F_FIXES)] == []


def test_no_phase_a_file_imports_a_freely_changed_module():
    free = {Path(f).stem for f in P.WW3_REFREEZE_FREE.value}
    users = []
    for f in list((ROOT / "pipeline").rglob("*.py")) + list((ROOT / "src").rglob("*.py")):
        if str(f.relative_to(ROOT)) in P.WW3_REFREEZE_FREE.value:
            continue
        src = f.read_text(encoding="utf-8")
        users += [f"{f.name}: {m}" for m in free if f"import {m}" in src or f"from {m} " in src]
    assert users == []


def _write_res(d: Path, pos: str, arr: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{pos}.npz", **arr)


def test_rerun_check_compares_with_the_main_run_and_is_not_computed_while_unfinished(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "WW3_VALIDATION", replace(P.WW3_VALIDATION, value=(5, 6)))
    rng = np.random.default_rng(5)
    subs = [(m, f"9_{i}", _arr(rng)) for m in (5, 6) for i in range(4)]
    ws = S.sens_work(tmp_path, "nw")
    assert V.rerun_check(tmp_path, "nw", subs, 0.25, 0.01)["pass_"] is None
    for m in (5, 6):
        d = R.mdir(ws, "B", m)
        poss = [p for mm, p, _ in subs if mm == m]
        d.mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps(dict(possessions=[dict(possession=p) for p in poss], batches=[poss])))
    assert V.rerun_check(tmp_path, "nw", subs, 0.25, 0.01)["pass_"] is None
    for m, pos, arr in subs:
        _write_res(R.mdir(ws, "B", m) / "b0" / "res", pos, arr)
    same = V.rerun_check(tmp_path, "nw", subs, 0.25, 0.01)
    assert same["pass_"] and same["argmax_identical"] == 1.0 and same["n"] == 8
    for m, pos, arr in subs:
        moved = dict(arr, E=arr["E"] + np.where(arr["kind"] == "aim", 0.05, 0.0)[:, None])
        _write_res(R.mdir(ws, "B", m) / "b0" / "res", pos, moved)
    assert V.rerun_check(tmp_path, "nw", subs, 0.25, 0.01)["pass_"] is False


def test_pool_rows_not_computed_without_frozen_inputs():
    t = pd.DataFrame(dict(match=[1, 2], hold_F=[3, 4], R_T=[0.0, 0.1]))
    assert V.a1_check([], 0.25, None)["pass_"] is None
    assert V.hold_check(t, {"hold_real": []})["pass_"] is None
    assert V.w4b_check(t, "no support")["pass_"] is None and V.w4b_check(t, "no support")["reason"] == "no support"
    assert V.oos_rows(Path("/nonexistent"), None)[0] is None


def test_a1_and_hold_checks_on_synthetic_subsets():
    rng = np.random.default_rng(6)
    subs = [(m, f"9_{i}", _arr(rng, noise=0.005)) for m in range(6) for i in range(4)]
    r = V.a1_check(subs, 0.5, {"lambda_a1": {"lam": 10.0, "converged": True}})
    assert r["pass_"] and r["n"] == len(subs) * P.WW3_A1_DRAWS.value and "bias_ci" in r
    for fit in ({"lam": 10.0, "converged": False}, {"lam": -2.0, "converged": True}, {"lam": 0.0, "converged": True}):
        assert V.a1_check(subs, 0.5, {"lambda_a1": fit})["pass_"] is None
    t = pd.DataFrame(dict(match=np.repeat(np.arange(8), 50), hold_F=np.zeros(400), hold=np.full(400, 30.0)))
    h = V.hold_check(t, {"hold_real": list(range(40)) * 20})
    assert h["side"] == "lower" and h["pass_"] is False and h["by_side"]["upper"]["pass_"]
    assert V.hold_check(t.assign(hold_F=0.0, hold=0.0), {"hold_real": list(range(40)) * 20})["pass_"]


def test_w4a_check_fails_on_hold_dependent_miscalibration(monkeypatch):
    monkeypatch.setattr(P, "WHEN_W4A_SIMS", replace(P.WHEN_W4A_SIMS, value=200))
    rng = np.random.default_rng(7)
    n = 1500
    p = rng.uniform(0.3, 0.95, n)
    hold = rng.integers(0, 50, n).astype(float)
    good = pd.DataFrame(dict(p_chosen=p, p_c7_chosen=p, hold=hold, succ=(rng.uniform(size=n) < p).astype(float)))
    assert V.w4a_check(good)["pass_"]
    lp = np.log(p / (1 - p))
    q = 1 / (1 + np.exp(-np.where(hold < 10, lp - 1.5, lp)))
    bad = good.assign(succ=(rng.uniform(size=n) < q).astype(float))
    r = V.w4a_check(bad)
    assert not r["pass_"] and r["p_value"] <= 0.05 and "c7" in r


def test_w4b_drops_only_out_of_support_non_release_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "WW3_VALIDATION", replace(P.WW3_VALIDATION, value=(5,)))
    rng = np.random.default_rng(8)
    arr = _arr(rng, t_gain=0.2)
    pos, recv, sep = "9_1", int(arr["player_id"][arr["chosen"]]), P.WHEN_CLONE_SEP.value
    d = R.mdir(tmp_path, "B", 5)
    (d / "b0" / "scratch" / "outputs" / "cache").mkdir(parents=True)
    (d / "plan.json").write_text(json.dumps(dict(possessions=[dict(possession=pos)], batches=[[pos]])))
    rows = [dict(event_id=f"{pos}{sep}{f}", player_id=p, **{c: (9.0 if f == 100 and p == recv else 0.0) for c in FEATURES})
            for f in range(100, 104) for p in range(4) if (f, p) != (102, recv)]
    pd.DataFrame(rows).to_parquet(d / "b0" / "scratch" / "outputs" / "cache" / P.API_NEWMATCH_F_INPUTS.value)
    bounds = dict(lo={c: -1.0 for c in FEATURES}, hi={c: 1.0 for c in FEATURES})
    oos, reason = V.oos_rows(tmp_path, bounds)
    assert reason == "" and oos["out"] == {(f"{pos}{sep}100", recv)}
    parts = V.w4b_parts(pos, arr, oos, 0.25, 0.01)
    assert parts["n_oos"] == 2 and parts["n_missing"] == 1 and parts["n_off"] == 4 and parts["w4b_exact"]
    assert parts["R_T_w4b"] < R.possession_stats(arr, 0.25)["R_T"]
    t = pd.DataFrame(dict(match=np.repeat(np.arange(6), 5), R_T=rng.normal(0.01, 0.001, 30)))
    t = t.assign(R_T_w4b=t["R_T"] * 0.2, n_oos=1, n_missing=0, n_off=4, w4b_exact=True)
    assert V.w4b_check(t, "")["pass_"] is False
    assert V.w4b_check(t.assign(R_T_w4b=t["R_T"]), "")["pass_"]
    mixed = t.assign(R_T_w4b=t["R_T"], w4b_exact=np.arange(30) % 5 != 0)
    mixed.loc[~mixed["w4b_exact"], "R_T_w4b"] = 0.0
    r = V.w4b_check(mixed, "")
    assert r["pass_"] and r["n"] == 24 and r["exact_share"] == pytest.approx(0.8)


def test_sens_prepare_links_the_main_run_and_keeps_only_the_subset(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "WW3_VALIDATION", replace(P.WW3_VALIDATION, value=(5,)))
    with pytest.raises(SystemExit, match="missing"):
        S.prepare(tmp_path, "nw")
    for name in ("bundles", "maps", "B/dest"):
        (tmp_path / name).mkdir(parents=True)
    for name in ("frozen.json", "GATE_APPROVED.txt"):
        (tmp_path / name).write_text("{}")
    d = R.mdir(tmp_path, "B", 5)
    d.mkdir(parents=True)
    poss = [dict(possession=f"9_{i}", n_frames=3, subset=i < 2, release=10, t0=8, placebo=9) for i in range(5)]
    (d / "plan.json").write_text(json.dumps(dict(match=5, possessions=poss, batches=[[p["possession"] for p in poss]])))
    pd.DataFrame(dict(event_id=[f"9_{i}" for i in range(5)], frame=10)).to_parquet(d / "cands.parquet")
    S.prepare(tmp_path, "nw")
    ws = S.sens_work(tmp_path, "nw")
    plan, bl = R.load_plan(ws, "B", 5)
    assert list(plan.index) == ["9_0", "9_1"] and not plan["subset"].any() and bl == [["9_0", "9_1"]]
    assert sorted(pd.read_parquet(R.mdir(ws, "B", 5) / "cands.parquet")["event_id"]) == ["9_0", "9_1"]
    assert (ws / "B" / "dest").resolve() == (tmp_path / "B" / "dest").resolve()
    assert S.jobs(tmp_path, "nw") == [(5, 0)]


def test_sens_variants_change_one_setting(monkeypatch):
    import argparse
    monkeypatch.setattr(P, "WHERE_EPS_P", P.WHERE_EPS_P)
    monkeypatch.delenv(P.WHEN_Q_NODES_ENV.value, raising=False)
    eps = P.WHERE_EPS_P.value
    S.apply_variant("n1")
    assert P.WHERE_EPS_P.value == pytest.approx(eps * P.WW3_N1_EPS_FACTOR.value)
    with pytest.raises(SystemExit, match="nw needs"):
        S.apply_variant("nw")
    a = argparse.Namespace(variant="nw", stage="point", work=Path("/w"), match=5, batch=2)
    env, drop = S.wanted_env(a)
    assert env[P.WHEN_Q_NODES_ENV.value] == str(P.WHEN_NW_Q_NODES.value) and drop == []
    assert env["OUTPUT_DIR"] == "/w/B/sens/nw/B/m5/b2/scratch/outputs"
    env, drop = S.wanted_env(argparse.Namespace(variant="n1", stage="build", work=Path("/w"), match=5, batch=None))
    assert env == {} and drop == [P.WHEN_Q_NODES_ENV.value]


def _pool_tree(work: Path, pool: tuple[int, ...], rng: np.random.Generator) -> None:
    sep = P.WHEN_CLONE_SEP.value
    for m in pool:
        d = R.mdir(work, "A", m)
        poss = [f"9_{i}" for i in range(6)]
        (d / "b0" / "scratch" / "outputs" / "cache").mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps(dict(possessions=[dict(possession=p, release=104, t0=100 - i)
                                                                  for i, p in enumerate(poss)], batches=[poss])))
        rows = []
        for p in poss:
            a = _arr(rng)
            _write_res(d / "b0" / "res", p, a)
            rows += [dict(event_id=f"{p}{sep}{f}", player_id=pid, **{c: float(rng.normal()) for c in FEATURES})
                     for f in range(100, 105) for pid in range(4)]
        pd.DataFrame(rows).to_parquet(d / "b0" / "scratch" / "outputs" / "cache" / P.API_NEWMATCH_F_INPUTS.value)


def test_pool_inputs_learn_lambda_holds_and_support_from_the_pool(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "WW3_POOL", replace(P.WW3_POOL, value=(11, 12)))
    _pool_tree(tmp_path, (11, 12), np.random.default_rng(9))
    seen, fit = [], C.boltzmann_lambda
    monkeypatch.setattr(C, "boltzmann_lambda", lambda sets: seen.extend(sets) or fit(sets))
    ck = RF.pool_inputs(tmp_path)
    n_options = len(_arr(np.random.default_rng(0))["frame"])
    assert all(len(e) == n_options for e, _ in seen)
    assert ck["lambda_a1"]["n"] == 12 and np.isfinite(ck["lambda_a1"]["lam"])
    assert sorted(ck["hold_real"]) == sorted([4 + i for i in range(6)] * 2)
    assert ck["f_support"]["n"] == 12 and set(ck["f_support"]["lo"]) == set(FEATURES) and ck["f_support_missing"] == []


def test_refreeze_keeps_phase_a_values_and_refuses_a_scoring_change(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "WW3_POOL", replace(P.WW3_POOL, value=(11, 12)))
    _pool_tree(tmp_path, (11, 12), np.random.default_rng(10))
    base = dict(commit="a" * 40, alpha=0.2, delta=0.01, params=dict(WW3_B=50), files={"x": "1"})
    (tmp_path / "frozen.json").write_text(json.dumps(base))
    monkeypatch.setattr(RF, "git", lambda *a: "" if a[0] == "status" else ("b" * 40 if a[0] == "rev-parse" else "f.md"))
    monkeypatch.setattr(R, "GATE", tmp_path / "GATE.md")
    import argparse
    a = argparse.Namespace(work=tmp_path, v1_out=tmp_path)
    monkeypatch.setattr(C, "scoring_diff_problems", lambda *x: ["pipeline/ww3_run.py: outside the re-freeze allowlist"])
    with pytest.raises(SystemExit, match="could change phase A"):
        RF.refreeze(a)
    monkeypatch.setattr(C, "scoring_diff_problems", lambda *x: [])

    def freeze(ns, alpha=0.2):
        R.write_json(ns.work / "frozen.json", dict(base, commit="b" * 40, alpha=alpha, params=dict(WW3_B=50, WW3_NEW=1)))
    monkeypatch.setattr(R, "stage_freeze", freeze)
    RF.refreeze(a)
    fz = json.loads((tmp_path / "frozen.json").read_text())
    assert fz["commit"] == "b" * 40 and fz["refrozen_from"]["commit"] == "a" * 40 and fz["alpha"] == 0.2
    assert set(fz["checks"]) >= {"lambda_a1", "hold_real", "f_support"}
    assert json.loads((tmp_path / "A" / "frozen_phaseA.json").read_text()) == base
    monkeypatch.setattr(R, "stage_freeze", lambda ns: freeze(ns, alpha=0.3))
    with pytest.raises(SystemExit, match=r"frozen values differ: \['alpha'\]"):
        RF.refreeze(a)
    assert json.loads((tmp_path / "frozen.json").read_text()) == base
