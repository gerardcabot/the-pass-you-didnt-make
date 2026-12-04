import numpy as np
import pandas as pd
import pytest

import lcb as L
import ww3 as X
import ww3_run as R
import ww3_verdict as V
from analytics_cup import params as P


def _cands(n_poss: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(n_poss):
        t0 = 100 * i
        k = int(rng.integers(1, 20))
        for f in range(t0, t0 + k):
            rows.append(dict(match_id=1, event_id=f"9_{i}", frame=f, t0=t0, t_release=t0 + k - 1, passer_id=5, period=1))
    return pd.DataFrame(rows)


def test_plan_is_seeded_samples_the_pool_and_keeps_every_validation_possession():
    rng = np.random.default_rng(0)
    c = _cands(400, rng)
    a = R.plan_possessions(c, "A", 1, 7)
    assert len(a) == P.WW3_POOL_N.value and a["subset"].sum() == P.WW3_SUBSET_N.value
    assert a.equals(R.plan_possessions(c, "A", 1, 7))
    b = R.plan_possessions(c, "B", 1, 7)
    assert len(b) == 400
    assert all(f in range(r.t0, r.release + 1) for r in b.itertuples() for f in [r.placebo])


def test_batches_keep_possessions_whole_and_bounded():
    plan = pd.DataFrame(dict(possession=list("abcde"), n_frames=[4, 4, 9, 1, 3]))
    assert R.batches_of(plan, 8) == [["a", "b"], ["c"], ["d", "e"]]


def test_phase_guards_refuse_wrong_matches_and_unapproved_phase_b(tmp_path):
    with pytest.raises(SystemExit):
        R.guard("A", int(P.WW3_VALIDATION.value[0]), tmp_path)
    with pytest.raises(SystemExit):
        R.guard("B", int(P.WW3_POOL.value[0]), tmp_path)
    with pytest.raises(SystemExit, match="phase B refused"):
        R.guard("B", None, tmp_path)
    R.guard("A", int(P.WW3_POOL.value[0]), tmp_path)


def _arr(rng: np.random.Generator, pruned: bool, alpha: float) -> tuple[dict, dict]:
    nf, nt, na, b = 5, 4, 25, 40
    frame = np.repeat(np.arange(100, 100 + nf), nt + na)
    kind = np.tile(np.r_[["team"] * nt, ["aim"] * na], nf)
    pid = np.tile(np.r_[np.arange(nt), np.full(na, 2)], nf)
    e = rng.normal(0, 0.02, len(frame))
    E = e[:, None] + rng.normal(0, 1, (len(e), b)) * 0.005
    ch = (nf - 1) * (nt + na) + 1
    pl = 2 * (nt + na) + 1
    sc = np.ones(len(e), bool)
    if pruned:
        delta = max(X.delta_over(e, E, [ch, pl], a_) for a_ in (alpha,))
        sc = np.zeros(len(e), bool)
        for c, rf in ((ch, 104), (pl, 102)):
            lv = X.levels(kind == "aim", frame, rf)
            g = e - e[c]
            r1 = X.first_round(g, lv, [ch, pl], 0.02)
            r2 = X.round_two(g, lv, r1, L.paired_lcb(E[r1], int(np.flatnonzero(np.flatnonzero(r1) == c)[0]), alpha),
                             delta)
            sc |= r1 | r2
    arr = dict(frame=frame, kind=kind, player_id=pid, p_v2=np.full(len(e), 0.8), X=np.zeros(len(e)),
               Y=np.zeros(len(e)), scored=sc, E=E[sc], chosen=ch, placebo=pl, release=104, placebo_frame=102)
    return arr, dict(e=e, E=E)


def test_possession_stats_on_pruned_rows_equal_the_exhaustive_ones():
    rng = np.random.default_rng(4)
    for _ in range(20):
        seed = int(rng.integers(1 << 30))
        full, _ = _arr(np.random.default_rng(seed), False, 0.25)
        prun, _ = _arr(np.random.default_rng(seed), True, 0.25)
        a, b = R.possession_stats(full, 0.25), R.possession_stats(prun, 0.25)
        for k in ("R", "R_C", "R_W", "R_T", "R_T_placebo", "j_F", "j_CW", "j_C"):
            assert a[k] == pytest.approx(b[k], abs=1e-12)


def test_verdicts_are_separate_and_incomplete_when_a_gating_row_is_missing():
    claims = {k: dict(p=0.001) for k in V.WHEN_CLAIMS + V.WHERE_CLAIMS}
    checks = {k: dict(pass_=True) for k in set(V.WHEN_CHECKS) | set(V.WHERE_CHECKS)}
    v = V.verdict(claims, checks)
    assert v["WHEN"]["verdict"] == "GO" and v["WHERE"]["verdict"] == "GO"
    checks["W4a"] = dict(pass_=None)
    claims["H_W"] = dict(p=0.9)
    v = V.verdict(claims, checks)
    assert v["WHEN"]["verdict"] == "INCOMPLETE" and v["WHERE"]["verdict"] == "NO-GO"
    assert "H_W" in v["WHERE"]["failing"]


def _res_tree(work, rng: np.random.Generator, pool: tuple[int, ...]) -> None:
    import json
    for m in pool:
        rows = []
        for i in range(12):
            arr, _ = _arr(rng, False, 0.25)
            ch = int(arr["chosen"])
            if i % 2:
                arr["E"][ch] += 0.05
            d = work / "A" / f"m{m}" / "b0" / "res"
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"9_{i}.npz", **arr)
            rows.append(dict(event_id=f"9_{i}", pt="int", succ=float(i % 3 != 0), X=0.0, Y=0.0,
                             player_id=int(arr["player_id"][ch]), int_status="ok"))
        dd = work / "dest" / "b0" / "dest"
        dd.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(dd / f"m{m}.parquet", index=False)
    grid = [float(x) for x in P.WW3_ALPHA_GRID.value]
    (work / "A" / "delta.json").write_text(json.dumps(dict(grid=grid, delta=[0.01] * len(grid))))


def test_learn_freeze_and_approval_gate_phase_b(tmp_path, monkeypatch):
    from dataclasses import replace
    import argparse
    import json
    pool = (11, 12)
    monkeypatch.setattr(P, "WW3_POOL", replace(P.WW3_POOL, value=pool))
    monkeypatch.setattr(R, "pool_thresholds", lambda v1_out, m: (30.0, 0.5))
    monkeypatch.setattr(R, "GATE", tmp_path / "GATE.md")
    (tmp_path / "GATE.md").write_text("gate")
    _res_tree(tmp_path, np.random.default_rng(5), pool)
    a = argparse.Namespace(work=tmp_path, v1_out=tmp_path, phase="A")
    R.stage_learn(a)
    ln = json.loads((tmp_path / "A" / "learned.json").read_text())
    assert ln["status"] in ("interior", "edge_low", "edge_high") and set(ln["lomo"]) == {"11", "12"}
    R.stage_freeze(a)
    fz = json.loads((tmp_path / "frozen.json").read_text())
    assert fz["alpha"] == ln["alpha"] and fz["delta"] == X.delta_at(fz["alpha"], fz["delta_grid"]["grid"], fz["delta_grid"]["delta"])
    v = int(P.WW3_VALIDATION.value[0])
    with pytest.raises(SystemExit, match="phase B refused"):
        R.guard("B", v, tmp_path)
    (tmp_path / "GATE_APPROVED.txt").write_text(
        f"frozen_sha256={X.sha256_file(tmp_path / 'frozen.json')}\ngate_sha256={X.sha256_file(tmp_path / 'GATE.md')}\n")
    R.guard("B", v, tmp_path)
    (tmp_path / "frozen.json").write_text(json.dumps({**fz, "alpha": 0.5}))
    with pytest.raises(SystemExit, match="frozen parameters"):
        R.guard("B", v, tmp_path)


def test_dropped_possession_is_not_scorable_and_options_is_empty(tmp_path):
    rel = pd.Series(dict(release=10, placebo=10))
    t = R.options(tmp_path, "point", "8_1", rel)
    assert t.empty and not R.scorable(t)


def test_verdict_is_incomplete_with_run_problems_and_coverage_counts_dropped(tmp_path, monkeypatch):
    import json
    from dataclasses import replace
    claims = {k: dict(p=0.001) for k in V.WHEN_CLAIMS + V.WHERE_CLAIMS}
    checks = {k: dict(pass_=True) for k in set(V.WHEN_CHECKS) | set(V.WHERE_CHECKS)}
    v = V.verdict(claims, checks, ["m1: 9_3"])
    assert v["WHEN"]["verdict"] == "INCOMPLETE" and v["WHERE"]["verdict"] == "INCOMPLETE"
    monkeypatch.setattr(P, "WW3_VALIDATION", replace(P.WW3_VALIDATION, value=(5,)))
    d = tmp_path / "B" / "m5"
    (d / "b0" / "res").mkdir(parents=True)
    (d / "plan.json").write_text(json.dumps(dict(possessions=[dict(possession=p) for p in ("9_1", "9_2", "9_3")],
                                                 batches=[["9_1", "9_2", "9_3"]])))
    np.savez_compressed(d / "b0" / "res" / "9_1.npz", a=np.zeros(1))
    (d / "b0" / "res" / "9_2.dropped.json").write_text("{}")
    cov = V.coverage(tmp_path)
    assert cov["by_match"]["5"] == dict(planned=3, assembled=1, dropped=1, missing=1) and cov["missing"] == ["m5: 9_3"]
