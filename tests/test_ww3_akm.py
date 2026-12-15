import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import lcb as L
import ww3 as X
import ww3_checks as C
import ww3_run as R
import ww3_sens as S
import ww3_verdict as V
from analytics_cup import params as P

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("HOME", ""))
FROZEN_JSON = HOME / "Desktop/z_repos/ww3_run/frozen.json"
GATE = HOME / "Desktop/z_repos/the-pass-you-didnt-make/football/when_where_2026-12-02/where_v2/GATE_when_where_v3.md"
SET = C.AkmSettings(0.05, 0.1, 1e-12, 200, 1e-12, 50.0)


def _arr(rng: np.random.Generator, noise: float = 0.01, nf: int = 4, nt: int = 4, na: int = 10, b: int = 50) -> dict:
    frame = np.repeat(np.arange(100, 100 + nf), nt + na)
    kind = np.tile(np.r_[["team"] * nt, ["aim"] * na], nf)
    pid = np.tile(np.r_[np.arange(nt), np.full(na, 2)], nf)
    e = rng.normal(0, 0.02, len(frame))
    ch = (nf - 1) * (nt + na) + 1
    E = e[:, None] + rng.normal(0, 1, (len(e), b)) * noise
    return dict(frame=frame, kind=kind, player_id=pid, opt=np.where(kind == "team", "t" + pid.astype(str),
                                                                     "a" + np.arange(len(e)).astype(str)),
                ev_v2=e, p_v2=np.full(len(e), 0.8), X=np.zeros(len(e)), Y=np.zeros(len(e)),
                scored=np.ones(len(e), bool), E=E, chosen=ch, placebo=ch - 1 - (nt + na), release=100 + nf - 1,
                placebo_frame=100 + nf - 2, t0=100, subset=True)


def _exact_cov_rows(cov: np.ndarray, b: int, rng: np.random.Generator) -> np.ndarray:
    """Rows whose centred sample covariance over b columns is exactly cov."""
    k = len(cov)
    q, _ = np.linalg.qr(np.column_stack([np.ones(b), rng.normal(size=(b, k))]))
    return np.linalg.cholesky(cov) @ (np.sqrt(b - 1) * q[:, 1:k + 1].T)


def _with_chosen(y: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.r_[0.0, y], np.vstack([np.zeros(D.shape[1]), D])


def test_akm_set_matches_the_lcb_hybrid_and_truncation_at_the_same_constant(monkeypatch):
    rng = np.random.default_rng(0)
    for _ in range(5):
        y, D = rng.normal(0.5, 1, 12), rng.normal(0, 1, (12, 50))
        gap, Dz = _with_chosen(y, D)
        Dc = Dz - Dz.mean(1, keepdims=True)
        a = C.akm_set(gap, np.ones(13, bool), Dc, np.ones(13, bool), 0, SET)
        monkeypatch.setattr(L, "akm_projection_c", lambda *x: SET.bonferroni_c(12))
        ref = L.akm_winner(y, np.cov(D), 0.05, 0.1, 10, 1, 2 ** 20)
        j = int(np.argmax(y))
        assert a["winner"] == j + 1 and a["K"] == 12 and a["c"] == pytest.approx(SET.bonferroni_c(12))
        assert (a["lo"], a["hi"]) == pytest.approx(L._truncation(y, np.cov(D), j), rel=1e-9)
        assert a["hybrid"] == pytest.approx(ref["hybrid_lb"], abs=1e-7)
        assert a["proj"] == pytest.approx(ref["proj_lb"], abs=1e-9)


def test_hybrid_bound_covers_the_winner_s_mean_by_brute_force():
    rng = np.random.default_rng(1)
    k = 6
    A = rng.normal(0, 1, (k, k))
    cov = A @ A.T / k + 0.5 * np.eye(k)
    theta = 10 + np.array([0.0, 0.2, 0.4, 0.4, 1.0, 1.5])
    D = _exact_cov_rows(cov, 50, rng)
    assert np.allclose(np.cov(D), cov)
    Dz = np.vstack([np.zeros(50), D])
    Dc = Dz - Dz.mean(1, keepdims=True)
    miss, n = 0, 3000
    for _ in range(n):
        y = rng.multivariate_normal(theta, cov)
        a = C.akm_set(np.r_[0.0, y], np.ones(k + 1, bool), Dc, np.ones(k + 1, bool), 0, SET)
        miss += a["hybrid"] > theta[a["winner"] - 1]
    assert miss / n <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / n)


def test_bonferroni_constant_bounds_the_simulated_one_on_any_subset():
    rng = np.random.default_rng(2)
    D = rng.normal(0, 1, (40, 50)) + rng.normal(0, 1, 50) * 0.8
    D[5] = 0.0
    members = {"all": np.ones(40, bool), "half": np.arange(40) < 20}
    sim = C.akm_simulated_c(D, members, SET.beta, 20000, rng, 2 ** 16)
    assert sim["all"] <= SET.bonferroni_c(39) and sim["half"] <= SET.bonferroni_c(39)
    assert sim["half"] <= sim["all"] + 0.05 and np.isfinite(sim["all"])
    assert SET.bonferroni_c(1000) > SET.bonferroni_c(39)


def test_zero_variance_winner_ties_and_non_positive_gaps():
    gap = np.array([0.0, 0.3, 0.3, 0.1])
    D = np.vstack([np.zeros(50), np.full(50, 0.3), np.random.default_rng(3).normal(0.3, 0.1, 50), np.zeros(50) + 0.1])
    Dc = D - D.mean(1, keepdims=True)
    a = C.akm_set(gap, np.ones(4, bool), Dc, np.ones(4, bool), 0, SET)
    assert a["winner"] == 1 and a["sigma"] == 0 and a["A"] == pytest.approx(0.3) and not a["bounds"]
    neg = C.akm_set(-np.abs(gap), np.ones(4, bool), Dc, np.ones(4, bool), 0, SET)
    assert neg["A"] == 0 and not neg["bounds"]
    unscored = C.akm_set(gap, np.array([True, False, True, True]), Dc[[0, 2, 3]], np.ones(4, bool), 0, SET)
    assert unscored["winner"] == 1 and not unscored["winner_scored"] and np.isnan(unscored["A"])


def test_k_counts_pruned_options_and_truncation_uses_scored_ones_only():
    rng = np.random.default_rng(4)
    gap, Dz = _with_chosen(rng.normal(0.2, 0.05, 30), rng.normal(0, 0.05, (30, 50)))
    Dc = Dz - Dz.mean(1, keepdims=True)
    full = C.akm_set(gap, np.ones(31, bool), Dc, np.ones(31, bool), 0, SET)
    sc = np.ones(31, bool)
    sc[np.argsort(gap)[:10]] = False
    sc[0] = True
    pr = C.akm_set(gap, sc, Dc[sc], np.ones(31, bool), 0, SET)
    assert full["K"] == pr["K"] == 30 and pr["c"] == full["c"] and pr["winner"] == full["winner"]
    assert pr["lo"] <= full["lo"] and pr["hi"] >= full["hi"]


def test_monotone_sets_one_total_for_both_orders_and_the_o_star_rule():
    rng = np.random.default_rng(5)
    for i in range(20):
        a = _arr(rng, noise=0.005 + 0.01 * (i % 3))
        st = C.akm_stats(a, SET)
        r = st["refs"]
        assert st["ok"] and r["CW"] >= r["C"] and r["CT"] >= r["C"] and r["F"] >= max(r["CW"], r["CT"]) >= 0
        assert st["R_W_sf"] + st["R_T_sf"] == pytest.approx(st["R_W_tf"] + st["R_T_tf"], abs=1e-15)
        assert st["R"] == pytest.approx(st["R_C"] + st["R_W"] + st["R_T"], abs=1e-15)
        assert min(st["R_C"], st["R_W"], st["R_T"], st["R_W_sf"], st["R_T_sf"], st["R_W_tf"], st["R_T_tf"]) >= 0
        A = {k: v["A"] for k, v in st["sets"].items()}
        for k, chain in C.CHAINS.items():
            if r[k] == 0:
                assert st[f"j_{k}"] == a["chosen"]
            else:
                first = next(t for t in chain if A[t] == r[k])
                assert st[f"j_{k}"] == st["sets"][first]["winner"]
            assert st[f"changed_{k}"] == (r[k] != A[k])


def test_o_star_is_the_smallest_set_winner_when_a_larger_set_bound_is_lower():
    a = _arr(np.random.default_rng(6), noise=0.001)
    team_rel = (a["frame"] == a["release"]) & (a["kind"] == "team")
    j_c = int(np.flatnonzero(team_rel)[2])
    j_x = int(np.flatnonzero((a["frame"] == 100) & (a["kind"] == "aim"))[0])
    a["ev_v2"] = a["ev_v2"] * 0.01
    a["ev_v2"][j_c], a["ev_v2"][j_x] = 0.05, 0.3
    a["E"] = a["ev_v2"][:, None] + np.random.default_rng(7).normal(0, 1, a["E"].shape) * 0.001
    a["E"][j_x] = a["ev_v2"][j_x] + np.random.default_rng(8).normal(0, 1, a["E"].shape[1]) * 1.0
    st = C.akm_stats(a, SET)
    assert st["sets"]["F"]["winner"] == j_x and st["sets"]["F"]["A"] < st["sets"]["C"]["A"]
    assert st["refs"]["F"] == st["sets"]["C"]["A"] and st["j_F"] == j_c and st["changed_F"]
    shift = np.where(np.arange(len(a["E"])) == a["chosen"], 0.0, 1.0)
    zero = dict(a, ev_v2=a["ev_v2"] - shift, E=a["E"] - shift[:, None])
    z = C.akm_stats(zero, SET)
    assert z["R"] == 0 and all(z[f"j_{k}"] == a["chosen"] for k in C.CHAINS)


def test_replicate_truth_rows_never_use_the_truth_column():
    rng = np.random.default_rng(9)
    a = _arr(rng)
    E, aim, frame = a["E"], a["kind"] == "aim", a["frame"]

    def level_of(j: int) -> np.ndarray:
        return X.levels(aim, frame, int(frame[j]))

    j = int(np.argmax(E[:, 0]))
    base = C.akm_replicate(E, j, level_of(j), 0, SET)
    poisoned = E.copy()
    poisoned[:, 0] = rng.normal(0, 100, len(E))
    again = C.akm_replicate(poisoned, j, level_of(j), 0, SET)
    assert again["R"] == base["R"] and again["sets"]["F"]["sigma"] == base["sets"]["F"]["sigma"]
    assert base["sets"]["F"]["g"] == pytest.approx(np.max(np.delete(E[:, 1] - E[j, 1], j)))
    moved = E.copy()
    moved[:, 1] += rng.normal(0, 0.05, len(E))
    assert C.akm_replicate(moved, j, level_of(j), 0, SET)["sets"]["F"]["g"] != base["sets"]["F"]["g"]
    assert C.akm_perfect_agent(E, level_of, SET)["R"] == base["R"]
    a1 = C.akm_replicate(E, j, level_of(j), None, SET)
    assert a1["sets"]["F"]["g"] == pytest.approx(np.max(np.delete(E[:, 0] - E[j, 0], j)))
    est, true = C.akm_a1_possession(E, a["ev_v2"], level_of, SET, 10.0, 7, np.random.default_rng(1))
    _, true_lp = C.a1_possession(E, a["ev_v2"], level_of, 0.05, 10.0, 7, np.random.default_rng(1))
    assert np.array_equal(true, true_lp) and np.all(est >= 0)


def test_akm_without_drops_options_and_flags_an_unscored_reduced_winner():
    rng = np.random.default_rng(10)
    a = _arr(rng)
    full = C.akm_stats(a, SET)
    same = C.akm_without(a, np.zeros(len(a["frame"]), bool), SET)
    assert same["R_T"] == full["R_T"] and same["refs"] == full["refs"]
    red = C.akm_without(a, a["frame"] == 100, SET)
    assert red["ok"] and red["refs"]["C"] == full["refs"]["C"]
    pr = dict(a, scored=a["scored"].copy())
    gap = a["ev_v2"] - a["ev_v2"][a["chosen"]]
    keep = a["frame"] != 101
    cand = keep & (np.arange(len(gap)) != a["chosen"])
    j = int(np.flatnonzero(cand)[np.argmax(gap[cand])])
    pr["ev_v2"] = a["ev_v2"].copy()
    pr["ev_v2"][j] = a["ev_v2"].max() + 0.5
    pr["scored"][j] = False
    pr["E"] = a["E"][pr["scored"]]
    assert not C.akm_without(pr, a["frame"] == 101, SET)["ok"]
    parts = V.w4b_parts_akm("9_1", a, dict(ok=set(), out=set()), full)
    assert parts["n_oos"] == parts["n_off"] == 3 and parts["n_missing"] == 3 and set(parts) >= {"raised_F", "w4b_ok"}


def _subs(seed: int, n_matches: int = 4, per: int = 3) -> list:
    rng = np.random.default_rng(seed)
    return [(m, f"9_{i}", _arr(rng, noise=0.004)) for m in range(n_matches) for i in range(per)]


def test_n_checks_akm_and_the_winner_is_scored_only_when_delta_is_not_negative():
    subs = _subs(11)
    alpha = 0.05
    learned = max(X.delta_over(a["ev_v2"], a["E"], [int(a["chosen"])], alpha) for _, _, a in subs)
    sd = float(np.std([C.akm_stats(a, SET)["R"] for _, _, a in subs], ddof=1))
    assert learned < 0
    assert V.n_checks_akm(subs, alpha, learned, sd)["N-prune-AKM"]["winner_unscored"]
    r = V.n_checks_akm(subs, alpha, 0.0, sd)
    assert set(r) == {"N-prune", "N-prune-AKM", "N-B"} and r["N-prune-AKM"]["winner_unscored"] == []
    assert r["N-prune-AKM"]["n_pairs"] == 4 * len(subs) and r["N-prune-AKM"]["pass_"] is not None
    assert r["N-prune-AKM"]["n_pairs_bounds_differ"] == 0 and r["N-prune"]["pass_"]


def test_akm_rows_null_a1_and_rerun(tmp_path, monkeypatch):
    subs = _subs(12, n_matches=6, per=4)
    nul = V.null_rows(subs, 0.05, "akm")
    assert len(nul) == len(subs) and (nul[["R", "R_W", "R_T"]] >= 0).all().all()
    r = V.a1_check(subs, 0.05, {"lambda_a1": {"lam": 10.0, "converged": True}}, "akm")
    assert r["n"] == len(subs) * P.WW3_A1_DRAWS.value and r["pass_"] is not None
    monkeypatch.setattr(P, "WW3_VALIDATION", replace(P.WW3_VALIDATION, value=tuple(range(6))))
    ws = S.sens_work(tmp_path, "nw")
    for m in range(6):
        d = R.mdir(ws, "B", m)
        poss = [p for mm, p, _ in subs if mm == m]
        d.mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps(dict(possessions=[dict(possession=p) for p in poss], batches=[poss])))
    for m, pos, arr in subs:
        (R.mdir(ws, "B", m) / "b0" / "res").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(R.mdir(ws, "B", m) / "b0" / "res" / f"{pos}.npz", **arr)
    same = V.rerun_check(tmp_path, "nw", subs, 0.05, 0.01, "akm")
    assert same["pass_"] and same["argmax_identical"] == 1.0


def test_akm_check_lists_add_n_prune_akm_to_both_go_lists():
    for akm, lp in zip(V.CHECK_LISTS["akm"], V.CHECK_LISTS["lpair"]):
        assert set(akm) - set(lp) == {"N-prune-AKM"} and len(akm) == len(lp) + 1
    claims = {k: dict(p=0.001) for k in V.WHEN_CLAIMS + V.WHERE_CLAIMS}
    checks = {k: dict(pass_=True) for k in set(V.WHEN_CHECKS_AKM) | set(V.WHERE_CHECKS_AKM)}
    assert V.verdict(claims, checks, [], *V.CHECK_LISTS["akm"])["WHEN"]["verdict"] == "GO"
    checks["N-prune-AKM"] = dict(pass_=None)
    v = V.verdict(claims, checks, [], *V.CHECK_LISTS["akm"])
    assert v["WHEN"]["verdict"] == v["WHERE"]["verdict"] == "INCOMPLETE"
    assert V.verdict(claims, checks, [])["WHEN"]["verdict"] == "GO"
    assert V.mde(0.001, 10) == pytest.approx(0.001 * (2.228139 + 0.879058), rel=1e-5)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


OLD = "A = Param(1, 'NUMERIC', 'a')\nB = Param((2, 3), 'REGLA', 'b')\n"


def _repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    for f, s in (("src/analytics_cup/params.py", OLD), ("pipeline/ww3_run.py", "x = 1\n"),
                 ("pipeline/ww3_verdict.py", "v = 1\n"), ("pipeline/ww3_sens.py", "s = 1\n"),
                 ("pipeline/ww3_refreeze.py", "r = 1\n"), ("pipeline/lib/ww3_checks.py", "c = 1\n")):
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text(s)
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "frozen")
    return repo, _git(repo, "rev-parse", "HEAD")


def _guard(repo: Path, frozen: str, marker: Path) -> list[str]:
    return C.verdict_commit_problems(repo, frozen, marker, C.VERDICT_FREE, C.VERDICT_ADDITIVE, C.VERDICT_PREFIX)


def _commit(repo: Path, changes: dict[str, str]) -> str:
    for f, s in changes.items():
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text(s)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "change")
    return _git(repo, "rev-parse", "HEAD")


def test_verdict_commit_guard_accepts_the_allowlist_and_refuses_everything_else(tmp_path):
    repo, frozen = _repo(tmp_path)
    marker = tmp_path / "VERDICT_APPROVED.txt"
    head = _commit(repo, {"pipeline/ww3_verdict.py": "v = 2\n", "pipeline/lib/ww3_checks.py": "c = 2\n",
                          "tests/test_x.py": "t = 1\n", "notes.md": "n\n",
                          "src/analytics_cup/params.py": OLD + "WW3_AKM_X = Param(0.05, 'REGLA', 'x')\n"})
    assert any("missing" in p for p in _guard(repo, frozen, marker))
    marker.write_text(f"verdict_commit={frozen}\n")
    assert any("not the approved verdict commit" in p for p in _guard(repo, frozen, marker))
    marker.write_text(f"verdict_commit={head}\n")
    assert _guard(repo, frozen, marker) == []
    (repo / "pipeline/ww3_verdict.py").write_text("v = 3\n")
    assert any("not clean" in p for p in _guard(repo, frozen, marker))
    _git(repo, "checkout", "--", "pipeline/ww3_verdict.py")
    (repo / "stray.py").write_text("y = 1\n")
    assert any("not clean" in p for p in _guard(repo, frozen, marker))
    (repo / "stray.py").unlink()
    for change in ({"pipeline/ww3_sens.py": "s = 2\n"}, {"pipeline/ww3_refreeze.py": "r = 2\n"},
                   {"pipeline/ww3_run.py": "x = 2\n"},
                   {"src/analytics_cup/params.py": OLD + "WW3_AKM_X = Param(0.05, 'REGLA', 'x')\n"
                                                         "WW3_OTHER = Param(1, 'REGLA', 'o')\n"},
                   {"src/analytics_cup/params.py": OLD.replace("(2, 3)", "(2, 4)") + "WW3_AKM_X = Param(0.05, 'REGLA', 'x')\n"}):
        repo2, frozen2 = _repo(tmp_path / str(len(list(tmp_path.iterdir()))))
        head2 = _commit(repo2, change)
        marker.write_text(f"verdict_commit={head2}\n")
        probs = _guard(repo2, frozen2, marker)
        assert probs, change


def test_verdict_main_refuses_without_the_verdict_commit_rules(tmp_path, monkeypatch):
    repo, frozen = _repo(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "frozen.json").write_text(json.dumps(dict(commit=frozen)))
    monkeypatch.setattr(R, "guard", lambda *a: None)
    monkeypatch.setattr(V, "REPO", repo)
    monkeypatch.setattr(sys, "argv", ["ww3_verdict.py", "--work", str(work)])
    with pytest.raises(SystemExit, match="verdict refused .*missing"):
        V.main()
    (work / C.VERDICT_MARKER).write_text(f"verdict_commit={frozen}\n")
    monkeypatch.setattr(V, "coverage", lambda w: (_ for _ in ()).throw(RuntimeError("guard passed")))
    with pytest.raises(RuntimeError, match="guard passed"):
        V.main()


APPROVED_VERDICT_COMMIT = "4c48877a6ef2e47a782908dc146dca7ffef0adc3"


def test_this_branch_passes_the_verdict_commit_allowlist():
    if not FROZEN_JSON.exists():
        pytest.skip("no frozen.json of the run")
    frozen = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))["commit"]
    try:
        _git(ROOT, "cat-file", "-e", f"{frozen}^{{commit}}")
    except subprocess.CalledProcessError:
        pytest.skip("frozen commit not in this clone")
    try:
        _git(ROOT, "cat-file", "-e", f"{APPROVED_VERDICT_COMMIT}^{{commit}}")
    except subprocess.CalledProcessError:
        pytest.skip("approved verdict commit not in this clone")
    assert C.scoring_diff_problems(ROOT, frozen, APPROVED_VERDICT_COMMIT, C.VERDICT_FREE, C.VERDICT_ADDITIVE,
                                   C.VERDICT_PREFIX) == []


def test_verdict_allowlist_is_the_gate_text_and_not_a_param():
    if not GATE.exists():
        pytest.skip("GATE file absent")
    text = GATE.read_text(encoding="utf-8")
    sec = text[text.index("## 4d"):text.index("## 5. Verdict")]
    span = sec[sec.index("the diff from the frozen commit to the verdict commit touches only"):
               sec.index("(no existing value changed)")]
    assert set(re.findall(r"`([^`]+)`", span)) == (set(C.VERDICT_FREE) | set(C.VERDICT_ADDITIVE)
                                                   | {"tests/", "*.md", C.VERDICT_PREFIX + "*"})
    assert f"$WORK/{C.VERDICT_MARKER}" in sec and "verdict_commit=<sha>" in sec
    assert not [k for k in dir(P) if k.startswith("WW3_AKM_VERDICT")]


def test_tie_on_the_binding_side_falls_back_to_the_projection_bound():
    rng = np.random.default_rng(14)
    x = rng.normal(0, 0.01, 50)
    D = np.vstack([np.zeros(50), x, 2 * x + rng.normal(0, 0.001, 50)])
    Dc = D - D.mean(1, keepdims=True)
    a = C.akm_set(np.array([0.0, 0.1, 0.1]), np.ones(3, bool), Dc, np.ones(3, bool), 0, SET)
    assert a["winner"] == 1 and a["hi"] == pytest.approx(0.1) and a["tie"]
    assert a["hybrid"] <= 0.1 and a["hybrid"] == pytest.approx(a["proj"]) and a["A"] == max(0.0, a["proj"])
    assert np.isnan(a["median"])


def test_median_unbiased_matches_lcb_and_is_median_unbiased_by_simulation():
    rng = np.random.default_rng(15)
    y, D = rng.normal(0.5, 1, 8), rng.normal(0, 1, (8, 50))
    gap, Dz = _with_chosen(y, D)
    a = C.akm_set(gap, np.ones(9, bool), Dz - Dz.mean(1, keepdims=True), np.ones(9, bool), 0, SET)
    assert a["median"] == pytest.approx(L.akm_winner(y, np.cov(D), 0.05, 0.1, 10, 1, 2 ** 20)["median_unbiased"], abs=1e-7)
    k = 5
    A = rng.normal(0, 1, (k, k))
    cov = A @ A.T / k + 0.5 * np.eye(k)
    theta = 10 + np.array([0.0, 0.3, 0.3, 0.8, 1.2])
    Dk = np.vstack([np.zeros(50), _exact_cov_rows(cov, 50, rng)])
    Dc = Dk - Dk.mean(1, keepdims=True)
    above, n = 0, 3000
    for _ in range(n):
        yy = rng.multivariate_normal(theta, cov)
        r = C.akm_set(np.r_[0.0, yy], np.ones(k + 1, bool), Dc, np.ones(k + 1, bool), 0, SET)
        above += r["median"] > theta[r["winner"] - 1]
    assert abs(above / n - 0.5) <= 3 * np.sqrt(0.25 / n)


def test_reported_extras_count_ties_and_report_the_median_and_deviations():
    rng = np.random.default_rng(16)
    rows = []
    for i in range(6):
        a = _arr(rng)
        a.update(edge=np.zeros(len(a["frame"]), bool), late=np.zeros(len(a["frame"])), offc=np.zeros(len(a["frame"])))
        st = C.akm_stats(a, SET)
        rows.append(dict(V.ref_fields(a, st), **V.akm_fields(0, f"9_{i}", a, st)))
    import pandas as pd
    ex = V.akm_extras(pd.DataFrame(rows))
    for k in C.CHAINS:
        assert {"projection_fallback_tie", "tie_lower_bound", "median_undefined_tie", "median_unbiased_mean",
                "ref_akm_mean"} <= set(ex[k])
        assert ex[k]["ref_akm_mean"] >= 0
    assert {"N-lattice", "N-prune-AKM", "simulated_c", "trunc_tol", "tie_fallback", "unscored_winner", "W4b"} \
        <= set(V.DEVIATIONS)


def test_phase_b_scored_keeps_both_comparators_refs_exact():
    for m, pos, a in _subs(13, n_matches=2, per=4):
        E, e, ch = a["E"], a["ev_v2"], int(a["chosen"])
        aim, frame = a["kind"] == "aim", a["frame"]
        lv = X.levels(aim, frame, int(a["release"]))
        both = V.phase_b_scored(a, 0.05, 0.01)
        assert both[ch] and both[a["placebo"]]
        for c, rf in ((ch, int(a["release"])), (int(a["placebo"]), int(a["placebo_frame"]))):
            lvc = X.levels(aim, frame, rf)
            full = X.set_refs(L.paired_lcb(E, c, 0.05), lvc)
            pr = X.set_refs(L.paired_lcb(E[both], int(np.flatnonzero(np.flatnonzero(both) == c)[0]), 0.05), lvc[both])
            assert pr == pytest.approx(full, abs=0)
        assert np.array_equal(V.phase_b_scored(dict(a, placebo=-1), 0.05, 0.01), V.pruned_scored(E, e, ch, lv, 0.05, 0.01))


def test_tie_on_the_lower_side_has_no_median_and_keeps_the_projection_bound():
    rng = np.random.default_rng(17)
    x = rng.normal(0, 0.01, 50)
    D = np.vstack([np.zeros(50), x, 0.5 * x + rng.normal(0, 0.001, 50)])
    Dc = D - D.mean(1, keepdims=True)
    a = C.akm_set(np.array([0.0, 0.1, 0.1]), np.ones(3, bool), Dc, np.ones(3, bool), 0, SET)
    assert a["winner"] == 1 and a["lo"] == pytest.approx(0.1) and a["hi"] > 0.1
    assert a["tie_lo"] and not a["tie"] and np.isnan(a["median"])
    assert a["hybrid"] <= 0.1 and a["hybrid"] == pytest.approx(a["proj"], abs=1e-12)


def test_iter_res_streams_the_same_possessions_as_all_res(tmp_path):
    rng = np.random.default_rng(18)
    for m in (5, 6):
        for i in range(3):
            d = R.mdir(tmp_path, "B", m) / f"b{i % 2}" / "res"
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"9_{i}.npz", **_arr(rng))
    eager = R.all_res(tmp_path, "B", (5, 6))
    lazy = list(V.iter_res(tmp_path, "B", (5, 6)))
    assert [(m, p) for m, p, _ in lazy] == [(m, p) for m, p, _ in eager]
    assert all(np.array_equal(a["E"], b["E"]) for (_, _, a), (_, _, b) in zip(lazy, eager))
    (R.mdir(tmp_path, "B", 6) / "b0" / "res" / "9_0.npz").write_bytes(b"broken")
    it = V.iter_res(tmp_path, "B", (5, 6))
    assert next(it)[:2] == (5, "9_0")


def test_report_header_counts_the_validation_matches(monkeypatch):
    monkeypatch.setattr(P, "WW3_VALIDATION", replace(P.WW3_VALIDATION, value=(1, 2, 3, 4)))
    assert "4 matches" in V.report_header(1175) and "1175 possessions" in V.report_header(1175)
