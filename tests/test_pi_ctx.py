import inspect
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_all
import step3v4_pass_success as v4
import step5_gate as G
import step5_v9_turn as T
from analytics_cup import params as P
from conftest import ROOT

K7 = P.PI_CTX_KNOT_Q.value[7]


def true_effect(x: np.ndarray) -> np.ndarray:
    return -1.5 * np.tanh(1.5 * x)


def synthetic(n_pass: int, n_opt: int, seed: int, effect: bool = True) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_pass * n_opt
    grp = np.repeat(np.arange(n_pass), n_opt)
    X = rng.standard_normal((n, 3))
    d1a = rng.normal(0.0, 1.0, n)
    u = X @ np.array([0.8, -0.5, 0.3]) + (true_effect(d1a) if effect else 0.0)
    choice = (u + rng.gumbel(size=n)).reshape(n_pass, n_opt).argmax(1)
    ch = np.zeros(n, bool)
    ch[np.arange(n_pass) * n_opt + choice] = True
    return dict(X=X, d1a=d1a, grp=grp, ch=ch, fold=grp % 3, u=u)


def block_d_oof(X: np.ndarray, grp: np.ndarray, ch: np.ndarray, fold: np.ndarray) -> np.ndarray:
    p = np.zeros(len(grp))
    for fo in np.unique(fold):
        tr, te = fold != fo, fold == fo
        b, _, _ = v4.clogit_fit(X[tr], grp[tr], ch[tr])
        p[te], _ = v4.softmax_grp(X[te] @ b, grp[te])
    return p


def test_spline_fit_recovers_a_known_receiver_pressure_effect():
    d = synthetic(4000, 10, 1)
    fit = G.fit_pi_ctx(d["X"], d["d1a"], d["grp"], d["ch"], np.ones(len(d["grp"]), bool), K7)
    grid = np.linspace(*np.quantile(d["d1a"], [0.05, 0.95]), 41)
    est = G.ctx_columns(grid, fit) @ fit.beta[d["X"].shape[1]:]
    est, tru = est - est.mean(), true_effect(grid) - true_effect(grid).mean()
    assert np.corrcoef(est, tru)[0, 1] > 0.99
    assert np.max(np.abs(est - tru)) < 0.25
    np.testing.assert_allclose(fit.beta[:3], [0.8, -0.5, 0.3], atol=0.1)


def test_out_of_fold_pi_ctx_beats_block_d_when_the_effect_exists():
    d = synthetic(3000, 10, 2)
    p_pi, p_ctx, tab, _ = G.pi_ctx_oof(d["X"], d["d1a"], d["grp"], d["ch"], d["fold"], K7)
    assert np.mean(np.log(p_ctx[d["ch"]])) - np.mean(np.log(p_pi[d["ch"]])) > 0.05
    p_true, _ = v4.softmax_grp(d["u"], d["grp"])
    assert np.mean(np.abs(p_ctx - p_true)) < 0.5 * np.mean(np.abs(p_pi - p_true))
    assert list(tab["fold"]) == [0, 1, 2] and tab["ctx_newton_steps"].le(P.PI_CTX_NEWTON_MAX.value).all()


def test_the_block_d_refit_reproduces_the_avail_stage_oof_exactly():
    d = synthetic(1500, 10, 3)
    ref = block_d_oof(d["X"], d["grp"], d["ch"], d["fold"])
    p_pi, p_ctx, _, _ = G.pi_ctx_oof(d["X"], d["d1a"], d["grp"], d["ch"], d["fold"], K7)
    assert np.array_equal(p_pi, ref) and not np.allclose(p_ctx, ref)


def test_passes_without_d1a_keep_the_block_d_probability():
    d = synthetic(1500, 10, 4)
    d1a = d["d1a"].copy()
    gone = np.isin(d["grp"], [5, 6, 700])
    d1a[np.flatnonzero(gone)[::10]] = np.nan
    p_pi, p_ctx, _, _ = G.pi_ctx_oof(d["X"], d1a, d["grp"], d["ch"], d["fold"], K7)
    assert np.array_equal(p_ctx[gone], p_pi[gone])
    assert not np.allclose(p_ctx[~gone], p_pi[~gone])
    np.testing.assert_allclose(pd.Series(p_ctx).groupby(d["grp"]).sum(), 1.0)


def test_a_capped_fit_is_finished_by_newton_at_the_same_optimum(monkeypatch):
    d = synthetic(1500, 10, 5)
    rows = np.ones(len(d["grp"]), bool)
    full = G.fit_pi_ctx(d["X"], d["d1a"], d["grp"], d["ch"], rows, K7)
    monkeypatch.setattr(P, "PI_CTX_MAXITER", replace(P.PI_CTX_MAXITER, value=50))
    capped = G.fit_pi_ctx(d["X"], d["d1a"], d["grp"], d["ch"], rows, K7)
    assert capped.newton_steps >= 1

    def nll(fit: G.CtxFit) -> float:
        Xd = np.hstack([d["X"], G.ctx_columns(d["d1a"], fit)])
        return float(v4.clogit_nll(fit.beta, Xd, d["grp"], d["ch"])[0])
    assert abs(nll(capped) - nll(full)) < 1e-9


def test_a_fit_that_never_converges_raises(monkeypatch):
    d = synthetic(500, 10, 6)
    monkeypatch.setattr(P, "PI_CTX_MAXITER", replace(P.PI_CTX_MAXITER, value=1))
    monkeypatch.setattr(P, "PI_CTX_NEWTON_MAX", replace(P.PI_CTX_NEWTON_MAX, value=0))
    with pytest.raises(RuntimeError, match="not converged"):
        G.fit_pi_ctx(d["X"], d["d1a"], d["grp"], d["ch"], np.ones(len(d["grp"]), bool), K7)


def test_d1a_is_minus_log_of_the_floored_distance():
    nn = np.array([0.0, 0.05, P.PI_CTX_FLOOR_M.value, 1.0, np.e])
    np.testing.assert_allclose(G.pi_ctx_d1a(nn), [-np.log(P.PI_CTX_FLOOR_M.value)] * 3 + [0.0, -1.0])


def test_harrell_knots_and_the_learned_count_are_declared():
    q = P.PI_CTX_KNOT_Q.value
    assert all(len(q[k]) == k and list(q[k]) == sorted(q[k]) for k in q)
    assert P.PI_CTX_KNOTS.value in q and P.PI_CTX_KNOTS.tag == "LEARNED"
    assert P.PI_CTX_FLOOR_M.tag == "REGLA" and P.PI_CTX.tag == "REGLA" and P.PI_CTX_NEWTON_MAX.tag == "NUMERIC"
    assert P.PI_CTX_STATES.value in P.PI_CTX_STATE_FILES.value


def test_pi_ctx_is_on_by_default_and_off_under_the_sensitivity_switch():
    assert P.PI_CTX.value is True
    code = "from analytics_cup import params as P; print(P.PI_CTX.value)"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                       env=dict(env, **{P.PI_CTX_ENV.value: "0"}))
    assert r.stdout.strip() == "False", r.stderr
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                       env=dict(env, **{P.PI_CTX_ENV.value: "yes"}))
    assert r.returncode != 0 and "yes" in r.stderr


def write_choice_files(cache: Path) -> pd.DataFrame:
    keys = pd.DataFrame({"match_id": [1, 1, 1], "event_id": ["a", "a", "a"], "player_id": [10, 11, 12]})
    keys.assign(p_avail_oof=[0.2, 0.3, 0.5]).to_parquet(cache / "step3v7_option_psuccess.parquet")
    keys.assign(**{P.PI_CTX_COL.value: [0.6, 0.3, 0.1]}).to_parquet(cache / f"{P.PI_CTX_FILE.value}.parquet")
    return keys


def test_the_choice_source_follows_the_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "CACHE", tmp_path)
    write_choice_files(tmp_path)
    assert list(G.choice_probs(True)["pi_raw"]) == [0.6, 0.3, 0.1]
    assert list(G.choice_probs(False)["pi_raw"]) == [0.2, 0.3, 0.5]


def test_switch_off_feeds_the_old_p_avail_oof_exactly(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "CACHE", tmp_path)
    write_choice_files(tmp_path)
    monkeypatch.setattr(P, "PI_CTX", replace(P.PI_CTX, value=False))
    seen = {}
    monkeypatch.setattr(G, "stage_v2build", lambda *a, **k: seen.update(k))
    G.stage_final()
    old = pd.read_parquet(tmp_path / "step3v7_option_psuccess.parquet")["p_avail_oof"].to_numpy()
    assert np.array_equal(G.choice_probs(seen["pi_ctx"])["pi_raw"].to_numpy(), old)


def test_run_settings_record_the_effective_pi_ctx():
    assert run_all.run_settings({})["PI_CTX"] is P.PI_CTX.value
    assert P.PI_CTX_ENV.value not in run_all.run_settings({P.PI_CTX_ENV.value: "1"})
    assert run_all.run_settings({P.PI_CTX_ENV.value: "1"}) == run_all.run_settings({})


def test_final_builds_take_pi_from_the_switch(monkeypatch):
    seen = {}
    monkeypatch.setattr(G, "stage_v2build", lambda *a, **k: seen.update(k))
    G.stage_final()
    assert seen["pi_ctx"] is P.PI_CTX.value
    seen.clear()
    G.stage_v3final()
    assert seen.get("pi_ctx", False) is False
    assert "pi_ctx=P.PI_CTX.value" in inspect.getsource(T.stage_ev)


def commands(stages: list) -> list[tuple[int, dict]]:
    return list(enumerate(c for _, cmds in stages for c in cmds))


def position(stages: list, script: str, args: tuple[str, ...]) -> int:
    return next(i for i, c in commands(stages) if c["script"] == script and c["args"][:len(args)] == list(args))


@pytest.mark.parametrize("n_folds", [P.V2_N_FOLDS.value, P.FAST_OVERRIDES.value["V2_N_FOLDS"]])
def test_pi_ctx_stage_sits_between_its_inputs_and_every_pi_reader(n_folds):
    st = run_all.build_stages(n_folds)
    s4 = dict(st)["s4"]
    pictx = position(st, "step5_gate.py", ("--stage", "pictx"))
    assert s4[-1]["args"] == ["--stage", "pictx"]
    assert pictx > position(st, "step4_value.py", ("--stage", "v2"))
    assert pictx > position(st, "step4_value.py", ("--stage", "v3states"))
    assert pictx < position(st, "step5_gate.py", ("--stage", "final"))
    assert pictx < position(st, "step5_v9_turn.py", ("--stage", "ev"))
    outs = [Path(o).name for o in s4[-1]["outs"]]
    assert outs == [f"{P.PI_CTX_FILE.value}.parquet", f"{P.PI_CTX_FILE.value}_checks.csv", P.PI_CTX_MODELS_FILE.value]
    v2 = s4[[c["args"] for c in s4].index(["--stage", "v2"])]
    assert any(Path(o).name == P.PI_CTX_STATE_FILES.value["ii2"] for o in v2["outs"])
    assert not run_all.fast_skipped(s4[-1])
