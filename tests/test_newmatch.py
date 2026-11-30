import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import newmatch_inputs as NI
import run_all
import step5_feasibility as F
import step5_gate as G
from analytics_cup import newmatch as N
from analytics_cup import params as P
from test_pi_ctx import K7, synthetic


def components(seed: int, n_pass: int = 3, k: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_pass):
        for j in range(k):
            rows.append(dict(match_id=7, event_id=f"8_{e}", player_id=100 + j, chosen=j == e % k,
                             is_option=not (j == 3 and e != 3 % k), p_success=rng.uniform(0.2, 0.95),
                             p_executable=rng.uniform(0.5, 1.0), v_success=rng.uniform(0.0, 0.05),
                             v_loss=rng.uniform(-0.08, 0.0), v_not_executed=rng.uniform(-0.05, 0.0),
                             pi_raw=rng.uniform(0.05, 1.0)))
    return pd.DataFrame(rows)


def write_bundle(root: Path, folds: dict[int, int], files: dict[str, bytes]) -> Path:
    root.mkdir(parents=True)
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    manifest = {"folds": {str(m): k for m, k in folds.items()}, "n_folds": len(set(folds.values())),
                "files": {rel: hashlib.sha256(data).hexdigest() for rel, data in files.items()}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_fold_table_follows_the_stage_v2build_formulas():
    c = components(0)
    t = N.fold_table(c)
    ev = c["p_executable"] * (c["p_success"] * c["v_success"] + (1 - c["p_success"]) * c["v_loss"]) \
        + (1 - c["p_executable"]) * c["v_not_executed"]
    np.testing.assert_allclose(t["ev"], ev, rtol=0, atol=1e-15)
    m = c["is_option"] | c["chosen"]
    pi = np.where(m, c["pi_raw"], 0.0)
    pi = pi / pd.Series(pi).groupby(c["event_id"]).transform("sum")
    np.testing.assert_allclose(t["pi"], pi, atol=1e-15)
    assert (t.loc[~m, "pi"] == 0).all()
    for e, g in t.groupby("event_id"):
        typ = float((g["pi"] * np.where(g["is_option"], g["ev"], 0.0)).sum())
        chosen = float(g.loc[g["chosen"], "ev"].iloc[0])
        assert g["ev_typical"].nunique() == 1 and abs(g["ev_typical"].iloc[0] - typ) < 1e-15
        assert abs(g["d_pass"].iloc[0] - (chosen - typ)) < 1e-15


def test_fold_table_keeps_a_chosen_offside_option_and_nan_pi_when_the_set_has_no_weight():
    c = components(1)
    c.loc[c["chosen"], "is_option"] = False
    t = N.fold_table(c)
    assert t.loc[t["chosen"], "is_option"].all()
    c.loc[c["event_id"] == "8_0", "pi_raw"] = 0.0
    t = N.fold_table(c)
    assert t.loc[t["event_id"] == "8_0", ["pi", "ev_typical", "d_pass"]].isna().all().all()
    assert t.loc[t["event_id"] != "8_0", "d_pass"].notna().all()


def test_fold_table_gives_the_same_scores_when_passes_have_different_option_counts():
    c = components(8)
    full = N.fold_table(c)
    drop = c[~((c["event_id"] == "8_1") & (c["player_id"] == 103))]
    part = N.fold_table(drop.sample(frac=1.0, random_state=0))
    keep = full["event_id"] != "8_1"
    np.testing.assert_allclose(part.loc[part["event_id"] != "8_1", "d_pass"], full.loc[keep, "d_pass"], atol=1e-15)
    g = part[part["event_id"] == "8_1"]
    assert len(g) == 3 and abs(g["pi"].sum() - 1) < 1e-15
    typ = float((g["pi"] * np.where(g["is_option"], g["ev"], 0.0)).sum())
    assert abs(g["ev_typical"].iloc[0] - typ) < 1e-15


def test_fold_table_needs_one_chosen_option_per_pass():
    c = components(2)
    c.loc[c.index[0], "chosen"] = True
    with pytest.raises(ValueError, match="exactly one chosen"):
        N.fold_table(c.assign(chosen=c["chosen"] | (c["player_id"] == 101)))


def test_combine_folds_averages_columns_and_reports_the_fold_spread():
    tabs = {k: N.fold_table(components(10 + k)) for k in range(3)}
    out = N.combine_folds(tabs)
    for col in ("ev", "d_pass", "pi", "p_success"):
        np.testing.assert_allclose(out[col], np.mean([tabs[k][col] for k in range(3)], axis=0), atol=1e-15)
    np.testing.assert_allclose(out["ev_fold_sd"], np.std([tabs[k]["ev"] for k in range(3)], axis=0), atol=1e-15)
    assert (out["n_folds"] == 3).all()
    assert (out.groupby("event_id")["is_best_ev"].sum() == 1).all()
    one = N.combine_folds({0: tabs[0]})
    assert (one["ev_fold_sd"] == 0).all() and np.array_equal(one["ev"], tabs[0]["ev"])


def test_combine_folds_refuses_tables_of_different_options():
    a, b = N.fold_table(components(3)), N.fold_table(components(4))
    with pytest.raises(ValueError, match="same options"):
        N.combine_folds({0: a, 1: b.assign(player_id=b["player_id"] + 1)})


def test_a_match_of_the_run_uses_its_own_fold_and_a_new_match_every_fold(tmp_path):
    b = N.load_bundle(write_bundle(tmp_path / "b", {1: 0, 2: 1, 3: 2, 4: 0}, {"cache/x.bin": b"x"}))
    assert N.model_folds(b, 2) == [1]
    assert N.model_folds(b, 999) == [0, 1, 2]
    with pytest.raises(ValueError, match="folds \\[1\\]"):
        N.evaluate_components(b, 2, {0: components(5)})
    out = N.evaluate_components(b, 999, {k: components(5) for k in (0, 1, 2)})
    assert (out["ev_fold_sd"] < 1e-15).all()


def test_load_bundle_detects_a_changed_file(tmp_path):
    root = write_bundle(tmp_path / "b", {1: 0}, {"cache/m.pkl": pickle.dumps({"a": 1})})
    assert N.load_bundle(root).pickle("cache/m.pkl") == {"a": 1}
    (root / "cache/m.pkl").write_bytes(pickle.dumps({"a": 2}))
    with pytest.raises(RuntimeError, match="differ from the manifest"):
        N.load_bundle(root)
    with pytest.raises(KeyError):
        N.load_bundle(root, verify=False).path("cache/other.pkl")


def test_pi_predict_with_the_saved_fold_fits_reproduces_the_out_of_fold_pi():
    d = synthetic(900, 10, 5)
    p_pi, p_ctx, _, models = G.pi_ctx_oof(d["X"], d["d1a"], d["grp"], d["ch"], d["fold"], K7)
    for k, m in models.items():
        te = d["fold"] == k
        a, b = G.pi_predict(d["X"][te], d["d1a"][te], d["grp"][te], m["block_d"], m["ctx"])
        assert np.array_equal(a, p_pi[te]) and np.array_equal(b, p_ctx[te])


def test_feas_index_matches_the_v5_model_forms():
    rng = np.random.default_rng(6)
    Gs, Z3 = rng.standard_normal((5, 4, 3)), rng.standard_normal((5, 4))
    th = np.array([0.5, 1.0, -2.0, 0.25, 9.0])
    np.testing.assert_allclose(F.feas_index("M1_direct", th[:4], Gs, Z3), 0.5 + Gs @ th[1:4])
    np.testing.assert_allclose(F.feas_index("M2_joint", th, Gs, Z3), 0.5 + Gs @ th[1:4])
    np.testing.assert_allclose(F.feas_index("M3_calmap", th[:2], Gs, Z3), 0.5 + 1.0 * Z3)
    with pytest.raises(ValueError, match="unknown"):
        F.feas_index("M4", th, Gs, Z3)


def test_predict_f_uses_the_chosen_model_and_the_fold_standardisation(tmp_path):
    rng = np.random.default_rng(7)
    mu, sd = rng.standard_normal(3), rng.uniform(0.5, 2.0, 3)
    th1 = np.array([1.0, 0.3, -0.2, 0.1])
    models = {"chosen": "M1_direct", "folds": {0: {"mu": mu, "sd": sd, "M1_direct": th1}}}
    root = write_bundle(tmp_path / "b", {1: 0},
                        {f"cache/{P.STEP5_V5_MODELS_FILE.value}": pickle.dumps(models)})
    G_ = rng.standard_normal((2, 4, 3))
    f = N.predict_f(N.load_bundle(root), 0, G_)
    np.testing.assert_allclose(f, 1 / (1 + np.exp(-(1.0 + ((G_ - mu) / sd) @ th1[1:]))), atol=1e-15)


def test_the_bundle_stage_runs_last_and_declares_the_manifest():
    names = [s for s, _ in run_all.STAGES]
    assert names[-1] == "bundle"
    (cmd,) = run_all.STAGES[-1][1]
    assert cmd["script"] == "model_bundle.py"
    assert cmd["outs"] == [f"{run_all.C}/{P.API_BUNDLE_DIR.value}/manifest.json"]
    outs = {Path(o).name for _, cs in run_all.STAGES for c in cs for o in c["outs"]}
    assert {P.PI_CTX_MODELS_FILE.value, P.STEP5_V5_MODELS_FILE.value} <= outs
    produced = outs | {Path(o).name for o in P.API_BUNDLE_RUN_FILES.value}
    single = [n for n in P.API_BUNDLE_CACHE_FILES.value if "{fold}" not in n]
    assert [n for n in single if n not in produced] == []


def feasibility_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sizes: list[int], seed: int = 0):
    rng = np.random.default_rng(seed)
    gn = len(F.GN)
    mu, sd = rng.standard_normal(gn), rng.uniform(0.5, 2.0, gn)
    th = rng.standard_normal(gn + 1) * 0.3
    models = {"chosen": "M1_direct", "folds": {0: {"mu": mu, "sd": sd, "M1_direct": th}}}
    bundle = N.load_bundle(write_bundle(tmp_path / "b", {1: 0},
                                        {f"cache/{P.STEP5_V5_MODELS_FILE.value}": pickle.dumps(models)}))
    rows = []
    for e, size in enumerate(sizes):
        dp = rng.uniform(0.0, 30.0, 22)
        for j in range(size):
            rows.append({"match_id": 7, "event_id": f"8_{e}", "player_id": 100 + j,
                         "traj": "lofted" if (e + j) % 3 == 0 else "ground", "th_in": rng.uniform(-3, 3),
                         "one_touch": float(j % 2), "passer_v_along": rng.uniform(-3, 8),
                         **{f"dp_{i:02d}": dp[i] for i in range(22)},
                         **{f"dl_{i:02d}": rng.uniform(0.0, 30.0) for i in range(22)}})
    g = pd.DataFrame(rows)
    cache = tmp_path / "cache"
    cache.mkdir()
    v6c = ["passer_v_along"] + [f"dp_{i:02d}" for i in range(22)] + [f"dl_{i:02d}" for i in range(22)]
    g[N.OKEYS + v6c].to_parquet(cache / "step3v6_features.parquet", index=False)
    monkeypatch.setattr(NI, "CC", cache)
    return bundle, g[N.OKEYS + ["traj"]], g[N.OKEYS + ["th_in", "one_touch"]]


def reference_feasibility(bundle: N.Bundle, g: pd.DataFrame, avail: pd.DataFrame, cache: Path) -> np.ndarray:
    v6 = pd.read_parquet(cache / "step3v6_features.parquet")
    m = g.merge(avail, on=N.OKEYS).merge(v6, on=N.OKEYS)
    k = int(m.groupby(N.KEYS).size().iloc[0])
    G_ = F.kern(F.geometry(m, len(m) // k, k), *P.STEP5_V5_H.value)
    return N.predict_f(bundle, 0, G_).ravel()


def test_feasibility_with_constant_option_counts_is_the_unpadded_computation(tmp_path, monkeypatch):
    bundle, o5, avail = feasibility_inputs(tmp_path, monkeypatch, [4, 4, 4])
    f = NI.feasibility(bundle, 0, o5, avail)
    assert np.array_equal(f, reference_feasibility(bundle, o5, avail, tmp_path / "cache"))


def test_feasibility_accepts_passes_with_fewer_options_and_matches_each_pass_alone(tmp_path, monkeypatch):
    sizes = [4, 3, 4, 2]
    bundle, o5, avail = feasibility_inputs(tmp_path, monkeypatch, sizes, seed=1)
    f = NI.feasibility(bundle, 0, o5, avail)
    assert f.shape == (sum(sizes),) and np.isfinite(f).all()
    start = 0
    for e, size in enumerate(sizes):
        rows = o5["event_id"] == f"8_{e}"
        alone = reference_feasibility(bundle, o5[rows], avail[rows], tmp_path / "cache")
        np.testing.assert_allclose(f[start:start + size], alone, rtol=0, atol=1e-14)
        start += size


def test_a_pass_with_one_option_fewer_flows_through_the_fold_table_with_renormalised_pi():
    c = components(9, n_pass=3, k=4)
    c = c[~((c["event_id"] == "8_1") & (c["player_id"] == 103))]
    t = N.fold_table(c)
    assert t.groupby("event_id").size().to_dict() == {"8_0": 4, "8_1": 3, "8_2": 4}
    assert np.allclose(t.groupby("event_id")["pi"].sum(), 1.0)
    assert t["d_pass"].notna().all()
