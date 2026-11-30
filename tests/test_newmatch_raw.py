import hashlib
import importlib.util
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import step3v2_pass_success as v2
import step3v9_turn as T9
from analytics_cup import newmatch as N
from analytics_cup import params as P
from conftest import ROOT
from test_newmatch import components

spec = importlib.util.spec_from_file_location("mode2_holdout", ROOT / "tools" / "mode2_holdout.py")
holdout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(holdout)


def raw_match(root: Path, mid: int = 4242) -> Path:
    d = root / "matches" / str(mid)
    d.mkdir(parents=True)
    (d / f"{mid}_match.json").write_text(json.dumps({"id": mid, "players": []}), encoding="utf-8")
    (d / f"{mid}_tracking_extrapolated.jsonl").write_text("", encoding="utf-8")
    (d / f"{mid}_dynamic_events.csv").write_text("event_id\n", encoding="utf-8")
    return d


def bundle_with_run_files(root: Path, fast: str) -> N.Bundle:
    files = {"run/step3v2_folds.csv": b"match_id,fold\n1,0\n", "run/step1c_speed_quantiles.csv": b"q,speed_ms\n"}
    root.mkdir(parents=True)
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    manifest = {"folds": {"1": 0}, "n_folds": 1, "settings": {"AC_FAST": fast},
                "files": {rel: hashlib.sha256(data).hexdigest() for rel, data in files.items()}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return N.load_bundle(root)


def test_raw_match_id_reads_the_id_and_requires_the_three_files(tmp_path):
    d = raw_match(tmp_path)
    assert N.raw_match_id(d) == 4242
    (d / "4242_dynamic_events.csv").unlink()
    with pytest.raises(FileNotFoundError, match="4242_dynamic_events.csv"):
        N.raw_match_id(d)
    (d / "77_match.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="expected one"):
        N.raw_match_id(d)


def test_scratch_run_holds_only_the_match_and_the_bundle_run_files(tmp_path, monkeypatch):
    monkeypatch.setenv(P.FAST_ENV.value, "1")
    monkeypatch.setenv("AC_CONTACT_RULE", "tie0")
    d = raw_match(tmp_path / "data")
    b = bundle_with_run_files(tmp_path / "bundle", "")
    mid, env = N.scratch_run(d, b, tmp_path / "w")
    od, out = Path(env["OPENDATA_DIR"]), Path(env["OUTPUT_DIR"])
    assert mid == 4242
    assert json.loads((od / "matches.json").read_text(encoding="utf-8")) == [{"id": 4242}]
    assert (od / "matches" / "4242").resolve() == d.resolve()
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == ["step1c_speed_quantiles.csv", "step3v2_folds.csv"]
    assert env["CACHE_DIR"] == str(out / "cache") and env["POSE_DERIVED_DIR"] == str(out / "cache" / "pose_derived")
    assert P.FAST_ENV.value not in env and "AC_CONTACT_RULE" not in env
    (out / "cache" / "stale.parquet").write_bytes(b"x")
    _, env = N.scratch_run(d, bundle_with_run_files(tmp_path / "bundle_fast", "1"), tmp_path / "w")
    assert env[P.FAST_ENV.value] == "1"
    assert not (out / "cache" / "stale.parquet").exists()


def test_combine_folds_averages_the_fold_dependent_context_columns():
    rng = np.random.default_rng(3)
    tabs = {k: N.fold_table(components(20 + k).assign(dest_x=rng.uniform(0, 50, 12), offside=False))
            for k in range(3)}
    out = N.combine_folds(tabs)
    np.testing.assert_allclose(out["dest_x"], np.mean([tabs[k]["dest_x"] for k in range(3)], axis=0), atol=1e-15)
    assert (out["offside"] == tabs[0]["offside"]).all()
    part = N.combine_folds({0: tabs[0], 1: tabs[1].drop(columns="dest_x")})
    np.testing.assert_array_equal(part["dest_x"], tabs[0]["dest_x"])


def test_label_trajectories_uses_the_cut_and_marks_missing_heights():
    bf = pd.DataFrame({"max_z": [0.2, 1.5, np.nan, 1.0]})
    out = v2.label_trajectories(bf, 1.0)
    assert out["traj_obs"].tolist() == ["ground", "lofted", "unknown", "ground"]
    assert "traj_obs" not in bf


def test_frozen_ball_physics_learns_nothing(monkeypatch):
    bf = pd.DataFrame({"match_id": [1, 1], "event_id": ["a", "b"], "max_z": [0.5, 3.0]})
    monkeypatch.setattr(v2, "ball_stage", lambda p: (bf, pd.DataFrame()))
    monkeypatch.setattr(v2, "classify_trajectories", lambda b: pytest.fail("frozen ball physics must not learn"))
    ballp = {"flight": {"ground": (0.1, 14.0), "lofted": (0.4, 16.0)}, "k_decel": 0.3, "apex_c": 1.2}
    monkeypatch.setattr(v2, "FROZEN", {"ballp": ballp, P.API_BUNDLE_CUT_KEY.value: 2.0})
    got, out, cls, tab, d = v2.ball_physics(pd.DataFrame())
    assert got is ballp and cls == {"cut_m": 2.0} and tab.empty and d is None
    assert out["traj_obs"].tolist() == ["ground", "lofted"]


def test_gate_keeps_the_old_noise_verdict_as_a_diagnostic():
    x = np.array([0.0, 0.01, 0.02, 0.03])
    zero, seeds = np.zeros(4), [np.array([0.0, 0.02, 0.03, 0.04]), np.array([0.01, 0.01, 0.02, 0.05])]
    row = holdout.gate_row("P", x, [zero, *seeds], 0.0)
    assert row["reference"].startswith("seed noise")
    assert row["ref_max"] == 0.05 and row["ref_q95"] == np.quantile(np.concatenate(seeds), 0.95)
    assert row["union_q95"] == np.quantile(np.concatenate([zero, *seeds]), 0.95)
    assert row["old_rule_pass"] and not row["adopted"]
    assert not holdout.gate_row("P", x, [zero, *seeds], 1e-12)["old_rule_pass"]
    run = np.array([0.0, 0.0, 0.0, 0.001])
    row = holdout.gate_row("P", x, [run, *seeds], None)
    assert row["reference"].startswith("union") and row["ref_q95"] == row["union_q95"]


def test_gate_adopts_only_an_exact_reproduction():
    tol = P.API_MODE2_EXACT_ATOL.value
    refs = [np.zeros(3), np.array([0.01, 0.02, 0.03])]
    assert holdout.gate_row("D", np.array([0.0, tol / 2, tol]), refs, 0.0)["adopted"]
    assert not holdout.gate_row("D", np.array([0.0, 0.0, 2 * tol]), refs, 0.0)["adopted"]


def test_an_option_gets_the_same_delay_draws_alone_and_in_a_batch():
    rng = np.random.default_rng(3)
    n = 40
    op = pd.DataFrame({"match_id": np.repeat([7, 8], n // 2), "event_id": [f"8_{i}" for i in range(n)],
                       "player_id": rng.integers(1, 99, n)})
    w, k1, k2 = rng.uniform(0.2, 0.8, n), rng.uniform(1, 9, n), rng.uniform(0.1, 1, n)
    allrows = T9.orientation_draws(op, np.arange(n), 5, 16, w, k1, k2)
    sub = op.iloc[[3, 17, 30]].reset_index(drop=True)
    alone = T9.orientation_draws(sub, np.arange(3), 5, 16, w[[3, 17, 30]], k1[[3, 17, 30]], k2[[3, 17, 30]])
    assert np.array_equal(alone, allrows[[3, 17, 30]])
    other = T9.orientation_draws(op, np.arange(n), 6, 16, w, k1, k2)
    assert not np.allclose(other, allrows)
    assert T9.option_seed(5, 7, "8_3", 12) == [5, 7, zlib.crc32(b"8_3"), 12]
