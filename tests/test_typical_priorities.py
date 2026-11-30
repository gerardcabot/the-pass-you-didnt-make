import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_all
import typical_priorities as TP
from analytics_cup import dimensions as dims
from analytics_cup import evaluate as E
from analytics_cup import params as P
from conftest import ROOT
from test_evaluate import PASSES, RUN_ENV, Tree, build_tree, every_option, within_set_sd

STEM = P.API_LEARNED_PRESETS.value["typical"]
WEIGHTS = {"ev": 1.0, "receiver_pressure": -0.3, "progression": 0.4}
V2_POOLED_BETA_PER_SD = {"logpi": 1.702474103525234, "ev": 0.49215188009323946,
                         "receiver_pressure": -0.16518874343529127, "progression": 0.21557196999466324}
V2_SCALE = {"logpi": 1.697538285594133, "ev": 0.014563505546545886, "receiver_pressure": 0.8954860274740783,
            "progression": 15.736297491688534}


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    return build_tree(tmp_path)


def write_preset(cache: Path, weights: dict[str, float]) -> Path:
    path = cache / f"{STEM}.json"
    path.write_text(json.dumps({"weights": weights}), encoding="utf-8")
    return path


def test_the_typical_preset_loads_from_the_cache_of_the_run(tree: Tree, tmp_path: Path) -> None:
    cache = tree.outputs / "cache"
    write_preset(cache, WEIGHTS)
    assert dims.resolve_priorities("typical", cache) == WEIGHTS
    run = every_option(tree)
    s = {c: within_set_sd(run, c) for c in ("ev", "dim_receiver_pressure", "dim_progression")}
    cols = {"ev": "ev", "receiver_pressure": "dim_receiver_pressure", "progression": "dim_progression"}
    for m, e in {(p["match_id"], p["event_id"]) for p in PASSES}:
        t = E.evaluate_pass(int(m), e, priorities="typical", outputs=tree.outputs, opendata=tree.opendata)
        o = t["is_option"]
        z = sum(w * t[cols[k]] / s[cols[k]] for k, w in WEIGHTS.items())
        np.testing.assert_allclose(t.loc[o, "priority_score"], s["ev"] * z[o], rtol=1e-12)
        assert t["is_best_priority"].sum() == 1 and bool(t.loc[int(z.where(o).idxmax()), "is_best_priority"])
        assert (t["ev_cost"] >= 0).all()
    explicit = E.evaluate_possession(1, 1, priorities=WEIGHTS, outputs=tree.outputs, opendata=tree.opendata)
    named = E.evaluate_possession(1, 1, priorities="typical", outputs=tree.outputs, opendata=tree.opendata)
    pd.testing.assert_frame_equal(named, explicit)


def test_a_missing_typical_file_is_a_clear_error(tree: Tree) -> None:
    with pytest.raises(FileNotFoundError, match=rf"{STEM}.json is missing.*typical_priorities.py"):
        E.evaluate_pass(1, "8_1", priorities="typical", outputs=tree.outputs, opendata=tree.opendata)
    with pytest.raises(ValueError, match="pass the cache folder"):
        dims.resolve_priorities("typical")


def test_a_typical_file_must_be_normalised_to_w_ev_1(tree: Tree) -> None:
    cache = tree.outputs / "cache"
    write_preset(cache, {"ev": 0.5, "progression": 0.2})
    with pytest.raises(ValueError, match="must be 1"):
        dims.resolve_priorities("typical", cache)
    write_preset(cache, {"progression": 0.2})
    with pytest.raises(ValueError, match="must be 1"):
        dims.resolve_priorities("typical", cache)


def test_the_default_ev_preset_is_unchanged_and_needs_no_file(tree: Tree) -> None:
    assert dims.resolve_priorities("ev") == {"ev": 1.0}
    assert dims.resolve_priorities("ev", tree.outputs / "cache") == {"ev": 1.0}
    assert E.evaluate_pass(1, "8_3", outputs=tree.outputs)["ev_cost"].eq(0.0).all()
    t = E.evaluate_pass(1, "8_3", priorities="ev", outputs=tree.outputs)
    assert t["is_best_priority"].tolist() == t["is_best_ev"].tolist()
    with pytest.raises(ValueError, match=r"unknown priority preset.*typical"):
        dims.resolve_priorities("attack", tree.outputs / "cache")


def test_the_coach_presets_add_their_declared_offset_to_the_typical_weights(tree: Tree) -> None:
    cache = tree.outputs / "cache"
    write_preset(cache, WEIGHTS)
    for name, (base, offsets) in P.API_DERIVED_PRESETS.value.items():
        assert base == "typical"
        expected = {k: WEIGHTS[k] + offsets.get(k, 0.0) for k in WEIGHTS}
        assert dims.resolve_priorities(name, cache) == pytest.approx(expected, rel=0, abs=1e-12)
        named = E.evaluate_pass(1, "8_3", priorities=name, outputs=tree.outputs, opendata=tree.opendata)
        explicit = E.evaluate_pass(1, "8_3", priorities=expected, outputs=tree.outputs, opendata=tree.opendata)
        pd.testing.assert_frame_equal(named, explicit)
    assert dims.resolve_priorities("progress", cache)["progression"] == pytest.approx(1.4, abs=1e-12)
    assert dims.resolve_priorities("free_receiver", cache)["receiver_pressure"] == pytest.approx(-1.3, abs=1e-12)


def test_a_coach_preset_needs_the_learned_base_preset(tree: Tree) -> None:
    with pytest.raises(ValueError, match="pass the cache folder"):
        dims.resolve_priorities("progress")
    with pytest.raises(FileNotFoundError, match=rf"{STEM}.json is missing"):
        dims.resolve_priorities("free_receiver", tree.outputs / "cache")
    with pytest.raises(ValueError, match=r"unknown priority preset.*free_receiver.*progress.*typical"):
        dims.resolve_priorities("attack", tree.outputs / "cache")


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
    got = dims.resolve_priorities("typical", cache)
    assert got["ev"] == 1.0 and set(got) == set(TP.DIMS)
    np.testing.assert_allclose([got[k] for k in TP.DIMS], fitted[1:] / fitted[1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(csv["weight"].dropna(), [got[k] for k in TP.DIMS], rtol=0, atol=1e-12)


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


def test_the_typical_dimensions_are_registered_with_values_and_include_the_value_dimension() -> None:
    assert dims.value_dimension() in TP.DIMS
    for name in TP.DIMS:
        assert dims.DIMENSIONS[name].has_values


@pytest.mark.skipif(not os.environ.get(RUN_ENV), reason=f"{RUN_ENV} (output folder of a full run) not set")
def test_real_run_weights_reproduce_the_team_weights_v2_pooled_fit() -> None:
    out = Path(os.environ[RUN_ENV])
    d = TP.design(out / "cache")
    beta, _ = TP.fit(d)
    assert len(d["ci"]) == 15572
    np.testing.assert_allclose(d["scale"]["logpi"], V2_SCALE["logpi"], rtol=1e-9)
    for k in TP.DIMS:
        np.testing.assert_allclose(d["scale"][k], V2_SCALE[k], rtol=1e-9)
    np.testing.assert_allclose(beta, [V2_POOLED_BETA_PER_SD[t] for t in TP.TERMS], rtol=0, atol=1e-4)
    csv = pd.read_csv(out / f"{STEM}.csv").set_index("term")
    np.testing.assert_allclose(csv["beta_per_sd"], beta, rtol=0, atol=1e-9)
    assert ((csv["ci_lo"] < csv["beta_per_sd"]) & (csv["beta_per_sd"] < csv["ci_hi"])).all()
    assert csv["boot_b"].eq(P.STEP5_BOOT_B.value).all() and csv["ci_level"].eq(P.STEP5_CI_LEVEL.value).all()
    assert csv["n_best_changes"].eq(TP.best_changes(d["Z"], d["M"], TP.ratios(beta))).all()
    got = dims.resolve_priorities("typical", out / "cache")
    np.testing.assert_allclose([got[k] for k in TP.DIMS], beta[1:] / beta[1], rtol=0, atol=1e-9)
    assert got["ev"] == 1.0
