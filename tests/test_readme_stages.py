import subprocess

import numpy as np
import pandas as pd
from scipy import stats

import run_all
import step5_ball_fault as BF
import step5_v11_riskpays as V11
from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR
from conftest import ROOT


def index_of(script: str, args: tuple[str, ...] = ()) -> int:
    cs = [c for _, cmds in run_all.STAGES for c in cmds]
    return next(i for i, c in enumerate(cs) if c["script"] == script and c["args"][:len(args)] == list(args))


def test_turn_is_found_where_the_ball_reverses_and_not_on_a_straight_roll():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0])
    k, cos = BF.turns(x, np.zeros_like(x), 0.01)
    flagged = k[cos < BF.COS_MAX]
    assert BF.LAG == 3
    assert list(flagged) == [1, 2, 3]
    k, cos = BF.turns(np.arange(8.0), np.zeros(8), 0.01)
    assert not (cos < BF.COS_MAX).any()


def test_heading_below_half_the_coordinate_step_is_undefined():
    x = np.array([0.0, 0.004, 0.008, 0.012, 0.008, 0.004, 0.0])
    k, _ = BF.turns(x, np.zeros_like(x), 0.01)
    assert len(k) == 0


def test_fault_needs_every_window_frame_free_and_inside_the_pitch():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0])
    g = pd.DataFrame({"bx": x, "by": 0.0, "step": 0.01, "bdet": True, "inside": True,
                      "mind": [9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0]})
    rows = BF.scan(g)
    assert [r["k_turn"] for r in rows] == [1, 2, 3]
    assert all(r["min_dist"] > P.STEP5_V77_FREE_M.value and r["inside"] for r in rows)
    g.loc[5, "mind"] = 1.0
    g.loc[6, "inside"] = False
    rows = {r["k_turn"]: r for r in BF.scan(g)}
    assert rows[1]["min_dist"] == 1.0 and rows[1]["inside"]
    assert not rows[3]["inside"]


def test_new_readme_stages_follow_their_inputs():
    assert index_of("step3v7_pass_success.py", ("--stage", "fit")) < index_of("step5_ball_fault.py")
    assert index_of("step4_value.py", ("--stage", "altfit", "--altw", "sens")) < \
        index_of("step4_value.py", ("--stage", "altreport"))
    assert index_of("step5_v7_battery.py") < index_of("step5_v11_riskpays.py")


def test_figure1_selection_and_the_presets_summary_run_after_the_api_inputs():
    for args in (("--stage", "select"), ("--stage", "presets")):
        assert index_of("step5_v9_turn.py", ("--stage", "ev")) < index_of("readme_figures.py", args)
        assert index_of("step5_gate.py", ("--stage", "pictx")) < index_of("readme_figures.py", args)
        assert index_of("step5_ball_fault.py") < index_of("readme_figures.py", args)
    assert index_of("step5_v9_turn.py", ("--stage", "ev")) < index_of("typical_priorities.py")
    for published in ("priority_presets_summary.csv", "xpass_check_summary.csv"):
        assert subprocess.run(["git", "check-ignore", "-q", f"outputs/{published}"], cwd=ROOT).returncode != 0


def test_ball_fault_sensitivity_runs_after_its_inputs_and_is_published():
    i = index_of("step5_ball_fault.py", ("--stage", "sens"))
    assert index_of("build_profiles.py") < i and index_of("profile_inputs_v9.py", ("--stage", "verify")) < i
    assert index_of("step5_v9_turn.py", ("--stage", "ev")) < i and index_of("step5_ball_fault.py") < i
    for published in ("step5_ball_fault_sens.csv", "step5_v9_main_summary.csv"):
        assert subprocess.run(["git", "check-ignore", "-q", f"outputs/{published}"], cwd=ROOT).returncode != 0


def test_t_cluster_matches_the_closed_form_and_counts_exclusions_of_the_mean():
    s = np.array([[1.0, 3.0, 2.0], [10.0, 12.0, 0.0], [5.0, 0.0, 0.0]])
    n = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    th, lo, hi, valid = BF.t_cluster(s, n, np.ones(3))
    np.testing.assert_allclose(th[:2], [2.0, 11.0])
    half = stats.t.ppf(1 - (1 - P.STEP5_CI_LEVEL.value) / 2, 2) * np.std([1.0, 3.0, 2.0], ddof=1) / np.sqrt(3)
    np.testing.assert_allclose([lo[0], hi[0]], [2.0 - half, 2.0 + half])
    assert valid.tolist() == [True, True, False]
    assert BF.n_excluding_mean(np.array([0.0, 1.0, 5.0]), np.array([-1.0, 0.5, 4.0]), np.array([3.0, 1.5, 6.0]),
                               np.array([True, True, True])) == 2


def test_riskpays_reads_the_chain_outputs():
    assert V11.CACHE == OUTPUT_DIR / "cache" and V11.OUT == OUTPUT_DIR
