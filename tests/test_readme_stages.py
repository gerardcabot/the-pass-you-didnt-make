import numpy as np
import pandas as pd

import run_all
import step5_ball_fault as BF
import step5_v11_riskpays as V11
from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR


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


def test_riskpays_reads_the_chain_outputs():
    assert V11.CACHE == OUTPUT_DIR / "cache" and V11.OUT == OUTPUT_DIR
