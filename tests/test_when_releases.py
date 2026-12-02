import numpy as np
import pandas as pd

import step3v9_turn as T9
from analytics_cup import params as P
from analytics_cup import when_releases as WRel
from analytics_cup.tracking import TrackingArrays

COL = P.WHEN_CONTACT_COLUMN.value


def tracking(n_frames: int = 30) -> TrackingArrays:
    xy = np.zeros((n_frames, 2, 2), np.float32)
    xy[:, 0, 0] = np.arange(n_frames) * 0.1
    ball = np.zeros((n_frames, 3))
    ball[:, 0] = xy[:, 0, 0] + 0.5
    ball[15:20, 2] = 3.0
    ball[22:, 0] += 10.0
    detected = np.ones((n_frames, 2), bool)
    detected[8, 0] = False
    return TrackingArrays(1, np.arange(n_frames), np.ones(n_frames), ball, np.ones(n_frames, bool), np.array([11, 12]),
                          np.array([1, 1]), xy, detected, {})


def test_controlled_limits_leave_the_match_out():
    p = pd.DataFrame({"match_id": [1] * 50 + [2] * 50, "ball_passer_dist": list(range(50)) + [1000] * 50,
                      "ball_z": list(range(50)) + [1000] * 50})
    d, z = WRel.controlled_limits(p, 2, 0.5)
    assert d == z == 24.5
    assert WRel.controlled_limits(p, 1, 0.5)[0] == 1000


def test_candidate_frames_need_a_detected_close_low_ball_and_always_contain_the_release():
    ta = tracking()
    pm = pd.DataFrame({"match_id": [1], "event_id": ["8_0"], "frame_start": [5], "frame": [25], "player_id": [11],
                       "period": [1]})
    c = WRel.candidate_frames(ta, pm, 1.0, 1.0)
    f = c["frame"].tolist()
    assert 8 not in f and all(x not in f for x in range(15, 20)) and f[0] == 5 and f[-1] == 25
    assert set(c["t0"]) == {5} and set(c["t_release"]) == {25}


def test_one_touch_possession_with_release_before_its_start_has_only_the_release_frame():
    pm = pd.DataFrame({"match_id": [1], "event_id": ["8_1"], "frame_start": [7], "frame": [5], "player_id": [11],
                       "period": [1]})
    assert WRel.candidate_frames(tracking(), pm, 1.0, 1.0)["frame"].tolist() == [5]


def events() -> pd.DataFrame:
    return pd.DataFrame({
        "event_id": ["8_0", "8_1", "1_0", "8_2"], "event_type": ["player_possession"] * 2 + ["passing_option"]
        + ["player_possession"], "end_type": ["pass", "pass", None, "pass"], "one_touch": [False, True, False, False],
        "frame_end": [25, 40, 26, 60]})


def cands() -> pd.DataFrame:
    return pd.DataFrame({"match_id": 1, "event_id": ["8_0"] * 3 + ["8_1"], "frame": [5, 10, 25, 40],
                         "t0": [5, 5, 5, 40], "t_release": [25, 25, 25, 40], "passer_id": 11, "period": 1})


def test_release_events_copy_the_event_per_frame_and_drop_unselected_passes():
    e = WRel.release_events(events(), cands())
    sep = P.WHEN_CLONE_SEP.value
    passes = e[e["end_type"] == "pass"]
    assert passes["event_id"].tolist() == [f"8_0{sep}5", f"8_0{sep}10", f"8_0{sep}25", f"8_1{sep}40"]
    assert passes[COL].tolist() == [5, 10, 25, 40]
    assert (e["event_type"] == "passing_option").sum() == 1 and "8_2" not in e["event_id"].tolist()
    assert passes["one_touch"].tolist() == [True, False, False, True]
    assert e.loc[e["event_type"] == "passing_option", COL].isna().all()


def test_release_copy_at_the_real_release_keeps_the_real_event_flags():
    ev = events()
    ev.loc[0, "one_touch"] = True
    e = WRel.release_events(ev, cands())
    assert e[e["event_id"].str.endswith("25")]["one_touch"].iloc[0]


def test_batches_never_split_a_possession_and_respect_the_size():
    c = pd.concat([cands(), cands().assign(event_id=["8_5"] * 3 + ["8_6"])])
    b = WRel.batches(c, 4)
    assert sum(len(x) for x in b) == len(c)
    for x in b:
        assert len(x) <= 4 or x["event_id"].nunique() == 1
    assert max(len(x) for x in b) <= 4 and all(not set(x["event_id"]) & set(y["event_id"]) for x in b for y in b if x is not y)


def test_orientation_draws_of_the_releases_of_one_possession_share_their_seed():
    sep = P.WHEN_CLONE_SEP.value
    assert T9.option_seed(1, 2, f"8_380{sep}12", 3) == T9.option_seed(1, 2, f"8_380{sep}40", 3) \
        == T9.option_seed(1, 2, "8_380", 3)
    assert T9.option_seed(1, 2, "8_381", 3) != T9.option_seed(1, 2, "8_380", 3)
