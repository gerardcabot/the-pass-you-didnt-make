import json
import os
import pickle
from dataclasses import replace
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
import pytest

from analytics_cup import evaluate as E
from analytics_cup import params as P
from analytics_cup import review as R
from test_animate import EVENT, TYPICAL, write_match
from test_evaluate import RUN_ENV, Tree, build_tree

OPENDATA_ENV = "AC_TEST_OPENDATA"
K_DECEL = 0.07
START = 38 * 600


def clock_of(frame: int) -> str:
    s = START / 10 + frame / 10
    return f"00:{int(s // 60):02d}:{s % 60:05.2f}"


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    t = build_tree(tmp_path)
    write_match(t)
    cache = t.outputs / "cache"
    (cache / f"{P.API_POOLED_WEIGHTS_FILE.value}.json").write_text(json.dumps(TYPICAL))
    one = t.opendata / "matches" / "1"
    two = t.opendata / "matches" / "2"
    two.mkdir()
    lines = [json.loads(x) for x in (one / "1_tracking_extrapolated.jsonl").read_text().splitlines()]
    for r in lines:
        r["timestamp"] = clock_of(r["frame"])
    for folder, mid in ((one, 1), (two, 2)):
        (folder / f"{mid}_tracking_extrapolated.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n")
    match = json.loads((one / "1_match.json").read_text())
    match["date_time"] = "2025-04-27T07:00:00Z"
    for folder, mid in ((one, 1), (two, 2)):
        (folder / f"{mid}_match.json").write_text(json.dumps(match))
    dest = pd.read_parquet(cache / f"{P.API_DEST_FILE.value}.parquet")
    dest["dest_T_v2"] = 1.5
    dest["traj"] = np.where((dest["match_id"] == 1) & (dest["event_id"] == EVENT), "lofted", "ground")
    dest.to_parquet(cache / f"{P.API_DEST_FILE.value}.parquet")
    rng = np.random.default_rng(1)
    arr = dest[E.OKEYS].assign(tau_receiver_full=rng.uniform(0.5, 2.0, len(dest)),
                               tau_best_def_full=rng.uniform(0.5, 4.0, len(dest)))
    arr.to_parquet(cache / f"{P.REVIEW_ARRIVAL_FILE.value}.parquet")
    pd.DataFrame(dict(match_id=[1, 1, 2], event_id=["8_1", EVENT, "8_1"], frame_start=[100, 130, 100])).to_parquet(
        cache / "step1c_passes.parquet")
    ctx = cache / P.API_BUNDLE_DIR.value
    ctx.mkdir()
    with open(ctx / P.API_BUNDLE_CTX_FILE.value, "wb") as fh:
        pickle.dump({"ballp": {"k_decel": K_DECEL}}, fh)
    return t


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(P, "REVIEW_STYLE", replace(P.REVIEW_STYLE, value={**P.REVIEW_STYLE.value, "width_px": 880,
                                                                          "height_px": 496, "dpi": 50}))
    monkeypatch.setattr(P, "REVIEW_MIN_SECONDS_BEFORE", replace(P.REVIEW_MIN_SECONDS_BEFORE, value=1.0))
    monkeypatch.setattr(P, "REVIEW_HOLD_S", replace(P.REVIEW_HOLD_S, value=1.0))


def test_ball_fraction_runs_from_zero_to_one_and_ground_balls_decelerate():
    t = np.linspace(-0.5, 3.0, 36)
    for lofted in (True, False):
        u = R.ball_fraction(t, 2.0, lofted, K_DECEL)
        assert u[0] == 0.0 and u[-1] == 1.0 and (np.diff(u) >= 0).all()
    assert R.ball_fraction(1.0, 2.0, True, K_DECEL) == pytest.approx(0.5)
    assert R.ball_fraction(1.0, 2.0, False, K_DECEL) > 0.5
    assert R.ball_fraction(1.0, 2.0, False, 0.0) == pytest.approx(0.5)


def test_turn_offset_wraps_around_pi():
    got = R.turn_offset_deg(np.radians([170.0, 0.0, -90.0]), np.radians([-170.0, 180.0, 90.0]))
    np.testing.assert_allclose(got, [20.0, 180.0, 180.0], atol=1e-9)


def test_match_clock_continues_in_the_second_half():
    assert R.match_clock("00:38:16.80") == "38:16"
    assert R.match_clock("00:45:00.10") == "45:00"
    assert R.match_clock("01:05:03.20") == "65:03"
    assert R.match_clock(None) == "?"


def test_frame_clocks_reads_period_and_clock_of_the_asked_frames(tree):
    path = tree.opendata / "matches" / "1" / "1_tracking_extrapolated.jsonl"
    got = R.frame_clocks(path, 138, 141)
    assert sorted(got) == [138, 139, 140, 141]
    assert got[140] == (1, R.match_clock(clock_of(140)))


def test_each_by_model_keeps_the_passes_of_its_model():
    pool = pd.DataFrame(dict(match_id=[1925299, 1, 1, 1], pass_id=list("abcd"), turn_delay_s=[0.1, 0.5, 0.9, 1.3],
                             arrival_margin=[3.0, 2.0, 1.0, -1.0], traj=["ground", "lofted", "ground", "ground"],
                             receiver_id=[1, 2, 3, 4], normal_receiver_id=[1, 9, 3, 9]))
    kept = {m: R._filter_pool(pool, m)["pass_id"].tolist() for m in P.REVIEW_MODELS.value}
    assert kept == {"all": list("abcd"), "orient_pose": ["a"], "flight_lofted": ["b"], "flight_ground": ["a", "c", "d"],
                    "turn_long": ["c", "d"], "arrival_contested": ["c", "d"], "normal_differs": ["b", "d"]}


def test_sample_is_seeded_complete_and_not_hand_picked(tree, tmp_path):
    kw = dict(outputs=tree.outputs, opendata=tree.opendata)
    out = tmp_path / "cases" / "s.csv"
    a = R.sample_review_cases(2, 5, path=out, **kw)
    b = R.sample_review_cases(2, 5, **kw)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == list(P.REVIEW_SAMPLE_COLUMNS.value)
    assert list(pd.read_csv(out).columns) == list(a.columns)
    assert len(a) == 2
    row = R.sample_review_cases(3, 0, **kw).set_index(["match_id", "pass_id"]).loc[(1, EVENT)]
    assert (row["period"], row["clock"], row["frame"], row["minute"]) == (1, R.match_clock(clock_of(140)), 140, 38)
    assert (row["home_team"], row["away_team"], row["team"]) == ("Home FC", "Away FC", "Home FC")
    assert row["passer_number"] == 1 and row["by_model"] == "all"
    picks = {tuple(map(tuple, R.sample_review_cases(2, s, **kw)[["match_id", "pass_id"]].to_numpy())) for s in range(12)}
    assert len(picks) > 1


def test_sample_by_model_and_its_errors(tree):
    kw = dict(outputs=tree.outputs, opendata=tree.opendata)
    got = R.sample_review_cases(1, 3, by_model="flight_lofted", **kw)
    assert got[["match_id", "pass_id"]].values.tolist() == [[1, EVENT]]
    with pytest.raises(ValueError, match="by_model"):
        R.sample_review_cases(1, 0, by_model="nonsense", **kw)
    with pytest.raises(ValueError, match="fewer than n"):
        R.sample_review_cases(1, 0, by_model="orient_pose", **kw)
    with pytest.raises(ValueError, match="fewer than n"):
        R.sample_review_cases(4, 0, **kw)
    with pytest.raises(ValueError, match="n must be"):
        R.sample_review_cases(0, 0, **kw)


def test_pose_facing_aligns_on_the_frames_and_is_nan_where_missing(tmp_path):
    folder = tmp_path / "cache" / P.REVIEW_POSE_DIR.value
    folder.mkdir(parents=True)
    pd.DataFrame(dict(frame=[10, 11, 13, 10], player_id=[7, 7, 7, 8], torso_n=[0.1, 0.2, 0.4, 9.0])).to_parquet(
        folder / P.REVIEW_POSE_FILE.value.format(match_id=3))
    got = R._pose_facing(tmp_path / "cache", 3, 7, np.arange(10, 15))
    np.testing.assert_allclose(got, [0.1, 0.2, np.nan, 0.4, np.nan])
    assert R._pose_facing(tmp_path / "cache", 4, 7, np.arange(10, 15)) is None


def test_review_pass_writes_one_video_frame_per_tracking_frame_plus_the_hold(tree, tmp_path, small):
    out = R.review_pass(1, EVENT, tmp_path / "clips" / "r.mp4", window_s=0.5, outputs=tree.outputs,
                        opendata=tree.opendata)
    assert out == tmp_path / "clips" / "r.mp4" and out.is_file()
    tracking = 10 + 5 + 1
    n, _ = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert n == tracking + round(P.REVIEW_HOLD_S.value * P.REVIEW_VIDEO_FPS.value)


def test_review_pass_rejects_bad_arguments(tree, tmp_path):
    kw = dict(outputs=tree.outputs, opendata=tree.opendata)
    with pytest.raises(ValueError, match=".mp4"):
        R.review_pass(1, EVENT, tmp_path / "r.gif", **kw)
    with pytest.raises(ValueError, match="window_s"):
        R.review_pass(1, EVENT, tmp_path / "r.mp4", window_s=-1.0, **kw)


def test_review_pass_needs_the_ball_physics_of_the_run(tree, tmp_path, small):
    (tree.outputs / "cache" / P.API_BUNDLE_DIR.value / P.API_BUNDLE_CTX_FILE.value).unlink()
    with pytest.raises(FileNotFoundError, match="ball physics"):
        R.review_pass(1, EVENT, tmp_path / "r.mp4", window_s=0.2, outputs=tree.outputs, opendata=tree.opendata)


def test_marks_join_the_priorities_that_pick_the_same_option():
    def table(best: int) -> pd.DataFrame:
        return pd.DataFrame(dict(receiver_id=[2, 3], is_best_priority=[best == 2, best == 3]))
    marks = R._marks({"typical": table(3), "progress": table(3), "free_receiver": table(2)}, 3)
    assert marks == {3: "C+N+K", 2: "F"}


REAL = pytest.mark.skipif(not (os.environ.get(RUN_ENV) and os.environ.get(OPENDATA_ENV)),
                          reason=f"{RUN_ENV} (output folder of a full run) and {OPENDATA_ENV} (open data) not set")


@REAL
def test_real_run_per_frame_facing_equals_the_cached_facing_at_the_contact_frame():
    out, od = Path(os.environ[RUN_ENV]), Path(os.environ[OPENDATA_ENV])
    cached = pd.read_parquet(out / "cache" / "orient_passer_contact.parquet",
                             columns=["match_id", "event_id", "passer_id", "frame", "face_n"])
    row = cached[(cached["match_id"] == 2013725) & (cached["event_id"].astype(str) == "8_380")].iloc[0]
    frames = np.arange(int(row["frame"]) - 2, int(row["frame"]) + 1)
    got = R._predicted_facing(out / "cache", od, 2013725, int(row["passer_id"]), frames)
    np.testing.assert_allclose(got[-1], row["face_n"], atol=1e-5)


@REAL
def test_real_run_sample_is_reproducible_and_clocks_match_the_minute():
    out, od = Path(os.environ[RUN_ENV]), Path(os.environ[OPENDATA_ENV])
    a = R.sample_review_cases(6, 11, by_model="orient_pose", outputs=out, opendata=od)
    pd.testing.assert_frame_equal(a, R.sample_review_cases(6, 11, by_model="orient_pose", outputs=out, opendata=od))
    assert a["match_id"].isin(P.ORIENT_POSE_MATCHES.value).all()
    assert a["clock"].str.fullmatch(r"\d{2,3}:\d{2}").all() and a["period"].isin([1, 2]).all()
