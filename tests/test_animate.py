import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
import pytest

from analytics_cup import animate as A
from analytics_cup import evaluate as E
from analytics_cup import params as P
from analytics_cup.newmatch import MODE2_COLUMNS, Bundle, apply_priorities
from test_evaluate import MATES, OPPONENTS, Tree, build_tree

EVENT, DECISION, N_FRAMES, SIGN = "8_3", 140, 200, -1.0
PRIORITIES = ("ev", {"ev": 1.0, "progression": 3.0}, {"ev": 1.0, "receiver_pressure": -4.0})
TYPICAL = {"weights": {"ev": 1.0, "receiver_pressure": -0.3, "progression": 0.4},
           "scales": {"ev": 0.02, "receiver_pressure": 0.8, "progression": 9.0}}


def write_match(tree: Tree) -> Path:
    folder = tree.opendata / "matches" / "1"
    match = json.loads((folder / "1_match.json").read_text())
    match.update(home_team=dict(id=10, short_name="Home FC"), away_team=dict(id=20, short_name="Away FC"),
                 home_team_side=["right_to_left", "left_to_right"])
    (folder / "1_match.json").write_text(json.dumps(match))
    pl = pd.read_parquet(tree.outputs / "cache" / f"{P.API_PLAYERS_FILE.value}.parquet")
    pl = pl[(pl["match_id"] == 1) & (pl["event_id"] == EVENT)].set_index("player_id")
    with open(folder / "1_tracking_extrapolated.jsonl", "w") as fh:
        for f in range(N_FRAMES):
            drift = 0.02 * (f - DECISION)
            players = [dict(player_id=int(p), x=SIGN * (pl.at[p, "x"] + drift), y=SIGN * pl.at[p, "y"],
                            is_detected=bool(p != 22)) for p in (1,) + MATES + OPPONENTS]
            ball = dict(x=SIGN * (1.0 + 0.1 * max(f - DECISION, 0)), y=SIGN * 1.0, z=0.0, is_detected=True)
            fh.write(json.dumps(dict(frame=f, period=1, timestamp=None, ball_data=ball, possession={},
                                     player_data=players)) + "\n")
    return folder


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    t = build_tree(tmp_path)
    write_match(t)
    (t.outputs / "cache" / f"{P.API_LEARNED_PRESETS.value['typical']}.json").write_text(json.dumps(TYPICAL))
    return t


def expected_frames(fps: float, before: float, after: float, n_priorities: int, coach: bool) -> int:
    n = round(before * fps) + round(P.ANIM_PAUSE_S.value * fps) + round(after * fps) + round(P.ANIM_HOLD_S.value * fps)
    if coach:
        n += round(P.ANIM_OPTIONS_S.value * fps) + n_priorities * round(P.ANIM_PRIORITY_S.value * fps)
    return n


def test_animate_pass_writes_an_mp4_with_the_frames_of_the_params(tree, tmp_path):
    out = A.animate_pass(1, EVENT, priorities=PRIORITIES, seconds_before=1.0, seconds_after=1.5, fps=2,
                         outputs=tree.outputs, opendata=tree.opendata, path=tmp_path / "clip" / "pass.mp4", gif=True)
    assert out == tmp_path / "clip" / "pass.mp4" and out.is_file() and out.with_suffix(".gif").is_file()
    n, _ = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert n == expected_frames(2, 1.0, 1.5, len(PRIORITIES), True)
    plan = A.animation_plan(1, EVENT, priorities=PRIORITIES, seconds_before=1.0, seconds_after=1.5, fps=2,
                            outputs=tree.outputs, opendata=tree.opendata)
    assert len(plan) == n and list(plan.columns) == A.PLAN_COLUMNS


def test_the_real_play_alone_has_no_coach_view(tree, tmp_path):
    out = A.animate_pass(1, EVENT, coach=False, seconds_before=1.0, seconds_after=1.0, fps=3, outputs=tree.outputs,
                         opendata=tree.opendata, path=tmp_path / "play.mp4")
    n, _ = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert n == expected_frames(3, 1.0, 1.0, 0, False)
    plan = A.animation_plan(1, EVENT, coach=False, seconds_before=1.0, seconds_after=1.0, fps=3, outputs=tree.outputs,
                            opendata=tree.opendata)
    assert set(plan["part"]) == {"play"} and plan["star_x"].isna().all()
    default = A.animation_plan(1, EVENT, outputs=tree.outputs, opendata=tree.opendata)
    labels = [A._label(p)[0] for p in A.DEFAULT_PRIORITIES]
    assert default["priority"].dropna().unique().tolist() == labels


def test_default_durations_and_fps_are_the_params(tree):
    plan = A.animation_plan(1, EVENT, priorities=["ev"], outputs=tree.outputs, opendata=tree.opendata)
    fps = P.ANIM_FPS.value
    assert len(plan) == expected_frames(fps, P.ANIM_SECONDS_BEFORE.value, P.ANIM_SECONDS_AFTER.value, 1, True)
    sizes = plan.groupby("stage", sort=False).size()
    assert list(sizes.index) == ["before", "decision", "options", "priority", "after", "hold"]
    assert sizes["priority"] == A.segment_frames(P.ANIM_PRIORITY_S.value, fps)
    assert np.allclose(plan["time_s"], np.arange(len(plan)) / fps)


def test_tracking_frames_run_from_before_to_after_the_decision(tree):
    plan = A.animation_plan(1, EVENT, priorities=["ev"], seconds_before=2.0, seconds_after=1.0, fps=5,
                            outputs=tree.outputs, opendata=tree.opendata)
    tr = P.TRACKING_FPS.value
    before = plan[plan["stage"] == "before"]["tracking_frame"].to_numpy()
    after = plan[plan["stage"] == "after"]["tracking_frame"].to_numpy()
    np.testing.assert_allclose(before, DECISION - 2.0 * tr + np.arange(10) * tr / 5)
    np.testing.assert_allclose(after, DECISION + (np.arange(5) + 1) * tr / 5)
    assert (plan.loc[plan["stage"].isin(["decision", "options", "priority"]), "tracking_frame"] == DECISION).all()
    assert (plan.loc[plan["stage"] == "hold", "tracking_frame"] == after[-1]).all()


def test_the_lead_in_stops_at_the_start_of_the_tracking(tree):
    plan = A.animation_plan(1, EVENT, priorities=["ev"], seconds_before=30.0, seconds_after=0.0, fps=1,
                            outputs=tree.outputs, opendata=tree.opendata)
    assert len(plan[plan["stage"] == "before"]) == 30 and plan["tracking_frame"].min() == 0.0


def test_the_star_settles_on_the_best_option_of_each_priority(tree):
    plan = A.animation_plan(1, EVENT, priorities=PRIORITIES, outputs=tree.outputs, opendata=tree.opendata)
    seg = plan[plan["stage"] == "priority"]
    n = A.segment_frames(P.ANIM_PRIORITY_S.value, P.ANIM_FPS.value)
    assert len(seg) == n * len(PRIORITIES)
    for k, pr in enumerate(PRIORITIES):
        t = E.evaluate_pass(1, EVENT, priorities=pr, outputs=tree.outputs, opendata=tree.opendata)
        best = t[t["is_best_priority"]].iloc[0]
        end = seg.iloc[(k + 1) * n - 1]
        assert end["star_settled"] and end["star_receiver_id"] == best["receiver_id"]
        assert (end["star_x"], end["star_y"]) == (best["dest_x"], best["dest_y"])
        assert end["ev_cost"] == best["ev_cost"]
        assert end["caption"].endswith(f"→ pass to #{int(best['receiver_number'])}, EV cost {best['ev_cost']:.3f}")
        assert end["caption"].startswith(f"priority: {A._label(pr)[0]} ")
        assert (seg.iloc[k * n:(k + 1) * n]["priority"] == A._label(pr)[0]).all()


def test_the_star_moves_between_consecutive_bests_without_leaving_the_segment(tree):
    plan = A.animation_plan(1, EVENT, priorities=PRIORITIES, outputs=tree.outputs, opendata=tree.opendata)
    seg = plan[plan["stage"] == "priority"]
    n = A.segment_frames(P.ANIM_PRIORITY_S.value, P.ANIM_FPS.value)
    move = A.segment_frames(P.ANIM_STAR_MOVE_S.value, P.ANIM_FPS.value)
    assert seg.iloc[0]["star_settled"]
    for k in range(1, len(PRIORITIES)):
        a, b = seg.iloc[k * n - 1], seg.iloc[(k + 1) * n - 1]
        part = seg.iloc[k * n:k * n + move]
        lo_x, hi_x = sorted((a["star_x"], b["star_x"]))
        assert part["star_x"].between(lo_x - 1e-12, hi_x + 1e-12).all()
        assert seg.iloc[k * n + move - 1]["star_settled"]
        assert (seg.iloc[k * n + move:(k + 1) * n][["star_x", "star_y"]] == [b["star_x"], b["star_y"]]).all().all()


def test_a_mode2_table_gives_the_stars_of_apply_priorities(tree, tmp_path):
    root = tmp_path / "bundle"
    (root / "cache").mkdir(parents=True)
    rel = f"cache/{P.API_LEARNED_PRESETS.value['typical']}.json"
    (root / rel).write_text(json.dumps(TYPICAL))
    bundle = Bundle(root, {"files": {rel: ""}, "folds": {}})
    t = E.evaluate_pass(1, EVENT, outputs=tree.outputs, opendata=tree.opendata)
    table = t.assign(**{c: 0.0 for c in MODE2_COLUMNS})
    names = ("ev", "typical", "free_receiver")
    plan = A.animation_plan(1, EVENT, priorities=names, table=table, bundle=bundle,
                            match_dir=tree.opendata / "matches" / "1")
    seg = plan[plan["stage"] == "priority"]
    n = A.segment_frames(P.ANIM_PRIORITY_S.value, P.ANIM_FPS.value)
    for k, pr in enumerate(names):
        b = apply_priorities(table, bundle, pr)
        best = b[b["is_best_priority"]].iloc[0]
        end = seg.iloc[(k + 1) * n - 1]
        assert end["star_receiver_id"] == best["receiver_id"] and end["ev_cost"] == best["ev_cost"]
        assert (end["star_x"], end["star_y"]) == (best["dest_x"], best["dest_y"])
    mode1 = A.animation_plan(1, EVENT, priorities=["ev"], outputs=tree.outputs, opendata=tree.opendata)
    mode2 = A.animation_plan(1, EVENT, priorities=["ev"], table=table, bundle=bundle,
                             match_dir=tree.opendata / "matches" / "1")
    pd.testing.assert_frame_equal(mode1, mode2)


def test_apply_priorities_keeps_the_mode2_columns(tree, tmp_path):
    root = tmp_path / "bundle"
    (root / "cache").mkdir(parents=True)
    rel = f"cache/{P.API_LEARNED_PRESETS.value['typical']}.json"
    (root / rel).write_text(json.dumps(TYPICAL))
    t = E.evaluate_pass(1, EVENT, outputs=tree.outputs, opendata=tree.opendata)
    table = t.assign(ev_fold_sd=0.1, d_pass_fold_sd=0.2, n_folds=3)
    out = apply_priorities(table, Bundle(root, {"files": {rel: ""}, "folds": {}}), "typical")
    assert list(out.columns) == list(t.columns) + MODE2_COLUMNS
    assert (out["n_folds"] == 3).all() and out["is_best_priority"].sum() == 1


def test_a_table_from_another_pass_is_refused(tree, tmp_path):
    folder = tree.opendata / "matches" / "1"
    lines = (folder / "1_tracking_extrapolated.jsonl").read_text().splitlines()
    moved = []
    for ln in lines:
        r = json.loads(ln)
        for p in r["player_data"]:
            p["x"] += 5.0
        moved.append(json.dumps(r))
    (folder / "1_tracking_extrapolated.jsonl").write_text("\n".join(moved) + "\n")
    with pytest.raises(RuntimeError, match="does not match the table"):
        A.animation_plan(1, EVENT, priorities=["ev"], outputs=tree.outputs, opendata=tree.opendata)


def test_a_teammate_without_position_does_not_hide_a_mirrored_table(tree, tmp_path):
    root = tmp_path / "bundle"
    (root / "cache").mkdir(parents=True)
    t = E.evaluate_pass(1, EVENT, outputs=tree.outputs, opendata=tree.opendata)
    table = t.assign(ev_fold_sd=0.0, d_pass_fold_sd=0.0, n_folds=1)
    plan = A.animation_plan(1, EVENT, priorities=["ev"], table=table.assign(x=[np.nan, *table["x"].iloc[1:]]),
                            bundle=Bundle(root, {"files": {}, "folds": {}}), match_dir=tree.opendata / "matches" / "1")
    assert len(plan)
    mirrored = table.assign(x=-table["x"] + 50.0)
    mirrored.loc[0, "x"] = np.nan
    with pytest.raises(RuntimeError, match="does not match the table"):
        A.animation_plan(1, EVENT, priorities=["ev"], table=mirrored, bundle=Bundle(root, {"files": {}, "folds": {}}),
                         match_dir=tree.opendata / "matches" / "1")


def test_the_video_path_must_be_an_mp4(tree, tmp_path):
    with pytest.raises(ValueError, match=r"\.mp4"):
        A.animate_pass(1, EVENT, priorities=["ev"], outputs=tree.outputs, opendata=tree.opendata,
                       path=tmp_path / "pass.gif", gif=True)


def test_bad_requests_raise(tree):
    with pytest.raises(ValueError, match="at least one priority"):
        A.animation_plan(1, EVENT, priorities=[], outputs=tree.outputs, opendata=tree.opendata)
    with pytest.raises(ValueError, match="Mode 2 table"):
        A.animation_plan(1, EVENT, outputs=tree.outputs, opendata=tree.opendata, match_dir=tree.opendata)
    with pytest.raises(ValueError, match="bundle"):
        A.animation_plan(1, EVENT, table=pd.DataFrame(), match_dir=tree.opendata)
    with pytest.raises(ValueError, match="seconds"):
        A.animation_plan(1, EVENT, seconds_before=-1.0, outputs=tree.outputs, opendata=tree.opendata)
    with pytest.raises(ValueError, match="fps"):
        A.animation_plan(1, EVENT, fps=0, outputs=tree.outputs, opendata=tree.opendata)
