import inspect
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text

from analytics_cup import coach as C
from analytics_cup import labelling as L
from analytics_cup import params as P
from test_animate import EVENT, write_match
from test_evaluate import MATES, Tree, build_tree

VALUE_WORDS = ("EV", "P ", "P=", "pi", "π", "value", "best", "normal", "chosen", "coach", "★", "◆", "%", "cost")
RELEASE, RECEPTION = 140, 130


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    t = build_tree(tmp_path)
    write_match(t)
    return t


def texts(fig) -> list[str]:
    return [a.get_text() for a in fig.findobj(Text) if a.get_text()]


def test_the_clip_runs_from_the_reception_to_the_release_and_never_after(tree: Tree) -> None:
    bp = L.blind_pass(1, EVENT, outputs=tree.outputs, opendata=tree.opendata)
    assert bp.release == RELEASE and bp.start == RECEPTION
    assert bp.track.first == RECEPTION and bp.track.first + len(bp.track.period) - 1 == RELEASE
    plan = L.label_plan(1, EVENT, fps=5, outputs=tree.outputs, opendata=tree.opendata)
    assert plan.columns.tolist() == L.PLAN_COLUMNS
    assert plan["tracking_frame"].max() == RELEASE and plan["tracking_frame"].min() == RECEPTION
    assert plan["tracking_frame"].is_monotonic_increasing
    freeze = plan[plan["stage"] == "freeze"]
    assert len(freeze) == round(P.API_LABEL_FREEZE_S.value * 5) and (freeze["tracking_frame"] == RELEASE).all()
    with pytest.raises(ValueError, match="after the release"):
        L.blind_figure(bp, RELEASE + 0.5)


def test_a_first_time_pass_still_shows_the_ball_arriving(tree: Tree, monkeypatch: pytest.MonkeyPatch) -> None:
    real = L._match_table

    def one_touch(cache, match_id):
        t = real(cache, match_id)
        return t.assign(frame_start=np.where(t["event_id"] == EVENT, RELEASE, t["frame_start"]))

    monkeypatch.setattr(L, "_match_table", one_touch)
    bp = L.blind_pass(1, EVENT, outputs=tree.outputs, opendata=tree.opendata)
    assert bp.start == RELEASE - round(P.API_LABEL_MIN_LEAD_S.value * P.TRACKING_FPS.value)


def test_the_frame_shows_no_value_marker_or_text(tree: Tree) -> None:
    bp = L.blind_pass(1, EVENT, outputs=tree.outputs, opendata=tree.opendata)
    fig = L.blind_figure(bp, float(RELEASE))
    assert len(fig.axes) == 1
    words = texts(fig)
    numbers = {str(n) for n in bp.candidates["receiver_number"]} | {str(L._numbers(bp.match)[bp.passer])}
    assert {w for w in words if w.isdigit()} == numbers
    prose = [w for w in words if not w.isdigit()]
    assert len(prose) == 2
    for w in prose:
        assert not any(v in w for v in VALUE_WORDS), w
    for c in fig.axes[0].collections:
        assert c.get_array() is None
        assert all(m is None or "*" not in str(m) for m in [getattr(c, "_marker", None)])
    for name in ("priorities", "table", "coach", "model"):
        assert name not in inspect.signature(L.label_view).parameters


def test_the_frame_does_not_depend_on_any_model_value(tree: Tree, monkeypatch: pytest.MonkeyPatch) -> None:
    before = L.blind_figure(L.blind_pass(1, EVENT, outputs=tree.outputs, opendata=tree.opendata), float(RELEASE))
    before.canvas.draw()
    real = L._match_table
    rng = np.random.default_rng(0)

    def scrambled(cache, match_id):
        t = real(cache, match_id)
        values = ["ev", "pi", "p_success", "v_success", "v_loss", "v_not_executed", "d_pass", "ev_typical"]
        return t.assign(**{c: rng.permutation(t[c].to_numpy()) for c in values},
                        chosen=np.roll(t["chosen"].to_numpy(), 1))

    monkeypatch.setattr(L, "_match_table", scrambled)
    after = L.blind_figure(L.blind_pass(1, EVENT, outputs=tree.outputs, opendata=tree.opendata), float(RELEASE))
    after.canvas.draw()
    np.testing.assert_array_equal(np.asarray(before.canvas.buffer_rgba()), np.asarray(after.canvas.buffer_rgba()))


def test_label_view_writes_the_clip_and_the_release_frame(tree: Tree, tmp_path: Path) -> None:
    out = L.label_view(1, EVENT, path=tmp_path / "v" / "clip.mp4", fps=4, outputs=tree.outputs,
                       opendata=tree.opendata)
    assert out.is_file() and out.with_suffix(".png").is_file()
    n, _ = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert n == len(L.label_plan(1, EVENT, fps=4, outputs=tree.outputs, opendata=tree.opendata))
    with pytest.raises(ValueError, match="mp4"):
        L.label_view(1, EVENT, path=tmp_path / "clip.gif", outputs=tree.outputs, opendata=tree.opendata)


def test_the_export_is_shuffled_and_its_labels_feed_fit_coach_model(tree: Tree, tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    keys = [(1, EVENT), (1, "8_1")]
    monkeypatch.setattr(L, "_attack_sign", lambda w, dec, t: 1.0)
    orders = {s: pd.read_csv(L.export_blind_labelling(keys, tmp_path / str(s), seed=s, mp4=False,
                                                      outputs=tree.outputs, opendata=tree.opendata),
                             dtype={"event_id": str})["event_id"].tolist() for s in range(8)}
    assert {tuple(o) for o in orders.values()} == {(EVENT, "8_1"), ("8_1", EVENT)}
    again = pd.read_csv(L.export_blind_labelling(keys, tmp_path / "again", seed=3, mp4=False, outputs=tree.outputs,
                                                 opendata=tree.opendata), dtype={"event_id": str})
    assert again["event_id"].tolist() == orders[3]
    folder = tmp_path / "3"
    lab = pd.read_csv(folder / "labels.csv", dtype={"event_id": str})
    assert lab.columns.tolist() == L.TEMPLATE_COLUMNS and lab["receiver_number"].isna().all()
    assert sorted(p.name for p in folder.glob("*.png")) == ["001.png", "002.png"]
    cand = pd.read_csv(folder / "candidates.csv", dtype={"event_id": str})
    assert cand.columns.tolist() == L.CANDIDATE_COLUMNS and set(cand["receiver_id"]) == set(MATES)
    number = int(cand.loc[cand["event_id"] == EVENT, "receiver_number"].iloc[0])
    lab.loc[lab["event_id"] == EVENT, "receiver_number"] = number
    lab.to_csv(folder / "labels.csv", index=False)
    labels = L.read_blind_labels(folder)
    assert labels.columns.tolist() == C.LABEL_COLUMNS and len(labels) == 1
    assert labels["receiver_id"].iloc[0] == cand.loc[(cand["event_id"] == EVENT)
                                                     & (cand["receiver_number"] == number), "receiver_id"].iloc[0]
    lab.loc[lab["event_id"] == EVENT, "receiver_number"] = 99
    lab.to_csv(folder / "labels.csv", index=False)
    with pytest.raises(ValueError, match="not a teammate"):
        L.read_blind_labels(folder)
    with pytest.raises(ValueError, match="no passes"):
        L.export_blind_labelling([], tmp_path / "none", outputs=tree.outputs, opendata=tree.opendata)
