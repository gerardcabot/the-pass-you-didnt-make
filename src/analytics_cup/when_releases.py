"""WHEN pretest, hypothetical releases (GATE.md sections 1 and 3): the candidate frames of every possession that ends in
a pass, and the events file that lets API Mode 2 (newmatch.build_components) score each of them.

A possession is a player_possession event ending in a pass; t0 = its first frame (frame_start), tR = the contact frame of
the real pass (the run's step1c rule). Its candidate frames W_i are the frames of [t0, tR] where the passer is detected
and the passer-ball distance and the ball height are below their learned quantiles q_ctrl at real contact frames; tR is
always in W_i. A hypothetical release is a copy of the possession's event whose contact frame (events column
params.WHEN_CONTACT_COLUMN, read by step1c under params.WHEN_CONTACT_RULE) is the candidate frame; its event_id is
<event_id><params.WHEN_CLONE_SEP><frame>. A copy at tR keeps every column of the real event, so Mode 2 reproduces the
run's option table for it. A copy at another frame is a one-touch release (flag one_touch) iff the frame is t0.
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import params as P
from .tracking import TrackingArrays

CANDIDATE_COLUMNS = ["match_id", "event_id", "frame", "t0", "t_release", "passer_id", "period"]


def controlled_limits(passes: pd.DataFrame, match_id: int, q: float | None = None) -> tuple[float, float]:
    """(passer-ball distance, ball height) quantile q (default params.WHEN_Q_CTRL) at the contact frames of every match of
    `passes` (the run's step1c_passes) except match_id: the value applied to a match is fitted on the others."""
    q = P.WHEN_Q_CTRL.value if q is None else q
    other = passes[passes["match_id"] != match_id]
    return float(other["ball_passer_dist"].quantile(q)), float(other["ball_z"].quantile(q))


def candidate_frames(ta: TrackingArrays, passes_m: pd.DataFrame, dist_max: float, z_max: float) -> pd.DataFrame:
    """One row per (possession, candidate frame): CANDIDATE_COLUMNS. passes_m = rows of the run's step1c_passes of
    this match (event_id, frame_start, frame, player_id, period)."""
    col = {int(p): i for i, p in enumerate(ta.player_ids)}
    rows = []
    for r in passes_m.itertuples(index=False):
        t0, tr, j = int(r.frame_start), int(r.frame), col[int(r.player_id)]
        frames = np.arange(t0, tr + 1) if tr > t0 else np.array([tr])
        xy = ta.xy[frames, j]
        dist = np.hypot(ta.ball[frames, 0] - xy[:, 0], ta.ball[frames, 1] - xy[:, 1])
        ok = (ta.detected[frames, j] & (dist <= dist_max) & (ta.ball[frames, 2] <= z_max)
              & (ta.period[frames] == ta.period[tr]))
        ok |= frames == tr
        for f in frames[ok]:
            rows.append((int(r.match_id), str(r.event_id), int(f), t0, tr, int(r.player_id), int(r.period)))
    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)


def clone_id(event_id: str, frame: int) -> str:
    return f"{event_id}{P.WHEN_CLONE_SEP.value}{int(frame)}"


def release_events(events: pd.DataFrame, cands: pd.DataFrame) -> pd.DataFrame:
    """The events file of a batch: every event except the pass-ending player_possession events, plus one copy of the
    possession's event per candidate frame in cands (module docstring). The pass-ending events outside the batch are
    dropped, so only the batch is scored."""
    is_pass = (events["event_type"] == "player_possession") & (events["end_type"] == "pass")
    base = events[is_pass].set_index("event_id")
    rows = base.loc[cands["event_id"].to_numpy()].reset_index()
    frame = cands["frame"].to_numpy(int)
    at_release = frame == cands["t_release"].to_numpy(int)
    rows[P.WHEN_CONTACT_COLUMN.value] = frame
    rows["event_id"] = [clone_id(e, f) for e, f in zip(cands["event_id"], frame)]
    one_touch = np.where(at_release, rows["one_touch"].to_numpy(bool), frame == cands["t0"].to_numpy(int))
    rows["one_touch"] = one_touch
    keep = events[~is_pass].copy()
    keep[P.WHEN_CONTACT_COLUMN.value] = np.nan
    return pd.concat([keep, rows[keep.columns]], ignore_index=True)


def write_release_match(src_dir: str | Path, dst_dir: str | Path, events: pd.DataFrame, match_id: int) -> Path:
    """Match folder for Mode 2: the events file `events`, the match json and the tracking linked (copied where symlinks
    are not allowed) from src_dir."""
    src, dst = Path(src_dir), Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    events.to_csv(dst / f"{match_id}_dynamic_events.csv", index=False)
    for name in (f"{match_id}_match.json", f"{match_id}_tracking_extrapolated.jsonl"):
        link = dst / name
        if link.is_symlink() or link.exists():
            link.unlink()
        try:
            link.symlink_to((src / name).resolve())
        except OSError:
            shutil.copy2(src / name, link)
    return dst


def batches(cands: pd.DataFrame, size: int) -> list[pd.DataFrame]:
    """Whole possessions grouped so that a batch holds at most `size` releases (one possession is never split; a
    possession longer than `size` is its own batch), in event order."""
    counts = cands.groupby("event_id", sort=False).size()
    out, cur, n = [], [], 0
    for e, c in counts.items():
        if cur and n + c > size:
            out.append(cands[cands["event_id"].isin(cur)])
            cur, n = [], 0
        cur.append(e)
        n += c
    if cur:
        out.append(cands[cands["event_id"].isin(cur)])
    return out
