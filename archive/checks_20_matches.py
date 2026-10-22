"""Checks over all 20 matches: event orientation, xloss/xshot nulls, ball detection by game state.

Outputs (outputs/):
  check_event_orientation.csv   per match x event type: does the event x,y equal tracking x,y flipped by the
                                performer team's attack direction (match.json home_team_side)?
  check_xloss_xshot_nulls.csv   per match x event type: null share of xloss_* / xshot_* columns
  check_ball_by_state.csv       per match x state (in phase / out of phase) x has_players: ball detected /
                                filled-in (x not null but is_detected False) / missing
  check_ball_by_phase.csv       same, in-phase frames by the in-possession team's phase type
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup.loaders import (load_events, load_match, load_phases,  # noqa: E402
                                   load_tracking, match_ids)

XL = ["xloss_player_possession_start", "xloss_player_possession_end", "xloss_player_possession_max",
      "xshot_player_possession_start", "xshot_player_possession_end", "xshot_player_possession_max"]


def check(mid: int):
    m, ev, ph = load_match(mid), load_events(mid), load_phases(mid)
    frames, pl = load_tracking(mid)
    hid = m["home_team"]["id"]
    side = m["home_team_side"]

    def team_dir(team, period):
        s = side[period - 1]
        if team != hid:
            s = "left_to_right" if s == "right_to_left" else "right_to_left"
        return s

    # --- event orientation
    plx = pl.set_index(["frame", "player_id"])
    orient = []
    for et in ev.event_type.unique():
        e = ev[(ev.event_type == et) & ev.x_start.notna() & ev.player_id.notna()].copy()
        idx = pd.MultiIndex.from_arrays([e.frame_start.astype(int), e.player_id.astype(int)])
        ok = idx.isin(plx.index)
        e, idx = e[ok], idx[ok]
        tx = plx["x"].reindex(idx).to_numpy()
        e["tx"] = tx
        e = e[(np.abs(e.tx) > 10) & (np.minimum(np.abs(e.x_start - e.tx), np.abs(e.x_start + e.tx)) < 3)]
        flipped = np.abs(e.x_start + e.tx) < np.abs(e.x_start - e.tx)
        perf_dir = np.array([team_dir(t, int(p)) for t, p in zip(e.team_id, e.period)])
        orient.append(dict(match_id=mid, event_type=et, n=len(e),
                           flip_matches_performer_dir=float(((perf_dir == "right_to_left") == flipped).mean()) if len(e) else np.nan,
                           attacking_side_eq_performer_dir=float((e.attacking_side.to_numpy() == perf_dir).mean()) if len(e) else np.nan))

    # --- xloss / xshot nulls
    nulls = []
    for et, g in ev.groupby("event_type"):
        row = dict(match_id=mid, event_type=et, n=len(g))
        for c in XL:
            row[c] = float(g[c].isna().mean()) if c in g else np.nan
        nulls.append(row)

    # --- ball by state
    f = frames[frames.period.isin([1, 2])].copy()
    iv = pd.IntervalIndex.from_arrays(ph.frame_start, ph.frame_end, closed="left")
    pos = iv.get_indexer(f.frame.to_numpy())  # -1 outside any phase (assumes non-overlapping)
    f["in_phase"] = pos >= 0
    f["ip_phase"] = np.where(pos >= 0, ph.team_in_possession_phase_type.to_numpy()[np.clip(pos, 0, None)], "none")
    f["has_players"] = f.n_players > 0
    f["ball_detected_f"] = f.ball_detected.fillna(False).astype(bool)
    f["ball_xy"] = f.ball_x.notna()
    f["ball_state"] = np.where(f.ball_detected_f, "detected",
                               np.where(f.ball_xy, "filled_in_not_detected", "missing"))
    by_state = (f.groupby(["in_phase", "has_players", "ball_state"]).size().rename("frames").reset_index())
    by_state.insert(0, "match_id", mid)
    by_phase = (f[f.in_phase].groupby(["ip_phase", "ball_state"]).size().rename("frames").reset_index())
    by_phase.insert(0, "match_id", mid)
    return pd.DataFrame(orient), pd.DataFrame(nulls), by_state, by_phase


if __name__ == "__main__":
    ids = match_ids()
    with ProcessPoolExecutor(max_workers=5) as ex:
        res = list(ex.map(check, ids))
    names = ["check_event_orientation", "check_xloss_xshot_nulls", "check_ball_by_state", "check_ball_by_phase"]
    for i, n in enumerate(names):
        df = pd.concat([r[i] for r in res], ignore_index=True)
        df.to_csv(OUTPUT_DIR / f"{n}.csv", index=False)
        print("wrote", n, df.shape)
