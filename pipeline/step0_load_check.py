"""Step 0 smoke test: every loader works on all 20 matches, and the plan's headline volumes (plan §4.1) reproduce.

Run:  <python> pipeline/step0_load_check.py
Writes outputs/step0_load_check.csv (one row per match) and prints the totals.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup.loaders import (load_events, load_match, load_phases,  # noqa: E402
                                   load_tracking, match_ids, players_table)

EPV_COLS = ["possession_epv_for_start", "possession_epv_total", "pass_epv_total"]


def n_true(s: pd.Series) -> int:
    """Count of True in a flag column that may be object dtype with missing values (missing = False)."""
    return int(s.eq(True).sum())


def check(mid: int) -> tuple[dict, pd.DataFrame]:
    m, ev, ph = load_match(mid), load_events(mid), load_phases(mid)
    frames, pl = load_tracking(mid)
    in_period = frames["period"].isin([1, 2])
    with_players = frames["n_players"] > 0
    pp = ev[ev["event_type"] == "player_possession"]
    passes = pp[pp["end_type"] == "pass"]
    row = {
        "match_id": mid,
        "n_squad": len(players_table(m)),
        "n_frames": len(frames),
        "frames_contiguous": bool((np.diff(frames["frame"].to_numpy()) == 1).all() and frames["frame"].iat[0] == 0),
        "n_frames_null_period": int(frames["period"].isna().sum()),
        "max_players_per_frame": int(frames["n_players"].max()),
        "players_per_nonempty_frame_is_22": bool((frames.loc[with_players & in_period, "n_players"] == 22).all()),
        "n_events": len(ev),
        "n_phases": len(ph),
        "event_frames_in_tracking": float(ev["frame_start"].isin(frames["frame"]).mean()),
        "n_possessions": len(pp),
        "n_pass": len(passes),
        "n_pass_successful": int((passes["pass_outcome"] == "successful").sum()),
        "n_pass_unsuccessful": int((passes["pass_outcome"] == "unsuccessful").sum()),
        "n_pass_offside": int((passes["pass_outcome"] == "offside").sum()),
        "n_passing_option": int((ev["event_type"] == "passing_option").sum()),
        "n_possession_fully_extrapolated": n_true(pp["fully_extrapolated"]),
        "n_player_rows": len(pl),
    }
    for c in EPV_COLS:
        row[f"n_pp_{c}_notnull"] = int(pp[c].notna().sum())
    return row, passes[["player_id"]].assign(match_id=mid)


def main():
    rows, passers = [], []
    for mid in match_ids():
        r, p = check(mid)
        rows.append(r)
        passers.append(p)
        print(mid, "ok", r["n_frames"], "frames", r["n_events"], "events", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "step0_load_check.csv", index=False)

    tot = df.select_dtypes("number").drop(columns="match_id").sum()
    n_pp = tot["n_possessions"]
    passes_per_player = pd.concat(passers).groupby("player_id").size()
    print("\nmatches:", len(df))
    print("all frames contiguous:", df["frames_contiguous"].all(),
          "| 22 players in every non-empty in-period frame:", df["players_per_nonempty_frame_is_22"].all(),
          "| min share of event frames in tracking:", df["event_frames_in_tracking"].min())
    for k in ["n_possessions", "n_pass", "n_pass_successful", "n_pass_unsuccessful", "n_pass_offside",
              "n_passing_option", "n_frames_null_period"]:
        print(f"{k}: {int(tot[k])}")
    for c in EPV_COLS:
        print(f"{c} not null in possessions: {100 * tot[f'n_pp_{c}_notnull'] / n_pp:.1f}%")
    print(f"possessions fully_extrapolated: {100 * tot['n_possession_fully_extrapolated'] / n_pp:.2f}%")
    print(f"passers: {len(passes_per_player)} | with >=50 passes: {(passes_per_player >= 50).sum()}")


if __name__ == "__main__":
    main()
