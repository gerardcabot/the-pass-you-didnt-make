"""Step 1: which tracking frame is the pass (the decision moment)?

For every player_possession that ends in a pass, measure the ball-passer distance in the tracking at
frame_end + k (k = -10..+10 frames), and the ball speed around frame_end. Also checks that the targeted
passing_option ends on the same frame, and who the tracking `possession` field names at frame_end.

Run:  <python> archive/step1_pass_frame.py
Writes outputs/step1_pass_frame_offsets.csv (distance quantiles per offset, per detection status) and
outputs/step1_pass_frame_summary.csv; caches per-pass rows in outputs/cache/step1_pass_frame_rows.parquet.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup.config import OUTPUT_DIR, TRACKING_FPS  # noqa: E402
from analytics_cup.loaders import load_events, load_tracking, match_ids  # noqa: E402
from analytics_cup.tracking import tracking_arrays  # noqa: E402
from analytics_cup import params as P  # noqa: E402

OFFSETS = P.STEP1_FRAME_OFFSETS.value


def per_match(mid: int) -> pd.DataFrame:
    ev = load_events(mid)
    ta = tracking_arrays(mid)
    frames, _ = load_tracking(mid)
    poss_pid = frames["possession_player_id"].to_numpy()
    pp = ev[(ev["event_type"] == "player_possession") & (ev["end_type"] == "pass")]
    po = ev[ev["event_type"] == "passing_option"].set_index("event_id")
    n_f = len(ta.frame)
    rows = []
    for r in pp.itertuples():
        j = ta.col(r.player_id)
        fe = int(r.frame_end)
        row = {"match_id": mid, "event_id": r.event_id, "frame_start": int(r.frame_start), "frame_end": fe,
               "pass_outcome": r.pass_outcome, "poss_pid_matches": poss_pid[fe] == r.player_id}
        tpo = r.targeted_passing_option_event_id
        row["targeted_po_frame_end"] = po.at[tpo, "frame_end"] if pd.notna(tpo) and tpo in po.index else np.nan
        for k in OFFSETS:
            f = fe + k
            if 0 <= f < n_f:
                d = np.hypot(*(ta.ball[f, :2] - ta.xy[f, j]))
                row[f"d{k}"] = d
                row[f"det{k}"] = bool(ta.ball_detected[f] and ta.detected[f, j])
            else:
                row[f"d{k}"], row[f"det{k}"] = np.nan, False
        # ball speed (m/s) between consecutive frames, at frame_end-1 -> frame_end and frame_end -> +1, +2->+3
        for a in (-2, -1, 0, 1, 2):
            f = fe + a
            if 0 <= f < n_f - 1:
                row[f"ball_v{a}"] = np.hypot(*(ta.ball[f + 1, :2] - ta.ball[f, :2])) * TRACKING_FPS
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    with ProcessPoolExecutor(P.STEP1_N_WORKERS.value) as ex:
        df = pd.concat(ex.map(per_match, match_ids()), ignore_index=True)
    (OUTPUT_DIR / "cache").mkdir(exist_ok=True)
    df.to_parquet(OUTPUT_DIR / "cache" / "step1_pass_frame_rows.parquet")

    out = []
    for k in OFFSETS:
        for label, mask in [("both_detected", df[f"det{k}"]), ("all", df[f"d{k}"].notna())]:
            d = df.loc[mask, f"d{k}"].dropna()
            out.append({"offset": k, "subset": label, "n": len(d), "median": d.median(),
                        "p75": d.quantile(.75), "p90": d.quantile(.9),
                        **{f"share_le_{m}m": (d <= m).mean() for m in P.STEP1_FRAME_DIST_THRESHOLDS_M.value}})
    offs = pd.DataFrame(out)
    offs.to_csv(OUTPUT_DIR / "step1_pass_frame_offsets.csv", index=False)
    print(offs[offs.subset == "both_detected"].round(3).to_string(index=False))

    has_po = df["targeted_po_frame_end"].notna()
    summ = {
        "n_pass": len(df),
        "share_with_targeted_po": has_po.mean(),
        "targeted_po_end_equals_pp_end": (df.loc[has_po, "targeted_po_frame_end"] == df.loc[has_po, "frame_end"]).mean(),
        "tracking_possession_is_passer_at_frame_end": df["poss_pid_matches"].mean(),
    }
    for a in (-2, -1, 0, 1, 2):
        summ[f"ball_speed_median_{a}_to_{a + 1}"] = df[f"ball_v{a}"].median()
    s = pd.Series(summ)
    s.to_csv(OUTPUT_DIR / "step1_pass_frame_summary.csv", header=["value"])
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
