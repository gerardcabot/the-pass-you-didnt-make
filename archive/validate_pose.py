"""Stream the body-pose zips (constant memory) and summarise coverage -> outputs/pose_summary.csv
and outputs/pose_by_period.csv.

Usage: python archive/validate_pose.py [match_id ...] [--max-frames N]
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import json
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup.config import OUTPUT_DIR, POSE_FPS, pose_path  # noqa: E402

POSE_MATCHES = (1925299, 1996435)


def summarise(args):
    mid, max_frames = args
    path = pose_path(mid)
    member = f"{mid}.jsonl"
    per = {}  # period -> counters
    joints_len = Counter()
    first = last = prev = None
    first_j = last_j = None
    gaps = 0
    n = 0
    mae_sum = mae_n = 0
    with zipfile.ZipFile(path) as zf, zf.open(member) as fh:
        for line in fh:
            r = json.loads(line)
            n += 1
            f = r["frame"]
            first = f if first is None else first
            last = f
            if prev is not None and f != prev + 1:
                gaps += 1
            prev = f
            p = r["period"]
            c = per.setdefault(p, Counter())
            c["frames"] += 1
            pdata = r["player_data"] or []
            c["frames_with_players"] += bool(pdata)
            c["player_frames"] += len(pdata)
            nj = 0
            for pl in pdata:
                det = bool(pl["is_detected"])
                c["detected_player_frames"] += det
                jt = pl["joints"]
                if jt:
                    nj += 1
                    c["player_frames_with_joints"] += 1
                    c["joints_total"] += len(jt)
                    c["joints_on_detected"] += det
                    joints_len[len(jt)] += 1
                    if mae_n < 200000:  # sample error estimates
                        for j in jt.values():
                            mae_sum += j["p90_mae_cm"]
                            mae_n += 1
            c["frames_with_joints"] += nj > 0
            c["max_players_with_joints"] = max(c["max_players_with_joints"], nj)
            if nj:
                first_j = f if first_j is None else first_j
                last_j = f
            if max_frames and n >= max_frames:
                break
    rows = []
    for p, c in sorted(per.items(), key=lambda kv: (kv[0] is None, kv[0])):
        rows.append({
            "match_id": mid, "period": p, "frames": c["frames"],
            "frames_with_players": c["frames_with_players"], "frames_with_any_joints": c["frames_with_joints"],
            "pct_frames_with_any_joints": round(100 * c["frames_with_joints"] / c["frames"], 2),
            "player_frames": c["player_frames"],
            "pct_player_frames_detected": round(100 * c["detected_player_frames"] / max(c["player_frames"], 1), 2),
            "pct_player_frames_with_joints": round(100 * c["player_frames_with_joints"] / max(c["player_frames"], 1), 2),
            "pct_joint_players_flagged_detected": round(100 * c["joints_on_detected"] / max(c["player_frames_with_joints"], 1), 2),
            "mean_joints_per_player_with_joints": round(c["joints_total"] / max(c["player_frames_with_joints"], 1), 2),
            "mean_joints_per_frame_all_frames": round(c["joints_total"] / c["frames"], 2),
            "mean_players_with_joints_per_frame_with_any": round(c["player_frames_with_joints"] / max(c["frames_with_joints"], 1), 2),
            "max_players_with_joints_in_frame": c["max_players_with_joints"],
        })
    tot = sum(per.values(), Counter())
    summary = {
        "match_id": mid, "frames_read": n, "truncated": bool(max_frames and n >= max_frames),
        "first_frame": first, "last_frame": last, "frame_gaps": gaps,
        "first_frame_tracking_equiv": first / 2.5, "last_frame_tracking_equiv": last / 2.5,
        "first_frame_with_joints": first_j, "last_frame_with_joints": last_j,
        "duration_min_span": round((last - first + 1) / POSE_FPS / 60, 2),
        "periods": ",".join(str(p) for p in sorted(k for k in per if k is not None)),
        "player_frames": tot["player_frames"],
        "pct_player_frames_with_joints": round(100 * tot["player_frames_with_joints"] / tot["player_frames"], 2),
        "pct_player_frames_detected": round(100 * tot["detected_player_frames"] / tot["player_frames"], 2),
        "pct_frames_with_any_joints": round(100 * tot["frames_with_joints"] / tot["frames"], 2),
        "joints_per_player_hist": dict(joints_len),
        "mean_joints_per_frame_all_frames": round(tot["joints_total"] / tot["frames"], 2),
        "mean_p90_mae_cm_sampled": round(mae_sum / mae_n, 2) if mae_n else None,
    }
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", type=int, default=list(POSE_MATCHES))
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole file")
    a = ap.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor(len(a.ids)) as ex:
        results = list(ex.map(summarise, [(m, a.max_frames) for m in a.ids]))
    pd.DataFrame([r[0] for r in results]).to_csv(OUTPUT_DIR / "pose_summary.csv", index=False)
    pd.DataFrame([row for r in results for row in r[1]]).to_csv(OUTPUT_DIR / "pose_by_period.csv", index=False)
    print(pd.DataFrame([r[0] for r in results]).T.to_string())
    print(pd.DataFrame([row for r in results for row in r[1]]).T.to_string())


if __name__ == "__main__":
    main()
