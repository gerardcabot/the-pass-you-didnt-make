"""Shared helpers for the independent pose checks (own code, written from scratch).
Data: derived npz made by pose_extract.py (verified against the raw zip in pose_check_A_coverage.py)."""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import json
from pathlib import Path
import numpy as np
import orjson
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup.config import OPENDATA_DIR as OPENDATA, POSE_DERIVED_DIR as DERIVED, POSE_DIR as RAW, OUTPUT_DIR as OUT  # noqa: E402



def load_match_json(mid):
    return json.loads((OPENDATA / "matches" / str(mid) / f"{mid}_match.json").read_text(encoding="utf-8"))


def load_tracking_arrays(mid):
    """Returns dict tf-indexed: frame (n,), for each tracking frame a list; flattened rows:
    t_frame, t_pid, t_x, t_y, t_det (all rows of the file) and frame-level period."""
    fr, pid, x, y, det = [], [], [], [], []
    per = {}
    with open(OPENDATA / "matches" / str(mid) / f"{mid}_tracking_extrapolated.jsonl", "rb") as fh:
        for line in fh:
            r = orjson.loads(line)
            per[r["frame"]] = r["period"]
            for p in r["player_data"]:
                fr.append(r["frame"]); pid.append(p["player_id"])
                x.append(np.nan if p["x"] is None else p["x"]); y.append(np.nan if p["y"] is None else p["y"])
                det.append(bool(p["is_detected"]))
    return dict(frame=np.array(fr, np.int32), pid=np.array(pid, np.int64), x=np.array(x, np.float64),
                y=np.array(y, np.float64), det=np.array(det, bool), period=per)


def load_pose(mid):
    return np.load(DERIVED / f"pose_{mid}.npz")


def circ_diff(a, b):
    """signed circular difference a-b in radians, in (-pi, pi]."""
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def circ_mean(a):
    return np.arctan2(np.nanmean(np.sin(a)), np.nanmean(np.cos(a)))
