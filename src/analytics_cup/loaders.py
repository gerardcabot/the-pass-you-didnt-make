"""Loaders for SkillCorner open data (match json, tracking, events, phases)."""
import json

import numpy as np
import pandas as pd

from .config import OPENDATA_DIR, match_dir


def match_ids() -> list[int]:
    return [m["id"] for m in json.loads((OPENDATA_DIR / "matches.json").read_text(encoding="utf-8"))]


def load_match(match_id: int) -> dict:
    return json.loads((match_dir(match_id) / f"{match_id}_match.json").read_text(encoding="utf-8"))


def players_table(match: dict) -> pd.DataFrame:
    """One row per squad player: ids, team, role (position_group / acronym)."""
    rows = [{
        "player_id": p["id"], "team_id": p["team_id"], "short_name": p["short_name"],
        "number": p["number"], "position_group": p["player_role"]["position_group"],
        "role": p["player_role"]["acronym"],
    } for p in match["players"]]
    return pd.DataFrame(rows)


def load_tracking(match_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream the 10 fps tracking jsonl.

    Returns (frames, players):
      frames:  one row per frame - frame, period, timestamp, ball_x/y/z, ball_detected,
               possession_group ('home team'/'away team'/None), possession_player_id, n_players
      players: one row per player per frame - frame, player_id, x, y, is_detected
    """
    f_rows, fr, pid, px, py, pdet = [], [], [], [], [], []
    with open(match_dir(match_id) / f"{match_id}_tracking_extrapolated.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            b, pos, pd_ = r["ball_data"], r["possession"], r["player_data"]
            f_rows.append((r["frame"], r["period"], r["timestamp"], b["x"], b["y"], b["z"],
                           b["is_detected"], pos["group"], pos["player_id"], len(pd_)))
            for p in pd_:
                fr.append(r["frame"]); pid.append(p["player_id"])
                px.append(p["x"]); py.append(p["y"]); pdet.append(p["is_detected"])
    frames = pd.DataFrame(f_rows, columns=[
        "frame", "period", "timestamp", "ball_x", "ball_y", "ball_z", "ball_detected",
        "possession_group", "possession_player_id", "n_players"])
    frames["period"] = frames["period"].astype("Int8")
    players = pd.DataFrame({
        "frame": np.asarray(fr, dtype=np.int32), "player_id": np.asarray(pid, dtype=np.int64),
        "x": np.asarray(px, dtype=np.float32), "y": np.asarray(py, dtype=np.float32),
        "is_detected": np.asarray(pdet, dtype=bool)})
    return frames, players


_BALL_RE = None


def load_ball(match_id: int) -> pd.DataFrame:
    """Ball only, streamed with a regex (much lighter than load_tracking): frame, period, x, y, z, detected.

    Raw tracking coordinates (not rotated); NaN where the ball is missing.
    """
    import re
    global _BALL_RE
    if _BALL_RE is None:
        num = r"(-?[\d.eE+-]+|null)"
        _BALL_RE = re.compile(r'"frame": (\d+),.*?"period": (\d+|null), "ball_data": \{"x": ' + num + r', "y": '
                              + num + r', "z": ' + num + r', "is_detected": (true|false|null)\}')
    fr, per, bx, by, bz, det = [], [], [], [], [], []
    with open(match_dir(match_id) / f"{match_id}_tracking_extrapolated.jsonl", encoding="utf-8") as fh:
        for line in fh:
            m = _BALL_RE.search(line, 0, 400)
            if m is None:
                raise ValueError(f"ball regex failed in match {match_id}: {line[:200]}")
            f, p, x, y, z, d = m.groups()
            fr.append(int(f)); per.append(-1 if p == "null" else int(p))
            bx.append(np.nan if x == "null" else float(x)); by.append(np.nan if y == "null" else float(y))
            bz.append(np.nan if z == "null" else float(z)); det.append(d == "true")
    return pd.DataFrame({"frame": np.asarray(fr, np.int32), "period": np.asarray(per, np.int8),
                         "x": np.asarray(bx, np.float32), "y": np.asarray(by, np.float32),
                         "z": np.asarray(bz, np.float32), "detected": np.asarray(det, bool)})


# Event player ids that are not in match.json nor in the tracking, mapped to the roster id of the same player.
# 1953632: M. Ghossaini is 973077 in the events and 972981 in match.json and tracking (same name, team, role;
# every event frame lies inside the frames where 972981 is tracked). Checked on all 20 matches: the only case.
PLAYER_ID_ALIASES = {1953632: {973077: 972981}}
EVENT_PLAYER_ID_COLS = ["player_id", "player_in_possession_id", "player_targeted_id"]


def load_events(match_id: int) -> pd.DataFrame:
    ev = pd.read_csv(match_dir(match_id) / f"{match_id}_dynamic_events.csv", low_memory=False)
    for old, new in PLAYER_ID_ALIASES.get(match_id, {}).items():
        for c in EVENT_PLAYER_ID_COLS:
            ev.loc[ev[c] == old, c] = new
    return ev


def load_phases(match_id: int) -> pd.DataFrame:
    return pd.read_csv(match_dir(match_id) / f"{match_id}_phases_of_play.csv")
