"""Validate tracking / events / phases for all matches.

Writes outputs/data_summary.csv (one row per match), detection_by_role.csv,
detection_by_phase_per_match.csv and detection_by_phase.csv.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup import loaders  # noqa: E402
from analytics_cup.config import OUTPUT_DIR, TRACKING_FPS  # noqa: E402

DEFENDER_ROLES = {"LCB", "RCB", "CB", "LB", "RB", "LWB", "RWB"}
EXPECTED_PLAYER_COLS = {"x", "y", "player_id", "is_detected"}
EXPECTED_PHASE_COLS = {"frame_start", "frame_end", "period", "attacking_side", "team_in_possession_id",
                       "team_out_of_possession_phase_type", "team_in_possession_phase_type"}
SIDE_SIGN = {"left_to_right": 1, "right_to_left": -1}  # sign of the x-direction a team attacks


def role_class(acr: str) -> str:
    if acr == "GK":
        return "GK"
    if acr in DEFENDER_ROLES:
        return "defender"
    if acr == "SUB":
        return "sub"
    return "mid_att"


def longest_run(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


def validate(mid: int):
    anomalies = []
    m = loaders.load_match(mid)
    squad = loaders.players_table(m)
    squad["role_class"] = squad["role"].map(role_class)
    home, away = m["home_team"]["id"], m["away_team"]["id"]
    frames, pl = loaders.load_tracking(mid)
    ev, ph = loaders.load_events(mid), loaders.load_phases(mid)
    L, W = m["pitch_length"], m["pitch_width"]
    row = {"match_id": mid, "home": m["home_team"]["short_name"], "away": m["away_team"]["short_name"],
           "pitch_length": L, "pitch_width": W}

    # --- structure
    row["frames"] = len(frames)
    row["periods_present"] = ",".join(str(p) for p in sorted(frames.period.dropna().unique()))
    inp = frames.period.notna().values
    row["frames_in_period"] = int(inp.sum())
    row["duration_min"] = round(inp.sum() / TRACKING_FPS / 60, 2)
    row["null_period_frames"] = int((~inp).sum())
    missing = EXPECTED_PLAYER_COLS - set(pl.columns)
    if missing:
        anomalies.append(f"missing player cols {missing}")
    for d in m["match_periods"]:
        p = d["period"]
        sub = frames[frames.period == p].frame.values
        if len(sub) == 0:
            anomalies.append(f"period {p} absent in tracking")
            continue
        if sub.min() != d["start_frame"] or sub.max() != d["end_frame"]:
            anomalies.append(f"period {p} tracking frames {sub.min()}-{sub.max()} "
                             f"vs match.json {d['start_frame']}-{d['end_frame']}")
        gaps = int((np.diff(sub) != 1).sum())
        if gaps:
            anomalies.append(f"period {p}: {gaps} frame gaps")
    if not np.all(np.diff(frames.frame.values) == 1):
        anomalies.append("frame index not contiguous overall")

    # --- detection
    fi = frames[inp]
    det_pf = pl.groupby("frame").is_detected.sum().reindex(frames.frame).fillna(0).values[inp]
    nz = fi.n_players.values > 0  # frames are either full (22 players) or empty (no tracking)
    row["empty_frames_pct"] = round(100 * (~nz).mean(), 2)
    row["detected_per_frame_mean_all"] = round(det_pf.mean(), 2)
    row["detected_per_frame_mean"] = round(det_pf[nz].mean(), 2)
    row["detected_per_frame_min"] = int(det_pf[nz].min())
    row["nonempty_frames_zero_detected_pct"] = round(100 * (det_pf[nz] == 0).mean(), 2)
    row["nonempty_frames_ge6_detected_pct"] = round(100 * (det_pf[nz] >= 6).mean(), 2)
    row["detected_per_frame_p10"] = float(np.percentile(det_pf[nz], 10))
    row["detected_per_frame_p10_all"] = float(np.percentile(det_pf, 10))
    row["players_per_nonempty_frame"] = round(fi.n_players[nz].mean(), 2)
    row["ball_detected_pct"] = round(100 * (fi.ball_detected == True).mean(), 2)
    row["ball_xy_null_pct"] = round(100 * fi.ball_x.isna().mean(), 2)
    row["null_player_stretch_max_frames"] = longest_run((fi.n_players == 0).values)
    row["n_players_match_json"] = len(squad)
    ids = set(pl.player_id.unique())
    row["n_players_in_tracking"] = len(ids)
    if ids - set(squad.player_id):
        anomalies.append(f"{len(ids - set(squad.player_id))} tracking ids not in match.json")
    row["pct_detected_player_frames"] = round(100 * pl.is_detected.mean(), 2)

    # --- coordinates
    row["x_min"], row["x_max"] = round(float(pl.x.min()), 1), round(float(pl.x.max()), 1)
    row["y_min"], row["y_max"] = round(float(pl.y.min()), 1), round(float(pl.y.max()), 1)
    dt = pl[pl.is_detected]
    row["det_outside_pitch_pct"] = round(100 * ((dt.x.abs() > L / 2 + 1) | (dt.y.abs() > W / 2 + 1)).mean(), 3)
    row["all_outside_pitch_pct"] = round(100 * ((pl.x.abs() > L / 2 + 1) | (pl.y.abs() > W / 2 + 1)).mean(), 3)
    row["null_xy_player_rows"] = int(pl.x.isna().sum() + pl.y.isna().sum())
    row["ball_x_min"], row["ball_x_max"] = round(float(fi.ball_x.min()), 1), round(float(fi.ball_x.max()), 1)
    row["ball_y_min"], row["ball_y_max"] = round(float(fi.ball_y.min()), 1), round(float(fi.ball_y.max()), 1)

    # --- teams / roles / attacking direction
    pl = pl.merge(squad[["player_id", "team_id", "role_class"]], on="player_id", how="left")
    pl = pl.merge(frames[["frame", "period"]], on="frame")
    pl = pl[pl.period.notna()]
    side = m["home_team_side"]  # per period: direction the home team attacks
    for p in (1, 2):
        row[f"home_attacks_p{p}_matchjson"] = side[p - 1]
        gk = pl[(pl.period == p) & (pl.role_class == "GK")]
        for tname, tid in (("home", home), ("away", away)):
            g = gk[gk.team_id == tid]
            row[f"gk_{tname}_mean_x_p{p}"] = round(float(g.x.mean()), 1) if len(g) else np.nan
        hx = row[f"gk_home_mean_x_p{p}"]
        inferred = None if np.isnan(hx) else ("left_to_right" if hx < 0 else "right_to_left")
        row[f"home_attacks_p{p}_from_gk"] = inferred
        if inferred and side[p - 1] != inferred:
            anomalies.append(f"p{p}: match.json side {side[p - 1]} != GK-inferred {inferred}")
    row["coords_flip_between_periods"] = side[0] != side[1]

    miss = EXPECTED_PHASE_COLS - set(ph.columns)
    if miss:
        anomalies.append(f"missing phase cols {miss}")
    bad = 0
    for p in (1, 2):
        s = ph[ph.period == p]
        exp = np.where(s.team_in_possession_id == home, SIDE_SIGN[side[p - 1]], -SIDE_SIGN[side[p - 1]])
        bad += int((exp != s.attacking_side.map(SIDE_SIGN).values).sum())
    row["phases_attacking_side_mismatch"] = bad
    if bad:
        anomalies.append(f"{bad} phases with attacking_side inconsistent with match.json")

    # events: raw tracking coordinates, or flipped so the possessing team always attacks +x?
    pe = ev[ev.event_type == "player_possession"][["frame_start", "player_id", "x_start"]].drop_duplicates(["frame_start", "player_id"])
    j = pe.merge(pl[["frame", "player_id", "x"]], left_on=["frame_start", "player_id"],
                 right_on=["frame", "player_id"])
    row["event_match_rows"] = len(j)
    j = j.merge(ev[ev.event_type == "player_possession"][["frame_start", "player_id", "attacking_side"]].drop_duplicates(["frame_start", "player_id"]),
                on=["frame_start", "player_id"])
    sign = j.attacking_side.map(SIDE_SIGN)
    # events are normalised if event x == tracking x * (+1 if team attacks left_to_right else -1)
    row["event_x_normalised_pct"] = round(100 * ((j.x_start - j.x * sign).abs() < 3).mean(), 1)
    row["event_x_raw_pct"] = round(100 * ((j.x_start - j.x).abs() < 3).mean(), 1)

    for t, n in ev.event_type.value_counts().items():
        row[f"ev_{t}"] = int(n)
    row["phases"] = len(ph)
    for t, n in ph.team_out_of_possession_phase_type.value_counts(dropna=False).items():
        row[f"otip_{t}"] = int(n)
    cover = np.zeros(frames.frame.max() + 2, bool)
    for a, b in zip(ph.frame_start, ph.frame_end):
        cover[a:b + 1] = True
    row["phase_frame_cover_pct"] = round(100 * cover[frames.frame.values][inp].mean(), 2)

    # --- detection by team / role (role from match.json, fixed per player)
    role_rows = []
    for (tid, rc), g in pl.groupby(["team_id", "role_class"]):
        role_rows.append({"match_id": mid, "team": "home" if tid == home else "away", "role_class": rc,
                          "player_frames": len(g), "detected_pct": round(100 * g.is_detected.mean(), 2)})
    for tname, tid in (("home", home), ("away", away)):
        row[f"det_pct_{tname}"] = round(100 * pl[pl.team_id == tid].is_detected.mean(), 2)
    for rc in ("GK", "defender", "mid_att"):
        row[f"det_pct_{rc}"] = round(100 * pl[pl.role_class == rc].is_detected.mean(), 2)

    # --- detection of the DEFENDING team (outfield) per out-of-possession phase type
    outf = pl[pl.role_class != "GK"].copy()
    outf["is_def"] = outf.role_class == "defender"
    outf["det_def"] = outf.is_detected & outf.is_def
    agg = outf.groupby(["frame", "team_id"]).agg(n=("x", "size"), det=("is_detected", "sum"),
                                                 n_def=("is_def", "sum"), det_def=("det_def", "sum")).reset_index()
    nf = frames.frame.max() + 1
    def_team = np.zeros(nf, dtype=np.int64)
    ptype = np.full(nf, "", dtype=object)
    for r in ph.itertuples():
        def_team[r.frame_start:r.frame_end + 1] = away if r.team_in_possession_id == home else home
        ptype[r.frame_start:r.frame_end + 1] = r.team_out_of_possession_phase_type
    agg = agg[agg.team_id.values == def_team[agg.frame.values]].copy()
    agg["phase_type"] = ptype[agg.frame.values]
    agg = agg[agg.phase_type != ""]
    agg["d3"] = agg.det_def >= 3
    agg["o6"] = agg.det >= 6
    pdf = (agg.groupby("phase_type")
              .agg(frames=("n", "size"), det_outfield=("det", "sum"), n_outfield=("n", "sum"),
                   det_def=("det_def", "sum"), n_def=("n_def", "sum"),
                   frames_3plus_def_det=("d3", "sum"), frames_6plus_outfield_det=("o6", "sum"))
              .reset_index())
    pdf.insert(0, "match_id", mid)

    row["anomalies"] = "; ".join(anomalies)
    return row, pdf, pd.DataFrame(role_rows)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    rows, pdfs, roles = [], [], []
    for mid in loaders.match_ids():
        print(mid, flush=True)
        r, p, rl = validate(mid)
        rows.append(r)
        pdfs.append(p)
        roles.append(rl)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "data_summary.csv", index=False)
    pd.concat(roles).to_csv(OUTPUT_DIR / "detection_by_role.csv", index=False)
    ph = pd.concat(pdfs)
    ph.to_csv(OUTPUT_DIR / "detection_by_phase_per_match.csv", index=False)
    tot = ph.drop(columns="match_id").groupby("phase_type").sum()
    tot["mean_det_outfield_per_frame"] = (tot.det_outfield / tot.frames).round(2)
    tot["mean_outfield_on_pitch"] = (tot.n_outfield / tot.frames).round(2)
    tot["mean_det_defenders_per_frame"] = (tot.det_def / tot.frames).round(2)
    tot["mean_defenders_on_pitch"] = (tot.n_def / tot.frames).round(2)
    tot["pct_frames_3plus_def_det"] = (100 * tot.frames_3plus_def_det / tot.frames).round(1)
    tot["pct_frames_6plus_outfield_det"] = (100 * tot.frames_6plus_outfield_det / tot.frames).round(1)
    tot.to_csv(OUTPUT_DIR / "detection_by_phase.csv")
    print(f"wrote {OUTPUT_DIR / 'data_summary.csv'}")


if __name__ == "__main__":
    main()
