"""Step 1: decision dataset. One record per pass at its decision frame, with the 22 players and the ball.

Decision frame = player_possession frame_end (last touch of the passer; see step1_pass_frame.py).
Coordinates are rotated so that the passing team attacks towards +x (the frame of the possession events).
Velocities: Savitzky-Golay derivative on continuous stretches (never across missing frames or periods).

Run:  <python> pipeline/lib/step1_decision_dataset.py
Writes
  outputs/cache/step1_passes.parquet    one row per pass (context, outcome, flags, coverage)
  outputs/cache/step1_players.parquet   one row per pass x player on the pitch (22 per pass)
  outputs/step1_filters.csv             passes left after each filter
  outputs/step1_speed_reference.csv     speed quantiles: raw vs smoothing variants, detected vs extrapolated
  outputs/step1_coverage.csv            detection of passer, real receiver and nearest defenders
  outputs/step1_orientation_check.csv   event x,y vs rotated tracking x,y of the passer at frame_start
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from analytics_cup.config import OUTPUT_DIR, TRACKING_FPS  # noqa: E402
from analytics_cup.loaders import load_events, match_ids  # noqa: E402
from analytics_cup.tracking import smoothed_velocity, tracking_arrays  # noqa: E402
from analytics_cup import params as P  # noqa: E402

SG_WINDOW, SG_POLY = P.STEP1_SG_WINDOW.value, P.STEP1_SG_POLY.value  # 0.7 s window, quadratic; the default variant
SPEED_VARIANTS = {k: dict(window=w) for k, w in P.STEP1_SPEED_VARIANT_WINDOWS.value.items()}
RESTART_START = P.STEP1_RESTART_START_TYPES.value
PP_COLS = ["event_id", "frame_start", "frame_end", "period", "minute_start", "player_id", "team_id",
           "player_targeted_id", "pass_outcome", "start_type", "game_interruption_before", "end_type",
           "team_in_possession_phase_type", "game_state", "one_touch", "quick_pass", "is_header", "hand_pass",
           "high_pass", "duration", "x_start", "y_start", "x_end", "y_end", "player_targeted_xpass_completion",
           "pass_epv_total", "possession_epv_for_start", "fully_extrapolated", "targeted_passing_option_event_id"]


def speed_quantiles(ta, v_by_variant) -> list[dict]:
    """Speed distribution over in-period player-frames: raw difference and each smoothing variant."""
    in_per = np.isin(ta.period, [1, 2])
    raw = np.full(ta.xy.shape[:2], np.nan)
    raw[1:] = np.hypot(*(np.diff(ta.xy, axis=0) * TRACKING_FPS).transpose(2, 0, 1))
    raw[1:][ta.period[1:] != ta.period[:-1]] = np.nan
    series = {"raw": raw, **{k: np.hypot(v[..., 0], v[..., 1]) for k, v in v_by_variant.items()}}
    out = []
    for name, s in series.items():
        for status, mask in [("detected", ta.detected), ("extrapolated", ~ta.detected & ta.present)]:
            x = s[in_per[:, None] & mask]
            x = x[~np.isnan(x)]
            out.append({"match_id": ta.match_id, "variant": name, "status": status, "n": len(x),
                        "p99": np.quantile(x, .99), "p999": np.quantile(x, .999), "max": x.max(),
                        "n_gt12": int((x > P.STEP1_SPEED_FLAG_MS.value).sum())})
    return out


def per_match(mid: int):
    ta = tracking_arrays(mid)
    ev = load_events(mid)
    v_var = {k: smoothed_velocity(ta.xy, ta.period, polyorder=SG_POLY, **kw) for k, kw in SPEED_VARIANTS.items()}
    v_split = smoothed_velocity(ta.xy, ta.period, window=SG_WINDOW, polyorder=SG_POLY, split=ta.detected)
    speeds = speed_quantiles(ta, {**v_var, "sg7_split_detection": v_split})
    vel = v_var["sg7"]

    n_f = len(ta.frame)
    fr = np.arange(n_f)[:, None]
    last_det = np.maximum.accumulate(np.where(ta.detected, fr, -1), axis=0)  # last detected frame so far

    pp = ev[(ev["event_type"] == "player_possession") & (ev["end_type"] == "pass")][PP_COLS].copy()
    pp["match_id"] = mid
    p_rows, pl_rows, orient = [], [], []
    for r in pp.itertuples(index=False):
        f, j = int(r.frame_end), ta.col(r.player_id)
        s = ta.attack_sign[(r.team_id, int(r.period))]
        on = np.flatnonzero(ta.present[f])
        if not ta.present[f, j]:  # empty tracking frame at the pass: nothing to describe
            p_rows.append({"match_id": mid, "event_id": r.event_id, "frame": f, "attack_sign": s,
                           "n_on_pitch": len(on), "passer_present": False})
            continue
        xy = ta.xy[f, on] * s
        vxy = vel[f, on] * s
        ball = ta.ball[f].copy()
        ball[:2] *= s
        det = ta.detected[f, on]
        tsd = np.where(last_det[f, on] >= 0, (f - last_det[f, on]) / TRACKING_FPS, np.nan)
        is_att = ta.team_ids[on] == r.team_id
        pid = ta.player_ids[on]
        # orientation check on the passer at frame_start
        fs = int(r.frame_start)
        if ta.present[fs, j]:
            orient.append((r.x_start - s * ta.xy[fs, j, 0], r.y_start - s * ta.xy[fs, j, 1]))
        # coverage: passer, real receiver, the 3 opponents nearest to the passer
        k_p = int(np.flatnonzero(pid == r.player_id)[0])
        d_opp = np.where(~is_att, np.hypot(*(xy - xy[k_p]).T), np.inf)
        near = np.argsort(d_opp)[:P.STEP1_N_NEAR_OPP_COVERAGE.value]
        rec = np.flatnonzero(pid == r.player_targeted_id)
        fs_lo = max(fs - P.STEP1_BALL_SPEED_PRE_WINDOW_FRAMES.value, 0)
        bsp = np.hypot(*np.diff(ta.ball[fs_lo:fs + 1, :2], axis=0).T) * TRACKING_FPS
        p_rows.append({
            "match_id": mid, "event_id": r.event_id, "frame": f, "attack_sign": s, "n_on_pitch": len(on),
            "passer_present": True, "ball_x": ball[0], "ball_y": ball[1], "ball_z": ball[2], "ball_detected": bool(ta.ball_detected[f]),
            "passer_x": xy[k_p, 0], "passer_y": xy[k_p, 1], "passer_detected": bool(det[k_p]),
            "ball_passer_dist": float(np.hypot(*(ball[:2] - xy[k_p]))),
            "receiver_in_tracking": len(rec) == 1,
            "receiver_detected": bool(det[rec[0]]) if len(rec) else np.nan,
            "receiver_dist": float(np.hypot(*(xy[rec[0]] - xy[k_p]))) if len(rec) else np.nan,
            "n_near3_opp_detected": int(det[near].sum()),
            "near3_opp_max_dist": float(d_opp[near].max()),
            "n_att_detected": int(det[is_att].sum()), "n_def_detected": int(det[~is_att].sum()),
            "ball_speed_pre_start": float(np.nanmean(bsp)) if len(bsp) and not np.isnan(bsp).all() else np.nan,
        })
        pl_rows.append(pd.DataFrame({
            "match_id": mid, "event_id": r.event_id, "player_id": pid, "is_attacker": is_att,
            "is_passer": pid == r.player_id, "is_receiver": pid == r.player_targeted_id,
            "x": xy[:, 0], "y": xy[:, 1], "vx": vxy[:, 0], "vy": vxy[:, 1],
            "is_detected": det, "time_since_detection": tsd}))
    passes = pp.merge(pd.DataFrame(p_rows), on=["match_id", "event_id"])
    players = pd.concat(pl_rows, ignore_index=True)
    o = np.array(orient)
    orient_row = {"match_id": mid, "n": len(o), "median_abs_dx": np.median(np.abs(o[:, 0])),
                  "median_abs_dy": np.median(np.abs(o[:, 1])), "share_dx_dy_lt_1_5m": float((np.hypot(*o.T) < 1.5).mean())}
    return passes, players, speeds, orient_row


def add_flags(p: pd.DataFrame) -> pd.DataFrame:
    p["after_restart"] = p["game_interruption_before"].notna()
    p["restart_reception"] = p["start_type"].str.contains(RESTART_START, na=False)
    p["restart_taker_like"] = p["after_restart"] & ~p["restart_reception"]  # start_type 'unknown' + interruption
    p["set_play_phase"] = p["team_in_possession_phase_type"].eq("set_play")
    p["offside"] = p["pass_outcome"].eq("offside")
    for c in ["one_touch", "quick_pass", "is_header", "hand_pass", "high_pass", "fully_extrapolated"]:
        p[c] = p[c].fillna(False).astype(bool)
    return p


def main():
    with ProcessPoolExecutor(P.STEP1_N_WORKERS.value) as ex:
        res = list(ex.map(per_match, match_ids()))
    passes = add_flags(pd.concat([r[0] for r in res], ignore_index=True))
    players = pd.concat([r[1] for r in res], ignore_index=True)
    (OUTPUT_DIR / "cache").mkdir(exist_ok=True)
    passes.to_parquet(OUTPUT_DIR / "cache" / "step1_passes.parquet")
    players.to_parquet(OUTPUT_DIR / "cache" / "step1_players.parquet")

    # orientation
    pd.DataFrame([r[3] for r in res]).to_csv(OUTPUT_DIR / "step1_orientation_check.csv", index=False)

    # speeds: pooled quantiles are approximated by the per-match max of p99.9 and by exact counts
    sp = pd.DataFrame([row for r in res for row in r[2]])
    agg = sp.groupby(["variant", "status"]).agg(n=("n", "sum"), p99_median_match=("p99", "median"),
                                                p999_median_match=("p999", "median"), p999_max_match=("p999", "max"),
                                                max=("max", "max"), n_gt12=("n_gt12", "sum")).reset_index()
    agg["share_gt12_pct"] = 100 * agg["n_gt12"] / agg["n"]
    agg.to_csv(OUTPUT_DIR / "step1_speed_reference.csv", index=False)

    # filters (cumulative, in this order); every flag is kept in the parquet for sensitivity runs
    steps = [("all passes", pd.Series(True, index=passes.index)),
             ("not set_play phase", ~passes["set_play_phase"]),
             ("not restart taker (start_type unknown + interruption)", ~passes["restart_taker_like"]),
             ("not offside", ~passes["offside"]),
             ("passer present in tracking (non-empty frame)", passes["passer_present"]),
             ("not after restart (strict variant)", ~passes["after_restart"])]
    keep, rows = pd.Series(True, index=passes.index), []
    for name, m in steps:
        keep &= m
        rows.append({"filter": name, "n_left": int(keep.sum()), "n_alone": int((~m).sum())})
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "step1_filters.csv", index=False)

    # coverage on the base sample (all filters except the strict one)
    base = passes[~passes["set_play_phase"] & ~passes["restart_taker_like"] & ~passes["offside"]
                  & passes["passer_present"]]
    cov = {"n": len(base), "passer_detected": base["passer_detected"].mean(),
           "ball_detected": base["ball_detected"].mean(),
           "receiver_in_tracking": base["receiver_in_tracking"].mean(),
           "receiver_detected": base["receiver_detected"].astype(float).mean(),
           "near3_opp_all_detected": base["n_near3_opp_detected"].eq(3).mean(),
           "near3_opp_mean_detected": base["n_near3_opp_detected"].mean(),
           "att_detected_mean": base["n_att_detected"].mean(), "def_detected_mean": base["n_def_detected"].mean()}
    rec_band = pd.cut(base["receiver_dist"], P.STEP1_COVERAGE_DIST_BANDS.value)
    for band, g in base.groupby(rec_band, observed=True):
        cov[f"receiver_detected_{band}"] = g["receiver_detected"].astype(float).mean()
        cov[f"n_{band}"] = len(g)
    pd.Series(cov).to_csv(OUTPUT_DIR / "step1_coverage.csv", header=["value"])

    print(pd.DataFrame(rows).to_string(index=False))
    print(agg.round(3).to_string(index=False))
    print(pd.Series(cov).round(3).to_string())


if __name__ == "__main__":
    main()
