"""Step 1c: decision dataset at the passer-ball CONTACT frame, with causal (one-sided) player velocities.

Why (outputs/step3v5_pretests.md, T1): the step-1 decision frame is the event frame_end, which for multi-touch
passes is typically 2 frames AFTER the kick, and the step-1 velocities are a centred Savitzky-Golay filter that uses
frames up to 0.3 s after that. Both let post-kick information (receiver / defender reactions, the rising ball) into
the pass state. Step 1c fixes both; step 1 and its caches are untouched.

Decision frame (STEP1C_CONTACT_*): the frame minimising the 2-D passer-ball distance in [frame_end - 5, frame_end + 3]
(multi-touch: not before frame_start); distances within STEP1C_CONTACT_TIE_M of the minimum are ties and the LATEST
tied frame wins (the kick is the last touch). Headers use the same 2-D rule. Per-pass flags: no_data (no ball or
passer in the window: match-median offset of the touch class), far (minimum > 2 m), tie_split (tied frames not
contiguous), edge (minimum at a window edge), ball_undetected (ball not detected at the contact); contact_margin =
second-best distance at >= 2 frames from the contact minus the minimum (m; larger = sharper).

Velocities (STEP1C_CAUSAL_*): least-squares polynomial on the last W frames (<= decision frame), derivative at the
last frame. W and the order are LEARNED by the one-step-ahead position error on detected player frames (phase
'select'); the noise (frame-to-frame velocity change) and lag vs the centred SG7 are reported for every candidate.
The centred SG7 velocity at the contact frame is also kept (vx_cen, vy_cen) to separate the frame and filter effects.

Column convention for the step-2/3 code: `frame` = `frame_end` = the decision (contact) frame; the event's frame_end is
kept in `frame_end_event`. ball_z is at the contact; ball_z_pre at contact - 1 (strictly pre-contact).

Run:  <python> pipeline/step1c_decision_dataset.py            (select if not cached, then build)
Writes
  outputs/step1c_causal_velocity_selection.csv  grid: one-step MSE, noise, lag and RMS difference vs centred SG7
  outputs/cache/step1c_passes.parquet, step1c_players.parquet
  outputs/step1c_contact_offsets.csv            contact - frame_end by pass type, flags
  outputs/step1c_contact_sensitivity.csv        offsets under the window / tie sensitivity values
  outputs/step1c_speed_quantiles.csv            pooled detected-speed quantiles, causal vs centred
  outputs/step1c_filters.csv, step1c_coverage.csv, step1c_orientation_check.csv   as step 1
  outputs/step1c_constants.csv                  every constant of steps 1 / 1c (registry)
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analytics_cup.config import OUTPUT_DIR, TRACKING_FPS  # noqa: E402
from analytics_cup.loaders import load_events, match_ids  # noqa: E402
from analytics_cup.tracking import (causal_velocity, one_step_sse, run_length, smoothed_velocity,  # noqa: E402
                                    tracking_arrays)
from analytics_cup import params as P  # noqa: E402
import step1_decision_dataset as s1  # noqa: E402

TAG = __import__("os").environ.get("AC_CONTACT_TAG", "")  # variant runs: step1c<TAG>_* (default: none)
SEL_CSV = OUTPUT_DIR / "step1c_causal_velocity_selection.csv"
DOFF = np.array(list(P.STEP1C_DIST_OFFSETS.value))
HSTEP = P.STEP1C_SPEED_HIST_STEP.value
HBINS = np.arange(0, 20 + HSTEP, HSTEP)


# ============================================================================================ causal filter selection
def per_match_select(mid: int) -> list[dict]:
    ta = tracking_arrays(mid)
    g = P.STEP1C_CAUSAL_GRID.value
    wmax = max(g["windows"])
    v_cen = smoothed_velocity(ta.xy, ta.period, window=P.STEP1_SG_WINDOW.value, polyorder=P.STEP1_SG_POLY.value)
    valid = ~np.isnan(ta.xy[..., 0]) & ta.detected & (np.nan_to_num(ta.period, nan=-1) > 0)[:, None]
    ok = run_length(valid, ta.period) >= wmax + 1   # same sample for every candidate
    lags = list(P.STEP1C_LAG_SCAN.value)
    nl = max(lags)
    rows = []
    for w in g["windows"]:
        for k in g["orders"]:
            if k >= w:
                continue
            sse, n = one_step_sse(ta.xy, ta.period, ta.detected, w, k, wmax)
            v = causal_velocity(ta.xy, ta.period, w, k)
            m = ok & np.isfinite(v[..., 0]) & np.isfinite(v_cen[..., 0])
            dv = np.diff(v, axis=0)
            mj = m[1:] & m[:-1]
            r = {"match_id": mid, "window": w, "order": k, "sse": sse, "n": n,
                 "jit_ss": float((dv[mj] ** 2).sum()), "jit_n": int(mj.sum()),
                 "diff_ss": float(((v - v_cen)[m] ** 2).sum()), "diff_n": int(m.sum())}
            for s in lags:  # v_causal(t) vs v_centred(t - s)
                a, b = v[nl:], v_cen[nl - s:len(v_cen) - s]
                ms = m[nl:] & m[nl - s:len(m) - s]
                r[f"lag{s}_ss"] = float(((a - b)[ms] ** 2).sum())
                r[f"lag{s}_n"] = int(ms.sum())
            rows.append(r)
    dvc = np.diff(v_cen, axis=0)
    mj = ok[1:] & ok[:-1] & np.isfinite(dvc[..., 0])
    rows.append({"match_id": mid, "window": P.STEP1_SG_WINDOW.value, "order": P.STEP1_SG_POLY.value,
                 "centred": True, "jit_ss": float((dvc[mj] ** 2).sum()), "jit_n": int(mj.sum())})
    return rows


def select_filter(n_workers):
    with ProcessPoolExecutor(n_workers) as ex:
        rows = [r for rr in ex.map(per_match_select, match_ids()) for r in rr]
    d = pd.DataFrame(rows)
    d["centred"] = d["centred"].eq(True)
    s = d.groupby(["centred", "window", "order"]).sum(numeric_only=True).reset_index()
    s["rmse_one_step_m"] = np.sqrt(s["sse"] / s["n"])
    s["jitter_rms_ms_per_frame"] = np.sqrt(s["jit_ss"] / s["jit_n"])  # sqrt(mean |v(t+1) - v(t)|^2), per component
    s["rms_diff_vs_centred_ms"] = np.sqrt(s["diff_ss"] / s["diff_n"])
    lags = list(P.STEP1C_LAG_SCAN.value)
    L = np.column_stack([np.sqrt(s[f"lag{k}_ss"] / s[f"lag{k}_n"]) for k in lags])
    s["lag_frames_best"] = np.where(s["centred"], np.nan, np.array(lags)[np.nanargmin(np.where(np.isfinite(L), L, np.inf), 1)])
    s["rms_diff_at_best_lag_ms"] = np.nanmin(L, 1)
    cand = s[~s["centred"]]
    best = cand.loc[cand["rmse_one_step_m"].idxmin()]
    s["selected"] = (~s["centred"]) & (s["window"] == best["window"]) & (s["order"] == best["order"])
    keep = ["centred", "window", "order", "n", "rmse_one_step_m", "jitter_rms_ms_per_frame", "rms_diff_vs_centred_ms",
            "lag_frames_best", "rms_diff_at_best_lag_ms", "selected"]
    s[keep].to_csv(SEL_CSV, index=False)
    print(s[keep].round(4).to_string(index=False))
    return int(best["window"]), int(best["order"])


# ============================================================================================ contact frame
def contact_offsets(D, fs_off, one_t, win, tie, multi_from_start=True):
    """Vectorised contact rule. D: (n, len(DOFF)) passer-ball distance at frame_end + DOFF (NaN = missing);
    fs_off = frame_start - frame_end. Returns offset (NaN if no data), dmin, margin, tie_split, edge."""
    lo = np.full(len(D), win[0], float)
    if multi_from_start:
        lo = np.where(one_t, lo, np.maximum(lo, fs_off))
    inwin = (DOFF[None, :] >= lo[:, None]) & (DOFF[None, :] <= win[1])
    Dw = np.where(inwin & np.isfinite(D), D, np.inf)
    dmin = Dw.min(1)
    has = np.isfinite(dmin)
    tied = Dw <= (dmin + tie)[:, None]
    idx = np.where(tied, np.arange(len(DOFF))[None, :], -1).max(1)
    off = np.where(has, DOFF[np.clip(idx, 0, None)], np.nan)
    first = np.argmax(tied, 1)
    n_t = tied.sum(1)
    tie_split = has & ((idx - first + 1) != n_t)
    far2 = np.abs(np.arange(len(DOFF))[None, :] - idx[:, None]) >= 2
    margin = np.where(has, np.where(far2, Dw, np.inf).min(1) - dmin, np.nan)
    margin[~np.isfinite(margin)] = np.nan
    edge = has & ((off == win[1]) | ((off == lo) & (lo == win[0])))
    return off, np.where(has, dmin, np.nan), margin, tie_split, edge


def contact_impulse(A, fs_off, one_t, win, multi_from_start=True):
    """Threshold-free contact: argmax over the window of the ball's second difference |p(t+1) - 2p(t) + p(t-1)|
    (raw 3-D positions; A: (n, len(DOFF)) at frame_end + DOFF). Same window / multi-touch rule as the distance
    rule. Returns offset (NaN if no data) and edge."""
    lo = np.full(len(A), win[0], float)
    if multi_from_start:
        lo = np.where(one_t, lo, np.maximum(lo, fs_off))
    inwin = (DOFF[None, :] >= lo[:, None]) & (DOFF[None, :] <= win[1])
    Aw = np.where(inwin & np.isfinite(A), A, -np.inf)
    has = np.isfinite(Aw.max(1))
    off = np.where(has, DOFF[Aw.argmax(1)], np.nan)
    edge = has & ((off == win[1]) | ((off == lo) & (lo == win[0])))
    return off, edge


def contact_rule():
    """(rule, tie tolerance in m). Rule = env AC_CONTACT_RULE or STEP1C_CONTACT_RULE."""
    import os
    rule = os.environ.get("AC_CONTACT_RULE", P.STEP1C_CONTACT_RULE.value)
    if rule == "tie_fixed":
        return rule, P.STEP1C_CONTACT_TIE_M.value
    if rule == "tie0":
        return rule, 0.0
    if rule == "tie_learned":
        nz = pd.read_csv(OUTPUT_DIR / "step3v5_contact_tol_noise.csv")  # pipeline/step1c_contact_tol.py
        return rule, float(nz.loc[nz["series"] == "D", "tolerance_m"].iloc[0])
    if rule == "impulse":
        return rule, np.nan
    if rule == "event_frame":
        return rule, 0.0
    raise ValueError(rule)


def per_match(args):
    mid, W, K = args
    ta = tracking_arrays(mid)
    ev = load_events(mid)
    v_cau = causal_velocity(ta.xy, ta.period, W, K)
    v_cen = smoothed_velocity(ta.xy, ta.period, window=P.STEP1_SG_WINDOW.value, polyorder=P.STEP1_SG_POLY.value)
    in_per = np.isin(ta.period, [1, 2])[:, None] & ta.detected
    hist = {nm: np.histogram(np.clip(np.hypot(v[..., 0], v[..., 1])[in_per & np.isfinite(v[..., 0])], 0, HBINS[-1] - 1e-9),
                             HBINS)[0] for nm, v in [("causal", v_cau), ("centred_sg7", v_cen)]}
    n_f = len(ta.frame)
    fr = np.arange(n_f)[:, None]
    last_det = np.maximum.accumulate(np.where(ta.detected, fr, -1), axis=0)
    forced = contact_rule()[0] == "event_frame"
    pp = ev[(ev["event_type"] == "player_possession") & (ev["end_type"] == "pass")][
        s1.PP_COLS + ([P.WHEN_CONTACT_COLUMN.value] if forced else [])].copy()
    pp["match_id"] = mid
    # ---- passer-ball distance around frame_end
    fe = pp["frame_end"].to_numpy(int)
    fs = pp["frame_start"].to_numpy(int)
    jj = np.array([ta.col(p) for p in pp["player_id"]])
    F = fe[:, None] + DOFF[None, :]
    okf = (F >= 0) & (F < n_f)
    Fc = np.clip(F, 0, n_f - 1)
    same_per = ta.period[Fc] == ta.period[fe][:, None]
    D = np.hypot(ta.ball[Fc, 0] - ta.xy[Fc, jj[:, None], 0], ta.ball[Fc, 1] - ta.xy[Fc, jj[:, None], 1])
    D = np.where(okf & same_per, D, np.nan)
    one_t = fs == fe
    rule, tie = contact_rule()
    off, dmin, margin, tsplit, edge = contact_offsets(D, (fs - fe).astype(float), one_t, P.STEP1C_CONTACT_WINDOW.value,
                                                      0.0 if rule == "impulse" else tie,
                                                      P.STEP1C_CONTACT_MULTI_FROM_START.value)
    if rule == "impulse":  # ball second difference at frame_end + DOFF (needs one frame each side)
        Fe = np.clip(fe[:, None] + np.arange(DOFF[0] - 1, DOFF[-1] + 2)[None, :], 0, n_f - 1)
        Bb = np.where((ta.period[Fe] == ta.period[fe][:, None])[..., None], ta.ball[Fe], np.nan)
        A = np.linalg.norm(Bb[:, 2:] - 2 * Bb[:, 1:-1] + Bb[:, :-2], axis=2)
        off, edge = contact_impulse(A, (fs - fe).astype(float), one_t, P.STEP1C_CONTACT_WINDOW.value,
                                    P.STEP1C_CONTACT_MULTI_FROM_START.value)
        tsplit = np.zeros(len(off), bool)
    if rule == "event_frame":
        off = (pp.pop(P.WHEN_CONTACT_COLUMN.value).to_numpy(int) - fe).astype(float)
        tsplit = np.zeros(len(off), bool)
        edge = np.zeros(len(off), bool)
    no_data = ~np.isfinite(off)
    for cls in (True, False):  # LEARNED fallback: match median of the touch class
        m = one_t == cls
        med = np.nanmedian(off[m & ~no_data]) if (m & ~no_data).any() else np.nanmedian(off[~no_data])
        off[m & no_data] = np.round(med)
    c = fe + off.astype(int)
    pp["frame_end_event"] = fe
    pp["contact_offset"] = off.astype(int)
    pp["frame_end"] = c
    for i, k in enumerate(DOFF):
        pp[f"dpb_{k}"] = D[:, i]
    pp["contact_dmin"], pp["contact_margin"] = dmin, margin
    pp["contact_no_data"], pp["contact_tie_split"], pp["contact_edge"] = no_data, tsplit, edge
    pp["contact_far"] = dmin > P.STEP1C_CONTACT_FAR_M.value
    pp["contact_ball_undetected"] = ~ta.ball_detected[np.clip(c, 0, n_f - 1)]
    pp["contact_ok"] = ~(no_data | pp["contact_far"].to_numpy() | tsplit | edge | pp["contact_ball_undetected"].to_numpy())
    p_rows, pl_rows, orient = [], [], []
    for r in pp.itertuples(index=False):
        f, j = int(r.frame_end), ta.col(r.player_id)
        s = ta.attack_sign[(r.team_id, int(r.period))]
        on = np.flatnonzero(ta.present[f])
        if not ta.present[f, j]:
            p_rows.append({"match_id": mid, "event_id": r.event_id, "frame": f, "attack_sign": s,
                           "n_on_pitch": len(on), "passer_present": False})
            continue
        xy = ta.xy[f, on] * s
        vxy, vcen = v_cau[f, on] * s, v_cen[f, on] * s
        ball = ta.ball[f].copy()
        ball[:2] *= s
        det = ta.detected[f, on]
        tsd = np.where(last_det[f, on] >= 0, (f - last_det[f, on]) / TRACKING_FPS, np.nan)
        is_att = ta.team_ids[on] == r.team_id
        pid = ta.player_ids[on]
        fs_ = int(r.frame_start)
        if ta.present[fs_, j]:
            orient.append((r.x_start - s * ta.xy[fs_, j, 0], r.y_start - s * ta.xy[fs_, j, 1]))
        k_p = int(np.flatnonzero(pid == r.player_id)[0])
        d_opp = np.where(~is_att, np.hypot(*(xy - xy[k_p]).T), np.inf)
        near = np.argsort(d_opp)[:P.STEP1_N_NEAR_OPP_COVERAGE.value]
        rec = np.flatnonzero(pid == r.player_targeted_id)
        fs_lo = max(fs_ - P.STEP1_BALL_SPEED_PRE_WINDOW_FRAMES.value, 0)
        bsp = np.hypot(*np.diff(ta.ball[fs_lo:fs_ + 1, :2], axis=0).T) * TRACKING_FPS
        fpre = max(f - 1, 0)
        p_rows.append({
            "match_id": mid, "event_id": r.event_id, "frame": f, "attack_sign": s, "n_on_pitch": len(on),
            "passer_present": True, "ball_x": ball[0], "ball_y": ball[1], "ball_z": ball[2],
            "ball_z_pre": ta.ball[fpre, 2] if ta.period[fpre] == ta.period[f] else np.nan,
            "ball_detected": bool(ta.ball_detected[f]),
            "passer_x": float(xy[k_p, 0]), "passer_y": float(xy[k_p, 1]), "passer_detected": bool(det[k_p]),
            "ball_passer_dist": float(np.hypot(*(ball[:2] - xy[k_p]))),
            "receiver_in_tracking": len(rec) == 1,
            "receiver_detected": bool(det[rec[0]]) if len(rec) else np.nan,
            "receiver_dist": float(np.hypot(*(xy[rec[0]] - xy[k_p]))) if len(rec) else np.nan,
            "n_near3_opp_detected": int(det[near].sum()), "near3_opp_max_dist": float(d_opp[near].max()),
            "n_att_detected": int(det[is_att].sum()), "n_def_detected": int(det[~is_att].sum()),
            "ball_speed_pre_start": float(np.nanmean(bsp)) if len(bsp) and not np.isnan(bsp).all() else np.nan,
        })
        pl_rows.append(pd.DataFrame({
            "match_id": mid, "event_id": r.event_id, "player_id": pid, "is_attacker": is_att,
            "is_passer": pid == r.player_id, "is_receiver": pid == r.player_targeted_id,
            "x": xy[:, 0], "y": xy[:, 1], "vx": vxy[:, 0], "vy": vxy[:, 1], "vx_cen": vcen[:, 0], "vy_cen": vcen[:, 1],
            "is_detected": det, "time_since_detection": tsd}))
    passes = pp.merge(pd.DataFrame(p_rows), on=["match_id", "event_id"])
    players = pd.concat(pl_rows, ignore_index=True)
    o = np.array(orient)
    orient_row = {"match_id": mid, "n": len(o), "median_abs_dx": np.median(np.abs(o[:, 0])),
                  "median_abs_dy": np.median(np.abs(o[:, 1])), "share_dx_dy_lt_1_5m": float((np.hypot(*o.T) < 1.5).mean())}
    return passes, players, hist, orient_row


def pass_group(p):
    return (np.where(p["is_header"], "header", np.where(p["high_pass"], "high_pass", "ground/other"))
            + np.where(p["frame_start"] == p["frame_end_event"], " | one-touch", " | multi-touch"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reselect", action="store_true", help="recompute the causal filter selection")
    a = ap.parse_args()
    nw = P.STEP1_N_WORKERS.value
    if a.reselect or not SEL_CSV.exists():
        W, K = select_filter(nw)
    else:
        s = pd.read_csv(SEL_CSV)
        b = s[s["selected"]].iloc[0]
        W, K = int(b["window"]), int(b["order"])
    print(f"causal filter: window {W}, order {K}; contact rule {contact_rule()}; tag {TAG!r}")
    with ProcessPoolExecutor(nw) as ex:
        res = list(ex.map(per_match, [(m, W, K) for m in match_ids()]))
    passes = s1.add_flags(pd.concat([r[0] for r in res], ignore_index=True))
    players = pd.concat([r[1] for r in res], ignore_index=True)
    passes.to_parquet(OUTPUT_DIR / "cache" / f"step1c{TAG}_passes.parquet")
    players.to_parquet(OUTPUT_DIR / "cache" / f"step1c{TAG}_players.parquet")
    pd.DataFrame([r[3] for r in res]).to_csv(OUTPUT_DIR / f"step1c{TAG}_orientation_check.csv", index=False)

    # ---- pooled speed quantiles (exact to the histogram bin)
    qrows = []
    for nm in ["causal", "centred_sg7"]:
        h = sum(r[2][nm] for r in res)
        cdf = np.cumsum(h) / h.sum()
        for q in P.STEP1C_SPEED_QUANTILES.value:
            qrows.append({"filter": nm, "window": W if nm == "causal" else P.STEP1_SG_WINDOW.value,
                          "order": K if nm == "causal" else P.STEP1_SG_POLY.value, "q": q,
                          "speed_ms": HBINS[1:][np.searchsorted(cdf, q)], "n": int(h.sum())})
    pd.DataFrame(qrows).to_csv(OUTPUT_DIR / f"step1c{TAG}_speed_quantiles.csv", index=False)

    # ---- contact offsets by pass type and flags (base sample as step 1)
    base = passes[~passes["set_play_phase"] & ~passes["restart_taker_like"] & ~passes["offside"] & passes["passer_present"]].copy()
    base["group"] = pass_group(base)
    rows = []
    flags = ["contact_ok", "contact_no_data", "contact_far", "contact_tie_split", "contact_edge", "contact_ball_undetected"]
    for g, d in [("all", base)] + list(base.groupby("group")):
        r = {"group": g, "n": len(d), "offset_median": d["contact_offset"].median(), "offset_mean": d["contact_offset"].mean(),
             **{f"share_off_{k}": (d["contact_offset"] == k).mean() for k in range(-5, 4)},
             **{f"share_{f}": d[f].mean() for f in flags},
             "dmin_median_m": d["contact_dmin"].median(), "margin_median_m": d["contact_margin"].median()}
        rows.append(r)
    off_tab = pd.DataFrame(rows)
    off_tab.to_csv(OUTPUT_DIR / f"step1c{TAG}_contact_offsets.csv", index=False)

    # ---- sensitivity of the contact rule (window, tie)
    D = base[[f"dpb_{k}" for k in DOFF]].to_numpy()
    fs_off = (base["frame_start"] - base["frame_end_event"]).to_numpy(float)
    one_t = (fs_off == 0)
    ref = base["contact_offset"].to_numpy(float)
    nd = base["contact_no_data"].to_numpy()
    srows = []
    for win in [P.STEP1C_CONTACT_WINDOW.value, (-3, 3), (-8, 5)]:
        for tie in [P.STEP1C_CONTACT_TIE_M.value, 0.0, 0.25]:
            off, *_ = contact_offsets(D, fs_off, one_t, win, tie, P.STEP1C_CONTACT_MULTI_FROM_START.value)
            ok = ~nd & np.isfinite(off)
            srows.append({"window": str(win), "tie_m": tie, "n": int(ok.sum()), "median_offset": np.median(off[ok]),
                          "share_same_contact_as_default": float((off[ok] == ref[ok]).mean()),
                          "share_within_1_frame": float((np.abs(off[ok] - ref[ok]) <= 1).mean()),
                          "share_before_frame_end": float((off[ok] < 0).mean())})
    sens = pd.DataFrame(srows)
    sens.to_csv(OUTPUT_DIR / f"step1c{TAG}_contact_sensitivity.csv", index=False)

    # ---- filters and coverage, as step 1
    steps = [("all passes", pd.Series(True, index=passes.index)),
             ("not set_play phase", ~passes["set_play_phase"]),
             ("not restart taker (start_type unknown + interruption)", ~passes["restart_taker_like"]),
             ("not offside", ~passes["offside"]),
             ("passer present in tracking (non-empty frame)", passes["passer_present"]),
             ("not after restart (strict variant)", ~passes["after_restart"])]
    keep, frows = pd.Series(True, index=passes.index), []
    for name, m in steps:
        keep &= m
        frows.append({"filter": name, "n_left": int(keep.sum()), "n_alone": int((~m).sum())})
    pd.DataFrame(frows).to_csv(OUTPUT_DIR / f"step1c{TAG}_filters.csv", index=False)
    cov = {"n": len(base), "passer_detected": base["passer_detected"].mean(), "ball_detected": base["ball_detected"].mean(),
           "receiver_in_tracking": base["receiver_in_tracking"].mean(),
           "receiver_detected": base["receiver_detected"].astype(float).mean(),
           "near3_opp_all_detected": base["n_near3_opp_detected"].eq(3).mean(),
           "near3_opp_mean_detected": base["n_near3_opp_detected"].mean(),
           "att_detected_mean": base["n_att_detected"].mean(), "def_detected_mean": base["n_def_detected"].mean()}
    for band, g in base.groupby(pd.cut(base["receiver_dist"], P.STEP1_COVERAGE_DIST_BANDS.value), observed=True):
        cov[f"receiver_detected_{band}"] = g["receiver_detected"].astype(float).mean()
        cov[f"n_{band}"] = len(g)
    pd.Series(cov).to_csv(OUTPUT_DIR / f"step1c{TAG}_coverage.csv", header=["value"])
    reg = pd.DataFrame(P.registry())
    reg = reg[reg["name"].str.startswith(("STEP1", "TRACKING"))].copy()
    learned = {"STEP1C_CAUSAL_WINDOW": W, "STEP1C_CAUSAL_ORDER": K}
    reg.loc[reg["name"].isin(learned), "value"] = reg["name"].map(learned)
    reg.to_csv(OUTPUT_DIR / f"step1c{TAG}_constants.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(frows).to_string(index=False))
    print(off_tab.round(3).to_string(index=False))
    print(sens.round(3).to_string(index=False))
    print(pd.DataFrame(qrows).to_string(index=False))
    print(pd.Series(cov).round(3).to_string())


if __name__ == "__main__":
    main()
