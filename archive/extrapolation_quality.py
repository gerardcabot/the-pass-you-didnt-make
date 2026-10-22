"""How good are the 'extrapolated' (is_detected == False) player positions in the tracking files?

Run:  <python> archive/extrapolation_quality.py [--matches 1925299 1996435] [--workers 6] [--no-pose]

Tests (all data-only; every number below is written to outputs/*.csv):
  a) gap test      - runs detected -> N undetected frames -> detected. File's extrapolated path vs
                     linear interpolation / hold-last / constant velocity; implied speeds, jumps, frozen frames.
  b) masking test  - long detected stretches are artificially hidden; naive baselines are scored against truth
                     (error vs gap length, role, phase).
  c) formation     - width/length/line-height from all-22 vs detected-only players, by phase type, and
                     agreement with phases_of_play team_out_of_possession_width/length_start/end.
  d) pose anchor   - (matches 1925299, 1996435 only) joints present for players flagged not-detected?
                     distance between ankles/hip and tracking x,y.
  e) filter survival table for candidate defensive-shape filters.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import re
import sys
import time
import zipfile
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup import loaders  # noqa: E402
from analytics_cup.config import OUTPUT_DIR, pose_path  # noqa: E402

FPS = 10.0
DEFENDER_ROLES = {"LCB", "RCB", "CB", "LB", "RB", "LWB", "RWB"}
POSE_MATCHES = (1925299, 1996435)
GAP_BUCKETS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 30), (31, 50), (51, 100), (101, 300)]
MASK_G = [3, 5, 10, 20, 30, 50, 100]  # hidden frames (0.3 .. 10 s)
HIST = 10  # frames of detected history before the masked stretch
SPEED_LIM = 12.0  # m/s, implausible above
ROLE_CODE = {"GK": 0, "defender": 1, "mid_att": 2, "sub": 3}


def role_class(acr):
    if acr == "GK":
        return "GK"
    if acr in DEFENDER_ROLES:
        return "defender"
    if acr == "SUB":
        return "sub"
    return "mid_att"


def bucket(n):
    for lo, hi in GAP_BUCKETS:
        if lo <= n <= hi:
            return f"{lo}-{hi}"
    return ">300"


# --------------------------------------------------------------------------- grids
def build_grids(mid):
    m = loaders.load_match(mid)
    squad = loaders.players_table(m)
    squad["role_class"] = squad["role"].map(role_class)
    frames, pl = loaders.load_tracking(mid)
    fmin, fmax = int(frames.frame.min()), int(frames.frame.max())
    F = fmax - fmin + 1
    cols = {pid: i for i, pid in enumerate(squad.player_id)}
    keep = pl.player_id.isin(cols)
    pl = pl[keep]
    ci = pl.player_id.map(cols).values
    fi = (pl.frame.values - fmin).astype(np.int64)
    P = len(squad)
    X = np.full((F, P), np.nan, np.float32)
    Y = np.full((F, P), np.nan, np.float32)
    D = np.zeros((F, P), bool)
    X[fi, ci] = pl.x.values
    Y[fi, ci] = pl.y.values
    D[fi, ci] = pl.is_detected.values
    period = np.full(F, 0, np.int8)
    period[(frames.frame.values - fmin)] = frames.period.fillna(0).values.astype(np.int8)
    present = ~np.isnan(X[:, 0:1]).all(1) if False else (~np.isnan(X)).any(1)
    return dict(match=m, squad=squad, X=X, Y=Y, D=D, period=period, present=present, fmin=fmin,
                team=squad.team_id.values, role=squad.role_class.values, pid=squad.player_id.values)


def phase_frame_arrays(mid, g):
    """Per-frame: phase type for the defending team (oop) and attacker, attack sign, defending team id."""
    ph = loaders.load_phases(mid)
    F = len(g["present"])
    fmin = g["fmin"]
    oop_type = np.full(F, "", object)
    ip_type = np.full(F, "", object)
    s_att = np.zeros(F, np.int8)
    ip_team = np.zeros(F, np.int64)
    for r in ph.itertuples():
        a, b = int(r.frame_start) - fmin, int(r.frame_end) - fmin
        a, b = max(a, 0), min(b, F - 1)
        if b < a:
            continue
        oop_type[a:b + 1] = r.team_out_of_possession_phase_type
        ip_type[a:b + 1] = r.team_in_possession_phase_type
        s_att[a:b + 1] = 1 if r.attacking_side == "left_to_right" else -1
        ip_team[a:b + 1] = r.team_in_possession_id
    return ph, oop_type, ip_type, s_att, ip_team


def ffill_last_det(D):
    """age[f,p] = frames since the player was last detected (large if never)."""
    F, P = D.shape
    idx = np.arange(F)[:, None]
    last = np.maximum.accumulate(np.where(D, idx, -10**6), axis=0)
    return (idx - last).astype(np.int32)


# --------------------------------------------------------------------------- (a) gap test
def gap_test(g):
    X, Y, D, present, period = g["X"], g["Y"], g["D"], g["present"], g["period"]
    F, P = X.shape
    gaps, refs, opens = [], [], []
    for p in range(P):
        fr = np.flatnonzero(present & ~np.isnan(X[:, p]))
        if len(fr) < 3:
            continue
        x, y, d = X[fr, p].astype(np.float64), Y[fr, p].astype(np.float64), D[fr, p]
        dfr = np.diff(fr)
        # reference speed distributions on consecutive frames
        dist = np.hypot(np.diff(x), np.diff(y))
        sp = dist * FPS
        c1 = dfr == 1
        for name, mask in (("det->det", c1 & d[:-1] & d[1:]), ("ext->ext", c1 & ~d[:-1] & ~d[1:]),
                           ("det->ext", c1 & d[:-1] & ~d[1:]), ("ext->det", c1 & ~d[:-1] & d[1:])):
            if mask.any():
                refs.append(pd.DataFrame({"pair": name, "role": g["role"][p], "speed": sp[mask]}))
        # gaps = maximal runs of ext rows bracketed by detected rows
        e = (~d).astype(np.int8)
        de = np.diff(np.concatenate(([0], e, [0])))
        starts, ends = np.flatnonzero(de == 1), np.flatnonzero(de == -1)  # run rows [s, e)
        for s0, e0 in zip(starts, ends):
            if s0 == 0 or e0 >= len(fr):
                cat = "no_detection_before(start)" if s0 == 0 else "no_detection_after(end)"
                n = e0 - s0
                if n >= 2:
                    ix = np.arange(s0, e0)
                    c1_ = np.diff(fr[ix]) == 1
                    inn = np.hypot(np.diff(x[ix]), np.diff(y[ix]))[c1_]
                    opens.append((cat, g["role"][p], n, float((inn < 0.02).mean()) if len(inn) else np.nan,
                                  float(inn.max() * FPS) if len(inn) else np.nan))
                continue
            b, a = s0 - 1, e0  # detected rows before / after
            fb, fa = fr[b], fr[a]
            span = fa - fb - 1
            if span > 300 or period[fb] != period[fa]:
                cat = "bracketed_cross_period" if period[fb] != period[fa] else "bracketed_gt300"
                ix = np.arange(s0, e0)
                c1_ = np.diff(fr[ix]) == 1
                inn = np.hypot(np.diff(x[ix]), np.diff(y[ix]))[c1_]
                opens.append((cat, g["role"][p], e0 - s0, float((inn < 0.02).mean()) if len(inn) else np.nan,
                              float(inn.max() * FPS) if len(inn) else np.nan))
                continue
            rows = np.arange(s0, e0)
            tt = (fr[rows] - fb) / (fa - fb)
            lx, ly = x[b] + tt * (x[a] - x[b]), y[b] + tt * (y[a] - y[b])
            dev = np.hypot(x[rows] - lx, y[rows] - ly)
            # hold-last and constant-velocity (v from 5 detected frames before, if contiguous)
            hx, hy = np.full(len(rows), x[b]), np.full(len(rows), y[b])
            dh = np.hypot(x[rows] - hx, y[rows] - hy)
            dcv = np.nan
            if b >= 5 and (fr[b] - fr[b - 5] == 5) and d[b - 5:b + 1].all():
                vx, vy = (x[b] - x[b - 5]) / 0.5, (y[b] - y[b - 5]) / 0.5
                te = (fr[rows] - fb) / FPS
                dcv = float(np.hypot(x[rows] - (x[b] + vx * te), y[rows] - (y[b] + vy * te)).mean())
            # step speeds inside the extrapolated stretch incl. the entry/exit jumps
            seg = np.arange(b, a + 1)
            sx, sy, sf = x[seg], y[seg], fr[seg]
            stp = np.hypot(np.diff(sx), np.diff(sy)) / (np.diff(sf) / FPS)
            inner = np.hypot(np.diff(x[rows]), np.diff(y[rows]))
            inner_dt = np.diff(fr[rows])
            frozen = float(((inner < 0.02) & (inner_dt == 1)).sum() / max((inner_dt == 1).sum(), 1)) \
                if len(inner) else np.nan
            endpoint = float(np.hypot(x[a] - x[b], y[a] - y[b]))
            gaps.append((g["pid"][p], g["role"][p], int(fb), int(span), len(rows), endpoint,
                         endpoint / ((fa - fb) / FPS), float(dev.max()), float(dev.mean()),
                         float(dh.mean()), dcv, float(stp[0]), float(stp[-1]), float(stp.max()),
                         int((stp > SPEED_LIM).sum()), float(inner.sum() / max(endpoint, 0.1)) if len(inner) else np.nan,
                         frozen, float(np.hypot(x[rows[0]] - x[b], y[rows[0]] - y[b]))))
    cols = ["player_id", "role", "f_before", "span", "n_ext_rows", "endpoint_dist", "interp_speed",
            "dev_interp_max", "dev_interp_mean", "dev_hold_mean", "dev_cv_mean", "entry_speed", "exit_speed",
            "max_step_speed", "n_steps_gt12", "path_ratio", "frozen_frac", "first_ext_jump_m"]
    gdf = pd.DataFrame(gaps, columns=cols)
    rdf = pd.concat(refs, ignore_index=True) if refs else pd.DataFrame()
    odf = pd.DataFrame(opens, columns=["category", "role", "n_ext_rows", "frozen_frac", "max_step_speed"])
    return gdf, rdf, odf


def swap_test(g, thr=SPEED_LIM):
    """Identity-error check (separate from extrapolation error): detected->detected steps faster than thr,
    and how many are explained by a mutual position swap with another detected player."""
    X, Y, D, present, team = g["X"].astype(np.float64), g["Y"].astype(np.float64), g["D"], g["present"], g["team"]
    F, P = X.shape
    ok = present[1:] & present[:-1]
    dd = D[1:] & D[:-1] & ok[:, None]
    step = np.hypot(X[1:] - X[:-1], Y[1:] - Y[:-1]) * FPS
    n_pairs = int(dd.sum())
    tele = dd & (step > thr)
    rows = []
    for f, i in zip(*np.nonzero(tele)):
        best = None
        for j in range(P):
            if j == i or not dd[f, j]:
                continue
            a = np.hypot(X[f + 1, i] - X[f, j], Y[f + 1, i] - Y[f, j])
            b = np.hypot(X[f + 1, j] - X[f, i], Y[f + 1, j] - Y[f, i])
            if a < 1.5 and b < 1.5:
                best = j
                break
        rows.append((float(step[f, i]), best is not None, None if best is None else bool(team[best] == team[i])))
    return pd.DataFrame(rows, columns=["speed", "is_swap", "same_team"]), n_pairs


# --------------------------------------------------------------------------- (b) masking test
def mask_test(g, ip_type, oop_type, ip_team, rng):
    X, Y, D, present = g["X"], g["Y"], g["D"], g["present"]
    F, P = X.shape
    team, role = g["team"], g["role"]
    out = []
    for p in range(P):
        ok = present & D[:, p]
        if ok.sum() < 30:
            continue
        de = np.diff(np.concatenate(([0], ok.astype(np.int8), [0])))
        st, en = np.flatnonzero(de == 1), np.flatnonzero(de == -1)
        mates = np.flatnonzero((team == team[p]) & (np.arange(P) != p) & (role != "GK") & (role != "sub"))
        for s0, e0 in zip(st, en):
            L = e0 - s0
            for G in MASK_G:
                W = HIST + G + 1
                if L < W:
                    continue
                # up to 3 non-overlapping windows at random offsets
                nwin = min(3, L // W)
                offs = np.sort(rng.choice(L - W + 1, size=1, replace=False)) if nwin == 1 else \
                    np.arange(nwin) * W + rng.integers(0, max(L - nwin * W, 0) + 1)
                for o in offs:
                    w0 = s0 + int(o)
                    xs, ys = X[w0:w0 + W, p].astype(np.float64), Y[w0:w0 + W, p].astype(np.float64)
                    h0 = HIST - 1
                    p0 = np.array([xs[h0], ys[h0]])
                    tg = slice(HIST, HIST + G)
                    truth = np.stack([xs[tg], ys[tg]], 1)
                    t = np.arange(1, G + 1) / FPS
                    pa = np.array([xs[HIST + G], ys[HIST + G]])
                    v = np.array([xs[h0] - xs[h0 - 5], ys[h0] - ys[h0 - 5]]) / 0.5
                    preds = {
                        "hold": np.tile(p0, (G, 1)),
                        "const_vel": p0 + v * t[:, None],
                        "const_vel_damped": p0 + v * (1.5 * (1 - np.exp(-t / 1.5)))[:, None],
                        "interp_oracle": p0 + (pa - p0) * (np.arange(1, G + 1) / (G + 1))[:, None],
                    }
                    if len(mates):
                        okm = D[w0:w0 + W][:, mates].all(0)
                        if okm.sum() >= 3:
                            mm = mates[okm]
                            cx = X[w0:w0 + W][:, mm].astype(np.float64).mean(1)
                            cy = Y[w0:w0 + W][:, mm].astype(np.float64).mean(1)
                            off = p0 - np.array([cx[h0], cy[h0]])
                            preds["team_centroid_offset"] = np.stack([cx[tg], cy[tg]], 1) + off
                    fmid = w0 + HIST + G // 2
                    tp = ip_type[fmid] if ip_team[fmid] == team[p] else oop_type[fmid]
                    tp = ("ip:" if ip_team[fmid] == team[p] else "oop:") + tp if tp else ""
                    spd0 = float(np.hypot(*v))
                    for name, pr in preds.items():
                        e = np.hypot(*(pr - truth).T)
                        out.append((role[p], G, name, tp, spd0, float(e[-1]), float(e.mean()), float(e.max())))
    return pd.DataFrame(out, columns=["role", "G", "method", "team_phase", "speed_pre", "err_end", "err_mean", "err_max"])


# --------------------------------------------------------------------------- (c) formation
def ptp_nan(a):
    return np.nanmax(a, 1) - np.nanmin(a, 1)


def formation_frames(g, oop_type, s_att, ip_team, step=5):
    """Per sub-sampled frame (defending team): shape metrics from all players vs detected-only."""
    X, Y, D, present = g["X"].astype(np.float64), g["Y"].astype(np.float64), g["D"], g["present"]
    team, role = g["team"], g["role"]
    L = g["match"]["pitch_length"] / 2
    ages = ffill_last_det(D)
    teams = np.unique(team)
    rows = []
    fr_all = np.flatnonzero(present & (oop_type != "") & (np.arange(len(present)) % step == 0))
    for tid in teams:
        # frames in which tid is the defending team
        fr = fr_all[ip_team[fr_all] != tid]
        fr = fr[ip_team[fr] != 0]
        if not len(fr):
            continue
        C = np.flatnonzero(team == tid)
        xd, yd, dd, ag = X[fr][:, C], Y[fr][:, C], D[fr][:, C], ages[fr][:, C]
        rc = role[C]
        s = s_att[fr][:, None].astype(np.float64)
        depth = L - s * xd  # distance from own goal line (defending team's goal is where the attackers attack)
        onp = ~np.isnan(xd)
        masks = {k: (rc == k)[None, :] & onp for k in ("GK", "defender", "mid_att")}
        out_m = masks["defender"] | masks["mid_att"]
        det_out = out_m & dd
        n_out_det = det_out.sum(1)
        n_def = masks["defender"].sum(1)
        n_def_det = (masks["defender"] & dd).sum(1)
        age_def = np.where(masks["defender"], ag, -1)
        max_age_def = age_def.max(1)
        mean_age_def = np.where(n_def > 0, (np.where(masks["defender"], ag, 0)).sum(1) / np.maximum(n_def, 1), np.nan)

        def nanwhere(a, m):
            return np.where(m, a, np.nan)

        with np.errstate(all="ignore"):
            res = dict(
                match_frame=fr + g["fmin"], team_id=tid, phase=oop_type[fr], n_def=n_def, n_def_det=n_def_det,
                n_out_det=n_out_det, max_age_def=max_age_def, mean_age_def=mean_age_def,
                width_all=ptp_nan(nanwhere(yd, out_m)), length_all=ptp_nan(nanwhere(xd, out_m)),
                width_all_gk=ptp_nan(nanwhere(yd, out_m | masks["GK"])),
                length_all_gk=ptp_nan(nanwhere(xd, out_m | masks["GK"])),
                width_det=np.where(n_out_det >= 6, ptp_nan(nanwhere(yd, det_out)), np.nan),
                length_det=np.where(n_out_det >= 6, ptp_nan(nanwhere(xd, det_out)), np.nan),
                dl_height_all=np.nanmean(nanwhere(depth, masks["defender"]), 1),
                dl_height_det=np.where(n_def_det >= 2, np.nanmean(nanwhere(depth, masks["defender"] & dd), 1), np.nan),
                dl_spread_all=ptp_nan(nanwhere(yd, masks["defender"])),
                dl_spread_det=np.where(n_def_det >= 3, ptp_nan(nanwhere(yd, masks["defender"] & dd)), np.nan),
                ml_height_det=np.where((masks["mid_att"] & dd).sum(1) >= 3,
                                       np.nanmean(nanwhere(depth, masks["mid_att"] & dd), 1), np.nan),
                dl_height_ext_only=np.where((masks["defender"] & ~dd).sum(1) >= 1,
                                            np.nanmean(nanwhere(depth, masks["defender"] & ~dd), 1), np.nan),
            )
        rows.append(pd.DataFrame(res))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def phase_agreement(g, ph, oop_type, s_att, ip_team):
    """SkillCorner team_out_of_possession_width/length_{start,end} vs our versions at the boundary frames."""
    X, Y, D, present = g["X"].astype(np.float64), g["Y"].astype(np.float64), g["D"], g["present"]
    team, role = g["team"], g["role"]
    fmin, F = g["fmin"], len(present)
    tids = list(np.unique(team))
    rows = []
    ages = ffill_last_det(D)
    for r in ph.itertuples():
        defender_team = [t for t in tids if t != r.team_in_possession_id]
        if len(defender_team) != 1:
            continue
        tid = defender_team[0]
        C = np.flatnonzero(team == tid)
        for b, fcol in (("start", r.frame_start), ("end", r.frame_end)):
            f0 = int(fcol) - fmin
            cand = [f0 + k for k in (0, 1, -1, 2, -2, 3, -3) if 0 <= f0 + k < F and present[f0 + k]]
            if not cand:
                continue
            f = cand[0]
            x, y, d, ag = X[f, C], Y[f, C], D[f, C], ages[f, C]
            rc = role[C]
            onp = ~np.isnan(x)
            out_m = onp & ((rc == "defender") | (rc == "mid_att"))
            gk_m = onp & (rc == "GK")
            det_out = out_m & d
            if out_m.sum() < 8:
                continue
            row = dict(phase=r.team_out_of_possession_phase_type, boundary=b, shift=f - f0,
                       n_out_det=int(det_out.sum()), n_def_det=int((onp & (rc == "defender") & d).sum()),
                       max_age_def=int(ag[onp & (rc == "defender")].max()) if (onp & (rc == "defender")).any() else -1,
                       sc_width=getattr(r, f"team_out_of_possession_width_{b}"),
                       sc_length=getattr(r, f"team_out_of_possession_length_{b}"))
            row.update(
                w_all=np.ptp(y[out_m]), l_all=np.ptp(x[out_m]),
                w_all_gk=np.ptp(y[out_m | gk_m]), l_all_gk=np.ptp(x[out_m | gk_m]),
                w_det=np.ptp(y[det_out]) if det_out.sum() >= 6 else np.nan,
                l_det=np.ptp(x[det_out]) if det_out.sum() >= 6 else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- (d) pose anchor
_FR = re.compile(rb'"frame":\s*(\d+)')


def pose_anchor(mid, g):
    path = pose_path(mid)
    if not path.exists():
        return pd.DataFrame()
    fmin, F = g["fmin"], len(g["present"])
    pidx = {int(p): i for i, p in enumerate(g["pid"])}
    ages = ffill_last_det(g["D"])
    rows = []
    with zipfile.ZipFile(path) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as fh:
            for line in fh:
                mm = _FR.search(line[:200])
                if not mm:
                    continue
                pf = int(mm.group(1))
                if pf % 5:
                    continue
                tf = pf * 2 // 5
                fi = tf - fmin
                if fi < 0 or fi >= F or not g["present"][fi]:
                    continue
                rec = json.loads(line)
                for p in rec["player_data"]:
                    i = pidx.get(p["player_id"])
                    if i is None:
                        continue
                    j = p.get("joints")
                    has = bool(j) and any(v is not None for v in j.values())
                    r = dict(role=g["role"][i], trk_det=bool(g["D"][fi, i]), age=int(ages[fi, i]),
                             pose_flag_det=bool(p.get("is_detected")), has_joints=has, d_pose_xy=np.nan,
                             d_ankle=np.nan, d_hip=np.nan)
                    r["d_pose_xy"] = float(np.hypot(p["x"] - g["X"][fi, i], p["y"] - g["Y"][fi, i]))
                    if has:
                        pts = [j[k]["xyz"][:2] for k in ("lAnkle", "rAnkle") if j.get(k)]
                        if pts:
                            a = np.mean(pts, 0)
                            r["d_ankle"] = float(np.hypot(a[0] - g["X"][fi, i], a[1] - g["Y"][fi, i]))
                        if j.get("midHip"):
                            h = j["midHip"]["xyz"]
                            r["d_hip"] = float(np.hypot(h[0] - g["X"][fi, i], h[1] - g["Y"][fi, i]))
                    rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- worker
def run_match(args):
    mid, do_pose = args
    t0 = time.time()
    g = build_grids(mid)
    rng = np.random.default_rng(mid)
    ph, oop_type, ip_type, s_att, ip_team = phase_frame_arrays(mid, g)
    gdf, rdf, odf = gap_test(g)
    sw, n_pairs = swap_test(g)
    sw.attrs['n_pairs'] = n_pairs
    swdf = pd.DataFrame([dict(n_det_det_steps=n_pairs, n_teleports_gt12=len(sw), n_swaps=int(sw.is_swap.sum()),
                              n_swaps_same_team=int((sw.same_team == True).sum()), n_swaps_opp=int((sw.same_team == False).sum()),
                              max_speed=float(sw.speed.max()) if len(sw) else 0.0)])
    mdf = mask_test(g, ip_type, oop_type, ip_team, rng)
    ff = formation_frames(g, oop_type, s_att, ip_team)
    ag = phase_agreement(g, ph, oop_type, s_att, ip_team)
    pose = pose_anchor(mid, g) if (do_pose and mid in POSE_MATCHES) else pd.DataFrame()
    # frame-level survival base (every frame, defending team) is derived from ff (every 5th frame)
    for df in (gdf, rdf, mdf, ff, ag, pose, odf, swdf):
        if len(df):
            df.insert(0, "match_id", mid)
    return mid, gdf, rdf, mdf, ff, ag, pose, odf, swdf, time.time() - t0


# --------------------------------------------------------------------------- aggregation
def q(s, p):
    return float(np.nanpercentile(s, p)) if len(s) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", nargs="*", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-pose", action="store_true")
    a = ap.parse_args()
    mids = a.matches or loaders.match_ids()
    OUTPUT_DIR.mkdir(exist_ok=True)
    res = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for out in ex.map(run_match, [(m, not a.no_pose) for m in mids]):
            print(f"match {out[0]} done in {out[-1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)
            res.append(out)
    cat = lambda i: pd.concat([r[i] for r in res if len(r[i])], ignore_index=True) if any(len(r[i]) for r in res) else pd.DataFrame()
    gdf, rdf, mdf, ff, ag, pose, odf, swdf = (cat(i) for i in range(1, 9))
    O = OUTPUT_DIR

    # ---- (a)
    gdf["bucket"] = gdf.span.map(bucket)
    order = [f"{lo}-{hi}" for lo, hi in GAP_BUCKETS]

    def gsum(df, keys):
        r = df.groupby(keys).apply(lambda d: pd.Series({
            "n_gaps": len(d), "dev_interp_mean_med": q(d.dev_interp_mean, 50), "dev_interp_mean_p90": q(d.dev_interp_mean, 90),
            "dev_interp_max_med": q(d.dev_interp_max, 50), "dev_interp_max_p90": q(d.dev_interp_max, 90),
            "dev_hold_mean_med": q(d.dev_hold_mean, 50), "dev_cv_mean_med": q(d.dev_cv_mean, 50),
            "endpoint_dist_med": q(d.endpoint_dist, 50), "interp_speed_med": q(d.interp_speed, 50),
            "interp_speed_gt12_pct": 100 * (d.interp_speed > SPEED_LIM).mean(),
            "max_step_speed_med": q(d.max_step_speed, 50), "max_step_speed_p90": q(d.max_step_speed, 90),
            "gaps_with_step_gt12_pct": 100 * (d.n_steps_gt12 > 0).mean(),
            "entry_speed_med": q(d.entry_speed, 50), "entry_speed_p90": q(d.entry_speed, 90),
            "exit_speed_med": q(d.exit_speed, 50), "exit_speed_p90": q(d.exit_speed, 90),
            "exit_gt12_pct": 100 * (d.exit_speed > SPEED_LIM).mean(),
            "frozen_frac_mean": float(np.nanmean(d.frozen_frac)) if d.frozen_frac.notna().any() else np.nan,
            "gaps_fully_frozen_pct": 100 * (d.frozen_frac >= 0.99).mean(),
            "path_ratio_med": q(d.path_ratio, 50)}), include_groups=False)
        return r.reset_index()
    gs = gsum(gdf, "bucket")
    gs["bucket"] = pd.Categorical(gs.bucket, order + [">300"], ordered=True)
    gs.sort_values("bucket").to_csv(O / "gap_summary_by_len.csv", index=False)
    gsum(gdf, ["role", "bucket"]).to_csv(O / "gap_summary_by_role_len.csv", index=False)
    if len(rdf):
        rdf.groupby(["pair", "role"]).speed.apply(lambda s: pd.Series({
            "n": len(s), "median": q(s, 50), "p90": q(s, 90), "p99": q(s, 99), "p999": q(s, 99.9),
            "gt12_pct": 100 * (s > SPEED_LIM).mean(), "zero_move_pct": 100 * (s < 0.2).mean()})).unstack().to_csv(O / "speed_reference.csv")
    tot = gdf.n_ext_rows.sum() + odf.n_ext_rows.sum()
    share = [dict(category=f"bracketed gap {b}", n_runs=int((gdf.bucket == b).sum()),
                  ext_rows=int(gdf.n_ext_rows[gdf.bucket == b].sum()),
                  pct_of_all_ext_rows=100 * gdf.n_ext_rows[gdf.bucket == b].sum() / tot) for b in order]
    for c, d in odf.groupby("category"):
        share.append(dict(category=c, n_runs=len(d), ext_rows=int(d.n_ext_rows.sum()), pct_of_all_ext_rows=100 * d.n_ext_rows.sum() / tot,
                          frozen_frac_mean=float(d.frozen_frac.mean()), max_step_speed_p90=q(d.max_step_speed, 90)))
    share = pd.DataFrame(share)
    share["cum_pct_bracketed"] = share.pct_of_all_ext_rows.where(share.category.str.startswith("bracketed gap")).cumsum()
    share.to_csv(O / "extrapolated_rows_by_gap_category.csv", index=False)
    print(share.round(2).to_string())
    swdf.to_csv(O / "identity_swap_check_per_match.csv", index=False)
    print("\nidentity check (det->det steps >12 m/s):", swdf.drop(columns="match_id").sum().to_dict())
    print("\n(a) gaps by length\n",gs.sort_values("bucket")[["bucket", "n_gaps", "dev_interp_mean_med", "dev_interp_mean_p90",
          "dev_hold_mean_med", "dev_cv_mean_med", "max_step_speed_p90", "exit_speed_p90", "frozen_frac_mean", "gaps_with_step_gt12_pct"]].to_string())

    # ---- (b)
    mdf["bucket"] = mdf.G
    keys = ["G", "method"]
    f = lambda d: pd.Series({"n": len(d), "end_med": q(d.err_end, 50), "end_p90": q(d.err_end, 90),
                             "mean_med": q(d.err_mean, 50), "mean_p90": q(d.err_mean, 90),
                             "within_3m_end_pct": 100 * (d.err_end <= 3).mean(), "within_5m_end_pct": 100 * (d.err_end <= 5).mean()})
    mdf.groupby(keys).apply(f, include_groups=False).reset_index().to_csv(O / "mask_error_by_gap_method.csv", index=False)
    mdf.groupby(["role", "G", "method"]).apply(f, include_groups=False).reset_index().to_csv(O / "mask_error_by_role_gap_method.csv", index=False)
    mdf["phase_group"] = mdf.team_phase
    mdf[mdf.G.isin([10, 30])].groupby(["team_phase", "G", "method"]).apply(f, include_groups=False).reset_index() \
        .to_csv(O / "mask_error_by_phase_gap_method.csv", index=False)
    print("\n(b) masking error (median / p90 of mean error over the gap, metres) by G, method")
    print(mdf.groupby(["G", "method"]).apply(f, include_groups=False).reset_index().pivot(index="G", columns="method", values="mean_med").round(2).to_string())
    print(mdf.groupby(["G", "method"]).apply(f, include_groups=False).reset_index().pivot(index="G", columns="method", values="mean_p90").round(2).to_string())

    # ---- (c) agreement with phases_of_play
    if len(ag):
        pairs = [("width", "w_all", "all outfield (excl GK), all 22"), ("width", "w_all_gk", "all incl GK"),
                 ("width", "w_det", "detected outfield only (>=6)"),
                 ("length", "l_all", "all outfield (excl GK), all 22"), ("length", "l_all_gk", "all incl GK"),
                 ("length", "l_det", "detected outfield only (>=6)")]
        rows = []
        ag["n_det_bucket"] = pd.cut(ag.n_out_det, [-1, 3, 5, 7, 9, 10], labels=["0-3", "4-5", "6-7", "8-9", "10"])
        ag["age_bucket"] = pd.cut(ag.max_age_def, [-2, 0, 10, 30, 100, 10**7], labels=["0 (all det)", "1-10", "11-30", "31-100", ">100"])
        for grp in ("phase", "n_det_bucket", "age_bucket", None):
            for metric, col, lab in pairs:
                sc = ag["sc_" + metric]
                gdf_ = ag.groupby(grp, observed=True) if grp else [("ALL", ag)]
                for k, d in gdf_:
                    dd = d[[col, "sc_" + metric]].dropna()
                    if len(dd) < 10:
                        continue
                    diff = dd[col] - dd["sc_" + metric]
                    rows.append(dict(group_by=grp or "all", group=k, metric=metric, variant=lab, n=len(dd),
                                     median_signed_diff=diff.median(), mae=diff.abs().mean(), median_abs=diff.abs().median(),
                                     p90_abs=q(diff.abs(), 90), corr=float(np.corrcoef(dd[col], dd["sc_" + metric])[0, 1]),
                                     within_2m_pct=100 * (diff.abs() <= 2).mean()))
        pd.DataFrame(rows).to_csv(O / "formation_agreement_with_skillcorner.csv", index=False)
        print("\n(c) agreement with SC phases columns (all phases)")
        print(pd.DataFrame(rows).query("group_by=='all'")[["metric", "variant", "n", "median_signed_diff", "median_abs", "p90_abs", "corr"]].round(2).to_string())

    if len(ff):
        ff["n_ext_def"] = (ff.n_def - ff.n_def_det)
        ff["gap_dl_ml"] = ff.dl_height_all - ff.ml_height_det
        both = lambda a, b: (ff[a] - ff[b]).dropna()
        rows = []
        for ph, d in list(ff.groupby("phase")) + [("ALL", ff)]:
            r = dict(phase=ph, n_frames=len(d))
            for nm in ("width", "length", "dl_height", "dl_spread"):
                for v in ("all", "det"):
                    s = d[f"{nm}_{v}"]
                    r[f"{nm}_{v}_median"], r[f"{nm}_{v}_p10"], r[f"{nm}_{v}_p90"] = q(s, 50), q(s, 10), q(s, 90)
                    r[f"{nm}_{v}_valid_pct"] = 100 * s.notna().mean()
                pd_ = (d[f"{nm}_all"] - d[f"{nm}_det"]).dropna()
                r[f"{nm}_all_minus_det_median"], r[f"{nm}_all_minus_det_p90abs"] = q(pd_, 50), q(pd_.abs(), 90)
            rows.append(r)
        pd.DataFrame(rows).to_csv(O / "formation_shape_all_vs_detected_by_phase.csv", index=False)
        rows = []
        for k, d in ff.groupby("n_ext_def"):
            rows.append(dict(n_extrapolated_defenders=k, n_frames=len(d), dl_spread_median=q(d.dl_spread_all, 50),
                             dl_spread_p90=q(d.dl_spread_all, 90), dl_height_median=q(d.dl_height_all, 50),
                             dl_minus_midline_median=q(d.gap_dl_ml, 50), dl_in_front_of_mids_pct=100 * (d.gap_dl_ml > 0).mean(),
                             width_median=q(d.width_all, 50), length_median=q(d.length_all, 50)))
        pd.DataFrame(rows).to_csv(O / "formation_by_n_extrapolated_defenders.csv", index=False)
        print("\n(c) by n extrapolated defenders\n", pd.DataFrame(rows).round(2).to_string())

        # ---- (e) filter survival
        d0 = ff
        filters = {
            "none (all defending-team frames, non-empty)": np.ones(len(d0), bool),
            ">=2 defenders detected": d0.n_def_det >= 2, ">=3 defenders detected": d0.n_def_det >= 3,
            "all 4+ defenders detected (n_def_det==n_def)": d0.n_def_det == d0.n_def,
            "all defenders detected within last 10 frames (1s)": d0.max_age_def <= 10,
            "all defenders detected within last 30 frames (3s)": d0.max_age_def <= 30,
            "all defenders detected within last 50 frames (5s)": d0.max_age_def <= 50,
            ">=6 outfield detected": d0.n_out_det >= 6, ">=8 outfield detected": d0.n_out_det >= 8,
            ">=3 def detected AND >=6 outfield detected": (d0.n_def_det >= 3) & (d0.n_out_det >= 6),
            "max defender age <=30 AND >=6 outfield detected": (d0.max_age_def <= 30) & (d0.n_out_det >= 6),
        }
        rows = []
        for nm, mk in filters.items():
            mk = np.asarray(mk)
            r = dict(filter=nm, overall_pct=100 * mk.mean(), n_frames_sampled=int(mk.sum()))
            for ph, idx in d0.groupby("phase").groups.items():
                r[ph] = 100 * mk[d0.index.get_indexer(idx)].mean()
            rows.append(r)
        sv = pd.DataFrame(rows)
        sv.to_csv(O / "filter_survival.csv", index=False)
        print("\n(e) survival % of defending-team frames (every 5th frame in OOP phases)\n", sv.round(1).to_string())

    # ---- (d)
    if len(pose):
        pose["age_b"] = pd.cut(pose.age, [-1, 0, 10, 30, 100, 10**7], labels=["detected", "1-10", "11-30", "31-100", ">100"])
        cov = pose.groupby(["trk_det"]).agg(n=("has_joints", "size"), joints_pct=("has_joints", lambda s: 100 * s.mean()),
                                            pose_flag_det_pct=("pose_flag_det", lambda s: 100 * s.mean()),
                                            d_pose_xy_med=("d_pose_xy", "median")).reset_index()
        cov.to_csv(O / "pose_anchor_coverage.csv", index=False)
        pa = pose[pose.has_joints].groupby(["trk_det", "age_b"], observed=True).agg(
            n=("d_ankle", "size"), d_ankle_med=("d_ankle", "median"), d_ankle_p90=("d_ankle", lambda s: q(s, 90)),
            d_hip_med=("d_hip", "median"), d_hip_p90=("d_hip", lambda s: q(s, 90))).reset_index()
        pa.to_csv(O / "pose_anchor_distance_vs_tracking.csv", index=False)
        print("\n(d) pose coverage\n", cov.round(2).to_string(), "\n", pa.round(2).to_string())
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
