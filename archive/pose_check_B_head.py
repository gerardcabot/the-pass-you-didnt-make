"""Check B: are eye/ear/nose keypoints usable for head yaw? Own code (not pose_analyze.py).
Reads the derived npz (verified vs raw zip in pose_check_A_coverage.py) + tracking jsonl.
Usage: python -I pose_check_B_head.py [match ...]
Outputs: outputs/pose_check_B*_<match>.csv, outputs/pose_check_B.log
Joint order in J: nose neck lEye rEye lEar rEar lShoulder rShoulder midHip lHip rHip lKnee rKnee lAnkle rAnkle
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from pose_check_common import *

NOSE, NECK, LEYE, REYE, LEAR, REAR, LSH, RSH, MID, LHIP, RHIP = range(11)
NAMES = {NOSE: "nose", LEYE: "lEye", REYE: "rEye", LEAR: "lEar", REAR: "rEar", LSH: "lShoulder", RSH: "rShoulder", LHIP: "lHip", RHIP: "rHip"}


def hz(a, b):  # horizontal (ground-plane) distance
    return np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])


def line_yaw(J, l, r):
    """left->right axis rotated +90 deg (ccw): forward direction angle; 0 = +x."""
    v = J[:, r, :2] - J[:, l, :2]
    return np.arctan2(v[:, 0], -v[:, 1])  # rot90ccw(vx,vy) = (-vy, vx)


def vec_yaw(a, b):  # direction of a - b
    d = a[:, :2] - b[:, :2]
    return np.arctan2(d[:, 1], d[:, 0])


def mid(J, i, j):
    return 0.5 * (J[:, i] + J[:, j])


def summarize(name, ang_diff, extra=None):
    ad = np.abs(np.degrees(ang_diff)); ad = ad[~np.isnan(ad)]
    ok = len(ad) > 0
    r = dict(test=name, n=len(ad), median_abs_deg=np.median(ad) if ok else np.nan,
             p25=np.percentile(ad, 25) if ok else np.nan, p75=np.percentile(ad, 75) if ok else np.nan,
             share_lt30=(ad < 30).mean() if ok else np.nan, share_gt120=(ad > 120).mean() if ok else np.nan)
    if extra: r.update(extra)
    return r


def run(mid_, log):
    P = load_pose(mid_); T = load_tracking_arrays(mid_)
    J = P["J"]; JE = P["JE"]
    jr = P["pf_jrow"] >= 0
    assert (P["pf_jrow"][jr] == np.arange(jr.sum())).all()
    jpid = P["pf_pid"][jr]; jfr = P["pf_frame"][jr]
    n = len(J); log(f"\n===== match {mid_}: {n} player-frames with joints =====")
    eyeM, earM = mid(J, LEYE, REYE), mid(J, LEAR, REAR)
    # ---------- B1 distances vs predicted joint error
    rows_ = []
    def pair2(name, A, B, ja, jb):
        h = hz(A, B); v = np.abs(A[:, 2] - B[:, 2])
        e = np.nanmedian(np.stack([JE[:, k] for k in ja + jb]))
        rows_.append(dict(match_id=mid_, pair=name, n=int(np.isfinite(h).sum()), horiz_med_cm=100 * np.nanmedian(h),
                          horiz_p10_cm=100 * np.nanpercentile(h, 10), horiz_p90_cm=100 * np.nanpercentile(h, 90),
                          vert_med_cm=100 * np.nanmedian(v), vert_p90_cm=100 * np.nanpercentile(v, 90),
                          median_p90_mae_cm_of_joints=float(e)))
    pair2("nose - eye midpoint", J[:, NOSE], eyeM, [NOSE], [LEYE, REYE])
    pair2("nose - ear midpoint", J[:, NOSE], earM, [NOSE], [LEAR, REAR])
    pair2("eye midpoint - ear midpoint", eyeM, earM, [LEYE, REYE], [LEAR, REAR])
    pair2("lEye - rEye", J[:, LEYE], J[:, REYE], [LEYE], [REYE])
    pair2("lEar - rEar", J[:, LEAR], J[:, REAR], [LEAR], [REAR])
    pair2("lShoulder - rShoulder (reference)", J[:, LSH], J[:, RSH], [LSH], [RSH])
    pair2("lHip - rHip (reference)", J[:, LHIP], J[:, RHIP], [LHIP], [RHIP])
    d1 = pd.DataFrame(rows_); d1.to_csv(OUT / f"pose_check_B1_distances_{mid_}.csv", index=False)
    log("B1 horizontal / vertical separations (cm) vs median predicted p90_mae_cm of the joints involved:\n" + d1.round(2).to_string(index=False))
    je = pd.DataFrame({NAMES[k]: [np.nanmedian(JE[:, k])] for k in NAMES}); log("median p90_mae_cm per joint (cm):\n" + je.round(2).to_string(index=False))
    # ---------- B1b empirical noise: second difference within consecutive frames (upper bound: includes real motion)
    order = np.lexsort((jfr, jpid)); sp, sf = jpid[order], jfr[order]
    ok3 = np.zeros(n, bool)
    ok3[1:-1] = (sp[1:-1] == sp[:-2]) & (sp[1:-1] == sp[2:]) & (sf[1:-1] - sf[:-2] == 1) & (sf[2:] - sf[1:-1] == 1)
    Js = J[order]
    es, ea = mid(Js, LEYE, REYE), mid(Js, LEAR, REAR)
    nz = []
    for name, vecs in {"nose - eye midpoint": Js[:, NOSE] - es, "nose - ear midpoint": Js[:, NOSE] - ea,
                       "rEye - lEye": Js[:, REYE] - Js[:, LEYE], "rEar - lEar": Js[:, REAR] - Js[:, LEAR],
                       "rShoulder - lShoulder": Js[:, RSH] - Js[:, LSH]}.items():
        d2 = (vecs[:-2, :2] - 2 * vecs[1:-1, :2] + vecs[2:, :2])[ok3[1:-1]]
        sig = 100 * np.nanmedian(np.abs(d2)) / (np.sqrt(6) * 0.6745)
        h = np.hypot(vecs[:, 0], vecs[:, 1])[1:-1][ok3[1:-1]]
        nz.append(dict(match_id=mid_, vector=name, horiz_len_med_cm=100 * np.nanmedian(h), jitter_sigma_per_component_cm=sig,
                       ratio_len_over_sigma=100 * np.nanmedian(h) / sig))
    d1b = pd.DataFrame(nz); d1b.to_csv(OUT / f"pose_check_B1b_jitter_{mid_}.csv", index=False)
    log("B1b frame-to-frame jitter of each horizontal vector (robust sigma per component from the 2nd difference at 25 fps; includes real motion, so an upper bound):\n" + d1b.round(2).to_string(index=False))

    # ---------- yaw definitions (all rows)
    Y = {"shoulder_line": line_yaw(J, LSH, RSH), "hip_line": line_yaw(J, LHIP, RHIP),
         "ear_line": line_yaw(J, LEAR, REAR), "eye_line": line_yaw(J, LEYE, REYE),
         "nose_minus_ears": vec_yaw(J[:, NOSE], earM), "nose_minus_eyes": vec_yaw(J[:, NOSE], eyeM)}
    # ---------- (iii) agreement between definitions
    ag = []
    names = list(Y)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ag.append(summarize(f"{a} vs {b}", circ_diff(Y[a], Y[b]), dict(match_id=mid_, a=a, b=b)))
    dag = pd.DataFrame(ag); dag.to_csv(OUT / f"pose_check_B3_agreement_{mid_}.csv", index=False)
    log("B3 agreement between yaw definitions (all joint rows), abs circular diff (deg):\n" + dag[["test", "n", "median_abs_deg", "p75", "share_lt30", "share_gt120"]].round(3).to_string(index=False))
    # ---------- (iv-a) geometric consistency relative to torso forward (from shoulders): independent of head joints
    f = Y["shoulder_line"]; fx, fy = np.cos(f), np.sin(f)
    fwd = lambda A: A[:, 0] * fx + A[:, 1] * fy        # coordinate along torso forward
    lat = lambda A: -A[:, 0] * fy + A[:, 1] * fx       # coordinate along torso-left (rot +90 of forward)
    sw = hz(J[:, LSH], J[:, RSH]); torso_ok = (sw > 0.15) & (sw < 0.6)
    sym = []
    def frac(name, cond):
        valid = torso_ok & ~np.isnan(cond[1]) if False else torso_ok
        c = cond[valid]
        sym.append(dict(match_id=mid_, test=name, n=int(len(c)), share_true=float(np.mean(c))))
    frac("lEye more LEFT than rEye (lateral, torso frame)", lat(J[:, LEYE]) > lat(J[:, REYE]))
    frac("lEar more LEFT than rEar", lat(J[:, LEAR]) > lat(J[:, REAR]))
    frac("lShoulder more LEFT than rShoulder (true by construction; sanity)", lat(J[:, LSH]) > lat(J[:, RSH]))
    frac("nose in FRONT of ear midpoint (torso forward)", fwd(J[:, NOSE]) > fwd(earM))
    frac("nose in FRONT of eye midpoint", fwd(J[:, NOSE]) > fwd(eyeM))
    frac("eye midpoint in FRONT of ear midpoint", fwd(eyeM) > fwd(earM))
    frac("nose in front of ears by > 3 cm", fwd(J[:, NOSE]) - fwd(earM) > 0.03)
    rng = np.random.default_rng(0); perm = rng.permutation(n)
    fxp, fyp = fx[perm], fy[perm]
    latp = lambda A: -A[:, 0] * fyp + A[:, 1] * fxp
    c = (latp(J[:, LEYE]) > latp(J[:, REYE]))[torso_ok]
    sym.append(dict(match_id=mid_, test="CONTROL: lEye left of rEye using a SHUFFLED torso frame (should be ~50%)", n=int(len(c)), share_true=float(c.mean())))
    dsym = pd.DataFrame(sym); dsym.to_csv(OUT / f"pose_check_B4_symmetry_{mid_}.csv", index=False)
    log("B4 left/right and front/back consistency relative to the shoulder-derived torso frame (rows with shoulder width 0.15-0.6 m):\n" + dsym.round(4).to_string(index=False))
    hv = []
    for nm in ("nose_minus_ears", "ear_line", "nose_minus_eyes", "eye_line"):
        hv.append(summarize(f"{nm} minus shoulder_line", circ_diff(Y[nm], f)[torso_ok], dict(match_id=mid_)))
    dhv = pd.DataFrame(hv); log("B4b head yaw minus torso (shoulder) yaw, abs deg:\n" + dhv[["test", "n", "median_abs_deg", "p75", "share_lt30", "share_gt120"]].round(3).to_string(index=False))
    dhv.to_csv(OUT / f"pose_check_B4b_head_vs_torso_{mid_}.csv", index=False)
    # ---------- (iv-b) temporal: frame-to-frame jumps within continuous runs
    tj = []
    cons = np.zeros(n, bool); cons[1:] = (sp[1:] == sp[:-1]) & (sf[1:] - sf[:-1] == 1)
    for nm, a in Y.items():
        a = a[order]; dd = np.abs(np.degrees(circ_diff(a[1:], a[:-1])))[cons[1:]]; dd = dd[~np.isnan(dd)]
        tj.append(dict(match_id=mid_, definition=nm, n_pairs=len(dd), median_step_deg=np.median(dd), p99_step_deg=np.percentile(dd, 99),
                       share_step_gt90=(dd > 90).mean(), share_step_gt150=(dd > 150).mean()))
    dtj = pd.DataFrame(tj); dtj.to_csv(OUT / f"pose_check_B5_temporal_{mid_}.csv", index=False)
    log("B5 frame-to-frame (40 ms) yaw steps within continuous runs:\n" + dtj.round(4).to_string(index=False))

    # ---------- (i)/(ii) motion and ball comparisons at exact frames (pose frame %5==0 -> even tracking frame)
    pids = np.unique(T["pid"]); col = {p: i for i, p in enumerate(pids)}
    F = int(T["frame"].max()) + 1
    X = np.full((F, len(pids)), np.nan); Yy = X.copy(); D = np.zeros((F, len(pids)), bool)
    ci = np.array([col[p] for p in T["pid"]]); X[T["frame"], ci] = T["x"]; Yy[T["frame"], ci] = T["y"]; D[T["frame"], ci] = T["det"]
    s = (jfr % 5 == 0) & np.isin(jpid, pids)
    idx = np.where(s)[0]
    tf = (jfr[idx].astype(np.int64) * 2) // 5; cc = np.array([col[p] for p in jpid[idx]])
    ok = (tf >= 2) & (tf < F - 2)
    idx, tf, cc = idx[ok], tf[ok], cc[ok]
    dets = D[tf, cc] & D[tf - 2, cc] & D[tf + 2, cc]
    idx, tf, cc = idx[dets], tf[dets], cc[dets]
    vx = (X[tf + 2, cc] - X[tf - 2, cc]) / 0.4; vy = (Yy[tf + 2, cc] - Yy[tf - 2, cc]) / 0.4
    spd = np.hypot(vx, vy); mdir = np.arctan2(vy, vx)
    px, py = X[tf, cc], Yy[tf, cc]
    ball = P["f_ball"][jfr[idx]]; bd = np.hypot(ball[:, 0] - px, ball[:, 1] - py); bdir = np.arctan2(ball[:, 1] - py, ball[:, 0] - px)
    log(f"\nmotion/ball sample: {len(idx)} player-frames (exact frames, tracking-detected at tf-2,tf,tf+2); speed>3: {(spd>3).sum()}; slow(<1.5)&ball<25m: {((spd<1.5)&(bd<25)).sum()}")
    errhead = np.nanmax(JE[idx][:, [NOSE, LEYE, REYE, LEAR, REAR]], axis=1)
    cmp_rows = []
    for gate_name, gate in (("ungated", np.ones(len(idx), bool)), ("head joints p90_mae<=10cm", errhead <= 10)):
        fast = (spd > 3) & gate; slow = (spd < 1.5) & (bd < 25) & ~np.isnan(bd) & gate
        rng = np.random.default_rng(1)
        for nm, a in Y.items():
            a_ = a[idx]
            cmp_rows.append(summarize(f"{nm} vs MOTION (speed>3)", circ_diff(a_[fast], mdir[fast]), dict(match_id=mid_, gate=gate_name, ref="motion")))
            cmp_rows.append(summarize(f"{nm} vs BALL (slow, <25m)", circ_diff(a_[slow], bdir[slow]), dict(match_id=mid_, gate=gate_name, ref="ball")))
            cmp_rows.append(summarize(f"{nm} vs SHUFFLED ball bearing (control)", circ_diff(a_[slow], rng.permutation(bdir[slow])), dict(match_id=mid_, gate=gate_name, ref="ball_shuffled")))
            cmp_rows.append(summarize(f"{nm} vs SHUFFLED motion (control)", circ_diff(a_[fast], rng.permutation(mdir[fast])), dict(match_id=mid_, gate=gate_name, ref="motion_shuffled")))
        m2 = (spd > 3) & (bd < 25) & gate
        cmp_rows.append(summarize("MOTION vs BALL bearing (speed>3, <25 m; reference)", circ_diff(mdir[m2], bdir[m2]), dict(match_id=mid_, gate=gate_name, ref="motion_vs_ball")))
    dc = pd.DataFrame(cmp_rows); dc.to_csv(OUT / f"pose_check_B2_vs_motion_ball_{mid_}.csv", index=False)
    log("B2 yaw definitions vs motion direction / ball direction (abs circular diff, deg):\n" + dc[["gate", "test", "n", "median_abs_deg", "p75", "share_lt30", "share_gt120"]].round(3).to_string(index=False))
    # paired test: does the head turn TOWARD the ball beyond what the torso does? (slow, ball < 25 m)
    slow = (spd < 1.5) & (bd < 25) & ~np.isnan(bd)
    pr = []
    sh = Y["shoulder_line"][idx][slow]; db = circ_diff(bdir[slow], sh)
    for nm in ("ear_line", "eye_line", "nose_minus_ears", "nose_minus_eyes"):
        hd = Y[nm][idx][slow]; dh = circ_diff(hd, sh)
        closer = np.abs(circ_diff(hd, bdir[slow])) < np.abs(circ_diff(sh, bdir[slow]))
        m3 = (np.abs(dh) < np.pi / 2) & (np.abs(db) < np.pi / 2)
        slope = np.polyfit(db[m3], dh[m3], 1)[0]; corr = np.corrcoef(db[m3], dh[m3])[0, 1]
        # shuffled control: pair the head-torso offset with the ball-torso offset of another row
        pp = np.random.default_rng(2).permutation(m3.sum()); corr_sh = np.corrcoef(db[m3][pp], dh[m3])[0, 1]
        pr.append(dict(match_id=mid_, head_def=nm, n=int(slow.sum()), share_head_closer_to_ball_than_shoulder=closer.mean(),
                       corr_head_minus_torso_vs_ball_minus_torso=corr, slope=slope, corr_shuffled_control=corr_sh))
    dpr = pd.DataFrame(pr); dpr.to_csv(OUT / f"pose_check_B2b_head_vs_torso_toward_ball_{mid_}.csv", index=False)
    log("B2b paired test (slow, ball<25m): is head-minus-torso explained by ball-minus-torso?\n" + dpr.round(3).to_string(index=False))
    # independence of the head definitions: correlation of their deviations from the torso (all rows with torso ok)
    dev = {nm: circ_diff(Y[nm], f)[torso_ok] for nm in ("ear_line", "eye_line", "nose_minus_ears", "nose_minus_eyes")}
    dev = {k: np.clip(v, -np.pi / 2, np.pi / 2) for k, v in dev.items()}
    dd_ = pd.DataFrame(dev).corr(); dd_.to_csv(OUT / f"pose_check_B3b_corr_head_minus_torso_{mid_}.csv")
    log("B3b correlation between head-minus-torso deviations (clipped +-90deg):\n" + dd_.round(3).to_string())
    for nm in ("shoulder_line", "ear_line", "nose_minus_ears"):
        a_ = Y[nm][idx][spd > 3]; dd = circ_diff(a_, mdir[spd > 3]); dd = dd[np.abs(dd) < np.pi / 2]
        log(f"signed circular mean bias {nm} - motion (|diff|<90deg only): {np.degrees(np.nanmean(dd)):.2f} deg")


if __name__ == "__main__":
    ids = [int(a) for a in sys.argv[1:]] or [1925299, 1996435]
    lines = []
    def log(s): print(s, flush=True); lines.append(s)
    for m in ids: run(m, log)
    (OUT / "pose_check_B.log").write_text("\n".join(lines), encoding="utf-8")
