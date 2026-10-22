"""Analyse the compact pose dump made by pose_extract.py (coverage x phase/role, orientation signals,
joint quality, alignment vs tracking, defensive sample sizes). Writes outputs/pose_*.csv and prints a log.
Usage: python -I pose_analyze.py [match_id ...]
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
from pathlib import Path
import numpy as np, pandas as pd
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analytics_cup.config import OUTPUT_DIR  # noqa
from analytics_cup.loaders import load_match, load_phases, load_tracking  # noqa

from analytics_cup.config import POSE_DERIVED_DIR as DER  # noqa: E402
S = dict(nose=0, neck=1, lEye=2, rEye=3, lEar=4, rEar=5, lSh=6, rSh=7, mid=8, lHip=9, rHip=10, lKn=11, rKn=12, lAnk=13, rAnk=14)
OUT = []


def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


def wrap(d): return (d + 180) % 360 - 180


def ang(fx, fy): return np.degrees(np.arctan2(fy, fx))


def fwd_from_pair(L, R):  # same convention as opendata pose_orientation.py: forward = (L->R) rotated +90deg
    return -(R[:, 1] - L[:, 1]), R[:, 0] - L[:, 0]


def circ_stats(d):
    d = d[np.isfinite(d)]
    if len(d) == 0: return {}
    a = np.abs(d)
    return dict(n=len(d), med_abs=np.median(a), p90_abs=np.percentile(a, 90), lt30=(a < 30).mean(), lt60=(a < 60).mean(),
                gt120=(a > 120).mean(), bias=np.degrees(np.angle(np.mean(np.exp(1j * np.radians(d))))))


def analyse(mid):
    z = np.load(DER / f"pose_{mid}.npz")
    match = load_match(mid); phases = load_phases(mid)
    pl = pd.DataFrame([{"pid": p["id"], "team": p["team_id"], "grp": p["player_role"]["position_group"], "role": p["player_role"]["acronym"],
                       "sf": ((p.get("playing_time") or {}).get("total") or {}).get("start_frame"), "ef": ((p.get("playing_time") or {}).get("total") or {}).get("end_frame")} for p in match["players"]])
    pl["sf"] = pl.sf.fillna(1e9); pl["ef"] = pl.ef.fillna(-1)
    pf = pd.DataFrame({k: z["pf_" + k] for k in ["frame", "pid", "x", "y", "det", "jrow"]})
    pf = pf.merge(pl, on="pid", how="left")
    pf["hasj"] = pf.jrow >= 0
    P(f"\n===== MATCH {mid}: player-frames {len(pf):,}, with joints {pf.hasj.mean():.3%}, unknown pid rows {pf.team.isna().sum()}")
    pf["grp2"] = np.where(pf.role == "GK", "GK", pf.grp)
    # ---- phase annotation at exact tracking frames (pose frame % 5 == 0 -> tracking frame = f/2.5, even)
    ex = pf[pf.frame % 5 == 0].copy(); ex["tf"] = (ex.frame / 2.5).astype(int)
    n_tf = int(phases.frame_end.max()) + 2
    pidx = np.full(n_tf, -1, np.int32)
    for i, r in phases.iterrows(): pidx[r.frame_start:r.frame_end + 1] = i   # later phase wins on shared boundary
    ex = ex[ex.tf < n_tf]; ex["ph"] = pidx[ex.tf.values]; ex = ex[ex.ph >= 0].copy()
    ex["poss_team"] = phases.team_in_possession_id.reindex(ex.ph).values
    ex["side"] = np.where(ex.team == ex.poss_team, "attacking", "defending")
    ex["out_type"] = phases.team_out_of_possession_phase_type.reindex(ex.ph).values
    ex["att_side"] = phases.attacking_side.reindex(ex.ph).values
    # ---- is attacking_side consistent with raw x? (mean x poss team - mean x def team) per phase
    g = ex[ex.det == 1].groupby(["ph", "side"]).x.mean().unstack()
    g["d"] = g.attacking - g.defending
    g["att_side"] = phases.attacking_side.reindex(g.index).values; g["period"] = phases.period.reindex(g.index).values
    chk = g.groupby(["period", "att_side"]).d.agg(["count", "median", lambda s: (s > 0).mean()]); chk.columns = ["n_phases", "median_dx_att_minus_def", "frac_att_has_larger_x"]
    P("attacking_side vs RAW x (possessing team's mean x minus defending team's mean x, per phase):\n" + chk.round(2).to_string())
    ex["on_pitch"] = (ex.tf >= ex.sf) & (ex.tf <= ex.ef)
    ex["dirx"] = np.where(ex.att_side == "left_to_right", 1.0, -1.0)   # verified above: attackers move toward +x when left_to_right (raw x)
    ex["depth_from_own_goal"] = np.where(ex.side == "defending", 52.5 - ex.dirx * ex.x, 52.5 + ex.dirx * ex.x)  # defenders' own goal is at +x*dirx
    # ---- coverage over ALL ON-PITCH players (detected or not): this is the number that matters for sample sizes
    op = ex[ex.on_pitch].copy(); op["dband"] = pd.cut(op.depth_from_own_goal, [-20, 20, 40, 60, 80, 120]).astype(str)
    def cov_op(keys):
        t = op.groupby(keys, observed=True).agg(n_onpitch=("hasj", "size"), n_detected=("det", "sum"), n_joints=("hasj", "sum")).reset_index()
        t["pct_with_joints"] = (100 * t.n_joints / t.n_onpitch).round(1); t.insert(0, "match_id", mid); return t
    o1 = cov_op(["side", "grp2"]); o2 = cov_op(["side", "out_type"]); o3 = cov_op(["side", "dband"]); o4 = cov_op(["side", "grp2", "dband"])
    P("ON-PITCH players (detected or not) with pose, by side x role:\n" + o1.to_string(index=False))
    P("ON-PITCH players with pose, by side x out-of-possession phase type:\n" + o2.to_string(index=False))
    P("ON-PITCH players with pose, by side x distance from OWN goal line (m; for attacking side = distance from their own goal too, via -dirx):\n" + o3.to_string(index=False))
    P("defending Central Defender/Full Back by distance from own goal:\n" + o4[o4.grp2.isin(["Central Defender", "Full Back"]) & (o4.side == "defending")].to_string(index=False))
    for nm, c in [("onpitch_by_role", o1), ("onpitch_by_phase", o2), ("onpitch_by_depth", o3), ("onpitch_by_role_depth", o4)]: c.to_csv(OUTPUT_DIR / f"pose_cov_{nm}_{mid}.csv", index=False)
    # ---- coverage tables (detected players only, exact frames)
    d = ex[ex.det == 1].copy()
    def cov(keys):
        t = d.groupby(keys, observed=True).agg(n_det=("hasj", "size"), n_joints=("hasj", "sum")).reset_index()
        t["pct_with_joints"] = (100 * t.n_joints / t.n_det).round(1); t.insert(0, "match_id", mid); return t
    d["yband"] = pd.cut(d.y, [-40, -20, -10, 0, 10, 20, 40], labels=["y<-20", "-20..-10", "-10..0", "0..10", "10..20", ">20"])
    d["xband"] = pd.cut(d.x, [-60, -35, -17.5, 0, 17.5, 35, 60]).astype(str)
    c1 = cov(["side", "grp2"]); c2 = cov(["side", "out_type"]); c3 = cov(["side", "grp2", "out_type"]); c4 = cov(["side", "yband"]); c5 = cov(["side", "xband"])
    P("pose coverage of DETECTED players by side x role:\n" + c1.to_string(index=False)); P("by side x out-of-possession phase type:\n" + c2.to_string(index=False))
    P("by side x pitch y (raw):\n" + c4.to_string(index=False)); P("by side x pitch x (raw):\n" + c5.to_string(index=False))
    # ---- camera: apex estimate and view polygon
    C = z["f_corners"]; fr_f = z["f_frame"]
    TL, BL, BR, TR = C[:, 0:2], C[:, 2:4], C[:, 4:6], C[:, 6:8]
    def inter(p1, p2, p3, p4):
        d1, d2 = p2 - p1, p4 - p3; den = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        t = ((p3[:, 0] - p1[:, 0]) * d2[:, 1] - (p3[:, 1] - p1[:, 1]) * d2[:, 0]) / den
        return p1 + t[:, None] * d1
    with np.errstate(all="ignore"): apex = inter(BL, TL, BR, TR)
    ok = np.isfinite(apex).all(1) & (np.abs(apex) < 300).all(1)
    ap = np.median(apex[ok], 0); apq = np.percentile(apex[ok], [10, 90], 0)
    P(f"camera apex (intersection of image side edges on ground): median {ap.round(1)}, p10/p90 x {apq[:,0].round(1)}, y {apq[:,1].round(1)}, valid frames {ok.mean():.1%}")
    P("median view corners: TL %s BL %s BR %s TR %s" % tuple(np.nanmedian(c, 0).round(1) for c in (TL, BL, BR, TR)))
    fidx = {f: i for i, f in enumerate(fr_f)}
    s1 = pf[(pf.frame % 25 == 0) & (pf.det == 1)]
    inside = np.zeros(len(s1), bool); valid = np.zeros(len(s1), bool); pos_of = {ix: p for p, ix in enumerate(s1.index)}
    for f, grp in s1.groupby("frame"):
        i = fidx[f]; poly = np.array([TL[i], BL[i], BR[i], TR[i]])
        if not np.isfinite(poly).all(): continue
        m = MPath(poly).contains_points(grp[["x", "y"]].values); pos = [pos_of[k] for k in grp.index]
        inside[pos] = m; valid[pos] = True
    s1 = s1[valid]; inside = inside[valid]
    t = pd.DataFrame({"inside_view": inside, "hasj": s1.hasj.values}).groupby("inside_view").hasj.agg(["size", "mean"])
    P("detected players: pose present vs inside camera-view polygon (1 Hz sample):\n" + t.round(3).to_string())
    pd.DataFrame({"match_id": mid, "inside_view": t.index, "n": t["size"].values, "pct_with_joints": (100 * t["mean"]).values.round(1)}).to_csv(OUTPUT_DIR / f"pose_inview_{mid}.csv", index=False)
    # ---- joint-level arrays aligned with sorted pfj
    pfj = pf[pf.hasj].reset_index(drop=True); J = z["J"]; JE = z["JE"]
    assert len(pfj) == len(J)
    order = np.lexsort((pfj.frame.values, pfj.pid.values)); pfj = pfj.iloc[order].reset_index(drop=True); J = J[order]; JE = JE[order]; JEm = z["JE_mean_all"][order]
    xy = lambda k: J[:, S[k], :2].astype(np.float64)
    dist_cam = np.hypot(pfj.x.values - ap[0], pfj.y.values - ap[1])
    # ---- (c) joint quality
    names = list(z["all_joints"]); h = z["err_hist"].astype(float); cdf = np.cumsum(h, 1) / h.sum(1, keepdims=True)
    q = lambda p: (np.argmax(cdf >= p, 1) + 0.5) / 4
    jq = pd.DataFrame({"match_id": mid, "joint": names, "n": h.sum(1).astype(int), "p10": q(.1), "median": q(.5), "p90": q(.9),
                       "mean": (h * (np.arange(h.shape[1]) + .5) / 4).sum(1) / h.sum(1)}).round(2)
    jq.to_csv(OUTPUT_DIR / f"pose_joint_error_{mid}.csv", index=False)
    P("p90_mae_cm per joint (distribution of the predicted-error field over all joint observations):\n" + jq.sort_values("median").to_string(index=False))
    P(f"mean-over-29-joints predicted error per player-frame: median {np.nanmedian(JEm):.1f}, p90 {np.nanpercentile(JEm, 90):.1f}")
    bins = [0, 20, 30, 40, 50, 60, 80, 120]; db = pd.cut(dist_cam, bins)
    dq = pd.DataFrame({"dist": db, "e_all": JEm, "e_ank": np.nanmean(JE[:, [S["lAnk"], S["rAnk"]]], 1), "e_sh": np.nanmean(JE[:, [S["lSh"], S["rSh"]]], 1),
                       "e_head": np.nanmean(JE[:, [S["nose"], S["lEar"], S["rEar"]]], 1)}).groupby("dist", observed=True).agg(n=("e_all", "size"), e_all=("e_all", "median"), e_ank=("e_ank", "median"), e_sh=("e_sh", "median"), e_head=("e_head", "median")).round(2)
    dq.insert(0, "match_id", mid); dq.to_csv(OUTPUT_DIR / f"pose_error_by_cam_dist_{mid}.csv"); P("predicted error (median, cm) vs distance (m) to estimated camera apex:\n" + dq.to_string())
    zz = J[:, :, 2]; zdf = pd.DataFrame({"nose": zz[:, 0], "neck": zz[:, 1], "mid": zz[:, 8], "lKnee": zz[:, 11], "lAnk": zz[:, 13], "rAnk": zz[:, 14]})
    P("z of selected joints (m):\n" + zdf.describe(percentiles=[.05, .5, .95]).round(2).to_string())
    hgt = zz[:, 0] - np.nanmean(zz[:, [13, 14]], 1)
    P(f"nose z - mean ankle z (body height proxy): median {np.nanmedian(hgt):.2f} m, p5/p95 {np.nanpercentile(hgt,5):.2f}/{np.nanpercentile(hgt,95):.2f}")
    ankz = np.nanmean(zz[:, [13, 14]], 1)
    P("mean ankle z by camera-distance bin (median [IQR]): " + "; ".join(f"{b}: {np.nanmedian(ankz[db==b]):.2f} [{np.nanpercentile(ankz[db==b],25):.2f},{np.nanpercentile(ankz[db==b],75):.2f}]" for b in db.categories if (db == b).sum() > 1000))
    # ---- velocity from pf positions (+-5 pose frames = +-0.2 s)
    key = pf.pid.values.astype(np.int64) * 10_000_000 + pf.frame.values; o = np.argsort(key); ks = key[o]
    def lookup(shift):
        k = pfj.pid.values.astype(np.int64) * 10_000_000 + pfj.frame.values + shift; i = np.searchsorted(ks, k); i = np.clip(i, 0, len(ks) - 1)
        hit = ks[i] == k; r = o[i]
        return pf.x.values[r], pf.y.values[r], pf.det.values[r] == 1, hit
    x1, y1, d1_, h1 = lookup(5); x0, y0, d0_, h0 = lookup(-5); okv = h1 & h0 & d1_ & d0_ & (pfj.det.values == 1)
    vx = np.where(okv, (x1 - x0) / 0.4, np.nan); vy = np.where(okv, (y1 - y0) / 0.4, np.nan); spd = np.hypot(vx, vy); mdir = ang(vx, vy)
    # ---- (b) orientation signals
    sig = {}
    sig["shoulder"] = ang(*fwd_from_pair(xy("lSh"), xy("rSh"))); sig["hip"] = ang(*fwd_from_pair(xy("lHip"), xy("rHip")))
    earmid = (xy("lEar") + xy("rEar")) / 2; nose = xy("nose"); eyemid = (xy("lEye") + xy("rEye")) / 2
    sig["head_nose_minus_earmid"] = ang(*(nose - earmid).T); sig["head_earline"] = ang(*fwd_from_pair(xy("lEar"), xy("rEar")))
    sig["head_nose_minus_eyemid"] = ang(*(nose - eyemid).T)
    width = {"shoulder_width": np.hypot(*(xy("rSh") - xy("lSh")).T), "hip_width": np.hypot(*(xy("rHip") - xy("lHip")).T), "ear_width": np.hypot(*(xy("rEar") - xy("lEar")).T),
             "nose-earmid": np.hypot(*(nose - earmid).T), "nose-eyemid": np.hypot(*(nose - eyemid).T)}
    P("ground-plane segment lengths (m), median [p5,p95]: " + "; ".join(f"{k} {np.nanmedian(v):.3f} [{np.nanpercentile(v,5):.3f},{np.nanpercentile(v,95):.3f}]" for k, v in width.items()))
    errsel = {"shoulder": np.nanmax(JE[:, [6, 7]], 1), "hip": np.nanmax(JE[:, [9, 10]], 1), "head_nose_minus_earmid": np.nanmax(JE[:, [0, 4, 5]], 1),
              "head_earline": np.nanmax(JE[:, [4, 5]], 1), "head_nose_minus_eyemid": np.nanmax(JE[:, [0, 2, 3]], 1)}
    P("max predicted error (cm) of the joints behind each signal, median / p90: " + "; ".join(f"{k} {np.nanmedian(v):.1f}/{np.nanpercentile(v,90):.1f}" for k, v in errsel.items()))
    rows = []; run = (spd > 3.0); near = dist_cam < np.nanmedian(dist_cam)
    for k, a in sig.items():
        dm = wrap(a - mdir)
        for lab, msk in [("all", np.ones(len(a), bool)), ("err<=15cm", errsel[k] <= 15), ("err<=15 & near-half", (errsel[k] <= 15) & near), ("err<=15 & far-half", (errsel[k] <= 15) & ~near)]:
            m = msk & run & np.isfinite(dm); st = circ_stats(dm[m]); st.update(signal=k, subset=lab + ", speed>3m/s, vs motion dir", n_signal=int((msk & np.isfinite(a)).sum())); rows.append(st)
    bi = np.array([fidx[f] for f in pfj.frame.values]); bx = z["f_ball"][bi, 0]; by = z["f_ball"][bi, 1]
    bdir = ang(bx - pfj.x.values, by - pfj.y.values); bd = np.hypot(bx - pfj.x.values, by - pfj.y.values)
    for k in ["shoulder", "hip", "head_nose_minus_earmid"]:
        dm = wrap(sig[k] - bdir)
        for lab, msk in [("err<=15, ball<25m, speed<1.5", (errsel[k] <= 15) & (bd < 25) & (spd < 1.5)), ("err<=15, ball<25m, any speed", (errsel[k] <= 15) & (bd < 25))]:
            m = msk & np.isfinite(dm); st = circ_stats(dm[m]); st.update(signal=k, subset=lab + " vs ball dir", n_signal=int(m.sum())); rows.append(st)
    dm = wrap(mdir - bdir); m = run & (bd < 25) & np.isfinite(dm); st = circ_stats(dm[m]); st.update(signal="MOTION", subset="speed>3, ball<25m vs ball dir", n_signal=int(m.sum())); rows.append(st)
    for nm, a, b, ea, eb in [("head(nose-earmid) minus shoulder", "head_nose_minus_earmid", "shoulder", "head_nose_minus_earmid", "shoulder"),
                             ("head(earline) minus shoulder", "head_earline", "shoulder", "head_earline", "shoulder"), ("shoulder minus hip", "shoulder", "hip", "shoulder", "hip"),
                             ("head(nose-earmid) minus head(earline)", "head_nose_minus_earmid", "head_earline", "head_nose_minus_earmid", "head_earline")]:
        dm = wrap(sig[a] - sig[b]); m = (errsel[ea] <= 15) & (errsel[eb] <= 15) & np.isfinite(dm)
        st = circ_stats(dm[m]); st.update(signal=nm, subset="err<=15 both", n_signal=int(m.sum())); rows.append(st)
    ot = pd.DataFrame(rows); ot.insert(0, "match_id", mid)
    ot = ot[["match_id", "signal", "subset", "n_signal", "n", "med_abs", "p90_abs", "lt30", "lt60", "gt120", "bias"]].round(3); ot.to_csv(OUTPUT_DIR / f"pose_orientation_{mid}.csv", index=False)
    P("orientation signals vs motion / ball (deg; med_abs = median |diff|, lt30 = share <30deg, gt120 = share flipped, bias = circular mean diff):\n" + ot.to_string(index=False))
    # ---- jitter (25 fps)
    pid = pfj.pid.values; fr = pfj.frame.values
    mid_ok = np.zeros(len(pfj), bool); mid_ok[1:-1] = (pid[:-2] == pid[1:-1]) & (pid[2:] == pid[1:-1]) & (fr[:-2] == fr[1:-1] - 1) & (fr[2:] == fr[1:-1] + 1)
    jr = []
    for k in ["shoulder", "hip", "head_nose_minus_earmid", "head_earline"]:
        a = sig[k]; sd = np.full(len(a), np.nan); r_ = np.radians(a)
        sd[1:-1] = wrap(a[1:-1] - np.degrees(np.angle(np.exp(1j * r_[:-2]) + np.exp(1j * r_[2:]))))
        d1 = np.full(len(a), np.nan); d1[1:] = wrap(a[1:] - a[:-1]); m = mid_ok & (errsel[k] <= 15)
        jr.append(dict(signal=k, n=int(np.isfinite(sd[m]).sum()), med_2nd_diff=np.nanmedian(np.abs(sd[m])), p90_2nd_diff=np.nanpercentile(np.abs(sd[m]), 90),
                       med_1st_diff_per_frame=np.nanmedian(np.abs(d1[m])), p90_1st_diff=np.nanpercentile(np.abs(d1[m]), 90)))
    for nm in ["mid", "lAnk", "nose", "lSh"]:
        p = xy(nm); sd = np.full(len(p), np.nan); sd[1:-1] = np.hypot(*(p[1:-1] - (p[:-2] + p[2:]) / 2).T)
        jr.append(dict(signal=f"pos {nm} (cm)", n=int(np.isfinite(sd[mid_ok]).sum()), med_2nd_diff=np.nanmedian(sd[mid_ok]) * 100, p90_2nd_diff=np.nanpercentile(sd[mid_ok], 90) * 100))
    jt = pd.DataFrame(jr).round(2); jt.insert(0, "match_id", mid); jt.to_csv(OUTPUT_DIR / f"pose_jitter_{mid}.csv", index=False)
    P("temporal jitter at 25 fps (2nd difference; angle rows in deg, 'pos' rows in cm):\n" + jt.to_string(index=False))
    p = xy("mid"); sd = np.full(len(p), np.nan); sd[1:-1] = np.hypot(*(p[1:-1] - (p[:-2] + p[2:]) / 2).T)
    by5 = (pd.Series(sd[mid_ok]).groupby(fr[mid_ok] % 5).median() * 100).round(2)
    P("midHip 2nd-diff (cm) by pose frame mod 5: " + str(by5.to_dict()))
    same = mid_ok[1:] & (np.abs(J[1:, S["mid"], :2] - J[:-1, S["mid"], :2]).sum(1) == 0)
    P(f"consecutive pose frames with IDENTICAL midHip xy: {same.sum()} of {mid_ok.sum()}")
    brk = np.r_[True, (pid[1:] != pid[:-1]) | (fr[1:] != fr[:-1] + 1)]; rid = np.cumsum(brk); rl = np.bincount(rid)[1:]; sec = rl / 25
    P(f"continuous pose runs per player: n={len(rl)}, median {np.median(sec):.2f}s, p90 {np.percentile(sec,90):.1f}s, max {sec.max():.0f}s; share of joint-frames in runs >=2s: {rl[rl>=50].sum()/rl.sum():.1%}, >=5s: {rl[rl>=125].sum()/rl.sum():.1%}, >=10s {rl[rl>=250].sum()/rl.sum():.1%}")
    # ---- (d) alignment vs tracking jsonl and anchor choice
    _, trk = load_tracking(mid)
    idx = np.where(pfj.frame.values % 5 == 0)[0]; e = pfj.iloc[idx][["frame", "pid", "x", "y", "det"]].copy(); e["tf"] = (e.frame / 2.5).astype(int); e["i"] = idx
    e = e.merge(trk[["frame", "player_id", "x", "y", "is_detected"]].rename(columns={"frame": "tf", "player_id": "pid", "x": "tx", "y": "ty", "is_detected": "tdet"}), on=["tf", "pid"], how="left")
    hh = e.dropna(subset=["tx"])
    P(f"joint rows at exact tracking frames {len(e):,}; matched to tracking {len(hh):,}; tracking is_detected among them {hh.tdet.mean():.3%}")
    dd = np.hypot(hh.x - hh.tx, hh.y - hh.ty); P(f"pose-file player x,y vs tracking x,y at exact frames: median {dd.median()*100:.2f} cm, p99 {dd.quantile(.99)*100:.2f} cm, max {dd.max():.2f} m")
    ii = hh.i.values; tx = hh.tx.values; ty = hh.ty.values; det = hh.tdet.values.astype(bool)
    anchors = {"midHip": xy("mid")[ii], "mean_ankles": (xy("lAnk")[ii] + xy("rAnk")[ii]) / 2, "mean_hips": (xy("lHip")[ii] + xy("rHip")[ii]) / 2, "mean_15_joints_xy": np.nanmean(J[ii, :, :2].astype(np.float64), 1), "neck": xy("neck")[ii]}
    ar = []
    for nm, a in anchors.items():
        dx = a[:, 0] - tx; dy = a[:, 1] - ty; dist = np.hypot(dx, dy); m = det
        sp = spd[ii]; mv = np.isfinite(sp) & (sp > 3) & m; ux = vx[ii] / sp; uy = vy[ii] / sp
        along = dx * ux + dy * uy
        rx = tx - ap[0]; ry = ty - ap[1]; rn = np.hypot(rx, ry); radial = (dx * rx + dy * ry) / rn
        ar.append(dict(match_id=mid, anchor=nm, n=int(m.sum()), med_cm=np.nanmedian(dist[m]) * 100, p90_cm=np.nanpercentile(dist[m], 90) * 100, p99_cm=np.nanpercentile(dist[m], 99) * 100,
                       mean_dx_cm=np.nanmean(dx[m]) * 100, mean_dy_cm=np.nanmean(dy[m]) * 100, med_along_motion_cm_speed_gt3=np.nanmedian(along[mv]) * 100,
                       med_radial_from_camera_cm=np.nanmedian(radial[m]) * 100, pct_gt50cm=(dist[m] > .5).mean() * 100, pct_gt100cm=(dist[m] > 1).mean() * 100))
    at = pd.DataFrame(ar).round(2); at.to_csv(OUTPUT_DIR / f"pose_alignment_{mid}.csv", index=False); P("alignment of pose-joint anchors with tracking x,y (tracking-detected, exact frames):\n" + at.to_string(index=False))
    # ---- (e) defensive sample sizes (exact frames, defending team players with joints)
    dd_ = ex[(ex.side == "defending")]
    back = dd_.grp2.isin(["Central Defender", "Full Back"]); outf = ~dd_.grp2.isin(["GK", "Other"])
    cnt = pd.DataFrame({"ph": dd_.ph.values, "tf": dd_.tf.values, "jb": (dd_.hasj & back).values, "jo": (dd_.hasj & outf).values, "out_type": dd_.out_type.values}).groupby(["ph", "tf", "out_type"]).sum().reset_index()
    rows = []
    for ot_, gdf in cnt.groupby("out_type"):
        r = dict(match_id=mid, out_type=ot_, n_phases=gdf.ph.nunique(), frames_5hz=len(gdf), minutes=len(gdf) / 5 / 60)
        for k in (1, 2, 3, 4): r[f"pct_ge{k}_back"] = 100 * (gdf.jb >= k).mean()
        for k in (3, 5, 7): r[f"pct_ge{k}_outf"] = 100 * (gdf.jo >= k).mean()
        gp = gdf.groupby("ph").agg(f4=("jo", lambda s: (s >= 4).mean()), f3b=("jb", lambda s: (s >= 3).mean()))
        r["n_phases_half_frames_ge4_outf"] = int((gp.f4 >= .5).sum()); r["n_phases_half_frames_ge3_back"] = int((gp.f3b >= .5).sum()); rows.append(r)
    ct = pd.DataFrame(rows).round(1); ct.to_csv(OUTPUT_DIR / f"pose_defensive_sample_{mid}.csv", index=False)
    P("defending-team pose sample sizes by out-of-possession phase type (exact 5Hz-grid frames; back = Central Defender+Full Back; outf = outfield excl GK/Other):\n" + ct.to_string(index=False))
    allr = dict(match_id=mid, n_phases=cnt.ph.nunique(), frames_5hz=len(cnt), minutes=round(len(cnt) / 300, 1))
    for k in (1, 2, 3, 4): allr[f"pct_ge{k}_back"] = round(100 * (cnt.jb >= k).mean(), 1)
    for k in (3, 5, 7): allr[f"pct_ge{k}_outf"] = round(100 * (cnt.jo >= k).mean(), 1)
    P("ALL phases:", allr)
    for nm, c in [("by_role", c1), ("by_phase", c2), ("by_role_phase", c3), ("by_y", c4), ("by_x", c5)]: c.to_csv(OUTPUT_DIR / f"pose_cov_{nm}_{mid}.csv", index=False)


if __name__ == "__main__":
    ids = [int(a) for a in sys.argv[1:]] or [1925299, 1996435]
    for m in ids: analyse(m)
    (OUTPUT_DIR / "pose_analyze.log").write_text("\n".join(OUT), encoding="utf-8")
