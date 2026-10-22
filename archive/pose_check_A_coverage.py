"""Check A: reconcile pose coverage claims. Cross-tab (tracking is_detected) x (has joints) x (inside visible polygon)
on pose frames with frame % 5 == 0 (tracking frame = pose frame * 2 // 5, an even tracking frame).
Usage: python -I pose_check_A_coverage.py [match ...]   Outputs: outputs/pose_check_A_*.csv / .log
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, orjson
from pose_check_common import *


def inside_quad(px, py, C):
    """even-odd ray casting, C (n,8) = tl,bl,br,tr (x,y) pairs; vectorised. NaN corners -> False."""
    xs = np.stack([C[:, 0], C[:, 6], C[:, 4], C[:, 2]], 1)  # tl, tr, br, bl
    ys = np.stack([C[:, 1], C[:, 7], C[:, 5], C[:, 3]], 1)
    ins = np.zeros(len(px), bool)
    for i in range(4):
        j = (i + 1) % 4
        xi, yi, xj, yj = xs[:, i], ys[:, i], xs[:, j], ys[:, j]
        with np.errstate(all="ignore"):
            cross = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
        ins ^= cross
    return ins & ~np.isnan(C).any(1)


def verify_against_raw(mid, P, nlines=10000):
    """Independent re-parse of the first nlines of the raw zip vs the npz dump."""
    pf_frame = P["pf_frame"]; sel = pf_frame < nlines
    npz = pd.DataFrame(dict(frame=pf_frame[sel], pid=P["pf_pid"][sel], x=P["pf_x"][sel], y=P["pf_y"][sel],
                            det=P["pf_det"][sel], hj=P["pf_jrow"][sel] >= 0))
    rows = []
    with zipfile.ZipFile(RAW / f"{mid}.jsonl.zip") as zf, zf.open(f"{mid}.jsonl") as fh:
        for k, line in enumerate(fh):
            if k >= nlines: break
            r = orjson.loads(line)
            for p in r["player_data"] or []:
                rows.append((r["frame"], p["player_id"], p["x"], p["y"], int(bool(p["is_detected"])), bool(p["joints"])))
    raw = pd.DataFrame(rows, columns=["frame", "pid", "x", "y", "det", "hj"])
    m = raw.merge(npz, on=["frame", "pid"], suffixes=("_r", "_n"), how="outer", indicator=True)
    return dict(n_raw=len(raw), n_npz=len(npz), only_one_side=int((m["_merge"] != "both").sum()),
                det_mismatch=int((m.det_r != m.det_n).sum()), joints_mismatch=int((m.hj_r != m.hj_n).sum()),
                max_xy_diff=float(np.nanmax(np.abs(m.x_r - m.x_n))))


def run(mid, log):
    P = load_pose(mid); T = load_tracking_arrays(mid); M = load_match_json(mid)
    v = verify_against_raw(mid, P); log(f"[{mid}] raw-vs-npz first 10000 pose frames: {v}")
    # pose rows at frame%5==0
    sel = (P["pf_frame"] % 5 == 0)
    pdf = pd.DataFrame(dict(pframe=P["pf_frame"][sel], pid=P["pf_pid"][sel], px=P["pf_x"][sel], py=P["pf_y"][sel],
                            pose_det=P["pf_det"][sel].astype(bool), has_joints=P["pf_jrow"][sel] >= 0))
    pdf["tf"] = (pdf.pframe.astype(np.int64) * 2 // 5); tdf_cast = True
    tdf = pd.DataFrame(dict(tf=T["frame"].astype(np.int64), pid=T["pid"].astype(np.int64), tx=T["x"], ty=T["y"], trk_det=T["det"]))
    n_all_pose_rows = len(pdf)
    # --- reproduce the denominator of claim 1: ALL pose-file player rows (~32/frame) vs tracking status
    a = pdf.merge(tdf, on=["tf", "pid"], how="left", indicator=True)
    a["status"] = np.where(a._merge == "left_only", "not_in_tracking(off-pitch)", np.where(a.trk_det == True, "detected", "extrapolated"))
    sa = a.groupby("status").agg(n=("pid", "size"), joints=("has_joints", "sum")); sa["pct"] = 100 * sa.joints / sa.n
    sa.insert(0, "match_id", mid); sa.to_csv(OUT / f"pose_check_A_status_{mid}.csv")
    log(f"[{mid}] ALL pose-file player rows at %5==0, by tracking status:\n{sa}")
    present = set(tdf.tf.unique())
    a["trk_frame_has_players"] = a.tf.isin(present)
    sb = a[a.trk_frame_has_players].groupby("status").agg(n=("pid", "size"), joints=("has_joints", "sum")); sb["pct"] = 100 * sb.joints / sb.n
    sb.insert(0, "match_id", mid); sb.to_csv(OUT / f"pose_check_A_status_framespresent_{mid}.csv")
    log(f"[{mid}] same, restricted to frames where tracking has players (what extrapolation_quality.py did):\n{sb}")
    nd = a[a.status != "detected"]
    log(f"[{mid}] claim-1 style 'undetected' = extrapolated + off-pitch: n={len(nd)}, joints={int(nd.has_joints.sum())} ({100*nd.has_joints.mean():.3f}%)")
    d = tdf[tdf.tf % 2 == 0].merge(pdf, on=["tf", "pid"], how="left", indicator=True)  # start from tracking on-pitch rows
    log(f"[{mid}] tracking on-pitch rows at even tf: {len(d)}; pose rows (%5==0, all ~32 players): {n_all_pose_rows}; "
        f"tracking rows with no pose row: {(d._merge=='left_only').sum()}")
    d = d[d._merge == "both"].copy()
    d["has_joints"] = d.has_joints.astype(bool)
    # playing-time check: share of tracking rows whose pid playing_time covers tf
    pt = {p["id"]: p["playing_time"]["total"] for p in M["players"]}
    ok = np.array([bool(pt.get(p)) and pt[p]["start_frame"] <= t <= pt[p]["end_frame"] for p, t in zip(d.pid, d.tf)])
    log(f"[{mid}] share of tracking rows inside match.json playing_time: {ok.mean():.4f} (n_outside={(~ok).sum()})")
    d["in_playing_time"] = ok
    # corners per pose frame
    C = P["f_corners"].astype(np.float64)[d.pframe.values]
    d["poly_valid"] = ~np.isnan(C).any(1)
    d["top_clamped"] = d.poly_valid & ((C[:, 1] >= 38.9) | (C[:, 7] >= 38.9))
    d["inside_trk"] = inside_quad(d.tx.values, d.ty.values, C)
    d["inside_pose"] = inside_quad(d.px.values, d.py.values, C)
    d["zone"] = np.where(~d.poly_valid, "no_polygon", np.where(d.inside_trk, "inside", "outside"))
    d.to_pickle(OUT / f"pose_check_A_rows_{mid}.pkl") if False else None
    # ---- cross-tab
    g = d.groupby(["trk_det", "zone"]).agg(n=("pid", "size"), joints=("has_joints", "sum"), pose_flag_det=("pose_det", "sum")).reset_index()
    g["pct_joints"] = 100 * g.joints / g.n; g["pct_pose_flag_det"] = 100 * g.pose_flag_det / g.n
    g.insert(0, "match_id", mid); g.to_csv(OUT / f"pose_check_A_crosstab_{mid}.csv", index=False)
    log(f"[{mid}] crosstab (trk_det x zone), n / joints / % joints:\n{g.to_string(index=False)}")
    # full 3-way table incl has_joints
    g3 = d.groupby(["trk_det", "zone", "has_joints"]).size().rename("n").reset_index(); g3.insert(0, "match_id", mid)
    g3.to_csv(OUT / f"pose_check_A_crosstab3_{mid}.csv", index=False)
    # marginals (what each claim computes)
    mg = d.groupby("trk_det").agg(n=("pid", "size"), joints=("has_joints", "sum")); mg["pct"] = 100 * mg.joints / mg.n
    log(f"[{mid}] CLAIM 1 marginal (all tracking on-pitch rows):\n{mg}")
    dd = d[d.trk_det]; m2 = dd.groupby("zone").agg(n=("pid", "size"), joints=("has_joints", "sum")); m2["pct"] = 100 * m2.joints / m2.n
    log(f"[{mid}] CLAIM 2 (detected only, by zone):\n{m2}")
    # how are undetected rows distributed over zones and where do the joints sit
    u = d[~d.trk_det]; log(f"[{mid}] undetected rows by zone (share): {u.zone.value_counts(normalize=True).round(4).to_dict()}; "
                           f"undetected-with-joints by zone: {u[u.has_joints].zone.value_counts().to_dict()}")
    # alt: polygon by pose xy; and on playing-time only
    for nm, sub in (("pose_xy_polygon", d.assign(zone=np.where(~d.poly_valid, "no_polygon", np.where(d.inside_pose, "inside", "outside")))),
                    ("on_playing_time_only", d[d.in_playing_time])):
        t = sub.groupby(["trk_det", "zone"]).agg(n=("pid", "size"), joints=("has_joints", "sum")); t["pct"] = 100 * t.joints / t.n
        log(f"[{mid}] variant {nm}:\n{t}")
    # polygon clamping
    log(f"[{mid}] rows in frames with top corner clamped (y>=38.9): {d.top_clamped.mean():.4f}; polygon valid: {d.poly_valid.mean():.4f}")
    # distance outside polygon for detected-without-joints / outside-with-joints? distance of tracking pos to polygon bbox not needed.
    # detected outside polygon: where are they? fraction y beyond pitch half-width 34 (clamp region) irrelevant -> report max |y|
    log(f"[{mid}] detected rows outside polygon: n={((d.trk_det)&(d.zone=='outside')).sum()}, "
        f"with joints {((d.trk_det)&(d.zone=='outside')&d.has_joints).sum()}")
    # sensitivity: 1 Hz subsample (pose frame % 25 == 0) as in the note
    s1 = d[d.pframe % 25 == 0]; s1g = s1[s1.trk_det].groupby("zone").agg(n=("pid", "size"), joints=("has_joints", "sum")); s1g["pct"] = 100 * s1g.joints / s1g.n
    log(f"[{mid}] detected, 1 Hz subsample by zone:\n{s1g}")
    # period/pitch: players with is_detected in pose file but no joints etc.
    return g


if __name__ == "__main__":
    ids = [int(a) for a in sys.argv[1:]] or [1925299, 1996435]
    lines = []
    def log(s): print(s, flush=True); lines.append(s)
    for mid in ids: run(mid, log)
    (OUT / "pose_check_A.log").write_text("\n".join(lines), encoding="utf-8")
