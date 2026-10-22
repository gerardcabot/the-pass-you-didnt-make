"""Check C: (i) median p90_mae_cm by joint, (ii) pose-file x,y vs tracking x,y at exact frames (tracking-detected players).
Own code. Both computed (a) from the derived npz and (b) independently by streaming the RAW zip (every 25th pose frame; json parsed only there).
Usage: python -I pose_check_C_quality.py [match ...]    Outputs: outputs/pose_check_C_*.csv, outputs/pose_check_C.log
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, orjson
from pose_check_common import *

JOINTS = ["nose", "lEye", "rEye", "lEar", "rEar", "lShoulder", "rShoulder", "lHip", "rHip", "lAnkle", "rAnkle"]


def raw_sample(mid, step=25):
    errs = {j: [] for j in JOINTS}; rows = []
    with zipfile.ZipFile(RAW / f"{mid}.jsonl.zip") as zf, zf.open(f"{mid}.jsonl") as fh:
        for k, line in enumerate(fh):
            if k % step:
                continue
            r = orjson.loads(line)
            for p in r["player_data"] or []:
                jt = p["joints"]
                rows.append((r["frame"], p["player_id"], p["x"], p["y"], bool(p["is_detected"]), bool(jt)))
                if jt:
                    for j in JOINTS:
                        v = jt.get(j)
                        if v: errs[j].append(v["p90_mae_cm"])
    return errs, pd.DataFrame(rows, columns=["frame", "pid", "x", "y", "pose_det", "has_joints"])


def xy_dist(df, T):
    tdf = pd.DataFrame(dict(tf=T["frame"].astype(np.int64), pid=T["pid"].astype(np.int64), tx=T["x"], ty=T["y"], trk_det=T["det"]))
    df = df.copy(); df["tf"] = df.frame.astype(np.int64) * 2 // 5; df["pid"] = df.pid.astype(np.int64)
    d = df.merge(tdf, on=["tf", "pid"], how="inner")
    d["dist"] = np.hypot(d.x - d.tx, d.y - d.ty)
    return d


def summ(d, label, mid):
    v = d.dist.dropna()
    return dict(match_id=mid, subset=label, n=len(v), median_cm=100 * v.median(), p90_cm=100 * v.quantile(.9), p99_cm=100 * v.quantile(.99),
                share_gt_1m=(v > 1).mean(), max_m=v.max())


def run(mid, log):
    P = load_pose(mid); T = load_tracking_arrays(mid)
    log(f"\n===== match {mid} =====")
    # ---- (i) from npz
    J, JE = P["J"], P["JE"]; sel = list(P["sel"])
    npz_med = {j: float(np.nanmedian(JE[:, sel.index(j)])) for j in JOINTS if j in sel}
    errs, rd = raw_sample(mid)
    raw_med = {j: float(np.median(errs[j])) for j in JOINTS}
    rows = [dict(match_id=mid, joint=j, median_p90_mae_cm_npz_all_frames=npz_med.get(j, np.nan), median_p90_mae_cm_raw_every25th=raw_med[j],
                 raw_n=len(errs[j])) for j in JOINTS]
    c1 = pd.DataFrame(rows); c1.to_csv(OUT / f"pose_check_C1_joint_error_{mid}.csv", index=False)
    grp = pd.DataFrame([dict(group=g, npz=np.mean([npz_med[j] for j in js]), raw=np.mean([raw_med[j] for j in js])) for g, js in
                        {"nose": ["nose"], "shoulders": ["lShoulder", "rShoulder"], "hips": ["lHip", "rHip"], "ankles": ["lAnkle", "rAnkle"]}.items()])
    log("C1 median predicted p90_mae_cm per joint (npz all frames vs raw zip every 25th frame):\n" + c1.round(2).to_string(index=False))
    log("C1 groups (mean of l/r medians):\n" + grp.round(2).to_string(index=False))
    # ---- (ii) from npz at pose frame %5==0
    s = P["pf_frame"] % 5 == 0
    nd = pd.DataFrame(dict(frame=P["pf_frame"][s], pid=P["pf_pid"][s], x=P["pf_x"][s], y=P["pf_y"][s], pose_det=P["pf_det"][s].astype(bool), has_joints=P["pf_jrow"][s] >= 0))
    out = []
    for nm, df in (("npz_%5==0", nd), ("raw_%25==0", rd)):
        d = xy_dist(df, T)
        dd = d[d.trk_det]
        out.append(summ(dd, f"{nm}: tracking-detected", mid))
        out.append(summ(dd[dd.has_joints], f"{nm}: tracking-detected & has joints", mid))
        out.append(summ(dd[dd.pose_det & dd.has_joints], f"{nm}: tracking-detected & pose is_detected & joints", mid))
        out.append(summ(d[~d.trk_det], f"{nm}: tracking NOT detected (extrapolated)", mid))
        out.append(summ(d[~d.trk_det & d.has_joints], f"{nm}: extrapolated & has joints", mid))
        if nm.startswith("npz"):
            # speed independence: use tracking velocity
            pass
    c2 = pd.DataFrame(out); c2.to_csv(OUT / f"pose_check_C2_xy_distance_{mid}.csv", index=False)
    log("C2 distance between pose-file x,y and tracking x,y at exact frames:\n" + c2.round(3).to_string(index=False))


if __name__ == "__main__":
    ids = [int(a) for a in sys.argv[1:]] or [1925299, 1996435]
    lines = []
    def log(s): print(s, flush=True); lines.append(s)
    for m in ids: run(m, log)
    (OUT / "pose_check_C.log").write_text("\n".join(lines), encoding="utf-8")
