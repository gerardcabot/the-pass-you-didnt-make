"""Alignment deep-dive: pose-file xy vs tracking xy (time-lag scan, tail), midHip vs pose-file xy. Usage: python -I pose_align_scan.py [ids]"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from analytics_cup.config import OUTPUT_DIR  # noqa
from analytics_cup.loaders import load_tracking  # noqa
from analytics_cup.config import POSE_DERIVED_DIR as DER  # noqa: E402
OUT = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)

def run(mid):
    z = np.load(DER / f"pose_{mid}.npz")
    pf = pd.DataFrame({k: z["pf_" + k] for k in ["frame", "pid", "x", "y", "det", "jrow"]})
    _, trk = load_tracking(mid)
    trk = trk[trk.is_detected].copy(); trk["f"] = (trk.frame * 2.5).astype(int)
    P(f"\n=== {mid}: tracking-detected player-frames {len(trk):,}")
    key = pf.pid.values.astype(np.int64) * 10_000_000 + pf.frame.values; o = np.argsort(key); ks = key[o]
    def get(shift):
        k = trk.pid.values.astype(np.int64) * 10_000_000 + trk.f.values + shift if "pid" in trk else trk.player_id.values.astype(np.int64) * 10_000_000 + trk.f.values + shift
        i = np.clip(np.searchsorted(ks, k), 0, len(ks) - 1); hit = ks[i] == k; r = o[i]
        return pf.x.values[r], pf.y.values[r], pf.det.values[r], pf.jrow.values[r], hit
    # tracking speed (10 fps central diff over +-0.2s -> frames +-2)
    t = trk.sort_values(["player_id", "frame"]).reset_index(drop=True)
    same = (t.player_id.shift(2) == t.player_id) & (t.player_id.shift(-2) == t.player_id) & (t.frame.shift(-2) - t.frame.shift(2) == 4)
    vx = (t.x.shift(-2) - t.x.shift(2)) / 0.4; vy = (t.y.shift(-2) - t.y.shift(2)) / 0.4; t["spd"] = np.where(same, np.hypot(vx, vy), np.nan)
    trk = t; trk["f"] = (trk.frame * 2.5).astype(int)
    rows = []
    for s in range(-12, 13, 2):
        px, py, pdet, pj, hit = get(s); d = np.hypot(px - trk.x.values, py - trk.y.values); m = hit
        mv = m & (trk.spd.values > 3)
        rows.append(dict(shift_pose_frames=s, shift_ms=s * 40, med_cm_all=np.median(d[m]) * 100, mean_cm_all=d[m].mean() * 100, med_cm_speed_gt3=np.median(d[mv]) * 100, p90_cm_speed_gt3=np.percentile(d[mv], 90) * 100))
    sc = pd.DataFrame(rows).round(2); sc.insert(0, "match_id", mid); sc.to_csv(OUTPUT_DIR / f"pose_align_lagscan_{mid}.csv", index=False)
    P("pose-file xy at frame f+shift vs tracking xy at tracking frame f (tracking-detected):\n" + sc.to_string(index=False))
    px, py, pdet, pj, hit = get(0); d = np.hypot(px - trk.x.values, py - trk.y.values)
    sp = trk.spd.values; b = pd.cut(sp, [0, 0.5, 2, 4, 6, 12])
    P("pose-file xy vs tracking xy by tracking speed (m/s) at exact frames:\n" + pd.DataFrame({"b": b, "d": d, "has_joints": pj >= 0}).groupby("b", observed=True).agg(n=("d", "size"), med_cm=("d", lambda s: np.median(s) * 100), p90_cm=("d", lambda s: np.percentile(s, 90) * 100), p99_cm=("d", lambda s: np.percentile(s, 99) * 100), pct_gt100=("d", lambda s: (s > 1).mean() * 100)).round(1).to_string())
    P(f"pose-file det flag where tracking says detected: {(pdet[hit]==1).mean():.3%}; tracking-detected rows with joints at exact frames: {(pj[hit]>=0).mean():.3%}")
    big = hit & (d > 1.0); P(f"tail >1 m: {big.sum()} rows ({big.sum()/hit.sum():.2%}); of those with joints {(pj[big]>=0).mean():.1%}; median tracking speed {np.nanmedian(sp[big]):.1f} m/s vs overall {np.nanmedian(sp):.1f}")
    # midHip vs pose-file xy (own file)
    J = z["J"]; m = (pf.jrow.values >= 0) & (pf.det.values == 1); jr = pf.jrow.values[m]
    mh = J[jr, 8, :2]; d2 = np.hypot(mh[:, 0] - pf.x.values[m], mh[:, 1] - pf.y.values[m])
    mn = np.nanmean(J[jr, :, :2], 1); d3 = np.hypot(mn[:, 0] - pf.x.values[m], mn[:, 1] - pf.y.values[m])
    P(f"within the pose file (all pose frames, det=1 with joints, n={m.sum():,}): |midHip - player xy| median {np.median(d2)*100:.1f} cm p90 {np.percentile(d2,90)*100:.1f} p99 {np.percentile(d2,99)*100:.1f}; |mean15 - xy| median {np.median(d3)*100:.1f} p90 {np.percentile(d3,90)*100:.1f}")
    # pf xy smoothness: is it linear interpolation of 10fps? second difference by frame mod 5
    q = pf[pf.det == 1].sort_values(["pid", "frame"]); ok = (q.pid.shift(1) == q.pid) & (q.pid.shift(-1) == q.pid) & (q.frame.shift(1) == q.frame - 1) & (q.frame.shift(-1) == q.frame + 1)
    sd = np.hypot(q.x.shift(-1) + q.x.shift(1) - 2 * q.x, q.y.shift(-1) + q.y.shift(1) - 2 * q.y)[ok]
    P("pose-file player xy second difference (cm) by frame mod 5 (interpolated 10fps would show structure): " + str((sd.groupby(q.frame[ok] % 5).median() * 100).round(3).to_dict()))
    # id/period: first-frame offsets by period
if __name__ == "__main__":
    for m in ([int(a) for a in sys.argv[1:]] or [1925299, 1996435]): run(m)
    (OUTPUT_DIR / "pose_align_scan.log").write_text("\n".join(OUT), encoding="utf-8")
