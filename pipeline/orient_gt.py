"""Orientation ground truth from body pose at the tracking frame rate + causal tracking features (outputs/orient.md 0.1).
Writes <POSE_DERIVED_DIR>/orient_gt_<mid>.parquet and outputs/orient_gt_*.csv, outputs/orient_gt.log.
Usage: python pipeline/orient_gt.py [mid ...]"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import gc
import sys
import time

import numpy as np
import pandas as pd

import orient_common as C
from orient_common import P, wrap

LOG = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def q(a):
    a = np.abs(np.degrees(a[np.isfinite(a)]))
    return dict(n=len(a), med=np.median(a), p90=np.percentile(a, 90), p98=np.percentile(a, 98), mean=a.mean(),
                lt30=(a < np.radians(30) * 180 / np.pi * 0 + 30).mean())


def unit(a):
    return np.cos(a), np.sin(a)


def run(mid, rows_out):
    t0 = time.perf_counter()
    D = C.dense_tracking(mid)
    log(f"\n=== {mid}: tracking frames {D['nf']}, players {len(D['pids'])}, parse {time.perf_counter() - t0:.0f} s")
    z = np.load(C.DER / f"pose_{mid}.npz")
    pf_frame, pf_pid, pf_jrow = z["pf_frame"], z["pf_pid"], z["pf_jrow"]
    z.close()
    A = C.pose_line_angles(mid)
    log(f"joint rows {len(A['hip']):,}; line angles streamed ({time.perf_counter() - t0:.0f} s)")
    key = pf_pid.astype(np.int64) * 10_000_000 + pf_frame
    o = np.argsort(key); ks = key[o]; jr_sorted = pf_jrow[o]
    del key, pf_frame, pf_pid, pf_jrow; gc.collect()
    fi, pj = np.nonzero(D["DET"])
    pid = D["pids"][pj]
    r = P.ORIENT_POSE_PER_TRACK.value
    f0 = np.floor(fi * r).astype(np.int64); f1 = np.ceil(fi * r).astype(np.int64)

    def jrow(f):
        k = pid * 10_000_000 + f; i = np.clip(np.searchsorted(ks, k), 0, len(ks) - 1)
        return np.where(ks[i] == k, jr_sorted[i], -1)
    j0, j1 = jrow(f0), jrow(f1)
    has = (j0 >= 0) & (j1 >= 0)
    log(f"tracking-detected player-frames {len(fi):,}; with joints at the pose frame(s) {has.mean():.2%}")
    fi, pj, j0, j1 = fi[has], pj[has], j0[has], j1[has]
    # ---- front/back rules
    nose0, nose1 = A["nose"][j0], A["nose"][j1]
    out = {}
    for ln in ("hip", "sh", "ear", "eye"):
        for rule in ("R0", "R1"):
            us = []
            for jj, nz in ((j0, nose0), (j1, nose1)):
                a = A[ln][jj].astype(np.float64)
                if rule == "R1":
                    a = np.where(np.cos(a - nz) < 0, wrap(a + np.pi), a)
                us.append(unit(a))
            out[(ln, rule)] = np.arctan2(us[0][1] + us[1][1], us[0][0] + us[1][0])
    # consecutive-frame flips (same player, tf and tf+1)
    order = np.lexsort((fi, pj)); fo, po = fi[order], pj[order]
    cons = (po[1:] == po[:-1]) & (fo[1:] == fo[:-1] + 1)
    thr = np.radians(P.ORIENT_FLIP_JUMP_DEG.value)
    frows = []
    for (ln, rule), a in out.items():
        ao = a[order]; jump = np.abs(wrap(ao[1:] - ao[:-1]))[cons]
        frows.append(dict(match_id=mid, line=ln, rule=rule, n_pairs=int(cons.sum()), pct_jump_gt150=100 * (jump > thr).mean(),
                          pct_agree_nose=100 * (np.cos(a - np.arctan2(np.sin(nose0) + np.sin(nose1), np.cos(nose0) + np.cos(nose1))) > 0).mean()))
    ft = pd.DataFrame(frows); log("front/back rules (flip share between consecutive tracking frames; agreement with nose):\n" + ft.round(3).to_string(index=False))
    rows_out["flip"].append(ft)
    sel = {}
    for ln in ("hip", "sh", "ear", "eye"):
        a0 = ft[(ft.line == ln) & (ft.rule == "R0")].pct_jump_gt150.iloc[0]; a1 = ft[(ft.line == ln) & (ft.rule == "R1")].pct_jump_gt150.iloc[0]
        sel[ln] = "R1" if a0 - a1 >= P.ORIENT_RULE_TIE_PP.value else "R0"
    log(f"chosen rule per line: {sel}")
    hip, sh, ear, eye = (out[(k, sel[k])] for k in ("hip", "sh", "ear", "eye"))
    torso = np.arctan2(np.sin(hip) + np.sin(sh), np.cos(hip) + np.cos(sh))
    # ---- check: centered speed (check only) and running direction
    X, Y = D["X"], D["Y"]
    fm, fp = np.clip(fi - 2, 0, D["nf"] - 1), np.clip(fi + 2, 0, D["nf"] - 1)
    vxc = (X[fp, pj] - X[fm, pj]) / 0.4; vyc = (Y[fp, pj] - Y[fm, pj]) / 0.4
    spc = np.hypot(vxc, vyc); mdir = np.arctan2(vyc, vxc)
    run_ = spc > P.ORIENT_RUN_SPEED.value
    crow = []
    for nm, a in (("torso", torso), ("hip", hip), ("shoulder", sh), ("head_ear", ear), ("head_eye", eye)):
        e = np.degrees(np.abs(wrap(a - mdir)))[run_ & np.isfinite(mdir)]
        crow.append(dict(match_id=mid, signal=nm, ref="running dir (speed>3, centered)", n=len(e), med=np.median(e), p90=np.percentile(e, 90), p98=np.percentile(e, 98), lt30=(e < 30).mean()))
    for nm, a, b in (("hip - shoulder (noise floor)", hip, sh), ("head_ear - torso", ear, torso), ("head_eye - head_ear", eye, ear), ("hip R0 - hip R1", out[("hip", "R0")], out[("hip", "R1")])):
        e = np.degrees(np.abs(wrap(a - b)))
        crow.append(dict(match_id=mid, signal=nm, ref="all GT rows", n=len(e), med=np.median(e), p90=np.percentile(e, 90), p98=np.percentile(e, 98), lt30=(e < 30).mean()))
    ct = pd.DataFrame(crow); log("consistency checks (deg):\n" + ct.round(2).to_string(index=False)); rows_out["check"].append(ct)
    # ---- coverage
    on = np.isfinite(X)
    cov = pd.DataFrame({"grp": D["grp"][np.nonzero(D["DET"])[1]]}).groupby("grp").size().rename("n_detected").to_frame()
    cov["n_gt"] = pd.Series(D["grp"][pj]).value_counts()
    cov["pct_gt"] = 100 * cov.n_gt / cov.n_detected; cov.insert(0, "match_id", mid)
    cov["role"] = [k for v in cov.index for k, c in C.ROLE_CODES.items() if c == v]
    log(f"GT rows {len(fi):,} of on-pitch player-frames {int(on.sum()):,} ({len(fi) / on.sum():.1%}); by role:\n" + cov.round(1).to_string())
    rows_out["cov"].append(cov.reset_index())
    # ---- features (chunked) + GT
    parts = []
    for i in range(0, len(fi), 50_000):
        F = C.features(D, fi[i:i + 50_000], pj[i:i + 50_000], P.ORIENT_W_GRID.value)
        parts.append(pd.DataFrame(F))
    G = pd.concat(parts, ignore_index=True); del parts
    s = G["s"].to_numpy()
    tn = lambda a: wrap(a + np.where(s < 0, np.pi, 0.0)).astype(np.float32)  # raw angle -> attack frame
    G["match_id"] = mid; G["frame"] = fi.astype(np.int32); G["player_id"] = D["pids"][pj]; G["period"] = D["PER"][fi]
    G["torso_n"], G["hip_n"], G["sh_n"], G["head_n"] = tn(torso), tn(hip), tn(sh), tn(ear)
    G["spd_c"] = spc.astype(np.float32)
    G.to_parquet(C.DER / f"orient_gt_{mid}.parquet", index=False)
    log(f"wrote orient_gt_{mid}.parquet rows {len(G):,} cols {G.shape[1]} ({time.perf_counter() - t0:.0f} s)")
    # attack-sign check vs step 1c
    ps = pd.read_parquet(C.CACHE / "step1c_passes.parquet", columns=["match_id", "frame", "team_id", "attack_sign", "period"])
    ps = ps[ps.match_id == mid]
    mine = np.array([D["att"].get((int(a), int(b)), np.nan) for a, b in zip(ps.period, ps.team_id)])
    log(f"attack direction rule vs step 1c attack_sign: agreement {np.mean(mine == ps.attack_sign.to_numpy()):.4f} on {len(ps)} passes")
    del D, A, G; gc.collect()


if __name__ == "__main__":
    ids = [int(a) for a in sys.argv[1:]] or list(P.ORIENT_POSE_MATCHES.value)
    R = {"flip": [], "check": [], "cov": []}
    for m in ids:
        run(m, R)
    for k, v in R.items():
        pd.concat(v).round(4).to_csv(C.OUTPUT_DIR / f"orient_gt_{k}.csv", index=False)
    (C.OUTPUT_DIR / "orient_gt.log").write_text("\n".join(LOG), encoding="utf-8")
