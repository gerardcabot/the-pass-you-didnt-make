"""Step 3 v5 pre-tests (cheap checks before the v5 C fit). Does not modify the v4 script or src/.

  --part a : T1 (ball-z leakage), T2 (fix 1 post hoc), T4 (fixes 3-5 post hoc), T5 (data errors)
  --part b : T3 (power-mean aggregation at frozen v4 C physics, per fold)
  --frame contact : the same tests on the contact-frame states (step1c caches; v4 C frozen predictions from
             pipeline/lib/step3v5_leak_check.py, which also writes the per-node P of part b); outputs step3v5c_pretest_*,
             caches v5prec_*. The go / no-go criteria are unchanged.

Writes outputs/step3v5_pretest_*.csv; numbers are pasted into outputs/step3v5_pretests.md.
Frame: player and reception coordinates in the caches are already in the attacking frame (no attack_sign).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
C = ROOT / "outputs" / "cache"
O = ROOT / "outputs"
K = ["match_id", "event_id"]
FRAME = sys.argv[sys.argv.index("--frame") + 1] if "--frame" in sys.argv else "event"
if FRAME == "contact":  # contact-frame namespace (src/analytics_cup/frames.py)
    from analytics_cup.frames import PretestContactCache, PretestContactOut
    C, O = PretestContactCache(str(C)), PretestContactOut(str(O))
FPS = 10.0                      # GEOMETRY: tracking frame rate (V2_DT = 0.1 s)
Z_FLOOR = 0.05                  # REGLA: floor of log(z) = tracking z resolution (sensitivity 0.02 / 0.10 below)
OFFS = list(range(-10, 6))      # TABLE_ONLY: frame offsets around frame_end read from the ball track
CONTACT_WIN = range(-5, 4)      # REGLA: window (frames) around frame_end where the passer-ball contact is searched
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def ece(p, y, bins=10):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def slope(p, y):
    try:
        return float(LogisticRegression(C=1e6, max_iter=1000).fit(lg(p)[:, None], y).coef_[0, 0])
    except Exception:
        return np.nan


def mets(p, y):
    ok = len(y) >= 30 and 0 < y.mean() < 1
    return dict(n=len(y), rate=y.mean(), mean_p=p.mean(), ll=ll(y, p), auc=roc_auc_score(y, p) if ok else np.nan,
                ece=ece(p, y), slope=slope(p, y) if ok else np.nan)


# ======================================================================================= ball z around the pass
def ball_table():
    cache = C / "v5pre_ballz.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from analytics_cup.loaders import load_ball
    S = pd.read_parquet(C / "step1_passes.parquet", columns=K + ["frame_start", "frame_end"])
    out = []
    for mid, g in S.groupby("match_id"):
        t0 = time.time()
        b = load_ball(int(mid)).set_index("frame")
        b = b[~b.index.duplicated()]
        z, det = b["z"], b["detected"]
        rec = {k: g[k].to_numpy() for k in K + ["frame_start", "frame_end"]}
        for o in OFFS:
            f = g["frame_end"].to_numpy() + o
            rec[f"z{o}"] = z.reindex(f).to_numpy(); rec[f"det{o}"] = det.reindex(f).to_numpy()
        for o in [-2, -1, 0]:
            f = g["frame_start"].to_numpy() + o
            rec[f"zs{o}"] = z.reindex(f).to_numpy()
        out.append(pd.DataFrame(rec))
        print(f"ball {mid}: {len(g)} passes, {time.time() - t0:.0f}s", flush=True)
    B = pd.concat(out, ignore_index=True)
    B.to_parquet(cache)
    return B


def part_a():
    t0 = time.time()
    B = ball_table()
    FR = pd.read_parquet(C / "step1_pass_frame_rows.parquet")
    S = pd.read_parquet(C / "step1_passes.parquet", columns=K + ["ball_z", "one_touch", "is_header", "start_type",
                                                                   "ball_detected"])
    D = pd.read_parquet(C / "step3v4_pass_diag.parquet")
    D = D[D["sc"].notna() & D["C_p_cal"].notna()].copy()
    D = D.merge(B.drop(columns=["frame_start", "frame_end"]), on=K, how="left").merge(
        FR[K + [f"d{o}" for o in range(-10, 11)] + [f"ball_v{o}" for o in range(-2, 3)]], on=K, how="left").merge(
        S.rename(columns={"ball_z": "z_step1", "one_touch": "ot1", "is_header": "hd1"}), on=K, how="left")
    print("n passes", len(D), " z_step1 == z0 (frame_end):", np.nanmean(np.isclose(D.z_step1, D.z0, atol=1e-3)).round(4))
    # ---- contact frame: passer-ball distance minimum in the window around frame_end
    dm = D[[f"d{o}" for o in CONTACT_WIN]].to_numpy()
    has = np.isfinite(dm).any(1)
    c = np.full(len(D), np.nan)
    c[has] = np.nanargmin(np.where(np.isfinite(dm[has]), dm[has], np.inf), 1) + min(CONTACT_WIN)
    if FRAME == "contact":  # step1c frame_end IS the contact: every offset below is relative to it
        c = np.zeros(len(D))
    D["c_off"] = c
    D["one_t"] = D["frame_start"] == D["frame_end"]
    zc = D[[f"z{o}" for o in OFFS]].to_numpy()

    def z_at(off):  # z at a per-pass offset relative to frame_end
        out = np.full(len(D), np.nan)
        ok = np.isfinite(off) & (off >= min(OFFS)) & (off <= max(OFFS))
        idx = (off[ok] - min(OFFS)).astype(int)
        out[ok] = zc[np.flatnonzero(ok), idx]
        return out

    D["z_used"] = D["z0"]                          # what the diagnosis used (step1 ball_z, frame = frame_end)
    D["z_cm1"] = z_at(c - 1)                        # last frame before contact
    D["z_cm2"] = z_at(c - 2)
    D["vz_used"] = (D["z0"] - D["z-1"]) * FPS
    D["vz_cm1"] = (z_at(c - 1) - z_at(c - 2)) * FPS
    # z at the passer's reception: frame_start (multi-touch, if before contact); one-touch: last frame before contact
    fs_off = (D["frame_start"] - D["frame_end"]).to_numpy().astype(float)
    pre_rec = (~D["one_t"]) & (fs_off <= c - 1)
    D["z_rec"] = np.where(pre_rec, D["zs0"], D["z_cm1"])
    D["traj2"] = np.where(D.traj_obs == "lofted", "lofted", np.where(D.traj_obs == "ground", "ground", "other"))
    D["hdr"] = D["is_header"].astype(bool)
    grp = np.where(D.hdr, "header", D.traj2) + np.where(D.one_t, " | one-touch", " | multi-touch")
    D["grp"] = grp
    # ---- T1a: contact timing and the kick-driven rise
    rows = []
    for gname, g in [("all", D)] + list(D.groupby("grp")):
        r = {"group": gname, "n": len(g), "contact_off_median": np.nanmedian(g.c_off),
             "share_contact_before_fe(c<0)": np.mean(g.c_off < 0), "share_contact_at_fe(c=0)": np.mean(g.c_off == 0),
             "share_contact_after_fe(c>0)": np.mean(g.c_off > 0), "z_missing_fe": g.z0.isna().mean()}
        for o in [-5, -4, -3, -2, -1, 0, 1, 2]:
            r[f"z_fe{o:+d}"] = g[f"z{o}"].mean()
        r.update({"z_cm1": g.z_cm1.mean(), "z_cm2": g.z_cm2.mean(), "z_rec": g.z_rec.mean(),
                  "rise_used_minus_cm1": (g.z_used - g.z_cm1).mean(),
                  "rise_used_minus_cm1_median": (g.z_used - g.z_cm1).median(),
                  "vz_used": g.vz_used.mean(), "vz_cm1": g.vz_cm1.mean(),
                  "d_fe": g.d0.median(), "d_fe+1": g.d1.median(), "d_fe-1": g["d-1"].median()})
        rows.append(r)
    T1a = pd.DataFrame(rows)
    T1a.to_csv(O / "step3v5_pretest_T1_contact.csv", index=False)
    print(T1a.round(3).T)
    # ---- T1b: OOF gain of z in the trajectory prior, per z definition
    lab = D.traj_obs.isin(["ground", "lofted"]).to_numpy()
    defs = {"z_used (frame_end)": "z_used", "z fe-1": "z-1", "z fe-2": "z-2", "z fe-3": "z-3", "z fe-5": "z-5",
            "z contact-1": "z_cm1", "z contact-2": "z_cm2", "z at reception (fs; one-touch: contact-1)": "z_rec"}
    G = D[lab].copy()
    y = (G.traj_obs == "lofted").astype(int).to_numpy()
    lp = lg(G.C_pi_lofted.to_numpy())
    rows = []

    def oof(Xm):
        o = np.zeros(len(G))
        for f in np.unique(G.fold):
            tr = (G.fold != f).to_numpy()
            m = LogisticRegression(C=1e6, max_iter=2000).fit(Xm[tr], y[tr])
            o[~tr] = m.predict_proba(Xm[~tr])[:, 1]
        return o

    base = oof(lp[:, None])
    subsets = {"all": np.ones(len(G), bool), "0-10 m": (G.tband == "0-10").to_numpy(),
               "0-10 m non-header": ((G.tband == "0-10") & ~G.hdr).to_numpy(),
               "one-touch": G.one_t.to_numpy(), "multi-touch": (~G.one_t).to_numpy()}
    for nm, col in defs.items():
        for fl in [Z_FLOOR, 0.02, 0.10]:
            if fl != Z_FLOOR and nm not in ("z_used (frame_end)", "z contact-1", "z at reception (fs; one-touch: contact-1)"):
                continue
            zz = G[col].to_numpy()
            miss = ~np.isfinite(zz)
            lz = np.log(np.clip(np.where(miss, fl, zz), fl, None))
            o1 = oof(np.column_stack([lp, lz, miss, G.hdr.astype(float)]))
            for sn, m in subsets.items():
                rows.append({"z_def": nm, "floor": fl, "subset": sn, "n": int(m.sum()), "z_missing": miss[m].mean(),
                             "auc_base": roc_auc_score(y[m], base[m]), "auc_z": roc_auc_score(y[m], o1[m]),
                             "ll_base": ll(y[m], base[m]), "ll_z": ll(y[m], o1[m])})
    T1b = pd.DataFrame(rows)
    T1b["auc_gain"] = T1b.auc_z - T1b.auc_base
    ref = T1b[(T1b.z_def == "z_used (frame_end)") & (T1b.floor == Z_FLOOR)].set_index("subset").auc_gain
    T1b["share_of_used_gain"] = T1b.auc_gain / T1b.subset.map(ref)
    T1b.to_csv(O / "step3v5_pretest_T1_prior_gain.csv", index=False)
    print(T1b[T1b.subset.isin(["all", "0-10 m"])].round(4).to_string())

    # ======================================================================== T2 / T4: post-hoc on v4 OOF
    PL = pd.read_parquet(C / "step1_players.parquet")
    R0 = PL[PL.is_receiver][K + ["x", "y", "time_since_detection"]].drop_duplicates(K).rename(
        columns=dict(x="rx", y="ry", time_since_detection="rec_tsd"))
    opp = PL[~PL.is_attacker][K + ["x", "y"]].merge(R0, on=K)
    opp["d"] = np.hypot(opp.x - opp.rx, opp.y - opp.ry)
    D = D.merge(R0, on=K, how="left").merge(opp.groupby(K).d.min().rename("opp_d_rec").reset_index(), on=K, how="left")
    yv = D.succ.to_numpy().astype(float)
    pv = D.C_p_cal.to_numpy()
    pi = D.C_pi_lofted.to_numpy()
    TL = D.C_T_centre_lofted.to_numpy(); TG = D.C_T_centre_ground.to_numpy()
    logT = np.log(np.clip(np.nan_to_num(pi * TL + (1 - pi) * TG, nan=np.nanmedian(TG)), 0.1, None))
    logTL = np.log(np.clip(np.nan_to_num(TL, nan=np.nanmedian(TL)), 0.1, None))
    press = np.log(np.clip(D.opp_d_rec.fillna(D.opp_d_rec.median()).to_numpy(), 0.3, None))
    press = (press - press.mean()) / press.std(); lT = (logT - logT.mean()) / logT.std()
    hdr = D.hdr.to_numpy().astype(float)
    feats = {}
    for zname, col in [("z_used", "z_used"), ("z_pre", "z_rec"), ("z_cm1", "z_cm1")]:
        zz = D[col].to_numpy(); miss = ~np.isfinite(zz)
        lz = np.log(np.clip(np.where(miss, Z_FLOOR, zz), Z_FLOOR, None))
        feats[zname] = (lz - lz.mean()) / lz.std(), miss.astype(float)
    lp4 = lg(pv)
    folds = D.fold.to_numpy()

    def oof_logit(X):
        o = np.zeros(len(yv)); coefs = []
        for f in np.unique(folds):
            tr = folds != f
            m = LogisticRegression(C=1e6, max_iter=3000).fit(X[tr], yv[tr])
            o[~tr] = m.predict_proba(X[~tr])[:, 1]; coefs.append(np.r_[m.intercept_, m.coef_[0]])
        return o, np.mean(coefs, 0)

    def oof_eps(Xr, w_eps):
        """p' = sigmoid(Xr beta) * (1 - w_eps * sigmoid(e0 + e1 logTL)); MLE in-fold."""
        o = np.zeros(len(yv)); pars = []
        LT = (logTL - logTL.mean()) / logTL.std()

        def nll(v, idx):
            pb = sig(Xr[idx] @ v[:Xr.shape[1]]); e = sig(v[-2] + v[-1] * LT[idx])
            pp = np.clip(pb * (1 - w_eps[idx] * e), 1e-9, 1 - 1e-9)
            return -(yv[idx] * np.log(pp) + (1 - yv[idx]) * np.log(1 - pp)).mean()
        for f in np.unique(folds):
            tr = np.flatnonzero(folds != f); te = np.flatnonzero(folds == f)
            v0 = np.r_[0.0, 1.0, np.zeros(Xr.shape[1] - 2), -2.5, 0.0]
            r = minimize(nll, v0, args=(tr,), method="L-BFGS-B", bounds=[(-20, 20)] * len(v0))
            v = r.x; pars.append(v)
            o[te] = sig(Xr[te] @ v[:Xr.shape[1]]) * (1 - w_eps[te] * sig(v[-2] + v[-1] * LT[te]))
        return o, np.mean(pars, 0), np.std(pars, 0)

    one = np.ones(len(yv))
    zp, zpm = feats["z_pre"]; zu, zum = feats["z_used"]
    cand = {}
    cand["v4 raw (no recal)"] = (pv, None)
    cand["M0 recal y~logit p"] = oof_logit(np.column_stack([lp4]))
    cand["T2 +log z_used (LEAKY ref)"] = oof_logit(np.column_stack([lp4, zu, zum]))
    cand["T2 +log z_pre"] = oof_logit(np.column_stack([lp4, zp, zpm]))
    cand["T2 +log z_pre +z_pre x header"] = oof_logit(np.column_stack([lp4, zp, zpm, zp * hdr]))
    cand["T4a header proxy: +header +header x z_pre"] = oof_logit(np.column_stack([lp4, hdr, zp * hdr]))
    cand["T2+T4a: +z_pre +header +header x z_pre"] = oof_logit(np.column_stack([lp4, zp, zpm, hdr, zp * hdr]))
    cand["T4c press only"] = oof_logit(np.column_stack([lp4, press]))
    cand["T4c press + press x logT"] = oof_logit(np.column_stack([lp4, press, press * lT]))
    zc1, zc1m = feats["z_cm1"]
    cand["T2 +log z_contact-1"] = oof_logit(np.column_stack([lp4, zc1, zc1m]))
    cand["T2 +log z_contact-1 +x header"] = oof_logit(np.column_stack([lp4, zc1, zc1m, zc1 * hdr]))
    # fix 1(a) proxy at frozen v4 physics: re-mix the stored OOF per-trajectory P with a prior that includes z
    pG, pL = D.C_p_ground_raw.to_numpy(), D.C_p_lofted_raw.to_numpy()
    print("mixture check max|pi L + (1-pi) G - C_p_raw|", np.nanmax(np.abs(pi * pL + (1 - pi) * pG - D.C_p_raw)))
    lab = D.traj_obs.isin(["ground", "lofted"]).to_numpy(); yl = (D.traj_obs == "lofted").to_numpy().astype(float)
    for zname, (zs, zm) in [("z_contact-1", (zc1, zc1m)), ("z_reception", (zp, zpm)), ("z_used LEAKY", (zu, zum))]:
        Xp = np.column_stack([lg(pi), zs, zm, hdr]); pin = np.zeros(len(yv))
        for f in np.unique(folds):
            tr = (folds != f) & lab
            pin[folds == f] = LogisticRegression(C=1e6, max_iter=2000).fit(Xp[tr], yl[tr]).predict_proba(Xp[folds == f])[:, 1]
        pmix = np.clip(pin * pL + (1 - pin) * pG, 1e-6, 1 - 1e-6)
        cand[f"T2 fix1(a) prior re-mix [{zname}]"] = oof_logit(np.column_stack([lg(pmix)]))
        cand[f"T2 fix1(a)+(b) re-mix + log z factor [{zname}]"] = oof_logit(np.column_stack([lg(pmix), zs, zm]))
    Xr = np.column_stack([one, lp4])
    o, pm, ps = oof_eps(Xr, pi)
    cand["T4b eps(T) lofted (pi-weighted)"] = (o, pm)
    print("eps params (fold mean, sd): beta", pm[:2].round(3), "e0,e1", pm[-2:].round(3), ps[-2:].round(3))
    Xa = np.column_stack([one, lp4, zc1, zc1m, zc1 * hdr, press])
    o, pma, psa = oof_eps(Xa, pi)
    cand["ALL: z_contact-1 (+x header) + press + eps(T)"] = (o, pma)
    print("ALL eps e0,e1", pma[-2:].round(3), psa[-2:].round(3))
    slices = {"all": np.ones(len(yv), bool), "0-10 m": (D.tband == "0-10").to_numpy(),
              "20-30 m": (D.tband == "20-30").to_numpy(), "lofted (obs)": (D.traj_obs == "lofted").to_numpy(),
              "headers": D.hdr.to_numpy(), "receiver undetected": (~D.is_detected.astype(bool)).to_numpy(),
              "0-10 m ground foot": ((D.tband == "0-10") & (D.traj_obs == "ground") & ~D.hdr).to_numpy(),
              "0-10 m lofted foot": ((D.tband == "0-10") & (D.traj_obs == "lofted") & ~D.hdr).to_numpy(),
              "lofted 30+ m": ((D.traj_obs == "lofted") & (D.dist >= 30)).to_numpy()}
    rows = []
    for cn, (p_, coef) in cand.items():
        for sn, m in slices.items():
            rows.append({"model": cn, "slice": sn, **mets(p_[m], yv[m])})
    T2 = pd.DataFrame(rows)
    b = T2[T2.model == "M0 recal y~logit p"].set_index("slice")
    T2["gain_vs_M0"] = T2.slice.map(b.ll) - T2.ll
    T2["d_auc_vs_M0"] = T2.auc - T2.slice.map(b.auc)
    T2.to_csv(O / "step3v5_pretest_T2_T4_posthoc.csv", index=False)
    print(T2.round(4).to_string())
    coefs = pd.DataFrame([{"model": k, "coef_fold_mean": np.round(v[1], 3).tolist()} for k, v in cand.items() if v[1] is not None])
    coefs.to_csv(O / "step3v5_pretest_T2_T4_coefs.csv", index=False)
    print(coefs.to_string())

    # ======================================================================== T5: data errors
    W = pd.read_csv(O / "step3v4_resdiag_worst_cases_annotated.csv")
    print("annotated row index 11 (0-based) and 10:\n", W.iloc[[10, 11]][K + ["succ", "dist", "C_p_cal", "v3_p_cal", "sc",
          "rec_tsd", "rec_to_event_m", "frame_start", "frame_end", "rec_frame", "C_time_margin"]].T)
    D["rec_dist"] = np.hypot(D.x_rec_event - D.rx, D.y_rec_event - D.ry)
    D["t_fl"] = (D.rec_frame - D.frame_end) / FPS
    D["v_req"] = D.rec_dist / np.clip(D.t_fl, 1 / FPS, None)
    sp = np.hypot(PL.vx, PL.vy).to_numpy(); sp = sp[np.isfinite(sp) & PL.is_detected.to_numpy()]
    succ = D[D.succ == 1]
    rows = []
    for q in [0.995, 0.999, 0.9999]:
        vmax = np.quantile(sp, q)
        fl = succ.v_req > vmax + 0  # reachable only if the receiver ran above the q-quantile of observed player speed
        rows.append({"rule": "succ & reception unreachable: rec_dist / flight_time > speed quantile", "q": q,
                     "speed_threshold_mps": vmax, "n_flag": int(fl.sum()), "share_of_succ": fl.mean(),
                     "flag_mean_v4": succ.C_p_cal[fl].mean(), "flag_mean_sc": succ.sc[fl].mean(),
                     "flag_median_rec_dist": succ.rec_dist[fl].median()})
    tsd = D.rec_tsd.fillna(0)
    err = D.loc[D.succ == 1].assign(tb=pd.cut(tsd[D.succ == 1], [-1, 0.01, 1, 3, 10, 30, 100, 1e5]))
    tsd_tab = err.groupby("tb", observed=True).agg(n=("rec_dist", "size"), med_err=("rec_dist", "median"),
                                                   p90_err=("rec_dist", lambda s: s.quantile(0.9)),
                                                   v4=("C_p_cal", "mean"), rate=("succ", "mean")).reset_index()
    print("receiver extrapolation age vs |reception - receiver position| (successful passes):\n", tsd_tab.round(3))
    print("rec_tsd quantiles", np.quantile(tsd, [0.5, 0.9, 0.99, 0.999]).round(1), "n>60s", int((tsd > 60).sum()),
          "n>300s", int((tsd > 300).sum()))
    T5 = pd.DataFrame(rows)
    T5.to_csv(O / "step3v5_pretest_T5_rules.csv", index=False)
    tsd_tab.to_csv(O / "step3v5_pretest_T5_tsd.csv", index=False)
    print(T5.round(4).to_string())
    vmax = np.quantile(sp, 0.999); fl = succ[succ.v_req > vmax]
    print("flagged (q .999): t_fl quantiles", fl.t_fl.quantile([.1, .5, .9]).round(2).tolist(), " rec_dist q", fl.rec_dist.quantile([.1, .5, .9]).round(1).tolist(),
          " rec_detected share", fl.is_detected.mean().round(2), " tband", fl.tband.value_counts().to_dict())
    case = D[(D.succ == 1) & (D.C_p_cal < 0.05) & (D.dist < 7)]
    print("low-p short successes:\n", case[K + ["dist", "C_p_cal", "v3_p_cal", "sc", "rec_dist", "t_fl", "v_req", "rec_tsd",
          "frame_start", "frame_end", "rec_frame", "player_targeted_id", "x_rec_event", "y_rec_event", "rx", "ry",
          "is_detected", "c_off", "z_used"]].T)
    big = D[tsd > 300][K + ["succ", "dist", "C_p_cal", "sc", "rec_tsd", "rec_dist", "is_detected"]]
    print("tsd>300 s:\n", big.to_string())
    print(f"part a done in {time.time() - t0:.0f}s")


# ======================================================================================= T3
def part_b(max_folds):
    if FRAME == "contact":
        raise SystemExit("contact frame: the per-node P (part b) is written by pipeline/lib/step3v5_leak_check.py")
    import step3v4_pass_success as v4
    v3 = v4.v3
    t0 = time.time()
    p, o, ex, ctx, learned, btab = v4.setup4()
    print(f"setup4 {time.time() - t0:.0f}s, ex {len(ex)}", flush=True)
    fits = v4.load_fits()
    spec = v4.spec_of("C")
    rows_all = []
    fold_of = pd.read_parquet(C / "step3v4_pass_diag.parquet", columns=["match_id", "fold"]).drop_duplicates().set_index("match_id")["fold"]
    for f in range(max_folds):
        r = fits[("C", "cv5", f)]
        te_m = fold_of[fold_of == f].index.to_numpy()
        ext = ex[ex["match_id"].isin(te_m)].reset_index(drop=True)
        dest = v4.dest_of_fit(r, ctx)
        pi = v3.traj_prior_apply(r["pim"], ext)
        ft = v4.Fitter4(ext, dest(ext), ctx["PA"], ctx["ballp"], ctx["play"], spec, ctx["scal"], pi, tag=f"T3 f{f}")
        ch = ft.chunks(r["par"])
        z = np.log(ch / (1 - ch)) + ft.X @ r["theta"]
        Pr = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        R = ft.R
        pe = r["preds"]["ex_te"]
        pref = pe["p_raw"].to_numpy() if len(pe) == len(ext) else np.full(len(ext), np.nan)
        pchk = ft.agg.p(Pr)
        print(f"fold {f}: {len(ext)} passes, {len(R['opt'])} rows, check vs stored p_raw max|d| "
              f"{np.nanmax(np.abs(pchk - pref)):.2e}, {time.time() - t0:.0f}s", flush=True)
        rows_all.append(pd.DataFrame({"fold": f, "opt_gid": R["opt"] + 10 ** 6 * f, "traj": R["traj"], "w": R["w"],
                                      "T": R["T"], "P": Pr, "pi": pi[R["opt"]], "tx": R["tx"], "ty": R["ty"]}))
        ext.assign(opt_gid=np.arange(len(ext)) + 10 ** 6 * f, fold_fit=f, p_raw_ref=pref).to_parquet(
            C / f"v5pre_T3_ex_f{f}.parquet")
        del ft
    pd.concat(rows_all, ignore_index=True).to_parquet(C / "v5pre_T3_rows.parquet")
    print(f"part b rows done {time.time() - t0:.0f}s")


def part_c():
    """T3 analysis on the cached per-node P (no physics)."""
    Rw = pd.read_parquet(C / "v5pre_T3_rows.parquet")
    E = pd.concat([pd.read_parquet(f) for f in sorted(C.glob((C / "v5pre_T3_ex_f").name + "*.parquet"))], ignore_index=True)
    Dg = pd.read_parquet(C / "step3v4_pass_diag.parquet", columns=K + ["tband", "traj_obs", "is_detected", "sc", "C_p_cal",
                                                                         "x_rec_event", "y_rec_event", "succ"])
    Dg = Dg.rename(columns={"succ": "succ_d", "is_detected": "rec_det"})
    E = E.merge(Dg[K + [c for c in Dg.columns if c not in E.columns]], on=K, how="left")
    print("E rows", len(E), "succ agree", np.mean(E.succ == E.succ_d), "rec_det NaN", E.rec_det.isna().mean())
    gid = E.opt_gid.to_numpy(); n = len(E)
    pos = pd.Series(np.arange(n), index=gid)
    opt = pos.reindex(Rw.opt_gid.to_numpy()).to_numpy()
    P_ = np.clip(Rw.P.to_numpy(), 1e-9, 1); w = Rw.w.to_numpy(); tr = Rw.traj.to_numpy()
    pi = Rw.pi.to_numpy(); lT = np.log(np.clip(Rw["T"].to_numpy(), 0.05, None))
    key = opt * 2 + tr
    y = E.succ.to_numpy().astype(float)
    folds = E.fold_fit.to_numpy()
    lTc = np.nanmedian(lT)

    def agg_pm(a, b):
        tau = np.exp(a + b * (lT - lTc))
        # power mean per (option, trajectory): (sum w P^tau)^(1/tau), tau constant within (opt, traj)? no: per node
        # -> generalised form with per-node tau: exp( sum w log P * ... ) is not defined; use tau of the trajectory centre
        return tau

    # tau per (option, trajectory) from the weighted mean log T of its nodes (q's centre time)
    nk = key.max() + 1
    wl = np.bincount(key, w * lT, minlength=nk) / np.maximum(np.bincount(key, w, minlength=nk), 1e-300)
    lT_k = wl[key]

    def p_of(a, b, mode="pm"):
        if mode == "mean":
            pk = np.bincount(key, w * P_, minlength=nk)
        elif mode == "max":
            pk = np.zeros(nk); np.maximum.at(pk, key, P_)
        else:
            tau = np.exp(a + b * (lT_k - lTc))
            # log-sum-exp form for stability: M = exp( (1/tau) log sum w exp(tau log P) )
            lpz = tau * np.log(P_)
            mx = np.full(nk, -np.inf); np.maximum.at(mx, key, lpz)
            s = np.bincount(key, w * np.exp(lpz - mx[key]), minlength=nk)
            tk = np.bincount(key, tau, minlength=nk) / np.maximum(np.bincount(key, minlength=nk), 1)
            pk = np.exp((mx + np.log(np.maximum(s, 1e-300))) / np.where(tk > 0, tk, 1))
        pk = np.clip(np.nan_to_num(pk), 0, 1)
        po = np.zeros(n)
        first = np.unique(key, return_index=True)
        kk = first[0]; ii = first[1]
        wt = np.where(tr[ii] == 1, pi[ii], 1 - pi[ii])
        np.add.at(po, kk // 2, wt * pk[kk])
        return po

    def platt(praw, trm):
        m = LogisticRegression(C=1e6).fit(lg(praw[trm])[:, None], y[trm])
        return m

    res = {}
    for mode in ["mean", "max"]:
        pr = p_of(0, 0, mode); pc = np.zeros(n)
        for f in np.unique(folds):
            trm = folds != f; m = platt(pr, trm); pc[~trm] = m.predict_proba(lg(pr[~trm])[:, None])[:, 1]
        res[mode] = (pr, pc)
    # power mean: (a, b) and Platt fitted on the other folds (each fold's rows come from its own v4 fold fit)
    pc = np.zeros(n); pars = []
    prof = []
    for f in np.unique(folds):
        trm = folds != f

        def nll(v):
            pr = p_of(v[0], v[1])
            pp = sig(v[2] + v[3] * lg(pr[trm]))
            return ll(y[trm], pp)
        best = None
        for a0 in [-0.5, 0.0, 0.7, 1.5]:
            r = minimize(nll, [a0, 0.0, 0.0, 1.0], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-6, maxiter=600))
            if best is None or r.fun < best.fun:
                best = r
        v = best.x; pars.append(v)
        pr = p_of(v[0], v[1]); pc[~trm] = sig(v[2] + v[3] * lg(pr[~trm]))
        print(f"T3 fold {f}: a {v[0]:.3f} b {v[1]:.3f} (tau at median T {np.exp(v[0]):.2f}) nll {best.fun:.5f}", flush=True)
    res["power mean s(T)"] = (None, pc)
    # constant tau (b = 0)
    pc0 = np.zeros(n); pars0 = []
    for f in np.unique(folds):
        trm = folds != f
        r = minimize(lambda v: ll(y[trm], sig(v[1] + v[2] * lg(p_of(v[0], 0.0)[trm]))), [0.5, 0.0, 1.0],
                     method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-6, maxiter=400))
        pars0.append(r.x); pr = p_of(r.x[0], 0.0); pc0[~trm] = sig(r.x[1] + r.x[2] * lg(pr[~trm]))
    res["power mean const tau"] = (None, pc0)
    # full-data profile of a (b free) with a fixed Platt refit: likelihood-ratio CI for a and b
    for a in np.linspace(-1.0, 3.0, 17):
        for b in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            pr = p_of(a, b)
            m = LogisticRegression(C=1e6).fit(lg(pr)[:, None], y)
            prof.append({"a": a, "b": b, "tau_med": np.exp(a), "nll_full": ll(y, m.predict_proba(lg(pr)[:, None])[:, 1])})
    PF = pd.DataFrame(prof)
    PF["dev_from_min_x2n"] = 2 * len(y) * (PF.nll_full - PF.nll_full.min())
    PF.to_csv(O / "step3v5_pretest_T3_profile.csv", index=False)
    print(PF.sort_values("nll_full").head(8).round(5).to_string())
    print("profile over a at b=0:\n", PF[PF.b == 0][["a", "tau_med", "dev_from_min_x2n"]].round(2).to_string())
    slices = {"all": np.ones(n, bool), "0-10 m": (E.tband == "0-10").to_numpy(), "20-30 m": (E.tband == "20-30").to_numpy(),
              "receiver undetected": (~E.rec_det.astype(bool)).to_numpy(), "lofted (obs)": (E.traj_obs == "lofted").to_numpy(),
              "SC subset": E.sc.notna().to_numpy()}
    rows = []
    for mn, (_, pcal) in res.items():
        for sn, m in slices.items():
            rows.append({"aggregation": mn, "slice": sn, **mets(pcal[m], y[m])})
    for sn, m in slices.items():
        pv = E.C_p_cal.to_numpy()
        mm = m & np.isfinite(pv)
        rows.append({"aggregation": "stored v4 C_p_cal (reference)", "slice": sn, **mets(pv[mm], y[mm])})
    T3 = pd.DataFrame(rows)
    base = T3[T3.aggregation == "mean"].set_index("slice")
    T3["gain_vs_mean"] = T3.slice.map(base.ll) - T3.ll
    T3.to_csv(O / "step3v5_pretest_T3_aggregation.csv", index=False)
    print(T3.round(4).to_string())
    print("fold params a,b mean/sd", np.mean(pars, 0)[:2].round(3), np.std(pars, 0)[:2].round(3),
          " const tau a:", np.mean(pars0, 0)[0].round(3), np.std(pars0, 0)[0].round(3))
    # destination error: weighted destination per option (weights w P^tau) vs reception, successful passes
    am, bm = np.mean(pars, 0)[:2]
    tx, ty = Rw.tx.to_numpy(), Rw.ty.to_numpy()
    out = []
    for nm, wt in [("q mean (w)", w), ("w P", w * P_), (f"w P^tau (tau {np.exp(am):.2f})", w * P_ ** np.exp(am + bm * (lT_k - lTc)))]:
        ww = wt * np.where(tr == 1, pi, 1 - pi)
        sw = np.bincount(opt, ww, minlength=n)
        ex_ = np.bincount(opt, ww * tx, minlength=n) / np.maximum(sw, 1e-300)
        ey_ = np.bincount(opt, ww * ty, minlength=n) / np.maximum(sw, 1e-300)
        err = np.hypot(ex_ - E.x_rec_event.to_numpy(), ey_ - E.y_rec_event.to_numpy())
        s = (y == 1) & np.isfinite(err)
        out.append({"destination": nm, "median_err_succ_m": np.median(err[s]),
                    **{f"median_err_{b}": np.median(err[s & (E.tband == b).to_numpy()]) for b in ["0-10", "10-20", "20-30", "30+"]}})
    # spread scale with T: realised error / q rms by T band on successful passes (ground, q nodes)
    qd = pd.DataFrame({"opt": opt, "tr": tr, "w": w, "tx": tx, "ty": ty, "lT": lT})
    g0 = qd[qd.tr == 0]
    sw = g0.groupby("opt").w.sum()
    mx = (g0.w * g0.tx).groupby(g0.opt).sum() / sw; my = (g0.w * g0.ty).groupby(g0.opt).sum() / sw
    rr = np.sqrt(((g0.w * ((g0.tx - g0.opt.map(mx)) ** 2 + (g0.ty - g0.opt.map(my)) ** 2)).groupby(g0.opt).sum() / sw))
    Tm = np.exp((g0.w * g0.lT).groupby(g0.opt).sum() / sw)
    sp = pd.DataFrame({"q_rms": rr, "T": Tm}).reindex(np.arange(n))
    sp["err"] = np.hypot(sp.index.map(mx.reindex(np.arange(n))) - E.x_rec_event, sp.index.map(my.reindex(np.arange(n))) - E.y_rec_event)
    sp = sp[(y == 1) & (E.traj_obs == "ground").to_numpy() & sp.q_rms.notna().to_numpy()]
    sp["Tb"] = pd.qcut(sp["T"], 6)
    spread = sp.groupby("Tb", observed=True).agg(n=("err", "size"), T_med=("T", "median"), q_rms=("q_rms", "mean"),
                                                 realised_rms=("err", lambda e: np.sqrt((e ** 2).mean())),
                                                 realised_med=("err", "median")).reset_index()
    spread["ratio_q_over_realised"] = spread.q_rms / spread.realised_rms
    fit = np.polyfit(np.log(spread.T_med), np.log(spread.ratio_q_over_realised), 1)
    print("q/realised spread ratio vs log T slope", fit.round(3))
    pd.DataFrame(out).to_csv(O / "step3v5_pretest_T3_destination.csv", index=False)
    spread.drop(columns="Tb").to_csv(O / "step3v5_pretest_T3_spread_T.csv", index=False)
    print(pd.DataFrame(out).round(3).to_string()); print(spread.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="a")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--frame", default="event", choices=["event", "contact"])
    a = ap.parse_args()
    {"a": part_a, "b": lambda: part_b(a.folds), "c": part_c}[a.part]()
