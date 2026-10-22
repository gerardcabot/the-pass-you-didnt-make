"""Step 3 v8 pre-test (post-hoc, frozen v7): (a) learned lofted landing-spread law, (b) execution / out-of-play term.

Read-only inputs: outputs/cache/snap_v7 (v7 OOF pass diag + options), step3v6_diag_slim.pkl (q per fold),
step1c_passes, step1c_players, step3v5_ball_frames, step3v5_ball_flight. Criteria: outputs/step3v8_pretest.md (sec. 0).
Does NOT read step3v7_fits.pkl. Memory-light (< ~500 MB).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
C = OUT / "cache"
KEY = ["match_id", "event_id"]
B = 2000            # NUMERIC: bootstrap replicates
SEED = 0            # NUMERIC
FLOOR = 1e-6        # NUMERIC: probability clip
MIN_SPEED = 0.1     # REGLA of the v4 q frame (V4_Q_FRAME_MIN_SPEED), part of q's shape as fitted
EPS_BOUNDS = [(-10, 10), (0.01, 5), (-12, 4), (-6, 6), (-8, 8)]  # REGLA wide bounds: a, b, e0, e1, e2
LAW_BOUNDS = {"power": [(np.log(0.1), np.log(50)), (-3, 3)],                    # log sigma0, gamma
              "sat": [(np.log(0.1), np.log(100)), (np.log(0.5), np.log(500))],  # log sigma_max, log l
              "power_shift": [(np.log(0.1), np.log(50)), (-3, 3), (-20, 20)]}   # + along-pass shift delta (m)
PFX = OUT / "step3v8_pretest"


def lg(p):
    p = np.clip(p, FLOOR, 1 - FLOOR)
    return np.log(p / (1 - p))


def sg(x):
    return 1 / (1 + np.exp(-x))


def nll(y, p):
    p = np.clip(p, FLOOR, 1 - FLOOR)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(delta, mid, seed=SEED):
    g = pd.DataFrame({"m": mid, "d": delta}).groupby("m")["d"].agg(["sum", "count"])
    S, N = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(S), (B, len(S)))
    bs = S[idx].sum(1) / N[idx].sum(1)
    est = S.sum() / N.sum()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / B)
    return est, lo, hi, p, bs.std()


# ------------------------------------------------------------------ q shape (v4 q, fold theta)
def qshape(th, x, y, vx, vy, bx, by, T, hdr):
    vx, vy = np.nan_to_num(vx), np.nan_to_num(vy)
    sp = np.hypot(vx, vy)
    db = np.maximum(np.hypot(bx - x, by - y), 1e-9)
    mv = sp > MIN_SPEED
    ux = np.where(mv, vx / np.maximum(sp, 1e-9), (bx - x) / db)
    uy = np.where(mv, vy / np.maximum(sp, 1e-9), (by - y) / db)
    ls = th["b_T"] * np.log(np.maximum(T, 1e-6)) + th["b_s"] * sp + th["b_h"] * hdr
    sa, sp_ = np.exp(th["a_al"] + ls), np.exp(th["a_pe"] + ls)
    k, w = float(np.exp(th["tau"])), float(sg(th["omega"]))
    V = ((1 - w) + w * k * k) * (sa ** 2 + sp_ ** 2)
    return dict(cx=x + th["kappa"] * vx * T, cy=y + th["kappa"] * vy * T, cvx=x + vx * T, cvy=y + vy * T,
                ux=ux, uy=uy, sa=sa, sp=sp_, k=k, w=w, V=V)


def q_ll(ea, ep, sa, sp_, k, w, m):
    sa, sp_ = sa * m, sp_ * m
    l1 = -0.5 * ((ea / sa) ** 2 + (ep / sp_) ** 2) - np.log(2 * np.pi * sa * sp_)
    l2 = -0.5 * ((ea / (k * sa)) ** 2 + (ep / (k * sp_)) ** 2) - np.log(2 * np.pi * k * k * sa * sp_)
    return np.logaddexp(np.log1p(-w) + l1, np.log(w) + l2)


def sigma_law(form, v, d, dref):
    if form in ("power", "power_shift"):
        return np.exp(v[0]) * (d / dref) ** v[1]
    return np.exp(v[0]) * (1 - np.exp(-d / np.exp(v[1])))


def errs(L, v, form):
    dl = v[2] if form == "power_shift" else 0.0
    ex, ey = L["ex"] - dl * L["upx"], L["ey"] - dl * L["upy"]
    return ex * L["ux"] + ey * L["uy"], -ex * L["uy"] + ey * L["ux"]


def fit_law(form, L, dref):
    def f(v):
        m = sigma_law(form, v, L["dist"], dref) / L["rms"]
        return -q_ll(*errs(L, v, form), L["sa"], L["sp"], L["k"], L["w"], m).mean()
    starts = {"power": [[np.log(5), 0.5], [np.log(3), 0.0]], "sat": [[np.log(6), np.log(15)], [np.log(10), np.log(40)]],
              "power_shift": [[np.log(5), 0.5, 0.0], [np.log(3), 0.0, -3.0]]}[form]
    best = min((minimize(f, s, method="L-BFGS-B", bounds=LAW_BOUNDS[form]) for s in starts), key=lambda r: r.fun)
    atb = [i for i, (lo, hi) in enumerate(LAW_BOUNDS[form]) if min(abs(best.x[i] - lo), abs(best.x[i] - hi)) < 0.01 * (hi - lo)]
    return best.x, atb


def ll_law(form, v, L, dref):
    m = 1.0 if form == "v7" else sigma_law(form, v, L["dist"], dref) / L["rms"]
    return q_ll(*errs(L, v if form != "v7" else [0, 0, 0], form), L["sa"], L["sp"], L["k"], L["w"], m)


# ------------------------------------------------------------------ calibration / epsilon
def fit_platt(Lp, y):
    r = minimize(lambda v: nll(y, sg(v[0] + v[1] * Lp)).mean(), [0, 1], method="L-BFGS-B", bounds=EPS_BOUNDS[:2])
    return r.x


def eps_pred(v, Lp, pi, Tg, Tl, e2on):
    a, b, e0, e1 = v[:4]
    e2 = v[4] if e2on else 0.0
    eb = (1 - pi) * sg(e0 + e1 * np.log(Tg)) + pi * sg(e0 + e1 * np.log(Tl) + e2)
    return sg(a + b * Lp) * (1 - eb)


def fit_eps(Lp, y, pi, Tg, Tl, e2on):
    bnd = EPS_BOUNDS if e2on else EPS_BOUNDS[:4]
    f = lambda v: nll(y, eps_pred(v, Lp, pi, Tg, Tl, e2on)).mean()
    s0 = [[0, 1, -3, 0, 0], [0, 1, -1, 1, 0], [0.5, 1, -6, 0, 2]]
    best = min((minimize(f, s[:len(bnd)], method="L-BFGS-B", bounds=bnd) for s in s0), key=lambda r: r.fun)
    atb = [n for n, xi, (lo, hi) in zip(["a", "b", "e0", "e1", "e2"], best.x, bnd)
           if min(abs(xi - lo), abs(xi - hi)) < 0.01 * (hi - lo)]
    return best.x, best.fun * len(y), atb


def fit_eps_aic(Lp, y, pi, Tg, Tl):
    v4_, n4, b4 = fit_eps(Lp, y, pi, Tg, Tl, False)
    v5_, n5, b5 = fit_eps(Lp, y, pi, Tg, Tl, True)
    if 2 * 5 + 2 * n5 < 2 * 4 + 2 * n4:
        return v5_, True, b5
    return np.r_[v4_, 0.0], False, b4


# ------------------------------------------------------------------ landing points
def landing(b, zp):
    rows = []
    for (mid, eid), g in b.groupby(KEY, sort=False):
        z = g["z"].to_numpy()
        fin = np.isfinite(z)
        if not fin.any():
            continue
        x, y, det = g["x"].to_numpy(), g["y"].to_numpy(), g["detected"].to_numpy().astype(bool)
        ka = int(np.nanargmax(z))
        if z[ka] <= zp:
            rows.append((mid, eid, x[-1], y[-1], "low", bool(det[-1])))
            continue
        after = np.flatnonzero((np.arange(len(z)) > ka) & (z <= zp))
        if not len(after):
            rows.append((mid, eid, x[-1], y[-1], "air", bool(det[-1])))
            continue
        j = after[0]
        if np.isfinite(z[j - 1]) and z[j - 1] > zp:
            f = (z[j - 1] - zp) / (z[j - 1] - z[j])
            rows.append((mid, eid, x[j - 1] + f * (x[j] - x[j - 1]), y[j - 1] + f * (y[j] - y[j - 1]), "descent",
                         bool(det[j] and det[j - 1])))
        else:
            rows.append((mid, eid, x[j], y[j], "descent", bool(det[j])))
    return pd.DataFrame(rows, columns=KEY + ["lx", "ly", "ltype", "ldet"])


def main():
    log = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    dcols = KEY + ["player_targeted_id", "fold", "succ", "traj_obs", "lofted_type", "tband", "dist", "is_header", "sc",
                   "C_pi_lofted", "C_p_cal", "C_p_raw", "C_p_centre_cal", "C_q_rms", "C_T_centre_lofted",
                   "C_T_centre_ground", "C_exp_x_lofted", "C_exp_y_lofted", "x_rec_event", "y_rec_event"]
    d = pd.read_parquet(C / "snap_v7" / "step3v7_pass_diag.parquet", columns=dcols)
    d = d[d["C_p_cal"].notna()].reset_index(drop=True)
    d["lofted"] = (d["traj_obs"] == "lofted")
    for c in ["C_T_centre_ground", "C_T_centre_lofted"]:
        d[c] = d[c].fillna(d[c].median()).clip(lower=1e-3)
    p1 = pd.read_parquet(C / "step1c_passes.parquet", columns=KEY + ["ball_x", "ball_y", "is_header"])
    p1 = p1.rename(columns={"is_header": "hdr"})
    pl = pd.read_parquet(C / "step1c_players.parquet", columns=KEY + ["player_id", "x", "y", "vx", "vy"])
    pl["player_id"] = pl["player_id"].astype(float)
    d["player_targeted_id"] = d["player_targeted_id"].astype(float)
    d = d.merge(p1, on=KEY, how="left").merge(
        pl.rename(columns={"player_id": "player_targeted_id"}), on=KEY + ["player_targeted_id"], how="left")
    d["hdr"] = d["hdr"].fillna(False).astype(float)
    say(f"passes {len(d)}, lofted {d.lofted.sum()}, receiver state missing {d.x.isna().sum()}")
    slim = pickle.load(open(C / "step3v6_diag_slim.pkl", "rb"))
    folds = sorted(d["fold"].unique())
    qf = {f: slim[("C", "cv5", f)]["q"] for f in folds}
    qfull = slim[("C", "full", "all")]["q"]

    # per-pass q geometry with the fold q
    G = {}
    for f in folds:
        s = (d["fold"] == f).to_numpy()
        a = d[s]
        gl = qshape(qf[f]["lofted"]["theta"], a.x.values, a.y.values, a.vx.values, a.vy.values, a.ball_x.values,
                    a.ball_y.values, a.C_T_centre_lofted.values, a.hdr.values)
        gg = qshape(qf[f]["ground"]["theta"], a.x.values, a.y.values, a.vx.values, a.vy.values, a.ball_x.values,
                    a.ball_y.values, a.C_T_centre_ground.values, a.hdr.values)
        for kk in ["cx", "cy", "cvx", "cvy", "ux", "uy", "sa", "sp", "V"]:
            G.setdefault(kk, np.full(len(d), np.nan))[s] = gl[kk]
        G.setdefault("k", np.full(len(d), np.nan))[s] = gl["k"]
        G.setdefault("w", np.full(len(d), np.nan))[s] = gl["w"]
        G.setdefault("Vg", np.full(len(d), np.nan))[s] = gg["V"]
    for kk, v in G.items():
        d["q_" + kk] = v
    d["rms_l"] = np.sqrt(d["q_V"])
    L0 = d[d.lofted]
    val = {"centre_vs_C_exp_lofted_median_m": float(np.nanmedian(np.hypot(L0.q_cx - L0.C_exp_x_lofted, L0.q_cy - L0.C_exp_y_lofted))),
           "corr_rms_l_vs_C_q_rms_lofted": float(L0[["rms_l", "C_q_rms"]].corr().iloc[0, 1]),
           "median_ratio_rms_l_over_C_q_rms_lofted": float(np.nanmedian(L0.rms_l / L0.C_q_rms)),
           "corr_rms_mix_vs_C_q_rms_all": float(np.corrcoef(np.sqrt((1 - d.C_pi_lofted) * d.q_Vg + d.C_pi_lofted * d.q_V),
                                                            d.C_q_rms)[0, 1]),
           "platt_identity_max_abs_dlogit": float(np.max(np.abs(lg(d.C_p_cal) - lg(d.C_p_raw))))}
    say("validation", val)

    # ---------------------------------------------------------- T1 landing
    cst = pd.read_csv(OUT / "step3v4_constants.csv")
    zp = float(cst[cst.iloc[:, 0] == "V4_PLAY_TIME_Z (fitted)"].iloc[0, 2])
    bfl = pd.read_parquet(C / "step3v5_ball_flight.parquet", columns=KEY + ["next_pp_lag_frames", "z_at_next_pp"])
    keys = d.loc[d.lofted, KEY]
    zp_alt = float(np.nanmedian(bfl.merge(keys, on=KEY)["z_at_next_pp"]))
    bf = pd.read_parquet(C / "step3v5_ball_frames.parquet", columns=KEY + ["k", "x", "y", "z", "detected"])
    bf = bf.merge(keys, on=KEY).merge(bfl[KEY + ["next_pp_lag_frames"]], on=KEY)
    bf = bf[(bf.k >= 0) & (bf.k <= bf.next_pp_lag_frames)].sort_values(KEY + ["k"])
    say(f"z_play {zp:.3f} (V4_PLAY_TIME_Z), alt {zp_alt:.3f}; ball-frame passes {bf.groupby(KEY).ngroups}")
    lands = {}
    for tag, z_ in [("main", zp), ("alt", zp_alt)]:
        lands[tag] = landing(bf, z_)
    del bf
    d = d.merge(lands["main"], on=KEY, how="left")
    d["ex"], d["ey"] = d.lx - d.q_cx, d.ly - d.q_cy
    d["ea"] = d.ex * d.q_ux + d.ey * d.q_uy
    d["ep"] = -d.ex * d.q_uy + d.ey * d.q_ux
    d["err_c"] = np.hypot(d.ex, d.ey)
    d["err_cv"] = np.hypot(d.lx - d.q_cvx, d.ly - d.q_cvy)
    dc = np.maximum(np.hypot(d.q_cx - d.ball_x, d.q_cy - d.ball_y), 1e-6)
    d["upx"], d["upy"] = (d.q_cx - d.ball_x) / dc, (d.q_cy - d.ball_y) / dc
    d["e_along"] = d.ex * d.upx + d.ey * d.upy
    d["e_perp"] = -d.ex * d.upy + d.ey * d.upx
    d["err_rec"] = np.hypot(d.x_rec_event - d.q_cx, d.y_rec_event - d.q_cy)
    d["land_to_rec"] = np.hypot(d.x_rec_event - d.lx, d.y_rec_event - d.ly)
    L = d[d.lofted].copy()
    L["ltype"] = L["ltype"].fillna("none")
    cov = L.groupby(["succ", "ltype"]).size().unstack(fill_value=0)
    cov["n"] = cov.sum(1)
    cov = pd.concat([cov, L.groupby("succ")["ldet"].mean().rename("share_detected")], axis=1)
    cov.loc["all"] = list(L.groupby("ltype").size().reindex(cov.columns[:-2], fill_value=0)) + [len(L), L["ldet"].mean()]
    cov.to_csv(f"{PFX}_landing_coverage.csv")
    say("coverage\n", cov)
    La = lands["alt"].merge(L[KEY + ["succ"]], on=KEY)
    say("alt z_play: descent share", float((La.ltype == "descent").mean()), "n", len(La))
    use = L[(L.ltype == "descent") & L.err_c.notna()].copy()
    use["dq"] = pd.qcut(use["dist"], 4)
    bias = use.groupby(["dq", "succ"], observed=True).agg(n=("err_c", "size"), med_err_centre=("err_c", "median"),
                                                          med_err_cv=("err_cv", "median"), med_rms_l=("rms_l", "median"),
                                                          rms_err=("err_c", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                                                          med_e_along=("e_along", "median"),
                                                          med_abs_e_perp=("e_perp", lambda e: float(np.median(np.abs(e)))),
                                                          med_err_rec=("err_rec", "median"),
                                                          med_land_to_rec=("land_to_rec", "median"))
    bias["ratio_med_err_over_rms"] = bias.med_err_centre / bias.med_rms_l
    bias.to_csv(f"{PFX}_bias.csv")
    say("bias\n", bias.round(2))

    # ---------------------------------------------------------- T2 law
    def LD(df):
        return {k: df[c].to_numpy(float) for k, c in
                [("ex", "ex"), ("ey", "ey"), ("ux", "q_ux"), ("uy", "q_uy"), ("upx", "upx"), ("upy", "upy"), ("sa", "q_sa"), ("sp", "q_sp"), ("k", "q_k"), ("w", "q_w"), ("rms", "rms_l"),
                 ("dist", "dist")]}
    lawrows, oofll = [], {f_: np.full(len(use), np.nan) for f_ in ["v7", "power", "sat", "power_shift"]}
    laws = {}
    for f in folds:
        tr, te = (use.fold != f).to_numpy(), (use.fold == f).to_numpy()
        dref = float(d.loc[d.lofted & (d.fold != f), "dist"].median())
        Ltr, Lte = LD(use[tr]), LD(use[te])
        oofll["v7"][te] = ll_law("v7", None, Lte, dref)
        for form in ["power", "sat", "power_shift"]:
            v, atb = fit_law(form, Ltr, dref)
            laws[(form, f)] = (v, dref)
            oofll[form][te] = ll_law(form, v, Lte, dref)
            lawrows.append(dict(fold=f, form=form, p1=np.exp(v[0]), p2=np.exp(v[1]) if form == "sat" else v[1],
                                p3=v[2] if form == "power_shift" else np.nan,
                                d_ref=dref, at_bound=atb, oof_ll_mean=oofll[form][te].mean(),
                                v7_oof_ll_mean=oofll["v7"][te].mean()))
    dref_all = float(d.loc[d.lofted, "dist"].median())
    for tag, sub in [("full_all", use), ("full_succ_only", use[use.succ == 1]), ("full_fail_only", use[use.succ == 0]),
                     ("full_detected_only", use[use.ldet == True])]:
        for form in ["power", "sat", "power_shift"]:
            v, atb = fit_law(form, LD(sub), dref_all)
            if tag == "full_all":
                laws[(form, "full")] = (v, dref_all)
            lawrows.append(dict(fold=tag, form=form, p1=np.exp(v[0]), p2=np.exp(v[1]) if form == "sat" else v[1],
                                p3=v[2] if form == "power_shift" else np.nan,
                                d_ref=dref_all, at_bound=atb, n=len(sub)))
    lawdf = pd.DataFrame(lawrows)
    mids = use.match_id.to_numpy()
    cmp = {}
    for a_, b_ in [("power", "v7"), ("sat", "v7"), ("sat", "power"), ("power_shift", "power")]:
        cmp[f"{a_}-{b_}"] = boot(oofll[a_] - oofll[b_], mids)
    say("law per fold\n", lawdf.round(3).to_string())
    say("OOF landing ll mean diffs (est, lo, hi, p, se):", {k: tuple(round(x, 4) for x in v) for k, v in cmp.items()})
    form_sel = "power" if np.nansum(oofll["power"]) >= np.nansum(oofll["sat"]) else "sat"
    say("selected form:", form_sel)
    lawdf.to_csv(f"{PFX}_law.csv", index=False)
    pd.DataFrame([dict(comparison=k, est=v[0], lo=v[1], hi=v[2], p=v[3]) for k, v in cmp.items()]).to_csv(
        f"{PFX}_law_oof_compare.csv", index=False)
    vfull, _ = laws[(form_sel, "full")]
    bl = use.groupby("dq", observed=True).agg(n=("dist", "size"), med_d=("dist", "median"), med_rms_v7=("rms_l", "median"),
                                              med_err=("err_c", "median"),
                                              rms_err=("err_c", lambda e: float(np.sqrt(np.mean(e ** 2)))))
    for form in ["power", "sat"]:
        bl[f"sigma_{form}_at_med_d"] = sigma_law(form, laws[(form, "full")][0], bl.med_d.to_numpy(), dref_all)
    bl.to_csv(f"{PFX}_law_by_length.csv")
    say("law by length\n", bl.round(2))

    # ---------------------------------------------------------- T3 / T4 / T5
    y, pi = d.succ.to_numpy(float), d.C_pi_lofted.to_numpy(float)
    Praw, Pc = d.C_p_raw.to_numpy(float), d.C_p_centre_cal.to_numpy(float)
    Vl, Vg = d.q_V.to_numpy(float), d.q_Vg.to_numpy(float)
    Tg, Tl = d.C_T_centre_ground.to_numpy(float), d.C_T_centre_lofted.to_numpy(float)
    Pnew = np.full(len(d), np.nan)
    for f in folds:
        s = (d.fold == f).to_numpy()
        v, dref = laws[(form_sel, f)]
        m = sigma_law(form_sel, v, d.dist.to_numpy()[s], dref) / np.sqrt(Vl[s])
        Pnew[s] = Praw[s] + (Praw[s] - Pc[s]) * pi[s] * Vl[s] * (m ** 2 - 1) / ((1 - pi[s]) * Vg[s] + pi[s] * Vl[s])
    Pnew = np.clip(np.nan_to_num(Pnew, nan=0.5), FLOOR, 1 - FLOOR)
    mm = np.full(len(d), np.nan)
    for f in folds:
        s_ = (d.fold == f).to_numpy()
        v, dref = laws[(form_sel, f)]
        mm[s_] = sigma_law(form_sel, v, d.dist.to_numpy()[s_], dref) / np.sqrt(Vl[s_])
    d["m"] = mm
    mq = d[d.lofted].groupby("tband")["m"].quantile([0.25, 0.5, 0.75]).unstack().round(2)
    mq.to_csv(f"{PFX}_m_by_band.csv")
    say("m = sigma_new / rms_v7 (lofted) by tband\n", mq, "\nshare m>1 lofted", float((d.m[d.lofted] > 1).mean()))
    pa, pb, pab, pp, prel = (np.full(len(d), np.nan) for _ in range(5))
    Prel = np.full(len(d), np.nan)
    lof = d.lofted.to_numpy()
    for f in folds:
        s_, tr_ = (d.fold == f).to_numpy(), (d.fold != f).to_numpy()
        mrel = mm[s_] / np.median(mm[tr_ & lof])  # level renormalised to v7 on the training lofted passes
        Prel[s_] = Praw[s_] + (Praw[s_] - Pc[s_]) * pi[s_] * Vl[s_] * (mrel ** 2 - 1) / ((1 - pi[s_]) * Vg[s_] + pi[s_] * Vl[s_])
    Prel = np.clip(np.nan_to_num(Prel, nan=0.5), FLOOR, 1 - FLOOR)
    epsrows = []
    for f in folds:
        tr, te = (d.fold != f).to_numpy(), (d.fold == f).to_numpy()
        ab0 = fit_platt(lg(d.C_p_cal.to_numpy(float)[tr]), y[tr])
        pp[te] = sg(ab0[0] + ab0[1] * lg(d.C_p_cal.to_numpy(float)[te]))
        abr = fit_platt(lg(Prel[tr]), y[tr])
        prel[te] = sg(abr[0] + abr[1] * lg(Prel[te]))
        ab = fit_platt(lg(Pnew[tr]), y[tr])
        pa[te] = sg(ab[0] + ab[1] * lg(Pnew[te]))
        for tag, base, outv in [("b", d.C_p_cal.to_numpy(float), pb), ("ab", Pnew, pab)]:
            v, e2on, atb = fit_eps_aic(lg(base[tr]), y[tr], pi[tr], Tg[tr], Tl[tr])
            outv[te] = eps_pred(v, lg(base[te]), pi[te], Tg[te], Tl[te], True)
            eb = (1 - pi[te]) * sg(v[2] + v[3] * np.log(Tg[te])) + pi[te] * sg(v[2] + v[3] * np.log(Tl[te]) + v[4])
            epsrows.append(dict(cand=tag, fold=f, a=v[0], b=v[1], e0=v[2], e1=v[3], e2=v[4], e2_kept=e2on, at_bound=atb,
                                mean_eps_test=eb.mean(), mean_eps_test_lofted=eb[d.lofted.to_numpy()[te]].mean()))
        epsrows.append(dict(cand="a_platt", fold=f, a=ab[0], b=ab[1]))
    epsdf = pd.DataFrame(epsrows)
    epsdf.to_csv(f"{PFX}_eps.csv", index=False)
    say("eps / platt per fold\n", epsdf.round(3).to_string())
    ll0 = nll(y, d.C_p_cal.to_numpy(float))
    slices = [("all passes", np.ones(len(d), bool)), ("all lofted", d.lofted.to_numpy())]
    for lt in ["long switch", "cross into the box", "long ball from own third", "goalkeeper distribution",
               "flick-on / passer header", "other lofted"]:
        slices.append((lt, (d.lofted & (d.lofted_type == lt)).to_numpy()))
    for tb in ["0-10", "20-30"]:
        slices.append((f"lofted {tb} m", (d.lofted & (d.tband == tb)).to_numpy()))
    rows, mid = [], d.match_id.to_numpy()
    for cand, p_ in [("a", pa), ("b", pb), ("a+b", pab), ("control: Platt refit only", pp),
                     ("EXPLORATORY a-rel (length slope only)", prel)]:
        dl = nll(y, p_) - ll0
        for name, s in slices:
            est, lo, hi, p, se = boot(dl[s], mid[s])
            rows.append(dict(cand=cand, slice=name, n=int(s.sum()), ll_v7=ll0[s].mean(), delta=est, lo=lo, hi=hi, p=p,
                             se=se, mde=(norm.ppf(0.975) + norm.ppf(0.8)) * se))
    dt = pd.DataFrame(rows)
    al = dt[(dt.slice == "all lofted") & dt.cand.isin(["a", "b", "a+b"])].sort_values("p")
    thr = {c: 0.05 / (3 - i) for i, c in enumerate(al.cand)}
    holm_ok, stop = {"control: Platt refit only": False, "EXPLORATORY a-rel (length slope only)": False}, False
    for c, p_, dlt in zip(al.cand, al.p, al.delta):  # standard Holm step-down on two-sided p, then require delta < 0
        rej = (not stop) and p_ <= thr[c]
        stop = stop or not rej
        holm_ok[c] = bool(rej and dlt < 0)
    ov = dt[dt.slice == "all passes"].set_index("cand")
    dt["holm_thr"] = dt.cand.map(thr)
    dt["accepted"] = dt.cand.map(lambda c: bool(holm_ok[c] and ov.loc[c, "lo"] <= 0))
    dt.to_csv(f"{PFX}_delta.csv", index=False)
    say("delta\n", dt.round(4).to_string())

    # ---------------------------------------------------------- T6 options
    oc = KEY + ["player_id", "is_receiver", "sc_xpass_completion", "p", "p_full", "p_raw_full", "p_centre_cal_full",
                "pi_lofted_full", "dest_T", "dist"]
    o = pd.read_parquet(C / "snap_v7" / "step3v7_option_psuccess.parquet", columns=oc)
    o["player_id"] = o["player_id"].astype(float)
    o = o.merge(p1, on=KEY, how="left").merge(pl, on=KEY + ["player_id"], how="left")
    o["hdr"] = o["hdr"].fillna(False).astype(float)
    To = o.dest_T.fillna(o.dest_T.median()).clip(lower=1e-3).to_numpy()
    gl = qshape(qfull["lofted"]["theta"], o.x.values, o.y.values, o.vx.values, o.vy.values, o.ball_x.values,
                o.ball_y.values, To, o.hdr.values)
    gg = qshape(qfull["ground"]["theta"], o.x.values, o.y.values, o.vx.values, o.vy.values, o.ball_x.values,
                o.ball_y.values, To, o.hdr.values)
    pio, Pro, Pco = o.pi_lofted_full.to_numpy(float), o.p_raw_full.to_numpy(float), o.p_centre_cal_full.to_numpy(float)
    m = sigma_law(form_sel, vfull, o.dist.to_numpy(float), dref_all) / np.sqrt(gl["V"])
    Pno = np.clip(np.nan_to_num(Pro + (Pro - Pco) * pio * gl["V"] * (m ** 2 - 1) / ((1 - pio) * gg["V"] + pio * gl["V"]),
                                nan=0.5), FLOOR, 1 - FLOOR)
    r = o.is_receiver.astype(bool).to_numpy()
    yo = o[KEY].merge(d[KEY + ["succ"]], on=KEY, how="left")["succ"].to_numpy(float)
    fitm = r & np.isfinite(yo)
    ab = fit_platt(lg(Pno[fitm]), yo[fitm])
    po_a = sg(ab[0] + ab[1] * lg(Pno))
    out = {"v7 (p_full)": o.p_full.to_numpy(float), "v7 OOF (p)": o.p.to_numpy(float), "a": po_a}
    for tag, base in [("b", o.p_full.to_numpy(float)), ("a+b", po_a)]:
        dd = d.merge(o.loc[r, KEY].assign(_i=np.flatnonzero(r)), on=KEY)
        bb = base[dd._i.to_numpy()]
        v, _, _ = fit_eps_aic(lg(bb), dd.succ.to_numpy(float), dd.C_pi_lofted.to_numpy(float),
                              dd.C_T_centre_ground.to_numpy(float), dd.C_T_centre_lofted.to_numpy(float))
        out[tag] = eps_pred(v, lg(base), pio, To, To, True)
        say(f"options eps full fit {tag}:", np.round(v, 3))
    sc = o.sc_xpass_completion.to_numpy(float)
    ok = np.isfinite(sc)
    top0 = o.assign(_p=out["v7 (p_full)"]).groupby(KEY)["_p"].idxmax()
    orow = []
    for tag, pv in out.items():
        topk = o.assign(_p=pv).groupby(KEY)["_p"].idxmax()
        orow.append(dict(model=tag, spearman_sc=spearmanr(pv[ok], sc[ok])[0], mae_sc=np.mean(np.abs(pv[ok] - sc[ok])),
                         top_change_vs_v7=float((topk != top0).mean()), n_opts=int(ok.sum()), n_passes=len(top0)))
    odf = pd.DataFrame(orow)
    odf.to_csv(f"{PFX}_options.csv", index=False)
    say("options\n", odf.round(4).to_string())
    pd.Series(val).to_csv(f"{PFX}_validation.csv")
    (OUT / "step3v8_pretest_log.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
