"""Step 3 v6 diagnosis (no full fits): (1) pressure-kernel bandwidth at its bound, (2) physics drift v5 -> v6.

Stages (one process each, memory-light):
  slim    v6 fit cache -> small record file (par, theta, spec, pim, q, dn) for C6 / C6x fits
  dump    physics FROZEN at each C6 fit (5 folds + full): per executed pass logit p_agg (v5 node block, theta_C of
          that fit), pi, C6 eta; opponent-passer distances. -> outputs/cache/step3v6_diag_dump.parquet / _dp.npy
  p1      problem 1 (no setup): correlates of the large-h kernel; OOF comparison of pressure specs with the option
          layer re-fitted per fold (ell = logit p_agg of the fold's C6 fit, frozen)
  kind    independent kappa_def: first-touch team of lofted balls vs distance advantage (tracking + events only)
  p2grid  problem 2: 2-D (kappa_def, t_react) grid, other physics at C6 full; inner block re-fitted per sub-model
          (factor groups switched off by fixing their parameters at 0); OOF check of an anchored kappa
  p23     unchosen options v5 vs v6 (P distributions, per-pass Spearman, argmax changes, SkillCorner agreement)
v6 / v5 / v4 are imported; nothing in scripts/step3v*_pass_success.py or src/ is modified.
"""
import argparse
import gc
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
import step3v6_pass_success as v6  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402

v4, v5, v3, v2, P = v6.v4, v6.v5, v6.v3, v6.v2, v6.P
KEY = v6.KEY
OUT = OUTPUT_DIR
CC = OUT / "cache"
SLIM = CC / "step3v6_diag_slim.pkl"
DUMP = CC / "step3v6_diag_dump.parquet"
DPN = CC / "step3v6_diag_dp.npy"
FLOOR = v6.FLOOR
CLIP = v4.CLIP
sig = v6.sig


def log(*a):
    v4.log(*a)


def logit(p):
    p = np.clip(p, FLOOR, 1 - FLOOR)
    return np.log(p / (1 - p))


def boot(delta, mids):
    return v6._boot(np.asarray(delta, float), np.asarray(mids))


# ============================================================================================ slim
def stage_slim():
    with open(v4.FITS_PKL, "rb") as fh:
        f = pickle.load(fh)
    keep = {}
    for k, r in f.items():
        if isinstance(k, tuple) and len(k) == 3 and k[0] in ("C", "C6x") and isinstance(r, dict) and "par" in r:
            keep[k] = {x: r.get(x) for x in ["model", "label", "fold", "spec", "par", "theta", "pim", "cols", "q", "dn",
                                             "platt", "n_train", "nll"]}
            log(k, {a: round(float(b), 4) for a, b in r["par"].items()}, "n_train", r.get("n_train"))
    del f
    gc.collect()
    with open(SLIM, "wb") as fh:
        pickle.dump(keep, fh)
    log("slim ->", SLIM, len(keep))


def load_slim():
    with open(SLIM, "rb") as fh:
        return pickle.load(fh)


def setup_all():
    p, o, ex, ctx, learned, btab = v6.setup6(None)
    v6.V6F = v6.load_or_build_features(o, ctx["PA"], v6.FEAT_PQ)
    ctx["v6F"] = v6.V6F
    matches = np.sort(o["match_id"].unique())
    fold_of = v2.make_folds(matches, P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    ex["fold"] = ex["match_id"].map(fold_of)
    del p, btab
    gc.collect()
    return o, ex, ctx, sorted(set(fold_of.values()))


def make_fitter(r, ex, ctx, tag):
    dest = v4.dest_of_fit(r, ctx)
    pi = v3.traj_prior_apply(r["pim"], ex)
    ft = v6.Fitter6(ex, dest(ex), ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"], pi, tag=tag)
    return ft, pi


def ell_of(ft, ch, th):
    chv = np.asarray(ch, float)
    Pp = sig(np.log(chv / (1 - chv)) + ft.X @ th[:ft.k])
    pa, _ = ft.agg.p_and_jac(Pp, Pp * (1 - Pp), ft.X)
    return logit(pa)


# ============================================================================================ dump
def stage_dump():
    t0 = time.time()
    fits = load_slim()
    o, ex, ctx, folds = setup_all()
    log("setup done", f"{time.time() - t0:.0f}s", len(ex))
    D = ex[KEY + ["oidx", "fold", "succ", "log_dist", "match_id"]].copy().reset_index(drop=True)
    D = D.loc[:, ~D.columns.duplicated()]
    S = v6.V6F.loc[ex["oidx"].to_numpy()]
    for c in v6.STATIC:
        D[c] = S[c].to_numpy(float)
    dp = S[[c for c in S.columns if c.startswith("dp_")]].to_numpy(np.float32)
    np.save(DPN, dp)
    for key in [("C", "cv5", f) for f in folds] + [("C", "full", "all")]:
        t1 = time.time()
        r = fits[key]
        tag = "full" if key[1] == "full" else f"f{key[2]}"
        ft, pi = make_fitter(r, ex, ctx, tag)
        ch = ft.chunks(r["par"])
        th = np.asarray(r["theta"], float)
        ell = ell_of(ft, ch, th)
        eta, T, _ = ft.L.eta(ell, th[ft.k:], getattr(ch, "dynF", None))
        li = ft.nll(th, ch, per_pass=True)[0]
        D[f"ell_{tag}"], D[f"pi_{tag}"], D[f"eta_{tag}"] = ell, pi, eta
        chk = np.abs(np.log(np.clip(sig(eta), CLIP, 1 - CLIP)) * D["succ"] + np.log(np.clip(1 - sig(eta), CLIP, 1 - CLIP)) * (1 - D["succ"]) - li).max()
        log(key, "dump", f"{time.time() - t1:.0f}s", "mean nll", round(float(-li.mean()), 5), "recompute err", chk,
            "layer names", ft.L.names)
        if key == ("C", "full", "all"):
            # timing probe for the p2 grid: one inner re-fit at the fitted physics
            t2 = time.time()
            ft.fit_mu(ch, th)
            log("TIMING inner fit_mu (C6, full data)", f"{time.time() - t2:.1f}s", "chunks", f"{t2 - t1:.0f}s (incl. build)")
        del ft, ch
        gc.collect()
    D.to_parquet(DUMP, index=False)
    log("dump ->", DUMP, f"{time.time() - t0:.0f}s")


# ============================================================================================ p1
class Layer:
    """eta = exp(Bt a) * ell + Z b + sum_j beta_j K(h_j); K(h) = sum_opp exp(-d^2 / 2h^2) (dp = opp-passer dist)."""

    def __init__(self, ell, Bt, Z, D2, fin, n_kern):
        self.ell, self.Bt, self.Z, self.D2, self.fin, self.nk = ell, Bt, Z, D2, fin, n_kern

    def unpack(self, th):
        a = th[:4]
        b = th[4:4 + self.Z.shape[1]]
        ks = th[4 + self.Z.shape[1]:].reshape(-1, 2) if self.nk else np.zeros((0, 2))
        return a, b, ks

    def eta(self, th, jac=False):
        a, b, ks = self.unpack(th)
        T = np.exp(np.clip(self.Bt @ a, -30, 30))
        e = T * self.ell + self.Z @ b
        J = [(T * self.ell)[:, None] * self.Bt, self.Z] if jac else None
        for be, lh in ks:
            h2 = np.exp(2 * lh)
            E = np.where(self.fin, np.exp(-self.D2 / (2 * h2)), 0.0)
            K = E.sum(1)
            e = e + be * K
            if jac:
                J += [K[:, None], (be * (E * self.D2).sum(1) / h2)[:, None]]
        return e, (np.hstack(J) if jac else None)


def nll_layer(th, L, y, w):
    e, J = L.eta(th, jac=True)
    p = sig(e)
    pc = np.clip(p, CLIP, 1 - CLIP)
    li = y * np.log(pc) + (1 - y) * np.log(1 - pc)
    g = (y - p)[:, None] * J
    return -(w * li).sum() / w.sum(), -(w[:, None] * g).sum(0) / w.sum()


def fit_layer(L, y, w, th0, bounds):
    from scipy.optimize import minimize
    r = minimize(nll_layer, th0, args=(L, y, w), jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": P.V6_INNER_MAXITER.value})
    return r.x, r.fun


ICPT = 0


def p1_design(D, dp, tag, spec_v6, glob_cols, Gtr_mean):
    u = (D["log_dist"].to_numpy(float) - spec_v6["u_mean"]) / spec_v6["u_sd"]
    pi = D[f"pi_{tag}"].to_numpy(float)
    Bt = np.column_stack([np.ones(len(D)), u, u * u, pi])
    cols = [u, u * u, pi] + [np.nan_to_num(D[c].to_numpy(float) - spec_v6["centre"][c]) for c in v6.STATIC]
    for c in glob_cols:
        cols.append(np.nan_to_num(D[c].to_numpy(float) - Gtr_mean[c]))
    if ICPT:
        cols.append(np.ones(len(D)))  # free layer intercept (C6 has none: channel logit0 + no constant in the layer)
    return Bt, np.column_stack(cols)


def stage_p1():
    t0 = time.time()
    D = pd.read_parquet(DUMP)
    dp = np.load(DPN).astype(float)
    fits = load_slim()
    spec_v6 = fits[("C", "full", "all")]["spec"]["v6"]
    th_full = np.asarray(fits[("C", "full", "all")]["theta"], float)
    names_full = v6.factor_names6(fits[("C", "full", "all")]["cols"], fits[("C", "full", "all")]["spec"])
    h_fit = float(np.exp(th_full[names_full.index("log_h_press")]))
    fin = np.isfinite(dp)
    D2 = np.where(fin, dp, 0.0) ** 2
    nopp = fin.sum(1).astype(float)
    dmean = np.where(nopp > 0, np.nansum(dp, 1) / np.maximum(nopp, 1), np.nan)
    drms = np.sqrt(np.where(nopp > 0, D2.sum(1) / np.maximum(nopp, 1), np.nan))
    D["g_mean"], D["g_rms"], D["g_logmean"], D["n_opp"] = dmean, drms, np.log(dmean), nopp
    D["K_hfit"] = np.where(fin, np.exp(-D2 / (2 * h_fit ** 2)), 0).sum(1)
    D["d_min"] = np.nanmin(np.where(fin, dp, np.inf), 1)
    lb, ub = P.V6_LOGH_BOUNDS.value
    log("K_hfit mean/sd", D["K_hfit"].mean(), D["K_hfit"].std(), "beta*mean K (implicit intercept)", float(th_full[names_full.index("press_kernel")] * D["K_hfit"].mean()))
    log("h_fit", h_fit, "log-h bounds", (lb, ub), "n_opp mean/sd/min/max", nopp.mean(), nopp.std(), nopp.min(), nopp.max())

    # ---------- 1.1 correlates (executed passes)
    pa = pd.read_parquet(v6.CACHE / "step1c_passes.parquet", columns=KEY + ["passer_x", "passer_y", "team_in_possession_phase_type", "game_state"])
    pl = pd.read_parquet(v6.CACHE / "step1c_players.parquet", columns=KEY + ["is_attacker", "x", "y"])
    for t in (pa, pl):
        t["event_id"] = t["event_id"].astype(D["event_id"].dtype)
    op = pl[~pl["is_attacker"]].copy()
    op["rk"] = op.groupby(KEY)["x"].rank(ascending=False, method="first")
    of = op[op["rk"] > 1]  # outfield = all but the deepest opponent (GK definition of build_static)
    sh = of.groupby(KEY).agg(opp_depth=("x", lambda s: s.max() - s.min()), opp_width=("y", lambda s: s.max() - s.min()),
                             opp_sdx=("x", "std"), opp_sdy=("y", "std"), opp_cx=("x", "mean")).reset_index()
    sh["opp_area_sd"] = sh["opp_sdx"] * sh["opp_sdy"]
    at = pl[pl["is_attacker"]].groupby(KEY).agg(att_sdx=("x", "std"), att_sdy=("y", "std")).reset_index()
    C = D.merge(pa, on=KEY, how="left").merge(sh, on=KEY, how="left").merge(at, on=KEY, how="left")
    C["passer_minus_oppcx"] = C["passer_x"] - C["opp_cx"]
    u = (C["log_dist"] - spec_v6["u_mean"]) / spec_v6["u_sd"]
    a = th_full[names_full.index("T_a0"):names_full.index("T_a0") + 4]
    C["u"], C["T_full"] = u, np.exp(a[0] + a[1] * u + a[2] * u * u + a[3] * C["pi_full"])
    num = ["passer_x", "passer_y", "g_mean", "g_rms", "g_logmean", "n_opp", "d_min", "opp_depth", "opp_width", "opp_sdx",
           "opp_sdy", "opp_area_sd", "opp_cx", "passer_minus_oppcx", "att_sdx", "def_n_goalside_passer",
           "def_n_goalside_rec", "ball_z_pre", "passer_v_along", "u", "pi_full", "T_full", "ell_full"]
    rows = []
    for c in num:
        x = C[[c, "K_hfit"]].dropna()
        rows.append({"var": c, "kind": "numeric", "n": len(x), "pearson": x.corr().iloc[0, 1],
                     "spearman": x.corr(method="spearman").iloc[0, 1]})
    for c in ["team_in_possession_phase_type", "game_state"]:
        x = C[[c, "K_hfit"]].dropna()
        gm = x.groupby(c)["K_hfit"].agg(["mean", "size"])
        eta2 = ((gm["mean"] - x["K_hfit"].mean()) ** 2 * gm["size"]).sum() / ((x["K_hfit"] - x["K_hfit"].mean()) ** 2).sum()
        rows.append({"var": c, "kind": "categorical (correlation ratio sqrt(eta2))", "n": len(x), "pearson": np.sqrt(eta2),
                     "spearman": np.nan})
        log("K by", c, gm.round(3).to_dict())
    xz = pd.qcut(C["passer_x"], 5)
    log("K by passer_x quintile", C.groupby(xz, observed=True)["K_hfit"].mean().round(3).to_dict())
    corr = pd.DataFrame(rows)
    # decomposition K ~ n_opp + mean d^2 (the large-h expansion)
    from numpy.linalg import lstsq
    md2 = D2.sum(1) / np.maximum(nopp, 1)
    for nm, X in [("n_opp", np.column_stack([np.ones(len(D)), nopp])),
                  ("n_opp + sum d2", np.column_stack([np.ones(len(D)), nopp, D2.sum(1)])),
                  ("mean d2", np.column_stack([np.ones(len(D)), md2])),
                  ("n_opp + mean d2", np.column_stack([np.ones(len(D)), nopp, md2]))]:
        b = lstsq(X, D["K_hfit"].to_numpy(), rcond=None)[0]
        res = D["K_hfit"].to_numpy() - X @ b
        corr = pd.concat([corr, pd.DataFrame([{"var": f"R2 of K on [{nm}]", "kind": "OLS R2", "n": len(D),
                                                "pearson": 1 - res.var() / D["K_hfit"].var(), "spearman": np.nan}])])
    corr.to_csv(OUT / "step3v6_diag_kernel_correlates.csv", index=False)
    log("correlates\n", corr.round(3).to_string())

    # ---------- 1.2 OOF specs
    y = D["succ"].to_numpy(float)
    mids = D["match_id"].to_numpy()
    folds = sorted(D["fold"].unique())
    tb = v6.factor_bounds6(v6.TEMP_NAMES + v6.OFF_NAMES + v6.STATIC)
    bb = tuple(P.V6_BETA_BOUNDS.value)
    kb = [bb, (lb, ub)]
    hgrid = np.array(P.V6_KERNEL_PROFILE_GRID.value + (float(np.exp(ub)),))
    globs = {"mean": ["g_mean"], "rms": ["g_rms"], "logmean": ["g_logmean"], "mean+n": ["g_mean", "n_opp"],
             "rms+n": ["g_rms", "n_opp"], "logmean+n": ["g_logmean", "n_opp"], "n": ["n_opp"]}
    specs = {"base": ([], 0)}
    for g, cols in globs.items():
        specs[f"a:{g}"] = (cols, 0)
    specs["c:kernel"] = ([], 1)

    def run(cols, nk, tag, wtr, h_init=None):
        Gm = {c: float(np.nanmean(D.loc[wtr > 0, c])) for c in cols}
        Bt, Z = p1_design(D, dp, tag, spec_v6, cols, Gm)
        L = Layer(D[f"ell_{tag}"].to_numpy(float), Bt, Z, D2, fin, nk)
        bnds = tb + [(None, None)] * (len(cols) + ICPT) + kb * nk
        th0 = np.zeros(4 + Z.shape[1] + 2 * nk)
        if nk == 0:
            return fit_layer(L, y, wtr, th0, bnds) + (L,)
        best = None
        for h in (hgrid if h_init is None else [h_init]):  # multistart over the profile grid (start only)
            t = th0.copy()
            t[-1] = np.log(h)
            b2 = list(bnds)
            b2[-1] = (np.log(h), np.log(h))
            x, f = fit_layer(L, y, wtr, t, b2)
            if best is None or f < best[1]:
                best = (x, f)
        x, f = fit_layer(L, y, wtr, best[0], bnds)
        return x, f, L

    oof = {}
    hrows = []
    for nm, (cols, nk) in specs.items():
        pr = np.full(len(D), np.nan)
        for f in folds:
            te = (D["fold"] == f).to_numpy()
            x, _, L = run(cols, nk, f"f{f}", (~te).astype(float))
            pr[te] = sig(L.eta(x)[0])[te]
            if nk:
                hrows.append({"spec": nm, "fold": f, "h_m": float(np.exp(x[-1])), "beta": x[-2],
                              "at_bound": bool(np.isclose(x[-1], ub) or np.isclose(x[-1], lb))})
        oof[nm] = pr
        log("spec", nm, "OOF ll", round(float(v6._ll(pr, y).mean()), 5), f"{time.time() - t0:.0f}s")
    lla = {k: v6._ll(v, y) for k, v in oof.items()}
    best_a = min([k for k in lla if k.startswith("a:") and "+n" not in k and k != "a:n"], key=lambda k: lla[k].mean())
    best_an = min([k for k in lla if k.startswith("a:")], key=lambda k: lla[k].mean())
    log("best global (pre-registered set mean/rms/logmean):", best_a, "| best incl. n_opp variants:", best_an)
    for ga in [best_a, best_an]:
        cols = specs[ga][0]
        nm = f"b:{ga[2:]}+kernel"
        if nm in oof:
            continue
        pr = np.full(len(D), np.nan)
        for f in folds:
            te = (D["fold"] == f).to_numpy()
            x, _, L = run(cols, 1, f"f{f}", (~te).astype(float))
            pr[te] = sig(L.eta(x)[0])[te]
            hrows.append({"spec": nm, "fold": f, "h_m": float(np.exp(x[-1])), "beta": x[-2],
                          "at_bound": bool(np.isclose(x[-1], ub) or np.isclose(x[-1], lb))})
        oof[nm], lla[nm] = pr, v6._ll(pr, y)
        specs[nm] = (cols, 1)
        log("spec", nm, "OOF ll", round(float(lla[nm].mean()), 5))
    # C6 reference (frozen physics AND frozen layer: the fits' own eta, OOF)
    c6 = np.full(len(D), np.nan)
    for f in folds:
        te = (D["fold"] == f).to_numpy()
        c6[te] = sig(D.loc[te, f"eta_f{f}"].to_numpy())
    lla["C6 (fit, theta_C refit)"] = v6._ll(c6, y)
    rows = []
    for nm, v in lla.items():
        auc = v4.roc_auc_score(y, np.nan_to_num(oof.get(nm, c6), nan=0.5)) if hasattr(v4, "roc_auc_score") else np.nan
        rows.append({"spec": nm, "oof_logloss": float(v.mean()), "auc": auc})
    comps = [(k, "base") for k in lla if k != "base"] + [(k, best_a) for k in lla if k.startswith("b:")] + \
            [(k, best_an) for k in lla if k.startswith("b:")] + [(k, "c:kernel") for k in lla if k.startswith(("a:", "b:"))]
    crow = []
    for a_, b_ in comps:
        m, lo, hi, n = boot(lla[a_] - lla[b_], mids)
        crow.append({"spec": a_, "vs": b_, "d_logloss": m, "lo": lo, "hi": hi, "n": n, "ci_excludes_0": bool(hi < 0 or lo > 0)})
    pd.DataFrame(rows).to_csv(OUT / "step3v6_diag_press_specs.csv", index=False)
    pd.DataFrame(crow).drop_duplicates(["spec", "vs"]).to_csv(OUT / "step3v6_diag_press_delta.csv", index=False)
    log("\n", pd.DataFrame(rows).round(5).to_string(), "\n", pd.DataFrame(crow).drop_duplicates(["spec", "vs"]).round(5).to_string())

    # ---------- full-data profile of the local bandwidth in (b) and (c): CI by LR at the declared level
    from scipy.stats import chi2
    q = chi2.ppf(P.V6_CI_LEVEL.value, 1) / 2
    prow = []
    for nm in [f"b:{best_a[2:]}+kernel", f"b:{best_an[2:]}+kernel", "c:kernel"]:
        cols = specs[nm][0]
        Gm = {c: float(np.nanmean(D[c])) for c in cols}
        Bt, Z = p1_design(D, dp, "full", spec_v6, cols, Gm)
        L = Layer(D["ell_full"].to_numpy(float), Bt, Z, D2, fin, 1)
        bnds = tb + [(None, None)] * (len(cols) + ICPT) + kb
        w1 = np.ones(len(D))
        xs = None
        for h in hgrid:
            t = np.zeros(4 + Z.shape[1] + 2) if xs is None else xs.copy()
            t[-1] = np.log(h)
            b2 = list(bnds)
            b2[-1] = (np.log(h), np.log(h))
            xs, fv = fit_layer(L, y, w1, t, b2)
            prow.append({"spec": nm, "h_m": h, "nll_total": fv * len(D), "beta": xs[-2], "free": False})
        sub = [r_ for r_ in prow if r_["spec"] == nm]
        b0 = min(sub, key=lambda r_: r_["nll_total"])
        t = np.zeros(4 + Z.shape[1] + 2)
        t[-1] = np.log(b0["h_m"])
        x, fv = fit_layer(L, y, w1, t, bnds)
        prow.append({"spec": nm, "h_m": float(np.exp(x[-1])), "nll_total": fv * len(D), "beta": x[-2], "free": True})
        tab = pd.DataFrame([r_ for r_ in prow if r_["spec"] == nm])
        fmin = tab["nll_total"].min()
        inside = tab[tab["nll_total"] <= fmin + q]["h_m"]
        log(nm, "free h", float(np.exp(x[-1])), "beta", x[-2], f"LR-CI on grid [{inside.min():.2f}, {inside.max():.2f}]",
            "at_bound", bool(np.isclose(x[-1], ub)))
    pt = pd.DataFrame(prow)
    pt["dnll_vs_min"] = pt["nll_total"] - pt.groupby("spec")["nll_total"].transform("min")
    pt.to_csv(OUT / "step3v6_diag_press_hprofile.csv", index=False)
    pd.DataFrame(hrows).to_csv(OUT / "step3v6_diag_press_hfolds.csv", index=False)
    log(pd.DataFrame(hrows).round(3).to_string())
    log("p1 done", f"{time.time() - t0:.0f}s")


# ============================================================================================ kind
def stage_kind():
    """Independent kappa_def: lofted passes; contest point = ball at the first touch after the pass (next possession);
    winner = team of that touch (events). Distance advantage dd = d_def_nearest - d_att_nearest to the contest point,
    from tracked positions at a fraction phi of the flight (phi = 0: contact frame). logit P(att) = c0 + g(dd) with g a
    cubic in dd; at dd = 0 (equal distance ~ equal arrival) P = 1 / (1 + kappa) => kappa = exp(-c0)."""
    import statsmodels.api as sm
    pdg = pd.read_parquet(CC / "step3v6_pass_diag.parquet", columns=KEY + ["traj_obs", "succ", "fold"])
    nx = pd.read_parquet(v5.CACHE / "step3v5_next_possession.parquet") if (v5.CACHE / "step3v5_next_possession.parquet").exists() \
        else pd.read_parquet(CC / "step3v5_next_possession.parquet")
    bf = pd.read_parquet(CC / "step3v5_ball_frames.parquet")
    fp = pd.read_parquet(CC / "step3v4_flight_players.parquet", columns=KEY + ["k", "x", "y", "is_att", "is_passer", "is_gk"])
    for t in (nx, bf, fp):
        t["event_id"] = t["event_id"].astype(pdg["event_id"].dtype)
    sel = pdg[pdg["traj_obs"] == "lofted"].merge(nx[KEY + ["n1_same_team", "n1_lag", "n1_frame"]], on=KEY)
    sel = sel[sel["n1_lag"].notna() & sel["n1_same_team"].notna()]
    log("lofted with a next touch", len(sel), "rate att first touch", sel["n1_same_team"].mean(),
        "succ rate", sel["succ"].mean())
    fp = fp.merge(sel[KEY], on=KEY)
    bf = bf.merge(sel[KEY + ["n1_lag"]], on=KEY)
    # contest point: ball at k = n1_lag (nearest tracked k <= lag)
    b = bf[bf["k"] <= bf["n1_lag"]].dropna(subset=["x"]).sort_values(KEY + ["k"]).groupby(KEY).tail(1)
    b = b.rename(columns={"x": "cx", "y": "cy", "k": "kc"})[KEY + ["cx", "cy", "kc"]]
    # frame-consistency check: passer to ball distance at k = 0
    b0 = bf[bf["k"] == 0][KEY + ["x", "y"]].rename(columns={"x": "bx", "y": "by"})
    pp = fp[(fp["k"] == 0) & fp["is_passer"]].merge(b0, on=KEY)
    log("CHECK passer-ball distance at k=0: median", float(np.hypot(pp.x - pp.bx, pp.y - pp.by).median()), "n", len(pp))
    rows, fits = [], []
    phis = np.linspace(0, 1, 5)[:-1]  # REGLA: fractions of the flight, 0 = contact frame
    mids = None
    for phi in phis:
        g = fp.merge(b, on=KEY)
        g = g[g["k"] == np.floor(phi * g["kc"])]
        g = g[~g["is_passer"]]
        g["d"] = np.hypot(g["x"] - g["cx"], g["y"] - g["cy"])
        da = g[g["is_att"]].groupby(KEY)["d"].min().rename("da")
        dd_ = g[~g["is_att"]].groupby(KEY)["d"].min().rename("dd")
        m = sel.merge(da.reset_index(), on=KEY).merge(dd_.reset_index(), on=KEY)
        m["adv"] = m["dd"] - m["da"]
        yv = m["n1_same_team"].astype(float).to_numpy()
        X = np.column_stack([np.ones(len(m)), m["adv"], m["adv"] ** 2, m["adv"] ** 3])
        r = sm.GLM(yv, X, family=sm.families.Binomial()).fit()
        c0 = r.params[0]
        # match bootstrap of kappa
        rng = np.random.default_rng(P.V6_BOOT_SEED.value)
        um = m["match_id"].unique()
        gi = {mm: np.where(m["match_id"].to_numpy() == mm)[0] for mm in um}
        ks = []
        for _ in range(P.V6_BOOT_B.value // 5):
            idx = np.concatenate([gi[mm] for mm in rng.choice(um, len(um))])
            try:
                ks.append(-sm.GLM(yv[idx], X[idx], family=sm.families.Binomial()).fit().params[0])
            except Exception:
                pass
        a = (1 - P.V6_CI_LEVEL.value) / 2
        lo, hi = np.exp(np.quantile(ks, [a, 1 - a]))
        # local window: |adv| below its own learned scale (the 1st decile of |adv|), raw share
        w = np.abs(m["adv"]) <= np.quantile(np.abs(m["adv"]), 0.1)
        pw = m.loc[w, "n1_same_team"].mean()
        rows.append({"phi_flight": phi, "n": len(m), "kappa_hat": float(np.exp(-c0)), "lo": lo, "hi": hi,
                     "p_att_at_equal": float(sig(c0)), "n_window_decile": int(w.sum()),
                     "kappa_window_decile": float((1 - pw) / pw), "adv_decile_m": float(np.quantile(np.abs(m["adv"]), 0.1)),
                     "boot_B": len(ks)})
        log(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "step3v6_diag_kappa_independent.csv", index=False)


# ============================================================================================ p2grid
GROUPS6X = {"temp": v6.TEMP_NAMES + v6.OFF_NAMES, "shape": v6.LIN["shape"], "execlin": v6.LIN["exec"],
            "kern": ["press_kernel"], "tm": v6.DYN["tm"], "land": v6.LIN["land"], "lane": ["lane_kernel"]}
C6G = ["temp", "shape", "execlin", "kern"]
SUBMODELS = {"v5-like (no layer)": [], "v5-like +icpt": ["icpt"], "temp": ["temp"], "temp+shape": ["temp", "shape"],
             "temp+exec": ["temp", "execlin", "kern"], "C6": C6G,
             "C6 -kern +icpt": ["temp", "shape", "execlin", "icpt"], "C6 +icpt": C6G + ["icpt"],
             "C6+tm": C6G + ["tm"],
             "C6x": C6G + ["tm", "land", "lane"], "C6x -kerns +icpt": ["temp", "shape", "execlin", "tm", "land", "icpt"]}


def fixset(names, on):
    fx = {}
    for g, nms in GROUPS6X.items():
        if g in on:
            continue
        for nm in nms:
            if nm in names:
                fx[names.index(nm)] = 0.0
    if "kern" not in on:
        fx[names.index("log_h_press")] = float(np.log(P.V6_KERNEL_H_START.value))
    if "lane" not in on and "log_w_lane" in names:
        fx[names.index("log_w_lane")] = float(np.log(P.V6_KERNEL_H_START.value))
    return fx


def fit_sub(ft, ch, names, on, th_start):
    ft.fix = fixset(names, on)
    th0 = th_start.copy()
    for i, val in ft.fix.items():
        th0[i] = val
    ch0 = ft.spec.get("channel")
    if "icpt" in on:
        ft.spec["channel"] = "logit_free_intercept"  # releases the (0, 0) bound of the node intercept in fit_mu
    try:
        th, fv = ft.fit_mu(ch, th0)
    finally:
        ft.spec["channel"] = ch0
    return th, fv


def v5_phys():
    v5p = pd.read_csv(OUT / "step3v5_params.csv")
    r = v5p[(v5p["model"] == "C") & (v5p["label"] == "full")].iloc[0]
    return {k: float(r[k]) for k in ["t_react", "v_max", "sigma", "lambda_att", "kappa_def"]}


def stage_p2grid(args):
    t0 = time.time()
    fits = load_slim()
    p5 = v5_phys()
    log("v5 C full physics (step3v5_params.csv)", p5)
    o, ex, ctx, folds = setup_all()
    rX, rC = fits[("C6x", "full", "all")], fits[("C", "full", "all")]
    ft, pi = make_fitter(rX, ex, ctx, "p2")
    names = ft.mu_names
    thX = np.asarray(rX["theta"], float)
    # start: C6 theta mapped into the C6x name list (C6x-only params at 0 / their C6x values for kernels)
    namesC = v6.factor_names6(rC["cols"], rC["spec"])
    thC = dict(zip(namesC, np.asarray(rC["theta"], float)))
    th_start = np.array([thC.get(nm, 0.0) for nm in names])
    if "log_w_lane" in names:
        th_start[names.index("log_w_lane")] = thX[names.index("log_w_lane")]
    base = dict(rC["par"])
    kv = [float(base["kappa_def"]), float(rX["par"]["kappa_def"]), p5["kappa_def"]] + [float(x) for x in args.kappa_extra.split(",") if x]
    tv = [float(base["t_react"]), float(rX["par"]["t_react"]), p5["t_react"]] + [float(x) for x in args.t_extra.split(",") if x]
    kg = np.exp(np.linspace(np.log(min(kv)), np.log(max(kv)), args.nk))
    kg = np.unique(np.r_[kg, kv])
    tg = np.unique(np.r_[np.linspace(min(tv), max(tv), args.nt), tv])
    if args.t_part:
        i, n = [int(z) for z in args.t_part.split("/")]
        tg = tg[i::n]
    if args.kappa_list:  # explicit lists (values taken from the grid above / the fit records, see the log)
        kg = np.array([float(z) for z in args.kappa_list.split(",")])
    if args.t_list:
        tg = np.array([float(z) for z in args.t_list.split(",")])
    log("grid kappa", kg.round(3), "t_react", tg.round(3), "other physics (C6 full)", base)
    rows = []
    for t_ in tg:
        for k_ in kg:
            t1 = time.time()
            par = dict(base, kappa_def=float(k_), t_react=float(t_))
            ch = ft.chunks(par)
            for sm_, on in SUBMODELS.items():
                th, fv = fit_sub(ft, ch, names, on, th_start)
                rows.append({"submodel": sm_, "kappa_def": k_, "t_react": t_, "nll_total": fv * len(ex),
                             "intercept": th[names.index("intercept")],
                             "h_press": float(np.exp(th[names.index("log_h_press")])) if "kern" in on else np.nan})
            del ch
            gc.collect()
            log(f"grid point kappa {k_:.3f} t {t_:.3f}: {time.time() - t1:.0f}s")
            pd.DataFrame(rows).to_csv(OUT / f"step3v6_diag_physics_grid{args.t_part.replace('/', 'of')}{args.t_list}.csv", index=False)
            if time.time() - t0 > args.budget_s:
                log("time budget reached: stopping the grid")
                break
        if time.time() - t0 > args.budget_s:
            break
    G = pd.DataFrame(rows)
    G["dnll_vs_submodel_min"] = G["nll_total"] - G.groupby("submodel")["nll_total"].transform("min")
    G.to_csv(OUT / f"step3v6_diag_physics_grid{args.t_part.replace('/', 'of')}{args.t_list}.csv", index=False)
    am = G.loc[G.groupby("submodel")["nll_total"].idxmin()]
    log("argmin per submodel\n", am.round(4).to_string())
    log("p2grid done", f"{time.time() - t0:.0f}s")


def stage_p2oof(args):
    """OOF with the inner block re-fitted per fold on the 4 training folds (physics frozen at the given points, full-data
    q / pim of the C6 full fit). Points: 'kappa,t_react,submodel;...' ('fit' = C6 full physics)."""
    t0 = time.time()
    fits = load_slim()
    o, ex, ctx, folds = setup_all()
    rC = fits[("C", "full", "all")]
    ft, pi = make_fitter(rC, ex, ctx, "p2oof")
    names = ft.mu_names
    th_full = np.asarray(rC["theta"], float)
    res = {}
    for s_ in args.points.split(";"):
        k_, t_, sm_ = s_.split(",")
        par = dict(rC["par"]) if k_ == "fit" else dict(rC["par"], kappa_def=float(k_), t_react=float(t_))
        nm = f"{sm_} @ kappa {par['kappa_def']:.3f} t {par['t_react']:.3f}"
        ch = ft.chunks(par)
        li = np.full(len(ex), np.nan)
        thf = []
        for f in folds:
            te = (ex["fold"] == f).to_numpy()
            ft.wts = (~te).astype(float)
            th, _ = fit_sub(ft, ch, names, SUBMODELS[sm_], th_full)
            li[te] = -ft.nll(th, ch, per_pass=True)[0][te]
            thf.append(th[names.index("intercept")])
        ft.wts = np.ones(len(ex))
        res[nm] = li
        log(nm, "OOF ll", float(np.nanmean(li)), "fold intercepts", np.round(thf, 3), f"{time.time() - t0:.0f}s")
        del ch
        gc.collect()
    ref = list(res.values())[0]
    rows = []
    for nm, li in res.items():
        m, lo, hi, n = boot(li - ref, ex["match_id"].to_numpy())
        rows.append({"point": nm, "oof_logloss": float(np.mean(li)), "d_vs_first": m, "lo": lo, "hi": hi, "n": n})
    pd.DataFrame(rows).to_csv(OUT / "step3v6_diag_physics_anchor_oof.csv", index=False)
    log(pd.DataFrame(rows).to_string())


# ============================================================================================ p23
def stage_p23():
    from scipy.stats import spearmanr
    cols = ["match_id", "event_id", "player_id", "is_receiver", "offside", "sc_xpass_completion", "p", "p_full", "dist"]
    a = pd.read_parquet(CC / "step3v5_option_psuccess.parquet", columns=cols)
    b = pd.read_parquet(CC / "step3v6_option_psuccess.parquet", columns=cols)
    assert (a["player_id"].to_numpy() == b["player_id"].to_numpy()).all() and (a["event_id"].to_numpy() == b["event_id"].to_numpy()).all()
    df = a.rename(columns={"p": "p5", "p_full": "p5f"}).copy()
    df["p6"], df["p6f"] = b["p"].to_numpy(), b["p_full"].to_numpy()
    rows = []
    for col5, col6 in [("p5f", "p6f"), ("p5", "p6")]:
        for who, m in [("unchosen", ~df["is_receiver"].astype(bool)), ("chosen", df["is_receiver"].astype(bool))]:
            s = df[m]
            d = s[col6] - s[col5]
            rows.append({"pred": col6, "set": who, "n": len(s), "mean_v5": s[col5].mean(), "mean_v6": s[col6].mean(),
                         "q10_v5": s[col5].quantile(.1), "q10_v6": s[col6].quantile(.1), "median_v5": s[col5].median(),
                         "median_v6": s[col6].median(), "q90_v5": s[col5].quantile(.9), "q90_v6": s[col6].quantile(.9),
                         "mean_abs_diff": d.abs().mean(), "q90_abs_diff": d.abs().quantile(.9),
                         "pearson_logit": np.corrcoef(logit(s[col5]), logit(s[col6]))[0, 1]})
            sc = s["sc_xpass_completion"].notna() & s[col5].notna() & s[col6].notna()
            if sc.sum():
                q = s[sc]
                rows[-1].update({"n_sc": int(sc.sum()), "sc_spearman_v5": spearmanr(q[col5], q["sc_xpass_completion"])[0],
                                 "sc_spearman_v6": spearmanr(q[col6], q["sc_xpass_completion"])[0],
                                 "sc_mae_v5": (q[col5] - q["sc_xpass_completion"]).abs().mean(),
                                 "sc_mae_v6": (q[col6] - q["sc_xpass_completion"]).abs().mean()})
        # per pass
        g = df[df[col5].notna() & df[col6].notna()].groupby(["match_id", "event_id"])
        sp, chg, sp5sc, sp6sc, n3 = [], [], [], [], 0
        for _, q in g:
            if len(q) < 3:
                continue
            n3 += 1
            sp.append(spearmanr(q[col5], q[col6])[0])
            chg.append(q[col5].to_numpy().argmax() != q[col6].to_numpy().argmax())
            qs = q[q["sc_xpass_completion"].notna()]
            if len(qs) >= 3:
                sp5sc.append(spearmanr(qs[col5], qs["sc_xpass_completion"])[0])
                sp6sc.append(spearmanr(qs[col6], qs["sc_xpass_completion"])[0])
        rows.append({"pred": col6, "set": "per pass (>=3 options)", "n": n3, "spearman_v5_v6_median": np.nanmedian(sp),
                     "spearman_v5_v6_mean": np.nanmean(sp), "share_argmax_changes": float(np.mean(chg)),
                     "n_sc": len(sp5sc), "sc_spearman_v5": np.nanmedian(sp5sc), "sc_spearman_v6": np.nanmedian(sp6sc)})
        log(rows[-3:])
    pd.DataFrame(rows).to_csv(OUT / "step3v6_diag_unchosen.csv", index=False)
    # by distance band for unchosen (full fits)
    u = df[~df["is_receiver"].astype(bool)].copy()
    u["band"] = pd.cut(u["dist"], [0, 10, 20, 30, np.inf])
    t = u.groupby("band", observed=True).agg(n=("p5f", "size"), mean_v5=("p5f", "mean"), mean_v6=("p6f", "mean"),
                                             sc=("sc_xpass_completion", "mean"))
    log("unchosen by band\n", t.round(4).to_string())
    t.reset_index().to_csv(OUT / "step3v6_diag_unchosen_band.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["slim", "dump", "p1", "kind", "p2grid", "p2oof", "p23"])
    ap.add_argument("--intercept", type=int, default=0)
    ap.add_argument("--kappa_list", default="")
    ap.add_argument("--t_list", default="")
    ap.add_argument("--t_part", default="")
    ap.add_argument("--nk", type=int, default=4)
    ap.add_argument("--nt", type=int, default=3)
    ap.add_argument("--kappa_extra", default="")
    ap.add_argument("--t_extra", default="")
    ap.add_argument("--points", default="")
    ap.add_argument("--budget_s", type=float, default=540)
    a = ap.parse_args()
    ICPT = a.intercept
    {"slim": stage_slim, "dump": stage_dump, "p1": stage_p1, "kind": stage_kind, "p23": stage_p23,
     "p2grid": lambda: stage_p2grid(a), "p2oof": lambda: stage_p2oof(a)}[a.stage]()
