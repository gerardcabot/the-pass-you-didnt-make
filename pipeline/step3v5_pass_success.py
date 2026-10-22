"""Step 3 v5: v4 model C on the contact-frame states, plus the lofted execution error eps(T) and the
reception-credibility filter. v1-v4 scripts and outputs are untouched; v4 is imported and re-pointed.

What changes vs v4 (outputs/step3v5_READY.md; evidence in step3v5_leak_check.md and step3v5_pretests*.md)
  decision frame  passer-ball CONTACT (step1c / step2c caches), player velocities from a CAUSAL local polynomial
                  (frames <= contact only); ball flight, next possession and block D re-built on that frame
                  (pipeline/lib/step3v5_frame.py; block D incoming ball strictly before the contact)
  eps(T)          model C only: P = pi (1 - eps) P_L + (1 - pi) P_G, logit eps = e0 + e1 (log T_L - c), inside the
                  likelihood before Platt; (e0, e1) profiled with the logit0 factor block (analytic gradient), so
                  the Nelder-Mead dimension is unchanged. e1 kept only if its cluster-robust 95% CI excludes 0
                  (V5_EPS_E1_RULE), else e1 = 0 and the inner block is re-profiled (--e1-refit: physics refit)
  credibility     completed passes whose reception needs a mean speed above the 0.999 quantile of detected player
                  speed are excluded from the destination model (q, direction noise, v3 reach) and the destination
                  metrics only (outputs/cache/step3v5_receptions_credible.parquet); the success likelihood keeps them
  kept from v4    fit trace, AT_BOUND / NOT_IDENTIFIED, per-fold table, pass diag parquet, worst cases, ablations
                  (A, B, Cmax refits; prediction variants), block D, 5-fold grouped CV with cold-started folds,
                  in-fold Platt, sandwich CIs (no bootstrap), resumable fit cache
Stages
  --stage avail     block D on the contact frame (outputs/cache/step3v5_avail.parquet); run before --stage fit
  --stage fit       everything else (resumable: finished fits kept in outputs/cache/step3v5_fits.pkl)
  --timing N        time one likelihood evaluation of C with and without eps on N matches; extrapolate
  --debug-matches N --debug-dir D   smoke test on the first N matches (outputs in D)
Writes outputs/step3v5_* (same tables as v4 with the v5 prefix) + step3v5_vs_v4.csv, step3v5_credibility_filter.csv,
step3v5_eps.csv; log outputs/step3v5_run.log.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup.frames import V5CachePath, V5OutPath  # noqa: E402
import step3v4_pass_success as v4  # noqa: E402
import step3v5_frame as fr  # noqa: E402

# ---- module-level re-pointing (also runs in every spawned worker)
CACHE = fr.apply(v4.v2, v4.v3, v4, V5CachePath, "step3v5")
v2, v3 = v4.v2, v4.v3
v4.OUTPUT_DIR = v4.OUT = V5OutPath(str(OUTPUT_DIR))
v4.DIAG_MD = v4.OUT / "step3v4_diagnostics.md"
v4.N_WORKERS = int(os.environ.get("STEP3V5_WORKERS", P.V5_N_WORKERS.value))
KEY, FPS = v4.KEY, v4.FPS
EPS_NAMES = ["eps_e0", "eps_e1"]
# eps(T) switch (V5_USE_EPS, default OFF; --eps / --no-eps set env V5_USE_EPS, inherited by the spawned workers).
USE_EPS = os.environ.get("V5_USE_EPS", "1" if P.V5_USE_EPS.value else "0") == "1"
V4_FITS = OUTPUT_DIR / "cache" / "step3v4_fits.pkl"          # read only
V4_DIAG = OUTPUT_DIR / "cache" / "step3v4_pass_diag.parquet"  # read only
log = v4.log


# ============================================================================================ reception credibility
def credible_receptions(q=P.V5_CRED_SPEED_Q.value):
    """Completed base passes with a credible reception (step2c receptions minus the impossible ones)."""
    sq = pd.read_csv(OUTPUT_DIR / "step1c_speed_quantiles.csv")
    sq = sq[sq["filter"] == "causal"].set_index("q")["speed_ms"]
    rc = pd.read_parquet(OUTPUT_DIR / "cache" / "step2c_receptions.parquet")
    ps = pd.read_parquet(OUTPUT_DIR / "cache" / "step1c_passes.parquet", columns=KEY + ["frame"])
    d = rc.merge(ps, on=KEY, how="left")  # rc carries the receiver x, y, is_detected at the decision frame (step 2)
    T = (d["rec_frame"] - d["frame"]) / FPS
    d["req_speed"] = np.hypot(d["x_rec_event"] - d["x"], d["y_rec_event"] - d["y"]) / T.where(T > 0)
    rows = []
    for qq in sorted({q, *P.V5_CRED_SPEED_Q_SENS.value}):
        thr = float(sq.loc[qq])
        bad = d["req_speed"] > thr
        rows.append({"q": qq, "threshold_ms": thr, "n_completed": len(d), "n_flagged": int(bad.sum()),
                     "pct_flagged": 100 * bad.mean(), "median_flight_s_flagged": T[bad].median(),
                     "median_dist_flagged_m": (d["req_speed"] * T)[bad].median(),
                     "pct_receiver_detected_flagged": 100 * d.loc[bad, "is_detected"].astype(float).mean(),
                     "selected": qq == q})
    tab = pd.DataFrame(rows)
    thr = float(sq.loc[q])
    keep = ~(d["req_speed"] > thr)
    return rc[keep.to_numpy()].reset_index(drop=True), tab, thr


# ============================================================================================ eps(T)
def lofted_T(frame, dest, chunk=6000):
    """q-weighted mean flight time of the inside lofted nodes per option (NaN: no lofted node)."""
    out = np.full(len(frame), np.nan)
    for s in range(0, len(frame), chunk):
        nd = v4.inside_only(dest.all_nodes(frame.iloc[s:s + chunk]), dest.out)
        m = nd["traj"] == 1
        n = min(chunk, len(frame) - s)
        sw = np.bincount(nd["opt"][m], nd["w"][m], minlength=n)
        st = np.bincount(nd["opt"][m], nd["w"][m] * nd["T"][m], minlength=n)
        out[s:s + n] = np.where(sw > 0, st / np.maximum(sw, 1e-300), np.nan)
    return out


def eps_of(theta, u):
    e0, e1 = theta[-2], theta[-1]
    return 1 / (1 + np.exp(-np.clip(e0 + e1 * u, -30, 30)))


def uses_eps(spec):
    return bool(spec.get("eps")) and "lofted" in spec["trajs"] and spec["agg"] == "q"


_factor_names, _factor_bounds, _predict4, _spec_of = v4.factor_names, v4.factor_bounds, v4.predict4, v4.spec_of
_Fitter4 = v4.Fitter4
SPEC_EXTRA = {}  # filled by the fit stage: eps_c, eps_fix_e1 (carried in the spec to the workers)


def factor_names5(cols, spec):
    return _factor_names(cols, spec) + (EPS_NAMES if uses_eps(spec) else [])


def factor_bounds5(names):
    return [P.V5_EPS_BOUNDS.value if nm in EPS_NAMES else b for nm, b in zip(names, _factor_bounds(names))]


def spec_of5(model, play=None, agg=None, channel=None):
    s = _spec_of(model, play, agg, channel)
    if model == "C" and SPEC_EXTRA and USE_EPS:
        s = {**s, "eps": True, **SPEC_EXTRA}
    return s


def predict5(frame, dest, par, theta, spec, ctx, pim, opt_chunk=6000, dt=v4.DT):
    res = _predict4(frame, dest, par, theta, spec, ctx, pim, opt_chunk, dt)
    if uses_eps(spec):
        TL = lofted_T(frame, dest, opt_chunk)
        eps = eps_of(np.asarray(theta), np.nan_to_num(np.log(TL) - spec["eps_c"]))
        pi = res["pi_lofted"].to_numpy()
        for stem in ["raw", "trunc_raw"]:
            res[f"p_{stem}"] = res[f"p_{stem}"].to_numpy() - pi * eps * np.nan_to_num(res[f"p_lofted_{stem}"].to_numpy())
        res["eps_lofted"], res["T_L"] = eps, TL
    return res


class Fitter5(_Fitter4):
    """v4 Fitter with eps(T) in the inner (profiled) block of model C."""

    def __init__(self, ex, dest_ex, PA, ballp, play, spec, scal, pi, wts=None, tag=""):
        super().__init__(ex, dest_ex, PA, ballp, play, spec, scal, pi, wts, tag)
        self.eps = uses_eps(spec) and self.logit
        if self.eps:
            R, n = self.R, len(ex)
            lof = R["traj"] == 1
            sw = np.bincount(R["opt"][lof], R["w"][lof], minlength=n)
            st = np.bincount(R["opt"][lof], (R["w"] * R["T"])[lof], minlength=n)
            TL = np.where(sw > 0, st / np.maximum(sw, 1e-300), np.nan)
            self.u = np.nan_to_num(np.log(TL) - spec["eps_c"])  # options without lofted nodes have L = 0
            self.lof = lof
            e_start = np.array(P.V5_EPS_START.value, float)
            if spec.get("eps_fix_e1"):
                e_start[1] = 0.0
            self.theta = np.r_[self.theta, e_start]
            self.theta_default = self.theta.copy()

    def nll(self, theta, ch, per_pass=False):
        if not self.eps:
            return super().nll(theta, ch, per_pass)
        X, agg, y, wts = self.X, self.agg, self.y, self.wts
        k = X.shape[1]
        z = np.log(ch / (1 - ch)) + X @ theta[:k]
        Pp = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        eps = eps_of(theta, self.u)
        opt, c = agg.opt, agg.c
        cP = c * Pp
        L = np.bincount(opt[self.lof], cP[self.lof], minlength=agg.n)
        p = np.bincount(opt, cP, minlength=agg.n) - eps * L
        cg = c * Pp * (1 - Pp) * (1 - eps[opt] * self.lof)
        J = np.column_stack([np.bincount(opt, cg * X[:, j], minlength=agg.n) for j in range(k)]
                            + [-eps * (1 - eps) * L, -eps * (1 - eps) * L * self.u])
        pc = np.clip(p, v4.CLIP, 1 - v4.CLIP)
        li = y * np.log(pc) + (1 - y) * np.log(1 - pc)
        dli = (y / pc - (1 - y) / (1 - pc)) * ((p > v4.CLIP) & (p < 1 - v4.CLIP))
        gi = dli[:, None] * J
        if per_pass:
            return li, gi
        return -(wts * li).sum() / wts.sum(), -(wts[:, None] * gi).sum(0) / wts.sum()

    def fit_mu(self, ch, theta0):
        if not self.eps:
            return super().fit_mu(ch, theta0)
        from scipy.optimize import minimize
        bounds = factor_bounds5(self.mu_names)
        th0 = np.asarray(theta0, float).copy()
        if self.spec.get("channel") == "logit0":
            bounds[0] = (0.0, 0.0)
            th0[0] = 0.0
        if self.spec.get("eps_fix_e1"):
            bounds[-1] = (0.0, 0.0)
            th0[-1] = 0.0
        r = minimize(self.nll, th0, args=(ch,), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
        return r.x, r.fun


v4.factor_names, v4.factor_bounds, v4.predict4, v4.spec_of, v4.Fitter4 = (factor_names5, factor_bounds5, predict5,
                                                                          spec_of5, Fitter5)


def fit_job5(job):
    return v4.fit_job4(job)


# ============================================================================================ setup
def write_credible():
    """Credible receptions -> outputs/cache/step3v5_receptions_credible.parquet (every v2-v4 read of
    step2_receptions in the v5 namespace: ball-physics fit, q, direction noise, v3 reach, destination metrics)."""
    rc_ok, cred_tab, thr = credible_receptions()
    rc_ok.to_parquet(CACHE / "step2_receptions.parquet", index=False)
    cred_tab.to_csv(v4.OUT / "step3v4_credibility_filter.csv", index=False)
    log("credibility filter:", cred_tab.round(3).to_dict("records"))
    return thr


def setup5(only=None):
    thr = write_credible()
    p, o, ex, ctx, learned, btab = v4.setup4(only)
    dq = v4.DestQFixed(learned["q_full"], learned["dir_noise_full"], ctx["ballp"], ["ground", "lofted"])
    TL = lofted_T(ex, dq)
    c = float(np.nanmedian(np.log(TL)))
    learned.update(eps_c=c, cred_threshold_ms=thr)
    log(f"eps centre c = median log T_L = {c:.4f} (T = {np.exp(c):.3f} s); lofted T_L missing for "
        f"{np.isnan(TL).mean():.4f} of executed passes")
    return p, o, ex, ctx, learned, btab


# ============================================================================================ timing
def timing(n_matches):
    global USE_EPS
    USE_EPS = True  # the timing compares C with and without eps
    mids = np.sort(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())[:n_matches]
    t0 = time.time()
    p, o, ex, ctx, learned, btab = setup5(mids)
    SPEC_EXTRA.update(eps_c=learned["eps_c"])
    log(f"timing: setup {time.time() - t0:.0f}s, {len(ex)} executed")
    dest = v4.DestQ(ex, ctx, ["ground", "lofted"])
    pi = v3.traj_prior_apply(v3.traj_prior_fit(ex), ex)
    rows = []
    for name, spec in [("C v4 (no eps)", _spec_of("C")), ("C v5 (eps)", v4.spec_of("C"))]:
        ft = Fitter5(ex, dest(ex), ctx["PA"], ctx["ballp"], ctx["play"], spec, ctx["scal"], pi, tag="timing")
        st = {k: v for k, v in v4.START.items() if k in v4.phys_names(spec)}
        ts = []
        for _ in range(3):
            t1 = time.time()
            th, f, _ = ft.profile(st)
            ts.append(time.time() - t1)
        rows.append({"model": name, "n_executed": len(ex), "secs_per_eval_median": float(np.median(ts)), "nll": f,
                     "theta_eps": th[-2:].tolist() if ft.eps else None})
        log(f"timing {name}: {np.median(ts):.2f}s per evaluation, nll {f:.5f}")
        del ft
        gc.collect()
    tab = pd.DataFrame(rows)
    ratio = tab["secs_per_eval_median"].iloc[1] / tab["secs_per_eval_median"].iloc[0]
    with open(V4_FITS, "rb") as fh:
        f4 = pickle.load(fh)
    secs = {m: sum(r["secs_total"] for k, r in f4.items() if isinstance(k, tuple) and len(k) == 3 and k[0] == m)
            for m in ["C", "A", "B", "Cmax"]}
    est = {m: s * (ratio if m == "C" else 1.0) for m, s in secs.items()}
    tab.attrs.update(ratio=ratio, v4_secs=secs, est_secs=est)
    out = tab.assign(eps_cost_ratio=ratio)
    out.to_csv(v4.OUT / "step3v4_timing.csv", index=False)
    log(f"timing: eps cost ratio {ratio:.3f}; v4 serial hours {({m: round(s / 3600, 2) for m, s in secs.items()})}; "
        f"v5 serial estimate {({m: round(s / 3600, 2) for m, s in est.items()})}, total {sum(est.values()) / 3600:.2f} h")


# ============================================================================================ e1 rule
def e1_decision(fits):
    """Cluster-robust 95% CI of e1 at the C full fit (sandwich, v3 method)."""
    sw = fits["sandwich"]
    names = sw["names"]
    if "eps_e1" not in names:
        return {"keep_e1": True, "why": "no eps"}
    est = sw.get("est_idx", [i for i, nm in enumerate(names) if nm != "intercept"])
    H, B = np.asarray(sw["H"]), np.asarray(sw["B"])
    Hi = np.linalg.pinv(H[np.ix_(est, est)])
    V = Hi @ B[np.ix_(est, est)] @ Hi
    i = [names[j] for j in est].index("eps_e1")
    th = np.asarray(fits[("C", "full", "all")]["theta"])
    e1, se = float(th[-1]), float(np.sqrt(max(V[i, i], 0)))
    keep = abs(e1) > 1.96 * se
    return {"keep_e1": bool(keep), "e1": e1, "se_cluster": se, "ci_lo": e1 - 1.96 * se, "ci_hi": e1 + 1.96 * se}


# ============================================================================================ fit stage
def fit_stage(args):
    t_start = time.time()
    log("==== step3v5 FIT start", vars(args), f"workers {v4.N_WORKERS}",
        f"eps(T) {'ON' if USE_EPS else 'OFF (V5_USE_EPS)'}")
    only = None
    if args.debug_matches:
        dbg = Path(args.debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        v4.OUT, v4.OUTC = V5OutPath(str(dbg)), V5CachePath(str(dbg))
        v4.FITS_PKL, v4.DIAG_MD = dbg / "step3v5_fits_debug.pkl", dbg / "step3v5_diagnostics_debug.md"
        only = np.sort(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())[
            :args.debug_matches]
    models = args.models.split(",")
    if "Cmax" in models:  # v3 lattice screened on the contact-frame options (full data; cached with its meta)
        v3.setup(None)
        gc.collect()
    p, o, ex, ctx, learned, btab = setup5(only)
    # fit cache keyed by the eps variant: step3v5_fits.pkl (eps off) / step3v5_fits_eps.pkl (eps on)
    v4.FITS_PKL = v4.FITS_PKL.with_name(v4.FITS_PKL.stem + ("_eps" if USE_EPS else "") + v4.FITS_PKL.suffix)
    log(f"fit cache {v4.FITS_PKL}")
    fits = v4.load_fits()
    bad = [k for k, r in fits.items() if isinstance(k, tuple) and len(k) == 3 and k[0] == "C"
           and bool(r["spec"].get("eps")) != USE_EPS]
    if bad:
        raise RuntimeError(f"{v4.FITS_PKL} holds C fits of the other eps variant: {bad[:3]}")
    dec = fits.get("e1_decision")
    SPEC_EXTRA.update(eps_c=learned["eps_c"], eps_fix_e1=bool(dec and not dec["keep_e1"]))
    p = p[KEY + ["frame_start", "frame_end", "player_targeted_id", "player_id"]].rename(columns={"player_id": "passer_id"})
    matches = np.sort(o["match_id"].unique())
    fold_of = v2.make_folds(matches, P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    ex["fold"] = ex["match_id"].map(fold_of)
    o["fold"] = o["match_id"].map(fold_of)
    log(f"options {len(o)}, executed {len(ex)}, folds {np.bincount(ex['fold'])}; learned", learned)

    def rec(r):
        key = (r["model"], r["label"], r["fold"])
        fits[key] = r
        v4.save_fits(fits)
        log(*v4.fit_report_line(key, r))

    def test_m(f):
        return [m for m, g in fold_of.items() if g == f]
    folds = sorted(set(fold_of.values()))

    def jobs_for(model_list, maxiter_full, maxiter_fold, start_from=None):
        jobs = []
        for model in model_list:
            spec = v4.spec_of(model)
            if (model, "full", "all") not in fits:
                st = start_from[(model, "full", "all")]["par"] if start_from else None
                jobs.append(v4.make_job4("full", model, "all", spec, ex, o, ctx, maxiter_full, start=st))
            for f in folds:
                if (model, "cv5", f) not in fits:
                    st = start_from[(model, "cv5", f)]["par"] if start_from else None
                    jobs.append(v4.make_job4("cv5", model, f, spec, ex, o, ctx, maxiter_fold, test_m(f),
                                             with_opts=(model == "C"), start=st))
        return jobs
    e1fix = bool(dec and not dec["keep_e1"])
    jobs = jobs_for([m for m in models if not (e1fix and m == "C")], args.maxiter_full, args.maxiter_fold)
    if e1fix and "C" in models:  # resume an interrupted e1 = 0 re-profile / refit
        mi = (args.maxiter_full, args.maxiter_fold) if args.e1_refit else (1, 1)
        jobs = jobs_for(["C"], *mi, start_from=fits["C_e1free"]) + jobs
    log(f"fit jobs to run: {len(jobs)}")
    gc.collect()
    v3.run_pool(fit_job5, jobs, v4.N_WORKERS, rec)
    del jobs
    log(f"fits done {time.time() - t_start:.0f}s")
    if args.no_report or not all((m, "full", "all") in fits for m in ["A", "B", "C", "Cmax"]):
        log("fits only (--no-report or ablation models missing): report skipped; re-run with --models C,A,B,Cmax")
        return
    fC = fits[("C", "full", "all")]
    if "sandwich" not in fits:
        fits["sandwich"] = v4.sandwich4(ex, ctx, fC)
        v4.save_fits(fits)
    if "e1_decision" not in fits:
        dec = e1_decision(fits)
        fits["e1_decision"] = dec
        log("e1 rule (V5_EPS_E1_RULE):", dec)
        if not dec["keep_e1"]:  # e1 = 0: re-profile the inner block (or refit with --e1-refit) for C full + folds
            old = {k: fits.pop(k) for k in [k for k in list(fits) if isinstance(k, tuple) and k[0] == "C"]}
            fits["C_e1free"] = old
            for k in ["sandwich", "full_pred", "numeric"]:
                fits.pop(k, None)
            v4.save_fits(fits)
            SPEC_EXTRA["eps_fix_e1"] = True
            mi = (args.maxiter_full, args.maxiter_fold) if args.e1_refit else (1, 1)  # 1: re-profile at the fitted physics
            jobs = jobs_for(["C"], *mi, start_from=old)
            v3.run_pool(fit_job5, jobs, v4.N_WORKERS, rec)
            fC = fits[("C", "full", "all")]
            fits["sandwich"] = v4.sandwich4(ex, ctx, fC)
        v4.save_fits(fits)
    # ---- the rest is v4's fit stage (predictions, numeric checks, HGB benchmark, report) on the v5 fits
    for mdl in ["A", "B", "C", "Cmax"]:
        pr = pd.concat([fits[(mdl, "cv5", f)]["preds"]["ex_te"] for f in folds])
        assert pr.index.is_unique and len(pr) == len(ex)
        ex = ex.join(pr.add_prefix(f"{mdl}_"))
    oof_opts = pd.concat([fits[("C", "cv5", f)]["preds"]["o_te"] for f in folds]).sort_index()
    if "full_pred" not in fits:
        dC = v4.dest_of_fit(fC, ctx)
        full_pred = v4.predict4(o, dC, fC["par"], fC["theta"], fC["spec"], ctx, fC["pim"])
        for c, ab in fC["platt"].items():
            full_pred[c.replace("_raw", "_cal")] = v3.platt_apply(full_pred[c].to_numpy(), ab)
        full_pred["p_second_ball"] = v4.second_ball_apply(fC["second_ball"], o, full_pred)
        fM = fits[("Cmax", "full", "all")]
        pm = v4.predict4(o, v4.DestLattice(), fM["par"], fM["theta"], fM["spec"], ctx, fM["pim"])
        full_pred["p_cmax_cal"] = v3.platt_apply(pm["p_raw"].to_numpy(), fM["platt"]["p_raw"])
        fits["full_pred"] = full_pred
        v4.save_fits(fits)
    full_pred = fits["full_pred"]
    if "numeric" not in fits:
        fits["numeric"] = v4.numeric_checks4(o, ex, ctx, fC)
        v4.save_fits(fits)
    exm = o["is_receiver"].to_numpy()
    tx, ty = full_pred["exp_x"].to_numpy(), full_pred["exp_y"].to_numpy()
    o["f_seg_opp"], o["f_n_opp_3m"], o["f_tgt_opp"] = v2.path_features(o, ctx["PA"], tx, ty)
    o["f_speed"] = np.hypot(o["vx"].fillna(0), o["vy"].fillna(0))
    feats = ["dist", "angle", "f_speed", "f_seg_opp", "f_n_opp_3m", "f_tgt_opp", "is_detected"]
    exf = o.loc[exm].reset_index(drop=True)
    ex["p_hgb"] = np.nan
    from sklearn.ensemble import HistGradientBoostingClassifier
    for f in folds:
        trm, tem = (exf["fold"] != f).to_numpy(), (exf["fold"] == f).to_numpy()
        mdl = HistGradientBoostingClassifier(**P.V2_HGB.value).fit(exf.loc[trm, feats].astype(float), exf.loc[trm, "succ"])
        ex.loc[tem, "p_hgb"] = mdl.predict_proba(exf.loc[tem, feats].astype(float))[:, 1]
    v4.report4(p, o, ex, fits, oof_opts, full_pred, learned, ctx, args)
    report5(ex, fits, learned, folds, ctx)
    log(f"==== FIT done in {time.time() - t_start:.0f}s")


# ============================================================================================ stage-2 power mean
def _node_P(r, e, ctx, dest, tag):
    """Per-node P' (physics + factors at the fit r) of the executed passes e, with q weights and eps."""
    pi = v3.traj_prior_apply(r["pim"], e)
    ft = Fitter5(e, dest(e), ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"], pi, tag=tag)
    ch = ft.chunks(r["par"])
    k = ft.X.shape[1]
    th = np.asarray(r["theta"])
    Pr = 1 / (1 + np.exp(-np.clip(np.log(ch / (1 - ch)) + ft.X @ th[:k], -30, 30)))
    eps = eps_of(th, ft.u) if ft.eps else np.zeros(len(e))
    R = ft.R
    out = dict(P=Pr, w=R["w"], key=R["opt"] * 2 + R["traj"].astype(np.int64), pi=pi, eps=eps, n=len(e),
               p_ref=ft.agg.p(Pr) - (eps * np.bincount(R["opt"][ft.lof], (ft.agg.c * Pr)[ft.lof], minlength=len(e))
                                     if ft.eps else 0))
    del ft, ch
    return out


def _pm_agg(nd, tau):
    M = np.bincount(nd["key"], nd["w"] * nd["P"] ** tau, minlength=2 * nd["n"]) ** (1 / tau)
    return (1 - nd["pi"]) * M[0::2] + nd["pi"] * (1 - nd["eps"]) * M[1::2]


def power_mean_stage2(ex, fits, ctx, folds):
    """Pre-test T3 (fix 2), GO on the contact frame: P = (sum w P'^tau)^(1/tau) per option and trajectory, one
    LEARNED constant tau per fold (b dropped by the T3 rule), in-fold Platt; physics / factors / eps frozen at the
    fold's v5 C fit. Returns OOF p (calibrated) and the per-fold tau table."""
    from scipy.optimize import minimize_scalar
    oof = np.full(len(ex), np.nan)
    rows = []
    for f in folds:
        r = fits[("C", "cv5", f)]
        dest = v4.dest_of_fit(r, ctx)
        tr_m = (ex["fold"] != f).to_numpy()
        tr, te = ex[tr_m].reset_index(drop=True), ex[~tr_m].reset_index(drop=True)
        ntr = _node_P(r, tr, ctx, dest, f"pm tr {f}")
        y = tr["succ"].to_numpy()
        chk = float(np.nanmax(np.abs(_pm_agg(ntr, 1.0) - ntr["p_ref"])))

        def nll(a):
            p = np.clip(_pm_agg(ntr, np.exp(a)), v4.CLIP, 1 - v4.CLIP)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        a = minimize_scalar(nll, bounds=(-3, 3), method="bounded").x
        tau = float(np.exp(a))
        ab = v3.platt_fit(np.clip(_pm_agg(ntr, tau), v4.CLIP, 1 - v4.CLIP), y)
        del ntr
        nte = _node_P(r, te, ctx, dest, f"pm te {f}")
        oof[~tr_m] = v3.platt_apply(np.clip(_pm_agg(nte, tau), v4.CLIP, 1 - v4.CLIP), ab)
        del nte
        gc.collect()
        rows.append({"fold": f, "tau": tau, "log_tau": a, "at_bound": abs(a) > 3 - 1e-3, "platt_a": ab[0], "platt_b": ab[1],
                     "check_tau1_vs_agg_max_abs": chk})
        log(f"power mean fold {f}: tau {tau:.3f}, |tau=1 - mean aggregation| {chk:.2e}")
    return oof, pd.DataFrame(rows)


# ============================================================================================ v5 additions to the report
def report5(ex, fits, learned, folds, ctx):
    from step3v5_leak_check import mets
    out = v4.OUT
    if "power_mean" not in fits:
        pm, tt = power_mean_stage2(ex, fits, ctx, folds)
        fits["power_mean"] = {"oof": pd.DataFrame({**{k: ex[k].to_numpy() for k in KEY + ["player_id"]}, "C_pm_p_cal": pm}),
                              "tau": tt}
        v4.save_fits(fits)
    fits["power_mean"]["tau"].to_csv(out / "step3v4_power_mean_tau.csv", index=False)  # -> step3v5_power_mean_tau.csv
    pmo = fits["power_mean"]["oof"]
    d5 = pd.read_parquet(v4.OUTC / "step3v4_pass_diag.parquet")
    d4 = pd.read_parquet(V4_DIAG, columns=KEY + ["player_id", "C_p_cal"]).rename(columns={"C_p_cal": "v4_C_p_cal"})
    D = d5.merge(d4, on=KEY + ["player_id"]).merge(pmo, on=KEY + ["player_id"], how="left")
    rows = []
    for by in ["all", "tband", "traj_obs", "lofted_type", "one_touch", "is_header", "is_detected"]:
        if by != "all" and by not in D:
            continue
        for lv, g in ([("all", D)] if by == "all" else list(D.groupby(by, observed=True))):
            if len(g) < 30:
                continue
            for name, col in [("v4 C (frame_end)", "v4_C_p_cal"), ("v5 C (contact" + (", eps)" if USE_EPS else ")"), "C_p_cal"),
                              ("v5 C + power mean (stage 2)", "C_pm_p_cal")]:
                rows.append({"by": by, "level": lv, "model": name, **mets(g[col].to_numpy(), g["succ"].to_numpy())})
    vt = pd.DataFrame(rows)
    vt.to_csv(out / "step3v4_vs_v4.csv", index=False)  # -> step3v5_vs_v4.csv
    # eps per fit (AT_BOUND flags from the v4 curvature table / factor_at_bound)
    erows = []
    for k, r in fits.items():
        if isinstance(k, tuple) and len(k) == 3 and k[0] == "C" and uses_eps(r["spec"]):
            th = np.asarray(r["theta"])
            erows.append({"fit": f"{k[1]} {k[2]}", "e0": th[-2], "e1": th[-1], "eps_at_median_T": 1 / (1 + np.exp(-th[-2])),
                          "at_bound": ",".join(v4.factor_at_bound(th, factor_names5(r["cols"], r["spec"]))),
                          "eps_c": r["spec"].get("eps_c"), "e1_fixed": r["spec"].get("eps_fix_e1")})
    et = pd.DataFrame(erows)
    et.to_csv(out / "step3v4_eps.csv", index=False)  # -> step3v5_eps.csv
    cst = out / "step3v4_constants.csv"
    if cst.exists():
        c = pd.read_csv(cst)
        extra = pd.DataFrame([
            {"name": "V5_EPS_CENTRE (fitted)", "tag": "LEARNED", "value": repr(learned["eps_c"]), "why": "median log T_L"},
            {"name": "V5_CRED_SPEED threshold (fitted)", "tag": "LEARNED", "value": repr(learned["cred_threshold_ms"]),
             "why": "Q_0.999 of detected causal player speed (step1c_speed_quantiles.csv)"},
            {"name": "V5_EPS_E1 decision", "tag": "LEARNED", "value": repr(fits.get("e1_decision")), "why": "V5_EPS_E1_RULE"}])
        pd.concat([c, extra], ignore_index=True).to_csv(cst, index=False)
    v4.md("\n## v5 additions\n\nv5 vs v4 by slice, OOF, calibrated, common passes (`step3v5_vs_v4.csv`):\n\n"
          + v4.tbl(vt.set_index(["by", "level", "model"]), 4)
          + "\n\nStage-2 power mean, tau per fold (`step3v5_power_mean_tau.csv`):\n\n"
          + v4.tbl(fits["power_mean"]["tau"].set_index("fold"), 4)
          + ("\n\neps(T) per fit (`step3v5_eps.csv`):\n\n" + v4.tbl(et.set_index("fit"), 4) if len(et)
             else "\n\neps(T): OFF (V5_USE_EPS = False); no eps columns.")
          + f"\n\ne1 rule: {fits.get('e1_decision')}\n")


def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="fit", choices=["avail", "fit"])
    ap.add_argument("--timing", type=int, default=0)
    ap.add_argument("--models", default="C,A,B,Cmax")
    ap.add_argument("--maxiter-full", type=int, default=P.V4_MAXITER_FULL.value)
    ap.add_argument("--maxiter-fold", type=int, default=P.V4_MAXITER_FOLD.value)
    ap.add_argument("--debug-matches", type=int, default=0)
    ap.add_argument("--debug-dir", default=str(OUTPUT_DIR / "step3v5_debug"))
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--e1-refit", action="store_true")
    ap.add_argument("--eps", dest="eps", action="store_true", default=None, help="eps(T) ON (default: V5_USE_EPS)")
    ap.add_argument("--no-eps", dest="eps", action="store_false")
    args = ap.parse_args()
    if args.eps is not None:
        global USE_EPS
        USE_EPS = args.eps
        os.environ["V5_USE_EPS"] = "1" if args.eps else "0"
    if args.timing:
        return timing(args.timing)
    if args.stage == "avail":
        write_credible()
        return v4.avail_stage(args)
    return fit_stage(args)


if __name__ == "__main__":
    main_cli()
