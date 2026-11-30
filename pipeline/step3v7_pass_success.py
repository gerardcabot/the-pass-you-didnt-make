"""Step 3 v7: v6 C6 minus the passer-pressure kernel, plus a LEARNED layer intercept, fitted by the JOINT likelihood
log L_pass(theta, physics) + log L_contest(physics) (loose-ball contests, pipeline/step3v7_contest.py, same simulate4
physics). v1-v6 scripts and outputs are untouched; v6 / v5 / v4 are imported and re-pointed exactly the way v6 re-points
v5 / v4 (factor_bounds, spec_of, Fitter4 monkeypatched; v6 layer tables extended in place).

Spec (outputs/step3v7_READY.md; basis outputs/step3v6_diag.md, outputs/step3v7_quickcheck.md)
  C7   eta = T(u, pi) * logit p_agg + c + b1 u + b2 u^2 + b3 pi + x . beta        (no kernel; c = layer_icpt LEARNED)
       x = def_n_goalside_passer (+ def_n_goalside_rec if V7_GSR_MODE == 'raw'), ball_z_pre, passer_v_along
       objective = mean pass nll + (contest nll total) / n_pass  == (total nats of both data sets) / n_pass: every datum
       counts once, no weight. Contest rows: training matches only (CV folds included). V7_CONTEST_JOINT False = v6-like.
  C7x  C7 + C6x groups (C_tau_best_def, C_time_margin at the current physics; opp_min_d_dest; lane kernel, width LEARNED)
  C7tm / C7land / C7lane  add-one models (V7_C7X_RULE step 2; expensive, only with --models)
  A / B / Cmax  REUSED from outputs/cache/step3v5_fits.pkl as in v6
Internally C7 is model key "C" (v4 / v5 report code runs unchanged); a guard refuses a cache whose "C" records are not C7.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
os.environ.setdefault("V5_USE_EPS", "0")
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup.frames import V7OutPath  # noqa: E402
import step3v6_pass_success as v6  # noqa: E402  (runs the v6 / v5 re-pointing)
import step3v7_contest as cst  # noqa: E402

v4, v5, v3, v2 = v6.v4, v6.v5, v6.v3, v6.v2
PLAIN_CACHE = OUTPUT_DIR / "cache"
LOG7 = OUTPUT_DIR / "step3v7_run.log"
for _m in (v2, v3, v4):
    _m.LOG = LOG7
v4.OUTPUT_DIR = v4.OUT = V7OutPath(str(OUTPUT_DIR))
v4.OUTC = V7OutPath(str(PLAIN_CACHE))
v4.DIAG_MD = v4.OUT / "step3v4_diagnostics.md"      # -> step3v7_diagnostics.md
v4.FITS_PKL = PLAIN_CACHE / "step3v7_fits.pkl"
v4.N_WORKERS = int(os.environ.get("STEP3V7_WORKERS", P.V7_N_WORKERS.value))
FEAT_PQ = PLAIN_CACHE / "step3v6_features.parquet"   # v6 static features: read (built by v6 / here if missing)
V6_DIAG = PLAIN_CACHE / "step3v6_pass_diag.parquet"  # read only
KEY, CLIP = v4.KEY, v4.CLIP
log = v4.log
V7_MODELS = tuple(P.V7_GROUPS.value)  # C7, C7x, C7tm, C7land, C7lane
ABL = v6.ABL
GSR = P.V7_GSR_MODE.value
assert GSR in ("raw", "drop"), "V7_GSR_MODE: 'raw' or 'drop' ('resid' is a quick-check variant only)"
KAPPA_CSV = OUTPUT_DIR / "step3v7_kappa.csv"


def kappa_independent():
    """LEARNED independent kappa (pipeline/step3v7_contest.py kappa): value and CI of the V7_KAPPA_SOURCE row."""
    k = pd.read_csv(KAPPA_CSV)
    s, d = P.V7_KAPPA_SOURCE.value
    r = k[(k["sample"] == s) & (k["definition"] == d)].iloc[0]
    return float(r["kappa"]), float(r["lo"]), float(r["hi"])

# ---- v7 layer groups (v6 tables extended IN PLACE: v6.lin_cols / kernels / layer_names read them at call time)
v6.LIN["icpt"] = ["layer_icpt"]
v6.LIN["shape7"] = (["def_n_goalside_rec"] if GSR == "raw" else []) + ["def_n_goalside_passer"]
v6.LIN["execlin"] = list(v6.LIN["exec"])  # ball_z_pre, passer_v_along WITHOUT the press kernel
v6.ORDER[:] = ["icpt", "shape", "shape7", "exec", "execlin", "tm", "land", "lane"]
SPEC7 = {}
CONTEST = None      # (meta DataFrame, player arrays) of the loose-ball contests; set in main and in fit_job7
FITTER_LAST = None  # last Fitter7 built in this process (fit_job7 reads its contest rows)


def add_icpt_column(F):
    if "layer_icpt" not in F:
        F["layer_icpt"] = np.float32(1.0)
    return F


_factor_bounds6 = v6.factor_bounds6


def factor_bounds7(names):
    tmp = ["off_u" if nm in ("layer_icpt", "gsr_resid") else nm for nm in names]  # gsr_resid: quick check only
    b = _factor_bounds6(tmp)
    return [tuple(P.V7_ICPT_BOUNDS.value) if nm == "layer_icpt" else bb for nm, bb in zip(names, b)]


def spec_of7(model, play=None, agg=None, channel=None):
    name = "C7" if model == "C" else model
    if name in V7_MODELS:
        s = v6._spec_of4("C", play, agg, channel)
        fix = None if (name == "C7free" or P.V7_KAPPA_MODE.value == "free") else SPEC7.get("kappa_fix")
        if name != "C7free" and P.V7_KAPPA_MODE.value != "free":
            assert fix is not None, "kappa_fix missing from SPEC7 (learn_spec7 not run)"
        return {**s, "ball": v4.ball_signature(),
                "v6": {**SPEC7, "groups": tuple(P.V7_GROUPS.value[name]), "name": name, "gsr": GSR,
                       "contest": bool(P.V7_CONTEST_JOINT.value), "kappa_fix": fix,
                       "contest_share": P.V7_CONTEST_SHARE.value}}
    return v6.spec_of6(model, play, agg, channel)


class Fitter7(v6.Fitter6):
    """v6 Fitter + the joint contest likelihood in the physics objective (Nelder-Mead level; the inner block is
    unchanged because L_contest does not depend on theta)."""

    def __init__(self, ex, dest_ex, PA, ballp, play, spec, scal, pi, wts=None, tag=""):
        global FITTER_LAST
        super().__init__(ex, dest_ex, PA, ballp, play, spec, scal, pi, wts, tag)
        self.contest = False
        v = spec.get("v6") or {}
        if self.v6 and v.get("contest") and CONTEST is not None:
            D, A = CONTEST[0], CONTEST[1]
            mids = np.unique(ex["match_id"].to_numpy())
            mask = D["match_id"].isin(mids).to_numpy()
            if mask.any():
                self.cR, self.cy = cst.contest_R(D, A, mask)
                self.contest = True
                self.c_mids = mids
                log(f"v7 contest [{tag}]: {int(mask.sum())} loose-ball contests from {len(np.unique(D['match_id'][mask]))}"
                    f" training matches (lofted {float(D['lofted'][mask].mean()):.3f}); passes {len(ex)}")
        self.kappa_fix = v.get("kappa_fix") if self.v6 else None
        if self.kappa_fix is not None:  # kappa_def fixed at the independent estimate: not a Nelder-Mead coordinate
            self.names = [nm for nm in self.names if nm != "kappa_def"]
        FITTER_LAST = self

    def fit(self, start, maxiter, *a, **k):
        if self.kappa_fix is not None:
            start = dict(start, kappa_def=float(self.kappa_fix))
            log(f"v7 [{self.tag}]: kappa_def FIXED at the independent estimate {self.kappa_fix:.4f}; physics fitted: "
                f"{self.names}")
        return super().fit(start, maxiter, *a, **k)

    def contest_nll(self, par):
        """contest nll (total nats) under the shared physics; with V7_CONTEST_SHARE 'motion' kappa_contest is profiled
        (bounded scalar search in log kappa, LEARNED) and stored in self.kappa_contest."""
        if not self.contest:
            return 0.0
        if P.V7_CONTEST_SHARE.value == "full":
            self.kappa_contest = float(par["kappa_def"])
            return cst.contest_nll(par, self.cR, self.cy, self.ballp, self.play)
        from scipy.optimize import minimize_scalar
        lo, hi = np.log(P.V2_PHYS_BOUNDS.value["kappa_def"])
        r = minimize_scalar(lambda lk: cst.contest_nll(dict(par, kappa_def=float(np.exp(lk))), self.cR, self.cy,
                                                       self.ballp, self.play),
                            bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
        self.kappa_contest = float(np.exp(r.x))
        return float(r.fun)

    def profile(self, par, theta0=None):
        th, f, ch = super().profile(par, theta0)
        if self.contest:
            f = f + self.contest_nll(par) / self.wts.sum()
        return th, f, ch


v6.factor_bounds6 = factor_bounds7  # Fitter6.fit_mu resolves this module global at call time
v4.factor_bounds, v4.spec_of, v4.Fitter4 = factor_bounds7, spec_of7, Fitter7


def fit_job7(job):
    global CONTEST
    CONTEST = job[-1].get("contest")
    r = v6.fit_job6(job)  # sets v6.V6F, runs v4.fit_job4, logs the factor list
    ft = FITTER_LAST
    if v6.is_v6(r["spec"]) and ft is not None and getattr(ft, "contest", False):
        c = ft.contest_nll(r["par"])
        r["contest"] = {"nll_total": c, "n": len(ft.cy), "share_won": float(ft.cy.mean()),
                        "kappa_contest": ft.kappa_contest, "share": P.V7_CONTEST_SHARE.value,
                        "nll_pass_mean": r["nll"] - c / r["n_train"]}
        log(f"v7 joint [{r['model']} {r['label']} {r['fold']}]: contest nll {c:.2f} nats on {len(ft.cy)} contests, "
            f"pass nll mean {r['contest']['nll_pass_mean']:.6f}, joint objective {r['nll']:.6f}; kappa_def "
            f"{r['par']['kappa_def']:.4f}, kappa_contest {ft.kappa_contest:.4f}, t_react {r['par']['t_react']:.4f}")
    return r


def learn_spec7(ex, ctx, learned):
    out = v6.learn_spec6(ex, ctx, learned)
    out["centre"]["layer_icpt"] = 0.0  # the intercept column is not centred (REGLA: it IS the constant)
    out["kappa_fix"], out["kappa_fix_lo"], out["kappa_fix_hi"] = kappa_independent()
    return out


def spec7_rows():
    rows = [{"name": "V7_U_SCALE (fitted)", "tag": "LEARNED", "value": repr((SPEC7["u_mean"], SPEC7["u_sd"])),
             "why": "mean / sd of log dist, executed passes"}]
    rows += [{"name": f"V7_CENTRE {c} (fitted)", "tag": "LEARNED" if c != "layer_icpt" else "REGLA", "value": repr(v),
              "why": "mean over executed passes" if c != "layer_icpt" else "intercept column, not centred"}
             for c, v in SPEC7["centre"].items()]
    rows.append({"name": "V7_KAPPA_FIX (fitted)", "tag": "LEARNED", "value": repr((SPEC7["kappa_fix"], SPEC7["kappa_fix_lo"],
                 SPEC7["kappa_fix_hi"])), "why": f"independent kappa {P.V7_KAPPA_SOURCE.value}, step3v7_kappa.csv (est, CI)"})
    if CONTEST is not None:
        rows.append({"name": "V7_CONTEST_CUT (fitted)", "tag": "LEARNED", "value": repr(CONTEST[2]),
                     "why": "trajectory cut (m) of the loose-ball contests, separating the v2 traj_obs classes"})
    return rows


def write_constants(extra):
    path = v4.OUT / "step3v6_constants.csv"  # -> step3v7_constants.csv
    reg = pd.DataFrame(P.registry())
    reg = reg[~reg["name"].isin([e["name"] for e in extra])]
    pd.concat([reg, pd.DataFrame(extra)], ignore_index=True).to_csv(path, index=False)
    log(f"constants -> {path}")


def load_contest_or_build(only):
    if not (cst.NPZ.exists() and cst.META.exists()):
        log("contest data missing: building (pipeline/step3v7_contest.py build, ~1 min)")
        cst.build(None)
    D, A = cst.load_contest()
    cut = float(np.load(cst.NPZ)["cut"])
    if only is not None:
        m = D["match_id"].isin(only).to_numpy()
        D, A = D[m].reset_index(drop=True), {k: v[m] for k, v in A.items()}
    log(f"v7 contests loaded: {len(D)} (matches {D['match_id'].nunique()}), won by the releasing team "
        f"{D['y'].mean():.3f}, lofted {D['lofted'].mean():.3f}, cut {cut:.3f} m")
    return D, A, cut


# ============================================================================================ fit stage
def full_pred_c(fC, o, ctx):
    """full-data C7 predictions per option (calibrated columns and the second-ball probability), no Cmax. A record
    without a second-ball model (the slim records of the model bundle, API Mode 2) gives no p_second_ball."""
    sb = fC["second_ball"] if "second_ball" in fC else None
    if "second_ball" in fC and sb is None:
        raise ValueError("the full C7 record has an empty second-ball model")
    return v4.predict_cal(o, v4.dest_of_fit(fC, ctx), fC, ctx, sb)


def p_hgb_oof(o, ex, folds, full_pred, ctx):
    """ex['p_hgb']: out-of-fold HGB benchmark (path features at the C7 expected destination); adds the features to o."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    exm = o["is_receiver"].to_numpy()
    tx, ty = full_pred["exp_x"].to_numpy(), full_pred["exp_y"].to_numpy()
    o["f_seg_opp"], o["f_n_opp_3m"], o["f_tgt_opp"] = v2.path_features(o, ctx["PA"], tx, ty)
    o["f_speed"] = np.hypot(o["vx"].fillna(0), o["vy"].fillna(0))
    feats = ["dist", "angle", "f_speed", "f_seg_opp", "f_n_opp_3m", "f_tgt_opp", "is_detected"]
    exf = o.loc[exm].reset_index(drop=True)
    ex["p_hgb"] = np.nan
    for f in folds:
        trm, tem = (exf["fold"] != f).to_numpy(), (exf["fold"] == f).to_numpy()
        mdl = HistGradientBoostingClassifier(**P.V2_HGB.value).fit(exf.loc[trm, feats].astype(float), exf.loc[trm, "succ"])
        ex.loc[tem, "p_hgb"] = mdl.predict_proba(exf.loc[tem, feats].astype(float))[:, 1]


def to_v4_columns(ex):
    """the executed-pass table as report4 / write_pass_outputs expect it (v7 add-on model columns dropped)."""
    ex4 = ex.drop(columns=[c for c in ex.columns if any(c.startswith(m + "_") for m in V7_MODELS)])
    return ex4.rename(columns={"C_v6_T": "C_T_eff"})


def write_c7_outputs(p, o, ex, fits, ctx, folds, hgb_benchmark=True):
    """final chain (--c7-outputs): cache/step3v7_pass_diag + step3v7_option_psuccess from the C7 fits only. Same values
    as the full report path for every column it writes; the A / B / Cmax / v2 / v3 / lofted_type columns are absent.
    hgb_benchmark False (API Mode 2, one match outside the run) skips the out-of-fold HGB benchmark column p_hgb, the
    only part fitted here."""
    ex = ex.join(pd.concat([fits[("C", "cv5", f)]["preds"]["ex_te"] for f in folds]).drop(
        columns=["p_cal", "p_raw", "v6_T"]).add_prefix("C_"))
    oof_opts = pd.concat([fits[("C", "cv5", f)]["preds"]["o_te"] for f in folds]).sort_index()
    if "full_pred" in fits:
        full_pred = fits["full_pred"]
    else:
        if "full_pred_c7" not in fits:
            put_derived(fits, "full_pred_c7", full_pred_c(fits[("C", "full", "all")], o, ctx))
            v4.save_fits(fits)
        full_pred = fits["full_pred_c7"]
    if hgb_benchmark:
        p_hgb_oof(o, ex, folds, full_pred, ctx)
    v4.write_pass_outputs(p, o, to_v4_columns(ex), oof_opts, full_pred, ctx)


DERIVED_FROM_C = ("full_pred_c7", "full_pred", "sandwich", "numeric", "power_mean6", "kprof")


def put_derived(fits: dict, key: str, value: object) -> None:
    """an entry computed from the C7 / v7 fits, tagged with the ball physics it was computed under."""
    fits[key] = value
    fits.setdefault("derived_ball", {})[key] = v4.ball_signature()


def drop_other_physics(fits: dict) -> dict:
    """fit-cache records of C7 / v7 models and entries derived from them (put_derived tags; untagged = v1.0 =
    v4.V10_BALL) computed under another ball physics than v4.ball_signature() are dropped, so they are re-computed,
    never reused."""
    sig = v4.ball_signature()
    tags = fits.get("derived_ball", {})
    stale = [k for k, r in fits.items() if v4.is_fit_key(k) and (k[0] == "C" or k[0] in V7_MODELS)
             and r["spec"].get("ball", v4.V10_BALL) != sig]
    stale += [k for k in DERIVED_FROM_C if k in fits and tags.get(k, v4.V10_BALL) != sig]
    if stale:
        log(f"fit cache: {len(stale)} entries of another ball physics dropped (current {sig}): {stale[:8]}")
        fits = {k: r for k, r in fits.items() if k not in stale}
        fits["derived_ball"] = {k: t for k, t in tags.items() if k not in stale}
        v4.save_fits(fits)
    return fits


def fit_stage(args):
    global CONTEST
    t_start = time.time()
    log("==== step3v7 FIT start", vars(args), f"workers {v4.N_WORKERS}", f"GSR {GSR}",
        f"joint {P.V7_CONTEST_JOINT.value}")
    only, feat_pq, debug = None, FEAT_PQ, bool(args.debug_matches)
    if debug:
        dbg = Path(args.debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        v4.OUT = v4.OUTC = V7OutPath(str(dbg))
        v4.FITS_PKL, v4.DIAG_MD = dbg / "step3v7_fits_debug.pkl", dbg / "step3v7_diagnostics_debug.md"
        feat_pq = dbg / "step3v7_features_debug.parquet"
        only = np.sort(pd.read_parquet(v6.CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())[
            :args.debug_matches]
    f5 = {}
    if not debug and args.stage == "fit" and not args.c7_outputs:
        have = v4.load_fits()
        if not all(k in have for k in [(m, "full", "all") for m in ABL]) or "v5_pm_oof" not in have:
            f5 = v6.load_v5_records()
        del have
        gc.collect()
    models = ["C" if m.strip() == "C7" else m.strip() for m in args.models.split(",")]
    if "Cmax" in models:
        v3.setup(None)
        gc.collect()
    p, o, ex, ctx, learned, btab = v6.setup6(only)
    if not debug:
        ex[KEY + ["traj_obs", "succ"]].to_parquet(cst.EXEC_PQ, index=False)
    v6.V6F = add_icpt_column(v6.load_or_build_features(o, ctx["PA"], feat_pq))
    if args.stage == "features":
        D, A, cut = load_contest_or_build(only)
        return
    ctx["v6F"] = v6.V6F
    D, A, cut = load_contest_or_build(only)
    CONTEST = (D, A, cut)
    ctx["contest"] = CONTEST
    SPEC7.clear()
    SPEC7.update(learn_spec7(ex, ctx, learned))
    log("v7 learned layer constants", SPEC7)
    write_constants(spec7_rows())
    log(f"fit cache {v4.FITS_PKL}")
    fits = drop_other_physics(v4.load_fits())
    bad = [k for k, r in fits.items() if v4.is_fit_key(k) and (k[0] == "C" or k[0] in V7_MODELS)
           and r["spec"].get("v6", {}).get("name") != ("C7" if k[0] == "C" else k[0])]
    bad += [k for k, r in fits.items() if v4.is_fit_key(k) and (k[0] == "C" or k[0] in V7_MODELS)
            and (r["spec"]["v6"].get("gsr") != GSR or r["spec"]["v6"].get("contest") != bool(P.V7_CONTEST_JOINT.value)
                 or r["spec"]["v6"].get("kappa_fix") != v4.spec_of(k[0])["v6"].get("kappa_fix"))]
    if bad:
        raise RuntimeError(f"{v4.FITS_PKL} holds records that are not the current v7 spec of their key: {bad[:3]}")
    p = p[KEY + ["frame_start", "frame_end", "player_targeted_id", "player_id"]].rename(columns={"player_id": "passer_id"})
    matches = np.sort(o["match_id"].unique())
    fold_of = v2.make_folds(matches, P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    ex["fold"] = ex["match_id"].map(fold_of)
    o["fold"] = o["match_id"].map(fold_of)
    folds = sorted(set(fold_of.values()))
    log(f"options {len(o)}, executed {len(ex)}, folds {np.bincount(ex['fold'])}; contests per fold "
        f"{D['match_id'].map(fold_of).value_counts().sort_index().to_dict()}; learned", learned)
    if f5:
        v6.reuse_v5(fits, f5, ex, folds)
        del f5
        gc.collect()

    def rec(r):
        key = (r["model"], r["label"], r["fold"])
        fits[key] = r
        v4.save_fits(fits)
        log(*v4.fit_report_line(key, r))

    def test_m(f):
        return [m for m, g in fold_of.items() if g == f]
    jobs = []
    for model in models:
        spec = v4.spec_of(model)
        if (model, "full", "all") not in fits:
            jobs.append(v4.make_job4("full", model, "all", spec, ex, o, ctx, args.maxiter_full))
        for f in folds:
            if (model, "cv5", f) not in fits:
                jobs.append(v4.make_job4("cv5", model, f, spec, ex, o, ctx, args.maxiter_fold, test_m(f),
                                         with_opts=(model == "C")))
    log(f"fit jobs to run: {len(jobs)} ({models})")
    gc.collect()
    v3.run_pool(fit_job7, jobs, v4.N_WORKERS, rec)
    del jobs
    log(f"fits done {time.time() - t_start:.0f}s")
    if args.no_report:
        return
    have = [m for m in ["C"] + [m for m in V7_MODELS if m != "C7"] if all((m, l, f) in fits for l, f in
                                                                          [("full", "all")] + [("cv5", f) for f in folds])]
    if "C" not in have:
        log("C7 fits incomplete: report skipped")
        return
    for mdl in have:
        pr = pd.concat([fits[(mdl, "cv5", f)]["preds"]["ex_te"] for f in folds])
        assert pr.index.is_unique and len(pr) == len(ex)
        ex = ex.join(pr[["p_cal", "p_raw"] + (["v6_T"] if "v6_T" in pr else [])].add_prefix(f"{mdl}_"))
    if args.c7_outputs:
        write_c7_outputs(p, o, ex, fits, ctx, folds)
        write_constants(spec7_rows())
        log(f"==== FIT done (C7 outputs only) in {time.time() - t_start:.0f}s")
        return
    full_abl = all((m, "full", "all") in fits for m in ABL) and all((m, "cv5", f) in fits for m in ABL for f in folds)
    if debug or not full_abl:
        log("report PARTIAL (" + ("debug" if debug else "A / B / Cmax missing") + "): v4 report skipped; v7 tables only")
        report7(ex, fits, ctx, folds, have, partial=True)
        log(f"==== FIT done in {time.time() - t_start:.0f}s")
        return
    fC = fits[("C", "full", "all")]
    if "sandwich" not in fits:
        put_derived(fits, "sandwich", v4.sandwich4(ex, ctx, fC))
        v4.save_fits(fits)
    for mdl in ABL:
        pr = pd.concat([fits[(mdl, "cv5", f)]["preds"]["ex_te"] for f in folds])
        ex = ex.join(pr.add_prefix(f"{mdl}_"))
    ex = ex.join(pd.concat([fits[("C", "cv5", f)]["preds"]["ex_te"] for f in folds]).drop(
        columns=["p_cal", "p_raw", "v6_T"]).add_prefix("C_"))
    oof_opts = pd.concat([fits[("C", "cv5", f)]["preds"]["o_te"] for f in folds]).sort_index()
    if "full_pred" not in fits:
        full_pred = full_pred_c(fC, o, ctx)
        fM = fits[("Cmax", "full", "all")]
        pm = v4.predict4(o, v4.DestLattice(), fM["par"], fM["theta"], fM["spec"], ctx, fM["pim"])
        full_pred["p_cmax_cal"] = v3.platt_apply(pm["p_raw"].to_numpy(), fM["platt"]["p_raw"])
        put_derived(fits, "full_pred", full_pred)
        v4.save_fits(fits)
    full_pred = fits["full_pred"]
    if "numeric" not in fits:
        put_derived(fits, "numeric", v4.numeric_checks4(o, ex, ctx, fC))
        v4.save_fits(fits)
    p_hgb_oof(o, ex, folds, full_pred, ctx)
    f4 = {k: r for k, r in fits.items() if not (v4.is_fit_key(k) and k[0] not in ("A", "B", "C", "Cmax"))}
    v4.report4(p, o, to_v4_columns(ex), f4, oof_opts, full_pred, learned, ctx, args)
    report7(ex, fits, ctx, folds, have, partial=False)
    write_constants(spec7_rows())
    log(f"==== FIT done in {time.time() - t_start:.0f}s")


# ============================================================================================ v7 report
def physics_table(fits, folds, have):
    """kappa_def / t_react: C7 (full, folds; curvature CI in the fit space), v6 C6, v5 C, independent estimates."""
    from scipy.stats import norm
    z = norm.ppf(0.5 + P.V6_CI_LEVEL.value / 2)
    rows = []
    for mdl in have:
        for lab, fo in [("full", "all")] + [("cv5", f) for f in folds]:
            r = fits[(mdl, lab, fo)]
            cv = {c["param"]: c for c in r.get("curv", [])}
            for nm in ["kappa_def", "t_react", "v_max", "sigma", "lambda_att"]:
                est = float(r["par"][nm])
                c = cv.get(nm, {})
                se = c.get("se_fit_space", np.nan)
                lo = hi = np.nan
                if c.get("space") == "log" and np.isfinite(se):
                    lo, hi = est * np.exp(-z * se), est * np.exp(z * se)
                rows.append({"source": f"v7 {'C7' if mdl == 'C' else mdl} {lab} {fo}", "param": nm, "est": est,
                             "lo": lo, "hi": hi, "ci": "curvature of the joint objective (fit space)",
                             "contest_nll": r.get("contest", {}).get("nll_total", np.nan)})
    for src, path in [("v6 C6 full", OUTPUT_DIR / "step3v6_params.csv"), ("v5 C full", OUTPUT_DIR / "step3v5_params.csv")]:
        if path.exists():
            t = pd.read_csv(path)
            t = t[(t["model"] == "C") & (t["label"] == "full")]
            if len(t):
                for nm in ["kappa_def", "t_react"]:
                    rows.append({"source": src, "param": nm, "est": float(t.iloc[0][nm]), "ci": "fit record"})
    kp = OUTPUT_DIR / "step3v7_kappa.csv"
    if kp.exists():
        k = pd.read_csv(kp)
        for _, rr in k[k["definition"] == "nn"].iterrows():
            if "ratio" not in str(rr["sample"]):
                rows.append({"source": f"independent {rr['sample']} (nn)", "param": "kappa_def", "est": rr["kappa"],
                             "lo": rr["lo"], "hi": rr["hi"], "ci": "match bootstrap"})
    cp = OUTPUT_DIR / "step3v7_contest_physics.csv"
    if cp.exists():
        c = pd.read_csv(cp)
        c = c[c["point"].str.startswith("contest-only")]
        for _, rr in c.iterrows():
            rows.append({"source": "contest-only likelihood (C6 physics)", "param": "kappa_def",
                         "est": rr["kappa_def"], "lo": rr["lo"], "hi": rr["hi"], "ci": "LR profile"})
    T = pd.DataFrame(rows)
    full = T[T["source"] == "v7 C7 full all"].set_index("param")
    ind = T[T["source"].str.startswith("independent pass_lofted")]
    ind = T[T["source"].str.contains("pass_lofted")] if not len(ind) else ind
    if "kappa_def" in full.index and len(ind):
        kv, klo, khi = full.loc["kappa_def", ["est", "lo", "hi"]]
        T.attrs["accept_kappa"] = bool(((ind["lo"] <= kv) & (kv <= ind["hi"])).any()
                                       or ((ind["est"] >= klo) & (ind["est"] <= khi)).any())
    return T


def unchosen_table(out):
    """v7 vs v6 vs v5 on unchosen options (full fits): top-option change, SkillCorner agreement (step3v6_diag p23)."""
    from scipy.stats import spearmanr
    cols = ["match_id", "event_id", "player_id", "is_receiver", "sc_xpass_completion", "p_full"]
    paths = {"v5": PLAIN_CACHE / "step3v5_option_psuccess.parquet", "v6": PLAIN_CACHE / "step3v6_option_psuccess.parquet",
             "v7": v4.OUTC / "step3v6_option_psuccess.parquet"}
    have = {k: pd.read_parquet(p, columns=cols) for k, p in paths.items() if p.exists()}
    if "v7" not in have:
        return pd.DataFrame()
    df = have["v7"].rename(columns={"p_full": "v7"})
    for k in ["v5", "v6"]:
        if k in have:
            b = have[k]
            if len(b) == len(df) and (b["player_id"].to_numpy() == df["player_id"].to_numpy()).all():
                df[k] = b["p_full"].to_numpy()
    rows = []
    un = df[~df["is_receiver"].astype(bool)]
    for k in [c for c in ["v5", "v6", "v7"] if c in df]:
        q = un[un["sc_xpass_completion"].notna() & un[k].notna()]
        rows.append({"model": k, "what": "unchosen vs SkillCorner", "n": len(q),
                     "spearman": spearmanr(q[k], q["sc_xpass_completion"])[0],
                     "mae": float((q[k] - q["sc_xpass_completion"]).abs().mean()), "mean_p": float(un[k].mean())})
    for ref in [c for c in ["v5", "v6"] if c in df]:
        g = df[df[ref].notna() & df["v7"].notna()].groupby(["match_id", "event_id"])
        chg = [q[ref].to_numpy().argmax() != q["v7"].to_numpy().argmax() for _, q in g if len(q) >= 3]
        rows.append({"model": "v7", "what": f"top option changes vs {ref} (passes with >= 3 options)", "n": len(chg),
                     "share": float(np.mean(chg))})
    T = pd.DataFrame(rows)
    T.to_csv(out / "step3v7_unchosen.csv", index=False)
    return T


def report7(ex, fits, ctx, folds, have, partial):
    out = v4.OUT
    if "power_mean6" not in fits:
        pm, tt = v6.power_mean6(ex, fits, ctx, folds)
        put_derived(fits, "power_mean6", {"oof": pd.DataFrame({**{k: ex[k].to_numpy() for k in KEY + ["player_id"]},
                                                                "C7_pm_p_cal": pm}), "tau": tt})
        v4.save_fits(fits)
    fits["power_mean6"]["tau"].to_csv(out / "step3v7_power_mean_tau.csv", index=False)
    D = ex[KEY + ["player_id", "succ", "dist", "fold"] + [c for c in ex.columns if c.endswith("_p_cal")
                                                          and c.split("_")[0] in ["C"] + list(V7_MODELS)]].copy()
    D = D.merge(fits["power_mean6"]["oof"], on=KEY + ["player_id"], how="left")
    sl = ["traj_obs", "lofted_type", "tband", "one_touch", "is_header", "is_detected"]
    for tag, path, cols in [("v5", v6.V5_DIAG, ["C_p_cal"]), ("v6", V6_DIAG, ["C_p_cal"])]:
        if path.exists():
            d = pd.read_parquet(path, columns=KEY + ["player_id"] + cols + ([c for c in sl] if tag == "v5" else []))
            d = d.rename(columns={"C_p_cal": f"{tag}_C_p_cal"})
            d["event_id"] = d["event_id"].astype(D["event_id"].dtype)
            D = D.merge(d, on=KEY + ["player_id"], how="left")
    if "v5_pm_oof" in fits:
        pm5 = fits["v5_pm_oof"].rename(columns={"C_pm_p_cal": "v5_pm_p_cal"})
        pm5["event_id"] = pm5["event_id"].astype(D["event_id"].dtype)
        D = D.merge(pm5, on=KEY + ["player_id"], how="left")
    D["dband"] = pd.cut(D["dist"], list(P.V6_SLICE_DIST.value), right=False).astype(str)
    models = [("v5 C (contact)", "v5_C_p_cal"), ("v5 C + power mean", "v5_pm_p_cal"), ("v6 C6", "v6_C_p_cal"),
              ("v7 C7", "C_p_cal"), ("v7 C7 + power mean", "C7_pm_p_cal")] + \
             [(f"v7 {m}", f"{m}_p_cal") for m in V7_MODELS if m != "C7"]
    rows = []
    for by in ["all", "dband"] + sl:
        if by != "all" and by not in D:
            continue
        for lv, g in ([("all", D)] if by == "all" else list(D.groupby(by, observed=True))):
            if len(g) < 30:
                continue
            for name, col in models:
                if col in g and g[col].notna().any():
                    rows.append({"by": by, "level": lv, "model": name, **v6._mets(g[col].to_numpy(float),
                                                                                  g["succ"].to_numpy(float))})
    vt = pd.DataFrame(rows)
    vt.to_csv(out / "step3v7_vs_v6_v5.csv", index=False)
    # C7 vs C6 (v6 OOF, same passes) and C7x / add-ones vs C7: match bootstrap; V7_C7X_RULE
    yv = D["succ"].to_numpy(float)
    base = v6._ll(D["C_p_cal"].to_numpy(float), yv)
    crow = []
    for m, ref, refll in ([("C7", "v6 C6", v6._ll(D["v6_C_p_cal"].to_numpy(float), yv))] if "v6_C_p_cal" in D else []) + \
            [(m, "C7", base) for m in V7_MODELS if m != "C7"]:
        c = "C_p_cal" if m == "C7" else f"{m}_p_cal"
        if c not in D:
            continue
        dl = v6._ll(D[c].to_numpy(float), yv) - refll
        for by in ["all", "dband", "traj_obs"]:
            for lv, idx in ([("all", np.arange(len(D)))] if by == "all" else
                            [(k, np.flatnonzero(D[by].astype(str).to_numpy() == k)) for k in sorted(D[by].astype(str).unique())]
                            if by in D else []):
                if len(idx) < 30:
                    continue
                mu, lo, hi, n = v6._boot(dl[idx], D["match_id"].to_numpy()[idx])
                crow.append({"model": m, "vs": ref, "by": by, "level": lv, "n": n, "dLL": mu, "ci_lo": lo, "ci_hi": hi,
                             "improves_ci_excl_0": hi < 0, "worse_ci_excl_0": lo > 0})
    ct = pd.DataFrame(crow)
    ct.to_csv(out / "step3v7_c7x_vs_c7.csv", index=False)
    dec = []
    if len(ct):
        allr = ct[(ct["by"] == "all") & (ct["vs"] == "C7")].set_index("model")
        joint = bool(allr.loc["C7x", "improves_ci_excl_0"]) if "C7x" in allr.index else None
        for g, m in [("tm", "C7tm"), ("land", "C7land"), ("lane", "C7lane")]:
            if joint is None:
                verdict = "C7x not fitted"
            elif not joint:
                verdict = "NOT kept (step 1: C7x vs C7 CI does not exclude 0)"
            elif m not in allr.index:
                verdict = f"PENDING: step 1 passed; fit {m} (--models C7,C7x,{m}) for step 2"
            else:
                verdict = "KEPT" if bool(allr.loc[m, "improves_ci_excl_0"]) else "NOT kept (add-one CI includes 0)"
            dec.append({"group": g, "rule": "V7_C7X_RULE", "joint_C7x_improves": joint, "verdict": verdict})
    dt = pd.DataFrame(dec)
    dt.to_csv(out / "step3v7_c7x_decision.csv", index=False)
    ft = v6.factor_table6(fits, folds, have).replace({"model": {"C6": "C7"}})
    ft["natural"] = np.where(ft["param"].str.startswith("log_"), ft["natural"].str.replace("h =", "w ="), ft["natural"])
    ft.to_csv(out / "step3v7_factors_v7.csv", index=False)
    et, ett = v6.efftemp6(fits, folds, have, ex)
    et.replace({"model": {"C6": "C7"}}).to_csv(out / "step3v7_efftemp.csv", index=False)
    ett.replace({"model": {"C6": "C7"}}).to_csv(out / "step3v7_efftemp_traj.csv", index=False)
    if "kprof" not in fits:
        kp = [v6.kernel_profile(fits[("C7x", "full", "all")], ex, ctx, "log_w_lane").assign(model="C7x")] \
            if "C7x" in have else []
        put_derived(fits, "kprof", pd.concat(kp, ignore_index=True) if kp else pd.DataFrame())
        v4.save_fits(fits)
    fits["kprof"].to_csv(out / "step3v7_kernel_profile.csv", index=False)
    pt = physics_table(fits, folds, have)
    pt.to_csv(out / "step3v7_physics_vs_independent.csv", index=False)
    acc = pt.attrs.get("accept_kappa")
    ut = unchosen_table(out) if not partial else pd.DataFrame()
    v7p = v4.param_table4({k: r for k, r in fits.items() if v4.is_fit_key(k) and k[0] in ["C"] + list(V7_MODELS)})
    v7p.to_csv(out / "step3v7_params_v7.csv", index=False)
    piv = vt.pivot_table(index=["by", "level", "model"], values=["n", "auc", "ece", "slope", "logloss"], aggfunc="first")
    v4.md("\n## v7 additions" + (" (PARTIAL: debug or ablations missing)" if partial else "") +
          f"\n\nC7 = C6 - press kernel + learned layer intercept, def_n_goalside_rec '{GSR}', joint contest likelihood "
          f"{P.V7_CONTEST_JOINT.value}. Internally C7 is model key 'C'.\n\n"
          "v7 vs v6 vs v5 by slice, OOF, calibrated (`step3v7_vs_v6_v5.csv`):\n\n" + v4.tbl(piv, 4)
          + "\n\nPhysics vs the independent kappa (`step3v7_physics_vs_independent.csv`; kappa acceptance part "
            f"(kappa inside an independent loose-ball CI or vice versa): {acc}):\n\n" + v4.tbl(pt.set_index(["source", "param"]), 4)
          + "\n\nFactors (`step3v7_factors_v7.csv`):\n\n" + v4.tbl(ft.set_index(["model", "param"]), 4)
          + "\n\nEffective temperature (`step3v7_efftemp.csv`):\n\n"
          + v4.tbl(et[et["fit"] == "full all"].set_index(["model", "dist_m", "pi"]), 3)
          + ("\n\nLane kernel width profile (`step3v7_kernel_profile.csv`):\n\n" + v4.tbl(fits["kprof"], 4)
             if len(fits["kprof"]) else "")
          + "\n\nStage-2 power mean on C7 (`step3v7_power_mean_tau.csv`):\n\n"
          + v4.tbl(fits["power_mean6"]["tau"].set_index("fold"), 4)
          + "\n\nC7 vs v6 C6 and C7x / add-ones vs C7 (`step3v7_c7x_vs_c7.csv`):\n\n"
          + (v4.tbl(ct.set_index(["model", "vs", "by", "level"]), 4) if len(ct) else "nothing to compare.")
          + f"\n\nRule V7_C7X_RULE: {P.V7_C7X_RULE.value}\n\n" + (v4.tbl(dt.set_index("group")) if len(dt) else "")
          + ("\n\nUnchosen options (`step3v7_unchosen.csv`):\n\n" + v4.tbl(ut, 4) if len(ut) else "") + "\n")
    log("v7 report written:", out, "kappa acceptance part:", acc)


def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="fit", choices=["features", "fit"])
    ap.add_argument("--models", default="C7,C7x")
    ap.add_argument("--maxiter-full", type=int, default=P.V4_MAXITER_FULL.value)
    ap.add_argument("--maxiter-fold", type=int, default=P.V4_MAXITER_FOLD.value)
    ap.add_argument("--debug-matches", type=int, default=0)
    ap.add_argument("--debug-dir", default=str(OUTPUT_DIR / "step3v7_debug"))
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--c7-outputs", action="store_true",
                    help="final chain: after the C7 fits write only cache/step3v7_pass_diag + step3v7_option_psuccess "
                         "(no A / B / Cmax fits, no v3 / v4 report inputs, no sandwich / numeric checks)")
    args = ap.parse_args()
    bad = [m for m in args.models.split(",") if m.strip() not in V7_MODELS + ABL]
    if bad:
        raise SystemExit(f"unknown models {bad}; choose from {V7_MODELS + ABL}")
    return fit_stage(args)


if __name__ == "__main__":
    main_cli()
