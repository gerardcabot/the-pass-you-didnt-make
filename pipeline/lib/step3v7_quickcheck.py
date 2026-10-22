"""Step 3 v7 quick check (criteria: outputs/step3v7_quickcheck.md, written before this ran).

Frozen physics per point, inner block (theta_C + option layer) re-fitted on the 4 training folds of the 5 match-grouped
folds and scored on the held-out fold (step3v6_diag p2oof design; q / pim of the C6 full fit).
  --stage c6                 (i) C6 as fitted, (ii) C6 - kernel + layer intercept, both at the C6 physics
  --stage kappa --kappa K    1-D t_react profile at kappa_def = K (full-data joint objective: pass nll with the inner
                             block re-fitted + contest nll with its own LEARNED kappa_contest), then at the profiled t:
                             (iii) raw def_n_goalside_rec, (iv) its in-fold OLS residual on the time margin, (v) removed
  --stage summary            Delta log-loss CIs vs C6, AUC / ECE / slope by slice, unchosen-option table
Unchosen options: the first 2 matches of fold 0 (held out from the fold-0 fits), every option of their passes.
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
import step3v7_pass_success as v7  # noqa: E402  (v7 patches: layer_icpt, factor bounds)
import step3v6_diag as dg  # noqa: E402
from step3v7_contest import load_contest, contest_R, contest_nll  # noqa: E402

v6, v4, v3, P = v7.v6, v7.v4, v7.v3, v7.P
OUT, CC = v7.OUTPUT_DIR, v7.PLAIN_CACHE
KEY = v4.KEY
sig, log = v6.sig, v4.log
v6.LIN["gsrraw"] = ["def_n_goalside_rec"]
v6.LIN["gsrres"] = ["gsr_resid"]
v6.ORDER[:] = ["icpt", "shape", "shape7", "gsrraw", "gsrres", "exec", "execlin", "tm", "land", "lane"]
VAR = {"(i) C6": ("temp", "shape", "exec"),
       "(ii) C6-kern+icpt": ("temp", "icpt", "shape", "execlin"),
       "(iii) +kappa_ind, t prof": ("temp", "icpt", "shape", "execlin"),
       "(iv) gsr resid": ("temp", "icpt", "shape7", "gsrres", "execlin"),
       "(v) gsr removed": ("temp", "icpt", "shape7", "execlin")}


def vspec(rC, groups):
    v = rC["spec"]["v6"]
    return {**rC["spec"], "v6": {**v, "groups": groups, "centre": {**v["centre"], "layer_icpt": 0.0, "gsr_resid": 0.0}}}


def set_layer(ft, frame, spec, pi, D0, th_full, names_full):
    ft.spec = spec
    ft.L = v6.OptLayer(frame, spec, ft.PA_, pi, D0[0], D0[1])
    ft.mu_names = ft.mu_names[:ft.k] + ft.L.names
    ref = dict(zip(names_full, th_full))
    return np.array(list(th_full[:ft.k]) + [ref.get(nm, np.log(P.V6_KERNEL_H_START.value) if nm.startswith("log_") else 0.0)
                                            for nm in ft.L.names])


def resid_coef(gsr, tm, tr):
    ok = tr & np.isfinite(gsr) & np.isfinite(tm)
    b, a = np.polyfit(tm[ok], gsr[ok], 1)
    return a, b, float(np.nanmean(tm[tr]))


def apply_resid(gsr, tm, coef):
    a, b, mtm = coef
    return gsr - (a + b * np.where(np.isfinite(tm), tm, mtm))


def setup():
    t0 = time.time()
    fits = dg.load_slim()
    o, ex, ctx, folds = dg.setup_all()
    v6.V6F = v7.add_icpt_column(v6.V6F)
    v6.V6F["gsr_resid"] = np.nan
    ctx["v6F"] = v6.V6F
    rC = fits[("C", "full", "all")]
    ft, pi = dg.make_fitter(rC, ex, ctx, "qc")
    ft.PA_ = ctx["PA"]
    D, A = load_contest()
    Rc, yc = contest_R(D, A)
    play = {"mode": rC["spec"]["play"], **ctx["play"]}
    log(f"qc setup {time.time() - t0:.0f}s; passes {len(ex)}; contests {len(yc)} (clearances)")
    return fits, o, ex, ctx, folds, rC, ft, pi, (Rc, yc, play)


def contest_prof(par, C, ctx):
    """contest nll with its own LEARNED kappa_contest (motion physics shared): min over log kappa_c."""
    from scipy.optimize import minimize_scalar
    Rc, yc, play = C
    lo, hi = np.log(P.V2_PHYS_BOUNDS.value["kappa_def"])
    r = minimize_scalar(lambda lk: contest_nll(dict(par, kappa_def=float(np.exp(lk))), Rc, yc, ctx["ballp"], play),
                        bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
    return float(r.fun), float(np.exp(r.x))


def oof(ft, ch, ex, folds, spec_groups, rC, pi, D0, par, tag, keep_theta):
    names_full = v6.factor_names6(rC["cols"], rC["spec"])
    th_full = np.asarray(rC["theta"], float)
    spec = vspec(rC, spec_groups)
    li, pp = np.full(len(ex), np.nan), np.full(len(ex), np.nan)
    gsr = v6.V6F.loc[ex["oidx"].to_numpy(), "def_n_goalside_rec"].to_numpy(float)
    tm = v6.tm_raw(ft.PA_, ex["pidx"].to_numpy(), ex["col"].to_numpy(), D0[0], D0[1], par)[:, 1]
    thetas = {}
    for f in folds:
        te = (ex["fold"] == f).to_numpy()
        coef = None
        if "gsrres" in spec_groups:
            coef = resid_coef(gsr, tm, ~te)
            v6.V6F.loc[ex["oidx"].to_numpy(), "gsr_resid"] = apply_resid(gsr, tm, coef)
        th0 = set_layer(ft, ex, spec, pi, D0, th_full, names_full)
        ft.wts = (~te).astype(float)
        th, _ = ft.fit_mu(ch, th0)
        li[te] = -ft.nll(th, ch, per_pass=True)[0][te]
        ell = dg.ell_of(ft, ch, th)
        pp[te] = sig(ft.L.eta(ell, th[ft.k:], None)[0])[te]
        thetas[f] = (th, list(ft.mu_names), coef)
        if "layer_icpt" in ft.mu_names:
            log(f"  {tag} fold {f}: layer_icpt {th[ft.mu_names.index('layer_icpt')]:.3f}")
    ft.wts = np.ones(len(ex))
    log(f"{tag}: OOF log-loss {np.nanmean(li):.5f}")
    return li, pp, (thetas if keep_theta else None)


def unchosen(o, ctx, rC, par, layers, folds_ex):
    """P of every option of the first 2 fold-0 matches with the fold-0 layers (held out)."""
    m0 = np.sort(folds_ex.loc[folds_ex["fold"] == 0, "match_id"].unique())[:2]
    osub = o[o["match_id"].isin(m0)].reset_index(drop=True).copy()
    if "succ" not in osub:
        osub["succ"] = 0
    osub["succ"] = osub["succ"].fillna(0)
    dest = v4.dest_of_fit(rC, ctx)
    pi = v3.traj_prior_apply(rC["pim"], osub)
    ftO = v6.Fitter6(osub, dest(osub), ctx["PA"], ctx["ballp"], ctx["play"], rC["spec"], ctx["scal"], pi, tag="qc opts")
    ftO.PA_ = ctx["PA"]
    D0 = (ftO.L.Dx, ftO.L.Dy)
    ch = ftO.chunks(par)
    res = osub[KEY + ["player_id"]].copy()
    gsr = v6.V6F.loc[osub["oidx"].to_numpy(), "def_n_goalside_rec"].to_numpy(float)
    tm = v6.tm_raw(ctx["PA"], osub["pidx"].to_numpy(), osub["col"].to_numpy(), D0[0], D0[1], par)[:, 1]
    for tag, (groups, thetas) in layers.items():
        th, names, coef = thetas[0]
        if coef is not None:
            v6.V6F.loc[osub["oidx"].to_numpy(), "gsr_resid"] = apply_resid(gsr, tm, coef)
        spec = vspec(rC, groups)
        ftO.spec = spec
        ftO.L = v6.OptLayer(osub, spec, ctx["PA"], pi, D0[0], D0[1])
        assert ftO.L.names == names[ftO.k:], (ftO.L.names, names[ftO.k:])
        ell = dg.ell_of(ftO, ch, th)
        res[tag] = sig(ftO.L.eta(ell, th[ftO.k:], None)[0])
    del ftO, ch
    gc.collect()
    return res


def stage_c6(args):
    fits, o, ex, ctx, folds, rC, ft, pi, C = setup()
    D0 = (ft.L.Dx, ft.L.Dy)
    par = dict(rC["par"])
    ch = ft.chunks(par)
    out = ex[KEY + ["player_id", "fold", "succ", "dist", "match_id"]].copy()
    out = out.loc[:, ~out.columns.duplicated()]
    layers = {}
    for tag in ["(i) C6", "(ii) C6-kern+icpt"]:
        li, pp, th = oof(ft, ch, ex, folds, VAR[tag], rC, pi, D0, par, tag, True)
        out[f"li|{tag}"], out[f"p|{tag}"] = li, pp
        layers[tag] = (VAR[tag], th)
    cn, kc = contest_prof(par, C, ctx)
    log(f"contest at C6 physics: nll {cn:.2f}, kappa_contest {kc:.3f}")
    pd.DataFrame([{"point": "C6 physics", **par, "contest_nll": cn, "kappa_contest": kc}]).to_csv(
        OUT / "step3v7_qc_points_c6.csv", index=False)
    out.to_parquet(CC / "step3v7_qc_c6.parquet", index=False)
    del ft, ch
    gc.collect()
    unchosen(o, ctx, rC, par, layers, ex).to_parquet(CC / "step3v7_qc_unch_c6.parquet", index=False)
    log("stage c6 done")


def stage_kappa(args):
    fits, o, ex, ctx, folds, rC, ft, pi, C = setup()
    D0 = (ft.L.Dx, ft.L.Dy)
    names_full = v6.factor_names6(rC["cols"], rC["spec"])
    th_full = np.asarray(rC["theta"], float)
    spec3 = vspec(rC, VAR["(iii) +kappa_ind, t prof"])
    rows = []
    for t_ in args.t_grid:
        t1 = time.time()
        par = dict(rC["par"], kappa_def=args.kappa, t_react=t_)
        ch = ft.chunks(par)
        th0 = set_layer(ft, ex, spec3, pi, D0, th_full, names_full)
        ft.wts = np.ones(len(ex))
        th, fv = ft.fit_mu(ch, th0)
        cn, kc = contest_prof(par, C, ctx)
        rows.append({"kappa_def": args.kappa, "t_react": t_, "pass_nll_total": fv * len(ex), "contest_nll": cn,
                     "kappa_contest": kc, "joint_total": fv * len(ex) + cn, "secs": time.time() - t1})
        log("t profile", rows[-1])
        del ch
        gc.collect()
    T = pd.DataFrame(rows)
    i = int(T["joint_total"].idxmin())
    edge = i in (0, len(T) - 1)
    if not edge:
        x, yv = T["t_react"].to_numpy()[i - 1:i + 2], T["joint_total"].to_numpy()[i - 1:i + 2]
        c2, c1, _ = np.polyfit(x, yv, 2)
        t_star = float(np.clip(-c1 / (2 * c2), x[0], x[2])) if c2 > 0 else float(x[1])
    else:
        t_star = float(T["t_react"].iloc[i])
    T["t_star"], T["t_star_at_grid_edge"] = t_star, edge
    T.to_csv(OUT / f"step3v7_qc_tprofile_{args.tag}.csv", index=False)
    log(f"t_react* {t_star:.4f} (grid edge {edge})")
    par = dict(rC["par"], kappa_def=args.kappa, t_react=t_star)
    ch = ft.chunks(par)
    out = ex[KEY + ["player_id"]].copy()
    layers = {}
    for tag in ["(iii) +kappa_ind, t prof", "(iv) gsr resid", "(v) gsr removed"]:
        nm = f"{tag} @k{args.kappa:g}"
        li, pp, th = oof(ft, ch, ex, folds, VAR[tag], rC, pi, D0, par, nm, True)
        out[f"li|{nm}"], out[f"p|{nm}"] = li, pp
        layers[nm] = (VAR[tag], th)
    cn, kc = contest_prof(par, C, ctx)
    pd.DataFrame([{"point": f"kappa {args.kappa} t*", **par, "contest_nll": cn, "kappa_contest": kc}]).to_csv(
        OUT / f"step3v7_qc_points_{args.tag}.csv", index=False)
    out.to_parquet(CC / f"step3v7_qc_{args.tag}.parquet", index=False)
    del ft, ch
    gc.collect()
    unchosen(o, ctx, rC, par, layers, ex).to_parquet(CC / f"step3v7_qc_unch_{args.tag}.parquet", index=False)
    log(f"stage kappa {args.tag} done")


def stage_summary(args):
    from scipy.stats import spearmanr
    D = pd.read_parquet(CC / "step3v7_qc_c6.parquet")
    U = pd.read_parquet(CC / "step3v7_qc_unch_c6.parquet")
    for tag in args.tags:
        D = D.merge(pd.read_parquet(CC / f"step3v7_qc_{tag}.parquet"), on=KEY + ["player_id"], how="left")
        U = U.merge(pd.read_parquet(CC / f"step3v7_qc_unch_{tag}.parquet"), on=KEY + ["player_id"], how="left")
    dgx = pd.read_parquet(CC / "step3v6_pass_diag.parquet", columns=KEY + ["player_id", "traj_obs", "is_header"])
    dgx["event_id"] = dgx["event_id"].astype(D["event_id"].dtype)
    D = D.merge(dgx, on=KEY + ["player_id"], how="left")
    var = [c[3:] for c in D.columns if c.startswith("li|")]
    mids, y = D["match_id"].to_numpy(), D["succ"].to_numpy(float)
    rows = []
    base = D["li|(i) C6"].to_numpy()
    for v in var:
        m, lo, hi, n = dg.boot(D[f"li|{v}"].to_numpy() - base, mids)
        rows.append({"variant": v, "vs": "(i) C6", "oof_logloss": float(D[f"li|{v}"].mean()), "dLL": m, "lo": lo,
                     "hi": hi, "not_worse_than_C6": lo <= 0 or hi <= 0, "better_ci_excl_0": hi < 0})
    for k in sorted({v.split("@")[1] for v in var if "@" in v}):
        r3, r4, r5 = [f"{t} @{k}" for t in ["(iii) +kappa_ind, t prof", "(iv) gsr resid", "(v) gsr removed"]]
        for a_, b_ in [(r3, r5), (r4, r5), (r3, "(ii) C6-kern+icpt")]:
            if f"li|{a_}" in D and f"li|{b_}" in D:
                m, lo, hi, n = dg.boot(D[f"li|{a_}"].to_numpy() - D[f"li|{b_}"].to_numpy(), mids)
                rows.append({"variant": a_, "vs": b_, "dLL": m, "lo": lo, "hi": hi, "better_ci_excl_0": hi < 0})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "step3v7_qc_delta.csv", index=False)
    sl = {"all": np.ones(len(D), bool), "0-10 m": (D["dist"] < 10).to_numpy(),
          "20-30 m": ((D["dist"] >= 20) & (D["dist"] < 30)).to_numpy(), "lofted": (D["traj_obs"] == "lofted").to_numpy(),
          "header": D["is_header"].fillna(False).astype(bool).to_numpy()}
    mrows = []
    for s_, msk in sl.items():
        for v in var:
            mrows.append({"slice": s_, "variant": v, **v6._mets(D[f"p|{v}"].to_numpy(float)[msk], y[msk])})
    M = pd.DataFrame(mrows)
    M.to_csv(OUT / "step3v7_qc_metrics.csv", index=False)
    # unchosen
    cols = ["match_id", "event_id", "player_id", "is_receiver", "sc_xpass_completion", "p_full"]
    o5 = pd.read_parquet(CC / "step3v5_option_psuccess.parquet", columns=cols).rename(columns={"p_full": "v5 full"})
    o6 = pd.read_parquet(CC / "step3v6_option_psuccess.parquet", columns=cols[:3] + ["p_full"]).rename(
        columns={"p_full": "v6 C6 full"})
    for t in (o5, o6):
        t["event_id"] = t["event_id"].astype(U["event_id"].dtype)
    U = U.merge(o5, on=KEY + ["player_id"], how="left").merge(o6, on=KEY + ["player_id"], how="left")
    uv = [c for c in U.columns if c.startswith("(")] + ["v6 C6 full", "v5 full"]
    un = U[~U["is_receiver"].fillna(False).astype(bool)]
    urows = []
    for v in uv:
        q = un[un["sc_xpass_completion"].notna() & un[v].notna()]
        r = {"variant": v, "n_unchosen_sc": len(q), "sc_spearman": spearmanr(q[v], q["sc_xpass_completion"])[0],
             "sc_mae": float((q[v] - q["sc_xpass_completion"]).abs().mean()), "mean_p_unchosen": float(un[v].mean())}
        for ref in ["(i) C6", "v5 full"]:
            g = U[U[v].notna() & U[ref].notna()].groupby(KEY)
            chg = [q_[ref].to_numpy().argmax() != q_[v].to_numpy().argmax() for _, q_ in g if len(q_) >= 3]
            r[f"top_change_vs_{ref}"] = float(np.mean(chg)) if chg else np.nan
            r["n_passes"] = len(chg)
        urows.append(r)
    UT = pd.DataFrame(urows)
    UT.to_csv(OUT / "step3v7_qc_unchosen.csv", index=False)
    pts = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("step3v7_qc_points_*.csv"))], ignore_index=True)
    tp = pd.concat([pd.read_csv(p).assign(tag=p.stem) for p in sorted(OUT.glob("step3v7_qc_tprofile_*.csv"))],
                   ignore_index=True)
    pd.set_option("display.width", 250)
    log("\nDELTA\n" + T.round(5).to_string() + "\nMETRICS\n" + M.pivot_table(index="variant", columns="slice",
        values=["logloss", "auc", "ece", "slope"]).round(4).to_string() + "\nUNCHOSEN\n" + UT.round(4).to_string()
        + "\nPOINTS\n" + pts.round(4).to_string() + "\nTPROFILE\n" + tp.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["c6", "kappa", "summary"], required=True)
    ap.add_argument("--kappa", type=float, default=np.nan)
    ap.add_argument("--tag", default="")
    ap.add_argument("--t-grid", type=float, nargs="+", default=[0.166, 0.369, 0.533])
    ap.add_argument("--tags", nargs="*", default=[])
    a = ap.parse_args()
    {"c6": stage_c6, "kappa": stage_kappa, "summary": stage_summary}[a.stage](a)
