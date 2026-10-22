"""Step 3 v7: factorised pass-success check (criteria: outputs/step3v7_factor_check.md section 0, written before this ran).

P(success) = P_a * r_a + (1 - P_a) * r_d
  P_a : simulate4 team output (passing team touches first), AggQ over the option's nodes; physics (t_react, v_max, sigma,
        lambda_att, kappa) fitted ONLY on the first-touch label (step3v5_next_possession n1_same_team, the sample of the
        direct kappa measurement). --kmode F1: one kappa_def; F2: kappa_ground / kappa_lofted (run-time simulate4 patch
        of step3v7_kappa2_check).
  r_a : v6 option layer, quick-check (ii) groups (+ theta_C), on the receiver-control log-odds of the same physics;
        fitted ONLY on attacker-first passes (label succ).
  r_d : logistic (1, u, pi, logit P_a) fitted ONLY on defender-first passes (label succ).

  --stage phys --kmode F1|F2   Gauss-Newton (Fisher scoring) on log-params, resumable (sims memoised on disk)
  --stage oof  --kmode F1|F2   kappa-intercept correlation, retention factors, in-fold one-step physics + parts, unchosen
  --stage summary              labels, deltas, slices, parts, unchosen tables
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import step3v7_kappa2_check as k2  # noqa: E402  (patches simulate4 per trajectory; imports the quick check)

qc, v6, v4, v3, P, dg = k2.qc, k2.v6, k2.v4, k2.v3, k2.P, k2.dg
OUT, CC, KEY, log, sig = k2.OUT, k2.CC, k2.KEY, k2.log, k2.sig
Z95 = k2.Z95
H_FD = 0.02          # [REGLA] forward-difference step in log-parameter units (numerical)
TOL_STEP = 1e-3      # [REGLA] pre-registered convergence: max |step| (log units)
TOL_NLL = 1e-3       # [REGLA] pre-registered convergence: nll change (nats)
MAX_HALVE = 5        # [REGLA] step-halving attempts
MAX_STEP = 1.0       # [REGLA] trust cap on a Gauss-Newton step (log units; numerical safeguard only)
WALL = 500.0         # [REGLA] seconds per process before checkpointing (budget)
CORR_MAX = 0.5       # [REGLA] criterion 1 confound threshold
MOTION = ["t_react", "v_max", "sigma", "lambda_att"]
NM = {"F1": "(F1) factorised, single kappa", "F2": "(F2) factorised, kappa_g/kappa_l",
      "F1plug": "(P1) (ii) layer on first-touch physics, single kappa",
      "F2plug": "(P2) (ii) layer on first-touch physics, kappa_g/kappa_l"}  # P*: diagnostic, not pre-registered
CLIPF = v4.CLIP


def pnames(km):
    return MOTION + (["kappa_def"] if km == "F1" else ["kappa_ground", "kappa_lofted"])


def bounds_log(km):
    B = P.V2_PHYS_BOUNDS.value
    return np.array([np.log(max(B["kappa_def" if n.startswith("kappa") else n][0], 1e-6)) for n in pnames(km)])


def par_of(x, km):
    d = dict(zip(pnames(km), np.exp(np.asarray(x, float))))
    if km == "F2":
        d["kappa_def"] = d["kappa_ground"]
    return {k: float(v) for k, v in d.items()}


def logit(p):
    p = np.clip(p, CLIPF, 1 - CLIPF)
    return np.log(p / (1 - p))


def stfile(km):
    return CC / f"step3v7_fc_state_{km}.json"


def rd(km):
    f = stfile(km)
    return json.loads(f.read_text()) if f.exists() else {}


def wr(km, **kw):
    s = rd(km)
    s.update(kw)
    stfile(km).write_text(json.dumps(s, indent=1))


# ------------------------------------------------------------------------------------------------ data
def labels(ex):
    nx = pd.read_parquet(CC / "step3v5_next_possession.parquet", columns=KEY + ["n1_same_team", "n1_lag", "n1_start"])
    nx["event_id"] = nx["event_id"].astype(ex["event_id"].dtype)
    m = ex[KEY].merge(nx, on=KEY, how="left")
    assert len(m) == len(ex)
    lab = (m["n1_lag"].notna() & m["n1_same_team"].notna()).to_numpy()
    y = np.where(lab, m["n1_same_team"].fillna(False).astype(float), np.nan)
    return lab, y, m["n1_start"].to_numpy()


def setup():
    S = k2.setup()
    S["lab"], S["yft"], S["n1_start"] = labels(S["ex"])
    S["succ"] = S["ex"]["succ"].to_numpy(float)
    S["att1"] = S["lab"] & (S["yft"] == 1)
    S["def1"] = S["lab"] & (S["yft"] == 0)
    S["mids"] = S["ex"]["match_id"].to_numpy()
    return S


def sim(R, ballp, play, x, km, tag="ex"):
    key = f"{tag}|{km}|" + "|".join(f"{v:.7f}" for v in x)
    fn = CC / f"step3v7_fc_sim_{hashlib.md5(key.encode()).hexdigest()[:16]}.npz"
    if fn.exists():
        z = np.load(fn)
        return z["pr"].astype(float), z["pt"].astype(float)
    t1 = time.time()
    pr, pt = v4.simulate4(par_of(x, km), R, ballp, play, mu=np.zeros(len(R["opt"])), want_team=True)
    np.savez(fn, pr=np.asarray(pr, np.float32), pt=np.asarray(pt, np.float32))
    log(f"  sim {tag} {km} {np.round(np.exp(x), 4).tolist()}: {time.time() - t1:.1f}s")
    return np.asarray(pr, float), np.asarray(pt, float)


def simS(S, x, km):
    ft = S["ft"]
    return sim(ft.R, ft.ballp, ft.play, x, km)


def pa_of(S, pt):
    return np.clip(S["ft"].agg.p(pt), CLIPF, 1 - CLIPF)


def nll_ft(p, y, m):
    return float(-(y[m] * np.log(p[m]) + (1 - y[m]) * np.log(1 - p[m])).sum())


def jac(S, x, km, pt0):
    """per-pass d logit P_a / d x (forward differences); the kappa pair of F2 shares one simulation (rows independent)."""
    z0 = logit(S["ft"].agg.p(pt0))
    J, perturbed = [], {}
    for j in range(len(MOTION)):
        xj = np.array(x, float)
        xj[j] += H_FD
        _, ptj = simS(S, xj, km)
        J.append((logit(S["ft"].agg.p(ptj)) - z0) / H_FD)
    xk = np.array(x, float)
    xk[len(MOTION):] += H_FD
    _, ptk = simS(S, xk, km)
    if km == "F1":
        J.append((logit(S["ft"].agg.p(ptk)) - z0) / H_FD)
    else:
        lof = S["lof"]
        J.append((logit(S["ft"].agg.p(np.where(lof, pt0, ptk))) - z0) / H_FD)
        J.append((logit(S["ft"].agg.p(np.where(lof, ptk, pt0))) - z0) / H_FD)
    return np.column_stack(J)


def sandwich(J, p, y, m, mids):
    W = p * (1 - p)
    Jm, r = J[m], (y - p)[m]
    I = Jm.T @ (W[m][:, None] * Jm)
    sc = Jm * r[:, None]
    um, inv = np.unique(mids[m], return_inverse=True)
    Sm = np.zeros((len(um), J.shape[1]))
    np.add.at(Sm, inv, sc)
    Ii = np.linalg.inv(I)
    return I, Ii @ (Sm.T @ Sm) @ Ii, Ii


# ------------------------------------------------------------------------------------------------ stage phys
def stage_phys(a):
    t0 = time.time()
    km = a.kmode
    S = setup()
    st = rd(km)
    lab, y = S["lab"], np.nan_to_num(S["yft"])
    lo, hi = bounds_log(km), np.log([P.V2_PHYS_BOUNDS.value["kappa_def" if n.startswith("kappa") else n][1]
                                     for n in pnames(km)])
    if "x" in st:
        x = np.array(st["x"])
    else:
        c6 = S["rC"]["par"]
        x = np.log([c6[n] for n in MOTION] + [c6["kappa_def"]] * (1 if km == "F1" else 2))  # start: C6 fit
    trace = st.get("trace", [])
    while time.time() - t0 < WALL:
        _, pt0 = simS(S, x, km)
        p0 = pa_of(S, pt0)
        f0 = nll_ft(p0, y, lab)
        J = jac(S, x, km, pt0)
        I, V, Ii = sandwich(J, p0, y, lab, S["mids"])
        step = np.linalg.solve(I, J[lab].T @ (y - p0)[lab])
        trace.append({"it": len(trace), "nll": f0, **dict(zip(pnames(km), np.exp(x))), "max_step": float(np.abs(step).max())})
        log("GN", trace[-1])
        conv = bool(np.abs(step).max() < TOL_STEP or (len(trace) > 1 and abs(trace[-2]["nll"] - f0) < TOL_NLL))
        if conv:
            np.savez(CC / f"step3v7_fc_J_{km}.npz", J=J, p=p0, x=x)
            wr(km, x=list(map(float, x)), trace=trace, converged=True, nll=f0, V=V.tolist(), Ii=Ii.tolist())
            break
        acc = False
        step = step * min(1.0, MAX_STEP / np.abs(step).max())
        for _ in range(MAX_HALVE):
            xn = np.clip(x + step, lo, hi)
            _, ptn = simS(S, xn, km)
            fn_ = nll_ft(pa_of(S, ptn), y, lab)
            if fn_ < f0:
                acc = True
                break
            step = step / 2
        x = xn if acc else x
        wr(km, x=list(map(float, x)), trace=trace, converged=False)
        if not acc:
            log("no improving step: stop at current point")
            np.savez(CC / f"step3v7_fc_J_{km}.npz", J=J, p=p0, x=x)
            wr(km, converged=True, stalled=True, nll=f0, V=V.tolist(), Ii=Ii.tolist())
            break
    st = rd(km)
    if st.get("converged"):
        x = np.array(st["x"])
        V = np.array(st["V"])
        Ii = np.array(st["Ii"])
        sd = np.sqrt(np.diag(V))
        rows = []
        for i, n in enumerate(pnames(km)):
            rows.append({"kmode": km, "param": n, "estimate": float(np.exp(x[i])), "lo": float(np.exp(x[i] - Z95 * sd[i])),
                         "hi": float(np.exp(x[i] + Z95 * sd[i])), "se_log_sandwich": float(sd[i]),
                         "se_log_model": float(np.sqrt(Ii[i, i])),
                         "dist_to_bound_log": float(min(x[i] - lo[i], hi[i] - x[i])),
                         "nll_first_touch": st["nll"], "n_labelled": int(lab.sum())})
        C = V / np.outer(sd, sd)
        for i, n in enumerate(pnames(km)):
            for j2, n2 in enumerate(pnames(km)):
                if j2 > i:
                    rows.append({"kmode": km, "param": f"corr({n},{n2})", "estimate": float(C[i, j2])})
        pd.DataFrame(rows).to_csv(OUT / f"step3v7_factor_phys_{km}.csv", index=False)
        pd.DataFrame(st["trace"]).to_csv(OUT / f"step3v7_factor_gn_{km}.csv", index=False)
        log("phys done", pd.DataFrame(rows).round(4).to_string())
    log(f"stage phys {km}: {time.time() - t0:.0f}s, converged {st.get('converged')}")


# ------------------------------------------------------------------------------------------------ parts
def ch_of(S, pr, par):
    return k2.wrap(S, v4.logit_floor(pr), par)


def fit_ra(S, ch, mask, th0):
    ft = S["ft"]
    ft.wts = mask.astype(float)
    th, fv = ft.fit_mu(ch, th0)
    ft.wts = np.ones(len(S["ex"]))
    return th, fv


def ra_of(S, ch, th, ft=None):
    ft = S["ft"] if ft is None else ft
    ell = dg.ell_of(ft, ch, th)
    return sig(ft.L.eta(ell, th[ft.k:], getattr(ch, "dynF", None))[0])


def xd_of(L, pa):
    return np.column_stack([np.ones(len(pa)), L.u, L.pi, logit(pa)])


def fit_rd(Xd, y, mask):
    import statsmodels.api as sm
    return np.asarray(sm.GLM(y[mask], Xd[mask], family=sm.families.Binomial()).fit().params, float)


def combine(pa, ra, rd_):
    return np.clip(pa * ra + (1 - pa) * rd_, CLIPF, 1 - CLIPF)


def inner_hess(S, ch, th, mask):
    ft = S["ft"]
    ft.wts = mask.astype(float)
    n = mask.sum()
    p = len(th)
    Hi = np.zeros((p, p))
    eps = 1e-4
    for q in range(p):
        e = np.zeros(p)
        e[q] = eps
        Hi[q] = (np.asarray(ft.nll(th + e, ch)[1]) - np.asarray(ft.nll(th - e, ch)[1])) * n / (2 * eps)
    ft.wts = np.ones(len(S["ex"]))
    Hi = (Hi + Hi.T) / 2
    bnd = v6.factor_bounds6(ft.mu_names)
    if ft.spec.get("channel") == "logit0":
        bnd[0] = (0.0, 0.0)
    free = [q for q in range(p) if (bnd[q][1] is None or bnd[q][0] is None or bnd[q][1] > bnd[q][0])
            and not any(b_ is not None and abs(th[q] - b_) < 1e-6 for b_ in bnd[q])]
    Cf = np.linalg.inv(Hi[np.ix_(free, free)])
    se = np.full(p, np.nan)
    se[free] = np.sqrt(np.maximum(np.diag(Cf), 0))
    return se, free, Cf


# ------------------------------------------------------------------------------------------------ stage oof
def stage_oof(a):
    t0 = time.time()
    km = a.kmode
    plug = bool(a.plug)
    tagv = km + ("plug" if plug else "")
    S = setup()
    st = rd(km)
    assert st.get("converged"), "run --stage phys first"
    x = np.array(st["x"])
    V = np.array(st["V"])
    zJ = np.load(CC / f"step3v7_fc_J_{km}.npz")
    J, p_star = zJ["J"], zJ["p"]
    ft, ex = S["ft"], S["ex"]
    lab, yft, succ, att1, def1 = S["lab"], np.nan_to_num(S["yft"]), S["succ"], S["att1"], S["def1"]
    if plug:  # diagnostic: the (ii) layer fitted on the success label of ALL passes, physics plugged in from first touch
        att1 = np.ones(len(ex), bool)
    par = par_of(x, km)
    pr0, pt0 = simS(S, x, km)
    pa0 = pa_of(S, pt0)
    ch0 = ch_of(S, pr0, par)
    th_star, _ = fit_ra(S, ch0, att1, S["th0"])
    j_c = ft.mu_names.index("layer_icpt")
    c_star = float(th_star[j_c])
    # retention factors (full data) with inner-Hessian SEs (conditional on the physics)
    se, free, Cf = inner_hess(S, ch0, th_star, att1)
    var_c_cond = float(Cf[free.index(j_c), free.index(j_c)])
    Xd0 = xd_of(ft.L, pa0)
    bd = fit_rd(Xd0, succ, def1)
    # dc*/dx for every physics coordinate (sims memoised by the phys stage at x*)
    s = []
    for j in range(len(MOTION)):
        xj = np.array(x)
        xj[j] += H_FD
        prj, _ = simS(S, xj, km)
        thj, _ = fit_ra(S, ch_of(S, prj, par_of(xj, km)), att1, th_star)
        s.append((thj[j_c] - c_star) / H_FD)
    xk = np.array(x)
    xk[len(MOTION):] += H_FD
    prk, _ = simS(S, xk, km)
    combos = [prk] if km == "F1" else [np.where(S["lof"], pr0, prk), np.where(S["lof"], prk, pr0)]
    for prc in combos:
        thj, _ = fit_ra(S, ch_of(S, prc, par_of(xk, km)), att1, th_star)
        s.append((thj[j_c] - c_star) / H_FD)
    s = np.array(s)
    var_c = var_c_cond + s @ V @ s
    cov = V @ s
    corr = cov / np.sqrt(np.diag(V) * var_c)
    names = pnames(km)
    crow = [{"kmode": km, "param": n, "dc_dlogx": float(s[i]), "corr_with_icpt": float(corr[i])} for i, n in enumerate(names)]
    crow.append({"kmode": km, "param": "layer_icpt", "estimate": c_star, "sd_cond": float(np.sqrt(var_c_cond)),
                 "sd_total": float(np.sqrt(var_c)), "lo": c_star - Z95 * np.sqrt(var_c), "hi": c_star + Z95 * np.sqrt(var_c)})
    pd.DataFrame(crow).to_csv(OUT / f"step3v7_factor_icpt_corr_{tagv}.csv", index=False)
    rt = pd.DataFrame({"kmode": km, "param": ft.mu_names, "estimate": th_star, "se_cond": se})
    rt = pd.concat([rt, pd.DataFrame({"kmode": km, "param": [f"r_d:{n}" for n in ["icpt", "u", "pi", "logit_Pa"]],
                                      "estimate": bd})], ignore_index=True)
    rt.to_csv(OUT / f"step3v7_factor_retention_{tagv}.csv", index=False)
    log("icpt corr", crow, f"{time.time() - t0:.0f}s")
    # ---------------- folds
    W = p_star * (1 - p_star)
    li, pp, pa_o, ra_o = (np.full(len(ex), np.nan) for _ in range(4))
    frows, parts0 = [], None
    for f in S["folds"]:
        te = (ex["fold"] == f).to_numpy()
        m = lab & ~te
        I = J[m].T @ (W[m][:, None] * J[m])
        xf = x + np.linalg.solve(I, J[m].T @ (yft - p_star)[m])
        prf, ptf = simS(S, xf, km)
        paf = pa_of(S, ptf)
        chf = ch_of(S, prf, par_of(xf, km))
        thf, _ = fit_ra(S, chf, att1 & ~te, th_star)
        raf = ra_of(S, chf, thf)
        bdf = fit_rd(xd_of(ft.L, paf), succ, def1 & ~te)
        rdf = sig(xd_of(ft.L, paf) @ bdf)
        p = np.clip(raf, CLIPF, 1 - CLIPF) if plug else combine(paf, raf, rdf)
        li[te] = -(succ * np.log(p) + (1 - succ) * np.log(1 - p))[te]  # per-pass log-loss (qc convention)
        pp[te], pa_o[te], ra_o[te] = p[te], paf[te], raf[te]
        frows.append({"kmode": km, "fold": f, **{n: float(v) for n, v in zip(names, np.exp(xf))},
                      "layer_icpt": float(thf[j_c]), "oof_ll_fold": float(np.mean(li[te]))})
        log("fold", frows[-1])
        if f == S["folds"][0]:
            parts0 = (xf, thf, bdf)
        del chf, prf, ptf
        gc.collect()
    pd.DataFrame(frows).to_csv(OUT / f"step3v7_factor_folds_{tagv}.csv", index=False)
    out = ex[KEY + ["player_id"]].copy()
    out = out.loc[:, ~out.columns.duplicated()]
    nm = NM[tagv]
    out[f"li|{nm}"], out[f"p|{nm}"], out[f"pa|{nm}"], out[f"ra|{nm}"] = li, pp, pa_o, ra_o
    out["yft"], out["lab"] = S["yft"], lab
    out.to_parquet(CC / f"step3v7_fc_oof_{tagv}.parquet", index=False)
    log(f"OOF log-loss {np.nanmean(li):.5f} ({time.time() - t0:.0f}s)")
    if plug:
        out = out.drop(columns=["yft", "lab"])
    # ---------------- unchosen options (first 2 fold-0 matches, fold-0 parts)
    o, ctx, rC = S["o"], S["ctx"], S["rC"]
    del S["ft"], ch0
    gc.collect()
    xf, thf, bdf = parts0
    m0 = np.sort(ex.loc[ex["fold"] == 0, "match_id"].unique())[:2]
    osub = o[o["match_id"].isin(m0)].reset_index(drop=True).copy()
    if "succ" not in osub:
        osub["succ"] = 0
    osub["succ"] = osub["succ"].fillna(0)
    dest = v4.dest_of_fit(rC, ctx)
    pi = v3.traj_prior_apply(rC["pim"], osub)
    ftO = v6.Fitter6(osub, dest(osub), ctx["PA"], ctx["ballp"], ctx["play"], rC["spec"], ctx["scal"], pi, tag="fc opts")
    ftO.PA_ = ctx["PA"]
    D0 = (ftO.L.Dx, ftO.L.Dy)
    ftO.spec = qc.vspec(rC, k2.GROUPS)
    ftO.L = v6.OptLayer(osub, ftO.spec, ctx["PA"], pi, D0[0], D0[1])
    prO, ptO = sim(ftO.R, ftO.ballp, ftO.play, xf, km, tag="opts0")
    paO = np.clip(ftO.agg.p(ptO), CLIPF, 1 - CLIPF)
    chO = v4.logit_floor(prO)
    if ftO.L.dyn:
        chO = chO.view(v6._Ch)
        chO.dynF = ftO.L.dyn_F(par_of(xf, km))
    raO = ra_of(None, chO, thf, ft=ftO)
    rdO = sig(xd_of(ftO.L, paO) @ bdf)
    U = osub[KEY + ["player_id"]].copy()
    U[nm] = raO if plug else combine(paO, raO, rdO)
    if not plug:
        U[f"pa|{nm}"] = paO
    U.to_parquet(CC / f"step3v7_fc_unch_{tagv}.parquet", index=False)
    log(f"stage oof {km} done: {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------ stage summary
def stage_summary(a):
    from scipy.stats import spearmanr
    D = pd.read_parquet(CC / "step3v7_qc_c6.parquet")
    U = pd.read_parquet(CC / "step3v7_qc_unch_c6.parquet")
    kms = [k for k in ("F1", "F2", "F1plug", "F2plug") if (CC / f"step3v7_fc_oof_{k}.parquet").exists()]
    for i, k in enumerate(kms):
        Dk = pd.read_parquet(CC / f"step3v7_fc_oof_{k}.parquet")
        if i:
            Dk = Dk.drop(columns=[c for c in ["yft", "lab"] if c in Dk])
        D = D.merge(Dk, on=KEY + ["player_id"], how="left")
        U = U.merge(pd.read_parquet(CC / f"step3v7_fc_unch_{k}.parquet"), on=KEY + ["player_id"], how="left")
    dgx = pd.read_parquet(CC / "step3v6_pass_diag.parquet", columns=KEY + ["player_id", "traj_obs", "is_header"])
    dgx["event_id"] = dgx["event_id"].astype(D["event_id"].dtype)
    D = D.merge(dgx, on=KEY + ["player_id"], how="left")
    nx = pd.read_parquet(CC / "step3v5_next_possession.parquet", columns=KEY + ["n1_start", "n1_lag"])
    nx["event_id"] = nx["event_id"].astype(D["event_id"].dtype)
    D = D.merge(nx, on=KEY, how="left")
    # labels / coverage
    lab = D["lab"].astype(bool)
    ft_ = D["yft"]
    restart = D["n1_start"].fillna("").str.contains("throw_in|goal_kick|corner|free_kick|unknown")
    rows = [{"cell": "all passes", "n": len(D)}, {"cell": "first-touch label present", "n": int(lab.sum())},
            {"cell": "unlabelled (no next possession)", "n": int((~lab).sum())},
            {"cell": "labelled, first touch is a set-piece restart / unknown start", "n": int((lab & restart).sum())}]
    for tr in ["ground", "lofted"]:
        for a_ in [1.0, 0.0]:
            for s_ in [1.0, 0.0]:
                q = lab & (D["traj_obs"] == tr) & (ft_ == a_) & (D["succ"] == s_)
                rows.append({"cell": f"{tr}: att_first={int(a_)} succ={int(s_)}", "n": int(q.sum()),
                             "of_which_restart": int((q & restart).sum()),
                             "median_lag_s": float(D.loc[q, "n1_lag"].median() / 10)})
    pd.DataFrame(rows).to_csv(OUT / "step3v7_factor_labels.csv", index=False)
    var = ["(i) C6", "(ii) C6-kern+icpt"] + [NM[k] for k in kms]
    mids, y = D["match_id"].to_numpy(), D["succ"].to_numpy(float)
    T = []
    for v in [NM[k] for k in kms]:
        for ref in ["(ii) C6-kern+icpt", "(i) C6"] + ([NM["F1"]] if v == NM.get("F2") and "F1" in kms else []):
            m, lo, hi, n = dg.boot(D[f"li|{v}"].to_numpy() - D[f"li|{ref}"].to_numpy(), mids)
            T.append({"variant": v, "vs": ref, "oof_logloss": float(-D[f"li|{v}"].mean()) if False else float(D[f"li|{v}"].mean()),
                      "ref_oof_ll": float(D[f"li|{ref}"].mean()), "dLL": m, "lo": lo, "hi": hi,
                      "not_worse": lo <= 0, "better_ci_excl_0": hi < 0})
    T = pd.DataFrame(T)
    T.to_csv(OUT / "step3v7_factor_delta.csv", index=False)
    sl = {"all": np.ones(len(D), bool), "0-10 m": (D["dist"] < 10).to_numpy(),
          "20-30 m": ((D["dist"] >= 20) & (D["dist"] < 30)).to_numpy(), "lofted": (D["traj_obs"] == "lofted").to_numpy(),
          "header": D["is_header"].fillna(False).astype(bool).to_numpy()}
    M = pd.DataFrame([{"slice": s_, "variant": v, **v6._mets(D[f"p|{v}"].to_numpy(float)[msk], y[msk])}
                      for s_, msk in sl.items() for v in var])
    M.to_csv(OUT / "step3v7_factor_metrics.csv", index=False)
    PR = []
    for k in [k for k in kms if "plug" not in k]:
        nm = NM[k]
        for s_, msk in sl.items():
            m1 = msk & lab.to_numpy()
            m2 = msk & lab.to_numpy() & (ft_ == 1).to_numpy()
            PR.append({"variant": nm, "part": "first touch P_a", "slice": s_, "n": int(m1.sum()),
                       **v6._mets(D[f"pa|{nm}"].to_numpy(float)[m1], ft_.to_numpy(float)[m1])})
            PR.append({"variant": nm, "part": "retention r_a (att first)", "slice": s_, "n": int(m2.sum()),
                       **v6._mets(D[f"ra|{nm}"].to_numpy(float)[m2], y[m2])})
    PR = pd.DataFrame(PR)
    PR.to_csv(OUT / "step3v7_factor_parts.csv", index=False)
    cols = ["match_id", "event_id", "player_id", "is_receiver", "sc_xpass_completion", "p_full"]
    o5 = pd.read_parquet(CC / "step3v5_option_psuccess.parquet", columns=cols).rename(columns={"p_full": "v5 full"})
    o5["event_id"] = o5["event_id"].astype(U["event_id"].dtype)
    U = U.merge(o5, on=KEY + ["player_id"], how="left")
    un = U[~U["is_receiver"].fillna(False).astype(bool)]
    urows = []
    for v in var + ["v5 full"]:
        q = un[un["sc_xpass_completion"].notna() & un[v].notna()]
        r = {"variant": v, "n_unchosen_sc": len(q), "sc_spearman": spearmanr(q[v], q["sc_xpass_completion"])[0],
             "sc_mae": float((q[v] - q["sc_xpass_completion"]).abs().mean())}
        for ref in ["(i) C6", "(ii) C6-kern+icpt", "v5 full"]:
            g = U[U[v].notna() & U[ref].notna()].groupby(KEY)
            chg = [q_[ref].to_numpy().argmax() != q_[v].to_numpy().argmax() for _, q_ in g if len(q_) >= 3]
            r[f"top_change_vs_{ref}"] = float(np.mean(chg)) if chg else np.nan
            r["n_passes"] = len(chg)
        urows.append(r)
    UT = pd.DataFrame(urows)
    UT.to_csv(OUT / "step3v7_factor_unchosen.csv", index=False)
    pd.set_option("display.width", 250)
    log("\nLABELS\n" + pd.DataFrame(rows).to_string() + "\nDELTA\n" + T.round(5).to_string() + "\nMETRICS\n"
        + M.pivot_table(index="variant", columns="slice", values=["auc", "ece", "slope"]).round(3).to_string()
        + "\nPARTS\n" + PR.pivot_table(index=["variant", "part"], columns="slice", values=["auc", "ece", "slope"]).round(3).to_string()
        + "\nUNCHOSEN\n" + UT.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["phys", "oof", "summary"], required=True)
    ap.add_argument("--kmode", choices=["F1", "F2"], default="F2")
    ap.add_argument("--plug", action="store_true")
    a = ap.parse_args()
    {"phys": stage_phys, "oof": stage_oof, "summary": stage_summary}[a.stage](a)
