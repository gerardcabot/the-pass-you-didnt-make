"""Step 3 v8 pre-test: interception along the ball path (criteria: outputs/step3v8_pretest.md, written before this ran).

Frozen physics = each v7 C7 fold fit (outputs/cache/step3v7_fits.pkl, slimmed to step3v8_v7slim.pkl). The path term
(model form, REGLA): during flight (t < T) every defender hazard of v4.simulate4 is multiplied by rho_path (LEARNED);
rho_path = 1 is C7 exactly, 0 is destination-only. Inner block (theta_C + option layer) re-fitted in-fold.
  --stage slim             C records of step3v7_fits.pkl -> outputs/cache/step3v8_v7slim.pkl
  --stage fold --fold F    rho grid at fold F physics: in-fold training nll, OOF per pass, raw physics logit of all
                           passes, lane-regime / in-flight shares, options of held-out matches and review cases
  --stage checks           exactness (rho=1 == v4.simulate4), synthetic hazard identity, dt/2, finite-difference
                           smoothness in log rho, 1-match timing of one likelihood evaluation (C8 vs C7)
  --stage summary          P0, p1-p5, calibration-under-censoring variants -> step3v8_path_*.csv + md section 1
"""
import argparse
import gc
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "src"))
import step3v7_quickcheck as qc  # noqa: E402  (v7 patches: layer_icpt, factor bounds)
from analytics_cup import params as P  # noqa: E402

v7, v6, v4, v3, dg = qc.v7, qc.v6, qc.v4, qc.v3, qc.dg
OUT, CC, KEY, log, sig = qc.OUT, qc.CC, qc.KEY, qc.log, qc.sig
SLIM8 = CC / "step3v8_v7slim.pkl"
LOG8 = OUT / "step3v8_pretest_run.log"
for _m in (v7.v2, v3, v4):
    _m.LOG = LOG8  # never append to the v7 run log
PFX = OUT / "step3v8_path_"
F32, EPS = np.float32, v4.EPS
SIM4_ORIG = v4.simulate4
EXTRA = {"on": False}            # simulate8 diagnostics switch (module state)
RHO_GRID = list(P.V8_RHO_GRID.value)
REACH_A = P.V8_REACH_LEVEL.value


# ============================================================================================ simulate8
def simulate8(par, R, ballp, play, mu=None, chunk=P.V2_CHUNK.value, tail_sigmas=P.V2_TAIL_SIGMAS.value, dt=v4.DT,
              want_team=True):
    """v4.simulate4 + the v8 path term: defender hazards x rho_path while the ball is in flight (t < T).
    rho_path absent or == 1 -> the v4 arithmetic exactly (same operations, same order). With EXTRA['on'] (prediction
    mode only) it also returns per row: P(defender controls in flight), P(defender controls, any time), and the
    lane-reach indicator max_{t<T} max_def a_j(t) w(z(t)) >= V8_REACH_LEVEL."""
    rho = float(par.get("rho_path", 1.0))
    path = rho != 1.0
    rho32 = F32(rho)
    f32 = np.float32
    n = len(R["opt"])
    tr, vmax, sig_ = f32(par["t_react"]), f32(par["v_max"]), par["sigma"]
    beta = f32(np.pi / (np.sqrt(3.0) * sig_))
    la, kd = par["lambda_att"], par["kappa_def"]
    k = ballp["k_decel"]
    c_apex = f32(ballp["apex_c"])
    team = play["mode"] == "team"
    if team:
        (zf, wf), (zh, wh) = play["feet"], play["head"]
        ha, hd = f32(par["h_att"]), f32(par["h_def"])
    else:
        zq, wq = play["all"]
    dtf = f32(dt)
    out = [] if mu is None else (np.zeros(n), np.zeros(n))
    ext = EXTRA["on"] and mu is not None
    if ext:
        EXTRA.update(pdf_flight=np.zeros(n), pdf_all=np.zeros(n), reach=np.zeros(n))
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        px, py = R["g_x"][sl], R["g_y"][sl]
        qx = px + R["g_vx"][sl] * tr
        qy = py + R["g_vy"][sl] * tr
        att = R["g_att"][sl]
        lam = (np.where(att, la, la * kd) * R["g_ok"][sl]).astype(f32)
        m = len(px)
        T = R["T"][sl]
        lofted = R["traj"][sl] == 1
        Dx, Dy = R["tx"][sl], R["ty"][sl]
        b0x, b0y = R["bx"][sl], R["by"][sl]
        dx, dy = Dx - b0x, Dy - b0y
        tauD = tr + np.hypot(Dx - qx[:, 0], Dy - qy[:, 0]) / vmax
        t_end = float(np.max(np.maximum(T, tauD + tail_sigmas * sig_)))
        n_steps = int(np.ceil(t_end / dt))
        if k > 1e-6:
            den = (1 - np.exp(-k * T)).astype(f32)
        S = np.ones(m, f32)
        A = np.zeros(m, f32)
        if mu is None:
            G = np.zeros((m, n_steps), f32)
            AA = np.zeros((m, n_steps), f32)
        else:
            mus = mu[sl].astype(f32)
            pr, pt = np.zeros(m, f32), np.zeros(m, f32)
        if ext:
            pf, pa_, rc = np.zeros(m), np.zeros(m), np.zeros(m)
            notatt = ~att
        Tm = np.maximum(T, f32(EPS))
        any_lofted = bool(lofted.any())
        ones = np.ones(m, f32)
        for st in range(n_steps):
            t = f32((st + 0.5) * dt)
            if k > 1e-6:
                fg = np.where(t < T, (1 - f32(np.exp(-k * t))) / np.maximum(den, f32(EPS)), f32(1))
            else:
                fg = np.minimum(t / Tm, f32(1))
            frac = np.where(lofted, np.minimum(t / Tm, f32(1)), fg)
            cx, cy = b0x + frac * dx, b0y + frac * dy
            if any_lofted:
                z = np.where(lofted & (t < T), f32(4) * c_apex * t * np.maximum(T - t, f32(0)), f32(0))
                if team:
                    sf = np.interp(z, zf, wf).astype(f32)
                    sh = np.interp(z, zh, wh).astype(f32)
                    w = (1 - ha) * sf + ha * sh
                    wm = np.where(att, w[:, None], ((1 - hd) * sf + hd * sh)[:, None])
                else:
                    w = np.interp(z, zq, wq).astype(f32)
                    wm = w[:, None]
            else:
                w = ones
                wm = w[:, None]
            dist = np.hypot(cx[:, None] - qx, cy[:, None] - qy)
            tau = tr + dist / vmax
            with np.errstate(over="ignore"):
                a = f32(1) / (f32(1) + np.exp(beta * (tau - t)))
            hz = lam * a * wm
            if path:  # v8 path term: in-flight defender hazards scaled by rho_path
                hz = np.where((t < T)[:, None] & ~att, hz * rho32, hz)
            H = hz.sum(1)
            hr = hz[:, 0]
            ar = a[:, 0] * w
            e = np.exp(-H * (dtf / 2))
            if mu is None:
                G[:, st] = S * hr * dtf * e
                AA[:, st] = A + ar * (dtf / 2)
            else:
                mm = np.exp(-mus * (A + ar * (dtf / 2)))
                pr += S * mm * hr * dtf * e
                if want_team:
                    pt += S * mm * (hz * att).sum(1) * dtf * e
                if ext:
                    inc = (S * mm * (hz * notatt).sum(1) * dtf * e).astype(float)
                    fl = t < T
                    pf += np.where(fl, inc, 0.0)
                    pa_ += inc
                    rc = np.maximum(rc, np.where(fl, (a * wm * notatt * R["g_ok"][sl]).max(1), 0.0))
            S = S * np.exp(-H * dtf)
            A = A + ar * dtf
        if mu is None:
            out.append(dict(sl=sl, G=G, A=AA, S=S, A_end=A, h_end=hr, H_end=H, a_end=ar))
        else:
            mm = S * np.exp(-mus * A)
            den2 = np.maximum(H + mus * ar, f32(EPS))
            out[0][sl] = pr + mm * hr / den2
            if want_team:
                out[1][sl] = pt + mm * (hz * att).sum(1) / den2
            if ext:
                EXTRA["pdf_flight"][sl] = pf
                EXTRA["pdf_all"][sl] = pa_ + (mm * (hz * notatt).sum(1) / den2).astype(float)
                EXTRA["reach"][sl] = (rc >= REACH_A).astype(float)
    return out


v4.simulate4 = simulate8  # Fitter4.chunks / contest code resolve v4.simulate4 at call time
v4.BOUNDS["rho_path"] = tuple(P.V8_RHO_BOUNDS.value)


# ============================================================================================ helpers
def stage_slim(_a):
    with open(CC / "step3v7_fits.pkl", "rb") as fh:
        f = pickle.load(fh)
    keep = {}
    for k_, r in f.items():
        if isinstance(k_, tuple) and len(k_) == 3 and k_[0] == "C" and isinstance(r, dict) and "par" in r:
            keep[k_] = {x: r.get(x) for x in ["model", "label", "fold", "spec", "par", "theta", "pim", "cols", "q", "dn",
                                               "platt", "n_train", "nll", "mu_names"]}
            log("slim", k_, {a: round(float(b), 4) for a, b in r["par"].items()}, r["spec"]["v6"].get("name"))
    del f
    gc.collect()
    with open(SLIM8, "wb") as fh:
        pickle.dump(keep, fh)
    log("slim ->", SLIM8, len(keep))


def load_slim8():
    with open(SLIM8, "rb") as fh:
        return pickle.load(fh)


def setup():
    t0 = time.time()
    o, ex, ctx, folds = dg.setup_all()
    v6.V6F = v7.add_icpt_column(v6.V6F)
    ctx["v6F"] = v6.V6F
    log(f"v8 pretest setup {time.time() - t0:.0f}s; passes {len(ex)}; folds {folds}")
    return o, ex, ctx, folds


def raw_ell(ft, ch):
    """logit of the pure-physics option probability (q / pi aggregation of the node P, no factor, no layer)."""
    pa = ft.agg.p(np.asarray(ch, float))
    pa = np.clip(pa, v6.FLOOR, 1 - v6.FLOOR)
    return np.log(pa / (1 - pa))


def layer_p(ft, ch, th):
    ell = dg.ell_of(ft, ch, th)
    return sig(ft.L.eta(ell, th[ft.k:], getattr(ch, "dynF", None))[0])


def rtag(r):
    return f"r{r:g}"


def case_keys():
    d = pd.read_csv(OUT / "step5_v3_case_dissection.csv")
    d = d[d["case"].astype(str).isin(["3", "5", "8", "9", "13", "15", "10"])]
    return d[["case", "match_id", "event_id", "player_id", "is_chosen", "questioned", "p", "p_raw"]].copy()


def option_frame(o, mids, ckeys):
    m = o["match_id"].isin(mids)
    ck = set(map(tuple, ckeys[KEY].astype(str).to_numpy()))
    oc = o[KEY].astype(str).apply(tuple, axis=1).isin(ck)
    osub = o[m | oc].reset_index(drop=True).copy()
    osub["succ"] = osub["succ"].fillna(0) if "succ" in osub else 0
    osub["is_case"] = oc[m | oc].to_numpy()
    return osub


# ============================================================================================ fold stage
def stage_fold(a):
    fits = load_slim8()
    o, ex, ctx, folds = setup()
    f = a.fold
    r = fits[("C", "cv5", f)]
    assert r["spec"]["v6"]["name"] == "C7", r["spec"]["v6"]
    par0 = dict(r["par"])
    ft, pi = dg.make_fitter(r, ex, ctx, f"v8 fold {f}")
    ft.PA_ = ctx["PA"]
    te = (ex["fold"] == f).to_numpy()
    th_rec = np.asarray(r["theta"], float)
    assert len(th_rec) == len(ft.mu_names), (len(th_rec), ft.mu_names)
    res = ex[KEY + ["player_id", "fold", "succ", "match_id", "dist"]].copy()
    res = res.loc[:, ~res.columns.duplicated()]
    state = {"fold": f, "par": par0, "train_nll": {}, "theta": {}}
    EXTRA["on"] = True

    def run(rho):
        t1 = time.time()
        par = dict(par0, rho_path=rho)
        ch = ft.chunks(par)
        ext = {k_: EXTRA[k_].copy() for k_ in ("pdf_flight", "pdf_all", "reach")}
        ft.wts = (~te).astype(float)
        th, fv = ft.fit_mu(ch, th_rec)
        ft.wts = np.ones(len(ex))
        li = ft.nll(th, ch, per_pass=True)[0]
        tg = rtag(rho)
        res[f"li_{tg}"], res[f"p_{tg}"], res[f"ell_{tg}"] = li, layer_p(ft, ch, th), raw_ell(ft, ch)
        for k_ in ext:
            res[f"{k_}_{tg}"] = ft.agg.p(ext[k_])
        state["train_nll"][tg], state["theta"][tg] = float(fv), th.tolist()
        log(f"fold {f} rho {rho:g}: train nll {fv:.6f}; OOF {-li[te].mean():.5f}; {time.time() - t1:.0f}s")
        del ch
        gc.collect()
        return fv

    fvals = {rho: run(rho) for rho in RHO_GRID}
    pos = [x for x in RHO_GRID if x > 0]
    lr, fv = np.log(pos), np.array([fvals[x] for x in pos])
    i = int(np.argmin(fv))
    rho_hat, edge = pos[i], i in (0, len(pos) - 1)
    if not edge:
        c2, c1, _ = np.polyfit(lr[i - 1:i + 2], fv[i - 1:i + 2], 2)
        if c2 > 0:
            rho_hat = float(np.exp(np.clip(-c1 / (2 * c2), lr[i - 1], lr[i + 1])))
    if fvals.get(0.0, np.inf) < fvals[pos[i]]:
        rho_hat = 0.0
    state.update(rho_hat=rho_hat, rho_hat_at_grid_edge=bool(edge))
    if rho_hat not in fvals:
        fvals[rho_hat] = run(rho_hat)
    res["rho_hat"] = rho_hat
    log(f"fold {f}: rho_hat {rho_hat:.4f} (edge {edge}); profile", {rtag(k_): round(v, 6) for k_, v in fvals.items()})
    res.to_parquet(CC / f"step3v8_path_fold{f}.parquet", index=False)
    # ---- options: held-out first 2 matches of this fold + review-case passes in this fold
    ck = case_keys()
    fm = np.sort(ex.loc[te, "match_id"].unique())
    mids = list(fm[:2])
    ck = ck[ck["match_id"].isin(fm)]
    del ft
    gc.collect()
    rows = []
    for mid in sorted(set(mids) | set(ck["match_id"])):
        osub = option_frame(o[o["match_id"] == mid], mids, ck)
        if not len(osub):
            continue
        dest = v4.dest_of_fit(r, ctx)
        pio = v3.traj_prior_apply(r["pim"], osub)
        ftO = v6.Fitter6(osub, dest(osub), ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"], pio, tag="opts")
        ftO.PA_ = ctx["PA"]
        tab = osub[KEY + ["player_id", "is_case"]].copy()
        tab["in_unchosen_sample"] = osub["match_id"].isin(mids).to_numpy()
        tab["fold"] = f
        for rho in sorted({0.0, 1.0, rho_hat}):
            tg = rtag(rho)
            ch = ftO.chunks(dict(par0, rho_path=rho))
            th = np.asarray(state["theta"][tg])
            tab[f"p_{tg}"], tab[f"ell_{tg}"] = layer_p(ftO, ch, th), raw_ell(ftO, ch)
            tab[f"pdf_flight_{tg}"] = ftO.agg.p(EXTRA["pdf_flight"])
            tab[f"reach_{tg}"] = ftO.agg.p(EXTRA["reach"])
        tab = tab.rename(columns={f"p_{rtag(rho_hat)}": "p_hat", f"ell_{rtag(rho_hat)}": "ell_hat"}) \
            if rho_hat not in (0.0, 1.0) else tab.assign(p_hat=tab[f"p_{rtag(rho_hat)}"], ell_hat=tab[f"ell_{rtag(rho_hat)}"])
        rows.append(tab)
        log(f"fold {f} options match {mid}: {len(osub)}")
        del ftO, ch
        gc.collect()
    pd.concat(rows, ignore_index=True).to_parquet(CC / f"step3v8_path_opts{f}.parquet", index=False)
    with open(CC / f"step3v8_path_state{f}.json", "w") as fh:
        json.dump(state, fh)
    log(f"stage fold {f} done")


# ============================================================================================ checks
def stage_checks(a):
    rows = []
    # synthetic: receiver far, one defender on the lane; in-flight P(def) vs a fine-step reference
    par = dict(t_react=0.33, v_max=3.2, sigma=0.32, lambda_att=0.78, kappa_def=9.7)
    ballp = {"k_decel": 0.0, "apex_c": 1.0}
    play = {"mode": "single", "all": (np.array([0.0, 10.0]), np.array([1.0, 1.0]))}
    Rs = {"opt": np.array([0]), "T": np.array([1.0], F32), "traj": np.array([0]), "tx": np.array([20.0], F32),
          "ty": np.array([0.0], F32), "bx": np.array([0.0], F32), "by": np.array([0.0], F32)}
    pl = {"x": [20.0, 10.0], "y": [8.0, 0.5], "att": [True, False]}
    for c_, v_ in [("x", pl["x"]), ("y", pl["y"])]:
        Rs["g_" + c_] = np.array([v_], F32)
    Rs["g_vx"], Rs["g_vy"] = np.zeros((1, 2), F32), np.zeros((1, 2), F32)
    Rs["g_att"], Rs["g_ok"] = np.array([pl["att"]]), np.ones((1, 2), bool)
    EXTRA["on"] = True
    for rho in [1.0, 2.0, 0.0]:
        pp = dict(par, rho_path=rho)
        p1 = simulate8(pp, Rs, ballp, play, mu=np.zeros(1), want_team=False)[0][0]
        f1 = EXTRA["pdf_flight"][0]
        p2 = simulate8(pp, Rs, ballp, play, mu=np.zeros(1), want_team=False, dt=0.001)[0][0]
        f2 = EXTRA["pdf_flight"][0]
        rows.append({"check": f"synthetic rho={rho:g}", "P_rec_dt": p1, "P_rec_fine": p2, "Pdef_flight_dt": f1,
                     "Pdef_flight_fine": f2, "abs_err_flight": abs(f1 - f2)})
    p_or = SIM4_ORIG(par, Rs, ballp, play, mu=np.zeros(1), want_team=False)[0][0]
    p_v8 = simulate8(dict(par, rho_path=1.0), Rs, ballp, play, mu=np.zeros(1), want_team=False)[0][0]
    rows.append({"check": "synthetic rho=1 vs v4.simulate4", "abs_err": abs(p_or - p_v8)})
    # 1 match: exactness, dt/2, finite differences in log rho, timing
    fits = load_slim8()
    o, ex, ctx, folds = setup()
    r = fits[("C", "full", "all")]
    mid = np.sort(ex["match_id"].unique())[0]
    e1 = ex[ex["match_id"] == mid].reset_index(drop=True).copy()
    ft, _ = dg.make_fitter(r, e1, ctx, "v8 check")
    ft.PA_ = ctx["PA"]
    par0, th0 = dict(r["par"]), np.asarray(r["theta"], float)
    EXTRA["on"] = False
    a_ = np.asarray(SIM4_ORIG(par0, ft.R, ctx["ballp"], ft.play, mu=np.zeros(len(ft.R["opt"])), want_team=False)[0])
    b_ = np.asarray(simulate8(dict(par0, rho_path=1.0), ft.R, ctx["ballp"], ft.play, mu=np.zeros(len(ft.R["opt"])),
                              want_team=False)[0])
    rows.append({"check": f"match {mid}: rho=1 vs v4.simulate4, max |dP_row|", "abs_err": float(np.abs(a_ - b_).max()),
                 "n_rows": len(a_)})
    for rho in [1.0, 2.0]:
        c1 = np.asarray(simulate8(dict(par0, rho_path=rho), ft.R, ctx["ballp"], ft.play, mu=np.zeros(len(a_)),
                                  want_team=False)[0])
        c2 = np.asarray(simulate8(dict(par0, rho_path=rho), ft.R, ctx["ballp"], ft.play, mu=np.zeros(len(a_)),
                                  want_team=False, dt=v4.DT / 2)[0])
        rows.append({"check": f"match {mid}: rho={rho:g} dt vs dt/2, max |dP_row|", "abs_err": float(np.abs(c1 - c2).max()),
                     "mean_abs": float(np.abs(c1 - c2).mean())})

    def obj(lr):
        ch = ft.chunks(dict(par0, rho_path=float(np.exp(lr))))
        return ft.fit_mu(ch, th0)[1]
    for lr in [np.log(2.0)]:
        g = {h: (obj(lr + h) - obj(lr - h)) / (2 * h) for h in [0.1, 0.05, 0.025]}
        rows.append({"check": "d nll / d log rho at rho=2 (central FD, h=0.1/0.05/0.025)", **{f"fd_h{h}": v for h, v in g.items()},
                     "rel_diff_h0.05_h0.025": abs(g[0.05] - g[0.025]) / max(abs(g[0.025]), 1e-12)})
    for tag, fn, pp in [("C7 (v4.simulate4)", SIM4_ORIG, par0), ("C8 (simulate8, rho=2)", simulate8, dict(par0, rho_path=2.0))]:
        v4.simulate4 = fn
        t1 = time.time()
        for _ in range(3):
            ch = ft.chunks(pp)
            ft.fit_mu(ch, th0)
        rows.append({"check": f"timing 1 match: {tag}, one likelihood eval (sim + inner fit)", "secs": (time.time() - t1) / 3,
                     "n_passes": len(e1), "n_rows": len(a_)})
    v4.simulate4 = simulate8
    T = pd.DataFrame(rows)
    T.to_csv(PFX.with_name("step3v8_path_checks.csv"), index=False)
    log("\n" + T.to_string())


# ============================================================================================ summary
def ece_slope(p, y, nb=10):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    q = np.quantile(p, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, nb - 1)
    ece = sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any())
    from scipy.optimize import minimize
    lg = np.log(p / (1 - p))
    f = lambda c: -np.sum(y * (c[0] + c[1] * lg) - np.log1p(np.exp(c[0] + c[1] * lg)))  # noqa: E731
    s = minimize(f, [0.0, 1.0], method="BFGS").x[1]
    return float(ece), float(s)


def calib_fit(kind, ell, y):
    from scipy.optimize import minimize
    from sklearn.isotonic import IsotonicRegression
    if kind == "ISO":
        m = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(ell, y)
        return lambda e: m.predict(e)
    if kind == "PL":
        f = lambda c: np.sum(np.logaddexp(0, c[0] + c[1] * ell) - y * (c[0] + c[1] * ell))  # noqa: E731
        c = minimize(f, [0.0, 1.0], method="BFGS").x
        return lambda e, c=c: sig(c[0] + c[1] * e)
    f = lambda c: np.sum(np.logaddexp(0, c[0] * ell) - y * (c[0] * ell))  # noqa: E731
    c = minimize(f, [1.0], method="BFGS").x
    return lambda e, c=c: sig(c[0] * e)


def nll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def stage_summary(a):
    from scipy.stats import spearmanr
    folds = sorted(int(p.stem[-1]) for p in CC.glob("step3v8_path_fold*.parquet"))
    st = {f: json.load(open(CC / f"step3v8_path_state{f}.json")) for f in folds}
    parts, oparts = [], []
    for f in folds:
        D = pd.read_parquet(CC / f"step3v8_path_fold{f}.parquet")
        rh = rtag(st[f]["rho_hat"])
        D = D.assign(**{c.replace(rh, "hat"): D[c] for c in D.columns if c.endswith("_" + rh)})
        oparts.append(pd.read_parquet(CC / f"step3v8_path_opts{f}.parquet"))
        parts.append(D)
    rows, md = [], []
    # OOF rows: test fold of each fold file
    T = pd.concat([D[D["fold"] == f] for f, D in zip(folds, parts)], ignore_index=True)
    y, mids = T["succ"].to_numpy(float), T["match_id"].to_numpy()
    snap = pd.read_parquet(CC / "step3v7_pass_diag.parquet", columns=KEY + ["player_id", "C_p_cal"])
    snap["event_id"] = snap["event_id"].astype(T["event_id"].dtype)
    T = T.merge(snap, on=KEY + ["player_id"], how="left")
    ll_snap = float(nll(y, T["C_p_cal"].to_numpy(float)).mean())
    tags = [c[3:] for c in T.columns if c.startswith("li_") and T[c].notna().all()]  # fold-specific rho_hat cols out
    for tg in tags:
        dm, lo, hi, _ = dg.boot(-T[f"li_{tg}"].to_numpy() + T["li_r1"].to_numpy(), mids)
        rows.append({"variant": tg, "oof_logloss": float(-T[f"li_{tg}"].mean()), "d_vs_C7": dm, "lo": lo, "hi": hi})
    Dl = pd.DataFrame(rows)
    Dl.to_csv(PFX.with_name("step3v8_path_delta.csv"), index=False)
    prof = pd.DataFrame([{"fold": f, "rho_hat": st[f]["rho_hat"], "edge": st[f]["rho_hat_at_grid_edge"],
                          **{f"train_nll_{k_}": v for k_, v in st[f]["train_nll"].items()}} for f in folds])
    prof.to_csv(PFX.with_name("step3v8_path_profile.csv"), index=False)
    # P0: in-flight share of the defender control mass (C7)
    p0 = {"share_def_mass_in_flight_C7": float(T["pdf_flight_r1"].sum() / T["pdf_all_r1"].sum()),
          "mean_Pdef_flight_C7": float(T["pdf_flight_r1"].mean()), "mean_Pdef_all_C7": float(T["pdf_all_r1"].mean()),
          "C7_reproduction_logloss_vs_v7_OOF": float(-T["li_r1"].mean()) - ll_snap, "v7_OOF_logloss_file": ll_snap}
    # p3: lane regime
    lane = (T["reach_r1"] >= 0.5).to_numpy()
    p3 = []
    for tg in ["r1", "hat", "r0"]:
        e_, s_ = ece_slope(T[f"p_{tg}"].to_numpy(float)[lane], y[lane])
        p3.append({"variant": tg, "n_lane": int(lane.sum()), "succ_rate": float(y[lane].mean()),
                   "mean_p": float(T[f"p_{tg}"][lane].mean()), "ece": e_, "slope": s_})
    p3 = pd.DataFrame(p3)
    # calibration variants on the raw physics logit (A.3), C7 physics and rho_hat physics
    cal_rows, cal_opt = [], []
    O = pd.concat(oparts, ignore_index=True)
    for tg in ["r1", "hat"]:
        oof = {k_: np.full(len(T), np.nan) for k_ in ["PL", "SL", "ISO"]}
        for f, D in zip(folds, parts):
            tr = (D["fold"] != f).to_numpy()
            ell_tr, y_tr = D[f"ell_{tg}"].to_numpy(float)[tr], D["succ"].to_numpy(float)[tr]
            mt = (T["fold"] == f).to_numpy()
            mo = (O["fold"] == f).to_numpy()
            ell_te = T.loc[mt, f"ell_{tg}"].to_numpy(float)
            ell_o = O.loc[mo, "ell_r1" if tg == "r1" else "ell_hat"].to_numpy(float)
            for kd in oof:
                cf = calib_fit(kd, ell_tr, y_tr)
                oof[kd][mt] = cf(ell_te)
                O.loc[mo, f"cal_{kd}_{tg}"] = cf(ell_o)
        # CF: selection control function (Heckman / Lee 1983 for multinomial choice): logit p = a + b ell + g lam(s),
        # s = OOF choice probability of the executed option (p_avail_oof), lam = phi(Phi^-1(s)) / s; executed passes
        # are scored WITH the term, unchosen options counterfactually WITHOUT it (unconditional success).
        if tg == "r1":
            from scipy.optimize import minimize
            from scipy.stats import norm
            av = pd.read_parquet(CC / "step3v7_option_psuccess.parquet",
                                 columns=KEY + ["player_id", "is_receiver", "p_avail_oof"])
            av = av[av["is_receiver"].fillna(False).astype(bool)].drop(columns="is_receiver")
            av["event_id"] = av["event_id"].astype(str)

            def lam_of(Dx):
                k2 = Dx[KEY + ["player_id"]].assign(event_id=Dx["event_id"].astype(str)).merge(
                    av, on=KEY + ["player_id"], how="left")["p_avail_oof"].to_numpy(float)
                s_ = np.clip(np.nan_to_num(k2, nan=np.nanmedian(k2)), 1e-4, 1 - 1e-4)
                return norm.pdf(norm.ppf(s_)) / s_
            oof["CF"] = np.full(len(T), np.nan)
            cf_coef = []
            lamT = lam_of(T)
            for f, D in zip(folds, parts):
                tr = (D["fold"] != f).to_numpy()
                e_, y_, l_ = D[f"ell_r1"].to_numpy(float)[tr], D["succ"].to_numpy(float)[tr], lam_of(D)[tr]
                fn = lambda c: np.sum(np.logaddexp(0, c[0] + c[1] * e_ + c[2] * l_) - y_ * (c[0] + c[1] * e_ + c[2] * l_))  # noqa: E731,E501
                c = minimize(fn, [0.0, 1.0, 0.0], method="BFGS").x
                cf_coef.append({"fold": f, "a": c[0], "b": c[1], "g": c[2]})
                mt, mo = (T["fold"] == f).to_numpy(), (O["fold"] == f).to_numpy()
                oof["CF"][mt] = sig(c[0] + c[1] * T.loc[mt, "ell_r1"].to_numpy(float) + c[2] * lamT[mt])
                O.loc[mo, "cal_CF_r1"] = sig(c[0] + c[1] * O.loc[mo, "ell_r1"].to_numpy(float))
            pd.DataFrame(cf_coef).to_csv(PFX.with_name("step3v8_path_cf_coef.csv"), index=False)
        base = T["li_r1"].to_numpy()
        for kd, pv in oof.items():
            li = -nll(y, pv)
            dm, lo, hi, _ = dg.boot(-li + base, mids)
            e_, s_ = ece_slope(pv, y)
            cal_rows.append({"physics": tg, "calibration": kd, "oof_logloss": float(-li.mean()), "d_vs_C7_layer": dm,
                             "lo": lo, "hi": hi, "ece": e_, "slope": s_})
    # unchosen options (p4 / p5)
    sc = pd.read_parquet(CC / "step3v7_option_psuccess.parquet", columns=KEY + ["player_id", "is_receiver",
                                                                            "sc_xpass_completion"])
    sc["event_id"] = sc["event_id"].astype(str)
    O["event_id"] = O["event_id"].astype(str)
    O = O.merge(sc, on=KEY + ["player_id"], how="left")
    U = O[O["in_unchosen_sample"] & ~O["is_receiver"].fillna(False).astype(bool)]
    p4 = []
    for lab, pc, ec in [("C7 layer", "p_r1", "ell_r1"), ("v8 rho_hat layer", "p_hat", "ell_hat"),
                        ("rho=0 layer", "p_r0", "ell_r0")] + \
            [(f"{k_} on {ph}", f"cal_{k_}_{ph}", "ell_r1" if ph == "r1" else "ell_hat")
             for k_ in ["PL", "SL", "ISO"] for ph in ["r1", "hat"]] + [("CF (selection term removed) on r1", "cal_CF_r1", "ell_r1")]:
        raw = sig(U[ec].to_numpy(float))
        pv = U[pc].to_numpy(float)
        lowm = raw <= 0.05
        q = U[U["sc_xpass_completion"].notna()]
        r_ = {"variant": lab, "n_unchosen": len(U), "share_raw_le_0.05": float(lowm.mean()),
              "share_lifted_gt_0.3_of_low": float((pv[lowm] > 0.3).mean()) if lowm.any() else np.nan,
              "mean_p": float(pv.mean()), **{f"q{int(d * 100)}": float(np.quantile(pv, d)) for d in (0.1, 0.25, 0.5, 0.75, 0.9)},
              "n_sc": len(q), "sc_spearman": float(spearmanr(q[pc], q["sc_xpass_completion"])[0]),
              "sc_mae": float((q[pc] - q["sc_xpass_completion"]).abs().mean())}
        p4.append(r_)
    p4 = pd.DataFrame(p4)
    # p2 cases
    ck = case_keys()
    ck["event_id"] = ck["event_id"].astype(str)
    C = ck.merge(O, on=KEY + ["player_id"], how="left")
    C = C[["case", "player_id", "is_chosen", "questioned", "p", "p_raw", "p_r1", "p_hat", "p_r0", "ell_r1", "ell_hat",
           "pdf_flight_r1", "reach_r1", "cal_PL_r1", "cal_SL_r1", "cal_CF_r1"]].rename(columns={"p": "p_step5_file", "p_raw": "p_raw_step5_file"})
    C["raw_phys_r1"], C["raw_phys_hat"] = sig(C["ell_r1"]), sig(C["ell_hat"])
    pd.set_option("display.width", 250)
    for nm, tb in [("p0", pd.DataFrame([p0])), ("p3_lane", p3), ("calibration", pd.DataFrame(cal_rows)),
                   ("unchosen", p4), ("cases", C)]:
        tb.to_csv(PFX.with_name(f"step3v8_path_{nm}.csv"), index=False)
    txt = "\n".join([f"## {k_}\n{v.round(5).to_string()}" for k_, v in [
        ("delta", Dl), ("profile", prof), ("p0", pd.DataFrame([p0]).T), ("p3", p3),
        ("calibration", pd.DataFrame(cal_rows)), ("unchosen", p4), ("cases", C)]])
    (PFX.with_name("step3v8_path_summary.txt")).write_text(txt, encoding="utf-8")
    log("\n" + txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["slim", "fold", "checks", "summary"], required=True)
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    {"slim": stage_slim, "fold": stage_fold, "checks": stage_checks, "summary": stage_summary}[a.stage](a)
