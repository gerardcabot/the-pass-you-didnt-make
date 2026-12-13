"""Step 5 v3: learned pass FEASIBILITY f_j via a structural choice model (pre-registered in outputs/step5_gate.md, v3.0).

    P(choose j | pass) = f_j exp(beta EV_j) / sum_k f_k exp(beta EV_k),   f_j = sigmoid(a + b . g_j)

over the non-offside teammates; g_j = execution geometry and passer state only (no pass distance, no value terms):
passer velocity along the pass, cos(angle to the incoming ball) x one-touch, passer pressure kernel K_p (bandwidth h_p),
lane kernel K_l (bandwidth h_l), lofted indicator, ground x K_l, lofted x K_l, lofted x K_p. Fitted by maximum
likelihood on the chosen options of executed passes, 5 match-grouped folds (step 3 folds), in-fold standardisation and
in-fold bandwidth choice; OOF f is written for step5_gate.py --stage v3build. Constants: STEP5_V3_ block of params.py.

Outputs: outputs/cache/step5v3_feas.parquet, outputs/step5_v3_feas_{params,ident,curves,fit,folds}.csv
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402
import step5_gate as S  # noqa: E402

CACHE, OUT, KEYS = S.CACHE, S.OUT, S.KEYS
GN = list(P.STEP5_V3_FEAS_G.value)
HG = P.STEP5_V3_FEAS_H_GRID.value
BD = P.STEP5_V3_FEAS_BOUNDS.value
log = S.log


def load():
    o, K, n_drop = S.load_options()
    n = len(o) // K
    ex = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet", columns=KEYS + ["player_id", "traj", "p_exec_oof"])
    av = pd.read_parquet(CACHE / P.STEP5_V3_FEAS_AVAIL_PQ.value, columns=KEYS + ["player_id", "th_in", "one_touch",
                                                                                 "p_avail_oof"])
    av = av.rename(columns={"p_avail_oof": "pav_chk"})
    v6c = ["passer_v_along"] + [f"dp_{j:02d}" for j in range(22)] + [f"dl_{j:02d}" for j in range(22)]
    v6 = pd.read_parquet(CACHE / "step3v6_features.parquet", columns=KEYS + ["player_id"] + v6c)
    v6["event_id"] = v6["event_id"].astype(o["event_id"].dtype)
    for d in (ex, av, v6):
        o = o.merge(d, on=KEYS + ["player_id"], how="left", validate="one_to_one")
    assert np.nanmax(np.abs(o["pav_chk"] - o["p_avail_oof"])) < 1e-9, "avail file is not the one used by step3v7"
    var = P.STEP5_V3_FEAS_EV_VARIANT.value
    _, cs, cl, sg = [v for v in S.VARS if v[0] == var][0]
    o["EV"] = o["p"] * o[cs] + (1 - o["p"]) * sg * o[cl]
    R = lambda c: o[c].to_numpy(float).reshape(n, K)  # noqa: E731
    D = dict(o=o, n=n, n_drop=n_drop, EV=R("EV"), off=R("offside").astype(bool),
             rec=R("is_receiver").astype(bool), n_nan_vel=int(np.isnan(R("passer_v_along")).sum()),
             pexec=R("p_exec_oof"), **geometry(o, n, K))
    D["M"] = ~D["off"] | D["rec"]
    D["c"] = D["rec"].argmax(1)
    pk = o[KEYS].iloc[::K].reset_index(drop=True)
    D["match"] = pk["match_id"].to_numpy()
    fm = pd.read_csv(OUT / P.STEP4_FOLDS_CSV.value).set_index("match_id")["fold"]
    D["fold"] = pk["match_id"].map(fm).to_numpy()
    D["fit_ok"] = ~D["off"][np.arange(n), D["c"]] & np.isfinite(D["EV"]).all(1)
    return D


def geometry(o: pd.DataFrame, n: int, K: int) -> dict:
    """Per-option inputs of kern from the option rows o (n passes x K options, sorted by pass then player): passer
    velocity along the pass, cos(incoming angle) x one-touch, pass-level pressure distances dp, lane distances dl and
    the lofted flag of the C7 trajectory (traj)."""
    R = lambda c: o[c].to_numpy(float).reshape(n, K)  # noqa: E731
    th = R("th_in")
    ot = np.nan_to_num(R("one_touch"))
    return dict(K=K, lofted=(o["traj"].to_numpy().reshape(n, K) == "lofted").astype(float),
                v_along=np.nan_to_num(R("passer_v_along")),
                cos_in_ot=np.where(np.isfinite(th), np.cos(np.nan_to_num(th)), 0.0) * ot,
                dp=o[[f"dp_{j:02d}" for j in range(22)]].to_numpy(np.float32).reshape(n, K, 22)[:, 0, :],
                dl=o[[f"dl_{j:02d}" for j in range(22)]].to_numpy(np.float32).reshape(n, K, 22))


def kern(D, hp, hl):
    Kp = np.nansum(np.exp(-0.5 * (D["dp"].astype(float) / hp) ** 2), 1)[:, None] * np.ones((1, D["K"]))
    Kl = np.nansum(np.exp(-0.5 * (D["dl"].astype(float) / hl) ** 2), 2)
    L = D["lofted"]
    G = {"v_along": D["v_along"], "cos_in_x_one_touch": D["cos_in_ot"], "Kp": Kp, "lofted": L,
         "ground_x_Kl": (1 - L) * Kl, "lofted_x_Kl": L * Kl, "lofted_x_Kp": L * Kp}
    return np.stack([G[g] for g in GN], -1)


def standardise(G, M, rows):
    g = G[rows][M[rows]]
    mu, sd = g.mean(0), g.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return mu, sd


class Model:
    """NLL and analytic gradient of the feasibility-weighted conditional logit. theta = (a, b_1..b_m, beta_s)."""

    def __init__(self, Gs, EVs, M, c, logf_fixed=None):
        self.G, self.E, self.M, self.c = Gs, np.nan_to_num(EVs), M, c
        self.r = np.arange(len(c))
        self.fixed = logf_fixed

    def parts(self, th):
        if self.fixed is None:
            z = th[0] + self.G @ th[1:-1]
            f = expit(z)
            logf = -np.logaddexp(0, -z)
        else:
            f, logf = None, self.fixed
        u = np.where(self.M, logf + th[-1] * self.E, -np.inf)
        lse = logsumexp(u, 1)
        ll = u[self.r, self.c] - lse
        Pj = np.exp(u - lse[:, None])
        Rr = -Pj
        Rr[self.r, self.c] += 1.0
        return ll, Rr, f

    def scores(self, th):
        ll, Rr, f = self.parts(th)
        gb = (Rr * self.E).sum(1)[:, None]
        if self.fixed is not None:
            return ll, gb
        w = Rr * (1 - f)
        return ll, np.column_stack([w.sum(1), np.einsum("nk,nkm->nm", w, self.G), gb])

    def nll(self, th):
        ll, sc = self.scores(th)
        return -ll.sum(), -sc.sum(0)


def fit(Gs, EVs, M, c, sdE, logf_fixed=None, th0=None):
    m = Gs.shape[-1]
    mdl = Model(Gs, EVs, M, c, logf_fixed)
    bb = (BD["beta"][0] * sdE, BD["beta"][1] * sdE)
    bounds = [bb] if logf_fixed is not None else [BD["a"]] + [BD["b"]] * m + [bb]
    if th0 is None:
        th0 = np.zeros(len(bounds))
        if logf_fixed is None:
            th0[0] = 1.0
    r = minimize(mdl.nll, th0, jac=True, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=P.STEP5_V3_FEAS_MAXITER.value))
    at = [i for i, (x, (lo, hi)) in enumerate(zip(r.x, bounds)) if min(x - lo, hi - x) < 1e-6 * (hi - lo)]
    return r.x, -r.fun, bool(r.success), at, mdl


def fold_fit(D, rows, hp, hl):
    G = kern(D, hp, hl)
    mu, sd = standardise(G, D["M"], rows)
    Gs = (G - mu) / sd
    sdE = np.nanstd(D["EV"][rows][D["M"][rows]])
    EVs = D["EV"] / sdE
    th, ll, ok, at, _ = fit(Gs[rows], EVs[rows], D["M"][rows], D["c"][rows], sdE)
    return dict(th=th, ll=ll, ok=ok, at=at, mu=mu, sd=sd, sdE=sdE, Gs=Gs, EVs=EVs, hp=hp, hl=hl)


def choose_h(D, rows):
    """Coordinate search over the REGLA grid by in-fold likelihood: h_p (h_l at the grid median), then h_l, then h_p."""
    hp, hl = HG[len(HG) // 2], HG[len(HG) // 2]
    for which in ("p", "l", "p"):
        best = None
        for h in HG:
            r = fold_fit(D, rows, h, hl) if which == "p" else fold_fit(D, rows, hp, h)
            if best is None or r["ll"] > best["ll"]:
                best = r
        hp, hl = best["hp"], best["hl"]
    return best


def main():
    t0 = time.perf_counter()
    D = load()
    n, K = D["n"], D["K"]
    log(f"passes {n}, options {n * K}, offside options {int(D['off'].sum())}, chosen offside "
        f"{int((D['off'] & D['rec']).sum())}, fit passes {int(D['fit_ok'].sum())}, v_along NaN {D['n_nan_vel']}")
    folds = D["fold"]
    f_oof = np.full((n, K), np.nan)
    ll_oof = {k: np.full(n, np.nan) for k in ("feas", "evonly", "pexec")}
    fa = np.where(D["M"], D["pexec"], np.nan)
    f_alt = fa / np.nanmax(fa, 1, keepdims=True)
    logf_alt = np.log(np.clip(np.nan_to_num(f_alt), 1e-12, None))
    frows = []
    for k in np.unique(folds):
        tr, te = D["fit_ok"] & (folds != k), (folds == k)
        r = choose_h(D, tr)
        z = r["th"][0] + r["Gs"] @ r["th"][1:-1]
        f_oof[te] = expit(z[te])
        tev = te & D["fit_ok"]
        ll_oof["feas"][tev] = Model(r["Gs"][tev], r["EVs"][tev], D["M"][tev], D["c"][tev]).parts(r["th"])[0]
        for nm, lf in (("evonly", np.zeros((n, K))), ("pexec", logf_alt)):
            th, _, _, _, _ = fit(r["Gs"][tr], r["EVs"][tr], D["M"][tr], D["c"][tr], r["sdE"], logf_fixed=lf[tr])
            ll_oof[nm][tev] = Model(r["Gs"][tev], r["EVs"][tev], D["M"][tev], D["c"][tev], lf[tev]).parts(th)[0]
        frows.append({"fold": int(k), "h_p": r["hp"], "h_l": r["hl"], "converged": r["ok"],
                      "at_bound": ",".join((["a"] + GN + ["beta"])[i] for i in r["at"]) or "",
                      "a": r["th"][0], **{f"b_{g}": r["th"][1 + i] for i, g in enumerate(GN)},
                      "beta_per_EPV": r["th"][-1] / r["sdE"], "train_ll_per_pass": r["ll"] / tr.sum()})
        log(f"fold {k}: h_p {r['hp']}, h_l {r['hl']}, beta {r['th'][-1] / r['sdE']:.2f} "
            f"({time.perf_counter() - t0:.0f} s)")
    fdf = pd.DataFrame(frows)
    edge = lambda h: "AT_BOUND" if h in (HG[0], HG[-1]) else ""  # noqa: E731
    # ---------------- full-data fit: parameters, sandwich CIs, identification
    rows = D["fit_ok"]
    r = choose_h(D, rows)
    th, Gs, EVs = r["th"], r["Gs"], r["EVs"]
    mdl = Model(Gs[rows], EVs[rows], D["M"][rows], D["c"][rows])
    _, sc = mdl.scores(th)
    eps = 1e-5
    H = np.zeros((len(th), len(th)))
    for i in range(len(th)):
        e = np.zeros(len(th))
        e[i] = eps
        H[:, i] = (mdl.nll(th + e)[1] - mdl.nll(th - e)[1]) / (2 * eps)
    H = 0.5 * (H + H.T)
    Hi = np.linalg.inv(H)
    mi = D["match"][rows]
    Sm = pd.DataFrame(sc).groupby(mi).sum().to_numpy()
    V = Hi @ (Sm.T @ Sm) @ Hi
    se = np.sqrt(np.diag(V))
    from scipy.stats import norm
    zc = norm.ppf(1 - (1 - P.STEP5_CI_LEVEL.value) / 2)
    names = ["a"] + [f"b_{g}" for g in GN] + ["beta_s"]
    scale = np.ones(len(th))
    scale[-1] = 1 / r["sdE"]
    prm = pd.DataFrame({"param": names[:-1] + ["beta (per EPV unit)"], "estimate": th * scale, "se_cluster": se * scale,
                        "lo": (th - zc * se) * scale, "hi": (th + zc * se) * scale,
                        "se_model_hessian": np.sqrt(np.diag(Hi)) * scale})
    prm = pd.concat([prm, pd.DataFrame([
        {"param": "h_p (m) LEARNED", "estimate": r["hp"], "se_cluster": np.nan, "lo": np.nan, "hi": np.nan,
         "se_model_hessian": np.nan, "note": edge(r["hp"])},
        {"param": "h_l (m) LEARNED", "estimate": r["hl"], "se_cluster": np.nan, "lo": np.nan, "hi": np.nan,
         "se_model_hessian": np.nan, "note": edge(r["hl"])},
        {"param": "full fit converged / at bound", "estimate": float(r["ok"]),
         "note": ",".join(names[i] for i in r["at"]) or "none"},
        {"param": "standardisation mean/sd of g (full)", "note": "; ".join(
            f"{g}: {m_:.3f}/{s_:.3f}" for g, m_, s_ in zip(GN, r["mu"], r["sd"]))}])], ignore_index=True)
    C = V / np.outer(se, se)
    ev = np.linalg.eigvalsh(H)
    ident = pd.DataFrame(C, columns=names, index=names).reset_index().rename(columns={"index": "param"})
    ident["corr_with_beta"] = C[:, -1]
    ident = pd.concat([ident, pd.DataFrame([{"param": "Hessian condition number", "a": ev.max() / ev.min()},
                                            {"param": "Hessian min eigenvalue", "a": ev.min()},
                                            {"param": "max |corr(f-param, beta)|", "a": np.abs(C[:-1, -1]).max()}])],
                      ignore_index=True)
    # ---------------- f curves (full fit) along each raw g, others at their median among non-offside options
    G = kern(D, r["hp"], r["hl"])
    Mv = D["M"]
    med = {g: np.median(G[..., i][Mv]) for i, g in enumerate(GN)}
    crow = []
    Vab = V[:-1, :-1]

    def fcurve(label, setter, xs):
        for x in xs:
            g = np.array([med[gg] for gg in GN])
            g = setter(g, x)
            gs = (g - r["mu"]) / r["sd"]
            z = th[0] + gs @ th[1:-1]
            f = expit(z)
            J = f * (1 - f) * np.concatenate([[1.0], gs])
            s = np.sqrt(J @ Vab @ J)
            crow.append({"curve": label, "x": x, "f": f, "lo": max(f - zc * s, 0), "hi": min(f + zc * s, 1)})

    qx = lambda a_: np.nanquantile(a_[Mv], [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])  # noqa: E731
    ix = {g: i for i, g in enumerate(GN)}
    Kp_ = G[..., ix["Kp"]]
    Kl_ = G[..., ix["ground_x_Kl"]] + G[..., ix["lofted_x_Kl"]]
    for lof in (0.0, 1.0):
        tl = "lofted" if lof else "ground"

        def base(g, lof=lof):
            g[ix["lofted"]] = lof
            g[ix["lofted_x_Kp"]] = lof * g[ix["Kp"]]
            g[ix["ground_x_Kl"]], g[ix["lofted_x_Kl"]] = (1 - lof) * med["ground_x_Kl"], lof * med["ground_x_Kl"]
            return g

        def set_kl(g, x, lof=lof):
            g = base(g)
            g[ix["ground_x_Kl"]], g[ix["lofted_x_Kl"]] = (1 - lof) * x, lof * x
            return g

        def set_kp(g, x, lof=lof):
            g = base(g)
            g[ix["Kp"]], g[ix["lofted_x_Kp"]] = x, lof * x
            return g

        def set_v(g, x):
            g = base(g)
            g[ix["v_along"]] = x
            return g

        def set_ci(g, x):
            g = base(g)
            g[ix["cos_in_x_one_touch"]] = x
            return g
        fcurve(f"{tl}: lane kernel K_l", set_kl, np.unique(np.concatenate([[0.0], qx(Kl_), [1.0, 2.0]])))
        fcurve(f"{tl}: passer pressure kernel K_p", set_kp, np.unique(np.concatenate([[0.0], qx(Kp_), [1.0, 2.0]])))
        fcurve(f"{tl}: passer v along pass (m/s)", set_v, qx(D["v_along"]))
        fcurve(f"{tl}: cos(in) x one_touch", set_ci, np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))
    curves = pd.DataFrame(crow)
    # ---------------- OOF fit comparison (BCa over matches)
    ok = np.isfinite(ll_oof["feas"]) & np.isfinite(ll_oof["evonly"]) & np.isfinite(ll_oof["pexec"])
    mi2 = D["match"][ok]
    mu_ = np.unique(mi2)
    idx = {u: np.flatnonzero(mi2 == u) for u in mu_}
    brng = np.random.default_rng(P.STEP5_SEED.value)
    draws = [np.concatenate([idx[u] for u in brng.choice(mu_, len(mu_))]) for _ in range(P.STEP5_BOOT_B.value)]
    draws += [np.flatnonzero(mi2 != u) for u in mu_]
    frow = []
    vals = {k: v[ok] for k, v in ll_oof.items()}
    for lab, x in (("OOF mean loglik / pass: feasibility model", vals["feas"]),
                   ("OOF mean loglik / pass: EV-only logit (f = 1)", vals["evonly"]),
                   ("OOF mean loglik / pass: f = normalised p_exec_oof", vals["pexec"]),
                   ("difference feasibility - EV-only", vals["feas"] - vals["evonly"]),
                   ("difference feasibility - p_exec", vals["feas"] - vals["pexec"])):
        e = S.bca(np.array([x.mean()] + [x[d].mean() for d in draws]))
        frow.append({"stat": lab, "value": e[0], "lo": e[1], "hi": e[2], "n_passes": int(ok.sum())})
    fitc = pd.DataFrame(frow)
    # ---------------- write
    f_full = expit(th[0] + Gs @ th[1:-1])
    oc = D["o"][KEYS + ["player_id", "offside", "is_receiver"]].copy()
    oc["fold"] = np.repeat(folds, K)
    oc["f_oof"], oc["f_full"], oc["f_alt"] = f_oof.ravel(), f_full.ravel(), f_alt.ravel()
    for i, g in enumerate(GN):
        oc[f"g_{g}"] = G[..., i].ravel()
    oc.to_parquet(CACHE / "step5v3_feas.parquet")
    prm.to_csv(OUT / "step5_v3_feas_params.csv", index=False)
    ident.to_csv(OUT / "step5_v3_feas_ident.csv", index=False)
    curves.to_csv(OUT / "step5_v3_feas_curves.csv", index=False)
    fitc.to_csv(OUT / "step5_v3_feas_fit.csv", index=False)
    fdf.to_csv(OUT / "step5_v3_feas_folds.csv", index=False)
    print(prm.to_string())
    print(ident.to_string())
    print(fdf.to_string())
    print(fitc.to_string())
    ch = f_oof[np.arange(n), D["c"]]
    log(f"mean OOF f: chosen {np.nanmean(ch):.3f}, all non-offside {np.nanmean(f_oof[D['M']]):.3f}; "
        f"done in {time.perf_counter() - t0:.0f} s")


# ============================================================================ v5: calibrated execution probability
def imm_label(only: np.ndarray | None = None):
    """Immediate failures re-derived with the step 4 v3 A.2 method (same code path: failed_passes + GMM by BIC);
    `only` restricts the failed passes to these matches (development on burned matches)."""
    from sklearn.mixture import GaussianMixture
    import step4_value as S4
    F = S4.failed_passes()
    if only is not None:
        F = F[F["match_id"].isin(only)].reset_index(drop=True)
    x = np.log(F["t_loss_real"].to_numpy(float))[:, None]
    fits = {K: GaussianMixture(K, n_init=5, random_state=P.STEP4_SEED.value).fit(x) for K in P.STEP4_V3_IMM_GMM_K.value}
    Kb = min(fits, key=lambda k_: fits[k_].bic(x))
    res = {"K_bic": int(Kb), "n_failed": len(F), "learnable": bool(Kb > 1), "t_star": np.nan}
    if Kb > 1:
        g = fits[Kb]
        c0 = int(np.argmin(g.means_[:, 0]))
        tg = np.exp(np.linspace(x.min(), x.max(), 4000))
        post = g.predict_proba(np.log(tg)[:, None])[:, c0]
        below = np.flatnonzero(post < P.STEP4_V3_IMM_POST.value)
        res["t_star"] = float(tg[below[0] - 1] if len(below) and below[0] > 0 else tg[-1])
    imm = (F["t_loss_real"] <= res["t_star"]).to_numpy() if Kb > 1 else np.zeros(len(F), bool)
    res["n_imm"] = int(imm.sum())
    return res, F.loc[imm, ["match_id", "event_id"]].copy()


def _logit_fit(X, y, bounds):
    """Bernoulli ML of y on [1, X] (L-BFGS-B, analytic gradient)."""
    Z = np.column_stack([np.ones(len(y)), X])

    def nll(t):
        z = Z @ t
        return np.logaddexp(0, z).sum() - y @ z, Z.T @ (expit(z) - y)
    t0 = np.zeros(Z.shape[1])
    t0[0] = np.log((y.mean() + 1e-9) / (1 - y.mean() + 1e-9))
    r = minimize(nll, t0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=P.STEP5_V3_FEAS_MAXITER.value))
    return r.x, bool(r.success)


def _joint_fit(Gs, EVs, M, c, ye, sdE, th0):
    """v3 choice NLL + Bernoulli NLL of y_exec on the chosen option, shared (a, b); each pass once in each term."""
    mdl = Model(Gs, EVs, M, c)
    gc = Gs[np.arange(len(c)), c]
    Zc = np.column_stack([np.ones(len(c)), gc])

    def nll(t):
        v, gr = mdl.nll(t)
        z = Zc @ t[:-1]
        v2 = np.logaddexp(0, z).sum() - ye @ z
        g2 = Zc.T @ (expit(z) - ye)
        return v + v2, gr + np.concatenate([g2, [0.0]])
    m = Gs.shape[-1]
    bounds = [BD["a"]] + [BD["b"]] * m + [(BD["beta"][0] * sdE, BD["beta"][1] * sdE)]
    r = minimize(nll, th0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=P.STEP5_V3_FEAS_MAXITER.value))
    return r.x, bool(r.success)


def _irls_slope(y, x):
    """Logistic recalibration slope of y on x (damped Newton from the identity map (0, 1), 2 parameters)."""
    t = np.array([0.0, 1.0])
    Z = np.column_stack([np.ones(len(y)), x])
    ll = lambda t_: y @ (Z @ t_) - np.logaddexp(0, Z @ t_).sum()  # noqa: E731
    for _ in range(P.STEP5_V3_FEAS_MAXITER.value):
        pr = expit(Z @ t)
        H = (Z * (pr * (1 - pr))[:, None]).T @ Z
        st = np.linalg.solve(H, Z.T @ (y - pr))
        s, l0 = 1.0, ll(t)
        while ll(t + s * st) < l0 - 1e-12 and s > 1e-6:
            s /= 2
        t = t + s * st
        if np.abs(s * st).max() < 1e-10:
            break
    return t[1]


def _ece(y, pr, nb):
    q = np.quantile(pr, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(q, pr, side="right") - 1, 0, nb - 1)
    return sum(abs(y[b == k].mean() - pr[b == k].mean()) * (b == k).mean() for k in range(nb) if (b == k).any())


def _draws(mi):
    mu_ = np.unique(mi)
    idx = {u: np.flatnonzero(mi == u) for u in mu_}
    brng = np.random.default_rng(P.STEP5_SEED.value)
    d = [np.concatenate([idx[u] for u in brng.choice(mu_, len(mu_))]) for _ in range(P.STEP5_BOOT_B.value)]
    return d + [np.flatnonzero(mi != u) for u in mu_]


def feas_index(model: str, th: np.ndarray, Gs: np.ndarray, Z3: np.ndarray) -> np.ndarray:
    """Linear index of the v5 execution model `model` (P_exec = expit(index)) from one fold's coefficients th:
    standardised geometry Gs (n, K, m) for M1 / M2, logit of the v3 f (n, K) for M3. Also used by API Mode 2."""
    if model == "M1_direct":
        return th[0] + Gs @ th[1:]
    if model == "M2_joint":
        return th[0] + Gs @ th[1:-1]
    if model == "M3_calmap":
        return th[0] + th[1] * Z3
    raise ValueError(f"unknown v5 execution model {model!r} (params.STEP5_V5_MODELS)")


def v5_inputs(only: np.ndarray | None = None) -> tuple[dict, dict, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Data of the v5 execution models: D (load), the immediate-failure label (lab, imm), y_fail per pass, the
    execution geometry G at the run's kernel bandwidths and Z3 = logit of the v3 f. `only` keeps the passes of these
    matches (development on burned matches)."""
    D = load()
    if only is not None:
        D = restrict_passes(D, np.isin(D["match"], only))
    n, K = D["n"], D["K"]
    lab, imm = imm_label(only)
    pk = D["o"][KEYS].iloc[::K].reset_index(drop=True)
    imm["event_id"] = imm["event_id"].astype(pk["event_id"].dtype)
    yfail = pd.MultiIndex.from_frame(pk).isin(pd.MultiIndex.from_frame(imm)).astype(float)
    hp, hl = P.STEP5_V5_H.value
    G = kern(D, hp, hl)
    v3 = pd.read_parquet(CACHE / "step5v3_feas.parquet", columns=KEYS + ["player_id", "f_oof"])
    v3["event_id"] = v3["event_id"].astype(D["o"]["event_id"].dtype)
    zf = D["o"][KEYS + ["player_id"]].merge(v3, on=KEYS + ["player_id"], how="left",
                                            validate="one_to_one")["f_oof"].to_numpy(float)
    zf = np.clip(zf, 1e-300, 1 - 1e-15)
    Z3 = (np.log(zf) - np.log1p(-zf)).reshape(n, K)
    return D, lab, imm, yfail, G, Z3


def restrict_passes(D: dict, keep: np.ndarray) -> dict:
    """D (load) restricted to the passes flagged in keep (per-pass arrays and the option rows of those passes)."""
    n, K = D["n"], D["K"]
    out = dict(D, n=int(keep.sum()), o=D["o"].iloc[np.repeat(keep, K)].reset_index(drop=True))
    for k, v in D.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n and k != "o":
            out[k] = v[keep]
    return out


def v5_fold_models(G: np.ndarray, M: np.ndarray, c: np.ndarray, ye: np.ndarray, EV: np.ndarray, Z3: np.ndarray,
                   tr: np.ndarray) -> tuple[dict, np.ndarray, tuple[bool, bool, bool]]:
    """The three v5 execution models of one fold fitted on the training passes tr (boolean mask, or pass indices with
    repeats for a match bootstrap): in-fold standardisation, sdE, M1 / M2 / M3. Returns (fold record, standardised G of
    every pass, convergence flags)."""
    mu, sd = standardise(G, M, tr)
    Gs = (G - mu) / sd
    sdE = np.nanstd(EV[tr][M[tr]])
    EVs = EV / sdE
    Gt, ct, yt = Gs[tr], c[tr], ye[tr]
    rt = np.arange(len(ct))
    gc_tr = Gt[rt, ct]
    th1, ok1 = _logit_fit(gc_tr, yt, [BD["a"]] + [BD["b"]] * gc_tr.shape[1])
    th2, ok2 = _joint_fit(Gt, EVs[tr], M[tr], ct, yt, sdE, np.concatenate([th1, [0.0]]))
    th3, ok3 = _logit_fit(Z3[tr][rt, ct][:, None], yt, [BD["a"], BD["b"]])
    rec = {"mu": mu, "sd": sd, "sdE": float(sdE), "M1_direct": th1, "M2_joint": th2, "M3_calmap": th3}
    return rec, Gs, (ok1, ok2, ok3)


def main_v5():
    t0 = time.perf_counter()
    D, lab, _, yfail, G, Z3 = v5_inputs()
    n, K, M, c, folds = D["n"], D["K"], D["M"], D["c"], D["fold"]
    rr = np.arange(n)
    log(f"v5 label: K_bic {lab['K_bic']}, t* {lab['t_star']:.3f} s, failed {lab['n_failed']}, immediate {lab['n_imm']}")
    pk = D["o"][KEYS].iloc[::K].reset_index(drop=True)
    ye = 1 - yfail
    rows = D["fit_ok"]
    log(f"immediate failures among step 5 passes {int(yfail.sum())} of {n} (fit rows {int(rows.sum())}, "
        f"{int(yfail[rows].sum())} failures)")
    hp, hl = P.STEP5_V5_H.value
    names = list(P.STEP5_V5_MODELS.value)
    LIN = {m_: np.full((n, K), np.nan) for m_ in names}
    prow = []
    fold_models = {}
    for k in np.unique(folds):
        tr, te = rows & (folds != k), folds == k
        fold_models[int(k)], Gs, (ok1, ok2, ok3) = v5_fold_models(G, M, c, ye, D["EV"], Z3, tr)
        th1, th2, th3 = (fold_models[int(k)][m_] for m_ in ("M1_direct", "M2_joint", "M3_calmap"))
        sdE = fold_models[int(k)]["sdE"]
        for m_ in names:
            LIN[m_][te] = feas_index(m_, fold_models[int(k)][m_], Gs[te], Z3[te])
        for m_, th_, ok_, pn in (("M1_direct", th1, ok1, ["a"] + GN), ("M2_joint", th2, ok2, ["a"] + GN + ["beta_s"]),
                                 ("M3_calmap", th3, ok3, ["c0", "c1 (per logit v3 f)"])):
            prow += [{"model": m_, "fold": int(k), "param": pn_, "value": v_ / (sdE if pn_ == "beta_s" else 1),
                      "converged": ok_,
                      "at_bound": bool(pn_ != "beta_s" and min(abs(v_ - BD["a"][0]), abs(BD["a"][1] - v_)) < 1e-6)}
                     for pn_, v_ in zip(pn, th_)]
        log(f"v5 fold {k}: M1 a {th1[0]:.2f} ok {ok1}, M2 a {th2[0]:.2f} beta {th2[-1] / sdE:.1f} ok {ok2}, "
            f"M3 c {np.round(th3, 3)} ok {ok3} ({time.perf_counter() - t0:.0f} s)")
    Pex = {m_: expit(LIN[m_]) for m_ in names}
    # ---------------- OOF comparison: log-loss, ECE, slope (BCa over matches)
    ok = rows.copy()
    yv = yfail[ok]
    draws = _draws(D["match"][ok])
    nb = P.STEP5_V5_ECE_BINS.value
    pf = {m_: np.clip(1 - Pex[m_][rr, c][ok], 1e-12, 1 - 1e-12) for m_ in names}
    pf["base rate (constant, in-fold)"] = np.array([yfail[rows & (folds != f_)].mean() for f_ in folds[ok]])
    ll = {m_: -(yv * np.log(v) + (1 - yv) * np.log(1 - v)) for m_, v in pf.items()}
    srow = []
    for m_, v in pf.items():
        lf = np.log(v / (1 - v))
        e_ll = S.bca(np.array([ll[m_].mean()] + [ll[m_][d].mean() for d in draws]))
        e_ec = S.bca(np.array([_ece(yv, v, nb)] + [_ece(yv[d], v[d], nb) for d in draws]))
        sl = (S.bca(np.array([_irls_slope(yv, lf)] + [_irls_slope(yv[d], lf[d]) for d in draws]))
              if np.std(lf) > 1e-9 else (np.nan,) * 3)
        srow.append({"model": m_, "oof_logloss": e_ll[0], "ll_lo": e_ll[1], "ll_hi": e_ll[2], "ECE": e_ec[0],
                     "ECE_lo": e_ec[1], "ECE_hi": e_ec[2], "cal_slope": sl[0], "slope_lo": sl[1], "slope_hi": sl[2],
                     "mean_pred_fail": v.mean(), "obs_fail": yv.mean(), "n": int(ok.sum())})
    sel = pd.DataFrame(srow)
    mb = sel.loc[sel.loc[sel["model"].isin(names), "oof_logloss"].idxmin(), "model"]
    drow = []
    for m_ in names:
        dd = ll[m_] - ll[mb]
        e = S.bca(np.array([dd.mean()] + [dd[d].mean() for d in draws])) if m_ != mb else (0.0, 0.0, 0.0)
        drow.append({"model": m_, "logloss minus lowest": e[0], "lo": e[1], "hi": e[2],
                     "ties_lowest": bool(e[1] <= 0 <= e[2])})
    dif = pd.DataFrame(drow)
    tie = sel[sel["model"].isin(dif.loc[dif["ties_lowest"], "model"])].copy()
    tie["sdev"] = (tie["cal_slope"] - 1).abs()
    chosen = tie.sort_values(["sdev", "ECE"]).iloc[0]["model"]
    log(f"v5 selection: lowest log-loss {mb}; tied {list(tie['model'])}; CHOSEN {chosen}")
    crow = []
    for m_, v in pf.items():
        q = np.quantile(v, np.linspace(0, 1, nb + 1))
        b = np.clip(np.searchsorted(q, v, side="right") - 1, 0, nb - 1)
        for kk in range(nb):
            w = b == kk
            crow.append({"model": m_, "decile": kk + 1, "n": int(w.sum()),
                         "mean_pred_fail": v[w].mean() if w.any() else np.nan,
                         "obs_fail": yv[w].mean() if w.any() else np.nan, "n_fail": int(yv[w].sum())})
    cal = pd.DataFrame(crow)
    # ---------------- support of the chosen model's index
    L = LIN[chosen]
    lo_q, hi_q = P.STEP5_V5_SUPPORT_Q.value
    lc = L[rr, c][ok]
    qlo, qhi = np.quantile(lc, lo_q), np.quantile(lc, hi_q)
    gsup = (L >= qlo) & (L <= qhi)
    Pc = Pex[chosen]
    thr_low = float(np.quantile(Pc[rr, c][ok], P.STEP5_V5_LOWF_Q.value))
    sup = pd.DataFrame([
        {"stat": "chosen model", "value": chosen},
        {"stat": f"index q{lo_q:g} among chosen options (LEARNED)", "value": qlo},
        {"stat": f"index q{hi_q:g} among chosen options (LEARNED)", "value": qhi},
        {"stat": "P_exec at q_lo / q_hi", "value": f"{expit(qlo):.4f} / {expit(qhi):.4f}"},
        {"stat": "index range all non-offside options min / max", "value": f"{np.nanmin(L[M]):.3f} / {np.nanmax(L[M]):.3f}"},
        {"stat": "P_exec quantiles q0.01/q0.05/q0.5 non-offside options",
         "value": "/".join(f"{v_:.4f}" for v_ in np.nanquantile(Pc[M], [0.01, 0.05, 0.5]))},
        {"stat": "share of non-offside options outside g support", "value": float(np.mean(~gsup[M]))},
        {"stat": "share outside, below q_lo", "value": float(np.mean(L[M] < qlo))},
        {"stat": "share of chosen options outside g support", "value": float(np.mean(~gsup[rr, c]))},
        {"stat": f"LEARNED low-feasibility threshold q{P.STEP5_V5_LOWF_Q.value:g} of chosen P_exec", "value": thr_low},
        {"stat": "mean P_exec: chosen options", "value": float(np.nanmean(Pc[rr, c]))},
        {"stat": "mean P_exec: non-offside options", "value": float(np.nanmean(Pc[M]))},
        {"stat": "treatment outside support", "value": "logistic extrapolation (REGLA), flagged g_supported=False; "
                                                      "sensitivity (d) removes them"}])
    # ---------------- double counting with step 3 p
    pas = pk.merge(S.real_values()[KEYS + ["succ"]], on=KEYS, how="left", validate="one_to_one")
    succ = pas["succ"].to_numpy(float)
    Pm = D["o"]["p"].to_numpy(float).reshape(n, K)
    pch = Pm[rr, c]
    okd = np.isfinite(succ) & np.isfinite(pch)
    dr2 = _draws(D["match"][okd])
    s_, p_, f_ = succ[okd], pch[okd], yfail[okd]
    dcr = []
    for labl, fn in (("mean p: immediate failures", lambda d: p_[d][f_[d] == 1].mean()),
                     ("mean p: other executed passes", lambda d: p_[d][f_[d] == 0].mean()),
                     ("difference immediate - other", lambda d: p_[d][f_[d] == 1].mean() - p_[d][f_[d] == 0].mean()),
                     ("observed / mean p: all attempted", lambda d: s_[d].mean() / p_[d].mean()),
                     ("observed / mean p: executed (not immediate)",
                      lambda d: s_[d][f_[d] == 0].mean() / p_[d][f_[d] == 0].mean()),
                     ("observed / mean p: immediate failures", lambda d: s_[d][f_[d] == 1].mean() / p_[d][f_[d] == 1].mean())):
        e = S.bca(np.array([fn(np.arange(len(s_)))] + [fn(d) for d in dr2]))
        dcr.append({"stat": labl, "value": e[0], "lo": e[1], "hi": e[2]})
    dc = pd.DataFrame(dcr)
    trig = bool(dc.loc[dc["stat"] == "observed / mean p: executed (not immediate)", "lo"].iloc[0] > 1)
    pge = Pm.copy()
    pge_models = {}
    if trig:
        pcl = np.clip(Pm, 1e-9, 1 - 1e-9)
        lp = np.log(pcl) - np.log1p(-pcl)
        for k in np.unique(folds):
            trm = okd & (folds != k) & (yfail == 0)
            th, _ = _logit_fit(lp[rr, c][trm][:, None], succ[trm], [BD["a"], BD["b"]])
            pge_models[int(k)] = th
            pge[folds == k] = expit(th[0] + th[1] * lp[folds == k])
            dc.loc[len(dc)] = {"stat": f"p_ge recalibration fold {k}: d0, d1", "value": f"{th[0]:.4f}, {th[1]:.4f}"}
    dc.loc[len(dc)] = {"stat": "rule triggered (p absorbs immediate failures) -> p_ge refitted", "value": trig}
    log(f"double counting rule triggered: {trig}")
    # ---------------- v5 final file
    fin = pd.read_parquet(CACHE / P.STEP5_V4_FINAL_PQ.value)
    fin["event_id"] = fin["event_id"].astype(D["o"]["event_id"].dtype)
    oc = D["o"][KEYS + ["player_id"]].copy()
    oc["P_exec"], oc["p_ge"], oc["g_supported"], oc["P_exec_index"] = Pc.ravel(), pge.ravel(), gsup.ravel(), L.ravel()
    for m_ in names:
        oc[f"P_exec_{m_}"] = Pex[m_].ravel()
    v5f = fin.merge(oc, on=KEYS + ["player_id"], how="inner", validate="one_to_one")
    vmap = {k_: v_ for k_, v_ in P.STEP5_FINAL_EV_V_SUCCESS.value.items() if k_ in fin and v_ in fin}
    chk = []
    for ev_, vs_ in vmap.items():
        f0, p0 = v5f["f"], v5f["p_step3"]
        rep = f0 * p0 * v5f[vs_] + f0 * (1 - p0) * v5f["V_loss_dest"] + (1 - f0) * v5f["V_feas"]
        err = float(np.nanmax(np.abs(rep - v5f[ev_])))
        chk.append({"EV column": ev_, "V_success column": vs_, "max abs error reproducing v4": err,
                    "pass": err < P.STEP5_V5_EV_TOL.value})
    chk = pd.DataFrame(chk)
    v5f = v5f.rename(columns={"f": "f_rel_v4", "p_step3": "p_step3_raw", **{k_: k_ + "_v4file" for k_ in vmap}})
    v5f["f"], v5f["p_step3"] = v5f["P_exec"], v5f["p_ge"]
    for ev_, vs_ in vmap.items():
        v5f[ev_] = (v5f["f"] * v5f["p_step3"] * v5f[vs_] + v5f["f"] * (1 - v5f["p_step3"]) * v5f["V_loss_dest"]
                    + (1 - v5f["f"]) * v5f["V_feas"])
    v5f.to_parquet(CACHE / P.STEP5_V5_FINAL_PQ.value)
    with open(CACHE / P.STEP5_V5_MODELS_FILE.value, "wb") as fh:
        pickle.dump({"chosen": chosen, "kernel_h": (hp, hl), "g_names": GN, "folds": fold_models,
                     "pge_triggered": bool(trig), "pge_folds": pge_models}, fh)
    labd = pd.DataFrame([{"stat": k_, "value": v_} for k_, v_ in lab.items()] +
                        [{"stat": "immediate failures among step 5 passes", "value": int(yfail.sum())},
                         {"stat": "immediate failures among fit passes", "value": int(yfail[rows].sum())},
                         {"stat": "step 5 passes / fit passes", "value": f"{n} / {int(rows.sum())}"},
                         {"stat": "step 4 v3 A.2 reference", "value": "K 3, t* 0.10 s, n_imm 96"}])
    for nm_, df_ in (("feas_label", labd), ("feas_models", pd.DataFrame(prow)), ("feas_select", sel),
                     ("feas_select_diff", dif), ("feas_calib", cal), ("feas_support", sup), ("doublecount", dc),
                     ("ev_check", chk)):
        df_.to_csv(OUT / f"step5_v5_{nm_}.csv", index=False)
    pd.DataFrame([{"stat": "CHOSEN calibration", "value": chosen}]).to_csv(OUT / "step5_v5_feas_chosen.csv", index=False)
    pd.set_option("display.width", 250)
    for d_ in (labd, sel, dif, cal[cal["model"] == chosen], sup, dc, chk):
        print(d_.to_string())
    print(pd.DataFrame(prow).pivot_table(index=["model", "param"], columns="fold", values="value").round(3).to_string())
    log(f"v5 feasibility done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("v3", "v5"), default="v3")
    if ap.parse_args().stage == "v5":
        main_v5()
    else:
        main()
