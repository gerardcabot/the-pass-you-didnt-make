"""Step 5 v7 options O1, O3, O4, O5 (outputs/step5_gate.md v7.0 section 3, v7.1, v7.3, v7.4).

Plug-in module of pipeline/step5_v7_battery.py (v7.3 A6): build(d, ctx) -> list[ScoreSpec]. The battery passes its
helpers in ctx (ScoreSpec, clogit, pooled_sd, log). Every constant is read from params.py (STEP5_V7_*); the v7.4
implementation choices are the STEP5_V7_V74_* / O1_GEOM_FORM / TABLE_FIXED / O3_* / O5_* rows.

  O1  risk-matched reference: pi' = conditional logit over J_i on (log pi, logit P), OOF by match fold, no V term.
      D1 = EV_c - sum_j pi'_ij EV_ij (centred on pi' by construction).
  O3  revealed utility: Pr(c = j) ~ pi^theta exp(b1_k EV~ + b2_k Var~), b_k = mu + delta_k, Gaussian penalty on
      delta (strength LEARNED OOF on STEP5_V7_O3_PEN_GRID). Quality = shrunk b1_k - mu1_hat (player-level hook,
      refitted for every agent / placebo / bootstrap). Appetite output b2_k, lambda_k: {tag}_o3_appetite{sfx}.csv.
  O4  probabilistic regret: regret_i(c) = E_F[max_{j in F u {c}} EV_j] - EV_c, j != c in F with prob P_exec (exact
      by sorting). S4 = E_pi[regret] - regret_c.
  O5  D residualised: D5 = D - g_hat(logit P, situation), g_hat = OLS on a natural cubic spline of logit P_c +
      STEP5_V2_SITUATION, OOF by match fold, df LEARNED by OOF MSE on STEP5_V7_O5_DF_GRID; centred on pi.
  Sensitivity specs (role info, opt-in via --options): O1geo, O3sd, O3pen-, O3pen+, O4plain, O5knots.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analytics_cup import params as P

KEYS = ["match_id", "event_id"]


# ============================================================================ helpers
def ns_basis(x, knots):
    """Natural cubic spline basis without intercept (ESL eq. 5.4-5.5): len(knots) - 1 columns, linear beyond the
    boundary knots."""
    k = np.asarray(knots, float)
    K = len(k)
    dk = lambda j: (np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[-1], 0) ** 3) / (k[-1] - k[j])  # noqa: E731
    last = dk(K - 2)
    return np.stack([x] + [dk(j) - last for j in range(K - 2)], -1)


def softmax_m(u, M):
    u = np.where(M, u, -np.inf)
    u = u - u.max(1, keepdims=True)
    e = np.exp(u)
    return e / e.sum(1, keepdims=True)


def centre(T, ref, M):
    """score table centred on its own reference (v7.0 section 2); NaN outside the option set."""
    T0 = np.where(M, T, 0.0)
    return np.where(M, T0 - (ref * T0).sum(1, keepdims=True), np.nan)


def edge_check(ctx, name, grid, best):
    at = best in (grid[0], grid[-1])
    ctx["log"](f"{name}: LEARNED {best} on grid {tuple(grid)}" +
               ("  ** AT GRID EDGE: reported as misspecification (grid not moved) **" if at else " (interior)"))
    return at


def cache_file(stem: str) -> Path:
    """P_CACHE / <stem>.parquet, or the file P_REMAP substitutes for that stem (profile_inputs_v9 O5 on the v9 world)."""
    return P_CACHE / f"{P_REMAP.get(stem, stem)}.parquet"


def extra(d):
    """option columns not in d, aligned with the battery's (pass, option) order."""
    K = ["match_id", "event_id", "player_id"]
    o = pd.read_parquet(cache_file("step5v5_option_outputs"), columns=K + ["dist"])
    v = pd.read_parquet(cache_file("step5v6_final_option_values"),
                        columns=K + ["P_exec", "p_ge", "V_success", "V_loss_dest", "V_feas"])
    a = pd.read_parquet(cache_file("step3v5_avail"), columns=K + ["th_in", "th_v", "p_avail_oof"])
    o = o.merge(v, on=K, how="left", validate="one_to_one").merge(a, on=K, how="left", validate="one_to_one")
    n, Kk = d["n"], d["K"]
    R = lambda c: o[c].to_numpy(float).reshape(n, Kk)  # noqa: E731
    e = {c: R(c) for c in ["dist", "P_exec", "p_ge", "V_success", "V_loss_dest", "V_feas", "th_in", "th_v"]}
    M = d["M"]
    assert np.all(np.isfinite(np.stack([e[c][M] for c in ["P_exec", "p_ge", "V_success", "V_loss_dest", "V_feas"]])))
    p1, p2, p3 = e["P_exec"] * e["p_ge"], e["P_exec"] * (1 - e["p_ge"]), 1 - e["P_exec"]
    ev = p1 * e["V_success"] + p2 * e["V_loss_dest"] + p3 * e["V_feas"]
    err = np.max(np.abs(ev[M] - d["EV"]["main"][M]))
    assert err < 1e-9, f"EV components do not reproduce EV_ev ({err})"
    assert np.max(np.abs(p1[M] - d["P"][M])) < 1e-9, "P_exec p_ge does not reproduce p"
    var = p1 * e["V_success"] ** 2 + p2 * e["V_loss_dest"] ** 2 + p3 * e["V_feas"] ** 2 - ev ** 2
    assert var[M].min() > -1e-12, "negative three-point variance"
    e["Var"] = np.where(M, np.maximum(var, 0.0), 0.0)
    e["rep_err"] = err
    return e


P_CACHE = None
P_REMAP: dict[str, str] = {}
O3_CACHE = {}  # penalty profile per risk form, shared by O3 / O3pen- / O3pen+


# ============================================================================ O1
def o1_spec(d, ctx, e, geo):
    M, ci, n = d["M"], d["ci"], d["n"]
    clogit, log = ctx["clogit"], ctx["log"]
    feats = [np.log(np.where(M, d["pi"], 1.0)), d["ell"]]
    names = ["log_pi", "logitP"]
    if geo:
        ld = np.log(np.where(M, e["dist"], 1.0))
        assert np.all(e["dist"][M] > 0)
        kn = np.quantile(ld[np.arange(n), ci], P.V4_AVAIL_KNOT_QUANTILES.value)
        B = ns_basis(ld, kn)
        feats += [B[..., j] for j in range(B.shape[-1])]
        names += [f"ns_logdist{j}" for j in range(B.shape[-1])]
        for k in range(1, P.V4_AVAIL_HARMONICS.value + 1):
            for nm in ("th_in", "th_v"):
                th = e[nm]
                feats.append(np.where(np.isfinite(th), np.cos(k * np.nan_to_num(th)), 0.0))
                names.append(f"cos{k}_{nm}")
    Z = np.stack(feats, -1)
    sd = np.array([ctx["pooled_sd"](Z[..., j], M) for j in range(Z.shape[-1])])  # scaling only (Newton conditioning)
    Z = np.where(M[..., None], Z / sd, 0.0)
    off = np.zeros(M.shape)
    folds = d["ps"]["fold"].to_numpy()
    pi1 = np.zeros(M.shape)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        b, se, ok = clogit(Z[tr], off[tr], M[tr], ci[tr])
        pi1[te] = softmax_m(Z[te] @ b, M[te])
        ctx["learned"].append({"name": f"STEP5_V7_LEARNED_O1{'geo' if geo else ''}_coef_fold{f}", "tag": "LEARNED",
                               "value": tuple(np.round(b / sd, 5)), "why": f"pi' clogit {names}, converged {ok}"})
        if not ok:
            log(f"O1 fold {f}: clogit NOT converged")
    b, se, ok = clogit(Z, off, M, ci)
    log(f"O1{'geo' if geo else ''} full-sample coefs (natural units) {dict(zip(names, np.round(b / sd, 4)))}, "
        f"z {np.round(b / se, 1)[:2]}, converged {ok}")
    rr = np.arange(n)
    oof_ll = float(np.mean(np.log(pi1[rr, ci])))
    pi_ll = float(np.mean(np.log(d["pi"][rr, ci])))
    log(f"O1{'geo' if geo else ''}: OOF mean log-lik of the real choices pi' {oof_ll:.4f} vs pi {pi_ll:.4f}")
    ctx["learned"].append({"name": f"STEP5_V7_DIAG_O1{'geo' if geo else ''}_oof_ll", "tag": "LEARNED",
                           "value": (oof_ll, pi_ll), "why": "OOF mean log-lik of real choices: pi' vs pi"})
    EV = d["EV"]["main"]
    T = np.where(M, EV - (pi1 * EV).sum(1, keepdims=True), np.nan)
    key = "pi1geo" if geo else "pi1"
    return ctx["ScoreSpec"]("O1geo" if geo else "O1", lambda d_, c: T[rr, c], lambda d_: pi1, key,
                            "" if geo else "O1", "info" if geo else "rank")


# ============================================================================ O4
def o4_table(d, e, plain):
    M = d["M"]
    EV = d["EV"]["main"]
    n, K = M.shape
    if plain:
        R = np.where(M, np.where(M, EV, -np.inf).max(1, keepdims=True) - EV, np.nan)
    else:
        order = np.argsort(np.where(M, -EV, np.inf), 1, kind="stable")  # descending EV, non-options last
        Es = np.take_along_axis(EV, order, 1)
        Ps = np.take_along_axis(np.where(M, e["P_exec"], 0.0), order, 1)
        q = np.cumprod(np.concatenate([np.ones((n, 1)), 1 - Ps[:, :-1]], 1), 1)  # prod_{t<s} (1 - P_t)
        A = np.concatenate([np.zeros((n, 1)), np.cumsum(Es * Ps * q, 1)[:, :-1]], 1)  # sum_{t<s} EV_t P_t q_t
        Rs = A + Es * q - Es  # E[max | c at rank s] - EV_c
        R = np.empty_like(Rs)
        np.put_along_axis(R, order, Rs, 1)
        R = np.where(M, R, np.nan)
    assert np.nanmin(R) > -1e-12, "negative regret"
    return centre(-np.where(M, R, 0.0), d["pi"], M), R  # S4 = E_pi[regret] - regret_c


def o4_spec(d, ctx, e, plain):
    T, R = o4_table(d, e, plain)
    rr = np.arange(d["n"])
    ctx["log"](f"O4{'plain' if plain else ''}: regret at the real choice mean {np.nanmean(R[rr, d['ci']]):.5f}, "
               f"E_pi regret mean {np.nanmean((d['pi'] * np.nan_to_num(R)).sum(1)):.5f}")
    return ctx["ScoreSpec"]("O4plain" if plain else "O4", lambda d_, c: T[rr, c], lambda d_: d_["pi"], "pi",
                            "" if plain else "O4", "info" if plain else "rank")


# ============================================================================ O5
def o5_spec(d, ctx, knots_all):
    M, ci, n, ps = d["M"], d["ci"], d["n"], d["ps"]
    log = ctx["log"]
    rr = np.arange(n)
    EV = d["EV"]["main"]
    Dt = EV - (d["pi"] * EV).sum(1, keepdims=True)
    y = Dt[rr, ci]
    lc = d["ell"][rr, ci]
    sc = list(P.STEP5_V2_SITUATION.value)
    sp_ = pd.read_parquet(cache_file("step5v5_pass_outputs"), columns=KEYS + sc)
    assert (sp_[KEYS].to_numpy() == ps[KEYS].to_numpy()).all(), "pass order mismatch"
    sit = sp_[sc].to_numpy(float)
    assert np.isfinite(sit).all() and np.isfinite(y).all()
    folds = ps["fold"].to_numpy()

    def knots(df, tr):
        src = d["ell"][tr][M[tr]] if knots_all else lc[tr]
        return np.quantile(src, np.linspace(0, 1, df + 1))

    def design(lv, kn, S):  # lv (m,) or (m,K); S (m, q) broadcast over options
        B = ns_basis(lv, kn)
        if lv.ndim == 2:
            S = np.broadcast_to(S[:, None, :], lv.shape + (S.shape[1],))
        return np.concatenate([np.ones(lv.shape + (1,)), B, S], -1)

    grid = P.STEP5_V7_O5_DF_GRID.value
    mse = {}
    for df in grid:
        se_ = 0.0
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            kn = knots(df, tr)
            b = np.linalg.lstsq(design(lc[tr], kn, sit[tr]), y[tr], rcond=None)[0]
            se_ += np.sum((y[te] - design(lc[te], kn, sit[te]) @ b) ** 2)
        mse[df] = se_ / n
    best = min(mse, key=mse.get)
    nm = "O5knots" if knots_all else "O5"
    edge = edge_check(ctx, f"{nm} spline df (OOF MSE {dict((k, round(v * 1e6, 4)) for k, v in mse.items())} x1e-6)",
                      grid, best)
    ctx["learned"].append({"name": f"STEP5_V7_LEARNED_{nm}_df", "tag": "LEARNED", "value": best,
                           "why": f"OOF MSE over {tuple(grid)}; at edge {edge}"})
    G = np.zeros(M.shape)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        kn = knots(best, tr)
        b = np.linalg.lstsq(design(lc[tr], kn, sit[tr]), y[tr], rcond=None)[0]
        G[te] = design(d["ell"][te], kn, sit[te]) @ b
    T = centre(Dt - G, d["pi"], M)
    r2 = 1 - np.mean((y - G[rr, ci]) ** 2) / np.var(y)
    log(f"{nm}: OOF R2 of g_hat on D at the real choice {r2:.4f}")
    return ctx["ScoreSpec"](nm, lambda d_, c: T[rr, c], lambda d_: d_["pi"], "pi",
                            "" if knots_all else "O5", "info" if knots_all else "rank")


# ============================================================================ O3
class O3Model:
    """Penalised conditional logit with passer-specific (b1, b2): u = theta Z0 + (mu1 + d1_k) Z1 + (mu2 + d2_k) Z2.
    Newton on the arrowhead (global x unit-block) information matrix, step halving on the penalised log-lik."""

    def __init__(self, Z, M):
        self.Z, self.M = Z, M
        self.tol, self.maxit = P.STEP5_V7_NEWTON_TOL.value, P.STEP5_V7_NEWTON_MAXIT.value

    def _ll(self, Z, M, c, w, u, g, D, pen):
        U = Z[..., 0] * g[0] + Z[..., 1] * (g[1] + D[u, 0])[:, None] + Z[..., 2] * (g[2] + D[u, 1])[:, None]
        U = np.where(M, U, -np.inf)
        mx = U.max(1)
        lse = mx + np.log(np.exp(U - mx[:, None]).sum(1))
        rr = np.arange(len(c))
        return float(np.sum(w * (U[rr, c] - lse)) - pen / 2 * np.sum(D ** 2)), U, lse

    def fit(self, sel, c, w, u, nU, pen, g0, cov=False):
        Z, M, c, w, u = self.Z[sel], self.M[sel], c[sel], w[sel], u[sel]
        g, D = g0.copy(), np.zeros((nU, 2))
        rr = np.arange(len(c))
        I2 = np.eye(2)
        ok = False
        L, U, lse = self._ll(Z, M, c, w, u, g, D, pen)
        for it in range(self.maxit):
            pr = np.exp(U - lse[:, None])
            zb = np.matmul(pr[:, None, :], Z)[:, 0, :]
            r = w[:, None] * (Z[rr, c] - zb)
            gg = r.sum(0)
            gu = np.stack([np.bincount(u, r[:, j], minlength=nU) for j in (1, 2)], 1) - pen * D
            dz = Z - zb[:, None, :]
            Ci = np.matmul((dz * (w[:, None] * pr)[..., None]).transpose(0, 2, 1), dz).reshape(len(c), 9)
            Hk = np.stack([np.bincount(u, Ci[:, j], minlength=nU) for j in range(9)], 1).reshape(nU, 3, 3)
            A, B, C = Hk.sum(0), Hk[:, :, 1:], Hk[:, 1:, 1:] + pen * I2
            Cinv = np.linalg.inv(C)
            BCi = B @ Cinv
            S = A - np.einsum("kab,kcb->ac", BCi, B)
            dg = np.linalg.solve(S, gg - np.einsum("kab,kb->a", BCi, gu))
            dD = np.einsum("kab,kb->ka", Cinv, gu - np.einsum("kab,a->kb", B, dg))
            step = max(np.max(np.abs(dg)), np.max(np.abs(dD)))
            if step < self.tol:  # full Newton step below tolerance: converged
                ok = True
                break
            t = 1.0  # step halving on the penalised log-lik (concave: the full step is accepted near the optimum)
            noise = np.finfo(float).eps * len(c) * max(1.0, abs(L))  # rounding bound of a sum of len(c) terms
            while True:
                L1, U1, lse1 = self._ll(Z, M, c, w, u, g + t * dg, D + t * dD, pen)
                if L1 >= L - noise or t * step < self.tol:
                    break
                t /= 2
            if L1 < L - noise:  # no ascent along the Newton direction: stop, reported as not converged
                self.last_fail = (it, step, L1 - L)
                break
            g, D, L, U, lse = g + t * dg, D + t * dD, L1, U1, lse1
        out = dict(g=g, D=D, ok=ok, n=np.bincount(u, w, minlength=nU), it=it + 1)
        if cov:  # Laplace covariance of b_k = mu + d_k (block inverse of the arrowhead information)
            Sinv = np.linalg.inv(S)
            covD = Cinv + np.einsum("kab,kcb,cd,kde,kef->kaf", Cinv, B, Sinv, B, Cinv)
            covGD = -np.einsum("ab,kbc,kcd->kad", Sinv, B, Cinv)  # (nU, 3, 2)
            out["var_b"] = np.stack([Sinv[1 + j, 1 + j] + covD[:, j, j] + 2 * covGD[:, 1 + j, j] for j in (0, 1)], 1)
        return out

    def oof_ll(self, c, u, nU, pen, folds, g0):
        tot = 0.0
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            fit = self.fit(tr, c, np.ones(len(c)), u, nU, pen, g0)
            tot += self._ll(self.Z[te], self.M[te], c[te], np.ones(te.sum()), u[te], fit["g"], fit["D"], 0.0)[0]
        return tot


def o3_specs(d, ctx, e, variants):
    M, ci, n, ps = d["M"], d["ci"], d["n"], d["ps"]
    log, ScoreSpec = ctx["log"], ctx["ScoreSpec"]
    rr = np.arange(n)
    pl, nP = ctx["pl"], ctx["nP"]
    folds = ps["fold"].to_numpy()
    pid = ps["passer_id"].to_numpy()
    ua = np.unique(pid, return_inverse=True)[1]
    nA = ua.max() + 1
    grid = list(P.STEP5_V7_O3_PEN_GRID.value)
    EV = d["EV"]["main"]
    sdE = ctx["pooled_sd"](EV, M)
    specs, cache = [], O3_CACHE
    for v in variants:
        form = "sd" if v == "O3sd" else "var"
        if form not in cache:
            Rk = e["Var"] if form == "var" else np.sqrt(e["Var"])
            sdR = ctx["pooled_sd"](Rk, M)
            Z = np.stack([np.log(np.where(M, d["pi"], 1.0)), EV / sdE, Rk / sdR], -1)
            Z = np.where(M[..., None], Z, 0.0)
            mod = O3Model(Z, M)
            g0 = np.array([1.0, 0.0, 0.0])  # start: pi as is, no value / risk term
            t0 = time.perf_counter()
            prof = {pen: mod.oof_ll(ci, ua, nA, pen, folds, g0) for pen in grid}
            best = max(prof, key=prof.get)
            edge = edge_check(ctx, f"O3 ({form}) penalty, OOF log-lik profile "
                                   f"{ {f'{k:.3g}': round(x, 2) for k, x in prof.items()} }", grid, best)
            log(f"O3 ({form}) penalty profile in {time.perf_counter() - t0:.1f} s")
            ctx["learned"].append({"name": f"STEP5_V7_LEARNED_O3_{form}_pen", "tag": "LEARNED", "value": best,
                                   "why": f"OOF match-fold choice log-lik over STEP5_V7_O3_PEN_GRID; at edge {edge}"})
            cache[form] = (mod, best, sdR)
        mod, best, sdR = cache[form]
        ib = grid.index(best)
        if v in ("O3pen-", "O3pen+"):
            j = ib - 1 if v == "O3pen-" else ib + 1
            if not 0 <= j < len(grid):
                log(f"{v}: no adjacent grid point (pen* at the edge): spec skipped")
                continue
            pen = grid[j]
        else:
            pen = best
        # real full-sample fit on the player set: population reference, centring, appetite output
        sel = pl >= 0
        real = mod.fit(sel, ci, np.ones(n), np.where(sel, pl, 0), nP, pen, np.array([1.0, 0.0, 0.0]), cov=True)
        g = real["g"]
        log(f"{v}: real fit pen {pen:.3g}, theta {g[0]:.4f}, mu1 {g[1]:.4f}, mu2 {g[2]:.4f}, converged {real['ok']}")
        ctx["learned"].append({"name": f"STEP5_V7_LEARNED_{v}_population", "tag": "LEARNED",
                               "value": tuple(np.round(g, 5)), "why": "(theta, mu1, mu2) real full fit, player set"})
        mu1 = g[1]
        ref = softmax_m(g[0] * mod.Z[..., 0] + g[1] * mod.Z[..., 1] + g[2] * mod.Z[..., 2], M)
        if v == "O3":  # appetite output (v7.0 O3; v7.4 decision b)
            b = g[1:] + real["D"]
            se = np.sqrt(real["var_b"])
            z = _z()
            lo1 = b[:, 0] - z * se[:, 0]
            lam = np.where(lo1 > 0, -(b[:, 1] / sdR) / (b[:, 0] / sdE), np.nan)
            Epi_l = (d["pi"] * d["ell"]).sum(1)
            xr = pd.Series(d["ell"][rr, ci] - Epi_l)[sel].groupby(pl[sel]).mean().reindex(range(nP))
            pset = np.unique(pid[sel])
            pd.DataFrame({"passer_id": pset, "n_passes": real["n"], "b1_quality_std": b[:, 0], "se_b1": se[:, 0],
                          "quality_centred": b[:, 0] - mu1, "b2_appetite_std": b[:, 1], "se_b2": se[:, 1],
                          "lambda_EV_per_risk": lam, "excess_risk_raw": xr.to_numpy()}).to_csv(
                ctx["out"] / f"{ctx['tag']}_o3_appetite{ctx['sfx']}.csv", index=False)

        def hook(d_, c, w, unit, half, nU, halves=True, mod=mod, pen=pen, g=g, mu1=mu1):
            def q(sel_):
                if not sel_.any():
                    return np.full(nU, np.nan)
                f = mod.fit(sel_, c, w, np.where(sel_, unit, 0), nU, pen, g)
                if not f["ok"]:
                    hook.nonconv += 1
                    if hook.nonconv <= 5:
                        ctx["log"](f"{v}: refit NOT converged (count {hook.nonconv}; it {f['it']}; "
                                   f"line-search fail (it, step, dL) {getattr(mod, 'last_fail', None)})")
                return np.where(f["n"] > 0, f["g"][1] + f["D"][:, 0] - mu1, np.nan)
            base = (unit >= 0) & (w > 0)
            full = q(base)
            if not halves:
                return full, None
            return full, np.stack([q(base & (half == h)) for h in (0, 1)], 1)
        hook.nonconv = 0
        ctx.setdefault("o3_hooks", {})[v] = hook
        nanp = lambda d_, c: np.full(len(c), np.nan)  # noqa: E731  (player-level score: pass_score is not used)
        specs.append(ScoreSpec(v, nanp, lambda d_, ref=ref: ref, f"o3pop_{v}", "O3" if v == "O3" else "",
                               "rank" if v == "O3" else "info", player_score=hook))
    return specs


def _z():
    from scipy.stats import norm
    return float(norm.ppf((1 + P.STEP5_CI_LEVEL.value) / 2))


# ============================================================================ build
def build(d, ctx):
    global P_CACHE
    P_CACHE = ctx["out"] / "cache"
    ctx.setdefault("learned", [])
    want = list(ctx.get("options") or P.STEP5_V7_V74_OPTIONS.value)
    known = set(P.STEP5_V7_V74_OPTIONS.value) | set(P.STEP5_V7_V74_SENS_SPECS.value)
    assert set(want) <= known, f"unknown option specs {set(want) - known}"
    e = extra(d)
    ctx["log"](f"options: {want}; EV components reproduce EV_ev (max err {e['rep_err']:.1e})")
    sp = []
    for o in want:
        t0 = time.perf_counter()
        if o in ("O1", "O1geo"):
            sp.append(o1_spec(d, ctx, e, o == "O1geo"))
        elif o in ("O4", "O4plain"):
            sp.append(o4_spec(d, ctx, e, o == "O4plain"))
        elif o in ("O5", "O5knots"):
            sp.append(o5_spec(d, ctx, o == "O5knots"))
        elif o.startswith("O3"):
            sp += o3_specs(d, ctx, e, [o])
        ctx["log"](f"built {o} in {time.perf_counter() - t0:.1f} s")
    return sp
