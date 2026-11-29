"""Step 5 v11: does risk pay? Population calibration of the model's risk premium against real outcomes.
Pre-registration: outputs/step5_gate.md v11.0 (FROZEN 22-10-2026). Constants STEP5_V11_* in params.py.

  Arms   T = 1 iff logit P_c < E_pi[logit P] (riskier than D's reference expects); R_i / S_i = riskier / safer options.
  e      propensity Pr(T = 1 | x) = sum_{R_i} pi'_ij, pi' = O1 behaviour clogit (log pi, logit P), OOF by match fold.
  A      (principal) AIPW with the model EV as outcome model, Hajek per arm:
           tau_model = mean(mu1 - mu0), delta = sum w1 u / sum w1 - sum w0 u / sum w0, u = Y - EV_c,
           tau_real = tau_model + delta.  Overlap: Crump et al. (2009) trimming (alpha LEARNED); sens none / overlap w.
  B      (sensitivity) OLS u = a + c r + gamma'S (S = STEP5_V2_SITUATION + Y_pre); delta_B = c (mean r|T1 - mean r|T0).
  Placebo Y_pre = SkillCorner net EPV at the passer's own state (model counterpart 0).
  v11.1  (amendment, before any full run) shots co-principal: xG-weighted shots in the ALT windows (W = 30 s vs
         EV_alt_sens, W = 5 s vs EV_alt), windows by intersection-union; combined EPV + shots verdict
         (STEP5_V11_COMBINED_RULE) -> outputs/step5_v11_verdict_combined.csv; value-model-free shots check.
  Inference: match bootstrap through per-match sufficient statistics (paired across every configuration), percentile
  CI + BCa (leave-one-match-out jackknife). Power: MDE = (z_CL + z_power) SD_boot(delta).
Usage
  python pipeline/step5_v11_riskpays.py                     full run (B = STEP5_BOOT_B), outputs <OUTPUT_DIR>/step5_v11_*
  python pipeline/step5_v11_riskpays.py --matches 3 --B 50  pretest (timing / plumbing only; tag _pretest)
Reads the final chain: the battery inputs (step5_v7_battery.load, so the reference pi is pi' under PI_CTX), the step 4
ALT files of both windows (altfit --altw main and sens) and step5_v74_constants.csv (the O1 reproduction check).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR
import step5_v7_battery as BT  # load, clogit, pooled_sd: the v7 machinery, unchanged
from step5_v7_options import softmax_m

CACHE, OUT = OUTPUT_DIR / "cache", OUTPUT_DIR
KEYS = ["match_id", "event_id"]
KP = KEYS + ["player_id"]
T0 = time.perf_counter()
CL = P.STEP5_CI_LEVEL.value


def log(m):
    print(f"[{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


# ============================================================================ data
def fit_pi1(d):
    """O1 pi' exactly as step5_v7_options.o1_spec (non-geo): clogit on (log pi, logit P), OOF by match fold."""
    M, ci, n = d["M"], d["ci"], d["n"]
    Z = np.stack([np.log(np.where(M, d["pi"], 1.0)), d["ell"]], -1)
    sd = np.array([BT.pooled_sd(Z[..., j], M) for j in range(Z.shape[-1])])
    Z = np.where(M[..., None], Z / sd, 0.0)
    off = np.zeros(M.shape)
    folds = d["ps"]["fold"].to_numpy()
    pi1 = np.zeros(M.shape)
    coefs = []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        b, se, ok = BT.clogit(Z[tr], off[tr], M[tr], ci[tr])
        assert ok, f"pi' clogit not converged in fold {f}"
        pi1[te] = softmax_m(Z[te] @ b, M[te])
        coefs.append({"name": f"STEP5_V11_LEARNED_pi1_coef_fold{f}", "tag": "LEARNED", "value": tuple(np.round(b / sd, 5)),
                      "why": "O1 pi' clogit (log_pi, logitP), OOF by match fold"})
    rr = np.arange(n)
    ll = float(np.mean(np.log(pi1[rr, ci])))
    c74 = pd.read_csv(OUT / "step5_v74_constants.csv")
    ref = c74.loc[c74["name"] == "STEP5_V7_DIAG_O1_oof_ll", "value"].iloc[0]
    ref = float(str(ref).replace("np.float64(", "").replace(")", "").strip("()").split(",")[0])
    err = abs(ll - ref)
    log(f"pi' OOF mean log-lik {ll:.8f} vs v7.4 {ref:.8f}: |diff| {err:.2e}")
    assert err < P.STEP5_V11_REPRO_TOL.value, "pi' does not reproduce v7.4 O1"
    return pi1, coefs, err


def option_col(d, f, col):
    o = pd.read_parquet(CACHE / "step5v5_option_outputs.parquet", columns=KP)
    v = pd.read_parquet(CACHE / f, columns=KP + [col])
    v["event_id"] = v["event_id"].astype(o["event_id"].dtype)
    o = o.merge(v, on=KP, how="left", validate="one_to_one")
    X = o[col].to_numpy(float).reshape(d["n"], d["K"])
    assert np.isfinite(X[d["M"]]).all(), f"{col} has NaN inside the option set"
    return np.where(d["M"], X, 0.0)


def outcomes(d):
    """pass-level outcomes in battery pass order (v11.0 2 and 4)."""
    ps = d["ps"]
    sit = list(P.STEP5_V2_SITUATION.value)
    pp = pd.read_parquet(CACHE / "step5v5_pass_outputs.parquet", columns=KEYS + ["frame_start"] + sit)
    assert (pp[KEYS].to_numpy() == ps[KEYS].to_numpy()).all(), "pass order mismatch"
    nx = pd.read_parquet(CACHE / "step3v5_next_possession.parquet",
                         columns=KEYS + ["n1_player", "n1_frame", "n1_same_team"])
    ar = pd.read_parquet(CACHE / f"step4_alt_real_W{P.STEP4_ALT_W_SENS.value}.parquet",
                         columns=KEYS + ["frame", "player_id", "y"])
    at = pd.read_parquet(CACHE / "step4_alt_targets.parquet",
                         columns=["match_id", "frame", "player_id", "y_5", "y_30", "g_30"])
    ar_ = ar.merge(at, on=["match_id", "frame", "player_id"], how="left", validate="one_to_one")
    q = pp[KEYS + ["frame_start"]].merge(nx, on=KEYS, how="left", validate="one_to_one")
    has = q["n1_player"].notna() & q["n1_frame"].notna()
    q["n1_player"] = q["n1_player"].fillna(-1).astype("int64")
    q["n1_frame"] = q["n1_frame"].fillna(-1).astype("int64")
    nxt = ar_.rename(columns={"frame": "n1_frame", "player_id": "n1_player", "event_id": "ev_next"})
    q = q.merge(nxt.drop(columns=["ev_next"]), on=["match_id", "n1_frame", "n1_player"], how="left", validate="many_to_one")
    assert len(q) == d["n"]
    st = q["n1_same_team"]
    s = np.where(has & st.notna(), np.where(st.astype("boolean").fillna(False).to_numpy(bool), 1.0, -1.0), np.nan)
    Y = {"sc_next": s * q["y"].to_numpy(float), "real_ev": ps["real_ev"].to_numpy(float),
         "yW30_next": s * q["y_30"].to_numpy(float), "yW5_next": s * q["y_5"].to_numpy(float),
         "gW30_next": s * q["g_30"].to_numpy(float), "loss_next": np.where(np.isfinite(s), (s < 0).astype(float), np.nan)}
    pre = pp[KEYS + ["frame_start"]].merge(ar[KEYS + ["frame", "y"]], on=KEYS, how="left", validate="one_to_one")
    Y["sc_pre"] = pre["y"].to_numpy(float)
    chk = {"next possession found": float(has.mean()),
           "next state joined to a step 4 real state with SC EPV": float(np.isfinite(Y["sc_next"]).mean()),
           "y_30 available at next state": float(np.isfinite(Y["yW30_next"]).mean()),
           "placebo state found (pass event in step 4 real states)": float(np.isfinite(Y["sc_pre"]).mean()),
           "placebo state frame == pass frame_start": float((pre["frame"] == pre["frame_start"]).mean())}
    for k, v in chk.items():
        log(f"check: {k}: {v:.4f}")
    S = pp[sit].to_numpy(float)
    hl = pd.read_parquet(CACHE / "step4_v3_real.parquet", columns=["match_id", "half_len"]).groupby("match_id")["half_len"].median()
    tx = ps["match_id"].map(hl).map(lambda h: P.third_x(2 * h)).to_numpy(float)
    bx = ps["ball_x_ctx"].to_numpy(float)
    third = np.where(bx < -tx, "defensive", np.where(bx > tx, "attacking", "middle"))
    third[~np.isfinite(bx) | ~np.isfinite(tx)] = "unknown"
    return Y, S, third, chk


# ============================================================================ estimators
def crump_alpha(e):
    """Crump, Hotz, Imbens & Mitnik (2009) optimal overlap: keep e in [alpha, 1 - alpha]."""
    g = 1.0 / (e * (1 - e))
    if g.max() <= 2 * g.mean():
        return 0.0
    gs = np.sort(g)
    cm = np.cumsum(gs) / np.arange(1, len(gs) + 1)
    k = int(np.argmax(gs >= 2 * cm))  # first sorted g with g >= 2 E[g | g <= g]
    gam = 2 * cm[k]
    return float(0.5 - np.sqrt(max(0.25 - 1.0 / gam, 0.0)))


def arms(d, ref, beh, EVs):
    """T, propensity e and arm means mu1/mu0 of each EV in EVs under behaviour beh, threshold E_ref[logit P]."""
    M, ell, rr, ci = d["M"], d["ell"], np.arange(d["n"]), d["ci"]
    thr = (ref * ell).sum(1)
    R = M & (ell < thr[:, None])
    S_ = M & ~R
    T = (ell[rr, ci] < thr).astype(float)
    e = (beh * R).sum(1)
    mus = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, E in EVs.items():
            mus[k] = ((beh * R * E).sum(1) / e, (beh * S_ * E).sum(1) / (1 - e))
    r = thr - ell[rr, ci]
    return T, e, mus, r


def match_sums(match, cols):
    """per-match sums of the pass-level columns (n_match x n_cols); NaN rows contribute 0 (they carry h = 0)."""
    u, inv = np.unique(match, return_inverse=True)
    X = np.nan_to_num(np.stack(cols, 1))
    out = np.zeros((len(u), X.shape[1]))
    np.add.at(out, inv, X)
    return out


def aipw_cols(h, T, e, Y, EVc, mu1, mu0):
    ok = np.isfinite(Y) & np.isfinite(EVc) & np.isfinite(mu1) & np.isfinite(mu0) & (h > 0)
    h = np.where(ok, h, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        w1, w0 = np.where(ok, h * T / e, 0.0), np.where(ok, h * (1 - T) / (1 - e), 0.0)
    u = np.where(ok, Y - EVc, 0.0)
    dm = np.where(ok, mu1 - mu0, 0.0)
    return [h * dm, h, w1 * u, w1, w0 * u, w0, w1 * np.where(ok, Y, 0), w0 * np.where(ok, Y, 0),
            T * ok, (1 - T) * ok, T * u, (1 - T) * u, w1 ** 2, w0 ** 2], int(ok.sum())


def aipw_stats(Sm):
    """Sm (..., 14) sums -> tau_model, delta, tau_real, naive (unweighted residual difference), ess1, ess0."""
    a = lambda j: Sm[..., j]  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        tm = a(0) / a(1)
        dl = a(2) / a(3) - a(4) / a(5)
        nv = a(10) / a(8) - a(11) / a(9)
        e1, e0 = a(3) ** 2 / a(12), a(5) ** 2 / a(13)
    return np.stack([tm, dl, tm + dl, nv, e1, e0], -1)


AIPW_NAMES = ["tau_model", "delta", "tau_real", "naive_resid_diff", "ess_T1", "ess_T0"]


def ols_cols(ok, X, y):
    X = np.where(ok[:, None], X, 0.0)
    y = np.where(ok, y, 0.0)
    p = X.shape[1]
    XtX = (X[:, :, None] * X[:, None, :]).reshape(len(y), p * p)
    return [XtX[:, j] for j in range(p * p)] + [(X * y[:, None])[:, j] for j in range(p)]


def ols_solve(Sm, p):
    A = Sm[..., :p * p].reshape(Sm.shape[:-1] + (p, p))
    b = Sm[..., p * p:p * p + p]
    out = np.full(Sm.shape[:-1] + (p,), np.nan)
    flat_A, flat_b, flat_o = A.reshape(-1, p, p), b.reshape(-1, p), out.reshape(-1, p)
    for i in range(len(flat_A)):
        try:
            flat_o[i] = np.linalg.solve(flat_A[i], flat_b[i])
        except np.linalg.LinAlgError:
            pass
    return flat_o.reshape(out.shape)


def boot_eval(Sm, fn, C, jk_sets):
    """estimate, bootstrap replicates (counts matrix C, B x n_match) and jackknife (leave one match out)."""
    est = fn(Sm.sum(0))
    reps = fn(C @ Sm)
    tot = Sm.sum(0)
    jk = np.stack([fn(tot - Sm[k]) for k in jk_sets])
    return est, reps, jk


def ci_rows(est, reps, jk, names, base):
    rows = []
    a = (1 - CL) / 2
    for j, nm in enumerate(names):
        th, bt, jj = est[j], reps[:, j], jk[:, j]
        bt_ = bt[np.isfinite(bt)]
        lo, hi = (np.quantile(bt_, [a, 1 - a]) if len(bt_) > 10 else (np.nan, np.nan))
        blo = bhi = np.nan
        if len(bt_) > 10 and np.isfinite(th):
            prop = np.clip((np.sum(bt_ < th) + 0.5 * np.sum(bt_ == th)) / len(bt_), 1 / (len(bt_) + 1), len(bt_) / (len(bt_) + 1))
            z0 = norm.ppf(prop)
            dj = jj.mean() - jj
            den = 6 * np.sum(dj ** 2) ** 1.5
            acc = np.sum(dj ** 3) / den if den > 0 else 0.0
            za = norm.ppf([a, 1 - a])
            blo, bhi = np.quantile(bt_, norm.cdf(z0 + (z0 + za) / (1 - acc * (z0 + za))))
        rows.append(dict(base, stat=nm, est=float(th), lo=float(lo), hi=float(hi), bca_lo=float(blo), bca_hi=float(bhi),
                         se_boot=float(np.std(bt_, ddof=1)) if len(bt_) > 1 else np.nan))
    return rows


# ============================================================================ main
def main(nmatch, B, tag):
    d = BT.load()
    pi1, coefs, rep_err = fit_pi1(d)
    Y, S, third, chk = outcomes(d)
    M, rr, ci = d["M"], np.arange(d["n"]), d["ci"]
    EVs = {"EV_ev": d["EV"]["main"], "EV_alt": d["EV"]["alt"],
           "EV_alt_sens": option_col(d, P.STEP5_V6_FINAL_PQ.value, "EV_alt_sens"),
           "one_minus_P": np.where(M, 1 - d["P"], 0.0), "zero": np.zeros(M.shape)}
    match = d["ps"]["match_id"].to_numpy()
    sel = np.ones(d["n"], bool)
    if nmatch:
        keep = pd.unique(match)[:nmatch]
        sel = np.isin(match, keep)
        log(f"PRETEST: {nmatch} matches, {int(sel.sum())} passes (timing / plumbing only; no result is reported)")
    umatch = np.unique(match[sel])
    nm_ = len(umatch)
    rng = np.random.default_rng(P.STEP5_V7_SEED.value)
    C = np.stack([np.bincount(rng.integers(0, nm_, nm_), minlength=nm_) for _ in range(B)]).astype(float)
    jk_sets = range(nm_)
    zc = norm.ppf(1 - (1 - CL) / 2)

    configs = {"main": (d["pi"], pi1), "prop_pi": (d["pi"], d["pi"]), "treat_pi1mean": (pi1, pi1)}
    rows, overlap, balance, learned = [], [], [], list(coefs)
    learned.append({"name": "STEP5_V11_CHECK_pi1_repro_err", "tag": "LEARNED", "value": rep_err, "why": "|OOF ll - v7.4|"})
    perpass = None
    outs = tuple(P.STEP5_V11_OUTCOMES.value) + tuple(P.STEP5_V11_SHOTS_FREE.value)  # v11.1: + value-model-free shots
    co_roles = {r for _, rs in P.STEP5_V11_COPRIMARY.value for r in rs}  # v11.1: every component in every config
    for cname, (ref, beh) in configs.items():
        T, e, mus, r = arms(d, ref, beh, EVs)
        val = sel & (e > 0) & (e < 1)
        alpha = crump_alpha(e[val])
        kept = val & (e >= alpha) & (e <= 1 - alpha)
        learned.append({"name": f"STEP5_V11_LEARNED_crump_alpha_{cname}", "tag": "LEARNED", "value": alpha,
                        "why": "Crump et al. 2009 optimal overlap threshold"})
        log(f"[{cname}] T=1 share {T[sel].mean():.3f}; e valid {val.sum()}/{sel.sum()}; alpha {alpha:.4f}; "
            f"kept {kept.sum()}")
        for arm in (0, 1):
            m_ = val & (T == arm)
            qs = np.quantile(e[m_], [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]) if m_.any() else [np.nan] * 9
            mk = kept & (T == arm)
            miss = {f"share_Y_missing_{yc}": float(np.mean(~np.isfinite(Y[yc][mk]))) if mk.any() else np.nan
                    for yc in ("sc_next", "real_ev", "yW30_next", "sc_pre")}
            overlap.append(dict(config=cname, arm=arm, n=int(m_.sum()), n_kept=int(mk.sum()),
                                alpha=alpha, **miss, **{f"e_q{q}": v for q, v in zip([0, 1, 5, 25, 50, 75, 95, 99, 100], qs)}))
        wsets = {"trim": kept.astype(float), "none": val.astype(float), "overlap": np.where(val, e * (1 - e), 0.0)}
        if cname != "main":
            wsets = {"trim": wsets["trim"]}
        # balance (full sample, descriptive): weighted SMD of the situation variables and Y_pre
        for wn, h in wsets.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                w1, w0 = h * T / e, h * (1 - T) / (1 - e)
            for j, nmv in enumerate(list(P.STEP5_V2_SITUATION.value) + ["Y_pre"]):
                x = S[:, j] if j < S.shape[1] else Y["sc_pre"]
                ok = np.isfinite(x) & (h > 0)
                sd = np.sqrt((np.var(x[ok & (T == 1)]) + np.var(x[ok & (T == 0)])) / 2)
                m1 = np.sum(np.where(ok, w1 * x, 0)) / np.sum(np.where(ok, w1, 0))
                m0 = np.sum(np.where(ok, w0 * x, 0)) / np.sum(np.where(ok, w0, 0))
                raw = (x[ok & (T == 1)].mean() - x[ok & (T == 0)].mean()) / sd
                balance.append(dict(config=cname, weights=wn, var=nmv, smd_raw=raw, smd_weighted=(m1 - m0) / sd))
        for wn, h in wsets.items():
            todo = outs if (cname == "main" and wn == "trim") else [o for o in outs if o[0] in co_roles]
            for role, ycol, evcol in todo:
                ev = EVs[evcol or "zero"]
                mu1, mu0 = mus[evcol or "zero"]
                cols, n_ok = aipw_cols(h, T, e, Y[ycol], ev[rr, ci], mu1, mu0)
                Sm = match_sums(match[sel], [c[sel] for c in cols])
                est, reps, jk = boot_eval(Sm, aipw_stats, C, jk_sets)
                base = dict(config=cname, weights=wn, outcome=role, Y=ycol, EV=evcol, method="A", n=n_ok)
                rr_ = ci_rows(est, reps, jk, AIPW_NAMES, base)
                se = rr_[1]["se_boot"]
                for pw in (P.STEP5_V11_POWER.value, P.STEP5_V11_POWER_SENS.value):
                    rr_.append(dict(base, stat=f"MDE{int(pw * 100)}", est=(zc + norm.ppf(pw)) * se))
                rows += rr_
                if role in ("main", "mech_loss") and wn == "trim" and cname == "main":  # by third, descriptive
                    for z in ("defensive", "middle", "attacking"):
                        hz = np.where(third == z, h, 0.0)
                        cz, nz = aipw_cols(hz, T, e, Y[ycol], ev[rr, ci], mu1, mu0)
                        Sz = match_sums(match[sel], [c[sel] for c in cz])
                        rows += ci_rows(*boot_eval(Sz, aipw_stats, C, jk_sets), AIPW_NAMES[:3],
                                        dict(base, outcome=f"{role}|{z}", n=nz))
            # placebo (Hajek IPW arm difference of Y_pre; model counterpart 0)
            z0 = np.zeros(d["n"])
            cols, n_ok = aipw_cols(h, T, e, Y["sc_pre"], z0, z0, z0)
            Sm = match_sums(match[sel], [c[sel] for c in cols])
            rows += ci_rows(*boot_eval(Sm, aipw_stats, C, jk_sets), ["tau_model", "delta"],
                            dict(config=cname, weights=wn, outcome="placebo", Y="sc_pre", EV=None, method="A", n=n_ok))
        # method B (main weighting set only: the trimmed population)
        h = kept
        for role, ycol, evcol in [o for o in outs if o[2] is not None and o[0] != "mech_loss"]:
            if cname != "main" and role not in co_roles:  # v11.1: B also for the shots components (placebo rule)
                continue
            u = Y[ycol] - EVs[evcol][rr, ci]
            Ssd = np.nanstd(S[kept], 0)
            X = np.column_stack([np.ones(d["n"]), r, (S - np.nanmean(S[kept], 0)) / Ssd, Y["sc_pre"]])
            ok = h & np.isfinite(u) & np.isfinite(X).all(1)
            p = X.shape[1]
            cols = ols_cols(ok, X, u) + [T * ok * r, T * ok, (1 - T) * ok * r, (1 - T) * ok]
            Sm = match_sums(match[sel], [c[sel] for c in cols])

            def fnB(s, p=p):
                b = ols_solve(s[..., :p * p + p], p)
                with np.errstate(invalid="ignore", divide="ignore"):
                    dr = s[..., -4] / s[..., -3] - s[..., -2] / s[..., -1]
                return np.stack([b[..., 1], b[..., 1] * dr], -1)
            rows += ci_rows(*boot_eval(Sm, fnB, C, jk_sets), ["c_slope_r", "delta_B"],
                            dict(config=cname, weights="trim", outcome=role, Y=ycol, EV=evcol, method="B", n=int(ok.sum())))
            # calibration slope by arm (descriptive)
            if cname == "main":
                Xc = np.column_stack([np.ones(d["n"]), EVs[evcol][rr, ci]])
                okc = h & np.isfinite(Y[ycol])
                cols = ols_cols(okc & (T == 1), Xc, Y[ycol]) + ols_cols(okc & (T == 0), Xc, Y[ycol])
                Sm = match_sums(match[sel], [c[sel] for c in cols])

                def fnC(s):
                    b1, b0 = ols_solve(s[..., :6], 2), ols_solve(s[..., 6:], 2)
                    return np.stack([b1[..., 0], b1[..., 1], b0[..., 0], b0[..., 1], b1[..., 1] - b0[..., 1],
                                     b1[..., 0] - b0[..., 0]], -1)
                rows += ci_rows(*boot_eval(Sm, fnC, C, jk_sets), ["a_T1", "b_T1", "a_T0", "b_T0", "b1_minus_b0",
                                                                      "a1_minus_a0"],
                                dict(config=cname, weights="trim", outcome=role, Y=ycol, EV=evcol, method="calib",
                                     n=int(okc.sum())))
        if cname == "main":
            # plumbing checks (v11.0 4): Y := EV_c gives delta = 0 exactly; a negative risk tilt gives delta < 0
            evc = EVs["EV_ev"][rr, ci]
            mu1, mu0 = mus["EV_ev"]
            cols, _ = aipw_cols(kept.astype(float), T, e, evc, evc, mu1, mu0)
            Sm = match_sums(match[sel], [c[sel] for c in cols])
            est, reps, _ = boot_eval(Sm, aipw_stats, C, jk_sets)
            chk["plumbing: |delta| with Y = EV_c, full + max over replicates"] = float(max(abs(est[1]), np.nanmax(np.abs(reps[:, 1]))))
            rs = (r - np.nanmean(r[kept])) / np.nanstd(r[kept])
            k_ = P.STEP5_V11_SYNTH_K.value * np.nanstd(evc[kept])
            cols, _ = aipw_cols(kept.astype(float), T, e, evc + k_ * rs, evc, mu1, mu0)
            est = aipw_stats(match_sums(match[sel], [c[sel] for c in cols]).sum(0))
            chk[f"plumbing: delta with Y = EV_c + k sd(EV_c) r_std, k = {P.STEP5_V11_SYNTH_K.value} (must be < 0)"] = float(est[1])
            u = Y["sc_next"] - evc
            perpass = pd.DataFrame({"match_id": match, "event_id": d["ps"]["event_id"], "passer_id": d["ps"]["passer_id"],
                                    "T": T, "e": e, "kept": kept, "r": r, "Y_main": Y["sc_next"], "EV_c": evc, "u_main": u,
                                    "Y_pre": Y["sc_pre"], "third": third})[sel]
    for k, v in chk.items():
        log(f"check: {k}: {v:.3g}")
    assert chk["plumbing: |delta| with Y = EV_c, full + max over replicates"] < 1e-12, "plumbing check failed"
    assert list(chk.values())[-1] < 0, "synthetic negative tilt not detected"
    res = pd.DataFrame(rows)
    verdict = decide(res)
    sfx = f"_{tag}" if tag else ""
    res.to_csv(OUT / f"step5_v11_results{sfx}.csv", index=False)
    pd.DataFrame(overlap).to_csv(OUT / f"step5_v11_overlap{sfx}.csv", index=False)
    pd.DataFrame(balance).to_csv(OUT / f"step5_v11_balance{sfx}.csv", index=False)
    pd.DataFrame([{"check": k, "value": v} for k, v in chk.items()]).to_csv(OUT / f"step5_v11_checks{sfx}.csv", index=False)
    pd.DataFrame(verdict).to_csv(OUT / f"step5_v11_verdict{sfx}.csv", index=False)
    comb = decide_combined(res)
    comb.to_csv(OUT / f"step5_v11_verdict_combined{sfx}.csv", index=False)
    perpass.to_csv(OUT / f"step5_v11_perpass{sfx}.csv", index=False)
    k_an = P.STEP5_V11_N_ANIM.value
    pk = perpass[perpass["kept"] & perpass["u_main"].notna()].assign(au=lambda x: x["u_main"].abs())
    rng2 = np.random.default_rng(P.STEP5_V7_SEED.value)
    pk = pk.assign(tie=rng2.random(len(pk)))
    cases = pd.concat([pk[pk["T"] == a].sort_values(["au", "tie"], ascending=False).head(k_an) for a in (1, 0)])
    cases.to_csv(OUT / f"step5_v11_anim_cases{sfx}.csv", index=False)
    const = [{"name": n_, "tag": getattr(P, n_).tag, "value": getattr(P, n_).value, "why": getattr(P, n_).why}
             for n_ in dir(P) if n_.startswith("STEP5_V11_")] + learned
    pd.DataFrame(const).to_csv(OUT / f"step5_v11_constants{sfx}.csv", index=False)
    log(f"wrote {OUT}/step5_v11_*{sfx}.csv; B = {B}, matches = {nm_}")
    if not tag:
        log("verdict:\n" + pd.DataFrame(verdict).to_string(index=False))
        log("combined verdict (v11.1):\n" + comb[["config", "weights", "verdict", "reason"]].to_string(index=False))
    else:
        log(f"combined verdict table: {comb.shape[0]} rows x {comb.shape[1]} columns (pretest: values not reported)")


def decide(res):
    """v11.0 6, applied per (config, weights, outcome) with an EV counterpart; main row = main/trim/main."""
    out = []
    pl = res[(res.outcome == "placebo") & (res.stat == "delta")].set_index(["config", "weights"])
    for (cf, wn, oc), g in res[(res.method == "A") & res.EV.notna() & ~res.outcome.str.contains(r"\|")].groupby(
            ["config", "weights", "outcome"]):
        s = g.set_index("stat")
        tm, dl, tr = s.loc["tau_model"], s.loc["delta"], s.loc["tau_real"]
        mde = s.loc["MDE80", "est"]
        powered = bool(mde <= abs(tm["est"]))
        if tm["lo"] <= 0 <= tm["hi"]:
            v = "moot"
        elif dl["hi"] < 0:
            v = "H_inflat (" + ("no real premium" if tr["hi"] <= 0 else "real but smaller" if tr["lo"] > 0 else
                                "real premium undetermined") + ")"
        elif dl["lo"] > 0:
            v = "H_extra"
        elif tr["lo"] > 0 and powered:
            v = "H_real"
        else:
            v = "inconclusive"
        p_ = pl.loc[(cf, wn)] if (cf, wn) in pl.index else None
        conf = bool(p_ is not None and not (p_["lo"] <= 0 <= p_["hi"]))
        out.append(dict(config=cf, weights=wn, outcome=oc, verdict=v, placebo_excludes_0=conf, powered=powered,
                        MDE80=mde, tau_model=tm["est"], delta=dl["est"], delta_lo=dl["lo"], delta_hi=dl["hi"],
                        tau_real=tr["est"], tau_real_lo=tr["lo"], tau_real_hi=tr["hi"]))
    return out


def _component(res, cf, wn, role, conf):
    """v11.1 2: category of one (config, weights, role) method A result; placebo rule of v11.0 4 via method B."""
    g = res[(res.config == cf) & (res.weights == wn) & (res.outcome == role) & (res.method == "A")]
    if g.empty:
        return None
    s = g.set_index("stat")
    tm, dl, tr = s.loc["tau_model"], s.loc["delta"], s.loc["tau_real"]
    mde, mde90 = float(s.loc["MDE80", "est"]), float(s.loc["MDE90", "est"])
    powered = bool(mde <= abs(tm["est"]))
    if tm["lo"] <= 0 <= tm["hi"]:
        cat = "MOOT"
    elif dl["hi"] < 0:
        cat = "REJECT_DOWN"
    elif dl["lo"] > 0:
        cat = "REJECT_UP"
    elif tr["lo"] > 0:
        cat = "SUPPORT" if powered else "SUPPORT_UNPOWERED"
    else:
        cat = "UNDETERMINED"
    b_cat = None
    if conf and cat != "MOOT":  # placebo excludes 0: keep A only if B gives the same direction
        b = res[(res.config == cf) & (res.weights == "trim") & (res.outcome == role) & (res.method == "B")
                & (res.stat == "delta_B")]
        dir_ = lambda c: c if c in ("REJECT_DOWN", "REJECT_UP") else "NONREJ"  # noqa: E731
        if not b.empty:
            b_ = b.iloc[0]
            b_cat = "REJECT_DOWN" if b_["hi"] < 0 else "REJECT_UP" if b_["lo"] > 0 else "NONREJ"
        if b_cat is None or b_cat != dir_(cat):
            cat = "CONFOUNDED"
    with np.errstate(invalid="ignore", divide="ignore"):
        kappa = tr["est"] / tm["est"] if not (tm["lo"] <= 0 <= tm["hi"]) else np.nan
    return dict(cat=cat, B_dir=b_cat, tau_model=tm["est"], tau_model_lo=tm["lo"], tau_model_hi=tm["hi"],
                delta=dl["est"], delta_lo=dl["lo"], delta_hi=dl["hi"], tau_real=tr["est"], tau_real_lo=tr["lo"],
                tau_real_hi=tr["hi"], MDE80=mde, MDE90=mde90, powered=powered, kappa=kappa, n=int(g["n"].iloc[0]))


def _shots(cats):
    """intersection-union over the two ALT windows (v11.1 2)."""
    if len(set(cats)) == 1:
        return cats[0]
    if "CONFOUNDED" in cats:
        return "CONFOUNDED"
    if "MOOT" in cats:
        return "MOOT"
    if set(cats) <= {"SUPPORT", "SUPPORT_UNPOWERED", "UNDETERMINED"}:
        return "UNDETERMINED" if "UNDETERMINED" in cats else "SUPPORT_UNPOWERED"
    return "WINDOWS_DISAGREE"


def decide_combined(res):
    """v11.1 4: combined EPV + shots verdict per (config, weights); main row = main / trim."""
    comp = dict(P.STEP5_V11_COPRIMARY.value)
    pl = res[(res.outcome == "placebo") & (res.stat == "delta")].set_index(["config", "weights"])
    out = []
    for (cf, wn), _ in res[(res.method == "A") & (res.outcome == comp["EPV"][0])].groupby(["config", "weights"]):
        conf = bool((cf, wn) in pl.index and not (pl.loc[(cf, wn), "lo"] <= 0 <= pl.loc[(cf, wn), "hi"]))
        E = _component(res, cf, wn, comp["EPV"][0], conf)
        W = {r: _component(res, cf, wn, r, conf) for r in comp["shots"]}
        if E is None or any(v is None for v in W.values()):
            continue
        e, s = E["cat"], _shots([W[r]["cat"] for r in comp["shots"]])
        mde_txt = "; ".join(f"{r}: MDE80 {W[r]['MDE80']:.3g} vs |tau_model| {abs(W[r]['tau_model']):.3g}"
                            for r in comp["shots"])
        if e == "MOOT":
            v, why = "moot", "EPV tau_model CI includes 0: the model predicts no population risk premium"
        elif "CONFOUNDED" in (e, s):
            v, why = "NO_CONCLOENT", f"placebo excludes 0 and method B does not confirm (EPV {e}, shots {s})"
        elif {"REJECT_UP", "REJECT_DOWN"} <= {e, s}:
            v, why = "NO_CONCLOENT", f"EPV and shots reject in opposite directions (EPV {e}, shots {s})"
        elif s == "REJECT_DOWN":
            src = dict(tau_real_hi=max(W[r]["tau_real_hi"] for r in comp["shots"]),  # both windows must agree
                       tau_real_lo=min(W[r]["tau_real_lo"] for r in comp["shots"]))
            v = "H_inflat [shots" + (" + EPV]" if e == "REJECT_DOWN" else "]")
            why = f"shots reject the premium downwards in both windows; EPV {e}"
        elif e == "REJECT_DOWN" and s == "SUPPORT":
            v, why = "NO_CONCLOENT", "EPV rejects downwards but shots support the premium with power"
        elif e == "REJECT_DOWN":
            src = E
            v, why = "H_inflat [EPV]", f"EPV rejects the premium downwards; shots {s} (no powered contrary evidence)"
        elif s == "REJECT_UP":
            v, why = "H_extra", f"shots reject upwards in both windows; EPV {e}"
        elif s == "SUPPORT" and e in ("SUPPORT", "SUPPORT_UNPOWERED"):
            v, why = "H_real", f"EPV {e}; shots SUPPORT in both windows ({mde_txt})"
        else:
            v = "NO_CONCLOENT"
            why = {"MOOT": "shots model counterpart (EV_alt) predicts no premium in at least one window",
                   "SUPPORT_UNPOWERED": f"shots not powered ({mde_txt})",
                   "UNDETERMINED": f"shots do not reject but tau_real CI includes 0 or unpowered ({mde_txt})",
                   "WINDOWS_DISAGREE": "the two shot windows give different categories"}.get(s, f"shots {s}")
            if s == "SUPPORT":
                why = ("EPV says risk pays more than the model (circular: cannot confirm)" if e == "REJECT_UP"
                       else "EPV tau_real CI includes 0")
            elif e == "REJECT_UP":
                why += "; EPV REJECT_UP alone cannot confirm (circular)"
        if v.startswith("H_inflat"):
            v += (" (no real premium)" if src["tau_real_hi"] <= 0 else " (real but smaller)" if src["tau_real_lo"] > 0
                  else " (real premium undetermined)")
        row = dict(config=cf, weights=wn, is_main=(cf == "main" and wn == "trim"), verdict=v, reason=why,
                   placebo_excludes_0=conf, EPV_cat=e, shots_cat=s)
        for nm, c in [("EPV", E)] + [(r, W[r]) for r in comp["shots"]]:
            row.update({f"{nm}_{k}": val for k, val in c.items()})
        for role, _, _ in P.STEP5_V11_SHOTS_FREE.value:  # value-model-free check (reported)
            f = res[(res.config == cf) & (res.weights == wn) & (res.outcome == role) & (res.stat == "tau_real")]
            if not f.empty:
                row.update({f"{role}_tau_real": f["est"].iloc[0], f"{role}_lo": f["lo"].iloc[0],
                            f"{role}_hi": f["hi"].iloc[0]})
        m = res[(res.config == cf) & (res.weights == wn) & (res.outcome == "mech_loss") & (res.method == "A")]
        if not m.empty:  # mechanism: real loss-rate contrast vs 1 - P (descriptive)
            ms = m.set_index("stat")
            row.update(mech_tau_model=ms.loc["tau_model", "est"], mech_tau_real=ms.loc["tau_real", "est"],
                       mech_delta=ms.loc["delta", "est"], mech_delta_lo=ms.loc["delta", "lo"],
                       mech_delta_hi=ms.loc["delta", "hi"], mech_MDE80=ms.loc["MDE80", "est"])
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=None, help="pretest: first N matches only")
    ap.add_argument("--B", type=int, default=None, help="bootstrap replicates (default STEP5_BOOT_B)")
    a = ap.parse_args()
    main(a.matches, a.B or P.STEP5_BOOT_B.value, "pretest" if a.matches else "")
