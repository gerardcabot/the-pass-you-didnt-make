"""Execution support: how often would a "no execution support" rule flag pass options? (outputs/exec_support.md 0)
Out-of-fold propensity of attempt (execution geometry only), kernel effective support among attempted passes in the
learned propensity metric, Wilson half-width vs the between-option spread of step 3 p. Does NOT re-run step 5.
Usage: python archive/exec_support.py"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import orient_common as C
from orient_common import P

OUT = C.OUTPUT_DIR
CACHE = C.CACHE
KEYS = ["match_id", "event_id"]
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def _k(d):
    d = d.copy(); d["event_id"] = d["event_id"].astype(str); return d


def load():
    op = _k(pd.read_parquet(CACHE / "step5v5_option_outputs.parquet", columns=KEYS + ["player_id", "is_receiver", "is_option", "offside", "dist", "p"]))
    fv = _k(pd.read_parquet(CACHE / "step5v5_final_option_values.parquet", columns=KEYS + ["player_id", "traj", "P_exec", "EV"]))
    fe = _k(pd.read_parquet(CACHE / "step5v3_feas.parquet", columns=KEYS + ["player_id"] + [c for c in P.EXSUP_FEATURES.value if c.startswith("g_")]))
    av = _k(pd.read_parquet(CACHE / P.STEP5_V3_FEAS_AVAIL_PQ.value, columns=KEYS + ["player_id", "one_touch"]))
    ob = _k(pd.read_parquet(CACHE / "orient_option_behind.parquet", columns=KEYS + ["player_id", "theta_hat", "Ecos", "absSinA", "p_behind_90", "p_behind_135"]))
    oc = _k(pd.read_parquet(CACHE / "orient_passer_contact.parquet", columns=KEYS + ["spd"]))
    ps = _k(pd.read_parquet(CACHE / "step5v5_pass_outputs.parquet", columns=KEYS + ["succ", "fold", "best_player_ev", "chosen_player", "passer_id"]))
    o = op
    for d in (fv, fe, av, ob):
        o = o.merge(d, on=KEYS + ["player_id"], how="left", validate="one_to_one")
    o = o.merge(oc, on=KEYS, how="left", validate="many_to_one").merge(ps, on=KEYS, how="left", validate="many_to_one")
    o["one_touch"] = o.one_touch.fillna(0).astype(float)
    o["Ecos_x_spd"] = o.Ecos * o.spd; o["Ecos_x_Kp"] = o.Ecos * o.g_Kp
    o["log_dist"] = np.log(np.maximum(o.dist, 1e-3))
    o["is_receiver"] = o.is_receiver.astype(bool); o["is_option"] = o.is_option.astype(bool)
    o["M"] = o.is_option | o.is_receiver
    o["is_best"] = o.player_id == o.best_player_ev
    return o


def wilson_hw(p, n, conf):
    z = norm.ppf(0.5 + conf / 2); n = np.maximum(n, 1e-12)
    return z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def lr(Cval=None):
    return LogisticRegression(C=Cval or P.EXSUP_LOGIT_C.value, max_iter=2000)


def ll(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def run_variant(o, feats, tag):
    d = o[o.M].copy()
    X0 = d[feats].to_numpy(float); nn = int((~np.isfinite(X0)).sum()); X0 = np.nan_to_num(X0)
    y = d.is_receiver.to_numpy(int); fo = d.fold.to_numpy(); grp = d.match_id.to_numpy()
    succ = d.succ.to_numpy(float)
    H = np.array(P.EXSUP_H_GRID.value); nh = len(H)
    prop = np.full(len(d), np.nan); prop_raw = np.full(len(d), np.nan); prop_c2 = np.full(len(d), np.nan)
    Sw = np.zeros((len(d), nh)); Sw2 = np.zeros((len(d), nh)); Sws = np.zeros((len(d), nh)); pbar = np.full(len(d), np.nan)
    coefs = []
    for k in np.unique(fo):
        tr, te = fo != k, fo == k
        mu, sd = X0[tr].mean(0), X0[tr].std(0); sd[sd == 0] = 1
        Xs = (X0 - mu) / sd
        # in-fold Platt on inner match-grouped OOF scores
        s_in = np.full(tr.sum(), np.nan)
        for itr, ite in GroupKFold(P.EXSUP_INNER_FOLDS.value).split(Xs[tr], y[tr], grp[tr]):
            m_ = lr().fit(Xs[tr][itr], y[tr][itr]); s_in[ite] = m_.decision_function(Xs[tr][ite])
        pl = lr().fit(s_in[:, None], y[tr])
        m = lr().fit(Xs[tr], y[tr]); s_te = m.decision_function(Xs[te])
        prop[te] = pl.predict_proba(s_te[:, None])[:, 1]; prop_raw[te] = expit(s_te)
        prop_c2[te] = lr(1e2).fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
        coefs.append(dict(variant=tag, fold=int(k), intercept=m.intercept_[0], platt_a=pl.intercept_[0], platt_b=pl.coef_[0, 0],
                          **{f: c for f, c in zip(feats, m.coef_[0])}))
        # learned metric and kernel sums over the attempted (chosen) passes of the training folds
        Z = (Xs * m.coef_[0]).astype(np.float32)
        ch = tr & (y == 1) & np.isfinite(succ)
        Zc = Z[ch]; sc = succ[ch].astype(np.float32); nc2 = (Zc ** 2).sum(1)
        pbar[te] = sc.mean()
        it = np.flatnonzero(te); ck = P.EXSUP_CHUNK.value
        for a in range(0, len(it), ck):
            ii = it[a:a + ck]; Za = Z[ii]
            D2 = np.maximum((Za ** 2).sum(1)[:, None] + nc2[None, :] - 2 * Za @ Zc.T, 0)
            for j, h in enumerate(H):
                W = np.exp(-D2 / (2 * h * h))
                Sw[ii, j] = W.sum(1); Sw2[ii, j] = (W * W).sum(1); Sws[ii, j] = W @ sc
        log(f"[{tag}] fold {k}: train {tr.sum()} rows / {ch.sum()} attempted; test {te.sum()}")
    a_ = P.EXSUP_PRIOR_A.value
    pt = (Sws + a_ * pbar[:, None]) / (Sw + a_)
    chm = (y == 1) & np.isfinite(succ)
    hcv = pd.DataFrame([dict(variant=tag, h=h, oof_logloss=ll(succ[chm], pt[chm, j]).mean(),
                             median_neff_chosen=np.median((Sw[chm, j] ** 2) / np.maximum(Sw2[chm, j], 1e-300))) for j, h in enumerate(H)])
    base = ll(succ[chm], pbar[chm]).mean()
    hcv["base_rate_logloss"] = base
    j = int(hcv.oof_logloss.idxmin()); hstar = H[j]
    log(f"[{tag}] h CV:\n{hcv.round(5).to_string(index=False)}\n[{tag}] h* = {hstar} (edge: {j in (0, nh - 1)}); NaN features filled: {nn}")
    neff = Sw[:, j] ** 2 / np.maximum(Sw2[:, j], 1e-300); neff[Sw[:, j] == 0] = 0
    sp = d.groupby(KEYS).p.transform(lambda v: v.std(ddof=0)).to_numpy()
    R = d[KEYS + ["player_id"]].copy()
    R[f"prop{tag}"] = prop; R[f"Sw{tag}"] = Sw[:, j]; R[f"n_eff{tag}"] = neff; R[f"p_tilde{tag}"] = pt[:, j]; R["spread"] = sp
    for conf in (P.EXSUP_CONF.value,) + tuple(P.EXSUP_CONF_SENS.value):
        c = int(round(conf * 100)); hw = wilson_hw(pt[:, j], neff, conf)
        R[f"hw{c}{tag}"] = hw; R[f"flag{c}{tag}"] = hw > sp
    # propensity diagnostics
    z_ = logit(np.clip(prop, 1e-9, 1 - 1e-9))
    slope = LogisticRegression(C=1e6).fit(z_[:, None], y).coef_[0, 0]
    pdg = dict(variant=tag, n=len(y), n_chosen=int(y.sum()), oof_logloss=ll(y, prop).mean(), oof_logloss_uncal=ll(y, prop_raw).mean(),
               oof_logloss_C1e2=ll(y, prop_c2).mean(), base_logloss=ll(y, np.full(len(y), y.mean())).mean(), auc=roc_auc_score(y, prop),
               cal_slope=slope, mean_pred=prop.mean(), obs=y.mean(), h_star=hstar, h_at_edge=j in (0, nh - 1))
    return R, pd.DataFrame(coefs), hcv, pdg


def share(x):
    x = np.asarray(x, bool); n = len(x); k = int(x.sum())
    if n == 0:
        return dict(n=0, k=0, share=np.nan, lo=np.nan, hi=np.nan)
    z = norm.ppf(0.975); p = k / n; dd = 1 + z * z / n; c = (p + z * z / (2 * n)) / dd
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd
    return dict(n=n, k=k, share=p, lo=c - h, hi=c + h)


def cases(o):
    v2 = pd.read_csv(OUT / "step5_v2_review_cases.csv"); v3 = pd.read_csv(OUT / "step5_v3_review_cases.csv")
    rc = pd.read_csv(OUT / "step5_v5_case_recheck.csv")
    rows = []; jersey = {}
    for spec, df_, cs_ in (("v2", v2, [8, 10, 12, 13, 14]), ("v3", v3, [3, 5, 8, 9, 13])):
        for cs in cs_:
            r = df_[df_.case.astype(str) == str(cs)].iloc[0]; mid = int(r.match_id)
            if mid not in jersey:
                mj = C.load_match(mid)
                jersey[mid] = {(p["team_id"], p["number"]): p["id"] for p in mj["players"]} | {("id", p["id"]): p["number"] for p in mj["players"]} | {("team", p["id"]): p["team_id"] for p in mj["players"]}
            J = jersey[mid]; rr = rc[(rc["set"] == spec) & (rc.case == cs)]; team = J[("team", int(r.passer_id))]
            if spec == "v2":
                fl = J.get((team, int(rr["flagged #"].iloc[0]))) if len(rr) and pd.notna(rr["flagged #"].iloc[0]) else None
            else:
                fl = int(r.best_player_ii2)
            v5b = J.get((team, int(rr["v5 best #"].iloc[0]))) if len(rr) else None
            for role, pid in (("user-flagged" if spec == "v2" else "v3 best (judged infeasible)", fl), ("chosen", int(r.chosen_player)), ("v5 best", v5b)):
                q = o[(o.match_id == mid) & (o.event_id == str(r.event_id)) & (o.player_id == pid)]
                if not len(q):
                    rows.append(dict(set=spec, case=cs, option=role, player_id=pid, note="option not found")); continue
                q = q.iloc[0]
                rows.append(dict(set=spec, case=cs, option=role, player_id=pid, jersey=J.get(("id", pid)), in_set=bool(q.M),
                                 theta_deg=np.degrees(q.theta_hat), p_behind_90=q.p_behind_90, traj=q.traj, dist=q.dist, p_step3=q.p,
                                 prop=q.prop, n_eff=q.n_eff, p_tilde=q.p_tilde, hw95=q.hw95, spread=q.spread, flag95=q.flag95,
                                 flag90=q.flag90, flag99=q.flag99, n_eff_dist=q.n_eff_dist, flag95_dist=q.flag95_dist))
    return pd.DataFrame(rows)


def main():
    o = load()
    log(f"options {len(o)}; in set (is_option or chosen) {o.M.sum()}; chosen {o.is_receiver.sum()}; passes {o.groupby(KEYS).ngroups}; "
        f"missing orientation {o.Ecos.isna().sum()}, missing g {o.g_Kp.isna().sum()}, succ missing {o.succ.isna().sum()}")
    F = list(P.EXSUP_FEATURES.value)
    RP = CACHE / "exec_support_kernel.parquet"  # intermediate: the kernel sums are the slow part
    if RP.exists():
        R = pd.read_parquet(RP); PD = pd.read_csv(OUT / "exsup_propensity.csv"); log("loaded kernel results from cache")
    else:
        R1, c1, h1, d1 = run_variant(o, F, "")
        R2, c2, h2, d2 = run_variant(o, F + ["log_dist"], "_dist")
        R = R1.merge(R2.drop(columns=["spread"]), on=KEYS + ["player_id"]); R.to_parquet(RP, index=False)
        pd.concat([c1, c2]).round(5).to_csv(OUT / "exsup_coefs.csv", index=False)
        pd.concat([h1, h2]).round(6).to_csv(OUT / "exsup_hcv.csv", index=False)
        PD = pd.DataFrame([d1, d2]); PD.round(5).to_csv(OUT / "exsup_propensity.csv", index=False)
        log("coefficients (fold mean):\n" + pd.concat([c1, c2]).groupby("variant").mean(numeric_only=True).T.round(3).to_string())
    o = o.merge(R, on=KEYS + ["player_id"], how="left")
    log("propensity:\n" + PD.round(4).to_string(index=False))
    m = o[o.M].copy()
    for c_ in [c for c in m.columns if c.startswith("flag")]:
        m[c_] = m[c_].astype(bool)
    q_long = m.dist.quantile(P.EXSUP_TOP_Q.value)
    kp_pass = m.groupby(KEYS).g_Kp.first(); q_kp = kp_pass.quantile(P.EXSUP_TOP_Q.value)
    log(f"type thresholds (TABLE_ONLY): long dist >= {q_long:.1f} m; pressure K_p >= {q_kp:.3f} (pass top quartile)")
    sets = {"all options (in set)": np.ones(len(m), bool), "non-chosen options": ~m.is_receiver.to_numpy(),
            "CHOSEN": m.is_receiver.to_numpy(), "best-EV v5": m.is_best.to_numpy(),
            "behind (P(|theta|>90) > 0.5)": (m.p_behind_90 > 0.5).to_numpy(), "behind, chosen": ((m.p_behind_90 > 0.5) & m.is_receiver).to_numpy(),
            "P(|theta|>135) > 0.5": (m.p_behind_135 > 0.5).to_numpy(),
            "lofted": (m.traj == "lofted").to_numpy(), "lofted, chosen": ((m.traj == "lofted") & m.is_receiver).to_numpy(),
            "long (top quartile dist)": (m.dist >= q_long).to_numpy(), "long, chosen": ((m.dist >= q_long) & m.is_receiver).to_numpy(),
            "under pressure (top quartile K_p)": (m.g_Kp >= q_kp).to_numpy(), "under pressure, chosen": ((m.g_Kp >= q_kp) & m.is_receiver).to_numpy(),
            "one-touch": (m.one_touch > 0).to_numpy(), "one-touch, chosen": ((m.one_touch > 0) & m.is_receiver).to_numpy()}
    rules = {"main 95%": "flag95", "90%": "flag90", "99%": "flag99", "+distance 95%": "flag95_dist"}
    rows = []
    for sn, sm in sets.items():
        for rn, rc_ in rules.items():
            rows.append(dict(set=sn, rule=rn, **share(m[rc_].to_numpy()[sm])))
    FR = pd.DataFrame(rows); FR.round(5).to_csv(OUT / "exsup_flag_rates.csv", index=False)
    log("flag rates:\n" + FR.pivot(index="set", columns="rule", values="share").reindex(list(sets)).round(4).to_string())
    log("n per set: " + str({k: int(v.sum()) for k, v in sets.items()}))
    strict = FR[(FR.set == "CHOSEN") & (FR.rule == "main 95%")].share.iloc[0]
    log(f"strictness diagnostic: chosen flagged {strict:.4f} vs max {P.EXSUP_STRICT_MAX.value} -> {'TOO STRICT' if strict > P.EXSUP_STRICT_MAX.value else 'not too strict'}")
    # per pass: options (is_option, non-chosen and chosen) lost
    pp = []
    for rn, rc_ in rules.items():
        g = m[m.is_option].groupby(KEYS)[rc_].sum().astype(int)
        vc = g.value_counts().sort_index()
        for kk, v in vc.items():
            pp.append(dict(rule=rn, n_flagged_options=int(kk), passes=int(v), share=v / len(g)))
        pp.append(dict(rule=rn, n_flagged_options=-1, passes=len(g), share=g.mean()))  # -1 row = mean per pass
    PP = pd.DataFrame(pp); PP.round(5).to_csv(OUT / "exsup_per_pass.csv", index=False)
    log("per pass (n_flagged_options = -1 row: 'share' is the mean flagged per pass):\n" + PP.round(4).to_string(index=False))
    # diagnostics: n_eff and spread, flagged vs not
    dg = []
    for sn, sm in (("chosen", m.is_receiver.to_numpy()), ("non-chosen", ~m.is_receiver.to_numpy()), ("flagged", m.flag95.to_numpy()), ("not flagged", ~m.flag95.to_numpy())):
        for c_ in ("n_eff", "Sw", "hw95", "spread", "prop", "p_tilde"):
            v = m[c_].to_numpy()[sm]
            dg.append(dict(set=sn, var=c_, p05=np.nanpercentile(v, 5), p25=np.nanpercentile(v, 25), median=np.nanmedian(v), p75=np.nanpercentile(v, 75), p95=np.nanpercentile(v, 95)))
    DG = pd.DataFrame(dg); DG.round(5).to_csv(OUT / "exsup_diag.csv", index=False); log("diagnostics:\n" + DG.round(4).to_string(index=False))
    # how much of the flag comes from a near-zero between-option spread
    lowsp = m.spread < m.spread.quantile(0.1)
    log(f"flagged with spread in bottom decile of spread: {(m.flag95 & lowsp).sum()} of {m.flag95.sum()}; "
        f"flag share if spread bottom decile {m.flag95[lowsp].mean():.4f} vs others {m.flag95[~lowsp].mean():.4f}")
    CS = cases(o); CS.round(4).to_csv(OUT / "exsup_cases.csv", index=False); log("cases:\n" + CS.round(3).to_string(index=False))
    keep = KEYS + ["player_id", "is_receiver", "is_option", "fold", "p", "theta_hat", "p_behind_90", "p_behind_135", "spread",
                   "prop", "Sw", "n_eff", "p_tilde", "hw95", "hw90", "hw99", "flag95", "flag90", "flag99",
                   "prop_dist", "Sw_dist", "n_eff_dist", "p_tilde_dist", "hw95_dist", "flag95_dist"]
    o[keep].to_parquet(CACHE / "exec_support.parquet", index=False)
    pd.DataFrame(P.registry()).query("name.str.startswith('EXSUP_')", engine="python").to_csv(OUT / "exsup_constants.csv", index=False)


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    log(f"runtime {time.perf_counter() - t0:.0f} s")
    (OUT / "exsup_run.log").write_text("\n".join(LOG), encoding="utf-8")
