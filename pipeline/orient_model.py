"""Learn the torso orientation from tracking only (outputs/orient.md 0.2-0.3).
Stages: select (inner grid per training match) | cv (LOMO + time-blocked OOF, baselines) | report (metrics, o1-o3) |
final (fit on both pose matches, save model). Usage: python pipeline/orient_model.py --stage <stage>"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor

import orient_common as C
from analytics_cup.selection import CvScore, cv_score, select, simplicity
from orient_common import P, wrap

OUT = C.OUTPUT_DIR
MIDS = list(P.ORIENT_POSE_MATCHES.value)
SEL_JSON = C.CACHE / "orient_select.json"
OOF_PQ = C.DER / "orient_oof.parquet"
MODEL_PKL = C.CACHE / "orient_model.pkl"
ONLY = None
HGB_CAP = [1.0]  # multiplier used only by the max_iter check
STRIDE = 2   # NUMERIC: every 2nd 10-fps frame for outer training (check: stride 4 refit, logged in cv)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def load(mid):
    G = pd.read_parquet(C.DER / f"orient_gt_{mid}.parquet")
    for c in G.columns:
        if G[c].dtype == np.float64:
            G[c] = G[c].astype(np.float32)
    return G


def Fdict(G):
    return {c: G[c].to_numpy() for c in G.columns}


def hgb(leaves: int, seed: int = 0) -> HistGradientBoostingRegressor:
    """Orientation HGB with ORIENT_HGB_MAXITER boosting iterations (a fixed count, REGLA: no early stopping)."""
    return HistGradientBoostingRegressor(learning_rate=P.ORIENT_HGB_LR.value, max_leaf_nodes=leaves,
                                         max_iter=int(P.ORIENT_HGB_MAXITER.value * HGB_CAP[0]), early_stopping=False,
                                         random_state=seed)


def fit(G, cfg, seed=0):
    W, frame, leaves = cfg
    X, names, phi0 = C.design(Fdict(G), frame, W)
    t = wrap(G["torso_n"].to_numpy() - phi0)
    cat = [n == "role" for n in names]
    ms = []
    for y in (np.sin(t), np.cos(t)):
        m = hgb(leaves, seed).set_params(categorical_features=cat).fit(X, y)
        ms.append(m)
    return dict(cfg=cfg, models=ms, n_iter=[m.n_iter_ for m in ms])


def predict(M, G):
    W, frame, _ = M["cfg"]
    X, _, phi0 = C.design(Fdict(G), frame, W)
    s_, c_ = M["models"][0].predict(X), M["models"][1].predict(X)
    lo, hi = P.ORIENT_RCLIP.value
    return wrap(np.arctan2(s_, c_) + phi0).astype(np.float32), np.clip(np.hypot(s_, c_), lo, hi).astype(np.float32)


def grid():
    return [(W, fr, lv) for W in P.ORIENT_W_GRID.value for fr in P.ORIENT_FRAME_GRID.value for lv in P.ORIENT_HGB_LEAVES.value]


def tblocks(frame, k):
    q = np.quantile(frame, np.linspace(0, 1, k + 1))
    return np.clip(np.searchsorted(q, frame, side="right") - 1, 0, k - 1)


def block_score(losses: list[float]) -> CvScore:
    """Mean of the time-block losses and its standard error across the blocks."""
    return cv_score(losses)


def choose_cfg(sc: dict[tuple, CvScore]) -> tuple:
    """(W, frame, leaves) by SELECTION_RULE; simplicity order SELECTION_SIMPLER['orient']."""
    return select(sc, simplicity("orient"))


def inner_score(G, cfgs, seed):
    rng = np.random.default_rng(seed)
    S = G.iloc[np.sort(rng.choice(len(G), min(P.ORIENT_INNER_SUB.value, len(G)), replace=False))].reset_index(drop=True)
    b = tblocks(S.frame.to_numpy(), P.ORIENT_INNER_BLOCKS.value)
    sc = {}
    for cfg in cfgs:
        loss = []
        for k in range(P.ORIENT_INNER_BLOCKS.value):
            M = fit(S[b != k], cfg); pr, _ = predict(M, S[b == k])
            loss.append(np.mean(1 - np.cos(pr - S.torso_n.to_numpy()[b == k])))
        sc[cfg] = block_score(loss)
    return sc


def stage_select():
    res = json.loads(SEL_JSON.read_text()) if SEL_JSON.exists() else {}
    for mid in (ONLY or MIDS):
        t0 = time.perf_counter()
        G = load(mid)
        sc = inner_score(G, grid(), P.ORIENT_SEED.value)
        best = choose_cfg(sc)
        top = list(dict.fromkeys(sorted(sc, key=lambda k: sc[k].mean)[:3] + [best]))
        sc2 = inner_score(G, top, P.ORIENT_SEED.value + 1)
        same = choose_cfg(sc2) == best
        log(f"select on {mid} ({P.SELECTION_RULE.value}): " + "; ".join(
            f"{k}: {v.mean:.4f} se {v.se:.4f}" for k, v in sorted(sc.items(), key=lambda kv: kv[1].mean)))
        log(f"  chosen {best}; re-scored top-3 + chosen on a second subsample: "
            f"{ {k: round(v.mean, 4) for k, v in sc2.items()} } -> same choice {same} ({time.perf_counter() - t0:.0f} s)")
        res[str(mid)] = dict(best=list(best), scores={str(k): v.mean for k, v in sc.items()},
                             se={str(k): v.se for k, v in sc.items()}, rule=P.SELECTION_RULE.value,
                             rescore_same=bool(same))
        pd.DataFrame([dict(train_match=mid, W=k[0], frame=k[1], leaves=k[2], inner_loss=v.mean, inner_se=v.se,
                           selection_rule=P.SELECTION_RULE.value, chosen=k == best) for k, v in sc.items()]).to_csv(
            OUT / f"orient_select_{mid}.csv", index=False)
        del G
    SEL_JSON.write_text(json.dumps(res, indent=1))


def blend_fit(G):
    """B3: w(s) = sigmoid((s - s0)/tau), unit-vector blend of velocity and ball directions; (s0, tau) by min mean 1-cos."""
    s = G.spd.to_numpy(np.float64); uv = np.arctan2(G.vy, G.vx).to_numpy(); ub = b2(G); t = G.torso_n.to_numpy()
    ok = np.isfinite(s) & np.isfinite(uv)

    def pred(th, s, uv, ub):
        w = 1 / (1 + np.exp(-(s - th[0]) / np.exp(th[1])))
        return np.arctan2(w * np.sin(uv) + (1 - w) * np.sin(ub), w * np.cos(uv) + (1 - w) * np.cos(ub))
    f = lambda th: np.mean(1 - np.cos(pred(th, s[ok], uv[ok], ub[ok]) - t[ok]))
    r = minimize(f, [1.5, np.log(0.5)], method="Nelder-Mead")
    return r.x, pred


def b1(G):
    v = np.arctan2(G.vy, G.vx).to_numpy(); bad = ~(G.spd.to_numpy() > 0)
    return np.where(bad, b2(G), v).astype(np.float32)


def b2(G):
    return np.nan_to_num(G.phi_ball_n.to_numpy()).astype(np.float32)


def b3(G, th, pred):
    s = np.nan_to_num(G.spd.to_numpy(np.float64)); uv = np.nan_to_num(np.arctan2(G.vy, G.vx).to_numpy())
    return pred(th, s, uv, b2(G)).astype(np.float32)


def stage_cv():
    sel = json.loads(SEL_JSON.read_text())
    Gs = {m: load(m) for m in MIDS}
    todo = ONLY or MIDS
    keep = ["match_id", "frame", "player_id", "period", "spd", "spd_c", "role", "poss", "bdist", "torso_n", "hip_n", "sh_n", "head_n"]
    for mid in todo:
        other = [m for m in MIDS if m != mid][0]
        cfg = tuple(sel[str(other)]["best"])
        t0 = time.perf_counter()
        Gtr = Gs[other]; Gtr = Gtr[Gtr.frame % STRIDE == 0]
        M = fit(Gtr, cfg); G = Gs[mid]
        o = G[keep].copy()
        o["pred_lomo"], o["R_lomo"] = predict(M, G)
        th, pr = blend_fit(Gtr); o["B3_lomo"] = b3(G, th, pr)
        o["B1"], o["B2"] = b1(G), b2(G)
        log(f"LOMO test {mid} (train {other}, cfg {cfg}, n_iter {M['n_iter']}, B3 s0 {th[0]:.2f} tau {np.exp(th[1]):.2f}) "
            f"mean|err| model {np.degrees(np.abs(wrap(o.pred_lomo - o.torso_n))).mean():.2f} ({time.perf_counter() - t0:.0f} s)")
        M4 = fit(Gs[other][Gs[other].frame % (2 * STRIDE) == 0], cfg); p4, _ = predict(M4, G)
        log(f"  stride check: stride {2 * STRIDE} mean|err| {np.degrees(np.abs(wrap(p4 - o.torso_n))).mean():.2f}")
        HGB_CAP[0] = 2.5
        Mc = fit(Gtr, cfg); pc, _ = predict(Mc, G); HGB_CAP[0] = 1.0
        log(f"  max_iter cap check: cap x2.5 n_iter {Mc['n_iter']} mean|err| {np.degrees(np.abs(wrap(pc - o.torso_n))).mean():.2f}")
        # time-blocked within match (config chosen on this match's inner CV; disclosed)
        cfg_tb = tuple(sel[str(mid)]["best"])
        b = tblocks(G.frame.to_numpy(), P.ORIENT_TB_BLOCKS.value)
        o["pred_tb"] = np.nan; o["R_tb"] = np.nan; o["B3_tb"] = np.nan; o["tb_block"] = b
        for k in range(P.ORIENT_TB_BLOCKS.value):
            tr = G[(b != k) & (G.frame % STRIDE == 0)]
            Mk = fit(tr, cfg_tb); pk, rk = predict(Mk, G[b == k])
            o.loc[b == k, "pred_tb"] = pk; o.loc[b == k, "R_tb"] = rk
            th, pr = blend_fit(tr); o.loc[b == k, "B3_tb"] = b3(G[b == k], th, pr)
        log(f"  time-blocked {mid} (cfg {cfg_tb}) mean|err| {np.degrees(np.abs(wrap(o.pred_tb - o.torso_n))).mean():.2f} ({time.perf_counter() - t0:.0f} s)")
        o.to_parquet(C.DER / f"orient_oof_{mid}.parquet", index=False)


def roles_of_interest():
    ps = pd.read_parquet(C.CACHE / "step5v5_pass_outputs.parquet", columns=["match_id", "event_id", "passer_id", "frame", "succ"])
    ps = ps[ps.match_id.isin(MIDS)]
    op = pd.read_parquet(C.CACHE / "step5v5_option_outputs.parquet", columns=["match_id", "event_id", "player_id", "is_receiver"])
    rc = op[op.is_receiver.astype(bool) & op.match_id.isin(MIDS)].merge(ps[["match_id", "event_id", "frame"]], on=["match_id", "event_id"])
    return ps.rename(columns={"passer_id": "player_id"})[["match_id", "frame", "player_id", "event_id"]], rc[["match_id", "frame", "player_id", "event_id"]]


def err_stats(e):
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return dict(n=0)
    return dict(n=len(e), med=np.median(e), p90=np.percentile(e, 90), p98=np.percentile(e, 98), mean=e.mean(), lt30=(e < 30).mean())


def stage_report():
    o = pd.concat([pd.read_parquet(C.DER / f"orient_oof_{m}.parquet") for m in MIDS], ignore_index=True)
    pas, rec = roles_of_interest()
    o["is_passer"] = pd.MultiIndex.from_frame(o[["match_id", "frame", "player_id"]]).isin(pd.MultiIndex.from_frame(pas[["match_id", "frame", "player_id"]]))
    o["is_receiver"] = pd.MultiIndex.from_frame(o[["match_id", "frame", "player_id"]]).isin(pd.MultiIndex.from_frame(rec[["match_id", "frame", "player_id"]]))
    log(f"OOF rows {len(o):,}; passers at contact with GT {o.is_passer.sum()} of {len(pas)} step 5 passes in pose matches; "
        f"receivers with GT {o.is_receiver.sum()} of {len(rec)}")
    t = o.torso_n.to_numpy()
    E = {}
    for cv in ("lomo", "tb"):
        E[(cv, "model")] = np.degrees(np.abs(wrap(o[f"pred_{cv}"].to_numpy() - t)))
        E[(cv, "B1 velocity")] = np.degrees(np.abs(wrap(o.B1.to_numpy() - t)))
        E[(cv, "B2 ball")] = np.degrees(np.abs(wrap(o.B2.to_numpy() - t)))
        E[(cv, "B3 blend")] = np.degrees(np.abs(wrap(o[f"B3_{cv}"].to_numpy() - t)))
    E[("-", "noise floor hip-shoulder")] = np.degrees(np.abs(wrap(o.hip_n.to_numpy() - o.sh_n.to_numpy())))
    sb = pd.cut(o.spd, list(P.ORIENT_SPEED_BINS.value), include_lowest=True).astype(str)
    rolen = o.role.map({v: k for k, v in C.ROLE_CODES.items()})
    rows = []
    for (cv, nm), e in E.items():
        for subset, m in (("all", np.ones(len(o), bool)), ("passer@contact", o.is_passer.to_numpy()), ("receiver@contact", o.is_receiver.to_numpy())):
            rows.append(dict(cv=cv, predictor=nm, subset=subset, group="all", **err_stats(e[m])))
            for g in sorted(sb.unique()):
                rows.append(dict(cv=cv, predictor=nm, subset=subset, group=f"speed {g}", **err_stats(e[m & (sb == g).to_numpy()])))
            if subset == "all":
                for g in sorted(rolen.dropna().unique()):
                    rows.append(dict(cv=cv, predictor=nm, subset=subset, group=f"role {g}", **err_stats(e[m & (rolen == g).to_numpy()])))
    R = pd.DataFrame(rows).round(3); R.to_csv(OUT / "orient_errors.csv", index=False)
    show = R[(R.group == "all")]
    log("angular error (deg), group = all:\n" + show.to_string(index=False))
    log("passer@contact by speed (LOMO):\n" + R[(R.cv.isin(["lomo", "-"])) & (R.subset == "passer@contact")].to_string(index=False))
    # ---- o1
    pm = o.is_passer.to_numpy()
    base = {k[1]: E[k][pm].mean() for k in E if k[0] == "lomo" and k[1] != "model"}
    best = min(base, key=base.get)
    d = E[("lomo", best)][pm] - E[("lomo", "model")][pm]
    blk = (o.match_id.astype(np.int64) * 100_000 + (o.frame // int(P.ORIENT_BOOT_BLOCK_S.value * C.FPS))).to_numpy()[pm]
    mt = o.match_id.to_numpy()[pm]
    rng = np.random.default_rng(P.ORIENT_SEED.value)
    ub = {m_: np.unique(blk[mt == m_]) for m_ in MIDS}
    bidx = {b_: np.flatnonzero(blk == b_) for b_ in np.unique(blk)}
    bm, bmed = [], []
    for _ in range(P.ORIENT_BOOT_B.value):
        ii = np.concatenate([bidx[b_] for m_ in MIDS for b_ in rng.choice(ub[m_], len(ub[m_]))])
        bm.append(d[ii].mean()); bmed.append(np.median(E[("lomo", best)][pm][ii]) - np.median(E[("lomo", "model")][pm][ii]))
    o1 = dict(best_baseline=best, n=int(pm.sum()), mean_err_model=E[("lomo", "model")][pm].mean(), mean_err_best=base[best],
              diff_mean=d.mean(), lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5),
              diff_median=np.median(E[("lomo", best)][pm]) - np.median(E[("lomo", "model")][pm]),
              med_lo=np.percentile(bmed, 2.5), med_hi=np.percentile(bmed, 97.5))
    o1["pass"] = bool(o1["lo"] > 0)
    o1 = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in o1.items()}; log("o1: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o1.items()}))
    # ---- o2: s*
    qb = np.quantile(o.spd.dropna(), np.linspace(0, 1, P.ORIENT_SSTAR_QBINS.value + 1))
    bi = np.clip(np.searchsorted(qb, o.spd.to_numpy(), side="right") - 1, 0, len(qb) - 2)
    srows = []
    for k in range(len(qb) - 1):
        m = (bi == k) & np.isfinite(o.spd.to_numpy())
        srows.append(dict(bin=k, lo=qb[k], hi=qb[k + 1], n=int(m.sum()), med_B1=np.median(E[("lomo", "B1 velocity")][m]),
                          med_B2=np.median(E[("lomo", "B2 ball")][m]), med_model=np.median(E[("lomo", "model")][m])))
    S = pd.DataFrame(srows)
    ok = (S.med_B1 < S.med_B2).to_numpy()
    kstar = next((k for k in range(len(ok)) if ok[k:].all()), len(ok))
    sstar = float(S.lo.iloc[kstar]) if kstar < len(ok) else np.nan
    S["sstar"] = sstar; S.round(3).to_csv(OUT / "orient_sstar.csv", index=False)
    log(f"o2: s* = {sstar:.2f} m/s (speed deciles; B1 vs B2 median error):\n" + S.round(2).to_string(index=False))
    lo_ = o.spd.to_numpy() < sstar
    o2 = []
    for subset, m in (("all", np.ones(len(o), bool)), ("passer@contact", pm)):
        for nm in ("model", "B1 velocity", "B2 ball", "B3 blend"):
            o2.append(dict(subset=subset, predictor=nm, speed=f"< s* ({sstar:.2f})", **err_stats(E[("lomo", nm)][m & lo_])))
    O2 = pd.DataFrame(o2).round(2); O2.to_csv(OUT / "orient_o2.csv", index=False); log("o2 table:\n" + O2.to_string(index=False))
    # ---- o3 calibration
    kg = np.exp(np.linspace(np.log(1e-3), np.log(5e3), 500))
    crow = []
    for cv in ("lomo", "tb"):
        kap = C.von_mises_kappa(o[f"R_{cv}"].to_numpy())
        e = np.radians(E[(cv, "model")])
        for lev in P.ORIENT_CAL_LEVELS.value:
            hw = np.interp(np.log(kap), np.log(kg), C.vm_halfwidth(kg, lev))
            for subset, m in (("all", np.ones(len(o), bool)), ("passer@contact", pm), ("receiver@contact", o.is_receiver.to_numpy())):
                crow.append(dict(cv=cv, subset=subset, nominal=lev, observed=float((e[m] <= hw[m]).mean()), n=int(m.sum()),
                                 median_halfwidth_deg=float(np.degrees(np.median(hw[m])))))
        r = np.corrcoef(o[f"R_{cv}"], np.cos(e))[0, 1]
        log(f"o3 {cv}: corr(R-hat, cos err) = {r:.3f}; mean R-hat {o[f'R_{cv}'].mean():.3f} vs mean cos err {np.cos(e).mean():.3f}")
    Cb = pd.DataFrame(crow); Cb["dev"] = Cb.observed - Cb.nominal; Cb.round(4).to_csv(OUT / "orient_o3_calibration.csv", index=False)
    log("o3 calibration:\n" + Cb.round(3).to_string(index=False))
    a = Cb[(Cb.cv == "lomo") & (Cb.subset == "all")]
    o3 = bool((a.dev.abs() <= P.ORIENT_CAL_TOL.value).all())
    log(f"o3 PASS (LOMO, all rows, |dev| <= {P.ORIENT_CAL_TOL.value}): {o3}")
    pd.DataFrame([dict(criterion="o1", **{k: v for k, v in o1.items()}), dict(criterion="o2", sstar=sstar), dict(criterion="o3", **{"pass": o3})]).to_csv(OUT / "orient_acceptance.csv", index=False)
    o[["match_id", "frame", "player_id", "is_passer", "is_receiver"]].query("is_passer or is_receiver").to_parquet(C.CACHE / "orient_roles_gt.parquet", index=False)


def stage_final():
    sel = json.loads(SEL_JSON.read_text())
    cfgs = [tuple(sel[str(m)]["best"]) for m in MIDS]
    cfg = cfgs[0] if cfgs[0] == cfgs[1] else tuple(sel[str(MIDS[1])]["best"])  # tie -> fold trained on 1996435
    G = pd.concat([load(m) for m in MIDS], ignore_index=True)
    G = G[G.frame % STRIDE == 0]
    M = fit(G, cfg)
    th, _ = blend_fit(G)
    pickle.dump(dict(cfg=cfg, models=M["models"], n_iter=M["n_iter"], blend=th), open(MODEL_PKL, "wb"))
    log(f"final model cfg {cfg}, n_iter {M['n_iter']}, rows {len(G):,}")
    pd.DataFrame(P.registry()).query("name.str.startswith('ORIENT_')", engine="python").to_csv(OUT / "orient_constants.csv", index=False)


# ============================================================================ o3' heavier-tailed spread (orient.md 2)
from scipy.special import i0e, i1e, expit  # noqa: E402
from scipy.stats import vonmises  # noqa: E402

SPREAD_PKL = C.CACHE / "orient_spread.pkl"
LOG2PI = np.log(2 * np.pi)
ETA_CLIP = (-8.0, 10.0)  # NUMERIC: log-kappa range [3e-4, 2.2e4]; check: share of clipped rows logged


def spread_X(R, spd, bdist, role, poss):
    lo, hi = P.ORIENT_RCLIP.value
    R = np.clip(np.asarray(R, float), lo, hi); role = np.asarray(role).astype(int); poss = np.asarray(poss).astype(int)
    cols = [np.ones_like(R), np.log(R / (1 - R)), np.log1p(np.asarray(spd, float)), np.log1p(np.asarray(bdist, float))]
    cols += [(role == k).astype(float) for k in range(1, 7)]
    cols += [(poss == k).astype(float) for k in (0, 1, 2)]
    return np.column_stack(cols)


def A1(k):
    return i1e(k) / i0e(k)


def _k(X, b):
    return np.exp(np.clip(X @ b, *ETA_CLIP))


def spread_params(model, th, X, R=None):
    p = X.shape[1]
    if model == "VM0":
        return dict(k=C.von_mises_kappa(np.clip(R, *P.ORIENT_RCLIP.value)))
    if model == "VM1":
        return dict(k=_k(X, th))
    if model == "WC":
        return dict(rho=np.clip(expit(X @ th), 1e-6, 1 - 1e-6))
    return dict(w=np.clip(expit(X @ th[:p]), 1e-12, 1 - 1e-12), k1=_k(X, th[p:2 * p]), k2=_k(X, th[2 * p:]))


def logpdf(model, pr, ce):
    if model in ("VM0", "VM1"):
        k = pr["k"]
        return k * (ce - 1) - LOG2PI - np.log(i0e(k))
    if model == "WC":
        r = pr["rho"]
        return np.log1p(-r * r) - LOG2PI - np.log(1 + r * r - 2 * r * ce)
    l1 = np.log(pr["w"]) + pr["k1"] * (ce - 1) - LOG2PI - np.log(i0e(pr["k1"]))
    l2 = np.log1p(-pr["w"]) + pr["k2"] * (ce - 1) - LOG2PI - np.log(i0e(pr["k2"]))
    return np.logaddexp(l1, l2)


def nll(th, model, X, ce):
    n, p = X.shape
    if model == "VM1":
        k = _k(X, th)
        l = k * (ce - 1) - LOG2PI - np.log(i0e(k))
        G = X.T @ (k * (ce - A1(k)))
    elif model == "WC":
        r = np.clip(expit(X @ th), 1e-6, 1 - 1e-6)
        den = 1 + r * r - 2 * r * ce
        l = np.log1p(-r * r) - LOG2PI - np.log(den)
        G = X.T @ ((-2 * r / (1 - r * r) - (2 * r - 2 * ce) / den) * r * (1 - r))
    else:
        ew = X @ th[:p]; k1 = _k(X, th[p:2 * p]); k2 = _k(X, th[2 * p:])
        l1 = -np.logaddexp(0, -ew) + k1 * (ce - 1) - LOG2PI - np.log(i0e(k1))
        l2 = -np.logaddexp(0, ew) + k2 * (ce - 1) - LOG2PI - np.log(i0e(k2))
        l = np.logaddexp(l1, l2); r1 = np.exp(l1 - l)
        G = np.concatenate([X.T @ (r1 - expit(ew)), X.T @ (r1 * k1 * (ce - A1(k1))), X.T @ ((1 - r1) * k2 * (ce - A1(k2)))])
    return -l.mean(), -G / n


def spread_fit(model, X, ce, R):
    if model == "VM0":
        return None, dict(converged=True, nit=0, nll=float("nan"))
    k0 = np.log(C.von_mises_kappa(np.clip(R, *P.ORIENT_RCLIP.value)))
    b0 = np.linalg.lstsq(X, k0, rcond=None)[0]
    p = X.shape[1]
    if model == "VM1":
        t0 = b0
    elif model == "WC":
        t0 = np.zeros(p); t0[0] = 1.5
    else:
        a0 = np.zeros(p); a0[0] = 2.0; c0 = np.zeros(p); t0 = np.concatenate([a0, b0 + 0.3, c0])
    r = minimize(nll, t0, args=(model, X, ce), jac=True, method="L-BFGS-B", options=dict(maxiter=P.ORIENT_SPREAD_MAXITER.value))
    return r.x, dict(converged=bool(r.success), nit=int(r.nit), nll=float(r.fun))


def clip_share(model, th, X):
    if th is None or model == "WC":
        return 0.0
    p = X.shape[1]; js = (0,) if model == "VM1" else (1, 2)
    return float(np.mean([(np.abs(np.clip(X @ th[j * p:(j + 1) * p], *ETA_CLIP) - X @ th[j * p:(j + 1) * p]) > 0).mean() for j in js]))


def abs_cdf(model, pr, a):
    """P(|E| <= a), a in [0, pi]."""
    a = np.clip(np.asarray(a, float), 0, np.pi)
    if model in ("VM0", "VM1"):
        return np.clip(2 * vonmises.cdf(a, pr["k"]) - 1, 0, 1)
    if model == "WC":
        r = pr["rho"]
        return np.clip((2 / np.pi) * np.arctan((1 + r) / (1 - r) * np.tan(a / 2)), 0, 1)
    return np.clip(pr["w"] * (2 * vonmises.cdf(a, pr["k1"]) - 1) + (1 - pr["w"]) * (2 * vonmises.cdf(a, pr["k2"]) - 1), 0, 1)


def line_cdf(model, pr, x):
    """Cumulative of E on the real line (periodic extension of the cdf on (-pi, pi])."""
    k = np.round(x / (2 * np.pi)); y = x - 2 * np.pi * k
    return k + 0.5 + 0.5 * np.sign(y) * abs_cdf(model, pr, np.abs(y))


def p_behind(model, pr, theta_hat, t):
    """P(|wrap(theta_hat - E)| > t): E in the arc [theta_hat - 2 pi + t, theta_hat - t]."""
    return np.clip(line_cdf(model, pr, theta_hat - t) - line_cdf(model, pr, theta_hat - 2 * np.pi + t), 0, 1)


def a_pred(model, pr):
    if model in ("VM0", "VM1"):
        return A1(pr["k"])
    if model == "WC":
        return pr["rho"]
    return pr["w"] * A1(pr["k1"]) + (1 - pr["w"]) * A1(pr["k2"])


def _boot_cov(u, blk, levels, rng, B, mask):
    """observed coverage and percentile CI, resampling 60-s blocks within each match."""
    keys = pd.DataFrame(dict(m=blk[0][mask], b=blk[1][mask]))
    codes, uniq = pd.factorize(pd.MultiIndex.from_frame(keys))
    nb = len(uniq); mb = np.array([q[0] for q in uniq])
    cnt = np.bincount(codes, minlength=nb).astype(float)
    hits = np.stack([np.bincount(codes, weights=(u[mask] <= L).astype(float), minlength=nb) for L in levels], 1)
    groups = [np.flatnonzero(mb == m_) for m_ in np.unique(mb)]
    draws = np.empty((B, len(levels)))
    for i in range(B):
        ii = np.concatenate([rng.choice(g, len(g)) for g in groups])
        draws[i] = hits[ii].sum(0) / cnt[ii].sum()
    a = (1 - P.ORIENT_SPREAD_CI.value) / 2
    out = []
    for j, L in enumerate(levels):
        lo, hi = np.percentile(draws[:, j], [100 * a, 100 * (1 - a)])
        obs = hits[:, j].sum() / cnt.sum(); hw = (hi - lo) / 2
        out.append(dict(nominal=L, observed=obs, lo=lo, hi=hi, hw=hw, dev=obs - L, ok=bool(abs(obs - L) <= hw), n=int(mask.sum())))
    return out


def stage_spread():
    cols = ["match_id", "frame", "player_id", "spd", "role", "poss", "bdist", "torso_n", "pred_lomo", "R_lomo"]
    o = pd.concat([pd.read_parquet(C.DER / f"orient_oof_{m}.parquet", columns=cols) for m in MIDS], ignore_index=True)
    rg = pd.read_parquet(C.CACHE / "orient_roles_gt.parquet").groupby(["match_id", "frame", "player_id"], as_index=False)[["is_passer", "is_receiver"]].max()
    o = o.merge(rg, on=["match_id", "frame", "player_id"], how="left")
    o["is_passer"] = o.is_passer.astype("boolean").fillna(False).astype(bool); o["is_receiver"] = o.is_receiver.astype("boolean").fillna(False).astype(bool)
    Xc = spread_X(o.R_lomo, o.spd, o.bdist, o.role, o.poss)
    fin = np.isfinite(Xc).all(1) & np.isfinite(o.torso_n.to_numpy(float)) & np.isfinite(o.pred_lomo.to_numpy(float))
    log(f"rows dropped for non-finite inputs: {(~fin).sum()} (passers {(~fin & o.is_passer.to_numpy()).sum()}); columns with NaN: "
        f"{[c for c in ['R_lomo', 'spd', 'bdist', 'role', 'poss', 'torso_n', 'pred_lomo'] if o[c].isna().any()]}")
    o = o[fin].reset_index(drop=True)
    e = wrap(o.torso_n.to_numpy(float) - o.pred_lomo.to_numpy(float)); ce = np.cos(e); ae = np.abs(e)
    X = spread_X(o.R_lomo, o.spd, o.bdist, o.role, o.poss); R = o.R_lomo.to_numpy(float)
    mt = o.match_id.to_numpy(); pm = o.is_passer.to_numpy(); rm = o.is_receiver.to_numpy()
    log(f"rows {len(o):,}; passers {pm.sum()}, receivers {rm.sum()}; X cols {X.shape[1]}")
    U = {}; rows = []
    for mod in P.ORIENT_SPREAD_CANDIDATES.value:
        u = np.full(len(o), np.nan); ls = np.full(len(o), np.nan)
        for mid in MIDS:
            te = mt == mid; tr = ~te; t0 = time.perf_counter()
            th, info = spread_fit(mod, X[tr], ce[tr], R[tr])
            pr = spread_params(mod, th, X[te], R[te])
            ls[te] = logpdf(mod, pr, ce[te]); u[te] = abs_cdf(mod, pr, ae[te])
            log(f"{mod} test {mid}: logscore {ls[te].mean():.4f}, fit {info}, eta-clip share {clip_share(mod, th, X[te]):.5f} ({time.perf_counter() - t0:.0f} s)")
            rows.append(dict(model=mod, test_match=str(mid), logscore=ls[te].mean(), logscore_passers=ls[te & pm].mean(), n=int(te.sum()), **info))
        U[mod] = u
        rows.append(dict(model=mod, test_match="pooled", logscore=np.mean(ls), logscore_passers=np.mean(ls[pm]), n=len(o)))
    S = pd.DataFrame(rows); S.to_csv(OUT / "orient_spread_scores.csv", index=False); log("scores:\n" + S.round(4).to_string(index=False))
    pooled = S[S.test_match == "pooled"].set_index("model").logscore
    best = pooled.idxmax(); log(f"chosen spread model (highest out-of-match log score): {best}")
    rng = np.random.default_rng(P.ORIENT_SEED.value)
    blk = (mt, (o.frame.to_numpy() // int(P.ORIENT_BOOT_BLOCK_S.value * C.FPS)).astype(int))
    levels = P.ORIENT_SPREAD_LEVELS.value
    crow = []
    for mod in P.ORIENT_SPREAD_CANDIDATES.value:
        for subset, m in (("all", np.ones(len(o), bool)), ("passer@contact", pm), ("receiver@contact", rm)):
            for r_ in _boot_cov(U[mod], blk, levels, rng, P.ORIENT_BOOT_B.value, m):
                crow.append(dict(model=mod, subset=subset, speed="all", **r_))
    edges = P.ORIENT_SPEED_BINS.value; sb = np.digitize(o.spd.to_numpy(), edges[1:-1])
    for subset, m0 in (("all", np.ones(len(o), bool)), ("passer@contact", pm)):
        for b_ in range(len(edges) - 1):
            m = m0 & (sb == b_)
            if m.sum() < 20:
                continue
            for r_ in _boot_cov(U[best], blk, levels, rng, P.ORIENT_BOOT_B.value, m):
                crow.append(dict(model=best, subset=subset, speed=f"{edges[b_]}-{edges[b_ + 1]}", **r_))
    Cb = pd.DataFrame(crow); Cb.to_csv(OUT / "orient_o3p_calibration.csv", index=False)
    log("o3' calibration:\n" + Cb[Cb.speed == "all"].round(4).to_string(index=False))
    log("o3' per speed bin (chosen):\n" + Cb[(Cb.speed != "all")].round(4).to_string(index=False))
    a = Cb[(Cb.model == best) & (Cb.speed == "all")]
    ok = {s_: bool(a[a.subset == s_].ok.all()) for s_ in ("all", "passer@contact")}
    log(f"o3' PASS all rows {ok['all']}, passers {ok['passer@contact']} -> o3' {'PASS' if all(ok.values()) else 'FAIL'}")
    pd.DataFrame([dict(criterion="o3'", model=best, pass_all=ok["all"], pass_passers=ok["passer@contact"], o3p=all(ok.values()))]).to_csv(OUT / "orient_o3p_acceptance.csv", index=False)
    th, info = spread_fit(best, X, ce, R)
    log(f"final pooled fit {best}: {info}; theta {np.round(th, 3).tolist() if th is not None else None}")
    pickle.dump(dict(model=best, theta=th, info=info), open(SPREAD_PKL, "wb"))
    pd.DataFrame(P.registry()).query("name.str.startswith('ORIENT_')", engine="python").to_csv(OUT / "orient_constants.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--mid", type=int, nargs="*")
    a_ = ap.parse_args(); st = a_.stage; ONLY = a_.mid
    t0 = time.perf_counter()
    {"select": stage_select, "cv": stage_cv, "report": stage_report, "final": stage_final, "spread": stage_spread}[st]()
    log(f"stage {st} runtime {time.perf_counter() - t0:.0f} s")
    with open(OUT / f"orient_model_{st}{'_' + '_'.join(map(str, ONLY)) if ONLY else ''}.log", "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG))
