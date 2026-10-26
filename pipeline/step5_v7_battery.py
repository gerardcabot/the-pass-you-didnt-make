"""Step 5 v7 validation battery: v7.0 + v7.1 + v7.3 amendments of outputs/step5_gate.md (v7.3 FROZEN 20-10-2026).

Every score is plugged in through the ScoreSpec interface (v7.3 A6); the battery itself does not know any option.
  O0 (D v5, ranked) and Dpct v5 (informative) are built here. O1, O3, O4, O5 are added by an optional module
  pipeline/step5_v7_options.py exposing  build(d, ctx) -> list[ScoreSpec]  (v7.4). O2 is EXCLUDED (v7.3 A6).

  V1   synthetic agents on the real option sets, three truths (main EV_ev, zone EV_zone, alt EV_alt; v7.3 A3); beta0_t
       refitted on every replicate's match-bootstrap weights (v7.3 A3.3); V1a skill recovery, V1b bias = worst case
       over the usable truths (truth usable iff O0 passes V1a under it)
  null placebo chance level of V1b with the same term count as the observed bias (v7.3 A5) and of |rho(score, risk)|
  V2   (i) placebo centring; (ii) dA = rel_p Var_p - rel_r Var_r, PASS iff upper STEP5_CI_LEVEL percentile < 0 (v7.3 A1)
  V3   informative: raw player Spearman rho vs xPass, chosen P, excess risk, with null percentile (v7.3 A2)
  V4   split-half Spearman-Brown reliability, period and odd/even, BCa match bootstrap; paired differences between scores
  V5   diagnostic only (v7.3 A4): b and the reliability of residualised Y_B

Usage:
  python pipeline/step5_v7_battery.py --pretest      (STEP5_V7_PRETEST_REPS replicates; timing + hook self-test)
  python pipeline/step5_v7_battery.py                (full: STEP5_V7_REPS replicates, STEP5_BOOT_B)
  python pipeline/step5_v7_battery.py --beta0-fixed  (sensitivity of STEP5_V7_BETA0_PROPAGATION)
Outputs: outputs/{--tag, default step5_v73}_*{_pretest}.csv; --options O1,O3,... selects option specs (v7.4). The v7.2 baseline files (step5_v7_baseline_*) are not overwritten.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import importlib.util
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import chi2, kendalltau, rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
import step5_gate as G  # noqa: E402  (Engine, EngineJ, bca, sb, rowcorr, ols_resid: same machinery as v5 G2)

CACHE, OUT = OUTPUT_DIR / "cache", OUTPUT_DIR
KEYS = ["match_id", "event_id"]
TRUTHS = P.STEP5_V7_V1_TRUTHS_V73.value
TN = [t for t, _, _ in TRUTHS]
CIL = P.STEP5_CI_LEVEL.value
T0 = time.perf_counter()


def log(m):
    print(f"[{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


# ============================================================================ score interface (v7.3 A6)
@dataclass
class ScoreSpec:
    """One score under test.
    pass_score(d, c) -> (n,) score of the option index c[i] on every pass i, centred on the score's own reference
        (chosen minus its expectation under ref); NaN allowed. Called for the real choices, every synthetic agent and
        every placebo draw.
    ref(d) -> (n, K) reference choice probabilities over d["M"] (placebo and the n0 null agents).
    ref_key: draws are shared between scores with the same key ("pi" = p_avail renormalised).
    option: "O0", "O1", ... (TIE_ORDER label) or "" for informative scores; role "rank" = eligible / ranked, "info".
    player_score: optional hook for player-level scores (O3): (d, c, w, unit, half, n_units) -> (full (nU,),
        halves (nU, 2)), w = per-pass bootstrap weights, unit = per-pass unit index (-1 = excluded), half = 0/1/NaN.
        If None, the player score is the weighted mean of pass_score."""
    name: str
    pass_score: Callable
    ref: Callable
    ref_key: str
    option: str
    role: str
    player_score: Optional[Callable] = None


def mean_agg(val, w, unit, half, nU):
    """weighted unit means (full and per half); NaN when the weight is 0."""
    ok = (unit >= 0) & np.isfinite(val) & (w > 0)
    u, v, ww = unit[ok], val[ok], w[ok]
    S = np.bincount(u, v * ww, minlength=nU)
    N = np.bincount(u, ww, minlength=nU)
    okh = np.isfinite(half[ok])
    ih = u[okh] * 2 + half[ok][okh].astype(int)
    Sh = np.bincount(ih, v[okh] * ww[okh], minlength=2 * nU).reshape(nU, 2)
    Nh = np.bincount(ih, ww[okh], minlength=2 * nU).reshape(nU, 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return S / N, Sh / Nh


def player_level(spec, d, c, w, unit, half, nU, halves=True):
    """halves=False lets a costly player-level hook skip the per-half refits when only the full score is used
    (v7.4: speed only, results identical; table scores always return both)."""
    if spec.player_score is not None:
        return spec.player_score(d, c, w, unit, half, nU, halves=halves)
    return mean_agg(spec.pass_score(d, c), w, unit, half, nU)


# ============================================================================ data
def cache_file(stem: str, remap: dict[str, str] | None = None) -> Path:
    """outputs/cache/<stem>.parquet, or the file `remap` substitutes for that stem (step5_v9_turn sens world)."""
    return CACHE / f"{(remap or {}).get(stem, stem)}.parquet"


def load(remap: dict[str, str] | None = None):
    src = {}
    for t, col, f in TRUTHS:
        src.setdefault(f, []).append(col)
    o = pd.read_parquet(cache_file("step5v5_option_outputs", remap),
                        columns=KEYS + ["player_id", "is_receiver", "is_option", "pi", "p"] + src["step5v5_option_outputs"])
    for f, cols in src.items():
        if f != "step5v5_option_outputs":
            o = o.merge(pd.read_parquet(cache_file(f, remap), columns=KEYS + ["player_id"] + cols),
                        on=KEYS + ["player_id"], how="left", validate="one_to_one")
    xo = pd.read_parquet(cache_file("step3v7_option_psuccess", remap), columns=KEYS + ["player_id", "sc_xpass_completion"])
    o = o.merge(xo, on=KEYS + ["player_id"], how="left", validate="one_to_one")
    ps = pd.read_parquet(cache_file("step5v5_pass_outputs", remap),
                         columns=KEYS + ["passer_id", "period", "fold", "pi_valid", "D_ev", "Dpct_ev", "real_ev", "xpass",
                                         "pass_epv_total", "ball_x_ctx"])
    K = o.groupby(KEYS).size().iloc[0]
    n = len(o) // K
    assert (o[KEYS].iloc[::K].reset_index(drop=True) == ps[KEYS]).all().all(), "pass / option order mismatch"
    R = lambda c: o[c].to_numpy(float).reshape(n, K)  # noqa: E731
    M = o["is_option"].to_numpy(bool).reshape(n, K) | o["is_receiver"].to_numpy(bool).reshape(n, K)
    d = dict(n=n, K=K, M=M, ps=ps, ci=o["is_receiver"].to_numpy(bool).reshape(n, K).argmax(1))
    pi = np.where(M, R("pi"), 0.0)
    d["pi"] = pi / pi.sum(1, keepdims=True)
    p = R("p")
    assert np.all(p[M] > 0) and np.all(p[M] < 1), "P outside (0,1) inside the option set"
    d["ell"] = np.where(M, np.log(np.where(M, p, 0.5) / (1 - np.where(M, p, 0.5))), 0.0)
    d["P"] = np.where(M, p, 0.0)
    d["xp"] = np.where(M, R("sc_xpass_completion"), np.nan)
    d["EV"] = {}
    for t, col, _ in TRUTHS:
        X = R(col)
        assert np.isfinite(X[M]).all(), f"truth {t} ({col}) has NaN inside the option set"
        d["EV"][t] = np.where(M, X, 0.0)
    log(f"passes {n}, K {K}, options in set {int(M.sum())}, xPass NaN in set {int(np.isnan(d['xp'][M]).sum())}, "
        f"xPass NaN at the real choice {int(np.isnan(d['xp'][np.arange(n), d['ci']]).sum())}")
    return d


def pooled_sd(X, M):
    k = M.sum(1)
    mu = np.where(M, X, 0).sum(1) / k
    return float(np.sqrt(np.where(M, (X - mu[:, None]) ** 2, 0).sum() / (k - 1).sum()))


def baseline_specs(d):
    """O0 = D v5 (ranked) and Dpct v5 (informative), as table lookups on the main EV."""
    EV, pi, M = d["EV"]["main"], d["pi"], d["M"]
    D = EV - (pi * EV).sum(1, keepdims=True)
    lt = (EV[:, None, :] < EV[:, :, None]) + P.STEP5_TIE_CREDIT.value * (EV[:, None, :] == EV[:, :, None])
    Dp = (pi[:, None, :] * np.where(M[:, None, :], lt, 0)).sum(2)
    rr = np.arange(d["n"])
    for nm, T, col in (("D", D, "D_ev"), ("Dpct", Dp, "Dpct_ev")):
        err = np.nanmax(np.abs(T[rr, d["ci"]] - d["ps"][col].to_numpy(float)))
        log(f"score {nm}: max |table at real choice - v5 cache| = {err:.2e}")
        assert err < 1e-9, f"{nm} does not reproduce the v5 cache"
    Dpc = Dp - (pi * np.where(M, Dp, 0)).sum(1, keepdims=True)  # v7.0 section 2 centring (v7.2 erratum 2)
    TD, TP = np.where(M, D, np.nan), np.where(M, Dpc, np.nan)
    ref_pi = lambda d_: d_["pi"]  # noqa: E731
    return [ScoreSpec("D", lambda d_, c: TD[rr, c], ref_pi, "pi", "O0", "rank"),
            ScoreSpec("Dpct", lambda d_, c: TP[rr, c], ref_pi, "pi", "", "info")]


def option_specs(d, ctx):
    """Optional plug-in module (v7.3 A6): pipeline/step5_v7_options.py with build(d, ctx) -> list[ScoreSpec]."""
    if importlib.util.find_spec("step5_v7_options") is None:
        log("no pipeline/step5_v7_options.py: only the baseline scores are run")
        return []
    import step5_v7_options as OPT
    ctx.update(ScoreSpec=ScoreSpec, clogit=clogit, pooled_sd=pooled_sd, eb=eb, log=log)
    sp = OPT.build(d, ctx)
    assert not any(s.option == "O2" for s in sp), "O2 is EXCLUDED by v7.3 A6"
    return sp


# ============================================================================ conditional logit and EB
def clogit(Z, off, M, ci, w=None, start=None):
    """Conditional logit, utility off + Z @ b over options M; Newton; frequency weights w per pass.
    Returns b, SE (observed information), converged flag."""
    n, K, q = Z.shape
    w = np.ones(n) if w is None else w
    b = np.zeros(q) if start is None else start.copy()
    rr = np.arange(n)
    ok = False
    for _ in range(P.STEP5_V7_NEWTON_MAXIT.value):
        u = np.where(M, off + Z @ b, -np.inf)
        u -= u.max(1, keepdims=True)
        e = np.exp(u)
        pr = e / e.sum(1, keepdims=True)
        zb = (pr[:, :, None] * Z).sum(1)
        g = (w[:, None] * (Z[rr, ci] - zb)).sum(0)
        dz = Z - zb[:, None, :]
        H = np.einsum("n,nk,nka,nkb->ab", w, pr, dz, dz)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        b += step
        if np.max(np.abs(step)) < P.STEP5_V7_NEWTON_TOL.value:
            ok = True
            break
    try:
        se = np.sqrt(np.diag(np.linalg.inv(H)))
    except np.linalg.LinAlgError:
        se = np.full(q, np.nan)
    return b, se, ok


def eb(x, v):
    """Normal-normal empirical Bayes, tau^2 by DerSimonian-Laird (STEP5_V7_EB_FORM)."""
    ok = np.isfinite(x) & np.isfinite(v) & (v > 0)
    x_, v_ = x[ok], v[ok]
    w = 1 / v_
    mfe = np.sum(w * x_) / w.sum()
    Q = np.sum(w * (x_ - mfe) ** 2)
    tau2 = max(0.0, (Q - (len(x_) - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    ws = 1 / (v_ + tau2)
    mu = np.sum(ws * x_) / ws.sum()
    out = np.full(len(x), np.nan)
    out[ok] = mu + tau2 / (tau2 + v_) * (x_ - mu)
    return out, tau2, mu


# ============================================================================ agents
def agent_probs(d, beta, gamma, et, lt):
    u = np.where(d["M"], np.log(np.where(d["M"], d["pi"], 1.0)) + beta * et - gamma * lt, -np.inf)
    u -= u.max(1, keepdims=True)
    e = np.exp(u)
    return e / e.sum(1, keepdims=True)


def draw(pr, u):
    c = (pr.cumsum(1) < u[:, None]).sum(1)
    return np.minimum(c, pr.shape[1] - 1)


# ============================================================================ main
def main(pretest, beta0_fixed, tag="step5_v73", options=None, remap: dict[str, str] | None = None):
    R = P.STEP5_V7_PRETEST_REPS.value if pretest else P.STEP5_V7_REPS.value
    Bb = P.STEP5_V7_PRETEST_REPS.value if pretest else P.STEP5_BOOT_B.value
    sfx = ("_pretest" if pretest else "") + ("_b0fixed" if beta0_fixed else "")
    d = load(remap)
    n, M, ps, ci = d["n"], d["M"], d["ps"], d["ci"]
    rr = np.arange(n)
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    qn = P.STEP5_V7_NMIN_Q_MAIN.value
    nmin = {sp: float(cons[f"STEP5_LEARNED_NMIN_passer_{sp}_q{qn:g}"]) for sp in ("period", "oddeven")}
    learned = []

    def L(name, val, why):
        learned.append({"name": name, "tag": "LEARNED", "value": val, "why": why})
        log(f"LEARNED {name} = {val}")

    # ---------------- player set (period halves, learned n_min), pooled SDs
    pid = ps["passer_id"].to_numpy()
    per = ps["period"].to_numpy()
    cnt = pd.crosstab(pid, per)
    pset = cnt.index[(cnt.get(1, 0) >= nmin["period"]) & (cnt.get(2, 0) >= nmin["period"])].to_numpy()
    inset = np.isin(pid, pset)
    pl = np.where(inset, np.searchsorted(pset, pid), -1)
    nP = len(pset)
    half = np.where(per == 1, 0.0, np.where(per == 2, 1.0, np.nan))
    log(f"player set: {nP} passers with >= {nmin['period']:g} passes in both periods; passes {int(inset.sum())}")
    ctx = dict(pl=pl, nP=nP, half=half, pid=pid, nmin=nmin, out=OUT, tag=tag, sfx=sfx, options=options)
    specs = baseline_specs(d) + option_specs(d, ctx)
    if pretest:  # self-test of the player-level hook: must reproduce D exactly (replicates and V4)
        sD = specs[0]
        specs.append(ScoreSpec("D_hooktest", sD.pass_score, sD.ref, sD.ref_key, "", "info",
                               player_score=lambda d_, c, w, u, h, nU, halves=True:
                               mean_agg(sD.pass_score(d_, c), w, u, h, nU)))
    S = {s.name: s for s in specs}
    refs = {s.ref_key: s.ref(d) for s in specs}
    log(f"scores: {[(s.name, s.option, s.role) for s in specs]}; references: {list(refs)}")

    sd_l = pooled_sd(d["ell"], M)
    sd_e = {t: pooled_sd(d["EV"][t], M) for t in TN}
    L("STEP5_V7_LEARNED_SD_logitP", sd_l, "pooled within-pass SD of logit P over the option set")
    lt = d["ell"] / sd_l
    et = {t: d["EV"][t] / sd_e[t] for t in TN}
    for t in TN:
        L(f"STEP5_V7_LEARNED_SD_EV_{t}", sd_e[t], "pooled within-pass SD of EV over the option set")
    Epi_l = (d["pi"] * d["ell"]).sum(1)

    # ---------------- appetite targets: EB-shrunk passer excess risk (v7.1 A3.1 + v7.2 erratum 1)
    xr = d["ell"][rr, ci] - Epi_l
    g = pd.DataFrame({"pl": pl[inset], "x": xr[inset]}).groupby("pl")["x"].agg(["mean", "var", "size"])
    xt, tau2x, _ = eb(g["mean"].to_numpy(), (g["var"] / g["size"]).to_numpy())
    tgt = {"lo": np.nanmin(xt), "med": np.nanmedian(xt), "hi": np.nanmax(xt)}
    L("STEP5_V7_LEARNED_EXCESS_RISK_tau2", tau2x, "DL between-passer variance of excess risk")
    for k_, v_ in tgt.items():
        L(f"STEP5_V7_LEARNED_EXCESS_RISK_target_{k_}", float(v_), "EB-shrunk passer excess risk (lo = seeker = min)")
    if tau2x <= 0:
        log("tau2 of excess risk = 0: V1b not evaluable")
    plw = np.bincount(pl[inset], minlength=nP).astype(float)

    def mean_excess(gam_):
        ex = (agent_probs(d, 0.0, gam_, 0, lt) * d["ell"]).sum(1) - Epi_l
        return float(np.mean(np.bincount(pl[inset], ex[inset], minlength=nP) / plw))

    gam = {}
    for k_, v_ in tgt.items():
        f = lambda gm: mean_excess(gm) - v_  # noqa: E731
        lo_, hi_ = -1.0, 1.0
        while f(lo_) * f(hi_) > 0:  # monotone in gamma; expand the bracket until the sign changes
            lo_, hi_ = 2 * lo_, 2 * hi_
        gam[k_] = brentq(f, lo_, hi_, xtol=P.STEP5_V7_ROOT_TOL.value)
        L(f"STEP5_V7_LEARNED_gamma_{k_}", gam[k_], "1-D root: beta=0 agent mean excess risk = target")

    # ---------------- skill per truth: population beta0 (+ fold heterogeneity), per-passer EB betas
    off = np.log(np.where(M, d["pi"], 1.0))
    mids = ps["match_id"].to_numpy()
    mu_ = np.unique(mids)
    mi = np.searchsorted(mu_, mids)
    rng = np.random.default_rng(P.STEP5_V7_SEED.value)
    folds = ps["fold"].to_numpy()
    skill, Zt = {}, {}
    for t in TN:
        Zt[t] = np.stack([et[t], lt], 2)
        b, se, okc = clogit(Zt[t], off, M, ci)
        fits = [clogit(Zt[t][folds == f_], off[folds == f_], M[folds == f_], ci[folds == f_], start=b)
                for f_ in np.unique(folds)]
        fb = np.array([x[0][0] for x in fits])
        fse = np.array([x[1][0] for x in fits])
        Q = float(np.sum((fb - np.sum(fb / fse ** 2) / np.sum(1 / fse ** 2)) ** 2 / fse ** 2))
        L(f"STEP5_V7_LEARNED_beta0_{t}", float(b[0]), f"pop. conditional logit, converged {okc}; SE {se[0]:.4f}; "
                                                      f"logitP coef {b[1]:.4f}")
        L(f"STEP5_V7_LEARNED_beta0_{t}_folds", tuple(round(x, 4) for x in fb), "per match fold (OOF stability)")
        L(f"STEP5_V7_DIAG_beta0_{t}_fold_Q", (Q, len(fb) - 1, float(chi2.sf(Q, len(fb) - 1))),
          "Cochran Q of fold estimates (Q, df, p): between-fold heterogeneity beyond sampling error")
        bk, vk, nconv = np.full(nP, np.nan), np.full(nP, np.nan), 0
        for k in range(nP):
            m = pl == k
            bb, ss, ok = clogit(Zt[t][m], off[m], M[m], ci[m], start=b)
            nconv += ok
            if ok and np.isfinite(ss[0]):
                bk[k], vk[k] = bb[0], ss[0] ** 2
        bt_, tau2b, _ = eb(bk, vk)
        L(f"STEP5_V7_LEARNED_beta_passer_{t}_tau2", tau2b, f"DL; converged per-passer fits {nconv}/{nP}")
        bmin, bmax = float(np.nanmin(bt_)), float(np.nanmax(bt_))
        L(f"STEP5_V7_LEARNED_beta_passer_{t}_min_max", (bmin, bmax), "EB-shrunk per-passer beta range")
        if bmin <= 0:
            log(f"truth {t}: beta_min {bmin:.4f} <= 0 dropped (A3.2)")
        skill[t] = dict(b0=float(b[0]), bfull=b, lo=bmin if bmin > 0 else None, hi=bmax)

    # ---------------- fixed agents (beta = 0, beta_min, beta_max); beta0 agents are built per replicate
    fixed = {"a": (0.0, 0.0, None), "b": (0.0, gam["lo"], None), "c": (0.0, gam["hi"], None),
             "a'": (0.0, gam["med"], None)}
    for t in TN:
        for lv in ("lo", "hi"):
            if skill[t][lv] is not None:
                for gk in ("lo", "med", "hi"):
                    fixed[(t, lv, gk)] = (skill[t][lv], gam[gk], t)
    pfix = {k: agent_probs(d, bv, gv, 0 if tt is None else et[tt], lt) for k, (bv, gv, tt) in fixed.items()}
    ref_extra = [k for k in refs if k != "pi"]  # non-pi references need their own two placebo draws
    nU = len(pfix) + 3 * len(TN) + len(TN) + 1
    log(f"agents per replicate: {len(pfix)} fixed + {3 * len(TN)} beta0 + {len(TN)} null m2 + a2 + "
        f"{2 * len(ref_extra)} other-reference placebo draws")

    def b0_agents(t, b0):
        return {(t, "b0", gk): agent_probs(d, b0, gam[gk], et[t], lt) for gk in ("lo", "med", "hi")}

    if beta0_fixed:
        pb0 = {}
        for t in TN:
            pb0.update(b0_agents(t, skill[t]["b0"]))

    # ---------------- replicates
    def rel_var(full, hh):
        ok = np.isfinite(hh).all(1)
        return G.sb(np.corrcoef(hh[ok, 0], hh[ok, 1])[0, 1]), np.nanvar(full[ok], ddof=1)

    def spear(a_, b_):
        ok = np.isfinite(a_) & np.isfinite(b_)
        return np.corrcoef(rankdata(a_[ok]), rankdata(b_[ok]))[0, 1]

    def sb_spear(hh):
        ok = np.isfinite(hh).all(1)
        return G.sb(spear(hh[ok, 0], hh[ok, 1]))

    risk_tabs = {"xPass": d["xp"], "P": d["P"], "excess": d["ell"] - Epi_l[:, None]}
    rows = []
    t1 = time.perf_counter()
    for r in range(R):
        w = np.bincount(rng.choice(len(mu_), len(mu_)), minlength=len(mu_))[mi].astype(float)
        U = rng.random((nU, n))
        row = {"rep": r}
        if beta0_fixed:
            b0r = {t: skill[t]["b0"] for t in TN}
            probs_b0 = pb0
        else:  # v7.3 A3.3: beta0_t refitted on the replicate's match-bootstrap weights
            b0r, probs_b0 = {}, {}
            for t in TN:
                b0r[t] = float(clogit(Zt[t], off, M, ci, w=w, start=skill[t]["bfull"])[0][0])
                probs_b0.update(b0_agents(t, b0r[t]))
        iu = iter(range(nU))
        ch = {k: draw(pr_, U[next(iu)]) for k, pr_ in {**pfix, **probs_b0}.items()}
        for t in TN:
            row[f"beta0_{t}"] = b0r[t]
            ch[("m2", t)] = draw(probs_b0[(t, "b0", "med")], U[next(iu)])
        pdraw = {"pi": (ch["a"], draw(refs["pi"], U[next(iu)]))}
        for k in ref_extra:  # v7.4: own stream per reference, so the main stream (w, U) does not depend on the options run
            Ue = np.random.default_rng([P.STEP5_V7_SEED.value, r, zlib.crc32(k.encode())]).random((2, n))
            pdraw[k] = (draw(refs[k], Ue[0]), draw(refs[k], Ue[1]))
        for sc, spec in S.items():
            agg = lambda c, hv=True: player_level(spec, d, c, w, pl, half, nP, hv)  # noqa: E731
            Sk = {k: agg(c, False) for k, c in ch.items()}  # agents: only the full score is used
            mS = {k: np.nanmean(v[0]) for k, v in Sk.items()}
            a1, a2 = pdraw[spec.ref_key]
            Sa1, Sa2 = agg(a1), agg(a2, False)
            mA1, mA2 = np.nanmean(Sa1[0]), np.nanmean(Sa2[0])
            real_full, real_h = agg(ci)
            # V1 per truth: observed terms r0, r1 and their null analogues n0, n1 (v7.3 A5)
            for t in TN:
                dmed = mS[(t, "b0", "med")] - mS["a'"]
                top = (t, "hi", "{}") if skill[t]["hi"] is not None else None
                for gk, g0 in (("lo", "b"), ("med", "a'"), ("hi", "c")):
                    row[f"{sc}|{t}|dskill_{gk}"] = mS[(t, "hi", gk)] - mS[g0] if top else np.nan
                taus = []
                lv_keys = [lv for lv in ("lo", "b0", "hi") if lv == "b0" or skill[t][lv] is not None]
                for gk, g0 in (("lo", "b"), ("med", "a'"), ("hi", "c")):
                    mat = np.column_stack([Sk[g0][0]] + [Sk[(t, lv, gk)][0] for lv in lv_keys])
                    okm = np.isfinite(mat).all(1)
                    lvl = np.arange(mat.shape[1])
                    taus.append(np.nanmean([kendalltau(lvl, mrow)[0] for mrow in mat[okm]]))
                row[f"{sc}|{t}|kendall"] = float(np.nanmean(taus))
                row[f"{sc}|{t}|level_order_ok"] = float(all(
                    skill[t][lv] is None or (skill[t]["lo"] < b0r[t] if lv == "lo" else b0r[t] < skill[t]["hi"])
                    for lv in ("lo", "hi")))
                row[f"{sc}|{t}|r0"] = (mS["b"] - mS["c"]) / dmed
                row[f"{sc}|{t}|r1"] = (mS[(t, "b0", "lo")] - mS[(t, "b0", "hi")]) / dmed
                row[f"{sc}|{t}|n0"] = abs(mA1 - mA2) / dmed
                row[f"{sc}|{t}|n1"] = abs(mS[(t, "b0", "med")] - mS[("m2", t)]) / dmed
            # V2 (v7.3 A1): centring and the reliable-variance difference dA
            relR, varR = rel_var(real_full, real_h)
            relP, varP = rel_var(*Sa1)
            row[f"{sc}|V2_mean"] = mA1
            row[f"{sc}|V2_mean_over_sdtrue"] = mA1 / np.sqrt(varR * relR) if relR > 0 else np.nan
            row[f"{sc}|V2_relvar_real"] = relR * varR
            row[f"{sc}|V2_relvar_placebo"] = relP * varP
            row[f"{sc}|V2_dA"] = relP * varP - relR * varR
            row[f"{sc}|rel_real"] = relR
            # V3 (v7.3 A2): raw rho, null from independent draws, same-draw coupling; reliabilities reported apart
            row[f"{sc}|V3_relS"] = sb_spear(real_h)
            for xn, X in risk_tabs.items():
                xf, xh = mean_agg(X[rr, ci], w, pl, half, nP)
                row[f"{sc}|V3_{xn}_rho"] = spear(real_full, xf)
                row[f"{sc}|V3_{xn}_relX"] = sb_spear(xh)
                row[f"{sc}|V3_{xn}_null"] = spear(Sa1[0], mean_agg(X[rr, a2], w, pl, half, nP)[0])
                row[f"{sc}|V3_{xn}_coupling"] = spear(Sa1[0], mean_agg(X[rr, a1], w, pl, half, nP)[0])
        rows.append(row)
        if r == 0:
            log(f"replicate 1 done in {time.perf_counter() - t1:.1f} s")
    rep = pd.DataFrame(rows)
    sec_rep = (time.perf_counter() - t1) / R
    log(f"{R} replicates in {time.perf_counter() - t1:.1f} s ({sec_rep:.2f} s each)")
    for t in TN:
        L(f"STEP5_V7_LEARNED_beta0_{t}_CI", tuple(np.quantile(rep[f"beta0_{t}"], [(1 - CIL) / 2, (1 + CIL) / 2])),
          f"percentile {CIL:g} over the {R} replicate refits (v7.3 A3.3)" + (" [FIXED: sensitivity]" if beta0_fixed else ""))

    # ---------------- usable truths (O0 positive control) and the symmetric bias / null (v7.3 A3, A5)
    a_ = (1 - CIL) / 2

    def ci_(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return (float(np.median(x)), float(np.quantile(x, a_)), float(np.quantile(x, 1 - a_))) if len(x) else (np.nan,) * 3

    def v1a(sc, t):
        return all(ci_(rep[f"{sc}|{t}|{k}"])[1] > 0 for k in ("dskill_lo", "dskill_med", "dskill_hi", "kendall"))

    o0 = [s.name for s in specs if s.option == "O0"][0]
    usable = [t for t in TN if v1a(o0, t)]
    log(f"usable truths (O0 passes V1a): {usable}; not usable: {[t for t in TN if t not in usable]}")
    for sc in S:
        rep[f"{sc}|bias"] = rep[[f"{sc}|{t}|{q}" for t in usable for q in ("r0", "r1")]].abs().max(1) if usable else np.nan
        rep[f"{sc}|null_bias"] = rep[[f"{sc}|{t}|{q}" for t in usable for q in ("n0", "n1")]].max(1) if usable else np.nan

    # ---------------- V4 (BCa, paired differences) and V5 (diagnostic) on real data
    t2 = time.perf_counter()
    eng = G.EngineJ(mids, pid)
    if pretest:
        eng.mult = np.vstack([eng.mult[:Bb + 1], eng.mult[P.STEP5_BOOT_B.value + 1:]])
    Bsave = P.STEP5_BOOT_B.value

    def bca_(rep_):
        if pretest:  # bca() reads STEP5_BOOT_B for the bootstrap / jackknife split
            th, bt, jk = rep_[0], rep_[1:Bb + 1], rep_[Bb + 1:]
            return G.bca(np.concatenate([[th], bt, np.full(Bsave - Bb, np.nan), jk]))
        return G.bca(rep_)

    df = ps.assign(player=pid, **{sc: S[sc].pass_score(d, ci) for sc in S if S[sc].player_score is None})
    emi = np.searchsorted(eng.mu, mids)
    v45, sbrows = [], {}
    for sc, spec in S.items():
        for sp in ("period", "oddeven"):
            if spec.player_score is None:
                SN = eng.agg(df, [sc], sp)[0][sc]
                H1, H2, _ = G.Engine.scores(SN, nmin[sp])
                sbr = G.sb(G.rowcorr(H1, H2))
            else:  # generic path for player-level scores: hook per bootstrap / jackknife row, same validity rule
                unit = np.searchsorted(eng.pu, pid)
                hv = eng.halves(ps.assign(pl=unit), sp)
                sbr = np.full(eng.mult.shape[0], np.nan)
                for bi in range(eng.mult.shape[0]):
                    wb = eng.mult[bi][emi]
                    _, hh = spec.player_score(d, ci, wb, unit, hv, len(eng.pu))
                    okh = np.isfinite(hv)
                    Nh = np.bincount(unit[okh] * 2 + hv[okh].astype(int), wb[okh], minlength=2 * len(eng.pu))
                    Nh = Nh.reshape(-1, 2)
                    # validity as Engine.scores: weighted half counts >= n_min (pass weights = match multiplicity)
                    hh = np.where(((Nh >= nmin[sp]) & (Nh > 0)).all(1)[:, None], hh, np.nan)
                    sbr[bi] = G.sb(G.rowcorr(hh[None, :, 0], hh[None, :, 1]))[0]
            sbrows[(sc, sp)] = sbr
            v45.append({"score": sc, "test": f"V4 rel {sp}", **dict(zip(("value", "lo", "hi"), bca_(sbr)))})
        if spec.player_score is not None:
            v45.append({"score": sc, "test": "V5 b (diagnostic)", "value": np.nan, "lo": np.nan, "hi": np.nan})
            continue
        cols = [sc, "real_ev", "xpass", "pass_epv_total", "ball_x_ctx"]
        A = eng.agg(df, cols, "period")[0]
        H = {c: G.Engine.scores(A[c], nmin["period"])[:2] for c in cols}
        nb = H[sc][0].shape[0]
        bs, rely = np.full(nb, np.nan), np.full(nb, np.nan)
        for bi in range(nb):
            ests = []
            for a_h, b_h in ((0, 1), (1, 0)):
                Xs = [H[sc][a_h][bi], H["xpass"][a_h][bi], H["pass_epv_total"][a_h][bi], H["ball_x_ctx"][b_h][bi]]
                Y = H["real_ev"][b_h][bi]
                ok = np.isfinite(Y) & np.all([np.isfinite(x) for x in Xs], 0)
                if ok.sum() < 10:
                    continue
                Zs = np.column_stack([(x[ok] - x[ok].mean()) / x[ok].std() for x in Xs])
                Ys = (Y[ok] - Y[ok].mean()) / Y[ok].std()
                ests.append(np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), Zs]), Ys, rcond=None)[0][1])
            bs[bi] = np.mean(ests) if len(ests) == 2 else np.nan
            rs = [(H["real_ev"][h][bi], [H["xpass"][h][bi], H["pass_epv_total"][h][bi], H["ball_x_ctx"][h][bi]])
                  for h in (0, 1)]
            ok = np.isfinite(rs[0][0]) & np.isfinite(rs[1][0]) & np.all([np.isfinite(x) for _, xc in rs for x in xc], 0)
            if ok.sum() >= 10:
                e0 = G.ols_resid(rs[0][0][ok], np.column_stack([x[ok] for x in rs[0][1]]))
                e1 = G.ols_resid(rs[1][0][ok], np.column_stack([x[ok] for x in rs[1][1]]))
                rely[bi] = G.sb(np.corrcoef(e0, e1)[0, 1])
        v45.append({"score": sc, "test": "V5 b (diagnostic)", **dict(zip(("value", "lo", "hi"), bca_(bs)))})
        v45.append({"score": sc, "test": "V5 rel of Y_B residualised (diagnostic)",
                    **dict(zip(("value", "lo", "hi"), bca_(rely)))})
    names = list(S)
    for i, s1 in enumerate(names):  # paired V4 differences (tie-break input, v7.3 A4)
        for s2 in names[i + 1:]:
            for sp in ("period", "oddeven"):
                v45.append({"score": f"{s1}-{s2}", "test": f"V4 rel {sp} paired difference",
                            **dict(zip(("value", "lo", "hi"), bca_(sbrows[(s1, sp)] - sbrows[(s2, sp)])))})
    v45 = pd.DataFrame(v45)
    log(f"V4/V5 BCa in {time.perf_counter() - t2:.1f} s")

    # ---------------- summaries, MC check, null percentiles
    def mcse(x, qq):  # MC SE of a percentile bound, by resampling replicates (check of STEP5_V7_REPS)
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        rg = np.random.default_rng(P.STEP5_V7_SEED.value)
        return float(np.std([np.quantile(rg.choice(x, len(x)), qq) for _ in range(200)]))

    summ = []
    for col in rep.columns[1:]:
        med, lo, hi = ci_(rep[col])
        se_lo, se_hi = mcse(rep[col], a_), mcse(rep[col], 1 - a_)
        summ.append({"stat": col, "median": med, "lo": lo, "hi": hi, "q_upper_onesided": float(
            np.nanquantile(rep[col], CIL)), "mcse_lo": se_lo, "mcse_hi": se_hi,
            "mc_ok": max(se_lo, se_hi) < (hi - lo) / 2 / 10})
    summ = pd.DataFrame(summ)
    perc = []
    for sc in S:
        for stat, o_, n_ in [("V1b bias (worst case, usable truths)", rep[f"{sc}|bias"], rep[f"{sc}|null_bias"])] + \
                [(f"|{q}| {t}", rep[f"{sc}|{t}|{q}"].abs(), rep[f"{sc}|{t}|n{q[1]}"]) for t in usable for q in ("r0", "r1")] + \
                [(f"|rho| vs {xn}", rep[f"{sc}|V3_{xn}_rho"].abs(), rep[f"{sc}|V3_{xn}_null"].abs()) for xn in risk_tabs]:
            o_, n_ = np.asarray(o_, float), np.asarray(n_, float)
            perc.append({"score": sc, "stat": stat, "obs_median": np.nanmedian(o_), "null_q": np.nanquantile(n_, CIL),
                         "percentile": float(np.nanmean(n_ < np.nanmedian(o_)))})
    perc = pd.DataFrame(perc)
    perc["beyond_chance"] = perc["obs_median"] > perc["null_q"]

    # ---------------- eligibility and comparative selection (v7.3 A4 / STEP5_V7_ELIGIBLE_V73)
    V4 = v45.set_index(["score", "test"])
    elig = []
    for sc, spec in S.items():
        e = {"score": sc, "option": spec.option, "role": spec.role}
        for t in TN:
            e[f"V1a_{t}"] = v1a(sc, t)
        e["V1a_usable"] = all(e[f"V1a_{t}"] for t in usable) and bool(usable)
        m_, lo_, hi_ = ci_(rep[f"{sc}|V2_mean"])
        e["V2i"] = lo_ <= 0 <= hi_
        e["V2ii_dA_upper"] = float(np.nanquantile(rep[f"{sc}|V2_dA"], CIL))
        e["V2ii"] = e["V2ii_dA_upper"] < 0
        e["V2ii_share_of_medians"] = float(np.nanmedian(rep[f"{sc}|V2_relvar_placebo"]) /
                                           np.nanmedian(rep[f"{sc}|V2_relvar_real"]))  # descriptive only
        e["V4"] = all(V4.loc[(sc, f"V4 rel {sp}"), "lo"] > 0 for sp in ("period", "oddeven"))
        e["eligible"] = e["V1a_usable"] and e["V2i"] and e["V2ii"] and e["V4"]
        e["bias_median"] = float(np.nanmedian(rep[f"{sc}|bias"]))
        elig.append(e)
    elig = pd.DataFrame(elig)
    pool = [r_["score"] for _, r_ in elig.iterrows() if r_["role"] == "rank" and (r_["eligible"] or r_["option"] == "O0")]
    sel = []
    if len(pool) >= 1:
        Bm = np.column_stack([rep[f"{s}|bias"].to_numpy() for s in pool])
        pwin = np.bincount(np.nanargmin(Bm, 1), minlength=len(pool)) / len(Bm)
        lead = pool[int(np.argmax(pwin))]
        tied = [lead]
        for j, s in enumerate(pool):
            sel.append({"score": s, "P_win": pwin[j]})
            if s != lead:
                dlo, dhi = np.nanquantile(rep[f"{lead}|bias"] - rep[f"{s}|bias"], [a_, 1 - a_])
                sel[-1].update({"d_lead_lo": dlo, "d_lead_hi": dhi})
                if dhi >= 0:
                    tied.append(s)
        o0_in = any(S[s].option == "O0" for s in tied)
        log(f"ranking pool {pool}; leader {lead}; tied set {tied}; O0 in tied set or leader: {o0_in} "
            f"-> {'no new score selected (STEP5_V7_O0_COMPARATOR)' if o0_in else 'tie-break by V4 then TIE_ORDER'}")
    sel = pd.DataFrame(sel)

    pd.set_option("display.width", 220)
    for nm, t_ in (("summary", summ), ("null", perc), ("v4v5", v45), ("eligibility", elig), ("ranking", sel)):
        print(f"--- {nm}")
        print(t_.to_string(index=False))
        t_.to_csv(OUT / f"{tag}_{nm}{sfx}.csv", index=False)
    rep.to_csv(OUT / f"{tag}_replicates{sfx}.csv", index=False)
    pd.DataFrame(learned + ctx.get("learned", [])).to_csv(OUT / f"{tag}_constants{sfx}.csv", index=False)
    if pretest:  # hook self-test: the player-level path must reproduce D
        cols = [c for c in rep.columns if c.startswith("D|")]
        dev = max(np.nanmax(np.abs(rep[c].to_numpy() - rep["D_hooktest|" + c[2:]].to_numpy())) for c in cols)
        dv4 = max(abs(V4.loc[("D", f"V4 rel {sp}"), "value"] - V4.loc[("D_hooktest", f"V4 rel {sp}"), "value"])
                  for sp in ("period", "oddeven"))
        log(f"HOOK SELF-TEST: max |D - D_hooktest| replicates {dev:.2e}, V4 {dv4:.2e}")
        log(f"estimated full run: {sec_rep:.2f} s/replicate x {P.STEP5_V7_REPS.value} = "
            f"{sec_rep * P.STEP5_V7_REPS.value / 60:.0f} min for the current scores (+ V4/V5 BCa)")
    log(f"done, total {time.perf_counter() - T0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretest", action="store_true")
    ap.add_argument("--beta0-fixed", action="store_true")
    ap.add_argument("--tag", default="step5_v73", help="output prefix (v7.4 runs: step5_v74 or step5_v74_<name>)")
    ap.add_argument("--options", default=None,
                    help="comma list of option specs from step5_v7_options (default STEP5_V7_V74_OPTIONS)")
    a = ap.parse_args()
    out_ = OUT / f"{a.tag}_summary{'_pretest' if a.pretest else ''}{'_b0fixed' if a.beta0_fixed else ''}.csv"
    assert not out_.exists(), f"{out_} exists: choose another --tag (no overwrite)"
    main(a.pretest, a.beta0_fixed, a.tag, None if a.options is None else [x for x in a.options.split(",") if x])
