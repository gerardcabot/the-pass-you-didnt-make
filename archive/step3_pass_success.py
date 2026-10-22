"""Step 3: own P(success) per pass option with a physical interception model (Spearman 2018 style), LOMO-CV.

Model (all 22 players, passer excluded; coordinates from step 1, passing team attacks +x):
  ball   straight line from the ball (passer if missing) to the target; flight time T(d) = t0 + d / v_ball, with
         (t0, v_ball) fitted by median regression on the reception lag of completed passes (outcome-free given
         completion); along the path s(t)/d = (1 - exp(-k t)) / (1 - exp(-k T)) (k = deceleration shape).
  player Spearman time to intercept a point r: tau = t_react + |r - (p + v t_react)| / v_max;
         availability a(t) = sigmoid(pi / (sqrt(3) sigma) * (t - tau(ball point at t))).
  control competing hazards h_j(t) = lambda_side * a_j(t) along the flight and then at the target (ball assumed to
         stop there) until T + POST_S; P_j = probability that player j is the first to control.
         P(success) = P_receiver; P_team = any attacker first. Unclaimed mass counts as failure.
Targets: "feet" = receiver position at the decision frame; "space" = receiver position at ball arrival under his
current velocity, fixed point t* = T(|x_r + v_r t* - b|), run time capped at MAX_RUN_S.
Variants: literature parameters (Spearman / Shaw reference implementation, 15 m/s ball), fitted by maximum likelihood
on executed passes (receiver = player_targeted_id, outcome successful vs not), fitted + Platt calibration in-fold;
a gradient-boosting comparator (secondary). Everything evaluated leave-one-match-out (20 folds).
Censoring: fitting (and T(d)) on executed passes reintroduces part of the censoring that the physics-first choice
avoids: parameters are tuned on options players chose.

Run:  <python> -u archive/step3_pass_success.py   (about 1 h with 3 workers)
Writes
  outputs/cache/step3_option_psuccess.parquet  every candidate (all options, both targets): out-of-fold and
                                               full-data P(success), P_team, target point, flight time
  outputs/step3_params.csv                     ball model fit and physical parameters (literature, full fit, per fold)
  outputs/step3_metrics.csv                    executed passes, OOF: Brier, log-loss, AUC, ECE, calibration slope /
                                               intercept per model vs SkillCorner on the same passes
  outputs/step3_breakdown.csv                  same metrics by distance band, receiver detected, high_pass
  outputs/step3_reliability.csv                reliability diagram data (10 bins) per model
  outputs/step3_reliability.png                reliability diagram
  outputs/step3_rank_agreement.csv             Spearman correlation with SkillCorner xpass over options
  outputs/step3_target_check.csv               completed passes: distance target -> actual reception, by band
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup import params as P  # noqa: E402

CACHE = OUTPUT_DIR / "cache"
KEY = ["match_id", "event_id"]
DT = P.V1_DT.value            # s, integration step
POST_S = P.V1_POST_S.value    # [REGLA] s of control competition at the target after the ball arrives
MAX_RUN_S = P.V1_MAX_RUN_S.value  # [REGLA] cap on the receiver run time for the "space" target
MAX_REC_LAG_S = P.V1_MAX_REC_LAG_S.value  # receptions used for T(d): next possession within 5 s (as step 2)
CHUNK = P.V1_CHUNK.value
N_WORKERS = int(os.environ.get("STEP3_WORKERS", 3))  # each worker holds a copy of the executed-pass arrays; 6 ran the machine out of memory
MAXITER_FULL = P.V1_MAXITER_FULL.value  # Nelder-Mead iterations, full-data fit
MAXITER_FOLD = P.V1_MAXITER_FOLD.value  # per LOMO fold, warm-started at the full-data fit
EPS = 1e-6
TABLE_BANDS = P.V2_TABLE_BANDS.value
TABLE_BAND_LABELS = P.V2_TABLE_BAND_LABELS.value
# physical parameters: t_react (s), v_max (m/s), sigma (s), lambda_att (1/s), kappa_def (lambda_def/lambda_att),
# k (1/s, ball deceleration shape)
PNAMES = ["t_react", "v_max", "sigma", "lambda_att", "kappa_def", "k_decel"]
# Spearman 2018 / Shaw's reference implementation (kappa_def = 1); ball 15 m/s, no deceleration, no offset
LIT = P.V1_LIT.value
LIT_BALL = P.V1_LIT_BALL.value
BOUNDS = P.V1_BOUNDS.value


# ----------------------------------------------------------------------------------------------- data
def base_passes() -> pd.DataFrame:
    p = pd.read_parquet(CACHE / "step1_passes.parquet")
    keep = ~p["set_play_phase"] & ~p["restart_taker_like"] & ~p["offside"] & p["passer_present"]
    p = p[keep].reset_index(drop=True)
    p["bx"] = p["ball_x"].fillna(p["passer_x"])
    p["by"] = p["ball_y"].fillna(p["passer_y"])
    p["pidx"] = np.arange(len(p))
    return p


def player_arrays(p: pd.DataFrame):
    """(n_pass, 22) arrays: x, y, vx, vy, attacker, passer, valid, player_id."""
    pl = pd.read_parquet(CACHE / "step1_players.parquet").merge(p[KEY + ["pidx"]], on=KEY)
    pl = pl.sort_values(["pidx", "is_attacker", "player_id"], ascending=[True, False, True])
    pl["slot"] = pl.groupby("pidx").cumcount()
    n, m = len(p), int(pl["slot"].max()) + 1
    out = {}
    for c, fill in [("x", 0.0), ("y", 0.0), ("vx", 0.0), ("vy", 0.0)]:
        a = np.full((n, m), fill)
        a[pl["pidx"], pl["slot"]] = pl[c].fillna(0.0).to_numpy()
        out[c] = a
    for c in ["is_attacker", "is_passer"]:
        a = np.zeros((n, m), bool)
        a[pl["pidx"], pl["slot"]] = pl[c].to_numpy()
        out[c] = a
    out["valid"] = np.zeros((n, m), bool)
    out["valid"][pl["pidx"], pl["slot"]] = pl[["x", "y"]].notna().all(axis=1).to_numpy()
    out["player_id"] = np.full((n, m), -1, np.int64)
    out["player_id"][pl["pidx"], pl["slot"]] = pl["player_id"].to_numpy()
    return out, pl[["pidx", "player_id", "slot"]]


# ----------------------------------------------------------------------------------------------- physics
def flight_time(d, ball):
    return ball["t0"] + d / ball["v_ball"]


def targets(o: pd.DataFrame, ball: dict):
    """Target points and flight times for 'feet' and 'space' (fixed point on the receiver's run, capped)."""
    bx, by = o["bx"].to_numpy(), o["by"].to_numpy()
    x, y, vx, vy = (o[c].to_numpy(float) for c in ["x", "y", "vx", "vy"])
    vx, vy = np.nan_to_num(vx), np.nan_to_num(vy)
    res = {}
    d = np.hypot(x - bx, y - by)
    res["feet"] = (x, y, flight_time(d, ball), np.zeros_like(d))
    t = flight_time(d, ball)
    for _ in range(50):
        tc = np.clip(t, 0, MAX_RUN_S)
        tx, ty = x + vx * tc, y + vy * tc
        t_new = flight_time(np.hypot(tx - bx, ty - by), ball)
        if np.max(np.abs(t_new - t)) < 1e-4:
            t = t_new
            break
        t = t_new
    tc = np.clip(t, 0, MAX_RUN_S)
    tx, ty = x + vx * tc, y + vy * tc
    res["space"] = (tx, ty, flight_time(np.hypot(tx - bx, ty - by), ball), tc)
    return res


def simulate(par: dict, b0x, b0y, tx, ty, T, pidx, col, PA):
    """Competing-hazard control along the ball path then at the target. Returns P_receiver, P_team, P_opp."""
    n = len(b0x)
    p_rec, p_team, p_opp = np.zeros(n), np.zeros(n), np.zeros(n)
    beta = np.pi / (np.sqrt(3.0) * par["sigma"])
    k = par["k_decel"]
    for s in range(0, n, CHUNK):
        sl = slice(s, s + CHUNK)
        pi = pidx[sl]
        px, py = PA["x"][pi], PA["y"][pi]
        qx = px + PA["vx"][pi] * par["t_react"]
        qy = py + PA["vy"][pi] * par["t_react"]
        att = PA["is_attacker"][pi]
        lam = np.where(att, par["lambda_att"], par["lambda_att"] * par["kappa_def"])
        lam = np.where(PA["valid"][pi] & ~PA["is_passer"][pi], lam, 0.0)
        is_rec = np.zeros_like(att)
        is_rec[np.arange(len(pi)), col[sl]] = True
        Tc = T[sl]
        bx0, by0, dx, dy = b0x[sl], b0y[sl], tx[sl] - b0x[sl], ty[sl] - b0y[sl]
        denom = (1 - np.exp(-k * Tc)) if k > 1e-6 else Tc
        S = np.ones(len(pi))
        acc = np.zeros(px.shape)
        n_steps = int(np.ceil((Tc.max() + POST_S) / DT))
        for m in range(n_steps):
            t = (m + 0.5) * DT
            if k > 1e-6:
                frac = np.where(t < Tc, (1 - np.exp(-k * t)) / np.maximum(denom, EPS), 1.0)
            else:
                frac = np.minimum(t / np.maximum(Tc, EPS), 1.0)
            frac = np.where(t < Tc + POST_S, frac, np.nan)  # stop each option at its own horizon
            cx, cy = bx0 + frac * dx, by0 + frac * dy
            dist = np.hypot(cx[:, None] - qx, cy[:, None] - qy)
            tau = par["t_react"] + dist / par["v_max"]
            a = 1.0 / (1.0 + np.exp(-np.clip(beta * (t - tau), -50, 50)))
            h = np.nan_to_num(lam * a)
            H = h.sum(1)
            pc = S * (1 - np.exp(-H * DT))
            acc += (pc / np.maximum(H, EPS))[:, None] * h
            S = S * np.exp(-H * DT)
        p_rec[sl] = acc[is_rec]
        p_team[sl] = (acc * att).sum(1)
        p_opp[sl] = (acc * ~att).sum(1)
    return p_rec, p_team, p_opp


# ----------------------------------------------------------------------------------------------- fitting
def to_vec(par):
    return np.array([np.log(par[n] + (0.05 if n == "k_decel" else 0.0)) for n in PNAMES])


def from_vec(v):
    par = {n: float(np.exp(x)) for n, x in zip(PNAMES, v)}
    par["k_decel"] = max(par["k_decel"] - 0.05, 0.0)
    for n, (lo, hi) in BOUNDS.items():
        par[n] = float(np.clip(par[n], lo, hi))
    return par


def nll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_params(ex: pd.DataFrame, PA, tgt_name: str, ball: dict, start: dict, maxiter: int):
    tg = ex[[f"{tgt_name}_tx", f"{tgt_name}_ty", f"{tgt_name}_T"]].to_numpy().T
    args = (ex["bx"].to_numpy(), ex["by"].to_numpy(), tg[0], tg[1], tg[2], ex["pidx"].to_numpy(),
            ex["col"].to_numpy(), PA)
    y = ex["succ"].to_numpy()

    def f(v):
        return nll(simulate(from_vec(v), *args)[0], y)

    r = minimize(f, to_vec(start), method="Nelder-Mead",
                 options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-6, "adaptive": True})
    return from_vec(r.x), r.fun, r.nfev


def fit_job(job):
    """Worker: (label, fold, executed rows with target columns renamed, PA, target name, ball, start, maxiter)."""
    label, fold, ex, PA, name, ball, start, maxiter = job
    par, f, nfev = fit_params(ex, PA, name, ball, start, maxiter)
    return label, fold, par, f, nfev


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def platt_fit(p, y):
    lr = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
    return lr.coef_[0, 0], lr.intercept_[0]


def platt_apply(p, ab):
    return 1 / (1 + np.exp(-(ab[0] * logit(p) + ab[1])))


# ----------------------------------------------------------------------------------------------- metrics
def ece(p, y, bins=10):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any())


def cal_slope(p, y):
    X = sm.add_constant(logit(p))
    try:
        r = sm.GLM(y, X, family=sm.families.Binomial()).fit()
        return r.params[1], r.params[0]
    except Exception:
        return np.nan, np.nan


def metrics(p, y) -> dict:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    sl, ic = cal_slope(p, y)
    return {"n": len(y), "success_rate": y.mean(), "mean_p": p.mean(), "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, np.clip(p, 1e-4, 1 - 1e-4), labels=[0, 1]),
            "auc": roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan, "ece_10": ece(p, y),
            "cal_slope": sl, "cal_intercept": ic}


def reliability(p, y, bins=10):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return pd.DataFrame({"bin": np.arange(bins), "bin_lo": np.arange(bins) / bins,
                         "n": [(b == i).sum() for i in range(bins)],
                         "mean_p": [p[b == i].mean() if (b == i).any() else np.nan for i in range(bins)],
                         "obs_rate": [y[b == i].mean() if (b == i).any() else np.nan for i in range(bins)]})


# ----------------------------------------------------------------------------------------------- features
def path_features(o: pd.DataFrame, PA, tx, ty):
    """Nearest opponent to the pass segment, opponents within 3 m of it, nearest opponent to the target."""
    pi = o["pidx"].to_numpy()
    bx, by = o["bx"].to_numpy(), o["by"].to_numpy()
    ox = np.where(PA["valid"][pi] & ~PA["is_attacker"][pi], PA["x"][pi], np.nan)
    oy = np.where(PA["valid"][pi] & ~PA["is_attacker"][pi], PA["y"][pi], np.nan)
    dx, dy = (tx - bx)[:, None], (ty - by)[:, None]
    L2 = np.maximum(dx ** 2 + dy ** 2, EPS)
    u = np.clip(((ox - bx[:, None]) * dx + (oy - by[:, None]) * dy) / L2, 0, 1)
    dseg = np.hypot(ox - (bx[:, None] + u * dx), oy - (by[:, None] + u * dy))
    dtgt = np.hypot(ox - tx[:, None], oy - ty[:, None])
    return np.nanmin(dseg, 1), np.nansum(dseg < 3, 1), np.nanmin(dtgt, 1)


# ----------------------------------------------------------------------------------------------- main
def main():
    t_start = time.time()
    p = base_passes()
    PA, slots = player_arrays(p)
    o = pd.read_parquet(CACHE / "step2_options.parquet")
    o = o.merge(p[KEY + ["pidx", "bx", "by", "high_pass", "player_targeted_xpass_completion"]], on=KEY)
    o = o.merge(slots, on=["pidx", "player_id"], how="left").rename(columns={"slot": "col"})
    assert o["col"].notna().all()
    o["col"] = o["col"].astype(int)
    o["succ"] = (o["pass_outcome"] == "successful").astype(float)  # not "y": that is the coordinate
    print(f"passes {len(p)}, options {len(o)}, executed with receiver {int(o['is_receiver'].sum())}")

    # ---- ball flight model from completed passes: median regression of reception lag on distance
    rc = pd.read_parquet(CACHE / "step2_receptions.parquet").merge(p[KEY + ["bx", "by", "high_pass"]], on=KEY)
    rc["t_lag"] = rc["rec_lag_frames"] / 10.0
    rc["d_rec"] = np.hypot(rc["x_rec_event"] - rc["bx"], rc["y_rec_event"] - rc["by"])
    rr = rc[rc["rec_ok"] & (rc["t_lag"] <= MAX_REC_LAG_S) & rc["d_rec"].notna()]
    qr = sm.QuantReg(rr["t_lag"], sm.add_constant(rr["d_rec"])).fit(q=0.5)
    ball_fit = dict(t0=float(qr.params["const"]), v_ball=float(1 / qr.params["d_rec"]))
    print("ball fit", ball_fit, "n", len(rr))
    param_rows = [{"model": "ball_flight_median_regression", "fold": "all", "n": len(rr), **ball_fit,
                   "mae_s": float(np.abs(rr["t_lag"] - flight_time(rr["d_rec"], ball_fit)).mean())}]

    # targets for both ball models
    for tag, ball in [("lit", LIT_BALL), ("fit", ball_fit)]:
        for name, (tx, ty, T, trun) in targets(o, ball).items():
            o[f"{tag}_{name}_tx"], o[f"{tag}_{name}_ty"], o[f"{tag}_{name}_T"] = tx, ty, T
            o[f"{tag}_{name}_trun"] = trun

    # ---- target check: which target predicts where completed passes arrive
    rec = o[o["is_receiver"] & (o["pass_outcome"] == "successful")].merge(
        rc[KEY + ["x_rec_event", "y_rec_event", "rec_ok"]], on=KEY)
    rec["tband"] = pd.cut(rec["dist"], TABLE_BANDS, labels=TABLE_BAND_LABELS, right=False)
    trows = []
    for lv, g in [("all", rec)] + [(str(k), v) for k, v in rec.groupby("tband", observed=True)]:
        r = {"band": lv, "n": len(g)}
        for name in ["feet", "space"]:
            e = np.hypot(g[f"fit_{name}_tx"] - g["x_rec_event"], g[f"fit_{name}_ty"] - g["y_rec_event"])
            r[f"{name}_median_err_m"], r[f"{name}_mean_err_m"] = e.median(), e.mean()
            r[f"{name}_p90_err_m"] = e.quantile(0.9)
        ef = np.hypot(g["fit_feet_tx"] - g["x_rec_event"], g["fit_feet_ty"] - g["y_rec_event"])
        es = np.hypot(g["fit_space_tx"] - g["x_rec_event"], g["fit_space_ty"] - g["y_rec_event"])
        r["pct_space_closer"] = 100 * (es < ef).mean()
        trows.append(r)
    pd.DataFrame(trows).to_csv(OUTPUT_DIR / "step3_target_check.csv", index=False)
    print(pd.DataFrame(trows).round(2).to_string())

    ex_mask = o["is_receiver"].to_numpy()
    matches = np.sort(o["match_id"].unique())

    def run(par, tag, name, rows):
        return simulate(par, rows["bx"].to_numpy(), rows["by"].to_numpy(), rows[f"{tag}_{name}_tx"].to_numpy(),
                        rows[f"{tag}_{name}_ty"].to_numpy(), rows[f"{tag}_{name}_T"].to_numpy(),
                        rows["pidx"].to_numpy(), rows["col"].to_numpy(), PA)

    # ---- literature parameters (no fitting)
    for name in ["feet", "space"]:
        t0 = time.time()
        pr, pt, _ = run(LIT, "lit", name, o)
        o[f"p_lit_{name}"], o[f"pteam_lit_{name}"] = pr, pt
        print(f"lit {name}: {time.time() - t0:.1f}s for {len(o)} options")
    param_rows.append({"model": "literature", "fold": "-", **LIT, **LIT_BALL})

    # ---- full-data fit (warm start for folds), then LOMO refits; fits run in parallel processes
    ex_cols = ["bx", "by", "pidx", "col", "succ", "match_id"]

    def ex_rows(mask, name):
        return o.loc[mask, ex_cols + [f"fit_{name}_{c}" for c in ["tx", "ty", "T"]]].rename(
            columns={f"fit_{name}_{c}": f"{name}_{c}" for c in ["tx", "ty", "T"]})

    full = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        jobs = [("full", "all", ex_rows(ex_mask, n), PA, n, ball_fit, LIT, MAXITER_FULL) for n in ["feet", "space"]]
        for (label, fold, exr, _, n, *_), (_, _, par, f, nfev) in zip(jobs, pool.map(fit_job, jobs)):
            full[n] = par
            print(f"full fit {n}: nll {f:.4f} nfev {nfev}", {k: round(v, 3) for k, v in par.items()})
            param_rows.append({"model": f"fitted_{n}", "fold": "all", "n": len(exr), "nll": f, "nfev": nfev,
                               **par, **ball_fit})
        print(f"full fits done, {time.time() - t_start:.0f}s")
        jobs = [(n, int(mid), ex_rows(ex_mask & (o["match_id"] != mid).to_numpy(), n), PA, n, ball_fit, full[n],
                 MAXITER_FOLD) for mid in matches for n in ["feet", "space"]]
        fold_par = {}
        for label, fold, par, f, nfev in pool.map(fit_job, jobs):
            fold_par[(label, fold)] = par
            param_rows.append({"model": f"fitted_{label}", "fold": fold, "nll": f, "nfev": nfev, **par})
        print(f"fold fits done, {time.time() - t_start:.0f}s")

    # ---- LOMO predictions: Platt fitted in-fold on training executed passes, OOF prediction for every option
    for name in ["feet", "space"]:
        for c in ["p_fit", "pteam_fit", "p_cal", "pteam_cal"]:
            o[f"{c}_{name}"] = np.nan
    for mid in matches:
        tr = ex_mask & (o["match_id"] != mid).to_numpy()
        te = (o["match_id"] == mid).to_numpy()
        for name in ["feet", "space"]:
            par = fold_par[(name, int(mid))]
            ab = platt_fit(run(par, "fit", name, o[tr])[0], o.loc[tr, "succ"].to_numpy())
            pr, pt, _ = run(par, "fit", name, o[te])
            o.loc[te, f"p_fit_{name}"], o.loc[te, f"pteam_fit_{name}"] = pr, pt
            o.loc[te, f"p_cal_{name}"] = platt_apply(pr, ab)
            o.loc[te, f"pteam_cal_{name}"] = platt_apply(pt, ab)
    print(f"OOF predictions done, {time.time() - t_start:.0f}s")

    # ---- full-data predictions for every candidate (for downstream steps), with full-data Platt
    for name in ["feet", "space"]:
        pr, pt, po = run(full[name], "fit", name, o)
        ab = platt_fit(pr[ex_mask], o.loc[ex_mask, "succ"].to_numpy())
        o[f"p_full_{name}"], o[f"pteam_full_{name}"], o[f"popp_full_{name}"] = pr, pt, po
        o[f"p_fullcal_{name}"], o[f"pteam_fullcal_{name}"] = platt_apply(pr, ab), platt_apply(pt, ab)
        param_rows.append({"model": f"platt_full_{name}", "fold": "all", "platt_a": ab[0], "platt_b": ab[1]})

    # ---- learned comparator (secondary): HGB on a few features + physics P, LOMO
    tx, ty = o["fit_space_tx"].to_numpy(), o["fit_space_ty"].to_numpy()
    o["f_seg_opp"], o["f_n_opp_3m"], o["f_tgt_opp"] = path_features(o, PA, tx, ty)
    o["f_speed"] = np.hypot(o["vx"], o["vy"])
    feats = ["dist", "angle", "f_speed", "f_seg_opp", "f_n_opp_3m", "f_tgt_opp", "is_detected"]
    o["p_hgb"] = np.nan
    o["p_hgb_phys"] = np.nan
    for mid in matches:
        tr = ex_mask & (o["match_id"] != mid).to_numpy()
        te = (o["match_id"] == mid).to_numpy()
        for col, fs in [("p_hgb", feats), ("p_hgb_phys", feats + ["p_fit_space"])]:
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                               min_samples_leaf=50, random_state=0)
            m.fit(o.loc[tr, fs].astype(float), o.loc[tr, "succ"])
            o.loc[te, col] = m.predict_proba(o.loc[te, fs].astype(float))[:, 1]
    # note: p_fit_space inside p_hgb_phys is OOF for the test match but in-sample-ish for training rows of other folds

    # ---- evaluation on executed passes
    ex = o[ex_mask].copy()
    ex["sc"] = ex["player_targeted_xpass_completion"]
    models = {"lit_feet": "p_lit_feet", "lit_space": "p_lit_space", "fit_feet": "p_fit_feet",
              "fit_space": "p_fit_space", "cal_feet": "p_cal_feet", "cal_space": "p_cal_space",
              "team_cal_space": "pteam_cal_space", "hgb_features": "p_hgb", "hgb_features_plus_phys": "p_hgb_phys"}
    sc_ok = ex["sc"].notna().to_numpy()
    print(f"executed passes {len(ex)}, with SkillCorner xpass {sc_ok.sum()}, missing {(~sc_ok).sum()}")
    mrows, rel = [], []
    for subset, msk in [("all_executed", np.ones(len(ex), bool)), ("same_passes_as_skillcorner", sc_ok)]:
        g = ex[msk]
        for mname, c in models.items():
            mrows.append({"subset": subset, "model": mname, **metrics(g[c], g["succ"])})
            if subset == "same_passes_as_skillcorner":
                rel.append(reliability(g[c].to_numpy(), g["succ"].to_numpy()).assign(model=mname))
        if subset == "same_passes_as_skillcorner":
            mrows.append({"subset": subset, "model": "skillcorner_xpass", **metrics(g["sc"], g["succ"])})
            rel.append(reliability(g["sc"].to_numpy(), g["succ"].to_numpy()).assign(model="skillcorner_xpass"))
    mt = pd.DataFrame(mrows)
    mt.to_csv(OUTPUT_DIR / "step3_metrics.csv", index=False)
    print(mt.round(4).to_string())
    rl = pd.concat(rel)
    rl.to_csv(OUTPUT_DIR / "step3_reliability.csv", index=False)

    # breakdowns (same passes as SkillCorner)
    ex["tband"] = pd.cut(ex["dist"], TABLE_BANDS, labels=TABLE_BAND_LABELS, right=False).astype(str)
    ex["receiver_detected"] = ex["is_detected"]
    brows = []
    g0 = ex[sc_ok]
    for by in ["tband", "receiver_detected", "high_pass"]:
        for lv, g in g0.groupby(by):
            for mname in ["lit_space", "fit_feet", "fit_space", "cal_feet", "cal_space", "hgb_features"]:
                brows.append({"by": by, "level": str(lv), "model": mname, **metrics(g[models[mname]], g["succ"])})
            brows.append({"by": by, "level": str(lv), "model": "skillcorner_xpass", **metrics(g["sc"], g["succ"])})
    bt = pd.DataFrame(brows)
    bt.to_csv(OUTPUT_DIR / "step3_breakdown.csv", index=False)

    # rank agreement with SkillCorner xpass across options
    arows = []
    has = o["sc_xpass_completion"].notna()
    for subset, msk in [("all_options_with_sc", has), ("unchosen_options_with_sc", has & ~o["is_receiver"]),
                        ("chosen_options_with_sc", has & o["is_receiver"])]:
        g = o[msk]
        for c in ["p_cal_feet", "p_cal_space", "p_lit_space", "p_hgb"]:
            rho = spearmanr(g[c], g["sc_xpass_completion"]).statistic
            # within-pass rank agreement (passes with >= 3 such options)
            w = [spearmanr(h[c], h["sc_xpass_completion"]).statistic
                 for _, h in g.groupby(KEY) if len(h) >= 3 and h["sc_xpass_completion"].nunique() > 1]
            arows.append({"subset": subset, "model": c, "n_options": len(g), "spearman_pooled": rho,
                          "n_passes_ge3": len(w), "spearman_within_pass_mean": np.nanmean(w) if w else np.nan})
    at = pd.DataFrame(arows)
    at.to_csv(OUTPUT_DIR / "step3_rank_agreement.csv", index=False)
    print(at.round(3).to_string())

    pd.DataFrame(param_rows).to_csv(OUTPUT_DIR / "step3_params.csv", index=False)

    # reliability PNG
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--")
    for mname in ["lit_space", "fit_space", "cal_feet", "cal_space", "skillcorner_xpass"]:
        r = rl[(rl["model"] == mname) & (rl["n"] >= 20)]
        ax.plot(r["mean_p"], r["obs_rate"], marker="o", ms=4, label=mname)
    ax.set_xlabel("mean predicted P(success)")
    ax.set_ylabel("observed completion rate")
    ax.set_title("Executed passes, out-of-fold (LOMO), same passes as SkillCorner")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step3_reliability.png", dpi=130)

    # ---- per-candidate output
    keep = (["match_id", "event_id", "player_id", "is_receiver", "offside", "is_detected", "dist", "sc_xpass_completion"]
            + [f"fit_{n}_{c}" for n in ["feet", "space"] for c in ["tx", "ty", "T", "trun"]]
            + [c for c in o.columns if c.startswith(("p_", "pteam_", "popp_"))])
    out = o[keep].rename(columns={f"fit_{n}_{c}": f"{n}_{c}" for n in ["feet", "space"] for c in ["tx", "ty", "T", "trun"]})
    out.to_parquet(CACHE / "step3_option_psuccess.parquet", index=False)
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
