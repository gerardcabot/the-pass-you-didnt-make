"""Step 3 v3: diagnosis-driven revision of the v2 physical model of P(success) per pass option.

Every constant comes from src/analytics_cup/params.py (tags LEARNED / REGLA / GEOMETRY / TABLE_ONLY / NUMERIC); v3
constants are the V3_ block, everything else is inherited from V2_. v1 and v2 scripts and outputs are untouched;
v2 functions are imported (its log is redirected to the v3 log).

What changes vs v2 (each one motivated in outputs/step3v3_diagnostics.md, written BEFORE fitting by --stage diag)
  receiver      no run branch: the receiver arrives with Spearman's time to intercept like every other player
                (t_react, v_max, from position and velocity). sigma_run disappears.
  destinations  a lattice (V3_DEST_GRID_STEP_M, in the receiver's velocity frame) of points D reachable in time:
                |D - (p + v T(D))| <= R(T(D)), R(t) = a + b t LEARNED by quantile regression of the real reception
                point around the receiver's constant-velocity position (tracking, completed passes). The lattice is
                screened once at reference parameters (V3_SCREEN_REF) keeping the V3_DEST_TOP_M best per option and
                trajectory (+ the feet point); checked against the full lattice at the final parameters.
  lofted        playability of the ball at height z: w(z) = empirical survival of the first-contact heights of
                lofted passes (LEARNED from tracking, fixed in the likelihood). h_reach disappears.
  trajectory    P(option) = (1 - pi) P_ground + pi P_lofted, pi = learned logistic prior of the passer's choice
                (V3_TRAJ_PRIOR_FEATURES; label = GMM class of the tracked ball, z never enters as an input), fitted
                in-fold. P_traj = max over destinations. The v2 aggregator (max over trajectories) is a reported variant.
  closing       opponent closing-speed factor: definition chosen by V3_CLOSING_RULE among V3_CLOSING_VARIANTS on a
                mu-block screen with model B physics (all variants reported).
  CIs           (a) observed-information and cluster-robust (by match) sandwich from a numerical Hessian of the joint
                likelihood (physics + factors) at the full fit; (b) full-refit bootstrap by match (warm started).
  folds         5 grouped folds, fold fits started COLD at V2_PHYS_START (no warm start from the full-data fit).

Stages
  --stage diag      pre-fix diagnostics 1-4, 6 (if --step2-before), 7 -> outputs/step3v3_diagnostics.md (+ csv)
  --timing N        build + screen on N matches, time a likelihood evaluation, extrapolate the full runtime
  --stage fit       everything else (resumable: finished fits are kept in outputs/cache/step3v3_fits.pkl)
Writes (prefix step3v3_): params, factors, factor_ci, folds_table, metrics, breakdown, vs_v2, destination_check,
reliability csv/png, closing_variants, worst_cases, constants, numeric_checks, diagnostics.md, run.log;
outputs/cache/step3v3_option_psuccess.parquet, step3v3_pass_diag.parquet, step3v3_dest_screen.parquet.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", module="statsmodels")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup.loaders import load_events  # noqa: E402
import step3v2_pass_success as v2  # noqa: E402

CACHE = OUTPUT_DIR / "cache"
LOG = OUTPUT_DIR / "step3v3_run.log"
DIAG_MD = OUTPUT_DIR / "step3v3_diagnostics.md"
FITS_PKL = CACHE / "step3v3_fits.pkl"
SCREEN_PQ = CACHE / "step3v3_dest_screen.parquet"
v2.LOG = LOG  # v2 helpers that log write to the v3 log, never to step3v2_run.log
KEY = ["match_id", "event_id"]
FPS = P.TRACKING_FPS.value
DT = P.V2_DT.value
EPS = 1e-6
CLIP = P.V2_PROB_CLIP.value
N_WORKERS = int(os.environ.get("STEP3V3_WORKERS", P.V2_N_WORKERS.value))
BOUNDS = P.V2_PHYS_BOUNDS.value
PHYS_NAMES = P.V3_PHYS_NAMES.value
START = {k: P.V2_PHYS_START.value[k] for k in PHYS_NAMES}
SHIFT = {"t_react": 0.01}
PASS_FACTORS = ["is_header", "one_touch", "press_log_dist", "passer_speed"]
REC_FACTORS = ["rec_v_toward", "rec_v_perp"]
CLOSING_COLS = ["press_closing", "dest_opp_closing", "dest_time_adv"]
REF = P.V3_SCREEN_REF.value
MU_BOOT_B = P.V3_MU_BOOT_B.value
log = v2.log


def factors_for(model, closing):
    if model == "A":
        return []
    if model == "B":
        return ["lofted"]
    cl = [] if closing in (None, "none") else [closing]
    return ["lofted", "is_header", "one_touch", "press_log_dist"] + cl + ["passer_speed"] + REC_FACTORS


def md(text, mode="a"):
    with open(DIAG_MD, mode, encoding="utf-8") as fh:
        fh.write(text.rstrip() + "\n\n")


# ============================================================================================ data
def prepare(only_matches=None):
    """v2 option frame + v3 option-level features (trajectory prior, lane) and the GMM trajectory label."""
    p, PA, o = v2.prepare(only_matches)
    ballp, bf, cls, btab, bd = v2.ball_physics(v2.base_passes())
    o = o.merge(bf[KEY + ["traj_obs", "max_z"]], on=KEY, how="left")
    o["lofted_obs"] = (o["traj_obs"] == "lofted").astype(int)
    o["oidx"] = np.arange(len(o), dtype=np.int64)
    o = receiver_point_features(o, PA)
    return p, PA, o, ballp, bf, cls, btab, bd


def receiver_point_features(o, PA):
    """Trajectory-prior features of the receiving point o[x, y] (pass frame only; parameter-free geometry); aim
    options call it with the aim point in x, y."""
    pi_ = o["pidx"].to_numpy()
    bx, by = o["bx"].to_numpy(), o["by"].to_numpy()
    rx, ry = o["x"].to_numpy(), o["y"].to_numpy()
    opp = PA["valid"][pi_] & ~PA["is_attacker"][pi_]
    ox, oy = np.where(opp, PA["x"][pi_], np.nan), np.where(opp, PA["y"][pi_], np.nan)
    dx, dy = (rx - bx)[:, None], (ry - by)[:, None]
    L2 = np.maximum(dx ** 2 + dy ** 2, EPS)
    u = np.clip(((ox - bx[:, None]) * dx + (oy - by[:, None]) * dy) / L2, 0, 1)
    dseg = np.nanmin(np.hypot(ox - (bx[:, None] + u * dx), oy - (by[:, None] + u * dy)), 1)
    o["lane_log_opp"] = np.log(np.maximum(np.nan_to_num(dseg, nan=50.0), 0.1))
    o["log_dist"] = np.log(np.maximum(o["dist"].to_numpy(), 0.5))
    o["fwd_cos"] = (rx - bx) / np.maximum(np.hypot(rx - bx, ry - by), EPS)
    o["rec_x"], o["rec_abs_y"] = rx, np.abs(ry)
    return o


def reach_line(o, q=P.V3_REACH_QUANTILE.value):
    """R(t) = a + b t: q-quantile of |reception - (p + v t)| vs reception lag (completed passes, tracking)."""
    rc = pd.read_parquet(CACHE / "step2_receptions.parquet")
    d = rc[rc["rec_ok"]][KEY + ["x_trk_0", "y_trk_0", "rec_lag_frames"]].merge(
        o[o["is_receiver"]][KEY + ["x", "y", "vx", "vy"]], on=KEY)
    t = d["rec_lag_frames"] / FPS
    e = np.hypot(d["x_trk_0"] - (d["x"] + d["vx"].fillna(0) * t), d["y_trk_0"] - (d["y"] + d["vy"].fillna(0) * t))
    ok = e.notna()
    r = sm.QuantReg(e[ok], sm.add_constant(t[ok])).fit(q=q)
    return float(r.params["const"]), float(r.params["rec_lag_frames"]), int(ok.sum()), d.assign(t=t, e_cv=e)


def playability(bf):
    """w(z): survival of the first-contact heights of lofted passes (all outcomes), as a quantile table."""
    z = bf.loc[bf["traj_obs"] == "lofted", "z_at_next_pp"].dropna().to_numpy()
    qs = P.V3_PLAY_Z_QUANTILES.value
    zq = np.quantile(z, qs)
    zq[0] = 0.0
    zq = np.maximum.accumulate(zq + np.arange(len(zq)) * 1e-9)  # strictly increasing for interp
    return zq.astype(np.float32), (1 - qs).astype(np.float32), len(z)


# ============================================================================================ destinations
def lattice(o, ball, trajs, reach, step):
    """Candidate destinations per option and trajectory (dict of arrays; 'opt' = position in o)."""
    a, b = reach
    x, y = o["x"].to_numpy(np.float64), o["y"].to_numpy(np.float64)
    vx, vy = np.nan_to_num(o["vx"].to_numpy(np.float64)), np.nan_to_num(o["vy"].to_numpy(np.float64))
    bx, by = o["bx"].to_numpy(np.float64), o["by"].to_numpy(np.float64)
    L, W = o["pitch_L"].to_numpy(), o["pitch_W"].to_numpy()
    sp = np.hypot(vx, vy)
    # velocity frame (stationary receiver: towards the ball)
    ux = np.where(sp > 0.1, vx / np.maximum(sp, EPS), (bx - x) / np.maximum(np.hypot(bx - x, by - y), EPS))
    uy = np.where(sp > 0.1, vy / np.maximum(sp, EPS), (by - y) / np.maximum(np.hypot(bx - x, by - y), EPS))
    d0 = np.hypot(x - bx, y - by)
    out = []
    for tr in trajs:
        t0, vb = ball[tr]
        # bounding flight time: T = t0 + (d0 + |v| T + R(T)) / vb solved in closed form (|v| + b < vb)
        den = np.maximum(1 - (sp + max(b, 0)) / vb, 0.05)
        T_hi = (t0 + (d0 + max(a, 0)) / vb) / den
        R_hi = np.maximum(a + b * T_hi, 0)
        n_back = np.ceil(R_hi / step).astype(int)
        n_fwd = np.ceil((sp * T_hi + R_hi) / step).astype(int)
        n_side = np.ceil(R_hi / step).astype(int)
        na, nc = n_back + n_fwd + 1, 2 * n_side + 1
        cnt = na * nc
        opt = np.repeat(np.arange(len(o)), cnt)
        loc = np.arange(len(opt)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ia = loc // np.repeat(nc, cnt) - np.repeat(n_back, cnt)
        ic = loc % np.repeat(nc, cnt) - np.repeat(n_side, cnt)
        al, cr = ia * step, ic * step
        Dx = x[opt] + al * ux[opt] - cr * uy[opt]
        Dy = y[opt] + al * uy[opt] + cr * ux[opt]
        d = np.hypot(Dx - bx[opt], Dy - by[opt])
        T = t0 + d / vb
        e = np.hypot(Dx - (x[opt] + vx[opt] * T), Dy - (y[opt] + vy[opt] * T))
        feet = (ia == 0) & (ic == 0)
        keep = ((e <= np.maximum(a + b * T, 0)) | feet) & (((np.abs(Dx) <= L[opt] / 2) & (np.abs(Dy) <= W[opt] / 2)) | feet)
        out.append(dict(opt=opt[keep], traj=np.full(keep.sum(), 1 if tr == "lofted" else 0, np.int8),
                        tx=Dx[keep], ty=Dy[keep], T=T[keep], is_feet=feet[keep]))
    return {k: np.concatenate([r[k] for r in out]) for k in out[0]}


def row_features(R, o, PA, scal=None):
    """Per-row factor columns (raw; standardised in design()) and closing variants at the destination."""
    oc = {c: o[c].to_numpy() for c in ["pidx", "col", "bx", "by", "vx", "vy", "x", "y", "pitch_L", "pitch_W"]
          + PASS_FACTORS + ["press_closing"]}
    opt = R["opt"]
    for c in ["pidx", "col", "bx", "by", "pitch_L", "pitch_W"]:
        R[c] = oc[c][opt]
    vx, vy = np.nan_to_num(oc["vx"][opt]), np.nan_to_num(oc["vy"][opt])
    dx, dy = R["tx"] - R["bx"], R["ty"] - R["by"]
    d = np.hypot(dx, dy)
    ux, uy = np.where(d > EPS, dx / np.maximum(d, EPS), 0), np.where(d > EPS, dy / np.maximum(d, EPS), 0)
    R["rec_v_toward"] = -(vx * ux + vy * uy)
    R["rec_v_perp"] = np.abs(vx * uy - vy * ux)
    for c in PASS_FACTORS + ["press_closing"]:
        R[c] = oc[c][opt].astype(np.float64)
    R["lofted"] = R["traj"].astype(np.float64)
    # closing variants at the destination (pass frame; Spearman times at the screening reference parameters)
    n = len(opt)
    R["dest_opp_closing"] = np.zeros(n)
    R["dest_time_adv"] = np.zeros(n)
    tr, vm = REF["t_react"], REF["v_max"]
    for s in range(0, n, 200000):
        sl = slice(s, min(s + 200000, n))
        pi_ = R["pidx"][sl]
        opp = PA["valid"][pi_] & ~PA["is_attacker"][pi_]
        px, py, pvx, pvy = PA["x"][pi_], PA["y"][pi_], PA["vx"][pi_], PA["vy"][pi_]
        Dx, Dy = R["tx"][sl][:, None], R["ty"][sl][:, None]
        dd = np.where(opp, np.hypot(Dx - px, Dy - py), np.inf)
        j = np.argmin(dd, 1)
        rr = np.arange(len(j))
        dj = np.maximum(dd[rr, j], EPS)
        R["dest_opp_closing"][sl] = (pvx[rr, j] * (Dx[:, 0] - px[rr, j]) + pvy[rr, j] * (Dy[:, 0] - py[rr, j])) / dj
        tau = tr + np.hypot(Dx - (px + pvx * tr), Dy - (py + pvy * tr)) / vm
        tau_opp = np.where(opp, tau, np.inf).min(1)
        col = R["col"][sl]
        R["dest_time_adv"][sl] = np.minimum(tau_opp - tau[rr, col], 10.0)
    for kk in ["tx", "ty", "T", "bx", "by"]:
        R[kk] = R[kk].astype(np.float32)
    return R


def design(R, cols, scal):
    X = np.ones((len(R["opt"]), 1 + len(cols)), np.float64)
    for i, c in enumerate(cols):
        X[:, i + 1] = (R[c] - scal[c][0]) / scal[c][1] if c in scal else R[c]
    return X


def scalers(R_ex):
    """Standardisation of continuous factors on the executed-pass rows (unsupervised)."""
    return {c: (float(np.mean(R_ex[c])), float(np.std(R_ex[c]) + EPS)) for c in
            ["press_log_dist", "passer_speed", "rec_v_toward", "rec_v_perp"] + CLOSING_COLS}


# ============================================================================================ simulation
def simulate(par, R, ballp, play, mu=None, chunk=P.V2_CHUNK.value, tail_sigmas=P.V2_TAIL_SIGMAS.value, dt=DT):
    """Competing hazards (v2 structure) with Spearman arrival for every player, receiver in column 0 of the
    gathered players, and lofted playability w(z(t)). mu None -> fit-mode chunks; else (P_receiver, P_team)."""
    f32 = np.float32
    n = len(R["opt"])
    tr, vmax, sig = f32(par["t_react"]), f32(par["v_max"]), par["sigma"]
    beta = f32(np.pi / (np.sqrt(3.0) * sig))
    la, kd = par["lambda_att"], par["kappa_def"]
    k = ballp["k_decel"]
    c_apex = f32(ballp["apex_c"])
    zq, wq = play
    dtf = f32(dt)
    out = [] if mu is None else (np.zeros(n), np.zeros(n))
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
        t_end = float(np.max(np.maximum(T, tauD + tail_sigmas * sig)))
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
        Tm = np.maximum(T, f32(EPS))
        any_lofted = bool(lofted.any())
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
                w = np.interp(z, zq, wq).astype(f32)
            else:
                w = np.ones(m, f32)
            dist = np.hypot(cx[:, None] - qx, cy[:, None] - qy)
            tau = tr + dist / vmax
            with np.errstate(over="ignore"):
                a = f32(1) / (f32(1) + np.exp(beta * (tau - t)))
            hz = lam * a * w[:, None]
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
                pt += S * mm * (hz * att).sum(1) * dtf * e
            S = S * np.exp(-H * dtf)
            A = A + ar * dtf
        if mu is None:
            out.append(dict(sl=sl, G=G, A=AA, S=S, A_end=A, h_end=hr, H_end=H, a_end=ar))
        else:
            mm = S * np.exp(-mus * A)
            den2 = np.maximum(H + mus * ar, f32(EPS))
            out[0][sl] = pr + mm * hr / den2
            out[1][sl] = pt + mm * (hz * att).sum(1) / den2
    return out


def sort_rows(R):
    order = np.argsort(R["T"], kind="stable")
    for kk, v in list(R.items()):
        if isinstance(v, np.ndarray) and len(v) == len(order):
            R[kk] = v[order]
    return R


def build_R(o, dest, PA, trajs, K=P.V2_K_PLAYERS.value):
    """Rows for options `o` from a destination table (opt = position in o, traj, tx, ty, T, is_feet)."""
    msk = np.isin(dest["traj"], [1 if t == "lofted" else 0 for t in trajs])
    R = {k: v[msk] for k, v in dest.items()}
    R["dest"] = np.arange(len(R["opt"]))
    R = row_features(R, o, PA)
    R = sort_rows(R)
    return v2.gather_players(R, PA, K)


class Agg:
    """P per option from row probabilities: ground-only, mixture with the trajectory prior, or max over traj."""

    def __init__(self, R, n_opt, mode, pi=None):
        self.mode, self.n = mode, n_opt
        self.idx = {}
        for code in ([0] if mode == "ground" else [0, 1]):
            ii = np.flatnonzero(R["traj"] == code)
            gm = v2.GroupMax(R["opt"][ii])
            assert len(gm.groups) == n_opt and (gm.groups == np.arange(n_opt)).all(), "an option lacks a trajectory"
            self.idx[code] = (ii, gm)
        self.pi = pi

    def components(self, Pr):
        """list of (P_traj per option, arg row per option, weight per option)"""
        comps = []
        for code, (ii, gm) in self.idx.items():
            mx, arg = gm.max(Pr[ii])
            comps.append([mx, ii[arg]])
        if self.mode == "ground":
            return [(comps[0][0], comps[0][1], np.ones(self.n))]
        if self.mode == "mix":
            return [(comps[0][0], comps[0][1], 1 - self.pi), (comps[1][0], comps[1][1], self.pi)]
        pick = comps[1][0] > comps[0][0]
        return [(np.where(pick, comps[1][0], comps[0][0]), np.where(pick, comps[1][1], comps[0][1]), np.ones(self.n))]

    def p(self, Pr):
        return sum(w * mx for mx, _, w in self.components(Pr))


def nll_mu(theta, chunks, X, n_rows, agg, y, wts, per_pass=False):
    mu = np.exp(np.clip(X @ theta, -30, 10))
    Pr, dP = v2.p_of_mu(chunks, mu, n_rows, grad=True)
    comps = agg.components(Pr)
    p = sum(w * mx for mx, _, w in comps)
    pc = np.clip(p, CLIP, 1 - CLIP)
    li = y * np.log(pc) + (1 - y) * np.log(1 - pc)
    inside = (p > CLIP) & (p < 1 - CLIP)
    dli = (y / pc - (1 - y) / (1 - pc)) * inside  # d l_i / d p_i
    J = np.zeros((len(y), X.shape[1]))
    for mx, arg, w in comps:
        J += (w * dP[arg] * mu[arg])[:, None] * X[arg]
    gi = dli[:, None] * J  # per-pass gradient of l_i
    if per_pass:
        return li, gi
    ll = -(wts * li).sum() / wts.sum()
    return ll, -(wts[:, None] * gi).sum(0) / wts.sum()


def fit_mu(chunks, X, n_rows, agg, y, wts, theta0):
    b = P.V2_MU_BOUNDS.value
    bounds = [b["log_mu0"]] + [b["beta"]] * (X.shape[1] - 1)
    r = minimize(nll_mu, theta0, args=(chunks, X, n_rows, agg, y, wts), jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 300})
    return r.x, r.fun


# ============================================================================================ fitting
def to_vec(par, names=PHYS_NAMES):
    return np.array([np.log(par[nm] + SHIFT.get(nm, 0.0)) for nm in names])


def from_vec(v, names=PHYS_NAMES, base=None):
    par = dict(base or {})
    for nm, x in zip(names, v):
        lo, hi = BOUNDS[nm]
        par[nm] = float(np.clip(np.exp(x) - SHIFT.get(nm, 0.0), lo, hi))
    return par


def theta_at_bound(theta, cols):
    """mu-block coefficients within 1% of their bounds (V2_MU_BOUNDS)."""
    b = P.V2_MU_BOUNDS.value
    out = []
    for nm, v in zip(["log_mu0"] + list(cols), theta):
        lo, hi = b["log_mu0"] if nm == "log_mu0" else b["beta"]
        if abs(v - lo) <= P.V3_AT_BOUND_REL.value * abs(lo) or abs(v - hi) <= P.V3_AT_BOUND_REL.value * abs(hi):
            out.append(nm)
    return out


def at_bound(par):
    rel = P.V3_AT_BOUND_REL.value
    out = []
    for nm, v in par.items():
        if nm not in BOUNDS:
            continue
        lo, hi = BOUNDS[nm]
        tol_lo = rel * abs(lo) if lo != 0 else rel * (hi - lo)
        if abs(v - lo) <= tol_lo or abs(v - hi) <= rel * abs(hi):
            out.append(nm)
    return out


class Fitter:
    """Executed-pass rows of one training set; physics by Nelder-Mead, mu block profiled exactly inside."""

    def __init__(self, ex, dest_ex, PA, ballp, play, model, closing, scal, pi, wts=None, tag=""):
        self.model, self.tag = model, tag
        self.trajs = ["ground"] if model == "A" else ["ground", "lofted"]
        self.R = build_R(ex, dest_ex, PA, self.trajs)
        self.cols = factors_for(model, closing)
        self.X = design(self.R, self.cols, scal)
        self.agg = Agg(self.R, len(ex), "ground" if model == "A" else "mix", pi)
        self.y = ex["succ"].to_numpy()
        self.wts = np.ones(len(self.y)) if wts is None else wts
        self.ballp, self.play = ballp, play
        self.theta = np.r_[np.log(0.5), np.zeros(self.X.shape[1] - 1)]
        self.n_eval = 0
        self.match = ex["match_id"].to_numpy()

    def chunks(self, par):
        return simulate(par, self.R, self.ballp, self.play)

    def profile(self, par, theta0=None):
        ch = self.chunks(par)
        th, f = fit_mu(ch, self.X, len(self.R["opt"]), self.agg, self.y, self.wts,
                       self.theta if theta0 is None else theta0)
        return th, f, ch

    def fit(self, start, maxiter, simplex_step=P.V2_NM_SIMPLEX_STEP.value):
        best = {"f": np.inf}
        trace = []
        t0 = time.time()

        def f(v):
            par = from_vec(v, PHYS_NAMES, start)
            th, val, _ = self.profile(par)
            self.n_eval += 1
            if val < best["f"]:
                best.update(f=val, par=par, theta=th)
                self.theta = th
            if self.n_eval % P.V3_TRACE_EVERY.value == 0:
                row = {"fit": self.tag, "eval": self.n_eval, "nll_best": best["f"], "secs": time.time() - t0,
                       **{k: best["par"][k] for k in PHYS_NAMES}, **{f"th{i}": x for i, x in enumerate(best["theta"])}}
                trace.append(row)
                log(f"  trace [{self.tag}] eval {self.n_eval}: best nll {best['f']:.6f} ({time.time() - t0:.0f}s)",
                    {k: round(best["par"][k], 4) for k in PHYS_NAMES}, "theta", np.round(best["theta"], 3).tolist())
            return val

        x0 = to_vec(start)
        simplex = np.vstack([x0] + [x0 + simplex_step * e for e in np.eye(len(x0))])
        r = minimize(f, x0, method="Nelder-Mead",
                     options={"maxiter": maxiter, "maxfev": int(maxiter * 2), "xatol": P.V2_NM_XATOL.value,
                              "fatol": P.V2_NM_FATOL.value, "adaptive": True, "initial_simplex": simplex})
        info = {"converged": bool(r.status == 0), "nm_message": str(r.message), "nfev": int(r.nfev),
                "secs_fit": time.time() - t0, "trace": trace}
        return best["par"], best["theta"], best["f"], info

    def curvature(self, par, theta, f0, h=P.V3_CURV_STEP.value):
        """Conditional profile curvature per physics parameter (log space, mu block re-optimised, other physics
        fixed) and mu-block curvature (numerical derivative of the analytic gradient), total-log-lik units."""
        n = self.wts.sum()
        rows = []
        for nm in PHYS_NAMES:
            v = to_vec(par)
            i = PHYS_NAMES.index(nm)
            fs = []
            for sgn in (-1, 1):
                vv = v.copy()
                vv[i] += sgn * h
                pp = from_vec(vv, PHYS_NAMES, par)
                _, fv, _ = self.profile(pp, theta)
                fs.append(fv)
            c = (fs[0] + fs[1] - 2 * f0) * n / h ** 2
            rows.append({"param": nm, "curv_total": c, "se_log": 1 / np.sqrt(c) if c > 0 else np.inf,
                         "dnll_minus": (fs[0] - f0) * n, "dnll_plus": (fs[1] - f0) * n})
        ch = self.chunks(par)
        nr = len(self.R["opt"])
        for i, nm in enumerate(["log_mu0"] + self.cols):
            g = []
            for sgn in (-1, 1):
                th = theta.copy()
                th[i] += sgn * 1e-3
                g.append(nll_mu(th, ch, self.X, nr, self.agg, self.y, self.wts)[1][i])
            c = (g[1] - g[0]) / 2e-3 * n
            rows.append({"param": nm, "curv_total": c, "se_log": 1 / np.sqrt(c) if c > 0 else np.inf})
        del ch
        for r in rows:
            r["flag"] = "NOT_IDENTIFIED" if (not np.isfinite(r["se_log"]) or r["se_log"] > P.V3_FLAT_SE.value) else ""
        return rows


def logit(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


# ============================================================================================ trajectory prior
def traj_prior_fit(ex):
    feats = P.V3_TRAJ_PRIOR_FEATURES.value
    k = ex["traj_obs"].isin(["ground", "lofted"]).to_numpy()
    Xf = ex.loc[k, feats].astype(float).to_numpy()
    mu_, sd_ = Xf.mean(0), Xf.std(0) + EPS
    lr = LogisticRegression(C=P.V2_PLATT_C.value, max_iter=2000).fit((Xf - mu_) / sd_, ex.loc[k, "lofted_obs"])
    return {"coef": lr.coef_[0], "icpt": lr.intercept_[0], "mu": mu_, "sd": sd_, "feats": feats}


def traj_prior_apply(m, frame):
    Xf = (frame[m["feats"]].astype(float).to_numpy() - m["mu"]) / m["sd"]
    return 1 / (1 + np.exp(-(Xf @ m["coef"] + m["icpt"])))


# ============================================================================================ predictions
def predict_options(o, dest_o, par, theta, model, closing, PA, ballp, play, scal, pim, opt_chunk=12000):
    parts = []
    for s in range(0, len(o), opt_chunk):
        oo = o.iloc[s:s + opt_chunk]
        sel = (dest_o["opt"] >= s) & (dest_o["opt"] < s + len(oo))
        dd = {k: v[sel] for k, v in dest_o.items()}
        dd["opt"] = dd["opt"] - s
        parts.append(_predict(oo, dd, par, theta, model, closing, PA, ballp, play, scal, pim))
    res = pd.concat(parts, ignore_index=True)
    res.index = o.index
    return res


def _predict(o, dest, par, theta, model, closing, PA, ballp, play, scal, pim):
    trajs = ["ground"] if model == "A" else ["ground", "lofted"]
    R = build_R(o, dest, PA, trajs)
    cols = factors_for(model, closing)
    X = design(R, cols, scal)
    mu = np.exp(np.clip(X @ theta, -30, 10))
    pr, pt = simulate(par, R, ballp, play, mu=mu)
    n = len(o)
    res = {}
    for code, tr in [(0, "ground"), (1, "lofted")]:
        ii = np.flatnonzero(R["traj"] == code)
        if not len(ii):
            continue
        gm = v2.GroupMax(R["opt"][ii])
        mx, arg = gm.max(pr[ii])
        a = ii[arg]
        res[f"p_{tr}_raw"] = mx
        res[f"pteam_{tr}_raw"] = pt[a]
        res[f"p_{tr}_meandest_raw"] = gm.mean(pr[ii])
        for c in ["tx", "ty", "T"]:
            res[f"{c}_{tr}"] = R[c][a]
        res[f"feet_{tr}"] = R["is_feet"][a]
        contrib = X[a] * theta
        for i, c in enumerate(["log_mu0"] + cols):
            res[f"logmu_{c}_{tr}"] = contrib[:, i]
        res[f"n_dest_{tr}"] = gm.sizes
    res = pd.DataFrame(res)
    if model == "A":
        res["pi_lofted"] = 0.0
        res["p_raw"] = res["p_ground_raw"]
        res["p_maxtraj_raw"] = res["p_ground_raw"]
        res["p_meandest_raw"] = res["p_ground_meandest_raw"]
        res["traj"] = "ground"
    else:
        pi = traj_prior_apply(pim, o)
        res["pi_lofted"] = pi
        res["p_raw"] = (1 - pi) * res["p_ground_raw"] + pi * res["p_lofted_raw"]
        res["p_maxtraj_raw"] = np.maximum(res["p_ground_raw"], res["p_lofted_raw"])
        res["p_meandest_raw"] = (1 - pi) * res["p_ground_meandest_raw"] + pi * res["p_lofted_meandest_raw"]
        # chosen trajectory = the larger contribution to the mixture
        res["traj"] = np.where(pi * res["p_lofted_raw"] > (1 - pi) * res["p_ground_raw"], "lofted", "ground")
    lo = res["traj"].to_numpy() == "lofted"
    for c in ["tx", "ty", "T", "feet"]:
        g = res[f"{c}_ground"].to_numpy()
        res[f"dest_{c}"] = np.where(lo, res[f"{c}_lofted"].to_numpy(), g) if model != "A" else g
    # arrival times at the chosen destination (Spearman, fitted parameters): receiver and best defender
    pi_ = o["pidx"].to_numpy()
    col = o["col"].to_numpy()
    tr, vm = par["t_react"], par["v_max"]
    Dx, Dy = res["dest_tx"].to_numpy()[:, None], res["dest_ty"].to_numpy()[:, None]
    tau = tr + np.hypot(Dx - (PA["x"][pi_] + PA["vx"][pi_] * tr), Dy - (PA["y"][pi_] + PA["vy"][pi_] * tr)) / vm
    opp = PA["valid"][pi_] & ~PA["is_attacker"][pi_]
    res["tau_receiver"] = tau[np.arange(n), col]
    res["tau_best_def"] = np.where(opp, tau, np.inf).min(1)
    res["time_margin"] = res["tau_best_def"] - res["tau_receiver"]
    return res


def platt_fit(p, y):
    lr = LogisticRegression(C=P.V2_PLATT_C.value).fit(logit(p)[:, None], y)
    return lr.coef_[0, 0], lr.intercept_[0]


def platt_apply(p, ab):
    return 1 / (1 + np.exp(-(ab[0] * logit(p) + ab[1])))


VARIANTS = ["p_raw", "p_maxtraj_raw", "p_meandest_raw"]


def fit_job(job):
    """Worker: fit on a training set; in-fold Platt; predict test executed passes (and options)."""
    (label, model, fold, closing, ex_tr, ex_te, o_te, start, theta0, maxiter, simplex_step, ctx) = job
    t0 = time.time()
    PA, ballp, play, scal = ctx["PA"], ctx["ballp"], ctx["play"], ctx["scal"]
    dest = load_dest(ctx["screen_pq"])
    pim = traj_prior_fit(ex_tr)
    pi_tr = traj_prior_apply(pim, ex_tr)
    ft = Fitter(ex_tr, dest_for(dest, ex_tr), PA, ballp, play, model, closing, scal, pi_tr, tag=f"{model} {label} {fold}")
    if theta0 is not None and len(theta0) == ft.X.shape[1]:
        ft.theta = np.asarray(theta0, float)
    par, th, f, info = ft.fit(start, maxiter, simplex_step)
    curv = ft.curvature(par, th, f)
    del ft
    tr_pred = predict_options(ex_tr, dest_for(dest, ex_tr), par, th, model, closing, PA, ballp, play, scal, pim)
    y_tr = ex_tr["succ"].to_numpy()
    out = {"label": label, "model": model, "fold": fold, "closing": closing, "par": par, "theta": th, "nll": f,
           "info": info, "curv": curv, "n_train": len(ex_tr), "pim": pim, "cols": factors_for(model, closing),
           "platt": {c: platt_fit(tr_pred[c].to_numpy(), y_tr) for c in VARIANTS}}
    out["nll_in_raw"] = float(v2.log_loss(y_tr, np.clip(tr_pred["p_raw"], CLIP, 1 - CLIP), labels=[0, 1]))
    preds = {}
    for name, frame in [("ex_te", ex_te), ("o_te", o_te)]:
        if frame is None or len(frame) == 0:
            continue
        pr = predict_options(frame, dest_for(dest, frame), par, th, model, closing, PA, ballp, play, scal, pim)
        for c, ab in out["platt"].items():
            pr[c.replace("_raw", "_cal")] = platt_apply(pr[c].to_numpy(), ab)
        preds[name] = pr
    out["preds"] = preds
    out["secs_total"] = time.time() - t0
    return out


# ============================================================================================ destination table
_DEST = {}


def load_dest(path=None):
    path = str(path or SCREEN_PQ)
    if _DEST.get("path") != path:
        d = pd.read_parquet(path)
        _DEST.clear()
        _DEST["path"] = path
        _DEST["d"] = {c: d[c].to_numpy() for c in d.columns}
    return _DEST["d"]


def dest_for(dest, frame):
    """Destination rows of the options in `frame` (oidx), with opt = position in frame. dest sorted by oidx."""
    oidx = frame["oidx"].to_numpy()
    lo = np.searchsorted(dest["oidx"], oidx, side="left")
    hi = np.searchsorted(dest["oidx"], oidx, side="right")
    cnt = hi - lo
    idx = np.repeat(lo, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    out = {k: dest[k][idx] for k in ["traj", "tx", "ty", "T", "is_feet"]}
    out["opt"] = np.repeat(np.arange(len(frame)), cnt)
    return out


def screen(o, PA, ballp, play, top_m=P.V3_DEST_TOP_M.value, step=P.V3_DEST_GRID_STEP_M.value, reach=None,
           opt_chunk=2500, return_full=False):
    """Rank every lattice destination by P (reference parameters, constant mu) and keep the top M per option and
    trajectory plus the feet point. Returns a dict of arrays keyed by oidx (and optionally the full-lattice P max)."""
    par = {k: REF[k] for k in PHYS_NAMES}
    keep_parts, full_parts = [], []
    t0 = time.time()
    for s in range(0, len(o), opt_chunk):
        oo = o.iloc[s:s + opt_chunk]
        lat = lattice(oo, ballp["flight"], ["ground", "lofted"], reach, step)
        R = build_R(oo, lat, PA, ["ground", "lofted"])
        mu = np.full(len(R["opt"]), np.exp(REF["log_mu"]))
        pr, _ = simulate(par, R, ballp, play, mu=mu)
        df = pd.DataFrame({"opt": R["opt"], "traj": R["traj"], "tx": R["tx"], "ty": R["ty"], "T": R["T"],
                           "is_feet": R["is_feet"], "p": pr})
        df["rk"] = df.groupby(["opt", "traj"])["p"].rank(ascending=False, method="first")
        if return_full:
            full_parts.append(df.groupby(["opt", "traj"])["p"].max().rename("p_full").reset_index().assign(
                oidx=lambda x: oo["oidx"].to_numpy()[x["opt"]]))
        k = df[(df["rk"] <= top_m) | df["is_feet"]].copy()
        k["oidx"] = oo["oidx"].to_numpy()[k["opt"]]
        k["n_lattice"] = k.groupby(["opt", "traj"])["opt"].transform("size")
        keep_parts.append(k.drop(columns=["opt", "rk"]))
        if (s // opt_chunk) % 10 == 0:
            log(f"  screen {s + len(oo)}/{len(o)} options, lattice rows {len(df)} ({time.time() - t0:.0f}s)")
    keep = pd.concat(keep_parts, ignore_index=True)
    sizes = pd.concat([pd.DataFrame({"n": [len(x)]}) for x in keep_parts])
    keep = keep.sort_values(["oidx", "traj", "p"], ascending=[True, True, False]).reset_index(drop=True)
    keep = keep.astype({"oidx": np.int64, "traj": np.int8, "tx": np.float32, "ty": np.float32, "T": np.float32})
    return (keep, pd.concat(full_parts, ignore_index=True)) if return_full else keep


# ============================================================================================ metrics
ece, metrics, reliability = v2.ece, v2.metrics, v2.reliability


def save_fits(fits):
    tmp = FITS_PKL.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(fits, fh)
    os.replace(tmp, FITS_PKL)


def load_fits():
    if FITS_PKL.exists():
        with open(FITS_PKL, "rb") as fh:
            return pickle.load(fh)
    return {}


def run_pool(fn, jobs, n_workers, on_done=None):
    res = []
    if n_workers <= 1 or len(jobs) == 1:
        for j in jobs:
            r = fn(j)
            res.append(r)
            if on_done:
                on_done(r)
        return res
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(fn, j) for j in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            res.append(r)
            if on_done:
                on_done(r)
    return res


# ============================================================================================ diagnostics (pre-fix)
def tbl(df, nd=3):
    return "```\n" + df.round(nd).to_string() + "\n```"


def v2_context(o):
    """v2 model C at its full-data fit (from outputs/step3v2_params.csv) on the executed passes."""
    pr = pd.read_csv(OUTPUT_DIR / "step3v2_params.csv")
    row = pr[(pr["model"] == "C") & (pr["label"] == "full")].iloc[0]
    par = {k: float(row[k]) for k in v2.PHYS["C"]}
    theta = np.array([row[f"theta_{c}"] for c in ["log_mu0"] + v2.FACTORS["C"]], float)
    sc = v2.scalers(o)
    ex = o[o["is_receiver"]].reset_index(drop=True)
    return par, theta, sc, ex


def v2_rows_at_points(ex, Dx, Dy, traj, sc, ballp, PA):
    """v2-format rows with one given destination per executed pass and no run branch (trun = inf)."""
    n = len(ex)
    tr = "lofted" if traj == 1 else "ground"
    bx, by = ex["bx"].to_numpy(), ex["by"].to_numpy()
    d = np.hypot(Dx - bx, Dy - by)
    R = dict(opt=np.arange(n), dest=np.arange(n), trun=np.full(n, np.inf, np.float32), tx=Dx.astype(np.float32),
             ty=Dy.astype(np.float32), T=(ballp["flight"][tr][0] + d / ballp["flight"][tr][1]).astype(np.float32),
             traj=np.full(n, traj, np.int8), pidx=ex["pidx"].to_numpy(), col=ex["col"].to_numpy(),
             bx=bx.astype(np.float32), by=by.astype(np.float32), lofted=np.full(n, float(traj)))
    for c in v2.PASS_FACTORS:
        v = ex[c].to_numpy(np.float64)
        R[c] = (v - sc[c][0]) / sc[c][1] if c in sc else v
    vx, vy = np.nan_to_num(ex["vx"].to_numpy()), np.nan_to_num(ex["vy"].to_numpy())
    ux, uy = (Dx - bx) / np.maximum(d, EPS), (Dy - by) / np.maximum(d, EPS)
    R["rec_v_toward"] = (-(vx * ux + vy * uy) - sc["rec_v_toward"][0]) / sc["rec_v_toward"][1]
    R["rec_v_perp"] = (np.abs(vx * uy - vy * ux) - sc["rec_v_perp"][0]) / sc["rec_v_perp"][1]
    R["n_opt"] = n
    return v2.gather_players(R, PA, P.V2_K_PLAYERS.value)


def diag_stage(args):
    t_start = time.time()
    log("==== step3v3 DIAG start")
    p, PA, o, ballp, bf, cls, btab, bd = prepare()
    md("# Step 3 v3: diagnostics\n\nWritten by `pipeline/step3v3_pass_success.py --stage diag` BEFORE any v3 fit. "
       "All numbers are measured from the files named next to them. The final section (written by `--stage fit`) "
       "adds before / after per point.\n\n"
       "Go/no-go (fixed before looking, unchanged): out of fold on the 14,729 passes with SkillCorner "
       "`xpass_completion`, ECE(10) <= 0.03, calibration slope in [0.8, 1.2], AUC >= SkillCorner - 0.05 "
       "(bad if < SkillCorner - 0.10 or < 0.70). v2 reference: AUC 0.886, ECE 0.0105, slope 1.02.\n\n"
       "Decision rules declared now (before fitting v3): (i) closing factor: " + P.V3_CLOSING_RULE.value + ". "
       "(ii) aggregator over trajectories: the learned-prior mixture is the v3 model; max over trajectories "
       "(v2) and mean over destinations are reported variants, not selected after the fact. (iii) a parameter "
       "within 1% of a bound is AT_BOUND (misspecification, bounds unchanged); conditional-profile SE > "
       f"{P.V3_FLAT_SE.value} in log space is NOT_IDENTIFIED.", mode="w")

    # ---------------------------------------------------------------- D1 receiver motion
    a95, b95, n_r, d = reach_line(o)
    d = d[d["e_cv"].notna()].merge(o[o["is_receiver"]][KEY + ["bx", "by"]], on=KEY).reset_index(drop=True)
    t = d["t"]
    vx, vy = d["vx"].fillna(0), d["vy"].fillna(0)
    sp = np.hypot(vx, vy)
    ux, uy = vx / np.maximum(sp, EPS), vy / np.maximum(sp, EPS)
    dax, day = d["x_trk_0"] - d["x"], d["y_trk_0"] - d["y"]
    along = dax * ux + day * uy
    perp = -dax * uy + day * ux
    e_ray = np.hypot(dax - np.clip(along, 0, None) * ux, day - np.clip(along, 0, None) * uy)
    cosang = (vx * (d["x"] - d["bx"]) + vy * (d["y"] - d["by"])) / np.maximum(
        sp * np.hypot(d["x"] - d["bx"], d["y"] - d["by"]), EPS)
    d = d.assign(sp=sp, e_st=np.hypot(dax, day), along=along, perp=perp, e_ray=e_ray,
                 ratio=along / np.maximum(sp * t, EPS), cosang=cosang)

    def summ(g, by, lv):
        return {"by": by, "level": str(lv), "n": len(g), "err_constvel_med_m": g["e_cv"].median(),
                "err_constvel_p90_m": g["e_cv"].quantile(.9), "err_stay_med_m": g["e_st"].median(),
                "err_to_run_ray_med_m": g["e_ray"].median(), "along_ratio_med": g.loc[g["sp"] > 0.5, "ratio"].median(),
                "abs_perp_med_m": g["perp"].abs().median(), "share_constvel_better": (g["e_cv"] < g["e_st"]).mean()}
    rows = [summ(d, "all", "all")]
    for by, bins, labels in [("t", [0, 1, 1.5, 2, 3, 5.01], None), ("sp", [-0.01, 1, 2, 4, 6, 20], None),
                             ("cosang", [-1.01, -0.5, 0.5, 1.01], ["toward_ball", "lateral", "away_from_ball"])]:
        for lv, g in d.groupby(pd.cut(d[by], bins, labels=labels), observed=True):
            rows.append(summ(g, by, lv))
    mot = pd.DataFrame(rows)
    extra = []
    for tr_, vm in [(0.1508, 3.2638), (0.7, 5.0)]:
        q = np.hypot(d["x_trk_0"] - (d["x"] + vx * tr_), d["y_trk_0"] - (d["y"] + vy * tr_))
        extra.append({"what": f"share inside Spearman reach disc, t_react={tr_}, v_max={vm}", "value": float(
            (q <= vm * np.maximum(t - tr_, 0)).mean()), "value2": np.nan})
    for q in [0.9, 0.95, 0.99]:
        aa, bb, _, _ = reach_line(o, q)
        extra.append({"what": f"reach line R(t) = a + b t, q={q} (a, b)", "value": aa, "value2": bb})
    extra = pd.DataFrame(extra)
    mot.to_csv(OUTPUT_DIR / "step3v3_diag_receiver_motion.csv", index=False)
    extra.to_csv(OUTPUT_DIR / "step3v3_diag_reach.csv", index=False)
    log("D1 receiver motion\n" + mot.round(3).to_string() + "\n" + extra.round(3).to_string())

    # profiles of the v2 model C likelihood at its full fit (sigma_run, h_reach); mu block re-optimised
    par2, th2, sc2, ex2 = v2_context(o)
    ft = v2.Fitter(ex2, PA, ballp, "C", sc2)
    ft.theta = th2
    n_ex = len(ex2)
    prow = []
    _, f0, _ = ft.profile(par2)
    for nm, grid in [("sigma_run", [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 50.0, 1e4]),
                     ("h_reach", [0.05, 0.1, 0.12, 0.2, 0.5, 0.77, 1.0, 1.5, 2.15, 3.5, 6.0, 50.0])]:
        for val in grid:
            pp = dict(par2)
            pp[nm] = val
            _, f, _ = ft.profile(pp)
            prow.append({"param": nm, "value": val, "nll_mean": f, "delta_total_loglik_vs_v2fit": -(f - f0) * n_ex,
                         "in_v2_bounds": BOUNDS[nm][0] <= val <= BOUNDS[nm][1]})
            log(f"  profile v2 C {nm}={val}: nll {f:.6f}")
    prof = pd.DataFrame(prow)
    prof.to_csv(OUTPUT_DIR / "step3v3_diag_profiles.csv", index=False)
    del ft

    md("## 1. sigma_run at its upper bound (5.0)\n\n"
       f"**Receiver motion** (`step3v3_diag_receiver_motion.csv`, {len(d)} completed passes with a tracked "
       "reception within 5 s; receiver position at the reception frame vs his position and Savitzky-Golay velocity "
       "at the pass frame; `along_ratio` = displacement along the velocity / (speed x t), receivers faster than "
       "0.5 m/s):\n\n" + tbl(mot.set_index(["by", "level"])) + "\n\n" + tbl(extra.set_index("what")) + "\n\n"
       "**Profile of the v2 model C likelihood** (`step3v3_diag_profiles.csv`; other physics at the v2 full fit, "
       "mu block re-optimised; positive delta = better than the v2 fit; values outside the v2 bounds included to "
       "locate the optimum; sigma_run = 1e4 = no run branch):\n\n"
       + tbl(prof[prof["param"] == "sigma_run"].set_index("value")[["nll_mean", "delta_total_loglik_vs_v2fit"]], 5))

    # ---------------------------------------------------------------- D2 contact height
    zl = bf.merge(p[KEY + ["pass_outcome"]], on=KEY)
    zrows = []
    qs_ = [.1, .25, .5, .75, .9, .95, .99]
    for tr_ in ["ground", "lofted"]:
        for oc in ["successful", "unsuccessful", "all"]:
            g = zl[(zl["traj_obs"] == tr_) & ((zl["pass_outcome"] == oc) | (oc == "all"))]["z_at_next_pp"].dropna()
            zrows.append({"traj": tr_, "outcome": oc, "n": len(g), **{f"q{int(q * 100)}": g.quantile(q) for q in qs_}})
    fr = pd.read_parquet(CACHE / "step3v2_ball_frames.parquet", columns=KEY + ["z"]).merge(bf[KEY + ["traj_obs"]], on=KEY)
    gz = fr.loc[fr["traj_obs"] == "lofted", "z"].dropna()
    zrows.append({"traj": "lofted", "outcome": "all flight frames (time at height)", "n": len(gz),
                  **{f"q{int(q * 100)}": gz.quantile(q) for q in qs_}})
    del fr, gz
    ztab = pd.DataFrame(zrows)
    zq, wq, nz = playability(bf)
    wtab = pd.DataFrame({"z_m": [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5]})
    wtab["w_survival"] = np.interp(wtab["z_m"], zq, wq)
    ztab.to_csv(OUTPUT_DIR / "step3v3_diag_contact_z.csv", index=False)
    pd.DataFrame({"z_m": zq, "w": wq}).to_csv(OUTPUT_DIR / "step3v3_playability.csv", index=False)
    md("## 2. h_reach not identified (0.12 m, flat likelihood)\n\n"
       "**Ball height at the first contact** = tracked ball z at the start of the next player possession "
       "(`step3v3_diag_contact_z.csv`; class = v2 GMM on max z):\n\n" + tbl(ztab.set_index(["traj", "outcome"]), 2)
       + "\n\n**Profile of the v2 model C likelihood in h_reach** (`step3v3_diag_profiles.csv`):\n\n"
       + tbl(prof[prof["param"] == "h_reach"].set_index("value")[["nll_mean", "delta_total_loglik_vs_v2fit"]], 5)
       + f"\n\n**Used in v3**: playability w(z) = survival of the {nz} lofted first-contact heights (all outcomes), "
       "LEARNED from tracking and fixed in the likelihood (full table `step3v3_playability.csv`):\n\n"
       + tbl(wtab.set_index("z_m")))

    # ---------------------------------------------------------------- D3 lofted
    op = pd.read_parquet(CACHE / "step3v2_option_psuccess.parquet")
    e2 = op[op["is_receiver"]].merge(o[o["is_receiver"]][KEY + ["traj_obs", "is_header", "succ"]], on=KEY)
    L, G = e2[e2["traj_obs"] == "lofted"], e2[e2["traj_obs"] == "ground"]
    lrows = []
    for nm, g in [("observed_lofted", L), ("observed_ground", G)]:
        for c in ["p_ground_raw_full", "p_lofted_raw_full", "p_raw_full", "p"]:
            lrows.append({"subset": nm, "score": c, "n": len(g), "obs_rate": g["succ"].mean(), "mean_p": g[c].mean(),
                          "auc": roc_auc_score(g["succ"], g[c]), "share_chosen_lofted": (g["traj"] == "lofted").mean()})
    for ch, g in L.groupby("traj"):
        lrows.append({"subset": f"observed_lofted_chosen_{ch}", "score": "p", "n": len(g),
                      "obs_rate": g["succ"].mean(), "mean_p": g["p"].mean()})
    k = e2["traj_obs"].isin(["ground", "lofted"]).to_numpy()
    pot = np.where(e2["traj_obs"] == "lofted", e2["p_lofted_raw_full"], e2["p_ground_raw_full"])[k]
    lrows.append({"subset": "oracle: P of the observed trajectory, all executed", "score": "full-fit raw",
                  "n": int(k.sum()), "obs_rate": e2.loc[k, "succ"].mean(), "mean_p": pot.mean(),
                  "auc": roc_auc_score(e2.loc[k, "succ"], pot)})
    lband = L.assign(band=pd.cut(L["dist"], [0, 10, 20, 30, 45, 200]).astype(str)).groupby("band").agg(
        n=("succ", "size"), obs_rate=("succ", "mean"), mean_p=("p", "mean"), p_ground=("p_ground_raw_full", "mean"),
        p_lofted=("p_lofted_raw_full", "mean"), share_chosen_lofted=("traj", lambda s: (s == "lofted").mean()),
        share_header=("is_header", "mean"))
    rc = pd.read_parquet(CACHE / "step2_receptions.parquet")[KEY + ["x_rec_event", "y_rec_event"]]
    Lc = L[L["succ"] == 1].merge(rc, on=KEY)
    exl = ex2.merge(Lc[KEY + ["x_rec_event", "y_rec_event", "dest_x", "dest_y"]], on=KEY).reset_index(drop=True)
    pts = []
    for nm, (cx, cy) in {"real_reception": ("x_rec_event", "y_rec_event"), "receiver_feet": ("x", "y")}.items():
        for code in [1, 0]:
            R = v2_rows_at_points(exl, exl[cx].to_numpy(), exl[cy].to_numpy(), code, sc2, ballp, PA)
            mu = np.exp(np.clip(v2.design(R, "C") @ th2, -30, 10))
            pr_, _ = v2.simulate(par2, R, ballp, mu=mu)
            pts.append({"destination": nm, "trajectory": "lofted" if code else "ground", "n": len(exl),
                        "mean_p_raw": pr_.mean(), "median_p_raw": np.median(pr_), "share_p_lt_0.1": (pr_ < 0.1).mean()})
    err = np.hypot(exl["dest_x"] - exl["x_rec_event"], exl["dest_y"] - exl["y_rec_event"])
    pts.append({"destination": "v2 chosen destination (full fit) to real reception: median / p90 error (m)",
                "trajectory": "-", "n": len(exl), "mean_p_raw": err.median(), "median_p_raw": err.quantile(.9)})
    lt, lpt = pd.DataFrame(lrows), pd.DataFrame(pts)
    lt.to_csv(OUTPUT_DIR / "step3v3_diag_lofted.csv", index=False)
    lband.to_csv(OUTPUT_DIR / "step3v3_diag_lofted_bands.csv")
    lpt.to_csv(OUTPUT_DIR / "step3v3_diag_lofted_points.csv", index=False)
    md("## 3. Lofted passes poor (AUC 0.683, ECE 0.125, slope 0.49)\n\n"
       "Per-trajectory P of v2 on executed passes by observed class (`step3v3_diag_lofted.csv`; `*_full` = full-data "
       "fit, raw, in-sample; `p` = OOF calibrated):\n\n" + tbl(lt.set_index(["subset", "score"])) + "\n\n"
       "Observed lofted by distance (`step3v3_diag_lofted_bands.csv`; share_header = the passer headed it):\n\n"
       + tbl(lband) + "\n\nv2 physics + factors at fixed destinations, completed observed-lofted passes "
       "(`step3v3_diag_lofted_points.csv`; no run branch at these points):\n\n"
       + tbl(lpt.set_index(["destination", "trajectory"])))

    # ---------------------------------------------------------------- D4 closing speed
    exo = o[o["is_receiver"]].reset_index(drop=True)
    fx = exo[["press_log_dist", "press_closing", "passer_speed", "is_header", "one_touch", "succ", "dist",
              "lofted_obs"]].astype(float).copy()
    vxr, vyr = exo["vx"].fillna(0), exo["vy"].fillna(0)
    uxr, uyr = exo["x"] - exo["bx"], exo["y"] - exo["by"]
    nr = np.maximum(np.hypot(uxr, uyr), EPS)
    fx["rec_v_toward"] = -(vxr * uxr / nr + vyr * uyr / nr)
    fx["rec_v_perp"] = np.abs(vxr * uyr / nr - vyr * uxr / nr)
    fx["press_dist"] = np.exp(fx["press_log_dist"])
    cols = ["press_log_dist", "press_closing", "passer_speed", "is_header", "one_touch", "rec_v_toward", "rec_v_perp"]
    cm = fx[cols + ["lofted_obs", "dist", "succ"]].corr()
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    Xv = sm.add_constant(fx[cols]).to_numpy()
    vif = pd.Series([variance_inflation_factor(Xv, i) for i in range(1, Xv.shape[1])], index=cols, name="VIF")
    fx["closing_tercile"] = pd.qcut(fx["press_closing"], 3, labels=["low", "mid", "high"])
    fx["dist_tercile"] = pd.qcut(fx["press_dist"], 3, labels=["near", "mid", "far"])
    ct = fx.pivot_table(index="dist_tercile", columns="closing_tercile", values="succ", aggfunc="mean", observed=True)
    cn = fx.pivot_table(index="dist_tercile", columns="closing_tercile", values="succ", aggfunc="size", observed=True)
    lt2 = fx.pivot_table(index="dist_tercile", columns="closing_tercile", values="lofted_obs", aggfunc="mean", observed=True)
    pr2 = pd.read_csv(OUTPUT_DIR / "step3v2_params.csv")
    fold_beta = pr2[pr2["model"] == "C"][["label", "fold", "theta_press_closing", "theta_press_log_dist"]]
    cm.to_csv(OUTPUT_DIR / "step3v3_diag_factor_corr.csv")
    md("## 4. Opponent closing speed: counter-intuitive sign (beta -0.21)\n\n"
       "v2 definition (`pass_features` in step3v2): nearest valid opponent to the PASSER at the pass frame; "
       "closing = -(v_opp - v_passer) . u, u = unit vector passer -> opponent (positive = the gap shrinks). It "
       "describes the passer's situation, not the pass line or the reception, and it enters as a multiplier of the "
       "RECEIVER's miscontrol hazard.\n\nCorrelations on executed passes (`step3v3_diag_factor_corr.csv`; rec_* at "
       "the feet point):\n\n" + tbl(cm, 2) + "\n\nVIF of the v2 factor set:\n\n" + tbl(vif.to_frame(), 2)
       + "\n\nCompletion rate by nearest-opponent distance tercile (rows) x closing tercile (columns); counts; "
       "share lofted:\n\n" + tbl(ct) + "\n\n" + tbl(cn, 0) + "\n\n" + tbl(lt2)
       + "\n\nv2 model C estimates per fit:\n\n" + tbl(fold_beta.set_index(["label", "fold"])))

    # ---------------------------------------------------------------- D6 step-2 re-run diff
    if args.step2_before:
        diff_rows = step2_diff(Path(args.step2_before))
        md("## 6. Step 2 re-run (before the v3 fit)\n\n`pipeline/step2_option_set.py` re-run on 11-10 (2 workers, "
           "STEP1_N_WORKERS lowered 6 -> 2 for memory). Diff of every output vs the copy taken just before "
           "(`step3v3_step2_rerun_diff.csv`):\n\n" + tbl(diff_rows.set_index("file"), 4))

    # ---------------------------------------------------------------- D7 speed_difference
    md("## 7. `speed_difference` sanity check (never an input)\n\n" + speed_difference_check(p, PA, o))
    log(f"==== DIAG done in {time.time() - t_start:.0f}s")


def step2_diff(before: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(before.glob("step2_*")):
        new = (OUTPUT_DIR / "cache" / f.name) if f.suffix == ".parquet" else (OUTPUT_DIR / f.name)
        a = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        b = pd.read_parquet(new) if f.suffix == ".parquet" else pd.read_csv(new)
        row = {"file": f.name, "rows_before": len(a), "rows_after": len(b), "cols": a.shape[1]}
        if a.shape == b.shape:
            ch = []
            for c in a.columns:
                x, y = a[c], b[c]
                if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                    xf, yf = x.astype(float).to_numpy(), y.astype(float).to_numpy()
                    ne = ~np.isclose(xf, yf, rtol=1e-9, atol=1e-12, equal_nan=True)
                    mx = float(np.nanmax(np.abs(xf - yf)[ne])) if ne.any() else 0.0
                else:
                    ne, mx = (x.astype(str) != y.astype(str)).to_numpy(), np.nan
                if ne.any():
                    ch.append(f"{c}: {int(ne.sum())} cells" + ("" if np.isnan(mx) else f" (max |diff| {mx:.4g})"))
            row["changes"] = "identical" if not ch else "; ".join(ch)
        else:
            row["changes"] = "shape changed"
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "step3v3_step2_rerun_diff.csv", index=False)
    return out


def speed_difference_check(p, PA, o) -> str:
    """speed_difference lives on on_ball_engagement rows (engager = player_id, carrier = player_targeted_id).
    Engagements on our passer that cover the pass frame vs our tracking quantities for the same engager; and the
    targeted passing_option speed_avg vs our receiver speed at the pass frame."""
    rows, po_rows = [], []
    pp = p.merge(o[o["is_receiver"]][KEY + ["vx", "vy"]].rename(columns={"vx": "rvx", "vy": "rvy"}), on=KEY, how="left")
    pids = PA["player_id"]
    for mid in np.sort(p["match_id"].unique()):
        ev = load_events(int(mid))
        obe = ev[(ev["event_type"] == "on_ball_engagement") & ev["speed_difference"].notna()]
        q = pp[pp["match_id"] == mid]
        for r in q.itertuples(index=False):
            m = obe[(obe["player_targeted_id"] == r.player_id) & (obe["frame_start"] <= r.frame_end)
                    & (obe["frame_end"] >= r.frame_end)]
            if not len(m):
                continue
            e = m.iloc[0]
            pi_ = int(r.pidx)
            cj = np.flatnonzero(pids[pi_] == e["player_id"])
            ck = np.flatnonzero(PA["is_passer"][pi_])
            if not (len(cj) and len(ck)):
                continue
            j, kk = cj[0], ck[0]
            sd = np.hypot(PA["vx"][pi_, j], PA["vy"][pi_, j]) - np.hypot(PA["vx"][pi_, kk], PA["vy"][pi_, kk])
            dx, dy = PA["x"][pi_, j] - PA["x"][pi_, kk], PA["y"][pi_, j] - PA["y"][pi_, kk]
            dn = max(float(np.hypot(dx, dy)), EPS)
            clos = -((PA["vx"][pi_, j] - PA["vx"][pi_, kk]) * dx / dn + (PA["vy"][pi_, j] - PA["vy"][pi_, kk]) * dy / dn)
            rows.append({"match_id": mid, "event_id": r.event_id, "sc_speed_difference": e["speed_difference"],
                         "our_speed_diff_kmh": 3.6 * sd, "our_closing_kmh": 3.6 * clos,
                         "our_press_closing_kmh": 3.6 * r.press_closing, "engager_dist_m": dn,
                         "frames_since_engagement_start": r.frame_end - e["frame_start"]})
        po = ev[ev["event_type"] == "passing_option"][["event_id", "speed_avg"]].rename(columns={"event_id": "po_id"})
        q2 = q[q["targeted_passing_option_event_id"].notna()].merge(
            po, left_on="targeted_passing_option_event_id", right_on="po_id")
        for r in q2.itertuples(index=False):
            po_rows.append({"sc_po_speed_avg_kmh": r.speed_avg,
                            "our_receiver_speed_kmh": 3.6 * np.hypot(np.nan_to_num(r.rvx), np.nan_to_num(r.rvy))})
    a, b = pd.DataFrame(rows), pd.DataFrame(po_rows).dropna()
    out = []
    for c in ["our_speed_diff_kmh", "our_closing_kmh", "our_press_closing_kmh"]:
        if len(a):
            out.append({"pair": f"SC speed_difference vs {c}", "n": len(a), "pearson": a["sc_speed_difference"].corr(a[c]),
                        "spearman": a["sc_speed_difference"].corr(a[c], method="spearman"),
                        "median_sc": a["sc_speed_difference"].median(), "median_ours": a[c].median(),
                        "median_abs_diff": (a["sc_speed_difference"] - a[c]).abs().median()})
    if len(b):
        out.append({"pair": "SC targeted passing_option speed_avg vs our receiver speed", "n": len(b),
                    "pearson": b["sc_po_speed_avg_kmh"].corr(b["our_receiver_speed_kmh"]),
                    "spearman": b["sc_po_speed_avg_kmh"].corr(b["our_receiver_speed_kmh"], method="spearman"),
                    "median_sc": b["sc_po_speed_avg_kmh"].median(), "median_ours": b["our_receiver_speed_kmh"].median(),
                    "median_abs_diff": (b["sc_po_speed_avg_kmh"] - b["our_receiver_speed_kmh"]).abs().median()})
    res = pd.DataFrame(out)
    res.to_csv(OUTPUT_DIR / "step3v3_speed_difference_check.csv", index=False)
    a.to_csv(OUTPUT_DIR / "step3v3_speed_difference_pairs.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    if len(a):
        ax[0].scatter(a["our_speed_diff_kmh"], a["sc_speed_difference"], s=4, alpha=.3)
        ax[0].set_xlabel("ours: |v engager| - |v passer| at the pass frame (km/h)")
        ax[0].set_ylabel("SkillCorner speed_difference")
        ax[0].plot([-20, 20], [-20, 20], color="0.5", lw=1, ls="--")
    if len(b):
        ax[1].scatter(b["our_receiver_speed_kmh"], b["sc_po_speed_avg_kmh"], s=4, alpha=.2)
        ax[1].set_xlabel("ours: receiver speed at the pass frame (km/h)")
        ax[1].set_ylabel("SkillCorner targeted passing_option speed_avg (km/h)")
        ax[1].plot([0, 35], [0, 35], color="0.5", lw=1, ls="--")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step3v3_speed_difference_check.png", dpi=110)
    plt.close(fig)
    log("D7 speed_difference\n" + res.round(3).to_string())
    return ("`speed_difference` exists only on `on_ball_engagement` rows (null on passing_option, player_possession "
            "and off_ball_run); its definition is not documented. Engagements whose carrier is our passer and that "
            "cover the pass frame are compared with our tracking quantities for the same engager "
            "(`step3v3_speed_difference_check.csv`, pairs `step3v3_speed_difference_pairs.csv`, scatter "
            "`step3v3_speed_difference_check.png`). The receiver-movement input (receiver speed) is compared with "
            "the targeted passing option's `speed_avg` (km/h, averaged over the option event, not at the pass "
            "frame):\n\n" + tbl(res.set_index("pair")))




# ============================================================================================ fit stage
def setup(only=None):
    """Data, learned ball / reach / playability, screened destination table (cached) and scalers."""
    p, PA, o, ballp, bf, cls, btab, bd = prepare(only)
    a, b, n_r, _ = reach_line(o)
    zq, wq, nz = playability(bf)
    play = (zq, wq)
    meta = {"n_opt": len(o), "reach": (round(a, 6), round(b, 6)), "step": P.V3_DEST_GRID_STEP_M.value,
            "top_m": P.V3_DEST_TOP_M.value, "ref": REF, "only": None if only is None else [int(m) for m in only],
            "play_n": nz}
    meta_f = SCREEN_PQ.with_suffix(".meta.pkl")
    ok = SCREEN_PQ.exists() and meta_f.exists() and pickle.loads(meta_f.read_bytes()) == meta
    if not ok:
        t0 = time.time()
        log(f"screening {len(o)} options: lattice step {meta['step']} m, reach a={a:.3f} b={b:.3f}, top {meta['top_m']}")
        keep = screen(o, PA, ballp, play, reach=(a, b))
        keep.to_parquet(SCREEN_PQ, index=False)
        meta_f.write_bytes(pickle.dumps(meta))
        log(f"screening done {time.time() - t0:.0f}s: kept rows {len(keep)} ({len(keep) / len(o):.1f}/option); "
            f"lattice size per option x traj median {keep.groupby(['oidx', 'traj'])['n_lattice'].first().median():.0f}")
    _DEST.clear()
    dest = load_dest()
    ex = o[o["is_receiver"]].reset_index(drop=True)
    R_ex = build_R(ex, dest_for(dest, ex), PA, ["ground", "lofted"])
    scal = scalers(R_ex)
    del R_ex
    ctx = {"PA": PA, "ballp": ballp, "play": play, "scal": scal, "screen_pq": str(SCREEN_PQ)}
    learned = {"reach_a": a, "reach_b": b, "reach_n": n_r, "play_n": nz, "traj_classes": cls, "ball": ballp,
               "play_table_z": zq, "play_table_w": wq}
    return p, o, ex, ctx, learned, btab


def make_job(label, model, fold, closing, ex, o, ctx, start, theta0, maxiter, simplex_step, test_matches=None,
             with_opts=False):
    tr = ex if test_matches is None else ex[~ex["match_id"].isin(test_matches)]
    te = None if test_matches is None else ex[ex["match_id"].isin(test_matches)]
    ot = o[o["match_id"].isin(test_matches)] if (with_opts and test_matches is not None) else None
    return (label, model, fold, closing, tr, te, ot, start, theta0, maxiter, simplex_step, ctx)


def closing_screen(ex, ctx, fB, fold_of):
    """mu-block screen of the closing variants with model B physics held at its full-data fit."""
    t0 = time.time()
    dest = load_dest()
    pim = traj_prior_fit(ex)
    ft = Fitter(ex, dest_for(dest, ex), ctx["PA"], ctx["ballp"], ctx["play"], "C", "none", ctx["scal"],
                traj_prior_apply(pim, ex), tag="closing screen")
    ch = ft.chunks(fB["par"])
    nr = len(ft.R["opt"])
    y = ft.y
    folds = ex["match_id"].map(fold_of).to_numpy()
    matches = np.sort(ex["match_id"].unique())
    pass_match = ex["match_id"].to_numpy()
    rng = np.random.default_rng(P.V2_BOOT_SEED.value)
    draws = [rng.choice(matches, size=len(matches), replace=True) for _ in range(MU_BOOT_B)]
    aggs = {}
    for f in range(P.V2_N_FOLDS.value):
        trm = folds != f
        pf = traj_prior_fit(ex[trm])
        aggs[f] = Agg(ft.R, len(ex), "mix", traj_prior_apply(pf, ex))
    rows = []
    for var in P.V3_CLOSING_VARIANTS.value:
        cols = factors_for("C", var)
        X = design(ft.R, cols, ctx["scal"])
        th0 = np.r_[np.log(0.5), np.zeros(len(cols))]
        th_full, f_full = fit_mu(ch, X, nr, ft.agg, y, np.ones(len(y)), th0)
        ci = cols.index(var) + 1 if var != "none" else None
        fold_b, oof = [], np.zeros(len(y))
        for f in range(P.V2_N_FOLDS.value):
            trm = folds != f
            th_f, _ = fit_mu(ch, X, nr, aggs[f], y, trm.astype(float), th_full)
            mu = np.exp(np.clip(X @ th_f, -30, 10))
            Pr, _ = v2.p_of_mu(ch, mu, nr)
            pp = aggs[f].p(Pr)
            ab = platt_fit(pp[trm], y[trm])
            oof[~trm] = platt_apply(pp[~trm], ab)
            fold_b.append(th_f[ci] if ci else np.nan)
        boots = []
        if ci:
            for dr in draws:
                cnt = pd.Series(dr).value_counts()
                w = pd.Series(pass_match).map(cnt).fillna(0).to_numpy(float)
                th_b, _ = fit_mu(ch, X, nr, ft.agg, y, w, th_full)
                boots.append(th_b[ci])
        boots = np.array(boots)
        m = metrics(oof, y)
        good_sign = {"press_closing": 1, "dest_opp_closing": 1, "dest_time_adv": -1}.get(var, 0)
        row = {"variant": var, "beta_full": th_full[ci] if ci else np.nan, "nll_full_in_sample": f_full,
               **{f"beta_fold{f}": b for f, b in enumerate(fold_b)},
               "boot_lo95": np.quantile(boots, .025) if len(boots) else np.nan,
               "boot_hi95": np.quantile(boots, .975) if len(boots) else np.nan, "n_boot": len(boots),
               "interpretable_sign": {1: "+ (more closing -> more miscontrol)",
                                      -1: "- (more time advantage -> less miscontrol)"}.get(good_sign, "-"),
               "oof_log_loss_cal": m["log_loss"], "oof_auc": m["auc"], "oof_ece": m["ece_10"]}
        if ci:
            fb = np.array(fold_b)
            row["passes_rule"] = bool(np.all(np.sign(fb) == good_sign) and
                                      ((good_sign > 0 and row["boot_lo95"] > 0) or (good_sign < 0 and row["boot_hi95"] < 0)))
        else:
            row["passes_rule"] = True
        rows.append(row)
        log(f"closing variant {var}: beta {row['beta_full']:.3f} folds {np.round(fold_b, 3)} boot "
            f"[{row['boot_lo95']:.3f}, {row['boot_hi95']:.3f}] oof ll {m['log_loss']:.5f} auc {m['auc']:.4f} "
            f"rule {row['passes_rule']} ({time.time() - t0:.0f}s)")
    del ch, ft
    tab = pd.DataFrame(rows)
    cand = tab[tab["passes_rule"] & (tab["variant"] != "none")]
    chosen = cand.sort_values("oof_log_loss_cal")["variant"].iloc[0] if len(cand) else "none"
    tab["chosen"] = tab["variant"] == chosen
    tab.to_csv(OUTPUT_DIR / "step3v3_closing_variants.csv", index=False)
    return chosen, tab


def play_sensitivity(ex, ctx, fB):
    """Total log-lik of model B (physics at its full fit, mu block re-optimised) with the learned playability vs
    hard height thresholds (v2-like h_reach)."""
    dest = load_dest()
    pim = traj_prior_fit(ex)
    ft = Fitter(ex, dest_for(dest, ex), ctx["PA"], ctx["ballp"], ctx["play"], "B", "none", ctx["scal"],
                traj_prior_apply(pim, ex), tag="play sensitivity")
    zq, wq = ctx["play"]
    variants = {"survival (used)": ctx["play"]}
    for h in [0.12, float(np.interp(0.5, wq[::-1], zq[::-1])), float(np.interp(0.1, wq[::-1], zq[::-1])), 50.0]:
        variants[f"hard threshold h={h:.2f} m"] = (np.array([0, h, h + 1e-4, 1e3], np.float32), np.array([1, 1, 0, 0], np.float32))
    rows = []
    th0 = np.asarray(fB["theta"], float)
    for nm, pl in variants.items():
        ft.play = pl
        th, f, _ = ft.profile(fB["par"], th0)
        rows.append({"playability": nm, "nll_mean": f, "theta": np.round(th, 3).tolist()})
        log(f"play sensitivity {nm}: nll {f:.6f}")
    tab = pd.DataFrame(rows)
    tab["delta_total_loglik_vs_used"] = -(tab["nll_mean"] - tab["nll_mean"].iloc[0]) * len(ex)
    tab.to_csv(OUTPUT_DIR / "step3v3_playability_sensitivity.csv", index=False)
    return tab


def sandwich(ex, ctx, fC, h=P.V3_CURV_STEP.value):
    """Joint (physics + mu block) numerical Hessian of the total log-likelihood at the C full fit; per-pass scores;
    model-based and cluster-robust (by match) covariance."""
    t0 = time.time()
    dest = load_dest()
    pim = fC["pim"]
    ft = Fitter(ex, dest_for(dest, ex), ctx["PA"], ctx["ballp"], ctx["play"], "C", fC["closing"], ctx["scal"],
                traj_prior_apply(pim, ex), tag="sandwich")
    nr = len(ft.R["opt"])
    th = np.asarray(fC["theta"], float)
    v0 = to_vec(fC["par"])
    k_ph, k_mu = len(v0), len(th)
    names = PHYS_NAMES + ["log_mu0"] + ft.cols
    cache = {}

    def chunks_at(dv):
        key = tuple(np.round(dv, 8))
        if key not in cache:
            cache.clear()
            cache[key] = ft.chunks(from_vec(v0 + dv, PHYS_NAMES, fC["par"]))
        return cache[key]

    def tot(dv, theta):
        li, gi = nll_mu(theta, chunks_at(dv), ft.X, nr, ft.agg, ft.y, ft.wts, per_pass=True)
        return li, gi

    zero = np.zeros(k_ph)
    l0, g0 = tot(zero, th)
    H = np.zeros((k_ph + k_mu, k_ph + k_mu))  # Hessian of the total NEGATIVE log-lik
    S = np.zeros((len(ft.y), k_ph + k_mu))     # per-pass scores of the log-lik
    S[:, k_ph:] = g0
    fvals = {}
    # mu block: derivative of the analytic gradient
    for j in range(k_mu):
        gp = tot(zero, th + 1e-3 * np.eye(k_mu)[j])[1].sum(0)
        gm = tot(zero, th - 1e-3 * np.eye(k_mu)[j])[1].sum(0)
        H[k_ph:, k_ph + j] = -(gp - gm) / 2e-3
    diag_h2 = {}
    for i in range(k_ph):
        e = np.eye(k_ph)[i] * h
        lp, gp = tot(e, th)
        lm, gm = tot(-e, th)
        fvals[(i, 1)], fvals[(i, -1)] = -lp.sum(), -lm.sum()
        S[:, i] = (lp - lm) / (2 * h)
        H[k_ph:, i] = -(gp.sum(0) - gm.sum(0)) / (2 * h)
        H[i, i] = (fvals[(i, 1)] + fvals[(i, -1)] - 2 * (-l0.sum())) / h ** 2
        lp2, _ = tot(2 * e, th)
        lm2, _ = tot(-2 * e, th)
        diag_h2[PHYS_NAMES[i]] = ((-lp2.sum()) + (-lm2.sum()) - 2 * (-l0.sum())) / (2 * h) ** 2
    for i in range(k_ph):
        for j in range(i + 1, k_ph):
            ei, ej = np.eye(k_ph)[i] * h, np.eye(k_ph)[j] * h
            fpp = -tot(ei + ej, th)[0].sum()
            fpm = -tot(ei - ej, th)[0].sum()
            fmp = -tot(-ei + ej, th)[0].sum()
            fmm = -tot(-ei - ej, th)[0].sum()
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    H[:k_ph, k_ph:] = H[k_ph:, :k_ph].T
    H = (H + H.T) / 2
    cache.clear()
    grad_norm = np.abs(S.sum(0))
    match = ex["match_id"].to_numpy()
    Sm = pd.DataFrame(S).groupby(match).sum().to_numpy()
    B = Sm.T @ Sm
    out = {"names": names, "H": H, "B": B, "grad_total": S.sum(0), "diag_h2": diag_h2, "secs": time.time() - t0}
    try:
        Hi = np.linalg.inv(H)
        out["V_model"] = Hi
        out["V_sandwich"] = Hi @ B @ Hi
        out["eig_min"] = float(np.linalg.eigvalsh(H).min())
    except np.linalg.LinAlgError:
        out["V_model"] = out["V_sandwich"] = np.full_like(H, np.nan)
        out["eig_min"] = np.nan
    log(f"sandwich done {out['secs']:.0f}s; min eigenvalue of H {out['eig_min']:.4g}; |score sum| max "
        f"{grad_norm.max():.3g}")
    return out


def boot_job(job):
    """Worker: full-refit bootstrap by match (physics NM warm started + mu block), a batch of replicates."""
    (bid, draws, ex, ctx, fC) = job
    dest = load_dest(ctx["screen_pq"])
    pim = fC["pim"]
    ft = Fitter(ex, dest_for(dest, ex), ctx["PA"], ctx["ballp"], ctx["play"], "C", fC["closing"], ctx["scal"],
                traj_prior_apply(pim, ex), tag=f"boot batch {bid}")
    pass_match = ex["match_id"].to_numpy()
    out = []
    part = CACHE / f"step3v3_boot_part{bid}.pkl"
    if part.exists():
        out = pickle.loads(part.read_bytes())
    for r, dr in enumerate(draws):
        if r < len(out):
            continue
        cnt = pd.Series(dr).value_counts()
        ft.wts = pd.Series(pass_match).map(cnt).fillna(0).to_numpy(float)
        ft.theta = np.asarray(fC["theta"], float)
        ft.n_eval = 0
        ft.tag = f"boot {bid}.{r}"
        t0 = time.time()
        par, th, f, info = ft.fit(fC["par"], ctx.get("boot_maxiter", P.V3_BOOT_MAXITER.value), P.V3_BOOT_SIMPLEX.value)
        out.append({"batch": bid, "rep": r, "par": par, "theta": th, "nll": f, "converged": info["converged"],
                    "nfev": info["nfev"], "secs": time.time() - t0,
                    "at_bound": at_bound(par) + theta_at_bound(th, ft.cols)})
        part.write_bytes(pickle.dumps(out))
        log(f"boot {bid}.{r}: nll {f:.5f} nfev {info['nfev']} conv {info['converged']} {time.time() - t0:.0f}s",
            {k: round(v, 4) for k, v in par.items()}, np.round(th, 3).tolist())
    return out


def numeric_checks(o, ex, ctx, fC, learned):
    """Screened vs full lattice (P max) at the final parameters on 2 matches; lattice step 1.0 vs 1.5 and dt 0.05
    vs 0.1 on executed passes of 1 match."""
    rows = []
    mids = np.sort(o["match_id"].unique())[:2]
    oo = o[o["match_id"].isin(mids)].reset_index(drop=True)
    reach = (learned["reach_a"], learned["reach_b"])
    pim = fC["pim"]
    dest = load_dest()

    def pmax_traj(frame, dest_fn, dt=DT, chunk=1500):
        out = {0: [], 1: []}
        for s in range(0, len(frame), chunk):
            sub = frame.iloc[s:s + chunk]
            R = build_R(sub, dest_fn(sub), ctx["PA"], ["ground", "lofted"])
            X = design(R, factors_for("C", fC["closing"]), ctx["scal"])
            mu = np.exp(np.clip(X @ fC["theta"], -30, 10))
            pr, _ = simulate(fC["par"], R, ctx["ballp"], ctx["play"], mu=mu, dt=dt)
            for code in [0, 1]:
                ii = np.flatnonzero(R["traj"] == code)
                out[code].append(v2.GroupMax(R["opt"][ii]).max(pr[ii])[0])
        res = {k: np.concatenate(v) for k, v in out.items()}
        pi = traj_prior_apply(pim, frame)
        return res, (1 - pi) * res[0] + pi * res[1]

    def lat_fn(step):
        return lambda sub: lattice(sub, ctx["ballp"]["flight"], ["ground", "lofted"], reach, step)

    def scr_fn(sub):
        return dest_for(dest, sub)

    a_full, m_full = pmax_traj(oo, lat_fn(P.V3_DEST_GRID_STEP_M.value))
    a_scr, m_scr = pmax_traj(oo, scr_fn)
    for code, nm in [(0, "ground"), (1, "lofted")]:
        dd = a_full[code] - a_scr[code]
        rows.append({"check": f"screened top-{P.V3_DEST_TOP_M.value} vs full lattice, P max {nm}, 2 matches, all "
                              f"options (n={len(oo)})", "max_abs": np.abs(dd).max(), "mean_abs": np.abs(dd).mean(),
                     "share_gt_0.01": (np.abs(dd) > 0.01).mean()})
    dd = m_full - m_scr
    rows.append({"check": "screened vs full lattice, P mixture (raw)", "max_abs": np.abs(dd).max(),
                 "mean_abs": np.abs(dd).mean(), "share_gt_0.01": (np.abs(dd) > 0.01).mean()})
    e1 = ex[ex["match_id"] == mids[0]].reset_index(drop=True)
    _, m15 = pmax_traj(e1, lat_fn(P.V3_DEST_GRID_STEP_M.value))
    _, m10 = pmax_traj(e1, lat_fn(1.0))
    dd = m10 - m15
    rows.append({"check": f"full lattice step 1.0 vs {P.V3_DEST_GRID_STEP_M.value} m, P mixture, executed, 1 match "
                          f"(n={len(e1)})", "max_abs": np.abs(dd).max(), "mean_abs": np.abs(dd).mean(),
                 "share_gt_0.01": (np.abs(dd) > 0.01).mean()})
    _, md1 = pmax_traj(e1, scr_fn)
    _, md05 = pmax_traj(e1, scr_fn, dt=DT / 2)
    dd = md05 - md1
    rows.append({"check": f"dt {DT / 2} vs {DT} s, P mixture, executed, 1 match", "max_abs": np.abs(dd).max(),
                 "mean_abs": np.abs(dd).mean(), "share_gt_0.01": (np.abs(dd) > 0.01).mean()})
    tab = pd.DataFrame(rows)
    log("numeric checks\n" + tab.round(5).to_string())
    return tab


def timing(n_matches):
    """Build + screen on the first N matches and time one likelihood evaluation per model; extrapolate."""
    log(f"==== step3v3 TIMING on {n_matches} matches")
    mids = np.sort(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())
    global SCREEN_PQ
    SCREEN_PQ = CACHE / "step3v3_dest_screen_timing.parquet"
    t0 = time.time()
    p, o, ex, ctx, learned, _ = setup(mids[:n_matches])
    t_setup = time.time() - t0
    n_opt_full = 155730
    log(f"timing: setup+screen {t_setup:.0f}s for {len(o)} options -> full screen ~{t_setup * n_opt_full / len(o) / 60:.0f} min")
    pim = traj_prior_fit(ex)
    res = {}
    for model in ["A", "B", "C"]:
        dest = load_dest()
        ft = Fitter(ex, dest_for(dest, ex), ctx["PA"], ctx["ballp"], ctx["play"], model, "press_closing", ctx["scal"],
                    traj_prior_apply(pim, ex))
        t1 = time.time()
        th, f, _ = ft.profile(START)
        t2 = time.time()
        th, f, _ = ft.profile(START)
        t3 = time.time()
        res[model] = t3 - t2
        log(f"timing model {model}: executed {len(ex)}, rows {len(ft.R['opt'])} ({len(ft.R['opt']) / len(ex):.1f}/pass), "
            f"eval {t2 - t1:.2f}s (warm {t3 - t2:.2f}s), nll {f:.4f}")
    scale = 15570 / len(ex)
    ev = {"full": 450, "fold_cold": 400, "boot": 120}
    tA, tB, tC = (res[m] * scale for m in "ABC")
    t_full = (tA + tB) * ev["full"] + tC * ev["full"]
    t_folds = 5 * 0.8 * (tA + tB + tC) * ev["fold_cold"]
    t_boot = P.V3_BOOT_B.value * tC * ev["boot"]
    t_screen = t_setup * n_opt_full / len(o)
    t_sand = 70 * tC
    total = t_screen + (t_full + t_folds) / N_WORKERS + t_boot / N_WORKERS + t_sand + 1800
    log(f"timing extrapolation (assumed evals: {ev}): per-eval full data A {tA:.1f}s B {tB:.1f}s C {tC:.1f}s; "
        f"screen {t_screen / 60:.0f} min; fits {(t_full + t_folds) / N_WORKERS / 3600:.1f} h; bootstrap "
        f"{t_boot / N_WORKERS / 3600:.1f} h; sandwich {t_sand / 60:.0f} min; TOTAL ~{total / 3600:.1f} h with {N_WORKERS} workers")


def main(args):
    t_start = time.time()
    log("==== step3v3 FIT start", vars(args), f"workers {N_WORKERS}")
    only = None
    if args.debug_matches:
        global SCREEN_PQ, FITS_PKL
        SCREEN_PQ = CACHE / "step3v3_dest_screen_debug.parquet"
        FITS_PKL = CACHE / "step3v3_fits_debug.pkl"
        only = np.sort(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())[
            :args.debug_matches]
    p, o, ex, ctx, learned, btab = setup(only)
    log("learned: reach a,b", (round(learned["reach_a"], 3), round(learned["reach_b"], 3)), "n", learned["reach_n"],
        "| playability n", learned["play_n"], "| ball", learned["ball"])
    matches = np.sort(o["match_id"].unique())
    fold_of = v2.make_folds(matches, P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    ex["fold"] = ex["match_id"].map(fold_of)
    o["fold"] = o["match_id"].map(fold_of)
    log(f"passes {len(p)}, options {len(o)}, executed {len(ex)}, folds {np.bincount(ex['fold'])}")
    fits = load_fits()
    MF, MI = args.maxiter_full, args.maxiter_fold
    th_start = None

    def rec(r):
        key = (r["model"], r["label"], r["fold"])
        fits[key] = r
        save_fits(fits)
        flags = at_bound(r["par"]) + theta_at_bound(r["theta"], r["cols"])
        ni = [c["param"] for c in r["curv"] if c["flag"]]
        log(f"done {key}: nll {r['nll']:.6f} nfev {r['info']['nfev']} converged {r['info']['converged']} "
            f"{r['secs_total']:.0f}s", {k: round(v, 4) for k, v in r["par"].items()}, np.round(r["theta"], 3).tolist(),
            ("AT_BOUND: " + ",".join(flags)) if flags else "", ("NOT_IDENTIFIED: " + ",".join(ni)) if ni else "")

    def test_m(f):
        return [m for m, g in fold_of.items() if g == f]

    # ---- stage 1: A and B full, cold at START
    jobs = [make_job("full", m, "all", "none", ex, o, ctx, START, th_start, MF, P.V2_NM_SIMPLEX_STEP.value)
            for m in ["A", "B"] if (m, "full", "all") not in fits]
    run_pool(fit_job, jobs, N_WORKERS, rec)
    log(f"stage 1 done {time.time() - t_start:.0f}s")
    fB = fits[("B", "full", "all")]
    # ---- closing-variant screen (mu block, B physics)
    if "closing" not in fits:
        chosen, ctab = closing_screen(ex, ctx, fB, fold_of)
        fits["closing"] = {"chosen": chosen, "table": ctab}
        save_fits(fits)
    closing = fits["closing"]["chosen"]
    log(f"closing variant chosen: {closing}")
    if "play_sens" not in fits:
        fits["play_sens"] = play_sensitivity(ex, ctx, fB)
        save_fits(fits)
    # ---- stage 2: C full (warm at B) + all folds COLD at START
    nC = len(factors_for("C", closing))
    jobs = []
    if ("C", "full", "all") not in fits:
        jobs.append(make_job("full", "C", "all", closing, ex, o, ctx, fB["par"], np.r_[fB["theta"], np.zeros(nC - 1)],
                             MF, P.V2_NM_SIMPLEX_STEP.value))
    for f in range(P.V2_N_FOLDS.value):
        for m in ["C", "A", "B"]:
            if (m, "cv5", f) not in fits:
                jobs.append(make_job("cv5", m, f, closing if m == "C" else "none", ex, o, ctx, START, None, MI,
                                     P.V2_NM_SIMPLEX_STEP.value, test_m(f), with_opts=(m == "C")))
    run_pool(fit_job, jobs, N_WORKERS, rec)
    log(f"stage 2 done {time.time() - t_start:.0f}s")
    fA, fC = fits[("A", "full", "all")], fits[("C", "full", "all")]

    # ---- OOF predictions on executed passes (+ OOF per candidate for C)
    for mdl in ["A", "B", "C"]:
        pr = pd.concat([fits[(mdl, "cv5", f)]["preds"]["ex_te"] for f in range(P.V2_N_FOLDS.value)])
        assert pr.index.is_unique and len(pr) == len(ex)
        ex = ex.join(pr.add_prefix(f"{mdl}_"))
    oof_opts = pd.concat([fits[("C", "cv5", f)]["preds"]["o_te"] for f in range(P.V2_N_FOLDS.value)]).sort_index()

    # ---- full-data predictions for every candidate (model C full fit, full-data Platt)
    if "full_pred" not in fits:
        t0 = time.time()
        full_pred = predict_options(o, dest_for(load_dest(), o), fC["par"], fC["theta"], "C", closing, ctx["PA"],
                                    ctx["ballp"], ctx["play"], ctx["scal"], fC["pim"])
        for c, ab in fC["platt"].items():
            full_pred[c.replace("_raw", "_cal")] = platt_apply(full_pred[c].to_numpy(), ab)
        fits["full_pred"] = full_pred
        save_fits(fits)
        log(f"full-data predictions for {len(o)} options: {time.time() - t0:.0f}s")
    full_pred = fits["full_pred"]
    exm = o["is_receiver"].to_numpy()
    for c in ["dest_tx", "dest_ty", "traj", "dest_feet"]:
        ex[f"Cfull_{c}"] = full_pred.loc[exm, c].to_numpy()

    # ---- CIs: sandwich at the C full fit, then full-refit bootstrap
    if "sandwich" not in fits:
        fits["sandwich"] = sandwich(ex, ctx, fC)
        save_fits(fits)
    if args.boot_stop and "boot" not in fits:
        parts = sorted(CACHE.glob("step3v3_boot_part*.pkl"))
        fits["boot"] = [r for f_ in parts for r in pickle.loads(f_.read_bytes())]
        save_fits(fits)
        log(f"bootstrap stopped by the user: {len(fits['boot'])} replicates kept")
    if "boot" not in fits or len(fits["boot"]) < args.boot:
        ctx["boot_maxiter"] = args.boot_maxiter
        rng = np.random.default_rng(P.V2_BOOT_SEED.value)
        draws = [rng.choice(matches, size=len(matches), replace=True) for _ in range(args.boot)]
        nb = max(1, N_WORKERS)
        bjobs = [(b, draws[b::nb], ex, ctx, fC) for b in range(nb)]
        t0 = time.time()
        res = run_pool(boot_job, bjobs, N_WORKERS)
        fits["boot"] = [r for part in res for r in part]
        save_fits(fits)
        log(f"bootstrap {len(fits['boot'])} replicates: {time.time() - t0:.0f}s")

    # ---- numeric checks
    if "numeric" not in fits:
        fits["numeric"] = numeric_checks(o, ex, ctx, fC, learned)
        save_fits(fits)

    # ---- HGB benchmark (same folds; features at the C full-data chosen destination)
    tx, ty = full_pred["dest_tx"].to_numpy(), full_pred["dest_ty"].to_numpy()
    o["f_seg_opp"], o["f_n_opp_3m"], o["f_tgt_opp"] = v2.path_features(o, ctx["PA"], tx, ty)
    o["f_speed"] = np.hypot(o["vx"].fillna(0), o["vy"].fillna(0))
    feats = ["dist", "angle", "f_speed", "f_seg_opp", "f_n_opp_3m", "f_tgt_opp", "is_detected"]
    exf = o.loc[o["is_receiver"]].reset_index(drop=True)
    ex["p_hgb"] = np.nan
    for f in range(P.V2_N_FOLDS.value):
        trm, tem = (exf["fold"] != f).to_numpy(), (exf["fold"] == f).to_numpy()
        mdl = HistGradientBoostingClassifier(**P.V2_HGB.value).fit(exf.loc[trm, feats].astype(float), exf.loc[trm, "succ"])
        ex.loc[tem, "p_hgb"] = mdl.predict_proba(exf.loc[tem, feats].astype(float))[:, 1]

    fits["scal"] = ctx["scal"]
    report(p, o, ex, fits, oof_opts, full_pred, learned, btab, args)
    log(f"==== FIT done in {time.time() - t_start:.0f}s")


# ============================================================================================ report
def param_table(fits):
    rows = []
    for key, r in fits.items():
        if not (isinstance(key, tuple) and len(key) == 3):
            continue
        cv = {c["param"]: c for c in r["curv"]}
        rows.append({"model": r["model"], "label": r["label"], "fold": r["fold"], "closing": r["closing"],
                     "n_train": r["n_train"], "nll_in": r["nll"], "nll_in_raw_pred": r["nll_in_raw"],
                     "nfev": r["info"]["nfev"], "converged": r["info"]["converged"], "secs_fit": r["info"]["secs_fit"],
                     **r["par"], **{f"theta_{c}": v for c, v in zip(["log_mu0"] + r["cols"], r["theta"])},
                     "AT_BOUND": ";".join(at_bound(r["par"]) + theta_at_bound(r["theta"], r["cols"])),
                     "NOT_IDENTIFIED": ";".join(c for c, v in cv.items() if v["flag"]),
                     **{f"se_log_{c}": v["se_log"] for c, v in cv.items()},
                     **{f"platt_{k}": str(tuple(np.round(v, 4))) for k, v in r["platt"].items()}})
    return pd.DataFrame(rows).sort_values(["model", "label", "fold"], key=lambda s: s.astype(str))


def report(p, o, ex, fits, oof_opts, full_pred, learned, btab, args):
    fC = fits[("C", "full", "all")]
    closing = fits["closing"]["chosen"]
    pt = param_table(fits)
    pt.to_csv(OUTPUT_DIR / "step3v3_params.csv", index=False)
    tr_parts = [pd.DataFrame(r["info"]["trace"]) for k, r in fits.items()
                if isinstance(k, tuple) and len(k) == 3 and r["info"]["trace"]]
    trace = pd.concat(tr_parts, ignore_index=True) if tr_parts else pd.DataFrame()
    trace.to_csv(OUTPUT_DIR / "step3v3_fit_trace.csv", index=False)
    curv = pd.concat([pd.DataFrame(r["curv"]).assign(model=k[0], label=k[1], fold=k[2]) for k, r in fits.items()
                      if isinstance(k, tuple) and len(k) == 3], ignore_index=True)
    curv.to_csv(OUTPUT_DIR / "step3v3_curvature.csv", index=False)
    fits["numeric"].to_csv(OUTPUT_DIR / "step3v3_numeric_checks.csv", index=False)

    # ---- CIs for all parameters: model-based, sandwich (cluster by match), full-refit bootstrap
    sw = fits["sandwich"]
    names = sw["names"]
    est = np.r_[to_vec(fC["par"]), fC["theta"]]
    boots = fits["boot"]
    bmat = np.array([np.r_[to_vec(b["par"]), b["theta"]] for b in boots]) if boots else np.zeros((0, len(est)))
    ci_rows = []
    for i, nm in enumerate(names):
        is_ph = i < len(PHYS_NAMES)
        back = (lambda v, nm=nm: np.exp(v) - SHIFT.get(nm, 0.0)) if is_ph else (lambda v: v)
        se_m = np.sqrt(sw["V_model"][i, i]) if np.isfinite(sw["V_model"][i, i]) and sw["V_model"][i, i] > 0 else np.nan
        se_s = np.sqrt(sw["V_sandwich"][i, i]) if np.isfinite(sw["V_sandwich"][i, i]) and sw["V_sandwich"][i, i] > 0 else np.nan
        row = {"param": nm, "space": "log(x + shift)" if is_ph else "linear (log-hazard coefficient)",
               "estimate": back(est[i]), "est_fit_space": est[i], "se_model": se_m, "se_sandwich_cluster": se_s,
               "model_lo95": back(est[i] - 1.96 * se_m), "model_hi95": back(est[i] + 1.96 * se_m),
               "sandwich_lo95": back(est[i] - 1.96 * se_s), "sandwich_hi95": back(est[i] + 1.96 * se_s),
               "n_boot": len(bmat)}
        if len(bmat):
            row.update({"boot_sd_fit_space": bmat[:, i].std(ddof=1), "boot_lo95": back(np.quantile(bmat[:, i], .025)),
                        "boot_hi95": back(np.quantile(bmat[:, i], .975)), "boot_median": back(np.median(bmat[:, i])),
                        "ratio_boot_sd_to_sandwich_se": bmat[:, i].std(ddof=1) / se_s if se_s else np.nan})
        if not is_ph and nm != "log_mu0":
            row["multiplier_on_miscontrol_hazard_per_unit"] = np.exp(est[i])
            row["scale_mean_sd"] = str(fits.get("scal", {}).get(nm, "binary"))
        ci_rows.append(row)
    ci = pd.DataFrame(ci_rows)
    ci["boot_converged_share"] = np.mean([b["converged"] for b in boots]) if boots else np.nan
    ci["boot_at_bound_any"] = ";".join(sorted({x for b in boots for x in b["at_bound"]})) if boots else ""
    ci.to_csv(OUTPUT_DIR / "step3v3_param_ci.csv", index=False)
    ci[ci["param"].isin(["log_mu0"] + fC["cols"])].to_csv(OUTPUT_DIR / "step3v3_factors.csv", index=False)
    log("parameter CIs\n" + ci[["param", "estimate", "sandwich_lo95", "sandwich_hi95", "boot_lo95", "boot_hi95",
                                "ratio_boot_sd_to_sandwich_se"]].round(4).to_string())

    # ---- metrics (OOF), v1 / v2 rows from their files
    ex["sc"] = ex["player_targeted_xpass_completion"]
    models = {"A_physics_ground_cal": "A_p_cal", "B_plus_lofted_mix_cal": "B_p_cal", "B_maxtraj_cal": "B_p_maxtraj_cal",
              "C_final_raw": "C_p_raw", "C_final_cal": "C_p_cal", "C_maxtraj_cal": "C_p_maxtraj_cal",
              "C_meandest_cal": "C_p_meandest_cal", "hgb_benchmark": "p_hgb"}
    sc_ok = ex["sc"].notna().to_numpy()
    mrows, rel = [], []
    for subset, msk in [("all_executed", np.ones(len(ex), bool)), ("same_passes_as_skillcorner", sc_ok)]:
        g = ex[msk]
        for mname, c in models.items():
            mrows.append({"version": "v3", "subset": subset, "model": mname, **metrics(g[c], g["succ"])})
            if subset == "same_passes_as_skillcorner":
                rel.append(reliability(g[c].to_numpy(), g["succ"].to_numpy()).assign(model=mname))
        if subset == "same_passes_as_skillcorner":
            mrows.append({"version": "-", "subset": subset, "model": "skillcorner_xpass", **metrics(g["sc"], g["succ"])})
            rel.append(reliability(g["sc"].to_numpy(), g["succ"].to_numpy()).assign(model="skillcorner_xpass"))
    m2 = pd.read_csv(OUTPUT_DIR / "step3v2_metrics.csv").assign(version="v2")
    m1 = pd.read_csv(OUTPUT_DIR / "step3_metrics.csv").assign(version="v1") if (OUTPUT_DIR / "step3_metrics.csv").exists() else None
    mt = pd.DataFrame(mrows)
    allm = pd.concat([mt, m2[m2["model"] != "skillcorner_xpass"]] + ([m1] if m1 is not None else []), ignore_index=True)
    allm.to_csv(OUTPUT_DIR / "step3v3_metrics.csv", index=False)
    log("metrics\n" + mt.round(4).to_string())
    rl = pd.concat(rel)
    rl.to_csv(OUTPUT_DIR / "step3v3_reliability.csv", index=False)

    # ---- breakdowns and v2 vs v3 per slice
    op2 = pd.read_parquet(CACHE / "step3v2_option_psuccess.parquet", columns=KEY + ["player_id", "is_receiver", "p"])
    ex = ex.merge(op2[op2["is_receiver"]][KEY + ["p"]].rename(columns={"p": "v2_p_cal"}), on=KEY, how="left")
    sc_ok = ex["sc"].notna().to_numpy()
    ex["tband"] = pd.cut(ex["dist"], P.V2_TABLE_BANDS.value, labels=P.V2_TABLE_BAND_LABELS.value, right=False).astype(str)
    ex["receiver_detected"] = ex["is_detected"]
    slices = ["tband", "receiver_detected", "traj_obs", "high_pass", "is_header", "one_touch"]
    brows, vrows = [], []
    g0 = ex[sc_ok]
    bmodels = {"A_physics_ground_cal": "A_p_cal", "B_plus_lofted_mix_cal": "B_p_cal", "C_final_cal": "C_p_cal",
               "C_maxtraj_cal": "C_p_maxtraj_cal", "hgb_benchmark": "p_hgb", "v2_C_final_cal": "v2_p_cal",
               "skillcorner_xpass": "sc"}
    for by in ["all"] + slices:
        groups = [("all", g0)] if by == "all" else list(g0.groupby(by))
        for lv, g in groups:
            for mname, c in bmodels.items():
                brows.append({"by": by, "level": str(lv), "model": mname, **metrics(g[c], g["succ"])})
            m2_, m3_, ms_ = metrics(g["v2_p_cal"], g["succ"]), metrics(g["C_p_cal"], g["succ"]), metrics(g["sc"], g["succ"])
            vrows.append({"by": by, "level": str(lv), "n": len(g), "success_rate": g["succ"].mean(),
                          **{f"{k}_v2": m2_[k] for k in ["auc", "ece_10", "cal_slope", "log_loss"]},
                          **{f"{k}_v3": m3_[k] for k in ["auc", "ece_10", "cal_slope", "log_loss"]},
                          **{f"delta_{k}": m3_[k] - m2_[k] for k in ["auc", "ece_10", "cal_slope", "log_loss"]},
                          "auc_skillcorner": ms_["auc"]})
    bt, vt = pd.DataFrame(brows), pd.DataFrame(vrows)
    bt.to_csv(OUTPUT_DIR / "step3v3_breakdown.csv", index=False)
    vt.to_csv(OUTPUT_DIR / "step3v3_vs_v2.csv", index=False)
    log("v3 vs v2 per slice\n" + vt[["by", "level", "n", "auc_v2", "auc_v3", "delta_auc", "ece_10_v2", "ece_10_v3",
                                     "cal_slope_v2", "cal_slope_v3"]].round(3).to_string())

    # ---- per-fold table
    frows = []
    for f in range(P.V2_N_FOLDS.value):
        te = ex[ex["fold"] == f]
        tes = te[te["sc"].notna()]
        for mdl in ["A", "B", "C"]:
            r = fits[(mdl, "cv5", f)]
            mm = metrics(te[f"{mdl}_p_cal"], te["succ"])
            ms = metrics(tes[f"{mdl}_p_cal"], tes["succ"])
            frows.append({"model": mdl, "fold": f, "n_test": len(te), "nll_in_fold_fit": r["nll"],
                          "nll_out_of_fold_raw": float(v2.log_loss(te["succ"], np.clip(te[f"{mdl}_p_raw"], CLIP, 1 - CLIP),
                                                                   labels=[0, 1])),
                          "auc_oof": mm["auc"], "ece_oof": mm["ece_10"], "slope_oof": mm["cal_slope"],
                          "auc_oof_sc_subset": ms["auc"], "ece_oof_sc_subset": ms["ece_10"],
                          "slope_oof_sc_subset": ms["cal_slope"], "converged": r["info"]["converged"],
                          "nfev": r["info"]["nfev"], **r["par"],
                          **{f"theta_{c}": v for c, v in zip(["log_mu0"] + r["cols"], r["theta"])},
                          "AT_BOUND": ";".join(at_bound(r["par"]) + theta_at_bound(r["theta"], r["cols"])),
                          "NOT_IDENTIFIED": ";".join(c["param"] for c in r["curv"] if c["flag"])})
    ft_ = pd.DataFrame(frows)
    ft_.to_csv(OUTPUT_DIR / "step3v3_folds_table.csv", index=False)
    pd.DataFrame({"match_id": list(v2.make_folds(np.sort(o["match_id"].unique()), P.V2_N_FOLDS.value,
                                                 P.V2_FOLD_SEED.value).keys())}).assign(
        fold=lambda d: d["match_id"].map(v2.make_folds(np.sort(o["match_id"].unique()), P.V2_N_FOLDS.value,
                                                       P.V2_FOLD_SEED.value))).sort_values("fold").to_csv(
        OUTPUT_DIR / "step3v3_folds.csv", index=False)

    # ---- destination check (completed passes, event reception location)
    rc = pd.read_parquet(CACHE / "step2_receptions.parquet")[KEY + ["x_rec_event", "y_rec_event"]]
    r = ex[ex["succ"] == 1].merge(rc, on=KEY)
    drows = []
    for lv, g in [("all", r)] + [(k, v) for k, v in r.groupby("tband")] + [(f"traj_obs={k}", v) for k, v in r.groupby("traj_obs")]:
        row = {"band": lv, "n": len(g)}
        for nm, (cx, cy) in {"feet": ("x", "y"), "chosen_oof": ("C_dest_tx", "C_dest_ty"),
                             "chosen_full": ("Cfull_dest_tx", "Cfull_dest_ty"),
                             "ground_oof": ("C_tx_ground", "C_ty_ground"), "lofted_oof": ("C_tx_lofted", "C_ty_lofted")}.items():
            e = np.hypot(g[cx].astype(float) - g["x_rec_event"], g[cy].astype(float) - g["y_rec_event"])
            row[f"{nm}_median_err_m"], row[f"{nm}_p90_err_m"] = e.median(), e.quantile(.9)
        row["share_chosen_feet"] = g["C_dest_feet"].astype(bool).mean()
        row["share_chosen_lofted"] = (g["C_traj"] == "lofted").mean()
        row["share_observed_lofted"] = (g["traj_obs"] == "lofted").mean()
        row["mean_pi_lofted"] = g["C_pi_lofted"].mean()
        drows.append(row)
    ag = pd.crosstab(ex["traj_obs"], ex["C_traj"])
    drows.append({"band": "chosen traj (larger mixture term) vs observed, executed: " + repr(ag.to_dict())})
    k = ex["traj_obs"].isin(["ground", "lofted"])
    drows.append({"band": f"trajectory prior OOF AUC for observed lofted: {roc_auc_score(ex.loc[k, 'lofted_obs'], ex.loc[k, 'C_pi_lofted']):.4f}"})
    dc = pd.DataFrame(drows)
    dc.to_csv(OUTPUT_DIR / "step3v3_destination_check.csv", index=False)

    # ---- per-pass diagnostic parquet and worst cases
    rc2 = pd.read_parquet(CACHE / "step2_receptions.parquet")[KEY + ["x_rec_event", "y_rec_event", "rec_frame"]]
    cols_c = [c for c in ex.columns if c.startswith("C_logmu_")]
    diag = ex[KEY + ["player_id", "fold", "succ", "traj_obs", "lofted_obs", "tband", "dist", "is_header", "one_touch",
                     "is_detected", "sc", "v2_p_cal", "A_p_cal", "B_p_cal", "C_p_cal", "C_p_raw", "C_p_maxtraj_cal",
                     "C_p_meandest_cal", "C_p_ground_raw", "C_p_lofted_raw", "C_pi_lofted", "C_traj", "C_dest_tx",
                     "C_dest_ty", "C_dest_T", "C_dest_feet", "C_tau_receiver", "C_tau_best_def", "C_time_margin",
                     "p_hgb"] + cols_c].merge(p[KEY + ["frame_start", "frame_end", "player_targeted_id"]], on=KEY).merge(
        rc2, on=KEY, how="left")
    diag["abs_err"] = (diag["succ"] - diag["C_p_cal"]).abs()
    diag.to_parquet(CACHE / "step3v3_pass_diag.parquet", index=False)
    worst = diag.sort_values("abs_err", ascending=False).head(P.V3_WORST_N.value)
    worst.to_csv(OUTPUT_DIR / "step3v3_worst_cases.csv", index=False)

    # ---- per-candidate output (same columns as v2 + v3 additions)
    out = o[["match_id", "event_id", "player_id", "is_receiver", "offside", "is_detected", "dist", "sc_xpass_completion"]].copy()
    out["p"] = oof_opts["p_cal"]
    out["p_raw_oof"] = oof_opts["p_raw"]
    out["p_full"] = full_pred["p_cal"]
    out["p_raw_full"] = full_pred["p_raw"]
    out["p_meandest_cal_full"] = full_pred["p_meandest_cal"]
    out["p_mix_cal_full"] = full_pred["p_cal"]
    out["p_maxtraj_cal_full"] = full_pred["p_maxtraj_cal"]
    out["p_ground_raw_full"] = full_pred["p_ground_raw"]
    out["p_lofted_raw_full"] = full_pred["p_lofted_raw"]
    out["pteam_raw_full"] = np.where(full_pred["traj"] == "lofted", full_pred["pteam_lofted_raw"], full_pred["pteam_ground_raw"])
    out["pi_lofted_full"] = full_pred["pi_lofted"]
    out["dest_x"], out["dest_y"] = full_pred["dest_tx"], full_pred["dest_ty"]
    out["dest_t_run"] = np.nan  # no run time in v3 (lattice destinations); kept for column compatibility
    out["dest_T"] = full_pred["dest_T"]
    out["dest_is_feet"] = full_pred["dest_feet"]
    out["traj"] = full_pred["traj"]
    out["n_dest"] = full_pred["n_dest_ground"] + full_pred["n_dest_lofted"]
    out["tau_receiver_full"], out["tau_best_def_full"] = full_pred["tau_receiver"], full_pred["tau_best_def"]
    out.to_parquet(CACHE / "step3v3_option_psuccess.parquet", index=False)

    # ---- reliability figure
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--")
    for mname in ["A_physics_ground_cal", "B_plus_lofted_mix_cal", "C_final_cal", "skillcorner_xpass"]:
        rr = rl[(rl["model"] == mname) & (rl["n"] >= 20)]
        ax.plot(rr["mean_p"], rr["obs_rate"], marker="o", ms=4, label=mname)
    ax.set_xlabel("mean predicted P(success)")
    ax.set_ylabel("observed completion rate")
    ax.set_title("v3, executed passes, out-of-fold (5 grouped folds), same passes as SkillCorner", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step3v3_reliability.png", dpi=130)
    plt.close(fig)

    # ---- constants with learned values
    reg = pd.DataFrame(P.registry())
    learned_rows = pd.DataFrame([
        {"name": "V3_REACH_LINE (fitted)", "tag": "LEARNED", "value": repr((learned["reach_a"], learned["reach_b"])),
         "why": f"q={P.V3_REACH_QUANTILE.value}, n={learned['reach_n']}"},
        {"name": "V3_PLAY_Z (fitted)", "tag": "LEARNED", "value": "see outputs/step3v3_playability.csv",
         "why": f"n={learned['play_n']} lofted first contacts"},
        {"name": "V2_BALL_FLIGHT / K_DECEL / APEX_C (refit, same code as v2)", "tag": "LEARNED",
         "value": repr(learned["ball"]), "why": "unchanged method"},
        {"name": "closing variant (selected)", "tag": "LEARNED", "value": closing, "why": P.V3_CLOSING_RULE.value}])
    pd.concat([reg, learned_rows], ignore_index=True).to_csv(OUTPUT_DIR / "step3v3_constants.csv", index=False)
    final_md(ex, fits, mt, vt, ft_, ci, dc, pt, curv, closing)


def final_md(ex, fits, mt, vt, ft_, ci, dc, pt, curv, closing):
    """Final diagnostics section: before / after / fixed? / why for points 1-5, numbers from the output files."""
    g = mt[mt["subset"] == "same_passes_as_skillcorner"].set_index("model")
    m2 = pd.read_csv(OUTPUT_DIR / "step3v2_metrics.csv")
    m2 = m2[m2["subset"] == "same_passes_as_skillcorner"].set_index("model")
    sc = g.loc["skillcorner_xpass"]
    c = g.loc["C_final_cal"]
    crit = {"ECE <= 0.03": c["ece_10"] <= 0.03, "slope in [0.8, 1.2]": 0.8 <= c["cal_slope"] <= 1.2,
            "AUC >= SC - 0.05": c["auc"] >= sc["auc"] - 0.05,
            "not bad (AUC >= SC - 0.10 and >= 0.70)": (c["auc"] >= sc["auc"] - 0.10) and c["auc"] >= 0.70}
    abl = pd.DataFrame({"model": g.index, "auc": g["auc"], "ece_10": g["ece_10"], "cal_slope": g["cal_slope"],
                        "log_loss": g["log_loss"]}).reset_index(drop=True)
    abl2 = pd.DataFrame({"model": "v2 " + m2.index, "auc": m2["auc"], "ece_10": m2["ece_10"], "cal_slope": m2["cal_slope"],
                         "log_loss": m2["log_loss"]}).reset_index(drop=True)
    fullC = pt[(pt["model"] == "C") & (pt["label"] == "full")].iloc[0]
    lof = vt[(vt["by"] == "traj_obs") & (vt["level"] == "lofted")]
    worse = vt[(vt["delta_auc"] < -0.005) | (vt["delta_ece_10"] > 0.01)]
    txt = ["## Final section: before / after (written by `--stage fit`)",
           "Ablation, OOF, the 14,729 passes with SkillCorner (`step3v3_metrics.csv`; v2 rows from "
           "`step3v2_metrics.csv`):\n\n" + tbl(pd.concat([abl, abl2]).set_index("model"), 4),
           "Criteria for C_final_cal: " + ", ".join(f"{k}: {'MET' if v else 'NOT MET'}" for k, v in crit.items()),
           f"Selected closing variant: **{closing}** (`step3v3_closing_variants.csv`).",
           "Full-data C fit (`step3v3_params.csv`): " + ", ".join(f"{k} {fullC[k]:.4g}" for k in PHYS_NAMES)
           + f"; AT_BOUND: '{fullC['AT_BOUND']}'; NOT_IDENTIFIED: '{fullC['NOT_IDENTIFIED']}'; converged "
           f"{fullC['converged']} after {fullC['nfev']} evaluations.",
           "Per fold (`step3v3_folds_table.csv`):\n\n" + tbl(ft_[["model", "fold", "nll_in_fold_fit", "nll_out_of_fold_raw",
                                                                  "auc_oof_sc_subset", "ece_oof_sc_subset",
                                                                  "slope_oof_sc_subset", "converged", "AT_BOUND",
                                                                  "NOT_IDENTIFIED"] + PHYS_NAMES].set_index(["model", "fold"]), 4),
           "Parameter CIs, all parameters jointly (`step3v3_param_ci.csv`; physics back-transformed):\n\n"
           + tbl(ci[["param", "estimate", "model_lo95", "model_hi95", "sandwich_lo95", "sandwich_hi95"]
                    + [x for x in ["boot_lo95", "boot_hi95", "ratio_boot_sd_to_sandwich_se"] if x in ci]].set_index("param"), 4),
           "v3 vs v2 by slice (`step3v3_vs_v2.csv`):\n\n" + tbl(vt[["by", "level", "n", "auc_v2", "auc_v3", "delta_auc",
                                                                    "ece_10_v2", "ece_10_v3", "cal_slope_v2",
                                                                    "cal_slope_v3", "auc_skillcorner"]].set_index(["by", "level"])),
           "Slices that got worse (delta AUC < -0.005 or delta ECE > +0.01):\n\n"
           + (tbl(worse[["by", "level", "n", "delta_auc", "delta_ece_10", "delta_cal_slope"]].set_index(["by", "level"]))
              if len(worse) else "none"),
           "Destination check (`step3v3_destination_check.csv`):\n\n" + tbl(dc.set_index("band"), 3),
           "Observed lofted slice, v2 -> v3: " + (", ".join(f"{k} {lof.iloc[0][k + '_v2']:.3f} -> {lof.iloc[0][k + '_v3']:.3f}"
                                                         for k in ["auc", "ece_10", "cal_slope"]) if len(lof) else "-"),
           "Point-by-point verdicts are in the agent report (they need judgement on the tables above)."]
    md("\n\n".join(txt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="fit", choices=["diag", "fit"])
    ap.add_argument("--timing", type=int, default=0)
    ap.add_argument("--step2-before", default="")
    ap.add_argument("--debug-matches", type=int, default=0)
    ap.add_argument("--maxiter-full", type=int, default=P.V3_MAXITER_FULL.value)
    ap.add_argument("--maxiter-fold", type=int, default=P.V3_MAXITER_FOLD.value)
    ap.add_argument("--boot", type=int, default=P.V3_BOOT_B.value)
    ap.add_argument("--boot-maxiter", type=int, default=P.V3_BOOT_MAXITER.value)
    ap.add_argument("--mu-boot", type=int, default=P.V3_MU_BOOT_B.value)
    ap.add_argument("--boot-stop", action="store_true", help="report with the bootstrap replicates already saved")
    args = ap.parse_args()
    MU_BOOT_B = args.mu_boot
    if args.timing:
        timing(args.timing)
    elif args.stage == "diag":
        diag_stage(args)
    else:
        main(args)
