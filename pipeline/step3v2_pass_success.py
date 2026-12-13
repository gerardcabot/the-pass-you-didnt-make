"""Step 3 v2: one unified physical model of P(success) per pass option (rebuild decided by the user on 11-10-2026).

Every constant comes from src/analytics_cup/params.py (tag LEARNED / REGLA / GEOMETRY / TABLE_ONLY / NUMERIC).
Coordinates from step 1 (passing team attacks +x). Base sample as v1: no set_play phase, no restart takers, no
offside, passer present.

Model
  destinations  for each teammate option, points on his run D(t) = x_r + v_r t, t from 0 (to feet) in steps of
                V2_RUN_STEP_M metres of run, kept while t <= the slowest feasible ball flight to D(t) (the ball cannot
                wait for the receiver) and D(t) is on the pitch (GEOMETRY, per-match length and width).
  trajectories  ground and lofted, both learned from the tracked ball of executed passes (the height is used ONLY
                here and for validation, never as an input to score an option):
                  class   2-component Gaussian mixture on log10(max ball z during the flight)
                  T(d)    t0 + d / v per class, median regression of the reception lag on distance (no lag cutoff)
                  ground  path s(t)/d = (1-e^-kt)/(1-e^-kT), k least squares on tracked ball paths
                  lofted  constant horizontal speed; height z(t) = 4 c t (T - t) (apex c T^2 fitted on tracked
                          apexes); it can only be played (intercepted or controlled) while z(t) < h_reach, i.e.
                          near the release and near the landing point (h_reach fitted by maximum likelihood)
  players       Spearman time to intercept tau = t_react + |r - (p + v t_react)| / v_max, availability
                a(t) = sigmoid(pi / (sqrt(3) sigma) (t - tau)). Receiver: also the run branch
                tau_run(r) = t + pen(t) + |r - D(t)| / v_max with pen(t) = sqrt(pi/2) sigma_run t / v_max, the
                expected extra distance of a 2-D positional error of sd sigma_run * t (uncertainty of the run
                extrapolation grows with run time; sigma_run learned), so long extrapolations are penalised by
                the data, not by a cap.
  control       competing hazards integrated to infinity (numerically while anything changes, then
                analytically with frozen hazards): every player j claims the ball at rate lambda_j a_j(t) w(t)
                (lambda = lambda_att for attackers, kappa_def lambda_att for defenders; w = 1 for ground, the
                reachable part of the lofted path); the receiver also MIScontrols at rate mu a_r(t) w(t) with
                mu = mu0 exp(X beta). Uncontested success is lambda_r / (lambda_r + mu), so the log-linear
                factors in X modulate the receiver's control success: lofted trajectory, header, first-time
                pass, pressure on the passer (log distance and closing speed of the nearest opponent), passer
                speed, receiver velocity towards the incoming ball and across it (per destination).
                P(dest, traj) = P(receiver first); P(option) = max over destinations and trajectories.
  fit           maximum likelihood on executed passes (receiver = player_targeted_id, success vs not): the
                physics block by Nelder-Mead, the mu block profiled exactly inside (L-BFGS-B, analytic gradient)
                using P(mu) = sum_k g_k exp(-mu A_k) + tail. Platt scaling fitted in-fold.
  censoring     fitting on executed passes (physics and, more so, the football factors) reintroduces part of
                the censoring that the physics-first choice avoids. Declare it.
Ablation: A physics only (ground, mu0) -> B + lofted (h_reach, lofted factor) -> C + football factors (final).
Validation: grouped CV, V2_N_FOLDS folds of matches (seed V2_FOLD_SEED); 20-fold LOMO for the final model.

Run:  <python> -u pipeline/step3v2_pass_success.py [--timing N_MATCHES] [--skip-lomo] [--boot B]
Writes (all prefixed step3v2_; v1 files untouched)
  outputs/cache/step3v2_ball_flight.parquet, step3v2_ball_frames.parquet   tracked ball per executed pass
  outputs/cache/step3v2_option_psuccess.parquet   every candidate: P (OOF and full-data), destination, t, traj
  outputs/step3v2_ball_fit.csv, step3v2_traj_class.csv, step3v2_params.csv, step3v2_factors.csv,
  step3v2_metrics.csv, step3v2_breakdown.csv, step3v2_reliability.csv/.png, step3v2_destination_check.csv,
  step3v2_folds.csv, step3v2_constants.csv, step3v2_numeric_checks.csv; log in outputs/step3v2_run.log
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize, minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.mixture import GaussianMixture

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", module="statsmodels")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup.loaders import load_ball, load_events, load_match  # noqa: E402

CACHE = OUTPUT_DIR / "cache"
LOG = OUTPUT_DIR / "step3v2_run.log"
FROZEN: dict | None = None
KEY = ["match_id", "event_id"]
FPS = P.TRACKING_FPS.value
DT = P.V2_DT.value
EPS = 1e-6
CLIP = P.V2_PROB_CLIP.value
N_WORKERS = int(os.environ.get("STEP3V2_WORKERS", P.V2_N_WORKERS.value))
BOUNDS = P.V2_PHYS_BOUNDS.value
START = P.V2_PHYS_START.value
PHYS = {"A": ["t_react", "v_max", "sigma", "lambda_att", "kappa_def", "sigma_run"],
        "B": ["t_react", "v_max", "sigma", "lambda_att", "kappa_def", "sigma_run", "h_reach"],
        "C": ["t_react", "v_max", "sigma", "lambda_att", "kappa_def", "sigma_run", "h_reach"]}
PASS_FACTORS = ["is_header", "one_touch", "press_log_dist", "press_closing", "passer_speed"]
REC_FACTORS = ["rec_v_toward", "rec_v_perp"]
FACTORS = {"A": [], "B": ["lofted"], "C": ["lofted"] + PASS_FACTORS + REC_FACTORS}
SHIFT = {"t_react": 0.01, "sigma_run": 0.01}  # log(x + shift) so that a lower bound of 0 is reachable


def peak_mem_mb():
    """Peak working set of this process (Windows), MB; NaN elsewhere."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2 ** 20
    except Exception:  # noqa: BLE001
        return float("nan")


def log(*a):
    msg = time.strftime("%H:%M:%S ") + f"[pid {os.getpid()} peak {peak_mem_mb():.0f}MB] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


# ============================================================================================ data
def base_passes(only_matches=None) -> pd.DataFrame:
    p = pd.read_parquet(CACHE / "step1_passes.parquet")
    keep = ~p["set_play_phase"] & ~p["restart_taker_like"] & ~p["offside"] & p["passer_present"]
    p = p[keep].reset_index(drop=True)
    if only_matches is not None:
        p = p[p["match_id"].isin(only_matches)].reset_index(drop=True)
    p["bx"] = p["ball_x"].fillna(p["passer_x"])
    p["by"] = p["ball_y"].fillna(p["passer_y"])
    p["pidx"] = np.arange(len(p))
    geo = {m: load_match(int(m)) for m in p["match_id"].unique()}
    p["pitch_L"] = p["match_id"].map({m: g["pitch_length"] for m, g in geo.items()}).astype(float)
    p["pitch_W"] = p["match_id"].map({m: g["pitch_width"] for m, g in geo.items()}).astype(float)
    return p


def player_arrays(p: pd.DataFrame):
    """(n_pass, 22) arrays: x, y, vx, vy (float32), attacker, passer, valid, player_id; plus pass-level pressure."""
    pl = pd.read_parquet(CACHE / "step1_players.parquet").merge(p[KEY + ["pidx"]], on=KEY)
    pl = pl.sort_values(["pidx", "is_attacker", "player_id"], ascending=[True, False, True])
    pl["slot"] = pl.groupby("pidx").cumcount()
    n, m = len(p), int(pl["slot"].max()) + 1
    out = {}
    for c in ["x", "y", "vx", "vy"]:
        a = np.zeros((n, m), np.float32)
        a[pl["pidx"], pl["slot"]] = pl[c].fillna(0.0).to_numpy(np.float32)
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


def pass_features(p: pd.DataFrame, PA) -> pd.DataFrame:
    """Pressure on the passer at the decision frame (nearest opponent: distance, closing speed) and passer speed."""
    ps = np.argmax(PA["is_passer"], axis=1)
    r = np.arange(len(p))
    px, py, pvx, pvy = (PA[c][r, ps] for c in ["x", "y", "vx", "vy"])
    opp = PA["valid"] & ~PA["is_attacker"]
    dx, dy = PA["x"] - px[:, None], PA["y"] - py[:, None]
    d = np.where(opp, np.hypot(dx, dy), np.inf)
    j = np.argmin(d, axis=1)
    dn = d[r, j]
    ux, uy = dx[r, j] / np.maximum(dn, EPS), dy[r, j] / np.maximum(dn, EPS)
    # closing speed = - d|p_opp - p_passer| / dt (positive = the opponent is closing in)
    clos = -((PA["vx"][r, j] - pvx) * ux + (PA["vy"][r, j] - pvy) * uy)
    return pd.DataFrame({"press_dist": dn, "press_log_dist": np.log(np.maximum(dn, 0.1)), "press_closing": clos,
                         "passer_speed": np.hypot(pvx, pvy), "passer_x": px, "passer_y": py})


# ============================================================================================ tracked ball
def ball_stage(p: pd.DataFrame):
    """Per base pass: tracked ball from frame_end to the next player_possession start on the pitch (any player)."""
    f_sum, f_frames = CACHE / "step3v2_ball_flight.parquet", CACHE / "step3v2_ball_frames.parquet"
    if f_sum.exists() and f_frames.exists():
        s = pd.read_parquet(f_sum)
        if set(map(tuple, p[KEY].to_numpy())) <= set(map(tuple, s[KEY].to_numpy())):
            return s, pd.read_parquet(f_frames)
    rows, frames = [], []
    for mid in np.sort(p["match_id"].unique()):
        b = load_ball(int(mid))
        ev = load_events(int(mid))
        starts = np.sort(ev.loc[ev["event_type"] == "player_possession", "frame_start"].to_numpy(int))
        bx, by, bz, bd = (b[c].to_numpy() for c in ["x", "y", "z", "detected"])
        q = p[p["match_id"] == mid]
        for r in q.itertuples(index=False):
            fe = int(r.frame_end)
            j = np.searchsorted(starts, fe, side="right")
            nxt = int(starts[j]) if j < len(starts) else len(b) - 1
            sl = slice(fe, nxt + 1)
            z = bz[sl]
            rows.append({"match_id": mid, "event_id": r.event_id, "next_pp_lag_frames": nxt - fe,
                         "max_z": float(np.nanmax(z)) if np.isfinite(z).any() else np.nan,
                         "frac_ball_detected": float(bd[sl].mean()), "z_at_next_pp": float(bz[nxt])})
            s = r.attack_sign
            frames.append(pd.DataFrame({"match_id": mid, "event_id": r.event_id,
                                        "k": np.arange(nxt - fe + 1, dtype=np.int32),
                                        "x": (s * bx[sl]).astype(np.float32), "y": (s * by[sl]).astype(np.float32),
                                        "z": z.astype(np.float32), "detected": bd[sl]}))
        log(f"ball {mid}: {len(q)} passes")
    s, fr = pd.DataFrame(rows), pd.concat(frames, ignore_index=True)
    s.to_parquet(f_sum, index=False)
    fr.to_parquet(f_frames, index=False)
    return s, fr


def classify_trajectories(bf: pd.DataFrame):
    """2-component Gaussian mixture on log10(max z); lofted = component with the higher mean."""
    ok = bf["max_z"].notna()
    lz = np.log10(np.clip(bf.loc[ok, "max_z"].to_numpy(), 0.01, None))[:, None]
    gm = GaussianMixture(2, random_state=0).fit(lz)
    hi = int(np.argmax(gm.means_[:, 0]))
    grid = np.linspace(-2, 1.5, 3501)[:, None]
    post = gm.predict_proba(grid)[:, hi]
    lo_mean = gm.means_[:, 0].min()
    cut = float(10 ** grid[np.argmax((post > 0.5) & (grid[:, 0] > lo_mean)), 0])
    bf = label_trajectories(bf, cut)
    info = {"cut_m": cut, "means_m": sorted(10 ** gm.means_[:, 0]), "sds_log10": list(np.sqrt(gm.covariances_.ravel())),
            "weights": list(gm.weights_), "n": int(ok.sum())}
    return bf, info


def label_trajectories(bf: pd.DataFrame, cut: float) -> pd.DataFrame:
    """traj_obs: lofted when the tracked max z exceeds the cut (m), ground otherwise, unknown without a tracked z."""
    bf = bf.copy()
    ok = bf["max_z"].notna()
    bf["traj_obs"] = np.where(ok, np.where(bf["max_z"] > cut, "lofted", "ground"), "unknown")
    return bf


def fit_ball(p, bf, fr, rc):
    """Flight-time lines per class, ground deceleration shape, lofted apex coefficient."""
    d = p[KEY + ["bx", "by", "pass_outcome", "high_pass"]].merge(bf, on=KEY).merge(
        rc[KEY + ["x_rec_event", "y_rec_event", "rec_lag_frames"]], on=KEY, how="left")
    d["d_rec"] = np.hypot(d["x_rec_event"] - d["bx"], d["y_rec_event"] - d["by"])
    d["t_lag"] = d["rec_lag_frames"] / FPS
    # the receiver's next possession is the next possession on the pitch: clean flight window (no constant)
    d["clean"] = d["rec_lag_frames"].eq(d["next_pp_lag_frames"])
    out, rows = {}, []
    for tr in ["ground", "lofted"]:
        g = d[(d["traj_obs"] == tr) & d["t_lag"].notna() & d["d_rec"].notna()]
        gc = g[g["clean"]]
        for subset, h in [("all_receptions", g), ("clean_receptions", gc)]:
            qr = sm.QuantReg(h["t_lag"], sm.add_constant(h["d_rec"])).fit(q=0.5)
            t0, v = float(qr.params["const"]), float(1 / qr.params["d_rec"])
            if subset == "clean_receptions":  # used: the receiver's possession is the next one on the pitch
                out[tr] = (t0, v)
            rows.append({"what": f"flight_time_{tr}_{subset}", "n": len(h), "t0_s": t0, "v_ms": v,
                         "share_lag_gt_5s": float((h["t_lag"] > 5).mean()),
                         "median_abs_res_clean_s": float((gc["t_lag"] - (t0 + gc["d_rec"] / v)).abs().median())})
            for lo, hi in zip(P.V2_TABLE_BANDS.value[:-1], P.V2_TABLE_BANDS.value[1:]):
                b = gc[(gc["d_rec"] >= lo) & (gc["d_rec"] < hi)]
                if len(b):
                    rows.append({"what": f"flight_time_{tr}_{subset}_band_{lo}-{hi}", "n": len(b),
                                 "median_res_clean_s": float((b["t_lag"] - (t0 + b["d_rec"] / v)).median())})
    # ground deceleration shape from the tracked ball path (clean completed ground passes)
    g = d[(d["traj_obs"] == "ground") & d["clean"] & (d["pass_outcome"] == "successful") & (d["d_rec"] > 1)]
    f = fr.merge(g[KEY + ["bx", "by", "x_rec_event", "y_rec_event", "d_rec", "rec_lag_frames"]], on=KEY)
    f = f[(f["k"] > 0) & (f["k"] <= f["rec_lag_frames"]) & f["x"].notna()]
    ux, uy = (f["x_rec_event"] - f["bx"]) / f["d_rec"], (f["y_rec_event"] - f["by"]) / f["d_rec"]
    s = (((f["x"] - f["bx"]) * ux + (f["y"] - f["by"]) * uy) / f["d_rec"]).to_numpy()
    t, T = (f["k"] / FPS).to_numpy(), (f["rec_lag_frames"] / FPS).to_numpy()

    def sse(k):
        fr_ = t / T if k < 1e-6 else (1 - np.exp(-k * t)) / (1 - np.exp(-k * T))
        return float(np.mean((s - fr_) ** 2))
    kr = minimize_scalar(sse, bounds=(0.0, 20.0), method="bounded")
    out["k_decel"] = float(kr.x)
    rows.append({"what": "ground_k_decel", "n": int(g.shape[0]), "n_frames": len(f), "k": float(kr.x),
                 "rmse_frac": np.sqrt(kr.fun), "rmse_frac_k0": np.sqrt(sse(0.0)), "bound_hi": 20.0})
    # lofted apex vs flight time (clean completed lofted passes)
    g = d[(d["traj_obs"] == "lofted") & d["clean"] & (d["pass_outcome"] == "successful")]
    # robust ratio estimator (L1 regression through the origin is dominated by leverage of very long lags)
    out["apex_c"] = float(np.median(g["max_z"] / g["t_lag"] ** 2))
    rows.append({"what": "lofted_apex_c", "n": len(g), "c": out["apex_c"], "gravity_c": 9.81 / 8,
                 "median_abs_res_m": float((g["max_z"] - out["apex_c"] * g["t_lag"] ** 2).abs().median())})
    if continuation_needed(P.V4_BALL_AFTER_T.value, P.V4_FLIGHT_K.value):
        bounce, brow = fit_bounce(d[d["traj_obs"] == "lofted"], fr, out["k_decel"])
        out.update(bounce)
        rows.append(brow)
    # contact height at the reception (validation of h_reach): z at the receiver's next possession start
    for tr in ["ground", "lofted"]:
        g = d[(d["traj_obs"] == tr) & d["clean"] & (d["pass_outcome"] == "successful")]["z_at_next_pp"].dropna()
        rows.append({"what": f"contact_z_{tr}", "n": len(g), "median": g.median(), "p90": g.quantile(.9),
                     "p95": g.quantile(.95), "p99": g.quantile(.99)})
    return out, pd.DataFrame(rows), d


def landing_frame(z: np.ndarray) -> int:
    """first local minimum of the tracked height after the apex (-1 if the ball never turns up again)."""
    ia = int(np.argmax(z))
    up = np.flatnonzero(np.diff(z[ia:]) > 0)
    return ia + int(up[0]) if len(up) else -1


def bounce_samples(d: pd.DataFrame, fr: pd.DataFrame, k_decel: float,
                   window: tuple[int, int] = P.V2_BOUNCE_WINDOW_FRAMES.value) -> pd.DataFrame:
    """Per lofted pass whose ball lands before the next possession: horizontal speed after / before the landing frame
    (after-speed carried back to the landing with the ground deceleration e^(k tau)) and the vertical restitution
    sqrt((first bounce apex - landing z) / (flight apex - landing z))."""
    lo, hi = window
    tau_mid = (lo + hi) / 2 / FPS
    span = (hi - lo) / FPS
    keys = set(map(tuple, d[KEY].to_numpy()))
    rows = []
    for key, g in fr[fr[KEY].apply(tuple, axis=1).isin(keys)].sort_values(KEY + ["k"]).groupby(KEY, sort=False):
        z, x, y, det = (g[c].to_numpy() for c in ["z", "x", "y", "detected"])
        if not np.isfinite(z).all():
            continue
        il = landing_frame(z)
        if il < hi or il + hi >= len(z) or not det[il - hi:il + hi + 1].all():
            continue
        v_before = np.hypot(x[il - lo] - x[il - hi], y[il - lo] - y[il - hi]) / span
        v_after = np.hypot(x[il + hi] - x[il + lo], y[il + hi] - y[il + lo]) / span * np.exp(k_decel * tau_mid)
        nxt = il + 1 + np.flatnonzero(np.diff(z[il + 1:]) < 0)
        ib = int(nxt[0]) if len(nxt) else len(z) - 1
        rise = z[np.argmax(z)] - z[il]
        rows.append({"match_id": key[0], "event_id": key[1], "e_h": v_after / max(v_before, EPS),
                     "e_z": float(np.sqrt(max(z[ib] - z[il], 0.0) / rise)) if rise > EPS else np.nan})
    return pd.DataFrame(rows, columns=["match_id", "event_id", "e_h", "e_z"])


def continuation_needed(after_t: str, flight_k: str) -> bool:
    """the free-ball rolling law and the landing coefficients are used only by the 'continue' ball after T or the
    'free' in-flight law (v4.BallPath); the v1.0 'rest' / 'pass' physics never reads them."""
    return after_t == "continue" or flight_k == "free"


def fit_bounce(d: pd.DataFrame, fr: pd.DataFrame, k_decel: float) -> tuple[dict, dict]:
    """LEARNED landing coefficients of a lofted ball (median over passes, match-bootstrap 95% interval reported). A
    coefficient that cannot be learned (no landing observed, or a non-physical median: e_h not > 0, e_z >= 1) falls back
    to the no-impact limit V2_BOUNCE_FALLBACK and the fallback is logged and flagged in the row."""
    s = bounce_samples(d, fr, k_decel).dropna()
    fb = P.V2_BOUNCE_FALLBACK.value
    eh, ez = (float(s[c].median()) if len(s) else np.nan for c in ("e_h", "e_z"))
    out = {"bounce_h": eh if np.isfinite(eh) and eh > 0 else fb["bounce_h"],
           "bounce_z": ez if np.isfinite(ez) and 0 <= ez < 1 else fb["bounce_z"]}
    fallback = [k for k, v in (("bounce_h", eh), ("bounce_z", ez)) if out[k] != v]
    if fallback:
        log(f"fit_bounce: {fallback} not learnable (n {len(s)}, medians e_h {eh}, e_z {ez}): no-impact limit {fb}")
    row = {"what": "lofted_bounce", "n": len(s), "bounce_h": out["bounce_h"], "bounce_z": out["bounce_z"],
           "fallback": bool(fallback)}
    if len(s):
        rng = np.random.default_rng(P.V2_BOOT_SEED.value)
        mids = s["match_id"].unique()
        by = {m: g for m, g in s.groupby("match_id")}
        boot = np.array([[pd.concat([by[m] for m in rng.choice(mids, len(mids))])[c].median() for c in ["e_h", "e_z"]]
                         for _ in range(P.V2_BOOT_B.value)])
        row.update(n_matches=len(mids), bounce_h_ci=tuple(np.quantile(boot[:, 0], [0.025, 0.975])),
                   bounce_z_ci=tuple(np.quantile(boot[:, 1], [0.025, 0.975])))
    return out, row


def free_ball_track() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Whole-match tracked ball with the distance to the nearest player (any team), and the ball-player distance at
    every player_possession start (the touch reach)."""
    f_track, f_touch = CACHE / "step3v2_ball_track.parquet", CACHE / "step3v2_touch_dist.parquet"
    if f_track.exists() and f_touch.exists():
        return pd.read_parquet(f_track), pd.read_parquet(f_touch)
    from analytics_cup.loaders import match_ids
    from analytics_cup.tracking import tracking_arrays
    rows, touch = [], []
    for mid in match_ids():
        ta = tracking_arrays(int(mid))
        b = ta.ball
        dist = np.hypot(ta.xy[..., 0] - b[:, None, 0], ta.xy[..., 1] - b[:, None, 1])
        dmin = np.min(np.where(np.isfinite(dist), dist, np.inf), 1)
        ev = load_events(int(mid))
        pp = ev[ev["event_type"] == "player_possession"][["frame_start", "player_id"]].dropna()
        for fs, pid in pp.itertuples(index=False):
            hit = np.flatnonzero(ta.player_ids == pid)
            if len(hit) and 0 <= int(fs) < len(b):
                touch.append({"match_id": mid, "d": float(dist[int(fs), hit[0]]),
                              "detected": bool(ta.ball_detected[int(fs)])})
        ok = np.isfinite(ta.period) & np.isfinite(b).all(1)
        rows.append(pd.DataFrame({"match_id": mid, "frame": np.flatnonzero(ok), "period": ta.period[ok],
                                  "x": b[ok, 0], "y": b[ok, 1], "z": b[ok, 2], "detected": ta.ball_detected[ok],
                                  "dmin": dmin[ok]}))
        log(f"free ball {mid}")
    bt, td = pd.concat(rows, ignore_index=True), pd.DataFrame(touch)
    bt.to_parquet(f_track, index=False)
    td.to_parquet(f_touch, index=False)
    return bt, td


def free_roll_segments(bt: pd.DataFrame, td: pd.DataFrame, z_max: float,
                       touch_q: float = P.V2_ROLL_TOUCH_Q.value, trim: int = P.V2_ROLL_TRIM_FRAMES.value,
                       detected_only: bool = P.V2_ROLL_DETECTED_ONLY.value) -> tuple[pd.DataFrame, float]:
    """Runs of consecutive frames with the ball on the ground (z <= the learned trajectory cut) and no player within
    the touch reach (quantile touch_q of the ball-player distance at possession starts), trimmed by `trim` frames at
    both ends (non-causal smoothing, near-touch); displacement s along the run's chord, t from the first kept frame."""
    tdd = td[td["detected"] & np.isfinite(td["d"])]
    r_free = float(np.quantile(tdd["d"], touch_q))
    bt = bt.sort_values(["match_id", "frame"]).reset_index(drop=True)
    ok = (bt["dmin"] > r_free) & (bt["z"] <= z_max)
    if detected_only:
        ok &= bt["detected"]
    brk = (~ok) | (bt["frame"].diff() != 1) | (bt["match_id"] != bt["match_id"].shift()) | \
        (bt["period"] != bt["period"].shift())
    bt["seg"] = np.where(ok, brk.cumsum(), -1)
    s = bt[bt["seg"] >= 0].copy()
    g = s.groupby("seg")
    n, i = g["frame"].transform("size"), g.cumcount()
    s = s[(n >= 2 * trim + P.V2_ROLL_MIN_FRAMES.value) & (i >= trim) & (i < n - trim)].copy()
    s["t"] = s.groupby("seg").cumcount() / FPS
    first, last = (s.groupby("seg")[["x", "y"]].transform(f) for f in ("first", "last"))
    chord = np.hypot(last["x"] - first["x"], last["y"] - first["y"])
    ux = (last["x"] - first["x"]) / chord.where(chord > 0, 1)
    uy = (last["y"] - first["y"]) / chord.where(chord > 0, 1)
    s["s"] = (s["x"] - first["x"]) * ux + (s["y"] - first["y"]) * uy
    s = s[chord > EPS]
    return s[["match_id", "seg", "t", "s"]].reset_index(drop=True), r_free


def roll_disp(form: str, th: np.ndarray, b: np.ndarray | float, t: np.ndarray) -> np.ndarray:
    """displacement after t of a free ball with speed b under the rolling law `form`: E dv/dt = -k v (linear drag),
    C = -mu (Coulomb rolling resistance), EC = -k v - mu, Q = -c v^2 (quadratic aerodynamic drag), QC = -c v^2 - mu."""
    if form == "E":
        return b * (1 - np.exp(-th[0] * t)) / th[0]
    if form == "C":
        tt = np.minimum(t, b / th[0])
        return b * tt - th[0] * tt ** 2 / 2
    if form == "EC":
        k, mu = th
        tt = np.minimum(t, np.log1p(k * b / max(mu, EPS)) / k)
        return (b + mu / k) * (1 - np.exp(-k * tt)) / k - mu * tt / k
    if form == "Q":
        return np.log1p(th[0] * b * t) / th[0]
    c, mu = th
    amp, w = np.sqrt(mu / c), np.sqrt(c * mu)
    ph = np.arctan(b / amp)
    tt = np.minimum(t, ph / w)
    return np.log(np.cos(ph - w * tt) / np.cos(ph)) / c


ROLL_START = {"E": [0.3], "C": [1.0], "EC": [0.2, 0.5], "Q": [0.02], "QC": [0.02, 0.5]}


def roll_segment_fit(form: str, th: np.ndarray, t: np.ndarray, s: np.ndarray, sid: np.ndarray,
                     ns: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """per-segment offset a and start speed b minimising the squared position error (E: closed-form least squares;
    other forms: speed grid V2_ROLL_V0_GRID)."""
    cnt = np.maximum(np.bincount(sid, minlength=ns), 1)
    if form == "E":
        gt = roll_disp("E", th, 1.0, t)
        mg, ms = np.bincount(sid, gt, minlength=ns) / cnt, np.bincount(sid, s, minlength=ns) / cnt
        vg = np.bincount(sid, (gt - mg[sid]) ** 2, minlength=ns)
        b = np.bincount(sid, (gt - mg[sid]) * (s - ms[sid]), minlength=ns) / np.maximum(vg, EPS)
        a = ms - b * mg
        return np.bincount(sid, (s - a[sid] - b[sid] * gt) ** 2, minlength=ns), b, a
    step, vmax = P.V2_ROLL_V0_GRID.value
    best, bb, aa = np.full(ns, np.inf), np.zeros(ns), np.zeros(ns)
    for b in np.arange(step, vmax + step / 2, step):
        f = roll_disp(form, th, b, t)
        a = np.bincount(sid, s - f, minlength=ns) / cnt
        e = np.bincount(sid, (s - f - a[sid]) ** 2, minlength=ns)
        w = e < best
        best[w], bb[w], aa[w] = e[w], b, a[w]
    return best, bb, aa


def fit_roll_form(form: str, seg: pd.DataFrame) -> tuple[np.ndarray, float]:
    t, s = seg["t"].to_numpy(), seg["s"].to_numpy()
    _, sid = np.unique(seg["seg"].to_numpy(), return_inverse=True)
    ns = int(sid.max()) + 1

    def obj(lth: np.ndarray) -> float:
        return float(roll_segment_fit(form, np.exp(lth), t, s, sid, ns)[0].sum() / len(t))
    r = minimize(obj, np.log(ROLL_START[form]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8})
    return np.exp(r.x), float(r.fun)


def roll_holdout_error(form: str, th: np.ndarray, seg: pd.DataFrame) -> pd.DataFrame:
    """fit (a, b) on the first half of each held-out run and predict the second half (the continuation task)."""
    t, s = seg["t"].to_numpy(), seg["s"].to_numpy()
    u, sid = np.unique(seg["seg"].to_numpy(), return_inverse=True)
    pos = seg.groupby("seg").cumcount().to_numpy()
    half = pos < np.bincount(sid)[sid] // 2
    _, b, a = roll_segment_fit(form, th, t[half], s[half], sid[half], len(u))
    err = (s - a[sid] - roll_disp(form, th, b[sid], t)) ** 2
    mid = seg.groupby("seg")["match_id"].first().loc[u].to_numpy()
    return pd.DataFrame({"match_id": mid, "se": np.bincount(sid[~half], err[~half], minlength=len(u)),
                         "nf": np.bincount(sid[~half], minlength=len(u))})


def fit_roll(z_max: float) -> tuple[dict, list[dict]]:
    """LEARNED free-ball rolling law from ball KINEMATICS (no pass outcome): forms compared by out-of-match error of
    the second half of each run predicted from its first half (match folds); E is kept unless another form's error
    difference has a match-bootstrap 95% interval below 0 (the continuation implements E). k: median and interval."""
    bt, td = free_ball_track()
    seg, r_free = free_roll_segments(bt, td, z_max)
    mids = np.sort(seg["match_id"].unique())
    fold = make_folds(mids, P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    err = {}
    for form in ROLL_START:
        parts = []
        for f in sorted(set(fold.values())):
            te = seg["match_id"].map(fold).eq(f).to_numpy()
            th, _ = fit_roll_form(form, seg[~te])
            parts.append(roll_holdout_error(form, th, seg[te]))
        err[form] = pd.concat(parts).groupby("match_id")[["se", "nf"]].sum().loc[mids]
    rng = np.random.default_rng(P.V2_BOOT_SEED.value)
    boots = [rng.choice(len(mids), len(mids)) for _ in range(P.V2_BOOT_B.value)]

    def rmse(e: pd.DataFrame, ix: np.ndarray) -> float:
        return float(np.sqrt(e["se"].to_numpy()[ix].sum() / e["nf"].to_numpy()[ix].sum()))
    rows, oom = [], {}
    for form in ROLL_START:
        th, _ = fit_roll_form(form, seg)
        d = [rmse(err[form], ix) - rmse(err["E"], ix) for ix in boots]
        lo, hi = np.quantile(d, [0.025, 0.975])
        oom[form] = (rmse(err[form], np.arange(len(mids))), hi)
        rows.append({"what": f"roll_form_{form}", "form": form, "theta": str(np.round(th, 6).tolist()),
                     "n_runs": int(seg["seg"].nunique()), "n_frames": len(seg), "r_free_m": r_free,
                     "oom_rmse_m": oom[form][0], "d_vs_E_lo": lo, "d_vs_E_hi": hi})
    winner = select_roll_form(oom)
    th, _ = fit_roll_form(winner, seg)
    by = {m: g for m, g in seg.groupby("match_id")}
    tb = []
    for ix in boots[:P.V2_ROLL_BOOT_B.value]:
        sb = pd.concat([by[mids[j]].assign(seg=by[mids[j]]["seg"] + 10 ** 7 * r) for r, j in enumerate(ix)])
        tb.append(fit_roll_form(winner, sb)[0])
    lo, hi = np.quantile(np.array(tb), [0.025, 0.975], axis=0)
    rows.append({"what": "roll_selected", "form": winner, "theta": str(th.tolist()), "theta_lo": str(lo.tolist()),
                 "theta_hi": str(hi.tolist()), "r_free_m": r_free, "n_runs": int(seg["seg"].nunique()),
                 "n_frames": len(seg)})
    return {"form": winner, "theta": [float(x) for x in th]}, rows


ROLL_IMPLEMENTED = ("E", "C", "EC", "QC")


def select_roll_form(oom: dict[str, tuple[float, float]]) -> str:
    """oom[form] = (out-of-match rmse, upper 95% bound of its difference vs E). E unless other forms beat it (bound
    below 0); then the best of those that v4.BallPath implements (roll_stop: the ball must come to rest), logged when
    the overall best is not implemented."""
    better = [f for f in oom if f != "E" and oom[f][1] < 0]
    usable = [f for f in better if f in ROLL_IMPLEMENTED]
    winner = min(usable, key=lambda f: oom[f][0]) if usable else "E"
    if better and min(better, key=lambda f: oom[f][0]) != winner:
        log(f"rolling law: best form {min(better, key=lambda f: oom[f][0])} is not implemented; using {winner}")
    return winner


def roll_fit_params(z_max: float) -> str:
    """every setting the cached rolling-law fit depends on (the cache is refitted when any changes)."""
    return json.dumps({"z_max": round(float(z_max), 6), "touch_q": P.V2_ROLL_TOUCH_Q.value,
                       "trim": P.V2_ROLL_TRIM_FRAMES.value, "detected_only": P.V2_ROLL_DETECTED_ONLY.value,
                       "min_frames": P.V2_ROLL_MIN_FRAMES.value, "v0_grid": list(P.V2_ROLL_V0_GRID.value),
                       "boot_b": P.V2_ROLL_BOOT_B.value, "folds": [P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value],
                       "forms": list(ROLL_IMPLEMENTED)}, sort_keys=True)


def roll_physics(z_max: float) -> tuple[dict, pd.DataFrame]:
    """fit_roll once per cache and settings (CACHE/step3v2_roll_fit.parquet holds the form table, the selected law and
    roll_fit_params; a cache fitted under other settings is refitted)."""
    f = CACHE / "step3v2_roll_fit.parquet"
    key = roll_fit_params(z_max)
    t = pd.read_parquet(f) if f.exists() else None
    if t is None or "params" not in t or (t["params"] != key).any():
        _, rows = fit_roll(z_max)
        t = pd.DataFrame(rows).assign(params=key)
        t.to_parquet(f, index=False)
    r = t[t["what"] == "roll_selected"].iloc[0]
    return {"form": str(r["form"]), "theta": [float(x) for x in json.loads(r["theta"])]}, t


def roll_speed(form: str, th: list[float] | np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """speed after t of a free ball with start speed b under `form` (0 once stopped)."""
    if form == "E":
        return b * np.exp(-th[0] * t)
    if form == "C":
        return np.maximum(b - th[0] * t, 0.0)
    if form == "EC":
        k, mu = th
        return np.maximum((b + mu / k) * np.exp(-k * t) - mu / k, 0.0)
    if form == "Q":
        return b / (1 + th[0] * b * t)
    c, mu = th
    amp, w = np.sqrt(mu / c), np.sqrt(c * mu)
    ph = np.arctan(b / amp)
    return np.where(t < ph / w, amp * np.tan(ph - w * np.minimum(t, ph / w)), 0.0)


def roll_stop(form: str, th: list[float] | np.ndarray, b: np.ndarray, rest_eps: float) -> tuple[np.ndarray, np.ndarray]:
    """(time, distance) after which a free ball with start speed b has at most rest_eps metres left to roll."""
    b = np.asarray(b, float)
    if form == "E":
        dist = b / th[0]
        return np.log(np.maximum(dist / rest_eps, 1.0)) / th[0], dist
    if form == "C":
        t = b / th[0]
    elif form == "EC":
        k, mu = th
        t = np.log1p(k * b / max(mu, EPS)) / k
    elif form == "QC":
        c, mu = th
        t = np.arctan(b / np.sqrt(mu / c)) / np.sqrt(c * mu)
    else:
        raise NotImplementedError(form)
    return t, roll_disp(form, th, b, t)


def roll_start_speed(form: str, th: list[float] | np.ndarray, d: np.ndarray, T: np.ndarray) -> np.ndarray:
    """start speed with which the free-ball law covers d in exactly T (bisection; d beyond reach in T -> the ball
    arrives at rest: the speed whose stopping distance is d)."""
    d, T = np.asarray(d, float), np.asarray(T, float)
    lo, hi = np.zeros_like(d), np.maximum(d / np.maximum(T, EPS), EPS)
    short = roll_disp(form, th, hi, T) < d
    while short.any():
        hi = np.where(short, 2 * hi, hi)
        short = roll_disp(form, th, hi, T) < d
    for _ in range(P.V2_ROLL_BISECT_ITERS.value):
        mid = (lo + hi) / 2
        short = roll_disp(form, th, mid, T) < d
        lo, hi = np.where(short, mid, lo), np.where(short, hi, mid)
    return (lo + hi) / 2


# ============================================================================================ rows
def tmax_lofted_or_ground(d, ball, trajs):
    return np.max(np.stack([ball[t][0] + d / ball[t][1] for t in trajs]), axis=0)


def build_rows(o: pd.DataFrame, ball: dict, trajs, run_step: float, scal: dict) -> dict:
    """Destination x trajectory rows for option-level frame `o` (needs pidx, col, bx, by, x, y, vx, vy, pitch_L/W,
    pass factors). Returns dict of arrays; 'opt' = position in `o`, 'dest' = global destination index."""
    n = len(o)
    x, y = o["x"].to_numpy(np.float64), o["y"].to_numpy(np.float64)
    vx, vy = np.nan_to_num(o["vx"].to_numpy(np.float64)), np.nan_to_num(o["vy"].to_numpy(np.float64))
    bx, by = o["bx"].to_numpy(np.float64), o["by"].to_numpy(np.float64)
    L, W = o["pitch_L"].to_numpy(), o["pitch_W"].to_numpy()
    sp = np.hypot(vx, vy)
    tmax = tmax_lofted_or_ground(np.hypot(L, W), ball, trajs)  # longest flight on this pitch
    kmax = np.where(sp > EPS, np.floor(sp * tmax / run_step), 0).astype(int)
    opt = np.repeat(np.arange(n), kmax + 1)
    k = np.arange(len(opt)) - np.repeat(np.cumsum(kmax + 1) - (kmax + 1), kmax + 1)
    t = np.where(sp[opt] > EPS, k * run_step / np.maximum(sp[opt], EPS), 0.0)
    Dx, Dy = x[opt] + vx[opt] * t, y[opt] + vy[opt] * t
    d = np.hypot(Dx - bx[opt], Dy - by[opt])
    feasible = t <= tmax_lofted_or_ground(d, ball, trajs)
    inside = (np.abs(Dx) <= L[opt] / 2) & (np.abs(Dy) <= W[opt] / 2)
    # keep the feet point always; along the run keep the contiguous feasible, on-pitch stretch
    ok = feasible & inside
    # a point is kept if no infeasible / off-pitch point of the same option occurred at a lower k
    first_bad = pd.Series(np.where(~ok & (k > 0), k, np.iinfo(np.int32).max)).groupby(opt).transform("min").to_numpy()
    keep = (k == 0) | (k < first_bad)
    opt, t, Dx, Dy, d = opt[keep], t[keep], Dx[keep], Dy[keep], d[keep]
    dest = np.arange(len(opt))
    ux = np.where(d > EPS, (Dx - bx[opt]) / np.maximum(d, EPS), 0.0)
    uy = np.where(d > EPS, (Dy - by[opt]) / np.maximum(d, EPS), 0.0)
    v_toward = -(vx[opt] * ux + vy[opt] * uy)  # > 0: receiver moving towards the incoming ball
    v_perp = np.abs(vx[opt] * uy - vy[opt] * ux)
    rows = []
    for ti, tr in enumerate(trajs):
        T = ball[tr][0] + d / ball[tr][1]
        rows.append(dict(opt=opt, dest=dest, trun=t, tx=Dx, ty=Dy, T=T, traj=np.full(len(opt), 1 if tr == "lofted" else 0,
                                                                                         np.int8)))
    R = {kk: np.concatenate([r[kk] for r in rows]) for kk in rows[0]}
    o_cols = {c: o[c].to_numpy() for c in ["pidx", "col", "bx", "by"] + PASS_FACTORS}
    for c in ["pidx", "col", "bx", "by"]:
        R[c] = o_cols[c][R["opt"]]
    R["lofted"] = R["traj"].astype(np.float64)
    for c in PASS_FACTORS:
        v = o_cols[c][R["opt"]].astype(np.float64)
        R[c] = (v - scal[c][0]) / scal[c][1] if c in scal else v
    R["rec_v_toward"] = (np.tile(v_toward, len(trajs)) - scal["rec_v_toward"][0]) / scal["rec_v_toward"][1]
    R["rec_v_perp"] = (np.tile(v_perp, len(trajs)) - scal["rec_v_perp"][0]) / scal["rec_v_perp"][1]
    for kk in ["trun", "tx", "ty", "T", "bx", "by"]:
        R[kk] = R[kk].astype(np.float32)
    # sort rows by integration horizon so that chunks are homogeneous
    order = np.argsort(np.maximum(R["T"], R["trun"]), kind="stable")
    R = {kk: v[order] for kk, v in R.items()}
    R["n_opt"] = n
    return R


def design(R, model):
    cols = FACTORS[model]
    X = np.ones((len(R["opt"]), 1 + len(cols)), np.float64)
    for i, c in enumerate(cols):
        X[:, i + 1] = R[c]
    return X


# ============================================================================================ simulation
def gather_players(R: dict, PA, K: int, chunk=50000):
    """Per row: the receiver (column 0) and the K-1 other players (both teams, passer excluded) nearest to the ball
    segment ball -> destination. Parameter-free geometry; K is NUMERIC and checked against all players."""
    n = len(R["opt"])
    out = {c: np.zeros((n, K), np.float32) for c in ["x", "y", "vx", "vy"]}
    out["att"] = np.zeros((n, K), bool)
    out["ok"] = np.zeros((n, K), bool)
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        pi, col = R["pidx"][sl], R["col"][sl]
        m = len(pi)
        rr = np.arange(m)
        px, py = PA["x"][pi], PA["y"][pi]
        bx, by = R["bx"][sl][:, None], R["by"][sl][:, None]
        dx, dy = R["tx"][sl][:, None] - bx, R["ty"][sl][:, None] - by
        L2 = np.maximum(dx ** 2 + dy ** 2, EPS)
        u = np.clip(((px - bx) * dx + (py - by) * dy) / L2, 0, 1)
        dseg = np.hypot(px - (bx + u * dx), py - (by + u * dy))
        ok = PA["valid"][pi] & ~PA["is_passer"][pi]
        dseg = np.where(ok, dseg, np.inf)
        dseg[rr, col] = -1.0
        sel = np.argsort(dseg, axis=1, kind="stable")[:, :K]
        for c, src in [("x", "x"), ("y", "y"), ("vx", "vx"), ("vy", "vy"), ("att", "is_attacker")]:
            out[c][sl] = np.take_along_axis(PA[src][pi], sel, 1)
        out["ok"][sl] = np.take_along_axis(ok, sel, 1)
        out["ok"][sl, 0] = True
    for c, v in out.items():
        R["g_" + c] = v
    return R


def simulate(par: dict, R: dict, ballp: dict, mu=None, chunk=P.V2_CHUNK.value, tail_sigmas=P.V2_TAIL_SIGMAS.value,
             dt=DT):
    """Competing hazards for every row of R (players pre-gathered by gather_players; receiver in column 0).

    mu None -> fit mode: returns list of chunk dicts with G (rows x steps), A (rows x steps) and tail terms, so that
               P(mu) = sum_k G exp(-mu A) + S e^{-mu A_end} h_end / (H_end + mu a_end).
    mu array -> returns (P_receiver, P_team) per row with the miscontrol hazard included.
    """
    f32 = np.float32
    n = len(R["opt"])
    tr, vmax, sig = f32(par["t_react"]), f32(par["v_max"]), par["sigma"]
    beta = f32(np.pi / (np.sqrt(3.0) * sig))
    la, kd = par["lambda_att"], par["kappa_def"]
    pen_c = f32(np.sqrt(np.pi / 2) * par["sigma_run"] / par["v_max"])
    h = par.get("h_reach", np.inf)
    k = ballp["k_decel"]
    c_apex = ballp["apex_c"]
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
        trun, Dx, Dy = R["trun"][sl], R["tx"][sl], R["ty"][sl]
        b0x, b0y = R["bx"][sl], R["by"][sl]
        dx, dy = Dx - b0x, Dy - b0y
        pen = pen_c * trun
        Hap = f32(c_apex) * T ** 2
        fin = lofted & (h < Hap)
        t1 = np.where(fin, T / 2 * (1 - np.sqrt(np.clip(1 - h / np.maximum(Hap, EPS), 0, 1))), 0).astype(f32)
        tauD = np.minimum(tr + np.hypot(Dx - qx[:, 0], Dy - qy[:, 0]) / vmax, trun + pen)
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
        for st in range(n_steps):
            a0, t = f32(st * dt), f32((st + 0.5) * dt)
            if k > 1e-6:
                fg = np.where(t < T, (1 - f32(np.exp(-k * t))) / np.maximum(den, f32(EPS)), f32(1))
            else:
                fg = np.minimum(t / Tm, f32(1))
            frac = np.where(lofted, np.minimum(t / Tm, f32(1)), fg)
            cx, cy = b0x + frac * dx, b0y + frac * dy
            # reachable share of the step: ground always; lofted only while z < h_reach (or after landing)
            w_lo = (np.clip(np.minimum(a0 + dtf, t1) - a0, 0, dtf)
                    + np.clip(a0 + dtf - np.maximum(a0, T - t1), 0, dtf)) / dtf
            w = np.where(fin, np.minimum(w_lo, f32(1)), f32(1))
            dist = np.hypot(cx[:, None] - qx, cy[:, None] - qy)
            tau = tr + dist / vmax
            tau[:, 0] = np.minimum(tau[:, 0], trun + pen + np.hypot(cx - Dx, cy - Dy) / vmax)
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


def p_of_mu(chunks, mu, n, grad=False):
    """P per row (and dP/dmu) from fit-mode chunks."""
    Pr = np.zeros(n)
    dP = np.zeros(n) if grad else None
    for c in chunks:
        sl = c["sl"]
        mus = mu[sl].astype(np.float32)
        E = np.exp(-mus[:, None] * c["A"])
        gE = c["G"] * E
        tail_base = c["S"] * np.exp(-mus * c["A_end"])
        den = np.maximum(c["H_end"] + mus * c["a_end"], EPS)
        tail = tail_base * c["h_end"] / den
        Pr[sl] = gE.sum(1) + tail
        if grad:
            dP[sl] = -(gE * c["A"]).sum(1) - tail * (c["A_end"] + c["a_end"] / den)
    return Pr, dP


class GroupMax:
    """max over rows within groups (option), with the arg-max row."""

    def __init__(self, grp):
        self.order = np.argsort(grp, kind="stable")
        g = grp[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1] if len(g) else np.zeros(0, np.int64)
        self.groups = g[self.starts]
        self.sizes = np.diff(np.r_[self.starts, len(g)])
        self.gid_sorted = np.repeat(np.arange(len(self.starts)), self.sizes)

    def max(self, v):
        vs = v[self.order]
        mx = np.maximum.reduceat(vs, self.starts)
        hit = np.flatnonzero(vs >= np.repeat(mx, self.sizes))
        _, first = np.unique(self.gid_sorted[hit], return_index=True)
        return mx, self.order[hit[first]]

    def mean(self, v):
        return np.add.reduceat(v[self.order], self.starts) / self.sizes


def nll_mu(theta, chunks, X, n, gm, y, wts):
    mu = np.exp(np.clip(X @ theta, -30, 10))
    Pr, dP = p_of_mu(chunks, mu, n, grad=True)
    pmax, arg = gm.max(Pr)
    pc = np.clip(pmax, CLIP, 1 - CLIP)
    ll = -(wts * (y * np.log(pc) + (1 - y) * np.log(1 - pc))).sum() / wts.sum()
    dl = -(wts * (y / pc - (1 - y) / (1 - pc))) * ((pmax > CLIP) & (pmax < 1 - CLIP)) / wts.sum()
    g = (dl * dP[arg] * mu[arg])[:, None] * X[arg]
    return ll, g.sum(0)


def fit_mu(chunks, X, n, gm, y, wts, theta0):
    b = P.V2_MU_BOUNDS.value
    bounds = [b["log_mu0"]] + [b["beta"]] * (X.shape[1] - 1)
    r = minimize(nll_mu, theta0, args=(chunks, X, n, gm, y, wts), jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 200})
    return r.x, r.fun


# ============================================================================================ fitting
def to_vec(par, names):
    return np.array([np.log(par[nm] + SHIFT.get(nm, 0.0)) for nm in names])


def from_vec(v, names, base):
    par = dict(base)
    for nm, x in zip(names, v):
        lo, hi = BOUNDS[nm]
        par[nm] = float(np.clip(np.exp(x) - SHIFT.get(nm, 0.0), lo, hi))
    return par


class Fitter:
    """Executed-pass rows of one training set; profiled likelihood over the physics block."""

    def __init__(self, ex, PA, ballp, model, scal, wts=None):
        self.model = model
        self.trajs = ["ground"] if model == "A" else ["ground", "lofted"]
        self.R = gather_players(build_rows(ex, ballp["flight"], self.trajs, P.V2_RUN_STEP_M.value, scal), PA,
                                P.V2_K_PLAYERS.value)
        self.X = design(self.R, model)
        self.gm = GroupMax(self.R["opt"])
        self.y = ex["succ"].to_numpy()[self.gm.groups]
        self.wts = np.ones(len(self.y)) if wts is None else wts
        self.PA, self.ballp = PA, ballp
        self.theta = np.r_[np.log(0.5), np.zeros(self.X.shape[1] - 1)]
        self.n_eval = 0
        self.tag = model

    def profile(self, par):
        chunks = simulate(par, self.R, self.ballp)
        th, f = fit_mu(chunks, self.X, len(self.R["opt"]), self.gm, self.y, self.wts, self.theta)
        return th, f, chunks

    def fit(self, start, maxiter):
        names = PHYS[self.model]
        best = {"f": np.inf}

        def f(v):
            par = from_vec(v, names, start)
            th, val, _ = self.profile(par)
            self.n_eval += 1
            if val < best["f"]:
                best.update(f=val, par=par, theta=th)
                self.theta = th
            if self.n_eval % 50 == 0:
                log(f"  [{self.tag}] eval {self.n_eval}: best nll {best['f']:.5f} ({time.time() - t0:.0f}s)",
                    {k: round(best["par"][k], 3) for k in names})
            return val

        t0 = time.time()
        x0 = to_vec(start, names)
        simplex = np.vstack([x0] + [x0 + P.V2_NM_SIMPLEX_STEP.value * e for e in np.eye(len(x0))])
        r = minimize(f, x0, method="Nelder-Mead",
                     options={"maxiter": maxiter, "xatol": P.V2_NM_XATOL.value, "fatol": P.V2_NM_FATOL.value,
                              "adaptive": True, "initial_simplex": simplex})
        return best["par"], best["theta"], best["f"], r.nfev, time.time() - t0


def logit(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def platt_fit(p, y):
    lr = LogisticRegression(C=P.V2_PLATT_C.value).fit(logit(p)[:, None], y)
    return lr.coef_[0, 0], lr.intercept_[0]


def platt_apply(p, ab):
    return 1 / (1 + np.exp(-(ab[0] * logit(p) + ab[1])))


def predict_options(o, par, theta, model, PA, ballp, scal, K=P.V2_K_PLAYERS.value, opt_chunk=15000):
    """Per option (P max over destinations x trajectories, variants, chosen destination), in option chunks."""
    if len(o) > opt_chunk:
        parts = [_predict_options(o.iloc[s:s + opt_chunk], par, theta, model, PA, ballp, scal, K)
                 for s in range(0, len(o), opt_chunk)]
        res = pd.concat(parts, ignore_index=True)
        res["opt"] = np.arange(len(res))
        return res
    return _predict_options(o, par, theta, model, PA, ballp, scal, K)


def _predict_options(o, par, theta, model, PA, ballp, scal, K):
    """Per option: P max (dest x traj), variants and the chosen destination."""
    trajs = ["ground"] if model == "A" else ["ground", "lofted"]
    R = gather_players(build_rows(o, ballp["flight"], trajs, P.V2_RUN_STEP_M.value, scal), PA, K)
    X = design(R, model)
    mu = np.exp(np.clip(X @ theta, -30, 10))
    pr, pt = simulate(par, R, ballp, mu=mu)
    gm = GroupMax(R["opt"])
    pmax, arg = gm.max(pr)
    gd = GroupMax(R["dest"])  # best trajectory per destination
    pdest, _ = gd.max(pr)
    dest_opt = R["opt"][gd.order[gd.starts]]
    pmean = pd.Series(pdest).groupby(dest_opt).mean().reindex(gm.groups).to_numpy()
    res = pd.DataFrame({"opt": gm.groups, "p_raw": pmax, "p_meandest_raw": pmean, "pteam_raw": pt[arg],
                        "dest_x": R["tx"][arg], "dest_y": R["ty"][arg], "dest_t": R["trun"][arg],
                        "dest_T": R["T"][arg], "traj": np.where(R["traj"][arg] == 1, "lofted", "ground"),
                        "n_dest": pd.Series(R["dest"]).groupby(R["opt"]).nunique().reindex(gm.groups).to_numpy()})
    for code, tr in [(0, "ground"), (1, "lofted")]:
        msk = R["traj"] == code
        if msk.any():
            g2 = GroupMax(R["opt"][msk])
            v, _ = g2.max(pr[msk])
            res[f"p_{tr}_raw"] = pd.Series(v, index=g2.groups).reindex(gm.groups).to_numpy()
    res = res.sort_values("opt").reset_index(drop=True)
    assert (res["opt"].to_numpy() == np.arange(len(o))).all()
    return res


def fit_job(job):
    """Worker: fit a model on a training set and predict a test set. Returns params, theta, OOF predictions."""
    (label, model, fold, ex_tr, ex_te, PA, ballp, scal, start, theta0, maxiter, opts_te) = job
    t0 = time.time()
    ft = Fitter(ex_tr, PA, ballp, model, scal)
    ft.tag = f"{model} {label} {fold}"
    if theta0 is not None:
        ft.theta = theta0
    par, th, f, nfev, secs = ft.fit(start, maxiter)
    # in-sample predictions of the training set for in-fold Platt (and the mixture weights)
    tr_pred = predict_options(ex_tr, par, th, model, PA, ballp, scal)
    out = {"label": label, "model": model, "fold": fold, "par": par, "theta": th, "nll": f, "nfev": nfev,
           "secs_fit": secs, "n_train": len(ex_tr)}
    y_tr = ex_tr["succ"].to_numpy()
    out["platt"] = {c: platt_fit(tr_pred[c].to_numpy(), y_tr) for c in ["p_raw", "p_meandest_raw"]}
    if model != "A":
        lr = LogisticRegression(C=P.V2_PLATT_C.value).fit(ex_tr[["dist"]].to_numpy(), ex_tr["lofted_obs"].to_numpy())
        pi_tr = lr.predict_proba(ex_tr[["dist"]].to_numpy())[:, 1]
        tr_pred["p_mix_raw"] = (1 - pi_tr) * tr_pred["p_ground_raw"] + pi_tr * tr_pred["p_lofted_raw"]
        out["platt"]["p_mix_raw"] = platt_fit(tr_pred["p_mix_raw"].to_numpy(), y_tr)
        out["mix_lr"] = (lr.coef_[0, 0], lr.intercept_[0])
    preds = {}
    for name, frame in [("ex_te", ex_te), ("opts_te", opts_te)]:
        if frame is None or len(frame) == 0:
            continue
        pr = predict_options(frame, par, th, model, PA, ballp, scal)
        if model != "A":
            z = out["mix_lr"][0] * frame["dist"].to_numpy() + out["mix_lr"][1]
            pi = 1 / (1 + np.exp(-z))
            pr["p_mix_raw"] = (1 - pi) * pr["p_ground_raw"] + pi * pr["p_lofted_raw"]
        for c, ab in out["platt"].items():
            pr[c.replace("_raw", "_cal")] = platt_apply(pr[c].to_numpy(), ab)
        pr.index = frame.index
        preds[name] = pr
    out["preds"] = preds
    out["secs_total"] = time.time() - t0
    return out


# ============================================================================================ metrics
def ece(p, y, bins=P.V2_ECE_BINS.value):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any())


def cal_slope(p, y):
    try:
        r = sm.GLM(y, sm.add_constant(logit(p)), family=sm.families.Binomial()).fit()
        return r.params[1], r.params[0]
    except Exception:  # noqa: BLE001
        return np.nan, np.nan


def metrics(p, y) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, float)
    sl, ic = cal_slope(p, y)
    return {"n": len(y), "success_rate": y.mean(), "mean_p": p.mean(), "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, np.clip(p, CLIP, 1 - CLIP), labels=[0, 1]),
            "auc": roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan, "ece_10": ece(p, y),
            "cal_slope": sl, "cal_intercept": ic}


def reliability(p, y, bins=P.V2_ECE_BINS.value):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return pd.DataFrame({"bin": np.arange(bins), "n": [(b == i).sum() for i in range(bins)],
                         "mean_p": [p[b == i].mean() if (b == i).any() else np.nan for i in range(bins)],
                         "obs_rate": [y[b == i].mean() if (b == i).any() else np.nan for i in range(bins)]})


def path_features(o: pd.DataFrame, PA, tx, ty):
    """HGB benchmark features (v1): nearest opponent to the pass segment, opponents within 3 m, nearest to target."""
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


# ============================================================================================ main
def prepare(only_matches=None):
    p = base_passes(only_matches)
    PA, slots = player_arrays(p)
    p = pd.concat([p, pass_features(p, PA)], axis=1)
    o = pd.read_parquet(CACHE / "step2_options.parquet",
                        columns=["match_id", "event_id", "player_id", "x", "y", "vx", "vy", "is_detected", "dist",
                                 "angle", "offside", "is_receiver", "pass_outcome", "sc_xpass_completion"])
    o = o.merge(p[KEY + ["pidx", "bx", "by", "pitch_L", "pitch_W", "high_pass", "player_targeted_xpass_completion",
                         "is_header", "one_touch", "press_log_dist", "press_closing", "passer_speed"]], on=KEY)
    o = o.merge(slots, on=["pidx", "player_id"], how="left").rename(columns={"slot": "col"})
    assert o["col"].notna().all()
    o["col"] = o["col"].astype(int)
    o["succ"] = (o["pass_outcome"] == "successful").astype(float)
    for c in ["is_header", "one_touch"]:
        o[c] = o[c].astype(float)
    o = o.reset_index(drop=True)
    return p, PA, o


def scalers(o):
    """Standardisation of continuous factors (unsupervised; executed-pass rows)."""
    ex = o[o["is_receiver"]]
    sc = {c: (float(ex[c].mean()), float(ex[c].std())) for c in ["press_log_dist", "press_closing", "passer_speed"]}
    sp = np.hypot(ex["vx"].fillna(0), ex["vy"].fillna(0))
    # receiver velocity components relative to the pass direction at the feet point (scale only)
    ux = (ex["x"] - ex["bx"]) / np.maximum(np.hypot(ex["x"] - ex["bx"], ex["y"] - ex["by"]), EPS)
    uy = (ex["y"] - ex["by"]) / np.maximum(np.hypot(ex["x"] - ex["bx"], ex["y"] - ex["by"]), EPS)
    vt = -(ex["vx"].fillna(0) * ux + ex["vy"].fillna(0) * uy)
    vp = np.abs(ex["vx"].fillna(0) * uy - ex["vy"].fillna(0) * ux)
    sc["rec_v_toward"] = (float(vt.mean()), float(vt.std()))
    sc["rec_v_perp"] = (float(vp.mean()), float(vp.std()))
    sc["_receiver_speed_mean"] = (float(sp.mean()), float(sp.std()))
    return sc


def ball_physics(p):
    """Learned ball physics (flight lines, deceleration, apex, continuation) and the per-pass trajectory class. With
    FROZEN set (API Mode 2, a match outside the run) nothing is learned: the run's ball physics and trajectory cut are
    used and only the per-pass tracked-ball table is built (fit table empty, fit data None)."""
    bf, fr = ball_stage(p)
    if FROZEN is not None:
        cut = FROZEN[P.API_BUNDLE_CUT_KEY.value]
        return FROZEN["ballp"], label_trajectories(bf, cut), {"cut_m": cut}, pd.DataFrame(), None
    bf, cls = classify_trajectories(bf)
    rc = pd.read_parquet(CACHE / "step2_receptions.parquet")
    flight, tab, d = fit_ball(p, bf, fr, rc)
    ballp = {"flight": {"ground": flight["ground"], "lofted": flight["lofted"]}, "k_decel": flight["k_decel"],
             "apex_c": flight["apex_c"]}
    if continuation_needed(P.V4_BALL_AFTER_T.value, P.V4_FLIGHT_K.value):
        roll, rtab = roll_physics(cls["cut_m"])
        tab = pd.concat([tab, rtab], ignore_index=True)
        ballp.update(bounce_h=flight["bounce_h"], bounce_z=flight["bounce_z"], roll=roll)
    return ballp, bf, cls, tab, d


def timing(n_matches):
    LOG.write_text("", encoding="utf-8") if not LOG.exists() else None
    mids = np.sort(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())
    p, PA, o = prepare(mids[:n_matches])
    ballp, bf, cls, tab, _ = ball_physics(base_passes())
    log("timing: classes", cls)
    log("timing: ball", {k: v for k, v in ballp.items()})
    sc = scalers(o)
    o = o.merge(bf[KEY + ["traj_obs"]], on=KEY, how="left")
    o["lofted_obs"] = (o["traj_obs"] == "lofted").astype(int)
    ex = o[o["is_receiver"]].reset_index(drop=True)
    for model in ["A", "C"]:
        ft = Fitter(ex, PA, ballp, model, sc)
        n_rows = len(ft.R["opt"])
        t0 = time.time()
        par = {**START}
        th, f, chunks = ft.profile(par)
        t1 = time.time()
        th, f, chunks = ft.profile(par)
        t2 = time.time()
        log(f"timing model {model}: executed passes {len(ex)}, rows {n_rows} ({n_rows / len(ex):.1f}/pass), "
            f"profile eval {t1 - t0:.2f}s (warm {t2 - t1:.2f}s), nll {f:.4f}, theta {np.round(th, 3)}")
    t0 = time.time()
    pr = predict_options(o, par, th, "C", PA, ballp, sc)
    log(f"timing predict all options C: {len(o)} options {time.time() - t0:.1f}s; n_dest mean {pr['n_dest'].mean():.2f}")
    return p, PA, o, ballp, sc


def make_folds(matches, n_folds, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.sort(matches))
    return {int(m): i % n_folds for i, m in enumerate(perm)}


def write_folds(matches) -> dict[int, int]:
    """outputs/step3v2_folds.csv: the match -> outer fold map shared by steps 3-5 (P.STEP4_FOLDS_CSV)."""
    fold_of = make_folds(matches, P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    pd.DataFrame({"match_id": list(fold_of), "fold": list(fold_of.values())}).sort_values("fold").to_csv(
        OUTPUT_DIR / "step3v2_folds.csv", index=False)
    return fold_of


def run_pool(jobs, n_workers):
    if n_workers <= 1:
        return [fit_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(fit_job, jobs))


def at_bound(par):
    return [nm for nm, v in par.items() if nm in BOUNDS
            and (abs(v - BOUNDS[nm][0]) <= 1e-3 * max(1, abs(BOUNDS[nm][0])) or abs(v - BOUNDS[nm][1]) <= 1e-3 * abs(BOUNDS[nm][1]))]


def main(args):
    t_start = time.time()
    log("==== step3v2 start", vars(args), f"workers {N_WORKERS}")
    pd.DataFrame(P.registry()).to_csv(OUTPUT_DIR / "step3v2_constants.csv", index=False)
    only = None
    if args.debug_matches:
        only = np.sort(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())[
            :args.debug_matches]
    p, PA, o = prepare(only)
    ballp, bf, cls, btab, bd = ball_physics(base_passes())
    btab.to_csv(OUTPUT_DIR / "step3v2_ball_fit.csv", index=False)
    log("trajectory classes", cls)
    log("ball physics", ballp)
    sc = scalers(o)
    o = o.merge(bf[KEY + ["traj_obs", "max_z"]], on=KEY, how="left")
    o["lofted_obs"] = (o["traj_obs"] == "lofted").astype(int)
    # observed trajectory of executed passes vs SkillCorner high_pass (validation of the split)
    exo = o[o["is_receiver"]]
    ct = pd.crosstab(exo["traj_obs"], exo["high_pass"]).reset_index()
    pd.concat([ct, pd.DataFrame([{"traj_obs": f"GMM cut {cls['cut_m']:.3f} m; component means "
                                              f"{np.round(cls['means_m'], 3).tolist()} m; weights "
                                              f"{np.round(cls['weights'], 3).tolist()}"}])]).to_csv(
        OUTPUT_DIR / "step3v2_traj_class.csv", index=False)

    ex = o[o["is_receiver"]].reset_index(drop=True)
    ex_rows_all = ex.copy()
    matches = np.sort(o["match_id"].unique())
    fold_of = write_folds(matches)
    ex["fold"] = ex["match_id"].map(fold_of)
    o["fold"] = o["match_id"].map(fold_of)
    log(f"passes {len(p)}, options {len(o)}, executed {len(ex)}, folds {np.bincount(ex['fold'])}")

    MF, MI = args.maxiter_full, args.maxiter_fold
    param_rows, results = [], {}

    def record(r):
        results[(r["model"], r["label"], r["fold"])] = r
        param_rows.append({"model": r["model"], "label": r["label"], "fold": r["fold"], "n_train": r["n_train"],
                           "nll": r["nll"], "nfev": r["nfev"], "secs_fit": r["secs_fit"], **r["par"],
                           **{f"theta_{c}": v for c, v in zip(["log_mu0"] + FACTORS[r["model"]], r["theta"])},
                           "at_bound": ";".join(at_bound(r["par"])), **{f"platt_{k}": v for k, v in r["platt"].items()}})
        pd.DataFrame(param_rows).to_csv(OUTPUT_DIR / "step3v2_params.csv", index=False)
        log(f"done {r['model']} {r['label']} fold {r['fold']}: nll {r['nll']:.5f} nfev {r['nfev']} "
            f"{r['secs_total']:.0f}s", {k: round(v, 4) for k, v in r["par"].items()}, np.round(r["theta"], 3),
            "AT BOUND: " + ",".join(at_bound(r["par"])) if at_bound(r["par"]) else "")

    def job(model, label, fold, start, theta0, maxiter, test_matches=None, with_opts=False):
        tr = ex if test_matches is None else ex[~ex["match_id"].isin(test_matches)]
        te = None if test_matches is None else ex[ex["match_id"].isin(test_matches)]
        ot = o[o["match_id"].isin(test_matches)] if (with_opts and test_matches is not None) else None
        return (label, model, fold, tr, te, PA, ballp, sc, start, theta0, maxiter, ot)

    # ---- stage 1: full fits A and B (B starts from literature-like START too)
    for r in run_pool([job("A", "full", "all", START, None, MF), job("B", "full", "all", START, None, MF)], N_WORKERS):
        record(r)
    log(f"stage 1 done {time.time() - t_start:.0f}s")
    # ---- stage 2: C full (warm start at B) + A folds
    fB = results[("B", "full", "all")]
    jobs = [job("C", "full", "all", fB["par"], np.r_[fB["theta"], np.zeros(len(FACTORS["C"]) - 1)], MF)]
    fA = results[("A", "full", "all")]
    jobs += [job("A", "cv5", f, fA["par"], fA["theta"], MI, [m for m, g in fold_of.items() if g == f])
             for f in range(P.V2_N_FOLDS.value)]
    for r in run_pool(jobs, N_WORKERS):
        record(r)
    log(f"stage 2 done {time.time() - t_start:.0f}s")
    # ---- stage 3: B and C folds (C with all options of the test matches for OOF per-candidate output)
    fC = results[("C", "full", "all")]
    jobs = [job(mdl, "cv5", f, res["par"], res["theta"], MI, [m for m, g in fold_of.items() if g == f],
                with_opts=(mdl == "C")) for mdl, res in [("C", fC), ("B", fB)] for f in range(P.V2_N_FOLDS.value)]
    for r in run_pool(jobs, N_WORKERS):
        record(r)
    log(f"stage 3 done {time.time() - t_start:.0f}s")

    # ---- OOF predictions on executed passes
    for mdl in ["A", "B", "C"]:
        parts = [results[(mdl, "cv5", f)]["preds"]["ex_te"] for f in range(P.V2_N_FOLDS.value)]
        pr = pd.concat(parts).sort_index()
        for c in pr.columns:
            if c.startswith("p_"):
                ex[f"{mdl}_{c}"] = pr[c]
        if mdl == "C":
            for c in ["dest_x", "dest_y", "dest_t", "dest_T", "traj", "n_dest"]:
                ex[f"C_{c}"] = pr[c]
    oof_opts = pd.concat([results[("C", "cv5", f)]["preds"]["opts_te"] for f in range(P.V2_N_FOLDS.value)]).sort_index()

    # ---- full-data predictions for every candidate (model C, full fit, full-data Platt)
    t0 = time.time()
    full_pred = predict_options(o, fC["par"], fC["theta"], "C", PA, ballp, sc)
    full_pred.index = o.index
    for c, ab in fC["platt"].items():
        if c in full_pred:
            full_pred[c.replace("_raw", "_cal")] = platt_apply(full_pred[c].to_numpy(), ab)
    z = fC["mix_lr"][0] * o["dist"].to_numpy() + fC["mix_lr"][1]
    pi = 1 / (1 + np.exp(-z))
    full_pred["p_mix_cal"] = platt_apply(((1 - pi) * full_pred["p_ground_raw"] + pi * full_pred["p_lofted_raw"]).to_numpy(),
                                         fC["platt"]["p_mix_raw"])
    log(f"full-data predictions for {len(o)} options: {time.time() - t0:.0f}s")
    ex = ex.merge(full_pred.loc[o["is_receiver"].to_numpy(), ["dest_x", "dest_y", "dest_t", "traj"]].add_prefix(
        "Cfull_").set_index(ex.index), left_index=True, right_index=True)

    # ---- optional 20-fold LOMO for C
    if not args.skip_lomo:
        jobs = [job("C", "lomo20", int(m), fC["par"], fC["theta"], MI, [m]) for m in matches]
        for r in run_pool(jobs, N_WORKERS):
            record(r)
        pr = pd.concat([results[("C", "lomo20", int(m))]["preds"]["ex_te"] for m in matches]).sort_index()
        ex["C_lomo20_p_cal"] = pr["p_cal"]
        ex["C_lomo20_p_raw"] = pr["p_raw"]
        log(f"LOMO done {time.time() - t_start:.0f}s")

    # ---- bootstrap by match of the mu-block (physics held at the full-data fit of C)
    ft = Fitter(ex_rows_all, PA, ballp, "C", sc)
    chunks = simulate(fC["par"], ft.R, ballp)
    n_rows = len(ft.R["opt"])
    th_full, f_full = fit_mu(chunks, ft.X, n_rows, ft.gm, ft.y, ft.wts, fC["theta"])
    pass_match = ex_rows_all["match_id"].to_numpy()[ft.gm.groups]
    rng = np.random.default_rng(P.V2_BOOT_SEED.value)
    boots = []
    for b in range(args.boot):
        draw = rng.choice(matches, size=len(matches), replace=True)
        cnt = pd.Series(draw).value_counts()
        w = pd.Series(pass_match).map(cnt).fillna(0).to_numpy(float)
        th_b, _ = fit_mu(chunks, ft.X, n_rows, ft.gm, ft.y, w, th_full)
        boots.append(th_b)
    del chunks
    boots = np.array(boots)
    names = ["log_mu0"] + FACTORS["C"]
    frows = []
    for i, nm in enumerate(names):
        frows.append({"factor": nm, "estimate_full_fit": fC["theta"][i], "estimate_profile_refit": th_full[i],
                      "boot_lo95": np.quantile(boots[:, i], .025) if len(boots) else np.nan,
                      "boot_hi95": np.quantile(boots[:, i], .975) if len(boots) else np.nan,
                      "boot_sd": boots[:, i].std() if len(boots) else np.nan, "n_boot": len(boots),
                      "multiplier_on_miscontrol_hazard_per_unit": np.exp(fC["theta"][i]) if i else np.nan,
                      "scale_mean_sd": str(sc.get(nm, "binary" if nm in ["lofted", "is_header", "one_touch"] else ""))})
    pd.DataFrame(frows).to_csv(OUTPUT_DIR / "step3v2_factors.csv", index=False)
    log("factors", pd.DataFrame(frows)[["factor", "estimate_full_fit", "boot_lo95", "boot_hi95"]].round(3).to_string())

    # ---- learned comparator (benchmark only): HGB, same 5 folds, features at the C full-data destination
    tx, ty = full_pred["dest_x"].to_numpy(), full_pred["dest_y"].to_numpy()
    o["f_seg_opp"], o["f_n_opp_3m"], o["f_tgt_opp"] = path_features(o, PA, tx, ty)
    o["f_speed"] = np.hypot(o["vx"].fillna(0), o["vy"].fillna(0))
    feats = ["dist", "angle", "f_speed", "f_seg_opp", "f_n_opp_3m", "f_tgt_opp", "is_detected"]
    exf = o.loc[o["is_receiver"]].reset_index(drop=True)
    ex["p_hgb"] = np.nan
    for f in range(P.V2_N_FOLDS.value):
        trm, tem = (exf["fold"] != f).to_numpy(), (exf["fold"] == f).to_numpy()
        mdl = HistGradientBoostingClassifier(**P.V2_HGB.value).fit(exf.loc[trm, feats].astype(float), exf.loc[trm, "succ"])
        ex.loc[tem, "p_hgb"] = mdl.predict_proba(exf.loc[tem, feats].astype(float))[:, 1]

    evaluate(ex, args)

    # ---- per-candidate output
    out = o[["match_id", "event_id", "player_id", "is_receiver", "offside", "is_detected", "dist", "sc_xpass_completion"]].copy()
    out["p"] = oof_opts["p_cal"]
    out["p_raw_oof"] = oof_opts["p_raw"]
    for c in ["p_cal", "p_raw", "p_meandest_cal", "p_mix_cal", "p_ground_raw", "p_lofted_raw", "pteam_raw", "dest_x",
              "dest_y", "dest_t", "dest_T", "traj", "n_dest"]:
        out[("p_full" if c == "p_cal" else c + "_full" if c.startswith("p") else c)] = full_pred[c]
    out = out.rename(columns={"dest_t": "dest_t_run"})
    out.to_parquet(CACHE / "step3v2_option_psuccess.parquet", index=False)
    log(f"==== done in {time.time() - t_start:.0f}s")


def evaluate(ex, args):
    ex["sc"] = ex["player_targeted_xpass_completion"]
    y = ex["succ"].to_numpy()
    models = {"A_physics_ground_cal": "A_p_cal", "B_plus_lofted_cal": "B_p_cal", "C_final_raw": "C_p_raw",
              "C_final_cal": "C_p_cal", "C_meandest_cal": "C_p_meandest_cal", "C_mixture_cal": "C_p_mix_cal",
              "B_mixture_cal": "B_p_mix_cal", "hgb_benchmark": "p_hgb"}
    if "C_lomo20_p_cal" in ex:
        models["C_final_cal_lomo20"] = "C_lomo20_p_cal"
    sc_ok = ex["sc"].notna().to_numpy()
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
    mt.to_csv(OUTPUT_DIR / "step3v2_metrics.csv", index=False)
    log("metrics\n" + mt.round(4).to_string())
    rl = pd.concat(rel)
    rl.to_csv(OUTPUT_DIR / "step3v2_reliability.csv", index=False)

    ex["tband"] = pd.cut(ex["dist"], P.V2_TABLE_BANDS.value, labels=P.V2_TABLE_BAND_LABELS.value, right=False).astype(str)
    ex["receiver_detected"] = ex["is_detected"]
    brows = []
    g0 = ex[sc_ok]
    for by in ["tband", "receiver_detected", "traj_obs", "high_pass"]:
        for lv, g in g0.groupby(by):
            for mname in ["A_physics_ground_cal", "B_plus_lofted_cal", "C_final_cal", "hgb_benchmark"]:
                brows.append({"by": by, "level": str(lv), "model": mname, **metrics(g[models[mname]], g["succ"])})
            brows.append({"by": by, "level": str(lv), "model": "skillcorner_xpass", **metrics(g["sc"], g["succ"])})
    bt = pd.DataFrame(brows)
    bt.to_csv(OUTPUT_DIR / "step3v2_breakdown.csv", index=False)

    # destination validation (completed passes, event reception location; OOF and full-data destination)
    rc = pd.read_parquet(CACHE / "step2_receptions.parquet")[KEY + ["x_rec_event", "y_rec_event"]]
    r = ex[ex["succ"] == 1].merge(rc, on=KEY)
    drows = []
    for lv, g in [("all", r)] + [(k, v) for k, v in r.groupby("tband")]:
        row = {"band": lv, "n": len(g)}
        for nm, (cx, cy) in {"feet": ("x", "y"), "chosen_oof": ("C_dest_x", "C_dest_y"),
                             "chosen_full": ("Cfull_dest_x", "Cfull_dest_y")}.items():
            e = np.hypot(g[cx] - g["x_rec_event"], g[cy] - g["y_rec_event"])
            row[f"{nm}_median_err_m"], row[f"{nm}_p90_err_m"] = e.median(), e.quantile(.9)
        row["chosen_t_median_s"] = g["C_dest_t"].median()
        row["share_chosen_t0"] = (g["C_dest_t"] == 0).mean()
        row["share_chosen_lofted"] = (g["C_traj"] == "lofted").mean()
        row["share_observed_lofted"] = (g["traj_obs"] == "lofted").mean()
        drows.append(row)
    q = ex["C_dest_t"]
    drows.append({"band": "t_run quantiles (all executed, OOF)", **{f"q{int(100 * k)}": q.quantile(k) for k in
                                                                      [.1, .25, .5, .75, .9, .99]}})
    ag = pd.crosstab(ex["traj_obs"], ex["C_traj"])
    drows.append({"band": "chosen traj vs observed (executed): " + ag.to_dict().__repr__()})
    pd.DataFrame(drows).to_csv(OUTPUT_DIR / "step3v2_destination_check.csv", index=False)
    log("destination check\n" + pd.DataFrame(drows).round(3).to_string())

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--")
    for mname in ["A_physics_ground_cal", "B_plus_lofted_cal", "C_final_cal", "skillcorner_xpass"]:
        rr = rl[(rl["model"] == mname) & (rl["n"] >= 20)]
        ax.plot(rr["mean_p"], rr["obs_rate"], marker="o", ms=4, label=mname)
    ax.set_xlabel("mean predicted P(success)")
    ax.set_ylabel("observed completion rate")
    ax.set_title("Executed passes, out-of-fold (5 grouped folds), same passes as SkillCorner", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step3v2_reliability.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", type=int, default=0, help="timing run on the first N matches only")
    ap.add_argument("--maxiter-full", type=int, default=P.V2_MAXITER_FULL.value)
    ap.add_argument("--maxiter-fold", type=int, default=P.V2_MAXITER_FOLD.value)
    ap.add_argument("--skip-lomo", action="store_true")
    ap.add_argument("--boot", type=int, default=P.V2_BOOT_B.value)
    ap.add_argument("--debug-matches", type=int, default=0, help="smoke test on the first N matches (N >= 5)")
    ap.add_argument("--folds-only", action="store_true",
                    help="final chain: write outputs/step3v2_folds.csv (matches of step1_passes) and stop; no fit")
    args = ap.parse_args()
    if args.folds_only:
        write_folds(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())
    elif args.timing:
        timing(args.timing)
    else:
        main(args)
