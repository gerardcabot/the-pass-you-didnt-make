"""Step 3 v4: intended destination (expectation over a learned destination distribution) and lofted contest.

Every constant comes from src/analytics_cup/params.py (tags LEARNED / REGLA / GEOMETRY / TABLE_ONLY / NUMERIC); v4
constants are the V4_ block, everything else is inherited from V3_ / V2_. v1-v3 scripts and outputs are untouched;
v2 / v3 functions are imported (their log is redirected to the v4 log).

What changes vs v3 (each one motivated in outputs/step3v4_diagnostics.md, written BEFORE fitting by --stage diag)
  destination   v3 took the MAX of P over a lattice of reachable points (the safest point, median 2.92 m from the
                real reception). v4: P(option) = sum_D q(D | state) P(D), q = learned destination distribution
                (V4_Q_FORM: scale mixture of anisotropic Gaussians in the receiver frame centred at p + kappa v T),
                fitted in-fold by maximum likelihood on completed passes (reception point) and failed passes
                (initial ball direction only: their end point is where they were stopped). The expectation is a
                Gauss-Hermite / cubature sum over q's nodes; q is truncated to the pitch (V4_OUT_OF_PITCH,
                A-iteration 2; 'outside node = P 0' is a reported variant).
  factors       A-iteration 4: under the expectation the physical P is too LOW on average, so the v2 / v3 miscontrol
                hazard (which can only lower P) collapses (mu0 -> 0) and every factor is NOT_IDENTIFIED. v4 factors
                act on the log-odds of the physical P at each destination (V4_FACTOR_CHANNEL): P'(D) = logistic(
                logit P(D) + intercept + x(D) beta); there is no miscontrol hazard. The v3 channel ('hazard') and a
                passer-choice aggregator q P^g ('soft', hazard channel only) remain for the reproducible A-iteration
                log (--stage aiter); they are not used by the final models.
  lofted        playability of a lofted ball is team specific: w_T(z) = (1 - h_T) S_feet(z) + h_T S_head(z), with
                S_* the survival of measured first-contact heights of feet / header contacts (tracking + events)
                and the header propensities h_att, h_def learned in the likelihood (aerial contest; kept or dropped
                by the AIC rule of --stage iter, PLAY_FINAL).
  second ball   P(passing team recovers a loose lofted ball) learned in-fold from events (extra output; the pass
                label does not count second balls, diagnosis B).
  ablation      C_max: the same model with the v3 max over the screened v3 lattice (refit); prediction variants (no
                refit): plain expectation with outside nodes P = 0, max over q nodes, single destination at q's
                centre, max over trajectories.
Stages
  --stage diag      caches (next possession, flight tracking), diagnoses A / B, q fit -> step3v4_diagnostics.md
  --stage aiter     A-iterations: aggregation over destinations x factor channel, fixed physics and subset refits
  --timing N        build on N matches, time a likelihood evaluation per model, extrapolate the full runtime
  --stage iter      lofted iterations (full-data model B variants) -> iteration log in the diagnostics
  --stage avail     block D: pass-availability choice model from the passer's dynamic state (geometry + passer
                    state only) -> p_avail / executability per option (outputs/cache/step3v4_avail.parquet)
  --stage fit       everything else (resumable: finished fits kept in outputs/cache/step3v4_fits.pkl)
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import os
import pickle
import sys
import time
import warnings
from collections.abc import Iterator
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erfcx, log_ndtr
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
from analytics_cup.loaders import load_events, load_match  # noqa: E402
from analytics_cup.tracking import tracking_arrays  # noqa: E402
import step3v2_pass_success as v2  # noqa: E402
import step3v3_pass_success as v3  # noqa: E402

CACHE = OUTPUT_DIR / "cache"
LOG = OUTPUT_DIR / "step3v4_run.log"
DIAG_MD = OUTPUT_DIR / "step3v4_diagnostics.md"
FITS_PKL = CACHE / "step3v4_fits.pkl"
OUT, OUTC = OUTPUT_DIR, CACHE  # write locations of the fit-stage report (redirected by --debug-matches)
NEXT_PQ = CACHE / "step3v4_next_possession.parquet"
FLIGHT_PQ = CACHE / "step3v4_flight_players.parquet"
V3_SCREEN_PQ = CACHE / "step3v3_dest_screen.parquet"  # read only (C_max ablation)
KEY = ["match_id", "event_id"]
FPS = P.TRACKING_FPS.value
DT = P.V2_DT.value
EPS = 1e-6
CLIP = P.V2_PROB_CLIP.value
N_WORKERS = int(os.environ.get("STEP3V4_WORKERS", P.V4_N_WORKERS.value))
BOUNDS = {**P.V2_PHYS_BOUNDS.value, **P.V4_PHYS_BOUNDS.value}
PHYS_ALL = P.V4_PHYS_NAMES.value
PHYS_A = PHYS_ALL[:5]
START = {**{k: P.V2_PHYS_START.value[k] for k in PHYS_A}, **P.V4_PHYS_START.value}
LOG_SHIFT = {"t_react": 0.01}
LOGIT_E = P.V4_LOGIT_SHIFT.value
LOGIT_PARS = ("h_att", "h_def")
QN = ["kappa", "a_al", "a_pe", "b_T", "b_s", "b_h", "tau", "omega"]
REF = P.V3_SCREEN_REF.value
CLOSING = "dest_time_adv"  # selected in v3 by the rule V3_CLOSING_RULE (step3v3_closing_variants.csv)
RESTART_WORDS = ("throw_in", "corner", "goal_kick", "free_kick")


def mem_mb():
    """(current, peak) working set of this process in MB (Windows; NaN elsewhere)."""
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
        return c.WorkingSetSize / 2 ** 20, c.PeakWorkingSetSize / 2 ** 20
    except Exception:  # noqa: BLE001
        return float("nan"), float("nan")


def log(*a):
    cur, peak = mem_mb()
    msg = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[pid {os.getpid()} mem {cur:.0f}MB peak {peak:.0f}MB] " + \
        " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


v2.LOG = LOG
v2.log = log
v3.log = log


def md(text, mode="a"):
    with open(DIAG_MD, mode, encoding="utf-8") as fh:
        fh.write(text.rstrip() + "\n\n")


def tbl(df, nd=3):
    return "```\n" + df.round(nd).to_string() + "\n```"


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ============================================================================================ data caches
def next_possession(p):
    """Per base pass: the next player possession on the pitch after the pass frame (events), and the one after."""
    if NEXT_PQ.exists():
        d = pd.read_parquet(NEXT_PQ)
        if set(map(tuple, p[KEY].to_numpy())) <= set(map(tuple, d[KEY].to_numpy())):
            return d
    rows = []
    for mid in np.sort(p["match_id"].unique()):
        ev = load_events(int(mid))
        pp = ev[ev["event_type"] == "player_possession"].sort_values("frame_start")
        st = pp["frame_start"].to_numpy()
        evi = ev.set_index("event_id")
        for r in p[p["match_id"] == mid].itertuples(index=False):
            j = np.searchsorted(st, r.frame_end, side="right")
            row = {"match_id": mid, "event_id": r.event_id,
                   "gi_after": evi.at[r.event_id, "game_interruption_after"]}
            for tag, jj in [("n1", j), ("n2", j + 1)]:
                if jj < len(pp):
                    n = pp.iloc[jj]
                    row.update({f"{tag}_player": n["player_id"], f"{tag}_same_team": bool(n["team_id"] == r.team_id),
                                f"{tag}_is_target": bool(n["player_id"] == r.player_targeted_id),
                                f"{tag}_start": n["start_type"], f"{tag}_end": n["end_type"],
                                f"{tag}_frame": int(n["frame_start"]), f"{tag}_header": bool(n["is_header"]),
                                f"{tag}_x": n["x_start"], f"{tag}_y": n["y_start"]})
            rows.append(row)
    d = pd.DataFrame(rows)
    d["n1_lag"] = d["n1_frame"] - p.set_index(KEY).loc[list(map(tuple, d[KEY].to_numpy())), "frame_end"].to_numpy()
    d.to_parquet(NEXT_PQ, index=False)
    return d


def outcome_category(d):
    """Events taxonomy of what happened after the pass (successful: the targeted receiver received / touched it)."""
    st = d["n1_start"].astype(str)
    restart = st.str.contains("|".join(RESTART_WORDS))
    cat = np.select(
        [(d["succ"] == 1) & d["n1_is_target"].eq(True),
         (d["succ"] == 1) & d["n1_same_team"].eq(True),
         (d["succ"] == 1) & restart,
         d["succ"] == 1,
         restart & st.str.contains("free_kick"),
         restart,
         st.str.contains("interception") & ~d["n1_same_team"].eq(True),
         (st == "recovery") & ~d["n1_same_team"].eq(True),
         d["n1_same_team"].eq(True)],
        ["S_receiver_possession", "S_teammate_next", "S_then_restart", "S_opponent_next", "F_foul_restart",
         "F_out_of_play_restart", "F_clean_interception", "F_loose_opponent_recovers", "F_loose_own_team_recovers"],
        "F_other")
    return pd.Series(cat, index=d.index)


def _flight_match(args):
    mid, q = args
    ta = tracking_arrays(int(mid))
    pos = {pl["id"]: pl["player_role"]["acronym"] for pl in load_match(int(mid))["players"]}
    out = []
    for r in q.itertuples(index=False):
        fe = int(r.frame_end)
        f1 = min(fe + int(r.next_pp_lag_frames) + 10, len(ta.frame) - 1)
        fr = np.arange(fe, f1 + 1)
        xy = ta.xy[fr] * int(r.attack_sign)
        kk, jj = np.nonzero(~np.isnan(xy[..., 0]))
        pid = ta.player_ids[jj]
        out.append(pd.DataFrame({"match_id": np.int32(mid), "event_id": r.event_id, "k": kk.astype(np.int16),
                                 "player_id": pid.astype(np.int64), "x": xy[kk, jj, 0], "y": xy[kk, jj, 1],
                                 "is_att": ta.team_ids[jj] == r.team_id, "is_target": pid == r.player_targeted_id,
                                 "is_passer": pid == r.player_id,
                                 "is_gk": np.array([pos.get(x, "") == "GK" for x in pid])}))
    return pd.concat(out, ignore_index=True)


def flight_players(p, bf, sel_keys):
    """All tracked players during the ball flight (pass frame .. next possession + 1 s) of the selected passes."""
    if FLIGHT_PQ.exists():
        return pd.read_parquet(FLIGHT_PQ)
    q = sel_keys.merge(p[KEY + ["frame_end", "attack_sign", "team_id", "player_id", "player_targeted_id"]], on=KEY).merge(
        bf[KEY + ["next_pp_lag_frames"]], on=KEY)
    jobs = [(m, g) for m, g in q.groupby("match_id")]
    parts = v3.run_pool(_flight_match, jobs, N_WORKERS)
    fp = pd.concat(parts, ignore_index=True)
    fp.to_parquet(FLIGHT_PQ, index=False)
    return fp


def initial_direction(ex, bfr, min_travel=P.V4_DIR_MIN_TRAVEL_M.value):
    """Initial ball direction per executed pass: first tracked frame >= min_travel from the pass point, before the next
    possession. Returns DataFrame KEY + theta_dir, d_dir, k_dir (NaN when the ball never got that far)."""
    b = bfr.merge(ex[KEY + ["bx", "by"]], on=KEY)
    b = b[(b["k"] > 0) & b["x"].notna()]
    b["dd"] = np.hypot(b["x"] - b["bx"], b["y"] - b["by"])
    nl = pd.read_parquet(CACHE / "step3v2_ball_flight.parquet")[KEY + ["next_pp_lag_frames"]]
    b = b.merge(nl, on=KEY)
    b = b[(b["dd"] >= min_travel) & (b["k"] < b["next_pp_lag_frames"])]
    f = b.sort_values(KEY + ["k"]).groupby(KEY, as_index=False).head(1)
    f["theta_dir"] = np.arctan2(f["y"] - f["by"], f["x"] - f["bx"])
    return ex[KEY].merge(f[KEY + ["theta_dir", "dd", "k"]].rename(columns={"dd": "d_dir", "k": "k_dir"}), on=KEY,
                         how="left")


# ============================================================================================ destination model q
def q_axes(x, y, vx, vy, bx, by):
    sp = np.hypot(vx, vy)
    db = np.maximum(np.hypot(bx - x, by - y), EPS)
    mv = sp > P.V4_Q_FRAME_MIN_SPEED.value
    ux = np.where(mv, vx / np.maximum(sp, EPS), (bx - x) / db)
    uy = np.where(mv, vy / np.maximum(sp, EPS), (by - y) / db)
    return ux, uy, sp


def q_centre(x, y, vx, vy, bx, by, kappa, t0, vb):
    T = t0 + np.hypot(x - bx, y - by) / vb
    res = np.inf
    for _ in range(P.V4_Q_CENTRE_ITERS.value):
        cx, cy = x + kappa * vx * T, y + kappa * vy * T
        Tn = t0 + np.hypot(cx - bx, cy - by) / vb
        res = float(np.max(np.abs(Tn - T))) if len(T) else 0.0
        T = Tn
    return x + kappa * vx * T, y + kappa * vy * T, T, res


def q_scales(th, T, sp, hdr):
    ls = th["b_T"] * np.log(np.maximum(T, EPS)) + th["b_s"] * sp + th["b_h"] * hdr
    return np.exp(th["a_al"] + ls), np.exp(th["a_pe"] + ls), float(np.exp(th["tau"])), \
        float(1 / (1 + np.exp(-th["omega"])))


def q_inputs(frame):
    return {"x": frame["x"].to_numpy(float), "y": frame["y"].to_numpy(float),
            "vx": np.nan_to_num(frame["vx"].to_numpy(float)), "vy": np.nan_to_num(frame["vy"].to_numpy(float)),
            "bx": frame["bx"].to_numpy(float), "by": frame["by"].to_numpy(float),
            "hdr": frame["is_header"].to_numpy(float)}


def q_geometry(th, F, flight):
    t0, vb = flight
    cx, cy, T, res = q_centre(F["x"], F["y"], F["vx"], F["vy"], F["bx"], F["by"], th["kappa"], t0, vb)
    ux, uy, sp = q_axes(F["x"], F["y"], F["vx"], F["vy"], F["bx"], F["by"])
    sa, sp_, k, w = q_scales(th, T, sp, F["hdr"])
    return cx, cy, T, ux, uy, sa, sp_, k, w


def q_logpdf_point(th, F, flight, Yx, Yy):
    cx, cy, T, ux, uy, sa, sp_, k, w = q_geometry(th, F, flight)
    ex, ey = Yx - cx, Yy - cy
    ea, ep = ex * ux + ey * uy, -ex * uy + ey * ux
    l1 = -0.5 * ((ea / sa) ** 2 + (ep / sp_) ** 2) - np.log(2 * np.pi * sa * sp_)
    l2 = -0.5 * ((ea / (k * sa)) ** 2 + (ep / (k * sp_)) ** 2) - np.log(2 * np.pi * k * k * sa * sp_)
    return np.logaddexp(np.log1p(-w) + l1, np.log(w) + l2)


def _log_angular_gauss(theta, mx, my, s11, s12, s22):
    """log density of the angle of a bivariate normal N((mx, my), [[s11, s12], [s12, s22]]) seen from the origin
    (projected normal; exact, stable for far means)."""
    det = np.maximum(s11 * s22 - s12 ** 2, 1e-12)
    i11, i12, i22 = s22 / det, -s12 / det, s11 / det
    c, s = np.cos(theta), np.sin(theta)
    A = i11 * c * c + 2 * i12 * c * s + i22 * s * s
    B = i11 * c * mx + i12 * (c * my + s * mx) + i22 * s * my
    C = i11 * mx * mx + 2 * i12 * mx * my + i22 * my * my
    z = B / np.sqrt(A)
    base = -np.log(2 * np.pi) - 0.5 * np.log(det) - np.log(A)
    big = z > 5
    zs = np.where(big, 5.0, z)
    small_part = -0.5 * C + np.log1p(zs * np.sqrt(np.pi / 2) * erfcx(-zs / np.sqrt(2)))
    zb = np.where(big, z, 6.0)
    lzr = np.log(zb) + log_ndtr(zb) + 0.5 * np.log(2 * np.pi)  # log(z Phi(z) / phi(z)) - z^2 / 2
    big_part = -0.5 * np.maximum(C - zb * zb, 0) + lzr + np.log1p(np.exp(-(lzr + 0.5 * zb * zb)))
    return base + np.where(big, big_part, small_part)


def dir_noise_sd(dn, d):
    return dn / np.maximum(d, EPS)


def q_logpdf_direction(th, F, flight, theta, d_dir, dn):
    """log density of the initial ball direction under q (+ direction-measurement noise as isotropic variance)."""
    cx, cy, T, ux, uy, sa, sp_, k, w = q_geometry(th, F, flight)
    mx, my = cx - F["bx"], cy - F["by"]
    r = np.hypot(mx, my)
    sm2 = (dir_noise_sd(dn, d_dir) * np.maximum(r, EPS)) ** 2
    out = []
    for kk in (1.0, k):
        a2, p2 = (kk * sa) ** 2, (kk * sp_) ** 2
        s11 = a2 * ux * ux + p2 * uy * uy + sm2
        s22 = a2 * uy * uy + p2 * ux * ux + sm2
        s12 = (a2 - p2) * ux * uy
        out.append(_log_angular_gauss(theta, mx, my, s11, s12, s22))
    return np.logaddexp(np.log1p(-w) + out[0], np.log(w) + out[1])


def fit_dir_noise(dd):
    """sd(angle) = eps / d (positional noise eps at the direction frame, d = distance travelled), closed-form MLE on
    completed passes: initial direction vs direction to the reception point."""
    r, d = dd["res"].to_numpy(), dd["d_dir"].to_numpy()
    return float(np.sqrt(np.mean((r * d) ** 2)))


def q_vec(th):
    return np.array([th[k] for k in QN], float)


def q_dict(v):
    return dict(zip(QN, map(float, v)))


Q_START = dict(kappa=0.8, a_al=-0.5, a_pe=-0.5, b_T=1.0, b_s=0.1, b_h=0.0, tau=1.0, omega=-1.5)


def q_fit(Fc, Yc, Ff, thf, df, flight, dn, use_failed=True, start=None):
    """Maximum likelihood of q on completed points (+ failed initial directions)."""
    b = P.V4_Q_BOUNDS.value
    bounds = [b[k] for k in QN]
    nc = len(Yc[0])
    nf = len(thf) if use_failed else 0

    def nll(v):
        th = q_dict(v)
        ll = q_logpdf_point(th, Fc, flight, *Yc).sum()
        if nf:
            ll += q_logpdf_direction(th, Ff, flight, thf, df, dn).sum()
        return -ll / (nc + nf)
    v0 = q_vec(start or Q_START)
    r = minimize(nll, v0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    th = q_dict(r.x)
    at_b = [k for k, (lo, hi) in zip(QN, bounds) if abs(th[k] - lo) <= 0.01 * max(abs(lo), 1e-3) or
            abs(th[k] - hi) <= 0.01 * max(abs(hi), 1e-3)]
    return th, {"nll_mean": float(r.fun), "n_points": nc, "n_dirs": nf, "converged": bool(r.success),
                "nit": int(r.nit), "at_bound": at_b}


def q_frames(ex, rc, dirs, traj):
    """Completed (with reception point) and failed (with initial direction) executed passes of one trajectory class."""
    e = ex[ex["traj_obs"] == traj]
    c = e[e["succ"] == 1].merge(rc[KEY + ["x_rec_event", "y_rec_event"]], on=KEY)
    f = e[e["succ"] == 0].merge(dirs, on=KEY)
    f = f[f["theta_dir"].notna()]
    return c, f


def q_fit_traj(ex, rc, dirs, ballp, dn, use_failed=True):
    out = {}
    for traj in ["ground", "lofted"]:
        c, f = q_frames(ex, rc, dirs, traj)
        th, info = q_fit(q_inputs(c), (c["x_rec_event"].to_numpy(), c["y_rec_event"].to_numpy()), q_inputs(f),
                         f["theta_dir"].to_numpy(), f["d_dir"].to_numpy(), ballp["flight"][traj], dn, use_failed)
        out[traj] = {"theta": th, "info": info}
    return out


def gh_nodes(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    a, b = np.meshgrid(x, x, indexing="ij")
    ww = np.outer(w, w)
    return a.ravel(), b.ravel(), ww.ravel()


def tail_nodes(rule):
    if rule == "cubature4":
        r = np.sqrt(2.0)
        return np.array([r, -r, 0, 0]), np.array([0, 0, r, -r]), np.full(4, 0.25)
    return gh_nodes(int(rule))


def q_nodes(frame, qth, ballp, trajs, core=P.V4_Q_CORE_NODES.value, tail=P.V4_Q_TAIL_NODES.value, centres=None,
            q_scale=None):
    """Destination nodes per option and trajectory: dict of arrays (opt = position in frame, traj, tx, ty, T, w,
    inside, comp, is_feet = False). Weights sum to 1 per option and trajectory. centres (trajectory -> (cx, cy, T) per
    row) replaces the q centre and its flight time (aim options); q_scale multiplies the q scales per row."""
    F = q_inputs(frame)
    L, W = frame["pitch_L"].to_numpy(), frame["pitch_W"].to_numpy()
    ca, cb, cw = gh_nodes(core)
    ta, tb, tw = tail_nodes(tail)
    out = []
    n = len(frame)
    for tr in trajs:
        th = qth[tr]
        t0, vb = ballp["flight"][tr]
        cx, cy, T, ux, uy, sa, sp_, k, wt = q_geometry(th, F, (t0, vb))
        if centres is not None:
            cx, cy, T = centres[tr]
            sa, sp_, k, wt = q_scales(th, T, np.hypot(F["vx"], F["vy"]), F["hdr"])
        if q_scale is not None:
            sa, sp_ = sa * q_scale, sp_ * q_scale
        for comp, (na, nb, nw, scale, wc) in enumerate([(ca, cb, cw, 1.0, 1 - wt), (ta, tb, tw, k, wt)]):
            m = len(na)
            opt = np.repeat(np.arange(n), m)
            A = np.tile(na, n) * scale * sa[opt]
            B = np.tile(nb, n) * scale * sp_[opt]
            Dx = cx[opt] + A * ux[opt] - B * uy[opt]
            Dy = cy[opt] + A * uy[opt] + B * ux[opt]
            out.append(dict(opt=opt, traj=np.full(len(opt), 1 if tr == "lofted" else 0, np.int8), tx=Dx, ty=Dy,
                            T=t0 + np.hypot(Dx - F["bx"][opt], Dy - F["by"][opt]) / vb, w=np.tile(nw, n) * wc,
                            inside=(np.abs(Dx) <= L[opt] / 2) & (np.abs(Dy) <= W[opt] / 2),
                            comp=np.full(len(opt), comp, np.int8), is_feet=np.zeros(len(opt), bool)))
    d = {k: np.concatenate([r[k] for r in out]) for k in out[0]}
    o = np.lexsort((d["traj"], d["opt"]))
    return {k: v[o] for k, v in d.items()}


def q_summary(frame, qth, ballp, traj):
    """centre (= mode and mean of q), T at the centre, RMS radius and entropy of q per option."""
    F = q_inputs(frame)
    cx, cy, T, ux, uy, sa, sp_, k, w = q_geometry(qth[traj], F, ballp["flight"][traj])
    rms = np.sqrt(((1 - w) + w * k * k) * (sa ** 2 + sp_ ** 2))
    # differential entropy of the mixture by the node approximation (-E log q at the nodes)
    nd = q_nodes(frame, qth, ballp, [traj])
    lq = q_logpdf_point(qth[traj], {kk: v[nd["opt"]] for kk, v in F.items()}, ballp["flight"][traj], nd["tx"], nd["ty"])
    ent = -np.bincount(nd["opt"], weights=nd["w"] * lq, minlength=len(frame))
    return cx, cy, T, rms, ent


# ============================================================================================ playability tables
def survival_table(z):
    qs = P.V3_PLAY_Z_QUANTILES.value
    zq = np.quantile(z, qs)
    zq[0] = 0.0
    zq = np.maximum.accumulate(zq + np.arange(len(zq)) * 1e-9)
    return zq.astype(np.float32), (1 - qs).astype(np.float32)


def contact_heights(ex, bf, nxt):
    """First-contact height (tracked ball z at the start of the next possession) of lofted passes, split by whether
    the next player in possession played a header (events)."""
    d = ex[KEY + ["traj_obs"]].merge(bf[KEY + ["z_at_next_pp"]], on=KEY).merge(nxt[KEY + ["n1_header"]], on=KEY)
    d = d[(d["traj_obs"] == "lofted") & d["z_at_next_pp"].notna() & d["n1_header"].notna()].copy()
    d["n1_header"] = d["n1_header"].astype(bool)
    return d


def play_tables(ex, bf, nxt):
    d = contact_heights(ex, bf, nxt)
    hd = d["n1_header"].astype(bool)
    zh, zf, za = d.loc[hd, "z_at_next_pp"].to_numpy(), d.loc[~hd, "z_at_next_pp"].to_numpy(), d["z_at_next_pp"].to_numpy()
    return {"feet": survival_table(zf), "head": survival_table(zh), "all": survival_table(za),
            "n_feet": len(zf), "n_head": len(zh), "z_play": float(np.median(zh))}


# ============================================================================================ diagnostics (pre-fit)
def metric_row(g, cols):
    out = {"n": len(g), "success_rate": g["succ"].mean()}
    for nm, c in cols.items():
        gg = g[g[c].notna()]
        if len(gg) >= 30 and 0 < gg["succ"].mean() < 1:
            m = v3.metrics(gg[c].to_numpy(), gg["succ"].to_numpy())
            out.update({f"{nm}_mean_p": m["mean_p"], f"{nm}_auc": m["auc"], f"{nm}_ece": m["ece_10"],
                        f"{nm}_slope": m["cal_slope"]})
    return out


def descent_point(bfr, keys, z_play):
    """Tracked point where the descending lofted ball crosses z_play (after its apex), interpolated."""
    b = bfr.merge(keys, on=KEY).sort_values(KEY + ["k"])
    rows = []
    for (mid, eid), g in b.groupby(KEY, sort=False):
        z = g["z"].to_numpy()
        if not np.isfinite(z).any():
            continue
        ka = int(np.nanargmax(z))
        after = np.flatnonzero((np.arange(len(z)) > ka) & (z <= z_play))
        if not len(after):
            continue
        j = after[0]
        x, y, k = g["x"].to_numpy(), g["y"].to_numpy(), g["k"].to_numpy()
        if j > 0 and np.isfinite(z[j - 1]) and z[j - 1] > z_play:
            f = (z[j - 1] - z_play) / (z[j - 1] - z[j])
            rows.append((mid, eid, x[j - 1] + f * (x[j] - x[j - 1]), y[j - 1] + f * (y[j] - y[j - 1]),
                         k[j - 1] + f, float(z[ka]), k[ka]))
        else:
            rows.append((mid, eid, x[j], y[j], float(k[j]), float(z[ka]), k[ka]))
    return pd.DataFrame(rows, columns=KEY + ["land_x", "land_y", "k_play", "apex_z", "k_apex"])


def lofted_types(L, p, matches):
    p = p.loc[:, ~p.columns.duplicated()]
    pos = {}
    for mid in matches:
        for pl_ in load_match(int(mid))["players"]:
            pos[(mid, pl_["id"])] = pl_["player_role"]["acronym"]
    L = L.merge(p[KEY + ["player_id", "passer_x", "passer_y"]].rename(columns={"player_id": "passer_id"}), on=KEY,
                how="left")
    L["passer_gk"] = [pos.get((m_, q_), "") == "GK" for m_, q_ in zip(L["match_id"], L["passer_id"])]
    lx = L["land_x"].fillna(L["x_rec_event"])
    ly = L["land_y"].fillna(L["y_rec_event"])
    box, rules = P.V4_BOX.value, P.V4_LOFT_TYPE_RULES.value
    in_box = (lx >= L["pitch_L"] / 2 - box["depth"]) & (ly.abs() <= box["half_width"])
    L["type"] = np.select(
        [L["passer_gk"], L["is_header"] == 1, (L["passer_y"].abs() > box["half_width"]) & in_box,
         (L["passer_x"] < -L["pitch_L"] / 6) & (L["dist"] >= rules["long_ball_min_m"]),
         (ly - L["passer_y"]).abs() >= L["pitch_W"] * rules["switch_dy_frac"]],
        ["goalkeeper distribution", "flick-on / passer header", "cross into the box", "long ball from own third",
         "long switch"], "other lofted")

    def third(xx, LL):
        return np.select([xx < -LL / 6, xx > LL / 6], ["own", "final"], "middle")
    L["passer_third"] = third(L["passer_x"], L["pitch_L"])
    L["landing_third"] = np.where(lx.notna(), third(lx.fillna(0), L["pitch_L"]), "unknown")
    L["tband"] = pd.cut(L["dist"], P.V2_TABLE_BANDS.value, labels=P.V2_TABLE_BAND_LABELS.value, right=False).astype(str)
    return L


def diag_stage(args):
    t_start = time.time()
    log("==== step3v4 DIAG start")
    p, PA, o, ballp, bf, cls, btab, bd = v3.prepare()
    ex = o[o["is_receiver"]].reset_index(drop=True)
    rc = pd.read_parquet(CACHE / "step2_receptions.parquet")
    bfr = pd.read_parquet(CACHE / "step3v2_ball_frames.parquet")
    nxt = next_possession(p)
    v3d = pd.read_parquet(CACHE / "step3v3_pass_diag.parquet")
    exd = ex.merge(nxt, on=KEY, how="left")
    exd["cat"] = outcome_category(exd)
    flight = ballp["flight"]
    matches = np.sort(ex["match_id"].unique())
    md("# Step 3 v4: diagnostics\n\nWritten by `pipeline/step3v4_pass_success.py --stage diag` BEFORE any v4 fit. "
       "All numbers are measured from the files named next to them. The lofted-iteration log (`--stage iter`) and "
       "the final section (`--stage fit`) are appended below.\n\n"
       "Go/no-go (fixed before looking, unchanged): out of fold on the 14,729 passes with SkillCorner "
       "`xpass_completion`, ECE(10) <= 0.03, calibration slope in [0.8, 1.2], AUC >= SkillCorner - 0.05 (bad if < "
       "SkillCorner - 0.10 or < 0.70). v3: AUC 0.8915 / ECE 0.0107 / slope 1.000; v2: 0.8863 / 0.0105 / 1.017.\n\n"
       "Targets of this iteration (declared before looking): (A) median distance expected destination -> real "
       "reception on completed passes <= 1.54 m (v2; v3 2.92 m); 0-10 m calibration slope in [0.9, 1.1] (v3 0.865, "
       "v2 0.963); (B) lofted miscontrol coefficient not at its bound, lofted-slice AUC / ECE / slope vs v3 "
       "(0.691 / 0.112 / 0.507); passer-header slice ECE vs v3 (0.073) and v2 (0.047).\n\n"
       "Decision rules declared now (before fitting v4): (i) the v4 model is the q-expectation; max variants (over "
       "q nodes, over the v3 lattice) are reported ablations, never selected after the fact. (ii) The expected "
       "destination is the q-weighted mean of q's nodes; the mode (= q's centre) and the destination given success "
       "(P-weighted) are reported, the target is judged on the expected destination. (iii) q: failed passes enter "
       "through their initial ball direction (V4_Q_FAILED_INFO); the completed-only fit is a reported variant. "
       "(iv) Lofted iterations (`--stage iter`, model B on the full data): a structural change is kept if it improves "
       "the total log-likelihood by more than 2 per added parameter (AIC) and adds no parameter at a bound; every "
       "iteration is reported. (v) A parameter within 1% of a bound is AT_BOUND (misspecification, bounds unchanged); "
       "conditional-profile SE > 0.5 in log space is NOT_IDENTIFIED (v3 rules).", mode="w")

    # ------------------------------------------------------------ A1 offsets of the real reception
    c = ex[ex["succ"] == 1].merge(rc[KEY + ["x_rec_event", "y_rec_event"]], on=KEY)
    c = c[c["traj_obs"].isin(["ground", "lofted"])].reset_index(drop=True)
    F = q_inputs(c)
    lo = (c["traj_obs"] == "lofted").to_numpy()
    t0 = np.where(lo, flight["lofted"][0], flight["ground"][0])
    vb = np.where(lo, flight["lofted"][1], flight["ground"][1])
    Yx, Yy = c["x_rec_event"].to_numpy(), c["y_rec_event"].to_numpy()
    T = t0 + np.hypot(Yx - F["bx"], Yy - F["by"]) / vb
    ux, uy, sp = q_axes(F["x"], F["y"], F["vx"], F["vy"], F["bx"], F["by"])
    rx, ry = Yx - (F["x"] + F["vx"] * T), Yy - (F["y"] + F["vy"] * T)
    ex_, ey_ = Yx - F["x"], Yy - F["y"]
    dbx, dby = F["bx"] - F["x"], F["by"] - F["y"]
    nb = np.maximum(np.hypot(dbx, dby), EPS)
    cosang = -(F["vx"] * dbx + F["vy"] * dby) / np.maximum(sp * nb, EPS)  # > 0: running away from the ball
    off = pd.DataFrame({"T": T, "sp": sp, "traj": c["traj_obs"].to_numpy(), "header": c["is_header"].to_numpy(),
                        "dist": c["dist"].to_numpy(), "err_feet": np.hypot(ex_, ey_), "err_cv": np.hypot(rx, ry),
                        "res_along": rx * ux + ry * uy, "res_perp": -rx * uy + ry * ux,
                        "res_toward_ball": (rx * dbx + ry * dby) / nb,
                        "along_ratio": np.where(sp > 0.5, (ex_ * ux + ey_ * uy) / np.maximum(sp * T, EPS), np.nan),
                        "angle": np.where(sp > 0.5, np.select([cosang < -0.5, cosang > 0.5],
                                                              ["toward_ball", "away_from_ball"], "lateral"), "still")})

    def osum(g, by, lv):
        return {"by": by, "level": str(lv), "n": len(g), "err_feet_med": g["err_feet"].median(),
                "err_constvel_med": g["err_cv"].median(), "err_constvel_p90": g["err_cv"].quantile(.9),
                "along_ratio_med": g["along_ratio"].median(), "res_along_med": g["res_along"].median(),
                "res_along_sd": g["res_along"].std(), "res_perp_med": g["res_perp"].median(),
                "res_perp_sd": g["res_perp"].std(), "res_toward_ball_med": g["res_toward_ball"].median(),
                "kurt_along": g["res_along"].kurt(), "kurt_perp": g["res_perp"].kurt()}
    rows = [osum(off, "all", "all")]
    for by, key, bins in [("flight time T (s)", "T", [0, 0.75, 1, 1.25, 1.5, 2, 3, 10]),
                          ("receiver speed (m/s)", "sp", [-0.1, 1, 2, 4, 6, 20]),
                          ("pass distance (m)", "dist", [0, 10, 20, 30, 200])]:
        for lv, g in off.groupby(pd.cut(off[key], bins), observed=True):
            rows.append(osum(g, by, lv))
    for by, key in [("receiver motion vs ball", "angle"), ("trajectory", "traj"), ("passer header", "header")]:
        for lv, g in off.groupby(key):
            rows.append(osum(g, by, lv))
    otab = pd.DataFrame(rows)
    otab.to_csv(OUTPUT_DIR / "step3v4_diag_offsets.csv", index=False)
    hist = np.histogram(off.loc[(off["sp"] > 2) & (off["T"] > 1.2), "along_ratio"].clip(-1, 2.5), bins=14,
                        range=(-1, 2.5))
    log("A1 offsets\n" + otab.round(3).to_string())

    # ------------------------------------------------------------ A2 failed passes: end point and initial direction
    dirs = initial_direction(ex, bfr)
    last = bfr.sort_values(KEY + ["k"]).groupby(KEY, as_index=False).tail(1)[KEY + ["x", "y"]].rename(
        columns={"x": "end_x", "y": "end_y"})
    e2 = ex.merge(dirs, on=KEY, how="left").merge(last, on=KEY, how="left").merge(
        rc[KEY + ["x_rec_event", "y_rec_event"]], on=KEY, how="left")
    e2 = e2[e2["traj_obs"].isin(["ground", "lofted"])].reset_index(drop=True)
    F2 = q_inputs(e2)
    kap = 0.84  # descriptive only (v3 diagnosis along-ratio); the fitted kappa is reported in A3
    for tr in ["ground", "lofted"]:
        m = (e2["traj_obs"] == tr).to_numpy()
        cx, cy, _, _ = q_centre(F2["x"][m], F2["y"][m], F2["vx"][m], F2["vy"][m], F2["bx"][m], F2["by"][m], kap,
                                *flight[tr])
        e2.loc[m, "cv_x"], e2.loc[m, "cv_y"] = cx, cy
    ang_c = np.arctan2(e2["cv_y"] - e2["by"], e2["cv_x"] - e2["bx"])
    e2["dir_res_deg"] = np.degrees(np.abs(wrap(e2["theta_dir"] - ang_c)))
    dcv = np.maximum(np.hypot(e2["cv_x"] - e2["bx"], e2["cv_y"] - e2["by"]), EPS)
    xe = np.where(e2["succ"] == 1, e2["x_rec_event"], e2["end_x"])
    ye = np.where(e2["succ"] == 1, e2["y_rec_event"], e2["end_y"])
    e2["end_ratio"] = ((xe - e2["bx"]) * (e2["cv_x"] - e2["bx"]) + (ye - e2["by"]) * (e2["cv_y"] - e2["by"])) / dcv ** 2
    e2["end_off_m"] = np.hypot(xe - e2["cv_x"], ye - e2["cv_y"])
    a2 = []
    for (tr, s), g in e2.groupby(["traj_obs", "succ"]):
        a2.append({"trajectory": tr, "outcome": "completed" if s == 1 else "failed", "n": len(g),
                   "share_with_direction": g["theta_dir"].notna().mean(),
                   "dir_res_deg_med": g["dir_res_deg"].median(), "dir_res_deg_p75": g["dir_res_deg"].quantile(.75),
                   "dir_res_deg_p90": g["dir_res_deg"].quantile(.9),
                   "end_point": "reception (event)" if s == 1 else "ball at next possession (tracking)",
                   "end_off_from_cv_med_m": g["end_off_m"].median(),
                   "end_along_ratio_med": g["end_ratio"].median(), "share_end_before_0.9_cv": (g["end_ratio"] < 0.9).mean()})
    a2 = pd.DataFrame(a2)
    cc = e2[(e2["succ"] == 1) & e2["theta_dir"].notna()].copy()
    cc["res"] = wrap(cc["theta_dir"] - np.arctan2(cc["y_rec_event"] - cc["by"], cc["x_rec_event"] - cc["bx"]))
    dn = fit_dir_noise(cc)
    a2.to_csv(OUTPUT_DIR / "step3v4_diag_failed_endpoints.csv", index=False)
    log("A2 failed endpoints\n" + a2.round(3).to_string(), "dir noise eps", dn)

    # ------------------------------------------------------------ A3 q fits: completed-only vs + failed directions, OOF
    fold_of = v2.make_folds(matches, P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    ex["fold"] = ex["match_id"].map(fold_of)
    qrows, oof_rows, errs = [], [], []
    q_full = {}
    for uf in [True, False]:
        qf = q_fit_traj(ex, rc, dirs, ballp, dn, use_failed=uf)
        q_full[uf] = qf
        for tr, r in qf.items():
            qrows.append({"fit": "completed + failed directions" if uf else "completed only", "trajectory": tr,
                          **r["theta"], **{k: v for k, v in r["info"].items() if k != "at_bound"},
                          "at_bound": ";".join(r["info"]["at_bound"])})
    for f in range(P.V2_N_FOLDS.value):
        tr_, te_ = ex[ex["fold"] != f], ex[ex["fold"] == f]
        dn_f = fit_dir_noise(cc[cc["match_id"].isin(tr_["match_id"].unique())])
        for uf in [True, False]:
            qf = q_fit_traj(tr_, rc, dirs, ballp, dn_f, use_failed=uf)
            nm = "completed + failed directions" if uf else "completed only"
            for tr in ["ground", "lofted"]:
                cte, fte = q_frames(te_, rc, dirs, tr)
                lp = q_logpdf_point(qf[tr]["theta"], q_inputs(cte), flight[tr], cte["x_rec_event"].to_numpy(),
                                    cte["y_rec_event"].to_numpy())
                ld = q_logpdf_direction(qf[tr]["theta"], q_inputs(fte), flight[tr], fte["theta_dir"].to_numpy(),
                                        fte["d_dir"].to_numpy(), dn_f)
                cx, cy = q_geometry(qf[tr]["theta"], q_inputs(cte), flight[tr])[:2]
                err = np.hypot(cx - cte["x_rec_event"].to_numpy(), cy - cte["y_rec_event"].to_numpy())
                oof_rows.append({"fit": nm, "fold": f, "trajectory": tr, "n_completed": len(cte),
                                 "n_failed_dir": len(fte), "oof_logscore_point_mean": lp.mean(),
                                 "oof_logscore_dir_mean": ld.mean(), "centre_err_med_m": np.median(err)})
                errs.append(pd.DataFrame({"fit": nm, "traj": tr, "dist": cte["dist"].to_numpy(), "err": err,
                                          "err_feet": np.hypot(cte["x"] - cte["x_rec_event"],
                                                               cte["y"] - cte["y_rec_event"]).to_numpy()}))
    qtab, oof = pd.DataFrame(qrows), pd.DataFrame(oof_rows)
    oofs = oof.groupby(["fit", "trajectory"]).apply(lambda g: pd.Series({
        "n_completed": g["n_completed"].sum(), "n_failed_dir": g["n_failed_dir"].sum(),
        "oof_logscore_point": (g["oof_logscore_point_mean"] * g["n_completed"]).sum() / g["n_completed"].sum(),
        "oof_logscore_dir": (g["oof_logscore_dir_mean"] * g["n_failed_dir"]).sum() / max(g["n_failed_dir"].sum(), 1)}),
        include_groups=False).reset_index()
    qtab.to_csv(OUTPUT_DIR / "step3v4_q_params_diag.csv", index=False)
    oof.to_csv(OUTPUT_DIR / "step3v4_q_oof.csv", index=False)
    ee = pd.concat(errs, ignore_index=True)
    ee["band"] = pd.cut(ee["dist"], P.V2_TABLE_BANDS.value, labels=P.V2_TABLE_BAND_LABELS.value, right=False).astype(str)
    dcheck = pd.concat([ee.assign(band="all"), ee.assign(band="traj=" + ee["traj"]), ee]).groupby(["fit", "band"]).agg(
        n=("err", "size"), q_centre_oof_med_m=("err", "median"), q_centre_oof_p90_m=("err", lambda s: s.quantile(.9)),
        feet_med_m=("err_feet", "median")).reset_index()
    v3dc = pd.read_csv(OUTPUT_DIR / "step3v3_destination_check.csv").set_index("band")
    dcheck["v3_chosen_oof_med_m"] = dcheck["band"].map(
        lambda b: v3dc["chosen_oof_median_err_m"].get(b.replace("traj=", "traj_obs="), np.nan))
    dcheck.to_csv(OUTPUT_DIR / "step3v4_diag_q_destination.csv", index=False)
    log("A3 q fits\n" + qtab.round(3).to_string() + "\n" + oofs.round(4).to_string() + "\n" + dcheck.round(3).to_string())
    md("## A. Intended destination\n\n"
       f"**A1. Where completed passes are received** relative to the receiver at the pass frame "
       f"(`step3v4_diag_offsets.csv`; {len(off)} completed passes with an event reception location; T = ball "
       "flight time to the reception point from the v2 flight lines; constant-velocity point p + v T; residuals in the "
       "receiver's velocity frame, `res_toward_ball` > 0 = closer to the ball than the constant-velocity point; "
       "`along_ratio` = displacement along the velocity / (speed x T), receivers faster than 0.5 m/s; kurt = excess "
       "kurtosis):\n\n" + tbl(otab.set_index(["by", "level"]), 3) + "\n\nHistogram of along_ratio (receivers > 2 m/s, "
       f"T > 1.2 s), bins of 0.25 from -1 to 2.5: {hist[0].tolist()}.\n\n"
       "**A2. Failed passes: end point and initial direction** (`step3v4_diag_failed_endpoints.csv`). End point of a "
       "failed pass = tracked ball at the start of the next possession; initial direction = tracked ball at the "
       f"first frame >= {P.V4_DIR_MIN_TRAVEL_M.value} m from the pass point and before the next possession; residuals "
       f"against the constant-velocity point with kappa = {kap} (descriptive; `end_along_ratio` = projection of the "
       "end point on the ball -> constant-velocity-point line, 1 = as far as that point):\n\n"
       + tbl(a2.set_index(["trajectory", "outcome"]), 3)
       + f"\n\nDirection-measurement noise (completed passes, initial direction vs direction to the reception "
       f"point, n = {len(cc)}): sd(angle) = eps / d with eps = {dn:.3f} m (MLE).\n\n"
       "**A3. Destination model q** (V4_Q_FORM), maximum likelihood per trajectory "
       "(`step3v4_q_params_diag.csv`, full data; n_dirs = failed passes entering through their direction):\n\n"
       + tbl(qtab.set_index(["fit", "trajectory"]), 3) + "\n\nOut of fold (5 grouped folds, q and eps refitted "
       "in-fold; `step3v4_q_oof.csv`): mean log score of the test reception points and of the test failed-pass "
       "directions:\n\n" + tbl(oofs.set_index(["fit", "trajectory"]), 4)
       + "\n\nOOF distance from q's centre (= its mean and mode) to the real reception, completed passes "
       "(`step3v4_diag_q_destination.csv`; v3 = its OOF chosen destination):\n\n"
       + tbl(dcheck.set_index(["fit", "band"]), 3))

    # ------------------------------------------------------------ B lofted
    pl = play_tables(ex, bf, nxt)
    zh = contact_heights(ex, bf, nxt)
    zrows = []
    for nm, g in [("header (next player headed it)", zh[zh["n1_header"].astype(bool)]),
                  ("feet / body (no header)", zh[~zh["n1_header"].astype(bool)]), ("all", zh)]:
        zrows.append({"contact": nm, "n": len(g), **{f"q{int(q * 100)}": g["z_at_next_pp"].quantile(q)
                                                      for q in [.1, .25, .5, .75, .9, .95, .99]}})
    ztab = pd.DataFrame(zrows)
    wz = pd.DataFrame({"z_m": [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5]})
    for nm in ["feet", "head", "all"]:
        wz[f"S_{nm}"] = np.interp(wz["z_m"], *pl[nm])
    ztab.to_csv(OUTPUT_DIR / "step3v4_diag_contact_z.csv", index=False)
    pd.concat([pd.DataFrame({"table": nm, "z_m": pl[nm][0], "w": pl[nm][1]}) for nm in ["feet", "head", "all"]]).to_csv(
        OUTPUT_DIR / "step3v4_playability.csv", index=False)
    z_play = pl["z_play"]

    L = exd[exd["traj_obs"] == "lofted"].merge(v3d[KEY + ["C_p_cal", "sc"]], on=KEY, how="left").reset_index(drop=True)
    tax = pd.crosstab(exd["cat"], exd["traj_obs"]).drop(columns=["unknown"], errors="ignore")
    tax_h = pd.crosstab(L["cat"], L["n1_header"].eq(True)).rename(
        columns={False: "lofted_next_not_header", True: "lofted_next_header"})
    tax = tax.join(tax_h, how="left")
    v3cat = L.groupby("cat").agg(n=("succ", "size"), v3_p_cal=("C_p_cal", "mean"), sc_xpass=("sc", "mean"),
                                 dist_med=("dist", "median"))
    tax.to_csv(OUTPUT_DIR / "step3v4_diag_outcomes.csv")
    dp = descent_point(bfr, L[KEY], z_play)
    fp = flight_players(p, bf, ex.loc[(ex["traj_obs"] == "lofted") | (ex["succ"] == 0), KEY])
    fpl = fp.merge(dp[KEY + ["land_x", "land_y", "k_play"]], on=KEY)
    del fp
    fpl = fpl[(fpl["k"] == np.round(fpl["k_play"]).astype(int)) & ~fpl["is_passer"]].copy()
    fpl["dl"] = np.hypot(fpl["x"] - fpl["land_x"], fpl["y"] - fpl["land_y"])
    cnt = {}
    for r_ in P.V4_REACH_RADII_M.value:
        w_ = fpl[fpl["dl"] <= r_]
        cnt[f"n_att_{r_:g}m"] = w_[w_["is_att"]].groupby(KEY).size()
        cnt[f"n_def_{r_:g}m"] = w_[~w_["is_att"]].groupby(KEY).size()
        cnt[f"target_in_{r_:g}m"] = w_[w_["is_target"]].groupby(KEY).size() > 0
    cnt = pd.DataFrame(cnt).reset_index()
    L = L.merge(dp, on=KEY, how="left").merge(cnt, on=KEY, how="left")
    for ccol in [c_ for c_ in cnt.columns if c_.startswith("n_")]:
        L[ccol] = L[ccol].fillna(0).where(L["land_x"].notna())
    L = L.merge(rc[KEY + ["x_rec_event", "y_rec_event"]], on=KEY, how="left")
    L = lofted_types(L, p, matches)
    mc = {"sc": "sc", "v3": "C_p_cal"}
    trows = []
    for by in ["type", "tband", "passer_third", "landing_third"]:
        for lv, g in L.groupby(by):
            trows.append({"by": by, "level": lv, **metric_row(g, mc),
                          "share_clean_interception": (g["cat"] == "F_clean_interception").mean(),
                          "share_out_or_foul": g["cat"].isin(["F_out_of_play_restart", "F_foul_restart"]).mean(),
                          "share_loose_ball_fail": g["cat"].isin(["F_loose_opponent_recovers",
                                                                  "F_loose_own_team_recovers"]).mean(),
                          "share_touch_no_possession_success": g["cat"].isin(["S_teammate_next", "S_then_restart",
                                                                              "S_opponent_next"]).mean()})
    ltab = pd.DataFrame(trows)
    ltab.to_csv(OUTPUT_DIR / "step3v4_diag_lofted_types.csv", index=False)
    rrows = []
    for r_ in P.V4_REACH_RADII_M.value:
        a_, d_ = f"n_att_{r_:g}m", f"n_def_{r_:g}m"
        g0 = L[L["land_x"].notna()].copy()
        g0["att"] = np.where(g0[a_] >= 2, "2+", g0[a_].astype(int).astype(str))
        g0["def"] = np.where(g0[d_] >= 3, "3+", g0[d_].astype(int).astype(str))
        for (aa, dd_), g in g0.groupby(["att", "def"]):
            rrows.append({"radius_m": r_, "attackers_in_reach": aa, "defenders_in_reach": dd_, **metric_row(g, mc),
                          "share_receiver_in_reach": g[f"target_in_{r_:g}m"].fillna(False).astype(bool).mean()})
    rtab = pd.DataFrame(rrows)
    rtab.to_csv(OUTPUT_DIR / "step3v4_diag_lofted_reach.csv", index=False)
    # flight line, apex and parabola were fitted to the reception time of clean completed lofted passes (v2), so the
    # validation uses completed lofted passes with an event reception: T = flight time to the reception point
    dv = L[L["land_x"].notna() & (L["succ"] == 1) & L["x_rec_event"].notna()].copy()
    Tl = flight["lofted"][0] + np.hypot(dv["x_rec_event"] - dv["bx"], dv["y_rec_event"] - dv["by"]) / flight["lofted"][1]
    cA = ballp["apex_c"]
    reach_play = Tl ** 2 / 4 >= z_play / (4 * cA)
    t_pred = Tl / 2 + np.sqrt(np.maximum(Tl ** 2 / 4 - z_play / (4 * cA), 0))
    t_trk = dv["k_play"] / FPS
    desc = pd.DataFrame([{"n completed lofted with tracked descent and reception": len(dv),
                          "share of all lofted with a tracked descent": L["land_x"].notna().mean(),
                          "share whose predicted apex reaches z_play": reach_play.mean(),
                          "t_play tracked, median (s)": t_trk.median(),
                          "t_play predicted, median (s)": t_pred[reach_play].median(),
                          "t_play error pred - tracked, median (s)": (t_pred - t_trk)[reach_play].median(),
                          "t_play abs error, median (s)": (t_pred - t_trk)[reach_play].abs().median(),
                          "apex tracked, median (m)": dv["apex_z"].median(), "apex predicted c T^2, median (m)": (cA * Tl ** 2).median(),
                          "reception lag tracked, median (s)": np.nan,
                          "flight time T predicted, median (s)": Tl.median(),
                          "descent point to reception, median (m)": np.hypot(
                              dv["land_x"] - dv["x_rec_event"], dv["land_y"] - dv["y_rec_event"]).median()}])
    lagc = rc.set_index(KEY)["rec_lag_frames"]
    desc["reception lag tracked, median (s)"] = float(np.nanmedian(lagc.reindex(list(map(tuple, dv[KEY].to_numpy()))).to_numpy() / FPS))
    fl_ = L[L["succ"] == 0]
    loose = fl_["cat"].isin(["F_loose_opponent_recovers", "F_loose_own_team_recovers"])
    clean = fl_["cat"] == "F_clean_interception"
    first = pd.DataFrame({"value": {
        "n_failed_lofted": len(fl_),
        "clean interception (opponent possession starts with an interception)": clean.mean(),
        "  of which the intercepting player headed it": (clean & fl_["n1_header"].eq(True)).sum() / max(clean.sum(), 1),
        "loose ball (next possession = recovery / keep_possession)": loose.mean(),
        "  of which the passing team recovers": (fl_["cat"] == "F_loose_own_team_recovers").sum() / max(loose.sum(), 1),
        "out of play (restart)": (fl_["cat"] == "F_out_of_play_restart").mean(),
        "foul (free kick)": (fl_["cat"] == "F_foul_restart").mean(),
        "other": (fl_["cat"] == "F_other").mean(),
        "completed lofted: receiver touched without keeping possession": L.loc[L["succ"] == 1, "cat"].isin(
            ["S_teammate_next", "S_then_restart", "S_opponent_next"]).mean()}})
    near = fpl.sort_values(KEY + ["dl"]).groupby(KEY, as_index=False).head(1)
    near["nearest"] = np.where(near["is_target"], "receiver", np.where(near["is_att"], "other attacker", "defender"))
    L = L.merge(near[KEY + ["nearest"]], on=KEY, how="left")
    prox = pd.crosstab(L["nearest"].fillna("no tracked descent"), L["succ"].map({1: "completed", 0: "failed"}))
    log("B lofted\n" + ltab.round(3).to_string() + "\n" + rtab.round(3).to_string() + "\n" + desc.round(3).to_string()
        + "\n" + first.round(3).to_string() + "\n" + prox.to_string())
    L[KEY + ["type", "cat", "land_x", "land_y", "k_play", "passer_third", "landing_third", "nearest"] +
      [c_ for c_ in L.columns if c_.startswith(("n_att_", "n_def_"))]].to_parquet(
        CACHE / "step3v4_diag_lofted.parquet", index=False)
    md("## B. Lofted passes\n\n"
       "**B0. What the label means** (events, `step3v4_diag_outcomes.csv`; next player possession after the pass): "
       "counts by outcome category and trajectory (S_* successful, F_* failed; for lofted also whether the next "
       "player in possession played a header):\n\n" + tbl(tax, 0)
       + "\n\nv3 OOF P and SkillCorner by category, observed-lofted passes:\n\n" + tbl(v3cat, 3)
       + "\n\n**B1. Which lofted passes fail, by type, distance and zone** (`step3v4_diag_lofted_types.csv`; type "
       "rules V4_LOFT_TYPE_RULES; metrics on passes with the score available; v3 = C_final_cal OOF):\n\n"
       + tbl(ltab.set_index(["by", "level"]), 3)
       + f"\n\n**B2. Players in reach of the ball when it descends to playable height** (`step3v4_diag_lofted_reach.csv`; "
       f"tracked point and frame where the descending ball crosses z = {z_play:.2f} m = median header contact height; "
       "players (passer excluded) within the radius at that frame; attackers include the receiver):\n\n"
       + tbl(rtab.set_index(["radius_m", "attackers_in_reach", "defenders_in_reach"]), 3)
       + "\n\n**B3. Descent from the fitted lofted physics vs tracking** (parabola z = 4 c t (T - t), c = "
       f"{cA:.3f}, T = lofted flight line to the event reception point, completed lofted passes; no ball z as input; "
       f"t_play = time the descending ball crosses z = {z_play:.2f} m):\n\n" + tbl(desc.T, 3)
       + "\n\n**B4. Who touches first in failed lofted passes, second balls** (events; next possession after the "
       "pass):\n\n" + tbl(first, 3) + "\n\nProximity cross-check (nearest player to the ball at the tracked descent "
       "point; broadcast tracking, noisy):\n\n" + tbl(prox, 0)
       + "\n\n**B5. Contact heights, headers vs feet** (`step3v4_diag_contact_z.csv`, `step3v4_playability.csv`; "
       "tracked ball z at the start of the next possession of lofted passes, split by whether that player headed "
       "the ball, events):\n\n" + tbl(ztab.set_index("contact"), 2) + "\n\nSurvival tables used for playability:\n\n"
       + tbl(wz.set_index("z_m"), 3))
    with open(CACHE / "step3v4_diag_learned.pkl", "wb") as fh:
        pickle.dump({"dn": dn, "q_full": q_full, "play": pl}, fh)
    log(f"==== DIAG done in {time.time() - t_start:.0f}s")



# ============================================================================================ simulation (v4)
BALL_AFTER_T = P.V4_BALL_AFTER_T.value
REST_EPS = P.V4_REST_EPS_M.value
SURV_EPS = P.V4_SURVIVAL_EPS.value
FLIGHT_K = P.V4_FLIGHT_K.value


V10_BALL = {"after_T": "rest", "flight_k": "pass"}


def ball_signature() -> dict:
    """physics mode a C7 record was fitted under (fit caches are reused only under the same mode)."""
    return {"after_T": BALL_AFTER_T, "flight_k": FLIGHT_K}


def assert_ball(fits: dict, source: Path | str) -> dict:
    """C7 records of `fits` must carry the current ball physics (records without a signature are v1.0)."""
    other = {str(r["spec"].get("ball", V10_BALL)) for r in fits.values() if isinstance(r, dict) and "spec" in r}
    other -= {str(ball_signature())}
    if other:
        raise RuntimeError(f"{source} holds C7 fits of another ball physics {other}; current {ball_signature()}")
    return fits


class BallPath:
    """Ball position, height and in-play flag of one chunk of rows. Before T: the v4 flight (ground s(t) / d =
    (1 - e^-kt) / (1 - e^-kT) with k = k_decel or, V4_FLIGHT_K 'free', the free-ball law ballp['roll'] started at the
    speed that covers d in T; lofted uniform with z = 4 c t (T - t)). After T (V4_BALL_AFTER_T): 'rest' keeps the ball
    at D; 'continue' rolls it on along the pass line from its speed at T (ground: the flight's; lofted: bounce_h of the
    flight's horizontal speed) with the free-ball law measured from ball kinematics (v2.fit_roll), while a lofted ball
    bounces with restitution bounce_z under gravity 8 c, and the ball is dead once it has left the pitch."""

    def __init__(self, ballp: dict, R: dict, sl: slice, mode: str | None = None, rest_eps: float | None = None,
                 flight_k: str | None = None) -> None:
        f32 = np.float32
        mode = BALL_AFTER_T if mode is None else mode
        rest_eps = REST_EPS if rest_eps is None else rest_eps
        flight_k = FLIGHT_K if flight_k is None else flight_k
        assert mode in ("continue", "rest"), mode
        assert flight_k in ("pass", "free"), flight_k
        self.cont = mode == "continue"
        self.k = float(ballp["k_decel"])
        self.free = flight_k == "free"
        self.c = f32(ballp["apex_c"])
        self.T = R["T"][sl].astype(f32)
        self.Tm = np.maximum(self.T, f32(EPS))
        self.lofted = R["traj"][sl] == 1
        self.bx, self.by = R["bx"][sl], R["by"][sl]
        self.Dx, self.Dy = R["tx"][sl], R["ty"][sl]
        self.dx, self.dy = self.Dx - self.bx, self.Dy - self.by
        d = np.hypot(self.dx, self.dy)
        self.ux = np.where(d > EPS, self.dx / np.maximum(d, f32(EPS)), 0).astype(f32)
        self.uy = np.where(d > EPS, self.dy / np.maximum(d, f32(EPS)), 0).astype(f32)
        if self.k > 1e-6:
            self.den = (1 - np.exp(-self.k * self.T)).astype(f32)
        d64, T64, Tm64 = d.astype(np.float64), self.T.astype(np.float64), self.Tm.astype(np.float64)
        if self.free or self.cont:
            if "roll" not in ballp:
                raise KeyError("ballp has no free-ball rolling law: v2.ball_physics learns it only when "
                               "V4_BALL_AFTER_T / V4_FLIGHT_K need it")
            self.form, self.th = ballp["roll"]["form"], np.asarray(ballp["roll"]["theta"], float)
        if self.free:
            self.d = np.maximum(d64, EPS)
            self.v0 = v2.roll_start_speed(self.form, self.th, d64, Tm64)
        self.t_static = T64
        self.rx, self.ry = self.Dx, self.Dy
        if not self.cont:
            return
        self.ez = float(ballp["bounce_z"])
        assert 0.0 <= self.ez < 1.0, self.ez
        self.hl, self.hw = R["pitch_L"][sl] / 2, R["pitch_W"][sl] / 2
        if self.free:
            v_ground = v2.roll_speed(self.form, self.th, self.v0, Tm64)
        elif self.k > 1e-6:
            v_ground = d64 * self.k * np.exp(-self.k * T64) / np.maximum(1 - np.exp(-self.k * T64), EPS)
        else:
            v_ground = d64 / Tm64
        self.vT = np.where(self.lofted, float(ballp["bounce_h"]) * d64 / Tm64, v_ground)
        t_roll, roll = v2.roll_stop(self.form, self.th, self.vT, rest_eps)
        t_bounce = np.where(self.lofted, T64 * self.ez / (1 - self.ez), 0.0)
        self.t_static = T64 + np.maximum(t_roll, t_bounce)
        self.rx = (self.Dx + self.ux * roll).astype(f32)
        self.ry = (self.Dy + self.uy * roll).astype(f32)
        self.vT = self.vT.astype(f32)

    def bounce_z(self, tau: np.ndarray, T: np.ndarray) -> np.ndarray:
        """height tau after the landing: bounce n lasts e^n T and peaks at e^2n c T^2 (restitution e, gravity 8 c)."""
        e = self.ez
        if e <= 0.0:
            return np.zeros(len(tau), np.float32)
        tau, T = tau.astype(np.float64), np.maximum(T.astype(np.float64), EPS)
        x = 1 - tau * (1 - e) / (T * e)
        on = x > 0
        n = np.floor(np.log(np.where(on, x, 1.0)) / np.log(e)) + 1
        start = T * e * (1 - e ** (n - 1)) / (1 - e)
        tn = tau - start
        return np.where(on, 4 * float(self.c) * tn * np.maximum(e ** n * T - tn, 0.0), 0.0).astype(np.float32)

    def at(self, t: np.float32, ix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f32 = np.float32
        T, Tm, lo = self.T[ix], self.Tm[ix], self.lofted[ix]
        fly = t < T
        if self.free:
            fg = np.where(fly, v2.roll_disp(self.form, self.th, self.v0[ix], np.float64(t)) / self.d[ix], 1.0).astype(f32)
        elif self.k > 1e-6:
            fg = np.where(fly, (1 - f32(np.exp(-self.k * t))) / np.maximum(self.den[ix], f32(EPS)), f32(1))
        else:
            fg = np.minimum(t / Tm, f32(1))
        frac = np.where(lo, np.minimum(t / Tm, f32(1)), fg)
        cx, cy = self.bx[ix] + frac * self.dx[ix], self.by[ix] + frac * self.dy[ix]
        z = np.where(lo & fly, f32(4) * self.c * t * np.maximum(T - t, f32(0)), f32(0))
        if not self.cont:
            return cx, cy, z, np.ones(len(ix), bool)
        tau = np.maximum(t - T, f32(0))
        s = v2.roll_disp(self.form, self.th, self.vT[ix].astype(np.float64), tau.astype(np.float64)).astype(f32)
        cx = np.where(fly, cx, self.Dx[ix] + self.ux[ix] * s)
        cy = np.where(fly, cy, self.Dy[ix] + self.uy[ix] * s)
        z = np.where(fly | ~lo, z, self.bounce_z(tau, T))
        live = fly | ((np.abs(cx) <= self.hl[ix]) & (np.abs(cy) <= self.hw[ix]))
        return cx, cy, z, live


class Walk:
    """Competing-hazard time steps of one chunk of rows (receiver in column 0) with a PER-ROW horizon, so every row's
    result is independent of the other rows of its chunk. A row stops after the step at which its ball is static (at
    D for 'rest', at the end of the roll / bounces for 'continue') and either EVERY player is tail_sigmas
    timing-sigmas past arrival at the ball's final point (hazards frozen from then on: the analytic tail is exact up to
    the logistic tail) or nobody has controlled the ball with probability < SURV_EPS; 'continue' rows also stop once
    the ball has left the pitch (no hazard after that). v1.0 stopped at the chunk's longest receiver-only horizon, so a
    row's P depended on its chunk neighbours. The callers integrate the rest analytically (hazards of the last step).
    delay: per-row arrival-clock advance (v9); rho_flight: defender in-flight hazard factor (v8 path term); keep_hz:
    also keep every player's hazard at the row's last step (hz_end, per-player tails)."""

    def __init__(self, par: dict, R: dict, ballp: dict, play: dict, sl: slice, dt: float, tail_sigmas: float,
                 delay: np.ndarray | None = None, rho_flight: float = 1.0, mode: str | None = None,
                 surv_eps: float | None = None, rest_eps: float | None = None, keep_hz: bool = False) -> None:
        f32 = np.float32
        mode = BALL_AFTER_T if mode is None else mode
        surv_eps = SURV_EPS if surv_eps is None else surv_eps
        rest_eps = REST_EPS if rest_eps is None else rest_eps
        self.dt, self.dtf = dt, f32(dt)
        self.tr, self.vmax, sig = f32(par["t_react"]), f32(par["v_max"]), par["sigma"]
        self.beta = f32(np.pi / (np.sqrt(3.0) * sig))
        la, kd = par["lambda_att"], par["kappa_def"]
        self.qx = R["g_x"][sl] + R["g_vx"][sl] * self.tr
        self.qy = R["g_y"][sl] + R["g_vy"][sl] * self.tr
        self.att = R["g_att"][sl]
        self.ok = R["g_ok"][sl]
        self.lam = (np.where(self.att, la, la * kd) * self.ok).astype(f32)
        self.m = len(self.qx)
        self.team = play["mode"] == "team"
        if self.team:
            (self.zf, self.wf), (self.zh, self.wh) = play["feet"], play["head"]
            self.ha, self.hd = f32(par["h_att"]), f32(par["h_def"])
        else:
            self.zq, self.wq = play["all"]
        self.delay = None if delay is None else delay[sl].astype(f32)
        self.rho = f32(rho_flight)
        self.ball = BallPath(ballp, R, sl, mode, rest_eps)
        self.cont, self.surv_eps = self.ball.cont, surv_eps
        tau = self.tr + np.hypot(self.ball.rx[:, None] - self.qx, self.ball.ry[:, None] - self.qy) / self.vmax
        t_all = np.where(self.ok > 0, tau, 0).max(1).astype(np.float64) + tail_sigmas * sig
        if self.delay is not None:
            t_all = t_all + np.maximum(-self.delay.astype(np.float64), 0.0)
        self.n_static = self.steps_to(self.ball.t_static)
        self.n_all = self.steps_to(np.maximum(self.ball.t_static, t_all))
        self.S = np.ones(self.m, f32)
        self.A = np.zeros(self.m, f32)
        self.H_end, self.hr_end, self.ar_end = (np.zeros(self.m, f32) for _ in range(3))
        self.att_end, self.def_end = np.zeros(self.m, f32), np.zeros(self.m, f32)
        self.hz_end = np.zeros(self.qx.shape, f32) if keep_hz else None
        self.cx_end, self.cy_end = self.ball.Dx.copy(), self.ball.Dy.copy()
        self.t_hor = np.zeros(self.m)
        self.n_steps = 0

    def steps_to(self, t: np.ndarray) -> np.ndarray:
        fin = np.isfinite(t)
        return np.where(fin, np.ceil(np.where(fin, t, 0.0) / self.dt), np.inf)

    def playability(self, z: np.ndarray, lo: np.ndarray, att: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f32 = np.float32
        w = np.ones(len(z), f32)
        if not lo.any():
            return w, w[:, None]
        if self.team:
            sf = np.interp(z, self.zf, self.wf).astype(f32)
            sh = np.interp(z, self.zh, self.wh).astype(f32)
            w = np.where(lo, (1 - self.ha) * sf + self.ha * sh, w).astype(f32)
            wd = np.where(lo, (1 - self.hd) * sf + self.hd * sh, f32(1)).astype(f32)
            return w, np.where(att, w[:, None], wd[:, None])
        w = np.where(lo, np.interp(z, self.zq, self.wq), w).astype(f32)
        return w, w[:, None]

    def steps(self) -> Iterator["Walk"]:
        f32 = np.float32
        ix = np.arange(self.m)
        qx, qy, att, ok, lam = self.qx, self.qy, self.att, self.ok, self.lam
        dl = self.delay
        st = 0
        while len(ix):
            t = f32((st + 0.5) * self.dt)
            cx, cy, z, live = self.ball.at(t, ix)
            T = self.ball.T[ix]
            w, wm = self.playability(z, self.ball.lofted[ix], att)
            dist = np.hypot(cx[:, None] - qx, cy[:, None] - qy)
            tau = self.tr + dist / self.vmax
            clock = t if dl is None else t + dl[:, None]
            with np.errstate(over="ignore"):
                a = f32(1) / (f32(1) + np.exp(self.beta * (tau - clock)))
            hz = lam * a * wm
            if self.cont:
                hz = hz * live[:, None]
            if self.rho != 1:
                hz = np.where((t < T)[:, None] & ~att, hz * self.rho, hz)
            H = hz.sum(1)
            hr = hz[:, 0]
            ar = a[:, 0] * w
            self.ix, self.st, self.t, self.cx, self.cy, self.T_ix = ix, st, t, cx, cy, T
            self.a, self.wm, self.hz, self.H, self.hr, self.ar, self.att_ix, self.ok_ix = a, wm, hz, H, hr, ar, att, ok
            self.e = np.exp(-H * (self.dtf / 2))
            self.S_ix, self.A_ix = self.S[ix], self.A[ix]
            yield self
            S_new = self.S_ix * np.exp(-H * self.dtf)
            self.S[ix] = S_new
            self.A[ix] = self.A_ix + ar * self.dtf
            fin = (st + 1 >= self.n_static[ix]) & ((S_new < self.surv_eps) | (st + 1 >= self.n_all[ix]))
            if self.cont:
                fin = fin | ((t >= T) & ~live)
            if fin.any():
                fi = ix[fin]
                self.H_end[fi], self.hr_end[fi], self.ar_end[fi] = H[fin], hr[fin], ar[fin]
                self.att_end[fi] = (hz[fin] * att[fin]).sum(1)
                self.def_end[fi] = (hz[fin] * ~att[fin]).sum(1)
                if self.hz_end is not None:
                    self.hz_end[fi] = hz[fin]
                self.cx_end[fi], self.cy_end[fi] = cx[fin], cy[fin]
                self.t_hor[fi] = (st + 1) * self.dt
                keep = ~fin
                ix, qx, qy, att, ok, lam = ix[keep], qx[keep], qy[keep], att[keep], ok[keep], lam[keep]
                dl = None if dl is None else dl[keep]
            st += 1
        self.n_steps = st

    def dense(self, cols: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        G = np.zeros((self.m, self.n_steps), np.float32)
        AA = np.zeros((self.m, self.n_steps), np.float32)
        for st, (ix, g, aa) in enumerate(cols):
            G[ix, st] = g
            AA[ix, st] = aa
        return G, AA


def simulate4(par, R, ballp, play, mu=None, chunk=P.V2_CHUNK.value, tail_sigmas=P.V2_TAIL_SIGMAS.value, dt=DT,
              want_team=True):
    """v3.simulate (competing hazards, Spearman arrival for every player, receiver in column 0) with the playability
    of a lofted ball either common to everybody (play['mode'] == 'single', v3) or team specific ('team'):
    w_T(z) = (1 - h_T) S_feet(z) + h_T S_head(z); ball after T and per-row horizon: Walk / BallPath.
    mu None -> fit-mode chunks; else (P_receiver, P_team)."""
    f32 = np.float32
    n = len(R["opt"])
    dtf = f32(dt)
    out = [] if mu is None else (np.zeros(n), np.zeros(n))
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        wk = Walk(par, R, ballp, play, sl, dt, tail_sigmas)
        if mu is None:
            cols = []
        else:
            mus = mu[sl].astype(f32)
            pr, pt = np.zeros(wk.m, f32), np.zeros(wk.m, f32)
        for w in wk.steps():
            ix = w.ix
            if mu is None:
                cols.append((ix, w.S_ix * w.hr * dtf * w.e, w.A_ix + w.ar * (dtf / 2)))
            else:
                mm = np.exp(-mus[ix] * (w.A_ix + w.ar * (dtf / 2)))
                pr[ix] += w.S_ix * mm * w.hr * dtf * w.e
                if want_team:
                    pt[ix] += w.S_ix * mm * (w.hz * w.att_ix).sum(1) * dtf * w.e
        if mu is None:
            G, AA = wk.dense(cols)
            out.append(dict(sl=sl, G=G, A=AA, S=wk.S, A_end=wk.A, h_end=wk.hr_end, H_end=wk.H_end, a_end=wk.ar_end))
        else:
            mm = wk.S * np.exp(-mus * wk.A)
            den2 = np.maximum(wk.H_end + mus * wk.ar_end, f32(EPS))
            out[0][sl] = pr + mm * wk.hr_end / den2
            if want_team:
                out[1][sl] = pt + mm * wk.att_end / den2
    return out


# ============================================================================================ aggregators
class AggQ:
    """P(option) = sum over q's nodes inside the pitch of w * P (nodes outside the pitch: P = 0, not simulated),
    mixed over trajectories with the prior pi (mode 'mix') or ground only (mode 'ground')."""

    def __init__(self, R, n_opt, mode, pi=None):
        self.n, self.mode, self.opt = n_opt, mode, R["opt"]
        if mode == "mix":
            tw = np.where(R["traj"] == 1, pi[R["opt"]], 1 - pi[R["opt"]])
        else:
            tw = (R["traj"] == 0).astype(float)
        self.c = tw * R["w"]

    def p(self, Pr):
        return np.bincount(self.opt, self.c * Pr, minlength=self.n)

    def p_and_jac(self, Pr, g, X):
        cg = self.c * g
        J = np.column_stack([np.bincount(self.opt, cg * X[:, j], minlength=self.n) for j in range(X.shape[1])])
        return self.p(Pr), J


class AggMax(v3.Agg):
    """v3 aggregator: max over destinations per trajectory, mixed with the prior (C_max ablation)."""

    def p_and_jac(self, Pr, g, X):
        comps = self.components(Pr)
        J = np.zeros((self.n, X.shape[1]))
        for mx, arg, w in comps:
            J += (w * g[arg])[:, None] * X[arg]
        return sum(w * mx for mx, _, w in comps), J


def nll_mu4(theta, chunks, X, n_rows, agg, y, wts, per_pass=False):
    mu = np.exp(np.clip(X @ theta, -30, 10))
    Pr, dP = v2.p_of_mu(chunks, mu, n_rows, grad=True)
    p, J = agg.p_and_jac(Pr, dP * mu, X)
    pc = np.clip(p, CLIP, 1 - CLIP)
    li = y * np.log(pc) + (1 - y) * np.log(1 - pc)
    dli = (y / pc - (1 - y) / (1 - pc)) * ((p > CLIP) & (p < 1 - CLIP))
    gi = dli[:, None] * J
    if per_pass:
        return li, gi
    return -(wts * li).sum() / wts.sum(), -(wts[:, None] * gi).sum(0) / wts.sum()


def fit_mu4(chunks, X, n_rows, agg, y, wts, theta0):
    b = P.V2_MU_BOUNDS.value
    bounds = [b["log_mu0"]] + [b["beta"]] * (X.shape[1] - 1)
    r = minimize(nll_mu4, theta0, args=(chunks, X, n_rows, agg, y, wts), jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 300})
    return r.x, r.fun


class AggSoft:
    """Passer-choice destination distribution q_g(D) ~ q(D) P(D)^g over q's nodes inside the pitch (q truncated):
    P_traj(option) = sum w P^(g+1) / sum w P^g; g -> 0: expectation under q (AggQ), g -> inf: max over q's nodes.
    g is learned with the mu block (profiled); mixed over trajectories with the prior pi (mode 'mix')."""

    def __init__(self, R, n_opt, mode, pi=None):
        self.n, self.mode = n_opt, mode
        self.opt = R["opt"]
        self.key = R["opt"] * 2 + R["traj"].astype(np.int64)
        self.ng = 2 * n_opt
        tw = np.where(R["traj"] == 1, pi[R["opt"]], 1 - pi[R["opt"]]) if mode == "mix" else (R["traj"] == 0).astype(float)
        self.twg = np.zeros(self.ng)
        self.twg[self.key] = tw
        self.w = R["w"]
        self.gm = v2.GroupMax(self.key)

    def parts(self, Pr, g):
        P_ = np.clip(Pr, P.V4_SOFT_P_FLOOR.value, 1.0)
        lp = np.log(P_)
        mx, _ = self.gm.max(lp)
        M = np.zeros(self.ng)
        M[self.gm.groups] = mx
        we = self.w * np.exp(g * (lp - M[self.key]))
        S0 = np.bincount(self.key, we, minlength=self.ng)
        S1 = np.bincount(self.key, we * P_, minlength=self.ng)
        pt = np.where(S0 > 0, S1 / np.maximum(S0, 1e-300), 0.0)
        return P_, lp, we, S0, S1, pt

    def mix(self, gv):
        return self.twg[0::2] * gv[0::2] + self.twg[1::2] * gv[1::2]

    def p(self, Pr, g):
        return self.mix(self.parts(Pr, g)[5])

    def p_and_jac(self, Pr, gr, X, g):
        """p per option, d p / d theta (mu block, through gr = dP/dmu * mu per row) and d p / d g."""
        P_, lp, we, S0, S1, pt = self.parts(Pr, g)
        S0k, S1k = S0[self.key], S1[self.key]
        dpt_dP = we * ((g + 1) * P_ * S0k - g * S1k) / (P_ * np.maximum(S0k, 1e-300) ** 2)
        c = self.twg[self.key] * dpt_dP * gr
        J = np.column_stack([np.bincount(self.opt, c * X[:, j], minlength=self.n) for j in range(X.shape[1])])
        S0L = np.bincount(self.key, we * lp, minlength=self.ng)
        S1L = np.bincount(self.key, we * P_ * lp, minlength=self.ng)
        dpt_dg = np.where(S0 > 0, (S1L * S0 - S1 * S0L) / np.maximum(S0, 1e-300) ** 2, 0.0)
        return self.mix(pt), J, self.mix(dpt_dg)


def nll_soft(theta, chunks, X, n_rows, agg, y, wts, per_pass=False):
    """theta = [mu block (log_mu0, factors), log g]."""
    k = X.shape[1]
    th, g = theta[:k], float(np.exp(theta[k]))
    mu = np.exp(np.clip(X @ th, -30, 10))
    Pr, dP = v2.p_of_mu(chunks, mu, n_rows, grad=True)
    p, J, dg = agg.p_and_jac(Pr, dP * mu, X, g)
    pc = np.clip(p, CLIP, 1 - CLIP)
    li = y * np.log(pc) + (1 - y) * np.log(1 - pc)
    dli = (y / pc - (1 - y) / (1 - pc)) * ((p > CLIP) & (p < 1 - CLIP))
    gi = np.column_stack([dli[:, None] * J, dli * dg * g])
    if per_pass:
        return li, gi
    return -(wts * li).sum() / wts.sum(), -(wts[:, None] * gi).sum(0) / wts.sum()


def fit_mu_soft(chunks, X, n_rows, agg, y, wts, theta0):
    b = P.V2_MU_BOUNDS.value
    gb = P.V4_SOFT_GAMMA_BOUNDS.value
    bounds = [b["log_mu0"]] + [b["beta"]] * (X.shape[1] - 1) + [(np.log(gb[0]), np.log(gb[1]))]
    r = minimize(nll_soft, theta0, args=(chunks, X, n_rows, agg, y, wts), jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 300})
    return r.x, r.fun


def mu_names(cols, spec):
    return ["log_mu0"] + list(cols) + (["log_gamma"] if spec.get("agg") == "soft" else [])


# ---- log-odds factor channel (V4_FACTOR_CHANNEL)
def logit_floor(Pr):
    f = P.V4_P_LOGIT_FLOOR.value
    return np.clip(Pr, f, 1 - f)


def nll_logit(theta, Pr, X, agg, y, wts, per_pass=False):
    """P'(D) = logistic(logit P(D) + x(D) theta) per destination row, aggregated over destinations by agg."""
    z = np.log(Pr / (1 - Pr)) + X @ theta
    Pp = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    p, J = agg.p_and_jac(Pp, Pp * (1 - Pp), X)
    pc = np.clip(p, CLIP, 1 - CLIP)
    li = y * np.log(pc) + (1 - y) * np.log(1 - pc)
    dli = (y / pc - (1 - y) / (1 - pc)) * ((p > CLIP) & (p < 1 - CLIP))
    gi = dli[:, None] * J
    if per_pass:
        return li, gi
    return -(wts * li).sum() / wts.sum(), -(wts[:, None] * gi).sum(0) / wts.sum()


def factor_names(cols, spec):
    if spec.get("channel", CHANNEL_FINAL) in LOGIT_CHANNELS:
        return ["intercept"] + list(cols)
    return mu_names(cols, spec)


def factor_bounds(names):
    b, gb = P.V2_MU_BOUNDS.value, P.V4_SOFT_GAMMA_BOUNDS.value
    return [P.V4_INTERCEPT_BOUNDS.value if nm == "intercept" else b["log_mu0"] if nm == "log_mu0" else
            (np.log(gb[0]), np.log(gb[1])) if nm == "log_gamma" else b["beta"] for nm in names]


def factor_at_bound(theta, names):
    rel = P.V3_AT_BOUND_REL.value
    return [nm for nm, v, (lo, hi) in zip(names, theta, factor_bounds(names))
            if abs(v - lo) <= rel * max(abs(lo), EPS) or abs(v - hi) <= rel * max(abs(hi), EPS)]


LOGIT_CHANNELS = ("logit", "logit0")  # logit0: intercept fixed at 0 (the physics keeps the level)


def fit_logit(Pr, X, agg, y, wts, theta0, fix_icpt=False):
    bounds = factor_bounds(["intercept"] + ["f"] * (X.shape[1] - 1))
    if fix_icpt:
        bounds[0] = (0.0, 0.0)
        theta0 = np.r_[0.0, np.asarray(theta0)[1:]]
    r = minimize(nll_logit, theta0, args=(Pr, X, agg, y, wts), jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 300})
    return r.x, r.fun


# ============================================================================================ parameters
def to_vec(par, names):
    out = []
    for nm in names:
        if nm in LOGIT_PARS:
            h = (par[nm] + LOGIT_E) / (1 + 2 * LOGIT_E)
            out.append(np.log(h / (1 - h)))
        else:
            out.append(np.log(par[nm] + LOG_SHIFT.get(nm, 0.0)))
    return np.array(out)


def from_vec(v, names, base):
    par = dict(base)
    for nm, x in zip(names, v):
        lo, hi = BOUNDS[nm]
        val = (1 / (1 + np.exp(-x))) * (1 + 2 * LOGIT_E) - LOGIT_E if nm in LOGIT_PARS else np.exp(x) - LOG_SHIFT.get(nm, 0.0)
        par[nm] = float(np.clip(val, lo, hi))
    return par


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



# model specs: trajectories, aggregator, playability, factor set (v3.factors_for)
PLAY_FINAL = "single"  # lofted iterations (--stage iter): team playability rejected by the AIC rule (delta AIC +3.6)
OUT_RULE = P.V4_OUT_OF_PITCH.value
AGG_FINAL = "q"  # expectation under q (A-iterations: the passer-choice 'soft' aggregator is kept for the log only)
CHANNEL_FINAL = P.V4_FACTOR_CHANNEL.value


def spec_of(model, play=None, agg=None, channel=None):
    play, agg, ch = play or PLAY_FINAL, agg or AGG_FINAL, channel or CHANNEL_FINAL
    lt = ["ground", "lofted"]
    return {"A": dict(trajs=["ground"], agg=agg, play="single", factors="A", out=OUT_RULE, channel=ch),
            "B": dict(trajs=lt, agg=agg, play=play, factors="B", out=OUT_RULE, channel=ch),
            "C": dict(trajs=lt, agg=agg, play=play, factors="C", out=OUT_RULE, channel=ch),
            "Cmax": dict(trajs=lt, agg="max", play=play, factors="C", out=OUT_RULE, channel=ch)}[model]


def phys_names(spec):
    return PHYS_ALL if spec["play"] == "team" and "lofted" in spec["trajs"] else PHYS_A


# ============================================================================================ destinations per fit
def node_table(frame, qth, ballp, trajs, core=P.V4_Q_CORE_NODES.value, tail=P.V4_Q_TAIL_NODES.value, centres=None,
               q_scale=None):
    nd = q_nodes(frame, qth, ballp, trajs, core, tail, centres, q_scale)
    a, b, _ = gh_nodes(core)
    centre_idx = int(np.flatnonzero((a == 0) & (b == 0))[0]) if core % 2 == 1 else -1
    m = len(a)
    loc = np.arange(len(nd["opt"]))
    # q_nodes sorts by (opt, traj); within (opt, traj) the core nodes come first in generation order
    first = np.r_[0, np.flatnonzero(np.diff(nd["opt"] * 2 + nd["traj"])) + 1]
    pos = loc - np.repeat(first, np.diff(np.r_[first, len(loc)]))
    nd["is_centre"] = (nd["comp"] == 0) & (pos == centre_idx)
    return nd


def inside_only(nd, rule=None):
    """Nodes inside the pitch (outside: P = 0, not simulated). rule 'truncate': q renormalised to the pitch per option
    and trajectory; 'zero': weights kept (the outside mass counts as failure)."""
    rule = rule or OUT_RULE
    k = nd["inside"]
    out = {kk: v[k] for kk, v in nd.items()}
    if rule == "truncate":
        key = out["opt"] * 2 + out["traj"].astype(np.int64)
        M = np.bincount(key, out["w"], minlength=int(key.max()) + 1 if len(key) else 0)
        out["w"] = out["w"] / np.maximum(M[key], 1e-300)
    return out


class DestQ:
    """q fitted on a training set; destination nodes for any frame of options."""

    def __init__(self, ex_tr, ctx, trajs, out=None):
        self.out = out or OUT_RULE
        cc = ctx["dir_res"]
        self.dn = fit_dir_noise(cc[cc["match_id"].isin(ex_tr["match_id"].unique())])
        self.q = q_fit_traj(ex_tr, ctx["rc"], ctx["dirs"], ctx["ballp"], self.dn, use_failed=True)
        self.qth = {tr: self.q[tr]["theta"] for tr in ["ground", "lofted"]}
        self.ballp, self.trajs = ctx["ballp"], trajs

    def all_nodes(self, frame, core=P.V4_Q_CORE_NODES.value, tail=P.V4_Q_TAIL_NODES.value):
        return node_table(frame, self.qth, self.ballp, self.trajs, core, tail)

    def __call__(self, frame):
        return inside_only(self.all_nodes(frame), self.out)


class DestLattice:
    """v3 screened lattice (top-8 by P at the v3 reference parameters + feet point), read only."""

    def __init__(self):
        self.dest = v3.load_dest(V3_SCREEN_PQ)

    def __call__(self, frame):
        d = v3.dest_for(self.dest, frame)
        ft = d["is_feet"]
        err = np.hypot(d["tx"][ft] - frame["x"].to_numpy()[d["opt"][ft]], d["ty"][ft] - frame["y"].to_numpy()[d["opt"][ft]])
        assert len(err) and float(err.max()) < 1e-2, "v3 lattice does not match the options (oidx)"
        return d


# ============================================================================================ fitter
class Fitter4:
    """Executed-pass rows of one training set; physics by Nelder-Mead, mu block profiled exactly inside."""

    def __init__(self, ex, dest_ex, PA, ballp, play, spec, scal, pi, wts=None, tag=""):
        self.spec, self.tag = spec, tag
        self.R = v3.build_R(ex, dest_ex, PA, spec["trajs"])
        self.cols = v3.factors_for(spec["factors"], CLOSING)
        self.X = v3.design(self.R, self.cols, scal)
        mode = "ground" if spec["trajs"] == ["ground"] else "mix"
        self.soft = spec["agg"] == "soft"
        self.logit = spec.get("channel", CHANNEL_FINAL) in LOGIT_CHANNELS
        assert not (self.soft and self.logit), "the passer-choice aggregator is only implemented for the hazard channel"
        self.agg = {"q": AggQ, "soft": AggSoft, "max": AggMax}[spec["agg"]](self.R, len(ex), mode, pi)
        self.y = ex["succ"].to_numpy()
        self.wts = np.ones(len(self.y)) if wts is None else wts
        self.ballp = ballp
        self.play = {"mode": spec["play"], **play}
        self.names = phys_names(spec)
        if self.logit:  # start: no adjustment of the physical log-odds
            self.theta = np.zeros(self.X.shape[1])
        else:
            self.theta = np.r_[np.log(0.5), np.zeros(self.X.shape[1] - 1),
                               [np.log(P.V4_SOFT_GAMMA_START.value)] if self.soft else []]
        self.theta_default = self.theta.copy()
        self.mu_names = factor_names(self.cols, spec)
        self.n_eval = 0

    def chunks(self, par):
        if self.logit:  # physical P per destination row (no miscontrol hazard)
            pr, _ = simulate4(par, self.R, self.ballp, self.play, mu=np.zeros(len(self.R["opt"])), want_team=False)
            return logit_floor(pr)
        return simulate4(par, self.R, self.ballp, self.play)

    def nll(self, theta, ch, per_pass=False):
        if self.logit:
            return nll_logit(theta, ch, self.X, self.agg, self.y, self.wts, per_pass)
        f = nll_soft if self.soft else nll_mu4
        return f(theta, ch, self.X, len(self.R["opt"]), self.agg, self.y, self.wts, per_pass)

    def fit_mu(self, ch, theta0):
        if self.logit:
            return fit_logit(ch, self.X, self.agg, self.y, self.wts, theta0,
                             fix_icpt=self.spec.get("channel") == "logit0")
        f = fit_mu_soft if self.soft else fit_mu4
        nr = len(self.R["opt"])
        th, val = f(ch, self.X, nr, self.agg, self.y, self.wts, theta0)
        if th[0] < P.V4_MU_RESTART_LOGMU.value:  # flat region of the miscontrol hazard: also try the default start
            th2, val2 = f(ch, self.X, nr, self.agg, self.y, self.wts, self.theta_default)
            if val2 < val:
                th, val = th2, val2
        return th, val

    def profile(self, par, theta0=None):
        ch = self.chunks(par)
        th, f = self.fit_mu(ch, self.theta if theta0 is None else theta0)
        return th, f, ch

    def fit(self, start, maxiter, simplex_step=P.V2_NM_SIMPLEX_STEP.value):
        best = {"f": np.inf}
        trace = []
        t0 = time.time()
        names = self.names

        def f(v):
            par = from_vec(v, names, start)
            th, val, _ = self.profile(par)
            self.n_eval += 1
            if val < best["f"]:
                best.update(f=val, par=par, theta=th)
                self.theta = th
            if self.n_eval % P.V3_TRACE_EVERY.value == 0:
                trace.append({"fit": self.tag, "eval": self.n_eval, "nll_best": best["f"], "nll_this": val,
                              "secs": time.time() - t0, **{k: best["par"][k] for k in names},
                              **{f"th_{c}": x for c, x in zip(self.mu_names, best["theta"])}})
                log(f"  trace [{self.tag}] eval {self.n_eval}: best nll {best['f']:.6f} ({time.time() - t0:.0f}s)",
                    {k: round(best["par"][k], 4) for k in names}, "theta", np.round(best["theta"], 3).tolist())
            return val

        x0 = to_vec(start, names)
        simplex = np.vstack([x0] + [x0 + simplex_step * e for e in np.eye(len(x0))])
        r = minimize(f, x0, method="Nelder-Mead",
                     options={"maxiter": maxiter, "maxfev": int(maxiter * 2), "xatol": P.V4_NM_XATOL.value,
                              "fatol": P.V2_NM_FATOL.value, "adaptive": True, "initial_simplex": simplex})
        info = {"converged": bool(r.status == 0), "nm_message": str(r.message), "nfev": int(r.nfev),
                "secs_fit": time.time() - t0, "trace": trace}
        return best["par"], best["theta"], best["f"], info

    def curvature(self, par, theta, f0, h=P.V3_CURV_STEP.value):
        """Conditional profile curvature per physics parameter (transformed space, mu block re-optimised, other
        physics fixed) and mu-block curvature, total-log-lik units (v3 method)."""
        n = self.wts.sum()
        rows = []
        for nm in self.names:
            v = to_vec(par, self.names)
            i = self.names.index(nm)
            fs = []
            for sgn in (-1, 1):
                vv = v.copy()
                vv[i] += sgn * h
                _, fv, _ = self.profile(from_vec(vv, self.names, par), theta)
                fs.append(fv)
            c = (fs[0] + fs[1] - 2 * f0) * n / h ** 2
            rows.append({"param": nm, "space": "logit" if nm in LOGIT_PARS else "log", "curv_total": c,
                         "se_fit_space": 1 / np.sqrt(c) if c > 0 else np.inf,
                         "dnll_minus": (fs[0] - f0) * n, "dnll_plus": (fs[1] - f0) * n})
        ch = self.chunks(par)
        for i, nm in enumerate(self.mu_names):
            if nm == "intercept" and self.spec.get("channel") == "logit0":
                continue  # fixed at 0 by design
            g = []
            for sgn in (-1, 1):
                th = theta.copy()
                th[i] += sgn * 1e-3
                g.append(self.nll(th, ch)[1][i])
            c = (g[1] - g[0]) / 2e-3 * n
            rows.append({"param": nm, "space": "linear", "curv_total": c, "se_fit_space": 1 / np.sqrt(c) if c > 0 else np.inf})
        del ch
        for r in rows:
            r["flag"] = "NOT_IDENTIFIED" if (not np.isfinite(r["se_fit_space"]) or r["se_fit_space"] > P.V3_FLAT_SE.value) else ""
        return rows


def fit_report_line(key, r):
    flags = at_bound(r["par"]) + factor_at_bound(r["theta"], factor_names(r["cols"], r["spec"]))
    ni = [c["param"] for c in r["curv"] if c["flag"]]
    curv = {c["param"]: round(float(c["curv_total"]), 2) for c in r["curv"]}
    return (f"done {key}: nll {r['nll']:.6f} nfev {r['info']['nfev']} converged {r['info']['converged']} "
            f"{r['secs_total']:.0f}s", {k: round(v, 4) for k, v in r["par"].items()}, np.round(r["theta"], 3).tolist(),
            ("AT_BOUND: " + ",".join(flags)) if flags else "AT_BOUND: none",
            ("NOT_IDENTIFIED: " + ",".join(ni)) if ni else "NOT_IDENTIFIED: none", "curvature", curv)


# ============================================================================================ predictions
def predict4(frame, dest, par, theta, spec, ctx, pim, opt_chunk=6000, dt=DT):
    parts = [_predict4(frame.iloc[s:s + opt_chunk], dest, par, theta, spec, ctx, pim, dt)
             for s in range(0, len(frame), opt_chunk)]
    res = pd.concat(parts, ignore_index=True)
    res.index = frame.index
    return res


def _predict4(o, dest, par, theta, spec, ctx, pim, dt=DT):
    trajs = spec["trajs"]
    PA, ballp, scal = ctx["PA"], ctx["ballp"], ctx["scal"]
    n = len(o)
    isq = spec["agg"] in ("q", "soft")
    soft = spec["agg"] == "soft"
    if isq:
        nd = dest.all_nodes(o)
        dd = inside_only(nd, dest.out)
    else:
        dd = dest(o)
    R = v3.build_R(o, dd, PA, trajs)
    cols = v3.factors_for(spec["factors"], CLOSING)
    X = v3.design(R, cols, scal)
    k = X.shape[1]
    fnames = factor_names(cols, spec)
    fpref = "logodds" if spec.get("channel", CHANNEL_FINAL) in LOGIT_CHANNELS else "logmu"
    gam = float(np.exp(theta[k])) if soft else 0.0
    theta = np.asarray(theta)[:k]
    if spec.get("channel", CHANNEL_FINAL) in LOGIT_CHANNELS:
        pr0, pt = simulate4(par, R, ballp, {"mode": spec["play"], **ctx["play"]}, mu=np.zeros(len(R["opt"])), dt=dt)
        pr = 1 / (1 + np.exp(-np.clip(np.log(logit_floor(pr0) / (1 - logit_floor(pr0))) + X @ theta, -30, 30)))
    else:
        mu = np.exp(np.clip(X @ theta, -30, 10))
        pr, pt = simulate4(par, R, ballp, {"mode": spec["play"], **ctx["play"]}, mu=mu, dt=dt)
    res = {}
    nan = np.full(n, np.nan)
    for code, tr in [(0, "ground"), (1, "lofted")]:
        if tr not in trajs:
            continue
        m = R["traj"] == code
        opt, prm, ptm, Xm = R["opt"][m], pr[m], pt[m], X[m]
        gm = v2.GroupMax(opt)
        mx, arg = gm.max(prm)
        pmax = np.zeros(n)
        pmax[gm.groups] = mx
        a = np.flatnonzero(m)[arg]
        if isq:
            w = R["w"][m]
            if soft:  # passer-choice weights q(D) P(D)^g (shifted per option for stability)
                lp = np.log(np.clip(prm, P.V4_SOFT_P_FLOOR.value, 1.0))
                gml = v2.GroupMax(opt)
                mlp, _ = gml.max(lp)
                M_ = np.zeros(n)
                M_[gml.groups] = mlp
                w_q = w
                w = w * np.exp(gam * (lp - M_[opt]))
                w = w / np.maximum(np.bincount(opt, w, minlength=n)[opt], 1e-300)
                res[f"p_{tr}_qmean_raw"] = np.bincount(opt, w_q * prm, minlength=n)
            mall = nd["traj"] == code
            oa, wa = nd["opt"][mall], nd["w"][mall]
            mass_in = np.bincount(oa, wa * nd["inside"][mall], minlength=n)
            pe = np.bincount(opt, w * prm, minlength=n)
            res[f"p_{tr}_raw"] = pe
            res[f"pteam_{tr}_raw"] = np.bincount(opt, w * ptm, minlength=n)
            res[f"q_mass_inside_{tr}"] = mass_in
            if dest.out == "truncate":
                res[f"p_{tr}_trunc_raw"], res[f"p_{tr}_outzero_raw"] = pe, pe * mass_in
            else:
                res[f"p_{tr}_trunc_raw"] = np.where(mass_in > 0, pe / np.maximum(mass_in, EPS), 0.0)
                res[f"p_{tr}_outzero_raw"] = pe
            res[f"p_{tr}_maxnode_raw"] = pmax
            cen = R["is_centre"][m]
            pc = np.zeros(n)
            pc[opt[cen]] = prm[cen]
            res[f"p_{tr}_centre_raw"] = pc
            if dest.out == "truncate":  # expected destination of q truncated to the pitch
                sw = np.bincount(opt, w, minlength=n)
                res[f"exp_x_{tr}"] = np.bincount(opt, w * R["tx"][m], minlength=n) / np.maximum(sw, 1e-300)
                res[f"exp_y_{tr}"] = np.bincount(opt, w * R["ty"][m], minlength=n) / np.maximum(sw, 1e-300)
            else:
                sw = np.bincount(oa, wa, minlength=n)
                res[f"exp_x_{tr}"] = np.bincount(oa, wa * nd["tx"][mall], minlength=n) / sw
                res[f"exp_y_{tr}"] = np.bincount(oa, wa * nd["ty"][mall], minlength=n) / sw
            wp = w * prm
            swp = np.bincount(opt, wp, minlength=n)
            res[f"post_x_{tr}"] = np.where(swp > 0, np.bincount(opt, wp * R["tx"][m], minlength=n) / np.maximum(swp, 1e-300), np.nan)
            res[f"post_y_{tr}"] = np.where(swp > 0, np.bincount(opt, wp * R["ty"][m], minlength=n) / np.maximum(swp, 1e-300), np.nan)
            res[f"post_w_{tr}"] = swp
            for i, c in enumerate(fnames[:k]):
                res[f"{fpref}_{c}_{tr}"] = np.bincount(opt, w * Xm[:, i] * theta[i], minlength=n) / np.maximum(
                    np.bincount(opt, w, minlength=n), 1e-300)
            cx, cy, Tq, rms, ent = q_summary(o, dest.qth, ballp, tr)
            Lh, Wh = o["pitch_L"].to_numpy() / 2, o["pitch_W"].to_numpy() / 2
            res[f"mode_x_{tr}"], res[f"mode_y_{tr}"] = np.clip(cx, -Lh, Lh), np.clip(cy, -Wh, Wh)
            res[f"T_centre_{tr}"], res[f"q_rms_{tr}"], res[f"q_entropy_{tr}"] = Tq, rms, ent
            res[f"n_nodes_inside_{tr}"] = np.bincount(opt, minlength=n)
        else:
            res[f"p_{tr}_raw"] = pmax
            pte = np.zeros(n)
            pte[gm.groups] = pt[a]
            res[f"pteam_{tr}_raw"] = pte
            for c_, src in [("exp_x", "tx"), ("exp_y", "ty")]:
                v = nan.copy()
                v[gm.groups] = R[src][a]
                res[f"{c_}_{tr}"] = v
            T_ = nan.copy()
            T_[gm.groups] = R["T"][a]
            res[f"T_centre_{tr}"] = T_
            for i, c in enumerate(fnames[:k]):
                v = nan.copy()
                v[gm.groups] = X[a, i] * theta[i]
                res[f"{fpref}_{c}_{tr}"] = v
        mxx, mxy = nan.copy(), nan.copy()
        mxx[gm.groups], mxy[gm.groups] = R["tx"][a], R["ty"][a]
        res[f"maxnode_x_{tr}"], res[f"maxnode_y_{tr}"] = mxx, mxy
    res = pd.DataFrame(res)
    lof = "lofted" in trajs
    pi = v3.traj_prior_apply(pim, o) if lof else np.zeros(n)
    res["pi_lofted"] = pi

    def mix(stem):
        g = res[f"p_ground_{stem}"] if stem else res["p_ground_raw"]
        if not lof:
            return g.to_numpy()
        l_ = res[f"p_lofted_{stem}"] if stem else res["p_lofted_raw"]
        return ((1 - pi) * g + pi * l_).to_numpy()
    res["p_raw"] = mix("")
    res["p_maxtraj_raw"] = np.maximum(res["p_ground_raw"], res["p_lofted_raw"]) if lof else res["p_ground_raw"]
    if isq:
        for v in ["trunc", "outzero", "maxnode", "centre"] + (["qmean"] if soft else []):
            res[f"p_{v}_raw"] = mix(f"{v}_raw")
    w_l = pi if lof else np.zeros(n)
    for c_ in ["exp_x", "exp_y"]:
        g = res[f"{c_}_ground"].to_numpy()
        res[c_] = (1 - w_l) * g + w_l * res[f"{c_}_lofted"].to_numpy() if lof else g
    big_l = w_l > 0.5
    mk = "mode" if isq else "exp"
    res["mode_x"] = np.where(big_l, res[f"{mk}_x_lofted"], res[f"{mk}_x_ground"]) if lof else res[f"{mk}_x_ground"]
    res["mode_y"] = np.where(big_l, res[f"{mk}_y_lofted"], res[f"{mk}_y_ground"]) if lof else res[f"{mk}_y_ground"]
    pk = "maxnode_raw" if isq else "raw"
    pick_l = (res[f"p_lofted_{pk}"] * w_l > res[f"p_ground_{pk}"] * (1 - w_l)).to_numpy() if lof else np.zeros(n, bool)
    for c_ in ["x", "y"]:
        res[f"maxnode_{c_}"] = np.where(pick_l, res[f"maxnode_{c_}_lofted"] if lof else 0, res[f"maxnode_{c_}_ground"])
    if isq:
        wg, wl = (1 - w_l) * res["post_w_ground"], (w_l * res["post_w_lofted"] if lof else 0 * w_l)
        sw = wg + wl
        for c_ in ["x", "y"]:
            pl_ = res[f"post_{c_}_lofted"].fillna(0) if lof else 0
            res[f"post_{c_}"] = np.where(sw > 0, (wg * res[f"post_{c_}_ground"].fillna(0) + wl * pl_) / np.maximum(sw, 1e-300), np.nan)
        res["q_rms"] = (1 - w_l) * res["q_rms_ground"] + (w_l * res["q_rms_lofted"] if lof else 0)
        res["q_entropy"] = (1 - w_l) * res["q_entropy_ground"] + (w_l * res["q_entropy_lofted"] if lof else 0)
    # arrival times at the expected destination (Spearman, fitted parameters): receiver and best defender
    pi_ = o["pidx"].to_numpy()
    col = o["col"].to_numpy()
    tr_, vm = par["t_react"], par["v_max"]
    beta = np.pi / (np.sqrt(3.0) * par["sigma"])
    ok = PA["valid"][pi_]
    opp = ok & ~PA["is_attacker"][pi_]
    attm = ok & PA["is_attacker"][pi_] & ~PA["is_passer"][pi_]

    def taus(Dx, Dy):
        return tr_ + np.hypot(Dx[:, None] - (PA["x"][pi_] + PA["vx"][pi_] * tr_),
                              Dy[:, None] - (PA["y"][pi_] + PA["vy"][pi_] * tr_)) / vm
    tau = taus(res["exp_x"].to_numpy(), res["exp_y"].to_numpy())
    res["tau_receiver"] = tau[np.arange(n), col]
    res["tau_best_def"] = np.where(opp, tau, np.inf).min(1)
    res["time_margin"] = res["tau_best_def"] - res["tau_receiver"]
    if lof:
        # lofted contest fields at the expected landing point (lofted q centre): time the ball becomes playable,
        # expected numbers of players of each team in reach then (Spearman arrival probabilities)
        Tl = res["T_centre_lofted"].to_numpy()
        cA, zp = ballp["apex_c"], ctx["z_play"]
        reach = Tl ** 2 / 4 >= zp / (4 * cA)
        t_play = np.where(reach, Tl / 2 + np.sqrt(np.maximum(Tl ** 2 / 4 - zp / (4 * cA), 0)), np.nan)
        te = np.where(reach, t_play, Tl)
        tl = taus(res["exp_x_lofted"].to_numpy(), res["exp_y_lofted"].to_numpy())
        with np.errstate(over="ignore"):
            aa = 1 / (1 + np.exp(beta * (tl - te[:, None])))
        res["land_x"], res["land_y"], res["land_T"] = res["exp_x_lofted"], res["exp_y_lofted"], Tl
        res["t_play"] = t_play
        res["n_att_reach"] = np.where(attm, aa, 0).sum(1)
        res["n_def_reach"] = np.where(opp, aa, 0).sum(1)
        res["p_first_touch_att_lofted"] = res["pteam_lofted_raw"]
    return res


VARIANTS_Q = ["p_raw", "p_maxtraj_raw", "p_trunc_raw", "p_outzero_raw", "p_maxnode_raw", "p_centre_raw"]
VARIANTS_SOFT = VARIANTS_Q + ["p_qmean_raw"]
VARIANTS_MAX = ["p_raw", "p_maxtraj_raw"]
SB_FEATS = P.V4_SECOND_BALL_FEATURES.value


def second_ball_frame(frame, pred):
    f = pd.DataFrame({"n_att_reach": pred["n_att_reach"].to_numpy(), "n_def_reach": pred["n_def_reach"].to_numpy(),
                      "land_x": pred["land_x"].to_numpy(), "land_abs_y": np.abs(pred["land_y"].to_numpy())},
                     index=frame.index)
    return f[SB_FEATS]


def second_ball_fit(ex_tr, pred_tr, cat):
    """Logistic P(passing team recovers | failed lofted pass ending in a loose ball), in-fold."""
    c = pd.Series(cat.reindex(list(map(tuple, ex_tr[KEY].to_numpy()))).to_numpy(), index=ex_tr.index)
    k = (ex_tr["traj_obs"] == "lofted") & c.isin(["F_loose_opponent_recovers", "F_loose_own_team_recovers"])
    Xf = second_ball_frame(ex_tr, pred_tr)[k].to_numpy(float)
    yv = (c[k] == "F_loose_own_team_recovers").astype(int).to_numpy()
    mu_, sd_ = Xf.mean(0), Xf.std(0) + EPS
    lr = LogisticRegression(C=P.V2_PLATT_C.value, max_iter=2000).fit((Xf - mu_) / sd_, yv)
    return {"coef": lr.coef_[0], "icpt": lr.intercept_[0], "mu": mu_, "sd": sd_, "n": int(k.sum()), "rate": yv.mean()}


def second_ball_apply(m, frame, pred):
    Xf = (second_ball_frame(frame, pred).to_numpy(float) - m["mu"]) / m["sd"]
    return 1 / (1 + np.exp(-(Xf @ m["coef"] + m["icpt"])))


def predict_cal(frame, dest, rec, ctx, second_ball=None):
    """predict4 with the fit record's physics, theta, spec and trajectory prior, plus every Platt-calibrated column of
    the record (and p_second_ball when a second-ball model is given)."""
    pr = predict4(frame, dest, rec["par"], rec["theta"], rec["spec"], ctx, rec["pim"])
    for c, ab in rec["platt"].items():
        pr[c.replace("_raw", "_cal")] = v3.platt_apply(pr[c].to_numpy(), ab)
    if second_ball is not None:
        pr["p_second_ball"] = second_ball_apply(second_ball, frame, pr)
    return pr


def fit_job4(job):
    """Worker: fit one model on a training set; in-fold q, trajectory prior, Platt and second-ball model; predict the
    test executed passes (and options)."""
    (label, model, fold, spec, ex_tr, ex_te, o_te, start, maxiter, ctx) = job
    t0 = time.time()
    log(f"start fit {model} {label} {fold}: train {len(ex_tr)} passes, spec {spec}")
    dest = DestQ(ex_tr, ctx, spec["trajs"], spec.get("out")) if spec["agg"] in ("q", "soft") else DestLattice()
    pim = v3.traj_prior_fit(ex_tr)
    pi_tr = v3.traj_prior_apply(pim, ex_tr)
    ft = Fitter4(ex_tr, dest(ex_tr), ctx["PA"], ctx["ballp"], ctx["play"], spec, ctx["scal"], pi_tr,
                 tag=f"{model} {label} {fold}")
    log(f"  rows {len(ft.R['opt'])} ({len(ft.R['opt']) / len(ex_tr):.1f}/pass)")
    par, th, f, info = ft.fit(start, maxiter)
    curv = ft.curvature(par, th, f)
    cols = ft.cols
    del ft
    tr_pred = predict4(ex_tr, dest, par, th, spec, ctx, pim)
    y_tr = ex_tr["succ"].to_numpy()
    variants = {"q": VARIANTS_Q, "soft": VARIANTS_SOFT, "max": VARIANTS_MAX}[spec["agg"]]
    out = {"label": label, "model": model, "fold": fold, "spec": spec, "par": par, "theta": th, "nll": f,
           "info": info, "curv": curv, "n_train": len(ex_tr), "pim": pim, "cols": cols,
           "platt": {c: v3.platt_fit(tr_pred[c].to_numpy(), y_tr) for c in variants},
           "q": getattr(dest, "q", None), "dn": getattr(dest, "dn", None)}
    out["nll_in_raw"] = float(v2.log_loss(y_tr, np.clip(tr_pred["p_raw"], CLIP, 1 - CLIP), labels=[0, 1]))
    out["tr_pred"] = tr_pred[["p_raw", "pi_lofted"]].assign(p_cal=v3.platt_apply(tr_pred["p_raw"].to_numpy(), out["platt"]["p_raw"]))
    sb = second_ball_fit(ex_tr, tr_pred, ctx["cat"]) if "lofted" in spec["trajs"] else None
    out["second_ball"] = sb
    preds = {}
    for name, frame in [("ex_te", ex_te), ("o_te", o_te)]:
        if frame is None or len(frame) == 0:
            continue
        preds[name] = predict_cal(frame, dest, out, ctx, sb)
    out["preds"] = preds
    out["secs_total"] = time.time() - t0
    return out


# ============================================================================================ setup
def setup4(only=None):
    """Data, learned ball / playability / directions and the scalers (rows at the full-data q nodes). With v2.FROZEN
    set (API Mode 2) the ball physics, playability tables and scalers are the run's and nothing is learned."""
    p, PA, o, ballp, bf, cls, btab, bd = v3.prepare(only)
    p = p.loc[:, ~p.columns.duplicated()]
    if only is not None:  # option index of the full data (the v3 lattice is keyed by it)
        bk = v2.base_passes()[KEY]
        ok_ = pd.read_parquet(CACHE / "step2_options.parquet", columns=KEY + ["player_id"]).merge(bk, on=KEY)
        ok_["oidx_full"] = np.arange(len(ok_))
        o = o.merge(ok_, on=KEY + ["player_id"], how="left")
        o["oidx"] = o.pop("oidx_full")
    ex = o[o["is_receiver"]].reset_index(drop=True)
    rc = pd.read_parquet(CACHE / "step2_receptions.parquet")
    bfr = pd.read_parquet(CACHE / "step3v2_ball_frames.parquet")
    dirs = initial_direction(ex, bfr)
    del bfr
    nxt = next_possession(v2.base_passes())
    exd = ex.merge(nxt, on=KEY, how="left")
    cat = pd.Series(outcome_category(exd).to_numpy(), index=pd.MultiIndex.from_frame(exd[KEY]))
    cc = ex.merge(rc[KEY + ["x_rec_event", "y_rec_event"]], on=KEY).merge(dirs, on=KEY)
    cc = cc[(cc["succ"] == 1) & cc["theta_dir"].notna()]
    cc = cc.assign(res=wrap(cc["theta_dir"] - np.arctan2(cc["y_rec_event"] - cc["by"], cc["x_rec_event"] - cc["bx"])))
    dir_res = cc[KEY + ["res", "d_dir"]].reset_index(drop=True)
    ctx = {"PA": PA, "ballp": ballp, "rc": rc[KEY + ["x_rec_event", "y_rec_event"]], "dirs": dirs, "dir_res": dir_res,
           "cat": cat}
    if v2.FROZEN is not None:  # API Mode 2: the run's playability tables and scalers, nothing learned
        ctx.update(play=v2.FROZEN["play"], z_play=v2.FROZEN["z_play"], scal=v2.FROZEN["scal"])
        return p, o, ex, ctx, {"ball": ballp, "traj_classes": cls}, btab
    pl = play_tables(ex, bf, nxt)
    ctx.update(play={"feet": pl["feet"], "head": pl["head"], "all": pl["all"]}, z_play=pl["z_play"])
    dq = DestQ(ex, ctx, ["ground", "lofted"])
    R_ex = v3.build_R(ex, dq(ex), PA, ["ground", "lofted"])
    ctx["scal"] = v3.scalers(R_ex)
    del R_ex
    learned = {"ball": ballp, "traj_classes": cls, "play_n_feet": pl["n_feet"], "play_n_head": pl["n_head"],
               "z_play": pl["z_play"], "dir_noise_full": dq.dn, "q_full": dq.q}
    return p, o, ex, ctx, learned, btab


def make_job4(label, model, fold, spec, ex, o, ctx, maxiter, test_matches=None, with_opts=False, start=None):
    tr = ex if test_matches is None else ex[~ex["match_id"].isin(test_matches)]
    te = None if test_matches is None else ex[ex["match_id"].isin(test_matches)]
    ot = o[o["match_id"].isin(test_matches)] if (with_opts and test_matches is not None) else None
    st = {k: v for k, v in (start or START).items() if k in phys_names(spec)}
    return (label, model, fold, spec, tr, te, ot, st, maxiter, ctx)


def load_fits():
    if FITS_PKL.exists():
        with open(FITS_PKL, "rb") as fh:
            return pickle.load(fh)
    return {}


def save_fits(fits):
    tmp = FITS_PKL.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(fits, fh)
    os.replace(tmp, FITS_PKL)


# ============================================================================================ timing
def timing(n_matches):
    log(f"==== step3v4 TIMING on {n_matches} matches, workers {N_WORKERS}")
    mids = np.sort(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())
    t0 = time.time()
    p, o, ex, ctx, learned, _ = setup4(mids[:n_matches])
    log(f"timing: setup {time.time() - t0:.0f}s, {len(ex)} executed, {len(o)} options")
    pim = v3.traj_prior_fit(ex)
    res = {}
    for model in ["A", "B", "C", "Cmax"]:
        spec = spec_of(model)
        dest = DestQ(ex, ctx, spec["trajs"]) if spec["agg"] == "q" else DestLattice()
        ft = Fitter4(ex, dest(ex), ctx["PA"], ctx["ballp"], ctx["play"], spec, ctx["scal"], v3.traj_prior_apply(pim, ex))
        st = {k: START[k] for k in phys_names(spec)}
        t1 = time.time()
        ft.profile(st)
        t2 = time.time()
        th, f, _ = ft.profile(st)
        t3 = time.time()
        res[model] = t3 - t2
        log(f"timing model {model}: rows {len(ft.R['opt'])} ({len(ft.R['opt']) / len(ex):.1f}/pass), eval {t2 - t1:.2f}s "
            f"(warm {t3 - t2:.2f}s), nll {f:.4f}")
        del ft
    t1 = time.time()
    spec = spec_of("C")
    dest = DestQ(ex, ctx, spec["trajs"])
    st = {k: START[k] for k in phys_names(spec)}
    predict4(o, dest, st, np.r_[np.log(0.5), np.zeros(len(v3.factors_for("C", CLOSING)))], spec, ctx, pim)
    t_pred = time.time() - t1
    scale = 15570 / len(ex)
    ev = {"full": 350, "fold": 350}
    per = {m: res[m] * scale for m in res}
    t_fits = sum(per[m] * (ev["full"] + 5 * 0.8 * ev["fold"]) for m in per)
    t_curv = sum(per[m] * 30 for m in per) * 6
    t_pred_all = t_pred * 155730 / len(o) * (2 + 4 * 6 * 0.3)
    t_sand = per["C"] * 130
    total = (t_fits + t_curv) / N_WORKERS + t_pred_all / N_WORKERS + t_sand + 1800
    log(f"timing extrapolation (assumed evals {ev}): per-eval full data " + ", ".join(f"{m} {v:.1f}s" for m, v in per.items())
        + f"; fits {(t_fits + t_curv) / N_WORKERS / 3600:.1f} h; predictions {t_pred_all / N_WORKERS / 3600:.1f} h; "
          f"sandwich {t_sand / 60:.0f} min; TOTAL ~{total / 3600:.1f} h with {N_WORKERS} workers; lofted iterations "
          f"~{per['B'] * 400 / 60:.0f} min per B variant")


# ============================================================================================ A iterations
V3_C_PHYS = dict(t_react=0.2951, v_max=4.2476, sigma=0.1978, lambda_att=4.1536, kappa_def=0.7041)  # step3v3_params.csv


def fixed_physics_row(label, ex, dest_tbl, spec, ctx, pim, par, extra=None):
    """Factor block fitted in-sample at fixed physics; nll, AUC, mean P (A-iteration table)."""
    t0 = time.time()
    ft = Fitter4(ex, dest_tbl, ctx["PA"], ctx["ballp"], ctx["play"], spec, ctx["scal"], v3.traj_prior_apply(pim, ex),
                 tag=label)
    ch = ft.chunks(par)
    best = None
    for th0 in [ft.theta_default] + ([np.r_[-4.7, np.zeros(len(ft.theta_default) - 1)]] if not ft.logit else []):
        th, f = ft.fit_mu(ch, th0)
        if best is None or f < best[1]:
            best = (th, f)
    th, f = best
    if ft.logit:
        z = np.log(ch / (1 - ch)) + ft.X @ th
        Pr = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        p = ft.agg.p(Pr)
    else:
        k = ft.X.shape[1]
        mu = np.exp(np.clip(ft.X @ th[:k], -30, 10))
        Pr, _ = v2.p_of_mu(ch, mu, len(ft.R["opt"]))
        p = ft.agg.p(Pr, float(np.exp(th[k]))) if ft.soft else ft.agg.p(Pr)
    y = ft.y
    lo = (ex["traj_obs"] == "lofted").to_numpy()
    names = ft.mu_names
    row = {"step": "fixed v3 C physics", "variant": label, "channel": spec.get("channel"), "aggregator": spec["agg"],
           "n_passes": len(y), "rows_per_pass": len(ft.R["opt"]) / len(y), "nll_mean": f, "auc": roc_auc_score(y, p),
           "auc_lofted": roc_auc_score(y[lo], p[lo]), "mean_p": p.mean(), "obs_rate": y.mean(),
           "factor_block_first": th[0], "lofted_coef": th[names.index("lofted")] if "lofted" in names else np.nan,
           "gamma": float(np.exp(th[-1])) if ft.soft else np.nan,
           "AT_BOUND": ";".join(factor_at_bound(th, names)), "secs": time.time() - t0, **(extra or {})}
    log("A-iteration", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return row, p


def aiter_stage(args):
    """A-iterations (destination aggregation and factor channel), reproducible log for the diagnostics."""
    log("==== step3v4 A-ITER start", vars(args))
    mids = np.sort(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())
    rows = []
    fits = load_fits()
    if "aiter_fixed" not in fits:
        p, o, ex, ctx, learned, _ = setup4(mids[:P.V4_AITER_MATCHES_FIXED.value])
        pim = v3.traj_prior_fit(ex)
        par = {**V3_C_PHYS, "h_att": START["h_att"], "h_def": START["h_def"]}
        lat = DestLattice()(ex)
        for ch in ["hazard", "logit"]:
            for out in ["zero", "truncate"]:
                dq = DestQ(ex, ctx, ["ground", "lofted"], out)
                spec = {**spec_of("C", play="single", agg="q", channel=ch), "out": out}
                rows.append(fixed_physics_row(f"q expectation, outside nodes {out}", ex, dq(ex), spec, ctx, pim, par)[0])
                if out == "truncate":
                    nd = dq.all_nodes(ex)
                    core = inside_only({k: v[nd["comp"] == 0] for k, v in nd.items()}, "truncate")
                    rows.append(fixed_physics_row("q core component only (truncated)", ex, core, spec, ctx, pim, par)[0])
                    cen = {k: v[nd["is_centre"] & nd["inside"]] for k, v in nd.items()}
                    cen["w"] = np.ones(len(cen["w"]))
                    rows.append(fixed_physics_row("single destination at q's centre", ex, cen, spec, ctx, pim, par)[0])
                    rows.append(fixed_physics_row("max over q's nodes", ex, dq(ex), {**spec, "agg": "max"}, ctx, pim, par)[0])
                    if ch == "hazard":
                        rows.append(fixed_physics_row("passer choice q P^g, g learned (max <-> expectation)", ex, dq(ex),
                                                      {**spec, "agg": "soft"}, ctx, pim, par)[0])
                    for core_n, tail_n in [(3, 3), (5, 5)]:
                        dd = inside_only(dq.all_nodes(ex, core_n, tail_n), "truncate")
                        rows.append(fixed_physics_row(f"q expectation (truncated), quadrature core {core_n}x{core_n} "
                                                      f"tail {tail_n}x{tail_n}", ex, dd, spec, ctx, pim, par)[0])
            rows.append(fixed_physics_row("v3 lattice max", ex, lat, {**spec_of("Cmax", play="single", channel=ch)},
                                          ctx, pim, par)[0])
        fits["aiter_fixed"] = pd.DataFrame(rows)
        save_fits(fits)
        del p, o, ex, ctx
    fixed = fits["aiter_fixed"]
    # refits (physics + factor block) on a match subset
    refit_specs = [("hazard, q expectation (truncated)", spec_of("C", play="single", agg="q", channel="hazard")),
                   ("hazard, v3 lattice max", spec_of("Cmax", play="single", channel="hazard")),
                   ("hazard, passer choice q P^g", spec_of("C", play="single", agg="soft", channel="hazard")),
                   ("logit, q expectation (truncated)", spec_of("C", play="single", agg="q", channel="logit")),
                   ("logit, v3 lattice max", spec_of("Cmax", play="single", channel="logit")),
                   ("logit0, q expectation (truncated)", spec_of("C", play="single", agg="q", channel="logit0")),
                   ("logit0, v3 lattice max", spec_of("Cmax", play="single", channel="logit0"))]
    ar = fits.setdefault("aiter_refit", {})
    todo = [(nm, s) for nm, s in refit_specs if nm not in ar]
    if todo:
        p, o, ex, ctx, learned, _ = setup4(mids[:P.V4_AITER_MATCHES_REFIT.value])
        jobs = [make_job4(nm, "C", "aiter", s, ex, o, ctx, args.maxiter_iter) for nm, s in todo]

        def rec(r):
            ar[r["label"]] = r
            save_fits(fits)
            log(*fit_report_line(("aiter", r["label"]), r))
        del p, o
        v3.run_pool(fit_job4, jobs, N_WORKERS, rec)
    else:
        ex = setup4(mids[:P.V4_AITER_MATCHES_REFIT.value])[2]
    rrows = []
    y = ex["succ"].to_numpy()
    lo = (ex["traj_obs"] == "lofted").to_numpy()
    for nm, s in refit_specs:
        r = ar[nm]
        names = factor_names(r["cols"], r["spec"])
        pr = r["tr_pred"]["p_raw"].to_numpy()
        rrows.append({"step": f"refit on {P.V4_AITER_MATCHES_REFIT.value} matches", "variant": nm, "channel": s["channel"],
                      "aggregator": s["agg"], "n_passes": r["n_train"], "nll_mean": r["nll"], "auc": roc_auc_score(y, pr),
                      "auc_lofted": roc_auc_score(y[lo], pr[lo]), "mean_p": pr.mean(), "obs_rate": y.mean(),
                      "factor_block_first": r["theta"][0],
                      "lofted_coef": r["theta"][names.index("lofted")] if "lofted" in names else np.nan,
                      "gamma": float(np.exp(r["theta"][-1])) if s["agg"] == "soft" else np.nan,
                      "AT_BOUND": ";".join(at_bound(r["par"]) + factor_at_bound(r["theta"], names)),
                      "NOT_IDENTIFIED": ";".join(c["param"] for c in r["curv"] if c["flag"]),
                      "converged": r["info"]["converged"], "nfev": r["info"]["nfev"],
                      **{k: round(v, 4) for k, v in r["par"].items()}})
    tab = pd.concat([fixed, pd.DataFrame(rrows)], ignore_index=True)
    tab.to_csv(OUTPUT_DIR / "step3v4_A_iterations.csv", index=False)
    log("A iterations\n" + tab.round(4).to_string())
    show = ["step", "variant", "channel", "nll_mean", "auc", "auc_lofted", "mean_p", "factor_block_first", "lofted_coef",
            "gamma", "AT_BOUND"] + [c for c in ["NOT_IDENTIFIED", "t_react", "v_max", "sigma", "lambda_att", "kappa_def"]
                                    if c in tab.columns]
    md("## A-iterations: aggregation over destinations and factor channel (`--stage aiter`)\n\n"
       "In-sample, factor block (hazard channel: log mu0 + factors on the receiver's miscontrol hazard, v3; logit "
       "channel: intercept + factors on the log-odds of the physical P at each destination) fitted by maximum "
       f"likelihood. Top rows: physics fixed at the v3 C full fit, first {P.V4_AITER_MATCHES_FIXED.value} matches. "
       f"Bottom rows: physics + factor block refitted (cold Nelder-Mead) on the first {P.V4_AITER_MATCHES_REFIT.value} "
       "matches (`step3v4_A_iterations.csv`):\n\n" + tbl(tab[show].set_index(["step", "variant", "channel"]), 4))
    return tab


# ============================================================================================ D: pass availability
AVAIL_PQ = CACHE / "step3v4_avail.parquet"


def _passer_state_match(args):
    """Incoming ball velocity before the passer's first touch, passer displacement over the possession (tracking)."""
    mid, q = args
    ta = tracking_arrays(int(mid))
    W = P.V4_INCOMING_WINDOW_FRAMES.value
    rows = []
    for r in q.itertuples(index=False):
        s = int(r.attack_sign)
        fs, fe = int(r.frame_start), int(r.frame_end)
        b1, b0 = ta.ball[fs, :2] * s, ta.ball[max(fs - W, 0), :2] * s
        vin = (b1 - b0) / (W / FPS) if (fs - W >= 0 and ta.period[fs] == ta.period[fs - W]) else np.array([np.nan, np.nan])
        j = np.flatnonzero(ta.player_ids == r.player_id)
        d = np.array([np.nan, np.nan])
        if len(j):
            d = (ta.xy[fe, j[0]] - ta.xy[fs, j[0]]) * s
        rows.append((mid, r.event_id, vin[0], vin[1], d[0], d[1]))
    return pd.DataFrame(rows, columns=KEY + ["vin_x", "vin_y", "disp_x", "disp_y"])


def incoming_angle(ang: np.ndarray, vin_x: pd.Series | np.ndarray, vin_y: pd.Series | np.ndarray) -> np.ndarray:
    """|angle between the pass and the incoming ball| (0 = continue the ball's path); NaN when the incoming velocity is
    0 (a still ball has no direction) or missing."""
    vx, vy = np.asarray(vin_x, float), np.asarray(vin_y, float)
    th = np.abs(wrap(np.asarray(ang, float) - np.arctan2(vy, vx)))
    return np.where(np.hypot(vx, vy) > 0, th, np.nan)


def avail_frame(p, o, PA):
    """Per option: pass direction relative to the incoming ball, the passer velocity and the possession displacement,
    and the passer state (one-touch, speed, pressure, possession duration). Geometry and passer state only."""
    q = p[KEY + ["frame_start", "frame_end", "attack_sign", "player_id"]]
    parts = v3.run_pool(_passer_state_match, [(m, g) for m, g in q.groupby("match_id")], 1)
    st = pd.concat(parts, ignore_index=True)
    pp = p[KEY + ["frame_start", "frame_end", "one_touch", "press_log_dist", "passer_speed", "pidx"]].merge(st, on=KEY)
    ps = np.argmax(PA["is_passer"], axis=1)
    rr = np.arange(len(PA["x"]))
    pv = pd.DataFrame({"pidx": rr, "pvx": PA["vx"][rr, ps], "pvy": PA["vy"][rr, ps]})
    pp = pp.merge(pv, on="pidx")
    pp["dur_s"] = (pp["frame_end"] - pp["frame_start"]) / FPS
    f = o[KEY + ["player_id", "oidx", "is_receiver", "x", "y", "bx", "by", "dist", "sc_xpass_completion"]].merge(
        pp.drop(columns="pidx"), on=KEY)
    dx, dy = f["x"] - f["bx"], f["y"] - f["by"]
    ang = np.arctan2(dy, dx)
    f["th_in"] = incoming_angle(ang, f["vin_x"], f["vin_y"])
    f["th_v"] = np.abs(wrap(ang - np.arctan2(f["pvy"], f["pvx"])))           # 0 = where the passer is moving
    f["th_disp"] = np.abs(wrap(ang - np.arctan2(f["disp_y"], f["disp_x"])))
    f["in_speed"] = np.hypot(f["vin_x"], f["vin_y"])
    f["disp_m"] = np.hypot(f["disp_x"], f["disp_y"])
    f["one_touch"] = f["one_touch"].astype(float)
    return f.sort_values(KEY + ["player_id"]).reset_index(drop=True)


def avail_scaling(f: pd.DataFrame) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    """Knots of the log-distance spline and the passer-state scalings of avail_design, from the chosen options."""
    c = f[f["is_receiver"].to_numpy(bool)]
    scal = {"press": (float(c["press_log_dist"].mean()), float(c["press_log_dist"].std())),
            "dur": (float(np.log(c["dur_s"].clip(lower=0.1)).mean()), float(np.log(c["dur_s"].clip(lower=0.1)).std()))}
    knots = np.quantile(np.log(c["dist"].clip(lower=0.5)), P.V4_AVAIL_KNOT_QUANTILES.value)
    return knots, scal


def avail_design(f, knots, scal, part="all"):
    """Columns: angular von Mises-type terms (cos k theta) whose concentration depends linearly on the passer state;
    natural-spline log distance (+ interactions). part 'nodist' drops the distance terms (executability score)."""
    cols, X = [], []
    has_in = f["in_speed"].notna().to_numpy() & f["th_in"].notna().to_numpy()
    has_v = f["th_v"].notna().to_numpy()
    zst = {"1": np.ones(len(f)), "one_touch": f["one_touch"].to_numpy(),
           "press": (f["press_log_dist"].to_numpy() - scal["press"][0]) / scal["press"][1],
           "dur": (np.log(f["dur_s"].clip(lower=0.1)).to_numpy() - scal["dur"][0]) / scal["dur"][1]}
    for k in range(1, P.V4_AVAIL_HARMONICS.value + 1):
        cin = np.where(has_in, np.cos(k * np.nan_to_num(f["th_in"].to_numpy())), 0.0)
        cv = np.where(has_v, np.cos(k * np.nan_to_num(f["th_v"].to_numpy())), 0.0)
        for zn in ["1", "one_touch", "press", "dur"]:
            X.append(cin * zst[zn]); cols.append(f"cos{k}_in x {zn}")
            X.append(cv * zst[zn]); cols.append(f"cos{k}_vel x {zn}")
        X.append(cin * np.nan_to_num(f["in_speed"].to_numpy())); cols.append(f"cos{k}_in x ball_speed")
        X.append(cv * f["passer_speed"].to_numpy()); cols.append(f"cos{k}_vel x passer_speed")
    if part == "all":
        ld = np.log(f["dist"].clip(lower=0.5).to_numpy())
        for i, b in enumerate(ns_basis(ld, knots)):
            X.append(b); cols.append(f"dist_spline{i}")
        for zn in ["one_touch", "press", "dur"]:
            X.append(ld * zst[zn]); cols.append(f"logdist x {zn}")
        X.append(ld * f["passer_speed"].to_numpy()); cols.append("logdist x passer_speed")
    return np.column_stack(X), cols


def ns_basis(x, knots):
    """Natural cubic spline basis (truncated-power form, linear beyond the boundary knots): x and K - 2 terms."""
    k = np.asarray(knots)
    K = len(k)

    def d(j):
        return (np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[-1], 0) ** 3) / (k[-1] - k[j])
    out = [x]
    for j in range(K - 2):
        out.append(d(j) - d(K - 2))
    return out


def clogit_nll(beta, X, grp, ych, wts=None, per_pass=False):
    """Conditional logit over options of each pass (grp = pass index, sorted); ych = chosen option flag."""
    u = X @ beta
    m = np.maximum.reduceat(u, np.r_[0, np.flatnonzero(np.diff(grp)) + 1])
    starts = np.r_[0, np.flatnonzero(np.diff(grp)) + 1]
    gi = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(u)]))
    e = np.exp(u - m[gi])
    S = np.bincount(gi, e)
    pr = e / S[gi]
    xbar = np.column_stack([np.bincount(gi, pr * X[:, j]) for j in range(X.shape[1])])
    ll = np.log(np.maximum(pr[ych], 1e-300))
    sc = X[ych] - xbar
    if per_pass:
        return ll, sc, pr, gi, xbar
    w = np.ones(len(ll)) if wts is None else wts
    return -(w * ll).sum() / w.sum(), -(w[:, None] * sc).sum(0) / w.sum()


def clogit_fit(X, grp, ych, wts=None):
    r = minimize(clogit_nll, np.zeros(X.shape[1]), args=(X, grp, ych, wts), jac=True, method="L-BFGS-B",
                 options={"maxiter": 2000})
    return r.x, r.fun, bool(r.success)


def clogit_cov(beta, X, grp, ych, match_of_pass):
    ll, sc, pr, gi, xbar = clogit_nll(beta, X, grp, ych, per_pass=True)
    Xc = X - xbar[gi]
    H = (Xc * pr[:, None]).T @ Xc
    Sm = pd.DataFrame(sc).groupby(match_of_pass).sum().to_numpy()
    Hi = np.linalg.pinv(H)
    return Hi, Hi @ (Sm.T @ Sm) @ Hi, float(np.linalg.eigvalsh(H).min())


def softmax_grp(u, grp):
    starts = np.r_[0, np.flatnonzero(np.diff(grp)) + 1]
    gi = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(u)]))
    m = np.maximum.reduceat(u, starts)
    e = np.exp(u - m[gi])
    return e / np.bincount(gi, e)[gi], gi


def choice_metrics(pr, f, label):
    ch = f["is_receiver"].to_numpy()
    grp = f["pass_i"].to_numpy()
    rank = f.assign(pr=pr).groupby("pass_i")["pr"].rank(ascending=False, method="first").to_numpy()
    return {"model": label, "n_passes": int(ch.sum()), "log_loss": float(-np.mean(np.log(np.maximum(pr[ch], 1e-300)))),
            "top1": float((rank[ch] <= 1).mean()), "top3": float((rank[ch] <= 3).mean()),
            "mean_options": float(np.mean(np.bincount(grp)))}


def avail_features() -> pd.DataFrame:
    """Block-D option features (avail_frame) of the passes with exactly one receiver; geometry and passer state only."""
    p, PA, o, ballp, bf, cls, btab, bd = v3.prepare()
    p = p.loc[:, ~p.columns.duplicated()]
    f = avail_frame(p, o, PA)
    return f[f.groupby(KEY)["is_receiver"].transform("sum") == 1].reset_index(drop=True)


def avail_stage(args):
    t_start = time.time()
    log("==== step3v4 AVAIL (block D) start")
    f = avail_features()
    f["pass_i"] = f.groupby(KEY, sort=False).ngroup()
    matches = np.sort(f["match_id"].unique())
    fold_of = v2.make_folds(matches, P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    f["fold"] = f["match_id"].map(fold_of)
    ch = f["is_receiver"].to_numpy()
    # ---------------- D1 diagnostics (chosen pass vs all options)
    c = f[ch].copy()
    deg = np.degrees

    def dsum(g, by, lv):
        out = {"by": by, "level": str(lv), "n": len(g)}
        for a, nm in [("th_in", "incoming_ball"), ("th_v", "passer_velocity"), ("th_disp", "passer_displacement")]:
            x = g[a].dropna()
            out[f"{nm}_n"] = len(x)
            out[f"{nm}_med_deg"] = deg(x.median()) if len(x) else np.nan
            out[f"{nm}_share_lt45"] = (x < np.pi / 4).mean() if len(x) else np.nan
            out[f"{nm}_share_gt135"] = (x > 3 * np.pi / 4).mean() if len(x) else np.nan
            out[f"{nm}_mean_cos"] = np.cos(x).mean() if len(x) else np.nan
        return out
    rows = [dsum(c, "all chosen", "all")]
    allopt = dsum(f, "all options (reference)", "all")
    rows.append(allopt)
    c["speed_band"] = pd.cut(c["passer_speed"], [-0.1, 1, 2, 4, 6, 20])
    c["press_band"] = pd.qcut(c["press_log_dist"], 3, labels=["near", "mid", "far"])
    c["dur_band"] = pd.cut(c["dur_s"], [-0.1, 0.5, 1, 2, 4, 1000])
    c["ball_speed_band"] = pd.cut(c["in_speed"], [-0.1, 3, 8, 15, 100])
    for by in ["one_touch", "speed_band", "press_band", "dur_band", "ball_speed_band"]:
        for lv, g in c.groupby(by, observed=True):
            rows.append(dsum(g, by, lv))
    for (ot, sb), g in c.groupby(["one_touch", "speed_band"], observed=True):
        rows.append(dsum(g, "one_touch x speed_band", f"{int(ot)} | {sb}"))
    d1 = pd.DataFrame(rows)
    d1.to_csv(OUTPUT_DIR / "step3v4_D1_angles.csv", index=False)
    log("D1\n" + d1.round(3).to_string())
    # ---------------- D2 conditional logit, 5 grouped folds (+ full fit)
    knots, scal = avail_scaling(f)
    X, cols = avail_design(f, knots, scal)
    Xn, cols_n = avail_design(f, knots, scal, part="nodist")
    Xd, cols_d = X[:, [cols.index(x) for x in cols if x.startswith("dist_spline")]], [x for x in cols if x.startswith("dist_spline")]
    grp = f["pass_i"].to_numpy()
    oof = {nm: np.zeros(len(f)) for nm in ["full", "distance_only", "uniform"]}
    frows = []
    for fo in range(P.V2_N_FOLDS.value):
        tr = (f["fold"] != fo).to_numpy()
        te = ~tr
        for nm, XX in [("full", X), ("distance_only", Xd)]:
            b, v, ok = clogit_fit(XX[tr], grp[tr], ch[tr])
            pr, _ = softmax_grp(XX[te] @ b, grp[te])
            oof[nm][te] = pr
            frows.append({"model": nm, "fold": fo, "nll_in": v, "converged": ok,
                          "nll_out": float(-np.mean(np.log(pr[ch[te]]))), **(dict(zip(cols, b)) if nm == "full" else {})})
            log(f"D2 fold {fo} {nm}: nll in {v:.4f} out {frows[-1]['nll_out']:.4f} converged {ok}")
    oof["uniform"] = 1.0 / np.bincount(grp)[grp]
    ftab = pd.DataFrame(frows)
    ftab.to_csv(OUTPUT_DIR / "step3v4_D2_folds.csv", index=False)
    val = pd.DataFrame([choice_metrics(oof[k], f, k) for k in ["uniform", "distance_only", "full"]])
    beta, vfull, okf = clogit_fit(X, grp, ch)
    Hi, Vs, eig = clogit_cov(beta, X, grp, ch, f.loc[ch, "match_id"].to_numpy())
    se_m, se_s = np.sqrt(np.diag(Hi)), np.sqrt(np.diag(Vs))
    coef = pd.DataFrame({"term": cols, "estimate": beta, "se_model": se_m, "se_sandwich_cluster": se_s,
                         "lo95": beta - 1.96 * se_s, "hi95": beta + 1.96 * se_s,
                         "NOT_IDENTIFIED": np.where(se_m > P.V3_FLAT_SE.value, "NOT_IDENTIFIED", ""),
                         "min_eig_H": eig, "converged": okf})
    coef.to_csv(OUTPUT_DIR / "step3v4_D2_coefficients.csv", index=False)
    # learned curves (utility vs angle for given passer states), delta-method sandwich CIs
    crow = []
    grid = np.radians(np.arange(0, 181, 15))
    for angle, states in [("in", [dict(one_touch=0, ball_speed=s) for s in [5, 10, 15]] + [dict(one_touch=1, ball_speed=s) for s in [5, 10, 15]]),
                          ("vel", [dict(one_touch=ot, passer_speed=s) for ot in [0, 1] for s in [0, 2, 4, 6]])]:
        for stt in states:
            for th in grid:
                g = np.zeros(len(cols))
                for k in range(1, P.V4_AVAIL_HARMONICS.value + 1):
                    ck = np.cos(k * th) - 1.0  # relative to theta = 0
                    g[cols.index(f"cos{k}_{angle} x 1")] = ck
                    g[cols.index(f"cos{k}_{angle} x one_touch")] = ck * stt["one_touch"]
                    if angle == "in":
                        g[cols.index(f"cos{k}_in x ball_speed")] = ck * stt["ball_speed"]
                    else:
                        g[cols.index(f"cos{k}_vel x passer_speed")] = ck * stt["passer_speed"]
                u, se = g @ beta, float(np.sqrt(g @ Vs @ g))
                crow.append({"angle": "incoming ball" if angle == "in" else "passer velocity",
                             "state": str(stt), "theta_deg": float(np.degrees(th)), "delta_utility_vs_0deg": u,
                             "lo95": u - 1.96 * se, "hi95": u + 1.96 * se})
    curves = pd.DataFrame(crow)
    curves.to_csv(OUTPUT_DIR / "step3v4_D2_curves.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, a in enumerate(["incoming ball", "passer velocity"]):
        for stt, g in curves[curves["angle"] == a].groupby("state", sort=False):
            ax[i].plot(g["theta_deg"], g["delta_utility_vs_0deg"], label=stt)
            ax[i].fill_between(g["theta_deg"], g["lo95"], g["hi95"], alpha=0.12)
        ax[i].set_xlabel(f"angle between pass and {a} (deg)")
        ax[i].set_ylabel("utility relative to 0 deg (log-odds of choice)")
        ax[i].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step3v4_D2_curves.png", dpi=120)
    plt.close(fig)
    # ---------------- D3 outputs: OOF p_avail and executability (distance partialled out) per option
    ex_oof = np.zeros(len(f))
    for fo in range(P.V2_N_FOLDS.value):
        tr, te = (f["fold"] != fo).to_numpy(), (f["fold"] == fo).to_numpy()
        b, _, _ = clogit_fit(X[tr], grp[tr], ch[tr])
        bn = b[[cols.index(x) for x in cols_n]]
        ex_oof[te], _ = softmax_grp(Xn[te] @ bn, grp[te])
    pfull, _ = softmax_grp(X @ beta, grp)
    pexec_full, _ = softmax_grp(Xn @ beta[[cols.index(x) for x in cols_n]], grp)
    av = f[KEY + ["player_id", "oidx", "is_receiver", "fold", "th_in", "th_v", "th_disp", "in_speed", "dur_s",
                  "passer_speed", "one_touch", "press_log_dist", "dist"]].assign(p_avail_oof=oof["full"], p_avail_full=pfull,
                                                       p_exec_oof=ex_oof, p_exec_full=pexec_full,
                                                       p_avail_distonly_oof=oof["distance_only"])
    av.to_parquet(AVAIL_PQ, index=False)
    val = pd.concat([val, pd.DataFrame([choice_metrics(ex_oof, f, "executability only (no distance terms)")])],
                    ignore_index=True)
    val.to_csv(OUTPUT_DIR / "step3v4_D3_validation.csv", index=False)
    # SkillCorner passing options
    sco = pd.read_parquet(CACHE / "step2_options.parquet", columns=KEY + ["player_id", "sc_po_score", "sc_po_predicted"]).merge(av[KEY + ["player_id", "p_avail_oof", "is_receiver"]], on=KEY + ["player_id"])
    sco["sc_in_set"] = sco["sc_po_score"] > P.STEP2_SC_OPTION_SCORE.value
    sco["our_rank"] = sco.groupby(KEY)["p_avail_oof"].rank(ascending=False, method="first")
    k_sc = sco.groupby(KEY)["sc_in_set"].transform("sum")
    has = sco["sc_po_score"].notna()
    from scipy.stats import spearmanr
    within = sco[has].groupby(KEY).apply(lambda g: spearmanr(g["p_avail_oof"], g["sc_po_score"])[0] if len(g) > 2 else np.nan,
                                         include_groups=False)
    rec = sco[sco["is_receiver"]]
    scc = pd.DataFrame([{
        "options per pass, ours": sco.groupby(KEY).size().mean(),
        "SkillCorner set size per pass (score > 0.6)": sco.groupby(KEY)["sc_in_set"].sum().mean(),
        "receiver in SkillCorner set": rec["sc_in_set"].mean(),
        "receiver in our top 1 / top 3 (OOF)": f"{(rec['our_rank'] <= 1).mean():.3f} / {(rec['our_rank'] <= 3).mean():.3f}",
        "receiver in our top k, k = SkillCorner set size of the pass": (rec["our_rank"] <= k_sc[rec.index]).mean(),
        "share of SkillCorner-set options inside our top k (same k)": (sco.loc[sco["sc_in_set"], "our_rank"] <= k_sc[sco["sc_in_set"]]).mean(),
        "AUC of p_avail for 'in SkillCorner set' (options with an SC score)": roc_auc_score(sco.loc[has, "sc_in_set"], sco.loc[has, "p_avail_oof"]),
        "within-pass Spearman p_avail vs SC score, median (passes with >2 scored options)": within.median(),
        "options with an SC score": float(has.mean())}]).T.rename(columns={0: "value"})
    scc.to_csv(OUTPUT_DIR / "step3v4_D3_skillcorner.csv")
    log("D3\n" + val.round(4).to_string() + "\n" + scc.to_string())
    md("## D. Pass availability (choice model from the passer's dynamic state; `--stage avail`)\n\n"
       "Added at the user's request after the A / B diagnoses. Features are execution geometry and passer state only "
       "(no option value, success probability, opponents near the receiver or pitch-zone value), so the model learns "
       "physical executability, not tactical preference. Angles are between the pass direction (ball -> receiver at "
       f"the pass frame) and (a) the incoming ball velocity over the {P.V4_INCOMING_WINDOW_FRAMES.value} frames before "
       "the passer's first touch (`frame_start`), (b) the passer's velocity at the pass frame (orientation proxy), "
       "(c) the passer's displacement over the possession. Possession duration stands in for the number of touches "
       "(touch counts are not in the events).\n\n"
       "**D1. Chosen-pass angles** (`step3v4_D1_angles.csv`; median angle in degrees, share within 45 deg, share "
       "beyond 135 deg, mean cosine; 'all options' = every teammate in the option set, the reference):\n\n"
       + tbl(d1.set_index(["by", "level"]), 3)
       + "\n\n**D2. Conditional logit over the option set** (multinomial over the teammates of each pass; von "
       f"Mises-type angular terms cos(k theta), k <= {P.V4_AVAIL_HARMONICS.value}, whose concentration depends "
       "linearly on one_touch, pressure (nearest-opponent log distance), possession duration and the incoming-ball / "
       "passer speed; natural-spline log distance plus interactions; unpenalised maximum likelihood). Coefficients "
       "with model-based and cluster-robust sandwich SEs (`step3v4_D2_coefficients.csv`), per-fold fits "
       "(`step3v4_D2_folds.csv`), learned curves with sandwich 95% bands (`step3v4_D2_curves.csv`, "
       "`step3v4_D2_curves.png`):\n\n" + tbl(coef.set_index("term")[["estimate", "se_model", "se_sandwich_cluster",
                                                                     "lo95", "hi95", "NOT_IDENTIFIED"]], 3)
       + "\n\nPer fold:\n\n" + tbl(ftab[["model", "fold", "nll_in", "nll_out", "converged"]].set_index(["model", "fold"]), 4)
       + "\n\nLearned angular curves (utility relative to 0 deg; selected angles):\n\n"
       + tbl(curves[curves["theta_deg"].isin([0, 45, 90, 135, 180])].pivot_table(
           index=["angle", "state"], columns="theta_deg", values="delta_utility_vs_0deg"), 2)
       + "\n\n**D3. Validation** (out of fold, 5 grouped folds; `step3v4_D3_validation.csv`):\n\n"
       + tbl(val.set_index("model"), 4) + "\n\nAgreement with SkillCorner's passing options "
       "(`step3v4_D3_skillcorner.csv`):\n\n" + tbl(scc, 3))
    log(f"==== AVAIL done in {time.time() - t_start:.0f}s")


# ============================================================================================ lofted iterations
ITER_VARIANTS = [
    ("L0_single_playability", "B", dict(play="single"), "v3 lofted playability (one w(z) = survival of all "
                                                        "lofted contact heights) and a lofted log-odds term, with "
                                                        "the v4 destination expectation"),
    ("L1_team_playability", "B", dict(play="team"), "team-specific playability w_T(z) = (1 - h_T) S_feet + h_T S_head, "
                                                    "header propensities h_att, h_def learned (aerial contest)"),
]


def slice_metrics(ex, p, label):
    rows = []
    sc = ex["player_targeted_xpass_completion"].notna().to_numpy()
    g = ex[sc].assign(pp=p[sc])
    for by, lv, msk in [("all", "all", np.ones(len(g), bool)), ("traj_obs", "lofted", (g["traj_obs"] == "lofted").to_numpy()),
                        ("is_header", "1.0", (g["is_header"] == 1).to_numpy()),
                        ("tband", "0-10", (g["dist"] < 10).to_numpy())]:
        m = v3.metrics(g.loc[msk, "pp"].to_numpy(), g.loc[msk, "succ"].to_numpy())
        rows.append({"variant": label, "by": by, "level": lv, "n": int(msk.sum()), "auc": m["auc"], "ece_10": m["ece_10"],
                     "cal_slope": m["cal_slope"], "log_loss": m["log_loss"]})
    return rows


def iter_stage(args):
    log("==== step3v4 ITER start", vars(args), f"workers {N_WORKERS}")
    p, o, ex, ctx, learned, _ = setup4()
    fits = load_fits()
    it = fits.setdefault("iter", {})
    jobs = []
    for name, model, kw, why in ITER_VARIANTS:
        if name in it or args.iter_tabulate_only:
            continue
        spec = {**spec_of(model), **kw}
        jobs.append(make_job4(name, model, "all", spec, ex, o, ctx, args.maxiter_iter))

    def rec(r):
        it[r["label"]] = r
        save_fits(fits)
        log(*fit_report_line(("iter", r["label"]), r))
    del p, o
    import gc
    gc.collect()
    v3.run_pool(fit_job4, jobs, N_WORKERS, rec)
    rows, mrows = [], []
    base = None
    for name, model, kw, why in ITER_VARIANTS:
        if name not in it:  # stopped before Nelder-Mead terminated: best trace line of the run log (no curvature)
            rows.append(trace_row_from_log(name, why))
            continue
        r = it[name]
        k_ph, k_mu = len(r["par"]), len(r["theta"]) - (1 if r["spec"].get("channel") == "logit0" else 0)
        tot = -r["nll"] * r["n_train"]
        if base is None:
            base = (tot, k_ph + k_mu)
        lofted_beta = r["theta"][r["cols"].index("lofted") + 1] if "lofted" in r["cols"] else np.nan
        rows.append({"iteration": name, "what changed": why, "n_params": k_ph + k_mu, "total_loglik": tot,
                     "delta_loglik_vs_L0": tot - base[0], "delta_AIC_vs_L0": -2 * (tot - base[0]) + 2 * (k_ph + k_mu - base[1]),
                     "lofted_beta": lofted_beta, "AT_BOUND": ";".join(at_bound(r["par"]) + factor_at_bound(r["theta"], factor_names(r["cols"], r["spec"]))),
                     "NOT_IDENTIFIED": ";".join(c["param"] for c in r["curv"] if c["flag"]), "converged": r["info"]["converged"],
                     "nfev": r["info"]["nfev"], **{k: round(v, 4) for k, v in r["par"].items()}})
        mrows += slice_metrics(ex, r["tr_pred"]["p_cal"].to_numpy(), name)
    itab, mtab = pd.DataFrame(rows), pd.DataFrame(mrows)
    itab["delta_loglik_vs_L0"] = itab["total_loglik"] - itab["total_loglik"].iloc[0]
    itab["delta_AIC_vs_L0"] = -2 * itab["delta_loglik_vs_L0"] + 2 * (itab["n_params"] - itab["n_params"].iloc[0])
    itab.to_csv(OUTPUT_DIR / "step3v4_lofted_iterations.csv", index=False)
    mtab.to_csv(OUTPUT_DIR / "step3v4_lofted_iterations_slices.csv", index=False)
    log("lofted iterations\n" + itab.round(4).to_string() + "\n" + mtab.round(4).to_string())
    # conditional profile of the lofted coefficient (physics fixed at each fit, rest of the mu block re-optimised),
    # including values outside its bound to locate the optimum (evidence, not a fit)
    prof = []
    for name, model, kw, why in ITER_VARIANTS:
        if name not in it:
            continue
        r = it[name]
        if "lofted" not in r["cols"]:
            continue
        key = ("profile", name)
        if key not in fits:
            fits[key] = lofted_beta_profile(ex, ctx, r, P.V4_BETA_PROFILE_GRID.value)
            save_fits(fits)
        prof.append(fits[key].assign(iteration=name))
    ptab = pd.concat(prof, ignore_index=True) if prof else pd.DataFrame()
    ptab.to_csv(OUTPUT_DIR / "step3v4_lofted_beta_profile.csv", index=False)
    log("lofted beta profile\n" + ptab.round(4).to_string())
    md("## Lofted iterations (`--stage iter`, model B, full data)\n\n"
       "Each row is a cold Nelder-Mead fit of model B (physics + mu block with the lofted factor) on all 15,570 "
       "executed passes with the v4 destination expectation (`step3v4_lofted_iterations.csv`); rule (iv): keep a "
       "change if delta AIC < 0 (log-lik gain > 2 per added parameter) and no new parameter at a bound:\n\n"
       + tbl(itab.set_index("iteration"), 4)
       + "\n\nIn-sample slice metrics after in-sample Platt (passes with SkillCorner; "
       "`step3v4_lofted_iterations_slices.csv`; the OOF numbers of the final model are in the final section):\n\n"
       + tbl(mtab.set_index(["variant", "by", "level"]), 4)
       + "\n\nConditional profile of the lofted coefficient (physics fixed at each fit, other mu-block coefficients "
       "re-optimised; values beyond the bound +5 only to locate the optimum; `step3v4_lofted_beta_profile.csv`):\n\n"
       + (tbl(ptab.set_index(["iteration", "beta_lofted"]), 4) if len(ptab) else "none"))
    return itab, mtab


def trace_row_from_log(name, why):
    import ast
    import re
    best = None
    for line in open(LOG, encoding="utf-8"):
        if f"trace [B {name} all]" in line:
            best = line
    if best is None:
        return {"iteration": name, "what changed": why, "status": "not run"}
    m = re.search(r"eval (\d+): best nll ([0-9.]+) .*?(\{.*?\}) theta (\[.*?\])", best)
    par = ast.literal_eval(m.group(3))
    n = 15570
    return {"iteration": name, "what changed": why,
            "status": f"stopped by hand at eval {m.group(1)} (Nelder-Mead not terminated): best trace line of "
                      "step3v4_run.log, no curvature", "n_params": len(par) + len(ast.literal_eval(m.group(4))) - 1,
            "total_loglik": -float(m.group(2)) * n, **{k: round(v, 4) for k, v in par.items()},
            "lofted_beta": ast.literal_eval(m.group(4))[1]}


def lofted_beta_profile(ex, ctx, r, grid):
    spec = r["spec"]
    dest = dest_of_fit(r, ctx)
    ft = Fitter4(ex, dest(ex), ctx["PA"], ctx["ballp"], ctx["play"], spec, ctx["scal"],
                 v3.traj_prior_apply(r["pim"], ex), tag="beta profile")
    ch = ft.chunks(r["par"])
    nr = len(ft.R["opt"])
    j = ft.mu_names.index("lofted")
    b = P.V2_MU_BOUNDS.value
    rows = []
    n = len(ft.y)
    for val in grid:
        th0 = np.asarray(r["theta"], float).copy()
        th0[j] = val
        bounds = factor_bounds(ft.mu_names)
        if ft.spec.get("channel") == "logit0":
            bounds[0] = (0.0, 0.0)
            th0[0] = 0.0
        bounds[j] = (val, val)
        res = minimize(lambda v_: ft.nll(v_, ch), th0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 300})
        rows.append({"beta_lofted": val, "inside_bounds": b["beta"][0] <= val <= b["beta"][1], "nll_mean": res.fun,
                     "delta_total_loglik_vs_fit": -(res.fun - r["nll"]) * n, ft.mu_names[0]: res.x[0]})
        log(f"  beta profile {r['label']} beta={val}: nll {res.fun:.6f}")
    del ch, ft
    return pd.DataFrame(rows)


# ============================================================================================ fit stage helpers
class DestQFixed(DestQ):
    """DestQ from an already fitted q (no refit)."""

    def __init__(self, q, dn, ballp, trajs, out=None):  # noqa: D401  (no super().__init__: nothing to fit)
        self.q, self.dn, self.ballp, self.trajs, self.out = q, dn, ballp, trajs, out or OUT_RULE
        self.qth = {tr: q[tr]["theta"] for tr in ["ground", "lofted"]}


def dest_of_fit(r, ctx):
    if r["spec"]["agg"] not in ("q", "soft"):
        return DestLattice()
    return DestQFixed(r["q"], r["dn"], ctx["ballp"], r["spec"]["trajs"], r["spec"].get("out"))


def sandwich4(ex, ctx, fC, h=P.V3_CURV_STEP.value):
    """Joint (physics + mu block) numerical Hessian of the total log-likelihood at the C full fit; per-pass scores;
    model-based and cluster-robust (by match) covariance (v3 method, v4 model)."""
    t0 = time.time()
    dest = dest_of_fit(fC, ctx)
    ft = Fitter4(ex, dest(ex), ctx["PA"], ctx["ballp"], ctx["play"], fC["spec"], ctx["scal"],
                 v3.traj_prior_apply(fC["pim"], ex), tag="sandwich")
    nr = len(ft.R["opt"])
    th = np.asarray(fC["theta"], float)
    names_ph = ft.names
    v0 = to_vec(fC["par"], names_ph)
    k_ph, k_mu = len(v0), len(th)
    names = names_ph + ft.mu_names
    cache = {}

    def tot(dv, theta):
        key = tuple(np.round(dv, 8))
        if key not in cache:
            cache.clear()
            cache[key] = ft.chunks(from_vec(v0 + dv, names_ph, fC["par"]))
        return ft.nll(theta, cache[key], per_pass=True)

    zero = np.zeros(k_ph)
    l0, g0 = tot(zero, th)
    H = np.zeros((k_ph + k_mu, k_ph + k_mu))
    S = np.zeros((len(ft.y), k_ph + k_mu))
    S[:, k_ph:] = g0
    for j in range(k_mu):
        gp = tot(zero, th + 1e-3 * np.eye(k_mu)[j])[1].sum(0)
        gm = tot(zero, th - 1e-3 * np.eye(k_mu)[j])[1].sum(0)
        H[k_ph:, k_ph + j] = -(gp - gm) / 2e-3
    diag_h2 = {}
    for i in range(k_ph):
        e = np.eye(k_ph)[i] * h
        lp, gp = tot(e, th)
        lm, gm = tot(-e, th)
        S[:, i] = (lp - lm) / (2 * h)
        H[k_ph:, i] = -(gp.sum(0) - gm.sum(0)) / (2 * h)
        H[i, i] = (-lp.sum() - lm.sum() + 2 * l0.sum()) / h ** 2
        lp2, _ = tot(2 * e, th)
        lm2, _ = tot(-2 * e, th)
        diag_h2[names_ph[i]] = (-lp2.sum() - lm2.sum() + 2 * l0.sum()) / (2 * h) ** 2
        log(f"  sandwich diag {names_ph[i]} done ({time.time() - t0:.0f}s)")
    for i in range(k_ph):
        for j in range(i + 1, k_ph):
            ei, ej = np.eye(k_ph)[i] * h, np.eye(k_ph)[j] * h
            fpp, fpm = -tot(ei + ej, th)[0].sum(), -tot(ei - ej, th)[0].sum()
            fmp, fmm = -tot(-ei + ej, th)[0].sum(), -tot(-ei - ej, th)[0].sum()
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    H[:k_ph, k_ph:] = H[k_ph:, :k_ph].T
    H = (H + H.T) / 2
    cache.clear()
    Sm = pd.DataFrame(S).groupby(ex["match_id"].to_numpy()).sum().to_numpy()
    B = Sm.T @ Sm
    out = {"names": names, "names_ph": names_ph, "H": H, "B": B, "grad_total": S.sum(0), "diag_h2": diag_h2,
           "secs": time.time() - t0}
    # parameters fixed by design (the intercept of the 'logit0' channel) are not estimated: drop them
    est_idx = [i for i, nm in enumerate(names) if not (nm == "intercept" and fC["spec"].get("channel") == "logit0")]
    V_m, V_s = np.full_like(H, np.nan), np.full_like(H, np.nan)
    try:
        He = H[np.ix_(est_idx, est_idx)]
        Hi = np.linalg.inv(He)
        V_m[np.ix_(est_idx, est_idx)] = Hi
        V_s[np.ix_(est_idx, est_idx)] = Hi @ B[np.ix_(est_idx, est_idx)] @ Hi
        out.update(V_model=V_m, V_sandwich=V_s, eig_min=float(np.linalg.eigvalsh(He).min()))
    except np.linalg.LinAlgError:
        out.update(V_model=V_m, V_sandwich=V_s, eig_min=np.nan)
    log(f"sandwich done {out['secs']:.0f}s; min eigenvalue of H {out['eig_min']:.4g}; |score sum| max "
        f"{np.abs(out['grad_total']).max():.3g}")
    return out


def numeric_checks4(o, ex, ctx, fC):
    """Quadrature order of the q expectation (core 5 x 5 GH, tail 3 x 3 GH vs 3 x 3 + 4-point cubature) at the final
    parameters on 2 matches (all options); dt 0.05 vs 0.1 on the executed passes of 1 match; centre fixed point."""
    rows = []
    mids = np.sort(o["match_id"].unique())[:2]
    oo = o[o["match_id"].isin(mids)].reset_index(drop=True)
    dest = dest_of_fit(fC, ctx)
    spec = fC["spec"]

    def praw(frame, core, tail, dt=DT):
        class D(DestQFixed):
            def all_nodes(self, fr, core_=core, tail_=tail):
                return node_table(fr, self.qth, self.ballp, self.trajs, core_, tail_)
        dd = D(dest.q, dest.dn, ctx["ballp"], spec["trajs"])
        return predict4(frame, dd, fC["par"], fC["theta"], spec, ctx, fC["pim"], dt=dt)["p_raw"].to_numpy()
    base = praw(oo, P.V4_Q_CORE_NODES.value, P.V4_Q_TAIL_NODES.value)
    for core, tail, nm in [(5, P.V4_Q_TAIL_NODES.value, "core 5x5 GH (tail default)"), (P.V4_Q_CORE_NODES.value, 3,
                                                                                         "tail 3x3 GH (core default)"),
                           (5, 5, "core 5x5 + tail 5x5 GH")]:
        alt = praw(oo, core, tail)
        dd = alt - base
        rows.append({"check": f"q quadrature: {nm} vs default (3x3 GH + 4-pt cubature), P raw, 2 matches, all options "
                              f"(n={len(oo)})", "max_abs": np.abs(dd).max(), "mean_abs": np.abs(dd).mean(),
                     "share_gt_0.01": (np.abs(dd) > 0.01).mean()})
        log("numeric check", rows[-1])
    e1 = ex[ex["match_id"] == mids[0]].reset_index(drop=True)
    b1 = praw(e1, P.V4_Q_CORE_NODES.value, P.V4_Q_TAIL_NODES.value)
    b05 = praw(e1, P.V4_Q_CORE_NODES.value, P.V4_Q_TAIL_NODES.value, dt=DT / 2)
    dd = b05 - b1
    rows.append({"check": f"dt {DT / 2} vs {DT} s, P raw, executed, 1 match (n={len(e1)})", "max_abs": np.abs(dd).max(),
                 "mean_abs": np.abs(dd).mean(), "share_gt_0.01": (np.abs(dd) > 0.01).mean()})
    F = q_inputs(o)
    for tr in ["ground", "lofted"]:
        _, _, _, res = q_centre(F["x"], F["y"], F["vx"], F["vy"], F["bx"], F["by"], dest.qth[tr]["kappa"],
                                *ctx["ballp"]["flight"][tr])
        rows.append({"check": f"q centre fixed point ({P.V4_Q_CENTRE_ITERS.value} iterations), {tr}: max |T change| "
                              f"at the last iteration (s), all options", "max_abs": res, "mean_abs": np.nan,
                     "share_gt_0.01": np.nan})
    tab = pd.DataFrame(rows)
    log("numeric checks\n" + tab.round(5).to_string())
    return tab


def fit_stage(args):
    global FITS_PKL, OUT, OUTC, DIAG_MD
    t_start = time.time()
    log("==== step3v4 FIT start", vars(args), f"workers {N_WORKERS}", f"lofted playability {PLAY_FINAL}")
    only = None
    if args.debug_matches:
        OUT = OUTC = Path(args.debug_dir)
        OUT.mkdir(parents=True, exist_ok=True)
        FITS_PKL, DIAG_MD = OUT / "step3v4_fits_debug.pkl", OUT / "step3v4_diagnostics_debug.md"
        only = np.sort(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())[
            :args.debug_matches]
    p, o, ex, ctx, learned, btab = setup4(only)
    p = p[KEY + ["frame_start", "frame_end", "player_targeted_id", "player_id"]].rename(columns={"player_id": "passer_id"})
    matches = np.sort(o["match_id"].unique())
    fold_of = v2.make_folds(matches, P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    ex["fold"] = ex["match_id"].map(fold_of)
    o["fold"] = o["match_id"].map(fold_of)
    log(f"options {len(o)}, executed {len(ex)}, folds {np.bincount(ex['fold'])}; learned", learned)
    fits = load_fits()

    def rec(r):
        key = (r["model"], r["label"], r["fold"])
        fits[key] = r
        save_fits(fits)
        log(*fit_report_line(key, r))

    def test_m(f):
        return [m for m, g in fold_of.items() if g == f]
    folds = sorted(set(fold_of.values()))  # all 5 on the full data (a debug subset can leave folds empty)
    jobs = []
    for model in ["C", "A", "B", "Cmax"]:
        spec = spec_of(model)
        if (model, "full", "all") not in fits:
            jobs.append(make_job4("full", model, "all", spec, ex, o, ctx, args.maxiter_full))
        for f in folds:
            if (model, "cv5", f) not in fits:
                jobs.append(make_job4("cv5", model, f, spec, ex, o, ctx, args.maxiter_fold, test_m(f),
                                      with_opts=(model == "C")))
    log(f"fit jobs to run: {len(jobs)}")
    import gc
    gc.collect()
    v3.run_pool(fit_job4, jobs, N_WORKERS, rec)
    del jobs
    log(f"fits done {time.time() - t_start:.0f}s")
    fC = fits[("C", "full", "all")]
    for mdl in ["A", "B", "C", "Cmax"]:
        pr = pd.concat([fits[(mdl, "cv5", f)]["preds"]["ex_te"] for f in folds])
        assert pr.index.is_unique and len(pr) == len(ex)
        ex = ex.join(pr.add_prefix(f"{mdl}_"))
    oof_opts = pd.concat([fits[("C", "cv5", f)]["preds"]["o_te"] for f in folds]).sort_index()
    if "full_pred" not in fits:
        t0 = time.time()
        dC = dest_of_fit(fC, ctx)
        full_pred = predict4(o, dC, fC["par"], fC["theta"], fC["spec"], ctx, fC["pim"])
        for c, ab in fC["platt"].items():
            full_pred[c.replace("_raw", "_cal")] = v3.platt_apply(full_pred[c].to_numpy(), ab)
        full_pred["p_second_ball"] = second_ball_apply(fC["second_ball"], o, full_pred)
        fM = fits[("Cmax", "full", "all")]
        pm = predict4(o, DestLattice(), fM["par"], fM["theta"], fM["spec"], ctx, fM["pim"])
        full_pred["p_cmax_cal"] = v3.platt_apply(pm["p_raw"].to_numpy(), fM["platt"]["p_raw"])
        fits["full_pred"] = full_pred
        save_fits(fits)
        log(f"full-data predictions for {len(o)} options: {time.time() - t0:.0f}s")
    full_pred = fits["full_pred"]
    if "sandwich" not in fits:
        fits["sandwich"] = sandwich4(ex, ctx, fC)
        save_fits(fits)
    if "numeric" not in fits:
        fits["numeric"] = numeric_checks4(o, ex, ctx, fC)
        save_fits(fits)
    exm = o["is_receiver"].to_numpy()
    tx, ty = full_pred["exp_x"].to_numpy(), full_pred["exp_y"].to_numpy()
    o["f_seg_opp"], o["f_n_opp_3m"], o["f_tgt_opp"] = v2.path_features(o, ctx["PA"], tx, ty)
    o["f_speed"] = np.hypot(o["vx"].fillna(0), o["vy"].fillna(0))
    feats = ["dist", "angle", "f_speed", "f_seg_opp", "f_n_opp_3m", "f_tgt_opp", "is_detected"]
    exf = o.loc[exm].reset_index(drop=True)
    ex["p_hgb"] = np.nan
    for f in folds:
        trm, tem = (exf["fold"] != f).to_numpy(), (exf["fold"] == f).to_numpy()
        mdl = HistGradientBoostingClassifier(**P.V2_HGB.value).fit(exf.loc[trm, feats].astype(float), exf.loc[trm, "succ"])
        ex.loc[tem, "p_hgb"] = mdl.predict_proba(exf.loc[tem, feats].astype(float))[:, 1]
    report4(p, o, ex, fits, oof_opts, full_pred, learned, ctx, args)
    log(f"==== FIT done in {time.time() - t_start:.0f}s")


# ============================================================================================ report
def is_fit_key(k):
    return isinstance(k, tuple) and len(k) == 3


def all_fit_records(fits):
    out = [(k, r) for k, r in fits.items() if is_fit_key(k)]
    out += [(("B", r["label"], "iter"), r) for r in fits.get("iter", {}).values()]
    return out


def param_table4(fits):
    rows = []
    for key, r in all_fit_records(fits):
        cv = {c["param"]: c for c in r["curv"]}
        rows.append({"model": key[0], "label": key[1], "fold": key[2], "spec": str(r["spec"]), "n_train": r["n_train"],
                     "nll_in": r["nll"], "nll_in_raw_pred": r["nll_in_raw"], "nfev": r["info"]["nfev"],
                     "converged": r["info"]["converged"], "secs_fit": r["info"]["secs_fit"], **r["par"],
                     **{f"theta_{c}": v for c, v in zip(factor_names(r["cols"], r["spec"]), r["theta"])},
                     "AT_BOUND": ";".join(at_bound(r["par"]) + factor_at_bound(r["theta"], factor_names(r["cols"], r["spec"]))),
                     "NOT_IDENTIFIED": ";".join(c for c, v in cv.items() if v["flag"]),
                     **{f"curv_{c}": v["curv_total"] for c, v in cv.items()},
                     **{f"se_{c}": v["se_fit_space"] for c, v in cv.items()},
                     **{f"platt_{k}": str(tuple(np.round(v, 4))) for k, v in r["platt"].items()}})
    return pd.DataFrame(rows).sort_values(["model", "label", "fold"], key=lambda s: s.astype(str))


def dest_err(g, cx, cy):
    e = np.hypot(g[cx].astype(float) - g["x_rec_event"], g[cy].astype(float) - g["y_rec_event"])
    return e.median(), e.quantile(.9)


def write_pass_outputs(p, o, ex, oof_opts, full_pred, ctx):
    """Per-pass diagnostic parquet (step3v4_pass_diag) and per-candidate output (step3v4_option_psuccess), the two files
    read downstream; written by report4 and, without the A / B / Cmax / v2 / v3 columns, by the v7 final-chain path
    (step3v7_pass_success.py --c7-outputs). Returns the diagnostic table."""
    ex = ex.copy()
    if "sc" not in ex:
        ex["sc"] = ex["player_targeted_xpass_completion"]
    if "cat" not in ex:
        ex["cat"] = ctx["cat"].reindex(list(map(tuple, ex[KEY].to_numpy()))).to_numpy()
    if "tband" not in ex:
        ex["tband"] = pd.cut(ex["dist"], P.V2_TABLE_BANDS.value, labels=P.V2_TABLE_BAND_LABELS.value, right=False).astype(str)
    rc = pd.read_parquet(CACHE / "step2_receptions.parquet")[KEY + ["x_rec_event", "y_rec_event", "rec_frame"]]
    rcols = [c for c in ex.columns if c.startswith(("C_logmu_", "C_logodds_"))]
    keep = (KEY + ["player_id", "fold", "succ", "traj_obs", "lofted_obs", "lofted_type", "cat", "tband", "dist", "is_header",
                   "one_touch", "is_detected", "sc", "v2_p_cal", "v3_p_cal", "A_p_cal", "B_p_cal", "C_p_cal", "C_p_raw",
                   "C_p_maxtraj_cal", "C_p_maxnode_cal", "C_p_outzero_cal", "C_p_centre_cal", "Cmax_p_cal", "p_hgb",
                   "C_p_ground_raw", "C_p_lofted_raw", "C_p_ground_maxnode_raw", "C_p_lofted_maxnode_raw",
                   "C_pteam_ground_raw", "C_pteam_lofted_raw", "C_pi_lofted", "C_exp_x", "C_exp_y", "C_mode_x", "C_mode_y",
                   "C_post_x", "C_post_y", "C_maxnode_x", "C_maxnode_y", "C_exp_x_ground", "C_exp_y_ground",
                   "C_exp_x_lofted", "C_exp_y_lofted", "C_q_rms", "C_q_entropy", "C_q_mass_inside_ground",
                   "C_q_mass_inside_lofted", "C_n_nodes_inside_ground", "C_n_nodes_inside_lofted", "C_T_centre_ground",
                   "C_T_centre_lofted", "C_tau_receiver", "C_tau_best_def", "C_time_margin", "C_land_x", "C_land_y",
                   "C_land_T", "C_t_play", "C_n_att_reach", "C_n_def_reach", "C_p_first_touch_att_lofted",
                   "C_p_second_ball", "v3_dest_x", "v3_dest_y"] + rcols)
    diag = ex[[c for c in keep if c in ex.columns]].merge(p, on=KEY, how="left").merge(rc, on=KEY, how="left")
    if AVAIL_PQ.exists():
        av = pd.read_parquet(AVAIL_PQ)
        av = av[av["is_receiver"]][KEY + ["p_avail_oof", "p_exec_oof", "th_in", "th_v", "th_disp", "in_speed", "dur_s"]]
        diag = diag.merge(av.rename(columns={c: f"D_{c}" for c in av.columns if c not in KEY}), on=KEY, how="left")
    diag["abs_err"] = (diag["succ"] - diag["C_p_cal"]).abs()
    diag.to_parquet(OUTC / "step3v4_pass_diag.parquet", index=False)

    # ---- per-candidate output (v3 columns + v4 additions)
    out = o[["match_id", "event_id", "player_id", "is_receiver", "offside", "is_detected", "dist", "sc_xpass_completion"]].copy()
    out["p"] = oof_opts["p_cal"]
    out["p_raw_oof"] = oof_opts["p_raw"]
    out["p_full"] = full_pred["p_cal"]
    out["p_raw_full"] = full_pred["p_raw"]
    out["p_meandest_cal_full"] = full_pred["p_cal"]  # v4: the model is already the (q-weighted) mean over destinations
    out["p_mix_cal_full"] = full_pred["p_cal"]
    out["p_maxtraj_cal_full"] = full_pred["p_maxtraj_cal"]
    out["p_ground_raw_full"] = full_pred["p_ground_raw"]
    out["p_lofted_raw_full"] = full_pred["p_lofted_raw"]
    pil = full_pred["pi_lofted"]
    out["pteam_raw_full"] = (1 - pil) * full_pred["pteam_ground_raw"] + pil * full_pred["pteam_lofted_raw"]
    out["pi_lofted_full"] = pil
    out["dest_x"], out["dest_y"] = full_pred["exp_x"], full_pred["exp_y"]
    out["dest_t_run"] = np.nan
    lofc = (pil * full_pred["p_lofted_raw"] > (1 - pil) * full_pred["p_ground_raw"]).to_numpy()
    out["dest_T"] = np.where(lofc, full_pred["T_centre_lofted"], full_pred["T_centre_ground"])
    out["dest_is_feet"] = False
    out["traj"] = np.where(lofc, "lofted", "ground")
    out["n_dest"] = full_pred["n_nodes_inside_ground"] + full_pred["n_nodes_inside_lofted"]
    out["tau_receiver_full"], out["tau_best_def_full"] = full_pred["tau_receiver"], full_pred["tau_best_def"]
    if AVAIL_PQ.exists():  # block D: choice-model probability and executability score per option
        av = pd.read_parquet(AVAIL_PQ)[KEY + ["player_id", "p_avail_oof", "p_avail_full", "p_exec_oof", "p_exec_full"]]
        out = out.merge(av, on=KEY + ["player_id"], how="left")
    for c in ["p_maxnode_cal", "p_outzero_cal", "p_centre_cal", "p_cmax_cal", "mode_x", "mode_y", "post_x", "post_y",
              "maxnode_x", "maxnode_y", "q_rms", "q_entropy", "land_x", "land_y", "t_play", "n_att_reach", "n_def_reach",
              "p_first_touch_att_lofted", "p_second_ball"]:
        if c in full_pred:
            out[f"{c}_full"] = full_pred[c]
    out.to_parquet(OUTC / "step3v4_option_psuccess.parquet", index=False)
    return diag


def report4(p, o, ex, fits, oof_opts, full_pred, learned, ctx, args):
    fC = fits[("C", "full", "all")]
    pt = param_table4(fits)
    pt.to_csv(OUT / "step3v4_params.csv", index=False)
    tr_parts = [pd.DataFrame(r["info"]["trace"]) for _, r in all_fit_records(fits) if r["info"]["trace"]]
    (pd.concat(tr_parts, ignore_index=True) if tr_parts else pd.DataFrame()).to_csv(OUT / "step3v4_fit_trace.csv", index=False)
    curv = pd.concat([pd.DataFrame(r["curv"]).assign(model=k[0], label=k[1], fold=k[2]) for k, r in all_fit_records(fits)],
                     ignore_index=True)
    curv.to_csv(OUT / "step3v4_curvature.csv", index=False)
    fits["numeric"].to_csv(OUT / "step3v4_numeric_checks.csv", index=False)
    # ---- q parameters per fit
    qrows = []
    for k, r in all_fit_records(fits):
        if r.get("q"):
            for tr in ["ground", "lofted"]:
                qrows.append({"model": k[0], "label": k[1], "fold": k[2], "trajectory": tr, "dir_noise_eps": r["dn"],
                              **r["q"][tr]["theta"], **{f"info_{a}": str(b) for a, b in r["q"][tr]["info"].items()}})
    pd.DataFrame(qrows).to_csv(OUT / "step3v4_q_params.csv", index=False)

    # ---- CIs: model-based and sandwich (cluster by match) at the C full fit (bootstrap: separate run)
    sw = fits["sandwich"]
    names, names_ph = sw["names"], sw["names_ph"]
    est = np.r_[to_vec(fC["par"], names_ph), fC["theta"]]
    ci_rows = []
    for i, nm in enumerate(names):
        is_ph = i < len(names_ph)
        if is_ph and nm in LOGIT_PARS:
            back, space = (lambda v: (1 / (1 + np.exp(-v))) * (1 + 2 * LOGIT_E) - LOGIT_E), "logit"
        elif is_ph:
            back, space = (lambda v, nm=nm: np.exp(v) - LOG_SHIFT.get(nm, 0.0)), "log(x + shift)"
        else:
            back, space = (lambda v: v), "linear (log-hazard coefficient)"
        vm, vs = sw["V_model"][i, i], sw["V_sandwich"][i, i]
        se_m = np.sqrt(vm) if np.isfinite(vm) and vm > 0 else np.nan
        se_s = np.sqrt(vs) if np.isfinite(vs) and vs > 0 else np.nan
        row = {"param": nm, "space": space, "estimate": back(est[i]), "est_fit_space": est[i], "se_model": se_m,
               "se_sandwich_cluster": se_s, "model_lo95": back(est[i] - 1.96 * se_m), "model_hi95": back(est[i] + 1.96 * se_m),
               "sandwich_lo95": back(est[i] - 1.96 * se_s), "sandwich_hi95": back(est[i] + 1.96 * se_s),
               "AT_BOUND": nm in at_bound(fC["par"]) + factor_at_bound(fC["theta"], factor_names(fC["cols"], fC["spec"])),
               "bootstrap": "not run (separate final run)"}
        if not is_ph and nm not in ("log_mu0", "intercept", "log_gamma"):
            row["odds_multiplier_per_unit" if fC["spec"].get("channel") in LOGIT_CHANNELS else
                "multiplier_on_miscontrol_hazard_per_unit"] = np.exp(est[i])
            row["scale_mean_sd"] = str(ctx["scal"].get(nm, "binary"))
        ci_rows.append(row)
    ci = pd.DataFrame(ci_rows)
    ci["min_eig_H"] = sw["eig_min"]
    ci.to_csv(OUT / "step3v4_param_ci.csv", index=False)
    ci[ci["param"].isin(factor_names(fC["cols"], fC["spec"]))].to_csv(OUT / "step3v4_factors.csv", index=False)
    log("parameter CIs\n" + ci[["param", "estimate", "model_lo95", "model_hi95", "sandwich_lo95", "sandwich_hi95"]].round(4).to_string())

    # ---- metrics (OOF) with full ablation; v3 / v2 / v1 rows from their files
    ex["sc"] = ex["player_targeted_xpass_completion"]
    v3d = pd.read_parquet(CACHE / "step3v3_pass_diag.parquet")[KEY + ["C_p_cal", "v2_p_cal", "C_dest_tx", "C_dest_ty"]].rename(
        columns={"C_p_cal": "v3_p_cal", "C_dest_tx": "v3_dest_x", "C_dest_ty": "v3_dest_y"})
    ex = ex.merge(v3d, on=KEY, how="left")
    models = {"v4 A_physics_ground_q_cal": "A_p_cal", "v4 B_plus_lofted_q_cal": "B_p_cal",
              "v4 C_final_raw": "C_p_raw", "v4 C_final_cal": "C_p_cal",
              "v4 C_maxtraj_cal (max over trajectories)": "C_p_maxtraj_cal",
              "v4 C_maxnode_cal (max over q nodes, no refit)": "C_p_maxnode_cal",
              "v4 C_outzero_cal (outside-pitch nodes P = 0, no refit)": "C_p_outzero_cal",
              "v4 C_centre_cal (single destination at q centre, no refit)": "C_p_centre_cal",
              "v4 Cmax_cal (max over v3 lattice, refit)": "Cmax_p_cal",
              "v4 Cmax_maxtraj_cal": "Cmax_p_maxtraj_cal", "v4 hgb_benchmark": "p_hgb",
              "v3 C_final_cal (pass diag)": "v3_p_cal", "v2 C_final_cal (pass diag)": "v2_p_cal"}
    sc_ok = ex["sc"].notna().to_numpy()
    mrows, rel = [], []
    for subset, msk in [("all_executed", np.ones(len(ex), bool)), ("same_passes_as_skillcorner", sc_ok)]:
        g = ex[msk]
        for mname, c in models.items():
            gg = g[g[c].notna()]
            mrows.append({"version": mname.split()[0], "subset": subset, "model": mname, "n_scored": len(gg),
                          **v3.metrics(gg[c].to_numpy(), gg["succ"].to_numpy())})
            if subset == "same_passes_as_skillcorner":
                rel.append(v3.reliability(gg[c].to_numpy(), gg["succ"].to_numpy()).assign(model=mname))
        if subset == "same_passes_as_skillcorner":
            mrows.append({"version": "-", "subset": subset, "model": "skillcorner_xpass", "n_scored": len(g),
                          **v3.metrics(g["sc"].to_numpy(), g["succ"].to_numpy())})
            rel.append(v3.reliability(g["sc"].to_numpy(), g["succ"].to_numpy()).assign(model="skillcorner_xpass"))
    mt = pd.DataFrame(mrows)
    m3 = pd.read_csv(OUTPUT_DIR / "step3v3_metrics.csv")
    m3 = m3[m3["version"].isin(["v3", "v2", "v1"])].assign(model=lambda d: d["version"] + " " + d["model"] + " (file)")
    allm = pd.concat([mt, m3], ignore_index=True)
    allm.to_csv(OUT / "step3v4_metrics.csv", index=False)
    log("metrics\n" + mt[["subset", "model", "auc", "ece_10", "cal_slope", "log_loss"]].round(4).to_string())
    rl = pd.concat(rel)
    rl.to_csv(OUT / "step3v4_reliability.csv", index=False)

    # ---- breakdowns, v4 vs v3 / v2 per slice
    lt = pd.read_parquet(CACHE / "step3v4_diag_lofted.parquet")[KEY + ["type"]]
    ex = ex.merge(lt.rename(columns={"type": "lofted_type"}), on=KEY, how="left")
    ex["cat"] = ctx["cat"].reindex(list(map(tuple, ex[KEY].to_numpy()))).to_numpy()
    ex["tband"] = pd.cut(ex["dist"], P.V2_TABLE_BANDS.value, labels=P.V2_TABLE_BAND_LABELS.value, right=False).astype(str)
    ex["receiver_detected"] = ex["is_detected"]
    slices = ["tband", "receiver_detected", "traj_obs", "high_pass", "is_header", "one_touch", "lofted_type"]
    g0 = ex[sc_ok]
    bmodels = {"A": "A_p_cal", "B": "B_p_cal", "C_final": "C_p_cal", "C_maxnode": "C_p_maxnode_cal",
               "C_outzero": "C_p_outzero_cal", "C_centre": "C_p_centre_cal", "Cmax": "Cmax_p_cal", "hgb": "p_hgb",
               "v3_C_final": "v3_p_cal", "v2_C_final": "v2_p_cal", "skillcorner_xpass": "sc"}
    brows, v3rows, v2rows = [], [], []
    for by in ["all"] + slices:
        groups = [("all", g0)] if by == "all" else list(g0.groupby(by))
        for lv, g in groups:
            if len(g) < 30 or not 0 < g["succ"].mean() < 1:
                continue
            # v5 (contact frame) has 2 executed passes without a v2/v3 prediction: score each model on its non-NaN rows
            ms = {mn: v3.metrics(g.loc[g[c].notna(), c].to_numpy(), g.loc[g[c].notna(), "succ"].to_numpy())
                  for mn, c in bmodels.items()}
            for mn, m in ms.items():
                brows.append({"by": by, "level": str(lv), "model": mn, **m})
            for rows_, ref, tag in [(v3rows, "v3_C_final", "v3"), (v2rows, "v2_C_final", "v2")]:
                rows_.append({"by": by, "level": str(lv), "n": len(g), "success_rate": g["succ"].mean(),
                              **{f"{k}_{tag}": ms[ref][k] for k in ["auc", "ece_10", "cal_slope", "log_loss"]},
                              **{f"{k}_v4": ms["C_final"][k] for k in ["auc", "ece_10", "cal_slope", "log_loss"]},
                              **{f"delta_{k}": ms["C_final"][k] - ms[ref][k] for k in ["auc", "ece_10", "cal_slope", "log_loss"]},
                              "auc_skillcorner": ms["skillcorner_xpass"]["auc"], "ece_skillcorner": ms["skillcorner_xpass"]["ece_10"],
                              "slope_skillcorner": ms["skillcorner_xpass"]["cal_slope"]})
    bt, vt3, vt2 = pd.DataFrame(brows), pd.DataFrame(v3rows), pd.DataFrame(v2rows)
    bt.to_csv(OUT / "step3v4_breakdown.csv", index=False)
    vt3.to_csv(OUT / "step3v4_vs_v3.csv", index=False)
    vt2.to_csv(OUT / "step3v4_vs_v2.csv", index=False)
    log("v4 vs v3 per slice\n" + vt3[["by", "level", "n", "auc_v3", "auc_v4", "ece_10_v3", "ece_10_v4", "cal_slope_v3",
                                      "cal_slope_v4"]].round(3).to_string())

    # ---- per-fold table
    frows = []
    for f in sorted(ex["fold"].unique()):
        te = ex[ex["fold"] == f]
        tes = te[te["sc"].notna()]
        for mdl in ["A", "B", "C", "Cmax"]:
            r = fits[(mdl, "cv5", f)]
            mm = v3.metrics(te[f"{mdl}_p_cal"], te["succ"])
            ms = v3.metrics(tes[f"{mdl}_p_cal"], tes["succ"])
            frows.append({"model": mdl, "fold": f, "n_train": r["n_train"], "n_test": len(te), "nll_in_fold_fit": r["nll"],
                          "nll_out_of_fold_raw": float(v2.log_loss(te["succ"], np.clip(te[f"{mdl}_p_raw"], CLIP, 1 - CLIP),
                                                                   labels=[0, 1])),
                          "auc_oof": mm["auc"], "ece_oof": mm["ece_10"], "slope_oof": mm["cal_slope"],
                          "auc_oof_sc_subset": ms["auc"], "ece_oof_sc_subset": ms["ece_10"],
                          "slope_oof_sc_subset": ms["cal_slope"], "converged": r["info"]["converged"],
                          "nfev": r["info"]["nfev"], **r["par"],
                          **{f"theta_{c}": v for c, v in zip(factor_names(r["cols"], r["spec"]), r["theta"])},
                          "AT_BOUND": ";".join(at_bound(r["par"]) + factor_at_bound(r["theta"], factor_names(r["cols"], r["spec"]))),
                          "NOT_IDENTIFIED": ";".join(c["param"] for c in r["curv"] if c["flag"])})
    ft_ = pd.DataFrame(frows)
    ft_.to_csv(OUT / "step3v4_folds_table.csv", index=False)

    # ---- destination check (completed passes, event reception location)
    rc = pd.read_parquet(CACHE / "step2_receptions.parquet")[KEY + ["x_rec_event", "y_rec_event", "rec_frame"]]
    r_ = ex[ex["succ"] == 1].merge(rc, on=KEY)
    drows = []
    cand = {"feet": ("x", "y"), "v4_expected_oof": ("C_exp_x", "C_exp_y"), "v4_mode_oof": ("C_mode_x", "C_mode_y"),
            "v4_given_success_oof": ("C_post_x", "C_post_y"), "v4_maxnode_oof": ("C_maxnode_x", "C_maxnode_y"),
            "v4_Cmax_lattice_oof": ("Cmax_maxnode_x", "Cmax_maxnode_y"), "v3_chosen_oof": ("v3_dest_x", "v3_dest_y")}
    for lv, g in [("all", r_)] + [(k, v) for k, v in r_.groupby("tband")] + [(f"traj_obs={k}", v) for k, v in r_.groupby("traj_obs")]:
        row = {"band": lv, "n": len(g)}
        for nm, (cx, cy) in cand.items():
            row[f"{nm}_median_err_m"], row[f"{nm}_p90_err_m"] = dest_err(g, cx, cy)
        row["mean_pi_lofted"] = g["C_pi_lofted"].mean()
        row["share_observed_lofted"] = (g["traj_obs"] == "lofted").mean()
        row["q_rms_median_m"] = g["C_q_rms"].median()
        drows.append(row)
    dc = pd.DataFrame(drows)
    dc.loc[len(dc)] = {"band": "v2 reference (step3v2 destination check, all completed): median 1.54 m"}
    dc.to_csv(OUT / "step3v4_destination_check.csv", index=False)

    # ---- D4: passer-execution modifier on P(success) (nested CV on the OOF C predictions)
    d4 = d4_execution_modifier(ex)
    d4.to_csv(OUT / "step3v4_D4_execution_modifier.csv", index=False)
    # ---- second ball (OOF)
    sbm = ex["traj_obs"].eq("lofted") & ex["cat"].isin(["F_loose_opponent_recovers", "F_loose_own_team_recovers"])
    g = ex[sbm & ex["C_p_second_ball"].notna()]
    ysb = (g["cat"] == "F_loose_own_team_recovers").astype(float).to_numpy()
    sbt = pd.DataFrame([{"n_loose_lofted": len(g), "own_team_recovery_rate": ysb.mean(),
                         **v3.metrics(g["C_p_second_ball"].to_numpy(), ysb),
                         "coef_full_fit": str(dict(zip(SB_FEATS, np.round(fC["second_ball"]["coef"], 3))))}])
    sbt.to_csv(OUT / "step3v4_second_ball.csv", index=False)

    # ---- per-pass diagnostic parquet and worst cases; per-candidate output
    diag = write_pass_outputs(p, o, ex, oof_opts, full_pred, ctx)
    worst = diag.sort_values("abs_err", ascending=False).head(P.V3_WORST_N.value)
    worst.to_csv(OUT / "step3v4_worst_cases.csv", index=False)

    # ---- reliability figure
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--")
    for mname in ["v4 A_physics_ground_q_cal", "v4 B_plus_lofted_q_cal", "v4 C_final_cal", "v3 C_final_cal (pass diag)",
                  "skillcorner_xpass"]:
        rr = rl[(rl["model"] == mname) & (rl["n"] >= 20)]
        ax.plot(rr["mean_p"], rr["obs_rate"], marker="o", ms=4, label=mname)
    ax.set_xlabel("mean predicted P(success)")
    ax.set_ylabel("observed completion rate")
    ax.set_title("v4, executed passes, out-of-fold (5 grouped folds), same passes as SkillCorner", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "step3v4_reliability.png", dpi=130)
    plt.close(fig)

    # ---- constants with learned values
    reg = pd.DataFrame(P.registry())
    qf = learned["q_full"]
    lrows = [{"name": "V4_Q_PARAMS (fitted, full data)", "tag": "LEARNED",
              "value": repr({tr: {k: round(v, 4) for k, v in qf[tr]["theta"].items()} for tr in qf}),
              "why": "per-fold values in outputs/step3v4_q_params.csv"},
             {"name": "V4_DIR_NOISE (fitted, full data)", "tag": "LEARNED", "value": repr(learned["dir_noise_full"]),
              "why": "eps (m) of sd(angle) = eps / d"},
             {"name": "V4_PLAY S_feet / S_head (fitted)", "tag": "LEARNED", "value": "see outputs/step3v4_playability.csv",
              "why": f"n feet {learned['play_n_feet']}, n head {learned['play_n_head']}"},
             {"name": "V4_PLAY_TIME_Z (fitted)", "tag": "LEARNED", "value": repr(learned["z_play"]),
              "why": "median header contact height (m)"},
             {"name": "V2_BALL_FLIGHT / K_DECEL / APEX_C (refit, same code as v2)", "tag": "LEARNED",
              "value": repr(learned["ball"]), "why": "unchanged method"},
             {"name": "lofted playability structure (selected by --stage iter)", "tag": "LEARNED", "value": PLAY_FINAL,
              "why": "AIC rule declared in the diagnostics before the iterations"},
             {"name": "closing variant", "tag": "LEARNED", "value": CLOSING, "why": "selected in v3 (V3_CLOSING_RULE)"}]
    pd.concat([reg, pd.DataFrame(lrows)], ignore_index=True).to_csv(OUT / "step3v4_constants.csv", index=False)
    final_md4(ex, fits, mt, vt3, vt2, ft_, ci, dc, pt, sbt)
    md("### D4. Passer-execution modifier on P(success)\n\nlogit P = logit P_C (OOF, calibrated) + execution "
       "terms of the chosen pass (log executability score of the chosen receiver, cos(angle to passer velocity) x "
       "passer speed, cos(angle to incoming ball) x one_touch); coefficients fitted on 4 folds' OOF predictions and "
       "applied to the 5th (nested, grouped by match), same passes as SkillCorner for the metrics "
       "(`step3v4_D4_execution_modifier.csv`):\n\n" + tbl(d4.set_index("model"), 4))


D4_FEATS = ["log_p_exec", "cosvel_x_speed", "cosin_x_one_touch"]


def d4_execution_modifier(ex):
    """Does the passer-side execution geometry add information to P(success)? Offset logistic on the OOF C logit."""
    if not AVAIL_PQ.exists():
        return pd.DataFrame([{"model": "block D outputs missing (run --stage avail)"}])
    av = pd.read_parquet(AVAIL_PQ)
    a = av[av["is_receiver"]][KEY + ["p_exec_oof", "th_in", "th_v", "passer_speed", "one_touch"]]
    d = ex[KEY + ["fold", "succ", "C_p_cal", "sc"]].merge(a, on=KEY, how="left")
    d["log_p_exec"] = np.log(d["p_exec_oof"].clip(lower=1e-6)).fillna(np.log(0.1))
    d["cosvel_x_speed"] = np.cos(d["th_v"].fillna(np.pi / 2)) * d["passer_speed"]
    d["cosin_x_one_touch"] = np.cos(d["th_in"].fillna(np.pi / 2)) * d["one_touch"]
    off = np.log(np.clip(d["C_p_cal"], CLIP, 1 - CLIP) / (1 - np.clip(d["C_p_cal"], CLIP, 1 - CLIP))).to_numpy()
    Xf = d[D4_FEATS].to_numpy(float)
    mu_, sd_ = Xf.mean(0), Xf.std(0) + EPS
    Xs = np.column_stack([np.ones(len(d)), (Xf - mu_) / sd_])
    y = d["succ"].to_numpy(float)

    def nll(b, m):
        z = off[m] + Xs[m] @ b
        p_ = 1 / (1 + np.exp(-z))
        return -np.mean(y[m] * np.log(np.clip(p_, CLIP, 1)) + (1 - y[m]) * np.log(np.clip(1 - p_, CLIP, 1))), \
            -(Xs[m] * (y[m] - p_)[:, None]).mean(0)
    pm = np.zeros(len(d))
    coefs = []
    for f in sorted(d["fold"].unique()):
        tr, te = (d["fold"] != f).to_numpy(), (d["fold"] == f).to_numpy()
        b = minimize(nll, np.zeros(Xs.shape[1]), args=(tr,), jac=True, method="L-BFGS-B").x
        coefs.append(b)
        pm[te] = 1 / (1 + np.exp(-(off[te] + Xs[te] @ b)))
    sc = d["sc"].notna().to_numpy()
    rows = []
    for nm, pp in [("C_final_cal (without execution terms)", d["C_p_cal"].to_numpy()), ("C_final_cal + execution terms (nested OOF)", pm)]:
        m = v3.metrics(pp[sc], y[sc])
        rows.append({"model": nm, **{k: m[k] for k in ["auc", "ece_10", "cal_slope", "log_loss", "brier"]}})
    cb = np.array(coefs)
    for j, nm in enumerate(["intercept"] + D4_FEATS):
        rows.append({"model": f"coefficient {nm} (per standardised unit): fold mean {cb[:, j].mean():.3f}, "
                              f"fold min {cb[:, j].min():.3f}, fold max {cb[:, j].max():.3f}"})
    return pd.DataFrame(rows)


def final_md4(ex, fits, mt, vt3, vt2, ft_, ci, dc, pt, sbt):
    g = mt[mt["subset"] == "same_passes_as_skillcorner"].set_index("model")
    m3 = pd.read_csv(OUTPUT_DIR / "step3v3_metrics.csv")
    m3 = m3[(m3["subset"] == "same_passes_as_skillcorner") & m3["version"].isin(["v3", "v2"])]
    sc = g.loc["skillcorner_xpass"]
    c = g.loc["v4 C_final_cal"]
    crit = {"ECE <= 0.03": c["ece_10"] <= 0.03, "slope in [0.8, 1.2]": 0.8 <= c["cal_slope"] <= 1.2,
            "AUC >= SC - 0.05": c["auc"] >= sc["auc"] - 0.05,
            "not bad (AUC >= SC - 0.10 and >= 0.70)": (c["auc"] >= sc["auc"] - 0.10) and c["auc"] >= 0.70}
    abl = g[["auc", "ece_10", "cal_slope", "log_loss"]]
    abl2 = m3.assign(model=m3["version"] + " " + m3["model"] + " (file)").set_index("model")[["auc", "ece_10", "cal_slope", "log_loss"]]
    full = pt[(pt["label"] == "full")][["model", "nll_in", "nfev", "converged", "AT_BOUND", "NOT_IDENTIFIED"]
                                       + [x for x in PHYS_ALL if x in pt] + [x for x in pt.columns if x.startswith("theta_")]]
    worse3 = vt3[(vt3["delta_auc"] < -0.005) | (vt3["delta_ece_10"] > 0.01)]
    worse2 = vt2[(vt2["delta_auc"] < -0.005) | (vt2["delta_ece_10"] > 0.01)]
    sel = lambda vt: vt[[x for x in vt.columns if x in ("by", "level", "n") or x.startswith(("auc_", "ece_10_", "cal_slope_"))]]  # noqa: E731
    txt = ["## Final section: before / after (written by `--stage fit`)",
           "Ablation, OOF, the 14,729 passes with SkillCorner (`step3v4_metrics.csv`; v3 / v2 rows from "
           "`step3v3_metrics.csv`):\n\n" + tbl(pd.concat([abl, abl2]), 4),
           "Criteria for v4 C_final_cal: " + ", ".join(f"{k}: {'MET' if v else 'NOT MET'}" for k, v in crit.items()),
           "Full-data fits (`step3v4_params.csv`):\n\n" + tbl(full.set_index("model"), 4),
           "Per fold (`step3v4_folds_table.csv`):\n\n" + tbl(ft_[["model", "fold", "nll_in_fold_fit", "nll_out_of_fold_raw",
                                                                   "auc_oof_sc_subset", "ece_oof_sc_subset",
                                                                   "slope_oof_sc_subset", "converged", "nfev", "AT_BOUND",
                                                                   "NOT_IDENTIFIED"]].set_index(["model", "fold"]), 4),
           "Parameter CIs at the C full fit, joint physics + factors (`step3v4_param_ci.csv`; physics back-transformed; "
           "cluster-robust sandwich by match; the full-refit bootstrap is a separate run):\n\n"
           + tbl(ci[["param", "estimate", "model_lo95", "model_hi95", "sandwich_lo95", "sandwich_hi95", "AT_BOUND"]].set_index("param"), 4),
           "v4 vs v3 by slice (`step3v4_vs_v3.csv`):\n\n" + tbl(sel(vt3).set_index(["by", "level"]), 3),
           "v4 vs v2 by slice (`step3v4_vs_v2.csv`):\n\n" + tbl(sel(vt2).set_index(["by", "level"]), 3),
           "Slices worse than v3 (delta AUC < -0.005 or delta ECE > +0.01):\n\n"
           + (tbl(worse3[["by", "level", "n", "delta_auc", "delta_ece_10", "delta_cal_slope"]].set_index(["by", "level"]), 3) if len(worse3) else "none"),
           "Slices worse than v2 (same rule):\n\n"
           + (tbl(worse2[["by", "level", "n", "delta_auc", "delta_ece_10", "delta_cal_slope"]].set_index(["by", "level"]), 3) if len(worse2) else "none"),
           "Destination check (`step3v4_destination_check.csv`):\n\n" + tbl(dc.set_index("band"), 3),
           "Second ball (OOF, `step3v4_second_ball.csv`):\n\n" + tbl(sbt.T, 3),
           "Numeric checks (`step3v4_numeric_checks.csv`):\n\n" + tbl(fits["numeric"].set_index("check"), 5),
           "Target verdicts: next section (written after reading the tables above)."]
    md("\n\n".join(txt))


def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="fit", choices=["diag", "aiter", "iter", "avail", "fit", "next"])
    ap.add_argument("--timing", type=int, default=0)
    ap.add_argument("--maxiter-full", type=int, default=P.V4_MAXITER_FULL.value)
    ap.add_argument("--maxiter-fold", type=int, default=P.V4_MAXITER_FOLD.value)
    ap.add_argument("--maxiter-iter", type=int, default=P.V4_MAXITER_ITER.value)
    ap.add_argument("--debug-matches", type=int, default=0)
    ap.add_argument("--iter-tabulate-only", action="store_true", help="tabulate the lofted iterations already fitted")
    ap.add_argument("--debug-dir", default="")
    args = ap.parse_args()
    if args.timing:
        timing(args.timing)
    elif args.stage == "diag":
        diag_stage(args)
    elif args.stage == "aiter":
        aiter_stage(args)
    elif args.stage == "avail":
        avail_stage(args)
    elif args.stage == "iter":
        iter_stage(args)
    elif args.stage == "next":
        next_possession(v2.base_passes())
    else:
        fit_stage(args)


if __name__ == "__main__":
    main_cli()
