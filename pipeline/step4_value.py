"""Step 4: state-value function V(s) (variant B = distil SkillCorner's net EPV; A2 = shot for / against in a window).

Stages (--stage, run in this order; each reads the caches of the previous ones):
  states   real states = every player_possession start (receiver's first touch): ball + 22 players, positions and
           CAUSAL velocities (step 1c filter), attacking frame of the team in possession  -> cache/step4_states*.
  hypo     hypothetical states per option of every pass from the step 1c contact-frame players and the step 3 C7
           destination / flight time: (ii) constant velocity for T (main), (i) frozen; success and loss (rotated)
           plus the real contact state                                                    -> cache/step4_hyp_*.
  fit      features, outer 5-fold (step 3 folds) x inner CV: kernel bandwidth, HGB hyper-parameters, zone grid and
           smooth-zone bandwidth; OOF V for real states, V for every hypothetical state from the fold that holds
           its match out                                                                  -> cache/step4_fit_*.
  a2       A2 labels, window learned by OOF information gain, classifier + zone baseline  -> cache/step4_a2_*.
  report   criteria (a)-(e), tables, per-option cache, write-up                           -> outputs/step4_*.
  all      every stage.
  ptmech   pressure mechanism test (same intervention on real, mean-motion and MC states) -> cache/step4_pt_mech.
  ptest    variant-neutral pressure test, B1/B2/B4/B5 per variant, step 5 choice of V -> outputs/step4_pt_*.
  osdiag   off-support diagnosis: NN contributions, KS, domain classifier, paired construction attribution -> step4_os_*.
  osfit    receiver-velocity-at-reception donor model (k by inner CV, energy score) + OOF validation.
  osstates fixed hypothetical success states (all variants), V draws + B4 flags; --fold k splits it.
  osrep    B1, B2, B4, B5, PT, domain AUC on the fixed states; PT.0 rule unchanged; md section OS.
  altprep / altstates / altfit [--altw main|sens] / altreport: alternative two-sided value target (md section ALT).
--matches N restricts to the first N matches (smoke test; caches get the suffix _debug).

Coordinates: every cache used here is already in the attacking frame of the team in possession; attack_sign is only
applied in `states` (raw tracking). Run from the project root:
  set PYTHONIOENCODING=utf-8 && .venv\\Scripts\\python.exe scripts\\step4_value.py --stage all
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import itertools
import json
import os
import pickle
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from analytics_cup.selection import CvScore, cv_score, select, simplicity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR, TRACKING_FPS  # noqa: E402
from analytics_cup.loaders import load_events, load_match, match_ids  # noqa: E402
from analytics_cup.tracking import causal_velocity, tracking_arrays  # noqa: E402

CACHE = OUTPUT_DIR / "cache"
NMAX = 11
SFX = ""
T0 = time.perf_counter()
EPV_COLS = ["possession_epv_for_start", "possession_epv_against_start", "possession_epv_for_end",
            "possession_epv_against_end", "pass_reception_epv_for", "pass_reception_epv_against", "pass_epv_total",
            "possession_epv_total"]
BASE = ["ball_x", "ball_absy", "d_goal", "goal_angle", "n_att_ahead", "n_def_goalside", "nn_def_d", "def_line_x",
        "att_cx", "def_cx", "att_spread", "def_spread", "carrier_speed"]
H_GRID = P.STEP4_KERNEL_H_GRID.value


def log(msg):
    try:
        import psutil
        mem = f" rss={psutil.Process().memory_info().rss / 2**30:.2f}GB"
    except Exception:
        mem = ""
    print(f"[{time.perf_counter() - T0:7.1f}s{mem}] {msg}", flush=True)


def cpath(name):
    stem, ext = name.rsplit(".", 1)
    return CACHE / f"{stem}{SFX}.{ext}"


def opath(name):
    stem, ext = name.rsplit(".", 1)
    return OUTPUT_DIR / f"{stem}{SFX}.{ext}"


def mids_used(n):
    """All matches, or a smoke-test subset taken round-robin over the outer folds (so every fold is present)."""
    m = match_ids()
    if not n:
        return m
    fm, by = folds_map(), {}
    for x in m:
        by.setdefault(fm[x], []).append(x)
    out, i = [], 0
    while len(out) < n:
        for f in sorted(by):
            if i < len(by[f]) and len(out) < n:
                out.append(by[f][i])
        i += 1
    return out


def dens_cols(h):
    return [f"dens_def_{h:g}", f"dens_att_{h:g}"]


# ================================================================================================ stage: states
def causal_wk():
    sel = pd.read_csv(OUTPUT_DIR / "step1c_causal_velocity_selection.csv")
    r = sel[sel["selected"]].iloc[0]
    return int(r["window"]), int(r["order"])


def states_match(args):
    mid, W, K = args
    ta = tracking_arrays(mid)
    ev = load_events(mid)
    half = load_match(mid)["pitch_length"] / 2
    v = causal_velocity(ta.xy, ta.period, W, K)
    n_f = len(ta.frame)
    last_det = np.maximum.accumulate(np.where(ta.detected, np.arange(n_f)[:, None], -1), axis=0)
    pp = ev[ev["event_type"] == "player_possession"].reset_index(drop=True)
    N = len(pp)
    A = np.full((N, NMAX, 4), np.nan, np.float32)
    D = np.full((N, NMAX, 4), np.nan, np.float32)
    Adet, Ddet = np.zeros((N, NMAX), bool), np.zeros((N, NMAX), bool)
    Atsd, Dtsd = np.full((N, NMAX), np.nan, np.float32), np.full((N, NMAX), np.nan, np.float32)
    ball = np.full((N, 2), np.nan, np.float32)
    carr = np.full(N, -1, np.int16)
    meta = []
    for i, r in enumerate(pp.itertuples(index=False)):
        f = int(r.frame_start)
        ok = 0 <= f < n_f and np.isfinite(r.period) and (r.team_id, int(r.period)) in ta.attack_sign
        rec = {"match_id": mid, "event_id": r.event_id, "frame": f, "period": r.period, "team_id": r.team_id,
               "player_id": r.player_id, "frame_end": r.frame_end, "start_type": r.start_type,
               "end_type": r.end_type, "lead_to_shot": r.lead_to_shot, "game_state": r.game_state,
               "phase": r.team_in_possession_phase_type, "half_len": half, "state_ok": False}
        for c in EPV_COLS:
            rec[c] = getattr(r, c)
        if ok:
            s = ta.attack_sign[(r.team_id, int(r.period))]
            on = np.flatnonzero(ta.present[f])
            att = on[ta.team_ids[on] == r.team_id]
            dfn = on[ta.team_ids[on] != r.team_id]
            if 0 < len(att) <= NMAX and 0 < len(dfn) <= NMAX:
                for arr, det, tsd, cols in ((A, Adet, Atsd, att), (D, Ddet, Dtsd, dfn)):
                    arr[i, :len(cols), :2] = ta.xy[f, cols] * s
                    arr[i, :len(cols), 2:] = v[f, cols] * s
                    det[i, :len(cols)] = ta.detected[f, cols]
                    tsd[i, :len(cols)] = np.where(last_det[f, cols] >= 0, f - last_det[f, cols], np.nan)
                k = np.flatnonzero(ta.player_ids[att] == r.player_id)
                carr[i] = k[0] if len(k) else -1
                b = ta.ball[f, :2] * s
                rec["ball_src"] = "tracking"
                if not np.isfinite(b).all():
                    b = A[i, carr[i], :2] if carr[i] >= 0 else np.array([np.nan, np.nan])
                    rec["ball_src"] = "carrier"
                ball[i] = b
                rec["state_ok"] = bool(np.isfinite(ball[i]).all())
                rec["carrier_detected"] = bool(Adet[i, carr[i]]) if carr[i] >= 0 else np.nan
                rec["n_att"], rec["n_def"] = len(att), len(dfn)
        meta.append(rec)
    return pd.DataFrame(meta), dict(A=A, D=D, Adet=Adet, Ddet=Ddet, Atsd=Atsd, Dtsd=Dtsd, ball=ball, carr=carr)


def stage_states(n):
    W, K = causal_wk()
    log(f"states: causal velocity window {W} order {K} (step 1c, LEARNED)")
    metas, arrs = [], []
    for mid in mids_used(n):
        m, a = states_match((mid, W, K))
        metas.append(m)
        arrs.append(a)
        log(f"  match {mid}: {len(m)} possessions, ok {int(m['state_ok'].sum())}")
    meta = pd.concat(metas, ignore_index=True)
    out = {k: np.concatenate([a[k] for a in arrs]) for k in arrs[0]}
    meta.to_parquet(cpath("step4_states_meta.parquet"))
    np.savez_compressed(cpath("step4_states.npz"), **out)
    log(f"states: {len(meta)} possessions, {int(meta['state_ok'].sum())} usable")


# ================================================================================================ features
def features(ball, A, D, carr, half):
    """State-only features. ball (N,2); A, D (N,11,4) attackers / defenders x, y, vx, vy (attacking frame of A);
    carr (N,) slot of the in-possession player in A (-1 = unknown); half (N,) half pitch length."""
    bx, by = ball[:, 0].astype(float), ball[:, 1].astype(float)
    n = len(bx)
    out = {"ball_x": bx, "ball_absy": np.abs(by) if P.STEP4_USE_ABS_Y.value else by}
    dx = half - bx
    out["d_goal"] = np.hypot(dx, by)
    g = P.STEP4_GOAL_WIDTH.value / 2
    out["goal_angle"] = np.abs(np.arctan2(g - by, dx) - np.arctan2(-g - by, dx))
    ax, ay, dfx, dfy = A[..., 0], A[..., 1], D[..., 0], D[..., 1]
    cmask = np.zeros(A.shape[:2], bool)
    has = carr >= 0
    cmask[np.flatnonzero(has), carr[has]] = True
    out["n_att_ahead"] = np.sum((ax > bx[:, None]) & ~cmask, 1).astype(float)
    out["n_def_goalside"] = np.sum(dfx > bx[:, None], 1).astype(float)
    dd = np.hypot(dfx - bx[:, None], dfy - by[:, None])
    da = np.where(cmask, np.nan, np.hypot(ax - bx[:, None], ay - by[:, None]))
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        out["nn_def_d"] = np.nanmin(dd, 1)
        srt = np.sort(np.where(np.isnan(dfx), -np.inf, dfx), 1)
        out["def_line_x"] = np.where(np.isfinite(srt[:, -2]), srt[:, -2], np.nan)
        for nm, x, y in (("att", ax, ay), ("def", dfx, dfy)):
            cx, cy = np.nanmean(x, 1), np.nanmean(y, 1)
            out[f"{nm}_cx"] = cx
            out[f"{nm}_spread"] = np.sqrt(np.nanmean((x - cx[:, None]) ** 2 + (y - cy[:, None]) ** 2, 1))
    cs = np.full(n, np.nan)
    cs[has] = np.hypot(A[np.flatnonzero(has), carr[has], 2], A[np.flatnonzero(has), carr[has], 3])
    out["carrier_speed"] = cs
    for h in H_GRID:
        cd, ca = dens_cols(h)
        out[cd] = np.nansum(np.exp(-dd ** 2 / (2 * h * h)), 1)
        out[ca] = np.nansum(np.exp(-da ** 2 / (2 * h * h)), 1)
    return pd.DataFrame(out).astype(np.float32)


def rotate(ball, A, D):
    """Opponent's view: field rotated 180 deg (x, y, vx, vy negated), teams swapped; carrier = new attacker nearest
    the ball."""
    nb, nA, nD = -ball, -D, -A
    d = np.hypot(nA[..., 0] - nb[:, None, 0], nA[..., 1] - nb[:, None, 1])
    d = np.where(np.isnan(d), np.inf, d)
    c = np.argmin(d, 1).astype(np.int16)
    c[~np.isfinite(d.min(1))] = -1
    return nb, nA, nD, c


# ================================================================================================ stage: hypo
def event_arrays(pl):
    pl = pl.sort_values(["match_id", "event_id", "is_attacker"], ascending=[True, True, False]).copy()
    ev = pl[["match_id", "event_id"]].drop_duplicates().reset_index(drop=True)
    ev["e"] = np.arange(len(ev))
    pl = pl.merge(ev, on=["match_id", "event_id"])
    pl["slot"] = pl.groupby(["e", "is_attacker"]).cumcount()
    assert pl["slot"].max() < NMAX
    Ne = len(ev)
    out = {}
    for side, flag in (("A", True), ("D", False)):
        q = pl[pl["is_attacker"] == flag]
        X = np.full((Ne, NMAX, 4), np.nan, np.float32)
        e, s = q["e"].to_numpy(), q["slot"].to_numpy()
        X[e, s] = q[["x", "y", "vx", "vy"]].to_numpy(np.float32)
        pid = np.full((Ne, NMAX), -1, np.int64)
        pid[e, s] = q["player_id"].to_numpy()
        det = np.zeros((Ne, NMAX), bool)
        det[e, s] = q["is_detected"].to_numpy(bool)
        out[side], out[side + "pid"], out[side + "det"] = X, pid, det
    passer = pl[pl["is_passer"]].set_index("e")["slot"]
    out["passer_slot"] = np.full(Ne, -1, np.int16)
    out["passer_slot"][passer.index.to_numpy()] = passer.to_numpy()
    return ev, out


def stage_hypo(n):
    mids = set(mids_used(n))
    pl = pd.read_parquet(CACHE / "step1c_players.parquet")
    pl = pl[pl["match_id"].isin(mids)]
    ps = pd.read_parquet(CACHE / "step1c_passes.parquet")
    ps = ps[ps["match_id"].isin(mids)]
    op = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet",
                         columns=["match_id", "event_id", "player_id", "is_receiver", "offside", "is_detected", "dist",
                                  "p", "dest_x", "dest_y", "dest_T", "traj", "dest_is_feet", "sc_xpass_completion"])
    op = op[op["match_id"].isin(mids)].reset_index(drop=True)
    half = {m: load_match(m)["pitch_length"] / 2 for m in mids}
    ev, E = event_arrays(pl)
    log(f"hypo: {len(ev)} pass events with contact players, {len(op)} options")
    # ---- real contact state (ball at the contact frame, carrier = passer)
    ce = ev.merge(ps[["match_id", "event_id", "ball_x", "ball_y"]], on=["match_id", "event_id"], how="left")
    cb = ce[["ball_x", "ball_y"]].to_numpy(np.float32)
    fc = features(cb, E["A"], E["D"], E["passer_slot"], ce["match_id"].map(half).to_numpy(float))
    fc.insert(0, "event_id", ce["event_id"].to_numpy())
    fc.insert(0, "match_id", ce["match_id"].to_numpy())
    fc.to_parquet(cpath("step4_hyp_contact.parquet"))
    # ---- options
    op = op.merge(ev, on=["match_id", "event_id"], how="inner").reset_index(drop=True)
    e = op["e"].to_numpy()
    rs = np.full(len(op), -1, np.int16)
    hit = E["Apid"][e] == op["player_id"].to_numpy()[:, None]
    rs[hit.any(1)] = np.argmax(hit, 1)[hit.any(1)]
    op["rec_slot_found"] = rs >= 0
    T = op["dest_T"].to_numpy(float)
    dest = op[["dest_x", "dest_y"]].to_numpy(np.float32)
    hv = op["match_id"].map(half).to_numpy(float)
    keys = op[["match_id", "event_id", "player_id"]]
    nan_vel = (np.isnan(E["A"][e][..., 2]) & ~np.isnan(E["A"][e][..., 0])).sum(1) + \
              (np.isnan(E["D"][e][..., 2]) & ~np.isnan(E["D"][e][..., 0])).sum(1)
    op["n_nan_vel"] = nan_vel
    op[["match_id", "event_id", "player_id", "is_receiver", "offside", "is_detected", "dist", "p", "dest_x", "dest_y",
        "dest_T", "traj", "dest_is_feet", "sc_xpass_completion", "rec_slot_found", "n_nan_vel"]].to_parquet(
        cpath("step4_hyp_options.parquet"))
    log(f"hypo: receiver slot found {op['rec_slot_found'].mean():.4f}; options with >=1 undefined velocity "
        f"{(nan_vel > 0).mean():.4f}; T finite {np.isfinite(T).mean():.4f}")
    rows = np.flatnonzero(rs >= 0)
    for var in ("ii", "i"):
        A = E["A"][e].copy()
        D = E["D"][e].copy()
        A_l, D_l = A, D
        if var == "ii":
            for X in (A, D):
                vel = np.nan_to_num(X[..., 2:])
                X[..., :2] = X[..., :2] + vel * T[:, None, None].astype(np.float32)
            # loss: the receiver is NOT snapped; the defender nearest the destination wins the ball (snapped)
            A_l, D_l = A.copy(), D.copy()
            dd = np.hypot(D_l[..., 0] - dest[:, None, 0], D_l[..., 1] - dest[:, None, 1])
            jd = np.argmin(np.where(np.isnan(dd), np.inf, dd), 1)
            D_l[np.arange(len(D_l)), jd, 0], D_l[np.arange(len(D_l)), jd, 1] = dest[:, 0], dest[:, 1]
            A[rows, rs[rows], 0], A[rows, rs[rows], 1] = dest[rows, 0], dest[rows, 1]
        fs = features(dest, A, D, rs, hv)
        nb, nA, nD, c = rotate(dest, A_l, D_l)

        fl = features(nb, nA, nD, c, hv)
        for kind, F in (("succ", fs), ("loss", fl)):
            F = pd.concat([keys, F], axis=1)
            F.to_parquet(cpath(f"step4_hyp_{var}_{kind}.parquet"))
        log(f"hypo: variant ({var}) success + loss features written")
        del A, D, nA, nD


# ================================================================================================ CV helpers
class StratifiableHGBClassifier(HistGradientBoostingClassifier):
    def fit(self, X: np.ndarray, y: np.ndarray, *args: object, **kwargs: object) -> "StratifiableHGBClassifier":
        if np.unique(y, return_counts=True)[1].min() >= 2:
            return super().fit(X, y, *args, **kwargs)
        requested = self.early_stopping
        self.set_params(early_stopping=False)
        try:
            return super().fit(X, y, *args, **kwargs)
        finally:
            self.set_params(early_stopping=requested)


def hgb(kind, seed, **kw):
    cls = HistGradientBoostingRegressor if kind == "reg" else StratifiableHGBClassifier
    return cls(**{**dict(learning_rate=P.STEP4_HGB_LR.value, max_iter=P.STEP4_HGB_MAX_ITER.value, early_stopping=True,
                         random_state=seed, **P.STEP4_HGB_ES.value), **kw})


def check_stopped(m: HistGradientBoostingRegressor | HistGradientBoostingClassifier
                  ) -> HistGradientBoostingRegressor | HistGradientBoostingClassifier:
    """Check of STEP4_HGB_MAX_ITER: a model fitted with early stopping must stop before the cap (fast mode, whose cap
    is cut on purpose, is exempt)."""
    if getattr(m, "do_early_stopping_", False) and m.n_iter_ >= m.max_iter and not P.fast_mode():
        raise RuntimeError(f"HGB reached the iteration cap {m.max_iter} before early stopping decided "
                           f"(params STEP4_HGB_MAX_ITER)")
    return m


def inner_cv(kind: str, X: np.ndarray, y: np.ndarray, g: np.ndarray, hp: dict, seed: int) -> CvScore:
    """Inner-CV loss (MSE for reg, multinomial log-loss for clf) over leave-one-group-out of the training set: mean
    weighted by the held-out group sizes and its standard error across the groups (selection.cv_score)."""
    from sklearn.metrics import log_loss
    losses, ns = [], []
    for k in np.unique(g):
        tr, va = g != k, g == k
        m = check_stopped(hgb(kind, seed, **hp).fit(X[tr], y[tr]))
        if kind == "reg":
            losses.append(np.mean((m.predict(X[va]) - y[va]) ** 2))
        else:
            losses.append(log_loss(y[va], m.predict_proba(X[va]), labels=m.classes_))
        ns.append(va.sum())
    return cv_score(losses, ns)


def inner_cv_curves(X: np.ndarray, y: np.ndarray, g: np.ndarray, hp: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Motion HGB (STEP4_MOTION_ITERATIONS): one fit per inner fold, scored on that held-out fold (whole matches) at
    every iteration and stopped STEP4_MOTION_ES_PATIENCE iterations after its own best; every fold that stopped earlier
    is then continued (warm start, same trees) to the longest fit, so all curves share one length. Returns the held-out
    MSE curves (folds x iterations; column t-1 = after t iterations) and the held-out fold sizes."""
    fits, ns = [], []
    for k in np.unique(g):
        tr, va = g != k, g == k
        m = hgb("reg", seed, **hp).set_params(n_iter_no_change=P.STEP4_MOTION_ES_PATIENCE.value)
        fits.append((check_stopped(m.fit(X[tr], y[tr], X_val=X[va], y_val=y[va])), tr, va))
        ns.append(va.sum())
    n = max(m.n_iter_ for m, _, _ in fits)
    curves = []
    for m, tr, va in fits:
        if m.n_iter_ < n:
            m.set_params(warm_start=True, max_iter=n, n_iter_no_change=n).fit(X[tr], y[tr], X_val=X[va], y_val=y[va])
        curves.append(-2.0 * np.asarray(m.validation_score_, float)[1:n + 1])
    return np.array(curves), np.asarray(ns, float)


def nested_curve_score(C: np.ndarray, ns: np.ndarray) -> CvScore:
    """Honest inner-CV score of early stopping on the mean curve: each fold is scored at the iteration count that the
    other folds' weighted mean curve chose (leave-one-fold-out), so no fold scores the count it picked."""
    losses = []
    for k in range(C.shape[0]):
        o = np.arange(C.shape[0]) != k
        losses.append(float(C[k, int(np.argmin(ns[o] @ C[o]))]))
    return cv_score(losses, ns)


def pick_motion(curves: dict[int, tuple[np.ndarray, np.ndarray]], grid: list[dict]
                ) -> tuple[int, dict[int, int], dict[int, CvScore]]:
    """Each grid point: iterations = argmin of its fold-weighted mean held-out curve (early stopping decided out of
    match), score = nested_curve_score; the grid point is chosen by SELECTION_RULE on those scores (pick_hgb). Returns
    (index, {index: iterations}, {index: CvScore}). Check (raises outside fast mode): every mean curve is observed for
    STEP4_MOTION_ES_PATIENCE iterations past its minimum, as each fold's own early stop is."""
    its, scores = {}, {}
    for i, (C, ns) in curves.items():
        t = int(np.argmin(ns @ C))
        if t + 1 + P.STEP4_MOTION_ES_PATIENCE.value > C.shape[1] and not P.fast_mode():
            raise RuntimeError(f"motion HGB {grid[i]}: mean held-out curve minimum at {t + 1} of {C.shape[1]} "
                               f"iterations is not followed by STEP4_MOTION_ES_PATIENCE; raise it")
        its[i], scores[i] = t + 1, nested_curve_score(C, ns)
    return pick_hgb(scores, grid), its, scores


def fit_iterations(X: np.ndarray, y: np.ndarray, hp: dict, n_iter: int, seed: int) -> HistGradientBoostingRegressor:
    """Final motion HGB on every training row with the selected iteration count (no early stopping)."""
    return hgb("reg", seed, **hp).set_params(max_iter=n_iter, early_stopping=False).fit(X, y)


def pick_hgb(scores: dict[int, CvScore], grid: list[dict]) -> int:
    """Index of the HGB hyper-parameters chosen by SELECTION_RULE (simplicity order SELECTION_SIMPLER['hgb'])."""
    key = simplicity("hgb")
    return select(scores, lambda i: key(grid[i]))


def zone_grid_fit(bx, bay, y, nx, ny):
    """Cell means on an (x, |y|) grid (multi-column y allowed); empty cells fall back to the training mean."""
    L, Wd = P.STEP4_HALF_LEN_MAX.value, P.STEP4_HALF_WID_MAX.value
    ix = np.clip(((bx + L) / (2 * L) * nx).astype(int), 0, nx - 1)
    iy = np.clip((bay / Wd * ny).astype(int), 0, ny - 1)
    y2 = y.reshape(len(y), -1)
    S = np.zeros((nx * ny, y2.shape[1]))
    np.add.at(S, ix * ny + iy, y2)
    C = np.bincount(ix * ny + iy, minlength=nx * ny)[:, None]
    M = np.where(C > 0, S / np.maximum(C, 1), y2.mean(0))
    return dict(kind="grid", nx=nx, ny=ny, M=M)


def zone_smooth_fit(bx, bay, y, h):
    from scipy.ndimage import gaussian_filter
    L, Wd, b = P.STEP4_HALF_LEN_MAX.value, P.STEP4_HALF_WID_MAX.value, P.STEP4_ZONE_BIN_M.value
    nx, ny = int(np.ceil(2 * L / b)), int(np.ceil(Wd / b))
    ix = np.clip(((bx + L) / b).astype(int), 0, nx - 1)
    iy = np.clip((bay / b).astype(int), 0, ny - 1)
    y2 = y.reshape(len(y), -1)
    C = np.zeros((nx, ny))
    np.add.at(C, (ix, iy), 1.0)
    Cf = gaussian_filter(C, h / b, mode="reflect")
    M = np.empty((nx, ny, y2.shape[1]))
    for j in range(y2.shape[1]):
        S = np.zeros((nx, ny))
        np.add.at(S, (ix, iy), y2[:, j])
        Sf = gaussian_filter(S, h / b, mode="reflect")
        M[..., j] = np.where(Cf > 1e-6, Sf / np.maximum(Cf, 1e-12), y2[:, j].mean())
    return dict(kind="smooth", h=h, M=M, nx=nx, ny=ny)


def zone_predict(z, bx, bay):
    L, Wd = P.STEP4_HALF_LEN_MAX.value, P.STEP4_HALF_WID_MAX.value
    if z["kind"] == "grid":
        ix = np.clip(((bx + L) / (2 * L) * z["nx"]).astype(int), 0, z["nx"] - 1)
        iy = np.clip((bay / Wd * z["ny"]).astype(int), 0, z["ny"] - 1)
        out = z["M"][ix * z["ny"] + iy]
    else:
        b = P.STEP4_ZONE_BIN_M.value
        ix = np.clip(((bx + L) / b).astype(int), 0, z["nx"] - 1)
        iy = np.clip((bay / b).astype(int), 0, z["ny"] - 1)
        out = z["M"][ix, iy]
    return out[:, 0] if out.shape[1] == 1 else out


def zone_scores(bx: np.ndarray, bay: np.ndarray, y: np.ndarray, g: np.ndarray, kind: str,
                loss: Callable[[np.ndarray, np.ndarray], float]) -> dict[tuple | float, CvScore]:
    """Inner-CV score (selection.cv_score) of every zone-grid (kind 'grid') or smoothing-bandwidth candidate."""
    cands = P.STEP4_ZONE_GRIDS.value if kind == "grid" else P.STEP4_ZONE_SMOOTH_H.value
    out = {}
    for c in cands:
        ls, ns = [], []
        for k in np.unique(g):
            tr, va = g != k, g == k
            z = zone_grid_fit(bx[tr], bay[tr], y[tr], *c) if kind == "grid" else zone_smooth_fit(bx[tr], bay[tr], y[tr], c)
            ls.append(loss(y[va], zone_predict(z, bx[va], bay[va])))
            ns.append(va.sum())
        out[c] = cv_score(ls, ns)
    return out


def zone_select(bx, bay, y, g, kind, loss):
    cands = P.STEP4_ZONE_GRIDS.value if kind == "grid" else P.STEP4_ZONE_SMOOTH_H.value
    c = select(zone_scores(bx, bay, y, g, kind, loss), simplicity("zone_grid" if kind == "grid" else "zone_smooth_h"))
    z = zone_grid_fit(bx, bay, y, *c) if kind == "grid" else zone_smooth_fit(bx, bay, y, c)
    edge = c in (cands[0], cands[-1])
    return z, c, edge


def folds_map():
    f = pd.read_csv(OUTPUT_DIR / P.STEP4_FOLDS_CSV.value)
    return dict(zip(f["match_id"], f["fold"]))


def hp_grid():
    g = P.STEP4_HGB_GRID.value
    return [dict(zip(g, v)) for v in itertools.product(*g.values())]


# ================================================================================================ stage: fit
def real_features():
    meta = pd.read_parquet(cpath("step4_states_meta.parquet"))
    S = dict(np.load(cpath("step4_states.npz")))
    F = features(S["ball"], S["A"], S["D"], S["carr"], meta["half_len"].to_numpy(float))
    return meta, F, S


def stage_fit(n):
    meta, F, _ = real_features()
    fm = folds_map()
    meta["fold"] = meta["match_id"].map(fm)
    meta["y"] = meta["possession_epv_for_start"] - meta["possession_epv_against_start"]
    trn = meta["state_ok"].to_numpy(bool) & meta["y"].notna().to_numpy()
    log(f"fit: {trn.sum()} training states (EPV target and state available) of {len(meta)}")
    hyp = {k: pd.read_parquet(cpath(f"step4_hyp_{k}.parquet")) for k in ("ii_succ", "ii_loss", "i_succ", "i_loss", "contact")}
    for k, h in hyp.items():
        h["fold"] = h["match_id"].map(fm)
    rec_ball = None
    gs_map = {"winning": 1.0, "drawing": 0.0, "losing": -1.0}
    meta["gs"] = meta["game_state"].map(gs_map)
    seed = P.STEP4_SEED.value
    oof = pd.DataFrame(index=meta.index, columns=["V", "Zgrid", "Zsmooth", "V_gs"], dtype=float)
    hyp_pred = {k: pd.DataFrame(index=h.index, columns=["V", "Zgrid", "Zsmooth"], dtype=float) for k, h in hyp.items()}
    learned, models = [], {}
    y_all = meta["y"].to_numpy(float)
    for k in sorted(meta.loc[trn, "fold"].unique()):
        tr = trn & (meta["fold"] != k).to_numpy()
        te = meta["state_ok"].to_numpy(bool) & (meta["fold"] == k).to_numpy()
        g, y = meta.loc[tr, "fold"].to_numpy(), y_all[tr]
        # bandwidth (two-stage inner CV, default hyper-parameters)
        hs = {h: inner_cv("reg", F.loc[tr, BASE + dens_cols(h)].to_numpy(), y, g, P.STEP4_HGB_DEFAULT.value, seed)
              for h in H_GRID}
        h_best = select(hs, simplicity("kernel_h"))
        cols = BASE + dens_cols(h_best)
        X = F.loc[tr, cols].to_numpy()
        hps = {i: inner_cv("reg", X, y, g, hp, seed) for i, hp in enumerate(hp_grid())}
        hp_best = hp_grid()[pick_hgb(hps, hp_grid())]
        m = check_stopped(hgb("reg", seed, **hp_best).fit(X, y))
        mgs = check_stopped(hgb("reg", seed, **hp_best).fit(np.column_stack([X, meta.loc[tr, "gs"].to_numpy()]), y))
        oof.loc[te, "V"] = m.predict(F.loc[te, cols].to_numpy())
        oof.loc[te, "V_gs"] = mgs.predict(np.column_stack([F.loc[te, cols].to_numpy(), meta.loc[te, "gs"].to_numpy()]))
        bx, bay = F.loc[tr, "ball_x"].to_numpy(float), F.loc[tr, "ball_absy"].to_numpy(float)
        mse = lambda a, b: float(np.mean((a - b) ** 2))  # noqa: E731
        zg, cg, eg = zone_select(bx, bay, y, g, "grid", mse)
        zs, csm, es = zone_select(bx, bay, y, g, "smooth", mse)
        for nm, z in (("Zgrid", zg), ("Zsmooth", zs)):
            oof.loc[te, nm] = zone_predict(z, F.loc[te, "ball_x"].to_numpy(float), F.loc[te, "ball_absy"].to_numpy(float))
        for key, h in hyp.items():
            r = (h["fold"] == k).to_numpy()
            if r.any():
                hyp_pred[key].loc[r, "V"] = m.predict(h.loc[r, cols].to_numpy())
                for nm, z in (("Zgrid", zg), ("Zsmooth", zs)):
                    hyp_pred[key].loc[r, nm] = zone_predict(z, h.loc[r, "ball_x"].to_numpy(float),
                                                            h.loc[r, "ball_absy"].to_numpy(float))
        models[k] = dict(model=m, cols=cols, h=h_best, zgrid=zg, zsmooth=zs,
                         mu=F.loc[tr, cols].mean().to_numpy(), sd=F.loc[tr, cols].std().to_numpy())
        learned.append({"fold": k, "kernel_h": h_best, "kernel_h_at_edge": h_best in (H_GRID[0], H_GRID[-1]),
                        **{f"hp_{a}": b for a, b in hp_best.items()}, "n_iter": m.n_iter_,
                        "zone_grid": str(cg), "zone_grid_edge": eg, "zone_smooth_h": csm, "zone_smooth_edge": es,
                        "selection_rule": P.SELECTION_RULE.value, **{f"innerMSE_h{h:g}": s.mean for h, s in hs.items()},
                        **{f"innerMSE_se_h{h:g}": s.se for h, s in hs.items()},
                        **{f"innerMSE_hp{i}": s.mean for i, s in hps.items()}, **{f"innerMSE_se_hp{i}": s.se for i, s in hps.items()}})
        log(f"fit fold {k}: h={h_best} hp={hp_best} iters={m.n_iter_} zone={cg} smooth={csm}")
    pd.DataFrame(learned).to_csv(opath("step4_learned.csv"), index=False)
    meta = pd.concat([meta, oof], axis=1)
    meta.to_parquet(cpath("step4_fit_real.parquet"))
    F.to_parquet(cpath("step4_feat_real.parquet"))
    for key, h in hyp.items():
        pd.concat([h[["match_id", "event_id"] + (["player_id"] if "player_id" in h else [])], hyp_pred[key]],
                  axis=1).to_parquet(cpath(f"step4_fit_{key}.parquet"))
    with open(cpath("step4_models.pkl"), "wb") as fh:
        pickle.dump(models, fh)
    log("fit: done")


# ================================================================================================ stage: a2
def a2_labels(meta, W_s):
    """0 none, 1 shot for, 2 shot against: the first shot (end_type == shot, at frame_end) in the same period with
    frame_end >= state frame and within W_s seconds."""
    shots = meta[meta["end_type"] == "shot"][["match_id", "period", "frame_end", "team_id"]].sort_values("frame_end")
    lab = np.zeros(len(meta), int)
    dt = np.full(len(meta), np.nan)
    for (mid, per), idx in meta.groupby(["match_id", "period"]).groups.items():
        sh = shots[(shots["match_id"] == mid) & (shots["period"] == per)]
        if sh.empty:
            continue
        sf, st = sh["frame_end"].to_numpy(), sh["team_id"].to_numpy()
        f = meta.loc[idx, "frame"].to_numpy()
        j = np.searchsorted(sf, f, side="left")
        okj = j < len(sf)
        d = np.full(len(f), np.nan)
        d[okj] = (sf[j[okj]] - f[okj]) / TRACKING_FPS
        same = np.zeros(len(f), bool)
        same[okj] = st[j[okj]] == meta.loc[idx, "team_id"].to_numpy()[okj]
        pos = np.asarray(idx)
        dt[pos] = d
        lab[pos] = np.where(okj & (d <= W_s), np.where(same, 1, 2), 0)
    return lab, dt


def stage_a2(n):
    from sklearn.metrics import log_loss
    meta = pd.read_parquet(cpath("step4_fit_real.parquet"))
    F = pd.read_parquet(cpath("step4_feat_real.parquet"))
    with open(cpath("step4_models.pkl"), "rb") as fh:
        models = pickle.load(fh)
    ok = meta["state_ok"].to_numpy(bool)
    seed = P.STEP4_SEED.value
    rows = []
    for W_s in P.STEP4_A2_WINDOWS_S.value:
        lab, _ = a2_labels(meta, W_s)
        pr = np.full((len(meta), 3), np.nan)
        for k, md in models.items():
            tr, te = ok & (meta["fold"] != k).to_numpy(), ok & (meta["fold"] == k).to_numpy()
            m = check_stopped(hgb("clf", seed, **P.STEP4_HGB_DEFAULT.value).fit(F.loc[tr, md["cols"]].to_numpy(), lab[tr]))
            p = np.zeros((te.sum(), 3))
            p[:, m.classes_] = m.predict_proba(F.loc[te, md["cols"]].to_numpy())
            pr[te] = p
            prior = np.bincount(lab[tr], minlength=3) / tr.sum()
            pr_prior = np.tile(prior, (te.sum(), 1))
            rows.append({"window_s": W_s, "fold": k, "n": te.sum(),
                         "ll_model": log_loss(lab[te], np.clip(p, 1e-12, 1), labels=[0, 1, 2]),
                         "ll_prior": log_loss(lab[te], pr_prior, labels=[0, 1, 2])})
        r = pd.DataFrame([x for x in rows if x["window_s"] == W_s])
        gain = np.average(r["ll_prior"] - r["ll_model"], weights=r["n"])
        auc_f, auc_a = auc(pr[ok, 1], lab[ok] == 1), auc(pr[ok, 2], lab[ok] == 2)
        rows.append({"window_s": W_s, "fold": "all", "n": int(ok.sum()), "gain_nats": gain, "auc_for": auc_f,
                     "auc_against": auc_a, "share_for": float((lab[ok] == 1).mean()),
                     "share_against": float((lab[ok] == 2).mean())})
        log(f"a2 window {W_s}s: gain {gain:.5f} nats, AUC for {auc_f:.3f} against {auc_a:.3f}, "
            f"shares {np.mean(lab[ok] == 1):.4f}/{np.mean(lab[ok] == 2):.4f}")
    tab = pd.DataFrame(rows)
    tab.to_csv(opath("step4_a2_window.csv"), index=False)
    s = tab[tab["fold"] == "all"].set_index("window_s")
    W_best = float(s["gain_nats"].idxmax())
    W_auc = float(((s["auc_for"] + s["auc_against"]) / 2).idxmax())
    edges = (P.STEP4_A2_WINDOWS_S.value[0], P.STEP4_A2_WINDOWS_S.value[-1])
    log(f"a2: learned window {W_best}s (edge {W_best in edges}); AUC-argmax window {W_auc}s")
    out = meta[["match_id", "event_id"]].copy()
    _, dt = a2_labels(meta, np.inf)
    out["t_to_next_shot_s"] = dt
    for tag, W_s in (("", W_best), ("_aucw", W_auc)):
        lab, _ = a2_labels(meta, W_s)
        out[f"a2_label{tag}"] = lab
        P_ = np.full((len(meta), 3), np.nan)
        Z_ = np.full((len(meta), 3), np.nan)
        lrn = []
        for k, md in models.items():
            tr, te = ok & (meta["fold"] != k).to_numpy(), ok & (meta["fold"] == k).to_numpy()
            X, g = F.loc[tr, md["cols"]].to_numpy(), meta.loc[tr, "fold"].to_numpy()
            if tag == "":
                sc = {i: inner_cv("clf", X, lab[tr], g, hp, seed) for i, hp in enumerate(hp_grid())}
                hp = hp_grid()[pick_hgb(sc, hp_grid())]
            else:
                hp = P.STEP4_HGB_DEFAULT.value
            m = check_stopped(hgb("clf", seed, **hp).fit(X, lab[tr]))
            p = np.zeros((te.sum(), 3))
            p[:, m.classes_] = m.predict_proba(F.loc[te, md["cols"]].to_numpy())
            P_[te] = p
            Y = np.eye(3)[lab[tr]]
            brier = lambda a, b: float(np.mean(np.sum((np.eye(3)[a.argmax(1)] - b) ** 2, 1)))  # noqa: E731
            z, c, e = zone_select(F.loc[tr, "ball_x"].to_numpy(float), F.loc[tr, "ball_absy"].to_numpy(float), Y, g,
                                  "grid", brier)
            Z_[te] = zone_predict(z, F.loc[te, "ball_x"].to_numpy(float), F.loc[te, "ball_absy"].to_numpy(float))
            lrn.append({"window_s": W_s, "fold": k, **{f"hp_{a}": b for a, b in hp.items()}, "zone_grid": str(c),
                        "zone_edge": e})
        for j, nm in ((1, "for"), (2, "against")):
            out[f"a2_p_{nm}{tag}"], out[f"a2_z_{nm}{tag}"] = P_[:, j], Z_[:, j]
        if tag == "":
            pd.DataFrame(lrn).to_csv(opath("step4_a2_learned.csv"), index=False)
    out.attrs = {}
    out.to_parquet(cpath("step4_a2.parquet"))
    with open(cpath("step4_a2_window.json"), "w") as fh:
        json.dump({"W_best": W_best, "W_auc": W_auc, "edge": W_best in edges}, fh)
    log("a2: done")


# ================================================================================================ statistics
def auc(score, y):
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    ok = np.isfinite(score)
    s, y = score[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class Boot:
    def __init__(self, match_arr):
        self.m = np.asarray(match_arr)
        self.u = np.unique(self.m)
        self.idx = {u: np.flatnonzero(self.m == u) for u in self.u}
        rng = np.random.default_rng(P.STEP4_SEED.value)
        self.draws = [rng.choice(self.u, len(self.u)) for _ in range(P.STEP4_BOOT_B.value)]

    def ci(self, fn):
        est = fn(np.arange(len(self.m)))
        reps = np.array([fn(np.concatenate([self.idx[u] for u in d])) for d in self.draws])
        a = (1 - P.STEP4_CI_LEVEL.value) / 2
        lo, hi = np.nanquantile(reps, [a, 1 - a])
        return est, lo, hi


def fmt(t, d=4):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}; {t[2]:.{d}f}]"


def spearman(a, b):
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok])[0]) if ok.sum() > 2 else np.nan


# ================================================================================================ stage: report
def noise_ratio(meta, S, models, sigma_fn, rng):
    """Mean per-state SD of V over noise draws / between-state SD of V (real states, fold models)."""
    sd_draw = np.full(len(meta), np.nan)
    ok = meta["state_ok"].to_numpy(bool) & meta["V"].notna().to_numpy()
    half = meta["half_len"].to_numpy(float)
    for k, md in models.items():
        r = np.flatnonzero(ok & (meta["fold"] == k).to_numpy())
        preds = []
        for _ in range(P.STEP4_NOISE_DRAWS.value):
            A, D = S["A"][r].astype(float), S["D"][r].astype(float)
            for X, tsd, det in ((A, S["Atsd"][r], S["Adet"][r]), (D, S["Dtsd"][r], S["Ddet"][r])):
                sp, sv = sigma_fn(tsd, det)
                X[..., :2] += rng.normal(size=X[..., :2].shape) * sp[..., None]
                X[..., 2:] += rng.normal(size=X[..., 2:].shape) * sv[..., None]
            Fn = features(S["ball"][r], A, D, S["carr"][r], half[r])
            preds.append(md["model"].predict(Fn[md["cols"]].to_numpy()))
        sd_draw[r] = np.std(np.array(preds), 0, ddof=1)
    return sd_draw, ok


def stage_report(n):
    t_rep = time.perf_counter()
    meta = pd.read_parquet(cpath("step4_fit_real.parquet"))
    a2 = pd.read_parquet(cpath("step4_a2.parquet"))
    meta = meta.merge(a2, on=["match_id", "event_id"], how="left")
    with open(cpath("step4_a2_window.json")) as fh:
        wj = json.load(fh)
    with open(cpath("step4_models.pkl"), "rb") as fh:
        models = pickle.load(fh)
    S = dict(np.load(cpath("step4_states.npz")))
    md = []
    tabs = {}
    ev = meta["state_ok"].to_numpy(bool) & meta["y"].notna().to_numpy() & meta["V"].notna().to_numpy()
    R = meta[ev].reset_index(drop=True)
    bR = Boot(R["match_id"])
    # ---------------------------------------------------------------- target choice
    pp = meta
    cov = {c: float(pp[c].notna().mean()) for c in EPV_COLS}
    ps = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=["match_id", "event_id", "player_targeted_id",
                                                                    "pass_outcome", "frame", "high_pass"])
    ps = ps[ps["match_id"].isin(meta["match_id"].unique())]
    recs = pd.read_parquet(CACHE / "step2c_receptions.parquet")
    recs = recs.merge(ps, on=["match_id", "event_id"], how="left")
    meta["rec_row"] = np.arange(len(meta))
    st = meta[["match_id", "frame", "player_id", "event_id", "y", "V", "Zgrid", "Zsmooth",
               "possession_epv_for_start", "rec_row"]].rename(
        columns={"event_id": "rec_event_id", "player_id": "player_targeted_id", "frame": "rec_frame",
                 "y": "EPV_real", "V": "V_real", "Zgrid": "Zgrid_real", "Zsmooth": "Zsmooth_real"})
    rj = recs.merge(st, on=["match_id", "rec_frame", "player_targeted_id"], how="inner")
    passer = meta[["match_id", "event_id", "pass_reception_epv_for", "pass_reception_epv_against", "pass_epv_total"]]
    rj = rj.merge(passer, on=["match_id", "event_id"], how="left")
    t_rows = [{"check": "coverage " + c, "value": cov[c]} for c in EPV_COLS]
    okr = rj["pass_reception_epv_for"].notna() & rj["possession_epv_for_start"].notna()
    t_rows += [{"check": "Spearman pass_reception_epv_for (passer row) vs receiver possession_epv_for_start",
                "value": spearman(rj.loc[okr, "pass_reception_epv_for"].to_numpy(), rj.loc[okr, "possession_epv_for_start"].to_numpy())},
               {"check": "median |diff| of the two", "value": float(np.median(np.abs(
                   rj.loc[okr, "pass_reception_epv_for"] - rj.loc[okr, "possession_epv_for_start"])))},
               {"check": "n receptions matched", "value": int(okr.sum())},
               {"check": "Spearman for_start vs against_start (all possessions)",
                "value": spearman(pp["possession_epv_for_start"].to_numpy(float), pp["possession_epv_against_start"].to_numpy(float))},
               {"check": "share usable training states (state ok & target)", "value": float(ev.mean())}]
    tabs["target"] = pd.DataFrame(t_rows)
    # ---------------------------------------------------------------- (a)
    y, V = R["y"].to_numpy(float), R["V"].to_numpy(float)
    a_rows = []
    for zn in ("Zgrid", "Zsmooth"):
        Z = R[zn].to_numpy(float)
        d = bR.ci(lambda i: np.mean((V[i] - y[i]) ** 2) - np.mean((Z[i] - y[i]) ** 2))
        rel = bR.ci(lambda i: 1 - np.mean((V[i] - y[i]) ** 2) / np.mean((Z[i] - y[i]) ** 2))
        a_rows.append({"reference": zn, "MSE_V": np.mean((V - y) ** 2), "MSE_Z": np.mean((Z - y) ** 2),
                       "dMSE": d[0], "dMSE_lo": d[1], "dMSE_hi": d[2], "rel_reduction": rel[0], "rel_lo": rel[1],
                       "rel_hi": rel[2], "spearman_Z": spearman(Z, y), "pass": d[2] < 0})
    sp = bR.ci(lambda i: spearman(V[i], y[i]))
    r2 = 1 - np.mean((V - y) ** 2) / np.var(y)
    vgs = R["V_gs"].to_numpy(float)
    dgs = bR.ci(lambda i: np.mean((vgs[i] - y[i]) ** 2) - np.mean((V[i] - y[i]) ** 2))
    tabs["a"] = pd.DataFrame(a_rows)
    # ---------------------------------------------------------------- (b)
    b_rows = []
    for tag, W_s in (("", wj["W_best"]), ("_aucw", wj["W_auc"])):
        lab = R[f"a2_label{tag}"].to_numpy()
        for j, nm, sgn in ((1, "for", 1), (2, "against", -1)):
            yy = lab == j
            for score_nm, score, ref_nm, ref in (
                    ("V (EPV-distilled)", sgn * V, "Zgrid EPV", sgn * R["Zgrid"].to_numpy(float)),
                    ("V (EPV-distilled)", sgn * V, "Zsmooth EPV", sgn * R["Zsmooth"].to_numpy(float)),
                    ("A2 classifier", R[f"a2_p_{nm}{tag}"].to_numpy(float), "A2 zone grid",
                     R[f"a2_z_{nm}{tag}"].to_numpy(float))):
                d = bR.ci(lambda i: auc(score[i], yy[i]) - auc(ref[i], yy[i]))
                b_rows.append({"window_s": W_s, "window": "learned" if tag == "" else "AUC-argmax (sens.)",
                               "outcome": nm, "n_pos": int(yy.sum()), "score": score_nm, "reference": ref_nm,
                               "AUC_score": auc(score, yy), "AUC_ref": auc(ref, yy), "dAUC": d[0], "lo": d[1],
                               "hi": d[2], "pass": d[1] > 0})
    tabs["b"] = pd.DataFrame(b_rows)
    # ---------------------------------------------------------------- hypothetical predictions
    opt = pd.read_parquet(cpath("step4_hyp_options.parquet"))
    H = {}
    for key in ("ii_succ", "ii_loss", "i_succ", "i_loss"):
        h = pd.read_parquet(cpath(f"step4_fit_{key}.parquet"))
        H[key] = h
    hc = pd.read_parquet(cpath("step4_fit_contact.parquet")).rename(columns={"V": "V_contact", "Zgrid": "Zgrid_contact",
                                                                             "Zsmooth": "Zsmooth_contact"})
    po = opt.copy()
    po["opt_row"] = np.arange(len(po))
    for key in H:
        po[f"V_{key}"] = H[key]["V"].to_numpy()
        po[f"Zgrid_{key}"] = H[key]["Zgrid"].to_numpy()
        po[f"Zsmooth_{key}"] = H[key]["Zsmooth"].to_numpy()
    po["V_success_ii"], po["V_loss_ii"] = po["V_ii_succ"], -po["V_ii_loss"]
    po["V_success_i"], po["V_loss_i"] = po["V_i_succ"], -po["V_i_loss"]
    po = po.merge(hc, on=["match_id", "event_id"], how="left")
    # ---------------------------------------------------------------- (c)
    ch = po[po["is_receiver"].astype(bool)].merge(
        rj[["match_id", "event_id", "rec_ok", "pass_outcome", "EPV_real", "V_real", "Zgrid_real", "Zsmooth_real",
            "rec_frame", "high_pass", "rec_row"]],
        on=["match_id", "event_id"], how="inner")
    diag = pd.read_parquet(CACHE / "step3v7_pass_diag.parquet", columns=["match_id", "event_id", "lofted_obs"])
    ch = ch.merge(diag, on=["match_id", "event_id"], how="left")
    ch = ch[(ch["pass_outcome"] == "successful") & ch["rec_ok"].astype(bool) & ch["V_real"].notna()
            & ch["EPV_real"].notna() & ch["V_ii_succ"].notna()].reset_index(drop=True)
    bands, labels = P.STEP2_DIST_BANDS.value, P.STEP2_DIST_BAND_LABELS.value
    ch["band"] = pd.cut(ch["dist"], bands, labels=labels, right=False).astype(str)
    sd_z, sd_v = {zn: float(np.std(R[zn])) for zn in ("Zgrid", "Zsmooth")}, float(np.std(V))
    c_rows = []

    def c_block(sub, label):
        b = Boot(sub["match_id"])
        for var in ("ii", "i"):
            vh = sub[f"V_{var}_succ"].to_numpy(float)
            vr, er = sub["V_real"].to_numpy(float), sub["EPV_real"].to_numpy(float)
            for zn in ("Zgrid", "Zsmooth"):
                zh, zr = sub[f"{zn}_{var}_succ"].to_numpy(float), sub[f"{zn}_real"].to_numpy(float)
                c1 = b.ci(lambda i: np.mean(np.abs(vh[i] - vr[i]) - np.abs(zh[i] - zr[i])))
                c2 = b.ci(lambda i: np.mean(np.abs(vh[i] - er[i]) - np.abs(zh[i] - er[i])))
                c3 = b.ci(lambda i: np.mean(np.abs(vh[i] - vr[i]) / sd_v - np.abs(zh[i] - zr[i]) / sd_z[zn]))
                pen = b.ci(lambda i: np.mean(np.abs(vh[i] - er[i]) - np.abs(vr[i] - er[i])))
                c_rows.append({"slice": label, "variant": var, "reference": zn, "n": len(sub),
                               "e_V_c1": np.mean(np.abs(vh - vr)), "e_Z_c1": np.mean(np.abs(zh - zr)),
                               "c1": c1[0], "c1_lo": c1[1], "c1_hi": c1[2], "c1_pass": c1[2] < 0,
                               "e_V_c2": np.mean(np.abs(vh - er)), "e_Z_c2": np.mean(np.abs(zh - er)),
                               "c2": c2[0], "c2_lo": c2[1], "c2_hi": c2[2], "c2_pass": c2[2] < 0,
                               "c3": c3[0], "c3_lo": c3[1], "c3_hi": c3[2], "c3_pass": c3[2] < 0,
                               "hyp_penalty": pen[0], "pen_lo": pen[1], "pen_hi": pen[2],
                               "spearman_Vhyp_EPVreal": spearman(vh, er), "spearman_Vreal_EPVreal": spearman(vr, er)})
    c_block(ch, "all")
    for bl in labels:
        s = ch[ch["band"] == bl]
        if s["match_id"].nunique() > 2 and len(s) > 30:
            c_block(s.reset_index(drop=True), f"band {bl}")
    for nm, m in (("ground (obs)", ch["lofted_obs"] == False), ("lofted (obs)", ch["lofted_obs"] == True),  # noqa: E712
                  ("receiver detected", ch["is_detected"].astype(bool)),
                  ("receiver extrapolated", ~ch["is_detected"].astype(bool))):
        s = ch[m.fillna(False).to_numpy(bool)]
        if len(s) > 30:
            c_block(s.reset_index(drop=True), nm)
    tabs["c"] = pd.DataFrame(c_rows)
    bc = Boot(ch["match_id"])
    vr_, er_ = ch["V_real"].to_numpy(float), ch["EPV_real"].to_numpy(float)
    v2_, v1_ = ch["V_ii_succ"].to_numpy(float), ch["V_i_succ"].to_numpy(float)
    iv_rows = []
    for nm, ref in (("|V_hyp - V_real|", vr_), ("|V_hyp - EPV_real|", er_)):
        t_ = bc.ci(lambda i: np.mean(np.abs(v2_[i] - ref[i]) - np.abs(v1_[i] - ref[i])))
        iv_rows.append({"error": nm, "ii_minus_i": t_[0], "lo": t_[1], "hi": t_[2]})
    tabs["c_ii_vs_i"] = pd.DataFrame(iv_rows)
    # which features does the construction get wrong? hypothetical chosen option vs the real reception state
    Fr = pd.read_parquet(cpath("step4_feat_real.parquet"))
    feats_h = {key: pd.read_parquet(cpath(f"step4_hyp_{key}.parquet")) for key in ("ii_succ", "ii_loss", "i_succ", "i_loss")}
    fhc = pd.read_parquet(cpath("step4_hyp_contact.parquet"))
    h_mode = float(pd.Series([m["h"] for m in models.values()]).mode().iloc[0])
    fcols = BASE + dens_cols(h_mode)
    Freal_rec = Fr.iloc[ch["rec_row"].to_numpy()][fcols].to_numpy(float)
    f_rows = []
    okreal = meta["state_ok"].to_numpy(bool) & meta["y"].notna().to_numpy()
    for j, c_ in enumerate(fcols):
        rr = Fr.loc[okreal, c_].to_numpy(float)
        qlo, qhi = np.nanquantile(rr, [0.005, 0.995])
        row = {"feature": c_, "real_reception_median": np.nanmedian(Freal_rec[:, j])}
        for var in ("ii", "i"):
            hh = feats_h[f"{var}_succ"].iloc[ch["opt_row"].to_numpy()][c_].to_numpy(float)
            row[f"{var}_median_diff"] = np.nanmedian(hh - Freal_rec[:, j])
            row[f"{var}_mae"] = np.nanmean(np.abs(hh - Freal_rec[:, j]))
            row[f"{var}_spearman"] = spearman(hh, Freal_rec[:, j])
        for key, fh in (("ii_succ", feats_h["ii_succ"]), ("ii_loss", feats_h["ii_loss"]), ("contact", fhc)):
            x_ = fh[c_].to_numpy(float)
            row[f"out99_{key}"] = float(np.mean((x_ < qlo) | (x_ > qhi)))
        f_rows.append(row)
    tabs["c_features"] = pd.DataFrame(f_rows)
    log("report: (c) done")
    # ---------------------------------------------------------------- (d)
    rng = np.random.default_rng(P.STEP4_SEED.value)
    sg = pd.read_csv(OUTPUT_DIR / P.STEP4_SIGMA_SOURCE.value).iloc[0]
    sp_, sv_ = float(sg["pos_noise_sd_per_coord_m"]), float(sg["vel_noise_sd_per_coord_ms"])
    meta_d = meta.copy()

    def sig_main(tsd, det):
        return np.full(tsd.shape, sp_), np.full(tsd.shape, sv_)

    def sig_extrap(tsd, det):
        s = np.full(tsd.shape, sp_)
        for lo, hi, med in P.STEP4_EXTRAP_ERR.value:
            m = ~det & (tsd >= lo) & (tsd <= hi)
            s[m] = med / np.sqrt(2 * np.log(2))
        s[~det & np.isnan(tsd)] = P.STEP4_EXTRAP_ERR.value[-1][2] / np.sqrt(2 * np.log(2))
        return s, np.full(tsd.shape, sv_)

    d_rows = []
    for nm, fn in (("step3 one-step noise (pre-registered)", sig_main),
                   ("extrapolation error for undetected (sensitivity)", sig_extrap)):
        sdd, okd = noise_ratio(meta_d, S, models, fn, rng)
        dd = pd.DataFrame({"match_id": meta_d["match_id"], "sd": sdd, "V": meta_d["V"]})[okd].reset_index(drop=True)
        b = Boot(dd["match_id"])
        sdv, vv = dd["sd"].to_numpy(), dd["V"].to_numpy()
        r = b.ci(lambda i: np.mean(sdv[i]) / np.std(vv[i]))
        d_rows.append({"noise": nm, "sigma_pos_m": sp_, "sigma_vel_ms": sv_, "mean_sd_draw": float(np.mean(sdv)),
                       "sd_between": float(np.std(vv)), "ratio": r[0], "lo": r[1], "hi": r[2], "pass": r[2] < 1,
                       "p95_state_ratio": float(np.quantile(sdv / np.std(vv), 0.95))})
        log(f"report: (d) {nm}: ratio {fmt(r)}")
    tabs["d"] = pd.DataFrame(d_rows)
    # ---------------------------------------------------------------- (e)
    from sklearn.neighbors import NearestNeighbors
    e_rows = []
    lo_all, hi_all = float(np.min(V)), float(np.max(V))
    real_out = []
    for k in models:
        te = (R["fold"] == k).to_numpy()
        lo, hi = V[~te].min(), V[~te].max()
        real_out.append(((V[te] < lo) | (V[te] > hi)).astype(float))
    R["out_real"] = np.nan
    for k, o in zip(models, real_out):
        R.loc[(R["fold"] == k).to_numpy(), "out_real"] = o
    nn_rows = []
    rng2 = np.random.default_rng(P.STEP4_SEED.value + 1)
    nnd = {key: np.full(len(po), np.nan) for key in feats_h}
    feats_h["contact"] = fhc
    nnd["contact"] = np.full(len(fhc), np.nan)
    po_c = fhc[["match_id", "event_id"]].merge(hc, on=["match_id", "event_id"], how="left")
    q_real = {}
    real_ok = meta["state_ok"].to_numpy(bool) & meta["y"].notna().to_numpy()
    for k, mdl in models.items():
        cols, mu, sd = mdl["cols"], mdl["mu"], np.where(mdl["sd"] > 0, mdl["sd"], 1)
        tr = real_ok & (meta["fold"] != k).to_numpy()
        te = real_ok & (meta["fold"] == k).to_numpy()
        Xtr = np.nan_to_num((Fr.loc[tr, cols].to_numpy() - mu) / sd)
        nnm = NearestNeighbors(n_neighbors=1).fit(Xtr)
        dte = nnm.kneighbors(np.nan_to_num((Fr.loc[te, cols].to_numpy() - mu) / sd))[0][:, 0]
        q_real[k] = np.quantile(dte, P.STEP4_NN_Q.value)
        nn_rows.append({"kind": "real held-out", "fold": k, "n": len(dte), "median": np.median(dte),
                        "q": q_real[k], "share_beyond_q": float(np.mean(dte > q_real[k]))})
        for key, fh in feats_h.items():
            r = np.flatnonzero((fh["match_id"].map(folds_map()) == k).to_numpy())
            if len(r) > P.STEP4_NN_SUB.value // len(models):
                r = np.sort(rng2.choice(r, P.STEP4_NN_SUB.value // len(models), replace=False))
            dh = nnm.kneighbors(np.nan_to_num((fh.loc[r, cols].to_numpy() - mu) / sd))[0][:, 0]
            nnd[key][r] = dh / q_real[k]
    for key in feats_h:
        vv = po_c["V_contact"].to_numpy(float) if key == "contact" else po[f"V_{key}"].to_numpy(float)
        outh = ((vv < lo_all) | (vv > hi_all)).astype(float)
        dfo = pd.DataFrame({"match_id": (po_c if key == "contact" else po)["match_id"].to_numpy(), "out": outh,
                            "nn": nnd[key]})
        b = Boot(pd.concat([R["match_id"], dfo["match_id"]], ignore_index=True))
        nR = len(R)
        allv = np.concatenate([R["out_real"].to_numpy(), outh])
        isr = np.r_[np.ones(nR, bool), np.zeros(len(dfo), bool)]
        ex = b.ci(lambda i: np.mean(allv[i][~isr[i]]) - np.nanmean(allv[i][isr[i]]))
        sub = dfo[dfo["nn"].notna()].reset_index(drop=True)
        bs = Boot(sub["match_id"])
        nnv = sub["nn"].to_numpy()
        exn = bs.ci(lambda i: np.mean(nnv[i] > 1) - (1 - P.STEP4_NN_Q.value))
        e_rows.append({"states": key, "n": len(dfo), "share_out_hyp": float(outh.mean()),
                       "share_out_real_cv": float(np.nanmean(R["out_real"])), "excess": ex[0], "excess_lo": ex[1],
                       "excess_hi": ex[2], "range_pass": not (ex[1] > 0),
                       "nn_share_beyond_real_q": float(np.mean(nnv > 1)), "nn_excess": exn[0], "nn_lo": exn[1],
                       "nn_hi": exn[2], "nn_pass": not (exn[1] > 0), "nn_median_rel": float(np.median(nnv))})
    tabs["e"] = pd.DataFrame(e_rows)
    tabs["e_nn_real"] = pd.DataFrame(nn_rows)
    po["nn_rel_ii_succ"] = nnd["ii_succ"]
    feats_h.pop("contact")
    po["V_outside_real_range_ii"] = (po["V_ii_succ"] < lo_all) | (po["V_ii_succ"] > hi_all) | \
                                    (po["V_ii_loss"] < lo_all) | (po["V_ii_loss"] > hi_all)
    log("report: (e) done")
    # ---------------------------------------------------------------- per-option distributions and SkillCorner
    dist_rows = []
    for c in ("V_success_ii", "V_loss_ii", "V_success_i", "V_loss_i", "V_contact"):
        x = po[c].to_numpy(float)
        x = x[np.isfinite(x)]
        dist_rows.append({"value": c, "n": len(x), "mean": x.mean(), "sd": x.std(), **{
            f"q{q:g}": np.quantile(x, q) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)}})
    x = V
    dist_rows.append({"value": "V real states (OOF)", "n": len(x), "mean": x.mean(), "sd": x.std(),
                      **{f"q{q:g}": np.quantile(x, q) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)}})
    tabs["dist"] = pd.DataFrame(dist_rows)
    ex_p = po[po["is_receiver"].astype(bool)].merge(passer, on=["match_id", "event_id"], how="left")
    ex_p["sc_rec_net"] = ex_p["pass_reception_epv_for"] - ex_p["pass_reception_epv_against"]
    sc_rows = []
    for var in ("ii", "i"):
        okk = ex_p["sc_rec_net"].notna() & ex_p[f"V_success_{var}"].notna()
        q = ex_p[okk].reset_index(drop=True)
        b = Boot(q["match_id"])
        a_, b_ = q[f"V_success_{var}"].to_numpy(float), q["sc_rec_net"].to_numpy(float)
        s1 = b.ci(lambda i: spearman(a_[i], b_[i]))
        zz = q[f"Zsmooth_{var}_succ"].to_numpy(float)
        s0 = b.ci(lambda i: spearman(zz[i], b_[i]))
        okt = q["pass_epv_total"].notna() & q["V_contact"].notna()
        dv = (q["V_success_" + var] - q["V_contact"]).to_numpy(float)
        pe = q["pass_epv_total"].to_numpy(float)
        sc_rows.append({"variant": var, "n": len(q), "spearman_Vsucc_vs_pass_reception_epv_net": s1[0], "lo": s1[1],
                        "hi": s1[2], "spearman_Zsmooth_dest_vs_same": s0[0], "z_lo": s0[1], "z_hi": s0[2],
                        "spearman_(Vsucc-Vcontact)_vs_pass_epv_total": spearman(dv[okt], pe[okt]),
                        "n_pass_epv_total": int(okt.sum())})
    tabs["sc"] = pd.DataFrame(sc_rows)
    # ---------------------------------------------------------------- outputs
    for k_, t in tabs.items():
        t.to_csv(opath(f"step4_{k_}.csv"), index=False)
    keep = ["match_id", "event_id", "player_id", "is_receiver", "offside", "is_detected", "dist", "p", "traj",
            "dest_x", "dest_y", "dest_T", "dest_is_feet", "rec_slot_found", "n_nan_vel", "V_success_ii", "V_loss_ii",
            "V_success_i", "V_loss_i", "V_contact", "Zsmooth_ii_succ", "Zsmooth_ii_loss", "nn_rel_ii_succ",
            "V_outside_real_range_ii"]
    po[keep].to_parquet(cpath("step4_option_values.parquet"))
    lrn = pd.read_csv(opath("step4_learned.csv"))
    a2l = pd.read_csv(opath("step4_a2_learned.csv"))
    reg = pd.DataFrame([r for r in P.registry() if r["name"].startswith("STEP4_")])
    extra = [{"name": f"STEP4_LEARNED_{c}_fold{int(r['fold'])}", "tag": "LEARNED", "value": repr(r[c]),
              "why": "inner CV (outputs/step4_learned.csv)"} for _, r in lrn.iterrows()
             for c in lrn.columns if c.startswith(("kernel_h", "hp_", "zone_grid", "zone_smooth_h", "n_iter"))
             and not c.endswith("edge")]
    extra += [{"name": "STEP4_LEARNED_A2_WINDOW_S", "tag": "LEARNED", "value": repr(wj["W_best"]),
               "why": "max OOF information gain (outputs/step4_a2_window.csv)"}]
    extra += [{"name": f"STEP4_LEARNED_A2_{c}_fold{int(r['fold'])}", "tag": "LEARNED", "value": repr(r[c]),
               "why": "inner CV (outputs/step4_a2_learned.csv)"} for _, r in a2l.iterrows()
              for c in a2l.columns if c.startswith(("hp_", "zone_grid"))]
    pd.concat([reg, pd.DataFrame(extra)], ignore_index=True).to_csv(opath("step4_constants.csv"), index=False)
    write_md(tabs, wj, lrn, a2l, sp, r2, dgs, ch, po, meta, cov, time.perf_counter() - t_rep)
    log("report: done")


def md_table(df, cols=None, d=4):
    df = df[cols] if cols else df
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{d}g}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


RESULTS_MD = "step4_value_results.md"
RESULTS_MD_SKELETON = (
    "# Step 4 results (generated by pipeline/step4_value.py --stage report / report3 / v3report; not hand-written)\n\n"
    "<!-- RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage report -->\n\n"
    "<!-- V2 SECTION -->\n<!-- V2 RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage report3 -->\n<!-- V2 END -->\n\n"
    "<!-- V3 RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage v3report -->\n<!-- V3 END -->\n")


def results_md(path):
    """text of the generated step 4 results file (RESULTS_MD); the marker skeleton when it does not exist yet."""
    return path.read_text(encoding="utf-8") if path.exists() else RESULTS_MD_SKELETON


def write_md(tabs, wj, lrn, a2l, sp, r2, dgs, ch, po, meta, cov, t_rep):
    full = results_md(OUTPUT_DIR / RESULTS_MD)
    head = full.split("<!-- RESULTS BELOW")[0]
    v2_tail = ("\n" + full[full.index("<!-- V2 SECTION"):]) if "<!-- V2 SECTION" in full else ""
    marker = "<!-- RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage report -->\n"
    a, b, c, d, e = tabs["a"], tabs["b"], tabs["c"], tabs["d"], tabs["e"]
    call = c[(c["slice"] == "all") & (c["variant"] == "ii")]
    L = [f"\n_Results generated {time.strftime('%Y-%m-%d %H:%M')} from file-backed outputs ({'DEBUG subset' if SFX else 'all 20 matches'}). "
         "Every number below is [MEASURED] from `outputs/step4_*.csv`._\n",
         "## 1. Target (variant B)\n",
         "`y = possession_epv_for_start − possession_epv_against_start` on `player_possession` rows. README: *for_start* "
         "is the value for the team in possession at the start of the possession (the receiver's first touch = our real "
         "state), *against* the equivalent for the opponent; the net matches V = P(score) − P(concede) and is "
         "antisymmetric under a team swap, so the loss value −V(rotated) uses the same model. `pass_reception_epv_*` "
         "are on the passer's row (a value of the pass, not of a state we observe) and `*_end` values sit at the last "
         "touch (contaminated by the decision being scored).\n", md_table(tabs["target"]), "",
         "## 2. Features\n",
         "| feature | why |\n|---|---|\n| ball_x, ball_absy | location (|y|: declared left-right symmetry) |\n"
         "| d_goal, goal_angle | shooting geometry, the main driver of P(score) |\n"
         "| n_att_ahead, n_def_goalside | how many attackers are ahead of the ball / defenders between ball and goal |\n"
         "| nn_def_d | immediate pressure on the ball |\n| def_line_x | defensive line height (second-deepest defender = offside line) |\n"
         "| att_cx, def_cx, att_spread, def_spread | team centroids (x) and compactness (RMS distance to centroid) |\n"
         "| carrier_speed | in-possession player's speed (causal velocity) |\n"
         "| dens_def_h, dens_att_h | Gaussian-kernel density of defenders / attackers (carrier excluded) at the ball; h LEARNED |\n",
         "No event labels (phase, start type) are used: they do not exist for hypothetical states. Score state is an "
         f"add-one ablation: ΔMSE(with − without) = {fmt(dgs, 6)} (not in the main V).\n",
         "Learned per fold (`outputs/step4_learned.csv`):\n", md_table(lrn[[x for x in lrn.columns if not x.startswith("innerMSE")]]), "",
         "## 3. Results\n", "### (a) EPV reproduction (real states, OOF)\n", md_table(a),
         f"\nSpearman(V, EPV) = {fmt(sp)}; OOF R² = {r2:.4f}.\n",
         "### (b) A2 ranking\n",
         f"Learned window **{wj['W_best']} s** (max OOF information gain; grid edge: {wj['edge']}); AUC-argmax window "
         f"{wj['W_auc']} s (sensitivity). Grid in `outputs/step4_a2_window.csv`.\n", md_table(b), "",
         "### (c) Key test: hypothetical (contact + T) vs real reception\n", md_table(c, [
             "slice", "variant", "reference", "n", "c1", "c1_lo", "c1_hi", "c1_pass", "c2", "c2_lo", "c2_hi", "c2_pass",
             "c3", "c3_lo", "c3_hi", "c3_pass", "hyp_penalty", "pen_lo", "pen_hi", "spearman_Vhyp_EPVreal",
             "spearman_Vreal_EPVreal"]), "",
         "Variant (ii) minus (i), all passes (negative = constant-velocity advance is closer):\n",
         md_table(tabs["c_ii_vs_i"]), "",
         "Feature-level diagnosis of the construction (chosen option, hypothetical vs real reception; out99_* = share "
         "outside the real states' central 99% range):\n", md_table(tabs["c_features"], d=3), "",
         "### (d) Stability\n", md_table(d),
 "", "### (e) Plausibility in hypothetical states\n", md_table(e), "",
         "Real held-out nearest-neighbour distances per fold:\n", md_table(tabs["e_nn_real"]), "",
         "## 4. Per-option values and SkillCorner agreement\n", md_table(tabs["dist"]), "", md_table(tabs["sc"]), "",
         "## 5. Verdict per criterion\n"]
    va = all(a["pass"])
    L.append(f"- (a) {'PASS' if va else 'FAIL'} (both zone baselines: {list(a['pass'])}).")
    bl = b[(b["window"] == "learned") & (b["score"] == "V (EPV-distilled)")]
    L.append(f"- (b) shot-for {'PASS' if all(bl[bl.outcome == 'for']['pass']) else 'FAIL'}, shot-against "
             f"{'PASS' if all(bl[bl.outcome == 'against']['pass']) else 'FAIL'} (V vs both EPV zone baselines).")
    for col in ("c1", "c2", "c3"):
        L.append(f"- (c) {col}, variant (ii), all passes: {'PASS' if all(call[col + '_pass']) else 'FAIL'} "
                 f"(Zgrid / Zsmooth: {list(call[col + '_pass'])}).")
    L.append(f"- (d) {'PASS' if d['pass'].iloc[0] else 'FAIL'} (pre-registered noise); sensitivity "
             f"{'PASS' if d['pass'].iloc[1] else 'FAIL'}.")
    L.append(f"- (e) range: {list(zip(e['states'], e['range_pass']))}; support: {list(zip(e['states'], e['nn_pass']))}.")
    L.append(f"\n_Report stage runtime {t_rep:.0f} s._\n")
    opath(RESULTS_MD).write_text(head + marker + "\n".join(L) + v2_tail, encoding="utf-8")


# ================================================================================================ v2: learned motion
MT = list(P.STEP4_MOTION_TARGETS.value)
MFEAT = ["v_par", "v_perp", "speed0", "d_dest", "d_path", "role", "rank", "T", "lofted", "dest_x", "dest_y"]
ROLE = {"receiver": 0, "passer": 1, "attacker": 2, "att_gk": 3, "defender": 4, "def_gk": 5}
FOLD_ARG = "all"


def gk_ids(mid):
    return {p["id"] for p in load_match(mid)["players"] if (p.get("player_role") or {}).get("acronym") == "GK"}


def motion_frame(x0, y0, vx0, vy0, dx, dy, bx0, by0, T, lofted, role, rank):
    """Motion features in the player's frame: u = unit vector player -> destination, n = u rotated +90 deg."""
    ex, ey = dx - x0, dy - y0
    dd = np.hypot(ex, ey)
    small = ~(dd > 1e-6)
    ux = np.where(small, 1.0, ex / np.where(small, 1.0, dd))
    uy = np.where(small, 0.0, ey / np.where(small, 1.0, dd))
    sx, sy = dx - bx0, dy - by0
    L2 = sx * sx + sy * sy
    t = np.clip(((x0 - bx0) * sx + (y0 - by0) * sy) / np.where(L2 > 0, L2, 1.0), 0, 1)
    F = pd.DataFrame({"v_par": vx0 * ux + vy0 * uy, "v_perp": -vx0 * uy + vy0 * ux, "speed0": np.hypot(vx0, vy0),
                      "d_dest": dd, "d_path": np.hypot(x0 - bx0 - t * sx, y0 - by0 - t * sy), "role": role,
                      "rank": rank, "T": T, "lofted": lofted, "dest_x": dx, "dest_y": dy}).astype(np.float32)
    return F, ux, uy


def ols_basis(F, tgt):
    T = F["T"].to_numpy(float)
    lgd, lgp = np.log1p(F["d_dest"].to_numpy(float)), np.log1p(F["d_path"].to_numpy(float))
    vp, vq = np.nan_to_num(F["v_par"].to_numpy(float)), np.nan_to_num(F["v_perp"].to_numpy(float))
    lo, rk = F["lofted"].to_numpy(float), F["rank"].to_numpy(float)
    if tgt.startswith("d_"):
        return np.column_stack([T, T * T, vp * T, vq * T, T * lgd, T * lgp, T * lo, T * rk])
    return np.column_stack([np.ones_like(T), vp, vq, T, lgd, lgp, lo, rk])


def ols_fit(F, y, tgt):
    B, role = ols_basis(F, tgt), F["role"].to_numpy(int)
    glob = np.linalg.lstsq(B, y, rcond=None)[0]
    return {r: (np.linalg.lstsq(B[role == r], y[role == r], rcond=None)[0] if (role == r).sum() > 4 * B.shape[1]
                else glob) for r in ROLE.values()}


def ols_pred(c, F, tgt):
    B, role = ols_basis(F, tgt), F["role"].to_numpy(int)
    out = np.zeros(len(F))
    for r, co in c.items():
        m = role == r
        out[m] = B[m] @ co
    return out


def motion_hp_grid():
    g = P.STEP4_MOTION_HGB_GRID.value
    cat = [MFEAT.index("role")]
    return [dict(zip(g, v), categorical_features=cat, max_iter=P.STEP4_MOTION_HGB_MAX_ITER.value)
            for v in itertools.product(*g.values())]


def motion_predict(mods, F):
    out = {}
    for tgt in MT:
        kind, m = mods[tgt]
        out[tgt] = m.predict(F[MFEAT].to_numpy()) if kind == "hgb" else ols_pred(m, F, tgt)
    return out


def stage_motion_data(n):
    """Real motion of every contact player from the contact frame to the end of the real pass."""
    W, K = causal_wk()
    fps = TRACKING_FPS
    ps = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=[
        "match_id", "event_id", "frame", "period", "attack_sign", "player_targeted_id", "ball_x", "ball_y",
        "pass_outcome", "high_pass"])
    pl = pd.read_parquet(CACHE / "step1c_players.parquet", columns=[
        "match_id", "event_id", "player_id", "is_attacker", "is_passer", "x", "y", "vx", "vy", "is_detected"])
    rc = pd.read_parquet(CACHE / "step2c_receptions.parquet", columns=["match_id", "event_id", "rec_frame", "rec_ok"])
    sm = pd.read_parquet(CACHE / "step4_states_meta.parquet", columns=["match_id", "frame", "period", "player_id"])
    diag = pd.read_parquet(CACHE / "step3v7_pass_diag.parquet", columns=["match_id", "event_id", "lofted_obs"])
    t_max = float(pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet", columns=["dest_T"])["dest_T"].max())
    ps = ps.merge(rc, on=["match_id", "event_id"], how="left").merge(diag, on=["match_id", "event_id"], how="left")
    ps["lofted"] = ps["lofted_obs"].astype("boolean").fillna(ps["high_pass"].astype(bool)).astype(float)
    fm, out = folds_map(), []
    for mid in mids_used(n):
        q = ps[ps["match_id"] == mid].reset_index(drop=True)
        s = sm[sm["match_id"] == mid].sort_values("frame")
        f_next, p_next = np.full(len(q), np.nan), np.full(len(q), -1, np.int64)
        for per in q["period"].unique():
            sp_ = s[s["period"] == per]
            fr, pi = sp_["frame"].to_numpy(), sp_["player_id"].to_numpy()
            mm = (q["period"] == per).to_numpy()
            j = np.searchsorted(fr, q.loc[mm, "frame"].to_numpy(), side="right")
            okj = j < len(fr)
            f_next[np.flatnonzero(mm)[okj]] = fr[j[okj]]
            p_next[np.flatnonzero(mm)[okj]] = pi[j[okj]]
        sr = (q["pass_outcome"] == "successful").to_numpy() & q["rec_ok"].astype("boolean").fillna(False).to_numpy(bool) \
            & q["rec_frame"].notna().to_numpy()
        q["f_end"] = np.where(sr, q["rec_frame"].to_numpy(float), f_next)
        q["end_src"] = np.where(sr, "reception", "next_possession")
        q["end_player"] = np.where(sr, q["player_targeted_id"].fillna(-1).to_numpy(np.int64), p_next)
        ta = tracking_arrays(mid)
        v = causal_velocity(ta.xy, ta.period, W, K)
        n_f = len(ta.frame)
        gk = gk_ids(mid)
        col_of = {p: i for i, p in enumerate(ta.player_ids)}
        r = pl[pl["match_id"] == mid].merge(q.drop(columns=["match_id"]), on="event_id", how="inner")
        fe = r["f_end"].to_numpy(float)
        col = r["player_id"].map(col_of).to_numpy(float)
        ok = np.isfinite(fe) & (fe < n_f) & np.isfinite(col)
        r = r[ok].reset_index(drop=True)
        fe, col = fe[ok].astype(int), col[ok].astype(int)
        sg = r["attack_sign"].to_numpy(float)[:, None]
        x1, v1 = ta.xy[fe, col] * sg, v[fe, col] * sg
        r["x1"], r["y1"], r["vx1"], r["vy1"] = x1[:, 0], x1[:, 1], v1[:, 0], v1[:, 1]
        # ball at the end frame (tracking), else the end player's position
        b = ta.ball[fe, :2] * sg
        ec = r["end_player"].map(col_of).to_numpy(float)
        eb = np.full((len(r), 2), np.nan)
        okc = np.isfinite(ec)
        eb[okc] = ta.xy[fe[okc], ec[okc].astype(int)] * sg[okc]
        r["ball_src"] = np.where(np.isfinite(b).all(1), "tracking", "end_player")
        b = np.where(np.isfinite(b).all(1)[:, None], b, eb)
        r["dest_x"], r["dest_y"] = b[:, 0], b[:, 1]
        r["T"] = (fe - r["frame"].to_numpy()) / fps
        rec = (r["player_id"] == r["player_targeted_id"]) & r["is_attacker"]
        isgk = r["player_id"].isin(gk)
        r["role"] = np.select([rec, r["is_passer"], r["is_attacker"] & isgk, r["is_attacker"], isgk],
                              [ROLE["receiver"], ROLE["passer"], ROLE["att_gk"], ROLE["attacker"], ROLE["def_gk"]],
                              ROLE["defender"])
        out.append(r)
        log(f"  motion data {mid}: {len(r)} player rows, {r['event_id'].nunique()} passes")
    M = pd.concat(out, ignore_index=True)
    M = M[np.isfinite(M["x1"]) & np.isfinite(M["dest_x"]) & (M["T"] > 0) & (M["T"] <= t_max)].reset_index(drop=True)
    M["fold"] = M["match_id"].map(fm)
    M["dd"] = np.hypot(M["dest_x"] - M["x"], M["dest_y"] - M["y"])
    M["rank"] = M.groupby(["match_id", "event_id", "is_attacker"])["dd"].rank(method="first") - 1
    F, ux, uy = motion_frame(*(M[c].to_numpy(float) for c in ("x", "y", "vx", "vy", "dest_x", "dest_y", "ball_x",
                                                               "ball_y", "T", "lofted", "role", "rank")))
    T = M["T"].to_numpy(float)
    dX = M["x1"] - (M["x"] + np.nan_to_num(M["vx"]) * T)
    dY = M["y1"] - (M["y"] + np.nan_to_num(M["vy"]) * T)
    M["d_par"], M["d_perp"] = dX * ux + dY * uy, -dX * uy + dY * ux
    M["ve_par"], M["ve_perp"] = M["vx1"] * ux + M["vy1"] * uy, -M["vx1"] * uy + M["vy1"] * ux
    M = pd.concat([M.drop(columns=[c for c in MFEAT if c in M.columns and c not in ("T", "lofted", "role", "rank",
                                                                                    "dest_x", "dest_y")]),
                   F.drop(columns=["T", "lofted", "role", "rank", "dest_x", "dest_y"])], axis=1)
    M["ux"], M["uy"] = ux, uy
    M.to_parquet(cpath("step4_motion_data.parquet"))
    log(f"motion data: {len(M)} rows, {M.groupby(['match_id', 'event_id']).ngroups} passes, T_max {t_max:.2f} s, "
        f"end sources {M.drop_duplicates(['match_id', 'event_id'])['end_src'].value_counts().to_dict()}")


def stage_motion_fit(n):
    M = pd.read_parquet(cpath("step4_motion_data.parquet"))
    seed = P.STEP4_SEED.value
    folds = sorted(M["fold"].unique()) if FOLD_ARG == "all" else [int(x) for x in FOLD_ARG.split(",")]
    for k in folds:
        t0 = time.perf_counter()
        tr, te = (M["fold"] != k).to_numpy(), (M["fold"] == k).to_numpy()
        mods, rows, pred = {}, [], {}
        for tgt in MT:
            y_all = M[tgt].to_numpy(float)
            trk = tr & np.isfinite(y_all)
            Ftr, y, g = M.loc[trk, MFEAT], y_all[trk], M.loc[trk, "fold"].to_numpy()
            X = Ftr.to_numpy()
            grid = motion_hp_grid()
            ib, best_t, sc = pick_motion({i: inner_cv_curves(X, y, g, hp, seed) for i, hp in enumerate(grid)}, grid)
            n_it = best_t[ib]
            ls, ns = [], []
            for kk in np.unique(g):
                a, b_ = g != kk, g == kk
                c = ols_fit(Ftr[a], y[a], tgt)
                ls.append(np.mean((ols_pred(c, Ftr[b_], tgt) - y[b_]) ** 2))
                ns.append(b_.sum())
            s_ols = float(np.average(ls, weights=ns))
            s_cv0 = float(np.average([np.mean(y[g == kk] ** 2) for kk in np.unique(g)], weights=ns))
            if sc[ib].mean <= s_ols:
                m = fit_iterations(X, y, grid[ib], n_it, seed)
                mods[tgt] = ("hgb", m)
            else:
                mods[tgt] = ("ols", ols_fit(Ftr, y, tgt))
            hp = motion_hp_grid()[ib]
            rows.append({"fold": k, "target": tgt, "chosen": mods[tgt][0], "inner_mse_hgb": sc[ib].mean,
                         "inner_mse_ols": s_ols, "inner_mse_constvel": s_cv0 if tgt.startswith("d_") else np.nan,
                         "hgb_max_leaf_nodes": hp["max_leaf_nodes"], "hgb_min_samples_leaf": hp["min_samples_leaf"],
                         "hgb_leaf_at_edge": hp["max_leaf_nodes"] in (P.STEP4_MOTION_HGB_GRID.value["max_leaf_nodes"][0],
                                                                     P.STEP4_MOTION_HGB_GRID.value["max_leaf_nodes"][-1]),
                         "n_iter": getattr(mods[tgt][1], "n_iter_", np.nan), "n_train": int(trk.sum()),
                         "selection_rule": P.SELECTION_RULE.value, **{f"inner_mse_hgb_{i}": s.mean for i, s in sc.items()},
                         **{f"inner_se_hgb_{i}": s.se for i, s in sc.items()},
                         **{f"inner_iter_hgb_{i}": t for i, t in best_t.items()}, "hgb_iterations_chosen": n_it})
            log(f"motion fit fold {k} {tgt}: hgb {sc[ib].mean:.4f} (hp {ib}, {n_it} it) ols {s_ols:.4f} "
                f"-> {mods[tgt][0]}")
        pr = motion_predict(mods, M.loc[te, MFEAT])
        P_ = M.loc[te, ["match_id", "event_id", "player_id"]].copy()
        for tgt in MT:
            P_[f"hat_{tgt}"] = pr[tgt]
        P_.to_parquet(cpath(f"step4_motion_oof_f{k}.parquet"))
        with open(cpath(f"step4_motion_model_f{k}.pkl"), "wb") as fh:
            pickle.dump(mods, fh)
        pd.DataFrame(rows).to_csv(opath(f"step4_motion_choice_f{k}.csv"), index=False)
        log(f"motion fit fold {k}: done in {time.perf_counter() - t0:.0f} s")


def build_states(dest, A, D, rs, hv):
    """(ii)-style success and loss states from moved players: success snaps the option player onto the destination,
    loss snaps the defender nearest the destination and rotates."""
    rows = np.flatnonzero(rs >= 0)
    A_l, D_l = A.copy(), D.copy()
    dd = np.hypot(D_l[..., 0] - dest[:, None, 0], D_l[..., 1] - dest[:, None, 1])
    jd = np.argmin(np.where(np.isnan(dd), np.inf, dd), 1)
    D_l[np.arange(len(D_l)), jd, 0], D_l[np.arange(len(D_l)), jd, 1] = dest[:, 0], dest[:, 1]
    A = A.copy()
    A[rows, rs[rows], 0], A[rows, rs[rows], 1] = dest[rows, 0], dest[rows, 1]
    fs = features(dest, A, D, rs, hv)
    nb, nA, nD, c = rotate(dest, A_l, D_l)
    return fs[BASE], features(nb, nA, nD, c, hv)[BASE]


def stage_hypo3(n):
    pl = pd.read_parquet(CACHE / "step1c_players.parquet")
    ps = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=["match_id", "event_id", "ball_x", "ball_y"])
    op = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet",
                         columns=["match_id", "event_id", "player_id", "is_receiver", "offside", "is_detected", "dist",
                                  "p", "dest_x", "dest_y", "dest_T", "traj", "dest_is_feet", "sc_xpass_completion"])
    dg = pd.read_parquet(CACHE / "step3v7_pass_diag.parquet", columns=[
        "match_id", "event_id", "C_exp_x", "C_exp_y", "C_T_centre_ground", "C_T_centre_lofted"])
    ev, E = event_arrays(pl)
    op = op.merge(ev, on=["match_id", "event_id"], how="inner").merge(dg, on=["match_id", "event_id"], how="left")
    op = op.merge(ps, on=["match_id", "event_id"], how="left").reset_index(drop=True)
    t_oof = np.where(op["traj"] == "ground", op["C_T_centre_ground"], op["C_T_centre_lofted"])
    use = op["is_receiver"].astype(bool).to_numpy() & np.isfinite(op["C_exp_x"]) & np.isfinite(op["C_exp_y"]) & np.isfinite(t_oof)
    op["step3_oof"] = use
    op["dest_x_v2"] = np.where(use, op["C_exp_x"], op["dest_x"])
    op["dest_y_v2"] = np.where(use, op["C_exp_y"], op["dest_y"])
    op["dest_T_v2"] = np.where(use, t_oof, op["dest_T"])
    log(f"hypo3: {len(op)} options; chosen options with OOF step 3 inputs {int(use.sum())} of "
        f"{int(op['is_receiver'].sum())}; median |dest full - OOF| "
        f"{np.median(np.hypot(op.loc[use, 'dest_x'] - op.loc[use, 'C_exp_x'], op.loc[use, 'dest_y'] - op.loc[use, 'C_exp_y'])):.4f} m")
    e = op["e"].to_numpy()
    rs = np.full(len(op), -1, np.int16)
    hit = E["Apid"][e] == op["player_id"].to_numpy()[:, None]
    rs[hit.any(1)] = np.argmax(hit, 1)[hit.any(1)]
    gk = set().union(*(gk_ids(m) for m in op["match_id"].unique()))
    half = {m: load_match(m)["pitch_length"] / 2 for m in op["match_id"].unique()}
    op["fold"] = op["match_id"].map(folds_map())
    feats = {f"{v}_{s}": [] for v in ("i2", "ii2", "iii") for s in ("succ", "loss")}
    idx_all, chosen = [], []
    for k in sorted(op["fold"].unique()):
        with open(cpath(f"step4_motion_model_f{k}.pkl"), "rb") as fh:
            mods = pickle.load(fh)
        r = np.flatnonzero((op["fold"] == k).to_numpy())
        idx_all.append(r)
        er, nr = e[r], len(r)
        dest = op.loc[r, ["dest_x_v2", "dest_y_v2"]].to_numpy(np.float32)
        T = op.loc[r, "dest_T_v2"].to_numpy(float)
        lof = (op.loc[r, "traj"] == "lofted").to_numpy(float)
        b0 = op.loc[r, ["ball_x", "ball_y"]].to_numpy(float)
        hv = op.loc[r, "match_id"].map(half).to_numpy(float)
        moved = {}
        for side in ("A", "D"):
            X0 = E[side][er].astype(float)
            pid = E[side + "pid"][er]
            isgk = np.isin(pid, list(gk))
            if side == "A":
                slot = np.arange(NMAX)[None, :]
                role = np.where(slot == rs[r][:, None], ROLE["receiver"],
                                np.where(slot == E["passer_slot"][er][:, None], ROLE["passer"],
                                         np.where(isgk, ROLE["att_gk"], ROLE["attacker"])))
            else:
                role = np.where(isgk, ROLE["def_gk"], ROLE["defender"])
            dd = np.hypot(X0[..., 0] - dest[:, None, 0], X0[..., 1] - dest[:, None, 1])
            rank = np.argsort(np.argsort(np.where(np.isnan(dd), np.inf, dd), 1), 1).astype(float)
            val = ~np.isnan(X0[..., 0])
            ii_, jj_ = np.nonzero(val)
            bc = lambda a: np.broadcast_to(a[:, None], val.shape)[ii_, jj_]  # noqa: E731
            F, ux, uy = motion_frame(X0[ii_, jj_, 0], X0[ii_, jj_, 1], X0[ii_, jj_, 2], X0[ii_, jj_, 3],
                                     bc(dest[:, 0].astype(float)), bc(dest[:, 1].astype(float)), bc(b0[:, 0]),
                                     bc(b0[:, 1]), bc(T), bc(lof), role[ii_, jj_].astype(float), rank[ii_, jj_])
            pr = motion_predict(mods, F)
            Tf = bc(T)
            X2 = X0.copy()
            X2[..., :2] = X0[..., :2] + np.nan_to_num(X0[..., 2:]) * T[:, None, None]
            X3 = X2.copy()
            X3[ii_, jj_, 0] += pr["d_par"] * ux - pr["d_perp"] * uy
            X3[ii_, jj_, 1] += pr["d_par"] * uy + pr["d_perp"] * ux
            X3[ii_, jj_, 2] = pr["ve_par"] * ux - pr["ve_perp"] * uy
            X3[ii_, jj_, 3] = pr["ve_par"] * uy + pr["ve_perp"] * ux
            moved[side] = (X0.astype(np.float32), X2.astype(np.float32), X3.astype(np.float32))
            # unsnapped predictions of the chosen option (criterion m)
            ch_rows = op.loc[r, "is_receiver"].astype(bool).to_numpy()
            sel = ch_rows[ii_]
            chosen.append(pd.DataFrame({
                "match_id": op.loc[r, "match_id"].to_numpy()[ii_[sel]], "event_id": op.loc[r, "event_id"].to_numpy()[ii_[sel]],
                "player_id": pid[ii_[sel], jj_[sel]], "role_hyp": role[ii_[sel], jj_[sel]], "T_hyp": Tf[sel],
                "step3_oof": op.loc[r, "step3_oof"].to_numpy()[ii_[sel]],
                "x_ii": X2[ii_[sel], jj_[sel], 0], "y_ii": X2[ii_[sel], jj_[sel], 1],
                "vx_ii": np.nan_to_num(X0[ii_[sel], jj_[sel], 2]), "vy_ii": np.nan_to_num(X0[ii_[sel], jj_[sel], 3]),
                "x_iii": X3[ii_[sel], jj_[sel], 0], "y_iii": X3[ii_[sel], jj_[sel], 1],
                "vx_iii": X3[ii_[sel], jj_[sel], 2], "vy_iii": X3[ii_[sel], jj_[sel], 3]}))
        for vi, var in enumerate(("i2", "ii2", "iii")):
            fs, fl = build_states(dest, moved["A"][vi], moved["D"][vi], rs[r], hv)
            fs.index, fl.index = r, r
            feats[f"{var}_succ"].append(fs)
            feats[f"{var}_loss"].append(fl)
        log(f"hypo3 fold {k}: {nr} options built")
    keys = op[["match_id", "event_id", "player_id"]]
    for key, lst in feats.items():
        F = pd.concat(lst).sort_index()
        pd.concat([keys, F.reset_index(drop=True)], axis=1).to_parquet(cpath(f"step4_hyp_{key}.parquet"))
    op.drop(columns=["e"]).to_parquet(cpath("step4_hyp3_options.parquet"))
    pd.concat(chosen, ignore_index=True).to_parquet(cpath("step4_motion_chosen.parquet"))
    log("hypo3: done")


V2_KEYS = ("contact", "i2_succ", "i2_loss", "ii2_succ", "ii2_loss", "iii_succ", "iii_loss")


def stage_fit3(n):
    meta, F, _ = real_features()
    fm = folds_map()
    meta["fold"] = meta["match_id"].map(fm)
    meta["y"] = meta["possession_epv_for_start"] - meta["possession_epv_against_start"]
    trn = meta["state_ok"].to_numpy(bool) & meta["y"].notna().to_numpy()
    hyp = {k: pd.read_parquet(cpath(f"step4_hyp_{k}.parquet")) for k in V2_KEYS}
    for h in hyp.values():
        h["fold"] = h["match_id"].map(fm)
    seed, cols = P.STEP4_SEED.value, list(BASE)
    oof = pd.DataFrame(index=meta.index, columns=["V", "Zgrid", "Zsmooth"], dtype=float)
    hp_ = {k: pd.DataFrame(index=h.index, columns=["V", "Zgrid", "Zsmooth"], dtype=float) for k, h in hyp.items()}
    y_all, learned, models = meta["y"].to_numpy(float), [], {}
    mse = lambda a, b: float(np.mean((a - b) ** 2))  # noqa: E731
    for k in sorted(meta.loc[trn, "fold"].unique()):
        tr = trn & (meta["fold"] != k).to_numpy()
        te = meta["state_ok"].to_numpy(bool) & (meta["fold"] == k).to_numpy()
        g, y = meta.loc[tr, "fold"].to_numpy(), y_all[tr]
        X = F.loc[tr, cols].to_numpy()
        g2 = P.STEP4_V2_HGB_GRID.value
        grid2 = [dict(zip(g2, v)) for v in itertools.product(*g2.values())]
        hps = {i: inner_cv("reg", X, y, g, hp, seed) for i, hp in enumerate(grid2)}
        hp_best = grid2[pick_hgb(hps, grid2)]
        m = check_stopped(hgb("reg", seed, **hp_best).fit(X, y))
        oof.loc[te, "V"] = m.predict(F.loc[te, cols].to_numpy())
        bx, bay = F.loc[tr, "ball_x"].to_numpy(float), F.loc[tr, "ball_absy"].to_numpy(float)
        zg, cg, eg = zone_select(bx, bay, y, g, "grid", mse)
        zs, csm, es = zone_select(bx, bay, y, g, "smooth", mse)
        for nm, z in (("Zgrid", zg), ("Zsmooth", zs)):
            oof.loc[te, nm] = zone_predict(z, F.loc[te, "ball_x"].to_numpy(float), F.loc[te, "ball_absy"].to_numpy(float))
        for key, h in hyp.items():
            r = (h["fold"] == k).to_numpy()
            if r.any():
                hp_[key].loc[r, "V"] = m.predict(h.loc[r, cols].to_numpy())
                for nm, z in (("Zgrid", zg), ("Zsmooth", zs)):
                    hp_[key].loc[r, nm] = zone_predict(z, h.loc[r, "ball_x"].to_numpy(float), h.loc[r, "ball_absy"].to_numpy(float))
        models[k] = dict(model=m, cols=cols, zgrid=zg, zsmooth=zs, mu=F.loc[tr, cols].mean().to_numpy(),
                         sd=F.loc[tr, cols].std().to_numpy())
        learned.append({"fold": k, **{f"hp_{a}": b for a, b in hp_best.items()}, "n_iter": m.n_iter_,
                        "hp_at_edge": any(hp_best[a] in (v[0], v[-1]) for a, v in g2.items()),
                        "zone_grid": str(cg), "zone_grid_edge": eg, "zone_smooth_h": csm, "zone_smooth_edge": es,
                        "selection_rule": P.SELECTION_RULE.value, **{f"inner_mse_hp{i}": s.mean for i, s in hps.items()},
                        **{f"inner_se_hp{i}": s.se for i, s in hps.items()}})
        log(f"fit3 fold {k}: hp={hp_best} iters={m.n_iter_} zone={cg} smooth={csm}")
    pd.DataFrame(learned).to_csv(opath("step4_v2_learned.csv"), index=False)
    pd.concat([meta, oof], axis=1).to_parquet(cpath("step4_fit3_real.parquet"))
    for key, h in hyp.items():
        pd.concat([h[["match_id", "event_id"] + (["player_id"] if "player_id" in h else [])], hp_[key]],
                  axis=1).to_parquet(cpath(f"step4_fit3_{key}.parquet"))
    with open(cpath("step4_models3.pkl"), "wb") as fh:
        pickle.dump(models, fh)
    log("fit3: done")


def boot_rows(df, val, label, extra=None):
    b = Boot(df["match_id"])
    x = np.asarray(val, float)
    t = b.ci(lambda i: np.nanmean(x[i]))
    return {"slice": label, "n": int(np.isfinite(x).sum()), "est": t[0], "lo": t[1], "hi": t[2],
            "ci_excl0_neg": t[2] < 0, **(extra or {})}


def stage_report3(n):
    t_rep = time.perf_counter()
    meta = pd.read_parquet(cpath("step4_fit3_real.parquet"))
    with open(cpath("step4_models3.pkl"), "rb") as fh:
        models = pickle.load(fh)
    S = dict(np.load(cpath("step4_states.npz")))
    ev = meta["state_ok"].to_numpy(bool) & meta["y"].notna().to_numpy() & meta["V"].notna().to_numpy()
    R = meta[ev].reset_index(drop=True)
    bR = Boot(R["match_id"])
    tabs = {}
    y, V = R["y"].to_numpy(float), R["V"].to_numpy(float)
    a_rows = []
    for zn in ("Zgrid", "Zsmooth"):
        Z = R[zn].to_numpy(float)
        d = bR.ci(lambda i: np.mean((V[i] - y[i]) ** 2) - np.mean((Z[i] - y[i]) ** 2))
        a_rows.append({"reference": zn, "MSE_V": np.mean((V - y) ** 2), "MSE_Z": np.mean((Z - y) ** 2),
                       "dMSE": d[0], "dMSE_lo": d[1], "dMSE_hi": d[2], "pass": d[2] < 0})
    v1r = pd.read_parquet(cpath("step4_fit_real.parquet"), columns=["V"])["V"].to_numpy(float)[ev]
    dv1 = bR.ci(lambda i: np.mean((V[i] - y[i]) ** 2) - np.mean((v1r[i] - y[i]) ** 2))
    a_rows.append({"reference": "v1 V (with kernel)", "MSE_V": np.mean((V - y) ** 2), "MSE_Z": np.mean((v1r - y) ** 2),
                   "dMSE": dv1[0], "dMSE_lo": dv1[1], "dMSE_hi": dv1[2], "pass": np.nan})
    tabs["a"] = pd.DataFrame(a_rows)
    sp = bR.ci(lambda i: spearman(V[i], y[i]))
    # ---------------------------------------------------------------- receptions and options
    ps = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=["match_id", "event_id", "player_targeted_id",
                                                                    "pass_outcome", "high_pass"])
    recs = pd.read_parquet(CACHE / "step2c_receptions.parquet").merge(ps, on=["match_id", "event_id"], how="left")
    meta["rec_row"] = np.arange(len(meta))
    st = meta[["match_id", "frame", "player_id", "y", "V", "Zgrid", "Zsmooth", "rec_row"]].rename(
        columns={"player_id": "player_targeted_id", "frame": "rec_frame", "y": "EPV_real", "V": "V_real",
                 "Zgrid": "Zgrid_real", "Zsmooth": "Zsmooth_real"})
    rj = recs.merge(st, on=["match_id", "rec_frame", "player_targeted_id"], how="inner")
    passer = meta[["match_id", "event_id", "pass_reception_epv_for", "pass_reception_epv_against"]]
    po = pd.read_parquet(cpath("step4_hyp3_options.parquet"))
    for key in V2_KEYS[1:]:
        h = pd.read_parquet(cpath(f"step4_fit3_{key}.parquet"))
        for c in ("V", "Zgrid", "Zsmooth"):
            po[f"{c}_{key}"] = h[c].to_numpy()
    hc = pd.read_parquet(cpath("step4_fit3_contact.parquet")).rename(
        columns={"V": "V_contact", "Zgrid": "Zgrid_contact", "Zsmooth": "Zsmooth_contact"})
    po["opt_row"] = np.arange(len(po))
    po = po.merge(hc, on=["match_id", "event_id"], how="left")
    VARS = ("i2", "ii2", "iii")
    for v_ in VARS:
        po[f"V_success_{v_}"], po[f"V_loss_{v_}"] = po[f"V_{v_}_succ"], -po[f"V_{v_}_loss"]
    ch = po[po["is_receiver"].astype(bool)].merge(
        rj[["match_id", "event_id", "rec_ok", "pass_outcome", "EPV_real", "V_real", "Zgrid_real", "Zsmooth_real",
            "rec_row"]], on=["match_id", "event_id"], how="inner")
    diag = pd.read_parquet(CACHE / "step3v7_pass_diag.parquet", columns=["match_id", "event_id", "lofted_obs"])
    ch = ch.merge(diag, on=["match_id", "event_id"], how="left")
    ch = ch[(ch["pass_outcome"] == "successful") & ch["rec_ok"].astype(bool) & ch["V_real"].notna()
            & ch["EPV_real"].notna() & ch["V_iii_succ"].notna()].reset_index(drop=True)
    bands, labels = P.STEP2_DIST_BANDS.value, P.STEP2_DIST_BAND_LABELS.value
    ch["band"] = pd.cut(ch["dist"], bands, labels=labels, right=False).astype(str)
    sd_z, sd_v = {zn: float(np.std(R[zn])) for zn in ("Zgrid", "Zsmooth")}, float(np.std(V))
    slices = [("all", np.ones(len(ch), bool))] + [(f"band {bl}", (ch["band"] == bl).to_numpy()) for bl in labels]
    slices += [("30+ m", (ch["dist"] >= 30).to_numpy()),
               ("ground (obs)", (ch["lofted_obs"] == False).fillna(False).to_numpy(bool)),  # noqa: E712
               ("lofted (obs)", (ch["lofted_obs"] == True).fillna(False).to_numpy(bool)),  # noqa: E712
               ("receiver detected", ch["is_detected"].astype(bool).to_numpy()),
               ("receiver extrapolated", ~ch["is_detected"].astype(bool).to_numpy()),
               ("step 3 OOF inputs", ch["step3_oof"].astype(bool).to_numpy())]
    c_rows, imp_rows = [], []
    for label, msk in slices:
        sub = ch[msk].reset_index(drop=True)
        if sub["match_id"].nunique() <= 2 or len(sub) <= 30:
            continue
        b = Boot(sub["match_id"])
        vr, er = sub["V_real"].to_numpy(float), sub["EPV_real"].to_numpy(float)
        for var in VARS:
            vh = sub[f"V_{var}_succ"].to_numpy(float)
            for zn in ("Zgrid", "Zsmooth"):
                zh, zr = sub[f"{zn}_{var}_succ"].to_numpy(float), sub[f"{zn}_real"].to_numpy(float)
                c1 = b.ci(lambda i: np.mean(np.abs(vh[i] - vr[i]) - np.abs(zh[i] - zr[i])))
                c2 = b.ci(lambda i: np.mean(np.abs(vh[i] - er[i]) - np.abs(zh[i] - er[i])))
                c3 = b.ci(lambda i: np.mean(np.abs(vh[i] - vr[i]) / sd_v - np.abs(zh[i] - zr[i]) / sd_z[zn]))
                pen = b.ci(lambda i: np.mean(np.abs(vh[i] - er[i]) - np.abs(vr[i] - er[i])))
                c_rows.append({"slice": label, "variant": var, "reference": zn, "n": len(sub),
                               "c1": c1[0], "c1_lo": c1[1], "c1_hi": c1[2], "c1_pass": c1[2] < 0,
                               "c2": c2[0], "c2_lo": c2[1], "c2_hi": c2[2], "c2_pass": c2[2] < 0,
                               "c3": c3[0], "c3_lo": c3[1], "c3_hi": c3[2], "c3_pass": c3[2] < 0,
                               "hyp_penalty": pen[0], "pen_lo": pen[1], "pen_hi": pen[2],
                               "spearman_Vhyp_EPVreal": spearman(vh, er)})
        for a_, b_ in (("iii", "ii2"), ("iii", "i2"), ("ii2", "i2")):
            va_, vb_ = sub[f"V_{a_}_succ"].to_numpy(float), sub[f"V_{b_}_succ"].to_numpy(float)
            t_ = b.ci(lambda i: np.mean(np.abs(va_[i] - er[i]) - np.abs(vb_[i] - er[i])))
            imp_rows.append({"slice": label, "comparison": f"{a_} - {b_}", "n": len(sub), "d_abs_err_EPV": t_[0],
                             "lo": t_[1], "hi": t_[2], "improves": t_[2] < 0})
    tabs["c"], tabs["c_improve"] = pd.DataFrame(c_rows), pd.DataFrame(imp_rows)
    log("report3: (c) done")
    # ---------------------------------------------------------------- (m) motion accuracy
    M = pd.read_parquet(cpath("step4_motion_data.parquet"), columns=[
        "match_id", "event_id", "player_id", "fold", "is_attacker", "role", "end_src", "x1", "y1", "vx1", "vy1",
        "d_par", "d_perp", "ve_par", "ve_perp", "v_par", "v_perp"])
    for c_ in ("x1", "y1", "vx1", "vy1", "d_par", "d_perp", "ve_par", "ve_perp", "v_par", "v_perp"):
        M[c_] = M[c_].astype(np.float32)
    import gc
    gc.collect()
    m_rows = []
    # m1: real T and real end-of-pass ball, OOF
    O = pd.concat([pd.read_parquet(cpath(f"step4_motion_oof_f{k}.parquet")) for k in sorted(M["fold"].unique())])
    M1 = M.merge(O, on=["match_id", "event_id", "player_id"], how="inner")
    e_ii = np.hypot(M1["d_par"], M1["d_perp"]).to_numpy()
    e_iii = np.hypot(M1["d_par"] - M1["hat_d_par"], M1["d_perp"] - M1["hat_d_perp"]).to_numpy()
    v0p = np.nan_to_num(M1["v_par"].to_numpy()), np.nan_to_num(M1["v_perp"].to_numpy())
    ev_ii = np.hypot(M1["ve_par"] - v0p[0], M1["ve_perp"] - v0p[1]).to_numpy()
    ev_iii = np.hypot(M1["ve_par"] - M1["hat_ve_par"], M1["ve_perp"] - M1["hat_ve_perp"]).to_numpy()
    grp1 = {"all players": np.ones(len(M1), bool), "defenders": ~M1["is_attacker"].to_numpy(bool),
            "attackers (not receiver)": (M1["is_attacker"] & (M1["role"] != ROLE["receiver"])).to_numpy(bool),
            "receiver": (M1["role"] == ROLE["receiver"]).to_numpy(bool),
            "goalkeepers": M1["role"].isin([ROLE["att_gk"], ROLE["def_gk"]]).to_numpy(bool)}
    for gname, gm in grp1.items():
        for qty, a_, b_ in (("position error (m)", e_iii, e_ii), ("velocity error (m/s)", ev_iii, ev_ii)):
            sub = M1[gm].reset_index(drop=True)
            dlt = (a_ - b_)[gm]
            ok_ = np.isfinite(dlt)
            r_ = boot_rows(sub[ok_].reset_index(drop=True), dlt[ok_], gname, {
                "set": "m1: real T and end ball, all executed passes", "quantity": qty,
                "mean_iii": float(np.nanmean(a_[gm])), "mean_ii": float(np.nanmean(b_[gm])),
                "spearman_speed_iii_vs_real": np.nan})
            m_rows.append(r_)
    # m2: operative construction (step 3 destination and T), successful passes with a found reception
    C = pd.read_parquet(cpath("step4_motion_chosen.parquet"))
    M2 = C.merge(M[M["end_src"] == "reception"][["match_id", "event_id", "player_id", "is_attacker", "x1", "y1",
                                                  "vx1", "vy1"]], on=["match_id", "event_id", "player_id"], how="inner")
    p_ii = np.hypot(M2["x_ii"] - M2["x1"], M2["y_ii"] - M2["y1"]).to_numpy()
    p_iii = np.hypot(M2["x_iii"] - M2["x1"], M2["y_iii"] - M2["y1"]).to_numpy()
    w_ii = np.hypot(M2["vx_ii"] - M2["vx1"], M2["vy_ii"] - M2["vy1"]).to_numpy()
    w_iii = np.hypot(M2["vx_iii"] - M2["vx1"], M2["vy_iii"] - M2["vy1"]).to_numpy()
    sr = np.hypot(M2["vx1"], M2["vy1"]).to_numpy()
    grp2 = {"all players": np.ones(len(M2), bool), "defenders": ~M2["is_attacker"].to_numpy(bool),
            "attackers (not receiver)": (M2["is_attacker"] & (M2["role_hyp"] != ROLE["receiver"])).to_numpy(bool),
            "receiver": (M2["role_hyp"] == ROLE["receiver"]).to_numpy(bool),
            "goalkeepers": M2["role_hyp"].isin([ROLE["att_gk"], ROLE["def_gk"]]).to_numpy(bool)}
    for gname, gm in grp2.items():
        for qty, a_, b_ in (("position error (m)", p_iii, p_ii), ("velocity error (m/s)", w_iii, w_ii)):
            dlt = (a_ - b_)[gm]
            ok_ = np.isfinite(dlt)
            sub = M2[gm].reset_index(drop=True)[ok_].reset_index(drop=True)
            m_rows.append(boot_rows(sub, dlt[ok_], gname, {
                "set": "m2: operative (step 3 dest and T), successful passes with reception", "quantity": qty,
                "mean_iii": float(np.nanmean(a_[gm])), "mean_ii": float(np.nanmean(b_[gm])),
                "spearman_speed_iii_vs_real": spearman(np.hypot(M2["vx_iii"], M2["vy_iii"]).to_numpy()[gm], sr[gm])
                if qty.startswith("vel") else np.nan,
                "spearman_speed_ii_vs_real": spearman(np.hypot(M2["vx_ii"], M2["vy_ii"]).to_numpy()[gm], sr[gm])
                if qty.startswith("vel") else np.nan}))
    del M1, O, C
    gc.collect()
    tabs["m"] = pd.DataFrame(m_rows)
    tabs["m"].to_csv(opath("step4_motion_errors.csv"), index=False)
    ch_ = pd.concat([pd.read_csv(opath(f"step4_motion_choice_f{k}.csv")) for k in sorted(M["fold"].unique())])
    ch_.to_csv(opath("step4_motion_choice.csv"), index=False)
    tabs["m_choice"] = ch_[["fold", "target", "chosen", "inner_mse_hgb", "inner_mse_ols", "inner_mse_constvel",
                            "hgb_max_leaf_nodes", "hgb_leaf_at_edge", "n_iter", "n_train"]]
    # nearest-defender distance and carrier speed reproduction (chosen option vs real reception)
    Fr = features(S["ball"], S["A"], S["D"], S["carr"], meta["half_len"].to_numpy(float))
    Frr = Fr.iloc[ch["rec_row"].to_numpy()]
    f_rows = []
    for var in VARS:
        Fh = pd.read_parquet(cpath(f"step4_hyp_{var}_succ.parquet")).iloc[ch["opt_row"].to_numpy()] \
            if "opt_row" in ch else None
        if Fh is None:
            break
        for c_ in ("nn_def_d", "carrier_speed", "def_line_x", "n_def_goalside"):
            hh, rr = Fh[c_].to_numpy(float), Frr[c_].to_numpy(float)
            f_rows.append({"variant": var, "feature": c_, "median_diff": np.nanmedian(hh - rr),
                           "mae": np.nanmean(np.abs(hh - rr)), "spearman": spearman(hh, rr)})
    tabs["features"] = pd.DataFrame(f_rows)
    log("report3: (m) done")
    # ---------------------------------------------------------------- (d)
    rng = np.random.default_rng(P.STEP4_SEED.value)
    sg = pd.read_csv(OUTPUT_DIR / P.STEP4_SIGMA_SOURCE.value).iloc[0]
    sp_, sv_ = float(sg["pos_noise_sd_per_coord_m"]), float(sg["vel_noise_sd_per_coord_ms"])
    sdd, okd = noise_ratio(meta, S, models, lambda tsd, det: (np.full(tsd.shape, sp_), np.full(tsd.shape, sv_)), rng)
    dd_ = pd.DataFrame({"match_id": meta["match_id"], "sd": sdd, "V": meta["V"]})[okd].reset_index(drop=True)
    sdv, vv = dd_["sd"].to_numpy(), dd_["V"].to_numpy()
    rr_ = Boot(dd_["match_id"]).ci(lambda i: np.mean(sdv[i]) / np.std(vv[i]))
    tabs["d"] = pd.DataFrame([{"noise": "step3 one-step noise", "ratio": rr_[0], "lo": rr_[1], "hi": rr_[2],
                               "pass": rr_[2] < 1}])
    log("report3: (d) done")
    # ---------------------------------------------------------------- (e) support and range, paired
    from sklearn.neighbors import NearestNeighbors
    lo_all, hi_all = float(np.min(V)), float(np.max(V))
    real_ok = meta["state_ok"].to_numpy(bool) & meta["y"].notna().to_numpy()
    fh = {key: pd.read_parquet(cpath(f"step4_hyp_{key}.parquet")) for key in V2_KEYS[1:]}
    fh["contact"] = pd.read_parquet(cpath("step4_hyp_contact.parquet"))
    nnd = {key: np.full(len(f), np.nan) for key, f in fh.items()}
    nn_rows = []
    for k, mdl in models.items():
        cols, mu, sd = mdl["cols"], mdl["mu"], np.where(mdl["sd"] > 0, mdl["sd"], 1)
        tr = real_ok & (meta["fold"] != k).to_numpy()
        te = real_ok & (meta["fold"] == k).to_numpy()
        nnm = NearestNeighbors(n_neighbors=1).fit(np.nan_to_num((Fr.loc[tr, cols].to_numpy() - mu) / sd))
        dte = nnm.kneighbors(np.nan_to_num((Fr.loc[te, cols].to_numpy() - mu) / sd))[0][:, 0]
        q = np.quantile(dte, P.STEP4_NN_Q.value)
        nn_rows.append({"fold": k, "n": len(dte), "median": np.median(dte), "q": q})
        for key, f in fh.items():
            r = np.flatnonzero((f["match_id"].map(folds_map()) == k).to_numpy())
            nnd[key][r] = nnm.kneighbors(np.nan_to_num((f.loc[r, cols].to_numpy() - mu) / sd))[0][:, 0] / q
        log(f"report3: (e) fold {k} nn done")
    e_rows = []
    for key in fh:
        mid_ = fh[key]["match_id"].to_numpy()
        vals = hc["V_contact"].to_numpy(float) if key == "contact" else po[f"V_{key}"].to_numpy(float)
        dfo = pd.DataFrame({"match_id": mid_, "beyond": (nnd[key] > 1).astype(float),
                            "out": ((vals < lo_all) | (vals > hi_all)).astype(float)})
        b = Boot(dfo["match_id"])
        bb, oo = dfo["beyond"].to_numpy(), dfo["out"].to_numpy()
        t_ = b.ci(lambda i: np.mean(bb[i]) - (1 - P.STEP4_NN_Q.value))
        e_rows.append({"states": key, "n": len(dfo), "nn_share_beyond_real_q": float(bb.mean()), "nn_excess": t_[0],
                       "nn_lo": t_[1], "nn_hi": t_[2], "nn_pass": not (t_[1] > 0),
                       "share_out_range": float(oo.mean()), "nn_median_rel": float(np.nanmedian(nnd[key]))})
    tabs["e"] = pd.DataFrame(e_rows)
    pe_rows = []
    for kind in ("succ", "loss"):
        for a_, b_ in (("iii", "ii2"), ("ii2", "i2"), ("iii", "i2")):
            dfo = pd.DataFrame({"match_id": po["match_id"], "d": (nnd[f"{a_}_{kind}"] > 1).astype(float)
                                - (nnd[f"{b_}_{kind}"] > 1).astype(float)})
            dd2 = dfo["d"].to_numpy()
            t_ = Boot(dfo["match_id"]).ci(lambda i: np.mean(dd2[i]))
            pe_rows.append({"states": kind, "comparison": f"{a_} - {b_}", "d_share_beyond": t_[0], "lo": t_[1],
                            "hi": t_[2], "falls": t_[2] < 0})
    tabs["e_paired"] = pd.DataFrame(pe_rows)
    log("report3: (e) done")
    # ---------------------------------------------------------------- SkillCorner agreement, distributions
    ex_p = po[po["is_receiver"].astype(bool)].merge(passer, on=["match_id", "event_id"], how="left")
    ex_p["sc_rec_net"] = ex_p["pass_reception_epv_for"] - ex_p["pass_reception_epv_against"]
    sc_rows = []
    for var in VARS:
        q = ex_p[ex_p["sc_rec_net"].notna() & ex_p[f"V_success_{var}"].notna()].reset_index(drop=True)
        b = Boot(q["match_id"])
        a_, b_, zz = (q[f"V_success_{var}"].to_numpy(float), q["sc_rec_net"].to_numpy(float),
                      q[f"Zsmooth_{var}_succ"].to_numpy(float))
        s1, s0 = b.ci(lambda i: spearman(a_[i], b_[i])), b.ci(lambda i: spearman(zz[i], b_[i]))
        sd_ = b.ci(lambda i: spearman(a_[i], b_[i]) - spearman(zz[i], b_[i]))
        sc_rows.append({"variant": var, "n": len(q), "spearman_Vsucc_vs_sc_reception_net": s1[0], "lo": s1[1],
                        "hi": s1[2], "spearman_Zsmooth_dest": s0[0], "z_lo": s0[1], "z_hi": s0[2],
                        "V_minus_Z": sd_[0], "d_lo": sd_[1], "d_hi": sd_[2]})
    tabs["sc"] = pd.DataFrame(sc_rows)
    dist_rows = []
    for c in [f"V_{s}_{v}" for v in VARS for s in ("success", "loss")] + ["V_contact"]:
        x = po[c].to_numpy(float)
        x = x[np.isfinite(x)]
        dist_rows.append({"value": c, "n": len(x), "mean": x.mean(), "sd": x.std(),
                          **{f"q{q_:g}": np.quantile(x, q_) for q_ in (0.01, 0.5, 0.99)}})
    tabs["dist"] = pd.DataFrame(dist_rows)
    # ---------------------------------------------------------------- outputs
    for k_, t in tabs.items():
        if k_ not in ("m",):
            t.to_csv(opath(f"step4_v2_{k_}.csv"), index=False)
    pov = pd.read_parquet(cpath("step4_option_values.parquet"))
    pov = pov[[c for c in pov.columns if not c.endswith(("_iii", "_ii2", "_i2", "_v2")) and c not in (
        "nn_rel_iii_succ", "nn_rel_iii_loss", "step3_oof")]]
    po["nn_rel_iii_succ"], po["nn_rel_iii_loss"] = nnd["iii_succ"], nnd["iii_loss"]
    po = po.rename(columns={"V_contact": "V_contact_v2", "Zsmooth_iii_succ": "Zsmooth_succ_v2",
                            "Zsmooth_iii_loss": "Zsmooth_loss_v2"})
    add = ["match_id", "event_id", "player_id", "dest_x_v2", "dest_y_v2", "dest_T_v2", "step3_oof",
           "V_contact_v2", "Zsmooth_succ_v2", "Zsmooth_loss_v2", "nn_rel_iii_succ", "nn_rel_iii_loss"] + \
        [f"V_{s}_{v}" for v in VARS for s in ("success", "loss")]
    pov = pov.merge(po[add], on=["match_id", "event_id", "player_id"], how="left", validate="one_to_one")
    pov.to_parquet(cpath("step4_option_values.parquet"))
    const = pd.read_csv(opath("step4_constants.csv"))
    reg = pd.DataFrame([r for r in P.registry() if r["name"].startswith("STEP4_")])
    const = const[~const["name"].isin(reg["name"]) & ~const["name"].str.startswith(("STEP4_V2_LEARNED", "STEP4_MOTION_LEARNED"))]
    lrn = pd.read_csv(opath("step4_v2_learned.csv"))
    extra = [{"name": f"STEP4_V2_LEARNED_{c}_fold{int(r['fold'])}", "tag": "LEARNED", "value": repr(r[c]),
              "why": "inner CV, V without kernel (outputs/step4_v2_learned.csv)"} for _, r in lrn.iterrows()
             for c in lrn.columns if c.startswith(("hp_", "zone_grid", "zone_smooth_h", "n_iter")) and not c.endswith("edge")]
    extra += [{"name": f"STEP4_MOTION_LEARNED_{r['target']}_fold{int(r['fold'])}", "tag": "LEARNED",
               "value": repr(r["chosen"] if r["chosen"] == "ols" else f"hgb(max_leaf_nodes={r['hgb_max_leaf_nodes']}, n_iter={r['n_iter']})"),
               "why": "inner CV (outputs/step4_motion_choice.csv)"} for _, r in ch_.iterrows()]
    pd.concat([reg, const, pd.DataFrame(extra)], ignore_index=True).drop_duplicates("name").to_csv(
        opath("step4_constants.csv"), index=False)
    write_md3(tabs, sp, time.perf_counter() - t_rep)
    log("report3: done")


def write_md3(tabs, sp, t_rep):
    path = opath(RESULTS_MD)
    txt = results_md(path)
    mk0 = "<!-- V2 RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage report3 -->"
    mk1 = "<!-- V2 END -->"
    pre, rest = txt.split(mk0)
    post = rest.split(mk1, 1)[1]
    c, ci, e, ep, m = tabs["c"], tabs["c_improve"], tabs["e"], tabs["e_paired"], tabs["m"]
    mm = ["slice", "set", "quantity", "n", "mean_ii", "mean_iii", "est", "lo", "hi", "ci_excl0_neg"]
    L = [f"\n_v2 results generated {time.strftime('%Y-%m-%d %H:%M')} (all 20 matches). Every number below is "
         "[MEASURED] from `outputs/step4_v2_*.csv` / `outputs/step4_motion_*.csv`._\n",
         "### v2.1 Motion model (out of fold: per outer fold, trained on the training matches only)\n",
         "Model-class choice per target and fold (inner-CV MSE; `inner_mse_constvel` = MSE of Δ = 0, i.e. (ii)):\n",
         md_table(tabs["m_choice"]), "",
         "Errors vs constant velocity (est = mean(err_iii − err_ii), match-bootstrap 95% CI):\n",
         md_table(m[[x for x in mm if x in m.columns]]), "",
         "Receiver speed reproduction (m2, Spearman of predicted vs real speed at reception): "
         + "; ".join(f"{r['slice']}: iii {r['spearman_speed_iii_vs_real']:.3f} vs ii {r['spearman_speed_ii_vs_real']:.3f}"
                     for _, r in m[(m["quantity"].str.startswith("vel")) & m["set"].str.startswith("m2")
                                   & (m["slice"] == "receiver")].iterrows()) + "\n",
         "Feature reproduction at the chosen option vs the real reception state:\n", md_table(tabs["features"]), "",
         "### v2.2 V without the density kernel\n", md_table(tabs["a"]),
         f"\nSpearman(V, EPV) = {fmt(sp)}. (d) noise ratio:\n", md_table(tabs["d"]), "",
         "### v2.3 Key test (c), variants i2 / ii2 / iii (all with the step 3 OOF chosen-option inputs)\n",
         md_table(c[["slice", "variant", "reference", "n", "c1", "c1_pass", "c2", "c2_lo", "c2_hi", "c2_pass", "c3",
                     "c3_pass", "hyp_penalty", "pen_lo", "pen_hi", "spearman_Vhyp_EPVreal"]]), "",
         "Paired improvement in |V_hyp − EPV_real| (negative = first variant closer):\n", md_table(ci), "",
         "### v2.4 (e) Support and range\n", md_table(e), "", "Paired change in the off-support share:\n",
         md_table(ep), "",
         "### v2.5 Agreement of V_success with SkillCorner reception EPV (executed passes)\n", md_table(tabs["sc"]), "",
         md_table(tabs["dist"]), "", "### v2.6 Verdict per pre-registered criterion\n"]
    m2 = m[m["set"].str.startswith("m2")]
    pos = m2[(m2["quantity"].str.startswith("pos")) & m2["slice"].isin(
        ["all players", "defenders", "attackers (not receiver)", "receiver"])]
    vel = m2[(m2["quantity"].str.startswith("vel")) & (m2["slice"] == "receiver")]
    v_m = bool(pos["ci_excl0_neg"].all() and vel["ci_excl0_neg"].all())
    L.append(f"- (m) {'PASS' if v_m else 'FAIL'}: position {list(zip(pos['slice'], pos['ci_excl0_neg']))}; "
             f"receiver velocity {list(vel['ci_excl0_neg'])}.")
    ia = ci[(ci["slice"] == "all") & (ci["comparison"] == "iii - ii2")]
    c2a = c[(c["slice"] == "all") & (c["variant"] == "iii")]
    v_c = bool(ia["improves"].all() and c2a["c2_pass"].all())
    L.append(f"- (c2) {'PASS' if v_c else 'FAIL'}: iii − ii2 {fmt(tuple(ia[['d_abs_err_EPV', 'lo', 'hi']].iloc[0]), 6)}; "
             f"c2(iii) vs zones pass {list(c2a['c2_pass'])}.")
    ee = ep[ep["comparison"] == "iii - ii2"]
    v_e = bool(ee["falls"].all())
    L.append(f"- (e) {'PASS' if v_e else 'FAIL'}: " + "; ".join(
        f"{r['states']} {r['d_share_beyond']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]" for _, r in ee.iterrows()) + ".")
    hs = []
    for sl in ("30+ m", "lofted (obs)"):
        p_ = c[(c["slice"] == sl) & (c["variant"] == "iii")]["c2_pass"].all()
        i_ = ci[(ci["slice"] == sl) & (ci["comparison"] == "iii - ii2")]["improves"].all()
        hs.append((sl, bool(p_), bool(i_)))
    v_h = all(p_ or i_ for _, p_, i_ in hs)
    L.append(f"- Hard slices {'PASS' if v_h else 'FAIL'}: (slice, c2 pass, improves vs ii2) {hs}.")
    L.append(f"- **Variant (iii) {'ACCEPTED' if (v_m and v_c and v_e and v_h) else 'NOT ACCEPTED'}** under the "
             "pre-registered rule.")
    L.append(f"\n_Report3 stage runtime {t_rep:.0f} s._\n")
    path.write_text(pre + mk0 + "\n" + "\n".join(L) + "\n" + mk1 + post, encoding="utf-8")


# ================================================================================================ main
# ================================================================================================ v3
# A: loss valued where the opponent gains control (C7 defender-control density along the path + at the destination);
# A.2: failure-to-execute loss near the passer (LEARNED from immediate failures); B: pressure-aware V (features3).
# Criteria: outputs/step4_value.md v3.0 (written before any v3 number). Constants: STEP4_V3_* (params.py).
V3F_RGRID = list(P.STEP4_V3_PRESS_R_GRID.value)
NBM, NBC = P.STEP4_V3_FLIGHT_BINS.value, P.STEP4_V3_FLIGHT_BINS_CHECK.value
assert NBC % NBM == 0
ACC = {"on": False}
KEYS3 = ["match_id", "event_id", "player_id"]
KEY = ["match_id", "event_id"]
V3_KINDS = ("succ_iii", "loss_iii", "loss_ii", "feas_iii", "feas_ii", "loss6_iii")
EXTRA3 = ["nn2_def_d", "nn_def_close", "front_space", "carrier_vx", "carrier_vgoal"]


def v3_cols(r):
    return list(BASE) + EXTRA3 + [f"press_n_{r:g}", f"n_def_cone_{r:g}"]


def features3(ball, A, D, carr, half):
    """BASE + receiver-relative configuration features. ONE function for real and hypothetical states."""
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    F = features(ball, A, D, carr, half)[BASE].copy()
    half = np.asarray(half, float)
    bx, by = ball[:, 0].astype(float), ball[:, 1].astype(float)
    dfx, dfy = D[..., 0].astype(float), D[..., 1].astype(float)
    dvx, dvy = np.nan_to_num(D[..., 2].astype(float)), np.nan_to_num(D[..., 3].astype(float))
    n = len(bx)
    carr = np.asarray(carr)
    has = carr >= 0
    hi = np.flatnonzero(has)
    cvx, cvy = np.zeros(n), np.zeros(n)
    cvx[hi] = np.nan_to_num(A[hi, carr[has], 2].astype(float))
    cvy[hi] = np.nan_to_num(A[hi, carr[has], 3].astype(float))
    rx, ry = dfx - bx[:, None], dfy - by[:, None]
    ddi = np.hypot(rx, ry)
    ddi = np.where(np.isnan(ddi), np.inf, ddi)
    srt = np.sort(ddi, 1)
    ii = np.arange(n)
    j = np.argmin(ddi, 1)
    d1 = ddi[ii, j]
    close = -(rx[ii, j] * (dvx[ii, j] - cvx) + ry[ii, j] * (dvy[ii, j] - cvy)) / np.maximum(d1, 1e-6)
    gx = half - bx
    gn = np.maximum(np.hypot(gx, by), 1e-6)
    ugx, ugy = gx / gn, -by / gn
    front = np.min(np.where(dfx > bx[:, None], ddi, np.inf), 1)
    along = rx * ugx[:, None] + ry * ugy[:, None]
    lat = np.abs(-rx * ugy[:, None] + ry * ugx[:, None])
    F["nn2_def_d"] = np.where(np.isfinite(srt[:, 1]), srt[:, 1], np.nan)
    F["nn_def_close"] = np.where(np.isfinite(d1), close, np.nan)
    F["front_space"] = np.where(np.isfinite(front), front, gn)
    F["carrier_vx"] = np.where(has, cvx, np.nan)
    F["carrier_vgoal"] = np.where(has, cvx * ugx + cvy * ugy, np.nan)
    for r in V3F_RGRID:
        F[f"press_n_{r:g}"] = np.sum(ddi <= r, 1).astype(float)
        F[f"n_def_cone_{r:g}"] = np.sum((along > 0) & (lat <= r) & np.isfinite(ddi), 1).astype(float)
    return F.astype(np.float32)


# ------------------------------------------------------------------------------------------- physics (A)
def _p8():
    import step3v8_pretest as p8  # noqa: E402  (v7 plumbing; patches v4.simulate4 with simulate8, rho = 1 == C7)
    return p8


def simulate_ll(par, R, ballp, play, mu=None, chunk=None, tail_sigmas=None, dt=None, want_team=True):
    """v4.simulate4 arithmetic (rho_path = 1, as simulate8; the same v4.Walk) + accumulators of the DEFENDER-control
    density by t/T bin (NBC flight bins + 1 bin after T): mass, mass*x, mass*y, mass*t of the ball position b(t) where
    it happens (the analytic tail at the row's last ball position and horizon)."""
    v4 = _p8().v4
    chunk = P.V2_CHUNK.value if chunk is None else chunk
    tail_sigmas = P.V2_TAIL_SIGMAS.value if tail_sigmas is None else tail_sigmas
    dt = v4.DT if dt is None else dt
    f32, EPS = np.float32, v4.EPS
    n, NB = len(R["opt"]), NBC + 1
    dtf = f32(dt)
    out = (np.zeros(n), np.zeros(n))
    for nm in ("m", "mx", "my", "mt"):
        ACC[nm] = np.zeros((n, NB))
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        wk = v4.Walk(par, R, ballp, play, sl, dt, tail_sigmas)
        m = wk.m
        mus = mu[sl].astype(f32)
        pr, pt = np.zeros(m, f32), np.zeros(m, f32)
        am, ax_, ay_, at_ = (np.zeros(m * NB) for _ in range(4))
        Tm = wk.ball.Tm
        for w in wk.steps():
            ix, t = w.ix, w.t
            mm = np.exp(-mus[ix] * (w.A_ix + w.ar * (dtf / 2)))
            pr[ix] += w.S_ix * mm * w.hr * dtf * w.e
            if want_team:
                pt[ix] += w.S_ix * mm * (w.hz * w.att_ix).sum(1) * dtf * w.e
            inc = (w.S_ix * mm * (w.hz * ~w.att_ix).sum(1) * dtf * w.e).astype(float)
            b = np.where(t < w.T_ix, np.minimum((t / Tm[ix] * NBC).astype(int), NBC - 1), NBC)
            fl = ix * NB + b
            am += np.bincount(fl, inc, minlength=m * NB)
            ax_ += np.bincount(fl, inc * w.cx, minlength=m * NB)
            ay_ += np.bincount(fl, inc * w.cy, minlength=m * NB)
            at_ += np.bincount(fl, inc * float(t), minlength=m * NB)
        mm = wk.S * np.exp(-mus * wk.A)
        den2 = np.maximum(wk.H_end + mus * wk.ar_end, f32(EPS))
        out[0][sl] = pr + mm * wk.hr_end / den2
        if want_team:
            out[1][sl] = pt + mm * wk.att_end / den2
        tail = (mm * wk.def_end / den2).astype(float)
        am, ax_, ay_, at_ = (x.reshape(m, NB) for x in (am, ax_, ay_, at_))
        am[:, NBC] += tail
        ax_[:, NBC] += tail * wk.cx_end
        ay_[:, NBC] += tail * wk.cy_end
        at_[:, NBC] += tail * wk.t_hor
        for nm, x in (("m", am), ("mx", ax_), ("my", ay_), ("mt", at_)):
            ACC[nm][sl] = x
    return out


def _install_sim():
    p8 = _p8()
    sim8 = p8.simulate8

    def sim(par, R, ballp, play, mu=None, **kw):
        if ACC["on"] and mu is not None:
            return simulate_ll(par, R, ballp, play, mu=mu, **kw)
        return sim8(par, R, ballp, play, mu=mu, **kw)
    p8.v4.simulate4 = sim
    return p8


def acc_options(ft):
    """option-level density summaries (AggQ / pi mix, linear): M_b, X_b, Y_b, T_b for b = 0..NBC."""
    out = {}
    for b in range(NBC + 1):
        Mb = ft.agg.p(ACC["m"][:, b])
        out[f"M{b}"] = Mb
        for nm, c in (("mx", "X"), ("my", "Y"), ("mt", "T")):
            out[f"{c}{b}"] = np.where(Mb > 0, ft.agg.p(ACC[nm][:, b]) / np.where(Mb > 0, Mb, 1), np.nan)
    return out


def stage_v3phys(n):
    p8 = _install_sim()
    v4, v3m, v6 = p8.v4, p8.v3, p8.v6
    fits = p8.load_slim8()
    o, ex, ctx, folds = p8.setup()
    fsel = folds if FOLD_ARG == "all" else [int(x) for x in FOLD_ARG.split(",")]
    for f in fsel:
        t0 = time.perf_counter()
        r = fits[("C", "cv5", f)]
        par0, th = dict(r["par"]), np.asarray(r["theta"], float)
        mids = np.sort(ex.loc[ex["fold"] == f, "match_id"].unique())
        if n:
            mids = mids[:1]
        rows = []
        for mid in mids:
            osub = o[o["match_id"] == mid].reset_index(drop=True).copy()
            osub["succ"] = osub["succ"].fillna(0)
            pio = v3m.traj_prior_apply(r["pim"], osub)
            ft = v6.Fitter6(osub, v4.dest_of_fit(r, ctx)(osub), ctx["PA"], ctx["ballp"], ctx["play"], r["spec"],
                            ctx["scal"], pio, tag="v3ll")
            ft.PA_ = ctx["PA"]
            ACC["on"] = True
            ch = ft.chunks(par0)
            ACC["on"] = False
            tab = osub[KEYS3 + ["is_receiver"]].copy()
            tab["fold"] = f
            tab["p_c7"] = p8.layer_p(ft, ch, th)
            for c, v in acc_options(ft).items():
                tab[c] = v
            rows.append(tab)
            log(f"v3phys fold {f} match {mid}: {len(osub)} options")
            del ft, ch
            gc.collect()
        pd.concat(rows, ignore_index=True).to_parquet((CACHE / f"step4_v3_lossloc_f{f}.parquet"), index=False)
        log(f"v3phys fold {f}: done in {time.perf_counter() - t0:.0f} s")


# ------------------------------------------------------------------------------------------- A.2 feasibility
def failed_passes():
    M = pd.read_parquet((CACHE / "step4_motion_data.parquet"), columns=[
        "match_id", "event_id", "pass_outcome", "end_src", "end_player", "T", "dest_x", "dest_y", "ball_x", "ball_y",
        "ball_src"]).drop_duplicates(["match_id", "event_id"])
    nx = pd.read_parquet(CACHE / "step3v4_next_possession.parquet",
                         columns=["match_id", "event_id", "n1_same_team", "n1_start", "n1_frame", "n1_player"])
    ch = pd.read_parquet((CACHE / "step4_hyp3_options.parquet"), columns=KEYS3 + ["is_receiver", "dest_x_v2", "dest_y_v2"])
    ch = ch[ch["is_receiver"].astype(bool)].drop(columns=["is_receiver"])
    F = M[(M["pass_outcome"] == "unsuccessful") & (M["end_src"] == "next_possession")]
    F = F.merge(nx, on=["match_id", "event_id"], how="inner").merge(ch, on=["match_id", "event_id"], how="inner")
    F = F[F["n1_same_team"].astype("boolean").fillna(True).to_numpy() == False].reset_index(drop=True)  # noqa: E712
    F = F.rename(columns={"dest_x": "loss_x_real", "dest_y": "loss_y_real", "T": "t_loss_real"})
    ux, uy = F["dest_x_v2"] - F["ball_x"], F["dest_y_v2"] - F["ball_y"]
    un = np.maximum(np.hypot(ux, uy), 1e-6)
    ex_, ey_ = F["loss_x_real"] - F["ball_x"], F["loss_y_real"] - F["ball_y"]
    F["along"], F["perp"] = (ex_ * ux + ey_ * uy) / un, (-ex_ * uy + ey_ * ux) / un
    return F


def stage_v3feas(n):
    from sklearn.mixture import GaussianMixture
    F = failed_passes()
    x = np.log(F["t_loss_real"].to_numpy(float))[:, None]
    seed = P.STEP4_SEED.value
    fits, rows = {}, []
    for K in P.STEP4_V3_IMM_GMM_K.value:
        g = GaussianMixture(K, n_init=5, random_state=seed).fit(x)
        fits[K] = g
        rows.append({"K": K, "bic": g.bic(x), "means_s": str(np.round(np.exp(np.sort(g.means_[:, 0])), 3))})
    Kb = min(fits, key=lambda k_: fits[k_].bic(x))
    res = {"K_bic": int(Kb), "n_failed": len(F), "learnable": bool(Kb > 1)}
    if Kb > 1:
        g = fits[Kb]
        c0 = int(np.argmin(g.means_[:, 0]))
        tg = np.exp(np.linspace(x.min(), x.max(), 4000))
        post = g.predict_proba(np.log(tg)[:, None])[:, c0]
        below = np.flatnonzero(post < P.STEP4_V3_IMM_POST.value)
        res["t_star"] = float(tg[below[0] - 1] if len(below) and below[0] > 0 else tg[-1])
    else:
        res["t_star"] = float("nan")
    imm = F["t_loss_real"] <= res["t_star"] if Kb > 1 else np.zeros(len(F), bool)
    I = F[imm]
    res.update(n_imm=int(imm.sum()), share_imm=float(np.mean(imm)))
    if Kb > 1 and len(I):
        res.update(t_imm=float(I["t_loss_real"].median()), along=float(I["along"].median()), perp=float(I["perp"].median()))
        for c in ("t_loss_real", "along", "perp"):
            for q in (0.1, 0.5, 0.9, 0.98):
                res[f"{c}_q{q:g}"] = float(I[c].quantile(q))
            res[f"{c}_max"] = float(I[c].max())
        res["absperp_q0.9"] = float(I["perp"].abs().quantile(0.9))
        res["dist_q0.5"] = float(np.hypot(I["along"], I["perp"]).median())
        res["dist_q0.98"] = float(np.hypot(I["along"], I["perp"]).quantile(0.98))
    else:  # fallback (REGLA): ball at contact
        res.update(t_imm=0.1, along=0.0, perp=0.0)
    with open((CACHE / "step4_v3_feas.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    pd.DataFrame(rows).to_csv((OUTPUT_DIR / "step4_v3_feas_bic.csv"), index=False)
    pd.DataFrame([res]).T.reset_index().rename(columns={"index": "quantity", 0: "value"}).to_csv(
        (OUTPUT_DIR / "step4_v3_feas_learn.csv"), index=False)
    log(f"v3feas: {res}")


# ------------------------------------------------------------------------------------------- states
def move_players(E, er, rs_r, dest, T, lof, b0, gk, mods):
    """(ii) constant velocity and (iii) learned motion of all players for time T towards `dest` (as hypo3)."""
    out = {}
    for side in ("A", "D"):
        X0 = E[side][er].astype(float)
        pid = E[side + "pid"][er]
        isgk = np.isin(pid, list(gk))
        if side == "A":
            slot = np.arange(NMAX)[None, :]
            role = np.where(slot == rs_r[:, None], ROLE["receiver"],
                            np.where(slot == E["passer_slot"][er][:, None], ROLE["passer"],
                                     np.where(isgk, ROLE["att_gk"], ROLE["attacker"])))
        else:
            role = np.where(isgk, ROLE["def_gk"], ROLE["defender"])
        dd = np.hypot(X0[..., 0] - dest[:, None, 0], X0[..., 1] - dest[:, None, 1])
        rank = np.argsort(np.argsort(np.where(np.isnan(dd), np.inf, dd), 1), 1).astype(float)
        val = ~np.isnan(X0[..., 0])
        ii_, jj_ = np.nonzero(val)
        bc = lambda a: np.broadcast_to(a[:, None], val.shape)[ii_, jj_]  # noqa: E731
        F, ux, uy = motion_frame(X0[ii_, jj_, 0], X0[ii_, jj_, 1], X0[ii_, jj_, 2], X0[ii_, jj_, 3],
                                 bc(dest[:, 0].astype(float)), bc(dest[:, 1].astype(float)), bc(b0[:, 0]),
                                 bc(b0[:, 1]), bc(T), bc(lof), role[ii_, jj_].astype(float), rank[ii_, jj_])
        pr = motion_predict(mods, F)
        X2 = X0.copy()
        X2[..., :2] = X0[..., :2] + np.nan_to_num(X0[..., 2:]) * T[:, None, None]
        X3 = X2.copy()
        X3[ii_, jj_, 0] += pr["d_par"] * ux - pr["d_perp"] * uy
        X3[ii_, jj_, 1] += pr["d_par"] * uy + pr["d_perp"] * ux
        X3[ii_, jj_, 2] = pr["ve_par"] * ux - pr["ve_perp"] * uy
        X3[ii_, jj_, 3] = pr["ve_par"] * uy + pr["ve_perp"] * ux
        out[side] = (X2.astype(np.float32), X3.astype(np.float32))
    return out


def loss_feats(Lp, A, D, Dpid, hv):
    """defender nearest the loss point takes the ball (snapped); rotate; features3 of the opponent's state."""
    D_l = D.copy()
    dd = np.hypot(D_l[..., 0] - Lp[:, None, 0], D_l[..., 1] - Lp[:, None, 1])
    jd = np.argmin(np.where(np.isnan(dd), np.inf, dd), 1)
    ar_ = np.arange(len(D_l))
    D_l[ar_, jd, 0], D_l[ar_, jd, 1] = Lp[:, 0], Lp[:, 1]
    nb, nA, nD, c = rotate(Lp.astype(np.float32), A, D_l)
    return features3(nb, nA, nD, c, hv), Dpid[ar_, jd]


def comps_of(L, nb):
    """merge the NBC flight bins into nb equal bins (+ destination bin): list of (M, X, Y, T)."""
    g = NBC // nb
    out = []
    for c in range(nb):
        idx = range(c * g, (c + 1) * g)
        M = sum(np.nan_to_num(L[f"M{i}"].to_numpy(float)) for i in idx)
        cs = [np.where(M > 0, sum(np.nan_to_num(L[f"M{i}"].to_numpy(float) * L[f"{v}{i}"].to_numpy(float)) for i in idx)
                       / np.where(M > 0, M, 1), np.nan) for v in ("X", "Y", "T")]
        out.append((M, *cs))
    out.append(tuple(np.nan_to_num(L[f"{v}{NBC}"].to_numpy(float)) if v == "M" else L[f"{v}{NBC}"].to_numpy(float)
                     for v in ("M", "X", "Y", "T")))
    return out


def v3_state_inputs(op, pl):
    """Contact-frame player arrays (event_arrays), the event row e of every option of op, the option player's attacker
    slot rs (-1 if absent), the goalkeeper ids and the half pitch length per match."""
    ev, E = event_arrays(pl)
    e = op[["match_id", "event_id"]].merge(ev, on=["match_id", "event_id"], how="left")["e"].to_numpy()
    assert np.isfinite(e.astype(float)).all()
    e = e.astype(int)
    rs = np.full(len(op), -1, np.int16)
    hit = E["Apid"][e] == op["player_id"].to_numpy()[:, None]
    rs[hit.any(1)] = np.argmax(hit, 1)[hit.any(1)]
    gk = set().union(*(gk_ids(m) for m in op["match_id"].unique()))
    half = {m: load_match(m)["pitch_length"] / 2 for m in op["match_id"].unique()}
    return E, e, rs, gk, half


def v3_fold_rows(op, r, E, e, rs, half):
    """Per-option inputs of the state builders for the rows r of op (step4_hyp3_options with opt_row)."""
    er = e[r]
    return dict(er=er, rr=rs[r], dest=op.loc[r, ["dest_x_v2", "dest_y_v2"]].to_numpy(float),
                T=op.loc[r, "dest_T_v2"].to_numpy(float), lof=(op.loc[r, "traj"] == "lofted").to_numpy(float),
                b0=op.loc[r, ["ball_x", "ball_y"]].to_numpy(float), hv=op.loc[r, "match_id"].map(half).to_numpy(float),
                Dpid=E["Dpid"][er])


def v3_succ_states(op, r, E, e, rs, gk, half, mods, k):
    """succ_iii: features3 of the success state (learned motion of fold k's model, option player at the destination)."""
    x = v3_fold_rows(op, r, E, e, rs, half)
    rr, dest = x["rr"], x["dest"]
    mv = move_players(E, x["er"], rr, dest, x["T"], x["lof"], x["b0"], gk, mods)
    A3 = mv["A"][1].copy()
    ok = np.flatnonzero(rr >= 0)
    A3[ok, rr[ok], 0], A3[ok, rr[ok], 1] = dest[ok, 0], dest[ok, 1]
    Fs = features3(dest.astype(np.float32), A3, mv["D"][1], rr, x["hv"])
    Fs.insert(0, "opt_row", op.loc[r, "opt_row"].to_numpy())
    Fs["fold"] = k
    return Fs


def v3_feas_states(op, r, E, e, rs, gk, half, mods, k, fz):
    """feas_ii / feas_iii: failure to execute = ball + the learned offset (fz = step4_v3_feas.json) in the intended-pass
    frame at the learned time; the defender nearest that point takes the ball."""
    x = v3_fold_rows(op, r, E, e, rs, half)
    dest, b0 = x["dest"], x["b0"]
    u = dest - b0
    un = np.maximum(np.hypot(u[:, 0], u[:, 1]), 1e-6)
    ux, uy = u[:, 0] / un, u[:, 1] / un
    Lp = np.column_stack([b0[:, 0] + fz["along"] * ux - fz["perp"] * uy, b0[:, 1] + fz["along"] * uy + fz["perp"] * ux])
    Tf = np.full(len(r), fz["t_imm"])
    mv = move_players(E, x["er"], x["rr"], Lp, Tf, x["lof"], b0, gk, mods)
    out = {}
    for vi, var in enumerate(("ii", "iii")):
        Fl, cp = loss_feats(Lp, mv["A"][vi], mv["D"][vi], x["Dpid"], x["hv"])
        Fl.insert(0, "opt_row", op.loc[r, "opt_row"].to_numpy())
        Fl["comp"], Fl["M"], Fl["Lx"], Fl["Ly"], Fl["Lt"], Fl["ctrl_pid"], Fl["fold"] = -1, 1.0, Lp[:, 0], Lp[:, 1], Tf, cp, k
        out[f"feas_{var}"] = Fl
    return out


def stage_v3states(n):
    pl = pd.read_parquet(CACHE / "step1c_players.parquet")
    op = pd.read_parquet((CACHE / "step4_hyp3_options.parquet"))
    op["opt_row"] = np.arange(len(op))
    ll = pd.concat([pd.read_parquet(p_) for p_ in sorted(CACHE.glob("step4_v3_lossloc_f*.parquet"))], ignore_index=True)
    L = op[KEYS3 + ["opt_row"]].merge(ll.drop(columns=["is_receiver", "fold"]), on=KEYS3, how="left",
                                      validate="one_to_one").sort_values("opt_row").reset_index(drop=True)
    log(f"v3states: loss density found for {L['M0'].notna().mean():.4f} of {len(op)} options")
    with open((CACHE / "step4_v3_feas.json")) as fh:
        fz = json.load(fh)
    E, e, rs, gk, half = v3_state_inputs(op, pl)
    out = {k_: [] for k_ in V3_KINDS}
    fsel = sorted(op["fold"].unique()) if FOLD_ARG == "all" else [int(x) for x in FOLD_ARG.split(",")]
    for k in fsel:
        out = {k_: [] for k_ in V3_KINDS}
        t0 = time.perf_counter()
        with open((CACHE / f"step4_motion_model_f{k}.pkl"), "rb") as fh:
            mods = pickle.load(fh)
        r = np.flatnonzero((op["fold"] == k).to_numpy())
        if n:
            r = r[np.isin(op.loc[r, "match_id"].to_numpy(), op.loc[r, "match_id"].unique()[:1])]
        x = v3_fold_rows(op, r, E, e, rs, half)
        er, rr, lof, b0, hv, Dpid = (x[c] for c in ("er", "rr", "lof", "b0", "hv", "Dpid"))
        out["succ_iii"].append(v3_succ_states(op, r, E, e, rs, gk, half, mods, k))
        Lk = L.iloc[r].reset_index(drop=True)
        for kind, nb, sel in (("loss", NBM, np.ones(len(r), bool)),
                              ("loss6", NBC, op.loc[r, "is_receiver"].astype(bool).to_numpy())):
            for c, (M, X, Y, Tc) in enumerate(comps_of(Lk, nb)):
                v = np.flatnonzero(sel & (M > 0) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Tc))
                if not len(v):
                    continue
                Lp = np.column_stack([X[v], Y[v]])
                mv = move_players(E, er[v], rr[v], Lp, np.maximum(Tc[v], 0.0), lof[v], b0[v], gk, mods)
                for vi, var in enumerate(("ii", "iii")):
                    if kind == "loss6" and var == "ii":
                        continue
                    Fl, cp = loss_feats(Lp, mv["A"][vi], mv["D"][vi], Dpid[v], hv[v])
                    Fl.insert(0, "opt_row", op.loc[r, "opt_row"].to_numpy()[v])
                    Fl["comp"], Fl["M"], Fl["Lx"], Fl["Ly"], Fl["Lt"], Fl["ctrl_pid"], Fl["fold"] = \
                        c, M[v], X[v], Y[v], Tc[v], cp, k
                    out[f"{kind}_{var}"].append(Fl)
        for kind, F_ in v3_feas_states(op, r, E, e, rs, gk, half, mods, k, fz).items():
            out[kind].append(F_)
        for kind, lst in out.items():
            pd.concat(lst, ignore_index=True).to_parquet((CACHE / f"step4_v3_states_{kind}_f{k}.parquet"), index=False)
        log(f"v3states fold {k}: {len(r)} options in {time.perf_counter() - t0:.0f} s")
        del out
        gc.collect()
    log("v3states: done")


# ------------------------------------------------------------------------------------------- fit (B)
def real_features3():
    meta = pd.read_parquet((CACHE / "step4_fit3_real.parquet"))
    S = dict(np.load((CACHE / "step4_states.npz")))
    assert len(S["ball"]) == len(meta)
    F3 = features3(S["ball"], S["A"], S["D"], S["carr"], meta["half_len"].to_numpy(float))
    return meta, F3, S


def stage_v3fit(n):
    meta, F3, _ = real_features3()
    trn = meta["state_ok"].to_numpy(bool) & meta["y"].notna().to_numpy()
    y_all = meta["y"].to_numpy(float)
    with open((CACHE / "step4_models3.pkl"), "rb") as fh:
        m2 = pickle.load(fh)
    hyp = {}
    seed = P.STEP4_SEED.value
    g3 = P.STEP4_V3_HGB_GRID.value
    grid3 = [dict(zip(g3, v)) for v in itertools.product(*g3.values())]
    oof = np.full(len(meta), np.nan)
    learned, models = [], {}
    for k in sorted(meta.loc[trn, "fold"].unique()):
        t0 = time.perf_counter()
        tr = trn & (meta["fold"] != k).to_numpy()
        te = meta["state_ok"].to_numpy(bool) & (meta["fold"] == k).to_numpy()
        g, y = meta.loc[tr, "fold"].to_numpy(), y_all[tr]
        sr = {rr: inner_cv("reg", F3.loc[tr, v3_cols(rr)].to_numpy(), y, g, P.STEP4_HGB_DEFAULT.value, seed)
              for rr in V3F_RGRID}
        rb = select(sr, simplicity("press_r"))
        cols = v3_cols(rb)
        X = F3.loc[tr, cols].to_numpy()
        sh = {i: inner_cv("reg", X, y, g, hp, seed) for i, hp in enumerate(grid3)}
        ib = pick_hgb(sh, grid3)
        hb = grid3[ib]
        m = check_stopped(hgb("reg", seed, **hb).fit(X, y))
        oof[te] = m.predict(F3.loc[te, cols].to_numpy())
        for h in hyp.values():
            rk = (h["fold"] == k).to_numpy()
            if rk.any():
                h.loc[rk, "V3"] = m.predict(h.loc[rk, cols].to_numpy())
                h.loc[rk, "V2"] = m2[k]["model"].predict(h.loc[rk, list(BASE)].to_numpy())
        models[k] = dict(model=m, cols=cols, r=rb)
        learned.append({"fold": k, "press_r": rb, "press_r_at_edge": rb in (V3F_RGRID[0], V3F_RGRID[-1]),
                        **{f"hp_{a}": b for a, b in hb.items()}, "n_iter": m.n_iter_,
                        "hp_at_edge": any(hb[a] in (v[0], v[-1]) for a, v in g3.items()),
                        "inner_mse_best": min(s.mean for s in sh.values()), "inner_mse_chosen": sh[ib].mean,
                        "selection_rule": P.SELECTION_RULE.value, **{f"inner_mse_r{rr:g}": s.mean for rr, s in sr.items()},
                        **{f"inner_se_r{rr:g}": s.se for rr, s in sr.items()},
                        **{f"inner_mse_hp{i}": s.mean for i, s in sh.items()}, **{f"inner_se_hp{i}": s.se for i, s in sh.items()}})
        log(f"v3fit fold {k}: r={rb} hp={hb} iters={m.n_iter_} ({time.perf_counter() - t0:.0f} s)")
    pd.DataFrame(learned).to_csv((OUTPUT_DIR / "step4_v3_learned.csv"), index=False)
    R = meta[["match_id", "event_id", "frame", "player_id", "fold", "state_ok", "y", "V", "Zgrid", "Zsmooth", "half_len"]].copy()
    R["V3"] = oof
    pd.concat([R, F3], axis=1).to_parquet((CACHE / "step4_v3_real.parquet"))
    for k_, h in hyp.items():
        h.to_parquet((CACHE / f"step4_v3_pred_{k_}.parquet"), index=False)
    with open((CACHE / "step4_models_v3.pkl"), "wb") as fh:
        pickle.dump(models, fh)
    log("v3fit: done")


def stage_v3pred(n):
    with open((CACHE / "step4_models3.pkl"), "rb") as fh:
        m2 = pickle.load(fh)
    with open((CACHE / "step4_models_v3.pkl"), "rb") as fh:
        m3 = pickle.load(fh)
    for k_ in V3_KINDS:
        h = pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob(f"step4_v3_states_{k_}_f*.parquet"))],
                      ignore_index=True)
        h["V2"], h["V3"] = np.nan, np.nan
        for k, md in m3.items():
            rk = (h["fold"] == k).to_numpy()
            if rk.any():
                h.loc[rk, "V3"] = md["model"].predict(h.loc[rk, md["cols"]].to_numpy())
                h.loc[rk, "V2"] = m2[k]["model"].predict(h.loc[rk, list(BASE)].to_numpy())
        h.to_parquet((CACHE / f"step4_v3_pred_{k_}.parquet"), index=False)
        log(f"v3pred {k_}: {len(h)} states")


# ------------------------------------------------------------------------------------------- report
def qtails(x, pref):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {f"{pref}_p50": np.quantile(x, 0.5), f"{pref}_p90": np.quantile(x, 0.9), f"{pref}_p98": np.quantile(x, 0.98),
            f"{pref}_max": x.max()} if len(x) else {}


def ci3(b, fn):
    t = b.ci(fn)
    return t[0], t[1], t[2]


def wavg_by(df, val, w="M"):
    ok = np.isfinite(df[val]) & (df[w] > 0)
    d = df[ok]
    num = (d[w] * d[val]).groupby(d["opt_row"]).sum()
    den = d[w].groupby(d["opt_row"]).sum()
    return num / den


def ols_slope(y, X):
    Xd = np.column_stack([np.ones(len(y))] + list(X))
    ok = np.isfinite(Xd).all(1) & np.isfinite(y)
    return np.linalg.lstsq(Xd[ok], y[ok], rcond=None)[0]


def stage_v3report(n):
    t_rep = time.perf_counter()
    from sklearn.neighbors import NearestNeighbors
    tabs, notes = {}, {}
    op = pd.read_parquet((CACHE / "step4_hyp3_options.parquet"))
    op["opt_row"] = np.arange(len(op))
    ov = pd.read_parquet((CACHE / "step4_option_values.parquet"), columns=KEYS3 + [
        "V_success_iii", "V_loss_iii", "V_success_ii2", "V_loss_ii2", "Zsmooth_succ_v2", "Zsmooth_loss_v2"])
    op = op.merge(ov, on=KEYS3, how="left", validate="one_to_one")
    f3s = pd.read_parquet((CACHE / "step4_fit3_iii_succ.parquet"))
    op = op.merge(f3s[KEYS3 + ["Zgrid"]].rename(columns={"Zgrid": "Zgrid_succ_v2"}), on=KEYS3, how="left")
    pr = {k_: pd.read_parquet((CACHE / f"step4_v3_pred_{k_}.parquet")) for k_ in V3_KINDS}
    for k_, h in pr.items():
        h["mV2"], h["mV3"] = -h["V2"], -h["V3"]  # loss value from the passer's side
    ix = op["opt_row"]
    op["V_loss_loc"] = ix.map(wavg_by(pr["loss_iii"], "mV2"))
    op["V_loss_loc_ii"] = ix.map(wavg_by(pr["loss_ii"], "mV2"))
    op["V_loss_loc_v3"] = ix.map(wavg_by(pr["loss_iii"], "mV3"))
    db = P.STEP4_V10_DEST_BIN.value
    assert db == NBM and pr["loss_iii"]["comp"].max() == db, "destination bin index"
    op["V_loss_dest_v3"] = ix.map(pr["loss_iii"][pr["loss_iii"]["comp"] == db].set_index("opt_row")["mV3"])
    op["V_loss_loc_6bin"] = ix.map(wavg_by(pr["loss6_iii"], "mV2"))
    op["loss_x"], op["loss_y"], op["loss_t"] = (ix.map(wavg_by(pr["loss_iii"], c)) for c in ("Lx", "Ly", "Lt"))
    op["p_def_c7"] = ix.map(pr["loss_iii"].groupby("opt_row")["M"].sum())
    for var in ("iii", "ii"):
        fz = pr[f"feas_{var}"].set_index("opt_row")
        op[f"V_feas{'' if var == 'iii' else '_ii'}"] = ix.map(fz["mV2"])
    fz = pr["feas_iii"].set_index("opt_row")
    op["V_feas_v3"], op["feas_x"], op["feas_y"] = ix.map(fz["mV3"]), ix.map(fz["Lx"]), ix.map(fz["Ly"])
    sc = pr["succ_iii"].set_index("opt_row")
    op["V_success_v3"], op["V_success_iii_rebuilt"] = ix.map(sc["V3"]), ix.map(sc["V2"])
    hv = pr["loss_iii"].sort_values("M").drop_duplicates("opt_row", keep="last").set_index("opt_row")
    op["ctrl_pid_heaviest"], op["heaviest_comp"] = ix.map(hv["ctrl_pid"]), ix.map(hv["comp"])
    # ---- checks
    ll = pd.concat([pd.read_parquet(p_) for p_ in sorted(CACHE.glob("step4_v3_lossloc_f*.parquet"))], ignore_index=True)
    c7 = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet", columns=KEYS3 + ["p"]).merge(
        ll[KEYS3 + ["p_c7"]], on=KEYS3)
    chk = [{"check": "max |p (accumulating simulate, fold physics + layer) - step3v7 OOF p|",
            "value": float(np.max(np.abs(c7["p"] - c7["p_c7"])))},
           {"check": "max |V_success_iii rebuilt (v3 states, v2 model) - step4 v2 V_success_iii|",
            "value": float(np.nanmax(np.abs(op["V_success_iii_rebuilt"] - op["V_success_iii"])))},
           {"check": "share of options with a loss density", "value": float(op["V_loss_loc"].notna().mean())}]
    exm = op["is_receiver"].astype(bool) & op["V_loss_loc_6bin"].notna()
    dbin = float(np.mean(np.abs(op.loc[exm, "V_loss_loc_6bin"] - op.loc[exm, "V_loss_loc"])))
    sdl = float(np.nanstd(op["V_loss_loc"]))
    chk += [{"check": f"mean |V_loss_loc {NBC} bins - {NBM} bins| (executed)", "value": dbin},
            {"check": "between-option SD of V_loss_loc", "value": sdl},
            {"check": "bin check passes (< tol x SD)", "value": float(dbin < P.STEP4_V3_BIN_TOL.value * sdl)}]
    tabs["checks"] = pd.DataFrame(chk)
    with open((CACHE / "step4_v3_feas.json")) as fh:
        fzj = json.load(fh)
    # ---- L1 / L2
    Fp = failed_passes()
    diag = pd.read_parquet(CACHE / "step3v7_pass_diag.parquet", columns=["match_id", "event_id", "lofted_obs"])
    ch = op[op["is_receiver"].astype(bool)].merge(Fp.drop(columns=["dest_x_v2", "dest_y_v2", "player_id"]),
                                                  on=["match_id", "event_id"], how="inner")
    ch = ch.merge(diag, on=["match_id", "event_id"], how="left")
    ch = ch[ch["V_loss_loc"].notna()].reset_index(drop=True)
    ch["d_pred"] = np.hypot(ch["loss_x"] - ch["loss_x_real"], ch["loss_y"] - ch["loss_y_real"])
    ch["d_dest"] = np.hypot(ch["dest_x_v2"] - ch["loss_x_real"], ch["dest_y_v2"] - ch["loss_y_real"])
    ch["d_diff"] = ch["d_pred"] - ch["d_dest"]
    ch["inplay"] = ch["n1_start"].isin(["pass_interception", "recovery"])
    bands, labels = P.STEP2_DIST_BANDS.value, P.STEP2_DIST_BAND_LABELS.value
    ch["band"] = pd.cut(ch["dist"], bands, labels=labels, right=False).astype(str)
    meta = pd.read_parquet((CACHE / "step4_fit3_real.parquet"), columns=["match_id", "frame", "player_id", "y", "V"])
    meta = meta.rename(columns={"frame": "n1_frame", "player_id": "n1_player", "y": "y_opp", "V": "V_opp"})
    meta = meta.drop_duplicates(["match_id", "n1_frame", "n1_player"])
    ch = ch.merge(meta, on=["match_id", "n1_frame", "n1_player"], how="left")
    ch["EPV_loss"], ch["Vreal_loss"] = -ch["y_opp"], -ch["V_opp"]
    ch["ctrl_agree"] = (ch["ctrl_pid_heaviest"] == ch["n1_player"]).astype(float)
    slices = [("all", np.ones(len(ch), bool))] + [(f"band {b}", (ch["band"] == b).to_numpy()) for b in labels]
    slices += [("30+ m", (ch["dist"] >= 30).to_numpy()),
               ("ground (obs)", (ch["lofted_obs"] == False).fillna(False).to_numpy(bool)),  # noqa: E712
               ("lofted (obs)", (ch["lofted_obs"] == True).fillna(False).to_numpy(bool)),  # noqa: E712
               ("in-play start", ch["inplay"].to_numpy()), ("other start", ~ch["inplay"].to_numpy())]
    l1, l2 = [], []
    for lab, msk in slices:
        s = ch[msk].reset_index(drop=True)
        if len(s) < 20 or s["match_id"].nunique() < 3:
            continue
        b = Boot(s["match_id"])
        dd_ = s["d_diff"].to_numpy(float)
        t = ci3(b, lambda i: np.mean(dd_[i]))
        l1.append({"slice": lab, "n": len(s), "mean_d_pred": s["d_pred"].mean(), "mean_d_dest": s["d_dest"].mean(),
                   "mean_diff": t[0], "lo": t[1], "hi": t[2], "pass": t[2] < 0,
                   "share_pred_closer": float((dd_ < 0).mean()), **qtails(s["d_pred"], "pred"),
                   **qtails(s["d_dest"], "dest"), **qtails(dd_, "diff"),
                   "ctrl_agree": s["ctrl_agree"].mean()})
        q = s[s["EPV_loss"].notna() & s["V_loss_iii"].notna()].reset_index(drop=True)
        if len(q) < 20:
            continue
        bq = Boot(q["match_id"])
        E_ = q["EPV_loss"].to_numpy(float)
        for nm_new, nm_old, tag in (("V_loss_loc", "V_loss_iii", "iii"), ("V_loss_loc_ii", "V_loss_ii2", "ii"),
                                    ("V_loss_loc_v3", "V_loss_dest_v3", "iii_v3")):
            a_, o_ = q[nm_new].to_numpy(float), q[nm_old].to_numpy(float)
            t = ci3(bq, lambda i: np.nanmean(np.abs(a_[i] - E_[i]) - np.abs(o_[i] - E_[i])))
            s1, s0 = ci3(bq, lambda i: spearman(a_[i], E_[i])), ci3(bq, lambda i: spearman(o_[i], E_[i]))
            l2.append({"slice": lab, "variant": tag, "n": len(q), "mae_new": np.nanmean(np.abs(a_ - E_)),
                       "mae_dest": np.nanmean(np.abs(o_ - E_)), "d_mae": t[0], "lo": t[1], "hi": t[2], "pass": t[2] < 0,
                       "spearman_new": s1[0], "sp_new_lo": s1[1], "sp_new_hi": s1[2], "spearman_dest": s0[0],
                       "sp_dest_lo": s0[1], "sp_dest_hi": s0[2],
                       "mae_oracle_Vreal": np.nanmean(np.abs(q["Vreal_loss"] - E_)),
                       **qtails(np.abs(a_ - E_) - np.abs(o_ - E_), "derr")})
    tabs["L1"], tabs["L2"] = pd.DataFrame(l1), pd.DataFrame(l2)
    notes["L_n"] = (len(Fp), len(ch), int(ch["EPV_loss"].notna().sum()))
    log("v3report: L1/L2 done")
    # ---- L3 step 5 consequence
    s5 = pd.read_parquet(CACHE / "step5v3_option_outputs.parquet", columns=KEYS3 + [
        "is_receiver", "dist", "p", "f", "is_option", "EV_ii2", "EV_iii"]).rename(columns={"p": "p5"})
    s5 = s5.merge(op[KEYS3 + ["p", "V_success_iii", "V_loss_iii", "V_success_ii2", "V_loss_ii2", "V_loss_loc",
                              "V_loss_loc_ii", "V_feas", "V_feas_ii", "V_success_v3", "V_loss_loc_v3", "V_feas_v3"]],
                  on=KEYS3, how="left")
    f_ = s5["f"].to_numpy(float)
    e1 = np.nanmax(np.abs(s5["EV_iii"] - (s5["p5"] * s5["V_success_iii"] + (1 - s5["p5"]) * s5["V_loss_iii"])))
    e2 = np.nanmax(np.abs(s5["EV_iii"] - (f_ * s5["p5"] * s5["V_success_iii"] + (1 - f_ * s5["p5"]) * s5["V_loss_iii"])))
    popt = s5["p5"].to_numpy(float) if e1 <= e2 else f_ * s5["p5"].to_numpy(float)
    ps_ = np.where(f_ > 0, popt / np.where(f_ > 0, f_, 1), s5["p"].to_numpy(float))
    ps_ = np.clip(ps_, 0, 1)
    chk.append({"check": "step 5 v3 identity: max |EV_iii - P_opt V_s - (1 - P_opt) V_l| (P_opt = stored p / f x p)",
                "value": float(min(e1, e2))})
    chk.append({"check": "step 5 v3 stored p is P_opt = f x p_step3 (1) or p_step3 (0)", "value": float(e1 <= e2)})
    tabs["checks"] = pd.DataFrame(chk)

    def ev_new(vs, vl, vf):
        return f_ * ps_ * s5[vs] + f_ * (1 - ps_) * s5[vl] + (1 - f_) * s5[vf]
    s5["EVn_iii"] = ev_new("V_success_iii", "V_loss_loc", "V_feas")
    s5["EVn_ii"] = ev_new("V_success_ii2", "V_loss_loc_ii", "V_feas_ii")
    s5["EVn_iii_v3"] = ev_new("V_success_v3", "V_loss_loc_v3", "V_feas_v3")
    s5["EVa_iii"] = popt * s5["V_success_iii"] + (1 - popt) * s5["V_loss_loc"]  # attribution: loss location only
    thr = float(np.quantile(f_[s5["is_receiver"].astype(bool).to_numpy() & np.isfinite(f_)], 0.05))
    opts = s5[s5["is_option"].astype(bool)].copy()
    vers = [("v3 main (ii2)", "EV_ii2"), ("v3 iii", "EV_iii"), ("new ii", "EVn_ii"), ("new iii", "EVn_iii"),
            ("new iii, V3 everywhere", "EVn_iii_v3"), ("loss-location only (iii, f.p, no V_feas)", "EVa_iii")]
    best = {}
    for nm, col in vers:
        o2 = opts[opts[col].notna()]
        bi = o2.groupby(["match_id", "event_id"])[col].idxmax()
        bb = o2.loc[bi, ["match_id", "event_id", "player_id", "f", "dist", col, "p5"]].rename(columns={col: "EV"})
        best[nm] = bb.set_index(["match_id", "event_id"])
    common = best["v3 main (ii2)"].index
    for b_ in best.values():
        common = common.intersection(b_.index)
    rows3 = []
    base = {"ii": best["v3 main (ii2)"].loc[common], "iii": best["v3 iii"].loc[common]}
    mid_arr = np.array([c[0] for c in common])
    bP = Boot(mid_arr)
    for nm, _ in vers:
        bb = best[nm].loc[common]
        lowf = (bb["f"] < thr).to_numpy(float)
        lng = ((bb["f"] < thr) & (bb["dist"] >= 30)).to_numpy(float)
        row = {"version": nm, "n_pass": len(bb), "share_best_lowf": lowf.mean(), "share_best_lowf_long": lng.mean(),
               "mean_f_best": bb["f"].mean(), **qtails(bb["dist"], "best_dist")}
        for ref in ("ii", "iii"):
            rb = base[ref]
            l0 = (rb["f"] < thr).to_numpy(float)
            g0 = ((rb["f"] < thr) & (rb["dist"] >= 30)).to_numpy(float)
            t = ci3(bP, lambda i: np.mean(lowf[i]) - np.mean(l0[i]))
            t2 = ci3(bP, lambda i: np.mean(lng[i]) - np.mean(g0[i]))
            row.update({f"d_lowf_vs_{ref}": t[0], f"d_lowf_vs_{ref}_lo": t[1], f"d_lowf_vs_{ref}_hi": t[2],
                        f"d_long_vs_{ref}": t2[0], f"d_long_vs_{ref}_lo": t2[1], f"d_long_vs_{ref}_hi": t2[2],
                        f"share_best_changed_vs_{ref}": float((bb["player_id"].to_numpy() != rb["player_id"].to_numpy()).mean())})
        rows3.append(row)
    tabs["L3"] = pd.DataFrame(rows3)
    notes["thr"] = thr
    cases = []
    for fn, lst, tag in (("step5_v2_review_cases.csv", [8, 10, 12, 13, 14], "v2"),
                         ("step5_v3_review_cases.csv", [3, 5, 8, 9, 13, 15], "v3")):
        if not (OUTPUT_DIR / fn).exists():
            log(f"v3report: {fn} not found, its review cases are left out of the Cases table")
            continue
        cs = pd.read_csv(OUTPUT_DIR / fn)
        cs = cs[cs["case"].isin(lst)]
        for _, c in cs.iterrows():
            key = (c["match_id"], str(c["event_id"]))
            o3 = opts[(opts["match_id"] == c["match_id"]) & (opts["event_id"].astype(str) == str(c["event_id"]))]
            chp = s5[(s5["match_id"] == c["match_id"]) & (s5["event_id"].astype(str) == str(c["event_id"]))
                     & s5["is_receiver"].astype(bool)]
            row = {"set": tag, "case": int(c["case"]), "match_id": key[0], "event_id": key[1],
                   "chosen": int(chp["player_id"].iloc[0]) if len(chp) else np.nan}
            for nm, col in vers[:5]:
                if not len(o3) or o3[col].isna().all():
                    continue
                bst = o3.loc[o3[col].idxmax()]
                row.update({f"{nm}: best": int(bst["player_id"]), f"{nm}: f": round(float(bst["f"]), 3),
                            f"{nm}: dist": round(float(bst["dist"]), 1), f"{nm}: EV": round(float(bst[col]), 4)})
            cases.append(row)
    tabs["cases"] = pd.DataFrame(cases)
    log("v3report: L3 done")
    # ---- B: diagnosis and criteria
    R3 = pd.read_parquet((CACHE / "step4_v3_real.parquet"))
    lrn = pd.read_csv((OUTPUT_DIR / "step4_v3_learned.csv"))
    r_mode = float(lrn["press_r"].mode().iloc[0])
    ps1 = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=["match_id", "event_id", "player_targeted_id", "pass_outcome"])
    recs = pd.read_parquet(CACHE / "step2c_receptions.parquet").merge(ps1, on=["match_id", "event_id"], how="left")
    R3["rec_row"] = np.arange(len(R3))
    st = R3[["match_id", "frame", "player_id", "rec_row"]].rename(columns={"player_id": "player_targeted_id", "frame": "rec_frame"})
    rj = recs.merge(st, on=["match_id", "rec_frame", "player_targeted_id"], how="inner")
    cc = op[op["is_receiver"].astype(bool)].merge(rj[["match_id", "event_id", "rec_ok", "pass_outcome", "rec_row"]],
                                                  on=["match_id", "event_id"], how="inner")
    cc = cc[(cc["pass_outcome"] == "successful") & cc["rec_ok"].astype(bool)].reset_index(drop=True)
    RR = R3.iloc[cc["rec_row"].to_numpy()].reset_index(drop=True)
    HH = pr["succ_iii"].set_index("opt_row").loc[cc["opt_row"].to_numpy()].reset_index()
    ok = RR["y"].notna().to_numpy() & RR["V"].notna().to_numpy() & RR["V3"].notna().to_numpy() & HH["V3"].notna().to_numpy()
    cc, RR, HH = cc[ok].reset_index(drop=True), RR[ok].reset_index(drop=True), HH[ok].reset_index(drop=True)
    bC = Boot(cc["match_id"])
    E_ = RR["y"].to_numpy(float)
    V2h, V3h = cc["V_success_iii"].to_numpy(float), HH["V3"].to_numpy(float)
    Zs, Zg = cc["Zsmooth_succ_v2"].to_numpy(float), cc["Zgrid_succ_v2"].to_numpy(float)
    b_rows = []
    t = ci3(bC, lambda i: np.mean(np.abs(V3h[i] - E_[i]) - np.abs(V2h[i] - E_[i])))
    b_rows.append({"criterion": "B1 V3_hyp vs V2_iii_hyp: mean(|V3-EPV| - |V2-EPV|)", "n": len(cc), "est": t[0], "lo": t[1],
                   "hi": t[2], "pass": t[2] < 0})
    for zn, Z in (("Zgrid", Zg), ("Zsmooth", Zs)):
        for nm, Vh in (("V3", V3h), ("V2 iii", V2h)):
            t = ci3(bC, lambda i: np.mean(np.abs(Vh[i] - E_[i]) - np.abs(Z[i] - E_[i])))
            b_rows.append({"criterion": f"c2 {nm} vs {zn}", "n": len(cc), "est": t[0], "lo": t[1], "hi": t[2], "pass": t[2] < 0})
    # B2
    pm = pd.read_parquet((CACHE / "step4_fit3_real.parquet"), columns=["match_id", "event_id", "pass_reception_epv_for",
                                                                   "pass_reception_epv_against"]).drop_duplicates(["match_id", "event_id"])
    ex_p = op[op["is_receiver"].astype(bool)].merge(pm, on=["match_id", "event_id"], how="left")
    ex_p["sc_net"] = ex_p["pass_reception_epv_for"] - ex_p["pass_reception_epv_against"]
    q = ex_p[ex_p["sc_net"].notna() & ex_p["V_success_v3"].notna()].reset_index(drop=True)
    bq = Boot(q["match_id"])
    a3, a2, zz, sn = (q[c].to_numpy(float) for c in ("V_success_v3", "V_success_iii", "Zsmooth_succ_v2", "sc_net"))
    for nm, a_ in (("V3", a3), ("V2 iii", a2)):
        t = ci3(bq, lambda i: spearman(a_[i], sn[i]) - spearman(zz[i], sn[i]))
        b_rows.append({"criterion": f"B2 Spearman({nm}_success, SC reception net) - Spearman(Zsmooth, same)", "n": len(q),
                       "est": t[0], "lo": t[1], "hi": t[2], "pass": t[1] > 0,
                       "detail": f"{spearman(a_, sn):.4f} vs {spearman(zz, sn):.4f}"})
    # B3 partial slopes (control: smooth zone value at the state's ball)
    lnr, lnh = np.log1p(RR["nn_def_d"].to_numpy(float)), np.log1p(HH["nn_def_d"].to_numpy(float))
    pcr, pch = RR[f"press_n_{r_mode:g}"].to_numpy(float), HH[f"press_n_{r_mode:g}"].to_numpy(float)
    Zr = RR["Zsmooth"].to_numpy(float)
    V2r, V3r = RR["V"].to_numpy(float), RR["V3"].to_numpy(float)
    sl_rows = []

    def slope(yv, Z, xv):
        return ols_slope(yv, [Z, xv])[2]
    for feat, xr, xh in (("log1p(nn_def_d)", lnr, lnh), (f"press_n (r={r_mode:g} m)", pcr, pch)):
        te_ = ci3(bC, lambda i: slope(E_[i], Zr[i], xr[i]))
        sl_rows.append({"feature": feat, "what": "EPV target on real reception", "slope": te_[0], "lo": te_[1], "hi": te_[2]})
        for nm, Vr, Vh in (("V2", V2r, V2h), ("V3", V3r, V3h)):
            sr_ = ci3(bC, lambda i: slope(Vr[i], Zr[i], xr[i]))
            sh_ = ci3(bC, lambda i: slope(Vh[i], Zs[i], xh[i]))
            rt = ci3(bC, lambda i: slope(Vh[i], Zs[i], xh[i]) / slope(Vr[i], Zr[i], xr[i]))
            sl_rows.append({"feature": feat, "what": f"{nm} real", "slope": sr_[0], "lo": sr_[1], "hi": sr_[2]})
            sl_rows.append({"feature": feat, "what": f"{nm} hyp", "slope": sh_[0], "lo": sh_[1], "hi": sh_[2]})
            sl_rows.append({"feature": feat, "what": f"{nm} ratio hyp/real", "slope": rt[0], "lo": rt[1], "hi": rt[2],
                            "ci_contains_1": rt[1] <= 1 <= rt[2]})
    tabs["B_slopes"] = pd.DataFrame(sl_rows)

    def lr_(Vh, Vr, i):
        return abs(np.log(abs(slope(Vh[i], Zs[i], lnh[i]) / slope(Vr[i], Zr[i], lnr[i]))))
    t = ci3(bC, lambda i: lr_(V3h, V3r, i) - lr_(V2h, V2r, i))
    r3 = tabs["B_slopes"]
    rat3 = r3[(r3["feature"] == "log1p(nn_def_d)") & (r3["what"] == "V3 ratio hyp/real")].iloc[0]
    b_rows.append({"criterion": "B3 |log slope ratio| V3 - V2 (log1p nn_def_d)", "n": len(cc), "est": t[0], "lo": t[1],
                   "hi": t[2], "pass": bool(rat3["ci_contains_1"]) or t[2] < 0,
                   "detail": f"V3 ratio {rat3['slope']:.3f} [{rat3['lo']:.3f}; {rat3['hi']:.3f}]"})
    # SD ratios
    sd_rows = []
    fcols = list(BASE) + EXTRA3 + [f"press_n_{r_mode:g}", f"n_def_cone_{r_mode:g}"]
    for c in fcols:
        xr_, xh_ = RR[c].to_numpy(float), HH[c].to_numpy(float)
        t = ci3(bC, lambda i: np.nanstd(xh_[i]) / np.nanstd(xr_[i]))
        sd_rows.append({"feature": c, "sd_real": np.nanstd(xr_), "sd_hyp": np.nanstd(xh_), "ratio": t[0], "lo": t[1], "hi": t[2],
                        "spearman_hyp_real": spearman(xh_, xr_)})
    for nm, Vr, Vh in (("V2 - zone", V2r - Zr, V2h - Zs), ("V3 - zone", V3r - Zr, V3h - Zs), ("EPV - zone", E_ - Zr, E_ - Zr)):
        t = ci3(bC, lambda i: np.std(Vh[i]) / np.std(Vr[i]))
        sd_rows.append({"feature": nm, "sd_real": np.std(Vr), "sd_hyp": np.std(Vh), "ratio": t[0], "lo": t[1], "hi": t[2],
                        "spearman_hyp_real": spearman(Vh, Vr)})
    tabs["B_sd"] = pd.DataFrame(sd_rows)
    # permutation importance (mean |dV|), real held-out vs hyp success, v2 and v3 models
    with open((CACHE / "step4_models3.pkl"), "rb") as fh:
        m2 = pickle.load(fh)
    with open((CACHE / "step4_models_v3.pkl"), "rb") as fh:
        m3 = pickle.load(fh)
    rng = np.random.default_rng(P.STEP4_SEED.value)
    nsub = P.STEP4_V3_IMP_SUB.value
    imp, nn_rows = {}, []
    Hs = pr["succ_iii"]
    for k in sorted(m3):
        rr_ = np.flatnonzero(((R3["fold"] == k) & R3["state_ok"] & R3["V3"].notna()).to_numpy())
        rr_ = rng.choice(rr_, min(nsub, len(rr_)), replace=False)
        hh_ = np.flatnonzero((Hs["fold"] == k).to_numpy() & Hs["V3"].notna().to_numpy())
        hh_ = rng.choice(hh_, min(nsub, len(hh_)), replace=False)
        for mn, md, cols in (("V2", m2[k]["model"], list(BASE)), ("V3", m3[k]["model"], m3[k]["cols"])):
            for sname, Xdf in (("real", R3.iloc[rr_]), ("hyp", Hs.iloc[hh_])):
                X = Xdf[cols].to_numpy(float)
                base_ = md.predict(X)
                for j, c in enumerate(cols):
                    Xp = X.copy()
                    Xp[:, j] = rng.permutation(Xp[:, j])
                    imp.setdefault((mn, c.replace(f"_{m3[k]['r']:g}", "")), {}).setdefault(sname, []).append(
                        float(np.mean(np.abs(md.predict(Xp) - base_))))
        # NN support (paired: same hyp options in the v2 and v3 feature spaces)
        trr = np.flatnonzero(((R3["fold"] != k) & R3["state_ok"] & R3["y"].notna()).to_numpy())
        ter = np.flatnonzero(((R3["fold"] == k) & R3["state_ok"] & R3["y"].notna()).to_numpy())
        ind = {}
        for sp_name, cols in (("v2", list(BASE)), ("v3", m3[k]["cols"])):
            Xt = R3.iloc[trr][cols].to_numpy(float)
            mu_, sd_ = np.nanmean(Xt, 0), np.nanstd(Xt, 0) + 1e-9
            z = lambda X: np.nan_to_num((X - mu_) / sd_)  # noqa: E731
            nnm = NearestNeighbors(n_neighbors=1).fit(z(Xt))
            q95 = np.quantile(nnm.kneighbors(z(R3.iloc[ter][cols].to_numpy(float)))[0][:, 0], P.STEP4_NN_Q.value)
            dh = nnm.kneighbors(z(Hs.iloc[hh_][cols].to_numpy(float)))[0][:, 0]
            ind[sp_name] = (dh > q95).astype(float)
        nn_rows.append(pd.DataFrame({"match_id": op.loc[Hs.iloc[hh_]["opt_row"].to_numpy(), "match_id"].to_numpy(),
                                     "off_v2": ind["v2"], "off_v3": ind["v3"]}))
    tabs["B_imp"] = pd.DataFrame([{"model": a, "feature": c, "imp_real": np.mean(v["real"]), "imp_hyp": np.mean(v["hyp"]),
                                   "ratio_hyp_real": np.mean(v["hyp"]) / max(np.mean(v["real"]), 1e-12)}
                                  for (a, c), v in imp.items()])
    NN = pd.concat(nn_rows, ignore_index=True)
    bN = Boot(NN["match_id"])
    o2_, o3_ = NN["off_v2"].to_numpy(), NN["off_v3"].to_numpy()
    t = ci3(bN, lambda i: np.mean(o3_[i]) - np.mean(o2_[i]))
    b_rows.append({"criterion": "B4 off-support share (iii success) V3 space - V2 space", "n": len(NN), "est": t[0],
                   "lo": t[1], "hi": t[2], "pass": t[1] <= 0,
                   "detail": f"v3 {o3_.mean():.4f} vs v2 {o2_.mean():.4f} (expected {1 - P.STEP4_NN_Q.value:.2f})"})
    # B5 (a) and (d)
    ev_ = (R3["state_ok"] & R3["y"].notna() & R3["V3"].notna()).to_numpy()
    Rr = R3[ev_].reset_index(drop=True)
    bR = Boot(Rr["match_id"])
    yv, V3v = Rr["y"].to_numpy(float), Rr["V3"].to_numpy(float)
    for zn in ("Zgrid", "Zsmooth", "V"):
        Z = Rr[zn].to_numpy(float)
        t = ci3(bR, lambda i: np.mean((V3v[i] - yv[i]) ** 2) - np.mean((Z[i] - yv[i]) ** 2))
        b_rows.append({"criterion": f"B5a dMSE V3 - {zn if zn != 'V' else 'V2 (reference, descriptive)'}", "n": len(Rr),
                       "est": t[0], "lo": t[1], "hi": t[2], "pass": t[2] < 0 if zn != "V" else np.nan})
    sg = pd.read_csv(OUTPUT_DIR / P.STEP4_SIGMA_SOURCE.value).iloc[0]
    sp_, sv_ = float(sg["pos_noise_sd_per_coord_m"]), float(sg["vel_noise_sd_per_coord_ms"])
    _, _, S = real_features3()
    full = pd.read_parquet((CACHE / "step4_fit3_real.parquet"), columns=["half_len"])["half_len"].to_numpy(float)
    sd_draw = np.full(len(R3), np.nan)
    okR = (R3["state_ok"] & R3["V3"].notna()).to_numpy()
    for k, md in m3.items():
        r_ = np.flatnonzero(okR & (R3["fold"] == k).to_numpy())
        preds = []
        for _ in range(P.STEP4_NOISE_DRAWS.value):
            A, D = S["A"][r_].astype(float), S["D"][r_].astype(float)
            for X in (A, D):
                X[..., :2] += rng.normal(size=X[..., :2].shape) * sp_
                X[..., 2:] += rng.normal(size=X[..., 2:].shape) * sv_
            preds.append(md["model"].predict(features3(S["ball"][r_], A, D, S["carr"][r_], full[r_])[md["cols"]].to_numpy()))
        sd_draw[r_] = np.std(np.array(preds), 0, ddof=1)
    Rd = R3[okR].reset_index(drop=True)
    sdd, V3d = sd_draw[okR], Rd["V3"].to_numpy(float)
    bD = Boot(Rd["match_id"])
    t = ci3(bD, lambda i: np.mean(sdd[i]) / np.std(V3d[i]))
    b_rows.append({"criterion": "B5d noise ratio V3", "n": len(Rd), "est": t[0], "lo": t[1], "hi": t[2], "pass": t[2] < 1})
    tabs["B"] = pd.DataFrame(b_rows)
    log("v3report: B done")
    # ---- option cache (v3 file; the v1/v2 file is not modified)
    keep = KEYS3 + ["is_receiver", "dest_x_v2", "dest_y_v2", "V_loss_loc", "V_loss_loc_ii", "V_loss_loc_v3",
                    "V_loss_loc_6bin", "loss_x", "loss_y", "loss_t", "p_def_c7", "ctrl_pid_heaviest", "heaviest_comp",
                    "V_feas", "V_feas_ii", "V_feas_v3", "feas_x", "feas_y", "V_success_v3", "V_success_iii", "V_loss_iii",
                    "V_success_ii2", "V_loss_ii2"]
    oc = op[keep].copy()
    bpass = bool(tabs["B"].loc[tabs["B"]["criterion"].str.match(r"B[1-5]"), "pass"].dropna().astype(bool).all())
    oc["V_success_v3_accepted"] = bpass
    oc.to_parquet((CACHE / "step4_v3_option_values.parquet"), index=False)
    s5[KEYS3 + ["f", "p5", "is_option", "EV_ii2", "EV_iii", "EVn_ii", "EVn_iii", "EVn_iii_v3", "EVa_iii"]].to_parquet(
        (CACHE / "step4_v3_step5_ev.parquet"), index=False)
    # ---- csv, constants, md
    for k_, t_ in tabs.items():
        t_.to_csv((OUTPUT_DIR / f"step4_v3_{k_}.csv"), index=False)
    ch.to_csv((OUTPUT_DIR / "step4_v3_L1_passes.csv"), index=False)
    crow = [{"name": nm, "value": str(getattr(P, nm).value), "tag": getattr(P, nm).tag, "why": getattr(P, nm).why}
            for nm in dir(P) if nm.startswith("STEP4_V3_")]
    crow += [{"name": f"learned: feas {k_}", "value": str(v), "tag": "LEARNED", "why": "step4_v3_feas_learn.csv"}
             for k_, v in fzj.items() if k_ in ("K_bic", "learnable", "t_star", "t_imm", "along", "perp")]
    crow += [{"name": "learned: low-f threshold (q0.05 of chosen f)", "value": f"{thr:.4f}", "tag": "LEARNED", "why": "L3"}]
    crow += [{"name": f"learned: fold {r_['fold']} press r / hp", "value": f"{r_['press_r']} / {r_['hp_max_leaf_nodes']},{r_['hp_min_samples_leaf']}",
              "tag": "LEARNED", "why": "step4_v3_learned.csv"} for _, r_ in lrn.iterrows()]
    pd.DataFrame(crow).to_csv((OUTPUT_DIR / "step4_v3_constants.csv"), index=False)
    write_md_v3(tabs, notes, fzj, lrn, bpass, time.perf_counter() - t_rep)
    log("v3report: done")


def write_md_v3(tabs, notes, fzj, lrn, bpass, t_rep):
    md = results_md(OUTPUT_DIR / RESULTS_MD)
    a, b = "<!-- V3 RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage v3report -->", "<!-- V3 END -->"
    i, j = md.index(a) + len(a), md.index(b)
    L = [f"\n\n_v3 results generated {time.strftime('%Y-%m-%d %H:%M')} (all 20 matches). Every number below is [MEASURED] "
         f"from `outputs/step4_v3_*.csv`; option cache `outputs/cache/step4_v3_option_values.parquet` (new file; the v1/v2 "
         f"cache is unchanged)._\n",
         "### v3.1 Checks\n", md_table(tabs["checks"], d=6),
         f"\n### v3.2 Failure to execute (A.2, LEARNED)\n\nBIC choice K = {fzj['K_bic']} (learnable: {fzj['learnable']}); "
         f"n failed passes {fzj['n_failed']}; t* = {fzj.get('t_star', float('nan')):.2f} s; immediate n = {fzj['n_imm']} "
         f"(share {fzj['share_imm']:.3f}); median time {fzj['t_imm']:.2f} s; median offset along {fzj['along']:.2f} m, "
         f"perp {fzj['perp']:.2f} m. Quantiles: `outputs/step4_v3_feas_learn.csv`, BIC: `outputs/step4_v3_feas_bic.csv`.\n",
         f"\n### v3.3 (L1) loss location, executed failed passes (n passes with opponent next possession {notes['L_n'][0]}, "
         f"with a loss density {notes['L_n'][1]}, with EPV at the real loss state {notes['L_n'][2]})\n",
         md_table(tabs["L1"], d=3), "\n### v3.4 (L2) value at the real loss state\n", md_table(tabs["L2"], d=5),
         f"\n### v3.5 (L3) step 5 consequence (low-f threshold {notes['thr']:.4f})\n", md_table(tabs["L3"], d=4),
         "\nCases (best-EV option per version):\n", md_table(tabs["cases"], d=4),
         "\n### v3.6 B diagnosis\n\nPartial slopes (control: smooth zone value at the state's ball):\n",
         md_table(tabs["B_slopes"], d=5), "\nSD hypothetical / real, same executed passes:\n", md_table(tabs["B_sd"], d=4),
         "\nPermutation importance (mean |ΔV|), real held-out vs hypothetical success states:\n",
         md_table(tabs["B_imp"], d=6), "\nLearned per fold (`outputs/step4_v3_learned.csv`):\n",
         md_table(lrn[[c for c in lrn.columns if not c.startswith(("inner_mse_", "inner_se_"))]], d=6),
         "\n### v3.7 B criteria\n", md_table(tabs["B"], d=6),
         f"\nB accepted (B1-B5 all pass): **{bpass}**.\n",
         f"\n_v3report runtime {t_rep:.0f} s._\n"]
    if (OUTPUT_DIR / "step4_v3_L4.csv").exists():
        L.append("\n### v3.8 (L4) surface s3, small sample (`--stage v3surf`)\n")
        L.append(md_table(pd.read_csv(OUTPUT_DIR / "step4_v3_L4.csv"), d=3))
    md = md[:i] + "\n".join(L) + "\n" + md[j:]
    (OUTPUT_DIR / RESULTS_MD).write_text(md, encoding="utf-8")


# ------------------------------------------------------------------------------------------- L4 surface s3
def stage_v3surf(n):
    import step3v8_surface as sf  # noqa: E402
    p8 = _install_sim()  # after the surface import (it re-binds simulate4)
    v6, v3m = p8.v6, p8.v3
    fits, o, ex, ctx, folds, ps, s5, rc = sf.load_all()
    zone = sf.Zone()
    rmax, _ = sf.rmax_learned(ex, rc)
    with open((CACHE / "step4_v3_feas.json")) as fh:
        fz = json.load(fh)
    rng = np.random.default_rng(P.STEP4_SEED.value)
    N = 2 if n else P.STEP4_V3_SURF_N.value
    pick = ex.iloc[rng.choice(len(ex), N, replace=False)][KEY]
    h = P.STEP4_V3_SURF_H.value
    rows = []
    for _, kk in pick.iterrows():
        t0 = time.perf_counter()
        mid, eid = kk["match_id"], kk["event_id"]
        op, rcv = sf.pass_options(o, mid, eid, s5)
        r = fits[("C", "cv5", int(op["fold"].iloc[0]))]
        L_, W_ = float(op["pitch_L"].iloc[0]), float(op["pitch_W"].iloc[0])
        bx, by = float(op["bx"].iloc[0]), float(op["by"].iloc[0])
        pts = sf.grid_pts(L_, W_, bx, by, h, rmax)
        n_j, n_p = len(op), len(pts)
        fr = op.loc[op.index.repeat(n_p)].reset_index(drop=True)
        fr["succ"] = 0
        dest = sf.dest_table(len(fr), np.tile(pts[:, 0], n_j), np.tile(pts[:, 1], n_j), bx, by, ctx["ballp"])
        pi = v3m.traj_prior_apply(r["pim"], fr)
        ft = v6.Fitter6(fr, dest, ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"], pi, tag="v3surf")
        ft.PA_ = ctx["PA"]
        ACC["on"] = True
        ch = ft.chunks(dict(r["par"]))
        ACC["on"] = False
        p = p8.layer_p(ft, ch, np.asarray(r["theta"], float)).reshape(n_j, n_p)
        praw = p8.sig(p8.raw_ell(ft, ch)).reshape(n_j, n_p)
        ac = acc_options(ft)
        Mt = sum(np.nan_to_num(ac[f"M{b}"]) for b in range(NBC + 1))
        lx = sum(np.nan_to_num(ac[f"M{b}"] * ac[f"X{b}"]) for b in range(NBC + 1)) / np.where(Mt > 0, Mt, 1)
        ly = sum(np.nan_to_num(ac[f"M{b}"] * ac[f"Y{b}"]) for b in range(NBC + 1)) / np.where(Mt > 0, Mt, 1)
        lx = np.where(Mt > 0, lx, np.tile(pts[:, 0], n_j)).reshape(n_j, n_p)
        ly = np.where(Mt > 0, ly, np.tile(pts[:, 1], n_j)).reshape(n_j, n_p)
        del ft, ch, fr
        gc.collect()
        vs, vl = zone.vals(mid, pts[:, 0], pts[:, 1])
        _, vll = zone.vals(mid, lx.ravel(), ly.ravel())
        vll = vll.reshape(n_j, n_p)
        u = pts - np.array([bx, by])
        un = np.maximum(np.hypot(u[:, 0], u[:, 1]), 1e-6)
        ux, uy = u[:, 0] / un, u[:, 1] / un
        fxp = bx + fz["along"] * ux - fz["perp"] * uy
        fyp = by + fz["along"] * uy + fz["perp"] * ux
        _, vlf = zone.vals(mid, fxp, fyp)
        fj = op["f"].fillna(1.0).to_numpy(float)[:, None]
        EVo = fj * p * vs[None, :] + (1 - fj * p) * vl[None, :]
        EVn = fj * p * vs[None, :] + fj * (1 - p) * vll + (1 - fj) * vlf[None, :]
        lab = praw.argmax(0)
        isopt = op["is_option"].fillna(True).astype(bool).to_numpy()
        res = {"match_id": mid, "event_id": eid, "n_pts": n_p, "n_j": n_j}
        for nm, EV in (("old", EVo), ("new", EVn)):
            bestv, bj, bk = -np.inf, -1, -1
            for j_ in range(n_j):
                z = np.flatnonzero(lab == j_)
                if not len(z) or not isopt[j_]:
                    continue
                kb = z[np.argmax(EV[j_, z])]
                if EV[j_, kb] > bestv:
                    bestv, bj, bk = EV[j_, kb], j_, kb
            if bj < 0:
                continue
            res.update({f"{nm}_player": int(op["player_id"].iloc[bj]), f"{nm}_p": float(p[bj, bk]),
                        f"{nm}_f": float(fj[bj, 0]), f"{nm}_EV": float(bestv),
                        f"{nm}_d_pos": float(np.hypot(pts[bk, 0] - op["x"].iloc[bj], pts[bk, 1] - op["y"].iloc[bj])),
                        f"{nm}_d_ball": float(np.hypot(pts[bk, 0] - bx, pts[bk, 1] - by))})
        res["t_s"] = time.perf_counter() - t0
        rows.append(res)
        log(f"v3surf {mid} {eid}: {n_j} x {n_p} points, {res['t_s']:.0f} s; d_pos old {res.get('old_d_pos', np.nan):.1f} "
            f"new {res.get('new_d_pos', np.nan):.1f}")
    D = pd.DataFrame(rows)
    D.to_csv((OUTPUT_DIR / "step4_v3_L4_passes.csv"), index=False)
    b = Boot(D["match_id"])
    out = []
    for nm in ("old", "new"):
        x = D[f"{nm}_d_pos"].to_numpy(float)
        out.append({"version": nm, "n": len(D), **qtails(x, "d_pos"), "share_gt5": float((x > 5).mean()),
                    "share_gt10": float((x > 10).mean()), "mean_p": D[f"{nm}_p"].mean(), "mean_f": D[f"{nm}_f"].mean(),
                    **qtails(D[f"{nm}_d_ball"], "d_ball")})
    xo, xn = D["old_d_pos"].to_numpy(float), D["new_d_pos"].to_numpy(float)
    t = b.ci(lambda i: np.mean(xn[i] > 10) - np.mean(xo[i] > 10))
    t2 = b.ci(lambda i: np.median(xn[i]) - np.median(xo[i]))
    out.append({"version": "new - old", "n": len(D), "share_gt10": t[0], "d_pos_p50": t2[0],
                "ci_share_gt10": f"[{t[1]:.3f}; {t[2]:.3f}]", "ci_median": f"[{t2[1]:.2f}; {t2[2]:.2f}]",
                "drift_disappears": t[2] < 0})
    pd.DataFrame(out).to_csv((OUTPUT_DIR / "step4_v3_L4.csv"), index=False)
    log("v3surf: done")


# ================================================================================================ v4
# Monte Carlo hypothetical success states drawn from the motion model's predictive distribution; E[V] = mean_k V(state_k).
# Criteria: outputs/step4_value.md v4.0 (written before any v4 number). Constants: STEP4_V4_* (params.py).
V4_KG = list(P.STEP4_V4_K_GRID.value)
V4_KMAX = V4_KG[-1]
V4_RCOLS = [f"r_{t}" for t in MT]
V4_NS = NMAX + 3
V4_BASE_SLOT = {ROLE["receiver"]: 0, ROLE["passer"]: 1, ROLE["att_gk"]: 2, ROLE["attacker"]: 3,
                ROLE["def_gk"]: 0, ROLE["defender"]: 1}
V4_MULTI = (ROLE["attacker"], ROLE["defender"])


def v4_motion_resid():
    """motion rows with their OOF motion prediction and the 4-vector residual (real - predicted)."""
    M = pd.read_parquet(CACHE / "step4_motion_data.parquet")
    oof = pd.concat([pd.read_parquet(CACHE / f"step4_motion_oof_f{k}.parquet") for k in sorted(M["fold"].unique())],
                    ignore_index=True)
    M = M.merge(oof, on=KEYS3, how="left", validate="one_to_one")
    for t in MT:
        M[f"r_{t}"] = M[t] - M[f"hat_{t}"]
    M = M[np.isfinite(M[V4_RCOLS].to_numpy(float)).all(1)].reset_index(drop=True)
    M["role"] = M["role"].astype(int)
    # canonical slot inside the pass (same rule as for hypothetical options)
    M["ord"] = M.groupby(["match_id", "event_id", "is_attacker", "role"])["rank"].rank(method="first") - 1
    base = M["role"].map(V4_BASE_SLOT).to_numpy()
    M["slot"] = np.where(M["role"].isin(V4_MULTI), base + M["ord"].to_numpy(), base).astype(int)
    return M


def v4_scale_fit(Mtr, cand):
    rl = Mtr["role"].to_numpy(int)
    R = Mtr[V4_RCOLS].to_numpy(float)
    tab_r = {r: np.sqrt(np.mean(R[rl == r] ** 2, 0)) for r in np.unique(rl)}
    if cand == "role":
        return dict(kind=cand, tab_r=tab_r)
    if cand == "role_T":
        T = Mtr["T"].to_numpy(float)
        edges = np.quantile(T, np.linspace(0, 1, P.STEP4_V4_TBINS.value + 1)[1:-1])
        b = np.searchsorted(edges, T)
        tab = {(r, bb): np.sqrt(np.mean(R[(rl == r) & (b == bb)] ** 2, 0)) for r in np.unique(rl)
               for bb in range(len(edges) + 1) if ((rl == r) & (b == bb)).sum() > 0}
        return dict(kind=cand, tab_r=tab_r, tab=tab, edges=edges)
    X = Mtr[MFEAT].to_numpy(float)
    ms = [hgb("reg", P.STEP4_SEED.value, loss="poisson", **P.STEP4_HGB_DEFAULT.value).fit(X, R[:, j] ** 2)
          for j in range(len(MT))]
    return dict(kind=cand, ms=ms)


def v4_scale_pred(sm, F):
    rl = F["role"].to_numpy(int)
    if sm["kind"] == "hgb_var":
        X = F[MFEAT].to_numpy(float)
        return np.sqrt(np.maximum(np.column_stack([m.predict(X) for m in sm["ms"]]), 1e-12))
    out = np.full((len(F), len(MT)), np.nan)
    for r, v in sm["tab_r"].items():
        out[rl == r] = v
    if sm["kind"] == "role_T":
        b = np.searchsorted(sm["edges"], F["T"].to_numpy(float))
        for (r, bb), v in sm["tab"].items():
            out[(rl == r) & (b == bb)] = v
    return out


def stage_v4scale(n):
    """M0: OOF coverage of the predictive intervals per scale candidate; cross-player residual correlation."""
    t0 = time.perf_counter()
    M = v4_motion_resid()
    lev = list(P.STEP4_V4_COVER_LEVELS.value)
    R = M[V4_RCOLS].to_numpy(float)
    rows, Zoof = [], {}
    for cand in P.STEP4_V4_SCALE_CANDIDATES.value:
        Z = np.full_like(R, np.nan)
        for k in sorted(M["fold"].unique()):
            tr, te = (M["fold"] != k).to_numpy(), (M["fold"] == k).to_numpy()
            sm = v4_scale_fit(M[tr], cand)
            s_tr, s_te = v4_scale_pred(sm, M[tr]), v4_scale_pred(sm, M[te])
            ztr = R[tr] / s_tr
            Z[te] = R[te] / s_te
            rl_tr, rl_te = M.loc[tr, "role"].to_numpy(), M.loc[te, "role"].to_numpy()
            # strata: all, and terciles (training edges) of T and of the initial speed (conditional calibration)
            nb_ = P.STEP4_V4_COND_BINS.value
            strata = {"all": np.zeros(te.sum(), int)}
            for v_ in ("T", "speed0"):
                ed = np.nanquantile(M.loc[tr, v_].to_numpy(float), np.linspace(0, 1, nb_ + 1)[1:-1])
                strata[v_] = np.searchsorted(ed, M.loc[te, v_].to_numpy(float))
            zte, ste = Z[te], s_te
            for r in np.unique(rl_te):
                for j, t in enumerate(MT):
                    zt = ztr[rl_tr == r, j]
                    for a in lev:
                        lo, hi = np.quantile(zt, [(1 - a) / 2, (1 + a) / 2])
                        for sn_, sb_ in strata.items():
                            for bb in np.unique(sb_):
                                w = (rl_te == r) & (sb_ == bb)
                                zz, ss = zte[w, j], ste[w, j]
                                rows.append({"cand": cand, "fold": k, "stratum": sn_ if sn_ == "all" else f"{sn_} t{bb + 1}",
                                             "role": ROLE_NAME[r], "target": t, "level": a, "n": len(zz),
                                             "coverage": float(np.mean((zz >= lo) & (zz <= hi))),
                                             "mean_width": float(np.mean(ss * (hi - lo)))})
            log(f"v4scale {cand} fold {k} ({time.perf_counter() - t0:.0f} s)")
        Zoof[cand] = Z
    cov = pd.DataFrame(rows)
    cov["cn"] = cov["coverage"] * cov["n"]
    cov["wn"] = cov["mean_width"] * cov["n"]
    cg = cov.groupby(["cand", "stratum", "role", "target", "level"])[["n", "cn", "wn"]].sum().reset_index()
    cg["coverage"], cg["mean_width"] = cg["cn"] / cg["n"], cg["wn"] / cg["n"]
    cg = cg.drop(columns=["cn", "wn"])
    cg["abs_err"] = (cg["coverage"] - cg["level"]).abs()
    sc_m = cg[cg["stratum"] == "all"].groupby("cand")["abs_err"].mean()
    sc_c = cg[cg["stratum"] != "all"].groupby("cand")["abs_err"].mean()
    # v4.0 amendment (written after the marginal M0 and before any v4 V): choose by conditional coverage
    score = sc_c
    best = str(score.idxmin())
    cg.to_csv(OUTPUT_DIR / "step4_v4_M0.csv", index=False)
    pd.DataFrame({"cand": sc_m.index, "mean_abs_cov_err_marginal": sc_m.to_numpy(),
                  "mean_abs_cov_err_conditional": sc_c.loc[sc_m.index].to_numpy(),
                  "chosen": sc_m.index == best}).to_csv(OUTPUT_DIR / "step4_v4_M0_choice.csv", index=False)
    # cross-player dependence (OOF z of the chosen candidate)
    Z = Zoof[best]
    zc = [f"z_{t}" for t in MT]
    Mz = pd.concat([M[KEY + ["role", "is_attacker", "rank"]], pd.DataFrame(Z, columns=zc)], axis=1)
    rec = Mz[Mz["role"] == ROLE["receiver"]].drop_duplicates(KEY)
    nd = Mz[(~Mz["is_attacker"].astype(bool)) & (Mz["rank"] == 0)].drop_duplicates(KEY)
    pa = Mz[Mz["role"] == ROLE["passer"]].drop_duplicates(KEY)
    xr = []
    for nm, other in (("nearest defender", nd), ("passer", pa)):
        J = rec[KEY + zc].merge(other[KEY + zc], on=KEY, suffixes=("_rec", "_oth"))
        b = Boot(J["match_id"])
        A_ = J[[c + "_rec" for c in zc] + [c + "_oth" for c in zc]].to_numpy(float)
        for i, ti in enumerate(MT):
            for j, tj in enumerate(MT):
                t = ci3(b, lambda ix: np.corrcoef(A_[ix, i], A_[ix, 4 + j])[0, 1])
                xr.append({"pair": f"receiver x {nm}", "z_receiver": ti, "z_other": tj, "n": len(J), "rho": t[0],
                           "lo": t[1], "hi": t[2]})
        if nm == "passer":
            continue
        for i, ti in enumerate(MT):  # within-player dependence (receiver), displacement vs end velocity
            for j, tj in enumerate(MT):
                if j > i:
                    t = ci3(b, lambda ix: np.corrcoef(A_[ix, i], A_[ix, j])[0, 1])
                    xr.append({"pair": "receiver within-player", "z_receiver": ti, "z_other": tj, "n": len(J),
                               "rho": t[0], "lo": t[1], "hi": t[2]})
    XR = pd.DataFrame(xr)
    XR.to_csv(OUTPUT_DIR / "step4_v4_xcorr.csv", index=False)
    tol = P.STEP4_V4_XCORR_TOL.value
    blk = XR[XR["pair"] == "receiver x nearest defender"]
    negl = bool(((blk["lo"] > -tol) & (blk["hi"] < tol)).all())
    cfg = {"scale": best, "scores": score.to_dict(), "cross_negligible": negl, "joint": not negl,
           "max_abs_rho_rec_nd": float(blk["rho"].abs().max()), "n_rows": int(len(M))}
    with open(CACHE / "step4_v4_scale.json", "w") as fh:
        json.dump(cfg, fh, indent=1)
    log(f"v4scale: chosen {best} {score.to_dict()}; cross negligible {negl} (max |rho| {cfg['max_abs_rho_rec_nd']:.3f}); "
        f"{time.perf_counter() - t0:.0f} s")


ROLE_NAME = {v: k for k, v in ROLE.items()}


def v4_side_prep(E, side, er, rs_r, dest, T, lof, b0, gk, mods, sm):
    """mean motion (as move_players), residual scale and canonical slot of every valid player of one side."""
    X0 = E[side][er].astype(float)
    pid = E[side + "pid"][er]
    isgk = np.isin(pid, list(gk))
    if side == "A":
        slot = np.arange(NMAX)[None, :]
        role = np.where(slot == rs_r[:, None], ROLE["receiver"],
                        np.where(slot == E["passer_slot"][er][:, None], ROLE["passer"],
                                 np.where(isgk, ROLE["att_gk"], ROLE["attacker"])))
    else:
        role = np.where(isgk, ROLE["def_gk"], ROLE["defender"])
    dd = np.hypot(X0[..., 0] - dest[:, None, 0], X0[..., 1] - dest[:, None, 1])
    rank = np.argsort(np.argsort(np.where(np.isnan(dd), np.inf, dd), 1), 1).astype(float)
    val = ~np.isnan(X0[..., 0])
    ii_, jj_ = np.nonzero(val)
    bc = lambda a: np.broadcast_to(a[:, None], val.shape)[ii_, jj_]  # noqa: E731
    F, ux, uy = motion_frame(X0[ii_, jj_, 0], X0[ii_, jj_, 1], X0[ii_, jj_, 2], X0[ii_, jj_, 3],
                             bc(dest[:, 0].astype(float)), bc(dest[:, 1].astype(float)), bc(b0[:, 0]),
                             bc(b0[:, 1]), bc(T), bc(lof), role[ii_, jj_].astype(float), rank[ii_, jj_])
    pr = motion_predict(mods, F)
    X2 = X0.copy()
    X2[..., :2] = X0[..., :2] + np.nan_to_num(X0[..., 2:]) * T[:, None, None]
    multi = np.isin(role, V4_MULTI) & val
    order = np.argsort(np.argsort(np.where(multi, rank, np.inf), 1), 1)
    cslot = np.where(multi, np.vectorize(V4_BASE_SLOT.get)(role) + order, np.vectorize(V4_BASE_SLOT.get)(role))
    return dict(X2=X2, ii=ii_, jj=jj_, ux=ux, uy=uy, mu=np.column_stack([pr[t] for t in MT]),
                s=v4_scale_pred(sm, F), role=role[ii_, jj_].astype(int), slot=cslot[ii_, jj_], F=F)


def v4_apply(pp, z):
    X3 = pp["X2"].copy()
    d = pp["mu"] + pp["s"] * z
    ii_, jj_, ux, uy = pp["ii"], pp["jj"], pp["ux"], pp["uy"]
    X3[ii_, jj_, 0] += d[:, 0] * ux - d[:, 1] * uy
    X3[ii_, jj_, 1] += d[:, 0] * uy + d[:, 1] * ux
    X3[ii_, jj_, 2] = d[:, 2] * ux - d[:, 3] * uy
    X3[ii_, jj_, 3] = d[:, 2] * uy + d[:, 3] * ux
    return X3.astype(np.float32)


def stage_v4states(n):
    cfg = json.load(open(CACHE / "step4_v4_scale.json"))
    pl = pd.read_parquet(CACHE / "step1c_players.parquet")
    op = pd.read_parquet(CACHE / "step4_hyp3_options.parquet")
    op["opt_row"] = np.arange(len(op))
    ev, E = event_arrays(pl)
    e = op[KEY].merge(ev, on=KEY, how="left")["e"].to_numpy().astype(int)
    rs = np.full(len(op), -1, np.int16)
    hit = E["Apid"][e] == op["player_id"].to_numpy()[:, None]
    rs[hit.any(1)] = np.argmax(hit, 1)[hit.any(1)]
    gk = set().union(*(gk_ids(m) for m in op["match_id"].unique()))
    half = {m: load_match(m)["pitch_length"] / 2 for m in op["match_id"].unique()}
    Mres = v4_motion_resid()
    with open(CACHE / "step4_models_v3.pkl", "rb") as fh:
        m3 = pickle.load(fh)
    with open(CACHE / "step4_models3.pkl", "rb") as fh:
        m2 = pickle.load(fh)
    p3 = pd.read_parquet(CACHE / "step4_v3_pred_succ_iii.parquet", columns=["opt_row", "V3", "V2"]).set_index("opt_row")
    fsel = sorted(op["fold"].unique()) if FOLD_ARG == "all" else [int(x) for x in FOLD_ARG.split(",")]
    fall = list(BASE) + EXTRA3 + [f"{a}_{r:g}" for r in V3F_RGRID for a in ("press_n", "n_def_cone")]
    for k in fsel:
        t0 = time.perf_counter()
        rng = np.random.default_rng(P.STEP4_SEED.value + 4000 + k)
        with open(CACHE / f"step4_motion_model_f{k}.pkl", "rb") as fh:
            mods = pickle.load(fh)
        tr = Mres[(Mres["fold"] != k).to_numpy()].reset_index(drop=True)
        sm = v4_scale_fit(tr, cfg["scale"])
        ztr = tr[V4_RCOLS].to_numpy(float) / v4_scale_pred(sm, tr)
        pool = {r: ztr[tr["role"].to_numpy() == r] for r in ROLE.values()}
        pid_ = tr.groupby(KEY).ngroup().to_numpy()
        npass = pid_.max() + 1
        Zd = {}
        for side, flag in (("A", True), ("D", False)):
            m_ = (tr["is_attacker"].astype(bool) == flag).to_numpy() & (tr["slot"].to_numpy() < V4_NS)
            Zs = np.full((npass, V4_NS, len(MT)), np.nan)
            Zs[pid_[m_], tr["slot"].to_numpy()[m_]] = ztr[m_]
            Zd[side] = Zs
        r = np.flatnonzero((op["fold"] == k).to_numpy())
        if n:
            r = r[np.isin(op.loc[r, "match_id"].to_numpy(), op.loc[r, "match_id"].unique()[:1])]
        nr = len(r)
        er, rr = e[r], rs[r]
        dest = op.loc[r, ["dest_x_v2", "dest_y_v2"]].to_numpy(float)
        T = op.loc[r, "dest_T_v2"].to_numpy(float)
        lof = (op.loc[r, "traj"] == "lofted").to_numpy(float)
        b0 = op.loc[r, ["ball_x", "ball_y"]].to_numpy(float)
        hv = op.loc[r, "match_id"].map(half).to_numpy(float)
        pp = {s_: v4_side_prep(E, s_, er, rr, dest, T, lof, b0, gk, mods, sm) for s_ in ("A", "D")}
        log(f"v4states fold {k}: {nr} options, mean motion + scale in {time.perf_counter() - t0:.0f} s")
        ok = np.flatnonzero(rr >= 0)
        cols3 = m3[k]["cols"]
        chm = op.loc[r, "is_receiver"].astype(bool).to_numpy()
        sub = np.sort(rng.choice(nr, min(P.STEP4_V3_IMP_SUB.value, nr), replace=False))
        V3d, V2d = np.full((nr, V4_KMAX), np.nan, np.float32), np.full((nr, V4_KMAX), np.nan, np.float32)
        ch_f, sub_f = [], []
        nfb = {"A": 0, "D": 0}
        for kk in range(-1, V4_KMAX):
            donor = rng.integers(npass, size=nr)
            X = {}
            for s_ in ("A", "D"):
                q = pp[s_]
                if kk < 0:
                    z = np.zeros_like(q["mu"])
                else:
                    z = np.full_like(q["mu"], np.nan)
                    if cfg["joint"]:
                        z = Zd[s_][donor[q["ii"]], np.minimum(q["slot"], V4_NS - 1)]
                        z[q["slot"] >= V4_NS] = np.nan
                    miss = ~np.isfinite(z).all(1)
                    nfb[s_] += int(miss.sum())
                    for ro in np.unique(q["role"][miss]):
                        w = np.flatnonzero(miss & (q["role"] == ro))
                        z[w] = pool[ro][rng.integers(len(pool[ro]), size=len(w))]
                X[s_] = v4_apply(q, z)
            A3 = X["A"]
            A3[ok, rr[ok], 0], A3[ok, rr[ok], 1] = dest[ok, 0], dest[ok, 1]
            F = features3(dest.astype(np.float32), A3, X["D"], rr, hv)
            v3_, v2_ = m3[k]["model"].predict(F[cols3].to_numpy()), m2[k]["model"].predict(F[list(BASE)].to_numpy())
            if kk < 0:
                ref = p3.loc[op.loc[r, "opt_row"].to_numpy()]
                chk = {"fold": k, "max_abs_dV3_zero_vs_v3": float(np.nanmax(np.abs(v3_ - ref["V3"].to_numpy()))),
                       "max_abs_dV2_zero_vs_v3": float(np.nanmax(np.abs(v2_ - ref["V2"].to_numpy())))}
                log(f"  zero-residual check {chk}")
                continue
            V3d[:, kk], V2d[:, kk] = v3_, v2_
            fc = F.loc[chm, fall].copy()
            fc.insert(0, "opt_row", op.loc[r, "opt_row"].to_numpy()[chm])
            fc["draw"] = kk
            ch_f.append(fc)
            if kk < P.STEP4_V4_SUB_DRAWS.value:
                fs = F.iloc[sub][fall].copy()
                fs.insert(0, "opt_row", op.loc[r, "opt_row"].to_numpy()[sub])
                fs["draw"] = kk
                sub_f.append(fs)
            if kk in (0, 7, 31):
                log(f"  draw {kk} ({time.perf_counter() - t0:.0f} s)")
        chk["n_players"] = int(len(pp["A"]["mu"]) + len(pp["D"]["mu"]))
        chk["fallback_share"] = (nfb["A"] + nfb["D"]) / max(1, V4_KMAX * chk["n_players"])
        chk["joint"], chk["scale"] = cfg["joint"], cfg["scale"]
        np.savez(CACHE / f"step4_v4_draws_f{k}{SFX}.npz", opt_row=op.loc[r, "opt_row"].to_numpy(), V3=V3d, V2=V2d)
        pd.concat(ch_f, ignore_index=True).to_parquet(CACHE / f"step4_v4_chfeat_f{k}{SFX}.parquet", index=False)
        pd.concat(sub_f, ignore_index=True).to_parquet(CACHE / f"step4_v4_subfeat_f{k}{SFX}.parquet", index=False)
        chk["seconds"] = time.perf_counter() - t0
        pd.DataFrame([chk]).to_csv(OUTPUT_DIR / f"step4_v4_states_check_f{k}{SFX}.csv", index=False)
        log(f"v4states fold {k}: done in {chk['seconds']:.0f} s (fallback share {chk['fallback_share']:.4f})")
        gc.collect()


def boot_counts(mids):
    b = Boot(mids)
    pos = {m: i for i, m in enumerate(b.u)}
    inv = np.array([pos[m] for m in np.asarray(mids)])
    C = np.zeros((len(b.draws), len(b.u)))
    for i, d in enumerate(b.draws):
        np.add.at(C[i], [pos[m] for m in d], 1)
    return inv, C


def mom_sd(inv, C, x):
    """SD (ddof 0) on the full sample and on every bootstrap draw, from per-match moments."""
    ok = np.isfinite(x)
    nu = C.shape[1]
    S = np.stack([np.bincount(inv[ok], minlength=nu), np.bincount(inv[ok], x[ok], nu),
                  np.bincount(inv[ok], x[ok] ** 2, nu)], 1)
    full = S.sum(0)
    Bm = C @ S
    f = lambda s: np.sqrt(np.maximum(s[..., 2] / s[..., 0] - (s[..., 1] / s[..., 0]) ** 2, 0))  # noqa: E731
    return f(full), f(Bm)


def mom_slope(inv, C, y, Z, x):
    """OLS slope of y on x controlling for Z (with intercept), full sample and bootstrap draws, from per-match moments."""
    X = np.column_stack([np.ones(len(y)), Z, x])
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    nu = C.shape[1]
    XX = np.zeros((nu, 3, 3))
    Xy = np.zeros((nu, 3))
    np.add.at(XX, inv[ok], X[ok][:, :, None] * X[ok][:, None, :])
    np.add.at(Xy, inv[ok], X[ok] * y[ok][:, None])
    full = np.linalg.solve(XX.sum(0), Xy.sum(0))[2]
    bb = np.linalg.solve(np.einsum("bm,mij->bij", C, XX), np.einsum("bm,mi->bi", C, Xy)[..., None])[:, 2, 0]
    return full, bb


def pci(full, bb):
    a = (1 - P.STEP4_CI_LEVEL.value) / 2
    lo, hi = np.nanquantile(bb, [a, 1 - a])
    return full, lo, hi


def stage_v4report(n):
    t_rep = time.perf_counter()
    from sklearn.neighbors import NearestNeighbors
    tabs = {}
    cfg = json.load(open(CACHE / "step4_v4_scale.json"))
    op = pd.read_parquet(CACHE / "step4_hyp3_options.parquet")
    op["opt_row"] = np.arange(len(op))
    v3o = pd.read_parquet(CACHE / "step4_v3_option_values.parquet")
    op = op.merge(v3o.drop(columns=["is_receiver", "dest_x_v2", "dest_y_v2"]), on=KEYS3, how="left", validate="one_to_one")
    ov = pd.read_parquet(CACHE / "step4_option_values.parquet", columns=KEYS3 + ["Zsmooth_succ_v2"])
    op = op.merge(ov, on=KEYS3, how="left")
    f3s = pd.read_parquet(CACHE / "step4_fit3_iii_succ.parquet")
    op = op.merge(f3s[KEYS3 + ["Zgrid"]].rename(columns={"Zgrid": "Zgrid_succ_v2"}), on=KEYS3, how="left")
    # ---- draws
    dr = [np.load(f_) for f_ in sorted(CACHE.glob("step4_v4_draws_f[0-9].npz"))]
    orow = np.concatenate([d["opt_row"] for d in dr])
    V3d, V2d = np.concatenate([d["V3"] for d in dr]), np.concatenate([d["V2"] for d in dr])
    assert len(np.unique(orow)) == len(orow) == len(op), (len(orow), len(op))
    srt = np.argsort(orow)
    V3d, V2d = V3d[srt].astype(float), V2d[srt].astype(float)
    sc_ = pd.concat([pd.read_csv(f_) for f_ in sorted(OUTPUT_DIR.glob("step4_v4_states_check_f[0-9].csv"))])
    tabs["checks"] = sc_
    # ---- K rule
    EK = V3d.mean(1)
    sd_b = np.std(EK)
    wp = pd.Series(EK).groupby([op["match_id"].to_numpy(), op["event_id"].to_numpy()]).transform("std").to_numpy()
    sd_w = float(np.nanmean(wp))
    kr = []
    for K in V4_KG[:-1]:
        for nm, Vd in (("V4 (V3 model)", V3d), ("V4 (V2 model, BASE)", V2d)):
            dK = np.mean(np.abs(Vd[:, :K].mean(1) - Vd[:, :2 * K].mean(1)))
            sb = np.std(Vd.mean(1))
            kr.append({"model": nm, "K": K, "2K": 2 * K, "mean_abs_dE": dK, "sd_between_option": sb,
                       "ratio_between": dK / sb, "sd_within_pass": sd_w if nm.startswith("V4 (V3") else np.nan,
                       "ratio_within": dK / sd_w if nm.startswith("V4 (V3") else np.nan,
                       "pass_rule": dK < P.STEP4_V4_K_TOL.value * sb, **qtails(np.abs(Vd[:, :K].mean(1) - Vd[:, :2 * K].mean(1)), "absdE")})
    KR = pd.DataFrame(kr)
    tabs["K"] = KR
    m_ = KR[(KR["model"] == "V4 (V3 model)") & KR["pass_rule"]]
    K_star = int(m_["K"].min()) if len(m_) else -1
    K_used = V4_KMAX  # all draws are kept; K* (rule) is reported, K_used >= 2 K* is required below
    assert K_star < 0 or 2 * K_star <= K_used
    op["V_success_v4"] = EK
    op["V_success_v4_se"] = V3d.std(1, ddof=1) / np.sqrt(V4_KMAX)
    op["V_success_v4_sd_draws"] = V3d.std(1, ddof=1)
    op["V_success_v4_v2feat"] = V2d.mean(1)
    op["K_used"], op["K_star"] = K_used, K_star
    tl = []
    for nm, x in (("MC SE of V4", op["V_success_v4_se"]), ("SD over draws of V", op["V_success_v4_sd_draws"]),
                  ("V4 - V3 (mean state)", op["V_success_v4"] - op["V_success_v3"]),
                  ("|V4 - V3 (mean state)|", (op["V_success_v4"] - op["V_success_v3"]).abs()),
                  ("V4 (V2 model) - V2 iii", op["V_success_v4_v2feat"] - op["V_success_iii"])):
        x = x.to_numpy(float)
        tl.append({"quantity": nm, "mean": np.nanmean(x), **qtails(x, "q")})
    tabs["tails"] = pd.DataFrame(tl)
    log("v4report: K done")
    # ---- executed-pass set (same as v3 B)
    R3 = pd.read_parquet(CACHE / "step4_v3_real.parquet")
    lrn = pd.read_csv(OUTPUT_DIR / "step4_v3_learned.csv")
    r_mode = float(lrn["press_r"].mode().iloc[0])
    ps1 = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=["match_id", "event_id", "player_targeted_id", "pass_outcome"])
    recs = pd.read_parquet(CACHE / "step2c_receptions.parquet").merge(ps1, on=KEY, how="left")
    R3["rec_row"] = np.arange(len(R3))
    st = R3[["match_id", "frame", "player_id", "rec_row"]].rename(columns={"player_id": "player_targeted_id", "frame": "rec_frame"})
    rj = recs.merge(st, on=["match_id", "rec_frame", "player_targeted_id"], how="inner")
    cc = op[op["is_receiver"].astype(bool)].merge(rj[KEY + ["rec_ok", "pass_outcome", "rec_row"]], on=KEY, how="inner")
    cc = cc[(cc["pass_outcome"] == "successful") & cc["rec_ok"].astype(bool)].reset_index(drop=True)
    RR = R3.iloc[cc["rec_row"].to_numpy()].reset_index(drop=True)
    p3 = pd.read_parquet(CACHE / "step4_v3_pred_succ_iii.parquet").set_index("opt_row")
    HH = p3.loc[cc["opt_row"].to_numpy()].reset_index()
    ok = RR["y"].notna().to_numpy() & RR["V"].notna().to_numpy() & RR["V3"].notna().to_numpy() & HH["V3"].notna().to_numpy()
    cc, RR, HH = cc[ok].reset_index(drop=True), RR[ok].reset_index(drop=True), HH[ok].reset_index(drop=True)
    inv, C = boot_counts(cc["match_id"].to_numpy())
    bC = Boot(cc["match_id"])
    E_ = RR["y"].to_numpy(float)
    V2h, V3h, V4h = (cc[c].to_numpy(float) for c in ("V_success_iii", "V_success_v3", "V_success_v4"))
    V4h2 = cc["V_success_v4_v2feat"].to_numpy(float)
    Zs, Zg, Zr = cc["Zsmooth_succ_v2"].to_numpy(float), cc["Zgrid_succ_v2"].to_numpy(float), RR["Zsmooth"].to_numpy(float)
    V2r, V3r = RR["V"].to_numpy(float), RR["V3"].to_numpy(float)
    # draw-level features of the chosen options
    CF = pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob("step4_v4_chfeat_f[0-9].parquet"))], ignore_index=True)
    pos = pd.Series(np.arange(len(cc)), index=cc["opt_row"].to_numpy())
    CF = CF[CF["opt_row"].isin(pos.index)].reset_index(drop=True)
    cpos = pos.loc[CF["opt_row"].to_numpy()].to_numpy()
    Vk = V3d[CF["opt_row"].to_numpy(), CF["draw"].to_numpy()]
    Vk2 = V2d[CF["opt_row"].to_numpy(), CF["draw"].to_numpy()]
    log(f"v4report: executed set {len(cc)} passes, {len(CF)} draw states")
    # ---- M1 SD ratios
    fcols = list(BASE) + EXTRA3 + [f"press_n_{r_mode:g}", f"n_def_cone_{r_mode:g}"]
    m1 = []
    for c in fcols:
        xr_, x3_, x4_ = RR[c].to_numpy(float), HH[c].to_numpy(float), CF[c].to_numpy(float)
        sr, srb = mom_sd(inv, C, xr_)
        s3, s3b = mom_sd(inv, C, x3_)
        s4, s4b = mom_sd(inv[cpos], C, x4_)
        r4 = pci(s4 / sr, s4b / srb)
        r3_ = pci(s3 / sr, s3b / srb)
        dl = pci(abs(np.log(s4 / sr)) - abs(np.log(s3 / sr)), np.abs(np.log(s4b / srb)) - np.abs(np.log(s3b / srb)))
        m1.append({"feature": c, "sd_real": sr, "sd_hyp_v3": s3, "sd_hyp_v4": s4, "ratio_v3": r3_[0], "ratio_v4": r4[0],
                   "v4_lo": r4[1], "v4_hi": r4[2], "d_abslog_v4_v3": dl[0], "d_lo": dl[1], "d_hi": dl[2],
                   "towards_1": dl[2] < 0, "spearman_draw0_real": spearman(x4_[CF["draw"].to_numpy() == 0],
                                                                           xr_[cpos[CF["draw"].to_numpy() == 0]])})
    for nm, vr, vh, vk, vi in (("V3 - zone (v4: E[V])", V3r - Zr, V4h - Zs, None, None),
                               ("V3 - zone (v4: draw-level V_k)", V3r - Zr, None, Vk - Zs[cpos], cpos)):
        sr, srb = mom_sd(inv, C, vr)
        s4, s4b = (mom_sd(inv, C, vh) if vh is not None else mom_sd(inv[vi], C, vk))
        r4 = pci(s4 / sr, s4b / srb)
        m1.append({"feature": nm, "sd_real": sr, "sd_hyp_v4": s4, "ratio_v4": r4[0], "v4_lo": r4[1], "v4_hi": r4[2]})
    tabs["M1"] = pd.DataFrame(m1)
    log("v4report: M1 done")
    # ---- B1 / c2
    b_rows = []
    for nm, Vh in (("V4", V4h), ("V4 (V2 model, sens.)", V4h2)):
        t = ci3(bC, lambda i: np.mean(np.abs(Vh[i] - E_[i]) - np.abs(V2h[i] - E_[i])))
        b_rows.append({"criterion": f"B1 {nm}_hyp vs V2_iii_hyp: mean(|V4-EPV| - |V2-EPV|)", "n": len(cc), "est": t[0],
                       "lo": t[1], "hi": t[2], "pass": t[2] < 0 if nm == "V4" else np.nan})
    t = ci3(bC, lambda i: np.mean(np.abs(V4h[i] - E_[i]) - np.abs(V3h[i] - E_[i])))
    b_rows.append({"criterion": "B1 ref: V4_hyp vs V3_hyp (descriptive)", "n": len(cc), "est": t[0], "lo": t[1], "hi": t[2], "pass": np.nan})
    for zn, Z in (("Zgrid", Zg), ("Zsmooth", Zs)):
        t = ci3(bC, lambda i: np.mean(np.abs(V4h[i] - E_[i]) - np.abs(Z[i] - E_[i])))
        b_rows.append({"criterion": f"B1 c2 V4 vs {zn}", "n": len(cc), "est": t[0], "lo": t[1], "hi": t[2], "pass": t[2] < 0})
    # ---- B2
    pm = pd.read_parquet(CACHE / "step4_fit3_real.parquet", columns=["match_id", "event_id", "pass_reception_epv_for",
                                                                    "pass_reception_epv_against"]).drop_duplicates(KEY)
    ex_p = op[op["is_receiver"].astype(bool)].merge(pm, on=KEY, how="left")
    ex_p["sc_net"] = ex_p["pass_reception_epv_for"] - ex_p["pass_reception_epv_against"]
    q = ex_p[ex_p["sc_net"].notna() & ex_p["V_success_v4"].notna()].reset_index(drop=True)
    bq = Boot(q["match_id"])
    zz, sn = q["Zsmooth_succ_v2"].to_numpy(float), q["sc_net"].to_numpy(float)
    for nm, col in (("V4", "V_success_v4"), ("V3 (ref)", "V_success_v3"), ("V4 (V2 model, sens.)", "V_success_v4_v2feat")):
        a_ = q[col].to_numpy(float)
        t = ci3(bq, lambda i: spearman(a_[i], sn[i]) - spearman(zz[i], sn[i]))
        b_rows.append({"criterion": f"B2 Spearman({nm}_success, SC reception net) - Spearman(Zsmooth, same)", "n": len(q),
                       "est": t[0], "lo": t[1], "hi": t[2], "pass": t[1] > 0 if nm == "V4" else np.nan,
                       "detail": f"{spearman(a_, sn):.4f} vs {spearman(zz, sn):.4f}"})
    log("v4report: B1/B2 done")
    # ---- B3 slopes (per-match moments bootstrap == row bootstrap of OLS)
    lnr, ln3 = np.log1p(RR["nn_def_d"].to_numpy(float)), np.log1p(HH["nn_def_d"].to_numpy(float))
    lnk = np.log1p(CF["nn_def_d"].to_numpy(float))
    ln4 = np.bincount(cpos, lnk, len(cc)) / np.bincount(cpos, minlength=len(cc))
    pr_, p3_ = RR[f"press_n_{r_mode:g}"].to_numpy(float), HH[f"press_n_{r_mode:g}"].to_numpy(float)
    pk = CF[f"press_n_{r_mode:g}"].to_numpy(float)
    p4 = np.bincount(cpos, pk, len(cc)) / np.bincount(cpos, minlength=len(cc))
    sl, slope_b = [], {}
    for feat, xr, x3, x4, xk in (("log1p(nn_def_d)", lnr, ln3, ln4, lnk), (f"press_n (r={r_mode:g} m)", pr_, p3_, p4, pk)):
        ent = {"EPV real": (inv, E_, Zr, xr), "V2 real": (inv, V2r, Zr, xr), "V3 real": (inv, V3r, Zr, xr),
               "V2 iii hyp": (inv, V2h, Zs, x3), "V3 hyp (v3)": (inv, V3h, Zs, x3), "V4 hyp E[V]": (inv, V4h, Zs, x4),
               "V4 hyp draw-level": (inv[cpos], Vk, Zs[cpos], xk), "V4 (V2 model) hyp E[V]": (inv, V4h2, Zs, x4),
               "V4 (V2 model) draw-level": (inv[cpos], Vk2, Zs[cpos], xk)}
        for w, (iv, y, Z, x) in ent.items():
            f_, b_ = mom_slope(iv, C, y, Z, x)
            slope_b[(feat, w)] = (f_, b_)
            t = pci(f_, b_)
            sl.append({"feature": feat, "what": w, "slope": t[0], "lo": t[1], "hi": t[2]})
        for num, den in (("V2 iii hyp", "V2 real"), ("V3 hyp (v3)", "V3 real"), ("V4 hyp E[V]", "V3 real"),
                         ("V4 hyp draw-level", "V3 real"), ("V4 (V2 model) hyp E[V]", "V2 real"),
                         ("V4 (V2 model) draw-level", "V2 real")):
            (fn, bn), (fd, bd) = slope_b[(feat, num)], slope_b[(feat, den)]
            t = pci(fn / fd, bn / bd)
            sl.append({"feature": feat, "what": f"ratio {num} / {den}", "slope": t[0], "lo": t[1], "hi": t[2],
                       "ci_contains_1": t[1] <= 1 <= t[2]})
    tabs["B3_slopes"] = pd.DataFrame(sl)
    g = lambda w: slope_b[("log1p(nn_def_d)", w)]  # noqa: E731
    lr = lambda a, b: (abs(np.log(abs(g(a)[0] / g(b)[0]))), np.abs(np.log(np.abs(g(a)[1] / g(b)[1]))))  # noqa: E731
    l4, l3, l2 = lr("V4 hyp E[V]", "V3 real"), lr("V3 hyp (v3)", "V3 real"), lr("V2 iii hyp", "V2 real")
    rt4 = pci(g("V4 hyp E[V]")[0] / g("V3 real")[0], g("V4 hyp E[V]")[1] / g("V3 real")[1])
    t_v3 = pci(l4[0] - l3[0], l4[1] - l3[1])
    t_v2 = pci(l4[0] - l2[0], l4[1] - l2[1])
    b_rows.append({"criterion": "B3 |log slope ratio| V4 - V3 (log1p nn_def_d)", "n": len(cc), "est": t_v3[0], "lo": t_v3[1],
                   "hi": t_v3[2], "pass": bool(rt4[1] <= 1 <= rt4[2]) or t_v3[2] < 0,
                   "detail": f"V4 ratio {rt4[0]:.3f} [{rt4[1]:.3f}; {rt4[2]:.3f}]"})
    b_rows.append({"criterion": "B3 ref: |log slope ratio| V4 - V2 iii (descriptive)", "n": len(cc), "est": t_v2[0],
                   "lo": t_v2[1], "hi": t_v2[2], "pass": np.nan})
    log("v4report: B3 done")
    # ---- B4 off-support (v4 draw states in the V3 space vs the v2 iii mean state in the BASE space, paired options)
    with open(CACHE / "step4_models_v3.pkl", "rb") as fh:
        m3 = pickle.load(fh)
    SF = pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob("step4_v4_subfeat_f[0-9].parquet"))], ignore_index=True)
    SF["fold"] = op["fold"].to_numpy()[SF["opt_row"].to_numpy()]
    nn_rows = []
    for k in sorted(m3):
        trr = np.flatnonzero(((R3["fold"] != k) & R3["state_ok"] & R3["y"].notna()).to_numpy())
        ter = np.flatnonzero(((R3["fold"] == k) & R3["state_ok"] & R3["y"].notna()).to_numpy())
        s_ = SF[SF["fold"] == k]
        ind = {}
        for sp_name, cols, Xq in (("v2", list(BASE), p3.loc[np.unique(s_["opt_row"])][list(BASE)]),
                                  ("v4", m3[k]["cols"], s_[m3[k]["cols"]])):
            Xt = R3.iloc[trr][cols].to_numpy(float)
            mu_, sd_ = np.nanmean(Xt, 0), np.nanstd(Xt, 0) + 1e-9
            z = lambda X: np.nan_to_num((X - mu_) / sd_)  # noqa: E731
            nnm = NearestNeighbors(n_neighbors=1).fit(z(Xt))
            q95 = np.quantile(nnm.kneighbors(z(R3.iloc[ter][cols].to_numpy(float)))[0][:, 0], P.STEP4_NN_Q.value)
            ind[sp_name] = (nnm.kneighbors(z(Xq.to_numpy(float)))[0][:, 0] > q95).astype(float)
        o4 = pd.Series(ind["v4"]).groupby(s_["opt_row"].to_numpy()).mean()
        uo = np.unique(s_["opt_row"])
        nn_rows.append(pd.DataFrame({"opt_row": uo, "match_id": op.loc[uo, "match_id"].to_numpy(),
                                     "off_v2": ind["v2"], "off_v4": o4.loc[uo].to_numpy()}))
    NN = pd.concat(nn_rows, ignore_index=True)
    bN = Boot(NN["match_id"])
    o2_, o4_ = NN["off_v2"].to_numpy(), NN["off_v4"].to_numpy()
    t = ci3(bN, lambda i: np.mean(o4_[i]) - np.mean(o2_[i]))
    b_rows.append({"criterion": "B4 off-support share (success) V4 draws in V3 space - V2 iii in BASE space", "n": len(NN),
                   "est": t[0], "lo": t[1], "hi": t[2], "pass": t[1] <= 0,
                   "detail": f"v4 {o4_.mean():.4f} vs v2 {o2_.mean():.4f} (expected {1 - P.STEP4_NN_Q.value:.2f})"})
    # ---- B5: unchanged V model on real states -> v3 result
    b3 = pd.read_csv(OUTPUT_DIR / "step4_v3_B.csv")
    for _, r_ in b3[b3["criterion"].str.startswith("B5")].iterrows():
        b_rows.append({**r_.to_dict(), "criterion": r_["criterion"].replace("V3", "V (v3 model)") + " [from v3]"})
    B = pd.DataFrame(b_rows)
    tabs["B"] = B
    pc = B.loc[B["criterion"].str.match(r"B[1-5]") & ~B["criterion"].str.contains("ref"), "pass"].dropna()
    bpass = bool(pc.map(lambda v: str(v) == "True").all())
    log(f"v4report: B done, accepted {bpass}")
    # ---- option cache + step 5 EV
    op["V_success_v4_accepted"] = bpass
    keep = KEYS3 + ["is_receiver", "dest_x_v2", "dest_y_v2", "V_success_v4", "V_success_v4_se", "V_success_v4_sd_draws",
                    "K_used", "K_star", "V_success_v4_v2feat", "V_success_v4_accepted", "V_success_v3", "V_success_iii",
                    "V_loss_iii", "V_loss_loc", "V_feas", "V_feas_v3", "feas_x", "feas_y"]
    op[keep].to_parquet(CACHE / "step4_v4_option_values.parquet", index=False)
    s5 = pd.read_parquet(CACHE / "step5v3_option_outputs.parquet", columns=KEYS3 + [
        "is_receiver", "dist", "p", "f", "is_option", "EV_iii"]).rename(columns={"p": "p5"})
    s5 = s5.merge(op[KEYS3 + ["V_success_v4", "V_success_iii", "V_loss_iii", "V_loss_loc", "V_feas"]], on=KEYS3, how="left")
    f_ = s5["f"].to_numpy(float)
    e1 = np.nanmax(np.abs(s5["EV_iii"] - (s5["p5"] * s5["V_success_iii"] + (1 - s5["p5"]) * s5["V_loss_iii"])))
    e2 = np.nanmax(np.abs(s5["EV_iii"] - (f_ * s5["p5"] * s5["V_success_iii"] + (1 - f_ * s5["p5"]) * s5["V_loss_iii"])))
    popt = s5["p5"].to_numpy(float) if e1 <= e2 else f_ * s5["p5"].to_numpy(float)
    ps_ = np.clip(np.where(f_ > 0, popt / np.where(f_ > 0, f_, 1), s5["p5"].to_numpy(float)), 0, 1)
    s5["p_step3"] = ps_
    ev = lambda vs: f_ * ps_ * s5[vs] + f_ * (1 - ps_) * s5["V_loss_iii"] + (1 - f_) * s5["V_feas"]  # noqa: E731
    s5["EV_v4s"], s5["EV_v2s"] = ev("V_success_v4"), ev("V_success_iii")
    s5["EV_v3L3"] = f_ * ps_ * s5["V_success_iii"] + f_ * (1 - ps_) * s5["V_loss_loc"] + (1 - f_) * s5["V_feas"]
    s5["EV"] = s5["EV_v4s"] if bpass else s5["EV_v2s"]
    s5["V_s_source"] = "v4" if bpass else "v2_iii"
    s5[KEYS3 + ["is_receiver", "is_option", "dist", "f", "p_step3", "EV", "V_s_source", "EV_v4s", "EV_v2s", "EV_v3L3"]].to_parquet(
        CACHE / "step4_v4_step5_ev.parquet", index=False)
    thr = float(np.quantile(f_[s5["is_receiver"].astype(bool).to_numpy() & np.isfinite(f_)], 0.05))
    opts = s5[s5["is_option"].astype(bool)].copy()
    best = {}
    for c in ("EV_v4s", "EV_v2s", "EV_v3L3"):
        o_ = opts[opts[c].notna()]
        best[c] = o_.loc[o_.groupby(KEY)[c].idxmax()].reset_index(drop=True)
    ev_rows = []
    for c, bb in best.items():
        bE = Boot(bb["match_id"])
        lf = (bb["f"] < thr).to_numpy(float)
        t = ci3(bE, lambda i: np.mean(lf[i]))
        ev_rows.append({"EV version": c, "n passes": len(bb), "share best f < thr": t[0], "lo": t[1], "hi": t[2],
                        **qtails(bb["dist"], "best_dist"),
                        "share best changed vs EV_v2s": float((bb.merge(best["EV_v2s"][KEY + ["player_id"]], on=KEY,
                                                                        suffixes=("", "_r")).eval("player_id != player_id_r")).mean()),
                        "share best = chosen": float(bb["is_receiver"].astype(bool).mean())})
    tabs["EV"] = pd.DataFrame(ev_rows)
    # ---- csv, constants, md
    for k_, t_ in tabs.items():
        t_.to_csv(OUTPUT_DIR / f"step4_v4_{k_}.csv", index=False)
    crow = [{"name": nm, "value": str(getattr(P, nm).value), "tag": getattr(P, nm).tag, "why": getattr(P, nm).why}
            for nm in dir(P) if nm.startswith("STEP4_V4_")]
    crow += [{"name": "learned: scale model (M0 choice)", "value": cfg["scale"], "tag": "LEARNED", "why": "step4_v4_M0_choice.csv"},
             {"name": "learned: joint donor sampling", "value": str(cfg["joint"]), "tag": "LEARNED", "why": "step4_v4_xcorr.csv"},
             {"name": "numeric: K* (K rule)", "value": str(K_star), "tag": "NUMERIC", "why": "step4_v4_K.csv"},
             {"name": "numeric: K used", "value": str(K_used), "tag": "NUMERIC", "why": "step4_v4_K.csv"},
             {"name": "learned: low-f threshold (q0.05 of chosen f)", "value": f"{thr:.4f}", "tag": "LEARNED", "why": "EV table"}]
    pd.DataFrame(crow).to_csv(OUTPUT_DIR / "step4_v4_constants.csv", index=False)
    M0c = pd.read_csv(OUTPUT_DIR / "step4_v4_M0_choice.csv")
    M0 = pd.read_csv(OUTPUT_DIR / "step4_v4_M0.csv")
    M0p = M0[(M0["cand"] == cfg["scale"]) & (M0["stratum"] == "all")].pivot_table(index=["role", "target"], columns="level", values="coverage").reset_index()
    M0p.columns = [str(c) for c in M0p.columns]
    XR = pd.read_csv(OUTPUT_DIR / "step4_v4_xcorr.csv")
    md = (OUTPUT_DIR / "step4_value.md").read_text(encoding="utf-8")
    a, b = "<!-- V4 RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage v4report -->", "<!-- V4 END -->"
    i, j = md.index(a) + len(a), md.index(b)
    L = [f"\n\n_v4 results generated {time.strftime('%Y-%m-%d %H:%M')}. Every number below is [MEASURED] from "
         f"`outputs/step4_v4_*.csv`; option cache `outputs/cache/step4_v4_option_values.parquet`, step 5 EV "
         f"`outputs/cache/step4_v4_step5_ev.parquet`._\n",
         "### v4.1 Checks (zero-residual draw reproduces v3; fallback share of the joint draw)\n", md_table(tabs["checks"], d=4),
         f"\n### v4.2 (M0) predictive coverage, OOF\n\nMean |coverage − nominal| per candidate:\n", md_table(M0c, d=4),
         f"\nChosen: **{cfg['scale']}**. Coverage of the chosen candidate per role and target (held-out folds pooled):\n",
         md_table(M0p, d=3),
         "\nConditional coverage (role pooled), every candidate, by stratum:\n",
         md_table(M0.assign(cw=M0["coverage"] * M0["n"]).groupby(["cand", "stratum", "level"])[["n", "cw"]].sum()
                  .assign(coverage=lambda d: d["cw"] / d["n"]).drop(columns="cw").reset_index()
                  .pivot_table(index=["cand", "stratum"], columns="level", values="coverage").reset_index()
                  .rename(columns=str), d=3),
         f"\n### v4.3 Cross-player residual dependence\n\nNegligible (all receiver × nearest-defender CIs within ±"
         f"{P.STEP4_V4_XCORR_TOL.value}): **{cfg['cross_negligible']}** → sampling = "
         f"**{'joint donor pass' if cfg['joint'] else 'independent per player'}**.\n", md_table(XR, d=3),
         "\n### v4.4 K check\n", md_table(KR, d=4), f"\nK* = {K_star}; K used = {K_used}.\n",
         "\nTails:\n", md_table(tabs["tails"], d=4),
         "\n### v4.5 (M1) SD ratio hypothetical / real, same executed passes\n", md_table(tabs["M1"], d=4),
         "\n### v4.6 B3 slopes (control: smooth zone value)\n", md_table(tabs["B3_slopes"], d=5),
         "\n### v4.7 B criteria\n", md_table(B, d=6), f"\nv4 accepted (B1–B5 all pass): **{bpass}**.\n",
         f"\n### v4.8 Step 5 EV (EV = f·p·V_s + f·(1−p)·V_loss_dest + (1−f)·V_feas; V_s = "
         f"{'v4' if bpass else 'v2 (iii)'}; low-f threshold {thr:.4f})\n", md_table(tabs["EV"], d=4),
         f"\n\n_v4report runtime {time.perf_counter() - t_rep:.0f} s._\n"]
    (OUTPUT_DIR / "step4_value.md").write_text(md[:i] + "\n".join(L) + "\n" + md[j:], encoding="utf-8")
    log("v4report: done")


# ================================================================================================ pressure test (PT)
# Criteria written before any number: outputs/step4_value.md, section "Pressure test (PT)", PT.0.
def pt_nearest(ball, D):
    dd = np.hypot(D[..., 0] - ball[:, None, 0], D[..., 1] - ball[:, None, 1])
    return np.argmin(np.where(np.isnan(dd), np.inf, dd), 1)


def pt_move_nearest(ball, D, delta):
    """Move ONLY the defender nearest to `ball` radially (offset x exp(delta)); his velocity is kept."""
    j = pt_nearest(ball, D)
    ii = np.arange(len(D))
    D2 = D.copy()
    f = np.float32(np.exp(delta))
    for c in (0, 1):
        D2[ii, j, c] = ball[:, c] + (D[ii, j, c] - ball[:, c]) * f
    return D2, j


def pt_eval(ball, A, D, carr, hv, fold, m2, m3, deltas):
    """V2 (v2 model on BASE) and V3 (v3 model on features3) of each state and of each perturbed state."""
    ball = np.asarray(ball, np.float32)
    n, G = len(ball), len(deltas)
    fold = np.asarray(fold, int)

    def pred(F):
        v2, v3 = np.full(n, np.nan), np.full(n, np.nan)
        for k in np.unique(fold):
            r = fold == k
            v3[r] = m3[k]["model"].predict(F.loc[r, m3[k]["cols"]].to_numpy())
            v2[r] = m2[k]["model"].predict(F.loc[r, list(BASE)].to_numpy())
        return v2, v3
    F0 = features3(ball, A, D, carr, hv)
    out = {k_: np.full((n, G), np.nan) for k_ in ("dV2", "dV3", "dx")}
    out["chg"] = np.zeros((n, G))
    out["V2_0"], out["V3_0"] = pred(F0)
    out["x0"] = np.log1p(F0["nn_def_d"].to_numpy(float))
    j0 = pt_nearest(ball, D)
    for g, dl in enumerate(deltas):
        D2, _ = pt_move_nearest(ball, D, dl)
        F = features3(ball, A, D2, carr, hv)
        v2, v3 = pred(F)
        out["dV2"][:, g], out["dV3"][:, g] = v2 - out["V2_0"], v3 - out["V3_0"]
        out["dx"][:, g] = np.log1p(F["nn_def_d"].to_numpy(float)) - out["x0"]
        out["chg"][:, g] = (pt_nearest(ball, D2) != j0).astype(float)
    return out


def pt_base_tables():
    """Option table and executed-pass set exactly as v4report (B1/B3 set)."""
    op = pd.read_parquet(CACHE / "step4_hyp3_options.parquet")
    op["opt_row"] = np.arange(len(op))
    v3o = pd.read_parquet(CACHE / "step4_v3_option_values.parquet")
    op = op.merge(v3o.drop(columns=["is_receiver", "dest_x_v2", "dest_y_v2"]), on=KEYS3, how="left", validate="one_to_one")
    ov = pd.read_parquet(CACHE / "step4_option_values.parquet", columns=KEYS3 + ["Zsmooth_succ_v2"])
    op = op.merge(ov, on=KEYS3, how="left")
    f3s = pd.read_parquet(CACHE / "step4_fit3_iii_succ.parquet")
    op = op.merge(f3s[KEYS3 + ["Zgrid"]].rename(columns={"Zgrid": "Zgrid_succ_v2"}), on=KEYS3, how="left")
    dr = [np.load(f_) for f_ in sorted(CACHE.glob("step4_v4_draws_f[0-9].npz"))]
    orow = np.concatenate([d["opt_row"] for d in dr])
    V3d = np.concatenate([d["V3"] for d in dr])[np.argsort(orow)].astype(float)
    op["V_success_v4"] = V3d.mean(1)
    R3 = pd.read_parquet(CACHE / "step4_v3_real.parquet")
    ps1 = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=["match_id", "event_id", "player_targeted_id", "pass_outcome"])
    recs = pd.read_parquet(CACHE / "step2c_receptions.parquet").merge(ps1, on=KEY, how="left")
    R3["rec_row"] = np.arange(len(R3))
    st = R3[["match_id", "frame", "player_id", "rec_row"]].rename(columns={"player_id": "player_targeted_id", "frame": "rec_frame"})
    rj = recs.merge(st, on=["match_id", "rec_frame", "player_targeted_id"], how="inner")
    cc = op[op["is_receiver"].astype(bool)].merge(rj[KEY + ["rec_ok", "pass_outcome", "rec_row"]], on=KEY, how="inner")
    cc = cc[(cc["pass_outcome"] == "successful") & cc["rec_ok"].astype(bool)].reset_index(drop=True)
    RR = R3.iloc[cc["rec_row"].to_numpy()].reset_index(drop=True)
    p3 = pd.read_parquet(CACHE / "step4_v3_pred_succ_iii.parquet").set_index("opt_row")
    HH = p3.loc[cc["opt_row"].to_numpy()].reset_index()
    ok = RR["y"].notna().to_numpy() & RR["V"].notna().to_numpy() & RR["V3"].notna().to_numpy() & HH["V3"].notna().to_numpy()
    cc, RR, HH = cc[ok].reset_index(drop=True), RR[ok].reset_index(drop=True), HH[ok].reset_index(drop=True)
    return op, cc, RR, HH, R3, p3


def stage_ptmech(n):
    t0 = time.perf_counter()
    op, cc, RR, HH, R3, p3 = pt_base_tables()
    log(f"ptmech: pass set {len(cc)}")
    with open(CACHE / "step4_models_v3.pkl", "rb") as fh:
        m3 = pickle.load(fh)
    with open(CACHE / "step4_models3.pkl", "rb") as fh:
        m2 = pickle.load(fh)
    pl = pd.read_parquet(CACHE / "step1c_players.parquet", columns=["match_id", "event_id", "player_id", "is_attacker",
                                                                     "is_passer", "x", "y", "vx", "vy", "is_detected"])
    pl = pl.merge(cc[KEY].drop_duplicates(), on=KEY, how="inner")
    ev, E = event_arrays(pl)
    del pl
    gc.collect()
    e = cc[KEY].merge(ev, on=KEY, how="left")["e"].to_numpy().astype(int)
    rs = np.full(len(cc), -1, np.int16)
    hit = E["Apid"][e] == cc["player_id"].to_numpy()[:, None]
    rs[hit.any(1)] = np.argmax(hit, 1)[hit.any(1)]
    fold = cc["fold"].to_numpy(int)
    out = cc[KEYS3 + ["opt_row", "fold"]].copy()
    # decision-time pressure covariate (PT primary): receiver -> nearest defender at the contact frame
    rsc = np.maximum(rs, 0)
    rec = E["A"][e, rsc, :2].astype(float)
    dc = np.nanmin(np.hypot(E["D"][e, :, 0] - rec[:, None, 0], E["D"][e, :, 1] - rec[:, None, 1]), 1)
    out["x_contact"] = np.where(rs >= 0, np.log1p(dc), np.nan)
    # grid (LEARNED): IQR of log nn_def_d on the real reception states of the set
    lr = np.log(RR["nn_def_d"].to_numpy(float))
    lr = lr[np.isfinite(lr)]
    iqr = float(np.subtract(*np.quantile(lr, [0.75, 0.25])))
    deltas = np.array(P.STEP4_PT_DELTA_FRACS.value, float) * iqr
    G = len(deltas)
    log(f"ptmech: IQR log nn_def_d (real) {iqr:.4f}; deltas {np.round(deltas, 4).tolist()}")
    chk = {"n": len(cc), "iqr_log_nn_def_d_real": iqr, **{f"delta_{g}": d for g, d in enumerate(deltas)}}

    def store(tag, res, models=("V2", "V3")):
        out[f"x0_{tag}"] = res["x0"]
        out[f"chg_{tag}"] = res["chg"].mean(1)
        den = np.nansum(res["dx"] ** 2, 1)
        for m_ in models:
            out[f"s_{tag}_{m_}"] = np.where(den > 0, np.nansum(res[f"d{m_}"] * res["dx"], 1) / np.where(den > 0, den, 1), np.nan)
            for g in range(G):
                out[f"dV_{tag}_{m_}_g{g}"] = res[f"d{m_}"][:, g]
        for g in range(G):
            out[f"dx_{tag}_g{g}"] = res["dx"][:, g]
            out[f"chg_{tag}_g{g}"] = res["chg"][:, g]
    # ---- real reception states
    S = np.load(CACHE / "step4_states.npz")
    rr_ = cc["rec_row"].to_numpy()
    resR = pt_eval(S["ball"][rr_], S["A"][rr_], S["D"][rr_], S["carr"][rr_], RR["half_len"].to_numpy(float), fold, m2, m3, deltas)
    del S
    chk["max_abs_V2real_vs_stored"] = float(np.nanmax(np.abs(resR["V2_0"] - RR["V"].to_numpy(float))))
    chk["max_abs_V3real_vs_stored"] = float(np.nanmax(np.abs(resR["V3_0"] - RR["V3"].to_numpy(float))))
    chk["max_abs_x0real_vs_stored"] = float(np.nanmax(np.abs(resR["x0"] - np.log1p(RR["nn_def_d"].to_numpy(float)))))
    store("R", resR)
    log(f"ptmech: real states done ({time.perf_counter() - t0:.0f} s)")
    # ---- mean-motion hypothetical states (v2 (iii) and v3 share them)
    gk = set().union(*(gk_ids(m) for m in cc["match_id"].unique()))
    half = {m: load_match(m)["pitch_length"] / 2 for m in cc["match_id"].unique()}
    dest = cc[["dest_x_v2", "dest_y_v2"]].to_numpy(float)
    T = cc["dest_T_v2"].to_numpy(float)
    lof = (cc["traj"] == "lofted").to_numpy(float)
    b0 = cc[["ball_x", "ball_y"]].to_numpy(float)
    hv = cc["match_id"].map(half).to_numpy(float)
    AH, DH = np.full((len(cc), NMAX, 4), np.nan, np.float32), np.full((len(cc), NMAX, 4), np.nan, np.float32)
    mods_k = {}
    for k in sorted(np.unique(fold)):
        with open(CACHE / f"step4_motion_model_f{k}.pkl", "rb") as fh:
            mods_k[k] = pickle.load(fh)
        r = np.flatnonzero(fold == k)
        mv = move_players(E, e[r], rs[r], dest[r], T[r], lof[r], b0[r], gk, mods_k[k])
        A3 = mv["A"][1].copy()
        okr = np.flatnonzero(rs[r] >= 0)
        A3[okr, rs[r][okr], 0], A3[okr, rs[r][okr], 1] = dest[r][okr, 0], dest[r][okr, 1]
        AH[r], DH[r] = A3, mv["D"][1]
    resH = pt_eval(dest, AH, DH, rs, hv, fold, m2, m3, deltas)
    chk["max_abs_V3hyp_vs_stored"] = float(np.nanmax(np.abs(resH["V3_0"] - cc["V_success_v3"].to_numpy(float))))
    chk["max_abs_V2hyp_vs_stored_iii"] = float(np.nanmax(np.abs(resH["V2_0"] - cc["V_success_iii"].to_numpy(float))))
    chk["max_abs_x0hyp_vs_stored"] = float(np.nanmax(np.abs(resH["x0"] - np.log1p(HH["nn_def_d"].to_numpy(float)))))
    store("H", resH)
    del AH, DH
    gc.collect()
    log(f"ptmech: mean-motion states done ({time.perf_counter() - t0:.0f} s)")
    # ---- Monte Carlo states (v4), K = K* of the v4 K rule, fresh independent draws (v4: joint = False)
    cfg = json.load(open(CACHE / "step4_v4_scale.json"))
    assert not cfg["joint"], "PT mechanism implements the independent draw only (v4 learned joint = False)"
    KR = pd.read_csv(OUTPUT_DIR / "step4_v4_K.csv")
    K = int(KR.loc[(KR["model"] == "V4 (V3 model)") & (KR["pass_rule"].astype(str) == "True"), "K"].min())
    chk["K_mc"] = K
    Mres = v4_motion_resid()
    n_ = len(cc)
    acc = {k_: np.zeros(n_) for k_ in ("num3", "num2", "den", "chg", "x0", "V3_0", "V2_0")}
    accg = {k_: np.zeros((n_, G)) for k_ in ("dV3", "dV2", "dx", "chg")}
    rng = np.random.default_rng(P.STEP4_SEED.value + P.STEP4_PT_SEED_OFFSET.value)
    for k in sorted(np.unique(fold)):
        r = np.flatnonzero(fold == k)
        tr = Mres[(Mres["fold"] != k).to_numpy()].reset_index(drop=True)
        sm = v4_scale_fit(tr, cfg["scale"])
        ztr = tr[V4_RCOLS].to_numpy(float) / v4_scale_pred(sm, tr)
        pool = {ro: ztr[tr["role"].to_numpy() == ro] for ro in ROLE.values()}
        pp = {s_: v4_side_prep(E, s_, e[r], rs[r], dest[r], T[r], lof[r], b0[r], gk, mods_k[k], sm) for s_ in ("A", "D")}
        okr = np.flatnonzero(rs[r] >= 0)
        for kk in range(K):
            X = {}
            for s_ in ("A", "D"):
                q = pp[s_]
                z = np.full_like(q["mu"], np.nan)
                for ro in np.unique(q["role"]):
                    w = np.flatnonzero(q["role"] == ro)
                    z[w] = pool[ro][rng.integers(len(pool[ro]), size=len(w))]
                X[s_] = v4_apply(q, z)
            A3 = X["A"]
            A3[okr, rs[r][okr], 0], A3[okr, rs[r][okr], 1] = dest[r][okr, 0], dest[r][okr, 1]
            res = pt_eval(dest[r], A3, X["D"], rs[r], hv[r], fold[r], m2, m3, deltas)
            acc["num3"][r] += np.nansum(res["dV3"] * res["dx"], 1)
            acc["num2"][r] += np.nansum(res["dV2"] * res["dx"], 1)
            acc["den"][r] += np.nansum(res["dx"] ** 2, 1)
            acc["chg"][r] += res["chg"].mean(1) / K
            acc["x0"][r] += res["x0"] / K
            acc["V3_0"][r] += res["V3_0"] / K
            acc["V2_0"][r] += res["V2_0"] / K
            for k_ in ("dV3", "dV2", "dx", "chg"):
                accg[k_][r] += res[k_] / K
        del tr, ztr, pool, pp
        gc.collect()
        log(f"ptmech: MC fold {k} done ({time.perf_counter() - t0:.0f} s)")
    den = np.where(acc["den"] > 0, acc["den"], np.nan)
    out["x0_M"], out["chg_M"] = acc["x0"], acc["chg"]
    out["s_M_V3"], out["s_M_V2"] = acc["num3"] / den, acc["num2"] / den
    out["EV3_M"], out["EV2_M"] = acc["V3_0"], acc["V2_0"]
    for g in range(G):
        out[f"dV_M_V3_g{g}"], out[f"dV_M_V2_g{g}"] = accg["dV3"][:, g], accg["dV2"][:, g]
        out[f"dx_M_g{g}"], out[f"chg_M_g{g}"] = accg["dx"][:, g], accg["chg"][:, g]
    chk["corr_EV3_Kdraws_vs_stored_V4"] = float(np.corrcoef(acc["V3_0"], cc["V_success_v4"].to_numpy(float))[0, 1])
    chk["mean_abs_EV3_Kdraws_vs_stored_V4"] = float(np.mean(np.abs(acc["V3_0"] - cc["V_success_v4"].to_numpy(float))))
    chk["seconds"] = time.perf_counter() - t0
    out.to_parquet(CACHE / "step4_pt_mech.parquet", index=False)
    pd.DataFrame([chk]).to_csv(OUTPUT_DIR / "step4_pt_mech_checks.csv", index=False)
    log(f"ptmech: done {chk}")


def pt_mean(inv, C, x):
    ok = np.isfinite(x)
    nu = C.shape[1]
    s0 = np.bincount(inv[ok], minlength=nu).astype(float)
    s1 = np.bincount(inv[ok], x[ok], nu)
    with np.errstate(all="ignore"):
        return s1.sum() / s0.sum(), (C @ s1) / (C @ s0)


def pt_q(x, pref=""):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {f"{pref}p{int(q * 100):02d}": float(np.quantile(x, q)) for q in (0.02, 0.1, 0.5, 0.9, 0.98)}


def stage_ptest(n):
    t_rep = time.perf_counter()
    from sklearn.neighbors import NearestNeighbors
    op, cc, RR, HH, R3, p3 = pt_base_tables()
    M = pd.read_parquet(CACHE / "step4_pt_mech.parquet")
    assert (M["opt_row"].to_numpy() == cc["opt_row"].to_numpy()).all()
    chk = pd.read_csv(OUTPUT_DIR / "step4_pt_mech_checks.csv")
    G = len(P.STEP4_PT_DELTA_FRACS.value)
    inv, C = boot_counts(cc["match_id"].to_numpy())
    bC = Boot(cc["match_id"])
    tabs = {"checks": chk}
    # ================= (PM) mechanism
    comps = (("v2 model: mean-motion (v2 iii) vs real", "s_H_V2", "s_R_V2", "x0_H", "chg_H"),
             ("v3 model: mean-motion (v3) vs real", "s_H_V3", "s_R_V3", "x0_H", "chg_H"),
             ("v3 model: MC (v4) vs real", "s_M_V3", "s_R_V3", "x0_M", "chg_M"),
             ("v2 model: MC vs real (sensitivity)", "s_M_V2", "s_R_V2", "x0_M", "chg_M"))
    rows, brows = [], []
    edges = np.quantile(M["x0_R"].dropna(), np.linspace(0, 1, P.STEP4_PT_NBINS.value + 1)[1:-1])
    for nm, h, r_, xh, ch in comps:
        sh, sr = M[h].to_numpy(float), M[r_].to_numpy(float)
        both = np.isfinite(sh) & np.isfinite(sr)
        fh, bh = pt_mean(inv, C, np.where(both, sh, np.nan))
        fr, br = pt_mean(inv, C, np.where(both, sr, np.nan))
        t_h, t_r, t_q = pci(fh, bh), pci(fr, br), pci(fh / fr, bh / br)
        rows.append({"comparison": nm, "n": int(both.sum()), "D_real": t_r[0], "D_real_lo": t_r[1], "D_real_hi": t_r[2],
                     "D_hyp": t_h[0], "D_hyp_lo": t_h[1], "D_hyp_hi": t_h[2], "ratio": t_q[0], "ratio_lo": t_q[1],
                     "ratio_hi": t_q[2], "ci_contains_1": t_q[1] <= 1 <= t_q[2],
                     "chg_share_real": float(M["chg_R"].mean()), "chg_share_hyp": float(M[ch].mean()),
                     **pt_q(sr[both], "real_"), **pt_q(sh[both], "hyp_")})
        br_ = np.searchsorted(edges, M["x0_R"].to_numpy(float))
        bh_ = np.searchsorted(edges, M[xh].to_numpy(float))
        for b in range(P.STEP4_PT_NBINS.value):
            mr, mh = np.isfinite(sr) & (br_ == b), np.isfinite(sh) & (bh_ == b)
            fr_, br2 = pt_mean(inv, C, np.where(mr, sr, np.nan))
            fh_, bh2 = pt_mean(inv, C, np.where(mh, sh, np.nan))
            tq = pci(fh_ / fr_, bh2 / br2)
            brows.append({"comparison": nm, "bin": b + 1, "n_real": int(mr.sum()), "n_hyp": int(mh.sum()),
                          "D_real": fr_, "D_hyp": fh_, "ratio": tq[0], "ratio_lo": tq[1], "ratio_hi": tq[2],
                          "ci_contains_1": tq[1] <= 1 <= tq[2]})
    tabs["mech"] = pd.DataFrame(rows)
    tabs["mech_bins"] = pd.DataFrame(brows)
    tabs["mech_bin_edges"] = pd.DataFrame({"edge_log1p_nn_def_d": edges, "edge_m": np.expm1(edges)})
    occ = []
    for tag in ("R", "H", "M"):
        b_ = np.searchsorted(edges, M[f"x0_{tag}"].to_numpy(float))
        occ.append({"set": {"R": "real", "H": "mean-motion", "M": "MC"}[tag],
                    **{f"share_bin{b + 1}": float(np.mean(b_ == b)) for b in range(P.STEP4_PT_NBINS.value)},
                    **pt_q(np.expm1(M[f"x0_{tag}"]), "nn_def_d_")})
    tabs["mech_occupancy"] = pd.DataFrame(occ)
    shp = []
    for tag, m_ in (("R", "V2"), ("R", "V3"), ("H", "V2"), ("H", "V3"), ("M", "V3")):
        for g in range(G):
            dxg, dvg = M[f"dx_{tag}_g{g}"].to_numpy(float), M[f"dV_{tag}_{m_}_g{g}"].to_numpy(float)
            shp.append({"set": tag, "model": m_, "delta_frac": P.STEP4_PT_DELTA_FRACS.value[g],
                        "delta": float(chk[f"delta_{g}"].iloc[0]), "mean_dx": np.nanmean(dxg), "mean_dV": np.nanmean(dvg),
                        "mean_dV_per_dx": np.nanmean(dvg) / np.nanmean(dxg),
                        "share_nearest_changed": float(np.nanmean(M[f"chg_{tag}_g{g}"]))})
    tabs["mech_shape"] = pd.DataFrame(shp)
    log("ptest: mechanism done")
    # ================= (PT) calibration in pressure
    E_ = RR["y"].to_numpy(float)
    Zs, Zg, Zr = cc["Zsmooth_succ_v2"].to_numpy(float), cc["Zgrid_succ_v2"].to_numpy(float), RR["Zsmooth"].to_numpy(float)
    xc, xr = M["x_contact"].to_numpy(float), np.log1p(RR["nn_def_d"].to_numpy(float))
    VAR = {"v2 (iii)": cc["V_success_iii"].to_numpy(float), "v3": cc["V_success_v3"].to_numpy(float),
           "v4": cc["V_success_v4"].to_numpy(float), "zone Zsmooth (ref)": Zs, "zone Zgrid (ref)": Zg}
    pt_rows, cal = [], []
    for cov, x, Z in (("primary: x_contact | Zsmooth(dest)", xc, Zs), ("secondary: x_real | Zsmooth(real ball)", xr, Zr)):
        fE, bE = mom_slope(inv, C, E_, Z, x)
        tE = pci(fE, bE)
        pt_rows.append({"covariate": cov, "variant": "EPV_real (truth)", "slope_V": tE[0], "slope_V_lo": tE[1],
                        "slope_V_hi": tE[2]})
        for nm, Vh in VAR.items():
            fe, be = mom_slope(inv, C, Vh - E_, Z, x)
            fv, bv = mom_slope(inv, C, Vh, Z, x)
            t, tv, tq = pci(fe, be), pci(fv, bv), pci(fv / fE, bv / bE)
            pt_rows.append({"covariate": cov, "variant": nm, "b": t[0], "b_lo": t[1], "b_hi": t[2],
                            "b_halfwidth": (t[2] - t[1]) / 2, "ci_contains_0": t[1] <= 0 <= t[2],
                            "slope_V": tv[0], "slope_V_lo": tv[1], "slope_V_hi": tv[2],
                            "response_ratio": tq[0], "ratio_lo": tq[1], "ratio_hi": tq[2]})
    PT = pd.DataFrame(pt_rows)
    tabs["pt"] = PT
    pri = PT[PT["covariate"].str.startswith("primary") & PT["b"].notna()].set_index("variant")
    informative = not bool(pri.loc["zone Zsmooth (ref)", "ci_contains_0"])
    ce = np.quantile(xc[np.isfinite(xc)], np.linspace(0, 1, P.STEP4_PT_NBINS.value + 1)[1:-1])
    bx = np.where(np.isfinite(xc), np.searchsorted(ce, xc), -1)
    for nm, Vh in {"EPV_real (truth, level)": None, **VAR}.items():
        for b in range(P.STEP4_PT_NBINS.value):
            m_ = bx == b
            ev_ = (E_ if Vh is None else Vh - E_)
            f_, bb_ = pt_mean(inv, C, np.where(m_, ev_, np.nan))
            t = pci(f_, bb_)
            cal.append({"variant": nm, "x_contact_bin": b + 1, "nn_dist_contact_lo_m": float(np.expm1(([-np.inf] + list(ce))[b])),
                        "n": int(m_.sum()), "mean": t[0], "lo": t[1], "hi": t[2],
                        **{k_: v_ for k_, v_ in pt_q(ev_[m_]).items() if k_ in ("p10", "p50", "p90")}})
    tabs["pt_calib"] = pd.DataFrame(cal)
    tabs["pt_cov"] = pd.DataFrame([{"spearman_x_contact_x_real": spearman(xc, xr), "n_x_contact": int(np.isfinite(xc).sum()),
                                    **pt_q(np.expm1(xc), "contact_nn_m_")}])
    log("ptest: PT done")
    # ================= (SEL) B1, B2, B4, B5, PT for every variant
    VV = {"v2 (iii)": ("V_success_iii", "v2"), "v3": ("V_success_v3", "v3"), "v4": ("V_success_v4", "v3")}
    sel = []
    pm = pd.read_parquet(CACHE / "step4_fit3_real.parquet", columns=["match_id", "event_id", "pass_reception_epv_for",
                                                                    "pass_reception_epv_against"]).drop_duplicates(KEY)
    ex_p = op[op["is_receiver"].astype(bool)].merge(pm, on=KEY, how="left")
    ex_p["sc_net"] = ex_p["pass_reception_epv_for"] - ex_p["pass_reception_epv_against"]
    q = ex_p[ex_p["sc_net"].notna() & ex_p["V_success_v4"].notna() & ex_p["V_success_v3"].notna()
             & ex_p["V_success_iii"].notna()].reset_index(drop=True)
    bq = Boot(q["match_id"])
    zz, sn = q["Zsmooth_succ_v2"].to_numpy(float), q["sc_net"].to_numpy(float)
    # B4 support (section-0 form) on the v4 B4 subsample
    with open(CACHE / "step4_models_v3.pkl", "rb") as fh:
        m3 = pickle.load(fh)
    SF = pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob("step4_v4_subfeat_f[0-9].parquet"))], ignore_index=True)
    SF["fold"] = op["fold"].to_numpy()[SF["opt_row"].to_numpy()]
    nn_rows = []
    for k in sorted(m3):
        trr = np.flatnonzero(((R3["fold"] != k) & R3["state_ok"] & R3["y"].notna()).to_numpy())
        ter = np.flatnonzero(((R3["fold"] == k) & R3["state_ok"] & R3["y"].notna()).to_numpy())
        s_ = SF[SF["fold"] == k]
        uo = np.unique(s_["opt_row"])
        ind = {}
        for sp_name, cols, Xq in (("v2 (iii)", list(BASE), p3.loc[uo][list(BASE)]), ("v3", m3[k]["cols"], p3.loc[uo][m3[k]["cols"]]),
                                  ("v4", m3[k]["cols"], s_[m3[k]["cols"]])):
            Xt = R3.iloc[trr][cols].to_numpy(float)
            mu_, sd_ = np.nanmean(Xt, 0), np.nanstd(Xt, 0) + 1e-9
            z = lambda X: np.nan_to_num((X - mu_) / sd_)  # noqa: E731
            nnm = NearestNeighbors(n_neighbors=1).fit(z(Xt))
            q95 = np.quantile(nnm.kneighbors(z(R3.iloc[ter][cols].to_numpy(float)))[0][:, 0], P.STEP4_NN_Q.value)
            o = (nnm.kneighbors(z(Xq.to_numpy(float)))[0][:, 0] > q95).astype(float)
            ind[sp_name] = pd.Series(o).groupby(s_["opt_row"].to_numpy()).mean().loc[uo].to_numpy() if sp_name == "v4" else o
        nn_rows.append(pd.DataFrame({"opt_row": uo, "match_id": op.loc[uo, "match_id"].to_numpy(), **ind}))
    NN = pd.concat(nn_rows, ignore_index=True)
    bN = Boot(NN["match_id"])
    a2 = pd.read_csv(OUTPUT_DIR / "step4_v2_a.csv")
    d2 = pd.read_csv(OUTPUT_DIR / "step4_v2_d.csv")
    b3 = pd.read_csv(OUTPUT_DIR / "step4_v3_B.csv")
    b5 = {"v2": bool(a2.loc[a2["reference"].isin(["Zgrid", "Zsmooth"]), "dMSE_hi"].lt(0).all()) and bool((d2["hi"] < 1).all()),
          "v3": bool(b3.loc[b3["criterion"].str.startswith("B5a dMSE V3 - Z"), "hi"].lt(0).all())
          and bool(b3.loc[b3["criterion"].str.startswith("B5d"), "hi"].lt(1).all())}
    crit_rows = []
    for nm, (col, mdl) in VV.items():
        Vh = cc[col].to_numpy(float)
        err = ci3(bC, lambda i: np.mean(np.abs(Vh[i] - E_[i])))
        c2 = {zn: ci3(bC, lambda i: np.mean(np.abs(Vh[i] - E_[i]) - np.abs(Z[i] - E_[i]))) for zn, Z in (("Zgrid", Zg), ("Zsmooth", Zs))}
        a_ = q[col].to_numpy(float)
        t2 = ci3(bq, lambda i: spearman(a_[i], sn[i]) - spearman(zz[i], sn[i]))
        o_ = NN[nm].to_numpy(float)
        t4 = ci3(bN, lambda i: np.mean(o_[i]) - (1 - P.STEP4_NN_Q.value))
        pr_ = pri.loc[nm]
        res = {"B1": all(c2[z][2] < 0 for z in c2), "B2": t2[1] > 0, "B4": t4[1] <= 0, "B5": b5[mdl],
               "PT": bool(pr_["ci_contains_0"]) if informative else True}
        crit_rows += [{"variant": nm, "criterion": "B1 c2 vs Zgrid", "est": c2["Zgrid"][0], "lo": c2["Zgrid"][1], "hi": c2["Zgrid"][2], "pass": c2["Zgrid"][2] < 0},
                      {"variant": nm, "criterion": "B1 c2 vs Zsmooth", "est": c2["Zsmooth"][0], "lo": c2["Zsmooth"][1], "hi": c2["Zsmooth"][2], "pass": c2["Zsmooth"][2] < 0},
                      {"variant": nm, "criterion": "B2 dSpearman vs Zsmooth", "est": t2[0], "lo": t2[1], "hi": t2[2], "pass": t2[1] > 0},
                      {"variant": nm, "criterion": f"B4 off-support excess over {1 - P.STEP4_NN_Q.value:.2f}", "est": t4[0], "lo": t4[1], "hi": t4[2],
                       "pass": t4[1] <= 0, "detail": f"share {o_.mean():.4f}"},
                      {"variant": nm, "criterion": f"B5 (a)+(d), {mdl} model [file]", "est": np.nan, "lo": np.nan, "hi": np.nan, "pass": b5[mdl]},
                      {"variant": nm, "criterion": "PT b (primary)", "est": pr_["b"], "lo": pr_["b_lo"], "hi": pr_["b_hi"], "pass": res["PT"]},
                      {"variant": nm, "criterion": "c2 error mean|V_hyp - EPV_real|", "est": err[0], "lo": err[1], "hi": err[2], "pass": np.nan}]
        sel.append({"variant": nm, **res, "n_fail": int(sum(not v for v in res.values())), "c2_error": err[0],
                    "eligible": all(res.values())})
    tabs["sel_crit"] = pd.DataFrame(crit_rows)
    SEL = pd.DataFrame(sel)
    el = SEL[SEL["eligible"]]
    if len(el):
        choice, validated = el.sort_values("c2_error")["variant"].iloc[0], True
    else:
        choice, validated = SEL.sort_values(["n_fail", "c2_error"])["variant"].iloc[0], False
    SEL["chosen"] = SEL["variant"] == choice
    SEL["validated"] = SEL["chosen"] & validated
    tabs["sel"] = SEL
    log(f"ptest: selection {choice} (validated {validated}); PT informative {informative}")
    # ================= outputs
    for k_, t_ in tabs.items():
        t_.to_csv(OUTPUT_DIR / f"step4_pt_{k_}.csv", index=False)
    crow = [{"name": nm, "value": str(getattr(P, nm).value), "tag": getattr(P, nm).tag, "why": getattr(P, nm).why}
            for nm in dir(P) if nm.startswith("STEP4_PT_")]
    crow += [{"name": "learned: IQR of log nn_def_d (real reception states)", "value": f"{chk['iqr_log_nn_def_d_real'].iloc[0]:.4f}",
              "tag": "LEARNED", "why": "step4_pt_checks.csv"},
             {"name": "numeric: K MC draws (K* of v4 K rule)", "value": str(int(chk["K_mc"].iloc[0])), "tag": "NUMERIC",
              "why": "step4_v4_K.csv"}]
    pd.DataFrame(crow).to_csv(OUTPUT_DIR / "step4_pt_constants.csv", index=False)
    md = (OUTPUT_DIR / "step4_value.md").read_text(encoding="utf-8")
    s_m, e_m = "<!-- PT RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage ptest -->", "<!-- PT END -->"
    i, j = md.index(s_m) + len(s_m), md.index(e_m)
    L = [f"\n\n_PT results generated {time.strftime('%Y-%m-%d %H:%M')}. Every number below is [MEASURED] from "
         f"`outputs/step4_pt_*.csv` (per-pass cache `outputs/cache/step4_pt_mech.parquet`)._\n",
         "\n### PT.1 Checks (δ = 0 reproduces the stored V; grid; K)\n", md_table(chk.T.reset_index().rename(columns={"index": "check", 0: "value"}), d=6),
         "\n### PT.2 (PM) Mechanism: average partial derivative dV / d log1p(nn_def_d) under the same intervention\n",
         md_table(tabs["mech"], d=5),
         "\nPer bin of the unperturbed log1p(nn_def_d) (edges = real-state quintiles):\n", md_table(tabs["mech_bins"], d=5),
         "\nBin edges:\n", md_table(tabs["mech_bin_edges"], d=4),
         "\nWhere the states sit (share per bin, nn_def_d tails in m):\n", md_table(tabs["mech_occupancy"], d=4),
         "\nResponse shape per grid point (means over passes):\n", md_table(tabs["mech_shape"], d=5),
         "\n### PT.3 (PT) Calibration in pressure: b = slope of (V_hyp − EPV_real) on pressure | zone\n",
         md_table(tabs["pt"], d=6),
         f"\nPower check (zone reference fails the primary): **{informative}** → PT is "
         f"{'informative and enters the rule' if informative else 'uninformative and is dropped from the rule'}.\n",
         "\nCovariates:\n", md_table(tabs["pt_cov"], d=4),
         "\nCalibration tails: e = V_hyp − EPV_real per quintile of the contact-time pressure covariate (the truth row is "
         "the EPV level):\n", md_table(tabs["pt_calib"], d=5),
         "\n### PT.4 (SEL) Criteria per variant (one rule)\n", md_table(tabs["sel_crit"], d=6),
         "\n", md_table(SEL, d=6),
         f"\n**Choice: {choice}** ({'validated: passes every criterion' if validated else 'NOT validated: no variant passes every criterion; provisional by fewest failures, then c2 error'}).\n",
         f"\n_ptest runtime {time.perf_counter() - t_rep:.0f} s._\n"]
    (OUTPUT_DIR / "step4_value.md").write_text(md[:i] + "\n".join(L) + "\n" + md[j:], encoding="utf-8")
    log("ptest: done")


# ================================================================================================ off-support fix (OS)
OS_SPACES = ("v2 (iii)", "v3", "v4")


def os_cols(m3, k, sp):
    return list(BASE) if sp == "v2 (iii)" else list(m3[k]["cols"])


class OSNN:
    """Section-0 support machinery per fold and feature space: standardise with the training real states, 1-NN,
    q = STEP4_NN_Q quantile of the real held-out NN distance (exactly as stage_ptest B4)."""

    def __init__(self, R3, m3):
        from sklearn.neighbors import NearestNeighbors
        self.f = {}
        for k in sorted(m3):
            trr = np.flatnonzero(((R3["fold"] != k) & R3["state_ok"] & R3["y"].notna()).to_numpy())
            ter = np.flatnonzero(((R3["fold"] == k) & R3["state_ok"] & R3["y"].notna()).to_numpy())
            for cols in {tuple(BASE), tuple(m3[k]["cols"])}:
                Xt = R3.iloc[trr][list(cols)].to_numpy(float)
                mu_, sd_ = np.nanmean(Xt, 0), np.nanstd(Xt, 0) + 1e-9
                Zt = np.nan_to_num((Xt - mu_) / sd_)
                nnm = NearestNeighbors(n_neighbors=1).fit(Zt)
                Ze = np.nan_to_num((R3.iloc[ter][list(cols)].to_numpy(float) - mu_) / sd_)
                de, je = nnm.kneighbors(Ze)
                q = np.quantile(de[:, 0], P.STEP4_NN_Q.value)
                self.f[(k, cols)] = dict(mu=mu_, sd=sd_, nn=nnm, q=q, Zt=Zt, Ze=Ze, de=de[:, 0], je=je[:, 0], ter=ter)

    def query(self, k, cols, X):
        g = self.f[(k, tuple(cols))]
        Z = np.nan_to_num((np.asarray(X, float) - g["mu"]) / g["sd"])
        d, j = g["nn"].kneighbors(Z)
        return d[:, 0], j[:, 0], Z, g

    def off(self, k, cols, X):
        d, _, _, g = self.query(k, cols, X)
        return (d > g["q"]).astype(float)


def os_contrib(Z, Zn, d):
    """per-feature share of the squared NN distance."""
    return (Z - Zn) ** 2 / np.maximum(d[:, None] ** 2, 1e-12)


def os_load_pass_set():
    """pass set (as PT/B1), contact arrays, mean-motion hypothetical arrays and the real reception arrays (motion data:
    every contact player at the real reception frame; ball = tracked ball at that frame)."""
    op, cc, RR, HH, R3, p3 = pt_base_tables()
    pl = pd.read_parquet(CACHE / "step1c_players.parquet", columns=["match_id", "event_id", "player_id", "is_attacker",
                                                                     "is_passer", "x", "y", "vx", "vy", "is_detected"])
    pl = pl.merge(cc[KEY].drop_duplicates(), on=KEY, how="inner")
    ev, E = event_arrays(pl)
    del pl
    e = cc[KEY].merge(ev, on=KEY, how="left")["e"].to_numpy().astype(int)
    rs = np.full(len(cc), -1, np.int16)
    hit = E["Apid"][e] == cc["player_id"].to_numpy()[:, None]
    rs[hit.any(1)] = np.argmax(hit, 1)[hit.any(1)]
    M = pd.read_parquet(CACHE / "step4_motion_data.parquet", columns=KEYS3 + ["end_src", "x1", "y1", "vx1", "vy1", "dest_x",
                                                                               "dest_y", "T"])
    M = M[M["end_src"] == "reception"]
    O = {}
    for side in ("A", "D"):
        pid = E[side + "pid"][e]
        ii, jj = np.nonzero(pid >= 0)
        L = pd.DataFrame({"match_id": cc["match_id"].to_numpy()[ii], "event_id": cc["event_id"].to_numpy()[ii],
                          "player_id": pid[ii, jj], "i": ii, "j": jj}).merge(M[KEYS3 + ["x1", "y1", "vx1", "vy1"]],
                                                                             on=KEYS3, how="inner")
        X = np.full((len(e), NMAX, 4), np.nan, np.float32)
        X[L["i"].to_numpy(), L["j"].to_numpy()] = L[["x1", "y1", "vx1", "vy1"]].to_numpy(np.float32)
        O[side] = X
    pb = cc[KEY].merge(M.drop_duplicates(KEY)[KEY + ["dest_x", "dest_y", "T"]], on=KEY, how="left")
    O["ball"], O["T"] = pb[["dest_x", "dest_y"]].to_numpy(float), pb["T"].to_numpy(float)
    gk = set().union(*(gk_ids(m) for m in cc["match_id"].unique()))
    half = {m: load_match(m)["pitch_length"] / 2 for m in cc["match_id"].unique()}
    ctx = dict(dest=cc[["dest_x_v2", "dest_y_v2"]].to_numpy(float), T=cc["dest_T_v2"].to_numpy(float),
               lof=(cc["traj"] == "lofted").to_numpy(float), b0=cc[["ball_x", "ball_y"]].to_numpy(float),
               hv=cc["match_id"].map(half).to_numpy(float), fold=cc["fold"].to_numpy(int), gk=gk)
    return op, cc, RR, HH, R3, p3, E, e, rs, O, ctx


def os_mean_motion(E, e, rs, ctx, T=None, snap=True):
    T = ctx["T"] if T is None else T
    A, D = np.full((len(e), NMAX, 4), np.nan, np.float32), np.full((len(e), NMAX, 4), np.nan, np.float32)
    for k in sorted(np.unique(ctx["fold"])):
        with open(CACHE / f"step4_motion_model_f{k}.pkl", "rb") as fh:
            mods = pickle.load(fh)
        r = np.flatnonzero(ctx["fold"] == k)
        mv = move_players(E, e[r], rs[r], ctx["dest"][r], T[r], ctx["lof"][r], ctx["b0"][r], ctx["gk"], mods)
        A3 = mv["A"][1].copy()
        if snap:
            ok = np.flatnonzero(rs[r] >= 0)
            A3[ok, rs[r][ok], 0], A3[ok, rs[r][ok], 1] = ctx["dest"][r][ok, 0], ctx["dest"][r][ok, 1]
        A[r], D[r] = A3, mv["D"][1]
    return A, D


def os_mc_draw(E, e, rs, ctx, rng, snap=True):
    """one independent MC draw per pass (the v4 machinery, joint = False as learned)."""
    cfg = json.load(open(CACHE / "step4_v4_scale.json"))
    Mres = v4_motion_resid()
    A, D = np.full((len(e), NMAX, 4), np.nan, np.float32), np.full((len(e), NMAX, 4), np.nan, np.float32)
    for k in sorted(np.unique(ctx["fold"])):
        with open(CACHE / f"step4_motion_model_f{k}.pkl", "rb") as fh:
            mods = pickle.load(fh)
        r = np.flatnonzero(ctx["fold"] == k)
        tr = Mres[(Mres["fold"] != k).to_numpy()].reset_index(drop=True)
        sm = v4_scale_fit(tr, cfg["scale"])
        ztr = tr[V4_RCOLS].to_numpy(float) / v4_scale_pred(sm, tr)
        pool = {ro: ztr[tr["role"].to_numpy() == ro] for ro in ROLE.values()}
        X = {}
        for s_ in ("A", "D"):
            q = v4_side_prep(E, s_, e[r], rs[r], ctx["dest"][r], ctx["T"][r], ctx["lof"][r], ctx["b0"][r], ctx["gk"], mods, sm)
            z = np.full_like(q["mu"], np.nan)
            for ro in np.unique(q["role"]):
                w = np.flatnonzero(q["role"] == ro)
                z[w] = pool[ro][rng.integers(len(pool[ro]), size=len(w))]
            X[s_] = v4_apply(q, z)
        if snap:
            ok = np.flatnonzero(rs[r] >= 0)
            X["A"][ok, rs[r][ok], 0], X["A"][ok, rs[r][ok], 1] = ctx["dest"][r][ok, 0], ctx["dest"][r][ok, 1]
        A[r], D[r] = X["A"], X["D"]
        del tr, ztr, pool
        gc.collect()
    return A, D


def os_compose(HA, HD, dest, OA, OD, Ob, rs, take):
    """hybrid state: start from the hypothetical (HA, HD, ball = dest, receiver snapped), take the components in
    `take` from the real reception state of the same pass (players missing there keep the hypothetical value)."""
    n = len(rs)
    ii = np.arange(n)
    OAf = np.where(np.isnan(OA[..., :1]), HA, OA)
    ODf = np.where(np.isnan(OD[..., :1]), HD, OD)
    A = HA.copy()
    rmask = np.zeros(A.shape[:2], bool)
    rmask[ii, rs] = True
    if "att" in take:
        A = np.where(rmask[..., None], A, OAf)
    if "rpos" in take:
        A[ii, rs, :2] = OAf[ii, rs, :2]
    if "rvel" in take:
        A[ii, rs, 2:] = OAf[ii, rs, 2:]
    D = ODf if "def" in take else HD
    ball = Ob if "ball" in take else dest
    return ball.astype(np.float32), A.astype(np.float32), D.astype(np.float32)


def stage_osdiag(n):
    """(1) per-feature NN contribution + KS + domain classifier on the B4 subsample, per variant space;
    (2) paired construction attribution on the executed-pass set (hypothetical vs real reception of the same pass)."""
    from scipy.stats import ks_2samp
    t0 = time.perf_counter()
    with open(CACHE / "step4_models_v3.pkl", "rb") as fh:
        m3 = pickle.load(fh)
    op, cc, RR, HH, R3, p3, E, e, rs, O, ctx = os_load_pass_set()
    nnx = OSNN(R3, m3)
    log(f"osdiag: pass set {len(cc)}; NN fitted ({time.perf_counter() - t0:.0f} s)")
    # ---------------- (1) B4 subsample, as ptest
    SF = pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob("step4_v4_subfeat_f[0-9].parquet"))], ignore_index=True)
    SF["fold"] = op["fold"].to_numpy()[SF["opt_row"].to_numpy()]
    allc = list(m3[0]["cols"])
    contrib, ksr, hypsets = [], [], {sp: [] for sp in OS_SPACES}
    for k in sorted(m3):
        s_ = SF[SF["fold"] == k]
        uo = np.unique(s_["opt_row"])
        sets = {"v2 (iii)": p3.loc[uo], "v3": p3.loc[uo], "v4": s_}
        for sp in OS_SPACES:
            cols = os_cols(m3, k, sp)
            X = sets[sp][cols].to_numpy(float)
            d, j, Z, g = nnx.query(k, cols, X)
            C = os_contrib(Z, g["Zt"][j], d)
            Cr = os_contrib(g["Ze"], g["Zt"][g["je"]], g["de"])
            for grp, Cm, dm in (("hyp off-support", C[d > g["q"]], d[d > g["q"]]), ("hyp on-support", C[d <= g["q"]], d[d <= g["q"]]),
                                ("real held-out", Cr, g["de"]), ("real held-out beyond q", Cr[g["de"] > g["q"]], g["de"][g["de"] > g["q"]])):
                contrib.append({"space": sp, "fold": k, "group": grp, "n": len(Cm), "mean_d": float(np.mean(dm)),
                                **{f: float(np.mean(Cm[:, i])) for i, f in enumerate(cols)},
                                **{f"msq_{f}": float(np.mean(Cm[:, i] * dm ** 2)) for i, f in enumerate(cols)}})
            hypsets[sp].append(sets[sp][allc].assign(fold=k, match_id=op.loc[sets[sp]["opt_row"].to_numpy() if sp == "v4" else uo, "match_id"].to_numpy(),
                                                     draw=(s_["draw"].to_numpy() if sp == "v4" else 0)))
    CT = pd.DataFrame(contrib)
    # fold-weighted mean
    CTm = CT.groupby(["space", "group"]).apply(lambda g: pd.Series(np.average(g.drop(columns=["space", "group", "fold", "n"]).to_numpy(float),
                                                                              axis=0, weights=g["n"]), index=g.columns.drop(["space", "group", "fold", "n"]))).reset_index()
    CTm.to_csv(OUTPUT_DIR / "step4_os_nncontrib.csv", index=False)
    real = R3[R3["state_ok"] & R3["y"].notna()]
    for sp in ("v3", "v4"):
        H = pd.concat(hypsets[sp], ignore_index=True)
        for f in allc:
            a_, b_ = H[f].dropna().to_numpy(float), real[f].dropna().to_numpy(float)
            st = ks_2samp(a_, b_)
            ksr.append({"set": {"v3": "mean-motion (v2 iii / v3)", "v4": "MC (v4)"}[sp], "feature": f, "ks": st.statistic,
                        "sd_ratio_hyp_real": a_.std() / b_.std(), "mean_diff_in_real_sd": (a_.mean() - b_.mean()) / b_.std(),
                        **{f"hyp_p{q:02d}": np.quantile(a_, q / 100) for q in (5, 25, 50, 75, 95)},
                        **{f"real_p{q:02d}": np.quantile(b_, q / 100) for q in (5, 25, 50, 75, 95)}})
    pd.DataFrame(ksr).to_csv(OUTPUT_DIR / "step4_os_ks.csv", index=False)
    log(f"osdiag: NN contributions + KS done ({time.perf_counter() - t0:.0f} s)")
    # ---------------- domain classifier
    dom, imp = [], []
    rng = np.random.default_rng(P.STEP4_SEED.value + P.STEP4_OS_SEED_OFFSET.value)
    for sp in OS_SPACES:
        H = pd.concat(hypsets[sp], ignore_index=True)
        H = H[H["draw"] == 0]
        cols = list(BASE) if sp == "v2 (iii)" else allc
        Xa = np.vstack([H[cols].to_numpy(float), real[cols].to_numpy(float)])
        ya = np.r_[np.ones(len(H)), np.zeros(len(real))]
        fa = np.r_[H["fold"].to_numpy(int), real["fold"].to_numpy(int)]
        ma = np.r_[H["match_id"].to_numpy(), real["match_id"].to_numpy()]
        w = np.where(ya == 1, 0.5 / ya.mean(), 0.5 / (1 - ya.mean()))
        oof = np.full(len(ya), np.nan)
        drop = np.zeros(len(cols))
        for k in sorted(np.unique(fa)):
            tr_, te_ = fa != k, fa == k
            clf = hgb("clf", P.STEP4_SEED.value, **P.STEP4_HGB_DEFAULT.value).fit(Xa[tr_], ya[tr_], sample_weight=w[tr_])
            oof[te_] = clf.predict_proba(Xa[te_])[:, 1]
            base = auc(oof[te_], ya[te_])
            for i in range(len(cols)):
                Xp = Xa[te_].copy()
                Xp[:, i] = Xp[rng.permutation(len(Xp)), i]
                drop[i] += (base - auc(clf.predict_proba(Xp)[:, 1], ya[te_])) * te_.sum() / len(ya)
        bD = Boot(ma)
        t = ci3(bD, lambda i: auc(oof[i], ya[i]))
        dom.append({"space": sp, "n_hyp": int(ya.sum()), "n_real": int((1 - ya).sum()), "auc_oof": t[0], "lo": t[1], "hi": t[2]})
        imp += [{"space": sp, "feature": f, "auc_drop": drop[i]} for i, f in enumerate(cols)]
    pd.DataFrame(dom).to_csv(OUTPUT_DIR / "step4_os_domain.csv", index=False)
    pd.DataFrame(imp).sort_values(["space", "auc_drop"], ascending=[True, False]).to_csv(OUTPUT_DIR / "step4_os_domain_imp.csv", index=False)
    log(f"osdiag: domain classifier done ({time.perf_counter() - t0:.0f} s) {dom}")
    # ---------------- (2) paired construction attribution on the executed-pass set
    ok = (rs >= 0) & np.isfinite(O["ball"]).all(1) & np.isfinite(O["T"])
    rsx = np.maximum(rs, 0)
    ok &= np.isfinite(O["A"][np.arange(len(rs)), rsx, 0])
    HA, HD = os_mean_motion(E, e, rs, ctx)
    HAt, HDt = os_mean_motion(E, e, rs, ctx, T=np.where(np.isfinite(O["T"]), O["T"], ctx["T"]))
    MA, MD = os_mc_draw(E, e, rs, ctx, rng)
    log(f"osdiag: hypothetical arrays built ({time.perf_counter() - t0:.0f} s); usable passes {int(ok.sum())}")
    idx = np.flatnonzero(ok)
    fold, hv, dest = ctx["fold"][idx], ctx["hv"][idx], ctx["dest"][idx]
    OA, OD, Ob, rr = O["A"][idx], O["D"][idx], O["ball"][idx], rs[idx]
    comps = list(P.STEP4_OS_COMPONENTS.value)
    cfgs = [("mean", "H", ()), ("mean", "real", tuple(comps)), ("mean", "H + real T (rebuilt)", "T")]
    cfgs += [("mean", f"H + real {c}", (c,)) for c in comps] + [("mean", f"real - {c} (hyp)", tuple(x for x in comps if x != c)) for c in comps]
    cfgs += [("mc", "H", ())] + [("mc", f"H + real {c}", (c,)) for c in comps] + [("mc", f"real - {c} (hyp)", tuple(x for x in comps if x != c)) for c in comps]
    att, pair = [], []
    feats_O = None
    for base_, name, take in cfgs:
        if take == "T":
            b_, A_, D_ = dest.astype(np.float32), HAt[idx], HDt[idx]
        else:
            SA, SD = (HA, HD) if base_ == "mean" else (MA, MD)
            b_, A_, D_ = os_compose(SA[idx], SD[idx], dest, OA, OD, Ob, rr, take)
        F = features3(b_, A_, D_, rr, hv)
        row = {"base": base_, "config": name, "n": len(idx)}
        for sp in ("v2 (iii)", "v3"):
            o_ = np.full(len(idx), np.nan)
            for k in np.unique(fold):
                m_ = fold == k
                o_[m_] = nnx.off(k, os_cols(m3, k, sp), F.loc[m_, os_cols(m3, k, sp)].to_numpy(float))
            row[f"offshare_{sp.split()[0]}_space"] = float(o_.mean())
        att.append(row)
        if name == "real" and base_ == "mean":
            feats_O = F
        if name == "H":
            pair.append((base_, F))
    AT = pd.DataFrame(att)
    AT.to_csv(OUTPUT_DIR / "step4_os_attrib.csv", index=False)
    sdr = real[allc].std()
    pr = []
    for base_, F in pair:
        for f in allc:
            h, o = F[f].to_numpy(float), feats_O[f].to_numpy(float)
            m_ = np.isfinite(h) & np.isfinite(o)
            pr.append({"set": {"mean": "mean-motion", "mc": "MC one draw"}[base_], "feature": f,
                       "bias_in_real_sd": float(np.mean(h[m_] - o[m_]) / sdr[f]), "sd_ratio_hyp_paired_real": float(np.std(h[m_]) / np.std(o[m_])),
                       "corr": float(np.corrcoef(h[m_], o[m_])[0, 1]), "rmse_in_real_sd": float(np.sqrt(np.mean((h[m_] - o[m_]) ** 2)) / sdr[f])})
    pd.DataFrame(pr).to_csv(OUTPUT_DIR / "step4_os_paired.csv", index=False)
    log(f"osdiag: attribution done ({time.perf_counter() - t0:.0f} s)\n{AT.to_string()}")


OS_DFEAT = [c for c in MFEAT if c != "role"]


def os_domain(H, real, cols, rng):
    """domain classifier hypothetical (label 1) vs real (0): OOF AUC by match fold + permutation AUC drop."""
    Xa = np.vstack([H[cols].to_numpy(float), real[cols].to_numpy(float)])
    ya = np.r_[np.ones(len(H)), np.zeros(len(real))]
    fa = np.r_[H["fold"].to_numpy(int), real["fold"].to_numpy(int)]
    ma = np.r_[H["match_id"].to_numpy(), real["match_id"].to_numpy()]
    w = np.where(ya == 1, 0.5 / ya.mean(), 0.5 / (1 - ya.mean()))
    oof, drop = np.full(len(ya), np.nan), np.zeros(len(cols))
    for k in sorted(np.unique(fa)):
        tr_, te_ = fa != k, fa == k
        clf = hgb("clf", P.STEP4_SEED.value, **P.STEP4_HGB_DEFAULT.value).fit(Xa[tr_], ya[tr_], sample_weight=w[tr_])
        oof[te_] = clf.predict_proba(Xa[te_])[:, 1]
        base = auc(oof[te_], ya[te_])
        for i in range(len(cols)):
            Xp = Xa[te_].copy()
            Xp[:, i] = Xp[rng.permutation(len(Xp)), i]
            drop[i] += (base - auc(clf.predict_proba(Xp)[:, 1], ya[te_])) * te_.sum() / len(ya)
    t = ci3(Boot(ma), lambda i: auc(oof[i], ya[i]))
    return t, dict(zip(cols, drop))


def os_receivers():
    M = pd.read_parquet(CACHE / "step4_motion_data.parquet")
    M = M[(M["end_src"] == "reception") & (M["role"] == ROLE["receiver"])]
    M = M[np.isfinite(M[OS_DFEAT + ["ve_par", "ve_perp"]].to_numpy(float)).all(1)].reset_index(drop=True)
    return M


class OSDonor:
    """receiver velocity at reception, LEARNED conditional distribution: the (ve_par, ve_perp) of one of the k real
    receivers nearest in the standardised pass/receiver features (OS_DFEAT), drawn uniformly."""

    def __init__(self, Mtr, k):
        from sklearn.neighbors import NearestNeighbors
        X = Mtr[OS_DFEAT].to_numpy(float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.k = int(min(k, len(X)))
        self.nn = NearestNeighbors(n_neighbors=self.k).fit((X - self.mu) / self.sd)
        self.Y = Mtr[["ve_par", "ve_perp"]].to_numpy(float)

    def neigh(self, F):
        # a missing contact input (undetected velocity) is imputed at the training mean (standardised 0)
        return self.nn.kneighbors(np.nan_to_num((F[OS_DFEAT].to_numpy(float) - self.mu) / self.sd), return_distance=False)

    def draw(self, J, rng):
        return self.Y[J[np.arange(len(J)), rng.integers(J.shape[1], size=len(J))]]


def os_energy(Y, J, Ytr):
    """energy score of the uniform k-donor predictive distribution (lower is better)."""
    tot = 0.0
    for c in range(0, len(Y), 64):
        S = Ytr[J[c:c + 64]]  # (n, k, 2)
        t1 = np.mean(np.linalg.norm(S - Y[c:c + 64, None, :], axis=2), 1)
        t2 = np.mean(np.linalg.norm(S[:, :, None, :] - S[:, None, :, :], axis=3), (1, 2))
        tot += float(np.sum(t1 - 0.5 * t2))
    return tot / len(Y)


def stage_osfit(n):
    """donor k per outer fold by inner grouped CV (energy score), + OOF validation of the receiver velocity at reception
    against the mean motion and the v4 MC draw (distribution of speed / heading on held-out real receptions)."""
    from scipy.stats import ks_2samp
    t0 = time.perf_counter()
    M = os_receivers()
    grid = list(P.STEP4_OS_DONOR_K_GRID.value)
    cv_rows, ks_, val = [], {}, []
    Mres = v4_motion_resid()
    cfg = json.load(open(CACHE / "step4_v4_scale.json"))
    rng = np.random.default_rng(P.STEP4_SEED.value + P.STEP4_OS_SEED_OFFSET.value + 1)
    for k in sorted(M["fold"].unique()):
        tr = M[M["fold"] != k].reset_index(drop=True)
        sc = {kk: [] for kk in grid}
        for j in sorted(tr["fold"].unique()):
            a, b = tr[tr["fold"] != j], tr[tr["fold"] == j]
            don = OSDonor(a, max(grid))
            Jall = don.neigh(b)
            for kk in grid:
                sc[kk].append(os_energy(b[["ve_par", "ve_perp"]].to_numpy(float), Jall[:, :kk], don.Y) * len(b))
        for kk in grid:
            cv_rows.append({"outer_fold": k, "k": kk, "energy_score": sum(sc[kk]) / len(tr)})
        kbest = min(grid, key=lambda kk: sum(sc[kk]))
        ks_[int(k)] = int(kbest)
        # OOF validation on the held-out receivers of fold k
        te = M[M["fold"] == k].reset_index(drop=True)
        don = OSDonor(tr, kbest)
        vd = don.draw(don.neigh(te), rng)
        with open(CACHE / f"step4_motion_model_f{k}.pkl", "rb") as fh:
            mods = pickle.load(fh)
        pr = motion_predict(mods, te)
        mu = np.column_stack([pr["ve_par"], pr["ve_perp"]])
        trr = Mres[(Mres["fold"] != k).to_numpy()].reset_index(drop=True)
        sm = v4_scale_fit(trr, cfg["scale"])
        ztr = trr[V4_RCOLS].to_numpy(float) / v4_scale_pred(sm, trr)
        pool = ztr[trr["role"].to_numpy() == ROLE["receiver"]]
        s_ = v4_scale_pred(sm, te)
        z = pool[rng.integers(len(pool), size=len(te))]
        imt = [MT.index("ve_par"), MT.index("ve_perp")]
        mc = mu + s_[:, imt] * z[:, imt]
        real = te[["ve_par", "ve_perp"]].to_numpy(float)
        for nm, V in (("real", real), ("mean motion", mu), ("v4 MC draw", mc), ("OS donor draw", vd)):
            sp, hd = np.hypot(V[:, 0], V[:, 1]), np.arctan2(V[:, 1], V[:, 0])
            val.append({"fold": k, "set": nm, "n": len(te), "speed_mean": sp.mean(), "speed_sd": sp.std(),
                        "speed_ks_vs_real": ks_2samp(sp, np.hypot(real[:, 0], real[:, 1])).statistic if nm != "real" else 0.0,
                        "ve_par_sd": V[:, 0].std(), "ve_perp_sd": V[:, 1].std(), "heading_abs_mean": np.abs(hd).mean(),
                        "corr_par_with_real": np.corrcoef(V[:, 0], real[:, 0])[0, 1]})
        log(f"osfit fold {k}: k* = {kbest} ({time.perf_counter() - t0:.0f} s)")
    pd.DataFrame(cv_rows).to_csv(OUTPUT_DIR / "step4_os_donor_cv.csv", index=False)
    V = pd.DataFrame(val)
    V.to_csv(OUTPUT_DIR / "step4_os_donor_val.csv", index=False)
    json.dump({"k": ks_, "n_receivers": int(len(M))}, open(CACHE / "step4_os_donor.json", "w"), indent=1)
    log(f"osfit: done {ks_}\n{V.groupby('set')[['speed_mean', 'speed_sd', 'speed_ks_vs_real', 've_par_sd', 've_perp_sd']].mean()}")


def stage_osstates(n):
    """fixed hypothetical success states (receiver velocity = OS donor draw) for every variant, on the chosen options
    (B1/B2/PT) and the B4 subsample; K = STEP4_OS_K draws, the same donor draw shared by the three variants."""
    t00 = time.perf_counter()
    cfg = json.load(open(CACHE / "step4_v4_scale.json"))
    dj = json.load(open(CACHE / "step4_os_donor.json"))
    op = pd.read_parquet(CACHE / "step4_hyp3_options.parquet")
    op["opt_row"] = np.arange(len(op))
    SF = pd.concat([pd.read_parquet(f_, columns=["opt_row"]) for f_ in sorted(CACHE.glob("step4_v4_subfeat_f[0-9].parquet"))])
    subrows = np.unique(SF["opt_row"])
    with open(CACHE / "step4_models_v3.pkl", "rb") as fh:
        m3 = pickle.load(fh)
    with open(CACHE / "step4_models3.pkl", "rb") as fh:
        m2 = pickle.load(fh)
    R3 = pd.read_parquet(CACHE / "step4_v3_real.parquet")
    nnx = OSNN(R3, m3)
    Mres = v4_motion_resid()
    Mrec = os_receivers()
    p3 = pd.read_parquet(CACHE / "step4_v3_pred_succ_iii.parquet", columns=["opt_row", "V3", "V2"]).set_index("opt_row")
    K, KS = P.STEP4_OS_K.value, P.STEP4_V4_SUB_DRAWS.value
    fsel = sorted(op["fold"].unique()) if FOLD_ARG == "all" else [int(x) for x in FOLD_ARG.split(",")]
    for k in fsel:
        t0 = time.perf_counter()
        rng = np.random.default_rng(P.STEP4_SEED.value + P.STEP4_OS_SEED_OFFSET.value + 10 + k)
        sel = (op["fold"] == k).to_numpy() & (op["is_receiver"].astype(bool).to_numpy() | np.isin(op["opt_row"], subrows))
        o = op[sel].reset_index(drop=True)
        pl = pd.read_parquet(CACHE / "step1c_players.parquet", columns=["match_id", "event_id", "player_id", "is_attacker",
                                                                         "is_passer", "x", "y", "vx", "vy", "is_detected"])
        pl = pl.merge(o[KEY].drop_duplicates(), on=KEY, how="inner")
        ev, E = event_arrays(pl)
        del pl
        e = o[KEY].merge(ev, on=KEY, how="left")["e"].to_numpy().astype(int)
        rs = np.full(len(o), -1, np.int16)
        hit = E["Apid"][e] == o["player_id"].to_numpy()[:, None]
        rs[hit.any(1)] = np.argmax(hit, 1)[hit.any(1)]
        gk = set().union(*(gk_ids(m) for m in o["match_id"].unique()))
        half = {m: load_match(m)["pitch_length"] / 2 for m in o["match_id"].unique()}
        dest = o[["dest_x_v2", "dest_y_v2"]].to_numpy(float)
        T = o["dest_T_v2"].to_numpy(float)
        lof = (o["traj"] == "lofted").to_numpy(float)
        b0 = o[["ball_x", "ball_y"]].to_numpy(float)
        hv = o["match_id"].map(half).to_numpy(float)
        with open(CACHE / f"step4_motion_model_f{k}.pkl", "rb") as fh:
            mods = pickle.load(fh)
        mv = move_players(E, e, rs, dest, T, lof, b0, gk, mods)
        AM, DM = mv["A"][1], mv["D"][1]
        tr = Mres[(Mres["fold"] != k).to_numpy()].reset_index(drop=True)
        sm = v4_scale_fit(tr, cfg["scale"])
        ztr = tr[V4_RCOLS].to_numpy(float) / v4_scale_pred(sm, tr)
        pool = {ro: ztr[tr["role"].to_numpy() == ro] for ro in ROLE.values()}
        del tr, ztr
        pp = {s_: v4_side_prep(E, s_, e, rs, dest, T, lof, b0, gk, mods, sm) for s_ in ("A", "D")}
        # receiver motion-frame features at contact (the donor's conditioning set)
        ok = np.flatnonzero(rs >= 0)
        X0 = E["A"][e[ok], rs[ok]].astype(float)
        Ad = np.hypot(E["A"][e[ok], :, 0] - dest[ok, None, 0], E["A"][e[ok], :, 1] - dest[ok, None, 1])
        rank = np.argsort(np.argsort(np.where(np.isnan(Ad), np.inf, Ad), 1), 1)[np.arange(len(ok)), rs[ok]].astype(float)
        Fr, ux, uy = motion_frame(X0[:, 0], X0[:, 1], X0[:, 2], X0[:, 3], dest[ok, 0], dest[ok, 1], b0[ok, 0], b0[ok, 1],
                                  T[ok], lof[ok], np.full(len(ok), float(ROLE["receiver"])), rank)
        don = OSDonor(Mrec[Mrec["fold"] != k], dj["k"][str(k)])
        J = don.neigh(Fr)
        cols3 = m3[k]["cols"]
        sub = np.flatnonzero(np.isin(o["opt_row"], subrows))
        Vm2, Vm3, Vc3 = (np.full((len(o), K), np.nan, np.float32) for _ in range(3))
        offs = {nm: np.zeros(len(o)) for nm in OS_SPACES}  # B4 flags for every row (subsample + chosen options)
        feat0 = {}
        chk = {"fold": k, "n_options": len(o), "n_sub": len(sub), "donor_k": don.k}
        for kk in range(-1, K):
            # MC players (all except the receiver velocity, which is replaced below)
            X = {}
            for s_ in ("A", "D"):
                q = pp[s_]
                if kk < 0:
                    X[s_] = None
                    continue
                z = np.full_like(q["mu"], np.nan)
                for ro in np.unique(q["role"]):
                    w = np.flatnonzero(q["role"] == ro)
                    z[w] = pool[ro][rng.integers(len(pool[ro]), size=len(w))]
                X[s_] = v4_apply(q, z)
            vd = don.draw(J, rng) if kk >= 0 else None
            out = {}
            for nm, A_, D_ in (("mean", AM, DM), ("mc", X["A"], X["D"])):
                if A_ is None:
                    continue
                A_ = A_.copy()
                A_[ok, rs[ok], 0], A_[ok, rs[ok], 1] = dest[ok, 0], dest[ok, 1]
                if vd is not None:
                    A_[ok, rs[ok], 2] = vd[:, 0] * ux - vd[:, 1] * uy
                    A_[ok, rs[ok], 3] = vd[:, 0] * uy + vd[:, 1] * ux
                out[nm] = features3(dest.astype(np.float32), A_, D_, rs, hv)
            F = out["mean"]
            v2_, v3_ = m2[k]["model"].predict(F[list(BASE)].to_numpy()), m3[k]["model"].predict(F[cols3].to_numpy())
            if kk < 0:  # reproduction check: no donor -> the stored mean-motion V
                ref = p3.loc[o["opt_row"].to_numpy()]
                chk["max_abs_dV2_nodonor_vs_stored"] = float(np.nanmax(np.abs(v2_ - ref["V2"].to_numpy())))
                chk["max_abs_dV3_nodonor_vs_stored"] = float(np.nanmax(np.abs(v3_ - ref["V3"].to_numpy())))
                log(f"  osstates fold {k}: check {chk}")
                continue
            Fc = out["mc"]
            Vm2[:, kk], Vm3[:, kk] = v2_, v3_
            Vc3[:, kk] = m3[k]["model"].predict(Fc[cols3].to_numpy())
            if kk < KS:
                offs["v2 (iii)"] += nnx.off(k, list(BASE), F[list(BASE)].to_numpy(float)) / KS
                offs["v3"] += nnx.off(k, cols3, F[cols3].to_numpy(float)) / KS
                offs["v4"] += nnx.off(k, cols3, Fc[cols3].to_numpy(float)) / KS
            if kk == 0:
                for nm, F_ in (("mean", F), ("mc", Fc)):
                    f0 = F_.iloc[sub].copy()
                    f0.insert(0, "opt_row", o["opt_row"].to_numpy()[sub])
                    feat0[nm] = f0
        np.savez(CACHE / f"step4_os_states_f{k}.npz", opt_row=o["opt_row"].to_numpy(), Vm2=Vm2, Vm3=Vm3, Vc3=Vc3,
                 sub_row=o["opt_row"].to_numpy()[sub], **{f"off_{nm.split()[0]}": offs[nm] for nm in OS_SPACES})
        for nm, f0 in feat0.items():
            f0.to_parquet(CACHE / f"step4_os_feat0_{nm}_f{k}.parquet", index=False)
        chk["seconds"] = time.perf_counter() - t0
        pd.DataFrame([chk]).to_csv(OUTPUT_DIR / f"step4_os_states_check_f{k}.csv", index=False)
        log(f"osstates fold {k}: done in {chk['seconds']:.0f} s; off shares " +
            str({nm: round(float(v[sub].mean()), 4) for nm, v in offs.items()}))
        del pp, E, mv, AM, DM
        gc.collect()
    log(f"osstates: total {time.perf_counter() - t00:.0f} s")


def os_rule(tag, VH, NNo, cc, q, E_, Zg, Zs, xc, b5, inv, C, bC, bq, bN, informative):
    """the PT.0 rule, unchanged: B1, B2, B4 (section-0 form), B5, PT (primary); eligible -> min c2 error; else fewest
    failures then c2 error. VH: variant -> V_hyp on cc; q-columns: variant -> V on q; NNo: variant -> off flags."""
    crit, sel = [], []
    zz, sn = q["Zsmooth_succ_v2"].to_numpy(float), q["sc_net"].to_numpy(float)
    for nm in OS_SPACES:
        Vh = VH[nm]
        err = ci3(bC, lambda i: np.mean(np.abs(Vh[i] - E_[i])))
        c2 = {zn: ci3(bC, lambda i: np.mean(np.abs(Vh[i] - E_[i]) - np.abs(Z[i] - E_[i]))) for zn, Z in (("Zgrid", Zg), ("Zsmooth", Zs))}
        a_ = q[f"Vq_{nm}"].to_numpy(float)
        t2 = ci3(bq, lambda i: spearman(a_[i], sn[i]) - spearman(zz[i], sn[i]))
        o_ = NNo[nm]
        t4 = ci3(bN, lambda i: np.mean(o_[i]) - (1 - P.STEP4_NN_Q.value))
        fe, be = mom_slope(inv, C, Vh - E_, Zs, xc)
        tb = pci(fe, be)
        mdl = "v2" if nm == "v2 (iii)" else "v3"
        res = {"B1": all(c2[z][2] < 0 for z in c2), "B2": t2[1] > 0, "B4": t4[1] <= 0, "B5": b5[mdl],
               "PT": (tb[1] <= 0 <= tb[2]) if informative else True}
        for cr, t, ps in (("B1 c2 vs Zgrid", c2["Zgrid"], c2["Zgrid"][2] < 0), ("B1 c2 vs Zsmooth", c2["Zsmooth"], c2["Zsmooth"][2] < 0),
                          ("B2 dSpearman vs Zsmooth", t2, t2[1] > 0), ("B4 off-support excess over 0.05", t4, t4[1] <= 0),
                          ("B5 (a)+(d) [file]", (np.nan,) * 3, b5[mdl]), ("PT b (primary)", tb, res["PT"]),
                          ("c2 error mean|V_hyp - EPV_real|", err, np.nan)):
            crit.append({"states": tag, "variant": nm, "criterion": cr, "est": t[0], "lo": t[1], "hi": t[2], "pass": ps,
                         "detail": f"share {o_.mean():.4f}" if cr.startswith("B4") else ""})
        sel.append({"states": tag, "variant": nm, **res, "n_fail": int(sum(not v for v in res.values())), "c2_error": err[0],
                    "eligible": all(res.values())})
    S = pd.DataFrame(sel)
    el = S[S["eligible"]]
    choice, validated = (el.sort_values("c2_error")["variant"].iloc[0], True) if len(el) else \
        (S.sort_values(["n_fail", "c2_error"])["variant"].iloc[0], False)
    S["chosen"], S["validated"] = S["variant"] == choice, (S["variant"] == choice) & validated
    two = S.sort_values("c2_error")["variant"].iloc[:2].tolist()
    a, b = VH[two[0]], VH[two[1]]
    t = ci3(bC, lambda i: np.mean(np.abs(a[i] - E_[i]) - np.abs(b[i] - E_[i])))
    diff = {"states": tag, "best": two[0], "second": two[1], "d_c2_best_minus_second": t[0], "lo": t[1], "hi": t[2],
            "ci_excludes_0": not (t[1] <= 0 <= t[2])}
    return pd.DataFrame(crit), S, diff, choice, validated


def stage_osrep(n):
    t_rep = time.perf_counter()
    op, cc, RR, HH, R3, p3 = pt_base_tables()
    with open(CACHE / "step4_models_v3.pkl", "rb") as fh:
        m3 = pickle.load(fh)
    M = pd.read_parquet(CACHE / "step4_pt_mech.parquet", columns=["opt_row", "x_contact"])
    assert (M["opt_row"].to_numpy() == cc["opt_row"].to_numpy()).all()
    xc = M["x_contact"].to_numpy(float)
    E_ = RR["y"].to_numpy(float)
    Zs, Zg = cc["Zsmooth_succ_v2"].to_numpy(float), cc["Zgrid_succ_v2"].to_numpy(float)
    inv, C = boot_counts(cc["match_id"].to_numpy())
    bC = Boot(cc["match_id"])
    fz, bz = mom_slope(inv, C, Zs - E_, Zs, xc)
    tz = pci(fz, bz)
    informative = not (tz[1] <= 0 <= tz[2])
    # ---- fixed states
    Z_ = [np.load(f_) for f_ in sorted(CACHE.glob("step4_os_states_f[0-9].npz"))]
    orow = np.concatenate([z["opt_row"] for z in Z_])
    Vos = {nm: pd.Series(np.concatenate([z[c] for z in Z_]).astype(float).mean(1), index=orow)
           for nm, c in (("v2 (iii)", "Vm2"), ("v3", "Vm3"), ("v4", "Vc3"))}
    OFF = {nm: pd.Series(np.concatenate([z[f"off_{nm.split()[0]}"] for z in Z_]), index=orow) for nm in OS_SPACES}
    subrow = np.sort(np.concatenate([z["sub_row"] for z in Z_]))
    Kr = []
    Kh = P.STEP4_OS_K.value // 2
    chs = cc["opt_row"].to_numpy()
    for nm, c in (("v2 (iii)", "Vm2"), ("v3", "Vm3"), ("v4", "Vc3")):
        A_ = pd.DataFrame(np.concatenate([z[c] for z in Z_]).astype(float), index=orow).loc[chs].to_numpy()
        d_ = np.mean(np.abs(A_[:, :Kh].mean(1) - A_.mean(1)))
        sdb = np.std(A_.mean(1))
        Kr.append({"variant": nm, "K_half": Kh, "K": P.STEP4_OS_K.value, "mean_abs_dE": d_, "sd_between_option": sdb,
                   "ratio": d_ / sdb, "pass_rule": d_ / sdb < P.STEP4_V4_K_TOL.value})
    tabs = {"K": pd.DataFrame(Kr)}
    # ---- original-state B4 flags (exactly the ptest computation) on the same subsample
    nnx = OSNN(R3, m3)
    SF = pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob("step4_v4_subfeat_f[0-9].parquet"))], ignore_index=True)
    SF["fold"] = op["fold"].to_numpy()[SF["opt_row"].to_numpy()]
    rows = []
    for k in sorted(m3):
        s_ = SF[SF["fold"] == k]
        uo = np.unique(s_["opt_row"])
        cols = m3[k]["cols"]
        rows.append(pd.DataFrame({"opt_row": uo, "v2 (iii)": nnx.off(k, list(BASE), p3.loc[uo][list(BASE)].to_numpy(float)),
                                  "v3": nnx.off(k, cols, p3.loc[uo][cols].to_numpy(float)),
                                  "v4": pd.Series(nnx.off(k, cols, s_[cols].to_numpy(float))).groupby(s_["opt_row"].to_numpy()).mean().loc[uo].to_numpy()}))
    NN0 = pd.concat(rows, ignore_index=True).set_index("opt_row").loc[subrow]
    bN = Boot(op.loc[subrow, "match_id"].to_numpy())
    # ---- B2 set, as ptest
    pm = pd.read_parquet(CACHE / "step4_fit3_real.parquet", columns=["match_id", "event_id", "pass_reception_epv_for",
                                                                    "pass_reception_epv_against"]).drop_duplicates(KEY)
    ex_p = op[op["is_receiver"].astype(bool)].merge(pm, on=KEY, how="left")
    ex_p["sc_net"] = ex_p["pass_reception_epv_for"] - ex_p["pass_reception_epv_against"]
    q = ex_p[ex_p["sc_net"].notna() & ex_p["V_success_v4"].notna() & ex_p["V_success_v3"].notna()
             & ex_p["V_success_iii"].notna()].reset_index(drop=True)
    q = q[np.isin(q["opt_row"], orow)].reset_index(drop=True)
    bq = Boot(q["match_id"])
    a2 = pd.read_csv(OUTPUT_DIR / "step4_v2_a.csv")
    d2 = pd.read_csv(OUTPUT_DIR / "step4_v2_d.csv")
    b3 = pd.read_csv(OUTPUT_DIR / "step4_v3_B.csv")
    b5 = {"v2": bool(a2.loc[a2["reference"].isin(["Zgrid", "Zsmooth"]), "dMSE_hi"].lt(0).all()) and bool((d2["hi"] < 1).all()),
          "v3": bool(b3.loc[b3["criterion"].str.startswith("B5a dMSE V3 - Z"), "hi"].lt(0).all())
          and bool(b3.loc[b3["criterion"].str.startswith("B5d"), "hi"].lt(1).all())}
    out_c, out_s, out_d, ch = [], [], [], {}
    for tag in ("original states (PT)", "OS fixed states"):
        if tag.startswith("original"):
            VH = {"v2 (iii)": cc["V_success_iii"].to_numpy(float), "v3": cc["V_success_v3"].to_numpy(float), "v4": cc["V_success_v4"].to_numpy(float)}
            for nm, c in (("v2 (iii)", "V_success_iii"), ("v3", "V_success_v3"), ("v4", "V_success_v4")):
                q[f"Vq_{nm}"] = q[c]
            NNo = {nm: NN0[nm].to_numpy(float) for nm in OS_SPACES}
        else:
            VH = {nm: Vos[nm].loc[chs].to_numpy() for nm in OS_SPACES}
            for nm in OS_SPACES:
                q[f"Vq_{nm}"] = Vos[nm].loc[q["opt_row"].to_numpy()].to_numpy()
            NNo = {nm: OFF[nm].loc[subrow].to_numpy(float) for nm in OS_SPACES}
        c_, s_, d_, choice, val = os_rule(tag, VH, NNo, cc, q, E_, Zg, Zs, xc, b5, inv, C, bC, bq, bN, informative)
        out_c.append(c_), out_s.append(s_), out_d.append(d_)
        ch[tag] = (choice, val)
    tabs["sel_crit"], tabs["sel"], tabs["c2diff"] = pd.concat(out_c), pd.concat(out_s), pd.DataFrame(out_d)
    # ---- B4 breakdowns before / after (descriptive)
    B = op.loc[subrow, ["opt_row", "is_receiver", "offside", "dist", "traj", "p", "match_id"]].reset_index(drop=True)
    B["dist_q"] = pd.qcut(B["dist"], P.STEP4_PT_NBINS.value, labels=False) + 1
    B["p_q"] = pd.qcut(B["p"], P.STEP4_PT_NBINS.value, labels=False) + 1
    for nm in OS_SPACES:
        B[f"before_{nm}"], B[f"after_{nm}"] = NN0[nm].to_numpy(float), OFF[nm].loc[subrow].to_numpy(float)
    br = []
    for g in ("is_receiver", "offside", "traj", "dist_q", "p_q"):
        for lev, G_ in B.groupby(g):
            br.append({"by": g, "level": lev, "n": len(G_), **({"dist_mean": G_["dist"].mean()} if g == "dist_q" else {}),
                       **{c: G_[c].mean() for c in B.columns if c.startswith(("before_", "after_"))}})
    # executed-pass set (where the real reception exists): off share of the chosen options' states
    ps_ = {"by": "executed pass set (B1/PT, chosen options)", "level": "all", "n": len(cc)}
    for nm in OS_SPACES:
        ps_[f"after_{nm}"] = float(OFF[nm].loc[chs].mean())
    br.append(ps_)
    tabs["b4_breakdown"] = pd.DataFrame(br)
    # ---- domain classifier on the fixed states (draw 0), same form as osdiag
    real = R3[R3["state_ok"] & R3["y"].notna()]
    rng = np.random.default_rng(P.STEP4_SEED.value + P.STEP4_OS_SEED_OFFSET.value)
    allc = list(m3[0]["cols"])
    dom, imp = [], []
    for nm, src, cols in (("v2 (iii)", "mean", list(BASE)), ("v3", "mean", allc), ("v4", "mc", allc)):
        H = pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob(f"step4_os_feat0_{src}_f[0-9].parquet"))], ignore_index=True)
        H["fold"], H["match_id"] = op.loc[H["opt_row"], "fold"].to_numpy(), op.loc[H["opt_row"], "match_id"].to_numpy()
        t, dr = os_domain(H, real, cols, rng)
        dom.append({"space": nm, "states": "OS fixed", "auc_oof": t[0], "lo": t[1], "hi": t[2]})
        imp += [{"space": nm, "feature": f, "auc_drop": v} for f, v in dr.items()]
    d0 = pd.read_csv(OUTPUT_DIR / "step4_os_domain.csv").assign(states="original")
    tabs["domain_fixed"] = pd.concat([d0, pd.DataFrame(dom)], ignore_index=True)
    tabs["domain_fixed_imp"] = pd.DataFrame(imp).sort_values(["space", "auc_drop"], ascending=[True, False])
    for k_, t_ in tabs.items():
        t_.to_csv(OUTPUT_DIR / f"step4_os_{k_}.csv", index=False)
    crow = [{"name": nm, "value": str(getattr(P, nm).value), "tag": getattr(P, nm).tag, "why": getattr(P, nm).why}
            for nm in dir(P) if nm.startswith("STEP4_OS_")]
    dj = json.load(open(CACHE / "step4_os_donor.json"))
    crow.append({"name": "learned: donor k per outer fold", "value": json.dumps(dj["k"]), "tag": "LEARNED", "why": "step4_os_donor_cv.csv"})
    pd.DataFrame(crow).to_csv(OUTPUT_DIR / "step4_os_constants.csv", index=False)
    # ---- md
    att = pd.read_csv(OUTPUT_DIR / "step4_os_attrib.csv")
    md = (OUTPUT_DIR / "step4_value.md").read_text(encoding="utf-8")
    s_m, e_m = "<!-- OS RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage osrep -->", "<!-- OS END -->"
    i, j = md.index(s_m) + len(s_m), md.index(e_m)
    L = [f"\n\n_OS results generated {time.strftime('%Y-%m-%d %H:%M')}. Every number below is [MEASURED] from `outputs/step4_os_*.csv`._\n",
         "\n### OS.4 Diagnosis tables\n", "Paired construction attribution (executed pass set; off-support share of the state, "
         "v2 BASE space and v3 space):\n", md_table(att, d=4),
         "\nPaired hypothetical vs real reception, per feature (`step4_os_paired.csv`, largest RMSE first):\n",
         md_table(pd.read_csv(OUTPUT_DIR / "step4_os_paired.csv").sort_values("rmse_in_real_sd", ascending=False).head(12), d=3),
         "\nDomain classifier hypothetical vs real (original and fixed states):\n", md_table(tabs["domain_fixed"], d=4),
         "\nTop permutation importances (original states, `step4_os_domain_imp.csv`):\n",
         md_table(pd.read_csv(OUTPUT_DIR / "step4_os_domain_imp.csv").groupby("space").head(5), d=4),
         "\nReceiver velocity at reception, OOF on held-out real receivers (`step4_os_donor_val.csv`, fold means):\n",
         md_table(pd.read_csv(OUTPUT_DIR / "step4_os_donor_val.csv").groupby("set").mean(numeric_only=True).drop(columns=["fold"]).reset_index(), d=3),
         "\n### OS.5 Results with the fixed states\n", "K check (v4 K rule on E_K/2 vs E_K, chosen options):\n", md_table(tabs["K"], d=5),
         "\nB4 off-support share before / after, breakdown (descriptive):\n", md_table(tabs["b4_breakdown"], d=4),
         "\nCriteria per variant (PT.0 rule unchanged), original and fixed states:\n", md_table(tabs["sel_crit"], d=6),
         "\n", md_table(tabs["sel"], d=6), "\nc2 error difference between the two best variants (paired, match bootstrap):\n",
         md_table(tabs["c2diff"], d=6),
         f"\nPT power check (zone fails the primary): **{informative}**.\n",
         "\n**Rule outcome.** " + "; ".join(f"{t_}: **{c_}** ({'validated' if v_ else 'NOT validated, provisional by fewest failures then c2'})"
                                           for t_, (c_, v_) in ch.items()) + ".\n",
         f"\n_osrep runtime {time.perf_counter() - t_rep:.0f} s._\n"]
    (OUTPUT_DIR / "step4_value.md").write_text(md[:i] + "\n".join(L) + "\n" + md[j:], encoding="utf-8")
    log(f"osrep: done {ch}")


# ================================================================================================ BA / v4j
# B4 amendment (B4a / B4b) and v4 with joint donor sampling (v4j). Pre-registration: outputs/step4_value.md BA.0
# (written before any BA / v4j number). Constants: STEP4_JD_* (params.py).
JD_FEATS = list(P.STEP4_JD_DONOR_FEATS.value)
JD_ALL = ("v2 (iii)", "v3", "v4", "v4j")


def jd_feats(A, D, n):
    """pass-level donor features (STEP4_JD_DONOR_FEATS) from player rows (columns i = pass index, role, rank, MFEAT)."""
    out = np.full((n, len(JD_FEATS)), np.nan)

    def put(rows, cols, names):
        i = rows["i"].to_numpy(int)
        for c, nm in zip(cols, names):
            out[i, JD_FEATS.index(nm)] = rows[c].to_numpy(float)
    put(A.drop_duplicates("i"), ["T", "lofted", "dest_x", "dest_y"], ["T", "lofted", "dest_x", "dest_y"])
    put(A[A["role"] == ROLE["receiver"]].drop_duplicates("i"), ["v_par", "v_perp", "d_dest"],
        ["rec_v_par", "rec_v_perp", "rec_d_dest"])
    put(A[A["role"] == ROLE["passer"]].drop_duplicates("i"), ["d_dest"], ["dist"])
    Ds = D.sort_values(["i", "rank"], kind="stable").reset_index(drop=True)
    first = ~Ds["i"].duplicated().to_numpy()
    put(Ds[first], ["d_dest", "d_path", "v_par", "v_perp"], ["nd_d_dest", "nd_d_path", "nd_v_par", "nd_v_perp"])
    put(Ds[~first].drop_duplicates("i"), ["d_dest"], ["nd2_d_dest"])
    put(A[A["role"] == ROLE["attacker"]].sort_values(["i", "rank"], kind="stable").drop_duplicates("i"), ["d_dest"],
        ["na_d_dest"])
    return out


def jd_train(tr, sm):
    """per pass of tr (motion rows, index reset): canonical-slot residual arrays (z and raw r), donor features, the
    receiver + nearest-defender 8-vectors (r, z, s) and the donor eligibility (reception, both finite)."""
    s_ = v4_scale_pred(sm, tr)
    R = tr[V4_RCOLS].to_numpy(float)
    Z = R / s_
    g = tr.groupby(KEY).ngroup().to_numpy()
    npass = int(g.max()) + 1
    out = {"g": g, "npass": npass, "z": Z}
    att = tr["is_attacker"].astype(bool).to_numpy()
    sl = tr["slot"].to_numpy()
    for nm, X in (("Z", Z), ("R", R)):
        for side, flag in (("A", True), ("D", False)):
            m_ = (att == flag) & (sl < V4_NS)
            S = np.full((npass, V4_NS, len(MT)), np.nan, np.float32)
            S[g[m_], sl[m_]] = X[m_]
            out[nm + side] = S
    rows = tr[["role", "rank"] + [c for c in MFEAT if c not in ("role", "rank")]].assign(i=g)
    out["F"] = jd_feats(rows[att], rows[~att], npass)
    rec = rows[rows["role"].to_numpy() == ROLE["receiver"]].drop_duplicates("i")
    nd = rows[~att].sort_values(["i", "rank"], kind="stable").drop_duplicates("i")
    for nm, X in (("r8", R), ("z8", Z), ("s8", s_)):
        Y = np.full((npass, 8), np.nan)
        Y[rec["i"].to_numpy(), :4] = X[rec.index.to_numpy()]
        Y[nd["i"].to_numpy(), 4:] = X[nd.index.to_numpy()]
        out[nm] = Y
    first = pd.DataFrame({"g": g, "end": tr["end_src"].to_numpy(), "m": tr["match_id"].to_numpy()}).drop_duplicates("g").sort_values("g")
    out["match"] = first["m"].to_numpy()
    out["donor_ok"] = np.isfinite(out["r8"]).all(1) & (first["end"].to_numpy() == "reception")
    return out


class JDDonor:
    """k most similar training passes (standardised Euclidean on JD_FEATS; missing input = training mean)."""

    def __init__(self, F, ok, k):
        from sklearn.neighbors import NearestNeighbors
        self.idx = np.flatnonzero(ok)
        X = F[self.idx]
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9
        self.k = int(min(k, len(self.idx)))
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(np.nan_to_num((X - self.mu) / self.sd))

    def neigh(self, F):
        return self.idx[self.nn.kneighbors(np.nan_to_num((F - self.mu) / self.sd), return_distance=False)]


def jd_energy(Y, S):
    """energy score of the uniform sample S (n, k, d) for the observations Y (n, d); mean over rows (lower = better)."""
    ch, tot = P.STEP4_JD_ENERGY_CHUNK.value, 0.0
    for c in range(0, len(Y), ch):
        s, y = S[c:c + ch], Y[c:c + ch]
        t1 = np.linalg.norm(s - y[:, None, :], axis=2).mean(1)
        t2 = np.linalg.norm(s[:, :, None, :] - s[:, None, :, :], axis=3).mean((1, 2))
        tot += float(np.sum(t1 - 0.5 * t2))
    return tot / len(Y)


def stage_jdfit(n):
    """donor k and residual scaling per outer fold: inner grouped CV (training folds only) on the energy score of the
    receiver + nearest-defender residual 8-vector of held-out real passes; scale model refitted per inner fold."""
    t0 = time.perf_counter()
    cfg = json.load(open(CACHE / "step4_v4_scale.json"))
    Mres = v4_motion_resid()
    grid, cands = list(P.STEP4_JD_K_GRID.value), list(P.STEP4_JD_SCALE_CANDIDATES.value)
    fsel = sorted(Mres["fold"].unique()) if FOLD_ARG == "all" else [int(x) for x in FOLD_ARG.split(",")]
    for k in fsel:
        tr = Mres[Mres["fold"] != k].reset_index(drop=True)
        rows, sc, ntot = [], {(c, kk): 0.0 for c in cands for kk in grid}, 0
        for j in sorted(tr["fold"].unique()):
            a, b = tr[tr["fold"] != j].reset_index(drop=True), tr[tr["fold"] == j].reset_index(drop=True)
            sm = v4_scale_fit(a, cfg["scale"])
            Ta, Tb = jd_train(a, sm), jd_train(b, sm)
            don = JDDonor(Ta["F"], Ta["donor_ok"], max(grid))
            te = np.flatnonzero(Tb["donor_ok"])
            J = don.neigh(Tb["F"][te])
            rms = np.sqrt(np.mean(Ta["r8"][Ta["donor_ok"]] ** 2, 0))
            Y = Tb["r8"][te] / rms
            for kk in grid:
                for c in cands:
                    S = Ta["r8"][J[:, :kk]] if c == "raw" else Ta["z8"][J[:, :kk]] * Tb["s8"][te][:, None, :]
                    e_ = jd_energy(Y, S / rms)
                    sc[(c, kk)] += e_ * len(te)
                    rows.append({"outer_fold": k, "inner_fold": j, "cand": c, "k": kk, "n": len(te), "energy": e_})
            ntot += len(te)
            log(f"jdfit outer {k} inner {j}: {len(te)} held-out passes ({time.perf_counter() - t0:.0f} s)")
            del Ta, Tb, a, b
            gc.collect()
        best = min(sc, key=sc.get)
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"step4_jd_cv_f{k}.csv", index=False)
        json.dump({"fold": int(k), "cand": best[0], "k": int(best[1]),
                   "energy": {f"{c}|{kk}": v / ntot for (c, kk), v in sc.items()}},
                  open(CACHE / f"step4_jd_fit_f{k}.json", "w"), indent=1)
        log(f"jdfit outer {k}: chosen {best} ({time.perf_counter() - t0:.0f} s)")


def stage_jdstates(n):
    """v4j states: per option K_max draws of whole-pass donor residuals; V3 / V2; B4 flags (v3 space) for every option
    over the first STEP4_V4_SUB_DRAWS draws; drawn and real receiver x nearest-defender z for J1."""
    cfg = json.load(open(CACHE / "step4_v4_scale.json"))
    pl = pd.read_parquet(CACHE / "step1c_players.parquet")
    op = pd.read_parquet(CACHE / "step4_hyp3_options.parquet")
    op["opt_row"] = np.arange(len(op))
    ev, E = event_arrays(pl)
    del pl
    gc.collect()
    e = op[KEY].merge(ev, on=KEY, how="left")["e"].to_numpy().astype(int)
    rs = np.full(len(op), -1, np.int16)
    hit = E["Apid"][e] == op["player_id"].to_numpy()[:, None]
    rs[hit.any(1)] = np.argmax(hit, 1)[hit.any(1)]
    gk = set().union(*(gk_ids(m) for m in op["match_id"].unique()))
    half = {m: load_match(m)["pitch_length"] / 2 for m in op["match_id"].unique()}
    Mres = v4_motion_resid()
    with open(CACHE / "step4_models_v3.pkl", "rb") as fh:
        m3 = pickle.load(fh)
    with open(CACHE / "step4_models3.pkl", "rb") as fh:
        m2 = pickle.load(fh)
    p3 = pd.read_parquet(CACHE / "step4_v3_pred_succ_iii.parquet", columns=["opt_row", "V3", "V2"]).set_index("opt_row")
    nnx = OSNN(pd.read_parquet(CACHE / "step4_v3_real.parquet"), m3)
    fsel = sorted(op["fold"].unique()) if FOLD_ARG == "all" else [int(x) for x in FOLD_ARG.split(",")]
    fall = list(BASE) + EXTRA3 + [f"{a}_{r:g}" for r in V3F_RGRID for a in ("press_n", "n_def_cone")]
    K, KS = V4_KMAX, P.STEP4_V4_SUB_DRAWS.value
    for k in fsel:
        t0 = time.perf_counter()
        jf = json.load(open(CACHE / f"step4_jd_fit_f{k}.json"))
        raw = jf["cand"] == "raw"
        rng = np.random.default_rng(P.STEP4_SEED.value + P.STEP4_JD_SEED_OFFSET.value + k)
        with open(CACHE / f"step4_motion_model_f{k}.pkl", "rb") as fh:
            mods = pickle.load(fh)
        tr = Mres[(Mres["fold"] != k).to_numpy()].reset_index(drop=True)
        sm = v4_scale_fit(tr, cfg["scale"])
        Tt = jd_train(tr, sm)
        pool = {ro: Tt["z"][tr["role"].to_numpy() == ro] for ro in ROLE.values()}
        don = JDDonor(Tt["F"], Tt["donor_ok"], jf["k"])
        Te = jd_train(Mres[(Mres["fold"] == k).to_numpy()].reset_index(drop=True), sm)  # held-out real OOF z (J1)
        okr = np.isfinite(Te["z8"]).all(1)
        zr_real, mid_real = Te["z8"][okr].astype(np.float32), Te["match"][okr]
        del tr, Te
        gc.collect()
        r = np.flatnonzero((op["fold"] == k).to_numpy())
        if n:
            r = r[np.isin(op.loc[r, "match_id"].to_numpy(), op.loc[r, "match_id"].unique()[:1])]
        nr = len(r)
        er, rr = e[r], rs[r]
        dest = op.loc[r, ["dest_x_v2", "dest_y_v2"]].to_numpy(float)
        T = op.loc[r, "dest_T_v2"].to_numpy(float)
        lof = (op.loc[r, "traj"] == "lofted").to_numpy(float)
        b0 = op.loc[r, ["ball_x", "ball_y"]].to_numpy(float)
        hv = op.loc[r, "match_id"].map(half).to_numpy(float)
        pp = {s_: v4_side_prep(E, s_, er, rr, dest, T, lof, b0, gk, mods, sm) for s_ in ("A", "D")}
        Fo = jd_feats(pp["A"]["F"].assign(i=pp["A"]["ii"]), pp["D"]["F"].assign(i=pp["D"]["ii"]), nr)
        J = don.neigh(Fo)
        # receiver row and nearest-defender (min rank) row of every option
        qa, qd = pp["A"], pp["D"]
        rec_row = np.full(nr, -1)
        w = np.flatnonzero(qa["role"] == ROLE["receiver"])
        rec_row[qa["ii"][w]] = w
        o_ = np.lexsort((qd["F"]["rank"].to_numpy(), qd["ii"]))
        f_ = o_[~pd.Series(qd["ii"][o_]).duplicated().to_numpy()]
        nd_row = np.full(nr, -1)
        nd_row[qd["ii"][f_]] = f_
        chm = op.loc[r, "is_receiver"].astype(bool).to_numpy()
        ich = np.flatnonzero(chm & (rec_row >= 0) & (nd_row >= 0))
        log(f"jdstates fold {k}: {nr} options, donor k {don.k} ({jf['cand']}), prep {time.perf_counter() - t0:.0f} s")
        cols3 = m3[k]["cols"]
        V3d, V2d = np.full((nr, K), np.nan, np.float32), np.full((nr, K), np.nan, np.float32)
        nnq, offv = np.zeros(nr), np.zeros(nr)
        zrec, znd = np.full((len(ich), K, 4), np.nan, np.float32), np.full((len(ich), K, 4), np.nan, np.float32)
        ch_f, nfb, nkey = [], {"A": 0, "D": 0}, {"rec": 0, "nd": 0}
        for kk in range(-1, K):
            dj = J[np.arange(nr), rng.integers(J.shape[1], size=nr)]
            X, zz = {}, {}
            for s_ in ("A", "D"):
                q = pp[s_]
                if kk < 0:
                    z = np.zeros_like(q["mu"])
                else:
                    z = Tt[("R" if raw else "Z") + s_][dj[q["ii"]], np.minimum(q["slot"], V4_NS - 1)].astype(float)
                    z[q["slot"] >= V4_NS] = np.nan
                    if raw:
                        z = z / q["s"]
                    miss = ~np.isfinite(z).all(1)
                    nfb[s_] += int(miss.sum())
                    if s_ == "A":
                        nkey["rec"] += int(miss[rec_row[rec_row >= 0]].sum())
                    else:
                        nkey["nd"] += int(miss[nd_row[nd_row >= 0]].sum())
                    for ro in np.unique(q["role"][miss]):
                        w = np.flatnonzero(miss & (q["role"] == ro))
                        z[w] = pool[ro][rng.integers(len(pool[ro]), size=len(w))]
                X[s_], zz[s_] = v4_apply(q, z), z
            A3 = X["A"]
            ok = np.flatnonzero(rr >= 0)
            A3[ok, rr[ok], 0], A3[ok, rr[ok], 1] = dest[ok, 0], dest[ok, 1]
            F = features3(dest.astype(np.float32), A3, X["D"], rr, hv)
            v3_, v2_ = m3[k]["model"].predict(F[cols3].to_numpy()), m2[k]["model"].predict(F[list(BASE)].to_numpy())
            if kk < 0:
                ref = p3.loc[op.loc[r, "opt_row"].to_numpy()]
                chk = {"fold": k, "max_abs_dV3_zero_vs_v3": float(np.nanmax(np.abs(v3_ - ref["V3"].to_numpy()))),
                       "max_abs_dV2_zero_vs_v3": float(np.nanmax(np.abs(v2_ - ref["V2"].to_numpy())))}
                log(f"  zero-residual check {chk}")
                continue
            V3d[:, kk], V2d[:, kk] = v3_, v2_
            zrec[:, kk], znd[:, kk] = zz["A"][rec_row[ich]], zz["D"][nd_row[ich]]
            fc = F.loc[chm, fall].copy()
            fc.insert(0, "opt_row", op.loc[r, "opt_row"].to_numpy()[chm])
            fc["draw"] = kk
            ch_f.append(fc)
            if kk < KS:
                d, _, _, g = nnx.query(k, cols3, F[cols3].to_numpy(float))
                nnq += d / g["q"] / KS
                offv += (d > g["q"]) / KS
            if kk in (0, 7, 31):
                log(f"  draw {kk} ({time.perf_counter() - t0:.0f} s)")
        npl = len(pp["A"]["mu"]) + len(pp["D"]["mu"])
        chk.update({"n_options": nr, "n_players": npl, "donor_k": don.k, "scaling": jf["cand"],
                    "fallback_share": (nfb["A"] + nfb["D"]) / max(1, K * npl),
                    "fallback_share_receiver": nkey["rec"] / max(1, K * int((rec_row >= 0).sum())),
                    "fallback_share_nearest_def": nkey["nd"] / max(1, K * int((nd_row >= 0).sum()))})
        np.savez(CACHE / f"step4_jd_draws_f{k}{SFX}.npz", opt_row=op.loc[r, "opt_row"].to_numpy(), V3=V3d, V2=V2d,
                 nnq=nnq, off=offv, ch_row=op.loc[r, "opt_row"].to_numpy()[ich], zrec=zrec, znd=znd, zr_real=zr_real,
                 mid_real=mid_real)
        pd.concat(ch_f, ignore_index=True).to_parquet(CACHE / f"step4_jd_chfeat_f{k}{SFX}.parquet", index=False)
        chk["seconds"] = time.perf_counter() - t0
        pd.DataFrame([chk]).to_csv(OUTPUT_DIR / f"step4_jd_states_check_f{k}{SFX}.csv", index=False)
        log(f"jdstates fold {k}: done {chk}")
        del pp, Tt, pool, V3d, V2d, ch_f, J, Fo
        gc.collect()


def jd_corr_moments(inv, nu, A, B):
    """per-match moments for the 4 x 4 Pearson correlations of A (n, 4) vs B (n, 4): (nu, 4, 4, 6)."""
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    A, B, inv = A[ok].astype(float), B[ok].astype(float), inv[ok]
    S = np.zeros((nu, 4, 4, 6))
    for i in range(4):
        for j in range(4):
            x, y = A[:, i], B[:, j]
            for c, v in enumerate((np.ones_like(x), x, y, x * x, y * y, x * y)):
                S[:, i, j, c] = np.bincount(inv, v, nu)
    return S


def jd_corr(S):
    n, sx, sy, sxx, syy, sxy = (S[..., c] for c in range(6))
    cov = sxy / n - sx * sy / n ** 2
    return cov / np.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2))


def jd_rule(tag, names, VH, VQ, OFH, OFR, full, q, E_, Zg, Zs, xc, b5, inv, C, bC, bq, informative):
    """PT.0 rule with B4 -> B4a (BA.0): B1, B2, B4a, B5, PT; eligible -> min c2 error; else fewest failures then c2."""
    crit, sel = [], []
    zz, sn = q["Zsmooth_succ_v2"].to_numpy(float), q["sc_net"].to_numpy(float)
    for nm in names:
        Vh, a_, dh = VH[nm], VQ[nm], OFH[nm] - OFR[nm]
        err = ci3(bC, lambda i: np.mean(np.abs(Vh[i] - E_[i])))
        c2 = {zn: ci3(bC, lambda i: np.mean(np.abs(Vh[i] - E_[i]) - np.abs(Z[i] - E_[i]))) for zn, Z in (("Zgrid", Zg), ("Zsmooth", Zs))}
        t2 = ci3(bq, lambda i: spearman(a_[i], sn[i]) - spearman(zz[i], sn[i]))
        t4 = ci3(bC, lambda i: np.mean(dh[i]))
        tb = pci(*mom_slope(inv, C, Vh - E_, Zs, xc))
        mdl = "v2" if nm == "v2 (iii)" else "v3"
        res = {"B1": all(c2[z][2] < 0 for z in c2), "B2": t2[1] > 0, "B4a": t4[2] <= 0, "B5": b5[mdl],
               "PT": (tb[1] <= 0 <= tb[2]) if informative else True}
        for cr, t, ps, det in (("B1 c2 vs Zgrid", c2["Zgrid"], c2["Zgrid"][2] < 0, ""),
                               ("B1 c2 vs Zsmooth", c2["Zsmooth"], c2["Zsmooth"][2] < 0, ""),
                               ("B2 dSpearman vs Zsmooth", t2, res["B2"], ""),
                               ("B4a off_hyp - off_real (executed passes)", t4, res["B4a"],
                                f"hyp {OFH[nm].mean():.4f}, real {OFR[nm].mean():.4f}; full option set (B4 subsample) {full[nm]:.4f}"),
                               ("B5 (a)+(d) [file]", (np.nan,) * 3, b5[mdl], ""), ("PT b (primary)", tb, res["PT"], ""),
                               ("c2 error mean|V_hyp - EPV_real|", err, np.nan, "")):
            crit.append({"rule": tag, "variant": nm, "criterion": cr, "est": t[0], "lo": t[1], "hi": t[2], "pass": ps, "detail": det})
        sel.append({"rule": tag, "variant": nm, **res, "n_fail": int(sum(not v for v in res.values())), "c2_error": err[0],
                    "eligible": all(res.values())})
    S = pd.DataFrame(sel)
    el = S[S["eligible"]]
    choice, validated = (el.sort_values("c2_error")["variant"].iloc[0], True) if len(el) else \
        (S.sort_values(["n_fail", "c2_error"])["variant"].iloc[0], False)
    S["chosen"], S["validated"] = S["variant"] == choice, (S["variant"] == choice) & validated
    pool_ = el if len(el) >= 2 else S
    two = pool_.sort_values("c2_error")["variant"].iloc[:2].tolist()
    a, b = VH[two[0]], VH[two[1]]
    t = ci3(bC, lambda i: np.mean(np.abs(a[i] - E_[i]) - np.abs(b[i] - E_[i])))
    diff = {"rule": tag, "among": "eligible" if len(el) >= 2 else "all", "best": two[0], "second": two[1],
            "d_c2_best_minus_second": t[0], "lo": t[1], "hi": t[2], "tie_ci_contains_0": bool(t[1] <= 0 <= t[2])}
    return pd.DataFrame(crit), S, diff, choice, validated


def stage_jdrep(n):
    t_rep = time.perf_counter()
    op, cc, RR, HH, R3, p3 = pt_base_tables()
    with open(CACHE / "step4_models_v3.pkl", "rb") as fh:
        m3 = pickle.load(fh)
    nnx = OSNN(R3, m3)
    KS = P.STEP4_V4_SUB_DRAWS.value
    xc = pd.read_parquet(CACHE / "step4_pt_mech.parquet", columns=["opt_row", "x_contact"])
    assert (xc["opt_row"].to_numpy() == cc["opt_row"].to_numpy()).all()
    xc = xc["x_contact"].to_numpy(float)
    E_ = RR["y"].to_numpy(float)
    Zs, Zg = cc["Zsmooth_succ_v2"].to_numpy(float), cc["Zgrid_succ_v2"].to_numpy(float)
    inv, C = boot_counts(cc["match_id"].to_numpy())
    bC = Boot(cc["match_id"])
    tz = pci(*mom_slope(inv, C, Zs - E_, Zs, xc))
    informative = not (tz[1] <= 0 <= tz[2])
    chs, fold_c = cc["opt_row"].to_numpy(), cc["fold"].to_numpy()
    tabs = {}
    # ---- v4j draws
    Z_ = [np.load(f_, allow_pickle=True) for f_ in sorted(CACHE.glob("step4_jd_draws_f[0-9].npz"))]
    orow = np.concatenate([z["opt_row"] for z in Z_])
    V3j = pd.DataFrame(np.concatenate([z["V3"] for z in Z_]).astype(float), index=orow)
    V2j = pd.DataFrame(np.concatenate([z["V2"] for z in Z_]).astype(float), index=orow)
    Vj = V3j.mean(1)
    NNQj = pd.Series(np.concatenate([z["nnq"] for z in Z_]), index=orow)
    OFFj = pd.Series(np.concatenate([z["off"] for z in Z_]), index=orow)
    chk = pd.concat([pd.read_csv(f_) for f_ in sorted(OUTPUT_DIR.glob("step4_jd_states_check_f[0-9].csv"))], ignore_index=True)
    tabs["states_check"] = chk
    cv = pd.concat([pd.read_csv(f_) for f_ in sorted(OUTPUT_DIR.glob("step4_jd_cv_f[0-9].csv"))], ignore_index=True)
    cvs = cv.assign(en=cv["energy"] * cv["n"]).groupby(["outer_fold", "cand", "k"])[["en", "n"]].sum().reset_index()
    cvs["energy_score"] = cvs["en"] / cvs["n"]
    fits = {int(json.load(open(f_))["fold"]): json.load(open(f_)) for f_ in sorted(CACHE.glob("step4_jd_fit_f[0-9].json"))}
    cvs["chosen"] = [(fits[int(r_.outer_fold)]["cand"], fits[int(r_.outer_fold)]["k"]) == (r_.cand, r_.k) for r_ in cvs.itertuples()]
    tabs["cv"] = cvs.drop(columns=["en"])
    # ---- K rule (v4), nested draws, every option
    A_ = V3j.to_numpy()
    sdb = float(np.std(A_.mean(1)))
    kr = []
    for Kk in V4_KG[:-1]:
        d_ = np.abs(A_[:, :Kk].mean(1) - A_[:, :2 * Kk].mean(1))
        kr.append({"K": Kk, "2K": 2 * Kk, "mean_abs_dE": float(d_.mean()), "sd_between_option": sdb,
                   "ratio": float(d_.mean() / sdb), "pass_rule": bool(d_.mean() / sdb < P.STEP4_V4_K_TOL.value),
                   "absdE_p90": float(np.quantile(d_, 0.9)), "absdE_max": float(d_.max())})
    KR = pd.DataFrame(kr)
    Kstar = int(KR.loc[KR["pass_rule"], "K"].min()) if KR["pass_rule"].any() else None
    KR["K_star"], KR["K_used"] = Kstar, V4_KMAX
    tabs["K"] = KR
    se_j = pd.Series(A_.std(1) / np.sqrt(A_.shape[1]), index=orow)
    # ---- original v4 chosen-option features (all draws) and its B4 flags
    CF4 = pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob("step4_v4_chfeat_f[0-9].parquet"))], ignore_index=True)
    CFj = pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob("step4_jd_chfeat_f[0-9].parquet"))], ignore_index=True)
    CF4["fold"] = op["fold"].to_numpy()[CF4["opt_row"].to_numpy()]
    off4 = []
    for k in sorted(m3):
        s_ = CF4[(CF4["fold"] == k) & (CF4["draw"] < KS)]
        off4.append(pd.Series(nnx.off(k, m3[k]["cols"], s_[m3[k]["cols"]].to_numpy(float))).groupby(s_["opt_row"].to_numpy()).mean())
    off4 = pd.concat(off4)
    # ---- B4a: hypothetical (chosen option) vs real reception, executed pass set
    OFR = {sp: np.zeros(len(cc)) for sp in ("v2", "v3")}
    OFH = {nm: np.zeros(len(cc)) for nm in ("v2 (iii)", "v3")}
    for k in sorted(m3):
        m_ = fold_c == k
        for sp, nm, cols in (("v2", "v2 (iii)", list(BASE)), ("v3", "v3", list(m3[k]["cols"]))):
            OFR[sp][m_] = nnx.off(k, cols, RR.loc[m_, cols].to_numpy(float))
            OFH[nm][m_] = nnx.off(k, cols, HH.loc[m_, cols].to_numpy(float))
    OFH["v4"], OFH["v4j"] = off4.loc[chs].to_numpy(float), OFFj.loc[chs].to_numpy(float)
    OFRv = {nm: OFR["v2" if nm == "v2 (iii)" else "v3"] for nm in JD_ALL}
    Zos = [np.load(f_) for f_ in sorted(CACHE.glob("step4_os_states_f[0-9].npz"))]
    oro = np.concatenate([z["opt_row"] for z in Zos])
    OFFos = {nm: pd.Series(np.concatenate([z[f"off_{nm.split()[0]}"] for z in Zos]), index=oro) for nm in OS_SPACES}
    Vos = {nm: pd.Series(np.concatenate([z[c] for z in Zos]).astype(float).mean(1), index=oro)
           for nm, c in (("v2 (iii)", "Vm2"), ("v3", "Vm3"), ("v4", "Vc3"))}
    # ---- full option set (B4 subsample) shares
    SF = pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob("step4_v4_subfeat_f[0-9].parquet"))], ignore_index=True)
    SF["fold"] = op["fold"].to_numpy()[SF["opt_row"].to_numpy()]
    rows = []
    for k in sorted(m3):
        s_ = SF[SF["fold"] == k]
        uo = np.unique(s_["opt_row"])
        cols = m3[k]["cols"]
        rows.append(pd.DataFrame({"opt_row": uo, "v2 (iii)": nnx.off(k, list(BASE), p3.loc[uo][list(BASE)].to_numpy(float)),
                                  "v3": nnx.off(k, cols, p3.loc[uo][cols].to_numpy(float)),
                                  "v4": pd.Series(nnx.off(k, cols, s_[cols].to_numpy(float))).groupby(s_["opt_row"].to_numpy()).mean().loc[uo].to_numpy()}))
    subrow = np.unique(SF["opt_row"])
    NN0 = pd.concat(rows, ignore_index=True).set_index("opt_row").loc[subrow]
    NN0["v4j"] = OFFj.loc[subrow].to_numpy()
    full = {nm: float(NN0[nm].mean()) for nm in JD_ALL}
    full_os = {nm: float(OFFos[nm].loc[subrow].mean()) for nm in OS_SPACES}
    bN = Boot(op.loc[subrow, "match_id"].to_numpy())
    b4full = []
    for nm in JD_ALL:
        o_ = NN0[nm].to_numpy(float)
        t = ci3(bN, lambda i: np.mean(o_[i]) - (1 - P.STEP4_NN_Q.value))
        b4full.append({"variant": nm, "share": full[nm], "excess_over_0.05": t[0], "lo": t[1], "hi": t[2]})
    tabs["b4_full"] = pd.DataFrame(b4full)
    # ---- B4b breakdown by option type (B4 subsample)
    B = op.loc[subrow, ["opt_row", "is_receiver", "offside", "dist", "traj", "p"]].reset_index(drop=True)
    B["dist_q"] = pd.qcut(B["dist"], P.STEP4_PT_NBINS.value, labels=False) + 1
    B["p_q"] = pd.qcut(B["p"], P.STEP4_PT_NBINS.value, labels=False) + 1
    for nm in JD_ALL:
        B[f"off_{nm}"] = NN0[nm].to_numpy(float)
    B["nnq_v4j"] = NNQj.loc[subrow].to_numpy()
    br = []
    for g_ in ("is_receiver", "offside", "traj", "dist_q", "p_q"):
        for lev, G_ in B.groupby(g_):
            br.append({"by": g_, "level": lev, "n": len(G_), **({"dist_mean": G_["dist"].mean()} if g_ == "dist_q" else {}),
                       **{c: G_[c].mean() for c in B.columns if c.startswith(("off_", "nnq_"))}})
    tabs["b4b_breakdown"] = pd.DataFrame(br)
    # ---- B2 set and B5, as osrep
    pm = pd.read_parquet(CACHE / "step4_fit3_real.parquet", columns=["match_id", "event_id", "pass_reception_epv_for",
                                                                    "pass_reception_epv_against"]).drop_duplicates(KEY)
    ex_p = op[op["is_receiver"].astype(bool)].merge(pm, on=KEY, how="left")
    ex_p["sc_net"] = ex_p["pass_reception_epv_for"] - ex_p["pass_reception_epv_against"]
    q = ex_p[ex_p["sc_net"].notna() & ex_p["V_success_v4"].notna() & ex_p["V_success_v3"].notna()
             & ex_p["V_success_iii"].notna()].reset_index(drop=True)
    q = q[np.isin(q["opt_row"], oro) & np.isin(q["opt_row"], orow)].reset_index(drop=True)
    bq = Boot(q["match_id"])
    a2, d2, b3 = (pd.read_csv(OUTPUT_DIR / f_) for f_ in ("step4_v2_a.csv", "step4_v2_d.csv", "step4_v3_B.csv"))
    b5 = {"v2": bool(a2.loc[a2["reference"].isin(["Zgrid", "Zsmooth"]), "dMSE_hi"].lt(0).all()) and bool((d2["hi"] < 1).all()),
          "v3": bool(b3.loc[b3["criterion"].str.startswith("B5a dMSE V3 - Z"), "hi"].lt(0).all())
          and bool(b3.loc[b3["criterion"].str.startswith("B5d"), "hi"].lt(1).all())}
    VHo = {"v2 (iii)": cc["V_success_iii"].to_numpy(float), "v3": cc["V_success_v3"].to_numpy(float),
           "v4": cc["V_success_v4"].to_numpy(float), "v4j": Vj.loc[chs].to_numpy()}
    VQo = {"v2 (iii)": q["V_success_iii"].to_numpy(float), "v3": q["V_success_v3"].to_numpy(float),
           "v4": q["V_success_v4"].to_numpy(float), "v4j": Vj.loc[q["opt_row"].to_numpy()].to_numpy()}
    VHf = {nm: Vos[nm].loc[chs].to_numpy() for nm in OS_SPACES}
    VQf = {nm: Vos[nm].loc[q["opt_row"].to_numpy()].to_numpy() for nm in OS_SPACES}
    OFHf = {nm: OFFos[nm].loc[chs].to_numpy(float) for nm in OS_SPACES}
    out_c, out_s, out_d, ch = [], [], [], {}
    runs = (("1. BA rule, existing variants (original states)", OS_SPACES, VHo, VQo, OFH, full),
            ("1s. BA rule, existing variants (OS fixed states, sensitivity)", OS_SPACES, VHf, VQf, OFHf, full_os),
            ("2. BA rule, with v4j (original states + v4j)", JD_ALL, VHo, VQo, OFH, full))
    for tag, names, VH, VQ, OH, fl in runs:
        c_, s_, d_, choice, val = jd_rule(tag, names, VH, VQ, OH, OFRv, fl, q, E_, Zg, Zs, xc, b5, inv, C, bC, bq, informative)
        out_c.append(c_), out_s.append(s_), out_d.append(d_)
        ch[tag] = (choice, val)
    tabs["sel_crit"], tabs["sel"], tabs["c2diff"] = pd.concat(out_c), pd.concat(out_s), pd.DataFrame(out_d)
    log(f"jdrep: rule done {ch}")
    # ---- J1: receiver x nearest-defender residual correlation, drawn vs real (matches resampled jointly)
    zrec = np.concatenate([z["zrec"] for z in Z_]).reshape(-1, 4)
    znd = np.concatenate([z["znd"] for z in Z_]).reshape(-1, 4)
    chr_ = np.concatenate([z["ch_row"] for z in Z_])
    Kd = Z_[0]["zrec"].shape[1]
    mid_d = np.repeat(op.loc[chr_, "match_id"].to_numpy(), Kd)
    zr = np.concatenate([z["zr_real"] for z in Z_]).astype(float)
    mid_r = np.concatenate([z["mid_real"] for z in Z_])
    u = np.unique(np.r_[mid_d, mid_r])
    iu, Cu = boot_counts(u)
    pos = {m: i for i, m in enumerate(np.unique(u))}
    Sd = jd_corr_moments(np.array([pos[m] for m in mid_d]), len(u), zrec, znd)
    Sr = jd_corr_moments(np.array([pos[m] for m in mid_r]), len(u), zr[:, :4], zr[:, 4:])
    rd, rr_ = jd_corr(Sd.sum(0)), jd_corr(Sr.sum(0))
    bd, br_ = jd_corr(np.einsum("bm,mijc->bijc", Cu, Sd)), jd_corr(np.einsum("bm,mijc->bijc", Cu, Sr))
    a_ = (1 - P.STEP4_CI_LEVEL.value) / 2
    j1 = []
    for i, ti in enumerate(MT):
        for j, tj in enumerate(MT):
            dd = bd[:, i, j] - br_[:, i, j]
            lo, hi = np.nanquantile(dd, [a_, 1 - a_])
            rlo, rhi = np.nanquantile(br_[:, i, j], [a_, 1 - a_])
            j1.append({"z_receiver": ti, "z_nearest_def": tj, "rho_real": rr_[i, j], "real_lo": rlo, "real_hi": rhi,
                       "rho_v4j_drawn": rd[i, j], "d_v4j_minus_real": rd[i, j] - rr_[i, j], "d_lo": lo, "d_hi": hi,
                       "ci_contains_0": bool(lo <= 0 <= hi), "rho_v4_drawn [derived: independent draws, 0 by construction]": 0.0})
    J1 = pd.DataFrame(j1)
    j1pass = bool(J1["ci_contains_0"].all())
    tabs["J1"] = J1
    # ---- J2: SD ratio hypothetical / real on the B1 pass set (pooled over draws), v4j vs v4 vs v3
    pc = {m: i for i, m in enumerate(bC.u)}
    inv_r = np.array([pc[m] for m in cc["match_id"].to_numpy()])
    mref = dict(zip(op["opt_row"].to_numpy(), op["match_id"].to_numpy()))
    j2 = []
    sets = {}
    for nm, CF in (("v4", CF4), ("v4j", CFj)):
        s_ = CF[np.isin(CF["opt_row"], chs)]
        sets[nm] = (np.array([pc[mref[o]] for o in s_["opt_row"].to_numpy()]), s_)
    for f in P.STEP4_JD_J2_FEATS.value:
        fr, br0 = mom_sd(inv_r, C, RR[f].to_numpy(float))
        res = {}
        f3, b3_ = mom_sd(inv_r, C, HH[f].to_numpy(float))
        res["v3"] = (f3 / fr, b3_ / br0)
        for nm, (iv, s_) in sets.items():
            fh, bh = mom_sd(iv, C, s_[f].to_numpy(float))
            res[nm] = (fh / fr, bh / br0)
        row = {"feature": f, "sd_real": fr}
        for nm in ("v3", "v4", "v4j"):
            lo, hi = np.nanquantile(res[nm][1], [a_, 1 - a_])
            row.update({f"ratio_{nm}": res[nm][0], f"{nm}_lo": lo, f"{nm}_hi": hi})
        for ref_ in ("v4", "v3"):
            dd = np.abs(np.log(res["v4j"][1])) - np.abs(np.log(res[ref_][1]))
            lo, hi = np.nanquantile(dd, [a_, 1 - a_])
            row.update({f"d_abslog_v4j_{ref_}": abs(np.log(res["v4j"][0])) - abs(np.log(res[ref_][0])),
                        f"d_{ref_}_lo": lo, f"d_{ref_}_hi": hi, f"towards_1_vs_{ref_}": bool(hi < 0)})
        j2.append(row)
    tabs["J2"] = pd.DataFrame(j2)
    # ---- final per-option file for step 5
    vo = pd.read_parquet(CACHE / "step4_v4_option_values.parquet")
    vo = vo.merge(op[KEYS3 + ["opt_row", "offside", "traj"]], on=KEYS3, how="left", validate="one_to_one")
    vo["V_success_v4j"] = Vj.reindex(vo["opt_row"].to_numpy()).to_numpy()
    vo["V_success_v4j_se"] = se_j.reindex(vo["opt_row"].to_numpy()).to_numpy()
    vo["V_success_v4j_v2feat"] = V2j.mean(1).reindex(vo["opt_row"].to_numpy()).to_numpy()
    nnq_all = {"v4j": NNQj.reindex(vo["opt_row"].to_numpy()).to_numpy()}
    for sp, nm in (("v2", "v2 (iii)"), ("v3", "v3")):
        ser = []
        for k in sorted(m3):
            cols = list(BASE) if sp == "v2" else list(m3[k]["cols"])
            rk = p3.index[p3["fold"].to_numpy() == k]
            d, _, _, g = nnx.query(k, cols, p3.loc[rk, cols].to_numpy(float))
            ser.append(pd.Series(d / g["q"], index=rk))
        nnq_all[nm] = pd.concat(ser).reindex(vo["opt_row"].to_numpy()).to_numpy()
    nnq_all["v4"] = np.full(len(vo), np.nan)  # original v4 draw features stored only for the B4 subsample / chosen options
    final_choice, final_val = ch[runs[2][0]]
    vcol = {"v2 (iii)": "V_success_iii", "v3": "V_success_v3", "v4": "V_success_v4", "v4j": "V_success_v4j"}
    s5 = pd.read_parquet(CACHE / "step5v3_option_outputs.parquet", columns=KEYS3 + [
        "is_receiver", "dist", "p", "f", "is_option", "EV_iii"]).rename(columns={"p": "p5"})
    s5 = s5.merge(vo[KEYS3 + ["offside", "traj", "V_success_iii", "V_success_v3", "V_success_v4", "V_success_v4j",
                              "V_success_v4j_se", "V_loss_iii", "V_feas", "V_feas_v3"]].assign(
        **{f"b4b_nnq_{nm.split()[0]}": nnq_all[nm] for nm in JD_ALL}), on=KEYS3, how="left")
    f_ = s5["f"].to_numpy(float)
    e1 = np.nanmax(np.abs(s5["EV_iii"] - (s5["p5"] * s5["V_success_iii"] + (1 - s5["p5"]) * s5["V_loss_iii"])))
    e2 = np.nanmax(np.abs(s5["EV_iii"] - (f_ * s5["p5"] * s5["V_success_iii"] + (1 - f_ * s5["p5"]) * s5["V_loss_iii"])))
    popt = s5["p5"].to_numpy(float) if e1 <= e2 else f_ * s5["p5"].to_numpy(float)
    ps_ = np.clip(np.where(f_ > 0, popt / np.where(f_ > 0, f_, 1), s5["p5"].to_numpy(float)), 0, 1)
    s5["p_step3"] = ps_
    s5 = s5.rename(columns={"V_loss_iii": "V_loss_dest"})
    ev = lambda vs: f_ * ps_ * s5[vs] + f_ * (1 - ps_) * s5["V_loss_dest"] + (1 - f_) * s5["V_feas"]  # noqa: E731
    for nm, c in vcol.items():
        s5[f"EV_{nm.split()[0]}"] = ev(c)
    s5["V_success"] = s5[vcol[final_choice]]
    s5["V_success_variant"] = final_choice
    s5["V_success_validated"] = final_val
    s5["EV"] = ev("V_success")
    s5["b4b_nnq"] = s5[f"b4b_nnq_{final_choice.split()[0]}"]
    s5["b4b_supported"] = s5["b4b_nnq"] <= P.STEP4_JD_B4B_SUPPORTED.value
    keep = KEYS3 + ["is_receiver", "is_option", "offside", "traj", "dist", "f", "p_step3", "V_success", "V_success_variant",
                    "V_success_validated", "V_loss_dest", "V_feas", "EV", "b4b_nnq", "b4b_supported", "V_feas_v3",
                    "V_success_iii", "V_success_v3", "V_success_v4", "V_success_v4j", "V_success_v4j_se",
                    "EV_v2", "EV_v3", "EV_v4", "EV_v4j"] + [f"b4b_nnq_{nm.split()[0]}" for nm in JD_ALL]
    s5[keep].to_parquet(CACHE / "step4_final_option_values.parquet", index=False)
    opts = s5[s5["is_option"].astype(bool)]
    fin = {"rows": len(s5), "options": len(opts), "EV_nan_share_options": float(opts["EV"].isna().mean()),
           "supported_share_options": float(opts["b4b_supported"].mean()),
           "supported_share_chosen": float(s5.loc[s5["is_receiver"].astype(bool), "b4b_supported"].mean()),
           "max_abs_EV_identity": float(np.nanmax(np.abs(s5["EV"] - (f_ * ps_ * s5["V_success"] + f_ * (1 - ps_) * s5["V_loss_dest"] + (1 - f_) * s5["V_feas"])))),
           "step5_p_identity_err": float(min(e1, e2))}
    tabs["final_file"] = pd.DataFrame([fin])
    for k_, t_ in tabs.items():
        t_.to_csv(OUTPUT_DIR / f"step4_jd_{k_}.csv", index=False)
    crow = [{"name": nm, "value": str(getattr(P, nm).value), "tag": getattr(P, nm).tag, "why": getattr(P, nm).why}
            for nm in dir(P) if nm.startswith("STEP4_JD_")]
    crow += [{"name": f"learned: donor k / scaling, outer fold {k}", "value": f"{v['k']} / {v['cand']}", "tag": "LEARNED",
              "why": "step4_jd_cv.csv"} for k, v in sorted(fits.items())]
    pd.DataFrame(crow).to_csv(OUTPUT_DIR / "step4_jd_constants.csv", index=False)
    # ---- md
    md = (OUTPUT_DIR / "step4_value.md").read_text(encoding="utf-8")
    s_m, e_m = "<!-- BA RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage jdrep -->", "<!-- BA END -->"
    i, j = md.index(s_m) + len(s_m), md.index(e_m)
    L = [f"\n\n_BA results generated {time.strftime('%Y-%m-%d %H:%M')}. Every number below is [MEASURED] from "
         f"`outputs/step4_jd_*.csv`; step 5 file `outputs/cache/step4_final_option_values.parquet`._\n",
         "\n### BA.1 Checks\n", "v4j states per fold (zero-residual draw vs stored v3; donor k; fallback shares):\n",
         md_table(chk, d=5), "\nDonor CV (energy score, lower is better; mean over inner folds):\n",
         md_table(tabs["cv"].sort_values(["outer_fold", "energy_score"]).groupby("outer_fold").head(4), d=5),
         "\nK rule (v4j, nested draws, every option):\n", md_table(KR, d=5),
         "\n### BA.2 Amended rule on the existing variants (before v4j)\n",
         md_table(tabs["sel"][tabs["sel"]["rule"].str.startswith("1")], d=6),
         "\n### BA.3 v4j validation\n", f"(J1) receiver × nearest-defender correlation, drawn − real (rule: all CIs contain 0): "
         f"**{'PASS' if j1pass else 'FAIL'}** ({int(J1['ci_contains_0'].sum())}/16).\n", md_table(J1, d=4),
         "\n(J2) SD ratio hypothetical / real, same executed passes:\n", md_table(tabs["J2"], d=4),
         "\n(J3) B4 share on the full option set (B4 subsample) and excess over 0.05:\n", md_table(tabs["b4_full"], d=4),
         "\nB4b off-support share by option type (B4 subsample):\n", md_table(tabs["b4b_breakdown"], d=4),
         "\n### BA.4 Criteria and selection\n", md_table(tabs["sel_crit"], d=6), "\n", md_table(tabs["sel"], d=6),
         "\nc2 error difference between the top two (paired, match bootstrap):\n", md_table(tabs["c2diff"], d=6),
         f"\nPT power check (zone fails the primary): **{informative}**.\n",
         "\n**Rule outcome.** " + "; ".join(f"{t_}: **{c_}** ({'validated' if v_ else 'NOT validated, provisional'})"
                                           for t_, (c_, v_) in ch.items()) + ".\n",
         "\nStep 5 file checks:\n", md_table(tabs["final_file"], d=6),
         f"\n_jdrep runtime {time.perf_counter() - t_rep:.0f} s._\n"]
    (OUTPUT_DIR / "step4_value.md").write_text(md[:i] + "\n".join(L) + "\n" + md[j:], encoding="utf-8")
    log(f"jdrep: done {ch}; J1 {j1pass}\n{tabs['J2'].to_string()}\n{tabs['sel'].to_string()}\n{tabs['c2diff'].to_string()}")


def stage_final(n):
    """step4_final_option_values.parquet for step 5 with the frozen V_success (STEP4_FINAL_V_SUCCESS): the jdrep file
    restricted to the v2 (iii) / v3 columns, from the v3 option values, step 3 v7 p and the step 5 v3 f rule
    (f = f_oof / max over the non-offside options and the receiver; step5_gate.stage_v2build fmode 'norm')."""
    ps = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet",
                         columns=KEYS3 + ["is_receiver", "offside", "dist", P.STEP5_P_COL.value])
    nrec = ps.groupby(KEY)["is_receiver"].transform("sum")
    o = ps[nrec == 1].sort_values(KEYS3).reset_index(drop=True)
    o = o.merge(pd.read_parquet(CACHE / "step5v3_feas.parquet", columns=KEYS3 + ["f_oof"]), on=KEYS3, how="left",
                validate="one_to_one")
    K = int(o.groupby(KEY).size().iloc[0])
    nP = len(o) // K
    R = lambda c: o[c].to_numpy(float).reshape(nP, K)  # noqa: E731
    isrec = R("is_receiver").astype(bool)
    M = ~R("offside").astype(bool) | isrec
    fr = np.where(M, R("f_oof"), np.nan)
    F = np.where(M, fr / np.nanmax(fr, 1, keepdims=True), 0.0)
    p5 = (R(P.STEP5_P_COL.value) * F).ravel()
    f_ = F.ravel()
    assert P.STEP4_FINAL_P_FROM_P5.value
    ps_ = np.clip(np.where(f_ > 0, p5 / np.where(f_ > 0, f_, 1), p5), 0, 1)
    op = pd.read_parquet(CACHE / "step4_hyp3_options.parquet", columns=KEYS3 + ["offside", "traj"])
    op["opt_row"] = np.arange(len(op))
    v3o = pd.read_parquet(CACHE / "step4_v3_option_values.parquet",
                          columns=KEYS3 + ["V_success_iii", "V_success_v3", "V_loss_iii", "V_feas", "V_feas_v3"])
    s5 = o[KEYS3 + ["is_receiver", "dist"]].assign(f=f_, is_option=M.ravel(), p_step3=ps_)
    s5 = s5.merge(op, on=KEYS3, how="left", validate="one_to_one").merge(v3o, on=KEYS3, how="left", validate="one_to_one")
    with open(CACHE / "step4_models_v3.pkl", "rb") as fh:
        m3 = pickle.load(fh)
    nnx = OSNN(pd.read_parquet(CACHE / "step4_v3_real.parquet"), m3)
    p3 = pd.read_parquet(CACHE / "step4_v3_pred_succ_iii.parquet").set_index("opt_row")
    vcol = P.STEP4_FINAL_V_SUCCESS_COLS.value
    for nm in vcol:
        ser = []
        for k in sorted(m3):
            cols = os_cols(m3, k, nm)
            rk = p3.index[p3["fold"].to_numpy() == k]
            d, _, _, g = nnx.query(k, cols, p3.loc[rk, cols].to_numpy(float))
            ser.append(pd.Series(d / g["q"], index=rk))
        s5[f"b4b_nnq_{nm.split()[0]}"] = pd.concat(ser).reindex(s5["opt_row"].to_numpy()).to_numpy()
    s5 = s5.rename(columns={"V_loss_iii": "V_loss_dest"})
    ev = lambda vs: f_ * ps_ * s5[vs] + f_ * (1 - ps_) * s5["V_loss_dest"] + (1 - f_) * s5["V_feas"]  # noqa: E731
    for nm, c in vcol.items():
        s5[f"EV_{nm.split()[0]}"] = ev(c)
    final = P.STEP4_FINAL_V_SUCCESS.value
    s5["V_success"] = s5[vcol[final]]
    s5["V_success_variant"] = final
    s5["EV"] = ev("V_success")
    s5["b4b_nnq"] = s5[f"b4b_nnq_{final.split()[0]}"]
    s5["b4b_supported"] = s5["b4b_nnq"] <= P.STEP4_JD_B4B_SUPPORTED.value
    keep = KEYS3 + ["is_receiver", "is_option", "offside", "traj", "dist", "f", "p_step3", "V_success", "V_success_variant",
                    "V_loss_dest", "V_feas", "EV", "b4b_nnq", "b4b_supported", "V_feas_v3", *vcol.values(),
                    *[f"EV_{nm.split()[0]}" for nm in vcol], *[f"b4b_nnq_{nm.split()[0]}" for nm in vcol]]
    s5[keep].to_parquet(CACHE / "step4_final_option_values.parquet", index=False)
    log(f"final: {len(s5)} rows, options {int(s5['is_option'].sum())}, V_success = {final}, supported share "
        f"{s5.loc[s5['is_option'], 'b4b_supported'].mean():.4f}")


# ================================================================================================ ALT: two-sided target
# Stages (ALT.0 in outputs/step4_value.md): altprep (shots, xG check, targets, W, loss-cost table) -> altstates
# (destination-loss states, features3) -> altfit --altw main|sens (V_alt, inner CV as v3fit) -> altreport.
ALTW = "main"


def alt_shots():
    rows = []
    for mid in match_ids():
        ev = load_events(mid)
        half = load_match(mid)["pitch_length"] / 2
        s = ev[(ev["event_type"] == "player_possession") & (ev["end_type"] == "shot")]
        for r in s.itertuples(index=False):
            rows.append({"match_id": mid, "period": r.period, "frame": r.frame_end, "team_id": r.team_id,
                         "x": r.x_end, "y": r.y_end, "goal": bool(r.lead_to_goal) if pd.notna(r.lead_to_goal) else False,
                         "half_len": half})
    S = pd.DataFrame(rows)
    gw = P.STEP4_GOAL_WIDTH.value
    dx = S["half_len"].to_numpy(float) - np.abs(S["x"].to_numpy(float))
    dy = S["y"].to_numpy(float)
    S["dist"] = np.maximum(np.hypot(dx, dy), np.finfo(float).eps)
    S["angle"] = np.arctan2(gw * dx, dx ** 2 + dy ** 2 - (gw / 2) ** 2)
    S["fold"] = S["match_id"].map(folds_map())
    return S.reset_index(drop=True)


def alt_targets(meta, S, W, q):
    """y_W per state: sum of +q (team in possession at the state) / -q (opponent) over shots with frame in [t, t + W]."""
    y, sf_any, sa_any = np.zeros(len(meta)), np.zeros(len(meta), bool), np.zeros(len(meta), bool)
    for (mid, per), idx in meta.groupby(["match_id", "period"]).groups.items():
        sh = S[(S["match_id"] == mid) & (S["period"] == per)]
        if sh.empty:
            continue
        pos = np.asarray(idx)
        f = meta.loc[idx, "frame"].to_numpy(float)[:, None]
        tm = meta.loc[idx, "team_id"].to_numpy()[:, None]
        sfr = sh["frame"].to_numpy(float)[None, :]
        win = (sfr >= f) & (sfr <= f + W * TRACKING_FPS)
        same = sh["team_id"].to_numpy()[None, :] == tm
        y[pos] = (win * np.where(same, 1.0, -1.0) * q[sh.index.to_numpy()][None, :]).sum(1)
        sf_any[pos], sa_any[pos] = (win & same).any(1), (win & ~same).any(1)
    return y, sf_any, sa_any


def stage_altprep(n):
    from sklearn.linear_model import LogisticRegression
    S = alt_shots()
    log(f"altprep: {len(S)} shots, {int(S['goal'].sum())} goals")
    X = np.column_stack([np.log(S["dist"].to_numpy(float)), S["angle"].to_numpy(float)])
    yg = S["goal"].to_numpy(int)
    xg, base, cf = np.full(len(S), np.nan), np.full(len(S), np.nan), []
    for k in sorted(S["fold"].unique()):
        tr, te = (S["fold"] != k).to_numpy(), (S["fold"] == k).to_numpy()
        m = LogisticRegression(C=P.STEP4_ALT_XG_C.value, max_iter=P.STEP4_ALT_XG_MAXITER.value).fit(X[tr], yg[tr])
        xg[te], base[te] = m.predict_proba(X[te])[:, 1], yg[tr].mean()
        cf.append({"fold": k, "a": m.intercept_[0], "b_logdist": m.coef_[0, 0], "c_angle": m.coef_[0, 1],
                   "n_iter": int(m.n_iter_[0]), "at_cap": int(m.n_iter_[0]) >= P.STEP4_ALT_XG_MAXITER.value})
    ll = lambda p_, y_: -(y_ * np.log(p_) + (1 - y_) * np.log(1 - p_))  # noqa: E731
    d = ll(xg, yg) - ll(base, yg)
    t = ci3(Boot(S["match_id"]), lambda i: np.mean(d[i]))
    use_xg = bool(t[2] < 0)
    S["xg_oof"] = xg
    xgt = pd.DataFrame(cf)
    xgt = pd.concat([xgt, pd.DataFrame([{"fold": "all", "n_shots": len(S), "n_goals": int(yg.sum()),
                                         "ll_model": float(np.mean(ll(xg, yg))), "ll_base": float(np.mean(ll(base, yg))),
                                         "d_ll": t[0], "lo": t[1], "hi": t[2], "use_xg": use_xg}])], ignore_index=True)
    xgt.to_csv(OUTPUT_DIR / "alt_xg.csv", index=False)
    log(f"altprep: xG OOF dLL {t[0]:.4f} [{t[1]:.4f}; {t[2]:.4f}] -> use_xg {use_xg}")
    q = S["xg_oof"].to_numpy(float) if use_xg else np.ones(len(S))
    qg = S["goal"].to_numpy(float)
    meta = pd.read_parquet(CACHE / "step4_fit3_real.parquet")
    R3 = pd.read_parquet(CACHE / "step4_v3_real.parquet")
    assert (meta["frame"].to_numpy() == R3["frame"].to_numpy()).all() and len(meta) == len(R3)
    T_ = meta[["match_id", "event_id", "frame", "period", "team_id", "player_id"]].copy()
    for W in P.STEP4_ALT_W_GRID.value:
        T_[f"y_{W}"], T_[f"sf_{W}"], T_[f"sa_{W}"] = alt_targets(meta, S, W, q)
        T_[f"g_{W}"] = alt_targets(meta, S, W, qg)[0]
    T_.to_parquet(CACHE / "step4_alt_targets.parquet", index=False)
    S.to_csv(OUTPUT_DIR / "alt_shots.csv", index=False)
    # ---- W: OOF R2 (default HGB, v3 features at the modal v3 pressure radius)
    lrn = pd.read_csv(OUTPUT_DIR / "step4_v3_learned.csv")
    cols = v3_cols(float(lrn["press_r"].mode().iloc[0]))
    ok = R3["state_ok"].to_numpy(bool)
    Xr = R3[cols].to_numpy(float)
    wr = []
    for W in P.STEP4_ALT_W_GRID.value:
        y = T_[f"y_{W}"].to_numpy(float)
        oof, mtr = np.full(len(y), np.nan), np.full(len(y), np.nan)
        for k in sorted(R3["fold"].unique()):
            tr, te = ok & (R3["fold"] != k).to_numpy(), ok & (R3["fold"] == k).to_numpy()
            m = check_stopped(hgb("reg", P.STEP4_SEED.value, **P.STEP4_HGB_DEFAULT.value).fit(Xr[tr], y[tr]))
            oof[te], mtr[te] = m.predict(Xr[te]), y[tr].mean()
        r2 = 1 - np.nansum((y[ok] - oof[ok]) ** 2) / np.nansum((y[ok] - mtr[ok]) ** 2)
        wr.append({"W_s": W, "oof_r2": r2, "mean_y": y[ok].mean(), "sd_y": y[ok].std(),
                   "share_shot_for": T_.loc[ok, f"sf_{W}"].mean(), "share_shot_against": T_.loc[ok, f"sa_{W}"].mean()})
        log(f"altprep W {W}s: OOF R2 {r2:.5f}")
    wt = pd.DataFrame(wr)
    Wm = int(wt.loc[wt["oof_r2"].idxmax(), "W_s"])
    edge = Wm in (P.STEP4_ALT_W_GRID.value[0], P.STEP4_ALT_W_GRID.value[-1])
    wt["chosen"] = wt["W_s"] == Wm
    wt.to_csv(OUTPUT_DIR / "alt_W.csv", index=False)
    with open(CACHE / "step4_alt_W.json", "w") as fh:
        json.dump({"W_main": Wm, "edge": bool(edge), "use_xg": use_xg, "W_sens": P.STEP4_ALT_W_SENS.value}, fh)
    log(f"altprep: W_main {Wm}s (edge {edge})")
    # ---- loss cost: value after completed vs failed passes, passer's side
    M = meta[["match_id", "period", "frame", "team_id", "end_type", "y", "half_len"]].copy()
    M["row"], M["bx"] = np.arange(len(M)), R3["ball_x"].to_numpy(float)
    M = M.sort_values(["match_id", "period", "frame", "row"]).reset_index(drop=True)
    nxt = M.groupby(["match_id", "period"])["row"].shift(-1)
    ps = M[(M["end_type"] == "pass") & nxt.notna()].copy()
    ps["nrow"] = nxt[ps.index].astype(int).to_numpy()
    ps["s"] = np.where(meta["team_id"].to_numpy()[ps["nrow"]] == ps["team_id"].to_numpy(), 1.0, -1.0)
    ps["v_SC"] = ps["s"] * meta["y"].to_numpy(float)[ps["nrow"]]
    for W in P.STEP4_ALT_W_GRID.value:
        ps[f"v_alt_{W}"] = ps["s"] * T_[f"y_{W}"].to_numpy(float)[ps["nrow"]]
        ps[f"v_goal_{W}"] = ps["s"] * T_[f"g_{W}"].to_numpy(float)[ps["nrow"]]
    ps = ps[ps["v_SC"].notna()].reset_index(drop=True)
    tx = ps["half_len"].map(lambda h: P.third_x(2 * h)).to_numpy(float)
    ps["third"] = np.where(ps["bx"] < -tx, "defensive", np.where(ps["bx"] > tx, "attacking", "middle"))
    ps.loc[~np.isfinite(ps["bx"]), "third"] = "unknown"
    rows = []
    for zone in ("all", "defensive", "middle", "attacking"):
        z = ps if zone == "all" else ps[ps["third"] == zone]
        z = z.reset_index(drop=True)
        b = Boot(z["match_id"])
        suc = (z["s"] > 0).to_numpy()
        vsc = z["v_SC"].to_numpy(float)

        def cidx(v, i):
            ms, mf = np.mean(v[i][suc[i]]), np.mean(v[i][~suc[i]])
            return -mf / (ms - mf)
        csc = ci3(b, lambda i: cidx(vsc, i))
        for lab, col in [("SC EPV", "v_SC")] + [(f"alt W={W}", f"v_alt_{W}") for W in P.STEP4_ALT_W_GRID.value] + \
                [(f"goals W={W}", f"v_goal_{W}") for W in P.STEP4_ALT_W_GRID.value]:
            v = z[col].to_numpy(float)
            ms_, mf_ = ci3(b, lambda i: np.mean(v[i][suc[i]])), ci3(b, lambda i: np.mean(v[i][~suc[i]]))
            c_ = ci3(b, lambda i: cidx(v, i))
            dc = ci3(b, lambda i: cidx(v, i) - cidx(vsc, i)) if col != "v_SC" else (np.nan,) * 3
            rows.append({"zone": zone, "value": lab, "n_succ": int(suc.sum()), "n_fail": int((~suc).sum()),
                         "m_succ": ms_[0], "m_succ_lo": ms_[1], "m_succ_hi": ms_[2],
                         "m_fail": mf_[0], "m_fail_lo": mf_[1], "m_fail_hi": mf_[2],
                         "c": c_[0], "c_lo": c_[1], "c_hi": c_[2], "c_minus_cSC": dc[0], "dc_lo": dc[1], "dc_hi": dc[2],
                         "H_supported": bool(dc[1] > 0 and mf_[2] < 0) if col.startswith("v_alt") else np.nan})
        log(f"altprep: loss cost zone {zone} done (SC c {csc[0]:.3f})")
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "alt_losscost.csv", index=False)
    log("altprep: done")


def stage_altstates(n):
    """Destination-loss state in the v3 feature space: (iii) mean-motion players at T, nearest defender to the
    destination takes the ball (snapped), rotated -> features3 (same helpers as v3states)."""
    pl = pd.read_parquet(CACHE / "step1c_players.parquet")
    op = pd.read_parquet(CACHE / "step4_hyp3_options.parquet")
    op["opt_row"] = np.arange(len(op))
    ev, E = event_arrays(pl)
    del pl
    gc.collect()
    e = op[["match_id", "event_id"]].merge(ev, on=["match_id", "event_id"], how="left")["e"].to_numpy().astype(int)
    rs = np.full(len(op), -1, np.int16)
    hit = E["Apid"][e] == op["player_id"].to_numpy()[:, None]
    rs[hit.any(1)] = np.argmax(hit, 1)[hit.any(1)]
    gk = set().union(*(gk_ids(m) for m in op["match_id"].unique()))
    half = {m: load_match(m)["pitch_length"] / 2 for m in op["match_id"].unique()}
    with open(CACHE / "step4_models3.pkl", "rb") as fh:
        m2 = pickle.load(fh)
    fsel = sorted(op["fold"].unique()) if FOLD_ARG == "all" else [int(x) for x in FOLD_ARG.split(",")]
    for k in fsel:
        t0 = time.perf_counter()
        with open(CACHE / f"step4_motion_model_f{k}.pkl", "rb") as fh:
            mods = pickle.load(fh)
        r = np.flatnonzero((op["fold"] == k).to_numpy())
        er, rr = e[r], rs[r]
        dest = op.loc[r, ["dest_x_v2", "dest_y_v2"]].to_numpy(float)
        T = op.loc[r, "dest_T_v2"].to_numpy(float)
        lof = (op.loc[r, "traj"] == "lofted").to_numpy(float)
        b0 = op.loc[r, ["ball_x", "ball_y"]].to_numpy(float)
        hv = op.loc[r, "match_id"].map(half).to_numpy(float)
        mv = move_players(E, er, rr, dest, T, lof, b0, gk, mods)
        Fl, cp = loss_feats(dest, mv["A"][1], mv["D"][1], E["Dpid"][er], hv)
        Fl.insert(0, "opt_row", op.loc[r, "opt_row"].to_numpy())
        Fl["ctrl_pid"], Fl["fold"] = cp, k
        Fl["V2_check"] = m2[k]["model"].predict(Fl[list(BASE)].to_numpy())
        Fl.to_parquet(CACHE / f"step4_alt_states_lossdest_f{k}.parquet", index=False)
        log(f"altstates fold {k}: {len(r)} options in {time.perf_counter() - t0:.0f} s")
        del mv, Fl
        gc.collect()
    log("altstates: done")


def alt_w():
    with open(CACHE / "step4_alt_W.json") as fh:
        wj = json.load(fh)
    return wj, (wj["W_main"] if ALTW == "main" else P.STEP4_ALT_W_SENS.value)


def stage_altfit(n):
    wj, W = alt_w()
    T_ = pd.read_parquet(CACHE / "step4_alt_targets.parquet")
    R3 = pd.read_parquet(CACHE / "step4_v3_real.parquet")
    y_all = T_[f"y_{W}"].to_numpy(float)
    trn = R3["state_ok"].to_numpy(bool) & np.isfinite(y_all)
    keep = lambda h: h.drop(columns=[c for c in ("V2", "V3", "V2_check") if c in h.columns])  # noqa: E731
    hyp = {"succ": keep(pd.read_parquet(CACHE / "step4_v3_pred_succ_iii.parquet")),
           "lossdest": keep(pd.concat([pd.read_parquet(f_) for f_ in sorted(CACHE.glob("step4_alt_states_lossdest_f*.parquet"))],
                                      ignore_index=True)),
           "feas": keep(pd.read_parquet(CACHE / "step4_v3_pred_feas_iii.parquet"))}
    for h in hyp.values():
        h["V"], h["Zg"], h["Zs"] = np.nan, np.nan, np.nan
    seed = P.STEP4_SEED.value
    g3 = P.STEP4_V3_HGB_GRID.value
    grid3 = [dict(zip(g3, v)) for v in itertools.product(*g3.values())]
    mse = lambda a, b: float(np.mean((a - b) ** 2))  # noqa: E731
    bx, bay = R3["ball_x"].to_numpy(float), R3["ball_absy"].to_numpy(float)
    oof, zgo, zso = (np.full(len(R3), np.nan) for _ in range(3))
    learned = []
    for k in sorted(R3.loc[trn, "fold"].unique()):
        t0 = time.perf_counter()
        tr = trn & (R3["fold"] != k).to_numpy()
        te = R3["state_ok"].to_numpy(bool) & (R3["fold"] == k).to_numpy()
        g, y = R3.loc[tr, "fold"].to_numpy(), y_all[tr]
        sr = {rr: inner_cv("reg", R3.loc[tr, v3_cols(rr)].to_numpy(), y, g, P.STEP4_HGB_DEFAULT.value, seed)
              for rr in V3F_RGRID}
        rb = select(sr, simplicity("press_r"))
        cols = v3_cols(rb)
        X = R3.loc[tr, cols].to_numpy()
        sh = {i: inner_cv("reg", X, y, g, hp, seed) for i, hp in enumerate(grid3)}
        hb = grid3[pick_hgb(sh, grid3)]
        m = check_stopped(hgb("reg", seed, **hb).fit(X, y))
        oof[te] = m.predict(R3.loc[te, cols].to_numpy())
        zg, cg, eg = zone_select(bx[tr], bay[tr], y, g, "grid", mse)
        zs, cs, es = zone_select(bx[tr], bay[tr], y, g, "smooth", mse)
        zgo[te], zso[te] = zone_predict(zg, bx[te], bay[te]), zone_predict(zs, bx[te], bay[te])
        for h in hyp.values():
            rk = (h["fold"] == k).to_numpy()
            h.loc[rk, "V"] = m.predict(h.loc[rk, cols].to_numpy())
            hx, hy = h.loc[rk, "ball_x"].to_numpy(float), h.loc[rk, "ball_absy"].to_numpy(float)
            h.loc[rk, "Zg"], h.loc[rk, "Zs"] = zone_predict(zg, hx, hy), zone_predict(zs, hx, hy)
        learned.append({"W_s": W, "fold": k, "press_r": rb, "press_r_at_edge": rb in (V3F_RGRID[0], V3F_RGRID[-1]),
                        **{f"hp_{a}": b for a, b in hb.items()}, "n_iter": m.n_iter_,
                        "hp_at_edge": any(hb[a] in (v[0], v[-1]) for a, v in g3.items()),
                        "zone_grid": str(cg), "zone_grid_edge": eg, "zone_smooth_h": cs, "zone_smooth_edge": es,
                        "selection_rule": P.SELECTION_RULE.value, **{f"inner_mse_r{rr:g}": s.mean for rr, s in sr.items()},
                        **{f"inner_se_r{rr:g}": s.se for rr, s in sr.items()},
                        **{f"inner_mse_hp{i}": s.mean for i, s in sh.items()}, **{f"inner_se_hp{i}": s.se for i, s in sh.items()}})
        log(f"altfit W {W}s fold {k}: r={rb} hp={hb} iters={m.n_iter_} ({time.perf_counter() - t0:.0f} s)")
    pd.DataFrame(learned).to_csv(OUTPUT_DIR / f"alt_learned_W{W}.csv", index=False)
    R = R3[["match_id", "event_id", "frame", "player_id", "fold", "state_ok", "y", "ball_x", "ball_absy"]].copy()
    R["y_alt"], R["V_alt"], R["Zg"], R["Zs"] = y_all, oof, zgo, zso
    R["sf"], R["sa"] = T_[f"sf_{W}"].to_numpy(bool), T_[f"sa_{W}"].to_numpy(bool)
    R.to_parquet(CACHE / f"step4_alt_real_W{W}.parquet", index=False)
    op = pd.read_parquet(CACHE / "step4_hyp3_options.parquet", columns=KEYS3 + ["is_receiver"])
    ix = pd.Series(np.arange(len(op)))
    s_, l_, f_ = (hyp[k_].set_index("opt_row") for k_ in ("succ", "lossdest", "feas"))
    op["V_alt_s"], op["Zg_s"], op["Zs_s"] = ix.map(s_["V"]), ix.map(s_["Zg"]), ix.map(s_["Zs"])
    op["V_alt_loss"], op["V_alt_feas"] = -ix.map(l_["V"]), -ix.map(f_["V"])
    op["V2_lossdest_check"] = -ix.map(l_["V2_check"]) if "V2_check" in l_.columns else np.nan
    op.to_parquet(CACHE / f"step4_alt_option_values_W{W}.parquet", index=False)
    log(f"altfit W {W}s: done")


def stage_altreport(n):
    t_rep = time.perf_counter()
    wj, _ = alt_w()
    Ws = [wj["W_main"]] + ([wj["W_sens"]] if wj["W_sens"] != wj["W_main"] and
                           (CACHE / f"step4_alt_option_values_W{wj['W_sens']}.parquet").exists() else [])
    ps1 = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=["match_id", "event_id", "player_targeted_id", "pass_outcome"])
    recs = pd.read_parquet(CACHE / "step2c_receptions.parquet").merge(ps1, on=["match_id", "event_id"], how="left")
    ov = pd.read_parquet(CACHE / "step4_option_values.parquet", columns=KEYS3 + ["V_loss_iii"])
    val, chk, ovs = [], [], {}
    for W in Ws:
        R = pd.read_parquet(CACHE / f"step4_alt_real_W{W}.parquet")
        op = pd.read_parquet(CACHE / f"step4_alt_option_values_W{W}.parquet")
        ovs[W] = op
        ok = R["state_ok"].to_numpy(bool) & R["V_alt"].notna().to_numpy() & np.isfinite(R["y_alt"].to_numpy(float))
        q = R[ok].reset_index(drop=True)
        b = Boot(q["match_id"])
        y, V, Zg, Zs = (q[c].to_numpy(float) for c in ("y_alt", "V_alt", "Zg", "Zs"))
        for zn, Z in (("Zgrid", Zg), ("Zsmooth", Zs)):
            t = ci3(b, lambda i: np.mean((V[i] - y[i]) ** 2) - np.mean((Z[i] - y[i]) ** 2))
            val.append({"W_s": W, "criterion": f"A1 dMSE V_alt - {zn}", "n": len(q), "est": t[0], "lo": t[1], "hi": t[2],
                        "pass": t[2] < 0})
        sf, sa = q["sf"].to_numpy(bool), q["sa"].to_numpy(bool)
        for lab, sc, zz, yy in (("for", V, Zg, sf), ("against", -V, -Zg, sa)):
            t = ci3(b, lambda i: auc(sc[i], yy[i]) - auc(zz[i], yy[i]))
            val.append({"W_s": W, "criterion": f"A2 dAUC shot {lab} V_alt - Zgrid", "n": len(q), "est": t[0], "lo": t[1],
                        "hi": t[2], "pass": t[1] > 0, "detail": f"AUC {auc(sc, yy):.4f} vs zone {auc(zz, yy):.4f}"})
        R["rec_row"] = np.arange(len(R))
        st = R[["match_id", "frame", "player_id", "rec_row"]].rename(columns={"player_id": "player_targeted_id", "frame": "rec_frame"})
        rj = recs.merge(st, on=["match_id", "rec_frame", "player_targeted_id"], how="inner")
        cc = op[op["is_receiver"].astype(bool)].merge(rj[["match_id", "event_id", "rec_ok", "pass_outcome", "rec_row"]],
                                                      on=["match_id", "event_id"], how="inner")
        cc = cc[(cc["pass_outcome"] == "successful") & cc["rec_ok"].astype(bool)].reset_index(drop=True)
        RR = R.iloc[cc["rec_row"].to_numpy()].reset_index(drop=True)
        okc = RR["V_alt"].notna().to_numpy() & np.isfinite(RR["y_alt"].to_numpy(float)) & cc["V_alt_s"].notna().to_numpy()
        cc, RR = cc[okc].reset_index(drop=True), RR[okc].reset_index(drop=True)
        bC = Boot(cc["match_id"])
        E_, Vh, Vr = RR["y_alt"].to_numpy(float), cc["V_alt_s"].to_numpy(float), RR["V_alt"].to_numpy(float)
        for zn, Z in (("Zgrid", cc["Zg_s"].to_numpy(float)), ("Zsmooth", cc["Zs_s"].to_numpy(float))):
            t = ci3(bC, lambda i: np.mean(np.abs(Vh[i] - E_[i]) - np.abs(Z[i] - E_[i])))
            val.append({"W_s": W, "criterion": f"A3 c2 V_alt_hyp vs {zn}", "n": len(cc), "est": t[0], "lo": t[1],
                        "hi": t[2], "pass": t[2] < 0})
        t = ci3(bC, lambda i: np.mean(np.abs(Vh[i] - Vr[i])))
        val.append({"W_s": W, "criterion": "info mean |V_alt_hyp - V_alt_real(OOF)|", "n": len(cc), "est": t[0],
                    "lo": t[1], "hi": t[2], "pass": np.nan, "detail": f"between-state SD of V_alt_real {np.std(Vr):.5f}"})
        t = ci3(bC, lambda i: spearman(Vh[i], Vr[i]))
        val.append({"W_s": W, "criterion": "info Spearman V_alt_hyp vs V_alt_real", "n": len(cc), "est": t[0],
                    "lo": t[1], "hi": t[2], "pass": np.nan})
        lchk = pd.concat([pd.read_parquet(f_, columns=["opt_row", "V2_check"])
                          for f_ in sorted(CACHE.glob("step4_alt_states_lossdest_f*.parquet"))]).set_index("opt_row")["V2_check"]
        op["V2_lossdest_check"] = -pd.Series(np.arange(len(op))).map(lchk).to_numpy()
        m_ = op.merge(ov, on=KEYS3, how="left")
        okv = m_["V2_lossdest_check"].notna() & m_["V_loss_iii"].notna()
        chk += [{"W_s": W, "check": "Spearman V2 on the new destination-loss states vs stored V_loss_iii",
                 "value": spearman(m_.loc[okv, "V2_lossdest_check"].to_numpy(), m_.loc[okv, "V_loss_iii"].to_numpy())},
                {"W_s": W, "check": "median |V2 new dest-loss - stored V_loss_iii|",
                 "value": float(np.median(np.abs(m_.loc[okv, "V2_lossdest_check"] - m_.loc[okv, "V_loss_iii"])))},
                {"W_s": W, "check": "SD of stored V_loss_iii", "value": float(m_.loc[okv, "V_loss_iii"].std())},
                {"W_s": W, "check": "share options with V_alt_s, V_alt_loss, V_alt_feas all finite",
                 "value": float(op[["V_alt_s", "V_alt_loss", "V_alt_feas"]].notna().all(1).mean())}]
        for c_ in ("V_alt_s", "V_alt_loss", "V_alt_feas"):
            chk.append({"W_s": W, "check": f"mean {c_} (all options) / executed completed mean", "value":
                        f"{op[c_].mean():.5f} / {cc[c_].mean() if c_ in cc else np.nan:.5f}"})
    vt, ct = pd.DataFrame(val), pd.DataFrame(chk)
    acc = {W: bool(vt[(vt["W_s"] == W) & vt["criterion"].str.startswith("A")]["pass"].astype(bool).all()) for W in Ws}
    vt.to_csv(OUTPUT_DIR / "alt_validation.csv", index=False)
    ct.to_csv(OUTPUT_DIR / "alt_checks.csv", index=False)
    # ---- step 5 v6 file: v5 final file + EV_alt
    f5 = pd.read_parquet(CACHE / P.STEP5_V5_FINAL_PQ.value)
    e5 = f5["P_exec"] * f5["p_ge"] * f5["V_success"] + f5["P_exec"] * (1 - f5["p_ge"]) * f5["V_loss_dest"] + \
        (1 - f5["P_exec"]) * f5["V_feas"]
    ident = float(np.nanmax(np.abs(e5 - f5["EV"])))
    for W, tag in zip(Ws, ("EV_alt", "EV_alt_sens")):
        o = ovs[W][KEYS3 + ["V_alt_s", "V_alt_loss", "V_alt_feas"]].rename(columns=lambda c_: c_ if c_ in KEYS3 else f"{c_}{tag[6:]}")
        f5 = f5.merge(o, on=KEYS3, how="left", validate="one_to_one")
        sfx = tag[6:]
        f5[tag] = f5["P_exec"] * f5["p_ge"] * f5[f"V_alt_s{sfx}"] + f5["P_exec"] * (1 - f5["p_ge"]) * f5[f"V_alt_loss{sfx}"] + \
            (1 - f5["P_exec"]) * f5[f"V_alt_feas{sfx}"]
        chk_ = {"W_s": W, "check": f"{tag}: NaN share", "value": float(f5[tag].isna().mean())}
        ct = pd.concat([ct, pd.DataFrame([chk_])], ignore_index=True)
    ct = pd.concat([ct, pd.DataFrame([{"W_s": np.nan, "check": "v5 EV identity max |P_exec p_ge V_s + ... - EV|",
                                       "value": ident}])], ignore_index=True)
    ct.to_csv(OUTPUT_DIR / "alt_checks.csv", index=False)
    f5.to_parquet(CACHE / P.STEP5_V6_FINAL_PQ.value, index=False)
    # ---- constants
    crow = [{"name": nm, "value": str(getattr(P, nm).value), "tag": getattr(P, nm).tag, "why": getattr(P, nm).why}
            for nm in dir(P) if nm.startswith("STEP4_ALT_")]
    crow += [{"name": f"learned: {k_}", "value": str(v), "tag": "LEARNED", "why": "altprep"} for k_, v in wj.items()]
    pd.DataFrame(crow).to_csv(OUTPUT_DIR / "alt_constants.csv", index=False)
    # ---- md
    xgt, wt, lc = (pd.read_csv(OUTPUT_DIR / f) for f in ("alt_xg.csv", "alt_W.csv", "alt_losscost.csv"))
    lrn = pd.concat([pd.read_csv(OUTPUT_DIR / f"alt_learned_W{W}.csv") for W in Ws], ignore_index=True)
    lcm = lc[lc["zone"] == "all"]
    lcz = lc[lc["value"].isin(["SC EPV", f"alt W={wj['W_main']}", f"alt W={wj['W_sens']}", f"goals W={wj['W_main']}"])]
    hm = lc[(lc["zone"] == "all") & (lc["value"] == f"alt W={wj['W_main']}")].iloc[0]
    txt = [f"\n_ALT results generated {time.strftime('%Y-%m-%d %H:%M')} (all 20 matches). Every number below is [MEASURED] "
           "from `outputs/alt_*.csv`._\n",
           "### ALT.1 Shot-quality model (OOF, match folds; `alt_xg.csv`)\n", md_table(xgt),
           f"\nShot weight used: **{'OOF xG' if wj['use_xg'] else 'unweighted (q = 1)'}** (rule: OOF dLL CI upper < 0).\n",
           "### ALT.2 Horizon W (OOF R² of y_W; `alt_W.csv`)\n", md_table(wt),
           f"\n**W_main = {wj['W_main']} s** (edge of the grid: {wj['edge']}); sensitivity W_sens = {wj['W_sens']} s.\n",
           "### ALT.3 Loss cost: value after completed vs failed passes, passer's side (`alt_losscost.csv`)\n",
           "All passes (c = −m_f / (m_s − m_f); c − c_SC paired):\n", md_table(lcm),
           "\nBy passer third (SC, alt at W_main and W_sens, goals at W_main):\n", md_table(lcz),
           f"\n**H (pre-registered, W_main = {wj['W_main']} s): {'SUPPORTED' if bool(hm['H_supported']) else 'NOT SUPPORTED'}** "
           f"(c − c_SC = {hm['c_minus_cSC']:.3f} [{hm['dc_lo']:.3f}; {hm['dc_hi']:.3f}]; m_f = {hm['m_fail']:.5f} "
           f"[{hm['m_fail_lo']:.5f}; {hm['m_fail_hi']:.5f}]).\n",
           "### ALT.4 V_alt learned per fold (`alt_learned_W*.csv`)\n",
         md_table(lrn[[c for c in lrn.columns if not c.startswith(("inner_mse_", "inner_se_"))]]),
           "\n### ALT.5 Checks (`alt_checks.csv`)\n", md_table(ct),
           "\n### ALT.6 Validation (`alt_validation.csv`)\n", md_table(vt),
           "\n" + "\n".join(f"- W = {W} s: V_alt **{'VALIDATED' if a_ else 'NOT validated (provisional)'}** (A1, A2, A3)."
                            for W, a_ in acc.items()),
           f"\n\nStep 5 file: `outputs/cache/{P.STEP5_V6_FINAL_PQ.value}` (v5 file + `EV_alt`"
           f"{', `EV_alt_sens`' if len(Ws) > 1 else ''}).\n", f"\n_altreport runtime {time.perf_counter() - t_rep:.0f} s._\n"]
    mdp = OUTPUT_DIR / RESULTS_MD
    body = results_md(mdp)
    marker = "<!-- ALT RESULTS BELOW ARE WRITTEN BY pipeline/step4_value.py --stage altreport -->"
    hand = "<!-- ALT HAND-WRITTEN NOTES BELOW (kept by --stage altreport) -->"
    notes = hand + body.split(hand, 1)[1] if hand in body else ""
    mdp.write_text(body.split(marker)[0] + marker + "\n" + "\n".join(txt) + ("\n" + notes if notes else ""), encoding="utf-8")
    print(vt.to_string())
    print(ct.to_string())
    log("altreport: done")


def main():
    global SFX, FOLD_ARG, ALTW
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["states", "hypo", "fit", "a2", "report", "all", "motion_data",
                                                       "motion_fit", "hypo3", "fit3", "report3", "v2", "v3phys", "v3feas",
                                                       "v3states", "v3fit", "v3pred", "v3report", "v3surf", "v3",
                                                       "v4scale", "v4states", "v4report", "ptmech", "ptest",
                                                       "osdiag", "osfit", "osstates", "osrep", "jdfit", "jdstates", "jdrep",
                                                       "altprep", "altstates", "altfit", "altreport", "final"])
    ap.add_argument("--altw", default="main", choices=["main", "sens"], help="altfit / altreport: W_main or W_sens")
    ap.add_argument("--matches", type=int, default=0)
    ap.add_argument("--fold", default="all", help="motion_fit / v4states / osstates / jdfit / jdstates: comma-separated outer folds (default all)")
    a = ap.parse_args()
    SFX = "_debug" if a.matches else ""
    FOLD_ARG = a.fold
    ALTW = a.altw
    stages = ["states", "hypo", "fit", "a2", "report"] if a.stage == "all" else \
        ["motion_data", "motion_fit", "hypo3", "fit3", "report3"] if a.stage == "v2" else \
        ["v3phys", "v3feas", "v3states", "v3fit", "v3pred", "v3report"] if a.stage == "v3" else [a.stage]
    for s in stages:
        log(f"=== stage {s}")
        globals()[f"stage_{s}"](a.matches)
    log("finished")


if __name__ == "__main__":
    main()
