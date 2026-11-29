"""Tracking as dense arrays (frame x player), attack-direction helpers and velocity smoothing.

Tracking frames are contiguous from 0 (checked in scripts/step0_load_check.py), so the row index of every
array below is the frame number.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .config import TRACKING_FPS
from .loaders import load_match, load_tracking

SIDE_SIGN = {"left_to_right": 1, "right_to_left": -1}


@dataclass
class TrackingArrays:
    match_id: int
    frame: np.ndarray          # (F,)
    period: np.ndarray         # (F,) float, NaN outside periods
    ball: np.ndarray           # (F, 3) x, y, z; NaN when missing
    ball_detected: np.ndarray  # (F,) bool
    player_ids: np.ndarray     # (P,) every player that appears in the file
    team_ids: np.ndarray       # (P,)
    xy: np.ndarray             # (F, P, 2) float32; NaN when the player is not in the frame
    detected: np.ndarray       # (F, P) bool
    attack_sign: dict          # {(team_id, period): +1 / -1}, direction of attack in raw coordinates

    @property
    def present(self) -> np.ndarray:
        return ~np.isnan(self.xy[..., 0])

    def col(self, player_id) -> int:
        return int(np.flatnonzero(self.player_ids == player_id)[0])


def attack_signs(match: dict) -> dict:
    """+1 if the team attacks towards +x in raw tracking coordinates in that period, else -1."""
    home, away = match["home_team"]["id"], match["away_team"]["id"]
    out = {}
    for period, side in enumerate(match["home_team_side"], start=1):
        out[(home, period)] = SIDE_SIGN[side]
        out[(away, period)] = -SIDE_SIGN[side]
    return out


def tracking_arrays(match_id: int) -> TrackingArrays:
    match = load_match(match_id)
    frames, pl = load_tracking(match_id)
    n_f = int(frames["frame"].max()) + 1
    assert (frames["frame"].to_numpy() == np.arange(n_f)).all(), "tracking frames not contiguous from 0"
    team_of = {p["id"]: p["team_id"] for p in match["players"]}
    pids = np.array(sorted(pl["player_id"].unique()))
    col = pd.Series(np.arange(len(pids)), index=pids)
    xy = np.full((n_f, len(pids), 2), np.nan, dtype=np.float32)
    det = np.zeros((n_f, len(pids)), dtype=bool)
    fi, ci = pl["frame"].to_numpy(), col.loc[pl["player_id"]].to_numpy()
    xy[fi, ci, 0], xy[fi, ci, 1] = pl["x"].to_numpy(), pl["y"].to_numpy()
    det[fi, ci] = pl["is_detected"].to_numpy()
    return TrackingArrays(
        match_id=match_id,
        frame=frames["frame"].to_numpy(),
        period=frames["period"].astype("float").to_numpy(),
        ball=frames[["ball_x", "ball_y", "ball_z"]].astype(float).to_numpy(),
        ball_detected=frames["ball_detected"].astype("boolean").fillna(False).to_numpy(dtype=bool),
        player_ids=pids,
        team_ids=np.array([team_of[p] for p in pids]),
        xy=xy, detected=det, attack_sign=attack_signs(match))


def coordinate_step(values: np.ndarray) -> float:
    """Quantisation step of tracking coordinates (params TRACKING_COORD_STEP): the smallest gap between distinct
    finite values. Raises ValueError unless every value is a multiple of the step within the rounding bound of the
    parse (each value and the step carry at most one and two units in the last place of the largest |value|), and
    unless that bound can reject values off the grid: it must be below 1/4, the mean of |v/step - k| for values
    uniform between grid points."""
    v = np.unique(np.asarray(values, float)[np.isfinite(values)])
    if len(v) < 2:
        raise ValueError(f"a coordinate step needs at least two distinct finite values, got {len(v)}")
    step = float(np.diff(v).min())
    k = np.round(v / step)
    vmax = float(np.abs(v).max())
    bound = (0.5 + 2.0 * float(np.abs(k).max())) * float(np.spacing(vmax)) / step
    resid = float(np.abs(v / step - k).max())
    if not resid <= bound < 0.25:
        raise ValueError(f"coordinates are not on a grid of step {step:.6g}: max |v/step - k| {resid:.3g} > {bound:.3g}")
    return step


def continuous_runs(valid: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of the maximal runs where `valid` is True."""
    d = np.diff(np.concatenate(([0], valid.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def smoothed_velocity(xy: np.ndarray, period: np.ndarray, window: int = 7, polyorder: int = 2,
                      split: np.ndarray | None = None) -> np.ndarray:
    """Savitzky-Golay velocity (m/s), computed separately on each continuous stretch.

    xy: (F, P, 2) positions; period: (F,). A stretch breaks where the position is missing or the period
    changes; if `split` (F, P) bool is given, it also breaks wherever `split` changes value (for example
    detected / not detected). Stretches shorter than `window` get a plain central difference (or NaN for
    a single frame).
    """
    n_f, n_p, _ = xy.shape
    v = np.full_like(xy, np.nan)
    dt = 1.0 / TRACKING_FPS
    per = np.nan_to_num(period, nan=-1)
    for j in range(n_p):
        ok = ~np.isnan(xy[:, j, 0]) & (per > 0)
        brk = np.zeros(n_f, dtype=bool)
        brk[1:] = per[1:] != per[:-1]
        if split is not None:
            brk[1:] |= split[1:, j] != split[:-1, j]
        seg_id = np.cumsum(brk | ~ok)
        for s, e in continuous_runs(ok):
            # further split [s, e) at breaks
            ids = seg_id[s:e]
            cuts = np.flatnonzero(np.diff(ids)) + 1
            for a, b in zip(np.r_[0, cuts] + s, np.r_[cuts, e - s] + s):
                n = b - a
                if n >= window:
                    v[a:b, j] = savgol_filter(xy[a:b, j], window, polyorder, deriv=1, delta=dt, axis=0)
                elif n >= 2:
                    v[a:b, j] = np.gradient(xy[a:b, j], dt, axis=0)
    return v


# ============================================================================================ causal velocity
def causal_poly_coeffs(window: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares polynomial of `order` on the last `window` samples (times -(window-1)..0, in frames).
    Returns (d, f): velocity at time 0 = d @ x / dt; one-step-ahead prediction x(+1) = f @ x."""
    tau = np.arange(-(window - 1), 1, dtype=float)
    pinv = np.linalg.pinv(np.vander(tau, order + 1, increasing=True))
    return pinv[1], pinv.sum(0)


def run_length(valid: np.ndarray, period: np.ndarray) -> np.ndarray:
    """(F, P) consecutive valid frames ending at each frame within one period (0 where invalid). Causal."""
    n_f = valid.shape[0]
    t = np.arange(n_f)[:, None]
    per = np.nan_to_num(period, nan=-1)
    bound = np.r_[True, per[1:] != per[:-1]][:, None]
    mark = np.where(~valid, t, np.where(bound, t - 1, -1))
    last = np.maximum.accumulate(mark, axis=0)
    return np.where(valid, t - last, 0)


def _shift_dot(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """out[t] = sum_i c[i] x[t - len(c) + 1 + i] (NaN for the first len(c) - 1 frames)."""
    w, n = len(c), x.shape[0]
    out = np.full(x.shape, np.nan)
    acc = np.zeros((n - w + 1,) + x.shape[1:])
    for i in range(w):
        acc += c[i] * x[i:n - w + 1 + i]
    out[w - 1:] = acc
    return out


def causal_velocity(xy: np.ndarray, period: np.ndarray, window: int, order: int) -> np.ndarray:
    """One-sided local-polynomial velocity (m/s) at each frame from frames <= t only, on continuous stretches
    (never across missing frames or periods). With fewer than `window` frames in the stretch so far the window
    shrinks (order min(order, n - 1)); a single frame gives NaN."""
    dt = 1.0 / TRACKING_FPS
    valid = ~np.isnan(xy[..., 0]) & (np.nan_to_num(period, nan=-1) > 0)[:, None]
    L = run_length(valid, period)
    x = np.nan_to_num(xy.astype(float))
    v = np.full(xy.shape, np.nan)
    for w in range(2, window + 1):
        m = (L >= window) if w == window else (L == w)
        if m.any():
            d, _ = causal_poly_coeffs(w, min(order, w - 1))
            v[m] = (_shift_dot(x, d) / dt)[m]
    return v


def one_step_sse(xy: np.ndarray, period: np.ndarray, detected: np.ndarray, window: int, order: int,
                 max_window: int) -> tuple[float, int]:
    """Sum of squared one-step-ahead position errors (m^2) of the causal polynomial, over the frames whose
    max_window + 1 frames up to the target are all detected (the same sample for every grid point)."""
    valid = ~np.isnan(xy[..., 0]) & detected & (np.nan_to_num(period, nan=-1) > 0)[:, None]
    L = run_length(valid, period)
    x = np.nan_to_num(xy.astype(float))
    _, f = causal_poly_coeffs(window, order)
    pred = _shift_dot(x, f)[:-1]
    ok = L[1:] >= max_window + 1
    e = x[1:] - pred
    return float((e[ok] ** 2).sum()), int(ok.sum())
