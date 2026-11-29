"""Contact-frame plumbing shared by the v5 leak check and the v5 fit (imports v2 / v3 / v4, which stay unchanged).

apply(v2, v3, v4, cache_cls, tag) re-points the v2-v4 module globals to the contact-frame caches (step1c_*, step2c_*,
step3v5_* via src/analytics_cup/frames.py) and replaces three functions whose frame logic depends on the decision
frame:
  ball_stage        tracked ball from the CONTACT to the next player possession; the next possession is searched
                    after the event frame_end (a one-touch contact can precede the passer's own possession start)
  next_possession   searched after the event frame_end; n1_lag measured from the contact
  _passer_state_match (block D) incoming ball over V4_INCOMING_WINDOW_FRAMES ending STRICTLY before the contact
                    (min(frame_start, contact - 1)); passer displacement frame_start -> contact
Must be called at import time of the caller (Windows spawn re-imports the caller in every worker).
"""
import numpy as np
import pandas as pd

from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR
from analytics_cup.loaders import load_ball, load_events
from analytics_cup.tracking import coordinate_step, tracking_arrays

KEY = ["match_id", "event_id"]
FPS = P.TRACKING_FPS.value
_M = {}
# Un-hardcoded v5 inputs (q-axis blend, learned incoming-ball filter). Env AC_V5_UNHARDCODE=0 restores the v4 forms;
# the contact-rule comparison runs (AC_CONTACT_TAG set) default to the v4 forms so that they differ from the
# baseline leak check only in the contact frame.
UNHARDCODE = __import__("os").environ.get("AC_V5_UNHARDCODE",
                                          "0" if __import__("os").environ.get("AC_CONTACT_TAG") else "1") == "1"


def ball_stage(p: pd.DataFrame):
    """v2.ball_stage on the contact frame (see the module docstring)."""
    v2 = _M["v2"]
    f_sum, f_frames = v2.CACHE / "step3v2_ball_flight.parquet", v2.CACHE / "step3v2_ball_frames.parquet"
    if f_sum.exists() and f_frames.exists():
        s = pd.read_parquet(f_sum)
        if set(map(tuple, p[KEY].to_numpy())) <= set(map(tuple, s[KEY].to_numpy())):
            return s, pd.read_parquet(f_frames)
    fe_ev = p["frame_end_event"] if "frame_end_event" in p else p["frame_end"]
    p = p.assign(fe_ev_=fe_ev.to_numpy())
    rows, frames = [], []
    for mid in np.sort(p["match_id"].unique()):
        b = load_ball(int(mid))
        ev = load_events(int(mid))
        starts = np.sort(ev.loc[ev["event_type"] == "player_possession", "frame_start"].to_numpy(int))
        bx, by, bz, bd = (b[c].to_numpy() for c in ["x", "y", "z", "detected"])
        for r in p[p["match_id"] == mid].itertuples(index=False):
            c, fe = int(r.frame_end), int(r.fe_ev_)
            j = np.searchsorted(starts, max(fe, c), side="right")
            nxt = int(starts[j]) if j < len(starts) else len(b) - 1
            sl = slice(c, nxt + 1)
            z = bz[sl]
            rows.append({"match_id": mid, "event_id": r.event_id, "next_pp_lag_frames": nxt - c,
                         "max_z": float(np.nanmax(z)) if np.isfinite(z).any() else np.nan,
                         "frac_ball_detected": float(bd[sl].mean()), "z_at_next_pp": float(bz[nxt])})
            s = r.attack_sign
            frames.append(pd.DataFrame({"match_id": mid, "event_id": r.event_id,
                                        "k": np.arange(nxt - c + 1, dtype=np.int32),
                                        "x": (s * bx[sl]).astype(np.float32), "y": (s * by[sl]).astype(np.float32),
                                        "z": z.astype(np.float32), "detected": bd[sl]}))
        v2.log(f"ball (contact frame) {mid}")
    s, fr = pd.DataFrame(rows), pd.concat(frames, ignore_index=True)
    s.to_parquet(f_sum, index=False)
    fr.to_parquet(f_frames, index=False)
    return s, fr


def next_possession(p):
    v4 = _M["v4"]
    pe = p.assign(frame_end=p["frame_end_event"]) if "frame_end_event" in p else p
    d = _M["next_possession_v4"](pe)
    if "frame_end_event" in p and "n1_frame" in d:
        c = p.set_index(KEY)["frame_end"]
        d["n1_lag"] = d["n1_frame"].to_numpy() - c.loc[list(map(tuple, d[KEY].to_numpy()))].to_numpy()
    return d


def _learned(name):
    """LEARNED values of pipeline/step3v5_unhardcode.py (outputs/step3v5_unhardcode_<name>.csv)."""
    t = pd.read_csv(OUTPUT_DIR / f"step3v5_unhardcode_{name}.csv")
    return t[t["selected"]].iloc[0] if "selected" in t else t.iloc[0]


def _poly_deriv(w, k):
    """Weights (oldest first) of the first derivative at the last frame of a least-squares polynomial of order k
    fitted on w frames (per frame)."""
    t = np.arange(-w + 1, 1, dtype=float)
    return np.linalg.pinv(np.vander(t, k + 1, increasing=True))[1]


def incoming_velocity(B: np.ndarray, dw: np.ndarray, step: float, span_s: float) -> np.ndarray:
    """dw @ B (B: window positions, oldest first; span_s: window length in s), or exactly 0 when the displacement it
    implies over the window, |v| span_s, is below half the coordinate step (params TRACKING_COORD_STEP; the midpoint
    between no displacement and one step): the direction of a displacement the tracking cannot resolve is roundoff.
    For the learned filter (window 3, order 2) the velocities lie on a step * 5 / s lattice, whose first non-zero
    point implies exactly one step over the window; the v4 form gives the end-to-end displacement itself."""
    v = dw @ B
    return np.zeros(B.shape[1]) if np.hypot(*v) * span_s < step / 2 else v


def q_axes(x, y, vx, vy, bx, by):
    """v5 q frame axis (V5_Q_AXIS_BLEND): speed-weighted blend of the velocity direction and the direction to the
    ball, weight w = s^2 / (s^2 + 2 sigma_v^2) (signal / (signal + noise) of the squared speed; sigma_v = per-coordinate
    noise sd of the causal velocity, LEARNED from its one-step error); replaces the hard switch at 0.1 m/s."""
    if "sig_v" not in _M:
        _M["sig_v"] = float(_learned("sigv")["vel_noise_sd_per_coord_ms"])
    eps = 1e-9
    x, y, vx, vy, bx, by = (np.asarray(a, float) for a in (x, y, vx, vy, bx, by))
    vx, vy = np.nan_to_num(vx), np.nan_to_num(vy)
    sp = np.hypot(vx, vy)
    db = np.maximum(np.hypot(bx - x, by - y), eps)
    w = sp ** 2 / (sp ** 2 + 2 * _M["sig_v"] ** 2)
    ux = w * vx / np.maximum(sp, eps) + (1 - w) * (bx - x) / db
    uy = w * vy / np.maximum(sp, eps) + (1 - w) * (by - y) / db
    n = np.maximum(np.hypot(ux, uy), eps)
    return ux / n, uy / n, sp


def _passer_state_match(args):
    """Block D state on the contact frame: incoming ball strictly before contact, displacement frame_start -> contact."""
    mid, q = args
    ta = tracking_arrays(int(mid))
    if UNHARDCODE:  # V5_INCOMING_FILTER: causal polynomial (window, order) LEARNED by one-step error
        b = _learned("incoming")
        W, K = int(b["window"]), int(b["order"])
        dw = _poly_deriv(W, K) * FPS
    else:  # v4 form: displacement over V4_INCOMING_WINDOW_FRAMES frames ending at e
        W = P.V4_INCOMING_WINDOW_FRAMES.value + 1
        dw = np.zeros(W)
        dw[0], dw[-1] = -FPS / (W - 1), FPS / (W - 1)
    step = coordinate_step(ta.ball[:, :2])
    rows = []
    for r in q.itertuples(index=False):
        s = int(r.attack_sign)
        fs, c = int(r.frame_start), int(r.frame_end)
        e = min(fs, c - 1)
        ok = e - W + 1 >= 0 and ta.period[e] == ta.period[e - W + 1] == ta.period[c]
        vin = (incoming_velocity(ta.ball[e - W + 1:e + 1, :2], dw, step, (W - 1) / FPS) * s if ok
               else np.array([np.nan, np.nan]))
        j = np.flatnonzero(ta.player_ids == r.player_id)
        d = np.array([np.nan, np.nan])
        if len(j):
            d = (ta.xy[c, j[0]] - ta.xy[min(fs, c), j[0]]) * s
        rows.append((mid, r.event_id, vin[0], vin[1], d[0], d[1]))
    return pd.DataFrame(rows, columns=KEY + ["vin_x", "vin_y", "disp_x", "disp_y"])


def apply(v2, v3, v4, cache_cls, tag):
    """Re-point v2 / v3 / v4 to the contact-frame namespace `cache_cls`; logs and v4-stage files get the `tag`."""
    if _M:
        return
    _M.update(v2=v2, v3=v3, v4=v4, next_possession_v4=v4.next_possession)
    cache = cache_cls(OUTPUT_DIR) / "cache"
    log = OUTPUT_DIR / f"{tag}_run.log"
    for m in (v2, v3, v4):
        m.CACHE = cache
        m.LOG = log
    v3.SCREEN_PQ = cache / "step3v3_dest_screen.parquet"
    v4.FITS_PKL = cache / "step3v4_fits.pkl"
    v4.NEXT_PQ = cache / "step3v4_next_possession.parquet"
    v4.FLIGHT_PQ = cache / "step3v4_flight_players.parquet"
    v4.V3_SCREEN_PQ = cache / "step3v3_dest_screen.parquet"
    v4.AVAIL_PQ = cache / "step3v4_avail.parquet"
    v4.OUTC = cache
    v2.ball_stage = ball_stage
    v4.next_possession = next_possession
    v4._passer_state_match = _passer_state_match
    if UNHARDCODE:
        v4.q_axes = q_axes
    return cache
