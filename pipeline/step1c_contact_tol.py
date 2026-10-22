"""Step 1c contact rule: compare the tie tolerance of the contact frame (fixed 0.10 m, 0, LEARNED from tracking noise)
with a threshold-free kick-impulse rule. Reads step1c_passes (sample, flags) and the raw tracking.

Rules (STEP1C_CONTACT_RULE):
  tie_fixed    min passer-ball distance, ties within 0.10 m (REGLA), latest tied frame       (a)
  tie0         same, tolerance 0                                                           (b)
  tie_learned  same, tolerance = z * sqrt(2) * sigma_D; sigma_D = noise sd of the passer-ball distance, LEARNED
               from the one-step-ahead residuals of the causal local polynomial (STEP1C_CAUSAL_WINDOW/ORDER, LEARNED)
               on the distance series during player possessions (ball at the feet), robust sd (MAD), divided by
               sqrt(1 + |f|^2) (f = one-step prediction coefficients) to remove the prediction's own variance;
               sqrt(2): the difference of two noisy distances; z = 1.96 (REGLA: 95 % two-sided)              (c)
  impulse      argmax over the same window of |p(t+1) - 2 p(t) + p(t-1)| (raw 3-D ball positions): the frame of
               the largest ball velocity change = the kick impulse. No constant                            (d)

Run:  <python> pipeline/step1c_contact_tol.py
Writes outputs/step3v5_contact_tol_noise.csv (learned tolerance), step3v5_contact_tol_offsets.csv (by rule x pass
group), step3v5_contact_tol_summary.csv (all passes), outputs/cache/step1c_contact_rules.parquet (per pass).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup.loaders import load_events  # noqa: E402
from analytics_cup.tracking import tracking_arrays  # noqa: E402
from analytics_cup import params as P  # noqa: E402
import step1c_decision_dataset as s1c  # noqa: E402

DOFF = s1c.DOFF
EXT = np.arange(DOFF[0] - 1, DOFF[-1] + 2)  # one extra frame each side for the second difference
RULES = ["tie_fixed", "tie0", "tie_learned", "impulse"]


def pred_coeffs(w, k):
    """One-step-ahead prediction weights of a least-squares polynomial of order k on the last w frames."""
    t = np.arange(-w + 1, 1, dtype=float)
    V = np.vander(t, k + 1, increasing=True)
    return np.vander(np.array([1.0]), k + 1, increasing=True) @ np.linalg.pinv(V)


def per_match(args):
    mid, keys, W, K = args
    ta = tracking_arrays(mid)
    n_f = len(ta.frame)
    f = pred_coeffs(W, K)[0]
    # ---- noise sample: possessions (ball at the feet), passer and ball detected
    ev = load_events(mid)
    pos = ev[ev["event_type"] == "player_possession"][["player_id", "frame_start", "frame_end"]]
    res = {"D": [], "bx": [], "by": [], "bz": [], "dD": []}
    for r in pos.itertuples(index=False):
        a, b = int(r.frame_start), int(r.frame_end)
        if b - a + 1 < W + 1 or r.player_id not in set(ta.player_ids):
            continue
        j = ta.col(r.player_id)
        sl = slice(a, b + 1)
        ok = ta.ball_detected[sl] & ta.detected[sl, j] & (ta.period[sl] == ta.period[a])
        series = {"D": np.hypot(*(ta.ball[sl, :2] - ta.xy[sl, j]).T), "bx": ta.ball[sl, 0], "by": ta.ball[sl, 1],
                  "bz": ta.ball[sl, 2]}
        okw = swv(ok, W + 1).all(1)
        for nm, s in series.items():
            e = s[W:] - swv(s, W)[:-1] @ f
            res[nm].append(e[okw])
        d = np.diff(series["D"])
        res["dD"].append(d[ok[1:] & ok[:-1]])
    res = {k: np.concatenate(v) if v else np.array([]) for k, v in res.items()}
    # ---- per pass: distance and ball position around frame_end
    k = keys
    fe = k["frame_end_event"].to_numpy(int)
    jj = np.array([ta.col(p) for p in k["player_id"]])
    F = fe[:, None] + EXT[None, :]
    okf = (F >= 0) & (F < n_f)
    Fc = np.clip(F, 0, n_f - 1)
    same = (ta.period[Fc] == ta.period[fe][:, None]) & okf
    B = np.where(same[..., None], ta.ball[Fc], np.nan)  # (n, E, 3)
    D = np.where(same, np.hypot(B[..., 0] - ta.xy[Fc, jj[:, None], 0], B[..., 1] - ta.xy[Fc, jj[:, None], 1]), np.nan)
    A = np.linalg.norm(B[:, 2:] - 2 * B[:, 1:-1] + B[:, :-2], axis=2)  # at EXT[1:-1] = DOFF
    bdet = np.where(same, ta.ball_detected[Fc], False)
    out = k[["match_id", "event_id"]].copy()
    for i, o in enumerate(EXT):
        out[f"D_{o}"], out[f"z_{o}"], out[f"bdet_{o}"] = D[:, i], B[:, i, 2], bdet[:, i]
    for i, o in enumerate(DOFF):
        out[f"A_{o}"] = A[:, i]
    return out, res


def robust_sd(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))), len(x)


def main():
    nw = P.STEP1_N_WORKERS.value
    sel = pd.read_csv(OUTPUT_DIR / "step1c_causal_velocity_selection.csv")
    b = sel[sel["selected"]].iloc[0]
    W, K = int(b["window"]), int(b["order"])
    ps = pd.read_parquet(OUTPUT_DIR / "cache" / "step1c_passes.parquet")
    base = ps[~ps["set_play_phase"] & ~ps["restart_taker_like"] & ~ps["offside"] & ps["passer_present"]].copy()
    base["group"] = s1c.pass_group(base)
    jobs = [(m, base.loc[base["match_id"] == m, ["match_id", "event_id", "player_id", "frame_end_event"]], W, K)
            for m in sorted(base["match_id"].unique())]
    with ProcessPoolExecutor(nw) as ex:
        out = list(ex.map(per_match, jobs))
    pp = pd.concat([o[0] for o in out], ignore_index=True)
    res = {k: np.concatenate([o[1][k] for o in out]) for k in out[0][1]}
    infl = float(np.sqrt(1 + (pred_coeffs(W, K) ** 2).sum()))
    z = P.STEP1C_CONTACT_TIE_Z.value
    nrows = []
    for nm in ["D", "bx", "by", "bz"]:
        sd, n = robust_sd(res[nm])
        nrows.append({"series": nm, "what": f"one-step residual, causal W{W} o{K}", "n": n, "robust_sd_resid_m": sd,
                      "pred_inflation": infl, "noise_sd_m": sd / infl, "diff_sd_m": sd / infl * np.sqrt(2),
                      "z": z, "tolerance_m": z * sd / infl * np.sqrt(2)})
    sd, n = robust_sd(res["dD"])
    nrows.append({"series": "dD", "what": "consecutive-frame distance difference at the feet (incl. true motion)",
                  "n": n, "robust_sd_resid_m": sd, "diff_sd_m": sd, "z": z, "tolerance_m": z * sd})
    noise = pd.DataFrame(nrows)
    noise.to_csv(OUTPUT_DIR / "step3v5_contact_tol_noise.csv", index=False)
    tol_l = float(noise.loc[noise["series"] == "D", "tolerance_m"].iloc[0])
    sz = float(noise.loc[noise["series"] == "bz", "diff_sd_m"].iloc[0]) * z
    print(noise.to_string())

    base = base.merge(pp, on=["match_id", "event_id"])
    Dm = base[[f"D_{o}" for o in DOFF]].to_numpy(float)
    Am = base[[f"A_{o}" for o in DOFF]].to_numpy(float)
    fs_off = (base["frame_start"] - base["frame_end_event"]).to_numpy(float)
    one_t = (base["frame_start"] == base["frame_end_event"]).to_numpy()
    win, mfs = P.STEP1C_CONTACT_WINDOW.value, P.STEP1C_CONTACT_MULTI_FROM_START.value
    offs = {"tie_fixed": s1c.contact_offsets(Dm, fs_off, one_t, win, 0.10, mfs)[0],
            "tie0": s1c.contact_offsets(Dm, fs_off, one_t, win, 0.0, mfs)[0],
            "tie_learned": s1c.contact_offsets(Dm, fs_off, one_t, win, tol_l, mfs)[0],
            "impulse": s1c.contact_impulse(Am, fs_off, one_t, win, mfs)[0]}
    E = {o: i for i, o in enumerate(EXT)}
    Dx = base[[f"D_{o}" for o in EXT]].to_numpy(float)
    Zx = base[[f"z_{o}" for o in EXT]].to_numpy(float)
    dmin = np.nanmin(np.where(np.isfinite(Dm), Dm, np.nan), 1)
    rows_p = base[["match_id", "event_id", "group"]].copy()
    for r, off in offs.items():
        ok = np.isfinite(off)
        ix = np.array([E[int(o)] if np.isfinite(o) else E[0] for o in off])
        n = np.arange(len(off))
        dz = Zx[n, ix] - Zx[n, ix - 1]
        dd = Dx[n, ix] - Dx[n, ix - 1]
        rows_p[f"off_{r}"] = np.where(ok, off, np.nan)
        rows_p[f"dz_{r}"] = np.where(ok, dz, np.nan)
        rows_p[f"dD_{r}"] = np.where(ok, dd, np.nan)
        rows_p[f"Dexcess_{r}"] = np.where(ok, Dx[n, ix] - dmin, np.nan)
    rows_p.to_parquet(OUTPUT_DIR / "cache" / "step1c_contact_rules.parquet", index=False)
    tab = []
    for g, d in [("all", rows_p)] + list(rows_p.groupby("group")):
        for r in RULES:
            o = d[f"off_{r}"]
            tab.append({"group": g, "rule": r, "n": len(d), "offset_median": o.median(), "offset_mean": o.mean(),
                        "share_before_fe": (o < 0).mean(), "share_at_fe": (o == 0).mean(), "share_after_fe": (o > 0).mean(),
                        "same_as_a": (o == d["off_tie_fixed"]).mean(),
                        "within1_of_a": ((o - d["off_tie_fixed"]).abs() <= 1).mean(),
                        "dz_median_m": d[f"dz_{r}"].median(), "share_rising": (d[f"dz_{r}"] > sz).mean(),
                        "share_moving_away": (d[f"dD_{r}"] > tol_l).mean(),
                        "Dexcess_median_m": d[f"Dexcess_{r}"].median(), "no_contact": o.isna().mean()})
    tab = pd.DataFrame(tab)
    tab.to_csv(OUTPUT_DIR / "step3v5_contact_tol_offsets.csv", index=False)
    tab[tab["group"] == "all"].to_csv(OUTPUT_DIR / "step3v5_contact_tol_summary.csv", index=False)
    print(f"learned tolerance {tol_l:.4f} m; rising threshold {sz:.4f} m")
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
