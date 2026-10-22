"""Step 3 v5: evidence for replacing hardcoded numeric constants by learned values or threshold-free methods.

Parts (--part, comma-separated; default all but avail):
  dir       V4_DIR_MIN_TRAVEL_M: initial ball direction at 1.5..7 m vs a threshold-free least-squares line over the first
            K flight frames, K LEARNED by the one-step-ahead prediction error (same criterion as the causal velocity).
            Each method scored by the Gaussian angle model sd = eps / d (MLE eps), completed passes, direction to the
            reception point -> mean log-likelihood per pass.
  incoming  V4_INCOMING_WINDOW_FRAMES: causal polynomial (window W, order k) on the ball positions strictly before the
            contact, (W, k) LEARNED by the one-step-ahead error of the ball position at e = min(frame_start, contact-1).
  window    STEP1C_CONTACT_WINDOW: offsets under the widest stored window; coverage and invariance.
  mixture   V2_TRAJ_MIXTURE_COMPONENTS: BIC of 1..4 Gaussian components on log10 max ball z.
  sigv      V4_Q_FRAME_MIN_SPEED: velocity noise sd of the causal filter (position noise x derivative-coefficient norm).
  reach     V3_REACH_QUANTILE: reach line and reception coverage at q = 0.95 / 0.99 / 0.999.
  avail     V4_AVAIL_HARMONICS / KNOT_QUANTILES: out-of-fold choice log-loss, harmonics 1..3 x 3..6 knots.
Writes outputs/step3v5_unhardcode_<part>.csv.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402

C, O = OUTPUT_DIR / "cache", OUTPUT_DIR
KEY = ["match_id", "event_id"]
FPS = 10.0


def coeffs(w, k, at):
    """Least-squares polynomial (order k) on frames -w+1..0: weights giving the value (at=1: one step ahead) or,
    with at='d', the first derivative at 0 (per frame)."""
    t = np.arange(-w + 1, 1, dtype=float)
    pinv = np.linalg.pinv(np.vander(t, k + 1, increasing=True))
    if at == "d":
        return pinv[1] if k >= 1 else np.zeros(w)
    return np.vander(np.array([float(at)]), k + 1, increasing=True)[0] @ pinv


def out(df, name):
    df.to_csv(O / f"step3v5_unhardcode_{name}.csv", index=False)
    print(f"---- {name}\n" + df.round(4).to_string(), flush=True)


# ------------------------------------------------------------------------------------------------ dir
def part_dir():
    bf = pd.read_parquet(C / "step3v5_ball_frames.parquet")
    nl = pd.read_parquet(C / "step3v5_ball_flight.parquet")[KEY + ["next_pp_lag_frames"]]
    rc = pd.read_parquet(C / "step2c_receptions.parquet")
    rc = rc[rc["rec_ok"]][KEY + ["x_trk_0", "y_trk_0"]]
    b = bf.merge(nl, on=KEY)
    b = b[(b["k"] < b["next_pp_lag_frames"]) & b["x"].notna()].sort_values(KEY + ["k"])
    p0 = b[b["k"] == 0][KEY + ["x", "y"]].rename(columns={"x": "bx", "y": "by"})
    b = b.merge(p0, on=KEY)
    b["dd"] = np.hypot(b["x"] - b["bx"], b["y"] - b["by"])
    tgt = rc.merge(p0, on=KEY)
    tgt["theta_rec"] = np.arctan2(tgt["y_trk_0"] - tgt["by"], tgt["x_trk_0"] - tgt["bx"])
    rows, dirs = [], {}
    for m in [1.5, 2.0, 3.0, 4.0, 5.0, 7.0]:
        f = b[(b["dd"] >= m) & (b["k"] > 0)].groupby(KEY, as_index=False).head(1)
        dirs[f"travel {m:g} m"] = f.assign(theta=np.arctan2(f["y"] - f["by"], f["x"] - f["bx"]))[KEY + ["theta", "dd"]]
    # threshold-free: LS line over frames 0..K (detected / tracked frames from the contact); K by one-step error
    W = {}
    g = b[b["k"] <= 15]
    piv_x = g.pivot_table(index=KEY, columns="k", values="x")
    piv_y = g.pivot_table(index=KEY, columns="k", values="y")
    X, Y = piv_x.to_numpy(), piv_y.to_numpy()
    sel = []
    for K in range(1, 12):
        f1 = coeffs(K + 1, 1, 1)  # fit on frames 0..K, predict K+1
        ok = np.isfinite(X[:, :K + 2]).all(1)
        e2 = (X[ok, :K + 1] @ f1 - X[ok, K + 1]) ** 2 + (Y[ok, :K + 1] @ f1 - Y[ok, K + 1]) ** 2
        sel.append({"K": K, "n": int(ok.sum()), "one_step_rmse_m": float(np.sqrt(e2.mean()))})
    sel = pd.DataFrame(sel)
    # same sample for every K: passes with frames 0..12 tracked
    ok_all = np.isfinite(X[:, :13]).all(1)
    for K in range(1, 12):
        f1 = coeffs(K + 1, 1, 1)
        e2 = (X[ok_all, :K + 1] @ f1 - X[ok_all, K + 1]) ** 2 + (Y[ok_all, :K + 1] @ f1 - Y[ok_all, K + 1]) ** 2
        sel.loc[sel["K"] == K, "one_step_rmse_common_m"] = float(np.sqrt(e2.mean()))
    sel.loc[:, "n_common"] = int(ok_all.sum())
    Kb = int(sel.loc[sel["one_step_rmse_common_m"].idxmin(), "K"])
    sel["selected"] = sel["K"] == Kb
    out(sel, "dir_K_selection")
    for K in sorted({Kb, 3, 5}):
        d1 = coeffs(K + 1, 1, "d")  # slope weights on frames 0..K (oldest first)
        ok = np.isfinite(X[:, :K + 1]).all(1)
        vx, vy = X[ok, :K + 1] @ d1, Y[ok, :K + 1] @ d1
        dirs[f"LS line, K={K}" + (" (learned)" if K == Kb else "")] = pd.DataFrame(
            piv_x.index[ok].to_frame(index=False)).assign(theta=np.arctan2(vy, vx), dd=np.hypot(vx, vy) * K)
    ref = dirs["travel 3 m"].set_index(KEY)["theta"]
    for nm, d in dirs.items():
        m = d.merge(tgt[KEY + ["theta_rec"]], on=KEY)
        dth = np.angle(np.exp(1j * (m["theta"] - m["theta_rec"])))
        x = dth * m["dd"].clip(lower=0.1)
        eps = float(np.sqrt(np.mean(x ** 2)))
        sd = eps / m["dd"].clip(lower=0.1)
        llk = float(np.mean(-0.5 * np.log(2 * np.pi * sd ** 2) - 0.5 * (dth / sd) ** 2))
        dr = d.set_index(KEY)["theta"].reindex(ref.index)
        rows.append({"method": nm, "n_with_dir": len(d), "n_scored": len(m), "eps_mle_m": eps,
                     "loglik_per_pass": llk, "median_abs_dtheta_vs_rec_deg": float(np.degrees(np.median(np.abs(dth)))),
                     "median_abs_dtheta_vs_3m_deg": float(np.degrees(np.nanmedian(np.abs(np.angle(np.exp(1j * (dr - ref))))))),
                     "median_d_m": float(d["dd"].median())})
    out(pd.DataFrame(rows), "dir")


# ------------------------------------------------------------------------------------------------ incoming
def _inc_match(args):
    from analytics_cup.tracking import tracking_arrays
    mid, q = args
    ta = tracking_arrays(int(mid))
    wmax = 12
    rows = []
    for r in q.itertuples(index=False):
        fs, c = int(r.frame_start), int(r.frame_end)
        e = min(fs, c - 1)
        lo = e - wmax
        if lo < 0 or not (ta.period[lo] == ta.period[e] == ta.period[c]):
            continue
        seg = ta.ball[lo:e + 1, :2]
        if not (np.isfinite(seg).all() and ta.ball_detected[lo:e + 1].all()):
            continue
        rows.append(np.concatenate([seg[:, 0], seg[:, 1]]))
    return np.array(rows).reshape(-1, 2 * (wmax + 1))


def part_incoming():
    ps = pd.read_parquet(C / "step1c_passes.parquet", columns=KEY + ["frame_start", "frame_end"])
    jobs = [(m, g) for m, g in ps.groupby("match_id")]
    with ProcessPoolExecutor(P.STEP1_N_WORKERS.value) as ex:
        A = np.concatenate(list(ex.map(_inc_match, jobs)))
    X, Y = A[:, :13], A[:, 13:]  # frames e-12..e (detected), predict e from the W frames before it
    rows = []
    for k in [1, 2, 3]:
        for W in range(2, 12):
            if W <= k:
                continue
            f = coeffs(W, k, 1)
            e2 = (X[:, 12 - W:12] @ f - X[:, 12]) ** 2 + (Y[:, 12 - W:12] @ f - Y[:, 12]) ** 2
            rows.append({"window": W, "order": k, "n": len(X), "one_step_rmse_m": float(np.sqrt(e2.mean()))})
    t = pd.DataFrame(rows)
    t["selected"] = t.index == t["one_step_rmse_m"].idxmin()
    # incoming speed: v4 displacement (5 frames) vs the selected causal derivative
    b = t[t["selected"]].iloc[0]
    W, k = int(b["window"]), int(b["order"])
    d = coeffs(W, k, "d") * FPS
    v_sel = np.hypot(X[:, 13 - W:] @ d, Y[:, 13 - W:] @ d)
    v5 = np.hypot(X[:, 12] - X[:, 7], Y[:, 12] - Y[:, 7]) * FPS / 5
    t["median_speed_selected_ms"] = float(np.median(v_sel))
    t["median_speed_disp5_ms"] = float(np.median(v5))
    out(t, "incoming")


# ------------------------------------------------------------------------------------------------ window
def part_window():
    import step1c_decision_dataset as s1c
    ps = pd.read_parquet(C / "step1c_passes.parquet")
    base = ps[~ps["set_play_phase"] & ~ps["restart_taker_like"] & ~ps["offside"] & ps["passer_present"]]
    D = base[[f"dpb_{k}" for k in s1c.DOFF]].to_numpy(float)
    fs_off = (base["frame_start"] - base["frame_end_event"]).to_numpy(float)
    one_t = (base["frame_start"] == base["frame_end_event"]).to_numpy()
    _, tie = s1c.contact_rule()
    tie = 0.0 if not np.isfinite(tie) else tie
    wide = (int(s1c.DOFF[0]), int(s1c.DOFF[-1]))
    ref, *_r = s1c.contact_offsets(D, fs_off, one_t, wide, tie, True)
    rows = []
    for w in [(-2, 2), (-3, 2), (-3, 3), (-4, 3), (-5, 3), (-6, 3), (-6, 4), (-7, 4), (-8, 5)]:
        off, _, _, _, edge = s1c.contact_offsets(D, fs_off, one_t, w, tie, True)
        rows.append({"window": str(w), "same_as_widest": float((off == ref).mean()), "edge_share": float(edge.mean()),
                     "same_one_touch": float((off == ref)[one_t].mean()),
                     "same_multi_touch": float((off == ref)[~one_t].mean())})
    qs = {f"widest_offset_q{q}": float(np.quantile(ref[np.isfinite(ref)], q)) for q in [0.005, 0.01, 0.99, 0.995]}
    t = pd.DataFrame(rows).assign(tie_m=tie, **qs)
    # offsets distribution under the widest window, by touch class
    for cls, m in [("one_touch", one_t), ("multi_touch", ~one_t)]:
        vc = pd.Series(ref[m]).value_counts(normalize=True).sort_index()
        print(cls, vc.round(4).to_dict())
    out(t, "window")


# ------------------------------------------------------------------------------------------------ mixture
def part_mixture():
    from sklearn.mixture import GaussianMixture
    fl = pd.read_parquet(C / "step3v5_ball_flight.parquet")
    z = np.log10(fl["max_z"].clip(lower=1e-3).dropna().to_numpy())[:, None]
    rows = []
    for k in range(1, 5):
        g = GaussianMixture(k, n_init=5, random_state=0).fit(z)
        rows.append({"components": k, "n": len(z), "bic": g.bic(z), "loglik_per_obs": g.score(z),
                     "means_m": str(np.round(10 ** np.sort(g.means_[:, 0]), 3).tolist())})
    t = pd.DataFrame(rows)
    t["delta_bic"] = t["bic"] - t["bic"].min()
    out(t, "mixture")


# ------------------------------------------------------------------------------------------------ sigv
def part_sigv():
    s = pd.read_csv(O / "step1c_causal_velocity_selection.csv")
    b = s[s["selected"]].iloc[0]
    W, k = int(b["window"]), int(b["order"])
    rmse_vec = float(b["one_step_rmse_m"]) if "one_step_rmse_m" in b else float(b.filter(like="rmse").iloc[0])
    infl = float(np.sqrt(1 + (coeffs(W, k, 1) ** 2).sum()))
    sig_p = rmse_vec / np.sqrt(2) / infl  # per coordinate
    sig_v = sig_p * float(np.linalg.norm(coeffs(W, k, "d"))) * FPS
    out(pd.DataFrame([{"window": W, "order": k, "one_step_rmse_vector_m": rmse_vec, "pred_inflation": infl,
                       "pos_noise_sd_per_coord_m": sig_p, "vel_noise_sd_per_coord_ms": sig_v,
                       "expected_speed_at_rest_ms": sig_v * np.sqrt(np.pi / 2),
                       "old_switch_ms": P.V4_Q_FRAME_MIN_SPEED.value}]), "sigv")


# ------------------------------------------------------------------------------------------------ reach
def part_reach():
    import statsmodels.api as sm
    rc = pd.read_parquet(C / "step3v5_receptions_credible.parquet")
    o = pd.read_parquet(C / "step2c_options.parquet")
    d = rc[rc["rec_ok"]][KEY + ["x_trk_0", "y_trk_0", "rec_lag_frames"]].merge(
        o[o["is_receiver"]][KEY + ["x", "y", "vx", "vy"]], on=KEY)
    t = d["rec_lag_frames"] / FPS
    e = np.hypot(d["x_trk_0"] - (d["x"] + d["vx"].fillna(0) * t), d["y_trk_0"] - (d["y"] + d["vy"].fillna(0) * t))
    ok = e.notna()
    rows = []
    for q in [0.95, 0.99, 0.999]:
        r = sm.QuantReg(e[ok], sm.add_constant(t[ok])).fit(q=q)
        a, bb = float(r.params["const"]), float(r.params["rec_lag_frames"])
        rows.append({"q": q, "a_m": a, "b_ms": bb, "R_at_1s": a + bb, "R_at_2s": a + 2 * bb,
                     "coverage_in_sample": float((e[ok] <= a + bb * t[ok]).mean()), "n": int(ok.sum())})
    out(pd.DataFrame(rows), "reach")


# ------------------------------------------------------------------------------------------------ avail
def part_avail():
    import step3v5_pass_success as v5  # applies the contact-frame plumbing (V5CachePath)
    v4, v2, v3 = v5.v4, v5.v2, v5.v3
    v5.write_credible()  # the credible-receptions cache is a prerequisite of the ball-physics fit
    p, PA, o, ballp, bf, cls, btab, bd = v3.prepare()
    p = p.loc[:, ~p.columns.duplicated()]
    f = v4.avail_frame(p, o, PA)
    f = f[f.groupby(KEY)["is_receiver"].transform("sum") == 1].reset_index(drop=True)
    f["pass_i"] = f.groupby(KEY, sort=False).ngroup()
    fold_of = v2.make_folds(np.sort(f["match_id"].unique()), P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    f["fold"] = f["match_id"].map(fold_of)
    ch = f["is_receiver"].to_numpy()
    c = f[ch]
    scal = {"press": (float(c["press_log_dist"].mean()), float(c["press_log_dist"].std())),
            "dur": (float(np.log(c["dur_s"].clip(lower=0.1)).mean()), float(np.log(c["dur_s"].clip(lower=0.1)).std()))}
    grp = f["pass_i"].to_numpy()
    rows = []
    for H in [1, 2, 3]:
        for nk in range(3, 11):  # widened: the first grid (3-6) selected its edge (6)
            object.__setattr__(P.V4_AVAIL_HARMONICS, "value", H)
            qk = np.linspace(0.05, 0.95, nk)
            knots = np.quantile(np.log(c["dist"].clip(lower=0.5)), qk)
            X, cols = v4.avail_design(f, knots, scal)
            nll, per_fold = 0.0, []
            for fo in range(P.V2_N_FOLDS.value):
                tr = (f["fold"] != fo).to_numpy()
                te = ~tr
                b, v, okc = v4.clogit_fit(X[tr], grp[tr], ch[tr])
                pr, _ = v4.softmax_grp(X[te] @ b, grp[te])
                per_fold.append(float(-np.mean(np.log(pr[ch[te]]))))
                nll += float(-np.log(pr[ch[te]]).sum())
            rows.append({"harmonics": H, "knots": nk, "knot_q": str(np.round(qk, 3).tolist()), "n_par": len(cols),
                         "oof_logloss": nll / int(ch.sum()), "fold_logloss": str(np.round(per_fold, 4).tolist()),
                         "fold_sd": float(np.std(per_fold))})
            print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    t["delta_vs_best"] = t["oof_logloss"] - t["oof_logloss"].min()
    cur = t[(t["harmonics"] == 2) & (t["knots"] == 4)].iloc[0]
    # paired per-pass noise: sd of the difference best - current, across passes / sqrt(n) is not available here;
    # use the across-fold sd of the fold-mean differences as the noise scale
    t["delta_vs_current"] = t["oof_logloss"] - cur["oof_logloss"]
    out(t, "avail")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="dir,incoming,window,mixture,sigv,reach")
    a = ap.parse_args()
    for pt in a.part.split(","):
        globals()[f"part_{pt}"]()
