"""Step 3 v7: independent kappa_def (ground / lofted, passes / loose balls) and the contest data of the joint likelihood.

Stages
  build   loose-ball contests from events + tracking (all matches, or --matches N) -> outputs/cache/step3v7_contest.npz
  kappa   independent kappa: executed passes (ground, lofted; step3v6_diag stage_kind data, phi = 0) and loose balls
          (ground, lofted); definitions 'nn' (nearest vs nearest, cubic in the distance advantage) and 'reach' (all
          players, log-sum of exp(-d / l), l LEARNED by profile); match bootstrap -> outputs/step3v7_kappa.csv
  physics contest log-likelihood under the SHARED pass physics (v4 simulate4, competing hazards) at the v5 / C6 fits
          and a 1-D kappa profile (other physics at the C6 full fit) -> outputs/step3v7_contest_physics.csv
  test    synthetic checks of the contest likelihood (hazard-share identity P_att = 1 / (1 + kappa))
Coordinates: raw tracking (distances and times only, so no attack frame is needed).
L_contest uses exactly simulate4 (pass model physics: Spearman arrival t_react + d / v_max, logistic sigma, lambda_att,
kappa_def, lofted playability with h_att / h_def): P(team that released the ball wins) = the 'team' output of simulate4
with every player of that team flagged as attacker, mu = 0 (no miscontrol hazard, as the logit channel of the pass model).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR, TRACKING_FPS  # noqa: E402
from analytics_cup.warning_tally import WarningTally, recorded  # noqa: E402

OUT = OUTPUT_DIR
CC = OUTPUT_DIR / "cache"
EXEC_PQ = CC / "step3v7_exec_traj.parquet"
NPZ = CC / "step3v7_contest.npz"
META = CC / "step3v7_contest_meta.parquet"
KEY = ["match_id", "event_id"]
K_MAX = 23  # array width; rows with more players on the pitch are flagged (none expected)


def log(*a):
    msg = " ".join(str(x) for x in a)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [contest] {msg}"
    print(line, flush=True)
    with open(OUT / "step3v7_contest.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")



def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def traj_cut():
    """LEARNED: the max-height threshold that best separates the v2 trajectory classes (traj_obs, a Gaussian-mixture
    cut) on the executed passes; reproduces the v2 cut up to the frame window."""
    pdg = pd.read_parquet(EXEC_PQ, columns=KEY + ["traj_obs"])
    bf = pd.read_parquet(CC / "step3v5_ball_frames.parquet", columns=KEY + ["z"])
    pdg["event_id"] = pdg["event_id"].astype(bf["event_id"].dtype)
    mz = bf.groupby(KEY)["z"].max().rename("mz").reset_index().merge(pdg, on=KEY)
    mz = mz[mz["traj_obs"].isin(["ground", "lofted"]) & mz["mz"].notna()]
    c = np.sort(mz["mz"].unique())
    c = c[(c > 0) & (c < np.quantile(c, 0.99))]
    lo = (mz["traj_obs"] == "lofted").to_numpy()
    z = mz["mz"].to_numpy()
    cand = np.quantile(c, np.linspace(0, 1, 2001))
    err = [np.mean((z > t) != lo) for t in cand]
    cut = float(cand[int(np.argmin(err))])
    log(f"trajectory cut LEARNED {cut:.3f} m (misclassification {min(err):.4f} on {len(mz)} passes)")
    return cut


# ============================================================================================ build
def build(n_matches=None):
    from analytics_cup import loaders as L
    from analytics_cup.tracking import tracking_arrays, causal_velocity
    s = pd.read_csv(OUT / "step1c_causal_velocity_selection.csv")
    b = s[s["selected"]].iloc[0]
    W, Kf = int(b["window"]), int(b["order"])
    cut = traj_cut()
    ids = L.match_ids()[: n_matches or None]
    rows, arr = [], {k: [] for k in ["x", "y", "vx", "vy", "att", "ok"]}
    t0 = time.time()
    n_wide = 0
    for mid in ids:
        ta = tracking_arrays(mid)
        v = causal_velocity(ta.xy, ta.period, W, Kf)
        ev = L.load_events(mid)
        pp = ev[ev["event_type"] == "player_possession"].sort_values(["period", "frame_start", "index"]).reset_index(drop=True)
        nf = len(ta.frame)
        for i in range(len(pp) - 1):
            a, nx = pp.iloc[i], pp.iloc[i + 1]
            if a["end_type"] not in P.V7_LOOSE_BUILD_TYPES.value or a["period"] != nx["period"]:
                continue
            if pd.notna(a["game_interruption_after"]) or pd.notna(nx["game_interruption_before"]):
                continue
            fr, fc = int(a["frame_end"]), int(nx["frame_start"])
            if fc - fr < P.V7_LOOSE_MIN_LAG.value or fc >= nf:
                continue
            X, V = ta.xy[fr], v[fr]
            pres = np.isfinite(X[:, 0])
            if pres.sum() > K_MAX:
                n_wide += 1
                continue
            bx, by = ta.ball[fr, :2]
            tx, ty = ta.ball[fc, :2]
            if not np.isfinite(tx):
                cw = np.flatnonzero(ta.player_ids == nx["player_id"])
                if len(cw) == 0:
                    continue
                tx, ty = ta.xy[fc, cw[0]]
            if not np.isfinite(bx):
                cr = np.flatnonzero(ta.player_ids == a["player_id"])
                if len(cr) == 0:
                    continue
                bx, by = ta.xy[fr, cr[0]]
            if not (np.isfinite(tx) and np.isfinite(bx)):
                continue
            zz = ta.ball[fr:fc + 1, 2]
            mz = np.nanmax(zz) if np.isfinite(zz).any() else np.nan
            att = ta.team_ids == a["team_id"]
            d = np.hypot(X[:, 0] - tx, X[:, 1] - ty)
            # column 0 = the attacker nearest to the contest point (only sets the integration horizon of simulate4)
            ia = np.flatnonzero(pres & att)
            idf = np.flatnonzero(pres & ~att)
            if len(ia) == 0 or len(idf) == 0:
                continue
            order = np.r_[ia[np.argsort(d[ia])], idf[np.argsort(d[idf])]]
            k = len(order)
            pad = K_MAX - k
            for nm, val in [("x", X[order, 0]), ("y", X[order, 1]), ("vx", np.nan_to_num(V[order, 0])),
                            ("vy", np.nan_to_num(V[order, 1])), ("att", att[order]), ("ok", np.ones(k, bool))]:
                arr[nm].append(np.r_[val, np.zeros(pad, val.dtype)])
            rows.append({"match_id": mid, "event_id": a["event_id"], "end_type": a["end_type"], "frame_rel": fr,
                         "frame_con": fc, "T": (fc - fr) / TRACKING_FPS, "bx": bx, "by": by, "tx": tx, "ty": ty,
                         "max_z": mz, "lofted": int(np.isfinite(mz) and mz > cut),
                         "y": int(nx["team_id"] == a["team_id"]), "same_player": int(nx["player_id"] == a["player_id"]),
                         "d_att_nn": float(d[ia].min()), "d_def_nn": float(d[idf].min()), "n_players": k})
        log(f"match {mid}: {len(rows)} contests so far ({time.time() - t0:.0f}s)")
    D = pd.DataFrame(rows)
    D.to_parquet(META, index=False)
    np.savez_compressed(NPZ, cut=cut, W=W, K=Kf,
                        **{k: np.vstack(v).astype(np.float32 if k not in ("att", "ok") else bool) for k, v in arr.items()})
    log(f"contests {len(D)} -> {NPZ}; rows skipped for > {K_MAX} players: {n_wide}; by end type",
        D["end_type"].value_counts().to_dict(), "lofted share", round(D["lofted"].mean(), 3), "y mean",
        round(D["y"].mean(), 3), "T median", round(D["T"].median(), 3))
    return D


def load_contest(path=NPZ, meta=META, select=True):
    """select: keep only the V7_LOOSE_END_TYPES rows (the L_contest sample)."""
    z = np.load(path, allow_pickle=False)
    D = pd.read_parquet(meta)
    A = {k: z[k] for k in ["x", "y", "vx", "vy", "att", "ok"]}
    if select:
        m = D["end_type"].isin(P.V7_LOOSE_END_TYPES.value).to_numpy()
        D, A = D[m].reset_index(drop=True), {k: v[m] for k, v in A.items()}
    return D, A


def pitch_dims(mids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """per-row pitch length and width (m) of each row's match (the continued ball is dead once off the pitch)."""
    from analytics_cup.loaders import load_match
    geo = {m: load_match(int(m)) for m in np.unique(mids)}
    return (np.array([geo[m]["pitch_length"] for m in mids], float),
            np.array([geo[m]["pitch_width"] for m in mids], float))


def contest_R(D, A, mask=None):
    """simulate4 rows of the contests (one row = one contest, destination = the contest point at time T)."""
    m = np.ones(len(D), bool) if mask is None else np.asarray(mask, bool)
    f32 = np.float32
    R = {"g_x": A["x"][m], "g_y": A["y"][m], "g_vx": A["vx"][m], "g_vy": A["vy"][m], "g_att": A["att"][m],
         "g_ok": A["ok"][m].astype(f32), "T": D["T"].to_numpy(f32)[m], "traj": D["lofted"].to_numpy(np.int8)[m],
         "tx": D["tx"].to_numpy(f32)[m], "ty": D["ty"].to_numpy(f32)[m], "bx": D["bx"].to_numpy(f32)[m],
         "by": D["by"].to_numpy(f32)[m]}
    R["pitch_L"], R["pitch_W"] = pitch_dims(D["match_id"].to_numpy()[m])
    R["opt"] = np.arange(int(m.sum()))
    return R, D["y"].to_numpy(float)[m]


def contest_p(par, R, ballp, play):
    import step3v4_pass_success as v4
    _, pt = v4.simulate4(par, R, ballp, play, mu=np.zeros(len(R["opt"])), want_team=True)
    return np.asarray(pt, float)


def contest_nll(par, R, y, ballp, play, per_row=False):
    """-log L_contest (total nats): Bernoulli(y = releasing team wins | shared physics)."""
    import step3v4_pass_success as v4
    p = np.clip(contest_p(par, R, ballp, play), v4.CLIP, 1 - v4.CLIP)
    li = y * np.log(p) + (1 - y) * np.log(1 - p)
    return -li if per_row else float(-li.sum())


# ============================================================================================ kappa
def pass_contests():
    """step3v6_diag stage_kind contest point (ball at the first touch after the pass, next possession) for ground AND
    lofted executed passes; positions at the contact frame (phi = 0) from step1c_players (every pass; same attacking
    frame as the ball frames, checked by the passer-ball distance at k = 0)."""
    pdg = pd.read_parquet(EXEC_PQ, columns=KEY + ["traj_obs", "succ"])
    nx = pd.read_parquet(CC / "step3v5_next_possession.parquet")
    bf = pd.read_parquet(CC / "step3v5_ball_frames.parquet", columns=KEY + ["k", "x", "y"])
    fp = pd.read_parquet(CC / "step1c_players.parquet", columns=KEY + ["x", "y", "is_attacker", "is_passer"])
    fp = fp.rename(columns={"is_attacker": "is_att"})
    for t in (nx, bf, fp):
        t["event_id"] = t["event_id"].astype(pdg["event_id"].dtype)
    sel = pdg[pdg["traj_obs"].isin(["ground", "lofted"])].merge(nx[KEY + ["n1_same_team", "n1_lag"]], on=KEY)
    sel = sel[sel["n1_lag"].notna() & sel["n1_same_team"].notna()]
    bf = bf.merge(sel[KEY + ["n1_lag"]], on=KEY)
    b0 = bf[bf["k"] == 0][KEY + ["x", "y"]].rename(columns={"x": "bx", "y": "by"})
    pp = fp[fp["is_passer"]].merge(b0, on=KEY)
    log("CHECK passer-ball distance at the contact (step1c_players vs ball frames k = 0): median",
        round(float(np.hypot(pp.x - pp.bx, pp.y - pp.by).median()), 3), "n", len(pp))
    b = bf[bf["k"] <= bf["n1_lag"]].dropna(subset=["x"]).sort_values(KEY + ["k"]).groupby(KEY).tail(1)
    b = b.rename(columns={"x": "cx", "y": "cy"})[KEY + ["cx", "cy"]]
    g = fp[~fp["is_passer"]].merge(b, on=KEY)
    g["d"] = np.hypot(g["x"] - g["cx"], g["y"] - g["cy"])
    del fp, bf
    return sel, g


def design_nn(adv):
    return np.column_stack([np.ones(len(adv)), adv, adv ** 2, adv ** 3])


def glm_c0(y, X):
    import statsmodels.api as sm
    return float(sm.GLM(y, X, family=sm.families.Binomial()).fit().params[0])


def reach_feature(da_list, dd_list, ell):
    """log sum_att exp(-d / l) - log sum_def exp(-d / l), stable (log-sum-exp)."""
    def lse(dl):
        m = dl.min(1, keepdims=True)
        return (-m[:, 0] / ell) + np.log(np.nansum(np.exp(-(dl - m) / ell), 1))
    return lse(da_list) - lse(dd_list)


def reach_c0(y, DA, DD):
    from scipy.optimize import minimize_scalar
    import statsmodels.api as sm
    def nll(lg):
        X = np.column_stack([np.ones(len(y)), reach_feature(DA, DD, np.exp(lg))])
        return -sm.GLM(y, X, family=sm.families.Binomial()).fit().llf
    r = minimize_scalar(nll, bounds=P.V7_REACH_LOGL_BOUNDS.value, method="bounded", options={"xatol": 1e-3})
    X = np.column_stack([np.ones(len(y)), reach_feature(DA, DD, np.exp(r.x))])
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    lo, hi = P.V7_REACH_LOGL_BOUNDS.value
    return float(fit.params[0]), float(np.exp(r.x)), float(fit.params[1]), bool(min(r.x - lo, hi - r.x) < 1e-2)


def mat(groups, n_col):
    """list of per-row distance arrays -> NaN-padded matrix (inf for missing so exp(-d/l) = 0)."""
    M = np.full((len(groups), n_col), np.inf)
    for i, gg in enumerate(groups):
        M[i, :len(gg)] = gg
    return M


def stage_kappa():
    t0 = time.time()
    sel, g = pass_contests()
    samples = {}
    for kind in ["ground", "lofted"]:
        s = sel[sel["traj_obs"] == kind][KEY + ["n1_same_team"]].copy()
        gg = g.merge(s[KEY], on=KEY)
        grp = gg.groupby(KEY)
        da = grp.apply(lambda q: q.loc[q["is_att"], "d"].to_numpy(), include_groups=False).rename("da")
        dd = grp.apply(lambda q: q.loc[~q["is_att"], "d"].to_numpy(), include_groups=False).rename("dd")
        m = s.merge(da.reset_index(), on=KEY).merge(dd.reset_index(), on=KEY)
        m = m[(m["da"].map(len) > 0) & (m["dd"].map(len) > 0)]
        samples[f"pass_{kind}"] = (m["match_id"].to_numpy(), m["n1_same_team"].astype(float).to_numpy(),
                                   mat(m["da"], 11), mat(m["dd"], 11))
    D, A = load_contest(select=False)
    d = np.hypot(A["x"] - D["tx"].to_numpy()[:, None], A["y"] - D["ty"].to_numpy()[:, None])
    for nm, mm in [("clear_ground", (D["end_type"] == "clearance") & (D["lofted"] == 0)),
                   ("clear_lofted", (D["end_type"] == "clearance") & (D["lofted"] == 1)),
                   ("clear_all", D["end_type"] == "clearance"),
                   ("possloss_all (outcome-labelled)", D["end_type"] == "possession_loss")]:
        mm = mm.to_numpy()
        att, ok = A["att"][mm], A["ok"][mm]
        dk = d[mm]
        samples[nm] = (D["match_id"].to_numpy()[mm], D["y"].to_numpy(float)[mm],
                       np.where(att & ok, dk, np.inf), np.where(~att & ok, dk, np.inf))
    for nm, (mid, y, DA, DD) in samples.items():
        log(f"sample {nm}: n {len(y)}, matches {len(np.unique(mid))}, share won by the releasing team {y.mean():.3f}")

    def est(nm, idx=None, reach=True):
        mid, y, DA, DD = samples[nm]
        if idx is not None:
            y, DA, DD = y[idx], DA[idx], DD[idx]
        adv = DD.min(1) - DA.min(1)
        out = {"nn": -glm_c0(y, design_nn(adv))}
        if reach:
            c0, ell, bcoef, atb = reach_c0(y, DA, DD)
            out.update({"reach": -c0, "reach_l": ell, "reach_b": bcoef, "reach_l_at_bound": atb})
        return out

    def pooled(names, idx_map=None):
        ys, Xs = [], []
        for j, nm in enumerate(names):
            mid, y, DA, DD = samples[nm]
            ii = idx_map[nm] if idx_map else slice(None)
            adv = (DD.min(1) - DA.min(1))[ii]
            Z = np.zeros((len(adv), 3 * len(names)))
            Z[:, 3 * j:3 * j + 3] = design_nn(adv)[:, 1:]
            Xs.append(np.column_stack([np.ones(len(adv)), Z]))
            ys.append(y[ii])
        return -glm_c0(np.concatenate(ys), np.vstack(Xs))

    full_warnings = WarningTally()
    pairs = [("pass", ["pass_ground", "pass_lofted"]), ("clear", ["clear_ground", "clear_lofted"])]
    with recorded(full_warnings):
        full = {nm: est(nm) for nm in samples}
        full_pool = {fam: pooled(nms) for fam, nms in pairs}
        full_pool["clear+pass_lofted"] = pooled(["clear_ground", "clear_lofted", "pass_lofted"])
    log("full-data log kappa", full, "pooled", full_pool, f"{time.time() - t0:.0f}s")
    log(f"warnings of the full-data fits (recorded, not hidden): {full_warnings.summary()}")
    rng = np.random.default_rng(P.V6_BOOT_SEED.value)
    allm = np.unique(np.concatenate([samples[nm][0] for nm in samples]))
    gi = {nm: {m_: np.flatnonzero(samples[nm][0] == m_) for m_ in allm} for nm in samples}
    B, Br = P.V6_BOOT_B.value, P.V7_KAPPA_BOOT_B_REACH.value
    bs = []
    boot_warnings = WarningTally()
    for bb in range(B):
        draw = rng.choice(allm, len(allm))
        idx = {nm: np.concatenate([gi[nm][m_] for m_ in draw]) for nm in samples}
        rec = {}
        with recorded(boot_warnings):
            try:
                for nm in samples:
                    e = est(nm, idx[nm], reach=bb < Br)
                    rec.update({f"{nm}|{k}": v for k, v in e.items() if k in ("nn", "reach")})
                for fam, nms in pairs:
                    rec[f"pooled_{fam}|nn"] = pooled(nms, idx)
                rec["pooled_clear+pass_lofted|nn"] = pooled(["clear_ground", "clear_lofted", "pass_lofted"], idx)
            except Exception as ex:  # separation in a replicate: dropped, counted
                rec = {"failed": str(ex)[:60]}
        # quasi-separated replicate of the cubic (|log kappa| > 30): dropped and counted per column
        rec = {k: (np.nan if (k.endswith("|nn") and abs(v) > 30) else v) for k, v in rec.items()}
        bs.append(rec)
        if bb % 100 == 0:
            log(f"bootstrap {bb}/{B} ({time.time() - t0:.0f}s)")
    log(f"warnings of the bootstrap refits (recorded, not hidden): {boot_warnings.summary(B)}")
    BS = pd.DataFrame(bs)
    a = (1 - P.V6_CI_LEVEL.value) / 2
    rows = []

    def ci(col):
        v = BS[col].dropna().to_numpy() if col in BS else np.array([])
        return (np.exp(np.quantile(v, [a, 1 - a])) if len(v) else (np.nan, np.nan)), len(v)

    for nm in samples:
        for dfn in ["nn", "reach"]:
            (lo, hi), nb = ci(f"{nm}|{dfn}")
            r = {"sample": nm, "definition": dfn, "n": len(samples[nm][1]), "kappa": float(np.exp(full[nm][dfn])),
                 "lo": lo, "hi": hi, "boot_B": nb}
            if dfn == "reach":
                r.update({"reach_l_m": full[nm]["reach_l"], "reach_b": full[nm]["reach_b"],
                          "l_at_bound": full[nm]["reach_l_at_bound"]})
            rows.append(r)
    for fam, nms in pairs:
        for dfn in ["nn", "reach"]:
            c1, c2 = f"{nms[0]}|{dfn}", f"{nms[1]}|{dfn}"
            if c1 in BS and c2 in BS:
                dv = (BS[c1] - BS[c2]).dropna().to_numpy()
                lo, hi = np.quantile(dv, [a, 1 - a]) if len(dv) else (np.nan, np.nan)
                rows.append({"sample": f"{fam}: ground / lofted ratio", "definition": dfn,
                             "kappa": float(np.exp(full[nms[0]][dfn] - full[nms[1]][dfn])), "lo": np.exp(lo),
                             "hi": np.exp(hi), "boot_B": len(dv), "agree": bool(lo <= 0 <= hi)})
        (lo, hi), nb = ci(f"pooled_{fam}|nn")
        rows.append({"sample": f"pooled_{fam}", "definition": "nn", "kappa": float(np.exp(full_pool[fam])), "lo": lo,
                     "hi": hi, "boot_B": nb})
    (lo, hi), nb = ci("pooled_clear+pass_lofted|nn")
    rows.append({"sample": "pooled_clear+pass_lofted", "definition": "nn",
                 "kappa": float(np.exp(full_pool["clear+pass_lofted"])), "lo": lo, "hi": hi, "boot_B": nb})
    for fam_a, fam_b in [("clear_all", "pass_ground"), ("clear_all", "pass_lofted"), ("pass_ground", "pass_lofted")]:
        for dfn in ["nn", "reach"]:
            dv = (BS[f"{fam_a}|{dfn}"] - BS[f"{fam_b}|{dfn}"]).dropna().to_numpy()
            lo, hi = np.quantile(dv, [a, 1 - a]) if len(dv) else (np.nan, np.nan)
            rows.append({"sample": f"{fam_a} / {fam_b} ratio", "definition": dfn,
                         "kappa": float(np.exp(full[fam_a][dfn] - full[fam_b][dfn])), "lo": np.exp(lo),
                         "hi": np.exp(hi), "boot_B": len(dv), "agree": bool(lo <= 0 <= hi)})
    T = pd.DataFrame(rows)
    T["failed_replicates"] = int(BS["failed"].notna().sum()) if "failed" in BS else 0
    T["separated_dropped"] = [int(BS[f"{r_['sample']}|{r_['definition']}"].isna().sum())
                              if f"{r_['sample']}|{r_['definition']}" in BS else np.nan for _, r_ in T.iterrows()]
    T.to_csv(OUT / "step3v7_kappa.csv", index=False)
    log("\n" + T.round(4).to_string(), f"\nkappa done {time.time() - t0:.0f}s")


# ============================================================================================ physics
def stage_physics():
    """Contest log-lik under the shared physics (simulate4). ballp / play from the v6 setup (same as the pass model)."""
    import pickle
    import step3v6_pass_success as v6
    v4 = v6.v4
    t0 = time.time()
    p, o, ex, ctx, learned, btab = v6.setup6(None)
    del p, o, btab
    with open(CC / "step3v6_diag_slim.pkl", "rb") as fh:
        fits = pickle.load(fh)
    rC = fits[("C", "full", "all")]
    play = {"mode": rC["spec"]["play"], **ctx["play"]}
    D, A = load_contest()
    R, y = contest_R(D, A)
    v5p = pd.read_csv(OUT / "step3v5_params.csv")
    r5 = v5p[(v5p["model"] == "C") & (v5p["label"] == "full")].iloc[0]
    par5 = {**dict(rC["par"]), **{k: float(r5[k]) for k in v4.PHYS_ALL if k in r5 and np.isfinite(r5[k])}}
    rows = []
    for nm, par in [("v5 C full", par5), ("C6 full", dict(rC["par"])), ("C6x full", dict(fits[("C6x", "full", "all")]["par"]))]:
        t1 = time.time()
        pt = contest_p(par, R, ctx["ballp"], play)
        rows.append({"point": nm, **{k: par.get(k) for k in v4.PHYS_ALL}, "nll_total": contest_nll(par, R, y, ctx["ballp"], play),
                     "mean_p": float(pt.mean()), "mean_y": float(y.mean()), "secs": time.time() - t1})
        log(rows[-1])
    from scipy.optimize import minimize_scalar
    base = dict(rC["par"])
    grid = np.exp(np.linspace(np.log(0.2), np.log(10), 12))
    for k_ in grid:
        par = dict(base, kappa_def=float(k_))
        rows.append({"point": "kappa profile (C6 physics)", **{k: par.get(k) for k in v4.PHYS_ALL},
                     "nll_total": contest_nll(par, R, y, ctx["ballp"], play)})
    r = minimize_scalar(lambda lk: contest_nll(dict(base, kappa_def=float(np.exp(lk))), R, y, ctx["ballp"], play),
                        bounds=(np.log(grid[0]), np.log(grid[-1])), method="bounded", options={"xatol": 1e-3})
    k_hat = float(np.exp(r.x))
    f0 = float(r.fun)
    # LR 95% CI of the contest-only kappa (other physics at the C6 fit)
    from scipy.stats import chi2
    thr = chi2.ppf(P.V6_CI_LEVEL.value, 1) / 2
    lg = np.linspace(np.log(grid[0]), np.log(grid[-1]), 61)
    prof = np.array([contest_nll(dict(base, kappa_def=float(np.exp(v))), R, y, ctx["ballp"], play) for v in lg])
    inside = lg[prof - f0 <= thr]
    rows.append({"point": "contest-only kappa_hat (C6 physics)", "kappa_def": k_hat, "nll_total": f0,
                 "lo": float(np.exp(inside.min())), "hi": float(np.exp(inside.max()))})
    # t_react profile of the contest-only likelihood at kappa_hat
    for t_ in P.V7_T_PROFILE.value:
        par = dict(base, kappa_def=k_hat, t_react=float(t_))
        rows.append({"point": "t_react profile at contest kappa_hat", **{k: par.get(k) for k in v4.PHYS_ALL},
                     "nll_total": contest_nll(par, R, y, ctx["ballp"], play)})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "step3v7_contest_physics.csv", index=False)
    log("\n" + T.round(4).to_string(), f"\nphysics done {time.time() - t0:.0f}s")


# ============================================================================================ test
def stage_test():
    """Synthetic: one attacker and one defender at the same distance from a ball that is already there (T -> 0),
    standing still, ground -> P_att = 1 / (1 + kappa) for any t_react / v_max / sigma (hazard-share identity)."""
    import step3v4_pass_success as v4
    ballp = {"k_decel": 0.0, "apex_c": 1.0, "bounce_h": 1.0, "bounce_z": 0.0, "roll": {"form": "E", "theta": [1.0]}}
    play = {"mode": "single", "all": (np.array([0.0, 10.0]), np.array([1.0, 1.0]))}
    n = 5
    rng = np.random.default_rng(0)
    dist = rng.uniform(1, 15, n)
    R = {"g_x": np.column_stack([dist, -dist]).astype(np.float32), "g_y": np.zeros((n, 2), np.float32),
         "g_vx": np.zeros((n, 2), np.float32), "g_vy": np.zeros((n, 2), np.float32),
         "g_att": np.array([[True, False]] * n), "g_ok": np.ones((n, 2), np.float32),
         "T": np.full(n, 1e-3, np.float32), "traj": np.zeros(n, np.int8), "tx": np.zeros(n, np.float32),
         "ty": np.zeros(n, np.float32), "bx": np.zeros(n, np.float32), "by": np.zeros(n, np.float32),
         "pitch_L": np.full(n, 105.0), "pitch_W": np.full(n, 68.0), "opt": np.arange(n)}
    worst = 0.0
    for kap in [0.3, 0.77, 1.0, 3.1]:
        par = dict(t_react=0.3, v_max=5.0, sigma=0.3, lambda_att=4.0, kappa_def=kap)
        pt = contest_p(par, R, ballp, play)
        worst = max(worst, float(np.max(np.abs(pt - 1 / (1 + kap)))))
    log(f"TEST hazard-share identity: max |P_att - 1/(1+kappa)| = {worst:.2e} (simulate4 dt {v4.DT})")
    # asymmetric: attacker nearer -> P_att > 1/(1+kappa); and P_att + P_def = 1 (team output with all-attacker flags)
    R2 = dict(R, g_x=np.column_stack([dist * 0.5, -dist]).astype(np.float32))
    par = dict(t_react=0.3, v_max=5.0, sigma=0.3, lambda_att=4.0, kappa_def=1.0)
    pa = contest_p(par, R2, ballp, play)
    R3 = dict(R2, g_att=np.ones((n, 2), bool))
    tot = contest_p(par, R3, ballp, play)
    log(f"TEST nearer attacker P_att min {pa.min():.3f} (> 0.5 expected); total mass max |1 - P| {np.max(np.abs(1 - tot)):.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "kappa", "physics", "test"])
    ap.add_argument("--matches", type=int, default=0)
    a = ap.parse_args()
    {"build": lambda: build(a.matches or None), "kappa": stage_kappa, "physics": stage_physics, "test": stage_test}[a.stage]()
