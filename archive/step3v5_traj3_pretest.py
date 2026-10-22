"""Pre-test: 3 trajectory classes (ground / mid / high) vs 2 (ground / lofted), contact frame, frozen v4 C.

Stages (one process each, float32 where large):
  --stage sim   contact-frame data, mid-class ball physics (T(d), apex, playability), per fold: in-fold q of the mid
                class and the per-node log-odds of the executed passes at the frozen v4 C fold fit
                -> outputs/cache/v5traj3_mid_rows.parquet, v5traj3_bd.parquet, v5traj3_sim.pkl
  --stage ana   classes, physics with match-cluster bootstrap CIs, OOF trajectory prior, post-hoc success test
                -> outputs/step3v5_traj3_*.csv and the results section of outputs/step3v5_traj3_pretest.md
Criteria: pre-registered at the top of outputs/step3v5_traj3_pretest.md.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import gc
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402

C = ROOT / "outputs" / "cache"
O = ROOT / "outputs"
MD = O / "step3v5_traj3_pretest.md"
K = ["match_id", "event_id"]
FPS = P.TRACKING_FPS.value                 # GEOMETRY
N_COMP = 4                                 # LEARNED by BIC (outputs/step3v5_unhardcode_mixture.csv)
B_BOOT = 200                               # REGLA: match-cluster bootstrap replicates (criterion 1)
B_BOOT_K = 100                             # REGLA: replicates of the descriptive k_decel CI
FRAME_S = 1.0 / FPS                        # GEOMETRY: merge rule of c0 / c1 (one tracking frame)
MERGE_D = (10.0, 20.0, 30.0)               # REGLA: distances where the c0 / c1 flight lines are compared
AUC_MIN, LL3_MIN = 0.70, 0.01              # REGLA: criterion 2
LL_GAIN, SLICE_TOL = 0.001, 0.002          # REGLA: criterion 3 (user)
ROWS_TAG = "tiel"                          # per-node rows of the default contact rule (c)
SEED = 0


def lg(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def ll(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p, y, bins=P.V2_ECE_BINS.value):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def slope(p, y):
    return float(LogisticRegression(C=1e6).fit(lg(p)[:, None], y).coef_[0, 0])


def mets(p, y):
    return dict(n=len(y), ll=ll(y, p), auc=roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan, ece=ece(p, y),
                slope=slope(p, y))


def mdt(df, index=False):
    """Markdown table without the optional tabulate dependency."""
    d = df.reset_index() if index else df.copy()
    d.columns = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in d.columns]
    f = lambda v: f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    return chr(10).join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
                     + ["| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)])


# ============================================================================================ classes
def mixture(maxz):
    lz = np.log10(np.clip(maxz, 0.01, None))[:, None]
    gm = GaussianMixture(N_COMP, random_state=0).fit(lz)
    order = np.argsort(gm.means_[:, 0])
    return gm, order


def comp_post(gm, order, maxz):
    return gm.predict_proba(np.log10(np.clip(maxz, 0.01, None))[:, None])[:, order]


def merged_label(gm, order, maxz):
    """0 ground (c0 + c1), 1 mid (c2), 2 high (c3): argmax of the merged posterior."""
    pc = comp_post(gm, order, maxz)
    pm = np.column_stack([pc[:, 0] + pc[:, 1], pc[:, 2], pc[:, 3]])
    return pm.argmax(1), pm


def boundaries(gm, order):
    g = np.linspace(-2, 1.5, 35001)
    lab, _ = merged_label(gm, order, 10 ** g)
    ch = np.flatnonzero(np.diff(lab))
    return [(float(10 ** g[i + 1]), int(lab[i]), int(lab[i + 1])) for i in ch]


# ============================================================================================ stage sim
def stage_sim():
    import step3v4_pass_success as v4
    import step3v5_frame as fr
    from analytics_cup.frames import LeakCachePath
    v2, v3 = v4.v2, v4.v3
    assert not os.environ.get("AC_CONTACT_TAG"), "run on the default contact rule"
    fr.apply(v2, v3, v4, LeakCachePath, "step3v5_traj3")
    t0 = time.time()
    p, PA, o, ballp_c, bf, cls, btab, bd = v3.prepare()
    ex = o[o["is_receiver"]].reset_index(drop=True)
    del o, p
    gc.collect()
    print(f"prepare {time.time() - t0:.0f}s, executed {len(ex)}; contact 2-class cut {cls['cut_m']:.3f} m", flush=True)
    bfr = pd.read_parquet(v2.CACHE / "step3v2_ball_frames.parquet")
    dirs = v4.initial_direction(ex, bfr)
    del bfr
    rc = pd.read_parquet(v2.CACHE / "step2_receptions.parquet")[K + ["x_rec_event", "y_rec_event"]]
    nxt = v4.next_possession(v2.base_passes())
    bd = bd[K + ["bx", "by", "x_rec_event", "y_rec_event", "d_rec", "t_lag", "rec_lag_frames", "clean", "max_z", "pass_outcome", "z_at_next_pp",
                 "traj_obs"]].merge(nxt[K + ["n1_header"]], on=K, how="left")
    bd.to_parquet(C / "v5traj3_bd.parquet")
    old = pickle.load(open(C / "step3v5_leak_old.pkl", "rb"))["ctx"]
    gm, order = mixture(pd.read_parquet(v2.CACHE / "step3v2_ball_flight.parquet")["max_z"].dropna().to_numpy())
    # mid-class ball physics (full data, like the v4 ball physics; z is only the label)
    lab_bd = np.where(bd["max_z"].notna(), merged_label(gm, order, bd["max_z"].fillna(1).to_numpy())[0], -1)
    g = bd[(lab_bd == 1) & bd["t_lag"].notna() & bd["d_rec"].notna() & bd["clean"]]
    qr = sm.QuantReg(g["t_lag"], sm.add_constant(g["d_rec"])).fit(q=0.5)
    fl_mid = (float(qr.params["const"]), float(1 / qr.params["d_rec"]))
    gs = g[g["pass_outcome"] == "successful"]
    c_mid = float(np.median(gs["max_z"] / gs["t_lag"] ** 2))
    lab_ex = np.where(ex["max_z"].notna(), merged_label(gm, order, ex["max_z"].fillna(1).to_numpy())[0], -1)
    ex_mid = ex.assign(traj_obs=np.where(lab_ex == 1, "lofted", "x"))
    pl = v4.play_tables(ex_mid, bf, nxt)
    play_mid = {"feet": pl["feet"], "head": pl["head"], "all": pl["all"]}
    ballp_mid = {"flight": {"ground": old["ballp"]["flight"]["ground"], "lofted": fl_mid},
                 "k_decel": old["ballp"]["k_decel"], "apex_c": c_mid}
    print(f"mid: flight t0 {fl_mid[0]:.3f} s v {fl_mid[1]:.2f} m/s, apex c {c_mid:.4f}, play n_feet {pl['n_feet']} "
          f"n_head {pl['n_head']}", flush=True)
    with open(C / "step3v4_fits.pkl", "rb") as fh:
        fits = pickle.load(fh)
    fits = {f: {k: fits[("C", "cv5", f)][k] for k in ["par", "theta", "spec", "q", "dn"]} for f in range(P.V2_N_FOLDS.value)}
    gc.collect()
    rows, qinfo = [], []
    for f in range(P.V2_N_FOLDS.value):
        r = fits[f]
        ext = pd.read_parquet(C / f"v5prec_{ROWS_TAG}_T3_ex_f{f}.parquet")
        m = ext[K + ["pidx"]].merge(ex[K + ["pidx"]], on=K, suffixes=("", "_n"))
        assert len(m) == len(ext) and (m["pidx"] == m["pidx_n"]).all(), "stored executed passes do not match the cache"
        te = ext["match_id"].unique()
        tr_ = ex_mid[~ex_mid["match_id"].isin(te)]
        c_, f_ = v4.q_frames(tr_, rc, dirs, "lofted")
        th, info = v4.q_fit(v4.q_inputs(c_), (c_["x_rec_event"].to_numpy(), c_["y_rec_event"].to_numpy()),
                            v4.q_inputs(f_), f_["theta_dir"].to_numpy(), f_["d_dir"].to_numpy(), fl_mid, r["dn"], True)
        qinfo.append({"fold": f, "n_completed": len(c_), "n_failed": len(f_), **{f"q_{k}": v for k, v in th.items()}})
        qm = {"ground": r["q"]["ground"], "lofted": {"theta": th}}
        dest = v4.DestQFixed(qm, r["dn"], ballp_mid, ["lofted"], r["spec"].get("out"))
        spec = {**r["spec"], "trajs": ["lofted"]}
        ft = v4.Fitter4(ext, dest(ext), PA, ballp_mid, play_mid, spec, old["scal"], np.zeros(len(ext)), tag=f"mid f{f}")
        xt = ft.X @ r["theta"]
        ch = ft.chunks(r["par"])
        z_own = np.log(ch / (1 - ch)) + xt
        ft.play = {"mode": spec["play"], **old["play"]}
        ch = ft.chunks(r["par"])
        z_lp = np.log(ch / (1 - ch)) + xt
        R = ft.R
        rows.append(pd.DataFrame({"fold": f, "opt_gid": ext["opt_gid"].to_numpy()[R["opt"]], "w": R["w"], "T": R["T"],
                                  "z_own": z_own.astype(np.float32), "z_lp": z_lp.astype(np.float32)}))
        print(f"fold {f}: {len(ext)} passes, {len(R['opt'])} mid rows, q n {len(c_)}/{len(f_)}, {time.time() - t0:.0f}s",
              flush=True)
        del ft, ch, R, z_own, z_lp
        gc.collect()
    pd.concat(rows, ignore_index=True).to_parquet(C / "v5traj3_mid_rows.parquet")
    pickle.dump({"fl_mid": fl_mid, "c_mid": c_mid, "play_n": (pl["n_feet"], pl["n_head"]), "z_play_mid": pl["z_play"],
                 "qinfo": qinfo, "cut2": cls["cut_m"], "old_ballp": old["ballp"]}, open(C / "v5traj3_sim.pkl", "wb"))
    print(f"sim done {time.time() - t0:.0f}s")


# ============================================================================================ stage ana
def boot_idx(mid_arr, rng):
    um = np.unique(mid_arr)
    pos = {m: np.flatnonzero(mid_arr == m) for m in um}
    s = rng.choice(um, len(um), replace=True)
    return np.concatenate([pos[m] for m in s])


def flight_stats(g, gs):
    qr = sm.QuantReg(g["t_lag"].to_numpy(), sm.add_constant(g["d_rec"].to_numpy())).fit(q=0.5)
    t0, inv_v = float(qr.params[0]), float(qr.params[1])
    return dict(t0=t0, inv_v=inv_v, v=1 / inv_v, T10=t0 + 10 * inv_v, T20=t0 + 20 * inv_v, T30=t0 + 30 * inv_v,
                speed=float(np.median(g["d_rec"] / g["t_lag"])),
                apex_c=float(np.median(gs["max_z"] / gs["t_lag"] ** 2)), max_z_med=float(gs["max_z"].median()))


def kfit(s, t, T):
    def sse(k):
        fr_ = t / T if k < 1e-6 else (1 - np.exp(-k * t)) / (1 - np.exp(-k * T))
        return float(np.mean((s - fr_) ** 2))
    return float(minimize_scalar(sse, bounds=(0.0, 20.0), method="bounded").x)


def stage_ana():
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    sim = pickle.load(open(C / "v5traj3_sim.pkl", "rb"))
    bd = pd.read_parquet(C / "v5traj3_bd.parquet")
    mz_all = pd.read_parquet(C / "step3v5_ball_flight.parquet")["max_z"].dropna().to_numpy()
    out = []
    # ---- 1. mixture and classes
    gm, order = mixture(mz_all)
    mtab = pd.DataFrame({"comp": range(N_COMP), "mean_m": 10 ** gm.means_[order, 0],
                         "sd_log10": np.sqrt(gm.covariances_.ravel()[order]), "weight": gm.weights_[order]})
    bnd = boundaries(gm, order)
    mtab.to_csv(O / "step3v5_traj3_mixture.csv", index=False)
    out += ["## 1. Classes from the mixture", "", "4-component mixture on log10(max z), all 15,575 passes:", "",
            mdt(mtab.round(4)), "",
            "Merged-posterior argmax change points (z, from class -> to class; 0 ground, 1 mid, 2 high): "
            + ", ".join(f"{z:.3f} m ({a}->{b})" for z, a, b in bnd), ""]
    ok = bd["max_z"].notna().to_numpy()
    pc = np.full((len(bd), N_COMP), np.nan)
    pc[ok] = comp_post(gm, order, bd.loc[ok, "max_z"].to_numpy())
    bd["comp"] = np.where(ok, np.nan_to_num(pc).argmax(1), -1)
    bd["cls3"] = np.where(ok, merged_label(gm, order, bd["max_z"].fillna(1).to_numpy())[0], -1)
    bd["clean_ok"] = bd["clean"].fillna(False).astype(bool) & bd["t_lag"].notna() & bd["d_rec"].notna() & (bd["t_lag"] > 0)
    # ---- c0 vs c1 merge test + per-class physics with bootstrap CIs
    groups = {"c0": bd["comp"] == 0, "c1": bd["comp"] == 1, "c2": bd["comp"] == 2, "c3": bd["comp"] == 3,
              "ground": bd["cls3"] == 0, "mid": bd["cls3"] == 1, "high": bd["cls3"] == 2,
              "lofted_2c": bd["traj_obs"] == "lofted", "ground_2c": bd["traj_obs"] == "ground"}
    fr = pd.read_parquet(C / "step3v5_ball_frames.parquet", columns=K + ["k", "x", "y", "z"])
    phys, prof = [], []
    for nm, msk in groups.items():
        g = bd[msk & bd["clean_ok"]].reset_index(drop=True)
        gs_m = (g["pass_outcome"] == "successful").to_numpy()
        est = flight_stats(g, g[gs_m])
        bs = []
        marr = g["match_id"].to_numpy()
        for b in range(B_BOOT):
            ii = boot_idx(marr, rng)
            gb = g.iloc[ii]
            bs.append(flight_stats(gb, gb[gs_m[ii]]))
        bs = pd.DataFrame(bs)
        row = {"class": nm, "n_clean": len(g), "n_clean_succ": int(gs_m.sum())}
        for k_, v_ in est.items():
            row[k_], row[k_ + "_lo"], row[k_ + "_hi"] = v_, bs[k_].quantile(0.025), bs[k_].quantile(0.975)
        # deceleration shape and height profile (clean completed passes, d > 1 m)
        if nm in ("c0", "c1", "ground", "mid", "high"):
            h = g[gs_m & (g["d_rec"] > 1).to_numpy()]
            f = fr.merge(h[K + ["bx", "by", "x_rec_event", "y_rec_event", "d_rec", "rec_lag_frames"]], on=K)
            f = f[(f["k"] > 0) & (f["k"] <= f["rec_lag_frames"]) & f["x"].notna()]
            # progress along the line ball start -> event reception point (same as v2.fit_ball)
            ux, uy = (f["x_rec_event"] - f["bx"]) / f["d_rec"], (f["y_rec_event"] - f["by"]) / f["d_rec"]
            s = (((f["x"] - f["bx"]) * ux + (f["y"] - f["by"]) * uy) / f["d_rec"]).to_numpy()
            t, T = (f["k"] / FPS).to_numpy(), (f["rec_lag_frames"] / FPS).to_numpy()
            row["k_decel"] = kfit(s, t, T)
            fm = f["match_id"].to_numpy()
            kb = []
            for b in range(B_BOOT_K):
                ii = boot_idx(fm, rng)
                kb.append(kfit(s[ii], t[ii], T[ii]))
            row["k_decel_lo"], row["k_decel_hi"] = np.quantile(kb, 0.025), np.quantile(kb, 0.975)
            u = np.minimum((f["k"] / f["rec_lag_frames"] * 10).astype(int), 9)
            zz = f.assign(u=u).groupby("u")["z"].median()
            prof.append({"class": nm, **{f"z_med_u{(i + 0.5) / 10:.2f}": zz.get(i, np.nan) for i in range(10)}})
        phys.append(row)
        print(f"physics {nm}: n {len(g)} {time.time() - t_start:.0f}s", flush=True)
    phys = pd.DataFrame(phys)
    prof = pd.DataFrame(prof)
    phys.to_csv(O / "step3v5_traj3_physics.csv", index=False)
    prof.to_csv(O / "step3v5_traj3_height_profile.csv", index=False)
    pp = phys.set_index("class")
    dT = {d: abs(pp.loc["c0", f"T{int(d)}"] - pp.loc["c1", f"T{int(d)}"]) for d in MERGE_D}
    merge = all(v < FRAME_S for v in dT.values())
    out += [f"**c0 vs c1 merge test:** |ΔT| at 10 / 20 / 30 m = "
            + " / ".join(f"{v:.3f}" for v in dT.values()) + f" s (rule < {FRAME_S:.1f} s) -> merge = **{merge}**", ""]
    cols = ["class", "n_clean", "t0", "t0_lo", "t0_hi", "v", "v_lo", "v_hi", "speed", "speed_lo", "speed_hi", "apex_c",
            "apex_c_lo", "apex_c_hi", "max_z_med", "k_decel", "k_decel_lo", "k_decel_hi"]
    out += ["## 2. Flight physics per class (median regression, clean receptions; 95 % match-cluster bootstrap CI, "
            f"B = {B_BOOT})", "", mdt(phys[cols].round(3)), "",
            "Median tracked z by tenth of the flight (t/T), clean completed passes:", "",
            mdt(prof.round(2)), ""]

    def sep(a, b, k_):
        return (pp.loc[a, k_ + "_hi"] < pp.loc[b, k_ + "_lo"]) or (pp.loc[b, k_ + "_hi"] < pp.loc[a, k_ + "_lo"])
    c1r = {}
    for other in ["ground", "high"]:
        c1r[other] = dict(Td=sep("mid", other, "t0") or sep("mid", other, "inv_v"), speed=sep("mid", other, "speed"),
                          apex=sep("mid", other, "apex_c"))
    crit1 = all(all(v.values()) for v in c1r.values())
    out += [f"**Criterion 1:** non-overlap vs ground {c1r['ground']}, vs high {c1r['high']} -> **{crit1}**", ""]

    # ---- 3. executed passes, moves
    E = pd.concat([pd.read_parquet(C / f"v5prec_{ROWS_TAG}_T3_ex_f{f}.parquet") for f in range(P.V2_N_FOLDS.value)],
                  ignore_index=True)
    dg = pd.read_parquet(C / f"step3v5_leak_{ROWS_TAG}_pass_diag.parquet", columns=K + ["lofted_type", "tband"])
    E = E.merge(dg, on=K, how="left")
    okE = E["max_z"].notna().to_numpy()
    E["cls3"] = np.where(okE, merged_label(gm, order, E["max_z"].fillna(1).to_numpy())[0], -1)
    E["cls2"] = np.where(E["traj_obs"] == "lofted", 1, np.where(E["traj_obs"] == "ground", 0, -1))
    ct = pd.crosstab(E["cls2"], E["cls3"])
    ct.to_csv(O / "step3v5_traj3_moves.csv")
    E["band"] = pd.cut(E["dist"], [0, 10, 20, 30, 200], right=False).astype(str)
    mv = []
    for nm, msk in {"mid from ground": (E.cls2 == 0) & (E.cls3 == 1), "mid from lofted": (E.cls2 == 1) & (E.cls3 == 1),
                    "ground (stays)": (E.cls2 == 0) & (E.cls3 == 0), "high (stays)": (E.cls2 == 1) & (E.cls3 == 2)}.items():
        s = E[msk]
        r_ = {"group": nm, "n": len(s), "succ": s["succ"].mean(), "dist_med": s["dist"].median(),
              "one_touch": s["one_touch"].mean(), "header": s["is_header"].mean()}
        for b_ in sorted(E["band"].unique()):
            r_[f"band {b_}"] = (s["band"] == b_).mean()
        for t_, v_ in s["lofted_type"].value_counts(normalize=True).head(4).items():
            r_[f"type {t_}"] = v_
        mv.append(r_)
    mv = pd.DataFrame(mv)
    mv.to_csv(O / "step3v5_traj3_movers.csv", index=False)
    out += ["## 3. Passes that change class (executed passes with a tracked z; rows 2-class label, columns 3-class)", "",
            mdt(ct, index=True), "", mdt(mv.round(3)), ""]

    # ---- 4. trajectory prior, OOF
    feats = P.V3_TRAJ_PRIOR_FEATURES.value
    X = E[feats].astype(float).to_numpy()
    folds = E["fold_fit"].to_numpy()
    pi2, pi3, p3map = np.zeros(len(E)), np.zeros((len(E), 3)), np.zeros((len(E), 3))
    for f in np.unique(folds):
        tr_ = folds != f
        mu_, sd_ = X[tr_].mean(0), X[tr_].std(0) + 1e-12
        Z = (X - mu_) / sd_
        k2 = tr_ & (E["cls2"] >= 0).to_numpy()
        k3 = tr_ & okE
        m2 = LogisticRegression(C=P.V2_PLATT_C.value, max_iter=3000).fit(Z[k2], E["cls2"].to_numpy()[k2])
        m3 = LogisticRegression(C=P.V2_PLATT_C.value, max_iter=3000).fit(Z[k3], E["cls3"].to_numpy()[k3])
        te = ~tr_
        pi2[te] = m2.predict_proba(Z[te])[:, 1]
        pi3[te] = m3.predict_proba(Z[te])
        sh = pd.crosstab(E.loc[k2 & okE, "cls2"], E.loc[k2 & okE, "cls3"], normalize="index").reindex(columns=[0, 1, 2], fill_value=0).to_numpy()
        p3map[te] = np.column_stack([1 - pi2[te], pi2[te]]) @ sh
    y3 = E["cls3"].to_numpy()
    k = okE

    def ll3(pm):
        return float(-np.mean(np.log(np.clip(pm[k][np.arange(k.sum()), y3[k]], 1e-12, None))))

    def auc_pair(a, b):
        m_ = k & np.isin(y3, [a, b])
        s_ = pi3[m_, b] / (pi3[m_, a] + pi3[m_, b])
        return roc_auc_score(y3[m_] == b, s_)
    base = np.bincount(y3[k], minlength=3) / k.sum()
    k2all = (E["cls2"] >= 0).to_numpy()
    prior = pd.DataFrame([
        {"what": "3-class log-loss, 3-class prior", "value": ll3(pi3)},
        {"what": "3-class log-loss, 2-class prior mapped (in-fold shares)", "value": ll3(p3map)},
        {"what": "3-class log-loss, intercept only", "value": ll3(np.tile(base, (len(E), 1)))},
        {"what": "AUC mid vs ground (3-class prior)", "value": auc_pair(0, 1)},
        {"what": "AUC mid vs high (3-class prior)", "value": auc_pair(2, 1)},
        {"what": "AUC mid vs rest (3-class prior)", "value": roc_auc_score(y3[k] == 1, pi3[k, 1])},
        {"what": "AUC lofted vs ground (2-class prior)", "value": roc_auc_score(E["cls2"].to_numpy()[k2all], pi2[k2all])},
        {"what": "AUC high vs rest (3-class prior)", "value": roc_auc_score(y3[k] == 2, pi3[k, 2])},
    ])
    prior.to_csv(O / "step3v5_traj3_prior.csv", index=False)
    d_ll3 = ll3(p3map) - ll3(pi3)
    crit2 = (auc_pair(0, 1) >= AUC_MIN) and (auc_pair(2, 1) >= AUC_MIN) and (d_ll3 >= LL3_MIN)
    out += ["## 4. Trajectory prior, OOF (5 grouped folds, in-fold fit)", "", mdt(prior.round(4)), "",
            f"**Criterion 2:** AUC thresholds {AUC_MIN}, log-loss gain {d_ll3:.4f} (≥ {LL3_MIN}) -> **{crit2}**", ""]

    # ---- 5. post-hoc success test
    Rw = pd.read_parquet(C / f"v5prec_{ROWS_TAG}_T3_rows.parquet")
    Mw = pd.read_parquet(C / "v5traj3_mid_rows.parquet")
    pos = pd.Series(np.arange(len(E)), index=E["opt_gid"].to_numpy())
    n = len(E)
    o_r = pos.reindex(Rw["opt_gid"].to_numpy()).to_numpy()
    o_m = pos.reindex(Mw["opt_gid"].to_numpy()).to_numpy()
    tr_r = Rw["traj"].to_numpy()
    zr = lg(Rw["P"].to_numpy()).astype(np.float64)
    wr = Rw["w"].to_numpy()
    zm = {"own": Mw["z_own"].to_numpy().astype(np.float64), "lp": Mw["z_lp"].to_numpy().astype(np.float64)}
    wm = Mw["w"].to_numpy()
    gsel, lsel = tr_r == 0, tr_r == 1
    Pg = np.bincount(o_r[gsel], wr[gsel] * sig(zr[gsel]), minlength=n)
    pi_frozen = np.zeros(n)
    pi_frozen[o_r] = Rw["pi"].to_numpy()

    def Pl(d):
        return np.bincount(o_r[lsel], wr[lsel] * sig(zr[lsel] + d), minlength=n)

    def Pm(d, v):
        return np.bincount(o_m, wm * sig(zm[v] + d), minlength=n)
    y = E["succ"].to_numpy().astype(float)

    def p_raw(var, d):
        d = np.r_[d, 0.0, 0.0]  # variants without offsets: d = 0
        if var == "2c_frozen_prior":
            return (1 - pi_frozen) * Pg + pi_frozen * Pl(0.0)
        if var.startswith("2c"):
            return (1 - pi2) * Pg + pi2 * Pl(d[0])
        v = "own" if "own" in var else "lp"
        return pi3[:, 0] * Pg + pi3[:, 1] * Pm(d[0], v) + pi3[:, 2] * Pl(d[1])
    variants = {"2c_frozen_prior": 0, "2c_nodelta": 0, "2c": 1, "3c_own_nodelta": 0, "3c_own": 2, "3c_loftplay": 2}
    preds, dpar = {}, []
    for var, nd in variants.items():
        pc_ = np.zeros(n)
        for f in np.unique(folds):
            tr_ = folds != f

            def nll(v):
                pr = p_raw(var, v[:nd])
                return ll(y[tr_], sig(v[nd] + v[nd + 1] * lg(pr[tr_])))
            best = None
            for s0 in ([0.0] if nd == 0 else [-0.5, 0.0, 0.5]):
                r_ = minimize(nll, [s0] * nd + [0.0, 1.0], method="Nelder-Mead",
                              options=dict(xatol=1e-4, fatol=1e-7, maxiter=2000))
                best = r_ if best is None or r_.fun < best.fun else best
            v = best.x
            pc_[~tr_] = sig(v[nd] + v[nd + 1] * lg(p_raw(var, v[:nd])[~tr_]))
            dpar.append({"variant": var, "fold": int(f), **{f"delta{i}": v[i] for i in range(nd)}, "a": v[nd], "b": v[nd + 1]})
        preds[var] = pc_
        print(f"success {var} done {time.time() - t_start:.0f}s", flush=True)
    pd.DataFrame(dpar).to_csv(O / "step3v5_traj3_success_params.csv", index=False)
    slices = {"all": np.ones(n, bool), "0-10 m": E["dist"].to_numpy() < 10,
              "20-30 m": (E["dist"].to_numpy() >= 20) & (E["dist"].to_numpy() < 30),
              "lofted (2c label)": (E["cls2"] == 1).to_numpy(), "headers": (E["is_header"] == 1).to_numpy(),
              "mid (3c label)": (E["cls3"] == 1).to_numpy()}
    met = []
    for var, pc_ in preds.items():
        for sn, sm_ in slices.items():
            met.append({"variant": var, "slice": sn, **mets(pc_[sm_], y[sm_])})
    met = pd.DataFrame(met)
    base_ll = met[met.variant == "2c"].set_index("slice")["ll"]
    met["d_ll_vs_2c"] = met.apply(lambda r: base_ll[r["slice"]] - r["ll"], axis=1)  # > 0 = better than 2c
    met.to_csv(O / "step3v5_traj3_success.csv", index=False)
    m3 = met[met.variant == "3c_own"].set_index("slice")
    crit3 = (m3.loc["all", "d_ll_vs_2c"] >= LL_GAIN) and all(
        m3.loc[s, "d_ll_vs_2c"] >= -SLICE_TOL for s in ["0-10 m", "20-30 m", "lofted (2c label)", "headers"])
    dp = pd.DataFrame(dpar).groupby("variant").agg(["mean", "std"]).round(3)
    out += ["## 5. Post-hoc success test (frozen v4 C fold fits, contact frame, OOF)", "",
            f"Mid ball physics used: T = {sim['fl_mid'][0]:.3f} + d / {sim['fl_mid'][1]:.2f}, apex c = {sim['c_mid']:.4f}, "
            f"playability from {sim['play_n'][0]} feet / {sim['play_n'][1]} head first contacts of mid passes "
            f"(median header contact z {sim['z_play_mid']:.2f} m); in-fold q per fold: "
            + "; ".join(f"f{q['fold']} n {q['n_completed']}/{q['n_failed']}" for q in sim["qinfo"]), "",
            mdt(met.round(4)), "", "In-fold offsets and Platt (mean, sd over folds):", "",
            mdt(dp, index=True), "",
            f"**Criterion 3 (3c_own vs 2c):** all Δll {m3.loc['all', 'd_ll_vs_2c']:+.4f} (≥ {LL_GAIN}); slices "
            + ", ".join(f"{s} {m3.loc[s, 'd_ll_vs_2c']:+.4f}" for s in ["0-10 m", "20-30 m", "lofted (2c label)", "headers"])
            + f" (≥ −{SLICE_TOL}) -> **{crit3}**", "",
            f"**Summary:** C1 {crit1}, C2 {crit2}, C3 {crit3} -> mid class **{'GO' if crit1 and crit2 and crit3 else 'NO-GO'}**",
            "", f"(analysis {time.time() - t_start:.0f}s)", ""]
    txt = MD.read_text(encoding="utf-8").split("## 1. Classes")[0]
    MD.write_text(txt + "\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    st = sys.argv[sys.argv.index("--stage") + 1]
    {"sim": stage_sim, "ana": stage_ana}[st]()
