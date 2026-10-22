"""Step 4/5 v10: loss valued at the loss point instead of the destination (option O6 of v7.0).

Pre-registration: outputs/step5_gate.md v10.0 (FROZEN 22-10-2026). Constants STEP4_V10_* / STEP5_V10_* in params.py.
No new simulation: the loss-point density and the per-bin loss states are the step 4 v3 caches
(step4_v3_option_values.parquet, step4_v3_pred_loss_iii.parquet).

Stages
  ev       EV_loss per option (cache STEP5_V10_EV_PQ), criterion (1) L1/L2 re-run (v2 and V3 model),
           criterion (2) within-pass Spearman(EV, p), criterion (4) failed-pass value by passer third, L3 (descriptive).
           --matches N restricts to the first N matches (pretest: timing only, CIs meaningless).
  battery  the unchanged v7 battery with D_loss added as a ScoreSpec (common random numbers with D).
           --pretest (STEP5_V7_PRETEST_REPS), --truth-sens (EV_loss as a 4th truth, STEP5_V10_TRUTH_SENS).
  report   criterion (3) from the battery replicates: paired V1b bias D - D_loss, V1a, V4.
Outputs: outputs/step4v10_* (criterion 1), outputs/step5_v10_* (criteria 2-4, battery).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402

CACHE, OUT = ROOT / "outputs" / "cache", ROOT / "outputs"
KEYS = ["match_id", "event_id"]
KP = KEYS + ["player_id"]
T0 = time.perf_counter()


def log(m):
    print(f"[{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


def _ev(df, vl):
    return df["f"] * df["p_step3"] * df["V_success"] + df["f"] * (1 - df["p_step3"]) * df[vl] + (1 - df["f"]) * df["V_feas"]


def boot_ci(match, fn, B=None, seed=None):
    """match bootstrap, percentile CI at STEP5_CI_LEVEL; fn(idx) -> scalar or 1-d array"""
    B = B or P.STEP5_BOOT_B.value
    rng = np.random.default_rng(seed or P.STEP5_V7_SEED.value)
    m = np.asarray(match)
    u = np.unique(m)
    ix = {k: np.flatnonzero(m == k) for k in u}
    est = np.asarray(fn(np.arange(len(m))), float)
    reps = np.array([fn(np.concatenate([ix[k] for k in rng.choice(u, len(u))])) for _ in range(B)], float)
    a = (1 - P.STEP5_CI_LEVEL.value) / 2
    lo, hi = np.nanquantile(reps, [a, 1 - a], axis=0)
    return est, lo, hi, reps


# =============================================================================================== stage ev
def build_options(nmatch=None):
    o5 = pd.read_parquet(CACHE / "step5v5_option_outputs.parquet",
                         columns=KP + ["is_receiver", "is_option", "p", "pi", "EV_ev"])
    fin = pd.read_parquet(CACHE / P.STEP5_V6_FINAL_PQ.value,
                          columns=KP + ["f", "p_step3", "V_success", "V_loss_dest", "V_feas", "EV"])
    ov = pd.read_parquet(CACHE / "step4_v3_option_values.parquet",
                         columns=KP + [P.STEP5_V10_LOSS_MAIN.value, P.STEP5_V10_LOSS_SENS.value, "V_loss_iii"])
    for d_ in (fin, ov):
        d_["event_id"] = d_["event_id"].astype(o5["event_id"].dtype)
    if nmatch:
        keep = o5["match_id"].drop_duplicates().iloc[:nmatch]
        o5 = o5[o5["match_id"].isin(keep)].reset_index(drop=True)
    o = o5.merge(fin, on=KP, how="left", validate="one_to_one").merge(ov, on=KP, how="left", validate="one_to_one")
    assert len(o) == len(o5)
    o["EV_ev_rebuilt"] = _ev(o, "V_loss_dest")
    o["EV_loss"] = _ev(o, P.STEP5_V10_LOSS_MAIN.value)
    o["EV_loss_v3"] = _ev(o, P.STEP5_V10_LOSS_SENS.value)
    return o


def stage_ev(nmatch):
    o = build_options(nmatch)
    sfx = f"_pretest{nmatch}" if nmatch else ""
    M_ = (o["is_option"] | o["is_receiver"]).to_numpy(bool)
    chk = [{"check": "max |EV_ev rebuilt - step5v5 EV_ev| (option set)",
            "value": float(np.nanmax(np.abs(o["EV_ev_rebuilt"] - o["EV_ev"])[M_]))},
           {"check": "max |V_loss_dest - step4 v3 V_loss_iii|", "value": float(np.nanmax(np.abs(o["V_loss_dest"] - o["V_loss_iii"])))},
           {"check": "options in set without V_loss_point", "value": int(o.loc[M_, P.STEP5_V10_LOSS_MAIN.value].isna().sum())}]
    chk[0]["pass"] = chk[0]["value"] < P.STEP5_V5_EV_TOL.value
    log(f"EV checks: {chk}")
    if not nmatch:
        o[KP + ["EV_ev", "EV_ev_rebuilt", "EV_loss", "EV_loss_v3"]].to_parquet(CACHE / P.STEP5_V10_EV_PQ.value)
    K = o.groupby(KEYS, sort=False).size().iloc[0]
    n = len(o) // K
    R = lambda c: o[c].to_numpy(float).reshape(n, K)  # noqa: E731
    M = M_.reshape(n, K)
    pm = o["match_id"].to_numpy().reshape(n, K)[:, 0]
    p = R("p")
    # ---- (2) within-pass Spearman(EV, p)
    def rho_rows(E, kmin):
        out = np.full(n, np.nan)
        for i in range(n):
            m = M[i]
            if m.sum() >= kmin:
                a, b = rankdata(E[i, m]), rankdata(p[i, m])
                if a.std() > 0 and b.std() > 0:
                    out[i] = np.corrcoef(a, b)[0, 1]
        return out
    evs = {"dest (EV_ev)": R("EV_ev_rebuilt"), "loss point (main)": R("EV_loss"), "loss point V3 (sens)": R("EV_loss_v3")}
    mech = []
    for kmin, kl in ((P.STEP5_V10_MIN_K.value, "main"), (P.STEP5_V10_MIN_K_SENS.value, "sens")):
        rh = {k: rho_rows(E, kmin) for k, E in evs.items()}
        base = rh["dest (EV_ev)"]
        for k, r in rh.items():
            ok = np.isfinite(r) & np.isfinite(base)
            est = boot_ci(pm[ok], lambda i: np.median(r[ok][i]))
            row = {"min_k": f"{kmin} ({kl})", "EV": k, "n_pass": int(ok.sum()), "median_rho": float(est[0]),
                   "lo": float(est[1]), "hi": float(est[2]), "share_rho_pos": float((r[ok] > 0).mean())}
            if k != "dest (EV_ev)":
                dd = boot_ci(pm[ok], lambda i: np.median(r[ok][i]) - np.median(base[ok][i]))
                row.update({"d_vs_dest": float(dd[0]), "d_lo": float(dd[1]), "d_hi": float(dd[2]),
                            "approaches_0": bool(dd[1] > 0 and np.median(base[ok]) < 0), "changes_sign": bool(est[1] > 0)})
            mech.append(row)
    mech = pd.DataFrame(mech)
    am = {k: np.where(M, E, -np.inf).argmax(1) for k, E in evs.items()}
    mech_arg = pd.DataFrame([{"EV": k, "share_argmax_changed_vs_dest": float((a != am["dest (EV_ev)"]).mean())} for k, a in am.items()])
    log("mechanism:\n" + mech.to_string(index=False) + "\n" + mech_arg.to_string(index=False))
    # ---- (4) failed-pass value by passer third
    ps = pd.read_parquet(CACHE / "step5v5_pass_outputs.parquet", columns=KEYS + ["succ", "ball_x_ctx", "chosen_player"])
    ps = ps.set_index(KEYS).loc[pd.MultiIndex.from_frame(o[KEYS].iloc[::K])].reset_index()
    hl = pd.read_parquet(CACHE / "step4_v3_real.parquet", columns=["match_id", "half_len"]).groupby("match_id")["half_len"].median()
    tx = ps["match_id"].map(hl).map(lambda h: P.third_x(2 * h)).to_numpy(float)
    bx = ps["ball_x_ctx"].to_numpy(float)
    third = np.where(bx < -tx, "defensive", np.where(bx > tx, "attacking", "middle"))
    third[~np.isfinite(bx) | ~np.isfinite(tx)] = "unknown"
    ci_ = o["is_receiver"].to_numpy(bool).reshape(n, K).argmax(1)
    rr = np.arange(n)
    VD, VL = R("V_loss_dest"), R(P.STEP5_V10_LOSS_MAIN.value)
    optD = np.nanmean(np.where(M, VD, np.nan), 1)
    optL = np.nanmean(np.where(M, VL, np.nan), 1)
    failed = ps["succ"].to_numpy(float) == 0
    d4 = []
    for z in ("all", "defensive", "middle", "attacking"):
        zm = np.ones(n, bool) if z == "all" else third == z
        for pop, sel, a_, b_ in (("option set (pass mean)", zm, optD, optL),
                                 ("executed failed passes", zm & failed, VD[rr, ci_], VL[rr, ci_])):
            s = sel & np.isfinite(a_) & np.isfinite(b_)
            if s.sum() < 2:
                continue
            A, Bv = a_[s], b_[s]
            e = boot_ci(pm[s], lambda i: np.array([A[i].mean(), Bv[i].mean(), (Bv[i] - A[i]).mean()]))
            d4.append({"third": z, "population": pop, "n": int(s.sum()), "V_loss_dest": e[0][0], "dest_lo": e[1][0],
                       "dest_hi": e[2][0], "V_loss_point": e[0][1], "point_lo": e[1][1], "point_hi": e[2][1],
                       "point_minus_dest": e[0][2], "diff_lo": e[1][2], "diff_hi": e[2][2]})
    d4 = pd.DataFrame(d4)
    log("failed-pass value by third:\n" + d4.to_string(index=False))
    # ---- L3 (descriptive): share of best-EV options with low P_exec, threshold = 5 % quantile of P_exec at the choice
    F = R("f")
    thr = float(np.nanquantile(F[rr, ci_], 0.05))
    l3 = pd.DataFrame([{"EV": k, "low_f_threshold": thr, "share_best_low_f": float((F[rr, a] < thr).mean())} for k, a in am.items()])
    for nm, df in (("checks", pd.DataFrame(chk)), ("mechanism", mech), ("mechanism_argmax", mech_arg),
                   ("third", d4), ("l3", l3)):
        df.to_csv(OUT / f"step5_v10_{nm}{sfx}.csv", index=False)
    if not nmatch:
        stage_l12()
    log("stage ev done")


def stage_l12():
    """criterion (1): L1 (reproduction) and L2 with the v2 and the V3 model, as step 4 v3 (pipeline/step4_value.py)."""
    import step4_value as S4
    op = pd.read_parquet(CACHE / "step4_hyp3_options.parquet")
    op["opt_row"] = np.arange(len(op))
    ov = pd.read_parquet(CACHE / "step4_v3_option_values.parquet")
    op = op.drop(columns=[c for c in ov.columns if c in op.columns and c not in S4.KEYS3]).merge(
        ov, on=S4.KEYS3, how="left", validate="one_to_one")
    pr = pd.read_parquet(CACHE / "step4_v3_pred_loss_iii.parquet", columns=["opt_row", "comp", "V2", "V3"])
    db = P.STEP4_V10_DEST_BIN.value
    assert db == P.STEP4_V3_FLIGHT_BINS.value and pr["comp"].max() == db, "destination bin index"
    dz = pr[pr["comp"] == db].set_index("opt_row")
    op["V_loss_destbin_v2"], op["V_loss_dest_v3"] = op["opt_row"].map(-dz["V2"]), op["opt_row"].map(-dz["V3"])
    chk = pd.DataFrame([{"check": "mean |(-V2 at destination bin) - V_loss_iii| (all options)",
                         "value": float(np.nanmean(np.abs(op["V_loss_destbin_v2"] - op["V_loss_iii"])))},
                        {"check": "max |(-V2 at destination bin) - V_loss_iii|",
                         "value": float(np.nanmax(np.abs(op["V_loss_destbin_v2"] - op["V_loss_iii"])))},
                        {"check": "Pearson (-V2 at destination bin, V_loss_iii)",
                         "value": float(op[["V_loss_destbin_v2", "V_loss_iii"]].corr().iloc[0, 1])}])
    log("L2 destination-bin check:\n" + chk.to_string(index=False))
    Fp = S4.failed_passes()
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
    meta = pd.read_parquet(CACHE / "step4_fit3_real.parquet", columns=["match_id", "frame", "player_id", "y"])
    meta = meta.rename(columns={"frame": "n1_frame", "player_id": "n1_player", "y": "y_opp"})
    ch = ch.merge(meta.drop_duplicates(["match_id", "n1_frame", "n1_player"]), on=["match_id", "n1_frame", "n1_player"], how="left")
    ch["EPV_loss"] = -ch["y_opp"]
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
        b = S4.Boot(s["match_id"])
        dd_ = s["d_diff"].to_numpy(float)
        t = S4.ci3(b, lambda i: np.mean(dd_[i]))
        l1.append({"slice": lab, "n": len(s), "mean_diff": t[0], "lo": t[1], "hi": t[2], "pass": t[2] < 0})
        q = s[s["EPV_loss"].notna()].reset_index(drop=True)
        if len(q) < 20:
            continue
        bq = S4.Boot(q["match_id"])
        E_ = q["EPV_loss"].to_numpy(float)
        for nm_new, nm_old, tag in (("V_loss_loc", "V_loss_iii", "v2 (iii), reproduction of v3.4"),
                                    ("V_loss_loc_v3", "V_loss_dest_v3", "V3 model (new)"),
                                    ("V_loss_loc", "V_loss_destbin_v2", "v2, destination bin (construction check)")):
            a_, o_ = q[nm_new].to_numpy(float), q[nm_old].to_numpy(float)
            t = S4.ci3(bq, lambda i: np.nanmean(np.abs(a_[i] - E_[i]) - np.abs(o_[i] - E_[i])))
            s1 = S4.ci3(bq, lambda i: S4.spearman(a_[i], E_[i]))
            s0 = S4.ci3(bq, lambda i: S4.spearman(o_[i], E_[i]))
            l2.append({"slice": lab, "variant": tag, "n": len(q), "mae_point": np.nanmean(np.abs(a_ - E_)),
                       "mae_dest": np.nanmean(np.abs(o_ - E_)), "d_mae": t[0], "lo": t[1], "hi": t[2], "pass": t[2] < 0,
                       "spearman_point": s1[0], "sp_point_lo": s1[1], "sp_point_hi": s1[2],
                       "spearman_dest": s0[0], "sp_dest_lo": s0[1], "sp_dest_hi": s0[2]})
    chk.to_csv(OUT / "step4v10_checks.csv", index=False)
    pd.DataFrame(l1).to_csv(OUT / "step4v10_L1.csv", index=False)
    pd.DataFrame(l2).to_csv(OUT / "step4v10_L2.csv", index=False)
    log("L1:\n" + pd.DataFrame(l1).to_string(index=False) + "\nL2:\n" + pd.DataFrame(l2).to_string(index=False))


# =========================================================================================== stage battery
def stage_battery(pretest, truth_sens, tag):
    import step5_v7_battery as B
    if truth_sens:
        B.TRUTHS = tuple(B.TRUTHS) + (P.STEP5_V10_TRUTH_SENS.value,)
        B.TN = [t for t, _, _ in B.TRUTHS]
    orig_load = B.load

    def load_v10():
        d = orig_load()
        o = pd.read_parquet(CACHE / "step5v5_option_outputs.parquet", columns=KP)
        e = pd.read_parquet(CACHE / P.STEP5_V10_EV_PQ.value)
        assert (o[KP].reset_index(drop=True) == e[KP].reset_index(drop=True)).all().all(), "v10 cache order"
        n, K, M = d["n"], d["K"], d["M"]
        EVd = e["EV_ev_rebuilt"].to_numpy(float).reshape(n, K)
        err = float(np.max(np.abs(np.where(M, EVd, 0.0) - d["EV"]["main"])))
        log(f"v10: max |EV_ev rebuilt - battery main truth| = {err:.2e}")
        assert err < P.STEP5_V5_EV_TOL.value
        d["EV_loss"] = np.where(M, e["EV_loss"].to_numpy(float).reshape(n, K), 0.0)
        return d

    def specs_v10(d, ctx):
        EV, pi, M, rr = d["EV_loss"], d["pi"], d["M"], np.arange(d["n"])
        TD = np.where(M, EV - (pi * EV).sum(1, keepdims=True), np.nan)
        return [B.ScoreSpec("D_loss", lambda d_, c: TD[rr, c], lambda d_: d_["pi"], "pi", "", "info")]

    B.load, B.option_specs = load_v10, specs_v10
    tag = tag + ("_truthsens" if truth_sens else "")
    out_ = OUT / f"{tag}_summary{'_pretest' if pretest else ''}.csv"
    assert not out_.exists(), f"{out_} exists: choose another --tag (no overwrite)"
    B.main(pretest, False, tag, None)


def stage_report(tag, pretest):
    sfx = "_pretest" if pretest else ""
    rep = pd.read_csv(OUT / f"{tag}_replicates{sfx}.csv")
    dd = (rep["D|bias"] - rep["D_loss|bias"]).to_numpy(float)
    a = (1 - P.STEP5_CI_LEVEL.value) / 2
    lo, hi = np.nanquantile(dd, [a, 1 - a])
    r = [{"stat": "paired V1b bias D - D_loss (worst case), median", "value": float(np.nanmedian(dd)), "lo": lo, "hi": hi,
          "pass": bool(lo > 0)},
         {"stat": "P(bias_Dloss < bias_D)", "value": float(np.nanmean(dd > 0))}]
    pd.DataFrame(r).to_csv(OUT / f"step5_v10_paired_bias{sfx}.csv", index=False)
    print(pd.DataFrame(r).to_string(index=False))
    print(f"V1a and V4 (paired D_loss - D): read {tag}_summary{sfx}.csv and {tag}_v4v5{sfx}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("ev", "battery", "report"), required=True)
    ap.add_argument("--matches", type=int, default=0, help="ev pretest: first N matches only")
    ap.add_argument("--pretest", action="store_true")
    ap.add_argument("--truth-sens", action="store_true")
    ap.add_argument("--tag", default="step5_v10")
    a = ap.parse_args()
    if a.stage == "ev":
        stage_ev(a.matches)
    elif a.stage == "battery":
        stage_battery(a.pretest, a.truth_sens, a.tag)
    else:
        stage_report(a.tag, a.pretest)
    log("done")
