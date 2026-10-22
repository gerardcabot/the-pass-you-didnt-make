"""Step 5 v9: EV, D and the v7 battery with the turn-delay P (pre-registration: outputs/step5_gate.md v9.0, FROZEN).

  --stage ev        step5v9_final_option_values.parquet (v5 final file with p_step3 := p_turn, EV / EV_v* / EV_alt
                    rebuilt) + step5v9_{pass,option}_outputs via step5_gate.stage_v2build (same code as v5); criterion (4)
  --stage battery   [--world main|sens] [--pretest]: v7 battery with D and D_turn sharing replicates (CRN)
                    main = v7.3 truths unchanged + score Dturn; sens = truths and risk axis from p_turn + score Dv5
  --stage summary   criterion (3): paired V1b bias, V1a, paired V4 (period, odd/even) -> outputs/step5_v9_crit3*.csv
Inputs: outputs/cache/step3v9_option_p.parquet (pipeline/step3v9_turn.py --stage summary).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402

CACHE, OUT = ROOT / "outputs" / "cache", ROOT / "outputs"
# the sens world monkeypatches pandas.read_parquet (B.pd IS the pandas module, so the patch is global);
# d_table must read the extra score file unpatched, or Dv5 is silently redirected to the v9 file (bug fixed 22-10).
_READ_PARQUET = pd.read_parquet
KEYS, OK3 = ["match_id", "event_id"], ["match_id", "event_id", "player_id"]
V9F, V9_PASS, V9_OPT = "step5v9_final_option_values.parquet", CACHE / "step5v9_pass_outputs.parquet", CACHE / "step5v9_option_outputs.parquet"
PCOL = P.STEP5_V9_P_COL.value
T0 = time.perf_counter()


def log(m):
    print(f"[{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


def s_eid(d):
    d["event_id"] = d["event_id"].astype(str)
    return d


# ============================================================================ ev
def stage_ev(_a):
    import step5_gate as G
    f5 = pd.read_parquet(CACHE / P.STEP5_V5_FINAL_PQ.value)
    f6 = pd.read_parquet(CACHE / P.STEP5_V6_FINAL_PQ.value, columns=OK3 + ["V_alt_s", "V_alt_loss", "V_alt_feas", "EV_alt"])
    dt = f5["event_id"].dtype
    pt = s_eid(pd.read_parquet(CACHE / "step3v9_option_p.parquet", columns=OK3 + [PCOL, "p_c7"]))
    f = s_eid(f5.copy()).merge(s_eid(f6), on=OK3, how="left", validate="one_to_one").merge(pt, on=OK3, how="left",
                                                                                         validate="one_to_one")
    chk = [{"check": "options without p_turn", "value": int(f[PCOL].isna().sum()), "n": len(f)},
           {"check": "max |p_c7 (v9 pipeline, delta 0) - p_step3 (v5 file)|", "value": float(np.nanmax(np.abs(f["p_c7"] - f["p_step3"])))}]
    vmap = {"EV": "V_success", "EV_v2": "V_success_iii", "EV_v4": "V_success_v4", "EV_v4j": "V_success_v4j"}
    ev = lambda p_, vs, vl, vf: f["f"] * p_ * f[vs] + f["f"] * (1 - p_) * f[vl] + (1 - f["f"]) * f[vf]  # noqa: E731
    for e_, vs_ in vmap.items():
        chk.append({"check": f"rebuild {e_} from p_step3 (v5 formula), max abs error",
                    "value": float(np.nanmax(np.abs(ev(f["p_step3"], vs_, "V_loss_dest", "V_feas") - f[e_]))),
                    "tol": P.STEP5_V5_EV_TOL.value})
    chk.append({"check": "rebuild EV_alt from p_step3, max abs error", "value": float(np.nanmax(np.abs(
        ev(f["p_step3"], "V_alt_s", "V_alt_loss", "V_alt_feas") - f["EV_alt"]))), "tol": P.STEP5_V5_EV_TOL.value})
    C = pd.DataFrame(chk)
    log("checks:\n" + C.to_string())
    assert (C.loc[C["tol"].notna(), "value"] < C.loc[C["tol"].notna(), "tol"]).all(), "EV rebuild failed"
    pnew = f[PCOL].fillna(f["p_step3"])  # options without p_turn (counted above) keep p
    g = f.copy()
    g["p_step3_v5"], g["p_step3"] = g["p_step3"], pnew
    for e_, vs_ in vmap.items():
        g[e_] = ev(g["p_step3"], vs_, "V_loss_dest", "V_feas")
    g["EV_alt"] = ev(g["p_step3"], "V_alt_s", "V_alt_loss", "V_alt_feas")
    g["event_id"] = g["event_id"].astype(dt)
    g.to_parquet(CACHE / V9F)
    C.to_csv(OUT / "step5_v9_ev_checks.csv", index=False)
    G.stage_v2build(V9_PASS, V9_OPT, ev_final=G.V4_VARS, final_pq=V9F, p_from_final=True)
    crit4()


def crit4():
    """within-pass Spearman(EV, p): before (v5) vs after (v9); match bootstrap (v9.0 (4))."""
    from scipy.stats import rankdata
    a = pd.read_parquet(CACHE / "step5v5_option_outputs.parquet", columns=OK3 + ["is_option", "is_receiver", "p", "EV_ev"])
    b = pd.read_parquet(V9_OPT, columns=OK3 + ["p", "EV_ev"]).rename(columns={"p": "p9", "EV_ev": "EV9"})
    o = s_eid(a).merge(s_eid(b), on=OK3, validate="one_to_one")
    o = o[o["is_option"].astype(bool) | o["is_receiver"].astype(bool)]
    th = s_eid(pd.read_parquet(CACHE / "orient_option_behind.parquet", columns=OK3 + ["theta_hat"]))
    o = o.merge(th, on=OK3, how="left")
    rows = []
    for (m, e), g in o.groupby(KEYS, sort=False):
        if len(g) < P.STEP5_V9_MIN_K.value:
            continue
        r_ = []
        for ev_, p_ in (("EV_ev", "p"), ("EV9", "p9")):
            x, y = rankdata(g[ev_]), rankdata(g[p_])
            r_.append(np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan)
        rows.append((m, r_[0], r_[1], g["EV_ev"].to_numpy().argmax() != g["EV9"].to_numpy().argmax()))
    R = pd.DataFrame(rows, columns=["match_id", "rho_before", "rho_after", "argmax_changes"])
    rng = np.random.default_rng(P.STEP5_V7_SEED.value)
    um = R["match_id"].unique()
    ix = {m: np.flatnonzero(R["match_id"].to_numpy() == m) for m in um}
    rb, ra = R["rho_before"].to_numpy(), R["rho_after"].to_numpy()
    st = lambda i: (np.nanmedian(rb[i]), np.nanmedian(ra[i]), np.nanmedian(ra[i]) - np.nanmedian(rb[i]))  # noqa: E731
    bs = np.array([st(np.concatenate([ix[m] for m in rng.choice(um, len(um))])) for _ in range(P.STEP5_BOOT_B.value)])
    lo, hi = (1 - P.STEP5_CI_LEVEL.value) / 2, (1 + P.STEP5_CI_LEVEL.value) / 2
    pt_ = st(np.arange(len(R)))
    beh = o["theta_hat"].abs() > np.pi / 2
    out = pd.DataFrame([{"stat": n_, "value": pt_[i], "lo": np.quantile(bs[:, i], lo), "hi": np.quantile(bs[:, i], hi)}
                        for i, n_ in enumerate(("median rho before", "median rho after", "delta rho"))] +
                       [{"stat": "share of passes whose argmax-EV option changes", "value": float(R["argmax_changes"].mean())},
                        {"stat": "options |theta_hat| > 90 deg: mean p_turn - p", "value": float((o["p9"] - o["p"])[beh].mean()),
                         "n": int(beh.sum())},
                        {"stat": "options |theta_hat| <= 90 deg: mean p_turn - p", "value": float((o["p9"] - o["p"])[~beh].mean()),
                         "n": int((~beh).sum())},
                        {"stat": "passes with >= MIN_K options", "value": len(R)}])
    out["approaches_0"] = (out["stat"] == "delta rho") & (out["lo"] > 0) & (pt_[0] < 0)
    out["changes_sign"] = (out["stat"] == "median rho after") & (out["lo"] > 0)
    out.to_csv(OUT / "step5_v9_crit4.csv", index=False)
    log("criterion 4:\n" + out.to_string())


# ============================================================================ battery
def d_table(path_opt, ev_col, d):
    """(n, K) D table on the battery's pass / option order from an option file."""
    o = _READ_PARQUET(path_opt, columns=OK3 + ["pi", "is_option", "is_receiver", ev_col])
    n, K = d["n"], d["K"]
    EV = o[ev_col].to_numpy(float).reshape(n, K)
    M = d["M"]
    D = EV - (d["pi"] * np.where(M, EV, 0.0)).sum(1, keepdims=True)
    return np.where(M, D, np.nan), o[OK3].iloc[::K].reset_index(drop=True)


def stage_battery(a):
    import step5_v7_battery as B
    world = a.world
    if world == "sens":  # truths, P and risk axis from the v9 files; D (baseline) = D_turn
        remap = {"step5v5_option_outputs": "step5v9_option_outputs", "step5v5_pass_outputs": "step5v9_pass_outputs",
                 "step5v6_final_option_values": "step5v9_final_option_values"}
        orig = pd.read_parquet

        def rp(path, *aa, **kk):
            s = str(path)
            for k_, v_ in remap.items():
                s = s.replace(k_, v_)
            return orig(s, *aa, **kk)
        B.pd.read_parquet = rp
        other, nm = CACHE / "step5v5_option_outputs.parquet", "Dv5"
    else:
        other, nm = V9_OPT, "Dturn"
    if a.identity:  # plumbing self-test: the extra score = the baseline itself -> paired d must be exactly 0
        other = CACHE / ("step5v9_option_outputs.parquet" if world == "sens" else "step5v5_option_outputs.parquet")
        nm = nm + "_identity"

    def extra(d, ctx):
        TD, keys = d_table(other, "EV_ev", d)
        ref = d["ps"][KEYS].astype(str).reset_index(drop=True)
        assert (keys[KEYS].astype(str).to_numpy() == ref.to_numpy()).all(), "pass order differs between option files"
        rr = np.arange(d["n"])
        log(f"extra score {nm} from {other.name}")
        if not a.identity:  # guard: the extra score must differ from the baseline D somewhere (sens bug of v12.0)
            TB, _ = d_table(CACHE / ("step5v9_option_outputs.parquet" if world == "sens" else "step5v5_option_outputs.parquet"), "EV_ev", d)
            m_ = np.isfinite(TD) & np.isfinite(TB)
            assert np.abs(TD[m_] - TB[m_]).max() > 0, f"extra score {nm} is identical to the baseline D"
            log(f"extra vs baseline: max|diff| = {np.abs(TD[m_] - TB[m_]).max():.4g}, share differing = {np.mean(TD[m_] != TB[m_]):.3f}")
        return [B.ScoreSpec(nm, lambda d_, c: TD[rr, c], lambda d_: d_["pi"], "pi", "", "info")]
    B.option_specs = extra
    tag = f"step5_v9_{world}"
    B.main(a.pretest, False, tag, None)


# ============================================================================ summary (criterion 3)
def sb_rel(x1, x2):
    from scipy.stats import spearmanr
    m = np.isfinite(x1) & np.isfinite(x2)
    r = spearmanr(x1[m], x2[m])[0]
    return 2 * r / (1 + r)


def stage_summary(a):
    lo, hi = (1 - P.STEP5_CI_LEVEL.value) / 2, (1 + P.STEP5_CI_LEVEL.value) / 2
    res = []
    for world, base, ext in (() if a.identity else (("main", "D", "Dturn"), ("sens", "Dv5", "D"))):
        f = OUT / f"step5_v9_{world}_replicates{'_pretest' if a.pretest else ''}.csv"
        if not f.exists():
            log(f"missing {f.name}")
            continue
        rep = pd.read_csv(f)
        dd = (rep[f"{base}|bias"] - rep[f"{ext}|bias"]).to_numpy()  # > 0: the turn score is less biased
        r = {"world": world, "pair": f"{base}-{ext} (turn score: {'Dturn' if world == 'main' else 'D'})",
             "median": np.median(dd), "lo": np.quantile(dd, lo), "hi": np.quantile(dd, hi),
             "P(turn bias < other)": float(np.mean(dd > 0)), "crit3a_pass": bool(np.quantile(dd, lo) > 0)}
        for t in [c.split("|")[1] for c in rep.columns if c.startswith(f"{base}|") and c.endswith("|dskill_lo")]:
            for sc in (base, ext):
                for g_ in ("lo", "med", "hi"):
                    x = rep[f"{sc}|{t}|dskill_{g_}"]
                    r[f"V1a {sc} {t} dskill_{g_} lo"] = np.quantile(x, 0.025)
                kd = rep[f"{sc}|{t}|kendall"]
                r[f"V1a {sc} {t} kendall lo"] = np.quantile(kd, 0.025)
        res.append(r)
    S = pd.DataFrame(res)
    if len(S):
        S.to_csv(OUT / f"step5_v9_crit3{'_pretest' if a.pretest else ''}.csv", index=False)
        log("criterion 3 (a, b raw):\n" + S.T.to_string())
    # (c) paired V4: the battery's own BCa paired difference on shared bootstrap rows (step5_v7_battery, v7.3 A4)
    v4 = []
    for world, base, ext in (("main", "D", "Dturn"), ("sens", "Dv5", "D")):
        f_ = OUT / f"step5_v9_{world}_v4v5{'_pretest' if a.pretest else ''}.csv"
        if not f_.exists():
            continue
        V = pd.read_csv(f_)
        for sp in ("period", "oddeven"):
            for nm_, sg in ((f"{base}-{ext}", -1.0), (f"{ext}-{base}", 1.0)):
                r_ = V[(V["score"] == nm_) & (V["test"] == f"V4 rel {sp} paired difference")]
                if len(r_):
                    lo_, hi_ = sorted((sg * r_["lo"].iloc[0], sg * r_["hi"].iloc[0]))
                    v4.append({"world": world, "split": sp, "turn_minus_other": sg * r_["value"].iloc[0], "lo": lo_,
                               "hi": hi_, "crit3c_ok": bool(hi_ >= 0)})
    V4 = pd.DataFrame(v4)
    V4.to_csv(OUT / f"step5_v9_crit3c_v4{'_pretest' if a.pretest else ''}.csv", index=False)
    log("criterion 3c (paired V4, turn score minus the other):\n" + V4.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ev", "battery", "summary"], required=True)
    ap.add_argument("--world", choices=["main", "sens"], default="main")
    ap.add_argument("--pretest", action="store_true")
    ap.add_argument("--identity", action="store_true", help="battery self-test: extra score = baseline (d must be 0)")
    a = ap.parse_args()
    {"ev": stage_ev, "battery": stage_battery, "summary": stage_summary}[a.stage](a)
