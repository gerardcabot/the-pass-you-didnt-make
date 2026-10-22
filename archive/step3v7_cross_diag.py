"""Step 3 v7 diagnosis: crosses into the box and long switches vs SkillCorner (diagnosis only, no model fit).

Reads only the v7 snapshot (outputs/cache/snap_v7) and the step1c/step2c/step3v5 caches. Criteria are pre-registered
at the top of outputs/step3v7_cross_diag.md. Writes outputs/step3v7_cross_diag_*.csv and prints a summary that is
appended to the md by hand.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
C = ROOT / "outputs" / "cache"
OUT = ROOT / "outputs"
KEY = ["match_id", "event_id"]
SLICES = {"cross into the box": "cross", "long switch": "switch"}
B_BOOT = 2000          # NUMERIC: bootstrap replicates (pre-registered)
B_RHO = 1000           # NUMERIC: bootstrap replicates for correlations
ALPHA = 0.05           # REGLA: family alpha (Holm)
POWER = 0.80           # REGLA: power for the MDE
C_GRID = np.logspace(-3, 2, 11)   # REGLA: L2 grid; the value is LEARNED by inner grouped CV
MAX_Z = 3              # REGLA: at most 3 flagged covariates in candidate (L)
EPS = 1e-6             # NUMERIC: probability clip
rng = np.random.default_rng(20261018)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def nll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------------------------------------------------------------- data
dcols = ["match_id", "event_id", "player_id", "fold", "succ", "lofted_type", "cat", "dist", "sc", "C_p_cal",
         "C_p_raw", "C_p_ground_raw", "C_p_lofted_raw", "C_pi_lofted", "C_q_rms", "C_q_entropy", "C_tau_receiver",
         "C_tau_best_def", "C_time_margin", "C_land_x", "C_land_y", "C_land_T", "C_p_first_touch_att_lofted",
         "C_p_second_ball", "C_n_att_reach", "C_n_def_reach", "C_exp_x_lofted", "C_exp_y_lofted", "player_targeted_id"]
d = pd.read_parquet(C / "snap_v7" / "step3v7_pass_diag.parquet", columns=dcols)
d = d[d["sc"].notna()].reset_index(drop=True)
N_ALL = len(d)
d["slice"] = d["lofted_type"].map(SLICES)
npos = pd.read_parquet(C / "step3v5_next_possession.parquet",
                       columns=KEY + ["n1_same_team", "n1_is_target", "n1_header", "n1_start"])
d = d.merge(npos, on=KEY, how="left")
rec = pd.read_parquet(C / "step2c_receptions.parquet", columns=KEY + ["x", "y", "disp_tracking", "rec_ok"])
d = d.merge(rec.rename(columns={"x": "rec_x", "y": "rec_y"}), on=KEY, how="left")
S = d[d["slice"].notna()].copy()
if "--lofted-q" in sys.argv:   # all lofted passes: destination spread vs realised error and vs outcome, by length
    Lf = d[d["lofted_type"].notna()].copy()
    Lf["land_err"] = np.hypot(Lf["C_land_x"] - Lf["rec_x"], Lf["C_land_y"] - Lf["rec_y"])
    Lf["ratio"] = Lf["land_err"] / Lf["C_q_rms"]
    Lf["len_q"] = pd.qcut(Lf["dist"], 4)
    rows = []
    for k, g in Lf.groupby("len_q", observed=True):
        gr = g[(g["succ"] == 1) & (g["rec_ok"] == True)]  # noqa: E712
        rows.append({"length_quartile": str(k), "n": len(g), "rate": g["succ"].mean(), "mean_p_v7": g["C_p_cal"].mean(),
                     "q_rms_med": g["C_q_rms"].median(), "n_rec": len(gr), "land_err_med": gr["land_err"].median(),
                     "ratio_med": gr["ratio"].median(),
                     "rho_qrms_y": spearmanr(g["C_q_rms"], g["succ"]).statistic,
                     "rho_qrms_v7": spearmanr(g["C_q_rms"], g["C_p_cal"]).statistic})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "step3v7_cross_diag_lofted_q_by_length.csv", index=False)
    print(out.round(3).to_string())
    print("all lofted: rho(q_rms,y)", round(spearmanr(Lf["C_q_rms"], Lf["succ"]).statistic, 3),
          "rho(q_rms,v7)", round(spearmanr(Lf["C_q_rms"], Lf["C_p_cal"]).statistic, 3), "n", len(Lf))
    sys.exit(0)
ev = set(map(tuple, S[KEY].to_numpy()))

pl = pd.read_parquet(C / "step1c_players.parquet", columns=KEY + ["player_id", "is_attacker", "is_receiver", "x", "y"])
pl = pl[[t in ev for t in zip(pl["match_id"], pl["event_id"])]]
pas = pd.read_parquet(C / "step1c_passes.parquet", columns=KEY + ["passer_x", "passer_y"])
S = S.merge(pas, on=KEY, how="left")

feat = []
for (m, e), g in pl.groupby(KEY):
    de = g[g["is_attacker"] == 0]
    r = g[g["is_receiver"] == 1]
    gk = de.loc[de["x"].idxmax()] if len(de) else None
    row = {"match_id": m, "event_id": e}
    if len(r):
        rx, ry = float(r["x"].iloc[0]), float(r["y"].iloc[0])
        row.update(recv_x=rx, recv_y=ry, recv_abs_y=abs(ry),
                   recv_iso=float(np.min(np.hypot(de["x"] - rx, de["y"] - ry))) if len(de) else np.nan)
    if gk is not None:
        row.update(gk_x=float(gk["x"]), gk_y=float(gk["y"]))
    feat.append(row)
S = S.merge(pd.DataFrame(feat), on=KEY, how="left")
del pl

# goal position: per-match pitch length from the match metadata (GEOMETRY), goal at (+L/2, 0) in the attacking frame
try:
    from analytics_cup.loaders import load_match
    Lm = {}
    for m in S["match_id"].unique():
        md = load_match(int(m))
        Lm[m] = float(md.get("pitch_length", np.nan)) if isinstance(md, dict) else np.nan
    S["goal_x"] = S["match_id"].map(Lm) / 2
except Exception as ex:  # noqa: BLE001
    print("pitch length unavailable:", ex)
    S["goal_x"] = np.nan
S["gk_d_land"] = np.hypot(S["gk_x"] - S["C_land_x"], S["gk_y"] - S["C_land_y"])
S["land_d_goal"] = np.hypot(S["goal_x"] - S["C_land_x"], S["C_land_y"])
S["gk_in_goal_area_frac"] = (S["goal_x"] - S["gk_x"]) <= 5.5   # GEOMETRY: 6-yard depth, only a sanity report
S["length"] = S["dist"]
S["log_length"] = np.log(S["dist"])
S["p_agg"] = (1 - S["C_pi_lofted"]) * S["C_p_ground_raw"] + S["C_pi_lofted"] * S["C_p_lofted_raw"]
S["lg_p_agg"] = logit(S["p_agg"])
S["layer_part"] = logit(S["C_p_raw"]) - S["lg_p_agg"]      # layer: T(u,pi), c, b*u, b*pi, x.beta
S["platt_part"] = logit(S["C_p_cal"]) - logit(S["C_p_raw"])  # in-fold Platt
S["lg_p_cal"], S["lg_p_raw"] = logit(S["C_p_cal"]), logit(S["C_p_raw"])
S["lg_p_lofted"], S["lg_p_ground"] = logit(S["C_p_lofted_raw"]), logit(S["C_p_ground_raw"])
S["lg_sc"] = logit(S["sc"])
S["resid"] = S["succ"] - S["C_p_cal"]
# realised destination error (successes with a tracking reception): v7 landing vs tracked receiver at reception
S["land_err"] = np.hypot(S["C_land_x"] - S["rec_x"], S["C_land_y"] - S["rec_y"])
S["land_err_ratio"] = S["land_err"] / S["C_q_rms"]

COMP = {"model before Platt (logit p_raw)": "lg_p_raw", "physics aggregate p_agg": "lg_p_agg", "lofted channel": "lg_p_lofted", "ground channel": "lg_p_ground",
        "lofted prior pi": "C_pi_lofted", "dest q_rms": "C_q_rms", "dest q_entropy": "C_q_entropy",
        "tau_receiver": "C_tau_receiver", "tau_best_def": "C_tau_best_def", "time margin": "C_time_margin",
        "landing T": "C_land_T", "p first touch att (lofted)": "C_p_first_touch_att_lofted",
        "p second ball": "C_p_second_ball", "n att reach": "C_n_att_reach", "n def reach": "C_n_def_reach",
        "layer + temperature": "layer_part", "Platt": "platt_part"}
SCF = {"GK dist to landing": "gk_d_land", "pass length": "length", "receiver isolation": "recv_iso",
       "receiver |y|": "recv_abs_y", "landing to goal": "land_d_goal"}


def boot_rho(g, a, b, B=B_RHO):
    g = g[[a, b, "match_id"]].dropna()
    if len(g) < 10 or g[a].nunique() < 3:
        return np.nan, np.nan, np.nan
    r0 = spearmanr(g[a], g[b]).statistic
    ms = g["match_id"].unique()
    idx = {m: np.flatnonzero(g["match_id"].to_numpy() == m) for m in ms}
    av, bv, rs = g[a].to_numpy(), g[b].to_numpy(), []
    for _ in range(B):
        ii = np.concatenate([idx[m] for m in rng.choice(ms, len(ms))])
        if np.unique(av[ii]).size > 2:
            rs.append(spearmanr(av[ii], bv[ii]).statistic)
    lo, hi = np.nanpercentile(rs, [2.5, 97.5])
    return r0, lo, hi


def uni_logit(g, col):
    g = g[[col, "succ"]].dropna()
    z = (g[col] - g[col].mean()) / g[col].std()
    m = LogisticRegression(C=1e6).fit(z.to_frame(), g["succ"])
    return float(m.coef_[0, 0])


summ = []
# ---------------------------------------------------------------- Q1 labels
q1 = []
for s, g in S.groupby("slice"):
    succ = g[g["succ"] == 1]
    vc = succ["cat"].value_counts(normalize=True)
    fl = g[g["succ"] == 0]["cat"].value_counts(normalize=True)
    row = {"slice": s, "n": len(g), "rate": g["succ"].mean(), "mean_p_v7": g["C_p_cal"].mean(),
           "mean_p_sc": g["sc"].mean(), "n_succ": len(succ),
           **{f"succ_share_{k}": vc.get(k, 0.0) for k in ["S_receiver_possession", "S_teammate_next",
                                                        "S_opponent_next", "S_then_restart"]},
           **{f"fail_share_{k}": fl.get(k, 0.0) for k in ["F_clean_interception", "F_loose_own_team_recovers",
                                                        "F_loose_opponent_recovers", "F_out_of_play_restart"]},
           "succ_n1_header": succ["n1_header"].mean(),
           "succ_tracking_rec_ok": succ["rec_ok"].mean(), "succ_disp_tracking_med": succ["disp_tracking"].median(),
           "fail_n1_same_team": fl.get("F_loose_own_team_recovers", 0.0)}
    # alternative labels: AUC of v7 p and SC p for each label, paired match bootstrap of (AUC alt - AUC succ)
    labs = {"succ": g["succ"].astype(float),
            "next_poss_same_team": g["n1_same_team"].astype(float),
            "receiver_possession": (g["cat"] == "S_receiver_possession").astype(float)}
    for nm, yv in labs.items():
        ok = yv.notna()
        row[f"auc_v7_{nm}"] = roc_auc_score(yv[ok], g["C_p_cal"][ok])
        row[f"auc_sc_{nm}"] = roc_auc_score(yv[ok], g["sc"][ok])
    ms = g["match_id"].unique()
    for nm in ["next_poss_same_team", "receiver_possession"]:
        dd = []
        for _ in range(B_RHO):
            gg = pd.concat([g[g["match_id"] == m] for m in rng.choice(ms, len(ms))])
            y1, y2 = gg["succ"].astype(float), (gg["n1_same_team"].astype(float) if nm == "next_poss_same_team"
                                                 else (gg["cat"] == "S_receiver_possession").astype(float))
            ok = y2.notna()
            if y1.nunique() == 2 and y2[ok].nunique() == 2:
                dd.append(roc_auc_score(y2[ok], gg["C_p_cal"][ok]) - roc_auc_score(y1, gg["C_p_cal"]))
        row[f"dauc_v7_{nm}_minus_succ"] = row[f"auc_v7_{nm}"] - row["auc_v7_succ"]
        row[f"dauc_v7_{nm}_lo"], row[f"dauc_v7_{nm}_hi"] = np.percentile(dd, [2.5, 97.5])
    # p by outcome category: what v7 thinks each kind of 'success' is
    for k in ["S_receiver_possession", "S_teammate_next", "S_opponent_next", "F_clean_interception",
              "F_loose_own_team_recovers", "F_loose_opponent_recovers", "F_out_of_play_restart"]:
        gk_ = g[g["cat"] == k]
        row[f"v7p_{k}"], row[f"scp_{k}"] = gk_["C_p_cal"].mean(), gk_["sc"].mean()
    q1.append(row)
q1 = pd.DataFrame(q1)
q1.T.to_csv(OUT / "step3v7_cross_diag_q1_labels.csv", header=list(q1["slice"]))

# ---------------------------------------------------------------- Q2 components
q2 = []
for s, g in S.groupby("slice"):
    for nm, col in COMP.items():
        if g[col].notna().sum() < 10 or g[col].nunique() < 3:
            q2.append({"slice": s, "component": nm, "col": col, "note": "constant/NA"})
            continue
        ry, ryl, ryh = boot_rho(g, col, "succ")
        rr, rrl, rrh = boot_rho(g, col, "resid")
        rm = spearmanr(g[col], g["lg_p_cal"], nan_policy="omit").statistic
        rs = spearmanr(g[col], g["lg_sc"], nan_policy="omit").statistic
        b = uni_logit(g, col)
        a_ = np.sign(rm) != np.sign(ry)
        b_ = (ryl > 0 or ryh < 0) or (rr <= -0.15 and rrh < 0)
        c_ = np.sign(b) != np.sign(rm)
        q2.append({"slice": s, "component": nm, "col": col, "mean": g[col].mean(), "sd": g[col].std(),
                   "rho_model": rm, "rho_sc": rs, "rho_y": ry, "rho_y_lo": ryl, "rho_y_hi": ryh,
                   "rho_resid": rr, "rho_resid_lo": rrl, "rho_resid_hi": rrh, "logit_coef_per_sd": b,
                   "wrong_sign": bool(a_ and b_ and c_),
                   "wrong_sign_strict": bool(a_ and c_ and (ryl > 0 or ryh < 0)),
                   "verdict": "WRONG SIGN" if (a_ and b_ and c_) else ("flat" if not (ryl > 0 or ryh < 0)
                                                                        else "consistent")})
q2 = pd.DataFrame(q2)
q2.to_csv(OUT / "step3v7_cross_diag_q2_components.csv", index=False)

# ---------------------------------------------------------------- Q3 SC features
q3 = []
for s, g in S.groupby("slice"):
    for nm, col in SCF.items():
        if g[col].notna().sum() < 10:
            q3.append({"slice": s, "feature": nm, "col": col, "note": "NA"})
            continue
        ry, ryl, ryh = boot_rho(g, col, "succ")
        rsc, rscl, rsch = boot_rho(g, col, "lg_sc")
        rv, rvl, rvh = boot_rho(g, col, "lg_p_cal")
        rr, rrl, rrh = boot_rho(g, col, "resid")
        sig_y, sig_sc = (ryl > 0 or ryh < 0), (rscl > 0 or rsch < 0)
        wrong = (sig_y and np.sign(rv) != np.sign(ry) and abs(rv) >= 0.1) or \
                (sig_sc and (rvl > 0 or rvh < 0) and np.sign(rv) != np.sign(rsc))
        missing = (abs(rv) < 0.1) and sig_sc
        q3.append({"slice": s, "feature": nm, "col": col, "n": g[col].notna().sum(), "mean": g[col].mean(),
                   "rho_y": ry, "rho_y_lo": ryl, "rho_y_hi": ryh, "rho_sc": rsc, "rho_sc_lo": rscl,
                   "rho_sc_hi": rsch, "rho_v7": rv, "rho_v7_lo": rvl, "rho_v7_hi": rvh, "rho_resid": rr,
                   "rho_resid_lo": rrl, "rho_resid_hi": rrh,
                   "verdict": "REPRESENTED WRONGLY" if wrong else ("MISSING" if missing else "ok/flat")})
q3 = pd.DataFrame(q3)
q3.to_csv(OUT / "step3v7_cross_diag_q3_sc_features.csv", index=False)

# destination check: realised landing error vs v7 spread (successes with a tracking reception)
dst = S[(S["succ"] == 1) & (S["rec_ok"] == True)].groupby("slice").agg(  # noqa: E712
    n=("land_err", "count"), q_rms_med=("C_q_rms", "median"), land_err_med=("land_err", "median"),
    ratio_med=("land_err_ratio", "median"), gk_in_goal_area=("gk_in_goal_area_frac", "mean"))
dst.to_csv(OUT / "step3v7_cross_diag_destination.csv")

# ---------------------------------------------------------------- Q4 post-hoc OOF
sel = {}
for s in SLICES.values():
    a = q2[(q2["slice"] == s) & (q2.get("wrong_sign", False) == True)][["col", "rho_resid"]]  # noqa: E712
    b = q3[(q3["slice"] == s) & q3["verdict"].isin(["REPRESENTED WRONGLY", "MISSING"])][["col", "rho_resid"]]
    c = pd.concat([a, b]).dropna().drop_duplicates("col")
    c = c.reindex(c["rho_resid"].abs().sort_values(ascending=False).index)
    sel[s] = list(c["col"].head(MAX_Z))
print("Q4 selected covariates (by the pre-registered Q2/Q3 rules):", sel)


def fit_pred(tr, te, cols, Cval):
    Xtr, Xte = [tr["lg_p_cal"].to_numpy()[:, None]], [te["lg_p_cal"].to_numpy()[:, None]]
    for c_ in cols:
        mu, sd = tr[c_].mean(), tr[c_].std()
        Xtr.append(((tr[c_].fillna(mu) - mu) / sd).to_numpy()[:, None])
        Xte.append(((te[c_].fillna(mu) - mu) / sd).to_numpy()[:, None])
    m = LogisticRegression(C=Cval, max_iter=2000).fit(np.hstack(Xtr), tr["succ"])
    return m.predict_proba(np.hstack(Xte))[:, 1]


def inner_C(tr, cols):
    if not cols:
        return 1e6
    folds = tr["fold"].unique()
    best, bestC = np.inf, None
    for Cv in C_GRID:
        tot = 0.0
        for f in folds:
            a, b = tr[tr["fold"] != f], tr[tr["fold"] == f]
            tot += nll(b["succ"].to_numpy(), fit_pred(a, b, cols, Cv)).sum()
        if tot < best:
            best, bestC = tot, Cv
    return bestC


S["p_P"], S["p_L"] = np.nan, np.nan
chosenC = []
for s in SLICES.values():
    for f in sorted(S["fold"].unique()):
        tr = S[(S["slice"] == s) & (S["fold"] != f)]
        te_m = (S["slice"] == s) & (S["fold"] == f)
        S.loc[te_m, "p_P"] = fit_pred(tr, S[te_m], [], 1e6)
        Cv = inner_C(tr, sel[s])
        chosenC.append({"slice": s, "fold": f, "C": Cv})
        S.loc[te_m, "p_L"] = fit_pred(tr, S[te_m], sel[s], Cv)
S["nll_v7"], S["nll_sc"] = nll(S["succ"], S["C_p_cal"]), nll(S["succ"], S["sc"])
S["nll_P"], S["nll_L"] = nll(S["succ"], S["p_P"]), nll(S["succ"], S["p_L"])
S["dP"], S["dL"], S["dSC"] = S["nll_P"] - S["nll_v7"], S["nll_L"] - S["nll_v7"], S["nll_sc"] - S["nll_v7"]
n_by_match = d.groupby("match_id").size()


def boot_delta(g, col, overall=False):
    agg = g.groupby("match_id")[col].agg(["sum", "count"])
    ms = n_by_match.index.to_numpy() if overall else agg.index.to_numpy()
    agg = agg.reindex(ms).fillna(0)
    den = n_by_match.reindex(ms).to_numpy() if overall else agg["count"].to_numpy()
    num = agg["sum"].to_numpy()
    est = num.sum() / den.sum()
    bs = []
    for _ in range(B_BOOT):
        ii = rng.integers(0, len(ms), len(ms))
        bs.append(num[ii].sum() / den[ii].sum())
    return est, np.std(bs), np.percentile(bs, [2.5, 97.5])


q4, pvals = [], []
for s in SLICES.values():
    g = S[S["slice"] == s]
    for cand, col in [("P type-specific Platt", "dP"), ("L contact sub-model", "dL"), ("SC (reference)", "dSC")]:
        est, se, (lo, hi) = boot_delta(g, col)
        oest, ose, (olo, ohi) = boot_delta(g, col, overall=True)
        pv = 2 * norm.sf(abs(est / se)) if se > 0 else 1.0
        pz = {"dP": "p_P", "dL": "p_L", "dSC": "sc"}[col]
        q4.append({"slice": s, "candidate": cand, "covariates": ",".join(sel[s]) if col == "dL" else "",
                   "n": len(g), "ll_v7": g["nll_v7"].mean(), "ll_new": g["nll_v7"].mean() + est,
                   "d_slice": est, "se": se, "lo95": lo, "hi95": hi, "p": pv,
                   "d_overall": oest, "overall_lo95": olo, "overall_hi95": ohi,
                   "auc_new": roc_auc_score(g["succ"], g[pz]), "auc_v7": roc_auc_score(g["succ"], g["C_p_cal"]),
                   "mde_dll": (norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)) * se})
        if col != "dSC":
            pvals.append((len(q4) - 1, pv))
q4 = pd.DataFrame(q4)
order = sorted(pvals, key=lambda t: t[1])
m_ = len(order)
q4["holm_reject"] = False
for k, (i, pv) in enumerate(order):
    if pv <= ALPHA / (m_ - k):
        q4.loc[i, "holm_reject"] = True
    else:
        break
q4["accepted"] = q4["holm_reject"] & (q4["d_slice"] < 0) & (q4["overall_lo95"] <= 0) & \
    (q4["candidate"] != "SC (reference)")
q4.to_csv(OUT / "step3v7_cross_diag_q4_posthoc.csv", index=False)
pd.DataFrame(chosenC).to_csv(OUT / "step3v7_cross_diag_q4_C.csv", index=False)

# ---------------------------------------------------------------- power (AUC)
pw = []
for s in SLICES.values():
    g = S[S["slice"] == s]
    n1, n0 = int(g["succ"].sum()), int((1 - g["succ"]).sum())
    A = roc_auc_score(g["succ"], g["sc"])
    Q1, Q2 = A / (2 - A), 2 * A * A / (1 + A)
    se_hm = np.sqrt((A * (1 - A) + (n1 - 1) * (Q1 - A * A) + (n0 - 1) * (Q2 - A * A)) / (n1 * n0))
    ms = g["match_id"].unique()
    dd = []
    for _ in range(B_BOOT // 2):
        gg = pd.concat([g[g["match_id"] == m] for m in rng.choice(ms, len(ms))])
        if gg["succ"].nunique() == 2:
            dd.append(roc_auc_score(gg["succ"], gg["C_p_cal"]) - roc_auc_score(gg["succ"], gg["sc"]))
    k = norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)
    pw.append({"slice": s, "n": len(g), "n_succ": n1, "auc_sc": A, "se_auc_hanley_mcneil": se_hm,
               "mde_auc_single_vs_fixed": k * se_hm,
               "auc_v7_minus_sc": roc_auc_score(g["succ"], g["C_p_cal"]) - A, "se_paired_boot": np.std(dd),
               "paired_lo95": np.percentile(dd, 2.5), "paired_hi95": np.percentile(dd, 97.5),
               "mde_auc_paired": k * np.std(dd)})
pw = pd.DataFrame(pw)
pw.to_csv(OUT / "step3v7_cross_diag_power.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
lay = S.groupby("slice")[["lg_p_agg", "layer_part", "platt_part", "lg_p_raw", "lg_p_cal"]].agg(["mean", "std"])
lay.to_csv(OUT / "step3v7_cross_diag_q2_layer_scale.csv")
print(lay.round(3).to_string())
print("corr(lg_p_agg, layer_part):", S.groupby("slice").apply(lambda g: g["lg_p_agg"].corr(g["layer_part"])).round(3).to_dict())
print("N_ALL", N_ALL, "| slice n:", S["slice"].value_counts().to_dict())
print(q1.set_index("slice").T.to_string())
print(q2.drop(columns=["col"]).round(3).to_string())
print(q3.drop(columns=["col"]).round(3).to_string())
print(dst.round(3).to_string())
print(q4.round(4).to_string())
print(pw.round(4).to_string())
