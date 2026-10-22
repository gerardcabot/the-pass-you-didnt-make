"""Step 3 v5: nested-selection validation of the candidate v6 features (TEST ONLY; v6 is not written).

Criteria: outputs/step3v5_nested.md section 0 (written before this ran).
Usage: python archive/step3v5_nested.py [--cache PATH_TO_PARQUET]
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step3v5_resdiag as R  # noqa: E402

OUT = R.OUT
B_BOOT = 1000                    # diagnostic (same B as the diagnosis)
THR_LL, THR_LL_SMALL, N_SMALL = -0.002, -0.005, 300   # diagnosis C2 thresholds [REGLA, copied from resdiag §0]
ALLPASS_TOL = 0.0005             # diagnosis C5: all-pass Delta must be <= +0.0005 [REGLA]
TEMP_DEGREES = (1, 2, 3)         # temperature form grid (diagnosis sensitivity 1/2/3) [REGLA]
RNG = np.random.default_rng(0)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- candidate pool and groups
EXCL = set(R.LEAK_RISK) | {"v5_logit", "C_pi_lofted"}  # z is the base; pi_L lives in the temperature
POOL = [f for f in R.FEATS if f not in EXCL]
GROUP_POOL = {
    "shape": R.GROUPS["shape"] + ["def_n_box", "att_n_box", "box_att_minus_def"],
    "landing": ["opp_min_d_dest", "opp_n_dest_2m", "opp_n_dest_5m", "gk_d_dest", "dest_d_goal", "gk_x", "gk_abs_y",
                "opp_min_d_rec", "opp_n_rec_2m", "opp_n_rec_5m", "rec_opp_closing"],
    "execution": R.GROUPS["passer"] + ["ball_z_pre", "ball_speed_pre_start"],
    "timemargin": [f for f in R.GROUPS["v5_internal"] if f not in EXCL],
    "lane": ["opp_min_seg_lane", "opp_min_gap_at_T", "opp_n_lane_2m", "opp_n_lane_5m", "lane_opp_closing",
             "lane_opp_t"],
}
_assigned = {f for v in GROUP_POOL.values() for f in v}
GROUP_POOL["other"] = [f for f in POOL if f not in _assigned]
G_OF = {f: g for g, v in GROUP_POOL.items() for f in v}
GROUPS = list(GROUP_POOL)
# the diagnosis's fixed blocks (step3v5_resdiag.part2) and their names in step3v5_resdiag_v6proxy.csv
FIXED = {"lane": ("B_lane", ["opp_min_seg_lane", "opp_n_lane_5m"]),
         "shape": ("C_shape", ["def_n_goalside_rec", "def_n_goalside_passer", "def_line_x"]),
         "execution": ("D_exec", ["ball_z_pre", "D_in_speed", "opp_n_passer_2m"]),
         "landing": ("E_lofted_dest", ["opp_min_d_dest", "gk_d_dest", "dest_d_goal"]),
         "timemargin": ("F_reweight_v5", ["C_time_margin", "C_tau_best_def"])}
FORMS = [(k, pi, hd) for k in TEMP_DEGREES for pi in (True, False) for hd in (True, False)]


def temp_cols(D, form):
    k, pi, hd = form
    z, ld = D["v5_logit"].to_numpy(float), D["log_dist"].to_numpy(float)
    cols, names = [], []
    for j in range(1, k + 1):
        cols += [ld ** j, z * ld ** j]
        names += [f"T_l^{j}", f"T_z*l^{j}"]
    if pi:
        p = D["C_pi_lofted"].to_numpy(float)
        cols += [p, z * p]
        names += ["T_piL", "T_z*piL"]
    if hd:
        h = D["is_header"].to_numpy(float)
        cols += [h, z * h]
        names += ["T_hdr", "T_z*hdr"]
    return np.column_stack(cols), names


def slices_of(D):
    return {"all": np.ones(len(D), bool), "S1_0-10m": (D["tband"] == "0-10").to_numpy(),
            "S2_20-30m": (D["tband"] == "20-30").to_numpy(), "S3_lofted": (D["traj_obs"] == "lofted").to_numpy(),
            "S3b_cross_box": (D["lofted_type"] == "cross into the box").to_numpy(),
            "S4_header": (D["is_header"] == 1).to_numpy()}


# ---------------------------------------------------------------- helpers
def boot(dv, mid, B=B_BOOT):
    um, inv = np.unique(mid, return_inverse=True)
    s, c = np.bincount(inv, dv), np.bincount(inv).astype(float)
    idx = RNG.integers(0, len(um), (B, len(um)))
    return np.quantile(s[idx].sum(1) / c[idx].sum(1), [0.025, 0.975])


def hcat(*xs):
    xs = [x for x in xs if x is not None and x.shape[1] > 0]
    return np.hstack(xs) if xs else None


def c5_rule(p_new, p_ref, y, mid, sl):
    """diagnosis C2 in >= 1 slice and all-pass Delta <= +0.0005. Returns (selected, per-slice rows)."""
    rows, any_c2 = [], False
    for s, m in sl.items():
        dv = R.ll_vec(p_new[m], y[m]) - R.ll_vec(p_ref[m], y[m])
        lo, hi = boot(dv, mid[m])
        thr = THR_LL_SMALL if m.sum() < N_SMALL else THR_LL
        c2 = (dv.mean() <= thr) and (hi < 0)
        any_c2 |= c2
        rows.append(dict(slice=s, dLL=dv.mean(), lo=lo, hi=hi, c2=c2))
    allpass = rows[0]["dLL"]
    return any_c2 and allpass <= ALLPASS_TOL, rows


def fp(z, X, y, tr, te):
    """single split fit on tr, predict te; returns p_te and coef vector [z, X..., X^2...]."""
    if X is None:
        A_, B_ = z[tr, None], z[te, None]
    else:
        Xa, Xb = R.prep_fold(X[tr], X[te])
        A_, B_ = np.hstack([z[tr, None], Xa]), np.hstack([z[te, None], Xb])
    m = LogisticRegression(C=1e6, max_iter=2000).fit(A_, y[tr])
    return m.predict_proba(B_)[:, 1], m.coef_[0]


def slope_fast(p, y):
    x = R.lg(p)
    X = np.column_stack([np.ones_like(x), x])
    b = np.array([0.0, 1.0])
    for _ in range(50):
        mu = R.sig(X @ b)
        st = np.linalg.solve((X * (mu * (1 - mu))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (y - mu))
        b += st
        if np.abs(st).max() < 1e-9:
            break
    return b[1]


# ---------------------------------------------------------------- the whole selection procedure on one data set
def select(D, run):
    y, z, fold, mid = (D["y"].to_numpy(float), D["v5_logit"].to_numpy(float), D["fold"].to_numpy(),
                       D["match_id"].to_numpy())
    sl = slices_of(D)
    # (1) screen
    p0s = {s: R.recal_oof(z[m], None, y[m], fold[m]) for s, m in sl.items()}
    scr, passed = [], []
    for f in POOL:
        x = D[f].to_numpy(float)
        if np.isnan(x).mean() > 0.5 or np.nanstd(x) == 0:
            continue
        ok = False
        for s, m in sl.items():
            xm = x[m]
            if np.isnan(xm).mean() > 0.5 or np.nanstd(xm) == 0:
                continue
            p1 = R.recal_oof(z[m], xm[:, None], y[m], fold[m])
            dv = R.ll_vec(p1, y[m]) - R.ll_vec(p0s[s], y[m])
            lo, hi = boot(dv, mid[m])
            thr = THR_LL_SMALL if m.sum() < N_SMALL else THR_LL
            c2 = (dv.mean() <= thr) and (hi < 0)
            ok |= c2
            scr.append(dict(run=run, feature=f, group=G_OF[f], slice=s, n=int(m.sum()), dLL=dv.mean(), lo=lo, hi=hi,
                            c2=c2))
        if ok:
            passed.append(f)
    log(run, "screen passed", len(passed), passed)
    # (2) temperature form
    p0 = R.recal_oof(z, None, y, fold)
    lls = {}
    for form in FORMS:
        T, _ = temp_cols(D, form)
        lls[form] = R.ll_vec(R.recal_oof(z, T, y, fold), y).mean()
    best = min(lls, key=lls.get)
    Tb, _ = temp_cols(D, best)
    pT = R.recal_oof(z, Tb, y, fold)
    t_sel, t_rows = c5_rule(pT, p0, y, mid, sl)
    form = best if t_sel else None
    pM1 = pT if t_sel else p0
    TM = Tb if t_sel else None
    sel_rows = [dict(run=run, group="temperature", selected=t_sel, features=str(best), n_feats=len(temp_cols(D, best)[1]),
                     **{f"{r['slice']}_dLL": r["dLL"] for r in t_rows},
                     **{f"{r['slice']}_c2": r["c2"] for r in t_rows})]
    # (3) groups alone on M1
    gfeats, gsel, palone = {}, {}, {}
    for g in GROUPS:
        fs = [f for f in passed if G_OF[f] == g]
        gfeats[g] = fs
        if not fs:
            gsel[g] = False
            palone[g] = pM1
            sel_rows.append(dict(run=run, group=g, selected=False, features="", n_feats=0))
            continue
        p = R.recal_oof(z, hcat(TM, D[fs].to_numpy(float)), y, fold)
        gsel[g], rows = c5_rule(p, pM1, y, mid, sl)
        palone[g] = p
        sel_rows.append(dict(run=run, group=g, selected=gsel[g], features=",".join(fs), n_feats=len(fs),
                             **{f"{r['slice']}_dLL": r["dLL"] for r in rows},
                             **{f"{r['slice']}_c2": r["c2"] for r in rows}))
    log(run, "temperature form", best, "selected", t_sel, "groups", {g: gsel[g] for g in GROUPS})
    return dict(form=form, gfeats=gfeats, gsel=gsel, scr=scr, sel_rows=sel_rows, p0=p0, pM1=pM1, palone=palone)


def final_feats(S):
    return [f for g in GROUPS if S["gsel"][g] for f in S["gfeats"][g]]


# ---------------------------------------------------------------- data
def get_data(cache):
    if cache and Path(cache).exists():
        return pd.read_parquet(cache)
    ex, pl = R.load()
    ex = R.build_features(ex, pl)
    del pl
    A = ex[ex["psc"].notna() & ex["p5"].notna()].reset_index(drop=True)
    keep = R.KEY + ["fold", "y", "p5", "psc", "v5_logit", "tband", "traj_obs", "lofted_type", "is_header", "log_dist",
                    "C_pi_lofted"] + [f for f in POOL if f not in ("is_header", "log_dist")]
    A = A[[c for c in dict.fromkeys(keep) if c in A]].copy()
    if cache:
        A.to_parquet(cache)
    return A


def main():
    cache = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else None
    A = get_data(cache)
    miss = [f for f in POOL if f not in A]
    log("rows", len(A), "matches", A["match_id"].nunique(), "folds", sorted(A["fold"].unique()), "pool", len(POOL),
        "missing", miss)
    for f in miss:
        POOL.remove(f)
    y, z, fold, mid = (A["y"].to_numpy(float), A["v5_logit"].to_numpy(float), A["fold"].to_numpy(),
                       A["match_id"].to_numpy())
    sl = slices_of(A)
    n = len(A)
    P = {k: np.full(n, np.nan) for k in ["M0", "M1", "final"] + [f"alone_{g}" for g in GROUPS] +
         [f"drop_{g}" for g in ["temperature"] + GROUPS]}
    scr_all, sel_all, coef_rows, sel_count = [], [], [], {g: 0 for g in ["temperature"] + GROUPS}
    # ---------------- nested
    for k in sorted(np.unique(fold)):
        tr, te = fold != k, fold == k
        S = select(A[tr].reset_index(drop=True), f"outer{k}")
        scr_all += S["scr"]
        sel_all += S["sel_rows"]
        T, tn = temp_cols(A, S["form"]) if S["form"] else (None, [])
        sel_count["temperature"] += S["form"] is not None
        for g in GROUPS:
            sel_count[g] += S["gsel"][g]
        P["M0"][te], _ = fp(z, None, y, tr, te)
        P["M1"][te], _ = fp(z, T, y, tr, te)
        ff = final_feats(S)
        Xf = hcat(T, A[ff].to_numpy(float) if ff else None)
        P["final"][te], cf = fp(z, Xf, y, tr, te)
        names = tn + ff
        for j, nm in enumerate(names):
            coef_rows.append(dict(run=f"outer{k}", model="nested_final", feature=nm,
                                  group="temperature" if nm.startswith("T_") else G_OF[nm],
                                  coef_lin=cf[1 + j], coef_sq=cf[1 + len(names) + j]))
        for g in GROUPS:
            fs = S["gfeats"][g]
            P[f"alone_{g}"][te] = fp(z, hcat(T, A[fs].to_numpy(float)), y, tr, te)[0] if fs else P["M1"][te]
            rest = [f for f in ff if G_OF[f] != g]
            P[f"drop_{g}"][te] = fp(z, hcat(T, A[rest].to_numpy(float) if rest else None), y, tr, te)[0]
        P["drop_temperature"][te] = fp(z, A[ff].to_numpy(float) if ff else None, y, tr, te)[0]
        # fixed diagnosis full model, refitted on this outer training set (stability)
        Tf, tfn = temp_cols(A, (2, True, True))
        fx = [f for _, (_, fs) in FIXED.items() for f in fs]
        _, cfx = fp(z, np.hstack([Tf, A[fx].to_numpy(float)]), y, tr, te)
        nm2 = tfn + fx
        for j, nm in enumerate(nm2):
            coef_rows.append(dict(run=f"outer{k}", model="fixed_diag_full", feature=nm,
                                  group="temperature" if nm.startswith("T_") else G_OF[nm],
                                  coef_lin=cfx[1 + j], coef_sq=cfx[1 + len(nm2) + j]))
        log(f"outer{k} done; final feats", len(ff))
    # ---------------- non-nested, automated (same procedure, selection and evaluation on the same OOF)
    SN = select(A, "full")
    scr_all += SN["scr"]
    sel_all += SN["sel_rows"]
    TN = temp_cols(A, SN["form"])[0] if SN["form"] else None
    ffN = final_feats(SN)
    pN_final = R.recal_oof(z, hcat(TN, A[ffN].to_numpy(float) if ffN else None), y, fold)
    # ---------------- non-nested, the diagnosis's fixed blocks (reproduces step3v5_resdiag_v6proxy.csv)
    Tf = temp_cols(A, (2, True, True))[0]
    pF = {"M0": R.recal_oof(z, None, y, fold), "M1": R.recal_oof(z, Tf, y, fold)}
    fx = [f for _, (_, fs) in FIXED.items() for f in fs]
    pF["full"] = R.recal_oof(z, np.hstack([Tf, A[fx].to_numpy(float)]), y, fold)
    for g, (_, fs) in FIXED.items():
        pF[f"alone_{g}"] = R.recal_oof(z, np.hstack([Tf, A[fs].to_numpy(float)]), y, fold)
    V = pd.read_csv(OUT / "step3v5_resdiag_v6proxy.csv")
    Va = V[V["slice"] == "all"].set_index("model")["dLL_vs_M0"]
    m1name = "M1 + temperature(dist, pi_lofted, header)"
    lit = {"temperature": Va[m1name]}
    for g, (b, _) in FIXED.items():
        lit[g] = Va[f"M1 + {b} only"] - Va[m1name]
    log("fixed reproduction check (temperature, file vs recomputed):", round(lit["temperature"], 5),
        round((R.ll_vec(pF["M1"], y) - R.ll_vec(pF["M0"], y)).mean(), 5))

    # ---------------- per-group table
    def gain(pa, pb):
        dv = R.ll_vec(pa, y) - R.ll_vec(pb, y)
        lo, hi = boot(dv, mid)
        return dv.mean(), lo, hi

    grows = []
    for g in ["temperature"] + GROUPS:
        if g == "temperature":
            ng = gain(P["M1"], P["M0"])
            nn_auto = (R.ll_vec(SN["pM1"], y) - R.ll_vec(SN["p0"], y)).mean()
            nn_fixed = (R.ll_vec(pF["M1"], y) - R.ll_vec(pF["M0"], y)).mean()
            fixed_drop = (R.ll_vec(pF["full"], y) - R.ll_vec(
                R.recal_oof(z, A[fx].to_numpy(float), y, fold), y)).mean()
        else:
            ng = gain(P[f"alone_{g}"], P["M1"])
            nn_auto = (R.ll_vec(SN["palone"][g], y) - R.ll_vec(SN["pM1"], y)).mean()
            nn_fixed = (R.ll_vec(pF[f"alone_{g}"], y) - R.ll_vec(pF["M1"], y)).mean() if g in FIXED else np.nan
            if g in FIXED:
                rest = [f for f in fx if f not in FIXED[g][1]]
                fixed_drop = (R.ll_vec(pF["full"], y) - R.ll_vec(
                    R.recal_oof(z, np.hstack([Tf, A[rest].to_numpy(float)]), y, fold), y)).mean()
            else:
                fixed_drop = np.nan
        dg = gain(P["final"], P[f"drop_{g}"])
        grows.append(dict(group=g, selected_k_of_5=sel_count[g], nested_gain=ng[0], nested_lo=ng[1], nested_hi=ng[2],
                          nested_drop_one=dg[0], drop_lo=dg[1], drop_hi=dg[2],
                          nonnested_literal_file=lit.get(g, np.nan), nonnested_fixed_recomputed=nn_fixed,
                          nonnested_auto=nn_auto, selected_in_full_run=(SN["form"] is not None) if g == "temperature"
                          else SN["gsel"][g], fixed_drop_one_nonnested=fixed_drop,
                          optimism_vs_literal=lit.get(g, np.nan) - ng[0], optimism_vs_auto=nn_auto - ng[0],
                          confirmed=(ng[0] < 0) and (ng[2] < 0)))
    G = pd.DataFrame(grows)
    G.to_csv(OUT / "step3v5_nested_groups.csv", index=False)
    pd.DataFrame(scr_all).to_csv(OUT / "step3v5_nested_screen.csv", index=False)
    pd.DataFrame(sel_all).to_csv(OUT / "step3v5_nested_selection.csv", index=False)
    C = pd.DataFrame(coef_rows)
    C.to_csv(OUT / "step3v5_nested_coefs.csv", index=False)
    st = (C.groupby(["model", "feature", "group"])["coef_lin"]
          .agg(k="count", mean="mean", min="min", max="max").reset_index())
    st["sign_flip"] = (st["min"] < 0) & (st["max"] > 0)
    st.to_csv(OUT / "step3v5_nested_stability.csv", index=False)
    log("groups / stability written")

    # ---------------- slice metrics with match-bootstrap CIs
    p5, psc = A["p5"].to_numpy(float), A["psc"].to_numpy(float)
    models = {"v5": p5, "SkillCorner": psc, "nested_M1": P["M1"], "nested_final": P["final"],
              "nonnested_auto_final": pN_final, "nonnested_fixed_full": pF["full"]}
    mrows = []
    for s, m in sl.items():
        ys, ms = y[m], mid[m]
        um = np.unique(ms)
        rows_of = {u: np.where(ms == u)[0] for u in um}
        draws = [np.concatenate([rows_of[u] for u in RNG.choice(um, len(um))]) for _ in range(B_BOOT)]
        for name, p in models.items():
            ps_ = p[m]
            dv = R.ll_vec(ps_, ys) - R.ll_vec(p5[m], ys)
            r = dict(slice=s, model=name, n=int(m.sum()), logloss=R.ll_vec(ps_, ys).mean(), dLL_vs_v5=dv.mean(),
                     auc=roc_auc_score(ys, ps_), ece=R.ece(ps_, ys), slope=slope_fast(ps_, ys))
            if name in ("nested_final", "nested_M1", "nonnested_auto_final"):
                bs = np.array([(dv[i].mean(), roc_auc_score(ys[i], ps_[i]), R.ece(ps_[i], ys[i]),
                                slope_fast(ps_[i], ys[i])) for i in draws])
                for j, key in enumerate(["dLL_vs_v5", "auc", "ece", "slope"]):
                    r[key + "_lo"], r[key + "_hi"] = np.quantile(bs[:, j], [0.025, 0.975])
            mrows.append(r)
        log("metrics", s)
    M = pd.DataFrame(mrows)
    M.to_csv(OUT / "step3v5_nested_slices.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    print(G.round(5).to_string())
    print(M.round(4).to_string())
    print(st[st["sign_flip"] | (st["model"] == "fixed_diag_full")].round(3).to_string())
    print(pd.DataFrame(sel_all)[["run", "group", "selected", "features"]].to_string())
    log("done")


if __name__ == "__main__":
    main()
