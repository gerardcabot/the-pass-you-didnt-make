"""Step 5 v8 perception test (outputs/step5_gate.md v8.0, FROZEN 22-10-2026).

Does restricting the reference of D and O5 to the options the passer scanned with the head (pose matches only)
reduce the risk bias (Q1), and is the D / O5 disagreement concentrated where the argmax-EV option was not scanned (Q2)?

Stages
  stats : scan status per option (FoV x T grid, coverage rules), scores full / vis, statistics (a)-(d) of v8.0 4.
          -> outputs/step5_v8_results.csv, step5_v8_v1b.csv, step5_v8_rank_moves.csv, step5_v8_perpass.csv
  anim  : v8.0 6 illustrative cases with head direction and FoV cone -> outputs/step5_v8_examples/

Usage (cmd):  python scripts\\step5_v8_perception.py --stage stats [--B 1000]
              python scripts\\step5_v8_perception.py --stage anim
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

OUT = ROOT / "outputs"
CACHE = OUT / "cache"
from analytics_cup.config import POSE_DERIVED_DIR as DER  # noqa: E402
KEYS = ["match_id", "event_id"]
FPS = P.TRACKING_FPS.value
MIDS = tuple(P.STEP5_V8_POSE_MATCHES.value)
FOVS, TS = tuple(P.STEP5_V8_FOV_GRID.value), tuple(P.STEP5_V8_SCAN_T_GRID.value)
FOV0, T0S = P.STEP5_V8_FOV_DEG.value, P.STEP5_V8_SCAN_T_S.value
WMAX = int(round(max(TS) * FPS))
CIL = P.STEP5_CI_LEVEL.value
EXDIR = OUT / "step5_v8_examples"
T0 = time.perf_counter()
wrap = lambda a: np.angle(np.exp(1j * a))  # noqa: E731


def log(m):
    print(f"[{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    a = (1 - CIL) / 2
    return (np.quantile(x, a), np.quantile(x, 1 - a)) if len(x) else (np.nan, np.nan)


def spear(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    return float(np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1])


# ============================================================================================ data
def load_all():
    import step5_v7_battery as B
    import step5_v7_options as OPT
    d = B.load()
    n, K, M, ci_ = d["n"], d["K"], d["M"], d["ci"]
    ps = d["ps"]
    sD = B.baseline_specs(d)[0]
    OPT.P_CACHE = CACHE
    ctx = dict(log=B.log, learned=[], ScoreSpec=B.ScoreSpec, out=OUT)
    s5 = OPT.o5_spec(d, ctx, False)
    TD = np.column_stack([sD.pass_score(d, np.full(n, k)) for k in range(K)])
    T5 = np.column_stack([s5.pass_score(d, np.full(n, k)) for k in range(K)])
    # v7.6 population and disagreement pools (v8.0 4c)
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    nmin = {q: float(cons[f"STEP5_LEARNED_NMIN_passer_period_q{q:g}"]) for q in (0.5, 0.25)}
    pid, per = ps["passer_id"].to_numpy(), ps["period"].to_numpy()
    cnt = pd.crosstab(pid, per)
    pset = cnt.index[(cnt.get(1, 0) >= nmin[0.5]) & (cnt.get(2, 0) >= nmin[0.5])].to_numpy()
    rr = np.arange(n)
    Dc, O5c = TD[rr, ci_], T5[rr, ci_]
    pop = np.isin(pid, pset) & np.isfinite(Dc) & np.isfinite(O5c)
    ext, strat = disagreement(Dc, O5c, pop)
    d["absd_pop"] = disagreement.absd.copy()
    opid = pd.read_parquet(CACHE / "step5v5_option_outputs.parquet", columns=["player_id"])["player_id"] \
        .to_numpy(float).reshape(n, K)
    return d, TD, T5, pop, ext, strat, opid, nmin


def disagreement(Dc, O5c, pop):
    """v7.6 1: ranks within pop, strata A / B, top STEP5_V76_POOL_Q of |delta| per stratum."""
    n = len(Dc)
    ext, strat, absd = np.zeros(n, bool), np.full(n, "", object), np.full(n, np.nan)
    idx = np.flatnonzero(pop)
    N = len(idx)
    rD, rO = rankdata(Dc[idx]) / N, rankdata(O5c[idx]) / N
    dl = np.abs(rO - rD)
    s = np.where((rD > 0.5) & (rO < 0.5), "A", np.where((rO > 0.5) & (rD < 0.5), "B", ""))
    for st in ("A", "B"):
        g = s == st
        thr = np.quantile(dl[g], 1 - P.STEP5_V76_POOL_Q.value)
        ext[idx[g & (dl >= thr)]] = True
    strat[idx] = s
    absd[idx] = dl
    disagreement.absd = absd  # POST-HOC (v8.1): continuous |delta| for the descriptive Q2 check
    return ext, strat


def scan_angles(d, opid):
    """Per pose-match pass: angle option-head per window frame (K, WMAX+1) and head availability (WMAX+1)."""
    from analytics_cup.tracking import tracking_arrays
    ps = d["ps"]
    pc = pd.read_parquet(CACHE / "orient_passer_contact.parquet",
                         columns=KEYS + ["passer_id", "frame", "attack_sign"])
    rows = ps[KEYS].reset_index().merge(pc, on=KEYS, how="inner")
    rows = rows[rows["match_id"].isin(MIDS)]
    n_ = len(rows)
    A = np.full((n_, d["K"], WMAX + 1), np.nan, np.float32)
    HOK = np.zeros((n_, WMAX + 1), bool)
    diag = dict(sign_mismatch=0, passer_missing=0, option_missing=0, period_cut=0)
    for m in MIDS:
        sel = np.flatnonzero(rows["match_id"].to_numpy() == m)
        ta = tracking_arrays(int(m))
        gt = pd.read_parquet(DER / f"orient_oof_{m}.parquet", columns=["frame", "player_id", "head_n"]).dropna()
        gt = gt[gt["player_id"].isin(ta.player_ids)]
        H = np.full(ta.xy.shape[:2], np.nan, np.float32)
        H[gt["frame"].to_numpy(int), [ta.col(p) for p in gt["player_id"].to_numpy()]] = gt["head_n"].to_numpy()
        pids = set(ta.player_ids.tolist())
        for j in sel:
            r = rows.iloc[j]
            i, fc, pp = int(r["index"]), int(r["frame"]), int(r["passer_id"])
            if pp not in pids:
                diag["passer_missing"] += 1
                continue
            pcn = ta.col(pp)
            s = float(ta.attack_sign[(int(ta.team_ids[pcn]), int(ta.period[fc]))])
            if s != r["attack_sign"]:
                diag["sign_mismatch"] += 1
                continue
            fr = np.arange(fc - WMAX, fc + 1)
            okf = (fr >= 0) & (fr < len(ta.frame))
            okf[okf] &= ta.period[fr[okf]] == ta.period[fc]
            diag["period_cut"] += int((~okf).any())
            frv = fr[okf]
            h = H[frv, pcn]
            HOK[j, okf] = np.isfinite(h)
            pxy = ta.xy[frv, pcn] * s
            for k in np.flatnonzero(d["M"][i]):
                op = opid[i, k]
                if not np.isfinite(op) or int(op) not in pids:
                    diag["option_missing"] += 1
                    continue
                oxy = ta.xy[frv, ta.col(int(op))] * s
                dr = np.arctan2(oxy[:, 1] - pxy[:, 1], oxy[:, 0] - pxy[:, 0])
                A[j, k, okf] = np.abs(wrap(dr - h))
        del ta
        log(f"match {m}: {len(sel)} passes, head frames loaded {len(gt)}")
    log(f"scan geometry diagnostics: {diag}")
    return rows["index"].to_numpy(), A, HOK, diag


# ============================================================================================ scores
def vis_score(T, pi, scan, c):
    """T_c - sum_{S} pi~ T, S = scanned U {c}; rows aligned."""
    rr = np.arange(len(c))
    Sm = scan.copy()
    Sm[rr, c] = True
    w = np.where(Sm, pi, 0.0)
    w = w / w.sum(1, keepdims=True)
    return T[rr, c] - np.nansum(w * np.where(Sm, T, 0.0), 1)


def cluster_boot(units_by_match, rng):
    """passer cluster bootstrap stratified by match: list of pass-index arrays, one per drawn passer copy."""
    out = []
    for groups in units_by_match:
        for g in rng.integers(0, len(groups), len(groups)):
            out.append(groups[g])
    return out


def stage_stats(B_, pretest):
    d, TD, T5, pop, ext, strat, opid, nmin = load_all()
    idx, A, HOK, diag = scan_angles(d, opid)
    n_all = len(idx)
    M, pi, ci_ = d["M"][idx], d["pi"][idx], d["ci"][idx]
    rr = np.arange(n_all)
    TDs, T5s = TD[idx], T5[idx]
    ps = d["ps"].iloc[idx].reset_index(drop=True)
    Pc, xp = d["P"][idx][rr, ci_], d["xp"][idx][rr, ci_]
    EVm = np.where(M, d["EV"]["main"][idx], -np.inf)
    amax = EVm.argmax(1)
    Dfull, O5full = TDs[rr, ci_], T5s[rr, ci_]
    log(f"subset: {n_all} pose-match passes in the step 5 caches and orient_passer_contact (of "
        f"{int(d['ps']['match_id'].isin(MIDS).sum())} in the caches)")
    rng0 = np.random.default_rng(P.STEP5_V8_SEED.value)
    res, v1rows, perpass = [], [], None

    def scanned(fov, T):
        sl = slice(WMAX - int(round(T * FPS)), WMAX + 1)
        return (A[:, :, sl] <= np.radians(fov)).any(2) & M, HOK[:, sl].all(1), HOK[:, sl].any(1)

    configs = [(f, t, cov) for f in FOVS for t in TS for cov in ("complete", "any")]
    if pretest:
        configs = [(FOV0, T0S, "complete")]
    for fov, T, cov in configs:
        main = (fov == FOV0) and (T == T0S) and cov == P.STEP5_V8_HEAD_COVERAGE.value
        scan, comp, anyh = scanned(fov, T)
        keep = comp if cov == "complete" else anyh
        keep &= np.isfinite(Dfull) & np.isfinite(O5full)
        k = np.flatnonzero(keep)
        sc, cc = scan[k], ci_[k]
        ch_scan = sc[np.arange(len(k)), cc]
        Dv, O5v = vis_score(TDs[k], pi[k], sc, cc), vis_score(T5s[k], pi[k], sc, cc)
        sc_ = dict(D=(Dfull[k], Dv), O5=(O5full[k], O5v))
        U = ~sc[np.arange(len(k)), amax[k]]
        pidk, midk, perk = ps["passer_id"].to_numpy()[k], ps["match_id"].to_numpy()[k], ps["period"].to_numpy()[k]
        tag = f"fov{fov:g}_T{T:g}_{cov}"
        base = dict(config=tag, fov=fov, T=T, coverage=cov, main=main, n_pass=len(k),
                    share_chosen_scanned=float(ch_scan.mean()),
                    share_nonchosen_scanned=float(sc[M[k] & ~np.eye(M.shape[1], dtype=bool)[cc]].mean()),
                    share_argmax_unscanned=float(U.mean()))
        # player sets within the subset
        pset = {}
        for q in (0.5, 0.25):
            ct = pd.crosstab(pidk, perk)
            pset[q] = set(ct.index[(ct.get(1, 0) >= nmin[q]) & (ct.get(2, 0) >= nmin[q])])
        units = [[np.flatnonzero((midk == m) & (pidk == p)) for p in np.unique(pidk[midk == m])] for m in MIDS]
        unit_pid = [[int(pidk[g[0]]) for g in gm] for gm in units]
        inpop, isext = pop[idx][k], ext[idx][k]
        absd_k = d["absd_pop"][idx][k]

        def stats_once(sel_groups):
            """sel_groups: list of (pass-index array, passer id). Returns dict of statistics."""
            ii = np.concatenate([g for g, _ in sel_groups])
            out = {}
            for nm, (f_, v_) in sc_.items():
                for rn, rv in (("P", Pc[k]), ("xpass", xp[k])):
                    a_, b_ = spear(f_[ii], rv[ii]), spear(v_[ii], rv[ii])
                    out[f"{nm}|pass|{rn}|rho_full"], out[f"{nm}|pass|{rn}|rho_vis"] = a_, b_
                    out[f"{nm}|pass|{rn}|dabs"] = abs(a_) - abs(b_)
                for q in (0.5, 0.25):
                    gs = [(g, p) for g, p in sel_groups if p in pset[q]]
                    if len(gs) < 3:
                        continue
                    mf = np.array([np.nanmean(f_[g]) for g, _ in gs])
                    mv = np.array([np.nanmean(v_[g]) for g, _ in gs])
                    for rn, rv in (("P", Pc[k]), ("xpass", xp[k])):
                        mr = np.array([np.nanmean(rv[g]) for g, _ in gs])
                        a_, b_ = spear(mf, mr), spear(mv, mr)
                        out[f"{nm}|player_q{q:g}|{rn}|rho_full"], out[f"{nm}|player_q{q:g}|{rn}|rho_vis"] = a_, b_
                        out[f"{nm}|player_q{q:g}|{rn}|dabs"] = abs(a_) - abs(b_)
                    out[f"{nm}|player_q{q:g}|rank_rho_full_vis"] = spear(mf, mv)
            # Q2
            e_, r_ = ii[isext[ii]], ii[inpop[ii] & ~isext[ii]]
            if len(e_) and len(r_):
                out["Q2|U_extreme"], out["Q2|U_rest"] = U[e_].mean(), U[r_].mean()
                out["Q2|diff"] = U[e_].mean() - U[r_].mean()
                for st in ("A", "B"):
                    es = e_[strat[idx][k][e_] == st]
                    out[f"Q2|diff_{st}"] = U[es].mean() - U[r_].mean() if len(es) else np.nan
                # POST-HOC (written after the pretest showed only ~6 extreme passes): U vs continuous |delta|
                pp_ = ii[inpop[ii]]
                out["Q2posthoc|rho_U_absdelta"] = spear(U[pp_].astype(float), absd_k[pp_])
                ab = ii[(strat[idx][k][ii] != "") & inpop[ii]]
                rest_ = ii[(strat[idx][k][ii] == "") & inpop[ii]]
                out["Q2posthoc|diff_AB_vs_concordant"] = U[ab].mean() - U[rest_].mean()
            # chosen-unscanned dropped (sensitivity of the flag rule), primary only
            jj = ii[ch_scan[ii]]
            for nm, (f_, v_) in sc_.items():
                out[f"{nm}|pass|P|dabs_drop_unscanned_chosen"] = abs(spear(f_[jj], Pc[k][jj])) - abs(spear(v_[jj], Pc[k][jj]))
            return out

        groups_all = [(g, p) for gm, pm in zip(units, unit_pid) for g, p in zip(gm, pm)]
        obs = stats_once(groups_all)
        n_ext = int(isext.sum())
        reps = []
        rng = np.random.default_rng([P.STEP5_V8_SEED.value, int(fov), int(T * 10), cov == "complete"])
        for b in range(B_):
            dr = []
            for gm, pm in zip(units, unit_pid):
                for u in rng.integers(0, len(gm), len(gm)):
                    dr.append((gm[u], pm[u]))
            reps.append(stats_once(dr))
        R = pd.DataFrame(reps)
        for key, v in obs.items():
            lo, hi = ci(R[key]) if key in R else (np.nan, np.nan)
            res.append(dict(base, stat=key, obs=v, ci_lo=lo, ci_hi=hi, boot="passer", n_ext=n_ext,
                            n_pset05=len(pset[0.5]), n_pset025=len(pset[0.25])))
        if main:
            # iid pass bootstrap sensitivity (v8.0 3)
            ri = [stats_once([(rng.integers(0, len(k), len(k)), -1)]) for _ in range(B_)]
            Ri = pd.DataFrame(ri)
            for key in [c for c in Ri.columns if "|pass|" in c or c.startswith("Q2")]:
                lo, hi = ci(Ri[key])
                res.append(dict(base, stat=key, obs=obs.get(key, np.nan), ci_lo=lo, ci_hi=hi, boot="pass_iid",
                                n_ext=n_ext))
            perpass = ps.iloc[k][KEYS + ["passer_id", "period"]].assign(
                D=Dfull[k], D_vis=Dv, O5=O5full[k], O5_vis=O5v, P_chosen=Pc[k], xpass=xp[k], chosen_scanned=ch_scan,
                argmax_unscanned=U, argmax_is_chosen=amax[k] == cc, n_options=M[k].sum(1), n_scanned=sc.sum(1),
                in_pop=inpop, extreme=isext, stratum=strat[idx][k])
            # rank moves (d)
            g = perpass.groupby("passer_id")
            pm = pd.DataFrame({"n": g.size(), "D": g["D"].mean(), "D_vis": g["D_vis"].mean(), "O5": g["O5"].mean(),
                               "O5_vis": g["O5_vis"].mean()})
            pm = pm[pm.index.isin(pset[0.5])]
            for s_ in ("D", "D_vis", "O5", "O5_vis"):
                pm[f"rank_{s_}"] = rankdata(-pm[s_].to_numpy())
            pm.to_csv(OUT / "step5_v8_rank_moves.csv")
            # V1b (v8.0 4b) at the main config
            v1rows = v1b(d, idx[k], TDs[k], pi[k], sc, M[k], cc, units, unit_pid, pset[0.5], B_)
            # Q2 sensitivity: ranks within the subset
            e2, _ = disagreement(Dfull[k], O5full[k], inpop)
            e_, r_ = np.flatnonzero(e2), np.flatnonzero(inpop & ~e2)
            res.append(dict(base, stat="Q2|diff_ranks_within_subset", obs=U[e_].mean() - U[r_].mean(),
                            ci_lo=np.nan, ci_hi=np.nan, boot="none", n_ext=len(e_)))
        log(f"{tag}: n {len(k)}, chosen scanned {base['share_chosen_scanned']:.3f}, extreme {n_ext}, "
            f"pset {len(pset[0.5])}/{len(pset[0.25])}")
    sfx = "_pretest" if pretest else ""
    pd.DataFrame(res).to_csv(OUT / f"step5_v8_results{sfx}.csv", index=False)
    pd.DataFrame(v1rows).to_csv(OUT / f"step5_v8_v1b{sfx}.csv", index=False)
    if perpass is not None:
        perpass.to_csv(OUT / f"step5_v8_perpass{sfx}.csv", index=False)
    pd.DataFrame([diag]).to_csv(OUT / f"step5_v8_scan_diag{sfx}.csv", index=False)
    log("done")


def v1b(d, gidx, TDk, pik, sc, Mk, cc, units, unit_pid, pset, B_):
    """v8.0 4b: synthetic agents with the v7.4 learned constants on the subset; D full vs vis on the same choices."""
    import step5_v7_battery as B
    cons = pd.read_csv(OUT / "step5_v74_constants.csv").set_index("name")["value"]
    g = {k: float(cons[f"STEP5_V7_LEARNED_gamma_{k}"]) for k in ("lo", "med", "hi")}
    sdl = float(cons["STEP5_V7_LEARNED_SD_logitP"])
    TN = ("main", "zone", "alt")
    b0 = {t: float(cons[f"STEP5_V7_LEARNED_beta0_{t}"]) for t in TN}
    sde = {t: float(cons[f"STEP5_V7_LEARNED_SD_EV_{t}"]) for t in TN}
    lt = d["ell"][gidx] / sdl
    et = {t: d["EV"][t][gidx] / sde[t] for t in TN}
    rr = np.arange(len(gidx))
    Sv = sc.copy()
    Sv[rr, cc] = True
    out = []
    for restr in (False, True):
        dd = dict(M=(Sv if restr else Mk), pi=pik)
        ag = {"a": (0.0, 0.0, None), "b": (0.0, g["lo"], None), "c": (0.0, g["hi"], None), "a'": (0.0, g["med"], None)}
        for t in TN:
            for gk in ("lo", "med", "hi"):
                ag[(t, gk)] = (b0[t], g[gk], t)
        pr = {k: B.agent_probs(dd, bv, gv, 0 if tt is None else et[tt], lt) for k, (bv, gv, tt) in ag.items()}
        pr["a2"] = pr["a"]
        for t in TN:
            pr[("m2", t)] = pr[(t, "med")]
        rng = np.random.default_rng([P.STEP5_V8_SEED.value, 7, int(restr)])
        reps = []
        for b in range(B_):
            dr = []
            for gm, pm in zip(units, unit_pid):
                for u in rng.integers(0, len(gm), len(gm)):
                    dr.append((gm[u], pm[u]))
            ii = np.concatenate([x for x, _ in dr])
            lab = np.concatenate([np.full(len(x), j) for j, (x, _) in enumerate(dr)])
            inps = np.array([p in pset for _, p in dr])[lab]
            row = {}
            for agg in ("pass", "player"):
                mS = {}
                for kk, p_ in pr.items():
                    c_ = B.draw(p_[ii], rng.random(len(ii)))
                    f_ = TDk[ii, c_]
                    v_ = vis_score(TDk[ii], pik[ii], sc[ii], c_)
                    if agg == "pass":
                        mS[kk] = (f_.mean(), v_.mean())
                    else:
                        L_, w_ = lab[inps], np.ones(inps.sum())
                        nn = np.bincount(L_, w_)
                        okp = nn > 0
                        mS[kk] = tuple(np.mean(np.bincount(L_, x[inps])[okp] / nn[okp]) for x in (f_, v_))
                for s_i, s_nm in ((0, "full"), (1, "vis")):
                    for t in TN:
                        dmed = mS[(t, "med")][s_i] - mS["a'"][s_i]
                        row[f"{agg}|{s_nm}|{t}|r0"] = (mS["b"][s_i] - mS["c"][s_i]) / dmed
                        row[f"{agg}|{s_nm}|{t}|r1"] = (mS[(t, "lo")][s_i] - mS[(t, "hi")][s_i]) / dmed
                        row[f"{agg}|{s_nm}|{t}|n0"] = abs(mS["a"][s_i] - mS["a2"][s_i]) / dmed
                        row[f"{agg}|{s_nm}|{t}|n1"] = abs(mS[(t, "med")][s_i] - mS[("m2", t)][s_i]) / dmed
                        row[f"{agg}|{s_nm}|{t}|dskill_med"] = dmed
                    row[f"{agg}|{s_nm}|bias"] = max(abs(row[f"{agg}|{s_nm}|{t}|{q}"]) for t in ("main", "zone")
                                                    for q in ("r0", "r1"))
                    row[f"{agg}|{s_nm}|null_bias"] = max(row[f"{agg}|{s_nm}|{t}|{q}"] for t in ("main", "zone")
                                                         for q in ("n0", "n1"))
                row[f"{agg}|d_full_minus_vis"] = row[f"{agg}|full|bias"] - row[f"{agg}|vis|bias"]
            reps.append(row)
        R = pd.DataFrame(reps)
        for c in R.columns:
            lo, hi = ci(R[c])
            out.append(dict(agents="restricted_to_S" if restr else "full_M", stat=c, median=float(np.nanmedian(R[c])),
                            ci_lo=lo, ci_hi=hi, null_q=float(np.nanquantile(R[c], CIL)) if "null" in c else np.nan,
                            P_vis_less=float(np.mean(R[c] > 0)) if c.endswith("d_full_minus_vis") else np.nan))
        log(f"V1b agents {'S' if restr else 'M'}: pass d(full-vis) median {np.nanmedian(R['pass|d_full_minus_vis']):.3f}")
    return out


# ============================================================================================ anim
def stage_anim():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge
    from mplsoccer import Pitch
    from PIL import Image
    from analytics_cup import loaders as L
    from analytics_cup.tracking import tracking_arrays
    import step5_animate as AN
    pp = pd.read_csv(OUT / "step5_v8_perpass.csv", dtype={"event_id": str})
    cand = pp[pp["argmax_unscanned"] & ~pp["argmax_is_chosen"]]
    rng = np.random.default_rng([P.STEP5_V8_SEED.value, 6])
    order = pd.concat([g.iloc[rng.permutation(len(g))] for _, g in
                       (("ext", cand[cand["extreme"]]), ("rest", cand[~cand["extreme"]]))])
    used, pick = set(), []
    for _, r in order.iterrows():
        pm = (int(r["passer_id"]), int(r["match_id"]))
        if pm not in used:
            used.add(pm)
            pick.append(r)
        if len(pick) == P.STEP5_V8_N_EXAMPLES.value:
            break
    EXDIR.mkdir(parents=True, exist_ok=True)
    sel = pd.DataFrame(pick)
    log(f"candidates {len(cand)} (extreme {int(cand['extreme'].sum())}); picked {len(sel)}")
    opt = pd.read_parquet(CACHE / "step5v5_option_outputs.parquet",
                          columns=KEYS + ["player_id", "is_option", "is_receiver", "EV_ev"])
    fovr = np.radians(FOV0)
    rows = []
    for ci_, r in enumerate(sel.itertuples(index=False)):
        mid, ev = int(r.match_id), str(r.event_id)
        cs = pd.DataFrame([{"match_id": mid, "event_id": ev}])
        cx = AN.pass_context(cs).merge(pd.read_parquet(CACHE / "step1c_passes.parquet",
                                                       columns=KEYS + ["pass_outcome"]).merge(cs, on=KEYS), on=KEYS).iloc[0]
        o = opt[(opt.match_id == mid) & (opt.event_id == ev) & (opt.is_option | opt.is_receiver)]
        best = int(o.loc[o["EV_ev"].idxmax(), "player_id"])
        rec = int(o.loc[o["is_receiver"], "player_id"].iloc[0])
        ta = tracking_arrays(mid)
        m = L.load_match(mid)
        num = L.players_table(m).set_index("player_id")["number"].to_dict()
        gt = pd.read_parquet(DER / f"orient_oof_{mid}.parquet", columns=["frame", "player_id", "head_n"])
        passer = int(r.passer_id)
        hd = gt[gt.player_id == passer].set_index("frame")["head_n"]
        pc = ta.col(passer)
        team = int(ta.team_ids[pc])
        dec = int(cx["dec_frame"])
        s = float(ta.attack_sign[(team, int(ta.period[dec]))])
        release = max(int(cx["frame_end"]) if np.isfinite(cx["frame_end"]) else dec, dec)
        succ = cx["pass_outcome"] == "successful"
        end_ev = cx["rec_frame"] if succ and np.isfinite(cx["rec_frame"]) else cx["n1_frame"]
        end_ev = int(min(end_ev if np.isfinite(end_ev) else release + 60, release + P.STEP5_V76_MAX_FLIGHT_S.value * FPS))
        fr = np.arange(int(dec - max(P.STEP5_V76_ANIM_PRE_S.value, T0S) * FPS),
                       int(end_ev + P.STEP5_V76_ANIM_POST_S.value * FPS) + 1)
        fr = fr[(fr >= 0) & (fr < len(ta.frame))]
        fr = fr[ta.period[fr] == ta.period[dec]]
        res = (f"pase completado: lo recibe #{num.get(rec, '?')}" if succ else "pase no completado")
        pitch = Pitch(pitch_type="skillcorner", pitch_length=m["pitch_length"], pitch_width=m["pitch_width"],
                      pitch_color="white", line_color="#9a9a9a", line_zorder=1)
        fig, ax = pitch.draw(figsize=(8.6, 6.0))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.08)
        fig.suptitle(f"v8 ejemplo {ci_ + 1} · pasador #{num.get(passer, '?')} · cono = cabeza ±{FOV0:g}° · "
                     f"★ = mejor EV (no escaneada) · ◆ = elegida", fontsize=9.5)
        imgs, durs, dyn = [], [], []
        pcols = np.flatnonzero(ta.present[dec]) if hasattr(ta, "present") else np.arange(len(ta.player_ids))
        for fi in fr:
            for a in dyn:
                a.remove()
            dyn = []
            for cc_ in pcols:
                xy = ta.xy[fi, cc_] * s
                if not np.isfinite(xy).all():
                    continue
                pid = int(ta.player_ids[cc_])
                col = "#0072B2" if ta.team_ids[cc_] == team else "#D55E00"
                mk, sz, ec, lw = "o", 150, "black", 0.8
                if pid == passer:
                    lw = 2.8
                elif pid == best:
                    mk, sz, ec, lw = "*", 420, "#009E73", 1.8
                elif pid == rec:
                    mk, sz, ec, lw = "D", 170, "black", 2.0
                dyn.append(ax.scatter([xy[0]], [xy[1]], s=sz, marker=mk, facecolor=col, edgecolor=ec, linewidth=lw,
                                      zorder=8))
                dyn.append(ax.text(xy[0], xy[1], str(num.get(pid, "?")), fontsize=6, ha="center", va="center",
                                   zorder=9, color="white", fontweight="bold"))
            pxy = ta.xy[fi, pc] * s
            h = hd.get(fi, np.nan)
            inwin = dec - T0S * FPS <= fi <= dec
            if np.isfinite(h) and np.isfinite(pxy).all():
                deg = np.degrees(h)
                dyn.append(ax.add_patch(Wedge(pxy, 25, deg - FOV0, deg + FOV0, color="#7a5cc4" if inwin else "#bbbbbb",
                                              alpha=0.22, zorder=5)))
                dyn += ax.plot([pxy[0], pxy[0] + 8 * np.cos(h)], [pxy[1], pxy[1] + 8 * np.sin(h)], color="#4b2c99",
                               lw=2, zorder=7)
            bxy = ta.ball[fi] * np.array([s, s, 1.0])
            if np.isfinite(bxy[0]):
                dyn.append(ax.scatter([bxy[0]], [bxy[1]], s=60, color="#FFD400", edgecolor="black", zorder=10))
            ph = ("DECISIÓN (pausa)" if fi == dec else "antes del pase" if fi < release else
                  "balón en vuelo" if fi <= end_ev else "después")
            pose = "con pose" if np.isfinite(h) else "SIN pose"
            win = f" · ventana de escaneo ({T0S:g} s)" if inwin else ""
            dyn.append(ax.text(0.01, 0.995, f"t = {(fi - dec) / FPS:+.1f} s · {ph} · cabeza {pose}{win}",
                               transform=ax.transAxes, fontsize=8, va="top", ha="left", zorder=13,
                               bbox=dict(fc="white", ec="#888888", alpha=0.85, boxstyle="round,pad=0.2")))
            foot = (f"Qué pasó: {res}" if fi > end_ev else "azul = equipo del pasador · naranja = rival · "
                    "cono morado = campo visual de la cabeza dentro de la ventana; gris = fuera de ella")
            dyn.append(ax.text(0.5, -0.02, foot, transform=ax.transAxes, fontsize=7.5, va="top", ha="center"))
            fig.canvas.draw()
            im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
            imgs.append(im.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
            durs.append(1000 // FPS * 2 + (int(P.STEP5_V76_FREEZE_S.value * 1000) if fi == dec else 0))
        plt.close(fig)
        fp = EXDIR / f"ej{ci_ + 1}_{mid}_{ev}.gif"
        imgs[0].save(fp, save_all=True, append_images=imgs[1:], duration=durs, loop=0, optimize=True, disposal=1)
        rows.append(dict(file=fp.name, match_id=mid, event_id=ev, passer_id=passer, extreme=bool(r.extreme),
                         chosen_scanned=bool(r.chosen_scanned), n_options=int(r.n_options), n_scanned=int(r.n_scanned),
                         best_ev_player=best, receiver=rec))
        log(f"{fp.name}: {len(imgs)} frames, {fp.stat().st_size / 1e6:.2f} MB")
        del ta
    pd.DataFrame(rows).to_csv(EXDIR / "cases.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("stats", "anim"), required=True)
    ap.add_argument("--B", type=int, default=P.STEP5_BOOT_B.value)
    ap.add_argument("--pretest", action="store_true")
    a = ap.parse_args()
    stage_stats(a.B, a.pretest) if a.stage == "stats" else stage_anim()
