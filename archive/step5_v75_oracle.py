"""Step 5 v7.5 -- POST-HOC (outputs/step5_gate.md, section v7.5, written AFTER the v7.4 results).

1. Oracle check of V2 (ii): the frozen v7.3 A1 rule applied to a score that is valid by construction (agents with known
   per-passer skill beta_k,t and a common appetite; score D_t on the EV the agent maximises), 3 truths x 3 appetites.
   Verdict per STEP5_V75_ORACLE_BROKEN_SHARE. Size control: "real" choices = one pi draw.
   Diagnostic: why the per-replicate rel_real of the battery differs from V4 (see rel_diagnostic()).
2. Corrected V2 (ii) (STEP5_V75_V2_RULE): Monte Carlo test at w = 1, T = rel*Var vs the STEP5_CI_LEVEL quantile of T
   under reference draws; sens (s1) BCa lower bound of T (V4 EngineJ rows) and (s2) CI level 0.90 / 0.99. Eligibility and
   the v7.3 A4 ranking are recomputed from the saved v7.4 replicates; both readings are written.
3. Paired V1b bias differences (common random numbers) from step5_v74_replicates.csv.

Every constant comes from params.py. Nothing of v7.4 is overwritten (outputs/step5_v75_*).
cmd:  python scripts\\step5_v75_oracle.py [--pretest] [--s1-o3]
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402
import step5_v7_battery as B  # noqa: E402  (load, agent_probs, draw, mean_agg, clogit, eb, specs: same code as v7.4)

G = B.G
OUT = B.OUT
CIL = P.STEP5_CI_LEVEL.value
SEED = P.STEP5_V7_SEED.value
T0 = time.perf_counter()


def log(m):
    print(f"[{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


def stream(*labels):
    """independent seeded stream per purpose (labels hashed), so the v7.4 main stream is never reused by accident."""
    return np.random.default_rng([SEED] + [zlib.crc32(str(x).encode()) for x in labels])


def rel_var(full, hh):
    """identical to the battery's rel_var (v7.3 A1): SB split-half (Pearson) on passers with both halves, and the
    across-passer variance of the full score on the same passers."""
    ok = np.isfinite(hh).all(1)
    return G.sb(np.corrcoef(hh[ok, 0], hh[ok, 1])[0, 1]), np.nanvar(full[ok], ddof=1)


def main(pretest, s1_o3):
    R = P.STEP5_V7_PRETEST_REPS.value if pretest else P.STEP5_V7_REPS.value
    sfx = "_pretest" if pretest else ""
    d = B.load()
    n, M, ps, ci = d["n"], d["M"], d["ps"], d["ci"]
    rr = np.arange(n)
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    qn = P.STEP5_V7_NMIN_Q_MAIN.value
    nmin = {sp: float(cons[f"STEP5_LEARNED_NMIN_passer_{sp}_q{qn:g}"]) for sp in ("period", "oddeven")}
    pid, per = ps["passer_id"].to_numpy(), ps["period"].to_numpy()
    cnt = pd.crosstab(pid, per)
    pset = cnt.index[(cnt.get(1, 0) >= nmin["period"]) & (cnt.get(2, 0) >= nmin["period"])].to_numpy()
    pl = np.where(np.isin(pid, pset), np.searchsorted(pset, pid), -1)
    nP = len(pset)
    half = np.where(per == 1, 0.0, np.where(per == 2, 1.0, np.nan))
    mids = ps["match_id"].to_numpy()
    mu_ = np.unique(mids)
    mi = np.searchsorted(mu_, mids)
    w1 = np.ones(n)
    log(f"player set {nP}; R = {R}")

    # ---------------- learned agent ingredients (same procedures as the battery; checked against the v7.4 constants)
    c74 = pd.read_csv(OUT / "step5_v74_constants.csv").set_index("name")["value"]
    gam = {g: float(c74[f"STEP5_V7_LEARNED_gamma_{g}"]) for g in ("lo", "med", "hi")}
    lt = d["ell"] / B.pooled_sd(d["ell"], M)
    et = {t: d["EV"][t] / B.pooled_sd(d["EV"][t], M) for t in B.TN}
    off = np.log(np.where(M, d["pi"], 1.0))
    beta_pass, levels = {}, {}
    for t in B.TN:
        Z = np.stack([et[t], lt], 2)
        b, _, _ = B.clogit(Z, off, M, ci)
        bk, vk = np.full(nP, np.nan), np.full(nP, np.nan)
        for k in range(nP):
            m = pl == k
            bb, ss, ok = B.clogit(Z[m], off[m], M[m], ci[m], start=b)
            if ok and np.isfinite(ss[0]):
                bk[k], vk[k] = bb[0], ss[0] ** 2
        bt, tau2, mu = B.eb(bk, vk)
        saved = float(c74[f"STEP5_V7_LEARNED_beta_passer_{t}_tau2"])
        log(f"truth {t}: per-passer EB tau2 {tau2:.6g} (v7.4 {saved:.6g}); beta_k range [{np.nanmin(bt):.3f}; "
            f"{np.nanmax(bt):.3f}]; {int(np.isnan(bt).sum())} non-converged passers get the EB mean {mu:.3f}")
        assert abs(tau2 - saved) < 1e-9 * max(1, saved), "per-passer EB fit does not reproduce v7.4"
        bt = np.where(np.isfinite(bt), bt, mu)
        beta_pass[t] = np.where(pl >= 0, bt[np.maximum(pl, 0)], b[0])[:, None]  # outside the set: not aggregated
        levels[t] = 2 + int(np.nanmin(bt) > 0) + 1  # (for the battery stream size: lo, hi present)

    # oracle score per truth: D_t = EV_t,c - E_pi EV_t (centred on pi), table lookup like D
    Dt = {t: np.where(M, d["EV"][t] - (d["pi"] * d["EV"][t]).sum(1, keepdims=True), np.nan) for t in B.TN}

    # ================================================================ 1a. oracle under the frozen v7.3 A1 rule
    def v2ii_original(tab, c_real, rng):
        dA, relR, rvR, rvP = (np.empty(R) for _ in range(4))
        for r in range(R):
            w = np.bincount(rng.choice(len(mu_), len(mu_)), minlength=len(mu_))[mi].astype(float)
            a1 = B.draw(d["pi"], rng.random(n))
            rR, vR = rel_var(*B.mean_agg(tab[rr, c_real], w, pl, half, nP))
            rP, vP = rel_var(*B.mean_agg(tab[rr, a1], w, pl, half, nP))
            dA[r], relR[r], rvR[r], rvP[r] = rP * vP - rR * vR, rR, rR * vR, rP * vP
        up = float(np.nanquantile(dA, CIL))
        return dict(dA_upper=up, V2ii_original_pass=up < 0, rel_real_median=np.nanmedian(relR),
                    rel_real_lo=np.nanquantile(relR, (1 - CIL) / 2), relvar_real_median=np.nanmedian(rvR),
                    relvar_placebo_q=np.nanquantile(rvP, CIL), share_of_medians=np.nanmedian(rvP) / np.nanmedian(rvR))

    t1 = time.perf_counter()
    orc, oracle_choice = [], {}
    for t in B.TN:
        for g in ("lo", "med", "hi"):
            rs = stream("v75_oracle", t, g)
            c_or = B.draw(B.agent_probs(d, beta_pass[t], gam[g], et[t], lt), rs.random(n))
            oracle_choice[(t, g)] = c_or
            orc.append({"config": f"{t}|{g}", "truth": t, "gamma": g, **v2ii_original(Dt[t], c_or, rs)})
            log(f"oracle {t}|{g}: {orc[-1]}")
    rs = stream("v75_size_control")
    c_size = B.draw(d["pi"], rs.random(n))
    size_row = {"config": "size_control|pi", "truth": "main", "gamma": "none", **v2ii_original(Dt["main"], c_size, rs)}
    log(f"size control: {size_row}")
    log(f"oracle original rule: {time.perf_counter() - t1:.1f} s")
    od = pd.DataFrame(orc)
    fail_share = float((~od["V2ii_original_pass"]).mean())
    th = P.STEP5_V75_ORACLE_BROKEN_SHARE.value
    verdict = {"main (share >= %g)" % th: fail_share >= th, "sens any failure": fail_share > 0,
               "sens all fail": fail_share == 1}
    log(f"oracle fail share {fail_share:.3f} -> V2 (ii) mis-designed: {verdict}")

    # ================================================================ 1b. why the per-replicate rel_real differs from V4
    # The battery's rel_real (v7.4 column D|rel_real) is the SB split-half reliability of D on the FIXED 111-passer set,
    # recomputed under each match-bootstrap weight vector w and summarised by raw percentiles. A passer stays in the set
    # whenever both halves have ANY positive weight (mean_agg), so passers whose bootstrap half rests on 1-2 duplicated
    # matches enter with very noisy half means. V4 instead (i) recomputes the player set per bootstrap row with the
    # validity rule weighted half count >= n_min over ALL passers (Engine.scores) and (ii) reports BCa, whose z0 corrects
    # the median bias of the bootstrap distribution of a reliability. Below, on the battery's own weights (stream
    # reproduced exactly and checked against the saved D|rel_real), the three versions are compared.
    t1 = time.perf_counter()
    rep74 = pd.read_csv(OUT / "step5_v74_replicates.csv", usecols=["rep", "D|rel_real"])
    nU_b = (4 + 3 * sum(levels[t] - 2 for t in B.TN)) + 3 * len(B.TN) + len(B.TN) + 1  # battery agents per replicate
    rngb = np.random.default_rng(SEED)
    pu_all = np.unique(pid)
    pa = np.searchsorted(pu_all, pid)
    okh = np.isfinite(half)
    Dpass = Dt["main"][rr, ci]
    diag = []
    for r in range(R):
        w = np.bincount(rngb.choice(len(mu_), len(mu_)), minlength=len(mu_))[mi].astype(float)
        rngb.random((nU_b, n))  # the battery's agent uniforms (consumed so the next w matches)
        f, h = B.mean_agg(Dpass, w, pl, half, nP)
        r_fixed, _ = rel_var(f, h)
        Nh = np.bincount(pl[okh & (pl >= 0)] * 2 + half[okh & (pl >= 0)].astype(int), w[okh & (pl >= 0)],
                         minlength=2 * nP).reshape(nP, 2)
        h_v = np.where((Nh >= nmin["period"]).all(1)[:, None], h, np.nan)
        r_fixed_nmin, _ = rel_var(f, h_v)
        fa, ha = B.mean_agg(Dpass, w, pa, half, len(pu_all))
        Na = np.bincount(pa[okh] * 2 + half[okh].astype(int), w[okh], minlength=2 * len(pu_all)).reshape(-1, 2)
        ha = np.where((Na >= nmin["period"]).all(1)[:, None], ha, np.nan)
        r_v4rule, _ = rel_var(fa, ha)
        diag.append({"rep": r, "rel_fixed_set": r_fixed, "rel_fixed_set_nmin": r_fixed_nmin, "rel_v4_rule": r_v4rule,
                     "n_v4_rule": int(np.isfinite(ha).all(1).sum())})
    diag = pd.DataFrame(diag)
    chk = np.nanmax(np.abs(diag["rel_fixed_set"].to_numpy() - rep74["D|rel_real"].to_numpy()[:R]))
    log(f"battery stream reproduced: max |rel_fixed_set - v7.4 D|rel_real| = {chk:.2e}")
    r_w1, _ = rel_var(*B.mean_agg(Dpass, w1, pl, half, nP))
    drow = {"rel_w1_fixed_set": r_w1, "check_vs_v74": chk}
    for c_ in ("rel_fixed_set", "rel_fixed_set_nmin", "rel_v4_rule", "n_v4_rule"):
        x = diag[c_].to_numpy(float)
        drow.update({f"{c_}_median": np.nanmedian(x), f"{c_}_lo": np.nanquantile(x, (1 - CIL) / 2),
                     f"{c_}_hi": np.nanquantile(x, (1 + CIL) / 2)})
    log(f"rel diagnostic (D): {drow}  [{time.perf_counter() - t1:.1f} s]")

    # ================================================================ 2. corrected rule: Monte Carlo test at w = 1
    ctx = dict(pl=pl, nP=nP, half=half, pid=pid, nmin=nmin, out=OUT, tag="step5_v75", sfx=sfx, options=None)
    specs = B.baseline_specs(d) + B.option_specs(d, ctx)
    for t in B.TN:  # the oracle scores share the pi null
        specs.append(B.ScoreSpec(f"oracle_D_{t}", lambda d_, c, T=Dt[t]: T[rr, c], lambda d_: d_["pi"], "pi", "",
                                 "oracle"))
    S = {s.name: s for s in specs}
    refs = {s.ref_key: s.ref(d) for s in specs}

    def T_of(spec, c):
        r_, v_ = rel_var(*B.player_level(spec, d, c, w1, pl, half, nP))
        return r_ * v_

    Tobs = {sc: T_of(sp, ci) for sc, sp in S.items() if not sc.startswith("oracle")}
    for (t, g), c_or in oracle_choice.items():
        Tobs[f"oracle_D_{t}|{g}"] = T_of(S[f"oracle_D_{t}"], c_or)
    Tobs["size_control"] = T_of(S["oracle_D_main"], c_size)
    t1 = time.perf_counter()
    null = {sc: np.empty(R) for sc in S}
    rng_ref = {k: stream("v75_null_w1", k) for k in refs}
    tim = {}
    for r in range(R):
        for k, pr in refs.items():
            a = B.draw(pr, rng_ref[k].random(n))
            for sc, sp in S.items():
                if sp.ref_key == k:
                    t_ = time.perf_counter()
                    null[sc][r] = T_of(sp, a)
                    tim[sc] = tim.get(sc, 0.0) + time.perf_counter() - t_
        if r == 0:
            log(f"null replicate 1: {time.perf_counter() - t1:.1f} s; per score {tim}")
    log(f"w = 1 null: {time.perf_counter() - t1:.1f} s; per score {({k: round(v, 1) for k, v in tim.items()})}")
    pd.DataFrame(null).to_csv(OUT / f"step5_v75_null_w1{sfx}.csv", index=False)

    # (s1) BCa lower bound of T on the V4 EngineJ rows (period); table scores, O3 only with --s1-o3 (refit per row)
    t1 = time.perf_counter()
    eng = G.EngineJ(mids, pid)
    if pretest:
        eng.mult = np.vstack([eng.mult[:R + 1], eng.mult[P.STEP5_BOOT_B.value + 1:]])
    tab_sc = [sc for sc, sp in S.items() if sp.player_score is None and not sc.startswith("oracle")]
    df = ps.assign(player=pid, **{sc: S[sc].pass_score(d, ci) for sc in tab_sc})
    A = eng.agg(df, tab_sc, "period")[0]
    s1 = {}

    def bca_T(H1, H2, F):
        ok = np.isfinite(H1) & np.isfinite(H2)
        Tr = G.sb(G.rowcorr(H1, H2)) * np.nanvar(np.where(ok, F, np.nan), axis=1, ddof=1)
        if pretest:
            Bs = P.STEP5_BOOT_B.value
            Tr = np.concatenate([Tr[:R + 1], np.full(Bs - R, np.nan), Tr[R + 1:]])
        return G.bca(Tr)

    for sc in tab_sc:
        H1, H2, F = G.Engine.scores(A[sc], nmin["period"])
        s1[sc] = bca_T(H1, H2, F)
    for sc, sp in S.items():
        if sp.player_score is not None and s1_o3:
            emi = np.searchsorted(eng.mu, mids)
            unit = np.searchsorted(eng.pu, pid)
            hv = eng.halves(ps.assign(pl=unit), "period")
            okv = np.isfinite(hv)
            nb = eng.mult.shape[0]
            H1, H2, F = (np.full((nb, len(eng.pu)), np.nan) for _ in range(3))
            for bi in range(nb):
                wb = eng.mult[bi][emi]
                full, hh = sp.player_score(d, ci, wb, unit, hv, len(eng.pu))
                Nh = np.bincount(unit[okv] * 2 + hv[okv].astype(int), wb[okv], minlength=2 * len(eng.pu)).reshape(-1, 2)
                val = ((Nh >= nmin["period"]) & (Nh > 0)).all(1)
                H1[bi], H2[bi], F[bi] = np.where(val, hh[:, 0], np.nan), np.where(val, hh[:, 1], np.nan), full
            s1[sc] = bca_T(H1, H2, F)
    log(f"(s1) BCa of T: {time.perf_counter() - t1:.1f} s; {s1}")

    # ---------------- corrected V2 (ii) per score, eligibility and ranking (v7.3 A4 with V2 (ii) replaced)
    el = pd.read_csv(OUT / "step5_v74_eligibility.csv")
    rows = []
    for sc in Tobs:
        base = sc.split("|")[0] if sc.startswith("oracle") else ("oracle_D_main" if sc == "size_control" else sc)
        nl = null[base]
        row = {"score": sc, "T_obs": Tobs[sc], "null_median": np.nanmedian(nl), "p_mc": float(np.mean(nl >= Tobs[sc]))}
        for lv in (CIL, 0.90, 0.99):
            row[f"null_q{lv:g}"] = float(np.nanquantile(nl, lv))
            row[f"V2ii_corr_pass_cl{lv:g}"] = bool(Tobs[sc] > row[f"null_q{lv:g}"])
        if sc in s1:
            row.update(s1_T=s1[sc][0], s1_bca_lo=s1[sc][1], s1_bca_hi=s1[sc][2],
                       V2ii_s1_pass=bool(s1[sc][1] > row[f"null_q{CIL:g}"]))
        rows.append(row)
    corr = pd.DataFrame(rows)
    corr.to_csv(OUT / f"step5_v75_v2ii_corrected{sfx}.csv", index=False)
    log("corrected V2 (ii):\n" + corr.to_string(index=False))

    oracle_tab = pd.concat([od, pd.DataFrame([size_row])], ignore_index=True)
    oracle_tab["V2ii_corr_pass"] = [bool(corr.set_index("score").loc[
        f"oracle_D_{c.split('|')[0]}|{c.split('|')[1]}" if not c.startswith("size") else "size_control",
        f"V2ii_corr_pass_cl{CIL:g}"]) for c in oracle_tab["config"]]
    oracle_tab.to_csv(OUT / f"step5_v75_oracle{sfx}.csv", index=False)
    pd.DataFrame([{**drow, "oracle_fail_share": fail_share, **{f"verdict {k}": v for k, v in verdict.items()}}]).to_csv(
        OUT / f"step5_v75_diag{sfx}.csv", index=False)

    rep = pd.read_csv(OUT / "step5_v74_replicates.csv", usecols=lambda c: c.endswith("|bias"))
    cs = corr.set_index("score")
    out_el = []
    for _, e in el.iterrows():
        sc = e["score"]
        v2c = bool(cs.loc[sc, f"V2ii_corr_pass_cl{CIL:g}"])
        out_el.append({"score": sc, "option": e["option"], "role": e["role"],
                       "eligible_original": bool(e["eligible"]), "V2ii_original": bool(e["V2ii"]),
                       "V2ii_corrected": v2c, "V2ii_s1": cs.loc[sc].get("V2ii_s1_pass", np.nan),
                       "eligible_corrected": bool(e["V1a_usable"] and e["V2i"] and v2c and e["V4"]),
                       "bias_median": e["bias_median"]})
    el2 = pd.DataFrame(out_el)

    def ranking(eligible_col):
        pool = list(dict.fromkeys(["D"] + el2.loc[el2[eligible_col] & (el2["role"] == "rank"), "score"].tolist()))
        bm = rep[[f"{s}|bias" for s in pool]].to_numpy()
        pwin = {s: float(np.mean(np.argmin(bm, 1) == i)) for i, s in enumerate(pool)}
        lead = max(pwin, key=pwin.get)
        a_ = (1 - CIL) / 2
        rows_, tied = [], [lead]
        for s in pool:
            dd = rep[f"{lead}|bias"] - rep[f"{s}|bias"]
            lo, hi = np.quantile(dd, [a_, 1 - a_])
            rows_.append({"rule": eligible_col, "score": s, "P_win": pwin[s], "d_lead_lo": lo, "d_lead_hi": hi})
            if s != lead and lo <= 0 <= hi:
                tied.append(s)
        verdict_ = ("no new score (O0 leader or tied; v7.3 A4.4)" if "D" in tied else
                    f"winner {lead}" if len(tied) == 1 else f"tied set {tied} -> V4 tie-break (v7.3 A4.5)")
        log(f"ranking [{eligible_col}]: pool {pool}; leader {lead}; tied {tied}; {verdict_}")
        return rows_, verdict_

    rk, vd = [], {}
    for col in ("eligible_original", "eligible_corrected"):
        r_, vd[col] = ranking(col)
        rk += r_
    el2["verdict_original"], el2["verdict_corrected"] = vd["eligible_original"], vd["eligible_corrected"]
    el2.to_csv(OUT / f"step5_v75_eligibility{sfx}.csv", index=False)
    pd.DataFrame(rk).to_csv(OUT / f"step5_v75_ranking{sfx}.csv", index=False)
    log("eligibility:\n" + el2.to_string(index=False))

    # ================================================================ 3. paired V1b bias differences (CRN)
    pr_ = []
    for a, b in (("D", "O5"), ("D", "O1"), ("O3", "O5"), ("D", "O4"), ("D", "O3")):
        dd = (rep[f"{a}|bias"] - rep[f"{b}|bias"]).to_numpy()
        pr_.append({"pair": f"{a}-{b}", "median": np.median(dd), "lo": np.quantile(dd, (1 - CIL) / 2),
                    "hi": np.quantile(dd, (1 + CIL) / 2), f"P({b}<{a})": float(np.mean(dd > 0)),
                    "P_tie": float(np.mean(dd == 0))})
    pr_ = pd.DataFrame(pr_)
    pr_.to_csv(OUT / f"step5_v75_paired_bias{sfx}.csv", index=False)
    log("paired bias differences (v7.4 replicates, CRN):\n" + pr_.to_string(index=False))
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretest", action="store_true")
    ap.add_argument("--s1-o3", action="store_true", help="also the (s1) BCa of O3 (refit per EngineJ row; slow)")
    a = ap.parse_args()
    out_ = OUT / f"step5_v75_eligibility{'_pretest' if a.pretest else ''}.csv"
    assert not out_.exists(), f"{out_} exists (no overwrite)"
    main(a.pretest, a.s1_o3)
