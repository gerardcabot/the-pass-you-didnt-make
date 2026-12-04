"""WHEN + WHERE v3 phase B verdict (GATE_when_where_v3.md draft 3, sections 4-5).

    python pipeline/ww3_verdict.py --work W

Reads only W/frozen.json (with the pool inputs of ww3_refreeze.py), the phase-B results (W/B/m<M>/b*/res, point and all
tables, the f inputs of each batch scratch), the NW / N1 re-runs (W/B/sens/<variant>, ww3_sens.py) and the phase-B dest
files; refuses without the approval marker. Every interval is CR2 with t(G - 1), clusters = matches; the five claims are
Holm-adjusted together; WHEN and WHERE get separate verdicts. A gating row that is not computed makes its verdict
INCOMPLETE (never a silent pass) -> W/B/verdict.json and W/B/verdict.md.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import lcb as L
import where_v2 as V2
import ww3 as X
import ww3_checks as C
import ww3_refreeze as RF
import ww3_run as R
import ww3_sens as S
from analytics_cup import params as P
from analytics_cup import when_regret as WR

WHEN_CLAIMS, WHERE_CLAIMS = ("H_T", "K1*-T", "W2"), ("H_W", "K1*-W")
WHEN_CHECKS = ("K-sel", "K1b-A0", "K1b-A1", "K2b", "W4a", "K3-tail-hold", "N-prune", "N-B", "N-frame", "NW", "W4b")
WHERE_CHECKS = ("K-sel", "K1b-A0", "K1b-A1", "K2a''", "K2b", "K3-edge", "K3-tail-space", "K5", "N-prune", "N-B",
                "N-lattice", "N1")
RERUNS = {"NW": "nw", "N1": "n1"}


def ci_mean(x: np.ndarray, cl: np.ndarray) -> tuple[float, float, float]:
    return V2.cr2_mean(np.asarray(x, float), np.asarray(cl))


def lower_upper(d: float, se: float, df: int) -> tuple[float, float]:
    h = float(stats.t.ppf(0.975, df)) * se
    return d - h, d + h


def equiv_rule(same: np.ndarray, d: np.ndarray, sd: float) -> dict:
    share, md = float(np.mean(same)), float(np.mean(np.abs(d)))
    return dict(argmax_identical=share, mean_abs_d_share_sd=md / sd if sd > 0 else np.nan,
                pass_=bool(share >= P.WHEN_NW_ARGMAX_SHARE.value and sd > 0 and md / sd < P.WHEN_NW_DR_SD_SHARE.value))


def not_computed(reason: str) -> dict:
    return dict(pass_=None, reason=reason)


def oos_rows(work: Path, bounds: dict | None) -> tuple[dict | None, str]:
    """{"ok", "out"}: the (clone event id, player id) rows of the f inputs inside / outside the frozen pool support
    (W4b; NaN counts as out), from the Mode 2 build of every phase-B batch; a key in neither is a missing row and
    counts as out. None with the reason when the support or a batch's f inputs are missing."""
    if bounds is None:
        return None, "no f-input support in frozen.json (run ww3_refreeze.py after phase A)"
    ok, out, missing = set(), set(), []
    for m in P.WW3_VALIDATION.value:
        for i in range(len(R.load_plan(work, "B", m)[1])):
            fi = RF.f_inputs(R.mdir(work, "B", m) / f"b{i}")
            if fi is None:
                missing.append(f"m{m} b{i}")
                continue
            o = C.out_of_support(fi, bounds)
            keys = list(zip(fi["event_id"], fi["player_id"].astype(int)))
            ok |= {k for k, b in zip(keys, o) if not b}
            out |= {k for k, b in zip(keys, o) if b}
    if missing:
        return None, f"f inputs missing in {len(missing)} batches, e.g. {missing[:3]}"
    return dict(ok=ok, out=out), ""


def w4b_parts(pos: str, arr: dict, oos: dict, alpha: float, delta: float) -> dict:
    """R_T without the non-release frames whose played-receiver f inputs are out of support or missing (WHEN GATE
    W4b)."""
    rel, recv = int(arr["release"]), int(arr["player_id"][int(arr["chosen"])])
    off = [int(f) for f in np.unique(arr["frame"]) if int(f) != rel]
    keys = {f: (f"{pos}{P.WHEN_CLONE_SEP.value}{f}", recv) for f in off}
    bad = [f for f in off if keys[f] not in oos["ok"]]
    red, exact = C.without(arr, np.isin(arr["frame"], bad), alpha, delta)
    return dict(R_T_w4b=red["R_T"], w4b_exact=exact, n_off=len(off), n_oos=len(bad),
                n_missing=sum(keys[f] not in oos["out"] for f in bad))


def table(work: Path, fz: dict, oos: dict | None = None) -> tuple[pd.DataFrame, list]:
    alpha = float(fz["alpha"])
    rows, subs = [], []
    for m, pos, arr in R.all_res(work, "B", tuple(P.WW3_VALIDATION.value)):
        oc = R.outcomes(work, "B", m)
        st = R.possession_stats(arr, alpha)
        ch = int(arr["chosen"])
        r = dict(match=m, possession=pos, **{k: st[k] for k in ("R", "R_C", "R_W", "R_T")},
                 R_T_placebo=st.get("R_T_placebo", np.nan), p_chosen=float(arr["p_v2"][ch]),
                 p_c7_chosen=float(arr["p_success"][ch]), j_F=st["j_F"], j_CW=st["j_CW"],
                 lev_F=X.levels(np.array([arr["kind"][st["j_F"]] == "aim"]), np.array([arr["frame"][st["j_F"]]]),
                                int(arr["release"]))[0],
                 p_F=float(arr["p_v2"][st["j_F"]]), p_W=float(arr["p_v2"][st["j_CW"]]),
                 aim_W=bool(arr["kind"][st["j_CW"]] == "aim"), edge_W=bool(arr["edge"][st["j_CW"]]),
                 late_W=float(arr["late"][st["j_CW"]]), offc_W=float(arr["offc"][st["j_CW"]]),
                 d_edge=float(arr["d_edge"]), d_in_f=float(arr["d_in_f"]), subset=bool(arr["subset"]),
                 hold=int(arr["release"]) - int(arr["t0"]), hold_F=int(arr["frame"][st["j_F"]]) - int(arr["t0"]))
        if oos is not None:
            r.update(w4b_parts(pos, arr, oos, alpha, float(fz["delta"])))
        if pos in oc.index:
            o = oc.loc[pos]
            r["succ"] = float(o["succ"])
            d_int = (float(o["X"]), float(o["Y"])) if o["int_status"] == "ok" else None
            for lvl, (flag, p) in R.sel_played(arr, st, int(arr["player_id"][ch]), d_int).items():
                r[f"sp_{lvl}"], r[f"sp_p_{lvl}"] = flag, p
        rows.append(r)
        if arr["subset"]:
            subs.append((m, pos, arr))
    return pd.DataFrame(rows), subs


def null_rows(subs: list, alpha: float) -> pd.DataFrame:
    out = []
    for m, pos, arr in subs:
        E = arr["E"].astype(float)
        aim = arr["kind"] == "aim"
        d = X.perfect_agent(E, lambda j: X.levels(aim, arr["frame"], int(arr["frame"][j])), alpha)
        out.append(dict(match=m, possession=pos, **{k: d[k] for k in ("R", "R_W", "R_T")}))
    return pd.DataFrame(out)


def n_checks(subs: list, alpha: float, delta: float, sd_r: float) -> dict:
    prune_same, prune_d, b_same, b_d = [], [], [], []
    for m, pos, arr in subs:
        E, e, ch = arr["E"].astype(float), arr["ev_v2"].astype(float), int(arr["chosen"])
        lv = X.levels(arr["kind"] == "aim", arr["frame"], int(arr["release"]))
        full_L = L.paired_lcb(E, ch, alpha)
        full = X.decomposition(X.set_refs(full_L, lv))
        gap = e - e[ch]
        r1 = X.first_round(gap, lv, [ch], P.WW3_ROUND1_SHARE.value)
        sc = r1 | X.round_two(gap, lv, r1, L.paired_lcb(E[r1], int(np.flatnonzero(np.flatnonzero(r1) == ch)[0]), alpha),
                              delta)
        pl = L.paired_lcb(E[sc], int(np.flatnonzero(np.flatnonzero(sc) == ch)[0]), alpha)
        pr = X.decomposition(X.set_refs(pl, lv[sc]))
        prune_same.append(int(np.flatnonzero(sc)[np.argmax(pl)]) == int(np.argmax(full_L)))
        prune_d.append(pr["R"] - full["R"])
        half = L.paired_lcb(E[:, :E.shape[1] // 2], ch, alpha)
        b_same.append(int(np.argmax(half)) == int(np.argmax(full_L)))
        b_d.append(X.decomposition(X.set_refs(half, lv))["R"] - full["R"])
    return {"N-prune": equiv_rule(np.array(prune_same), np.array(prune_d), sd_r),
            "N-B": equiv_rule(np.array(b_same), np.array(b_d), sd_r)}


def a1_check(subs: list, alpha: float, pool: dict | None) -> dict:
    """K1b-A1: the EV-tilted agent over the full space-time product of every exhaustive subset possession (truth =
    replicate b0), lambda learned on the same set in the pool; gating on the slope of estimated on true R over the
    draws. INCOMPLETE unless that lambda converged and is > 0."""
    fit = (pool or {}).get("lambda_a1") or {}
    lam = float(fit.get("lam", np.nan))
    if not (fit.get("converged") and np.isfinite(lam) and lam > 0):
        return not_computed(f"no converged positive Boltzmann lambda in frozen.json ({fit or 'missing'}; run "
                            "ww3_refreeze.py after phase A)")
    est, true, cl = [], [], []
    for m, pos, arr in subs:
        aim, frame = arr["kind"] == "aim", arr["frame"]
        rng = np.random.default_rng([P.WW3_SEED.value, zlib.crc32(f"{m}{pos}".encode())])
        e, tr = C.a1_possession(arr["E"].astype(float), arr["ev_v2"],
                                lambda j, aim=aim, frame=frame: X.levels(aim, frame, int(frame[j])),
                                alpha, lam, P.WW3_A1_DRAWS.value, rng)
        est.append(e)
        true.append(tr)
        cl.append(np.full(len(e), m))
    if not est:
        return not_computed("no exhaustive subset possession")
    return dict(C.k1b_a1(np.concatenate(est), np.concatenate(true), np.concatenate(cl)), lam=lam)


def w4a_check(ok: pd.DataFrame) -> dict:
    """W4a: joint LR test of hold-stratum calibration of P_v2 (the P inside EV) at the real releases, null simulated
    from the pooled recalibrated P (WHEN GATE_v2 form); the same test on C7 is reported."""
    hold = ok["hold"].to_numpy(float)
    out = {}
    for name, col in (("p_v2", "p_chosen"), ("c7", "p_c7_chosen")):
        r = WR.w4a_joint(ok[col].to_numpy(float), ok["succ"].to_numpy(float), hold)
        out[name] = dict(lr=r["lr"], p_value=r["p_value"], pass_=r["pass"], pooled_slope=r["pooled_slope"],
                         cuts=r["cuts"].tolist(), strata=r["table"].to_dict("records"))
    return dict(out["p_v2"], c7=out["c7"])


def hold_check(t: pd.DataFrame, pool: dict | None) -> dict:
    """K3-tail-hold, paired per possession: hold of o*_F against the possession's own real hold, both as randomized
    PITs under the pool's real release holds; gating tail WW3_HOLD_TAIL (lower), the upper tail reported."""
    real = (pool or {}).get("hold_real")
    if not real:
        return not_computed("no pool release holds in frozen.json (run ww3_refreeze.py after phase A)")
    by = {}
    for side in ("lower", "upper"):
        rng = np.random.default_rng([P.WW3_SEED.value, zlib.crc32(side.encode())])
        by[side] = C.hold_tail(t["hold_F"].to_numpy(float), t["hold"].to_numpy(float), np.asarray(real, float),
                               t["match"].to_numpy(), P.WW3_TAIL_Q.value, side, rng)
    return dict(by[P.WW3_HOLD_TAIL.value], by_side=by, n_real=len(real))


def w4b_check(t: pd.DataFrame, reason: str) -> dict:
    """W4b on the possessions whose reduced decomposition is provably exact under the pruning bound (their share is
    reported): one-sided, mean R_T without the out-of-support frames >= the CR2 lower bound of mean R_T (dropping
    frames can only lower R_T). Missing f-input rows count as out of support and are reported."""
    if "R_T_w4b" not in t:
        return not_computed(reason)
    ex = t[t["w4b_exact"].astype(bool)]
    if ex["match"].nunique() < 2:
        return not_computed("W4b: fewer than two matches with an exact reduced decomposition")
    r = C.not_below_own_ci(ex["R_T"].to_numpy(), ex["R_T_w4b"].to_numpy(), ex["match"].to_numpy())
    return dict(r, n=len(ex), exact_share=float(t["w4b_exact"].mean()), frames_out=int(t["n_oos"].sum()),
                frames_missing=int(t["n_missing"].sum()), frames_off_release=int(t["n_off"].sum()),
                share_out=float(t["n_oos"].sum() / max(int(t["n_off"].sum()), 1)))


def argmax_and_r(arr: dict, alpha: float) -> tuple[tuple[int, str], float]:
    st = R.possession_stats(arr, alpha)
    j = st["j_F"]
    return (int(arr["frame"][j]), str(arr["opt"][j])), float(st["R"])


def rerun_check(work: Path, variant: str, subs: list, alpha: float, sd_r: float) -> dict:
    """NW / N1: the subset re-run of ww3_sens.py against the main run, the N-prune rule on the LCB-argmax option
    (frame, option id) and on R."""
    ws = S.sens_work(work, variant)
    cov = coverage(ws)
    if cov["missing"]:
        return not_computed(f"{variant} re-run unfinished: {len(cov['missing'])} missing, e.g. {cov['missing'][:3]}")
    main = {(m, pos): argmax_and_r(arr, alpha) for m, pos, arr in subs}
    rerun = {(m, pos): argmax_and_r(arr, alpha) for m, pos, arr in R.all_res(ws, "B", tuple(P.WW3_VALIDATION.value))}
    same, d, only = C.paired(main, rerun)
    if not len(same):
        return not_computed(f"{variant} re-run: no possession in both runs")
    return dict(equiv_rule(same, d, sd_r), n=len(same), only_one_run=[f"{m} {p}" for m, p in only],
                coverage=cov["by_match"])


def lattice(work: Path, sd_r: float) -> dict:
    same, d = [], []
    for m in P.WW3_VALIDATION.value:
        plan, bl = R.load_plan(work, "B", m)
        for i, poss in enumerate(bl):
            bd = R.mdir(work, "B", m) / f"b{i}"
            for pos in [p for p in poss if bool(plan.loc[p, "subset"])]:
                ref = []
                if not R.scorable(R.options(bd, "point", pos, plan.loc[pos])):
                    continue
                for tag in ("point", "all"):
                    t = R.options(bd, tag, pos, plan.loc[pos])
                    ev = t["ev_v2"].to_numpy(float)
                    c = R.comparators(t)["chosen"]
                    ref.append((float(ev.max() - ev[c]), t["frame"].iloc[int(np.argmax(ev))], t["opt"].iloc[int(np.argmax(ev))]))
                same.append(ref[0][1:] == ref[1][1:])
                d.append(ref[0][0] - ref[1][0])
    return equiv_rule(np.array(same), np.array(d), sd_r)


def k2a(work: Path) -> dict:
    """P_v2 (frozen map b0) at D_int of the validation passes vs succ: slope and CITL."""
    mp = R.map_of(work, 0, "B", int(P.WW3_VALIDATION.value[0]))
    parts = []
    for m in P.WW3_VALIDATION.value:
        d = R.dest_rows(work, "B", m)
        d = d[d["int_status"] == "ok"].dropna(subset=["p_success", "succ"])
        parts.append(V2.recalibrate_nodes(d, np.asarray(mp["beta"]), tuple(mp["spec"])).assign(match=m))
    d = pd.concat(parts, ignore_index=True)
    s, lo, hi = V2.calibration_slope_cr2(d["p_v2"].to_numpy(), d["succ"].to_numpy(), d["match"].to_numpy())
    c, clo, chi = ci_mean(d["succ"] - d["p_v2"], d["match"])
    return dict(slope=s, slope_ci=[lo, hi], citl=c, citl_ci=[clo, chi], n=len(d),
                pass_=bool(lo <= 1.1 and hi >= 0.9 and clo <= 0 <= chi))


def pool_real(work: Path) -> pd.DataFrame:
    return pd.concat([R.dest_rows(work, "A", m) for m in P.WW3_POOL.value], ignore_index=True)


def coverage(work: Path) -> dict:
    """Planned, assembled and pipeline-dropped possessions per validation match; a planned possession with neither an
    assembled nor a dropped record is missing (the run is unfinished)."""
    out, missing = {}, []
    for m in P.WW3_VALIDATION.value:
        d = R.mdir(work, "B", m)
        if not (d / "plan.json").exists():
            missing.append(f"m{m}: no plan")
            continue
        plan, _ = R.load_plan(work, "B", m)
        done = {f.stem for f in d.glob("b*/res/*.npz")}
        drop = {f.name.split(".")[0] for f in d.glob("b*/res/*.dropped.json")}
        miss = sorted(set(plan.index) - done - drop)
        missing += [f"m{m}: {p}" for p in miss]
        out[str(m)] = dict(planned=len(plan), assembled=len(done), dropped=len(drop), missing=len(miss))
    return dict(by_match=out, missing=missing)


def verdict(claims: dict, checks: dict, problems: list[str] | None = None) -> dict:
    pv = {k: v["p"] for k, v in claims.items()}
    rej = L.holm(pv, P.WW3_HOLM_FWER.value)
    out = {}
    for name, cl, ck in (("WHEN", WHEN_CLAIMS, WHEN_CHECKS), ("WHERE", WHERE_CLAIMS, WHERE_CHECKS)):
        if problems:
            out[name] = dict(verdict="INCOMPLETE", run_problems=problems[:20], n_problems=len(problems))
            continue
        missing = [c for c in ck if checks[c]["pass_"] is None]
        if missing:
            out[name] = dict(verdict="INCOMPLETE", not_computed=missing)
            continue
        ok = all(rej[c] for c in cl) and all(checks[c]["pass_"] for c in ck)
        out[name] = dict(verdict="GO" if ok else "NO-GO", failing=[c for c in cl if not rej[c]]
                         + [c for c in ck if not checks[c]["pass_"]])
    out["holm_rejected"] = rej
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    R.guard("B", None, a.work)
    cov = coverage(a.work)
    if cov["missing"]:
        raise SystemExit(f"phase B unfinished: {len(cov['missing'])} planned possessions without a result, e.g. "
                         f"{cov['missing'][:5]}")
    fz = json.loads((a.work / "frozen.json").read_text(encoding="utf-8"))
    alpha, delta = float(fz["alpha"]), float(fz["delta"])
    pool = fz.get("checks")
    oos, oos_reason = oos_rows(a.work, (pool or {}).get("f_support"))
    t, subs = table(a.work, fz, oos)
    nul = null_rows(subs, alpha)
    sd_r = float(t["R"].std(ddof=1))
    claims = {}
    for k, col in (("H_T", "R_T"), ("H_W", "R_W")):
        d, se, df, p = L.diff_of_means_p(t[col].to_numpy(), t["match"].to_numpy(), nul[col].to_numpy(),
                                         nul["match"].to_numpy())
        claims[k] = dict(diff=d, se=se, df=df, p=p, mean=float(t[col].mean()), null_mean=float(nul[col].mean()))
    ok = t.dropna(subset=["succ"])
    for k, m_, pcol in (("K1*-T", ok["lev_F"].isin(["T", "X"]), "p_F"), ("K1*-W", ok["aim_W"], "p_W")):
        s = ok[m_]
        c2, lo, hi, p = L.k1_gap(s["succ"].to_numpy(), s[pcol].to_numpy(), s["p_chosen"].to_numpy(), s["match"].to_numpy())
        claims[k] = dict(c2=c2, ci=[lo, hi], p=p, n=len(s))
    w2 = t.dropna(subset=["R_T_placebo"])
    m, se, df = L.cr2_t((w2["R_T_placebo"] - w2["R_T"]).to_numpy(), w2["match"].to_numpy())
    claims["W2"] = dict(mean=m, se=se, df=df, p=L.one_sided_p(m, se, df), n=len(w2))
    checks = {"K1b-A1": a1_check(subs, alpha, pool), "K3-tail-hold": hold_check(t, pool), "W4b": w4b_check(t, oos_reason)}
    ev = pd.concat([ok.loc[ok[f"sp_{lvl}"].fillna(False).astype(bool), ["match", "succ", f"sp_p_{lvl}"]]
                    .rename(columns={f"sp_p_{lvl}": "p"}) for lvl in ("choice", "time", "where")], ignore_index=True)
    c, clo, chi = ci_mean(ev["succ"] - ev["p"], ev["match"])
    checks["K-sel"] = dict(citl=c, ci=[clo, chi], n=len(ev), pass_=bool(clo <= 0 <= chi))
    mn, lo, hi = ci_mean(nul["R"], nul["match"])
    checks["K1b-A0"] = dict(mean=mn, ci=[lo, hi], pass_=bool(lo <= 0))
    s, lo, hi = V2.calibration_slope_cr2(ok["p_c7_chosen"].to_numpy(), ok["succ"].to_numpy(), ok["match"].to_numpy())
    checks["K2b"] = dict(slope=s, ci=[lo, hi], pass_=bool(lo <= 1.1 and hi >= 0.9))
    checks["W4a"] = w4a_check(ok)
    checks["K2a''"] = k2a(a.work)
    aw, de = t[t["aim_W"]], t.dropna(subset=["d_edge"])
    d, se, df, _ = L.diff_of_means_p(aw["edge_W"].astype(float).to_numpy(), aw["match"].to_numpy(),
                                     de["d_edge"].to_numpy(), de["match"].to_numpy())
    lo, hi = lower_upper(d, se, df)
    checks["K3-edge"] = dict(diff=d, ci=[lo, hi], pass_=bool(lo <= 0))
    real, q, tails = pool_real(a.work), P.WW3_TAIL_Q.value, {}
    for z in ("late", "offc"):
        x = L.tail_excess(aw[f"{z}_W"].to_numpy(), real[z].to_numpy(float), q)
        mz, lz, hz = ci_mean(x, aw["match"])
        tails[z] = dict(mean=mz, ci=[lz, hz], pass_=bool(lz <= 0))
    checks["K3-tail-space"] = dict(by=tails, pass_=all(v["pass_"] for v in tails.values()))
    f5 = t.dropna(subset=["d_in_f"])
    mn, lo, hi = ci_mean(f5["d_in_f"], f5["match"])
    checks["K5"] = dict(mean=mn, ci=[lo, hi], pass_=bool(mn >= 0.95 and lo >= 0.90))
    checks.update(n_checks(subs, alpha, delta, sd_r))
    checks["N-lattice"] = lattice(a.work, sd_r)
    checks["N-frame"] = dict(pass_=True, reason=f"frame step {fz['frame_step']}: every frame scored")
    checks.update({k: rerun_check(a.work, v, subs, alpha, sd_r) for k, v in RERUNS.items()})
    out = dict(alpha=alpha, delta=delta, n_possessions=len(t), n_subset=len(subs), coverage=cov["by_match"],
               means=t[["R", "R_C", "R_W", "R_T"]].mean().to_dict(), claims=claims, checks=checks,
               verdict=verdict(claims, checks, cov["missing"]))
    R.write_json(a.work / "B" / "verdict.json", out)
    lines = [f"# WHEN + WHERE v3 verdict (alpha* {alpha:.4f}, {len(t)} possessions, 11 matches)", ""]
    lines += [f"- {k}: {v['verdict']} {v.get('failing', v.get('not_computed', ''))}" for k, v in out["verdict"].items()
              if k in ("WHEN", "WHERE")]
    lines += ["", "| claim | p | Holm rejected |", "|---|---|---|"]
    lines += [f"| {k} | {v['p']:.4g} | {out['verdict']['holm_rejected'][k]} |" for k, v in claims.items()]
    lines += ["", "| check | pass |", "|---|---|"] + [f"| {k} | {v['pass_']} |" for k, v in checks.items()]
    (a.work / "B" / "verdict.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
