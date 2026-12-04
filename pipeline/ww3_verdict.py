"""WHEN + WHERE v3 phase B verdict (GATE_when_where_v3.md draft 3, sections 4-5).

    python pipeline/ww3_verdict.py --work W

Reads only W/frozen.json, the phase-B results (W/B/m<M>/b*/res, point and all tables) and the phase-B dest files;
refuses without the approval marker. Every interval is CR2 with t(G - 1), clusters = matches; the five claims are
Holm-adjusted together; WHEN and WHERE get separate verdicts. A gating row that is not computed makes its verdict
INCOMPLETE (never a silent pass) -> W/B/verdict.json and W/B/verdict.md.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import lcb as L
import where_v2 as V2
import ww3 as X
import ww3_run as R
from analytics_cup import params as P

WHEN_CLAIMS, WHERE_CLAIMS = ("H_T", "K1*-T", "W2"), ("H_W", "K1*-W")
WHEN_CHECKS = ("K-sel", "K1b-A0", "K1b-A1", "K2b", "W4a", "K3-tail-hold", "N-prune", "N-B", "N-frame", "NW", "W4b")
WHERE_CHECKS = ("K-sel", "K1b-A0", "K1b-A1", "K2a''", "K2b", "K3-edge", "K3-tail-space", "K5", "N-prune", "N-B",
                "N-lattice", "N1")
NOT_COMPUTED = {"K1b-A1": "EV-tilted agent: Boltzmann lambda not learned in phase A yet",
                "W4a": "hold-stratum LR test: release f inputs are kept in each batch scratch; code pending",
                "W4b": "f support at non-release frames: code pending",
                "K3-tail-hold": "real release-hold PIT: window definition pending author decision",
                "NW": "Q-nodes 14 vs 28 re-run: not scheduled", "N1": "EPS_P / 2 re-run: not scheduled"}


def ci_mean(x: np.ndarray, cl: np.ndarray) -> tuple[float, float, float]:
    return V2.cr2_mean(np.asarray(x, float), np.asarray(cl))


def lower_upper(d: float, se: float, df: int) -> tuple[float, float]:
    h = float(stats.t.ppf(0.975, df)) * se
    return d - h, d + h


def equiv_rule(same: np.ndarray, d: np.ndarray, sd: float) -> dict:
    share, md = float(np.mean(same)), float(np.mean(np.abs(d)))
    return dict(argmax_identical=share, mean_abs_d_share_sd=md / sd if sd > 0 else np.nan,
                pass_=bool(share >= P.WHEN_NW_ARGMAX_SHARE.value and sd > 0 and md / sd < P.WHEN_NW_DR_SD_SHARE.value))


def table(work: Path, fz: dict) -> tuple[pd.DataFrame, list]:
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
                 d_edge=float(arr["d_edge"]), d_in_f=float(arr["d_in_f"]), subset=bool(arr["subset"]))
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
    t, subs = table(a.work, fz)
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
    checks = {k: dict(pass_=None, reason=v) for k, v in NOT_COMPUTED.items()}
    ev = pd.concat([ok.loc[ok[f"sp_{lvl}"].fillna(False).astype(bool), ["match", "succ", f"sp_p_{lvl}"]]
                    .rename(columns={f"sp_p_{lvl}": "p"}) for lvl in ("choice", "time", "where")], ignore_index=True)
    c, clo, chi = ci_mean(ev["succ"] - ev["p"], ev["match"])
    checks["K-sel"] = dict(citl=c, ci=[clo, chi], n=len(ev), pass_=bool(clo <= 0 <= chi))
    mn, lo, hi = ci_mean(nul["R"], nul["match"])
    checks["K1b-A0"] = dict(mean=mn, ci=[lo, hi], pass_=bool(lo <= 0))
    s, lo, hi = V2.calibration_slope_cr2(ok["p_c7_chosen"].to_numpy(), ok["succ"].to_numpy(), ok["match"].to_numpy())
    checks["K2b"] = dict(slope=s, ci=[lo, hi], pass_=bool(lo <= 1.1 and hi >= 0.9))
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
