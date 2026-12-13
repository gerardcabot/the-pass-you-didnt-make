"""WHEN + WHERE v3 phase B verdict (GATE_when_where_v3.md draft 4, sections 4-5, reference: section 4d).

    python pipeline/ww3_verdict.py --work W

Refuses unless the GATE approval marker holds and the rules of the verdict commit (section 4d) hold: clean tree, HEAD =
the verdict_commit of W/VERDICT_APPROVED.txt, and the diff from the frozen commit touches only the verdict allowlist.
Reads only W/frozen.json (with the pool inputs of ww3_refreeze.py), the phase-B results (W/B/m<M>/b*/res, point and all
tables, the f inputs of each batch scratch), the NW / N1 re-runs (W/B/sens/<variant>, ww3_sens.py) and the phase-B dest
files. Every interval is CR2 with t(G - 1), clusters = matches; the five claims are Holm-adjusted together; WHEN and
WHERE get separate verdicts. The verdict uses the AKM reference of section 4d (Ref_AKM, N-prune-AKM gating); the L_pair
verdict at alpha* is computed the same way and reported beside it, not gating. A gating row that is not computed makes
its verdict INCOMPLETE (never a silent pass) -> W/B/verdict.json and W/B/verdict.md.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import json
import zlib
from collections.abc import Iterator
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

REPO = Path(__file__).resolve().parents[1]
REFS = ("akm", "lpair")
WHEN_CLAIMS, WHERE_CLAIMS = ("H_T", "K1*-T", "W2"), ("H_W", "K1*-W")
WHEN_CHECKS = ("K-sel", "K1b-A0", "K1b-A1", "K2b", "W4a", "K3-tail-hold", "N-prune", "N-B", "N-frame", "NW", "W4b")
WHERE_CHECKS = ("K-sel", "K1b-A0", "K1b-A1", "K2a''", "K2b", "K3-edge", "K3-tail-space", "K5", "N-prune", "N-B",
                "N-lattice", "N1")
WHEN_CHECKS_AKM = WHEN_CHECKS[:7] + ("N-prune-AKM",) + WHEN_CHECKS[7:]
WHERE_CHECKS_AKM = WHERE_CHECKS[:9] + ("N-prune-AKM",) + WHERE_CHECKS[9:]
CHECK_LISTS = {"akm": (WHEN_CHECKS_AKM, WHERE_CHECKS_AKM), "lpair": (WHEN_CHECKS, WHERE_CHECKS)}
RERUNS = {"NW": "nw", "N1": "n1"}
DEVIATIONS = {
    "N-lattice": "computed on the point regret, not Ref_AKM: the every-node tables have no replicates",
    "N-prune-AKM": "bounds-equal share and mean |d Ref_AKM| over the (possession, set) pairs where a version has "
                   "truncation bounds (winner gap > 0, sigma > 0), as the pool emulation of 4d counted (22 of 24)",
    "simulated_c": "the reported simulated constant uses the scored rows of the set only (no replicates elsewhere)",
    "trunc_tol": "options with |1 - Sigma_kj / Sigma_jj| < WW3_AKM_TRUNC_TOL put no bound on the winner (dropped "
                 "from the truncation)",
    "tie_fallback": "a winner tied with the upper truncation bound (hi - g <= WW3_AKM_TIE_TOL) uses the projection "
                    "bound g - c sigma (the conditional law is degenerate there); counted per set. A tie with the "
                    "lower bound needs no change (the hybrid is the projection bound there); in both cases the "
                    "reported median-unbiased estimate is undefined (NaN, counted)",
    "unscored_winner": "an AKM winner (chosen or W2 placebo comparator) with a positive gap and no replicates is a run "
                       "problem: both verdicts INCOMPLETE (the 4d pruning argument needs delta >= 0)",
    "W4b": "possessions whose reduced-set winner was not scored are excluded (4d); the L_pair exactness filter of 4b "
           "is not applied",
}


def iter_res(work: Path, phase: str, matches: tuple[int, ...]) -> Iterator[tuple[int, str, dict]]:
    """The assembled possessions in the order of ww3_run.all_res, loaded one at a time (the verdict keeps only summary
    rows and the exhaustive subset arrays in memory)."""
    for m in matches:
        for f in sorted(R.mdir(work, phase, m).glob("b*/res/*.npz")):
            with np.load(f, allow_pickle=False) as z:
                arr = {k: z[k] for k in z.files}
            yield m, f.stem, arr


def report_header(n_possessions: int) -> str:
    return (f"# WHEN + WHERE v3 verdict, AKM reference (alpha_AKM {P.WW3_AKM_ALPHA.value}, {n_possessions} possessions, "
            f"{len(P.WW3_VALIDATION.value)} matches)")


def akm_settings() -> C.AkmSettings:
    return C.AkmSettings(P.WW3_AKM_ALPHA.value, P.WW3_AKM_BETA_SHARE.value, P.WW3_AKM_TRUNC_TOL.value,
                         P.WW3_AKM_BISECT_ITERS.value, P.WW3_AKM_TIE_TOL.value, P.WW3_AKM_MEDIAN_BRACKET_SD.value)


def stats_of(arr: dict, ref: str, alpha: float) -> dict:
    return C.akm_stats(arr, akm_settings()) if ref == "akm" else R.possession_stats(arr, alpha)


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


def mde(se: float, df: int) -> float:
    """Minimum detectable effect at WW3_AKM_MDE_POWER, two-sided at WW3_AKM_ALPHA, t(df) (section 1 form)."""
    return float((stats.t.ppf(1 - P.WW3_AKM_ALPHA.value / 2, df) + stats.t.ppf(P.WW3_AKM_MDE_POWER.value, df)) * se)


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


def w4b_frames(pos: str, arr: dict, oos: dict) -> tuple[list[int], list[int], int]:
    """Non-release frames, those whose played-receiver f inputs are out of support or missing, and how many missing."""
    rel, recv = int(arr["release"]), int(arr["player_id"][int(arr["chosen"])])
    off = [int(f) for f in np.unique(arr["frame"]) if int(f) != rel]
    keys = {f: (f"{pos}{P.WHEN_CLONE_SEP.value}{f}", recv) for f in off}
    bad = [f for f in off if keys[f] not in oos["ok"]]
    return off, bad, sum(keys[f] not in oos["out"] for f in bad)


def w4b_parts(pos: str, arr: dict, oos: dict, alpha: float, delta: float) -> dict:
    """R_T without the non-release frames whose played-receiver f inputs are out of support or missing (WHEN GATE
    W4b)."""
    off, bad, n_missing = w4b_frames(pos, arr, oos)
    red, exact = C.without(arr, np.isin(arr["frame"], bad), alpha, delta)
    return dict(R_T_w4b=red["R_T"], w4b_exact=exact, n_off=len(off), n_oos=len(bad), n_missing=n_missing)


def w4b_parts_akm(pos: str, arr: dict, oos: dict, full: dict) -> dict:
    """W4b under AKM (GATE 4d): R_T without the out-of-support frames by the same rule; w4b_ok is False when a
    reduced-set winner was not scored (excluded and counted); raised_<set>: the reduced Ref_AKM exceeds the full one."""
    off, bad, n_missing = w4b_frames(pos, arr, oos)
    red = C.akm_without(arr, np.isin(arr["frame"], bad), akm_settings())
    out = dict(R_T_w4b=red["R_T"], w4b_ok=red["ok"], n_off=len(off), n_oos=len(bad), n_missing=n_missing)
    out.update({f"raised_{k}": bool(red["ok"] and red["refs"][k] > full["refs"][k]) for k in C.CHAINS})
    return out


def ref_fields(arr: dict, st: dict) -> dict:
    jf, jw = int(st["j_F"]), int(st["j_CW"])
    return dict(**{k: st[k] for k in ("R", "R_C", "R_W", "R_T")}, R_T_placebo=st.get("R_T_placebo", np.nan),
                j_F=jf, j_CW=jw,
                lev_F=X.levels(np.array([arr["kind"][jf] == "aim"]), np.array([arr["frame"][jf]]), int(arr["release"]))[0],
                p_F=float(arr["p_v2"][jf]), p_W=float(arr["p_v2"][jw]), aim_W=bool(arr["kind"][jw] == "aim"),
                edge_W=bool(arr["edge"][jw]), late_W=float(arr["late"][jw]), offc_W=float(arr["offc"][jw]),
                hold_F=int(arr["frame"][jf]) - int(arr["t0"]))


def akm_fields(m: int, pos: str, arr: dict, st: dict) -> dict:
    """Per-set diagnostics of the AKM reference (reported): whether the running maximum changed the value, whether the
    truncation bounds exist, a zero-variance winner, K_S, the Bonferroni constant used and the simulated one (scored
    rows with non-zero variance, WW3_AKM_SIMS draws), the latter only on the sets where a constant is used."""
    out = {}
    for k, v in st["sets"].items():
        out.update({f"changed_{k}": st[f"changed_{k}"], f"bounds_{k}": v["bounds"], f"sigma0_{k}": v["sigma"] == 0,
                    f"K_{k}": v["K"], f"c_bonf_{k}": v["c"], f"c_sim_{k}": np.nan, f"tie_{k}": v["tie"], f"tie_lo_{k}": v["tie_lo"],
                    f"ref_{k}": st["refs"][k], f"med_{k}": np.nan if v["tie"] or v["tie_lo"] else max(0.0, v["median"]) if v["g"] > 0 else 0.0})
    used = [k for k, v in st["sets"].items() if v["bounds"]]
    if used:
        sc = np.asarray(arr["scored"], bool)
        E = np.asarray(arr["E"], float)
        ch = int(arr["chosen"])
        row = np.cumsum(sc) - 1
        lv = X.levels(np.asarray(arr["kind"]) == "aim", arr["frame"], int(arr["release"]))[sc]
        not_ch = np.arange(len(E)) != row[ch]
        mem = {k: np.isin(lv, X.MEMBERS[k]) & not_ch for k in used}
        rng = np.random.default_rng([P.WW3_SEED.value, zlib.crc32(f"{m}{pos}akm".encode())])
        sim = C.akm_simulated_c(E - E[row[ch]], mem, akm_settings().beta, P.WW3_AKM_SIMS.value, rng,
                                P.WW3_AKM_MAX_FLOATS.value)
        out.update({f"c_sim_{k}": v for k, v in sim.items()})
    return out


def table(work: Path, fz: dict, oos: dict | None = None) -> tuple[dict[str, pd.DataFrame], list, list[str]]:
    """One row per assembled validation possession for each reference (akm, lpair), the exhaustive subset, and the
    possessions whose AKM winner was not scored (a pruning-proof violation: a run problem)."""
    alpha = float(fz["alpha"])
    rows, subs, problems, outcomes = {r: [] for r in REFS}, [], [], {}
    for m, pos, arr in iter_res(work, "B", tuple(P.WW3_VALIDATION.value)):
        if m not in outcomes:
            outcomes[m] = R.outcomes(work, "B", m)
        oc = outcomes[m]
        ch = int(arr["chosen"])
        base = dict(match=m, possession=pos, p_chosen=float(arr["p_v2"][ch]), p_c7_chosen=float(arr["p_success"][ch]),
                    d_edge=float(arr["d_edge"]), d_in_f=float(arr["d_in_f"]), subset=bool(arr["subset"]),
                    hold=int(arr["release"]) - int(arr["t0"]))
        for ref in REFS:
            st = stats_of(arr, ref, alpha)
            if ref == "akm":
                bad = st["unscored"] + [f"placebo {k}" for k in st.get("placebo_unscored", [])]
                if bad:
                    problems.append(f"m{m} {pos}: AKM winner not scored in {bad}")
                if not st["ok"]:
                    continue
            r = dict(base, **ref_fields(arr, st))
            if ref == "akm":
                r.update(akm_fields(m, pos, arr, st))
            if oos is not None:
                r.update(w4b_parts_akm(pos, arr, oos, st) if ref == "akm"
                         else w4b_parts(pos, arr, oos, alpha, float(fz["delta"])))
            if pos in oc.index:
                o = oc.loc[pos]
                r["succ"] = float(o["succ"])
                d_int = (float(o["X"]), float(o["Y"])) if o["int_status"] == "ok" else None
                for lvl, (flag, p) in R.sel_played(arr, st, int(arr["player_id"][ch]), d_int).items():
                    r[f"sp_{lvl}"], r[f"sp_p_{lvl}"] = flag, p
            rows[ref].append(r)
        if arr["subset"]:
            subs.append((m, pos, arr))
    return {r: pd.DataFrame(v) for r, v in rows.items()}, subs, problems


def null_rows(subs: list, alpha: float, ref: str = "lpair") -> pd.DataFrame:
    out = []
    for m, pos, arr in subs:
        E = arr["E"].astype(float)
        aim = arr["kind"] == "aim"

        def level_of(j: int, aim: np.ndarray = aim, frame: np.ndarray = arr["frame"]) -> np.ndarray:
            return X.levels(aim, frame, int(frame[j]))

        d = C.akm_perfect_agent(E, level_of, akm_settings()) if ref == "akm" else X.perfect_agent(E, level_of, alpha)
        out.append(dict(match=m, possession=pos, **{k: d[k] for k in ("R", "R_W", "R_T")}))
    return pd.DataFrame(out, columns=["match", "possession", "R", "R_W", "R_T"])


def pruned_scored(E: np.ndarray, e: np.ndarray, ch: int, lv: np.ndarray, alpha: float, delta: float) -> np.ndarray:
    """The options the two pruning rounds of phase B score on an exhaustive possession (chosen comparator, alpha*,
    delta)."""
    gap = e - e[ch]
    r1 = X.first_round(gap, lv, [ch], P.WW3_ROUND1_SHARE.value)
    return r1 | X.round_two(gap, lv, r1, L.paired_lcb(E[r1], int(np.flatnonzero(np.flatnonzero(r1) == ch)[0]), alpha),
                            delta)


def phase_b_scored(arr: dict, alpha: float, delta: float) -> np.ndarray:
    """The options the phase-B rounds score on an exhaustive possession, as ww3_run.wanted does: round 1 keeps the
    chosen option and the W2 placebo, round 2 every option either comparator's bound does not exclude (alpha*,
    delta)."""
    E, e, ch = arr["E"].astype(float), arr["ev_v2"].astype(float), int(arr["chosen"])
    aim, frame = arr["kind"] == "aim", arr["frame"]
    cmp = [(int(arr["release"]), ch)]
    if int(arr["placebo"]) >= 0:
        cmp.append((int(arr["placebo_frame"]), int(arr["placebo"])))
    r1 = X.first_round(e - e[ch], X.levels(aim, frame, int(arr["release"])), [c for _, c in cmp],
                       P.WW3_ROUND1_SHARE.value)
    need = np.zeros(len(e), bool)
    for rf, c in cmp:
        cr = int(np.flatnonzero(np.flatnonzero(r1) == c)[0])
        need |= X.round_two(e - e[c], X.levels(aim, frame, rf), r1, L.paired_lcb(E[r1], cr, alpha), delta)
    return r1 | need


def n_checks(subs: list, alpha: float, delta: float, sd_r: float) -> dict:
    prune_same, prune_d, b_same, b_d = [], [], [], []
    for m, pos, arr in subs:
        E, e, ch = arr["E"].astype(float), arr["ev_v2"].astype(float), int(arr["chosen"])
        lv = X.levels(arr["kind"] == "aim", arr["frame"], int(arr["release"]))
        full_L = L.paired_lcb(E, ch, alpha)
        full = X.decomposition(X.set_refs(full_L, lv))
        sc = pruned_scored(E, e, ch, lv, alpha, delta)
        pl = L.paired_lcb(E[sc], int(np.flatnonzero(np.flatnonzero(sc) == ch)[0]), alpha)
        pr = X.decomposition(X.set_refs(pl, lv[sc]))
        prune_same.append(int(np.flatnonzero(sc)[np.argmax(pl)]) == int(np.argmax(full_L)))
        prune_d.append(pr["R"] - full["R"])
        half = L.paired_lcb(E[:, :E.shape[1] // 2], ch, alpha)
        b_same.append(int(np.argmax(half)) == int(np.argmax(full_L)))
        b_d.append(X.decomposition(X.set_refs(half, lv))["R"] - full["R"])
    return {"N-prune": equiv_rule(np.array(prune_same), np.array(prune_d), sd_r),
            "N-B": equiv_rule(np.array(b_same), np.array(b_d), sd_r)}


def bounds_equal(a: float, b: float, tol: float) -> bool:
    return bool(a == b or abs(a - b) <= tol)


def n_checks_akm(subs: list, alpha: float, delta: float, sd_r: float) -> dict:
    """N-prune, N-B and N-prune-AKM with Ref_AKM on the exhaustive subset (GATE 4d). The pruned set is the one the
    phase-B rounds score (phase_b_scored: both comparators, alpha*, delta). N-prune / N-B: the N-prune rule on o*_F
    and R. N-prune-AKM, per
    (possession, set) of step 7: truncation bounds (lo, hi) equal within WW3_AKM_PRUNE_TOL on >= WHEN_NW_ARGMAX_SHARE
    of the pairs AND mean |d Ref_AKM| < WHEN_NW_DR_SD_SHARE SD(R), both over the pairs where either version has
    bounds (winner gap > 0 and sigma > 0, which the two versions share: same winner, same replicates; a pair with
    bounds in one version only counts as unequal); the number of pairs without bounds, the mean |d Ref_AKM| over every
    pair and the mean |d R| per possession are reported."""
    s, tol = akm_settings(), P.WW3_AKM_PRUNE_TOL.value
    prune_same, prune_d, b_same, b_d, pairs, unscored = [], [], [], [], [], []
    for m, pos, arr in subs:
        E, e, ch = arr["E"].astype(float), arr["ev_v2"].astype(float), int(arr["chosen"])
        lv = X.levels(arr["kind"] == "aim", arr["frame"], int(arr["release"]))
        gap, D, every = e - e[ch], E - E[ch], np.ones(len(e), bool)
        full = C.akm_refs(gap, every, D, lv, ch, s)
        sc = phase_b_scored(arr, alpha, delta)
        pr = C.akm_refs(gap, sc, D[sc], lv, ch, s)
        half = C.akm_refs(gap, every, D[:, :D.shape[1] // 2], lv, ch, s)
        if not pr["ok"]:
            unscored.append(f"m{m} {pos}: {pr['unscored']}")
            continue
        prune_same.append(pr["j_F"] == full["j_F"])
        prune_d.append(pr["R"] - full["R"])
        b_same.append(half["j_F"] == full["j_F"])
        b_d.append(half["R"] - full["R"])
        for k in C.CHAINS:
            f, p = full["sets"][k], pr["sets"][k]
            pairs.append(dict(bounds=f["bounds"] or p["bounds"], bounds_differ=f["bounds"] != p["bounds"],
                              equal=bool(f["bounds"] and p["bounds"] and bounds_equal(f["lo"], p["lo"], tol)
                                         and bounds_equal(f["hi"], p["hi"], tol)),
                              d=pr["refs"][k] - full["refs"][k]))
    out = {"N-prune": equiv_rule(np.array(prune_same), np.array(prune_d), sd_r),
           "N-B": equiv_rule(np.array(b_same), np.array(b_d), sd_r)}
    pt = pd.DataFrame(pairs, columns=["bounds", "bounds_differ", "equal", "d"])
    wb = pt[pt["bounds"].astype(bool)]
    extra = dict(n_pairs=len(pt), n_pairs_with_bounds=len(wb), n_pairs_bounds_differ=int(pt["bounds_differ"].sum()),
                 winner_unscored=unscored,
                 mean_abs_dref_all_pairs_share_sd=float(pt["d"].abs().mean() / sd_r) if len(pt) and sd_r > 0 else np.nan,
                 mean_abs_dr_share_sd=float(np.mean(np.abs(prune_d)) / sd_r) if prune_d and sd_r > 0 else np.nan)
    if unscored:
        out["N-prune-AKM"] = dict(extra, pass_=False, reason="a pruned-set winner was not scored")
    elif not len(wb):
        out["N-prune-AKM"] = dict(extra, **not_computed("no (possession, set) pair with truncation bounds"))
    else:
        share, md = float(wb["equal"].mean()), float(wb["d"].abs().mean())
        out["N-prune-AKM"] = dict(extra, bounds_equal_share=share, mean_abs_dref_share_sd=md / sd_r if sd_r > 0 else np.nan,
                                  pass_=bool(share >= P.WHEN_NW_ARGMAX_SHARE.value and sd_r > 0
                                             and md / sd_r < P.WHEN_NW_DR_SD_SHARE.value))
    return out


def a1_check(subs: list, alpha: float, pool: dict | None, ref: str = "lpair") -> dict:
    """K1b-A1: the EV-tilted agent over the full space-time product of every exhaustive subset possession (truth =
    replicate b0), lambda learned on the same set in the pool; gating on the slope of estimated on true R over the
    draws. INCOMPLETE unless that lambda converged and is > 0. Under AKM the estimate is b1 with the covariance of
    b2..bB (GATE 4d step 9)."""
    fit = (pool or {}).get("lambda_a1") or {}
    lam = float(fit.get("lam", np.nan))
    if not (fit.get("converged") and np.isfinite(lam) and lam > 0):
        return not_computed(f"no converged positive Boltzmann lambda in frozen.json ({fit or 'missing'}; run "
                            "ww3_refreeze.py after phase A)")
    est, true, cl = [], [], []
    for m, pos, arr in subs:
        aim, frame = arr["kind"] == "aim", arr["frame"]
        rng = np.random.default_rng([P.WW3_SEED.value, zlib.crc32(f"{m}{pos}".encode())])

        def level_of(j: int, aim: np.ndarray = aim, frame: np.ndarray = frame) -> np.ndarray:
            return X.levels(aim, frame, int(frame[j]))

        if ref == "akm":
            e, tr = C.akm_a1_possession(arr["E"].astype(float), arr["ev_v2"], level_of, akm_settings(), lam,
                                        P.WW3_A1_DRAWS.value, rng)
        else:
            e, tr = C.a1_possession(arr["E"].astype(float), arr["ev_v2"], level_of, alpha, lam, P.WW3_A1_DRAWS.value,
                                    rng)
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


def w4b_check_akm(t: pd.DataFrame, reason: str) -> dict:
    """W4b under AKM (GATE 4d): the same pass rule (mean reduced R_T >= the CR2 lower bound of mean R_T, same
    possessions), without the one-sided guarantee; possessions whose reduced-set winner was not scored are excluded and
    counted; the possessions whose reduced Ref_AKM exceeds the full one are counted per set."""
    if "R_T_w4b" not in t:
        return not_computed(reason)
    ex = t[t["w4b_ok"].astype(bool)]
    if ex["match"].nunique() < 2:
        return not_computed("W4b: fewer than two matches with a scored reduced-set winner")
    r = C.not_below_own_ci(ex["R_T"].to_numpy(), ex["R_T_w4b"].to_numpy(), ex["match"].to_numpy())
    return dict(r, n=len(ex), excluded_winner_unscored=int((~t["w4b_ok"].astype(bool)).sum()),
                raised={k: int(ex[f"raised_{k}"].sum()) for k in C.CHAINS}, frames_out=int(t["n_oos"].sum()),
                frames_missing=int(t["n_missing"].sum()), frames_off_release=int(t["n_off"].sum()),
                share_out=float(t["n_oos"].sum() / max(int(t["n_off"].sum()), 1)))


def argmax_and_r(arr: dict, alpha: float, ref: str = "lpair") -> tuple[tuple[int, str], float]:
    st = stats_of(arr, ref, alpha)
    if not st.get("ok", True):
        return (-1, ""), np.nan
    j = st["j_F"]
    return (int(arr["frame"][j]), str(arr["opt"][j])), float(st["R"])


def rerun_check(work: Path, variant: str, subs: list, alpha: float, sd_r: float, ref: str = "lpair") -> dict:
    """NW / N1: the subset re-run of ww3_sens.py against the main run, the N-prune rule on the selected option of O_F
    (frame, option id) and on R (o*_F and Ref_AKM under AKM)."""
    ws = S.sens_work(work, variant)
    cov = coverage(ws)
    if cov["missing"]:
        return not_computed(f"{variant} re-run unfinished: {len(cov['missing'])} missing, e.g. {cov['missing'][:3]}")
    main = {(m, pos): argmax_and_r(arr, alpha, ref) for m, pos, arr in subs}
    rerun = {(m, pos): argmax_and_r(arr, alpha, ref)
             for m, pos, arr in iter_res(ws, "B", tuple(P.WW3_VALIDATION.value))}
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


def verdict(claims: dict, checks: dict, problems: list[str] | None = None, when_checks: tuple = WHEN_CHECKS,
            where_checks: tuple = WHERE_CHECKS) -> dict:
    pv = {k: v["p"] for k, v in claims.items()}
    rej = L.holm(pv, P.WW3_HOLM_FWER.value)
    out = {}
    for name, cl, ck in (("WHEN", WHEN_CLAIMS, when_checks), ("WHERE", WHERE_CLAIMS, where_checks)):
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


def claims_of(t: pd.DataFrame, nul: pd.DataFrame, ref: str) -> dict:
    claims = {}
    for k, col in (("H_T", "R_T"), ("H_W", "R_W")):
        d, se, df, p = L.diff_of_means_p(t[col].to_numpy(), t["match"].to_numpy(), nul[col].to_numpy(),
                                         nul["match"].to_numpy())
        claims[k] = dict(diff=d, se=se, df=df, p=p, mean=float(t[col].mean()), null_mean=float(nul[col].mean()))
        if ref == "akm":
            claims[k]["mde"] = mde(se, df)
    ok = t.dropna(subset=["succ"])
    for k, m_, pcol in (("K1*-T", ok["lev_F"].isin(["T", "X"]), "p_F"), ("K1*-W", ok["aim_W"], "p_W")):
        s = ok[m_]
        c2, lo, hi, p = L.k1_gap(s["succ"].to_numpy(), s[pcol].to_numpy(), s["p_chosen"].to_numpy(), s["match"].to_numpy())
        claims[k] = dict(c2=c2, ci=[lo, hi], p=p, n=len(s))
    w2 = t.dropna(subset=["R_T_placebo"])
    m, se, df = L.cr2_t((w2["R_T_placebo"] - w2["R_T"]).to_numpy(), w2["match"].to_numpy())
    claims["W2"] = dict(mean=m, se=se, df=df, p=L.one_sided_p(m, se, df), n=len(w2))
    return claims


def shared_checks(work: Path, t: pd.DataFrame, fz: dict, sd_point: float) -> dict:
    """Rows that do not depend on the reference (computed once for both verdicts). N-lattice compares the point regret
    of the coarse-to-fine lattice with every feasible node: the every-node tables have no replicates, so neither L_pair
    nor Ref_AKM exists there."""
    ok = t.dropna(subset=["succ"])
    s, lo, hi = V2.calibration_slope_cr2(ok["p_c7_chosen"].to_numpy(), ok["succ"].to_numpy(), ok["match"].to_numpy())
    out = {"K2b": dict(slope=s, ci=[lo, hi], pass_=bool(lo <= 1.1 and hi >= 0.9)), "W4a": w4a_check(ok),
           "K2a''": k2a(work)}
    f5 = t.dropna(subset=["d_in_f"])
    mn, lo, hi = ci_mean(f5["d_in_f"], f5["match"])
    out["K5"] = dict(mean=mn, ci=[lo, hi], pass_=bool(mn >= 0.95 and lo >= 0.90))
    out["N-lattice"] = dict(lattice(work, sd_point), reference="point regret (no replicates on the every-node lattice)")
    out["N-frame"] = dict(pass_=True, reason=f"frame step {fz['frame_step']}: every frame scored")
    return out


def checks_of(work: Path, t: pd.DataFrame, nul: pd.DataFrame, subs: list, fz: dict, pool: dict | None, ref: str,
              oos_reason: str, shared: dict) -> dict:
    alpha, delta = float(fz["alpha"]), float(fz["delta"])
    sd_r = float(t["R"].std(ddof=1))
    ok = t.dropna(subset=["succ"])
    checks = {"K1b-A1": a1_check(subs, alpha, pool, ref), "K3-tail-hold": hold_check(t, pool),
              "W4b": w4b_check_akm(t, oos_reason) if ref == "akm" else w4b_check(t, oos_reason)}
    ev = pd.concat([ok.loc[ok[f"sp_{lvl}"].fillna(False).astype(bool), ["match", "succ", f"sp_p_{lvl}"]]
                    .rename(columns={f"sp_p_{lvl}": "p"}) for lvl in ("choice", "time", "where")], ignore_index=True)
    c, clo, chi = ci_mean(ev["succ"] - ev["p"], ev["match"])
    checks["K-sel"] = dict(citl=c, ci=[clo, chi], n=len(ev), pass_=bool(clo <= 0 <= chi))
    mn, lo, hi = ci_mean(nul["R"], nul["match"])
    checks["K1b-A0"] = dict(mean=mn, ci=[lo, hi], pass_=bool(lo <= 0))
    aw, de = t[t["aim_W"]], t.dropna(subset=["d_edge"])
    d, se, df, _ = L.diff_of_means_p(aw["edge_W"].astype(float).to_numpy(), aw["match"].to_numpy(),
                                     de["d_edge"].to_numpy(), de["match"].to_numpy())
    lo, hi = lower_upper(d, se, df)
    checks["K3-edge"] = dict(diff=d, ci=[lo, hi], pass_=bool(lo <= 0))
    real, q, tails = pool_real(work), P.WW3_TAIL_Q.value, {}
    for z in ("late", "offc"):
        x = L.tail_excess(aw[f"{z}_W"].to_numpy(), real[z].to_numpy(float), q)
        mz, lz, hz = ci_mean(x, aw["match"])
        tails[z] = dict(mean=mz, ci=[lz, hz], pass_=bool(lz <= 0))
    checks["K3-tail-space"] = dict(by=tails, pass_=all(v["pass_"] for v in tails.values()))
    checks.update(n_checks_akm(subs, alpha, delta, sd_r) if ref == "akm" else n_checks(subs, alpha, delta, sd_r))
    checks.update({k: rerun_check(work, v, subs, alpha, sd_r, ref) for k, v in RERUNS.items()})
    checks.update(shared)
    return checks


def akm_extras(t: pd.DataFrame) -> dict:
    """Reported (GATE 4c / 4d): per set, the possessions where the running maximum changed the value, those with
    truncation bounds, with a zero-variance winner, with the tie fallback to the projection bound, the Bonferroni
    constant against the simulated one, and the mean Ref_AKM beside the mean median-unbiased estimate of Ref (the
    winner's conditional median-unbiased estimate floored at 0, 0 when no candidate has a positive gap; NaN on a tie
    with either truncation bound, those possessions left out of that mean and counted)."""
    out = {}
    for k in C.CHAINS:
        b = t[t[f"bounds_{k}"].astype(bool)]
        out[k] = dict(changed_by_running_max=int(t[f"changed_{k}"].sum()), with_bounds=len(b),
                      sigma0_winner=int(t[f"sigma0_{k}"].sum()), projection_fallback_tie=int(t[f"tie_{k}"].sum()),
                      tie_lower_bound=int(t[f"tie_lo_{k}"].sum()),
                      median_undefined_tie=int((t[f"tie_{k}"] | t[f"tie_lo_{k}"]).sum()),
                      K_median=float(t[f"K_{k}"].median()),
                      c_bonferroni_mean=float(b[f"c_bonf_{k}"].mean()) if len(b) else np.nan,
                      c_simulated_mean=float(b[f"c_sim_{k}"].mean()) if len(b) else np.nan,
                      simulated_above_bonferroni=int((b[f"c_sim_{k}"] > b[f"c_bonf_{k}"]).sum()),
                      ref_akm_mean=float(t[f"ref_{k}"].mean()), median_unbiased_mean=float(t[f"med_{k}"].mean()),
                      median_unbiased_n=int(t[f"med_{k}"].notna().sum()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    R.guard("B", None, a.work)
    fz = json.loads((a.work / "frozen.json").read_text(encoding="utf-8"))
    refused = C.verdict_commit_problems(REPO, fz["commit"], a.work / C.VERDICT_MARKER, C.VERDICT_FREE,
                                        C.VERDICT_ADDITIVE, C.VERDICT_PREFIX)
    if refused:
        raise SystemExit("verdict refused (GATE 4d verdict commit): " + "; ".join(refused))
    cov = coverage(a.work)
    if cov["missing"]:
        raise SystemExit(f"phase B unfinished: {len(cov['missing'])} planned possessions without a result, e.g. "
                         f"{cov['missing'][:5]}")
    alpha, delta = float(fz["alpha"]), float(fz["delta"])
    pool = fz.get("checks")
    oos, oos_reason = oos_rows(a.work, (pool or {}).get("f_support"))
    tables, subs, akm_problems = table(a.work, fz, oos)
    point_r = tables["lpair"]
    shared = shared_checks(a.work, point_r, fz, float(point_r["R"].std(ddof=1)))
    res = {}
    for ref in REFS:
        t = tables[ref]
        nul = null_rows(subs, alpha, ref)
        claims = claims_of(t, nul, ref)
        checks = checks_of(a.work, t, nul, subs, fz, pool, ref, oos_reason, shared)
        problems = cov["missing"] + (akm_problems if ref == "akm" else [])
        res[ref] = dict(claims=claims, checks=checks, means=t[["R", "R_C", "R_W", "R_T"]].mean().to_dict(),
                        verdict=verdict(claims, checks, problems, *CHECK_LISTS[ref]))
    out = dict(reference="AKM hybrid lower bound (GATE 4d)", alpha_akm=P.WW3_AKM_ALPHA.value,
               beta_akm=akm_settings().beta, alpha=alpha, delta=delta, n_possessions=len(tables["akm"]),
               n_subset=len(subs), coverage=cov["by_match"], **res["akm"], akm_extras=akm_extras(tables["akm"]),
               akm_run_problems=akm_problems, deviations=DEVIATIONS, lpair=dict(note="L_pair at alpha*: reported beside, not gating",
                                                         **res["lpair"]))
    R.write_json(a.work / "B" / "verdict.json", out)
    lines = [report_header(len(tables["akm"])), ""]
    lines += [f"- {k}: {v['verdict']} {v.get('failing', v.get('not_computed', ''))}" for k, v in out["verdict"].items()
              if k in ("WHEN", "WHERE")]
    lines += [f"- L_pair at alpha* {alpha:.4f} (not gating), {k}: {v['verdict']} "
              f"{v.get('failing', v.get('not_computed', ''))}" for k, v in res["lpair"]["verdict"].items()
              if k in ("WHEN", "WHERE")]
    lines += ["", "| claim | p (AKM) | Holm rejected | p (L_pair) |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['p']:.4g} | {out['verdict']['holm_rejected'][k]} | {res['lpair']['claims'][k]['p']:.4g} |"
              for k, v in out["claims"].items()]
    lines += ["", "| check | pass (AKM) | pass (L_pair) |", "|---|---|---|"]
    lines += [f"| {k} | {v['pass_']} | {res['lpair']['checks'].get(k, {}).get('pass_', '-')} |"
              for k, v in out["checks"].items()]
    lines += ["", "Deviations from the GATE text:"] + [f"- {k}: {v}" for k, v in DEVIATIONS.items()]
    (a.work / "B" / "verdict.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
