"""Held-out check of API Mode 2 (docs/notes/api_mode2.md section 5): a match of the run plays the new match.

    OUTPUT_DIR=<run> OPENDATA_DIR=<its opendata> [AC_FAST=1 POSE_DERIVED_DIR=<run>/cache/pose_derived] \\
        python tools/mode2_holdout.py --match <id> --ref-run <OUTPUT_DIR of a second run of the same chain> \\
        [--seeds 3] [--csv <path>] [--from-raw [--raw-dir <match folder>] [--workdir <scratch folder>]]

Without --from-raw, every component of the option table of the match is recomputed from the model bundle
(<OUTPUT_DIR>/cache/<API_BUNDLE_DIR>) with the models of the match's own fold only, which never saw it, on the run's
cached per-option inputs of the match: P with turn time (step3v9_turn.opt_predict with the bundle's C7 record,
turn-time theta / Platt and frozen step-3 context, the run's delay nodes), f (newmatch.predict_f), pi
(newmatch.predict_pi), V_success (bundle V3 on the run's succ_iii states of the fold) and V_not_executed (bundle V2 on
the feas_iii states); V_loss is read from the run. This checks the bundle, the fold rule and the prediction / assembly
code.

With --from-raw, Mode 2 is the full path: newmatch.build_components builds every input of the match from its raw
folder (default <OPENDATA_DIR>/matches/<id>) on a scratch run folder (default <OUTPUT_DIR>/mode2_raw_<id>), V_loss
included, with the bundle's fold-k models, and draws the match's own delay nodes. Printed per component: max |raw
build - run| of P, f, pi, V_success, V_loss, V_not_executed, is_option, and of P, EV, D with the run's own nodes (the
raw build minus its Monte Carlo draws; 0 = the builder reproduces the run bit for bit). With --csv, that table is also
written to <csv stem>_components.csv. EV and D come from newmatch.evaluate_components.

Reference noise, per option (P, EV) or pass (D): |run B - run A| on the same match (--ref-run), and the seed noise of
the Monte Carlo delay nodes (P recomputed on the run's inputs with nodes drawn under --seeds other seeds, EV and D
propagated); reported as diagnostics. Adoption for each quantity (gate_row, design section 5 as amended 30-11-2026):
max |Mode 2 - run| <= params.API_MODE2_EXACT_ATOL, since the delay draws are seeded per option and Mode 2 must
reproduce the run's out-of-fold values exactly; old_rule_pass = the superseded noise-comparison rule.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _d in (ROOT / "src", ROOT / "pipeline" / "lib", ROOT / "pipeline"):
    sys.path.insert(0, str(_d))
from analytics_cup import newmatch as N  # noqa: E402
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402

KEYS, OKEYS = N.KEYS, N.OKEYS
QUANTITIES = ("P", "EV", "D")


def s_eid(d: pd.DataFrame) -> pd.DataFrame:
    d["event_id"] = d["event_id"].astype(str)
    return d


def run_values(out: Path, match_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(options: P, EV, components; passes: D) of the match in a run folder, from the files Mode 1 reads."""
    c = out / "cache"
    flt = [("match_id", "==", int(match_id))]
    v = s_eid(pd.read_parquet(c / f"{P.API_VALUE_FILE.value}.parquet", filters=flt,
                              columns=OKEYS + ["p_step3", "f", "V_success", "V_loss_dest", "V_feas", "is_option"]))
    o = s_eid(pd.read_parquet(c / f"{P.API_OPTION_FILE.value}.parquet", filters=flt,
                              columns=OKEYS + ["is_receiver", "pi", f"EV_{P.API_EV_VARIANT.value}"]))
    d = s_eid(pd.read_parquet(c / f"{P.API_PASS_FILE.value}.parquet", filters=flt,
                              columns=KEYS + [f"D_{P.API_EV_VARIANT.value}"]))
    opt = o.merge(v, on=OKEYS, how="left", validate="one_to_one").rename(
        columns={"p_step3": "P", f"EV_{P.API_EV_VARIANT.value}": "EV"})
    return opt.sort_values(OKEYS).reset_index(drop=True), d.rename(columns={f"D_{P.API_EV_VARIANT.value}": "D"})


def p_turn(bundle: N.Bundle, k: int, match_id: int, seeds: list[int]) -> tuple[pd.DataFrame, list[str]]:
    """P with turn time of the match's options from the bundle (fold k): column P with the run's delay nodes, one
    column P_seed<s> per seed with the nodes re-drawn (returned names)."""
    import step3v9_turn as T9
    o, _, ctx, _ = T9.setup()
    ctx.update(bundle.pickle(P.API_BUNDLE_CTX_FILE.value))
    r = bundle.pickle("cache/step3v8_v7slim.pkl")[("C", "cv5", k)]
    st = json.loads(bundle.path(f"cache/step3v9_state{k}.json").read_text(encoding="utf-8"))
    th, pl = np.asarray(st["theta"]["main"]), st["platt"]["main"]
    osub = o[o["match_id"] == match_id].reset_index(drop=True).copy()
    keys, arrs = T9.load_nodes()
    nodes, miss = T9.map_nodes(osub, keys, arrs, P.API_TURN_VARIANT.value)
    print(f"match {match_id}: {len(osub)} options, {miss} without run nodes", flush=True)
    tab = osub[OKEYS].copy()
    tab["event_id"] = tab["event_id"].astype(str)
    tab["P"] = T9.opt_predict(r, osub, ctx, th, pl, nodes)
    tm = bundle.pickle("cache/step3v9_tmodel.pkl")["final"]
    op = T9.option_table()
    op = s_eid(op[op["match_id"] == match_id].copy())
    al = tab[OKEYS].merge(op, on=OKEYS, how="left", validate="one_to_one")
    for s in seeds:
        nd, _ = T9.nodes_for(al, tm, "face_n", True, s)
        tab[f"P_seed{s}"] = T9.opt_predict(r, osub, ctx, th, pl, nd)
    return tab, [f"P_seed{s}" for s in seeds]


def f_of(bundle: N.Bundle, k: int, match_id: int) -> pd.DataFrame:
    import step5_feasibility as F
    D = F.load()
    G = F.kern(D, *P.STEP5_V5_H.value)
    rows = D["match"] == match_id
    keys = D["o"][OKEYS].iloc[np.repeat(rows, D["K"])].reset_index(drop=True)
    return s_eid(keys.assign(f=N.predict_f(bundle, k, G[rows]).ravel()))


def pi_of(bundle: N.Bundle, k: int, match_id: int) -> pd.DataFrame:
    import step5_gate as G
    av = s_eid(pd.read_parquet(OUTPUT_DIR / "cache" / P.STEP5_V3_FEAS_AVAIL_PQ.value))
    av = av[av["match_id"] == match_id].reset_index(drop=True)
    nn = s_eid(G.pi_ctx_nn())
    av = av.merge(nn, on=OKEYS, how="left", validate="one_to_one")
    return N.predict_pi(bundle, k, av, av["nn_def_d"].to_numpy(float))


def v_of(bundle: N.Bundle, k: int, match_id: int) -> pd.DataFrame:
    import step4_value as S4
    m2, m3 = bundle.pickle("cache/step4_models3.pkl"), bundle.pickle("cache/step4_models_v3.pkl")
    op = s_eid(pd.read_parquet(OUTPUT_DIR / "cache" / f"{P.API_DEST_FILE.value}.parquet", columns=OKEYS))
    op["opt_row"] = np.arange(len(op))
    c = OUTPUT_DIR / "cache"
    succ = pd.read_parquet(c / f"step4_v3_states_succ_iii_f{k}.parquet")
    feas = pd.read_parquet(c / f"step4_v3_states_feas_iii_f{k}.parquet")
    succ = succ[succ["fold"] == k]
    feas = feas[feas["fold"] == k]
    vs = pd.Series(m3[k]["model"].predict(succ[m3[k]["cols"]].to_numpy()), index=succ["opt_row"].to_numpy())
    vf = pd.Series(-m2[k]["model"].predict(feas[list(S4.BASE)].to_numpy()), index=feas["opt_row"].to_numpy())
    op = op[op["match_id"] == match_id].copy()
    return op.assign(v_success=op["opt_row"].map(vs), v_not_executed=op["opt_row"].map(vf)).drop(columns="opt_row")


def table(bundle: N.Bundle, match_id: int, k: int, comp: pd.DataFrame, pcol: str, pcols: list[str]) -> pd.DataFrame:
    out = N.evaluate_components(bundle, match_id, {k: comp.assign(p_success=comp[pcol]).drop(columns=pcols)})
    return out.sort_values(OKEYS).reset_index(drop=True)


def deltas(a_opt: pd.DataFrame, a_pass: pd.DataFrame, b_opt: pd.DataFrame, b_pass: pd.DataFrame) -> dict:
    o = a_opt.merge(b_opt, on=OKEYS, suffixes=("_a", "_b"), validate="one_to_one")
    d = a_pass.merge(b_pass, on=KEYS, suffixes=("_a", "_b"), validate="one_to_one")
    return {"P": np.abs(o["P_a"] - o["P_b"]).to_numpy(), "EV": np.abs(o["EV_a"] - o["EV_b"]).to_numpy(),
            "D": np.abs(d["D_a"] - d["D_b"]).to_numpy()}


def as_run(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    o = t[OKEYS + ["p_success", "ev"]].rename(columns={"p_success": "P", "ev": "EV"})
    d = t.drop_duplicates(KEYS)[KEYS + ["d_pass"]].rename(columns={"d_pass": "D"})
    return o, d


def raw_table(bundle: N.Bundle, k: int, match_id: int, raw_dir: Path, workdir: Path) -> pd.DataFrame:
    """Component table of fold k built from the raw match folder by newmatch.build_components (scratch run in workdir),
    with p_success_ref_nodes = P with the run's own delay nodes (diagnostic)."""
    comps = N.build_components(raw_dir, bundle, workdir, folds=[k],
                               ref_nodes=OUTPUT_DIR / "cache" / P.API_TURN_FILE.value)
    return s_eid(comps[k]).sort_values(OKEYS).reset_index(drop=True)


def raw_report(bundle: N.Bundle, k: int, match_id: int, raw: pd.DataFrame, run_o: pd.DataFrame,
               run_d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mode 2 tables from the raw build (P with this match's own node draws; P with the run's nodes) and the per-component
    max |raw build - run| (P, P with the run's nodes, f, pi, V_success, V_loss, V_not_executed, is_option)."""
    same = raw[OKEYS].merge(run_o[OKEYS], on=OKEYS, how="outer", indicator=True)["_merge"].value_counts()
    print(f"option sets, raw build vs run: {same.to_dict()}", flush=True)
    m2 = N.evaluate_components(bundle, match_id, {k: raw.drop(columns="p_success_ref_nodes")})
    m2_rn = N.evaluate_components(bundle, match_id, {k: raw.assign(p_success=raw["p_success_ref_nodes"])})
    x = m2.merge(run_o, on=OKEYS, suffixes=("", "_run"), validate="one_to_one")
    xr = raw.merge(run_o, on=OKEYS, validate="one_to_one")
    comp = {"P": np.abs(x["p_success"] - x["P"]), "P (run's nodes)": np.abs(xr["p_success_ref_nodes"] - xr["P"]),
            "f": np.abs(x["p_executable"] - x["f"]), "pi": np.abs(x["pi"] - x["pi_run"]),
            "V_success": np.abs(x["v_success"] - x["V_success"]), "V_loss": np.abs(x["v_loss"] - x["V_loss_dest"]),
            "V_not_executed": np.abs(x["v_not_executed"] - x["V_feas"]),
            "is_option": (x["is_option"].astype(bool) != x["is_option_run"].astype(bool)).astype(float)}
    rows = [{"component": n, "n": int(np.isfinite(v).sum()), "max_abs_diff": float(np.nanmax(v)),
             "n_nonzero": int((v > 0).sum())} for n, v in comp.items()]
    for q, v in deltas(*as_run(m2_rn), run_o, run_d).items():
        if q == "P":
            continue
        rows.append({"component": f"{q} (run's nodes)", "n": len(v), "max_abs_diff": float(np.nanmax(v)),
                     "n_nonzero": int((v > 0).sum())})
    return m2, pd.DataFrame(rows)


def gate_row(q: str, x: np.ndarray, refs: list[np.ndarray], exact_run_nodes: float | None) -> dict:
    """Adoption row of one quantity (design section 5). refs = [run-to-run |delta|, seed |delta| per seed]. The
    reference is the union of both sources; when the run-to-run reference is identically 0 (a bit-for-bit
    reproducible chain) it is the seed noise alone (the Monte Carlo component, design section 5) and, for a raw build,
    Mode 2 with the run's own nodes must reproduce the run exactly. union_q95 / union_max (zeros included) and the q95 /
    max of each seed alone are reported as well."""
    run_ref, seeds = refs[0], refs[1:]
    zero_run = bool(np.nanmax(run_ref) == 0)
    r = np.concatenate(seeds) if zero_run and seeds else np.concatenate(refs)
    u = np.concatenate(refs)
    row = {"quantity": q, "n": len(x), "mode2_q95": float(np.nanquantile(x, 0.95)), "mode2_max": float(np.nanmax(x)),
           "ref_q95": float(np.nanquantile(r, 0.95)), "ref_max": float(np.nanmax(r)),
           "reference": "seed noise (run-to-run identically 0)" if zero_run else "union run-to-run + seed",
           "ref_run_max": float(np.nanmax(run_ref)), "union_q95": float(np.nanquantile(u, 0.95)),
           "union_max": float(np.nanmax(u)),
           "seed_q95_each": ";".join(f"{np.nanquantile(v, 0.95):.6f}" for v in seeds),
           "seed_max_each": ";".join(f"{np.nanmax(v):.6f}" for v in seeds),
           "max_diff_with_run_nodes": np.nan if exact_run_nodes is None else float(exact_run_nodes)}
    old = row["mode2_q95"] <= row["ref_q95"] and row["mode2_max"] <= row["ref_max"]
    if zero_run and exact_run_nodes is not None:
        old = old and exact_run_nodes == 0
    row["old_rule_pass"] = bool(old)
    row["tolerance"] = P.API_MODE2_EXACT_ATOL.value
    row["adopted"] = bool(row["mode2_max"] <= P.API_MODE2_EXACT_ATOL.value)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", type=int, required=True)
    ap.add_argument("--ref-run", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--from-raw", action="store_true",
                    help="build the match's inputs from its raw folder (newmatch.build_components) instead of the run's "
                         "cached inputs; V_loss recomputed")
    ap.add_argument("--raw-dir", type=Path, help="raw match folder (default <OPENDATA_DIR>/matches/<match>)")
    ap.add_argument("--workdir", type=Path, help="scratch folder of the raw build (default <OUTPUT_DIR>/mode2_raw_<match>)")
    a = ap.parse_args()
    bundle = N.load_bundle(OUTPUT_DIR / "cache" / P.API_BUNDLE_DIR.value)
    (k,) = N.model_folds(bundle, a.match)
    print(f"match {a.match}: fold {k} (models fitted on {sorted(m for m, f in bundle.folds.items() if f != k)}); "
          f"output dir {OUTPUT_DIR}, AC_FAST={os.environ.get(P.FAST_ENV.value, '')}", flush=True)
    run_o, run_d = run_values(OUTPUT_DIR, a.match)
    m2_raw, comp_raw = None, None
    if a.from_raw:
        from analytics_cup.config import OPENDATA_DIR
        raw_dir = a.raw_dir or OPENDATA_DIR / "matches" / str(a.match)
        raw = raw_table(bundle, k, a.match, raw_dir, a.workdir or OUTPUT_DIR / f"mode2_raw_{a.match}")
        m2_raw, comp_raw = raw_report(bundle, k, a.match, raw, run_o, run_d)
        pd.set_option("display.width", 200)
        print("per-component |raw build - run|:\n" + comp_raw.to_string(index=False), flush=True)
    seeds = [P.STEP3_V9_SEED.value + 1 + i for i in range(a.seeds)]
    pt, seed_cols = p_turn(bundle, k, a.match, seeds)
    comp = run_o[OKEYS + ["is_receiver", "is_option", "V_loss_dest"]].rename(
        columns={"is_receiver": "chosen", "V_loss_dest": "v_loss"})
    for part in (f_of(bundle, k, a.match).rename(columns={"f": "p_executable"}), pi_of(bundle, k, a.match),
                 v_of(bundle, k, a.match), pt):
        comp = comp.merge(part, on=OKEYS, how="left", validate="one_to_one")
    comp = comp.sort_values(OKEYS).reset_index(drop=True)
    missing = comp[["p_executable", "pi_raw", "v_success", "v_not_executed", "P"]].isna().sum()
    print("options without a recomputed component:", missing.to_dict(), flush=True)
    m2 = table(bundle, a.match, k, comp, "P", ["P", *seed_cols])
    ex = run_o.merge(comp, on=OKEYS, validate="one_to_one")
    comp_err = {"f": np.abs(ex["p_executable"] - ex["f"]), "pi (renormalised)": np.abs(
        m2["pi"].to_numpy() - run_o["pi"].to_numpy()), "V_success": np.abs(ex["v_success"] - ex["V_success"]),
        "V_not_executed": np.abs(ex["v_not_executed"] - ex["V_feas"])}
    print("component max |Mode 2 (run's inputs) - run|:", {n: float(np.nanmax(v)) for n, v in comp_err.items()},
          flush=True)
    dm = deltas(*as_run(m2 if m2_raw is None else m2_raw), run_o, run_d)
    ref_o, ref_d = run_values(a.ref_run, a.match)
    refs = {q: [v] for q, v in deltas(run_o, run_d, ref_o, ref_d).items()}
    for col in seed_cols:
        for q, v in deltas(*as_run(table(bundle, a.match, k, comp, col, ["P", *seed_cols])), *as_run(m2)).items():
            refs[q].append(v)
    exact = {} if comp_raw is None else comp_raw.set_index("component")["max_abs_diff"].to_dict()
    res = pd.DataFrame([gate_row(q, dm[q], refs[q], exact.get(f"{q} (run's nodes)")) for q in QUANTITIES])
    res = res.assign(inputs="raw build" if a.from_raw else "run's cached inputs")
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    if a.csv:
        res.to_csv(a.csv, index=False)
        if comp_raw is not None:
            comp_raw.to_csv(a.csv.with_name(a.csv.stem + "_components.csv"), index=False)


if __name__ == "__main__":
    main()
