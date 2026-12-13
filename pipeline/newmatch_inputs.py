"""API Mode 2: per-option component tables of one match outside the run, from the run's model bundle (design
docs/notes/api_mode2.md section 4). Run by analytics_cup.newmatch.build_components in a scratch run folder (OUTPUT_DIR /
OPENDATA_DIR holding only that match, the per-match feature commands already run, the bundle's run-level files in
place):

    OUTPUT_DIR=<scratch> OPENDATA_DIR=<scratch opendata> python pipeline/newmatch_inputs.py --bundle <dir> \\
        --match <id> --folds 0,1,2

Nothing is fitted. The chain's own code builds every input, with the bundle's fitted artefacts:
  step 3 setup (step3v9_turn.setup) with step3v2.FROZEN = the bundle's step-3 context (ball physics, trajectory cut,
  playability tables, scalers), after the credible receptions (step3v5 write_credible) as the chain orders them;
  block-D features (step3v4 avail_features); passer orientation (orient_apply predict_passers / add_spread with the
  bundle's orient_model / orient_spread); delay nodes (step3v9_turn.nodes_for, T(a) final model, STEP3_V9_SEED stream
  of this match's options); per fold k: P with turn time (step3v9_turn.opt_predict, record ("C", "cv5", k), turn-time
  theta / Platt 'main'), the fold's executed-pass and option predictions and the full record's destinations written by
  step3v4 write_pass_outputs (as step3v7 --c7-outputs), step 4 hypothetical states (step4_value stage_hypo3 with the
  match in fold k, v3_succ_states / v3_feas_states) valued with the fold's V2 / V3 models, f (step5_feasibility
  geometry + kern, newmatch.predict_f) and pi (newmatch.predict_pi). Writes <OUTPUT_DIR>/cache/API_NEWMATCH_COMPONENTS
  per fold: one row per option of the passes with exactly one receiver (step 5's option set), the columns of
  newmatch.fold_table plus pass / option context.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import json
import shutil
from types import ModuleType

import numpy as np
import pandas as pd

from analytics_cup import newmatch as N
from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR
from analytics_cup.loaders import load_match

CC = OUTPUT_DIR / "cache"
KEYS, OKEYS = N.KEYS, N.OKEYS


def s_eid(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["event_id"] = d["event_id"].astype(str)
    return d


def check_settings(bundle: N.Bundle) -> None:
    """The run-time switches of this process must be the run's (manifest settings)."""
    want = bundle.manifest["settings"]
    have = {"SELECTION_RULE": P.SELECTION_RULE.value, "V4_BALL_AFTER_T": P.V4_BALL_AFTER_T.value,
            "PI_CTX": bool(P.PI_CTX.value), "AC_FAST": "1" if P.fast_mode() else ""}
    bad = {k: (have[k], want[k]) for k in want if have[k] != want[k]}
    if bad:
        raise RuntimeError(f"settings differ from the bundle's run (this process, run): {bad}")


def one_receiver(o: pd.DataFrame) -> pd.DataFrame:
    """Options of the passes with exactly one receiver, sorted by pass and player (step5_gate.load_options)."""
    nrec = o.groupby(KEYS)["is_receiver"].transform("sum")
    return o[nrec == 1].sort_values(KEYS + ["player_id"]).reset_index(drop=True)


def orientation(bundle: N.Bundle, passes: pd.DataFrame) -> pd.DataFrame:
    import orient_apply as OA
    ps = pd.read_parquet(CC / "step1c_passes.parquet", columns=KEYS + ["player_id", "frame", "passer_x", "passer_y",
                                                                       "attack_sign"])
    ps = s_eid(ps).rename(columns={"player_id": "passer_id"}).merge(passes, on=KEYS, how="inner")
    R = OA.predict_passers(bundle.pickle("cache/orient_model.pkl"), ps)
    return OA.add_spread(R, bundle.pickle("cache/orient_spread.pkl"))


def delay_nodes(bundle: N.Bundle, o: pd.DataFrame, T9: ModuleType) -> tuple[np.ndarray, int]:
    """Main-variant delay nodes of every row of o (0 where the option is outside step 5's set or has no orientation),
    drawn as step3v9_turn --stage nodes draws them, over this match's step-5 options in pass / player order."""
    op = s_eid(one_receiver(o)[OKEYS + ["is_receiver", "x", "y"]])
    R = orientation(bundle, op[KEYS].drop_duplicates())
    R.to_parquet(CC / "orient_passer_contact.parquet", index=False)
    op = op.merge(s_eid(R), on=KEYS, how="left")
    tm = bundle.pickle("cache/step3v9_tmodel.pkl")["final"]
    nd, nbad = T9.nodes_for(op, tm, "face_n", True, P.STEP3_V9_SEED.value)
    np.savez_compressed(T9.NPZ, match_id=op["match_id"].to_numpy(), event_id=op["event_id"].to_numpy(),
                        player_id=op["player_id"].to_numpy(), **{P.API_TURN_VARIANT.value: nd})
    nodes, miss = T9.map_nodes(o, op[OKEYS], {P.API_TURN_VARIANT.value: nd}, P.API_TURN_VARIANT.value)
    T9.log(f"nodes: {len(op)} step-5 options, delta 0 fallback {nbad}; option rows without nodes {miss}")
    return nodes, miss


def write_folds(bundle: N.Bundle, match_id: int, k: int) -> None:
    f = {**bundle.folds, int(match_id): int(k)}
    pd.DataFrame({"match_id": list(f), "fold": list(f.values())}).to_csv(OUTPUT_DIR / P.STEP4_FOLDS_CSV.value, index=False)


def step4_values(bundle: N.Bundle, k: int, S4: ModuleType) -> pd.DataFrame:
    """V_loss (-V2 on the iii loss states of stage_hypo3), V_success (V3 on succ_iii), V_not_executed (-V2 on feas_iii),
    the reception point and the nearest-defender distances (iii and the ii2 state pi' reads) per option, fold k."""
    S4.stage_hypo3(0)
    m2, m3 = bundle.pickle("cache/step4_models3.pkl")[k], bundle.pickle("cache/step4_models_v3.pkl")[k]
    base = list(S4.BASE)
    op = pd.read_parquet(CC / "step4_hyp3_options.parquet")
    op["opt_row"] = np.arange(len(op))
    loss = pd.read_parquet(CC / "step4_hyp_iii_loss.parquet")
    ii2 = pd.read_parquet(CC / "step4_hyp_ii2_succ.parquet")
    if not (loss[OKEYS].equals(op[OKEYS]) and ii2[OKEYS].equals(op[OKEYS])):
        raise RuntimeError("stage_hypo3 state files are not in the option order of step4_hyp3_options")
    E, e, rs, gk, half = S4.v3_state_inputs(op, pd.read_parquet(CC / "step1c_players.parquet"))
    r = np.flatnonzero((op["fold"] == k).to_numpy())
    if len(r) != len(op):
        raise RuntimeError(f"stage_hypo3 put {len(op) - len(r)} options outside fold {k}")
    mods = bundle.pickle(f"cache/step4_motion_model_f{k}.pkl")
    fz = json.loads(bundle.path("cache/step4_v3_feas.json").read_text(encoding="utf-8"))
    succ = S4.v3_succ_states(op, r, E, e, rs, gk, half, mods, k)
    feas = S4.v3_feas_states(op, r, E, e, rs, gk, half, mods, k, fz)["feas_iii"]
    for d in (succ, feas):
        if not (d["opt_row"].to_numpy() == op["opt_row"].to_numpy()).all():
            raise RuntimeError("v3 state rows are not in the option order")
    out = op[OKEYS + ["dest_x_v2", "dest_y_v2", "ball_x", "ball_y"]].rename(
        columns={"dest_x_v2": "dest_x", "dest_y_v2": "dest_y"})
    out["v_loss"] = -m2["model"].predict(loss[base].to_numpy())
    out["v_success"] = m3["model"].predict(succ[m3["cols"]].to_numpy())
    out["v_not_executed"] = -m2["model"].predict(feas[base].to_numpy())
    out["def_dist_at_reception"] = succ["nn_def_d"].to_numpy()
    out["def_dist_at_reception_cv"] = ii2["nn_def_d"].to_numpy()
    return s_eid(out)


def feasibility(bundle: N.Bundle, k: int, o5: pd.DataFrame, avail: pd.DataFrame) -> np.ndarray:
    """f per row of o5 (step 5 option set): step5_feasibility geometry and kern at STEP5_V5_H, fold k's v5 model."""
    import step5_feasibility as F
    v6c = ["passer_v_along"] + [f"dp_{j:02d}" for j in range(22)] + [f"dl_{j:02d}" for j in range(22)]
    v6 = s_eid(pd.read_parquet(CC / "step3v6_features.parquet", columns=OKEYS + v6c))
    g = o5[OKEYS + ["traj"]].merge(s_eid(avail[OKEYS + ["th_in", "one_touch"]]), on=OKEYS, how="left",
                                   validate="one_to_one").merge(v6, on=OKEYS, how="left", validate="one_to_one")
    padded, real = pad_passes(g)
    K = int(g.groupby(KEYS).size().max())
    G = F.kern(F.geometry(padded, len(padded) // K, K), *P.STEP5_V5_H.value)
    inputs = pd.DataFrame(G.reshape(-1, G.shape[-1])[real], columns=list(F.GN))
    inputs[OKEYS] = g[OKEYS].to_numpy()
    inputs.to_parquet(CC / P.API_NEWMATCH_F_INPUTS.value, index=False)
    return N.predict_f(bundle, k, G).ravel()[real]


def pad_passes(g: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """g (rows sorted by pass then player) with every pass filled to the largest option count by trailing empty rows,
    and the mask of the real rows in the padded frame. With the same count in every pass g is returned unchanged."""
    ngroup = g.groupby(KEYS, sort=False)
    sizes = ngroup.size().to_numpy()
    width = int(sizes.max())
    if (sizes == width).all():
        return g, np.ones(len(g), bool)
    slot = ngroup.ngroup().to_numpy() * width + ngroup.cumcount().to_numpy()
    padded = g.set_axis(slot).reindex(np.arange(len(sizes) * width))
    real = np.zeros(len(padded), bool)
    real[slot] = True
    return padded, real


def pass_context(match_id: int) -> pd.DataFrame:
    ps = pd.read_parquet(CC / "step1c_passes.parquet", columns=KEYS + ["player_id", "team_id", "period", "frame",
                                                                       "frame_start", "minute_start", "pass_outcome"])
    ps = s_eid(ps).rename(columns={"player_id": "passer_id"})
    return ps.assign(goal_x=load_match(int(match_id))["pitch_length"] / 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--match", type=int, required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--ref-nodes", help="diagnostic: a step3v9 nodes file (e.g. the run's) whose nodes give the extra "
                                        "column p_success_ref_nodes (options missing there: delay 0)")
    a = ap.parse_args()
    bundle = N.load_bundle(a.bundle)
    check_settings(bundle)
    folds = [int(x) for x in a.folds.split(",")]
    import step3v9_turn as T9
    qc = T9.lazy_v7()
    v4, v3, v7 = qc.v4, qc.v3, qc.v7
    v2, v5 = v4.v2, qc.v6.v5
    v2.FROZEN = bundle.pickle(P.API_BUNDLE_CTX_FILE.value)
    for k in folds:
        shutil.copy2(bundle.path(f"cache/step4_motion_model_f{k}.pkl"), CC / f"step4_motion_model_f{k}.pkl")
    v5.write_credible()
    avail = v4.avail_features()
    p = v3.prepare()[0]
    p = p.loc[:, ~p.columns.duplicated()]
    o, ex, ctx, _ = T9.setup()
    if set(o["match_id"].unique()) != {a.match}:
        raise RuntimeError(f"scratch option frame holds matches {sorted(o['match_id'].unique())}, expected {a.match}")
    nodes, _ = delay_nodes(bundle, o, T9)
    ref_nodes = None
    if a.ref_nodes:
        ref_nodes, miss = T9.map_nodes(o, *T9.load_nodes(a.ref_nodes), P.API_TURN_VARIANT.value)
        T9.log(f"reference nodes {a.ref_nodes}: option rows without nodes {miss}")
    slim = bundle.pickle("cache/step3v8_v7slim.pkl")
    full_pred = v7.full_pred_c(slim[("C", "full", "all")], o, ctx)
    ctxp = pass_context(a.match)
    keys5 = s_eid(one_receiver(o)[OKEYS + ["is_receiver", "offside", "x", "y"]])
    turn = s_eid(o[OKEYS]).assign(turn_delay_s=nodes.astype(float).mean(1))
    import step4_value as S4
    for k in folds:
        r = slim[("C", "cv5", k)]
        st = json.loads(bundle.path(f"cache/step3v9_state{k}.json").read_text(encoding="utf-8"))
        th, pl = np.asarray(st["theta"]["main"]), st["platt"]["main"]
        tab = s_eid(o[OKEYS]).assign(p_success=T9.opt_predict(r, o, ctx, th, pl, nodes))
        if ref_nodes is not None:
            tab["p_success_ref_nodes"] = T9.opt_predict(r, o, ctx, th, pl, ref_nodes)
        dest = v4.dest_of_fit(r, ctx)
        pr_o = v4.predict_cal(o, dest, r, ctx)
        pr_ex = v4.predict_cal(ex, dest, r, ctx)
        tab["p_success_no_turn"] = pr_o["p_cal"].to_numpy()
        exj = ex.join(pr_ex[["p_cal", "p_raw"] + (["v6_T"] if "v6_T" in pr_ex else [])].add_prefix("C_"))
        fits = {("C", "cv5", k): {"preds": {"ex_te": pr_ex, "o_te": pr_o}}, "full_pred_c7": full_pred}
        v7.write_c7_outputs(p, o, exj, fits, ctx, [k], hgb_benchmark=False)
        write_folds(bundle, a.match, k)
        ps7 = s_eid(pd.read_parquet(CC / "step3v7_option_psuccess.parquet", columns=OKEYS + ["is_receiver", "traj"]))
        o5 = one_receiver(ps7)
        if not o5[OKEYS].equals(keys5[OKEYS]):
            raise RuntimeError("step3v7_option_psuccess options differ from the setup's option frame")
        comp = keys5.rename(columns={"is_receiver": "chosen"})
        comp["chosen"] = comp["chosen"].astype(bool)
        comp["is_option"] = ~comp["offside"].astype(bool) | comp["chosen"]
        comp["p_executable"] = feasibility(bundle, k, o5, avail)
        v = step4_values(bundle, k, S4)
        av = s_eid(avail).merge(v[OKEYS + ["def_dist_at_reception_cv"]], on=OKEYS, how="left", validate="one_to_one")
        pi = s_eid(N.predict_pi(bundle, k, av, av["def_dist_at_reception_cv"].to_numpy(float)))
        for part in (tab, v, pi[OKEYS + ["pi_raw"]], turn):
            comp = comp.merge(part, on=OKEYS, how="left", validate="one_to_one")
        comp = comp.merge(ctxp, on=KEYS, how="left", validate="many_to_one")
        miss = comp[N.COMPONENTS].isna().sum()
        T9.log(f"fold {k}: {len(comp)} options, {comp.groupby(KEYS).ngroups} passes; missing components "
               f"{miss[miss > 0].to_dict()}")
        comp.to_parquet(CC / P.API_NEWMATCH_COMPONENTS.value.format(fold=k), index=False)


if __name__ == "__main__":
    main()
