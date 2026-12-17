"""README figures: FIGURE_1 (one illustrative pass: every option coloured by EV, the best option by EV and under the coach
priority presets with their EV cost) and FIGURE_2 (profiles).

Stages
  select : FIGURE_1 case rule v2 (22-10-2026), fixed BEFORE ranking any case (README_FIG1_METRIC in params.py,
           docs/notes/fig1_selection_rule.md):
           universe = every pass of outputs/cache/step5v9_pass_outputs.parquet with finite D_ev (the headline score);
           eligible = the best option by the headline EV (P with turn time, p_turn) differs from the best option when the
           same EV formula is evaluated with the P without turn time (p_step3_v5), and the passer orientation is
           available (finite face_n in orient_passer_contact), minus README_FIG1_EXCLUDE (known ball-track faults);
           rank by regret = EV_turn(best_turn) - EV_turn(best_noturn), ties by the P drop of best_noturn, then keys.
           The superseded v1 rule (uniform draw, README_FIG1_SEED) is still drawn and kept as a row.
           -> outputs/figures/fig1_case_selection.csv
           Rule v3 (28-11-2026, superseded; choose_case is kept for tools/fig1_regret_noise.py and its tests):
           README_FIG1_CASE while within the run-to-run noise of rank 1 of the turn-time regret.
           Rule v5 (30-11-2026): eligible = passer orientation available, not a ball-track fault (main flag of
           step5_ball_fault_passes.csv, README_FIG1_EXCLUDE), at least one preset of README_FIG1_PRESETS changes the
           best option vs the best by EV, and the passer, chosen, best-by-EV and changed preset-best receivers are
           detected at the decision frame; rank by the largest ev_cost among the changed presets, ties by more changed
           presets, then keys; FIGURE_1 = rank 1, a warning when it is not README_FIG1_CASE (the captioned case).
           Rule v6 (01-12-2026, in use): rule v5 with the normal-player presets (typical = argmax pi'), minus the
           passes whose best by EV or a preset's best lies in the weak zone of P (README_FIG1_WEAK_LENGTH_M,
           README_FIG1_WEAK_DEF_DIST_M), excluded before ranking. FIGURE_1 = README_FIG1_CASE, the illustrative
           example the authors chose by hand among the candidates (rank 1 with a warning when it is not among them).
           -> outputs/figures/fig1_case_selection.csv (top README_FIG1_N_CANDIDATES), fig1_case_choice.csv
  presets: per priority preset (ev, typical = the normal player, the coach presets), over every pass of the run: share
           whose best differs from the best by EV, mean ev_cost, mean P / progression / space of its best, share of passes
           that follow it (chosen = its best) with match-bootstrap CIs -> outputs/priority_presets_summary.csv
  fig1   : still frame at the decision frame (PNG) + short GIF of the FIGURE_1 case of fig1_case_choice.csv (or of
           rank --rank of the v2 table, for the owner's review) -> outputs/figures/fig1_case.png/.gif. Display rule v4
           (docs/notes/fig1_selection_rule.md): every option with P and EV (turn time), ◆ chosen, ★ best by EV, the
           best under each preset of README_FIG1_PRESETS (public API evaluate_pass) as a label on its option; the
           best option without turn time is one line under the pitch. One panel, no table (Analytics Cup README rule)
  candidates : PNG + GIF of the top README_FIG1_N_CANDIDATES -> outputs/figures/fig1_candidates/
  fig2   : one panel: decision score D of every profiled passer with its interval (outputs/profiles), sorted, the
           population mean, the intervals that exclude it and the README_PROFILE_IDS passers labelled
           -> outputs/figures/fig2_profiles.png

Reads only cached outputs (no model is fitted); reuses the tracking loader, pass context and palette of step5_animate.
"""
import _paths  # noqa: F401
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import step5_animate as A
from analytics_cup import evaluate as E
from analytics_cup import evaluate_pass
from analytics_cup import params as P
from analytics_cup.dimensions import (add_dimension_columns, add_priority_columns, needs_scales, priority_compliance,
                                      resolve_priorities, weighted_dimensions)
from analytics_cup.labels import place_labels
from analytics_cup.loaders import load_match
from analytics_cup.tracking import tracking_arrays

CACHE, OUT, KEYS = A.CACHE, A.OUT, A.KEYS
FDIR = OUT / "figures"
SEL = FDIR / "fig1_case_selection.csv"
CHOICE = FDIR / "fig1_case_choice.csv"
PRESETS_CSV = OUT / "priority_presets_summary.csv"
RULE = "v6_coach_rank_weak_zone"
PROFILE_IDS = tuple(P.README_PROFILE_IDS.value)


def ev(f, p):
    """step 5 v5 EV formula (step5_v9_turn.stage_ev): f p V_s + f (1-p) V_loss + (1-f) V_feas."""
    return f["f"] * p * f["V_success"] + f["f"] * (1 - p) * f["V_loss_dest"] + (1 - f["f"]) * f["V_feas"]


def options(cache: Path = CACHE) -> pd.DataFrame:
    o = pd.read_parquet(cache / "step5v9_final_option_values.parquet",
                        columns=KEYS + ["player_id", "is_receiver", "is_option", "offside", "f", "V_success",
                                        "V_loss_dest", "V_feas", "EV", "p_step3", "p_step3_v5", "p_turn", "p_c7"])
    o["event_id"] = o["event_id"].astype(str)
    o["EV_noturn"] = ev(o, o["p_step3_v5"])
    return o


def pass_table(cache: Path = CACHE) -> pd.DataFrame:
    ps = pd.read_parquet(cache / "step5v9_pass_outputs.parquet",
                         columns=KEYS + ["passer_id", "chosen_player", "best_player_ev", "D_ev", "minute_start",
                                         "pass_outcome", "frame"])
    ps["event_id"] = ps["event_id"].astype(str)
    return ps


def passer_orientation(cache: Path = CACHE) -> pd.DataFrame:
    po = pd.read_parquet(cache / "orient_passer_contact.parquet", columns=KEYS + ["face_n", "R"])
    po["event_id"] = po["event_id"].astype(str)
    return po


def regret_table(o: pd.DataFrame, ps: pd.DataFrame, po: pd.DataFrame,
                 eligible_only: bool = True) -> tuple[pd.DataFrame, dict[str, float]]:
    """Eligible passes of rule v1 / v2 (or, with eligible_only False, every pass with the passer orientation, regret 0
    where both bests coincide) with the option values of both bests and the turn-time regret."""
    ps = ps[np.isfinite(ps["D_ev"])]
    # option set: the one the pipeline maximises over; checked against its own best_player_ev in stage_select
    cand = o[o["is_option"].astype(bool)]
    bt = cand.loc[cand.groupby(KEYS)["EV"].idxmax(), KEYS + ["player_id"]].rename(columns={"player_id": "best_turn"})
    bn = cand.loc[cand.groupby(KEYS)["EV_noturn"].idxmax(), KEYS + ["player_id"]].rename(
        columns={"player_id": "best_noturn"})
    t = ps.merge(bt, on=KEYS).merge(bn, on=KEYS).merge(po, on=KEYS, how="left")
    agree = float((t["best_turn"] == t["best_player_ev"]).mean())
    changes = (t["best_turn"] != t["best_noturn"]).to_numpy()
    oriented = np.isfinite(t["face_n"]).to_numpy()
    elig = t[oriented & (changes | (not eligible_only))].sort_values(KEYS).reset_index(drop=True)
    common = dict(n_universe=len(ps), n_best_changes=int(changes.sum()), n_eligible_v1=int((changes & oriented).sum()),
                  share_best_matches_pipeline=agree)
    # option values of the two bests
    ov = cand[KEYS + ["player_id", "EV", "EV_noturn", "p_turn", "p_step3_v5"]]
    b1 = ov.rename(columns={"player_id": "best_turn", "EV": "EV_turn_best", "EV_noturn": "EV_noturn_best",
                            "p_turn": "P_turn_best", "p_step3_v5": "P_noturn_best"})
    b0 = ov.rename(columns={"player_id": "best_noturn", "EV": "EV_turn_best0", "EV_noturn": "EV_noturn_best0",
                            "p_turn": "P_turn_best0", "p_step3_v5": "P_noturn_best0"})
    e = elig.merge(b1, on=KEYS + ["best_turn"]).merge(b0, on=KEYS + ["best_noturn"])
    assert len(e) == len(elig)
    e["regret"] = e["EV_turn_best"] - e["EV_turn_best0"]  # README_FIG1_METRIC
    e["P_drop_best0"] = e["P_noturn_best0"] - e["P_turn_best0"]
    assert (e["regret"] >= 0).all(), "best_turn must not lose to best_noturn under the headline EV"
    return e, common


def rank_v2(e: pd.DataFrame, exclude: list[tuple[int, str]]) -> tuple[pd.DataFrame, int]:
    """Rule v2 ranking of the eligible passes without the known faults; returns it and the number excluded."""
    excl = pd.DataFrame(exclude, columns=KEYS)
    excl["event_id"] = excl["event_id"].astype(str)
    mk = e[KEYS].merge(excl.assign(_x=1), on=KEYS, how="left")["_x"].notna().to_numpy()
    r = e[~mk].sort_values(["regret", "P_drop_best0", "match_id", "event_id"],
                           ascending=[False, False, True, True]).reset_index(drop=True)
    return r.assign(rank=np.arange(1, len(r) + 1)), int(mk.sum())


def fit_regret_noise(d: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """Run-to-run SD of the regret as scale * m ** power: power = OLS slope of log|d| on log m (scale free),
    scale = root mean square of d / m ** power (moment form, so the heavy tails of d count)."""
    d, m = np.asarray(d, float), np.asarray(m, float)
    ok = np.isfinite(d) & np.isfinite(m) & (d != 0) & (m > 0)
    if ok.sum() < 3:
        raise ValueError(f"need >= 3 passes with a nonzero run-to-run change, got {int(ok.sum())}")
    power = float(np.polyfit(np.log(m[ok]), np.log(np.abs(d[ok])), 1)[0])
    scale = float(np.sqrt(np.mean((d[ok] / m[ok] ** power) ** 2)))
    return scale, power


def regret_sd(m: np.ndarray | float, scale: float, power: float) -> np.ndarray:
    return scale * np.power(np.maximum(np.asarray(m, float), 0.0), power)


def choose_case(r: pd.DataFrame, case: tuple[int, str], level: float, scale: float, power: float) -> pd.Series:
    """Rule v3: the frozen case unless rank 1's regret exceeds it beyond the run-to-run noise. regret_sd is the SD of
    the change between two runs, so one run's deviation has SD regret_sd / sqrt(2); with the two passes independent
    the measured gap has SD hypot(regret_sd(top), regret_sd(case)) / sqrt(2). One-sided test at `level` (H0: rank 1
    is not better than the frozen case); rank 1 with the reason when it rejects or the case is not eligible."""
    from scipy.stats import norm
    z_crit = float(norm.ppf(level))
    top = r.iloc[0]
    hit = r[(r["match_id"] == case[0]) & (r["event_id"].astype(str) == str(case[1]))]
    info = dict(rule="figure_1", frozen_match_id=case[0], frozen_event_id=str(case[1]), top_match_id=top["match_id"],
                top_event_id=top["event_id"], z_crit=z_crit, noise_scale=scale, noise_power=power)
    if hit.empty:
        return pd.Series({**top.to_dict(), **info, "frozen_rank": np.nan, "gap_to_top": np.nan, "gap_sd": np.nan,
                          "gap_z": np.nan, "selected_by": "rank1_fallback",
                          "frozen_check": "frozen case not eligible in this run"})
    c = hit.iloc[0]
    gap = float(top["regret"] - c["regret"])
    sd = float(np.hypot(regret_sd(top["regret"], scale, power), regret_sd(c["regret"], scale, power)) / np.sqrt(2))
    z = gap / sd if sd > 0 else (0.0 if gap == 0 else np.inf)
    keep = z <= z_crit
    pick = c if keep else top
    check = (f"gap {gap:.5f} = {z:.2f} SD <= {z_crit:.2f}: within run-to-run noise" if keep else
             f"gap {gap:.5f} = {z:.2f} SD > {z_crit:.2f}: rank 1 is clearly larger")
    return pd.Series({**pick.to_dict(), **info, "frozen_rank": int(c["rank"]), "gap_to_top": gap, "gap_sd": sd,
                      "gap_z": z, "selected_by": "frozen_case" if keep else "rank1_fallback", "frozen_check": check})


def in_weak_zone(t: pd.DataFrame) -> pd.Series:
    """Rule v6 weak zone of P per option of an API table: pass length (reception point minus ball) at most
    README_FIG1_WEAK_LENGTH_M and def_dist_at_reception_cv at most README_FIG1_WEAK_DEF_DIST_M."""
    length = np.hypot(t["dest_x"] - t["ball_x"], t["dest_y"] - t["ball_y"])
    return (length <= P.README_FIG1_WEAK_LENGTH_M.value) & (t["def_dist_at_reception_cv"]
                                                           <= P.README_FIG1_WEAK_DEF_DIST_M.value)


def run_table(cache: Path = CACHE) -> pd.DataFrame:
    """Every option of the run with the base and dim_<name> columns of the API (names missing)."""
    t = E._match_table(cache, None)
    t = add_dimension_columns(t.assign(passer_name=pd.NA, receiver_name=pd.NA, receiver_number=pd.NA)[E.BASE_COLUMNS])
    t["event_id"] = t["event_id"].astype(str)
    return t


def with_priorities(t: pd.DataFrame, name: str, cache: Path = CACHE) -> pd.DataFrame:
    """The API's priority columns of a run table under the preset `name`, as evaluate_pass computes them."""
    w = resolve_priorities(name)
    return add_priority_columns(t, w, E._dimension_scales(cache, weighted_dimensions(w)) if needs_scales(w) else None)


def preset_bests(cache: Path = CACHE) -> pd.DataFrame:
    """Per pass of the run: the API's best option by EV and, for each preset of README_FIG1_PRESETS, its best option
    (best_<preset>) and ev_cost (ev_cost_<preset>), as evaluate_pass computes them; weak_zone = the best by EV or a
    preset's best lies in the rule v6 weak zone (in_weak_zone)."""
    t = run_table(cache)
    t["_zone"] = in_weak_zone(t)
    best = t.loc[t["is_option"] & t["is_best_ev"], KEYS + ["receiver_id", "_zone"]]
    out = best.rename(columns={"receiver_id": "best_ev_api", "_zone": "weak_zone"})
    for name in P.README_FIG1_PRESETS.value:
        tp = with_priorities(t, name, cache)
        b = tp.loc[tp["is_option"] & tp["is_best_priority"], KEYS + ["receiver_id", "ev_cost", "_zone"]]
        out = out.merge(b.rename(columns={"receiver_id": f"best_{name}", "ev_cost": f"ev_cost_{name}",
                                          "_zone": f"_zone_{name}"}), on=KEYS, validate="one_to_one")
        out["weak_zone"] = out["weak_zone"] | out.pop(f"_zone_{name}")
    return out


def goalkeepers(match_ids) -> set[tuple[int, int]]:
    """(match_id, player_id) of every goalkeeper of the matches (STEP4_MOTION_GK: player_role acronym GK)."""
    return {(int(m), int(p["id"])) for m in match_ids for p in load_match(int(m))["players"]
            if (p.get("player_role") or {}).get("acronym") == "GK"}


def presets_summary(t: pd.DataFrame, cache: Path = CACHE) -> pd.DataFrame:
    """Per preset of API_PRIORITY_PRESETS (ev, typical = the normal player) and API_COACH_PRESETS (the coach's idea),
    over the passes where it has a best option: how often that best differs from the best by EV, its ev_cost, the mean P,
    progression (m) and space at reception (def_dist_at_reception_cv, m) of its best option, the share of bests with
    negative progression and that are the team's goalkeeper (goalkeepers), and how often the chosen option is that best (share_follows), with the
    match-bootstrap intervals of priority_compliance over the whole run."""
    names = list(P.API_PRIORITY_PRESETS.value) + list(P.API_COACH_PRESETS.value)
    keepers = goalkeepers(t["match_id"].unique())
    idea = {"ev": "value", "typical": "normal player"} | {n: "coach" for n in P.API_COACH_PRESETS.value}
    n_all = len(t[KEYS].drop_duplicates())
    rows = []
    for name in names:
        tp = with_priorities(t, name, cache)
        b = tp[tp["is_option"] & tp["is_best_priority"]]
        best_ev = tp.loc[tp["is_option"] & tp["is_best_ev"], KEYS + ["receiver_id"]]
        b = b.merge(best_ev.rename(columns={"receiver_id": "best_ev"}), on=KEYS, validate="one_to_one")
        changed = b["receiver_id"] != b["best_ev"]
        c = priority_compliance(tp, by=()).iloc[0]
        rows.append(dict(preset=name, idea=idea[name], weights=str(resolve_priorities(name)), n_passes_run=n_all,
                         n_passes=len(b), n_best_differs_from_ev=int(changed.sum()),
                         share_best_differs_from_ev=float(changed.mean()),
                         median_ev_cost_when_differs=float(b.loc[changed, "ev_cost"].median()) if changed.any()
                         else 0.0, mean_p_best=float(b["p_success"].mean()),
                         mean_progression_best_m=float(b["dim_progression"].mean()),
                         mean_space_best_m=float(b["def_dist_at_reception_cv"].mean()),
                         share_best_backward=float((b["dim_progression"] < 0).mean()),
                         share_best_goalkeeper=float(np.mean([(int(m), int(r)) in keepers for m, r in
                                                              zip(b["match_id"], b["receiver_id"])])),
                         **c.drop(["n_passes", "boot_b", "ci_level"]).to_dict(), boot_b=int(c["boot_b"]),
                         ci_level=float(c["ci_level"])))
    return pd.DataFrame(rows)


def rank_v5(e: pd.DataFrame, pb: pd.DataFrame, faults: pd.DataFrame) -> pd.DataFrame:
    """Rule v5 ranking before the detection check: passes of e (oriented, with best_turn) that are not faults and where at
    least one preset's best differs from the best by EV, by the largest ev_cost of such a change, then more changed
    presets, then keys."""
    names = list(P.README_FIG1_PRESETS.value)
    t = e.merge(pb, on=KEYS, validate="one_to_one")
    if not (t["best_turn"] == t["best_ev_api"]).all():
        raise RuntimeError("the API best by EV differs from the figure's best option by EV")
    changed = np.stack([(t[f"best_{n}"] != t["best_turn"]).to_numpy() for n in names], 1)
    cost = np.stack([t[f"ev_cost_{n}"].to_numpy(float) for n in names], 1)
    t["n_presets_changed"] = changed.sum(1)
    t["coach_cost"] = np.where(changed, cost, -np.inf).max(1)
    t["coach_preset"] = [names[j] if c.any() else "" for j, c in zip(np.where(changed, cost, -np.inf).argmax(1), changed)]
    bad = t[KEYS].merge(faults.assign(_x=1), on=KEYS, how="left")["_x"].notna().to_numpy()
    r = t[(t["n_presets_changed"] > 0) & ~bad]
    return r.sort_values(["coach_cost", "n_presets_changed", "match_id", "event_id"],
                         ascending=[False, False, True, True]).reset_index(drop=True)


def rank_v6(e: pd.DataFrame, pb: pd.DataFrame, faults: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Rule v6 ranking before the detection check: rule v5 on the presets of README_FIG1_PRESETS without the passes whose
    best by EV or a preset's best lies in the weak zone (pb weak_zone); returns it and how many rule v5 passes that
    exclusion drops."""
    r = rank_v5(e, pb, faults)
    zone = r["weak_zone"].astype(bool).to_numpy()
    return r[~zone].reset_index(drop=True), int(zone.sum())


def relevant_players(row: pd.Series) -> list[int]:
    """Passer, chosen receiver, best by EV and the best of every preset that differs from it."""
    ids = [row["passer_id"], row["chosen_player"], row["best_turn"]]
    ids += [row[f"best_{n}"] for n in P.README_FIG1_PRESETS.value if row[f"best_{n}"] != row["best_turn"]]
    return list(dict.fromkeys(int(i) for i in ids))


def detected_at_decision(row: pd.Series, dec: int) -> bool:
    ta = tracking_arrays(int(row["match_id"]))
    present = {int(p) for p in ta.player_ids}
    return all(p in present and bool(ta.detected[dec, ta.col(p)]) for p in relevant_players(row))


def fault_keys() -> pd.DataFrame:
    fl = pd.read_csv(OUT / "step5_ball_fault_passes.csv", dtype={"event_id": str})
    known = pd.DataFrame(P.README_FIG1_EXCLUDE.value, columns=KEYS).astype({"event_id": str})
    return pd.concat([fl.loc[fl["flag main"].astype(bool), KEYS], known]).drop_duplicates()


def stage_select(_a):
    e, common = regret_table(options(), pass_table(), passer_orientation(), eligible_only=False)
    r, n_zone = rank_v6(e, preset_bests(), fault_keys())
    common["n_excluded_weak_zone"] = n_zone
    dec = A.pass_context(r[KEYS].astype({"event_id": object})).set_index(KEYS)["dec_frame"]
    picked, checked = [], 0
    for _, row in r.iterrows():
        checked += 1
        if detected_at_decision(row, int(dec.loc[(row["match_id"], row["event_id"])])):
            picked.append(row)
            if len(picked) == P.README_FIG1_N_CANDIDATES.value:
                break
    if not picked:
        raise RuntimeError("no eligible pass under FIGURE_1 rule v6")
    top = pd.DataFrame(picked).reset_index(drop=True).assign(rule=RULE)
    top["rank"] = np.arange(1, len(top) + 1)
    top = top.assign(n_ranked_before_detection=len(r), n_checked_for_detection=checked, **common)
    FDIR.mkdir(parents=True, exist_ok=True)
    top.to_csv(SEL, index=False)
    case = (int(P.README_FIG1_CASE.value[0]), str(P.README_FIG1_CASE.value[1]))
    ch = authors_choice(top, case)
    ch.to_csv(CHOICE, index=False)
    cols = ["rank"] + KEYS + ["chosen_player", "best_turn", "coach_preset", "coach_cost", "n_presets_changed"]
    print(top[cols + [f"best_{n}" for n in P.README_FIG1_PRESETS.value]].to_string())
    print(common, "ranked before detection:", len(r), "checked:", checked)
    c = ch.iloc[0]
    print(f"FIGURE_1: {c['match_id']} {c['event_id']} (rule v6 rank {c['rank']}, {c['selected_by']})")
    if (int(c["match_id"]), str(c["event_id"])) != case:
        print(f"WARNING: README_FIG1_CASE {case} is not among the rule v6 candidates; FIGURE_1 falls back to rank 1, "
              f"and the README caption and the video narration, which describe that case, must be re-read")
    assert common["share_best_matches_pipeline"] == 1.0, "option set differs from the pipeline's best_player_ev"


def authors_choice(top: pd.DataFrame, case: tuple[int, str]) -> pd.DataFrame:
    """The FIGURE_1 row: README_FIG1_CASE when it is among the candidates top (the authors' illustrative pick), else
    rank 1; selected_by says which, captioned_* keep the case the caption describes."""
    hit = top[(top["match_id"].astype(int) == case[0]) & (top["event_id"].astype(str) == case[1])]
    by = P.README_FIG1_CASE_LABEL.value if len(hit) else "rank 1 (README_FIG1_CASE not among the candidates)"
    return (hit if len(hit) else top.iloc[[0]]).assign(selected_by=by, captioned_match_id=case[0],
                                                      captioned_event_id=case[1])


def coach_bests(mid: int, eid: str, oi: pd.DataFrame, best: int) -> dict[str, int]:
    """Best option of the pass under each preset of README_FIG1_PRESETS, from the public API on this run; checks that
    the API's options, EV and best by EV are the figure's, and that its ev_cost is the EV gap the table shows."""
    out = {}
    for name in P.README_FIG1_PRESETS.value:
        t = evaluate_pass(mid, eid, priorities=name, outputs=OUT)
        t = t[t["is_option"]].set_index("receiver_id")
        if set(t.index) != set(oi.index) or not np.allclose(t["ev"], oi.loc[t.index, "EV"], rtol=0, atol=1e-9):
            raise RuntimeError(f"{mid} {eid}: the API option table differs from the figure's cache")
        if int(t.index[t["is_best_ev"]][0]) != best:
            raise RuntimeError(f"{mid} {eid}: the API best by EV differs from the figure's")
        pid = int(t.index[t["is_best_priority"]][0])
        if not np.isclose(t["ev_cost"].iloc[0], oi.at[best, "EV"] - oi.at[pid, "EV"], rtol=0, atol=1e-9):
            raise RuntimeError(f"{mid} {eid} {name}: ev_cost differs from the EV gap")
        out[name] = pid
    return out


def render(s_, png, gif, note: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    from mplsoccer import Pitch
    from PIL import Image
    mid, eid = int(s_["match_id"]), str(s_["event_id"])
    keys = pd.DataFrame({"match_id": [mid], "event_id": [eid]})
    ctx = A.pass_context(keys.astype({"event_id": object})).iloc[0]
    o = options()
    o = o[(o["match_id"] == mid) & (o["event_id"] == eid) & o["is_option"].astype(bool)]
    s3 = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet", columns=KEYS + ["player_id", "dest_x", "dest_y"])
    s3["event_id"] = s3["event_id"].astype(str)
    o = o.merge(s3, on=KEYS + ["player_id"], how="left")
    po = pd.read_parquet(CACHE / "orient_passer_contact.parquet", columns=KEYS + ["face_n", "R", "passer_x", "passer_y"])
    po = po[(po["match_id"] == mid) & (po["event_id"].astype(str) == eid)].iloc[0]
    passer, rec = int(s_["passer_id"]), int(s_["chosen_player"])
    best, best0 = int(s_["best_turn"]), int(s_["best_noturn"])
    ta = tracking_arrays(mid)
    m, pt = A.numbers(mid)
    num = pt.set_index("player_id")["number"].to_dict()
    dec = int(ctx["dec_frame"])
    team = int(ta.team_ids[ta.col(passer)])
    s = float(ta.attack_sign[(team, int(ta.period[dec]))])
    assert s == ctx["attack_sign"]
    pxy = ta.xy[dec, ta.col(passer)] * s
    assert np.hypot(pxy[0] - po["passer_x"], pxy[1] - po["passer_y"]) < 0.5, "passer position mismatch"
    norm = colors.Normalize(vmin=o["EV"].min(), vmax=o["EV"].max())
    cmap = matplotlib.colormaps["viridis"]
    home, away = m["home_team"]["short_name"], m["away_team"]["short_name"]
    oi = o.set_index("player_id")
    presets = coach_bests(mid, eid, oi, best)
    turn_changes = best0 != best
    label = P.ANIM_PRIORITY_LABELS.value
    marks = {pid: [label.get(name, name.replace("_", " ")) for name, q in presets.items() if q == pid]
             for pid in oi.index}
    summary = (f"Turn time: without it the best pass would be #{num.get(best0, '?')} (P {oi.at[best0, 'p_step3_v5']:.2f}, "
               f"EV {oi.at[best0, 'EV_noturn']:+.3f}); the passer must turn, so its P falls to "
               f"{oi.at[best0, 'p_turn']:.2f} (EV {oi.at[best0, 'EV']:+.3f})." if turn_changes else "")

    def draw(fi, fig, ax, still):
        arts = []
        if fi >= dec:
            for r in o.itertuples(index=False):
                c = cmap(norm(r.EV))
                lw = 3.2 if r.player_id in (best, rec, best0) else 1.8
                arts.append(ax.annotate("", xy=(r.dest_x, r.dest_y), xytext=(pxy[0], pxy[1]), zorder=3,
                                        arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, alpha=0.9, mutation_scale=13)))
                it = L["items"][int(r.player_id)]
                lx, ly, lead, ex, ey = L["pos"][int(r.player_id)]
                if lead:  # short guide line when the label had to move away from its destination
                    arts.append(ax.plot([r.dest_x, ex], [r.dest_y, ey], color=c, lw=1.0, alpha=0.9,
                                        zorder=it["kw"]["zorder"] - 0.5)[0])
                arts.append(ax.text(lx, ly, it["text"], **it["kw"]))
            L_ = 6.0
            arts.append(ax.annotate("", xy=(pxy[0] + L_ * np.cos(po["face_n"]), pxy[1] + L_ * np.sin(po["face_n"])),
                                    xytext=(pxy[0], pxy[1]), zorder=11,
                                    arrowprops=dict(arrowstyle="-|>", color="black", lw=2.4, mutation_scale=16)))
        for cc in np.flatnonzero(ta.present[dec]):
            xy = ta.xy[fi, cc] * s
            if not np.isfinite(xy).all():
                continue
            pid = int(ta.player_ids[cc])
            c = A.COL["att"] if ta.team_ids[cc] == team else A.COL["def"]
            det = bool(ta.detected[fi, cc])
            ec = "black" if pid == passer else A.COL["chosen"] if pid == rec else A.COL["best"] if pid == best else c
            lw = 2.6 if pid in (passer, rec, best) else 0.8
            arts.append(ax.scatter([xy[0]], [xy[1]], s=150, facecolor=c if det else "white", edgecolor=ec,
                                   linewidth=lw, zorder=8))
            arts.append(ax.text(xy[0], xy[1], str(num.get(pid, "?")), fontsize=6.5, ha="center", va="center",
                                zorder=9, color="white" if det else c, fontweight="bold"))
        b = ta.ball[fi] * np.array([s, s, 1.0])
        if np.isfinite(b[0]):
            arts.append(ax.scatter([b[0]], [b[1]], s=60, color=A.COL["ball"], edgecolor="black", zorder=10))
        arts.append(ax.text(0.01, 0.995, f"t = {(fi - dec) / A.FPS:+.1f} s (0 = decision)", transform=ax.transAxes,
                            fontsize=8.5, va="top", ha="left", zorder=13,
                            bbox=dict(fc="white", ec="#888888", alpha=0.85, boxstyle="round,pad=0.2")))
        return arts

    def new_fig():
        pitch = Pitch(pitch_type="skillcorner", pitch_length=m["pitch_length"], pitch_width=m["pitch_width"],
                      pitch_color="white", line_color="#9a9a9a", line_zorder=1)
        fig, ax = pitch.draw(figsize=P.README_FIG1_SIZE.value)
        fig.set_layout_engine("none")
        ax.set_position([0.02, 0.075, 0.85, 0.815])
        fig.suptitle(f"{home} vs {away}, min {int(ctx.get('minute_start', s_['minute_start']))}: passer "
                     f"#{num.get(passer, '?')} (attacking left to right){f' · {note}' if note else ''}\n"
                     f"Every pass that could have been made (P = chance it arrives, EV = expected value) and the best "
                     f"pass under each priority", fontsize=11)
        ax.text(0.5, -0.01, "★ best by EV   ◆ chosen pass   black arrow: estimated passer orientation   hollow "
                "marker: position estimated by SkillCorner (off camera)", transform=ax.transAxes, fontsize=8, va="top", ha="center")
        fig.text(0.45, 0.02, summary, fontsize=8.5, va="center", ha="center")
        cax = fig.add_axes([0.895, 0.14, 0.015, 0.68])
        fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax).set_label("EV (with turn time)", fontsize=8)
        return fig, ax

    imp = tuple(dict.fromkeys((best, rec, *presets.values(), best0)))
    order = list(dict.fromkeys([p_ for p_ in imp if p_ in oi.index]
                               + [int(p_) for p_ in oi.sort_values("EV", ascending=False).index]))
    L = {}

    def layout(fig, ax, still):
        """Label specs + collision-avoiding positions from the decision frame (fixed for the whole GIF)."""
        fig.canvas.draw()  # applies the equal aspect, so transData below is the final one
        px = ax.transData.transform
        rad = np.sqrt(150) / 2 * fig.dpi / 72  # marker radius in pixels (scatter s=150 pt^2)
        obs = []
        for cc in np.flatnonzero(ta.present[dec]):  # player markers (jersey numbers)
            xy = ta.xy[dec, cc] * s
            if np.isfinite(xy).all():
                q = px(xy)
                w = 30.0 if int(ta.player_ids[cc]) in (passer,) + imp else 6.0
                obs.append(((q[0] - rad, q[1] - rad, q[0] + rad, q[1] + rad), w))
        for r in o.itertuples(index=False):  # pass arrows: destination (strong) and shaft (weak)
            q = px((r.dest_x, r.dest_y))
            obs.append(((q[0] - 5, q[1] - 5, q[0] + 5, q[1] + 5), 10.0))
            for u in np.linspace(0.1, 0.9, 9):
                q = px((pxy[0] + u * (r.dest_x - pxy[0]), pxy[1] + u * (r.dest_y - pxy[1])))
                obs.append(((q[0] - 2, q[1] - 2, q[0] + 2, q[1] + 2), 2.0))
        for u in np.linspace(0, 1, 6):  # passer orientation arrow
            q = px((pxy[0] + u * 6.0 * np.cos(po["face_n"]), pxy[1] + u * 6.0 * np.sin(po["face_n"])))
            obs.append(((q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4), 10.0))
        tt = ax.text(0.01, 0.995, "t = +0.0 s (0 = decision)", transform=ax.transAxes, fontsize=8.5, va="top",
                     bbox=dict(boxstyle="round,pad=0.2"))
        tb = tt.get_window_extent(fig.canvas.get_renderer())
        tt.remove()
        obs.append(((tb.x0 - 8, tb.y0 - 8, tb.x1 + 8, tb.y1 + 8), 1e4))  # clock box
        lo = px((-m["pitch_length"] / 2, -m["pitch_width"] / 2))
        hi = px((m["pitch_length"] / 2, m["pitch_width"] / 2))
        items = {}
        for pid in order:
            rr = oi.loc[pid]
            c = cmap(norm(rr["EV"]))
            tag = ("★ " if pid == best else "") + ("◆ chosen " if pid == rec else "")
            under = f"\nbest: {', '.join(marks[pid])}" if marks.get(pid) else ""
            important = pid in imp
            items[pid] = dict(key=pid, anchor=(rr["dest_x"], rr["dest_y"]),
                              pref=float(np.arctan2(rr["dest_y"] - pxy[1], rr["dest_x"] - pxy[0])),
                              text=f"{tag}#{num.get(pid, '?')}{under}\nP {rr['p_turn']:.2f}  EV {rr['EV']:+.3f}",
                              kw=dict(fontsize=7.5 if still else 7, ha="center", va="center",
                                      zorder=13 if important else 12,
                                      bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=c,
                                                lw=1.4 if important else 1, alpha=0.93 if important else 0.8)))
        L["items"] = items
        L["pos"] = place_labels(fig, ax, list(items.values()), obs, (lo[0] + 3, lo[1] + 3, hi[0] - 3, hi[1] - 3))

    fig, ax = new_fig()
    layout(fig, ax, True)
    draw(dec, fig, ax, True)
    fig.savefig(png, dpi=150)
    plt.close(fig)
    rel = int(ctx["frame_end"]) if np.isfinite(ctx["frame_end"]) else dec
    end = ctx["rec_frame"] if np.isfinite(ctx["rec_frame"]) else rel + A.MAX_POST_FLIGHT_S * A.FPS
    fr = np.arange(int(dec - A.PRE_S * A.FPS), int(min(end, rel + A.MAX_POST_FLIGHT_S * A.FPS) + A.FPS) + 1)
    fr = fr[(fr >= 0) & (fr < len(ta.frame))]
    fr = fr[ta.period[fr] == ta.period[dec]]
    fig, ax = new_fig()
    layout(fig, ax, False)  # once for the clip: labels do not move between frames
    imgs = []
    for fi in fr:
        arts = draw(fi, fig, ax, False)
        fig.canvas.draw()
        im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        imgs.append(im.quantize(colors=A.NCOL, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        for a_ in arts:
            a_.remove()
    plt.close(fig)
    imgs[0].save(gif, save_all=True, append_images=imgs[1:],
                 duration=1000 // P.README_GIF_FPS.value, loop=0, optimize=True, disposal=1)
    print(f"{gif.name}: {len(fr)} frames; options {len(o)}; best {best} (w/o turn {best0}); chosen {rec}")
    print(o[["player_id", "p_step3_v5", "p_turn", "EV_noturn", "EV"]].round(4).to_string(index=False))


def _ranked():
    t = pd.read_csv(SEL, dtype={"event_id": str})
    return t[t["rule"] == RULE].astype({"rank": int}).set_index("rank")


def stage_fig1(a):
    s_ = pd.read_csv(CHOICE, dtype={"event_id": str}).iloc[0] if a.rank is None else _ranked().loc[a.rank]
    label = P.README_FIG1_CASE_LABEL.value
    shown = P.README_FIG1_CASE_TITLE.value if s_.get("selected_by") == label else ""
    render(s_, FDIR / "fig1_case.png", FDIR / "fig1_case.gif", shown)


def stage_candidates(_a):
    d = FDIR / "fig1_candidates"
    d.mkdir(parents=True, exist_ok=True)
    for k, s_ in _ranked().iterrows():
        stem = f"rank{k}_{int(s_['match_id'])}_{s_['event_id']}"
        render(s_, d / f"{stem}.png", d / f"{stem}.gif")


def stage_presets(_a):
    s = presets_summary(run_table())
    s.to_csv(PRESETS_CSV, index=False)
    print(s.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def profile_tests(tab: pd.DataFrame, level: float) -> pd.DataFrame:
    """Decision score D of the profiled passers against the unweighted population mean of their means: whether the
    t_cluster interval excludes it, the two-sided t_{m-1} p-value implied by that interval and the Benjamini-Hochberg
    verdict at q = 1 - level (docs/README_sources.md, profiles)."""
    from scipy.stats import false_discovery_control
    from scipy.stats import t as tdist
    if set(tab["ci_form"]) != {"t_cluster"}:
        raise ValueError(f"profile intervals must be t_cluster, got {sorted(set(tab['ci_form']))}")
    mu = float(tab["dec_mean"].mean())
    m = tab["n_matches"].to_numpy(float)
    se = (tab["dec_ci_hi"] - tab["dec_ci_lo"]).to_numpy(float) / (2 * tdist.ppf(0.5 + level / 2, m - 1))
    p = 2 * tdist.sf(np.abs(tab["dec_mean"].to_numpy(float) - mu) / se, m - 1)
    return tab.assign(pop_mean=mu, excludes_mean=(tab["dec_ci_lo"] > mu) | (tab["dec_ci_hi"] < mu), p_vs_mean=p,
                      bh_reject=false_discovery_control(p) <= 1 - level)


def render_profiles(t: pd.DataFrame, highlight: tuple[int, ...], level: float, png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ink, muted, accent, grid = "#1f2328", "#6e7781", "#2f6db5", "#c4cbd3"
    t = t.sort_values("dec_mean", ascending=False).reset_index(drop=True)
    x = np.arange(1, len(t) + 1)
    mu = float(t["pop_mean"].iloc[0])
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    for flag, col in ((False, grid), (True, accent)):
        s = t["excludes_mean"].to_numpy() == flag
        ax.vlines(x[s], t.loc[s, "dec_ci_lo"], t.loc[s, "dec_ci_hi"], color=col, lw=1.6, zorder=2)
        ax.scatter(x[s], t.loc[s, "dec_mean"], s=16, color=col if flag else muted, zorder=3, linewidths=0)
    ax.axhline(mu, color=ink, lw=1.0, ls="--", zorder=1)
    for pid in highlight:
        i = int(np.flatnonzero(t["passer_id"].to_numpy() == pid)[0])
        r = t.iloc[i]
        ax.scatter([x[i]], [r["dec_mean"]], s=70, facecolor="white", edgecolor=ink, linewidths=1.8, zorder=4)
        name = r["short_name"] if isinstance(r["short_name"], str) else str(pid)
        up = r["dec_mean"] < mu
        ax.annotate(f"{name}\n{int(r['n_passes'])} passes, {int(r['n_matches'])} matches",
                    xy=(x[i], r["dec_ci_hi"] if up else r["dec_ci_lo"]),
                    xytext=(0, 34 if up else -24), textcoords="offset points", ha="right" if x[i] > len(t) / 2 else "left",
                    va="bottom" if up else "top", fontsize=9, color=ink, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=ink, lw=0.8))
    n_ex, n_bh = int(t["excludes_mean"].sum()), int(t["bh_reject"].sum())
    ax.set_xlim(0, len(t) + 1)
    ax.set_xlabel(f"profiled passers, sorted by decision score (n = {len(t)})", color=ink, fontsize=10)
    ax.set_ylabel("decision score D (EV per pass)", color=ink, fontsize=10)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(colors=muted, labelsize=8.5)
    ax.grid(axis="y", color="#eaeef2", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([], [], color=accent, lw=1.6, marker="o", ms=4,
                              label=f"interval excludes the mean ({n_ex}; Benjamini-Hochberg: {n_bh})"),
                       Line2D([], [], color=grid, lw=1.6, marker="o", ms=4, mfc=muted, mec=muted,
                              label="interval includes the mean"),
                       Line2D([], [], color=ink, lw=1.0, ls="--", label=f"population mean ({mu:.4f})")],
              loc="upper right", fontsize=8.5, frameon=False)
    ax.set_title(f"Decision score D of every profiled passer: estimate and {level * 100:.0f} % interval over matches "
                 "(cluster-robust t)", loc="left", fontsize=11, color=ink)
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


def stage_fig2(_a):
    level = P.STEP5_CI_LEVEL.value
    t = profile_tests(pd.read_csv(OUT / "profiles" / f"profiles_{P.STEP5_PROFILE_SCORE_COL.value}.csv"), level)
    render_profiles(t, PROFILE_IDS, level, FDIR / "fig2_profiles.png")
    print(f"fig2: {len(t)} passers; population mean {t['pop_mean'].iloc[0]:.6f}; intervals excluding it "
          f"{int(t['excludes_mean'].sum())}; p < {1 - level:g}: {int((t['p_vs_mean'] < 1 - level).sum())}; "
          f"Benjamini-Hochberg: {int(t['bh_reject'].sum())}")
    shutil.copyfile(OUT / "profiles" / "figures" / f"profile_{PROFILE_IDS[0]}.png", FDIR / f"profile_{PROFILE_IDS[0]}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("select", "fig1", "candidates", "presets", "fig2"), required=True)
    ap.add_argument("--rank", type=int, default=None,
                    help="render this rank of the rule-v6 candidate table instead of the case of fig1_case_choice.csv "
                         "(owner's review only)")
    a = ap.parse_args()
    FDIR.mkdir(parents=True, exist_ok=True)
    {"select": stage_select, "fig1": stage_fig1, "candidates": stage_candidates, "presets": stage_presets,
     "fig2": stage_fig2}[a.stage](a)


if __name__ == "__main__":
    main()
