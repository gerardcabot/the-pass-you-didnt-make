"""Step 2: option set per pass (teammates only), offside filter, receiver gate, SkillCorner cross, extrapolation.

Base sample (step 1 decision): passes not in set_play phase, not restart takers, not offside, passer present.
Option set = every teammate of the passer on the pitch at the decision frame (frame_end), minus the passer,
minus candidates offside by the law: x > 0 and x > ball x and x > second-last opponent x (11 opponents, keeper
included). Coordinates from step 1: passing team attacks +x.

Run:  <python> pipeline/step2_option_set.py [--frame contact]   (contact: reads step1c_*, writes step2c_*)
Writes
  outputs/cache/step2_options.parquet          one row per base pass x teammate candidate (offside ones kept, flagged)
  outputs/cache/step2_receptions.parquet       completed base passes: receiver at decision frame vs reception
  outputs/step2_receiver_gate.csv              gate share and failure breakdown, all / successful / unsuccessful
  outputs/step2_offside_fp.csv                 completed passes whose receiver our rule flags offside, by line
                                               visibility and passer x band (ball-x rule and passer-x variant)
  outputs/step2_sc_link_check.csv              checks of the passing_option -> player_possession link and columns
  outputs/step2_sc_cross.csv                   receiver among SkillCorner options; option counts; overlap
  outputs/step2_extrapolation_by_band.csv      per distance band: options, undetected share, time since detection,
                                               chosen share and completion
  outputs/step2_missingness_within_band.csv    undetected share by angle / x zone / |y| inside each band
  outputs/step2_missingness_regression.csv     logistic regression per band: average marginal effects (pp)
  outputs/step2_receiver_displacement.csv      receiver displacement decision frame -> reception, by band
  outputs/step2_reception_frame_check.csv      event reception x,y vs tracking receiver x,y at frame offsets
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup.loaders import load_events, load_match, match_ids  # noqa: E402
from analytics_cup import params as P  # noqa: E402
from analytics_cup.tracking import tracking_arrays  # noqa: E402

# --frame contact (env AC_FRAME, inherited by the workers): step1c_* in, step2c_* out (decision = contact frame)
FRAME = os.environ.get("AC_FRAME", "event")
TAG = os.environ.get("AC_CONTACT_TAG", "")  # contact-rule variant runs (src/analytics_cup/frames.py)
S1, PFX = (f"step1c{TAG}", f"step2c{TAG}") if FRAME == "contact" else ("step1", "step2")
BANDS = P.STEP2_DIST_BANDS.value
BAND_LABELS = P.STEP2_DIST_BAND_LABELS.value
PASSER_X_BANDS = P.STEP2_PASSER_X_BANDS.value  # table only
PASSER_X_LABELS = P.STEP2_PASSER_X_LABELS.value
PO_COLS = ["event_id", "frame_start", "frame_end", "player_id", "team_id", "associated_player_possession_event_id",
           "targeted", "received", "passing_option_score", "predicted_passing_option",
           "passing_option_at_pass_moment", "xpass_completion", "n_simultaneous_passing_options",
           "peak_passing_option_frame"]
OFFSETS = P.STEP2_RECEPTION_OFFSETS.value  # reception frame offsets checked against the event reception location
MAX_REC_LAG_FRAMES = P.STEP2_MAX_REC_LAG_FRAMES.value  # [REGLA] reception = next possession within 5 s
SC_SCORE = P.STEP2_SC_OPTION_SCORE.value  # SkillCorner predicted_passing_option threshold (comparison only)
MARGIN_M = P.STEP2_TABLE_MARGIN_M.value
DISP_M = P.STEP2_TABLE_DISPLACEMENT_M.value
REC_COLS = ["rec_frame", "rec_lag_frames", "rec_start_type", "rec_detected",
            *[f"{a}_trk_{k}" for k in OFFSETS for a in "xy"]]


def per_match(mid: int):
    """SkillCorner passing options of the match, and receiver positions around the reception of completed passes."""
    ev = load_events(mid)
    po = ev[ev["event_type"] == "passing_option"][PO_COLS].copy()
    po["match_id"] = mid

    pp = ev[ev["event_type"] == "player_possession"]
    passes = pp[(pp["end_type"] == "pass") & (pp["pass_outcome"] == "successful")]
    ta = tracking_arrays(mid)
    n_f = len(ta.frame)
    rows = []
    for r in passes.itertuples(index=False):
        # reception = start of the receiver's next player_possession (same team, starts at or after the pass)
        nxt = pp[(pp["frame_start"] >= r.frame_end) & (pp["player_id"] == r.player_targeted_id)]
        row = {"match_id": mid, "event_id": r.event_id, "x_rec_event": r.player_targeted_x_reception,
               "y_rec_event": r.player_targeted_y_reception}
        if len(nxt) and r.player_targeted_id in set(ta.player_ids):
            n0 = nxt.iloc[0]
            fr, j = int(n0["frame_start"]), ta.col(r.player_targeted_id)
            s = ta.attack_sign[(r.team_id, int(r.period))]
            row.update({"rec_frame": fr, "rec_lag_frames": fr - int(r.frame_end), "rec_start_type": n0["start_type"],
                        "rec_detected": bool(ta.detected[fr, j]) if fr < n_f else np.nan})
            for k in OFFSETS:
                f = fr + k
                ok = 0 <= f < n_f and ta.present[f, j]
                row[f"x_trk_{k}"] = s * ta.xy[f, j, 0] if ok else np.nan
                row[f"y_trk_{k}"] = s * ta.xy[f, j, 1] if ok else np.nan
        rows.append(row)
    return po, pd.DataFrame(rows)


def add_missing_rec_cols(rc: pd.DataFrame) -> pd.DataFrame:
    for c in REC_COLS:
        if c not in rc:
            rc[c] = np.nan
    return rc


def base_passes() -> pd.DataFrame:
    p = pd.read_parquet(OUTPUT_DIR / "cache" / f"{S1}_passes.parquet")
    keep = ~p["set_play_phase"] & ~p["restart_taker_like"] & ~p["offside"] & p["passer_present"]
    return p[keep].reset_index(drop=True)


def opponent_line(pl: pd.DataFrame) -> pd.DataFrame:
    """Per pass: second-last opponent x (2nd highest x among opponents), and how many of the top two are detected."""
    opp = pl[~pl["is_attacker"]].sort_values(["match_id", "event_id", "x"], ascending=[True, True, False])
    opp["rk"] = opp.groupby(["match_id", "event_id"]).cumcount()
    top2 = opp[opp["rk"] <= 1]
    out = top2.groupby(["match_id", "event_id"]).agg(n_line_detected=("is_detected", "sum"))
    out["line_x"] = top2[top2["rk"] == 1].set_index(["match_id", "event_id"])["x"]
    out["n_opp"] = opp.groupby(["match_id", "event_id"]).size()
    return out.reset_index()


def build_options(p: pd.DataFrame, pl: pd.DataFrame) -> pd.DataFrame:
    pl = pl.merge(p[["match_id", "event_id"]], on=["match_id", "event_id"])
    line = opponent_line(pl)
    o = pl[pl["is_attacker"] & ~pl["is_passer"]].drop(columns=["is_attacker", "is_passer"])
    o = o.merge(p[["match_id", "event_id", "ball_x", "passer_x", "passer_y", "pass_outcome", "player_targeted_id",
                   "after_restart"]], on=["match_id", "event_id"]).merge(line, on=["match_id", "event_id"])
    ref_x = o["ball_x"].fillna(o["passer_x"])
    beyond = (o["x"] > 0) & (o["x"] > o["line_x"])
    o["offside"] = beyond & (o["x"] > ref_x)
    o["offside_passer_x_variant"] = beyond & (o["x"] > o["passer_x"])
    dx, dy = o["x"] - o["passer_x"], o["y"] - o["passer_y"]
    o["dist"] = np.hypot(dx, dy)
    o["angle"] = np.degrees(np.arctan2(dy, dx))  # 0 = straight towards the opponent goal (+x)
    o["band"] = pd.cut(o["dist"], BANDS, labels=BAND_LABELS, right=False)
    a = o["angle"].abs()
    a1, a2 = P.STEP2_ANGLE_BUCKETS_DEG.value
    o["angle_bucket"] = np.select([a < a1, a <= a2], ["forward", "lateral"], "backward")
    # pitch thirds from each match's real length (GEOMETRY; was a fixed 17.5 m before 11-10-2026)
    tx = o["match_id"].map({m: P.third_x(load_match(int(m))["pitch_length"]) for m in o["match_id"].unique()})
    o["x_zone"] = np.select([o["x"] < -tx, o["x"] <= tx], ["def_third", "mid_third"], "att_third")
    ay = o["y"].abs()
    y1, y2 = P.STEP2_ABSY_BUCKETS_M.value
    o["absy_bucket"] = np.select([ay < y1, ay < y2], [f"0-{y1}", f"{y1}-{y2}"], f"{y2}+")
    return o


def receiver_gate(p: pd.DataFrame, o: pd.DataFrame) -> pd.DataFrame:
    rec = o[o["is_receiver"]].set_index(["match_id", "event_id"])
    q = p.set_index(["match_id", "event_id"])
    q = q[q["player_targeted_id"].notna()]
    in_trk = q.index.isin(rec.index)
    off = rec["offside"].reindex(q.index).fillna(False).astype(bool).to_numpy()
    q = q.assign(status=np.select([~in_trk, off], ["receiver_not_on_pitch_as_teammate", "removed_by_offside"],
                                  "in_option_set"))
    rows = []
    for name, g in [("all", q), ("successful", q[q["pass_outcome"] == "successful"]),
                    ("unsuccessful", q[q["pass_outcome"] == "unsuccessful"])]:
        r = {"subset": name, "n_passes_with_receiver": len(g)}
        for st in ["in_option_set", "receiver_not_on_pitch_as_teammate", "removed_by_offside"]:
            r[f"n_{st}"] = int((g["status"] == st).sum())
            r[f"pct_{st}"] = 100 * (g["status"] == st).mean()
        rows.append(r)
    rows.append({"subset": "base passes without player_targeted_id",
                 "n_passes_with_receiver": int(p["player_targeted_id"].isna().sum())})
    return pd.DataFrame(rows)


def offside_fp(o: pd.DataFrame) -> pd.DataFrame:
    r = o[o["is_receiver"] & (o["pass_outcome"] == "successful")].copy()
    r["passer_x_band"] = pd.cut(r["passer_x"], PASSER_X_BANDS, labels=PASSER_X_LABELS)
    rows = []

    def add(by, level, g):
        rows.append({"by": by, "level": str(level), "n_completed": len(g),
                     "n_flagged_offside": int(g["offside"].sum()), "pct_flagged_offside": 100 * g["offside"].mean(),
                     "n_flagged_passer_x_variant": int(g["offside_passer_x_variant"].sum()),
                     "pct_flagged_passer_x_variant": 100 * g["offside_passer_x_variant"].mean(),
                     "pct_receiver_beyond_line_own_half_excluded": 100 * ((g["x"] > 0) & (g["x"] > g["line_x"])).mean(),
                     "flagged_median_margin_beyond_line_m": (g["x"] - g["line_x"])[g["offside"]].median(),
                     "flagged_pct_margin_lt_1m": 100 * ((g["x"] - g["line_x"])[g["offside"]] < MARGIN_M).mean()})
    add("all", "all", r)
    for col in ["n_line_detected", "passer_x_band", "after_restart"]:
        for lv, g in r.groupby(col, observed=True):
            add(col, lv, g)
    return pd.DataFrame(rows)


def sc_cross(p: pd.DataFrame, o: pd.DataFrame, po: pd.DataFrame):
    """Link SkillCorner passing options to base passes; returns (link checks, cross summary, per-candidate PO flags)."""
    po = po.rename(columns={"event_id": "po_event_id", "associated_player_possession_event_id": "event_id"})
    for c in ["targeted", "received", "predicted_passing_option", "passing_option_at_pass_moment"]:
        po[c] = po[c].astype("boolean")
    keys = p[["match_id", "event_id", "player_id", "player_targeted_id", "frame",
              "targeted_passing_option_event_id"]].rename(columns={"player_id": "passer_id", "frame": "pass_frame"})
    lk = po.merge(keys, on=["match_id", "event_id"])
    n_base = len(p)
    tgt = lk[lk["targeted"].fillna(False)]
    n_tgt = tgt.groupby(["match_id", "event_id"]).size()
    checks = {
        "n_base_passes": n_base,
        "n_po_all_matches": len(po),
        "n_po_linked_to_base_passes": len(lk),
        "pct_base_passes_with_ge1_po": 100 * lk.groupby(["match_id", "event_id"]).ngroups / n_base,
        "pct_base_passes_with_exactly1_targeted_po": 100 * (n_tgt == 1).sum() / n_base,
        "n_base_passes_with_gt1_targeted_po": int((n_tgt > 1).sum()),
        "pct_targeted_po_player_eq_player_targeted_id": 100 * (tgt["player_id"] == tgt["player_targeted_id"]).mean(),
        "pct_targeted_po_id_eq_pass_targeted_passing_option_event_id":
            100 * (tgt["po_event_id"] == tgt["targeted_passing_option_event_id"]).mean(),
        "pct_targeted_po_frame_end_eq_pass_frame": 100 * (tgt["frame_end"] == tgt["pass_frame"]).mean(),
        "pct_po_player_is_passer": 100 * (lk["player_id"] == lk["passer_id"]).mean(),
        "pct_po_frame_end_le_pass_frame": 100 * (lk["frame_end"] <= lk["pass_frame"]).mean(),
        "pct_po_score_ge06_eq_predicted": 100 * ((lk["passing_option_score"] >= SC_SCORE)
                                                 == lk["predicted_passing_option"].fillna(False)).mean(),
        "n_po_not_targeted_score_lt06": int((~lk["targeted"].fillna(False) & (lk["passing_option_score"] < SC_SCORE)).sum()),
        "n_po_targeted_score_lt06": int((lk["targeted"].fillna(False) & (lk["passing_option_score"] < SC_SCORE)).sum()),
        "n_po_score_null": int(lk["passing_option_score"].isna().sum()),
        "pct_po_at_pass_moment": 100 * lk["passing_option_at_pass_moment"].fillna(False).mean(),
        "pct_po_received_implies_targeted": 100 * lk.loc[lk["received"].fillna(False), "targeted"].fillna(False).mean(),
        "n_dup_po_same_player_same_pass": int(lk.duplicated(["match_id", "event_id", "player_id"]).sum()),
    }
    # PO team vs passing team
    lk2 = lk.merge(p[["match_id", "event_id", "team_id"]].rename(columns={"team_id": "pass_team"}),
                   on=["match_id", "event_id"])
    checks["pct_po_same_team_as_passer"] = 100 * (lk2["team_id"] == lk2["pass_team"]).mean()

    defs = {"score_ge06": lk["passing_option_score"] >= SC_SCORE,
            "predicted": lk["predicted_passing_option"].fillna(False).astype(bool),
            "score_ge06_and_at_pass_moment": (lk["passing_option_score"] >= SC_SCORE)
            & lk["passing_option_at_pass_moment"].fillna(False).astype(bool),
            "any_po_incl_targeted": pd.Series(True, index=lk.index)}
    q = p[p["player_targeted_id"].notna()]
    our = o[~o["offside"]]
    rows = []
    for name, m in defs.items():
        real = lk[m.to_numpy()]
        hit = real[real["player_id"] == real["player_targeted_id"]].groupby(["match_id", "event_id"]).size()
        idx = q.set_index(["match_id", "event_id"]).index
        hit_q = idx.isin(hit.index)
        n_per_pass = real.groupby(["match_id", "event_id"]).size().reindex(
            p.set_index(["match_id", "event_id"]).index, fill_value=0)
        cand = our.merge(real[["match_id", "event_id", "player_id"]].drop_duplicates(),
                         on=["match_id", "event_id", "player_id"], how="left", indicator=True)
        real_u = real[["match_id", "event_id", "player_id"]].drop_duplicates()
        back = real_u.merge(our[["match_id", "event_id", "player_id"]], how="left", indicator=True)
        succ = (q["pass_outcome"] == "successful").to_numpy()
        rows.append({"po_definition": name,
                     "pct_receiver_among_sc_options_all": 100 * hit_q.mean(),
                     "pct_receiver_among_sc_options_successful": 100 * hit_q[succ].mean(),
                     "pct_receiver_among_sc_options_unsuccessful": 100 * hit_q[~succ].mean(),
                     "mean_sc_options_per_pass": n_per_pass.mean(),
                     "median_sc_options_per_pass": n_per_pass.median(),
                     "pct_passes_with_0_sc_options": 100 * (n_per_pass == 0).mean(),
                     "mean_our_option_set_size": our.groupby(["match_id", "event_id"]).size().mean(),
                     "mean_our_teammates_before_offside": o.groupby(["match_id", "event_id"]).size().mean(),
                     "pct_our_candidates_that_are_sc_options": 100 * (cand["_merge"] == "both").mean(),
                     "pct_sc_options_in_our_set": 100 * (back["_merge"] == "both").mean()})
    # per-candidate flags: keep the highest-score PO when a player has several in one possession
    best = lk.sort_values("passing_option_score", ascending=False).drop_duplicates(["match_id", "event_id", "player_id"])
    flags = best[["match_id", "event_id", "player_id", "po_event_id", "passing_option_score",
                  "predicted_passing_option", "passing_option_at_pass_moment", "targeted", "xpass_completion"]]
    flags = flags.rename(columns={"po_event_id": "sc_po_event_id", "passing_option_score": "sc_po_score",
                                  "predicted_passing_option": "sc_po_predicted",
                                  "passing_option_at_pass_moment": "sc_po_at_pass_moment",
                                  "targeted": "sc_po_targeted", "xpass_completion": "sc_xpass_completion"})
    return pd.Series(checks), pd.DataFrame(rows), flags


def extrapolation_by_band(o: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_rec = o["is_receiver"].sum()
    for band, g in o.groupby("band", observed=True):
        und = g[~g["is_detected"]]
        r = g[g["is_receiver"]]
        rows.append({"band": band, "n_options": len(g), "pct_options": 100 * len(g) / len(o),
                     "pct_undetected": 100 * (~g["is_detected"]).mean(),
                     "tsd_median_undetected_s": und["time_since_detection"].median(),
                     "tsd_p90_undetected_s": und["time_since_detection"].quantile(.9),
                     "pct_undetected_never_detected_before": 100 * und["time_since_detection"].isna().mean(),
                     "n_chosen": len(r), "pct_of_chosen_in_band": 100 * len(r) / n_rec,
                     "pct_options_chosen": 100 * len(r) / len(g),
                     "pct_chosen_undetected": 100 * (~r["is_detected"]).mean(),
                     "completion_rate_chosen": 100 * (r["pass_outcome"] == "successful").mean()})
    return pd.DataFrame(rows)


FACTORS = {"angle_bucket": "forward", "x_zone": "mid_third", "absy_bucket": "0-10"}
MIN_LEVEL_N = P.STEP2_MIN_LEVEL_N.value


def missingness(o: pd.DataFrame):
    tab, eff = [], []
    for pop_name, pop in [("candidates", o), ("receivers", o[o["is_receiver"]])]:
        for band, g in pop.groupby("band", observed=True):
            g = g.assign(undet=(~g["is_detected"]).astype(int))
            for f in FACTORS:
                for lv, h in g.groupby(f):
                    tab.append({"population": pop_name, "band": band, "factor": f, "level": lv, "n": len(h),
                                "pct_undetected": 100 * h["undet"].mean()})
            # drop sparse levels so the design stays estimable; their counts are still in the table above
            for f in FACTORS:
                cnt = g[f].value_counts()
                g = g[g[f].isin(cnt[cnt >= MIN_LEVEL_N].index)]
            terms = [f"C({f}, Treatment('{ref}'))" for f, ref in FACTORS.items()
                     if g[f].nunique() > 1 and ref in set(g[f])]
            if not terms or g["undet"].nunique() < 2:
                continue
            try:
                m = smf.logit("undet ~ " + " + ".join(terms), data=g).fit(
                    disp=0, cov_type="cluster", cov_kwds={"groups": g["match_id"].to_numpy()})
            except Exception as e:  # noqa: BLE001 - separation or singular design: record and move on
                eff.append({"population": pop_name, "band": band, "error": str(e)[:120]})
                continue
            for f, ref in FACTORS.items():
                if not any(t.startswith(f"C({f},") for t in terms):
                    continue
                names = [n for n in m.params.index if n.startswith(f"C({f},")]
                wald = m.wald_test(" , ".join(f"{n} = 0" for n in names), scalar=True) if names else None
                base_pred = m.predict(g.assign(**{f: ref})).mean()
                for lv in sorted(set(g[f]) - {ref}):
                    cname = f"C({f}, Treatment('{ref}'))[T.{lv}]"
                    eff.append({"population": pop_name, "band": band, "n": len(g), "factor": f, "level": lv,
                                "reference": ref, "n_level": int((g[f] == lv).sum()),
                                "ame_pp_vs_reference": 100 * (m.predict(g.assign(**{f: lv})).mean() - base_pred),
                                "raw_diff_pp": 100 * (g.loc[g[f] == lv, "undet"].mean() - g.loc[g[f] == ref, "undet"].mean()),
                                "coef_p_cluster_match": m.pvalues.get(cname, np.nan),
                                "factor_wald_p_cluster_match": float(wald.pvalue) if wald is not None else np.nan})
    return pd.DataFrame(tab), pd.DataFrame(eff)


def receptions(rc: pd.DataFrame, o: pd.DataFrame):
    rc = rc.merge(o.loc[o["is_receiver"], ["match_id", "event_id", "x", "y", "dist", "band", "is_detected"]],
                  on=["match_id", "event_id"])
    # The receiver's next player_possession is the reception only if it starts soon after the pass; in ~7% of
    # completed passes it starts much later (median 92 s), i.e. the reception has no possession of its own.
    rc["rec_ok"] = rc["rec_lag_frames"] <= MAX_REC_LAG_FRAMES
    for k in OFFSETS:
        rc.loc[~rc["rec_ok"], [f"x_trk_{k}", f"y_trk_{k}"]] = np.nan
    # frame check: where is the tracking receiver closest to the event reception location?
    chk = []
    for k in OFFSETS:
        d = np.hypot(rc[f"x_trk_{k}"] - rc["x_rec_event"], rc[f"y_trk_{k}"] - rc["y_rec_event"])
        dm = np.hypot(rc[f"x_trk_{k}"] + rc["x_rec_event"], rc[f"y_trk_{k}"] + rc["y_rec_event"])  # mirrored frame
        chk.append({"offset_frames_from_next_possession_start": k, "n": int(d.notna().sum()),
                    "n_excluded_next_possession_gt_5s": int((~rc["rec_ok"]).sum()),
                    "median_dist_m": d.median(), "p90_dist_m": d.quantile(.9), "pct_lt_1m": 100 * (d[d.notna()] < MARGIN_M).mean(),
                    "median_dist_if_mirrored_m": dm.median()})
    chk = pd.DataFrame(chk)
    rc["disp_event"] = np.hypot(rc["x_rec_event"] - rc["x"], rc["y_rec_event"] - rc["y"])
    rc["disp_tracking"] = np.hypot(rc["x_trk_0"] - rc["x"], rc["y_trk_0"] - rc["y"])
    rows = []
    for band, g in [("all", rc)] + list(rc.groupby("band", observed=True)):
        r = {"band": band, "n_completed": len(g), "n_with_event_reception": int(g["disp_event"].notna().sum())}
        for src in ["event", "tracking"]:
            d = g[f"disp_{src}"]
            r.update({f"{src}_median_m": d.median(), f"{src}_p75_m": d.quantile(.75), f"{src}_p90_m": d.quantile(.9),
                      f"{src}_pct_gt5m": 100 * (d[d.notna()] > DISP_M).mean()})
        r["median_rec_lag_s"] = g.loc[g["rec_ok"], "rec_lag_frames"].median() / 10
        rows.append(r)
    return rc, chk, pd.DataFrame(rows)


def main():
    p = base_passes()
    pl = pd.read_parquet(OUTPUT_DIR / "cache" / f"{S1}_players.parquet")
    o = build_options(p, pl)
    print(f"base passes {len(p)}; candidates {len(o)}; opponents per pass {o['n_opp'].unique()}")

    with ProcessPoolExecutor(P.STEP1_N_WORKERS.value) as ex:
        res = list(ex.map(per_match, match_ids()))
    po = pd.concat([r[0] for r in res], ignore_index=True)
    rc = pd.concat([r[1] for r in res], ignore_index=True)
    rc = add_missing_rec_cols(rc)
    rc = rc.merge(p[["match_id", "event_id"]], on=["match_id", "event_id"])  # completed base passes only
    if FRAME == "contact":  # reception lag from the decision (contact) frame, not from the event frame_end
        rc = rc.merge(p[["match_id", "event_id", "frame"]], on=["match_id", "event_id"])
        rc["rec_lag_frames"] = rc["rec_frame"] - rc.pop("frame")

    gate = receiver_gate(p, o)
    fp = offside_fp(o)
    checks, cross, flags = sc_cross(p, o, po)
    o = o.merge(flags, on=["match_id", "event_id", "player_id"], how="left")
    o["sc_po"] = o["sc_po_event_id"].notna()
    band_tab = extrapolation_by_band(o[~o["offside"]])
    miss_tab, miss_eff = missingness(o[~o["offside"]])
    rc, frame_chk, disp = receptions(rc, o)

    cols = ["match_id", "event_id", "player_id", "x", "y", "vx", "vy", "is_detected", "time_since_detection", "dist",
            "angle", "band", "angle_bucket", "x_zone", "absy_bucket", "line_x", "n_line_detected", "offside",
            "offside_passer_x_variant", "is_receiver", "pass_outcome", "sc_po", "sc_po_event_id", "sc_po_score",
            "sc_po_predicted", "sc_po_at_pass_moment", "sc_po_targeted", "sc_xpass_completion"]
    o[cols].to_parquet(OUTPUT_DIR / "cache" / f"{PFX}_options.parquet")
    rc.drop(columns=["band"]).assign(band=rc["band"].astype(str)).to_parquet(
        OUTPUT_DIR / "cache" / f"{PFX}_receptions.parquet")
    gate.to_csv(OUTPUT_DIR / f"{PFX}_receiver_gate.csv", index=False)
    fp.to_csv(OUTPUT_DIR / f"{PFX}_offside_fp.csv", index=False)
    checks.to_csv(OUTPUT_DIR / f"{PFX}_sc_link_check.csv", header=["value"])
    cross.to_csv(OUTPUT_DIR / f"{PFX}_sc_cross.csv", index=False)
    band_tab.to_csv(OUTPUT_DIR / f"{PFX}_extrapolation_by_band.csv", index=False)
    miss_tab.to_csv(OUTPUT_DIR / f"{PFX}_missingness_within_band.csv", index=False)
    miss_eff.to_csv(OUTPUT_DIR / f"{PFX}_missingness_regression.csv", index=False)
    disp.to_csv(OUTPUT_DIR / f"{PFX}_receiver_displacement.csv", index=False)
    frame_chk.to_csv(OUTPUT_DIR / f"{PFX}_reception_frame_check.csv", index=False)

    pd.set_option("display.width", 250)
    for name, t in [("receiver gate", gate), ("offside FP (completed)", fp), ("SC link checks", checks),
                    ("SC cross", cross), ("extrapolation by band", band_tab), ("reception frame check", frame_chk),
                    ("receiver displacement", disp)]:
        print(f"\n== {name}\n{t.round(2).to_string()}")
    print("\n== missingness regression (AME, pp)")
    print(miss_eff.round(3).to_string(index=False))


if __name__ == "__main__":
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--frame", default="event", choices=["event", "contact"])
    _a = _ap.parse_args()
    if _a.frame != FRAME:
        os.environ["AC_FRAME"] = _a.frame
        FRAME = _a.frame
        S1, PFX = (f"step1c{TAG}", f"step2c{TAG}") if FRAME == "contact" else ("step1", "step2")
    main()
