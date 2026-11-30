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
           Rule v3 (28-11-2026): FIGURE_1 = README_FIG1_CASE while it is eligible and its regret is not below the
           rank-1 regret beyond the run-to-run noise (one-sided test at STEP5_CI_LEVEL of the gap to rank 1, per-run
           SD README_FIG1_NOISE_SCALE * regret ** README_FIG1_NOISE_POWER / sqrt(2) for each pass); otherwise rank 1,
           flagged.
           -> outputs/figures/fig1_case_choice.csv
  fig1   : still frame at the decision frame (PNG) + short GIF of the FIGURE_1 case of fig1_case_choice.csv (or of
           rank --rank of the v2 table, for the owner's review) -> outputs/figures/fig1_case.png/.gif. Display rule v4
           (docs/notes/fig1_selection_rule.md): every option with P and EV (turn time), ◆ chosen, ★ best by EV, the
           best under each preset of README_FIG1_PRESETS (public API evaluate_pass) and a table of their EV cost; the
           best option without turn time is one line under the table
  candidates : PNG + GIF of the top README_FIG1_N_CANDIDATES -> outputs/figures/fig1_candidates/
  fig2   : the two pre-chosen profile figures side by side -> outputs/figures/fig2_profiles.png

Reads only cached outputs (no model is fitted); reuses the tracking loader, pass context and palette of step5_animate.
"""
import _paths  # noqa: F401
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import step5_animate as A
from analytics_cup import evaluate_pass
from analytics_cup import params as P
from analytics_cup.tracking import tracking_arrays

CACHE, OUT, KEYS = A.CACHE, A.OUT, A.KEYS
FDIR = OUT / "figures"
SEL = FDIR / "fig1_case_selection.csv"
CHOICE = FDIR / "fig1_case_choice.csv"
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


def stage_select(_a):
    e, common = regret_table(options(), pass_table(), passer_orientation())
    # superseded v1 rule: uniform draw among the same eligible set, kept for the record
    rng = np.random.default_rng(P.README_FIG1_SEED.value)
    k = int(rng.integers(len(e)))
    old = e.iloc[[k]].assign(rule="superseded_random_draw", draw_index=k, seed=P.README_FIG1_SEED.value)
    # v2 rule
    r, n_excl = rank_v2(e, P.README_FIG1_EXCLUDE.value)
    old["rank"] = int((r["regret"] > old["regret"].iloc[0]).sum()) + 1  # its position under v2, for the record
    top = r.head(P.README_FIG1_N_CANDIDATES.value).drop(columns="rank").assign(rule="v2_regret_rank")
    top["rank"] = np.arange(1, len(top) + 1)
    out = pd.concat([top, old], ignore_index=True).assign(n_excluded_known_fault=n_excl, n_eligible_v2=len(r), **common)
    FDIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(SEL, index=False)
    ch = choose_case(r, tuple(P.README_FIG1_CASE.value), P.STEP5_CI_LEVEL.value, P.README_FIG1_NOISE_SCALE.value,
                     P.README_FIG1_NOISE_POWER.value)
    ch.to_frame().T.to_csv(CHOICE, index=False)
    print(out[["rule", "rank"] + KEYS + ["best_noturn", "best_turn", "chosen_player", "EV_noturn_best0",
                                       "EV_turn_best0", "EV_turn_best", "regret", "P_noturn_best0",
                                       "P_turn_best0"]].to_string())
    print("regret quantiles (eligible v2):", r["regret"].quantile([0.5, 0.9, 0.99]).round(4).to_dict())
    print(common, "excluded known fault:", n_excl, "eligible v2:", len(r))
    print(f"FIGURE_1: {ch['match_id']} {ch['event_id']} ({ch['selected_by']}; frozen rank {ch['frozen_rank']}; "
          f"{ch['frozen_check']})")
    if ch["selected_by"] != "frozen_case":
        print(f"WARNING: FIGURE_1 is not README_FIG1_CASE {tuple(P.README_FIG1_CASE.value)}; the README caption and the "
              f"video narration describe that case and must be re-read")
    assert common["share_best_matches_pipeline"] == 1.0, "option set differs from the pipeline's best_player_ev"


def _overlap(a, b):
    """Overlap area of two pixel boxes (x0, y0, x1, y1)."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def place_labels(fig, ax, items, obstacles, bounds):
    """Collision-avoiding label placement (display only; no data is changed).

    items: dicts with key, anchor (data xy), text, kw (ax.text kwargs), pref (preferred direction, rad), in priority
    order. obstacles: list of (pixel box, weight). bounds: pixel box every label must stay inside (the pitch, so labels
    never reach the colour bar or the legend below). Greedy: each label tries centres on 32 rays around its anchor at
    increasing distance and takes the cheapest (overlap with obstacles, with placed labels at 1e4 per pixel, guide line
    crossings, distance, deviation from the preferred direction); earlier (important) labels are thus not covered by
    later ones. Returns {key: (x, y, leader, ex, ey)} in data coordinates (centre, whether a guide line is needed, where
    it meets the box); computed once per figure, so every GIF frame reuses the same positions.
    """
    r = fig.canvas.get_renderer()
    to_px, to_data = ax.transData.transform, ax.transData.inverted().transform
    placed, out = [], {}
    for it in items:
        t = ax.text(0, 0, it["text"], **it["kw"])
        e = t.get_window_extent(r)
        t.remove()
        pad = 0.15 * it["kw"]["fontsize"] * fig.dpi / 72 + 5  # bbox pad + gap (rendering at another dpi differs)
        hw, hh = e.width / 2 + pad, e.height / 2 + pad
        x0, y0 = to_px(it["anchor"])
        best = None
        for th in it["pref"] + np.linspace(0, 2 * np.pi, 32, endpoint=False):
            c_, s_ = np.cos(th), np.sin(th)
            dmin = min(hw / max(abs(c_), 1e-9), hh / max(abs(s_), 1e-9)) + 4  # anchor just outside the box
            dev = abs((th - it["pref"] + np.pi) % (2 * np.pi) - np.pi)
            for k in range(12):
                d = dmin + k * 0.5 * hh
                cx, cy = x0 + d * c_, y0 + d * s_
                b = (cx - hw, cy - hh, cx + hw, cy + hh)
                if b[0] < bounds[0] or b[1] < bounds[1] or b[2] > bounds[2] or b[3] > bounds[3]:
                    continue
                cost = sum(w * _overlap(b, ob) for ob, w in obstacles) + 1e4 * sum(_overlap(b, q) for q in placed)
                ex, ey = x0 + (d - dmin + 4) * c_, y0 + (d - dmin + 4) * s_  # where a guide line meets the box
                for u in np.arange(6.0, d - dmin, 6.0):  # guide line: must not cross labels, avoid markers
                    lb = (x0 + u * c_ - 1, y0 + u * s_ - 1, x0 + u * c_ + 1, y0 + u * s_ + 1)
                    cost += 300 * sum(_overlap(lb, q) for q in placed) + sum(w * _overlap(lb, ob) for ob, w in obstacles)
                cost += (d - dmin) * 1.5 + dev * 6
                if best is None or cost < best[0]:
                    best = (cost, cx, cy, d - dmin, ex, ey)
        if best is None:  # no in-bounds slot (not expected on a pitch): keep the anchor rather than fail
            best = (0.0, x0, y0, 0.0, x0, y0)
        _, cx, cy, extra, ex, ey = best
        placed.append((cx - hw, cy - hh, cx + hw, cy + hh))
        out[it["key"]] = (*to_data((cx, cy)), extra > 0.25 * hh, *to_data((ex, ey)))
    return out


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


def render(s_, png, gif):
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
    rows = ([("★ best by EV", best)] + [(name.replace("_", " "), pid) for name, pid in presets.items()]
            + [("◆ chosen", rec), ("best without turn time", best0)])
    marks = {pid: [lab for lab, q in rows[1:len(presets) + 1] if q == pid] for pid in oi.index}
    summary = (f"Turn time: without it the best pass would be #{num.get(best0, '?')} (P {oi.at[best0, 'p_step3_v5']:.2f}, "
               f"EV {oi.at[best0, 'EV_noturn']:+.3f}); the passer must turn, so its P falls to "
               f"{oi.at[best0, 'p_turn']:.2f} (EV {oi.at[best0, 'EV']:+.3f}).")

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
        ax.set_position([0.02, 0.255, 0.85, 0.655])
        fig.suptitle(f"{home} vs {away}, min {int(ctx.get('minute_start', s_['minute_start']))}: passer "
                     f"#{num.get(passer, '?')} (attacking left to right)\n"
                     f"Every pass he could have made (P = chance it arrives, EV = expected value) and the best pass "
                     f"under each priority", fontsize=11)
        ax.text(0.5, -0.01, "★ best by EV   ◆ chosen pass   black arrow: estimated passer orientation   hollow "
                "marker: extrapolated position", transform=ax.transAxes, fontsize=8, va="top", ha="center")
        tax = fig.add_axes([0.17, 0.055, 0.62, 0.155])
        tax.axis("off")
        cells = [[lab, f"#{num.get(pid, '?')}", f"{oi.at[pid, 'p_turn']:.2f}", f"{oi.at[pid, 'EV']:+.3f}",
                  f"{oi.at[best, 'EV'] - oi.at[pid, 'EV']:.3f}"] for lab, pid in rows]
        tb = tax.table(cellText=cells, colLabels=["", "pass to", "P", "EV", "EV cost vs best by EV"],
                       cellLoc="center", colLoc="center", loc="center", colWidths=[0.30, 0.13, 0.11, 0.13, 0.33])
        tb.auto_set_font_size(False)
        tb.set_fontsize(8.5)
        for (r_, c_), cell in tb.get_celld().items():
            cell.set_edgecolor("#bbbbbb")
            if r_ == 0:
                cell.set_text_props(fontweight="bold")
            elif cells[r_ - 1][0].startswith("◆"):
                cell.set_facecolor("#eaf6f1")
            elif r_ <= len(presets) + 1:
                cell.set_facecolor("#fdf3e1")
        fig.text(0.48, 0.022, summary, fontsize=8.5, va="center", ha="center")
        cax = fig.add_axes([0.895, 0.28, 0.015, 0.6])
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
    return t[t["rule"] == "v2_regret_rank"].astype({"rank": int}).set_index("rank")


def stage_fig1(a):
    s_ = pd.read_csv(CHOICE, dtype={"event_id": str}).iloc[0] if a.rank is None else _ranked().loc[a.rank]
    render(s_, FDIR / "fig1_case.png", FDIR / "fig1_case.gif")


def stage_candidates(_a):
    d = FDIR / "fig1_candidates"
    d.mkdir(parents=True, exist_ok=True)
    for k, s_ in _ranked().iterrows():
        stem = f"rank{k}_{int(s_['match_id'])}_{s_['event_id']}"
        render(s_, d / f"{stem}.png", d / f"{stem}.gif")


def stage_fig2(_a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    ims = [Image.open(OUT / "profiles" / "figures" / f"profile_{p}.png").convert("RGB") for p in PROFILE_IDS]
    fig, axs = plt.subplots(1, 2, figsize=(16, 16 * max(i.height / i.width for i in ims) / 2))
    for ax, im in zip(axs, ims):
        ax.imshow(im)
        ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.02)
    fig.savefig(FDIR / "fig2_profiles.png", dpi=150)
    plt.close(fig)
    shutil.copyfile(OUT / "profiles" / "figures" / f"profile_{PROFILE_IDS[0]}.png", FDIR / f"profile_{PROFILE_IDS[0]}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("select", "fig1", "candidates", "fig2"), required=True)
    ap.add_argument("--rank", type=int, default=None,
                    help="render this rank of the v2 table instead of the rule-v3 case (owner's review only)")
    a = ap.parse_args()
    FDIR.mkdir(parents=True, exist_ok=True)
    {"select": stage_select, "fig1": stage_fig1, "candidates": stage_candidates, "fig2": stage_fig2}[a.stage](a)


if __name__ == "__main__":
    main()
