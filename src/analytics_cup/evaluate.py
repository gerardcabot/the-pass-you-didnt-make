"""Public API: every pass option of a pass, or of every pass of a possession, as one tidy table, and a pitch plot.

    from analytics_cup import evaluate_pass, evaluate_possession, plot_pass
    t = evaluate_possession(1886347, event_id="8_100", outputs="path/to/outputs")
    plot_pass(1886347, "8_100", table=t, outputs="path/to/outputs")

One row per teammate of the passer (the ten pass options), with the pass-level values repeated on each row. Columns:
PASS_COLUMNS, OPTION_COLUMNS (see their docstrings below), then dim_<name> for every dimension that has values
(analytics_cup.dimensions: ev is the only VALUE dimension; receiver_pressure and progression are PREFERENCE profile
columns), priority_score, is_best_priority, ev_cost, follows_priority and ev_cost_of_choice_vs_priority (the
priorities: analytics_cup.dimensions, params.API_PRIORITY_PRESETS, API_COACH_PRESETS and API_PRIORITY_SCALE).
Coordinates are metres in the attacking frame (the passer's team attacks towards +x, origin at the centre spot).

Mode 1, precomputed (implemented): reads the cached outputs of the frozen chain (<outputs>/cache, written by
run_all.py; `outputs` defaults to OUTPUT_DIR of .env), so it is fast and fits nothing. It covers the 15 572 open-play
passes the chain evaluates; any other event raises ValueError. Every call checks that the cached files agree with each
other (EV rebuilt from P, f and the three values; D rebuilt from EV and pi; the best option; receiver pressure rebuilt
from the pi' file's distance) and raises RuntimeError if they come from different runs. Names, shirt numbers and
possessions read the SkillCorner open data (`opendata`, default OPENDATA_DIR); without it names are missing and
evaluate_possession cannot group passes.

Mode 2, a match outside the run (analytics_cup.newmatch.evaluate_new_match, design docs/notes/api_mode2.md): the run
writes a model bundle (run_all.py stage `bundle`, pipeline/model_bundle.py) with every fitted artefact and run-level
quantity; a raw match folder is built by the chain's per-match code on a scratch run folder and predicted with every
fold model (the mean of the K fold tables, with their SD), a match of the run with its own fold's models. Same columns
as here; no_good_option, viable and the perception columns are missing.
"""
import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import params as P
from .coach import CoachModel, coach_choice
from .dimensions import (OptionFunction, add_dimension_columns, add_priority_columns, dimension_scales, is_group_max,
                         needs_scales, receiver_pressure, registry_key, resolve_priorities, value_dimension,
                         weighted_dimensions)

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap, Normalize
    from mplsoccer import Pitch

KEYS = ["match_id", "event_id"]
OKEYS = KEYS + ["player_id"]
Priorities = str | Mapping[str, float] | CoachModel

PASS_COLUMNS = ["match_id", "event_id", "period", "frame", "minute", "team_id", "passer_id", "passer_name",
                "pass_outcome", "ball_x", "ball_y", "goal_x", "d_pass", "ev_typical", "no_good_option",
                "no_good_option_kind", "perception_chosen_scanned", "perception_n_scanned"]
"""Pass level: frame = contact (decision) frame; ball_x, ball_y = the ball there (the pass origin of step 4's states);
goal_x = x of the opponent goal centre (half the pitch length, params.API_GOAL_FILE); d_pass = D (EV of the chosen
option minus the pi-weighted mean EV of the option set, i.e. what a typical player gets on average); ev_typical = that
mean; no_good_option = the headline support verdict (max EV of the option set below its out-of-fold conditional
STEP5_SUPPORT_Q_MAIN quantile); no_good_option_kind = few_viable_lines (fewer viable options than the conditional
median) or lines_lead_nowhere; perception_* = the chosen option was in the passer's head field of view, and how many
options were (pose matches only)."""

OPTION_COLUMNS = ["receiver_id", "receiver_name", "receiver_number", "is_option", "offside", "chosen", "x", "y",
                  "dest_x", "dest_y", "p_success", "p_success_no_turn", "p_executable", "v_success", "v_loss",
                  "v_not_executed", "ev", "pi", "d_if_chosen", "is_best_ev", "viable", "turn_delay_s",
                  "def_dist_at_reception", "def_dist_at_reception_cv"]
"""Option level: is_option = in the option set the score compares (offside non-chosen options are not); x, y =
teammate at the decision frame; dest_x, dest_y = hypothetical reception point; p_success = P(success) with the
passer's turn time; p_success_no_turn = the same without it; p_executable = f, the probability the pass can be executed
at all; v_success, v_loss, v_not_executed = state values after a completed pass, a lost pass (the opponent's value) and
a pass that cannot be executed; ev = p_executable (p_success v_success + (1 - p_success) v_loss) + (1 - p_executable)
v_not_executed; pi = typical-player choice probability; d_if_chosen = ev - ev_typical (the D this option would have
scored); is_best_ev = highest ev of the option set; viable = p_success p_executable above the viability line;
turn_delay_s = expected release delay of the passer's turn towards this option; def_dist_at_reception = distance (m)
from the reception point to the nearest defender once every player is advanced to the ball's arrival by the learned
motion (step 4 iii states); def_dist_at_reception_cv = the same distance once every player is advanced at constant
velocity for the flight time (params.PI_CTX_STATES, ii2: the distance pi' and dim_receiver_pressure use, read from the
step5_gate --stage pictx file params.PI_CTX_FILE)."""

BASE_COLUMNS = PASS_COLUMNS + OPTION_COLUMNS


def evaluate_pass(match_id: int, event_id: str | None = None, *, frame: int | None = None,
                  priorities: Priorities = "ev", outputs: str | Path | None = None,
                  opendata: str | Path | None = None) -> pd.DataFrame:
    """Option table of one pass, given its dynamic-event id or a tracking frame inside its player possession.

    priorities: a preset name of params.API_PRIORITY_PRESETS ('ev'; 'typical' = the normal player, the pass an
    average passer would most likely make, argmax pi') / API_COACH_PRESETS ('progress' = argmax P x progression,
    'free_receiver' = argmax P x space at reception: the coach's idea in expectation, without EV or pi') or {dimension:
    weight}, weights per within-set SD of each dimension (params.API_PRIORITY_SCALE), plus optionally the term 'log_pi'
    (params.API_LOG_PI_TERM); adds
    priority_score (EPV, or nats with log_pi), is_best_priority (the best option under these priorities), ev_cost (EV
    of the best option by EV minus EV of that option), follows_priority (the chosen option is that option) and
    ev_cost_of_choice_vs_priority (EV of that option minus EV of the chosen one); dimensions.priority_compliance
    summarises the last three per player or team."""
    cache = _cache_dir(outputs)
    t = _match_table(cache, int(match_id))
    eid = _select_event(t, match_id, event_id, frame)
    return _finish(t[t["event_id"] == eid], priorities, opendata, cache)


def option_table(match_id: int | None = None, *, priorities: Priorities = "ev", outputs: str | Path | None = None,
                 opendata: str | Path | None = None) -> pd.DataFrame:
    """Option table of every evaluated pass of one match, or of every match of the run (match_id None), in frame order
    per match: the columns of evaluate_pass under `priorities` (a preset, weights or a CoachModel). The run's whole
    table is what fit_coach_model / declare_coach_model take for their scales. A match without evaluated passes
    raises ValueError."""
    cache = _cache_dir(outputs)
    if match_id is None:
        ids = sorted(int(m) for m in _match_table(cache, None)["match_id"].unique())
        return pd.concat([option_table(m, priorities=priorities, outputs=outputs, opendata=opendata) for m in ids],
                         ignore_index=True)
    t = _match_table(cache, int(match_id))
    return _finish(t.sort_values(["frame", "event_id"], kind="stable"), priorities, opendata, cache)


def evaluate_possession(match_id: int, possession: int | None = None, *, event_id: str | None = None,
                        frame: int | None = None, priorities: Priorities = "ev", outputs: str | Path | None = None,
                        opendata: str | Path | None = None) -> pd.DataFrame:
    """Option table of every evaluated pass of one possession (params.API_POSSESSION_RULE), in play order.

    Give the possession number, or the id / a tracking frame of any player possession inside it (a pass, a carry, a
    shot). Adds possession_id and pass_number (1 = first evaluated pass of the possession) after event_id. Passes the
    chain does not evaluate (set pieces, restarts) are absent."""
    if sum(a is not None for a in (possession, event_id, frame)) != 1:
        raise ValueError("give exactly one of possession, event_id or frame")
    cache = _cache_dir(outputs)
    t = _match_table(cache, int(match_id))
    poss = _possessions(_opendata_dir(opendata), int(match_id))
    if event_id is not None:
        hit = poss[poss["event_id"] == str(event_id)]
        if not len(hit):
            raise ValueError(f"event {event_id} of match {match_id} is not a player_possession of the dynamic events")
        possession = int(hit["possession_id"].iloc[0])
    elif frame is not None:
        hit = poss[(poss["frame_start"] <= frame) & (frame <= poss["frame_end"])]
        if not len(hit):
            raise ValueError(f"frame {frame} of match {match_id} is inside no player possession")
        possession = int(hit["possession_id"].iloc[-1])
    events = poss[poss["possession_id"] == int(possession)]
    if not len(events):
        raise ValueError(f"match {match_id} has no possession {possession} (1..{int(poss['possession_id'].max())})")
    events = events[events["event_id"].isin(t["event_id"])]
    if not len(events):
        raise ValueError(f"possession {possession} of match {match_id} has no pass evaluated by the chain")
    sel = t[t["event_id"].isin(events["event_id"])]
    out = _finish(sel, priorities, opendata, cache)
    order = events.assign(pass_number=np.arange(1, len(events) + 1))[["event_id", "possession_id", "pass_number"]]
    out = out.merge(order, on="event_id", how="left", validate="many_to_one")
    out = out.sort_values("pass_number", kind="stable").reset_index(drop=True)
    cols = list(out.columns)
    for c in ("pass_number", "possession_id"):
        cols.remove(c)
        cols.insert(cols.index("event_id") + 1, c)
    return out[cols]


def plot_pass(match_id: int, event_id: str, *, table: pd.DataFrame | None = None, priorities: Priorities = "ev",
              outputs: str | Path | None = None, opendata: str | Path | None = None, zoom: bool = True,
              ax: "Axes | None" = None) -> "Axes":
    """Pitch at the decision frame: every option from the passer to its reception point coloured by EV, the chosen
    pass highlighted, a star on the best option under the priorities, and around each reception point a ring whose
    radius is the distance to the nearest defender at reception (small ring = receiver under pressure).

    table: an evaluate_pass / evaluate_possession result holding this pass, built from the same `outputs` (otherwise
    the pass is evaluated here with `priorities`; with a table, its own priority columns are drawn).
    zoom: crop to the passer, his teammates and the reception points (else the whole pitch)."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    st = P.API_PLOT_STYLE.value
    if table is None:
        table = evaluate_pass(match_id, event_id, priorities=priorities, outputs=outputs, opendata=opendata)
    o = table[(table["match_id"] == int(match_id)) & (table["event_id"] == str(event_id))]
    if not len(o):
        raise ValueError(f"table has no rows for match {match_id}, event {event_id}")
    match = _match_json(_opendata_dir(opendata), int(match_id))
    if match is None:
        raise FileNotFoundError(f"{_match_dir(_opendata_dir(opendata), int(match_id))} has no match json: the pitch "
                                f"size comes from it (data/download.py)")
    pl = _read(_cache_dir(outputs), P.API_PLAYERS_FILE.value, OKEYS + ["is_attacker", "is_passer", "x", "y"],
               int(match_id))
    pl = pl[pl["event_id"] == str(event_id)]
    mates = o[["receiver_id", "x", "y"]].merge(pl, left_on="receiver_id", right_on="player_id", how="left")
    if pl["is_passer"].astype(bool).sum() != 1 or not ((mates["x_x"] == mates["x_y"])
                                                       & (mates["y_x"] == mates["y_y"])).all():
        raise ValueError(f"the players of event {event_id} in {_cache_dir(outputs)} do not match the table: was the "
                         f"table built from another outputs folder?")
    num = {int(p["id"]): p["number"] for p in match["players"]}
    pitch = _pitch(match, st)
    if ax is None:
        _, ax = pitch.draw(figsize=st["figsize"])
    else:
        pitch.draw(ax=ax)
    passer = pl[pl["is_passer"].astype(bool)].iloc[0]
    opts = o[o["is_option"]]
    norm, cmap, _ = _option_layer(ax, opts, (passer["x"], passer["y"]), st)
    for r in opts.sort_values("chosen").itertuples(index=False):
        c = cmap(norm(r.ev))
        if r.is_best_priority:
            ax.scatter([r.dest_x], [r.dest_y], s=st["marker_size"] * 2.2, marker="*", color=st["best"],
                       edgecolor="black", lw=0.6, zorder=6)
        if r.chosen or r.is_best_priority:
            tag = " / ".join(t for t, on in (("chosen", r.chosen), ("best", r.is_best_priority)) if on)
            u = np.array([r.dest_x - passer["x"], r.dest_y - passer["y"]])
            u = u / max(float(np.hypot(*u)), 1e-9)
            ha = "left" if u[0] > 0.3 else "right" if u[0] < -0.3 else "center"
            va = "bottom" if u[1] > 0.3 else "top" if u[1] < -0.3 else "center"
            ax.text(r.dest_x + st["label_offset_m"] * u[0], r.dest_y + st["label_offset_m"] * u[1],
                    f"{tag} #{num.get(int(r.receiver_id), '?')}\nEV {r.ev:+.3f}, P {r.p_success:.2f}\n"
                    f"nearest defender {r.def_dist_at_reception:.1f} m", fontsize=7, ha=ha, va=va, zorder=12,
                    bbox=dict(fc="white", ec=c, lw=0.8, alpha=0.9, boxstyle="round,pad=0.2"))
    for r in pl.itertuples(index=False):
        c = st["attacker"] if r.is_attacker else st["defender"]
        ax.scatter([r.x], [r.y], s=st["marker_size"], color=c, edgecolor="black" if r.is_passer else c,
                   lw=2.4 if r.is_passer else 0.8, zorder=8)
        ax.text(r.x, r.y, str(num.get(int(r.player_id), "")), fontsize=6.5, ha="center", va="center", color="white",
                fontweight="bold", zorder=9)
    if zoom:
        xlim, ylim = _zoom_limits(match, np.concatenate([[passer["x"]], o["x"], opts["dest_x"]]),
                                  np.concatenate([[passer["y"]], o["y"], opts["dest_y"]]), st["zoom_pad_m"])
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    plt.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.03, pad=0.01).set_label("EV")
    row = o.iloc[0]
    name = row["passer_name"] if pd.notna(row["passer_name"]) else f"player {int(row['passer_id'])}"
    verdict = pd.notna(row["no_good_option"]) and bool(row["no_good_option"])
    ax.set_title(f"{name} (#{num.get(int(row['passer_id']), '?')}), minute {int(row['minute'])}, event {event_id}: "
                 f"D = {row['d_pass']:+.3f}" + ("  (no good option)" if verdict else "")
                 + "\nattacking left to right; arrows = every option, coloured by EV", fontsize=10)
    handles = [Line2D([], [], color=st["chosen"], lw=3.6, label="chosen pass"),
               Line2D([], [], marker="*", ls="", color=st["best"], markeredgecolor="black", markersize=13,
                      label="best option under the priorities"),
               Line2D([], [], ls="--", color=st["defender"], label="ring radius = nearest defender at reception"),
               Line2D([], [], marker="o", ls="", color=st["attacker"], markeredgecolor="black", label="passer's team"),
               Line2D([], [], marker="o", ls="", color=st["defender"], label="opponents")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=7.5, frameon=False)
    return ax


def _pitch(match: dict, st: Mapping) -> "Pitch":
    """mplsoccer pitch of the match (SkillCorner coordinates, its own length and width) in the plot style."""
    from mplsoccer import Pitch
    return Pitch(pitch_type="skillcorner", pitch_length=match["pitch_length"], pitch_width=match["pitch_width"],
                 pitch_color="white", line_color=st["pitch_line"], line_zorder=1)


def _option_layer(ax: "Axes", opts: pd.DataFrame, origin: tuple[float, float], st: Mapping,
                  scale: float = 1.0) -> tuple["Normalize", "Colormap", dict[int, list["Artist"]]]:
    """Every option of opts from origin to its reception point: arrow coloured by EV (the chosen one in the chosen
    colour), dashed ring of radius def_dist_at_reception and a marker at the reception point; line widths times scale.
    Returns the EV normalisation, the colour map and the artists of each receiver."""
    import matplotlib as mpl
    from matplotlib.patches import Circle
    norm = mpl.colors.Normalize(vmin=opts["ev"].min(), vmax=opts["ev"].max())
    cmap = mpl.colormaps[st["cmap"]]
    arts: dict[int, list["Artist"]] = {}
    for r in opts.sort_values("chosen").itertuples(index=False):
        c = cmap(norm(r.ev))
        a = arts.setdefault(int(r.receiver_id), [])
        a.append(ax.annotate("", xy=(r.dest_x, r.dest_y), xytext=origin, zorder=4 if r.chosen else 3,
                             arrowprops=dict(arrowstyle="-|>", color=st["chosen"] if r.chosen else c,
                                             lw=(3.6 if r.chosen else 1.8) * scale, mutation_scale=14 * scale,
                                             alpha=0.95)))
        if np.isfinite(r.def_dist_at_reception):
            a.append(ax.add_patch(Circle((r.dest_x, r.dest_y), r.def_dist_at_reception, fill=False, ls="--",
                                         lw=0.9 * scale, color=st["defender"], alpha=st["ring_alpha"], zorder=2)))
        a.append(ax.scatter([r.dest_x], [r.dest_y], s=st["marker_size"] * 0.45, color=c, edgecolor="black",
                            lw=0.6 * scale, zorder=5))
    return norm, cmap, arts


def _zoom_limits(match: dict, xs: np.ndarray, ys: np.ndarray,
                 pad: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Axis limits around the points xs, ys with pad metres, at most pad / 2 beyond the pitch."""
    half_l, half_w = match["pitch_length"] / 2, match["pitch_width"] / 2
    return ((max(np.nanmin(xs) - pad, -half_l - pad / 2), min(np.nanmax(xs) + pad, half_l + pad / 2)),
            (max(np.nanmin(ys) - pad, -half_w - pad / 2), min(np.nanmax(ys) + pad, half_w + pad / 2)))


def _cache_dir(outputs: str | Path | None) -> Path:
    """<outputs>/cache, which must exist. The default is OUTPUT_DIR (environment or `.env`, see analytics_cup.paths)
    and needs no other variable."""
    if outputs is None:
        from .paths import output_dir
        outputs = output_dir()
        source = f"OUTPUT_DIR resolves to {outputs}"
    else:
        source = f"outputs={outputs}"
    cache = Path(outputs) / "cache"
    if not cache.is_dir():
        raise FileNotFoundError(f"{cache} is not a folder ({source}): pass outputs=<the output folder of a run_all.py "
                                f"run>, set OUTPUT_DIR, or run run_all.py")
    return cache


def _opendata_dir(opendata: str | Path | None) -> Path:
    """The SkillCorner open data folder (holds matches.json and matches/<id>/): the parameter, else OPENDATA_DIR."""
    if opendata is None:
        from .paths import required
        opendata = required("OPENDATA_DIR", alternative=", or pass opendata=<that folder>")
    return Path(opendata)


def _match_dir(opendata: Path, match_id: int) -> Path:
    return opendata / "matches" / str(match_id)


def _mtimes(files: list[Path]) -> tuple[int | None, ...]:
    return tuple(f.stat().st_mtime_ns if f.is_file() else None for f in files)


def _read(cache: Path, stem: str, columns: list[str], match_id: int | None) -> pd.DataFrame:
    """Columns of cache/<stem>.parquet for one match (None: every match)."""
    path = cache / f"{stem}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run run_all.py, or pass outputs=<the output folder of a run>")
    d = pd.read_parquet(path, columns=columns,
                        filters=None if match_id is None else [("match_id", "==", int(match_id))])
    if "event_id" in d:
        d["event_id"] = d["event_id"].astype(str)
    return d.reset_index(drop=True)


def _pass_names() -> dict[str, str]:
    v, q, qv = P.API_EV_VARIANT.value, P.STEP5_SUPPORT_Q_MAIN.value, P.STEP5_V2_VIABLE_Q_MAIN.value
    return {f"EV_chosen_{v}": "ev_chosen_stored", f"EV_typical_{v}": "ev_typical", f"D_{v}": "d_pass",
            f"best_player_{v}": "best_player_stored", f"verdict_{v}_q{q:g}": "verdict",
            f"ahogado_{v}_q{q:g}_v{qv:g}": "few_viable"}


def _stamp(cache: Path) -> tuple[int | None, ...]:
    files = [cache / f"{s}.parquet" for s in (P.API_PASS_FILE.value, P.API_OPTION_FILE.value, P.API_VALUE_FILE.value,
                                               P.API_DEST_FILE.value, P.PI_CTX_FILE.value, P.API_GOAL_FILE.value)]
    files += [cache / P.API_TURN_FILE.value, cache.parent / P.API_PERCEPTION_FILE.value]
    return _mtimes(files + sorted(cache.glob(P.API_STATE_GLOB.value)))


def _match_table(cache: Path, match_id: int | None) -> pd.DataFrame:
    """Every option of every evaluated pass of the match (None: of the whole run), base columns without names, checked
    for consistency; memoised until one of the cached files changes."""
    return _match_table_at(cache, match_id, _stamp(cache))


def _dimension_scales(cache: Path, names: list[str]) -> dict[str, float]:
    """Pooled within-option-set SD of each named dimension and of the VALUE dimension (ev) over every option set of the
    run (params.API_PRIORITY_SCALE); memoised until a cached file or a registered dimension changes."""
    named = tuple(sorted(set(names) | {value_dimension()}))
    return dict(_dimension_scales_at(cache, named, _stamp(cache), registry_key()))


@lru_cache(maxsize=8)
def _dimension_scales_at(cache: Path, names: tuple[str, ...], stamp: tuple[int | None, ...],
                         registry: tuple[tuple[str, OptionFunction], ...]) -> dict[str, float]:
    run = _match_table_at(cache, None, stamp)
    run = run.assign(passer_name=pd.NA, receiver_name=pd.NA, receiver_number=pd.NA)[BASE_COLUMNS]
    return dimension_scales(add_dimension_columns(run), list(names))


@lru_cache(maxsize=8)
def _match_table_at(cache: Path, match_id: int | None, stamp: tuple[int | None, ...]) -> pd.DataFrame:
    names = _pass_names()
    ps = _read(cache, P.API_PASS_FILE.value, KEYS + ["passer_id", "team_id", "period", "frame", "frame_start",
                                                     "minute_start", "pass_outcome"] + list(names), match_id)
    ps = ps.rename(columns={**names, "minute_start": "minute"})
    ev_col = f"EV_{P.API_EV_VARIANT.value}"
    op = _read(cache, P.API_OPTION_FILE.value,
               OKEYS + ["is_receiver", "is_option", "offside", "viable", "x", "y", "pi", ev_col], match_id)
    fv = _read(cache, P.API_VALUE_FILE.value,
               OKEYS + ["p_step3", "p_step3_v5", "f", "V_success", "V_loss_dest", "V_feas", "EV"], match_id)
    if not len(ps):
        raise ValueError(f"match {match_id} has no evaluated pass in {cache}")
    t = op.merge(fv, on=OKEYS, how="left", validate="one_to_one")
    t = t.merge(_reception(cache, match_id), on=OKEYS, how="left", validate="one_to_one")
    t = t.merge(_receiver_context(cache, match_id), on=OKEYS, how="left", validate="one_to_one")
    t = t.merge(_goal_x(cache, match_id), on="match_id", how="left", validate="many_to_one")
    t = t.merge(_turn_delay(cache, stamp), on=OKEYS, how="left", validate="one_to_one")
    t = t.merge(ps, on=KEYS, how="inner", validate="many_to_one")
    t = t.merge(_perception(cache, match_id), on=KEYS, how="left", validate="many_to_one")
    t = t.rename(columns={"player_id": "receiver_id", "is_receiver": "chosen", "p_step3": "p_success",
                          "p_step3_v5": "p_success_no_turn", "f": "p_executable", "V_success": "v_success",
                          "V_loss_dest": "v_loss", "V_feas": "v_not_executed", ev_col: "ev"})
    for c in ("is_option", "offside", "chosen", "viable"):
        t[c] = t[c].astype(bool)
    t["d_if_chosen"] = np.where(t["is_option"], t["ev"] - t["ev_typical"], np.nan)
    t["is_best_ev"] = is_group_max(t.assign(_e=np.where(t["is_option"], t["ev"], np.nan)), "_e")
    t["no_good_option"] = pd.array(np.where(np.isfinite(t["verdict"]), t["verdict"] == 1, None), dtype="boolean")
    kind = np.where(t["few_viable"] == 1, "few_viable_lines",
                    np.where(t["few_viable"] == 0, "lines_lead_nowhere", None))
    t["no_good_option_kind"] = pd.array(np.where(t["no_good_option"].fillna(False), kind, None), dtype="string")
    _check(t, cache)
    return t.drop(columns=["EV", "ev_chosen_stored", "best_player_stored", "verdict", "few_viable", "d1a_stored"])


def _reception(cache: Path, match_id: int | None) -> pd.DataFrame:
    """ball_x, ball_y, dest_x, dest_y and def_dist_at_reception per option (opt_row = row of the destination file)."""
    path = cache / f"{P.API_DEST_FILE.value}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run run_all.py, or pass outputs=<the output folder of a run>")
    cols = ["ball_x", "ball_y", "dest_x", "dest_y", "def_dist_at_reception"]
    d = pd.read_parquet(path, columns=OKEYS + ["ball_x", "ball_y", "dest_x_v2", "dest_y_v2"])
    d["opt_row"] = np.arange(len(d))
    if match_id is not None:
        d = d[d["match_id"] == match_id].copy()
    d["event_id"] = d["event_id"].astype(str)
    if not len(d):
        return pd.DataFrame(columns=OKEYS + cols).astype({"match_id": "int64", "event_id": str, "player_id": "int64"})
    files = sorted(cache.glob(P.API_STATE_GLOB.value))
    if not files:
        raise FileNotFoundError(f"no {P.API_STATE_GLOB.value} in {cache}: run step4_value.py --stage v3states")
    rows = None if match_id is None else [("opt_row", "in", d["opt_row"].tolist())]
    s = pd.concat([pd.read_parquet(f, columns=["opt_row", "nn_def_d"], filters=rows) for f in files])
    if s["opt_row"].duplicated().any():
        raise RuntimeError(f"{P.API_STATE_GLOB.value}: an option appears in more than one fold file")
    d = d.merge(s, on="opt_row", how="left", validate="one_to_one")
    return d.rename(columns={"dest_x_v2": "dest_x", "dest_y_v2": "dest_y", "nn_def_d": "def_dist_at_reception"})[
        OKEYS + cols]


def _receiver_context(cache: Path, match_id: int | None) -> pd.DataFrame:
    """def_dist_at_reception_cv (nn_def_d of the PI_CTX_STATES state) and d1a_stored (the D1a pi' was fitted with) per
    option, from the step5_gate --stage pictx file."""
    d = _read(cache, P.PI_CTX_FILE.value, OKEYS + ["nn_def_d", "d1a"], match_id)
    return d.rename(columns={"nn_def_d": "def_dist_at_reception_cv", "d1a": "d1a_stored"})


def _goal_x(cache: Path, match_id: int | None) -> pd.DataFrame:
    """goal_x per match = half_len of params.API_GOAL_FILE (one value per match, else RuntimeError)."""
    d = _read(cache, P.API_GOAL_FILE.value, ["match_id", "half_len"], match_id)
    n = d.groupby("match_id")["half_len"].nunique()
    if (n != 1).any():
        raise RuntimeError(f"{cache / P.API_GOAL_FILE.value}: matches {n[n != 1].index.tolist()} have no single "
                           f"half_len")
    return d.drop_duplicates("match_id").rename(columns={"half_len": "goal_x"})


@lru_cache(maxsize=2)
def _turn_delay(cache: Path, stamp: tuple[int | None, ...]) -> pd.DataFrame:
    path = cache / P.API_TURN_FILE.value
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run step3v9_turn.py --stage nodes")
    with np.load(path, allow_pickle=False) as z:
        return pd.DataFrame({"match_id": z["match_id"], "event_id": z["event_id"].astype(str),
                             "player_id": z["player_id"],
                             "turn_delay_s": z[P.API_TURN_VARIANT.value].astype(float).mean(1)})


def _perception(cache: Path, match_id: int | None) -> pd.DataFrame:
    path = cache.parent / P.API_PERCEPTION_FILE.value
    cols = {"chosen_scanned": "perception_chosen_scanned", "n_scanned": "perception_n_scanned"}
    if not path.is_file():
        return pd.DataFrame({"match_id": pd.Series(dtype="int64"), "event_id": pd.Series(dtype=str),
                             **{c: pd.Series(dtype=t)
                                for c, t in zip(cols.values(), ("boolean", "Int64"), strict=True)}})
    d = pd.read_csv(path, usecols=KEYS + list(cols), dtype={"event_id": str})
    if match_id is not None:
        d = d[d["match_id"] == match_id]
    d = d.rename(columns=cols)
    return d.astype({"perception_chosen_scanned": "boolean", "perception_n_scanned": "Int64"})


def _check(t: pd.DataFrame, cache: Path) -> None:
    """The cached files must describe the same run (tolerance params.STEP5_V5_EV_TOL)."""
    tol = P.STEP5_V5_EV_TOL.value
    complete = ["p_success", "p_executable", "v_success", "v_loss", "v_not_executed", "ev", "EV", "dest_x",
                "ball_x", "turn_delay_s", "def_dist_at_reception_cv", "d1a_stored", "goal_x"]
    if t[complete].isna().any().any():
        raise RuntimeError(f"{cache}: the option, value, destination and turn files do not cover the same options "
                           f"(missing values in {[c for c in complete if t[c].isna().any()]})")
    rebuilt = (t["p_executable"] * (t["p_success"] * t["v_success"] + (1 - t["p_success"]) * t["v_loss"])
               + (1 - t["p_executable"]) * t["v_not_executed"])
    typ = (t["pi"] * np.where(t["is_option"], t["ev"], 0.0)).groupby([t["match_id"], t["event_id"]]).transform("sum")
    chosen = t[t["chosen"]]
    best = t[t["is_best_ev"]].set_index(KEYS)["ev"]
    stored = t[t["receiver_id"] == t["best_player_stored"]].set_index(KEYS)["ev"]
    problems = {"EV of the option file differs from the value file": np.abs(t["ev"] - t["EV"]).max() > tol,
                "EV is not f (P V_success + (1 - P) V_loss) + (1 - f) V_feas": np.abs(rebuilt - t["ev"]).max() > tol,
                "typical EV is not sum pi EV": np.abs(typ - t["ev_typical"]).max() > tol,
                "D is not EV chosen - typical EV": np.abs(chosen["ev"] - chosen["ev_typical"]
                                                          - chosen["d_pass"]).max() > tol,
                "EV of the chosen option differs from the pass file":
                    np.abs(chosen["ev"] - chosen["ev_chosen_stored"]).max() > tol,
                "a pass has no single chosen option": (t.groupby(KEYS)["chosen"].sum() != 1).any(),
                "receiver pressure is not -log(max(nn_def_d, PI_CTX_FLOOR_M)) of the pi' file":
                    np.abs(receiver_pressure(t["def_dist_at_reception_cv"]) - t["d1a_stored"]).max() > tol,
                "best option of the pass file is not an option of maximum EV":
                    not stored.index.equals(stored.index.unique()) or len(stored) != len(best)
                    or (np.abs(stored.reindex(best.index) - best) > tol).any()}
    bad = [k for k, v in problems.items() if v]
    if bad:
        raise RuntimeError(f"{cache}: cached outputs are inconsistent ({'; '.join(bad)}); are they from one run?")


def _select_event(t: pd.DataFrame, match_id: int, event_id: str | None, frame: int | None) -> str:
    if (event_id is None) == (frame is None):
        raise ValueError("give exactly one of event_id or frame")
    if event_id is not None:
        if str(event_id) not in set(t["event_id"]):
            raise ValueError(f"event {event_id} of match {match_id} is not an open-play pass evaluated by the chain")
        return str(event_id)
    ps = t.drop_duplicates("event_id")
    lo, hi = np.minimum(ps["frame_start"], ps["frame"]), np.maximum(ps["frame_start"], ps["frame"])
    hit = ps[(lo <= frame) & (frame <= hi)]
    if len(hit):
        return str(hit.sort_values("frame")["event_id"].iloc[-1])
    near = ps.iloc[int(np.argmin(np.minimum(np.abs(lo - frame), np.abs(hi - frame))))]
    raise ValueError(f"frame {frame} of match {match_id} is inside no evaluated pass; nearest: event "
                     f"{near['event_id']} (frames {int(near['frame_start'])}-{int(near['frame'])})")


def _finish(sel: pd.DataFrame, priorities: Priorities, opendata: str | Path | None, cache: Path) -> pd.DataFrame:
    model = priorities if isinstance(priorities, CoachModel) else None
    weights = None if model is not None else resolve_priorities(priorities)
    scales = (_dimension_scales(cache, weighted_dimensions(weights))
              if weights is not None and needs_scales(weights) else None)
    t = sel.reset_index(drop=True).copy()
    roster = _roster(_opendata_dir(opendata), int(t["match_id"].iloc[0]))
    t["passer_name"] = pd.array([roster.get(int(p), (None, None))[0] for p in t["passer_id"]], dtype="string")
    t["receiver_name"] = pd.array([roster.get(int(p), (None, None))[0] for p in t["receiver_id"]], dtype="string")
    t["receiver_number"] = pd.array([roster.get(int(p), (None, None))[1] for p in t["receiver_id"]], dtype="Int64")
    if model is not None:
        return coach_choice(add_dimension_columns(t[BASE_COLUMNS]), model)
    return add_priority_columns(add_dimension_columns(t[BASE_COLUMNS]), weights, scales)


def _match_json(opendata: Path, match_id: int) -> dict | None:
    path = _match_dir(opendata, match_id) / f"{match_id}_match.json"
    return _json_at(path, _mtimes([path]))


@lru_cache(maxsize=32)
def _json_at(path: Path, stamp: tuple[int | None, ...]) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if stamp[0] is not None else None


def _roster(opendata: Path, match_id: int) -> dict[int, tuple[str, int]]:
    m = _match_json(opendata, match_id)
    return {} if m is None else {int(p["id"]): (p["short_name"], int(p["number"])) for p in m["players"]}


def _possessions(opendata: Path, match_id: int) -> pd.DataFrame:
    """event_id, frame_start, frame_end, possession_id of every player_possession event (params.API_POSSESSION_RULE)."""
    path = _match_dir(opendata, match_id) / f"{match_id}_dynamic_events.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: possessions come from the dynamic events; pass opendata=<the "
                                f"opendata data/ folder>, set OPENDATA_DIR or run data/download.py")
    return _possessions_at(path, _mtimes([path]))


@lru_cache(maxsize=8)
def _possessions_at(path: Path, stamp: tuple[int | None, ...]) -> pd.DataFrame:
    e = pd.read_csv(path, usecols=["event_id", "index", "event_type", "team_id", "period", "frame_start", "frame_end",
                                   "game_interruption_before"], dtype={"event_id": str}, low_memory=False)
    e = e[e["event_type"] == "player_possession"].sort_values("index").reset_index(drop=True)
    new = ((e["team_id"] != e["team_id"].shift()) | (e["period"] != e["period"].shift())
           | e["game_interruption_before"].notna())
    return pd.DataFrame({"event_id": e["event_id"], "frame_start": e["frame_start"], "frame_end": e["frame_end"],
                         "possession_id": new.cumsum().astype(int)})
