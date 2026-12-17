"""Animated pass: the real play from the tracking and the coach view of its options, as an MP4 (and a GIF).

    from analytics_cup import animate_pass
    animate_pass(1996435, "8_337", outputs="path/to/outputs", opendata="path/to/opendata", path="pass.mp4")

Part a, the real play: the tracking from `seconds_before` the decision (contact) frame, a pause on that frame, then
`seconds_after` of play (the ball travelling to the real receiver). Part b, the coach view, inside the pause: every
option with its P and EV, then a star on the best option under each priority with the caption
"<name> → pass to #N, EV cost X" (names ANIM_PRIORITY_LABELS: "highest EV"; "normal player" = what an average
passer would most likely do; "coach: progress" / "coach: free receiver" = the coach's idea, independent of the normal
player). Every number is read from the option tables of evaluate_pass (Mode 1) or of an evaluate_new_match table under
each priority (Mode 2, newmatch.apply_priorities); nothing is recomputed here.
Durations, frame rate and layout are the ANIM_* params; the pitch, option arrows, rings and reception points are drawn
by the plot_pass helpers. animation_plan returns the storyboard (one row per video frame) the video is rendered from.
"""
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import params as P
from .coach import CoachModel
from .evaluate import Priorities, _match_dir, _opendata_dir, _option_layer, _pitch, _zoom_limits, evaluate_pass

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.text import Text

    from .newmatch import Bundle

DEFAULT_PRIORITIES = ("ev", "typical", "progress", "free_receiver")
PLAN_COLUMNS = ["frame", "time_s", "part", "stage", "tracking_frame", "priority", "star_receiver_id", "star_number",
                "star_x", "star_y", "star_settled", "ev_cost", "caption", "note"]
"""Storyboard: frame = video frame (0-based), time_s = frame / fps; part = play (the real play) or coach (the coach
view); stage = before, decision, options, priority, after or hold; tracking_frame = tracking frame shown (fractional:
interpolated, clamped to the decision's period); priority = caption name of the priority; star_* = the star (receiver,
shirt number, position in the attacking frame; settled = on that receiver's reception point); ev_cost = the priority's
ev_cost; caption and note = the two text lines under the pitch."""


@dataclass(frozen=True)
class _Window:
    first: int
    period: np.ndarray
    ball: np.ndarray
    ids: np.ndarray
    xy: np.ndarray
    detected: np.ndarray


@dataclass(frozen=True)
class _Source:
    match_id: int
    event_id: str
    tables: list[tuple[str, str, pd.DataFrame]]
    match: dict
    track: _Window
    sign: float
    decision: int
    lo: int
    hi: int


def animate_pass(match_id: int, event_id: str, *, priorities: Sequence[Priorities] | Priorities = DEFAULT_PRIORITIES,
                 seconds_before: float | None = None, seconds_after: float | None = None,
                 outputs: str | Path | None = None, opendata: str | Path | None = None, path: str | Path | None = None,
                 fps: float | None = None, coach: bool = True, gif: bool = False, table: pd.DataFrame | None = None,
                 bundle: "Bundle | None" = None, match_dir: str | Path | None = None) -> Path:
    """Write the animation of one pass as an MP4 (and, with gif, a GIF next to it) and return the MP4 path.

    priorities: the priorities the star visits, in order (preset names or {dimension: weight}, as evaluate_pass).
    seconds_before / seconds_after: play shown before / after the decision frame (default ANIM_SECONDS_BEFORE /
    ANIM_SECONDS_AFTER). fps: video frame rate (default ANIM_FPS). coach: False gives part a alone (the real play).
    path: the MP4 (default pass_<match>_<event>.mp4, or _play.mp4 without the coach view, in the working directory).
    Mode 1 (default): the pass is read with evaluate_pass from `outputs`, the tracking and names from `opendata`.
    Mode 2: table = an evaluate_new_match result holding the pass, bundle = its load_bundle, match_dir = the raw match
    folder it was built from; each priority is applied with newmatch.apply_priorities (no rebuild)."""
    before = _seconds(seconds_before, P.ANIM_SECONDS_BEFORE)
    after = _seconds(seconds_after, P.ANIM_SECONDS_AFTER)
    src = _load(match_id, event_id, priorities, outputs, opendata, table, bundle, match_dir, before, after)
    rate = float(P.ANIM_FPS.value if fps is None else fps)
    plan = _plan(src, before, after, rate, coach)
    stem = f"pass_{int(match_id)}_{event_id}{'' if coach else '_play'}"
    out = Path(path) if path is not None else Path.cwd() / f"{stem}.mp4"
    if out.suffix.lower() != ".mp4":
        raise ValueError(f"path must end in .mp4 (the GIF is written next to it), got {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    _render(src, plan, out, rate, coach)
    if gif:
        _gif(out, out.with_suffix(".gif"))
    return out


def animation_plan(match_id: int, event_id: str, *, priorities: Sequence[Priorities] | Priorities = DEFAULT_PRIORITIES,
                   seconds_before: float | None = None, seconds_after: float | None = None,
                   outputs: str | Path | None = None, opendata: str | Path | None = None, fps: float | None = None,
                   coach: bool = True, table: pd.DataFrame | None = None, bundle: "Bundle | None" = None,
                   match_dir: str | Path | None = None) -> pd.DataFrame:
    """The storyboard animate_pass renders with the same arguments: one row per video frame (PLAN_COLUMNS)."""
    before = _seconds(seconds_before, P.ANIM_SECONDS_BEFORE)
    after = _seconds(seconds_after, P.ANIM_SECONDS_AFTER)
    src = _load(match_id, event_id, priorities, outputs, opendata, table, bundle, match_dir, before, after)
    return _plan(src, before, after, float(P.ANIM_FPS.value if fps is None else fps), coach)


def segment_frames(seconds: float, fps: float) -> int:
    """Video frames of a segment of `seconds` at `fps` (rounded to the nearest frame)."""
    return int(round(seconds * fps))


def _seconds(value: float | None, default: P.Param) -> float:
    v = float(default.value if value is None else value)
    if not (np.isfinite(v) and v >= 0):
        raise ValueError(f"seconds must be finite and >= 0, got {value}")
    return v


def _label(priorities: Priorities) -> tuple[str, str]:
    if isinstance(priorities, CoachModel):
        weights = ", ".join(f"{k.replace('_', ' ')} {v:+.2g}" for k, v in priorities.weights.items())
        return priorities.name, f"coach model, weights per within-set SD: {weights}"
    if isinstance(priorities, str):
        return (P.ANIM_PRIORITY_LABELS.value.get(priorities, priorities.replace("_", " ")),
                P.ANIM_PRIORITY_NOTES.value.get(priorities, ""))
    weights = ", ".join(f"{k.replace('_', ' ')} {float(v):+g}" for k, v in priorities.items())
    return "custom", f"weights per within-set SD: {weights}"


def _load(match_id: int, event_id: str, priorities: Sequence[Priorities] | Priorities, outputs: str | Path | None,
          opendata: str | Path | None, table: pd.DataFrame | None, bundle: "Bundle | None",
          match_dir: str | Path | None, before: float, after: float) -> _Source:
    mid, eid = int(match_id), str(event_id)
    names = [priorities] if isinstance(priorities, (str, Mapping, CoachModel)) else list(priorities)
    if not names:
        raise ValueError("priorities: give at least one priority")
    if table is None:
        if bundle is not None or match_dir is not None:
            raise ValueError("bundle and match_dir go with a Mode 2 table (table=)")
        tabs = [evaluate_pass(mid, eid, priorities=p, outputs=outputs, opendata=opendata) for p in names]
        folder = _match_dir(_opendata_dir(opendata), mid)
    else:
        if bundle is None or match_dir is None:
            raise ValueError("a Mode 2 table needs the bundle it was built with and its raw match folder (match_dir=)")
        from .newmatch import apply_priorities
        rows = table[(table["match_id"] == mid) & (table["event_id"].astype(str) == eid)]
        if not len(rows):
            raise ValueError(f"table has no rows for match {mid}, event {eid}")
        tabs = [apply_priorities(rows, bundle, p).reset_index(drop=True) for p in names]
        folder = Path(match_dir)
    for t in tabs:
        if int(t["chosen"].sum()) != 1 or int(t["is_best_priority"].sum()) != 1:
            raise ValueError(f"match {mid}, event {eid}: the option table needs one chosen and one best option")
    path = folder / f"{mid}_match.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: the pitch size, teams and shirt numbers come from it")
    match = json.loads(path.read_text(encoding="utf-8"))
    first = tabs[0].iloc[0]
    dec = int(first["frame"])
    tr = P.TRACKING_FPS.value
    w = _read_window(folder / f"{mid}_tracking_extrapolated.jsonl", max(0, int(np.floor(dec - before * tr)) - tr),
                     int(np.ceil(dec + after * tr)) + tr, match)
    lo, hi = _period_bounds(w, dec)
    sign = _attack_sign(w, dec, tabs[0])
    labeled = [(*_label(p), t) for p, t in zip(names, tabs, strict=True)]
    return _Source(mid, eid, labeled, match, w, sign, dec, lo, hi)


def _read_window(path: Path, first: int, last: int, match: dict) -> _Window:
    """Frames first..last of a tracking jsonl (one line per frame, contiguous from 0), raw coordinates."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: the animation draws the tracking")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i < first:
                continue
            if i > last:
                break
            r = json.loads(line)
            if int(r["frame"]) != i:
                raise ValueError(f"{path}: line {i} holds frame {r['frame']}; frames must be contiguous from 0")
            rows.append(r)
    if not rows or int(rows[0]["frame"]) != first:
        raise ValueError(f"{path} has no frame {first}")
    known = {int(p["id"]) for p in match["players"]}
    ids = np.array(sorted({int(p["player_id"]) for r in rows for p in r["player_data"]} & known))
    col = {int(p): k for k, p in enumerate(ids)}
    n = len(rows)
    xy = np.full((n, len(ids), 2), np.nan)
    det = np.zeros((n, len(ids)), dtype=bool)
    ball = np.full((n, 2), np.nan)
    period = np.full(n, np.nan)
    for i, r in enumerate(rows):
        period[i] = np.nan if r["period"] is None else float(r["period"])
        b = r["ball_data"]
        if b["x"] is not None and b["y"] is not None:
            ball[i] = (b["x"], b["y"])
        for p in r["player_data"]:
            k = col.get(int(p["player_id"]))
            if k is not None:
                xy[i, k] = (p["x"], p["y"])
                det[i, k] = bool(p["is_detected"])
    return _Window(first, period, ball, ids, xy, det)


def _period_bounds(w: _Window, dec: int) -> tuple[int, int]:
    """First and last frame of the window in the decision frame's period, contiguous with it."""
    i = dec - w.first
    if not 0 <= i < len(w.period) or not np.isfinite(w.period[i]):
        raise ValueError(f"the decision frame {dec} is outside the tracking or the periods")
    same = w.period == w.period[i]
    lo, hi = i, i
    while lo > 0 and same[lo - 1]:
        lo -= 1
    while hi < len(same) - 1 and same[hi + 1]:
        hi += 1
    return w.first + lo, w.first + hi


def _attack_sign(w: _Window, dec: int, t: pd.DataFrame) -> float:
    """+1 or -1 such that sign * raw tracking = the attacking frame of the table (the passer's team attacks +x); the
    median distance to the table's teammate positions at the decision frame must be below ANIM_ROTATION_TOL_M."""
    raw = {int(p): w.xy[dec - w.first, k] for k, p in enumerate(w.ids)}
    pairs = [(raw[int(r.receiver_id)], (r.x, r.y)) for r in t.itertuples(index=False)
             if int(r.receiver_id) in raw and np.isfinite(raw[int(r.receiver_id)]).all()
             and np.isfinite([r.x, r.y]).all()]
    if not pairs:
        raise ValueError("no teammate of the table is in the tracking at the decision frame")
    err = {s: float(np.median([np.hypot(s * a[0] - b[0], s * a[1] - b[1]) for a, b in pairs])) for s in (1.0, -1.0)}
    sign = min(err, key=err.get)
    if err[sign] > P.ANIM_ROTATION_TOL_M.value:
        raise RuntimeError(f"the tracking at frame {dec} does not match the table's teammate positions (median "
                           f"{err[sign]:.2f} m > ANIM_ROTATION_TOL_M): is the table from another match or run?")
    return sign


def _numbers(match: dict) -> dict[int, int]:
    return {int(p["id"]): int(p["number"]) for p in match["players"]}


def _plan(src: _Source, before: float, after: float, fps: float, coach: bool) -> pd.DataFrame:
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"fps must be positive, got {fps}")
    tr = float(P.TRACKING_FPS.value)
    dec = src.decision
    num = _numbers(src.match)
    base = src.tables[0][2]
    chosen = base[base["chosen"]].iloc[0]
    passer = int(chosen["passer_id"])
    rows: list[dict] = []

    def still(q: float) -> Callable[[int, int], float]:
        return lambda j, n: q

    def add(n: int, part: str, stage: str, at: Callable[[int, int], float], caption: str, note: str = "",
            **star: object) -> None:
        for j in range(n):
            rows.append(dict(part=part, stage=stage, tracking_frame=float(np.clip(at(j, n), src.lo, src.hi)),
                             caption=caption, note=note, **_star(star, j)))

    add(segment_frames(before, fps), "play", "before", lambda j, n: dec + (j - n) * tr / fps,
        f"The play: #{num.get(passer, '?')} on the ball")
    add(segment_frames(P.ANIM_PAUSE_S.value, fps), "play", "decision", still(dec),
        "The moment of the pass" + (": every teammate is a possible pass" if coach else ""))
    if coach:
        add(segment_frames(P.ANIM_OPTIONS_S.value, fps), "coach", "options", still(dec),
            "Every pass that could be made", "P = chance the pass arrives   ·   EV = expected value of the move after it")
        move = segment_frames(P.ANIM_STAR_MOVE_S.value, fps)
        prev: tuple[float, float] | None = None
        for label, note, t in src.tables:
            b = t[t["is_best_priority"]].iloc[0]
            to = (float(b["dest_x"]), float(b["dest_y"]))
            cost = float(b["ev_cost"])
            n = segment_frames(P.ANIM_PRIORITY_S.value, fps)
            add(n, "coach", "priority", still(dec),
                f"{label} → pass to #{num.get(int(b['receiver_id']), '?')}, EV cost {cost:.3f}",
                note, priority=label, receiver=int(b["receiver_id"]), number=num.get(int(b["receiver_id"])),
                start=prev, end=to, move=move, ev_cost=cost)
            prev = to
    rec = int(chosen["receiver_id"])
    done = f"What was played: pass to #{num.get(rec, '?')}" + (f" (EV {float(chosen['ev']):+.3f})" if coach else "")
    add(segment_frames(after, fps), "play", "after", lambda j, n: dec + (j + 1) * tr / fps, done)
    add(segment_frames(P.ANIM_HOLD_S.value, fps), "play", "hold", still(rows[-1]["tracking_frame"] if rows else dec),
        done)
    plan = pd.DataFrame(rows, columns=[c for c in PLAN_COLUMNS if c not in ("frame", "time_s")])
    plan.insert(0, "time_s", np.arange(len(plan)) / fps)
    plan.insert(0, "frame", np.arange(len(plan)))
    plan["star_receiver_id"] = plan["star_receiver_id"].astype("Int64")
    plan["star_number"] = plan["star_number"].astype("Int64")
    plan["star_settled"] = plan["star_settled"].fillna(False).astype(bool)
    return plan[PLAN_COLUMNS]


def _star(star: Mapping, j: int) -> dict:
    """Star columns of the j-th frame of a priority segment: smoothstep from start to end over `move` frames (it
    appears at end when there is no start), exactly on end once arrived."""
    if not star:
        return dict(priority=None, star_receiver_id=pd.NA, star_number=pd.NA, star_x=np.nan, star_y=np.nan,
                    star_settled=False, ev_cost=np.nan)
    start, end, move = star["start"], star["end"], int(star["move"])
    u = 1.0 if start is None or move <= 0 else min(1.0, (j + 1) / move)
    if u >= 1.0:
        x, y = end
    else:
        e = u * u * (3 - 2 * u)
        x, y = start[0] + e * (end[0] - start[0]), start[1] + e * (end[1] - start[1])
    return dict(priority=star["priority"], star_receiver_id=star["receiver"],
                star_number=pd.NA if star["number"] is None else star["number"], star_x=x, star_y=y,
                star_settled=u >= 1.0, ev_cost=star["ev_cost"])


def _at(w: _Window, q: float, sign: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Players (P, 2), ball (2,) in the attacking frame at tracking frame q (linear between frames; a missing end takes
    the other) and the detection flag of the nearest frame."""
    i = q - w.first
    i0 = int(np.clip(np.floor(i), 0, len(w.period) - 1))
    i1 = min(i0 + 1, len(w.period) - 1)
    u = float(i - i0)

    def lerp(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(a), b, np.where(np.isnan(b), a, (1 - u) * a + u * b))

    a, b = ~np.isnan(w.xy[i0, :, 0]), ~np.isnan(w.xy[i1, :, 0])
    det = np.where(a & b, w.detected[i1 if u >= 0.5 else i0], np.where(a, w.detected[i0], w.detected[i1]))
    return sign * lerp(w.xy[i0], w.xy[i1]), sign * lerp(w.ball[i0], w.ball[i1]), det


def _render(src: _Source, plan: pd.DataFrame, out: Path, fps: float, coach: bool) -> None:
    import imageio.v2 as imageio
    from matplotlib import cm
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    st = {**P.API_PLOT_STYLE.value, **P.ANIM_STYLE.value}
    W, H, dpi = st["width_px"], st["height_px"], st["dpi"]
    tr = float(P.TRACKING_FPS.value)
    match, num, w, s, dec = src.match, _numbers(src.match), src.track, src.sign, src.decision
    base = src.tables[0][2]
    opts = base[base["is_option"]]
    chosen = base[base["chosen"]].iloc[0]
    passer, rec, team = int(chosen["passer_id"]), int(chosen["receiver_id"]), int(chosen["team_id"])
    team_of = {int(p["id"]): int(p["team_id"]) for p in match["players"]}
    teams = {match["home_team"]["id"]: match["home_team"]["short_name"],
             match["away_team"]["id"]: match["away_team"]["short_name"]}
    pxy, _, _ = _at(w, float(dec), s)
    origin = pxy[int(np.flatnonzero(w.ids == passer)[0])] if passer in set(w.ids.tolist()) else np.array([np.nan] * 2)
    if not np.isfinite(origin).all():
        raise ValueError(f"the passer {passer} is not in the tracking at the decision frame {dec}")

    fig = Figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    rect = [0.01, 0.15, 0.69, 0.77]
    ax = fig.add_axes(rect)
    _pitch(match, st).draw(ax=ax)
    balls = np.array([_at(w, q, s)[1] for q in plan["tracking_frame"]]).reshape(-1, 2)
    xs = np.concatenate([[origin[0]], base["x"], opts["dest_x"], balls[:, 0]])
    ys = np.concatenate([[origin[1]], base["y"], opts["dest_y"], balls[:, 1]])
    (x0, x1), (y0, y1) = _zoom_limits(match, xs, ys, st["zoom_pad_m"])
    target = rect[2] * W / (rect[3] * H)
    if (x1 - x0) / (y1 - y0) < target:
        cx, half = (x0 + x1) / 2, (y1 - y0) * target / 2
        x0, x1 = cx - half, cx + half
    else:
        cy, half = (y0 + y1) / 2, (x1 - x0) / target / 2
        y0, y1 = cy - half, cy + half
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    norm, cmap, layer = _option_layer(ax, opts, (float(origin[0]), float(origin[1])), st, st["line_scale"])
    dest = opts.set_index("receiver_id")
    diamond = ax.scatter([dest.at[rec, "dest_x"]], [dest.at[rec, "dest_y"]], s=st["marker_size"] * 0.55, marker="D",
                         color=st["chosen"], edgecolor="black", lw=1.0, zorder=6)
    star = ax.scatter([np.nan], [np.nan], s=st["marker_size"] * 2.6, marker="*", color=st["best"], edgecolor="black",
                      lw=1.2, zorder=11)
    def option_text(rid: int) -> str:
        r = dest.loc[rid]
        return f"#{num.get(rid, '?')}   P {r['p_success']:.2f}   EV {r['ev']:+.3f}"

    def tag(rid: int, starred: bool) -> str:
        return ("★ " if starred else "") + ("◆ " if rid == rec else "")

    kw = dict(fontsize=st["font_label"], fontweight="bold", ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.92, lw=2.0))
    keys = list(dict.fromkeys([int(k) for k in plan["star_receiver_id"].dropna()] + [rec]))
    star_text = ax.text(0, 0, "", zorder=13, **{**kw, "bbox": {**kw["bbox"], "ec": st["best"]}})
    chosen_text = ax.text(0, 0, "", zorder=12, **{**kw, "bbox": {**kw["bbox"], "ec": st["chosen"]}})
    star_lead, = ax.plot([], [], color=st["best"], lw=1.5, zorder=12.5)
    chosen_lead, = ax.plot([], [], color=st["chosen"], lw=1.5, zorder=11.5)

    def place(t: "Text", lead: "Line2D", rid: int, text: str) -> None:
        x, y, guide, ex, ey = spots[rid]
        t.set_text(text)
        t.set_position((x, y))
        lead.set_data([dest.at[rid, "dest_x"], ex] if guide else [], [dest.at[rid, "dest_y"], ey] if guide else [])

    ids = w.ids.tolist()
    own = np.array([team_of.get(int(p)) == team for p in ids])
    dots = ax.scatter(np.zeros(len(ids)), np.zeros(len(ids)), s=st["marker_size"], zorder=8)
    labels = [ax.text(0, 0, str(num.get(int(p), "")), fontsize=st["font_number"], ha="center", va="center",
                      fontweight="bold", zorder=9, clip_on=True) for p in ids]
    ball_dot = ax.scatter([np.nan], [np.nan], s=st["marker_size"] * 0.33, color="#FFD400", edgecolor="black", lw=1.2,
                          zorder=8.5)
    trail, = ax.plot([], [], color="#B8860B", lw=2.0, alpha=0.7, zorder=7)
    clock = ax.text(0.012, 0.985, "", transform=ax.transAxes, fontsize=st["font_clock"], va="top", ha="left",
                    zorder=14, bbox=dict(fc="white", ec="#888888", alpha=0.9, boxstyle="round,pad=0.3"))

    m0 = base.iloc[0]
    fig.text(0.01, 0.975, f"{teams.get(match['home_team']['id'])} vs {teams.get(match['away_team']['id'])}   ·   "
                          f"minute {int(m0['minute'])}", fontsize=st["font_header"], fontweight="bold", va="top")
    pname = m0["passer_name"] if pd.notna(m0["passer_name"]) else ""
    fig.text(0.01, 0.935,
             f"{teams.get(team, '')} attacking left to right   ·   passer #{num.get(passer, '?')} {pname}",
             fontsize=st["font_sub"], va="top", color="#333333")
    caption = fig.text(0.5, 0.072, "", fontsize=st["font_caption"], fontweight="bold", ha="center", va="center")
    note = fig.text(0.5, 0.025, "", fontsize=st["font_note"], ha="center", va="center", color="#333333")
    opp = [k for k in teams if k != team]
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=13, color=st["attacker"], label=teams.get(team, "")),
                        Line2D([], [], marker="o", ls="", ms=13, color=st["defender"],
                               label=teams.get(opp[0], "") if opp else "opponents"),
                        Line2D([], [], marker="o", ls="", ms=13, mfc="white", mec="#555555",
                               label="position estimated (off camera)"),
                        Line2D([], [], marker="o", ls="", ms=13, mfc=st["attacker"], mec="black", mew=2.6,
                               label="passer"),
                        Line2D([], [], marker="o", ls="", ms=9, color="#FFD400", mec="black", label="ball")],
               loc="center", bbox_to_anchor=(rect[0] + rect[2] / 2, 0.128), ncol=5, fontsize=st["font_legend"],
               frameon=False)

    pause = ("\n\nAt the moment of the pass the clip\npauses to show every pass that\ncould have been made, and the best one "
             "under\neach priority.")
    info = {"before": f"Real play, from the tracking data\n(SkillCorner, {P.TRACKING_FPS.value} frames per second)."
                      + (pause if coach else ""),
            "after": "The real pass: the ball travels\nto the teammate who was chosen."}
    info["decision"], info["hold"] = info["before"], info["after"]
    info_text = fig.text(0.715, 0.86, "", fontsize=st["font_legend"] + 3, va="top", ha="left", color="#333333",
                         linespacing=1.5)
    coach_arts: list["Artist"] = []
    x_to, x_p, x_ev = 0.735, 0.885, 0.975
    coach_arts.append(fig.text(0.715, 0.905, "Every option, best EV first", fontsize=st["font_table"] + 2,
                               fontweight="bold", va="center"))
    for x, h, ha in ((x_to, "pass to", "left"), (x_p, "P arrives", "right"), (x_ev, "EV", "right")):
        coach_arts.append(fig.text(x, 0.862, h, fontsize=st["font_table"], fontweight="bold", ha=ha, va="center",
                                   color="#444444"))
    order = opts.sort_values("ev", ascending=False)
    row_h = 0.04
    row_y = {int(r.receiver_id): 0.822 - k * row_h for k, r in enumerate(order.itertuples(index=False))}
    highlight = Rectangle((0.712, 0), 0.276, row_h * 0.92, transform=fig.transFigure, facecolor=st["highlight"],
                          edgecolor="none", zorder=0)
    fig.add_artist(highlight)
    row_star = fig.text(0.716, 0, "★", fontsize=st["font_table"], color=st["best"], va="center", fontweight="bold")
    for r in order.itertuples(index=False):
        rid, y = int(r.receiver_id), row_y[int(r.receiver_id)]
        mark = "  ◆" if bool(r.chosen) else ""
        coach_arts.append(fig.text(x_to, y, f"#{num.get(rid, '?')}{mark}", fontsize=st["font_table"], va="center",
                                   color=st["chosen"] if bool(r.chosen) else "black",
                                   fontweight="bold" if bool(r.chosen) else "normal"))
        coach_arts.append(fig.text(x_p, y, f"{r.p_success:.2f}", fontsize=st["font_table"], ha="right", va="center"))
        coach_arts.append(fig.text(x_ev, y, f"{r.ev:+.3f}", fontsize=st["font_table"], ha="right", va="center"))
    offside = base[~base["is_option"]]
    y_next = 0.822 - len(order) * row_h
    if len(offside):
        coach_arts.append(fig.text(x_to, y_next, "offside, not an option: " + ", ".join(
            f"#{num.get(int(p), '?')}" for p in offside["receiver_id"]), fontsize=st["font_legend"], va="center",
            color="#666666"))
        y_next -= row_h
    cax = fig.add_axes([0.725, y_next - 0.035, 0.25, 0.016])
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cax.tick_params(labelsize=st["font_legend"] - 2)
    cax.set_title("arrow colour = EV", fontsize=st["font_legend"], loc="left")
    coach_arts.append(fig.legend(handles=[
        Line2D([], [], marker="*", ls="", ms=22, color=st["best"], mec="black", label="best pass under the priority"),
        Line2D([], [], marker="D", ls="", ms=12, color=st["chosen"], mec="black", label="the pass made"),
        Line2D([], [], ls="--", lw=1.6, color=st["defender"], label="ring = space to the nearest\ndefender on arrival"),
        Line2D([], [], ls="", label="EV cost = EV given up against\nthe best pass by EV")],
        loc="upper left", bbox_to_anchor=(0.71, y_next - 0.075), fontsize=st["font_legend"], frameon=False,
        labelspacing=0.7))

    clock.set_text("decision   (paused)")
    spots = _label_spots(fig, ax, {k: tag(k, True) + option_text(k) for k in keys}, kw, opts, origin,
                         dict(zip(ids, pxy, strict=True)), {passer, *keys}, clock, st["marker_size"])
    face = np.where(own, st["attacker"], st["defender"])
    quality = ["-crf", str(P.ANIM_CRF.value), "-preset", "medium", "-an"]
    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", pixelformat="yuv420p", quality=None,
                                macro_block_size=8, ffmpeg_params=quality)
    try:
        for r in plan.itertuples(index=False):
            q = float(r.tracking_frame)
            xy, ball, det = _at(w, q, s)
            ok = np.isfinite(xy).all(1)
            dots.set_offsets(np.where(ok[:, None], xy, 0.0))
            dots.set_facecolors([f if d else "white" for f, d in zip(face, det, strict=True)])
            dots.set_edgecolors(["black" if int(p) == passer else f for p, f in zip(ids, face, strict=True)])
            dots.set_linewidths([3.0 if int(p) == passer else 1.6 for p in ids])
            dots.set_sizes(np.where(ok, st["marker_size"], 0.0))
            for k, t in enumerate(labels):
                t.set_visible(bool(ok[k]))
                if ok[k]:
                    t.set_position((xy[k, 0], xy[k, 1]))
                    t.set_color("white" if det[k] else face[k])
            ball_dot.set_offsets([ball] if np.isfinite(ball).all() else [[np.nan, np.nan]])
            past = np.arange(max(float(src.lo), q - P.ANIM_TRAIL_S.value * tr), q, 1.0)
            path = np.array([_at(w, f, s)[1] for f in np.r_[past, q]]).reshape(-1, 2)
            trail.set_data(path[:, 0], path[:, 1])
            trail.set_visible(r.stage in ("before", "after", "hold"))
            in_coach = r.stage in ("options", "priority")
            for rid, arts in layer.items():
                for a in arts:
                    a.set_visible(in_coach or (coach and rid == rec and r.stage in ("after", "hold")))
            diamond.set_visible(in_coach or (coach and r.stage in ("after", "hold")))
            for a in coach_arts:
                a.set_visible(in_coach)
            cax.set_visible(in_coach)
            info_text.set_text(info.get(r.stage, ""))
            if r.stage == "priority":
                star.set_offsets([[r.star_x, r.star_y]])
                star.set_visible(True)
                sid = int(r.star_receiver_id)
                highlight.set_visible(True)
                highlight.set_y(row_y[sid] - row_h * 0.46)
                row_star.set_visible(True)
                row_star.set_y(row_y[sid])
                if r.star_settled:
                    place(star_text, star_lead, sid, tag(sid, True) + option_text(sid))
                star_text.set_visible(bool(r.star_settled))
                star_lead.set_visible(bool(r.star_settled))
            else:
                for a in (star, star_text, star_lead, highlight, row_star):
                    a.set_visible(False)
            show_chosen = in_coach or (coach and r.stage in ("after", "hold"))
            settled_on_rec = r.stage == "priority" and r.star_settled and int(r.star_receiver_id) == rec
            if show_chosen and not settled_on_rec:
                place(chosen_text, chosen_lead, rec, tag(rec, False) + option_text(rec))
            chosen_text.set_visible(show_chosen and not settled_on_rec)
            chosen_lead.set_visible(show_chosen and not settled_on_rec)
            if r.stage in ("decision", "options", "priority"):
                clock.set_text("decision   (paused)")
            else:
                clock.set_text(f"{(q - dec) / tr:+.1f} s")
            caption.set_text(r.caption)
            note.set_text(r.note)
            canvas.draw()
            writer.append_data(np.asarray(canvas.buffer_rgba())[:, :, :3])
    finally:
        writer.close()


def _label_spots(fig: "Figure", ax: "Axes", texts: Mapping[int, str], kw: Mapping, opts: pd.DataFrame,
                 origin: np.ndarray, players: Mapping[int, np.ndarray], important: set[int], clock: "Text",
                 marker_size: float) -> dict[int, tuple[float, float, bool, float, float]]:
    """Label positions of the receivers in texts (in that order) at the decision frame, by labels.place_labels: away
    from the player markers (more from the important ones), the reception points, the option arrows and the clock,
    inside the axes."""
    from .labels import place_labels
    fig.canvas.draw()
    px = ax.transData.transform
    rad = np.sqrt(marker_size) / 2 * fig.dpi / 72
    obs = []
    for pid, xy in players.items():
        if np.isfinite(xy).all():
            q = px(xy)
            obs.append(((q[0] - rad, q[1] - rad, q[0] + rad, q[1] + rad), 30.0 if int(pid) in important else 6.0))
    for r in opts.itertuples(index=False):
        q = px((r.dest_x, r.dest_y))
        obs.append(((q[0] - 6, q[1] - 6, q[0] + 6, q[1] + 6), 10.0))
        for u in np.linspace(0.1, 0.9, 9):
            q = px((origin[0] + u * (r.dest_x - origin[0]), origin[1] + u * (r.dest_y - origin[1])))
            obs.append(((q[0] - 2, q[1] - 2, q[0] + 2, q[1] + 2), 2.0))
    c = clock.get_window_extent(fig.canvas.get_renderer())
    obs.append(((c.x0 - 8, c.y0 - 8, c.x1 + 8, c.y1 + 8), 1e4))
    d = opts.set_index("receiver_id")
    items = [dict(key=k, anchor=(d.at[k, "dest_x"], d.at[k, "dest_y"]), text=t, kw=dict(kw),
                  pref=float(np.arctan2(d.at[k, "dest_y"] - origin[1], d.at[k, "dest_x"] - origin[0])))
             for k, t in texts.items()]
    b = ax.get_window_extent()
    return place_labels(fig, ax, items, obs, (b.x0 + 3, b.y0 + 3, b.x1 - 3, b.y1 - 3))


def _gif(mp4: Path, gif: Path) -> None:
    import imageio_ffmpeg
    vf = (f"fps={P.ANIM_GIF_FPS.value},scale={P.ANIM_GIF_WIDTH_PX.value}:-1:flags=lanczos,split[a][b];"
          f"[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5")
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf,
                        str(gif)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg could not write {gif}: {r.stderr[-2000:]}")
