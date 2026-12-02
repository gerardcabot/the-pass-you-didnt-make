"""Private visual-review tool: one pass as a tracking animation to watch beside the broadcast, and a random sample of
passes to review. Reads the cached outputs of a finished run; nothing is fitted or written there.

    from analytics_cup.review import review_pass, sample_review_cases
    cases = sample_review_cases(20, seed=7, by_model="orient_pose", path="cases.csv", outputs=run, opendata=od)
    review_pass(2013725, "8_380", "review.mp4", outputs=run, opendata=od)

review_pass draws the tracking from the start of the passer's possession (at least REVIEW_MIN_SECONDS_BEFORE before the
release) to window_s after it, one video frame per tracking frame, with: the match clock (period and mm:ss, as on the
broadcast) and the frame number; the passer's facing predicted by the orientation model (every frame) and, in the pose
matches, the pose torso facing; the angle between that facing and the direction to the chosen receiver over time with
the model's expected release delay of the chosen option (turn model) against the actual release frame; the ball flight
predicted by the ball-physics model against the real ball; for every option P and the earliest arrival time at the
destination of the teammate and of the best defender; the chosen pass (C), the normal player's (N) and the coach's
(K progress, F free receiver). Not drawn (no per-frame quantity cached): f, V(s), the loss destination, pose skeleton,
the turn model's delay at frames other than the release.
"""
import contextlib
import json
import pickle
from collections.abc import Iterator, Mapping
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

from . import params as P
from .animate import _at, _attack_sign, _numbers, _period_bounds, _read_window
from .evaluate import KEYS, OKEYS, _cache_dir, _match_dir, _match_table, _opendata_dir, _read, evaluate_pass

MARKS = {"typical": "N", "progress": "K", "free_receiver": "F"}
MARK_NAMES = {"C": "chosen pass", "N": "normal player", "K": "coach: progress", "F": "coach: free receiver"}


def ball_fraction(t: np.ndarray | float, flight_s: float, lofted: bool, k_decel: float) -> np.ndarray:
    """Share of the way from the ball's origin to the destination at t seconds after the release, as the ball-physics
    simulation moves it (step3v2.simulate): lofted = constant speed, ground = exponential deceleration k_decel; 1 from
    the flight time on, 0 before the release."""
    t = np.clip(np.asarray(t, float), 0.0, flight_s)
    if lofted or k_decel <= 1e-6:
        return t / max(flight_s, 1e-9)
    return (1.0 - np.exp(-k_decel * t)) / max(1.0 - np.exp(-k_decel * flight_s), 1e-9)


def turn_offset_deg(face: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Absolute angle (degrees, 0 to 180) between the facing and the direction to the receiver, both in radians."""
    d = (np.asarray(direction, float) - np.asarray(face, float) + np.pi) % (2 * np.pi) - np.pi
    return np.degrees(np.abs(d))


def match_clock(timestamp: str | None) -> str:
    """mm:ss of a tracking timestamp 'hh:mm:ss.ff' (the match clock, continuing at 45:00 in the second half)."""
    if not timestamp:
        return "?"
    h, m, s = timestamp.split(":")
    return f"{int(h) * 60 + int(m):02d}:{int(float(s)):02d}"


def frame_clocks(path: Path, first: int, last: int) -> dict[int, tuple[int | None, str]]:
    """(period, mm:ss) of the tracking frames first..last of a tracking jsonl (one line per frame, from 0)."""
    out: dict[int, tuple[int | None, str]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in islice(fh, first, last + 1):
            r = json.loads(line)
            out[int(r["frame"])] = (r["period"], match_clock(r["timestamp"]))
    return out


def review_pass(match_id: int, pass_id: str, out_path: str | Path | None = None, *, window_s: float | None = None,
                outputs: str | Path | None = None, opendata: str | Path | None = None) -> Path:
    """Write the review clip of one pass as an MP4 and return its path (default review_<match>_<pass>.mp4).

    window_s: seconds of play shown after the release frame (default REVIEW_SECONDS_AFTER). The clip starts at the
    passer's possession start, at least REVIEW_MIN_SECONDS_BEFORE before the release. outputs / opendata as
    evaluate_pass; the model files are read from <outputs>/cache."""
    after = float(P.REVIEW_SECONDS_AFTER.value if window_s is None else window_s)
    if not (np.isfinite(after) and after >= 0):
        raise ValueError(f"window_s must be finite and >= 0, got {window_s}")
    mid, eid = int(match_id), str(pass_id)
    cache, od = _cache_dir(outputs), _opendata_dir(opendata)
    tabs = {p: evaluate_pass(mid, eid, priorities=p, outputs=outputs, opendata=opendata) for p in P.REVIEW_PRIORITIES.value}
    base = tabs[P.REVIEW_PRIORITIES.value[0]]
    clip = _clip(mid, eid, cache, od, base, after)
    out = Path(out_path) if out_path is not None else Path.cwd() / f"review_{mid}_{eid}.mp4"
    if out.suffix.lower() != ".mp4":
        raise ValueError(f"out_path must end in .mp4, got {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    _render(clip, tabs, out)
    return out


def sample_review_cases(n: int, seed: int, by_model: str = "all", *, path: str | Path | None = None,
                        outputs: str | Path | None = None, opendata: str | Path | None = None) -> pd.DataFrame:
    """A seeded random sample of n evaluated passes (no hand-picking), as the table the author finds the moments of on
    the broadcast with (REVIEW_SAMPLE_COLUMNS); written to `path` as a CSV when given. by_model (REVIEW_MODELS) restricts
    the pool to the passes that exercise one model; the same (n, seed, by_model, run) gives the same sample."""
    if by_model not in P.REVIEW_MODELS.value:
        raise ValueError(f"by_model must be one of {list(P.REVIEW_MODELS.value)}, got {by_model!r}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    cache, od = _cache_dir(outputs), _opendata_dir(opendata)
    pool = _filter_pool(_pass_pool(cache), by_model)
    if len(pool) < n:
        raise ValueError(f"by_model={by_model!r} has {len(pool)} passes in the run, fewer than n={n}")
    pick = np.random.default_rng(seed).choice(len(pool), size=n, replace=False)
    sample = pool.iloc[np.sort(pick)].sort_values(["match_id", "frame"]).reset_index(drop=True)
    sample["by_model"] = by_model
    out = pd.concat([_describe(g, od) for _, g in sample.groupby("match_id", sort=True)], ignore_index=True)
    out = out[list(P.REVIEW_SAMPLE_COLUMNS.value)]
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
    return out


def _pass_pool(cache: Path) -> pd.DataFrame:
    """One row per evaluated pass of the run: the chosen option's values the by_model filters read."""
    t = _match_table(cache, None)
    chosen = t[t["chosen"]][KEYS + ["period", "frame", "team_id", "passer_id", "receiver_id", "turn_delay_s"]].copy()
    opts = t[t["is_option"]]
    normal = opts.loc[opts.groupby(KEYS)["pi"].idxmax(), KEYS + ["receiver_id"]].rename(
        columns={"receiver_id": "normal_receiver_id"})
    dest = _read(cache, P.API_DEST_FILE.value, OKEYS + ["traj"], None).rename(columns={"player_id": "receiver_id"})
    arr = _read(cache, P.REVIEW_ARRIVAL_FILE.value, OKEYS + ["tau_receiver_full", "tau_best_def_full"], None).rename(
        columns={"player_id": "receiver_id"})
    pool = (chosen.merge(normal, on=KEYS, how="left", validate="one_to_one")
            .merge(dest, on=KEYS + ["receiver_id"], how="left", validate="one_to_one")
            .merge(arr, on=KEYS + ["receiver_id"], how="left", validate="one_to_one"))
    pool["arrival_margin"] = pool["tau_best_def_full"] - pool["tau_receiver_full"]
    return pool.rename(columns={"event_id": "pass_id"}).reset_index(drop=True)


def _filter_pool(pool: pd.DataFrame, by_model: str) -> pd.DataFrame:
    keep = {"all": pd.Series(True, index=pool.index),
            "orient_pose": pool["match_id"].isin(P.ORIENT_POSE_MATCHES.value),
            "flight_lofted": pool["traj"] == "lofted",
            "flight_ground": pool["traj"] == "ground",
            "turn_long": pool["turn_delay_s"] >= pool["turn_delay_s"].median(),
            "arrival_contested": pool["arrival_margin"] <= pool["arrival_margin"].median(),
            "normal_differs": pool["receiver_id"] != pool["normal_receiver_id"]}[by_model]
    return pool[keep].reset_index(drop=True)


def _describe(g: pd.DataFrame, opendata: Path) -> pd.DataFrame:
    """Teams, date, passer and the broadcast clock of the passes g of one match."""
    mid = int(g["match_id"].iloc[0])
    folder = _match_dir(opendata, mid)
    match = json.loads((folder / f"{mid}_match.json").read_text(encoding="utf-8"))
    frames = g["frame"].astype(int).to_numpy()
    clocks = frame_clocks(folder / f"{mid}_tracking_extrapolated.jsonl", int(frames.min()), int(frames.max()))
    who = {int(p["id"]): (p["number"], p["short_name"]) for p in match["players"]}
    teams = {int(match["home_team"]["id"]): match["home_team"]["short_name"],
             int(match["away_team"]["id"]): match["away_team"]["short_name"]}
    return g.assign(period=[clocks[int(f)][0] for f in frames], clock=[clocks[int(f)][1] for f in frames],
                    minute=[int(c[1].split(":")[0]) for c in (clocks[int(f)] for f in frames)],
                    home_team=match["home_team"]["short_name"], away_team=match["away_team"]["short_name"],
                    date_utc=str(match["date_time"])[:10], team=g["team_id"].map(lambda t: teams[int(t)]),
                    passer_number=g["passer_id"].map(lambda p: who[int(p)][0]),
                    passer_name=g["passer_id"].map(lambda p: who[int(p)][1]))


class _Clip:
    """Everything one review clip draws, in the attacking frame, one entry per tracking frame of `frames`."""

    def __init__(self, **kw: object) -> None:
        self.__dict__.update(kw)


def _clip(mid: int, eid: str, cache: Path, opendata: Path, base: pd.DataFrame, after: float) -> _Clip:
    folder = _match_dir(opendata, mid)
    match = json.loads((folder / f"{mid}_match.json").read_text(encoding="utf-8"))
    chosen = base[base["chosen"]].iloc[0]
    dec, passer, rec = int(chosen["frame"]), int(chosen["passer_id"]), int(chosen["receiver_id"])
    tr = int(P.TRACKING_FPS.value)
    start = _read(cache, "step1c_passes", KEYS + ["frame_start"], mid)
    start = int(start[start["event_id"] == eid]["frame_start"].iloc[0])
    first = min(start, dec - int(round(P.REVIEW_MIN_SECONDS_BEFORE.value * tr)))
    last = dec + int(np.ceil(after * tr))
    path = folder / f"{mid}_tracking_extrapolated.jsonl"
    w = _read_window(path, max(0, first - 1), last + 1, match)
    lo, hi = _period_bounds(w, dec)
    frames = np.arange(max(first, lo), min(last, hi) + 1)
    sign = _attack_sign(w, dec, base)
    pos = [_at(w, float(f), sign) for f in frames]
    ids = w.ids.tolist()
    j = ids.index(passer)
    jr = ids.index(rec)
    passer_xy = np.array([p[0][j] for p in pos])
    rec_xy = np.array([p[0][jr] for p in pos])
    face_pred = _predicted_facing(cache, opendata, mid, passer, frames)
    face_pose = _pose_facing(cache, mid, passer, frames)
    flight = _flight(cache, mid, eid, base)
    arrival = _read(cache, P.REVIEW_ARRIVAL_FILE.value, OKEYS + ["tau_receiver_full", "tau_best_def_full"], mid)
    arrival = arrival[arrival["event_id"] == eid].set_index("player_id")
    return _Clip(match=match, num=_numbers(match), window=w, sign=sign, frames=frames, dec=dec, passer=passer, rec=rec,
                 passer_xy=passer_xy, rec_xy=rec_xy, face_pred=face_pred, face_pose=face_pose, flight=flight,
                 arrival=arrival, clocks=frame_clocks(path, int(frames[0]), int(frames[-1])),
                 delay=float(chosen["turn_delay_s"]))


def _predicted_facing(cache: Path, opendata: Path, mid: int, passer: int, frames: np.ndarray) -> np.ndarray | None:
    """Passer's facing (attacking frame) at every frame from the fitted orientation model, the way
    pipeline/orient_apply.predict_passers applies it at the contact frame; None if the model file is absent."""
    path = cache / P.REVIEW_ORIENT_MODEL_FILE.value
    if not path.is_file():
        return None
    from .newmatch import _pipeline
    _pipeline()
    import orient_common as C
    from orient_model import predict
    with open(path, "rb") as fh:
        model = pickle.load(fh)
    kmax = int(round(max(P.ORIENT_W_GRID.value) * C.FPS)) + 3
    need = {int(f) - k for f in frames for k in range(kmax + 1)}
    with _opendata_of(C, opendata):
        dense = C.dense_tracking(mid, need)
    if passer not in dense["pidx"]:
        return None
    fi = frames.astype(int)
    pj = np.full(len(fi), dense["pidx"][passer])
    face, _ = predict(model, pd.DataFrame(C.features(dense, fi, pj, P.ORIENT_W_GRID.value)))
    return np.asarray(face, float)


@contextlib.contextmanager
def _opendata_of(module: object, opendata: Path) -> Iterator[None]:
    """Point the match locations of the orientation module at `opendata` for the duration of a call."""
    keep = module.match_dir, module.load_match
    module.match_dir = lambda m: _match_dir(opendata, int(m))
    module.load_match = lambda m: json.loads((_match_dir(opendata, int(m)) / f"{int(m)}_match.json").read_text(
        encoding="utf-8"))
    try:
        yield
    finally:
        module.match_dir, module.load_match = keep


def _pose_facing(cache: Path, mid: int, passer: int, frames: np.ndarray) -> np.ndarray | None:
    """Pose torso facing (attacking frame) of the passer at every frame (NaN where the pose is missing); None outside
    the pose matches."""
    path = cache / P.REVIEW_POSE_DIR.value / P.REVIEW_POSE_FILE.value.format(match_id=mid)
    if not path.is_file():
        return None
    d = pd.read_parquet(path, columns=["frame", "player_id", "torso_n"],
                        filters=[("player_id", "==", int(passer)), ("frame", ">=", int(frames[0])),
                                 ("frame", "<=", int(frames[-1]))])
    return d.set_index("frame")["torso_n"].reindex(frames).to_numpy(float)


def _flight(cache: Path, mid: int, eid: str, base: pd.DataFrame) -> dict:
    """Predicted ball flight of the chosen option: origin, destination, flight time, trajectory class and the ground
    deceleration of the run's ball physics."""
    chosen = base[base["chosen"]].iloc[0]
    d = _read(cache, P.API_DEST_FILE.value, OKEYS + ["dest_T_v2", "traj"], mid)
    d = d[(d["event_id"] == eid) & (d["player_id"] == int(chosen["receiver_id"]))].iloc[0]
    ctx_path = cache / P.API_BUNDLE_DIR.value / P.API_BUNDLE_CTX_FILE.value
    if not ctx_path.is_file():
        raise FileNotFoundError(f"{ctx_path} is missing: the ball physics (deceleration) of the run is read from the "
                                f"model bundle (run_all.py stage bundle)")
    with open(ctx_path, "rb") as fh:
        k = float(pickle.load(fh)["ballp"]["k_decel"])
    return dict(origin=np.array([chosen["ball_x"], chosen["ball_y"]], float),
                dest=np.array([chosen["dest_x"], chosen["dest_y"]], float), T=float(d["dest_T_v2"]),
                lofted=str(d["traj"]) == "lofted", k=k)


def _marks(tabs: Mapping[str, pd.DataFrame], chosen_id: int) -> dict[int, str]:
    marks: dict[int, str] = {chosen_id: "C"}
    for name, t in tabs.items():
        rid = int(t[t["is_best_priority"]].iloc[0]["receiver_id"])
        marks[rid] = marks[rid] + "+" + MARKS[name] if rid in marks else MARKS[name]
    return marks


def _render(c: _Clip, tabs: Mapping[str, pd.DataFrame], out: Path) -> None:
    import imageio.v2 as imageio
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from .evaluate import _pitch, _zoom_limits

    st = {**P.API_PLOT_STYLE.value, **P.REVIEW_STYLE.value}
    W, H, dpi = st["width_px"], st["height_px"], st["dpi"]
    tr = float(P.TRACKING_FPS.value)
    base = tabs[P.REVIEW_PRIORITIES.value[0]]
    opts = base[base["is_option"]].set_index("receiver_id")
    marks = _marks(tabs, c.rec)
    fl, w, s, dec = c.flight, c.window, c.sign, c.dec
    teams = {int(c.match[k]["id"]): c.match[k]["short_name"] for k in ("home_team", "away_team")}
    team = int(base["team_id"].iloc[0])
    team_of = {int(p["id"]): int(p["team_id"]) for p in c.match["players"]}
    ids = w.ids.tolist()
    own = np.array([team_of.get(int(p)) == team for p in ids])
    face = np.where(own, st["attacker"], st["defender"])

    fig = Figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    rect = [0.01, 0.31, 0.64, 0.60]
    ax = fig.add_axes(rect)
    _pitch(c.match, st).draw(ax=ax)
    balls = np.array([_at(w, float(f), s)[1] for f in c.frames]).reshape(-1, 2)
    xs = np.concatenate([c.passer_xy[:, 0], balls[:, 0], opts["dest_x"], [fl["dest"][0]]])
    ys = np.concatenate([c.passer_xy[:, 1], balls[:, 1], opts["dest_y"], [fl["dest"][1]]])
    (x0, x1), (y0, y1) = _zoom_limits(c.match, xs, ys, st["zoom_pad_m"])
    target = rect[2] * W / (rect[3] * H)
    if (x1 - x0) / (y1 - y0) < target:
        cx, half = (x0 + x1) / 2, (y1 - y0) * target / 2
        x0, x1 = cx - half, cx + half
    else:
        cy, half = (y0 + y1) / 2, (x1 - x0) / target / 2
        y0, y1 = cy - half, cy + half
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    for rid, r in opts.iterrows():
        mark = marks.get(int(rid), "")
        ax.scatter([r["dest_x"]], [r["dest_y"]], s=st["marker_size"] * (0.9 if mark else 0.35),
                   marker="D" if "C" in mark else "*" if mark else "o", color=st["chosen"] if "C" in mark else (
                       st["best"] if mark else "white"), edgecolor="black", lw=1.0, zorder=5)
        ax.text(r["dest_x"], r["dest_y"] + 1.6, f"#{c.num.get(int(rid), '?')}{(' ' + mark) if mark else ''}",
                fontsize=st["font_label"], fontweight="bold" if mark else "normal", ha="center", va="bottom", zorder=6)
    ax.plot([fl["origin"][0], fl["dest"][0]], [fl["origin"][1], fl["dest"][1]], ls=":", lw=1.4, color=st["ball_pred"],
            zorder=3)

    dots = ax.scatter(np.zeros(len(ids)), np.zeros(len(ids)), s=st["marker_size"], zorder=8)
    labels = [ax.text(0, 0, str(c.num.get(int(p), "")), fontsize=st["font_number"], ha="center", va="center",
                      fontweight="bold", zorder=9) for p in ids]
    ball_dot = ax.scatter([np.nan], [np.nan], s=st["marker_size"] * 0.33, color=st["ball"], edgecolor="black", lw=1.2,
                          zorder=8.5)
    pred_dot = ax.scatter([np.nan], [np.nan], s=st["marker_size"] * 0.4, facecolor="none", edgecolor=st["ball_pred"],
                          lw=2.6, zorder=8.6)
    trail, = ax.plot([], [], color="#B8860B", lw=2.0, alpha=0.7, zorder=7)
    arrow_kw = dict(arrowstyle="-|>", lw=3.2, mutation_scale=22, zorder=10)
    arrow_pred = ax.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(color=st["predicted"], **arrow_kw))
    arrow_pose = ax.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(color=st["pose"], **arrow_kw))
    aim = ax.plot([], [], ls="--", lw=1.2, color=st["turn"], zorder=4)[0]

    home, away = (teams[int(c.match[k]["id"])] for k in ("home_team", "away_team"))
    fig.text(0.01, 0.975, f"{home} vs {away}   ·   {str(c.match['date_time'])[:10]}", fontsize=st["font_header"],
             fontweight="bold", va="top")
    passer_num = c.num.get(c.passer, "?")
    fig.text(0.01, 0.935, f"{teams.get(team, '')} attacking left to right   ·   passer #{passer_num} "
                          f"{base['passer_name'].iloc[0] if pd.notna(base['passer_name'].iloc[0]) else ''}   ·   "
                          f"pass {base['event_id'].iloc[0]}", fontsize=st["font_label"] + 3, va="top", color="#333333")
    clock = fig.text(0.99, 0.975, "", fontsize=st["font_clock"], fontweight="bold", ha="right", va="top")
    status = fig.text(0.99, 0.925, "", fontsize=st["font_clock"] - 4, ha="right", va="top")
    legend = [Line2D([], [], color=st["predicted"], lw=3, label="facing predicted by the orientation model"),
              Line2D([], [], marker="o", mfc="none", mec=st["ball_pred"], mew=2.6, ls="", ms=11,
                     label="ball predicted by the flight model"),
              Line2D([], [], marker="o", ls="", ms=9, color=st["ball"], mec="black", label="real ball"),
              Line2D([], [], marker="o", ls="", ms=11, mfc="white", mec="#555555", label="position estimated (off camera)")]
    if c.face_pose is not None:
        legend.insert(1, Line2D([], [], color=st["pose"], lw=3, label="facing from the pose data"))
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.01, 0.255), ncol=3, fontsize=st["font_note"],
               frameon=False)

    ta = fig.add_axes([0.06, 0.06, 0.58, 0.14])
    t_rel = (c.frames - dec) / tr
    pred_off, pose_off = (None if f is None else turn_offset_deg(f, _direction(c)) for f in (c.face_pred, c.face_pose))
    for off, col, lab in ((pred_off, st["predicted"], "model facing"), (pose_off, st["pose"], "pose facing")):
        if off is not None:
            ta.plot(t_rel, off, color=col, lw=2.2, label=lab)
    ta.axvline(0.0, color=st["release"], lw=2.4, label="actual release (contact frame)")
    ta.axvline(-c.delay, color=st["turn"], lw=2.4, ls="--", label=f"model: turn needed {c.delay:.2f} s before release")
    cursor = ta.axvline(t_rel[0], color="black", lw=1.4)
    ta.set_xlim(t_rel[0], t_rel[-1])
    ta.set_ylim(0, 180)
    ta.set_yticks([0, 90, 180])
    ta.set_ylabel("turn to receiver (deg)", fontsize=st["font_note"])
    ta.set_xlabel("seconds from the release", fontsize=st["font_note"])
    ta.tick_params(labelsize=st["font_note"])
    handles, names = ta.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower left", bbox_to_anchor=(0.665, 0.21), fontsize=st["font_note"], frameon=False)

    x_to, x_tag, x_p, x_a, x_d, x_m = 0.665, 0.715, 0.775, 0.84, 0.91, 0.985
    top = 0.83
    fig.text(0.665, 0.875, "Options (best P first)", fontsize=st["font_table"] + 2, fontweight="bold", va="center")
    for x, h, ha in ((x_to, "pass to", "left"), (x_p, "P", "right"), (x_a, "teammate", "right"), (x_d, "defender", "right"),
                     (x_m, "margin", "right")):
        fig.text(x, top, h, fontsize=st["font_table"] - 1, fontweight="bold", ha=ha, va="center", color="#444444")
    fig.text(x_a, top - 0.022, "arrives (s)", fontsize=st["font_note"] - 1, ha="right", va="center", color="#444444")
    fig.text(x_d, top - 0.022, "arrives (s)", fontsize=st["font_note"] - 1, ha="right", va="center", color="#444444")
    rows = opts.sort_values("p_success", ascending=False)
    for k, (rid, r) in enumerate(rows.iterrows()):
        y = top - 0.06 - k * 0.043
        a = c.arrival.loc[int(rid)] if int(rid) in c.arrival.index else None
        tt, td = (np.nan, np.nan) if a is None else (float(a["tau_receiver_full"]), float(a["tau_best_def_full"]))
        mark = marks.get(int(rid), "")
        fw = "bold" if mark else "normal"
        fig.text(x_to, y, f"#{c.num.get(int(rid), '?')}", fontsize=st["font_table"], fontweight=fw, va="center")
        fig.text(x_tag, y, mark, fontsize=st["font_table"], fontweight="bold", va="center", color=st["turn"])
        fig.text(x_p, y, f"{r['p_success']:.2f}", fontsize=st["font_table"], fontweight=fw, ha="right", va="center")
        fig.text(x_a, y, f"{tt:.2f}", fontsize=st["font_table"], ha="right", va="center")
        fig.text(x_d, y, f"{td:.2f}", fontsize=st["font_table"], ha="right", va="center")
        fig.text(x_m, y, f"{td - tt:+.2f}", fontsize=st["font_table"], ha="right", va="center",
                 color=st["chosen"] if td - tt > 0 else st["defender"])
    foot = ("C chosen   N normal player (argmax pi')\nK coach: progress   F coach: free receiver\n"
            "arrival = earliest time the teammate or the best\ndefender can reach the destination; "
            "margin = defender\nminus teammate (positive: the teammate is there first)\n"
            f"chosen ball flight predicted {fl['T']:.2f} s ({'lofted' if fl['lofted'] else 'ground'})\n"
            f"turn delay predicted {c.delay:.2f} s")
    fig.text(0.665, 0.005, foot, fontsize=st["font_note"], va="bottom", color="#333333", linespacing=1.5)

    hold = int(round(P.REVIEW_HOLD_S.value * P.REVIEW_VIDEO_FPS.value))
    order = list(range(len(c.frames)))
    k_dec = int(np.flatnonzero(c.frames == dec)[0])
    order[k_dec + 1:k_dec + 1] = [k_dec] * hold
    quality = ["-crf", str(P.ANIM_CRF.value), "-preset", "medium", "-an"]
    writer = imageio.get_writer(str(out), fps=float(P.REVIEW_VIDEO_FPS.value), codec="libx264", pixelformat="yuv420p",
                                quality=None, macro_block_size=8, ffmpeg_params=quality)
    try:
        for k in order:
            f = int(c.frames[k])
            xy, ball, det = _at(w, float(f), s)
            ok = np.isfinite(xy).all(1)
            dots.set_offsets(np.where(ok[:, None], xy, 0.0))
            dots.set_facecolors([fc if d else "white" for fc, d in zip(face, det, strict=True)])
            dots.set_edgecolors(["black" if int(p) == c.passer else fc for p, fc in zip(ids, face, strict=True)])
            dots.set_linewidths([3.0 if int(p) == c.passer else 1.6 for p in ids])
            dots.set_sizes(np.where(ok, st["marker_size"], 0.0))
            for i, t in enumerate(labels):
                t.set_visible(bool(ok[i]))
                if ok[i]:
                    t.set_position((xy[i, 0], xy[i, 1]))
                    t.set_color("white" if det[i] else face[i])
            ball_dot.set_offsets([ball] if np.isfinite(ball).all() else [[np.nan, np.nan]])
            past = balls[max(0, k - int(P.ANIM_TRAIL_S.value * tr)):k + 1]
            trail.set_data(past[:, 0], past[:, 1])
            after_release = f >= dec
            if after_release:
                u = float(ball_fraction((f - dec) / tr, fl["T"], fl["lofted"], fl["k"]))
                pred_dot.set_offsets([fl["origin"] + u * (fl["dest"] - fl["origin"])])
            else:
                pred_dot.set_offsets([[np.nan, np.nan]])
            p = c.passer_xy[k]
            for art, ang in ((arrow_pred, c.face_pred), (arrow_pose, c.face_pose)):
                show = ang is not None and np.isfinite(ang[k]) and np.isfinite(p).all()
                art.set_visible(bool(show))
                if show:
                    art.xy = (p[0] + P.REVIEW_ARROW_M.value * np.cos(ang[k]), p[1] + P.REVIEW_ARROW_M.value * np.sin(ang[k]))
                    art.set_position((p[0], p[1]))
            r = c.rec_xy[k]
            aim.set_data([p[0], r[0]], [p[1], r[1]])
            cursor.set_xdata([t_rel[k], t_rel[k]])
            period, mmss = c.clocks[f]
            clock.set_text(f"P{period}  {mmss}   frame {f}")
            status.set_text(f"{(f - dec) / tr:+.1f} s from the release" + ("   RELEASE" if f == dec else ""))
            canvas.draw()
            writer.append_data(np.asarray(canvas.buffer_rgba())[:, :, :3])
    finally:
        writer.close()


def _direction(c: _Clip) -> np.ndarray:
    """Direction (radians, attacking frame) from the passer to the chosen receiver at every frame of the clip."""
    d = c.rec_xy - c.passer_xy
    return np.arctan2(d[:, 1], d[:, 0])
