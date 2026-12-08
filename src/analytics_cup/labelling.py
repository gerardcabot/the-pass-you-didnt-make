"""Blind labelling: the 2D play of a pass up to its release, with nothing the model computes, for a coach to say
which teammate the passer should pass to (the labels of coach.fit_coach_model) without anchoring on our numbers.

A clip shows the pitch, the ball, the opponents and the passer's teammates with their shirt numbers (the candidate
receivers), from the passer's reception (params.API_LABEL_MIN_LEAD_S) to the release frame, then holds the release
frame (params.API_LABEL_FREEZE_S); the PNG is that frame. Never shown: EV, P, V, pi', any best / normal / chosen
marker, colours by value, and anything after the release: the tracking is read only up to the release frame, so the
real pass and its outcome cannot appear. export_blind_labelling writes one clip per pass in a shuffled order
(params.API_LABEL_SEED), a labels.csv for the coach to fill with the shirt number he would pass to, and the
candidates.csv that read_blind_labels uses to turn the numbers into the (match_id, event_id, receiver_id) labels of
fit_coach_model.
"""
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import params as P
from .animate import _Window, _at, _attack_sign, _numbers, _period_bounds, _read_window, segment_frames
from .evaluate import _cache_dir, _match_dir, _match_table, _opendata_dir, _pitch

if TYPE_CHECKING:
    from matplotlib.figure import Figure

PLAN_COLUMNS = ["frame", "time_s", "stage", "tracking_frame"]
"""label_plan columns: frame = video frame; stage = play (reception to release) or freeze (the release frame held);
tracking_frame = tracking frame shown (fractional: interpolated), never after the release."""
TEMPLATE_COLUMNS = ["order", "clip", "match_id", "event_id", "receiver_number"]
CANDIDATE_COLUMNS = ["match_id", "event_id", "receiver_number", "receiver_id", "is_option"]


@dataclass(frozen=True)
class BlindPass:
    match_id: int
    event_id: str
    minute: int
    release: int
    start: int
    passer: int
    team: int
    sign: float
    match: dict
    track: _Window
    candidates: pd.DataFrame


def blind_pass(match_id: int, event_id: str, *, outputs: str | Path | None = None,
               opendata: str | Path | None = None) -> BlindPass:
    """What a blind clip needs: the release frame (the decision frame of the chain), the start, the passer, the
    tracking up to the release and the candidates (every teammate, with shirt number)."""
    mid, eid = int(match_id), str(event_id)
    rows = _match_table(_cache_dir(outputs), mid)
    rows = rows[rows["event_id"] == eid]
    if not len(rows):
        raise ValueError(f"event {eid} of match {mid} is not an open-play pass evaluated by the chain")
    first = rows.iloc[0]
    release, tr = int(first["frame"]), int(P.TRACKING_FPS.value)
    start = min(int(first["frame_start"]), release - int(np.ceil(P.API_LABEL_MIN_LEAD_S.value * tr)))
    folder = _match_dir(_opendata_dir(opendata), mid)
    path = folder / f"{mid}_match.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: the pitch size and shirt numbers come from it")
    match = json.loads(path.read_text(encoding="utf-8"))
    track = _read_window(folder / f"{mid}_tracking_extrapolated.jsonl", max(0, start), release, match)
    lo, _ = _period_bounds(track, release)
    num = _numbers(match)
    cand = rows[["receiver_id", "is_option"]].assign(match_id=mid, event_id=eid)
    cand["receiver_number"] = [num.get(int(r)) for r in cand["receiver_id"]]
    return BlindPass(mid, eid, int(first["minute"]), release, max(lo, start), int(first["passer_id"]),
                     int(first["team_id"]), _attack_sign(track, release, rows), match, track,
                     cand[CANDIDATE_COLUMNS].reset_index(drop=True))


def label_plan(match_id: int, event_id: str, *, fps: float | None = None, outputs: str | Path | None = None,
               opendata: str | Path | None = None) -> pd.DataFrame:
    """The frames of the blind clip (PLAN_COLUMNS)."""
    return _plan(blind_pass(match_id, event_id, outputs=outputs, opendata=opendata), _fps(fps))


def _fps(fps: float | None) -> float:
    rate = float(P.ANIM_FPS.value if fps is None else fps)
    if not (np.isfinite(rate) and rate > 0):
        raise ValueError(f"fps must be positive, got {fps}")
    return rate


def _plan(bp: BlindPass, fps: float) -> pd.DataFrame:
    tr = float(P.TRACKING_FPS.value)
    n_play = int(np.floor((bp.release - bp.start) * fps / tr)) + 1
    play = np.minimum(bp.release - (n_play - 1 - np.arange(n_play)) * tr / fps, bp.release)
    freeze = np.full(segment_frames(P.API_LABEL_FREEZE_S.value, fps), float(bp.release))
    q = np.r_[play, freeze]
    return pd.DataFrame({"frame": np.arange(len(q)), "time_s": np.arange(len(q)) / fps,
                         "stage": ["play"] * n_play + ["freeze"] * len(freeze), "tracking_frame": q})[PLAN_COLUMNS]


def blind_figure(bp: BlindPass, tracking_frame: float) -> "Figure":
    """One frame of the blind clip: pitch, ball, opponents, the passer's teammates numbered, the passer ringed, and a
    header naming the passer and the question; nothing else."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if tracking_frame > bp.release:
        raise ValueError(f"frame {tracking_frame} is after the release {bp.release}: the clip ends at the release")
    st = {**P.API_PLOT_STYLE.value, **P.ANIM_STYLE.value}
    W, H, dpi = st["width_px"], st["height_px"], st["dpi"]
    fig = Figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.86])
    _pitch(bp.match, st).draw(ax=ax)
    team_of = {int(p["id"]): int(p["team_id"]) for p in bp.match["players"]}
    num = _numbers(bp.match)
    xy, ball, det = _at(bp.track, float(tracking_frame), bp.sign)
    for k, pid in enumerate(bp.track.ids.tolist()):
        if not np.isfinite(xy[k]).all():
            continue
        own = team_of.get(int(pid)) == bp.team
        face = st["attacker"] if own else st["defender"]
        ax.scatter([xy[k, 0]], [xy[k, 1]], s=st["marker_size"], color=face if det[k] else "white",
                   edgecolor="black" if int(pid) == bp.passer else face, lw=3.0 if int(pid) == bp.passer else 1.6,
                   zorder=8)
        if own:
            ax.text(xy[k, 0], xy[k, 1], str(num.get(int(pid), "")), fontsize=st["font_number"], ha="center",
                    va="center", fontweight="bold", color="white" if det[k] else face, zorder=9)
    if np.isfinite(ball).all():
        ax.scatter([ball[0]], [ball[1]], s=st["marker_size"] * 0.33, color="#FFD400", edgecolor="black", lw=1.2,
                   zorder=10)
    fig.text(0.02, 0.975, f"Minute {bp.minute}: #{num.get(bp.passer, '?')} has the ball, attacking left to right. "
                          f"Which teammate should he pass to?", fontsize=st["font_header"], fontweight="bold",
             va="top")
    fig.text(0.02, 0.925, "Blue = his team (shirt numbers), orange = opponents, white = position estimated off "
                          "camera, yellow = ball. The clip stops when he releases the ball.",
             fontsize=st["font_sub"], va="top", color="#333333")
    return fig


def label_view(match_id: int, event_id: str, *, path: str | Path | None = None, png: bool = True,
               fps: float | None = None, outputs: str | Path | None = None,
               opendata: str | Path | None = None) -> Path:
    """Write the blind clip of one pass as an MP4 (default blind_<match>_<event>.mp4 in the working directory) and,
    with png, its release frame next to it; return the MP4 path."""
    bp = blind_pass(match_id, event_id, outputs=outputs, opendata=opendata)
    out = Path(path) if path is not None else Path.cwd() / f"blind_{bp.match_id}_{bp.event_id}.mp4"
    if out.suffix.lower() != ".mp4":
        raise ValueError(f"path must end in .mp4 (the PNG is written next to it), got {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    _write(bp, _plan(bp, _fps(fps)), out, _fps(fps))
    if png:
        blind_figure(bp, float(bp.release)).savefig(out.with_suffix(".png"), dpi=P.ANIM_STYLE.value["dpi"])
    return out


def _write(bp: BlindPass, plan: pd.DataFrame, out: Path, fps: float) -> None:
    import imageio.v2 as imageio
    quality = ["-crf", str(P.ANIM_CRF.value), "-preset", "medium", "-an"]
    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", pixelformat="yuv420p", quality=None,
                                macro_block_size=8, ffmpeg_params=quality)
    try:
        for q in plan["tracking_frame"]:
            fig = blind_figure(bp, float(q))
            fig.canvas.draw()
            writer.append_data(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    finally:
        writer.close()


def export_blind_labelling(passes: pd.DataFrame | Sequence[tuple[int, str]], folder: str | Path, *,
                           seed: int | None = None, mp4: bool = True, fps: float | None = None,
                           outputs: str | Path | None = None, opendata: str | Path | None = None) -> Path:
    """One blind clip per pass (<order>.mp4 and <order>.png, order shuffled with seed, default
    params.API_LABEL_SEED; mp4=False writes the PNGs only), labels.csv (TEMPLATE_COLUMNS, receiver_number empty for
    the coach to fill) and candidates.csv (CANDIDATE_COLUMNS) in folder; returns the labels.csv path."""
    keys = pd.DataFrame(passes, columns=["match_id", "event_id"]) if not isinstance(passes, pd.DataFrame) \
        else passes[["match_id", "event_id"]].copy()
    keys = keys.astype({"match_id": int, "event_id": str}).drop_duplicates().reset_index(drop=True)
    if not len(keys):
        raise ValueError("no passes to export")
    rng = np.random.default_rng(int(P.API_LABEL_SEED.value) if seed is None else seed)
    keys = keys.iloc[rng.permutation(len(keys))].reset_index(drop=True)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    width = max(3, len(str(len(keys))))
    rows, cands = [], []
    for k, r in enumerate(keys.itertuples(index=False), start=1):
        clip = f"{k:0{width}d}"
        bp = blind_pass(r.match_id, r.event_id, outputs=outputs, opendata=opendata)
        if mp4:
            _write(bp, _plan(bp, _fps(fps)), out / f"{clip}.mp4", _fps(fps))
        blind_figure(bp, float(bp.release)).savefig(out / f"{clip}.png", dpi=P.ANIM_STYLE.value["dpi"])
        rows.append(dict(order=k, clip=clip, match_id=bp.match_id, event_id=bp.event_id, receiver_number=pd.NA))
        cands.append(bp.candidates)
    pd.DataFrame(rows, columns=TEMPLATE_COLUMNS).to_csv(out / "labels.csv", index=False)
    pd.concat(cands, ignore_index=True).to_csv(out / "candidates.csv", index=False)
    return out / "labels.csv"


def read_blind_labels(folder: str | Path) -> pd.DataFrame:
    """The filled labels.csv of export_blind_labelling as fit_coach_model labels (match_id, event_id, receiver_id):
    rows left empty are skipped; a number that is not a teammate of that pass raises ValueError."""
    root = Path(folder)
    lab = pd.read_csv(root / "labels.csv", dtype={"event_id": str})
    cand = pd.read_csv(root / "candidates.csv", dtype={"event_id": str})
    lab = lab[lab["receiver_number"].notna()].astype({"receiver_number": int})
    m = lab.merge(cand, on=["match_id", "event_id", "receiver_number"], how="left")
    bad = m[m["receiver_id"].isna()]
    if len(bad):
        raise ValueError(f"shirt numbers that are not a teammate of their pass: "
                         f"{bad[['clip', 'receiver_number']].values.tolist()[:5]}")
    return m[["match_id", "event_id", "receiver_id"]].astype({"receiver_id": int}).reset_index(drop=True)
