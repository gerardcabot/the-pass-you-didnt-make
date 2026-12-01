"""1-minute submission video (Analytics Cup 2.0): MP4 H.264, 1920x1080, 30 fps, exactly 60 s, no audio.

Usage:
    python pipeline/make_video.py                 # -> outputs/figures/video_1min.mp4 + video_frames/scene*.png

Material: only the project's own figures and tracking animations (no broadcast video):
    outputs/figures/fig1_case.gif / fig1_case.png   (pipeline/readme_figures.py --stage fig1)
    outputs/step5_v8_examples/cases.csv -> its first row with STEP5_V8_VIDEO_CASE_COLUMN True (v8 perception example,
                                    head-pose view cone)
    outputs/figures/fig2_profiles.png               (pipeline/readme_figures.py --stage fig2)
Script: docs/video_script.md (adjustments to the draft are documented there).

Every constant below is a [REGLA] of presentation (layout, timing, typography), not a modelling constant.
Every number in the on-screen text is copied from README.md, whose sources are in docs/README_sources.md.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR

FIG = OUTPUT_DIR / "figures"
V8 = OUTPUT_DIR / "step5_v8_examples"

# ---------------------------------------------------------------- configuration: [REGLA] presentation
W, H, FPS = 1920, 1080, 30              # [REGLA] competition-friendly 1080p30
TOTAL_S = 60                            # [REGLA] exactly 60 s
HEADER_H, CAPTION_H = 96, 220           # [REGLA] dark bands: scene title on top, subtitles below
FADE_S = 0.35                           # [REGLA] fade through black at every scene boundary
FONT_HEAD, FONT_SUB, FONT_SMALL, FONT_CARD_TITLE, FONT_CARD = 46, 40, 30, 78, 42   # [REGLA] px, laptop-legible
BG_DARK, FG_TEXT, FG_ACCENT = (18, 22, 30), (245, 245, 245), (250, 204, 21)
CONTENT_BG = (255, 255, 255)            # the matplotlib figures have a white background
V8_CROP = (30, 64, 830, 552)            # [REGLA] drop the v8 GIF's own (Spanish) title and footer, keep the pitch

TITLE = "The Pass You Didn't Make"
# (duration s, header, [subtitle lines]); durations must sum to TOTAL_S
SCENES = [
    (8, "One pass, every option",
     ["Every pass is a choice. We don't grade the pass he made.",
      "We grade the passes he could have made.",
      "(An illustrative pass, chosen by the authors.)"]),
    (12, "1 · How likely is each pass to arrive?",
     ["A physical model simulates the ball and every player's run for each teammate:",
      "out-of-match AUC 0.905 where SkillCorner's xPass exists, equal to xPass.",
      "The passer's turn time, learned from body pose, changes the best option in 9.2 %."]),
    (10, "2 · What is each pass worth?",
     ["EV = P(success) · value if it arrives + (1 − P) · value if it is lost.",
      "★ #19 is best by EV (0.100) and the coach's progress pick; normal player: #77.",
      "His choice ◆ #32 is the coach's free-receiver pick: it costs 0.063 of EV."]),
    (10, "3 · Did he see it?",
     ["Head pose gives a ±60° view cone. ★ = best-EV option, not scanned; ◆ = chosen.",
      "In the 2 matches with pose (1 433 passes) the chosen option was in view",
      "93.9 % of the time; the other options 72.4 %."]),
    (12, "4 · Every passer gets a profile",
     ["How well he chooses, with a 95 % interval: 18 of 100 exclude the mean,",
      "about 5 by chance. A coach sets priorities (progression, a free receiver)",
      "and gets the best pass under them and the EV it costs."]),
    (8, "Honest limits", []),
]
CARD_LINES = [  # scene 6 text card (README "What decision means" + "Limitations")
    ("Tests pre-registered; amendments and later choices documented.", FG_TEXT),
    ("", FG_TEXT),
    ("• Risk: whether outcomes support the risk premium is undetermined.", FG_TEXT),
    ("• Perception: head pose for 2 matches only (proof of concept).", FG_TEXT),
    ("• Execution: no per-player signal, shown but not ranked.", FG_TEXT),
    ("", FG_TEXT),
    ("The README says which, and why.", FG_ACCENT),
]
# [REGLA] scene 1: fig1 GIF (0.1 s of play per GIF frame, shown at S1_GIF_FRAME_S = 1.5x slower than real time) up to
# the last frame before the decision; at the decision frame (t = 0) the option lines appear, cross-faded over S1_FADE_S.
S1_DECISION, S1_GIF_FRAME_S, S1_FADE_S = 30, 0.15, 1.0
FULL = (0.0, 0.0, 1.0, 1.0)
# [REGLA] zooms: (start box, end box, (start, end) as fractions of the scene); hold before and after, so that the
# verification frame (FRAME_AT) and most of the scene show a static, uncut view. End boxes were chosen so that no
# label box is cut (checked on the PNG pixel layout).
S2_ZOOM = (FULL, (0.34, 0.13, 0.79, 0.62), (0.10, 0.40))             # the pitch labels around the passer: P per option
S3_ZOOM = (FULL, FULL, (0.0, 1.0))                                   # full figure: the table of bests and EV costs
S5_ZOOM = (FULL, (0.0, 0.0, 0.50, 1.0), (0.35, 0.55))                # both profiles, then the first one (F. De Vries)
CRF = 18                                # [REGLA] x264 quality (lower = sharper); 18 keeps small figure text clean and the file far under ~20 MB
FRAME_AT = 0.6                          # [REGLA] verification frame: 60 % into each scene

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def fit(img, box_w, box_h):
    """Resize keeping aspect ratio so it fits in box_w x box_h."""
    s = min(box_w / img.width, box_h / img.height)
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)


def zoom(img, z0, z1, win, u):
    """Crop interpolated between fractional boxes z0 -> z1 while u (scene fraction) crosses the window win, eased."""
    u = (u - win[0]) / max(win[1] - win[0], 1e-9)
    u = 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))
    x0, y0, x1, y1 = [a + (b - a) * u for a, b in zip(z0, z1)]
    return img.crop((round(x0 * img.width), round(y0 * img.height), round(x1 * img.width), round(y1 * img.height)))


def frame_base(header):
    im = Image.new("RGB", (W, H), CONTENT_BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, HEADER_H), fill=BG_DARK)
    d.rectangle((0, H - CAPTION_H, W, H), fill=BG_DARK)
    d.text((40, HEADER_H // 2), header, font=font(FONT_HEAD, True), fill=FG_TEXT, anchor="lm")
    d.text((W - 40, HEADER_H // 2), TITLE, font=font(FONT_SMALL), fill=FG_ACCENT, anchor="rm")
    return im, d


def compose(header, lines, content):
    im, d = frame_base(header)
    box_h = H - HEADER_H - CAPTION_H
    c = fit(content, W - 40, box_h - 10)
    im.paste(c, ((W - c.width) // 2, HEADER_H + (box_h - c.height) // 2))
    f = font(FONT_SUB)
    n = len(lines)
    y0 = H - CAPTION_H + CAPTION_H / 2 - (n - 1) * (FONT_SUB + 14) / 2
    for i, ln in enumerate(lines):
        d.text((W // 2, y0 + i * (FONT_SUB + 14)), ln, font=f, fill=FG_TEXT, anchor="mm")
    return im


def gif_frames(path, crop=None):
    g = Image.open(path)
    out = []
    for k in range(g.n_frames):
        g.seek(k)
        fr = g.convert("RGB")
        out.append(fr.crop(crop) if crop else fr)
    return out


def v8_gif_path() -> Path:
    cases = pd.read_csv(V8 / "cases.csv")
    col = P.STEP5_V8_VIDEO_CASE_COLUMN.value
    if cases[col].dtype != bool:
        raise TypeError(f"{V8 / 'cases.csv'}: column {col} is not boolean")
    hit = cases.loc[cases[col], "file"]
    if hit.empty:
        raise ValueError(f"{V8 / 'cases.csv'}: no drawn case with {col} True")
    return V8 / hit.iloc[0]


def text_card():
    im = Image.new("RGB", (W, H), BG_DARK)
    d = ImageDraw.Draw(im)
    d.text((W // 2, 170), TITLE, font=font(FONT_CARD_TITLE, True), fill=FG_ACCENT, anchor="mm")
    d.text((W // 2, 255), "Grading the choice, not the pass.", font=font(FONT_CARD), fill=FG_TEXT, anchor="mm")
    y = 400
    for ln, col in CARD_LINES:
        d.text((260, y), ln, font=font(FONT_CARD), fill=col, anchor="lm")
        y += 70
    d.text((W // 2, H - 80), "Analytics Cup 2.0 · SkillCorner open data, A-League 2024/25 · own tracking animations",
           font=font(FONT_SMALL), fill=(170, 170, 170), anchor="mm")
    return im


def build_renderers():
    fig1_gif = gif_frames(FIG / "fig1_case.gif")
    fig1_png = Image.open(FIG / "fig1_case.png").convert("RGB")
    v8 = gif_frames(v8_gif_path(), V8_CROP)
    fig2 = Image.open(FIG / "fig2_profiles.png").convert("RGB")
    card = text_card()

    def s1(t, dur, hdr, lines):
        t_gif = S1_DECISION * S1_GIF_FRAME_S
        if t < t_gif:
            c = fig1_gif[min(int(t / S1_GIF_FRAME_S), S1_DECISION - 1)]
        else:   # same GIF, consecutive frames: players barely move, only the option lines fade in
            a = min(1.0, (t - t_gif) / S1_FADE_S)
            c = Image.blend(fig1_gif[S1_DECISION - 1], fig1_gif[S1_DECISION], a)
        return compose(hdr, lines, c)

    def s2(t, dur, hdr, lines):
        return compose(hdr, lines, zoom(fig1_png, *S2_ZOOM, t / dur))

    def s3(t, dur, hdr, lines):
        return compose(hdr, lines, zoom(fig1_png, *S3_ZOOM, t / dur))

    def s4(t, dur, hdr, lines):
        return compose(hdr, lines, v8[min(int(t / dur * len(v8)), len(v8) - 1)])

    def s5(t, dur, hdr, lines):
        return compose(hdr, lines, zoom(fig2, *S5_ZOOM, t / dur))

    def s6(t, dur, hdr, lines):
        return card

    return [s1, s2, s3, s4, s5, s6]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(FIG / "video_1min.mp4"))
    ap.add_argument("--frames-dir", default=str(FIG / "video_frames"))
    a = ap.parse_args()
    assert sum(s[0] for s in SCENES) == TOTAL_S, "scene durations must sum to TOTAL_S"
    rend = build_renderers()
    starts = np.cumsum([0] + [s[0] for s in SCENES])
    n_total = TOTAL_S * FPS
    keep = {int(round((starts[i] + FRAME_AT * SCENES[i][0]) * FPS)): i for i in range(len(SCENES))}
    fdir = Path(a.frames_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(a.out, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None,
                           macro_block_size=8, ffmpeg_params=["-crf", str(CRF), "-preset", "slow", "-tune", "animation", "-an"])
    for i in range(n_total):
        t = i / FPS
        k = int(np.searchsorted(starts, t, side="right") - 1)
        dur, hdr, lines = SCENES[k]
        tl = t - starts[k]
        im = rend[k](tl, dur, hdr, lines)
        edge = min(tl, dur - tl - 1 / FPS)        # distance to the nearest scene boundary
        if FADE_S > 0 and edge < FADE_S and not (k == 0 and tl < dur / 2) and not (k == len(SCENES) - 1 and tl > dur / 2):
            im = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), im, max(0.0, edge / FADE_S))
        w.append_data(np.asarray(im))
    w.close()
    # verification frames are decoded back from the encoded MP4 (what a viewer sees), not from the renderer
    keep[int(starts[4] * FPS) - 3] = "transition_4to5"   # one frame inside a fade to check the transition
    r = imageio.get_reader(a.out)
    for i, fr in enumerate(r):
        if i in keep:
            name = keep[i] if isinstance(keep[i], str) else f"scene{keep[i] + 1}"
            Image.fromarray(fr).save(fdir / f"{name}.png")
    r.close()
    nf, secs = imageio_ffmpeg.count_frames_and_secs(a.out)
    mb = Path(a.out).stat().st_size / 1e6
    print(f"{a.out}: {nf} frames, {secs:.3f} s, {mb:.1f} MB")
    assert nf == n_total, f"expected {n_total} frames, got {nf}"


if __name__ == "__main__":
    main()
