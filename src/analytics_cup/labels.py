"""Collision-avoiding placement of text labels on a matplotlib axes (display only; no data is changed). Used by the
README FIGURE_1 (pipeline/readme_figures.py) and by analytics_cup.animate."""
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

Box = tuple[float, float, float, float]


def overlap(a: Box, b: Box) -> float:
    """Overlap area of two pixel boxes (x0, y0, x1, y1)."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def place_labels(fig: "Figure", ax: "Axes", items: Sequence[dict], obstacles: Sequence[tuple[Box, float]],
                 bounds: Box) -> dict[object, tuple[float, float, bool, float, float]]:
    """Positions of labels that avoid each other and the obstacles.

    items: dicts with key, anchor (data xy), text, kw (ax.text kwargs), pref (preferred direction, rad), in priority
    order. obstacles: list of (pixel box, weight). bounds: pixel box every label must stay inside (the pitch, so labels
    never reach the colour bar or the legend below). Greedy: each label tries centres on 32 rays around its anchor at
    increasing distance and takes the cheapest (overlap with obstacles, with placed labels at 1e4 per pixel, guide line
    crossings, distance, deviation from the preferred direction); earlier (important) labels are thus not covered by
    later ones. Returns {key: (x, y, leader, ex, ey)} in data coordinates (centre, whether a guide line is needed, where
    it meets the box); computed once per figure, so every animation frame reuses the same positions.
    """
    r = fig.canvas.get_renderer()
    to_px, to_data = ax.transData.transform, ax.transData.inverted().transform
    placed: list[Box] = []
    out = {}
    for it in items:
        t = ax.text(0, 0, it["text"], **it["kw"])
        e = t.get_window_extent(r)
        t.remove()
        pad = 0.15 * it["kw"]["fontsize"] * fig.dpi / 72 + 5
        hw, hh = e.width / 2 + pad, e.height / 2 + pad
        x0, y0 = to_px(it["anchor"])
        best = None
        for th in it["pref"] + np.linspace(0, 2 * np.pi, 32, endpoint=False):
            c_, s_ = np.cos(th), np.sin(th)
            dmin = min(hw / max(abs(c_), 1e-9), hh / max(abs(s_), 1e-9)) + 4
            dev = abs((th - it["pref"] + np.pi) % (2 * np.pi) - np.pi)
            for k in range(12):
                d = dmin + k * 0.5 * hh
                cx, cy = x0 + d * c_, y0 + d * s_
                b = (cx - hw, cy - hh, cx + hw, cy + hh)
                if b[0] < bounds[0] or b[1] < bounds[1] or b[2] > bounds[2] or b[3] > bounds[3]:
                    continue
                cost = sum(w * overlap(b, ob) for ob, w in obstacles) + 1e4 * sum(overlap(b, q) for q in placed)
                ex, ey = x0 + (d - dmin + 4) * c_, y0 + (d - dmin + 4) * s_
                for u in np.arange(6.0, d - dmin, 6.0):
                    lb = (x0 + u * c_ - 1, y0 + u * s_ - 1, x0 + u * c_ + 1, y0 + u * s_ + 1)
                    cost += 300 * sum(overlap(lb, q) for q in placed) + sum(w * overlap(lb, ob) for ob, w in obstacles)
                cost += (d - dmin) * 1.5 + dev * 6
                if best is None or cost < best[0]:
                    best = (cost, cx, cy, d - dmin, ex, ey)
        if best is None:
            best = (0.0, x0, y0, 0.0, x0, y0)
        _, cx, cy, extra, ex, ey = best
        placed.append((cx - hw, cy - hh, cx + hw, cy + hh))
        out[it["key"]] = (*to_data((cx, cy)), extra > 0.25 * hh, *to_data((ex, ey)))
    return out
