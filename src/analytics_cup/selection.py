"""Grid selection on inner cross-validation scores (params SELECTION_RULE, SELECTION_SIMPLER)."""
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import params as P


@dataclass(frozen=True)
class CvScore:
    mean: float
    se: float
    losses: tuple[float, ...]
    weights: tuple[float, ...]


def _wmean_se(x: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    m = float(w @ x)
    return m, float(np.sqrt((w @ (x - m) ** 2) / (len(x) - 1)))


def cv_score(losses: Sequence[float], weights: Sequence[float] | None = None) -> CvScore:
    """Weighted mean of the per-fold losses, its standard error across the folds (sqrt(weighted variance / (K - 1)),
    sd / sqrt(K) for equal weights; reported only) and the per-fold losses, which select() pairs across candidates."""
    loss = np.asarray(losses, float)
    if len(loss) < 2:
        raise ValueError("a standard error across folds needs at least two folds")
    w = np.ones_like(loss) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    m, se = _wmean_se(loss, w)
    return CvScore(m, se, tuple(map(float, loss)), tuple(map(float, w)))


def paired_gap(c: CvScore, best: CvScore) -> tuple[float, float]:
    """Mean of the per-fold loss differences c - best and the standard error of that difference across the folds."""
    if len(c.losses) != len(best.losses):
        raise ValueError("candidates scored on different folds cannot be paired")
    return _wmean_se(np.asarray(c.losses) - np.asarray(best.losses), np.asarray(best.weights))


def select(scores: Mapping[Hashable, CvScore], simpler: Callable[[Any], tuple],
           rule: str | None = None) -> Hashable:
    """'argmin': the lowest mean loss. 'one_se': the simplest candidate (lowest simpler(c), then lowest mean) whose mean
    loss exceeds the best's by at most one standard error of their paired per-fold difference; the same folds score
    every candidate, so the shared fold difficulty cancels. With fewer than three folds the paired SE has under two
    degrees of freedom and the rule is the argmin (SELECTION_RULE)."""
    rule = P.SELECTION_RULE.value if rule is None else rule
    if rule not in P.SELECTION_RULES.value:
        raise ValueError(f"unknown selection rule {rule!r}")
    best = min(scores, key=lambda c: scores[c].mean)
    if rule == "argmin" or len(scores[best].losses) < 3:
        return best

    def in_band(c: Hashable) -> bool:
        gap, se = paired_gap(scores[c], scores[best])
        return gap <= se
    return min((c for c in scores if in_band(c)), key=lambda c: (simpler(c), scores[c].mean))


def _rank(value: Any, direction: str | tuple) -> float:
    if direction == "smaller":
        return float(value)
    if direction == "larger":
        return -float(value)
    return float(direction.index(value))


def simplicity(grid: str) -> Callable[[Any], tuple[float, ...]]:
    """Sort key of a candidate of `grid` (SELECTION_SIMPLER): lower = simpler."""
    spec = P.SELECTION_SIMPLER.value[grid]

    def key(c: Any) -> tuple[float, ...]:
        return tuple(_rank(c if k is None else c[k], d) for k, d in spec)
    return key

