"""Profile dimensions of a pass option and team priorities over them.

A dimension maps the option table of evaluate_pass / evaluate_possession (one row per teammate, every base column of
analytics_cup.evaluate.BASE_COLUMNS) to one value per row. Every dimension with a `compute` function becomes a column
`dim_<name>` of that table, so a new dimension needs no change to the API: register it and it appears.

Only EV is validated (README, Validation). progression, pinning, press_break and disorganisation are registered as
placeholders: they have no function, never produce a column and cannot carry priority weight until someone implements
and validates them.
"""
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import params as P

OptionFunction = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class Dimension:
    name: str
    description: str
    compute: OptionFunction | None = None
    validated: bool = False

    @property
    def has_values(self) -> bool:
        return self.compute is not None


DIMENSIONS: dict[str, Dimension] = {}


def register_dimension(name: str, description: str, compute: OptionFunction | None = None, validated: bool = False,
                       replace: bool = False) -> Dimension:
    """Add a dimension to the registry (replace=True overwrites an existing one, e.g. a placeholder now implemented)."""
    if not name.isidentifier():
        raise ValueError(f"dimension name {name!r} must be a Python identifier (it becomes column dim_{name})")
    if name in DIMENSIONS and not replace:
        raise ValueError(f"dimension {name!r} is already registered; pass replace=True to overwrite it")
    if validated and compute is None:
        raise ValueError(f"dimension {name!r} cannot be validated without a compute function")
    d = Dimension(name, description, compute, validated)
    DIMENSIONS[name] = d
    return d


def dimension_table() -> pd.DataFrame:
    """The registry as a table: name, has_values, validated, description."""
    return pd.DataFrame([{"name": d.name, "has_values": d.has_values, "validated": d.validated,
                          "description": d.description} for d in DIMENSIONS.values()])


def add_dimension_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Append dim_<name> for every registered dimension that has a compute function."""
    out = table.copy()
    for d in DIMENSIONS.values():
        if d.compute is None:
            continue
        v = d.compute(table)
        if not isinstance(v, pd.Series) or not v.index.equals(table.index):
            raise ValueError(f"dimension {d.name!r} must return a pandas Series on the option table's index")
        out[f"dim_{d.name}"] = v.astype(float)
    return out


def resolve_priorities(priorities: str | Mapping[str, float]) -> dict[str, float]:
    """Weights per dimension from a preset name (params.API_PRIORITY_PRESETS) or a mapping; zero weights are dropped."""
    presets = P.API_PRIORITY_PRESETS.value
    if isinstance(priorities, str):
        if priorities not in presets:
            raise ValueError(f"unknown priority preset {priorities!r}; presets: {sorted(presets)}")
        priorities = presets[priorities]
    w = {str(k): float(v) for k, v in priorities.items() if float(v) != 0.0}
    if not w:
        raise ValueError("priorities need at least one dimension with a non-zero weight")
    for k, v in w.items():
        if not np.isfinite(v):
            raise ValueError(f"weight of {k!r} is not finite: {v}")
        if k not in DIMENSIONS:
            raise ValueError(f"unknown dimension {k!r}; registered: {sorted(DIMENSIONS)}")
        if not DIMENSIONS[k].has_values:
            raise ValueError(f"dimension {k!r} is a placeholder without values; it cannot carry priority weight")
    return w


def add_priority_columns(table: pd.DataFrame, weights: Mapping[str, float]) -> pd.DataFrame:
    """priority_score = sum_d w_d dim_d (dimensions must share a scale; EV is in EPV units) and is_best_priority = the
    option of the pass's option set with the highest score (ties: the first in table order)."""
    out = table.copy()
    score = sum(w * out[f"dim_{k}"] for k, w in weights.items())
    out["priority_score"] = np.where(out["is_option"], score, np.nan)
    out["is_best_priority"] = is_group_max(out, "priority_score")
    return out


def is_group_max(table: pd.DataFrame, col: str) -> pd.Series:
    """True on the first row holding the per-pass maximum of col among finite values; False elsewhere."""
    best = pd.Series(False, index=table.index)
    finite = table[np.isfinite(table[col])]
    if len(finite):
        best[finite.groupby(["match_id", "event_id"], sort=False)[col].idxmax().to_numpy()] = True
    return best


def _ev(table: pd.DataFrame) -> pd.Series:
    return table["ev"]


register_dimension("ev", "expected value of the option: P(success) V(success) + (1 - P) V(loss), with the probability "
                         "of executing it at all (README Method 3)", _ev, validated=True)
for _name, _what in (("progression", "how far the option moves the ball towards the opponent goal"),
                     ("pinning", "defenders the option fixes in place"),
                     ("press_break", "pressing players the option takes out of the play"),
                     ("disorganisation", "how much the option disorganises the defensive block")):
    register_dimension(_name, f"placeholder, not defined or validated yet: {_what}")
