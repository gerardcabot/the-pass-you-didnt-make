"""Profile dimensions of a pass option and team priorities over them.

A dimension maps the option table of evaluate_pass / evaluate_possession (one row per teammate, every base column of
analytics_cup.evaluate.BASE_COLUMNS) to one value per row. Every dimension with a `compute` function becomes a column
`dim_<name>` of that table, so a new dimension needs no change to the API: register it and it appears.

Two kinds. VALUE: a term of the value of the option, validated against outcomes; ev is the only one (README,
Validation) and the registry refuses a second. PREFERENCE: describes the option and measurably explains which
teammate passers choose (out-of-match choice likelihood beyond log pi and EV), with no claim that it adds value;
receiver_pressure (D1a) and progression (D2) are implemented, their evidence in their descriptions. Pinning per option,
press break and disorganisation were pre-registered and tested (28-11-2026) and are not registered: pinning per option
was not identifiable apart from territory, press break added nothing beyond receiver pressure, and disorganisation was
not detected. A dimension registered without a function is a placeholder: no column and no priority weight.

Priorities (params.API_PRIORITY_SCALE): weights w_d per dimension; the best option of a pass is the argmax over its
option set of sum_d w_d z_d, z_d = dim_d / s_d, s_d = pooled within-option-set SD of dim_d over every option set of the
run. priority_score = s_ev sum_d w_d z_d, so it is in EPV and equals ev under the default priorities {"ev": 1}.
A weight may also fall on the reserved term log_pi (params.API_LOG_PI_TERM): log pi', the typical-player choice
probability D uses, unscaled. Such priorities are a choice model, utility = w log pi' + sum_d w_d z_d (priority_score in
nats), whose best option is the mode of the normal passer's choice tilted by exp(sum_d w_d z_d). The preset "typical"
= {log_pi: 1}: the pass the normal passer would most likely make. The coach presets "progress" and "free_receiver"
(params.API_DERIVED_PRESETS) add a declared weight on one dimension to it.
"""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import pandas as pd

from . import params as P

OptionFunction = Callable[[pd.DataFrame], pd.Series]
Kind = Literal["VALUE", "PREFERENCE"]
PASS_KEYS = ["match_id", "event_id"]


@dataclass(frozen=True)
class Dimension:
    name: str
    description: str
    compute: OptionFunction | None = None
    validated: bool = False
    kind: Kind = "PREFERENCE"

    @property
    def has_values(self) -> bool:
        return self.compute is not None


DIMENSIONS: dict[str, Dimension] = {}


def register_dimension(name: str, description: str, compute: OptionFunction | None = None, validated: bool = False,
                       replace: bool = False, kind: Kind = "PREFERENCE") -> Dimension:
    """Add a dimension to the registry (replace=True overwrites an existing one, e.g. a placeholder now implemented).
    validated = validated as a value term against outcomes; a VALUE dimension must be validated and only one may
    exist (ev)."""
    if not name.isidentifier():
        raise ValueError(f"dimension name {name!r} must be a Python identifier (it becomes column dim_{name})")
    if name in DIMENSIONS and not replace:
        raise ValueError(f"dimension {name!r} is already registered; pass replace=True to overwrite it")
    if kind not in get_args(Kind):
        raise ValueError(f"dimension {name!r}: kind {kind!r} is not one of {get_args(Kind)}")
    if validated and compute is None:
        raise ValueError(f"dimension {name!r} cannot be validated without a compute function")
    if kind == "VALUE" and not validated:
        raise ValueError(f"dimension {name!r}: a VALUE dimension must be validated against outcomes")
    other_value = [d.name for d in DIMENSIONS.values() if d.kind == "VALUE" and d.name != name]
    if kind == "VALUE" and other_value:
        raise ValueError(f"dimension {name!r}: {other_value[0]!r} is already the VALUE dimension; register it as "
                         f"PREFERENCE")
    d = Dimension(name, description, compute, validated, kind)
    DIMENSIONS[name] = d
    return d


def value_dimension() -> str:
    """Name of the VALUE dimension (ev), the unit of priority_score."""
    return next(d.name for d in DIMENSIONS.values() if d.kind == "VALUE")


def registry_key() -> tuple[tuple[str, OptionFunction], ...]:
    """(name, compute) of every dimension with values: changes when one is registered or replaced."""
    return tuple((d.name, d.compute) for d in DIMENSIONS.values() if d.compute is not None)


def dimension_table() -> pd.DataFrame:
    """The registry as a table: name, kind, has_values, validated, description."""
    return pd.DataFrame([{"name": d.name, "kind": d.kind, "has_values": d.has_values, "validated": d.validated,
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


def log_pi_term() -> str:
    """Name of the reserved priority term log pi' (params.API_LOG_PI_TERM)."""
    return P.API_LOG_PI_TERM.value


def derived_preset(name: str) -> dict[str, float]:
    """Weights of a preset derived from another (params.API_DERIVED_PRESETS): the base preset's weights plus the declared
    ones."""
    base, offsets = P.API_DERIVED_PRESETS.value[name]
    weights = dict(resolve_priorities(base))
    for k, v in offsets.items():
        weights[k] = weights.get(k, 0.0) + float(v)
    return weights


def resolve_priorities(priorities: str | Mapping[str, float]) -> dict[str, float]:
    """Weights per dimension (and on the term log_pi) from a preset name (params.API_PRIORITY_PRESETS,
    params.API_DERIVED_PRESETS) or a mapping; zero weights are dropped."""
    presets = P.API_PRIORITY_PRESETS.value
    derived = P.API_DERIVED_PRESETS.value
    if isinstance(priorities, str):
        if priorities in derived:
            priorities = derived_preset(priorities)
        elif priorities in presets:
            priorities = presets[priorities]
        else:
            raise ValueError(f"unknown priority preset {priorities!r}; presets: {sorted(set(presets) | set(derived))}")
    w = {str(k): float(v) for k, v in priorities.items() if float(v) != 0.0}
    if not w:
        raise ValueError("priorities need at least one dimension with a non-zero weight")
    for k, v in w.items():
        if not np.isfinite(v):
            raise ValueError(f"weight of {k!r} is not finite: {v}")
        if k == log_pi_term():
            continue
        if k not in DIMENSIONS:
            raise ValueError(f"unknown dimension {k!r}; registered: {sorted(DIMENSIONS)} and the term "
                             f"{log_pi_term()!r}")
        if not DIMENSIONS[k].has_values:
            raise ValueError(f"dimension {k!r} is a placeholder without values; it cannot carry priority weight")
    return w


def weighted_dimensions(weights: Mapping[str, float]) -> list[str]:
    """The registered dimensions that carry weight (every key but the term log_pi)."""
    return [k for k in weights if k != log_pi_term()]


def needs_scales(weights: Mapping[str, float]) -> bool:
    """True when the within-set SDs enter the score: a weight on a dimension other than the VALUE one, or on any
    dimension next to log_pi (then ev is scaled too)."""
    dims = weighted_dimensions(weights)
    return any(k != value_dimension() for k in dims) or (log_pi_term() in weights and bool(dims))


def pooled_within_set_sd(table: pd.DataFrame, col: str) -> float:
    """sqrt(sum over option sets of sum_j (x_j - mean of the set)^2 / sum over option sets of (n_set - 1)), over the
    rows with is_option and a finite col (the scale of the choice-dims pretest, GATE.md section 2)."""
    r = table[table["is_option"] & np.isfinite(table[col])]
    g = r.groupby(PASS_KEYS, sort=False)[col]
    dev = r[col] - g.transform("mean")
    df = float((g.size() - 1).sum())
    if df <= 0:
        raise ValueError(f"{col}: no option set with two or more options, so no within-set SD")
    return float(np.sqrt(float((dev ** 2).sum()) / df))


def dimension_scales(table: pd.DataFrame, names: list[str]) -> dict[str, float]:
    """Pooled within-option-set SD of dim_<name> for each name (table = every option of the run with dim columns)."""
    s = {k: pooled_within_set_sd(table, f"dim_{k}") for k in names}
    bad = {k: v for k, v in s.items() if not (np.isfinite(v) and v > 0)}
    if bad:
        raise ValueError(f"dimensions without within-set variation cannot carry priority weight: {bad}")
    return s


def priority_coefficients(weights: Mapping[str, float], scales: Mapping[str, float]) -> dict[str, float]:
    """Coefficient of dim_d in priority_score: w_d s_ev / s_d (exactly w_ev for the VALUE dimension ev) without the
    term log_pi; w_d / s_d next to it (the score is then a utility in nats, log_pi itself enters with its weight)."""
    v = value_dimension()
    if log_pi_term() in weights:
        return {k: weights[k] / scales[k] for k in weighted_dimensions(weights)}
    return {k: w if k == v else w * scales[v] / scales[k] for k, w in weights.items()}


def log_pi(table: pd.DataFrame) -> pd.Series:
    """log pi' per option (the pi column); -inf where pi' is 0, NaN where it is missing."""
    with np.errstate(divide="ignore"):
        return np.log(table["pi"].astype(float))


def add_priority_columns(table: pd.DataFrame, weights: Mapping[str, float],
                         scales: Mapping[str, float] | None = None) -> pd.DataFrame:
    """priority_score = s_ev sum_d w_d dim_d / s_d (EPV), or with the term log_pi w log pi' + sum_d w_d dim_d / s_d
    (nats); scales = s_d from dimension_scales, needed when needs_scales(weights). is_best_priority = the option of the
    pass's option set with the highest finite score (ties: the first in table order) and ev_cost = ev of the best option
    by ev minus ev of the best option under the priorities (pass level, >= 0; 0 under the default priorities; NaN when
    no option has a finite score, e.g. a pass without pi')."""
    if needs_scales(weights) and scales is None:
        raise ValueError("these priorities need the within-set scales of the run")
    out = table.copy()
    coef = priority_coefficients(weights, scales or {})
    score = sum((c * out[f"dim_{k}"] for k, c in coef.items()), pd.Series(0.0, index=out.index))
    if log_pi_term() in weights:
        score = score + weights[log_pi_term()] * log_pi(out)
    out["priority_score"] = np.where(out["is_option"], score, np.nan)
    out["is_best_priority"] = is_group_max(out, "priority_score")
    keys = [out[k] for k in PASS_KEYS]
    best_ev = out["ev"].where(out["is_best_ev"]).groupby(keys, sort=False).transform("max")
    best_pr = out["ev"].where(out["is_best_priority"]).groupby(keys, sort=False).transform("max")
    out["ev_cost"] = best_ev - best_pr
    return out


def is_group_max(table: pd.DataFrame, col: str) -> pd.Series:
    """True on the first row holding the per-pass maximum of col among finite values; False elsewhere."""
    best = pd.Series(False, index=table.index)
    finite = table[np.isfinite(table[col])]
    if len(finite):
        best[finite.groupby(PASS_KEYS, sort=False)[col].idxmax().to_numpy()] = True
    return best


def receiver_pressure(nn_def_d: pd.Series) -> pd.Series:
    """D1a = -log(max(nn_def_d, PI_CTX_FLOOR_M)), as step5_gate.pi_ctx_d1a."""
    return -np.log(np.maximum(nn_def_d.astype(float), P.PI_CTX_FLOOR_M.value))


def _ev(table: pd.DataFrame) -> pd.Series:
    return table["ev"]


def _receiver_pressure(table: pd.DataFrame) -> pd.Series:
    return receiver_pressure(table["def_dist_at_reception_cv"])


def _progression(table: pd.DataFrame) -> pd.Series:
    return (np.hypot(table["goal_x"] - table["ball_x"], table["ball_y"])
            - np.hypot(table["goal_x"] - table["dest_x"], table["dest_y"]))


register_dimension("ev", "expected value of the option: P(success) V(success) + (1 - P) V(loss), with the probability "
                         "of executing it at all (README Method 3)", _ev, validated=True, kind="VALUE")
register_dimension("receiver_pressure",
                   "D1a, receiver pressure at reception: -log(max(def_dist_at_reception_cv, PI_CTX_FLOOR_M)), the "
                   "nearest-defender distance of the constant-velocity success state (PI_CTX_STATES, ii2), the "
                   "column pi' conditions on (step5_gate --stage pictx); higher = more pressed. Passers avoid "
                   "pressed receivers (choice-dims pretest dLL +0.028 [0.020, 0.035]; pi' gate). Known limit of V, "
                   "accepted and not corrected: V over-values pressed receivers with no free option (continuation "
                   "pretest 2 rerun_clean, H2a e2 -0.0053 [-0.0079, -0.0029] dev), so a weight on it partly "
                   "re-weights V's error",
                   _receiver_pressure)
register_dimension("progression",
                   "D2, progression: distance of the ball to the opponent goal centre (goal_x, 0) at the decision "
                   "frame minus that of the reception point (dest_x, dest_y), m; higher = more ground gained "
                   "(choice-dims pretest dLL +0.0048 [0.0011, 0.0085] dev, holdout +0.0019 [-0.0014, 0.0052], "
                   "CONSISTENT)",
                   _progression)
