"""A coach's own model of the best pass: learned from the coach's picks or declared, instead of the fixed presets.

A CoachModel holds a weight w_k per feature k (every registered dimension with values and the features of
params.API_COACH_MODEL_FEATURES) per pooled within-option-set SD s_k of that feature (params.API_COACH_MODEL_SCALE,
stored in the model). Its utility of an option is u = sum_k w_k x_k / s_k and its pick in a pass is the argmax of u over
its choice set: every option by default (params.API_COACH_MODEL_GUARD), or with guard=True the coach presets' feasible
set (dimensions.coach_feasible: EV at least the normal player's). coach_choice returns the option table with the
priority columns of the presets (priority_score = u, is_best_priority, ev_cost, follows_priority,
ev_cost_of_choice_vs_priority) and ev_cost_vs_normal (EV given up against the normal player's option), so
priority_compliance and plot_pass take it, and evaluate_pass / evaluate_possession / option_table / animate_pass /
evaluate_new_match accept a CoachModel as `priorities`.

fit_coach_model learns the weights from labels (for some passes, the option the coach would choose, any option): a
conditional logit over every option (params.API_COACH_FIT_PENALTY), so u is the coach's utility in nats, with logit
noise of scale 1 standing for the coach's own inconsistency; standard errors are cluster-robust by match
(params.API_COACH_SE). After the fit, check_labels simulates the fitted model and warns when its recommendations are
not yet stable across label sets (params.API_COACH_STABILITY). declare_coach_model builds a model from stated weights. simulate_coach_labels, label_power
and labels_needed simulate a coach with known weights on an option table to show how many labels a model needs.
Labels collected blind: analytics_cup.labelling.
"""
import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from . import params as P
from .dimensions import (DIMENSIONS, PASS_KEYS, add_priority_outcomes, coach_feasible, coach_objective, log_pi,
                         normal_player_choice, pooled_within_set_sd)

LABEL_COLUMNS = PASS_KEYS + ["receiver_id"]
Penalty = Literal["firth", "none"]
PENALTIES: tuple[str, ...] = ("firth", "none")


def coach_features() -> list[str]:
    """Features a coach model may weigh: every registered dimension with values, then
    params.API_COACH_MODEL_FEATURES."""
    dims = [d.name for d in DIMENSIONS.values() if d.has_values]
    return dims + [k for k in P.API_COACH_MODEL_FEATURES.value if k not in DIMENSIONS]


def check_features(features: Sequence[str]) -> list[str]:
    names = [str(f) for f in features]
    if not names:
        raise ValueError("a coach model needs at least one feature")
    if len(set(names)) != len(names):
        raise ValueError(f"features are repeated: {names}")
    unknown = [f for f in names if f not in coach_features()]
    if unknown:
        raise ValueError(f"unknown coach-model features {unknown}; features: {coach_features()}")
    return names


def feature_values(table: pd.DataFrame, name: str) -> pd.Series:
    """Value of feature `name` per option row (dim_<name> when the table has it, else the dimension's compute)."""
    if name in DIMENSIONS and DIMENSIONS[name].compute is not None:
        col = f"dim_{name}"
        values = table[col] if col in table.columns else DIMENSIONS[name].compute(table)
    elif name == "p_success":
        values = table["p_success"]
    elif name == "space":
        values = table["def_dist_at_reception_cv"]
    elif name in P.API_COACH_OBJECTIVES.value:
        values = coach_objective(table, name)
    elif name == "log_pi":
        values = log_pi(table)
    else:
        raise ValueError(f"unknown coach-model feature {name!r}; features: {coach_features()}")
    return values.astype(float)


def feature_scales(table: pd.DataFrame, features: Sequence[str]) -> dict[str, float]:
    """Pooled within-option-set SD of each feature over every option (is_option) of the table."""
    scales = {}
    for f in check_features(features):
        s = pooled_within_set_sd(table.assign(_feature=feature_values(table, f)), "_feature")
        if not (np.isfinite(s) and s > 0):
            raise ValueError(f"feature {f!r} does not vary within option sets, so it cannot carry a weight")
        scales[f] = s
    return scales


def choice_set(table: pd.DataFrame, guard: bool) -> pd.Series:
    """The options a coach model picks from: the coach's feasible set (guard) or every option."""
    options = table["is_option"].astype(bool)
    return options & coach_feasible(table) if guard else options


@dataclass(frozen=True)
class CoachModel:
    """weights and scales per feature (weights per SD of the feature), guard = pick within the coach's feasible set;
    a fitted model also has se (cluster-robust), n_labels, n_matches, penalty and label_counts (labels per match id,
    the structure check_labels simulates)."""
    weights: Mapping[str, float]
    scales: Mapping[str, float]
    guard: bool = P.API_COACH_MODEL_GUARD.value
    name: str = "coach"
    se: Mapping[str, float] | None = None
    n_labels: int = 0
    n_matches: int = 0
    penalty: str | None = None
    label_counts: Mapping[int, int] | None = None

    def __post_init__(self) -> None:
        weights = {str(k): float(v) for k, v in self.weights.items()}
        scales = {str(k): float(v) for k, v in self.scales.items()}
        check_features(list(weights))
        if set(scales) != set(weights):
            raise ValueError(f"scales {sorted(scales)} must cover exactly the weighted features {sorted(weights)}")
        if not all(np.isfinite(v) for v in weights.values()):
            raise ValueError(f"weights must be finite: {weights}")
        if not any(v != 0.0 for v in weights.values()):
            raise ValueError("a coach model needs at least one non-zero weight")
        if not all(np.isfinite(v) and v > 0 for v in scales.values()):
            raise ValueError(f"scales must be finite and positive: {scales}")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "scales", {k: scales[k] for k in weights})
        object.__setattr__(self, "guard", bool(self.guard))
        if self.se is not None:
            se = {str(k): float(v) for k, v in self.se.items()}
            if set(se) != set(weights):
                raise ValueError(f"se {sorted(se)} must cover exactly the weighted features {sorted(weights)}")
            object.__setattr__(self, "se", {k: se[k] for k in weights})
        if self.penalty is not None and self.penalty not in PENALTIES:
            raise ValueError(f"penalty {self.penalty!r} is not one of {PENALTIES}")
        if self.label_counts is not None:
            counts = {int(k): int(v) for k, v in self.label_counts.items()}
            if not counts or min(counts.values()) < 1:
                raise ValueError(f"label_counts must be positive labels per match: {counts}")
            object.__setattr__(self, "label_counts", dict(sorted(counts.items())))

    @property
    def features(self) -> list[str]:
        return list(self.weights)

    def utility(self, table: pd.DataFrame) -> pd.Series:
        """u = sum_k w_k x_k / s_k per option row (NaN where a feature is missing)."""
        return sum((w / self.scales[k] * feature_values(table, k) for k, w in self.weights.items()),
                   pd.Series(0.0, index=table.index))

    def summary(self) -> pd.DataFrame:
        """One row per feature: weight, scale, se, ci_lo, ci_hi, ci_half_width (t with n_matches - 1 df at
        params.STEP5_CI_LEVEL; missing for a declared model or labels from one match), n_labels, n_matches."""
        level = float(P.STEP5_CI_LEVEL.value)
        w = np.array(list(self.weights.values()))
        se = np.array([np.nan] * len(w) if self.se is None else list(self.se.values()))
        q = student_t.ppf(0.5 + level / 2, self.n_matches - 1) if self.n_matches > 1 else np.nan
        return pd.DataFrame({"feature": self.features, "weight": w, "scale": list(self.scales.values()), "se": se,
                             "ci_lo": w - q * se, "ci_hi": w + q * se, "ci_half_width": q * se, "ci_level": level,
                             "n_labels": self.n_labels, "n_matches": self.n_matches})

    def to_dict(self) -> dict:
        return {"format": int(P.API_COACH_MODEL_FORMAT.value), "name": self.name, "guard": self.guard,
                "weights": dict(self.weights), "scales": dict(self.scales),
                "se": None if self.se is None else dict(self.se), "n_labels": int(self.n_labels),
                "n_matches": int(self.n_matches), "penalty": self.penalty,
                "label_counts": None if self.label_counts is None else {str(k): v
                                                                        for k, v in self.label_counts.items()}}

    def save(self, path: str | Path) -> Path:
        """Write the model as JSON (NaN standard errors as null) and return the path."""
        d = self.to_dict()
        if d["se"] is not None:
            d["se"] = {k: (v if np.isfinite(v) else None) for k, v in d["se"].items()}
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(d, indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, d: Mapping) -> "CoachModel":
        if d.get("format") != P.API_COACH_MODEL_FORMAT.value:
            raise ValueError(f"coach model format {d.get('format')!r} is not {P.API_COACH_MODEL_FORMAT.value}")
        missing = [k for k in ("name", "guard", "weights", "scales") if k not in d]
        if missing:
            raise ValueError(f"coach model is missing {missing}")
        se = d.get("se")
        se = None if se is None else {k: np.nan if v is None else float(v) for k, v in se.items()}
        return cls(weights=d["weights"], scales=d["scales"], guard=d["guard"], name=d["name"], se=se,
                   n_labels=int(d.get("n_labels", 0)), n_matches=int(d.get("n_matches", 0)),
                   penalty=d.get("penalty"), label_counts=d.get("label_counts"))

    @classmethod
    def load(cls, path: str | Path) -> "CoachModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def declare_coach_model(weights: Mapping[str, float], table: pd.DataFrame, *, guard: bool | None = None,
                        name: str = "declared") -> CoachModel:
    """A coach model from stated weights {feature: weight} per within-set SD (zero weights dropped), with the scales of
    `table` (give the run's whole option table, params.API_COACH_MODEL_SCALE); guard defaults to
    params.API_COACH_MODEL_GUARD."""
    w = {str(k): float(v) for k, v in weights.items() if float(v) != 0.0}
    if not w:
        raise ValueError("a declared coach model needs at least one feature with a non-zero weight")
    check_features(list(w))
    guard = P.API_COACH_MODEL_GUARD.value if guard is None else guard
    return CoachModel(weights=w, scales=feature_scales(table, list(w)), guard=guard, name=name)


def coach_choice(table: pd.DataFrame, model: CoachModel) -> pd.DataFrame:
    """The option table with the priority columns under the coach model: priority_score = its utility on the options of
    its choice set (NaN elsewhere), is_best_priority = its pick, ev_cost, follows_priority and
    ev_cost_of_choice_vs_priority as for the presets (dimensions.add_priority_outcomes), and ev_cost_vs_normal (pass
    level) = EV of the normal player's option minus EV of the coach's pick (positive = the coach gives up EV against a
    normal player; missing without a pick or without pi)."""
    out = add_priority_outcomes(table, model.utility(table).where(choice_set(table, model.guard)))
    keys = [out[k] for k in PASS_KEYS]
    pick = out["ev"].where(out["is_best_priority"]).groupby(keys, sort=False).transform("max")
    normal = out["ev"].where(normal_player_choice(out)).groupby(keys, sort=False).transform("max")
    out["ev_cost_vs_normal"] = normal - pick
    return out


@dataclass(frozen=True)
class Design:
    """Option sets as arrays: x (pass, slot, feature) raw values (0 outside the set), mask = slot in the choice set
    with finite features, row = table row of each slot (-1 = empty), keys = the pass keys, match per pass."""
    x: np.ndarray
    mask: np.ndarray
    row: np.ndarray
    keys: pd.DataFrame
    match: np.ndarray


def design(table: pd.DataFrame, features: Sequence[str], guard: bool) -> Design:
    t = table.reset_index(drop=True)
    x = np.column_stack([feature_values(t, f).to_numpy(float) for f in features])
    ok = choice_set(t, guard).to_numpy(bool) & np.isfinite(x).all(1)
    g = t.groupby(PASS_KEYS, sort=False)
    p, pos = g.ngroup().to_numpy(), g.cumcount().to_numpy()
    n, k = int(p.max()) + 1, int(pos.max()) + 1
    z = np.zeros((n, k, len(features)))
    z[p, pos] = np.where(ok[:, None], x, 0.0)
    mask = np.zeros((n, k), dtype=bool)
    mask[p, pos] = ok
    row = np.full((n, k), -1)
    row[p, pos] = np.arange(len(t))
    first = row[:, 0]
    return Design(z, mask, row, t.loc[first, PASS_KEYS].reset_index(drop=True),
                  t["match_id"].to_numpy()[first])


def _choice_parts(z: np.ndarray, mask: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.where(mask, z @ b, -np.inf)
    u -= u.max(1, keepdims=True)
    e = np.exp(u)
    pr = e / e.sum(1, keepdims=True)
    zb = np.einsum("nk,nkq->nq", pr, z)
    return pr, zb, z - zb[:, None, :]


def _objective(z: np.ndarray, mask: np.ndarray, ci: np.ndarray, b: np.ndarray,
               penalty: str) -> tuple[float, np.ndarray, np.ndarray]:
    rr = np.arange(len(ci))
    pr, zb, dz = _choice_parts(z, mask, b)
    info = np.einsum("nk,nka,nkb->ab", pr, dz, dz)
    ll = float(np.log(pr[rr, ci]).sum())
    score = (z[rr, ci] - zb).sum(0)
    if penalty == "firth":
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0:
            return -np.inf, score, info
        h = np.einsum("nka,ab,nkb->nk", dz, np.linalg.inv(info), dz)
        return ll + 0.5 * logdet, score + 0.5 * np.einsum("nk,nkj,nk->j", pr, dz, h), info
    return ll, score, info


def clogit(z: np.ndarray, mask: np.ndarray, ci: np.ndarray, penalty: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """Conditional logit of the slot ci over mask, utility z @ b: Fisher scoring (= Newton, the Hessian of the
    conditional logit is -I) with at most params.API_COACH_MAX_HALVINGS step halvings while the (penalised)
    log-likelihood decreases; Firth's penalty 0.5 log det I or none (params.API_COACH_FIT_PENALTY). Converged when the
    largest step is below params.STEP5_V7_NEWTON_TOL (the battery's clogit) within params.API_COACH_MAXIT
    iterations. Returns b, the Fisher information at b, converged (False also when, without penalty, every labelled pick
    of a set with two or more options gets probability above 1 - tolerance: the labels are separated and the
    maximum-likelihood weights infinite)."""
    if penalty not in PENALTIES:
        raise ValueError(f"penalty {penalty!r} is not one of {PENALTIES}")
    b = np.zeros(z.shape[2])
    if np.linalg.matrix_rank(_objective(z, mask, ci, b, "none")[2]) < z.shape[2]:
        raise ValueError("the features are not identified from these labels (collinear, or constant within the "
                         "labelled choice sets): use more labels on passes with two or more options, or fewer features")
    f, g, info = _objective(z, mask, ci, b, penalty)
    tol = float(P.STEP5_V7_NEWTON_TOL.value)
    for _ in range(int(P.API_COACH_MAXIT.value)):
        try:
            step = np.linalg.solve(info, g)
        except np.linalg.LinAlgError:
            return b, info, False
        if np.max(np.abs(step)) < tol:
            b = b + step
            pr = _choice_parts(z, mask, b)[0][np.arange(len(ci)), ci]
            separated = penalty == "none" and bool((pr[mask.sum(1) >= 2] > 1.0 - tol).all())
            return b, _objective(z, mask, ci, b, penalty)[2], not separated
        t = 1.0
        f_new, g_new, info_new = _objective(z, mask, ci, b + step, penalty)
        for _ in range(int(P.API_COACH_MAX_HALVINGS.value)):
            if f_new >= f:
                break
            t /= 2
            f_new, g_new, info_new = _objective(z, mask, ci, b + t * step, penalty)
        if not np.isfinite(f_new):
            return b, info, False
        b, f, g, info = b + t * step, f_new, g_new, info_new
    return b, info, False


def _cluster_se(z: np.ndarray, mask: np.ndarray, ci: np.ndarray, b: np.ndarray, info: np.ndarray,
                groups: np.ndarray) -> np.ndarray:
    _, zb, _ = _choice_parts(z, mask, b)
    per_pass = z[np.arange(len(ci)), ci] - zb
    labels, which = np.unique(groups, return_inverse=True)
    if len(labels) < 2:
        return np.full(len(b), np.nan)
    per_group = np.zeros((len(labels), len(b)))
    np.add.at(per_group, which, per_pass)
    a = np.linalg.inv(info)
    v = a @ (per_group.T @ per_group) @ a * len(labels) / (len(labels) - 1)
    return np.sqrt(np.diag(v))


def _fit_arrays(z: np.ndarray, mask: np.ndarray, ci: np.ndarray, groups: np.ndarray,
                penalty: str) -> tuple[np.ndarray, np.ndarray]:
    b, info, converged = clogit(z, mask, ci, penalty)
    if not converged:
        raise RuntimeError(f"the coach model did not converge in {P.API_COACH_MAXIT.value} steps (without "
                           f"penalty: are the labels perfectly separated? use penalty='firth')")
    return b, _cluster_se(z, mask, ci, b, info, groups)


def _label_slots(labels: pd.DataFrame, d: Design, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    missing = [c for c in LABEL_COLUMNS if c not in labels.columns]
    if missing:
        raise ValueError(f"labels need the columns {LABEL_COLUMNS}; missing {missing}")
    lab = labels[LABEL_COLUMNS].copy()
    if lab.isna().any().any():
        raise ValueError("labels have missing values")
    lab["match_id"] = lab["match_id"].astype(np.int64)
    lab["event_id"] = lab["event_id"].astype(str)
    lab["receiver_id"] = lab["receiver_id"].astype(np.int64)
    dup = lab[lab.duplicated(PASS_KEYS, keep=False)]
    if len(dup):
        raise ValueError(f"one label per pass; repeated: {dup[PASS_KEYS].drop_duplicates().values.tolist()[:5]}")
    keys = d.keys.assign(match_id=d.keys["match_id"].astype(np.int64), event_id=d.keys["event_id"].astype(str),
                         _pass=np.arange(len(d.keys)))
    m = lab.merge(keys, on=PASS_KEYS, how="left")
    unknown = m[m["_pass"].isna()]
    if len(unknown):
        raise ValueError(f"labelled passes not in the table: {unknown[PASS_KEYS].values.tolist()[:5]}")
    pi = m["_pass"].to_numpy(int)
    receivers = table["receiver_id"].to_numpy()
    grid = np.where(d.row >= 0, receivers[np.maximum(d.row, 0)], -1)[pi].astype(np.int64)
    hit = grid == m["receiver_id"].to_numpy()[:, None]
    if not hit.any(1).all():
        bad = m.loc[~hit.any(1), LABEL_COLUMNS].values.tolist()[:5]
        raise ValueError(f"labelled receivers that are not a teammate row of their pass: {bad}")
    ci = hit.argmax(1)
    out = ~d.mask[pi, ci]
    if out.any():
        bad = m.loc[out, LABEL_COLUMNS].values.tolist()[:5]
        raise ValueError(f"labelled options outside the coach model's choice set (not an option, e.g. offside, or a "
                         f"missing feature): {bad}")
    return pi, ci


def fit_coach_model(labels: pd.DataFrame, table: pd.DataFrame, features: Sequence[str] | None = None, *,
                    guard: bool | None = None, name: str = "learned", penalty: Penalty | None = None,
                    check: bool = True) -> CoachModel:
    """Learn a coach model from labels: one row per labelled pass with match_id, event_id and receiver_id (the option
    the coach would choose, any option of the pass, also one below the normal player's EV). table = option table
    holding those passes (option_table, evaluate_*, evaluate_new_match; the scales are its pooled within-set SDs, so
    give the run's whole table when you can). The fit is over every option; guard (default
    params.API_COACH_MODEL_GUARD) only restricts the model's later recommendations to the coach presets' feasible set.
    features default to params.API_COACH_MODEL_DEFAULT_FEATURES, penalty to params.API_COACH_FIT_PENALTY. check: run
    check_labels on the fitted model and warn (CoachLabelWarning) when its recommendations are not yet stable
    (params.API_COACH_STABILITY), with about how many labels would make them so. Raises ValueError for malformed labels, a
    label that is not an option or features the labels cannot identify, RuntimeError when the fit does not converge."""
    features = check_features(P.API_COACH_MODEL_DEFAULT_FEATURES.value if features is None else features)
    guard = P.API_COACH_MODEL_GUARD.value if guard is None else bool(guard)
    penalty = P.API_COACH_FIT_PENALTY.value if penalty is None else penalty
    if penalty not in PENALTIES:
        raise ValueError(f"penalty {penalty!r} is not one of {PENALTIES}")
    if not len(labels):
        raise ValueError("no labels")
    t = table.reset_index(drop=True)
    d = design(t, features, False)
    pi, ci = _label_slots(labels, d, t)
    scales = feature_scales(t, features)
    s = np.array([scales[f] for f in features])
    b, se = _fit_arrays(d.x[pi] / s, d.mask[pi], ci, d.match[pi], penalty)
    model = CoachModel(weights=dict(zip(features, b)), scales=scales, guard=guard, name=name,
                       se=dict(zip(features, se)), n_labels=len(pi), n_matches=len(np.unique(d.match[pi])),
                       penalty=penalty, label_counts=pd.Series(d.match[pi]).value_counts().to_dict())
    if check:
        _warn_short(check_labels(model, t))
    return model


class CoachLabelWarning(UserWarning):
    """The recommendations of a fitted coach model are not yet stable (params.API_COACH_STABILITY), or its labels
    cannot be checked."""


NOT_IDENTIFIABLE = "not identifiable with one match"
"""labels_needed / check_labels result when the labels come from one match: passes of one match share the game state,
and with one match nothing measures how much (no match-clustered interval), so no number of labels from one match is
certified."""

ALL_FAILED = "every simulated fit failed"
"""labels_needed / check_labels result when no simulated label set could be fitted (not identified or not converged):
the size tells nothing about the recommendations; fit more labels or fewer features."""

CHECK_COLUMNS = ["n_labels", "n_matches", "agreement_now", "agreement_hi_now", "agreement_same_now",
                 "agreement_other_now", "self_agreement", "agreement_target", "labels_needed", "more_labels",
                 "max_labels_tried", "n_failed_now", "reps"]
"""check_labels columns (one row): agreement_now = mean share of held-out passes where a refit of label sets simulated
from the fitted model, at the current labels and with their match structure, recommends the fitted model's option
(label_power's agreement: other matches when there are any), agreement_hi_now its upper params.STEP5_CI_LEVEL bound
over the label sets, agreement_same_now / agreement_other_now the agreement on the unlabelled passes of the labelled
matches / on the other matches; self_agreement = share where the coach's own noisy pick is the
model's option (his consistency, for reference); agreement_target = params.API_COACH_STABILITY; labels_needed = the first size of the doubling grid
from n_labels whose agreement reaches the target (None: not within the passes the table holds in n_matches matches;
NOT_IDENTIFIABLE with one match; ALL_FAILED when no simulated fit at the current labels succeeds); more_labels =
labels_needed - n_labels; max_labels_tried = the last size simulated; n_failed_now = failed fits at the current
labels."""


def _agreement_hi(row: pd.Series) -> float:
    fits = int(row["n_fits"])
    if fits == 0:
        return np.nan
    if fits == 1 or not np.isfinite(row["agreement_se"]):
        return float(row["agreement"])
    q = student_t.ppf(0.5 + float(P.STEP5_CI_LEVEL.value) / 2, fits - 1)
    return float(row["agreement"] + q * row["agreement_se"])


def _stable(row: pd.Series, target: float | None = None) -> bool:
    return bool(_agreement_hi(row) >= float(P.API_COACH_STABILITY.value if target is None else target))


def check_labels(model: CoachModel, table: pd.DataFrame, *, reps: int | None = None,
                 seed: int | None = None) -> pd.DataFrame:
    """Are a fitted model's labels enough? Simulates the fitted model as the true coach (label_power) with the
    structure of its real labels (the same matches, the same labels per match: model.label_counts; a model without
    them, as many random matches) at its number of labels, then 2x, 4x, ... each count, until the refitted
    recommendations agree with the fitted model's as often as params.API_COACH_STABILITY asks (on the passes of the
    other matches, or on the unlabelled passes of the same matches when the labels cover every match), or the passes
    of those matches run out; one row (CHECK_COLUMNS). The test is on the recommendations: a weight near 0 does not
    make it fail; per-weight precision is in model.summary()."""
    if model.n_labels < 1:
        raise ValueError("check_labels needs a fitted model (n_labels >= 1)")
    reps = int(P.API_COACH_CHECK_REPS.value if reps is None else reps)
    target = float(P.API_COACH_STABILITY.value)
    out = dict(n_labels=model.n_labels, n_matches=model.n_matches, agreement_now=np.nan, agreement_hi_now=np.nan,
               agreement_same_now=np.nan, agreement_other_now=np.nan, self_agreement=np.nan, agreement_target=target, labels_needed=None, more_labels=None,
               max_labels_tried=model.n_labels, n_failed_now=None, reps=reps)
    if model.n_matches < 2:
        return pd.DataFrame([out | dict(labels_needed=NOT_IDENTIFIABLE)], columns=CHECK_COLUMNS)
    d = design(table, model.features, False)
    counts = model.label_counts
    if counts is not None and sum(counts.values()) != model.n_labels:
        raise ValueError(f"label_counts add up to {sum(counts.values())}, not n_labels = {model.n_labels}")
    if counts is None:
        per_match = pd.Series(d.match[d.mask.sum(1) >= 2]).value_counts().sort_values()
        cap = int(per_match.iloc[:model.n_matches].sum())
        where = dict(matches=model.n_matches)
    else:
        counts = _informative_counts(d, counts)
        cap = sum(counts.values()) * _structured_cap(d, counts)
        where = dict(label_counts=counts)
    n = start = sum(counts.values()) if counts is not None else model.n_labels
    while n <= cap:
        row = label_power(table, model, [n], reps, seed=seed, **where).iloc[0]
        out["max_labels_tried"] = n
        if n == start:
            out |= dict(agreement_now=row["agreement"], agreement_hi_now=_agreement_hi(row),
                        agreement_same_now=row["agreement_same_matches"],
                        agreement_other_now=row["agreement_other_matches"],
                        self_agreement=row["self_agreement"], n_failed_now=int(row["n_failed"]))
            if row["n_fits"] == 0:
                out["labels_needed"] = ALL_FAILED
                break
        if _stable(row):
            out |= dict(labels_needed=n, more_labels=n - start)
            break
        n *= 2
    return pd.DataFrame([out], columns=CHECK_COLUMNS)


def _warn_short(check: pd.DataFrame) -> None:
    r = check.iloc[0]
    head = f"{int(r['n_labels'])} labels from {int(r['n_matches'])} matches"
    if r["labels_needed"] == NOT_IDENTIFIABLE:
        warnings.warn(f"all {int(r['n_labels'])} labels come from one match: the weights have no interval and the "
                      f"labels cannot be checked; label passes from two or more matches", CoachLabelWarning,
                      stacklevel=3)
        return
    if r["labels_needed"] == ALL_FAILED:
        warnings.warn(f"{head}: no label set simulated from the fitted coach could be fitted, so its recommendations "
                      f"cannot be checked; label more passes or use fewer features", CoachLabelWarning, stacklevel=3)
        return
    if r["agreement_hi_now"] >= r["agreement_target"]:
        return
    more = (f"about {int(r['more_labels'])} more labels" if pd.notna(r["more_labels"])
            else f"more labels than {int(r['max_labels_tried'])}")
    warnings.warn(f"{head}: refits of label sets simulated from the fitted coach recommend its option on "
                  f"{r['agreement_now']:.0%} of held-out passes, below {r['agreement_target']:.0%} "
                  f"(API_COACH_STABILITY); the recommendations need {more} (spread over the matches as now)",
                  CoachLabelWarning, stacklevel=3)


def _eligible(d: Design, matches: int | None, rng: np.random.Generator) -> np.ndarray:
    eligible = np.flatnonzero(d.mask.sum(1) >= 2)
    if matches is not None:
        available = np.unique(d.match[eligible])
        if not 1 <= matches <= len(available):
            raise ValueError(f"matches must be between 1 and {len(available)}, got {matches}")
        keep = rng.choice(available, size=matches, replace=False)
        eligible = eligible[np.isin(d.match[eligible], keep)]
    return eligible


def _structured(d: Design, counts: Mapping[int, int], factor: int, rng: np.random.Generator) -> np.ndarray:
    eligible = np.flatnonzero(d.mask.sum(1) >= 2)
    parts = []
    for m, c in counts.items():
        pool = eligible[d.match[eligible] == m]
        if c * factor > len(pool):
            raise ValueError(f"{c * factor} labels in match {m} but it has {len(pool)} passes with two or more options")
        parts.append(rng.choice(pool, size=c * factor, replace=False))
    return np.concatenate(parts)


def _informative_counts(d: Design, counts: Mapping[int, int]) -> dict[int, int]:
    per_match = pd.Series(d.match[d.mask.sum(1) >= 2]).value_counts()
    capped = {m: min(c, int(per_match.get(m, 0))) for m, c in counts.items()}
    return {m: c for m, c in capped.items() if c > 0}


def _structured_cap(d: Design, counts: Mapping[int, int]) -> int:
    per_match = pd.Series(d.match[d.mask.sum(1) >= 2]).value_counts()
    return min(int(per_match.get(m, 0)) // c for m, c in counts.items())


def _nanmean(values: Sequence[float]) -> float:
    a = np.asarray(values, dtype=float)
    return float(a[np.isfinite(a)].mean()) if np.isfinite(a).any() else np.nan


def _draw(d: Design, model: CoachModel, passes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    w = np.array([model.weights[f] / model.scales[f] for f in model.features])
    u = np.where(d.mask[passes], d.x[passes] @ w + rng.gumbel(size=d.mask[passes].shape), -np.inf)
    return u.argmax(1)


def simulate_coach_labels(table: pd.DataFrame, model: CoachModel, n_labels: int, *, matches: int | None = None,
                          seed: int = 0) -> pd.DataFrame:
    """Labels of a simulated coach whose utility is the model's plus standard Gumbel noise over every option (the
    conditional logit fit_coach_model assumes), on n_labels random passes with two or more options, from `matches`
    random matches (None: every match of the table)."""
    rng = np.random.default_rng(seed)
    t = table.reset_index(drop=True)
    d = design(t, model.features, False)
    eligible = _eligible(d, matches, rng)
    if not 1 <= n_labels <= len(eligible):
        raise ValueError(f"n_labels must be between 1 and {len(eligible)} (passes with two or more options), got "
                         f"{n_labels}")
    passes = rng.choice(eligible, size=n_labels, replace=False)
    slots = _draw(d, model, passes, rng)
    return d.keys.iloc[passes].assign(
        receiver_id=t["receiver_id"].to_numpy()[d.row[passes, slots]]).reset_index(drop=True)


POWER_COLUMNS = ["n_labels", "matches", "feature", "true_weight", "mean_weight", "sd_weight", "coverage",
                 "share_excludes_zero", "power", "mean_ci_half_width", "agreement", "agreement_se",
                 "agreement_same_matches", "agreement_other_matches", "self_agreement", "n_fits", "n_intervals",
                 "n_failed", "reps", "ci_level"]
"""label_power columns: matches = matches the labels come from (NaN: every match); coverage = share of the fits with
an interval whose interval holds the true weight; share_excludes_zero = share whose interval excludes 0; power = share
whose interval excludes 0 on the side of the true weight (NaN for a zero true weight, where share_excludes_zero is the
false-positive rate); mean_ci_half_width = mean half-width of the interval; coverage, share_excludes_zero, power and
mean_ci_half_width are NaN when no fit has an interval (labels from one match); agreement_same_matches = mean share
of the passes not labelled, in the matches the labels come from, with two or more options in the model's choice set,
whose recommended option (argmax of the fitted utility over that set) is the true model's; agreement_other_matches =
the same on the passes of the other matches (NaN when the labels come from every match); agreement = the second when
there are other matches, else the first (the recommendations are for new matches), agreement_se its standard error
over the label sets; self_agreement = mean over those passes of the probability that the true coach's own noisy pick (the
conditional logit over every option) is the true model's recommendation (the coach's consistency, for reference);
n_intervals = fits with an interval; n_failed = label sets whose fit raised (not
identified or not converged), left out of every other column."""


def label_power(table: pd.DataFrame, model: CoachModel, sizes: Sequence[int] | None = None, reps: int | None = None,
                *, matches: int | None = None, label_counts: Mapping[int, int] | None = None,
                seed: int | None = None, penalty: Penalty | None = None) -> pd.DataFrame:
    """Monte Carlo of fit_coach_model on labels of a simulated coach with the model's weights (simulate_coach_labels),
    `reps` label sets per size (default params.API_COACH_SIM_SIZES, API_COACH_SIM_REPS), the features of the model,
    its scales and guard: recovery, interval coverage, power and agreement of the recommendations (POWER_COLUMNS).
    Labels come from `matches` random matches (None: every match), or, with label_counts {match_id: labels}, from
    exactly those matches with those counts (a size k times their total takes k times each count; default size their
    total): the structure of a coach's real labels, as check_labels simulates them."""
    counts = None if label_counts is None else {int(k): int(v) for k, v in label_counts.items()}
    total = sum(counts.values()) if counts else 0
    if counts is not None and matches is not None:
        raise ValueError("give matches or label_counts, not both")
    default = [total] if counts is not None else P.API_COACH_SIM_SIZES.value
    sizes = list(default if sizes is None else sizes)
    n_labelled_matches = len(counts) if counts is not None else np.nan if matches is None else matches
    reps = int(P.API_COACH_SIM_REPS.value if reps is None else reps)
    penalty = P.API_COACH_FIT_PENALTY.value if penalty is None else penalty
    rng = np.random.default_rng(int(P.STEP5_SEED.value) if seed is None else seed)
    d = design(table, model.features, False)
    rec = design(table, model.features, True).mask if model.guard else d.mask
    s = np.array([model.scales[f] for f in model.features])
    w = np.array([model.weights[f] for f in model.features])
    z_all = d.x / s
    informative = rec.sum(1) >= 2
    best_true = np.where(rec, z_all @ w, -np.inf).argmax(1)
    u = np.where(d.mask, z_all @ w, -np.inf)
    p = np.exp(u - u.max(1, keepdims=True))
    p_best = (p[np.arange(len(p)), best_true] / p.sum(1))[informative]
    self_agreement = float(p_best.mean()) if len(p_best) else np.nan
    level = float(P.STEP5_CI_LEVEL.value)
    rows = []
    for n in sizes:
        if counts is not None and (n < total or n % total):
            raise ValueError(f"with label_counts every size must be a whole multiple of their {total} labels, got {n}")
        est, half, agree, agree_same, agree_other, failed = [], [], [], [], [], 0
        for _ in range(reps):
            if counts is None:
                eligible = _eligible(d, matches, rng)
                if n > len(eligible):
                    raise ValueError(f"{n} labels but only {len(eligible)} passes with two or more options")
                passes = rng.choice(eligible, size=n, replace=False)
            else:
                passes = _structured(d, counts, n // total, rng)
            slots = _draw(d, model, passes, rng)
            try:
                b, se = _fit_arrays(z_all[passes], d.mask[passes], slots, d.match[passes], penalty)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                failed += 1
                continue
            g = len(np.unique(d.match[passes]))
            q = student_t.ppf(0.5 + level / 2, g - 1) if g > 1 else np.nan
            est.append(b)
            half.append(q * se)
            hit = np.where(rec, z_all @ b, -np.inf).argmax(1) == best_true
            labelled = np.isin(d.match, d.match[passes])
            same = informative & labelled
            same[passes] = False
            other = informative & ~labelled
            a_same = float(hit[same].mean()) if same.any() else np.nan
            a_other = float(hit[other].mean()) if other.any() else np.nan
            agree_same.append(a_same)
            agree_other.append(a_other)
            agree.append(a_other if other.any() else a_same if same.any() else float(hit[informative].mean()))
        est_a, half_a = np.array(est).reshape(-1, len(w)), np.array(half).reshape(-1, len(w))
        fits = len(est_a)
        for j, f in enumerate(model.features):
            ok = np.isfinite(half_a[:, j])
            e, h = est_a[ok, j], half_a[ok, j]
            k = int(ok.sum())
            excludes = (e - h > 0) | (e + h < 0)
            right = (e - h > 0) if w[j] > 0 else (e + h < 0)
            rows.append(dict(n_labels=n, matches=n_labelled_matches, feature=f,
                             true_weight=w[j], mean_weight=est_a[:, j].mean() if fits else np.nan,
                             sd_weight=est_a[:, j].std(ddof=1) if fits > 1 else np.nan,
                             coverage=((e - h <= w[j]) & (w[j] <= e + h)).mean() if k else np.nan,
                             share_excludes_zero=excludes.mean() if k else np.nan,
                             power=right.mean() if k and w[j] != 0 else np.nan,
                             mean_ci_half_width=h.mean() if k else np.nan,
                             agreement=float(np.mean(agree)) if fits else np.nan,
                             agreement_se=float(np.std(agree, ddof=1) / np.sqrt(fits)) if fits > 1 else np.nan,
                             agreement_same_matches=_nanmean(agree_same),
                             agreement_other_matches=_nanmean(agree_other),
                             self_agreement=self_agreement, n_fits=fits, n_intervals=k,
                             n_failed=failed, reps=reps, ci_level=level))
    return pd.DataFrame(rows, columns=POWER_COLUMNS)


def labels_needed(power: pd.DataFrame, target: float | None = None) -> int | str | None:
    """Smallest n_labels of a label_power table whose refitted recommendations are stable (params.API_COACH_STABILITY:
    the upper bound of the agreement reaches it, or `target` for a sensitivity check); None when no size is;
    ALL_FAILED when no simulated fit succeeded at any size; NOT_IDENTIFIABLE when fits succeeded but none has an
    interval (labels from one match)."""
    sizes = power.groupby("n_labels", sort=True).first()
    if (sizes["n_fits"] == 0).all():
        return ALL_FAILED
    if (sizes["n_intervals"] == 0).all():
        return NOT_IDENTIFIABLE
    hits = [n for n, row in sizes.iterrows() if _stable(row, target)]
    return int(hits[0]) if hits else None
