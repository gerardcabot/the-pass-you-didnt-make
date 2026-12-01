"""Pooled choice weights of the passers over the API dimensions, beyond log pi', and the run's within-set scales
(params.API_POOLED_WEIGHTS_FILE). Not a priority preset since 01-12-2026: the API preset "typical" is argmax pi'
(params.API_PRIORITY_PRESETS); these weights are the evidence that the PREFERENCE dimensions explain choice beyond pi',
and the json carries the scales API Mode 2 reads from the model bundle. The file stem keeps its old name.

    python pipeline/typical_priorities.py   # -> <OUTPUT_DIR>/typical_priorities.csv, <OUTPUT_DIR>/cache/typical_priorities.json

Model (params.API_POOLED_DIMENSIONS): conditional logit of the chosen option over the option set of the pass
(is_option) on log pi / s_logpi and dim_d / s_d for d in ev, receiver_pressure, progression, with s_d the scales of the
API (params.API_PRIORITY_SCALE) and no intercept. This is the pooled model of the team-weights v2 study
(football/team_weights_sim_2026-11-29/v2/code/team_weights_v2.py, stage real: log pi a free fourth term, not a fixed
offset), fitted on the option table the API returns (analytics_cup.evaluate._match_table + add_dimension_columns).
Usable pass: the chosen option is in the set, the set has two or more options and every term is finite.
Weights: w_d = beta_d / beta_ev, so that w_ev = 1 (ratios in EPV per within-set SD; the argmax over an option set
does not change with the common factor). CI: match bootstrap (STEP5_BOOT_B replicates, STEP5_SEED,
percentile at STEP5_CI_LEVEL), each replicate refitted with the scales held at the run's values, warm-started at the
full fit; the weight CI is the percentile of the replicate ratios.
Also written (same rows): n_best_changes / share_best_changes = the usable passes whose best option under the fitted
weights (argmax over the option set of sum_d w_d dim_d / s_d) differs from the best option by EV (argmax of ev; ties:
the first option in table order, as the API), in sample (the weights are fitted on the same passes).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import step5_v7_battery as BT  # clogit (frequency weights, Newton) and pooled_sd, unchanged
from analytics_cup import evaluate as E
from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR
from analytics_cup.dimensions import add_dimension_columns, value_dimension

CACHE, OUT = OUTPUT_DIR / "cache", OUTPUT_DIR
KEYS = ["match_id", "event_id"]
STEM = P.API_POOLED_WEIGHTS_FILE.value
DIMS = list(P.API_POOLED_DIMENSIONS.value)
CONTROL = "logpi"
TERMS = [CONTROL, *DIMS]
T0 = time.perf_counter()


def log(m: str) -> None:
    print(f"[{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


def design(cache: Path) -> dict:
    """Z (pass x option x term, 0 outside the option set), option mask, chosen index, match of every usable pass and
    the scale of every term, from the cached run."""
    t = E._match_table(cache, None)
    t = add_dimension_columns(t.assign(passer_name=pd.NA, receiver_name=pd.NA, receiver_number=pd.NA)[E.BASE_COLUMNS])
    sizes = t.groupby(KEYS, sort=False).size()
    k = int(sizes.iloc[0])
    if not (sizes == k).all():
        raise ValueError("every pass must have the same number of option rows (the teammates of the passer)")
    n = len(t) // k
    first = t.iloc[::k]
    if len(first[KEYS].drop_duplicates()) != n or (t[KEYS].to_numpy() != np.repeat(first[KEYS].to_numpy(), k, 0)).any():
        raise ValueError("the rows of a pass must be contiguous")

    def grid(col: str) -> np.ndarray:
        return t[col].to_numpy(float).reshape(n, k)

    mask, chosen = grid("is_option").astype(bool), grid("chosen").astype(bool)
    ci = chosen.argmax(1)
    raw = {CONTROL: np.log(np.where(mask, grid("pi"), 1.0))} | {d: grid(f"dim_{d}") for d in DIMS}
    ok = mask[np.arange(n), ci] & (chosen.sum(1) == 1) & (mask.sum(1) >= 2)
    for v in raw.values():
        ok &= np.where(mask, np.isfinite(v), True).all(1)
    mask, ci = mask[ok], ci[ok]
    api_scale = E._dimension_scales(cache, DIMS)
    scale = {CONTROL: BT.pooled_sd(np.where(mask, raw[CONTROL][ok], 0.0), mask)} | {d: api_scale[d] for d in DIMS}
    z = np.stack([np.where(mask, raw[c][ok], 0.0) / scale[c] for c in TERMS], -1)
    log(f"passes {n}, usable {int(ok.sum())}, option rows per pass {k}; scales {scale}")
    return dict(Z=z, M=mask, ci=ci, match=first["match_id"].to_numpy()[ok].astype(int), scale=scale)


def fit(d: dict, w: np.ndarray | None = None, start: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    beta, se, converged = BT.clogit(d["Z"], 0.0, d["M"], d["ci"], w, start)
    if not converged:
        raise RuntimeError("the conditional logit did not converge (params.STEP5_V7_NEWTON_MAXIT)")
    return beta, se


def ratios(beta: np.ndarray) -> np.ndarray:
    return beta[1:] / beta[TERMS.index(value_dimension())]


def bootstrap(d: dict, beta: np.ndarray, reps: int) -> np.ndarray:
    """(reps, terms): coefficients refitted on match-bootstrap resamples (frequency weights = times a match is drawn)."""
    rng = np.random.default_rng(P.STEP5_SEED.value)
    matches, index = np.unique(d["match"], return_inverse=True)
    out = np.empty((reps, len(TERMS)))
    for r in range(reps):
        counts = np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
        out[r] = fit(d, counts[index].astype(float), beta)[0]
        if (r + 1) % 100 == 0:
            log(f"bootstrap {r + 1}/{reps}")
    return out


def best_changes(z: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> int:
    """Passes whose argmax over the option set of z[..., DIMS] @ weights differs from the argmax of the ev term."""
    dims = z[..., 1:]
    score = np.where(mask, dims @ weights, -np.inf)
    ev = np.where(mask, dims[..., DIMS.index(value_dimension())], -np.inf)
    return int((score.argmax(1) != ev.argmax(1)).sum())


def summarise(d: dict, beta: np.ndarray, se: np.ndarray, boot: np.ndarray) -> pd.DataFrame:
    level = P.STEP5_CI_LEVEL.value
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    lo, hi = np.quantile(boot, q, axis=0)
    w = ratios(beta)
    wlo, whi = np.quantile(np.stack([ratios(b) for b in boot]), q, axis=0)
    v = value_dimension()
    changed = best_changes(d["Z"], d["M"], w)
    rows = []
    for j, term in enumerate(TERMS):
        i = j - 1
        rows.append(dict(term=term, beta_per_sd=beta[j], se_model=se[j], ci_lo=lo[j], ci_hi=hi[j],
                         scale=d["scale"][term], weight=w[i] if i >= 0 else np.nan,
                         weight_lo=wlo[i] if i >= 0 else np.nan, weight_hi=whi[i] if i >= 0 else np.nan,
                         n_passes=len(d["ci"]), n_matches=len(np.unique(d["match"])), boot_b=len(boot),
                         ci_level=level, normalised_to=v, n_best_changes=changed,
                         share_best_changes=changed / len(d["ci"])))
    return pd.DataFrame(rows)


def write(table: pd.DataFrame, out: Path, cache: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{STEM}.csv", index=False)
    w = table.dropna(subset=["weight"])
    payload = dict(weights=dict(zip(w["term"], w["weight"].astype(float))),
                   beta_per_sd=dict(zip(table["term"], table["beta_per_sd"].astype(float))),
                   scales=dict(zip(table["term"], table["scale"].astype(float))),
                   n_passes=int(table["n_passes"].iloc[0]), n_matches=int(table["n_matches"].iloc[0]),
                   normalised_to=value_dimension())
    (cache / f"{STEM}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    d = design(CACHE)
    beta, se = fit(d)
    log("pooled beta per SD " + ", ".join(f"{t} {b:.4f}" for t, b in zip(TERMS, beta)))
    boot = bootstrap(d, beta, P.STEP5_BOOT_B.value)
    table = summarise(d, beta, se, boot)
    write(table, OUT, CACHE)
    print(table.drop(columns=["normalised_to"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
