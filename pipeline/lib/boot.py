"""Match bootstrap of the v1.0 fold models (design_lcb.md section 3): pure helpers, no pipeline import.

A replicate b of fold k draws the fold's training matches with replacement (seed WW3_SEED + 1000 k + b); replicate 0 is
the identity (every training match once) and must reproduce the v1.0 fold record. A match drawn m times enters every
training quantity m times: the pass likelihood by weight m, the quantile / direction / prior / contest / Platt inputs by
m copies of its rows (weights and copies give the same objective; copies keep code that does not take weights intact).
"""
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def multiset(train_matches: Sequence[int], seed: int, fold: int, b: int) -> dict[int, int]:
    """Multiplicity of every training match in replicate b of fold `fold` (0 for matches not drawn)."""
    m = np.sort(np.asarray(train_matches, np.int64))
    if b == 0:
        return {int(x): 1 for x in m}
    draw = np.random.default_rng(seed + 1000 * fold + b).choice(m, len(m), replace=True)
    cnt = pd.Series(draw).value_counts()
    return {int(x): int(cnt.get(x, 0)) for x in m}


def row_weights(match_ids: np.ndarray, mult: Mapping[int, int]) -> np.ndarray:
    """Per-row multiplicity of the match of each row; rows of matches outside `mult` (test fold) get 0."""
    return pd.Series(np.asarray(match_ids)).map(dict(mult)).fillna(0).to_numpy(float)


def repeat_rows(frame: pd.DataFrame, mult: Mapping[int, int], col: str = "match_id") -> pd.DataFrame:
    """Rows of `frame` repeated by the multiplicity of their match (matches outside `mult` dropped)."""
    w = row_weights(frame[col].to_numpy(), mult).astype(np.int64)
    return frame.loc[frame.index.repeat(w)].reset_index(drop=True)


def repeat_series(s: pd.Series, mult: Mapping[int, int], level: str = "match_id") -> pd.Series:
    w = row_weights(s.index.get_level_values(level).to_numpy(), mult).astype(np.int64)
    return s.iloc[np.repeat(np.arange(len(s)), w)]


def repeat_contest(D: pd.DataFrame, A: Mapping[str, np.ndarray], mult: Mapping[int, int]
                   ) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Loose-ball contests (meta D, player arrays A aligned to D's rows) repeated by match multiplicity."""
    idx = np.repeat(np.arange(len(D)), row_weights(D["match_id"].to_numpy(), mult).astype(np.int64))
    return D.iloc[idx].reset_index(drop=True), {k: np.asarray(v)[idx] for k, v in A.items()}


def repeat_xy(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Platt inputs with every row repeated w times (w integer-valued)."""
    k = np.asarray(w).astype(np.int64)
    return np.repeat(np.asarray(p, float), k), np.repeat(np.asarray(y, float), k)


def max_rel_gap(par: Mapping[str, float], ref: Mapping[str, float]) -> float:
    """max over the reference's parameters of |par - ref| / max(|ref|, 1e-12)."""
    return max(abs(float(par[k]) - float(v)) / max(abs(float(v)), 1e-12) for k, v in ref.items())


def rep_lists(reps: Sequence[int], workers: int) -> list[list[int]]:
    """Replicates dealt round-robin to `workers` processes."""
    return [list(reps[i::workers]) for i in range(workers) if list(reps[i::workers])]
