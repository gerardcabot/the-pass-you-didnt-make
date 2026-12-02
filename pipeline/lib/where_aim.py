"""WHERE helpers (GATE: when_where_2026-12-02, section 4): feasibility, thresholds, gate statistics, resumable files.

Pure numpy / scipy: no ball law, no pipeline import. The aim values themselves are v1.0 option rows scored by
pipeline/where_options.py. Passes and frames are keyed by (match_id, event_id [, frame]); an event_id alone is not
unique.
"""
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

PassKey = tuple[int, str]


def pass_key(match_id: int, event_id: str) -> PassKey:
    return int(match_id), str(event_id)


def atomic_write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def batch_path(folder: str | Path, match_id: int, event_id: str, frame: int | None, batch: int) -> Path:
    fr = "contact" if frame is None else str(int(frame))
    safe = str(event_id).replace("/", "-")
    return Path(folder) / f"m{int(match_id)}_e{safe}_f{fr}_b{batch}.parquet"


def receiver_lateness(t_react: float, v_max: float, rx: float, ry: float, rvx: float, rvy: float,
                      px: np.ndarray, py: np.ndarray, t_ball: np.ndarray) -> np.ndarray:
    qx, qy = rx + rvx * t_react, ry + rvy * t_react
    return t_react + np.hypot(px - qx, py - qy) / v_max - t_ball


def learned_quantile(values: np.ndarray, q: float) -> float:
    return float(np.nanquantile(np.asarray(values, float), q))


def lomo_quantiles(values: np.ndarray, match_ids: np.ndarray, q: float) -> dict[int, float]:
    v, m = np.asarray(values, float), np.asarray(match_ids)
    return {int(k): learned_quantile(v[m != k], q) for k in np.unique(m)}


def edge_mask(feasible: np.ndarray) -> np.ndarray:
    pad = np.pad(feasible, 1, constant_values=False)
    inner = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    return feasible & ~inner


def where_term(best_aim_ev: float, best_teammate_ev: float) -> float:
    return float(best_aim_ev - best_teammate_ev)


def log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def logistic_slope(p: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def nll(ab: np.ndarray) -> tuple[float, np.ndarray]:
        q = 1 / (1 + np.exp(-(ab[0] + ab[1] * z)))
        return float(log_loss(y, q).sum()), np.array([(q - y).sum(), ((q - y) * z).sum()])
    return float(minimize(nll, np.array([0.0, 1.0]), jac=True, method="L-BFGS-B").x[1])


def cluster_bootstrap(stat: Callable[[np.ndarray], float], clusters: np.ndarray, b: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    c = np.asarray(clusters)
    u = np.unique(c)
    members = [np.flatnonzero(c == k) for k in u]
    est = np.empty(b)
    for i in range(b):
        pick = rng.integers(0, len(u), len(u))
        est[i] = stat(np.concatenate([members[k] for k in pick]))
    return float(stat(np.arange(len(c)))), float(np.nanquantile(est, 0.025)), float(np.nanquantile(est, 0.975))


def split_half_reliability(passers: np.ndarray, values: np.ndarray, seed: int, min_n: int, min_passers: int) -> float:
    rng = np.random.default_rng(seed)
    a, b = [], []
    for p in np.unique(passers):
        v = np.asarray(values)[passers == p]
        if len(v) < min_n:
            continue
        perm = rng.permutation(len(v))
        h = len(v) // 2
        a.append(v[perm[:h]].mean())
        b.append(v[perm[h:2 * h]].mean())
    if len(a) < min_passers:
        return float("nan")
    r = float(np.corrcoef(a, b)[0, 1])
    return 2 * r / (1 + r)
