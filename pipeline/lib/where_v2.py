"""WHERE v2 helpers (football/when_where_2026-12-02/where_v2/GATE_where_v2.md): destination-level recalibration of P
learned at outcome-free intended destinations, and CR2 cluster-robust intervals (t with G - 1 df) for every gating
statistic.

Pure numpy / scipy: no pipeline import. The intended destination of an executed pass is the projection of its
intended receiver's v1.0 q-centre on the initial ball direction (v4 initial_direction rule); it does not use the
reception point or the pass end point, both of which are chosen by the outcome.
"""
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

FEATURES = ("lp", "lpraw", "late_pos", "offc", "margin")
P_CLIP = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


def expit(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def _t_crit(n_clusters: int, level: float) -> float:
    return float(stats.t.ppf(0.5 + level / 2, max(n_clusters - 1, 1)))


def cr2_mean(x: np.ndarray, clusters: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean of x with the CR2 (Bell-McCaffrey) cluster-robust standard error and a t interval with G - 1 df."""
    x, c = np.asarray(x, float), np.asarray(clusters)
    n, m = len(x), float(np.mean(x))
    e = x - m
    u = np.unique(c)
    v = sum(e[c == g].sum() ** 2 / (1 - (c == g).sum() / n) for g in u) / n ** 2
    h = _t_crit(len(u), level) * np.sqrt(v)
    return m, m - h, m + h


def _inv_sqrt_psd(A: np.ndarray) -> np.ndarray:
    w, Q = np.linalg.eigh((A + A.T) / 2)
    w = np.where(w > 1e-12, w, np.inf)
    return (Q / np.sqrt(w)) @ Q.T


def cr2_vcov(Xw: np.ndarray, ew: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """CR2 sandwich for a (working-)weighted least-squares fit: Xw = W^1/2 X, ew = W^-1/2 (y - mu) times W^1/2."""
    Xw, ew, c = np.asarray(Xw, float), np.asarray(ew, float), np.asarray(clusters)
    bread = np.linalg.inv(Xw.T @ Xw)
    meat = np.zeros_like(bread)
    for g in np.unique(c):
        i = c == g
        Xg = Xw[i]
        A = _inv_sqrt_psd(np.eye(int(i.sum())) - Xg @ bread @ Xg.T)
        s = Xg.T @ (A @ ew[i])
        meat += np.outer(s, s)
    return bread @ meat @ bread


def logistic_fit(X: np.ndarray, y: np.ndarray, iters: int = 100, tol: float = 1e-10) -> np.ndarray:
    """Unpenalised logistic regression by Newton-Raphson."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = expit(X @ b)
        w = np.maximum(mu * (1 - mu), 1e-12)
        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - mu))
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    return b


def logistic_cr2(X: np.ndarray, y: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = logistic_fit(X, y)
    mu = expit(X @ b)
    w = np.maximum(mu * (1 - mu), 1e-12)
    sw = np.sqrt(w)
    return b, cr2_vcov(X * sw[:, None], (y - mu) / sw, clusters)


def calibration_slope_cr2(p: np.ndarray, y: np.ndarray, clusters: np.ndarray,
                          level: float = 0.95) -> tuple[float, float, float]:
    """Calibration slope (logistic regression of y on logit p) with a CR2 t interval, G - 1 df."""
    X = np.column_stack([np.ones(len(p)), logit(p)])
    b, Vc = logistic_cr2(X, np.asarray(y, float), clusters)
    h = _t_crit(len(np.unique(clusters)), level) * np.sqrt(Vc[1, 1])
    return float(b[1]), float(b[1] - h), float(b[1] + h)


def ray_destination(bx: np.ndarray, by: np.ndarray, theta: np.ndarray, cx: np.ndarray, cy: np.ndarray,
                    min_travel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intended destination: the receiver centre (cx, cy) projected on the release ray from (bx, by) at angle theta;
    NaN when the projection is shorter than min_travel (the ray does not point at the receiver)."""
    ux, uy = np.cos(theta), np.sin(theta)
    s = (np.asarray(cx) - bx) * ux + (np.asarray(cy) - by) * uy
    ok = s >= min_travel
    return np.where(ok, bx + s * ux, np.nan), np.where(ok, by + s * uy, np.nan), s


def defender_margin(t_react: float, v_max: float, x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray,
                    is_attacker: np.ndarray, valid: np.ndarray, recv_col: int, px: np.ndarray,
                    py: np.ndarray) -> np.ndarray:
    """First valid opponent arrival minus receiver arrival at the points (px, py), P's arrival clock (t_react + distance
    from the reaction-projected position / v_max). Positive = the receiver is first."""
    qx, qy = x + np.nan_to_num(vx) * t_react, y + np.nan_to_num(vy) * t_react
    tau = t_react + np.hypot(np.asarray(px)[:, None] - qx[None, :], np.asarray(py)[:, None] - qy[None, :]) / v_max
    opp = np.asarray(valid, bool) & ~np.asarray(is_attacker, bool)
    first = np.where(opp[None, :], tau, np.inf).min(axis=1)
    return np.where(np.isfinite(first), first - tau[:, recv_col], np.nan)


def recal_design(f: dict[str, np.ndarray], spec: Sequence[str]) -> np.ndarray:
    cols = {"lp": lambda: logit(f["p"]), "lpraw": lambda: logit(f["praw"]),
            "late_pos": lambda: np.maximum(np.asarray(f["late"], float), 0.0),
            "offc": lambda: np.asarray(f["offc"], float), "margin": lambda: np.asarray(f["margin"], float)}
    unknown = [s for s in spec if s not in cols]
    if unknown:
        raise ValueError(f"unknown recalibration features {unknown}")
    n = len(np.asarray(f["p"]))
    return np.column_stack([np.ones(n)] + [cols[s]() for s in spec])


def recal_apply(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return expit(np.asarray(X, float) @ np.asarray(beta, float))


def full_map(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return logistic_fit(X, y)


def lomo_maps(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[int, np.ndarray]:
    g = np.asarray(groups)
    return {int(k): logistic_fit(X[g != k], np.asarray(y)[g != k]) for k in np.unique(g)}


def ev_from_components(p: np.ndarray, fx: np.ndarray, vs: np.ndarray, vl: np.ndarray, vne: np.ndarray) -> np.ndarray:
    """EV = f (P V_s + (1 - P) V_l) + (1 - f) V_ne (analytics_cup.newmatch.fold_table)."""
    return fx * (p * vs + (1 - p) * vl) + (1 - fx) * vne


def node_features(d: pd.DataFrame) -> dict[str, np.ndarray]:
    return dict(p=d["p_success"].to_numpy(float), praw=d["praw"].to_numpy(float), late=d["late"].to_numpy(float),
                offc=d["offc"].to_numpy(float), margin=d["margin"].to_numpy(float))


def recalibrate_nodes(d: pd.DataFrame, beta: np.ndarray, spec: Sequence[str]) -> pd.DataFrame:
    """Scored rows with their components and point features -> p_v2 (recalibrated P) and ev_v2."""
    out = d.copy()
    out["p_v2"] = recal_apply(beta, recal_design(node_features(d), spec))
    out["ev_v2"] = ev_from_components(out["p_v2"].to_numpy(), d["p_executable"].to_numpy(float),
                                      d["v_success"].to_numpy(float), d["v_loss"].to_numpy(float),
                                      d["v_not_executed"].to_numpy(float))
    return out
