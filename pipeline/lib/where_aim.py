"""WHERE: kernel-averaged aim values over a learned feasible region (GATE: when_where_2026-12-02, section 4).

Pure numpy / scipy: no ball law, no pipeline import. The caller supplies, on a regular lattice of the pass frame
(along-pass axis a, cross axis c), the EV of the receiver at every lattice point, the receiver's raw control
probability, the strongest other attacker's, the ball arrival time and the receiver arrival time (both from the
physics in use). Passes and frames are keyed by (match_id, event_id [, frame]); an event_id alone is not unique.
"""
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

SigmaFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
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


@dataclass
class Lattice:
    al_ax: np.ndarray
    cr_ax: np.ndarray
    origin: tuple[float, float]
    u: tuple[float, float]

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.al_ax), len(self.cr_ax)

    def xy(self) -> tuple[np.ndarray, np.ndarray]:
        a, c = np.meshgrid(self.al_ax, self.cr_ax, indexing="ij")
        ux, uy = self.u
        return self.origin[0] + a * ux - c * uy, self.origin[1] + a * uy + c * ux

    def to_frame(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ux, uy = self.u
        dx, dy = np.asarray(x) - self.origin[0], np.asarray(y) - self.origin[1]
        return dx * ux + dy * uy, -dx * uy + dy * ux


def make_lattice(origin: tuple[float, float], u: tuple[float, float], al: np.ndarray, cr: np.ndarray, h: float,
                 margin: float, max_nodes: int) -> tuple[Lattice, float, bool]:
    lo_a, hi_a, lo_c, hi_c = al.min() - margin, al.max() + margin, cr.min() - margin, cr.max() + margin
    capped = False
    if (hi_a - lo_a) * (hi_c - lo_c) / h ** 2 > max_nodes:
        h = float(np.sqrt((hi_a - lo_a) * (hi_c - lo_c) / max_nodes))
        capped = True
    a_ax = np.arange(np.floor(lo_a / h), np.ceil(hi_a / h) + 1) * h
    c_ax = np.arange(np.floor(lo_c / h), np.ceil(hi_c / h) + 1) * h
    return Lattice(a_ax, c_ax, origin, u), h, capped


class Kernel:
    """Gaussian execution kernel in the pass frame, sd = rho x the q core sd at the flight time of the aim."""

    def __init__(self, rho: float, sigma_fn: SigmaFn, n_gh: int) -> None:
        self.rho, self.sigma_fn = rho, sigma_fn
        z, w = np.polynomial.hermite_e.hermegauss(n_gh)
        ga, gb = np.meshgrid(z, z, indexing="ij")
        self.ga, self.gb = ga.ravel(), gb.ravel()
        ww = np.outer(w, w).ravel()
        self.gw = ww / ww.sum()

    def sig(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sa, sp = self.sigma_fn(np.maximum(np.asarray(T, float), 1e-3))
        return self.rho * sa, self.rho * sp

    def landing_points(self, al: np.ndarray, cr: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sa, sp = self.sig(T)
        return al[:, None] + sa[:, None] * self.ga[None, :], cr[:, None] + sp[:, None] * self.gb[None, :]


class Surface:
    def __init__(self, lat: Lattice, fields: dict[str, np.ndarray]) -> None:
        self.lo = (lat.al_ax[0], lat.cr_ax[0])
        self.hi = (lat.al_ax[-1], lat.cr_ax[-1])
        self.f = {k: RegularGridInterpolator((lat.al_ax, lat.cr_ax), v, method="linear") for k, v in fields.items()}

    def __call__(self, qa: np.ndarray, qc: np.ndarray, key: str) -> np.ndarray:
        pts = np.stack([np.clip(qa, self.lo[0], self.hi[0]).ravel(), np.clip(qc, self.lo[1], self.hi[1]).ravel()], 1)
        return self.f[key](pts).reshape(qa.shape)


def kernel_average(surface: Surface, kernel: Kernel, al: np.ndarray, cr: np.ndarray, T: np.ndarray,
                   keys: tuple[str, ...], batch: int) -> dict[str, np.ndarray]:
    out = {k: np.empty(len(al)) for k in keys}
    per = max(1, batch // len(kernel.gw))
    for s in range(0, len(al), per):
        sl = slice(s, s + per)
        qa, qc = kernel.landing_points(al[sl], cr[sl], T[sl])
        for k in keys:
            out[k][sl] = (surface(qa, qc, k) * kernel.gw[None, :]).sum(1)
    return out


def feasible_region(in_reach: np.ndarray, p_rec: np.ndarray, p_other: np.ndarray, eps: float,
                    lateness: np.ndarray | None = None, q_late: float | None = None) -> np.ndarray:
    ok = in_reach & (p_rec >= eps) & (p_rec >= p_other)
    if lateness is not None and q_late is not None:
        ok = ok & (lateness <= q_late)
    return ok


def where_term(best_aim_ev: float, best_teammate_ev: float) -> float:
    return float(best_aim_ev - best_teammate_ev)


def evaluate_aims(lat: Lattice, ev: np.ndarray, p: np.ndarray, p_rec: np.ndarray, p_other: np.ndarray,
                  in_reach: np.ndarray, T: np.ndarray, lateness: np.ndarray, kernels: dict[str, Kernel],
                  eps: float, q_late: float | None, batch: int) -> dict[str, object]:
    feas = feasible_region(in_reach, p_rec, p_other, eps, lateness, q_late)
    if not feas.any():
        return dict(status="no_feasible", n_feas=0)
    edge = edge_mask(feas)
    ia = np.flatnonzero(feas.ravel())
    a_g, c_g = np.meshgrid(lat.al_ax, lat.cr_ax, indexing="ij")
    surf = Surface(lat, dict(EV=ev, P=p))
    xs, ys = lat.xy()
    out: dict[str, object] = dict(status="ok", n_feas=int(feas.sum()), edge_share_feasible=float(edge[feas].mean()))
    for name, kern in kernels.items():
        ex = kernel_average(surf, kern, a_g.ravel()[ia], c_g.ravel()[ia], T.ravel()[ia], ("EV", "P"), batch)
        jj = int(np.argmax(ex["EV"]))
        j = int(ia[jj])
        out.update({f"{name}_ev_aim": float(ex["EV"][jj]), f"{name}_aim_edge": bool(edge.ravel()[j]),
                    f"{name}_aim_x": float(xs.ravel()[j]), f"{name}_aim_y": float(ys.ravel()[j]),
                    f"{name}_aim_late": float(lateness.ravel()[j]), f"{name}_aim_pexec": float(ex["P"][jj]),
                    f"{name}_aim_idx": j})
    return out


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
