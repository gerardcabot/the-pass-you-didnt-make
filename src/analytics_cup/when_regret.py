"""WHEN pretest, regrets and the pre-registered criteria (football/when_where_2026-12-02/GATE.md sections 1 and 3).

A PossessionPath holds, for one possession that ends in a pass, the candidate frames (sorted), EV_best(t) = max over the
options of the EV of a pass released at t, the frame tR of the real release and EV_chosen(tR) (EV of the real receiver at
tR). Every statement is conditional on a pass being played: there is no hold value and no pass hazard, so R_T is the best
pass available earlier in the possession, not "the passer should have passed earlier".

    R_T^k = max_t EV_best(t) - max_{|t - tR| <= k} EV_best(t)       (timing regret, release tolerance k frames)
    R_C   = EV_best(tR) - EV_chosen(tR)                              (choice regret)
    R_TOT = R_T^0 + R_C = max_t EV_best(t) - EV_chosen(tR)           (identity)

All constants are in params.py (WHEN_*). Bandwidth of the smoother and block length of the noise null are learned by
leave-one-match-out: the value applied to a match comes from the other matches' possessions.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import params as P


@dataclass(frozen=True)
class PossessionPath:
    key: str
    cluster: str
    passer_id: int
    match_id: int
    frames: np.ndarray
    ev: np.ndarray
    t_release: int
    ev_chosen: float

    @property
    def i_release(self) -> int:
        return int(np.flatnonzero(self.frames == self.t_release)[0])

    @property
    def n(self) -> int:
        return len(self.frames)

    def subset(self, keep: np.ndarray) -> "PossessionPath":
        keep = keep.copy()
        keep[self.i_release] = True
        return PossessionPath(self.key, self.cluster, self.passer_id, self.match_id, self.frames[keep], self.ev[keep],
                              self.t_release, self.ev_chosen)


def possession_key(match_id: int, possession: str) -> str:
    """Event ids repeat across matches, so a possession is identified by its match and its event id."""
    return f"{int(match_id)}:{possession}"


def build_paths(releases: pd.DataFrame) -> list[PossessionPath]:
    """PossessionPath per possession of `releases` (columns possession, match_id, period, passer_id, frame, t_release,
    ev_best, ev_chosen, one row per scored release); the cluster is match_id_period. Possessions whose real release
    frame was not scored are dropped."""
    out = []
    for (mid, poss), g in releases.sort_values("frame").groupby(["match_id", "possession"], sort=False):
        key = possession_key(mid, poss)
        t_r = int(g["t_release"].iloc[0])
        frames = g["frame"].to_numpy(int)
        if t_r not in frames:
            continue
        ev_c = float(g.loc[g["frame"] == t_r, "ev_chosen"].iloc[0])
        out.append(PossessionPath(str(key), f"{int(g['match_id'].iloc[0])}_{int(g['period'].iloc[0])}",
                                  int(g["passer_id"].iloc[0]), int(g["match_id"].iloc[0]), frames,
                                  g["ev_best"].to_numpy(float), t_r, ev_c))
    return out


def window_max(frames: np.ndarray, ev: np.ndarray, centre: float, k: int) -> float:
    m = np.abs(frames - centre) <= k
    return float(ev[m].max()) if m.any() else np.nan


def timing_regret(p: PossessionPath, k: int, centre: float | None = None) -> float:
    c = p.t_release if centre is None else centre
    return float(p.ev.max()) - window_max(p.frames, p.ev, c, k)


def choice_regret(p: PossessionPath) -> float:
    return float(p.ev[p.i_release]) - p.ev_chosen


def total_regret(p: PossessionPath) -> float:
    return float(p.ev.max()) - p.ev_chosen


def random_release_regret(p: PossessionPath, k: int) -> float:
    """Expected R_T^k of a timing-blind passer whose release is uniform on the candidate frames (W2 placebo), exact."""
    return float(np.mean([timing_regret(p, k, float(f)) for f in p.frames]))


def shifted_regret(p: PossessionPath, k: int, s: int) -> float:
    """R_T^k with the release frame replaced by tR + s (W3); NaN when no candidate frame lies within k of it."""
    return timing_regret(p, k, float(p.t_release + s))


def kernel_weights(frames: np.ndarray, h: float, leave_out: bool = False) -> np.ndarray:
    d = (frames[:, None] - frames[None, :]) / h
    w = np.exp(-0.5 * d * d)
    if leave_out:
        np.fill_diagonal(w, 0.0)
    return w


def smooth_path(frames: np.ndarray, ev: np.ndarray, h: float, leave_out: bool = False) -> np.ndarray:
    w = kernel_weights(frames.astype(float), h, leave_out)
    s = w.sum(1)
    return np.where(s > 0, (w @ ev) / np.where(s > 0, s, 1.0), np.nan)


def learn_bandwidth(paths: list[PossessionPath], grid: tuple[float, ...] | None = None) -> float:
    """Gaussian-kernel bandwidth (frames) minimising the pooled leave-one-frame-out squared error of EV_best(t)."""
    grid = P.WHEN_SMOOTH_BANDWIDTHS.value if grid is None else grid
    usable = [p for p in paths if p.n >= P.WHEN_MIN_SMOOTH_FRAMES.value]
    sse = []
    for h in grid:
        e = 0.0
        for p in usable:
            r = p.ev - smooth_path(p.frames, p.ev, h, leave_out=True)
            e += float(np.nansum(r * r))
        sse.append(e)
    return float(grid[int(np.argmin(sse))])


def loo_residuals(frames: np.ndarray, ev: np.ndarray, h: float) -> np.ndarray:
    """EV minus its leave-one-frame-out smooth: the out-of-sample residual of the cross-validation that learns h (NaN
    where no other frame carries weight)."""
    return ev - smooth_path(frames, ev, h, leave_out=True)


def residual_series(paths: list[PossessionPath], h: float, leave_out: bool | None = None
                    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """key -> (frames, residuals of EV_best(t) from its smooth) of the possessions with enough frames. Residuals are
    leave-one-frame-out (params.WHEN_NULL_LOO_RESIDUALS): at a small bandwidth the in-sample smooth nearly interpolates
    the path and its residuals understate the frame-scale noise. Frames without a finite residual are dropped."""
    leave_out = P.WHEN_NULL_LOO_RESIDUALS.value if leave_out is None else leave_out
    out = {}
    for p in paths:
        if p.n >= P.WHEN_MIN_SMOOTH_FRAMES.value:
            r = loo_residuals(p.frames, p.ev, h) if leave_out else p.ev - smooth_path(p.frames, p.ev, h)
            ok = np.isfinite(r)
            out[p.key] = (p.frames[ok], r[ok])
    return out


def learn_block_length(series: dict[str, tuple[np.ndarray, np.ndarray]], max_lag: int | None = None) -> int:
    """First lag (frames) whose pooled residual autocorrelation has a 95 % interval (+-1.96 / sqrt(pairs)) containing 0;
    params.WHEN_ACF_MAX_LAG when none does."""
    max_lag = P.WHEN_ACF_MAX_LAG.value if max_lag is None else max_lag
    for lag in range(1, max_lag + 1):
        a, b = [], []
        for f, r in series.values():
            pos = {int(x): i for i, x in enumerate(f)}
            for i, x in enumerate(f):
                j = pos.get(int(x) + lag)
                if j is not None:
                    a.append(r[i])
                    b.append(r[j])
        n = len(a)
        if n < 3:
            return lag
        a, b = np.asarray(a), np.asarray(b)
        rho = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
        if abs(rho) <= 1.96 / np.sqrt(n):
            return lag
    return max_lag


def block_noise(n: int, pool: list[np.ndarray], block: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """(draws, n) residual noise: blocks of `block` consecutive residuals of random pool series, concatenated."""
    out = np.empty((draws, n))
    for d in range(draws):
        got, parts = 0, []
        while got < n:
            r = pool[int(rng.integers(len(pool)))]
            b = min(block, len(r))
            s = int(rng.integers(len(r) - b + 1))
            parts.append(r[s:s + b])
            got += b
        out[d] = np.concatenate(parts)[:n]
    return out


def null_regret(p: PossessionPath, h: float, block: int, pool: list[np.ndarray], scale: float, k: int, draws: int,
                rng: np.random.Generator) -> tuple[float, float]:
    """(mean, 95th percentile) over draws of R_T^k of a perfect timer on the smoothed path observed with block-bootstrapped
    residuals of scale `scale` (W1). 0 for a possession too short to be smoothed."""
    if p.n < P.WHEN_MIN_SMOOTH_FRAMES.value:
        return 0.0, 0.0
    s = smooth_path(p.frames, p.ev, h)
    star = p.frames[int(np.argmax(s))]
    y = s[None, :] + scale * block_noise(p.n, pool, block, draws, rng)
    near = np.abs(p.frames - star) <= k
    r = y.max(1) - y[:, near].max(1)
    return float(r.mean()), float(np.quantile(r, 0.95))


def lomo_constants(paths: list[PossessionPath], leave_out: bool | None = None) -> dict[int, dict]:
    """Per match: bandwidth, block length and the residual pool learned on the other matches' possessions."""
    out = {}
    for m in sorted({p.match_id for p in paths}):
        other = [p for p in paths if p.match_id != m]
        h = learn_bandwidth(other)
        ser = residual_series(other, h, leave_out)
        out[m] = dict(h=h, block=learn_block_length(ser), pool=[r for _, r in ser.values() if len(r)])
    return out


def coarse_constants(cons: dict[int, dict], step: int) -> dict[int, dict]:
    """Null constants learned at full resolution, expressed for paths that keep every `step`-th frame: the bandwidth is
    in frame units and is kept; the residual pool is read every `step`-th residual and the block length becomes
    ceil(block / step) coarse residuals, so the null noise has the same time scale on both grids."""
    return {m: dict(h=c["h"], block=max(1, int(np.ceil(c["block"] / step))), pool=[r[::step] for r in c["pool"]])
            for m, c in cons.items()}


def null_table(paths: list[PossessionPath], k: int, scales: tuple[float, ...] | None = None,
               draws: int | None = None, seed: int | None = None, leave_out: bool | None = None,
               constants: dict[int, dict] | None = None) -> pd.DataFrame:
    """Per possession R_T^k and, for every residual scale, the null mean and 95th percentile (columns null_x<scale>,
    null_q95_x<scale>); leave_out as residual_series; constants (per match h, block, pool) default to lomo_constants."""
    scales = P.WHEN_NULL_SCALES.value if scales is None else scales
    draws = P.WHEN_NULL_DRAWS.value if draws is None else draws
    rng = np.random.default_rng(P.WHEN_BOOT_SEED.value if seed is None else seed)
    cons = lomo_constants(paths, leave_out) if constants is None else constants
    rows = []
    for p in paths:
        c = cons[p.match_id]
        row = {"key": p.key, "cluster": p.cluster, "match_id": p.match_id, "passer_id": p.passer_id, "n_frames": p.n,
               "r_t": timing_regret(p, k)}
        for sc in scales:
            m, q = null_regret(p, c["h"], c["block"], c["pool"], sc, k, draws, rng)
            row[f"null_x{sc:g}"], row[f"null_q95_x{sc:g}"] = m, q
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Interval:
    estimate: float
    lo: float
    hi: float


def cluster_weights(clusters: np.ndarray, B: int, seed: int) -> np.ndarray:
    """(B, n) multiplicity of every unit under a bootstrap that resamples whole clusters with replacement."""
    rng = np.random.default_rng(seed)
    names, inv = np.unique(clusters, return_inverse=True)
    draw = rng.integers(len(names), size=(B, len(names)))
    mult = np.zeros((B, len(names)))
    for b in range(B):
        mult[b] = np.bincount(draw[b], minlength=len(names))
    return mult[:, inv]


def unit_weights(n: int, B: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((B, n))
    for b in range(B):
        out[b] = np.bincount(rng.integers(n, size=n), minlength=n)
    return out


def weighted_mean_interval(x: np.ndarray, w: np.ndarray, level: float | None = None) -> Interval:
    """Mean of x and the percentile interval of the weighted means over the bootstrap weights w (B, n)."""
    level = P.WHEN_CI_LEVEL.value if level is None else level
    ok = np.isfinite(x)
    xw = np.where(ok, x, 0.0)
    wm = (w * xw).sum(1) / np.maximum((w * ok).sum(1), 1e-12)
    a = (1 - level) / 2
    return Interval(float(np.nanmean(x)), float(np.quantile(wm, a)), float(np.quantile(wm, 1 - a)))


def cluster_t_interval(x: np.ndarray, clusters: np.ndarray, level: float | None = None) -> Interval:
    """Mean of the finite x with a cluster-robust t interval valid for few clusters: CR2 (Bell-McCaffrey) variance of
    the mean, sum_c (sum_{i in c} (x_i - mean))^2 / (1 - n_c / n) / n^2, and Student t with G - 1 degrees of freedom
    (GATE_v2: the percentile cluster bootstrap missed ~12 % instead of 5 % with 8 clusters)."""
    from scipy.stats import t as student_t
    level = P.WHEN_CI_LEVEL.value if level is None else level
    ok = np.isfinite(x)
    x, clusters = np.asarray(x, float)[ok], np.asarray(clusters)[ok]
    _, inv = np.unique(clusters, return_inverse=True)
    n, m = len(x), float(x.mean())
    sums = np.bincount(inv, weights=x - m)
    sizes = np.bincount(inv)
    se = float(np.sqrt(np.sum(sums ** 2 / (1 - sizes / n)) / n ** 2))
    half = float(student_t.ppf(1 - (1 - level) / 2, len(sizes) - 1)) * se
    return Interval(m, m - half, m + half)


def bootstrap_intervals(x: np.ndarray, clusters: np.ndarray, level: float | None = None) -> dict[str, Interval]:
    """Intervals of the mean of x: "cluster" (gating, GATE_v2) = cluster_t_interval; "cluster_bootstrap" = the v1
    percentile cluster bootstrap and "possession" = the possession-level bootstrap (B and seed from params), reported."""
    B, seed = P.WHEN_BOOT_B.value, P.WHEN_BOOT_SEED.value
    return {"cluster": cluster_t_interval(x, clusters, level),
            "cluster_bootstrap": weighted_mean_interval(x, cluster_weights(clusters, B, seed), level),
            "possession": weighted_mean_interval(x, unit_weights(len(x), B, seed), level)}


def w1(tab: pd.DataFrame, clusters: np.ndarray, scales: tuple[float, ...] | None = None) -> dict[float, dict]:
    """W1: mean(R_T^k - null) per residual scale with its intervals; pass iff the cluster-bootstrap lower bound > 0 at
    every scale."""
    scales = P.WHEN_NULL_SCALES.value if scales is None else scales
    out = {}
    for sc in scales:
        iv = bootstrap_intervals((tab["r_t"] - tab[f"null_x{sc:g}"]).to_numpy(), clusters)
        out[sc] = {"intervals": iv, "pass": iv["cluster"].lo > 0}
    return out


def w2(paths: list[PossessionPath], k: int) -> dict:
    """W2: mean(R_T^k(random release) - R_T^k(real release)); pass iff the cluster-bootstrap lower bound > 0."""
    d = np.array([random_release_regret(p, k) - timing_regret(p, k) for p in paths])
    iv = bootstrap_intervals(d, np.array([p.cluster for p in paths]))
    return {"intervals": iv, "pass": iv["cluster"].lo > 0}


def w3(paths: list[PossessionPath]) -> pd.DataFrame:
    """W3 (reported): mean R_T^k for k in WHEN_K_GRID, and R_T^k with the release shifted by s in WHEN_SHIFTS."""
    rows = []
    for k in P.WHEN_K_GRID.value:
        for s in P.WHEN_SHIFTS.value:
            v = np.array([shifted_regret(p, k, s) for p in paths])
            n = int(np.isfinite(v).sum())
            rows.append({"k": k, "shift": s, "mean_r_t": float(np.nanmean(v)) if n else np.nan, "n": n})
    return pd.DataFrame(rows)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def weighted_calibration_slope(p: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 25) -> np.ndarray:
    """Calibration slope of y on logit(p) for every weight vector in w (B, n): IRLS of the logistic model
    y ~ a + b logit(p) with a tiny ridge; NaN where it does not converge."""
    x = np.column_stack([np.ones(len(p)), logit(p)])
    B = w.shape[0]
    beta = np.tile([0.0, 1.0], (B, 1))
    for _ in range(iters):
        eta = np.clip(beta @ x.T, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        v = np.maximum(mu * (1 - mu), 1e-9) * w
        g = ((w * (y[None, :] - mu))[:, :, None] * x[None]).sum(1)
        H = np.einsum("bn,ni,nj->bij", v, x, x) + 1e-8 * np.eye(2)
        beta = beta + np.linalg.solve(H, g[..., None])[..., 0]
    ok = np.isfinite(beta).all(1) & (np.abs(beta[:, 1]) < 50)
    return np.where(ok, beta[:, 1], np.nan)


def w4a(p: np.ndarray, y: np.ndarray, hold: np.ndarray, clusters: np.ndarray) -> dict:
    """W4a: C7 calibration at real releases by hold-time stratum (params.WHEN_HOLD_STRATA quantile strata, cut points
    learned from the data). Per stratum the cluster-bootstrap interval of (slope - pooled slope) and of
    (mean p - mean y) minus the pooled value; pass iff every interval contains 0."""
    B, seed = P.WHEN_BOOT_B.value, P.WHEN_BOOT_SEED.value
    cuts = np.quantile(hold, np.linspace(0, 1, P.WHEN_HOLD_STRATA.value + 1)[1:-1])
    stratum = np.searchsorted(cuts, hold, side="right")
    w = cluster_weights(clusters, B, seed)
    pooled_slope = weighted_calibration_slope(p, y, w)
    pooled_gap = (w * (p - y)).sum(1) / w.sum(1)
    a = (1 - P.WHEN_CI_LEVEL.value) / 2
    rows = []
    for s in range(P.WHEN_HOLD_STRATA.value):
        m = stratum == s
        ws = w * m[None, :]
        d_slope = weighted_calibration_slope(p, y, ws) - pooled_slope
        d_gap = (ws * (p - y)).sum(1) / np.maximum(ws.sum(1), 1e-12) - pooled_gap
        pt_slope = weighted_calibration_slope(p, y, m[None, :].astype(float))[0] \
            - weighted_calibration_slope(p, y, np.ones((1, len(p))))[0]
        pt_gap = float((p - y)[m].mean() - (p - y).mean())
        lo_s, hi_s = np.nanquantile(d_slope, [a, 1 - a])
        lo_g, hi_g = np.nanquantile(d_gap, [a, 1 - a])
        rows.append({"stratum": s, "n": int(m.sum()), "d_slope": pt_slope, "d_slope_lo": lo_s, "d_slope_hi": hi_s,
                     "d_gap": pt_gap, "d_gap_lo": lo_g, "d_gap_hi": hi_g,
                     "contains_0": bool(lo_s <= 0 <= hi_s and lo_g <= 0 <= hi_g)})
    tab = pd.DataFrame(rows)
    return {"table": tab, "pass": bool(tab["contains_0"].all()), "cuts": cuts}


def logistic_fit(x: np.ndarray, Y: np.ndarray, iters: int = 30, chunk: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """(coefficients (S, d), maximised log-likelihood (S,)) of the logistic model y ~ x for every row y of Y (S, n):
    batched Newton steps with a tiny ridge, in chunks of rows."""
    betas, lls = [], []
    ridge = 1e-8 * np.eye(x.shape[1])
    for s in range(0, Y.shape[0], chunk):
        y = Y[s:s + chunk]
        beta = np.zeros((len(y), x.shape[1]))
        for _ in range(iters):
            eta = np.clip(beta @ x.T, -30.0, 30.0)
            mu = 1.0 / (1.0 + np.exp(-eta))
            v = np.maximum(mu * (1 - mu), 1e-9)
            H = np.stack([(x * vi[:, None]).T @ x for vi in v]) + ridge
            beta = beta + np.linalg.solve(H, ((y - mu) @ x)[..., None])[..., 0]
        eta = beta @ x.T
        betas.append(beta)
        lls.append((y * eta - np.logaddexp(0.0, eta)).sum(1))
    return np.concatenate(betas), np.concatenate(lls)


def logistic_loglik(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return logistic_fit(x, Y)[1]


def hold_strata(hold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cut points, stratum per release) of the params.WHEN_HOLD_STRATA quantile strata of the hold time."""
    cuts = np.quantile(hold, np.linspace(0, 1, P.WHEN_HOLD_STRATA.value + 1)[1:-1])
    return cuts, np.searchsorted(cuts, hold, side="right")


def w4a_joint(p: np.ndarray, y: np.ndarray, hold: np.ndarray, sims: int | None = None, seed: int | None = None) -> dict:
    """W4a v2 (GATE_v2): one joint test of hold-dependent calibration instead of 2 x WHEN_HOLD_STRATA separate
    intervals. LR = 2 (LL(stratum-specific intercept and slope on logit p) - LL(pooled intercept and slope)); its null
    distribution is simulated with outcomes drawn from the pooled recalibrated P at the same releases (a P whose
    calibration does not depend on hold time), so the size is the nominal 1 - WHEN_CI_LEVEL by construction. Pass iff
    the simulated p-value exceeds it. The table reports per stratum n, the fitted calibration slope and intercept, and
    mean p - mean y."""
    sims = P.WHEN_W4A_SIMS.value if sims is None else sims
    rng = np.random.default_rng(P.WHEN_BOOT_SEED.value if seed is None else seed)
    cuts, stratum = hold_strata(hold)
    present = [s for s in range(P.WHEN_HOLD_STRATA.value) if (stratum == s).any()]
    lp = logit(p)
    x0 = np.column_stack([np.ones(len(p)), lp])
    dummies = [(stratum == s).astype(float) for s in present[1:]]
    x1 = np.column_stack([x0] + dummies + [d * lp for d in dummies])
    b0, ll0 = logistic_fit(x0, y[None, :])
    _, ll1 = logistic_fit(x1, y[None, :])
    lr = float(2 * (ll1[0] - ll0[0]))
    pc = 1.0 / (1.0 + np.exp(-(x0 @ b0[0])))
    ys = (rng.uniform(size=(sims, len(p))) < pc[None, :]).astype(float)
    lr_null = 2 * (logistic_fit(x1, ys)[1] - logistic_fit(x0, ys)[1])
    p_value = float((1 + np.sum(lr_null >= lr)) / (sims + 1))
    rows = []
    for s in present:
        m = stratum == s
        b, _ = logistic_fit(x0[m], y[m][None, :])
        rows.append({"stratum": s, "n": int(m.sum()), "slope": float(b[0, 1]), "intercept": float(b[0, 0]),
                     "gap": float((p - y)[m].mean())})
    alpha = 1 - P.WHEN_CI_LEVEL.value
    return {"table": pd.DataFrame(rows), "lr": lr, "p_value": p_value, "pass": bool(p_value > alpha), "cuts": cuts,
            "pooled_slope": float(b0[0, 1])}


def time_block_clusters(period: np.ndarray, frame: np.ndarray, block_frames: int) -> np.ndarray:
    """Cluster label <period>_<frame // block_frames> (W5 v2: contiguous blocks of play inside one match)."""
    return np.array([f"{int(a)}_{int(b) // int(block_frames)}" for a, b in zip(period, frame)])


def inside(value: float, iv: Interval) -> bool:
    return bool(np.isfinite(value) and iv.lo <= value <= iv.hi)


def nw_population(full: list[PossessionPath], coarse: list[PossessionPath], k: int, step: int,
                  draws: int | None = None) -> dict:
    """NW (b) of GATE_v2: one estimand on two frame grids. Possessions = those with at least WHEN_MIN_SMOOTH_FRAMES
    frames on both grids; null constants learned leave-one-match-out at full resolution and applied to the coarse paths
    through coarse_constants. Pass iff the coarse mean R_T^k and the coarse W1 x1 difference lie inside the full-grid
    cluster_t_interval of the same quantity on the same possessions."""
    n_min = P.WHEN_MIN_SMOOTH_FRAMES.value
    keys = {p.key for p in full if p.n >= n_min} & {p.key for p in coarse if p.n >= n_min}
    f = sorted((p for p in full if p.key in keys), key=lambda p: p.key)
    c = sorted((p for p in coarse if p.key in keys), key=lambda p: p.key)
    cons = lomo_constants(f)
    tf = null_table(f, k, scales=(1.0,), draws=draws, constants=cons)
    tc = null_table(c, k, scales=(1.0,), draws=draws, constants=coarse_constants(cons, step))
    cl = np.array([p.cluster for p in f])
    rt_full = cluster_t_interval(tf["r_t"].to_numpy(), cl)
    w1_full = cluster_t_interval((tf["r_t"] - tf["null_x1"]).to_numpy(), cl)
    rt_coarse = float(tc["r_t"].mean())
    w1_coarse = float((tc["r_t"] - tc["null_x1"]).mean())
    return {"n": len(f), "rt_full": rt_full, "rt_coarse": rt_coarse, "w1_full": w1_full, "w1_coarse": w1_coarse,
            "null_full": float(tf["null_x1"].mean()), "null_coarse": float(tc["null_x1"].mean()),
            "pass": inside(rt_coarse, rt_full) and inside(w1_coarse, w1_full)}


def support_limits(features: pd.DataFrame, match_id: int) -> tuple[pd.Series, pd.Series]:
    """Per-feature (params.WHEN_SUPPORT_Q) quantiles of the real-release rows of the other matches (features: match_id
    and one column per f input)."""
    other = features[features["match_id"] != match_id].drop(columns=["match_id"])
    lo, hi = P.WHEN_SUPPORT_Q.value
    return other.quantile(lo), other.quantile(hi)


def out_of_support(features: pd.DataFrame, lo: pd.Series, hi: pd.Series) -> np.ndarray:
    cols = list(lo.index)
    f = features[cols]
    return ((f < lo) | (f > hi)).any(axis=1).to_numpy()


def split_half_reliability(values: dict[int, np.ndarray], splits: int, rng: np.random.Generator) -> float:
    """Spearman-Brown reliability of passer means: Spearman correlation of the means of two random halves of each
    passer's values, averaged over `splits` random splits, then 2r / (1 + r)."""
    from scipy.stats import spearmanr
    rs = []
    for _ in range(splits):
        a, b = [], []
        for v in values.values():
            idx = rng.permutation(len(v))
            h = len(v) // 2
            a.append(v[idx[:h]].mean())
            b.append(v[idx[h:2 * h]].mean())
        r = spearmanr(a, b).statistic
        if np.isfinite(r):
            rs.append(r)
    r = float(np.mean(rs)) if rs else np.nan
    return 2 * r / (1 + r)


def w6(tab: pd.DataFrame) -> dict:
    """W6: split-half Spearman-Brown reliability of passer-mean R_T^k over passers with at least
    params.WHEN_MIN_POSS_PER_PASSER possessions of more than one candidate frame; estimable iff at least
    params.WHEN_MIN_PASSERS such passers; pass iff the passer-bootstrap lower bound > 0."""
    t = tab[tab["n_frames"] > 1]
    groups = {pid: g["r_t"].to_numpy() for pid, g in t.groupby("passer_id") if len(g) >= P.WHEN_MIN_POSS_PER_PASSER.value}
    if len(groups) < P.WHEN_MIN_PASSERS.value:
        return {"estimable": False, "n_passers": len(groups), "pass": False}
    seed = P.WHEN_BOOT_SEED.value
    rng = np.random.default_rng(seed)
    point = split_half_reliability(groups, P.WHEN_SPLITS.value, rng)
    ids = list(groups)
    reps = []
    for _ in range(P.WHEN_BOOT_B.value // 10):
        pick = rng.integers(len(ids), size=len(ids))
        reps.append(split_half_reliability({i: groups[ids[j]] for i, j in enumerate(pick)}, 10, rng))
    a = (1 - P.WHEN_CI_LEVEL.value) / 2
    lo, hi = np.nanquantile(reps, [a, 1 - a])
    return {"estimable": True, "n_passers": len(ids), "reliability": point, "lo": float(lo), "hi": float(hi),
            "pass": bool(lo > 0)}


def argmax_frame(p: PossessionPath) -> int:
    return int(p.frames[int(np.argmax(p.ev))])


def nw_compare(full: list[PossessionPath], other: list[PossessionPath], k: int, frame_tolerance: int = 0) -> dict:
    """NW: possessions in both lists (same keys) with the argmax frame of EV_best(t) within `frame_tolerance` frames
    (0 = identical; GATE amendment 2: 1 for the frame-step check) and mean |d R_T^k| as a share of SD(R_T^k) of `full`."""
    o = {p.key: p for p in other}
    pairs = [(p, o[p.key]) for p in full if p.key in o]
    gaps = np.array([abs(argmax_frame(a) - argmax_frame(b)) for a, b in pairs])
    same = float(np.mean(gaps == 0))
    near = float(np.mean(gaps <= 1))
    matched = float(np.mean(gaps <= frame_tolerance))
    ra = np.array([timing_regret(a, k) for a, _ in pairs])
    rb = np.array([timing_regret(b, k) for _, b in pairs])
    share = float(np.abs(ra - rb).mean() / ra.std())
    return {"n": len(pairs), "argmax_identical": same, "argmax_within_1": near, "argmax_matched": matched,
            "frame_tolerance": frame_tolerance, "d_rt_share_sd": share,
            "pass": bool(matched >= P.WHEN_NW_ARGMAX_SHARE.value and share < P.WHEN_NW_DR_SD_SHARE.value)}


def frame_subsample(paths: list[PossessionPath], step: int, t0: dict[str, int]) -> list[PossessionPath]:
    """Paths restricted to every `step`-th frame counted from the possession's t0 (the real release frame is kept)."""
    return [p.subset(((p.frames - t0[p.key]) % step) == 0) for p in paths]
