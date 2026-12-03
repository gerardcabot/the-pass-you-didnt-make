"""WHEN + WHERE v3 statistics (football/when_where_2026-12-02/where_v2/design_lcb.md, GATE_when_where_v3.md).

Pure numpy / scipy: no pipeline import. Options of one possession are rows of a replicate matrix E (n_options x B):
E[o, b] = EV of option o under bootstrap refit b; e = the point estimates (v1.0 fold model); `chosen` = the row of the
played option. The primary reference is the PAIRED lower bound L_pair(o) = alpha-quantile_b (E[o, b] - E[chosen, b]).
"""
from collections.abc import Sequence

import numpy as np
from scipy import stats

LEVELS = ("C", "W", "T", "X")


def paired_lcb(E: np.ndarray, chosen: int, alpha: float) -> np.ndarray:
    """alpha-quantile over replicates of E[o] - E[chosen], per option (0 for the chosen option)."""
    E = np.asarray(E, float)
    return np.quantile(E - E[chosen], alpha, axis=1)


def plain_lcb(E: np.ndarray, alpha: float) -> np.ndarray:
    return np.quantile(np.asarray(E, float), alpha, axis=1)


def ref_max(L: np.ndarray, members: np.ndarray) -> tuple[float, int]:
    """max of L over the options flagged in members, and its row."""
    m = np.asarray(members, bool)
    if not m.any():
        raise ValueError("empty option set")
    idx = np.flatnonzero(m)
    j = int(idx[np.argmax(np.asarray(L, float)[idx])])
    return float(L[j]), j


def decompose(L: np.ndarray, level: np.ndarray, order: str = "space_first") -> dict[str, float]:
    """Regret and its parts over the full space-time product from paired bounds L and the option level: "C" teammates
    at the release frame, "W" aim points at the release frame, "T" teammates at earlier frames, "X" aim points at
    earlier frames. Nested sets: space_first C < C+W < all; time_first C < C+T < all, so the cross term X sits in the
    last step of each order. R = R_C + R_W + R_T exactly; R_W, R_T >= 0; R_C >= 0 when the chosen option is in C."""
    lv = np.asarray(level)
    c = lv == "C"
    rc, _ = ref_max(L, c)
    rall, _ = ref_max(L, np.ones(len(lv), bool))
    if order == "space_first":
        rw, _ = ref_max(L, c | (lv == "W"))
        return dict(R=rall, R_C=rc, R_W=rw - rc, R_T=rall - rw)
    if order == "time_first":
        rt, _ = ref_max(L, c | (lv == "T"))
        return dict(R=rall, R_C=rc, R_T=rt - rc, R_W=rall - rt)
    raise ValueError(f"unknown order {order!r}")


def shapley(L: np.ndarray, level: np.ndarray) -> dict[str, float]:
    a, b = decompose(L, level, "space_first"), decompose(L, level, "time_first")
    return dict(R=a["R"], R_C=a["R_C"], R_W=(a["R_W"] + b["R_W"]) / 2, R_T=(a["R_T"] + b["R_T"]) / 2)


def prune_order(e: np.ndarray, chosen: int) -> np.ndarray:
    """Options in the order replicate scoring visits them: descending point-estimate gap to the chosen option."""
    return np.argsort(-(np.asarray(e, float) - float(e[chosen])), kind="stable")


def prune_stop(gap_next: float, best_L: float, delta: float) -> bool:
    """Stop when no unvisited option can beat the best bound: L_pair(o) <= gap(o) + delta."""
    return gap_next + delta < best_L


def pruned_max(e: np.ndarray, chosen: int, replicates, alpha: float, delta: float, members: np.ndarray | None = None
               ) -> tuple[float, int, np.ndarray]:
    """max of L_pair over `members` scoring replicates lazily: replicates(rows) -> (len(rows), B) matrix of EV_b; the
    chosen row is scored first; options are visited by descending gap and the loop stops by prune_stop. Returns
    (Ref, argmax row, rows scored)."""
    e = np.asarray(e, float)
    m = np.ones(len(e), bool) if members is None else np.asarray(members, bool)
    ch = np.asarray(replicates(np.array([chosen])), float)[0]
    best, arg, done = 0.0 if m[chosen] else -np.inf, chosen if m[chosen] else -1, [chosen]
    for o in prune_order(e, chosen):
        if o == chosen or not m[o]:
            continue
        if prune_stop(float(e[o] - e[chosen]), best, delta):
            break
        L = float(np.quantile(np.asarray(replicates(np.array([o])), float)[0] - ch, alpha))
        done.append(int(o))
        if L > best:
            best, arg = L, int(o)
    return best, arg, np.asarray(done)


def learn_delta(L: np.ndarray, gap: np.ndarray, chosen: int) -> float:
    """Largest observed L_pair - gap over the fully scored options other than the chosen one (the bound used by
    prune_stop; the chosen option is always scored first and has L_pair = gap = 0, so it says nothing about the bound)."""
    d = np.asarray(L, float) - np.asarray(gap, float)
    keep = np.ones(len(d), bool)
    keep[chosen] = False
    if not keep.any():
        raise ValueError("no option other than the chosen one")
    return float(np.max(d[keep]))


def citl_curve(succ: np.ndarray, p_sel: np.ndarray) -> float:
    return float(np.mean(np.asarray(succ, float) - np.asarray(p_sel, float)))


def alpha_root(grid: Sequence[float], citl: Sequence[float]) -> tuple[float, str]:
    """Root of CITL(alpha) = 0 by linear interpolation along the grid (ordered from least to most conservative).
    Returns (alpha, status): status 'interior', 'edge_low' (CITL >= 0 already at the first level: no winner's curse
    detected, alpha = grid[0]) or 'edge_high' (CITL < 0 at every level, alpha = grid[-1])."""
    g, c = np.asarray(grid, float), np.asarray(citl, float)
    if c[0] >= 0:
        return float(g[0]), "edge_low"
    for i in range(1, len(g)):
        if c[i] >= 0:
            w = -c[i - 1] / (c[i] - c[i - 1])
            return float(g[i - 1] + w * (g[i] - g[i - 1])), "interior"
    return float(g[-1]), "edge_high"


def cr2_t(x: np.ndarray, clusters: np.ndarray) -> tuple[float, float, int]:
    """Mean, CR2 (Bell-McCaffrey) standard error and G - 1 degrees of freedom."""
    x, c = np.asarray(x, float), np.asarray(clusters)
    n, m = len(x), float(np.mean(x))
    e = x - m
    u = np.unique(c)
    v = sum(e[c == g].sum() ** 2 / (1 - (c == g).sum() / n) for g in u) / n ** 2
    return m, float(np.sqrt(v)), len(u) - 1


def one_sided_p(mean: float, se: float, df: int) -> float:
    """p-value of H0: mean <= 0 against mean > 0 (t with df)."""
    return float(stats.t.sf(mean / se, df)) if se > 0 else (0.0 if mean > 0 else 1.0)


def diff_of_means_p(x: np.ndarray, cx: np.ndarray, y: np.ndarray, cy: np.ndarray) -> tuple[float, float, int, float]:
    """mean(x) - mean(y) with the two CR2 variances added (covariance ignored: conservative when it is positive),
    df = the smaller G - 1; one-sided p of > 0."""
    mx, sx, dx = cr2_t(x, cx)
    my, sy, dy = cr2_t(y, cy)
    d, se, df = mx - my, float(np.hypot(sx, sy)), min(dx, dy)
    return d, se, df, one_sided_p(d, se, df)


def holm(pvals: dict[str, float], fwer: float) -> dict[str, bool]:
    """Holm step-down: rejected[k] for each hypothesis."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, out, stop = len(keys), {}, False
    for i, k in enumerate(keys):
        ok = not stop and pvals[k] <= fwer / (m - i)
        stop = stop or not ok
        out[k] = ok
    return out


def tail_excess(selected: np.ndarray, real: np.ndarray, q: float, upper: bool = True) -> np.ndarray:
    """Per selected option: 1 if beyond the real (1 - q) quantile (upper) or below the real q quantile, minus q. Its
    mean is the share beyond the real tail minus the share a real-like selection would put there."""
    r = np.asarray(real, float)
    r = r[np.isfinite(r)]
    s = np.asarray(selected, float)
    thr = np.quantile(r, 1 - q) if upper else np.quantile(r, q)
    return ((s > thr) if upper else (s < thr)).astype(float) - q


def conditional_pit(value: np.ndarray, window: np.ndarray, real_value: np.ndarray, real_window: np.ndarray,
                    edges: np.ndarray) -> np.ndarray:
    """PIT of each value under the empirical real distribution of its window-length bin (bins by `edges`)."""
    b = np.digitize(np.asarray(window, float), edges)
    rb = np.digitize(np.asarray(real_window, float), edges)
    rv = np.asarray(real_value, float)
    out = np.full(len(b), np.nan)
    for k in np.unique(b):
        ref = np.sort(rv[rb == k])
        if len(ref):
            i = b == k
            out[i] = np.searchsorted(ref, np.asarray(value, float)[i], side="right") / len(ref)
    return out


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def k1_gap(succ: np.ndarray, p_ref: np.ndarray, p_chosen: np.ndarray, clusters: np.ndarray
           ) -> tuple[float, float, float, float]:
    """K1*: succ ~ a + c1 logit P_ref + c2 (logit P_chosen - logit P_ref); c2, its CR2 t interval and one-sided p."""
    import where_v2 as V2
    X = np.column_stack([np.ones(len(succ)), logit(p_ref), logit(p_chosen) - logit(p_ref)])
    b, V = V2.logistic_cr2(X, np.asarray(succ, float), clusters)
    df = len(np.unique(clusters)) - 1
    se = float(np.sqrt(V[2, 2]))
    h = float(stats.t.ppf(0.975, df)) * se
    return float(b[2]), float(b[2] - h), float(b[2] + h), one_sided_p(float(b[2]), se, df)


def _truncation(y: np.ndarray, S: np.ndarray, j: int) -> tuple[float, float]:
    """Interval [lo, hi] of Y_j implied by the selection event {Y_j >= Y_k for all k} given Z = Y - c Y_j."""
    c = S[:, j] / S[j, j]
    z = y - c * y[j]
    lo, hi = -np.inf, np.inf
    for k in range(len(y)):
        if k == j:
            continue
        a = 1 - c[k]
        if a > 1e-12:
            lo = max(lo, z[k] / a)
        elif a < -1e-12:
            hi = min(hi, z[k] / a)
    return lo, hi


def _tn_cdf(x: float, mu: float, sd: float, lo: float, hi: float) -> float:
    a, b = (lo - mu) / sd, (hi - mu) / sd
    den = stats.norm.cdf(b) - stats.norm.cdf(a)
    if den <= 1e-300:
        return float(x >= mu)
    return float(np.clip((stats.norm.cdf((x - mu) / sd) - stats.norm.cdf(a)) / den, 0.0, 1.0))


def _invert(target: float, y: float, sd: float, lo: float, hi: float) -> float:
    """theta with P_theta(Y <= y | Y in [lo, hi]) = target (decreasing in theta), by bisection."""
    a, b = y - 50 * sd, y + 50 * sd
    for _ in range(200):
        mid = (a + b) / 2
        if _tn_cdf(y, mid, sd, lo, hi) > target:
            a = mid
        else:
            b = mid
    return (a + b) / 2


def akm_projection_c(S: np.ndarray, beta: float, sims: int, seed: int, max_floats: int) -> float:
    """(1 - beta) quantile of max_k |xi_k| / sigma_k, xi ~ N(0, S) (rank-deficient S allowed). The draws are made in
    chunks of at most max_floats numbers (same stream as one draw), so memory is O(K^2 + max_floats), not O(sims K)."""
    w, Q = np.linalg.eigh((S + S.T) / 2)
    A = np.sqrt(np.clip(w, 0, None)) * Q
    sd = np.sqrt(np.clip(np.diag(S), 1e-300, None))
    rng = np.random.default_rng(seed)
    step = max(1, int(max_floats) // len(w))
    mx = np.empty(sims)
    for s in range(0, sims, step):
        z = rng.standard_normal((min(step, sims - s), len(w)))
        mx[s:s + len(z)] = np.max(np.abs(z @ A.T) / sd, axis=1)
    return float(np.quantile(mx, 1 - beta))


def akm_winner(y: np.ndarray, S: np.ndarray, alpha: float, beta_share: float, sims: int, seed: int,
               max_floats: int) -> dict[str, float]:
    """Inference on theta of the winner j = argmax y: conditional median-unbiased estimate, conditional lower bound
    (level 1 - alpha) and the hybrid lower bound (projection at beta = beta_share alpha, conditional at
    (alpha - beta) / (1 - beta) given both events), as in Andrews, Kitagawa and McCloskey (2024)."""
    y, S = np.asarray(y, float), np.asarray(S, float)
    j = int(np.argmax(y))
    sd = float(np.sqrt(S[j, j]))
    lo, hi = _truncation(y, S, j)
    med = _invert(0.5, y[j], sd, lo, hi)
    cond_lb = _invert(1 - alpha, y[j], sd, lo, hi)
    beta = beta_share * alpha
    c = akm_projection_c(S, beta, sims, seed, max_floats)
    proj_lb = y[j] - c * sd
    a2 = (alpha - beta) / (1 - beta)
    a, b = y[j] - 50 * sd, y[j] + 50 * sd
    for _ in range(200):
        mid = (a + b) / 2
        lo2, hi2 = max(lo, mid - c * sd), min(hi, mid + c * sd)
        if _tn_cdf(y[j], mid, sd, lo2, hi2) > 1 - a2:
            a = mid
        else:
            b = mid
    hyb_lb = max((a + b) / 2, proj_lb)
    return dict(winner=j, estimate=float(y[j]), median_unbiased=med, cond_lb=cond_lb, proj_lb=proj_lb, hybrid_lb=hyb_lb)
