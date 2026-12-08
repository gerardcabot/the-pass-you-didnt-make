"""WHEN + WHERE v3 verdict rows K1b-A1, W4b, K3-tail-hold, NW and N1 (GATE_when_where_v3.md draft 3, section 4b), the
AKM reference of section 4d with its verdict-commit rules, and the proof that a re-freeze after phase A changes no
scoring file. Pure helpers (numpy, scipy, git): no phase A stage imports this module.
"""
import ast
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import log_ndtr, logsumexp

import lcb as L
import ww3 as X


def cr2_interval(x: np.ndarray, clusters: np.ndarray) -> tuple[float, float, float]:
    """Mean and its 95 % CR2 (Bell-McCaffrey) interval with t(G - 1)."""
    m, se, df = L.cr2_t(np.asarray(x, float), np.asarray(clusters))
    h = float(stats.t.ppf(0.975, df)) * se
    return m, m - h, m + h


def _boltzmann_terms(sets: list[tuple[np.ndarray, int]], lam: float) -> tuple[float, float, float]:
    ll = g = h = 0.0
    for e, j in sets:
        z = lam * e
        lse = float(logsumexp(z))
        p = np.exp(z - lse)
        m = float(p @ e)
        ll += float(z[j]) - lse
        g += float(e[j]) - m
        h -= float(p @ (e - m) ** 2)
    return ll, g, h


def boltzmann_lambda(sets: Sequence[tuple[np.ndarray, int]], iters: int = 100, tol: float = 1e-10) -> dict:
    """Maximum-likelihood lambda of P(choice = j) proportional to exp(lambda ev_j) over each choice set (ev of its
    options, index of the played one): Newton steps with step halving on the concave log-likelihood."""
    s = [(np.asarray(e, float) - float(np.max(e)), int(j)) for e, j in sets if len(e) > 1]
    if not s:
        return dict(lam=np.nan, se=np.nan, loglik=np.nan, n=0, converged=False)
    lam = 0.0
    ll, g, h = _boltzmann_terms(s, lam)
    converged = False
    for _ in range(iters):
        if h >= 0:
            break
        step, t = -g / h, 1.0
        while True:
            new = lam + t * step
            ll2, g2, h2 = _boltzmann_terms(s, new)
            if ll2 >= ll - 1e-12 or t < 1e-8:
                break
            t /= 2
        moved = abs(new - lam)
        lam, ll, g, h = new, ll2, g2, h2
        if moved < tol * (1 + abs(lam)):
            converged = True
            break
    return dict(lam=float(lam), se=float(1 / np.sqrt(-h)) if h < 0 else np.nan, loglik=float(ll), n=len(s),
                converged=converged)


def a1_possession(E: np.ndarray, ev: np.ndarray, level_of: Callable[[int], np.ndarray], alpha: float, lam: float,
                  draws: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """K1b-A1 on one exhaustive possession, truth = the point values ev (replicate b0). The agent plays option j of
    the full space-time product with probability proportional to exp(lam ev_j); the true R of a choice is
    max(ev) - ev_j, its estimate the R of the LCB reference (L_pair from the B replicates E relative to j, levels
    level_of(j)). Returns the estimate and the truth of each of `draws` seeded choices."""
    ev = np.asarray(ev, float)
    js = boltzmann_draws(ev, lam, draws, rng)
    est = [X.decomposition(X.set_refs(L.paired_lcb(E, int(j), alpha), level_of(int(j))))["R"] for j in js]
    return np.array(est, float), ev.max() - ev[js]


def boltzmann_draws(ev: np.ndarray, lam: float, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Options played by the EV-tilted agent: P(j) proportional to exp(lam ev_j), `draws` seeded choices."""
    ev = np.asarray(ev, float)
    z = lam * (ev - ev.max())
    return rng.choice(len(ev), size=draws, p=np.exp(z - logsumexp(z)))


def ols_slope_cr2(x: np.ndarray, y: np.ndarray, clusters: np.ndarray) -> tuple[float, float, float]:
    """Slope of y ~ a + b x by least squares with its 95 % CR2 interval, t(G - 1)."""
    import where_v2 as V2
    Xd = np.column_stack([np.ones(len(x)), np.asarray(x, float)])
    y = np.asarray(y, float)
    b = np.linalg.lstsq(Xd, y, rcond=None)[0]
    se = float(np.sqrt(V2.cr2_vcov(Xd, y - Xd @ b, clusters)[1, 1]))
    h = float(stats.t.ppf(0.975, len(np.unique(clusters)) - 1)) * se
    return float(b[1]), float(b[1] - h), float(b[1] + h)


def k1b_a1(est: np.ndarray, true: np.ndarray, clusters: np.ndarray) -> dict:
    """Discrimination of the reference on the synthetic draws: pass iff the CR2 lower bound of the slope of estimated
    on true R is > 0. The bias mean(estimate - true R) and its CR2 interval are reported, not gating (the reference is
    a lower confidence bound, below the truth by design)."""
    est, true, cl = np.asarray(est, float), np.asarray(true, float), np.asarray(clusters)
    s, slo, shi = ols_slope_cr2(true, est, cl)
    d, dlo, dhi = cr2_interval(est - true, cl)
    return dict(slope=s, slope_ci=[slo, shi], mean=float(est.mean()), true_mean=float(true.mean()), bias=d,
                bias_ci=[dlo, dhi], n=len(est), pass_=bool(slo > 0))


def randomized_pit(value: np.ndarray, real: np.ndarray, v: np.ndarray) -> np.ndarray:
    """PIT of each value under the empirical distribution of real, at the position v (uniform on [0, 1]) inside the
    jump at a tie (hold times are whole frames), so that a value drawn from the real distribution has an exactly
    uniform PIT."""
    r = np.sort(np.asarray(real, float)[np.isfinite(np.asarray(real, float))])
    x = np.asarray(value, float)
    lo = np.searchsorted(r, x, side="left") / len(r)
    hi = np.searchsorted(r, x, side="right") / len(r)
    return lo + np.asarray(v, float) * (hi - lo)


def hold_tail(selected: np.ndarray, own: np.ndarray, real: np.ndarray, clusters: np.ndarray, q: float, side: str,
              rng: np.random.Generator) -> dict:
    """K3-tail-hold, paired per possession: d = 1{PIT(hold of o*_F) in the q tail of `side`} - 1{PIT(own real hold) in
    it}, both PITs under the pool's real release holds with one shared tie position, so d = 0 when o*_F is at the real
    release. Pass iff the CR2 lower bound of mean d is <= 0: o*_F does not fall in the tail more often than the real
    releases of the same possessions. The upper tail is vacuous (hold of o*_F <= own hold) and only reported."""
    v = rng.uniform(size=len(np.asarray(selected)))
    us, uo = randomized_pit(selected, real, v), randomized_pit(own, real, v)
    ts = (us < q) if side == "lower" else (us > 1 - q)
    to = (uo < q) if side == "lower" else (uo > 1 - q)
    m, lo, hi = cr2_interval(ts.astype(float) - to.astype(float), clusters)
    return dict(side=side, q=q, share_selected=float(ts.mean()), share_real=float(to.mean()), diff=m, ci=[lo, hi],
                n=len(ts), pass_=bool(lo <= 0))


def support_bounds(rows: pd.DataFrame, cols: Sequence[str], q: tuple[float, float]) -> dict[str, dict[str, float]]:
    """Per-feature (q_lo, q_hi) quantiles of the f inputs at real releases."""
    return dict(lo={c: float(rows[c].quantile(q[0])) for c in cols}, hi={c: float(rows[c].quantile(q[1])) for c in cols})


def out_of_support(rows: pd.DataFrame, bounds: dict[str, dict[str, float]]) -> np.ndarray:
    """Rows with a feature outside the support or missing (NaN counts as out: the pool support is learned on complete
    rows only)."""
    cols = list(bounds["lo"])
    f = rows[cols].to_numpy(float)
    lo, hi = np.array([bounds["lo"][c] for c in cols]), np.array([bounds["hi"][c] for c in cols])
    return (np.isnan(f) | (f < lo) | (f > hi)).any(axis=1)


def without(arr: dict, drop: np.ndarray, alpha: float, delta: float) -> tuple[dict[str, float], bool]:
    """Decomposition of a possession without the options of `drop` (W4b: frames whose f inputs are out of support),
    from its scored rows, and whether that is exact: no unscored kept option has a bound gap + delta that reaches the
    reduced Ref of its smallest set."""
    sc = np.asarray(arr["scored"], bool)
    keep = ~np.asarray(drop, bool)
    idx = np.flatnonzero(sc)
    ch = int(np.flatnonzero(idx == int(arr["chosen"]))[0])
    lv = X.levels(np.asarray(arr["kind"]) == "aim", np.asarray(arr["frame"]), int(arr["release"]))
    Lp = L.paired_lcb(np.asarray(arr["E"], float), ch, alpha)
    ks = keep[sc]
    refs = X.set_refs(Lp[ks], lv[sc][ks])
    ev = np.asarray(arr["ev_v2"], float)
    un = ~sc & keep
    exact = not bool(X.needs_scoring(ev[un] - ev[int(arr["chosen"])], lv[un], refs, delta).any())
    return X.decomposition(refs), exact


def not_below_own_ci(full: np.ndarray, reduced: np.ndarray, clusters: np.ndarray) -> dict:
    """W4b on the possessions whose reduced decomposition is exact: dropping options never raises a Ref, so the reduced
    R_T is <= R_T per possession and the test is one-sided: pass iff mean reduced R_T >= the CR2 lower bound of mean
    R_T."""
    m, lo, hi = cr2_interval(full, clusters)
    r = float(np.mean(reduced))
    return dict(mean=m, ci=[lo, hi], without=r, pass_=bool(r >= lo))


def paired(main: dict, rerun: dict) -> tuple[np.ndarray, np.ndarray, list]:
    """NW / N1: for the possessions in both runs (key -> (argmax id, R)), whether the argmax is the same option and
    R(re-run) - R(main); the keys of only one run are returned to be reported."""
    both = sorted(set(main) & set(rerun))
    same = np.array([main[k][0] == rerun[k][0] for k in both], bool)
    d = np.array([rerun[k][1] - main[k][1] for k in both], float)
    return same, d, sorted(set(main) ^ set(rerun))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def _assigned(node: ast.stmt) -> set[str] | None:
    if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
        return {t.id for t in node.targets}
    return None


def _literal_param(node: ast.stmt) -> bool:
    v = getattr(node, "value", None)
    if not (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "Param"):
        return False
    try:
        for a in list(v.args) + [k.value for k in v.keywords]:
            ast.literal_eval(a)
    except (ValueError, TypeError, SyntaxError):
        return False
    return True


def additions_only(old_src: str, new_src: str, prefix: str = "") -> list[str]:
    """Problems unless new_src is old_src with new top-level `NAME = Param(<literals>)` statements inserted: every old
    statement kept, unchanged and in order; no old name assigned again; every new name starts with prefix."""
    old, new = ast.parse(old_src).body, ast.parse(new_src).body
    od = [ast.dump(n) for n in old]
    names = set().union(*[_assigned(n) or set() for n in old])
    probs, i = [], 0
    for n in new:
        if i < len(od) and ast.dump(n) == od[i]:
            i += 1
            continue
        a = _assigned(n)
        if a is None or not _literal_param(n):
            probs.append(f"line {n.lineno}: new statement is not NAME = Param(<literals>)")
        elif a & names:
            probs.append(f"line {n.lineno}: assigns again {sorted(a & names)}")
        elif any(not x.startswith(prefix) for x in a):
            probs.append(f"line {n.lineno}: new parameter {sorted(a)} not named {prefix}*")
        names |= a or set()
    if i < len(od):
        probs.append(f"statement at line {old[i].lineno} of the phase A commit changed, moved or removed")
    return probs


def scoring_diff_problems(repo: Path, old: str, new: str, free: Sequence[str], additive: Sequence[str],
                          prefix: str = "") -> list[str]:
    """Why the commit `new` could change what phase A computed at `old` (empty = it cannot): every changed file must be
    in `free`, under tests/ or a *.md file, or in `additive` with additions_only (new names starting with prefix)."""
    probs = []
    for f in _git(repo, "diff", "--no-renames", "--name-only", f"{old}..{new}").split():
        if f in free or f.startswith("tests/") or f.endswith(".md"):
            continue
        if f in additive:
            try:
                src = [_git(repo, "show", f"{c}:{f}") for c in (old, new)]
            except subprocess.CalledProcessError:
                probs.append(f"{f}: added or removed")
                continue
            probs += [f"{f}: {p}" for p in additions_only(*src, prefix=prefix)]
            continue
        probs.append(f"{f}: outside the re-freeze allowlist")
    return probs


CHAINS = {"C": ("C",), "CW": ("C", "CW"), "CT": ("C", "CT"), "F": ("C", "CW", "CT", "F")}
VERDICT_FREE = ("pipeline/ww3_verdict.py", "pipeline/lib/ww3_checks.py")
VERDICT_ADDITIVE = ("src/analytics_cup/params.py",)
VERDICT_PREFIX = "WW3_AKM_"
VERDICT_MARKER = "VERDICT_APPROVED.txt"


@dataclass(frozen=True)
class AkmSettings:
    alpha: float
    beta_share: float
    trunc_tol: float
    iters: int
    tie_tol: float
    median_bracket_sd: float

    @property
    def beta(self) -> float:
        return self.beta_share * self.alpha

    @property
    def conditional_level(self) -> float:
        return (self.alpha - self.beta) / (1 - self.beta)

    def bonferroni_c(self, k: int) -> float:
        """Projection constant z(1 - beta / (2 K)) (GATE 4d step 4)."""
        return float(stats.norm.isf(self.beta / (2 * k)))


def _log_ndtr_diff(a: float, b: float) -> float:
    """log(Phi(b) - Phi(a)) for a < b, computed in the tail where it does not cancel."""
    if a > 0:
        a, b = -b, -a
    la, lb = float(log_ndtr(a)), float(log_ndtr(b))
    return lb + float(np.log1p(-np.exp(la - lb)))


def truncated_cdf(x: float, mu: float, sd: float, lo: float, hi: float) -> float:
    """P(Y <= x) for Y ~ N(mu, sd^2) truncated to [lo, hi]."""
    a, b, z = (lo - mu) / sd, (hi - mu) / sd, (x - mu) / sd
    if z >= b:
        return 1.0
    if z <= a:
        return 0.0
    return float(np.clip(np.exp(_log_ndtr_diff(a, z) - _log_ndtr_diff(a, b)), 0.0, 1.0))


def hybrid_lower(g: float, sd: float, lo: float, hi: float, c: float, level: float, iters: int) -> float:
    """Hybrid lower bound of Andrews, Kitagawa and McCloskey (2024): theta whose truncated cdf at g on
    [max(lo, theta - c sd), min(hi, theta + c sd)] is 1 - level, then the maximum with the projection bound g - c sd.
    The root lies in [g - c sd, g + c sd] (cdf 1 at the left end, 0 at the right end)."""
    a, b = g - c * sd, g + c * sd
    for _ in range(iters):
        mid = (a + b) / 2
        if truncated_cdf(g, mid, sd, max(lo, mid - c * sd), min(hi, mid + c * sd)) > 1 - level:
            a = mid
        else:
            b = mid
    return max((a + b) / 2, g - c * sd)


def median_unbiased(g: float, sd: float, lo: float, hi: float, bracket_sd: float, iters: int) -> float:
    """Conditional median-unbiased estimate of the winner's mean (Andrews, Kitagawa and McCloskey 2024): theta whose
    truncated cdf at g on [lo, hi] is 0.5, by bisection on g +- bracket_sd sd."""
    a, b = g - bracket_sd * sd, g + bracket_sd * sd
    for _ in range(iters):
        mid = (a + b) / 2
        if truncated_cdf(g, mid, sd, lo, hi) > 0.5:
            a = mid
        else:
            b = mid
    return (a + b) / 2


def akm_truncation(g: float, gaps: np.ndarray, cov_with_j: np.ndarray, var_j: float, tol: float
                   ) -> tuple[float, float]:
    """[lo, hi] of the winner's estimate implied by {g >= gap_k for every other option k} given
    Z_k = gap_k - (Sigma_kj / Sigma_jj) g."""
    c = np.asarray(cov_with_j, float) / var_j
    z = np.asarray(gaps, float) - c * g
    a = 1 - c
    up, dn = a > tol, a < -tol
    lo = float(np.max(z[up] / a[up])) if up.any() else -np.inf
    hi = float(np.min(z[dn] / a[dn])) if dn.any() else np.inf
    return lo, hi


def akm_set(gap: np.ndarray, scored: np.ndarray, Dc: np.ndarray, member: np.ndarray, chosen: int,
            s: AkmSettings) -> dict:
    """Ref_AKM of one set (GATE 4d steps 1-6). gap: point gap of every option to the comparator; scored: options with
    replicates; Dc: replicate differences to the comparator of the scored rows (in order), centred per row. The
    comparator is not a candidate; the winner is the first largest gap; K counts every candidate with a point gap
    (scored or not); the truncation uses the scored candidates only. A winner tied with the upper truncation bound
    (hi - g <= tie_tol) uses the projection bound (tie True; its conditional law is degenerate). median: the
    conditional median-unbiased estimate (reported; NaN on a tie with either truncation bound, tie_lo flags the
    lower one, where the hybrid already equals the projection bound; g when sigma = 0). A = NaN when the winner has a positive gap but no
    replicates (winner_scored False)."""
    gap = np.asarray(gap, float)
    cand = np.asarray(member, bool) & np.isfinite(gap)
    cand[chosen] = False
    out = dict(A=0.0, winner=-1, K=int(cand.sum()), g=np.nan, sigma=np.nan, lo=np.nan, hi=np.nan, c=np.nan,
               proj=np.nan, hybrid=np.nan, median=np.nan, winner_scored=True, bounds=False, tie=False, tie_lo=False)
    if not out["K"]:
        return out
    j = int(np.flatnonzero(cand)[np.argmax(gap[cand])])
    out.update(winner=j, g=float(gap[j]))
    if gap[j] <= 0:
        return out
    sc = np.asarray(scored, bool)
    if not sc[j]:
        out.update(A=np.nan, winner_scored=False)
        return out
    row = np.cumsum(sc) - 1
    dj = Dc[row[j]]
    if np.ptp(dj) == 0:
        out.update(A=float(gap[j]), sigma=0.0, median=float(gap[j]))
        return out
    n_b = Dc.shape[1]
    others = cand & sc
    others[j] = False
    var_j = float(dj @ dj) / (n_b - 1)
    lo, hi = akm_truncation(float(gap[j]), gap[others], Dc[row[others]] @ dj / (n_b - 1), var_j, s.trunc_tol)
    g, sd, c = float(gap[j]), float(np.sqrt(var_j)), s.bonferroni_c(out["K"])
    tie, tie_lo = hi - g <= s.tie_tol, g - lo <= s.tie_tol
    hyb = g - c * sd if tie else hybrid_lower(g, sd, lo, hi, c, s.conditional_level, s.iters)
    med = np.nan if tie or tie_lo else median_unbiased(g, sd, lo, hi, s.median_bracket_sd, s.iters)
    out.update(A=max(0.0, hyb), sigma=sd, lo=lo, hi=hi, c=c, proj=g - c * sd, hybrid=hyb, median=med, bounds=True,
               tie=bool(tie), tie_lo=bool(tie_lo))
    return out


def akm_refs(gap: np.ndarray, scored: np.ndarray, D: np.ndarray, level: np.ndarray, chosen: int, s: AkmSettings
             ) -> dict:
    """Ref_AKM of the four nested sets, the monotone chains of step 7 (running maximum, one total for both orders),
    the decomposition and the selected option o* of each set (step 8: the winner of the first set of the chain whose
    bound attains the Ref, the comparator when the Ref is 0). ok is False when a winner was not scored; its sets are
    listed in `unscored` and every value is NaN."""
    D = np.asarray(D, float)
    Dc = D - D.mean(axis=1, keepdims=True)
    lv = np.asarray(level)
    per = {k: akm_set(gap, scored, Dc, np.isin(lv, X.MEMBERS[k]), chosen, s) for k in X.MEMBERS}
    unscored = [k for k, v in per.items() if not v["winner_scored"]]
    if unscored:
        nan = {k: np.nan for k in ("R", "R_C", "R_W", "R_T", "R_W_sf", "R_T_sf", "R_W_tf", "R_T_tf")}
        return dict(nan, ok=False, unscored=unscored, sets=per, refs={k: np.nan for k in CHAINS},
                    **{f"j_{k}": -1 for k in CHAINS}, **{f"changed_{k}": False for k in CHAINS})
    A = {k: v["A"] for k, v in per.items()}
    refs = {k: max(A[t] for t in chain) for k, chain in CHAINS.items()}
    out = dict(X.decomposition(refs), ok=True, unscored=[], sets=per, refs=refs)
    for k, chain in CHAINS.items():
        out[f"j_{k}"] = int(chosen) if refs[k] <= 0 else per[next(t for t in chain if A[t] == refs[k])]["winner"]
        out[f"changed_{k}"] = bool(refs[k] != A[k])
    return out


def akm_stats(arr: dict, s: AkmSettings) -> dict:
    """AKM decomposition of one assembled possession (estimate = point gap b0, covariance over b1..bB of the scored
    rows), for the chosen option and, when scored, the W2 placebo release (R_T_placebo)."""
    sc = np.asarray(arr["scored"], bool)
    E = np.asarray(arr["E"], float)
    ev = np.asarray(arr["ev_v2"], float)
    row = np.cumsum(sc) - 1
    aim = np.asarray(arr["kind"]) == "aim"

    def at(comp: int, frame: int) -> dict:
        return akm_refs(ev - ev[comp], sc, E - E[row[comp]], X.levels(aim, arr["frame"], frame), comp, s)

    out = at(int(arr["chosen"]), int(arr["release"]))
    pl = int(arr["placebo"])
    if pl >= 0 and sc[pl]:
        p = at(pl, int(arr["placebo_frame"]))
        out.update(R_T_placebo=p["R_T"], placebo_unscored=p["unscored"])
    return out


def akm_replicate(E: np.ndarray, chosen: int, level: np.ndarray, truth: int | None, s: AkmSettings) -> dict:
    """AKM decomposition when the truth is a replicate (GATE 4d step 9): the estimate is the first column that is not
    the truth, the covariance is over the remaining columns; truth None when it is not a column of E (K1b-A1: b0)."""
    E = np.asarray(E, float)
    cols = [c for c in range(E.shape[1]) if c != truth]
    est, rest = cols[0], cols[1:]
    return akm_refs(E[:, est] - E[chosen, est], np.ones(len(E), bool), E[:, rest] - E[chosen, rest], level, chosen, s)


def akm_perfect_agent(E: np.ndarray, level_of: Callable[[int], np.ndarray], s: AkmSettings) -> dict:
    """K1b-A0 / null of H_T and H_W under AKM: the agent plays the best option of the held-out column 0; estimate
    column 1, covariance over columns 2.."""
    j = int(np.argmax(np.asarray(E, float)[:, 0]))
    return akm_replicate(E, j, level_of(j), 0, s)


def akm_a1_possession(E: np.ndarray, ev: np.ndarray, level_of: Callable[[int], np.ndarray], s: AkmSettings, lam: float,
                      draws: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """K1b-A1 under AKM: the same seeded Boltzmann choices as a1_possession; truth b0 (ev), estimate b1 (column 0 of
    E), covariance over b2..bB."""
    ev = np.asarray(ev, float)
    js = boltzmann_draws(ev, lam, draws, rng)
    est = [akm_replicate(E, int(j), level_of(int(j)), None, s)["R"] for j in js]
    return np.array(est, float), ev.max() - ev[js]


def akm_simulated_c(D: np.ndarray, members: dict[str, np.ndarray], beta: float, sims: int, rng: np.random.Generator,
                    max_floats: int) -> dict[str, float]:
    """Reported only (GATE 4d step 4): per set, the (1 - beta) quantile of max_k |xi_k| / sigma_k over its rows of D
    with non-zero variance, xi ~ N(0, the covariance over the replicate columns of D); members are masks over the rows
    of D. Draws in chunks of at most max_floats numbers."""
    D = np.asarray(D, float)
    ok = np.ptp(D, axis=1) > 0
    n_b = D.shape[1]
    Dc = D[ok] - D[ok].mean(axis=1, keepdims=True)
    Z = Dc / np.sqrt((Dc ** 2).sum(axis=1, keepdims=True))
    mem = {k: np.asarray(m, bool)[ok] for k, m in members.items()}
    mem = {k: m for k, m in mem.items() if m.any()}
    mx = {k: np.empty(sims) for k in mem}
    step = max(1, int(max_floats) // max(len(Z), 1))
    for s0 in range(0, sims, step):
        r = np.abs(Z @ rng.standard_normal((n_b, min(step, sims - s0))))
        for k, m in mem.items():
            mx[k][s0:s0 + r.shape[1]] = np.max(r, axis=0, where=m[:, None], initial=0.0)
    return {k: float(np.quantile(v, 1 - beta)) for k, v in mx.items()}


def akm_without(arr: dict, drop: np.ndarray, s: AkmSettings) -> dict:
    """W4b under AKM: the AKM decomposition of the possession without the options of `drop` (same rule, same scored
    rows); ok is False when a reduced-set winner was not scored."""
    keep = ~np.asarray(drop, bool)
    sc = np.asarray(arr["scored"], bool)
    E = np.asarray(arr["E"], float)
    ev = np.asarray(arr["ev_v2"], float)
    ch = int(arr["chosen"])
    if not keep[ch]:
        raise ValueError("the chosen option cannot be dropped")
    lv = X.levels(np.asarray(arr["kind"]) == "aim", arr["frame"], int(arr["release"]))
    D = (E - E[int(np.cumsum(sc)[ch]) - 1])[keep[sc]]
    return akm_refs((ev - ev[ch])[keep], sc[keep], D, lv[keep], int(np.cumsum(keep)[ch]) - 1, s)


def verdict_commit_problems(repo: Path, frozen_commit: str, marker: Path, free: Sequence[str], additive: Sequence[str],
                            prefix: str) -> list[str]:
    """Why the verdict must refuse to run (GATE 4d, empty = it may run): the working tree is not clean, the approval
    marker `verdict_commit=<sha>` is missing or names another commit than HEAD, or the diff from the frozen commit to
    HEAD touches a file outside the allowlist (free, tests/, *.md, new `prefix*` parameters of `additive`)."""
    probs = []
    if _git(repo, "status", "--porcelain").strip():
        probs.append(f"{repo}: working tree not clean")
    head = _git(repo, "rev-parse", "HEAD").strip()
    if not Path(marker).exists():
        probs.append(f"missing {marker} (one line verdict_commit=<sha>, written after the review of the verdict code)")
    else:
        kv = dict(x.split("=", 1) for x in Path(marker).read_text(encoding="utf-8").split() if "=" in x)
        if kv.get("verdict_commit") != head:
            probs.append(f"HEAD {head} is not the approved verdict commit {kv.get('verdict_commit')}")
    try:
        probs += scoring_diff_problems(repo, frozen_commit, head, free, additive, prefix)
    except subprocess.CalledProcessError as e:
        probs.append(f"cannot diff the frozen commit {frozen_commit}..HEAD: {e.stderr.strip()}")
    return probs
