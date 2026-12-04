"""WHEN + WHERE v3 verdict rows K1b-A1, W4b, K3-tail-hold, NW and N1 (GATE_when_where_v3.md draft 3, section 4b) and
the proof that a re-freeze after phase A changes no scoring file. Pure helpers (numpy, scipy, git): no phase A stage
imports this module.
"""
import ast
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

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
                  choice: np.ndarray, draws: int, rng: np.random.Generator) -> tuple[float, float]:
    """K1b-A1 on one exhaustive possession, truth = the point values ev (replicate b0). The agent plays option j with
    probability proportional to exp(lam ev_j) over the options of the mask `choice`; the true R of a choice is
    max(ev) - ev_j, its estimate the R of the LCB reference (L_pair from the B replicates E relative to j, levels
    level_of(j)). Returns the means of the estimate and of the truth over `draws` seeded choices."""
    ev = np.asarray(ev, float)
    idx = np.flatnonzero(choice)
    z = lam * (ev[idx] - ev[idx].max())
    p = np.exp(z - logsumexp(z))
    js = idx[rng.choice(len(idx), size=draws, p=p)]
    est = [X.decomposition(X.set_refs(L.paired_lcb(E, int(j), alpha), level_of(int(j))))["R"] for j in js]
    return float(np.mean(est)), float(np.mean(ev.max() - ev[js]))


def k1b_a1(est: np.ndarray, true: np.ndarray, clusters: np.ndarray) -> dict:
    """Pass iff the lower bound of the mean estimated R is > 0 (the reference finds a real gain) AND the upper bound of
    mean(estimate - true R) is >= 0 (it does not absorb it), both CR2 t(G - 1)."""
    est, true = np.asarray(est, float), np.asarray(true, float)
    m, lo, hi = cr2_interval(est, clusters)
    d, dlo, dhi = cr2_interval(est - true, clusters)
    return dict(mean=m, ci=[lo, hi], true_mean=float(true.mean()), est_minus_true=d, est_minus_true_ci=[dlo, dhi],
                n=len(est), pass_=bool(lo > 0 and dhi >= 0))


def randomized_pit(value: np.ndarray, real: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """PIT of each value under the empirical distribution of real, uniform inside the jump at a tie (hold times are
    whole frames), so that a value drawn from the real distribution has an exactly uniform PIT."""
    r = np.sort(np.asarray(real, float)[np.isfinite(np.asarray(real, float))])
    v = np.asarray(value, float)
    lo = np.searchsorted(r, v, side="left") / len(r)
    hi = np.searchsorted(r, v, side="right") / len(r)
    return lo + rng.uniform(size=len(v)) * (hi - lo)


def hold_tail(selected: np.ndarray, real: np.ndarray, clusters: np.ndarray, q: float, side: str,
              rng: np.random.Generator) -> dict:
    """K3-tail-hold: per possession 1 if the PIT of the hold time of o*_F under the real release holds lies in the
    q tail of `side`, minus q; pass iff the lower bound of its mean is <= 0 (no excess beyond the real tail)."""
    u = randomized_pit(selected, real, rng)
    x = ((u < q) if side == "lower" else (u > 1 - q)).astype(float) - q
    m, lo, hi = cr2_interval(x, clusters)
    return dict(side=side, q=q, share=m + q, excess=m, ci=[lo, hi], n=len(x), pass_=bool(lo <= 0))


def support_bounds(rows: pd.DataFrame, cols: Sequence[str], q: tuple[float, float]) -> dict[str, dict[str, float]]:
    """Per-feature (q_lo, q_hi) quantiles of the f inputs at real releases."""
    return dict(lo={c: float(rows[c].quantile(q[0])) for c in cols}, hi={c: float(rows[c].quantile(q[1])) for c in cols})


def out_of_support(rows: pd.DataFrame, bounds: dict[str, dict[str, float]]) -> np.ndarray:
    cols = list(bounds["lo"])
    f = rows[cols].to_numpy(float)
    lo, hi = np.array([bounds["lo"][c] for c in cols]), np.array([bounds["hi"][c] for c in cols])
    return ((f < lo) | (f > hi)).any(axis=1)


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


def inside_own_ci(full: np.ndarray, reduced: np.ndarray, clusters: np.ndarray) -> dict:
    """W4b: the mean without the out-of-support frames must lie inside the CR2 interval of the mean with them."""
    m, lo, hi = cr2_interval(full, clusters)
    r = float(np.mean(reduced))
    return dict(mean=m, ci=[lo, hi], without=r, pass_=bool(lo <= r <= hi))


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


def additions_only(old_src: str, new_src: str) -> list[str]:
    """Problems unless new_src is old_src with new top-level `NAME = Param(<literals>)` statements inserted: every old
    statement kept, unchanged and in order; no old name assigned again."""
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
        names |= a or set()
    if i < len(od):
        probs.append(f"statement at line {old[i].lineno} of the phase A commit changed, moved or removed")
    return probs


def scoring_diff_problems(repo: Path, old: str, new: str, free: Sequence[str], additive: Sequence[str]) -> list[str]:
    """Why the commit `new` could change what phase A computed at `old` (empty = it cannot): every changed file must be
    in `free`, under tests/ or a *.md file, or in `additive` with additions_only."""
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
            probs += [f"{f}: {p}" for p in additions_only(*src)]
            continue
        probs.append(f"{f}: outside the re-freeze allowlist")
    return probs
