"""WHEN + WHERE v3 phases A / B (GATE_when_where_v3.md draft 3): pure helpers, no pipeline import.

Exact pruning of the decomposition. The four nested reference sets of a possession are C (teammates at the release
frame), CW (C + aims at the release frame), CT (C + teammates at earlier frames) and F (every option). An option of
level C / W / T / X belongs first to C / CW / CT / F. With the bound L_pair(o) <= gap(o) + delta, an option that is
not scored cannot change Ref of any set that holds it when gap(o) + delta < Ref of its smallest set computed on the
scored options: every Ref (and so the decomposition) is exact. Round 1 scores the C options, the comparators and the
options with the largest gaps; round 2 scores every option that fails the bound against the round-1 Refs.
"""
import hashlib
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

import lcb as L

SMALLEST = {"C": "C", "W": "CW", "T": "CT", "X": "F"}
MEMBERS = {"C": ("C",), "CW": ("C", "W"), "CT": ("C", "T"), "F": ("C", "W", "T", "X")}


def levels(is_aim: np.ndarray, frame: np.ndarray, release: int) -> np.ndarray:
    """Level of every option relative to a release frame: C / W at it, T / X before it (teammate / aim)."""
    at = np.asarray(frame) == int(release)
    aim = np.asarray(is_aim, bool)
    return np.where(at, np.where(aim, "W", "C"), np.where(aim, "X", "T"))


def set_refs(Lp: np.ndarray, level: np.ndarray) -> dict[str, float]:
    """Ref of each nested set over the options given (bounds Lp, levels); -inf for a set with no option."""
    Lp, lv = np.asarray(Lp, float), np.asarray(level)
    out = {}
    for s, mem in MEMBERS.items():
        m = np.isin(lv, mem)
        out[s] = float(Lp[m].max()) if m.any() else -np.inf
    return out


def decomposition(refs: dict[str, float]) -> dict[str, float]:
    """R and its parts from the four set Refs: space-first, time-first and their Shapley average."""
    sf = dict(R_C=refs["C"], R_W=refs["CW"] - refs["C"], R_T=refs["F"] - refs["CW"])
    tf = dict(R_C=refs["C"], R_T=refs["CT"] - refs["C"], R_W=refs["F"] - refs["CT"])
    return dict(R=refs["F"], R_C=refs["C"], R_W=(sf["R_W"] + tf["R_W"]) / 2, R_T=(sf["R_T"] + tf["R_T"]) / 2,
                R_W_sf=sf["R_W"], R_T_sf=sf["R_T"], R_W_tf=tf["R_W"], R_T_tf=tf["R_T"])


def first_round(gap: np.ndarray, level: np.ndarray, keep: Sequence[int], share: float) -> np.ndarray:
    """Round-1 mask: every C option, the rows in keep and the ceil(share n) largest gaps."""
    gap = np.asarray(gap, float)
    m = np.asarray(level) == "C"
    m[np.asarray(keep, int)] = True
    k = int(math.ceil(share * len(gap)))
    if k:
        m[np.argsort(-gap, kind="stable")[:k]] = True
    return m


def needs_scoring(gap: np.ndarray, level: np.ndarray, refs: dict[str, float], delta: float) -> np.ndarray:
    """Options whose bound gap + delta reaches the Ref of their smallest set (they could change a Ref)."""
    thr = np.array([refs[SMALLEST[v]] for v in np.asarray(level)], float)
    return np.asarray(gap, float) + delta >= thr


def round_two(gap: np.ndarray, level: np.ndarray, scored: np.ndarray, Lp_scored: np.ndarray, delta: float
              ) -> np.ndarray:
    """Round-2 mask (not yet scored, bound not excluded) for one comparator; scored = round-1 mask, Lp_scored = the
    bounds of the scored rows in order."""
    refs = set_refs(Lp_scored, np.asarray(level)[scored])
    return needs_scoring(gap, level, refs, delta) & ~scored


def delta_over(e: np.ndarray, E: np.ndarray, comparators: Sequence[int], alpha: float) -> float:
    """Largest L_pair - gap over the options other than the comparator, maximised over comparators."""
    return max(L.learn_delta(L.paired_lcb(E, c, alpha), e - e[c], c) for c in comparators)


def delta_at(alpha: float, grid: Sequence[float], deltas: Sequence[float]) -> float:
    """delta of the smallest grid level >= alpha (delta grows with alpha, so this bound is conservative)."""
    g = np.asarray(grid, float)
    ok = g >= alpha - 1e-12
    if not ok.any():
        raise ValueError(f"alpha {alpha} above the grid")
    return float(np.asarray(deltas, float)[ok][np.argmin(g[ok])])


def citl(succ: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.asarray(succ, float) - np.asarray(p, float)))


def selected_and_played(level_sel: str, recv_sel: int, frame_sel: int, xy_sel: tuple[float, float], recv: int,
                        release: int, d_int: tuple[float, float] | None, k_frames: int, h: float) -> dict[str, bool]:
    """Design section 3: choice level (argmax over C is the played receiver), time level (argmax over F is a teammate
    option of the played receiver within k frames of the release), where level (D_int within h of the argmax over CW).
    The three arguments *_sel describe the argmax of the set of the level asked; the caller passes each."""
    out = dict(choice=level_sel == "C" and recv_sel == recv)
    out["time"] = level_sel in ("C", "T") and recv_sel == recv and abs(int(frame_sel) - int(release)) <= k_frames
    out["where"] = (d_int is not None and np.all(np.isfinite(d_int))
                    and float(np.hypot(xy_sel[0] - d_int[0], xy_sel[1] - d_int[1])) <= h)
    return out


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def approval_problems(frozen: Path, gate: Path, marker: Path) -> list[str]:
    """Phase B refuses to run unless the approval marker names the sha256 of the frozen parameters and of the GATE."""
    probs = [f"missing {p}" for p in (frozen, gate, marker) if not Path(p).exists()]
    if probs:
        return probs
    kv = dict(line.split("=", 1) for line in Path(marker).read_text(encoding="utf-8").split() if "=" in line)
    if kv.get("frozen_sha256") != sha256_file(frozen):
        probs.append("approval marker does not match the frozen parameters")
    if kv.get("gate_sha256") != sha256_file(gate):
        probs.append("approval marker does not match the GATE file")
    return probs


def perfect_agent(E: np.ndarray, level_of: callable, alpha: float) -> dict[str, float]:
    """K1b-A0 / null of H_T and H_W on an exhaustive possession: the agent plays the option that is best under the
    held-out replicate (column 0); L from the other replicates relative to that choice; level_of(j) gives the levels
    of every option when option j is the release choice."""
    j = int(np.argmax(E[:, 0]))
    Lp = L.paired_lcb(E[:, 1:], j, alpha)
    return decomposition(set_refs(Lp, level_of(j)))
