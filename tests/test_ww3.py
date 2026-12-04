import numpy as np
import pytest

import lcb as L
import ww3 as X


def _possession(rng: np.random.Generator, n_frames: int = 6, n_aims: int = 30, n_team: int = 5, b: int = 50):
    frame = np.repeat(np.arange(n_frames), n_team + n_aims)
    aim = np.tile(np.r_[np.zeros(n_team, bool), np.ones(n_aims, bool)], n_frames)
    e = rng.normal(0, 0.02, len(frame))
    E = e[:, None] + rng.normal(0, 1, (len(frame), b)) * rng.uniform(0.002, 0.02, len(frame))[:, None]
    chosen = (n_frames - 1) * (n_team + n_aims)
    return e, E, frame, aim, chosen


def test_two_round_pruning_gives_the_exact_decomposition_and_scores_less():
    rng = np.random.default_rng(0)
    alpha = 0.2
    fewer = 0
    for _ in range(40):
        e, E, frame, aim, ch = _possession(rng)
        lv = X.levels(aim, frame, frame[ch])
        full = X.decomposition(X.set_refs(L.paired_lcb(E, ch, alpha), lv))
        delta = X.delta_over(e, E, [ch], alpha)
        gap = e - e[ch]
        r1 = X.first_round(gap, lv, [ch], 0.05)
        Lp1 = np.quantile(E[r1] - E[ch], alpha, axis=1)
        r2 = X.round_two(gap, lv, r1, Lp1, delta)
        sc = r1 | r2
        pr = X.decomposition(X.set_refs(np.quantile(E[sc] - E[ch], alpha, axis=1), lv[sc]))
        for k in ("R", "R_C", "R_W", "R_T", "R_W_sf", "R_T_tf"):
            assert pr[k] == pytest.approx(full[k], abs=1e-12)
        fewer += sc.sum() < len(e)
    assert fewer > 0


def test_a_set_wise_bound_is_needed_for_the_parts():
    lv = np.array(["C", "C", "W", "X"])
    gap = np.array([0.0, -0.01, 0.002, 0.05])
    refs = X.set_refs(np.array([0.0, -0.02, 0.0, 0.04]), lv)
    need = X.needs_scoring(gap, lv, refs, 0.001)
    assert need[2] and need[3]


def test_decomposition_adds_up_in_both_orders():
    refs = dict(C=0.01, CW=0.03, CT=0.02, F=0.05)
    d = X.decomposition(refs)
    assert d["R"] == pytest.approx(d["R_C"] + d["R_W"] + d["R_T"])
    assert d["R_W_sf"] == pytest.approx(0.02) and d["R_T_tf"] == pytest.approx(0.01)


def test_levels_and_delta_at_are_conservative():
    assert X.levels(np.array([0, 1, 0, 1], bool), np.array([3, 3, 2, 2]), 3).tolist() == ["C", "W", "T", "X"]
    assert X.delta_at(0.23, (0.5, 0.25, 0.2), (0.02, 0.011, 0.009)) == 0.011
    with pytest.raises(ValueError):
        X.delta_at(0.6, (0.5, 0.25), (0.02, 0.01))


def test_selected_and_played_levels():
    s = X.selected_and_played("C", 7, 100, (1.0, 1.0), 7, 100, (1.5, 1.5), 4, 2.0)
    assert s == dict(choice=True, time=True, where=True)
    s = X.selected_and_played("X", 7, 90, (10.0, 1.0), 7, 100, None, 4, 2.0)
    assert s == dict(choice=False, time=False, where=False)


def test_approval_marker_must_match_frozen_and_gate(tmp_path):
    fz, gt, mk = tmp_path / "frozen.json", tmp_path / "GATE.md", tmp_path / "approved.txt"
    fz.write_text("{}")
    gt.write_text("gate")
    assert X.approval_problems(fz, gt, mk) == [f"missing {mk}"]
    mk.write_text(f"frozen_sha256={X.sha256_file(fz)}\ngate_sha256={X.sha256_file(gt)}\n")
    assert X.approval_problems(fz, gt, mk) == []
    gt.write_text("gate edited")
    assert X.approval_problems(fz, gt, mk) == ["approval marker does not match the GATE file"]


def test_perfect_agent_null_is_near_zero_when_the_replicates_agree():
    rng = np.random.default_rng(3)
    e = rng.normal(0, 0.02, 40)
    E = e[:, None] + rng.normal(0, 1e-4, (40, 30))
    d = X.perfect_agent(E, lambda j: np.where(np.arange(40) == j, "C", "X"), 0.25)
    assert abs(d["R"]) < 1e-3
