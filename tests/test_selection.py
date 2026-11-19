import os
import subprocess
import sys

import numpy as np
import pytest

from analytics_cup import params as P
from analytics_cup.selection import cv_score, select, simplicity
from conftest import ROOT


def test_cv_score_is_the_weighted_mean_and_the_standard_error_across_folds():
    s = cv_score([1.0, 2.0, 3.0, 6.0])
    assert s.mean == pytest.approx(3.0)
    assert s.se == pytest.approx(np.std([1.0, 2.0, 3.0, 6.0], ddof=1) / 2.0)
    w = cv_score([1.0, 3.0], [3.0, 1.0])
    assert w.mean == pytest.approx(1.5)
    assert w.se == pytest.approx(np.sqrt((0.75 * 0.25 + 0.25 * 2.25) / 1.0))


def test_cv_score_needs_two_folds():
    with pytest.raises(ValueError):
        cv_score([1.0])


def scores_of(table: dict) -> dict:
    return {c: cv_score(v) for c, v in table.items()}


def test_one_se_uses_the_standard_error_of_the_paired_fold_differences():
    shared = np.array([0.0, 1.0, 2.0, 3.0])
    table = {7: 1.00 + shared + np.array([0.02, 0.03, 0.02, 0.03]),
             15: 1.00 + shared,
             31: 1.00 + shared + np.array([0.0, 0.004, -0.002, 0.002])}
    sc = scores_of(table)
    assert select(sc, lambda c: (c,), "argmin") == 15
    assert sc[15].se > 0.5
    assert select(sc, lambda c: (c,), "one_se") == 15
    assert select(sc, lambda c: (-c,), "one_se") == 31


def test_paired_band_takes_the_simplest_candidate_whose_mean_gap_is_within_its_difference_se():
    table = {7: np.array([1.00, 1.30, 0.90, 1.20]), 15: np.array([1.10, 1.10, 1.00, 1.10])}
    sc = scores_of(table)
    gap = sc[7].mean - sc[15].mean
    d = table[7] - table[15]
    assert 0 < gap <= np.std(d, ddof=1) / 2
    assert select(sc, lambda c: (c,), "one_se") == 7


def test_equal_simplicity_is_broken_by_the_lower_mean():
    table = {("a", 1): np.array([1.02, 1.03, 1.04]), ("b", 1): np.array([1.01, 1.03, 1.03]),
             ("c", 2): np.array([0.90, 1.10, 1.06])}
    assert select(scores_of(table), lambda c: (c[1],), "one_se") == ("b", 1)


def test_fewer_than_three_folds_fall_back_to_the_argmin():
    table = {1: np.array([1.0, 1.4]), 2: np.array([0.99, 1.39])}
    assert select(scores_of(table), lambda c: (c,), "one_se") == 2


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError):
        select(scores_of({1: np.array([1.0, 1.1, 1.2])}), lambda c: (c,), "median")


def test_unknown_rule_in_the_environment_is_refused_at_import():
    code = "from analytics_cup import params"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), **{P.SELECTION_ENV.value: "onese"}))
    assert r.returncode != 0 and "onese" in r.stderr


def test_rule_is_one_se_by_default_and_argmin_under_the_sensitivity_switch():
    assert P.SELECTION_RULE.value == "one_se"
    assert P.SELECTION_RULE.tag == "REGLA"
    code = "from analytics_cup import params as P; print(P.SELECTION_RULE.value)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), **{P.SELECTION_ENV.value: "argmin"}))
    assert r.stdout.strip() == "argmin", r.stderr


def test_every_declared_grid_has_a_simplicity_order():
    hgb = simplicity("hgb")
    assert hgb(dict(max_leaf_nodes=7, min_samples_leaf=100)) < hgb(dict(max_leaf_nodes=7, min_samples_leaf=20))
    assert hgb(dict(max_leaf_nodes=7, min_samples_leaf=20)) < hgb(dict(max_leaf_nodes=15, min_samples_leaf=100))
    assert simplicity("kernel_h")(40.0) < simplicity("kernel_h")(1.0)
    assert simplicity("zone_smooth_h")(14.0) < simplicity("zone_smooth_h")(1.5)
    assert simplicity("zone_grid")((4, 2)) < simplicity("zone_grid")((26, 13))
    assert simplicity("press_r")(1.0) < simplicity("press_r")(12.0)
    assert simplicity("turn_speed_bins")(1) < simplicity("turn_speed_bins")(2)
    orient = simplicity("orient")
    assert orient((2.0, "ball", 15)) < orient((0.5, "ball", 63))
    assert orient((2.0, "attack", 15)) < orient((0.5, "ball", 15))
    assert orient((0.5, "ball", 15)) == orient((2.0, "ball", 15))
    for name in P.SELECTION_SIMPLER.value:
        assert callable(simplicity(name))
