import numpy as np
import pandas as pd

import step4_value as S
from analytics_cup import params as P
from analytics_cup.selection import CvScore, cv_score


def flat_pitch(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    bx = rng.uniform(-50, 50, n)
    bay = rng.uniform(0, 34, n)
    y = rng.normal(0.0, 1.0, n)
    g = np.repeat(np.arange(4), n // 4)
    return bx, bay, y, g


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def test_inner_cv_returns_mean_and_standard_error_across_inner_folds():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(800, 3))
    y = X[:, 0] + rng.normal(0, 0.5, 800)
    g = np.repeat(np.arange(4), 200)
    s = S.inner_cv("reg", X, y, g, dict(max_leaf_nodes=7, min_samples_leaf=20), 0)
    assert isinstance(s, CvScore)
    assert s.mean > 0 and s.se > 0


def test_zone_grid_without_signal_takes_the_coarsest_grid_under_one_se(rule):
    bx, bay, y, g = flat_pitch()
    rule("one_se")
    _, c, _ = S.zone_select(bx, bay, y, g, "grid", mse)
    assert c == P.STEP4_ZONE_GRIDS.value[0]
    _, h, _ = S.zone_select(bx, bay, y, g, "smooth", mse)
    assert h == P.STEP4_ZONE_SMOOTH_H.value[-1]


def test_zone_grid_argmin_sensitivity_keeps_the_lowest_loss(rule):
    bx, bay, y, g = flat_pitch()
    rule("argmin")
    scores = S.zone_scores(bx, bay, y, g, "grid", mse)
    _, c, _ = S.zone_select(bx, bay, y, g, "grid", mse)
    assert c == min(scores, key=lambda k: scores[k].mean)


def test_hgb_grid_pick_prefers_fewer_leaves_then_larger_leaves_within_one_se(rule):
    grid = [dict(max_leaf_nodes=lv, min_samples_leaf=ms) for lv in (7, 15, 31) for ms in (20, 100)]
    base = np.array([1.0, 1.2, 0.9, 1.1])
    jitter = np.array([0.004, -0.004, 0.003, -0.003])
    sc = {0: cv_score(base + 0.02), 1: cv_score(base + 0.001 + jitter), 2: cv_score(base),
          3: cv_score(base + 0.0005 + jitter), 4: cv_score(base + 0.0002 - jitter), 5: cv_score(base + 0.03)}
    rule("one_se")
    assert S.pick_hgb(sc, grid) == 1
    rule("argmin")
    assert S.pick_hgb(sc, grid) == 2


def test_orientation_config_is_chosen_by_the_rule_over_the_time_blocks(rule):
    import orient_model as OM
    losses = {(1.0, "ball", 63): [0.100, 0.110, 0.120, 0.105], (1.0, "ball", 15): [0.101, 0.109, 0.122, 0.104],
              (1.0, "attack", 15): [0.110, 0.120, 0.130, 0.115], (0.5, "ball", 15): [0.1006, 0.1084, 0.1216, 0.1046]}
    sc = {c: OM.block_score(v) for c, v in losses.items()}
    rule("argmin")
    assert OM.choose_cfg(sc) == (1.0, "ball", 63)
    rule("one_se")
    assert OM.choose_cfg(sc) == (0.5, "ball", 15)


def lomo_crps_11_19() -> pd.DataFrame:
    return pd.DataFrame({"test": [1925299] * 4 + [1996435] * 4, "k": [0, 1, 2, 3] * 2,
                         "rows": [14301] * 4 + [13299] * 4,
                         "crps": [0.365975, 0.269698, 0.269263, 0.273388, 0.377434, 0.280303, 0.280733, 0.284777]})


def test_turn_model_order_with_two_pose_matches_keeps_the_argmin(rule):
    import step3v9_turn as T9
    for r in ("argmin", "one_se"):
        rule(r)
        k, sc = T9.choose_k(lomo_crps_11_19())
        assert k == 2 and len(sc[2].losses) == 2


def test_orientation_hgb_is_a_fixed_iteration_count_without_early_stopping():
    import orient_model as OM
    m = OM.hgb(15)
    assert m.early_stopping is False and m.max_iter == P.ORIENT_HGB_MAXITER.value
