import numpy as np
import pandas as pd
import pytest

import step3v4_pass_success as v4
import step3v5_frame as F5
from analytics_cup import params as P
from analytics_cup.tracking import coordinate_step


def grid_values(n: int = 5000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([float(f"{x:.2f}") for x in rng.uniform(-55, 55, n)])


def test_coordinate_step_is_learned_from_the_quantised_coordinates():
    assert coordinate_step(grid_values()) == pytest.approx(0.01, rel=1e-9)
    assert coordinate_step(np.r_[grid_values(), np.nan]) == pytest.approx(0.01, rel=1e-9)


def test_coordinate_step_needs_two_distinct_values():
    with pytest.raises(ValueError, match="two distinct"):
        coordinate_step(np.array([1.0, 1.0, np.nan]))


def test_coordinate_step_refuses_coordinates_that_are_not_on_a_grid():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        coordinate_step(rng.uniform(-55, 55, 5000))


DT = 1.0 / P.TRACKING_FPS.value


def deriv() -> np.ndarray:
    return F5._poly_deriv(3, 2) * P.TRACKING_FPS.value


def test_still_ball_has_zero_incoming_velocity_despite_roundoff():
    x = 12.34
    B = np.array([[x, -3.21], [np.nextafter(x, 99.0), -3.21], [x, np.nextafter(-3.21, 99.0)]])
    assert np.abs(deriv() @ B).max() > 0
    assert np.array_equal(F5.incoming_velocity(B, deriv(), 0.01, 2 * DT), np.zeros(2))


def test_ball_stopping_at_the_last_frame_has_zero_incoming_velocity():
    B = np.array([[30.00, 5.0], [30.03, 5.0], [30.04, 5.0]])
    assert 0 < np.abs(deriv() @ B).max() < 1e-12
    assert np.array_equal(F5.incoming_velocity(B, deriv(), 0.01, 2 * DT), np.zeros(2))


def test_smallest_resolvable_incoming_velocity_is_kept():
    B = np.array([[12.35, -3.21], [12.34, -3.21], [12.34, -3.21]])
    v = F5.incoming_velocity(B, deriv(), 0.01, 2 * DT)
    assert v == pytest.approx(deriv() @ B)
    assert np.hypot(*v) == pytest.approx(0.05)


def test_moving_ball_keeps_its_incoming_velocity():
    B = np.array([[12.34, -3.21], [12.34, -3.21], [12.35, -3.21]])
    v = F5.incoming_velocity(B, deriv(), 0.01, 2 * DT)
    assert v == pytest.approx(deriv() @ B)
    assert v[0] > 0


def test_missing_ball_in_the_window_gives_no_velocity():
    B = np.array([[12.34, -3.21], [np.nan, np.nan], [12.34, -3.21]])
    assert np.isnan(F5.incoming_velocity(B, deriv(), 0.01, 2 * DT)).all()


def test_zero_incoming_velocity_has_no_direction():
    f = pd.DataFrame({"vin_x": [0.0, -0.0, 1.0, np.nan], "vin_y": [0.0, 0.0, 0.0, np.nan]})
    th = v4.incoming_angle(np.zeros(4), f["vin_x"], f["vin_y"])
    assert np.isnan(th[:2]).all() and th[2] == 0.0 and np.isnan(th[3])
