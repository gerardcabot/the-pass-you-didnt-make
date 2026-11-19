import numpy as np
import pandas as pd
import pytest

import step3v2_pass_success as v2
import step3v4_pass_success as v4

BALLP = {"k_decel": 0.29, "apex_c": 0.995, "bounce_h": 0.8, "bounce_z": 0.3, "roll": {"form": "E", "theta": [0.45]}}
PAR = dict(t_react=0.3, v_max=6.0, sigma=0.35, lambda_att=4.0, kappa_def=1.5)
PLAY = {"mode": "single", "all": (np.array([0.0, 1.0, 2.0, 3.0]), np.array([1.0, 0.9, 0.3, 0.0]))}


def synthetic_rows(n: int, k: int = 6, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    f32 = np.float32
    bx, by = rng.uniform(-40, 40, n), rng.uniform(-25, 25, n)
    ang, dist = rng.uniform(0, 2 * np.pi, n), rng.uniform(3, 45, n)
    tx, ty = np.clip(bx + dist * np.cos(ang), -52, 52), np.clip(by + dist * np.sin(ang), -33, 33)
    traj = rng.integers(0, 2, n).astype(np.int8)
    d = np.hypot(tx - bx, ty - by)
    T = np.where(traj == 1, 0.68 + d / 20.5, 0.44 + d / 16.4)
    gx = tx[:, None] + rng.normal(0, 12, (n, k))
    gy = ty[:, None] + rng.normal(0, 8, (n, k))
    att = np.zeros((n, k), bool)
    att[:, :3] = True
    return {"g_x": gx.astype(f32), "g_y": gy.astype(f32), "g_vx": rng.normal(0, 2, (n, k)).astype(f32),
            "g_vy": rng.normal(0, 2, (n, k)).astype(f32), "g_att": att, "g_ok": np.ones((n, k), f32),
            "T": T.astype(f32), "traj": traj, "tx": tx.astype(f32), "ty": ty.astype(f32), "bx": bx.astype(f32),
            "by": by.astype(f32), "pitch_L": np.full(n, 105.0), "pitch_W": np.full(n, 68.0), "opt": np.arange(n)}


def take(R: dict, idx: np.ndarray) -> dict:
    out = {kk: v[idx] for kk, v in R.items()}
    out["opt"] = np.arange(len(idx))
    return out


@pytest.mark.parametrize("mode", ["continue", "rest"])
def test_result_does_not_depend_on_chunking_or_row_order(monkeypatch, mode):
    monkeypatch.setattr(v4, "BALL_AFTER_T", mode)
    R = synthetic_rows(300)
    mu = np.zeros(300)
    pr, pt = v4.simulate4(PAR, R, BALLP, PLAY, mu=mu, chunk=300)
    for chunk in (1, 7, 64):
        pr_c, pt_c = v4.simulate4(PAR, R, BALLP, PLAY, mu=mu, chunk=chunk)
        np.testing.assert_array_equal(pr_c, pr)
        np.testing.assert_array_equal(pt_c, pt)
    perm = np.random.default_rng(1).permutation(300)
    pr_p, pt_p = v4.simulate4(PAR, take(R, perm), BALLP, PLAY, mu=mu, chunk=37)
    np.testing.assert_array_equal(pr_p, pr[perm])
    np.testing.assert_array_equal(pt_p, pt[perm])


@pytest.mark.parametrize("mode", ["continue", "rest"])
def test_fit_mode_chunks_reproduce_prediction_mode(monkeypatch, mode):
    monkeypatch.setattr(v4, "BALL_AFTER_T", mode)
    R = synthetic_rows(120, seed=3)
    mu = np.random.default_rng(4).uniform(0, 0.5, 120)
    pr, _ = v4.simulate4(PAR, R, BALLP, PLAY, mu=mu, chunk=50)
    ch = v4.simulate4(PAR, R, BALLP, PLAY, chunk=50)
    pf, _ = v2.p_of_mu(ch, mu, 120)
    np.testing.assert_allclose(pf, pr, rtol=0, atol=1e-5)


def test_ground_ball_rolls_on_with_the_learned_deceleration():
    R = synthetic_rows(1)
    R.update(traj=np.zeros(1, np.int8), bx=np.zeros(1, np.float32), by=np.zeros(1, np.float32),
             tx=np.array([10.0], np.float32), ty=np.zeros(1, np.float32), T=np.array([1.0], np.float32))
    b = v4.BallPath(BALLP, R, slice(0, 1), "continue", flight_k="pass")
    k, kr = BALLP["k_decel"], BALLP["roll"]["theta"][0]
    v_T = 10 * k * np.exp(-k) / (1 - np.exp(-k))
    assert b.at(np.float32(0.5), np.arange(1))[0][0] == pytest.approx(10 * (1 - np.exp(-k * 0.5)) / (1 - np.exp(-k)),
                                                                      rel=1e-5)
    for t in (1.5, 4.0):
        cx = b.at(np.float32(t), np.arange(1))[0][0]
        assert cx == pytest.approx(10 + v_T * (1 - np.exp(-kr * (t - 1))) / kr, rel=1e-5)
    assert float(b.rx[0]) == pytest.approx(10 + v_T / kr, rel=1e-5)
    free = v4.BallPath(BALLP, R, slice(0, 1), "continue", flight_k="free")
    assert free.at(np.float32(0.5), np.arange(1))[0][0] == pytest.approx(
        10 * (1 - np.exp(-kr * 0.5)) / (1 - np.exp(-kr)), rel=1e-5)
    assert v4.BallPath(BALLP, R, slice(0, 1), "rest").at(np.float32(4.0), np.arange(1))[0][0] == pytest.approx(10.0)


def test_lofted_ball_lands_bounces_and_keeps_bounce_h_of_its_speed():
    R = synthetic_rows(1)
    R.update(traj=np.ones(1, np.int8), bx=np.zeros(1, np.float32), by=np.zeros(1, np.float32),
             tx=np.array([20.0], np.float32), ty=np.zeros(1, np.float32), T=np.array([2.0], np.float32))
    b = v4.BallPath(BALLP, R, slice(0, 1), "continue")
    e, T, c = BALLP["bounce_z"], 2.0, BALLP["apex_c"]
    z_apex = b.at(np.float32(T + e * T / 2), np.arange(1))[2][0]
    assert z_apex == pytest.approx(e ** 2 * c * T ** 2, rel=1e-4)
    assert b.at(np.float32(T + T * e / (1 - e) + 0.1), np.arange(1))[2][0] == 0.0
    x1, x2 = (b.at(np.float32(T + h), np.arange(1))[0][0] for h in (0.0, 0.01))
    assert (x2 - x1) / 0.01 == pytest.approx(BALLP["bounce_h"] * 20 / T, rel=1e-2)


def test_nobody_controls_a_ball_that_has_left_the_pitch(monkeypatch):
    monkeypatch.setattr(v4, "BALL_AFTER_T", "continue")
    R = synthetic_rows(1)
    R.update(traj=np.zeros(1, np.int8), bx=np.array([40.0], np.float32), by=np.zeros(1, np.float32),
             tx=np.array([50.0], np.float32), ty=np.zeros(1, np.float32), T=np.array([0.3], np.float32))
    R["g_x"] = np.array([[0.0, -10.0, -20.0, -30.0, -35.0, -45.0]], np.float32)
    R["g_y"] = np.zeros((1, 6), np.float32)
    R["g_vx"], R["g_vy"] = np.zeros((1, 6), np.float32), np.zeros((1, 6), np.float32)
    _, pt = v4.simulate4(PAR, R, BALLP, PLAY, mu=np.zeros(1))
    assert pt[0] < 1e-3
    w = v4.Walk(PAR, R, BALLP, PLAY, slice(0, 1), v4.DT, 3.0, mode="rest")
    for _ in w.steps():
        pass
    assert w.t_hor[0] > 5.0


@pytest.mark.parametrize("form,th", [("E", [0.35]), ("QC", [0.03, 0.6])])
def test_rolling_law_fit_recovers_a_synthetic_free_ball(form, th):
    rng = np.random.default_rng(5)
    rows = []
    for sg in range(60):
        t = np.arange(40) / 10
        s = 2.0 + v2.roll_disp(form, np.array(th), rng.uniform(3, 15), t) + rng.normal(0, 0.02, 40)
        rows.append(pd.DataFrame({"match_id": sg % 4, "seg": sg, "t": t, "s": s}))
    est, _ = v2.fit_roll_form(form, pd.concat(rows, ignore_index=True))
    np.testing.assert_allclose(est, th, rtol=0.1)


def test_quadratic_coulomb_ball_stops_and_free_flight_reaches_d_at_t():
    ballp = dict(BALLP, roll={"form": "QC", "theta": [0.03, 0.6]})
    R = synthetic_rows(1)
    R.update(traj=np.zeros(1, np.int8), bx=np.zeros(1, np.float32), by=np.zeros(1, np.float32),
             tx=np.array([20.0], np.float32), ty=np.zeros(1, np.float32), T=np.array([1.5], np.float32))
    b = v4.BallPath(ballp, R, slice(0, 1), "continue", rest_eps=0.05, flight_k="free")
    assert b.at(np.float32(1.5 - 1e-4), np.arange(1))[0][0] == pytest.approx(20.0, abs=1e-2)
    t_stop = float(b.t_static[0])
    x_end = b.at(np.float32(t_stop + 5.0), np.arange(1))[0][0]
    assert x_end == pytest.approx(float(b.rx[0]), abs=1e-3)
    assert b.at(np.float32(t_stop + 1.0), np.arange(1))[0][0] == pytest.approx(x_end, abs=1e-3)
