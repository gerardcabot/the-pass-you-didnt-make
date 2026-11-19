import pickle

import numpy as np
import pandas as pd
import pytest

import step3v2_pass_success as v2
import step3v4_pass_success as v4
from test_ball_continuation import BALLP, PAR, PLAY, synthetic_rows


def test_negative_arrival_delay_is_integrated_until_the_delayed_arrival():
    R = synthetic_rows(1)
    R.update(traj=np.zeros(1, np.int8), bx=np.zeros(1, np.float32), by=np.zeros(1, np.float32),
             tx=np.array([5.0], np.float32), ty=np.zeros(1, np.float32), T=np.array([0.5], np.float32))
    R["g_x"] = np.array([[6.0, 7.0, 8.0, 4.0, 3.0, 9.0]], np.float32)
    R["g_y"] = np.zeros((1, 6), np.float32)
    R["g_vx"], R["g_vy"] = np.zeros((1, 6), np.float32), np.zeros((1, 6), np.float32)
    delay = np.array([-4.0])
    p = {}
    for ts in (3.0, 40.0):
        w = v4.Walk(PAR, R, BALLP, PLAY, slice(0, 1), v4.DT, ts, delay=delay, mode="rest")
        pr = 0.0
        for st in w.steps():
            pr += float((st.S_ix * st.hr * np.float32(v4.DT) * st.e)[0])
        p[ts] = pr + float(w.S[0] * w.hr_end[0] / max(w.H_end[0], v4.EPS))
    assert p[3.0] == pytest.approx(p[40.0], abs=1e-3)


def test_start_speed_is_not_capped_by_the_fit_grid():
    th = [0.036, 0.47]
    d, T = np.array([60.0]), np.array([1.0])
    v0 = v2.roll_start_speed("QC", th, d, T)
    assert v0[0] > v2.P.V2_ROLL_V0_GRID.value[1]
    assert v2.roll_disp("QC", th, v0, T)[0] == pytest.approx(60.0, rel=1e-6)


def test_bounce_fit_failure_falls_back_to_the_no_impact_limit(monkeypatch):
    empty = pd.DataFrame(columns=["match_id", "event_id", "e_h", "e_z"])
    monkeypatch.setattr(v2, "bounce_samples", lambda *a, **k: empty)
    out, row = v2.fit_bounce(pd.DataFrame(), pd.DataFrame(), 0.1)
    assert out == v2.P.V2_BOUNCE_FALLBACK.value and row["fallback"]
    bad = pd.DataFrame({"match_id": [1, 2, 3], "event_id": ["a", "b", "c"], "e_h": [0.7, 0.8, 0.75], "e_z": [1.2, 1.3, 1.1]})
    monkeypatch.setattr(v2, "bounce_samples", lambda *a, **k: bad)
    out, row = v2.fit_bounce(pd.DataFrame(), pd.DataFrame(), 0.1)
    assert out["bounce_z"] == v2.P.V2_BOUNCE_FALLBACK.value["bounce_z"] and out["bounce_h"] == pytest.approx(0.75)
    assert row["fallback"]


def test_rest_physics_needs_no_roll_or_bounce_law():
    ballp = {"k_decel": 0.29, "apex_c": 0.995}
    pr, _ = v4.simulate4(PAR, synthetic_rows(20), ballp, PLAY, mu=np.zeros(20))
    assert np.isfinite(pr).all()
    assert not v2.continuation_needed("rest", "pass")
    assert v2.continuation_needed("continue", "pass") and v2.continuation_needed("rest", "free")


def test_unimplemented_best_form_falls_back_to_the_best_implemented():
    oom = {"E": (1.85, 0.0), "C": (2.1, 0.4), "EC": (1.73, -0.05), "Q": (1.60, -0.2), "QC": (1.69, -0.1)}
    assert v2.select_roll_form(oom) == "QC"
    assert v2.select_roll_form({"E": (1.85, 0.0), "Q": (1.6, -0.2), "QC": (1.9, 0.1)}) == "E"


def test_roll_law_cache_is_refitted_when_its_parameters_change(tmp_path, monkeypatch):
    monkeypatch.setattr(v2, "CACHE", tmp_path)
    calls = []

    def fake_fit(z_max: float) -> tuple[dict, list[dict]]:
        calls.append(z_max)
        return {}, [{"what": "roll_selected", "form": "E", "theta": "[0.3]"}]
    monkeypatch.setattr(v2, "fit_roll", fake_fit)
    v2.roll_physics(0.9)
    v2.roll_physics(0.9)
    assert len(calls) == 1
    v2.roll_physics(0.8)
    assert len(calls) == 2


def test_v9_refuses_slim_fits_of_another_ball_physics(tmp_path, monkeypatch):
    import step3v9_turn as v9
    monkeypatch.setattr(v9, "CC", tmp_path)
    with open(tmp_path / "step3v8_v7slim.pkl", "wb") as fh:
        pickle.dump({("C", "cv5", 0): {"spec": {"ball": v4.V10_BALL}}}, fh)
    assert v9.load_slim()
    monkeypatch.setattr(v4, "BALL_AFTER_T", "continue")
    with pytest.raises(RuntimeError):
        v9.load_slim()


def test_derived_fit_entries_of_another_physics_are_dropped(monkeypatch):
    import step3v7_pass_success as v7
    monkeypatch.setattr(v4, "save_fits", lambda fits: None)
    old = {"spec": {"ball": v4.V10_BALL}}
    fits = {("C", "cv5", 0): old, "full_pred_c7": 1, "power_mean6": 2, "kprof": 3, "sandwich": 4, "numeric": 5,
            "full_pred": 6}
    monkeypatch.setattr(v4, "BALL_AFTER_T", "continue")
    kept = v7.drop_other_physics(fits)
    assert set(kept) <= {"derived_ball"}
    fits = {}
    v7.put_derived(fits, "kprof", 3)
    assert v7.drop_other_physics(fits)["kprof"] == 3
