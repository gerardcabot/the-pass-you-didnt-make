from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import step2_option_set as s2

MID = 7
N_F = 200
PIDS = [11, 12, 13]


def fake_tracking(mid: int) -> SimpleNamespace:
    rng = np.random.default_rng(mid)
    return SimpleNamespace(
        frame=np.arange(N_F), player_ids=np.array(PIDS), col=PIDS.index,
        attack_sign={(1, 1): -1.0}, detected=rng.random((N_F, len(PIDS))) > .3,
        present=rng.random((N_F, len(PIDS))) > .1, xy=rng.normal(0, 20, (N_F, len(PIDS), 2)))


def possession(eid: int, pid: int, f0: int, f1: int, target: int | None, end_type: str = "pass",
               start_type: str = "pass_reception") -> dict:
    return {"event_id": eid, "event_type": "player_possession", "end_type": end_type,
            "pass_outcome": "successful" if end_type == "pass" else None, "frame_start": f0, "frame_end": f1,
            "player_id": pid, "player_targeted_id": target, "player_targeted_x_reception": 10.0 + eid,
            "player_targeted_y_reception": -5.0 + eid, "team_id": 1, "period": 1, "start_type": start_type}


def events_with_branch() -> pd.DataFrame:
    return pd.DataFrame([possession(1, 11, 10, 20, 12), possession(2, 12, 30, 40, 13),
                         possession(3, 13, 50, 60, 11), possession(4, 11, 120, 125, None, "clearance"),
                         possession(5, 12, 185, 190, None, "clearance", "recovery")]).assign(**{
        c: np.nan for c in s2.PO_COLS if c not in ("event_id", "frame_start", "frame_end", "player_id", "team_id")})


def events_without_branch() -> pd.DataFrame:
    ev = events_with_branch()
    return ev[ev["event_id"].isin([1, 2])].assign(player_targeted_id=99)


def options(rc: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"match_id": MID, "event_id": rc["event_id"], "x": 1.0, "y": 2.0, "dist": 15.0,
                         "band": pd.Categorical(["10-20"] * len(rc), categories=["0-10", "10-20"]),
                         "is_detected": True, "is_receiver": True})


def old_main_receptions(res: list) -> pd.DataFrame:
    return pd.concat([r[1] for r in res], ignore_index=True)


def run_per_match(monkeypatch: pytest.MonkeyPatch, ev: pd.DataFrame) -> list:
    monkeypatch.setattr(s2, "load_events", lambda mid: ev)
    monkeypatch.setattr(s2, "tracking_arrays", fake_tracking)
    return [s2.per_match(MID)]


def test_old_code_raises_when_no_pass_takes_the_reception_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    rc = old_main_receptions(run_per_match(monkeypatch, events_without_branch()))
    with pytest.raises(KeyError, match="rec_lag_frames"):
        s2.receptions(rc, options(rc))


def test_no_reception_branch_yields_nan_rec_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    rc = s2.add_missing_rec_cols(pd.concat([r[1] for r in run_per_match(monkeypatch, events_without_branch())],
                                           ignore_index=True))
    assert set(s2.REC_COLS) <= set(rc.columns)
    assert rc[s2.REC_COLS].isna().all().all()
    out, chk, disp = s2.receptions(rc, options(rc))
    assert len(out) == 2 and not out["rec_ok"].any()
    assert out[s2.REC_COLS + ["disp_tracking"]].isna().all().all()
    assert (chk["n"] == 0).all() and (chk["n_excluded_next_possession_gt_5s"] == 2).all()
    assert disp["median_rec_lag_s"].isna().all()


def test_all_passes_with_reception_branch_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    res = run_per_match(monkeypatch, events_with_branch())
    old = old_main_receptions(res)
    assert set(s2.REC_COLS) <= set(old.columns)
    new = s2.add_missing_rec_cols(pd.concat([r[1] for r in res], ignore_index=True))
    pd.testing.assert_frame_equal(new, old, check_exact=True)
    assert list(new.columns) == list(old.columns) and (new.dtypes == old.dtypes).all()
    for a, b in zip(s2.receptions(new, options(new)), s2.receptions(old.copy(), options(old))):
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_mixed_matches_keep_existing_values(monkeypatch: pytest.MonkeyPatch) -> None:
    with_b = run_per_match(monkeypatch, events_with_branch())
    without_b = run_per_match(monkeypatch, events_without_branch())
    old = old_main_receptions(with_b + without_b)
    new = s2.add_missing_rec_cols(pd.concat([r[1] for r in with_b + without_b], ignore_index=True))
    pd.testing.assert_frame_equal(new, old, check_exact=True)
