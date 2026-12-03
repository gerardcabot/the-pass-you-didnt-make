import numpy as np
import pandas as pd
import pytest

import ww3_pilot as WP
from analytics_cup import params as P


def _tab(rng: np.random.Generator, n_pos: int, n_frames: int, slope: float) -> pd.DataFrame:
    rows = []
    for p in range(n_pos):
        sp = slope * rng.uniform(0.5, 3.0)
        for f in range(n_frames):
            for o in range(4):
                ev = rng.normal(0, 0.001) + sp * f * (o == 1)
                rows.append(dict(possession=f"p{p}", frame=100 + f, opt=f"a{o}", ev=ev, option=True,
                                 chosen=(f == n_frames - 1) and o == 0))
    return pd.DataFrame(rows)


def test_pick_possessions_is_seeded_and_covers_all_when_n_is_large():
    e = np.array(["3", "1", "2", "1"])
    assert WP.pick_possessions(e, 10, 1).tolist() == ["1", "2", "3"]
    assert WP.pick_possessions(e, 2, 1).tolist() == WP.pick_possessions(e, 2, 1).tolist()
    assert len(WP.pick_possessions(e, 2, 1)) == 2


def test_clone_parts_splits_on_the_clone_separator():
    sep = P.WHEN_CLONE_SEP.value
    assert WP.clone_parts(f"12_3{sep}456") == ("12_3", 456)


def test_frame_step_accepts_a_smooth_path_and_rejects_a_one_frame_spike():
    rng = np.random.default_rng(0)
    smooth = _tab(rng, 40, 12, 0.02)
    assert WP.frame_step_check(smooth, 2)["accept"]
    spike = _tab(rng, 40, 12, 0.0)
    spike.loc[(spike["frame"] == 104) & (spike["opt"] == "a2"), "ev"] = 1.0 + rng.uniform(0, 1, 40)
    r = WP.frame_step_check(spike, 3)
    assert not r["accept"] and r["d_ref_share_sd"] > P.WHEN_NW_DR_SD_SHARE.value


def test_lattice_check_flags_a_missed_best_node():
    rng = np.random.default_rng(1)
    full = _tab(rng, 30, 3, 0.0)
    full.loc[full["opt"] == "a3", "ev"] += rng.uniform(0.2, 1.0, int((full["opt"] == "a3").sum()))
    assert WP.lattice_check(full, full)["accept"]
    assert not WP.lattice_check(full[full["opt"] != "a3"], full)["accept"]


def test_controlled_limits_are_learned_on_burned_pool_matches_only():
    from analytics_cup import when_releases as WRel
    pool = list(P.WW3_POOL.value)
    rows = [dict(match_id=m, ball_passer_dist=1.0 + 0.1 * i, ball_z=0.2 + 0.01 * i) for i, m in enumerate(pool * 5)]
    rows += [dict(match_id=m, ball_passer_dist=50.0, ball_z=9.0)
             for m in P.WW3_VALIDATION.value + P.WW3_EXCLUDED.value for _ in range(40)]
    passes = pd.DataFrame(rows)
    got = WP.pool_controlled_limits(passes, P.WW3_PILOT_MATCH.value)
    assert got == WRel.controlled_limits(passes[passes["match_id"].isin(pool)], P.WW3_PILOT_MATCH.value)
    assert got[0] < 50.0 and got[1] < 9.0


def _write_nodes(work, tag: str, possession: str, frames: dict[int, list[dict]]) -> None:
    sep = P.WHEN_CLONE_SEP.value
    d = work / tag / "nodes"
    d.mkdir(parents=True, exist_ok=True)
    for f, rows in frames.items():
        pd.DataFrame([dict(kind="team", node=-1, p_success=0.5, match_id=1, event_id=f"{possession}{sep}{f}", **r)
                      for r in rows]).to_parquet(d / f"{possession}_{f}.parquet")


def test_an_offside_chosen_receiver_stays_the_comparator(tmp_path):
    for tag, shift in (("point", 0.0), ("rep1", 0.01), ("rep2", -0.01)):
        _write_nodes(tmp_path, tag, "p1", {
            10: [dict(player_id=7, is_receiver=True, offside=False, ev=0.30 + shift),
                 dict(player_id=8, is_receiver=False, offside=False, ev=0.10)],
            11: [dict(player_id=7, is_receiver=True, offside=True, ev=0.20 + shift),
                 dict(player_id=8, is_receiver=False, offside=True, ev=0.90),
                 dict(player_id=9, is_receiver=False, offside=False, ev=0.25)]})
    tab = WP.option_table(tmp_path, "point")
    ch = tab[tab["chosen"]]
    assert len(ch) == 1 and bool(ch["option"].iloc[0]) and int(ch["frame"].iloc[0]) == 11
    assert not tab.loc[(tab["frame"] == 11) & (tab["player_id"] == 8), "option"].any()
    ref = WP.per_possession_ref(tab)
    assert ref["p1"][0] == pytest.approx(0.10) and ref["p1"][1] == "t7"
    e, E, c = WP.replicate_matrix(tmp_path, "point", ["rep1", "rep2"])["p1"]
    assert E.shape == (len(e), 2) and np.isfinite(e[c])


def test_prune_check_learns_delta_without_the_checked_possession():
    e_a = np.array([0.0, 1.0, 0.9])
    E_a = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    e_b = np.array([0.0, 0.5])
    E_b = np.array([[0.0, 0.0], [0.5, 0.5]])
    rows, delta_all = WP.prune_check({"a": (e_a, E_a, 0), "b": (e_b, E_b, 0)}, 0.5)
    r = {x["possession"]: x for x in rows}
    assert r["a"]["delta"] == pytest.approx(0.0) and not r["a"]["same"]
    assert r["b"]["delta"] == pytest.approx(1.1) and r["b"]["same"]
    assert delta_all == pytest.approx(1.1)


def test_prune_table_reports_held_out_agreement_and_both_deltas():
    rng = np.random.default_rng(2)
    mats = {}
    for i in range(4):
        e = np.concatenate([[0.0], rng.normal(0, 0.05, 30)])
        mats[f"p{i}"] = (e, e[:, None] + rng.normal(0, 0.02, (31, 40)), 0)
    rows, d_all = WP.prune_check(mats, 0.25)
    t = WP.prune_table(pd.DataFrame(rows), {0.25: d_all})
    assert t["alpha"].tolist() == [0.25] and t["n"].iloc[0] == 4 * 31
    assert 0 < t["share_scored"].iloc[0] <= 1 and t["delta_all"].iloc[0] == pytest.approx(d_all)
    assert t["delta_held_out_max"].iloc[0] <= d_all + 1e-12
