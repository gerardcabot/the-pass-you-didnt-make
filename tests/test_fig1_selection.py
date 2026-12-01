import numpy as np
import pandas as pd
import pytest

import readme_figures as F
from analytics_cup import params as P

LEVEL = P.STEP5_CI_LEVEL.value
SCALE, POWER = P.README_FIG1_NOISE_SCALE.value, P.README_FIG1_NOISE_POWER.value


def ranked(regrets: list[float], ids: list[str]) -> pd.DataFrame:
    e = pd.DataFrame({"match_id": 1, "event_id": ids, "regret": regrets, "P_drop_best0": 0.1,
                      "best_turn": 10, "best_noturn": 11, "passer_id": 5, "chosen_player": 10})
    return F.rank_v2(e, [])[0]


def test_noise_fit_recovers_a_known_power_law():
    rng = np.random.default_rng(0)
    m = rng.uniform(1e-4, 3e-2, 20000)
    d = rng.normal(0.0, 0.015 * m ** 0.55)
    scale, power = F.fit_regret_noise(d, m)
    assert power == pytest.approx(0.55, abs=0.02)
    assert scale == pytest.approx(0.015, rel=0.05)


def test_noise_fit_needs_changes():
    with pytest.raises(ValueError):
        F.fit_regret_noise(np.zeros(10), np.ones(10))


def test_frozen_case_is_kept_when_its_gap_to_rank_1_is_inside_the_noise():
    r = ranked([0.0220, 0.0210, 0.0158], ["a", "b", "c"])
    ch = F.choose_case(r, (1, "b"), LEVEL, SCALE, POWER)
    assert (ch["event_id"], ch["selected_by"], ch["frozen_rank"]) == ("b", "frozen_case", 2)
    sd = np.hypot(F.regret_sd(0.0220, SCALE, POWER), F.regret_sd(0.0210, SCALE, POWER)) / np.sqrt(2)
    assert ch["gap_sd"] == pytest.approx(sd)
    assert ch["gap_z"] == pytest.approx(0.0010 / sd)
    assert ch["z_crit"] == pytest.approx(1.6449, abs=1e-4)


def test_rank_1_is_used_when_the_frozen_case_is_clearly_below_it():
    r = ranked([0.0220, 0.0210, 0.0100], ["a", "b", "c"])
    ch = F.choose_case(r, (1, "c"), LEVEL, SCALE, POWER)
    assert (ch["event_id"], ch["selected_by"], ch["frozen_rank"]) == ("a", "rank1_fallback", 3)
    assert ch["gap_z"] > ch["z_crit"]


def test_rank_1_is_used_when_the_frozen_case_is_not_eligible():
    r = ranked([0.0220, 0.0210], ["a", "b"])
    ch = F.choose_case(r, (1, "zz"), LEVEL, SCALE, POWER)
    assert (ch["event_id"], ch["selected_by"]) == ("a", "rank1_fallback")
    assert np.isnan(ch["frozen_rank"])


def test_rule_v3_is_stable_where_argmax_flips_under_the_measured_noise():
    rng = np.random.default_rng(1)
    truth = np.array([0.0222, 0.0219, 0.0159, 0.0129])
    ids = ["frozen", "rival", "c", "d"]
    kept, argmax_frozen = 0, 0
    n = 2000
    for _ in range(n):
        reg = np.maximum(truth + rng.normal(0.0, F.regret_sd(truth, SCALE, POWER) / np.sqrt(2)), 0.0)
        r = ranked(list(reg), ids)
        kept += F.choose_case(r, (1, "frozen"), LEVEL, SCALE, POWER)["event_id"] == "frozen"
        argmax_frozen += r.iloc[0]["event_id"] == "frozen"
    assert kept / n >= LEVEL - 3 * np.sqrt(LEVEL * (1 - LEVEL) / n)
    assert argmax_frozen / n < 0.7


def test_regret_table_and_v2_ranking_on_two_passes():
    o = pd.DataFrame({
        "match_id": 1, "event_id": ["e1"] * 3 + ["e2"] * 3, "player_id": [10, 11, 12, 10, 11, 12],
        "is_option": True, "EV": [0.05, 0.03, 0.01, 0.02, 0.04, 0.01],
        "EV_noturn": [0.04, 0.06, 0.01, 0.02, 0.05, 0.01],
        "p_turn": [0.8, 0.4, 0.2, 0.5, 0.6, 0.2], "p_step3_v5": [0.8, 0.7, 0.2, 0.5, 0.6, 0.2]})
    ps = pd.DataFrame({"match_id": 1, "event_id": ["e1", "e2"], "D_ev": [0.0, 0.0], "best_player_ev": [10, 11],
                       "passer_id": 5, "chosen_player": 12})
    po = pd.DataFrame({"match_id": 1, "event_id": ["e1", "e2"], "face_n": [0.1, 0.2], "R": 1.0})
    e, common = F.regret_table(o, ps, po)
    assert common["share_best_matches_pipeline"] == 1.0 and common["n_best_changes"] == 1
    assert list(e["event_id"]) == ["e1"]
    assert e["regret"].iloc[0] == pytest.approx(0.05 - 0.03)
    assert e["P_drop_best0"].iloc[0] == pytest.approx(0.3)
    r, n_excl = F.rank_v2(e, [(1, "e1")])
    assert (len(r), n_excl) == (0, 1)


def test_full_regret_table_keeps_passes_whose_bests_coincide():
    o = pd.DataFrame({"match_id": 1, "event_id": ["e1"] * 2 + ["e2"] * 2, "player_id": [10, 11, 10, 11],
                      "is_option": True, "EV": [0.05, 0.03, 0.02, 0.04], "EV_noturn": [0.04, 0.06, 0.02, 0.05],
                      "p_turn": 0.5, "p_step3_v5": 0.6})
    ps = pd.DataFrame({"match_id": 1, "event_id": ["e1", "e2"], "D_ev": 0.0, "best_player_ev": [10, 11],
                       "passer_id": 5, "chosen_player": 10})
    po = pd.DataFrame({"match_id": 1, "event_id": ["e1", "e2"], "face_n": 0.1, "R": 1.0})
    e, common = F.regret_table(o, ps, po, eligible_only=False)
    assert list(e["event_id"]) == ["e1", "e2"] and common["n_eligible_v1"] == 1
    assert e["regret"].tolist() == pytest.approx([0.02, 0.0])


def coach_table(rows: list[tuple]) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = list(P.README_FIG1_PRESETS.value)
    e = pd.DataFrame([{"match_id": m, "event_id": ev, "best_turn": 10, "passer_id": 5, "chosen_player": 11}
                      for m, ev, _ in rows])
    pb = pd.DataFrame([{"match_id": m, "event_id": ev, "best_ev_api": 10,
                        **{f"best_{n}": b for n, (b, _) in zip(names, presets)},
                        **{f"ev_cost_{n}": c for n, (_, c) in zip(names, presets)}} for m, ev, presets in rows])
    return e, pb


def test_rule_v5_ranks_by_the_largest_cost_of_a_changed_preset_then_more_changes_then_keys():
    same = (10, 0.0)
    e, pb = coach_table([(1, "a", [same, same, same]),
                         (1, "b", [(12, 0.02), same, (13, 0.05)]),
                         (1, "c", [same, same, (12, 0.05)]),
                         (2, "d", [(12, 0.09), same, same]),
                         (2, "e", [(12, 0.04), (12, 0.04), (12, 0.04)])])
    r = F.rank_v5(e, pb, pd.DataFrame({"match_id": [2], "event_id": ["d"]}))
    assert r["event_id"].tolist() == ["b", "c", "e"]
    assert r["coach_cost"].tolist() == [0.05, 0.05, 0.04]
    assert r["n_presets_changed"].tolist() == [2, 1, 3]
    assert r["coach_preset"].iloc[0] == P.README_FIG1_PRESETS.value[2]


def test_rule_v5_needs_the_api_best_by_ev_to_match_and_lists_the_players_to_check():
    e, pb = coach_table([(1, "a", [(12, 0.02), (10, 0.0), (13, 0.03)])])
    row = e.merge(pb).iloc[0]
    assert F.relevant_players(row) == [5, 11, 10, 12, 13]
    pb["best_ev_api"] = 99
    with pytest.raises(RuntimeError, match="best by EV"):
        F.rank_v5(e, pb, pd.DataFrame(columns=["match_id", "event_id"]))


def test_rule_v6_drops_passes_with_a_best_option_in_the_weak_zone_before_ranking():
    same = (10, 0.0)
    e, pb = coach_table([(1, "b", [(12, 0.02), same, (13, 0.05)]),
                         (1, "c", [same, same, (12, 0.05)]),
                         (2, "e", [(12, 0.04), (12, 0.04), (12, 0.04)])])
    pb["weak_zone"] = [True, False, False]
    r, n = F.rank_v6(e, pb, pd.DataFrame(columns=["match_id", "event_id"]))
    assert r["event_id"].tolist() == ["c", "e"] and n == 1


def test_the_weak_zone_needs_both_a_short_pass_and_a_close_defender():
    lc, rc = P.README_FIG1_WEAK_LENGTH_M.value, P.README_FIG1_WEAK_DEF_DIST_M.value
    t = pd.DataFrame({"ball_x": 0.0, "ball_y": 0.0, "dest_x": [lc, lc + 0.01, 1.0, 1.0], "dest_y": 0.0,
                      "def_dist_at_reception_cv": [rc, 1.0, rc + 0.01, 0.5]})
    assert F.in_weak_zone(t).tolist() == [True, False, False, True]


def test_figure_1_is_the_authors_case_when_it_is_among_the_candidates_else_rank_1():
    top = pd.DataFrame({"match_id": [1, 2, 2], "event_id": ["a", "b", "c"], "rank": [1, 2, 3]})
    ch = F.authors_choice(top, (2, "c"))
    assert ch[["rank", "selected_by"]].values.tolist() == [[3, P.README_FIG1_CASE_LABEL.value]]
    assert (ch["captioned_match_id"].iloc[0], ch["captioned_event_id"].iloc[0]) == (2, "c")
    fb = F.authors_choice(top, (9, "z"))
    assert fb["rank"].tolist() == [1] and fb["selected_by"].iloc[0] != P.README_FIG1_CASE_LABEL.value
    assert fb["captioned_event_id"].iloc[0] == "z"
