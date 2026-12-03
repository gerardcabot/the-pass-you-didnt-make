import numpy as np
import pandas as pd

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
