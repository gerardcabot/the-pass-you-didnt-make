from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as tdist

import readme_figures as F


def table(means: list[float], half_widths: list[float], matches: list[int]) -> pd.DataFrame:
    m, h = np.array(means), np.array(half_widths)
    return pd.DataFrame({"passer_id": np.arange(len(m)) + 1, "short_name": [f"P{i}" for i in range(len(m))],
                         "dec_mean": m, "dec_ci_lo": m - h, "dec_ci_hi": m + h, "n_matches": matches,
                         "n_passes": 100, "ci_form": "t_cluster"})


def test_interval_exclusion_matches_the_p_value_against_the_population_mean():
    t = F.profile_tests(table([0.0, 1.0, 2.0, 5.0], [0.5, 3.0, 0.5, 1.0], [3, 4, 5, 6]), 0.95)
    mu = 2.0
    assert t["pop_mean"].iloc[0] == pytest.approx(mu)
    assert t["excludes_mean"].tolist() == [True, False, False, True]
    assert ((t["p_vs_mean"] < 0.05) == t["excludes_mean"]).all()
    se = 0.5 / tdist.ppf(0.975, 2)
    assert t["p_vs_mean"].iloc[0] == pytest.approx(2 * tdist.sf(2.0 / se, 2))


def test_benjamini_hochberg_can_reject_none_of_the_nominal_exclusions():
    t = F.profile_tests(table([0.0, 1.0, 1.0, 1.0, 1.0, 2.0], [0.9] + [0.5] * 4 + [0.9], [3] * 6), 0.95)
    assert int(t["excludes_mean"].sum()) == 2
    assert int(t["bh_reject"].sum()) == 0


def test_other_interval_forms_are_refused():
    with pytest.raises(ValueError):
        F.profile_tests(table([0.0, 1.0], [0.5, 0.5], [3, 3]).assign(ci_form="percentile"), 0.95)


def test_fig2_is_one_axes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seen = []
    monkeypatch.setattr(plt.Figure, "savefig", lambda self, *a, **k: seen.append(len(self.axes)))
    t = F.profile_tests(table([0.0, 1.0, 2.0, 5.0], [0.5, 3.0, 0.5, 1.0], [3, 4, 5, 6]), 0.95)
    F.render_profiles(t, (1, 4), 0.95, tmp_path / "fig2.png")
    assert seen == [1]
