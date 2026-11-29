import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

import build_profiles as B


def test_agreement_is_the_player_spearman_with_a_fisher_interval():
    rng = np.random.default_rng(0)
    dec = rng.normal(size=100)
    tab = pd.DataFrame({"dec_mean": dec, "sens_mean": dec + rng.normal(scale=0.3, size=100)})
    tab.loc[3, "sens_mean"] = np.nan
    a = B.sens_agreement(tab, 0.95).iloc[0]
    d = tab.dropna()
    r = spearmanr(d["dec_mean"], d["sens_mean"])[0]
    assert a["n_players"] == 99 and a["spearman"] == pytest.approx(r)
    half = 1.959964 * np.sqrt((1 + r ** 2 / 2) / 96)
    assert a["ci_lo"] == pytest.approx(np.tanh(np.arctanh(r) - half))
    assert a["ci_hi"] == pytest.approx(np.tanh(np.arctanh(r) + half))
    assert a["ci_lo"] < r < a["ci_hi"]


def test_agreement_is_one_for_a_monotone_sensitivity_without_warnings():
    tab = pd.DataFrame({"dec_mean": np.arange(10.0), "sens_mean": np.exp(np.arange(10.0))})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = B.sens_agreement(tab, 0.95).iloc[0]
    assert (a["spearman"], a["ci_lo"], a["ci_hi"]) == pytest.approx((1.0, 1.0, 1.0))


def test_agreement_needs_four_players():
    with pytest.raises(ValueError):
        B.sens_agreement(pd.DataFrame({"dec_mean": [1.0, 2.0, 3.0], "sens_mean": [1.0, 2.0, 3.0]}), 0.95)


def _passes(n_players: int, matches: int, per_match: int = 6) -> pd.DataFrame:
    means = np.random.default_rng(2).normal(scale=0.3, size=n_players)
    rng = np.random.default_rng(1)
    rows = [(p, m, mu + rng.normal()) for p, mu in enumerate(means) for m in range(matches) for _ in range(per_match)]
    return pd.DataFrame(rows, columns=["passer_id", "match_id", "score"])


@pytest.mark.parametrize("form", ["t_cluster", "percentile"])
def test_rank_interval_contains_the_point_percentile_for_every_player(form):
    df = _passes(100, 2)
    r = B.player_ci(df, "passer_id", "score", pd.Index(range(100)), form, B=1000, seed=0, alpha=0.05)
    assert (r["rank_lo"] <= r["pct_rank"]).all() and (r["pct_rank"] <= r["rank_hi"]).all()
