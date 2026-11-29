import warnings

import numpy as np
import pandas as pd

import step0_load_check as S


def test_flag_count_treats_missing_as_false_without_a_future_warning():
    s = pd.Series([True, False, None, np.nan, True], dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert S.n_true(s) == 2
    assert S.n_true(pd.Series([True, False, True])) == 2
    assert S.n_true(pd.Series([], dtype=object)) == 0
