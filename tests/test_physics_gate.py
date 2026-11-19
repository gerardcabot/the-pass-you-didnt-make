import importlib.util

import pandas as pd

from conftest import ROOT

spec = importlib.util.spec_from_file_location("physics_gate", ROOT / "tools" / "physics_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def table(ll_hi: float, auc_hi: float, slope_lo: float, mean_lo: float) -> pd.DataFrame:
    return pd.DataFrame({"metric": ["log_loss", "auc", "abs_slope_minus_1", "abs_mean_p_minus_mean_y"],
                         "lo": [ll_hi - 0.01, auc_hi - 0.01, slope_lo, mean_lo],
                         "hi": [ll_hi, auc_hi, slope_lo + 0.01, mean_lo + 0.01]})


def test_adopt_only_when_every_preregistered_criterion_holds():
    assert gate.verdict(table(-0.001, 0.002, -0.01, -0.01))[0]
    assert not gate.verdict(table(0.0005, 0.002, -0.01, -0.01))[0]
    assert not gate.verdict(table(-0.001, -0.001, -0.01, -0.01))[0]
    assert not gate.verdict(table(-0.001, 0.002, 0.01, -0.01))[0]
    assert not gate.verdict(table(-0.001, 0.002, -0.01, 0.01))[0]
