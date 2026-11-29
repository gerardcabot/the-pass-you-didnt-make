import pandas as pd
import pytest

import make_video as MV
from analytics_cup import params as P

COL = P.STEP5_V8_VIDEO_CASE_COLUMN.value


def test_video_gif_is_the_first_drawn_case_with_the_chosen_option_scanned(tmp_path, monkeypatch):
    files = ["ej1_1_a.gif", "ej2_2_b.gif", "ej3_3_c.gif"]
    pd.DataFrame({"file": files, COL: [False, True, True]}).to_csv(tmp_path / "cases.csv", index=False)
    monkeypatch.setattr(MV, "V8", tmp_path)
    assert MV.v8_gif_path() == tmp_path / files[1]


def test_video_gif_needs_a_drawn_case_with_the_chosen_option_scanned(tmp_path, monkeypatch):
    pd.DataFrame({"file": ["ej1_1_a.gif"], COL: [False]}).to_csv(tmp_path / "cases.csv", index=False)
    monkeypatch.setattr(MV, "V8", tmp_path)
    with pytest.raises(ValueError):
        MV.v8_gif_path()


def test_video_gif_needs_cases_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(MV, "V8", tmp_path)
    with pytest.raises(FileNotFoundError):
        MV.v8_gif_path()
