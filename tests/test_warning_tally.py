import warnings

import pytest

import run_all
from analytics_cup.warning_tally import WarningTally, recorded


def noisy(n_first: int, n_second: int) -> None:
    for _ in range(n_first):
        warnings.warn("first", UserWarning)
    for _ in range(n_second):
        warnings.warn("second", RuntimeWarning)


def test_summary_counts_warnings_and_replicates_per_category(capsys: pytest.CaptureFixture[str]) -> None:
    tally = WarningTally()
    for first, second in [(2, 0), (0, 0), (1, 3)]:
        with recorded(tally):
            noisy(first, second)
    assert tally.summary(3) == "RuntimeWarning in 1 of 3 replicates (3 warnings); UserWarning in 2 of 3 replicates (3 warnings)"
    assert tally.summary() == "RuntimeWarning x3; UserWarning x3"
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_nothing_recorded_reads_none() -> None:
    tally = WarningTally()
    with recorded(tally):
        pass
    assert tally.summary(5) == "none"


def test_warnings_are_counted_even_when_the_loop_body_raises() -> None:
    tally = WarningTally()
    with pytest.raises(ValueError), recorded(tally):
        warnings.warn("before the failure", UserWarning)
        raise ValueError("boom")
    assert tally.summary() == "UserWarning x1"


def test_warnings_already_raised_once_are_still_recorded() -> None:
    tally = WarningTally()
    for _ in range(3):
        with recorded(tally):
            warnings.warn("same place, same text", UserWarning)
    assert tally.total["UserWarning"] == 3 and tally.units["UserWarning"] == 3


@pytest.mark.parametrize("seconds, text", [(4.4, "4 s"), (90, "1.5 min"), (3600 * 2 + 600, "2 h 10 min")])
def test_run_all_durations_are_readable(seconds: float, text: str) -> None:
    assert run_all.duration(seconds) == text
