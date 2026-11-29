"""Record the warnings raised inside a loop and report one summary line per category instead of one message each.

    tally = WarningTally()
    for replicate in range(B):
        with recorded(tally):
            refit(replicate)
    print(tally.summary(B))      # PerfectSeparationWarning in 340 of 1000 replicates (350 warnings)

Nothing is hidden: every warning raised inside `recorded` is counted by category, none is printed.
"""
import warnings
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager


class WarningTally:
    def __init__(self) -> None:
        self.total: Counter[str] = Counter()
        self.units: Counter[str] = Counter()

    def add(self, caught: list[warnings.WarningMessage]) -> None:
        names = [w.category.__name__ for w in caught]
        self.total.update(names)
        self.units.update(set(names))

    def summary(self, n_units: int | None = None, unit: str = "replicates") -> str:
        """'<category> in k of n_units <unit> (m warnings)' per category, or '<category> x m' without n_units."""
        if not self.total:
            return "none"
        if n_units is None:
            return "; ".join(f"{k} x{self.total[k]}" for k in sorted(self.total))
        return "; ".join(f"{k} in {self.units[k]} of {n_units} {unit} ({self.total[k]} warnings)"
                         for k in sorted(self.total))


@contextmanager
def recorded(tally: WarningTally) -> Iterator[None]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        finally:
            tally.add(caught)
