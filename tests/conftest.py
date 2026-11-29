import os
import sys
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _d in (ROOT, ROOT / "src", ROOT / "pipeline", ROOT / "pipeline" / "lib"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
_EMPTY = tempfile.mkdtemp(prefix="ac_tests_")
os.environ.setdefault("OPENDATA_DIR", _EMPTY)
os.environ.setdefault("POSE_DIR", _EMPTY)


@pytest.fixture
def rule(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    from analytics_cup import params as P

    def set_rule(value: str) -> None:
        monkeypatch.setattr(P, "SELECTION_RULE", replace(P.SELECTION_RULE, value=value))
    return set_rule
