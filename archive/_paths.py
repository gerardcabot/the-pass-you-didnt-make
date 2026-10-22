"""Archived experiments (not part of the final pipeline, nothing in pipeline/ imports them). Same path setup as
pipeline/_paths.py plus this folder, so they can still be run from here."""
import sys
from pathlib import Path

_A = Path(__file__).resolve().parent
for _d in (_A.parent / "src", _A.parent / "pipeline" / "lib", _A.parent / "pipeline", _A):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
