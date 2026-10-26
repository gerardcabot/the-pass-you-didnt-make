import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _d in (ROOT, ROOT / "src", ROOT / "pipeline", ROOT / "pipeline" / "lib"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
_EMPTY = tempfile.mkdtemp(prefix="ac_tests_")
os.environ.setdefault("OPENDATA_DIR", _EMPTY)
os.environ.setdefault("POSE_DIR", _EMPTY)
