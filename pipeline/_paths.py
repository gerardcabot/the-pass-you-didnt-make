"""Import first in every pipeline script: puts pipeline/, pipeline/lib/ (library modules of earlier versions that the
final pipeline still imports) and src/ on sys.path. Works because the running script's folder is sys.path[0]."""
import sys
from pathlib import Path

_P = Path(__file__).resolve().parent
for _d in (_P.parent / "src", _P / "lib", _P):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
