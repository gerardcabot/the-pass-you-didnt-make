import subprocess
import sys

import pytest

from analytics_cup import params as P
from conftest import ROOT

REF = ROOT / P.COMPARE_V1_REF_DIR.value
CHECKS = "step4_final,step5v5_final,step5v5_pass,step5v6_final,step5v9_pass,step5v9_option,crit4,crit3,crit3c_v4,profile_scores,profile_ci_sim,profiles,profiles_pct,fig1_selection"


@pytest.mark.skipif(not REF.is_dir(), reason="v1.0 reference outputs not present")
def test_chain_outputs_match_v1():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "compare_v1.py"), "--level", "exact", "--only", CHECKS],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
