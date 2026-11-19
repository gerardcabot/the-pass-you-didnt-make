import os
import subprocess
import sys

import pytest

import run_all

SCRIPTS = sorted({c["script"] for _, cmds in run_all.STAGES for c in cmds})


@pytest.mark.parametrize("script", SCRIPTS)
def test_stage_module_imports(script):
    mod = run_all.module_name({"script": script})
    r = subprocess.run([sys.executable, "-c", f"import _paths, {mod}"], cwd=run_all.PIPE, capture_output=True,
                       text=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    assert r.returncode == 0, r.stderr[-2000:]
