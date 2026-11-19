import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

import run_all
from conftest import ROOT

spec = importlib.util.spec_from_file_location("compare_v1", ROOT / "tools" / "compare_v1.py")
cmp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp)

CHECK = "step5v9_pass"
PATH = "cache/step5v9_pass_outputs.parquet"


def write_tree(root: Path, d_ev: float, stamp: bool = True, head: str = "abc", stamp_first: bool = False,
               rule: str = "one_se") -> Path:
    f = root / PATH
    f.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"match_id": [1, 1], "event_id": ["1_1", "1_2"], "D_ev": [d_ev, 0.5],
                          "exec_ev": [0.1, 0.2], "Dpct_ev": [0.3, 0.4], "EV_chosen_ev": [0.01, 0.02]})
    if stamp_first and stamp:
        write_stamp(root, head, rule)
        time.sleep(0.05)
    frame.to_parquet(f)
    if stamp and not stamp_first:
        time.sleep(0.05)
        write_stamp(root, head, rule)
    return root


def write_stamp(root: Path, head: str, rule: str) -> None:
    d = root / "cache" / run_all.STAMP_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    settings = {"git_head": head, "code_diff": "", "SELECTION_RULE": rule}
    (d / "other.json").write_text(json.dumps({"command": "pipeline/other.py", "settings": {"git_head": "zzz"}}))
    (d / f"{head}_{rule}.json").write_text(json.dumps({"command": run_all.label(cmp.producer(PATH)), "settings": settings}))


def run(ref: Path, new: Path, level: str, runs: bool = False) -> int:
    return cmp.run(ref, new, level, {CHECK}, require=True, ref_is_run=runs)


def test_every_checked_file_has_a_producing_command_in_the_chain():
    for c in cmp.CHECKS:
        assert cmp.producer(c.path) in [x for _, cs in run_all.STAGES for x in cs], c.name


def test_default_new_tree_is_the_output_dir_of_the_run(tmp_path):
    code = (f"import importlib.util as u; s = u.spec_from_file_location('c', {str(ROOT / 'tools' / 'compare_v1.py')!r}); "
            "m = u.module_from_spec(s); s.loader.exec_module(m); print(m.default_new())")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, OUTPUT_DIR=str(tmp_path)))
    assert Path(r.stdout.strip()) == tmp_path, r.stderr


def test_file_without_a_run_stamp_is_not_a_chain_output(tmp_path, capsys):
    ref = write_tree(tmp_path / "v1", 0.25, stamp=False)
    new = write_tree(tmp_path / "new", 0.25, stamp=False)
    assert run(ref, new, "raw") == 1
    assert "NO STAMP" in capsys.readouterr().out


def test_file_rewritten_after_its_stamp_is_not_a_chain_output(tmp_path, capsys):
    ref = write_tree(tmp_path / "v1", 0.25, stamp=False)
    new = write_tree(tmp_path / "new", 0.25, stamp_first=True)
    assert run(ref, new, "raw") == 1
    assert "NO STAMP" in capsys.readouterr().out


def test_raw_level_reports_the_v1_difference_without_failing(tmp_path, capsys):
    ref = write_tree(tmp_path / "v1", 0.25, stamp=False)
    new = write_tree(tmp_path / "new", 0.30)
    assert run(ref, new, "raw") == 0
    out = capsys.readouterr().out
    assert "DIFF" in out and "D_ev max|d| 0.05" in out


def test_two_runs_of_the_same_code_must_match_exactly(tmp_path):
    a = write_tree(tmp_path / "a", 0.25)
    b = write_tree(tmp_path / "b", 0.25)
    assert run(a, b, "exact", runs=True) == 0
    c = write_tree(tmp_path / "c", 0.25 + 1e-15)
    assert run(a, c, "exact", runs=True) == 1


def test_runs_with_different_switches_are_not_a_reproducibility_check(tmp_path, capsys):
    a = write_tree(tmp_path / "a", 0.25, rule="one_se")
    b = write_tree(tmp_path / "b", 0.25, rule="argmin")
    assert run(a, b, "exact", runs=True) == 1
    assert "CODE DIFFERS" in capsys.readouterr().out


def test_runs_of_different_code_are_not_a_reproducibility_check(tmp_path, capsys):
    a = write_tree(tmp_path / "a", 0.25, head="abc")
    b = write_tree(tmp_path / "b", 0.25, head="def")
    assert run(a, b, "exact", runs=True) == 1
    assert "CODE DIFFERS" in capsys.readouterr().out


RUNS = os.environ.get("AC_REPRO_RUNS", "")


@pytest.mark.skipif(":" not in RUNS, reason="set AC_REPRO_RUNS=<run A>:<run B> (two chain runs of the same commit)")
def test_chain_reproduces_itself():
    a, b = (Path(x) for x in RUNS.split(":", 1))
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "compare_v1.py"), "--ref", str(a), "--new", str(b),
                        "--runs", "--level", "exact", "--require"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
