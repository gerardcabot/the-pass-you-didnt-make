import json
import os
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

import pytest

import run_all
from analytics_cup import evaluate as E
from analytics_cup import params as P
from test_evaluate import build_tree

FAST_RUN_ENV = "AC_TEST_FAST_OUTPUTS"


def fast_commands() -> list[run_all.Cmd]:
    return [c for _, cmds in run_all.build_stages(P.FAST_OVERRIDES.value["V2_N_FOLDS"]) for c in cmds
            if not run_all.fast_skipped(c)]


def api_reads() -> list[str]:
    return [f"{run_all.C}/{P.API_PASS_FILE.value}.parquet", f"{run_all.C}/{P.API_OPTION_FILE.value}.parquet",
            f"{run_all.C}/{P.API_VALUE_FILE.value}.parquet", f"{run_all.C}/{P.API_DEST_FILE.value}.parquet",
            f"{run_all.C}/{P.API_STATE_GLOB.value}", f"{run_all.C}/{P.API_TURN_FILE.value}",
            f"{run_all.C}/{P.API_PLAYERS_FILE.value}.parquet", f"{run_all.O}/{P.API_PERCEPTION_FILE.value}",
            f"{run_all.C}/{P.PI_CTX_FILE.value}.parquet", f"{run_all.C}/{P.API_GOAL_FILE.value}.parquet"]


def test_every_fast_skip_names_a_command_of_the_chain() -> None:
    labels = {run_all.label(c) for _, cmds in run_all.STAGES for c in cmds}
    assert set(P.FAST_SKIP_COMMANDS.value) <= labels


def planned(stdout: str) -> list[str]:
    lines = [re.sub(r"^\[\d+/\d+\] ", "", ln.strip()) for ln in stdout.splitlines()]
    return [ln for ln in lines if ln.startswith(("[run ]", "[skip"))]


def test_a_full_run_plans_every_command() -> None:
    r = subprocess.run([sys.executable, str(run_all.ROOT / "run_all.py"), "--dry-run", "--allow-foreign-files"], capture_output=True, text=True,
                       cwd=run_all.ROOT, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    assert r.returncode == 0, r.stderr
    lines = planned(r.stdout)
    assert len(lines) == sum(len(cmds) for _, cmds in run_all.STAGES)
    assert not [ln for ln in lines if ln.startswith("[skip:fast]")]
    n = len(lines)
    counters = [m.group(1, 2) for ln in r.stdout.splitlines() if (m := re.match(r"\s*\[(\d+)/(\d+)\] \[(?:run |skip)", ln))]
    assert counters == [(str(i), str(n)) for i in range(1, n + 1)]


def test_a_fast_dry_run_skips_only_the_fast_skip_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    from analytics_cup import config
    src = tmp_path / "opendata"
    for mid in P.FAST_MATCHES.value:
        (src / "matches" / str(mid)).mkdir(parents=True)
    (src / "matches.json").write_text(json.dumps([{"id": m} for m in P.FAST_MATCHES.value]), encoding="utf-8")
    monkeypatch.setattr(config, "OPENDATA_DIR", src)
    monkeypatch.setattr(run_all, "FAST_OUT", tmp_path / "fast")
    monkeypatch.setenv("POSE_DERIVED_DIR", str(tmp_path / "pose"))
    monkeypatch.setattr(sys, "argv", ["run_all.py", "--fast", "--dry-run"])
    run_all.main()
    lines = planned(capsys.readouterr().out)
    skipped = [ln.split("  (")[0].removeprefix("[skip:fast] ") for ln in lines if ln.startswith("[skip:fast]")]
    assert skipped == list(P.FAST_SKIP_COMMANDS.value)
    assert len(lines) == len(fast_commands()) + len(skipped)
    assert "[run ] pipeline/step5_v8_perception.py --stage stats  (~6 min)" in lines


def test_fast_chain_declares_every_file_the_api_reads() -> None:
    outs = [o for c in fast_commands() for o in c["outs"]]
    assert not [p for p in api_reads() if not any(fnmatch(o, p) for o in outs)]


def test_fast_chain_runs_the_step5_and_turn_stages() -> None:
    labels = {run_all.label(c) for c in fast_commands()}
    for need in ("pipeline/step5_gate.py --stage final", "pipeline/step3v9_turn.py --stage nodes",
                 "pipeline/step5_v9_turn.py --stage ev", "pipeline/step4_value.py --stage v3states",
                 "pipeline/step5_v8_perception.py --stage stats"):
        assert need in labels, need


def test_the_api_tolerates_a_missing_perception_table(tmp_path: Path) -> None:
    tree = build_tree(tmp_path)
    (tree.outputs / P.API_PERCEPTION_FILE.value).unlink()
    t = E.evaluate_possession(1, event_id="8_1", outputs=tree.outputs, opendata=tree.opendata)
    assert len(t) and t["perception_chosen_scanned"].isna().all()


@pytest.mark.skipif(not os.environ.get(FAST_RUN_ENV), reason=f"{FAST_RUN_ENV} (output folder of run_all.py --fast) not set")
def test_fast_run_feeds_evaluate_possession() -> None:
    out = Path(os.environ[FAST_RUN_ENV])
    for mid in P.FAST_MATCHES.value:
        ps = E._match_table(E._cache_dir(out), int(mid)).drop_duplicates("event_id")
        eid = str(ps.sort_values("frame")["event_id"].iloc[0])
        t = E.evaluate_possession(int(mid), event_id=eid, outputs=out, opendata=out / "opendata")
        assert len(t) and (t.groupby("event_id")["chosen"].sum() == 1).all()
        assert t["d_pass"].notna().any() and t["receiver_name"].notna().all()
    pose = [int(m) for m in P.FAST_MATCHES.value if m in P.ORIENT_POSE_MATCHES.value]
    scanned = [E._match_table(E._cache_dir(out), m)["perception_n_scanned"].notna().any() for m in pose]
    assert pose and all(scanned)
