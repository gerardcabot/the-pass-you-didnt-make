import os
import sys
import time
from pathlib import Path

import pytest

import run_all
from analytics_cup import config
from analytics_cup import params as P


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(config, "OUTPUT_DIR", out)
    monkeypatch.setattr(config, "CACHE_DIR", out / "cache")
    monkeypatch.setattr(config, "POSE_DIR", None)
    return out


def dry_run(monkeypatch: pytest.MonkeyPatch, *flags: str) -> None:
    monkeypatch.setattr(sys, "argv", ["run_all.py", "--dry-run", *flags])
    run_all.main()


def current_settings() -> run_all.Settings:
    return run_all.run_settings(run_all.stage_env(dict(os.environ), False))


def stamp_first_command(started: float) -> None:
    run_all.write_stamp(run_all.STAGES[0][1][0], False, current_settings(), started)


def touch(path: Path, mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_an_empty_folder_passes(folders: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    dry_run(monkeypatch)
    assert "to run" in capsys.readouterr().out


def test_a_missing_folder_passes(folders: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "OUTPUT_DIR", folders / "never_created")
    monkeypatch.setattr(config, "CACHE_DIR", folders / "never_created" / "cache")
    dry_run(monkeypatch)


def test_an_unstamped_file_stops_the_run(folders: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    touch(folders / "cache" / "step3v7_fits.pkl")
    with pytest.raises(SystemExit) as e:
        dry_run(monkeypatch)
    msg = str(e.value)
    assert "1 file(s)" in msg and "step3v7_fits.pkl" in msg and "--allow-foreign-files" in msg


def test_the_flag_accepts_foreign_files(folders: Path, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    touch(folders / "cache" / "step3v7_fits.pkl")
    dry_run(monkeypatch, "--allow-foreign-files")
    out = capsys.readouterr().out
    assert "step3v7_fits.pkl" in out and "to run" in out


def test_the_message_lists_only_the_first_files(folders: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    n = P.RUN_ALL_PREFLIGHT_SHOWN.value + 3
    for i in range(n):
        touch(folders / f"f{i:03d}.csv")
    with pytest.raises(SystemExit) as e:
        dry_run(monkeypatch)
    msg = str(e.value)
    assert f"{n} file(s)" in msg and "and 3 more" in msg
    assert msg.count(".csv") == P.RUN_ALL_PREFLIGHT_SHOWN.value


def test_a_file_older_than_the_oldest_stamp_stops_the_run(folders: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = time.time()
    stamp_first_command(now - 100)
    touch(folders / "fresh.csv", now - 50)
    touch(folders / "cache" / "old.parquet", now - 5000)
    with pytest.raises(SystemExit) as e:
        dry_run(monkeypatch)
    msg = str(e.value)
    assert "1 file(s)" in msg and "old.parquet" in msg and "fresh.csv" not in msg


def test_files_written_since_the_oldest_stamp_pass(folders: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = time.time()
    stamp_first_command(now - 100)
    touch(folders / "inside_tolerance.csv", now - 100 - P.RUN_ALL_MTIME_TOLERANCE_S.value / 2)
    touch(folders / "cache" / "newer.parquet", now - 10)
    dry_run(monkeypatch)


def test_stamps_of_other_settings_do_not_count(folders: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = time.time()
    run_all.write_stamp(run_all.STAGES[0][1][0], False, dict(current_settings(), git_head="other"), now - 100)
    touch(folders / "fresh.csv", now - 50)
    with pytest.raises(SystemExit):
        dry_run(monkeypatch)


def test_files_that_exist_by_design_are_not_foreign(folders: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pose = folders / "pose_raw"
    monkeypatch.setattr(config, "POSE_DIR", pose)
    touch(folders / "logs" / "run.log")
    touch(folders / ".DS_Store")
    touch(folders / P.FAST_OUTPUT_SUBDIR.value / "cache" / "x.parquet")
    touch(pose / "1925299.jsonl.zip")
    touch(folders / "cache" / run_all.STAMP_SUBDIR / "stamp.json")
    dry_run(monkeypatch)


def test_tracked_files_are_not_foreign(tmp_path: Path) -> None:
    kept, other = touch(tmp_path / "kept.csv"), touch(tmp_path / "sub" / "other.csv")
    assert run_all.foreign_files([tmp_path], set(), {kept.resolve()}, None) == [other]
    assert run_all.ROOT / "run_all.py" in run_all.tracked_files()


def test_the_cache_folder_outside_the_output_folder_is_scanned(folders: Path, monkeypatch: pytest.MonkeyPatch,
                                                              tmp_path: Path) -> None:
    cache = tmp_path / "elsewhere"
    monkeypatch.setattr(config, "CACHE_DIR", cache)
    touch(cache / "step3v6_features.parquet")
    with pytest.raises(SystemExit) as e:
        dry_run(monkeypatch)
    assert "step3v6_features.parquet" in str(e.value)


def test_fast_mode_scans_only_its_folder_and_ignores_its_opendata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fast = tmp_path / "fast"
    touch(fast / "opendata" / "matches.json")
    monkeypatch.setattr(run_all, "FAST_OUT", fast)
    settings = current_settings()
    run_all.check_foreign_files(run_all.STAGES, True, settings, False)
    touch(fast / "cache" / "step3v7_fits.pkl")
    with pytest.raises(SystemExit):
        run_all.check_foreign_files(run_all.STAGES, True, settings, False)
    run_all.check_foreign_files(run_all.STAGES, True, settings, True)
