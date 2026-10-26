import hashlib
import importlib.util
import os
import subprocess
import sys

from analytics_cup import params as P
from conftest import ROOT

spec = importlib.util.spec_from_file_location("download", ROOT / "data" / "download.py")
download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


def test_fast_overrides_name_existing_params_and_are_off_by_default():
    assert not P.fast_mode()
    for name, value in P.FAST_OVERRIDES.value.items():
        assert isinstance(getattr(P, name), P.Param), name
        assert getattr(P, name).value != value, name


def test_fast_overrides_apply_under_the_env_flag():
    code = ("from analytics_cup import params as P; "
            "print(all(getattr(P, k).value == v for k, v in P.FAST_OVERRIDES.value.items()), P.fast_mode())")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), **{P.FAST_ENV.value: "1"}))
    assert r.stdout.split() == ["True", "True"], r.stderr


def test_registry_tags_valid():
    assert all(r["tag"] in P.TAGS for r in P.registry())


def test_pose_file_check(tmp_path):
    f = tmp_path / "a.jsonl.zip"
    f.write_bytes(b"x" * 1000)
    digest = hashlib.sha256(b"x" * 1000).hexdigest()
    assert download.file_ok(f, 1000, digest)
    assert not download.file_ok(f, 999, digest)
    assert not download.file_ok(f, 1000, "0" * 64)
    assert not download.file_ok(tmp_path / "missing", 1000, digest)


def test_lfs_pointer_detection(tmp_path):
    m = tmp_path / "matches" / "1"
    m.mkdir(parents=True)
    (m / "1_tracking_extrapolated.jsonl").write_text(P.DATA_LFS_POINTER.value + "/spec/v1\noid sha256:ab\n")
    (tmp_path / "matches" / "2").mkdir()
    (tmp_path / "matches" / "2" / "2_tracking_extrapolated.jsonl").write_text('{"frame": 0}\n')
    assert [p.name for p in download.lfs_pointers(tmp_path)] == ["1_tracking_extrapolated.jsonl"]


def test_download_dry_run_writes_nothing(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "data" / "download.py"), "--dry-run", "--opendata",
                        str(tmp_path / "od"), "--pose", str(tmp_path / "pose")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "clone" in r.stdout and r.stdout.count("download https://huggingface.co/") == len(P.DATA_POSE_FILES.value)
    assert not any(tmp_path.iterdir())
