import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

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


class _Resp:
    def __init__(self, body: bytes, status: int):
        self.body, self.status = body, status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n: int) -> bytes:
        out, self.body = self.body[:n], self.body[n:]
        return out


def test_download_resumes_a_part_file_with_a_range_request(tmp_path, monkeypatch):
    data = b"0123456789" * 50
    part = tmp_path / "f.part"
    part.write_bytes(data[:120])
    seen = []

    def urlopen(req, timeout):
        seen.append((req.get_header("Range"), timeout))
        start = int(req.get_header("Range").split("=")[1].rstrip("-"))
        return _Resp(data[start:], 206)

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    got = download.download_resumable("http://x", part, len(data))
    assert got == (len(data), hashlib.sha256(data).hexdigest())
    assert seen == [("bytes=120-", P.DATA_DOWNLOAD_TIMEOUT_S.value)]


def test_download_retries_after_a_network_error(tmp_path, monkeypatch):
    data = b"abc" * 100
    calls = []

    def urlopen(req, timeout):
        calls.append(req.get_header("Range"))
        if len(calls) == 1:
            raise download.urllib.error.URLError("reset")
        return _Resp(data, 200)

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    assert download.download_resumable("http://x", tmp_path / "g.part", len(data))[0] == len(data)
    assert calls == [None, None]


def test_skip_pose_env_has_no_pose_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "ROOT", tmp_path)
    download.write_env(tmp_path / "od", None, dry=False)
    assert (tmp_path / ".env").read_text() == f"OPENDATA_DIR={tmp_path / 'od'}\n"


def test_git_failure_shows_stderr(tmp_path):
    import pytest
    with pytest.raises(SystemExit) as e:
        download.git("rev-parse", "HEAD", cwd=tmp_path)
    assert "not a git repository" in str(e.value).lower()


def test_lfs_files_are_fetched_over_https_and_verified_without_git_lfs(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    data = b'{"frame": 0}\n' * 40
    m = tmp_path / "data" / "matches" / "1"
    m.mkdir(parents=True)
    f = m / "1_tracking_extrapolated.jsonl"
    pointer = (f"{P.DATA_LFS_POINTER.value}.github.com/spec/v1\noid sha256:{hashlib.sha256(data).hexdigest()}\n"
               f"size {len(data)}\n")
    f.write_text(pointer)
    urls: list[str] = []

    def urlopen(req: download.urllib.request.Request, timeout: float) -> _Resp:
        urls.append(req.full_url)
        return _Resp(data, 200)

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    download.fetch_lfs_http(tmp_path, download.lfs_pointers(tmp_path / "data"))
    assert f.read_bytes() == data and not download.lfs_pointers(tmp_path / "data")
    assert urls == [P.DATA_OPENDATA_MEDIA_URL.value.format(commit=P.DATA_OPENDATA_COMMIT.value,
                                                           path="data/matches/1/1_tracking_extrapolated.jsonl")]
    f.write_text(pointer.replace(f"size {len(data)}", f"size {len(data) + 1}"))
    with pytest.raises(SystemExit, match="differ from the LFS pointer"):
        download.fetch_lfs_http(tmp_path, [f])
    assert not f.with_name(f.name + ".part").exists()


def test_progress_lines_name_each_file_and_say_when_it_is_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    from dataclasses import replace
    data = b"pose" * 100
    files = {"1.jsonl.zip": (len(data), hashlib.sha256(data).hexdigest()),
             "2.jsonl.zip": (len(data), hashlib.sha256(data).hexdigest())}
    monkeypatch.setattr(P, "DATA_POSE_FILES", replace(P.DATA_POSE_FILES, value=files))
    (tmp_path / "1.jsonl.zip").write_bytes(data)
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda req, timeout: _Resp(data, 200))
    download.fetch_pose(tmp_path, dry=False)
    lines = capsys.readouterr().out.splitlines()
    assert [ln for ln in lines if ln.startswith("[1/2]")][-1] == "[1/2] 1.jsonl.zip: present, size and SHA-256 ok"
    assert [ln for ln in lines if ln.startswith("[2/2]")][-1] == "[2/2] 2.jsonl.zip: downloaded, size and SHA-256 ok"
    assert any(ln.startswith("[2/2] 2.jsonl.zip: download https://") for ln in lines)


def test_download_prints_are_flushed_so_that_a_pipe_shows_them_at_once(capsys: pytest.CaptureFixture[str],
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    flushed: list[bool] = []
    real = print
    monkeypatch.setattr("builtins.print", lambda *a, **k: (flushed.append(k.get("flush", False)), real(*a, **k)))
    download.say("x")
    assert flushed == [True]
