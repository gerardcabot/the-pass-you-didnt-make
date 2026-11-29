"""Download the two data sources at the exact versions used, check them, and write .env if it is absent.

    python data/download.py --dry-run          # print what would be done; no network, no writes
    python data/download.py                    # clone/checkout opendata, download and verify the pose files
    python data/download.py --opendata <dir> --pose <dir>

1. SkillCorner opendata: git clone DATA_OPENDATA_URL into --opendata (default data/opendata), checkout
   DATA_OPENDATA_COMMIT, `git lfs pull` when tracking files are still LFS pointers; without git-lfs each pointer is
   replaced by its object from DATA_OPENDATA_MEDIA_URL, checked against the size and SHA-256 of the pointer.
2. Body pose: every file of DATA_POSE_FILES from DATA_POSE_URL at DATA_POSE_REVISION into --pose (default data/pose);
   a file is kept when its size and SHA-256 match, otherwise downloaded to <name>.part, verified, then renamed.
   Network errors are retried and an interrupted .part file is resumed (DATA_DOWNLOAD_RETRIES / _TIMEOUT_S).
3. .env (repo root): written with OPENDATA_DIR and POSE_DIR (not with --skip-pose) only when it does not exist.
Idempotent: a second run only re-checks. Constants: src/analytics_cup/params.py (DATA_*).
"""
import argparse
import hashlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analytics_cup import params as P  # noqa: E402

CHUNK = P.DATA_DOWNLOAD_CHUNK.value


def say(msg: str) -> None:
    print(msg, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def file_ok(path: Path, size: int, digest: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256(path) == digest


def git(*args: str, cwd: Path | None = None) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed ({r.returncode}):\n{r.stderr.strip()}")
    return r.stdout.strip()


def lfs_pointers(data_dir: Path) -> list[Path]:
    prefix = P.DATA_LFS_POINTER.value.encode()
    found = []
    for f in sorted(data_dir.glob("matches/*/*_tracking_extrapolated.jsonl")):
        with f.open("rb") as fh:
            if fh.read(len(prefix)) == prefix:
                found.append(f)
    return found


def fetch_opendata(clone: Path, dry: bool) -> Path:
    commit = P.DATA_OPENDATA_COMMIT.value
    if not (clone / ".git").exists():
        say(f"clone {P.DATA_OPENDATA_URL.value} -> {clone}")
        if not dry:
            git("clone", P.DATA_OPENDATA_URL.value, str(clone))
    if (clone / ".git").exists():
        head = git("rev-parse", "HEAD", cwd=clone)
        if head != commit:
            say(f"checkout {commit} (HEAD {head})")
            if not dry:
                git("checkout", commit, cwd=clone)
        else:
            say(f"opendata at {commit}: ok")
        pointers = lfs_pointers(clone / "data")
        if pointers and not has_git_lfs():
            say(f"git-lfs is not installed: download {len(pointers)} LFS tracking files over HTTPS")
            if not dry:
                fetch_lfs_http(clone, pointers)
        elif pointers:
            say(f"git lfs pull ({len(pointers)} tracking files are LFS pointers)")
            if not dry:
                git("lfs", "pull", cwd=clone)
        if pointers and not dry:
            left = lfs_pointers(clone / "data")
            if left:
                sys.exit(f"still LFS pointers after the download: {[f.name for f in left]}")
    return clone / "data"


def has_git_lfs() -> bool:
    return subprocess.run(["git", "lfs", "version"], capture_output=True).returncode == 0


def lfs_pointer(path: Path) -> tuple[int, str]:
    """(size, SHA-256) recorded in a Git LFS pointer file."""
    fields = dict(line.split(" ", 1) for line in path.read_text(encoding="utf-8").splitlines() if " " in line)
    return int(fields["size"]), fields["oid"].removeprefix("sha256:")


def fetch_lfs_http(clone: Path, pointers: list[Path]) -> None:
    """Replace every pointer file by its object from DATA_OPENDATA_MEDIA_URL at DATA_OPENDATA_COMMIT, verified
    against the size and SHA-256 of the pointer."""
    for i, f in enumerate(pointers, 1):
        size, digest = lfs_pointer(f)
        url = P.DATA_OPENDATA_MEDIA_URL.value.format(commit=P.DATA_OPENDATA_COMMIT.value,
                                                     path=f.relative_to(clone).as_posix())
        say(f"[{i}/{len(pointers)}] {f.name}: download {url} ({size / 1e6:.0f} MB)")
        part = f.with_name(f.name + ".part")
        got = download_resumable(url, part, size)
        if got != (size, digest):
            part.unlink()
            sys.exit(f"{f.name}: size / SHA-256 {got} differ from the LFS pointer {(size, digest)}")
        part.replace(f)
        say(f"[{i}/{len(pointers)}] {f.name}: downloaded, size and SHA-256 ok")


def fetch_pose(pose_dir: Path, dry: bool) -> Path:
    files = P.DATA_POSE_FILES.value
    for i, (name, (size, digest)) in enumerate(files.items(), 1):
        dst = pose_dir / name
        say(f"[{i}/{len(files)}] {name}: checking ({size / 1e6:.0f} MB)")
        if file_ok(dst, size, digest):
            say(f"[{i}/{len(files)}] {name}: present, size and SHA-256 ok")
            continue
        url = P.DATA_POSE_URL.value.format(revision=P.DATA_POSE_REVISION.value, name=name)
        say(f"[{i}/{len(files)}] {name}: download {url} -> {dst} ({size / 1e6:.0f} MB)")
        if dry:
            continue
        pose_dir.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        got = download_resumable(url, part, size)
        if got != (size, digest):
            part.unlink()
            sys.exit(f"{name}: size / SHA-256 {got} differ from the pinned {(size, digest)}")
        part.replace(dst)
        say(f"[{i}/{len(files)}] {name}: downloaded, size and SHA-256 ok")
    return pose_dir


def download_resumable(url: str, part: Path, size: int) -> tuple[int, str]:
    """Download url into part, resuming an existing part with an HTTP Range request and retrying on network errors
    (DATA_DOWNLOAD_RETRIES, timeout DATA_DOWNLOAD_TIMEOUT_S). Returns (size, SHA-256) of part."""
    for attempt in range(1, P.DATA_DOWNLOAD_RETRIES.value + 1):
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if 0 < have < size else {})
        try:
            if have < size:
                with urllib.request.urlopen(req, timeout=P.DATA_DOWNLOAD_TIMEOUT_S.value) as r:
                    resumed = have > 0 and r.status == 206
                    if have and not resumed:
                        say(f"  server ignored the Range request: restart {part.name}")
                    with part.open("ab" if resumed else "wb") as fh:
                        for block in iter(lambda: r.read(CHUNK), b""):
                            fh.write(block)
            return part.stat().st_size, sha256(part)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == P.DATA_DOWNLOAD_RETRIES.value:
                sys.exit(f"{part.name}: download failed after {attempt} attempts: {e}")
            wait = attempt * P.DATA_DOWNLOAD_BACKOFF_S.value
            say(f"  attempt {attempt} failed ({e}); retry in {wait} s (resumes the .part file)")
            time.sleep(wait)
    raise AssertionError("unreachable")


def write_env(opendata_data: Path, pose_dir: Path | None, dry: bool) -> None:
    env = ROOT / ".env"
    lines = [f"OPENDATA_DIR={opendata_data}"] + ([f"POSE_DIR={pose_dir}"] if pose_dir is not None else [])
    if env.exists():
        say(f"{env} exists: not modified ({', '.join(lines)} are the paths here)")
        return
    say(f"write {env}" + ("" if pose_dir is not None else " without POSE_DIR (--skip-pose: set it before the pose stage)"))
    if not dry:
        env.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--opendata", type=Path, default=ROOT / "data" / "opendata", help="clone folder of SkillCorner/opendata")
    ap.add_argument("--pose", type=Path, default=ROOT / "data" / "pose", help="folder for the pose .jsonl.zip files")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; no network, no writes")
    ap.add_argument("--skip-pose", action="store_true", help="opendata only (the pose files are read by the pose stage)")
    a = ap.parse_args()
    data = fetch_opendata(a.opendata.resolve(), a.dry_run)
    pose = None if a.skip_pose else fetch_pose(a.pose.resolve(), a.dry_run)
    write_env(data, pose, a.dry_run)


if __name__ == "__main__":
    main()
