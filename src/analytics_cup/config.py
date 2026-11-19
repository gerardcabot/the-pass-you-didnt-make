"""Data locations. Read from environment variables or from a local, untracked `.env` file at the repo root
(see `.env.example`). Real environment variables take precedence over `.env`.

Required : OPENDATA_DIR (SkillCorner opendata `data/` folder).
Optional : POSE_DIR (folder with <match_id>.jsonl.zip pose files; required only when pose_path() is called),
           POSE_DERIVED_DIR (compact pose npz made by pose_extract.py; default <OUTPUT_DIR>/cache/pose_derived),
           OUTPUT_DIR (default <repo>/outputs), CACHE_DIR (default <OUTPUT_DIR>/cache).
Data files are not redistributed with the repo: see data/README.md.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Minimal KEY=VALUE parser (no dependency). Does not override variables already set."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv(REPO_ROOT / ".env")


def _required(name: str) -> Path:
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(
            f"{name} is not set. Define it as an environment variable or in {REPO_ROOT / '.env'} "
            f"(copy .env.example). See data/README.md for how to obtain the data.")
    return Path(v)


OPENDATA_DIR = _required("OPENDATA_DIR")
POSE_DIR = Path(os.environ["POSE_DIR"]) if os.environ.get("POSE_DIR") else None
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR") or (REPO_ROOT / "outputs"))
CACHE_DIR = Path(os.environ.get("CACHE_DIR") or (OUTPUT_DIR / "cache"))
POSE_DERIVED_DIR = Path(os.environ.get("POSE_DERIVED_DIR") or (CACHE_DIR / "pose_derived"))

TRACKING_FPS = 10
POSE_FPS = 25


def cache_file(stem: str, remap: dict[str, str] | None = None) -> Path:
    """<OUTPUT_DIR>/cache/<stem>.parquet, or the file `remap` substitutes for that stem (the v9 sens world)."""
    return OUTPUT_DIR / "cache" / f"{(remap or {}).get(stem, stem)}.parquet"


def match_dir(match_id: int) -> Path:
    return OPENDATA_DIR / "matches" / str(match_id)


def pose_path(match_id: int) -> Path:
    return _required("POSE_DIR") / f"{match_id}.jsonl.zip"
