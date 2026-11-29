"""Where the data and the outputs are, resolved from environment variables and a local, untracked `.env` file.

The `.env` file is read from the repository root when the package runs from a source checkout (including
`pip install -e .`), and from the working directory when it is installed as a regular package; there it may only set
LOCATION_VARIABLES. Real environment variables take precedence over `.env`. This module needs no variable to be set:
each accessor names the variable it needs, and the API (analytics_cup.evaluate) takes the same folders as parameters.
"""
import os
from pathlib import Path

LOCATION_VARIABLES = frozenset({"OPENDATA_DIR", "POSE_DIR", "POSE_DERIVED_DIR", "OUTPUT_DIR", "CACHE_DIR"})
SOURCE_ROOT = Path(__file__).resolve().parents[2]
FROM_SOURCE = (SOURCE_ROOT / "src" / "analytics_cup").is_dir()
WORKSPACE = SOURCE_ROOT if FROM_SOURCE else Path.cwd()


def load_dotenv(path: Path, only: frozenset[str] | None = None) -> None:
    """Minimal KEY=VALUE parser (no dependency). Does not override variables already set; `only` limits the keys."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ and (only is None or k in only):
            os.environ[k] = v


load_dotenv(WORKSPACE / ".env", None if FROM_SOURCE else LOCATION_VARIABLES)


def required(name: str, alternative: str = "") -> Path:
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(
            f"{name} is not set. Define it as an environment variable or in {WORKSPACE / '.env'} "
            f"(copy .env.example){alternative}. See data/README.md for how to obtain the data.")
    return Path(v)


def output_dir() -> Path:
    return Path(os.environ.get("OUTPUT_DIR") or (WORKSPACE / "outputs"))
