"""Model bundle of the run for API Mode 2 (docs/notes/api_mode2.md): every fitted artefact and run-level quantity needed
to evaluate the passes of a match that is not in the run, in one self-contained folder.

    python pipeline/model_bundle.py   # -> <OUTPUT_DIR>/cache/<API_BUNDLE_DIR>/ (manifest.json + copies)

Copies the cache files of params.API_BUNDLE_CACHE_FILES (fold models with {fold} expanded over the run's folds) and the
run-level files of params.API_BUNDLE_RUN_FILES, writes params.API_BUNDLE_CTX_FILE = the step-3 run-level context
(ball physics, playability tables, scalers) that step3v6_diag.setup_all recomputes from every match of the run, and
manifest.json: folds, match ids, settings, code state and the SHA-256 of every file. Refuses to write when a listed
file is missing.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR

CACHE = OUTPUT_DIR / "cache"
BUNDLE = CACHE / P.API_BUNDLE_DIR.value
ROOT = Path(__file__).resolve().parents[1]
T0 = time.perf_counter()


def log(m: str) -> None:
    print(f"[{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_folds() -> dict[int, int]:
    f = pd.read_csv(OUTPUT_DIR / P.STEP4_FOLDS_CSV.value)
    return {int(m): int(k) for m, k in zip(f["match_id"], f["fold"], strict=True)}


def listed_files(folds: list[int]) -> list[tuple[Path, str]]:
    """(source, path inside the bundle) of every file the bundle copies."""
    out = []
    for name in P.API_BUNDLE_CACHE_FILES.value:
        for n in ([name.format(fold=k) for k in folds] if "{fold}" in name else [name]):
            out.append((CACHE / n, f"cache/{n}"))
    out += [(OUTPUT_DIR / n, f"run/{n}") for n in P.API_BUNDLE_RUN_FILES.value]
    return out


def step3_context() -> dict:
    """ballp, play, z_play and scal of the run, from the setup the step 3 v9 folds predict with, and the run's
    trajectory cut (API_BUNDLE_CUT_KEY) as that setup's ball physics computes it."""
    import step3v9_turn as T9
    import step3v2_pass_success as v2
    _, _, ctx, _ = T9.setup()
    cut = v2.classify_trajectories(v2.ball_stage(v2.base_passes())[0])[1]["cut_m"]
    return {**{k: ctx[k] for k in P.API_BUNDLE_CTX_KEYS.value}, P.API_BUNDLE_CUT_KEY.value: cut}


def code_state() -> dict[str, str]:
    def git(*args: str) -> str:
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "pipeline", "src"))}


def main() -> None:
    fold_of = run_folds()
    folds = sorted(set(fold_of.values()))
    files = listed_files(folds)
    missing = [str(s) for s, _ in files if not s.is_file()]
    if missing:
        raise FileNotFoundError(f"model bundle: {len(missing)} listed files are missing: {missing}")
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    (BUNDLE / "cache").mkdir(parents=True)
    (BUNDLE / "run").mkdir()
    for src, rel in files:
        shutil.copy2(src, BUNDLE / rel)
    log(f"copied {len(files)} files")
    with open(BUNDLE / P.API_BUNDLE_CTX_FILE.value, "wb") as fh:
        pickle.dump(step3_context(), fh)
    log("step-3 run-level context written")
    rels = [rel for _, rel in files] + [P.API_BUNDLE_CTX_FILE.value]
    manifest = {"folds": {str(m): k for m, k in sorted(fold_of.items())}, "n_folds": len(folds),
                "settings": {"SELECTION_RULE": P.SELECTION_RULE.value, "V4_BALL_AFTER_T": P.V4_BALL_AFTER_T.value,
                             "PI_CTX": bool(P.PI_CTX.value), "AC_FAST": os.environ.get(P.FAST_ENV.value, "")},
                "code": code_state(), "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                "files": {rel: sha256(BUNDLE / rel) for rel in rels}}
    (BUNDLE / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"model bundle -> {BUNDLE} ({len(rels)} files, {len(folds)} folds)")


if __name__ == "__main__":
    main()
