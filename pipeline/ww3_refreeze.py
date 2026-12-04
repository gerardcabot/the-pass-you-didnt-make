"""Re-freeze after phase A (GATE_when_where_v3.md draft 3, section 5c; command_phaseB.md): once the verdict branch is
merged into the phase A branch, frozen.json is written again for the new HEAD without re-running any scoring.

    python pipeline/ww3_refreeze.py --work W [--v1-out V]

1. Refuses unless the tree is clean and the diff between the phase A commit (the commit of the phase A frozen.json)
   and HEAD changes only WW3_REFREEZE_FREE, tests/, *.md and new parameters (WW3_REFREEZE_ADDITIVE, additions only):
   then no phase A stage can compute anything else at HEAD, and the phase A outputs stay valid.
2. Learns the pool inputs of three verdict rows from the burned pool only (phase A outputs):
   K1b-A1 the Boltzmann lambda (conditional logit of the played receiver over the teammates at the release, point EV);
   K3-tail-hold the real release holds (release - reception, frames) of every planned pool possession;
   W4b the WHEN_SUPPORT_Q support of the f inputs of the played receiver at the release clones.
3. Re-runs ww3_run.py freeze (commit = HEAD), adds those inputs under "checks" and the phase A commit and frozen sha256
   under "refrozen_from", and refuses (restoring the phase A file) if any value phase A froze differs.
The phase A frozen.json is kept as A/frozen_phaseA.json; a second re-freeze compares with it again.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import ww3 as X
import ww3_checks as C
import ww3_run as R
from analytics_cup import params as P

REPO = Path(__file__).resolve().parents[1]
KEY = ["event_id", "player_id"]


def f_inputs(bd: Path) -> pd.DataFrame | None:
    """f inputs of every option of the batch's clones (the Mode 2 build of the batch scratch)."""
    from when_pretest import FEATURES
    f = bd / "scratch" / "outputs" / "cache" / P.API_NEWMATCH_F_INPUTS.value
    if not f.exists():
        return None
    t = pd.read_parquet(f, columns=KEY + FEATURES)
    t["event_id"] = t["event_id"].astype(str)
    return t


def receivers(bd: Path) -> dict[tuple[str, int], str]:
    """(clone event id, played receiver) of every assembled possession of the batch at its release frame."""
    out = {}
    for f in sorted((bd / "res").glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        out[(f"{f.stem}{P.WHEN_CLONE_SEP.value}{int(z['release'])}", int(z["player_id"][int(z["chosen"])]))] = f.stem
    return out


def pool_inputs(work: Path) -> dict:
    from when_pretest import FEATURES
    sets, holds, rows, no_f = [], [], [], []
    for m in P.WW3_POOL.value:
        plan, bl = R.load_plan(work, "A", m)
        holds += (plan["release"] - plan["t0"]).astype(int).tolist()
        for i in range(len(bl)):
            bd = R.mdir(work, "A", m) / f"b{i}"
            for f in sorted((bd / "res").glob("*.npz")):
                z = np.load(f, allow_pickle=False)
                c = (z["kind"].astype(str) == "team") & (z["frame"] == int(z["release"]))
                sets.append((z["ev_v2"][c].astype(float), int(np.flatnonzero(np.flatnonzero(c) == int(z["chosen"]))[0])))
            fi = f_inputs(bd)
            if fi is None:
                no_f.append(f"m{m} b{i}")
                continue
            keys = pd.DataFrame(list(receivers(bd)), columns=KEY)
            rows.append(fi.merge(keys, on=KEY, how="inner"))
    sup = None
    if rows and not no_f:
        real = pd.concat(rows, ignore_index=True).dropna(subset=FEATURES)
        sup = dict(C.support_bounds(real, FEATURES, P.WHEN_SUPPORT_Q.value), n=len(real))
    return dict(lambda_a1=C.boltzmann_lambda(sets), hold_real=holds, f_support=sup, f_support_missing=no_f)


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def frozen_differences(base: dict, new: dict) -> list[str]:
    """Values frozen in phase A that the new freeze changed (its commit and new parameters excepted)."""
    out = [k for k in base if k not in ("commit", "params", "checks", "refrozen_from") and base[k] != new.get(k)]
    out += [f"params.{k}" for k, v in base["params"].items() if new["params"].get(k) != v]
    return out


def refreeze(a: argparse.Namespace) -> None:
    fz, keep = a.work / "frozen.json", a.work / "A" / "frozen_phaseA.json"
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"{REPO} has uncommitted changes")
    if not keep.exists():
        if not fz.exists():
            raise SystemExit(f"{fz} missing: phase A did not freeze")
        shutil.copy2(fz, keep)
    base = json.loads(keep.read_text(encoding="utf-8"))
    head = git("rev-parse", "HEAD")
    probs = C.scoring_diff_problems(REPO, base["commit"], head, P.WW3_REFREEZE_FREE.value, P.WW3_REFREEZE_ADDITIVE.value)
    if probs:
        raise SystemExit(f"re-freeze refused, {base['commit'][:10]}..{head[:10]} could change phase A: " + "; ".join(probs))
    checks = pool_inputs(a.work)
    cwd = Path.cwd()
    os.chdir(REPO)
    try:
        R.stage_freeze(argparse.Namespace(work=a.work, v1_out=a.v1_out, phase="A"))
    finally:
        os.chdir(cwd)
    new = json.loads(fz.read_text(encoding="utf-8"))
    diff = frozen_differences(base, new)
    if diff:
        shutil.copy2(keep, fz)
        raise SystemExit(f"re-freeze refused (phase A file restored): frozen values differ: {diff}")
    new.update(checks=checks, refrozen_from=dict(commit=base["commit"], frozen_sha256=X.sha256_file(keep),
                                                 changed=git("diff", "--no-renames", "--name-only",
                                                             f"{base['commit']}..{head}").split()))
    R.write_json(fz, new)
    lam = checks["lambda_a1"]
    R.log(f"re-frozen at {head}: lambda_A1 {lam['lam']:.3f} (n {lam['n']}, converged {lam['converged']}), "
          f"{len(checks['hold_real'])} pool holds, f support {'missing ' + str(checks['f_support_missing']) if checks['f_support'] is None else 'ok'}")
    print(f"frozen_sha256={X.sha256_file(fz)}")
    print(f"gate_sha256={X.sha256_file(R.GATE) if R.GATE.exists() else 'GATE missing'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--v1-out", type=Path, default=Path(os.environ.get("HOME", "")) / "Desktop/z_repos/where_work/out")
    a = ap.parse_args()
    a.work = a.work.resolve()
    refreeze(a)


if __name__ == "__main__":
    main()
