"""NW and N1 re-runs of the validation subset (GATE_when_where_v3.md draft 3, section 4b; phase B, after approval).

The WW3_SUBSET_N subset possessions of every validation match are scored again with one setting changed:
  nw   STEP3_V9_Q_NODES = WHEN_NW_Q_NODES (14 against 28), environment AC_WHEN_Q_NODES of every process (the Mode 2
       build included);
  n1   WHERE_EPS_P x WW3_N1_EPS_FACTOR (EPS_P / 2) in the aim gate.
The frozen alpha* and delta and the exact two-round pruning give exact Refs, so the re-run is pruned (rounds r1 / r2),
not exhaustive. ww3_run.py is not changed: its stages run on the work folder W/B/sens/<variant>, which links the
replicate bundles, the maps, D_int, frozen.json and the approval marker of W and holds its own plans (the subset
possessions of W/B/m<M>/plan.json), Mode 2 builds and results. ww3_verdict.py compares them with the main run.

    python pipeline/ww3_sens.py prepare  --variant nw|n1 --work W
    python pipeline/ww3_sens.py build    --variant V --work W --match M [--run R --bundle B]
    python pipeline/ww3_sens.py jobs     --variant V --work W            ("M i" per batch)
    python pipeline/ww3_sens.py point|x|r1|r2|assemble --variant V --work W --match M --batch i [--run --bundle --v1-out]

(x scores nothing here: the re-run has no exhaustive possession; it only marks the round done for assemble.)

Each call re-executes itself once with the environment of its variant and stage (Q nodes; for the batch stages the
batch scratch as OUTPUT_DIR / CACHE_DIR / OPENDATA_DIR / POSE_DERIVED_DIR, as ww3_batch.sh).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

import ww3_run as R
from analytics_cup import params as P

VARIANTS = ("nw", "n1")
LINKS = ("bundles", "maps", "frozen.json", "GATE_APPROVED.txt", "B/dest")
BATCH_STAGES = ("point", "x", "r1", "r2", "assemble")


def sens_work(work: Path, variant: str) -> Path:
    return work / "B" / "sens" / variant


def scratch_env(work: Path, variant: str, match: int, batch: int) -> dict[str, str]:
    s = R.mdir(sens_work(work, variant), "B", match) / f"b{batch}" / "scratch"
    return dict(OUTPUT_DIR=str(s / "outputs"), CACHE_DIR=str(s / "outputs" / "cache"), OPENDATA_DIR=str(s / "opendata"),
                POSE_DERIVED_DIR=str(s / "outputs" / "cache" / "pose_derived"))


def wanted_env(a: argparse.Namespace) -> tuple[dict[str, str], list[str]]:
    """(variables to set, variables to remove) for this call."""
    q = P.WHEN_Q_NODES_ENV.value
    env = {q: str(P.WHEN_NW_Q_NODES.value)} if a.variant == "nw" else {}
    if a.stage in BATCH_STAGES:
        env.update(scratch_env(a.work, a.variant, a.match, a.batch))
    return env, ([] if a.variant == "nw" else [q])


def ensure_env(a: argparse.Namespace) -> None:
    env, drop = wanted_env(a)
    if all(os.environ.get(k) == v for k, v in env.items()) and not any(k in os.environ for k in drop):
        return
    new = {k: v for k, v in os.environ.items() if k not in drop}
    new.update(env)
    os.execve(sys.executable, [sys.executable, *sys.argv], new)


def apply_variant(variant: str) -> None:
    """The one setting of the variant, checked in this process (Q nodes come from the environment at import)."""
    if variant == "nw":
        if P.STEP3_V9_Q_NODES.value != P.WHEN_NW_Q_NODES.value:
            raise SystemExit(f"nw needs STEP3_V9_Q_NODES = {P.WHEN_NW_Q_NODES.value}, got {P.STEP3_V9_Q_NODES.value}")
        return
    if os.environ.get(P.WHEN_Q_NODES_ENV.value):
        raise SystemExit(f"n1 runs with the frozen Q nodes: unset {P.WHEN_Q_NODES_ENV.value}")
    P.WHERE_EPS_P = replace(P.WHERE_EPS_P, value=P.WHERE_EPS_P.value * P.WW3_N1_EPS_FACTOR.value,
                            why=P.WHERE_EPS_P.why + " [N1 re-run]")


def subset_plan(js: dict) -> dict:
    """The plan of the re-run: the subset possessions of the main plan, scored with the pruning rounds."""
    poss = pd.DataFrame(js["possessions"])
    sub = poss[poss["subset"].astype(bool)].assign(subset=False).sort_values("possession").reset_index(drop=True)
    return {**js, "possessions": sub.to_dict("records"), "batches": R.batches_of(sub, P.WHEN_CHUNK_RELEASES.value)}


def prepare(work: Path, variant: str) -> None:
    ws = sens_work(work, variant)
    missing = [name for name in LINKS if not (work / name).exists()]
    if missing:
        raise SystemExit(f"{work}: missing {', '.join(missing)} (run the phase B dest and build stages first)")
    for name in LINKS:
        dst = ws / name
        if not dst.is_symlink():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to((work / name).resolve())
    for m in P.WW3_VALIDATION.value:
        src, dst = R.mdir(work, "B", m), R.mdir(ws, "B", m)
        if (dst / "plan.json").exists():
            continue
        if not (src / "plan.json").exists():
            raise SystemExit(f"{src}: no main plan (run the phase B build first)")
        plan = subset_plan(json.loads((src / "plan.json").read_text(encoding="utf-8")))
        keep = {p["possession"] for p in plan["possessions"]}
        dst.mkdir(parents=True, exist_ok=True)
        c = pd.read_parquet(src / "cands.parquet")
        c[c["event_id"].isin(keep)].to_parquet(dst / "cands.parquet", index=False)
        R.write_json(dst / "plan.json", plan)
        R.log(f"{variant} m{m}: {len(keep)} subset possessions, {len(plan['batches'])} batches")


def jobs(work: Path, variant: str) -> list[tuple[int, int]]:
    ws = sens_work(work, variant)
    return [(int(m), i) for m in P.WW3_VALIDATION.value for i in range(len(R.load_plan(ws, "B", m)[1]))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "build", "jobs", *BATCH_STAGES])
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--match", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--run", type=Path, default=Path(os.environ.get("HOME", "")) / "Desktop/z_repos/tpydm_run_final2")
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--v1-out", type=Path, default=Path(os.environ.get("HOME", "")) / "Desktop/z_repos/where_work/out")
    a = ap.parse_args()
    a.work = a.work.resolve()
    if a.stage in ("build", *BATCH_STAGES) and a.match is None or a.stage in BATCH_STAGES and a.batch is None:
        raise SystemExit(f"{a.stage} needs --match" + (" and --batch" if a.stage in BATCH_STAGES else ""))
    ensure_env(a)
    apply_variant(a.variant)
    R.guard("B", a.match, a.work)
    if a.stage == "prepare":
        prepare(a.work, a.variant)
        return
    if a.stage == "jobs":
        print("\n".join(f"{m} {i}" for m, i in jobs(a.work, a.variant)))
        return
    ns = argparse.Namespace(phase="B", work=sens_work(a.work, a.variant), match=a.match, batch=a.batch, run=a.run,
                            bundle=a.bundle or a.run / "cache" / "model_bundle", v1_out=a.v1_out,
                            round=a.stage if a.stage in ("x", "r1", "r2") else None)
    {"build": R.stage_build, "point": R.stage_point, "x": R.stage_reps, "r1": R.stage_reps, "r2": R.stage_reps,
     "assemble": R.stage_assemble}[a.stage](ns)


if __name__ == "__main__":
    main()
