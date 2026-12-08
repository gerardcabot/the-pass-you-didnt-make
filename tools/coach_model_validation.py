"""Validation of the coach models (analytics_cup.coach) without human labels: simulated coaches with known weights.

    python tools/coach_model_validation.py --outputs <OUTPUT_DIR of a full run>   # -> outputs/coach_model_validation.csv

A separate script, not a run_all.py stage (owner's decision 04-12-2026). The committed CSV comes from the final run
(OUTPUT_DIR tpydm_run_final2: 20 matches, 15 572 passes), seed params.STEP5_SEED; ~1 min on one thread.

On the run's whole option table (every pass, every option: the default choice set of a coach model,
params.API_COACH_MODEL_GUARD), each simulated coach picks by its utility plus standard Gumbel noise (the model
fit_coach_model assumes);
its labels are fitted back with fit_coach_model's estimator (label_power: params.API_COACH_SIM_SIZES labels,
params.API_COACH_SIM_REPS label sets per size). Reported per coach, label spread (every match or a few) and estimator:
mean and SD of the recovered weights, coverage of their cluster-robust intervals, power (interval excludes 0 on the
right side), agreement of the recommended options with the true coach's on the unlabelled passes of the labelled
matches and on the other matches, and labels_needed (the first size whose agreement reaches
params.API_COACH_STABILITY = 0.9), with its sensitivity at targets 0.85 and 0.95 (labels_needed_at_0.85 / _0.95).

Coaches (weights per within-set SD; their absolute size is the coach's consistency, the logit noise has scale 1):
'progress_minded' = EV 1, progression 1, receiver pressure -0.5, P 0 (a zero weight checks the false-positive rate);
'decisive' = the same priorities three times as consistent.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _d in (ROOT / "src", ROOT / "pipeline", ROOT / "pipeline" / "lib"):
    sys.path.insert(0, str(_d))
from analytics_cup import coach as C  # noqa: E402
from analytics_cup import evaluate as E  # noqa: E402
from analytics_cup.dimensions import add_dimension_columns  # noqa: E402

FEATURES = ["ev", "p_success", "progression", "receiver_pressure"]
COACHES = {"progress_minded": {"ev": 1.0, "p_success": 0.0, "progression": 1.0, "receiver_pressure": -0.5},
           "decisive": {"ev": 3.0, "p_success": 0.0, "progression": 3.0, "receiver_pressure": -1.5}}
SPREADS = (None, 4)
NEEDED = {"labels_needed": None, "labels_needed_at_0.85": 0.85, "labels_needed_at_0.95": 0.95}
RUNS = [(coach, spread, "firth") for coach in COACHES for spread in SPREADS] + [("decisive", None, "none")]


def run_table(outputs: Path) -> pd.DataFrame:
    t = E._match_table(outputs / "cache", None)
    return add_dimension_columns(t.assign(passer_name=pd.NA, receiver_name=pd.NA, receiver_number=pd.NA)[E.BASE_COLUMNS])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "coach_model_validation.csv")
    ap.add_argument("--reps", type=int, default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    table = run_table(a.outputs)
    scales = C.feature_scales(table, FEATURES)
    parts = []
    for coach, spread, penalty in RUNS:
        model = C.CoachModel(weights=COACHES[coach], scales=scales, name=coach)
        power = C.label_power(table, model, reps=a.reps, matches=spread, penalty=penalty)
        needed = {col: C.labels_needed(power, target) for col, target in NEEDED.items()}
        parts.append(power.assign(coach=coach, penalty=penalty,
                                  **{col: pd.NA if v is None else v for col, v in needed.items()}))
        print(f"[{time.perf_counter() - t0:6.0f}s] {coach}, matches {spread or 'all'}, {penalty}: labels needed "
              f"{needed}", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out = out[["coach", "penalty", *NEEDED, *C.POWER_COLUMNS]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
