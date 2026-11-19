# Decisive C7 refit with the "continue" ball physics

What it tests: C7 re-fitted (physics + layer, 5 folds + full fit, joint contest likelihood) with
`V4_BALL_AFTER_T = "continue"`: after the flight time T the ball keeps moving under the free-ball rolling law measured
from ball kinematics (`step3v2 fit_roll`: quadratic drag + Coulomb rolling resistance, fixed during the fit) and a
lofted ball lands and bounces (`fit_bounce`). The verdict is the pre-registered gate `docs/physics_continue_gate.md`,
computed by `tools/physics_gate.py`. Everything runs in a SEPARATE output directory: the baseline (the finished
from-raw run, `football/outputs_run_20261119`) is only read once (cloned), never written; the main checkout's
`outputs/` (v1.0 tracked outputs, restored) is not used at all.

Safety built into the code:
- `run_all.py` resolves every declared output under `OUTPUT_DIR` (the refit directory), not under the repo.
- `step3v7_fits.pkl` records carry the ball physics they were fitted under (`spec["ball"]`); records of another physics
  (the cloned v1.0 C7 records) are dropped automatically and re-fitted, never reused (`drop_other_physics`).
- Derived fit-cache entries (full predictions, sandwich, numeric checks, power mean, kernel profile) are tagged with
  the physics they were computed under and dropped on mismatch.
- `step3v8_v7slim.pkl` (step 4 and step 3 v9 readers) refuses C7 fits of another physics (no silent mixing downstream).
- The rolling law and the landing coefficients are learned only when the physics needs them, and the rolling-law
  cache is refitted when any of its settings change.

Branch: `feature/v2-physics-continuation`, based on 73fb6dd (the parent of main's merge 574bb03).

## 1. Run (zsh)

```zsh
cd ~/Desktop/z_repos/the-pass-you-didnt-make/.claude/worktrees/agent-afb1a608cc1d1ab07   # or a checkout of this branch
source ~/Desktop/z_repos/the-pass-you-didnt-make/.venv/bin/activate
python -m pytest -q tests                                                                 # must pass

BASE=~/Desktop/z_repos/the-pass-you-didnt-make/football/outputs_run_20261119
REFIT=~/Desktop/z_repos/tpydm_refit_continue
cp -cR "$BASE" "$REFIT"            # APFS clone (copy-on-write, no extra disk); on a non-APFS disk use cp -R
export OUTPUT_DIR="$REFIT" CACHE_DIR="$REFIT/cache" AC_BALL_AFTER_T=continue
python run_all.py --stages s3 --force --dry-run | tail -15                                # 10 commands of stage s3
mkdir -p "$REFIT/logs"
caffeinate -dimsu python run_all.py --stages s3 --force 2>&1 | tee "$REFIT/logs/refit_continue_$(date +%Y%m%d_%H%M).log"
```

## 2. Expected runtime (one desktop CPU, 2 workers; inferred, marked I)

| command | minutes |
|---|---|
| s3 inputs (v2 folds, v4 next, unhardcode, v5 avail, v6 / v7 features) | ~25 (v1.0 logs) |
| first ball-physics setup: free-ball track (20 matches) + rolling-law form selection | ~7 (measured here) |
| contest kappa (continue physics) | ~8 (I) |
| C7 fit `--c7-outputs` | ~280 (I: v1.0 170 min x 1.65 = simulation cost of 'continue' vs v1.0 per likelihood evaluation, 6.4 s vs 3.9 s, outputs/phys_pretest) |
| auc, v8 slim | ~2 |
| total | ~5-5.5 h |

## 3. Monitor and resume

```zsh
tail -f "$REFIT/step3v7_run.log"                    # one line per finished fit job: (C, full, all), (C, cv5, 0..4)
grep -c "cv5" "$REFIT/step3v7_run.log"
```

If it stops, re-launch WITHOUT --force (same environment variables): finished commands are skipped (fresh stamps) and the
C7 fit reuses every finished fold record in `$REFIT/cache/step3v7_fits.pkl` (same physics signature):

```zsh
export OUTPUT_DIR="$REFIT" CACHE_DIR="$REFIT/cache" AC_BALL_AFTER_T=continue
caffeinate -dimsu python run_all.py --stages s3 2>&1 | tee -a "$REFIT/logs/refit_continue_resume.log"
```

## 4. Gate verdict

```zsh
python tools/physics_gate.py --base "$BASE" --cand "$REFIT"     # ~1 min; writes $REFIT/physics_gate*.csv
unset OUTPUT_DIR CACHE_DIR AC_BALL_AFTER_T
```

Prints the paired differences (candidate - baseline) of log-loss, AUC, |calibration slope - 1| and
|mean p - success rate| with match-bootstrap 95% intervals (all executed passes and the SkillCorner subset), the
football-logic diagnostics (lateness deciles, long / lofted / failed passes; reported, not gating) and
`VERDICT: ADOPT continue` or `VERDICT: KEEP rest`.

## 5. If the verdict is ADOPT

Set `V4_BALL_AFTER_T` to "continue" in `src/analytics_cup/params.py` (and append the gate result to its reason and to
the gate's change log), then run the full chain as in READY_step0_3.md (~15 h; every stage from s3 on changes). If it is
KEEP, nothing changes: the default stays "rest" and the baseline run's outputs are final.
