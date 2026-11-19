# Gate: adopt the "continue" ball physics only if the full C7 refit beats C7 (pre-registered)

Written 2026-11-16, before any number of the full C7 refit with `V4_BALL_AFTER_T = "continue"` exists. Only the cheap
pretests (frozen C7 fold physics, `outputs/phys_pretest/`) have been computed. Any later change to this file is appended
under "Change log" with its date and reason; the text above it is not edited.

## What is compared

- Baseline: C7 as produced by the main chain (`V4_BALL_AFTER_T = "rest"`, v1.0 ball physics), file
  `<BASE>/cache/step3v7_pass_diag.parquet` (column `C_p_cal`, out-of-fold calibrated, the README AUC column).
- Candidate: the full C7 refit (all 5 folds and the full fit, physics re-estimated by the joint likelihood) with
  `V4_BALL_AFTER_T = "continue"`, the free-ball rolling law and the lofted landing coefficients LEARNED from ball
  kinematics (`step3v2 fit_roll`, `fit_bounce`; fixed during the fit), `V4_FLIGHT_K = "pass"`, written to a separate
  output directory, file `<CAND>/cache/step3v7_pass_diag.parquet` (same column).
- Sample: every executed pass present in both files with a probability in both, paired by (match_id, event_id); the
  outcomes must be identical in both files.
- Uncertainty: match-clustered bootstrap, 2000 replicates, seed 20261116 (`tools/physics_gate.py`), 95% percentile
  intervals of the paired differences candidate - baseline.

## Decision rule

Adopt "continue" if and only if all of the following hold:

1. Out-of-fold log-loss: the 95% interval of dLL = LL(candidate) - LL(baseline) lies entirely below 0.
2. Discrimination not worse beyond its interval: the 95% interval of dAUC = AUC(candidate) - AUC(baseline) has an upper
   bound >= 0.
3. Calibration not worse beyond its interval:
   - slope: the 95% interval of d|b - 1| (b = slope of the logistic regression of the outcome on logit p) has a lower
     bound <= 0;
   - in the large: the 95% interval of d|mean(p) - mean(y)| has a lower bound <= 0.

Otherwise `V4_BALL_AFTER_T` stays "rest". No fixed threshold enters the rule: every criterion compares the candidate
with the C7 baseline through the interval of the paired difference.

## Reported, not gating

- Same metrics on the passes SkillCorner also scores (`same_passes_as_skillcorner`, the README AUC sample).
- Football-logic diagnostics: mean p vs observed success by receiver-lateness decile (receiver arrival at the
  reception point minus the ball flight time, C7 baseline physics); long (distance >= q75), lofted, into-space
  (receiver run >= q75) and failed passes: dLL with intervals.
- "where" pretest-3 K3 under the candidate physics, if re-run.

## Known limits stated up front

- The baseline is produced by the v1.0 code (receiver-only, chunk-dependent integration horizon); with the frozen C7
  physics the converged per-row horizon changes pass-level p by at most 2e-4 (outputs/phys_pretest), so the baseline is
  not re-fitted.
- One data set (20 matches); the match bootstrap has 20 clusters.

## Change log
- 2026-11-19 (before any refit number): the baseline tree is the finished from-raw run cloned at
  `football/outputs_run_20261119` (the main checkout's `outputs/` now holds the restored v1.0 tracked outputs). Rule
  unchanged.
