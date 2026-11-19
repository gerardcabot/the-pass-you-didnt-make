# Robust selection: still ball, paired one-SE rule, out-of-match boosting iterations, compare by provenance

Branch `feature/v2-robust-selection` (base `main` b6d9b0d), not committed. The 11-19 from-raw run differed from v1.0
only by 1-ulp float noise amplified by discrete near-ties. This branch removes the near-ties it can and re-runs the chain
in a clone of the 11-19 run, so the baseline (`football/outputs_run_20261119`) stays untouched. Section 5 reports where
a choice still moves under the measured noise.

## 0. What changed (evidence: section 5)

| fix | code | params |
|---|---|---|
| 1 still ball | `step3v5_frame.incoming_velocity`: an incoming velocity whose implied displacement over the filter window is below half the coordinate step is exactly 0; `step3v4.incoming_angle`: speed 0 -> `th_in` NaN, the existing missing-direction path (`avail_design` cin = 0, `step5_feasibility` cos_in_ot = 0) | `TRACKING_COORD_STEP` (LEARNED per match by `tracking.coordinate_step`; raises if the coordinates are not on a grid or have < 2 distinct values) |
| 2 one-SE rule | `analytics_cup/selection.py`: the simplest candidate whose mean CV loss exceeds the best's by at most one SE of their PAIRED per-fold difference (folds = whole matches / time blocks); < 3 folds -> argmin. Step 4 kernel h, HGB grids (fit, A2, fit3, v3fit, altfit, motion), zone grid / smoothing, press radius; step 3 v9 turn order (2 pose matches -> argmin); orientation config (3 time blocks) | `SELECTION_RULE` (REGLA; env `AC_SELECTION_RULE=argmin` = v1.0 sensitivity, an unknown value raises at import), `SELECTION_RULES`, `SELECTION_SIMPLER` (REGLA, simplicity order per grid) |
| 3 iterations | motion HGB: each inner fit is scored at every iteration on its held-out inner fold; folds that stop early are continued (warm start, same trees) to the longest fit; each grid point stops at the minimum of the fold-weighted mean curve; its score is nested (each fold scored at the count the other folds chose) and feeds both the grid choice and the HGB-vs-OLS choice; final fit with that count, no early stopping. `check_stopped` on every step-4 final-chain HGB | `STEP4_MOTION_ITERATIONS` (REGLA), `STEP4_MOTION_ES_PATIENCE` 1000 and `STEP4_MOTION_HGB_MAX_ITER` 10000 (NUMERIC, raising checks: each mean curve is seen 1000 iterations past its minimum, no fit reaches the cap), `STEP4_HGB_MAX_ITER` check; `ORIENT_HGB_MAXITER` = fixed count 400 (REGLA), early stopping now off in `orient_model.hgb` |
| 4 provenance | `run_all.py`: stamp key and stamp = command + settings (effective SELECTION_RULE, V4_BALL_AFTER_T, every other AC_* switch, git HEAD, hash of uncommitted code under run_all.py / pipeline / src / tools); `is_done` re-runs on any difference. `tools/compare_v1.py`: new tree = `OUTPUT_DIR`; every compared file needs a fresh stamp in its tree (NO STAMP); `--level raw` reports v1.0 differences without failing; `--runs --level exact` needs identical settings (CODE DIFFERS otherwise) | - |

Fix 3 deviates from "raise the cap so that early stopping decides": measured, that makes the motion model worse
(5.3). Early stopping now decides on held-out matches.

## 1. Run (zsh)

```zsh
WT=~/Desktop/z_repos/the-pass-you-didnt-make/.claude/worktrees/agent-ac0d03970ce08a256   # or a checkout of the branch
cd $WT
source ~/Desktop/z_repos/the-pass-you-didnt-make/.venv/bin/activate
cp ~/Desktop/z_repos/the-pass-you-didnt-make/.env .                                    # untracked; OPENDATA_DIR, POSE_DIR
python -m pytest -q tests                                                                # 121 passed, 1 skipped

BASE=~/Desktop/z_repos/the-pass-you-didnt-make/football/outputs_run_20261119
RUN=~/Desktop/z_repos/tpydm_run_robust
cp -cR "$BASE" "$RUN"                     # APFS clone (copy-on-write); on another file system: cp -R
unset AC_BALL_AFTER_T AC_SELECTION_RULE AC_FAST
export OUTPUT_DIR="$RUN" CACHE_DIR="$RUN/cache"
python run_all.py --dry-run | tail -1                                                    # 66 to run, 0 skipped
mkdir -p "$RUN/logs"
caffeinate -dimsu python run_all.py 2>&1 | tee "$RUN/logs/robust_$(date +%Y%m%d_%H%M).log"
```

No `--force` is needed: the clone's stamps were written under other settings (no settings at all), so every command
runs. data / s1 / s2 do not change but are re-run (4 min on this Mac) so that every compared file carries a stamp of
this run. The C7 fit records in the clone (`cache/step3v7_fits.pkl`, same physics and spec) are reused by `--stage fit
--c7-outputs`, which rebuilds the per-option outputs with the new block-D file (the C7 likelihood does not read block D;
block D enters only `write_pass_outputs` and the `report4` diagnostic). Commit the branch before or after the run, not
during it: the stamps record the code state, so a code change mid-run makes the next launch re-run everything.

## 2. Expected runtime (this Mac; baseline = 11-16..11-19 stamps; I = inferred)

| stage | baseline minutes | expected |
|---|---|---|
| data, s1, s2 | 4 | ~4 |
| s3 | 46 (C7 fits 41 of them) | ~10-46 (C7 records reused, I) |
| s4 | 490 (step4 all 49, v2 296 of which motion 264, v3fit 92) | ~520-600: a motion target-fold took 15 min (12 inner fits continued to the longest fit, 4 threads, loaded machine) vs ~13 min in the baseline (I) |
| s5 | 144 (step5_gate final 30, altfit 102) | ~145 |
| pose | 25 | ~25 (no early-stopping split: same iterations) |
| s3v9 | 64 | ~65 |
| battery | 72 | ~72 |
| profiles, figures, video | 3 | ~3 |
| total | ~14 h | ~15-16 h |

Load from other processes stretches every stage (the baseline's v3fit / altfit took 1.5 h each).

## 3. Monitor and resume

```zsh
tail -f "$RUN/logs/"robust_*.log
grep -h "motion fit fold\|v3fit fold\|altfit W\|fit fold\|fit3 fold" "$RUN/logs/"robust_*.log
```

If it stops, re-launch the same command (same environment, same code): commands with a fresh stamp under the same
settings are skipped.

```zsh
export OUTPUT_DIR="$RUN" CACHE_DIR="$RUN/cache"
caffeinate -dimsu python run_all.py 2>&1 | tee -a "$RUN/logs/robust_resume.log"
```

A `RuntimeError` naming `STEP4_HGB_MAX_ITER`, `STEP4_MOTION_HGB_MAX_ITER` or `STEP4_MOTION_ES_PATIENCE` is a check
that fired: raise that constant in `params.py` (a code change: the next launch re-runs from scratch under the new code
state; restrict with `--stages s4,s5,pose,s3v9,battery,profiles,figures,video` plus `--force` on the first of them if
you want to keep s1-s3). Optional sensitivity (v1.0 rule): the same commands with `RUN=~/Desktop/z_repos/tpydm_run_argmin`
and `export AC_SELECTION_RULE=argmin`.

## 4. Compare afterwards

```zsh
unset OUTPUT_DIR CACHE_DIR
V1=~/Desktop/z_repos/the-pass-you-didnt-make/football/football-project/outputs
python tools/compare_v1.py --ref "$V1" --new "$RUN" --level raw --require | tee "$RUN/logs/compare_v1_raw.log"
python tools/compare_v1.py --ref "$BASE" --new "$RUN" --level raw --require | tee "$RUN/logs/compare_baseline_raw.log"
for f in step4_v3_learned.csv alt_learned_W5.csv step4_motion_choice.csv step4_learned.csv step4_v2_learned.csv \
         step4_a2_learned.csv step3v9_learn_select.csv orient_select_1925299.csv orient_select_1996435.csv; do
  echo "== $f"; python -c "import pandas as pd, sys; d = pd.read_csv(sys.argv[1]); print(d[[c for c in d.columns if not c.startswith(('inner', 'innerMSE'))]].to_string(index=False))" "$RUN/$f"
done
for f in step3v7_auc.csv step3v9_crit1.csv step5_v9_crit4.csv step5_v9_main_v4v5.csv step5_v9_crit3c_v4.csv \
         step5_v9_crit3.csv profile_ci_coverage_sim.csv; do
  echo "== $f"; python -c "import pandas as pd, sys; a, b = (pd.read_csv(p) for p in sys.argv[1:]); print(pd.concat({'baseline': a, 'robust': b}, axis=1).to_string())" "$BASE/$f" "$RUN/$f"
done
python -c "
import pandas as pd, sys
a, b = (pd.read_csv(p).set_index('passer_id') for p in sys.argv[1:])
j = a.join(b, lsuffix='_base', rsuffix='_robust', how='outer')
print('profiled players', len(a), '->', len(b), '| common', int(j[['dec_mean_base', 'dec_mean_robust']].notna().all(1).sum()))
print('Spearman dec_mean base vs robust', round(j['dec_mean_base'].corr(j['dec_mean_robust'], method='spearman'), 3))
for s in ('base', 'robust'):
    m = j[f'dec_mean_{s}'].mean()
    print(s, 'CIs excluding the population mean:', int(((j[f'dec_ci_lo_{s}'] > m) | (j[f'dec_ci_hi_{s}'] < m)).sum()))
" "$BASE/profiles/profiles_Dturn.csv" "$RUN/profiles/profiles_Dturn.csv"
```

A README number has changed when the robust estimate falls outside the baseline's 95% interval (or vice versa). Inside
both intervals, the fixes moved it by less than its sampling uncertainty. Reproducibility (two runs of this commit):
`python tools/compare_v1.py --ref "$RUN" --new "$RUN2" --runs --level exact --require`, or
`AC_REPRO_RUNS="$RUN:$RUN2" python -m pytest -q tests/test_compare_v1.py`.

## 5. Evidence (pretests on the 11-19 inputs, OMP_NUM_THREADS=4, scripts in the session scratchpad)

Perturbations: (a) the measured one, v1.0 inputs vs 11-19 inputs; (b) 1-float32-ulp noise on every non-integer
feature (the motion inputs differ by exactly that: v_par 1.5e-8, speed0 6e-8), seeds 1 and 2.

### 5.1 Still ball (fix 1)

- Coordinate step learned on all 20 matches: 0.01 m (0.00999999999999801), grid check passed.
- 1 of 16 059 passes with a velocity window is affected: 1996436 8_681, window [(-0.31, -0.16), (-0.22, -0.07),
  (-0.19, -0.04)], a ball stopping at the last frame (filter output 1.6e-15 m/s on v1.0, 1.1e-16 on 11-19). Under
  2 000 draws of 1-ulp noise the old direction spans -176..179 deg (sd 108 deg); the new speed is 0 in 2 000 of 2 000.
  The next smallest speed is 0.05 m/s = one coordinate step over the window.

### 5.2 One-SE rule (fix 2), paired SE

Why paired: every candidate is scored on the same folds, and the folds differ in difficulty (match level) by more
than the candidates differ. The unpaired SE (the SD of the fold losses / sqrt K) contains that level and is 3-5 x the
paired SE here; with it the band held every radius in every fold and the rule became "always the simplest". The paired
SE is the SE of the quantity the rule compares. It does not make the choices immune: where the candidates are not
distinguishable, the 1-ulp perturbation moves the CV means by about as much as the paired SE.

v3fit press radius (6 radii, 4 inner folds), choice per input (v1.0 / 11-19 / ulp 1 / ulp 2):

| fold | one-SE paired | argmin | paired SE of the differences | nearest band edge (SE units, per input) |
|---|---|---|---|---|
| 0 | 5 / 5 / 1 / 1 | 5 / 5 / 5 / 5 | 0.8-1.2e-6 | 0.41 / 0.01 / 0.34 / 0.01 |
| 1 | 1 / 1 / 1 / 1 | 12 / 12 / 8 / 3 | 1.1-1.8e-6 | 0.28 / 0.28 / 0.15 / 0.03 |
| 2 | 2 / 2 / 1 / 2 | 2 / 2 / 2 / 2 | 1.0-1.7e-6 | 0.06 / 0.06 / 0.06 / 0.38 |
| 3 | 1 / 1 / 2 / 1 | 5 / 2 / 2 / 3 | 1.5-2.4e-6 | 0.45 / 0.27 / 0.05 / 0.37 |
| 4 | 2 / 2 / 1 / 2 | 12 / 12 / 3 / 12 | 1.5-1.9e-6 | 0.04 / 0.04 / 0.02 / 0.41 |

The paired one-SE choice differs from the 11-19 choice under the perturbations in 4 of 5 folds (5 of 15 perturbed
cases); the argmin in 3 of 5 folds (5 of 15). The perturbation moves a candidate's CV mean by up to 3.1e-6, about 2
paired SEs; the chosen radius sits 0.01-0.45 SE from a band edge. The radius is not identified by the CV loss at this
noise level (all six radii lie within 2e-6, 1.3 % of the MSE). Selected radius on the 11-19 inputs: 5 / 1 / 2 / 1 / 2 m
(folds 0-4). Football-wise 1-5 m is the usual pressure distance (a defender within a few metres of the receiver; the
cone count with r = 1-2 m is a passing-lane width); the argmin's 12 m in folds 1 and 4 is not a pressure radius. Share
of states with press_n_r = 0: 0.98 / 0.90 / 0.78 / 0.54 / 0.29 / 0.11 for r = 1 / 2 / 3 / 5 / 8 / 12 (n_def_cone_r = 0:
0.35 / 0.11 / 0.04 / 0.003 / 0 / 0).

V3 HGB grid (12 points) at r = 1 (v1.0 / 11-19 / ulp 1): one-SE (7, 20) in fold 0 on all three; folds 2 and 3 (7, 100)
on all three; folds 1 and 4 (7, 100) / (7, 100) / (7, 20). The argmin moves in fold 1 ((7, 20) vs (7, 5)). Where the rule
moves, it moves between (7, 20) and (7, 100), two neighbouring models, and the deciding gap is 0.03-0.07 SE from the edge.

Motion d_perp, outer fold 2 (the 11-19 flip: 15 -> 7 leaves at inner MSE 2.70347 vs 2.70380), new iteration design,
nested scores; gap = mean loss minus the best's, in paired SEs:

| input | nested MSE 7 / 15 / 31 leaves | iterations | gap 7 / 15 / 31 (SE) | one-SE | out-of-match MSE |
|---|---|---|---|---|---|
| 11-19 | 2.7044 / 2.6906 / 2.6699 | 1075 / 436 / 312 | 12.3 / 3.1 / best | 31 leaves, 312 it | 2.969 |
| ulp 1 | 2.7032 / 2.6834 / 2.6891 | 1297 / 528 / 360 | 2.9 / best / 0.69 | 15 leaves, 528 it | 2.972 |
| ulp 2 | 2.6988 / 2.6868 / 2.6798 | 1321 / 561 / 331 | 8.4 / 5.1 / best | 31 leaves, 331 it | 2.961 |

7 leaves (the 11-19 choice) is excluded in every input; the rule moves between 15 and 31 leaves in 1 of 3 inputs, with
out-of-match MSE 2.961-2.972 against 2.995 for v1.0's model (15 leaves, 1000 rows-split iterations) and 3.044 for
11-19's (7 leaves). The iteration count moves with the noise inside the flat part of the curve.

Step 3 v9 turn-model order: 2 pose matches give a paired SE with 1 degree of freedom, so the rule keeps the argmin
(k = 2, M2, as in v1.0 / 11-19; CRPS M2 0.274790 vs M1 0.274808). Orientation config: 3 time blocks, paired rule; the
per-block losses are new (not in the baseline files), so its stability is not measured here; the 11-19 re-score on a
second subsample already disagreed with the argmin on both matches (`orient_model_select.log`: same winner False).

### 5.3 Boosting iterations (fix 3)

Motion HGB, fold 2, 15 leaves, out-of-match MSE on the held-out fold (`staged_predict`):

| target | rows-split stop (cap 20000) | out-of-match optimum | MSE at 1000 (v1.0 cap) | MSE at the rows-split stop |
|---|---|---|---|---|
| d_par | 1229 | 673 (2.1383) | 2.1505 | 2.1516 |
| d_perp | 1646 | 737 (2.9893) | 2.9952 | 3.0091 |
| ve_par | 1790 | 1723 (1.0220) | 1.0257 | 1.0223 |
| ve_perp | 3999 | 648 (1.7605) | 1.7619 | 1.7915 |

The rows-split validation MSE is 0.87-1.14 against 2.1-3.0 out of match (rows of one pass leak), so letting it decide
overfits (ve_perp +1.7 %). Early stopping on 1-2 held-out training matches then refitting was tried and is too noisy
(d_perp 7 leaves stops at 263, MSE 3.156 vs 3.044). Adopted: mean held-out curve of the 4 inner folds. A patience of 500
with curves cut to the shortest fold left a mean curve still falling at its end once; now folds are continued to the
longest fit (checked equal to a direct long fit) and the minimum must be followed by 1000 observed iterations. The
nested score removes the bias of scoring the iteration count on the folds that chose it, which the HGB-vs-OLS choice
needs (OLS is scored honestly).

Orientation HGB (pose stage): with its row-wise split, early stopping never stopped (4000 of 4000 with cap 4000);
leave-one-match-out mean |error| 18.80 / 18.73 / 18.73 / 18.79 / 18.87 / 18.95 deg at 100 / 200 / 400 / 1000 / 2000 /
4000 iterations, so 400 is at the out-of-match optimum. Now early stopping is off: 400 is a fixed count (REGLA) and the
fit uses all training rows instead of 90 % (a small model change in the pose stage). Learning that count on held-out
time blocks is proposed, not done.

Other step-4 HGBs (V, V3, alt, A2) stop at 45-169 iterations under the 1000 cap (A2 measured: max 85 over 80 fits);
`check_stopped` raises if one ever reaches it.

### 5.4 C7 trajectory label (ground / lofted): a discrete argmax, not changed

`p` is a mixture, (1 - pi) p_ground + pi p_lofted, but `traj` = argmax of the two contributions (equal to it on 100 % of
155 750 options) and it feeds `dest_T`, step 4's lofted flag and the feasibility features. Relative margin r = (lofted -
ground) / (lofted + ground): drift v1.0 vs 11-19 median 3.9e-4, q99 5.5e-3, q99.9 7.3e-3 (max 0.45). 81 labels flip (|r|
median 1.7e-3, max 5.9e-3); 351 options have |r| below the q99 drift and 457 below the q99.9 drift (0.2-0.3 %). A flip
moves dest_T by a median 0.09 s (max 0.42 s). Proposal: use the mixture weight w = pi p_lofted / p instead of the label
(dest_T = (1 - w) T_ground + w T_lofted, lofted flag = w), continuous in r. It changes step 4 states and the
feasibility model, so it needs its own pre-registered check; not done here.

### 5.5 Other grid / argmin selections in the final stages (not changed)

- Step 1c causal-velocity (window, order), contact rule, step 3 v5 unhardcode (incoming filter, mixture K), step 3 v7
  contest kappa cut, profile CI form, A2 window (OOF information gain), alt target W (OOF R2 0.405 vs 0.332): not inner
  CV with fold scores; their outputs (step1c / step2c caches, W = 5) are bit-identical or far from a tie in the 11-19
  run.
- GMM K by BIC (v3feas immediate failures, step 5 v5 label): penalised likelihood, no folds; K = 3 in both runs.
- Step 5 v3 feasibility bandwidths (h_p, h_l): coordinate search on the in-fold training likelihood, no held-out
  score, so no SE; h_p is 6 or 8 by fold. A held-out version needs a CV design: proposed, not done.
- Step 5 v5 model choice: already a CI tie rule (BCa of the log-loss difference, then calibration slope).

## 6. Compare tool: why provenance instead of an exact v1.0 match

`outputs/` in the repo holds the v1.0 report files tracked by git. The old test compared `football/.../outputs` (v1.0)
with `outputs/` at `--level exact`: for the text checks that is v1.0 against itself, and the cache checks were MISSING
(not run), so the test passed without testing the chain. Now a file counts only if the run that produced it stamped it
(`NO STAMP` for `outputs/step5_v9_crit4.csv` and the other tracked files), and after deliberate model changes v1.0 is a
reference to report against, not a target to match. What the chain must guarantee is that it reproduces itself: two
runs with identical settings (code state and switches) compared with `--runs --level exact` (opt-in test
`AC_REPRO_RUNS`).

## 7. Lint note

The new imports of `analytics_cup.selection` sit in the normal import block (after `import _paths`), without
`# noqa`. `tools/compare_v1.py` loads `run_all.py` by path (importlib), without a new sys.path entry. The remaining
`# noqa: E402` lines in those files are pre-existing (the `sys.path.insert(... "src")` pattern of every pipeline script
and of `tools/compare_v1.py`).
