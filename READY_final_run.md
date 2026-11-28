# Final run: pi' (block D + receiver-pressure spline) as the reference of D

Branch `feature/v2-packaging` (pi' commit 17a8a54, packaging 24d964b, then the four pre-run fixes of section 0b, last
code commit 2089240; launch at the tip of the branch). The adopted change of the pi' stage-2 gate
(`football/pi_receiver_context_2026-11-28/stage2/GATE.md`, ADOPT pi'(K7)) is now a pipeline stage. This file is the
single full run of the branch: one fresh APFS clone of the 11-19 run as `OUTPUT_DIR`, then a comparison of the README
numbers with the 11-19 baseline.

## 0. What changed

| piece | where |
|---|---|
| new stage `step5_gate.py --stage pictx`, last command of s4: block D refitted 5-fold OOF with the pipeline folds (must reproduce `p_avail_oof`, `PI_CTX_REPRO_ATOL`, raises otherwise) plus a restricted cubic spline of D1a = -log(max(nn_def_d, 0.1 m)) with 7 knots at Harrell's quantiles; writes `cache/step5_pi_ctx.parquet` (`p_avail_ctx_oof`) and `step5_pi_ctx_checks.csv` whatever the switch (the switch only picks the file `choice_probs` reads, so the file never holds a mode-dependent column); raises if an option has no `nn_def_d` | `pipeline/step5_gate.py` (`fit_pi_ctx`, `pi_ctx_oof`, `stage_pictx`, `choice_probs`) |
| convergence: L-BFGS-B (`PI_CTX_MAXITER` 2000) then damped Newton steps with the exact Hessian until max \|gradient\| <= `PI_CTX_GTOL` (1e-6); raises after `PI_CTX_NEWTON_MAX` steps. The pretest's warm restarts were measured first on the 11-19 inputs (fold 0): four 2000-iteration restarts left max \|gradient\| 9e-5..4e-4 with the NLL still falling, and after a restart L-BFGS-B's success flag can fire 1e-4 nats/pass short of the optimum (synthetic check), so the flag is not trusted | `clogit_converged` |
| pi of D: `stage_v2build(..., pi_ctx=P.PI_CTX.value)` in `--stage final` (step5v5 files) and `step5_v9_turn --stage ev` (step5v9 files). Battery, profiles, figures and `evaluate_possession` read pi from those files, so they follow. `--stage v3final` keeps block D: it runs before the step-4 states D1a comes from, and step 4 reads only its EV / f columns | `pipeline/step5_gate.py`, `pipeline/step5_v9_turn.py` |
| block-D frame: `step3v5_avail.parquet` now also stores `press_log_dist` and `dist`, the two design inputs that were not cached; scalings and knots moved to `avail_scaling` (same arithmetic) | `pipeline/step3v4_pass_success.py` |
| params: `PI_CTX` (REGLA, on; env `AC_PI_CTX=0` = v1.0 pi, any other value raises), `PI_CTX_STATES` ('ii2', see 1), `PI_CTX_FLOOR_M` 0.1 (REGLA), `PI_CTX_KNOT_Q` (Harrell, REGLA), `PI_CTX_KNOTS` 7 (LEARNED by the stage-2 nested LOFO, frozen), `PI_CTX_MAXITER` / `PI_CTX_GTOL` / `PI_CTX_NEWTON_MAX` / `PI_CTX_ARMIJO` / `PI_CTX_REPRO_ATOL` (NUMERIC), `PI_CTX_FILE`, `PI_CTX_COL` | `src/analytics_cup/params.py` |
| stage graph: the pictx command and its two outputs; `step4_hyp_ii2_succ.parquet` declared as an output of `step4_value --stage v2`; stamps record the effective `PI_CTX` (unset = `AC_PI_CTX=1`) | `run_all.py` |
| tests: spline recovers a known effect; block-D refit = avail-stage OOF bit for bit; switch off feeds the old `p_avail_oof` to `stage_v2build` exactly; `run_settings` records the effective `PI_CTX`; passes without D1a keep block D; capped L-BFGS-B fit finished by Newton at the same optimum; non-convergence raises; env switch; choice source; stage order | `tests/test_pi_ctx.py` |

`step5_gate.py` lines 51 / 135 (`load_options`, `stage_build`) read `p_avail_oof` only for the v1 build (`--stage
build`, not in the final chain); the final chain's pi is `STEP5_V2_CHOICE_COL` in `stage_v2build`, now `choice_probs`.

## 0b. Pre-run fixes on `feature/v2-packaging` (one commit each)

| commit | piece | check on a clone of the 11-19 run |
|---|---|---|
| 2d857f0 | FIGURE_1 rule v3: `README_FIG1_CASE` = (1899585, 8_414), the v1.0 rank 1 the README caption and the video describe, kept while eligible and while rank 1 does not exceed it in a one-sided test at `STEP5_CI_LEVEL` (per-run SD of a regret m = 0.00876 m^0.367 / sqrt(2), LEARNED from v1.0 vs 11-19 by `tools/fig1_regret_noise.py`); else rank 1 + WARNING. New output `figures/fig1_case_choice.csv`; `docs/notes/fig1_selection_rule.md` | gap to rank 1 (1996435 8_445) 0.00105 = 0.49 SD, case kept; rank 3 at 3.0 SD; `fig1_case_selection.csv` byte-identical to BASE |
| d600e48 | O5 vs D player-level Spearman as a declared output `profiles/profiles_Dturn_sens_agreement.csv` (Fisher z, Bonett-Wright), cited by the README (998 words) | 0.981 [0.969; 0.988], 100 players |
| 28b82af | stage group `leak` (last): `step3v9_leak.py --stage p / summary`, `LEAK_MATCHES` (pose matches), `LEAK_LAGS` (2, 4, 6), outputs `cache/step3v9_leak_{states,p}.parquet`, `cache/step3v9_leak_p_checks.csv`, `step3v9_leak_summary.csv`, `step3v9_leak_checks.csv` | 4.5 min; lag 4 excess +0.0037 [+0.0025; +0.0049] (excess_opt +0.0038 [+0.0026; +0.0050]), corr(D, D_lag4) 0.992; 16-11: +0.0037 [+0.0026; +0.0050], 0.991 |
| 2089240 | `step0_load_check.py`: flag count without the pandas downcasting FutureWarning | `step0_load_check.csv` byte-identical to BASE with FutureWarning as error |

After the run: if `figures/fig1_case_choice.csv` says `selected_by = rank1_fallback` (a WARNING line in the log),
FIGURE_1 is no longer the case the README caption and `make_video.py` scene 3 describe. Even when the case is kept,
its caption numbers are v1.0's (P 0.62 -> 0.36, EV 0.087 -> 0.058, best 0.082; the 11-19 run gives 0.62 -> 0.37,
0.087 -> 0.060, 0.081): re-read them from the new `fig1_case.png`.

## 1. Builder check (D1a from the pipeline vs the pretest), 11-19 run outputs, read-only via APFS clone

Same spline (K = 7), same LOFO folds on the 15 dev matches, same holdout, same match bootstrap as stage 2
(scripts in the session scratchpad: `builder_check.py`, `builder_decomp.py`). The harness reproduces stage 2 exactly
(pretest D1a: dev +0.0400 [0.0316, 0.0478], holdout +0.0311).

| D1a source | Spearman with pretest D1a (all options) | median nn_def_d | dLL over block D, dev | holdout | paired vs pretest D1a, dev | holdout |
|---|---|---|---|---|---|---|
| pretest (`dims.parquet`) | 1 | 6.64 m | +0.0400 [0.0316, 0.0478] | +0.0311 [0.0177, 0.0451] | - | - |
| `step4_hyp_ii2_succ` (constant velocity) | 0.9992 (median \|diff\| 0.03 m) | 6.62 m | +0.0399 [0.0320, 0.0486] | +0.0307 [0.0178, 0.0455] | -0.0001 [-0.0004, +0.0002] | -0.0003 [-0.0009, +0.0003] |
| `step4_v3_states_succ_iii` (learned motion) | 0.913 (median \|diff\| 1.8 m) | 4.24 m | +0.0572 [0.0461, 0.0683] | +0.0474 [0.0314, 0.0658] | +0.0172 [0.0141, 0.0201] | +0.0164 [0.0118, 0.0202] |

The `succ_iii` D1a does not reproduce the pretest's: its dLL is larger and the paired CI excludes 0. Why: not the
destination (chosen-option `dest_v2` vs `dest` median 0.008 m; unchosen identical), but the player motion. The pretest
advanced players at constant velocity for the flight time; `succ_iii` uses the learned motion model, which brings
defenders closer to the reception point (median 4.2 m vs 6.6 m), more for unchosen options (4.1 vs 6.6 m) than for
chosen ones (5.5 vs 6.7 m). `hypo3`'s `iii` states equal `v3states`' (max diff 0.02 m), and its `ii2` states are the
pretest's builder. The gate (dLL, battery, reliability) was passed with the constant-velocity D1a, so the pipeline uses
`PI_CTX_STATES = 'ii2'`; `'iii'` is a declared sensitivity whose battery and reliability were never run. Switching to it
is a one-line params change plus a run.

Real-data check of the stage itself on a clone of BASE (after re-running `step3v5 --stage avail` there, 2.1 min, to get the two new avail columns): 4.9 min (5 folds, 2 Newton steps each after L-BFGS-B); block-D refit = `p_avail_oof` exactly (max |diff| 0.0); 0 options without `nn_def_d`, 29 below the floor; OOF mean log p(chosen) over all teammates -1.5075 -> -1.4676 (+0.040); renormalised over M, pipeline pi' vs the pretest's adopted pi' corr 0.9997, median |diff| 0.0006, mean log pi_M(chosen) -1.45689 vs -1.45687 (block D -1.49468). The re-run `p_avail_oof` differs from BASE's by up to 0.022 because the base branch's still-ball fix changes one pass's `th_in` (READY_robust_selection.md), so the full run's block D moves slightly too.

## 2. Run (zsh)

```zsh
WT=~/Desktop/z_repos/the-pass-you-didnt-make/.claude/worktrees/agent-aca5441bf47c0e17c   # or a checkout of the branch
cd $WT
git log --oneline -1                     # the READY commit (tip of feature/v2-packaging); commit nothing during the run
source ~/Desktop/z_repos/the-pass-you-didnt-make/.venv/bin/activate
cp ~/Desktop/z_repos/the-pass-you-didnt-make/.env .                                    # untracked; OPENDATA_DIR, POSE_DIR
export OMP_NUM_THREADS=3
python -m pytest -q tests                                                                # 193 passed, 5 skipped

BASE=~/Desktop/z_repos/the-pass-you-didnt-make/football/outputs_run_20261119
RUN=~/Desktop/z_repos/tpydm_run_pictx
cp -cR "$BASE" "$RUN"                     # APFS clone (copy-on-write); BASE stays untouched
unset AC_BALL_AFTER_T AC_SELECTION_RULE AC_FAST AC_PI_CTX
export OUTPUT_DIR="$RUN" CACHE_DIR="$RUN/cache"
python run_all.py --dry-run | tail -1                                                    # 69 to run, 0 skipped
mkdir -p "$RUN/logs"
caffeinate -dimsu python run_all.py 2>&1 | tee "$RUN/logs/pictx_$(date +%Y%m%d_%H%M).log"
```

No `--force`: the clone's stamps were written under another code state, so every command runs (the C7 fit records in
`cache/step3v7_fits.pkl` are reused by `--stage fit --c7-outputs`, as in the robust-selection run).

## 3. Expected runtime (this Mac; from the 11-16..11-19 stamps of BASE; I = inferred)

| stage | BASE minutes (stamps) | expected |
|---|---|---|
| data, s1, s2 | 4 | ~4 |
| s3 | 46 (C7 fit 42, avail 2.3) | ~10-46 (C7 records reused, I) |
| s4 | 490 (step4 all 49, v2 296, v3final 34, v3states 15, v3fit 92) | ~520-600 (robust-selection motion design, I) + pictx 5 (measured on a clone of BASE) |
| s5 | 143 (step5_gate final 30, altfit 102) | ~145 |
| pose | ~24 (orient; pose_extract has no usable stamp gap) | ~25 |
| s3v9 | 63 (5 folds x 11-13) | ~65 |
| battery | 72 (v9 main 13, sens 14, v7.4 45) | ~72 |
| profiles, figures, video | 3 | ~3 |
| leak (new, last) | - | ~5 (4.5 measured on a clone of BASE) |
| total | ~14 h of compute (the stamps span 68 h because the run was paused 11-17 05:33 .. 11-19) | ~15-16 h |

## 4. Monitor and resume

```zsh
tail -f "$RUN/logs/"pictx_*.log
grep -h "== stage\|\[run \]\|FAILED\|pictx" "$RUN/logs/"pictx_*.log
column -s, -t < "$RUN/step5_pi_ctx_checks.csv" | less -S                                # after s4
grep -h "FIGURE_1\|WARNING" "$RUN/logs/"pictx_*.log                                        # after figures
column -s, -t < "$RUN/step3v9_leak_summary.csv" | less -S                              # after leak
```

If it stops, re-launch the same command with the same environment and code: commands with a fresh stamp under the
same settings are skipped.

```zsh
export OUTPUT_DIR="$RUN" CACHE_DIR="$RUN/cache" OMP_NUM_THREADS=3
caffeinate -dimsu python run_all.py 2>&1 | tee -a "$RUN/logs/pictx_resume.log"
```

A `RuntimeError` from `--stage pictx`:
- `pi' fit not converged after 50 Newton steps`: look at the gradient in the message; raise `PI_CTX_NEWTON_MAX` only if it is still falling;
- `block-D refit does not reproduce p_avail_oof`: the avail file and the refit disagree; do not loosen the tolerance
  before finding out why.
Either is a code change: the next launch re-runs from scratch, or restrict with
`--stages s4,s5,s3v9,battery,profiles,figures,video --force` to keep data..s3 (`--force` re-runs every command of those
stages).

Optional pi-only sensitivity (separates pi' from the robust-selection changes that are also in this branch): clone the
finished run and redo only what reads pi with the v1.0 pi:

```zsh
RUN0=~/Desktop/z_repos/tpydm_run_pictx_off
cp -cR "$RUN" "$RUN0"
export OUTPUT_DIR="$RUN0" CACHE_DIR="$RUN0/cache" AC_PI_CTX=0
caffeinate -dimsu python run_all.py --stages s5,s3v9,battery,profiles,figures --force 2>&1 | tee "$RUN0/logs/pictx_off.log"
unset AC_PI_CTX
```

(about 4.5 h; s3v9 re-runs its turn folds too, which do not read pi.)

## 5. Compare afterwards

```zsh
unset OUTPUT_DIR CACHE_DIR
python tools/compare_v1.py --ref "$BASE" --new "$RUN" --level raw --require | tee "$RUN/logs/compare_baseline_raw.log"
for f in step5_v9_crit3.csv step5_v9_crit3c_v4.csv step5_v9_main_v4v5.csv step5_v9_crit4.csv step5_v74_summary.csv \
         profile_ci_coverage_sim.csv step3v7_auc.csv step3v9_crit1.csv; do
  echo "== $f"; python -c "import pandas as pd, sys; a, b = (pd.read_csv(p) for p in sys.argv[1:]); print(pd.concat({'baseline': a, 'pictx': b}, axis=1).to_string())" "$BASE/$f" "$RUN/$f"
done
python -c "
import pandas as pd, sys
a, b = (pd.read_csv(p).set_index('passer_id') for p in sys.argv[1:])
j = a.join(b, lsuffix='_base', rsuffix='_pictx', how='outer')
print('profiled players', len(a), '->', len(b), '| common', int(j[['dec_mean_base', 'dec_mean_pictx']].notna().all(1).sum()))
print('Spearman dec_mean base vs pictx', round(j['dec_mean_base'].corr(j['dec_mean_pictx'], method='spearman'), 3))
for s in ('base', 'pictx'):
    m = j[f'dec_mean_{s}'].mean()
    print(s, 'CIs excluding the population mean:', int(((j[f'dec_ci_lo_{s}'] > m) | (j[f'dec_ci_hi_{s}'] < m)).sum()))
" "$BASE/profiles/profiles_Dturn.csv" "$RUN/profiles/profiles_Dturn.csv"
python -c "
import numpy as np, pandas as pd, sys
k = ['match_id', 'event_id', 'player_id']
a, b = (pd.read_parquet(p, columns=k + ['pi', 'is_option']) for p in sys.argv[1:])
m = a.merge(b, on=k, suffixes=('_base', '_pictx'))
r = m['is_option_base'].astype(bool)
print('options', len(m), '| corr pi base vs pictx', round(np.corrcoef(m.loc[r, 'pi_base'], m.loc[r, 'pi_pictx'])[0, 1], 4))
" "$BASE/cache/step5v9_option_outputs.parquet" "$RUN/cache/step5v9_option_outputs.parquet"
```

README numbers to re-read against BASE (each with its 95 % interval): reliability of D (period split-half, README
0.52 [0.40; 0.68]; `step5_v9_crit3c_v4.csv` / `step5_v9_main_v4v5.csv`), the battery's risk-bias paired difference
(0.002 [-0.080; 0.084]; `step5_v9_crit3.csv`), O5 vs D player Spearman (0.98 [0.97; 0.99]; `profiles/profiles_Dturn_sens_agreement.csv`), the profile
counts (100 players, 12 with an interval excluding the population mean, median rank interval 76 %;
`profiles/profiles_Dturn.csv`). Expected direction from the gate: reliability up (stage 2: 0.524 -> 0.578, paired +0.054
[0.011, 0.126]), player Spearman D vs D' about 0.97, pass-level corr about 0.99. A README number has changed when the
new estimate falls outside the baseline's 95 % interval (or vice versa); P, EV, AUC and the turn-time numbers do not
read pi and should move only by the robust-selection changes of the base branch. The blind-review numbers are not
re-run.

## 6. Checks already run on this branch (at 2089240)

- `python -m pytest -q tests`: 193 passed, 5 skipped (each of the four fix commits also green on its own).
- `run_all.py --dry-run` with `OUTPUT_DIR` on a fresh APFS clone of BASE: 69 to run, 0 skipped (67 + the 2 leak
  commands).
- `run_all.py --fast` from an empty scratch folder (outputs/fast symlinked to it): 67 commands, 64 run by run_all,
  2 skipped (`FAST_SKIP_COMMANDS`), 16.1 min wall (data..s5 4.4 min; pose..leak 11.7 min, of which leak 3.0 min).
  `pose_extract.py` could not run: the pose drive (`.env` `POSE_DIR`) was not mounted; its two npz were copied from an
  earlier fast tree and the command stamped by hand, then the chain continued. In fast mode FIGURE_1 falls back to rank
  1 with the WARNING (1899585 is not a fast match), which exercises the fallback path.
  `AC_TEST_FAST_OUTPUTS=outputs/fast pytest tests/test_fast_to_api.py`: 7 passed. Mount the pose drive before the full
  run: `pose_extract.py` reads the raw zips.
- Self-review (`/code-review high` on 24d964b..2089240): 10 findings; fixed before the commits were finalised: option
  geometry of every option from the lagged passer, per-run noise (/ sqrt 2) with a one-sided test, noise fitted on all
  passes (the same-bests subset underestimates it), `fig1_case_selection.csv` column order (byte-identical to BASE again),
  `excess_opt` over the option set beside the 16-11 `excess`, empty-subset rows, Spearman = 1 interval, linter
  suppressions and type hints. Not changed: no tolerance on the recomputed baseline P vs `step3v9_opts` (it is
  recorded in `step3v9_leak_checks.csv`: max 3.3e-4, mean 1.3e-6 on BASE; a declared cut would be arbitrary and the
  stamps already force fresh upstream files).
