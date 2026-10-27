# STEP 0.3: reproduce v1.0 from raw data with the final chain (Level 2)

The final chain (`run_all.py` STAGES) runs only the commands that produce the v1.0 numbers. The run-time
selections v1.0 made by running historical versions are frozen in `src/analytics_cup/params.py`
(`STEP4_FINAL_V_SUCCESS`, `STEP4_FINAL_P_FROM_P5`, `STEP5_LEARNED_NMIN`, `STEP5_FINAL_VARIANTS`,
`README_PROFILE_IDS`, `README_FIG1_RANK`, plus the earlier `V4_AVAIL_*`, `STEP1C_CONTACT_WINDOW`,
`STEP5_PROFILE_CI_FORM`, `STEP5_PROFILE_MIN_MATCHES`).

Level 1 (done on the v1.0 caches, same inputs): `step4_final`, `step5v5_pass` (D_ev, exec_ev), `step5v6_final`,
`step5v9_*`, crit3 / crit3c / crit4, CI coverage sim, profiles and `fig1_case_selection.csv` match v1.0; see
`tools/compare_v1.py --level exact` and `tests/test_compare_v1.py`.

## 1. Run (zsh, repo root, about 14-15 h)

```zsh
cd ~/Desktop/z_repos/the-pass-you-didnt-make
git checkout feature/v2-step0-reproducibility
source .venv/bin/activate
python -m pytest -q tests                        # must pass
python run_all.py --dry-run | tail -3            # 66 commands to run
mkdir -p outputs/logs
caffeinate -dimsu python run_all.py 2>&1 | tee outputs/logs/step0_3_full_$(date +%Y%m%d_%H%M).log
```

A clean cache runs everything: git-tracked outputs carry no provenance stamp, so they are regenerated. If the run stops,
re-launch the same command: finished commands are skipped (stamp newer than every upstream stamp). To restart a stage:
`python run_all.py --stages s4 --force` (then the later stages re-run automatically, their stamps are older).

## 2. Expected runtime per stage (v1.0 logs, one desktop CPU, 2 workers; I = inferred)

| stage | commands | minutes |
|---|---|---|
| data | validate_data, step0_load_check | ~2 |
| s1 | step1 (event), step1c bootstrap, contact_tol, step1c | ~40 |
| s2 | step2 event / contact | ~10 (I) |
| s3 | v2 --folds-only, v4 --stage next, unhardcode incoming,sigv,window, v5 avail, v6 features, v7 features (+contest build), contest kappa, **v7 fit C7 --c7-outputs**, auc, v8 slim | ~200 (C7 fit ~170: 17 311 cpu-s / 2 workers + predictions, step3v7_run.log) |
| s4 | step4 all, v2, step5 feas (v3), step5_gate v3final, v3phys .. v3report, final | ~120 (v2 / v3feas / v3pred / v3report: no timing, I) |
| s5 | feas v5, step5_gate final, altprep, altstates, altfit main, altreport main | ~30 (I for alt) |
| pose | pose_extract, orient_gt, orient_model select / cv / report / final / spread, orient_apply spread | ~45 |
| s3v9 | learn, nodes, 5 folds (sequential), summary, step5_v9 ev | ~190 |
| battery | v9 main, v9 sens, summary, v7.4 battery | ~250 |
| profiles | verify, sim, build_profiles (t_cluster, percentile) | ~5 |
| figures | select, fig1, fig2 (+ figures/profile_133498.png) | ~3 |
| video | v8 stats, v8 anim (ej3 GIF), make_video | ~10 |

## 3. Compare with v1.0

```zsh
python tools/compare_v1.py --level raw --require 2>&1 | tee outputs/logs/step0_3_compare.log
cat outputs/step3v7_auc.csv
```

Accept if (v1.0 ran on Windows, Python 3.11.9; the step-3 fits end unconverged, so a from-raw run is approximate):

- `p` (step3v7_option_psuccess) and `p_turn` (step3v9_option_p): max |diff| <= 1e-3 (`COMPARE_V1_RAW_ATOL`);
- AUC on `same_passes_as_skillcorner` = 0.905 at 3 dp (`outputs/step3v7_auc.csv`; v1.0 0.9053, SkillCorner 0.9049);
- the same 100 profile players (`profiles_Dturn.csv` passer_id set; the raw check prints the CI drift, judge it by the
  next point, not by the 3e-11 same-input tolerance);
- every README number equal at its printed precision: Δ log-loss −0.0008 [−0.0019; 0.0005] (`step3v9_crit1.csv`),
  best option changes 9.1 % (`step5_v9_crit4.csv`), Dturn reliability 0.52 and Dturn − D −0.03
  (`step5_v9_main_v4v5.csv`, `step5_v9_crit3c_v4.csv`), risk bias main 0.002 / sens 0.064 (`step5_v9_crit3.csv`),
  n_min 21 / 256 (params, frozen), 12 CIs excluding the mean (build_profiles stdout).

`--level raw` reports a failing check with its max |diff|; checks without a raw tolerance (crit / profile CSVs) are
compared with `COMPARE_V1_RAW_ATOL` per numeric column. Discrete choices that may move from raw (CV bandwidths, K*,
the learned W of the two-sided target: `step4_alt_W.json` must give W_main = 5, else the altfit output name changes)
are the first things to check if a comparison fails.

## Known open issue: `--fast`

`run_all.py --fast` (4 matches, 3 folds) now runs data -> s3 end to end in ~5 min, including the C7-only fit
(`--c7-outputs`). It stops at `step4_value.py --stage all` (a2: HGB stratified early stopping finds a class with one
member on 4 matches). The step-4 v1 / v2 stages were never exercised in fast mode before; the from-raw run does not
depend on this.
