# README sources

Where each number in `README.md` comes from (the README body is kept free of source comments).
The draft this was taken from is in git history (`docs/README_draft.md`, commit 6591075).

## Closed numbers and their sources

```
  20 matches, 15 572 open-play passes .............. outputs/step5_gate.md v11.0 §1, v5 caches
  P(success) AUC 0.905 (= SkillCorner xPass) ...... outputs/step3v7_auc.csv (pipeline/step3v7_auc.py; v1.0: step3v7_run.log, same_passes_as_skillcorner 0.9053 / 0.9049)
  D split-half reliability 0.55 [0.45; 0.70] ....... outputs/step5_v5_reliability.csv (ev, D, period, q0.5, 111 passers)
  blind review 11 vs 6, p = 0.166, power 0.23 ...... outputs/step5_gate.md v7.7
  perception subset 1 433 passes, 93.9 % / 72.4 % . outputs/step5_gate.md v8.1
  support reliability 0.71 [0.62; 0.82] ............ outputs/step5_v5_reliability.csv (support v2 q=0.1, period, q0.5)
  turn time: dlogloss -0.0008 [-0.0019; 0.0005] .... outputs/step3v9_crit1.csv (main)
  best-EV option changes in 9.1 % of passes ........ outputs/step5_v9_crit4.csv
  Dturn reliability 0.52 [0.40; 0.68], 111 passers . outputs/step5_v9_main_v4v5.csv (Dturn, V4 rel period)
  Dturn - D reliability -0.03 [-0.08; 0.01] ........ outputs/step5_v9_crit3c_v4.csv (main, period)
  risk bias D - Dturn 0.002 [-0.080; 0.084] ........ outputs/step5_v9_crit3.csv (main)
  loss point MAE gap 0.0009 [0.0008; 0.0011], 1 567  outputs/step4v10_L2.csv (all, V3 model)
  v11: MDE80 0.0013 vs tau_model 0.0007, NO_CONCLOENT outputs/step5_v11_verdict_combined.csv (main, trim)
  O5 vs Dturn player Spearman 0.98 [0.97; 0.99] ... outputs/profiles/profiles_Dturn_sens_agreement.csv (build_profiles.py)
  100 profiled; 12 CIs exclude the mean;
    rank width median 0.76 ......................... outputs/profiles/profiles_Dturn.csv
  bootstrap coverage 0.50-0.86, t 0.95 (m 2-7) ..... outputs/profile_ci_coverage_sim.csv
  Figure 1 case: frozen 1899585 8_414 (rule v3, 28-11;
    v1.0 rank 1 of the turn-time regret, kept while
    within run-to-run noise of rank 1) ............. outputs/figures/fig1_case_choice.csv, fig1_case_selection.csv
    EV 0.087 / 0.058 / 0.082, P 0.62 -> 0.36 (v1.0)  (pipeline/readme_figures.py, docs/notes/fig1_selection_rule.md)
```

## Placeholders resolved on 22-10-2026

| placeholder | resolution | source |
|---|---|---|
| EXTRAPOLATION_SENSITIVITY | not run; stated as such in Limitations (planned: detected only, Monte Carlo shifts of 1, 3, 6 m) | `docs/project_plan.md` (step 7 plan); no step 7 result in `outputs/step5_gate.md` |
| BALL_FAULT_HANDLING | still pending: neither filtered nor flagged; README gives the lower bound 89 / 15 572 (0.57 %, no player within 5 m, turn > 90 deg in 0.3 s) | `outputs/step5_gate.md` v7.7 §3 |
| DATA_DOWNLOAD_COMMAND, PIPELINE_COMMAND | replaced by `data/README.md` and `run_all.py` | `data/README.md`, `run_all.py` |
