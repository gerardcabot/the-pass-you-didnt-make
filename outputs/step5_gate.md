# Step 5: expected value of every option, minimal three outputs, and the FAILURE GATE

## 0. Pre-registered gate (written 18-10-2026, BEFORE any step 5 number was computed)

Failure criterion (plan 1.2): if the decomposition adds nothing that SkillCorner's EPV (`pass_epv_total`,
`possession_epv_*`) or xPass (`xpass_completion`) does not already show, there is no project.

Common machinery (all REGLA in the `STEP5_` block of `params.py`):
- Every CI is a match-bootstrap percentile CI (B = 1000, 95%): matches are resampled, every player score is recomputed
  from the resampled passes (duplicated matches count twice). The conditional references of the support verdict and
  the kernel width h are fitted once, not inside the bootstrap.
- **Split-half reliability** of a player-level score = Spearman-Brown corrected Pearson correlation, across players,
  of the score computed on the player's period-1 passes vs his period-2 passes (main split). Sensitivity split: odd vs
  even matches of the player (players with ≥ 2 matches).
- **Minimum count n_min** per player-half: the median of the per-player-half counts among players present in both
  halves (learned from the data; computed separately for passer units and off-ball-option units); sensitivity at the
  25% and 75% quantiles.
- Player SkillCorner aggregates (means over the player's passes): `pass_epv_total` (EPV added), `xpass` (targeted
  `xpass_completion`), `succ_minus_xpass` (completion over expected), `possession_epv_for_start`.

Criteria, evaluated for the main variant (ii) and reported for (iii), (i) and the zone-baseline V:

- **G1, not collinear.** Both must hold for the player decision score:
  - G1a: rel(decision) − R²_oof > 0, CI excluding 0, where R²_oof is the out-of-fold (5-fold over players) R² of the
    player decision score predicted linearly from the four SC aggregates. That is, SC explains less than all of the
    reliable variance. (The literal "upper CI of R² below 1" is also reported, but it is nearly vacuous.)
  - G1b: the split-half reliability of the decision score **residualised** on the SC aggregates (OLS fitted within each
    half) is > 0, CI excluding 0: the part SC does not explain is distinguishable from noise across players.
- **G2, reliable.** Split-half reliability > 0, CI excluding 0, separately for the player decision score, the player
  execution score and the player support score (off-ball teammate unit). Reported at the three n_min levels and both
  splits; the gate uses main split and main n_min.
- **G3, different rankings.** d = sqrt(ρ_ours · ρ_SC) − ρ_cross > 0, CI excluding 0, where ρ_ours and ρ_SC are the
  split-half Spearman correlations of our decision score and of the SC EPV score (player mean `pass_epv_total`), and
  ρ_cross is the mean of the two cross-half Spearman correlations (ours half 1 vs SC half 2 and vice versa). This is
  "the rank correlation is below its split-half ceiling" with cross-half estimation, so shared within-half noise cannot
  inflate it. Also reported against the xPass score (player mean `succ_minus_xpass`).
- **G4, sanity (not pass/fail).** A stratified case list (top and bottom decision percentiles, top and bottom execution,
  ahogado and yermo verdicts) with match_id, event_id and frame, for the user to review on video.

Pre-registered verdict (main variant ii):
- **CONTINUE** if G1 (a and b), G2 (all three outputs) and G3 pass, pending the user's G4 review.
- **REORIENT** if at least one output passes G2 but not every criterion above passes: the project is rebuilt around the
  outputs that pass.
- **STOP** (and consult) if no output passes G2, or if the decision score fails both G1 and G3 while execution and
  support fail G2.

Also pre-registered (rules, not thresholds):
- Kernel width h: chosen on the grid (0.5 … 40 m, ∞ = unweighted) to maximise the split-half reliability of the player
  decision score (main split, main n_min), per variant. The profile is called flat if the CI of rel(h*) − rel(∞)
  includes 0. Because h* is chosen to maximise the quantity G2 tests, G2 for the decision score is also reported at
  h = ∞ (no selection).
- p_avail (step 3 block D executability) is a diagnostic only. It enters the kernel weights (w · p_avail) only as a
  sensitivity, and would be adopted only if the reliability gain over the main weighting has a CI excluding 0.
- Support verdict: "no good option" if max_j EV_j is below the q-th conditional quantile of max EV given the ball zone
  (x, |y|), fitted out of fold (step 3 match folds, HGB quantile loss); q = 0.10 main, 0.05 and 0.20 sensitivity.
  A viable line is an option with p ≥ the OOF conditional median of the p of the options players actually chose.
  Ahogado = verdict and number of viable lines below its OOF conditional median; yermo = verdict otherwise.
  Player support score (off-ball unit): the share of the team's passes, while the player is an off-ball option,
  in which his option's EV clears the same reference (he offered a good option). Sensitivity: the verdict rate of the
  passes in which he is an off-ball option (team-level share).

<!-- RESULTS BELOW ARE WRITTEN BY scripts/step5_gate.py --stage report -->

_Results generated 2026-10-18 20:10 by `scripts/step5_gate.py --stage report`. Every number below is [MEASURED] from `outputs/step5_*.csv`._

## 1. Definitions as implemented

- EV_j = p_j V_success_j + (1 − p_j) V_loss_j per option (10 teammates per pass); p = step3v7 C7 OOF calibrated `p`; V from `step4_option_values.parquet`: **(ii) = `V_*_ii2`** (the step 4 v2 refit, without density kernel, of the accepted constant-velocity variant; the current V), (iii) = `V_*_iii`, (i) = `V_*_i2`, zone = `Zsmooth_*_v2` (smooth zone baseline at the iii destination / loss point; loss column sign-flipped here).
- Decision = weighted mid-rank percentile of the chosen option's EV among the other 9 options, Gaussian weights in |dist_j − dist_chosen| with learned width h* (∞ = unweighted).
- Execution = real value − EV_chosen; real value = OOF V (zone: OOF Zsmooth) at the step 2c reception state for successful passes; otherwise the next player_possession state, +V if the passer's team keeps it, −V if the opponent has it.
- Support: verdict = max EV < OOF conditional q-quantile of max EV given ball (x, |y|); viable line = p ≥ OOF conditional median of chosen-option p; ahogado = verdict and n_viable < OOF conditional median of n_viable; yermo = other verdicts. Player support score = share of passes (as off-ball option) in which his option's EV clears the reference.

Real value source counts:

| real_src | count |
|---|---|
| reception | 13132 |
| next_opponent | 1863 |
| next_same_team | 577 |

## 2. Descriptives

| variant | h* | mean pct (h*) | share chosen = max EV | mean EV chosen | mean max EV | mean real | mean execution | sd execution | verdict rate q0.05 | verdict rate q0.1 | verdict rate q0.2 | ahogado share of verdicts q0.05 | ahogado share of verdicts q0.1 | ahogado share of verdicts q0.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ii2 | inf | 0.5975 | 0.1247 | 0.01256 | 0.02544 | 0.01314 | 0.0005838 | 0.0172 | 0.05581 | 0.1038 | 0.2059 | 0.9137 | 0.8794 | 0.7786 |
| iii | inf | 0.6212 | 0.1313 | 0.01185 | 0.02339 | 0.01314 | 0.001291 | 0.017 | 0.0542 | 0.1029 | 0.2049 | 0.9159 | 0.889 | 0.7791 |
| i2 | inf | 0.6325 | 0.145 | 0.01323 | 0.02521 | 0.01314 | -8.547e-05 | 0.01759 | 0.05651 | 0.105 | 0.2052 | 0.9 | 0.8642 | 0.7415 |
| zone | inf | 0.6608 | 0.1781 | 0.0105 | 0.0181 | 0.01203 | 0.001524 | 0.01534 | 0.05503 | 0.1054 | 0.2013 | 0.9568 | 0.9165 | 0.8274 |

## 3. Kernel width: reliability profile (decision, main split, main n_min)

| variant | h | rel_SB | lo | hi | n_players |
|---|---|---|---|---|---|
| ii2 | 0.5 | 0.371 | -0.1728 | 0.4938 | 111 |
| ii2 | 1 | 0.3946 | -0.1171 | 0.4894 | 111 |
| ii2 | 2 | 0.4183 | -0.03397 | 0.5105 | 111 |
| ii2 | 3 | 0.4499 | 0.04935 | 0.5511 | 111 |
| ii2 | 5 | 0.5323 | 0.2199 | 0.6134 | 111 |
| ii2 | 8 | 0.6446 | 0.379 | 0.6991 | 111 |
| ii2 | 12 | 0.7458 | 0.5409 | 0.7831 | 111 |
| ii2 | 18 | 0.8167 | 0.6711 | 0.8437 | 111 |
| ii2 | 27 | 0.8545 | 0.7394 | 0.8717 | 111 |
| ii2 | 40 | 0.8723 | 0.772 | 0.8849 | 111 |
| ii2 | inf | 0.8882 | 0.8007 | 0.8969 | 111 |
| ii2 | h*=inf minus inf | 0 | 0 | 0 |  |
| iii | 0.5 | 0.368 | -0.1696 | 0.4562 | 111 |
| iii | 1 | 0.3937 | -0.1526 | 0.4661 | 111 |
| iii | 2 | 0.4104 | -0.06509 | 0.4899 | 111 |
| iii | 3 | 0.4289 | 0.006102 | 0.5136 | 111 |
| iii | 5 | 0.5019 | 0.1422 | 0.5897 | 111 |
| iii | 8 | 0.6108 | 0.3225 | 0.6763 | 111 |
| iii | 12 | 0.7091 | 0.4873 | 0.7525 | 111 |
| iii | 18 | 0.7815 | 0.6176 | 0.8108 | 111 |
| iii | 27 | 0.8242 | 0.6898 | 0.8444 | 111 |
| iii | 40 | 0.8462 | 0.7233 | 0.8612 | 111 |
| iii | inf | 0.8666 | 0.7548 | 0.878 | 111 |
| iii | h*=inf minus inf | 0 | 0 | 0 |  |
| i2 | 0.5 | 0.3578 | -0.2098 | 0.4441 | 111 |
| i2 | 1 | 0.3814 | -0.1564 | 0.4606 | 111 |
| i2 | 2 | 0.3983 | -0.0841 | 0.4745 | 111 |
| i2 | 3 | 0.4131 | -0.04455 | 0.4977 | 111 |
| i2 | 5 | 0.4754 | 0.09797 | 0.5618 | 111 |
| i2 | 8 | 0.577 | 0.2587 | 0.6482 | 111 |
| i2 | 12 | 0.6786 | 0.4431 | 0.72 | 111 |
| i2 | 18 | 0.7599 | 0.58 | 0.7853 | 111 |
| i2 | 27 | 0.8093 | 0.6592 | 0.8239 | 111 |
| i2 | 40 | 0.8345 | 0.6978 | 0.8443 | 111 |
| i2 | inf | 0.8577 | 0.7333 | 0.8635 | 111 |
| i2 | h*=inf minus inf | 0 | 0 | 0 |  |
| zone | 0.5 | 0.4181 | 0.04515 | 0.571 | 111 |
| zone | 1 | 0.4608 | 0.07156 | 0.5982 | 111 |
| zone | 2 | 0.4921 | 0.1246 | 0.6178 | 111 |
| zone | 3 | 0.5052 | 0.1525 | 0.6301 | 111 |
| zone | 5 | 0.5604 | 0.229 | 0.6678 | 111 |
| zone | 8 | 0.6373 | 0.3444 | 0.7251 | 111 |
| zone | 12 | 0.7072 | 0.4723 | 0.771 | 111 |
| zone | 18 | 0.7597 | 0.5805 | 0.8063 | 111 |
| zone | 27 | 0.7927 | 0.6428 | 0.8285 | 111 |
| zone | 40 | 0.8118 | 0.6746 | 0.8431 | 111 |
| zone | inf | 0.8319 | 0.708 | 0.8586 | 111 |
| zone | h*=inf minus inf | 0 | 0 | 0 |  |

Learned constants:

| name | value | why |
|---|---|---|
| STEP5_LEARNED_NMIN_passer_period_q0.25 | 11 | quantile 0.25 of per-player min(half count), 211 players in both halves |
| STEP5_LEARNED_NMIN_passer_period_q0.5 | 21 | quantile 0.5 of per-player min(half count), 211 players in both halves |
| STEP5_LEARNED_NMIN_passer_period_q0.75 | 39 | quantile 0.75 of per-player min(half count), 211 players in both halves |
| STEP5_LEARNED_NMIN_offball_period_q0.25 | 154 | quantile 0.25 of per-player min(half count), 211 players in both halves |
| STEP5_LEARNED_NMIN_offball_period_q0.5 | 256 | quantile 0.5 of per-player min(half count), 211 players in both halves |
| STEP5_LEARNED_NMIN_offball_period_q0.75 | 395 | quantile 0.75 of per-player min(half count), 211 players in both halves |
| STEP5_LEARNED_NMIN_passer_oddeven_q0.25 | 9 | quantile 0.25 of per-player min(half count), 167 players in both halves |
| STEP5_LEARNED_NMIN_passer_oddeven_q0.5 | 25 | quantile 0.5 of per-player min(half count), 167 players in both halves |
| STEP5_LEARNED_NMIN_passer_oddeven_q0.75 | 44 | quantile 0.75 of per-player min(half count), 167 players in both halves |
| STEP5_LEARNED_NMIN_offball_oddeven_q0.25 | 125 | quantile 0.25 of per-player min(half count), 170 players in both halves |
| STEP5_LEARNED_NMIN_offball_oddeven_q0.5 | 295 | quantile 0.5 of per-player min(half count), 170 players in both halves |
| STEP5_LEARNED_NMIN_offball_oddeven_q0.75 | 407 | quantile 0.75 of per-player min(half count), 170 players in both halves |
| STEP5_LEARNED_H_ii2 | inf | argmax reliability; rel(h*)-rel(inf) = 0.0000 [0.0000; 0.0000]; flat=True |
| STEP5_LEARNED_AVAIL_ADOPTED_ii2 | False | rel(avail-weighted) - rel(main) = -0.2838 [-0.5760; -0.1628] |
| STEP5_LEARNED_H_iii | inf | argmax reliability; rel(h*)-rel(inf) = 0.0000 [0.0000; 0.0000]; flat=True |
| STEP5_LEARNED_AVAIL_ADOPTED_iii | False | rel(avail-weighted) - rel(main) = -0.2693 [-0.5976; -0.1456] |
| STEP5_LEARNED_H_i2 | inf | argmax reliability; rel(h*)-rel(inf) = 0.0000 [0.0000; 0.0000]; flat=True |
| STEP5_LEARNED_AVAIL_ADOPTED_i2 | False | rel(avail-weighted) - rel(main) = -0.2362 [-0.5191; -0.1245] |
| STEP5_LEARNED_H_zone | inf | argmax reliability; rel(h*)-rel(inf) = 0.0000 [0.0000; 0.0000]; flat=True |
| STEP5_LEARNED_AVAIL_ADOPTED_zone | False | rel(avail-weighted) - rel(main) = -0.1804 [-0.4490; -0.1069] |

## 4. Gate results per criterion and variant

| variant | criterion | value | lo | hi | pass |
|---|---|---|---|---|---|
| ii2 | G2 rel decision h* | 0.8882 | 0.8007 | 0.8969 | True |
| ii2 | G2 rel execution | -0.2144 | -0.7785 | 0.3148 | False |
| ii2 | G2 rel support own q=0.1 | 0.9849 | 0.9701 | 0.9852 | True |
| ii2 | G1 R2_oof(decision ~ SC aggregates) | 0.7513 | 0.5951 | 0.762 | True |
| ii2 | G1a rel(decision) - R2_oof | 0.1368 | 0.08046 | 0.257 | True |
| ii2 | G1b rel(decision residualised on SC) | 0.6222 | 0.3803 | 0.6699 | True |
| ii2 | G3 d = ceiling - rho_cross [pass_epv_total] | 0.2422 | -0.07908 | 0.4482 | False |
| iii | G2 rel decision h* | 0.8666 | 0.7548 | 0.878 | True |
| iii | G2 rel execution | -0.2377 | -0.8516 | 0.3191 | False |
| iii | G2 rel support own q=0.1 | 0.9854 | 0.9696 | 0.9854 | True |
| iii | G1 R2_oof(decision ~ SC aggregates) | 0.7204 | 0.5515 | 0.7389 | True |
| iii | G1a rel(decision) - R2_oof | 0.1462 | 0.08076 | 0.2682 | True |
| iii | G1b rel(decision residualised on SC) | 0.5386 | 0.3153 | 0.6298 | True |
| iii | G3 d = ceiling - rho_cross [pass_epv_total] | 0.235 | -0.09172 | 0.4275 | False |
| i2 | G2 rel decision h* | 0.8577 | 0.7333 | 0.8635 | True |
| i2 | G2 rel execution | -0.05415 | -0.5612 | 0.3577 | False |
| i2 | G2 rel support own q=0.1 | 0.9861 | 0.9682 | 0.9846 | True |
| i2 | G1 R2_oof(decision ~ SC aggregates) | 0.7232 | 0.5409 | 0.7316 | True |
| i2 | G1a rel(decision) - R2_oof | 0.1345 | 0.06906 | 0.2601 | True |
| i2 | G1b rel(decision residualised on SC) | 0.4865 | 0.2399 | 0.5981 | True |
| i2 | G3 d = ceiling - rho_cross [pass_epv_total] | 0.2326 | -0.08742 | 0.4428 | False |
| zone | G2 rel decision h* | 0.8319 | 0.708 | 0.8586 | True |
| zone | G2 rel execution | -0.01591 | -0.6213 | 0.3472 | False |
| zone | G2 rel support own q=0.1 | 0.9752 | 0.9479 | 0.9742 | True |
| zone | G1 R2_oof(decision ~ SC aggregates) | 0.5943 | 0.3713 | 0.619 | True |
| zone | G1a rel(decision) - R2_oof | 0.2376 | 0.1769 | 0.4177 | True |
| zone | G1b rel(decision residualised on SC) | 0.5478 | 0.3374 | 0.6468 | True |
| zone | G3 d = ceiling - rho_cross [pass_epv_total] | 0.2061 | -0.105 | 0.411 | False |

Informational rows (G3 components, sensitivities):

| variant | criterion | value | lo | hi |
|---|---|---|---|---|
| ii2 | sens: rel(p_avail-weighted) - rel(main), h* | -0.2838 | -0.576 | -0.1628 |
| ii2 | sens: rel(no offside options) - rel(main), h* | -0.008013 | -0.02491 | -0.005644 |
| ii2 | G2 rel decision h=inf (no selection, info) | 0.8882 | 0.8007 | 0.8969 |
| ii2 | G3 info: rho_ours split-half | 0.7916 | 0.6635 | 0.8151 |
| ii2 | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | -0.07561 | 0.2919 |
| ii2 | G3 info: rho_cross ours-SC [pass_epv_total] | 0.137 | -0.0958 | 0.1808 |
| ii2 | G3 info: rho_ours split-half | 0.7916 | 0.6635 | 0.8151 |
| ii2 | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | -0.0165 | 0.353 |
| ii2 | G3 info: rho_cross ours-SC [succ_minus_xpass] | 0.09156 | 0.002234 | 0.2708 |
| ii2 | G3 (xPass, info) d = ceiling - rho_cross [succ_minus_xpass] | 0.3987 | -0.05949 | 0.3907 |
| iii | sens: rel(p_avail-weighted) - rel(main), h* | -0.2693 | -0.5976 | -0.1456 |
| iii | sens: rel(no offside options) - rel(main), h* | -0.01045 | -0.02852 | -0.007094 |
| iii | G2 rel decision h=inf (no selection, info) | 0.8666 | 0.7548 | 0.878 |
| iii | G3 info: rho_ours split-half | 0.765 | 0.6161 | 0.7899 |
| iii | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | -0.07561 | 0.2919 |
| iii | G3 info: rho_cross ours-SC [pass_epv_total] | 0.1378 | -0.09255 | 0.1889 |
| iii | G3 info: rho_ours split-half | 0.765 | 0.6161 | 0.7899 |
| iii | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | -0.0165 | 0.353 |
| iii | G3 info: rho_cross ours-SC [succ_minus_xpass] | 0.08208 | -0.007193 | 0.2651 |
| iii | G3 (xPass, info) d = ceiling - rho_cross [succ_minus_xpass] | 0.3999 | -0.05703 | 0.3944 |
| i2 | sens: rel(p_avail-weighted) - rel(main), h* | -0.2362 | -0.5191 | -0.1245 |
| i2 | sens: rel(no offside options) - rel(main), h* | -0.009302 | -0.02382 | -0.002364 |
| i2 | G2 rel decision h=inf (no selection, info) | 0.8577 | 0.7333 | 0.8635 |
| i2 | G3 info: rho_ours split-half | 0.743 | 0.5795 | 0.7689 |
| i2 | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | -0.07561 | 0.2919 |
| i2 | G3 info: rho_cross ours-SC [pass_epv_total] | 0.1348 | -0.1025 | 0.1712 |
| i2 | G3 info: rho_ours split-half | 0.743 | 0.5795 | 0.7689 |
| i2 | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | -0.0165 | 0.353 |
| i2 | G3 info: rho_cross ours-SC [succ_minus_xpass] | 0.08714 | -0.01731 | 0.2596 |
| i2 | G3 (xPass, info) d = ceiling - rho_cross [succ_minus_xpass] | 0.3879 | -0.05539 | 0.3881 |
| zone | sens: rel(p_avail-weighted) - rel(main), h* | -0.1804 | -0.449 | -0.1069 |
| zone | sens: rel(no offside options) - rel(main), h* | 0.009253 | -0.0005865 | 0.02161 |
| zone | G2 rel decision h=inf (no selection, info) | 0.8319 | 0.708 | 0.8586 |
| zone | G3 info: rho_ours split-half | 0.7054 | 0.5441 | 0.7605 |
| zone | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | -0.07561 | 0.2919 |
| zone | G3 info: rho_cross ours-SC [pass_epv_total] | 0.1518 | -0.07926 | 0.1894 |
| zone | G3 info: rho_ours split-half | 0.7054 | 0.5441 | 0.7605 |
| zone | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | -0.0165 | 0.353 |
| zone | G3 info: rho_cross ours-SC [succ_minus_xpass] | 0.1072 | 0.02563 | 0.2874 |
| zone | G3 (xPass, info) d = ceiling - rho_cross [succ_minus_xpass] | 0.3556 | -0.09193 | 0.3443 |

### G2 sensitivity: all splits and n_min levels

| variant | output | split | nmin_q | nmin | n_players | rel_SB | lo | hi | pass |
|---|---|---|---|---|---|---|---|---|---|
| ii2 | decision h* | period | 0.25 | 11 | 158 | 0.8531 | 0.7888 | 0.8759 | True |
| ii2 | decision h* | period | 0.5 | 21 | 111 | 0.8882 | 0.8007 | 0.8969 | True |
| ii2 | decision h* | period | 0.75 | 39 | 53 | 0.9217 | 0.8023 | 0.922 | True |
| ii2 | decision h* | oddeven | 0.25 | 9 | 126 | 0.8428 | 0.7064 | 0.8843 | True |
| ii2 | decision h* | oddeven | 0.5 | 25 | 84 | 0.8301 | 0.6864 | 0.8921 | True |
| ii2 | decision h* | oddeven | 0.75 | 44 | 42 | 0.8792 | 0.612 | 0.9253 | True |
| ii2 | decision h=inf | period | 0.25 | 11 | 158 | 0.8531 | 0.7888 | 0.8759 | True |
| ii2 | decision h=inf | period | 0.5 | 21 | 111 | 0.8882 | 0.8007 | 0.8969 | True |
| ii2 | decision h=inf | period | 0.75 | 39 | 53 | 0.9217 | 0.8023 | 0.922 | True |
| ii2 | decision h=inf | oddeven | 0.25 | 9 | 126 | 0.8428 | 0.7064 | 0.8843 | True |
| ii2 | decision h=inf | oddeven | 0.5 | 25 | 84 | 0.8301 | 0.6864 | 0.8921 | True |
| ii2 | decision h=inf | oddeven | 0.75 | 44 | 42 | 0.8792 | 0.612 | 0.9253 | True |
| ii2 | execution | period | 0.25 | 11 | 158 | -0.2936 | -0.6708 | 0.2559 | False |
| ii2 | execution | period | 0.5 | 21 | 111 | -0.2144 | -0.7785 | 0.3148 | False |
| ii2 | execution | period | 0.75 | 39 | 53 | 0.3618 | -0.9404 | 0.4505 | False |
| ii2 | execution | oddeven | 0.25 | 9 | 124 | -0.1735 | -0.9482 | 0.4823 | False |
| ii2 | execution | oddeven | 0.5 | 25 | 84 | 0.3886 | -0.6681 | 0.6032 | False |
| ii2 | execution | oddeven | 0.75 | 44 | 42 | 0.5873 | -1.483 | 0.68 | False |
| ii2 | support own q=0.05 | period | 0.25 | 154 | 158 | 0.9814 | 0.9688 | 0.983 | True |
| ii2 | support own q=0.05 | period | 0.5 | 256 | 106 | 0.9849 | 0.97 | 0.9856 | True |
| ii2 | support own q=0.05 | period | 0.75 | 395 | 53 | 0.9869 | 0.9698 | 0.9886 | True |
| ii2 | support own q=0.05 | oddeven | 0.25 | 125 | 127 | 0.9517 | 0.9076 | 0.9774 | True |
| ii2 | support own q=0.05 | oddeven | 0.5 | 295 | 85 | 0.9588 | 0.9059 | 0.9835 | True |
| ii2 | support own q=0.05 | oddeven | 0.75 | 407 | 43 | 0.9746 | 0.8889 | 0.9892 | True |
| ii2 | support own q=0.1 | period | 0.25 | 154 | 158 | 0.9816 | 0.9687 | 0.9823 | True |
| ii2 | support own q=0.1 | period | 0.5 | 256 | 106 | 0.9849 | 0.9701 | 0.9852 | True |
| ii2 | support own q=0.1 | period | 0.75 | 395 | 53 | 0.9876 | 0.9709 | 0.9886 | True |
| ii2 | support own q=0.1 | oddeven | 0.25 | 125 | 127 | 0.949 | 0.9086 | 0.9744 | True |
| ii2 | support own q=0.1 | oddeven | 0.5 | 295 | 85 | 0.955 | 0.8987 | 0.9827 | True |
| ii2 | support own q=0.1 | oddeven | 0.75 | 407 | 43 | 0.9657 | 0.8661 | 0.9891 | True |
| ii2 | support own q=0.2 | period | 0.25 | 154 | 158 | 0.9803 | 0.9658 | 0.9808 | True |
| ii2 | support own q=0.2 | period | 0.5 | 256 | 106 | 0.9858 | 0.9682 | 0.9851 | True |
| ii2 | support own q=0.2 | period | 0.75 | 395 | 53 | 0.9898 | 0.9706 | 0.9894 | True |
| ii2 | support own q=0.2 | oddeven | 0.25 | 125 | 127 | 0.9459 | 0.9011 | 0.9741 | True |
| ii2 | support own q=0.2 | oddeven | 0.5 | 295 | 85 | 0.9414 | 0.8808 | 0.9814 | True |
| ii2 | support own q=0.2 | oddeven | 0.75 | 407 | 43 | 0.9365 | 0.8396 | 0.9891 | True |
| ii2 | support team-rate q=0.1 | period | 0.25 | 154 | 158 | 0.3597 | -0.2694 | 0.6731 | False |
| ii2 | support team-rate q=0.1 | period | 0.5 | 256 | 106 | 0.4756 | -0.729 | 0.774 | False |
| ii2 | support team-rate q=0.1 | period | 0.75 | 395 | 53 | 0.4136 | -1.274 | 0.8695 | False |
| ii2 | support team-rate q=0.1 | oddeven | 0.25 | 125 | 127 | -0.08818 | -2.193 | 0.6074 | False |
| ii2 | support team-rate q=0.1 | oddeven | 0.5 | 295 | 85 | -0.6707 | -3.336 | 0.6889 | False |
| ii2 | support team-rate q=0.1 | oddeven | 0.75 | 407 | 43 | 0.2366 | -5.4 | 0.8225 | False |
| iii | decision h* | period | 0.25 | 11 | 158 | 0.8208 | 0.7455 | 0.85 | True |
| iii | decision h* | period | 0.5 | 21 | 111 | 0.8666 | 0.7548 | 0.878 | True |
| iii | decision h* | period | 0.75 | 39 | 53 | 0.8987 | 0.7563 | 0.9009 | True |
| iii | decision h* | oddeven | 0.25 | 9 | 126 | 0.8321 | 0.6704 | 0.8777 | True |
| iii | decision h* | oddeven | 0.5 | 25 | 84 | 0.8178 | 0.6448 | 0.8747 | True |
| iii | decision h* | oddeven | 0.75 | 44 | 42 | 0.8605 | 0.6044 | 0.9098 | True |
| iii | decision h=inf | period | 0.25 | 11 | 158 | 0.8208 | 0.7455 | 0.85 | True |
| iii | decision h=inf | period | 0.5 | 21 | 111 | 0.8666 | 0.7548 | 0.878 | True |
| iii | decision h=inf | period | 0.75 | 39 | 53 | 0.8987 | 0.7563 | 0.9009 | True |
| iii | decision h=inf | oddeven | 0.25 | 9 | 126 | 0.8321 | 0.6704 | 0.8777 | True |
| iii | decision h=inf | oddeven | 0.5 | 25 | 84 | 0.8178 | 0.6448 | 0.8747 | True |
| iii | decision h=inf | oddeven | 0.75 | 44 | 42 | 0.8605 | 0.6044 | 0.9098 | True |
| iii | execution | period | 0.25 | 11 | 158 | -0.3027 | -0.6765 | 0.2593 | False |
| iii | execution | period | 0.5 | 21 | 111 | -0.2377 | -0.8516 | 0.3191 | False |
| iii | execution | period | 0.75 | 39 | 53 | 0.373 | -1.041 | 0.4702 | False |
| iii | execution | oddeven | 0.25 | 9 | 124 | -0.217 | -0.9972 | 0.4717 | False |
| iii | execution | oddeven | 0.5 | 25 | 84 | 0.3832 | -0.74 | 0.6024 | False |
| iii | execution | oddeven | 0.75 | 44 | 42 | 0.5675 | -1.493 | 0.6773 | False |
| iii | support own q=0.05 | period | 0.25 | 154 | 158 | 0.9806 | 0.9657 | 0.9815 | True |
| iii | support own q=0.05 | period | 0.5 | 256 | 106 | 0.9837 | 0.9665 | 0.9838 | True |
| iii | support own q=0.05 | period | 0.75 | 395 | 53 | 0.9853 | 0.967 | 0.9868 | True |
| iii | support own q=0.05 | oddeven | 0.25 | 125 | 127 | 0.9524 | 0.9085 | 0.9765 | True |
| iii | support own q=0.05 | oddeven | 0.5 | 295 | 85 | 0.9571 | 0.9077 | 0.9819 | True |
| iii | support own q=0.05 | oddeven | 0.75 | 407 | 43 | 0.972 | 0.8829 | 0.989 | True |
| iii | support own q=0.1 | period | 0.25 | 154 | 158 | 0.9825 | 0.9677 | 0.9823 | True |
| iii | support own q=0.1 | period | 0.5 | 256 | 106 | 0.9854 | 0.9696 | 0.9854 | True |
| iii | support own q=0.1 | period | 0.75 | 395 | 53 | 0.9885 | 0.9705 | 0.9884 | True |
| iii | support own q=0.1 | oddeven | 0.25 | 125 | 127 | 0.9475 | 0.9053 | 0.9763 | True |
| iii | support own q=0.1 | oddeven | 0.5 | 295 | 85 | 0.9516 | 0.8974 | 0.9824 | True |
| iii | support own q=0.1 | oddeven | 0.75 | 407 | 43 | 0.9548 | 0.8668 | 0.9889 | True |
| iii | support own q=0.2 | period | 0.25 | 154 | 158 | 0.9813 | 0.9619 | 0.9807 | True |
| iii | support own q=0.2 | period | 0.5 | 256 | 106 | 0.9858 | 0.9629 | 0.9853 | True |
| iii | support own q=0.2 | period | 0.75 | 395 | 53 | 0.9903 | 0.9656 | 0.9887 | True |
| iii | support own q=0.2 | oddeven | 0.25 | 125 | 127 | 0.9344 | 0.88 | 0.9716 | True |
| iii | support own q=0.2 | oddeven | 0.5 | 295 | 85 | 0.929 | 0.8619 | 0.9784 | True |
| iii | support own q=0.2 | oddeven | 0.75 | 407 | 43 | 0.9151 | 0.8058 | 0.989 | True |
| iii | support team-rate q=0.1 | period | 0.25 | 154 | 158 | 0.44 | -0.058 | 0.7354 | False |
| iii | support team-rate q=0.1 | period | 0.5 | 256 | 106 | 0.5489 | -0.3998 | 0.8194 | False |
| iii | support team-rate q=0.1 | period | 0.75 | 395 | 53 | 0.6506 | -0.8544 | 0.8852 | False |
| iii | support team-rate q=0.1 | oddeven | 0.25 | 125 | 127 | -0.2183 | -3.061 | 0.6369 | False |
| iii | support team-rate q=0.1 | oddeven | 0.5 | 295 | 85 | -0.9375 | -4.465 | 0.701 | False |
| iii | support team-rate q=0.1 | oddeven | 0.75 | 407 | 43 | 0.1787 | -7.068 | 0.8208 | False |
| i2 | decision h* | period | 0.25 | 11 | 158 | 0.7909 | 0.714 | 0.8312 | True |
| i2 | decision h* | period | 0.5 | 21 | 111 | 0.8577 | 0.7333 | 0.8635 | True |
| i2 | decision h* | period | 0.75 | 39 | 53 | 0.8902 | 0.7325 | 0.8949 | True |
| i2 | decision h* | oddeven | 0.25 | 9 | 126 | 0.8183 | 0.639 | 0.8727 | True |
| i2 | decision h* | oddeven | 0.5 | 25 | 84 | 0.8046 | 0.5946 | 0.8716 | True |
| i2 | decision h* | oddeven | 0.75 | 44 | 42 | 0.8389 | 0.5287 | 0.9135 | True |
| i2 | decision h=inf | period | 0.25 | 11 | 158 | 0.7909 | 0.714 | 0.8312 | True |
| i2 | decision h=inf | period | 0.5 | 21 | 111 | 0.8577 | 0.7333 | 0.8635 | True |
| i2 | decision h=inf | period | 0.75 | 39 | 53 | 0.8902 | 0.7325 | 0.8949 | True |
| i2 | decision h=inf | oddeven | 0.25 | 9 | 126 | 0.8183 | 0.639 | 0.8727 | True |
| i2 | decision h=inf | oddeven | 0.5 | 25 | 84 | 0.8046 | 0.5946 | 0.8716 | True |
| i2 | decision h=inf | oddeven | 0.75 | 44 | 42 | 0.8389 | 0.5287 | 0.9135 | True |
| i2 | execution | period | 0.25 | 11 | 158 | -0.2212 | -0.5158 | 0.2613 | False |
| i2 | execution | period | 0.5 | 21 | 111 | -0.05415 | -0.5612 | 0.3577 | False |
| i2 | execution | period | 0.75 | 39 | 53 | 0.5553 | -0.5878 | 0.5628 | False |
| i2 | execution | oddeven | 0.25 | 9 | 124 | -0.1315 | -0.9275 | 0.4956 | False |
| i2 | execution | oddeven | 0.5 | 25 | 84 | 0.4378 | -0.4117 | 0.6399 | False |
| i2 | execution | oddeven | 0.75 | 44 | 42 | 0.6533 | -0.7887 | 0.7207 | False |
| i2 | support own q=0.05 | period | 0.25 | 154 | 158 | 0.9783 | 0.9626 | 0.9802 | True |
| i2 | support own q=0.05 | period | 0.5 | 256 | 106 | 0.9831 | 0.9635 | 0.983 | True |
| i2 | support own q=0.05 | period | 0.75 | 395 | 53 | 0.9833 | 0.9637 | 0.9866 | True |
| i2 | support own q=0.05 | oddeven | 0.25 | 125 | 127 | 0.9503 | 0.9018 | 0.978 | True |
| i2 | support own q=0.05 | oddeven | 0.5 | 295 | 85 | 0.9574 | 0.9058 | 0.9842 | True |
| i2 | support own q=0.05 | oddeven | 0.75 | 407 | 43 | 0.9761 | 0.8838 | 0.9902 | True |
| i2 | support own q=0.1 | period | 0.25 | 154 | 158 | 0.9821 | 0.9662 | 0.9813 | True |
| i2 | support own q=0.1 | period | 0.5 | 256 | 106 | 0.9861 | 0.9682 | 0.9846 | True |
| i2 | support own q=0.1 | period | 0.75 | 395 | 53 | 0.987 | 0.9687 | 0.9872 | True |
| i2 | support own q=0.1 | oddeven | 0.25 | 125 | 127 | 0.9456 | 0.8996 | 0.975 | True |
| i2 | support own q=0.1 | oddeven | 0.5 | 295 | 85 | 0.9508 | 0.898 | 0.9822 | True |
| i2 | support own q=0.1 | oddeven | 0.75 | 407 | 43 | 0.9589 | 0.8653 | 0.9883 | True |
| i2 | support own q=0.2 | period | 0.25 | 154 | 158 | 0.979 | 0.9606 | 0.9783 | True |
| i2 | support own q=0.2 | period | 0.5 | 256 | 106 | 0.9853 | 0.9619 | 0.9829 | True |
| i2 | support own q=0.2 | period | 0.75 | 395 | 53 | 0.9878 | 0.9637 | 0.9873 | True |
| i2 | support own q=0.2 | oddeven | 0.25 | 125 | 127 | 0.9406 | 0.8929 | 0.9734 | True |
| i2 | support own q=0.2 | oddeven | 0.5 | 295 | 85 | 0.9368 | 0.8806 | 0.9806 | True |
| i2 | support own q=0.2 | oddeven | 0.75 | 407 | 43 | 0.9331 | 0.8423 | 0.9883 | True |
| i2 | support team-rate q=0.1 | period | 0.25 | 154 | 158 | 0.3104 | -0.5482 | 0.6852 | False |
| i2 | support team-rate q=0.1 | period | 0.5 | 256 | 106 | 0.449 | -1.103 | 0.7637 | False |
| i2 | support team-rate q=0.1 | period | 0.75 | 395 | 53 | 0.3977 | -1.572 | 0.8552 | False |
| i2 | support team-rate q=0.1 | oddeven | 0.25 | 125 | 127 | -0.1802 | -2.246 | 0.5339 | False |
| i2 | support team-rate q=0.1 | oddeven | 0.5 | 295 | 85 | -0.5176 | -2.766 | 0.6258 | False |
| i2 | support team-rate q=0.1 | oddeven | 0.75 | 407 | 43 | -0.1187 | -5.052 | 0.7614 | False |
| zone | decision h* | period | 0.25 | 11 | 158 | 0.7873 | 0.6979 | 0.8256 | True |
| zone | decision h* | period | 0.5 | 21 | 111 | 0.8319 | 0.708 | 0.8586 | True |
| zone | decision h* | period | 0.75 | 39 | 53 | 0.8918 | 0.7146 | 0.8947 | True |
| zone | decision h* | oddeven | 0.25 | 9 | 126 | 0.8035 | 0.6201 | 0.8604 | True |
| zone | decision h* | oddeven | 0.5 | 25 | 84 | 0.8094 | 0.6053 | 0.8636 | True |
| zone | decision h* | oddeven | 0.75 | 44 | 42 | 0.845 | 0.6218 | 0.9026 | True |
| zone | decision h=inf | period | 0.25 | 11 | 158 | 0.7873 | 0.6979 | 0.8256 | True |
| zone | decision h=inf | period | 0.5 | 21 | 111 | 0.8319 | 0.708 | 0.8586 | True |
| zone | decision h=inf | period | 0.75 | 39 | 53 | 0.8918 | 0.7146 | 0.8947 | True |
| zone | decision h=inf | oddeven | 0.25 | 9 | 126 | 0.8035 | 0.6201 | 0.8604 | True |
| zone | decision h=inf | oddeven | 0.5 | 25 | 84 | 0.8094 | 0.6053 | 0.8636 | True |
| zone | decision h=inf | oddeven | 0.75 | 44 | 42 | 0.845 | 0.6218 | 0.9026 | True |
| zone | execution | period | 0.25 | 11 | 158 | -0.1635 | -0.5094 | 0.3005 | False |
| zone | execution | period | 0.5 | 21 | 111 | -0.01591 | -0.6213 | 0.3472 | False |
| zone | execution | period | 0.75 | 39 | 53 | 0.5048 | -0.7328 | 0.5191 | False |
| zone | execution | oddeven | 0.25 | 9 | 124 | -0.2112 | -0.8215 | 0.3979 | False |
| zone | execution | oddeven | 0.5 | 25 | 84 | 0.395 | -0.7105 | 0.5663 | False |
| zone | execution | oddeven | 0.75 | 44 | 42 | 0.5412 | -1.429 | 0.6823 | False |
| zone | support own q=0.05 | period | 0.25 | 154 | 158 | 0.9732 | 0.9551 | 0.9734 | True |
| zone | support own q=0.05 | period | 0.5 | 256 | 106 | 0.9804 | 0.9556 | 0.9787 | True |
| zone | support own q=0.05 | period | 0.75 | 395 | 53 | 0.9813 | 0.9556 | 0.9841 | True |
| zone | support own q=0.05 | oddeven | 0.25 | 125 | 127 | 0.9348 | 0.8747 | 0.9688 | True |
| zone | support own q=0.05 | oddeven | 0.5 | 295 | 85 | 0.9415 | 0.8888 | 0.9787 | True |
| zone | support own q=0.05 | oddeven | 0.75 | 407 | 43 | 0.9674 | 0.8776 | 0.987 | True |
| zone | support own q=0.1 | period | 0.25 | 154 | 158 | 0.9686 | 0.9449 | 0.9679 | True |
| zone | support own q=0.1 | period | 0.5 | 256 | 106 | 0.9752 | 0.9479 | 0.9742 | True |
| zone | support own q=0.1 | period | 0.75 | 395 | 53 | 0.9784 | 0.9495 | 0.9803 | True |
| zone | support own q=0.1 | oddeven | 0.25 | 125 | 127 | 0.9231 | 0.8507 | 0.9606 | True |
| zone | support own q=0.1 | oddeven | 0.5 | 295 | 85 | 0.9331 | 0.8711 | 0.9748 | True |
| zone | support own q=0.1 | oddeven | 0.75 | 407 | 43 | 0.9526 | 0.8547 | 0.9867 | True |
| zone | support own q=0.2 | period | 0.25 | 154 | 158 | 0.9635 | 0.9341 | 0.9631 | True |
| zone | support own q=0.2 | period | 0.5 | 256 | 106 | 0.9708 | 0.9372 | 0.9696 | True |
| zone | support own q=0.2 | period | 0.75 | 395 | 53 | 0.9781 | 0.9394 | 0.977 | True |
| zone | support own q=0.2 | oddeven | 0.25 | 125 | 127 | 0.8907 | 0.8036 | 0.94 | True |
| zone | support own q=0.2 | oddeven | 0.5 | 295 | 85 | 0.9031 | 0.8217 | 0.9635 | True |
| zone | support own q=0.2 | oddeven | 0.75 | 407 | 43 | 0.921 | 0.7801 | 0.983 | True |
| zone | support team-rate q=0.1 | period | 0.25 | 154 | 158 | 0.1329 | -0.4294 | 0.6051 | False |
| zone | support team-rate q=0.1 | period | 0.5 | 256 | 106 | 0.2423 | -0.8492 | 0.7236 | False |
| zone | support team-rate q=0.1 | period | 0.75 | 395 | 53 | 0.1685 | -1.14 | 0.8378 | False |
| zone | support team-rate q=0.1 | oddeven | 0.25 | 125 | 127 | -0.9405 | -3.491 | 0.5433 | False |
| zone | support team-rate q=0.1 | oddeven | 0.5 | 295 | 85 | -1.794 | -5.186 | 0.6308 | False |
| zone | support team-rate q=0.1 | oddeven | 0.75 | 407 | 43 | -0.7786 | -9.553 | 0.7622 | False |

## 5. Correlations with SkillCorner

Player level (Spearman of full-sample player scores, main split's valid players):

| variant | criterion | value | lo | hi |
|---|---|---|---|---|
| ii2 | corr player: decision vs pass_epv_total | 0.2976 | -0.01476 | 0.3428 |
| ii2 | corr player: decision vs xpass | -0.8334 | -0.8534 | -0.7349 |
| ii2 | corr player: decision vs succ_minus_xpass | 0.2257 | 0.09269 | 0.4032 |
| ii2 | corr player: decision vs possession_epv_for_start | 0.8004 | 0.6351 | 0.8364 |
| ii2 | corr player: execution vs pass_epv_total | 0.2315 | 0.1291 | 0.5055 |
| ii2 | corr player: execution vs xpass | 0.1741 | -0.0461 | 0.2684 |
| ii2 | corr player: execution vs succ_minus_xpass | 0.3404 | 0.1777 | 0.4978 |
| ii2 | corr player: execution vs possession_epv_for_start | -0.1795 | -0.277 | 0.08359 |
| ii2 | corr player: support own vs pass_epv_total | 0.0421 | -0.2339 | 0.1553 |
| ii2 | corr player: support own vs xpass | -0.7087 | -0.7353 | -0.4944 |
| ii2 | corr player: support own vs succ_minus_xpass | 0.3239 | 0.08526 | 0.4446 |
| ii2 | corr player: support own vs possession_epv_for_start | 0.9419 | 0.8886 | 0.9431 |
| ii2 | corr player: decision vs execution | -0.1774 | -0.2788 | 0.05555 |
| iii | corr player: decision vs pass_epv_total | 0.2964 | -0.01455 | 0.3498 |
| iii | corr player: decision vs xpass | -0.8292 | -0.8493 | -0.7256 |
| iii | corr player: decision vs succ_minus_xpass | 0.1987 | 0.0782 | 0.3864 |
| iii | corr player: decision vs possession_epv_for_start | 0.7685 | 0.5786 | 0.8045 |
| iii | corr player: execution vs pass_epv_total | 0.2948 | 0.1813 | 0.5213 |
| iii | corr player: execution vs xpass | 0.014 | -0.1777 | 0.1516 |
| iii | corr player: execution vs succ_minus_xpass | 0.3802 | 0.2346 | 0.5455 |
| iii | corr player: execution vs possession_epv_for_start | 0.001088 | -0.1535 | 0.2109 |
| iii | corr player: support own vs pass_epv_total | 0.04584 | -0.2327 | 0.1548 |
| iii | corr player: support own vs xpass | -0.6833 | -0.7186 | -0.4757 |
| iii | corr player: support own vs succ_minus_xpass | 0.3196 | 0.0795 | 0.4399 |
| iii | corr player: support own vs possession_epv_for_start | 0.9396 | 0.8855 | 0.9409 |
| iii | corr player: decision vs execution | -0.02009 | -0.1411 | 0.1884 |
| i2 | corr player: decision vs pass_epv_total | 0.2834 | -0.03383 | 0.3403 |
| i2 | corr player: decision vs xpass | -0.8283 | -0.8478 | -0.7373 |
| i2 | corr player: decision vs succ_minus_xpass | 0.211 | 0.08292 | 0.3865 |
| i2 | corr player: decision vs possession_epv_for_start | 0.7646 | 0.5729 | 0.7991 |
| i2 | corr player: execution vs pass_epv_total | 0.1225 | 0.0725 | 0.4429 |
| i2 | corr player: execution vs xpass | 0.3673 | 0.1012 | 0.4279 |
| i2 | corr player: execution vs succ_minus_xpass | 0.2882 | 0.1238 | 0.4466 |
| i2 | corr player: execution vs possession_epv_for_start | -0.3948 | -0.4629 | -0.1188 |
| i2 | corr player: support own vs pass_epv_total | 0.03532 | -0.242 | 0.1502 |
| i2 | corr player: support own vs xpass | -0.7001 | -0.7339 | -0.4976 |
| i2 | corr player: support own vs succ_minus_xpass | 0.3105 | 0.07524 | 0.4333 |
| i2 | corr player: support own vs possession_epv_for_start | 0.935 | 0.8821 | 0.9403 |
| i2 | corr player: decision vs execution | -0.3721 | -0.4318 | -0.1122 |
| zone | corr player: decision vs pass_epv_total | 0.3018 | -0.01452 | 0.3678 |
| zone | corr player: decision vs xpass | -0.7412 | -0.7616 | -0.5927 |
| zone | corr player: decision vs succ_minus_xpass | 0.2182 | 0.09388 | 0.4148 |
| zone | corr player: decision vs possession_epv_for_start | 0.7448 | 0.5377 | 0.7778 |
| zone | corr player: execution vs pass_epv_total | 0.2563 | 0.1594 | 0.4852 |
| zone | corr player: execution vs xpass | 0.0238 | -0.1664 | 0.1952 |
| zone | corr player: execution vs succ_minus_xpass | 0.3552 | 0.191 | 0.5152 |
| zone | corr player: execution vs possession_epv_for_start | -0.0716 | -0.2285 | 0.1207 |
| zone | corr player: support own vs pass_epv_total | 0.01734 | -0.2126 | 0.1486 |
| zone | corr player: support own vs xpass | -0.6068 | -0.6557 | -0.3753 |
| zone | corr player: support own vs succ_minus_xpass | 0.3187 | 0.07803 | 0.4196 |
| zone | corr player: support own vs possession_epv_for_start | 0.8939 | 0.8476 | 0.9145 |
| zone | corr player: decision vs execution | -0.08927 | -0.2442 | 0.1038 |

Pass level (Spearman; CI only for the main variant):

| variant | output | sc | spearman | lo | hi | n |
|---|---|---|---|---|---|---|
| ii2 | decision pct | pass_epv_total | 0.2422 | 0.2216 | 0.2595 | 14594 |
| ii2 | decision pct | xpass | -0.6776 | -0.691 | -0.6621 | 14730 |
| ii2 | decision pct | possession_epv_for_start | 0.08397 | 0.0638 | 0.1045 | 15122 |
| ii2 | execution | pass_epv_total | 0.3914 | 0.3645 | 0.4204 | 14558 |
| ii2 | execution | xpass | -0.06674 | -0.09417 | -0.03887 | 14686 |
| ii2 | execution | possession_epv_for_start | -0.01652 | -0.03814 | 0.006417 | 15074 |
| ii2 | EV chosen | pass_epv_total | 0.1783 | 0.1587 | 0.1979 | 14594 |
| ii2 | EV chosen | xpass | -0.2656 | -0.2881 | -0.2439 | 14730 |
| ii2 | EV chosen | possession_epv_for_start | 0.7944 | 0.7854 | 0.8013 | 15122 |
| ii2 | max EV | pass_epv_total | 0.06154 | 0.04246 | 0.08099 | 14594 |
| ii2 | max EV | xpass | -0.02903 | -0.05969 | -0.0008176 | 14730 |
| ii2 | max EV | possession_epv_for_start | 0.8152 | 0.8073 | 0.8218 | 15122 |
| ii2 | verdict q0.1 | pass_epv_total | -0.08263 | -0.09853 | -0.06688 | 14594 |
| ii2 | verdict q0.1 | xpass | -0.2112 | -0.2307 | -0.1922 | 14730 |
| ii2 | verdict q0.1 | possession_epv_for_start | -0.07079 | -0.09436 | -0.04697 | 15122 |
| iii | decision pct | pass_epv_total | 0.2468 |  |  | 14594 |
| iii | decision pct | xpass | -0.6288 |  |  | 14730 |
| iii | decision pct | possession_epv_for_start | 0.05008 |  |  | 15122 |
| iii | execution | pass_epv_total | 0.4242 |  |  | 14558 |
| iii | execution | xpass | -0.1214 |  |  | 14686 |
| iii | execution | possession_epv_for_start | 0.01613 |  |  | 15074 |
| iii | EV chosen | pass_epv_total | 0.1721 |  |  | 14594 |
| iii | EV chosen | xpass | -0.2392 |  |  | 14730 |
| iii | EV chosen | possession_epv_for_start | 0.8029 |  |  | 15122 |
| iii | max EV | pass_epv_total | 0.06239 |  |  | 14594 |
| iii | max EV | xpass | -0.04653 |  |  | 14730 |
| iii | max EV | possession_epv_for_start | 0.8244 |  |  | 15122 |
| iii | verdict q0.1 | pass_epv_total | -0.09485 |  |  | 14594 |
| iii | verdict q0.1 | xpass | -0.2151 |  |  | 14730 |
| iii | verdict q0.1 | possession_epv_for_start | -0.07482 |  |  | 15122 |
| i2 | decision pct | pass_epv_total | 0.2472 |  |  | 14594 |
| i2 | decision pct | xpass | -0.6281 |  |  | 14730 |
| i2 | decision pct | possession_epv_for_start | 0.03994 |  |  | 15122 |
| i2 | execution | pass_epv_total | 0.3392 |  |  | 14558 |
| i2 | execution | xpass | -0.00244 |  |  | 14686 |
| i2 | execution | possession_epv_for_start | -0.05287 |  |  | 15074 |
| i2 | EV chosen | pass_epv_total | 0.1841 |  |  | 14594 |
| i2 | EV chosen | xpass | -0.2678 |  |  | 14730 |
| i2 | EV chosen | possession_epv_for_start | 0.7889 |  |  | 15122 |
| i2 | max EV | pass_epv_total | 0.07235 |  |  | 14594 |
| i2 | max EV | xpass | -0.07392 |  |  | 14730 |
| i2 | max EV | possession_epv_for_start | 0.8242 |  |  | 15122 |
| i2 | verdict q0.1 | pass_epv_total | -0.09386 |  |  | 14594 |
| i2 | verdict q0.1 | xpass | -0.1911 |  |  | 14730 |
| i2 | verdict q0.1 | possession_epv_for_start | -0.07542 |  |  | 15122 |
| zone | decision pct | pass_epv_total | 0.2411 |  |  | 14594 |
| zone | decision pct | xpass | -0.4851 |  |  | 14730 |
| zone | decision pct | possession_epv_for_start | 0.00496 |  |  | 15122 |
| zone | execution | pass_epv_total | 0.4327 |  |  | 14558 |
| zone | execution | xpass | -0.1787 |  |  | 14686 |
| zone | execution | possession_epv_for_start | 0.01169 |  |  | 15074 |
| zone | EV chosen | pass_epv_total | 0.1504 |  |  | 14594 |
| zone | EV chosen | xpass | -0.1926 |  |  | 14730 |
| zone | EV chosen | possession_epv_for_start | 0.8217 |  |  | 15122 |
| zone | max EV | pass_epv_total | 0.0614 |  |  | 14594 |
| zone | max EV | xpass | -0.06497 |  |  | 14730 |
| zone | max EV | possession_epv_for_start | 0.8431 |  |  | 15122 |
| zone | verdict q0.1 | pass_epv_total | -0.1089 |  |  | 14594 |
| zone | verdict q0.1 | xpass | -0.2183 |  |  | 14730 |
| zone | verdict q0.1 | possession_epv_for_start | -0.05539 |  |  | 15122 |
| ii2 vs iii | decision pct | (same output, other V) | 0.9503 |  |  | 15572 |
| ii2 vs iii | execution | (same output, other V) | 0.9576 |  |  | 15572 |
| ii2 vs i2 | decision pct | (same output, other V) | 0.926 |  |  | 15572 |
| ii2 vs i2 | execution | (same output, other V) | 0.9056 |  |  | 15572 |
| ii2 vs zone | decision pct | (same output, other V) | 0.8138 |  |  | 15572 |
| ii2 vs zone | execution | (same output, other V) | 0.8338 |  |  | 15572 |

## 6. G4 case list for video review

`outputs/step5_cases_for_video.csv` (stratified; `frame_contact` = decision frame of step 1c). Support attribution for every main-verdict pass (all off-ball candidates with distance, p, EV, viable): `outputs/step5_support_attribution.csv`.

| stratum | match_id | event_id | period | minute | frame_contact | decision_pct | execution | n_viable |
|---|---|---|---|---|---|---|---|---|
| decision top 5% | 1899585 | 8_639 | 2 | 64 | 41703 | 1 | 0.00236 | 1 |
| decision top 5% | 1959846 | 8_701 | 2 | 71 | 43788 | 1 | 0.002316 | 0 |
| decision top 5% | 2010085 | 8_708 | 2 | 67 | 42849 | 1 | 0.001649 | 0 |
| decision top 5% | 1886347 | 8_228 | 1 | 17 | 10555 | 1 | 0.002036 | 2 |
| decision top 5% | 1996435 | 8_748 | 2 | 66 | 40633 | 1 | -0.005716 | 0 |
| decision top 5% | 1927964 | 8_724 | 2 | 52 | 32882 | 1 | 0.004018 | 3 |
| decision top 5% | 2006229 | 8_333 | 1 | 33 | 20308 | 1 | 0.004573 | 1 |
| decision top 5% | 2007448 | 8_200 | 1 | 21 | 12888 | 1 | -0.01404 | 1 |
| decision bottom 5% | 1953632 | 8_12 | 1 | 0 | 351 | 0 | 0.0002316 | 3 |
| decision bottom 5% | 2016236 | 8_368 | 1 | 38 | 24486 | 0 | 0.006465 | 2 |
| decision bottom 5% | 2015213 | 8_449 | 1 | 41 | 27405 | 0.1111 | -0.0002162 | 2 |
| decision bottom 5% | 1886347 | 8_467 | 1 | 40 | 24069 | 0.1111 | -0.0001298 | 3 |
| decision bottom 5% | 1959846 | 8_761 | 2 | 76 | 46660 | 0 | 0.002107 | 2 |
| decision bottom 5% | 2011166 | 8_94 | 1 | 9 | 7987 | 0 | 0.007343 | 4 |
| decision bottom 5% | 1996436 | 8_119 | 1 | 15 | 9364 | 0.1111 | 0.001237 | 1 |
| decision bottom 5% | 1925299 | 8_598 | 2 | 49 | 32829 | 0.1111 | 0.001721 | 3 |
| execution top 5% | 1886347 | 8_935 | 2 | 91 | 55800 | 1 | 0.02324 | 0 |
| execution top 5% | 1925299 | 8_994 | 2 | 91 | 58249 | 1 | 0.01951 | 2 |
| execution top 5% | 1996435 | 8_577 | 2 | 47 | 29765 | 0.4444 | 0.0962 | 5 |
| execution top 5% | 2011166 | 8_493 | 2 | 59 | 49684 | 0.6667 | 0.03662 | 0 |
| execution top 5% | 2007448 | 8_809 | 2 | 85 | 53057 | 0.5556 | 0.04201 | 0 |
| execution top 5% | 2016236 | 8_527 | 2 | 48 | 42910 | 0.7778 | 0.02258 | 1 |
| execution top 5% | 2006363 | 8_156 | 1 | 11 | 6755 | 0.8889 | 0.02146 | 0 |
| execution top 5% | 1996436 | 8_410 | 1 | 47 | 28521 | 0.7778 | 0.02492 | 1 |
| execution bottom 5% | 1925299 | 8_843 | 2 | 74 | 48032 | 1 | -0.03632 | 0 |
| execution bottom 5% | 2007721 | 8_837 | 2 | 80 | 49221 | 1 | -0.05603 | 1 |
| execution bottom 5% | 2006363 | 8_429 | 1 | 36 | 21940 | 1 | -0.03326 | 4 |
| execution bottom 5% | 2017461 | 8_750 | 2 | 90 | 67184 | 1 | -0.02788 | 1 |
| execution bottom 5% | 1874553 | 8_401 | 1 | 36 | 21611 | 0.7778 | -0.02743 | 0 |
| execution bottom 5% | 1959846 | 8_887 | 2 | 88 | 53930 | 1 | -0.02333 | 2 |
| execution bottom 5% | 1925299 | 8_160 | 1 | 11 | 7090 | 0.8889 | -0.04212 | 5 |
| execution bottom 5% | 2006363 | 8_147 | 1 | 10 | 6473 | 1 | -0.03363 | 0 |
| support verdict ahogado | 1959846 | 8_900 | 2 | 89 | 54486 | 0.7778 | -0.007806 | 0 |
| support verdict ahogado | 1996435 | 8_229 | 1 | 15 | 9211 | 0.8889 | 6.974e-05 | 0 |
| support verdict ahogado | 1996435 | 8_6 | 1 | 0 | 280 | 1 | -0.01862 | 0 |
| support verdict ahogado | 2011166 | 8_316 | 1 | 37 | 24648 | 0.7778 | 0.01484 | 1 |
| support verdict ahogado | 1996436 | 8_314 | 1 | 38 | 23096 | 1 | 0.002394 | 0 |
| support verdict ahogado | 2011166 | 8_249 | 1 | 27 | 18724 | 0.8889 | 0.002519 | 0 |
| support verdict ahogado | 1959846 | 8_852 | 2 | 85 | 52061 | 0.7778 | 0.05354 | 0 |
| support verdict ahogado | 1886347 | 8_832 | 2 | 77 | 47570 | 0.7778 | 0.008041 | 0 |
| support verdict yermo | 2015213 | 8_315 | 1 | 30 | 20754 | 0.5556 | -0.009328 | 2 |
| support verdict yermo | 1925299 | 8_42 | 1 | 3 | 2181 | 0.4444 | -0.002552 | 2 |
| support verdict yermo | 2006229 | 8_788 | 2 | 68 | 42845 | 0.8889 | 0.0007685 | 4 |
| support verdict yermo | 1886347 | 8_403 | 1 | 33 | 20271 | 1 | 0.0293 | 4 |
| support verdict yermo | 1927964 | 8_412 | 1 | 32 | 19435 | 1 | -0.001738 | 2 |
| support verdict yermo | 1927964 | 8_568 | 1 | 41 | 24908 | 0.3333 | 1.154e-05 | 5 |
| support verdict yermo | 1886347 | 8_0 | 1 | 0 | 24 | 0.3333 | 0.001715 | 4 |
| support verdict yermo | 1996436 | 8_784 | 2 | 94 | 60049 | 0.8889 | 0.005784 | 2 |

## 7. Verdict per pre-registered rule

- **ii2**: G1 PASS; G2 decision h* PASS, execution FAIL, support own q=0.1 PASS; G3 FAIL -> **REORIENT**
- **iii**: G1 PASS; G2 decision h* PASS, execution FAIL, support own q=0.1 PASS; G3 FAIL -> **REORIENT**
- **i2**: G1 PASS; G2 decision h* PASS, execution FAIL, support own q=0.1 PASS; G3 FAIL -> **REORIENT**
- **zone**: G1 PASS; G2 decision h* PASS, execution FAIL, support own q=0.1 PASS; G3 FAIL -> **REORIENT**


_Report stage runtime 72 s._

<!-- HAND-WRITTEN NOTES BELOW (kept by --stage report) -->
## 8. Interpretation, problems found, and how to rerun (written by hand after the run)

**Verdict under the pre-registered rule: REORIENT, for (ii) and identically for (iii), (i) and the zone-baseline V.**
G1 passes, G2 passes for decision and support but fails for execution, and G3 fails. Before the verdict is acted on,
the user's G4 video review is still pending, and so are the problems listed below.

- **G3 fails for lack of power, not because the rankings coincide.** Our split-half ρ is 0.79. SkillCorner's player
  EPV-added score (mean `pass_epv_total`) has split-half ρ of only 0.18 [−0.08; 0.29]. The cross-half ρ between the two
  is 0.14. With such a noisy reference, the ceiling sqrt(ρ_ours·ρ_SC) cannot be told apart from ρ_cross. The rule says
  FAIL, and that stands. Read it as "we cannot show the rankings differ beyond noise", not "they agree".
- **The kernel-width profile is not flat.** It rises steadily, from 0.37 (h = 0.5 m) to 0.89 (h = ∞), so the rule
  picks h* = ∞, which is the unweighted percentile at the edge of the grid. The `flat=True` flag in
  `step5_constants.csv` is an artefact: when h* = ∞ the paired difference rel(h*) − rel(∞) is 0 by construction.
  Reliability is not validity. A small h ranks against only 1 or 2 options, so it is noisy by design. The rule does not
  address the reason the plan wanted distance conditioning (far options are observed worse). Keep h as a step 7
  sensitivity rather than treating the case as closed.
- **p_avail** weighting lowers reliability, by −0.28 [−0.58; −0.16], so it is not adopted. Excluding offside options
  changes reliability by −0.008 [−0.025; −0.006], which is negligible.
- **Problem 1: the decision score is largely a risk/role style.** At player level its Spearman correlation is −0.83
  with mean xPass and +0.80 with mean `possession_epv_for_start`; at pass level it is −0.68 with xPass. Only 12.5% of
  chosen options are the max-EV option, and the mean percentile is 0.60. A post-hoc diagnostic
  (`--stage diag`, `outputs/step5_diag_role.csv`, not pre-registered) residualises the decision score within each half.
  Its reliability is 0.67 [0.43; 0.76] after ball x, and 0.59 [0.29; 0.64] after ball x + chosen distance + xPass. So
  signal remains beyond role and risk, but much of the raw score is style. Whether EV over-rewards forward or risky
  options (V_loss too mild relative to V_success) must be checked on the G4 cases before step 6.
- **Problem 2: the support score is structural.** The off-ball "own" score has reliability 0.985. It correlates 0.94
  with the player's mean `possession_epv_for_start`, and its reliability is still 0.95 after the player's mean option x.
  It measures where the player stands in the team's structure more than the quality of his off-ball movement. The
  reason is that the reference conditions on the ball zone only, not on the option's own location. Step 6 should use a
  within-situation contrast, for example the option's EV relative to what a player in that slot or zone typically
  offers. The team-level verdict rate is not reliable: 0.48 [−0.73; 0.77].
- **Problem 3: execution has no player-level signal.** Its reliability is −0.21 [−0.78; 0.31] (n_min 21), and it fails
  at every n_min and both splits. At pass level it is the output closest to SkillCorner (Spearman 0.39 with
  `pass_epv_total`). It is a per-pass descriptive, not a player metric, at 20 matches.
- **Problem 4: the bootstrap CIs are skewed.** Several point estimates sit at or above the upper percentile bound (for
  example, decision 0.888 [0.801; 0.897]). Resampling matches biases reliability downward, because duplicated matches
  change which players clear n_min and how they are weighted. The lower bounds used for pass/fail are therefore
  conservative (biased toward failing). Step 7 should use a bias-corrected (BCa) or jackknife CI.
- **Zone baseline vs V(s).** The gate verdict is the same. The per-pass outputs differ moderately: Spearman of the
  decision percentile, ii vs zone, is 0.81, and of execution 0.83. Decision reliability is 0.89 with ii and 0.83 with
  zone, and the G1b residual is 0.62 vs 0.55. So the player-configuration part of V changes the per-pass ranking, but
  the gate does not depend on it.
- **Support split.** Ahogado makes up 88% of the verdicts at q = 0.10 (91% at 0.05, 78% at 0.20), so the
  ahogado/yermo split is unbalanced. The viable level (median of chosen-option p) should be revisited in step 6.
- **Real outcome.** 577 failed passes were followed by a possession of the passer's own team. They are valued at +V of
  that state (declared in `STEP5_REAL_VALUE`). 13,132 passes are valued at the reception state and 1,863 at the
  opponent's next possession.

**Rerun** (about 15 s for build, 75 s for report and 10 s for diag; 1 process; well under 1 GB):
`set PYTHONIOENCODING=utf-8 && .venv\Scripts\python.exe scripts\step5_gate.py --stage all`, then
`.venv\Scripts\python.exe scripts\step5_gate.py --stage diag`.

<!-- V2 SECTION (pre-registration hand-written; results written by scripts/step5_gate.py --stage v2report) -->
# v2: decision relative to the typical choice, situation-conditional support, BCa CIs

## v2.0 Pre-registered criteria (written 19-10-2026, BEFORE any v2 number was computed)

Why v2 (from the v1 diagnosis above): the v1 decision percentile mostly measured risk appetite (−0.83 with mean xPass),
because under EPV a lost ball is cheap; the v1 support score reflected the player's place in the team shape, because its
reference conditioned on the ball zone only; execution has no player-level signal; the kernel-width rule rewarded style;
the percentile bootstrap CIs were skewed. All constants are in the `STEP5_V2_` block of `params.py`.

**Definitions.**
- π_j = step 3 block D choice probability **out of fold** (`p_avail_oof`, conditional logit over the 10 teammates, 5-fold
  match CV; inputs are execution geometry and passer state only: no value, no P(success), no opponents), renormalised
  to sum 1 per pass. Passes whose OOF π sums to 0 get no decision score.
- **Decision D** = EV_chosen − Σ_j π_j EV_j (all 10 teammates, chosen included): the chosen option's EV minus the EV a
  typical player gets in the same situation, under the learned choice model. Player score = mean D over his passes.
- **Decision percentile Dpct** = Σ_j π_j [1(EV_j < EV_c) + ½·1(EV_j = EV_c)] (the chosen EV's mid-distribution value
  under the π-weighted distribution). Reported in G2 and the diagnostics; the gate uses D.
- Comparing with what players usually do in the same geometry separates choice quality from habit. It does **not**
  remove a real risk premium: if EPV rewards risky forward options, a systematic risk-taker still scores high, and that
  is a property of V, not of D.
- **No distance kernel in the main definition**: π already weights by distance and executability. The v1 kernel grid is
  kept only as a step 7 sensitivity; the "maximise reliability" rule for h is dropped.
- **Situation features S** (pass level): ball x, |ball y|, and the shape of the 10 options relative to the ball: number
  of teammates ahead of the ball (dx > 0), mean dx, max dx, sd of dy (lateral spread), min distance, median distance.
- **Support verdict v2** = max_j EV_j < OOF conditional q-quantile of max EV given S (HGB quantile loss, step 3 match
  folds); q = 0.10 main, 0.05 and 0.20 sensitivity (REGLA, confidence-type level).
- **Viable line v2**: p_j ≥ τ, τ = OOF conditional q_v-quantile, given S, of the p of the options players actually
  chose (q_v = 0.10: a line is viable if its p is at least what players attempt in 90% of comparable situations;
  learned τ, sensitivity q_v = 0.05 and 0.20). **Ahogado** = verdict and n_viable < OOF conditional median of n_viable
  given S; **yermo** = the other verdicts. Split shares reported at every q × q_v.
- **Player support score v2** (off-ball unit): share of his off-ball option instances in which his option's EV is ≥ the
  OOF conditional (1 − q)-quantile of option EV given S plus his own slot (dx, dy, distance to the passer): he offered a
  top-q option for that slot and situation. q = 0.10 main, 0.05 and 0.20 sensitivity.
- **Execution**: per-pass descriptive only (distribution; pass-level Spearman with `pass_epv_total`). Not in the gate.
- **CIs**: BCa match bootstrap (the same B = 1000 resamples as v1; bias correction z0 from the share of replicates below
  the estimate; acceleration from the leave-one-match-out jackknife), 95%. Every v2 CI is BCa unless labelled.

**Gate (main variant ii; reported for iii, i, zone).** Split, n_min and SC aggregates as in v1.
- **G1a** rel(D) − R²_oof(D ~ SC aggregates) > 0 and **G1b** rel(D residualised on SC within half) > 0, BCa lower > 0.
- **G2** split-half reliability > 0 (BCa lower > 0) for the player decision score D and the player support score v2
  (q = 0.10). Reported at all n_min levels and both splits; the gate uses main split, main n_min.
- **G3** d = sqrt(ρ_ours·ρ_SC) − ρ_cross (v1 definition) against three SC player scores: `pass_epv_total` (EPV added),
  `succ_minus_xpass` (completion over xPass), `xpass` (mean targeted xPass). A reference is **testable** if its own
  split-half ρ_SC has BCa lower > 0. G3 passes if at least one reference is testable and d has BCa lower > 0 for every
  testable reference. Power is reported per reference: the attainable maximum of d (the ceiling) and the smallest d the
  test could detect at this precision (estimate − lower bound).
- **Verdict**: CONTINUE if G1 (a and b), G2 (decision and support) and G3 pass, pending the user's G4 review; REORIENT
  if decision or support passes G2 but not everything passes; STOP if neither passes G2, or if D fails both G1 and G3
  while support fails G2.
- **Diagnostics (not pass/fail)**, v2 vs v1: player-level Spearman of the decision score with mean xPass, mean ball x
  and mean `possession_epv_for_start`, and R² of the decision score on the player's position group (role); split-half
  reliability residualised on ball x, + chosen distance, + xPass (as `step5_diag_role`). Support: Spearman with the
  player's mean option x and mean `possession_epv_for_start`; reliability residualised on option x and x + distance.
- **G4**: 15 cases from the v2 main outputs, seed `STEP5_SEED`: 4 from the top decile of D, 4 from the bottom decile,
  2 ahogado, 2 yermo (main verdict), 3 random; one image each plus `outputs/step5_review/review_form.md`.

<!-- V2 RESULTS BELOW ARE WRITTEN BY scripts/step5_gate.py --stage v2report -->

_Results generated 2026-10-18 20:57 by `scripts/step5_gate.py --stage v2report`. Every number below is [MEASURED] from `outputs/step5_v2_*.csv`. CIs: BCa (95%, B = 1000 match resamples + 20 jackknife)._

### v2.1 Descriptives

| variant | n passes with D | mean D | sd D | share D > 0 | mean Dpct | mean EV chosen | mean EV typical | mean max EV | share chosen = max EV | share chosen = typical (argmax pi) | verdict rate q0.05 | verdict rate q0.1 | verdict rate q0.2 | support v2 good share q0.05 | support v2 good share q0.1 | support v2 good share q0.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ii2 | 15572 | 0.00177 | 0.008145 | 0.567 | 0.5512 | 0.01256 | 0.01079 | 0.02544 | 0.1247 | 0.4724 | 0.07032 | 0.1254 | 0.2196 | 0.05864 | 0.1094 | 0.2087 |
| iii | 15572 | 0.001772 | 0.007594 | 0.5898 | 0.5562 | 0.01185 | 0.01008 | 0.02339 | 0.1313 | 0.4724 | 0.06884 | 0.1193 | 0.2176 | 0.05781 | 0.1081 | 0.2081 |
| i2 | 15572 | 0.001947 | 0.00862 | 0.5917 | 0.5549 | 0.01323 | 0.01128 | 0.02521 | 0.145 | 0.4724 | 0.06569 | 0.1191 | 0.2188 | 0.05848 | 0.1085 | 0.2069 |
| zone | 15572 | 0.001428 | 0.006327 | 0.6178 | 0.5433 | 0.0105 | 0.009073 | 0.0181 | 0.1781 | 0.4724 | 0.06685 | 0.1194 | 0.217 | 0.05758 | 0.1083 | 0.2088 |

Support split shares (ahogado / yermo among verdicts) for every q × q_v:

| variant | q | q_v | verdicts | ahogado share | yermo share | mean tau | mean n_viable |
|---|---|---|---|---|---|---|---|
| ii2 | 0.05 | 0.05 | 1095 | 0.7644 | 0.2356 | 0.4431 | 8.05 |
| ii2 | 0.05 | 0.1 | 1095 | 0.7708 | 0.2292 | 0.5708 | 6.864 |
| ii2 | 0.05 | 0.2 | 1095 | 0.768 | 0.232 | 0.7357 | 5.07 |
| ii2 | 0.1 | 0.05 | 1952 | 0.7275 | 0.2725 | 0.4431 | 8.05 |
| ii2 | 0.1 | 0.1 | 1952 | 0.7403 | 0.2597 | 0.5708 | 6.864 |
| ii2 | 0.1 | 0.2 | 1952 | 0.7121 | 0.2879 | 0.7357 | 5.07 |
| ii2 | 0.2 | 0.05 | 3420 | 0.6684 | 0.3316 | 0.4431 | 8.05 |
| ii2 | 0.2 | 0.1 | 3420 | 0.669 | 0.331 | 0.5708 | 6.864 |
| ii2 | 0.2 | 0.2 | 3420 | 0.6594 | 0.3406 | 0.7357 | 5.07 |
| iii | 0.05 | 0.05 | 1072 | 0.7733 | 0.2267 | 0.4431 | 8.05 |
| iii | 0.05 | 0.1 | 1072 | 0.792 | 0.208 | 0.5708 | 6.864 |
| iii | 0.05 | 0.2 | 1072 | 0.7733 | 0.2267 | 0.7357 | 5.07 |
| iii | 0.1 | 0.05 | 1857 | 0.7431 | 0.2569 | 0.4431 | 8.05 |
| iii | 0.1 | 0.1 | 1857 | 0.7458 | 0.2542 | 0.5708 | 6.864 |
| iii | 0.1 | 0.2 | 1857 | 0.7237 | 0.2763 | 0.7357 | 5.07 |
| iii | 0.2 | 0.05 | 3388 | 0.6786 | 0.3214 | 0.4431 | 8.05 |
| iii | 0.2 | 0.1 | 3388 | 0.6877 | 0.3123 | 0.5708 | 6.864 |
| iii | 0.2 | 0.2 | 3388 | 0.6644 | 0.3356 | 0.7357 | 5.07 |
| i2 | 0.05 | 0.05 | 1023 | 0.7986 | 0.2014 | 0.4431 | 8.05 |
| i2 | 0.05 | 0.1 | 1023 | 0.8016 | 0.1984 | 0.5708 | 6.864 |
| i2 | 0.05 | 0.2 | 1023 | 0.7928 | 0.2072 | 0.7357 | 5.07 |
| i2 | 0.1 | 0.05 | 1855 | 0.745 | 0.255 | 0.4431 | 8.05 |
| i2 | 0.1 | 0.1 | 1855 | 0.7504 | 0.2496 | 0.5708 | 6.864 |
| i2 | 0.1 | 0.2 | 1855 | 0.7202 | 0.2798 | 0.7357 | 5.07 |
| i2 | 0.2 | 0.05 | 3407 | 0.6856 | 0.3144 | 0.4431 | 8.05 |
| i2 | 0.2 | 0.1 | 3407 | 0.6856 | 0.3144 | 0.5708 | 6.864 |
| i2 | 0.2 | 0.2 | 3407 | 0.6657 | 0.3343 | 0.7357 | 5.07 |
| zone | 0.05 | 0.05 | 1041 | 0.8309 | 0.1691 | 0.4431 | 8.05 |
| zone | 0.05 | 0.1 | 1041 | 0.8473 | 0.1527 | 0.5708 | 6.864 |
| zone | 0.05 | 0.2 | 1041 | 0.8684 | 0.1316 | 0.7357 | 5.07 |
| zone | 0.1 | 0.05 | 1859 | 0.7902 | 0.2098 | 0.4431 | 8.05 |
| zone | 0.1 | 0.1 | 1859 | 0.8015 | 0.1985 | 0.5708 | 6.864 |
| zone | 0.1 | 0.2 | 1859 | 0.8069 | 0.1931 | 0.7357 | 5.07 |
| zone | 0.2 | 0.05 | 3379 | 0.7227 | 0.2773 | 0.4431 | 8.05 |
| zone | 0.2 | 0.1 | 3379 | 0.7369 | 0.2631 | 0.5708 | 6.864 |
| zone | 0.2 | 0.2 | 3379 | 0.7251 | 0.2749 | 0.7357 | 5.07 |

### v2.2 Gate results

| variant | criterion | value | lo | hi | pass |
|---|---|---|---|---|---|
| ii2 | G2 rel D | 0.5878 | 0.5224 | 0.7362 | True |
| ii2 | G2 rel support v2 q=0.1 | 0.7651 | 0.7082 | 0.8489 | True |
| ii2 | G1a rel(D) - R2_oof | 0.2221 | 0.000894 | 0.4898 | True |
| ii2 | G1b rel(D residualised on SC) | 0.3484 | 0.08567 | 0.6743 | True |
| ii2 | G3 d [pass_epv_total] testable=True | 0.04781 | -0.194 | 0.246 | False |
| ii2 | G3 d [succ_minus_xpass] testable=True | 0.3942 | 0.3646 | 0.5037 | True |
| ii2 | G3 d [xpass] testable=True | 0.885 | 0.839 | 0.9762 | True |
| iii | G2 rel D | 0.5264 | 0.3798 | 0.7146 | True |
| iii | G2 rel support v2 q=0.1 | 0.8088 | 0.7979 | 0.8511 | True |
| iii | G1a rel(D) - R2_oof | 0.1935 | -0.05428 | 0.4324 | False |
| iii | G1b rel(D residualised on SC) | 0.2678 | -0.08793 | 0.5559 | False |
| iii | G3 d [pass_epv_total] testable=True | 0.0239 | -0.2353 | 0.2163 | False |
| iii | G3 d [succ_minus_xpass] testable=True | 0.3696 | 0.3121 | 0.5013 | True |
| iii | G3 d [xpass] testable=True | 0.8212 | 0.7516 | 0.9281 | True |
| i2 | G2 rel D | 0.4811 | 0.2865 | 0.6998 | True |
| i2 | G2 rel support v2 q=0.1 | 0.7652 | 0.7099 | 0.8385 | True |
| i2 | G1a rel(D) - R2_oof | 0.1097 | -0.3125 | 0.3162 | False |
| i2 | G1b rel(D residualised on SC) | 0.1944 | -0.2722 | 0.5032 | False |
| i2 | G3 d [pass_epv_total] testable=True | 0.0292 | -0.2175 | 0.2074 | False |
| i2 | G3 d [succ_minus_xpass] testable=True | 0.3488 | 0.276 | 0.4987 | True |
| i2 | G3 d [xpass] testable=True | 0.8454 | 0.7802 | 0.9693 | True |
| zone | G2 rel D | 0.5751 | 0.4812 | 0.7195 | True |
| zone | G2 rel support v2 q=0.1 | 0.6782 | 0.625 | 0.7942 | True |
| zone | G1a rel(D) - R2_oof | 0.2961 | 0.03366 | 0.5566 | True |
| zone | G1b rel(D residualised on SC) | 0.3878 | 0.1722 | 0.6085 | True |
| zone | G3 d [pass_epv_total] testable=True | 0.04302 | -0.1792 | 0.2456 | False |
| zone | G3 d [succ_minus_xpass] testable=True | 0.3481 | 0.3207 | 0.4414 | True |
| zone | G3 d [xpass] testable=True | 0.9054 | 0.8924 | 0.9937 | True |

Informational rows (G1 R², G3 components and power, v1 scores):

| variant | criterion | value | lo | hi | pass |
|---|---|---|---|---|---|
| ii2 | G2 rel Dpct (info) | 0.5534 | 0.3587 | 0.7378 | True |
| ii2 | G2 rel v1 pct (info) | 0.8882 | 0.8764 | 0.9285 | True |
| ii2 | G2 rel support v1 q=0.1 (info) | 0.9849 | 0.9845 | 0.9893 | True |
| ii2 | G1 R2_oof(D ~ SC aggregates) (info) | 0.3657 | 0.2505 | 0.55 |  |
| ii2 | G3 info: rho_ours split-half | 0.352 | 0.2516 | 0.5096 |  |
| ii2 | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| ii2 | G3 info: rho_cross [pass_epv_total] | 0.2051 | 0.1519 | 0.3445 |  |
| ii2 | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2529 | 0.1767 | 0.3668 |  |
| ii2 | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.2418 |  |  |  |
| ii2 | G3 info: rho_ours split-half | 0.352 | 0.2516 | 0.5096 |  |
| ii2 | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| ii2 | G3 info: rho_cross [succ_minus_xpass] | -0.06731 | -0.2036 | 0.04151 |  |
| ii2 | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3269 | 0.3178 | 0.4163 |  |
| ii2 | G3 info: min detectable d (est - lo) [succ_minus_xpass] | 0.02964 |  |  |  |
| ii2 | G3 info: rho_ours split-half | 0.352 | 0.2516 | 0.5096 |  |
| ii2 | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| ii2 | G3 info: rho_cross [xpass] | -0.3808 | -0.443 | -0.3513 |  |
| ii2 | G3 info: ceiling = max attainable d [xpass] | 0.5042 | 0.4743 | 0.5732 |  |
| ii2 | G3 info: min detectable d (est - lo) [xpass] | 0.04596 |  |  |  |
| iii | G2 rel Dpct (info) | 0.5663 | 0.4097 | 0.7644 | True |
| iii | G2 rel v1 pct (info) | 0.8666 | 0.8535 | 0.9087 | True |
| iii | G2 rel support v1 q=0.1 (info) | 0.9854 | 0.9854 | 0.9887 | True |
| iii | G1 R2_oof(D ~ SC aggregates) (info) | 0.3329 | 0.2155 | 0.5276 |  |
| iii | G3 info: rho_ours split-half | 0.3144 | 0.1766 | 0.4744 |  |
| iii | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| iii | G3 info: rho_cross [pass_epv_total] | 0.2151 | 0.1753 | 0.3528 |  |
| iii | G3 info: ceiling = max attainable d [pass_epv_total] | 0.239 | 0.1525 | 0.3534 |  |
| iii | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.2592 |  |  |  |
| iii | G3 info: rho_ours split-half | 0.3144 | 0.1766 | 0.4744 |  |
| iii | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| iii | G3 info: rho_cross [succ_minus_xpass] | -0.06062 | -0.2017 | 0.06042 |  |
| iii | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.309 | 0.2909 | 0.3978 |  |
| iii | G3 info: min detectable d (est - lo) [succ_minus_xpass] | 0.05749 |  |  |  |
| iii | G3 info: rho_ours split-half | 0.3144 | 0.1766 | 0.4744 |  |
| iii | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| iii | G3 info: rho_cross [xpass] | -0.3448 | -0.4082 | -0.3106 |  |
| iii | G3 info: ceiling = max attainable d [xpass] | 0.4765 | 0.4263 | 0.5674 |  |
| iii | G3 info: min detectable d (est - lo) [xpass] | 0.06964 |  |  |  |
| i2 | G2 rel Dpct (info) | 0.6057 | 0.4709 | 0.7818 | True |
| i2 | G2 rel v1 pct (info) | 0.8577 | 0.8473 | 0.8904 | True |
| i2 | G2 rel support v1 q=0.1 (info) | 0.9861 | 0.9873 | 0.9874 | True |
| i2 | G1 R2_oof(D ~ SC aggregates) (info) | 0.3714 | 0.2955 | 0.5698 |  |
| i2 | G3 info: rho_ours split-half | 0.3144 | 0.2077 | 0.5016 |  |
| i2 | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| i2 | G3 info: rho_cross [pass_epv_total] | 0.2098 | 0.1659 | 0.3368 |  |
| i2 | G3 info: ceiling = max attainable d [pass_epv_total] | 0.239 | 0.1661 | 0.3579 |  |
| i2 | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.2467 |  |  |  |
| i2 | G3 info: rho_ours split-half | 0.3144 | 0.2077 | 0.5016 |  |
| i2 | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| i2 | G3 info: rho_cross [succ_minus_xpass] | -0.03979 | -0.1792 | 0.1024 |  |
| i2 | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.309 | 0.2973 | 0.42 |  |
| i2 | G3 info: min detectable d (est - lo) [succ_minus_xpass] | 0.0728 |  |  |  |
| i2 | G3 info: rho_ours split-half | 0.3144 | 0.2077 | 0.5016 |  |
| i2 | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| i2 | G3 info: rho_cross [xpass] | -0.369 | -0.4498 | -0.337 |  |
| i2 | G3 info: ceiling = max attainable d [xpass] | 0.4765 | 0.4314 | 0.5625 |  |
| i2 | G3 info: min detectable d (est - lo) [xpass] | 0.06528 |  |  |  |
| zone | G2 rel Dpct (info) | 0.5987 | 0.4865 | 0.7807 | True |
| zone | G2 rel v1 pct (info) | 0.8319 | 0.8053 | 0.8817 | True |
| zone | G2 rel support v1 q=0.1 (info) | 0.9752 | 0.9763 | 0.9785 | True |
| zone | G1 R2_oof(D ~ SC aggregates) (info) | 0.2791 | 0.1982 | 0.4504 |  |
| zone | G3 info: rho_ours split-half | 0.4123 | 0.3306 | 0.595 |  |
| zone | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| zone | G3 info: rho_cross [pass_epv_total] | 0.2307 | 0.1823 | 0.3554 |  |
| zone | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2737 | 0.217 | 0.3546 |  |
| zone | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.2223 |  |  |  |
| zone | G3 info: rho_ours split-half | 0.4123 | 0.3306 | 0.595 |  |
| zone | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| zone | G3 info: rho_cross [succ_minus_xpass] | 0.005778 | -0.1448 | 0.1319 |  |
| zone | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3539 | 0.3536 | 0.46 |  |
| zone | G3 info: min detectable d (est - lo) [succ_minus_xpass] | 0.02742 |  |  |  |
| zone | G3 info: rho_ours split-half | 0.4123 | 0.3306 | 0.595 |  |
| zone | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| zone | G3 info: rho_cross [xpass] | -0.3597 | -0.4185 | -0.3425 |  |
| zone | G3 info: ceiling = max attainable d [xpass] | 0.5457 | 0.5306 | 0.6131 |  |
| zone | G3 info: min detectable d (est - lo) [xpass] | 0.01303 |  |  |  |

### v2.3 Reliability, main split and main n_min (all splits and n_min in `step5_v2_reliability.csv`)

| variant | output | nmin | n_players | rel_SB | lo | hi | pass |
|---|---|---|---|---|---|---|---|
| ii2 | D | 21 | 111 | 0.5878 | 0.5224 | 0.7362 | True |
| ii2 | Dpct | 21 | 111 | 0.5534 | 0.3587 | 0.7378 | True |
| ii2 | v1 pct | 21 | 111 | 0.8882 | 0.8764 | 0.9285 | True |
| ii2 | support v2 q=0.05 | 256 | 106 | 0.7059 | 0.4903 | 0.8323 | True |
| ii2 | support v2 q=0.1 | 256 | 106 | 0.7651 | 0.7082 | 0.8489 | True |
| ii2 | support v2 q=0.2 | 256 | 106 | 0.789 | 0.7331 | 0.8687 | True |
| ii2 | support v1 q=0.1 | 256 | 106 | 0.9849 | 0.9845 | 0.9893 | True |
| iii | D | 21 | 111 | 0.5264 | 0.3798 | 0.7146 | True |
| iii | Dpct | 21 | 111 | 0.5663 | 0.4097 | 0.7644 | True |
| iii | v1 pct | 21 | 111 | 0.8666 | 0.8535 | 0.9087 | True |
| iii | support v2 q=0.05 | 256 | 106 | 0.7098 | 0.6424 | 0.8112 | True |
| iii | support v2 q=0.1 | 256 | 106 | 0.8088 | 0.7979 | 0.8511 | True |
| iii | support v2 q=0.2 | 256 | 106 | 0.7929 | 0.751 | 0.869 | True |
| iii | support v1 q=0.1 | 256 | 106 | 0.9854 | 0.9854 | 0.9887 | True |
| i2 | D | 21 | 111 | 0.4811 | 0.2865 | 0.6998 | True |
| i2 | Dpct | 21 | 111 | 0.6057 | 0.4709 | 0.7818 | True |
| i2 | v1 pct | 21 | 111 | 0.8577 | 0.8473 | 0.8904 | True |
| i2 | support v2 q=0.05 | 256 | 106 | 0.7261 | 0.5676 | 0.8416 | True |
| i2 | support v2 q=0.1 | 256 | 106 | 0.7652 | 0.7099 | 0.8385 | True |
| i2 | support v2 q=0.2 | 256 | 106 | 0.7818 | 0.7123 | 0.8697 | True |
| i2 | support v1 q=0.1 | 256 | 106 | 0.9861 | 0.9873 | 0.9874 | True |
| zone | D | 21 | 111 | 0.5751 | 0.4812 | 0.7195 | True |
| zone | Dpct | 21 | 111 | 0.5987 | 0.4865 | 0.7807 | True |
| zone | v1 pct | 21 | 111 | 0.8319 | 0.8053 | 0.8817 | True |
| zone | support v2 q=0.05 | 256 | 106 | 0.6017 | 0.5047 | 0.7534 | True |
| zone | support v2 q=0.1 | 256 | 106 | 0.6782 | 0.625 | 0.7942 | True |
| zone | support v2 q=0.2 | 256 | 106 | 0.7046 | 0.6591 | 0.7974 | True |
| zone | support v1 q=0.1 | 256 | 106 | 0.9752 | 0.9763 | 0.9785 | True |

### v2.4 Diagnostics: style / role / position, v2 vs v1

| variant | output | stat | value | lo | hi |
|---|---|---|---|---|---|
| ii2 | D | spearman vs player mean xpass | -0.6019 | -0.725 | -0.5573 |
| ii2 | D | spearman vs player mean ball_x_ctx | 0.3023 | 0.2764 | 0.4445 |
| ii2 | D | spearman vs player mean possession_epv_for_start | 0.3006 | 0.2544 | 0.4603 |
| ii2 | D | spearman vs player mean pass_epv_total | 0.2824 | 0.1554 | 0.4856 |
| ii2 | D | adjusted R2 on position group (role) | 0.1758 | 0.09429 | 0.3981 |
| ii2 | Dpct | spearman vs player mean xpass | -0.3352 | -0.4114 | -0.2082 |
| ii2 | Dpct | spearman vs player mean ball_x_ctx | 0.08132 | 0.005421 | 0.2625 |
| ii2 | Dpct | spearman vs player mean possession_epv_for_start | 0.06105 | -0.03747 | 0.2469 |
| ii2 | Dpct | spearman vs player mean pass_epv_total | 0.2585 | 0.1119 | 0.4301 |
| ii2 | Dpct | adjusted R2 on position group (role) | -0.01363 | -0.04569 | 0.06935 |
| ii2 | v1 pct | spearman vs player mean xpass | -0.8334 | -0.8784 | -0.8139 |
| ii2 | v1 pct | spearman vs player mean ball_x_ctx | 0.7855 | 0.732 | 0.872 |
| ii2 | v1 pct | spearman vs player mean possession_epv_for_start | 0.8004 | 0.7553 | 0.8823 |
| ii2 | v1 pct | spearman vs player mean pass_epv_total | 0.2976 | 0.2427 | 0.4266 |
| ii2 | v1 pct | adjusted R2 on position group (role) | 0.615 | 0.5523 | 0.7129 |
| ii2 | D | rel residualised on ball_x_ctx | 0.5351 | 0.4084 | 0.711 |
| ii2 | D | rel residualised on ball_x_ctx+dist_chosen | 0.5401 | 0.4471 | 0.7274 |
| ii2 | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.4077 | 0.147 | 0.6767 |
| ii2 | Dpct | rel residualised on ball_x_ctx | 0.5548 | 0.3767 | 0.7385 |
| ii2 | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.5538 | 0.4012 | 0.7335 |
| ii2 | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5527 | 0.4602 | 0.7066 |
| ii2 | v1 pct | rel residualised on ball_x_ctx | 0.6693 | 0.5416 | 0.8038 |
| ii2 | v1 pct | rel residualised on ball_x_ctx+dist_chosen | 0.6705 | 0.5675 | 0.8035 |
| ii2 | v1 pct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.591 | 0.5338 | 0.7151 |
| ii2 | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.02388 | -0.2126 | 0.2439 |
| ii2 | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.3243 | 0.2918 | 0.4563 |
| ii2 | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | -0.00327 | -0.2366 | 0.1877 |
| ii2 | support v2 q=0.1 | rel residualised on x | 0.7664 | 0.7025 | 0.8533 |
| ii2 | support v2 q=0.1 | rel residualised on x+dist | 0.7544 | 0.6895 | 0.8488 |
| ii2 | support v1 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.9405 | 0.9248 | 0.9663 |
| ii2 | support v1 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.3445 | -0.5536 | -0.2009 |
| ii2 | support v1 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.9419 | 0.9408 | 0.9516 |
| ii2 | support v1 q=0.1 | rel residualised on x | 0.9476 | 0.9436 | 0.9631 |
| ii2 | support v1 q=0.1 | rel residualised on x+dist | 0.9195 | 0.9115 | 0.942 |
| ii2 | D | spearman vs support v2 (players in both units) | -0.1668 | -0.3916 | -0.02308 |
| iii | D | spearman vs player mean xpass | -0.5528 | -0.6989 | -0.5046 |
| iii | D | spearman vs player mean ball_x_ctx | 0.2413 | 0.1961 | 0.4012 |
| iii | D | spearman vs player mean possession_epv_for_start | 0.2443 | 0.1954 | 0.4226 |
| iii | D | spearman vs player mean pass_epv_total | 0.2974 | 0.1824 | 0.488 |
| iii | D | adjusted R2 on position group (role) | 0.1375 | 0.06036 | 0.3511 |
| iii | Dpct | spearman vs player mean xpass | -0.2727 | -0.3469 | -0.1466 |
| iii | Dpct | spearman vs player mean ball_x_ctx | 0.02813 | -0.05453 | 0.2058 |
| iii | Dpct | spearman vs player mean possession_epv_for_start | 0.01314 | -0.07636 | 0.2185 |
| iii | Dpct | spearman vs player mean pass_epv_total | 0.2684 | 0.1307 | 0.4448 |
| iii | Dpct | adjusted R2 on position group (role) | -0.0205 | -0.04605 | 0.04193 |
| iii | v1 pct | spearman vs player mean xpass | -0.8292 | -0.8829 | -0.8071 |
| iii | v1 pct | spearman vs player mean ball_x_ctx | 0.7565 | 0.7148 | 0.8426 |
| iii | v1 pct | spearman vs player mean possession_epv_for_start | 0.7685 | 0.7253 | 0.856 |
| iii | v1 pct | spearman vs player mean pass_epv_total | 0.2964 | 0.2359 | 0.4492 |
| iii | v1 pct | adjusted R2 on position group (role) | 0.5879 | 0.5385 | 0.6774 |
| iii | D | rel residualised on ball_x_ctx | 0.4875 | 0.2809 | 0.6882 |
| iii | D | rel residualised on ball_x_ctx+dist_chosen | 0.4982 | 0.3367 | 0.7397 |
| iii | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.3468 | 0.05612 | 0.632 |
| iii | Dpct | rel residualised on ball_x_ctx | 0.5651 | 0.4302 | 0.7568 |
| iii | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.5648 | 0.4706 | 0.765 |
| iii | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5446 | 0.4662 | 0.7093 |
| iii | v1 pct | rel residualised on ball_x_ctx | 0.6799 | 0.5735 | 0.7952 |
| iii | v1 pct | rel residualised on ball_x_ctx+dist_chosen | 0.6847 | 0.6 | 0.7844 |
| iii | v1 pct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5299 | 0.4114 | 0.6846 |
| iii | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.0934 | -0.103 | 0.3081 |
| iii | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.2806 | 0.1859 | 0.431 |
| iii | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.06707 | -0.1363 | 0.2427 |
| iii | support v2 q=0.1 | rel residualised on x | 0.8057 | 0.7894 | 0.8498 |
| iii | support v2 q=0.1 | rel residualised on x+dist | 0.7954 | 0.7823 | 0.8449 |
| iii | support v1 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.9364 | 0.9195 | 0.964 |
| iii | support v1 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.3502 | -0.5698 | -0.215 |
| iii | support v1 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.9396 | 0.9369 | 0.9497 |
| iii | support v1 q=0.1 | rel residualised on x | 0.9471 | 0.9425 | 0.9592 |
| iii | support v1 q=0.1 | rel residualised on x+dist | 0.929 | 0.927 | 0.9436 |
| iii | D | spearman vs support v2 (players in both units) | -0.1922 | -0.4611 | -0.03875 |
| i2 | D | spearman vs player mean xpass | -0.6098 | -0.7136 | -0.5745 |
| i2 | D | spearman vs player mean ball_x_ctx | 0.3282 | 0.3057 | 0.4464 |
| i2 | D | spearman vs player mean possession_epv_for_start | 0.3315 | 0.3055 | 0.4693 |
| i2 | D | spearman vs player mean pass_epv_total | 0.2894 | 0.1696 | 0.486 |
| i2 | D | adjusted R2 on position group (role) | 0.18 | 0.09298 | 0.4059 |
| i2 | Dpct | spearman vs player mean xpass | -0.3447 | -0.4488 | -0.1944 |
| i2 | Dpct | spearman vs player mean ball_x_ctx | 0.1178 | 0.03106 | 0.2859 |
| i2 | Dpct | spearman vs player mean possession_epv_for_start | 0.1031 | 0.009104 | 0.2974 |
| i2 | Dpct | spearman vs player mean pass_epv_total | 0.2712 | 0.121 | 0.4202 |
| i2 | Dpct | adjusted R2 on position group (role) | -0.0115 | -0.04516 | 0.06357 |
| i2 | v1 pct | spearman vs player mean xpass | -0.8283 | -0.8729 | -0.8085 |
| i2 | v1 pct | spearman vs player mean ball_x_ctx | 0.7542 | 0.7147 | 0.8397 |
| i2 | v1 pct | spearman vs player mean possession_epv_for_start | 0.7646 | 0.7228 | 0.8492 |
| i2 | v1 pct | spearman vs player mean pass_epv_total | 0.2834 | 0.2094 | 0.4308 |
| i2 | v1 pct | adjusted R2 on position group (role) | 0.5533 | 0.4961 | 0.6615 |
| i2 | D | rel residualised on ball_x_ctx | 0.4097 | 0.0746 | 0.6124 |
| i2 | D | rel residualised on ball_x_ctx+dist_chosen | 0.4104 | 0.08024 | 0.6151 |
| i2 | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.2535 | -0.2176 | 0.5381 |
| i2 | Dpct | rel residualised on ball_x_ctx | 0.604 | 0.4703 | 0.7818 |
| i2 | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.6063 | 0.4965 | 0.7832 |
| i2 | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.6105 | 0.5424 | 0.7419 |
| i2 | v1 pct | rel residualised on ball_x_ctx | 0.6501 | 0.5333 | 0.7722 |
| i2 | v1 pct | rel residualised on ball_x_ctx+dist_chosen | 0.6517 | 0.5537 | 0.7655 |
| i2 | v1 pct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.4718 | 0.334 | 0.6489 |
| i2 | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.0321 | -0.2019 | 0.2697 |
| i2 | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.3277 | 0.2447 | 0.4699 |
| i2 | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.01973 | -0.205 | 0.2195 |
| i2 | support v2 q=0.1 | rel residualised on x | 0.7659 | 0.7069 | 0.8394 |
| i2 | support v2 q=0.1 | rel residualised on x+dist | 0.7453 | 0.6791 | 0.8304 |
| i2 | support v1 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.9288 | 0.9047 | 0.962 |
| i2 | support v1 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.3634 | -0.5728 | -0.2308 |
| i2 | support v1 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.935 | 0.9295 | 0.9528 |
| i2 | support v1 q=0.1 | rel residualised on x | 0.9498 | 0.9522 | 0.9575 |
| i2 | support v1 q=0.1 | rel residualised on x+dist | 0.9324 | 0.9356 | 0.9425 |
| i2 | D | spearman vs support v2 (players in both units) | -0.02184 | -0.2286 | 0.1802 |
| zone | D | spearman vs player mean xpass | -0.5241 | -0.6368 | -0.4688 |
| zone | D | spearman vs player mean ball_x_ctx | 0.3752 | 0.3591 | 0.477 |
| zone | D | spearman vs player mean possession_epv_for_start | 0.3874 | 0.3597 | 0.5003 |
| zone | D | spearman vs player mean pass_epv_total | 0.361 | 0.2928 | 0.5236 |
| zone | D | adjusted R2 on position group (role) | 0.1557 | 0.07936 | 0.3213 |
| zone | Dpct | spearman vs player mean xpass | -0.3551 | -0.4721 | -0.2409 |
| zone | Dpct | spearman vs player mean ball_x_ctx | 0.2651 | 0.1958 | 0.4225 |
| zone | Dpct | spearman vs player mean possession_epv_for_start | 0.2567 | 0.1871 | 0.432 |
| zone | Dpct | spearman vs player mean pass_epv_total | 0.3991 | 0.3445 | 0.502 |
| zone | Dpct | adjusted R2 on position group (role) | 0.03874 | -0.02148 | 0.1314 |
| zone | v1 pct | spearman vs player mean xpass | -0.7412 | -0.8076 | -0.7171 |
| zone | v1 pct | spearman vs player mean ball_x_ctx | 0.729 | 0.6864 | 0.8185 |
| zone | v1 pct | spearman vs player mean possession_epv_for_start | 0.7448 | 0.7026 | 0.8374 |
| zone | v1 pct | spearman vs player mean pass_epv_total | 0.3018 | 0.2348 | 0.4487 |
| zone | v1 pct | adjusted R2 on position group (role) | 0.4995 | 0.4411 | 0.6382 |
| zone | D | rel residualised on ball_x_ctx | 0.4912 | 0.3184 | 0.6955 |
| zone | D | rel residualised on ball_x_ctx+dist_chosen | 0.507 | 0.3478 | 0.72 |
| zone | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.4214 | 0.1749 | 0.65 |
| zone | Dpct | rel residualised on ball_x_ctx | 0.5676 | 0.4105 | 0.7746 |
| zone | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.5665 | 0.4178 | 0.7784 |
| zone | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5727 | 0.4975 | 0.7302 |
| zone | v1 pct | rel residualised on ball_x_ctx | 0.6116 | 0.4055 | 0.7607 |
| zone | v1 pct | rel residualised on ball_x_ctx+dist_chosen | 0.5975 | 0.379 | 0.7381 |
| zone | v1 pct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5043 | 0.2655 | 0.6493 |
| zone | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.1339 | -0.06011 | 0.3285 |
| zone | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.07551 | -0.3476 | 0.1048 |
| zone | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.1378 | -0.04183 | 0.2694 |
| zone | support v2 q=0.1 | rel residualised on x | 0.6799 | 0.614 | 0.7905 |
| zone | support v2 q=0.1 | rel residualised on x+dist | 0.6814 | 0.6164 | 0.789 |
| zone | support v1 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.8955 | 0.8592 | 0.9299 |
| zone | support v1 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.3191 | -0.5576 | -0.1786 |
| zone | support v1 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.8939 | 0.8692 | 0.9241 |
| zone | support v1 q=0.1 | rel residualised on x | 0.8714 | 0.8732 | 0.9085 |
| zone | support v1 q=0.1 | rel residualised on x+dist | 0.8715 | 0.869 | 0.9106 |
| zone | D | spearman vs support v2 (players in both units) | 0.06241 | -0.0603 | 0.2858 |

### v2.5 Pass level (execution descriptive; D and v1 percentile vs xPass)

| variant | n | mean | sd | q0.01 | q0.05 | q0.25 | q0.5 | q0.75 | q0.95 | q0.99 | mean | successful | mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ii2 | 15522 | 0.0005838 | 0.0172 | -0.05025 | -0.02265 | -0.0005252 | 0.0005862 | 0.002573 | 0.01762 | 0.06028 | 0.003534 | -0.01532 |
| iii | 15522 | 0.001291 | 0.017 | -0.04643 | -0.02121 | -0.0002039 | 0.0008167 | 0.003059 | 0.01886 | 0.06509 | 0.004107 | -0.01388 |
| i2 | 15522 | -8.547e-05 | 0.01759 | -0.05727 | -0.02389 | -0.001211 | 0.0003509 | 0.002249 | 0.01746 | 0.0588 | 0.002927 | -0.01633 |
| zone | 15522 | 0.001524 | 0.01534 | -0.04323 | -0.02019 | 0.0001145 | 0.001047 | 0.003277 | 0.01812 | 0.05833 | 0.004028 | -0.01197 |


| variant | output | vs | spearman | lo | hi | n |
|---|---|---|---|---|---|---|
| ii2 | execution | pass_epv_total | 0.3914 | 0.3648 | 0.4207 | 14558 |
| ii2 | execution | xpass | -0.06674 | -0.09443 | -0.03932 | 14686 |
| ii2 | D | xpass | -0.4786 | -0.4962 | -0.4632 | 14730 |
| ii2 | D | pass_epv_total | 0.1859 | 0.1671 | 0.2016 | 14594 |
| ii2 | Dpct | xpass | -0.4295 | -0.4513 | -0.4098 | 14730 |
| ii2 | v1 pct | xpass | -0.6776 | -0.6919 | -0.6633 | 14730 |
| iii | execution | pass_epv_total | 0.4242 | 0.3957 | 0.4536 | 14558 |
| iii | execution | xpass | -0.1214 | -0.1501 | -0.0964 | 14686 |
| iii | D | xpass | -0.4414 | -0.4601 | -0.4269 | 14730 |
| iii | D | pass_epv_total | 0.184 | 0.1655 | 0.1991 | 14594 |
| iii | Dpct | xpass | -0.3906 | -0.4105 | -0.3708 | 14730 |
| iii | v1 pct | xpass | -0.6288 | -0.6452 | -0.6144 | 14730 |
| i2 | execution | pass_epv_total | 0.3392 | 0.3083 | 0.3687 | 14558 |
| i2 | execution | xpass | -0.00244 | -0.0272 | 0.02391 | 14686 |
| i2 | D | xpass | -0.4484 | -0.4685 | -0.4337 | 14730 |
| i2 | D | pass_epv_total | 0.1857 | 0.1669 | 0.201 | 14594 |
| i2 | Dpct | xpass | -0.3931 | -0.4137 | -0.3745 | 14730 |
| i2 | v1 pct | xpass | -0.6281 | -0.6438 | -0.6124 | 14730 |
| zone | execution | pass_epv_total | 0.4327 | 0.4062 | 0.4596 | 14558 |
| zone | execution | xpass | -0.1787 | -0.204 | -0.1477 | 14686 |
| zone | D | xpass | -0.3287 | -0.3541 | -0.306 | 14730 |
| zone | D | pass_epv_total | 0.1973 | 0.1792 | 0.2108 | 14594 |
| zone | Dpct | xpass | -0.2816 | -0.3054 | -0.2605 | 14730 |
| zone | v1 pct | xpass | -0.4851 | -0.5069 | -0.4607 | 14730 |

### v2.6 Verdict per the pre-registered v2 rule

- **ii2**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**
- **iii**: G1 FAIL; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**
- **i2**: G1 FAIL; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**
- **zone**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**


_v2report runtime 132 s._

<!-- V2 HAND-WRITTEN NOTES BELOW (kept by --stage v2report) -->
### v2.7 Interpretation (written by hand after the run; every number is from `outputs/step5_v2_*.csv`)

**Verdict under the pre-registered v2 rule: REORIENT** for (ii), and also for (iii), (i) and zone. The user's G4 review
is still pending (`outputs/step5_review/review_form.md`).
- (ii): G1 passes: G1a 0.22 [0.001; 0.49], G1b 0.35 [0.09; 0.67]. G2 passes for D, 0.59 [0.52; 0.74], and for
  support v2, 0.77 [0.71; 0.85]. G3 fails: against EPV-added, d = 0.05 [−0.19; 0.25].
- (iii) and (i): G1 fails, because the lower bounds of G1a and G1b are below 0. Zone: G1 passes.

**G3 and its power.**
- **EPV-added.** It is now "testable": ρ_SC = 0.18 [0.06; 0.38] under BCa. But the smallest d the test can detect
  (0.24) is about equal to the largest d it could ever see (the ceiling, 0.25). So G3 against EPV-added could only pass
  if the two rankings were completely unrelated. Its failure tells us nothing about agreement.
- **succ_minus_xpass.** d = 0.39 [0.36; 0.50], with ρ_cross = −0.07: D ranks players differently from completion over
  expected.
- **xpass.** d = 0.88 [0.84; 0.98] does **not** show novelty. It comes from a negative ρ_cross (−0.38), because D is
  still anti-correlated with mean xPass. Under the rule this reference counts as passed, but the rule as a whole fails
  because EPV-added fails.

**Decision, v1 → v2.** Player-level Spearman correlations, with D and then Dpct for v2:

| correlate | v1 | v2 D | v2 Dpct |
|---|---|---|---|
| mean xPass | −0.83 | −0.60 | −0.34 |
| mean ball x | 0.79 | 0.30 | 0.08 |
| mean `possession_epv_for_start` | 0.80 | 0.30 | 0.06 |
| adjusted R² on position group | 0.61 | 0.18 | −0.01 |

- **Reliability.** Raw: 0.89 (v1) → 0.59 (D) / 0.55 (Dpct). After residualising on ball x + chosen distance + xPass:
  0.59 → 0.41 [0.15; 0.68] (D) / 0.55 [0.46; 0.71] (Dpct).
- **Habit and style are largely gone.** Most of the v1 reliability was style and role. The percentile version keeps
  almost all of its reliability after the risk and role covariates are removed.
- **D still carries a risk premium.** Its EV-difference scale rewards players whose risky forward choices pay under
  EPV. This is the expected residual, and it is a property of V, not of D. For step 6, Dpct looks like the cleaner
  main score. That is post-hoc, so it would need a new pre-registration.
- **Choices.** Chosen = most typical option (argmax π) in 47% of passes. Mean D = +0.0018, and D > 0 in 57% of passes.

**Support, v1 → v2.**
- **Correlations.** With the player's mean option x: 0.94 → 0.02 [−0.21; 0.24]. With the mean
  `possession_epv_for_start` of his own passes: 0.94 → −0.003.
- **Reliability.** 0.985 → 0.77. After residualising on option x: 0.95 → 0.77. The score no longer encodes team-shape
  position, and it stays reliable.
- **Weakness.** It fails the odd/even split at main n_min: 0.20 [−0.55; 0.56]. It passes at the 0.25 and 0.75 levels.
- **Verdict rate.** 12.5% at q = 0.10. It is above the nominal level because the reference is out of fold.
- **Split.** Ahogado / yermo = 74% / 26% at q = q_v = 0.10, and 66–87% ahogado across all q × q_v and variants.
  Better balanced than v1 (88%), but still dominated by ahogado. Learned τ: mean 0.57 at q_v = 0.10.
- **Decision vs support.** D and support v2 are weakly negatively related at player level (−0.17 [−0.39; −0.02]).

**Execution (descriptive only).**
- Per-pass Spearman with `pass_epv_total`: 0.39 [0.36; 0.42].
- Distribution: median 0.0006, 5–95% range [−0.023; 0.018], mean +0.0035 on successful passes and −0.015 on failed
  ones.

**Kernel.** The distance kernel is not used in v2, because π already carries distance and executability. The h grid
remains a step 7 sensitivity only.

**CI caveat.** With only 20 matches, the jackknife acceleration is noisy. Where the bootstrap bias is extreme (z0 at
its clip), a BCa interval can exclude the point estimate. Examples: support v1 (i) 0.986 [0.987; 0.987] and zone
G3-xpass. Read those intervals as approximate.

**Rerun** (build about 165 s, v2report about 130 s, v2cases about 25 s; 1 process):
`set PYTHONIOENCODING=utf-8 && .venv\Scripts\python.exe scripts\step5_gate.py --stage v2all`.
v1 is unchanged: `--stage all` / `--stage diag`.

<!-- V3 SECTION (pre-registration hand-written; results written by scripts/step5_gate.py --stage v3report) -->
# v3: offside options removed, learned pass feasibility in the option success probability

## v3.0 Pre-registered criteria (written 19-10-2026, BEFORE any v3 number was computed)

Why v3 (user review of the 15 v2 cases, `outputs/step5_v2_review_cases.csv`): in cases 10 and 11 the best-EV option was
an offside player; in cases 8, 10, 12, 13 and 14 the best-EV option was judged practically impossible (lofted, a
defender within ~0.05–0.9 m of the lane, passer pressed at ~1–4 m, often moving away from the pass; p 0.5–0.8 but block
D gives p_avail 0.00–0.09). Cause: P(success) is learned only on attempted passes (censoring), so infeasible passes
are never seen failing. All constants are in the `STEP5_V3_` block of `params.py`.

**1. Offside.** An option whose receiver is `offside=True` is not an option (the law applies). It is removed from EV
max, the typical-choice weights (π renormalised over the non-offside options), the support verdict and player support
score, and the viable counts. The chosen option is always kept (if the actual receiver was flagged offside the pass is
still scored; count reported). The offside-kept version is a sensitivity only.

**2. Feasibility (structural choice model, `scripts/step5_feasibility.py`).**
- Model: P(choose j | pass) = f_j exp(β EV_j) / Σ_k f_k exp(β EV_k) over the non-offside teammates, f_j = σ(a + b·g_j).
  EV_j = main-variant (ii2) EV with the step 3 p (success given attempt).
- **Declared assumption (REGLA):** players choose among feasible options roughly by EV; what EV cannot explain about
  which options are never chosen is attributed to feasibility, through execution geometry only.
- g_j (execution geometry and passer state only; **no pass distance, no value term**): passer velocity along the pass
  (speed·cos angle to velocity, `passer_v_along`); cos(angle to incoming ball) × one-touch (block D inputs,
  `step3v5_avail`); passer pressure kernel K_p = Σ_opp exp(−d²/2h_p²) over opponent–passer distances (`dp_*`); lane
  kernel K_l = Σ_opp exp(−s²/2h_l²) over opponents projecting inside the lane (`dl_*`); trajectory (lofted indicator,
  `traj`); interactions ground×K_l, lofted×K_l, lofted×K_p (space to lift the ball). Features standardised in fold.
- Bandwidths h_p, h_l LEARNED by in-fold maximum likelihood over a wide REGLA grid (0.5–12 m); a bandwidth at a grid
  edge is reported as AT_BOUND.
- Fit (a, b, β) by maximum likelihood on the chosen options of executed passes (passes whose receiver is offside are
  excluded from the fit), 5 match-grouped folds (step 3 folds), in-fold fits, OOF f used downstream. Reported: full-data
  β and b with match-cluster sandwich CIs (95%), f curves along each g with delta-method CIs, identification (Hessian
  condition number, correlation of f-parameters with β), OOF log-likelihood per pass vs EV-only logit (f ≡ 1) and vs
  the simpler f = p_exec_oof / max_j p_exec_oof, with BCa match-bootstrap CIs.
- **P_opt = f_j × p_j**, EV_j = P_opt V_success + (1 − P_opt) V_loss. **Failure-to-execute loss location:** step 4 has
  no hypothetical loss state at the passer's location (`step4_option_values` has V_loss only at the option destination,
  and `V_contact` is the passing team's value, not a loss), so the loss is V_loss **at the destination**, as before.
  The same OOF f is applied to every variant (ii2, iii, i2, zone).
- Sensitivities: (S1) offside kept; (S2) f = p_exec_oof / max_j p_exec_oof instead of the structural f.

**3. Validation.**
- **(v1)** user-flagged infeasible best options (cases 8, 10, 12, 13, 14): pass for a case if the v3 best-EV option is
  a different player from the v2 best-EV option (the user did not flag any other option). Reported case by case, k/5.
- **(v2)** user-OK cases (1, 2, 3, 4, 5, 7, 9, 15): the decision verdict does not flip. Primary: sign of D (above /
  below the typical choice) unchanged; secondary: support verdict (q = 0.10) unchanged. Agreement count k/8 each.
- (v1)/(v2) are a small expert check on 13 cases, **not a statistical test**.
- **(v3)** population: mean f of chosen options vs mean f of all non-offside options (difference, BCa); among best-EV
  options, the share with f below the 5th percentile of chosen-option f (threshold LEARNED), v3 vs v2 best options
  (both evaluated with the same OOF f): passes if the BCa upper bound of (v3 − v2) < 0.
- **(v4)** gate G1/G2/G3 re-run exactly as the v2 rule (BCa, same B, same n_min, same references) for (ii) main, (iii),
  (i) and zone. Verdict rule unchanged: CONTINUE / REORIENT / STOP as in v2.0.
- **(v5)** player-level Spearman of D (and Dpct) with mean xPass, mean ball x, and adjusted R² on role, v3 vs v2.
- **Review set v3:** 15 new cases (seed `STEP5_V3_CASE_SEED` = 20261020, REGLA), same strata as v2, drawn from passes not
  in the v2 set; plus the v2 flagged cases (8, 10, 12, 13, 14, and 11 for offside) re-rendered with v3 outputs.
  Folder `outputs/step5_review_v3/`, `review_page.md`.

### v3.0b Amendment (written 19-10-2026 after the feasibility fit, BEFORE any v3 EV, gate or case number)

The pre-registered identification check (`outputs/step5_v3_feas_params.csv`, `_ident.csv`) gives a = −3.96 [−4.20;
−3.72]: f is in the exponential regime of the sigmoid for almost every option (mean OOF f 0.07 over non-offside
options, 0.19 over chosen options). In that regime the likelihood depends on f only through the ratios f_j / f_k within
a pass, and the level is identified only by the sigmoid's curvature, i.e. by the functional form. A mean f of 0.19 on
passes that were in fact executed shows that the raw level is not an executability probability, and P_opt = f·p would
shrink every option towards V_loss. **Main definition amended:** f̃_j = f_j / max_k f_k over the pass's non-offside
options. The most feasible option of each pass is treated as feasible, so only the identified ratios are used; this is
the same normalisation as S2. The pre-registered raw σ level is kept as sensitivity **S3**. Everything else is
unchanged. Sensitivities S1–S3 are reported for the main variant ii2 only.

<!-- V3 RESULTS BELOW ARE WRITTEN BY scripts/step5_gate.py --stage v3report -->

_Results generated 2026-10-19 11:30 by `scripts/step5_gate.py --stage  (info)report`. Every number below is [MEASURED] from `outputs/step5_ (info)_*.csv`. CIs: BCa (95%, B = 1000 match resamples + 20 jackknife)._

###  (info).1 Descriptives

| variant | n passes with D | mean D | sd D | share D > 0 | mean Dpct | mean EV chosen | mean EV typical | mean max EV | share chosen = max EV | share chosen = typical (argmax pi) | verdict rate q0.05 | verdict rate q0.1 | verdict rate q0.2 | support v2 good share q0.05 | support v2 good share q0.1 | support v2 good share q0.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ii2 | 15572 | 0.003828 | 0.01335 | 0.7327 | 0.5595 | 0.004576 | 0.0007479 | 0.01186 | 0.4158 | 0.4741 | 0.06306 | 0.1165 | 0.2182 | 0.05784 | 0.1087 | 0.2057 |
| iii | 15572 | 0.003823 | 0.01287 | 0.737 | 0.5614 | 0.004141 | 0.0003181 | 0.01105 | 0.4371 | 0.4741 | 0.06229 | 0.1169 | 0.2183 | 0.0567 | 0.1076 | 0.2058 |
| i2 | 15572 | 0.003979 | 0.01448 | 0.723 | 0.558 | 0.004299 | 0.00032 | 0.01222 | 0.4512 | 0.4741 | 0.06512 | 0.1198 | 0.2144 | 0.05798 | 0.1065 | 0.2062 |
| zone | 15572 | 0.003332 | 0.01158 | 0.7045 | 0.5607 | 0.002415 | -0.0009174 | 0.009462 | 0.4709 | 0.4741 | 0.06563 | 0.1124 | 0.2124 | 0.05654 | 0.1068 | 0.2054 |

Support split shares (ahogado / yermo among verdicts) for every q × q_v:

| variant | q | q_v | verdicts | ahogado share | yermo share | mean tau | mean n_viable |
|---|---|---|---|---|---|---|---|
| ii2 | 0.05 | 0.05 | 982 | 0.5621 | 0.4379 | 0.04102 | 6.191 |
| ii2 | 0.05 | 0.1 | 982 | 0.5468 | 0.4532 | 0.09765 | 4.832 |
| ii2 | 0.05 | 0.2 | 982 | 0.5499 | 0.4501 | 0.2454 | 3.338 |
| ii2 | 0.1 | 0.05 | 1814 | 0.5612 | 0.4388 | 0.04102 | 6.191 |
| ii2 | 0.1 | 0.1 | 1814 | 0.5441 | 0.4559 | 0.09765 | 4.832 |
| ii2 | 0.1 | 0.2 | 1814 | 0.5452 | 0.4548 | 0.2454 | 3.338 |
| ii2 | 0.2 | 0.05 | 3398 | 0.5377 | 0.4623 | 0.04102 | 6.191 |
| ii2 | 0.2 | 0.1 | 3398 | 0.5188 | 0.4812 | 0.09765 | 4.832 |
| ii2 | 0.2 | 0.2 | 3398 | 0.5171 | 0.4829 | 0.2454 | 3.338 |
| iii | 0.05 | 0.05 | 970 | 0.5773 | 0.4227 | 0.04102 | 6.191 |
| iii | 0.05 | 0.1 | 970 | 0.5732 | 0.4268 | 0.09765 | 4.832 |
| iii | 0.05 | 0.2 | 970 | 0.5804 | 0.4196 | 0.2454 | 3.338 |
| iii | 0.1 | 0.05 | 1820 | 0.5764 | 0.4236 | 0.04102 | 6.191 |
| iii | 0.1 | 0.1 | 1820 | 0.5571 | 0.4429 | 0.09765 | 4.832 |
| iii | 0.1 | 0.2 | 1820 | 0.5593 | 0.4407 | 0.2454 | 3.338 |
| iii | 0.2 | 0.05 | 3399 | 0.5443 | 0.4557 | 0.04102 | 6.191 |
| iii | 0.2 | 0.1 | 3399 | 0.5234 | 0.4766 | 0.09765 | 4.832 |
| iii | 0.2 | 0.2 | 3399 | 0.5202 | 0.4798 | 0.2454 | 3.338 |
| i2 | 0.05 | 0.05 | 1014 | 0.5937 | 0.4063 | 0.04102 | 6.191 |
| i2 | 0.05 | 0.1 | 1014 | 0.568 | 0.432 | 0.09765 | 4.832 |
| i2 | 0.05 | 0.2 | 1014 | 0.5799 | 0.4201 | 0.2454 | 3.338 |
| i2 | 0.1 | 0.05 | 1865 | 0.5668 | 0.4332 | 0.04102 | 6.191 |
| i2 | 0.1 | 0.1 | 1865 | 0.5437 | 0.4563 | 0.09765 | 4.832 |
| i2 | 0.1 | 0.2 | 1865 | 0.555 | 0.445 | 0.2454 | 3.338 |
| i2 | 0.2 | 0.05 | 3339 | 0.5379 | 0.4621 | 0.04102 | 6.191 |
| i2 | 0.2 | 0.1 | 3339 | 0.5112 | 0.4888 | 0.09765 | 4.832 |
| i2 | 0.2 | 0.2 | 3339 | 0.5088 | 0.4912 | 0.2454 | 3.338 |
| zone | 0.05 | 0.05 | 1022 | 0.5978 | 0.4022 | 0.04102 | 6.191 |
| zone | 0.05 | 0.1 | 1022 | 0.592 | 0.408 | 0.09765 | 4.832 |
| zone | 0.05 | 0.2 | 1022 | 0.6037 | 0.3963 | 0.2454 | 3.338 |
| zone | 0.1 | 0.05 | 1750 | 0.5674 | 0.4326 | 0.04102 | 6.191 |
| zone | 0.1 | 0.1 | 1750 | 0.5554 | 0.4446 | 0.09765 | 4.832 |
| zone | 0.1 | 0.2 | 1750 | 0.5503 | 0.4497 | 0.2454 | 3.338 |
| zone | 0.2 | 0.05 | 3307 | 0.547 | 0.453 | 0.04102 | 6.191 |
| zone | 0.2 | 0.1 | 3307 | 0.5204 | 0.4796 | 0.09765 | 4.832 |
| zone | 0.2 | 0.2 | 3307 | 0.5222 | 0.4778 | 0.2454 | 3.338 |

###  (info).2 Gate results

| variant | criterion | value | lo | hi | pass |
|---|---|---|---|---|---|
| ii2 | G2 rel D | 0.5425 | 0.4852 | 0.6959 | True |
| ii2 | G2 rel support v2 q=0.1 | 0.8336 | 0.819 | 0.8709 | True |
| ii2 | G1a rel(D) - R2_oof | 0.5067 | 0.3137 | 0.9061 | True |
| ii2 | G1b rel(D residualised on SC) | 0.5243 | 0.4799 | 0.6982 | True |
| ii2 | G3 d [pass_epv_total] testable=True | 0.08028 | -0.09966 | 0.2935 | False |
| ii2 | G3 d [succ_minus_xpass] testable=True | 0.464 | 0.4694 | 0.4696 | True |
| ii2 | G3 d [xpass] testable=True | 0.6363 | 0.6057 | 0.7518 | True |
| iii | G2 rel D | 0.5383 | 0.4918 | 0.6713 | True |
| iii | G2 rel support v2 q=0.1 | 0.8453 | 0.8368 | 0.8943 | True |
| iii | G1a rel(D) - R2_oof | 0.5226 | 0.3587 | 0.9242 | True |
| iii | G1b rel(D residualised on SC) | 0.5326 | 0.503 | 0.6848 | True |
| iii | G3 d [pass_epv_total] testable=True | 0.07472 | -0.1118 | 0.2904 | False |
| iii | G3 d [succ_minus_xpass] testable=True | 0.4482 | 0.4534 | 0.4536 | True |
| iii | G3 d [xpass] testable=True | 0.6324 | 0.613 | 0.7588 | True |
| i2 | G2 rel D | 0.515 | 0.4535 | 0.6853 | True |
| i2 | G2 rel support v2 q=0.1 | 0.827 | 0.8292 | 0.8644 | True |
| i2 | G1a rel(D) - R2_oof | 0.5104 | 0.3067 | 0.9723 | True |
| i2 | G1b rel(D residualised on SC) | 0.5136 | 0.4751 | 0.6723 | True |
| i2 | G3 d [pass_epv_total] testable=True | 0.07049 | -0.1191 | 0.2816 | False |
| i2 | G3 d [succ_minus_xpass] testable=True | 0.4468 | 0.4621 | 0.4624 | True |
| i2 | G3 d [xpass] testable=True | 0.5989 | 0.5626 | 0.725 | True |
| zone | G2 rel D | 0.5232 | 0.4534 | 0.6738 | True |
| zone | G2 rel support v2 q=0.1 | 0.8296 | 0.8089 | 0.87 | True |
| zone | G1a rel(D) - R2_oof | 0.5251 | 0.3365 | 1.001 | True |
| zone | G1b rel(D residualised on SC) | 0.514 | 0.4642 | 0.66 | True |
| zone | G3 d [pass_epv_total] testable=True | 0.08678 | -0.07756 | 0.3272 | False |
| zone | G3 d [succ_minus_xpass] testable=True | 0.4568 | 0.4673 | 0.4676 | True |
| zone | G3 d [xpass] testable=True | 0.6203 | 0.614 | 0.7841 | True |

Informational rows (G1 R², G3 components and power, v1 scores):

| variant | criterion | value | lo | hi | pass |
|---|---|---|---|---|---|
| ii2 | G2 rel Dpct (info) | 0.4658 | 0.3456 | 0.663 | True |
| ii2 | G2 rel v1 pct (info) | 0.8882 | 0.8764 | 0.9285 | True |
| ii2 | G2 rel support v1 q=0.1 (info) | 0.9849 | 0.9845 | 0.9893 | True |
| ii2 | G1 R2_oof(D ~ SC aggregates) (info) | 0.03572 | -0.05693 | 0.1971 |  |
| ii2 | G3 info: rho_ours split-half | 0.3416 | 0.2808 | 0.5193 |  |
| ii2 | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| ii2 | G3 info: rho_cross [pass_epv_total] | 0.1688 | 0.118 | 0.3189 |  |
| ii2 | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2491 | 0.2019 | 0.3779 |  |
| ii2 | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.1799 |  |  |  |
| ii2 | G3 info: rho_ours split-half | 0.3416 | 0.2808 | 0.5193 |  |
| ii2 | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| ii2 | G3 info: rho_cross [succ_minus_xpass] | -0.1419 | -0.2056 | -0.1319 |  |
| ii2 | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3221 | 0.3355 | 0.3589 |  |
| ii2 | G3 info: min detectable d (est - lo) [succ_minus_xpass] | -0.005444 |  |  |  |
| ii2 | G3 info: rho_ours split-half | 0.3416 | 0.2808 | 0.5193 |  |
| ii2 | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| ii2 | G3 info: rho_cross [xpass] | -0.1396 | -0.2541 | -0.06362 |  |
| ii2 | G3 info: ceiling = max attainable d [xpass] | 0.4967 | 0.4913 | 0.5732 |  |
| ii2 | G3 info: min detectable d (est - lo) [xpass] | 0.03057 |  |  |  |
| iii | G2 rel Dpct (info) | 0.4817 | 0.4233 | 0.6426 | True |
| iii | G2 rel v1 pct (info) | 0.8666 | 0.8535 | 0.9087 | True |
| iii | G2 rel support v1 q=0.1 (info) | 0.9854 | 0.9854 | 0.9887 | True |
| iii | G1 R2_oof(D ~ SC aggregates) (info) | 0.01572 | -0.08974 | 0.1857 |  |
| iii | G3 info: rho_ours split-half | 0.347 | 0.2965 | 0.5125 |  |
| iii | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| iii | G3 info: rho_cross [pass_epv_total] | 0.1763 | 0.1282 | 0.3205 |  |
| iii | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2511 | 0.2061 | 0.3723 |  |
| iii | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.1865 |  |  |  |
| iii | G3 info: rho_ours split-half | 0.347 | 0.2965 | 0.5125 |  |
| iii | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| iii | G3 info: rho_cross [succ_minus_xpass] | -0.1236 | -0.196 | -0.1052 |  |
| iii | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3246 | 0.3501 | 0.3544 |  |
| iii | G3 info: min detectable d (est - lo) [succ_minus_xpass] | -0.005183 |  |  |  |
| iii | G3 info: rho_ours split-half | 0.347 | 0.2965 | 0.5125 |  |
| iii | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| iii | G3 info: rho_cross [xpass] | -0.1319 | -0.2463 | -0.05292 |  |
| iii | G3 info: ceiling = max attainable d [xpass] | 0.5006 | 0.4983 | 0.5696 |  |
| iii | G3 info: min detectable d (est - lo) [xpass] | 0.01942 |  |  |  |
| i2 | G2 rel Dpct (info) | 0.4789 | 0.4019 | 0.6254 | True |
| i2 | G2 rel v1 pct (info) | 0.8577 | 0.8473 | 0.8904 | True |
| i2 | G2 rel support v1 q=0.1 (info) | 0.9861 | 0.9873 | 0.9874 | True |
| i2 | G1 R2_oof(D ~ SC aggregates) (info) | 0.004688 | -0.1084 | 0.1693 |  |
| i2 | G3 info: rho_ours split-half | 0.3239 | 0.2493 | 0.4993 |  |
| i2 | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| i2 | G3 info: rho_cross [pass_epv_total] | 0.1721 | 0.1226 | 0.3309 |  |
| i2 | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2426 | 0.1875 | 0.3715 |  |
| i2 | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.1896 |  |  |  |
| i2 | G3 info: rho_ours split-half | 0.3239 | 0.2493 | 0.4993 |  |
| i2 | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| i2 | G3 info: rho_cross [succ_minus_xpass] | -0.1332 | -0.2072 | -0.1224 |  |
| i2 | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3136 | 0.3257 | 0.352 |  |
| i2 | G3 info: min detectable d (est - lo) [succ_minus_xpass] | -0.0153 |  |  |  |
| i2 | G3 info: rho_ours split-half | 0.3239 | 0.2493 | 0.4993 |  |
| i2 | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| i2 | G3 info: rho_cross [xpass] | -0.1152 | -0.2353 | -0.03678 |  |
| i2 | G3 info: ceiling = max attainable d [xpass] | 0.4836 | 0.4657 | 0.5685 |  |
| i2 | G3 info: min detectable d (est - lo) [xpass] | 0.03624 |  |  |  |
| zone | G2 rel Dpct (info) | 0.433 | 0.3458 | 0.5802 | True |
| zone | G2 rel v1 pct (info) | 0.8319 | 0.8053 | 0.8817 | True |
| zone | G2 rel support v1 q=0.1 (info) | 0.9752 | 0.9763 | 0.9785 | True |
| zone | G1 R2_oof(D ~ SC aggregates) (info) | -0.001807 | -0.0747 | 0.1451 |  |
| zone | G3 info: rho_ours split-half | 0.3549 | 0.2981 | 0.4969 |  |
| zone | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| zone | G3 info: rho_cross [pass_epv_total] | 0.1671 | 0.1165 | 0.3112 |  |
| zone | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2539 | 0.2206 | 0.3645 |  |
| zone | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.1643 |  |  |  |
| zone | G3 info: rho_ours split-half | 0.3549 | 0.2981 | 0.4969 |  |
| zone | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| zone | G3 info: rho_cross [succ_minus_xpass] | -0.1285 | -0.198 | -0.1337 |  |
| zone | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3283 | 0.3441 | 0.3732 |  |
| zone | G3 info: min detectable d (est - lo) [succ_minus_xpass] | -0.0105 |  |  |  |
| zone | G3 info: rho_ours split-half | 0.3549 | 0.2981 | 0.4969 |  |
| zone | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| zone | G3 info: rho_cross [xpass] | -0.114 | -0.2391 | -0.04675 |  |
| zone | G3 info: ceiling = max attainable d [xpass] | 0.5063 | 0.5064 | 0.5587 |  |
| zone | G3 info: min detectable d (est - lo) [xpass] | 0.006294 |  |  |  |

###  (info).3 Reliability, main split and main n_min (all splits and n_min in `step5_ (info)_reliability.csv`)

| variant | output | nmin | n_players | rel_SB | lo | hi | pass |
|---|---|---|---|---|---|---|---|
| ii2 | D | 21 | 111 | 0.5425 | 0.4852 | 0.6959 | True |
| ii2 | Dpct | 21 | 111 | 0.4658 | 0.3456 | 0.663 | True |
| ii2 | v1 pct | 21 | 111 | 0.8882 | 0.8764 | 0.9285 | True |
| ii2 | support v2 q=0.05 | 256 | 101 | 0.8229 | 0.8359 | 0.8464 | True |
| ii2 | support v2 q=0.1 | 256 | 101 | 0.8336 | 0.819 | 0.8709 | True |
| ii2 | support v2 q=0.2 | 256 | 101 | 0.874 | 0.8567 | 0.9092 | True |
| ii2 | support v1 q=0.1 | 256 | 106 | 0.9849 | 0.9845 | 0.9893 | True |
| iii | D | 21 | 111 | 0.5383 | 0.4918 | 0.6713 | True |
| iii | Dpct | 21 | 111 | 0.4817 | 0.4233 | 0.6426 | True |
| iii | v1 pct | 21 | 111 | 0.8666 | 0.8535 | 0.9087 | True |
| iii | support v2 q=0.05 | 256 | 101 | 0.7871 | 0.7912 | 0.8128 | True |
| iii | support v2 q=0.1 | 256 | 101 | 0.8453 | 0.8368 | 0.8943 | True |
| iii | support v2 q=0.2 | 256 | 101 | 0.8904 | 0.8865 | 0.9152 | True |
| iii | support v1 q=0.1 | 256 | 106 | 0.9854 | 0.9854 | 0.9887 | True |
| i2 | D | 21 | 111 | 0.515 | 0.4535 | 0.6853 | True |
| i2 | Dpct | 21 | 111 | 0.4789 | 0.4019 | 0.6254 | True |
| i2 | v1 pct | 21 | 111 | 0.8577 | 0.8473 | 0.8904 | True |
| i2 | support v2 q=0.05 | 256 | 101 | 0.8178 | 0.8195 | 0.8575 | True |
| i2 | support v2 q=0.1 | 256 | 101 | 0.827 | 0.8292 | 0.8644 | True |
| i2 | support v2 q=0.2 | 256 | 101 | 0.8874 | 0.8843 | 0.9135 | True |
| i2 | support v1 q=0.1 | 256 | 106 | 0.9861 | 0.9873 | 0.9874 | True |
| zone | D | 21 | 111 | 0.5232 | 0.4534 | 0.6738 | True |
| zone | Dpct | 21 | 111 | 0.433 | 0.3458 | 0.5802 | True |
| zone | v1 pct | 21 | 111 | 0.8319 | 0.8053 | 0.8817 | True |
| zone | support v2 q=0.05 | 256 | 101 | 0.7491 | 0.7334 | 0.8146 | True |
| zone | support v2 q=0.1 | 256 | 101 | 0.8296 | 0.8089 | 0.87 | True |
| zone | support v2 q=0.2 | 256 | 101 | 0.8909 | 0.8901 | 0.9094 | True |
| zone | support v1 q=0.1 | 256 | 106 | 0.9752 | 0.9763 | 0.9785 | True |

###  (info).4 Diagnostics: style / role / position,  (info) vs v1

| variant | output | stat | value | lo | hi |
|---|---|---|---|---|---|
| ii2 | D | spearman vs player mean xpass | -0.2574 | -0.4077 | -0.1606 |
| ii2 | D | spearman vs player mean ball_x_ctx | 0.1099 | 0.05746 | 0.2454 |
| ii2 | D | spearman vs player mean possession_epv_for_start | 0.1599 | 0.1102 | 0.2918 |
| ii2 | D | spearman vs player mean pass_epv_total | 0.1491 | -0.008038 | 0.3167 |
| ii2 | D | adjusted R2 on position group (role) | 0.06208 | 0.02117 | 0.1614 |
| ii2 | Dpct | spearman vs player mean xpass | -0.238 | -0.392 | -0.1588 |
| ii2 | Dpct | spearman vs player mean ball_x_ctx | 0.1752 | 0.0766 | 0.333 |
| ii2 | Dpct | spearman vs player mean possession_epv_for_start | 0.1924 | 0.09188 | 0.3387 |
| ii2 | Dpct | spearman vs player mean pass_epv_total | 0.1021 | -0.0372 | 0.2445 |
| ii2 | Dpct | adjusted R2 on position group (role) | 0.1118 | 0.05321 | 0.2366 |
| ii2 | v1 pct | spearman vs player mean xpass | -0.8334 | -0.8784 | -0.8139 |
| ii2 | v1 pct | spearman vs player mean ball_x_ctx | 0.7855 | 0.732 | 0.872 |
| ii2 | v1 pct | spearman vs player mean possession_epv_for_start | 0.8004 | 0.7553 | 0.8823 |
| ii2 | v1 pct | spearman vs player mean pass_epv_total | 0.2976 | 0.2427 | 0.4266 |
| ii2 | v1 pct | adjusted R2 on position group (role) | 0.615 | 0.5523 | 0.7129 |
| ii2 | D | rel residualised on ball_x_ctx | 0.5557 | 0.5152 | 0.6993 |
| ii2 | D | rel residualised on ball_x_ctx+dist_chosen | 0.583 | 0.5603 | 0.6936 |
| ii2 | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5346 | 0.4873 | 0.6542 |
| ii2 | Dpct | rel residualised on ball_x_ctx | 0.4632 | 0.3296 | 0.6557 |
| ii2 | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.4602 | 0.3282 | 0.6601 |
| ii2 | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.4158 | 0.2659 | 0.6233 |
| ii2 | v1 pct | rel residualised on ball_x_ctx | 0.6693 | 0.5416 | 0.8038 |
| ii2 | v1 pct | rel residualised on ball_x_ctx+dist_chosen | 0.6705 | 0.5675 | 0.8035 |
| ii2 | v1 pct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.591 | 0.5338 | 0.7151 |
| ii2 | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.1042 | -0.1134 | 0.3218 |
| ii2 | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.1289 | -0.001897 | 0.3626 |
| ii2 | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.09023 | -0.1373 | 0.2807 |
| ii2 | support v2 q=0.1 | rel residualised on x | 0.8354 | 0.8154 | 0.8766 |
| ii2 | support v2 q=0.1 | rel residualised on x+dist | 0.7443 | 0.617 | 0.841 |
| ii2 | support v1 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.9405 | 0.9248 | 0.9663 |
| ii2 | support v1 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.3445 | -0.5536 | -0.2009 |
| ii2 | support v1 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.9419 | 0.9408 | 0.9516 |
| ii2 | support v1 q=0.1 | rel residualised on x | 0.9476 | 0.9436 | 0.9631 |
| ii2 | support v1 q=0.1 | rel residualised on x+dist | 0.9195 | 0.9115 | 0.942 |
| ii2 | D | spearman vs support v2 (players in both units) | -0.06804 | -0.2794 | 0.1148 |
| iii | D | spearman vs player mean xpass | -0.2522 | -0.4167 | -0.1632 |
| iii | D | spearman vs player mean ball_x_ctx | 0.09812 | 0.05214 | 0.2157 |
| iii | D | spearman vs player mean possession_epv_for_start | 0.1519 | 0.109 | 0.2764 |
| iii | D | spearman vs player mean pass_epv_total | 0.166 | 0.02251 | 0.3392 |
| iii | D | adjusted R2 on position group (role) | 0.05266 | 0.01797 | 0.1316 |
| iii | Dpct | spearman vs player mean xpass | -0.2165 | -0.3684 | -0.1166 |
| iii | Dpct | spearman vs player mean ball_x_ctx | 0.1419 | 0.02921 | 0.3176 |
| iii | Dpct | spearman vs player mean possession_epv_for_start | 0.1647 | 0.05072 | 0.322 |
| iii | Dpct | spearman vs player mean pass_epv_total | 0.09269 | -0.07052 | 0.2363 |
| iii | Dpct | adjusted R2 on position group (role) | 0.1054 | 0.04305 | 0.215 |
| iii | v1 pct | spearman vs player mean xpass | -0.8292 | -0.8829 | -0.8071 |
| iii | v1 pct | spearman vs player mean ball_x_ctx | 0.7565 | 0.7148 | 0.8426 |
| iii | v1 pct | spearman vs player mean possession_epv_for_start | 0.7685 | 0.7253 | 0.856 |
| iii | v1 pct | spearman vs player mean pass_epv_total | 0.2964 | 0.2359 | 0.4492 |
| iii | v1 pct | adjusted R2 on position group (role) | 0.5879 | 0.5385 | 0.6774 |
| iii | D | rel residualised on ball_x_ctx | 0.5574 | 0.5256 | 0.6777 |
| iii | D | rel residualised on ball_x_ctx+dist_chosen | 0.5896 | 0.5843 | 0.6719 |
| iii | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5439 | 0.5148 | 0.6411 |
| iii | Dpct | rel residualised on ball_x_ctx | 0.4783 | 0.4124 | 0.6338 |
| iii | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.4845 | 0.417 | 0.6496 |
| iii | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.4461 | 0.3598 | 0.6179 |
| iii | v1 pct | rel residualised on ball_x_ctx | 0.6799 | 0.5735 | 0.7952 |
| iii | v1 pct | rel residualised on ball_x_ctx+dist_chosen | 0.6847 | 0.6 | 0.7844 |
| iii | v1 pct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5299 | 0.4114 | 0.6846 |
| iii | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.1346 | -0.07064 | 0.312 |
| iii | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.07875 | -0.04651 | 0.2735 |
| iii | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.1284 | -0.08395 | 0.2918 |
| iii | support v2 q=0.1 | rel residualised on x | 0.8526 | 0.8414 | 0.8936 |
| iii | support v2 q=0.1 | rel residualised on x+dist | 0.7636 | 0.7134 | 0.8628 |
| iii | support v1 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.9364 | 0.9195 | 0.964 |
| iii | support v1 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.3502 | -0.5698 | -0.215 |
| iii | support v1 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.9396 | 0.9369 | 0.9497 |
| iii | support v1 q=0.1 | rel residualised on x | 0.9471 | 0.9425 | 0.9592 |
| iii | support v1 q=0.1 | rel residualised on x+dist | 0.929 | 0.927 | 0.9436 |
| iii | D | spearman vs support v2 (players in both units) | 0.01264 | -0.1698 | 0.2122 |
| i2 | D | spearman vs player mean xpass | -0.2217 | -0.387 | -0.127 |
| i2 | D | spearman vs player mean ball_x_ctx | 0.08749 | 0.0276 | 0.2148 |
| i2 | D | spearman vs player mean possession_epv_for_start | 0.136 | 0.08207 | 0.265 |
| i2 | D | spearman vs player mean pass_epv_total | 0.1386 | -0.01535 | 0.3155 |
| i2 | D | adjusted R2 on position group (role) | 0.04888 | 0.006251 | 0.1548 |
| i2 | Dpct | spearman vs player mean xpass | -0.2597 | -0.4221 | -0.1829 |
| i2 | Dpct | spearman vs player mean ball_x_ctx | 0.2386 | 0.1308 | 0.4106 |
| i2 | Dpct | spearman vs player mean possession_epv_for_start | 0.264 | 0.1563 | 0.4254 |
| i2 | Dpct | spearman vs player mean pass_epv_total | 0.1019 | -0.02419 | 0.2562 |
| i2 | Dpct | adjusted R2 on position group (role) | 0.1671 | 0.1074 | 0.2966 |
| i2 | v1 pct | spearman vs player mean xpass | -0.8283 | -0.8729 | -0.8085 |
| i2 | v1 pct | spearman vs player mean ball_x_ctx | 0.7542 | 0.7147 | 0.8397 |
| i2 | v1 pct | spearman vs player mean possession_epv_for_start | 0.7646 | 0.7228 | 0.8492 |
| i2 | v1 pct | spearman vs player mean pass_epv_total | 0.2834 | 0.2094 | 0.4308 |
| i2 | v1 pct | adjusted R2 on position group (role) | 0.5533 | 0.4961 | 0.6615 |
| i2 | D | rel residualised on ball_x_ctx | 0.5365 | 0.4853 | 0.6952 |
| i2 | D | rel residualised on ball_x_ctx+dist_chosen | 0.5591 | 0.5203 | 0.682 |
| i2 | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5174 | 0.4536 | 0.6547 |
| i2 | Dpct | rel residualised on ball_x_ctx | 0.4611 | 0.3782 | 0.6059 |
| i2 | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.4674 | 0.3721 | 0.6181 |
| i2 | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.4347 | 0.3297 | 0.6131 |
| i2 | v1 pct | rel residualised on ball_x_ctx | 0.6501 | 0.5333 | 0.7722 |
| i2 | v1 pct | rel residualised on ball_x_ctx+dist_chosen | 0.6517 | 0.5537 | 0.7655 |
| i2 | v1 pct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.4718 | 0.334 | 0.6489 |
| i2 | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.09588 | -0.108 | 0.2949 |
| i2 | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.1211 | 0.02131 | 0.2982 |
| i2 | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.0966 | -0.09251 | 0.2726 |
| i2 | support v2 q=0.1 | rel residualised on x | 0.8384 | 0.8405 | 0.872 |
| i2 | support v2 q=0.1 | rel residualised on x+dist | 0.7363 | 0.6954 | 0.8268 |
| i2 | support v1 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.9288 | 0.9047 | 0.962 |
| i2 | support v1 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.3634 | -0.5728 | -0.2308 |
| i2 | support v1 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.935 | 0.9295 | 0.9528 |
| i2 | support v1 q=0.1 | rel residualised on x | 0.9498 | 0.9522 | 0.9575 |
| i2 | support v1 q=0.1 | rel residualised on x+dist | 0.9324 | 0.9356 | 0.9425 |
| i2 | D | spearman vs support v2 (players in both units) | 0.06482 | -0.082 | 0.2472 |
| zone | D | spearman vs player mean xpass | -0.1895 | -0.3612 | -0.09192 |
| zone | D | spearman vs player mean ball_x_ctx | 0.1155 | 0.04395 | 0.2846 |
| zone | D | spearman vs player mean possession_epv_for_start | 0.1796 | 0.1154 | 0.3331 |
| zone | D | spearman vs player mean pass_epv_total | 0.136 | -0.01168 | 0.2832 |
| zone | D | adjusted R2 on position group (role) | 0.05007 | 0.01199 | 0.1298 |
| zone | Dpct | spearman vs player mean xpass | -0.1074 | -0.2684 | 0.01638 |
| zone | Dpct | spearman vs player mean ball_x_ctx | 0.1898 | 0.05364 | 0.3846 |
| zone | Dpct | spearman vs player mean possession_epv_for_start | 0.2161 | 0.08353 | 0.3751 |
| zone | Dpct | spearman vs player mean pass_epv_total | 0.04094 | -0.1185 | 0.1978 |
| zone | Dpct | adjusted R2 on position group (role) | 0.05818 | 0.003237 | 0.17 |
| zone | v1 pct | spearman vs player mean xpass | -0.7412 | -0.8076 | -0.7171 |
| zone | v1 pct | spearman vs player mean ball_x_ctx | 0.729 | 0.6864 | 0.8185 |
| zone | v1 pct | spearman vs player mean possession_epv_for_start | 0.7448 | 0.7026 | 0.8374 |
| zone | v1 pct | spearman vs player mean pass_epv_total | 0.3018 | 0.2348 | 0.4487 |
| zone | v1 pct | adjusted R2 on position group (role) | 0.4995 | 0.4411 | 0.6382 |
| zone | D | rel residualised on ball_x_ctx | 0.5272 | 0.4691 | 0.6723 |
| zone | D | rel residualised on ball_x_ctx+dist_chosen | 0.5481 | 0.5045 | 0.6695 |
| zone | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5117 | 0.4324 | 0.6374 |
| zone | Dpct | rel residualised on ball_x_ctx | 0.4225 | 0.332 | 0.5761 |
| zone | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.4236 | 0.3253 | 0.6084 |
| zone | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.4201 | 0.3172 | 0.6043 |
| zone | v1 pct | rel residualised on ball_x_ctx | 0.6116 | 0.4055 | 0.7607 |
| zone | v1 pct | rel residualised on ball_x_ctx+dist_chosen | 0.5975 | 0.379 | 0.7381 |
| zone | v1 pct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5043 | 0.2655 | 0.6493 |
| zone | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | -0.02851 | -0.1969 | 0.0809 |
| zone | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.02179 | -0.1389 | 0.1299 |
| zone | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | -0.03072 | -0.1993 | 0.04471 |
| zone | support v2 q=0.1 | rel residualised on x | 0.8431 | 0.8129 | 0.8976 |
| zone | support v2 q=0.1 | rel residualised on x+dist | 0.7798 | 0.7143 | 0.8659 |
| zone | support v1 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.8955 | 0.8592 | 0.9299 |
| zone | support v1 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.3191 | -0.5576 | -0.1786 |
| zone | support v1 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.8939 | 0.8692 | 0.9241 |
| zone | support v1 q=0.1 | rel residualised on x | 0.8714 | 0.8732 | 0.9085 |
| zone | support v1 q=0.1 | rel residualised on x+dist | 0.8715 | 0.869 | 0.9106 |
| zone | D | spearman vs support v2 (players in both units) | 0.1107 | 0.01161 | 0.3018 |

###  (info).5 Pass level (execution descriptive; D and v1 percentile vs xPass)

| variant | n | mean | sd | q0.01 | q0.05 | q0.25 | q0.5 | q0.75 | q0.95 | q0.99 | mean | successful | mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ii2 | 15522 | 0.008559 | 0.02065 | -0.03773 | -0.01263 | 0.0001453 | 0.003451 | 0.0148 | 0.03822 | 0.09274 | 0.01111 | -0.005186 |
| iii | 15522 | 0.008992 | 0.02043 | -0.03482 | -0.012 | 0.0003121 | 0.003826 | 0.01516 | 0.03867 | 0.09378 | 0.0115 | -0.004519 |
| i2 | 15522 | 0.008832 | 0.02166 | -0.04083 | -0.01265 | -4.214e-05 | 0.003431 | 0.01583 | 0.04036 | 0.09376 | 0.01134 | -0.004673 |
| zone | 15522 | 0.009602 | 0.01891 | -0.03183 | -0.009766 | 0.0006895 | 0.004441 | 0.01671 | 0.03689 | 0.08741 | 0.01169 | -0.001651 |


| variant | output | vs | spearman | lo | hi | n |
|---|---|---|---|---|---|---|
| ii2 | execution | pass_epv_total | 0.3464 | 0.3228 | 0.3705 | 14558 |
| ii2 | execution | xpass | -0.05856 | -0.08527 | -0.0398 | 14686 |
| ii2 | D | xpass | -0.08186 | -0.09602 | -0.06664 | 14730 |
| ii2 | D | pass_epv_total | 0.0178 | 0.001749 | 0.03208 | 14594 |
| ii2 | Dpct | xpass | 0.04701 | 0.02814 | 0.06312 | 14730 |
| ii2 | v1 pct | xpass | -0.6776 | -0.6919 | -0.6633 | 14730 |
| iii | execution | pass_epv_total | 0.3623 | 0.3381 | 0.3877 | 14558 |
| iii | execution | xpass | -0.07885 | -0.1072 | -0.05836 | 14686 |
| iii | D | xpass | -0.06728 | -0.08095 | -0.05203 | 14730 |
| iii | D | pass_epv_total | 0.01124 | -0.00294 | 0.02612 | 14594 |
| iii | Dpct | xpass | 0.05875 | 0.04 | 0.07408 | 14730 |
| iii | v1 pct | xpass | -0.6288 | -0.6452 | -0.6144 | 14730 |
| i2 | execution | pass_epv_total | 0.3084 | 0.2823 | 0.3318 | 14558 |
| i2 | execution | xpass | -0.04622 | -0.07198 | -0.02825 | 14686 |
| i2 | D | xpass | -0.04087 | -0.05429 | -0.02495 | 14730 |
| i2 | D | pass_epv_total | 0.007452 | -0.006576 | 0.02097 | 14594 |
| i2 | Dpct | xpass | 0.08302 | 0.06681 | 0.09905 | 14730 |
| i2 | v1 pct | xpass | -0.6281 | -0.6438 | -0.6124 | 14730 |
| zone | execution | pass_epv_total | 0.358 | 0.3355 | 0.3803 | 14558 |
| zone | execution | xpass | -0.1335 | -0.1625 | -0.1105 | 14686 |
| zone | D | xpass | 0.06137 | 0.04806 | 0.08469 | 14730 |
| zone | D | pass_epv_total | -0.009444 | -0.01967 | 0.002972 | 14594 |
| zone | Dpct | xpass | 0.1696 | 0.1526 | 0.1898 | 14730 |
| zone | v1 pct | xpass | -0.4851 | -0.5069 | -0.4607 | 14730 |

###  (info).6 Verdict per the pre-registered v2 rule

- **ii2**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**
- **iii**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**
- **i2**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**
- **zone**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**


_ (info)report runtime 134 s._


### v3.F Feasibility model (`scripts/step5_feasibility.py`; [MEASURED] from `outputs/step5_v3_feas_*.csv`; CIs: match-cluster sandwich 95% for parameters and curves, BCa match bootstrap for the OOF fit)

| param | estimate | se_cluster | lo | hi | se_model_hessian | note |
|---|---|---|---|---|---|---|
| a | -3.959 | 0.1216 | -4.197 | -3.721 | 0.103 |  |
| b_v_along | 1.289 | 0.03422 | 1.221 | 1.356 | 0.02285 |  |
| b_cos_in_x_one_touch | -0.09134 | 0.01815 | -0.1269 | -0.05576 | 0.01351 |  |
| b_Kp | 1.012 | 0.08764 | 0.84 | 1.184 | 0.06453 |  |
| b_lofted | -0.855 | 0.04864 | -0.9503 | -0.7597 | 0.04493 |  |
| b_ground_x_Kl | -1.11 | 0.03263 | -1.174 | -1.046 | 0.02278 |  |
| b_lofted_x_Kl | -0.65 | 0.03767 | -0.7238 | -0.5762 | 0.04015 |  |
| b_lofted_x_Kp | -0.1712 | 0.02856 | -0.2272 | -0.1153 | 0.03955 |  |
| beta (per EPV unit) | 55.8 | 1.202 | 53.45 | 58.16 | 1.094 |  |
| h_p (m) LEARNED | 8 |  |  |  |  |  |
| h_l (m) LEARNED | 8 |  |  |  |  |  |
| full fit converged / at bound | 1 |  |  |  |  | none |
| standardisation mean/sd of g (full) |  |  |  |  |  | v_along: -0.257/2.116; cos_in_x_one_touch: -0.055/0.356; Kp: 2.060/1.154; lofted: 0.378/0.485; ground_x_Kl: 1.173/1.301; lofted_x_Kl: 1.412/2.031; lofted_x_Kp: 0.757/1.189 |

Per-fold fits (in-fold h, OOF use):

| fold | h_p | h_l | converged | at_bound | a | b_v_along | b_cos_in_x_one_touch | b_Kp | b_lofted | b_ground_x_Kl | b_lofted_x_Kl | b_lofted_x_Kp | beta_per_EPV | train_ll_per_pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 8 | 8 | True |  | -3.91 | 1.27 | -0.09637 | 0.977 | -0.8194 | -1.09 | -0.6518 | -0.1876 | 54.73 | -1.512 |
| 1 | 8 | 8 | True |  | -3.983 | 1.275 | -0.09969 | 1.057 | -0.8312 | -1.117 | -0.6523 | -0.2006 | 55.19 | -1.504 |
| 2 | 6 | 8 | True |  | -3.961 | 1.305 | -0.08075 | 1.027 | -0.8773 | -1.112 | -0.6508 | -0.1832 | 55.58 | -1.5 |
| 3 | 6 | 8 | True |  | -3.985 | 1.306 | -0.08291 | 0.8664 | -0.8843 | -1.108 | -0.6363 | -0.173 | 56.04 | -1.495 |
| 4 | 8 | 8 | True |  | -3.923 | 1.301 | -0.09617 | 1.069 | -0.8639 | -1.123 | -0.6487 | -0.1525 | 57.57 | -1.506 |

Identification (correlations from the sandwich covariance; Hessian of the full-data NLL):

| param | a | b_v_along | b_cos_in_x_one_touch | b_Kp | b_lofted | b_ground_x_Kl | b_lofted_x_Kl | b_lofted_x_Kp | beta_s | corr_with_beta |
|---|---|---|---|---|---|---|---|---|---|---|
| a | 1 | -0.0684 | -0.233 | 0.0243 | -0.0685 | -0.117 | 0.18 | -0.19 | -0.0436 | -0.0436 |
| b_v_along | -0.0684 | 1 | 0.11 | 0.316 | -0.67 | -0.646 | 0.146 | -0.0382 | 0.44 | 0.44 |
| b_cos_in_x_one_touch | -0.233 | 0.11 | 1 | -0.0273 | -0.277 | -0.00458 | -0.119 | 0.387 | 0.167 | 0.167 |
| b_Kp | 0.0243 | 0.316 | -0.0273 | 1 | -0.168 | -0.384 | 0.196 | -0.414 | 0.128 | 0.128 |
| b_lofted | -0.0685 | -0.67 | -0.277 | -0.168 | 1 | 0.616 | -0.57 | -0.23 | -0.433 | -0.433 |
| b_ground_x_Kl | -0.117 | -0.646 | -0.00458 | -0.384 | 0.616 | 1 | -0.168 | 0.233 | -0.469 | -0.469 |
| b_lofted_x_Kl | 0.18 | 0.146 | -0.119 | 0.196 | -0.57 | -0.168 | 1 | -0.158 | 0.206 | 0.206 |
| b_lofted_x_Kp | -0.19 | -0.0382 | 0.387 | -0.414 | -0.23 | 0.233 | -0.158 | 1 | 0.0541 | 0.0541 |
| beta_s | -0.0436 | 0.44 | 0.167 | 0.128 | -0.433 | -0.469 | 0.206 | 0.0541 | 1 | 1 |
| Hessian condition number | 144 |  |  |  |  |  |  |  |  |  |
| Hessian min eigenvalue | 88.1 |  |  |  |  |  |  |  |  |  |
| max |corr(f-param, beta)| | 0.469 |  |  |  |  |  |  |  |  |  |

OOF fit per pass (5 match folds):

| stat | value | lo | hi | n_passes |
|---|---|---|---|---|
| OOF mean loglik / pass: feasibility model | -1.505 | -1.535 | -1.483 | 15401 |
| OOF mean loglik / pass: EV-only logit (f = 1) | -2.166 | -2.181 | -2.154 | 15401 |
| OOF mean loglik / pass: f = normalised p_exec_oof | -1.734 | -1.748 | -1.717 | 15401 |
| difference feasibility - EV-only | 0.6605 | 0.6247 | 0.6885 | 15401 |
| difference feasibility - p_exec | 0.2282 | 0.2113 | 0.2437 | 15401 |

f curves (raw sigmoid level; the other g at their median among non-offside options):

| curve | x | f | lo | hi |
|---|---|---|---|---|
| ground: lane kernel K_l | 0 | 0.1417 | 0.1091 | 0.1742 |
| ground: lane kernel K_l | 0.2443 | 0.1182 | 0.09084 | 0.1455 |
| ground: lane kernel K_l | 1 | 0.0657 | 0.05044 | 0.08095 |
| ground: lane kernel K_l | 1.374 | 0.0486 | 0.03734 | 0.05987 |
| ground: lane kernel K_l | 2 | 0.02908 | 0.02235 | 0.03581 |
| ground: lane kernel K_l | 2.403 | 0.0208 | 0.01597 | 0.02562 |
| ground: lane kernel K_l | 3.63 | 0.007397 | 0.005612 | 0.009181 |
| ground: lane kernel K_l | 5.423 | 0.001611 | 0.001167 | 0.002056 |
| ground: lane kernel K_l | 6.872 | 0.0004684 | 0.0003191 | 0.0006177 |
| ground: passer pressure kernel K_p | 0 | 0.01458 | 0.009217 | 0.01993 |
| ground: passer pressure kernel K_p | 0.1396 | 0.01644 | 0.01065 | 0.02223 |
| ground: passer pressure kernel K_p | 0.4723 | 0.02189 | 0.01494 | 0.02883 |
| ground: passer pressure kernel K_p | 1 | 0.03432 | 0.025 | 0.04363 |
| ground: passer pressure kernel K_p | 1.168 | 0.03954 | 0.02926 | 0.04982 |
| ground: passer pressure kernel K_p | 1.888 | 0.07184 | 0.05515 | 0.08854 |
| ground: passer pressure kernel K_p | 2 | 0.07867 | 0.06046 | 0.09687 |
| ground: passer pressure kernel K_p | 2.823 | 0.1494 | 0.1127 | 0.1861 |
| ground: passer pressure kernel K_p | 4.165 | 0.3628 | 0.2646 | 0.4609 |
| ground: passer pressure kernel K_p | 5.136 | 0.5716 | 0.4374 | 0.7058 |
| ground: passer v along pass (m/s) | -5.697 | 0.002557 | 0.001826 | 0.003289 |
| ground: passer v along pass (m/s) | -4.053 | 0.006929 | 0.00511 | 0.008748 |
| ground: passer v along pass (m/s) | -1.469 | 0.03258 | 0.02476 | 0.0404 |
| ground: passer v along pass (m/s) | -0.1023 | 0.07184 | 0.05515 | 0.08854 |
| ground: passer v along pass (m/s) | 1.011 | 0.1323 | 0.1027 | 0.1619 |
| ground: passer v along pass (m/s) | 3.184 | 0.3642 | 0.2984 | 0.4299 |
| ground: passer v along pass (m/s) | 4.644 | 0.5822 | 0.5071 | 0.6574 |
| ground: cos(in) x one_touch | -1 | 0.09096 | 0.0676 | 0.1143 |
| ground: cos(in) x one_touch | -0.5 | 0.08089 | 0.0614 | 0.1004 |
| ground: cos(in) x one_touch | 0 | 0.07184 | 0.05515 | 0.08854 |
| ground: cos(in) x one_touch | 0.5 | 0.06374 | 0.04893 | 0.07855 |
| ground: cos(in) x one_touch | 1 | 0.05649 | 0.04285 | 0.07014 |
| lofted: lane kernel K_l | 0 | 0.0211 | 0.01584 | 0.02637 |
| lofted: lane kernel K_l | 0.2443 | 0.01955 | 0.01471 | 0.02438 |
| lofted: lane kernel K_l | 1 | 0.01541 | 0.01168 | 0.01914 |
| lofted: lane kernel K_l | 1.374 | 0.0137 | 0.01041 | 0.01699 |
| lofted: lane kernel K_l | 2 | 0.01124 | 0.008553 | 0.01392 |
| lofted: lane kernel K_l | 2.403 | 0.009893 | 0.007527 | 0.01226 |
| lofted: lane kernel K_l | 3.63 | 0.006701 | 0.005059 | 0.008342 |
| lofted: lane kernel K_l | 5.423 | 0.003786 | 0.002777 | 0.004796 |
| lofted: lane kernel K_l | 6.872 | 0.002385 | 0.001685 | 0.003085 |
| lofted: passer pressure kernel K_p | 0 | 0.004054 | 0.002469 | 0.005639 |
| lofted: passer pressure kernel K_p | 0.1396 | 0.004488 | 0.002801 | 0.006176 |
| lofted: passer pressure kernel K_p | 0.4723 | 0.00572 | 0.003764 | 0.007676 |
| lofted: passer pressure kernel K_p | 1 | 0.008396 | 0.005924 | 0.01087 |
| lofted: passer pressure kernel K_p | 1.168 | 0.009484 | 0.006815 | 0.01215 |
| lofted: passer pressure kernel K_p | 1.888 | 0.01597 | 0.01209 | 0.01984 |
| lofted: passer pressure kernel K_p | 2 | 0.01731 | 0.01316 | 0.02146 |
| lofted: passer pressure kernel K_p | 2.823 | 0.03118 | 0.02356 | 0.0388 |
| lofted: passer pressure kernel K_p | 4.165 | 0.07918 | 0.05348 | 0.1049 |
| lofted: passer pressure kernel K_p | 5.136 | 0.1491 | 0.09096 | 0.2072 |
| lofted: passer v along pass (m/s) | -5.697 | 0.0005373 | 0.000354 | 0.0007206 |
| lofted: passer v along pass (m/s) | -4.053 | 0.001461 | 0.001014 | 0.001907 |
| lofted: passer v along pass (m/s) | -1.469 | 0.007011 | 0.005188 | 0.008834 |
| lofted: passer v along pass (m/s) | -0.1023 | 0.01597 | 0.01209 | 0.01984 |
| lofted: passer v along pass (m/s) | 1.011 | 0.03098 | 0.0238 | 0.03815 |
| lofted: passer v along pass (m/s) | 3.184 | 0.1072 | 0.08427 | 0.1301 |
| lofted: passer v along pass (m/s) | 4.644 | 0.2261 | 0.1823 | 0.27 |
| lofted: cos(in) x one_touch | -1 | 0.02055 | 0.01476 | 0.02633 |
| lofted: cos(in) x one_touch | -0.5 | 0.01812 | 0.01344 | 0.0228 |
| lofted: cos(in) x one_touch | 0 | 0.01597 | 0.01209 | 0.01984 |
| lofted: cos(in) x one_touch | 0.5 | 0.01407 | 0.01075 | 0.01739 |
| lofted: cos(in) x one_touch | 1 | 0.0124 | 0.009426 | 0.01537 |

### v3.V Validation (pre-registered v3.0 section 3; [MEASURED] from `outputs/step5_v3_*.csv`)

**Offside removal** (`step5_v3_offside.csv`):

| stat | value |
|---|---|
| offside options (all) | 5263 |
| offside options removed (offside and not chosen) | 5092 |
| passes with >= 1 removed option | 4128 |
| passes whose chosen receiver is offside (kept) | 171 |
| passes whose v2 best-EV option (ii2) was offside | 1845 |
| share of passes whose v2 best-EV option was offside | 0.1185 |

**(v1)/(v2) user-reviewed v2 cases** (`step5_v3_case_check.csv`; a small expert check, not a statistical test):

| case | user | v2_best | v2_best_offside | v2_best_p_raw | v2_best_f | v3_best | v3_best_p_raw | v3_best_f | best_changed | chosen | chosen_f | D_v2 | D_v3 | D_sign_same | verdict_v2 | verdict_v3 | verdict_same |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | user OK | 771855 | False | 0.971 | 1 | 771855 | 0.971 | 1 | False | 771855 | 1 | 0.0335 | 0.0392 | True | 0 | 0 | True |
| 2 | user OK | 966111 | False | 0.249 | 0.0132 | 966111 | 0.249 | 0.0132 | False | 26920 | 0.016 | 0.0224 | 0.018 | True | 0 | 0 | True |
| 3 | user OK | 560916 | False | 0.692 | 0.208 | 795520 | 0.861 | 0.418 | True | 795520 | 0.418 | 0.0196 | 0.0189 | True | 0 | 1 | False |
| 4 | user OK | 19052 | False | 0.682 | 0.261 | 51036 | 0.949 | 1 | True | 19052 | 0.261 | 0.04 | -0.00942 | False | 0 | 0 | True |
| 5 | user OK | 159945 | False | 0.741 | 1 | 159945 | 0.741 | 1 | False | 11891 | 0.659 | -0.0112 | -0.0133 | True | 0 | 0 | True |
| 6 | other | 624628 | False | 0.383 | 0.0515 | 133501 | 0.963 | 1 | True | 31147 | 0.224 | -0.00858 | -0.0195 | True | 0 | 0 | True |
| 7 | user OK | 51017 | False | 0.303 | 0.136 | 51046 | 0.837 | 1 | True | 23909 | 0.0732 | -0.00767 | -0.0246 | True | 0 | 0 | True |
| 8 | flagged infeasible | 797298 | False | 0.506 | 0.0351 | 560983 | 0.986 | 1 | True | 560983 | 1 | -0.00498 | 0.00476 | False | 0 | 0 | True |
| 9 | user OK | 50955 | False | 0.71 | 0.311 | 218 | 0.909 | 1 | True | 218 | 1 | 0.0012 | 0.00758 | True | 1 | 0 | False |
| 10 | flagged infeasible | 17231 | True | 0.267 | 0 | 51644 | 0.988 | 0.943 | True | 795547 | 0.242 | 0.00415 | 0.00157 | True | 1 | 0 | False |
| 11 | other | 795529 | True | 0.369 | 0 | 23922 | 0.988 | 1 | True | 23922 | 1 | 0.00414 | 0.0146 | True | 1 | 0 | False |
| 12 | flagged infeasible | 51028 | False | 0.665 | 0.0244 | 51015 | 0.741 | 1 | True | 51015 | 1 | -0.000568 | 0.00662 | False | 1 | 0 | False |
| 13 | flagged infeasible | 735573 | False | 0.788 | 0.00147 | 795507 | 0.268 | 0.00199 | True | 176224 | 0.699 | -0.000638 | -0.025 | True | 0 | 1 | False |
| 14 | flagged infeasible | 133501 | False | 0.441 | 0.0757 | 31147 | 0.987 | 1 | True | 43829 | 0.737 | 0.00136 | 0.0039 | True | 0 | 0 | True |
| 15 | user OK | 50959 | False | 0.905 | 1 | 50959 | 0.905 | 1 | False | 50959 | 1 | 0.00436 | 0.0154 | True | 0 | 0 | True |

- (v1) flagged infeasible best options replaced: **5/5**.

- (v2) user-OK cases: sign of D unchanged **7/8**; support verdict unchanged **6/8**.


**(v3) population** (BCa match bootstrap; `step5_v3_population.csv`):

| stat | value | lo | hi |
|---|---|---|---|
| mean f, chosen options | 0.6791 | 0.6695 | 0.6919 |
| mean f, all non-offside options (pass mean) | 0.2856 | 0.2823 | 0.2901 |
| mean f chosen - mean f options | 0.3935 | 0.384 | 0.4039 |
| share chosen with f = 1 (most feasible of its pass) | 0.4242 | 0.4133 | 0.4339 |
| share best-EV with f < q0.05(chosen f): v3 | 0.128 | 0.1108 | 0.142 |
| share best-EV with f < q0.05(chosen f): v2 best | 0.4738 | 0.4515 | 0.4964 |
| difference v3 - v2 | -0.3458 | -0.3577 | -0.3316 |
| difference v3 - v2, passes whose v2 best was not offside | -0.2746 | -0.286 | -0.263 |
| mean f of best-EV option: v3 | 0.7756 | 0.7589 | 0.798 |
| mean f of best-EV option: v2 best | 0.2023 | 0.1895 | 0.2132 |
| share best-EV option changed v2 -> v3 | 0.7401 | 0.7238 | 0.7559 |
| LEARNED low-f threshold (quantile of chosen f) | 0.05523 |  |  |

- Pre-registered rule (BCa upper bound of v3 - v2 < 0): **PASS**.


**(v5) decision score vs xPass / ball x / role, v2 vs v3** (main variant):

| output | stat | v2 | v3 |
|---|---|---|---|
| D | spearman vs player mean xpass | -0.602 [-0.725; -0.557] | -0.257 [-0.408; -0.161] |
| D | spearman vs player mean ball_x_ctx | 0.302 [0.276; 0.444] | 0.110 [0.057; 0.245] |
| D | spearman vs player mean possession_epv_for_start | 0.301 [0.254; 0.460] | 0.160 [0.110; 0.292] |
| D | adjusted R2 on position group (role) | 0.176 [0.094; 0.398] | 0.062 [0.021; 0.161] |
| D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.408 [0.147; 0.677] | 0.535 [0.487; 0.654] |
| Dpct | spearman vs player mean xpass | -0.335 [-0.411; -0.208] | -0.238 [-0.392; -0.159] |
| Dpct | spearman vs player mean ball_x_ctx | 0.081 [0.005; 0.263] | 0.175 [0.077; 0.333] |
| Dpct | spearman vs player mean possession_epv_for_start | 0.061 [-0.037; 0.247] | 0.192 [0.092; 0.339] |
| Dpct | adjusted R2 on position group (role) | -0.014 [-0.046; 0.069] | 0.112 [0.053; 0.237] |
| Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.553 [0.460; 0.707] | 0.416 [0.266; 0.623] |

**(v4) Gate per version, main variant** (P = pass, F = fail):

| version | G1a rel(D) - R2_oof | G1b rel(D residualised on SC) | G2 rel D | G2 rel support v2 q=0.1 | G3 d [pass_epv_total] | G3 d [succ_minus_xpass] | G3 d [xpass] | verdict |
|---|---|---|---|---|---|---|---|---|
| v2 (offside kept, no f) | 0.222 [0.001; 0.490] P | 0.348 [0.086; 0.674] P | 0.588 [0.522; 0.736] P | 0.765 [0.708; 0.849] P | 0.048 [-0.194; 0.246] F | 0.394 [0.365; 0.504] P | 0.885 [0.839; 0.976] P | REORIENT |
| v3 main (offside removed, f / max f) | 0.507 [0.314; 0.906] P | 0.524 [0.480; 0.698] P | 0.542 [0.485; 0.696] P | 0.834 [0.819; 0.871] P | 0.080 [-0.100; 0.294] F | 0.464 [0.469; 0.470] P | 0.636 [0.606; 0.752] P | REORIENT |
| S1 offside kept | 0.506 [0.308; 0.915] P | 0.517 [0.472; 0.692] P | 0.534 [0.473; 0.689] P | 0.856 [0.842; 0.896] P | 0.081 [-0.099; 0.291] F | 0.469 [0.463; 0.463] P | 0.617 [0.579; 0.753] P | REORIENT |
| S2 f = p_exec / max p_exec | 0.481 [0.185; 0.728] P | 0.529 [0.358; 0.701] P | 0.517 [0.323; 0.703] P | 0.789 [0.773; 0.829] P | 0.075 [-0.155; 0.275] F | 0.377 [0.366; 0.502] P | 0.487 [0.386; 0.656] P | REORIENT |
| S3 raw sigmoid f (pre-registered level) | 0.428 [0.196; 0.727] P | 0.471 [0.328; 0.691] P | 0.518 [0.307; 0.747] P | 0.862 [0.802; 0.918] P | 0.089 [-0.089; 0.312] F | 0.329 [0.253; 0.507] P | 0.520 [0.424; 0.715] P | REORIENT |
| S4 failure-to-execute loss at the destination nearest the ball | 0.343 [0.009; 0.757] P | 0.354 [0.072; 0.621] P | 0.424 [0.025; 0.704] P | 0.804 [0.760; 0.866] P | 0.153 [-0.035; 0.369] F | 0.277 [0.240; 0.364] P | 0.394 [0.299; 0.685] P | REORIENT |

Verdict per variant, v3 vs v2:

| variant | verdict v2 | verdict v3 |
|---|---|---|
| ii2 | REORIENT | REORIENT |
| iii | REORIENT | REORIENT |
| i2 | REORIENT | REORIENT |
| zone | REORIENT | REORIENT |

Sensitivity validation (low-f share among best-EV options and the flagged cases, main variant; f and threshold of the main version):

| version | share best-EV with low f (main f, main threshold) | mean f of best-EV option | case 8: best (f) | case 10: best (f) | case 12: best (f) | case 13: best (f) | case 14: best (f) |
|---|---|---|---|---|---|---|---|
| v3 | 0.128 | 0.7756 | 560983 (1.000) | 51644 (0.943) | 51015 (1.000) | 795507 (0.002) | 31147 (1.000) |
| v3s1 | 0.1846 | 0.7281 | 560983 (1.000) | 51644 (0.943) | 51015 (1.000) | 966120 (0.000) | 31147 (1.000) |
| v3s2 | 0.1973 | 0.5016 | 560983 (1.000) | 795547 (0.242) | 957734 (0.071) | 795507 (0.002) | 133501 (0.076) |
| v3s3 | 0.4427 | 0.2671 | 795537 (0.026) | 18573 (0.019) | 957734 (0.071) | 795507 (0.002) | 133501 (0.076) |
| v3s4 | 0.0007064 | 0.9496 | 560983 (1.000) | 51644 (0.943) | 51015 (1.000) | 51009 (1.000) | 31147 (1.000) |


_v3report runtime 270 s._
<!-- V3 HAND-WRITTEN NOTES BELOW (kept by --stage v3report) -->
### v3.7 Interpretation (written by hand after the run; every number is from `outputs/step5_v3_*.csv`)

**Verdict under the pre-registered rule: REORIENT** for every variant (unchanged from v2). For (ii2): G1 and G2 pass,
and G3 against EPV-added fails (d = 0.08 [-0.10; 0.29]). The same holds in every sensitivity (S1-S4).

**Offside.** 5263 offside options; 5092 removed (171 were the actual receiver and are kept). 4128 passes lose at least
one option. In v2 the best-EV option was offside in 1845 passes (11.8%).

**Feasibility model.**
- beta = 55.8 [53.4; 58.2] per EPV unit.
- f rises with passer velocity along the pass: b = 1.29 per sd.
- f falls with defenders in the lane: ground -1.11, lofted -0.65 per sd. It falls for lofted passes (-0.86) and for
  lofted passes under pressure (-0.17).
- cos(incoming) x one-touch: -0.09.
- Learned bandwidths: h_p = 8 m (6-8 by fold), h_l = 8 m (not at the grid edge).
- Identification:
  - Hessian condition number 144.
  - Max |corr(f-param, beta)| = 0.47 (lane-ground and lofted with beta).
  - Fold estimates are stable.
  - The level a is identified only through the sigmoid shape; see amendment v3.0b.
- OOF fit per pass:
  - +0.66 [0.62; 0.69] log-lik vs EV-only.
  - +0.23 [0.21; 0.24] vs the normalised p_exec alternative.
- Caveat: with h_l = 8 m the lane kernel is close to a count of opponents inside the lane projection. That count grows
  with pass length, so part of the pass-distance effect can enter f through it.

**Validation** (v1 and v2 are a small expert check, not a statistical test).
- **(v1)** The best option changed in 5/5 flagged cases; in 4/5 (8, 10, 12, 14) the new best has f >= 0.94.
  - In case 13 the new best (#37) still has f = 0.002.
  - Cause: a pass that fails to execute is valued at the loss at its far destination. Deep in the passer's own half,
    that loss costs less than keeping the ball, so the infeasible far pass wins.
  - Sensitivity S4 values the loss at the destination nearest the ball (median 8.3 m, q90 13.2 m from the ball). Under
    S4 all 5 flagged cases go to options with f >= 0.94.
  - S3 (the pre-registered raw sigmoid level) and S2 (p_exec) keep the flagged option in case 14.
- **(v2)** User-OK cases:
  - The sign of D is unchanged in 7/8. Case 4 flips, because the chosen option has f 0.26 and a feasible option with
    higher EV appears.
  - The support verdict is unchanged in 6/8 (cases 3 and 9 flip).
- **(v3)** Population:
  - Mean f: chosen 0.68, all options 0.29 (difference 0.39 [0.38; 0.40]).
  - Best-EV options with f below the learned threshold (0.055): 12.8% in v3 vs 47.4% for the v2 best. The difference
    is -0.35 [-0.36; -0.33], so the rule **PASSES**.
  - Under S4 the share is 0.07%.
- **(v5)** D vs mean xPass: -0.60 -> -0.26. Vs ball x: 0.30 -> 0.11. R² on role: 0.18 -> 0.06. Residual reliability
  (ball x + distance + xPass): 0.41 -> 0.54 [0.49; 0.65]. The risk and role confound is much smaller. Dpct moved the
  other way on ball x and role (0.08 -> 0.18; -0.01 -> 0.11).

**Remaining flaw and fix.** The failure-to-execute loss belongs at the passer's location. Step 4 has no hypothetical
loss state there, so the pre-registered main uses the destination, and case 13 shows the artefact. S4 is a post-hoc
proxy (nearest-destination step 4 loss state). It fixes the review cases and keeps G1/G2 (G2 D 0.42 [0.03; 0.70],
wider). The proper fix is to have step 4 evaluate V_loss at the passer's position and re-run v3 with that as a
pre-registered main.

**CI caveat** as in v2: G3 succ_minus_xpass 0.464 [0.469; 0.470] is a BCa clip artefact.

**Rerun:**
1. `python scripts/step5_feasibility.py` (about 2 min).
2. `python scripts/step5_gate.py --stage v3all` (builds about 6 min, report about 4.5 min, cases about 30 s).

# v4: final step 4 EV (V_success = v3 validated, failure to execute valued at the passer)

## v4.0 Pre-registered criteria (written 20-10-2026, BEFORE any v4 number was computed)

Why v4: step 4 delivered its final per-option file (`outputs/cache/step4_final_option_values.parquet`, reading in
`outputs/step4_value.md`, section BA and "BA reading"). Its `EV` = f·p·V_s + f·(1−p)·V_loss_dest + (1−f)·V_feas, with
V_success = v3 (the only variant validated by the amended BA rule), and the failure-to-execute loss V_feas valued **at
the passer's location**. This is the proper fix of the v3 flaw (case 13: an infeasible far pass winning on a cheap
destination loss), which v3 only approximated with the post-hoc S4. All constants are in the `STEP5_V4_` block of
`params.py` (exported to `outputs/step5_v4_constants.csv`).

**Definitions (unchanged from v3 unless stated).**
- Option set: `is_option` of the final file (offside non-chosen options removed; the chosen option is always kept).
- f = the final file's `f` (relative feasibility, as v3.0b); p = `p_step3` (step 3 C7 P(success given attempt)).
- EV_j = the final file's `EV` (main). No other change to EV.
- π_j = `p_avail_oof` renormalised over the options (as v2/v3).
- **Decision D** = EV_chosen − Σ_j π_j EV_j (vs the typical choice); **Dpct** = π-weighted percentile of the chosen EV.
- **Support** with the situation reference: verdict = max_j EV_j < OOF conditional q-quantile (q = 0.10) of max EV given
  the situation S; player support score = share of his off-ball options with EV ≥ OOF conditional (1 − q)-quantile given
  S plus his slot; viable / ahogado / yermo as v2.
- **Execution**: per pass only (descriptive; real − EV_chosen). Not in the gate.
- CIs: BCa match bootstrap, 95% (B = 1000 + 20 leave-one-match-out jackknife), as v2/v3. Split, n_min and the SC
  aggregates as v2/v3.

**Gate (main = `EV`).**
- **G1**: G1a rel(D) − R²_oof(D ~ SC aggregates) > 0 and G1b rel(D residualised on SC) > 0, each BCa lower > 0.
- **G2**: split-half reliability (BCa lower > 0) of the player decision score D and the player support score (q = 0.10).
  Dpct reported alongside D.
- **G3 — documented amendment approved by the user (20-10-2026).** d = sqrt(ρ_ours·ρ_SC) − ρ_cross, as v2. The
  comparison against SkillCorner **EPV-added** (`pass_epv_total`) has no power: its split-half ρ_SC is 0.18 [0.06; 0.38]
  in v2/v3, so the attainable ceiling of d is small and the test cannot separate a real difference from noise. It is
  reported as **"not evaluable (no power)"**, with its numbers, and **not as a fail**. G3 is judged against the
  SkillCorner xPass-based references (`succ_minus_xpass`, `xpass`), which have power: G3 passes if at least one of them
  is testable (split-half BCa lower > 0) and d has BCa lower > 0 for every testable one. A bootstrap percentile CI of d
  is added as a diagnostic (not a criterion), because v2/v3 showed a BCa clip artefact on `succ_minus_xpass`.
- **Verdict rule** as v2.0 (CONTINUE / REORIENT / STOP), with G3 as amended. The v2-rule verdict (G3 including EPV-added)
  is also reported, for information.

**Sensitivities (each reported with every gate verdict).**
- **(a) Supported options only** (`b4b_supported`): decision and support recomputed with the option set restricted to
  supported options (chosen always kept). Reported: every gate verdict, and player rankings vs main (Spearman of the
  player D, Dpct and support scores, BCa); pass-level shares (best-EV option unsupported, best option changed).
- **(b)** EV with the v2 / v4 / v4j V (`EV_v2`, `EV_v4`, `EV_v4j` of the final file).
- **(c)** Zone V: f·(p·Zs_succ − (1−p)·Zs_loss) + (1−f)·(−Zs_loss at the non-offside destination nearest the ball) (the
  zone baseline has no value at the passer's location; the v3 S4 proxy is used, declared here).

**Diagnostics.** Player-level Spearman of D / Dpct with mean xPass, mean ball x, mean `possession_epv_for_start`,
adjusted R² on role, residual reliability, v4 vs v3. Share of best-EV options with f below the v3 learned low-f
threshold, v4 vs v3 (BCa difference).

**Re-check of the user-reviewed cases** (expert check, not a test): v2 cases 8, 10, 12, 13, 14 and v3 cases 3, 5, 8, 9,
13, 15, 10. Case by case: best option, f, p, EV, and whether it changed vs step 5 v3.

**Review set v4:** 15 new cases (seed `STEP5_V4_CASE_SEED` = 20261021), strata as v2/v3 (4 decision high, 4 decision
low, 2 ahogado, 2 yermo, 3 random), drawn from passes not in the v2 or v3 sets; static image + tracking animation (real
speed and half speed) per case, `outputs/step5_review_v4/review_page.md`.

<!-- V4 RESULTS BELOW ARE WRITTEN BY scripts/step5_gate.py --stage v4report -->

_Results generated 2026-10-19 21:47 by `scripts/step5_gate.py --stage v4report`. Every number below is [MEASURED] from `outputs/step5_v4_*.csv`. CIs: BCa (95%, B = 1000 match resamples + 20 jackknife)._

### v4.1 Descriptives

| variant | n passes with D | mean D | sd D | share D > 0 | mean Dpct | mean EV chosen | mean EV typical | mean max EV | share chosen = max EV | share chosen = typical (argmax pi) | verdict rate q0.05 | verdict rate q0.1 | verdict rate q0.2 | support v2 good share q0.05 | support v2 good share q0.1 | support v2 good share q0.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ev | 15572 | 0.001364 | 0.01689 | 0.6454 | 0.5476 | 0.0001068 | -0.001257 | 0.01014 | 0.4823 | 0.4741 | 0.06332 | 0.1151 | 0.2134 | 0.05735 | 0.1077 | 0.2085 |
| ev_v2 | 15572 | 0.001415 | 0.01685 | 0.648 | 0.5492 | 0.0001761 | -0.001238 | 0.01013 | 0.4873 | 0.4741 | 0.06351 | 0.1143 | 0.2167 | 0.05796 | 0.1088 | 0.2073 |
| ev_v4 | 15572 | 0.001358 | 0.01689 | 0.6457 | 0.5478 | 0.0001553 | -0.001203 | 0.0102 | 0.4829 | 0.4741 | 0.06287 | 0.115 | 0.2147 | 0.05776 | 0.1082 | 0.2081 |
| ev_v4j | 15572 | 0.00136 | 0.01689 | 0.6456 | 0.5479 | 0.0001392 | -0.00122 | 0.01018 | 0.4823 | 0.4741 | 0.06364 | 0.1144 | 0.2153 | 0.05749 | 0.1079 | 0.2081 |
| zone | 15572 | 0.001471 | 0.01318 | 0.6431 | 0.5459 | 0.0002823 | -0.001189 | 0.009213 | 0.4926 | 0.4741 | 0.06261 | 0.1114 | 0.2123 | 0.05767 | 0.1089 | 0.2084 |

Support split shares (ahogado / yermo among verdicts) for every q × q_v:

| variant | q | q_v | verdicts | ahogado share | yermo share | mean tau | mean n_viable |
|---|---|---|---|---|---|---|---|
| ev | 0.05 | 0.05 | 986 | 0.5517 | 0.4483 | 0.04102 | 6.191 |
| ev | 0.05 | 0.1 | 986 | 0.5406 | 0.4594 | 0.09765 | 4.832 |
| ev | 0.05 | 0.2 | 986 | 0.5456 | 0.4544 | 0.2454 | 3.338 |
| ev | 0.1 | 0.05 | 1793 | 0.5549 | 0.4451 | 0.04102 | 6.191 |
| ev | 0.1 | 0.1 | 1793 | 0.5365 | 0.4635 | 0.09765 | 4.832 |
| ev | 0.1 | 0.2 | 1793 | 0.5337 | 0.4663 | 0.2454 | 3.338 |
| ev | 0.2 | 0.05 | 3323 | 0.5393 | 0.4607 | 0.04102 | 6.191 |
| ev | 0.2 | 0.1 | 3323 | 0.5221 | 0.4779 | 0.09765 | 4.832 |
| ev | 0.2 | 0.2 | 3323 | 0.5134 | 0.4866 | 0.2454 | 3.338 |
| ev_v2 | 0.05 | 0.05 | 989 | 0.5319 | 0.4681 | 0.04102 | 6.191 |
| ev_v2 | 0.05 | 0.1 | 989 | 0.5359 | 0.4641 | 0.09765 | 4.832 |
| ev_v2 | 0.05 | 0.2 | 989 | 0.5561 | 0.4439 | 0.2454 | 3.338 |
| ev_v2 | 0.1 | 0.05 | 1780 | 0.5309 | 0.4691 | 0.04102 | 6.191 |
| ev_v2 | 0.1 | 0.1 | 1780 | 0.5197 | 0.4803 | 0.09765 | 4.832 |
| ev_v2 | 0.1 | 0.2 | 1780 | 0.5315 | 0.4685 | 0.2454 | 3.338 |
| ev_v2 | 0.2 | 0.05 | 3375 | 0.5289 | 0.4711 | 0.04102 | 6.191 |
| ev_v2 | 0.2 | 0.1 | 3375 | 0.5129 | 0.4871 | 0.09765 | 4.832 |
| ev_v2 | 0.2 | 0.2 | 3375 | 0.512 | 0.488 | 0.2454 | 3.338 |
| ev_v4 | 0.05 | 0.05 | 979 | 0.5659 | 0.4341 | 0.04102 | 6.191 |
| ev_v4 | 0.05 | 0.1 | 979 | 0.5659 | 0.4341 | 0.09765 | 4.832 |
| ev_v4 | 0.05 | 0.2 | 979 | 0.571 | 0.429 | 0.2454 | 3.338 |
| ev_v4 | 0.1 | 0.05 | 1791 | 0.5544 | 0.4456 | 0.04102 | 6.191 |
| ev_v4 | 0.1 | 0.1 | 1791 | 0.5483 | 0.4517 | 0.09765 | 4.832 |
| ev_v4 | 0.1 | 0.2 | 1791 | 0.5405 | 0.4595 | 0.2454 | 3.338 |
| ev_v4 | 0.2 | 0.05 | 3344 | 0.5371 | 0.4629 | 0.04102 | 6.191 |
| ev_v4 | 0.2 | 0.1 | 3344 | 0.523 | 0.477 | 0.09765 | 4.832 |
| ev_v4 | 0.2 | 0.2 | 3344 | 0.5126 | 0.4874 | 0.2454 | 3.338 |
| ev_v4j | 0.05 | 0.05 | 991 | 0.5701 | 0.4299 | 0.04102 | 6.191 |
| ev_v4j | 0.05 | 0.1 | 991 | 0.56 | 0.44 | 0.09765 | 4.832 |
| ev_v4j | 0.05 | 0.2 | 991 | 0.5631 | 0.4369 | 0.2454 | 3.338 |
| ev_v4j | 0.1 | 0.05 | 1782 | 0.5539 | 0.4461 | 0.04102 | 6.191 |
| ev_v4j | 0.1 | 0.1 | 1782 | 0.5421 | 0.4579 | 0.09765 | 4.832 |
| ev_v4j | 0.1 | 0.2 | 1782 | 0.5365 | 0.4635 | 0.2454 | 3.338 |
| ev_v4j | 0.2 | 0.05 | 3353 | 0.5419 | 0.4581 | 0.04102 | 6.191 |
| ev_v4j | 0.2 | 0.1 | 3353 | 0.5204 | 0.4796 | 0.09765 | 4.832 |
| ev_v4j | 0.2 | 0.2 | 3353 | 0.5166 | 0.4834 | 0.2454 | 3.338 |
| zone | 0.05 | 0.05 | 975 | 0.56 | 0.44 | 0.04102 | 6.191 |
| zone | 0.05 | 0.1 | 975 | 0.5559 | 0.4441 | 0.09765 | 4.832 |
| zone | 0.05 | 0.2 | 975 | 0.5887 | 0.4113 | 0.2454 | 3.338 |
| zone | 0.1 | 0.05 | 1735 | 0.5378 | 0.4622 | 0.04102 | 6.191 |
| zone | 0.1 | 0.1 | 1735 | 0.5245 | 0.4755 | 0.09765 | 4.832 |
| zone | 0.1 | 0.2 | 1735 | 0.5326 | 0.4674 | 0.2454 | 3.338 |
| zone | 0.2 | 0.05 | 3306 | 0.5375 | 0.4625 | 0.04102 | 6.191 |
| zone | 0.2 | 0.1 | 3306 | 0.5163 | 0.4837 | 0.09765 | 4.832 |
| zone | 0.2 | 0.2 | 3306 | 0.5188 | 0.4812 | 0.2454 | 3.338 |

### v4.2 Gate results

| variant | criterion | value | lo | hi | pass |
|---|---|---|---|---|---|
| ev | G2 rel D | 0.7036 | 0.3368 | 0.9036 | True |
| ev | G2 rel support v2 q=0.1 | 0.7528 | 0.6807 | 0.8176 | True |
| ev | G1a rel(D) - R2_oof | 0.6782 | 0.3211 | 1.368 | True |
| ev | G1b rel(D residualised on SC) | 0.6951 | 0.5276 | 0.8403 | True |
| ev | G3 d [pass_epv_total] testable=True | 0.2037 | 0.0127 | 0.3996 | True |
| ev | G3 d [succ_minus_xpass] testable=True | 0.3507 | 0.3523 | 0.4453 | True |
| ev | G3 d [xpass] testable=True | 0.453 | 0.3882 | 0.7745 | True |
| ev_v2 | G2 rel D | 0.6978 | 0.3008 | 0.9002 | True |
| ev_v2 | G2 rel support v2 q=0.1 | 0.795 | 0.7364 | 0.8624 | True |
| ev_v2 | G1a rel(D) - R2_oof | 0.6668 | 0.2973 | 1.351 | True |
| ev_v2 | G1b rel(D residualised on SC) | 0.69 | 0.5029 | 0.8412 | True |
| ev_v2 | G3 d [pass_epv_total] testable=True | 0.1947 | 0.001815 | 0.4046 | True |
| ev_v2 | G3 d [succ_minus_xpass] testable=True | 0.3524 | 0.3617 | 0.4233 | True |
| ev_v2 | G3 d [xpass] testable=True | 0.4497 | 0.3822 | 0.7456 | True |
| ev_v4 | G2 rel D | 0.7024 | 0.3207 | 0.9023 | True |
| ev_v4 | G2 rel support v2 q=0.1 | 0.7772 | 0.72 | 0.8577 | True |
| ev_v4 | G1a rel(D) - R2_oof | 0.677 | 0.3157 | 1.36 | True |
| ev_v4 | G1b rel(D residualised on SC) | 0.6953 | 0.518 | 0.8415 | True |
| ev_v4 | G3 d [pass_epv_total] testable=True | 0.1985 | 0.00248 | 0.3996 | True |
| ev_v4 | G3 d [succ_minus_xpass] testable=True | 0.3533 | 0.3577 | 0.4357 | True |
| ev_v4 | G3 d [xpass] testable=True | 0.4456 | 0.3736 | 0.7737 | True |
| ev_v4j | G2 rel D | 0.7021 | 0.3191 | 0.9027 | True |
| ev_v4j | G2 rel support v2 q=0.1 | 0.7729 | 0.7024 | 0.8608 | True |
| ev_v4j | G1a rel(D) - R2_oof | 0.677 | 0.3157 | 1.364 | True |
| ev_v4j | G1b rel(D residualised on SC) | 0.6953 | 0.5148 | 0.8407 | True |
| ev_v4j | G3 d [pass_epv_total] testable=True | 0.1996 | 0.003955 | 0.3994 | True |
| ev_v4j | G3 d [succ_minus_xpass] testable=True | 0.3566 | 0.3601 | 0.4378 | True |
| ev_v4j | G3 d [xpass] testable=True | 0.4476 | 0.38 | 0.766 | True |
| zone | G2 rel D | 0.4702 | 0.17 | 0.6958 | True |
| zone | G2 rel support v2 q=0.1 | 0.7921 | 0.7423 | 0.8546 | True |
| zone | G1a rel(D) - R2_oof | 0.32 | 0.04147 | 0.6353 | True |
| zone | G1b rel(D residualised on SC) | 0.3905 | 0.2029 | 0.6558 | True |
| zone | G3 d [pass_epv_total] testable=True | 0.163 | -0.02998 | 0.3943 | False |
| zone | G3 d [succ_minus_xpass] testable=True | 0.3053 | 0.2832 | 0.4127 | True |
| zone | G3 d [xpass] testable=True | 0.4429 | 0.3624 | 0.7512 | True |

Informational rows (G1 R², G3 components and power, v1 scores):

| variant | criterion | value | lo | hi | pass |
|---|---|---|---|---|---|
| ev | G2 rel Dpct (info) | 0.61 | 0.5004 | 0.733 | True |
| ev | G1 R2_oof(D ~ SC aggregates) (info) | 0.02538 | -0.1803 | 0.3564 |  |
| ev | G3 info: rho_ours split-half | 0.3765 | 0.286 | 0.5605 |  |
| ev | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| ev | G3 info: rho_cross [pass_epv_total] | 0.05786 | -0.01389 | 0.2222 |  |
| ev | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2615 | 0.1744 | 0.3807 |  |
| ev | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.191 |  |  |  |
| ev | G3 info: d percentile CI (diagnostic) [pass_epv_total] | 0.2037 | -0.06031 | 0.3465 |  |
| ev | G3 info: rho_ours split-half | 0.3765 | 0.286 | 0.5605 |  |
| ev | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| ev | G3 info: rho_cross [succ_minus_xpass] | -0.01257 | -0.1405 | 0.05378 |  |
| ev | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3381 | 0.3137 | 0.4258 |  |
| ev | G3 info: min detectable d (est - lo) [succ_minus_xpass] | -0.001656 |  |  |  |
| ev | G3 info: d percentile CI (diagnostic) [succ_minus_xpass] | 0.3507 | -0.02901 | 0.3437 |  |
| ev | G3 info: rho_ours split-half | 0.3765 | 0.286 | 0.5605 |  |
| ev | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| ev | G3 info: rho_cross [xpass] | 0.06846 | -0.07119 | 0.1823 |  |
| ev | G3 info: ceiling = max attainable d [xpass] | 0.5214 | 0.4759 | 0.6353 |  |
| ev | G3 info: min detectable d (est - lo) [xpass] | 0.06477 |  |  |  |
| ev | G3 info: d percentile CI (diagnostic) [xpass] | 0.453 | 0.2398 | 0.5234 |  |
| ev_v2 | G2 rel Dpct (info) | 0.6217 | 0.5315 | 0.7478 | True |
| ev_v2 | G1 R2_oof(D ~ SC aggregates) (info) | 0.03098 | -0.1689 | 0.3607 |  |
| ev_v2 | G3 info: rho_ours split-half | 0.3687 | 0.2733 | 0.5555 |  |
| ev_v2 | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| ev_v2 | G3 info: rho_cross [pass_epv_total] | 0.06414 | -0.009217 | 0.2179 |  |
| ev_v2 | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2588 | 0.1697 | 0.3759 |  |
| ev_v2 | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.1929 |  |  |  |
| ev_v2 | G3 info: d percentile CI (diagnostic) [pass_epv_total] | 0.1947 | -0.06586 | 0.3452 |  |
| ev_v2 | G3 info: rho_ours split-half | 0.3687 | 0.2733 | 0.5555 |  |
| ev_v2 | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| ev_v2 | G3 info: rho_cross [succ_minus_xpass] | -0.01777 | -0.1273 | 0.03924 |  |
| ev_v2 | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3346 | 0.3127 | 0.4214 |  |
| ev_v2 | G3 info: min detectable d (est - lo) [succ_minus_xpass] | -0.009269 |  |  |  |
| ev_v2 | G3 info: d percentile CI (diagnostic) [succ_minus_xpass] | 0.3524 | -0.03238 | 0.3379 |  |
| ev_v2 | G3 info: rho_ours split-half | 0.3687 | 0.2733 | 0.5555 |  |
| ev_v2 | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| ev_v2 | G3 info: rho_cross [xpass] | 0.06633 | -0.08189 | 0.176 |  |
| ev_v2 | G3 info: ceiling = max attainable d [xpass] | 0.516 | 0.4662 | 0.6298 |  |
| ev_v2 | G3 info: min detectable d (est - lo) [xpass] | 0.06752 |  |  |  |
| ev_v2 | G3 info: d percentile CI (diagnostic) [xpass] | 0.4497 | 0.2262 | 0.5141 |  |
| ev_v4 | G2 rel Dpct (info) | 0.6088 | 0.51 | 0.7276 | True |
| ev_v4 | G1 R2_oof(D ~ SC aggregates) (info) | 0.02544 | -0.1783 | 0.3529 |  |
| ev_v4 | G3 info: rho_ours split-half | 0.3655 | 0.2672 | 0.5587 |  |
| ev_v4 | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| ev_v4 | G3 info: rho_cross [pass_epv_total] | 0.0592 | -0.01281 | 0.2222 |  |
| ev_v4 | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2577 | 0.1691 | 0.3789 |  |
| ev_v4 | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.196 |  |  |  |
| ev_v4 | G3 info: d percentile CI (diagnostic) [pass_epv_total] | 0.1985 | -0.06519 | 0.3437 |  |
| ev_v4 | G3 info: rho_ours split-half | 0.3655 | 0.2672 | 0.5587 |  |
| ev_v4 | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| ev_v4 | G3 info: rho_cross [succ_minus_xpass] | -0.02021 | -0.1374 | 0.04241 |  |
| ev_v4 | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3331 | 0.3046 | 0.4218 |  |
| ev_v4 | G3 info: min detectable d (est - lo) [succ_minus_xpass] | -0.004398 |  |  |  |
| ev_v4 | G3 info: d percentile CI (diagnostic) [succ_minus_xpass] | 0.3533 | -0.02464 | 0.3447 |  |
| ev_v4 | G3 info: rho_ours split-half | 0.3655 | 0.2672 | 0.5587 |  |
| ev_v4 | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| ev_v4 | G3 info: rho_cross [xpass] | 0.06809 | -0.07049 | 0.1812 |  |
| ev_v4 | G3 info: ceiling = max attainable d [xpass] | 0.5137 | 0.4638 | 0.631 |  |
| ev_v4 | G3 info: min detectable d (est - lo) [xpass] | 0.072 |  |  |  |
| ev_v4 | G3 info: d percentile CI (diagnostic) [xpass] | 0.4456 | 0.2356 | 0.5215 |  |
| ev_v4j | G2 rel Dpct (info) | 0.6153 | 0.5195 | 0.7304 | True |
| ev_v4j | G1 R2_oof(D ~ SC aggregates) (info) | 0.0251 | -0.1806 | 0.3516 |  |
| ev_v4j | G3 info: rho_ours split-half | 0.3679 | 0.2716 | 0.5507 |  |
| ev_v4j | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| ev_v4j | G3 info: rho_cross [pass_epv_total] | 0.0589 | -0.01149 | 0.2215 |  |
| ev_v4j | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2585 | 0.1708 | 0.3761 |  |
| ev_v4j | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.1957 |  |  |  |
| ev_v4j | G3 info: d percentile CI (diagnostic) [pass_epv_total] | 0.1996 | -0.06434 | 0.3439 |  |
| ev_v4j | G3 info: rho_ours split-half | 0.3679 | 0.2716 | 0.5507 |  |
| ev_v4j | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| ev_v4j | G3 info: rho_cross [succ_minus_xpass] | -0.02231 | -0.1381 | 0.0403 |  |
| ev_v4j | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3342 | 0.3035 | 0.4227 |  |
| ev_v4j | G3 info: min detectable d (est - lo) [succ_minus_xpass] | -0.003589 |  |  |  |
| ev_v4j | G3 info: d percentile CI (diagnostic) [succ_minus_xpass] | 0.3566 | -0.02459 | 0.3453 |  |
| ev_v4j | G3 info: rho_ours split-half | 0.3679 | 0.2716 | 0.5507 |  |
| ev_v4j | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| ev_v4j | G3 info: rho_cross [xpass] | 0.0678 | -0.06882 | 0.1825 |  |
| ev_v4j | G3 info: ceiling = max attainable d [xpass] | 0.5154 | 0.4663 | 0.6312 |  |
| ev_v4j | G3 info: min detectable d (est - lo) [xpass] | 0.06766 |  |  |  |
| ev_v4j | G3 info: d percentile CI (diagnostic) [xpass] | 0.4476 | 0.2361 | 0.5195 |  |
| zone | G2 rel Dpct (info) | 0.5544 | 0.3901 | 0.6959 | True |
| zone | G2 rel v1 pct (info) | 0.8319 | 0.8053 | 0.8817 | True |
| zone | G2 rel support v1 q=0.1 (info) | 0.9752 | 0.9763 | 0.9785 | True |
| zone | G1 R2_oof(D ~ SC aggregates) (info) | 0.1501 | -0.0413 | 0.3989 |  |
| zone | G3 info: rho_ours split-half | 0.3154 | 0.188 | 0.4975 |  |
| zone | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| zone | G3 info: rho_cross [pass_epv_total] | 0.0764 | 0.01375 | 0.2656 |  |
| zone | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2394 | 0.1521 | 0.3771 |  |
| zone | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.193 |  |  |  |
| zone | G3 info: d percentile CI (diagnostic) [pass_epv_total] | 0.163 | -0.07644 | 0.3473 |  |
| zone | G3 info: rho_ours split-half | 0.3154 | 0.188 | 0.4975 |  |
| zone | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| zone | G3 info: rho_cross [succ_minus_xpass] | 0.004212 | -0.1141 | 0.06269 |  |
| zone | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3095 | 0.2722 | 0.4237 |  |
| zone | G3 info: min detectable d (est - lo) [succ_minus_xpass] | 0.02207 |  |  |  |
| zone | G3 info: d percentile CI (diagnostic) [succ_minus_xpass] | 0.3053 | -0.05779 | 0.3136 |  |
| zone | G3 info: rho_ours split-half | 0.3154 | 0.188 | 0.4975 |  |
| zone | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| zone | G3 info: rho_cross [xpass] | 0.03437 | -0.1048 | 0.1415 |  |
| zone | G3 info: ceiling = max attainable d [xpass] | 0.4773 | 0.4099 | 0.595 |  |
| zone | G3 info: min detectable d (est - lo) [xpass] | 0.08046 |  |  |  |
| zone | G3 info: d percentile CI (diagnostic) [xpass] | 0.4429 | 0.1825 | 0.5304 |  |

### v4.3 Reliability, main split and main n_min (all splits and n_min in `step5_v4_reliability.csv`)

| variant | output | nmin | n_players | rel_SB | lo | hi | pass |
|---|---|---|---|---|---|---|---|
| ev | D | 21 | 111 | 0.7036 | 0.3368 | 0.9036 | True |
| ev | Dpct | 21 | 111 | 0.61 | 0.5004 | 0.733 | True |
| ev | support v2 q=0.05 | 256 | 101 | 0.7344 | 0.6584 | 0.8215 | True |
| ev | support v2 q=0.1 | 256 | 101 | 0.7528 | 0.6807 | 0.8176 | True |
| ev | support v2 q=0.2 | 256 | 101 | 0.8213 | 0.7914 | 0.8762 | True |
| ev_v2 | D | 21 | 111 | 0.6978 | 0.3008 | 0.9002 | True |
| ev_v2 | Dpct | 21 | 111 | 0.6217 | 0.5315 | 0.7478 | True |
| ev_v2 | support v2 q=0.05 | 256 | 101 | 0.7281 | 0.6555 | 0.8216 | True |
| ev_v2 | support v2 q=0.1 | 256 | 101 | 0.795 | 0.7364 | 0.8624 | True |
| ev_v2 | support v2 q=0.2 | 256 | 101 | 0.8353 | 0.8179 | 0.8779 | True |
| ev_v4 | D | 21 | 111 | 0.7024 | 0.3207 | 0.9023 | True |
| ev_v4 | Dpct | 21 | 111 | 0.6088 | 0.51 | 0.7276 | True |
| ev_v4 | support v2 q=0.05 | 256 | 101 | 0.7319 | 0.6588 | 0.8333 | True |
| ev_v4 | support v2 q=0.1 | 256 | 101 | 0.7772 | 0.72 | 0.8577 | True |
| ev_v4 | support v2 q=0.2 | 256 | 101 | 0.8142 | 0.7849 | 0.8789 | True |
| ev_v4j | D | 21 | 111 | 0.7021 | 0.3191 | 0.9027 | True |
| ev_v4j | Dpct | 21 | 111 | 0.6153 | 0.5195 | 0.7304 | True |
| ev_v4j | support v2 q=0.05 | 256 | 101 | 0.6907 | 0.6 | 0.7957 | True |
| ev_v4j | support v2 q=0.1 | 256 | 101 | 0.7729 | 0.7024 | 0.8608 | True |
| ev_v4j | support v2 q=0.2 | 256 | 101 | 0.8246 | 0.7954 | 0.8858 | True |
| zone | D | 21 | 111 | 0.4702 | 0.17 | 0.6958 | True |
| zone | Dpct | 21 | 111 | 0.5544 | 0.3901 | 0.6959 | True |
| zone | v1 pct | 21 | 111 | 0.8319 | 0.8053 | 0.8817 | True |
| zone | support v2 q=0.05 | 256 | 101 | 0.7507 | 0.7429 | 0.8106 | True |
| zone | support v2 q=0.1 | 256 | 101 | 0.7921 | 0.7423 | 0.8546 | True |
| zone | support v2 q=0.2 | 256 | 101 | 0.8584 | 0.8618 | 0.8958 | True |
| zone | support v1 q=0.1 | 256 | 106 | 0.9752 | 0.9763 | 0.9785 | True |

### v4.4 Diagnostics: style / role / position, v4 vs v1

| variant | output | stat | value | lo | hi |
|---|---|---|---|---|---|
| ev | D | spearman vs player mean xpass | 0.1204 | -0.07562 | 0.2353 |
| ev | D | spearman vs player mean ball_x_ctx | 0.1389 | -0.03802 | 0.3095 |
| ev | D | spearman vs player mean possession_epv_for_start | 0.1719 | 0.01973 | 0.3364 |
| ev | D | spearman vs player mean pass_epv_total | 0.02072 | -0.147 | 0.1464 |
| ev | D | adjusted R2 on position group (role) | 0.06333 | 0.008098 | 0.156 |
| ev | Dpct | spearman vs player mean xpass | -0.04619 | -0.2415 | 0.06652 |
| ev | Dpct | spearman vs player mean ball_x_ctx | 0.3228 | 0.1154 | 0.476 |
| ev | Dpct | spearman vs player mean possession_epv_for_start | 0.3636 | 0.1931 | 0.5072 |
| ev | Dpct | spearman vs player mean pass_epv_total | 0.05065 | -0.09343 | 0.2185 |
| ev | Dpct | adjusted R2 on position group (role) | 0.1362 | 0.07145 | 0.2576 |
| ev | D | rel residualised on ball_x_ctx | 0.7033 | 0.3743 | 0.8904 |
| ev | D | rel residualised on ball_x_ctx+dist_chosen | 0.6698 | 0.4747 | 0.8663 |
| ev | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.6734 | 0.4775 | 0.8665 |
| ev | Dpct | rel residualised on ball_x_ctx | 0.5496 | 0.4726 | 0.6597 |
| ev | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.4853 | 0.3544 | 0.6671 |
| ev | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.512 | 0.3977 | 0.6762 |
| ev | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | -0.1078 | -0.3091 | -0.004255 |
| ev | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.07591 | -0.03268 | 0.2384 |
| ev | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | -0.1088 | -0.2964 | -0.02792 |
| ev | support v2 q=0.1 | rel residualised on x | 0.7638 | 0.6841 | 0.8218 |
| ev | support v2 q=0.1 | rel residualised on x+dist | 0.6534 | 0.4375 | 0.734 |
| ev | D | spearman vs support v2 (players in both units) | 0.05222 | -0.04346 | 0.2383 |
| ev_v2 | D | spearman vs player mean xpass | 0.1313 | -0.0576 | 0.2506 |
| ev_v2 | D | spearman vs player mean ball_x_ctx | 0.1322 | -0.04047 | 0.306 |
| ev_v2 | D | spearman vs player mean possession_epv_for_start | 0.165 | 0.0121 | 0.3301 |
| ev_v2 | D | spearman vs player mean pass_epv_total | 0.03256 | -0.1257 | 0.1665 |
| ev_v2 | D | adjusted R2 on position group (role) | 0.05632 | -0.002605 | 0.1459 |
| ev_v2 | Dpct | spearman vs player mean xpass | -0.03762 | -0.2314 | 0.06259 |
| ev_v2 | Dpct | spearman vs player mean ball_x_ctx | 0.3179 | 0.1244 | 0.4561 |
| ev_v2 | Dpct | spearman vs player mean possession_epv_for_start | 0.3572 | 0.1857 | 0.4882 |
| ev_v2 | Dpct | spearman vs player mean pass_epv_total | 0.04165 | -0.108 | 0.2047 |
| ev_v2 | Dpct | adjusted R2 on position group (role) | 0.1174 | 0.0512 | 0.2411 |
| ev_v2 | D | rel residualised on ball_x_ctx | 0.6975 | 0.3452 | 0.8872 |
| ev_v2 | D | rel residualised on ball_x_ctx+dist_chosen | 0.6635 | 0.4387 | 0.8668 |
| ev_v2 | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.667 | 0.4619 | 0.8665 |
| ev_v2 | Dpct | rel residualised on ball_x_ctx | 0.5659 | 0.5245 | 0.6688 |
| ev_v2 | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.5164 | 0.4102 | 0.6774 |
| ev_v2 | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5463 | 0.453 | 0.6905 |
| ev_v2 | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | -0.1539 | -0.2821 | -0.09867 |
| ev_v2 | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.1244 | 0.03233 | 0.3044 |
| ev_v2 | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | -0.1546 | -0.2652 | -0.1254 |
| ev_v2 | support v2 q=0.1 | rel residualised on x | 0.7986 | 0.7231 | 0.8723 |
| ev_v2 | support v2 q=0.1 | rel residualised on x+dist | 0.7093 | 0.5352 | 0.8157 |
| ev_v2 | D | spearman vs support v2 (players in both units) | 0.01897 | -0.06785 | 0.207 |
| ev_v4 | D | spearman vs player mean xpass | 0.1209 | -0.07244 | 0.2337 |
| ev_v4 | D | spearman vs player mean ball_x_ctx | 0.1405 | -0.03254 | 0.3121 |
| ev_v4 | D | spearman vs player mean possession_epv_for_start | 0.1741 | 0.02212 | 0.3395 |
| ev_v4 | D | spearman vs player mean pass_epv_total | 0.02716 | -0.1371 | 0.1533 |
| ev_v4 | D | adjusted R2 on position group (role) | 0.06525 | 0.01008 | 0.1583 |
| ev_v4 | Dpct | spearman vs player mean xpass | -0.0401 | -0.2352 | 0.08042 |
| ev_v4 | Dpct | spearman vs player mean ball_x_ctx | 0.3305 | 0.1336 | 0.4854 |
| ev_v4 | Dpct | spearman vs player mean possession_epv_for_start | 0.372 | 0.2069 | 0.5216 |
| ev_v4 | Dpct | spearman vs player mean pass_epv_total | 0.04911 | -0.096 | 0.217 |
| ev_v4 | Dpct | adjusted R2 on position group (role) | 0.1365 | 0.07366 | 0.2595 |
| ev_v4 | D | rel residualised on ball_x_ctx | 0.702 | 0.3614 | 0.8899 |
| ev_v4 | D | rel residualised on ball_x_ctx+dist_chosen | 0.6684 | 0.4649 | 0.8653 |
| ev_v4 | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.6718 | 0.4692 | 0.866 |
| ev_v4 | Dpct | rel residualised on ball_x_ctx | 0.5501 | 0.4875 | 0.6595 |
| ev_v4 | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.4911 | 0.383 | 0.6758 |
| ev_v4 | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5024 | 0.4075 | 0.6786 |
| ev_v4 | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | -0.08105 | -0.285 | 0.02369 |
| ev_v4 | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.08179 | -0.03271 | 0.2473 |
| ev_v4 | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | -0.08621 | -0.2717 | -0.01441 |
| ev_v4 | support v2 q=0.1 | rel residualised on x | 0.7837 | 0.7245 | 0.8565 |
| ev_v4 | support v2 q=0.1 | rel residualised on x+dist | 0.6892 | 0.5338 | 0.7833 |
| ev_v4 | D | spearman vs support v2 (players in both units) | 0.07197 | -0.03205 | 0.2408 |
| ev_v4j | D | spearman vs player mean xpass | 0.1207 | -0.07025 | 0.2382 |
| ev_v4j | D | spearman vs player mean ball_x_ctx | 0.1369 | -0.03889 | 0.3084 |
| ev_v4j | D | spearman vs player mean possession_epv_for_start | 0.1713 | 0.01497 | 0.3335 |
| ev_v4j | D | spearman vs player mean pass_epv_total | 0.02321 | -0.1403 | 0.1456 |
| ev_v4j | D | adjusted R2 on position group (role) | 0.06438 | 0.00759 | 0.1567 |
| ev_v4j | Dpct | spearman vs player mean xpass | -0.03717 | -0.2359 | 0.08691 |
| ev_v4j | Dpct | spearman vs player mean ball_x_ctx | 0.3234 | 0.1215 | 0.478 |
| ev_v4j | Dpct | spearman vs player mean possession_epv_for_start | 0.3583 | 0.1888 | 0.5003 |
| ev_v4j | Dpct | spearman vs player mean pass_epv_total | 0.04647 | -0.08965 | 0.2233 |
| ev_v4j | Dpct | adjusted R2 on position group (role) | 0.1383 | 0.07781 | 0.2586 |
| ev_v4j | D | rel residualised on ball_x_ctx | 0.7018 | 0.3579 | 0.8904 |
| ev_v4j | D | rel residualised on ball_x_ctx+dist_chosen | 0.6683 | 0.4642 | 0.8649 |
| ev_v4j | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.672 | 0.4672 | 0.8658 |
| ev_v4j | Dpct | rel residualised on ball_x_ctx | 0.5585 | 0.5045 | 0.6621 |
| ev_v4j | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.499 | 0.3972 | 0.6771 |
| ev_v4j | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5131 | 0.4161 | 0.6795 |
| ev_v4j | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | -0.08375 | -0.2678 | 0.02343 |
| ev_v4j | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.06867 | -0.03962 | 0.2335 |
| ev_v4j | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | -0.08259 | -0.2689 | -0.005099 |
| ev_v4j | support v2 q=0.1 | rel residualised on x | 0.7804 | 0.7005 | 0.8581 |
| ev_v4j | support v2 q=0.1 | rel residualised on x+dist | 0.6881 | 0.5245 | 0.7764 |
| ev_v4j | D | spearman vs support v2 (players in both units) | 0.04258 | -0.05917 | 0.2504 |
| zone | D | spearman vs player mean xpass | 0.08521 | -0.1288 | 0.2156 |
| zone | D | spearman vs player mean ball_x_ctx | 0.1972 | -0.02583 | 0.3786 |
| zone | D | spearman vs player mean possession_epv_for_start | 0.2209 | 0.006702 | 0.3808 |
| zone | D | spearman vs player mean pass_epv_total | 0.04806 | -0.1136 | 0.2008 |
| zone | D | adjusted R2 on position group (role) | 0.05471 | -0.009355 | 0.1416 |
| zone | Dpct | spearman vs player mean xpass | 0.06654 | -0.1384 | 0.1824 |
| zone | Dpct | spearman vs player mean ball_x_ctx | 0.2472 | 0.04432 | 0.3991 |
| zone | Dpct | spearman vs player mean possession_epv_for_start | 0.2858 | 0.1024 | 0.429 |
| zone | Dpct | spearman vs player mean pass_epv_total | -0.008521 | -0.1823 | 0.1336 |
| zone | Dpct | adjusted R2 on position group (role) | 0.05566 | -0.0121 | 0.1605 |
| zone | v1 pct | spearman vs player mean xpass | -0.7412 | -0.8076 | -0.7171 |
| zone | v1 pct | spearman vs player mean ball_x_ctx | 0.729 | 0.6864 | 0.8185 |
| zone | v1 pct | spearman vs player mean possession_epv_for_start | 0.7448 | 0.7026 | 0.8374 |
| zone | v1 pct | spearman vs player mean pass_epv_total | 0.3018 | 0.2348 | 0.4487 |
| zone | v1 pct | adjusted R2 on position group (role) | 0.4995 | 0.4411 | 0.6382 |
| zone | D | rel residualised on ball_x_ctx | 0.4428 | 0.1646 | 0.6756 |
| zone | D | rel residualised on ball_x_ctx+dist_chosen | 0.4211 | 0.2876 | 0.6188 |
| zone | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.4091 | 0.2582 | 0.6526 |
| zone | Dpct | rel residualised on ball_x_ctx | 0.5162 | 0.4022 | 0.6455 |
| zone | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.4553 | 0.3162 | 0.6456 |
| zone | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.4556 | 0.326 | 0.6244 |
| zone | v1 pct | rel residualised on ball_x_ctx | 0.6116 | 0.4055 | 0.7607 |
| zone | v1 pct | rel residualised on ball_x_ctx+dist_chosen | 0.5975 | 0.379 | 0.7381 |
| zone | v1 pct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5043 | 0.2655 | 0.6493 |
| zone | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | -0.09779 | -0.2545 | -0.01237 |
| zone | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.08977 | -0.03726 | 0.2089 |
| zone | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | -0.1014 | -0.2304 | -0.04129 |
| zone | support v2 q=0.1 | rel residualised on x | 0.8031 | 0.7609 | 0.8562 |
| zone | support v2 q=0.1 | rel residualised on x+dist | 0.7493 | 0.6897 | 0.8357 |
| zone | support v1 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.8955 | 0.8592 | 0.9299 |
| zone | support v1 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.3191 | -0.5576 | -0.1786 |
| zone | support v1 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.8939 | 0.8692 | 0.9241 |
| zone | support v1 q=0.1 | rel residualised on x | 0.8714 | 0.8732 | 0.9085 |
| zone | support v1 q=0.1 | rel residualised on x+dist | 0.8715 | 0.869 | 0.9106 |
| zone | D | spearman vs support v2 (players in both units) | 0.08326 | -0.05027 | 0.2692 |

### v4.5 Pass level (execution descriptive; D and v1 percentile vs xPass)

| variant | n | mean | sd | q0.01 | q0.05 | q0.25 | q0.5 | q0.75 | q0.95 | q0.99 | mean | successful | mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ev | 15522 | 0.013 | 0.0272 | -0.03396 | -0.009215 | 0.000867 | 0.005281 | 0.01691 | 0.05903 | 0.1404 | 0.01376 | 0.008911 |
| ev_v2 | 15522 | 0.01293 | 0.02719 | -0.03413 | -0.008992 | 0.0006284 | 0.005036 | 0.01688 | 0.05887 | 0.1403 | 0.01368 | 0.008919 |
| ev_v4 | 15522 | 0.01295 | 0.0272 | -0.03413 | -0.009338 | 0.0008461 | 0.005184 | 0.01685 | 0.05884 | 0.1404 | 0.01373 | 0.008786 |
| ev_v4j | 15522 | 0.01297 | 0.0272 | -0.03478 | -0.009358 | 0.0008796 | 0.005228 | 0.01687 | 0.05873 | 0.1404 | 0.01375 | 0.008759 |
| zone | 15522 | 0.01172 | 0.02219 | -0.03133 | -0.008017 | 0.0008708 | 0.005211 | 0.0174 | 0.04971 | 0.1082 | 0.01273 | 0.00631 |


| variant | output | vs | spearman | lo | hi | n |
|---|---|---|---|---|---|---|
| ev | execution | pass_epv_total | 0.3372 | 0.3125 | 0.356 | 14558 |
| ev | execution | xpass | -0.2365 | -0.2645 | -0.2186 | 14686 |
| ev | D | xpass | 0.3316 | 0.3141 | 0.3534 | 14730 |
| ev | D | pass_epv_total | -0.01471 | -0.02961 | -0.001899 | 14594 |
| ev | Dpct | xpass | 0.3248 | 0.3054 | 0.3472 | 14730 |
| ev_v2 | execution | pass_epv_total | 0.3516 | 0.3285 | 0.3697 | 14558 |
| ev_v2 | execution | xpass | -0.2587 | -0.2881 | -0.2403 | 14686 |
| ev_v2 | D | xpass | 0.3367 | 0.3198 | 0.3589 | 14730 |
| ev_v2 | D | pass_epv_total | -0.01655 | -0.03076 | -0.002737 | 14594 |
| ev_v2 | Dpct | xpass | 0.3257 | 0.3063 | 0.3468 | 14730 |
| ev_v4 | execution | pass_epv_total | 0.3373 | 0.3131 | 0.3556 | 14558 |
| ev_v4 | execution | xpass | -0.2351 | -0.2623 | -0.2173 | 14686 |
| ev_v4 | D | xpass | 0.3299 | 0.3119 | 0.3521 | 14730 |
| ev_v4 | D | pass_epv_total | -0.01469 | -0.02981 | -0.001807 | 14594 |
| ev_v4 | Dpct | xpass | 0.3221 | 0.3022 | 0.3447 | 14730 |
| ev_v4j | execution | pass_epv_total | 0.3375 | 0.3131 | 0.356 | 14558 |
| ev_v4j | execution | xpass | -0.2347 | -0.2628 | -0.2169 | 14686 |
| ev_v4j | D | xpass | 0.3295 | 0.3115 | 0.3519 | 14730 |
| ev_v4j | D | pass_epv_total | -0.01442 | -0.02964 | -0.001461 | 14594 |
| ev_v4j | Dpct | xpass | 0.3227 | 0.3019 | 0.3457 | 14730 |
| zone | execution | pass_epv_total | 0.3426 | 0.3207 | 0.3617 | 14558 |
| zone | execution | xpass | -0.2825 | -0.3108 | -0.2645 | 14686 |
| zone | D | xpass | 0.3157 | 0.3008 | 0.3346 | 14730 |
| zone | D | pass_epv_total | -0.02552 | -0.03974 | -0.01424 | 14594 |
| zone | Dpct | xpass | 0.3522 | 0.3336 | 0.3723 | 14730 |
| zone | v1 pct | xpass | -0.4851 | -0.5069 | -0.4607 | 14730 |

### v4.6 Verdict per the pre-registered v2 rule

- **ev**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 PASS (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **CONTINUE (pending G4 review)**
- **ev_v2**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 PASS (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **CONTINUE (pending G4 review)**
- **ev_v4**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 PASS (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **CONTINUE (pending G4 review)**
- **ev_v4j**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 PASS (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **CONTINUE (pending G4 review)**
- **zone**: G1 PASS; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**


_v4report runtime 184 s._


### v4.7 Gate per version and verdict (v4 rule: G3 amended, EPV-added not evaluable; P = pass, F = fail, n/e = not evaluable)

| version | G1a rel(D) - R2_oof | G1b rel(D residualised on SC) | G2 rel D | G2 rel Dpct (info) | G2 rel support v2 q=0.1 | G3 d [pass_epv_total] | G3 d [succ_minus_xpass] | G3 d [xpass] | G3 info: d percentile CI (diagnostic) [pass_epv_total] | G3 info: d percentile CI (diagnostic) [succ_minus_xpass] | G3 info: d percentile CI (diagnostic) [xpass] | verdict (v4 rule, G3 amended) | verdict (v2 rule, info) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main: EV (V_success v3) | 0.678 [0.321; 1.368] P | 0.695 [0.528; 0.840] P | 0.704 [0.337; 0.904] P | 0.610 [0.500; 0.733] P | 0.753 [0.681; 0.818] P | 0.204 [0.013; 0.400] n/e (no power) | 0.351 [0.352; 0.445] P | 0.453 [0.388; 0.774] P | 0.204 [-0.060; 0.346] | 0.351 [-0.029; 0.344] | 0.453 [0.240; 0.523] | CONTINUE (pending G4 review) | CONTINUE (pending G4 review) |
| (b) EV_v2 | 0.667 [0.297; 1.351] P | 0.690 [0.503; 0.841] P | 0.698 [0.301; 0.900] P | 0.622 [0.532; 0.748] P | 0.795 [0.736; 0.862] P | 0.195 [0.002; 0.405] n/e (no power) | 0.352 [0.362; 0.423] P | 0.450 [0.382; 0.746] P | 0.195 [-0.066; 0.345] | 0.352 [-0.032; 0.338] | 0.450 [0.226; 0.514] | CONTINUE (pending G4 review) | CONTINUE (pending G4 review) |
| (b) EV_v4 | 0.677 [0.316; 1.360] P | 0.695 [0.518; 0.841] P | 0.702 [0.321; 0.902] P | 0.609 [0.510; 0.728] P | 0.777 [0.720; 0.858] P | 0.198 [0.002; 0.400] n/e (no power) | 0.353 [0.358; 0.436] P | 0.446 [0.374; 0.774] P | 0.198 [-0.065; 0.344] | 0.353 [-0.025; 0.345] | 0.446 [0.236; 0.522] | CONTINUE (pending G4 review) | CONTINUE (pending G4 review) |
| (b) EV_v4j | 0.677 [0.316; 1.364] P | 0.695 [0.515; 0.841] P | 0.702 [0.319; 0.903] P | 0.615 [0.519; 0.730] P | 0.773 [0.702; 0.861] P | 0.200 [0.004; 0.399] n/e (no power) | 0.357 [0.360; 0.438] P | 0.448 [0.380; 0.766] P | 0.200 [-0.064; 0.344] | 0.357 [-0.025; 0.345] | 0.448 [0.236; 0.519] | CONTINUE (pending G4 review) | CONTINUE (pending G4 review) |
| (c) zone V | 0.320 [0.041; 0.635] P | 0.391 [0.203; 0.656] P | 0.470 [0.170; 0.696] P | 0.554 [0.390; 0.696] P | 0.792 [0.742; 0.855] P | 0.163 [-0.030; 0.394] n/e (no power) | 0.305 [0.283; 0.413] P | 0.443 [0.362; 0.751] P | 0.163 [-0.076; 0.347] | 0.305 [-0.058; 0.314] | 0.443 [0.182; 0.530] | CONTINUE (pending G4 review) | REORIENT |
| (a) supported options only | 0.626 [0.222; 1.227] P | 0.645 [0.402; 0.830] P | 0.657 [0.235; 0.900] P | 0.589 [0.461; 0.727] P | 0.813 [0.794; 0.852] P | 0.205 [0.030; 0.398] n/e (no power) | 0.339 [0.336; 0.431] P | 0.432 [0.370; 0.751] P | 0.205 [-0.054; 0.341] | 0.339 [-0.026; 0.341] | 0.432 [0.214; 0.501] | CONTINUE (pending G4 review) | CONTINUE (pending G4 review) |


- **main: EV (V_success v3)**: G1 PASS; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **CONTINUE (pending G4 review)** (v2 rule: CONTINUE (pending G4 review))
- **(b) EV_v2**: G1 PASS; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **CONTINUE (pending G4 review)** (v2 rule: CONTINUE (pending G4 review))
- **(b) EV_v4**: G1 PASS; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **CONTINUE (pending G4 review)** (v2 rule: CONTINUE (pending G4 review))
- **(b) EV_v4j**: G1 PASS; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **CONTINUE (pending G4 review)** (v2 rule: CONTINUE (pending G4 review))
- **(c) zone V**: G1 PASS; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **CONTINUE (pending G4 review)** (v2 rule: REORIENT)
- **(a) supported options only**: G1 PASS; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **CONTINUE (pending G4 review)** (v2 rule: CONTINUE (pending G4 review))


### v4.8 Sensitivity (a): supported options only (`step5_v4_supported_*.csv`; BCa match bootstrap)

Player rankings, main vs supported-only:

| player score | unit | spearman main vs supported-only | lo | hi | n_players |
|---|---|---|---|---|---|
| D_ev | passer | 0.978 | 0.966 | 0.984 | 111 |
| Dpct_ev | passer | 0.989 | 0.979 | 0.994 | 111 |
| good2_ev_q0.1 | offball | 0.962 | 0.942 | 0.975 | 101 |

Pass level:

| stat | value | lo | hi |
|---|---|---|---|
| share of options supported (pass mean, non-offside options) | 0.9233 | 0.9181 | 0.9277 |
| share of chosen options supported | 0.9631 | 0.9579 | 0.9681 |
| share of main best-EV options NOT supported | 0.03089 | 0.02646 | 0.03489 |
| share of passes whose best-EV option changes (main -> supported-only) | 0.01811 | 0.01566 | 0.02133 |
| share of passes with the same sign of D | 0.9895 | 0.9876 | 0.9911 |
| pass-level Spearman D main vs supported-only | 0.99 | 0.988 | 0.992 |
| support verdict rate (q=0.10): main | 0.1151 | 0.1087 | 0.1221 |
| support verdict rate (q=0.10): supported-only | 0.1159 | 0.1094 | 0.1239 |
| share of passes with the same support verdict | 0.9678 | 0.9649 | 0.9703 |

### v4.9 Diagnostics vs v3

Decision score vs xPass / ball x / role (main variant; v2, v3 from `step5_v3_decision_diag_vs_v2.csv`):

| output | stat | v2 | v3 | v4 | v4 supported-only |
|---|---|---|---|---|---|
| D | spearman vs player mean xpass | -0.602 [-0.725; -0.557] | -0.257 [-0.408; -0.161] | 0.120 [-0.076; 0.235] | 0.117 [-0.093; 0.222] |
| D | spearman vs player mean ball_x_ctx | 0.302 [0.276; 0.444] | 0.110 [0.057; 0.245] | 0.139 [-0.038; 0.309] | 0.152 [-0.001; 0.334] |
| D | spearman vs player mean possession_epv_for_start | 0.301 [0.254; 0.460] | 0.160 [0.110; 0.292] | 0.172 [0.020; 0.336] | 0.182 [0.031; 0.344] |
| D | adjusted R2 on position group (role) | 0.176 [0.094; 0.398] | 0.062 [0.021; 0.161] | 0.063 [0.008; 0.156] | 0.058 [0.005; 0.147] |
| D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.408 [0.147; 0.677] | 0.535 [0.487; 0.654] | 0.673 [0.477; 0.866] | 0.634 [0.386; 0.858] |
| Dpct | spearman vs player mean xpass | -0.335 [-0.411; -0.208] | -0.238 [-0.392; -0.159] | -0.046 [-0.242; 0.067] | -0.017 [-0.243; 0.104] |
| Dpct | spearman vs player mean ball_x_ctx | 0.081 [0.005; 0.263] | 0.175 [0.077; 0.333] | 0.323 [0.115; 0.476] | 0.295 [0.079; 0.444] |
| Dpct | spearman vs player mean possession_epv_for_start | 0.061 [-0.037; 0.247] | 0.192 [0.092; 0.339] | 0.364 [0.193; 0.507] | 0.333 [0.139; 0.471] |
| Dpct | adjusted R2 on position group (role) | -0.014 [-0.046; 0.069] | 0.112 [0.053; 0.237] | 0.136 [0.071; 0.258] | 0.122 [0.052; 0.245] |
| Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.553 [0.460; 0.707] | 0.416 [0.266; 0.623] | 0.512 [0.398; 0.676] | 0.498 [0.370; 0.660] |

Best-EV options, v4 vs v3 (`step5_v4_population_vs_v3.csv`):

| stat | value | lo | hi |
|---|---|---|---|
| share best-EV with f < 0.0552 (v3 learned): v4 | 0.0008348 | 0.0004305 | 0.00136 |
| same: v3 | 0.128 | 0.1108 | 0.142 |
| difference v4 - v3 | -0.1272 | -0.1411 | -0.1097 |
| mean f of best-EV option: v4 | 0.9561 | 0.9537 | 0.9586 |
| mean f of best-EV option: v3 | 0.7756 | 0.7589 | 0.798 |
| share best-EV option changed v3 -> v4 | 0.2564 | 0.2355 | 0.2725 |
| share same sign of D, v3 vs v4 | 0.8256 | 0.8154 | 0.8348 |
| pass-level Spearman D v3 vs v4 | 0.6532 | 0.6329 | 0.6724 |

### v4.10 Re-check of the user-reviewed cases (`step5_v4_case_recheck.csv`; expert check, not a test; # = jersey)

| set | case | match_id | event_id | chosen # | v3 best # | v3 best f | v3 best p | v3 best EV(v3) | v4 best # | v4 best f | v4 best p | v4 best EV | v4 best V_success | v4 best V_loss_dest | v4 best V_feas | v4 best supported | EV(v4) of v3 best | best changed vs v3 | D v3 | D v4 | D sign same | support verdict v3 | support verdict v4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 8 | 1925299 | 8_330 | 21 | 21 | 1 | 0.986 | 0.0264 | 21 | 1 | 0.986 | 0.0268 | 0.0271 | 0.00667 | 0.00391 | True | 0.0268 | False | 0.00476 | 0.00769 | True | 0 | 0 |
| v2 | 10 | 1996435 | 8_198 | 21 | 23 | 0.943 | 0.988 | 0.00604 | 23 | 0.943 | 0.988 | 0.00662 | 0.00836 | -0.027 | -0.0156 | True | 0.00662 | False | 0.00157 | -0.00517 | False | 0 | 0 |
| v2 | 12 | 2011166 | 8_325 | 14 | 14 | 1 | 0.741 | -0.00129 | 14 | 1 | 0.741 | -0.00254 | 0.000931 | -0.0124 | -0.0167 | True | -0.00254 | False | 0.00662 | 0.00628 | True | 0 | 1 |
| v2 | 13 | 1886347 | 8_500 | 4 | 37 | 0.00199 | 0.268 | -0.00518 | 1 | 1 | 0.996 | -0.00791 | -0.00714 | -0.183 | -0.0489 | True | -0.0465 | True | -0.025 | -0.00232 | True | 1 | 1 |
| v2 | 14 | 1996436 | 8_340 | 25 | 5 | 1 | 0.987 | 0.00811 | 5 | 1 | 0.987 | 0.00788 | 0.00816 | -0.0128 | -0.00179 | True | 0.00788 | False | 0.0039 | 0.00194 | True | 0 | 0 |
| v3 | 3 | 1899585 | 8_141 | 19 | 19 | 1 | 0.768 | 0.0905 | 19 | 1 | 0.768 | 0.0578 | 0.0714 | 0.0132 | 0.0125 | True | 0.0578 | False | 0.0269 | 0.0113 | True | 0 | 0 |
| v3 | 5 | 2007721 | 8_600 | 15 | 10 | 1 | 0.491 | 0.0276 | 10 | 1 | 0.491 | 0.0343 | 0.0621 | 0.00739 | 0.00122 | True | 0.0343 | False | -0.0174 | -0.0165 | True | 0 | 0 |
| v3 | 8 | 1996436 | 8_284 | 15 | 25 | 0.237 | 0.373 | 0.0351 | 9 | 1 | 0.352 | 0.0318 | 0.066 | 0.0133 | 0.0068 | True | 0.0187 | True | -0.0241 | -0.0176 | True | 0 | 0 |
| v3 | 9 | 2007448 | 8_408 | 29 | 12 | 1 | 0.903 | 0.00166 | 12 | 1 | 0.903 | 0.000998 | 0.00443 | -0.0311 | -0.022 | True | 0.000998 | False | -0.0692 | -0.00522 | True | 1 | 1 |
| v3 | 10 | 2016236 | 8_453 | 10 | 24 | 1 | 0.856 | 0.00206 | 24 | 1 | 0.856 | 0.0029 | 0.00783 | -0.0264 | -0.0135 | True | 0.0029 | False | 0.0037 | -0.00795 | False | 1 | 0 |
| v3 | 13 | 2015213 | 8_837 | 4 | 20 | 1 | 0.564 | 0.0145 | 20 | 1 | 0.564 | 0.0135 | 0.0198 | 0.00546 | -0.000809 | True | 0.0135 | False | -0.000535 | 0.00265 | False | 0 | 0 |
| v3 | 15 | 2017461 | 8_749 | 14 | 14 | 1 | 0.604 | 0.0978 | 14 | 1 | 0.604 | 0.0719 | 0.11 | 0.0132 | 0.00441 | True | 0.0719 | False | 0.0118 | 0.00843 | True | 0 | 0 |

- Best option changed vs v3 in **2/12** cases; sign of D unchanged in **9/12**.


_v4report runtime 227 s._
<!-- V4 HAND-WRITTEN NOTES BELOW (kept by --stage v4report) -->

### v4.11 Interpretation (written by hand after the run; every number is from `outputs/step5_v4_*.csv`)

**Verdict under the pre-registered v4 rule (G3 amended): CONTINUE (pending G4 review)** for the main EV and for every
sensitivity: (a) supported-only, (b) EV_v2 / EV_v4 / EV_v4j, (c) zone. Under the old v2 rule, everything is also CONTINUE
except zone (REORIENT, because zone's G3 vs EPV-added has lower bound −0.030).
- Main: G1a 0.678 [0.321; 1.368]; G1b 0.695 [0.528; 0.840]; G2 D 0.704 [0.337; 0.904]; G2 support 0.753 [0.681;
  0.818]; G3 d xpass 0.453 [0.388; 0.774]; G3 d succ_minus_xpass 0.351 [0.352; 0.445]; G3 d EPV-added 0.204 [0.013;
  0.400] (not evaluable, no power).
- **CI caveat (G3 succ_minus_xpass).** The BCa interval does not contain its own estimate (0.351 [0.352; 0.445]): this
  is the clip artefact already seen in v2/v3. The bootstrap percentile CI (diagnostic row) is [−0.029; 0.344], which
  includes 0. G3 therefore rests in practice on `xpass` (percentile CI [0.240; 0.523], also > 0). The rule as
  pre-registered gives PASS; it should be read as "passes on xpass; succ_minus_xpass not robust".

**(a) Supported-only.** It removes 11065 of 150628 options; 575 chosen options are unsupported (kept). Every verdict
holds. Player rankings vs main: D 0.978 [0.966; 0.984], Dpct 0.989, support 0.962 [0.942; 0.975]. Only 3.1% of main
best-EV options are unsupported, and the best option changes in 1.8% of passes.

**(b)/(c).** EV_v2 / EV_v4 / EV_v4j give gate values within ±0.05 of main. Zone is weaker (G2 D 0.470 [0.170; 0.696])
but passes.

**Diagnostics vs v3.**
- D vs mean xPass: −0.26 (v3) -> 0.12 [−0.08; 0.24]. Vs ball x: 0.11 -> 0.14 [−0.04; 0.31]. R² on role: 0.062 -> 0.063.
  Residual reliability: 0.535 -> 0.673 [0.477; 0.866].
- Best-EV options with f < 0.055: 12.8% (v3) -> 0.08% (v4). The case-13 artefact is gone: the failure to execute is
  now valued at the passer.

**Flaw found (needs a decision): D v4 is largely the feasibility of the chosen option** (`step5_v4_fchosen_diag.csv`).
- Correlation of D with the chosen option's f_rel: per pass 0.80 [0.79; 0.81] (v3: 0.48). Per player (mean D vs mean
  f_rel of the chosen options): 0.75 [0.65; 0.80] (v3: 0.28).
- 72% of the bottom-decile-D passes have chosen f_rel < 0.2 (all passes: 17%), and 65% of them were completed.
- Cause: f_rel is a *relative* choice-feasibility (v3.0b), not a calibrated execution probability. Yet EV uses (1 − f) as
  the probability that the pass is not executed, valued at V_feas at the passer. In the own half V_feas is about −0.2,
  so a chosen pass with f_rel 0.1 gets about −0.18 even when it was executed (review case 8).
- The gate passes, but the player decision score now mostly ranks how often a player attempts passes that the
  feasibility model rates as hard. This must be resolved before G4. Options:
  1. Calibrate the level of f as an execution probability. It cannot be learned from executed passes alone.
  2. Use f only as a feasibility weight in π and in the option set, not as a loss probability.
  3. Report D residualised on f_chosen.

**Code note.** `stage_v2report` reused the name `tag` inside the G2 loop, so v3 and its sensitivities wrote
`outputs/step5_ (info)_*.csv` instead of `step5_v3_*.csv`, and wrote the v3 section headers as "(info)". The loop
variable is renamed (`itag`) in v4. A v3 rerun now writes the correct file names; the v1–v3 numbers are unchanged.

**Rerun:** `python scripts/step5_gate.py --stage v4all` (build about 5 min, report about 4 min, cases about 1 min), then
`python scripts/step5_animate.py --version v4 --stage anim` (about 6 min).

# v5: feasibility as a calibrated execution probability P_exec (replaces f_rel in the EV)

## v5.0 Pre-registered criteria (written 19-10-2026, BEFORE any v5 number was computed)

Why v5 (v4.11 flaw): f_rel = f / max f is a relative choice-feasibility, not a probability, yet the v4 EV uses
(1 − f_rel) as P(not executed). D v4 correlates 0.80 (pass) / 0.75 (player) with the chosen f_rel, and a completed long
pass with f_rel 0.11 gets EV −0.175 (v4 review case 8). All v5 constants are in the `STEP5_V5_` block of `params.py`
(exported to `outputs/step5_v5_constants.csv`).

**1. Label (observable).** On executed passes (passes the step 5 options cover; the chosen option), "failed to execute"
= the pass was lost with time to loss ≤ t*, t* = the step 4 v3 A.2 learned immediate-failure time (GMM on log time to
loss, K by BIC, posterior 0.5). The A.2 definition is **re-derived with the same method and code** in `step5_feasibility.py
--stage v5`, and t*, K and n are reported next to the step 4 value (t* = 0.10 s, n = 96). Label y_exec = 1 − immediate.

**2. Candidate calibrations of P_exec (each fitted out of fold: the 5 step 3 match folds).** g = the v3 execution-geometry
index (same 7 features, no distance or value terms; bandwidths = the v3 learned h_p = h_l = 8 m, REGLA reuse).
- **M1 direct:** P_exec = σ(a + b·g), maximum likelihood on the label only (chosen options of executed passes).
- **M2 joint:** the v3 structural choice model with f = σ(a + b·g) as a real probability, fitted on the sum of the
  choice log-likelihood and the immediate-failure Bernoulli log-likelihood of the chosen option (each pass counted
  once in each term, no weights). P_exec = σ(a + b·g).
- **M3 calibration map:** z = logit of the v3 OOF structural f (the choice-model index a + b·g, OOF); P_exec =
  σ(c0 + c1·z), fitted in-fold on the label.
- **Selection (REGLA, declared now):** lowest OOF mean log-loss of y_exec (BCa match bootstrap). If the CI of the
  difference to the lowest includes 0, prefer the model whose OOF calibration slope is closer to 1, then the lower ECE.
  The chosen model is declared in v5.F before any EV is computed.
- **Support of g (censoring).** Only attempted passes have the label. The covered range = [q_lo, q_hi] of the chosen
  model's linear index among chosen options (q_lo = 0.01, q_hi = 0.99, REGLA). Options with the index outside it are
  flagged `g_supported = False`; their P_exec is the extrapolation of the fitted logistic form (REGLA), reported (share
  of options, share of best-EV options), and sensitivity (d) removes them from the option set (chosen kept).

**3. Double counting with step 3 p.** Step 3 p was fitted on attempted passes including the immediate failures.
Checks on executed passes (BCa): (i) mean OOF p of immediately-failed vs other passes; (ii) observed success / mean p on
passes that were executed (not immediate failures), vs on all attempted. **Rule (REGLA):** if the CI of the ratio (ii)
lies entirely above 1 (p under-predicts success given execution), p absorbs part of the immediate failures and is
replaced by p_ge = σ(d0 + d1·logit p), fitted out of fold on the executed (non-immediate) passes, so that
P(success) = P_exec·p_ge. Otherwise p_ge = p (declared no double counting).

**4. New EV.** EV = P_exec·p_ge·V_s + P_exec·(1 − p_ge)·V_loss_dest + (1 − P_exec)·V_feas, with every V of the step 4
final file (main V_success; variants (b) V_success_iii → EV_v2, V_success_v4, V_success_v4j; (c) zone as v4 with P_exec
in place of f). The rebuild formula is checked by reproducing the final file's v4 EV columns from f (max abs error <
1e-9, NUMERIC). π stays `p_avail_oof` renormalised (as v2–v4); f_rel is **not** used anywhere in v5.

**5. Validation (pre-registered pass rules).**
- **(f1)** OOF calibration of P_exec on executed passes by decile of predicted P(fail): table, ECE, calibration slope.
  Pass if the calibration-slope CI contains 1; the ECE is reported next to the ECE of the constant base-rate
  predictor, for scale, without a threshold.
- **(f2)** Mean P_exec of chosen options on completed passes ≥ 0.9 (REGLA); and v4 review case 8 (the completed long
  pass) no longer has EV ≤ −0.1: its v5 chosen EV, P_exec and D are reported.
- **(f3)** user-flagged infeasible best options (v2 cases 8, 10, 12, 13, 14; v3 cases 3, 5, 8, 9, 13): pass for a case
  if the v5 best-EV option (i) is not the v2 best option for the v2 cases, and (ii) has P_exec ≥ the learned low-feasibility
  threshold = 5th percentile of chosen-option OOF P_exec (the v3 rule, with P_exec). The v3 files carry no per-option
  user flag, so v3 cases are judged by (ii) only. Reported case by case, k/10 (expert check, not a test).
- **Gate** exactly as v4 (BCa, B, n_min, split, references; G3 amended, EPV-added not evaluable), main and the
  sensitivities (a) b4b-supported only, (b) V variants, (c) zone, (d) g-supported only.
- **Diagnostics vs v4:** correlation (Pearson and Spearman) of D with the chosen option's P_exec, per pass and per player
  (player mean D vs mean chosen P_exec, n_min as G2), next to v4's D vs f_rel (0.80 / 0.75); share of bottom-decile-D
  passes that were completed (v5 vs v4); D vs xPass / ball x / role as v4.
- **Review set:** the SAME 15 v4 cases (seed 20261021, `step5_v4_review_cases.csv`) re-rendered with v5 numbers,
  `outputs/step5_review_v5/review_page.md`.

<!-- V5 RESULTS BELOW ARE WRITTEN BY scripts/step5_gate.py --stage v5report -->

### v5.F Execution-probability calibration (`scripts/step5_feasibility.py --stage v5`; [MEASURED] from `outputs/step5_v5_feas_*.csv`; CIs BCa match bootstrap)

Label (A.2 re-derived):

| stat | value |
|---|---|
| K_bic | 3 |
| n_failed | 1647 |
| learnable | True |
| t_star | 0.10042294819647421 |
| n_imm | 96 |
| immediate failures among step 5 passes | 96 |
| immediate failures among fit passes | 93 |
| step 5 passes / fit passes | 15572 / 15401 |
| step 4 v3 A.2 reference | K 3, t* 0.10 s, n_imm 96 |

OOF comparison (P(fail) = 1 − P_exec on the chosen option of executed passes):

| model | oof_logloss | ll_lo | ll_hi | ECE | ECE_lo | ECE_hi | cal_slope | slope_lo | slope_hi | mean_pred_fail | obs_fail | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_direct | 0.03076 | 0.02482 | 0.03841 | 0.0007139 | 0.0005283 | 0.000622 | 0.9291 | 0.7971 | 1.07 | 0.006063 | 0.006039 | 15401 |
| M2_joint | 0.2033 | 0.1841 | 0.2219 | 0.1026 | 0.09578 | 0.1095 | 0.2347 | 0.1737 | 0.3039 | 0.1079 | 0.006039 | 15401 |
| M3_calmap | 0.03497 | 0.02811 | 0.04342 | 0.001816 | 0.001134 | 0.002106 | 0.9163 | 0.6831 | 1.186 | 0.006057 | 0.006039 | 15401 |
| base rate (constant, in-fold) | 0.037 | 0.02968 | 0.04603 | 0.001488 | 0.0007684 | 0.001935 | -3.959 | -6.47 | -1.814 | 0.006045 | 0.006039 | 15401 |

Difference of OOF log-loss to the lowest:

| model | logloss minus lowest | lo | hi | ties_lowest |
|---|---|---|---|---|
| M1_direct | 0 | 0 | 0 | True |
| M2_joint | 0.1725 | 0.1561 | 0.1913 | False |
| M3_calmap | 0.004213 | 0.002898 | 0.005787 | False |

**Chosen calibration (pre-registered rule): M1_direct.**

Per-fold parameters (standardised g; M2 beta per EPV unit):

| model | param | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|---|
| M1_direct | Kp | -0.451 | -0.578 | -0.516 | -0.359 | -0.485 |
| M1_direct | a | 5.23 | 5.35 | 5.47 | 5.18 | 5.26 |
| M1_direct | cos_in_x_one_touch | 0.513 | 0.459 | 0.637 | 0.568 | 0.555 |
| M1_direct | ground_x_Kl | -0.594 | -0.331 | -0.395 | -0.495 | -0.423 |
| M1_direct | lofted | -1.53 | -1.62 | -1.4 | -1.42 | -1.4 |
| M1_direct | lofted_x_Kl | -0.29 | -0.324 | -0.434 | -0.408 | -0.408 |
| M1_direct | lofted_x_Kp | 0.354 | 0.464 | 0.563 | 0.292 | 0.404 |
| M1_direct | v_along | 0.155 | 0.0427 | -0.0321 | 0.125 | 0.219 |
| M2_joint | Kp | 1.25 | 1.36 | 1.43 | 1.32 | 1.48 |
| M2_joint | a | 1.16 | 1.18 | 1.16 | 1.1 | 1.19 |
| M2_joint | beta_s | 38.7 | 39.1 | 39.1 | 39.9 | 40.6 |
| M2_joint | cos_in_x_one_touch | -0.574 | -0.57 | -0.558 | -0.521 | -0.52 |
| M2_joint | ground_x_Kl | -1.89 | -1.87 | -1.92 | -1.89 | -1.92 |
| M2_joint | lofted | -1.19 | -1.09 | -1.2 | -1.2 | -1.16 |
| M2_joint | lofted_x_Kl | -1.43 | -1.49 | -1.47 | -1.44 | -1.49 |
| M2_joint | lofted_x_Kp | 0.0331 | 0.00201 | 0.0308 | -0.000299 | 0.0379 |
| M2_joint | v_along | 2.35 | 2.32 | 2.34 | 2.36 | 2.36 |
| M3_calmap | c0 | 6.51 | 6.43 | 6.38 | 6.63 | 6.7 |
| M3_calmap | c1 (per logit v3 f) | 0.474 | 0.467 | 0.41 | 0.541 | 0.53 |

(f1) OOF calibration by decile of predicted P(fail), M1_direct (all models in `step5_v5_feas_calib.csv`):

| model | decile | n | mean_pred_fail | obs_fail | n_fail |
|---|---|---|---|---|---|
| M1_direct | 1 | 1540 | 0.0004181 | 0.0006494 | 1 |
| M1_direct | 2 | 1540 | 0.0006481 | 0.0006494 | 1 |
| M1_direct | 3 | 1541 | 0.0008337 | 0.001298 | 2 |
| M1_direct | 4 | 1539 | 0.001057 | 0.0013 | 2 |
| M1_direct | 5 | 1540 | 0.001356 | 0.001299 | 2 |
| M1_direct | 6 | 1541 | 0.001766 | 0.002596 | 4 |
| M1_direct | 7 | 1540 | 0.002443 | 0.003896 | 6 |
| M1_direct | 8 | 1539 | 0.003881 | 0.003249 | 5 |
| M1_direct | 9 | 1540 | 0.009515 | 0.00974 | 15 |
| M1_direct | 10 | 1541 | 0.03869 | 0.03569 | 55 |

- **(f1) PASS**: calibration slope 0.929 [0.797; 1.070] (rule: CI contains 1); ECE 0.00071 vs base rate 0.00149.


g support (censoring) of the chosen model:

| stat | value |
|---|---|
| chosen model | M1_direct |
| index q0.01 among chosen options (LEARNED) | 2.520833389181001 |
| index q0.99 among chosen options (LEARNED) | 8.461106795767712 |
| P_exec at q_lo / q_hi | 0.9256 / 0.9998 |
| index range all non-offside options min / max | 0.799 / 9.430 |
| P_exec quantiles q0.01/q0.05/q0.5 non-offside options | 0.9036/0.9487/0.9959 |
| share of non-offside options outside g support | 0.026708181745757762 |
| share outside, below q_lo | 0.02350824547892822 |
| share of chosen options outside g support | 0.02029283329052145 |
| LEARNED low-feasibility threshold q0.05 of chosen P_exec | 0.9713590513334969 |
| mean P_exec: chosen options | 0.9937569543332274 |
| mean P_exec: non-offside options | 0.9871169808111946 |
| treatment outside support | logistic extrapolation (REGLA), flagged g_supported=False; sensitivity (d) removes them |

Double counting with step 3 p (executed passes; BCa):

| stat | value | lo | hi |
|---|---|---|---|
| mean p: immediate failures | 0.4731 | 0.4411 | 0.5063 |
| mean p: other executed passes | 0.8454 | 0.8341 | 0.8586 |
| difference immediate - other | -0.3723 | -0.4049 | -0.3325 |
| observed / mean p: all attempted | 1 | 0.9917 | 1.005 |
| observed / mean p: executed (not immediate) | 1.004 | 0.996 | 1.009 |
| observed / mean p: immediate failures | 0 | 0 | 0 |
| rule triggered (p absorbs immediate failures) -> p_ge refitted | 0 |  |  |

EV rebuild check (v4 EV reproduced from f_rel; then rebuilt with P_exec):

| EV column | V_success column | max abs error reproducing v4 | pass |
|---|---|---|---|
| EV | V_success | 0 | True |
| EV_v2 | V_success_iii | 0 | True |
| EV_v4 | V_success_v4 | 0 | True |
| EV_v4j | V_success_v4j | 0 | True |

_Results generated 2026-10-19 22:27 by `scripts/step5_gate.py --stage v5report`. Every number below is [MEASURED] from `outputs/step5_v5_*.csv`. CIs: BCa (95%, B = 1000 match resamples + 20 jackknife)._

### v5.1 Descriptives

| variant | n passes with D | mean D | sd D | share D > 0 | mean Dpct | mean EV chosen | mean EV typical | mean max EV | share chosen = max EV | share chosen = typical (argmax pi) | verdict rate q0.05 | verdict rate q0.1 | verdict rate q0.2 | support v2 good share q0.05 | support v2 good share q0.1 | support v2 good share q0.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ev | 15572 | 0.001691 | 0.007248 | 0.5952 | 0.5517 | 0.01141 | 0.009721 | 0.02128 | 0.1485 | 0.4741 | 0.06576 | 0.1171 | 0.2192 | 0.05806 | 0.1091 | 0.2092 |
| ev_v2 | 15572 | 0.00179 | 0.007394 | 0.6005 | 0.5574 | 0.01162 | 0.009835 | 0.02208 | 0.148 | 0.4741 | 0.06467 | 0.1157 | 0.218 | 0.05824 | 0.1089 | 0.2085 |
| ev_v4 | 15572 | 0.001673 | 0.007249 | 0.5919 | 0.5503 | 0.01151 | 0.009835 | 0.02156 | 0.1473 | 0.4741 | 0.06634 | 0.1184 | 0.2201 | 0.05856 | 0.1093 | 0.2077 |
| ev_v4j | 15572 | 0.001682 | 0.007285 | 0.5907 | 0.5512 | 0.01149 | 0.009811 | 0.02159 | 0.1468 | 0.4741 | 0.06441 | 0.1196 | 0.2196 | 0.05837 | 0.1087 | 0.2082 |
| zone | 15572 | 0.001404 | 0.006213 | 0.6189 | 0.5417 | 0.01031 | 0.008903 | 0.0176 | 0.1892 | 0.4741 | 0.06634 | 0.1211 | 0.2172 | 0.05743 | 0.1094 | 0.2079 |

Support split shares (ahogado / yermo among verdicts) for every q × q_v:

| variant | q | q_v | verdicts | ahogado share | yermo share | mean tau | mean n_viable |
|---|---|---|---|---|---|---|---|
| ev | 0.05 | 0.05 | 1024 | 0.8057 | 0.1943 | 0.432 | 8.017 |
| ev | 0.05 | 0.1 | 1024 | 0.8174 | 0.1826 | 0.5642 | 6.818 |
| ev | 0.05 | 0.2 | 1024 | 0.8125 | 0.1875 | 0.7287 | 5.058 |
| ev | 0.1 | 0.05 | 1824 | 0.7697 | 0.2303 | 0.432 | 8.017 |
| ev | 0.1 | 0.1 | 1824 | 0.7763 | 0.2237 | 0.5642 | 6.818 |
| ev | 0.1 | 0.2 | 1824 | 0.7593 | 0.2407 | 0.7287 | 5.058 |
| ev | 0.2 | 0.05 | 3414 | 0.6916 | 0.3084 | 0.432 | 8.017 |
| ev | 0.2 | 0.1 | 3414 | 0.7074 | 0.2926 | 0.5642 | 6.818 |
| ev | 0.2 | 0.2 | 3414 | 0.6863 | 0.3137 | 0.7287 | 5.058 |
| ev_v2 | 0.05 | 0.05 | 1007 | 0.8073 | 0.1927 | 0.432 | 8.017 |
| ev_v2 | 0.05 | 0.1 | 1007 | 0.8183 | 0.1817 | 0.5642 | 6.818 |
| ev_v2 | 0.05 | 0.2 | 1007 | 0.8193 | 0.1807 | 0.7287 | 5.058 |
| ev_v2 | 0.1 | 0.05 | 1801 | 0.7535 | 0.2465 | 0.432 | 8.017 |
| ev_v2 | 0.1 | 0.1 | 1801 | 0.7679 | 0.2321 | 0.5642 | 6.818 |
| ev_v2 | 0.1 | 0.2 | 1801 | 0.7501 | 0.2499 | 0.7287 | 5.058 |
| ev_v2 | 0.2 | 0.05 | 3394 | 0.6939 | 0.3061 | 0.432 | 8.017 |
| ev_v2 | 0.2 | 0.1 | 3394 | 0.7001 | 0.2999 | 0.5642 | 6.818 |
| ev_v2 | 0.2 | 0.2 | 3394 | 0.6806 | 0.3194 | 0.7287 | 5.058 |
| ev_v4 | 0.05 | 0.05 | 1033 | 0.8112 | 0.1888 | 0.432 | 8.017 |
| ev_v4 | 0.05 | 0.1 | 1033 | 0.8277 | 0.1723 | 0.5642 | 6.818 |
| ev_v4 | 0.05 | 0.2 | 1033 | 0.819 | 0.181 | 0.7287 | 5.058 |
| ev_v4 | 0.1 | 0.05 | 1844 | 0.7722 | 0.2278 | 0.432 | 8.017 |
| ev_v4 | 0.1 | 0.1 | 1844 | 0.7809 | 0.2191 | 0.5642 | 6.818 |
| ev_v4 | 0.1 | 0.2 | 1844 | 0.7581 | 0.2419 | 0.7287 | 5.058 |
| ev_v4 | 0.2 | 0.05 | 3427 | 0.6948 | 0.3052 | 0.432 | 8.017 |
| ev_v4 | 0.2 | 0.1 | 3427 | 0.7067 | 0.2933 | 0.5642 | 6.818 |
| ev_v4 | 0.2 | 0.2 | 3427 | 0.6989 | 0.3011 | 0.7287 | 5.058 |
| ev_v4j | 0.05 | 0.05 | 1003 | 0.8076 | 0.1924 | 0.432 | 8.017 |
| ev_v4j | 0.05 | 0.1 | 1003 | 0.8225 | 0.1775 | 0.5642 | 6.818 |
| ev_v4j | 0.05 | 0.2 | 1003 | 0.8195 | 0.1805 | 0.7287 | 5.058 |
| ev_v4j | 0.1 | 0.05 | 1863 | 0.7703 | 0.2297 | 0.432 | 8.017 |
| ev_v4j | 0.1 | 0.1 | 1863 | 0.774 | 0.226 | 0.5642 | 6.818 |
| ev_v4j | 0.1 | 0.2 | 1863 | 0.7542 | 0.2458 | 0.7287 | 5.058 |
| ev_v4j | 0.2 | 0.05 | 3419 | 0.6973 | 0.3027 | 0.432 | 8.017 |
| ev_v4j | 0.2 | 0.1 | 3419 | 0.7081 | 0.2919 | 0.5642 | 6.818 |
| ev_v4j | 0.2 | 0.2 | 3419 | 0.6926 | 0.3074 | 0.7287 | 5.058 |
| zone | 0.05 | 0.05 | 1033 | 0.8248 | 0.1752 | 0.432 | 8.017 |
| zone | 0.05 | 0.1 | 1033 | 0.8654 | 0.1346 | 0.5642 | 6.818 |
| zone | 0.05 | 0.2 | 1033 | 0.8693 | 0.1307 | 0.7287 | 5.058 |
| zone | 0.1 | 0.05 | 1885 | 0.7894 | 0.2106 | 0.432 | 8.017 |
| zone | 0.1 | 0.1 | 1885 | 0.8122 | 0.1878 | 0.5642 | 6.818 |
| zone | 0.1 | 0.2 | 1885 | 0.8127 | 0.1873 | 0.7287 | 5.058 |
| zone | 0.2 | 0.05 | 3383 | 0.7215 | 0.2785 | 0.432 | 8.017 |
| zone | 0.2 | 0.1 | 3383 | 0.7496 | 0.2504 | 0.5642 | 6.818 |
| zone | 0.2 | 0.2 | 3383 | 0.7449 | 0.2551 | 0.7287 | 5.058 |

### v5.2 Gate results

| variant | criterion | value | lo | hi | pass |
|---|---|---|---|---|---|
| ev | G2 rel D | 0.5508 | 0.4493 | 0.7014 | True |
| ev | G2 rel support v2 q=0.1 | 0.7101 | 0.6205 | 0.8184 | True |
| ev | G1a rel(D) - R2_oof | 0.2025 | -0.07135 | 0.4509 | False |
| ev | G1b rel(D residualised on SC) | 0.3426 | 0.08334 | 0.639 | True |
| ev | G3 d [pass_epv_total] testable=True | 0.04998 | -0.1805 | 0.2558 | False |
| ev | G3 d [succ_minus_xpass] testable=True | 0.3709 | 0.3602 | 0.4506 | True |
| ev | G3 d [xpass] testable=True | 0.8734 | 0.8489 | 0.9659 | True |
| ev_v2 | G2 rel D | 0.5294 | 0.4102 | 0.7137 | True |
| ev_v2 | G2 rel support v2 q=0.1 | 0.7573 | 0.7422 | 0.821 | True |
| ev_v2 | G1a rel(D) - R2_oof | 0.1904 | -0.081 | 0.446 | False |
| ev_v2 | G1b rel(D residualised on SC) | 0.2695 | -0.05586 | 0.5931 | False |
| ev_v2 | G3 d [pass_epv_total] testable=True | 0.02581 | -0.2219 | 0.2149 | False |
| ev_v2 | G3 d [succ_minus_xpass] testable=True | 0.3666 | 0.3132 | 0.4853 | True |
| ev_v2 | G3 d [xpass] testable=True | 0.8717 | 0.8365 | 0.9825 | True |
| ev_v4 | G2 rel D | 0.5443 | 0.4467 | 0.7007 | True |
| ev_v4 | G2 rel support v2 q=0.1 | 0.7151 | 0.6091 | 0.8307 | True |
| ev_v4 | G1a rel(D) - R2_oof | 0.1967 | -0.07571 | 0.4313 | False |
| ev_v4 | G1b rel(D residualised on SC) | 0.3407 | 0.07305 | 0.6382 | True |
| ev_v4 | G3 d [pass_epv_total] testable=True | 0.0494 | -0.1777 | 0.2672 | False |
| ev_v4 | G3 d [succ_minus_xpass] testable=True | 0.3713 | 0.3616 | 0.4569 | True |
| ev_v4 | G3 d [xpass] testable=True | 0.8722 | 0.8432 | 0.982 | True |
| ev_v4j | G2 rel D | 0.5503 | 0.4537 | 0.7005 | True |
| ev_v4j | G2 rel support v2 q=0.1 | 0.7342 | 0.648 | 0.8318 | True |
| ev_v4j | G1a rel(D) - R2_oof | 0.1988 | -0.08541 | 0.4384 | False |
| ev_v4j | G1b rel(D residualised on SC) | 0.3444 | 0.09336 | 0.6393 | True |
| ev_v4j | G3 d [pass_epv_total] testable=True | 0.04791 | -0.1761 | 0.2657 | False |
| ev_v4j | G3 d [succ_minus_xpass] testable=True | 0.3783 | 0.3695 | 0.4564 | True |
| ev_v4j | G3 d [xpass] testable=True | 0.8738 | 0.8395 | 0.9766 | True |
| zone | G2 rel D | 0.5764 | 0.4673 | 0.7278 | True |
| zone | G2 rel support v2 q=0.1 | 0.6935 | 0.6092 | 0.7999 | True |
| zone | G1a rel(D) - R2_oof | 0.2728 | -0.03382 | 0.5215 | False |
| zone | G1b rel(D residualised on SC) | 0.3703 | 0.1387 | 0.6004 | True |
| zone | G3 d [pass_epv_total] testable=True | 0.04374 | -0.1776 | 0.2582 | False |
| zone | G3 d [succ_minus_xpass] testable=True | 0.3452 | 0.3457 | 0.4295 | True |
| zone | G3 d [xpass] testable=True | 0.9335 | 0.9255 | 1.026 | True |

Informational rows (G1 R², G3 components and power, v1 scores):

| variant | criterion | value | lo | hi | pass |
|---|---|---|---|---|---|
| ev | G2 rel Dpct (info) | 0.5562 | 0.3974 | 0.7442 | True |
| ev | G1 R2_oof(D ~ SC aggregates) (info) | 0.3483 | 0.2798 | 0.5096 |  |
| ev | G3 info: rho_ours split-half | 0.348 | 0.2601 | 0.4995 |  |
| ev | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| ev | G3 info: rho_cross [pass_epv_total] | 0.2015 | 0.1333 | 0.3557 |  |
| ev | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2514 | 0.1756 | 0.3514 |  |
| ev | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.2305 |  |  |  |
| ev | G3 info: rho_ours split-half | 0.348 | 0.2601 | 0.4995 |  |
| ev | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| ev | G3 info: rho_cross [succ_minus_xpass] | -0.04579 | -0.1791 | 0.03894 |  |
| ev | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3251 | 0.316 | 0.4021 |  |
| ev | G3 info: min detectable d (est - lo) [succ_minus_xpass] | 0.01068 |  |  |  |
| ev | G3 info: rho_ours split-half | 0.348 | 0.2601 | 0.4995 |  |
| ev | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| ev | G3 info: rho_cross [xpass] | -0.3721 | -0.4337 | -0.3522 |  |
| ev | G3 info: ceiling = max attainable d [xpass] | 0.5013 | 0.4827 | 0.578 |  |
| ev | G3 info: min detectable d (est - lo) [xpass] | 0.02451 |  |  |  |
| ev_v2 | G2 rel Dpct (info) | 0.5393 | 0.4132 | 0.7513 | True |
| ev_v2 | G1 R2_oof(D ~ SC aggregates) (info) | 0.3391 | 0.2466 | 0.5195 |  |
| ev_v2 | G3 info: rho_ours split-half | 0.34 | 0.2453 | 0.5158 |  |
| ev_v2 | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| ev_v2 | G3 info: rho_cross [pass_epv_total] | 0.2227 | 0.1912 | 0.3574 |  |
| ev_v2 | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2485 | 0.1796 | 0.3483 |  |
| ev_v2 | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.2477 |  |  |  |
| ev_v2 | G3 info: rho_ours split-half | 0.34 | 0.2453 | 0.5158 |  |
| ev_v2 | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| ev_v2 | G3 info: rho_cross [succ_minus_xpass] | -0.04529 | -0.1846 | 0.07065 |  |
| ev_v2 | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3213 | 0.3124 | 0.4223 |  |
| ev_v2 | G3 info: min detectable d (est - lo) [succ_minus_xpass] | 0.05341 |  |  |  |
| ev_v2 | G3 info: rho_ours split-half | 0.34 | 0.2453 | 0.5158 |  |
| ev_v2 | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| ev_v2 | G3 info: rho_cross [xpass] | -0.3762 | -0.4381 | -0.3618 |  |
| ev_v2 | G3 info: ceiling = max attainable d [xpass] | 0.4955 | 0.4643 | 0.594 |  |
| ev_v2 | G3 info: min detectable d (est - lo) [xpass] | 0.03517 |  |  |  |
| ev_v4 | G2 rel Dpct (info) | 0.5522 | 0.391 | 0.737 | True |
| ev_v4 | G1 R2_oof(D ~ SC aggregates) (info) | 0.3476 | 0.2709 | 0.512 |  |
| ev_v4 | G3 info: rho_ours split-half | 0.3418 | 0.2503 | 0.5111 |  |
| ev_v4 | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| ev_v4 | G3 info: rho_cross [pass_epv_total] | 0.1998 | 0.1361 | 0.3537 |  |
| ev_v4 | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2492 | 0.1657 | 0.355 |  |
| ev_v4 | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.2271 |  |  |  |
| ev_v4 | G3 info: rho_ours split-half | 0.3418 | 0.2503 | 0.5111 |  |
| ev_v4 | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| ev_v4 | G3 info: rho_cross [succ_minus_xpass] | -0.04911 | -0.1822 | 0.0473 |  |
| ev_v4 | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3222 | 0.3091 | 0.3983 |  |
| ev_v4 | G3 info: min detectable d (est - lo) [succ_minus_xpass] | 0.009656 |  |  |  |
| ev_v4 | G3 info: rho_ours split-half | 0.3418 | 0.2503 | 0.5111 |  |
| ev_v4 | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| ev_v4 | G3 info: rho_cross [xpass] | -0.3754 | -0.4504 | -0.3542 |  |
| ev_v4 | G3 info: ceiling = max attainable d [xpass] | 0.4968 | 0.4695 | 0.5827 |  |
| ev_v4 | G3 info: min detectable d (est - lo) [xpass] | 0.02902 |  |  |  |
| ev_v4j | G2 rel Dpct (info) | 0.5604 | 0.3872 | 0.7307 | True |
| ev_v4j | G1 R2_oof(D ~ SC aggregates) (info) | 0.3516 | 0.2788 | 0.5064 |  |
| ev_v4j | G3 info: rho_ours split-half | 0.3473 | 0.2573 | 0.5122 |  |
| ev_v4j | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| ev_v4j | G3 info: rho_cross [pass_epv_total] | 0.2033 | 0.1462 | 0.3522 |  |
| ev_v4j | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2512 | 0.169 | 0.3583 |  |
| ev_v4j | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.224 |  |  |  |
| ev_v4j | G3 info: rho_ours split-half | 0.3473 | 0.2573 | 0.5122 |  |
| ev_v4j | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| ev_v4j | G3 info: rho_cross [succ_minus_xpass] | -0.0536 | -0.1852 | 0.03669 |  |
| ev_v4j | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3247 | 0.3137 | 0.4027 |  |
| ev_v4j | G3 info: min detectable d (est - lo) [succ_minus_xpass] | 0.008883 |  |  |  |
| ev_v4j | G3 info: rho_ours split-half | 0.3473 | 0.2573 | 0.5122 |  |
| ev_v4j | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| ev_v4j | G3 info: rho_cross [xpass] | -0.373 | -0.4455 | -0.348 |  |
| ev_v4j | G3 info: ceiling = max attainable d [xpass] | 0.5008 | 0.4784 | 0.5793 |  |
| ev_v4j | G3 info: min detectable d (est - lo) [xpass] | 0.03434 |  |  |  |
| zone | G2 rel Dpct (info) | 0.6012 | 0.4818 | 0.7838 | True |
| zone | G2 rel v1 pct (info) | 0.8319 | 0.8053 | 0.8817 | True |
| zone | G2 rel support v1 q=0.1 (info) | 0.9752 | 0.9763 | 0.9785 | True |
| zone | G1 R2_oof(D ~ SC aggregates) (info) | 0.3037 | 0.2445 | 0.4538 |  |
| zone | G3 info: rho_ours split-half | 0.4302 | 0.3546 | 0.5902 |  |
| zone | G3 info: rho_SC split-half [pass_epv_total] | 0.1817 | 0.06163 | 0.3786 |  |
| zone | G3 info: rho_cross [pass_epv_total] | 0.2358 | 0.1874 | 0.3563 |  |
| zone | G3 info: ceiling = max attainable d [pass_epv_total] | 0.2796 | 0.2303 | 0.3589 |  |
| zone | G3 info: min detectable d (est - lo) [pass_epv_total] | 0.2214 |  |  |  |
| zone | G3 info: rho_ours split-half | 0.4302 | 0.3546 | 0.5902 |  |
| zone | G3 info: rho_SC split-half [succ_minus_xpass] | 0.3037 | 0.2574 | 0.4783 |  |
| zone | G3 info: rho_cross [succ_minus_xpass] | 0.01627 | -0.1365 | 0.1372 |  |
| zone | G3 info: ceiling = max attainable d [succ_minus_xpass] | 0.3615 | 0.368 | 0.4603 |  |
| zone | G3 info: min detectable d (est - lo) [succ_minus_xpass] | -0.0004693 |  |  |  |
| zone | G3 info: rho_ours split-half | 0.4302 | 0.3546 | 0.5902 |  |
| zone | G3 info: rho_SC split-half [xpass] | 0.7221 | 0.7141 | 0.7873 |  |
| zone | G3 info: rho_cross [xpass] | -0.3761 | -0.4381 | -0.3637 |  |
| zone | G3 info: ceiling = max attainable d [xpass] | 0.5574 | 0.5493 | 0.6312 |  |
| zone | G3 info: min detectable d (est - lo) [xpass] | 0.007979 |  |  |  |

### v5.3 Reliability, main split and main n_min (all splits and n_min in `step5_v5_reliability.csv`)

| variant | output | nmin | n_players | rel_SB | lo | hi | pass |
|---|---|---|---|---|---|---|---|
| ev | D | 21 | 111 | 0.5508 | 0.4493 | 0.7014 | True |
| ev | Dpct | 21 | 111 | 0.5562 | 0.3974 | 0.7442 | True |
| ev | support v2 q=0.05 | 256 | 101 | 0.6239 | 0.4518 | 0.774 | True |
| ev | support v2 q=0.1 | 256 | 101 | 0.7101 | 0.6205 | 0.8184 | True |
| ev | support v2 q=0.2 | 256 | 101 | 0.7322 | 0.6632 | 0.8263 | True |
| ev_v2 | D | 21 | 111 | 0.5294 | 0.4102 | 0.7137 | True |
| ev_v2 | Dpct | 21 | 111 | 0.5393 | 0.4132 | 0.7513 | True |
| ev_v2 | support v2 q=0.05 | 256 | 101 | 0.6623 | 0.5034 | 0.7801 | True |
| ev_v2 | support v2 q=0.1 | 256 | 101 | 0.7573 | 0.7422 | 0.821 | True |
| ev_v2 | support v2 q=0.2 | 256 | 101 | 0.7651 | 0.6928 | 0.8656 | True |
| ev_v4 | D | 21 | 111 | 0.5443 | 0.4467 | 0.7007 | True |
| ev_v4 | Dpct | 21 | 111 | 0.5522 | 0.391 | 0.737 | True |
| ev_v4 | support v2 q=0.05 | 256 | 101 | 0.6404 | 0.4848 | 0.7992 | True |
| ev_v4 | support v2 q=0.1 | 256 | 101 | 0.7151 | 0.6091 | 0.8307 | True |
| ev_v4 | support v2 q=0.2 | 256 | 101 | 0.7558 | 0.6901 | 0.8396 | True |
| ev_v4j | D | 21 | 111 | 0.5503 | 0.4537 | 0.7005 | True |
| ev_v4j | Dpct | 21 | 111 | 0.5604 | 0.3872 | 0.7307 | True |
| ev_v4j | support v2 q=0.05 | 256 | 101 | 0.6859 | 0.5961 | 0.8147 | True |
| ev_v4j | support v2 q=0.1 | 256 | 101 | 0.7342 | 0.648 | 0.8318 | True |
| ev_v4j | support v2 q=0.2 | 256 | 101 | 0.7797 | 0.7325 | 0.8646 | True |
| zone | D | 21 | 111 | 0.5764 | 0.4673 | 0.7278 | True |
| zone | Dpct | 21 | 111 | 0.6012 | 0.4818 | 0.7838 | True |
| zone | v1 pct | 21 | 111 | 0.8319 | 0.8053 | 0.8817 | True |
| zone | support v2 q=0.05 | 256 | 101 | 0.555 | 0.36 | 0.7376 | True |
| zone | support v2 q=0.1 | 256 | 101 | 0.6935 | 0.6092 | 0.7999 | True |
| zone | support v2 q=0.2 | 256 | 101 | 0.7307 | 0.6931 | 0.8068 | True |
| zone | support v1 q=0.1 | 256 | 106 | 0.9752 | 0.9763 | 0.9785 | True |

### v5.4 Diagnostics: style / role / position, v5 vs v1

| variant | output | stat | value | lo | hi |
|---|---|---|---|---|---|
| ev | D | spearman vs player mean xpass | -0.5855 | -0.6847 | -0.5496 |
| ev | D | spearman vs player mean ball_x_ctx | 0.3267 | 0.2863 | 0.4457 |
| ev | D | spearman vs player mean possession_epv_for_start | 0.3385 | 0.306 | 0.4686 |
| ev | D | spearman vs player mean pass_epv_total | 0.3223 | 0.1983 | 0.5142 |
| ev | D | adjusted R2 on position group (role) | 0.1913 | 0.1094 | 0.4048 |
| ev | Dpct | spearman vs player mean xpass | -0.3271 | -0.4322 | -0.2227 |
| ev | Dpct | spearman vs player mean ball_x_ctx | 0.125 | 0.0443 | 0.375 |
| ev | Dpct | spearman vs player mean possession_epv_for_start | 0.1142 | 0.01949 | 0.3244 |
| ev | Dpct | spearman vs player mean pass_epv_total | 0.3308 | 0.242 | 0.4934 |
| ev | Dpct | adjusted R2 on position group (role) | -0.007805 | -0.0456 | 0.06903 |
| ev | D | rel residualised on ball_x_ctx | 0.4771 | 0.2691 | 0.6706 |
| ev | D | rel residualised on ball_x_ctx+dist_chosen | 0.4968 | 0.3502 | 0.707 |
| ev | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.3595 | 0.05366 | 0.6411 |
| ev | Dpct | rel residualised on ball_x_ctx | 0.5498 | 0.3815 | 0.7462 |
| ev | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.5552 | 0.4088 | 0.745 |
| ev | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.541 | 0.443 | 0.7333 |
| ev | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.249 | 0.1488 | 0.4792 |
| ev | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.0294 | -0.283 | 0.2358 |
| ev | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.2338 | 0.1261 | 0.4505 |
| ev | support v2 q=0.1 | rel residualised on x | 0.7041 | 0.6036 | 0.8234 |
| ev | support v2 q=0.1 | rel residualised on x+dist | 0.6607 | 0.5199 | 0.8005 |
| ev | D | spearman vs support v2 (players in both units) | 0.03073 | -0.1822 | 0.3256 |
| ev_v2 | D | spearman vs player mean xpass | -0.5821 | -0.6916 | -0.5464 |
| ev_v2 | D | spearman vs player mean ball_x_ctx | 0.3154 | 0.282 | 0.4464 |
| ev_v2 | D | spearman vs player mean possession_epv_for_start | 0.3273 | 0.2988 | 0.4713 |
| ev_v2 | D | spearman vs player mean pass_epv_total | 0.3268 | 0.2376 | 0.4989 |
| ev_v2 | D | adjusted R2 on position group (role) | 0.1575 | 0.07675 | 0.3575 |
| ev_v2 | Dpct | spearman vs player mean xpass | -0.2786 | -0.3665 | -0.1427 |
| ev_v2 | Dpct | spearman vs player mean ball_x_ctx | 0.06373 | -0.01781 | 0.2438 |
| ev_v2 | Dpct | spearman vs player mean possession_epv_for_start | 0.04774 | -0.04494 | 0.2522 |
| ev_v2 | Dpct | spearman vs player mean pass_epv_total | 0.2892 | 0.1491 | 0.463 |
| ev_v2 | Dpct | adjusted R2 on position group (role) | -0.01789 | -0.04625 | 0.04884 |
| ev_v2 | D | rel residualised on ball_x_ctx | 0.4642 | 0.2535 | 0.6851 |
| ev_v2 | D | rel residualised on ball_x_ctx+dist_chosen | 0.4781 | 0.2965 | 0.7268 |
| ev_v2 | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.3315 | 0.01865 | 0.6297 |
| ev_v2 | Dpct | rel residualised on ball_x_ctx | 0.5368 | 0.4184 | 0.7511 |
| ev_v2 | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.539 | 0.4311 | 0.7471 |
| ev_v2 | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5248 | 0.4505 | 0.6895 |
| ev_v2 | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.1203 | -0.05153 | 0.3475 |
| ev_v2 | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | 0.2134 | 0.08376 | 0.4363 |
| ev_v2 | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.09492 | -0.07121 | 0.3088 |
| ev_v2 | support v2 q=0.1 | rel residualised on x | 0.7516 | 0.7232 | 0.8221 |
| ev_v2 | support v2 q=0.1 | rel residualised on x+dist | 0.7326 | 0.6985 | 0.8181 |
| ev_v2 | D | spearman vs support v2 (players in both units) | -0.1007 | -0.333 | 0.09522 |
| ev_v4 | D | spearman vs player mean xpass | -0.5951 | -0.6921 | -0.5629 |
| ev_v4 | D | spearman vs player mean ball_x_ctx | 0.3351 | 0.3106 | 0.4492 |
| ev_v4 | D | spearman vs player mean possession_epv_for_start | 0.3431 | 0.3158 | 0.4719 |
| ev_v4 | D | spearman vs player mean pass_epv_total | 0.3142 | 0.191 | 0.5007 |
| ev_v4 | D | adjusted R2 on position group (role) | 0.1927 | 0.1052 | 0.4069 |
| ev_v4 | Dpct | spearman vs player mean xpass | -0.3388 | -0.4325 | -0.2286 |
| ev_v4 | Dpct | spearman vs player mean ball_x_ctx | 0.1093 | 9.478e-05 | 0.3339 |
| ev_v4 | Dpct | spearman vs player mean possession_epv_for_start | 0.09724 | -0.02485 | 0.3057 |
| ev_v4 | Dpct | spearman vs player mean pass_epv_total | 0.3152 | 0.1907 | 0.4775 |
| ev_v4 | Dpct | adjusted R2 on position group (role) | -0.0104 | -0.04588 | 0.05473 |
| ev_v4 | D | rel residualised on ball_x_ctx | 0.4719 | 0.2562 | 0.664 |
| ev_v4 | D | rel residualised on ball_x_ctx+dist_chosen | 0.4918 | 0.3271 | 0.6878 |
| ev_v4 | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.3574 | 0.0292 | 0.6333 |
| ev_v4 | Dpct | rel residualised on ball_x_ctx | 0.5468 | 0.3845 | 0.7343 |
| ev_v4 | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.5507 | 0.4143 | 0.7517 |
| ev_v4 | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5551 | 0.4783 | 0.715 |
| ev_v4 | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.1981 | 0.0548 | 0.476 |
| ev_v4 | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.05457 | -0.3202 | 0.1654 |
| ev_v4 | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.1958 | 0.05784 | 0.4433 |
| ev_v4 | support v2 q=0.1 | rel residualised on x | 0.707 | 0.5866 | 0.8347 |
| ev_v4 | support v2 q=0.1 | rel residualised on x+dist | 0.6691 | 0.5007 | 0.8069 |
| ev_v4 | D | spearman vs support v2 (players in both units) | -0.03505 | -0.2528 | 0.272 |
| ev_v4j | D | spearman vs player mean xpass | -0.5899 | -0.6889 | -0.5532 |
| ev_v4j | D | spearman vs player mean ball_x_ctx | 0.3236 | 0.2934 | 0.4466 |
| ev_v4j | D | spearman vs player mean possession_epv_for_start | 0.3329 | 0.2978 | 0.4695 |
| ev_v4j | D | spearman vs player mean pass_epv_total | 0.3053 | 0.1777 | 0.4941 |
| ev_v4j | D | adjusted R2 on position group (role) | 0.1923 | 0.1017 | 0.4122 |
| ev_v4j | Dpct | spearman vs player mean xpass | -0.3325 | -0.4302 | -0.2244 |
| ev_v4j | Dpct | spearman vs player mean ball_x_ctx | 0.1012 | 0.006963 | 0.3321 |
| ev_v4j | Dpct | spearman vs player mean possession_epv_for_start | 0.09366 | -0.01608 | 0.3145 |
| ev_v4j | Dpct | spearman vs player mean pass_epv_total | 0.3068 | 0.1822 | 0.467 |
| ev_v4j | Dpct | adjusted R2 on position group (role) | -0.005109 | -0.04367 | 0.06769 |
| ev_v4j | D | rel residualised on ball_x_ctx | 0.4811 | 0.2844 | 0.669 |
| ev_v4j | D | rel residualised on ball_x_ctx+dist_chosen | 0.4993 | 0.3433 | 0.6993 |
| ev_v4j | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.362 | 0.03622 | 0.6326 |
| ev_v4j | Dpct | rel residualised on ball_x_ctx | 0.555 | 0.3687 | 0.7208 |
| ev_v4j | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.5615 | 0.414 | 0.7478 |
| ev_v4j | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5523 | 0.4396 | 0.7438 |
| ev_v4j | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.2231 | 0.09366 | 0.4685 |
| ev_v4j | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.0837 | -0.3578 | 0.131 |
| ev_v4j | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.2117 | 0.08373 | 0.4498 |
| ev_v4j | support v2 q=0.1 | rel residualised on x | 0.727 | 0.6308 | 0.848 |
| ev_v4j | support v2 q=0.1 | rel residualised on x+dist | 0.6868 | 0.5663 | 0.8364 |
| ev_v4j | D | spearman vs support v2 (players in both units) | 0.03629 | -0.1833 | 0.3435 |
| zone | D | spearman vs player mean xpass | -0.5498 | -0.6423 | -0.5054 |
| zone | D | spearman vs player mean ball_x_ctx | 0.4231 | 0.4007 | 0.5114 |
| zone | D | spearman vs player mean possession_epv_for_start | 0.4396 | 0.4178 | 0.5442 |
| zone | D | spearman vs player mean pass_epv_total | 0.3597 | 0.2719 | 0.5335 |
| zone | D | adjusted R2 on position group (role) | 0.183 | 0.1093 | 0.3322 |
| zone | Dpct | spearman vs player mean xpass | -0.3926 | -0.519 | -0.295 |
| zone | Dpct | spearman vs player mean ball_x_ctx | 0.3297 | 0.2653 | 0.4703 |
| zone | Dpct | spearman vs player mean possession_epv_for_start | 0.3276 | 0.2605 | 0.4657 |
| zone | Dpct | spearman vs player mean pass_epv_total | 0.4025 | 0.349 | 0.5062 |
| zone | Dpct | adjusted R2 on position group (role) | 0.06121 | -0.01072 | 0.1669 |
| zone | v1 pct | spearman vs player mean xpass | -0.7412 | -0.8076 | -0.7171 |
| zone | v1 pct | spearman vs player mean ball_x_ctx | 0.729 | 0.6864 | 0.8185 |
| zone | v1 pct | spearman vs player mean possession_epv_for_start | 0.7448 | 0.7026 | 0.8374 |
| zone | v1 pct | spearman vs player mean pass_epv_total | 0.3018 | 0.2348 | 0.4487 |
| zone | v1 pct | adjusted R2 on position group (role) | 0.4995 | 0.4411 | 0.6382 |
| zone | D | rel residualised on ball_x_ctx | 0.4657 | 0.2494 | 0.682 |
| zone | D | rel residualised on ball_x_ctx+dist_chosen | 0.4834 | 0.2888 | 0.6898 |
| zone | D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.3878 | 0.08932 | 0.6346 |
| zone | Dpct | rel residualised on ball_x_ctx | 0.5507 | 0.3784 | 0.7653 |
| zone | Dpct | rel residualised on ball_x_ctx+dist_chosen | 0.5483 | 0.3802 | 0.7613 |
| zone | Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5543 | 0.4565 | 0.7281 |
| zone | v1 pct | rel residualised on ball_x_ctx | 0.6116 | 0.4055 | 0.7607 |
| zone | v1 pct | rel residualised on ball_x_ctx+dist_chosen | 0.5975 | 0.379 | 0.7381 |
| zone | v1 pct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.5043 | 0.2655 | 0.6493 |
| zone | support v2 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.09084 | -0.06366 | 0.3069 |
| zone | support v2 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.04721 | -0.3097 | 0.139 |
| zone | support v2 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.09573 | -0.05597 | 0.2748 |
| zone | support v2 q=0.1 | rel residualised on x | 0.696 | 0.5932 | 0.8147 |
| zone | support v2 q=0.1 | rel residualised on x+dist | 0.6969 | 0.5936 | 0.8187 |
| zone | support v1 q=0.1 | spearman vs player mean option x (off-ball unit) | 0.8955 | 0.8592 | 0.9299 |
| zone | support v1 q=0.1 | spearman vs player mean option possession_epv_for_start (off-ball unit) | -0.3191 | -0.5576 | -0.1786 |
| zone | support v1 q=0.1 | spearman vs mean possession_epv_for_start of own passes (v1 def) | 0.8939 | 0.8692 | 0.9241 |
| zone | support v1 q=0.1 | rel residualised on x | 0.8714 | 0.8732 | 0.9085 |
| zone | support v1 q=0.1 | rel residualised on x+dist | 0.8715 | 0.869 | 0.9106 |
| zone | D | spearman vs support v2 (players in both units) | 0.05656 | -0.08794 | 0.2774 |

### v5.5 Pass level (execution descriptive; D and v1 percentile vs xPass)

| variant | n | mean | sd | q0.01 | q0.05 | q0.25 | q0.5 | q0.75 | q0.95 | q0.99 | mean | successful | mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ev | 15522 | 0.001726 | 0.01707 | -0.04504 | -0.02099 | -0.0003354 | 0.001204 | 0.003648 | 0.01986 | 0.0664 | 0.004439 | -0.0129 |
| ev_v2 | 15522 | 0.001514 | 0.01702 | -0.04575 | -0.02088 | -0.0001482 | 0.0008702 | 0.003184 | 0.01946 | 0.06528 | 0.004243 | -0.01319 |
| ev_v4 | 15522 | 0.00163 | 0.01702 | -0.04605 | -0.02127 | -0.0003191 | 0.001184 | 0.003547 | 0.01939 | 0.06523 | 0.004376 | -0.01317 |
| ev_v4j | 15522 | 0.001646 | 0.01705 | -0.04607 | -0.02133 | -0.000279 | 0.001215 | 0.003561 | 0.01945 | 0.06532 | 0.004405 | -0.01323 |
| zone | 15522 | 0.001718 | 0.01537 | -0.04227 | -0.01992 | 0.0001498 | 0.001097 | 0.003399 | 0.01876 | 0.05876 | 0.004154 | -0.01141 |


| variant | output | vs | spearman | lo | hi | n |
|---|---|---|---|---|---|---|
| ev | execution | pass_epv_total | 0.3982 | 0.3727 | 0.4243 | 14558 |
| ev | execution | xpass | -0.08327 | -0.1116 | -0.05736 | 14686 |
| ev | D | xpass | -0.4107 | -0.4264 | -0.3977 | 14730 |
| ev | D | pass_epv_total | 0.187 | 0.1671 | 0.2022 | 14594 |
| ev | Dpct | xpass | -0.3476 | -0.3647 | -0.3331 | 14730 |
| ev_v2 | execution | pass_epv_total | 0.4245 | 0.3968 | 0.4528 | 14558 |
| ev_v2 | execution | xpass | -0.1328 | -0.1631 | -0.1076 | 14686 |
| ev_v2 | D | xpass | -0.4204 | -0.4391 | -0.4061 | 14730 |
| ev_v2 | D | pass_epv_total | 0.1855 | 0.1663 | 0.2005 | 14594 |
| ev_v2 | Dpct | xpass | -0.3631 | -0.384 | -0.345 | 14730 |
| ev_v4 | execution | pass_epv_total | 0.3999 | 0.3734 | 0.4269 | 14558 |
| ev_v4 | execution | xpass | -0.08223 | -0.1106 | -0.0555 | 14686 |
| ev_v4 | D | xpass | -0.4248 | -0.4403 | -0.4127 | 14730 |
| ev_v4 | D | pass_epv_total | 0.1869 | 0.1675 | 0.2033 | 14594 |
| ev_v4 | Dpct | xpass | -0.3673 | -0.3863 | -0.351 | 14730 |
| ev_v4j | execution | pass_epv_total | 0.4004 | 0.3739 | 0.4274 | 14558 |
| ev_v4j | execution | xpass | -0.08315 | -0.1126 | -0.05689 | 14686 |
| ev_v4j | D | xpass | -0.4238 | -0.4398 | -0.4117 | 14730 |
| ev_v4j | D | pass_epv_total | 0.1862 | 0.1667 | 0.203 | 14594 |
| ev_v4j | Dpct | xpass | -0.3667 | -0.3854 | -0.3485 | 14730 |
| zone | execution | pass_epv_total | 0.4319 | 0.4054 | 0.4585 | 14558 |
| zone | execution | xpass | -0.1874 | -0.2126 | -0.1556 | 14686 |
| zone | D | xpass | -0.3107 | -0.3367 | -0.2891 | 14730 |
| zone | D | pass_epv_total | 0.1958 | 0.1748 | 0.2096 | 14594 |
| zone | Dpct | xpass | -0.2592 | -0.2834 | -0.239 | 14730 |
| zone | v1 pct | xpass | -0.4851 | -0.5069 | -0.4607 | 14730 |

### v5.6 Verdict per the pre-registered v2 rule

- **ev**: G1 FAIL; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**
- **ev_v2**: G1 FAIL; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**
- **ev_v4**: G1 FAIL; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**
- **ev_v4j**: G1 FAIL; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**
- **zone**: G1 FAIL; G2 decision D PASS, support v2 PASS; G3 FAIL (testable references: pass_epv_total, succ_minus_xpass, xpass) -> **REORIENT**


_v5report runtime 171 s._


### v5.7 Gate per version and verdict (v4 rule: G3 amended, EPV-added not evaluable; P = pass, F = fail, n/e = not evaluable)

| version | G1a rel(D) - R2_oof | G1b rel(D residualised on SC) | G2 rel D | G2 rel Dpct (info) | G2 rel support v2 q=0.1 | G3 d [pass_epv_total] | G3 d [succ_minus_xpass] | G3 d [xpass] | verdict (v4 rule, G3 amended) | verdict (v2 rule, info) |
|---|---|---|---|---|---|---|---|---|---|---|
| main: EV (P_exec, V_success v3) | 0.202 [-0.071; 0.451] F | 0.343 [0.083; 0.639] P | 0.551 [0.449; 0.701] P | 0.556 [0.397; 0.744] P | 0.710 [0.621; 0.818] P | 0.050 [-0.181; 0.256] n/e (no power) | 0.371 [0.360; 0.451] P | 0.873 [0.849; 0.966] P | REORIENT | REORIENT |
| (b) EV_v2 | 0.190 [-0.081; 0.446] F | 0.269 [-0.056; 0.593] F | 0.529 [0.410; 0.714] P | 0.539 [0.413; 0.751] P | 0.757 [0.742; 0.821] P | 0.026 [-0.222; 0.215] n/e (no power) | 0.367 [0.313; 0.485] P | 0.872 [0.837; 0.982] P | REORIENT | REORIENT |
| (b) EV_v4 | 0.197 [-0.076; 0.431] F | 0.341 [0.073; 0.638] P | 0.544 [0.447; 0.701] P | 0.552 [0.391; 0.737] P | 0.715 [0.609; 0.831] P | 0.049 [-0.178; 0.267] n/e (no power) | 0.371 [0.362; 0.457] P | 0.872 [0.843; 0.982] P | REORIENT | REORIENT |
| (b) EV_v4j | 0.199 [-0.085; 0.438] F | 0.344 [0.093; 0.639] P | 0.550 [0.454; 0.701] P | 0.560 [0.387; 0.731] P | 0.734 [0.648; 0.832] P | 0.048 [-0.176; 0.266] n/e (no power) | 0.378 [0.369; 0.456] P | 0.874 [0.839; 0.977] P | REORIENT | REORIENT |
| (c) zone V | 0.273 [-0.034; 0.521] F | 0.370 [0.139; 0.600] P | 0.576 [0.467; 0.728] P | 0.601 [0.482; 0.784] P | 0.693 [0.609; 0.800] P | 0.044 [-0.178; 0.258] n/e (no power) | 0.345 [0.346; 0.429] P | 0.933 [0.926; 1.026] P | REORIENT | REORIENT |
| (a) b4b-supported options only | 0.273 [0.079; 0.524] P | 0.443 [0.312; 0.673] P | 0.596 [0.537; 0.725] P | 0.554 [0.410; 0.728] P | 0.727 [0.658; 0.820] P | 0.082 [-0.127; 0.300] n/e (no power) | 0.378 [0.385; 0.448] P | 0.888 [0.873; 0.969] P | CONTINUE (pending G4 review) | REORIENT |
| (d) g-supported options only | 0.195 [-0.072; 0.427] F | 0.328 [0.056; 0.613] P | 0.532 [0.424; 0.699] P | 0.558 [0.413; 0.741] P | 0.737 [0.653; 0.839] P | 0.046 [-0.185; 0.252] n/e (no power) | 0.379 [0.372; 0.460] P | 0.865 [0.851; 0.962] P | REORIENT | REORIENT |


- **main: EV (P_exec, V_success v3)**: G1 FAIL; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **REORIENT** (v2 rule: REORIENT)
- **(b) EV_v2**: G1 FAIL; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **REORIENT** (v2 rule: REORIENT)
- **(b) EV_v4**: G1 FAIL; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **REORIENT** (v2 rule: REORIENT)
- **(b) EV_v4j**: G1 FAIL; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **REORIENT** (v2 rule: REORIENT)
- **(c) zone V**: G1 FAIL; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **REORIENT** (v2 rule: REORIENT)
- **(a) b4b-supported options only**: G1 PASS; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **CONTINUE (pending G4 review)** (v2 rule: REORIENT)
- **(d) g-supported options only**: G1 FAIL; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **REORIENT** (v2 rule: REORIENT)


### v5.8 D vs feasibility, bottom decile, sensitivities (`step5_v5_pexec_diag.csv`, `step5_v5_rankings.csv`)

| stat | value | lo | hi |
|---|---|---|---|
| pass: Pearson D v5 vs chosen P_exec | -0.1611 | -0.1823 | -0.1455 |
| pass: Spearman D v5 vs chosen P_exec | -0.2511 | -0.2728 | -0.2304 |
| pass: Pearson D v4 vs chosen f_rel (v4 reference) | 0.6204 | 0.6098 | 0.6336 |
| pass: Spearman D v4 vs chosen f_rel | 0.7968 | 0.7899 | 0.8052 |
| pass: Pearson D v5 vs chosen f_rel (v4 feasibility) | -0.191 | -0.2067 | -0.1734 |
| player (n >= 21): Pearson mean D v5 vs mean chosen P_exec | -0.1645 | -0.2787 | -0.04826 |
| player: Spearman mean D v5 vs mean chosen P_exec | -0.1649 | -0.2684 | -0.05399 |
| player: Pearson mean D v4 vs mean chosen f_rel (v4 reference) | 0.6864 | 0.6679 | 0.7346 |
| player: Spearman mean D v4 vs mean chosen f_rel | 0.7405 | 0.6818 | 0.8092 |
| bottom-decile D: share completed, v5 | 0.8633 | 0.8388 | 0.8798 |
| bottom-decile D: share completed, v4 | 0.647 | 0.623 | 0.6685 |
| all passes: share completed | 0.8433 | 0.8293 | 0.8582 |
| bottom-decile D v5: share chosen P_exec < 0.9714 (learned low threshold) | 0.04044 | 0.02892 | 0.05625 |
| all passes: share chosen P_exec < 0.9714 | 0.05131 | 0.04307 | 0.05934 |
| completed passes: mean chosen P_exec (f2) | 0.9958 | 0.9954 | 0.9962 |
| all passes: mean chosen P_exec | 0.9938 | 0.9931 | 0.9943 |
| pass-level Spearman D v4 vs v5 | 0.02431 | 0.004285 | 0.04662 |
| share same sign of D, v4 vs v5 | 0.51 | 0.4953 | 0.524 |
| share best-EV option changed v4 -> v5 | 0.8514 | 0.8417 | 0.8636 |
| pass-level Spearman D main vs (a) b4b-supported | 0.9811 | 0.9773 | 0.984 |
| pass-level Spearman D main vs (d) g-supported | 0.9961 | 0.995 | 0.997 |
| share best-EV option changed main -> (d) g-supported | 0.01605 | 0.01317 | 0.0196 |
| share of main best-EV options outside g support | 0.01875 | 0.0159 | 0.02245 |
| share of main best-EV options with P_exec < 0.9714 | 0.1097 | 0.09016 | 0.1315 |
| mean P_exec of best-EV option | 0.9874 | 0.9864 | 0.9883 |
| share of options outside g support (all is_option) | 0.02671 |  |  |

Player rankings (passer D, Dpct), main vs sensitivity / v4:

| player score | main vs | spearman | lo | hi | n_players |
|---|---|---|---|---|---|
| D_ev | (a) b4b-supported | 0.971 | 0.929 | 0.982 | 111 |
| Dpct_ev | (a) b4b-supported | 0.987 | 0.968 | 0.991 | 111 |
| D_ev | (d) g-supported | 0.998 | 0.997 | 0.999 | 111 |
| Dpct_ev | (d) g-supported | 0.996 | 0.993 | 0.997 | 111 |
| D_ev | v4 main | 0.00506 | -0.201 | 0.127 | 111 |
| Dpct_ev | v4 main | -0.183 | -0.34 | -0.0338 | 111 |

### v5.9 Decision diagnostics vs v4 (`step5_v5_decision_diag_vs_v4.csv`)

| output | stat | v3 | v4 | v5 | v5 b4b-supported | v5 g-supported |
|---|---|---|---|---|---|---|
| D | spearman vs player mean xpass | -0.257 [-0.408; -0.161] | 0.120 [-0.076; 0.235] | -0.586 [-0.685; -0.550] | -0.576 [-0.680; -0.536] | -0.575 [-0.678; -0.540] |
| D | spearman vs player mean ball_x_ctx | 0.110 [0.057; 0.245] | 0.139 [-0.038; 0.309] | 0.327 [0.286; 0.446] | 0.323 [0.274; 0.476] | 0.314 [0.284; 0.434] |
| D | spearman vs player mean possession_epv_for_start | 0.160 [0.110; 0.292] | 0.172 [0.020; 0.336] | 0.339 [0.306; 0.469] | 0.325 [0.278; 0.502] | 0.324 [0.289; 0.454] |
| D | adjusted R2 on position group (role) | 0.062 [0.021; 0.161] | 0.063 [0.008; 0.156] | 0.191 [0.109; 0.405] | 0.176 [0.096; 0.373] | 0.178 [0.100; 0.385] |
| D | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.535 [0.487; 0.654] | 0.673 [0.477; 0.866] | 0.359 [0.054; 0.641] | 0.462 [0.318; 0.687] | 0.346 [0.036; 0.622] |
| Dpct | spearman vs player mean xpass | -0.238 [-0.392; -0.159] | -0.046 [-0.242; 0.067] | -0.327 [-0.432; -0.223] | -0.329 [-0.429; -0.219] | -0.333 [-0.446; -0.221] |
| Dpct | spearman vs player mean ball_x_ctx | 0.175 [0.077; 0.333] | 0.323 [0.115; 0.476] | 0.125 [0.044; 0.375] | 0.145 [0.064; 0.380] | 0.131 [0.050; 0.383] |
| Dpct | spearman vs player mean possession_epv_for_start | 0.192 [0.092; 0.339] | 0.364 [0.193; 0.507] | 0.114 [0.019; 0.324] | 0.130 [0.037; 0.328] | 0.118 [0.027; 0.326] |
| Dpct | adjusted R2 on position group (role) | 0.112 [0.053; 0.237] | 0.136 [0.071; 0.258] | -0.008 [-0.046; 0.069] | -0.002 [-0.043; 0.081] | -0.007 [-0.045; 0.071] |
| Dpct | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.416 [0.266; 0.623] | 0.512 [0.398; 0.676] | 0.541 [0.443; 0.733] | 0.545 [0.453; 0.704] | 0.538 [0.440; 0.717] |

### v5.10 (f2) and (f3); re-check of the user-reviewed cases (`step5_v5_f2.csv`, `step5_v5_case_recheck.csv`; # = jersey)

| check | value | pass |
|---|---|---|
| mean chosen P_exec on completed passes >= STEP5_V5_F2_MIN | 0.9958 [0.9954; 0.9962] | True |
| v4 review case 8: chosen EV v5 > -0.1 | EV v4 -0.1752 -> v5 0.0010; f_rel 0.111 -> P_exec 0.9823; D v4 -0.0745 -> v5 0.0076 | True |


| set | case | match_id | event_id | chosen # | flagged # | v4 best # | v4 best f_rel | v4 best EV | v5 best # | v5 best P_exec | v5 best p | v5 best EV | v5 best g_supported | best changed vs v4 | chosen P_exec | chosen f_rel v4 | EV chosen v4 | EV chosen v5 | D v4 | D v5 | support verdict v4 | support verdict v5 | f3 case | f3 (i) not flagged option | f3 (ii) P_exec >= thr | f3 pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 8 | 1925299 | 8_330 | 21 | 43 | 21 | 1 | 0.0268 | 43 | 0.965 | 0.506 | 0.0469 | True | True | 0.997 | 1 | 0.0268 | 0.0267 | 0.00769 | -0.00287 | 0 | 0 | True | False | False | False |
| v2 | 10 | 1996435 | 8_198 | 21 | 9 | 23 | 0.943 | 0.00662 | 6 | 0.996 | 0.9 | 0.0176 | True | True | 0.996 | 0.242 | -0.00842 | 0.014 | -0.00517 | 0.00348 | 0 | 0 | True | True | True | True |
| v2 | 12 | 2011166 | 8_325 | 14 | 19 | 14 | 1 | -0.00254 | 3 | 0.985 | 0.482 | 0.00209 | True | True | 0.998 | 1 | -0.00254 | -0.00257 | 0.00628 | -0.00113 | 1 | 0 | True | True | True | True |
| v2 | 13 | 1886347 | 8_500 | 4 | 39 | 1 | 1 | -0.00791 | 39 | 0.99 | 0.788 | 0.00182 | True | True | 0.999 | 0.699 | -0.0194 | -0.00668 | -0.00232 | 0.000224 | 1 | 0 | True | False | True | False |
| v2 | 14 | 1996436 | 8_340 | 25 | 27 | 5 | 1 | 0.00788 | 27 | 0.977 | 0.441 | 0.0166 | True | True | 0.998 | 0.737 | 0.00636 | 0.00925 | 0.00194 | 0.00213 | 0 | 0 | True | False | True | False |
| v3 | 3 | 1899585 | 8_141 | 19 |  | 19 | 1 | 0.0578 | 6 | 0.963 | 0.494 | 0.0696 | True | True | 0.997 | 1 | 0.0578 | 0.0577 | 0.0113 | 0.00368 | 0 | 0 | True | True | False | False |
| v3 | 5 | 2007721 | 8_600 | 15 |  | 10 | 1 | 0.0343 | 21 | 0.991 | 0.183 | 0.041 | True | True | 0.998 | 0.365 | 0.00854 | 0.0213 | -0.0165 | -0.0143 | 0 | 0 | True | True | True | True |
| v3 | 8 | 1996436 | 8_284 | 15 |  | 9 | 1 | 0.0318 | 25 | 0.97 | 0.373 | 0.0554 | True | True | 0.968 | 0.135 | 0.00914 | 0.0235 | -0.0176 | -0.00871 | 0 | 0 | True | True | False | False |
| v3 | 9 | 2007448 | 8_408 | 29 |  | 12 | 1 | 0.000998 | 26 | 0.999 | 0.601 | 0.00944 | True | True | 0.996 | 0.594 | -0.0104 | -0.0037 | -0.00522 | -0.00604 | 1 | 1 | True | True | True | True |
| v3 | 10 | 2016236 | 8_453 | 10 |  | 24 | 1 | 0.0029 | 77 | 0.994 | 0.494 | 0.00665 | True | True | 0.973 | 0.00818 | -0.0136 | 0.000451 | -0.00795 | 0.00211 | 0 | 1 | False |  |  |  |
| v3 | 13 | 2015213 | 8_837 | 4 |  | 20 | 1 | 0.0135 | 7 | 0.956 | 0.466 | 0.0261 | True | True | 1 | 0.596 | 0.00627 | 0.0118 | 0.00265 | 0.000711 | 0 | 0 | True | True | False | False |
| v3 | 15 | 2017461 | 8_749 | 14 |  | 14 | 1 | 0.0719 | 14 | 0.997 | 0.604 | 0.0717 | True | False | 0.997 | 1 | 0.0719 | 0.0717 | 0.00843 | 0.00492 | 0 | 0 | False |  |  |  |
| v4 | 8 | 2007721 | 8_257 | 9 |  | 3 | 1 | 0.00134 | 11 | 0.998 | 0.521 | 0.00384 | True | True | 0.982 | 0.111 | -0.175 | 0.00104 | -0.0745 | 0.00763 | 0 | 0 | False |  |  |  |

- **(f3)**: 4/10 cases pass. Best option changed vs v4 in 12/13 re-checked cases.


_v5report runtime 297 s._
<!-- V5 HAND-WRITTEN NOTES BELOW (kept by --stage v5report) -->

### v5.11 Interpretation (written by hand after the run; every number is from `outputs/step5_v5_*.csv`)

**Calibration.** The A.2 label re-derived gives K = 3, t* = 0.10 s and 96 immediate failures. That matches step 4. In
the fit passes there are 93 of 15401 (0.60%). M1 (direct logit on g) has the lowest OOF log-loss: 0.0308, vs M3 0.0350,
the base rate 0.0370 and M2 0.2033. M3 − M1 = +0.0042 [0.0029; 0.0058], so the two do not tie, and **M1 is chosen**.
- **(f1) PASS.** Slope 0.93 [0.80; 1.07]; ECE 0.0007 (base rate 0.0015). The ECE BCa interval does not contain its
  own estimate, which is the same clip artefact as before.
- **M2 (joint) fails badly.** Slope 0.23 and mean predicted P(fail) 0.108 against 0.006 observed. With a shared
  (a, b), the choice likelihood and the execution label disagree on the level. This confirms v3.0b: the level of the
  structural f is not an execution probability.

**P_exec is almost always close to 1.** Mean 0.994 over chosen options and 0.987 over all options; the 1% quantile is
0.90. Only 2.7% of options are outside the g support (2.4% below it). So the censoring is **not** an extrapolation
problem. Options that are never attempted mostly sit *inside* the attempted g range. The immediate-failure label cannot
tell them apart from attempted ones.

**Double counting: none.** Step 3 p is much lower for the immediate failures (0.47 vs 0.85; difference −0.37 [−0.40;
−0.33]). So p already "sees" those passes as risky. But observed / mean p on executed passes is 1.004 [0.996; 1.009],
which contains 1. The rule did not fire, so p_ge = p.

**Effects of v5.**
- (f2) PASS. Completed passes have mean chosen P_exec 0.996. v4 review case 8: EV −0.175 → +0.001 (P_exec 0.982;
  D −0.074 → +0.008).
- D is no longer dominated by feasibility. D vs chosen P_exec: −0.16 per pass (Spearman −0.25) and −0.16 per player.
  In v4, D vs f_rel was 0.62 / 0.80 per pass and 0.69 / 0.74 per player, recomputed here.
- Bottom-decile D passes were completed 86% of the time (all passes 84%; v4 65%).

**But the v3 flaw returns. (f3): 4/10.** In v2 cases 8, 13 and 14, the best option is again the option the user flagged
as infeasible: P_exec 0.96–0.99, p 0.44–0.79. In v3 cases 3, 8 and 13, the best option has P_exec below the learned
threshold of 0.971.
- D vs player mean xPass is −0.59 [−0.69; −0.55] (v2 −0.60, v4 +0.12). R² on role is 0.19, as in v2.
- v5 D is almost unrelated to v4 D: pass Spearman 0.02, player 0.01.
- **The gate verdict changes to REORIENT** for main, (b), (c) and (d): G1a is 0.202 [−0.071; 0.451]. Only (a)
  b4b-supported gives CONTINUE (G1a 0.273 [0.079; 0.524]).

**Reading.** A calibrated P_exec is correct for its own event: a pass lost at contact. Infeasibility of never-attempted
options is a different quantity, and that label does not identify it. Applying it as the only feasibility term brings
back the v2/v3 behaviour, where D rewards attempting high-value risky passes. v4's f_rel had the opposite problem: it
over-penalised executed passes. Neither is acceptable as it stands. Decision needed (options, not tested here):
1. Use P_exec for the loss split in the EV, and add the choice-model feasibility separately as an option-set /
   availability filter. This would be pre-registered, with a learned threshold.
2. Find a label for never-attempted infeasibility, for example passes the passer started and aborted.
3. Keep P_exec and accept the v2-like xPass correlation. Not recommended: it fails f3.

**Rerun:** `python scripts/step5_feasibility.py --stage v5` (about 3 min), then `python scripts/step5_gate.py --stage
v5build` (about 6 min), `--stage v5report` (about 5 min), `--stage v5cases` (about 1 min), and `python
scripts/step5_animate.py --version v5 --stage anim` (about 5 min). All GIFs were re-rendered, because they draw the EV
and P_exec labels (STEP5_V5_GIF_REUSE).

# v6: EV with the alternative two-sided value V_alt (step 4 ALT), side by side with v5

## v6.0 Pre-registered criteria (written 20-10-2026, BEFORE any v6 number was computed)

Constants: `STEP5_V6_*` in `params.py`, exported to `outputs/step5_v6_constants.csv`. Everything else as v5.
- **EV.** Main `ev` = EV_alt = P_exec·p_ge·V_alt_s + P_exec·(1 − p_ge)·V_alt_loss + (1 − P_exec)·V_alt_feas (step 4 ALT,
  W_main); `ev_sc` = the v5 EV (SkillCorner-distilled V), rebuilt in the same run (check: D_ev_sc must equal v5 D_ev,
  max |Δ| < `STEP5_V5_EV_TOL`); `ev_alt_sens` = EV_alt with W_sens when it is fitted. P_exec, p_ge, π, option set: v5.
- **Gate:** v5 rules (v4 rule, G3 amended, EPV-added not evaluable), main and side by side for `ev_sc`.
- **Risk appetite diagnostics:** Spearman of player mean D vs player mean xPass (passers with n ≥ the learned n_min, as
  v5 `pl_corr`), ball x and role (the v2report diagnostics); share of passes whose best-EV option is the riskiest
  option (lowest P_exec·p_ge among the option set), v6 vs v5, paired BCa.
- **Cases:** v2 8, 10, 12, 13, 14 and v3 3, 5, 8, 9, 13, 15 (expert check, not a test; v5 (f3) rule: (i) best ≠ the
  user-flagged option for v2 cases, (ii) P_exec ≥ the v5 learned low threshold).
- **Pre-registered question.** "Under V_alt the decision score stops being mainly risk appetite" = **YES iff**
  |ρ(D_v6, xPass)| − |ρ(D_v5, xPass)| < 0 with the paired BCa CI upper < 0 (player-level Spearman, same passers, same
  match draws) **AND** G1a passes for the v6 main. Otherwise NO. If V_alt is not validated (step 4 ALT.0 §3), the answer
  is reported as provisional.

<!-- V6 RESULTS BELOW ARE WRITTEN BY scripts/step5_gate.py --stage v6report -->

_v6 results generated 2026-10-20 09:34. Every number is [MEASURED] from `outputs/step5_v6_*.csv`._

### v6.1 Checks

| check | value |
|---|---|
| max |D_ev_sc (v6 run) - D_ev (v5 file)| | 0 |
| share best_player_ev_sc == v5 best_player_ev | 1 |

### v6.2 Gate per version, side by side (v4 rule: G3 amended; P = pass, F = fail)

| version | G1a rel(D) - R2_oof | G1b rel(D residualised on SC) | G2 rel D | G2 rel Dpct (info) | G2 rel support v2 q=0.1 | G3 d [pass_epv_total] | G3 d [succ_minus_xpass] | G3 d [xpass] | verdict (v4 rule, G3 amended) | verdict (v2 rule, info) |
|---|---|---|---|---|---|---|---|---|---|---|
| main v6: EV_alt (V_alt, W_main) | -0.288 [-1.192; 0.113] F | -0.375 [-1.430; 0.027] F | 0.059 [-0.658; 0.414] F | 0.332 [0.164; 0.585] P | 0.859 [0.737; 0.905] P | 0.068 [-0.133; 0.266] n/e (no power) | 0.293 [0.221; 0.445] P | 0.665 [0.547; 0.895] P | REORIENT | REORIENT |
| v5: EV (SkillCorner-distilled V) | 0.202 [-0.071; 0.451] F | 0.343 [0.083; 0.639] P | 0.551 [0.449; 0.701] P | 0.556 [0.397; 0.744] P | 0.710 [0.621; 0.818] P | 0.050 [-0.181; 0.256] n/e (no power) | 0.371 [0.360; 0.451] P | 0.873 [0.849; 0.966] P | REORIENT | REORIENT |
| v6 sens: EV_alt (V_alt, W_sens) | 0.122 [-0.339; 0.436] F | 0.195 [-0.431; 0.518] F | 0.505 [0.235; 0.747] P | 0.399 [0.220; 0.618] P | 0.708 [0.576; 0.724] P | 0.092 [-0.100; 0.279] n/e (no power) | 0.259 [0.206; 0.372] P | 0.948 [0.939; 1.046] P | REORIENT | REORIENT |


- **main v6: EV_alt (V_alt, W_main)**: G1 FAIL; G2 D FAIL, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **REORIENT** (v2 rule: REORIENT)
- **v5: EV (SkillCorner-distilled V)**: G1 FAIL; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **REORIENT** (v2 rule: REORIENT)
- **v6 sens: EV_alt (V_alt, W_sens)**: G1 FAIL; G2 D PASS, support PASS; G3 (xPass refs) PASS; G3 vs EPV-added: not evaluable (no power) -> **REORIENT** (v2 rule: REORIENT)


### v6.3 Risk appetite: D vs xPass, best = riskiest option (BCa match bootstrap; `step5_v6_risk_diag.csv`)

| variant | stat | value | lo | hi |
|---|---|---|---|---|
| ev | player Spearman mean D vs mean xPass (n >= 21) | -0.4481 | -0.5292 | -0.4033 |
| ev | pass Spearman D vs xPass | -0.3491 | -0.3657 | -0.3343 |
| ev | share best-EV option = riskiest option (lowest P_exec p) | 0.288 | 0.2658 | 0.3065 |
| ev | share best-EV option = safest option (highest P_exec p) | 0.06319 | 0.0498 | 0.08388 |
| ev_sc | player Spearman mean D vs mean xPass (n >= 21) | -0.5051 | -0.6262 | -0.4463 |
| ev_sc | pass Spearman D vs xPass | -0.4107 | -0.4264 | -0.3977 |
| ev_sc | share best-EV option = riskiest option (lowest P_exec p) | 0.1894 | 0.177 | 0.1994 |
| ev_sc | share best-EV option = safest option (highest P_exec p) | 0.04251 | 0.03838 | 0.04742 |
| ev_alt_sens | player Spearman mean D vs mean xPass (n >= 21) | -0.4728 | -0.5836 | -0.4169 |
| ev_alt_sens | pass Spearman D vs xPass | -0.2003 | -0.2268 | -0.1803 |
| ev_alt_sens | share best-EV option = riskiest option (lowest P_exec p) | 0.09228 | 0.08213 | 0.1048 |
| ev_alt_sens | share best-EV option = safest option (highest P_exec p) | 0.1074 | 0.09763 | 0.1173 |
| chosen (reference) | share chosen option = riskiest option | 0.05092 | 0.04609 | 0.05599 |
| ev - ev_sc | |rho player D vs xPass| difference | -0.05707 | -0.119 | 0.03468 |
| ev - ev_sc | share best = riskiest difference | 0.09857 | 0.07927 | 0.1147 |
| ev vs ev_sc | pass Spearman D | 0.6651 | 0.6532 | 0.6786 |
| ev_alt_sens - ev_sc | |rho player D vs xPass| difference | -0.03233 | -0.1339 | 0.09715 |
| ev_alt_sens - ev_sc | share best = riskiest difference | -0.0971 | -0.1082 | -0.08553 |
| ev_alt_sens vs ev_sc | pass Spearman D | 0.5887 | 0.5515 | 0.6159 |


Decision score vs xPass / ball x / role (v2report diagnostics; `step5_v6_decision_diag.csv`):

| variant | stat | value | lo | hi |
|---|---|---|---|---|
| ev | spearman vs player mean xpass | -0.5609 | -0.634 | -0.5456 |
| ev | spearman vs player mean ball_x_ctx | 0.2954 | 0.2248 | 0.4378 |
| ev | adjusted R2 on position group (role) | 0.1936 | 0.138 | 0.3473 |
| ev | rel residualised on ball_x_ctx+dist_chosen+xpass | -0.3854 | -1.558 | 0.03781 |
| ev_sc | spearman vs player mean xpass | -0.5855 | -0.6847 | -0.5496 |
| ev_sc | spearman vs player mean ball_x_ctx | 0.3267 | 0.2863 | 0.4457 |
| ev_sc | adjusted R2 on position group (role) | 0.1913 | 0.1094 | 0.4048 |
| ev_sc | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.3595 | 0.05366 | 0.6411 |
| ev_alt_sens | spearman vs player mean xpass | -0.6052 | -0.711 | -0.5831 |
| ev_alt_sens | spearman vs player mean ball_x_ctx | 0.5429 | 0.5112 | 0.6472 |
| ev_alt_sens | adjusted R2 on position group (role) | 0.2598 | 0.2042 | 0.3849 |
| ev_alt_sens | rel residualised on ball_x_ctx+dist_chosen+xpass | 0.1605 | -0.4163 | 0.4891 |


### v6.4 Re-check of the user-reviewed cases (`step5_v6_case_recheck.csv`; # = jersey; f3 rule of v5, low threshold 0.9714)

| set | case | match_id | event_id | chosen # | flagged # | ev best # | ev best P_exec | ev best p | ev best EV | ev best is riskiest | ev D | ev f3 pass | ev_sc best # | ev_sc best P_exec | ev_sc best p | ev_sc best EV | ev_sc best is riskiest | ev_sc D | ev_sc f3 pass | ev_alt_sens best # | ev_alt_sens best P_exec | ev_alt_sens best p | ev_alt_sens best EV | ev_alt_sens best is riskiest | ev_alt_sens D | ev_alt_sens f3 pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 8 | 1925299 | 8_330 | 21 | 43 | 43 | 0.965 | 0.506 | 0.0301 | False | -0.00474 | False | 43 | 0.965 | 0.506 | 0.0469 | False | -0.00287 | False | 43 | 0.965 | 0.506 | 0.0502 | False | -0.0045 | False |
| v2 | 10 | 1996435 | 8_198 | 21 | 9 | 10 | 0.972 | 0.412 | 0.00316 | True | -0.00169 | True | 6 | 0.996 | 0.9 | 0.0176 | False | 0.00348 | True | 17 | 0.994 | 0.748 | 0.0115 | False | -0.00326 | True |
| v2 | 12 | 2011166 | 8_325 | 14 | 19 | 3 | 0.985 | 0.482 | 0.000151 | False | 6.69e-05 | True | 3 | 0.985 | 0.482 | 0.00209 | False | -0.00113 | True | 19 | 0.982 | 0.665 | 0.00229 | False | -0.000132 | False |
| v2 | 13 | 1886347 | 8_500 | 4 | 39 | 39 | 0.99 | 0.788 | -0.000136 | False | 8.37e-05 | False | 39 | 0.99 | 0.788 | 0.00182 | False | 0.000224 | False | 39 | 0.99 | 0.788 | 0.00188 | False | 0.00179 | False |
| v2 | 14 | 1996436 | 8_340 | 25 | 27 | 12 | 0.998 | 0.945 | 0.00313 | False | -6.59e-05 | True | 27 | 0.977 | 0.441 | 0.0166 | False | 0.00213 | False | 9 | 0.977 | 0.38 | 0.0112 | True | 0.00155 | True |
| v3 | 3 | 1899585 | 8_141 | 19 |  | 7 | 0.971 | 0.293 | 0.0719 | True | 0.0103 | False | 6 | 0.963 | 0.494 | 0.0696 | False | 0.00368 | False | 7 | 0.971 | 0.293 | 0.0782 | True | 0.0057 | False |
| v3 | 5 | 2007721 | 8_600 | 15 |  | 27 | 0.986 | 0.221 | 0.0173 | False | -0.0138 | True | 21 | 0.991 | 0.183 | 0.041 | True | -0.0143 | True | 10 | 0.995 | 0.491 | 0.0163 | False | -0.00328 | True |
| v3 | 8 | 1996436 | 8_284 | 15 |  | 25 | 0.97 | 0.373 | 0.0484 | False | -0.00643 | False | 25 | 0.97 | 0.373 | 0.0554 | False | -0.00871 | False | 25 | 0.97 | 0.373 | 0.0827 | False | -0.015 | False |
| v3 | 9 | 2007448 | 8_408 | 29 |  | 19 | 0.993 | 0.964 | 0.000116 | False | 1.1e-05 | True | 26 | 0.999 | 0.601 | 0.00944 | False | -0.00604 | True | 23 | 0.993 | 0.338 | 0.0107 | False | -0.0012 | True |
| v3 | 13 | 2015213 | 8_837 | 4 |  | 7 | 0.956 | 0.466 | 0.00638 | False | -0.000919 | False | 7 | 0.956 | 0.466 | 0.0261 | False | 0.000711 | False | 7 | 0.956 | 0.466 | 0.0234 | False | -0.000661 | False |
| v3 | 15 | 2017461 | 8_749 | 14 |  | 14 | 0.997 | 0.604 | 0.0277 | False | 0.00233 | True | 14 | 0.997 | 0.604 | 0.0717 | False | 0.00492 | True | 14 | 0.997 | 0.604 | 0.0309 | False | 0.000735 | True |


- main v6: EV_alt (V_alt, W_main): f3 6/11; best = riskiest in 2/11 cases.
- v5: EV (SkillCorner-distilled V): f3 5/11; best = riskiest in 1/11 cases.
- v6 sens: EV_alt (V_alt, W_sens): f3 5/11; best = riskiest in 2/11 cases.


### v6.5 Pre-registered question (`step5_v6_question.csv`)

| part | value | pass |
|---|---|---|
| |rho(D_v6, xPass)| - |rho(D_v5, xPass)| (player, BCa) | -0.057 [-0.119; 0.035] | False |
| G1a rel(D) - R2_oof, v6 main | -0.288 [-1.192; 0.113] | False |
| V_alt validated at W_main = 5 s (step 4 ALT.0 section 3) |  | False |
| ANSWER | NO (provisional: V_alt not validated) | False |


_v6report runtime 136 s._
<!-- V6 HAND-WRITTEN NOTES BELOW (kept by --stage v6report) -->

### v6.6 Interpretation (written by hand after the run; every number is from `outputs/step5_v6_*.csv` and `outputs/alt_*.csv`)

- **Check.** The v5 EV is rebuilt exactly: max |ΔD| 0, and the best option is the same in 100 % of passes.
- **Gate.**
  - v6 main (W = 5 s): G1a −0.288 [−1.19; 0.11] F, G2 D 0.059 F, so the decision score is unreliable. Verdict
    REORIENT.
  - v6 sens (W = 30 s): G1a 0.122 F, G2 D 0.505 P, G3 xPass P. Verdict REORIENT.
  - v5: G1a 0.202 F. Verdict REORIENT.
- **Risk appetite.**
  - Player Spearman of D vs xPass: v6 −0.45, sens −0.47, v5 −0.51 (v2report aggregation: −0.56 / −0.61 / −0.59).
  - The |ρ| difference v6 − v5 is −0.057 [−0.119; 0.035]; for sens it is −0.032 [−0.134; 0.097]. Neither is
    different from zero.
  - Best-EV option = the riskiest option: v6 0.288 (more than v5's 0.189), sens 0.092 (less), chosen 0.051.
  - Role R² of D: 0.19 / 0.26 / 0.19.
- **Cases (f3 rule).** v6 6/11, sens 5/11, v5 5/11. v2 cases 8 and 13 keep the user-flagged option as best under every
  V.
- **Pre-registered question: NO** (provisional, because V_alt is not validated). The |ρ| does not fall significantly,
  and G1a fails.
- **Reading.** Valuing losses over a fixed horizon makes them about twice as costly where SkillCorner is neutral (the
  middle third). It does not remove the xPass correlation of D. The risk-appetite signature is therefore not mainly
  caused by the EPV possession boundary. The likelier cause is in the EV structure itself: options with high V_success
  and moderate p dominate whenever the success–failure gap is large relative to loss cost, and in the attacking third a
  failure is even positive.

# v7: a decision score that does not reward risk (validation battery)

## v7.0 Pre-registration (written 20-10-2026, BEFORE any v7 computation; no v7 number exists yet)

Constants: `STEP5_V7_*` in `params.py` (exported to `outputs/step5_v7_constants.csv` by the implementation). Everything
not named here is as v5:
- the option set, without offside options;
- P_exec, p_ge, and V of the step 4 final file;
- π = `p_avail_oof`, renormalised;
- the match folds of `STEP4_FOLDS_CSV`;
- the BCa match bootstrap, with `STEP5_BOOT_B` and `STEP5_CI_LEVEL`;
- the learned n_min of passer units.

This section is written before the options or the battery are implemented (plan step 4). Nothing below may change after
the first v7 number is computed, except through a dated amendment that states which numbers had been seen.

### 1. Goal and question

- **Priority (user, 20-10).** Does the player on the ball choose well?
- **Problem (measured, v5/v6).** D = EV_chosen − Σ_j π_j·EV_j (`step5_gate.py:825-830`) is reliable: G2 0.551
  [0.449; 0.701]. But it tracks risk taste.
  - Player Spearman of mean D vs mean xPass: −0.51 (v6.3), −0.59 (v2report aggregation).
  - Pass level: D~xPass −0.41; D~distance ≈ 0.
- **Mechanism (diagnosed, v5.11/v6.6).**
  - Within a pass, V_success is anticorrelated with p.
  - The loss valued at the destination is cheap. In the attacking third it is positive.
  - π sees geometry only, not risk.
  - So a choice that is riskier than π scores high whether or not it was a good choice.
- **Question.** Is there a player-level score that:
  - (i) ranks decision skill on the real option sets;
  - (ii) gives no credit to risk appetite without skill;
  - (iii) is reliable;
  - (iv) predicts later real value beyond xPass and SkillCorner EPV?
- **Real vs artificial premium.** Riskier choices may pay off in reality. The battery separates the two:
  - V1 and V3 remove credit for risk *as such*.
  - V5 checks, with real outcomes and xPass as a control, whether the remaining signal is real.
  - Risk appetite is not discarded. It is reported as a separate output: the O3 appetite, and the V5 xPass coefficient.

### 2. Notation

- **Pass and options.** Pass i. Option set J_i = the non-offside teammates (v5). Chosen option c_i.
- **Success probability.** P_ij = P_exec·p_ge; ℓ_ij = logit P_ij.
- **EV.** EV_ij = the v5 main EV = P_exec·p_ge·V_s + P_exec·(1 − p_ge)·V_loss_dest + (1 − P_exec)·V_feas
  (`step5_feasibility.py:578-579`).
- **Reference.** π_ij = `p_avail_oof`, renormalised over J_i. E_π[·] = expectation over J_i under π.
- **Outcome variance.** Var_ij = the variance of the three-point outcome {V_s, V_loss_dest, V_feas}, with probabilities
  {P_exec·p_ge, P_exec·(1 − p_ge), 1 − P_exec}.
  - Model form, REGLA.
  - The V's are themselves expectations, so this understates the true outcome variance.
- **Centring.** Every pass-level score is reported as chosen minus its expectation under the option's own reference
  choice model. So 0 = typical, and > 0 = better than typical.
- **Player score.** The mean pass score over the player's passes. O3 is the exception: it is a player-level fit.
- **Player set.** Passers with ≥ n_min passes in both halves: learned `STEP5_LEARNED_NMIN_passer_*_q0.5`, with q =
  `STEP5_V7_NMIN_Q_MAIN`.

### 3. Options (described here, implemented in plan step 4)

Order of work: O6 first, because it is a pre-test that changes the EV input. Then O0–O5 on the adopted EV.

- **O0, baseline: D v5 as is.** It is the reference, and the positive and negative control of the battery (section 7).
- **O1, risk-matched reference.**
  - π′_ij = conditional logit over J_i with the p_avail geometry features plus ℓ_ij. No V term. Fitted out of fold
    (match folds).
  - Score D1 = EV_c − Σ_j π′_ij·EV_ij.
  - The reference now chooses with the population's risk distribution in each situation.
  - LEARNED: the logit coefficients (OOF). No new rule.
- **O2, Pareto dominance in (P, V_s) with a learned margin.**
  - j dominates c if P_j − P_c ≥ α·σ_P **and** V_s,j − V_s,c ≥ α·σ_V.
  - σ_P and σ_V are pooled within-pass SDs (learned).
  - dom_ic = 1 if any j ∈ J_i dominates c. Score S2 = E_π[dom] − dom_c.
  - α is LEARNED on the grid `STEP5_V7_O2_ALPHA_GRID`. Each α is scored by the OOF conditional-logit log-likelihood of
    the real choices, with utility log π_ij − θ·dom_ij(α). Check: α* must not be at a grid edge.
  - Probabilistic version: the dominance probability from per-option standard errors of P and V_s. It runs only if
    these errors exist in the cache; otherwise it is not run (open question).
  - By design, it never ranks a safe low-V choice against a risky high-V choice. It only penalises choices that are
    worse on both coordinates.
- **O3, revealed utility with a player-specific risk appetite.**
  - Pr(c_i = j) ∝ π_ij^θ · exp(b1_k·EV_ij + b2_k·Var_ij), with k = the passer.
  - (b1_k, b2_k) = population mean + player deviation, with a Gaussian penalty (shrinkage).
  - LEARNED: the penalty strength, by OOF (match folds) choice log-likelihood over `STEP5_V7_O3_PEN_GRID` (check: not at
    an edge); and θ (global).
  - Outputs:
    - quality = the shrunk b1_k. This is the score used in the battery.
    - appetite = the shrunk b2_k (> 0 seeks variance). λ_k = −b2_k/b1_k is reported only where the CI of b1_k is > 0.
  - Fits per half for V4 and V5; refits on synthetic data for V1 and V2.
- **O4, probabilistic regret against feasible options.**
  - regret_i = E_F[max_{j ∈ F_i ∪ {c}} EV_j] − EV_c.
  - Each j ≠ c is in F_i independently, with probability P_exec,ij. Independence is a model form (REGLA). The expected
    maximum is exact, by sorting.
  - Score S4 = E_π[regret] − regret_c.
  - Limit: P_exec ≈ 0.99, so feasibility barely bites. v5.F: the infeasibility of passes nobody attempts cannot be
    learned from outcomes.
- **O5, D residualised (line base).**
  - D5_i = D_i − ĝ(ℓ_c, situation).
  - ĝ = OLS on a natural cubic spline of ℓ_c plus `STEP5_V2_SITUATION`, fitted out of fold (match folds). The spline df
    is LEARNED by OOF MSE over `STEP5_V7_O5_DF_GRID` (check: not at an edge).
  - It removes the risk association by construction, and with it any real risk premium. V5 shows that cost.
- **O6, pre-test: loss valued at the loss point vs at the destination.**
  - V_loss_point = E[V at the point where the opponent gains control], from the simulate4 defender-control time density.
    Spec: `outputs/step3v8_surface.md` §3.
  - This contrasts with `docs/project_plan.md` §8, where the loss by interception stays at the destination: step 4 v3
    L1/L2 failed with V v2 (iii)/(ii).
  - **Adoption rule, declared now.** Re-run L1 and L2 exactly as in `outputs/step4_value.md` v3: same passes, same
    statistics, same PASS rules, but with the step 4 final V (v3). Adopt V_loss_point in the EV only if **both** pass.
  - The change in the D~xPass correlation is a diagnostic only, never an adoption criterion. Adopting a value because it
    lowers the correlation would be outcome-driven.
  - Prediction: fail. Under the v2 V, L2 failed in every slice: the destination predicts the real loss value better.

### 4. Validation battery (identical for every option)

**Common rules.**
- **Uncertainty.** BCa match bootstrap (B = `STEP5_BOOT_B`, seed `STEP5_V7_SEED`).
- **V1 and V2 replicates.** Each of R = `STEP5_V7_REPS` replicates draws one match-bootstrap sample and one set of
  synthetic choices. CIs are percentiles over the replicates.
  - R is NUMERIC. Check (logged): the Monte Carlo SE of every reported CI bound is < 1/10 of the CI half-width.
  - O3 may use R_O3 = `STEP5_V7_REPS_O3`, under the same check.
- **One share s for all equivalence margins.** s = `STEP5_V7_EQ_SHARE`, main 0.10 (REGLA). s is the largest share of
  the score's **reliable** (true-score) between-player variance that may come from risk appetite or from artefact.
  - Margins are on the true-score scale. So measurement noise is neither penalised nor rewarded, and a noisier score
    does not get a wider margin.
  - s = 0.10 ⇔ |ρ_true| < 0.316.
  - Equivalence = TOST at α = `STEP5_V7_TOST_ALPHA`: the 90% CI must lie inside ±margin.

**V1. Synthetic benchmark on the real option sets.** Unit: a synthetic player = one real passer's real passes. Design:
paired.

- **Agents.** Each agent T chooses on every real pass of every real passer k in the player set:

  Pr_T(j | i) ∝ π_ij · exp(β_T·ẽ_ij − γ_T·ℓ̃_ij)

  - ẽ = EV / σ_EV and ℓ̃ = ℓ / σ_ℓ, with pooled within-pass SDs (learned).
  - γ > 0 prefers low-P (risky) options. β is skill.
  - "True" value = the score's EV input (main). Sensitivity: the agents follow EV_zone (the v5 zone variant). This
    checks that a score rewards choosing well, not agreeing with our V.
- **Risk appetites, LEARNED from the real spread of risk-taking.**
  - Excess risk of passer k = the player mean of ℓ_c − E_π[ℓ].
  - γ_lo (seeker), γ_med and γ_hi (averse) are solved by a monotone 1-D root search. Each one sets the β = 0 agent's
    mean excess risk to the q_lo, 0.5 or q_hi quantile of the real passers' excess risk.
  - (q_lo, q_hi) = `STEP5_V7_V1_RISK_Q`, main (0.10, 0.90).
  - The appetites are centred on the median player, not on π, because real players are on average safer than π: the
    chosen option is the riskiest one in 5.1 % of passes (v6.3).
- **Skill levels, LEARNED scale.**
  - β̂0 = the coefficient of ẽ in a conditional logit of the real choices, with offset log π and a free ℓ̃ term (OOF,
    match folds).
  - β = m·β̂0, with m ∈ `STEP5_V7_V1_BETA_MULT` (main 0.5, 1, 2).
  - Fallback, if the CI of β̂0 is ≤ 0: β(m = 1) is set so that the (β, γ_med) agent's share of chosen = max EV equals
    the real share. The other m are scaled from it.
- **Agent types (13).**
  - (a) random by π: β = 0, γ = 0.
  - (b) risk seeker without skill: β = 0, γ_lo.
  - (c) risk averse without skill: β = 0, γ_hi.
  - (a′) median appetite without skill: β = 0, γ_med.
  - (d) skilled: 3 β × {γ_lo, γ_med, γ_hi} (9 types).
- **Statistics.** S(T) = the mean over passers k of the player score under agent T. Differences are paired on k.
  - **V1a, skill recovery.**
    - Δ_skill(g) = S(β_hi, g) − S(0, g), for g ∈ {lo, med, hi}. Here S(0, lo) = (b), S(0, hi) = (c),
      S(0, med) = (a′).
    - Plus the Kendall τ between the β level (0 < 0.5 < 1 < 2) and the player score, within each appetite, averaged over
      the three appetites.
    - **PASS if the 95% CIs of all three Δ_skill are > 0 and the CI of the mean τ is > 0.**
  - **V1b, no credit for appetite.**
    - r0 = (S(b) − S(c)) / Δ_skill(med). Δ_skill(med) is taken at m = 1: the effect of population-typical skill.
    - r1 = (S(1, lo) − S(1, hi)) / Δ_skill(med): the same comparison at skill m = 1.
    - **PASS if the 90% CIs of r0 and r1 both lie inside (−√s, +√s).**
    - Also reported: the 95% CI of S(b) − S(c), and whether it includes 0 (the original wording).
  - Also reported: an unpaired version, with passers assigned to types at random, so situations differ between types.

**V2. Placebo.** Unit: real passer. The chosen option is replaced by a draw from the option's own reference model:
- π for O0, O2, O4 and O5;
- π′ for O1;
- for O3, the population model without player deviations.

Tests:
- **(i) Mean.** The mean placebo player score divided by SD_true of the real score (SD_obs·√rel_real, V4 main).
  **PASS if its 90% CI lies inside ±√s.**
- **(ii) Artefact reliability.** a = rel_placebo·Var_placebo / (rel_real·Var_real). Var is the across-player variance of
  the player score, so a is the share of the real score's true-score variance that situation alone reproduces.
  **PASS if the one-sided 95% upper bound of a is < s.**
- If the CI of rel_real includes 0, V2 is not evaluable, and V4 fails.

**V3. Risk neutrality.** Unit: real passer in the player set; Spearman, as `pl_corr`.
- ρ_true(X) = ρ(player score, player mean X) / √(rel_S·rel_X). rel = split-half Spearman-Brown reliability on ranks,
  main split, main n_min.
- Two X: SkillCorner xPass (`xpass_completion` of the pass) and the chosen P_ij (our model).
- **PASS if, for both X, the 90% BCa CI of ρ_true lies inside (−√s, +√s).**
- Diagnostic: pass-level Spearman of the score vs xPass, vs P_c and vs distance.
- Assumption: true skill is uncorrelated with appetite across players (decision 6 in section 9).

**V4. Reliability (G2).** Unit: real passer.
- Split-half Spearman-Brown reliability for two designs: period 1 vs period 2 (main), and odd vs even matches.
- **PASS if the lower bound of the 95% BCa CI is > 0 in BOTH splits,** at the main n_min. Also reported at the 0.25 and
  0.75 n_min quantiles.
- O3 is fitted separately per half.

**V5. Predictive validity.** Unit: real passer; period split.
- Y_B = the player mean of `real_ev` over half-B passes: the realised value of the chosen pass (`STEP5_REAL_VALUE`).
- Model: OLS across passers, all variables standardised, equal weights:

  Y_B ~ S_A + xPass_A + EPV_A + ballx_B

  - S_A = the score on half A.
  - xPass_A, EPV_A = half-A player means of `xpass_completion` and `pass_epv_total`.
  - ballx_B = the half-B mean of `ball_x_ctx` (where the outcomes happen).
- b = the S_A coefficient, averaged over the two directions A→B and B→A.
- **PASS if the 95% BCa CI of b is > 0.**
- Not evaluable for all options (n/e, as in the G3-EPV amendment) if the split-half reliability of Y residualised on the
  controls has a CI lower bound ≤ 0.
- Diagnostic of the real risk premium: the xPass_A coefficient in the model without S_A. A value < 0 means riskier
  players obtain more real value.
- Sensitivity: the odd/even split.

**V6. Blind expert review with animation.** An expert check, NOT a test (review-with-animation rule).
- **Cases.** `STEP5_V7_V6_CASES` passes for the selected option and the O0 baseline, drawn with seed
  `STEP5_V7_CASE_SEED` from these strata:
  - the top and bottom pass-level deciles of the selected score;
  - the passes where the selected score and D v5 disagree most: the two largest percentile-difference deciles, both
    signs.
- **What Gerard sees.**
  - A tracking animation of each case: ball, 22 players, real outcome, before and after the pass (`step5_animate.py`
    defaults).
  - The option overlay **without any EV, score or label**, in shuffled order.
  - He rates each choice as poor, reasonable or good before any score is revealed.
- **Statistic.** Quadratic-weighted Cohen κ between his rating and the score tercile, with a case-bootstrap CI, for the
  selected option and for O0.
- No pass/fail. A κ(selected) − κ(O0) with CI < 0 is flagged for discussion; it does not override section 5.

### 5. Selection rule (single, declared now)

1. **Battery validity (controls, section 7).** If O0 does not behave as predicted on V1a (pass) and V1b (fail), V1 is
   declared uninformative. No option is selected; consult.
2. **Candidate.** An option that passes V1 (a and b), V2 (i and ii), V3 (both X) and V4 (both splits).
3. **One candidate.** It is selected.
4. **Several candidates.** Select the highest V5 b.
   - If the CI of the paired difference to the best includes 0, or V5 is n/e: the highest V4 reliability (period).
   - If that difference CI also includes 0: the fewest learned components, in the order O5 < O1 < O2 < O4 < O3.
5. **Near-candidate.** An option that passes V1, V2, V4 and V5 but fails V3 is reported as a near-candidate. It is
   **not** selected automatically: V3 also fails a valid score if skill and appetite are correlated in the population.
   Consult.
6. **No candidate.**
   - No decision-quality score is published.
   - D v5 stays as "decision value including risk appetite", with the v6 caveat.
   - The per-test table is reported. **No threshold is relaxed post hoc.**
   - A new option requires a new dated pre-registration (v8).
7. **Robustness of the choice.** The selection is repeated at every grid point of section 8. It is "robust" if the same
   option is selected at all of them; otherwise the settings that flip it are listed.

### 6. Unit, CI and threshold summary

| test | unit | statistic | CI | pass |
|---|---|---|---|---|
| V1a | synthetic passer (paired) | Δ_skill(g), g = lo/med/hi; mean Kendall τ(β, score) | 95% percentile over R replicates × match bootstrap | all > 0 |
| V1b | synthetic passer (paired) | r0 = (S_b − S_c)/Δ_skill(med); r1 at m = 1 | 90% (TOST) | inside ±√s |
| V2 (i) | real passer, placebo choices | mean / SD_true(real) | 90% (TOST) | inside ±√s |
| V2 (ii) | real passer, placebo choices | artefact share a | one-sided 95% upper | < s |
| V3 | real passer | ρ_true vs mean xPass and vs mean chosen P | 90% BCa (TOST) | inside ±√s, both |
| V4 | real passer | split-half SB reliability, period and odd/even | 95% BCa | lower > 0, both |
| V5 | real passer | b = coefficient of S_A on Y_B, with controls | 95% BCa | lower > 0 (tiebreak only) |
| V6 | case | weighted κ | case bootstrap | none (expert check) |

### 7. Prediction for the baseline O0 (D v5), declared now

| test | prediction | reason |
|---|---|---|
| V1a | PASS | an EV-based score recovers EV-defined skill (positive control) |
| V1b | **FAIL**: r0 > +√s, so the seeker scores above the averse agent | best-EV = riskiest option in 18.9% of passes vs 5.1% of chosen options (v6.3); V_s is anticorrelated with p |
| V2 | PASS | E_π[D] = 0 by construction; the situation artefact is expected to be small |
| V3 | **FAIL**, both X | player ρ vs xPass −0.51/−0.59 at rel 0.55: \|ρ_true\| is far above 0.316 |
| V4 | PASS | v5 G2 0.551 [0.449; 0.701] (period) |
| V5 | low confidence: the CI of b includes 0, or n/e | EPV-added had split-half reliability 0.18 (no power) |

If O0 passes V1b or fails V1a, the battery is invalid (section 5, step 1).

### 8. Sensitivity plan for every REGLA

Every grid point reruns the battery and the selection (section 5, step 7).

| constant | main | grid | what it changes |
|---|---|---|---|
| `STEP5_V7_EQ_SHARE` (s) | 0.10 | 0.05, 0.20 | every equivalence margin (V1b, V2, V3) |
| `STEP5_V7_TOST_ALPHA` | 0.05 | 0.025, 0.10 | the TOST CI width |
| `STEP5_V7_V1_RISK_Q` | (0.10, 0.90) | (0.05, 0.95), (0.25, 0.75) | the appetites of agents b/c |
| `STEP5_V7_V1_BETA_MULT` | (0.5, 1, 2) | (0.25, 1, 4) | the agents' skill levels |
| `STEP5_V7_V1_TRUTH` | EV main | EV_zone | the value the skilled agents follow |
| `STEP5_V7_V5_CONTROLS` | xPass_A, EPV_A, ballx_B | without ballx_B; with mean real_ev_A added | the V5 controls |
| `STEP5_V7_SPLIT_V5` | period | odd/even | the V5 split |
| `STEP5_V7_NMIN_Q_MAIN` | 0.5 | 0.25, 0.75 | the player set |
| `STEP5_V7_O3_VAR` (model form) | three-point variance | SD instead of variance | the O3 risk term |
| `STEP5_V7_O4_FEAS` (model form) | independent inclusion with P_exec | inclusion = 1 (plain regret) | O4 |
| `STEP5_V7_O6_RULE` | L1 and L2 must pass | L2 only | the O6 adoption |
| `STEP5_V7_V6_CASES`, `STEP5_V7_CASE_SEED` | 24, 20261022 | none (TABLE_ONLY / recorded) | the review only |

LEARNED components are fitted out of fold wherever they enter a score:
- the O2 margin α;
- the O3 penalty and θ;
- the O5 spline df;
- π′ of O1;
- σ_EV, σ_ℓ, σ_P, σ_V;
- γ_lo, γ_med, γ_hi and β̂0.

Each is reported with its grid profile. A value at a grid edge is reported as misspecification; the grid is not moved.

### 9. Design decisions taken in this pre-registration (for approval)

1. One share s sets every margin, on the true-score scale.
2. V1b is a TOST equivalence test, not "CI includes 0". With many replicates any tiny bias would fail the original
   test; with few, noise would pass it.
3. V1b is also required at skill m = 1 (r1).
4. The agents' appetites are calibrated to the real quantiles of excess risk, around the median player.
5. The skill scale comes from the real population's EV sensitivity.
6. V3 assumes skill ⟂ appetite; hence the near-candidate clause.
7. V5 controls for ballx_B and averages both directions.
8. V2 uses each option's own reference model.
9. O6 adoption uses only the step 4 L1/L2 tests.
10. O5 is eligible for selection.

### 10. NOT decided here

- The V(s) model (stays step 4 v3), P(success) (C7), P_exec and p_ge (v5), and the option set.
- The full-pitch destination surface (`step3v8_surface.md` §3), beyond the O6 loss value.
- The support verdict and its form (plan step 6).
- Whether the O3 risk appetite is published as an output, and how it is worded.
- The project headline wording and the README.
- The SkillCorner question (extrapolation error scenarios, step 7).
- The body-pose chapter.
- Fixing the hard-coded `QN_MAIN = 0.5` in `step5_gate.py:340` and `:936`. v7 reads `STEP5_V7_NMIN_Q_MAIN` instead.
- Any threshold of the G1–G4 gate (unchanged).

<!-- V7 RESULTS BELOW WILL BE WRITTEN BY THE PLAN-STEP-4 IMPLEMENTATION; NOTHING ABOVE MAY CHANGE WITHOUT A DATED AMENDMENT -->


## v7.1 Amendment to pre-registration (20-10-2026, before any v7 computation)

**Numbers seen before writing this amendment: none of v7.** No v7 option, battery, agent, placebo or null statistic had
been computed. The only numbers in view are the v5/v6 results already above (G2 of D, D~xPass, best-EV-is-riskiest
shares) and the column names of the caches. v7.0 is kept as written. This section replaces the parts named below; where
v7.1 is silent, v7.0 applies.

**Why.** v7.0 fixed absolute neutrality margins (s = `STEP5_V7_EQ_SHARE` = 0.10, ±√s, TOST at `STEP5_V7_TOST_ALPHA`)
and hand-picked agent levels (`STEP5_V7_V1_RISK_Q` = (0.10, 0.90), `STEP5_V7_V1_BETA_MULT` = (0.5, 1, 2)). None of these
has a data answer to "why this value and not another". v7.1 removes them:
- selection becomes comparative;
- chance levels come from a placebo null;
- agent levels come from the real population.

### A1. Comparative selection

Replaces v7.0 §5 steps 2-5, the V1b/V2/V3 pass column of §6, and the `EQ_SHARE` / `TOST_ALPHA` rows of §8.

1. **Battery validity.** O0 (D v5) must pass V1a in **both** truths (A4). It must also be **beyond chance** on V1b (A2)
   in at least the main truth. Otherwise V1 is declared uninformative: no option is selected; consult.
2. **Eligible.** An option is eligible if it passes:
   - V1a in both truths (A4): the 95 % percentile CI of every Δ_skill(g) is > 0, and so is the CI of the mean Kendall τ;
   - V2 (A2.5);
   - V4 (v7.0, unchanged): the lower bound of the 95 % BCa CI of the split-half reliability is > 0 in both splits.
3. **Bias statistic (V1b).** For truth t ∈ {main, alt} (A4):
   - r0_t = (S(b) − S(c)) / Δ_skill,t(med), where S(b) and S(c) are the no-skill seeker and averse agents;
   - r1_t = (S(β̂0_t, lo) − S(β̂0_t, hi)) / Δ_skill,t(med), the same comparison at population-typical skill;
   - Δ_skill,t(med) = S(β̂0_t, med) − S(0, med).
   - **bias = the maximum of |·| over {r0, r1} × {main, alt}**, computed per replicate. This is the worst case over
     both truths, so an option cannot win by being neutral only under our own V.
4. **Ranking without a threshold.** All options are evaluated on the **same** R replicates. They use common random
   numbers: the same match-bootstrap draw, and the same uniform draws for the agents' choices.
   - P_win(k) = the share of replicates in which option k has the smallest bias among the eligible options.
   - Leader = argmax P_win.
   - The paired difference d_kj = bias_k − bias_j is computed per replicate.
   - The leader **wins outright** if, for every other eligible option j, the `STEP5_CI_LEVEL` percentile CI of
     d_leader,j lies entirely below 0.
   - Otherwise there is a tie. The **tied set** is the leader plus every option whose paired-difference CI with the
     leader includes 0. The tied set goes to V5.
   - No new constant: the only level used is the existing `STEP5_CI_LEVEL` (REGLA, 0.95).
5. **V5: veto and tie-break.** V5 is as in v7.0 §4: Y_B ~ S_A + xPass_A + EPV_A + ballx_B, both directions, BCa.
   - **Veto.** An option (winner or tied) is vetoed if V5 is evaluable and the lower bound of the 95 % BCa CI of b is
     ≤ 0. That is, it does not predict later real value beyond SkillCorner xPass and EPV. If the winner is vetoed, the
     win passes to the next option by P_win.
   - **Tie-break.** Among the tied options that are not vetoed, the highest b wins. If the paired-difference CI of b
     includes 0, the highest V4 reliability (period) wins. If that CI also includes 0, `STEP5_V7_TIE_ORDER` decides
     (unchanged).
   - If V5 is not evaluable (v7.0 n/e rule), it neither vetoes nor breaks ties. This is reported.
6. **No eligible option, or all vetoed.** As v7.0 §5 step 6: no decision-quality score is published, and nothing is
   relaxed post hoc.
7. **V3 becomes informative.** V3 (real-data neutrality) is reported with the null of A2 and the disattenuated ρ_true,
   but it is no longer pass/fail. On real data it cannot separate risk credit from a real skill–appetite correlation
   (v7.0 decision 6). The near-candidate clause (v7.0 §5 step 5) is withdrawn.
8. Robustness (v7.0 §5 step 7) is kept, over the grids of A5.

### A2. Placebo null as the chance reference

Replaces every ±√s margin and every TOST.

1. **Placebo draws.** In each replicate, the chosen option of every real pass is replaced by a draw from the option's
   own reference model (as v7.0 V2): π for O0, O2, O4 and O5; π′ for O1; the population model for O3.
2. **Null of V1b.** Two independent reference-model agents, a1 and a2, choose on the same real passes. Each is the v7.0
   agent (a) of the option's own reference.
   - Null bias = |S(a1) − S(a2)| / Δ_skill,t(med), with the same denominator as the observed bias.
   - Its distribution over the R replicates is the chance level of V1b at the real sample size. It does not shrink as
     R grows, because each replicate gives one value.
3. **Null of |ρ(score, risk)| (V3).** The score comes from placebo draw r and the risk from an **independent** placebo
   draw r′. Both are aggregated per real passer of the player set. This gives the chance level of |ρ| for the real
   player set. Risk X is each of:
   - xPass (option-level `sc_xpass_completion`);
   - chosen P;
   - excess risk ℓ_c − E_π[ℓ].
   - Diagnostic (not a null): the **same-draw** placebo ρ(score, risk). Placebo choices carry no appetite, so for a
     score that credits risk mechanically this ρ is still ≠ 0. It measures that coupling directly.
4. **Reporting.** For each statistic:
   - the percentile of the observed median (over replicates) within the null distribution;
   - the observed and null 2.5 %, 50 % and 97.5 % points.
   - "Beyond chance" means that the observed median exceeds the `STEP5_CI_LEVEL` quantile of the null. This label is
     used only for the O0 control (A1.1); selection uses A1.4.
5. **V2 rule without margins.** Replaces the v7.0 V2 (i) and (ii) pass rules.
   - (i) Centring: the 95 % percentile CI of the mean placebo player score includes 0. A score centred on its own
     reference meets this exactly in expectation, so a failure means a bug or a reference mismatch.
   - (ii) Artefact: a = rel_placebo·Var_placebo / (rel_real·Var_real), as in v7.0. PASS if the one-sided 95 % upper
     bound of a is < 1, i.e. situation alone does not reproduce all of the real score's reliable variance. a is also
     reported as a number, to compare options.
   - If the CI of rel_real includes 0, V2 is not evaluable and the option is not eligible (as v7.0).

### A3. Synthetic agents of V1 without hand-set numbers

Replaces `STEP5_V7_V1_RISK_Q` and `STEP5_V7_V1_BETA_MULT`. The agent form is unchanged:
Pr_T(j | i) ∝ π_ij · exp(β_T·ẽ_ij − γ_T·ℓ̃_ij), with pooled within-pass SDs.

1. **Appetite: the full observed range of true appetite.**
   - Excess risk of passer k: x_k = the mean over k's passes of ℓ_c − E_π[ℓ]. Its sampling variance is v_k = s_k²/n_k.
     Computed for the passers of the player set (n_min as v7.0).
   - Empirical-Bayes shrinkage (normal–normal). τ² comes from the DerSimonian–Laird moment estimator, and
     x̃_k = μ̂ + τ²/(τ² + v_k)·(x_k − μ̂). Shrinkage removes the sampling-noise inflation of the raw extremes.
   - Targets: seeker = max_k x̃_k, averse = min_k x̃_k, median = median_k x̃_k.
   - γ_lo, γ_med and γ_hi are solved by a monotone 1-D root search, so that the β = 0 agent's mean excess risk equals
     each target.
   - Why the full range and not a quantile: the agents should span every appetite that a real player in this data
     shows, with no percentile to choose. So no [REGLA] percentile is needed.
   - If τ² = 0 (no true spread), V1b is not evaluable; this is reported.
2. **Skill: the population sensitivity and its real spread.**
   - β̂0_t = the coefficient of ẽ_t in a conditional logit of the real choices, with offset log π and a free ℓ̃ term.
     Its CI comes from the match bootstrap (`STEP5_BOOT_B`). The fold-wise estimates (`STEP4_FOLDS_CSV`) are reported
     as an out-of-fold stability check.
   - Per-passer β_k,t: the same conditional logit, fitted per passer of the player set (β and the ℓ̃ coefficient free,
     offset log π). Its SE comes from the observed information. EB shrinkage as in 1 gives β̃_k,t.
   - Skill levels: {0, β_min,t, β̂0_t, β_max,t}.
     - β_min,t = min_k β̃_k,t. If it is ≤ 0, it is dropped and this is reported.
     - β_max,t = max_k β̃_k,t.
     - "med" in Δ_skill(med) and r1 is β̂0_t; "hi" in V1a is β_max,t.
   - Sensitivity (learned, not a rule): V1 re-run with β̂0_t at its 95 % CI ends.
   - Fallback (kept from v7.0). If the CI of β̂0_t is ≤ 0, β̂0_t is set so that the (β, γ_med) agent's share of
     chosen = max EV_t equals the real share. β_min and β_max then come from the per-passer fits only if their EB
     τ² > 0. Otherwise V1a is not evaluable for that truth.
3. **Agent types per truth.**
   - (a), (b), (c) and (a′) as in v7.0. They have β = 0, so both truths share them.
   - Plus 3 skill levels (β_min, β̂0, β_max) × {γ_lo, γ_med, γ_hi}.
   - The Kendall τ of V1a is taken over the four levels {0, β_min, β̂0, β_max}.

### A4. Circularity check: V1 twice

Replaces `STEP5_V7_V1_TRUTH`.

- **(i) Main truth.** The skilled agents maximise `EV_ev`, the v5 main EV (step 4 V v3, SkillCorner-distilled).
- **(ii) Alt truth.** The skilled agents maximise `EV_zone`: column `EV_zone` of
  `outputs/cache/step5v5_option_outputs.parquet`.
  - This is the v5 zone variant. It uses the Zsmooth zone table instead of the step 4 V model, with the same option
    set, P_exec and p_ge.
  - It was chosen over `EV_alt` (v6, `step5v6_final_option_values.parquet`) for three reasons:
    - it is in the same v5 option cache;
    - v7.0 already named it as the sensitivity;
    - its V is a smoothed zone table, with no SkillCorner distillation and no step 4 model.
  - Limit: both alternatives share P_exec·p_ge with the main EV. So (ii) is independent of V, not of P.
  - `EV_alt` is run as an informative third truth when available.
- An option must pass V1a in both truths (A1.2). Its bias is the worst case over both (A1.3).
- The score under test does not change with the truth: D always uses `EV_ev`. Only the agents' target changes.

### A5. Sensitivity plan

Replaces the v7.0 §8 rows that referred to removed constants.

| constant | main | grid / check |
|---|---|---|
| `STEP5_CI_LEVEL` (ranking ties and the chance label) | 0.95 | 0.90, 0.99 |
| `STEP5_V7_V1_TRUTHS` | (EV_ev, EV_zone) | + EV_alt (v6) as a third truth |
| `STEP5_V7_EB_FORM` (shrinkage model form) | normal–normal, DL τ² | no shrinkage (raw extremes) |
| `STEP5_V7_V5_VETO` | b lower 95 % BCa ≤ 0 → veto | 90 % BCa |
| `STEP5_V7_V2_RULE` | (i) CI ∋ 0; (ii) upper(a) < 1 | a reported for all options |
| `STEP5_V7_NMIN_Q_MAIN`, `STEP5_V7_V5_CONTROLS`, `STEP5_V7_SPLIT_V5`, model forms O3/O4/O6 | v7.0 | v7.0 |

**Learned** (each with a procedure, not a rule):
- γ_lo, γ_med and γ_hi;
- β̂0_t and its CI;
- β_min,t and β_max,t;
- the τ² of both EB fits;
- the pooled SDs;
- the null distributions.

**Deprecated** (kept in `params.py`, marked): `STEP5_V7_EQ_SHARE`, `STEP5_V7_TOST_ALPHA`, `STEP5_V7_V1_RISK_Q`,
`STEP5_V7_V1_BETA_MULT`, `STEP5_V7_V1_TRUTH`, `STEP5_V7_SELECT`.

### A6. Prediction for O0 (D v5) under v7.1, declared now

| test | prediction |
|---|---|
| V1a, both truths | PASS (positive control) |
| V1b bias, main truth | **beyond chance** (seeker > averse): this is the negative control |
| V1b bias, alt truth | beyond chance, same direction |
| V2 | PASS (i) and (ii) |
| V3 | \|ρ\| vs xPass and vs P beyond chance; same-draw placebo ρ ≠ 0 (mechanical risk credit) |
| V4 | PASS (v5 G2) |
| V5 | low confidence (CI of b includes 0, or n/e) |

If O0 is not beyond chance on V1b (main truth) or fails V1a, V1 is not informative (A1.1).

**FROZEN 20-10-2026.** Nothing in v7.1 changes after this line. v7 results go below.


## v7.2 Baseline (D v5)

**Script.** `scripts/step5_v7_battery.py`. Every constant is read from `params.py`.
- Learned values: `outputs/step5_v7_constants.csv`.
- Run of 20-10-2026: R = 200 replicates, B = 1000. Total 302 s.
- Files: `outputs/step5_v7_baseline_*_R200.csv` and `outputs/step5_v7_baseline_R200.log`.
- Pretest: R = 10, B = 10, 8 s. Its numbers are not reported.
- Only the baseline was run: O0 = D v5 (main) and Dpct v5 (informative). O1–O6 are not implemented.

**Status: PRELIMINARY.** The Monte Carlo check of `STEP5_V7_REPS` failed at R = 200. The MC SE of a CI bound must be
below 1/10 of the CI half-width, and 90 % of the bounds need about 1 100 replicates.
- `STEP5_V7_REPS` is raised to 2000 (NUMERIC). The run is estimated at about 13 min, because one replicate takes
  0.25 s and the β̂0 bootstraps take 250 s.
- Pending, to be run by Gerard in cmd:
  `cd <REPO> && python scripts\step5_v7_battery.py > outputs\step5_v7_baseline.log 2>&1`
- The verdicts below are far from their decision points, but their exact CI bounds change at R = 2000.

### Erratum and implementation notes (written after the R = 200 run; these do not change the frozen rules)

1. **Seeker sign (v7.1 A3.1).** x_k = mean(ℓ_c − E_π[ℓ]), so a low x means a riskier choice. v7.0 calibrated the
   seeker to the low quantile. v7.1 A3.1 wrote "seeker = max", which is a sign slip. The code uses seeker = min x̃ and
   averse = max x̃.
   - Effect: only the sign of r0 and r1 changes, and the lo/hi labels of Δ_skill swap. The bias (|·|), V1a and the
     Kendall τ are unchanged.
   - The slip was noticed in the pretest, from the sign of γ, before the full run.
2. **Dpct centring.** Dpct is centred on its own reference, Dpct − E_π[Dpct], as v7.0 §2 requires. The raw Dpct has
   E_π ≈ 0.5. D is already centred, because E_π[D] = 0. The cache values are reproduced exactly before centring
   (max error 7e-16).
3. **Null asymmetry.** The observed bias is a maximum over 4 terms ({r0, r1} × truths). The frozen null (A2.2) is a
   maximum over 2 terms (two reference agents × truths), which tilts the comparison toward "beyond chance".
   - The like-for-like rows |r0| main and |r0| alt are reported too.
   - They are beyond chance on their own, so the control does not rest on this tilt.
4. **xPass coverage.** The option-level `sc_xpass_completion` is missing for 109 504 of the 150 628 options in the sets,
   and for 842 real choices. So the xPass null averages only over placebo choices that have xPass. The P and
   excess-risk nulls have full coverage.
5. **V2 (ii) is unstable.** The artefact ratio a = rel_placebo·Var_placebo / (rel_real·Var_real) is computed per
   replicate. With bootstrap weights and the fixed player set, rel_real is ≤ 0 in 3.5 % of the D replicates, so the
   upper tail of a explodes. V4's BCa CI of rel_real (period) excludes 0, so V2 stays evaluable.
6. **Not yet implemented:**
   - the unpaired V1 variant (v7.0);
   - `EV_alt` as a third truth;
   - V1 at the β̂0 CI ends;
   - the `STEP5_CI_LEVEL` grid (0.90 / 0.99).

### Learned agent levels (player set: 111 passers with ≥ 21 passes in both periods; 12 140 passes)

| quantity | value |
|---|---|
| pooled within-pass SD: logit P / EV main / EV_zone | 1.794 / 0.01431 / 0.01212 |
| passer excess risk: raw range; EB τ² | [−0.334; 0.947]; 0.0316 |
| EB targets seeker / median / averse (x̃) | 0.068 / 0.459 / 0.774 |
| γ seeker / median / averse | −0.062 / −0.470 / −0.907 |
| β̂0 main [95 % CI]; fold estimates | 0.591 [0.548; 0.636]; 0.595, 0.596, 0.598, 0.609, 0.582 |
| β̂0 EV_zone [95 % CI]; fold estimates | 0.506 [0.460; 0.556]; 0.599, 0.551, 0.483, 0.398, 0.516 |
| per-passer β, EB τ²; range of β̃ (main) | 0.0529; [0.337; 1.042]; 111/111 fits converged |
| per-passer β, EB τ²; range of β̃ (EV_zone) | 0.0479; [0.244; 0.892]; 111/111 fits converged |

- All γ are < 0. Every agent, even the seeker, prefers safer options than π does. This matches real players, who are
  safer than π on average (v6.3).
- β_min is > 0 in both truths, so the four skill levels {0, β_min, β̂0, β_max} are all used.

### Results (median [95 % percentile CI over R = 200]; null = A2)

| test | D v5 | Dpct v5 (info) |
|---|---|---|
| V1a Δ_skill seeker / median / averse, main | 0.00370 / 0.00329 / 0.00289, all CI > 0 | 0.093 / 0.084 / 0.074, all CI > 0 |
| V1a Δ_skill, EV_zone | 0.00288 / 0.00260 / 0.00231, all CI > 0 | 0.077 / 0.071 / 0.065, all CI > 0 |
| V1a Kendall τ, main / EV_zone | 0.73 [0.69; 0.77] / 0.66 [0.60; 0.71] | 0.63 [0.56; 0.68] / 0.58 [0.51; 0.63] |
| **V1a (both truths)** | **PASS** | **PASS** |
| r0 main (seeker − averse, no skill) | +0.24 [0.07; 0.39] | +0.63 [0.37; 0.89] |
| r1 main (at β̂0) | +0.49 [0.37; 0.67] | +0.87 [0.59; 1.19] |
| r0 / r1, EV_zone | +0.29 [0.08; 0.54] / +0.52 [0.34; 0.73] | +0.72 [0.45; 1.07] / +0.88 [0.60; 1.29] |
| **V1b bias (worst case)** vs null q95 | **0.55** [0.40; 0.74] vs 0.20: percentile 1.00, **beyond chance** | 0.94 vs 0.24: percentile 1.00, beyond chance |
| \|r0\| main / EV_zone vs null q95 | 0.24 vs 0.17 (pct 0.995) / 0.29 vs 0.20 (pct 0.99) | 0.63 vs 0.21 / 0.72 vs 0.24 (pct 1.00) |
| V2 (i) mean placebo / SD_true | −0.02 [−0.40; 0.33]: PASS | 0.00 [−0.26; 0.21]: PASS |
| V2 (ii) artefact a, one-sided 95 % upper | 2.82: **FAIL** (< 1 required; see note 5) | 0.40: PASS |
| V3 ρ vs xPass (null q95 of \|ρ\|) | −0.55 [−0.64; −0.43] (0.21): pct 1.00 | −0.33 (0.18): pct 1.00 |
| V3 ρ vs chosen P | −0.54 (0.19): pct 1.00 | −0.33 (0.17): pct 1.00 |
| V3 ρ vs excess safety ℓ_c − E_π ℓ | −0.45 (0.19): pct 1.00 | −0.52 (0.21): pct 1.00 |
| V3 same-draw coupling (xPass / P / excess) | −0.07 / −0.02 / −0.06, CIs include 0 | −0.04 / −0.02 / −0.14 |
| V4 rel period [95 % BCa] | 0.551 [0.449; 0.701]: PASS | 0.556 [0.397; 0.744]: PASS |
| V4 rel odd/even | 0.529 [0.237; 0.776]: PASS | 0.507 [0.279; 0.775]: PASS |
| V5 b | −0.003 [−0.137; 0.061] | 0.019 [−0.085; 0.076] |
| V5 evaluability: rel of residualised Y_B | 0.10 [−0.27; 0.46]: **n/e** | n/e (same Y) |

- The disattenuated ρ_true is about −1.0 for D (vs xPass −1.01 [−1.33; −0.79]). Values beyond −1 occur because the
  rank reliabilities are noisy, so it is not interpreted beyond "near −1".

### Comparison with the pre-registered predictions (v7.1 A6)

| test | predicted | observed (R = 200) |
|---|---|---|
| V1a, both truths | PASS | PASS ✔ |
| V1b, main | beyond chance, seeker > averse | beyond chance (pct 1.00), r0 > 0 ✔ |
| V1b, EV_zone | beyond chance, same direction | ✔ |
| V2 | PASS (i), (ii) | (i) ✔; (ii) **FAIL**, driven by the unstable ratio (note 5) ✘ |
| V3 | beyond chance; same-draw coupling ≠ 0 | beyond chance ✔; coupling ≈ 0 ✘ (D does not credit *random* risk variation, only systematic appetite) |
| V4 | PASS | PASS, both splits ✔ |
| V5 | low confidence or n/e | n/e ✔ |

**Battery control (A1.1): V1 is informative.** D v5 passes V1a in both truths and is beyond chance on V1b, so the
battery separates skill from appetite on the real option sets. With truth = EV_ev, the no-skill seeker scores
+0.24 Δ_skill above the no-skill averse agent; at typical skill the gap is +0.49 Δ_skill.
- D v5 is **not eligible** under v7.1, for two reasons:
  - it is the risk-biased baseline (the bias is beyond chance);
  - V2 (ii) fails on the frozen ratio.
- Dpct is more biased than D: worst-case bias 0.94 against 0.55.

**Open problem for the options stage (not a rule change).** The frozen V2 (ii) ratio has an unbounded upper tail
whenever rel_real comes near 0 in a replicate. Every option will meet this, so it needs a decision before O1–O6:
- either a dated v7.3 amendment, for example a = rel_placebo·Var_placebo / (rel_real·Var_real) with rel_real taken
  from V4's full-sample point estimate;
- or a different statistic.


## v7.3 Amendment (20-10-2026, before any O1–O6 computation)

**Numbers seen before writing this amendment.**
- The v7.2 baseline at R = 2000 (`outputs/step5_v7_baseline.log`, `outputs/step5_v7_baseline_summary.csv`), for O0 = D v5
  and Dpct v5 only. In particular:
  - V1b bias of D 0.554 [0.398; 0.754] vs null q95 0.234;
  - D|V2_a [−3.35; 2.99] and D|V3_excess_rho_true (lower bound −2.2), both failing the MC check;
  - V5 n/e: the reliability of residualised Y_B is 0.10 [−0.27; 0.46];
  - β̂0 of EV_zone per fold 0.40–0.60.
- The timing pretest of the code below: R = 10, B = 10. Its numbers are not reported. It also showed the per-fold β̂0 of
  EV_alt and the fold-heterogeneity Q of all three truths, which are properties of the truths, not of any option.
- **No O1–O6 number exists.** No option is implemented.

v7.0, v7.1 and the v7.2 erratum are kept. This section replaces only the parts named below; where v7.3 is silent,
v7.1 (and then v7.0) applies.

**Naming.** In v7.2 the truth EV_zone was labelled "alt". From v7.3 on: **main** = `EV_ev`, **zone** = `EV_zone`,
**alt** = `EV_alt` (v6).

### A1. V2 (ii) without a ratio

Replaces the v7.1 A2.5 (ii) rule.

- **Statistic.** Per replicate, dA = rel_placebo·Var_placebo − rel_real·Var_real.
  - Each term is the reliable (true-score) between-player variance of the player score: split-half Spearman–Brown
    reliability times the across-player variance. These are the same quantities as the numerator and the denominator of
    the v7.0 ratio a.
- **PASS** if the one-sided upper `STEP5_CI_LEVEL` percentile of dA over the R replicates is < 0. In words: situation
  alone (placebo choices) reproduces less reliable variance than the real choices.
- **Why a difference.** The hypothesis is that of v7.1, a < 1 ⇔ dA < 0 whenever rel_real·Var_real > 0. The ratio put a
  noisy, sign-changing quantity in the denominator, so its tails were unbounded: D|V2_a [−3.35; 2.99] failed the MC
  check. The difference has no denominator, and its sampling error is the sum of two bounded errors.
- **Why not a paired CI of reliabilities.** rel_placebo − rel_real compares reliabilities, not variance. A score can
  have a reliable placebo component that is tiny in variance, so it would fail for no reason. The v7.0 question was
  about the share of variance.
- **No margin.** The comparison is with 0, at the existing level `STEP5_CI_LEVEL`.
- **Reported.** The ratio of the replicate medians of the two terms, as a descriptive share. It is never used in a
  rule.
- (i) is unchanged (v7.1 A2.5 (i)).

### A2. V3 informative, without disattenuation

Replaces the ρ_true of v7.0 V3 and v7.1 A1.7.

- **Reported.** The raw player Spearman ρ(score, risk) for xPass, chosen P and excess risk, with its percentile in the
  placebo null (v7.1 A2.3), and the same-draw coupling.
- The split-half rank reliabilities of the score and of each risk X are reported in separate columns. They are never
  divided into ρ.
- **Why.** ρ/√(rel_S·rel_X) is unbounded: it gave |ρ| > 1 and failed the MC check (D|V3_excess_rho_true, lower bound
  −2.2).
- V3 is not a rule since v7.1, so a bounded estimator would add a modelling choice for no decision. The raw ρ against
  the null of the same player set and aggregation is already a valid chance comparison: the null has the same
  attenuation.

### A3. Truths of V1: a third truth, usable truths, β̂0 uncertainty

Replaces `STEP5_V7_V1_TRUTHS` and parts of v7.1 A3.2 and A4.

**1. Three truths** (`STEP5_V7_V1_TRUTHS_V73`): main `EV_ev`, zone `EV_zone` and alt `EV_alt`.
- `EV_alt` is the column of `outputs/cache/step5v6_final_option_values.parquet`:
  P_exec·p_ge·V_alt_s + P_exec·(1 − p_ge)·V_alt_loss + (1 − P_exec)·V_alt_feas.
  - V_alt = shots for − against in a fixed window (learned xG), from tracking features. No SkillCorner EPV, no step 4 V
    model.
  - The code checks the formula (max error 0) and the one-to-one alignment with the v5 option set (155 720 rows).
- **What every truth shares.** All three truths use our P (P_exec·p_ge). The cache has no truth with an independent P:
  - SkillCorner `sc_xpass_completion` is missing for 109 504 of the 150 628 options in the sets;
  - every other P column is a variant of our step 3 model.
- **Limit of the control.** V1 shows whether a score rewards choosing well under three different values of success and
  loss, given our P. It **cannot** show neutrality if our P is miscalibrated in a way that correlates with risk. P was
  calibrated in step 3 (C7); this is not re-tested here.
- **How the truths differ in V.** main is SkillCorner-distilled (step 4 v3); zone is a smoothed zone table; alt is the
  shot-window value. So V1 is no longer circular in V.

**2. Usable truths** (`STEP5_V7_TRUTH_USABLE`).
- A truth is usable if O0 (D v5) passes V1a under it: this is the positive control.
- A truth that is not usable is reported. It leaves the eligibility rule and the worst case.
- **Why.** If no EV-based score can recover skill defined by a truth, that truth tests the truth, not the score. Without
  this rule it would veto every option.
- Sensitivity: all truths required.

**3. Eligibility and bias.**
- An option must pass V1a under **every usable truth**.
- Its bias is the worst case, max |·| over {r0, r1} × usable truths (v7.1 A1.3 with three truths).
- Selection (A4) picks the lowest worst-case bias. So the winner must pass V1a and be least biased across all
  available truths.

**4. β̂0 uncertainty** (`STEP5_V7_BETA0_PROPAGATION`).
- β̂0_t is refitted in every replicate, on that replicate's match-bootstrap weights (warm start), for each truth.
- The β̂0 agents, Δ_skill,t(med) and r1 use the replicate value. So the CIs of r1, the bias and the null include the
  uncertainty of β̂0.
- The match bootstrap resamples matches, so this uncertainty includes the between-match heterogeneity that shows up as
  the fold spread. EV_zone has per-fold values of 0.40–0.60. The Cochran Q of the fold estimates is logged as a
  diagnostic of that heterogeneity.
- The β̂0 CI is now the percentile of the R replicate refits. This replaces the separate B-resample loop of v7.1 A3.2.
- **Kept fixed:** β_min,t, β_max,t and γ (full-sample EB fits). Their uncertainty is not propagated, which is a stated
  limit.
- The replicate check `level_order_ok` logs whether β_min < β̂0^(r) < β_max holds in each replicate.
- Sensitivity: β̂0 fixed at the full sample, as in v7.2 (`--beta0-fixed`).
- v7.1 A3.2 "V1 at the β̂0 CI ends" remains a sensitivity. It is still not implemented.

### A4. V5 as diagnostic only; selection rule

Replaces v7.1 A1.5 and the `STEP5_V7_V5_VETO` / `STEP5_V7_TIE_ORDER` / `STEP5_V7_ELIGIBLE` rows.

- **V5 is a diagnostic** (`STEP5_V7_V5_ROLE_V73`). It has no veto and no tie-break. b and the reliability of
  residualised Y_B are reported for every score.
- **Why.**
  - Y_B does not depend on the option, so its reliability, 0.10 [−0.27; 0.46], stays n/e for every option.
  - No cost-free, more reliable outcome exists in the cache:
    - `real_ev` is the realised value of the chosen pass and is the current Y;
    - `succ` and `succ_minus_xpass` measure execution or risk, not decision value;
    - `pass_epv_total` and `xpass` are controls.
  - A possession-level outcome would be new step 4 work. That would be a v8 question, not an amendment.
  - **The report must say** that no selected score has been shown to predict later real value.
- **Selection rule** (`STEP5_V7_ELIGIBLE_V73`):
  1. Battery validity: as v7.1 A1.1, with "both truths" read as "main and zone". O0 must be beyond chance on V1b under
     the main truth. The beyond-chance label uses the symmetric null of A5.
  2. Eligible: V1a under every usable truth, V2 (i) and (ii) (A1), and V4 in both splits (v7.0).
  3. **Ranking pool = the eligible options plus O0** (`STEP5_V7_O0_COMPARATOR`). Leader and tied set are found as in
     v7.1 A1.4, on the worst-case bias of A3.3.
  4. **If O0 is the leader or is in the tied set, no new score is selected.** The question of v7 is whether a score
     removes risk credit relative to D. An option whose bias is not shown lower than D's, with a paired CI, has not done
     that. D v5 then stays with the v6 caveat (v7.0 §5 step 6).
  5. **Tie-break** inside a tied set without O0:
     - the highest V4 reliability (period), if its paired BCa difference CI excludes 0. It is computed on the common
       EngineJ bootstrap rows and reported for every pair;
     - otherwise `STEP5_V7_TIE_ORDER_V73` = (O5, O1, O4, O3).
     - [REGLA]: fewest learned components. The simpler score is preferred when the data cannot separate the options.
       This is a parsimony rule, not a data result, and the report must say so.
     - Sensitivity: the reverse order. The robustness clause (v7.0 §5 step 7) lists any flip.
  6. No eligible option other than O0, or O0 tied: as v7.0 §5 step 6. Nothing is relaxed post hoc.

### A5. Symmetric null of V1b

Replaces v7.1 A2.2.

- **The asymmetry.** The observed bias is a maximum over 2 × T terms ({r0, r1} × usable truths). The v7.1 null was a
  maximum over T terms only (v7.2 erratum 3). A maximum over more terms of the same noise is larger, so the comparison
  was tilted toward "beyond chance".
- **v7.3 null.** For each usable truth t, one null term per observed term:
  - **n0_t** = |S(a1) − S(a2)| / Δ_skill,t(med). a1 and a2 are two independent agents of the score's own reference.
    This mirrors r0, which also uses the same β = 0 pair in every truth.
  - **n1_t** = |S(m1_t) − S(m2_t)| / Δ_skill,t(med). m1 and m2 are two independent draws of the (β̂0_t, γ_med) agent.
    This mirrors r1, a difference between two agents at population skill.
  - Null bias = max over {n0_t, n1_t} × usable truths. It has the same term count, the same denominators and the same
    replicate.
- **Like-for-like percentiles.** |r0|_t vs n0_t and |r1|_t vs n1_t are also reported.

### A6. Score interface; O2 excluded

**Interface.** `scripts/step5_v7_battery.py` evaluates a list of `ScoreSpec` and knows no option. A spec has:
- `pass_score(d, c)`: the score of option index c[i] on every pass, centred on the score's own reference;
- `ref(d)`: the reference choice probabilities, used for the placebo and the n0 null;
- `ref_key`, the `option` label and the `role` (`rank` or `info`);
- an optional `player_score` hook for player-level scores such as O3.
  - For V1–V3 and V4, the battery calls the hook with the bootstrap weights and the unit and half indices.
  - V5 for hooked scores is reported as not computed. It is a diagnostic only (A4).

**Plugging in options.** O1, O3, O4 and O5 are added by a module `scripts/step5_v7_options.py` exposing
`build(d, ctx) -> list[ScoreSpec]`, without editing the battery.
- Each option uses its own reference: π′ for O1, the population model for O3, π for O4 and O5.
- The pretest checks the hook: a hooked copy of D must reproduce D exactly in every replicate statistic and in V4.

**O2 is EXCLUDED** (`STEP5_V7_O2_STATUS`).
- The deterministic version needs a margin α. The probabilistic version needs per-option standard errors of P
  (P_exec, p_ge). The cache has none.
- `V_success_v4j_se` exists for V_s only.
- `STEP5_V7_O2_ALPHA_GRID` is deprecated, and O2 leaves the tie order.

### A7. Constants (`params.py`) and sensitivity

| constant | tag | main | sensitivity |
|---|---|---|---|
| `STEP5_V7_V1_TRUTHS_V73` | REGLA | main, zone, alt | drop alt (= v7.1) |
| `STEP5_V7_TRUTH_USABLE` | REGLA | usable iff O0 passes V1a | all truths required |
| `STEP5_V7_BETA0_PROPAGATION` | REGLA (model form) | refit per replicate | β̂0 fixed (`--beta0-fixed`) |
| `STEP5_V7_NULL_V73` | REGLA | 2 × T null terms | like-for-like rows reported |
| `STEP5_V7_V2_RULE_V73` | REGLA | upper `STEP5_CI_LEVEL` percentile of dA < 0 | `STEP5_CI_LEVEL` 0.90 / 0.99 |
| `STEP5_V7_V3_FORM_V73` | REGLA | raw ρ + null percentile | none (informative) |
| `STEP5_V7_V5_ROLE_V73` | REGLA | diagnostic | none |
| `STEP5_V7_O0_COMPARATOR` | REGLA | O0 in the ranking pool | none (definition of the question) |
| `STEP5_V7_TIE_ORDER_V73` | REGLA | (O5, O1, O4, O3) | reverse order |
| `STEP5_V7_ELIGIBLE_V73` | REGLA | A4 | grids above |
| `STEP5_V7_O2_STATUS` | REGLA | excluded | none |

**Learned, with a procedure:** the β̂0_t replicate refits and their CI, and the per-fold β̂0 with Cochran Q (a
diagnostic).

**Deprecated** (kept in `params.py`, marked): `STEP5_V7_V1_TRUTHS`, `STEP5_V7_NULL`, `STEP5_V7_V2_RULE`,
`STEP5_V7_V5_VETO`, `STEP5_V7_TIE_ORDER`, `STEP5_V7_ELIGIBLE`, `STEP5_V7_O2_ALPHA_GRID`.

### A8. Prediction for O0 under v7.3, declared now

| test | prediction |
|---|---|
| V1a, main / zone / alt | PASS / PASS / PASS: alt usable |
| V1b bias vs the symmetric null | beyond chance |
| V2 (ii) dA | PASS. In v7.2 the placebo reliable variance was near 0 (median a 0.007); only the ratio's tail failed |
| MC check | passes for every rule statistic: no ratio or disattenuation remains |

**Implementation.** `scripts/step5_v7_battery.py`; outputs `outputs/step5_v73_*.csv`. The v7.2 files are not overwritten.
- Pretest: R = 10, B = 10, 16 s (three scores, including the hook test). The hook reproduces D exactly: max difference
  0 in the replicates and 4e-16 in V4.
- Full run, estimated from the pretest at 0.95 s per replicate with three scores: about 25–30 min for O0 + Dpct at
  R = 2000. Each extra table-type option adds about 7 min; O3 adds its own refits.
- Command for Gerard (cmd):
  `cd <REPO> && python scripts\step5_v7_battery.py > outputs\step5_v73_baseline.log 2>&1`

**FROZEN 20-10-2026.** Nothing in v7.3 changes after this line.


## v7.4 Owner decisions (20-10-2026, before O1–O6 computation)

**Numbers seen before writing this note:** none of O1–O6 (no option implemented yet). Decisions by Gerard (owner):

- **(a) O0 is accepted as the comparator.** v7.3 A4.3–A4.4 stands: if O0 (D v5) is the leader or is in the tied set on
  the worst-case V1b bias, no new score is adopted.
- **(b) A winner whose bias is beyond chance is NOT ineligible.** The selection is comparative (v7.1 A1.4, v7.3 A4); no
  absolute neutrality requirement is added. Such a winner is reported as "reduces, does not remove, risk bias", and the
  product shows it next to the per-player risk appetite (the O3 appetite output, or the passer excess risk
  ℓ_c − E_π[ℓ]).

**FROZEN 20-10-2026.**


## v7.4 Implementation of O1, O3, O4, O5 (20-10-2026, before the full run)

**Numbers seen:** only the pretest (R = 10, B = 10; `outputs/step5_v74_*_pretest.csv`), never reported as results, and
the learned values below. No full-run number exists.

**Code.** `scripts/step5_v7_options.py` (`build(d, ctx)`); the battery got three mechanical changes that do not alter
any rule or any O0 number: `--tag` (output prefix, no overwrite), `--options`, an own random stream per non-π reference
(the main stream w, U no longer depends on which options run, so common random numbers hold across runs), and a flag
that lets a player-level hook skip the per-half refits when only the full score is used.

- **O1.** π′ = conditional logit on (log π, logit P), OOF by match fold; D1 = EV_c − Σ π′·EV.
- **O3.** Penalised conditional logit π^θ·exp(b1_k·EV/σ_EV + b2_k·Var/σ_Var), b_k = μ + δ_k; penalty learned OOF on
  `STEP5_V7_O3_PEN_GRID` (10, interior); refitted for every agent, placebo draw, bootstrap and jackknife row.
  Quality = b̃1_k − μ̂1. Appetite output: `{tag}_o3_appetite.csv` (b̃2_k, λ_k where the CI of b̃1_k is > 0, and the raw
  excess risk; v7.4 decision b).
- **O4.** Exact expected maximum by sorting; S4 = E_π[regret] − regret_c.
- **O5.** OOF OLS on ns(logit P_c, df) + `STEP5_V2_SITUATION`; df learned by OOF MSE on `STEP5_V7_O5_DF_GRID`
  (3, interior); table centred on π.

**New REGLA rows (`params.py`, most neutral reading where the pre-registration is silent):**
`STEP5_V7_O1_GEOM_FORM` (the full p_avail design cannot be rebuilt: `press_log_dist` is not cached; sens `O1geo`),
`STEP5_V7_TABLE_FIXED`, `STEP5_V7_O3_PEN_FORM` (sens `O3pen-`/`O3pen+`), `STEP5_V7_O3_CENTRE`, `STEP5_V7_O3_REF`,
`STEP5_V7_O3_APPETITE_FORM`, `STEP5_V7_O5_KNOTS` (sens `O5knots`), `STEP5_V7_O5_SAMPLE`, `STEP5_V7_V74_OPTIONS`,
`STEP5_V7_V74_SENS_SPECS` (also `O3sd`, `O4plain`).

**Structural property found while implementing (not a rule change; for the owner).**
- O1 = EV_c − b_i with b_i a per-pass constant. In V1 every agent chooses on the same passes, so b_i cancels in
  S(b) − S(c), Δ_skill and r1: O1's V1 statistics equal O0's exactly (pretest: identical bias).
- In the paired ranking, d(O1, O0) = 0 in every replicate. So O1 is always tied with O0, and v7.3 A4.4 can never
  select it. O1 differs from O0 only on real-data tests (V2–V4), where players face different passes.
- O4: P_exec ≈ 0.99, so E[max] is almost constant within a pass and O4 ≈ D (the limit stated in v7.0). O4plain = D
  exactly.

**Pretest (R = 10, B = 10, 77 s).** No errors; no NaN in any replicate statistic. V5 is not computed for O3 (hooked,
v7.3 A6). Hook self-test: D_hooktest = D (0 in the replicates, 4e-16 in V4). O3 refits all converged after a
rounding-tolerant line search.

**Full run (Gerard, cmd).** About 4.0 s per replicate, so about 2 h 15 min for R = 2000, plus about 10 min of V4 BCa:
`cd <REPO> && python scripts\step5_v7_battery.py --tag step5_v74 > outputs\step5_v74.log 2>&1`


## v7.5 Post-hoc deviation (22-10-2026, written AFTER seeing v7.4 results)

**This section is POST-HOC.** It was written after the full v7.4 run (`outputs/step5_v74.log`, R = 2000) had been read.
The v7.4 result under the frozen rules **stands and is reported unchanged**:
- V2 (ii) (v7.3 A1) fails for D, O1, O4 and O5 and passes for O3 and Dpct;
- ranking pool {D, O3}; leader D; tied set {D}; **no new score is adopted** (v7.3 A4.4).

Nothing below edits v7.0–v7.4. It asks one question about the instrument, with a rule written before the computation,
and reports a second, corrected reading next to the original one. Any adoption based on the corrected reading is a
post-hoc decision for the owner, and the report must say so.

**Numbers seen before writing 1–3 below:** the v7.4 log, summary and eligibility tables. In particular (log lines
86–91, 316–321, 335–346, 465–471): D|V2_relvar_real median 6.67e-7, placebo one-sided q95 8.15e-7; D|rel_real median
0.377 [−0.007; 0.597] against the V4 period reliability 0.551 [0.449; 0.701]; V2ii_share_of_medians 0.008–0.013. No
oracle, w = 1 null or paired bias difference had been computed.

### 1. Is V2 (ii) able to pass a valid score? (oracle check)

**Why it is in doubt.** The placebo term is ~1 % of the real term at the medians, yet the rule fails. The per-replicate
real reliability has a lower bound near 0 while V4 excludes 0, and v7.3 A8 predicted PASS for D. A test that a valid
score cannot pass is a property of the test, not of the scores.

**Oracle (valid by construction).** On the real option sets and the real player set (111 passers):
- every real passer k is replaced by a synthetic agent with known skill β̃_k,t (the EB-shrunk per-passer β of v7.1
  A3.2, LEARNED) and a **common** appetite γ_g, g ∈ {lo, med, hi} (the learned γ of v7.1 A3.1);
- the agent's choices are drawn once (one synthetic data set per configuration) and play the role of the real choices;
- the oracle score is D_t = EV_t,c − E_π[EV_t], i.e. the score built on the very EV the agent maximises (truth t);
- so its between-player reliable variance comes from skill only: appetite is common, and the placebo (π) has no skill.
- **Configurations:** 3 truths (main, zone, alt) × 3 appetites = 9.
- **Procedure:** exactly the battery's V2 (ii): R = `STEP5_V7_REPS` replicates, each with one match-bootstrap draw and one
  π placebo draw; dA = rel_placebo·Var_placebo − rel_real·Var_real with `rel_var` of the battery; PASS iff the upper
  `STEP5_CI_LEVEL` percentile of dA < 0.
- **Size control (reported, not part of the criterion):** the same pipeline with "real" choices = one π draw (no skill).

**Criterion, written now (`STEP5_V75_ORACLE_BROKEN_SHARE`, REGLA 0.5).** V2 (ii) is declared **mis-designed by
construction** if the oracle FAILS in at least half of the 9 configurations, i.e. the gate rejects a valid score more
often than it accepts it at the real sample size. Sensitivity: "any failure" (share > 0) and "all fail" (share = 1);
the verdict under each is reported.

**Diagnostic: why the per-replicate rel_real differs from V4** (computed for D, same replicates as the battery):
- the replicate value is the split-half SB reliability on the **fixed** player set, under each match-bootstrap weight
  vector, summarised by raw **percentiles**; a passer stays in the set whenever a half has any positive weight;
- V4 recomputes the player set in every bootstrap row (weighted half counts ≥ n_min) and reports a **BCa** interval,
  which corrects the median bias of the bootstrap distribution of a reliability;
- reported: rel at w = 1 (must equal the V4 point 0.551), the replicate median with the fixed set, and the replicate
  median with the V4 validity rule, on the same weights.

### 2. Corrected V2 (ii), applied only if 1 declares the original mis-designed (`STEP5_V75_V2_RULE`, REGLA)

**Rule.** T(score) = rel·Var of the player score on the real data at w = 1 (the full sample, fixed player set; the same
quantity as the V4 period point estimate times the across-player variance). Null: T recomputed with the real choices
replaced by R = `STEP5_V7_REPS` independent draws from the score's own reference (π, π′ or the O3 population model), at
w = 1. **PASS iff T_obs > the `STEP5_CI_LEVEL` quantile of the null.**
- This is a Monte Carlo test of "situation alone reproduces as much reliable variance as the real choices". Under H0 the
  observed and null values are exchangeable, so its size is 1 − `STEP5_CI_LEVEL` exactly. No interval is put on the
  observed side: the null distribution already is the sampling distribution under H0, and CI-vs-CI overlap would test
  at an unknown, smaller size.
- It uses the A2.4 convention of the battery ("beyond chance"), the existing `STEP5_CI_LEVEL`, and no new margin.
- **Why not the per-replicate difference.** Match bootstrap shifts the real reliability down (median 0.377 vs 0.551 at
  w = 1) but cannot shift a null reliability of ~0, so the paired dA is biased against the real side.
- **Sensitivity (s1, the owner's suggested form):** the lower bound of the 95 % BCa CI of rel·Var (V4 machinery, period
  split, same EngineJ rows) > the same null quantile. **(s2)** `STEP5_CI_LEVEL` 0.90 / 0.99.
- Eligibility and the v7.3 A4 ranking are then recomputed from the saved v7.4 replicates with V2 (ii) replaced; V1a,
  V2 (i) and V4 are taken unchanged from `step5_v74_eligibility.csv`. Both readings are reported side by side.
- The oracle and the size control are also scored under this rule (power check).

### 3. Paired V1b bias differences (common random numbers)

From `outputs/step5_v74_replicates.csv` (all options share w and U in each replicate, v7.1 A1.4): per replicate
d = bias_k − bias_j for (D, O5), (D, O1) and (O3, O5); median and `STEP5_CI_LEVEL` percentile CI; P(bias_O5 < bias_D) =
share of replicates. Descriptive: under v7.3 A4 it changes nothing unless O5 is eligible.

**Outputs:** `scripts/step5_v75_oracle.py` → `outputs/step5_v75_*`. The v7.4 files are not touched.

**FROZEN 22-10-2026 (rules of v7.5 1–3).** Results go below this line.

### v7.5 Results (`scripts/step5_v75_oracle.py --s1-o3`, R = 2000; `outputs/step5_v75.log`, `outputs/step5_v75_*.csv`)

Pretest: R = 10, 12 s (numbers not reported). Full run: 465 s. Checks: the per-passer EB fits reproduce the v7.4 τ²
exactly; the battery's replicate stream is reproduced (max |rel − v7.4 D|rel_real| = 1e-16).

**1. Oracle under the frozen V2 (ii) rule** (`step5_v75_oracle.csv`; dA upper 95 %; rel_real = replicate median [2.5 %]):

| config | dA upper | original V2 (ii) | rel_real | corrected rule (2) |
|---|---|---|---|---|
| main lo / med / hi | −7.7e-7 / −1.3e-7 / −6.1e-7 | PASS / PASS / PASS | 0.58 [0.26] / 0.47 [0.20] / 0.64 [0.33] | PASS ×3 |
| zone lo / med / hi | +4.1e-8 / −1.3e-7 / −3.4e-7 | **FAIL** / PASS / PASS | 0.42 [0.19] / 0.49 [0.28] / 0.58 [0.35] | PASS ×3 |
| alt lo / med / hi | +1.1e-6 / +6.3e-7 / +3.7e-7 | **FAIL ×3** | −0.05 / 0.13 / 0.29 (lower < 0) | FAIL / FAIL / PASS |
| size control (π) | +8.6e-7 | FAIL (correct) | 0.13 | FAIL (correct, p = 0.56) |

- **Fail share 4/9 = 0.44 < 0.5. Under the pre-registered criterion, V2 (ii) is NOT declared mis-designed.**
  Sensitivity "any failure": mis-designed. Sensitivity "all fail": not mis-designed.
- Reading (descriptive, not a rule): 3 of the 4 failures are the alt truth, where the oracle itself carries little
  reliable variance (rel_real median −0.05 to 0.29). The corrected rule also fails 2 of them, so they show a weak
  oracle, not a broken test. The one failure that only the original rule shows is zone|lo (dA upper +4e-8).
- The oracle main|med has T = rel·Var = 1.1e-6 at w = 1; the real D has 7.4e-7. So the real D carries **less** reliable
  variance than a valid skill-only score at population skill. D's V2 (ii) failure is not only test noise.

**Why the per-replicate rel_real differs from V4 (D, same weights as the battery)** (`step5_v75_diag.csv`):

| version | median [95 % percentile] |
|---|---|
| w = 1, fixed set (= V4 period point estimate) | 0.551 |
| battery: fixed 111-passer set, any positive half weight | 0.377 [−0.007; 0.597] |
| fixed set, weighted half count ≥ n_min | 0.448 [0.082; 0.652] |
| V4 rule: all passers, weighted half count ≥ n_min (median 96 passers) | 0.436 [0.108; 0.641] |
| V4 reported (BCa) | 0.551 [0.449; 0.701] |

- Two causes. (a) The battery keeps passers whose bootstrap half rests on one or two duplicated matches. This adds noise
  and moves the median from 0.448 to 0.377 and the lower bound from 0.08 to −0.01. (b) Match bootstrap attenuates a
  split-half reliability (median 0.44 vs 0.55 at w = 1). V4's BCa corrects this through z0; raw percentiles do not.
- (b) also affects the placebo side, but a null reliability near 0 cannot be attenuated. So the paired dA is biased
  against the real side.

**2. Corrected rule.** **Not applicable under the pre-registered criterion of 1** (fail share 0.44 < 0.5). It was
computed in the same run, and it is reported only as the reading under the "any failure" sensitivity:

| score | T_obs (w = 1) | null q95 | p_MC | corrected | (s1) BCa lower of T | (s1) |
|---|---|---|---|---|---|---|
| D | 7.37e-7 | 3.70e-7 | < 5e-4 | PASS | 1.77e-7 | FAIL |
| Dpct | 9.66e-4 | 2.66e-4 | < 5e-4 | PASS | −9.4e-5 | FAIL |
| O1 | 9.23e-7 | 3.81e-7 | 5e-4 | PASS | 4.76e-7 | PASS |
| O3 | 2.46e-2 | 6.71e-3 | < 5e-4 | PASS | 4.95e-4 | FAIL |
| O4 | 7.34e-7 | 3.67e-7 | < 5e-4 | PASS | 1.83e-7 | FAIL |
| O5 | 6.06e-7 | 3.59e-7 | 0.0035 | PASS | 1.09e-7 | FAIL |

- The verdicts are the same at CI levels 0.90 and 0.99 (s2).
- (s1), the CI-against-quantile form, fails 5 of 6 scores, including O3, which passes the original rule. This is the
  conservatism expected from comparing an interval with a quantile.
- **Eligibility and ranking** (`step5_v75_eligibility.csv`, `step5_v75_ranking.csv`):
  - original (v7.4, stands): eligible {O3, Dpct}; pool {D, O3}; leader D; **no new score**;
  - corrected (sensitivity only): eligible {D, Dpct, O1, O3, O4, O5}; pool {D, O1, O3, O4, O5}; leader O5,
    P_win 0.99; d(O5 − j) CI < 0 for every j; **O5 would win outright**. Its bias is not beyond chance (v7.4: 0.276 vs
    null q95 0.446).

**3. Paired V1b bias, common random numbers** (`step5_v75_paired_bias.csv`; median [95 % percentile]):

| pair | median | CI | P |
|---|---|---|---|
| D − O5 | 0.479 | [0.120; 0.880] | P(O5 < D) = 0.9905 |
| D − O1 | 0 | [0; 0] (identical by construction, v7.4) | — |
| O3 − O5 | 1.123 | [0.607; 2.012] | P(O5 < O3) = 1.000 |
| D − O4 | 0.0011 | [−0.0011; 0.0036] | P(O4 < D) = 0.85 |

**Status for the owner.**
- By the frozen v7.4 rules **and** by the v7.5 criterion, no new score is adopted.
- O5 is clearly less risk-biased than D (paired CI excludes 0). It is excluded only by V2 (ii), and v7.5 could not show
  that this gate is broken at the pre-registered threshold.
- Adopting O5 would rest on the "any failure" sensitivity. That is a post-hoc owner decision, and it must be reported as
  such. Otherwise a v8 pre-registration with a fixed V2 (ii) is needed.


## v7.6 Blind review pre-registration (22-10-2026)

**Status.** Written after v7.5 (so after seeing that O5 has a smaller V1b risk bias than D, paired D − O5 = 0.48
[0.12; 0.88], P = 0.99) and **before any case is selected or looked at**. No per-pass value of D or O5 has been read.
Numbers seen while writing: only the power table below (computed from the binomial law, no data). The v7.4 result
(no new score) and the v7.5 status stand. This review is the owner's independent check: adopting O5 is a decision that
v7.4 and v7.5 could not take, so it needs evidence that does not come from the battery. Code:
`scripts/step5_v76_blind.py` (selection and animations), `scripts/step5_v76_score.py` (scoring; not run before the
ratings exist). Constants: `STEP5_V76_*` in `params.py`.

### 1. Population and case selection (`STEP5_V76_SELECTION`, `STEP5_V76_POOL_Q`, `STEP5_V76_SEED`)

- **Population** = the battery's passes: every pass of the v7 player set (passers with ≥ n_min passes in both periods,
  the learned n_min of v7.1; the 12 140 passes of v7.2), with D and O5 finite at the real choice. D = O0 of
  `step5_v7_battery.baseline_specs`, O5 = `step5_v7_options.o5_spec` (same code and same OOF fits as v7.4).
- **Disagreement.** r_D and r_O5 = percentile ranks (mid-ranks / N) of D and O5 at the real choice within the
  population. δ = r_O5 − r_D.
- **Two directions (strata), n/2 cases each:**
  - **A "D high, O5 low"**: r_D > 0.5 and r_O5 < 0.5;
  - **B "O5 high, D low"**: r_O5 > 0.5 and r_D < 0.5.
  Requiring opposite sides of the median makes each case a clean disagreement: one score puts the decision above
  average and the other puts it below.
- **Pool** per direction = the passes of that direction whose |δ| is at or above the (1 − `STEP5_V76_POOL_Q`) quantile
  of |δ| in that direction (REGLA 0.10: the top decile of disagreement).
- **Draw.** With `STEP5_V76_SEED`, each pool is put in a random order. Cases are taken alternately from A and B in that
  order. A pass is skipped if its (passer, match) pair is already used (in either direction), so there is at most one
  case per player and match. If a pool runs out, the next passes of that direction by decreasing |δ| are used (logged).
- **Replacement.** A case whose animation cannot be built (passer not in the tracking, or the attacking-frame rotation
  check of `step5_animate` fails) is replaced by the next candidate of the same direction in the seeded order. Every
  replacement is logged in the key. No other reason allows a replacement. In particular, nobody looks at a case and
  drops it.
- **Why a random draw from the top decile and not the k most extreme passes.** The most extreme |δ| sit where
  g_hat(logit P, situation) is extreme, at the edges of the spline and of the situation covariates, where tracking
  and model glitches also concentrate. A random draw from the top decile keeps strong disagreement and represents the
  region where D and O5 disagree, not only its few extreme points.
- **Sensitivity of `STEP5_V76_POOL_Q`.** The review cannot be repeated with another pool, because each case costs the
  owner's time. Reported instead: the |δ| of the drawn cases against the pool and the population, and how many drawn
  cases would also fall in the top 5 % pool.

### 2. What the owner judges (`STEP5_V76_RATING_SCALE`)

For each case, after watching the animation: **"Was the passer's decision good, given the options he had?"**
One of **buena / dudosa / mala** (good / doubtful / bad), plus an optional comment. The question is about the decision
(choice of receiver and type of pass at that moment), not about the result. "dudosa" = abstention. An animation that
cannot be judged (broken tracking, ball not visible) is rated "dudosa" with a comment.

**Vote.** Case in A: buena → vote for D, mala → vote for O5. Case in B: buena → vote for O5, mala → vote for D.

**Why the strata are balanced.** A rater who says "buena" more often than "mala" adds votes to D in A and to O5 in B,
in equal expected numbers. With equal stratum sizes the rater's base rate cancels in expectation, and the sign test is
conservative under it.

### 3. Test (`STEP5_V76_TEST`)

- x = number of votes for O5 among the m non-abstaining cases. Under H0 (neither score agrees more with the owner on
  discordant cases) each vote is Bernoulli(0.5), so x ~ Bin(m, 0.5) given m.
- **Exact binomial sign test, one-sided** (H1: P(vote O5) > 0.5); p = P(Bin(m, 0.5) ≥ x).
- **O5 is confirmed iff p < 1 − `STEP5_CI_LEVEL` = 0.05.** Otherwise D stays. (The owner's wording "p < STEP5_CI_LEVEL"
  is read as α = 1 − 0.95.)
- **Why one-sided.** The decision is asymmetric. D is the status quo, and it is kept both when the evidence favours D
  and when it is inconclusive. Only one tail changes the action, so the error to control is "adopt O5 when it is not
  better". A two-sided test would spend half of α on a tail that leads to the same action as H0. The lower tail
  (p_D = P(Bin(m, 0.5) ≤ x) < 0.05) is reported as descriptive evidence for D. It changes nothing.
- **Abstentions.** The test is conditional on m and stays exact for any m. With m ≤ 4 it cannot reach p < 0.05, so D
  stays. The report gives the abstention share (overall and per stratum) and the power at the realised m. If more than
  half of the cases are "dudosa", the report must say that the owner could not judge most discordant cases. That is a
  finding in itself: the disagreement between D and O5 would then lie mostly in cases a human cannot judge.
- **Pre-registered sensitivity (reported; does not change the decision):** Fisher's exact test, one-sided, on the
  2 × 2 table stratum × {buena, mala} (H1: the share of buena is higher in B than in A). It does not depend on the
  rater's base rate at all, so it also covers unequal abstention between strata. With balanced strata and no
  abstention its power equals that of the sign test (0.77 vs 0.77 at θ = 0.75, m = 24, by simulation). With abstention
  it is lower (0.53 vs 0.72 at m = 18). If the sign test confirms O5 and Fisher does not, the report says that the
  confirmation depends on the balance of the strata.

### 4. Number of cases (`STEP5_V76_N_CASES`, REGLA 24 = 12 + 12)

This REGLA is set by the cost of the review (about 1–2 min per case for the owner). Below is the power of the one-sided
exact sign test, α = 0.05. θ = the true probability that a non-abstaining vote goes to O5 (the owner agrees with O5 on a
discordant case):

| n | abstention | m | reject if x ≥ | exact size | power θ = 0.65 / 0.70 / 0.75 / 0.80 / 0.85 | θ for 80 % power |
|---|---|---|---|---|---|---|
| 16 | 0 | 16 | 12 | 0.038 | 0.29 / 0.45 / 0.63 / 0.80 / 0.92 | 0.81 |
| 20 | 0 | 20 | 15 | 0.021 | 0.25 / 0.42 / 0.62 / 0.80 / 0.93 | 0.80 |
| **24** | **0** | **24** | **17** | **0.032** | **0.36 / 0.57 / 0.77 / 0.91 / 0.98** | **0.76** |
| **24** | **25 %** | **18** | **13** | **0.048** | **0.36 / 0.53 / 0.72 / 0.87 / 0.96** | **0.78** |
| 24 | 50 % | 12 | 10 | 0.019 | 0.15 / 0.25 / 0.39 / 0.56 / 0.74 | 0.87 |
| 28 | 0 | 28 | 19 | 0.044 | 0.46 / 0.68 / 0.86 / 0.96 / 0.99 | 0.74 |
| 32 | 0 | 32 | 22 | 0.025 | 0.41 / 0.64 / 0.85 / 0.96 / 1.00 | 0.74 |

- With n = 24, the test has 80 % power to detect an owner who sides with O5 in about 3 of 4 discordant cases
  (θ ≈ 0.76 without abstention, ≈ 0.78 with 25 % abstention). n = 20 needs θ ≈ 0.80. Going from 24 to 32 lowers it
  only to 0.74, because the exact test is discrete and n = 24 sits at a good point.
- Stated limit: a modest real advantage of O5 (θ ≈ 0.65) is detected with power ≈ 0.36 only. A non-significant result
  means "not confirmed by this review", not "O5 is not better".
- Sensitivity of n: the table above.

### 5. Blinding (`STEP5_V76_BLINDING`)

- Case ids are random 4-character codes (seeded, separate stream). The order of cases in the sheet is random and mixes
  the strata.
- The animations and the sheet carry **no** score, no P or xPass, no EV, no option arrows and no mark of a "best"
  option. They show no team names and no match minute: these carry no score, but they are not needed and could bring
  back memories of the match. Shown: the 22 players with jersey numbers, the ball (with its height), the passer
  highlighted, the targeted receiver ringed from the release on, a 2-second freeze at the decision frame, and the play
  until a few seconds after the reception or loss, with the real result as text. File names contain only the case id.
- The key (case id → match, event, passer, D, O5, ranks, stratum, vote direction, replacements, selection log) is
  written to `outputs/step5_v76_blind_KEY/`, **outside** the blind folder. The owner does not open it until
  `ratings.csv` is complete. The selection and animation logs print counts only, never per-case values.
- The agent that builds the material does not look at per-case content beyond what the build needs. It reads the key
  only to drive the renderer.
- The display constants (`STEP5_V76_ANIM_PRE_S`, `STEP5_V76_ANIM_POST_S`, `STEP5_V76_FREEZE_S`) are TABLE_ONLY. They
  change what is shown, not any score or rule.

**FROZEN 22-10-2026 (rules of v7.6 1–5).** Results go below this line.

### v7.6 Material built (22-10-2026; counts only, no per-case value read)

- `scripts/step5_v76_blind.py --stage select` (`.venv` Python; a first run with the system Python gave the identical key):
  population 12 140 passes (111 passers, learned O5 df = 3 as in v7.4); strata A and B 687 passes each; pools 69 each;
  24 cases drawn (12 + 12), 0 outside the pool, 24 distinct (passer, match) pairs in 13 matches.
- `--stage anim`: 24/24 animations built, 0 replacements; about 17 s per case. Material: `outputs/step5_v76_blind/`;
  key: `outputs/step5_v76_blind_KEY/`. Scoring: `scripts/step5_v76_score.py` (dry-run on fake ratings in a scratch
  folder only; not run on real ratings).

## v7.7 Blind review result (22-10-2026)

**Status.** Written after the owner completed `outputs/step5_v76_blind/ratings.csv` and ran `scripts/step5_v76_score.py`
(outputs `outputs/step5_v76_result.csv`, `outputs/step5_v76_votes.csv`). The decision below follows the frozen v7.6
rule (§3). Everything after "Decision" is a post-hoc observation, not a re-evaluation: it does not change the decision.

### 1. Result under the pre-registered rule (`outputs/step5_v76_result.csv`)

| quantity | value |
|---|---|
| cases n | 24 (12 A + 12 B) |
| non-abstaining votes m | 17 |
| votes for O5 / for D | 11 / 6 (share O5 = 0.647) |
| abstentions ("dudosa") | 7 = 29.2 % (A 33.3 %, B 25.0 %) |
| reject threshold at m = 17 | x ≥ 13 |
| one-sided exact sign test p (H1: O5) | **0.166** |
| lower tail p_D (descriptive) | 0.928 |
| Fisher sensitivity (B buena, A buena, B mala, A mala = 7, 4, 2, 4), one-sided p | 0.247 (agrees with the sign test) |
| power at the realised m = 17, θ = 0.65 / 0.70 / 0.75 / 0.80 / 0.85 | **0.23** / 0.39 / 0.57 / 0.76 / 0.90 |

**Decision (v7.6 §3): D STAYS.** O5 is not confirmed by this review. As pre-registered (v7.6 §4), this means "not
confirmed", not "O5 is not better": at m = 17 a modest real advantage of O5 (θ = 0.65) would be detected with
probability 0.23 only. Fewer than half of the cases were abstentions, so the "most cases not judgeable" clause does not
apply.

### 2. Post-hoc design caveat: the material did not separate decision from execution (observation, not re-evaluation)

The v7.6 question was about the decision, not the result (v7.6 §2). The comments in `ratings.csv`, read against
`outputs/step5_v76_blind_KEY/key.csv`, show that several "mala" ratings judged the execution:

| case | stratum | rating → vote | comment (owner's words, abridged) |
|---|---|---|---|
| TLDH | A | mala → O5 | "la decisión no es del todo mala; el pase al 2 o al 6 es una buena opción pero lo hace mal" |
| RPTT | A | mala → O5 | "mal pase técnicamente hablando; la idea puede ser correcta" |
| XNEY | A | mala → O5 | "el pase al 7 no está mal pero es demasiado largo y la ejecución es mala" |

In two other A cases with the same situation the owner rated the decision and not the execution: 37KD ("buena idea de
pase, mala ejecución") and F3AM ("buena idea… la técnica podría ser mejor") were rated "buena" (votes for D). If TLDH,
RPTT and XNEY were rated on the same basis ("buena"), the count would be about **9 for D and 8 for O5** (m = 17). No
test is run on this re-count: it is post hoc and done after unblinding. **Conclusion: the material (an animation with
the result) and the instruction did not separate the decision from its execution.** A rater cannot tell, from tracking
dots, whether a pass failed because the choice was bad or because it was struck badly. Any future review must ask for
the two separately (see §4).

### 3. Possible data faults in two cases: PLYU and 4UJ4 (pending)

The owner flagged that the ball "moves by itself" in the animation of PLYU (2006363, 8_224) and 4UJ4 (1959846, 8_38).
First look (raw tracking `opendata/data/matches/<id>/<id>_tracking_extrapolated.jsonl` and
`outputs/cache/step3v5_ball_frames.parquet`; not a pipeline result):
- **PLYU**: the ground pass slows to about 0.3 m per frame, then speeds up to 1.2 m per frame at tracking frames
  9572–9575. Opponent #28 (team 868) reaches 0.6 m from the ball at frame 9575. So it is a touch that the events do not
  record (no possession or engagement by that player), and the ball's speed-up starts about 3 frames before the
  contact, when he is still 2.5–3.2 m away (probably the smoothing of the ball track). The pass is labelled
  `unsuccessful`, yet the next possession is the intended receiver (`step3v5_next_possession`, `keep_possession`).
- **4UJ4**: at the landing of the lofted pass (frames about 2476–2479) the ball reverses its lateral direction with no
  player within 5.8 m. That is not possible without a contact, so it looks like a fault in the ball track. Later
  (frames 2489–2497) the ball rises again to 2.7 m with opponent #6 (team 1803) at 0.8–1.1 m, a touch that is also
  not recorded.
- Scale: passes whose ball path turns by more than 90° in 0.3 s with no player within 5 m during the flight: 89 of
  15 572 (0.57 %; 183 = 1.18 % with 3 m). This is a lower bound, because the nearest-player distance is missing in
  30.9 % of those frames (scratch count on `step3v7_ft_frames` + `step3v5_ball_frames`). 4UJ4 is the only blind case
  flagged.
- Status: **pending**. To decide: whether to filter or flag these passes, and whether unrecorded touches between the
  pass and the next possession bias the success label.

### 4. Owner feedback and status

- The owner needs the **real video** of each case (he is looking for it) and **where the passer is looking**
  (orientation of the body and the head). Tracking dots alone do not let him judge the perception or the profile.
- **D vs O5 vs another option: OPEN.** v7.4 (no new score), v7.5 (O5 has a smaller V1b risk bias) and this review
  (D stays, low power, decision and execution mixed up in the material) do not settle it. Next steps are written up
  separately: a decision score restricted to the options the passer could perceive, and a review that separates
  perception, profile, reception, decision and execution.


## v8.0 Perception test pre-registration (22-10-2026)

**Status.** Written before any v8 number was computed. Numbers seen before writing: the v7.4–v7.7 results above, and
the feasibility scratch study of the head pose (pose matches 1925299 and 1996435, 1513 passes in
`orient_passer_contact`): with a ±60° field around the ear-line normal, at some frame of the 2 s before contact, 92.7 %
of the chosen options and 70.1 % of the non-chosen options were in view. That study used the option direction at the
contact frame only, and kept passes with ≥ 80 % head coverage of the window. No D, O5, xPass or rank value of the
subset has been read. Code: `scripts/step5_v8_perception.py`. Constants: `STEP5_V8_*` in `params.py`.

**Questions.**
- (Q1) If the reference of D and O5 is restricted to the options the passer scanned, does the risk bias fall?
- (Q2) Is the disagreement between D and O5 concentrated in passes where the model's best option (argmax EV) was not
  scanned?

**Scope warning (binding on every reading below).** This subset is **exploratory**: 2 matches, 4 teams. Nothing here
confirms or rejects anything for the 20 matches. A positive result can only justify building a perception term that
works without pose (from the learned body orientation of `orient.md`) and testing it with the v7 battery.

### 1. Scanned option (`STEP5_V8_FOV_DEG`, `STEP5_V8_SCAN_T_S`, `STEP5_V8_HEAD_COVERAGE`)

- **Head reference.** `head_n` of `orient_oof_{match}.parquet`: the ear-line normal, with the front/back rule of
  `orient.md` 0.1, in the attack-normalised frame, on 10 fps tracking frames. It is head yaw, not gaze: eye-in-head
  rotation is not observed.
- **Angle.** For each frame t of the window and each option j of the step 5 option set (`is_option | is_receiver`):
  a_jt = |wrap(atan2(y_jt − y_pt, x_jt − x_pt) − head_n,pt)|.
  - The positions of passer p and option j are taken **at frame t** from the tracking, attack-normalised with the
    per-team/period sign of `tracking_arrays`.
  - So the option direction moves with the players. The scratch study's fixed contact-frame direction is not used.
- **Window.** Tracking frames [f_c − T·fps, f_c]. f_c = the contact frame of `orient_passer_contact` (`frame`).
- **Scanned.** j is scanned iff min_t a_jt ≤ FoV. The minimum is taken over the window frames where the head and both
  positions all exist.
- **Frames without pose.** They cannot confirm a scan, and they are never imputed.
  - **Main sample: complete coverage.** These are the passes whose window has `head_n` in every frame. Any partial
    threshold would be an unlearned number. Missing frames also bias the scan status towards "not scanned", by an
    unknown amount.
  - Sensitivity: every pass with ≥ 1 head frame in the window (missing frames = not looking).
- **FoV (REGLA, ±60°; grid ±45°, ±60°, ±90°).** There is no gaze ground truth in the data, so the field cannot be
  learned.
  - ±60° matches the scratch study.
  - ±45° is the narrower reading: head yaw ≈ gaze, central and para-central vision.
  - ±90° is the widest reading: eye-in-head rotation plus peripheral detection.
  - The verdict is reported at all three.
- **T (REGLA, 2 s; grid 1, 2, 4 s).** Scanning studies count head turns over several seconds before the ball arrives,
  and the decision moment of a pass is not observed. 2 s matches the scratch study; 1 s and 4 s bracket it. The verdict
  is reported at all three.

### 2. Scores

The tables come from the v7.4 code, unchanged:
- D = O0 of `step5_v7_battery.baseline_specs` (main EV);
- O5 = `step5_v7_options.o5_spec` (OOF fits on the 20 matches, learned df).

For pass i, S_i = the scanned options ∪ {chosen}.
- **D_vis_i = EV_ic − Σ_{j∈S_i} π̃_ij EV_ij**, where π̃ = π restricted to S_i and renormalised.
- **O5_vis_i = T5_ic − Σ_{j∈S_i} π̃_ij T5_ij**, where T5 = the O5 table.
  - Per-pass constants cancel in the centring, so this is exactly O5 with the renormalised reference.
  - g_hat is not refitted. It is a function of the chosen P and the situation, not of the reference set, and a refit on
    2 matches would only add noise.
- **Chosen option not scanned.** It is kept in S_i (the reference must contain the choice) and flagged; the share is
  reported. Sensitivity: those passes dropped.
- **Full versions.** D and O5 are computed on exactly the same passes.
- **Subset.** The passes of the two pose matches that are present in the step 5 v5 caches and in
  `orient_passer_contact`, under the coverage rule above.
- **Player set.** The v7 rule (≥ n_min passes in both periods), with n_min = the learned
  `STEP5_LEARNED_NMIN_passer_period_q0.5`, applied within the subset. Sensitivity: the learned q0.25 n_min.

### 3. Resampling unit (`STEP5_V8_BOOT_UNIT`)

With 2 matches, a match bootstrap has 3 distinct resamples, so it cannot give a CI.
- **Main: passer cluster bootstrap, stratified by match.** Passers are resampled with replacement within each match,
  and all their passes come along.
  - The passer is the unit the product aggregates over. It is also the main source of within-match dependence (role,
    style, team-mates).
  - It ignores the dependence between passers of the same team and match. So its CIs are **too narrow** for any
    generalisation beyond these 2 matches. This is one more reason why the subset is exploratory.
- Sensitivity: i.i.d. pass bootstrap (reported; its CIs are even narrower).
- B = `STEP5_BOOT_B`, percentile CIs at `STEP5_CI_LEVEL`, seed `STEP5_V8_SEED`.

### 4. Statistics (all defined now)

**(a) Risk coupling on real data.**
- Spearman ρ of each score (D, D_vis, O5, O5_vis) with (i) the chosen P and (ii) the chosen option's SkillCorner
  xPass. Computed at pass level and at player level (passer means, player set).
- Paired difference Δ = |ρ_full| − |ρ_vis| per bootstrap replicate, with the same resample for both. Δ > 0 means the
  vis score is less coupled to risk.
- **Primary statistic per score: pass-level Δ with the chosen P** (P is the quantity D is built on). The other three
  are secondary.
- Caveat (v7.0 decision 6): a real-data ρ mixes risk credit with a real skill–appetite link.

**(b) V1b on the subset (synthetic bias): viable, computed.** The agents are synthetic, so the number of passes, not
of players, sets the precision.
- Agents as v7.1 A3, with the **v7.4 learned** γ_lo, γ_med, γ_hi, β̂0_t and pooled SDs (20 matches; not re-learned on
  2 matches). They choose over the full option set M.
- Both scores are evaluated on the same agent choices (common random numbers).
- Truths: main and zone (the v7.3 usable truths); alt is informative.
- Per replicate (passer bootstrap + fresh agent draws):
  - r0 = (S(b) − S(c)) / Δ_skill(med);
  - r1 = (S(β̂0, lo) − S(β̂0, hi)) / Δ_skill(med);
  - bias = max |·| over {r0, r1} × {main, zone}.
- Declared deviation from the battery: S(agent) = the **pass-level** mean over the subset. The 2-match player set is
  too small to be the averaging unit of synthetic agents. Sensitivity: the passer mean over the subset player set.
- Paired d = bias_full − bias_vis, with a percentile CI.
- Chance level: two π-agents, as v7.1 A2.2.
- Sensitivity: agents restricted to S_i (they only choose what they scanned).

**(c) Q2.** Disagreement is defined exactly as in v7.6 §1:
- percentile ranks r_D and r_O5 within the **v7.6 population** (the player set of the 20 matches, 12 140 passes);
  δ = r_O5 − r_D;
- strata A (r_D > 0.5, r_O5 < 0.5) and B (the reverse);
- extreme = the top `STEP5_V76_POOL_Q` of |δ| within its stratum.

The thresholds come from the full population. Subset passes inside either pool are "extreme"; every other subset pass
in the v7.6 population is "rest".
- Statistic: U = 1[argmax_j EV_ij (main) not scanned].
- Difference = mean U (extreme) − mean U (rest), with a passer-bootstrap CI.
- Secondary: the same by stratum A and B.
- Sensitivity: ranks recomputed within the subset.

**(d) Player ranking.** Spearman ρ between the player means of D and D_vis (and of O5 and O5_vis) over the subset
player set, with a passer-bootstrap CI, plus the largest rank moves. Reported only, with no rule: it shows how much a
product ranking would change.

### 5. Interpretation rules (frozen now; no margins)

- **Q1 per score.**
  - **YES** iff the CI of its primary Δ (a) lies entirely above 0.
  - **Opposite** iff it lies entirely below 0.
  - Otherwise **inconclusive**.
- **Role of (b).** (b) is the cleaner test of risk credit, because it has no skill–appetite confound.
  - If its paired CI of bias_full − bias_vis lies entirely above 0, it is reported as **supporting** Q1.
  - If it lies entirely below 0, it is reported as **contradicting** Q1.
  - (a) and (b) together are read as written, with no new rule.
- **Q2.** **YES** iff the CI of the difference in U (extreme − rest) lies entirely above 0. **Opposite** iff it lies
  entirely below 0. Otherwise inconclusive.
- **"Perception matters" (on this subset)** iff Q1 is YES for D or O5, or Q2 is YES, at the main FoV and T.
  - The grid results are reported next to it.
  - A verdict that holds at only one grid point is labelled **fragile**.
- Nothing is adopted from v8.0. A YES is a reason to build a pose-free perception reference and to run it through the
  v7 battery on the 20 matches, under a separate pre-registration.

### 6. Illustrative cases (`STEP5_V8_N_EXAMPLES`, `STEP5_V8_SEED`)

The cases are selected without looking at any score value.
- **Candidates:** the subset passes (main FoV and T) where the argmax-EV option was **not scanned** and is not the
  chosen option.
- **Order:** the extreme-disagreement passes first (§4c), then the rest. Each group is put in a seeded random order.
- **Draw:** at most one case per (passer, match), until there are 4 cases.
- **Animations:** as v7.6 (tracking, the 22 players, the ball, the real outcome), plus:
  - the head direction and the ±FoV cone of the passer at every frame with pose;
  - the chosen option and the argmax-EV option, marked.
- Output: `outputs/step5_v8_examples/`.

**FROZEN 22-10-2026.** Nothing in v8.0 changes after this line. Results go below.


## v8.1 Perception test results (22-10-2026)

**Run.** `scripts/step5_v8_perception.py --stage stats` (B = 1000; 341 s, so I ran it myself). Pretest: B = 20, 19 s;
its numbers are not reported. Outputs:
- `outputs/step5_v8_results.csv` (every statistic, configuration and bootstrap);
- `step5_v8_v1b.csv`, `step5_v8_perpass.csv`, `step5_v8_rank_moves.csv`, `step5_v8_scan_diag.csv`;
- log `outputs/step5_v8.log`.

Animations: `--stage anim` with the project `.venv` (the system Python has no `mplsoccer`).

**Checks.**
- D reproduces the v5 cache to 4e-17. O5's learned df is 3, as in v7.4.
- Scan geometry: 0 attack-sign mismatches, 0 passers or options missing from the tracking, 1 window cut by a period
  boundary.
- Subset: 1738 pose-match passes. At the main setting (±60°, 2 s, complete coverage) 1433 remain.
  - Scanned: 93.9 % of the chosen options and 72.4 % of the non-chosen ones (the scratch study gave 92.7 / 70.1).
  - The argmax-EV option was not scanned in 19.0 % of the passes.

**Two departures from what v8.0 expected, both found when running (not rule changes):**
- The v7 player set (≥ 21 passes in both halves) keeps only **5 passers** in the subset (3–7 across the grid). The
  q0.25 n_min sensitivity keeps 22 (15–26). So the player-level results below use q0.25.
- The v7.6 pools contain only **6 subset passes** (5–6 across the grid). This is because only 102 of the 949 subset
  passes in the population are in stratum A or B.
  - Post-hoc and descriptive only (labelled `Q2posthoc` in the CSV):
    - the Spearman correlation of U with the continuous |δ| over all 949 passes;
    - U in A ∪ B vs concordant passes.

### Q1 (a) Real-data risk coupling. Main setting; passer cluster bootstrap 95 %

| score | ρ(score, P) full → vis | **Δ\|ρ\| (primary)** | ρ(score, xPass) full → vis | Δ\|ρ\| xPass |
|---|---|---|---|---|
| D | −0.379 → −0.339 | **+0.039 [+0.023; +0.059]** | −0.429 → −0.398 | +0.031 [+0.015; +0.052] |
| O5 | −0.196 → −0.153 | **+0.044 [+0.023; +0.070]** | −0.259 → −0.222 | +0.037 [+0.017; +0.060] |

- **Rule: Q1 = YES for D and for O5.** The primary CI is entirely above 0.
- Other bootstraps and sensitivities give the same verdict:
  - i.i.d. pass bootstrap: D [+0.021; +0.057], O5 [+0.022; +0.065];
  - passes with an unscanned chosen option dropped: D +0.030 [+0.014; +0.048], O5 +0.032 [+0.013; +0.056].
- **Grid (FoV × T × coverage, 18 settings).** The primary CI excludes 0 in 16 of 18 settings for D and in 16 of 18 for
  O5. The exceptions are 45°/4 s/any and 60°/4 s/any, both with lower bound −0.001 to −0.008. **So it is not fragile.**
  - The effect shrinks as the window or the field grows, because more options count as scanned and vis → full:
    - D Δ is +0.086 at 45°/1 s;
    - +0.039 at 60°/2 s;
    - +0.014 at 90°/4 s.
- **Size.** ρ(D, P) moves from −0.38 to −0.34. That is about a tenth of the coupling. Most of the risk coupling
  remains.
- **Player level (q0.25 set, 22 passers).**
  - D: Δ = −0.026 [−0.169; +0.098].
  - O5: Δ = +0.026 [−0.083; +0.107].
  - Both are uninformative.

### Q1 (b) V1b on the subset (synthetic agents, v7.4 learned constants)

| agents | bias full | bias vis | **d = full − vis** | P(vis < full) |
|---|---|---|---|---|
| over M (main) | 0.546 [0.311; 0.898] | 0.547 [0.311; 0.909] | **−0.001 [−0.054; +0.055]** | 0.49 |
| restricted to S_i | 0.519 [0.260; 0.885] | 0.522 [0.261; 0.910] | −0.003 [−0.035; +0.018] | 0.38 |

- The chance level is q95 of null bias = 0.44 (agents over M). The full bias median of 0.55 sits above it, which
  reproduces v7: D credits risk.
- The player-mean sensitivity points the same way: d = −0.018 [−0.47; +0.48].
- **(b) neither supports nor contradicts Q1. Restricting the reference to the scanned options does not change the
  synthetic risk bias at all.**

### Q2 Is disagreement concentrated where the best option was unscanned?

- **Main:** U = 0 in all 6 extreme passes and 0.191 in the rest. Difference −0.191 [−0.236; −0.147].
  - By the frozen rule this is **"opposite"**. But that CI is degenerate: 6 passes, all with U = 0, have zero bootstrap
    variance, so the CI carries only the uncertainty of the "rest" group.
  - With n = 6 the result is uninformative. In 6 of the 18 grid settings the CI includes 0.
- **Sensitivity, ranks within the subset:** −0.091 (no CI).
- **Post-hoc, all 949 passes:**
  - ρ(U, |δ|) = −0.021 [−0.107; +0.059];
  - U in A ∪ B minus U in concordant passes = −0.048 [−0.123; +0.036];
  - every grid setting includes 0.
- **Reading: no sign that D–O5 disagreement is tied to an unscanned best option.**

### (d) Player ranking

- Spearman of player means, full vs vis (q0.25 set, 22 passers):
  - D: 0.94 [0.79; 0.99];
  - O5: 0.96 [0.86; 0.99].
- The 5-passer q0.5 set gives 1.00. Rank moves are in `step5_v8_rank_moves.csv`.
- The ranking barely changes.

### Comparison with the pre-registered rules (v8.0 5)

- **Q1 = YES for D and O5** at the main setting, in 16 of 18 grid settings. Not fragile.
- **(b) is neutral.** The paired CI includes 0.
- **Q2 = "opposite" by the letter of the rule, on 6 passes with a degenerate CI.** It is read as uninformative. The
  post-hoc continuous check is null.
- **So by the frozen definition, "perception matters" on this subset (via Q1).**
- Required caveats:
  1. The effect is small: |ρ| falls by about 0.04 out of 0.38.
  2. The cleaner synthetic test (b) shows **no** reduction in mechanical risk credit. The fall in (a) is therefore most
     likely not less risk credit by the score. It more likely reflects that the scanned-set reference sits closer to
     the real choice: unscanned options are disproportionately the risky or forward ones, so dropping them shifts
     Σπ̃·EV with P. This is an interpretation, not a test.
  3. 2 matches, exploratory, and the CIs are too narrow (v8.0 3).

**Illustrative cases** (`outputs/step5_v8_examples/`, `cases.csv`; v8.0 6).
- Candidates: 258 subset passes where the argmax-EV option was unscanned and not chosen. None is in an extreme pool,
  so all 4 come from the "rest" group, in seeded order.
- GIFs: `ej1_1996435_8_131`, `ej2_1996435_8_83`, `ej3_1925299_8_170`, `ej4_1925299_8_884`.
- Each GIF shows 4 s before the pass to 3 s after. The passer's head direction and ±60° cone are drawn: purple inside
  the 2 s window, grey outside it, and nothing on frames without pose. ★ marks the argmax-EV option, ◆ the chosen one.
  The playback is half speed, with a pause at the decision.


## v10.0 Loss-location pre-registration (22-10-2026)

Question: does valuing a failed pass where the ball is actually lost (the expected interception point), instead of at
the destination, remove the risk premium of EV, without making V(s) worse? This is option **O6 of v7.0**, run now as a
stand-alone test. Code: `scripts/step5_v10_lossloc.py` (stages `ev`, `battery`). Outputs: `outputs/step4v10_*`,
`outputs/step5_v10_*`. Constants: `STEP4_V10_*` / `STEP5_V10_*` in `src/analytics_cup/params.py`.

**Numbers seen before writing this section.** (a) The published step 4 v3 results (v3.3 L1, v3.4 L2, v3.5 L3).
(b) While locating cache columns: over all 155 720 options, the mean / SD / quartiles of `V_loss_dest`,
`V_loss_loc` and `V_loss_loc_v3`, and their Pearson correlation with `V_loss_dest` (0.80 and 0.79). No EV, D, Spearman,
battery or per-third number with the loss point was computed.

### 1. Definition (reused from step 4 v3 A; no new simulation)

- **Loss-point density.** As step 4 v3 A: the frozen C7 physics of the fold that holds the match out, integrated with
  the `simulate4` competing-hazards code. Defender-control mass is accumulated in `STEP4_V3_FLIGHT_BINS` (= 3)
  equal-width bins of t/T along the ball path, plus one destination bin (resting ball after T). Same AggQ / π mix as
  the option P.
- **Hypothetical loss state per bin b.** Ball at the bin's mass-weighted mean loss point. Players advanced to the bin's
  mean time with motion (iii). The defender nearest the loss point takes the ball (snapped). Rotate.
  V_loss,b = −V(state), the rival's V from the passer's side.
- **V_loss_point = Σ_b m_b V_loss,b / Σ_b m_b.** Cached per option in `outputs/cache/step4_v3_option_values.parquet`.
- **Main (`STEP5_V10_LOSS_MAIN`, REGLA): `V_loss_loc`,** the v2 (iii) model. That is the same V model as the current
  `V_loss_dest` (= `V_loss_iii`), so the only thing that changes is **where** the loss is valued.
  **Sensitivity (`STEP5_V10_LOSS_SENS`): `V_loss_loc_v3`,** the V3 model (the model of V_success).
- **EV_loss = P_exec·p_ge·V_s + P_exec·(1 − p_ge)·V_loss_point + (1 − P_exec)·V_feas.** Every other term is unchanged.
  Check: the same code rebuilds `EV_ev` (step 5 v5 main) from `V_loss_dest` with max error < `STEP5_V5_EV_TOL`.
- **D_loss** = EV_loss(chosen) − Σ_j π_j EV_loss(j), the D v5 formula on EV_loss.

### 2. Criteria

**(1) V(s) is not made worse: the O6 rule of v7.0, unchanged.** L1 and L2 exactly as in step 4 v3 (same failed
passes, statistics, slices and PASS rules), with the step 4 final V.
- **L1 does not depend on V.** The loss point is the same one as in v3, so L1 is already known: **FAIL**
  (−0.054 m [−0.203; 0.122], v3.3). It is re-run only as a reproduction check.
- **Consequence, declared now: under the O6 rule, V_loss_point cannot be adopted in v10, whatever (2)–(4) show.**
  Adoption would need an explicit owner decision that overrides O6, and it must be reported as such.
- **L2 is re-run with both V models.**
  - v2 (iii): this is a reproduction of v3.4.
  - V3 (new): mean(|V_loss_loc_v3 − EPV_loss| − |V_loss_dest_v3 − EPV_loss|), where V_loss_dest_v3 = −V3 at the
    destination-bin state of the same simulation (`STEP4_V10_DEST_BIN`).
  - Same rule for both: PASS iff the CI upper bound < 0. Slices as in v3.4.
  - Check: the v2 value at the destination bin against the stored `V_loss_iii`. The mean |Δ| and the max |Δ| are
    reported.
- **Other step 4 tests.** B1–B5, M0/M1 and PT test V_success states, which do not change, so they are not re-run.
  L3 (the share of best-EV options with low P_exec) is reported descriptively, with the step 5 v5 P_exec.

**(2) Mechanism.**
- On every pass with at least `STEP5_V10_MIN_K` options in the option set, compute ρ_i = Spearman(EV, p) over the
  options. p is the step 5 v5 option P: column `p` of `step5v5_option_outputs`, the risk axis of the v7 battery.
- Statistic: the median of ρ_i over passes, for EV_ev and for EV_loss. Δρ = med(ρ_loss) − med(ρ_dest), paired.
- CI: match bootstrap, B = `STEP5_BOOT_B`, level `STEP5_CI_LEVEL`, seed `STEP5_V7_SEED`, percentile.
- **"Approaches 0":** Δρ CI lower > 0 while med(ρ_dest) < 0. **"Changes sign":** med(ρ_loss) CI lower > 0.
- Also reported: the same for the sensitivity (V3 loss), and the share of passes whose argmax-EV option changes.

**(3) v7 battery on D_loss.**
- D_loss enters the v7 battery unchanged, through the ScoreSpec interface: v7.3 truths (main / zone / alt),
  R = `STEP5_V7_REPS`, B = `STEP5_BOOT_B`. It shares replicates, weights and draws with D (common random numbers).
- **Success requires all three:**
  - (a) Paired V1b bias, worst case: per replicate, d = bias_D − bias_Dloss. CI lower of d > 0.
    P(bias_Dloss < bias_D) is reported.
  - (b) V1a: D_loss passes V1a under every truth where D passes it.
  - (c) V4: the paired reliability difference D_loss − D does not have its CI entirely below 0 (CI upper ≥ 0), in both
    splits (period, odd/even).
- **Sensitivity (`STEP5_V10_TRUTH_SENS`):** the same battery with EV_loss as a fourth truth. This is only a
  sensitivity, because the main truths stay frozen at v7.3.

**(4) Diagnostic: the value of a failed pass by passer third** (thirds as ALT.3: `P.third_x`).
- Mean V_loss over the option set, and over executed failed passes: destination vs loss point, with the paired
  difference and its match-bootstrap CI.
- Shown next to SkillCorner m_fail from ALT.3. Descriptive only.

### 3. Interpretation (written now; no margins)

- **(2) fails** (Δρ CI includes 0, or Δρ < 0). Then valuing the loss at the destination is not what drives the risk
  premium. It must come from V_success being anticorrelated with p. O6 is closed.
- **(2) passes and (3) passes.** The destination loss value is (at least partly) causing D's risk bias.
  - Whether to adopt is decided by (1), and (1) fails by construction (L1).
  - So the result is a documented mechanism, not an adopted score. Overriding O6 is an owner decision.
- **(2) passes and (3) fails.** The pass-level coupling moves, but not enough to change the player-level bias.
  Nothing is adopted.
- **(1), L2 under V3.** If it passes while L1 fails, this is reported as it is. O6 needs both.
- **(4)** only describes where the change comes from. It does not decide anything.

**FROZEN 22-10-2026 (v10.0, sections 1–3).** Results go in v10.1, below this line.


## v9.0 Turn-time pre-registration (22-10-2026)

Question: if the passer must rotate before he can play an option behind or beside him, the ball leaves later and the
defenders get that time. C7 ignores it. Does adding this delay as **physics** (not as a coefficient learned from
attempted-pass outcomes, which are censored by feasibility: orient.md 1.5) keep P calibrated, and does it remove part of
D's risk bias? Code: `scripts/step3v9_turn.py` (P), `scripts/step5_v9_turn.py` (EV, D, battery). Outputs:
`outputs/step3v9_*`, `outputs/step5_v9_*`. Constants: `STEP3_V9_*` / `STEP5_V9_*` in `src/analytics_cup/params.py`.

**Numbers seen before writing this section.** Only the published ones: orient.md (facing error, MIX spread, behind
shares), step 3 v7 / v8 results, step 5 v7.2–v8.1 and the v10.0 text. No turn time, delay, P, EV, D or battery number
with a turn delay was computed.

### 1. Model

**Delay inside the C7 physics (`STEP3_V9_FORM`, REGLA form).**
- For option k of a pass, δ_k ≥ 0 is the time between the snapshot (the contact frame, as in C7) and the release.
- During δ_k the ball stays at the passer and every player moves. So in `simulate4` every player's arrival logistic
  is evaluated at t + δ_k instead of t: a_j(t) = σ(β(t + δ_k − τ_j)), for attackers and defenders alike. The ball
  path, the flight time T and the clock of the ball are unchanged.
- δ_k is random (see below). The physical P of each destination row is E_δ[P_phys(δ)], computed with Q =
  `STEP3_V9_Q_NODES` equal-weight quantile nodes of δ_k. The factors, the AggQ/π aggregation and the option layer of
  C7 act on this P exactly as in C7.
- δ ≡ 0 is C7 exactly (checked to machine precision).
- Not modelled, and declared: a tackle on the passer during δ.

**The turn time is learned from pose, not from outcomes (`STEP3_V9_T_DEF`).**
- Data: the 2 pose matches (1925299, 1996435). The torso angle φ(t) is `torso_n` of `orient_gt_*` (10 fps). For every
  executed pass, ψ is the direction passer → receiver at contact, in the same frame as the orientation cache. The
  window runs from the passer's possession `frame_start` to the contact frame.
- **Release latency at offset a:** T(a) = (contact − the last frame in the window with |wrap(ψ − φ)| ≥ a) / fps.
  - T(a) = 0 if the angle at contact is already ≥ a. So the "free" angle that needs no turn is not set by hand: it
    comes out of the data.
  - A pass whose torso was never ≥ a from ψ in its possession is not in state a, and it gives no row at level a.
  - Per pass, T(a) is non-decreasing in a.
  - The speed at the crossing frame is kept as a covariate.
- **Conditional distribution model.** The empirical distribution of T among the training rows at level a (grid step
  `STEP3_V9_A_STEP_DEG`), optionally within k speed bins (training quantiles of the crossing speed).
  - Candidates: M0 = pooled over all levels (no angle, the null); M1 = angle only; M2_k = angle × k speed bins,
    k ∈ `STEP3_V9_SPEED_BINS`.
  - Between grid levels, quantiles are interpolated linearly.
  - **Selection (LEARNED):** the lowest mean CRPS out of match (leave-one-match-out: fit on one pose match, score the
    other; both directions, row-weighted).
- **Validation, out of match (both directions).**
  - (v-a) CRPS gain of the chosen model over M0. 95 % percentile CI by a pass bootstrap within the test match
    (B = `STEP3_V9_BOOT_B`), so all levels of a pass move together.
  - (v-b) Coverage of the 50 / 80 / 90 % central predictive intervals. With point masses at 0, the randomised PIT is
    used.
  - (v-c) Median T by angle band (0–45, 45–90, 90–135, 135–180°) for each fold.
  - Reported, no rule.
- **Application to an option.** The facing φ is uncertain. M = `STEP3_V9_M_DRAWS` facings are drawn from the passer's
  MIX predictive (orient.md 2.3). For each draw, a = |wrap(ψ_k − φ)| with ψ_k = passer → option position. The speed is
  the passer speed at contact. Q mid-quantiles of T(a, s) are taken per draw. δ_k's Q nodes are the Q mid-quantiles of
  the pooled M·Q sample.
- **Fallback (`STEP3_V9_NO_ORIENT`, REGLA):** δ = 0 where the facing or spread is NaN. The count is reported.
- **The T model used on the 20 matches** is fitted on both pose matches. For the 2 pose matches themselves (criterion
  2) the out-of-match T model is used.

**Fitting P (`STEP3_V9_LAYER`).**
- Main: the C7 physics of each of the 5 step 3 folds is frozen (`step3v8_v7slim.pkl`). The inner block (θ_C factors +
  option layer) is refitted in-fold with the delay, as in v8. OOF executed P and OOF option P come from the fold that
  holds the match out.
- The physics (t_react, v_max, σ, λ, κ) is not refitted: the delay is not a free parameter, and a full refit is ~10 h.
  This is declared.

### 2. Criteria

**(1) P is not made worse (executed passes, OOF, the 5 match folds).**
- Pairs: P_turn vs C7, both from the same pipeline. C7 = δ ≡ 0; the reproduction check is log-loss equal to the v7 file
  (v8 got 3.6e-7).
- Statistics: Δ log-loss = mean(ll_turn − ll_C7) per pass; ΔAUC; ΔECE (10 equal-count bins, the v8 `ece_slope`).
- CI: match bootstrap (B = `STEP3_V9_BOOT_B`, percentile 95 %), paired on the same resampled matches.
- **PASS iff all three hold:**
  - the CI of Δ log-loss is not entirely above 0;
  - the CI of ΔAUC is not entirely below 0;
  - the CI of ΔECE is not entirely above 0.
- The calibration slope is reported.
- Also reported: Δ log-loss in the slices |θ̂_chosen| ≤ 90° / > 90°, and the sensitivities `STEP3_V9_SENS` (press,
  point, no_refit).

**(2) Estimated vs real orientation (the 2 pose matches, all options).**
- P_turn(pose) uses the pose facing at contact, without spread. P_turn(est) is the main pipeline with the LOMO facing
  `pred_lomo` (not the in-sample final model) and the MIX spread. Both use the out-of-match T model.
- Reported:
  - the median and p90 of |P_turn(est) − P_turn(pose)|;
  - the median and p90 of the turn effect |P_turn(pose) − P_C7|;
  - Spearman of the two effects (P_turn − P_C7) over options;
  - the share of passes whose argmax-P option differs between est and pose.
- **Rule (no margin):** "the estimated orientation dominates" iff median |P_est − P_pose| ≥ median |P_pose − P_C7|.
  95 % CI of the difference of the two medians by a pass bootstrap.

**(3) v7 battery on D_turn** (as v10.0 (3)).
- EV_turn = P_exec·p_turn·V_s + P_exec·(1 − p_turn)·V_loss_dest + (1 − P_exec)·V_feas. This is the v5 formula with
  p_ge replaced by p_turn; the v5 double-counting rule did not fire, so p_ge = p. Check: the same code rebuilds `EV_ev`
  from p with max error < `STEP5_V5_EV_TOL`.
- D_turn = EV_turn(chosen) − Σ_j π_j EV_turn(j).
- **Main world:** v7.3 truths unchanged (main / zone / alt), with the agents' risk axis ℓ = logit p (v5). D_turn enters
  through the ScoreSpec interface and shares replicates, weights and draws with D (common random numbers).
  R = `STEP5_V7_REPS`, B = `STEP5_BOOT_B`.
- **Success requires all three:**
  - (a) Paired V1b bias, worst case: per replicate, d = bias_D − bias_Dturn. CI lower of d > 0. P(bias_Dturn <
    bias_D) is reported.
  - (b) V1a: D_turn passes V1a under every truth where D passes it.
  - (c) V4: the paired reliability difference D_turn − D does not have its CI entirely below 0, in both splits.
- **Sensitivity world (`STEP5_V9_WORLD_SENS`):** the truths and ℓ are rebuilt with p_turn, and both scores are run.
  - If (a) holds only in this world, it is reported as possibly circular. D_turn and its truth then share p_turn,
    just as D and the v7.3 truths share p.

**(4) Mechanism.**
- On passes with ≥ `STEP5_V9_MIN_K` options in the set: ρ_i = Spearman(EV, p) over the options.
  - Before: (EV_ev, p).
  - After: (EV_turn, p_turn).
- Statistic: the median over passes. Δρ = after − before, paired, match bootstrap (B = `STEP5_BOOT_B`, seed
  `STEP5_V7_SEED`, percentile).
- **"Approaches 0":** Δρ CI lower > 0 while the median before is < 0. **"Changes sign":** the CI lower of the median
  after is > 0.
- Also reported: the share of passes whose argmax-EV option changes, and for options with |θ̂| > 90° the mean
  p_turn − p.

### 3. Interpretation (written now; no margins)

- **(1) fails.** The turn delay as specified makes P worse on what players actually did. It is not adopted, whatever
  (3) shows. Check first whether the T model (the selection-biased latency, section 1) is the cause, using the press
  sensitivity.
- **(1) passes and (3) passes in the main world.** Ignoring the turn is a measurable part of D's risk bias. D_turn
  replaces D only by an owner decision that cites this, with (2) as the caveat on orientation error.
- **(1) passes, (3) fails.** The physics is fine but does not change the player-level bias. The turn is kept as an
  optional P refinement only if (2) says the estimated orientation does not dominate; it is not a fix for D.
- **(2) "estimated orientation dominates".** On the 20 matches, the per-option change is mostly orientation noise.
  Any (3) result is then read as an average effect, not as per-option correctness.
- **(4)** only explains (3). It does not decide anything.
- **Limits, declared now.**
  - T(a) is learned from passes that were made, so it is a latency of feasible passes. It may be slower (deliberate
    turns) or faster (only easy turns attempted) than the counterfactual turn. The press sensitivity bounds the first
    case only.
  - The pose sample is 2 matches.

**FROZEN 22-10-2026 (v9.0, sections 1–3).** Results go in v9.1, below this line.

## v10.1 Results (22-10-2026; criteria 1, 2, 4 measured, criterion 3 pending the full battery)

Run: `scripts/step5_v10_lossloc.py --stage ev` (70 s; log `outputs/step5_v10_ev.log`). The pretest on 2 matches took
4 s and is not reported.

**Checks.**
- The same code rebuilds EV_ev from the cached columns: max |Δ| = 0 (< `STEP5_V5_EV_TOL`).
- V_loss_dest = step 4 v3 `V_loss_iii` exactly (max |Δ| = 0).
- Every option in the set has a V_loss_point.
- The destination-bin state of the loss simulation is **not** the same state as `V_loss_iii`:
  - −V2 at the destination bin vs V_loss_iii: mean |Δ| 0.0077, max 0.18, Pearson 0.90 (`outputs/step4v10_checks.csv`);
  - so the new V3-model L2 compares the loss point with a destination value built in a slightly different way;
  - the third L2 row (v2, destination bin) measures this construction effect alone.

**(1) V(s): L1 / L2 (`outputs/step4v10_L1.csv`, `outputs/step4v10_L2.csv`).**
- **L1 is reproduced exactly: FAIL.** −0.054 m [−0.203; 0.122]. The slices also match v3.3.
- **L2, v2 (iii) is reproduced exactly: FAIL.** +0.00102 [0.00083; 0.00122].
- **L2, V3 model: FAIL in every slice.** All: +0.00094 [0.00079; 0.00113], n 1567. Spearman with EPV_loss: 0.815 at
  the loss point vs 0.830 at the destination. The gap is largest at 30+ m: +0.0024 [0.0019; 0.0029].
- The construction check (v2, destination bin) also FAILS: +0.00111 [0.00091; 0.00132]. The loss loses with either
  destination value.
- **Under O6 (v7.0) and v10.0 §2 (1): V_loss_point is NOT adopted.** On the real executed failed passes, the
  destination value predicts SkillCorner's value of the real loss state better than the loss-point value does.

**(2) Mechanism (`outputs/step5_v10_mechanism.csv`; 15 572 passes; match bootstrap B = 1000).**

| EV | median ρ(EV, p) within pass | share ρ > 0 | Δ vs destination |
|---|---|---|---|
| destination (EV_ev) | −0.224 [−0.236; −0.200] | 0.305 | — |
| loss point, main (v2 V) | −0.083 [−0.103; −0.055] | 0.432 | +0.141 [0.129; 0.145] |
| loss point, V3 (sens) | −0.055 [−0.079; −0.033] | 0.450 | +0.170 [0.150; 0.179] |

- **"Approaches 0": PASS** (Δ CI lower > 0, with the baseline < 0). **"Changes sign": FAIL** (CI upper < 0).
- The argmax-EV option changes in 12.9 % of passes (V3: 15.4 %).
- `STEP5_V10_MIN_K` = 5 gives identical numbers: every pass has at least 5 options in the set. The sensitivity is
  therefore uninformative.

**(4) Value of a failed pass by passer third (`outputs/step5_v10_third.csv`).**

| third | population | n | V_loss_dest | V_loss_point | point − dest |
|---|---|---|---|---|---|
| all | option set (pass mean) | 15 572 | −0.0269 | −0.0207 | +0.0062 [0.0056; 0.0067] |
| all | executed failed | 2 440 | −0.0045 | −0.0069 | −0.0024 [−0.0027; −0.0022] |
| defensive | executed failed | 816 | −0.0186 | −0.0221 | −0.0035 [−0.0041; −0.0029] |
| middle | executed failed | 943 | −0.0041 | −0.0058 | −0.0017 [−0.0019; −0.0015] |
| attacking | option set (pass mean) | 3 114 | −0.0081 | +0.0003 | +0.0083 [0.0078; 0.0088] |
| attacking | executed failed | 681 | +0.0121 | +0.0100 | −0.0021 [−0.0023; −0.0019] |

- **In the attacking third a failed executed pass is still worth more than zero:** +0.010 at the loss point vs +0.012 at
  the destination. The loss point does not remove the positive sign seen in ALT.3.
- Over the option set, the loss point makes losses **less** costly on average (+0.006), most of all in the attacking
  third. So the effect in (2) comes from **how** the loss value covaries with p across the options of a pass, not from
  a larger average penalty.

**L3 (descriptive, `outputs/step5_v10_l3.csv`).** Low-P_exec threshold = 0.971, the 5 % quantile of P_exec at the
choice. Share of best-EV options below it: 0.107 (destination), 0.100 (loss point), 0.096 (V3).

**(3) Pending: the full battery (about 60 min plus the BCa, measured 1.79 s per replicate).** The pretest (R = 10)
reproduces D and D_hooktest exactly and writes `D_loss|bias`. Under the v7 convention, pretest numbers are not results.

**Reading so far (by the v10.0 §3 rules).**
- (2) passes as "approaches 0". Valuing the loss at the destination accounts for part of the within-pass coupling
  between EV and risk: about 60 % of the median ρ, from −0.22 to −0.08.
- The coupling stays negative, so the rest comes from V_success.
- (1) fails on both L1 and L2. **O6 does not adopt V_loss_point.**
- Whether D_loss lowers the player-level V1b bias is decided by (3). Even if it does, adoption would be an owner
  decision that overrides O6.

## v9.1 Results (22-10-2026): procedure outputs and pretests only; the full run is pending

**T(a) learned from pose** (`outputs/step3v9_learn_*.csv`, `step3v9_run.log`).
- Pose rows: 1 658 passes (840 + 818), all with pose at contact; 27 600 (pass, level) rows.
- **Selection, out-of-match CRPS** (pooled):

  | model | CRPS |
  |---|---|
  | M0 | 0.3715 |
  | M1 | 0.27481 |
  | **M2 (2 speed bins), chosen** | **0.27479** |
  | M3 | 0.2789 |

  M1 and M2 are tied in practice: M2 wins one test match and M1 the other.
- **CRPS gain over M0**, out of match:
  - 0.097 [0.081; 0.112] (test 1925299);
  - 0.097 [0.081; 0.112] (test 1996435).
- **Coverage, 50 / 80 / 90 %:**
  - 48.4 / 78.1 / 89.2 (test 1925299);
  - 50.0 / 81.0 / 90.0 (test 1996435).
- **Median T by band:**

  | band | median T | share with T = 0 |
  |---|---|---|
  | 0–45° | 0 s | 74–78 % |
  | 45–90° | 0.3–0.4 s | |
  | 90–135° | 0.9 s | |
  | 135–180° | 1.3–1.5 s | |

- **Final model at the median speed** (median [q0.07; q0.93]):

  | angle | median T |
  |---|---|
  | 90° | 0.7 s [0; 2.7] |
  | 135° | 1.3 s [0.1; 3.5] |
  | 180° | 1.85 s [0.9; 4.5] |

**Checks** (`outputs/step3v9_checks.csv`, match 1874553).
- The delay code path at δ ≈ 0 equals `v4.simulate4` exactly (max |ΔP_row| = 0).
- Timing: one likelihood evaluation takes 8.2 s with Q = 14, against 1.0 s for C7.
- **Quadrature, (M, Q) = (256, 14) vs (1024, 28):** mean |ΔP_row| = 0.0036, max 0.039.
  - At (64, 7) vs (256, 14) it was 0.0074. So Q and M were raised to 14 and 256 (`params.py` note). This is a NUMERIC
    change made before any criterion number existed.
  - The residual is about 5 % of the mean row-level turn effect. The mean delay keeps creeping up with Q (heavy upper
    tail), so it is reported here as an open numeric item.
- **Battery plumbing.** An extra score identical to D gives a paired V1b d of exactly 0 in every replicate (R = 10
  pretest). Full run: 1.6 s per replicate, about 54 min per world.

**Option-stage bug: fixed (22-10-2026, before any criterion number).**
- Cause: `opt_fitter` (copied from v8) was not the production path, which is `v4.predict4` (= v6 `predict6`) and then
  Platt on `p_raw`, called on the whole held-out frame of the fold.
- Now the option P is that call. The delay enters per row of the frame, and the frame keeps the same 6 000-option
  chunks (the time grid of `simulate4` depends on the chunk).
- **Check** (`step3v9_checks.csv`), recorded fold θ + Platt, δ = 0, against `step3v7_option_psuccess.p`: max |Δp| =
  **0** on all 31 280 options of fold 3 and all 30 030 options of fold 4 (8 matches).
  - The same holds through the delay code path at δ ≈ 0 (fold 4): max |Δp| = 0.
  - Executed passes are reproduced as well. The summary also checks the Platt'd executed P against `C_p_cal`.
- Criterion 1 is computed on the published quantity (layer + Platt, Platt refitted in-fold per variant).
- Options are computed for C7 and main, which feed step 5. The pose variants (criterion 2) are computed on the pose
  match frame, with their own C7 on that frame. The press / point / no_refit sensitivities are executed-pass only, as
  criterion 1 is.

**Quadrature: Q = 28, M = 1024** (`params.py`), by the fix-if-fixable rule. The (256, 14) vs (1024, 28) difference
(mean |ΔP_row| 0.0036) is not negligible against a row-level turn effect of ~0.075. The criterion CIs were not
computed, so that comparison is not available. (256, 14) is kept as the pretest setting. The T-quantile table is now
vectorised; it is identical to the per-row computation (max |Δ| = 0).

**Paired V4 (3c)** now reads the battery's own BCa paired difference (`*_v4v5.csv`, shared bootstrap rows). Self-test
with a score identical to D: 0 [0; 0] in both splits.

**Times (Q = 28, M = 1024; measured in the smoke run of fold 3):**
- Options of one match: main ~270 s.
- Executed main: ~38 s per 1 600 passes.
- Pose variants: ~270 s each.
- Nodes: ~10 min.
- Each fold: ~40 min; folds 3 and 4: ~50 min. Total ~3.5 h, or ~2 h in two windows.
- Battery: ~55 min per world.


## v11.0 Does risk pay? pre-registration (22-10-2026)

Question: at **population** level, is the risk premium of the model real? When the passer chooses a riskier option
(lower P) instead of a safer one, does the real outcome difference that follows look like the EV difference the model
predicts? Code: `scripts/step5_v11_riskpays.py`. Outputs: `outputs/step5_v11_*`. Constants: `STEP5_V11_*` in
`src/analytics_cup/params.py`.

**Why this test.** D = EV_c − Σπ·EV rewards risk (v7 battery, v7.3–v10.1). Within a pass EV rises as P falls (median
ρ(EV, p) −0.22, v10.1). O5 removes that association by construction, so if the premium is real O5 also removes a
legitimate part (v7.0 §3). V5 cannot decide it: player-level real value has reliability 0.10 (v7.2). This test pools
all passes instead of players.

**Numbers seen before writing this section.** (a) Published results only: v7.2, v7.4 constants (the O1 fold
coefficients and OOF log-likelihood), v8.1, v10.1, step 4 ALT.1–ALT.6. (b) Cache column **names** (no values) of
`step5v5_pass_outputs`, `step5v5_option_outputs`, `step5v6_final_option_values`, `step4_alt_real_W5/W30`,
`step4_alt_targets`, `step3v5_next_possession`. No outcome, contrast, propensity or overlap number of v11 was computed.

### 1. Units, treatment, model prediction

- **Unit:** pass i with chosen option c_i, option set J_i (the v5 set, as the battery `load()`). 15 572 passes before
  outcome-availability filters.
- **Risk axis:** ℓ_ij = logit P_ij (P = P_exec·p_ge, the battery risk axis).
- **Treatment (`STEP5_V11_TREAT`, REGLA):** T_i = 1 if ℓ_c < E_π[ℓ] (the chosen option is riskier than the D reference
  expects), else 0. R_i / S_i = the options of J_i with ℓ below / not below E_π[ℓ]. Anchored on D's own reference π,
  because the question is about D's premium.
  - Sensitivity (`STEP5_V11_TREAT_SENS`, REGLA): the reference mean under π′ instead of π; and the continuous relative
    risk r_i = E_π[ℓ] − ℓ_c (method B below).
- **Behaviour (propensity) model (`STEP5_V11_PROPENSITY`):** π′ of option O1 (v7.0 §3): conditional logit over J_i on
  (log π, ℓ), fitted out of fold by match fold (LEARNED; no new rule). It is risk-aware, unlike π, which is needed
  because T is defined on risk.
  - Reproduction check: OOF mean log-likelihood of the real choices must equal `STEP5_V7_DIAG_O1_oof_ll` (v7.4) to
    1e-6.
  - e_i = Pr(T_i = 1 | x_i) = Σ_{j∈R_i} π′_ij. Within an arm the behaviour policy is π′ renormalised on the arm.
  - Sensitivity: π (D's geometric reference) as the propensity.
  - A conditional logit cannot use pass-level covariates, so pass-level situation enters only through option geometry.
    This is why the placebo (§4) and the covariate-adjusted method B exist.
- **Model prediction per arm:** μ1_i = Σ_{R_i} π′_ij EV_ij / e_i, μ0_i = Σ_{S_i} π′_ij EV_ij / (1 − e_i).
  **τ_model = mean_i(μ1_i − μ0_i)** over the analysis population: the EV gain the model predicts from choosing riskier,
  in comparable situations. It uses no outcome.

### 2. Outcomes (no new window; pairs (Y, EV) on the same scale)

Next state = the first next `player_possession` (`step3v5_next_possession` n1; the same next state as `real_ev` for
failed passes and as ALT.3). Sign s = +1 if n1 is the passer's team, −1 otherwise. States are joined to the step 4 real
states on (match_id, n1_player, n1 start frame); the match rate is reported.

| role | Y_i (passer's side) | model counterpart EV | window |
|---|---|---|---|
| **main** | s · SkillCorner net EPV at the next state (`y` = for_start − against_start, the step 4 target) | EV (`EV_ev`, the D EV) | none (state value) |
| sens 1 | `real_ev` (`STEP5_REAL_VALUE`: OOF V at the real next state) | EV | none |
| sens 2 | s · y_W at the next state, xG-weighted shots for − against | `EV_alt_sens` | W = 30 s (`STEP4_ALT_W_SENS`, REGLA) |
| sens 3 | s · y_W at the next state | `EV_alt` | W = 5 s (learned in ALT.2, at the grid edge) |
| descriptive | s · goals in W (g_W), W = 30 s | none (τ_real only) | as sens 2 |
| mechanism | loss of possession 1 − [n1 same team] | 1 − P | none |

- **Why the main is SkillCorner EPV.** It is in the units of EV (V is distilled from it) and it is measured at the
  **real** next state by a model that is independent of our P, our hypothetical states and our V.
  - `real_ev` uses our V on the real state. It shares the V model with EV, so a V bias that favours forward states would
    partly cancel. That is why it is a sensitivity.
  - The shot targets are the least model-dependent, but the noisiest. V_alt is not validated (ALT.6), so their EV
    counterpart is provisional.
- Passes with a missing Y are dropped per outcome; the n and the share are reported. Missingness by arm is reported.

### 3. Estimand and methods

**Estimand.** τ_real = E[Y(R) − Y(S)]: the real outcome difference between choosing among the riskier options and
choosing among the safer ones (each with the behaviour policy restricted to that arm), averaged over comparable
situations. **δ = τ_real − τ_model.** κ = τ_real / τ_model is reported when the τ_model CI excludes 0.

**Method A, PRINCIPAL: augmented IPW (doubly robust) with the model EV as the outcome model.**
- u_i = Y_i − EV_{i,c} (the calibration residual of the chosen option).
- w1_i = T_i / e_i, w0_i = (1 − T_i) / (1 − e_i), Hajek-normalised per arm.
- **δ̂ = Σ w1 u / Σ w1 − Σ w0 u / Σ w0**, τ̂_real = τ̂_model + δ̂.
- **Why principal.** It estimates the asked contrast directly in EV units. It is doubly robust:
  - if EV is calibrated for every option, E[u | j, x] = 0 and δ = 0 whatever the propensity;
  - if π′ is the true behaviour, δ is unbiased whatever EV.
  So a nonzero δ needs both a miscalibrated EV and a working propensity, which is exactly the claim to be tested.
- **Overlap (`STEP5_V11_TRIM`, LEARNED):** the Crump, Hotz, Imbens & Mitnik (2009) optimal trimming rule. α is learned
  from the e_i distribution (α = 0 when no trimming lowers the variance bound), and only passes with e ∈ [α, 1 − α] are
  kept. τ_model is computed on the same kept passes.
  - Sensitivities: no trimming; overlap weights (Li, Morgan & Zaslavsky 2018: w1 = T(1 − e), w0 = (1 − T)e), which need
    no threshold but change the target population. Both are reported.
- **Positivity diagnostics:** quantiles of e by arm, the share trimmed, the effective sample size per arm (Kish), and the
  weighted standardised mean difference by arm of each `STEP5_V2_SITUATION` variable and of the placebo Y_pre.

**Method B, SENSITIVITY: covariate-adjusted calibration regression.**
- OLS across passes: u_i = a + c·r_i + γ′S_i + ε, with S = `STEP5_V2_SITUATION` + Y_pre.
- c is the change in the calibration residual per logit unit of extra risk. Under H_real c = 0; under H_inflat c < 0.
- Translated to the A scale: δ_B = c · (mean r | T = 1 − mean r | T = 0).
- **Why sensitivity.** It adjusts for pass-level situation, which π′ cannot. But it assumes linearity in r and does not
  target the arm contrast directly.
- **Diagnostic, calibration slope by arm:** Y ~ a_T + b_T · EV_c separately for T = 0 and T = 1; b1 − b0 and a1 − a0
  are reported, descriptive.

**Mechanism diagnostic.** Method A with Y = loss and EV = 1 − P: the real vs predicted loss-rate contrast. P is
calibrated on executed passes, so this is expected near 0. If it is near 0, any δ in the main outcome comes from the
values (V_s, V_loss, V_feas), not from P. It is also reported by passer third (`P.third_x`, as ALT.3; descriptive).

**Inference.**
- CIs from a match bootstrap: B = `STEP5_BOOT_B`, percentile, level `STEP5_CI_LEVEL`, seed `STEP5_V7_SEED`.
  Paired: τ_model, τ_real and δ come from the same resampled matches.
- π′ is held at its OOF values (fitted on other folds). α is held at its full-sample value. So the CI omits propensity
  estimation error; this is reported as a limitation.
- 20 clusters: percentile CIs may be narrow. The BCa CI (the `step5_gate` machinery) is reported as a sensitivity.

**Assumptions (stated, not testable in full).**
1. **No unmeasured confounding of the arm choice** given the option geometry and risk (π′). This is the weakest point. A
   passer who sees that a risky pass will work (a receiver's run the tracking state does not show) picks it more
   often, so real risky outcomes would beat EV. That biases δ **upwards, towards H_real**. The placebo (§4) and
   method B with situation controls check it only partly.
2. **Positivity:** 0 < e_i < 1, checked with the diagnostics above.
3. **SUTVA:** one pass's choice does not change another's outcome. Consecutive passes of one possession share a future,
   so the match bootstrap is the inference unit.
4. Y at the first next state is the relevant outcome. A longer horizon is covered only by sens 2.

### 4. Controls

- **Placebo (pre-treatment outcome) (`STEP5_V11_PLACEBO`).** Y_pre = SkillCorner net EPV at the passer's own possession
  start (the step 4 real state of the pass event), from the passer's side. It is fixed before the choice. Model
  counterpart = 0. τ_pre = the Hajek IPW arm difference of Y_pre (method A weights, same trimming).
  - **Rule:** if the τ_pre CI excludes 0, the weighting does not balance a strong prognostic pre-pass variable. The
    method A verdict is then labelled **confounded**, and the verdict is taken from method B (which adjusts for Y_pre)
    only if A and B give the same category; otherwise inconclusive.
- **Overlap:** as §3. If α > 0, the analysis population is the trimmed one and the share trimmed is reported next to
  every number.
- **Plumbing check:** with Y := EV_c (a perfectly calibrated synthetic outcome) the code must give δ̂ = 0 exactly, in
  the full sample and in every bootstrap replicate. With Y := EV_c + k·(E_π[ℓ] − ℓ_c) for a negative k, method A must
  give δ̂ < 0. The k used is reported. This is a code test, not a criterion.

### 5. Power (`STEP5_V11_POWER`)

- **Binding rule, computed in the run.** MDE80 = (z_{1−(1−CL)/2} + z_{0.80}) · SE_boot(δ̂) = 2.80 · SE_boot(δ̂) at
  CL = 0.95. The SE is the SD of the bootstrap replicates of δ̂. Power 0.80 is a convention (REGLA); the 0.90 MDE
  (3.24 · SE) is also reported.
- **Powered** iff MDE80 ≤ |τ̂_model|: the test can detect, with 80 % power, a real premium that is entirely absent.
  The anchor is the model's own premium, so no margin is invented.
- **A-priori order of magnitude (arithmetic on published numbers only, not binding).** ALT.3: SkillCorner EPV after
  completed passes 0.01691 [0.01594; 0.01784], n = 13 357, match bootstrap. That gives SE ≈ 0.00048 for a mean over
  ~13 000 passes. With two arms of ~7 800 passes each, SE(difference) ≲ 0.00048·√2·√2 ≈ 0.0010, so MDE80 ≲ 0.0027 in
  EPV units. Residualising on EV_c and the within-match pairing should lower it; IPW weights raise it.
  - For scale: the completed-minus-failed gap in SkillCorner EPV is ≈ 0.019 (ALT.3).
  - So a premium that is a few tenths of a percentage point of EPV is about the smallest detectable. Whether τ_model is
    that large is decided by the binding rule.

### 6. Hypotheses and decision rule (written now; no margins)

Main outcome, method A, with the trimmed population:

| result | condition | meaning | consequence |
|---|---|---|---|
| **moot** | τ̂_model CI includes 0 | the model predicts no population risk premium in this contrast | report; v11 decides nothing |
| **H_inflat** | δ̂ CI upper < 0 | the real premium is smaller than the model's | the model overvalues risk. If the τ̂_real CI upper ≤ 0 (no real premium): **O5** is the right direction. If the τ̂_real CI lower > 0 (real but smaller): a **D recalibrated** by the real premium is preferred over O5 (O5 would also remove the real part); its form needs a new pre-registration |
| **H_real** | δ̂ CI includes 0 **and** τ̂_real CI lower > 0 **and** powered | the real outcome reproduces a positive premium of the model's size | the premium of D is real at population level: risk is not a bias of the value. **O5 would remove legitimate signal.** D stays the score; the v7 synthetic V1b bias is reported as mechanical credit for risk that real outcomes support |
| **H_extra** | δ̂ CI lower > 0 | risk pays more than the model says | as H_real for O5; the model is conservative about risk |
| **inconclusive** | any other case (including not powered) | the data cannot separate a real premium from an inflated one | v11 does not change the selection made by the v7 / v10 rules. The write-up must say that the real risk premium is undetermined, give the MDE80, and show D and O5 side by side for the headline cases |

- The placebo rule of §4 is applied first.
- **Robustness clause.** The verdict is "robust" if sens 1 (real_ev) and method B give the same category. Every flip
  across sens 1–3, the trimming / weighting sensitivities, π as propensity, the π′ threshold and BCa is listed.
- The shot outcomes (sens 2–3) are reported but cannot override the main: V_alt is not validated.
- Animations (review-with-animation rule): after the verdict, 4 passes from the T = 1 arm with the largest |u_i| and
  4 from the T = 0 arm, drawn with seed `STEP5_V7_SEED` (`step5_animate.py` defaults). Illustration only.

**FROZEN 22-10-2026 (v11.0, sections 1–6).** Results go in v11.1, below this line.

## v11.1 Amendment (22-10-2026, before any full v11 run)

**Status when written.** Only a plumbing pretest of v11.0 had been run (`--matches 3 --B 50`, `_pretest` files). No
full v11 run exists. No v11 outcome, contrast, MDE or verdict value was read before this amendment. The pretest of
this amendment (§6) was also plumbing only: it checked shapes and missing columns, not values. Results now go in
**v11.2**. This amendment replaces v11.0 §6 (decision rule) and the last two bullets of the robustness clause. v11.0
§1–5 still hold.

### 1. Problem: the EPV outcome alone is nearly circular

- The v11.0 main outcome is SkillCorner EPV at the real next state. Our V(s) is distilled from that same EPV (step 4,
  `outputs/step4_value.md`), and EV is built from V.
- So if the risk premium of D comes from how EPV values attacking states, or from EPV treating a loss far from goal as
  cheap, the real outcome inherits the same valuation. Then δ ≈ 0 and the test returns H_real **by construction**.
- The bias runs one way: it pushes towards "the premium is real" (δ towards 0 or above). It cannot make a real premium
  look inflated. So EPV evidence **against** the premium (δ < 0) stays informative. EPV evidence **for** it does not.
- **Consequence written now: the EPV outcome alone can never confirm H_real (or H_extra).**

### 2. Co-principal outcome: shots, independent of any value model

- **Y_shots = s · y_W at the real next state**: xG-weighted shots for minus against in [t, t + W], from SkillCorner's
  shot events and xG. It uses none of our models (no V, no V_alt, no P). Same sign s and next state as v11.0 §2.
- **Windows:** the two ALT windows only, W = 30 s (`STEP4_ALT_W_SENS`, REGLA) and W = 5 s (learned in ALT.2, at the
  grid edge). No new window. These are the v11.0 sens 2 and sens 3, promoted to co-principal
  (`STEP5_V11_COPRIMARY`, REGLA).
- **Same estimator as the main:** method A (AIPW, Hajek), the same π′ propensity, the same Crump trimming, the same
  match bootstrap and placebo. Method B is also run for both windows (placebo rule).
- **Mechanism (descriptive, not a criterion):** method A with Y = real loss of possession and model counterpart 1 − P
  (the v11.0 mechanism row), reported next to the combined verdict. If it is near 0, any δ comes from the values, not
  from P.

### 3. Comparison with the model in the same units

**Rule:** for each window, δ_shots(W) = τ_real − τ_model is computed against the model EV built on the shot target of
that window: **EV_alt_sens for W = 30 s, EV_alt for W = 5 s** (as the v11.0 sensitivities already do). Power is judged
in the same units: **MDE80_shots(W) ≤ |τ̂_model,alt(W)|**, both in xG units of that window.

**Why this and not a unit-free comparison.**
- EV_alt uses the same P_exec, p_ge and option geometry as D, and the same V architecture and features. Only the
  target differs: shots in W, not SkillCorner EPV. So τ_model,alt is "the premium our model structure predicts when its
  values are learned from shots". It shares nothing with EPV, which removes the circularity.
- τ_real is consistent for the real premium whatever outcome model is used, if π′ is right (double robustness, v11.0
  §3). So V_alt's quality affects only τ_model,alt, which is by definition the model's own prediction.
- A sign-and-ratio comparison against the EPV premium (κ_shots vs κ_EPV) needs no common units, but it has no CI for
  the ratio when τ_model is near 0 and gives no MDE in the needed units. So it is reported, not used to decide.
- **Limitation, stated now:** V_alt is not validated (ALT.6). If V_alt is wrong in a way that changes the premium it
  predicts, δ_shots measures a different model's premium. Two safeguards:
  1. **Value-model-free check (`STEP5_V11_SHOTS_FREE`, REGLA, reported):** the same AIPW with outcome model 0, i.e. the
     plain Hajek IPW arm difference of Y_shots. It uses no value model at all. Its sign and CI are reported next to
     τ_real,shots.
  2. **Ratios (reported):** κ = τ̂_real / τ̂_model for EPV and each window (only when the τ_model CI excludes 0).

**Two windows, one component: intersection-union.** Both windows are nested horizons of the same outcome and test the
same hypothesis. A category of the shots component is given only if both windows give it (Berger 1982,
intersection-union: no α split is needed). Otherwise:
- any window MOOT → shots MOOT;
- both non-rejecting but at least one unpowered or with τ_real CI including 0 → UNDETERMINED or SUPPORT_UNPOWERED;
- else → WINDOWS_DISAGREE.

This also stops the W = 5 s choice, which sits at the grid edge, from driving the result alone.

### 4. Decision rule (replaces v11.0 §6; `STEP5_V11_COMBINED_RULE`, REGLA; no margins)

**Category of one component** (method A, trimmed population). The v11.0 placebo rule is applied first: if the τ_pre CI
excludes 0, the A category is kept only if method B's δ_B gives the same direction (CI below 0 / above 0 / including 0).
Otherwise the category is CONFOUNDED.

| category | condition |
|---|---|
| MOOT | τ̂_model CI includes 0 |
| REJECT_DOWN | δ̂ CI upper < 0 (real premium smaller than the model's) |
| REJECT_UP | δ̂ CI lower > 0 |
| SUPPORT | δ̂ CI includes 0, τ̂_real CI lower > 0, and MDE80 ≤ \|τ̂_model\| |
| SUPPORT_UNPOWERED | as SUPPORT but MDE80 > \|τ̂_model\| |
| UNDETERMINED | δ̂ CI includes 0 and τ̂_real CI includes 0 |

**Combined verdict** (E = EPV component, S = shots component), applied in this order:

| verdict | condition | consequence (as v11.0 §6) |
|---|---|---|
| **moot** | E is MOOT | v11 decides nothing |
| **NO CONCLOENT** (confounded) | E or S CONFOUNDED | placebo fails and B does not confirm |
| **NO CONCLOENT** (opposite) | one REJECT_DOWN and the other REJECT_UP | the two outcomes contradict each other |
| **H_inflat [shots]** or **[shots + EPV]** | S REJECT_DOWN | as v11.0 H_inflat: "no real premium" if τ_real,shots CI upper ≤ 0 in both windows → O5 direction; "real but smaller" if CI lower > 0 in both → recalibrated D (new pre-registration); else "undetermined". EPV support does not override this, because it is biased towards the premium (§1) |
| **NO CONCLOENT** (discordant) | E REJECT_DOWN and S SUPPORT | independent powered evidence for the premium contradicts EPV |
| **H_inflat [EPV]** | E REJECT_DOWN and S is not SUPPORT | EPV rejection is credible (the circular bias runs the other way) and there is no powered contrary evidence |
| **H_extra** | S REJECT_UP (and E not REJECT_DOWN) | as v11.0 H_extra. E REJECT_UP alone never gives H_extra |
| **H_real** | E is SUPPORT or SUPPORT_UNPOWERED (δ_EPV CI includes 0 and τ_real,EPV CI lower > 0) **and** S is SUPPORT (both windows: δ CI includes 0, τ_real CI lower > 0, MDE80 ≤ \|τ_model,alt\|) | as v11.0 H_real: O5 would remove legitimate signal |
| **NO CONCLOENT** | any other case | the reason is written: shots unpowered (with both MDE80 and \|τ_model,alt\|), shots MOOT (EV_alt predicts no premium), windows disagree, τ_real CI includes 0, or "EPV alone says risk pays more (circular)". v11.0 inconclusive consequence applies |

- **EPV alone cannot confirm H_real** (§1). H_real needs the independent shots outcome to be powered and not to reject.
- H_inflat is reached if **either** outcome rejects significantly, unless the other gives contrary evidence that is
  independent and powered. The verdict label names which outcome rejected.
- Every component reports its MDE80 and MDE90 next to |τ̂_model| in its own units.
- **Robustness (replaces the last two v11.0 bullets).** The combined rule is applied to every configuration: π as
  propensity, the π′ threshold, no trimming, overlap weights. Every flip against the main row (main / trim) is listed.
  v11.0 sens 1 (`real_ev`), method B, BCa and the value-model-free check are reported next to it. The v11.0 sentence
  "the shot outcomes cannot override the main" is withdrawn.
- The per-outcome v11.0 verdict table (`step5_v11_verdict.csv`) is still written, for transparency only. It does not
  decide.

### 5. Implementation (`scripts/step5_v11_riskpays.py`, `src/analytics_cup/params.py`)

- New constants: `STEP5_V11_COPRIMARY`, `STEP5_V11_SHOTS_FREE`, `STEP5_V11_COMBINED_RULE` (all REGLA).
- Method A for sens 2 and sens 3 now also runs in every sensitivity configuration (before: main outcome only). Method B
  for them in the π and π′-threshold configurations too. Rows are only added: every v11.0 output is unchanged.
- New output **`outputs/step5_v11_verdict_combined.csv`**: one row per (config, weights). Columns: verdict, reason,
  `is_main`, placebo flag, E and S categories, then per component (EPV, sens2 = W30, sens3 = W5): τ_model, δ, τ_real
  with CIs, MDE80, MDE90, powered, κ, n, B direction; then the value-model-free shots τ_real with CI, and the mechanism
  (loss vs 1 − P) δ with CI and MDE80.

### 6. Pretest (plumbing only; no value read) and command

- `python scripts/step5_v11_riskpays.py --matches 3 --B 20`: π′ reproduces v7.4 (|diff| 0), and both plumbing checks
  pass (asserts). It wrote `step5_v11_verdict_combined_pretest.csv` (5 rows: main × {trim, none, overlap}, π, π′
  threshold). The main row has every component column filled, except κ and B direction, which are empty by design
  when undefined. Wall time 13 s, mostly loading.
- **Full run (cmd, from the project root):**
  `python scripts\step5_v11_riskpays.py > outputs\step5_v11.log 2>&1`
  (B = `STEP5_BOOT_B`, 20 matches). Expected wall time: a few minutes. The bootstrap is a matrix product over per-match
  sums, so the cost hardly grows with B.

**FROZEN 22-10-2026 (v11.1 amendment, sections 1–6).** Results go in v11.2, below this line.


## v11.2 Results (22-10-2026)

**Run.** `python scripts\step5_v11_riskpays.py` (B = 1000, 20 matches; log `outputs/step5_v11.log`). The decision is read
from `outputs/step5_v11_verdict_combined.csv` (v11.1 §4). `step5_v11_verdict.csv` (the per-outcome v11.0 table) is
reported for transparency only. Illustration cases: `outputs/step5_v11_anim_cases.csv`.

**Checks (log).**
- 15 572 passes, K = 10. π′ OOF mean log-likelihood equals v7.4 (|diff| 0).
- Next possession found 0.9995; next state joined to a step 4 real state with SkillCorner EPV 0.9759; placebo state
  found 0.9711, and its frame equals the pass `frame_start` in every case (1.0000).
- Plumbing: with Y = EV_c, |δ| = 0 (full sample and max over replicates). With Y = EV_c + k·sd(EV_c)·r_std, k = −1,
  δ = −0.0301 (< 0, as required).
- Main configuration: T = 1 share 0.305; Crump α 0.1053; 14 532 passes kept after trimming.

**Combined verdict (v11.1 §4): NO CONCLOENT in all 5 configurations.**

| config | weights | E (EPV) | S (shots) | verdict | reason (CSV) |
|---|---|---|---|---|---|
| **main** | **trim** | UNDETERMINED | UNDETERMINED | **NO CONCLOENT** | shots do not reject; τ_real CI includes 0 or unpowered |
| main | none | UNDETERMINED | UNDETERMINED | NO CONCLOENT | same |
| main | overlap | UNDETERMINED | UNDETERMINED | NO CONCLOENT | same |
| π as propensity (`prop_pi`) | trim | **CONFOUNDED** | UNDETERMINED | NO CONCLOENT | placebo excludes 0 and method B does not confirm |
| π′ threshold (`treat_pi1mean`) | trim | UNDETERMINED | UNDETERMINED | NO CONCLOENT | same as main |

No configuration flips against the main row.

**Main row (main / trim), per component** (`step5_v11_verdict_combined.csv`; match bootstrap 95 %):

| component | n | τ_model | τ_real | δ = τ_real − τ_model | MDE80 | category |
|---|---|---|---|---|---|---|
| EPV | 14 184 | 0.00069 [0.00038; 0.00099] | 0.00030 [−0.00048; 0.00113] | −0.00039 [−0.00119; 0.00052] | 0.00126 (> \|τ_model\|: unpowered) | UNDETERMINED |
| shots W = 30 s (vs EV_alt_sens) | 14 525 | −0.00116 [−0.00158; −0.00077] | −0.00002 [−0.00217; 0.00241] | +0.00114 [−0.00109; 0.00361] | 0.00352 | UNDETERMINED |
| shots W = 5 s (vs EV_alt) | 14 525 | 0.00089 [0.00068; 0.00109] | 0.00152 [0.00040; 0.00262] | +0.00063 [−0.00049; 0.00170] | 0.00150 (> \|τ_model\|) | SUPPORT_UNPOWERED |

- Shots component (intersection-union of the two windows): **UNDETERMINED**.
- **The EPV test has no power:** τ_model ≈ 0.0007 against MDE80 ≈ 0.0013. The same holds in every configuration except
  `treat_pi1mean`, where MDE80 0.00096 ≤ τ_model 0.00100 but the τ_real CI includes 0 (−0.00008; 0.00130).
- **Placebo: the τ_pre CI excludes 0 in all 5 configurations** (`placebo_excludes_0` = True). The riskier choices are
  made from states that already differ before the pass, so there is confounding that π′ does not remove. By the v11.1
  rule, method B gives the same direction (non-rejection) in 4 configurations and the category is kept; with π as
  propensity B rejects downwards and EPV becomes CONFOUNDED.
- **Value-model-free check** (`STEP5_V11_SHOTS_FREE`, Hajek IPW, no outcome model), main / trim:
  - W = 5 s: **+0.0026 [0.0014; 0.0038]** xG for minus against;
  - W = 30 s: −0.0007 [−0.0028; 0.0018], null.
- **Mechanism** (Y = real loss of possession, model counterpart 1 − P; descriptive, v11.1 §2): τ_model 0.235,
  τ_real 0.218, **δ −0.017 [−0.033; −0.001]**, MDE80 0.023. The riskier choice loses the ball more often, slightly less
  than P predicts.
- Per-outcome v11.0 table (transparency only, log): sens 1 (`real_ev`) gives H_extra in main / trim, δ +0.00125
  [0.00057; 0.00196]; the mechanism row is labelled "H_inflat (real but smaller)" there. Neither decides: v11.1 §4
  replaced that table, and the mechanism is descriptive.

**Consequence (v11.0 §6, inconclusive).** v11 does not change the selection made by the v7 / v10 rules. The write-up
must say that the real risk premium is undetermined.

**Descriptive reading (not a decision; written after seeing the numbers).** Nothing here suggests that the model
overvalues risk-taking:
- the EPV δ is centred near 0;
- at 5 s the real shot difference is positive with and without a value model, and above the model's at the point
  estimate;
- the mechanism δ < 0 says P slightly overstates the extra loss risk of the riskier choice, which would make the model
  undervalue risk, not overvalue it.

This cannot be used as evidence for H_real: the EPV test is unpowered, the 30 s window is null, and the placebo shows
pre-pass imbalance.

## v10.2 Battery result (22-10-2026; v10.0 §2 (3))

**Run.** v7 battery with D, Dpct and D_loss on common random numbers (log `outputs/step5_v10_battery.log`, 2 401 s;
outputs `step5_v10_summary.csv`, `step5_v10_paired_bias.csv`, `step5_v10_v4v5.csv`, report `step5_v10_report.log`).
Usable truths (O0 passes V1a): main, zone, alt. Check: max |EV_ev rebuilt − battery main truth| = 0.

| criterion | result | source |
|---|---|---|
| (a) paired V1b bias, worst case, d = bias_D − bias_Dloss | **0.127 [0.046; 0.258]**, P(bias_Dloss < bias_D) = **0.997**: PASS | `step5_v10_report.log` |
| (b) V1a | D_loss passes V1a under main, zone and alt, as D does: PASS | eligibility table, battery log |
| (c) V4, paired difference D − D_loss | period +0.026 [−0.031; 0.137]; odd/even −0.034 [−0.177; 0.015]. D_loss − D is not entirely below 0 in either split: PASS | `step5_v10_v4v5.csv` |

- V4 reliability: D_loss period 0.525 [0.388; 0.716], odd/even 0.563 [0.312; 0.782]; D period 0.551 [0.449; 0.701],
  odd/even 0.529 [0.237; 0.776] (`step5_v10_v4v5.csv`).
- V1b bias median (worst case): D 0.748, D_loss 0.617, Dpct 2.036 (battery log, eligibility table).
- V2 (ii) fails for D_loss as for D (dA upper 3.5e-7 and 3.1e-7); neither is eligible under v7.3. Ranking: P_win(D) = 1.0.
- **So (3) passes: D_loss is less risk-biased than D, and V1a and V4 hold.**

**Decision (v10.0 §3).** (1) failed in v10.1: L1 FAIL, and L2 FAIL in every slice (the destination value predicts
SkillCorner's value of the real loss state better than the loss-point value does). O6 does not adopt V_loss_point.
Adopting D_loss would need an owner decision that overrides O6. **The owner does not adopt D_loss, because L2 fails.**
D_loss stays a reported sensitivity of the loss valuation.

## v12.0 Method freeze (date: 22-10-2026)

**Owner decision, written after v9, v10.2 and v11.2 had been read.** It is a choice between scores that the frozen
rules left open, not the output of a pre-registered criterion.

### 1. The final decision score

**D with P(success) including the turn time (v9).** Column `D_ev` of `outputs/cache/step5v9_pass_outputs.parquet`
(options: `step5v9_option_outputs.parquet`), written by `scripts/step5_v9_turn.py`; called `Dturn` in the battery. It
is the v5 D with p replaced by p_turn in EV (v9.0 §2 (3)).

**Why:**
- **v9 criterion 1 PASS** (`outputs/step3v9_crit1.csv`, main): Δ log-loss −0.00081 [−0.00185; 0.00045], ΔAUC +0.00066
  [−0.00040; 0.00160], ΔECE +0.00003 [−0.00237; 0.00238]. P is not made worse on what players did.
- **v9 criterion 2:** the estimated orientation does not dominate (`outputs/step3v9_crit2.csv`): median |P_est − P_pose|
  0.0128 vs median turn effect 0.0247, difference −0.0119 [−0.0127; −0.0112]; 2 pose matches, 16 580 options.
- **Same behaviour as D in the battery** (`outputs/step5_v9_summary.log`, main world):
  - (a) paired bias D − D_turn 0.0016 [−0.080; 0.084], P = 0.53: no change in the risk bias (FAIL as a fix);
  - (b) V1a passes under main, zone and alt, as for D;
  - (c) paired V4 D_turn − D: period −0.027 [−0.079; 0.011], odd/even −0.027 [−0.116; 0.030].
- **More realistic physically:** a passer who must turn releases the ball later. For options with |θ̂| > 90° the mean
  p_turn − p is −0.033 (`outputs/step5_v9_crit4.csv`). The argmax-EV option changes in 9.1 % of passes; the within-pass
  coupling ρ(EV, p) does not move (Δρ 0.000 [−0.012; 0.008]).
- Under v9.0 §3 this is the case "(1) passes, (3) fails, (2) does not dominate": the turn is kept as a P refinement,
  not as a fix for the risk bias. The owner makes it the P of the final D.

**O5 stays as the "risk-neutral" sensitivity** (D residualised on the risk of the chosen option). It is reported next
to D, never instead of it.

### 2. Risk appetite is shown next to decision quality

The profile shows decision quality (D) and risk appetite side by side. D alone is never read as "good decision" for a
risky player: the real risk premium is undetermined (v11.2).

### 3. What stays open

- **The risk premium is undetermined.** v11.2 is NO CONCLOENT: the EPV test is unpowered, the placebo excludes 0, and
  the shots test does not decide. Whether D's preference for risk is real value or bias is not known.
- **The video review can reopen the choice.** It must separate the decision from the execution (the v7.7 caveat) and use
  new cases. Its rule must be pre-registered before it is run.
- The v9 sensitivity world (truths rebuilt with p_turn) returned exactly 0 in every statistic (`step5_v9_summary.log`,
  `step5_v9_crit3c_v4.csv`), so it is uninformative. The main world decides.

### 4. Tried and discarded (one line each)

| what | result | reference |
|---|---|---|
| v6 V_alt (shots in a window as value) | not validated (does not beat the zone baseline); D still correlates with mean xPass | v6; `outputs/step4_value.md` ALT |
| v7 O1, risk-matched reference | identical to D in the battery by construction (D − O1 = 0 [0; 0]) | v7.4, v7.5 |
| v7 O2, Pareto dominance | excluded before computation | v7.3 (`STEP5_V7_O2_STATUS`) |
| v7 O3, revealed utility | passes V2 (ii) but more risk-biased than O5 (O3 − O5 1.123 [0.607; 2.012]); D leads the ranking | v7.4, v7.5 |
| v7 O4, probabilistic regret | ≈ D because P_exec ≈ 0.99 (D − O4 0.0011 [−0.0011; 0.0036]); fails V2 (ii) | v7.4, v7.5 |
| v7 O5 as the main score | less risk-biased (D − O5 0.479 [0.120; 0.880]) but fails V2 (ii); blind review 11 / 6 votes, p = 0.166: D stays. Kept as sensitivity | v7.5, v7.7 |
| v8 perception (scanned option set) | Q1 yes on 2 pose matches, but small (\|ρ\| falls about 0.04 of 0.38) and (b) neutral; exploratory, not in the score | v8.1 |
| v9 turn time as a fix for the risk bias | paired bias 0.0016 [−0.080; 0.084]: no effect. Kept as physics (section 1) | this section; `step5_v9_summary.log` |
| v10 loss valued at the loss point (D_loss) | less risk-biased (0.127 [0.046; 0.258]) but L1 and L2 fail: not adopted | v10.1, v10.2 |
| v11 does risk pay? | NO CONCLOENT in every configuration: neither confirms nor removes the premium | v11.2 |

**FROZEN 22-10-2026.** The decision score is D with the turn-time P (v9). Any change needs a new section with a reason
from new evidence (the video review or a new pre-registered test).


## v12.1 Addendum: v9 "sens" world after the bug fix (22-10-2026)

The v9 sensitivity world (synthetic truth uses the turn-time P) was trivially 0 in the first run because Dv5 was read
from the v9 file (fixed in commit 8988695). Re-run with R = 2000 (`outputs/step5_v9_battery_sens.log`,
`outputs/step5_v9_summary.log`, `outputs/step5_v9_crit3.csv`):

- Paired V1b bias Dv5 − D(turn): median 0.064 [0.016; 0.153], P(turn bias < v5 bias) = 0.995 → criterion 3a PASS in
  the sens world. In the main world it stays 0.002 [−0.080; 0.084] (no difference).
- Reading: if turning really costs time (as the pose data say), the score without turn time carries extra risk bias,
  and the turn-time D removes part of it. This supports, and does not change, the v12.0 freeze.
- V4 paired (3c) is the same in both worlds (real-data test): −0.027 [−0.079; 0.011] (period).
