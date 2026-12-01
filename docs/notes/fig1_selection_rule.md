# FIGURE_1 case selection: rule change (22-10-2026)

Written before any case was ranked under the new rule. Code: `pipeline/readme_figures.py --stage select`.
Constants: `README_FIG1_*` in `src/analytics_cup/params.py`. Display only; no result depends on it.

**Previous rule (v1).** Among eligible passes, draw one uniformly at random (`README_FIG1_SEED` = 20261022).
It gave 1899585 / 8_513, a near tie (best EV 0.0330 vs 0.0324) that shows the effect of turn time poorly.
The draw is still computed and kept as the `superseded_random_draw` row of `outputs/figures/fig1_case_selection.csv`.

**Reason for the change.** Explainability: the figure must show a pass where turn time clearly changes the decision.

**New rule (v2).**
- Universe and eligibility as in v1: finite `D_ev`; best option by EV with turn time (`p_turn`) differs from the
  best option by the same EV formula with P without turn time (`p_step3_v5`); passer orientation (`face_n`) available.
- Excluded: passes with a known ball-track fault, PLYU (2006363, 8_224) and 4UJ4 (1959846, 8_38), see
  `outputs/step5_gate.md` v7.7 §3. There is no per-pass fault indicator in the cache, so other faulty passes are not
  filtered; the GIF review of the candidates covers them.
- Metric (turn-time regret): `EV_turn(best_turn) - EV_turn(best_noturn)`, both under the headline EV (P with turn
  time). It is the value lost by following the option that would be best if turn time were ignored. It is >= 0 and 0
  at a tie, so near ties rank last. The alternative "drop of the old best's own EV" was rejected because it can be
  large while the new best is still almost tied.
- Ties: larger P drop of `best_noturn` (`p_step3_v5 - p_turn`), then `(match_id, event_id)` ascending.
- The top 5 are rendered to `outputs/figures/fig1_candidates/` (GIF + PNG). FIGURE_1 uses rank 1 unless the owner
  picks another after viewing the GIFs.

# Rule v3 (28-11-2026): frozen case, checked against the run-to-run noise

**Reason.** Rank 1 of rule v2 changed between runs: 1899585 / 8_414 in v1.0 (regret 0.0235, rank 2 at 0.0218) and
1996435 / 8_445 in the 11-19 run (0.0220, rank 2 = 8_414 at 0.0210). The two regrets swap inside the noise that a code
or refit change puts on every pass, so argmax picks one of them by chance.

**Noise.** Over the 1 684 passes with a regret > 0 in the v1.0 run or the 11-19 run (each run with its own bests,
regret 0 where they coincide), the change d of the regret between the runs has an SD that grows with the mean regret
m: SD(d) = `README_FIG1_NOISE_SCALE` * m ^ `README_FIG1_NOISE_POWER` (0.00876 * m ^ 0.367; power = OLS slope of
log|d| on log m, scale = root mean square of d / m ^ power, so the heavy tails count; 6.2 % of the standardised
changes fall beyond ±1.96). Restricting to the 1 135 pairs with the same two bests in both runs drops the passes that
moved most and gives a smaller SD at the top (0.0147 * m ^ 0.540: 0.0019 vs 0.0022 at m = 0.022), so the
all-pass fit is used. Code: `tools/fig1_regret_noise.py --ref <v1.0 outputs> --new <run>` (prints both fits).

**Rule.** FIGURE_1 = `README_FIG1_CASE` (1899585 / 8_414, the v1.0 rank 1 that the README caption and the video
describe) unless
- it is no longer eligible (best option changes with turn time, orientation available, not a known fault), or
- rank 1's regret exceeds it beyond the noise: one run's deviation has SD SD(d) / sqrt(2), the two passes are taken
  as independent, so the gap has SD sqrt(SD(m_1)^2 + SD(m_case)^2) / sqrt(2), and the frozen case is dropped when
  gap / SD > z = 1.645 (one-sided, `STEP5_CI_LEVEL`; H0: rank 1 is not better than the frozen case).

Otherwise FIGURE_1 = rank 1 of rule v2 and `select` prints a warning: the caption and the narration must be re-read.
The decision and its numbers are written to `outputs/figures/fig1_case_choice.csv` (`selected_by`, `frozen_rank`,
`gap_to_top`, `gap_sd`, `gap_z`, `frozen_check`); `fig1_case_selection.csv` keeps its v2 content and format. On the
11-19 run: gap 0.0010 = 0.49 SD, frozen case kept; rank 3 is 0.0062 below rank 1 (3.0 SD), so only ranks 1 and 2
are inside the noise.

**Re-freeze (29-11-2026).** The clean run at de59959 made 1899585 / 8_414 ineligible (its best option no longer
changes with turn time), so the rule fell back to rank 1 and `README_FIG1_CASE` became 1899585 / 8_106.

# Display rule v4 (30-11-2026): the coach output on the same case

Written before the new figure was rendered. No new selection: the case stays `README_FIG1_CASE` = 1899585 / 8_106
and rule v3 still checks it. Only what the figure shows changes. Reason: the figure should show what a coach gets
(the best pass under a priority and what it costs), not the turn-time effect, which becomes one annotation.

Disclosure: while checking the case, the four best options below were looked up with the API before this rule was
written. In this pass they are all #22 with EV cost 0. The rule fixes what is shown, not which case, and that
agreement is shown as it is.

**Shown.**
- Pitch at the decision frame, every option of the option set as an arrow coloured by EV (headline EV, P with turn
  time), labelled with shirt number, P(success) with turn time and EV.
- Marks: ◆ chosen pass; ★ best by EV; the best option under each of three priority presets of the public API
  (`evaluate_pass(..., priorities=<name>)`):
  - `typical`: the learned pooled weights (`outputs/typical_priorities.csv`);
  - `progress`: typical + 1 SD of weight on progression;
  - `free_receiver`: typical − 1 SD of extra weight on receiver pressure.

  The last two are the main coach scenarios of the blind analyst review (its gate, Amendments 2 and 3), declared as
  `API_DERIVED_PRESETS` in `params.py` ([REGLA] offsets on the learned typical weights; the 0.5 / 2.0 sensitivity
  offsets of that review are not shown).
- A table under the pitch, one row each for best by EV, typical, progress, free receiver, chosen, and the best option
  if turn time were ignored: shirt number, P (turn time), EV, and EV cost = EV of the best by EV minus EV of that row
  (the API's `ev_cost` for the three presets).
- One line under the table: the best without turn time and how its P and EV change with turn time.
- Caption: at most 30 words, with the numbers of the table.

# Rule v5 (30-11-2026): the pass where a coach priority changes the best option most

Written before any pass was ranked under it. Code: `pipeline/readme_figures.py --stage select`.

**Why the rule changed.** Under rule v4 the frozen case 1899585 / 8_106 (picked on 29-11 for its turn-time regret)
shows no priority change: the best by EV and the best under typical, progress and free receiver are all #22, EV cost
0. A figure meant to show what a coach gets from priorities cannot show that on a pass where priorities change
nothing. The owner chose (30-11) to select the case by the coach output instead. The turn-time case is not used any
more; this is a new selection, made because the earlier case failed to show the point, and it is stated as such.

**Rule.**
- Universe: every pass with finite `D_ev` (as before).
- Eligible:
  - passer orientation available (finite `face_n`, as before);
  - not a ball-track fault: not flagged by the main rule of `pipeline/step5_ball_fault.py`
    (`step5_ball_fault_passes.csv`, `flag main`) and not in `README_FIG1_EXCLUDE`;
  - at least one preset of `README_FIG1_PRESETS` (typical, progress, free_receiver; public API priorities) has a
    best option different from the best by EV;
  - the passer, the chosen receiver, the best-by-EV receiver and the receiver of every preset best that differs from
    it are detected (not extrapolated) at the decision frame.
- Metric: the largest `ev_cost` (EV of the best by EV minus EV of the preset's best) among the presets whose best
  differs from the best by EV.
- Ties: more presets that change the best option first, then `(match_id, event_id)` ascending.
- FIGURE_1 = rank 1. There is no frozen case, so the run-to-run noise guard of rule v3 (calibrated on the turn-time
  regret, another metric) does not apply. `README_FIG1_CASE` records the case the caption and the video describe
  (rank 1 on the final run); `select` warns when rank 1 differs from it, so the caption is re-read.
- Display as rule v4 (every option with P and EV, ★ best by EV, the preset bests and their EV cost, ◆ chosen); the
  turn-time line is shown only when turn time changes the best option of that pass.

**Result (written after the ranking, final run `tpydm_run_final2`).** 11 977 oriented, non-fault passes have at least
one preset that changes the best option; in rank order the first passes the detection check: 1996435 / 8_337 (Sydney
FC v Adelaide United, minute 24). Best by EV #6 (EV 0.107), also under typical and progress; free_receiver picks #20,
the chosen pass (EV 0.038), EV cost 0.069. Turn time does not change its best option. Recorded as
`README_FIG1_CASE`.

# Rule v6 (01-12-2026): normal-player presets, the model's known weak zone excluded

Written before any pass was ranked under it and before the cut points below were computed. Code:
`pipeline/readme_figures.py --stage select`; cut points: `tools/fig1_weak_zone.py`.

**Why the rule changed.**
1. The presets changed meaning (01-12, owner's decision). `typical` is now the pass a normal passer would most likely
   make: the option with the highest typical-player choice probability π′ (the `pi` column that D uses). The coach
   presets are that normal passer with extra weight on one dimension: utility = log π′ + w_d · z_d, z_d = dim_d / s_d
   (s_d = pooled within-set SD, as before), `progress` w = +1 on progression, `free_receiver` w = −1 on receiver
   pressure (the declared offsets of rule v5, now added to log π′ instead of the pooled weights). Rule v5's ranking is
   re-run on these presets.
2. The 01-12 P checks (`football/model_checks_2026-12-01/RESULTS.md`, outside the repo) found that where our P runs
   furthest above SkillCorner's xPass, real completion lies between the two (top ventile of Δ = ours − xPass: observed
   0.68, ours 0.81, xPass 0.55, n = 737), and that those passes are shorter than average, to pressed receivers, and
   more often lofted. Rule v5's case 1996435 / 8_337 had its best option in that region (#6: P 0.74, xPass 0.46). A
   figure that explains the method should not rest on an option where P is known to run high.

**Weak zone (defined on options, without xPass).** An option is in the zone when its pass length L (reception point
minus ball at the decision frame, `hypot(dest_x - ball_x, dest_y - ball_y)` of the API table) is at most L* and its
nearest-defender distance at reception R (`def_dist_at_reception_cv`, the distance receiver pressure is built on) is at
most R*. Lofted is not used: it is observed only after the kick, so it does not exist for an option.

**Cut points (declared rule, computed once).** Reference: the real passes with xPass of
`football/model_checks_2026-12-01/results/analysis_table.parquet` (n = 14 730); weak passes: its top ventile of
Δ = `pcal_main` − `xpass` (Δ at or above its 95th percentile, ventile 20 of `c_amend_delta_ventiles.csv`). L and R
are taken for the chosen option of each pass from the run's caches (L from `step4_hyp3_options`, R = `nn_def_d` of
`step5_pi_ctx`, as the API). For each of L and R the cut is the one-sided Kolmogorov–Smirnov point
X* = argmax_x [F_weak(x) − F_all(x)] (empirical CDFs; ties: the smallest x): the value below which the weak passes are
most over-represented against all passes. No quantile level is chosen by hand. If F_weak − F_all is never positive for
a variable, that variable does not bound the zone. Written as `README_FIG1_WEAK_LENGTH_M` and
`README_FIG1_WEAK_DEF_DIST_M` [REGLA] in `params.py`.

**Check (reported, not used to choose).** Among all 15 572 real passes, those whose chosen option lies in the zone:
observed completion against our mean P, with a match-bootstrap 95 % interval of observed − ours (STEP5_BOOT_B,
STEP5_SEED). If ours is too high there the interval lies below 0; if it contains 0, that is reported and the exclusion
stays as a precaution (the zone then marks only where ours and xPass disagree).

**Rule.**
- Universe, eligibility, metric, ties and detection check as rule v5, with the presets of point 1.
- Added before ranking: a pass is excluded when its best option by EV, or the best option of any preset of
  `README_FIG1_PRESETS`, lies in the weak zone.
- FIGURE_1 = rank 1 (superseded by the amendment below: chosen by hand among the top 5). `README_FIG1_CASE` is
  updated to it after the ranking; the caption, the video and the README are re-read for it.
- Display as rule v5; the `typical` row is labelled as the normal passer's most likely pass.

**Cut points (computed after the text above, `tools/fig1_weak_zone.py`).** Weak passes: Δ ≥ 0.1637, n = 737
(observed 0.677, ours 0.807, xPass 0.547). They are shorter (median length 10.4 m vs 14.3 m), to more pressed
receivers (median nearest defender 4.3 m vs 6.9 m) and more often lofted (47 % vs 21 %), as stated in point 2.
L* = 12.14 m (KS gap 0.219), R* = 7.35 m (gap 0.303); the zone holds 55 % of the weak passes and 29 % of all
reference passes. Check: on all 15 572 real passes with the chosen option in the zone (n = 4 558), observed 0.835,
ours 0.839, observed − ours −0.004 [−0.016; +0.006]. The interval contains 0: the zone alone is not where our P runs
high on average, only where ours and xPass disagree most; as declared, the exclusion stays as a precaution.

**Result (written after the ranking, final run `tpydm_run_final2`).** The weak zone removed 6 535 of the passes rule
v5 would rank; 7 710 remained. The top 5 that pass the detection check (8 checked) are in
`outputs/figures/fig1_case_selection.csv` of the preview run. Rank 1: 2006363 / 8_574 (Melbourne Victory v Central
Coast Mariners, minute 50, D. Arzani #7). He played the best pass by EV, #27 (P 0.75, EV 0.125; it failed); the
normal passer, and both coach presets, would have played #22 (π′ 0.97, P 0.97, EV 0.028), EV cost 0.097. #27's
reception point is 12.33 m from the ball with the nearest defender at 3.2 m: 0.19 m outside the length cut, so the
declared rule keeps it although it sits at the zone's edge.

**Amendment (01-12-2026, owner's decision, after the ranking).** FIGURE_1 and the video case are no longer rank 1.
The evidence of the README is the aggregate results, not one pass, so the case is an illustrative example chosen by
the authors by hand among the top 5 of rule v6, and the caption says so ("illustrative example chosen by the
authors"). Rule v6 stays as the filter that makes the candidates (the weak-zone exclusion included). The top 5 were
rendered as coach-view clips for that choice; `README_FIG1_CASE` is updated once the authors pick one.

**Note (01-12-2026, later).** A pre-registered follow-up showed the "weak zone" is a selection effect of conditioning
on the disagreement with xPass (the mirror tail, where P is below xPass, misses by the same amount the other way), and
P is calibrated inside the zone (`outputs/xpass_check_summary.csv`). The exclusion is kept only as a harmless filter
of the candidate list; it is not a known defect of P.

**Definitions changed (01-12-2026, owner's decision, after the ranking).** The normal player and the coach's idea are
now separate: `typical` (shown as "normal player") is argmax π′ as before; the coach presets maximise their own
objective in expectation over the options whose EV is at least the normal player's (`API_COACH_PRESETS`,
`API_COACH_OBJECTIVES`, `API_COACH_FEASIBLE`): `progress` = argmax P × progression, `free_receiver` = argmax
P × space at reception. Two versions the same day were dropped after rendering the candidates: z(EV) + z(d) (EV
decided: the coach's best was the best by EV in ranks 1 to 4) and the objectives without the EV guard
(`free_receiver` picked the goalkeeper in all 5). Rule v6 was not re-run: the same 5 candidates were re-rendered
(private `football/video_case_2026-12-01/candidates_v9/`). `progress` picks the best by EV in all 5 (8.9 to 14.9 m
gained); `free_receiver` picks a teammate with 10 to 15 m of space at EV cost 0.06 to 0.10 in ranks 1 to 4 (twice
the normal player's own option), and in rank 5 the goalkeeper, because there the normal player's option is the
goalkeeper (the lowest EV of the set, so every option is feasible). The README case 1996435 / 8_337: the normal
player's option is the best by EV, so it is the only feasible one and every preset picks #6;
`outputs/figures/fig1_case.png` was re-rendered with the new labels.

# The authors' choice (01-12-2026): an illustrative example, picked by hand

Written after the ranking and after viewing the candidates. **The case is not the output of a rule.** Rule v6 (with
the weak-zone exclusion) only filtered the candidates; the authors watched the coach-view clips of its top 5
(private `football/video_case_2026-12-01/candidates_v9/`) and chose rank 4 by hand: 2013725 / 8_380 (Western United
v Sydney FC, minute 38, B. Garuccio). The README's evidence is the aggregate results; this pass only illustrates
them, and the caption says so ("illustrative, chosen by the authors"). Rank 1 (2006363 / 8_574) and rule v5's
1996435 / 8_337 are no longer shown.

Bests under the final definitions (`evaluate_pass` on `tpydm_run_final2`): best by EV #19 (P 0.84, EV 0.100), also
the coach's `progress`; normal player #77 (EV 0.023, EV cost 0.077); coach `free_receiver` #32, the pass he made (P
0.99, EV 0.037, EV cost 0.063). Turn time does not change the best option.

`README_FIG1_CASE` = (2013725, "8_380"); `select` writes it to `fig1_case_choice.csv` with `selected_by` =
`README_FIG1_CASE_LABEL` when it is among the candidates (rank 1 with a warning otherwise, e.g. on `run_all.py
--fast`), and `fig1` adds the label to the figure title. Re-running `select` with the final coach presets
(`API_COACH_PRESETS`) gave the same top 5 in the same order (7 932 ranked passes after the weak zone removed 5 599;
6 checked for detection), so the pick is still rank 4.
