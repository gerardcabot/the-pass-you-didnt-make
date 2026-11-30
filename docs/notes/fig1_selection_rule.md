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
