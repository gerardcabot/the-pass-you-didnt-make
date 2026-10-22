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
