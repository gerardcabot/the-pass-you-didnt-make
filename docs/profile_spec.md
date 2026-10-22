# Player profile specification (draft, 22-10-2026)

Product: one profile per passer (table + figure). Code: `pipeline/build_profiles.py`. Example output (D v5, 3 players):
`outputs/profiles_example/`. Final run 22-10-2026: `outputs/profiles/profiles_Dturn.csv` + `outputs/profiles/figures/` (100 passers).

## 1. Principles

- **No bare rankings.** Every value is shown as point estimate + interval, and every rank as a percentile-rank
  interval among eligible players. A sorted list without intervals is never published.
- **One uncertainty engine.** A single match bootstrap (resample the 20 matches with replacement) gives, from the
  same resamples, each player's mean CI and his percentile-rank CI. B = `STEP5_BOOT_B` (1000), level =
  `STEP5_CI_LEVEL` (0.95), seed = `STEP5_V7_SEED`. Matches are the unit because passes within a match are dependent.
- **Population reliability next to each component.** Split-half (period 1 vs 2) Spearman–Brown reliability from the
  v5/v7 gate, read from `outputs/step5_v5_reliability.csv`; a component whose reliability CI fails the gate is drawn
  in grey and not ranked.
- **Risk appetite is shown beside decision quality, never folded into it** (v7.4 owner decision b).

## 2. Eligibility (minimum passes)

| constant | value | source |
|---|---|---|
| n_min passes per half | 21 | `STEP5_LEARNED_NMIN_passer_period_q0.5` in `outputs/step5_constants.csv` (LEARNED: quantile `STEP5_V7_NMIN_Q_MAIN` = 0.5 of per-player min(half count), 211 players in both halves). Same set as the v7 battery: 111 passers |
| sensitivity | 11 (q 0.25) / 39 (q 0.75) | `STEP5_NMIN_QS` |
| min matches per player | 2 | `STEP5_PROFILE_MIN_MATCHES` (LEARNED): smallest m with simulated CI coverage >= `STEP5_PROFILE_MIN_COVERAGE` (REGLA 0.90; sens 0.85 / 0.925 give the same m). t_cluster coverage 0.950-0.960 for m = 2..7 (`outputs/profile_ci_coverage_sim.csv`). m = 1 has no CI: 11 passers drop, 100 profiled |
| CI form for player means | t_cluster | `STEP5_PROFILE_CI_FORM` (LEARNED by `pipeline/profile_inputs_v9.py --stage sim`): CR1 ratio SE over match clusters, t_{m-1}. Match-bootstrap percentile covers 0.50 (m=2) to 0.86 (m=7), BCa similar; percentile kept as sensitivity (`profiles_Dturn_percentile.csv`). Rank interval: `STEP5_PROFILE_RANK_FORM` (REGLA) |

## 3. Components

| # | component | per-player quantity | interval | status / caveat |
|---|---|---|---|---|
| 1 | **Decision quality** | mean of `Dturn` (D with the turn-time P, v9; owner decision 22-10-2026) | t_cluster + rank interval | population reliability 0.52 [0.40; 0.68] (v9 battery, period). Sensitivity: `O5turn` (O5 recomputed on the v9 world, spline df 3 learned), shown, not ranked |
| 2 | **Risk taken / appetite** | risk taken = E_pi[logit P] - logit P_chosen (v9 P; positive = riskier), with t_cluster CI; plus O3 b2 (std) and lambda (v5 P) | t_cluster; O3 +- z se | `outputs/step5_v74_o3_appetite.csv`; Spearman(risk taken, O3 excess_risk_raw) = -0.99 (opposite sign convention) |
| 3 | **Off-ball support** | share of his option rows with `good2_ev_q0.1` = 1 (support v2, v9 option file), off-ball unit, n_min 256 per half | t_cluster | V4 period point 0.711 on v9 options (v5 G2: 0.71 [0.62; 0.82]; odd/even fails). 84 of the 100 profiled passers qualify |
| 4 | **Execution** | mean of `exec_ev` (real − EV of chosen) | match bootstrap | **No per-player signal** (v5 G2 execution FAIL). Drawn in grey with the flag; never ranked or interpreted |
| 5 | **Perception** | share of passes where the best option was in the ±`STEP5_V8_FOV_DEG` (60°) view within `STEP5_V8_SCAN_T_S`; D restricted to scanned options | passer cluster bootstrap | Only the 2 pose matches (1925299, 1996435), exploratory (v8.1). The v7 player set keeps 5 passers there; q0.25 keeps 22. `{{PERCEPTION_PLAYER_CSV}}` via `--perception-csv` |

## 4. Figure (one per player)

Forest strip, one row per component: the player's dot and CI bar over the grey cloud of all eligible players' point
estimates, dotted line at the population median, and a one-line note (percentile rank with its interval, population
reliability, caveat). Pending components print "not available / pending". No radar: radars imply a common scale and
hide intervals.

## 5. Table (`profiles_<score_col>.csv`)

`passer_id, short_name, team_id, role, n_passes, n_matches, n_min, dec_mean, dec_ci_lo, dec_ci_hi, dec_pct_rank,
dec_rank_lo, dec_rank_hi, exe_* (same), app_mean, app_ci_lo, app_ci_hi, app_lambda, app_excess_risk_raw,
o3_quality_centred, [sup_*], [per_*], score_reliability_pop, execution_flag`.

## 6. Open items

- `{{DECISION_SCORE}}`: D or O5 (v11.1 + owner). Re-run with `--score-col <col> --score-label <label>`; the O5
  per-pass column must be cached first (battery `build()`, `step5_v7_options.py`).
- Team profiles (step 8): same engine grouped by `team_id`.
- Which 2 players go into the README figure: chosen by a rule fixed before looking (e.g. the two most-passing players
  of different teams), not by how interesting their numbers are.
