# API Mode 2: evaluate a possession of a new match

Design note, written before the code (30-11-2026). Mode 1 (`analytics_cup.evaluate`) reads the cache of a full chain
run and only knows the 15 572 passes of the 20 matches. Mode 2 evaluates the passes of a match that is not in the run
(same SkillCorner open-data format: `<id>_match.json`, `<id>_tracking_extrapolated.jsonl`, `<id>_dynamic_events.csv`)
with the models the chain already fitted, without re-running the chain.

## 1. What a pass needs, and which model gives it

The headline table needs, per option j of a pass: P_j (C7 with turn time), f_j (execution probability), V_success,
V_loss, V_not_executed, pi_j (typical-player choice). Then EV_j = f (P V_s + (1 - P) V_l) + (1 - f) V_ne and
D = EV_chosen - sum_{j in M} pi_j EV_j (`step5_gate.stage_v2build`; M = non-offside options plus the chosen one).
The support verdict (`no_good_option`) and viability use out-of-fold quantile regressions over every pass of the run;
Mode 2 does not report them (section 6).

| Quantity | Fitted artefact (run) | How the run uses it for match m | Persisted today |
|---|---|---|---|
| C7 physics, inner layer, Platt | `step3v8_v7slim.pkl` records `("C","cv5",k)` and `("C","full","all")` | OOF (fold of m) for P; the full record for the C7 destination of step 4 | yes |
| turn-time refit of the inner layer + Platt | `step3v9_state{k}.json` (`theta["main"]`, `platt["main"]`) | OOF | yes |
| turn-delay model T(a) | `step3v9_tmodel.pkl` (`final`) | one model (pose matches) | yes |
| passer orientation | `orient_model.pkl`, `orient_spread.pkl` | one model | yes |
| step-3 run-level context | `ctx["ballp"]`, `ctx["play"]`, `ctx["z_play"]`, `ctx["scal"]` (`step3v6_diag.setup_all`) | recomputed from all matches at every setup | **no** |
| motion models | `step4_motion_model_f{k}.pkl` | OOF | yes |
| V2 (loss / feasibility values), V3 (success values) | `step4_models3.pkl`, `step4_models_v3.pkl` (per fold) | OOF | yes |
| loss-location constants | `step4_v3_feas.json` | one value | yes |
| f (v5): M1 / M2 / M3 per fold + standardisation | fitted in `step5_feasibility.main_v5` | OOF, model chosen at run time | **no** (only CSV) |
| p_ge recalibration (double-counting rule) | `main_v5` | per fold, only if the rule fires | **no** |
| block D (pi) per fold + `avail_scaling` | `step5_gate.pi_ctx_oof` | OOF | **no** |
| pi' spline (`CtxFit`) per fold | `step5_gate.fit_pi_ctx` | OOF | **no** |
| run-level learned files | `step3v2_folds.csv`, `step3v7_kappa.csv`, `step3v5_unhardcode_{incoming,sigv}.csv`, `step1c_causal_velocity_selection.csv`, `step3v5_contact_tol_noise.csv`, `step1c_speed_quantiles.csv`, `step3v7_contest.npz` (`cut`) | read from file by the per-match feature code | yes (as run files) |

## 2. Combining fold models for a new match

Every cross-fitted component has K fold models, each fitted without one fold. A new match is in no training fold, so
all K models are legitimate out-of-sample predictors. The rule, declared now: **for each fold k, compute the complete
option table with the fold-k models only (P_k, f_k, V_k, pi_k, then EV_k and D_k, exactly the computation the run does
for a match of fold k); report the mean over k of every column (P, f, V, pi, EV, D) and the SD over k of EV and D.**
Averaging out-of-fold predictors is the standard way to predict a new unit from a cross-fitted model (bagging over the
K training sets; e.g. Chernozhukov et al. 2018, sec. 3, use the K fits the same way). Averaging at the level of the
final columns keeps each fold's EV and D internally consistent; the identity EV = f(...) holds per fold, not exactly on
the averaged columns (the gap is reported). Components the run fits once on all matches (C7 destination, orientation,
T(a), loss-location constants) use that single model, as the run does for its own matches.

## 3. What the chain must save: the model bundle

1. Three stages save what they fit and drop today (declared outputs in `run_all.py`, numbers unchanged):
   - `step5_gate.py --stage pictx` -> `cache/step5_pi_ctx_models.pkl`: per fold the block-D beta and the `CtxFit`,
     plus the run's `avail_scaling` (knots, scalings) and the spline knot quantiles.
   - `step5_feasibility.py --stage v5` -> `cache/step5v5_feas_models.pkl`: per fold `mu`, `sd`, `sdE`, `th1`, `th2`,
     `th3`, the chosen model, whether the double-counting rule fired and, if so, the per-fold p_ge coefficients.
2. A new final stage `bundle` (`pipeline/model_bundle.py`) writes `cache/model_bundle/`:
   - copies of every persisted artefact of the table above (fold models, single models, run-level files);
   - `step3_ctx.pkl`: the frozen step-3 run-level context (`ballp`, `play`, `z_play`, `scal`) taken from
     `setup_all()` of the run;
   - `manifest.json`: folds, K, match ids of the run, settings (`SELECTION_RULE`, `PI_CTX`, `V4_BALL_AFTER_T`,
     `AC_FAST`), code state, SHA-256 of every file.
   The bundle is self-contained: Mode 2 reads nothing else of the run's cache.

## 4. Building the inputs of one new match (no reimplementation)

Mode 2 runs the chain's own per-match feature code on a scratch run folder, the way `run_all.py --fast` points
`OPENDATA_DIR` / `OUTPUT_DIR` at a subset: a scratch `OPENDATA_DIR` with a `matches.json` holding only the new match
(match folder linked), a scratch `OUTPUT_DIR` pre-seeded with the bundle's run-level files, then the per-match commands
in chain order. From the feature-stage map (classification A = per match, B = learned from all matches):

| Command | Class | Mode 2 |
|---|---|---|
| `lib/step1_decision_dataset.py`, `step2_option_set.py --frame event/contact`, `step3v4 --stage next` | A | run |
| `step1c_decision_dataset.py` | A + B | run with the pre-seeded causal-velocity selection and contact-noise files; restore the run's `step1c_speed_quantiles.csv` after it |
| `step1c_contact_tol.py`, `step3v2 --folds-only`, `step3v5_unhardcode`, `step3v7_contest kappa` | B | not run: their files come from the bundle |
| `step3v5 --stage avail` | features A, block-D fit C | features only (`avail_features`), no fit |
| `step3v6 --stage features`, `step3v7 --stage features` | A, but `setup` re-learns ball physics / play tables / scalings inline | run with the frozen `step3_ctx.pkl` injected (needs one injection point in `step3v6_diag.setup_all` / `step3v4.setup4`) |
| C7 predictions (`full_pred_c` for destinations, `step3v9_turn.opt_predict` for P) | predict | bundle records |
| `orient_apply` (prediction part), `step3v9_turn.nodes_for` | predict | bundle models; nodes drawn with `STEP3_V9_SEED` |
| step 4 states (`move_players`, `features3`, `loss_feats`, `build_states`) | predict | bundle motion and value models |
| f, pi, EV, D | predict | bundle (section 3) |

## 5. Validation and adoption rule (declared before any result)

Held-out check. A match m of the run, in fold k, plays the new match: Mode 2 is run on it **with the fold-k models
only** (these never saw m; the full-data single models are used as the run used them). Its P, EV and D must reproduce
the run's out-of-fold P (`step3v9_option_p.p_turn`), EV (`step5v9_option_outputs.EV_ev`) and D
(`step5v9_pass_outputs.D_ev`) for m.

Noise reference, no fixed cutoff. For each quantity q the reference is the paired difference between two runs of the
same chain on the same match: |q_run B - q_run A| per option (P, EV) or pass (D). In fast mode the two runs are the
fast run that wrote the bundle and an independent fast run of numerically identical code (`run_all.py --fast` in a
second empty folder); in the full chain, two full runs (the user's next full run and the 11-19 run, `outputs/cache`).
Because the delay nodes are Monte Carlo draws whose stream depends on the order of all options of the run, Mode 2 on
one match draws different nodes; the reference therefore also includes the seed noise of P: P recomputed for m with the
nodes re-drawn under a different seed (same models), and EV, D propagated. The reference distribution of each q is
the union of the two sources.

Adoption: Mode 2 is adopted for q if both q95(|Delta_mode2|) <= q95(|Delta_ref|) and max |Delta_mode2| <=
max |Delta_ref| over the options / passes of m, for every q in {P, EV, D}. If the reference is identically zero (a
bit-for-bit reproducible chain), the rule requires Mode 2 to be bit-for-bit as well, except for the component that is
Monte Carlo by construction (the nodes), whose reference is the seed noise. A failure is reported per component (P,
f, V, pi) so the diverging piece is identified; nothing is tuned to pass.

**Amendment (30-11-2026, before the full-chain check).** The rule above is superseded. It compared one Mode 2 draw of
the delay nodes with reference draws of the same Monte Carlo: Mode 2's draw is exchangeable with them, so the q95 test
fails about half of the time and the max test about a quarter of the time by chance alone (the fast check failed 3 of
6 quantity tests while the builder reproduced every component exactly with the run's nodes). The draws are now seeded
per option (`params.STEP3_V9_SEED`: entropy [seed, match_id, crc32(event_id), player_id]), so an option gets the same
nodes alone, in its match, in a full run and in Mode 2. New rule: a held-out match built from raw with its own fold's
models must reproduce the run's out-of-fold P, EV and D exactly, max |Delta| <= `params.API_MODE2_EXACT_ATOL` = 1e-12
(a float64 round-off bound, not a statistical tolerance), for every q in {P, EV, D}; the per-component table locates
any divergence. The seed noise is still printed as a diagnostic (`old_rule_pass` keeps the superseded verdict).

Diagnostics, not part of the gate: the fold spread of EV and D for the new match (SD over the K fold models), and the
difference between the fold-k prediction and the K-fold average on m (the effect of the combination rule).

## 6. Out of scope of Mode 2

- `no_good_option`, viability and `ev_cost` presets that need the run's pooled scales use the run's references:
  `typical` priorities and dimension SDs are read from the bundle run's `typical_priorities.json`; the support verdict
  is NaN (its out-of-fold quantile regressions are refitted per run and are not part of the bundle).
- Perception columns need the pose files of the new match; NaN otherwise.
- A match whose events miss the columns the per-match code reads fails in that code, with its message.
- Mode 2 needs a source checkout (the per-match code lives in `pipeline/`), not the installed package alone.

## 7. Status (30-11-2026)

Implemented (branch `feature/api-new-matches`):
- Section 3 in full: `pictx` and `v5` save their fold models (`step5_pi_ctx_models.pkl`, `step5v5_feas_models.pkl`,
  numbers unchanged; the OOF prediction now goes through `step5_gate.pi_predict` / `step5_feasibility.feas_index`,
  the functions Mode 2 calls); stage `bundle` (`pipeline/model_bundle.py`) writes the bundle and its manifest.
  Finding: `step3v9_tmodel.pkl` pickles `__main__.TModel`; `Bundle.pickle` resolves it (`API_BUNDLE_MAIN_MODULES`).
- `analytics_cup.newmatch`: bundle reader with SHA-256 check, fold rule, `predict_f`, `predict_pi`, `fold_table`
  (EV / pi / D as `stage_v2build`, same reductions), `combine_folds`, `evaluate_components`.
- `tools/mode2_holdout.py`: the section 5 check. P is recomputed with the bundle's C7 record, turn-time theta /
  Platt and frozen step-3 context through `step3v9_turn.opt_predict`; f, pi, V_success and V_not_executed from the
  bundle; V_loss is read from the run.

Held-out result, fast mode (two `run_all.py --fast` runs of this code; the matches alone in their fold, 1996435 in
fold 1 and 1925299 in fold 2): Mode 2 equals the run bit for bit for P, EV and D (|Delta| = 0 on 8470 / 8910 options
and 847 / 891 passes). The run-to-run reference is 0 as well (two fast runs, and a fast run of commit e2deb75 in
another worktree, are identical on these matches); the seed noise of the delay nodes (3 seeds, fast mode's 64 draws)
has q95 / max 0.012 / 0.09-0.10 for P, 0.0004 / 0.007 for EV, 0.0002 / 0.004 for D. Adopted for P, EV and D under the
declared rule. What this does not test: the inputs are the run's cached inputs of the match, so the builder of section
4 is not covered, and V_loss is not recomputed.

### Raw-match builder (section 4) and full-path held-out check (30-11-2026)

Implemented:
- `analytics_cup.newmatch.build_components(match_dir, bundle, workdir)`: scratch run folder (`scratch_run`: opendata
  with only the match, outputs pre-seeded with the bundle's `run/` files, AC_FAST as the run), the per-match commands
  `params.API_NEWMATCH_COMMANDS` (step 1, step 1c with the run's default contact rule, step 2 event / contact, step 3 v4
  next possession; `step1c_speed_quantiles.csv` restored after step 1c), then `pipeline/newmatch_inputs.py`, which
  writes one component table per fold. `evaluate_new_match(match_dir, bundle, workdir=None, priorities="ev")` returns
  the Mode 1 columns (`analytics_cup.evaluate.BASE_COLUMNS`, dimensions, priorities) plus `ev_fold_sd`,
  `d_pass_fold_sd`, `n_folds`; `evaluate_possession` is unchanged.
- Hooks in the chain, numbers unchanged (a fast run of this code, `outputs/fast`, is identical to `outputs/fast_run1`
  on step1c, step2c options, step3v7 option P, step3v9 option P, step 4 hyp3 / v3 values, step5v9 option / pass /
  value files, the pi' file and the orientation file):
  `step3v2.FROZEN` (when set, `ball_physics` returns the run's ball physics and labels trajectories with the run's cut,
  now stored in `step3_ctx.pkl` under `params.API_BUNDLE_CUT_KEY`; `step3v4.setup4` takes the run's playability tables
  and scalers and skips the destination-noise fit); feature parts split from mixed stages: `step3v4.avail_features`,
  `step3v4.predict_cal` (also used by `fit_job4` and `step3v7.full_pred_c`, which accepts the bundle's slim record
  without a second-ball model), `step3v7.write_c7_outputs(..., hgb_benchmark=False)`, `orient_apply.predict_passers` /
  `add_spread`, `step4_value.v3_state_inputs` / `v3_succ_states` / `v3_feas_states`, `step5_feasibility.geometry`.
  `step4_value.stage_hypo3` runs as is, with the scratch folds file putting the match in the fold being predicted.
  Not run: the step-3 v7 contest features and kappa (used only by the C7 fit), `step3v4 avail`'s block-D fit.
- Finding, fixed: step 1 / step 1c stored `passer_x` / `passer_y` as float32 in a match where every pass has its passer
  on the pitch and as float64 once any concatenated match has a pass without (missing values upcast the column), so
  step 2's `dist` / `angle` were float32 in a one-match folder and float64 in the run (|delta| up to 5e-6 m, then 1e-7
  in P and pi). Both now store float64 (the run's dtype; a step 1 / 1c rerun on the fast matches gives files identical
  to the run's, dtypes included). Remaining known difference, not read by any Mode 2 quantity: step 2's SkillCorner
  passing-option link (`sc_po_event_id` and flags, 22 of 8470 options of 1996435) keeps the first of tied scores after
  an unstable sort, so ties resolve differently with one match.
- `tools/mode2_holdout.py --from-raw`: builds the held-out match from its raw folder (V_loss recomputed), scores it
  with its own fold's models, prints per-component max |raw build - run| and P / EV / D with the run's own nodes, and
  applies the gate. Following this section's rule for an identically-zero run-to-run reference, the reference is then
  the seed noise alone (the union with 8470 exact zeros would lower q95 to the seed noise's ~q93) and the raw build
  must reproduce the run exactly with the run's nodes; union q95 and each seed's q95 / max are printed as well.

Result, fast mode (fresh `run_all.py --fast` of this code into `outputs/fast`, 19.2 min; `--ref-run outputs/fast_run1`;
3 seeds; CSVs in `outputs/mode2_check/`). Option sets equal the run's. With the run's own delay nodes the raw build is
bit for bit the run on every component: max |delta| = 0 for P, f, pi, V_success, V_loss, V_not_executed, is_option,
EV and D, both matches. Run-to-run reference: 0. With the match's own node draws (the actual Mode 2):

| match (fold) | q | Mode 2 q95 / max | seed q95 / max (pooled) | each seed's q95 | adopted |
|---|---|---|---|---|---|
| 1996435 (1) | P | 0.01463 / 0.0782 | 0.01410 / 0.0919 | 0.01435, 0.01367, 0.01416 | no (q95) |
| 1996435 (1) | EV | 0.000539 / 0.00786 | 0.000516 / 0.00700 | 0.000510, 0.000507, 0.000529 | no (q95, max) |
| 1996435 (1) | D | 0.000262 / 0.00147 | 0.000268 / 0.00387 | 0.000259, 0.000290, 0.000269 | yes |
| 1925299 (2) | P | 0.01470 / 0.0822 | 0.01473 / 0.1012 | 0.01452, 0.01517, 0.01450 | yes |
| 1925299 (2) | EV | 0.000533 / 0.00644 | 0.000537 / 0.00666 | 0.000529, 0.000548, 0.000536 | yes |
| 1925299 (2) | D | 0.000324 / 0.00193 | 0.000281 / 0.00334 | 0.000291, 0.000275, 0.000273 | no (q95) |

Under the declared rule Mode 2 is not adopted for P and EV on 1996435 and for D on 1925299. Every difference is the
Monte Carlo draw of the delay nodes: the raw build is exact with the run's nodes, the orientation inputs of the nodes
equal the run's, and the node means of the match's own draw deviate from the run's like five other seeds do (q95 of
|delta mean node| 0.1273 vs 0.1252-0.1280). Mode 2's |delta| is one more independent draw of the same distribution as
each seed's, so the rule as declared fails by chance often: Mode 2's q95 exceeds the pooled seed q95 about half of
the time and its max (8 470 options) exceeds the max of 3 x 8 470 seed values about a quarter of the time, per
quantity. Nothing was tuned. A rule calibrated for this case (e.g. Mode 2's q95 / max inside the spread of single-seed
q95 / max over many seeds) is a decision to take before the full run, not after these numbers.

New match: `evaluate_new_match` on 1899585 (not in the fast run; 705 passes, every fold) runs end to end in 84 s, no
missing component; `d_pass_fold_sd` median 0.0007 against a `d_pass` SD of 0.0063.

Not covered by the fast check: in the full chain several matches share a fold, so the run predicted each fold's
held-out matches in one frame while Mode 2 predicts one match; rows are predicted independently, but whether that is
bit for bit is only shown by the full-chain check below. The perception columns, `no_good_option` and `viable` stay
out of scope (section 6).

Full-chain validation (long run, about 3.5 h on a laptop): a full run of this code into an empty folder writes the
fold models and the bundle; then the from-raw held-out check on every match, with the 11-19 run as the run reference
(older code: its differences mix code changes with run-to-run noise; the seed-noise part does not depend on it):

```
OUT="$HOME/Desktop/z_repos/the-pass-you-didnt-make/football/outputs_mode2"
OUTPUT_DIR="$OUT" OMP_NUM_THREADS=3 .venv/bin/python run_all.py
for m in 1874553 1886347 1899585 1925299 1927964 1953632 1959846 1986691 1996435 1996436 2006229 2006363 \
         2007448 2007721 2010085 2011166 2013725 2015213 2016236 2017461; do
  OUTPUT_DIR="$OUT" .venv/bin/python tools/mode2_holdout.py --match $m --from-raw --workdir "$OUT/mode2_raw/$m" \
    --ref-run "$HOME/Desktop/z_repos/the-pass-you-didnt-make/outputs" --csv "$OUT/mode2_holdout_$m.csv"
done
```
