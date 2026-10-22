# Step 3 v7: ready to run (code written and checked statically; NO fit has been run)

**Scripts**
- `scripts/step3v7_pass_success.py`: the model. It imports v6 and re-points it the way v6 re-points v5:
  - `factor_bounds`, `spec_of` and `Fitter4` are monkeypatched;
  - the v6 layer tables `LIN` / `ORDER` are extended in place;
  - outputs, cache and log are re-pointed.
- `scripts/step3v7_contest.py`: the contest data, the independent κ, and L_contest.
- `scripts/step3v7_quickcheck.py`: the frozen-physics quick check.

**Files and paths**
- Constants: the `V7_*` block in `src/analytics_cup/params.py`, exported to `outputs/step3v7_constants.csv`. The fit
  appends the fitted rows.
- Path class `V7OutPath` in `src/analytics_cup/frames.py`. It is additive.
- v1–v6 scripts and outputs are untouched. The v5/v6 caches are only read.

**Basis:** `outputs/step3v6_diag.md`, `outputs/step3v7_quickcheck.md` (criteria) and `outputs/step3v7_quickcheck_results.md`.

## 1. Spec as implemented

**C7 (main)**, stored as model key `"C"`:

η = T(u, π)·logit p_agg + c + b₁u + b₂u² + b₃π + x·β

- **Removed from C6:** `press_kernel` and `log_h_press`.
- **c = `layer_icpt`:** a LEARNED constant column of the option layer, with bounds `V7_ICPT_BOUNDS`. The node intercept
  stays fixed at 0 (logit0 channel), as in v6.
- **x:** `def_n_goalside_rec` (kept raw by the quick-check rule), `def_n_goalside_passer`, `ball_z_pre`, `passer_v_along`.
- **κ_def is fixed** at the LEARNED independent estimate, 0.762 [0.693, 0.827].
  - Source: `outputs/step3v7_kappa.csv`, the lofted-pass contests, nn definition.
  - It is read at run time (`V7_KAPPA_MODE`, `V7_KAPPA_SOURCE`).
  - It is not a Nelder-Mead coordinate. Nelder-Mead fits t_react, v_max, σ and λ_att.
- **Objective:** mean pass nll + (contest nll in total nats) / n_pass = (log L_pass + log L_contest) / n_pass. Each datum
  counts once, so there is no weight.
  - L_contest = Bernoulli(the clearing team wins the next possession), computed by `v4.simulate4`, the same competing
    hazards and Spearman arrival as the pass model.
  - It shares t_react, v_max, σ, λ_att, the ball model and the playability.
  - κ_contest is its own LEARNED parameter (`V7_CONTEST_SHARE = "motion"`).
  - Only contests from the training matches are used, in every CV fold.
- **Logs:** κ_contest and the contest nll are logged and stored as `r["contest"]` per fit.

**C7x:** C7 plus the C6x groups (C_tau_best_def / C_time_margin at the current physics, opp_min_d_dest, and the lane
kernel with a LEARNED width).

**Add-ones** `C7tm` / `C7land` / `C7lane`: C7 plus one group (`V7_C7X_RULE`). Only with `--models`.

**C7free** (optional): C7 with κ_def free. This is quick-check variant (ii) in a real fit.

**Kept from v6:**
- AT_BOUND / NOT_IDENTIFIED, curvature, fit trace, fold table, per-pass diag, worst cases;
- the full v4 report and in-fold Platt;
- the stage-2 power mean (on C7);
- A / B / Cmax reused from v5;
- the NaN-safe breakdowns;
- the sandwich CIs;
- the resumable cache `outputs/cache/step3v7_fits.pkl`, with the debug cache in
  `outputs/step3v7_debug/step3v7_fits_debug.pkl`.

**New outputs:**
- `step3v7_vs_v6_v5.csv`: slices for v5 C, v5 + power mean, v6 C6, C7, C7 + power mean, C7x and the add-ones.
- `step3v7_c7x_vs_c7.csv`: includes C7 vs v6 C6.
- `step3v7_c7x_decision.csv`.
- `step3v7_physics_vs_independent.csv`: κ_def and t_react for the C7 full fit and each fold (curvature CI), v6 C6, v5 C,
  every independent κ, and the contest-only κ.
- `step3v7_unchosen.csv`: top-option change vs v5 / v6, and SkillCorner Spearman and MAE.
- `step3v7_factors_v7.csv`, `step3v7_efftemp*.csv`, `step3v7_kernel_profile.csv` (lane width, C7x only),
  `step3v7_power_mean_tau.csv`, `step3v7_params_v7.csv`.
- The `## v7 additions` section of `step3v7_diagnostics.md`.

### Deviations from the brief, and why
1. **The joint likelihood does not share κ_def with the contest data.**
   - The only contest data disjoint from L_pass that is not selected on its outcome is the clearances. `possession_loss`
     is outcome-labelled, which biases κ upward. Passes are already in L_pass.
   - The clearance κ, 2.12 [1.10, 6.65], disagrees with the lofted-pass κ (ratio 2.78 [1.50, 8.46]).
   - So the contest shares the motion physics and has its own κ. Set `V7_CONTEST_SHARE = "full"` to share κ as well.
2. **κ_def is anchored by a two-stage plug-in of the independent estimate, not by the joint likelihood.**
   - This is the spec that passes the pre-registered criterion. A plug-in carries no weight, but its uncertainty is not
     propagated into the C7 CIs.
   - Free κ (C7free) has better OOF by 0.0029 nats/pass, but fails the criterion.
3. **One κ_def cannot fit both trajectories.** Ground passes give κ = 0.113 and lofted passes 0.762, and the two disagree.
   A trajectory-specific κ is the model-form fix; it needs a change to `simulate4` (v4), so it is not implemented.
4. **The `def_n_goalside_rec` residual** is implemented only in the quick check. The rule rejected it.
5. **Sandwich.** `v4.sandwich4` clusters per-pass scores, so the 140 contest rows are not in the meat. Its κ_def row, if
   present, is not applicable, because κ is fixed. The physics table therefore uses curvature CIs of the joint objective.
6. **No "analytic gradient" for L_contest.** It depends only on the physics, which is fitted by derivative-free
   Nelder-Mead.
   - It was checked instead against the synthetic hazard-share identity: P_att = 1/(1 + κ), error 3.6e-3, which is the
     dt = 0.1 s time step.
   - Also checked: the total mass equals 1 to 7e-3, and a nearer attacker gives P > ½.

## 2. Quick check and verdict (`outputs/step3v7_quickcheck_results.md`)

OOF log-loss per pass; Δ vs C6 with 95 % match-bootstrap CIs; frozen physics; inner block re-fitted per fold.

| variant | OOF LL | Δ vs C6 [95 % CI] | κ criterion | OOF criterion |
|---|---|---|---|---|
| (i) C6 | 0.27501 | | | |
| (ii) − kernel + intercept, C6 physics (κ 3.12) | 0.27318 | −0.00183 [−0.00279, −0.00090] | fail | pass |
| **(iii) κ 0.762, t* 0.305** | 0.27607 | +0.00106 [−0.00009, +0.00219] | **pass** | **pass** → **ACCEPTED** |
| (iv) gsr residual | 0.27670 | +0.00170 [+0.00042, +0.00289] | pass | fail |
| (v) gsr removed | 0.27713 | +0.00212 [+0.00052, +0.00369] | pass | fail |
| (iii) at κ 0.113 (t* 0.411) | 0.28143 | +0.00642 [+0.00474, +0.00795] | pass | fail |

- **Keep `def_n_goalside_rec` raw:** (iii) vs (v) is −0.00106 [−0.00211, −0.00003]. (iv) vs (v) has a CI containing 0.
- **Cost of the accepted spec:** (iii) vs (ii) is +0.00289 [+0.00239, +0.00345].
- **Unchosen options** (2 held-out matches):

  | variant | SkillCorner Spearman | MAE | top option changes vs C6 | vs v5 |
  |---|---|---|---|---|
  | (iii) | 0.845 | 0.076 | 10.0 % | 16.7 % |
  | (ii) | 0.838 | 0.079 | | |
  | C6 | 0.834 | 0.080 | | 20.0 % |

## 3. κ results (`outputs/step3v7_kappa.csv`)

| sample | κ nn [95 % CI] | κ reach |
|---|---|---|
| ground passes (n 11 877) | 0.113 [0.098, 0.130] | 0.087 [0.075, 0.098] |
| lofted passes (n 3 687) | 0.762 [0.693, 0.827] | 0.725 [0.654, 0.795] |
| clearances (n 140, 93 % lofted) | 2.12 [1.10, 6.65] | 2.25 [1.33, 5.60] |

- **Ground vs lofted: they disagree** (ratio 0.148 [0.125, 0.173]), so there is **no pooled value**.
- **Definitions:** nn and reach agree within every sample.
- **Contest-only κ_contest under the shared physics:** 1.17.

## 4. New constants (`V7_` block; all exported to `step3v7_constants.csv`)

| name | class | role |
|---|---|---|
| V7_GROUPS | REGLA | model form: groups of C7, C7x, C7tm, C7land, C7lane, C7free |
| V7_GSR_MODE "raw" | REGLA | chosen by the pre-registered term rule (quick check) |
| V7_KAPPA_MODE "independent" | REGLA | κ_def fixed at the LEARNED independent estimate (criterion); C7free is free |
| V7_KAPPA_SOURCE (pass_lofted, nn) | REGLA | which `step3v7_kappa.csv` row is used (the pre-registered estimator) |
| V7_KAPPA_FIX (fitted row) | LEARNED | 0.762 [0.693, 0.827], read at run time |
| V7_ICPT_BOUNDS (−10, 10) | REGLA | wide bounds of the layer intercept |
| V7_CONTEST_JOINT True | REGLA | joint likelihood on / off |
| V7_CONTEST_SHARE "motion" | REGLA | contest shares the motion physics; κ_contest is LEARNED separately |
| V7_LOOSE_BUILD_TYPES | TABLE_ONLY | end types stored by `build` |
| V7_LOOSE_END_TYPES ("clearance",) | REGLA | L_contest sample: not outcome-labelled |
| V7_LOOSE_MIN_LAG 1 frame | REGLA | the ball must be free at least 1 frame |
| V7_LOOSE_RULES | REGLA | contest definition: winner, team roles, contest point, T, lofted rule |
| V7_CONTEST_CUT (fitted row) 0.925 m | LEARNED | trajectory cut; reproduces the v2 classes with 0 errors |
| V7_REACH_LOGL_BOUNDS | REGLA | wide bounds of l in the reach definition |
| V7_KAPPA_BOOT_B_REACH 200 | NUMERIC | bootstrap replicates of the reach definition |
| V7_KAPPA_AGREE_RULE | REGLA | pre-registered agreement and pooling rule |
| V7_ACCEPT_RULE | REGLA | pre-registered with the user |
| V7_C7X_RULE | REGLA | the V6 rule with C7 as the base |
| V7_T_PROFILE (0.166, 0.369, 0.533) | TABLE_ONLY | quick-check t grid (fit-record values) plus parabolic refinement |
| V7_N_WORKERS 2 | NUMERIC | processes (env `STEP3V7_WORKERS`) |

**Learned at fit time:** a, b, β, the intercept c, the lane width w (C7x), the motion physics, κ_contest per fit, and the
centres and u scale (as "(fitted)" rows).

## 5. Runtime and memory

**Measured basis** (`outputs/step3v6_run.log`, v6 with 2 workers):

| v6 run | wall time |
|---|---|
| C6 + C6x, fits only (12 fits) | 25 551 s (7.1 h) |
| whole run | 26 712 s (7.4 h) |
| smoke test | 152 s |
| peak memory | 1 208 MB, in the report |

**v7 estimates:**
- **Per evaluation:**
  - The Nelder-Mead physics has 4 dimensions instead of 5 (κ fixed), so there should be fewer evaluations.
  - The inner block has 21 parameters (C7) and 26 (C7x), measured in the static check, against 22 and 27 in v6.
  - The contest term is 140 rows times a bounded 1-D κ_contest search per evaluation: under 1 s (estimate, from the
    quick-check timings).
- **Wall-time estimates:**

  | run | estimate |
  |---|---|
  | C7 + C7x (12 fits + report) | ≈ 6–7.5 h |
  | + C7free | ≈ +3.5–4 h |
  | + the three add-ones (18 fits) | ≈ +10–11 h (≈ 3.5 h per model with 2 workers) |
  | smoke test (2 matches, maxiter 15, C7 + C7x) | ≈ 3–10 min |

- **Memory:** as v6, about 0.6–0.85 GB per worker and ≤ 1.2–1.4 GB in the report. The contest data are under 1 MB. If the
  machine swaps, use `set STEP3V7_WORKERS=1`, which roughly doubles the time.

## 6. Commands (Windows `cmd`, in order)

```
cd /d <REPO>
set PYTHONIOENCODING=utf-8
```

0. **Build step.** Already done; re-run only if a file is missing.
   - `outputs\cache\step3v7_contest.npz` and `step3v7_contest_meta.parquet` take about 1 min.
   - `outputs\step3v7_kappa.csv` takes about 6.5 min. It is REQUIRED, because C7 reads its κ from it.
```
.venv\Scripts\python.exe scripts\step3v7_contest.py build
.venv\Scripts\python.exe scripts\step3v7_contest.py kappa
```
1. **Smoke test** on 2 matches. To repeat it from scratch, first run `del outputs\step3v7_debug\step3v7_fits_debug.pkl`.
```
.venv\Scripts\python.exe scripts\step3v7_pass_success.py --debug-matches 2 --maxiter-full 15 --maxiter-fold 15 --models C7,C7x
```
2. **Full fit without the add-ones.** Optionally add `,C7free`, about +3.5–4 h, for the free-κ comparison:
```
.venv\Scripts\python.exe scripts\step3v7_pass_success.py --models C7,C7x
.venv\Scripts\python.exe scripts\step3v7_pass_success.py --models C7,C7x,C7free
```
3. **Full fit with the add-ones.** Run this only if `outputs\step3v7_c7x_decision.csv` says PENDING (step 1 passed):
```
.venv\Scripts\python.exe scripts\step3v7_pass_success.py --models C7,C7x,C7tm,C7land,C7lane
```
4. **Resume** after any interruption: re-run exactly the same command.
   - Finished fits in `outputs\cache\step3v7_fits.pkl` are skipped.
   - The sandwich, full predictions, numeric checks, power mean and kernel profile are cached there too.

## 7. What to paste back from the smoke test
- `v7 contests loaded: ...` and `v7 learned layer constants {...}` (it must contain `'kappa_fix': 0.7618...`).
- Every `v7 contest [...]` line, every `v7 [...]: kappa_def FIXED ...` line, and every `v7 joint [...]` line (contest nll,
  κ_contest, t_react).
- Every `v6 factor list [...]` line: it must include `layer_icpt` and must not include `press_kernel`.
- Every `done (...)` line, with its AT_BOUND / NOT_IDENTIFIED flags.
- The lines `v6 power mean fold ...`, `report PARTIAL ...` and `v7 report written ... kappa acceptance part: ...`.
- Any `Traceback` in full, plus the 20 log lines before it.
