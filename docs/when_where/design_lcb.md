# WHEN + WHERE v3: lower-confidence-bound max reference (design, 2026-12-03)

Status: DESIGN for the author, written after his decisions of 2026-12-03 (relayed by the coordinator). No code changed;
no reserved or untouched match read. Supersedes `design_typical.md` (kept; its typical-player average is now a reported
comparison only). Gate draft: `GATE_when_where_v3.md`.
V = verified today (code read or run), I = inferred.

## 0. Amendment of 2026-12-03 (author decisions; this section overrides the text below where they differ)

1. Primary reference: the PAIRED bound L_pair(o) = alpha-quantile_b (EV_b(o) - EV_b(chosen)); the plain LCB is a
   reported comparison. Ref >= 0 by construction (the chosen option is in every set).
2. B = 50 replicates per fold (not 100), refits in 3 parallel processes, each < 4 GB (measured in pilot A0). N-B
   compares B = 50 with B = 25 on the exhaustive subset.
3. AKM hybrid (Andrews, Kitagawa & McCloskey 2024): the pre-registered fallback when alpha* is an edge root or K-sel
   fails (GATE section 4c); otherwise reported.
4. Separate WHEN and WHERE verdicts inside one Holm family.
5. PRIMARY option set = the FULL space-time product: aims and teammates at EVERY candidate frame from reception to
   release, for all possessions (failed passes included). Levels C / W / T / X (X = aims at earlier frames); R_X is
   inside R_T (space-first) or R_W (time-first), Shapley primary. E1 ("missed cross term") and the expand-subset rule
   are dropped: there is nothing outside the set any more. The exhaustive subset serves only N-prune, N-B, N-lattice,
   K1b and the nulls.
6. Feasibility without arbitrary cuts: coarse-to-fine lattice per frame accepted only by N-lattice; replicate scoring
   pruned across frames with the exact bound L_pair(o) <= gap(o) + delta (delta LEARNED; code lib/lcb.pruned_max,
   test: pruned == exhaustive); frame step k only if the WHEN NW criterion holds on burned pilot possessions (argmax
   frame within 1 frame in >= 95 %, mean |d Ref| <= 0.02 SD), else every frame (WW3_FRAME_STEP, LEARNED in A0).
7. Pilot A0 measures the full-product cost per possession (candidates after pruning, ms per frame, ms per
   option-replicate, peak RSS) and projects phase B before any long run. Command:
   `command_v3.md`. Cost inferred before A0 (I): release lattice about 10 s per possession of point scoring (WHERE v2
   recs) x about 14 candidate frames = about 140 s per possession before coarse-to-fine and the frame step; the
   replicate part is B x (options after pruning) x 9.1 ms and is unknown until A0 gives the pruned share.

## 1. Estimand

Per possession i ending in a pass at release frame tR, with candidate frames W_i (GATE.md section 1, q_ctrl) and the
WHEN release tolerance k = 4 frames (existing REGLA):

Option sets (nested):
- O_C = the v1.0 teammate options at frames |t - tR| <= k (the release set);
- O_W = O_C plus lattice aims (h = 2 m, gate F of section 5) at tR;
- O_F = O_W plus the teammate options at every other frame of W_i.

Per option o, B match-bootstrap refits give EV_b(o), b = 1..B (section 2); L(o) = the alpha-quantile of {EV_b(o)},
alpha LEARNED (section 3). Ref(S) = max_{o in S} L(o).

    R      = Ref(O_F) - EV(chosen, tR)                (EV from the frozen v1.0 fold model, as in v1.0)
    R_C    = Ref(O_C) - EV(chosen, tR)                choice
    R_W    = Ref(O_W) - Ref(O_C)            >= 0      where
    R_T    = Ref(O_F) - Ref(O_W)            >= 0      timing
    R      = R_C + R_W + R_T                          (exact; unit-tested)

R_C can be negative: no option is confidently better than the played one. The share of possessions with R <= 0
(the method abstains) is reported with every number. The decomposition order (space, then time) is a convention: the
time-first order and the Shapley average of the two are reported.

Not in the primary set: aims at frames before tR (the full space-time product). Their cost is about 14x the release
lattice. They are computed on the exhaustive subset (section 6) as extension E1, which reports the size of the missed
cross term (passes into space earlier in the possession).

Reported comparisons, never gating:
- plain point-estimate max (v1);
- the typical-player average (design_typical.md);
- the paired form Ref_pair(S) = max_o alpha-quantile of {EV_b(o) - EV_b(chosen)}. Errors shared by the two options
  cancel, so it is tighter. See open question 1.
- AKM (section 4);
- the information beyond v1.0 D: partial correlation and incremental split-half reliability of R_T and R_W given D
  (author Q2: a metric, not a gate).

There is no typical-vs-good-player split (author decision).

## 2. Learned uncertainty: match-bootstrap refits

The v1.0 chain is 5-fold out of match (`step3v2_folds.csv`; every fold holds pool and validation matches, V). For fold
k with training matches T_k (16), replicate b:
- resamples |T_k| matches from T_k with replacement (seed WW3_SEED + 1000 k + b);
- refits on that multiset, every fold-level model that EV uses:
  - P: C7 physics + v6 layer + Platt, the v9 turn layer;
  - f: step5 v5 feasibility;
  - V: step4 v3fit, using the cached states. The states are data, so they are reused; only the fits change.
- refits the WHERE P_v2 map on the pool's D_int under that replicate's C7. The pool matches are resampled too.

Model-selection choices (specs, knots, hyper-parameters) are frozen at v1.0. Their uncertainty is not propagated;
this is stated as a limit. Points with sparse support get wide intervals because refits disagree there. That is the
only mechanism; nothing is hard-coded.

B = 100 (NUMERIC). MC check on the exhaustive subset, B = 50 vs 100: LCB-argmax identical in >= 95 % and mean |dRef| <
2 % SD(R).

## 3. Learning alpha (LEARNED, not a free constant)

Target: the option selected by the LCB-max is calibrated, so its predicted P is about equal to the observed success.
Outcomes exist only for played options, so the calibration sample is the selected-and-played events:
- choice level: the played receiver is the argmax of L over O_C;
- where level: the D_int node lies within one lattice step (h, the lattice resolution) of the argmax over O_W;
- time level: the argmax over O_F lies at a frame within k of tR, with the same receiver.

Why this sample works: the passer's choice does not depend on the model's estimation error. Among passes where the
model's selected option is also the played one, the winner's curse still inflates P_hat(o*), and the observed succ
measures the truth.

CITL(alpha) = mean(succ - P_hat(o*_alpha)) over the pooled events. alpha* is the root of CITL(alpha) = 0, found by
linear interpolation on the grid alpha in {0.50, 0.45, ..., 0.05, 0.025, 0.01}. The grid is NUMERIC; its value is
LEARNED.
- The root is fitted on the 8 burned pool matches: LOMO (7 matches) for pool scoring, the whole pool frozen for
  validation.
- Declared in params.py as `WW3_LCB_ALPHA` (LEARNED). Sensitivity: the 2.5 / 97.5 % match-bootstrap quantiles of
  alpha*.
- Boundary rule: a root at 0.50 or none above 0.01 is flagged. The AKM hybrid (section 4) then becomes the
  recommendation.
- Reported beside it: the calibration slope of P_hat(o*) at alpha*, and the selected-and-played share.
- Limit: this calibrates the P part only. V at a selected option is not observable.

## 4. Andrews, Kitagawa and McCloskey (2024), "Inference on Winners", QJE 139(1): 305-358

AKM give confidence intervals and median-unbiased estimators for the true value theta of the option selected as the
largest estimate. Their intervals are valid conditional on that option being the selected one. They also give hybrid
intervals that intersect the conditional and projection constructions; these are valid on average over the possible
selections and are usually much shorter. Inputs: approximately normal estimates and a consistent covariance across
options. Here the B refits supply that covariance; the truncation bounds need no inverse, so a covariance of rank < K is
usable.

Fit to this problem (assessment):
- Better founded than plain LCB-max. A max of pointwise alpha-LCBs has no coverage guarantee: with K equal options,
  max_o L(o) still grows like the max of K normals minus z_alpha. The winner's curse is shrunk, not removed, which is
  why alpha has to be learned. AKM's hybrid lower bound has a guarantee and no learned constant.
- Different target. AKM infer theta of the point-estimate argmax. LCB-max selects by the bound, so it abstains where
  intervals are wide. AKM have no explicit abstention. With about 1 000 near-tied lattice options, though, the
  projection part (critical value about sqrt(2 log K)) makes the hybrid lower bound very conservative, which in effect
  abstains as well.
- Assumptions. Normality is doubtful at sparse points (skewed bootstrap distributions). Per-pass median-unbiasedness
  does not make the population mean unbiased.

Recommendation: keep LCB-max with learned alpha as the primary (author decision). Pre-register the AKM hybrid lower
bound (and the median-unbiased estimate) of Ref(S) as the comparison, computed on the pruned candidate set. If alpha*
hits a grid boundary, or K-sel fails on validation, AKM is the better-founded fallback. That would need a new gate,
not a swap after the run.

Amendment 2026-12-08: phase A gave alpha* = 0.01 (edge_high). The new gate is GATE_when_where_v3.md draft 4,
section 4d, fixed after phase A and before phase B reads any validation match.

## 5. Models, gate set, matches

- Fit / dev pool (burned): 1925299, 2007721, 2015213, 1874553 (WHEN v1 + WHERE v1) and 1996435, 1899585, 2006229,
  2010085 (WHEN v2). WHEN v2 is NO-GO on those matches (W4a joint LR p = 0.040, `when_v2/pretest_out/verdict.log`, V).
  They feed the alpha root, the P_v2 map, the support box and R_max.
- Validation (11): 2006363, 2007448, 2011166, 2016236 (WHERE reserved) and 1886347, 1927964, 1953632, 1959846, 1986691,
  1996436, 2017461 (untouched).
  - None of them is burned for WHEN: the WHEN v1 and v2 score folders hold only the 8 pool matches (V).
  - None of them is burned for WHERE outcomes: the WHERE v1 aims folder holds only the 4 v1 matches (V).
  - They are in the WHERE v1 realised files (disclosure, GATE section 0).
  - None is a pose match, so WHEN W5 (orientation off contact) cannot be re-tested. It is carried from WHEN v2 as a
    limit.
  - G = 11, t(10).
- Excluded: 2013725. It is still training data inside the v1.0 folds and inside bootstrap multisets, as in v1.0.
- F, the aim gate: pitch, R_max (pool), praw >= WHERE_EPS_P, and the support box (pool, q = WHERE_V2_SUPPORT_Q).
- Pass list: all executed passes (completed and failed); D_int with int_status ok for the where level.
- Kernel: mid gates; lo and up run on a seeded 25 % subset (author Q4).

## 6. Computation: exact pruning plus an exhaustive subset

1. Point estimates EV(o) for every option of O_F. The release lattice runs in refine mode (coarse h = 4 m, then the
   fine neighbours of the top coarse nodes). The teammates run at every frame.
2. Replicate scoring in descending EV order. Bound: L(o) <= EV(o) + delta. delta = the pool's learned maximum of
   L - EV over fully scored options, NUMERIC; the N check verifies it. Scoring stops when the next EV + delta is below
   the best L found so far.
3. Exhaustive subset: 20 seeded possessions per match. Every option is scored under all B, with a coarse h = 4 m
   lattice at every frame (E1). It serves N-prune, N-B, E1, K1b and the null of the H_T / H_W claims.

## 7. Implementation plan (no code yet)

Branch `feature/when-where-v3` from `feature/where-v2`, merging `feature/when-v2` (the WHEN scoring and verdict code,
worktree agent-a3509fc560c8276e3).

Files:
- `src/analytics_cup/params.py`:
  - WW3_POOL, WW3_VALIDATION (11), WW3_EXCLUDED;
  - WW3_B (100), WW3_SEED, WW3_ALPHA_GRID, WW3_LCB_ALPHA (LEARNED, filled by stage alpha);
  - WW3_PRUNE_DELTA (LEARNED), WW3_SUBSET_N (20), WW3_TAIL_Q (0.05, REGLA; 0.01 / 0.10);
  - WW3_HOLM_FWER (0.05), WW3_CLUSTER ("match");
  - WHERE_V2_FIT_POOL becomes WW3_POOL.
- `pipeline/boot_refit.py` (new): per (fold, b), the match multiset and the refits of C7, v9 turn, f, V and the P_v2
  map. Writes `boot/<fold>/<b>/bundle` with the same layout as model_bundle. Resumable per (fold, b). Multiplicity
  enters as integer pass weights.
  - I: the C7 likelihood may lack a weight argument. If so, the multiset is materialised by duplicating passes, at
    higher memory.
- `pipeline/lib/lcb.py` (new, pure numpy/scipy):
  - lcb (quantile per option), ref_max, decompose (both orders, Shapley), prune_order / prune_stop;
  - alpha_root (CITL interpolation), selected_and_played;
  - akm_conditional / akm_hybrid, following the paper's construction;
  - holm, pileup_shares (real-quantile tails), k1_gap (CR2 logistic).
- `pipeline/where_options.py`: `load_match(bundle)` accepts a replicate bundle; `executed_passes`; the replicate
  scoring loop over a candidate list.
- `pipeline/when_where_v3.py` (new driver). Stages:
  - refit, pilot;
  - points (per possession, resumable);
  - replicates (pruned);
  - exhaustive (subset);
  - alpha (pool);
  - summary.
  Guards: no validation match before `--phase B`, and the maps / alpha sha256 must equal the value pinned in the GATE.
- `pipeline/when_where_v3_summary.py` (new): the gate rows; CR2 with match clusters; Holm.

Tests that fail on the current code:
1. `test_where_reference_is_not_the_point_max`. On a pure-noise surface with bootstrap replicates, where_aim.where_term
   (max) is > 0 while Ref - truth has mean <= 0 within 3 SE.
2. `test_pass_list_includes_failed_passes`. where_v2_pretest.pass_list is completed-only.
3. `test_pool_is_the_8_burned_without_2013725`. WHERE_V2_FIT_POOL holds 2013725.
4. `test_validation_set_is_disjoint_from_when_and_where_burned`. The param does not exist.
5. `test_summary_clusters_are_matches`. The where_v2_summary clusters are (match, period).
6. `test_k1_uses_the_reference_gap_not_placebo_pairs`. The where_v2_summary.k1_rows placebo gives about 0 on an
   informative synthetic set.
7. `test_thresholds_read_only_pool_realised_files`. The draft-1 rule reads pool files only, but has no refusal.

New functions (they fail now only because they are missing):
- `test_decomposition_telescopes_and_where_timing_nonneg`;
- `test_prune_never_drops_the_lcb_argmax` (property test under a valid delta);
- `test_alpha_root_recovers_a_known_level` (synthetic winner's curse);
- `test_akm_median_unbiased_and_hybrid_coverage` (simulation, seeded);
- `test_holm`;
- `test_bootstrap_multiset_is_inside_the_training_fold`;
- `test_pileup_uses_real_quantiles`.

## 8. CPU and memory (one heavy process at a time, < 4 GB)

Measured units (V):
- aim / option scoring: 9.1 ms per option (400 aims in 3.64 s on 1874553; physics turn simulation 65 %, V's HGB 24 %);
- lattice screen: 0.5-0.7 s per pass, 0.55 GB;
- scoring process: 0.78 GB;
- C7 fit: about 9.5 min CPU (step3v7 log: 6 fits in 1 717 s on 2 workers);
- v9 turn layer: about 1 min per fold;
- V fit: about 1 min per fold; f under 1 min (run log);
- WHEN teammates: about 88 ms per frame (WHEN v2 command).

Inferred totals (I):

| item | B = 100 | B = 50 |
|---|---|---|
| refits: 5 folds x B x about 12.5 min | 104 h | 52 h |
| point estimates: about 4 s per possession, 8 pool x 300 seeded + 11 x about 800 possessions | about 12 h | about 12 h |
| pruned replicates: about 60 candidates x B x 9 ms per possession (candidate count unknown until the pilot) | 168 h | 84 h |
| exhaustive subset: 380 possessions x about 420 options x B x 9 ms | 40 h | 20 h |
| total | about 325 h (about 14 days) | about 170 h |

A pilot first (phase A0, about 6 h): 20 refits of fold 4, then 50 possessions of 1874553 (pool), measuring the
candidates per possession, the replicate peak RSS and the bound delta. This replaces the inferred 60-candidate figure
before anything long starts.

Agent work: code + tests about 2-3 days. Review fixes about 0.5 day.

## 9. Commands (written once the code exists; resumable; refuse a dirty tree)

```bash
# phase A0 pilot (burned only)
PHASE=A0 caffeinate -dimsu bash "$HOME/Desktop/z_repos/the-pass-you-didnt-make/football/when_where_2026-12-02/where_v2/run_ww3.sh" \
  2>&1 | tee -a "$HOME/Desktop/z_repos/ww3_run.log"
# phase A (burned only): all refits, pool scoring, alpha, dev battery; stops and prints the sha256 to pin in the GATE
PHASE=A RESUME=1 caffeinate -dimsu bash "$HOME/Desktop/z_repos/the-pass-you-didnt-make/football/when_where_2026-12-02/where_v2/run_ww3.sh" \
  2>&1 | tee -a "$HOME/Desktop/z_repos/ww3_run.log"
# phase B (only after GATE_when_where_v3.md is approved with the pinned sha256): the 11 validation matches, sequential
PHASE=B PIN=<sha256 from the GATE> RESUME=1 caffeinate -dimsu bash "$HOME/Desktop/z_repos/the-pass-you-didnt-make/football/when_where_2026-12-02/where_v2/run_ww3.sh" \
  2>&1 | tee -a "$HOME/Desktop/z_repos/ww3_run.log"
```

## 10. Honest limits

- There is no ground truth at never-chosen points or frames. The method does not validate them; it only abstains
  there, through wide bootstrap intervals.
- The bootstrap over 16 training matches captures estimation variance within the model class, not misspecification.
  Model-selection uncertainty is not propagated.
- alpha is calibrated on P only.
- The matches are conditional on a pass: there is no hold value.
- W5 cannot be re-tested (no pose match is left).
- WHEN v2 failed W4a on its own matches. Off-release calibration of P stays a live risk for R_T.
