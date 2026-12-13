# GATE WHEN + WHERE v3: LCB-max reference (DRAFT 6; draft 4 approved 2026-12-08, draft 5 2026-12-13; 2026-12-13)

Status: DRAFT for the author. It replaces, for the WHERE claim, GATE_where_v2.md draft 2 (typical player) and draft 1
(argmax, `GATE_where_v2_draft1_argmax.md`). For the WHEN claim it replaces when_v2/GATE_v2.md, which was NO-GO on
W4a. Those files are kept unchanged. Draft 2 is superseded by this file.

Design: `design_lcb.md` (with its amendment of 2026-12-03). Draft 3 adds the pilot A0 results and the author decisions
of 2026-12-04 (section 7). Draft 4 adds section 4d (AKM reference), written after phase A (pool only) and before
phase B; draft 3 is kept in `superseded_2026-12-08/`. Code: branch feature/when-where-v3 (lib/lcb.py, lib/boot.py, lib/ww3.py, boot_refit.py,
ww3_run.py, ww3_verdict.py). Runners: `run_ww3_phaseA.sh`, `run_ww3_phaseB.sh`, `ww3_batch.sh` (this folder); commands
in `command_phaseA.md` and `command_phaseB.md`.

The first number the code produces on a validation match is a gate number. Phase A and every dev run, test and smoke
read burned matches only. Phase B refuses to start unless `frozen.json` and this file match the approval marker
(section 5c).

## 0. Disclosure

1. The WHERE v1 realised stage ran on all 20 matches. That includes the 11 validation matches of this gate, among
   them the 4 WHERE reserved ones.
   - It wrote travel distance and receiver lateness at the reception points of completed passes.
   - The v1 thresholds (R_max, q_late) pooled them, and the WHERE v2 dev recs used those thresholds.
   - No outcome-vs-model quantity was computed on a validation match.
   - v3 reads only the pool's realised files; a test enforces this.
2. Burned, read in depth, and used to design everything here (D_int, the P_v2 map, the support box, the estimand,
   alpha learning, K1*, K1b):
   - WHEN v1 + WHERE v1: 1925299, 2007721, 2015213, 1874553;
   - WHEN v2: 1996435, 1899585, 2006229, 2010085.
   WHEN v2 was NO-GO (W4a joint LR p = 0.040; W6 failed).
3. The v1.0 chain and the bootstrap refits use the 5-fold out-of-match design over all 20 matches, the validation
   matches included, as training data for other folds, as in v1.0. No validation match is ever scored by a model
   trained on it.
4. 2013725 is excluded from every evaluation and from the pool layers. It remains training data inside the folds.
5. Development numbers in design_typical.md and diagnosis.md come from burned matches only. Pilot A0 and every smoke
   of the phase A / B code ran on 1874553 (burned) only.

## 1. Matches and sample (author decision 2026-12-04, option B)

- Pool (dev, LOMO layers, alpha and delta learning): the 8 burned matches of section 0.2. Phase A scores
  WW3_POOL_N = 300 seeded executed-pass possessions per pool match (2400).
- Validation, the frozen layers (G = 11, t(10)):
  - 2006363, 2007448, 2011166, 2016236;
  - 1886347, 1927964, 1953632, 1959846, 1986691, 1996436, 2017461.
  Phase B scores ALL executed-pass possessions of these matches (no sampling). None is burned for WHEN or WHERE
  outcomes. None is a pose match.
- Excluded: 2013725.
- Power (`sampling_vs_full_power.md`, burned variance components): the full sample narrows the R_T half-width by a
  factor 1.67 against 300 per match at the point ICC (about 1.02 at ICC 0.05), and by 1.08-1.13 for R_C and the where
  term. MDE (80 % power, two-sided 0.05): R_T 1.5e-4 (B) vs 2.6e-4 (300 per match), R_C 0.87e-3, where 1.35e-3.
- A possession enters only if the pipeline produces its release clone with the played receiver (the chosen option).
  Possessions the v1.0 option builder drops are recorded (`res/<possession>.dropped.json`) and reported per match;
  they are not imputed. (Smoke on 1874553: 1 of 5 dropped; pilot: 48 of 50 kept.)

## 2. Estimand (frozen; design section 1 as amended)

L_pair(o) = alpha*-quantile over the B = 50 match-bootstrap replicates of EV_b(o) - EV_b(chosen) (the chosen option
has L_pair = 0). Ref(S) = max over S of L_pair. R = Ref(O_F) >= 0.

- EV_b is ev_v2: EV of the v1.0 chain with every fold-level model (P: C7 + v9 + Platt; f; V2 / V3) refitted on the
  replicate's match multiset, and P recalibrated by the P_v2 map of replicate b (section 2b).
- Option set O_F = the full space-time product of the possession: at EVERY candidate frame of W_i (reception to
  release, the WHEN definition; frame step 1, learned in pilot A0) the teammates and the aim points of the h = 2 m
  lattice (feasibility gate, mid kernel). Levels: C = teammates at the release frame; W = aims at the release frame;
  T = teammates at earlier frames; X = aims at earlier frames.
- R = R_C + R_W + R_T, nested sets: space-first C < C + W < O_F (R_T holds T and X); time-first C < C + T < O_F (R_W
  holds W and X). Primary: Shapley average of the two orders; both orders reported.
- All executed passes count (failed ones too). D_int (int_status ok) enters the K-checks and the where level only.
- Lattice per frame: coarse-to-fine (WW3_COARSE_STEP = 2), accepted by pilot N-lattice (argmax identical 5 / 5, mean
  |d Ref| = 0.0004 SD); re-checked on the validation subset (N-lattice, 4b).
- Frame step: 1 (every frame). Pilot A0 rejected k = 2 (argmax frame within 1 frame in 0.917 < 0.95 of 48
  possessions) and k = 3 (0.875).
- The exhaustive subset (WW3_SUBSET_N = 3 seeded possessions per match: 24 in the pool, 33 in validation; every
  option under every replicate) serves delta learning (pool), N-prune, N-B, N-lattice, K1b and the null of H_T / H_W.

### 2a. Exact pruning of the replicate scoring (no approximation)

With the bound L_pair(o) <= gap(o) + delta (gap = point EV(o) - point EV(chosen)), an unscored option cannot change
the Ref of any set that holds it when gap(o) + delta < Ref of its smallest set (C -> C, W -> CW, T -> CT, X -> F),
so every Ref and every part of the decomposition is exact (test `test_two_round_pruning_gives_the_exact_
decomposition`; verified on the pilot exhaustive data). Per possession:

- round 1: every C option, the comparators (chosen; W2 placebo) and the WW3_ROUND1_SHARE = 2 % largest gaps (the
  share only sets cost, not exactness);
- round 2: every option the bound does not exclude against the round-1 Refs, for each comparator.
- delta(alpha) = max over the 24 pool subset possessions and both comparators of max_o (L_pair(o) - gap(o)), on the
  alpha grid. Phase A round 2 is exact for EVERY grid alpha (union), so alpha* can be learned after it. Phase B uses
  delta_at(alpha*) = delta of the smallest grid alpha >= alpha* (delta grows with alpha: conservative), checked by
  N-prune on the 33 validation subset possessions.

### 2b. P_v2 maps (map stage)

Replicate b of the P_v2 map refits where_v2_pretest.fit_maps on the pool's D_int rows, each pool match scored under
replicate b of its own fold and repeated by its multiplicity in a pool resample (WW3_POOL_BOOT_SEED; b = 0 is the
identity). Pool matches use the LOMO map of replicate b (their own rows left out); validation matches use the frozen
map of replicate b. Point estimates use replicate b0 (identity refit, fold of the match) with map b0.

## 3. Intervals and multiplicity

- Every interval is a CR2 (Bell-McCaffrey) cluster-robust 95 % interval with t(G - 1), clusters = matches.
- Logistic statistics use the CR2 sandwich.
- Claims family (Holm, FWER 0.05, one-sided CR2-t p-values): H_T, H_W, K1*-T, K1*-W, W2.
- Validity checks (section 4b) are each at 95 %, not adjusted. More checks only make failing easier, so this is the
  conservative direction.

## 4a. Claims (Holm family; WHEN and WHERE get separate verdicts, see 5)

| id | statistic | rejection |
|----|-----------|-----------|
| H_T | mean R_T (all possessions) minus mean R_T of the A0 null (perfect agent on a held-out replicate truth, exhaustive subset); the variances add, ignoring a positive covariance (conservative) | Holm-adjusted p < 0.05 |
| H_W | the same for R_W | Holm-adjusted p < 0.05 |
| K1*-T | c2 in succ ~ a + c1 logit P(o*_F) + c2 [logit P(chosen) - logit P(o*_F)], possessions whose o*_F lies outside the release set (level T or X) | c2 > 0, Holm |
| K1*-W | the same with o*_CW, possessions whose o*_CW is an aim. **Changed in draft 3 (needs approval):** P(chosen) = p_v2 of the chosen option (played receiver at the release, v1.0 destination), not P at D_int as in draft 2 | c2 > 0, Holm |
| W2 | random-release placebo: mean R_T(placebo release uniform on the candidate frames) - R_T(release) | > 0, Holm |

P(o) = p_v2 of the option under replicate b0 with map b0.

## 4b. Validity checks (each must pass)

| id | statistic | pass rule | code |
|----|-----------|-----------|------|
| K-sel | CITL of P_v2(o*) at alpha* on the selected-and-played events of the 11 matches (choice: argmax over C is the played receiver; time: argmax over F is a teammate option of the played receiver within WW3_TIME_K = 4 frames of the release; where: D_int within h = 2 m of the argmax over CW); levels pooled | CI contains 0 | yes |
| K1b-A0 | perfect agent (choices = argmax of held-out replicate column; L from the other B - 1), exhaustive subset | CI of mean estimated R contains 0 or lies below 0 | yes |
| K1b-A1 | EV-tilted agent on the exhaustive subset: option j of the full space-time product O_F played with probability proportional to exp(lambda EV_b0(j)), WW3_A1_DRAWS = 20 seeded draws per possession; truth = replicate b0 (true R = max EV_b0 - EV_b0(j)), estimate = R of the LCB reference (L_pair from b1..b50 relative to j). lambda = conditional-logit MLE of the played option over O_F on the pool (same set as the agent), point EV; it must have converged and be > 0, else the row is INCOMPLETE. Reported, not gating: bias mean(estimate - true R) with its CR2 interval (the reference is a lower bound, so negative by design) | CR2 lower bound of the slope of estimated on true R over the draws (clusters = matches) > 0 | yes |
| K2a'' | P_v2 (frozen map b0) at D_int vs succ | slope CI overlaps [0.9, 1.1] AND CITL CI contains 0 | yes |
| K2b | C7 at the chosen option | slope CI overlaps [0.9, 1.1] | yes |
| W4a | joint LR test of hold-stratum calibration (WHEN v2 form: quintile strata of release - reception, stratum intercepts and slopes on logit P vs pooled, 1000 outcome draws from the pooled recalibrated P) of P_v2 of the chosen option, the P inside EV, at every validation release with an outcome; the same test on C7 reported | p > 0.05 | yes |
| K3-edge | share of o*_CW on the edge of F minus the share of real D_int nodes on the edge | lower bound <= 0 | yes |
| K3-tail-space | for z in {lateness, offc}: share of o*_CW beyond the pool's real (1 - q) quantile of z at D_int, minus q; q = WW3_TAIL_Q = 0.05 | lower bound <= 0 for each | yes |
| K3-tail-hold | paired per possession: d = 1{PIT(hold of o*_F) < q} - 1{PIT(own real hold) < q}, hold = frame - reception frame, both PITs under the pool's real release holds (every planned pool possession), randomized inside ties with one shared position (d = 0 when o*_F is at the real release); q = WW3_TAIL_Q. Direction: o*_F must not release early after the reception (lower tail, where P and f are off their release frames) more often than the real releases of the same possessions. Upper tail reported only (vacuous: hold of o*_F <= real hold). No window-length bins: the real hold given the window length is degenerate | CR2 lower bound of mean d <= 0 | yes |
| K5 | D_int inside F | mean >= 0.95 and lower bound >= 0.90 (inherited, flagged) | yes |
| N-prune | pruned vs exhaustive Ref on the validation subset | LCB-argmax identical >= 0.95 AND mean abs dRef < 0.02 SD(R) | yes |
| N-B | B = 50 vs the first 25 replicates on the subset | the same rule | yes |
| N-lattice | coarse-to-fine vs every feasible node on the subset | the same rule | yes |
| N-frame | frame step vs every frame | passes by construction (every frame scored) | yes |
| NW / N1 | the validation subset re-scored (ww3_sens.py) with STEP3_V9_Q_NODES = 14 (vs 28; Mode 2 build included) / with WHERE_EPS_P x 0.5, at the frozen alpha* and delta with the exact pruning; per possession the LCB-argmax of O_F as (frame, option id) and R, against the main run | the N-prune rule | yes |
| W4b | a non-release frame is out of support when the f inputs of the played receiver there lie outside the pool's per-feature WHEN_SUPPORT_Q range at real releases; NaN inputs and missing (clone, receiver) rows count as out (the pool support is learned on complete rows); their count is reported. R_T recomputed without those frames, on the possessions whose reduced decomposition is provably exact under the pruning bound (share reported). One-sided: dropping options never raises a Ref, so the reduced R_T <= R_T per possession | mean reduced R_T >= CR2 lower bound of mean R_T (same possessions) | yes |

Author decision 2026-12-04: the six rows are implemented (branch feature/when-where-v3-verdict), not moved to 4c. A
verdict is still INCOMPLETE (never a silent pass) while any of its gating rows has missing inputs: no re-freeze
(K1b-A1, K3-tail-hold, W4b), an unfinished NW / N1 re-run, a batch without f inputs, or a lambda that did not
converge or is <= 0. The pool inputs (lambda, real holds, f support) are learned from the burned pool only and frozen
by `ww3_refreeze.py` after phase A (command_phaseB.md), which refuses unless the code diff since the phase A commit
touches no scoring file.

## 4c. Reported, not gating

- population means of R, R_C, R_W, R_T and the abstention share; coverage per match (planned, assembled, dropped);
- the time-first order and the Shapley split;
- R_X, the part of R carried by aims at earlier frames (cross term), as a share of R;
- the plain max (v1), the typical-player average and the plain (unpaired) LCB reference;
- the AKM hybrid lower bound and the median-unbiased estimate of Ref (design section 4). Pre-registered fallback:
  if alpha* is an edge root (edge_low / edge_high) or K-sel fails, the AKM hybrid lower bound replaces L_pair as the
  reference and the claims are re-tested once with it; no other fallback. Phase A triggered it; the exact rule
  (level, beta, projection constant) is section 4d, which replaces the settings first written here;
- information beyond v1.0 D: partial correlation and incremental reliability;
- alpha* LOMO roots over the 8 pool matches; alpha* sensitivity at its bootstrap 2.5 / 97.5 %;
- kernels lo / up on the 25 % subset; P_v2 vs C7; (match, period) intervals;
- W6 / K4 split-half reliability. These decide player-level claims only.

## 4d. AKM reference (amendment 2026-12-08; written after phase A, before any validation number)

Trigger. Phase A gave alpha* = 0.01 with status edge_high: the pool CITL of P_v2 at the LCB-selected option is
negative at every grid alpha (-0.132 at 0.50 ... -0.079 at 0.01); `frozen.json` has `akm_fallback = true`. The 4c
fallback therefore applies. design_lcb.md section 4 said such a swap "would need a new gate, not a swap after the
run": this section is that gate, fixed before phase B reads any validation match.

Pool diagnosis (2332 pool possessions, CR2, t(7); scripts in `$HOME/Desktop/z_repos/ww3_akm_check/`):
- CITL of P_v2 at the played option, all possessions: -0.030 [-0.042, -0.018]; C7 on the same rows +0.003
  [-0.010, +0.015]. P_v2 is optimistic in general, not only at selected options.
- Played receiver is the LCB-best: -0.082 [-0.123, -0.041]; it is not: -0.011 [-0.023, +0.000]. Inside the same
  P_v2 quintile the selected options are still worse: selection on model error the bootstrap does not see.
- Played receiver is the point-estimate argmax (the AKM winner): -0.124 [-0.181, -0.067].
- AKM corrects the selection of noisy estimates, not model misspecification (section 6). K-sel is therefore expected
  to fail under AKM as well. This is stated before the run.

Definition, per possession and per set S of the nested chains of section 2:
1. Gap g(o) = EV(o) - EV(chosen); estimate = point gap (b0); covariance = the covariance over b1..b50 of
   EV_b(o) - EV_b(chosen) on the scored options of S. The chosen option (gap 0, zero variance) is not a candidate.
2. Winner j = argmax of the point gap over S without the chosen option (ties: the first in the stored option order).
   If g(j) <= 0, Ref_AKM(S) = 0. If sigma_j = 0, the bound is g(j).
3. Level alpha_AKM = 0.05 (the 95 % level of every other interval of this gate; AKM needs no learned constant, and
   alpha* = 0.01 is a grid edge, not a calibrated value); beta = 0.1 alpha_AKM = 0.005.
4. Projection constant c = z(1 - beta / (2 K_S)), K_S = number of options of S except the chosen one that have a
   point gap (pruned options included). Bonferroni bounds the (1 - beta) quantile of max |xi_k| / sigma_k over any
   subset of S, so pruning cannot shrink it (pool emulation: the simulated constant on the pruned set fell from
   4.0-4.7 to 3.6-4.4, anti-conservative). The simulated constant (WW3_AKM_SIMS = 10 000 draws, zero-variance rows
   excluded) is reported, not used.
5. Hybrid lower bound of theta_j as Andrews, Kitagawa and McCloskey (2024): conditional bound at level
   (alpha_AKM - beta) / (1 - beta) on the truncation [max(lo, theta - c sigma_j), min(hi, theta + c sigma_j)], the
   truncation bounds from the scored options of S, then the maximum with the projection bound g(j) - c sigma_j.
6. Ref_AKM(S) = max(0, hybrid lower bound).
7. Monotone sets, one total for both orders. With A_S = Ref_AKM(S) from step 6: Ref(C) = A_C, Ref(C + W) =
   max(A_C, A_CW), Ref(C + T) = max(A_C, A_CT), Ref(O_F) = max(A_C, A_CW, A_CT, A_F) in both orders, so R is the same
   in both and R_C, R_W, R_T >= 0 (R = R_C + R_W + R_T and the Shapley split hold). Per set, the number of
   possessions where the maximum changed the value is reported. Limit: a maximum of up to 4 bounds can lose coverage
   (at most 4 alpha_AKM by the union bound).
8. Selected option o* of a set = the winner of the set whose bound attains Ref of that set (ties: the smallest set, in
   the order C, C + W, C + T, O_F); o* = the chosen option when that Ref is 0.
9. Rows whose truth is a replicate (K1b-A0, K1b-A1, the null of H_T / H_W): the estimate is ONE replicate, the first
   in stored order that is not the truth (for K1b-A1: truth b0, estimate b1), as the real rows use one draw (b0); the
   covariance is taken over the remaining replicates (neither truth nor estimate). The truth replicate never enters the
   estimate or the covariance.

Pruning. The winner of every set is scored: L_pair(o) <= gap(o) + delta, so the largest gap of S satisfies
g(j) + delta >= Ref(S) >= Ref of j's smallest set, and the bound of 2a keeps j (the O_F winner is also in round 1).
The truncation bounds use the scored options only; their exactness cannot be proved, and a missing constraint can
make the bound too high (anti-conservative). Pool emulation (24 exhaustive possessions, alpha 0.01, delta 0.0073): truncation bounds
identical in 22 / 22 (all options) and 18 / 18 (teammates). New gating row N-prune-AKM on the 33 validation subset
possessions, pruned vs exhaustive, every set of step 7: truncation bounds (lo, hi) equal within 1e-9 in >= 0.95 of
the (possession, set) pairs AND mean abs dRef_AKM < 0.02 SD(R), R from Ref_AKM. (The winner is identical by construction, so it is
not tested.)

Verdict with the AKM reference:
- Section 5 uses Ref_AKM. Every row of 4a and every row of 4b that depends on the reference is recomputed with it;
  the selected option o* of a level is as in step 8. K-sel uses the
  same events as 4b with that o*. N-B, N-lattice, NW / N1 and K1b-A0 / K1b-A1 use Ref_AKM in place of Ref.
- W4b: the reduced R_T uses the same rule. Dropping options can raise Ref_AKM (the winner can change), so the
  one-sided argument of 4b does not hold; the rule is unchanged and the number of possessions whose reduced Ref_AKM
  exceeds the full one is reported. Possessions whose reduced-set winner was not scored are excluded from W4b and
  counted.
- The projection constant grows with K_S (about 5.4 at 10^4 - 10^5 options), so the larger sets are penalised most
  and the L_pair MDEs of section 1 do not apply. Reported, not gating: the MDE of H_T / H_W under AKM from the
  validation variance.
- The L_pair verdict at alpha* = 0.01 is reported beside it, not gating. One re-test only; no other fallback.

Implementation. Verdict side only (`ww3_checks.py`, `ww3_verdict.py`, tests), inside the refreeze allowlist; phase B
scoring and `frozen.json` are unchanged. `lib/lcb.py` is not used for the constant: `akm_projection_c` divides by
1e-150 on a zero-variance row (constant about 1e135, the hybrid silently becomes the conditional bound). Written,
tested on burned matches and independently reviewed during phase B, before the verdict runs.
The verdict therefore runs on a later commit (the verdict commit) than the frozen one, under these rules, which the
AKM implementation adds to `ww3_verdict.py` with tests (refusal, not a silent pass):
- the diff from the frozen commit to the verdict commit touches only `pipeline/ww3_verdict.py`,
  `pipeline/lib/ww3_checks.py`, files under `tests/`, `*.md`, and new lines in `src/analytics_cup/params.py` that
  declare parameters named `WW3_AKM_*` (no existing value changed). `ww3_sens.py` and every scoring file stay as frozen;
- the working tree is clean and HEAD equals the verdict commit;
- before the first verdict run, the author reviews the verdict code and writes `$WORK/VERDICT_APPROVED.txt` with one
  line `verdict_commit=<sha>`; the verdict refuses without it or with another HEAD. One verdict commit; no re-run on
  another commit.
Phase B scoring still refuses any HEAD but the frozen commit.

## 4e. Scoring crash fix (amendment 2026-12-13; written during phase B, before any verdict number)

What happened. On 2026-12-11 phase B batch m1953632_b10 (stage point) crashed deterministically at clone 8_839~50693
with IndexError in GroupMax (`pipeline/step3v2_pass_success.py:847`). The played receiver stood off the pitch
(y = -35.8 m, touchline at 34 m); every fold ground node of its destination was truncated by `inside_only`, and
`where_options.v_destination` scored that single row alone, so `_predict4` built GroupMax on an empty array. The same
row scored together with any other row does not crash. Phase A, the pilot and every other phase B batch up to then did
not hit it. No outcome or model-vs-outcome quantity was read to find the cause (debug on the clone's inputs only,
scratch `$HOME/Desktop/z_repos/ww3_debug_8838/`).

Fix. Commit 606c239 (branch feature/when-where-v3-groupmax-fix, child of the frozen commit e817612) changes one line:
GroupMax accepts an empty input. Proof that no other number moves: for every non-empty input the new class gives
identical outputs and dtypes to the old one (test_groupmax, 200 random seeds incl. ties); for the empty case the
downstream values equal those the frozen code gives the same row when scored with other rows (100 numeric outputs equal
on the real clone; reduction test). Independent review: no blocking issue.

Procedure.
1. Phase B finishes every other batch on the frozen commit e817612.
2. `ww3_recommit.py` sets `frozen.json` commit to 606c239 and records `recommit_from` (old commit, old frozen sha256,
   changed files, reason); it refuses if the diff touches anything but that file and tests/ or changes any other key.
3. The author re-approves (new GATE_APPROVED.txt with the new frozen and GATE sha256).
4. Phase B resumes (RESUME=1) on 606c239 only for batches without results (m1953632_b10 and any other batch that hit the
   same crash); results already written are kept (unchanged by the proof above).
5. The verdict branch is rebased onto 606c239; the author writes a new VERDICT_APPROVED.txt; the verdict runs once.
6. Reported: the list of batches run on each commit.

Pre-existing limit found, not fixed (fixing it would change scoring after approval): when every node of one trajectory
of the played receiver's fold destination lies off the pitch, its expected destination is (0, 0), the pitch centre,
mixed with weight 1 - pi. It affects only receivers outside the touchline; phase A and phase B were scored with it. Its
frequency is reported.

## 4f. NW / N1 build crash fix (amendment 2026-12-13; before any verdict number)

What happened. On 2026-12-13 the NW sensitivity re-run (ww3_sens.py, 3 subset possessions per match) failed to build
match 1953632: `step2_option_set.py` receptions() raised KeyError 'rec_lag_frames'. per_match adds the rec_* and
x/y_trk_* columns only when some pass has a later possession of its receiver in the batch's events; the 3-possession
NW batch of 1953632 has none, so the columns were absent. The main phase B batches (about 70 possessions) always had
them; N1 would fail the same way on 1953632; the other 10 matches built. No outcome was read to find the cause
(scratch `$HOME/Desktop/z_repos/ww3_debug_nw/`).

Fix. Commit a048ba9 (child of 606c239) adds the missing rec columns as NaN after the concat. Proof: when the columns
exist (every main phase B build) the output is identical in columns, order, dtypes and values (test_step2_receptions);
the NaN rows equal what the old code gave such passes whenever another pass of the batch had a reception. The rec
columns never reach option scoring: they feed only the credibility filter (NaN rows kept) and diagnostics; P, V, f and
EV inputs are unchanged, and the dest stage is linked from the main run. Independent review: no blocking issue.

Procedure: as 4e (second recommit recorded in frozen.json 'recommits'; re-approval; NW and N1 re-run on a048ba9; the
verdict branch takes the fix; new VERDICT_APPROVED.txt). Main phase B results are not re-run (unchanged by the proof).

## 5. Verdict

- INCOMPLETE (both parts) if run_problems fires: a planned validation possession with neither a result nor a dropped
  record, a missing match plan, the approval marker not matching, or, for phase B scoring, the code HEAD different from
  the frozen commit (the phase B runner refuses before any validation read in the last two cases). The verdict runs
  on the verdict commit of section 4d and refuses unless its rules hold.
- INCOMPLETE (that part) if one of its gating rows is not computed.
- WHEN GO: H_T, K1*-T and W2 rejected under Holm (computed over the full family of 5), and K-sel, K1b-A0, K1b-A1,
  K2b, W4a, K3-tail-hold, N-prune, N-prune-AKM, N-B, N-frame, NW and W4b pass (reference: section 4d).
- WHERE GO: H_W and K1*-W rejected under Holm, and K-sel, K1b-A0, K1b-A1, K2a'', K2b, K3-edge, K3-tail-space, K5,
  N-prune, N-prune-AKM, N-B, N-lattice and N1 pass (reference: section 4d).
- Joint claim (the R decomposition as one metric): both GO.
- NO-GO on either: that part is reported as illustrative only (GATE.md section 7), with the failing rows as the
  reason.

## 5b. Pilot A0 (burned 1874553, done 2026-12-04)

Fold 4, b0 + b1..b20. Measured: identity ok (C7 max rel |d par| 0.0023, f and V gaps 0); 48 of 50 possessions kept;
15.6 frames and 5441 refine candidates per possession; 3.7 s per frame (57.7 s point time per possession); 9.76 ms
per option-replicate; peak 1.7-2.7 GB per process; refits about 300 s each, 1.38 GB; N-lattice argmax 5 / 5,
|d Ref| 0.0004 SD; frame step k = 2 rejected (0.917); N-prune (leave one possession out) same = 1.0 at every alpha;
share scored after pruning 3.7 % (alpha 0.05), 4.8 % (0.10), 7.4 % (0.25), 14 % (0.50).

## 5c. Frozen before any validation number

Phase A writes `$WORK/frozen.json`; it records:

1. alpha* (CITL root on the pool, status, LOMO roots in learned.json) and delta = delta_at(alpha*), with the full
   delta grid and its held-out N-prune shares;
2. the code commit (the phase B runner refuses another HEAD) and every WW3_* parameter value: B = 50, seeds, alpha grid,
   WW3_SUBSET_N = 3, WW3_ROUND1_SHARE = 0.02, WW3_TIME_K = 4, WW3_FRAME_STEP = 1, WW3_COARSE_STEP = 2,
   WW3_TAIL_Q = 0.05, WW3_HOLM_FWER = 0.05, AKM settings, pool and validation lists;
3. sha256 of every P_v2 map b0..b50 (frozen map + support box + spec) and of every replicate bundle file
   (bundles/f0..f4/b0..b50);
4. R_max and q_late per validation match (WHERE v1 realised files of the pool only);
5. frame step 1 and the coarse-to-fine lattice.

Approval = the author writes `$WORK/GATE_APPROVED.txt` with two lines, `frozen_sha256=<sha256 of frozen.json>` and
`gate_sha256=<sha256 of this file>` (the phase A runner prints both). Any later edit of either file blocks phase B.

## 6. Limits stated with every number

- There is no ground truth at never-chosen points or frames. The method only abstains there, through wide bootstrap
  intervals.
- The bootstrap captures estimation variance within the v1.0 model class over 16 training matches. It does not capture
  misspecification or model selection.
- alpha is calibrated on the P part only; V is not testable at selected options that were not played.
- The metric is conditional on a pass (no hold value).
- W5 cannot be re-tested (no pose match is left).
- In WHEN v2, W4a failed on its own 4 matches.
- Possessions the v1.0 option builder drops are missing, not random; their share is reported.

## 7. Author decisions

2026-12-03:

1. Paired form primary; plain LCB reported.
2. AKM hybrid: pre-registered fallback (section 4c).
3. B = 50, each process < 4 GB.
4. Full space-time product primary; E1 and the expand-subset rule dropped; frame step only by the NW check.
5. Separate WHEN GO and WHERE GO inside one Holm family.

2026-12-04:

6. Option B: all executed-pass possessions of the 11 validation matches, no sampling (power note above).
7. B = 50 replicates, WW3_WORKERS = 10 parallel processes (14 cores, 36 GB), each < 4 GB.
8. Pool = 8 burned matches x 300 seeded possessions for alpha / delta learning.
9. Every frame (pilot A0 rejected k = 2).
10. The six rows K1b-A1, W4a, W4b, K3-tail-hold, NW and N1 are implemented with the definitions of 4b (reviewed):
    K3-tail-hold paired with the possession's own real hold; K1b-A1 gating on discrimination (slope), bias reported;
    W4b on exact possessions, one-sided; W4a on P_v2, C7 reported.

2026-12-08:

11. Option A: the AKM fallback of 4c is applied as section 4d, at alpha_AKM = 0.05 with the Bonferroni projection
    constant; computed at verdict time from the phase B outputs, phase B launched before the AKM code is written.
12. GATE 4c rules over design_lcb.md section 4 (automatic fallback); this draft is the new gate that section asked for.
13. Monotone chains by running maximum; W4b reported without the one-sided guarantee.
14. Phase B runs with 6 parallel processes (NW=6), not WW3_WORKERS = 10: the machine panicked with 10 on 2026-12-05
    (memory and swap). The worker count changes no number.
15. 2026-12-13: section 4e (GroupMax empty-input crash fix 606c239, recommitted frozen.json, failed batches re-run).
16. 2026-12-13: section 4f (step2 missing rec columns in the NW / N1 subset build, a048ba9, second recommit).

Open for this approval: K1*-W P(chosen) definition (4a); WW3_SUBSET_N = 3 (cost: one
exhaustive possession costs about 35-44 min CPU, 33 in phase B) is the sample of N-prune, N-B, N-lattice, K1b-A0 and
the H_T / H_W null.
