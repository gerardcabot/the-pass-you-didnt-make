# The Pass You Didn't Make

*Did the player on the ball pick the right pass out of all he could have made?*

![Figure 1](outputs/figures/fig1_case.png)

*Figure 1. Best by EV ★ #6 (EV 0.107), also for normal player and coach's progress; coach's free receiver picks goalkeeper #40 (EV cost 0.125).*

## Question

Pass models grade the pass made; we grade the **choice**. At every open-play pass we rebuild the pass to
each of ten teammates, estimate its chance of arriving and worth, and compare the chosen
one with them.

## Data

SkillCorner open data, A-League 2024/25 ([github.com/SkillCorner/opendata](https://github.com/SkillCorner/opendata),
commit `4340d27`): broadcast tracking (10 fps, off-screen players extrapolated), dynamic events and phases for 20
matches, plus body pose for 2 of them
([SkillCorner/opendata-bodypose](https://huggingface.co/datasets/SkillCorner/opendata-bodypose), revision `a62e1ec`).
Without set pieces, offside targets and restarts: 15 572 open-play passes. SkillCorner's xPass and EPV (expected
possession value) are inputs and benchmarks.

## Method

**1. Physical P(success).** Ball-flight and player-arrival simulation per option, with learned, calibrated factors.
Out-of-match AUC 0.905 on the 14 730 passes SkillCorner's xPass scores, equal to xPass, with per-pass log-loss and
Brier indistinguishable from it (Δ −0.0003 [−0.0042; 0.0039], −0.0011 [−0.0024; 0.0003]); 0.901 on all passes.
The passer's turn time delays options that need him to turn: out-of-match fit unchanged (Δ log-loss
−0.0007 [−0.0018; 0.0006]), best option changed in 9.2 % of passes.

**2. State value V(s).** Value of game state s, distilled from SkillCorner's EPV and queried in hypothetical
states (players advanced to the ball's arrival). A lost ball is worth the opponent's V in the same state; valuing it
at the interception point was rejected (MAE gap 0.0010 [0.0008; 0.0012], 1 567 failed passes).

**3. Expected value (EV).** EV = f·[P·V(success) + (1 − P)·V(loss)] + (1 − f)·V(not executed), f = probability
of execution.

**4. Decision score.** D = EV of the chosen option minus the average EV a typical player would get in the same
situation (options weighted by a learned choice model, out of fold). D credits risk (in the synthetic battery it
tracks risk appetite: bias 0.59 [0.38; 0.98], placebo 0.16); whether outcomes support that premium is undetermined.
Also a **risk-neutral score** (against equally likely passes; Spearman with D 0.98) and **risk taking**.

**5. Normal player vs coach.** *Normal player* (descriptive): an average passer's likeliest pass (D's
reference): differs from the best by EV in 88 %, played in 50 % (best by EV: 15 %). *Coach* (prescriptive, no
EV): maximal P × metres gained (*progress*) or P × space at reception (*free receiver*). *Progress* changes the best
in 50 % (EV cost 0.003), followed in 12.7 % [11.5; 13.8]; *free receiver* favours back passes (−26 m), followed
in 5.5 % [4.6; 6.5] (`outputs/priority_presets_summary.csv`).

## Related work

D is from Bajons & Harringer (2026); un-xPass (2023) compared with typical passes; more in
`docs/README_sources.md`. New: physics P with turn time, option profiles, coach priorities with an EV cost.

## Validation

Decision is separated from **execution** (outcome minus the chosen option's EV) and **support** (options teammates offered). Tests were
pre-registered; amendments in `outputs/step5_gate.md`. Chosen after results: turn time, D as headline, receiver
pressure in the choice model, the ball-fault rule.
- **Synthetic battery** (agents with known skill and risk taste): turn time leaves D's risk bias unchanged
  (−0.010 [−0.079; 0.044]).
- **Reliability**: split-half by period 0.55 [0.45; 0.70] (111 passers), indistinguishable from D
  without turn time (−0.03 [−0.07; 0.00]).
- **Blind review** of 24 animations where D and the risk-neutral score disagreed: the author preferred the latter in
  11, D in 6 (sign test p = 0.166). Power 0.23: not confirmed, not refuted.

## Player profiles

![Figure 2](outputs/figures/fig2_profiles.png)

*Figure 2. F. De Vries and S. Souprayen (two teams' most-passing eligible players). Dot = estimate, bar = 95 % interval, grey = all passers, dotted = population median.*

Every value has a 95 % interval over matches (cluster-robust t) and a rank interval. Profiled: 100 passers with 2+ matches and 21+ passes per half. In
20 matches 18 of 100 intervals exclude the population mean (about 5 expected by chance);
none survives Benjamini–Hochberg; the median rank interval spans 76 % of the table.

## Limitations

- **Pose for 2 of 20 matches.** In the other 18 (13 834 passes) orientation is predicted from movement by a model
  trained on those 2 (out-of-match error 16.9° median); turn time, P, best-option changes and D depend on it.
- **Risk premium.** The EPV test is underpowered (80 % power detects 0.0011; model premium
  0.0006); shot-based tests are inconclusive.
- **No per-player predictive validity.** Real pass value has too little reliable per-player variance in 20 matches;
  execution has none (reliability fails); shown, not ranked.
- **Perception, 2 matches.** The chosen option was in the passer's ±60° head-pose view in 93.9 % of 1 433
  passes, others in 72.4 %: proof of concept.
- **Tracking.** Off-screen extrapolation has unknown accuracy; positions are smoothed
  non-causally; with player states taken 0.4 s earlier, D correlates 0.992 with the headline (2 pose matches).
- **Ball-track faults.** 139 passes (0.89 %) have a ball path turning with no player within 5 m; excluding them
  changes nothing.
- **Pressed receivers.** V over-values passes to pressed receivers (−0.005 [−0.008; −0.003]);
  accepted. Where P and xPass disagree most, completion lies between them both ways (selection effect);
  P stays calibrated across pressure.

## Reproduce

`data/download.py` fetches pinned data (not redistributed, `data/README.md`).

```
uv venv --python 3.11 .venv && uv pip install -e ".[test]"
.venv/bin/python data/download.py
.venv/bin/python -m pytest tests
.venv/bin/python run_all.py --fast     # 4 matches
.venv/bin/python run_all.py            # ~4 h, OMP_NUM_THREADS=3
```
`--fast` only proves the code runs. The API (`docs/api.md`) scores new matches and reproduces the run on all 20 held-out
matches to 4.4e-16 (`outputs/mode2_holdout_summary.csv`). Constants: `src/analytics_cup/params.py`.
Licence: MIT; data: cite SkillCorner.
