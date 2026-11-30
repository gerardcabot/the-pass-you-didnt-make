# The Pass You Didn't Make

*Did the player on the ball pick the right pass out of all he could have made?*

![Figure 1](outputs/figures/fig1_case.png)

*Figure 1. The pass where ignoring turn time costs most (rule in `docs/notes/fig1_selection_rule.md`): #10's P falls 0.62→0.42 (EV 0.067→0.049); best becomes #22 (EV 0.067).*

## Question

Pass models grade the pass that was made; we grade the **choice**. At every open-play pass we rebuild the pass to
each of his ten teammates, estimate how likely each is to arrive and what it is worth, and compare the chosen option
with the alternatives. Off-ball support (the options teammates offered) is context.

## Data

SkillCorner open data, A-League 2024/25 ([github.com/SkillCorner/opendata](https://github.com/SkillCorner/opendata),
commit `4340d27`): broadcast tracking (10 fps, off-screen players extrapolated), dynamic events and phases for 20
matches, plus body pose for 2 of them
([SkillCorner/opendata-bodypose](https://huggingface.co/datasets/SkillCorner/opendata-bodypose), revision `a62e1ec`).
Without set pieces, offside targets and restarts: 15 572 open-play passes. SkillCorner's xPass and EPV (expected
possession value) are inputs and benchmarks, never our output.

## Method

**1. Physical P(success).** A ball-flight and player-arrival simulation per option with learned factors and
calibration. Out-of-match AUC 0.905 on the 14 730 passes SkillCorner's xPass scores, equal to xPass (0.905); 0.901 on
all passes. The passer's pose-learned turn time delays options that need him to turn: out-of-match fit unchanged (Δ
log-loss −0.0007 [−0.0017; 0.0006]), best option changed in 9.2 % of passes.

**2. State value V(s).** The value of game state s, distilled from SkillCorner's EPV and queried in hypothetical
states (players advanced to the ball's arrival). A lost ball is worth the opponent's V in the same state; valuing it
at the interception point was rejected (MAE gap 0.0010 [0.0008; 0.0012], 1 567 failed passes).

**3. Expected value (EV).** EV = f·[P·V(success) + (1 − P)·V(loss)] + (1 − f)·V(not executed), f = probability
the pass can be executed.

**4. Decision score.** D = EV of the chosen option minus the average EV a typical player would get in the same
situation (options weighted by a learned choice model, out of fold). D credits risk; whether outcomes support that
premium is undetermined. Shown beside it: a **risk-neutral score** (the same against passes of equal success
probability; player-level Spearman with D 0.97) and **risk taking**.

**5. Team priorities.** Each option has a profile (progression, receiver pressure). A coach weights them and gets
the best pass under those priorities and its EV cost. Typical weights learned from all teams
(`outputs/typical_priorities.csv`) change the best pass in 30 % of passes (in sample). Progression weights differ
between teams (spread and out-of-match tests pass) but their intervals failed the pre-registered coverage condition,
so this is exploratory; EV and receiver pressure show no team spread.

## Related work

D is from Bajons & Harringer (2026); un-xPass (2023) compared passes with typical ones; other entries in
`docs/README_sources.md`. New: physics P with turn time, option profiles, coach priorities with an EV cost.

## Validation

Decision is separated from **execution** (outcome minus the chosen option's EV) and **support**. Tests were
pre-registered, amendments documented (`outputs/step5_gate.md`). Chosen after results: adopting turn time, D over
the risk-neutral score as headline, receiver pressure in the choice model, and requiring the ball inside the pitch
for a ball-track fault.
- **Synthetic battery** (agents with known skill and risk taste): turn time leaves D's risk bias unchanged (paired
  difference −0.010 [−0.080; 0.044]).
- **Reliability**: split-half (first vs second period) 0.55 [0.45; 0.70] (111 passers), not distinguishable from D
  without turn time (difference −0.03 [−0.07; 0.00]).
- **Blind review** of 24 animations where D and the risk-neutral score disagreed: the author preferred the latter in
  11, D in 6 (sign test p = 0.166). Power 0.23, and the material mixed decision with execution: "not confirmed",
  not "no difference".

## Player profiles

![Figure 2](outputs/figures/fig2_profiles.png)

*Figure 2. F. De Vries and S. Souprayen (two teams' most-passing eligible players). Dot = estimate, bar = 95 % interval, grey = all profiled passers, dotted = population median.*

Every value has a 95 % interval over matches (cluster-robust t; a match bootstrap covered only 51–88 % in
simulation) and a percentile-rank interval. Profiled: 100 passers with 2+ matches and 21+ passes per half. Twenty
matches separate few players: 18 of 100 intervals exclude the population mean, about 5 are expected by chance and
none survives a Benjamini–Hochberg correction; the median rank interval spans 76 % of the table.

## Limitations

- **Risk premium.** The EPV test is not powered (minimum effect detectable with 80 % power 0.0011 vs model premium
  0.0006); shot-based tests are inconclusive.
- **No per-player predictive validity.** Real pass value has too little reliable per-player variance in 20 matches.
- **Perception, 2 matches.** With head pose, the chosen option was in the passer's ±60° view in 93.9 % of 1 433
  passes, other options in 72.4 %: a proof of concept.
- **Execution** has no per-player signal (reliability fails): shown, not ranked.
- **Tracking.** Off-screen extrapolation has unknown accuracy (no sensitivity run) and positions are smoothed
  non-causally; with player states taken 0.4 s earlier, D correlates 0.992 with the headline (2 pose matches).
- **Ball-track faults.** 139 passes (0.89 %) have a ball path turning with no player within 5 m: flagged, not
  filtered; excluding them changes no result.
- **Pressed receivers.** V over-values passes to pressed receivers (−0.005 [−0.008; −0.003]);
  accepted, shown in the profile.

## Reproduce

Python 3.11.15. `data/download.py` fetches the pinned data (not redistributed, `data/README.md`).

```
uv venv --python 3.11 .venv && uv pip install -e ".[test]"
.venv/bin/python data/download.py
.venv/bin/python -m pytest tests
.venv/bin/python run_all.py --fast     # 4 matches
.venv/bin/python run_all.py            # ~3.5 h, OMP_NUM_THREADS=3
```
`--fast` only proves the code runs. API: `docs/api.md`. Constants: `src/analytics_cup/params.py`. Licence: MIT
(code); cite SkillCorner for the data.
