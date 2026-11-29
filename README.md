# The Pass You Didn't Make

*Did the player on the ball pick the right pass out of all he could have made?*

![Figure 1](outputs/figures/fig1_case.png)

*Figure 1. The pass where ignoring turn time costs most (pre-set rule): #10's P falls 0.62→0.42 (EV 0.067→0.049); best becomes #22 (EV 0.067).*

## Question

Pass models usually grade the pass that was made. We grade the **choice**. At every open-play pass we
rebuild the pass to each of his ten teammates, estimate how likely each is to arrive
and what it is worth, and compare the chosen option with his alternatives. The
headline is the passer's decision. Off-ball support (the options his teammates
offered) is context.

## Data

SkillCorner open data, A-League 2024/25 ([github.com/SkillCorner/opendata](https://github.com/SkillCorner/opendata),
commit `4340d27`): broadcast tracking (10 fps, extrapolated positions for off-screen players), dynamic events and
phases for 20 matches, plus SkillCorner x PySport body pose for 2 of them
([SkillCorner/opendata-bodypose](https://huggingface.co/datasets/SkillCorner/opendata-bodypose), revision `a62e1ec`).
After excluding set pieces, offside targets and restarts there are 15 572 open-play passes. SkillCorner's xPass and
EPV are inputs and benchmarks, never our output.

## Method

**1. Physical P(success).** For each option, a ball-flight and player-arrival simulation (ground and lofted passes,
interception along the path) with learned factors and calibration. Out-of-match AUC 0.905, equal to
SkillCorner's xPass. The passer's pose-learned turn time delays every option that needs him to turn. It
leaves out-of-match fit unchanged (Δ log-loss −0.0007 [−0.0017; 0.0006]) but changes the best option in 9.2 % of
passes; it is in the final model.

**2. V(s).** A state-value model distilled from SkillCorner's EPV, queried in hypothetical states: players advanced to
the ball's arrival with the same physics. Losing the ball is worth the opponent's V in the same state. Valuing the
loss at the interception point was tested and rejected (MAE gap 0.0010 [0.0008; 0.0012], 1 567 failed passes).

**3. EV.** EV = P(success)·V(success) + (1 − P(success))·V(loss), with the probability that the pass can be executed
at all.

**4. Decision score.** D = EV of the chosen option minus the EV a typical player would get on average in the
same situation (each option's EV weighted by a learned choice model, out of fold), with the turn-time P(success).
D credits risk; whether outcomes support that premium is undetermined (Limitations).
Two companions: **O5**, the same score against passes of equal success probability
(risk-neutral; player-level Spearman with D 0.97) and **risk taking**, shown beside
the score and never folded into it.

**5. Team priorities.** Each option has a profile (progression, receiver pressure). A coach weights them
and gets the best pass under those priorities and its EV cost. Typical weights learned from all teams
(`outputs/typical_priorities.csv`) change the best pass in 30 % of passes; per-team weights failed a pre-registered
recoverability test.

## Related work

D itself was introduced by Bajons & Harringer (2026); un-xPass (Robberechts et al. 2023) already compared a pass with typical passes. Cup 1.0 entries score options from SkillCorner xPass and xThreat with hand-set (Ben Mrad; Abiyev) or rank-based weights (Carbinatto); Inghilterra (2026) traces option playability before release; Bekkers (2026) maps gaze from pose. New: physics P with pose-learned turn time, pre-registered validation, option profiles and coach priorities with their EV cost.

## Validation

A decision is separated from **execution** (real outcome minus the chosen option's EV) and from **support**. Every test was **pre-registered**
(`outputs/step5_gate.md`):
- a **synthetic battery**: agents with known skill and risk taste, to check that the score recovers skill,
  not risk appetite; adding the turn time leaves D's risk bias unchanged (paired difference −0.010 [−0.080; 0.044]);
- **reliability**: split-half (first vs second period) reliability of the player score is 0.55 [0.45; 0.70]
  (111 passers), not distinguishable from D without the turn time (difference −0.03 [−0.07; 0.00]);
- a **blind review** of 24 tracking animations where D and O5 disagreed. O5 got 11 votes and D 6 (sign test
  p = 0.166). Power was 0.23 and the material mixed decision with execution: "not confirmed", not
  "no difference".

## Player profiles

![Figure 2](outputs/figures/fig2_profiles.png)

*Figure 2. F. De Vries and S. Souprayen (most-passing eligible players of two teams). Dot = estimate, bar = 95 % interval, grey = all profiled passers.*

Every value has a 95 % interval over matches (cluster-robust t: with 2–7 matches per player a match bootstrap covered
only 51–88 % in simulation) and a percentile-rank interval. Passers with at least 21 passes in each half and 2 matches
are profiled (100 players). Twenty matches separate few players: 18 of 100 have an interval that excludes the
population mean, and the median rank interval spans 76 % of the table.

## Limitations

- **Risk premium.** The EPV test is not powered (MDE80 0.0011 vs model premium 0.0006) and the shot-based tests
  are inconclusive.
- **No per-player predictive validity.** Real pass value has too little reliable per-player variance in 20
  matches; validity rests on the synthetic battery and blind review.
- **Perception covers 2 matches.** With head pose, the chosen option was in the passer's ±60° view in 93.9 % of
  1 433 passes, other options in 72.4 %. A proof of concept, not a profile.
- **Execution has no per-player signal** (split-half reliability fails): shown, not ranked.
- **Extrapolated positions.** SkillCorner extrapolates off-screen players with unknown accuracy; no
  sensitivity was run.
- **Ball-track faults.** 139 of 15 572 passes (0.89 %) have a ball path turning with no player within 5 m: flagged,
  not filtered; excluding them changes no result.
- **Pressed receivers.** V, like SkillCorner's EPV, over-values passes to pressed receivers (−0.005 [−0.008; −0.002]);
  accepted, shown in the profile.

## Reproduce

Python 3.11 (3.11.15 tested). `data/download.py` fetches the pinned data (not redistributed, `data/README.md`).

```
uv venv --python 3.11 .venv && uv pip install -e ".[test]"
.venv/bin/python data/download.py      # pinned data, .env
.venv/bin/python -m pytest tests
.venv/bin/python run_all.py --fast     # 4 matches
.venv/bin/python run_all.py            # final chain, ~3.5 h on a laptop, OMP_NUM_THREADS=3
```
`--fast` (~22 min on a laptop) only proves the code runs, not results. API: `docs/api.md`.
Constants: `src/analytics_cup/params.py`. Licence: MIT (code); cite SkillCorner for the data.
