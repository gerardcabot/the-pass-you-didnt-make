# The Pass You Didn't Make

*Did the player on the ball pick the right pass among all the passes available?*

Video (3 min): [youtu.be/T1Arj7kcxyA](https://youtu.be/T1Arj7kcxyA). Code: [github.com/gerardcabot/the-pass-you-didnt-make](https://github.com/gerardcabot/the-pass-you-didnt-make).

![Figure 1](outputs/figures/fig1_case.png)

*Figure 1. An example I chose. Each arrow is a possible pass, coloured by expected value (EV). The best by EV goes to #19 (0.100), also best for a coach who wants progress. An average passer would most likely play to #77. The pass played, to #32, is best for a coach who wants a free receiver, at an EV cost of 0.063.*

## Question

Pass models grade the pass made. I wanted to grade the choice, so at every open-play pass I rebuild the pass to each teammate, estimate its chance of arriving and its worth, and compare the chosen pass with them.

## Data

I only use SkillCorner open data, A-League 2024/25: tracking at 10 fps, dynamic events and phases for 20 matches ([SkillCorner/opendata](https://github.com/SkillCorner/opendata), commit `4340d27`), and body pose for 2 of them ([SkillCorner/opendata-bodypose](https://huggingface.co/datasets/SkillCorner/opendata-bodypose), revision `a62e1ec`). Off-camera positions are SkillCorner estimates. The data come from SkillCorner's public GitHub and Hugging Face at these pinned versions, are checked with SHA-256 and are never stored in this repository. The full chain reads them many times, so I download them once. Without set pieces, offside targets and restarts, there are 15 572 open-play passes. SkillCorner's xPass and EPV (expected possession value) are inputs and benchmarks.

## Method

First, I need the chance that each pass arrives, P. I simulate the ball flight and how fast each player reaches it, then learn and calibrate it. Out of match, its AUC is 0.905 on the 14 730 passes xPass scores, equal to xPass. I add the passer's turn time, because a pass that needs a turn takes longer. The fit does not change, but the best option changes in 9.2 % of passes.

Second, I need each outcome's worth. I distil EPV into a state value V that I can query in hypothetical states, with players moved to the ball's arrival. A lost ball is worth the opponent's V in the same state.

Each option's expected value is then EV = f·[P·V(success) + (1 − P)·V(loss)] + (1 − f)·V(not executed), where f is the probability the pass is executed.

The decision score D is the EV of the chosen option minus the average EV a typical player would get, with options weighted by a choice model learned out of fold. Synthetic players with known skill and risk taste show that D also rewards risk (bias 0.59 [0.38; 0.98], placebo 0.16). I can't tell whether real outcomes justify that premium, so I also report a risk-neutral score.

The best pass also depends on what the team wants. The normal player is the pass an average passer would most likely make: it differs from the best by EV in 88 % of passes and is played in 50 %. A coach wants the most expected ground (progress) or reception space (free receiver), without losing EV against the normal player. These priorities change the best pass in 38 % and 75 % of passes, at an EV cost of 0.002 and 0.008.

D comes from Bajons & Harringer (2026). What I add is the physical P with turn time and coach priorities with their EV cost.

## Validation

I wrote the tests before seeing results; amendments, and the choices made after results, are in `outputs/step5_gate.md`. Splitting each passer's matches by period, the two halves correlate 0.55 [0.45; 0.70] (111 passers).

I also tested which receiver, where and when to pass, against a confidence bound with an AKM winner's-curse correction. I added that correction after a pool-only run, before any validation number. I ran it once, on 11 validation matches. All five claims passed Holm, yet WHEN and WHERE are NO-GO: the recalibrated success model is overconfident on the passes it recommends, 25 and 50 bootstrap replicates disagree, and results move with technical settings (`docs/when_where/verdict.md`). It stays illustrative.

## Player profiles

![Figure 2](outputs/figures/fig2_profiles.png)

*Figure 2. Decision score D of the 100 profiled passers, sorted, with 95 % cluster-robust intervals. Dashed line: population mean; in blue, the 18 intervals that exclude it. I circled F. De Vries and S. Souprayen, the most-passing eligible players of two teams.*

I profile the 100 passers with 2+ matches and 21+ passes per half. 18 intervals exclude the mean, about 5 would by chance, and none survives Benjamini–Hochberg. Twenty matches are not enough to rank players, so I show intervals and never a ranking.

## Limitations

Pose exists for 2 of 20 matches. In the other 18 I predict orientation from movement (median error 16.9°), and turn time, P and D depend on it. The risk premium test is underpowered: with 80 % power it detects 0.0011, and the model premium is 0.0006. Off-camera estimates have unknown accuracy.

## Reproduce

`data/download.py` fetches pinned data (not redistributed, `data/README.md`).

```
uv venv --python 3.11 .venv && uv pip install -e ".[test]"
.venv/bin/python data/download.py
.venv/bin/python -m pytest tests
.venv/bin/python run_all.py --fast     # 4 matches
.venv/bin/python run_all.py            # ~4 h, OMP_NUM_THREADS=3
```
`--fast` only proves the code runs. The API (`docs/api.md`) scores new matches and reproduces the run on all 20
matches to 4.4e-16 (`outputs/mode2_holdout_summary.csv`). Constants: `src/analytics_cup/params.py`.
Licence: MIT; data: cite SkillCorner. I use numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib and mplsoccer (BSD, MIT and the matplotlib licence); pyproject.toml pins every dependency.
