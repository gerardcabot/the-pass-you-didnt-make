# Calling the API

Two modes, same option table (columns below):

- **Mode 1, passes of the run**: `evaluate_pass`, `evaluate_possession` and `plot_pass` read the cached outputs of a
  finished `run_all.py`; they fit nothing.
- **Mode 2, matches outside the run**: `evaluate_new_match` builds every pass of a raw SkillCorner match folder with the
  chain's per-match code and predicts it with the run's model bundle (stage `bundle`); it fits nothing either.

Run them from the repository root with the project environment (`.venv/bin/python`). Mode 2 needs the source checkout
(the per-match code lives in `pipeline/`), not the installed package alone.

## Mode 1: passes of the run

| After | `outputs` | `opendata` | Passes covered |
|---|---|---|---|
| `run_all.py` (final chain) | omit (`OUTPUT_DIR` of `.env`, default `outputs/`) | omit (`OPENDATA_DIR` of `.env`) | the 15 572 open-play passes of the 20 matches |
| `run_all.py --fast` (~20 min on a laptop) | `"outputs/fast"` | `"outputs/fast/opendata"` | the passes of the 4 `FAST_MATCHES` (1874553, 1886347, 1925299, 1996435) |

`--fast` only proves that the code runs: its numbers are not results. Any other event raises `ValueError`; cached files
that come from different runs raise `RuntimeError`.

```python
from analytics_cup import evaluate_possession, plot_pass
out, od = "outputs/fast", "outputs/fast/opendata"
t = evaluate_possession(1886347, event_id="8_3", priorities="typical", outputs=out, opendata=od)
print(t[t["chosen"] | t["is_best_priority"]][["pass_number", "receiver_name", "chosen", "ev", "priority_score", "ev_cost"]])
ax = plot_pass(1886347, "8_3", table=t, outputs=out, opendata=od)
ax.figure.savefig("pass.png", dpi=150, bbox_inches="tight")
```

After a full run drop `outputs=` and `opendata=`.

- `evaluate_pass(match_id, event_id=None, *, frame=None, priorities="ev", outputs=None, opendata=None)`: the ten options
  of one pass, given its dynamic-event id or a tracking frame inside it.
- `evaluate_possession(match_id, possession=None, *, event_id=None, frame=None, priorities="ev", outputs=None,
  opendata=None)`: every evaluated pass of one possession, in play order. Give exactly one of the possession number,
  the id of any player possession in it, or a frame. Adds `possession_id` and `pass_number`.
- `plot_pass(match_id, event_id, *, table=None, priorities="ev", outputs=None, opendata=None, zoom=True, ax=None)`:
  pitch at the decision frame, every option coloured by EV, the chosen pass highlighted, a star on the best option under
  the priorities, a ring per reception point (radius = distance to the nearest defender). Pass the `table` you already
  have (built from the same `outputs`) to draw its priority columns.

Names and shirt numbers come from `opendata`; without it the name columns are missing and `evaluate_possession` cannot
group passes.

## Animating a pass

`animate_pass(match_id, event_id, *, priorities=("ev", "typical", "progress", "free_receiver"), seconds_before=None,
seconds_after=None, outputs=None, opendata=None, path=None, fps=None, coach=True, gif=False, table=None, bundle=None,
match_dir=None) -> Path` writes a 1080p MP4 (and, with `gif=True`, a GIF next to it) and returns its path:

- the real play: the tracking from `seconds_before` the decision frame (default `ANIM_SECONDS_BEFORE` = 4 s), a pause on
  it, then `seconds_after` of play (default `ANIM_SECONDS_AFTER` = 3 s), the ball travelling to the real receiver;
- the coach view, inside the pause: every option with its P and EV (arrows coloured by EV, a table best EV first), then
  a star on the best option of each priority in turn, captioned `<name> → pass to #N, EV cost X` with the names
  "highest EV", "normal player", "coach: progress" and "coach: free receiver" (`ANIM_PRIORITY_LABELS`).

`coach=False` gives the real play alone. Every number is read from `evaluate_pass` under each priority; nothing is
recomputed. Durations, frame rate and layout are the `ANIM_*` params (`params.py`); the video has
`animation_plan(...)` frames (same arguments, one row per frame: stage, tracking frame, star position, caption), which
is what the video is drawn from. Tracking is read from `<opendata>/matches/<id>/`.

```python
from analytics_cup import animate_pass
out, od = "outputs/fast", "outputs/fast/opendata"
animate_pass(1996435, "8_337", outputs=out, opendata=od, path="pass_coach.mp4", gif=True)
animate_pass(1996435, "8_337", outputs=out, opendata=od, path="pass_play.mp4", coach=False)
```

Mode 2 works too, without rebuilding the match: pass the `evaluate_new_match` table (any priorities), its bundle and
the raw match folder; each priority is applied with `analytics_cup.newmatch.apply_priorities`, which gives the priority
columns `evaluate_new_match` would return.

```python
animate_pass(1899585, "8_414", table=t, bundle=b, match_dir=OPENDATA_DIR / "matches" / "1899585", path="new.mp4")
```

## Mode 2: matches outside the run

Design, adoption rule and status: `docs/notes/api_mode2.md`. The chain ends with the stage `bundle`
(`pipeline/model_bundle.py`), which writes `<OUTPUT_DIR>/cache/model_bundle/`: every fitted artefact that a match
outside the run needs (C7 records, turn-time refits, T(a), orientation, motion and value models, the f and pi fold
models), the run-level files the per-match feature code reads, the frozen step-3 context (with the trajectory cut), the
learned `typical` weights and a SHA-256 manifest. `evaluate_new_match(match_dir, bundle, *, workdir=None,
priorities="ev")` takes a raw match folder in the open-data format (`<id>_match.json`,
`<id>_tracking_extrapolated.jsonl`, `<id>_dynamic_events.csv`) and that bundle, and returns the option table of every
pass of the match. Example on the bundle of a fast run for 1899585, a match the fast run does not contain (after a full
run the bundle is `outputs/cache/model_bundle`, or under its `OUTPUT_DIR`):

```python
from analytics_cup.config import OPENDATA_DIR
from analytics_cup.newmatch import evaluate_new_match, load_bundle
b = load_bundle("outputs/fast/cache/model_bundle")
t = evaluate_new_match(OPENDATA_DIR / "matches" / "1899585", b, workdir="outputs/mode2/1899585", priorities="typical")
t[t["chosen"]][["event_id", "receiver_name", "p_success", "ev", "d_pass", "d_pass_fold_sd"]].head()
```

What it does (`analytics_cup.newmatch.build_components`): a scratch run folder in `workdir` holds only that match and
the bundle's run-level files; the chain's own per-match commands run on it (step 1, step 1c, step 2 event / contact,
step 3 v4 next possession), then `pipeline/newmatch_inputs.py` builds every per-option input with the chain's code and
the bundle's models, nothing fitted: the step-3 setup with the run's ball physics, playability tables and scalers
(`step3v2.FROZEN`), block-D features, passer orientation, turn-delay nodes, P with turn time, the C7 destinations, the
step-4 states and values, f and pi. A match of the bundle's run uses its own fold's models (as the run did); any other
match every fold model, and the table is the mean of the fold tables, with `ev_fold_sd`, `d_pass_fold_sd` and
`n_folds` appended. `workdir` keeps the scratch run and a log per command (`<workdir>/logs`); without it a temporary
folder is used and removed. In fast mode 1899585 (705 passes, 3 folds) took 84 s on a laptop.

The turn-delay nodes are drawn per option, from a generator seeded by (`STEP3_V9_SEED`, match, event, player), so an
option gets the same nodes alone, in its match, in a full run and in Mode 2. Adoption rule (design section 5, as
amended 30-11-2026): a match of the run, built from its raw folder with its own fold's models, must reproduce the
run's out-of-fold P, EV and D within `API_MODE2_EXACT_ATOL` = 1e-12 (`tools/mode2_holdout.py --from-raw`; the check
over the 20 matches of the final run is in `docs/clean_env_check.md`, "Final run (release/final)").

Not reported in Mode 2 (design section 6): `no_good_option`, `no_good_option_kind` and `viable` (their run-level
references are refitted per run and not in the bundle) and the perception columns (pose files); they are missing. The
within-set scales of the priorities are the bundle run's (`typical_priorities.json`).

The pieces are public too: `load_bundle`, `model_folds`, `build_components` (per-fold component tables),
`evaluate_components` (EV, pi, `ev_typical`, `d_pass`, `d_if_chosen` per fold as the chain computes them, then their
mean), `predict_f`, `predict_pi`.

## Priorities

`priorities` (both modes) is a preset name or a dict `{dimension: weight}`. Two ideas are kept apart and never mixed:
the **normal player** describes what passers do; the **coach's idea** is an objective a coach sets, whatever passers do.

- `"ev"` (default): `{"ev": 1}`. The best option is the one of highest EV and `ev_cost` is 0.
- `"typical"`, the normal player: `{"log_pi": 1}`, the pass an average passer would most likely make here, the option
  of highest typical-player choice probability `pi` (π′, the reference of D). Descriptive, not a recommendation.
  `priority_score` is then `log pi` (nats).
- `"progress"` and `"free_receiver"`, the coach's idea: "find the most ground (the freest teammate) without losing
  value relative to a normal player". Each maximises its own objective in expectation over the pass's feasible set,
  the options whose `ev` is at least the `ev` of the normal player's option (argmax `pi`; ties within
  `API_COACH_EV_TOL` = 1e-12 count as feasible). `"progress"` = `{"expected_progression": 1}`, highest
  `p_success * dim_progression` (expected metres gained; a failed pass gains nothing); `"free_receiver"` =
  `{"expected_space": 1}`, highest `p_success * def_dist_at_reception_cv` (expected metres to the nearest defender at
  reception). The normal player's option is always feasible, so a pass always has a coach best when it has `pi`; no
  weight is set by hand and there is no forward / backward rule. Why EV is the guard: whether the receiver can then make
  a good pass is what V(s), and so EV, measures (the receiver's own option set added nothing beyond V in the
  continuation pretest), and a pass back to the keeper usually fails the guard because its EV is low.
  `priority_score` is the objective in metres (missing outside the feasible set); `ev_cost` is what the coach's pick
  gives up against the best by EV (`API_COACH_PRESETS`, `API_COACH_OBJECTIVES`, `API_COACH_FEASIBLE`).
- a dict over the dimensions `ev`, `receiver_pressure` and `progression` (`analytics_cup.dimension_table()` lists them)
  and the term `log_pi` (the coach objectives `expected_progression` / `expected_space` are used alone), for example `{"ev": 1, "progression": 0.5}` (a coach who values progression half as much as
  EV; EPV score) or `{"log_pi": 1, "progression": 0.5}` (the normal player tilted towards progression; utility in nats).
  Zero weights are dropped, an unknown dimension raises `ValueError`.
- Until 01-12-2026 `"typical"` was the pooled choice weights of `outputs/typical_priorities.csv` (partial effects beyond
  `log pi`, no passer on their own); the coach presets were first `log pi` plus a weight (a tilted normal player), then
  `z(ev) + z(d)` (EV dominated the pick), then the objectives without the feasible set (the keeper won on space).

Weights are per standard deviation (SD) of the dimension within an option set (pooled over every option set of the
run): the best option maximises `sum_d w_d * dim_d / sd_d`. `priority_score = sd_ev * sum_d w_d * dim_d / sd_d` is in
EPV units, so with `w_ev = 1` it keeps the EV scale (and equals `ev` when `ev` is the only dimension). `receiver_pressure`
is higher for a more pressed receiver, so a negative weight avoids pressed receivers; `progression` is metres gained
towards the opponent goal.

### Is the coach's idea executed?

Every table carries, per pass, `follows_priority` (the chosen option is the best under the priorities),
`ev_cost` (EV of the best by EV minus EV of the priority's best: what the idea itself costs) and
`ev_cost_of_choice_vs_priority` (EV of the priority's best minus EV of the chosen option; negative when the player
found more EV than the coach's pick). `priority_compliance(table, by=("passer_id",))` (also `("team_id",)`, or `()`
for one row) summarises them per group: `n_passes`, `n_matches`, `share_follows`, `mean_ev_cost`,
`mean_ev_cost_of_choice_vs_priority`, each with a 95 % match-bootstrap interval (`_lo`, `_hi`; `STEP5_BOOT_B` = 1000
replicates resampling the group's matches, `STEP5_CI_LEVEL`; missing for a group seen in one match only).

```python
import pandas as pd
from analytics_cup import evaluate_possession, priority_compliance
out, od = "outputs/fast", "outputs/fast/opendata"
tables = []
for k in range(1, 400):
    try:
        tables.append(evaluate_possession(1886347, k, priorities="progress", outputs=out, opendata=od))
    except ValueError:
        continue
r = priority_compliance(pd.concat(tables), by=("team_id",))
print(r[["team_id", "n_passes", "share_follows", "share_follows_lo", "share_follows_hi",
         "mean_ev_cost_of_choice_vs_priority"]])
```

`evaluate_possession` raises `ValueError` for a possession without an evaluated pass (and past the last one), hence
the `try`. A single match gives no interval (`n_matches` = 1). Over the final run, 16.4 % [15.2; 17.7] of passes follow
`"progress"` and 37.7 % [36.7; 38.6] follow `"free_receiver"`; 50.4 % are the normal player's pass
(`outputs/priority_presets_summary.csv`).

### Your own coach model

The presets are ours. A coach or analyst can build their own model (`analytics_cup.coach`) in two ways, and use it
wherever a preset goes: `priorities=` of `evaluate_pass`, `evaluate_possession`, `animate_pass` and
`evaluate_new_match`, or `coach_choice(table, model)` on a table you already have (then `plot_pass(..., table=)` and
`priority_compliance`). The output columns are those of the presets: `is_best_priority` is the coach's pick,
`ev_cost`, `follows_priority` and `ev_cost_of_choice_vs_priority` as above, and `priority_score` the model's utility.

A model has a weight per feature, per within-set SD of the feature (the scale of the priorities, computed on the table
you build the model from and stored in it, so give the run's whole table when you can). Features: `ev`, `p_success`,
`progression`, `receiver_pressure`, `space` (m to the nearest defender at reception), `expected_progression`,
`expected_space` and `log_pi` (`analytics_cup.coach.coach_features()`). By default (`guard=True`) the coach picks among
the options with EV at least the normal player's, as the coach presets do; `guard=False` uses every option.

- **Declare it**: `declare_coach_model({"progression": 1, "p_success": 2}, table, name="my coach")`. Zero weights are
  dropped; an unknown feature raises `ValueError`. `declare_coach_model({"expected_progression": 1}, table)` picks
  exactly what `"progress"` picks.
- **Learn it from your picks**: `fit_coach_model(labels, table, features=None)`, `labels` = one row per pass you
  labelled with `match_id`, `event_id` and `receiver_id` (the option you would choose). The default features are EV, P,
  progression and receiver pressure. The fit is the conditional logit of the normal-player model π′ over the choice
  set, with Firth's penalty so that a consistent coach whose picks a rule separates perfectly still gets finite
  weights; the weights are then the coach's utility in nats, and their size is how consistent the coach is.
  `model.summary()` gives each weight with a cluster-robust standard error by match and a t interval (missing when every
  label comes from one match). A label outside the choice set (with `guard=True`, below the normal player's EV), a
  repeated or unknown pass, or features the labels cannot separate raise `ValueError`.
- `model.save("my_coach.json")` and `CoachModel.load("my_coach.json")` keep it.

```python
import pandas as pd
from analytics_cup import (CoachModel, coach_choice, declare_coach_model, evaluate_possession, fit_coach_model,
                           label_power, labels_needed, priority_compliance)
out, od = "outputs/fast", "outputs/fast/opendata"
tables = []
for match in (1874553, 1886347, 1925299, 1996435):
    for k in range(1, 400):
        try:
            tables.append(evaluate_possession(match, k, outputs=out, opendata=od))
        except ValueError:
            continue
t = pd.concat(tables, ignore_index=True)

declared = declare_coach_model({"progression": 1, "p_success": 2}, t, name="my coach")
print(priority_compliance(coach_choice(t, declared), by=("passer_id",)).head())

labels = pd.read_csv("my_picks.csv")              # match_id, event_id, receiver_id
learned = fit_coach_model(labels, t, name="my picks")
print(learned.summary()[["feature", "weight", "ci_lo", "ci_hi"]])
learned.save("my_coach.json")
t2 = evaluate_possession(1886347, 12, priorities=CoachModel.load("my_coach.json"), outputs=out, opendata=od)

expected = declare_coach_model({"ev": 1, "progression": 1, "receiver_pressure": -0.5}, t, name="expected coach")
power = label_power(t, expected, sizes=(50, 100, 200, 400))
print(labels_needed(power))                       # labels for 80 % power on every non-zero weight
```

**How many labels?** It depends on how consistent the coach is and how many matches the labels come from, so it is
simulated, not fixed: `label_power(table, model)` draws labels from a coach with the model's weights (its utility plus
logit noise), refits them and reports coverage, power and how often the recommended option is the true coach's;
`labels_needed` is the first size where every non-zero weight is detected (`API_COACH_POWER` = 80 %), so give it the
weights you expect, with 0 where you expect none (a weight near 0 needs very many labels). On the final
run (`tools/coach_model_validation.py`, `outputs/coach_model_validation.csv`, 200 label sets per size), a coach with
weights EV 1, progression 1, receiver pressure −0.5 and P 0 needs 200 labels spread over the 20 matches, 400 from 4
matches; the same coach three times as consistent needs 100 and 200. Interval coverage (nominal 95 %) is 0.90–0.98
per weight from 50 labels and 0.83–0.97 at 25; the zero weight is wrongly detected in 3.5–8.5 % of fits from 50
labels (6.5–13 % at 25); the recommended option is the true coach's in 92 % (the more consistent coach: 96 %) of the
passes with two or more options at 200 labels, 97 % (99 %) at 1 600. Without the penalty, 7 of 200 fits of 25 labels
from the more consistent coach diverge.

## Output columns

One row per teammate of the passer (the ten pass options), with the pass-level values repeated on each row.

- Pass level: `match_id`, `event_id`, `period`, `frame` (contact frame), `minute`, `team_id`, `passer_id`,
  `passer_name`, `pass_outcome`, `ball_x`, `ball_y`, `goal_x`, `d_pass` (the decision score D), `ev_typical`,
  `no_good_option`, `no_good_option_kind`, `perception_chosen_scanned`, `perception_n_scanned` (pose matches only).
- Option level: `receiver_id`, `receiver_name`, `receiver_number`, `is_option`, `offside`, `chosen`, `x`, `y`, `dest_x`,
  `dest_y`, `p_success` (with turn time), `p_success_no_turn`, `p_executable`, `v_success`, `v_loss`, `v_not_executed`,
  `ev`, `pi` (typical-player choice probability), `d_if_chosen`, `is_best_ev`, `viable`, `turn_delay_s`,
  `def_dist_at_reception`, `def_dist_at_reception_cv`.
- Dimensions: `dim_ev`, `dim_receiver_pressure`, `dim_progression`, one `dim_<name>` per registered dimension.
- Priorities: `priority_score` (EPV; NaN when `is_option` is False), `is_best_priority` (the option with the highest score
  in its pass), `ev_cost` (pass level, `>= 0`: EV of the best option by EV minus EV of the best option under the
  priorities), `follows_priority` (pass level: the chosen option is that best) and `ev_cost_of_choice_vs_priority`
  (pass level: EV of that best minus EV of the chosen option); missing for a pass without a best option (no `pi` under
  `"typical"`).
- Mode 2 only: `ev_fold_sd`, `d_pass_fold_sd`, `n_folds`; `no_good_option`, `no_good_option_kind`, `viable` and the
  perception columns are missing values.

Coordinates are metres in the attacking frame (the passer's team attacks towards +x, origin at the centre spot). The
docstrings of `analytics_cup.evaluate` give the exact definition of every column.
