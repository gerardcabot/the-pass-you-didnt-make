# Calling the API

`evaluate_pass`, `evaluate_possession` and `plot_pass` read the cached outputs of `run_all.py`; they fit nothing and need
a finished run. Run them from the repository root with the project environment (`.venv/bin/python`).

| After | `outputs` | `opendata` | Passes covered |
|---|---|---|---|
| `run_all.py` (final chain) | omit (`OUTPUT_DIR` of `.env`, default `outputs/`) | omit (`OPENDATA_DIR` of `.env`) | the 15 572 open-play passes of the 20 matches |
| `run_all.py --fast` (~22 min on a laptop) | `"outputs/fast"` | `"outputs/fast/opendata"` | the passes of the 4 `FAST_MATCHES` (1874553, 1886347, 1925299, 1996435) |

`--fast` only proves that the code runs: its numbers are not results. Any other event raises `ValueError`; cached files
that come from different runs raise `RuntimeError`.

## Example

```python
from analytics_cup import evaluate_possession, plot_pass
out, od = "outputs/fast", "outputs/fast/opendata"
t = evaluate_possession(1886347, event_id="8_3", priorities="typical", outputs=out, opendata=od)
print(t[t["chosen"] | t["is_best_priority"]][["pass_number", "receiver_name", "chosen", "ev", "priority_score", "ev_cost"]])
ax = plot_pass(1886347, "8_3", table=t, outputs=out, opendata=od)
ax.figure.savefig("pass.png", dpi=150, bbox_inches="tight")
```

After a full run drop `outputs=` and `opendata=`.

## Functions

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

## Priorities

`priorities` is a preset name or a dict `{dimension: weight}`.

- `"ev"` (default): `{"ev": 1}`. The best option is the one of highest EV and `ev_cost` is 0.
- `"typical"`: the pooled choice weights of the passers, learned by the chain (`outputs/typical_priorities.csv`) and
  normalised to `w_ev = 1`. It needs the `typical_priorities` stage, which `run_all.py` and `run_all.py --fast` both run.
- a dict over the dimensions `ev`, `receiver_pressure` and `progression` (`analytics_cup.dimension_table()` lists them),
  for example `{"ev": 1, "receiver_pressure": -0.5, "progression": 0.5}`. Zero weights are dropped, an unknown dimension
  raises `ValueError`.

Weights are per standard deviation (SD) of the dimension within an option set (pooled over every option set of the
run): the best option maximises `sum_d w_d * dim_d / sd_d`. `priority_score = sd_ev * sum_d w_d * dim_d / sd_d` is in
EPV units, so with `w_ev = 1` it keeps the EV scale (and equals `ev` when `ev` is the only dimension). `receiver_pressure`
is higher for a more pressed receiver, so a negative weight avoids pressed receivers; `progression` is metres gained
towards the opponent goal.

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
  priorities).

Coordinates are metres in the attacking frame (the passer's team attacks towards +x, origin at the centre spot). The
docstrings of `analytics_cup.evaluate` give the exact definition of every column.

## Mode 2: matches outside the run (in progress)

Design, validation rule and status: `docs/notes/api_mode2.md`. The chain ends with the stage `bundle`
(`pipeline/model_bundle.py`), which writes `<OUTPUT_DIR>/cache/model_bundle/`: every fitted artefact that a match
outside the run needs (C7 records, turn-time refits, T(a), orientation, motion and value models, the f and pi fold
models), the run-level files the per-match feature code reads, the frozen step-3 context and a SHA-256 manifest.
`analytics_cup.newmatch` reads it:

```python
from analytics_cup import newmatch as N
b = N.load_bundle("outputs/fast/cache/model_bundle")
N.model_folds(b, 1996435)   # a match of the run: its own fold only, as the run did
N.model_folds(b, 123)       # a new match: every fold; the table is the mean of the fold tables
```

`N.evaluate_components(bundle, match_id, {fold: components})` turns per-fold component tables (`p_success`,
`p_executable`, `v_success`, `v_loss`, `v_not_executed`, `pi_raw`, `is_option`, `chosen` per option) into the option
table: EV, pi, `ev_typical`, `d_pass` and `d_if_chosen` per fold, computed as the chain computes them, then their mean,
`ev_fold_sd`, `d_pass_fold_sd` and `is_best_ev`. `N.predict_f` and `N.predict_pi` give f and pi from the fold fits.
The builder of the per-option inputs of a raw match (contact-frame state, option set, C7 and turn-time P, step-4
states) is not implemented yet, so a raw new match cannot be evaluated end to end. `tools/mode2_holdout.py` runs the
declared held-out check on a match of the run.
