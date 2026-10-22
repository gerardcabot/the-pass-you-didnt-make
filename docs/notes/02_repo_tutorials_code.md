# 02 - Opendata repo: tutorials, src code, viz tools, aggregates

Scope: everything in `opendata/` except raw match data, PDF specs, body-pose HF data and past entries (covered in other notes).
Legend: **[RUN]** = verified by running code on the local data/venv; **[READ]** = read from code/notebook/markdown only.

## 0. Headline facts (read first)

1. **20 matches, all complete** [RUN]. All 20 folders contain `match.json`, `tracking_extrapolated.jsonl`, `dynamic_events.csv`, `phases_of_play.csv`. `matches.json` has 20 entries and its ids equal the folder names. The README ("10 matches") is outdated.
2. **Tracking is ~10 fps, frame index starts at 0**, contiguous step 1 (match.json `start_frame` says 10, tracking file starts at 0 - ignore match.json frame fields except as period boundaries). Tracking, events and phases share the same frame clock (events `frame_start/frame_end` index straight into tracking `frame`) [RUN].
3. **Tracking is NOT continuous.** In match 1886347 only 43,458 of 59,061 frames have `player_data`; empty frames come in ~65 segments (median ~180 frames = 18s) - the broadcast camera not showing play / replays. Across all 20 matches 11k-33k empty frames each. Empty frames have no ball either [RUN]. Any rolling/diff computation must be done per contiguous segment (a player's frame gap is 1 inside segments, 75-210+ across gaps).
4. **When present, all 22 on-pitch players are always listed** (exactly 22 in every non-empty frame, no referees, no bench), but only **~59% of player-rows are `is_detected=True`** (range 49-66% by match); the rest are extrapolated/interpolated by SkillCorner. Extrapolated positions are not frozen (same-position-as-previous share 0.36% vs 0.33% for detected) [RUN].
5. **Last 5 matches (2011166, 2013725, 2015213, 2016236, 2017461) have ~70-72k frames**, with ~11-13k extra trailing frames where `period` is null / no possession (post-match tail). Others have only 9-29 such frames at the head. Always filter `period in (1,2)` [RUN].
6. **Pitch size varies**: `pitch_length` is 104, 105 or 106 (width 68) in match.json; every tutorial hard-codes 105x68 [RUN]. Tracking x spans about +-57/58 (extrapolated players leave the pitch); events x spans about +-52..56.
7. **Event coordinates are in a "possession-team attacks +x" frame**, tracking coordinates are raw (home/away side flips at half time). Verified: event (x,y) at `frame_start` equals tracking (x,y) of that player when `attacking_side=left_to_right` and equals (-x,-y) when `right_to_left`; 96-99% of events within 1.5 m of the tracked position, for possession, off-ball-run and on-ball-engagement events alike [RUN]. So for defending events (`on_ball_engagement`) the defender's coordinates are in the *opponent's* attacking frame: the defending team defends the **+x** end.
8. **Block labels are not measured; they are a function of the opponent's phase.** The in/out-of-possession phase pairing is strictly 1:1 across all 20 matches (8,834 phases): build_up->high_block, create->medium_block, finish->low_block, direct->defending_direct, quick_break->defending_quick_break, transition->defending_transition, set_play->defending_set_play, chaotic->chaotic [RUN]. High/medium/low block therefore encodes "where the opponent is in its build-up/create/finish", not defender line height. For true line height use `last_defensive_line_x_*`/`last_defensive_line_height_*` in events or compute from tracking.
9. **Aggregates CSVs contain nothing defensive except physical output split by OTIP** (see section 4). Defensive content lives in dynamic events (`on_ball_engagement`, defensive-line columns, pressure on possessions) + tracking.
10. **Windows gotcha**: notebooks do `open(match.json, "r")` without encoding; match.json contains non-cp1252 bytes -> `UnicodeDecodeError` on Windows. Always `encoding="utf-8"` [RUN, it bit me]. Also `pd.read_json(..., lines=True)` silently turns `timestamp` ("00:00:00.00") into NaT/garbage datetimes (tutorial outputs show `2026-04-01`) - parse tracking with `json` yourself or pass `convert_dates=False`/`dtype`.

## 1. Tutorial map

| Path / notebook | Teaches | Data used | Notes |
|---|---|---|---|
| 01 `DATA_NORMALIZATION_BASICS.md` | P90 = metric*90/minutes; aggregate-level: AVG(metric)*90/AVG(minutes); filter >=5 games and 60+ min; P60 BIP = (tip+otip metric)*60/(minutes_tip+minutes_otip); non-player aggregates should use player-match data with 60/90-min filters | physical aggregates | See gotcha on "season totals" in sec. 4 |
| 01 Part1 Visualization | `skillcornerviz` bar, swarm-violin, scatter, radar on physical data (PSV-99, HI count P90, time-to-sprint) | physical CSV via GitHub raw URL | Uses `physical_df=` kwarg, which does not exist in installed skillcornerviz 1.2.2 (signature is `df=`) [RUN signature check]. Colab-origin, `!pip install` cells |
| 01 Part2 Z-scores | composite z-score per metric group (mean of z's, then re-standardised), invert "lower is better" (time-to-sprint) | physical CSV | `calculate_composite_zscores` is reusable; population std over small groups |
| 01 Part3 Striker archetypes | merge physical+OBR+passing on `[player_id, team_id, position_group]`, P30TIP metrics, 3 archetypes via composite z, radar | 3 aggregate CSVs | 261 unique players merged; only 32 strikers |
| 02 Part1 Aggregating Dynamic Events | `DynamicEventAggregator(df).generate_aggregates(group_by, aggregate_type)`; custom contexts (boolean masks) + custom metric lambdas | 1 match events CSV | Output wide (821 cols for off_ball_runs) |
| 02 Part2 Phases of Play | `PhasesOfPlayAggregator` -> per-team per-match in-/out-of-possession phase counts, time, width/length, transitions; % time per phase; `plot_head2head` | 1 match phases CSV | Defending phases: low/medium/high_block, defending_transition/quick_break/direct/set_play, chaotic |
| 02 Part3 Off-ball runs pitch viz | mplsoccer `VerticalPitch(half=True)` arrows from run start/end, colour by subtype/speed band, link to passer | events (`off_ball_run`) | **Bug**: markdown says `cross_receiver` highlighted, code tests `event_subtype == 'in_behind'`, but real value is `behind` (never matches) [RUN: subtypes listed]. Saved output is a FileNotFoundError (`../../data` path should be `../../../data`) |
| 02 Part4 Merge events + tracking | The canonical **tracking x metadata merge + coordinate flip** (see 2.1); join an event to tracking at `frame_end` on `frame`, tag runner / ball carrier / TIP | tracking+match+events | The best 40 lines in the repo for orientation handling |
| 02 Part5 Animated 2D | Slice tracking over `[frame_start, frame_end]`, `FuncAnimation` (interval=100ms = real time at 10 fps), `to_jshtml()` | same | Good template for defensive-moment clips |
| 02 Part6 Build-your-own metric (cutbacks) | Zone+angle rule on pass events (`is_cutback`), pass-option rows, player aggregation with minutes filters, per 90 / per 30 TIP; threaded loading of all local matches (`ThreadPoolExecutor`) | all matches' events + match.json minutes | Uses real `pitch_length` from match.json (the only tutorial that does) |
| 02 Part7 Pitch maps by phase | Map tracking frames to phases with `pd.IntervalIndex.from_arrays(frame_start, frame_end, closed="left")`; mean position per player per phase; convex hull; team width/depth/height | tracking+match+phases | **Directly defensive**: low/medium/high block shape. Caveat: mean position over all instances of a phase (not an instantaneous shape) |
| 03 Tracking Tutorial | Load JSONL -> `json_normalize` (player_data rows + ball + possession), merge metadata, normalise direction, average positions IP/OOP | tracking+match | Reads from GitHub URL by default (Git LFS media URL); local path commented |
| 03 Kloppy | `kloppy.skillcorner.load_open_data(match_id, coordinates="skillcorner", sample_rate=0.5, limit=100)`, `.transform(to_orientation="STATIC_HOME_AWAY")`, `.to_df(engine="polars")`, metadata players | GitHub download | kloppy 3.19.1 is in the venv; loads remote data (needs network) |
| 04 Sectioned table | `ranking_plot` percentile-bubble/bar table | physical aggregates | Written from `src/visualization` |
| 04 OBR radar | `skillcornerviz` radar with percentiles from OBR aggregates (P30TIP columns) | OBR aggregates | Markdown headings copy-pasted ("Sectioned Summary Table"); `performance_count>=5` filter |
| 05 Body pose | pose loading, shoulder orientation with gating | HF/bodypose sample | Covered in another note; code summary in sec. 2.5 |

Nothing in tutorials 01/04 touches defending beyond physical OTIP splits. Path 02 Part7, Part4/5 (adaptable) and the `on_ball_engagement` aggregates are the defensive material.

### 2.1 Canonical orientation logic (Part4/5)
```
players_df from match.json: direction_player_{1st,2nd}_half  # from home_team_side list
  home_team_side = [first_half_side_of_home, second_half_side_of_home]  e.g. ['right_to_left','left_to_right']
  Away team gets the opposite per half (code swaps columns for away).
tracking x,y raw; flip (x,y,ball_x,ball_y) *= -1  iff
   (direction == right_to_left and in_possession) or (direction == left_to_right and not in_possession)
=> team in possession always attacks +x, matches event frame.
```
Note the simple variant (Part7, tracking tutorial) flips *by player's own attack direction* => every team attacks +x regardless of possession. Both flip x AND y (rotation by 180deg, which is correct for rotating the pitch; a mirror would flip only x).
`home_team_side` semantics were checked by consistency with events (`attacking_side`): phases file shows period 1, team 1805 left_to_right and period 2 right_to_left, while match 1886347 home team id=4177 has `['right_to_left','left_to_right']` [RUN] - consistent.

## 2. Reusable code inventory

### 2.1 `src/data/basic_loading.py` (20 lines) [READ]
Module-level script, not a function library: hard-coded `match_id = 1886347`, loads events, phases CSV and tracking via `pd.read_json(lines=True)` at import time. Gotchas: `timestamp` mangled to datetime; `player_data` left nested; no match.json; slow. **Rewrite** (we need a function `load_match(match_id)` returning tidy long tracking + metadata).

### 2.2 `src/features/DynamicEventsAggregator.py` (1578 lines) [RUN]
- `count_pass_opportunities(x)`, `metric_sum_pass_opportunities(x, column)`: merge overlapping `[frame_start, frame_end]` intervals so simultaneous passing-option rows count once. (Second function actually adds every row's value, including overlapping ones, despite the docstring.)
- `DynamicEventAggregator(df, custom_context_groups=None, custom_metric_groups=None)`:
  - `context_groups` = dict[aggregate_type][context_name] -> boolean mask over df. Default types: off_ball_runs (39 contexts), line_breaking_options (28), passes_to_off_ball_runs (39), line_breaking_passes (28), possessions (6), on_ball_engagements (9), pressing_engagements (5), pressure_engagements (5), counter_press_engagements (5), recovery_press_engagements (7).
  - `metric_groups` = dict[aggregate_type][metric] -> lambda(sub-df). E.g. on_ball_engagements: count, direct/indirect disruption/regain, avg_speed_difference, goal_side_end, got_goal_side, got_close (<=1.5m end from >=3m start), start_close, beaten_by_possession/movement, affected_line_break, possession_danger, stop/reduce_possession_danger, force_backward, above_hsr (speed_avg>=20 km/h), consecutive, pressing_chain, trajectory_forward.
  - `generate_aggregates(group_by, aggregate_type)` -> wide df, one row per group key, columns `{metric}_{context}`, missing combos NaN (not 0).
- Useful defensive contexts: `pressing/pressure/counter_press/recovery_press` x phase (`high/medium/low_block`, `defending_transition`), `isolated_*` (no other players within 5m of the target at start), `on_ball_engagements_organised`/`_in_transition`.
- Quality: runtime is slow (groupby.apply over python lambdas): 17s on_ball_engagements, 9s pressing, 35s off_ball_runs, 30s line_breaking_options **per match** [RUN]; pandas FutureWarning (apply on grouping cols). Counts reconcile (sum of count_on_ball_engagements = 957 = raw rows for 1886347) [RUN]. Contexts overlap deliberately (an event counts in several columns). Column sets are enormous. `group_by` must match the event role (runs: `player_id`; passes: `player_in_possession_id`; engagements: `player_id` = the defender).
- Reuse verdict: reuse the *definitions* (metric semantics for engagements), rewrite execution vectorised.

### 2.3 `src/features/PhasesOfPlayAggregator.py` [RUN]
- `PhasesOfPlayAggregator(phases_df)`: adds `team_out_of_possession_id/shortname` by swapping the two team ids found in the file, and `team_*_next_phase` by matching `frame_end == next frame_start`; no match -> `'no_next_phase'` (23% of rows in 1886347).
- `.get_in_possession_aggregates()` / `.get_out_of_possession_aggregates()` -> one row per (match, team) with 8 phases x 23 metrics (count, total_time, player possessions, losses, shot/goal, avg width/length start/end, count_into_<phase>_from). Out-of-possession includes `low_block, medium_block, high_block, defending_*`.
- **Bugs/gotchas**: (a) **single-match only**: with 2 matches concatenated it yields NaN `team_out_of_possession_id` and wrong mapping (uses `unique()[0:2]`) [RUN]; run per match then concat. (b) the `count_into_*` metrics are keyed by team+phase across the whole file (fine for one match). (c) mutates/stores a sorted copy. (d) `chaotic` appears in both IP and OOP so tutorial merge adds `_ip/_oop` suffixes. (e) `count_possession_*` columns use the *in-possession team's* `team_possession_*` flags even in OOP aggregates, i.e. they describe the **opponent's** possessions (shots/goals the defense faced in that phase) - handy but confusingly named.
- Phase width/length columns exist in the phases CSV for both teams at start and end (`team_out_of_possession_width_start/end`, `..._length_...`) - ready-made defensive compactness features.

### 2.4 `src/visualization/` [READ]
- `head2head_viz.plot_head2head(df, category_column, metrics, metric_labels, x_label, percentage_metrics, xaxis='auto'|'fixed', center_gap, title_left/right, unit)` -> `(fig, ax)`; mirrored bars, winner highlighted green. Needs exactly 2 rows (categories). Assumes values in [0,100] (percent-ish); NaN->0; emits "posx and posy should be finite" warnings; `unit` variable `suf` used in ticks only defined inside the loop (works only when there is >=1 metric).
- `sectioned_summary_table_viz.ranking_plot(df, questions: dict[section]->[metrics], highlight_group, data_point_label='player_name', data_point_id='player_name', user_circles=False, metric_labels, dark_mode, figsize, invert_metric_ranks)` -> `(fig, ax)`; percentile ranks within `df`; adds `*_pct_rank/_marker_size/_colour` columns **to the passed df in place**. Pass a copy. `split_string_with_new_line` helper. Needs `humanize`.
- Both are SkillCorner-style (green palette). Fine to reuse for team/player comparison tables; not pitch tools.

### 2.5 Pose code (`pose_loading.py`, `pose_orientation.py`) [READ]
Pose runs at **25 fps vs 10 fps** tracking; helpers `tracking_to_pose_frame` (x2.5), `pose_to_tracking_frame`, `fold_to_tracking_frame` (floor(f*0.4+0.5)), `iter_sample`, `iter_match`, `download_match` (HF, sha256 check via MANIFEST.json), `joints_to_frame`, `skeleton_segments`, constants `JOINTS`(29)/`SKELETON`, `shoulder_orientation_deg` with five gating rules (pose exists, both shoulders, non-coincident, width 0.15-0.60 m, p90_mae_cm <= 15). Well documented and carefully written (the highest-quality code in the repo). Only 2 matches (1925299, 1996435) have full pose and full files are 3.3 GB each on HF; only one 12 s sample (phase 406 of 1925299) is local. Details in the body-pose note.

### 2.6 What the repo does NOT contain
No speed/acceleration smoothing function, no velocity computation, no pitch-control / interception model, no pressure model, no tracking->tidy loader function, no coordinate normalisation function (only notebook cell code), no tests, no CI beyond docs deploy. The README says "Some speed or acceleration smoothing and control should be applied to the raw data" but gives no recipe. My check [RUN, 1886347]: raw frame-to-frame speed from 10 fps positions has median 1.7 m/s, p99 6.4, p99.9 7.9 m/s, max 14.0 m/s, only 17 of 954k samples > 12 m/s - i.e. mostly plausible, with rare spikes (7 of those among detected-to-detected pairs). A light Savitzky-Golay / 0.5-1 s moving average within contiguous segments, plus a clip at ~10-12 m/s, should suffice. Physical glossary (below) uses a 1 s moving average for counts and min 0.7 s duration for accel counts.

## 3. Visualisation tools

- **mplsoccer** 1.8.1 (in venv). Usage in repo: `Pitch(pitch_type="skillcorner", pitch_length=105, pitch_width=68, ...)` or `VerticalPitch(..., half=True)`; `pitch.grid(figheight=8, endnote_height=0, title_height=0)` -> `(fig, axs)` with `axs['pitch']`; coordinates centred, +-52.5 / +-34. For vertical pitches plot `(y, x)`. For 104/106 pitches use the real length.
- **skillcornerviz** 1.2.2 (installed; repo requirements pin only "skillcornerviz"): `standard_plots.bar_plot.plot_bar_chart(df, metric, ...)`, `scatter_plot.plot_scatter(df, x_metric, y_metric, z_metric=None, ...)`, `radar_plot.plot_radar(df, label, metrics, metric_labels, percentiles_precalculated=True, ...)`, `swarm_violin_plot.plot_swarm_violin(df, x_metric, y_metric, y_groups, ...)`, plus `summary_table`, `table_grid`, `zscore_dotplot`, `narrative_ranking_plot`; `utils.constants` (TEXT_COLOR, PRIMARY/SECONDARY_HIGHLIGHT_COLOR, five-colour palettes, RUN_TYPES) and `skillcorner_colors`. **Note**: `constants.RUN_TYPES` / `RUN_METRICS_PER_30_TIP` use the old naming (`runs_in_behind`, `count_*_per_30_tip`) while the aggregates use `behindrun_count_p30tip` - they do not match the CSV schema. Player/team-level, no pitch plots.
- **Standalone HTML viewers** (`viz_tools/`, double-click, drag-and-drop files, no server) [READ + grep]:
  - `SkillCorner_Tracking_Viewer.html` (480 KB): loads `*_tracking_extrapolated.jsonl` + `*_match.json`; playback with speed 0.25-4x, jersey numbers/names, roster inspector, **Voronoi space-control diagram + team area % timeline** (half-plane clipping; this is nearest-player space ownership, not a physics pitch-control model). Handy for eyeballing defensive shape and tracking gaps.
  - `Dynamic_Events_Explorer.html` (3 MB, bundled): loads dynamic events + phases CSV; event pitch map (runs, passes, engagements, avg positions), filters by phase/team/period/speed band, head-to-head, summary table.
- **Not available**: no pitch-control surface, no heatmap utility, no animation helper (animation is notebook inline code in Part5).

## 4. Aggregate CSVs: column dictionary [RUN for shapes/values; glossary via web fetch]

All three: 2024/25 A-League, 13 teams, filtered to performances above 60 min. Rows are **player x team x position_group** (138 duplicate player ids in physical = same player on several position groups/teams). Join key used by the tutorials: `[player_id, team_id, position_group]`.
Row counts: physical 406 (268 players), OBR 407, passing 407. OBR/passing include 22 goalkeepers; physical has no GK.

**Important correction**: tutorials call these "cumulative season totals"; they are in fact **per-match averages** (Adam Taggart `total_distance_full_all`=10,515 m, `minutes_full_all`=96.8, `count_match`=24). `minutes_full_all` is average match minutes *including dead time* (60-105); `minutes_full_tip + minutes_full_otip` is ball-in-play time (mean 48.4 min). `count_match` ranges 1-29 (median 5) so the >=5 filter removes ~half the rows.

### 4.1 Physical (65 columns)
- Identity: player_name, player_short_name, player_id, player_birthdate, team_name, team_id, competition_*, season_*, position_group (Center Forward 74, Full Back 74, Central Defender 69, Midfield 92, Wide Attacker 97).
- Time: `minutes_full_all/tip/otip` (per-match average), `count_match`, `count_match_failed`.
- Metric families, each in 3 splits `_full_all`, `_full_tip`, `_full_otip` (TIP = own team in possession, OTIP = opponent in possession): `total_distance` (m), `total_metersperminute`, `running_distance` (15-20 km/h), `hsr_distance`/`hsr_count` (20-25 km/h), `sprint_distance`/`sprint_count` (>25 km/h), `hi_distance`/`hi_count` (HSR+sprint), `medaccel_count` (1.5-3 m/s2), `highaccel_count` (>3), `meddecel_count`, `highdecel_count`, `explacceltohsr_count`, `explacceltosprint_count` (high accel starting <9 km/h).
- `_all` only: `timetohsr_top3`, `timetosprint_top3` (seconds; NaN for 147/217 rows lacking 3 qualifying performances), `psv99`, `psv99_top5` (km/h).
- Thresholds from the Physical Data Glossary (fetched): running 15-20, HSR 20-25, sprint >25 km/h (male); accel bands +-1.5/3 m/s2; counts use 1 s moving average; accel counts need >=0.7 s; PSV-99 = 99th percentile peak sprint velocity, a proxy for top speed. Note `DynamicEventAggregator.count_above_hsr` uses `speed_avg>=20`, same boundary.

### 4.2 Off-ball runs (130 columns)
- Identity + `minutes, minutes_tip, minutes_otip, performance_count, performance_included_count, performance_failed_count`.
- Run types (10): `behind`, `comingshort`, `crossreceiver`, `droppingoff`, `overlap`, `pullinghalfspace`, `pullingwide`, `aheadoftheball`, `support`, `underlap` (+ `offballrun` = all).
- Variants, each x the 10 types + total: `{type}run_count_p30tip` (per 30 min TIP), `_shotwithin10s_p30tip`, `_goalwithin10s_p30tip`, `_targeted_p30tip`, `_received_p30tip`, `_abovehsr_p30tip`, `_dangerous_p30tip`, `_dangerous_targeted_p30tip`, `_dangerous_received_p30tip`, `{type}run_avgdistance` (m), plus `offballrun_count_total`, `offballrun_count_penaltyarea_p30tip`.
- Offers for defending: runs are **attacker** behaviour. Use to profile what a given team/player *faces* only indirectly (these are the opponents' runners). Marginal.

### 4.3 Passing (48 columns)
- `passopportunity_count_total/p30tip`, `pass_count_attempted_total/p30tip`, `pass_count_completed_p30tip`, `pass_pct_completed`, `pass_avgxpass_attempted` (expected completion %), `pass_avgdistance`, long-range / one-touch / quick-pass counts (+ dangerous variants), line-break opportunities/attempted/completed, passes to runs (`torun`: opportunities, attempted, completed, pct, avgxpass, shot/goal within 10 s), dangerous opportunities/attempted/completed/pct, difficult passes attempted, `pass_count_shotwithin10s/goalwithin10s_p30tip`.
- Offers for defending: line-break and dangerous pass volumes are what a defence must suppress; but no team-level "against" splits exist.

### 4.4 Use for defensive analysis
Physical OTIP columns (`total_metersperminute_full_otip`, `hi_count_full_otip`, `sprint_*_otip`, `highaccel/decel_*_otip`) give a per-player out-of-possession work-rate baseline across a whole season (13 teams, 400 player-rows) - useful as a season-wide prior/context for the 20 match sample, and for CB/FB `psv99` and time-to-sprint (recovery pace). Nothing else.

## 5. Defending-relevant content (tutorials + events/phases)

- **Pressure**: only on the ball carrier's possession row. `overall_pressure_start/end` (no/low/medium/high/very_high_pressure) + `_id` 1-5, `time_to_impact_start/end`, `space_constraint_start`, `passing_option_ease_start/end`, `reception_difficulty_start`. Populated on ~89% of `player_possession` rows only, **0% elsewhere** [RUN]. 94,361 events over 20 matches: 18,710 player_possession, 17,445 on_ball_engagement, 9,898 off_ball_run, 48,308 passing_option.
- **EPV**: 12 columns on possessions (`possession_epv_for/against_start/end`, deltas, `pass_epv_*`); ~97% populated on `player_possession`, none elsewhere. `xloss_player_possession_*` and `xshot_player_possession_*` on engagements/possessions.
- **On-ball engagements** (defender is `player_id`): subtypes pressing 233, pressure 258, counter_press 92, recovery_press 214, other 160 (match 1886347). `end_type`: indirect_regain, direct_regain, indirect/direct_disruption, foul_committed. Fields: `interplayer_distance_start/end/min`, `goal_side_start/end`, `angle_of_engagement`, `speed_difference`, `beaten_by_possession/movement`, `force_backward`, `stop/reduce_possession_danger`, `pressing_chain*` (`pressing_chain_length`, `index_in_pressing_chain`, end type regain/disruption), `simultaneous_defensive_engagement_same_target(_rank)`, `consecutive_on_ball_engagements`, `affected_line_break_*`.
- **Defensive shape columns on (nearly) every event**: `last_defensive_line_x_start/end`, `delta_to_last_defensive_line_*` (carrier/receiver vs the line), `last_defensive_line_height_*` (= 52.5 - line x, in possession frame; 0 = own goal line), `inside_defensive_shape_*`, and on possessions/passing options: `organised_defense` (bool), `defensive_structure` (formation code as a number, e.g. 442, 4231, 541; ~50-57% populated), `n_defensive_lines`, line-break fields (`first/second_last/last/furthest_line_break*`, `n_opponents_bypassed`, `break_defensive_line`, `push_defensive_line`).
- **Passing options** (48k rows, `event_subtype` NaN): per option `xthreat`, `xpass_completion`, `passing_option_score`, `dangerous`, `difficult_pass_target`, `predicted_passing_option` (True for 97%), `n_simultaneous_passing_options`, `separation_*`, line-break flags. These are the "what the defence leaves open" building block.
- **Phases**: per phase width/length of both teams at start and end (compactness), possession loss/shot/goal flags, previous/next phase types in events (`current_team_out_of_possession_next_phase_type` etc.). OOP phase totals over all 20 matches: medium_block 2,880 phases / 24.9k s, low_block 1,623 / 13.9k s, high_block 1,196 / 10.3k s, chaotic 1,802 / 6.0k s, defending_set_play 360 / 2.5k s, defending_direct 677 / 2.3k s, defending_transition 185 / 2.2k s, defending_quick_break 111 / 1.0k s (about 3,150 s of active phase time per match) [RUN].
- **Pitch control**: only the Voronoi toggle in the HTML viewer. No tutorial implements pitch control/interception.
- **Off-ball runs**: attacker side; `behind` runs (44 in 1886347) and `push_defensive_line`/`break_defensive_line` flags tell where defenders were beaten.
- Part7 (positions by phase, hull, width/depth/height) and Part2 (phase time %) are the only complete defensive tutorials.

## 6. Bugs, inconsistencies, outdated statements

1. README: "10 matches" -> 20 [RUN]. README Path list omits Path 05 in one place; README says tutorials Path 01-04, and mkdocs includes 05 and Part7.
2. README says physical data "at the season level across all games"; they are per-match averages (sec. 4). `DATA_NORMALIZATION_BASICS.md` P90 formula is correct for these averages but the Part1 text says "cumulative season totals".
3. `matches.json`/match.json: `1953632` has `status: "not_started"` in match.json though it has full data and a 1-1 score [RUN]. Team naming differs between files: match.json `short_name` "Brisbane FC", events `team_shortname` "Brisbane FC", aggregates `team_name` "Brisbane Roar FC"; "Wellington P FC" vs "Wellington Phoenix FC"; "Melbourne V FC" etc. Join on `team_id`, not names.
4. `match.json` frame fields: `start_frame` 10 while tracking starts at 0; period 2 `end_frame` can differ from player `end_frame`; the player `end_time=None` convention means "played to the end" and notebooks' `time_to_seconds(None)=90*60` (the inline comment says 120 min) so total_time is wrong for any match longer than 90 minutes (most periods run 97-100 min with stoppage) -> use `playing_time.total.minutes_played` instead.
5. Tracking JSONL `timestamp` mis-parsed by `pd.read_json` (NaT / 2026-04-xx dates in saved outputs).
6. Open files without `encoding="utf-8"` crash on Windows.
7. Part3 off-ball runs: wrong subtype string (`in_behind`), wrong relative path in saved output, markdown/code mismatch.
8. Part1 viz notebook uses `physical_df=` kwarg for skillcornerviz (now `df=`); `constants.RUN_TYPES` out of sync with aggregate column names.
9. `PhasesOfPlayAggregator` single-match only (sec. 2.3). `DynamicEventAggregator` very slow, FutureWarnings under pandas 2.2.2; `metric_sum_pass_opportunities` docstring wrong.
10. `README` says dynamic event x/y "are not scaled to standard pitch size and require adjustment": I found them already centred and in metres consistent with the match's own pitch (|x| mostly <=52-53, some to ~56) and in possession-attacks-+x orientation; the "adjustment" needed is only the 104/106 vs 105 length when mapping to a 105x68 pitch and the orientation flip when combining with raw tracking [RUN partly; I did not test rescaling].
11. docs/: `docs/assets`, `docs/notebooks`, `docs/tools`, `docs/index.md`, `docs/src.md` are **symlink stubs** (9-16 byte text files on this Windows checkout), i.e. `mkdocs` only works on Linux/with symlinks. `mkdocs.yml` `site_url` github pages; `.github/workflows/deploy.yml` only builds/deploys docs with mkdocs-material + mkdocs-jupyter on push to main/master; no tests/lint.
12. `requirements.txt`: pandas pinned to 2.2.2, numpy/matplotlib/mplsoccer/kloppy/polars/humanize unpinned; `skillcorner==3.1` (API client) and `skillcornerviz` are listed but SKILLCORNER_USERNAME/PASSWORD are not needed for anything we use (client calls are commented out, but notebooks still instantiate `SkillcornerClient(username=None, ...)` at import; harmless offline? not tested). Venv in repo has numpy 2.4.6, matplotlib 3.11.2 (venv is Python 3.11 from WindowsApps) - newer than the notebooks were written for.
13. Tutorials mix three ways to normalise orientation (flip by team attack direction, flip by possession, kloppy `STATIC_HOME_AWAY`); `STATIC_HOME_AWAY` puts the home team attacking one fixed direction for both halves (not possession-relative).
14. Part7 limitations: top-10 outfield by time + 1 GK per team (subs excluded); `IntervalIndex` approach requires non-overlapping phases (true: 0 overlaps, 345/448 phases are contiguous with the next) [RUN]; frames outside any phase (ball out of play) are dropped.
15. Undocumented: 322 event columns (README documents only EPV and pressure); `frame_physical_start` and `interplayer_distance_start_physical` (a separate physical-data frame clock, mostly NaN); `fully_extrapolated` flag (True for 7,674 of ~35k possession/option rows - events built mainly from extrapolated tracking, consider filtering for defensive analysis); `is_player_possession_*_matched` flags; `image_corners_projection` per frame (polygon of the visible area of the broadcast camera - usable to know which players are really in view); `ball_data.z`; phase `x_start/y_start` etc.
16. `possession` in tracking: `{player_id, group}`; group is null during dead ball/out of play; `player_id` is null when ball is loose. 11,936 of the 43,458 non-empty frames in 1886347 have no possession group (dead ball).

## 7. Reuse vs rewrite (opinionated)

Reuse as-is / copy:
- Part4 orientation + metadata merge logic (but wrap in a function, use `encoding='utf-8'`, `team_id` keys, `playing_time.total.minutes_played`).
- `pose_loading`/`pose_orientation` patterns (frame conversion, gating philosophy) if we touch pose.
- mplsoccer pitch with `pitch_type="skillcorner"`; set real pitch length per match.
- Part5 `FuncAnimation` template (10 fps, `interval=100`) for defensive-moment clips.
- Part7 interval-index frame->phase join, hull/width/depth/height metrics (adapt to per-instance, not per-phase-mean).
- Metric definitions inside `DynamicEventAggregator` for on-ball engagements (got_goal_side, got_close, beaten_by_*, stop/reduce_possession_danger), but reimplement vectorised (groupby + named agg) so 20 matches run in seconds not minutes.
- `calculate_composite_zscores` (tiny) and `ranking_plot`/`plot_head2head` for presentation.
- HTML Tracking Viewer for quick QA of shape / tracking gaps; Events Explorer for sanity checking.

Rewrite:
- Loader (tidy long df per match: frame, period, player_id, team_id, x, y, is_detected, ball, possession_group; segment id for contiguous frames; filter period null).
- Speed/acceleration (segment-wise smoothing; none exists).
- PhasesOfPlayAggregator (multi-match, vectorised; or just use the 1:1 phase mapping).
- Any pitch-control / interception model (none in repo; build on tracking + smoothed velocities, restricted to frames where all 22 are present, weight detected players).

Avoid: `src/data/basic_loading.py` (import-time side effects), skillcornerviz bar/scatter for team-level pitch graphics, the OBR/passing aggregates as defensive evidence.

## 8. Verification ledger

Ran code on local data/venv: match inventory and file completeness (20/20); frame ranges/steps, empty-frame share, 22-players-per-frame, is_detected shares, period-null tails, pitch length by match; match.json fields; event vs tracking coordinate orientation test (3 event types, 954+987+595 events); phase 1:1 pairing and non-overlap; event column null patterns by type (all 20 matches pooled); aggregate shapes/values and per-match-average conclusion; `DynamicEventAggregator` and `PhasesOfPlayAggregator` execution/timing/multi-match failure; skillcornerviz signatures and constants; raw speed distribution.
Read only: notebook cells and saved outputs (Path 01/02/03/04/05), `src/visualization`, pose modules, HTML viewers (grep of functions), mkdocs/CI/requirements, README statements. Physical glossary fetched from the SkillCorner crunch.help page (summary by fetch tool; the page does not define per-match averaging).
Not tested: running notebooks end-to-end, kloppy remote load, network-dependent GitHub URLs, HTML tool runtime behaviour, event coordinate rescaling for 104/106 pitches.
