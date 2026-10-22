# 01 - SkillCorner PDF specs: mental map for Defensive Positioning

Sources (both downloaded OK, both dated 2025/02/16, read in full via `pdftotext -layout`):
- Dynamic Events CSV Specifications (89 pages) -> `<POSE_ROOT>\docs\dynamic_events_spec\spec.pdf`
- Phases of Play CSV Specifications (8 pages) -> `<POSE_ROOT>\docs\phases_spec\spec.pdf`

Legend: **[PDF]** = stated in the PDF. **[CSV]** = verified by me in the real CSVs (matches 1925299, 1996435, 2007448 for null rates; all 20 matches for headers/pitch size). **[Opinion]** = mine. **[Unverified]** = could not verify.

Caveat on extraction: the PDF tables lose the per-event applicability tick marks (OBR / PO / PP / OBE columns). I therefore derived applicability from the real null rates in section 7, not from the PDF.

---------------------------------------------------------------------------

## 0. One-paragraph mental model

`*_dynamic_events.csv` is one flat table (322 columns, identical header in all 20 matches [CSV]) holding **four event types**, all **generated around the ball carrier's "player possession" (PP)**: every passing option (PO) and every off-ball run (OBR) belongs to exactly one PP, and every on-ball engagement (OBE, the defensive event) belongs to exactly one PP. Most columns only apply to some event types (the rest are empty). `*_phases_of_play.csv` is a second, much smaller table (~420-490 rows per match) that segments the match into team-possession phases (build_up, create, finish... and their defensive mirror: high/medium/low block...). Each dynamic event carries its phase labels as columns too. Everything is derived from SkillCorner tracking v3 (broadcast-based, 10 fps, partly extrapolated) plus Wyscout events for matching.

---------------------------------------------------------------------------

## 1. Event types and subtypes

event_type / event_type_id [PDF + CSV counts from 3 matches, 14,703 rows]:

| id | event_type | what it is | rows (3 matches) | performed by |
|---|---|---|---|---|
| 8 | `player_possession` (PP) | Player in control of the ball (able to pass, shoot or carry), first touch to last touch. A one-touch = PP lasting one frame. Blocks/interceptions without control are not PP. | 2,922 | team in possession |
| 7 | `passing_option` (PO) | A teammate who is a highly likely pass target: receiver-model `passing_option_score` > 0.6 for >= 0.3 s. Also created whenever a player is actually targeted, regardless of score (then lasts 0.3 s, ending at the pass frame). Not detected in set pieces/restarts. | 7,525 | team in possession |
| 1 | `off_ball_run` (OBR) | Attacker run: lasts >= 0.7 s, speed > 4.2 m/s (15 km/h), on screen >= 0.5 s, and the runner is a PO during or within 8 frames of the run (or received a pass). Only during a PP (no set pieces/restarts). | 1,511 | team in possession |
| 9 | `on_ball_engagement` (OBE) | **Defensive event.** Out-of-possession player interacting with the ball carrier in a way that influences them (pressing/challenging or containing). Detected per frame by a GNN-LSTM trained on expert annotations. | 2,745 | team OUT of possession |

**Spec vs data mismatch:** the PDF's value list for `event_type` says `defensive_engagement`; the CSV actually says `on_ball_engagement` [CSV]. `event_subtype` is empty for PP and PO.

### OBR subtypes (ids 1-10) [PDF; counts CSV]
behind(1, 89), coming_short(2, 183), cross_receiver(3, 134), dropping_off(4, 165), overlap(5, 51), pulling_half_space(6, 35), pulling_wide(7, 115), run_ahead_of_the_ball(8, 417), support(9, 279), underlap(10, 43). The PDF only links to an external article for definitions; it gives no further definition of each run type. Give-and-go is restricted to: behind, cross_receiver, overlap, pulling_half_space, pulling_wide, run_ahead_of_the_ball, underlap, support (support only if it starts in attacking third and in half-space/centre).

### OBE subtypes (ids 11-15) [PDF; counts CSV]
| subtype | id | PDF definition | rows |
|---|---|---|---|
| `pressing` | 11 | Same as pressure but **within a pressing chain** (collective action) | 636 |
| `pressure` | 12 | "A defender applies direct pressure (moves forward or sideways towards the player in possession)". Singular action outside a pressing chain | 724 |
| `counter_press` | 13 | After a team loses possession in open play, a defender applies pressure within **3 s** of the turnover. Any engagement type is counted (pressure, recovery press, other) | 230 |
| `recovery_press` | 14 | "A defender runs backwards to attempt to apply pressure to the ball carrier." | 641 |
| `other` | 15 | Defender not directly pressuring: (a) attacker dribbles into a standing defender, (b) defender jockeying (moving backwards/sideways, goalside), (c) contested duel / defender already close when ball turned over, or intercepted-pass receiver already nearby | 514 |

Quote [PDF]: "Since we only define pressing within a chain, any actions that occur during a transition, finish or set play phase remain as a pressure."

Pressing chain [PDF]: two player possessions that receive a pressing / counter press / recovery press, within 4 s of each other (need not be consecutive). Only when attacking team is in **Build Up, Direct or Create** phase (not Finish, Transition, Chaotic, Set Play). A chain is broken by a fast break: "an attacker carries the ball forward >= 15m's and has less than 8 defenders ahead of them by the end of the carry". Chain end types: `regain` / `disruption`.
Published league averages per match (PL 2023/24 / Championship): pressing 212/203, pressure 242/222, counter press 78/74, recovery press 188/173, other 184/174 (the PDF table is garbled; this mapping of numbers to labels is my best reading [Unverified]; total ~904/846).
[CSV] consistency: all `pressing` rows have `pressing_chain=True`, all `pressure` and `other` rows False, counter_press 73%, recovery_press 18% in a chain.

### Affected line-breaking passing option (OBE-only enrichment) [PDF]
OBE rows say whether the defender affected a realistic line-breaking option: pass must be attempted (else treated as regain/disruption); valid option must be within **35 m**, inside the defensive structure, with **xP > 0.68**; defender is "influential" if goalside, close to the carrier and actively engaging before the option ends (tighter for recovery press). Rationale quoted: "due to defensive pressure, the player in possession often chooses a safer pass instead of exploiting the line-breaking option."

### Phase label "disruption" (event-level only)
Dynamic events can have phase `disruption` (id 14): the defender's own short possession (e.g. blocks a shot, fails to clear) that does not cut the overall phase. 144 event rows [CSV]; **never appears in phases_of_play.csv** (0 rows [CSV]), where that time stays in the parent phase (e.g. finish).

---------------------------------------------------------------------------

## 2. Column groups of dynamic_events.csv (322 columns)

Order in the CSV follows the PDF sections. Names verified against real headers (section 7). "Where populated" is from the real null rates, because the PDF tick marks were lost.

### 2.1 Basics / identity / time
`event_id` (unique per match only), `index`, `match_id`, `frame_start`, `frame_end`, **`frame_physical_start`**, `time_start`, `time_end`, `minute_start`, `second_start`, `duration`, `period`, `attacking_side(_id)`, `event_type(_id)`, `event_subtype(_id)`, `player_id/name/position(_id)`, `player_in_possession_id/name/position(_id)`, `team_id`, `team_shortname`.
- `frame_physical_start` **[PDF]**: OBE only. "Frame where the player initiates his physical activities (going above 15 km/h). It is necessarily prior to the start_frame. If the player does not reach 15 km/h prior to frame_start and maintains it up to frame_start, it is equal to frame_start." Motivation: some engagements start far away (recovery press). **[CSV]**: populated only on OBE (0% null) and empty for all other types; <= frame_start always; equal to frame_start in 63% of OBEs.
- OBE's `distance_covered` and `speed_avg` are computed from `frame_physical_start` to `frame_end`; other events from `frame_start`.
- Position ids [PDF]: 1 GK, 2 LB, 3 LWB, 4 LCB, 5 CB, 6 RCB, 7 RWB, 8 RB, 9 LDM, 10 DM, 11 RDM, 12 LM, 13 CM, 14 RM, 15 AM, 16 LW, 17 RW, 18 LF, 19 CF, 20 RF.
- `team_id`/`player_*` always refer to the **performer** (for an OBE, the defender); `player_in_possession_*` is the ball carrier.
- Time columns: PDF says "recorded to the millisecond ... second period starts at 00:45:00"; real values look like `00:02.9` (MM:SS.d). Use frames, not strings. [CSV]

### 2.2 Event location (start/end)
`x_start,y_start,x_end,y_end`, `channel(_id)_start/_end`, `third(_id)_start/_end`, `penalty_area_start/_end` for the **performing player**. Channels: 1 wide_left, 2 half_space_left, 3 center, 4 half_space_right, 5 wide_right. Thirds: 1 defensive_third, 2 middle_third, 3 attacking_third. Coordinates: metres, centre of pitch = (0,0). See section 4 for orientation caveats.

### 2.3 Associated events
`associated_player_possession_event_id / _frame_start / _frame_end / _end_type(_id)` (pass / shot / clearance / foul_suffered / possession_loss / unknown), `associated_off_ball_run_event_id / _subtype(_id)`. OBE rows have an associated PP 100% of the time [CSV]. Key link for joining defenders to the possession they engaged.

### 2.4 Game state and phases (on every row)
`game_state(_id)` (winning/losing/drawing from the performer's team viewpoint, at event start), `team_score`, `opponent_team_score`, `phase_index` (joins to phases_of_play `index`), `player_possession_phase_index` (PP only), `first/last_player_possession_in_team_possession`, `lead_to_different_phase`, `issued_from_different_phase`, `n_player_possessions_in_phase`, `team_possession_loss_in_phase`, `team_in_possession_phase_type(_id)`, `team_out_of_possession_phase_type(_id)`, `current_team_(in|out_of)_possession_(next|previous)_phase_type(_id)`.
- [PDF] "The phase of play attributed to a player_possession event corresponds to the phase of play at the end of that player_possession." PO/OBR inherit the phase of their associated PP. (An OBE's phase is not explicitly specified; [CSV] shows OBE phase labels = possession team's phase, e.g. defender rows with `team_out_of_possession_phase_type = low_block` are the defender's own phase.)
- The `current_*_next/previous_*` columns give phase before/after for sequencing; PDF warns the next/previous phase can be an in- or out-of-possession type depending on whether possession changed.

### 2.5 Event start / end type
`game_interruption_before/after(_id)` (corner_for/against, free_kick..., goal..., goal_kick..., penalty..., throw_in...), `start_type(_id)` (pass_reception, pass_interception, keep_possession, recovery, set-piece receptions/interceptions, unknown), `end_type(_id)` (pass, shot, clearance, foul_suffered, possession_loss, unknown, direct_regain, indirect_regain, direct_disruption, indirect_disruption, foul_committed), `pass_angle/direction/distance/range_received`, `pass_outcome(_id)`, `targeted_passing_option_event_id`, `high_pass` (ball > 1.8 m during the pass; for incomplete passes only TRUE or None).
- [PDF changelog] game_interruption_before/after were **inverted in older versions and corrected** in this version (2025-02-16). If you ever see an older file, beware.

### 2.6 Outcome flags - **the defensive-evaluation block (OBE-only, [CSV] 0% null on OBE)**
`lead_to_shot`, `lead_to_goal` (shot / goal within 10 s after event end), `targeted`, `received`, `received_in_space` (nearest opponent >= 3 m at reception) and the key ones:
- `possession_danger` - "TRUE if the Team in possession EPV is above 3% for at least one frame between the start of the engagement and the end of the player possession."
- `beaten_by_possession` - defender beaten by the carrier while on-ball.
- `beaten_by_movement` - defender beaten by the carrier before he received the ball: "TRUE if the player fails to prevent a significant increase in the chances of scoring of the opponent team between the last pass and its reception, despite being positioned to control the receiving player at some point." Can be cancelled by attenuating circumstances (2v1, stronger goalside position, non-threatening reception such as a header).
- `stop_possession_danger` - "defending annihilated a situation where the attacking team had high chances of scoring": high chance at end of possession and it finishes by an intercepted pass or regain with the defender close.
- `reduce_possession_danger` - "TRUE if the team in possession chances of scoring decreases significantly from its peak value to the end of an opponent's possession, and the defender is positioned goal-side and close (within 5 meters) or very close (within 2.5 meters) at the end of the possession. The possession must not end with a shot."
- `force_backward` - "TRUE if the player in possession was forced to play a backward pass due to the defensive engagement. In particular, the chances of the player in possession regressing need to grow significantly (+30% in percentage point) near the end of his possession and the player applying the engagement needs to be either very close or goalside."
- Wording caveat: the PDF text for `beaten_by_possession` and `stop_possession_danger` is interleaved by the extraction; I paired definitions to names using the model table (section 5) and the CSV; pairing is confident for the first/last two, **[Unverified]** for exact boundary of beaten_by_possession vs stop_possession_danger.
- Base rates [CSV, match 1925299, n=936 OBE]: possession_danger 32%, force_backward 6.6%, reduce_possession_danger 3.7%, stop_possession_danger 1.5%, beaten_by_possession 1.0%, beaten_by_movement 0.7%. These "beaten/stop" flags are very rare; `possession_danger`, `force_backward` have usable volume.

### 2.7 Physical
`distance_covered`, `trajectory_angle`, `trajectory_direction(_id)` (forward/backward/sideway left/right; forward = -45..+45 deg), `in_to_out`, `out_to_in` (sideways movement 22.5-157 deg abs angle plus centre->half-space->wide or reverse; None if < 2 m covered), `speed_avg` (km/h while detected, needs >= 5 detected frames, filtered), `speed_avg_band(_id)`: jogging < 15, running 15-20, hsr 20-25, sprinting > 25 km/h.

### 2.8 Player-in-possession details (PP/PO/OBR; mostly empty on OBE)
`location_to_player_in_possession_(id_)start/end` (ahead/same_line/behind with +-3 m on x), `distance_to_player_in_possession_start/end`, `player_in_possession_x/y/channel/third/penalty_area_start/end`, `passing_option_at_player_possession_start`, `xloss_player_possession_start/end/max`, `xshot_player_possession_start/end/max` (from progression GNN-LSTM). **[CSV] `xloss_*` and `xshot_*` are 100% null on player_possession in match 1925299** (documented in PDF but empty here - check other matches before use [Unverified for the other 19]).

### 2.9 Pressure/difficulty block (README only, NOT in the PDF)
16 columns: `overall_pressure_start/_end`, `reception_difficulty_start`, `space_constraint_start`, `time_to_impact_start/_end`, `passing_option_ease_start/_end`, each with `*_id` 1-5 (1 = least constrained). README: "populated on `player_possession` rows only". Labels: overall_pressure in {no, low, medium, high, very_high}_pressure; others very_easy/easy/medium/hard/very_hard. **No official definition of how they are computed** [Unverified]. [CSV] about 11% null on PP, 100% null elsewhere. Use `overall_pressure_*` as the PP-level "how pressed was the carrier" measure (separate from OBE events).

### 2.10 EPV block (README only, NOT in the PDF)
12 columns on PP rows only: `possession_epv_for_start/_end`, `possession_epv_against_start/_end`, `possession_epv_delta_for/_against`, `possession_epv_total`, `pass_reception_epv_for/_against`, `pass_epv_delta_for/_against`, `pass_epv_total`. PDF only mentions the underlying model in prose: "Expected Possession Value (GNN-LSTM): Determine the chances for a team to score within the next 90 seconds or before the ball goes out of play" (feeds possession_danger, beaten_by_*, stop_/reduce_possession_danger). [CSV] values small: for-start mean 0.032, against-start 0.017; 3.7%-19.5% null depending on column on PP.

### 2.11 Player targeted (receiver of the final pass, or the OBE's target)
`player_targeted_id/name/position(_id)`, `_x/_y_pass`, `_channel/_third/_penalty_area_pass`, `_x/_y_reception` etc., `_distance_to_goal_start/_end`, `_angle_to_goal_start/_end`, `_average_speed`, `_speed_avg_band`, `speed_difference`, `player_targeted_xpass_completion`, `_difficult_pass_target` (xP < 0.65), `_xthreat`, `_dangerous` (xThreat > 2%), `interplayer_distance(_range/_start/_end/_min/_start_physical)`, `close_at_player_possession_start`, `interplayer_angle/direction`, `angle_of_engagement`, `goal_side_start/_end`.
- For OBE the "player targeted" = the ball carrier being engaged. OBE-specific meanings [PDF]:
  - `interplayer_distance_start` = defender-to-carrier distance at event start; `_end` at end; **`_min`** = minimal distance during the event while carrier has the ball; **`_start_physical`** = distance when the defender starts his physical activity (= how far away the press began).
  - `close_at_player_possession_start` = "TRUE when the defender is at less than 1.5m and goalside at player possession start"; None if the engagement does not overlap with the PP start.
  - `angle_of_engagement` = angle between defender speed and target speed at start.
  - `goal_side_start/_end` = "TRUE if the (active) player is closer to the center of his goal than the player targeted".
- [CSV OBE medians]: interplayer_distance_start 6.1 m, _min 3.0 m, _start_physical 6.5 m (max 28 m).

### 2.12 Teammates and opponent context (all event types incl. OBE)
`last_defensive_line_x_start/_end` (x of the last defender), `delta_to_last_defensive_line_start/_end/_gain` (x-distance performer to last defender; negative if passed), **`last_defensive_line_height_start/_end/_gain`** ("Distance (in metres) between the last defender and its own goal"), `inside_defensive_shape_start/_end` (inside convex hull of opponent team), `n_teammates_ahead_start/_end`, `n_player_targeted_opponents/teammates_ahead_*`, `n_player_targeted_teammates/opponents_within_5m_*`, `separation_start/_end/_gain` (distance to closest opponent; >0 = more space).
- **Frame-of-reference trap for OBE rows** - see section 4.
- `last_defensive_line_height_*` exists on ALL event types, 0% null. For PP/PO/OBR it is the **opponent's** (defending team's) line height; for OBE rows it is in the defender's own frame (x offset sign differs, see section 4) [CSV].
- `inside_defensive_shape_*` and `separation_*` are 100% null on OBE rows [CSV].

### 2.13 Pass / passing option details
`pass_distance/range/angle/direction` (complete passes only), `pass_ahead` (target >= 3 m ahead on x), `passing_option_at_pass_moment` (was PO in the 0.5 s before pass = "decision frame"), `dangerous` (xthreat > 0.02), `difficult_pass_target` (xP < 0.65), `xthreat` (prob goal within 10 s after a successful pass), `xpass_completion`, `passing_option_score` ("likelihood that a player will be served the ball"; PO if >= 0.6), `predicted_passing_option`, `peak_passing_option_frame`, `n_simultaneous_passing_options`. For unserved options they are evaluated at the theoretical "passing moment" = frame (with score > 0.6) that maximises xReceiver x xPass x xThreat.

### 2.14 Line breaks (PP and PO; only when defence is "organised")
`organised_defense`, `defensive_structure` (e.g. 442, 4231, 532 - dynamic, not the nominal formation), `n_defensive_lines`, `first_line_break(_type)`, `second_last_line_break(_type)`, `last_line_break(_type)`, `furthest_line_break(_type)` (type: through / around, plus ids), `n_opponents_ahead_player_in_possession_pass_moment`, `n_opponents_ahead_pass_reception`, `n_opponents_bypassed`. Details in section 5.

### 2.15 Player-possession specifics
`one_touch`, `quick_pass` (< 1 s and ends in pass, not one-touch), `carry` (>= 2 m between start and end), `forward_momentum` (receives from back/side with opponent < 6 m at first touch, progressive result; only for PPs starting in centre/half-space), `is_header`, `hand_pass`, `initiate_give_and_go`.

### 2.16 Passing-option availability (aggregated onto PP rows)
`n_passing_options`, `n_off_ball_runs`, `n_passing_options_line_break`, `..._first_line_break`, `..._second_last_line_break`, `..._last_line_break` (no double counting: only the furthest broken line), `n_passing_options_ahead`, `n_passing_options_dangerous_difficult / dangerous_not_difficult / not_dangerous_not_difficult / not_dangerous_difficult`, `n_passing_options_at_start/_at_end` and `..._ahead_at_start/_end` (first/last 0.5 s; None if PP < 0.5 s).

### 2.17 Off-ball-run specifics (OBR)
`n_simultaneous_runs`, `give_and_go`, `intended_run_behind`, `push_defensive_line` ("TRUE if the last defender moves back at least 10 m back during the off-ball run"), `break_defensive_line` ("at least a frame when the player is 1 meter behind the last defender" within end_time +-1 s), `passing_option_at_start`. The last three apply only to subtype `behind` (94% null on OBR, [CSV]). `n_opponents_ahead_start/_end/n_opponents_overtaken` (goalkeeper excluded).

### 2.18 On-ball-engagement specifics (OBE)
`affected_line_breaking_passing_option_id` (event id of the best line-breaking PO, highest receiver score, not difficult), `affected_line_break(_id)` (furthest line affected), `affected_line_breaking_passing_option_attempted`, `..._xthreat`, `..._dangerous`, `..._run_subtype(_id)`, `pressing_chain` (bool), `pressing_chain_length`, `pressing_chain_end_type(_id)` (regain / disruption), `pressing_chain_index` (sequential chain id in the match), `index_in_pressing_chain`, `simultaneous_defensive_engagement_same_target` (# overlapping engagements on same carrier), `..._rank`, `consecutive_on_ball_engagements` (TRUE if same player had another OBE in preceding 4 s).
[CSV] on OBE: `pressing_chain_length`/`index` null 65%; `pressing_chain_end_type` 85% null ("None ... if the team in possession kept possession without any interruption"); `affected_line_break*` null 92% (so only ~8% of OBEs have an affected line-break option).

### 2.19 Data matching / quality
`is_player_possession_start_matched`, `is_player_possession_end_matched`, `is_previous_pass_matched`, `is_pass_reception_matched`, `fully_extrapolated` ("TRUE if the player is never detected in the video during the whole event meaning that his position is totally predicted by our extrapolation model"). `fully_extrapolated` is populated on PP and PO only [CSV], not OBE/OBR. Quote [PDF]: "If we are not able to match any of these, the quality of the data associated with these particular moments can be lowered."

---------------------------------------------------------------------------

## 3. Phases of play (phases_of_play.csv and the phase columns on events)

Rules [PDF]: phases are only defined while ball is in play (no phase when out of play); every in-possession phase has a paired out-of-possession phase; concurrently describes both teams.

| In possession (id) | Out of possession (id) | Definition [PDF, quoted/abridged] |
|---|---|---|
| build_up (0) | **high_block (10)** | "The ball is in the team's own third; the ball carrier is under pressure or the opposing players are positioned and stay very high." |
| create (1) | **medium_block (9)** | "default phase, typically near the middle third. However, it can also take place: in the team in possession defensive third, if the ball carrier is not under pressure, or in the team in possession attacking third, if the defending team's last defensive line is positioned away from its penalty area." |
| finish (2) | **low_block (8)** | "The ball is in the final (attacking or defending depending on point of view) or middle third; the defensive line is close to the penalty area, with established possession for at least 1 second." |
| direct (6) | defending_direct (15) | Starts with a long ball pass (32+ m along x, not a switch of play) from own half targeting a player near reception; lasts until reception. |
| quick_break (3) | defending_quick_break (12) | Starts with regaining possession **in the opponent's half**, followed by rapid progression. |
| transition (4) | defending_transition (11) | Starts with regaining possession **in own half**, followed by rapid progression. |
| set_play (7) | defending_set_play (13) | Corners, free kicks, long throw-ins into the box. Ends when: opposition establishes clear possession; ball cleared to defending team's half; ball out of play; or 20 s after the set piece. |
| chaotic (5) | chaotic (5) | Short contested possession. To avoid being chaotic a phase must have >= 3 passes with <= 1 header, **or** >= 5 s of possession. "Clearances under pressure are always considered chaotic." Excludes quick free kicks in own half or any free kick without a cross within 10 s unless in a wide channel (those start build_up/create/finish). |
| disruption (14) | disruption (14) | Event-level only (see section 1). Not a phase row. |

Note the unusual id gaps: no id 14 for phases-csv, defending_direct is 15 (spec prints these in the table).

**Block terms are possession-team-relative**: the defending team's block is determined mainly by where the ball is, whether the carrier is under pressure, and the height of the last defensive line - it is not a pure shape/compactness classification.

**Detection rules [PDF "How It Works"]:**
1. Player with possession => their team in possession.
2. Two consecutive PPs by team A => A keeps possession between them.
3. Possession changes team at the start of the other team's PP.
4. No events (player possession, set piece or goal) for > 30 s => ball considered out of bounds.
Then team possession is cut into sequences, each labelled with one phase using: PP events, ball tracking (esp. which third), player tracking (is carrier under pressure -> build_up; last defensive line height), and set-piece/goal data.

**Disruption** [PDF]: "when a defender blocks a shot and unsuccessfully attempts to clear the ball, allowing the attacking team to regain possession and resume their finish phase. We don't want to cut phases of play due to these short interruptions."

**phases_of_play.csv columns [PDF + CSV verified, 41 columns]:** `index, match_id, frame_start, frame_end, time_start, time_end, minute_start, second_start, duration, period, attacking_side(_id), team_in_possession_id, team_in_possession_shortname, n_player_possessions_in_phase, team_possession_loss_in_phase, team_possession_lead_to_goal, team_possession_lead_to_shot, team_in_possession_phase_type(_id), team_out_of_possession_phase_type(_id), x_start, y_start, channel/third/penalty_area_start, x_end, y_end, channel/third/penalty_area_end` plus the shape columns:
- `team_in_possession_width_start/_end`, `team_in_possession_length_start/_end`, `team_out_of_possession_width_start/_end`, `team_out_of_possession_length_start/_end` - PDF descriptions are only "Width of the attacking team at phase start" etc.; **the PDF does not define width/length** (extent along y / x? convex hull? bounding box? outfield only?) [Unverified]. Typical [CSV, match 1925299]: defending width 20-58 m, length 14-80 m. Looks like bounding-box style extents (width = y-range, length = x-range) but this is my inference, **not stated**.
- PDF typo: `x_start` is described as "x coordinate of the ball at the start" and `x_end`/`y_start` descriptions similarly garbled; they are the **ball** position at phase start/end (my reading [Unverified]); `penalty_area_*` is in the **out-of-possession team's** penalty area.
- [CSV, match 1925299 defending phase mean length/width]: high_block length 59.1 / width 35.6; medium_block 52.1 / 34.0; low_block 42.7 / 31.4; defending_set_play 15.7 / 20.3 (box-scrum shape) - so the shape columns are consistent with block depth, which is a nice sanity check of the block labels.
- [CSV] `period`, `duration`, and `time_*` follow the dynamic events format. Phases are contiguous mostly but gaps up to 1,618 frames exist (ball out of play).
- Phases do not carry formation, player lists, or defender positions. Only 8 shape numbers per phase.
- Spec says phases (like events) are only provided for matches with a quality index > 4 for players and ball and enough Wyscout matches.

---------------------------------------------------------------------------

## 4. Coordinates, scale and frame caveats

[PDF] "We consider that the center of the pitch coordinates are (0,0). Coordinates are expressed in metres."
[PDF] "We deliver every player orientation dependent attribute - except attacking_side and attacking_side_id - assuming the team in possession is attacking from left to right. It means that, for each period, we mirror the coordinates of the team that is actually attacking from right to left."
[README] "the x/y attributes of each event are not scaled to standard pitchsize and require adjustement".

What I verified [CSV + tracking]:
1. **Events are in real-pitch metres with no rescaling**: event x equals tracking x at frame_start (ratio ~0.999, sd 0.009 where |x|>30). Pitch sizes vary by match: pitch_length 104/105/106 (and `match.json` has `pitch_length`, `pitch_width=68` for all 20 matches). `last_defensive_line_x + last_defensive_line_height = pitch_length/2` exactly (52.0 / 52.5 / 53.0). So "not scaled" = a goal line is at +-52.0..53.0 depending on match; normalise x by pitch_length/2 (and y by width/2) if comparing across matches. Coordinates can exceed +-L/2 slightly (max |x| 55.9, |y| 39.8 in some matches; players beyond lines/extrapolation).
2. **Mirroring is per performer for OBE, per possession team for others (!).** For PP/PO/OBR the performer is the team in possession, so "possession team attacks +x" holds. For **OBE the coordinates are mirrored so that the DEFENDER's own team attacks +x** (i.e. the opposite of the spec statement): in OBE rows, `attacking_side` equals the defender's team side (100% in match 1925299, never the possession team's), and `x_start,y_start` equal raw tracking (x,y) when that side is left_to_right and equal (-x,-y) when it is right_to_left (97% / 0% direct match and median error 0.19 m for the flipped version). Hence for OBE the defender's own goal is at x = -L/2 and `last_defensive_line_x_start + last_defensive_line_height_start != L/2` (it satisfies x - height = -L/2 instead) [CSV]. **To put a defender and the ball carrier in one frame, flip the OBE x,y (x -> -x, y -> -y), or use tracking directly.** `player_in_possession_x/y_*` and `distance_to_player_in_possession_*` are 100% null on OBE rows, so you cannot read the carrier position from the OBE row; take it from the associated PP row (`associated_player_possession_event_id`) or from tracking.
   Flag: I verified with match 1925299 (full tracking comparison) and the sign relation of line-height columns on that match; **[Unverified] on the other 19 matches**, though headers are identical.
3. `attacking_side` always describes the performing player's team (PDF: "Attacking side of the team of the player"), not the possession team.
4. **Frames:** `frame_start` / `frame_end` index the tracking file's `frame` field (10 fps; tracking frames 10..61300 in 1925299, period 2 starts at frame 30250). 100% of event start/end frames exist in the tracking file [CSV]. `duration` ~ (frame_end - frame_start)/10 (mean abs error 0.08 s, max 4 s). Spec: tracking is "SkillCorner extrapolated tracking data" - positions of non-visible players are model-extrapolated (`is_detected` False in tracking; `fully_extrapolated` on events).
5. **Events <-> phases:** `phase_index` in events joins `index` in phases (100% matched). Phase type agrees in 99.1% (the rest are 'disruption' events inside a finish/set_play phase). 89% of event start frames lie inside their phase's frame range (11% are outside because PPs are labelled with the phase at their END, and PO/OBR start before/after their PP), 99.6% of event end frames are inside.
6. **Events <-> tracking:** join on frame; use `frame_physical_start` for OBE start of defensive run; for PO use `peak_passing_option_frame` as the (theoretical) passing moment.
7. Events with `fully_extrapolated` or unmatched flags should be treated with lower confidence.

---------------------------------------------------------------------------

## 5. How fields are computed / known limitations (quotes)

Data quality [PDF]: "Many Dynamic Event attributes are derived either directly from tracking data or through machine learning models using tracking data as input. Hence the quality of Dynamic Events depends on the quality of SkillCorner Tracking v3." Factors: "Video feed quality ... (such as close-ups, replays, and players moving out of the camera's field of view)", camera location, ability to detect player/ball/jersey. Events only provided for matches with quality index > 4 and sufficient Wyscout matching.

Models [PDF table]:
- Receiver model -> passing_option_score; threshold 0.6.
- xThreat -> `xthreat`, `dangerous`: "Probability for a goal to happen within 10 sec if a given player was to be the target of a complete pass at a given frame" (threshold 2%).
- Pass completion GNN -> `xpass_completion`, `difficult_*` (< 0.65).
- Run classification -> OBR subtype.
- OBE detection + classification (GNN-LSTM) -> OBE event/subtype.
- Expected Possession Value (GNN-LSTM): "chances for a team to score within the next 90 seconds or before the ball goes out of play" -> possession_danger, beaten_by_possession, beaten_by_movement, stop_possession_danger, reduce_possession_danger.
- Progression model (GNN-LSTM) -> force_backward, xloss_*, xshot_*.

Merging rules [PDF]: two POs / OBRs / OBEs of the same player within the same PP with < 0.5 s gap are merged into one. Events < 5 frames use the 5 frames leading to the end for speeds/angles. One-touch PO windows extended by 2 frames each side.

Empty values [PDF]: "Several attributes including speed_avg, xy coordinates, or passing_option_score, xthreat, xpass_completion can sometimes be empty ... (e.g. when there is a very long close shot we don't provide tracking data after 10 sec) or, due to low confidence in the data (in particular for speed_avg)." speed_avg needs >= 5 detected frames; example match: valid speed_avg for 91.6% PP, 71.2% PO, 97.9% OBR. [CSV OBE: 1.1% null.]

Defensive structure / line breaking [PDF]:
- "We use the terminology defensive structure and not formation to reflect that these structures can be dynamic and evolve significantly during the same play."
- Templates exist for 11-player and 10-player (red card) defences; "In case of 2 missing players we don't detect any defensive structure".
- The structure is the template best fitting defenders' positions during the pass (or at the passing moment; for unserved POs, positions between passing moment and +1 s).
- A model decides `organised_defense` ("how structured the defending team is using features like the speeds of the players and how well the defending team's structure fits a template"). It rules out counter attacks, chaotic phases and highly disorganised units. If False, no structure or line breaks are given.
- A **line = a block of 2 or more players** in the structure; last line = closest to own goal, second-last = next, first = furthest from own goal (if >= 3 lines). Lines are polylines linking the players, not straight horizontals: "breaking a line does not necessarily mean surpassing the deepest defender".
- Line broken if ball is on one side at the pass frame and the other side at reception (through or around), then a ML filter removes irrelevant ones (very high angle bypass, through two defenders 30 m apart, very short pass...). For unserved options a ball trajectory is inferred from player speed/trajectory; validated on actual successful passes with "an accuracy of 95%".
- Over-the-top not detected: only `high_pass` (ball > 1.8 m) as a hint.
- Limitation quote: "We have been asked several times whether we could predict if a pass would be played over a line. As of now we are not confident with predicting it accurately."

Pass-range buckets: short < 15 m, medium 15-30 m, long > 30 m. Direction relative to attack: forward -45..45, sideways 45..135 (left) / -135..-45 (right), backward beyond +-135 deg. Ahead/same_line/behind: +-3 m on x.

Changelog items worth knowing [PDF]: OBE event added in the 2025/02/16 version; phases of play added; columns reordered; game_interruption_before/after bug fixed; off-ball runs now include cases where tracking could not be matched (see `is_player_possession_end_matched`); renames (e.g. `passing_option` -> `predicted_passing_option`, `opponents_ahead_start` -> `n_opponents_ahead_start`).

---------------------------------------------------------------------------

## 6. Most promising columns / phases for "Defensive Positioning" (OPINION)

1. **OBE rows (`on_ball_engagement`)** are the only truly defender-centric events (2,745 rows in 3 matches, ~900/match). Together with the tracking file they give defender position + target + timing. Best columns: `event_subtype`, `interplayer_distance_start/_min/_start_physical`, `close_at_player_possession_start`, `goal_side_start/_end`, `angle_of_engagement`, `frame_physical_start` (how far/early the press began), `speed_avg`, `distance_covered`, `trajectory_direction`, `pressing_chain*`. Why: they separate collective pressing from individual pressure from recovery/counter, and give geometric closeness and goalside status for a positioning model.
2. **Outcome flags on OBE** (`possession_danger`, `force_backward`, `reduce_possession_danger`, `stop_possession_danger`, `beaten_by_movement/possession`, `lead_to_shot`) as the "was this positioning good" label. Caveat: `beaten_*` and `stop_*` are very rare (<2%), so use `possession_danger`, `force_backward`, `reduce_possession_danger`, `lead_to_shot` for volume, and be wary these are model outputs based on EPV.
3. **`affected_line_break*`** (8% populated): which line-breaking option a defender took away; fits the "positioning cuts passing lanes" story. Low coverage.
4. **Phases: `team_out_of_possession_phase_type` + the out-of-possession width/length columns** (`team_out_of_possession_width/length_start/_end`) in phases_of_play.csv: the only team-shape measures delivered; block types (high/medium/low) as a context axis; `defending_transition`/`defending_quick_break` as moments when positioning breaks down. Caveat: width/length undefined in the PDF.
5. **`last_defensive_line_height_*`, `delta_to_last_defensive_line_*`, `push_defensive_line`, `break_defensive_line`** on PP/PO/OBR rows: how high the opponent's (here: the defending team's) back line is, and how runs interact with it; available on 100% of non-OBE rows. Use it to measure line height, and how it varies by phase/game state.
6. **Line-break columns on PP/PO** (`organised_defense`, `defensive_structure`, `n_defensive_lines`, `first/last/furthest_line_break`, `n_passing_options_*line_break`, `n_opponents_bypassed`): outcomes of the defensive shape from the attacker's viewpoint. Only available when `organised_defense` is True (~63% of PP in match 1925299), structure null on ~50% of PP.
7. **PP-level pressure/EPV**: `overall_pressure_*`, `space_constraint_start`, `time_to_impact_*`, EPV `possession_epv_*`, `pass_epv_*` give outcome and context per possession without defender identity; useful for aggregating defensive impact by team/phase. Undocumented methodology (README only).
8. `game_state` (+ scores) for conditioning (do teams sit deeper when winning?) and `team_out_of_possession_phase_type` for context. Both are 0% null.
9. Tracking (not in these PDFs) is needed for actual positions of all 10 defenders; events only locate the performer, the carrier (on PP/PO/OBR), and the last defender's x.

---------------------------------------------------------------------------

## 7. Validation against the real CSVs

Scope: headers of all 20 match folders under `opendata/data/matches` (README says 10 matches; **there are 20** match directories); null rates on 3 matches (1925299, 1996435, 2007448; 14,703 rows).

**Headers [CSV]:** identical in all 20 matches: 322 columns, same order as the PDF sections. Phases CSV: 41 columns, all PDF-listed attributes present.

**PDF-vs-CSV name differences / undocumented:**
- Every one of the 322 columns exists in the PDF except those below; the other 'misses' of my automatic token check (`index`, `duration`, `period`, `targeted`, `received`, `dangerous`, `xthreat`, `carry`, `n_opponents_ahead_player_in_possession_pass_moment`) are only because the PDF table wraps those names across lines (they are documented).
- **Not in the PDF at all (28 columns):** 16 pressure/difficulty columns (`reception_difficulty_start(_id)`, `time_to_impact_start/_end(_id)`, `space_constraint_start(_id)`, `passing_option_ease_start/_end(_id)`, `overall_pressure_start/_end(_id)`) and 12 EPV columns (`possession_epv_*`, `pass_reception_epv_*`, `pass_epv_*`). They are described briefly in the README only (the PDF predates them).
- PDF mentions names that are not CSV columns: `dangerous_run`, `xreceiver_score`, `difficult_target`, `target_average_speed`, `player_targeted_difficult`, `phase_id`, `physical_frame_start` (CSV: `frame_physical_start`), `start_frame`, `passing_options_break_first_line/middle_line/break_last_line` (CSV: `n_passing_options_first_line_break`, `..._second_last_...`, `..._last_...`), old names (`player_possession_frame_start`, `passing_option_start`, `simultaneous_runs`...) in the rename table. These are PDF-internal inconsistencies/old names; the CSV follows the current-name list.
- PDF `event_type` value `defensive_engagement` -> CSV `on_ball_engagement` (id 9).
- PDF time format `00:00:06.293` -> CSV `MM:SS.d` (e.g. `00:02.9`).
- PDF says `team_in_possession_phase_type_id` is `str` in one table row (typo); values are ints.
- Phases PDF: `index/match_id` description rows are shifted in the table (extraction artefact); `x_start` described as x of ball [Unverified].
- `xloss_player_possession_*`, `xshot_player_possession_*`: documented but **100% null on PP** in match 1925299 [CSV]. Not checked in the other matches.

**Event counts per match [CSV]:** ~4,300-5,200 rows (PO ~2,100-2,700, PP ~860-1,050, OBE ~790-1,030, OBR ~500). Phases ~383-490 rows per match.

**Null rates (% null) by event type, matches pooled [CSV]**; "-" = empty by design on that type (100%).

| column | PP | PO | OBR | OBE |
|---|---|---|---|---|
| frame_start / frame_end / game_state / phase types / phase_index / distance_covered | 0 | 0 | 0 | 0 |
| frame_physical_start | - | - | - | **0** |
| x_start, y_start | 0.1 | 0 | 0 | 0 |
| speed_avg | 3.8 | 17.8 | 1.1 | 1.1 |
| player_possession_phase_index | 0 | - | - | - |
| overall_pressure_start / _end | 11.2 / 11.3 | - | - | - |
| space_constraint, time_to_impact, passing_option_ease (start) | 11.2 | - | - | - |
| reception_difficulty_start | 13.9 | - | - | - |
| possession_epv_for_start / possession_epv_total / pass_epv_total | 3.7 / 4.7 / 19.5 | - | - | - |
| possession_danger, beaten_by_*, stop_/reduce_possession_danger, force_backward | - | - | - | **0** |
| pressing_chain (bool) | - | - | - | 0 |
| pressing_chain_length / index_in_pressing_chain | - | - | - | 64.9 |
| pressing_chain_end_type | - | - | - | 85.1 |
| affected_line_break / ..._xthreat | - | - | - | 92.1 |
| close_at_player_possession_start, goal_side_start, angle_of_engagement, interplayer_distance_start/_min/_start_physical, simultaneous_defensive_engagement_same_target, consecutive_on_ball_engagements | - | - | - | **0** |
| player_in_possession_x_start, location_to_player_in_possession_*, distance_to_player_in_possession_* | PP/PO/OBR populated | | | **100% null** |
| last_defensive_line_x/height_start, delta_to_last_defensive_line_start | 0.1 | 0 | 0 | 0 |
| inside_defensive_shape_start, separation_start/_end | 0 / 0.1 / 0.2 | 0 / 0 / 0 | 0 / 0 / 0 | **100** |
| organised_defense | 18.0 | 0 | - | - |
| defensive_structure / n_defensive_lines | 51.3 | 44.9 | - | - |
| first_line_break / last_line_break / furthest_line_break | 59.5 / 51.6 / 86.8 | 55.0 / 45.2 / 81.7 | - | - |
| n_opponents_ahead_pass_reception, n_opponents_bypassed | 18.0 | 0 | - | - |
| xthreat, xpass_completion, passing_option_score, dangerous | - | 0 | 0 | - |
| n_passing_options, n_passing_options_line_break | 0 | - | - | - |
| fully_extrapolated | 0 | 0 | - | - |
| push_/break_defensive_line, intended_run_behind (behind-runs only) | - | - | 94.1 | - |

Other facts: `game_state` has no nulls (drawing 49%, losing 28%, winning 23% of rows - note the two teams' perspectives are both included; shares are per row); in-possession phase counts by event: create 5,266, finish 4,606, build_up 2,204, chaotic 1,041, direct 471, transition 388, set_play 307, quick_break 276, disruption 144 (out-of-possession mapping 1:1: medium_block 5,266, low_block 4,606, high_block 2,204...). `overall_pressure_start` on PP: no 712 / low 590 / medium 703 / high 484 / very_high 105 (11% missing).

**Phase-level [CSV, match 1925299, 483 rows]:** create 160, chaotic 96, finish 95, build_up 66, direct 42, set_play 13, quick_break 9, transition 2. Possession lost within the phase: build_up 5%, create 28%, finish 45%, chaotic 81%, direct 74%. `team_possession_lead_to_shot`: finish 19%, quick_break 67%. 3.9% of phase rows (the first one) have null start geometry/shape, 0.6% null end columns.

**Not verified:** whether orientation findings hold on all 20 matches; the exact numeric thresholds quoted (read from the PDF only); skillcorner.crunch.help glossaries were not consulted (the PDFs downloaded fine, so no fallback was needed), so there is **no official definition of the pressure/EPV columns or phase width/length**; the applicability tick marks in the PDF tables (which event types each column applies to) were lost in extraction and replaced by empirical null rates.
