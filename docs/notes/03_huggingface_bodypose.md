# 03 - Hugging Face body pose dataset + what pose can do for defensive positioning

Scope: `SkillCorner/opendata-bodypose` (HF), `opendata/data/bodypose/*`, `src/data/pose_loading.py`, `src/features/pose_orientation.py`, tutorial 05, plus empirical checks on the two pose matches (1925299 Brisbane v Perth, 1996435 Sydney v Adelaide).
Convention: **[V]** = verified by me (number comes from a script/API call, reproducible), **[O]** = my opinion/inference, **[X]** = failed/not done.
Previous agent's coverage work (`outputs/pose_summary.csv`, `pose_by_period.csv`, `validate_pose.py`) was not redone.

Reproduce: `python -I pipeline/pose_extract.py` (streams both zips once, ~12 min, writes a compact dump to `<POSE_DERIVED_DIR>\pose_<id>.npz`, ~250 MB each, outside the repo), then `python -I archive/pose_analyze.py` (~1 min/match, writes `outputs/pose_*.csv` + `outputs/pose_analyze.log`) and `python -I archive/pose_align_scan.py` (`outputs/pose_align_*`). All use `opendata/.venv` Python.

---------------------------------------------------------------------------

## 1. The Hugging Face dataset

[V] via HF API (`/api/datasets/SkillCorner/opendata-bodypose`, `/tree/main`, `/refs`, `/commits/main`, `/discussions`; WebFetch summaries, so the card text itself is paraphrased, the numbers below are from the JSON):

| Item | Value |
|---|---|
| Repo files | exactly 4: `.gitattributes` (2,504 B), `README.md` (6,408 B), `raw/1925299.jsonl.zip` (623,408,231 B), `raw/1996435.jsonl.zip` (644,327,811 B) |
| Anything beyond the two matches? | **No.** No third match, no parquet/sample/metadata files in `main`. No other SkillCorner dataset on HF (author query returns only this one). |
| License | **MIT** (card metadata `license: mit`). Card text asks for credit to SkillCorner if used. Not gated. |
| Branches / tags | only `main` (no tags, no revisions). One bot branch `refs/convert/parquet` exists for the HF viewer (see below). |
| Commits | 5, all by `NanoSkillCorner`, 2026-09-08: initial commit, add card, upload 1925299, upload 1996435, **"Correct z-axis description and add limitations"** (head `a62e1ec1e3b82952042a7f7fa9dafd77c0e0822a`, 22:20 UTC). So the z caveat was added on release day, after upload. |
| Pin | `MANIFEST.json` says `hf_revision: main`. File SHA256 in manifest equals the LFS oids in the HF tree [V], so the files are unchanged since upload. To be safe, pin commit `a62e1ec1...`. |
| Downloads / activity | 538 downloads, 0 likes at fetch time; 1 open discussion = HF parquet-converter bot ("Conversion to Parquet"). No human issues. |
| Card self-description | "initial testing release", made by SkillCorner and PySport; coordinates metres, origin pitch centre; typical joint error 7-15 cm, torso and head better than extremities; z relative to player centroid; ~31% of player-frames have pose in one match. Matches the repo README. |

HF viewer / parquet: card metadata lists 100K-1M rows (tags) vs 1M-10M (cardData) and the viewer shows ~293k rows, i.e. a partial/auto conversion of nested JSON. [O] Not useful for analysis; do not use it. Not downloaded.

**Extra files worth downloading?** None exist. We already have both zips (<POSE_DIR>, checksum verified). Nothing >200 MB was downloaded by me.

Repo-side pieces (opendata): `data/bodypose/sample_1925299_phase406.jsonl.gz` (1.8 MB, one 12.3 s quick break, 309 pose frames), `MANIFEST.json`, README, `pose_loading.py` (loaders + 29-joint list + skeleton; `iter_match` streams the zip), `pose_orientation.py` (shoulder heading), tutorial `05_Body_Pose/Part1_...ipynb` (load sample, per-joint error bar chart with a 15 cm gate, skeleton plot, shoulder orientation + gating report). The tutorial only uses the one sample phase and never touches phases/roles/camera.

Record format [V]: one JSON line per 25 fps frame: `frame, timestamp, period, ball_data{x,y,z,is_detected}, possession{player_id,group}, image_corners_projection{8 floats}, player_data[{player_id,x,y,is_detected,joints|null}]`. `player_id` = `match.json` players[].id (22/22 matched in tracking; `trackable_object` does NOT match). player_data lists ~32 entries per frame (includes squad members not on the pitch / not detected).

---------------------------------------------------------------------------

## 2. What pose coverage actually is (the key finding for defence)

Previous agent: ~31-36% of player-frame slots have joints; ~98-99% of tracking-detected players have joints; ~1% of undetected ones do.
[V] Mine, same thing from a different angle: **pose coverage = detection coverage = "player is inside the broadcast camera's view"**. Of detected players at exact frames, 98.3-99.2% have joints in *every* role, phase, pitch band (table `outputs/pose_cov_by_*.csv`). So role/phase/side do not matter *given detection*; they matter only via who the camera sees. Detected players inside the `image_corners_projection` quadrilateral: 99.0% have joints (1 Hz sample); outside it 86% (the polygon is approximate: top corners are clamped at y=39, beyond the pitch).

Coverage over **all on-pitch players** (detected or not; on-pitch from match.json playing_time), exact 5 Hz frames inside phases [V] (`pose_cov_onpitch_*`):

| | 1925299 | 1996435 |
|---|---|---|
| Defending-team Central Defenders | 48.0% | 66.3% |
| Defending Full Backs | 54.5% | 74.5% |
| Defending Midfield | 78.5% | 85.4% |
| Defending Wide Attackers / CF | 80.1% / 78.3% | 84.8% / 71.3% |
| Defending GK | 22.8% | 24.9% |
| Attacking-team CB / GK | 49.5% / 15.5% | 60.0% / 20.0% |

By defending out-of-possession phase type, share of defending on-pitch players with pose [V]: low_block 84.7 / 84.4%, quick-break 75.6 / 78.2%, set_play 67.8 / 88.2%, medium_block 58.3 / 78.4%, chaotic 62.3 / 65.2%, **high_block 40.4 / 52.7%** (1925299 / 1996435).

By distance of the defender from its own goal line [V]: Central Defenders/Full Backs within 20 m of their goal: 90-95% have pose; at 20-40 m: 47-56% (match 1), 82-87% (match 2); at 40-60 m (high line): only 13% (CB, match 1) and 30% (CB, match 2). **Defenders far from the ball / on the weak side / holding a high line are the least likely to have pose** - a selection effect: pose is available where the broadcast is looking. Raw pitch y or x band alone shows no coverage gradient among *detected* players (all ~98-99%).

Camera geometry [V/O]: view corners say the main camera looks from the negative-y side (near corners y about -23 to -27, far corners clamped at +39). Intersecting the left/right image edges gives a ground-projected apex around (0, -69) in match 1 and (0, -78) in match 2 (valid for ~67-70% of frames) = camera on the touchline side at -y, behind the stand. [O] this is a rough ground projection, treat as ~10 m uncertain.

Sidedness: players of both teams are covered equally once detected; there is no "defending team" bias, but defending teams in low blocks are covered more because the camera follows the ball into their box.

Continuity [V]: continuous pose runs per player have median 7.9 s (m1) / 11.6 s (m2), p90 27-30 s; 98.6-99.4% of joint-frames sit in runs >= 2 s and 74-84% in runs >= 10 s. Gaps are long blocks (player leaves view), not flicker - so time series per player are usable in segments.

---------------------------------------------------------------------------

## 3. Orientation signals (what can be derived, how good)

Convention check [V]: `pose_orientation.py` forward = left->right shoulder axis rotated +90 deg, 0 deg = +x, counter-clockwise positive, raw pitch coordinates (not flipped per period). Against the running direction (pose-file xy over +-0.2 s, speed > 3 m/s) the circular bias is -1.4 / -2.4 deg and only 2.3% / 1.8% are flipped by >120 deg. So left/right labelling and sign convention are right in practice. All numbers 1925299 / 1996435.

| Signal (ground plane, 25 fps) | vs motion dir, speed>3 m/s: median abs diff, share <30 deg | notes |
|---|---|---|
| shoulder line (lShoulder,rShoulder) | 15.8 / 15.3 deg, 78 / 79% | joint error median 5.8 cm (best joints in the model); width 0.37 m so SNR is high |
| hip line (lHip,rHip) | **12.0 / 12.5 deg, 85 / 86%** | tracks the travel direction better than shoulders (shoulders twist with the gait); hip joint error ~9 cm, width 0.215 m |
| head: nose minus ear-midpoint | 31 / 32 deg, 48 / 47% | nose-ear horizontal offset only ~0.13 m vs head-joint error 7 cm: noisy |
| head: ear line rotated +90 | 29 / 29 deg, 52 / 51% | slightly better than nose-based; the two agree with each other within 2.2 deg (not independent: shared ears) |
| head: nose minus eye-midpoint | 38 deg, 40% | offset is only 2.6 cm vs 7 cm error: **do not use** |
| shoulder minus hip | median 11 deg, 95% <30 | torso twist is real and measurable |
| head minus shoulder | median 17 deg, p90 39 deg | head turns relative to torso: the "scanning" quantity |

Versus **ball direction** (ball < 25 m, error <= 15 cm, speed < 1.5 m/s so players are standing/jogging) [V]: head(nose-ear) median **18.8 / 16.2 deg, 66 / 70% within 30 deg**; shoulders 27.4 / 25.1 deg (54 / 57%); hip 28.7 / 26.7 deg. Random would be ~90 deg. For reference running direction vs ball direction (speed>3, <25 m) is 51 / 47 deg. [O] So head yaw is a real "looking at the ball" signal, better than torso for ball-orientation, despite worse noise; shoulder/hip are better proxies for body (travel) direction. The shoulder-vs-motion and head-vs-ball checks are consistency checks, not ground truth: true head yaw is unknown.

Near vs far half of camera distance: orientation quality differs by < 1 deg (`pose_orientation_*.csv`), i.e. no visible degradation with distance in the metrics available.

`pose_orientation.py` quality [V/O]:
- Gates: 15 cm gate keeps 97% of shoulder rows (almost non-binding); width gate 0.15-0.60 m never bites (ground-plane shoulder width p5-p95 = 0.34-0.40 m); so the five gates mostly cost nothing. Good defaults.
- No smoothing and no facing-vs-back disambiguation: it relies on the model's left/right labels (2% flips vs motion).
- Jitter [V]: second-difference noise of heading at 25 fps: shoulder median 1.2 deg (p90 3.7), hip 1.7 (5.6), head 1.7-1.9 (5.4-6.2). First difference median is 2.6-3.1 deg/frame (= ~70 deg/s) which is mostly real gait oscillation of the torso/head, not noise. [O] Raw turn rates are useless; use a >= 0.3-0.5 s window (a stride) before differencing, as the file itself warns.
- Position jitter [V]: second difference of midHip 1.2 cm, shoulder 1.2 cm, nose 1.5 cm, ankle 2.5 cm: positions are smooth. No 10 fps/interpolation signature (flat across frame mod 5); consecutive identical frames: 101 of 1.5 M. [O] Pose is genuinely estimated at 25 fps.

---------------------------------------------------------------------------

## 4. Joint quality

`p90_mae_cm` is a **predicted** error per joint (model output), not measured against ground truth [O]; I have no reference to validate it [X]. Per-joint median predicted error, 1925299 (1996435 within 0.5 cm) [V] (`pose_joint_error_*.csv`): neck 4.9, shoulders 5.6, ears/eyes 6.6-6.9, hips 7.1-7.4, nose 7.4, elbows 8.4, knees 10.1-10.4, **midHip 10.4 (nearly constant: p10 8.4, p90 10.4, probably a derived joint)**, ankles 12.6, wrists 13.4, heels 14.9, toes 15.1-15.4, thumbs 16.1-16.6, pinkies 17.1-17.6. Tails (p90): ankles ~20 cm, wrists 23-24, pinkies 33. Mean over all 29 joints per player-frame: median 11.7, p90 16.6 cm.

Versus distance to camera [V]: the predicted error barely changes (shoulders 5.6-5.8, head 6.9-7.6, ankles 12.7-13.6 cm, all-joint 11.4-12.4 cm across 30-120 m). Slightly higher at the closest and farthest bins. [O] The error field looks like a per-joint prior with weak input dependence, so it is a poor guide to "which frames are bad"; do not read it as measured accuracy.

z [V] (`pose_analyze.log`): contrary to the "relative to the player's centroid" caveat, z behaves like height above ground to first order: median nose 1.6 m, neck 1.5, midHip 0.9, knee 0.55, ankle 0.21 (ankle joint should be ~0.1), nose minus ankle 1.39 m (p5/p95 1.15/1.55). No drift with distance to camera. Outliers exist: match 1 z is capped at exactly 2.5 m (min -1.7); match 2 has values up to 8 m (min -0.8). [O] Fine for posture (head up/down, knee bend), not trustworthy for absolute height or jump/header detection; ground-plane xy is the reliable part, which is what orientation needs.

---------------------------------------------------------------------------

## 5. Alignment of pose xy and tracking xy ("minor misalignments")

[V] at the exact frames (pose frame % 5 == 0 = even tracking frame), tracking-detected players, pose-file `x,y` vs tracking-file `x,y` (`pose_align_lagscan_*.csv`): **median 20 cm (m1) / 17 cm (m2), p90 ~53 / ~40 cm, 2.8% / 1.4% beyond 1 m, max 36-52 m (ID/ghost rows)**. Independent of the player's speed (median 19.5-23 cm from 0 to 12 m/s), and minimal at zero time shift (scanning +-480 ms: error grows monotonically either side), so it is **not a timing lag**; it is a different position estimator. Tail rows (>1 m) mostly still have joints (70%).

Within the pose file [V]: pose-file `x,y` is ~3 cm from the mean of the skeleton joints and 7.5-7.7 cm from midHip (p99 23 cm). [O] So pose-file `x,y` is pose-derived (a skeleton centroid), not a copy of the tracking position; the README's "minor misalignment" is therefore ~17-20 cm median, ~40-55 cm at p90, and a ~1-3% tail of 1 m+ disagreements.

Joint anchors vs tracking xy [V] (`pose_alignment_*.csv`, detected, exact frames; median/p90 cm): mean of 15 joints 20/51 and 17/40; midHip 22/53 and 20/43; mean ankles 27/58 and 26/51. Along the direction of travel (speed>3): ankles lag -20 cm behind tracking, midHip -5 to -7 cm, neck/mean-joints about 0 to +4 cm. No directional bias towards/away from the camera (median radial 1-4 cm). [O] Recommendation: use tracking xy as the player's position (it is the filtered/official series) and use pose only for relative geometry (angles, joint-to-joint vectors, body-to-ball vectors); if you need a pose position use the mean of joints, never the ankles. Do not mix pose-file xy and tracking xy within a distance metric tighter than ~0.5 m.

Also [V] the `is_detected` flag in the pose file is True for 98.7% / 99.3% of tracking-detected rows, joints present for 98.1% / 98.7% of them, and 100% (m1) / 99.8% (m2) of players with joints are flagged detected (previous agent). Basically consistent.

Phase/period frames [V]: attacking_side vs raw tracking x - in both periods, when `attacking_side == left_to_right` the possessing team's mean x is *smaller* than the defending team's in 95-100% of phases (median 4.3-4.8 m), i.e. attackers move toward +x and the defenders' own goal is at +x. `right_to_left` mirrors. So phases/events can be put into raw tracking coordinates with `attacking_side` alone, in both periods (depth from own goal for defenders = 52.5 - x for L2R, 52.5 + x for R2L). Used for the depth table above.

---------------------------------------------------------------------------

## 6. Is there enough pose-covered defending data for a defensive analysis?

[V] Defending team = team out of possession in the phase; sampled at exact 5 Hz frames (= tracking frames that are even), `outputs/pose_defensive_sample_*.csv`. "back" = Central Defender + Full Back with pose; "outf" = outfield (no GK, no SUB-role) with pose.

| | 1925299 | 1996435 |
|---|---|---|
| Phases / minutes covered | 483 / 59.7 | 441 / 53.8 |
| frames with >=1 / 2 / 3 / 4 back-line players with pose | 67.6 / 53.5 / 46.3 / 31.0% | 82.8 / 72.6 / 66.9 / 47.9% |
| frames with >=3 / 5 / 7 outfield defenders with pose | 93.8 / 83.8 / 59.0% | 94.7 / 91.2 / 76.6% |

By defensive phase type (phases; % frames with >=3 back-line with pose; % frames with >=5 outfield with pose), 1925299 | 1996435:
- low_block 95 | 85 phases, 89% | 97%, 98% | 98%
- medium_block 160 | 153 phases, 30% | 76%, 83% | 95%
- high_block 66 | 81 phases, **4% | 14%**, 56% | 78%
- chaotic 96 | 72, 34% | 51%; defending_direct 42 | 21; defending_set_play 13 | 19; defending_quick_break 9 | 3; defending_transition 2 | 7.
- Phases with >= half of their frames having >= 4 outfield defenders with pose: low_block 93 | 85, medium 145 | 150, high 52 | 76, chaotic 91 | 69.

Verdict [O]: yes for an **outfield / compact-block** analysis (low and medium block: ~250 phases per match with enough defenders on camera most of the time; ~54-60 min of ball-in-play per match, so a few hundred defensive sequences total). Weak for **back-four line height / offside-line / high-block questions**: in high_block only 4-14% of frames show 3+ defenders with pose, and the missing ones are systematically the far/weak-side defenders. Anything that needs all ten outfield players simultaneously will be small (7+ outfield with pose: 59% / 77% of frames). Only two matches, one league: no generalisation claims. Design implications [O]: use per-player conditioning on pose availability (individual defender vs the ball/man), not whole-line features; report coverage next to every metric; compare defenders only against other pose-covered situations (selection bias toward the ball side).

---------------------------------------------------------------------------

## 7. Ideas that the data supports for "Defensive Positioning" [O]

- Defender body orientation relative to ball and to the opponent they mark (hip line for travel intent, head yaw for scanning/ball-watching). Head-turn = head minus shoulder (median 17 deg, p90 39 deg) as a "scan rate" over >=0.5 s windows.
- Back-foot/open vs closed stance at the moment of a pass or a run-in-behind (use event frames: each tracking event frame is a pose frame x2.5; pose exists only if the defender is in view).
- Torso twist and head angle differences between defenders at the same moment (who is ball-watching vs line-watching).
- Use pose for orientation, tracking for position; smooth headings; gate on both-joint predicted error (<= 15 cm removes ~3% shoulder rows, ~5% hip rows).

---------------------------------------------------------------------------

## 8. Limits, caveats, failures

- [X] I could not validate `p90_mae_cm` or the heading against any ground truth; head-yaw quality is judged only by consistency with ball direction.
- [X] The camera position is estimated from `image_corners_projection`; ground-projected apex only (edges are clamped at y=39), "distance to camera" bins are approximate.
- [X] WebFetch returns summaries of the HF card/API pages, not raw text; numbers (sizes, oids, commits) were cross-checked against `MANIFEST.json`, which matches exactly.
- Heading vs motion uses pose-file xy over +-0.2 s (tracking-derived velocities would differ slightly); only exact-frame (5 Hz) subsets are used for phase joins, so phase counts are 5 Hz sample counts (x2 seconds/5).
- On-pitch status relies on `playing_time.total.start_frame/end_frame` of match.json; role per player is the single role listed in match.json (constant over the match).
- Pose frames 0..~36 have no joints (first pose 26-36); 47 trailing frames have no players (period null) - from previous agent's CSVs.
- z outliers (cap 2.5 m in match 1, up to 8 m in match 2) not cleaned.

Outputs written (in `outputs/`): `pose_analyze.log` (full log), `pose_cov_*_{id}.csv`, `pose_inview_{id}.csv`, `pose_joint_error_{id}.csv`, `pose_error_by_cam_dist_{id}.csv`, `pose_orientation_{id}.csv`, `pose_jitter_{id}.csv`, `pose_alignment_{id}.csv`, `pose_align_lagscan_{id}.csv`, `pose_align_scan.log`, `pose_defensive_sample_{id}.csv`.
