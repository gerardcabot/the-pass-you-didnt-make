# Video script: 1 minute (draft, 22-10-2026)

Format still to confirm (resolution, hosting, captions; see open questions at the end). Voice-over in English, about
140 words in total (≈ 2.3 words/s). All footage comes from the project's own tracking animations
(`pipeline/step5_animate.py`, `mplsoccer`); no broadcast video is used (the 2.0 rules reportedly forbid it without
written consent). Numbers in `{{…}}` wait for closed results.

| # | time | on screen | voice-over | material (reuse / build) |
|---|---|---|---|---|
| 1 | 0:00–0:08 | One pass played at half speed; freeze at the touch; the other nine passing lines fade in | "Every pass is a choice. We don't grade the pass he made. We grade the passes he could have made." | Reuse a v11 case GIF (`step5_v11` animations, after the v11.1 verdict) or a v8 example: `outputs/step5_v8_examples/ej1_1996435_8_131.gif`. Build: freeze-frame + fade-in of all option lines |
| 2 | 0:08–0:20 | Same frozen frame: each option labelled with P(success); the ball flight and the defenders' arrival simulated on one risky line | "For every teammate, a physical model simulates the ball and every player's run: how likely is it to arrive? It matches SkillCorner's xPass, AUC 0.905. {{TURN_TIME_LINE}}" | Build: option overlay on the same frame (P from `step3v7_option_psuccess`); one interception run drawn with the step 3 physics |
| 3 | 0:20–0:30 | Options recoloured by EV; ★ best option, ◆ chosen option | "Then what each pass is worth if it arrives, and what it costs if it doesn't. That gives each option an expected value." | Reuse the ★/◆ marking style of `outputs/step5_v8_examples/*.gif`; EV from `step5v5_option_outputs` |
| 4 | 0:30–0:40 | Head direction and ±60° view cone of the passer; an unscanned best option highlighted | "With body pose we can even ask: did he see it? In two matches, the option he chose was in view 94 % of the time; the alternatives, 72 %." | Reuse directly: a GIF of `outputs/step5_v8_examples/` (cone already drawn); the video uses the first row of its `cases.csv` with `chosen_scanned` True (`STEP5_V8_VIDEO_CASE_COLUMN`) |
| 5 | 0:40–0:52 | Profile figure of one player: decision with CI, risk appetite, support | "Add it up and every passer gets a profile: how well he chooses, how much risk he likes, and how much help he gets, always with its uncertainty. {{DECISION_SCORE_LINE}}" | `pipeline/build_profiles.py` output for `{{PLAYER_A}}` (example: `outputs/profiles_example/profile_4322.png`); slow zoom |
| 6 | 0:52–1:00 | Text card: the three honest limits + repo link | "Every test was pre-registered. Risk, perception and execution have limits, and the README says which. The pass you didn't make." | Build: title card. `{{V11_LIMIT_LINE}}` if the risk premium verdict changes the wording |

## Placeholders

- `{{TURN_TIME_LINE}}`: only if v9 adopts the learned turn time ("…and how long the passer needs to turn").
- `{{DECISION_SCORE_LINE}}`: D or O5 wording (v11.1 + owner decision).
- `{{PLAYER_A}}`: chosen by the rule in `docs/profile_spec.md` §6, not by its numbers.
- `{{V11_LIMIT_LINE}}`: from the v11.1 verdict.
- The headline case of scene 1: picked by a rule fixed before looking (e.g. the v11 animation draw, seed
  `STEP5_V7_SEED`), never cherry-picked by its score.

## Open format questions (check Discord before building)

- Length tolerance (exactly 60 s or ≤ 60 s), hosting (YouTube link as in 2026?), resolution, captions.
- Whether a GIF embedded in the README counts as one of the 2 figures.
- Whether screen recordings of code are expected (2026 Analyst template: "screen-recording video").

## As built (22-10-2026): `pipeline/make_video.py` → `outputs/figures/video_1min.mp4`

MP4 H.264, 1920×1080, 30 fps, 1 800 frames = 60.000 s, no audio (`python run_all.py --stages video`). There is
no voice-over: the voice-over text above became on-screen subtitles, shortened, and every number in them is copied
from `docs/README_draft.md` (which cites its source file). Timings, texts, zooms and typography are a configuration
block at the top of the script ([REGLA] of presentation). Verification frames (decoded back from the MP4, 60 % into
each scene, plus one inside the scene 4→5 fade): `outputs/figures/video_frames/`.

Adjustments to the draft table:
- **Scene 1 case**: `fig1_case.gif` (the README Figure 1 case; since 01-12-2026 2013725 / 8_380, an illustrative
  example chosen by the authors among the rule v6 candidates, `docs/notes/fig1_selection_rule.md`,
  `fig1_case_choice.csv`; the subtitle says so) instead of a v8 example, so scenes 1–3 tell one consistent story with Figure 1. Played at
  1.5× slow motion up to the last frame before the decision; the option lines then cross-fade in.
- **Scene 2**: no new overlay (no simulated interception run drawn): a zoom on the pitch of `fig1_case.png`, whose
  labels give every option's P. The subtitle uses the README numbers: AUC 0.905 where xPass exists, equal to xPass;
  turn time adopted, changes the best option in 9.2 % of passes (resolves `{{TURN_TIME_LINE}}`).
- **Scene 3** (01-12-2026, the authors' case): the full `fig1_case.png` (2013725 / 8_380) with its table: ★ #19 is
  best by EV (EV 0.100) and the coach's progress pick; the normal player's pass is #77; the chosen pass #32 is the
  coach's free-receiver pick (final 01-12-2026 definitions: the coach only considers options with EV at least the
  normal player's), EV cost 0.063 (README caption). EV formula written as in README Method 3. Turn time does not
  change the best option of this pass, so the figure has no turn-time line. Scene 2's zoom box was re-chosen for this
  figure so that no label box is cut.
- **Scene 4**: the GIF of the first case of the seeded draw in `outputs/step5_v8_examples/cases.csv` whose chosen
  option was scanned (`chosen_scanned` True, `STEP5_V8_VIDEO_CASE_COLUMN`), so the case shows what the narration's
  94 % describes (★ best-EV option not scanned, ◆ chosen and in view), cropped
  to the pitch to drop its Spanish title and footer. Perception figures: 93.9 % / 72.4 % of 1 433 passes (README;
  the draft's "94 % / 72 %" rounded them).
- **Scene 5**: `outputs/figures/fig2_profiles.png` (both profiles, then a zoom on F. De Vries), instead of
  `profile_4322.png`. `{{DECISION_SCORE_LINE}}` resolved as: score with a 95 % interval, 100 passers profiled,
  18 of 100 intervals exclude the mean, about 5 expected by chance (30-11-2026).
- **Scene 6**: text card with the pre-registration line (30-11-2026: amendments and later choices documented) and
  three limits (risk premium undetermined, perception 2
  matches, execution no per-player signal). `{{V11_LIMIT_LINE}}` resolved with the README wording ("undetermined").
  No repo link: the repository has no remote yet; add it to `CARD_LINES` when it exists.

Known imperfections: the small grey annotation lines inside fig2 (percentiles, footnotes) and the in-figure labels of
fig1 at full view are small at 1080p (headings, P/EV labels after the zoom and all subtitles are laptop-legible);
`outputs/step5_v8_examples/` is ignored by git, so the video stage needs those GIFs regenerated on a fresh clone.
