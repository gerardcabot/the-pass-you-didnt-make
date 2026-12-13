# GATE 4e / 4f: numbers promised (2026-12-13)

No outcome column, no res/*.npz and no verdict output were read for either number.

## (a) Phase B batches run on each commit (GATE 4e procedure item 6)

Sources: `ww3_phaseB.log` (resume markers), `ww3_run/commit.txt`, the per-batch logs `ww3_run/logs/B/m*_b*.log`
and the `logs/B/sens_*` logs.

Method. Each batch log appends a `<date> == <stage>` line per stage per launch, followed by the `/usr/bin/time` line.
Every resume runs all five stages again, but a stage whose outputs exist only skips (≤ 7.4 s per stage). The commit
that computed a stage is the commit of the launch where that stage first **completed**: it has a `real` line and the
next stage started, or for assemble, "possessions assembled" was printed. Commit windows come from commit.txt / the log:
e817612 from 2026-12-08 10:08, 606c239 from 2026-12-13 13:59:35, a048ba9 from 2026-12-13 20:15:55.

| commit | main phase B batches computed (point, x, r1, r2, assemble) | NW / N1 |
|---|---|---|
| e817612 (frozen) | 128 of 129: every batch except m1953632_b10 (2026-12-08 10:45 to 2026-12-13 ~04:00, launches of 12-08, 12-09 after reboot, 12-10 after disk-full skips) | none |
| 606c239 (GroupMax fix, 4e) | 1: m1953632_b10 (point 14:02, r1 14:43, r2 15:34, assemble 18:22 on 2026-12-13) | NW Mode 2 builds of 10 matches (18:23); NW build of 1953632 failed (KeyError rec_lag_frames, 4f); no NW scoring |
| a048ba9 (step2 fix, 4f) | 0 (every stage skipped, ≤ 7.4 s) | NW build of 1953632 (20:20) and NW scoring of all 11 matches (20:20 to 20:42); N1 builds and scoring of all 11 matches (20:42 to 21:12) |

Crash history: m1886347_b10 failed once at point on e817612 (12-09/10 launch) and then completed on e817612.
m1953632_b10 failed at point on e817612 (2026-12-11 12:26, GroupMax IndexError) and was computed on 606c239 only.
The ten 606c239 NW builds were reused on a048ba9 (1.5 s skip). GATE 4f proves they are identical for builds that have
the rec columns.

## (b) Frequency of the pre-existing limit (expected destination (0, 0))

Definition counted: an option row of the played receiver (v_fold row, `teammate_aims` at the scoring kernel
rho = `mid` = 0.7071, P centres = fold record q) for which every node of one trajectory (ground or lofted) of
`where_options.dest_aim(M, M.r_fold, "pc").all_nodes` has `inside` False. That is the condition under which
`inside_only` (rule `truncate`) leaves that trajectory empty and its exp_x/exp_y become 0.

Exact count, geometry only. One process per batch, run one after another, on a copy of the batch scratch, with the b0 (point-estimate)
bundle of the match's fold. Peak 0.6 GB, < 4 s per batch, 167 batches. Script:
`/private/tmp/claude-503/s/524461224645/scratchpad/offpitch_batch.py`.

| phase | batches | clones | release clones | limit hit: any clone | ground | lofted | release clones hit | receiver outside touchline/goal line: clones / release clones |
|---|---|---|---|---|---|---|---|---|
| A (pool) | 38 | 33,048 | 2,333 | **0** | 0 | 0 | 0 | 175 / 15 |
| B (validation) | 129 | 117,357 | 8,382 | **1** | 1 | 0 | 1 | 672 / 63 |

The one case is 8_839~50693 (match 1953632, batch 10, release clone, ground trajectory, receiver at y = -35.77 m). It is
the clone that crashed. No limit hit has the receiver inside the pitch. Most receivers off the pitch (847 clones) still
keep inside nodes on both trajectories. So the upper-bound proxy (63 phase B release clones) overstates the frequency by a
factor of about 60.

Scope. b0 bundle only: replicate bundles b1..B were not checked. I have not verified whether their fold q differs from b0's. The NW / N1 sensitivity
variants and the pilot were not checked. Clones = every clone of the batch plans (`clone_rows`), equal to the
plan's count in every batch.
