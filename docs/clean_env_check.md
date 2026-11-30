# Clean-environment check

What a judge does on a machine that has never seen the project: fresh clone, fresh environment, data download,
`run_all.py --fast`, then the public API on a fast-mode match. Run it before every submission tag. Nothing here reads
the author's `.env`, `outputs/` or caches.

## Requirements

- Python 3.11 and [uv](https://docs.astral.sh/uv/) (the README's installer). `pip` works too:
  `python3.11 -m venv .venv && .venv/bin/pip install -e ".[test]"`.
- `git`. `git-lfs` is optional: without it `data/download.py` fetches the 20 tracking files over HTTPS from GitHub and
  checks each against the size and SHA-256 of its LFS pointer.
- About 5 GB of disk (opendata 2.0 GB, pose 1.3 GB, venv, `outputs/fast/`) and network access to github.com,
  media.githubusercontent.com and huggingface.co.

## Steps

```
git clone <repo-url> tpydm && cd tpydm
uv venv --python 3.11 .venv && uv pip install -e ".[test]"
.venv/bin/python data/download.py              # opendata at 4340d27 + pose at a62e1ec, SHA-256 checked; writes .env
.venv/bin/python -m pytest -q tests            # unit and smoke tests
OMP_NUM_THREADS=3 .venv/bin/python run_all.py --fast
AC_TEST_FAST_OUTPUTS=outputs/fast .venv/bin/python -m pytest -q tests/test_fast_to_api.py
AC_TEST_FRESH_VENV=1 .venv/bin/python -m pytest -q tests/test_packaging.py
.venv/bin/python - <<'EOF'
from analytics_cup import evaluate_possession
t = evaluate_possession(1925299, event_id="8_8", outputs="outputs/fast", opendata="outputs/fast/opendata")
print(t[["event_id", "pass_number", "passer_name", "receiver_name", "chosen", "p_success", "ev", "pi", "d_pass"]])
EOF
```

`run_all.py --fast` runs every command of the final chain except the v8 GIF and the video (`FAST_SKIP_COMMANDS`) on
the four `FAST_MATCHES`, with folds, iterations and replicates cut (`FAST_OVERRIDES`), into `outputs/fast/`. It writes
every file `analytics_cup.evaluate` reads: the step 5 v9 pass and option files (D, pi, support verdict), the v9 final
values (P with turn time, f, V), the step 4 reception points and states, the turn-delay nodes and the head-scan table
of the two pose matches. Its numbers prove that the code runs; they are not results. The `evaluate_possession` call
above must return one row per teammate for every evaluated pass of the possession (five passes, 50 rows), with
names, D and, on the pose matches, the perception columns filled. Passing `opendata=outputs/fast/opendata` uses the
match subset `--fast` linked there; the full opendata folder of `.env` works as well.

`AC_TEST_FAST_OUTPUTS` turns on `test_fast_run_feeds_evaluate_possession`, which calls the API on every fast match.
Without it, `tests/test_fast_to_api.py` still checks that the `--fast` command graph declares every file the API
reads and that a `--fast --dry-run` skips only `FAST_SKIP_COMMANDS`.

## Output folder pre-flight

Before any command runs (also with `--dry-run`, not with `--from-cache`), `run_all.py` checks that every file under
`OUTPUT_DIR` and `CACHE_DIR` is explained by a stamp of the current settings (git HEAD, code diff, `AC_*` switches).
Several pipeline scripts load an intermediate file (`step3v7_fits.pkl`, `step3v6_features.parquet`, ...) when it already
exists, so a folder seeded with an older run would make every command "run" on stale inputs. A file is foreign when no
stamp of the current settings exists (a fresh run into a non-empty folder) or when it is older than the start of the
oldest such stamp's command. Git-tracked files, the stamps folder, `logs/`, `POSE_DIR`, `outputs/fast/` (real run) and
`outputs/fast/opendata` (`--fast`) are never foreign. On detection the run prints the count and the first
`RUN_ALL_PREFLIGHT_SHOWN` files and exits; use an empty `OUTPUT_DIR` / `CACHE_DIR`, or pass `--allow-foreign-files`
to run anyway. A copy that does not keep modification times (`cp` without `-p`) looks new and is not detected. A new
commit or an uncommitted edit of the code changes the settings, so re-running in the folder of an earlier run needs the
same choice.

Without git-lfs the downloaded tracking files replace their pointer files inside the opendata clone, so
`git status` there lists the 20 `*_tracking_extrapolated.jsonl` as modified. That is expected: the content is the
LFS object of commit `4340d27`, verified by SHA-256.

## Last run (28-11-2026, macOS 26.5 arm64, 14 cores, Python 3.11.15, uv 0.12.0, no git-lfs)

A local clone of `feature/v2-evaluate-possession` plus this change, an empty uv cache, and `data/download.py` into
`data/opendata` (the pose files came from a folder already checked against `DATA_POSE_FILES`).

| Step | Result | Time |
|---|---|---|
| venv + `requirements.txt` | 41 distributions installed | 17 s |
| `data/download.py` | clone + checkout `4340d27`; git-lfs absent, 20 tracking files over HTTPS, all SHA-256 ok; `.env` written | 3 min 55 s |
| `pytest -q tests` | 149 passed, 3 skipped | 1 min 44 s |
| `run_all.py --fast` | 62 commands run, 2 skipped (`FAST_SKIP_COMMANDS`) | 17.5 min wall |
| `AC_TEST_FAST_OUTPUTS=outputs/fast pytest tests/test_fast_to_api.py` | 7 passed | 1 s |
| `evaluate_possession(1925299, event_id="8_8", ...)` | possession 3, 5 passes, 50 rows, one chosen option per pass, names, D, turn delay and perception filled | < 1 s |

What broke before this change: `data/download.py` stopped with "git-lfs is not installed" on a machine without
git-lfs, and `run_all.py --fast` did not write the head-scan table (`step5_v8_perpass.csv`, skipped with the whole
video stage), so the API's perception columns were empty on the pose matches. The declared outputs of
`step5_v9_turn.py --stage ev` also missed `step5v9_final_option_values.parquet`, which the API reads.

## Final run (29-11-2026)

`run_all.py` from an empty `OUTPUT_DIR` / `CACHE_DIR` (`~/Desktop/z_repos/tpydm_run_final`): 73 commands, 0 skipped,
215 min on a laptop with `OMP_NUM_THREADS=3`. Its stamps record `ab364d0`: four commits landed while it ran
(`a33e2b2`, `f4920a8`, `f29a982`, `e662fbc`). Their diff only changes text (docstrings, parameter descriptions,
figure and GIF labels) except `pipeline/build_profiles.py`, whose stage ran at 18:55, after the last of them
(15:41), so every output corresponds to the code at `e662fbc`. 198 of 200 CSVs are byte-identical to the 29-11
clean run; the other two are the parameter dump (`step3v7_constants.csv`, new parameters) and
`figures/fig1_case_choice.csv` (`selected_by = frozen_case` after the re-freeze to 1899585 8_106). The published
`outputs/` came from this run until the release/final run below, which replaces it as their source.

After the final run, `aaa18f4` changed console output only (progress counters, recorded warning summaries) and two
equivalent idioms (`.fillna(False).astype(bool)` → `.eq(True)` in step1 / step1c, checked identical on the 20
matches; `out.copy()` in step5_gate). A `--fast` run at `aaa18f4` reproduced all 198 CSVs of the `--fast` run at
`e15b8ab` byte for byte.

## Final run (release/final)

The run that the submission's `outputs/` and the Mode 2 check come from: `run_all.py` from an empty folder on a clean
checkout of `release/final` (75 commands, 0 skipped: the 73 of 29-11 plus `step5_ball_fault.py --stage sens` and the
`bundle` stage), then the Mode 2 from-raw held-out check on the 20 matches against that same run. Commands for zsh on
macOS, from the repository root of the `release/final` checkout:

```
git status --short                     # must print nothing: the stamps record HEAD and the code diff
source "$HOME/Desktop/z_repos/the-pass-you-didnt-make/.venv/bin/activate"
for v in $(env | grep -o '^AC_[A-Z0-9_]*'); do unset "$v"; done
export OUT="$HOME/Desktop/z_repos/tpydm_run_final2"
mkdir "$OUT"                           # fails if it exists: the run needs an empty OUTPUT_DIR / CACHE_DIR
PYTHONPATH=src python -c "import sys; from analytics_cup.config import pose_path; \
m = [str(p) for p in (pose_path(1925299), pose_path(1996435)) if not p.is_file()]; sys.exit(f'mount POSE_DIR: {m}' if m else 0)"
OUTPUT_DIR="$OUT" CACHE_DIR="$OUT/cache" python run_all.py --dry-run | tail -1      # 75 to run, 0 skipped
caffeinate -ims env OUTPUT_DIR="$OUT" CACHE_DIR="$OUT/cache" OMP_NUM_THREADS=3 python run_all.py 2>&1 | tee "$OUT.log"
```

The pose check reads `POSE_DIR` of `.env` (the raw pose drive, the Toshiba disk): `pose_extract.py` reads the two
`<match_id>.jsonl.zip` from it, so the drive must stay mounted for the whole run. The log goes next to the folder, not
inside it, so that the pre-flight does not count it as a foreign file. About 3.9 h on the laptop of the 29-11 runs (232.5 min for the run of 30-11).

Mode 2 held-out check, after the run (design `docs/notes/api_mode2.md`, section 5 as amended 30-11-2026). Each match
of the run plays a new match: it is rebuilt from its raw folder on a scratch run under `$OUT/mode2_raw/<id>` with its
own fold's models from `$OUT/cache/model_bundle`, and its out-of-fold P, EV and D must equal the run's, max |delta| <=
`API_MODE2_EXACT_ATOL` = 1e-12. The reference run is the same run (`--ref-run "$OUT"`), so the run-to-run reference is
identically 0; the seed noise of the delay nodes is printed as a diagnostic only (`old_rule_pass`).

```
for m in 1874553 1886347 1899585 1925299 1927964 1953632 1959846 1986691 1996435 1996436 2006229 2006363 \
         2007448 2007721 2010085 2011166 2013725 2015213 2016236 2017461; do
  OUTPUT_DIR="$OUT" CACHE_DIR="$OUT/cache" OMP_NUM_THREADS=3 python tools/mode2_holdout.py --match $m --from-raw \
    --workdir "$OUT/mode2_raw/$m" --ref-run "$OUT" --csv "$OUT/mode2_holdout_$m.csv" 2>&1 | tee -a "$OUT.mode2.log"
done
python - <<'PY'
import os
from pathlib import Path
import pandas as pd
out = Path(os.environ["OUT"])
r = pd.concat([pd.read_csv(f).assign(match=f.stem.split("_")[2]) for f in sorted(out.glob("mode2_holdout_*[0-9].csv"))])
c = pd.concat([pd.read_csv(f).assign(match=f.stem.split("_")[2]) for f in sorted(out.glob("mode2_holdout_*_components.csv"))])
print(r["match"].nunique(), "matches; adopted on every match:", r.groupby("quantity")["adopted"].all().to_dict())
print(r[["match", "quantity", "mode2_max", "max_diff_with_run_nodes", "adopted", "old_rule_pass"]].to_string(index=False))
print(c.groupby("component")["max_abs_diff"].max().to_string())
PY
```

What to paste back:

1. `git rev-parse --short HEAD`, `tail -30 "$OUT.log"` and `grep -n -i -E "warn|error|traceback" "$OUT.log" | tail -40`.
2. `cat "$OUT/figures/fig1_case_choice.csv"` and the `readme_figures.py --stage select` lines of the log: the turn-delay
   draws are now seeded per option, so P, EV and D differ from the 29-11 run by the Monte Carlo draw; if rank 1 of rule
   v5 is not `README_FIG1_CASE`, the select stage warns, and the Figure 1 caption, the video narration and the README
   numbers taken from the run are re-read from this run before publishing.
3. The output of the summary script above (20 matches; the adoption verdict per quantity, P, EV and D, the per-match
   table and the per-component maximum), and any match whose loop iteration failed (`grep -n -i traceback
   "$OUT.mode2.log"`).

### Provenance of the published outputs (run of 30-11-2026)

- Code: every stamp in `cache/run_all_stamps/` (75 of them) records `git_head` `2bfcd0b` with an empty code diff, so each
  output corresponds to the code at `2bfcd0b` (`release/final`).
  Before the first push the author e-mail of five merge commits was corrected, which rewrote the commit ids from
  `e15b8ab` on without changing any tree: `2bfcd0b` is now `9510be5` (same tree `135b791`).
- Commands: those of the block above, `run_all.py` from the empty `~/Desktop/z_repos/tpydm_run_final2`: 75 commands,
  0 skipped, 232.5 min (3 h 53 min) with `OMP_NUM_THREADS=3`; log `~/Desktop/z_repos/tpydm_run_final2.log`.
- Against the 29-11 run (`tpydm_run_final`): of the 201 CSVs of the output folder, 171 are byte-identical and 30 differ.
  The 30 depend on turn time (step 3 / 5 v9 criteria and batteries, profiles and their coverage simulation,
  `typical_priorities.csv`, the Figure 1 tables, parameter dumps), because the turn-delay draws are now seeded per option. Figure 1 keeps its case, 1996435 8_337 (rank 1 of rule v5).
- Mode 2 from-raw held-out check on all 20 matches against this run: max |delta| P 4.4e-16, EV 7.3e-17, D 1.4e-17
  (rule 1e-12, adopted on every match), every other component of the option table 0. Per-match files
  `mode2_holdout_<match>.csv` and `_components.csv` in the run folder; the published summary is
  `outputs/mode2_holdout_summary.csv` (max over the 20 matches, tolerance, verdict per quantity).
- Published `outputs/`: every git-tracked file under `outputs/` that exists in the run folder was copied from it. The
  tracked files that are not in the run folder are frozen results (`step5_gate.md`, `step5_v76_result.csv`, ...) described
  in `docs/README_sources.md`. The video was regenerated from this run after the EV in its scene 3 text changed from 0.106
  to 0.107 (`pipeline/make_video.py`).
