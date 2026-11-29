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
`outputs/` come from this run.

After the final run, `aaa18f4` changed console output only (progress counters, recorded warning summaries) and two
equivalent idioms (`.fillna(False).astype(bool)` → `.eq(True)` in step1 / step1c, checked identical on the 20
matches; `out.copy()` in step5_gate). A `--fast` run at `aaa18f4` reproduced all 198 CSVs of the `--fast` run at
`e15b8ab` byte for byte.
