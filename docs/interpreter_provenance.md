# Interpreter provenance of the frozen outputs (checked 22-10-2026)

Rule from now on: every script runs with the project `.venv` (Python 3.11.9, pins in `requirements.txt`).
Before 22-10 some stages were launched with the system Python 3.10.11 (numpy 2.2.6, pandas 2.3.3, scipy 1.15.3,
scikit-learn 1.7.2, pyarrow 24.0.0). This note lists what was written by which interpreter and whether it reproduces.

## Import check under the .venv

- `orjson` was missing from the `.venv` (only `pipeline/pose_extract.py` needs it); installed at the pinned 3.11.9.
- `.venv\Scripts\python run_all.py --from-cache`: 64/64 commands import OK.
- Every module of `pipeline/lib/` (9) and `src/analytics_cup/` (4) imports OK.
- `requirements.txt` now pins every third-party package imported by `pipeline/`, `pipeline/lib/`, `src/`
  (pillow was unpinned; now 12.3.0, the `.venv` version).

## How provenance was established

- **Parquet files** carry the writer in their metadata (`created_by` = pyarrow version, `pandas_version`).
  Of 329 parquet files under `outputs/`: 328 were written by pyarrow 26.0.0 / pandas 2.2.2 (the `.venv`), 1 by
  pyarrow 24.0.0 / pandas 2.3.3 (system Python 3.10): `outputs/cache/step3v9_pose_rows.parquet`.
- **Pickles**: `outputs/cache/orient_model.pkl` (scikit-learn HistGradientBoostingRegressor) loads under the `.venv`
  without `InconsistentVersionWarning`, i.e. it was pickled with the same scikit-learn version as the `.venv`.
- **Logs**: the only log with a system-Python path in a traceback/warning is `outputs/step5_v8.log`
  (`...\Programs\Python\Python310\...`). Most logs print no interpreter trace, so this check is not exhaustive for
  CSV-only outputs.

## Reproduction under the .venv

| Output (system Python 3.10) | Re-run under .venv | Result |
|---|---|---|
| `outputs/profiles/profiles_Dturn.csv` (build_profiles) | earlier smoke test (commit 5c98fa1) | means and ranks identical; CI bounds differ by <= 3e-11 relative |
| `outputs/cache/step3v9_pose_rows.parquet` + `step3v9_tmodel.pkl` (step3v9_turn `--stage learn`) | re-run into a scratch folder (cache untouched) | pose rows `DataFrame.equals` True (27600 x 6); chosen k = 2 in both; press cut identical; T-model quantiles (final and press models, Q = 7 and 28, 37 angles x 3 speeds) max abs diff 0.0 |
| `outputs/step3v9_learn_validation.csv`, `step3v9_learn_coverage.csv` | same run | byte-identical |
| `outputs/step3v9_learn_select.csv` | same run | CRPS values differ only in the last printed digit (~1e-16 relative); same chosen model |
| `outputs/step3v9_learn_curve.csv` | same run | **differs, not because of the interpreter**: the frozen file has 7 quantile columns, the re-run 28. The file was written at 13:48 with `STEP3_V9_Q_NODES` = 7; the parameter became 28 in the freeze commit e1f8e54 (20:24). The curve is a report only (the model it summarises is identical); re-running `--stage learn` will refresh it. |
| step5 v8 outputs (`outputs/step5_v8.log`) | not re-run | v8 is superseded by v9 and the run is long; not re-checked here |

Conclusion: no output in the final chain changes with the interpreter beyond floating-point noise (<= 3e-11 relative).
One report (`step3v9_learn_curve.csv`) is stale with respect to the current parameter value.
