# Data

Nothing in this folder is data: the repository does not redistribute any dataset. Download the two sources below and
point the code at them with environment variables or a local `.env` file (copy `.env.example`; `.env` is git-ignored).
`src/analytics_cup/config.py` reads them and stops with a clear message if a required one is missing.

**Automatic:** `.venv/bin/python data/download.py` does sections 1 and 2 below (clone + checkout of commit `4340d27`,
`git lfs pull` if the tracking files are still LFS pointers (without git-lfs: an HTTPS download of each file from
GitHub, checked against the size and SHA-256 of its pointer), pose files from Hugging Face at revision `a62e1ec` with
size and SHA-256 checked against `DATA_POSE_FILES` in `src/analytics_cup/params.py`) into `data/opendata/` and
`data/pose/` (git-ignored; `--opendata`, `--pose` to choose), and writes `.env` if it does not exist. It is
idempotent; `--dry-run` prints the plan without network or writes. The manual steps are below.

**Fast mode:** `run_all.py --fast` links the `FAST_MATCHES` folders into `outputs/fast/opendata/` (with a reduced
`matches.json`) and points `OPENDATA_DIR`, `OUTPUT_DIR` and `POSE_DERIVED_DIR` at `outputs/fast/` for every stage;
the data folders above are only read.

| Variable | Required | What |
|---|---|---|
| `OPENDATA_DIR` | yes | the `data/` folder of the SkillCorner opendata repo (contains `matches/<match_id>/...`) |
| `POSE_DIR` | yes (pose stage only reads it) | folder with the body-pose files `<match_id>.jsonl.zip` |
| `POSE_DERIVED_DIR` | no | where `pipeline/pose_extract.py` writes compact `pose_<match_id>.npz` (default `outputs/cache/pose_derived`, ~250 MB per match) |
| `OUTPUT_DIR`, `CACHE_DIR` | no | leave unset: most scripts write to `outputs/` and `outputs/cache/` of the repo |

## 1. SkillCorner open data (tracking + dynamic events, 20 A-League 2024/25 matches)

    git clone https://github.com/SkillCorner/opendata.git
    cd opendata
    git checkout 4340d27          # "Refresh four matches to dynamic events v3": the exact version used
    git lfs pull                  # the *_tracking_extrapolated.jsonl files are stored with Git LFS

Then `OPENDATA_DIR=<clone>/data`. All 87 files of `data/` used in this project match commit `4340d27` by hash
(`docs/data_inventory.md`). Check the loaders with `.venv/bin/python pipeline/step0_load_check.py`.

## 2. SkillCorner x PySport body pose (2 matches: 1925299, 1996435)

Hugging Face dataset `SkillCorner/opendata-bodypose` (<https://huggingface.co/datasets/SkillCorner/opendata-bodypose>),
pinned at commit `a62e1ec1e3b82952042a7f7fa9dafd77c0e0822a`:

    .venv/bin/python -m pip install -U huggingface_hub   # download tool only; not needed by the pipeline
    huggingface-cli download SkillCorner/opendata-bodypose --repo-type dataset --revision a62e1ec1e3b82952042a7f7fa9dafd77c0e0822a --local-dir <POSE_DIR>

`POSE_DIR` must contain `1925299.jsonl.zip` and `1996435.jsonl.zip` (~620-640 MB each; SHA-256 in the dataset's
`MANIFEST.json`). Only the `pose` stage of `run_all.py` reads them.

## Licence and citation

- **SkillCorner open data**: distributed by SkillCorner under the terms in the opendata repository (README / licence
  file there). The tracking data and anything derived from it at row level (`outputs/cache/`, which is git-ignored)
  must not be redistributed with this repo; only aggregated results are published here.
- **Rendered images.** The repo publishes rendered figures and animations only (no coordinates): `outputs/figures/`
  and the head-pose view-cone example the video shows, `outputs/step5_v8_examples/` (`cases.csv` and its GIF):
  `pipeline/step5_v8_perception.py --stage anim` redraws the examples with a seeded draw, and the video shows the
  first case of `cases.csv` whose chosen option was scanned (`STEP5_V8_VIDEO_CASE_COLUMN`). The per-pass ball-fault
  flags (`outputs/step5_ball_fault_passes.csv`) are row-level and stay local; their summary is published.
- **Per-pass values.** The only per-pass model outputs published are those of the passes the README figure and the
  video show: `outputs/figures/fig1_case_choice.csv` (the Figure 1 pass) and the one row of
  `outputs/step5_v8_examples/cases.csv` (the view-cone example). The candidate table of Figure 1
  (`fig1_case_selection.csv`) and the per-pass case tables of the working log `outputs/step5_gate.md` stay local.
- **Body pose**: MIT licence (dataset card `license: mit`); the card asks for credit to SkillCorner. Cite as:
  SkillCorner & PySport (2026), *SkillCorner open data - body pose* (initial testing release),
  Hugging Face dataset `SkillCorner/opendata-bodypose`, revision `a62e1ec`.
- Please also cite the SkillCorner open data repository (<https://github.com/SkillCorner/opendata>, commit `4340d27`)
  when using results produced with this code.
