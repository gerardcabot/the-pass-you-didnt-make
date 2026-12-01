"""Reproduce the v1.0 results from raw data with the FINAL CHAIN only (Analytics Cup 2.0 submission, v2 STEP 0.3).

    python run_all.py --dry-run                      # print the plan (what would run / be skipped, approx. times)
    python run_all.py                                # run every command that has no fresh provenance stamp
    python run_all.py --stages s4,s5 --force         # re-run chosen stages even if they are up to date
    python run_all.py --from-cache                   # run nothing: check declared outputs + import every script
    python run_all.py --stages s3 --matches 5        # quick mode (only where a script supports it, see below)
    python run_all.py --fast                         # whole chain on FAST_MATCHES with cut folds / iterations
                                                     # (params.py FAST_*), written to outputs/fast/; not results
    python run_all.py --allow-foreign-files          # run although OUTPUT_DIR / CACHE_DIR hold files no stamp explains

Data paths come from .env / environment variables (see .env.example and data/README.md).

Final chain. STAGES holds only the commands that produce the v1.0 numbers, in dependency order. The run-time selections
that v1.0 made by running the historical versions (v2-v6 step-3 fits, step-4 v4 / PT / OS / JD, step-5 v1-v4 builds) are
frozen as dated params.py constants (STEP4_FINAL_V_SUCCESS, STEP4_FINAL_P_FROM_P5, STEP5_LEARNED_NMIN,
STEP5_FINAL_VARIANTS, README_PROFILE_IDS, README_FIG1_CASE, plus the earlier LEARNED V4_AVAIL_*, STEP1C_CONTACT_WINDOW,
STEP5_PROFILE_CI_FORM / MIN_MATCHES); the historical scripts stay in pipeline/ (or archive/) for the record.
Step 3 = C7 only (step3v7_pass_success --c7-outputs); step 4 = v1 / v2 / v3 + --stage final; step 5 = --stage v3final /
final. Report stages write generated files (outputs/step4_value_results.md, *.csv) and never the hand-curated
outputs/step5_gate.md.

Provenance. After a command succeeds run_all writes a stamp <OUTPUT_DIR>/cache/run_all_stamps/<id>.json (command, time,
git HEAD). A command is up to date only when its stamp exists, its declared outputs exist and no upstream command (any
earlier command of STAGES, which is a topological order of the producer graph) has a newer stamp. So a clean clone or an
empty cache runs everything (git-tracked outputs carry no stamp and are regenerated), and re-running an upstream command
re-runs everything downstream of it. --force ignores the stamps of the selected stages.

Pre-flight (every mode except --from-cache, also --dry-run). Several scripts load an intermediate file when it exists
instead of recomputing it, so a folder seeded with an older run makes every command "run" on stale inputs. Before any
command runs, every file under OUTPUT_DIR and CACHE_DIR must be accounted for by a stamp of the current settings: it is
foreign when no stamp of the current settings exists (a fresh run into a non-empty folder) or when it is older than the
start of the oldest such stamp's command (minus RUN_ALL_MTIME_TOLERANCE_S). Never foreign: git-tracked files, the stamps
folder, logs/ (RUN_ALL_PREFLIGHT_IGNORED_NAMES), POSE_DIR, outputs/fast/ in a real run and outputs/fast/opendata in
--fast. Foreign files are listed (count + the first RUN_ALL_PREFLIGHT_SHOWN) and the run exits; use an empty OUTPUT_DIR
(and CACHE_DIR), or pass --allow-foreign-files to accept them. A copy that does not keep modification times (cp without
-p) looks new and is not detected.

--matches N: only the step-3 v7 fit supports a debug subset (--debug-matches N, written to the debug folder so the final
cache is not overwritten); other commands are skipped with a note.

--fast: every command except FAST_SKIP_COMMANDS (so every file analytics_cup.evaluate reads is written), with AC_FAST=1
(params.py replaces the constants in FAST_OVERRIDES), OPENDATA_DIR = outputs/fast/opendata (matches.json with FAST_MATCHES only, match folders linked (or copied where symlinks
are not allowed) to the real ones), OUTPUT_DIR = outputs/fast and POSE_DERIVED_DIR = outputs/fast/cache/pose_derived.
The real outputs are not touched. Without --fast, AC_FAST is removed from the environment of every stage.

Approximate minutes per command: from the v1.0 logs (football/football-project/outputs/*.log, one desktop CPU, 2 workers)
or inferred ('?' = no timing); see READY_step0_3.md (git history). Total about 14-15 h on that machine, dominated by
the C7 fit, the v9 folds and the v7.4 battery; the 29-11-2026 clean run from an empty folder took 3 h 20 min on a
laptop with OMP_NUM_THREADS=3.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PIPE = ROOT / "pipeline"
sys.path.insert(0, str(ROOT / "src"))
from analytics_cup import params as P  # noqa: E402

O, C = "outputs", "outputs/cache"
FAST_OUT = ROOT / O / P.FAST_OUTPUT_SUBDIR.value
STAMP_SUBDIR = "run_all_stamps"
Cmd = dict[str, Any]


def cmd(script: str, args: tuple[str, ...] | list[str] = (), outs: tuple[str, ...] | list[str] = (),
        minutes: float | None = None, debug_flag: str | None = None, env: dict[str, str] | None = None) -> Cmd:
    """script relative to pipeline/; outs relative to the repo root (or <POSE_DERIVED_DIR>/...); minutes = approx from
    the v1.0 logs (None = unknown). env: extra environment variables of this command."""
    return dict(script=script, args=list(args), outs=list(outs), minutes=minutes, debug_flag=debug_flag,
                env=dict(env or {}))


def build_stages(n_folds: int) -> list[tuple[str, list[Cmd]]]:
    return [
        ("data", [
            cmd("validate_data.py", outs=[f"{O}/data_summary.csv"], minutes=1),
            cmd("step0_load_check.py", outs=[f"{O}/step0_load_check.csv"], minutes=1),
        ]),
        ("s1", [  # event-frame dataset (folds, step-4 states) and contact-frame dataset (step1c, used from v5 on)
            cmd("lib/step1_decision_dataset.py", outs=[f"{C}/step1_passes.parquet", f"{C}/step1_players.parquet"],
                minutes=10),
            cmd("step1c_decision_dataset.py", outs=[f"{C}/step1c_passes.parquet", f"{C}/step1c_players.parquet",
                                                    f"{O}/step1c_causal_velocity_selection.csv"],
                env={"AC_CONTACT_RULE": P.STEP1C_BOOTSTRAP_RULE.value}, minutes=10),
            cmd("step1c_contact_tol.py", outs=[f"{O}/step3v5_contact_tol_noise.csv", f"{C}/step1c_contact_rules.parquet"],
                minutes=10),
            cmd("step1c_decision_dataset.py", outs=[f"{C}/step1c_passes.parquet", f"{C}/step1c_players.parquet",
                                                    f"{O}/step1c_causal_velocity_selection.csv"], minutes=10),
        ]),
        ("s2", [
            cmd("step2_option_set.py", ["--frame", "event"], outs=[f"{C}/step2_options.parquet", f"{C}/step2_receptions.parquet"],
                minutes=5),
            cmd("step2_option_set.py", ["--frame", "contact"], outs=[f"{C}/step2c_options.parquet", f"{C}/step2c_receptions.parquet"],
                minutes=5),
        ]),
        ("s3", [  # P(success): C7 only; v2 / v4 contribute only the folds and the event-frame next possession
            cmd("step3v2_pass_success.py", ["--folds-only"], outs=[f"{O}/step3v2_folds.csv"], minutes=0.1),
            cmd("step3v4_pass_success.py", ["--stage", "next"], outs=[f"{C}/step3v4_next_possession.parquet"], minutes=1),
            cmd("step3v5_unhardcode.py", ["--part", "incoming,sigv,window"],
                outs=[f"{O}/step3v5_unhardcode_incoming.csv", f"{O}/step3v5_unhardcode_sigv.csv",
                      f"{O}/step3v5_unhardcode_window.csv"]),
            cmd("step3v5_pass_success.py", ["--stage", "avail"], outs=[f"{C}/step3v5_avail.parquet"], minutes=3),
            cmd("step3v6_pass_success.py", ["--stage", "features"], outs=[f"{C}/step3v6_features.parquet"]),
            cmd("step3v7_pass_success.py", ["--stage", "features"],
                outs=[f"{C}/step3v7_exec_traj.parquet", f"{C}/step3v7_contest.npz", f"{C}/step3v7_contest_meta.parquet"],
                minutes=8),
            cmd("step3v7_contest.py", ["kappa"], outs=[f"{O}/step3v7_kappa.csv"], minutes=6),
            cmd("step3v7_pass_success.py", ["--stage", "fit", "--models", "C7", "--c7-outputs"],
                outs=[f"{C}/step3v7_option_psuccess.parquet", f"{C}/step3v7_pass_diag.parquet", f"{C}/step3v7_fits.pkl"],
                minutes=170, debug_flag="--debug-matches"),
            cmd("step3v7_auc.py", outs=[f"{O}/step3v7_auc.csv"], minutes=0.1),
            cmd("step5_ball_fault.py", outs=[f"{O}/step5_ball_fault_summary.csv", f"{O}/step5_ball_fault_passes.csv"],
                minutes=0.2),
            cmd("lib/step3v8_pretest.py", ["--stage", "slim"], outs=[f"{C}/step3v8_v7slim.pkl"], minutes=1),
        ]),
        ("s4", [  # step 4 v1 / v2 / v3, the step 5 v3 build its report reads, the final per-option file and pi'
            cmd("step4_value.py", ["--stage", "all"], outs=[f"{C}/step4_option_values.parquet",
                                                        f"{C}/{P.API_GOAL_FILE.value}.parquet"], minutes=5),
            cmd("step4_value.py", ["--stage", "v2"], outs=[f"{C}/step4_fit3_real.parquet", f"{C}/step4_hyp3_options.parquet",
                                                       f"{C}/step4_models3.pkl",
                                                       f"{C}/{P.PI_CTX_STATE_FILES.value['ii2']}"]),
            cmd("step5_feasibility.py", outs=[f"{C}/step5v3_feas.parquet"], minutes=2),
            cmd("step5_gate.py", ["--stage", "v3final"], outs=[f"{C}/step5v3_option_outputs.parquet"], minutes=6),
            cmd("step4_value.py", ["--stage", "v3phys"], outs=[f"{C}/step4_v3_lossloc_f0.parquet"], minutes=4),
            cmd("step4_value.py", ["--stage", "v3feas"], outs=[f"{C}/step4_v3_feas.json"]),
            cmd("step4_value.py", ["--stage", "v3states"], outs=[f"{C}/step4_v3_states_succ_iii_f0.parquet"], minutes=27),
            cmd("step4_value.py", ["--stage", "v3fit"], outs=[f"{C}/step4_v3_real.parquet", f"{C}/step4_models_v3.pkl"],
                minutes=5),
            cmd("step4_value.py", ["--stage", "v3pred"], outs=[f"{C}/step4_v3_pred_succ_iii.parquet"]),
            cmd("step4_value.py", ["--stage", "v3report"], outs=[f"{C}/step4_v3_option_values.parquet",
                                                             f"{O}/step4_v3_constants.csv", f"{O}/step4_v3_L2.csv"],
                minutes=0.5),
            cmd("step4_value.py", ["--stage", "final"], outs=[f"{C}/step4_final_option_values.parquet"], minutes=0.1),
            cmd("step5_gate.py", ["--stage", "pictx"], outs=[f"{C}/{P.PI_CTX_FILE.value}.parquet",
                                                         f"{O}/{P.PI_CTX_FILE.value}_checks.csv",
                                                         f"{C}/{P.PI_CTX_MODELS_FILE.value}"], minutes=5),
        ]),
        ("s5", [  # execution probability, step 5 build, two-sided target (EV_alt, a battery truth)
            cmd("step5_feasibility.py", ["--stage", "v5"], outs=[f"{O}/step5_v5_feas_chosen.csv",
                                                             f"{C}/step5v5_final_option_values.parquet",
                                                             f"{C}/{P.STEP5_V5_MODELS_FILE.value}"], minutes=1),
            cmd("step5_gate.py", ["--stage", "final"], outs=[f"{C}/step5v5_option_outputs.parquet",
                                                         f"{C}/step5v5_pass_outputs.parquet"], minutes=7),
            cmd("step4_value.py", ["--stage", "altprep"], outs=[f"{C}/step4_alt_targets.parquet", f"{C}/step4_alt_W.json"]),
            cmd("step4_value.py", ["--stage", "altstates"], outs=[f"{C}/step4_alt_states_lossdest_f0.parquet"]),
            cmd("step4_value.py", ["--stage", "altfit", "--altw", "main"], outs=[f"{C}/step4_alt_option_values_W5.parquet"]),
            cmd("step4_value.py", ["--stage", "altfit", "--altw", "sens"],
                outs=[f"{C}/step4_alt_option_values_W{P.STEP4_ALT_W_SENS.value}.parquet",
                      f"{C}/step4_alt_real_W{P.STEP4_ALT_W_SENS.value}.parquet"], minutes=2),
            cmd("step4_value.py", ["--stage", "altreport", "--altw", "main"], outs=[f"{C}/step5v6_final_option_values.parquet"],
                minutes=1),
        ]),
        ("pose", [  # pose files exist for 2 matches only (1925299, 1996435); needs orjson
            cmd("pose_extract.py", outs=["<POSE_DERIVED_DIR>/pose_1925299.npz", "<POSE_DERIVED_DIR>/pose_1996435.npz"]),
            cmd("orient_gt.py", outs=["<POSE_DERIVED_DIR>/orient_gt_1925299.parquet", f"{O}/orient_gt.log"]),
            cmd("orient_model.py", ["--stage", "select"], outs=[f"{C}/orient_select.json"], minutes=13),
            cmd("orient_model.py", ["--stage", "cv"], outs=["<POSE_DERIVED_DIR>/orient_oof_1925299.parquet"], minutes=11),
            cmd("orient_model.py", ["--stage", "report"], outs=[f"{C}/orient_roles_gt.parquet"], minutes=0.5),
            cmd("orient_model.py", ["--stage", "final"], outs=[f"{C}/orient_model.pkl"], minutes=1),
            cmd("orient_model.py", ["--stage", "spread"], outs=[f"{C}/orient_spread.pkl"], minutes=10),
            cmd("orient_apply.py", ["--stage", "spread"], outs=[f"{C}/orient_passer_contact.parquet",
                                                            f"{C}/orient_option_behind.parquet"], minutes=0.5),
        ]),
        ("s3v9", [
            cmd("step3v9_turn.py", ["--stage", "learn"], outs=[f"{C}/step3v9_tmodel.pkl", f"{C}/step3v9_pose_rows.parquet"], minutes=1),
            cmd("step3v9_turn.py", ["--stage", "nodes"], outs=[f"{C}/step3v9_nodes.npz"], minutes=6),
            *[cmd("step3v9_turn.py", ["--stage", "fold", "--fold", str(k)], outs=[f"{C}/step3v9_fold{k}.parquet", f"{C}/step3v9_opts{k}.parquet"],
                  minutes=36) for k in range(n_folds)],
            cmd("step3v9_turn.py", ["--stage", "summary"], outs=[f"{C}/step3v9_option_p.parquet", f"{O}/step3v9_crit1.csv",
                                                             f"{O}/step3v9_crit2.csv"], minutes=1),
            cmd("step5_v9_turn.py", ["--stage", "ev"], outs=[f"{C}/step5v9_pass_outputs.parquet", f"{C}/step5v9_option_outputs.parquet",
                                                         f"{C}/step5v9_final_option_values.parquet",
                                                         f"{O}/step5_v9_crit4.csv"], minutes=5),
        ]),
        ("battery", [
            cmd("step5_v9_turn.py", ["--stage", "battery", "--world", "main"], outs=[f"{O}/step5_v9_main_replicates.csv",
                                                                             f"{O}/step5_v9_main_v4v5.csv"], minutes=40),
            cmd("step5_v9_turn.py", ["--stage", "battery", "--world", "sens"], outs=[f"{O}/step5_v9_sens_replicates.csv",
                                                                             f"{O}/step5_v9_sens_v4v5.csv"], minutes=40),
            cmd("step5_v9_turn.py", ["--stage", "summary"], outs=[f"{O}/step5_v9_crit3.csv", f"{O}/step5_v9_crit3c_v4.csv"],
                minutes=1),
            cmd("step5_v7_battery.py", ["--tag", "step5_v74"], outs=[f"{O}/step5_v74_summary.csv", f"{O}/step5_v74_o3_appetite.csv",
                                                                f"{O}/step5_v74_constants.csv"], minutes=168),
            cmd("step5_v11_riskpays.py", outs=[f"{O}/step5_v11_verdict_combined.csv", f"{O}/step5_v11_results.csv"],
                minutes=0.1),
        ]),
        ("profiles", [
            cmd("profile_inputs_v9.py", ["--stage", "verify"], outs=[f"{C}/profile_pass_scores_v9.parquet",
                                                                 f"{O}/profile_inputs_v9_checks.csv"], minutes=1),
            cmd("profile_inputs_v9.py", ["--stage", "sim"], outs=[f"{O}/profile_ci_coverage_sim.csv"], minutes=1),
            cmd("build_profiles.py", outs=[f"{O}/profiles/profiles_Dturn.csv",
                                           f"{O}/profiles/profiles_Dturn_sens_agreement.csv",
                                           f"{O}/profiles/figures/profile_<PROFILE_A>.png"], minutes=1),
            cmd("build_profiles.py", ["--ci-form", "percentile"], outs=[f"{O}/profiles/profiles_Dturn_percentile.csv"], minutes=1),
            cmd("step5_ball_fault.py", ["--stage", "sens"], outs=[f"{O}/step5_ball_fault_sens.csv"], minutes=0.1),
        ]),
        ("api", [  # the v8 head-scan table the API reads, then the pooled weights with the within-set scales Mode 2 reads
            cmd("step5_v8_perception.py", ["--stage", "stats"], outs=[f"{O}/step5_v8_perpass.csv"], minutes=6),
            cmd("typical_priorities.py", outs=[f"{O}/{P.API_POOLED_WEIGHTS_FILE.value}.csv",
                                               f"{C}/{P.API_POOLED_WEIGHTS_FILE.value}.json"], minutes=1),
        ]),
        ("figures", [
            cmd("readme_figures.py", ["--stage", "select"], outs=[f"{O}/figures/fig1_case_selection.csv",
                                                               f"{O}/figures/fig1_case_choice.csv"], minutes=1),
            cmd("readme_figures.py", ["--stage", "fig1"], outs=[f"{O}/figures/fig1_case.png", f"{O}/figures/fig1_case.gif"],
                minutes=1),
            cmd("readme_figures.py", ["--stage", "presets"], outs=[f"{O}/priority_presets_summary.csv"], minutes=1),
            cmd("readme_figures.py", ["--stage", "fig2"], outs=[f"{O}/figures/fig2_profiles.png",
                                                            f"{O}/figures/profile_<PROFILE_A>.png"], minutes=0.5),
        ]),
        ("video", [  # the v8 view-cone GIFs, then the 60 s video of one of them (needs imageio + imageio-ffmpeg)
            cmd("step5_v8_perception.py", ["--stage", "anim"], outs=[f"{O}/step5_v8_examples/cases.csv"], minutes=2),
            cmd("make_video.py", outs=[f"{O}/figures/video_1min.mp4"], minutes=2),
        ]),
        ("leak", [  # sensitivity of the option P / D to states taken LEAK_LAGS frames before the contact (2 matches)
            cmd("step3v9_leak.py", ["--stage", "p"], outs=[f"{C}/step3v9_leak_states.parquet", f"{C}/step3v9_leak_p.parquet",
                                                         f"{C}/step3v9_leak_p_checks.csv"], minutes=5),
            cmd("step3v9_leak.py", ["--stage", "summary"], outs=[f"{O}/step3v9_leak_summary.csv",
                                                               f"{O}/step3v9_leak_checks.csv"], minutes=0.5),
        ]),
        ("bundle", [  # every fitted artefact API Mode 2 needs for a match outside the run (docs/notes/api_mode2.md)
            cmd("model_bundle.py", outs=[f"{C}/{P.API_BUNDLE_DIR.value}/manifest.json"], minutes=2),
        ]),
    ]


STAGES = build_stages(P.V2_N_FOLDS.value)
NAMES = [s for s, _ in STAGES]


def resolve(p: str, fast: bool = False) -> Path:
    """Repo-relative path (under outputs/fast/ in fast mode), or <POSE_DERIVED_DIR>/... resolved through
    src/analytics_cup/config.py (.env) or, in fast mode, the environment run_all sets for the stages."""
    if "<PROFILE_A>" in p:
        ids = P.FAST_OVERRIDES.value["README_PROFILE_IDS"] if fast else P.README_PROFILE_IDS.value
        p = p.replace("<PROFILE_A>", str(ids[0]))
    if p.startswith("<POSE_DERIVED_DIR>/"):
        if fast:
            return Path(os.environ["POSE_DERIVED_DIR"]) / p.split("/", 1)[1]
        from analytics_cup.config import POSE_DERIVED_DIR
        return POSE_DERIVED_DIR / p.split("/", 1)[1]
    if fast and p.startswith(f"{O}/"):
        return FAST_OUT / p[len(O) + 1:]
    if p.startswith(f"{O}/"):
        from analytics_cup.config import OUTPUT_DIR
        return OUTPUT_DIR / p[len(O) + 1:]
    return ROOT / p


def link_or_copy(src: Path, link: Path) -> None:
    """link -> src (directory symlink); a stale or broken link is re-pointed; where symlinks are not allowed
    (Windows without the privilege) the folder is copied."""
    if link.is_symlink():
        if link.resolve() == src.resolve():
            return
        link.unlink()
    elif link.exists():
        return
    try:
        link.symlink_to(src, target_is_directory=True)
    except OSError:
        shutil.copytree(src, link)


def fast_opendata(src: Path, dst: Path, match_ids: tuple[int, ...]) -> Path:
    """dst/matches.json with match_ids only and dst/matches/<id> linked to src/matches/<id>; idempotent."""
    meta = json.loads((src / "matches.json").read_text(encoding="utf-8"))
    keep = [m for m in meta if m["id"] in match_ids]
    missing = sorted(set(match_ids) - {m["id"] for m in keep})
    if missing:
        sys.exit(f"FAST_MATCHES {missing} are not in {src / 'matches.json'}")
    (dst / "matches").mkdir(parents=True, exist_ok=True)
    (dst / "matches.json").write_text(json.dumps(keep, indent=2), encoding="utf-8")
    for mid in match_ids:
        link_or_copy(src / "matches" / str(mid), dst / "matches" / str(mid))
    return dst


def fast_env(env: dict[str, str]) -> dict[str, str]:
    """Environment of every stage in fast mode (see the module docstring)."""
    from analytics_cup.config import OPENDATA_DIR
    FAST_OUT.mkdir(parents=True, exist_ok=True)
    sub_ = fast_opendata(OPENDATA_DIR, FAST_OUT / "opendata", tuple(P.FAST_MATCHES.value))
    return dict(env, **{P.FAST_ENV.value: "1", "OPENDATA_DIR": str(sub_), "OUTPUT_DIR": str(FAST_OUT),
                        "POSE_DERIVED_DIR": str(FAST_OUT / "cache" / "pose_derived")})


def stage_env(base: dict[str, str], fast: bool) -> dict[str, str]:
    """Environment of the stages: fast_env in fast mode; otherwise the caller's environment without AC_FAST, so a
    stray AC_FAST=1 cannot switch a real run to the fast constants."""
    env = dict(base, PYTHONIOENCODING="utf-8")
    if fast:
        return fast_env(env)
    env.pop(P.FAST_ENV.value, None)
    return env


def label(c: Cmd) -> str:
    return " ".join([f"{k}={v}" for k, v in c["env"].items()] + [f"pipeline/{c['script']}"] + c["args"])


def fast_skipped(c: Cmd) -> bool:
    return label(c) in P.FAST_SKIP_COMMANDS.value


CODE_PATHS = ("run_all.py", "pipeline", "src", "tools")
Settings = dict[str, str]


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def code_state() -> Settings:
    """git HEAD and a hash of the uncommitted code (tracked diff + untracked files under CODE_PATHS; '' = clean)."""
    h = hashlib.sha1(git("diff", "HEAD", "--", *CODE_PATHS).encode("utf-8"))
    untracked = [f for f in git("ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS).splitlines()
                 if f.endswith(".py")]
    for f in sorted(untracked):
        h.update(f.encode("utf-8") + (ROOT / f).read_bytes())
    dirty = bool(git("status", "--porcelain", "--", *CODE_PATHS).strip())
    return {"git_head": git("rev-parse", "HEAD").strip(), "code_diff": h.hexdigest()[:16] if dirty else ""}


def run_settings(env: dict[str, str]) -> Settings:
    """Everything besides the command line that changes a command's results: the effective SELECTION_RULE,
    V4_BALL_AFTER_T and PI_CTX, every other AC_* switch in the stage environment, and the code state."""
    own = (P.SELECTION_ENV.value, P.BALL_ENV.value, P.PI_CTX_ENV.value)
    return {"SELECTION_RULE": P.SELECTION_RULE.value, "V4_BALL_AFTER_T": P.V4_BALL_AFTER_T.value,
            "PI_CTX": P.PI_CTX.value,
            **{k: v for k, v in sorted(env.items()) if k.startswith("AC_") and k not in own}, **code_state()}


_SETTINGS: list[Settings] = []


def current_settings() -> Settings:
    if not _SETTINGS:
        _SETTINGS.append(run_settings(stage_env(dict(os.environ), False)))
    return _SETTINGS[0]


def stamp_key(c: Cmd, settings: Settings) -> str:
    return hashlib.sha1((label(c) + "\n" + json.dumps(settings, sort_keys=True)).encode("utf-8")).hexdigest()[:16]


def stamp_path(c: Cmd, fast: bool = False, settings: Settings | None = None) -> Path:
    return resolve(f"{C}/{STAMP_SUBDIR}/{stamp_key(c, settings or current_settings())}.json", fast)


def write_stamp(c: Cmd, fast: bool = False, settings: Settings | None = None, started: float | None = None) -> None:
    settings = settings or current_settings()
    sp = stamp_path(c, fast, settings)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps({"command": label(c), "started": time.time() if started is None else started,
                              "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                              "git_head": settings.get("git_head", ""), "fast": fast, "settings": settings}, indent=1),
                  encoding="utf-8")


def is_done(c: Cmd, upstream: list[Cmd], fast: bool = False, settings: Settings | None = None) -> bool:
    """Up to date: own stamp under the same settings (switches + code state) present, declared outputs present, and no
    upstream stamp newer than the own stamp."""
    settings = settings or current_settings()
    sp = stamp_path(c, fast, settings)
    if not sp.exists() or not all(resolve(p, fast).exists() for p in c["outs"]):
        return False
    t = sp.stat().st_mtime
    return all(not stamp_path(u, fast, settings).exists() or stamp_path(u, fast, settings).stat().st_mtime <= t
               for u in upstream)


def stamp_start(sp: Path) -> float:
    try:
        return float(json.loads(sp.read_text(encoding="utf-8"))["started"])
    except (ValueError, KeyError):
        return sp.stat().st_mtime


def oldest_stamp_start(stages: list[tuple[str, list[Cmd]]], fast: bool, settings: Settings) -> float | None:
    """Start time of the earliest command that has a stamp under these settings (None: no such stamp)."""
    paths = [stamp_path(c, fast, settings) for _, cmds in stages for c in cmds]
    starts = [stamp_start(sp) for sp in paths if sp.exists()]
    return min(starts) if starts else None


def scan_roots(fast: bool) -> list[Path]:
    from analytics_cup import config
    if fast:
        return [FAST_OUT]
    roots = [config.OUTPUT_DIR.resolve(), config.CACHE_DIR.resolve()]
    return [r for r in dict.fromkeys(roots) if not any(o != r and r.is_relative_to(o) for o in roots)]


def preflight_skipped_dirs(fast: bool) -> set[Path]:
    from analytics_cup import config
    skip = [resolve(f"{C}/{STAMP_SUBDIR}", fast), FAST_OUT / "opendata" if fast else FAST_OUT,
            config.OUTPUT_DIR / P.FAST_OUTPUT_SUBDIR.value]
    if config.POSE_DIR is not None:
        skip.append(config.POSE_DIR)
    return {p.resolve() for p in skip}


def tracked_files() -> set[Path]:
    return {(ROOT / f).resolve() for f in git("ls-files", "-z").split("\0") if f}


def foreign_files(roots: list[Path], skip: set[Path], tracked: set[Path], oldest_start: float | None) -> list[Path]:
    """Files under roots (minus skipped directories, ignored names and tracked files) that no stamp of the current
    settings explains: all of them when oldest_start is None, else those last modified before oldest_start."""
    ignored = P.RUN_ALL_PREFLIGHT_IGNORED_NAMES.value
    cutoff = None if oldest_start is None else oldest_start - P.RUN_ALL_MTIME_TOLERANCE_S.value
    found: list[Path] = []
    for root in roots:
        for d, dirs, files in os.walk(root, followlinks=True):
            dirs[:] = sorted(n for n in dirs if n not in ignored and (Path(d) / n).resolve() not in skip)
            for n in sorted(files):
                f = Path(d) / n
                if n in ignored or f.resolve() in tracked:
                    continue
                try:
                    mtime = f.stat().st_mtime
                except OSError:
                    continue
                if cutoff is None or mtime < cutoff:
                    found.append(f)
    return found


def check_foreign_files(stages: list[tuple[str, list[Cmd]]], fast: bool, settings: Settings, allow: bool) -> None:
    oldest = oldest_stamp_start(stages, fast, settings)
    roots = scan_roots(fast)
    found = foreign_files(roots, preflight_skipped_dirs(fast), tracked_files(), oldest)
    if not found:
        return
    why = ("no stamp of the current settings exists (a fresh run into a non-empty folder)" if oldest is None else
           f"they are older than the oldest current stamp's command (started {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(oldest))})")
    shown = P.RUN_ALL_PREFLIGHT_SHOWN.value
    lines = [f"{len(found)} file(s) under {', '.join(str(r) for r in roots)} are not accounted for by a stamp of the "
             f"current settings: {why}.",
             "Scripts load an intermediate file that already exists instead of recomputing it, so the results would mix runs.",
             *[f"   {f}" for f in found[:shown]]]
    if len(found) > shown:
        lines.append(f"   ... and {len(found) - shown} more")
    if allow:
        say("\n".join(lines) + "\nContinuing: --allow-foreign-files.")
        return
    sys.exit("\n".join(lines) + "\nUse an empty OUTPUT_DIR and CACHE_DIR (or pass --allow-foreign-files to accept these files).")


def module_name(c: Cmd) -> str:
    return Path(c["script"]).stem


def say(msg: str) -> None:
    print(msg, flush=True)


def duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds // 3600:.0f} h {seconds % 3600 / 60:.0f} min"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="all", help=f"comma-separated subset of: {','.join(NAMES)}")
    ap.add_argument("--force", action="store_true", help="re-run the selected commands even if they are up to date")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--from-cache", action="store_true", help="run nothing: report outputs and import-check every script")
    ap.add_argument("--matches", type=int, default=0, help="quick mode on the first N matches where supported (step 3 fit)")
    ap.add_argument("--allow-foreign-files", action="store_true",
                    help="run although OUTPUT_DIR / CACHE_DIR hold files that no stamp of the current settings explains")
    ap.add_argument("--fast", action="store_true", help="whole chain on FAST_MATCHES with FAST_OVERRIDES into outputs/fast/ "
                                                        "(proves the code runs; not results)")
    a = ap.parse_args()
    if a.fast and a.matches:
        sys.exit("--fast and --matches are exclusive")
    sel = NAMES if a.stages == "all" else [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in sel if s not in NAMES]
    if bad:
        sys.exit(f"unknown stage(s) {bad}; choose from {NAMES}")
    py = sys.executable
    env = stage_env(dict(os.environ), a.fast)
    settings = run_settings(env)
    stages = STAGES
    if a.fast:
        os.environ["POSE_DERIVED_DIR"] = env["POSE_DERIVED_DIR"]
        stages = build_stages(P.FAST_OVERRIDES.value["V2_N_FOLDS"])
        say(f"FAST MODE (not results): matches {P.FAST_MATCHES.value}, outputs in {FAST_OUT}")
    if not a.from_cache:
        check_foreign_files(stages, a.fast, settings, a.allow_foreign_files)
    t_start = time.time()
    total, n_run, n_skip, fails = 0.0, 0, 0, []
    done: list[Cmd] = []
    n_cmds = sum(len(cmds) for name, cmds in stages if name in sel)
    n_seen = 0
    for name, cmds in stages:
        if name not in sel:
            done += cmds
            continue
        mins = [c["minutes"] for c in cmds]
        known = sum(m for m in mins if m)
        say(f"\n== stage {name}: {len(cmds)} commands, approx {known:.0f} min{' + unknown' if None in mins else ''}")
        for c in cmds:
            upstream = list(done)
            done.append(c)
            n_seen += 1
            pos = f"[{n_seen}/{n_cmds}]"
            if a.fast and fast_skipped(c):
                say(f"   {pos} [skip:fast] {label(c)}  (FAST_SKIP_COMMANDS)")
                n_skip += 1
                continue
            if a.matches:
                if not c["debug_flag"]:
                    say(f"   {pos} [no quick mode] {label(c)}")
                    continue
                args = c["args"] + [c["debug_flag"], str(a.matches)]
                todo = True
            else:
                args = c["args"]
                todo = a.force or not is_done(c, upstream, a.fast, settings)
            line = " ".join([f"{k}={v}" for k, v in c["env"].items()] + [f"pipeline/{c['script']}"] + args)
            t_ = f"~{c['minutes']} min" if c["minutes"] else "~? min"
            if a.from_cache:
                r = subprocess.run([py, "-c", f"import _paths, {module_name(c)}"], cwd=PIPE,
                                   capture_output=True, text=True, env=env)
                imp = "import OK" if r.returncode == 0 else "IMPORT FAIL: " + (r.stderr.strip().splitlines() or ["?"])[-1]
                miss = [p for p in c["outs"] if not resolve(p, a.fast).exists()]
                say(f"   {pos} [skip:cache] {line}  | {imp} | outputs {'present' if not miss else 'MISSING ' + ', '.join(miss)}")
                if r.returncode != 0:
                    fails.append(line)
                n_skip += 1
                continue
            if not todo:
                say(f"   {pos} [skip] {line}  (up to date: stamp newer than every upstream stamp)")
                n_skip += 1
                continue
            say(f"   {pos} [run ] {line}  ({t_})")
            n_run += 1
            if a.dry_run:
                continue
            t0 = time.time()
            r = subprocess.run([py, str(PIPE / c["script"])] + args, cwd=ROOT, env=dict(env, **c["env"]))
            total += time.time() - t0
            if r.returncode != 0:
                sys.exit(f"FAILED ({r.returncode}) after {duration(time.time() - t0)}: {line}")
            say(f"   {pos} finished in {duration(time.time() - t0)} (elapsed {duration(time.time() - t_start)})")
            if a.matches:
                continue
            miss = [p for p in c["outs"] if not resolve(p, a.fast).exists()]
            if miss:
                sys.exit(f"command finished but declared outputs are missing: {miss}")
            write_stamp(c, a.fast, settings, t0)
    say(f"\n{n_run} to run, {n_skip} skipped" + (f"; ran {total / 60:.1f} min" if n_run and not a.dry_run else "")
        + (f"; wall {(time.time() - t_start) / 60:.1f} min" if a.fast and not a.dry_run else ""))
    if fails:
        sys.exit(f"{len(fails)} import failure(s)")


if __name__ == "__main__":
    main()
