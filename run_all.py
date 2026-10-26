"""Reproduce the final pipeline end to end (Analytics Cup 2.0 submission).

    python run_all.py --dry-run                      # print the plan (what would run / be skipped, approx. times)
    python run_all.py                                # run every stage whose declared outputs are missing
    python run_all.py --stages s4,s5 --force         # re-run chosen stages even if their outputs exist
    python run_all.py --from-cache                   # run nothing: check declared outputs + import every script
    python run_all.py --stages s3 --matches 5        # quick mode (only where a script supports it, see below)
    python run_all.py --fast                         # whole chain on FAST_MATCHES with cut folds / iterations
                                                     # (params.py FAST_*), written to outputs/fast/; not results

Data paths come from .env / environment variables (see .env.example and data/README.md).
Each command declares its outputs (under outputs/ or outputs/cache/); a command is skipped when all exist.

Order note: the stage list follows the dependency order of the cache, which differs slightly from the narrative
order of the docs: `pose` needs step5v5_* (written by s5: orient_apply.py reads them), and step3v9_turn.py reads
orient_* and step5v5_*, so s4 and s5 run before pose and s3v9. The final decision score D (step5_v9_turn --stage ev)
needs step3v9, so it runs at the end of s3v9.

Approximate times (from the existing logs in outputs/*.log, one desktop CPU; '?' = no timing in the log):
see APPROX below; the full run is of the order of a day, dominated by the step-3 fits (v2/v3/v4/v7) and the v9 folds.

Smoke test (22-10-2026): --from-cache imports every pipeline script (all OK; pose_extract needs orjson);
`--stages profiles --force` reproduces outputs/profiles/profiles_Dturn.csv byte for byte with the interpreter that
made the frozen outputs (Python 3.10.11, numpy 2.2.6, pandas 2.3.3, scipy 1.15.3); with the requirements.txt pins
(numpy 2.4.6, scipy 1.17.1) means and ranks are identical and the CI bounds differ by <= 3e-11 relative.

--matches N: only the step-3 fits support a debug subset (--debug-matches N, written to *_debug files so the final
cache is not overwritten). Other stages have no safe subset mode (step3v7_contest / step4_value accept --matches but
write the final cache files), so in quick mode they are skipped with a note.

--fast: every stage except FAST_SKIP_STAGES, with AC_FAST=1 (params.py replaces the constants in FAST_OVERRIDES),
OPENDATA_DIR = outputs/fast/opendata (matches.json with FAST_MATCHES only, match folders linked to the real ones),
OUTPUT_DIR = outputs/fast and POSE_DERIVED_DIR = outputs/fast/cache/pose_derived. The real outputs are not touched.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIPE = ROOT / "pipeline"
sys.path.insert(0, str(ROOT / "src"))
from analytics_cup import params as P  # noqa: E402

O, C = "outputs", "outputs/cache"
FAST_OUT = ROOT / O / P.FAST_OUTPUT_SUBDIR.value


def cmd(script, args=(), outs=(), minutes=None, debug_flag=None, env=None, inputs=(), skip_when=None):
    """script relative to pipeline/; outs relative to the repo root; minutes = approx from logs (None = unknown).
    env: extra environment variables of this command. inputs: files that make the outputs stale when newer than them.
    skip_when: files whose presence makes the command unnecessary (default: outs)."""
    return dict(script=script, args=list(args), outs=list(outs), minutes=minutes, debug_flag=debug_flag, env=dict(env or {}),
                inputs=list(inputs), skip_when=list(outs if skip_when is None else skip_when))


def build_stages(n_folds: int) -> list:
    return [
        ("data", [
            cmd("validate_data.py", outs=[f"{O}/data_summary.csv"]),
            cmd("step0_load_check.py", outs=[f"{O}/step0_load_check.csv"]),
        ]),
        ("s1", [  # event-frame dataset (read by step3 v2-v4) and contact-frame dataset (step1c, used from v5 on)
            cmd("lib/step1_decision_dataset.py", outs=[f"{C}/step1_passes.parquet", f"{C}/step1_players.parquet"]),
            cmd("step1c_decision_dataset.py", outs=[f"{C}/step1c_passes.parquet", f"{C}/step1c_players.parquet",
                                                    f"{O}/step1c_causal_velocity_selection.csv"],
                env={"AC_CONTACT_RULE": P.STEP1C_BOOTSTRAP_RULE.value}, skip_when=[f"{O}/step3v5_contact_tol_noise.csv"]),
            cmd("step1c_contact_tol.py", outs=[f"{O}/step3v5_contact_tol_noise.csv", f"{C}/step1c_contact_rules.parquet"]),
            cmd("step1c_decision_dataset.py", outs=[f"{C}/step1c_passes.parquet", f"{C}/step1c_players.parquet",
                                                    f"{O}/step1c_causal_velocity_selection.csv"],
                inputs=[f"{O}/step3v5_contact_tol_noise.csv"]),
        ]),
        ("s2", [
            cmd("step2_option_set.py", ["--frame", "event"], outs=[f"{C}/step2_options.parquet", f"{C}/step2_receptions.parquet"]),
            cmd("step2_option_set.py", ["--frame", "contact"], outs=[f"{C}/step2c_options.parquet", f"{C}/step2c_receptions.parquet"]),
        ]),
        ("s3", [
            cmd("step3v2_pass_success.py", outs=[f"{C}/step3v2_option_psuccess.parquet", f"{C}/step3v2_ball_frames.parquet"],
                minutes=156, debug_flag="--debug-matches"),
            cmd("step3v3_pass_success.py", ["--stage", "fit"], outs=[f"{C}/step3v3_option_psuccess.parquet", f"{C}/step3v3_fits.pkl"],
                minutes=330, debug_flag="--debug-matches"),
            cmd("step3v4_pass_success.py", ["--stage", "avail"], outs=[f"{C}/step3v4_avail.parquet"], debug_flag="--debug-matches"),
            cmd("step3v4_pass_success.py", ["--stage", "fit"], outs=[f"{C}/step3v4_option_psuccess.parquet", f"{C}/step3v4_fits.pkl"],
                minutes=215, debug_flag="--debug-matches"),
            cmd("step3v5_unhardcode.py", outs=[f"{O}/step3v5_unhardcode_dir.csv"]),
            cmd("step3v5_pass_success.py", ["--stage", "avail"], outs=[f"{C}/step3v5_avail.parquet"], minutes=3,
                debug_flag="--debug-matches"),
            cmd("step3v5_pass_success.py", ["--stage", "fit"], outs=[f"{C}/step3v5_option_psuccess.parquet", f"{C}/step3v5_fits.pkl"],
                minutes=1, debug_flag="--debug-matches"),
            cmd("step3v6_pass_success.py", ["--stage", "features"], outs=[f"{C}/step3v6_features.parquet"], debug_flag="--debug-matches"),
            cmd("step3v6_pass_success.py", ["--stage", "fit"], outs=[f"{C}/step3v6_option_psuccess.parquet", f"{C}/step3v6_fits.pkl"],
                minutes=8, debug_flag="--debug-matches"),
            cmd("step3v7_contest.py", ["build"], outs=[f"{C}/step3v7_contest.npz", f"{C}/step3v7_contest_meta.parquet"], minutes=6),
            cmd("step3v7_contest.py", ["kappa"], outs=[f"{C}/step3v7_kappa_run.txt"]),
            cmd("step3v7_pass_success.py", ["--stage", "features"], outs=[f"{C}/step3v7_pass_diag.parquet"], debug_flag="--debug-matches"),
            cmd("step3v7_pass_success.py", ["--stage", "fit"], outs=[f"{C}/step3v7_option_psuccess.parquet", f"{C}/step3v7_fits.pkl"],
                minutes=424, debug_flag="--debug-matches"),
            cmd("lib/step3v8_pretest.py", ["--stage", "slim"], outs=[f"{C}/step3v8_v7slim.pkl"]),
        ]),
        ("s4", [
            cmd("step4_value.py", ["--stage", "v3phys"], outs=[f"{O}/step4_v3_phys.log"], minutes=4),
            cmd("step4_value.py", ["--stage", "v3feas"], outs=[f"{C}/step5v3_feas.parquet"]),
            cmd("step4_value.py", ["--stage", "v3states"], outs=[f"{C}/step4_v3_real.parquet"], minutes=27),
            cmd("step4_value.py", ["--stage", "v3fit"], outs=[f"{C}/step4_models_v3.pkl"], minutes=5),
            cmd("step4_value.py", ["--stage", "v3pred"], outs=[f"{C}/step4_v3_option_values.parquet"]),
            cmd("step4_value.py", ["--stage", "v3report"], outs=[f"{O}/step4_v3_constants.csv"]),
            cmd("step4_value.py", ["--stage", "v3surf"], outs=[f"{C}/step3v8_surface_main.parquet"], minutes=2),
            cmd("step4_value.py", ["--stage", "altprep"], outs=[f"{C}/step4_alt_targets.parquet", f"{C}/step4_alt_W.json"]),
            cmd("step4_value.py", ["--stage", "altstates"], outs=[f"{C}/step4_alt_states_lossdest_f0.parquet"]),
            cmd("step4_value.py", ["--stage", "altfit", "--altw", "main"], outs=[f"{C}/step4_alt_option_values_W5.parquet"]),
            cmd("step4_value.py", ["--stage", "altfit", "--altw", "sens"], outs=[f"{C}/step4_alt_option_values_W30.parquet"]),
            cmd("step4_value.py", ["--stage", "altreport", "--altw", "main"], outs=[f"{C}/step4_alt_real_W5.parquet"]),
            cmd("step4_value.py", ["--stage", "altreport", "--altw", "sens"], outs=[f"{C}/step4_alt_real_W30.parquet"]),
        ]),
        ("s5", [
            cmd("step5_feasibility.py", ["--stage", "v5"], outs=[f"{O}/step5_v5_feas_chosen.csv", f"{C}/step5v5_final_option_values.parquet"], minutes=2),
            cmd("step5_gate.py", ["--stage", "v5all"], outs=[f"{C}/step5v5_option_outputs.parquet", f"{C}/step5v5_pass_outputs.parquet",
                                                         f"{O}/step5_constants.csv"]),
            cmd("step5_gate.py", ["--stage", "v6all"], outs=[f"{C}/step5v6_final_option_values.parquet"]),
        ]),
        ("pose", [  # pose files exist for 2 matches only (1925299, 1996435); needs orjson
            cmd("pose_extract.py", outs=["<POSE_DERIVED_DIR>/pose_1925299.npz", "<POSE_DERIVED_DIR>/pose_1996435.npz"]),
            cmd("orient_gt.py", outs=[f"{O}/orient_gt.log"]),
            cmd("orient_model.py", ["--stage", "select"], outs=[f"{C}/orient_select.json"]),
            cmd("orient_model.py", ["--stage", "cv"], outs=[f"{O}/orient_model_cv_1925299.log"]),
            cmd("orient_model.py", ["--stage", "report"], outs=[f"{O}/orient_acceptance.csv"]),
            cmd("orient_model.py", ["--stage", "final"], outs=[f"{C}/orient_model.pkl"]),
            cmd("orient_model.py", ["--stage", "spread"], outs=[f"{C}/orient_spread.pkl"]),
            cmd("orient_apply.py", ["--stage", "predict"], outs=[f"{C}/orient_passer_contact.parquet", f"{C}/orient_option_behind.parquet"]),
            cmd("orient_apply.py", ["--stage", "eval"], outs=[f"{O}/orient_apply_eval.log"]),
            cmd("orient_apply.py", ["--stage", "spread"], outs=[f"{O}/orient_apply_spread.log"]),
        ]),
        ("s3v9", [
            cmd("step3v9_turn.py", ["--stage", "learn"], outs=[f"{C}/step3v9_tmodel.pkl", f"{C}/step3v9_pose_rows.parquet"], minutes=1),
            cmd("step3v9_turn.py", ["--stage", "nodes"], outs=[f"{C}/step3v9_nodes.npz"], minutes=6),
            *[cmd("step3v9_turn.py", ["--stage", "fold", "--fold", str(k)], outs=[f"{C}/step3v9_fold{k}.parquet", f"{C}/step3v9_opts{k}.parquet"],
                  minutes=36) for k in range(n_folds)],
            cmd("step3v9_turn.py", ["--stage", "summary"], outs=[f"{C}/step3v9_option_p.parquet"], minutes=1),
            cmd("step5_v9_turn.py", ["--stage", "ev"], outs=[f"{C}/step5v9_pass_outputs.parquet", f"{C}/step5v9_option_outputs.parquet"],
                minutes=4),
        ]),
        ("battery", [
            cmd("step5_v9_turn.py", ["--stage", "battery", "--world", "main"], outs=[f"{O}/step5_v9_main_replicates.csv"], minutes=40),
            cmd("step5_v9_turn.py", ["--stage", "battery", "--world", "sens"], outs=[f"{O}/step5_v9_sens_replicates.csv"], minutes=55),
            cmd("step5_v9_turn.py", ["--stage", "summary"], outs=[f"{O}/step5_v9_crit3.csv"], minutes=1),
            cmd("step5_v7_battery.py", ["--tag", "step5_v74"], outs=[f"{O}/step5_v74_summary.csv"], minutes=168),
        ]),
        ("profiles", [
            cmd("profile_inputs_v9.py", ["--stage", "verify"], outs=[f"{C}/profile_pass_scores_v9.parquet", f"{O}/profile_inputs_v9_checks.csv"]),
            cmd("profile_inputs_v9.py", ["--stage", "sim"], outs=[f"{O}/profile_ci_coverage_sim.csv"]),
            cmd("build_profiles.py", outs=[f"{O}/profiles/profiles_Dturn.csv"]),
        ]),
        ("figures", [  # review animations of the final (v5) cases; the profile figures are written by build_profiles
            cmd("step5_animate.py", ["--stage", "anim", "--version", "v5"], outs=[f"{O}/step5_review_v5/anim"]),
            cmd("step5_animate.py", ["--stage", "page", "--version", "v5"], outs=[f"{O}/step5_review_v5/review_page.md"]),
        ]),
        ("video", [  # 60 s submission video from fig1/fig2 and the v8 view-cone GIF (needs imageio + imageio-ffmpeg)
            cmd("make_video.py", outs=[f"{O}/figures/video_1min.mp4"], minutes=2),
        ]),
    ]


STAGES = build_stages(P.V2_N_FOLDS.value)
NAMES = [s for s, _ in STAGES]


def resolve(p, fast=False):
    """Repo-relative path (under outputs/fast/ in fast mode), or <POSE_DERIVED_DIR>/... resolved through
    src/analytics_cup/config.py (.env) or, in fast mode, the environment run_all sets for the stages."""
    if p.startswith("<POSE_DERIVED_DIR>/"):
        if fast:
            return Path(os.environ["POSE_DERIVED_DIR"]) / p.split("/", 1)[1]
        from analytics_cup.config import POSE_DERIVED_DIR
        return POSE_DERIVED_DIR / p.split("/", 1)[1]
    if fast and p.startswith(f"{O}/"):
        return FAST_OUT / p[len(O) + 1:]
    return ROOT / p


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
        link = dst / "matches" / str(mid)
        if not link.exists():
            link.symlink_to(src / "matches" / str(mid), target_is_directory=True)
    return dst


def fast_env(env: dict) -> dict:
    """Environment of every stage in fast mode (see the module docstring)."""
    from analytics_cup.config import OPENDATA_DIR
    FAST_OUT.mkdir(parents=True, exist_ok=True)
    sub_ = fast_opendata(OPENDATA_DIR, FAST_OUT / "opendata", tuple(P.FAST_MATCHES.value))
    return dict(env, **{P.FAST_ENV.value: "1", "OPENDATA_DIR": str(sub_), "OUTPUT_DIR": str(FAST_OUT),
                        "POSE_DERIVED_DIR": str(FAST_OUT / "cache" / "pose_derived")})


def is_done(c, fast=False):
    """skip_when files all present, and no declared input newer than the oldest output."""
    gate = [resolve(p, fast) for p in c["skip_when"]]
    if not gate or not all(p.exists() for p in gate):
        return False
    ins = [resolve(p, fast) for p in c["inputs"]]
    outs = [resolve(p, fast) for p in c["outs"] if resolve(p, fast).exists()]
    if ins and outs and any(i.exists() for i in ins):
        return max(i.stat().st_mtime for i in ins if i.exists()) <= min(o.stat().st_mtime for o in outs)
    return True


def label(c):
    return " ".join([f"pipeline/{c['script']}"] + c["args"])


def module_name(c):
    return Path(c["script"]).stem


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="all", help=f"comma-separated subset of: {','.join(NAMES)}")
    ap.add_argument("--force", action="store_true", help="re-run commands even if their outputs exist")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--from-cache", action="store_true", help="run nothing: report outputs and import-check every script")
    ap.add_argument("--matches", type=int, default=0, help="quick mode on the first N matches where supported (step 3 fits)")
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
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    stages = STAGES
    if a.fast:
        env = fast_env(env)
        os.environ["POSE_DERIVED_DIR"] = env["POSE_DERIVED_DIR"]
        stages = build_stages(P.FAST_OVERRIDES.value["V2_N_FOLDS"])
        sel = [s for s in sel if s not in P.FAST_SKIP_STAGES.value]
        print(f"FAST MODE (not results): matches {P.FAST_MATCHES.value}, outputs in {FAST_OUT}")
    t_start = time.time()
    total, n_run, n_skip, fails = 0.0, 0, 0, []
    for name, cmds in stages:
        if name not in sel:
            continue
        mins = [c["minutes"] for c in cmds]
        known = sum(m for m in mins if m)
        print(f"\n== stage {name}: {len(cmds)} commands, approx {known:.0f} min{' + unknown' if None in mins else ''}")
        for c in cmds:
            have = is_done(c, a.fast)
            if a.matches:
                if not c["debug_flag"]:
                    print(f"   [no quick mode] {label(c)}")
                    continue
                args = c["args"] + [c["debug_flag"], str(a.matches)]
                todo = True
            else:
                args = c["args"]
                todo = a.force or not have
            line = " ".join([f"{k}={v}" for k, v in c["env"].items()] + [f"pipeline/{c['script']}"] + args)
            t_ = f"~{c['minutes']} min" if c["minutes"] else "~? min"
            if a.from_cache:
                r = subprocess.run([py, "-c", f"import _paths, {module_name(c)}"], cwd=PIPE,
                                   capture_output=True, text=True, env=env)
                imp = "import OK" if r.returncode == 0 else "IMPORT FAIL: " + (r.stderr.strip().splitlines() or ["?"])[-1]
                miss = [p for p in c["outs"] if not resolve(p, a.fast).exists()]
                print(f"   [skip:cache] {line}  | {imp} | outputs {'present' if not miss else 'MISSING ' + ', '.join(miss)}")
                if r.returncode != 0:
                    fails.append(line)
                n_skip += 1
                continue
            if not todo:
                print(f"   [skip] {line}  (outputs present)")
                n_skip += 1
                continue
            print(f"   [run ] {line}  ({t_})")
            n_run += 1
            if a.dry_run:
                continue
            t0 = time.time()
            r = subprocess.run([py, str(PIPE / c["script"])] + args, cwd=ROOT, env=dict(env, **c["env"]))
            total += time.time() - t0
            if r.returncode != 0:
                sys.exit(f"FAILED ({r.returncode}): {line}")
            miss = [p for p in c["outs"] if not resolve(p, a.fast).exists()]
            if miss and not a.matches:
                sys.exit(f"command finished but declared outputs are missing: {miss}")
    print(f"\n{n_run} to run, {n_skip} skipped" + (f"; ran {total / 60:.1f} min" if n_run and not a.dry_run else "")
          + (f"; wall {(time.time() - t_start) / 60:.1f} min" if a.fast and not a.dry_run else ""))
    if fails:
        sys.exit(f"{len(fails)} import failure(s)")


if __name__ == "__main__":
    main()
