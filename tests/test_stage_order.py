import json
import os
import re
import time
from pathlib import Path

import run_all
from analytics_cup import params as P

LITERAL = re.compile(r"""["']([A-Za-z0-9_]+\.(?:parquet|pkl|npz|json|csv))["']""")


def commands(stages=None):
    return [(name, c) for name, cmds in (stages or run_all.STAGES) for c in cmds]


def first_producer(stages=None):
    prod = {}
    for i, (_, c) in enumerate(commands(stages)):
        for o in c["outs"]:
            prod.setdefault(Path(o).name, i)
    return prod


def index_of(script, args=()):
    return next(i for i, (_, c) in enumerate(commands()) if c["script"] == script and c["args"][:len(args)] == list(args))


def test_v7slim_produced_before_its_readers():
    prod = first_producer()
    assert "step3v8_v7slim.pkl" in prod
    assert prod["step3v8_v7slim.pkl"] > index_of("step3v7_pass_success.py", ("--stage", "fit"))
    assert prod["step3v8_v7slim.pkl"] < index_of("step4_value.py", ("--stage", "v3phys"))
    assert prod["step3v8_v7slim.pkl"] < index_of("step3v9_turn.py", ("--stage", "learn"))


def test_contact_noise_learned_before_the_final_contact_dataset():
    cs = commands()
    s1c = [i for i, (_, c) in enumerate(cs) if c["script"] == "step1c_decision_dataset.py"]
    tol = index_of("step1c_contact_tol.py")
    assert len(s1c) == 2 and s1c[0] < tol < s1c[1]
    assert cs[s1c[0]][1]["env"] == {"AC_CONTACT_RULE": P.STEP1C_BOOTSTRAP_RULE.value}
    assert not cs[s1c[1]][1]["env"]


HISTORICAL = ("step3v3_", "step3v4_fits", "step3v4_diag", "step3v5_fits", "step3v6_fits", "step3v6_pass_diag",
              "step4_v4_", "step4_pt_", "step4_os_", "step4_jd_", "step5_pass_outputs", "step5_option_outputs",
              "step5v2_", "step5v4_", "step5_constants")


def test_final_chain_runs_no_historical_stage():
    labels = [run_all.label(c) for _, c in commands()]
    for bad in ("v5all", "v6all", "jdrep", "v4report", "--stage report3x", "step3v3_pass_success", "step5_animate"):
        assert not any(bad in x for x in labels), bad
    outs = [Path(o).name for _, c in commands() for o in c["outs"]]
    assert not [o for o in outs if o.startswith(HISTORICAL)]
    assert len(set(labels)) == len(labels)


def test_no_script_reads_a_declared_output_of_a_later_command():
    prod = first_producer()
    cs = commands()
    multi = {c["script"]: sum(c_["script"] == c["script"] for _, c_ in cs) for _, c in cs}
    late = []
    for i, (_, c) in enumerate(cs):
        src = (run_all.PIPE / c["script"]).read_text(encoding="utf-8")
        bootstrap_of = {"step3v5_contact_tol_noise.csv", "step1c_contact_rules.parquet"} if c["env"] else set()
        for name in set(LITERAL.findall(src)) - bootstrap_of:
            j = prod.get(name)
            if j is not None and j > i and cs[j][1]["script"] != c["script"] and multi[c["script"]] == 1:
                late.append((c["script"], c["args"], name, cs[j][1]["script"]))
    assert not late, late


def test_fold_commands_follow_the_fold_count():
    for n in (P.V2_N_FOLDS.value, P.FAST_OVERRIDES.value["V2_N_FOLDS"]):
        folds = [c for _, c in commands(run_all.build_stages(n)) if c["args"][:2] == ["--stage", "fold"]]
        assert [c["args"][-1] for c in folds] == [str(k) for k in range(n)]


def test_fast_paths_never_point_at_the_real_outputs():
    p = run_all.resolve(f"{run_all.C}/step3v8_v7slim.pkl", fast=True)
    assert p == run_all.FAST_OUT / "cache" / "step3v8_v7slim.pkl"
    assert run_all.resolve(f"{run_all.C}/step3v8_v7slim.pkl") == run_all.ROOT / "outputs" / "cache" / "step3v8_v7slim.pkl"


def test_declared_outputs_follow_output_dir(tmp_path, monkeypatch):
    from analytics_cup import config
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    assert run_all.resolve(f"{run_all.C}/step3v7_fits.pkl") == tmp_path / "cache" / "step3v7_fits.pkl"
    assert run_all.resolve(f"{run_all.C}/step3v7_fits.pkl", fast=True) == run_all.FAST_OUT / "cache" / "step3v7_fits.pkl"


def test_from_scratch_is_not_skipped_by_tracked_outputs(tmp_path, monkeypatch):
    from analytics_cup import config
    monkeypatch.setattr(run_all, "ROOT", tmp_path)
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "outputs")
    up, c = run_all.cmd("a.py", outs=["outputs/a.csv"]), run_all.cmd("b.py", outs=["outputs/b.csv"])
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "b.csv").write_text("tracked")
    assert not run_all.is_done(c, [up])
    run_all.write_stamp(c)
    assert run_all.is_done(c, [up])
    (tmp_path / "outputs" / "a.csv").write_text("a")
    run_all.write_stamp(up)
    t = time.time()
    os.utime(run_all.stamp_path(c), (t - 10, t - 10))
    assert not run_all.is_done(c, [up])
    (tmp_path / "outputs" / "b.csv").unlink()
    run_all.write_stamp(c)
    assert not run_all.is_done(c, [up])


def test_stray_fast_flag_is_removed_from_a_real_run():
    env = run_all.stage_env({P.FAST_ENV.value: "1", "X": "y"}, fast=False)
    assert P.FAST_ENV.value not in env and env["X"] == "y"


def test_fast_opendata_repoints_a_broken_link(tmp_path):
    src = tmp_path / "src"
    (src / "matches" / "1").mkdir(parents=True)
    (src / "matches.json").write_text('[{"id": 1}]', encoding="utf-8")
    dst = tmp_path / "dst"
    (dst / "matches").mkdir(parents=True)
    (dst / "matches" / "1").symlink_to(tmp_path / "gone", target_is_directory=True)
    run_all.fast_opendata(src, dst, (1,))
    assert (dst / "matches" / "1").resolve() == (src / "matches" / "1").resolve()


def test_fast_opendata_subset(tmp_path):
    src = tmp_path / "src"
    for mid in (1, 2, 3):
        (src / "matches" / str(mid)).mkdir(parents=True)
    (src / "matches.json").write_text('[{"id": 1}, {"id": 2}, {"id": 3}]', encoding="utf-8")
    dst = run_all.fast_opendata(src, tmp_path / "dst", (1, 3))
    run_all.fast_opendata(src, tmp_path / "dst", (1, 3))
    assert (dst / "matches.json").read_text(encoding="utf-8").count('"id"') == 2
    assert sorted(p.name for p in (dst / "matches").iterdir()) == ["1", "3"]
    assert (dst / "matches" / "1").resolve() == (src / "matches" / "1").resolve()


def test_a_stamp_written_under_other_switches_does_not_count(tmp_path, monkeypatch):
    from analytics_cup import config
    monkeypatch.setattr(run_all, "ROOT", tmp_path)
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "outputs")
    c = run_all.cmd("b.py", outs=["outputs/b.csv"])
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "b.csv").write_text("b")
    argmin, one_se = {"SELECTION_RULE": "argmin", "git_head": "h"}, {"SELECTION_RULE": "one_se", "git_head": "h"}
    run_all.write_stamp(c, settings=argmin)
    assert run_all.is_done(c, [], settings=argmin)
    assert not run_all.is_done(c, [], settings=one_se)
    stamp = json.loads(run_all.stamp_path(c, settings=argmin).read_text())
    assert stamp["settings"] == argmin and stamp["command"] == run_all.label(c)


def test_run_settings_name_the_result_switches_and_the_code_state():
    s = run_all.run_settings({"AC_CONTACT_TAG": "x", "PATH": "/bin", P.SELECTION_ENV.value: "argmin"})
    assert s["SELECTION_RULE"] == P.SELECTION_RULE.value and s["V4_BALL_AFTER_T"] == P.V4_BALL_AFTER_T.value
    assert s["AC_CONTACT_TAG"] == "x" and "PATH" not in s and P.SELECTION_ENV.value not in s
    assert {"git_head", "code_diff"} <= set(s)
