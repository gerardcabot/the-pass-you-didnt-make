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
    noise = f"{run_all.O}/step3v5_contact_tol_noise.csv"
    s1c = [i for i, (_, c) in enumerate(cs) if c["script"] == "step1c_decision_dataset.py"]
    tol = index_of("step1c_contact_tol.py")
    assert len(s1c) == 2 and s1c[0] < tol < s1c[1]
    assert cs[s1c[0]][1]["env"] == {"AC_CONTACT_RULE": P.STEP1C_BOOTSTRAP_RULE.value}
    assert cs[s1c[0]][1]["skip_when"] == [noise]
    assert cs[s1c[1]][1]["inputs"] == [noise] and not cs[s1c[1]][1]["env"]


def test_no_script_reads_a_declared_output_of_a_later_command():
    prod = first_producer()
    cs = commands()
    late = []
    for i, (_, c) in enumerate(cs):
        src = (run_all.PIPE / c["script"]).read_text(encoding="utf-8")
        bootstrap_of = {Path(f).name for f in c["skip_when"]} - {Path(f).name for f in c["outs"]}
        for name in set(LITERAL.findall(src)) - bootstrap_of:
            j = prod.get(name)
            if j is not None and j > i and cs[j][1]["script"] != c["script"]:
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


def test_is_done_reruns_when_an_input_is_newer(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "ROOT", tmp_path)
    out, inp = tmp_path / "out.csv", tmp_path / "in.csv"
    c = run_all.cmd("x.py", outs=["out.csv"], inputs=["in.csv"])
    assert not run_all.is_done(c)
    out.write_text("o")
    assert run_all.is_done(c)
    inp.write_text("i")
    t = time.time()
    os.utime(out, (t - 10, t - 10))
    os.utime(inp, (t, t))
    assert not run_all.is_done(c)
    gate = run_all.cmd("x.py", outs=["missing.csv"], skip_when=["in.csv"])
    assert run_all.is_done(gate)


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
