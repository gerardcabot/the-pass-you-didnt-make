import pickle

import step5_v7_battery as B
import step5_v7_options as O
import step5_v9_turn as T
from analytics_cup import frames as fr

STEMS = sorted({f for _, _, f in B.TRUTHS} | {"step5v5_option_outputs", "step5v5_pass_outputs", "step3v7_option_psuccess",
                                               "step5v6_final_option_values", "step3v5_avail"})


def monkeypatched_path(path, remap):
    s = str(path)
    for k_, v_ in remap.items():
        s = s.replace(k_, v_)
    return s


def test_battery_reads_the_files_the_removed_monkeypatch_read():
    for remap in (T.SENS_REMAP, None):
        for stem in STEMS:
            plain = B.CACHE / f"{stem}.parquet"
            assert str(B.cache_file(stem, remap)) == monkeypatched_path(plain, remap or {})


def test_options_module_reads_the_files_the_removed_monkeypatch_read(monkeypatch):
    monkeypatch.setattr(O, "P_CACHE", B.CACHE)
    for remap in (T.SENS_REMAP, {}):
        monkeypatch.setattr(O, "P_REMAP", remap)
        for stem in STEMS:
            assert str(O.cache_file(stem)) == monkeypatched_path(B.CACHE / f"{stem}.parquet", remap)


def test_pandas_is_not_patched():
    import pandas as pd
    assert pd.read_parquet.__module__.startswith("pandas")


def test_redirect_renames_are_unchanged_and_recorded(tmp_path, capsys):
    fr.REDIRECTED.clear()
    p = fr.V5CachePath(tmp_path) / "step1_passes.parquet"
    assert p.name == f"step1c{fr.TAG}_passes.parquet"
    assert (fr.V5CachePath(tmp_path) / "step2_receptions.parquet").name == f"step3v5{fr.TAG}_receptions_credible.parquet"
    assert (fr.V5CachePath(tmp_path) / "step3v4_diag_lofted.parquet").name == "step3v4_diag_lofted.parquet"
    assert (fr.V7OutPath(tmp_path) / "step3v6_fits.pkl").name == "step3v7_fits.pkl"
    fr.V5CachePath(tmp_path) / "step1_passes.parquet"
    log = fr.redirect_log()
    assert ("V5CachePath", "step1_passes.parquet", f"step1c{fr.TAG}_passes.parquet") in log
    assert not any(a == "step3v4_diag_lofted.parquet" for _, a, _ in log)
    err = capsys.readouterr().err
    assert err.count("[frames] V5CachePath: step1_passes.parquet ->") == 1


def test_redirect_paths_pickle(tmp_path):
    p = fr.V5CachePath(tmp_path)
    q = pickle.loads(pickle.dumps(p))
    assert type(q) is fr.V5CachePath and (q / "step1_x.parquet").name == f"step1c{fr.TAG}_x.parquet"
