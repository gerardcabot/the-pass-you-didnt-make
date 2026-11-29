import os
import shutil
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

from analytics_cup import evaluate as E
from analytics_cup import paths
from conftest import ROOT
from test_evaluate import build_tree

FRESH_VENV_ENV = "AC_TEST_FRESH_VENV"
DIST = "analytics-cup"


def pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def pins(lines: list[str]) -> set[str]:
    return {ln.split("#")[0].strip().lower() for ln in lines if ln.split("#")[0].strip()}


def is_installed() -> bool:
    try:
        metadata.distribution(DIST)
    except metadata.PackageNotFoundError:
        return False
    return True


def clean_env(**extra: str) -> dict[str, str]:
    keep = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "OPENDATA_DIR", "OUTPUT_DIR", "POSE_DIR"}}
    return {**keep, **extra}


def test_declared_dependencies_are_the_pins_of_requirements_txt() -> None:
    meta = pyproject()["project"]
    declared = pins(meta["dependencies"] + meta["optional-dependencies"]["test"])
    locked = pins((ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines())
    assert declared == locked


def test_the_package_lives_in_the_src_layout() -> None:
    cfg = pyproject()["tool"]["setuptools"]["packages"]["find"]
    assert cfg["where"] == ["src"]
    assert (ROOT / "src" / "analytics_cup" / "__init__.py").is_file()
    assert pyproject()["project"]["name"].replace("-", "_") == "analytics_cup"


@pytest.mark.skipif(not is_installed(), reason=f"{DIST} is not installed here: pip install -e .")
def test_the_installed_package_resolves_without_path_tweaks(tmp_path: Path) -> None:
    code = ("import analytics_cup; from importlib import metadata; "
            "print(callable(analytics_cup.evaluate_possession), callable(analytics_cup.evaluate_pass), "
            f"callable(analytics_cup.plot_pass), metadata.version({DIST!r}))")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=tmp_path,
                       env=clean_env())
    assert r.stdout.split() == ["True", "True", "True", pyproject()["project"]["version"]], r.stderr[-2000:]


def test_the_api_reads_output_dir_and_opendata_dir_from_the_environment(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    tree = build_tree(tmp_path)
    monkeypatch.setenv("OUTPUT_DIR", str(tree.outputs))
    monkeypatch.setenv("OPENDATA_DIR", str(tree.opendata))
    t = E.evaluate_possession(1, event_id="8_1")
    assert len(t) and t["passer_name"].notna().all()


def test_a_missing_output_folder_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match=r"OUTPUT_DIR resolves to .*nowhere.*pass outputs="):
        E.evaluate_pass(1, "8_1")
    with pytest.raises(FileNotFoundError, match=r"outputs=.*elsewhere.*set OUTPUT_DIR"):
        E.evaluate_pass(1, "8_1", outputs=tmp_path / "elsewhere")


def test_a_missing_opendata_variable_says_how_to_fix_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tree = build_tree(tmp_path)
    monkeypatch.delenv("OPENDATA_DIR", raising=False)
    with pytest.raises(RuntimeError, match=r"OPENDATA_DIR is not set.*pass opendata="):
        E.evaluate_possession(1, event_id="8_1", outputs=tree.outputs)
    with pytest.raises(FileNotFoundError, match=r"1_dynamic_events.csv is missing.*pass opendata=.*set OPENDATA_DIR"):
        E.evaluate_possession(1, event_id="8_1", outputs=tree.outputs, opendata=tmp_path / "empty")


def test_the_default_output_folder_is_the_workspace_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    assert paths.output_dir() == paths.WORKSPACE / "outputs"


def test_an_installed_package_reads_only_the_location_variables_of_a_dotenv(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("# c\nOPENDATA_DIR='/a'\nAC_TEST_FOREIGN=1\nOUTPUT_DIR=/b\n", encoding="utf-8")
    monkeypatch.setattr(os, "environ", {"OUTPUT_DIR": "/set"})
    paths.load_dotenv(env, paths.LOCATION_VARIABLES)
    assert os.environ == {"OPENDATA_DIR": "/a", "OUTPUT_DIR": "/set"}
    paths.load_dotenv(env)
    assert os.environ == {"OPENDATA_DIR": "/a", "OUTPUT_DIR": "/set", "AC_TEST_FOREIGN": "1"}


@pytest.mark.skipif(not os.environ.get(FRESH_VENV_ENV),
                    reason=f"{FRESH_VENV_ENV} (installs the pins, needs network) not set")
def test_a_wheel_installed_in_a_fresh_venv_serves_the_api(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv, "uv is needed to build the fresh environment"
    source = tmp_path / "source"
    source.mkdir()
    shutil.copytree(ROOT / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    for name in ("pyproject.toml", "README.md", "LICENSE.md"):
        shutil.copy(ROOT / name, source / name)
    venv = tmp_path / "venv"
    py = venv / "bin" / "python"
    subprocess.run([uv, "venv", "--python", f"{sys.version_info.major}.{sys.version_info.minor}", str(venv)],
                   check=True, capture_output=True)
    subprocess.run([uv, "pip", "install", "--python", str(py), str(source)], check=True, capture_output=True)
    tree = build_tree(tmp_path / "data")
    work = tmp_path / "work"
    work.mkdir()
    (work / ".env").write_text(f"OPENDATA_DIR={tree.opendata}\nOUTPUT_DIR={tree.outputs}\n", encoding="utf-8")
    code = ("import analytics_cup, os; from analytics_cup import evaluate_possession; "
            "t = evaluate_possession(1, event_id='8_1'); "
            "print(len(t), t['passer_name'].iloc[0], 'site-packages' in analytics_cup.__file__)")
    r = subprocess.run([str(py), "-I", "-c", code], capture_output=True, text=True, cwd=work, env=clean_env())
    assert r.stdout.split() == [str(int((tree.options["match_id"] == 1).sum())), "P1", "True"], r.stderr[-2000:]

