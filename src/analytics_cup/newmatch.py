"""API Mode 2: the option table of passes of a match outside the run, from the run's model bundle (design:
docs/notes/api_mode2.md; bundle: pipeline/model_bundle.py, run_all.py stage `bundle`).

Implemented here: reading and checking the bundle, the fold rule (a match of the run uses its own fold's models, as
the run did; a new match uses every fold model), the f and pi predictions of one fold through the chain's own
prediction functions (step5_feasibility.feas_index, step5_gate.pi_predict), EV / pi / D of one fold exactly as
step5_gate.stage_v2build computes them, the combination of the fold tables (mean of every column, SD over folds of
EV and D), the builder of the per-fold component tables of a raw match (build_components: the chain's per-match
commands and pipeline/newmatch_inputs.py on a scratch run folder, design section 4) and the public entry
evaluate_new_match (the option table in the columns of analytics_cup.evaluate, Mode 1).

    from analytics_cup.newmatch import evaluate_new_match, load_bundle
    t = evaluate_new_match("path/to/matches/<id>", load_bundle("<run>/cache/model_bundle"), workdir="scratch/<id>")

Needs a source checkout: the per-match code and the prediction functions live in pipeline/.
"""
import hashlib
import importlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import BinaryIO

import numpy as np
import pandas as pd

from . import params as P
from .coach import CoachModel, coach_choice

KEYS =["match_id", "event_id"]
OKEYS = KEYS + ["player_id"]
COMPONENTS = ["p_success", "p_executable", "v_success", "v_loss", "v_not_executed", "pi_raw"]
FOLD_MEAN_COLUMNS = ["p_success", "p_executable", "v_success", "v_loss", "v_not_executed", "pi", "ev", "ev_typical",
                     "d_pass", "d_if_chosen"]
CONTEXT_MEAN_COLUMNS = ["p_success_no_turn", "dest_x", "dest_y", "def_dist_at_reception", "def_dist_at_reception_cv"]
"""Fold-dependent context columns of a component table (the chosen option's reception point is the fold record's
out-of-fold expected destination, and the states built on it differ by fold): averaged over folds like
FOLD_MEAN_COLUMNS when present."""
MODE2_COLUMNS = ["ev_fold_sd", "d_pass_fold_sd", "n_folds"]
PIPELINE = Path(__file__).resolve().parents[2] / "pipeline"


@dataclass(frozen=True)
class Bundle:
    root: Path
    manifest: dict

    @property
    def folds(self) -> dict[int, int]:
        return {int(m): int(k) for m, k in self.manifest["folds"].items()}

    @property
    def fold_ids(self) -> list[int]:
        return sorted(set(self.folds.values()))

    def path(self, rel: str) -> Path:
        if rel not in self.manifest["files"]:
            raise KeyError(f"{rel} is not a file of the model bundle {self.root}")
        return self.root / rel

    def pickle(self, rel: str) -> object:
        """Unpickled bundle file; a pickle written by a pipeline script run as __main__ (params.API_BUNDLE_MAIN_MODULES)
        resolves __main__ to that script's module."""
        main = P.API_BUNDLE_MAIN_MODULES.value.get(rel)
        with open(self.path(rel), "rb") as fh:
            if main is None:
                return pickle.load(fh)
            _pipeline()
            return _MainUnpickler(fh, importlib.import_module(main)).load()


class _MainUnpickler(pickle.Unpickler):
    def __init__(self, fh: BinaryIO, main: ModuleType):
        super().__init__(fh)
        self.main = main

    def find_class(self, module: str, name: str) -> object:
        if module == "__main__":
            return getattr(self.main, name)
        return super().find_class(module, name)


def load_bundle(path: str | Path, verify: bool = True) -> Bundle:
    """The bundle folder written by pipeline/model_bundle.py (<OUTPUT_DIR>/cache/<API_BUNDLE_DIR>); with verify, every
    file must match the SHA-256 of the manifest (RuntimeError otherwise)."""
    root = Path(path)
    mf = root / "manifest.json"
    if not mf.is_file():
        raise FileNotFoundError(f"{mf} is missing: run run_all.py (stage bundle) or pipeline/model_bundle.py")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    if verify:
        bad = [rel for rel, h in manifest["files"].items() if _sha256(root / rel) != h]
        if bad:
            raise RuntimeError(f"model bundle {root}: files differ from the manifest: {bad}")
    return Bundle(root, manifest)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_folds(bundle: Bundle, match_id: int) -> list[int]:
    """Folds whose models predict this match: its own fold when the match is in the run (those models never saw it,
    as in the run), every fold for a new match (design section 2)."""
    k = bundle.folds.get(int(match_id))
    return bundle.fold_ids if k is None else [k]


def _pipeline() -> None:
    for d in (PIPELINE.parent / "src", PIPELINE / "lib", PIPELINE):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    if not PIPELINE.is_dir():
        raise RuntimeError("API Mode 2 needs a source checkout: the prediction functions live in pipeline/")


def predict_f(bundle: Bundle, fold: int, G: np.ndarray, Z3: np.ndarray | None = None) -> np.ndarray:
    """f = P_exec of the run's chosen v5 execution model with the fold's coefficients: G = execution geometry
    (n_pass, K, m) as step5_feasibility.kern builds it, standardised with the fold's mu, sd; Z3 = logit of the v3 f,
    needed only when the run chose M3_calmap."""
    _pipeline()
    from scipy.special import expit
    import step5_feasibility as F
    m = bundle.pickle(f"cache/{P.STEP5_V5_MODELS_FILE.value}")
    fm = m["folds"][int(fold)]
    if m["chosen"] == "M3_calmap" and Z3 is None:
        raise ValueError("the run chose M3_calmap: Z3 (logit of the v3 f) is required")
    return expit(F.feas_index(m["chosen"], fm[m["chosen"]], (G - fm["mu"]) / fm["sd"], Z3))


def predict_pi(bundle: Bundle, fold: int, avail: pd.DataFrame, nn_def_d: np.ndarray) -> pd.DataFrame:
    """Block D (p_avail) and pi' (pi_raw when params.PI_CTX, else block D) per option row of `avail` (the option
    features of step3v5 --stage avail, whole passes, sorted by match, event, player) with the fold's fits and the run's
    avail_scaling; nn_def_d = distance from the reception point to the nearest defender in the PI_CTX_STATES state."""
    _pipeline()
    import step3v4_pass_success as v4
    import step5_gate as G
    m = bundle.pickle(f"cache/{P.PI_CTX_MODELS_FILE.value}")
    fm = m["folds"][int(fold)]
    X, _ = v4.avail_design(avail, m["avail_knots"], m["avail_scal"])
    grp = avail.groupby(KEYS, sort=False).ngroup().to_numpy()
    fit = G.CtxFit(fm["ctx_beta"], fm["ctx_knots"], fm["ctx_mu"], fm["ctx_sd"], 0)
    p_pi, p_ctx = G.pi_predict(X, G.pi_ctx_d1a(np.asarray(nn_def_d, float)), grp, fm["block_d"], fit)
    return avail[OKEYS].assign(p_avail=p_pi, pi_raw=p_ctx if P.PI_CTX.value else p_pi)


def fold_table(c: pd.DataFrame) -> pd.DataFrame:
    """EV, pi, typical EV and D of one fold, as step5_gate.stage_v2build: c holds per option OKEYS, is_option (M,
    non-offside options plus the chosen one), chosen and COMPONENTS. EV = f (P V_s + (1 - P) V_l) + (1 - f) V_ne;
    pi = pi_raw renormalised over M (NaN for the whole pass when it sums to 0); D = EV_chosen - sum_M pi EV. Rows are
    returned sorted by OKEYS."""
    missing = [x for x in OKEYS + ["is_option", "chosen"] + COMPONENTS if x not in c]
    if missing:
        raise ValueError(f"component table misses {missing}")
    t = c.sort_values(OKEYS).reset_index(drop=True)
    m = t["is_option"].to_numpy(bool) | t["chosen"].to_numpy(bool)
    if (t.groupby(KEYS)["chosen"].sum() != 1).any():
        raise ValueError("every pass needs exactly one chosen option")
    f, p = t["p_executable"].to_numpy(float), t["p_success"].to_numpy(float)
    t["ev"] = (f * p * t["v_success"].to_numpy(float) + f * (1 - p) * t["v_loss"].to_numpy(float)
               + (1 - f) * t["v_not_executed"].to_numpy(float))
    pir = np.where(m, np.nan_to_num(t["pi_raw"].to_numpy(float), nan=0.0), 0.0)
    s = _pass_sum(pir, t)
    t["pi"] = np.where(s > 0, pir / np.where(s > 0, s, 1.0), np.nan)
    t["is_option"] = m
    t["ev_typical"] = _pass_sum(t["pi"].to_numpy() * np.where(m, t["ev"].to_numpy(), 0.0), t)
    chosen_ev = t["ev"].where(t["chosen"].astype(bool)).groupby([t["match_id"], t["event_id"]]).transform("max")
    t["d_pass"] = chosen_ev.to_numpy() - t["ev_typical"].to_numpy()
    t["d_if_chosen"] = np.where(m, t["ev"] - t["ev_typical"], np.nan)
    return t


def _pass_sum(x: np.ndarray, t: pd.DataFrame) -> np.ndarray:
    """Sum of x over the rows of each pass, repeated on every row (NaN if any term is NaN); t sorted by OKEYS. With
    the same number of options in every pass it is the row sum of the (pass, option) matrix, the reduction
    stage_v2build uses, so the result is the chain's bit for bit."""
    sizes = t.groupby(KEYS, sort=False).size().to_numpy()
    if (sizes == sizes[0]).all():
        return np.repeat(x.reshape(len(sizes), sizes[0]).sum(1), sizes[0])
    return pd.Series(x).groupby([t["match_id"].to_numpy(), t["event_id"].to_numpy()]).transform(
        lambda v: v.sum(min_count=len(v))).to_numpy()


def combine_folds(tables: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """One table from the fold tables of the same options (design section 2): the mean over folds of
    FOLD_MEAN_COLUMNS (and of CONTEXT_MEAN_COLUMNS present in every table), ev_fold_sd and d_pass_fold_sd (SD over
    folds, ddof 0; 0 with one fold), n_folds, is_best_ev on the mean EV. The options and the chosen one must agree
    across folds (ValueError otherwise); other columns are taken from the first fold's table."""
    if not tables:
        raise ValueError("no fold table")
    ts = [t.sort_values(OKEYS).reset_index(drop=True) for t in tables.values()]
    base = ts[0]
    for t in ts[1:]:
        if not t[OKEYS].equals(base[OKEYS]) or not t["chosen"].equals(base["chosen"]):
            raise ValueError("fold tables do not describe the same options")
    mean_cols = FOLD_MEAN_COLUMNS + [c for c in CONTEXT_MEAN_COLUMNS if all(c in t for t in ts)]
    out = base.drop(columns=[c for c in mean_cols if c in base]).copy()
    for col in mean_cols:
        out[col] = np.mean(np.stack([t[col].to_numpy(float) for t in ts]), axis=0)
    out["ev_fold_sd"] = np.std(np.stack([t["ev"].to_numpy(float) for t in ts]), axis=0)
    out["d_pass_fold_sd"] = np.std(np.stack([t["d_pass"].to_numpy(float) for t in ts]), axis=0)
    out["n_folds"] = len(ts)
    e = np.where(out["is_option"], out["ev"], -np.inf)
    out["is_best_ev"] = pd.Series(e).groupby([out["match_id"], out["event_id"]]).transform("max").to_numpy() == e
    out["is_best_ev"] &= out["is_option"].to_numpy(bool)
    return out


def evaluate_components(bundle: Bundle, match_id: int, components: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    """Option table of the passes of `match_id` from per-fold component tables (fold -> table for fold_table); the
    folds given must be exactly model_folds(bundle, match_id)."""
    want = model_folds(bundle, match_id)
    if sorted(components) != want:
        raise ValueError(f"match {match_id} needs the models of folds {want}, got {sorted(components)}")
    return combine_folds({k: fold_table(c) for k, c in components.items()})


def raw_match_id(match_dir: str | Path) -> int:
    """Match id of a SkillCorner open-data match folder: the one <id>_match.json, with <id>_tracking_extrapolated.jsonl
    and <id>_dynamic_events.csv next to it (FileNotFoundError / ValueError otherwise)."""
    d = Path(match_dir)
    found = sorted(d.glob("*_match.json"))
    if len(found) != 1:
        raise ValueError(f"{d}: expected one <id>_match.json, found {[f.name for f in found]}")
    mid = found[0].name[:-len("_match.json")]
    if not mid.isdigit():
        raise ValueError(f"{found[0]}: the match id must be an integer")
    missing = [n for n in (f"{mid}_tracking_extrapolated.jsonl", f"{mid}_dynamic_events.csv") if not (d / n).is_file()]
    if missing:
        raise FileNotFoundError(f"{d}: missing {missing}")
    return int(mid)


def scratch_run(match_dir: str | Path, bundle: Bundle, workdir: str | Path,
                extra_env: Mapping[str, str] | None = None) -> tuple[int, dict[str, str]]:
    """Scratch run folder for one raw match (design section 4): <workdir>/opendata (matches.json with the match only,
    matches/<id> linked to match_dir, copied where symlinks are not allowed) and <workdir>/outputs pre-seeded with the
    bundle's run-level files. Returns the match id and the environment of the chain's commands (OUTPUT_DIR, CACHE_DIR,
    OPENDATA_DIR, POSE_DERIVED_DIR inside the scratch folder; AC_FAST as in the bundle's run; contact-rule variants
    removed); extra_env is added after that removal (WHEN pretest: the contact rule of hypothetical releases)."""
    mid = raw_match_id(match_dir)
    w = Path(workdir).resolve()
    od, out = w / "opendata", w / "outputs"
    if out.exists():
        shutil.rmtree(out)
    (out / "cache" / "pose_derived").mkdir(parents=True)
    (od / "matches").mkdir(parents=True, exist_ok=True)
    (od / "matches.json").write_text(json.dumps([{"id": mid}]), encoding="utf-8")
    link = od / "matches" / str(mid)
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.is_dir():
        shutil.rmtree(link)
    try:
        link.symlink_to(Path(match_dir).resolve(), target_is_directory=True)
    except OSError:
        shutil.copytree(match_dir, link)
    for rel in bundle.manifest["files"]:
        if rel.startswith("run/"):
            shutil.copy2(bundle.path(rel), out / rel[len("run/"):])
    env = {k: v for k, v in os.environ.items() if k not in ("AC_CONTACT_RULE", "AC_CONTACT_TAG")}
    env.update(OUTPUT_DIR=str(out), CACHE_DIR=str(out / "cache"), OPENDATA_DIR=str(od),
               POSE_DERIVED_DIR=str(out / "cache" / "pose_derived"), PYTHONIOENCODING="utf-8")
    if bundle.manifest["settings"]["AC_FAST"] == "1":
        env[P.FAST_ENV.value] = "1"
    else:
        env.pop(P.FAST_ENV.value, None)
    env.update(extra_env or {})
    return mid, env


def build_components(match_dir: str | Path, bundle: Bundle, workdir: str | Path, folds: list[int] | None = None,
                     ref_nodes: str | Path | None = None,
                     extra_env: Mapping[str, str] | None = None) -> dict[int, pd.DataFrame]:
    """Per-fold component tables (fold -> table for fold_table) of the passes of a raw match folder, built on a scratch
    run folder in workdir by the chain's own per-match code with the bundle's models: params.API_NEWMATCH_COMMANDS,
    then params.API_NEWMATCH_DRIVER (pipeline/newmatch_inputs.py). folds defaults to model_folds(bundle, match id).
    ref_nodes (diagnostic): a step3v9 nodes file whose nodes give the extra column p_success_ref_nodes. The commands'
    output goes to <workdir>/logs; a failing command raises RuntimeError naming its log."""
    _pipeline()
    mid, env = scratch_run(match_dir, bundle, workdir, extra_env)
    out, logs = Path(env["OUTPUT_DIR"]), Path(workdir).resolve() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    folds = model_folds(bundle, mid) if folds is None else [int(k) for k in folds]
    cmds = [list(c) for c in P.API_NEWMATCH_COMMANDS.value]
    cmds.append([P.API_NEWMATCH_DRIVER.value, "--bundle", str(Path(bundle.root).resolve()), "--match", str(mid),
                 "--folds", ",".join(map(str, folds))]
                + ([] if ref_nodes is None else ["--ref-nodes", str(Path(ref_nodes).resolve())]))
    for i, (script, *args) in enumerate(cmds):
        log = logs / f"{i:02d}_{Path(script).stem}.log"
        with open(log, "w", encoding="utf-8") as fh:
            r = subprocess.run([sys.executable, str(PIPELINE / script), *args], cwd=PIPELINE.parent, env=env,
                               stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise RuntimeError(f"API Mode 2: {script} {' '.join(args)} failed ({r.returncode}) on match {mid}; see {log}")
        if Path(script).name == "step1c_decision_dataset.py":
            for name in P.API_NEWMATCH_RESTORE.value:
                shutil.copy2(bundle.path(f"run/{name}"), out / name)
    return {k: pd.read_parquet(out / "cache" / P.API_NEWMATCH_COMPONENTS.value.format(fold=k)) for k in folds}


def evaluate_new_match(match_dir: str | Path, bundle: Bundle, *, workdir: str | Path | None = None,
                       priorities: str | Mapping[str, float] | CoachModel = "ev") -> pd.DataFrame:
    """Option table of every pass of a raw match folder (<id>_match.json, <id>_tracking_extrapolated.jsonl,
    <id>_dynamic_events.csv) with the run's model bundle: the columns of analytics_cup.evaluate (BASE_COLUMNS, the
    dim_<name> columns, priority_score, is_best_priority, ev_cost, follows_priority, ev_cost_of_choice_vs_priority)
    then ev_fold_sd, d_pass_fold_sd and n_folds. A match of the bundle's run uses its own fold's models, any other match
    every fold model (mean of the fold tables, design section 2). Out of scope (design section 6): no_good_option /
    no_good_option_kind and viable are missing (the run-level references they need are not in the bundle), perception
    needs pose files (missing); the within-set scales of the priorities are the bundle run's (the
    params.API_POOLED_WEIGHTS_FILE json).
    workdir: scratch folder (kept; its logs/ hold every command's output); default a temporary folder, removed."""
    from .dimensions import resolve_priorities
    if workdir is None:
        with tempfile.TemporaryDirectory() as tmp:
            return evaluate_new_match(match_dir, bundle, workdir=tmp, priorities=priorities)
    if not isinstance(priorities, CoachModel):
        resolve_priorities(priorities)
    mid = raw_match_id(match_dir)
    t = evaluate_components(bundle, mid, build_components(match_dir, bundle, workdir))
    roster = {int(p["id"]): (p["short_name"], int(p["number"])) for p in
              json.loads((Path(match_dir) / f"{mid}_match.json").read_text(encoding="utf-8"))["players"]}
    t = t.rename(columns={"player_id": "receiver_id", "minute_start": "minute"})
    t["passer_name"] = pd.array([roster.get(int(p), (None, None))[0] for p in t["passer_id"]], dtype="string")
    t["receiver_name"] = pd.array([roster.get(int(p), (None, None))[0] for p in t["receiver_id"]], dtype="string")
    t["receiver_number"] = pd.array([roster.get(int(p), (None, None))[1] for p in t["receiver_id"]], dtype="Int64")
    n = len(t)
    t["no_good_option"] = pd.array([None] * n, dtype="boolean")
    t["no_good_option_kind"] = pd.array([None] * n, dtype="string")
    t["viable"] = pd.array([None] * n, dtype="boolean")
    t["perception_chosen_scanned"] = pd.array([None] * n, dtype="boolean")
    t["perception_n_scanned"] = pd.array([None] * n, dtype="Int64")
    t = t.sort_values(["frame", "event_id", "receiver_id"], kind="stable").reset_index(drop=True)
    return apply_priorities(t, bundle, priorities)


def apply_priorities(table: pd.DataFrame, bundle: Bundle,
                     priorities: str | Mapping[str, float] | CoachModel = "ev") -> pd.DataFrame:
    """The dim_<name> and priority columns of a Mode 2 table (an evaluate_new_match result, or rows of one) under
    `priorities`, with the bundle run's within-set scales (a CoachModel: its own), followed by MODE2_COLUMNS: what
    evaluate_new_match returns for these priorities, without rebuilding the match."""
    from .dimensions import add_dimension_columns, add_priority_columns, needs_scales, resolve_priorities
    from .evaluate import BASE_COLUMNS
    if isinstance(priorities, CoachModel):
        return coach_choice(add_dimension_columns(table[BASE_COLUMNS]), priorities).join(table[MODE2_COLUMNS])
    weights = resolve_priorities(priorities)
    scales = None
    if needs_scales(weights):
        f = bundle.path(f"cache/{P.API_POOLED_WEIGHTS_FILE.value}.json")
        scales = {str(k): float(v) for k, v in json.loads(f.read_text(encoding="utf-8"))["scales"].items()}
    return add_priority_columns(add_dimension_columns(table[BASE_COLUMNS]), weights, scales).join(table[MODE2_COLUMNS])
