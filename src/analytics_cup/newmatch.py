"""API Mode 2: the option table of passes of a match outside the run, from the run's model bundle (design:
docs/notes/api_mode2.md; bundle: pipeline/model_bundle.py, run_all.py stage `bundle`).

Implemented here: reading and checking the bundle, the fold rule (a match of the run uses its own fold's models, as
the run did; a new match uses every fold model), the f and pi predictions of one fold through the chain's own
prediction functions (step5_feasibility.feas_index, step5_gate.pi_predict), EV / pi / D of one fold exactly as
step5_gate.stage_v2build computes them, and the combination of the fold tables (mean of every column, SD over folds of
EV and D). The per-option inputs of a raw new match (contact-frame state, option set, C7 and turn-time P, step 4
states) are built by the chain's per-match code on a scratch run folder (design section 4); that builder is not part
of this module yet, so callers pass per-fold component tables.

Needs a source checkout: the prediction functions live in pipeline/.
"""
import hashlib
import importlib
import json
import pickle
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import BinaryIO

import numpy as np
import pandas as pd

from . import params as P

KEYS = ["match_id", "event_id"]
OKEYS = KEYS + ["player_id"]
COMPONENTS = ["p_success", "p_executable", "v_success", "v_loss", "v_not_executed", "pi_raw"]
FOLD_MEAN_COLUMNS = ["p_success", "p_executable", "v_success", "v_loss", "v_not_executed", "pi", "ev", "ev_typical",
                     "d_pass", "d_if_chosen"]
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
    FOLD_MEAN_COLUMNS, ev_fold_sd and d_pass_fold_sd (SD over folds, ddof 0; 0 with one fold), n_folds, is_best_ev on
    the mean EV. The other columns must agree across folds (ValueError otherwise)."""
    if not tables:
        raise ValueError("no fold table")
    ts = [t.sort_values(OKEYS).reset_index(drop=True) for t in tables.values()]
    base = ts[0]
    for t in ts[1:]:
        if not t[OKEYS].equals(base[OKEYS]) or not t["chosen"].equals(base["chosen"]):
            raise ValueError("fold tables do not describe the same options")
    out = base.drop(columns=[c for c in FOLD_MEAN_COLUMNS if c in base]).copy()
    for col in FOLD_MEAN_COLUMNS:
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
