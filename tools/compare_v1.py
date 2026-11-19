"""Compare the outputs of the final chain with another tree: the v1.0 reference (a reported diff) or another chain run
(a reproducibility check).

    python tools/compare_v1.py --level raw                   # this run (OUTPUT_DIR) vs v1.0: report the differences
    python tools/compare_v1.py --ref <run A> --new <run B> --runs --level exact --require
                                                             # two runs of the same commit must match exactly
    python tools/compare_v1.py --only step4_final,step5v9    # a subset of the checks

The new tree defaults to OUTPUT_DIR (src/analytics_cup/config.py: environment / .env, else <repo>/outputs). Every new
file must be a chain output: run_all.py's stamp of the command that produces it must exist in the same tree and be no
older than the file. Git-tracked report files in outputs/ carry no stamp, so they are never compared as if a run had
made them (NO STAMP). With --runs the reference is a chain run too: its files need fresh stamps and both stamps must
record the same settings (git HEAD, hash of uncommitted code, SELECTION_RULE, V4_BALL_AFTER_T, other AC_* switches),
otherwise the comparison is not a reproducibility check (CODE DIFFERS).

Levels. exact: any difference fails (re-runs of one commit on one machine; tolerances COMPARE_V1_*: the profile CI
bounds and the NN / logistic-fit columns measured across library versions). raw: differences are reported (OK within
COMPARE_V1_RAW_ATOL, DIFF beyond) and never fail: v2 changes the model on purpose (one-SE selection, still ball,
iteration cap), so v1.0 is a reference, not a target. A missing new file is MISSING and fails only with --require; NO
STAMP and CODE DIFFERS always fail. Exit code 1 if anything fails.
"""
import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analytics_cup import params as P  # noqa: E402

KEY2 = ["match_id", "event_id"]
KEY3 = KEY2 + ["player_id"]


@dataclass(frozen=True)
class Check:
    name: str
    path: str
    keys: list[str]
    cols: list[str] = field(default_factory=list)
    exact: bool = True
    rtol: float = 0.0
    raw_atol: float | None = None
    text: bool = False
    atol: dict[str, float] = field(default_factory=dict)


CHECKS = [
    Check("step1c_passes", "cache/step1c_passes.parquet", KEY2, ["frame", "ball_x", "ball_y"]),
    Check("step2c_options", "cache/step2c_options.parquet", KEY3, ["x", "y", "offside"]),
    Check("step3v7_p", "cache/step3v7_option_psuccess.parquet", KEY3, ["p"], raw_atol=1e-3),
    Check("step4_final", "cache/step4_final_option_values.parquet", KEY3,
          ["is_receiver", "is_option", "offside", "dist", "f", "p_step3", "V_success", "V_loss_dest", "V_feas", "EV",
           "b4b_nnq", "b4b_supported", "V_success_iii", "V_success_v3", "EV_v2", "EV_v3"], raw_atol=1e-3,
          atol={"b4b_nnq": P.COMPARE_V1_NN_ATOL.value}),
    Check("step5v5_final", "cache/step5v5_final_option_values.parquet", KEY3, ["P_exec", "p_ge", "EV", "EV_v2"],
          raw_atol=1e-3, atol={c: P.COMPARE_V1_FIT_ATOL.value for c in ("P_exec", "EV", "EV_v2")}),
    Check("step5v5_pass", "cache/step5v5_pass_outputs.parquet", KEY2, ["D_ev", "exec_ev", "Dpct_ev", "D_zone"],
          raw_atol=1e-3),
    Check("step5v6_final", "cache/step5v6_final_option_values.parquet", KEY3, ["EV_alt", "V_alt_s"], raw_atol=1e-3),
    Check("step3v9_option_p", "cache/step3v9_option_p.parquet", KEY3, ["p_turn"], raw_atol=1e-3),
    Check("step5v9_pass", "cache/step5v9_pass_outputs.parquet", KEY2, ["D_ev", "exec_ev", "Dpct_ev", "EV_chosen_ev"],
          raw_atol=1e-3),
    Check("step5v9_option", "cache/step5v9_option_outputs.parquet", KEY3, ["p", "pi", "EV_ev"], raw_atol=1e-3),
    Check("crit4", "step5_v9_crit4.csv", ["stat"], ["value", "lo", "hi"], text=True),
    Check("crit3", "step5_v9_crit3.csv", [], text=True),
    Check("crit3c_v4", "step5_v9_crit3c_v4.csv", [], text=True),
    Check("main_v4v5", "step5_v9_main_v4v5.csv", [], text=True),
    Check("profile_scores", "cache/profile_pass_scores_v9.parquet", KEY2, ["Dturn", "Dv5", "O5turn", "exec_turn"],
          atol={"O5turn": P.COMPARE_V1_FIT_ATOL.value}, raw_atol=1e-3),
    Check("profile_ci_sim", "profile_ci_coverage_sim.csv", [], text=True),
    Check("profiles", "profiles/profiles_Dturn.csv", ["passer_id"], exact=False),
    Check("profiles_pct", "profiles/profiles_Dturn_percentile.csv", ["passer_id"], exact=False),
    Check("fig1_selection", "figures/fig1_case_selection.csv", [], text=True),
]


def num_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def compare_frames(c: Check, a: pd.DataFrame, b: pd.DataFrame, level: str) -> tuple[bool, str]:
    if c.keys:
        for k in c.keys:
            if k in a and k in b:
                a[k], b[k] = a[k].astype(str), b[k].astype(str)
        a, b = a.sort_values(c.keys).reset_index(drop=True), b.sort_values(c.keys).reset_index(drop=True)
        if len(a) != len(b) or not a[c.keys].equals(b[c.keys]):
            return False, f"row sets differ ({len(a)} ref vs {len(b)} new)"
    cols = c.cols or [x for x in a.columns if x in b.columns and x not in c.keys]
    missing = [x for x in cols if x not in b.columns or x not in a.columns]
    if missing:
        return False, f"columns missing: {missing}"
    msgs, ok = [], True
    for x in cols:
        u, v = a[x], b[x]
        if x in num_cols(a, [x]) and x in num_cols(b, [x]):
            uu, vv = u.to_numpy(float), v.to_numpy(float)
            nan_ok = bool((np.isnan(uu) == np.isnan(vv)).all())
            d = np.abs(uu - vv)
            mx = float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
            rel = float(np.nanmax(d / np.maximum(np.abs(uu), 1e-300))) if np.isfinite(d).any() else 0.0
            if level == "raw" and c.raw_atol is not None:
                good = nan_ok and mx <= c.raw_atol
            elif c.exact:
                good = nan_ok and mx <= c.atol.get(x, 0.0)
            else:
                good = nan_ok and rel <= P.COMPARE_V1_PROFILE_RTOL.value
            msgs.append(f"{x} max|d| {mx:.3g}" + ("" if nan_ok else " NaN pattern differs"))
        else:
            good = bool((u.astype(str).to_numpy() == v.astype(str).to_numpy()).all())
            msgs.append(f"{x} {'equal' if good else 'DIFFERS'}")
        ok &= good
    return ok, "; ".join(msgs)


def compare_profiles(c: Check, a: pd.DataFrame, b: pd.DataFrame) -> tuple[bool, str]:
    a, b = a.sort_values(c.keys).reset_index(drop=True), b.sort_values(c.keys).reset_index(drop=True)
    if not a[c.keys].equals(b[c.keys]):
        return False, f"player sets differ ({len(a)} ref vs {len(b)} new)"
    msgs, ok = [], True
    for x in a.columns:
        if x not in b.columns:
            ok = False
            msgs.append(f"{x} missing")
            continue
        if pd.api.types.is_numeric_dtype(a[x]) and not pd.api.types.is_bool_dtype(a[x]):
            uu, vv = a[x].to_numpy(float), b[x].to_numpy(float)
            exact = "rank" in x or x.startswith("n_") or "elig" in x
            d = np.abs(uu - vv)
            rel = float(np.nanmax(d) / max(float(np.nanmax(np.abs(uu))), 1e-300)) if np.isfinite(d).any() else 0.0
            same_nan = bool((np.isnan(uu) == np.isnan(vv)).all())
            good = same_nan and (rel == 0.0 if exact else rel <= P.COMPARE_V1_PROFILE_RTOL.value)
            if not good:
                msgs.append(f"{x} rel {rel:.3g}")
        else:
            good = bool((a[x].astype(str) == b[x].astype(str)).all())
            if not good:
                msgs.append(f"{x} differs")
        ok &= good
    return ok, "; ".join(msgs) or f"{len(a)} players: ids, eligibility, ranks exact; estimates / CIs within rtol"


@cache
def run_all() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_all", ROOT / "run_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def producer(path: str) -> dict[str, Any]:
    """The last command of run_all.STAGES that declares <outputs>/<path>: the one whose file stands after a run."""
    ra = run_all()
    target = f"{ra.O}/{path}"
    return [c for _, cs in ra.STAGES for c in cs if target in c["outs"]][-1]


def provenance(tree: Path, path: str) -> dict[str, str] | None:
    """Settings (code state + result switches, run_all.run_settings) of the newest run_all stamp of the command that
    produces tree/path, or None when the file is not a chain output of that tree (no stamp, or the file was written
    after its command finished). Stamps written before the settings existed give {} (unknown)."""
    ra = run_all()
    cmd = ra.label(producer(path))
    stamps = []
    for sp in (tree / "cache" / ra.STAMP_SUBDIR).glob("*.json"):
        d = json.loads(sp.read_text(encoding="utf-8"))
        if d.get("command") == cmd:
            stamps.append((sp.stat().st_mtime, d))
    if not stamps:
        return None
    t, d = max(stamps, key=lambda x: x[0])
    return None if t < (tree / path).stat().st_mtime else dict(d.get("settings", {}))


def compare_check(c: Check, fa: Path, fb: Path, level: str) -> tuple[bool, str]:
    if c.text and level == "exact":
        ok = fa.read_bytes().replace(b"\r\n", b"\n") == fb.read_bytes().replace(b"\r\n", b"\n")
        return ok, "byte-identical (line endings normalised)" if ok else "bytes differ"
    if fa.suffix == ".csv":
        a, b = pd.read_csv(fa), pd.read_csv(fb)
        if c.name.startswith("profiles"):
            return compare_profiles(c, a, b)
        return compare_frames(Check(c.name, c.path, c.keys, c.cols, False, 0.0, P.COMPARE_V1_RAW_ATOL.value), a, b,
                              level)
    return compare_frames(c, pd.read_parquet(fa), pd.read_parquet(fb), level)


def run(ref: Path, new: Path, level: str, only: set[str] | None, require: bool, ref_is_run: bool = False) -> int:
    fails = 0
    for c in CHECKS:
        if only and c.name not in only:
            continue
        fa, fb = ref / c.path, new / c.path
        if not fa.exists():
            print(f"[NO REF ] {c.name}: {fa}")
            continue
        if not fb.exists():
            print(f"[MISSING] {c.name}: {fb}")
            fails += int(require)
            continue
        set_b = provenance(new, c.path)
        set_a = provenance(ref, c.path) if ref_is_run else None
        if set_b is None or (ref_is_run and set_a is None):
            print(f"[NO STAMP] {c.name}: {fb if set_b is None else fa} is not covered by a fresh run_all stamp")
            fails += 1
            continue
        if ref_is_run and (not set_a or set_a != set_b):
            diff = sorted(k for k in set(set_a) | set(set_b) if set_a.get(k) != set_b.get(k)) or ["unknown settings"]
            print(f"[CODE DIFFERS] {c.name}: code state / switches differ: {diff}")
            fails += 1
            continue
        ok, msg = compare_check(c, fa, fb, level)
        fails += int(not ok and level == "exact")
        print(f"[{'OK' if ok else 'DIFF':7s}] {c.name}: {msg}")
    print(f"{fails} failure(s)" + (" (raw level: value differences are reported, not failures)" if level == "raw" else ""))
    return int(fails > 0)


def default_new() -> Path:
    from analytics_cup.config import OUTPUT_DIR
    return OUTPUT_DIR


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, default=ROOT / P.COMPARE_V1_REF_DIR.value)
    ap.add_argument("--new", type=Path, default=None, help="default: OUTPUT_DIR of this environment")
    ap.add_argument("--runs", action="store_true", help="the reference is a chain run too (fresh stamps, same git HEAD)")
    ap.add_argument("--level", choices=("exact", "raw"), default="raw")
    ap.add_argument("--only", default="", help="comma-separated check names")
    ap.add_argument("--require", action="store_true", help="a missing new file is a failure")
    a = ap.parse_args()
    only = {s.strip() for s in a.only.split(",") if s.strip()} or None
    sys.exit(run(a.ref, a.new or default_new(), a.level, only, a.require, a.runs))


if __name__ == "__main__":
    main()
