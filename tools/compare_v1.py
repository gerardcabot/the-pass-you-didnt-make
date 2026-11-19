"""Compare the outputs of the final chain with the v1.0 reference outputs (STEP 0.3 Level 1 / Level 2).

    python tools/compare_v1.py --level exact                 # same-input re-run: exact (bytes / values) checks
    python tools/compare_v1.py --level raw                   # from-raw run: tolerances of READY_step0_3.md
    python tools/compare_v1.py --only step4_final,step5v9    # a subset of the checks
    python tools/compare_v1.py --ref <dir> --new <dir>       # default ref football/football-project/outputs, new outputs

Each check reads a file of both trees, aligns rows on its keys and compares the named columns. A missing file in the
new tree is reported as MISSING (not run) and does not fail; --require makes it fail. Exit code 1 if any check fails.
Tolerances: params.py COMPARE_V1_* (exact level: CI bounds of the profile table only, measured across numpy versions).
"""
import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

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
    Check("profile_scores", "cache/profile_pass_scores_v9.parquet", KEY2, ["Dturn", "Dv5", "O5turn", "exec_turn"], atol={"O5turn": P.COMPARE_V1_FIT_ATOL.value},
          raw_atol=1e-3),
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


def run(ref: Path, new: Path, level: str, only: set[str] | None, require: bool) -> int:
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
        if c.text and level == "exact":
            ok = fa.read_bytes().replace(b"\r\n", b"\n") == fb.read_bytes().replace(b"\r\n", b"\n")
            msg = "byte-identical (line endings normalised: v1.0 ran on Windows)" if ok else "bytes differ"
        elif fa.suffix == ".csv":
            a, b = pd.read_csv(fa), pd.read_csv(fb)
            ok, msg = (compare_profiles(c, a, b) if c.name.startswith("profiles") else
                       compare_frames(Check(c.name, c.path, c.keys, c.cols, False, 0.0, P.COMPARE_V1_RAW_ATOL.value),
                                      a, b, level))
        else:
            a, b = pd.read_parquet(fa), pd.read_parquet(fb)
            ok, msg = compare_frames(c, a, b, level)
        fails += int(not ok)
        print(f"[{'OK' if ok else 'FAIL':7s}] {c.name}: {msg}")
    print(f"{fails} failure(s)")
    return int(fails > 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, default=ROOT / P.COMPARE_V1_REF_DIR.value)
    ap.add_argument("--new", type=Path, default=ROOT / "outputs")
    ap.add_argument("--level", choices=("exact", "raw"), default="exact")
    ap.add_argument("--only", default="", help="comma-separated check names")
    ap.add_argument("--require", action="store_true", help="a missing new file is a failure")
    a = ap.parse_args()
    only = {s.strip() for s in a.only.split(",") if s.strip()} or None
    sys.exit(run(a.ref, a.new, a.level, only, a.require))


if __name__ == "__main__":
    main()
