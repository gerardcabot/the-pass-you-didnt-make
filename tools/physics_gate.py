"""Verdict of the pre-registered gate docs/physics_continue_gate.md: C7 refit with V4_BALL_AFTER_T = "continue"
(candidate) vs the C7 baseline, paired on the executed passes, match-clustered bootstrap.

    python tools/physics_gate.py --base <baseline OUTPUT_DIR> --cand <candidate OUTPUT_DIR>

Reads <dir>/cache/step3v7_pass_diag.parquet (succ, C_p_cal = out-of-fold calibrated C7 probability) of both trees and
<base>/cache/step1c_passes.parquet (SkillCorner subset). Writes <cand>/physics_gate.csv and prints the verdict.
"""
import argparse
import importlib
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
P = importlib.import_module("analytics_cup.params")
KEY = ["match_id", "event_id"]
CLIP = P.V2_PROB_CLIP.value


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, CLIP, 1 - CLIP)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def slope(y: np.ndarray, p: np.ndarray) -> float:
    z = np.log(np.clip(p, CLIP, 1 - CLIP) / (1 - np.clip(p, CLIP, 1 - CLIP)))[:, None]
    return float(LogisticRegression(C=P.V2_PLATT_C.value).fit(z, y).coef_[0, 0])


METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "log_loss": log_loss,
    "auc": lambda y, p: float(roc_auc_score(y, p)),
    "abs_slope_minus_1": lambda y, p: abs(slope(y, p) - 1),
    "abs_mean_p_minus_mean_y": lambda y, p: abs(float(p.mean() - y.mean())),
}


def load(base: Path, cand: Path) -> pd.DataFrame:
    cols = KEY + ["succ", "C_p_cal"]
    b = pd.read_parquet(base / "cache" / "step3v7_pass_diag.parquet", columns=cols)
    c = pd.read_parquet(cand / "cache" / "step3v7_pass_diag.parquet", columns=cols)
    for d in (b, c):
        d["event_id"] = d["event_id"].astype(str)
    m = b.merge(c, on=KEY, suffixes=("_base", "_cand"), validate="one_to_one").dropna()
    assert (m["succ_base"] == m["succ_cand"]).all(), "outcomes differ between the two trees"
    sc = pd.read_parquet(base / "cache" / "step1c_passes.parquet", columns=KEY + ["player_targeted_xpass_completion"])
    sc["event_id"] = sc["event_id"].astype(str)
    m = m.merge(sc, on=KEY, how="left")
    m["sc_subset"] = m["player_targeted_xpass_completion"].notna()
    return m.rename(columns={"succ_base": "y"})


def paired(m: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    y, pb, pc = m["y"].to_numpy(float), m["C_p_cal_base"].to_numpy(), m["C_p_cal_cand"].to_numpy()
    groups = {k: np.asarray(v) for k, v in m.groupby("match_id").indices.items()}
    mids = np.array(list(groups))
    reps = [np.concatenate([groups[g] for g in rng.choice(mids, len(mids))]) for _ in range(P.PHYS_GATE_BOOT_B.value)]
    rows = []
    for name, fn in METRICS.items():
        est = fn(y, pc) - fn(y, pb)
        bs = [fn(y[ix], pc[ix]) - fn(y[ix], pb[ix]) for ix in reps]
        lo, hi = np.quantile(bs, [0.025, 0.975])
        rows.append({"metric": name, "base": fn(y, pb), "cand": fn(y, pc), "diff": est, "lo": lo, "hi": hi,
                     "n": len(m)})
    return pd.DataFrame(rows)


def verdict(t: pd.DataFrame) -> tuple[bool, list[str]]:
    r = t.set_index("metric")
    checks = [("dLL interval below 0", r.loc["log_loss", "hi"] < 0),
              ("dAUC not worse beyond interval", r.loc["auc", "hi"] >= 0),
              ("calibration slope not worse beyond interval", r.loc["abs_slope_minus_1", "lo"] <= 0),
              ("calibration in the large not worse beyond interval", r.loc["abs_mean_p_minus_mean_y", "lo"] <= 0)]
    return all(ok for _, ok in checks), [f"{'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks]


def diagnostics(m: pd.DataFrame, base: Path) -> pd.DataFrame:
    """reported, not gating: mean p of both trees vs the observed success by receiver-lateness decile (receiver arrival
    at the reception point minus the ball flight time, baseline physics) and for long / lofted / failed passes."""
    cols = KEY + ["traj_obs", "dist", "C_tau_receiver", "C_T_centre_ground", "C_T_centre_lofted"]
    d = pd.read_parquet(base / "cache" / "step3v7_pass_diag.parquet")
    d = d[[c for c in cols if c in d.columns]].assign(event_id=lambda x: x["event_id"].astype(str))
    x = m.merge(d, on=KEY, how="left")
    groups: dict[str, np.ndarray] = {"long (dist >= q75)": (x["dist"] >= x["dist"].quantile(0.75)).to_numpy(),
                                     "lofted": (x["traj_obs"] == "lofted").to_numpy(),
                                     "failed": (x["y"] == 0).to_numpy()}
    if {"C_tau_receiver", "C_T_centre_ground", "C_T_centre_lofted"} <= set(x.columns):
        late = x["C_tau_receiver"] - np.where(x["traj_obs"] == "lofted", x["C_T_centre_lofted"], x["C_T_centre_ground"])
        dec = pd.qcut(late, 10, labels=False, duplicates="drop")
        for q in sorted(dec.dropna().unique()):
            groups[f"lateness decile {int(q)} (median {late[dec == q].median():+.2f} s)"] = (dec == q).to_numpy()
    y, pb, pc = x["y"].to_numpy(float), x["C_p_cal_base"].to_numpy(), x["C_p_cal_cand"].to_numpy()
    rows = [{"group": g, "n": int(k.sum()), "success": y[k].mean(), "p_base": pb[k].mean(), "p_cand": pc[k].mean(),
             "dLL": log_loss(y[k], pc[k]) - log_loss(y[k], pb[k])} for g, k in groups.items() if k.sum()]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--cand", type=Path, required=True)
    a = ap.parse_args()
    m = load(a.base, a.cand)
    rng = np.random.default_rng(P.PHYS_GATE_SEED.value)
    t = paired(m, rng).assign(subset="all_executed")
    s = paired(m[m["sc_subset"]], rng).assign(subset="same_passes_as_skillcorner")
    out = pd.concat([t, s], ignore_index=True)
    out.to_csv(a.cand / "physics_gate.csv", index=False)
    print(out.round(5).to_string(index=False))
    dg = diagnostics(m, a.base)
    dg.to_csv(a.cand / "physics_gate_diagnostics.csv", index=False)
    print("\nreported, not gating\n" + dg.round(4).to_string(index=False))
    ok, lines = verdict(t)
    print("\n".join(lines))
    print(f"VERDICT: {'ADOPT continue' if ok else 'KEEP rest'} (gate docs/physics_continue_gate.md, all_executed)")


if __name__ == "__main__":
    main()
