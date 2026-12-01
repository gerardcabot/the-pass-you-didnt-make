"""Weak zone of P for FIGURE_1 rule v6 (README_FIG1_WEAK_LENGTH_M, README_FIG1_WEAK_DEF_DIST_M) and the summary of the
01-12 P-vs-xPass checks the README cites.

    python tools/fig1_weak_zone.py --checks <football/model_checks_2026-12-01> --cache <OUTPUT_DIR>/cache \
        [--out outputs/xpass_check_summary.csv]

Reference: the real passes with xPass of <checks>/results/analysis_table.parquet; weak passes: Delta = pcal_main - xpass
at or above its README_FIG1_WEAK_TOP_Q quantile (the top ventile of the checks). For the chosen option of each pass,
pass length L = hypot(dest_x_v2 - ball_x, dest_y_v2 - ball_y) (step4_hyp3_options, the API's dest and ball) and
nearest-defender distance at reception R = nn_def_d of step5_pi_ctx (the API's def_dist_at_reception_cv). Each cut is
the one-sided Kolmogorov-Smirnov point argmax_x [F_weak(x) - F_all(x)] (smallest x on ties; none when never positive).
Check: among all real passes with the chosen option in the zone, observed completion minus our mean P with a match
bootstrap (STEP5_BOOT_B, STEP5_SEED) at STEP5_CI_LEVEL. With --out, also writes the per-pass score comparison and the
disagreement rows copied from the checks' result tables (their CIs: 2000 match-bootstrap replicates), after checking
that their point values are reproduced from the analysis table.
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
P = importlib.import_module("analytics_cup.params")

KEY = ["match_id", "event_id", "player_id"]
TOL = 1e-9
CLIP = 1e-6


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    q = np.clip(p, CLIP, 1 - CLIP)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def ks_cut(weak: np.ndarray, every: np.ndarray) -> tuple[float, float]:
    """(x*, F_weak(x*) - F_all(x*)) at the smallest x maximising F_weak - F_all over the values of `every`; x* = nan
    when the difference is never positive."""
    grid = np.unique(every)
    gap = (np.searchsorted(np.sort(weak), grid, side="right") / len(weak)
           - np.searchsorted(np.sort(every), grid, side="right") / len(every))
    j = int(np.argmax(gap))
    return (float(grid[j]), float(gap[j])) if gap[j] > 0 else (float("nan"), float(gap[j]))


def in_zone(length: np.ndarray, dist: np.ndarray, l_cut: float, r_cut: float) -> np.ndarray:
    ok = np.ones(len(length), dtype=bool)
    if np.isfinite(l_cut):
        ok &= length <= l_cut
    if np.isfinite(r_cut):
        ok &= dist <= r_cut
    return ok


def chosen_geometry(cache: Path) -> pd.DataFrame:
    o = pd.read_parquet(cache / f"{P.API_DEST_FILE.value}.parquet",
                        columns=KEY + ["ball_x", "ball_y", "dest_x_v2", "dest_y_v2"])
    o["length_m"] = np.hypot(o["dest_x_v2"] - o["ball_x"], o["dest_y_v2"] - o["ball_y"])
    c = pd.read_parquet(cache / f"{P.PI_CTX_FILE.value}.parquet", columns=KEY + ["nn_def_d"])
    g = o[KEY + ["length_m"]].merge(c.rename(columns={"nn_def_d": "def_dist_m"}), on=KEY, validate="one_to_one")
    g["event_id"] = g["event_id"].astype(str)
    return g


def zone_check(d: pd.DataFrame, zone: np.ndarray) -> dict[str, float]:
    rng = np.random.default_rng(P.STEP5_SEED.value)
    mids = d["match_id"].to_numpy()
    um = np.unique(mids)
    rows = {m: np.flatnonzero(mids == m) for m in um}
    y, p = d["succ"].to_numpy(float), d["pcal_main"].to_numpy(float)
    diffs = []
    for _ in range(P.STEP5_BOOT_B.value):
        ix = np.concatenate([rows[m] for m in rng.choice(um, len(um))])
        ix = ix[zone[ix]]
        diffs.append(y[ix].mean() - p[ix].mean() if len(ix) else np.nan)
    a = (1 - P.STEP5_CI_LEVEL.value) / 2
    lo, hi = np.nanquantile(diffs, [a, 1 - a])
    return dict(n=int(zone.sum()), obs=float(y[zone].mean()), ours=float(p[zone].mean()),
                obs_minus_ours=float(y[zone].mean() - p[zone].mean()), lo=float(lo), hi=float(hi))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    res = a.checks / "results"
    t = pd.read_parquet(res / "analysis_table.parquet")
    t["event_id"] = t["event_id"].astype(str)
    d = t.merge(chosen_geometry(a.cache), on=KEY, how="left", validate="one_to_one")
    if d[["length_m", "def_dist_m"]].isna().any().any():
        raise RuntimeError("the analysis table and the cache do not cover the same chosen options")
    x = d[np.isfinite(d["xpass"])].copy()
    delta = (x["pcal_main"] - x["xpass"]).to_numpy()
    weak = delta >= np.quantile(delta, P.README_FIG1_WEAK_TOP_Q.value)
    l_cut, l_gap = ks_cut(x.loc[weak, "length_m"].to_numpy(), x["length_m"].to_numpy())
    r_cut, r_gap = ks_cut(x.loc[weak, "def_dist_m"].to_numpy(), x["def_dist_m"].to_numpy())
    zone_all = in_zone(d["length_m"].to_numpy(), d["def_dist_m"].to_numpy(), l_cut, r_cut)
    zx = in_zone(x["length_m"].to_numpy(), x["def_dist_m"].to_numpy(), l_cut, r_cut)
    chk = zone_check(d, zone_all)
    print(f"reference passes {len(x)}, weak (Delta >= q{P.README_FIG1_WEAK_TOP_Q.value:g} = "
          f"{np.quantile(delta, P.README_FIG1_WEAK_TOP_Q.value):.4f}) {int(weak.sum())}")
    for name, col in (("length_m", "length_m"), ("def_dist_m", "def_dist_m")):
        print(f"  {name}: median weak {x.loc[weak, col].median():.2f}, all {x[col].median():.2f}")
    print(f"  lofted (observed): weak {x.loc[weak, 'lofted_obs'].mean():.3f}, all {x['lofted_obs'].mean():.3f}")
    print(f"  weak: obs {x.loc[weak, 'succ'].mean():.4f}, ours {x.loc[weak, 'pcal_main'].mean():.4f}, "
          f"xPass {x.loc[weak, 'xpass'].mean():.4f}")
    print(f"KS cut L* = {l_cut:.4f} m (gap {l_gap:.3f}); R* = {r_cut:.4f} m (gap {r_gap:.3f})")
    print(f"zone holds {zx[weak].mean():.3f} of the weak passes and {zx.mean():.3f} of the reference passes")
    print(f"check, all real passes in the zone: n {chk['n']}, obs {chk['obs']:.4f}, ours {chk['ours']:.4f}, "
          f"obs - ours {chk['obs_minus_ours']:+.4f} [{chk['lo']:+.4f}; {chk['hi']:+.4f}]")
    if a.out is None:
        return
    sc = pd.read_csv(res / "c_scores.csv").iloc[0]
    ven = pd.read_csv(res / "c_amend_delta_ventiles.csv").set_index("bin")
    top = ven.loc["delta ventile 20"]
    y, po, px = x["succ"].to_numpy(float), x["pcal_main"].to_numpy(float), x["xpass"].to_numpy(float)
    checks = {"logloss ours": (log_loss(po, y), sc["logloss_ours"]),
              "logloss xpass": (log_loss(px, y), sc["logloss_xpass"]),
              "brier ours": (np.mean((po - y) ** 2), sc["brier_ours"]),
              "brier xpass": (np.mean((px - y) ** 2), sc["brier_xpass"]), "top n": (weak.sum(), top["n"]),
              "top obs": (y[weak].mean(), top["obs"]), "top ours": (po[weak].mean(), top["mean_ours"]),
              "top xpass": (px[weak].mean(), top["mean_xpass"])}
    bad = {k: v for k, v in checks.items() if abs(float(v[0]) - float(v[1])) > TOL}
    if bad:
        raise RuntimeError(f"the checks' tables are not reproduced from the analysis table: {bad}")
    win = ven.loc[[b for b in ven.index if b.startswith("delta within")][0]]
    rows = [dict(item="delta_logloss_ours_minus_xpass", n=int(sc["n"]), value=sc["dlogloss"], lo=sc["dlogloss_lo"],
                 hi=sc["dlogloss_hi"], ours=sc["logloss_ours"], xpass=sc["logloss_xpass"]),
            dict(item="delta_brier_ours_minus_xpass", n=int(sc["n"]), value=sc["dbrier"], lo=sc["dbrier_lo"],
                 hi=sc["dbrier_hi"], ours=sc["brier_ours"], xpass=sc["brier_xpass"])]
    bottom = ven.loc["delta ventile 1"]
    for item, r in (("top_ventile_ours_above_xpass", top), ("bottom_ventile_ours_below_xpass", bottom),
                    ("delta_window_0.23_0.33", win)):
        rows.append(dict(item=item, n=int(r["n"]), value=r["obs"], lo=r["obs_lo"], hi=r["obs_hi"], ours=r["mean_ours"],
                         xpass=r["mean_xpass"], delta_lo=r["delta_lo"], delta_hi=r["delta_hi"]))
    rows.append(dict(item="top_ventile_median_length_m", n=int(weak.sum()), value=x.loc[weak, "length_m"].median(),
                     all_passes=x["length_m"].median()))
    rows.append(dict(item="top_ventile_median_def_dist_m", n=int(weak.sum()), value=x.loc[weak, "def_dist_m"].median(),
                     all_passes=x["def_dist_m"].median()))
    rows.append(dict(item="top_ventile_share_lofted", n=int(weak.sum()), value=x.loc[weak, "lofted_obs"].mean(),
                     all_passes=x["lofted_obs"].mean()))
    rows.append(dict(item="weak_zone_cut_length_m", value=l_cut, gap=l_gap))
    rows.append(dict(item="weak_zone_cut_def_dist_m", value=r_cut, gap=r_gap))
    rows.append(dict(item="weak_zone_obs_minus_ours_all_real_passes", n=chk["n"], value=chk["obs_minus_ours"],
                     lo=chk["lo"], hi=chk["hi"], ours=chk["ours"], observed=chk["obs"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
