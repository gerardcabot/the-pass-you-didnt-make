"""Run-to-run noise of the FIGURE_1 turn-time regret (README_FIG1_NOISE_SCALE / README_FIG1_NOISE_POWER).

    python tools/fig1_regret_noise.py --ref <OUTPUT_DIR of run A> --new <OUTPUT_DIR of run B>

Builds the turn-time regret of every pass with the passer orientation (pipeline/readme_figures.regret_table,
eligible_only False: each run's own bests, regret 0 where they coincide) in both trees from <dir>/cache, pairs the
passes present in both and fits the SD of the change d = regret_B - regret_A as scale * m ** power, m = mean regret of
the pair (readme_figures.fit_regret_noise; passes with regret 0 in both runs carry no information and drop out). Prints
the fit on all pairs (the README_FIG1_NOISE_* values) and, as a sensitivity, on the pairs with the same two bests.
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _d in (ROOT / "src", ROOT / "pipeline", ROOT / "pipeline" / "lib"):
    sys.path.insert(0, str(_d))
F = importlib.import_module("readme_figures")


def table(out_dir: Path) -> pd.DataFrame:
    cache = out_dir / "cache"
    return F.regret_table(F.options(cache), F.pass_table(cache), F.passer_orientation(cache),
                          eligible_only=False)[0].set_index(F.KEYS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    a = ap.parse_args()
    ra, rb = table(a.ref), table(a.new)
    cols = ["regret", "best_turn", "best_noturn"]
    j = ra[cols].join(rb[cols], lsuffix="_ref", rsuffix="_new", how="inner")
    same = (j["best_turn_ref"] == j["best_turn_new"]) & (j["best_noturn_ref"] == j["best_noturn_new"])
    d = (j["regret_new"] - j["regret_ref"]).to_numpy()
    m = ((j["regret_new"] + j["regret_ref"]) / 2).to_numpy()
    print(f"oriented passes: ref {len(ra)}, new {len(rb)}, in both {len(j)}; with a regret > 0 in either run "
          f"{int((m > 0).sum())}, of which with the same two bests in both runs {int(((m > 0) & same).sum())}")
    for name, k in (("all passes in both runs", np.ones(len(j), bool)), ("same two bests only", same.to_numpy())):
        scale, power = F.fit_regret_noise(d[k], m[k])
        z = d[k & (m > 0)] / F.regret_sd(m[k & (m > 0)], scale, power)
        print(f"{name}: README_FIG1_NOISE_SCALE = {scale:.6g}, README_FIG1_NOISE_POWER = {power:.6g}; "
              f"standardised change rms {np.sqrt(np.mean(z ** 2)):.3f}, share |z| > 1.96 {np.mean(np.abs(z) > 1.96):.3f}")


if __name__ == "__main__":
    main()
