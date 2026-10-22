"""Step 3 v2, validation design check: does 5-fold grouped CV (4 matches per fold) lose performance vs 20-fold LOMO?

Done on the v1 model (fitted 'space' target + in-fold Platt), whose 20-fold LOMO predictions already exist in
outputs/cache/step3_option_psuccess.parquet, because a 20-fold run of the v2 model is too slow on this machine.
Same fold assignment as step3v2 (params.V2_FOLD_SEED). Fold fits warm-start at the v1 full-data fit, as v1 did.

Run:  <python> -u archive/step3v2_cv_check_v1.py
Writes outputs/step3v2_cv5_vs_lomo_v1.csv
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
import step3_pass_success as v1  # noqa: E402
from step3v2_pass_success import make_folds  # noqa: E402


def main():
    t0 = time.time()
    p = v1.base_passes()
    PA, slots = v1.player_arrays(p)
    o = pd.read_parquet(v1.CACHE / "step2_options.parquet")
    o = o.merge(p[v1.KEY + ["pidx", "bx", "by", "player_targeted_xpass_completion"]], on=v1.KEY)
    o = o.merge(slots, on=["pidx", "player_id"], how="left").rename(columns={"slot": "col"})
    o["col"] = o["col"].astype(int)
    o["succ"] = (o["pass_outcome"] == "successful").astype(float)
    ex = o[o["is_receiver"]].reset_index(drop=True)
    prm = pd.read_csv(OUTPUT_DIR / "step3_params.csv")
    bf = prm[prm["model"] == "ball_flight_median_regression"].iloc[0]
    ball = dict(t0=float(bf["t0"]), v_ball=float(bf["v_ball"]))
    full = prm[(prm["model"] == "fitted_space") & (prm["fold"] == "all")].iloc[0]
    start = {k: float(full[k]) for k in v1.PNAMES}
    tx, ty, T, _ = v1.targets(ex, ball)["space"]
    ex["space_tx"], ex["space_ty"], ex["space_T"] = tx, ty, T
    fold_of = make_folds(ex["match_id"].unique(), P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    ex["fold"] = ex["match_id"].map(fold_of)
    ex["p_cv5"] = np.nan

    def run(par, rows):
        return v1.simulate(par, rows["bx"].to_numpy(), rows["by"].to_numpy(), rows["space_tx"].to_numpy(),
                           rows["space_ty"].to_numpy(), rows["space_T"].to_numpy(), rows["pidx"].to_numpy(),
                           rows["col"].to_numpy(), PA)[0]

    for f in range(P.V2_N_FOLDS.value):
        tr, te = ex[ex["fold"] != f], ex[ex["fold"] == f]
        par, nll, nfev = v1.fit_params(tr, PA, "space", ball, start, v1.MAXITER_FOLD)
        ab = v1.platt_fit(run(par, tr), tr["succ"].to_numpy())
        ex.loc[te.index, "p_cv5"] = v1.platt_apply(run(par, te), ab)
        print(f"fold {f}: nll {nll:.4f} nfev {nfev} {time.time() - t0:.0f}s", {k: round(v, 3) for k, v in par.items()},
              flush=True)
    lomo = pd.read_parquet(v1.CACHE / "step3_option_psuccess.parquet",
                           columns=["match_id", "event_id", "player_id", "is_receiver", "p_cal_space"])
    lomo = lomo[lomo["is_receiver"]]
    ex = ex.merge(lomo[["match_id", "event_id", "player_id", "p_cal_space"]], on=["match_id", "event_id", "player_id"])
    rows = []
    sc_ok = ex["player_targeted_xpass_completion"].notna()
    for subset, g in [("all_executed", ex), ("same_passes_as_skillcorner", ex[sc_ok])]:
        for name, c in [("v1_cal_space_lomo20", "p_cal_space"), ("v1_cal_space_cv5", "p_cv5")]:
            rows.append({"subset": subset, "model": name, **v1.metrics(g[c], g["succ"])})
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "step3v2_cv5_vs_lomo_v1.csv", index=False)
    print(out.round(4).to_string(), f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
