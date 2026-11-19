"""Out-of-match AUC of the final P(success) (C7, calibrated, out-of-fold) and of SkillCorner's xPass on the same passes.

    python pipeline/step3v7_auc.py      # -> outputs/step3v7_auc.csv (README: "Out-of-match AUC 0.905, equal to ...")

Same subset and columns as the v1.0 report row "same_passes_as_skillcorner" of outputs/step3v7_run.log (executed passes
with a SkillCorner player_targeted_xpass_completion): C_final_cal 0.9053, skillcorner_xpass 0.9049.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)

import pandas as pd
from sklearn.metrics import roc_auc_score

from analytics_cup.config import OUTPUT_DIR

KEY = ["match_id", "event_id"]
CACHE = OUTPUT_DIR / "cache"


def main() -> None:
    d = pd.read_parquet(CACHE / "step3v7_pass_diag.parquet", columns=KEY + ["succ", "C_p_cal"])
    p = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=KEY + ["player_targeted_xpass_completion"])
    d["event_id"], p["event_id"] = d["event_id"].astype(str), p["event_id"].astype(str)
    m = d.merge(p, on=KEY, how="left", validate="one_to_one")
    rows = []
    for subset, msk in (("all_executed", m["C_p_cal"].notna()),
                        ("same_passes_as_skillcorner", m["player_targeted_xpass_completion"].notna())):
        g = m[msk]
        rows.append({"subset": subset, "model": "C7 C_final_cal (out-of-fold)", "n": len(g),
                     "auc": roc_auc_score(g["succ"], g["C_p_cal"])})
        if subset == "same_passes_as_skillcorner":
            rows.append({"subset": subset, "model": "skillcorner_xpass", "n": len(g),
                         "auc": roc_auc_score(g["succ"], g["player_targeted_xpass_completion"])})
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "step3v7_auc.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
