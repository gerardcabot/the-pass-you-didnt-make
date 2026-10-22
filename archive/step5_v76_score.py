"""Step 5 v7.6 blind review: scoring (outputs/step5_gate.md v7.6 3, FROZEN 22-10-2026).

Run ONLY after outputs/step5_v76_blind/ratings.csv is complete. Reads the sheet and the key
(outputs/step5_v76_blind_KEY/key.csv) and applies the pre-registered test:
  vote: stratum A (D high, O5 low): buena -> D, mala -> O5; stratum B: buena -> O5, mala -> D; dudosa = abstention
  x = votes for O5 among m non-abstaining; one-sided exact sign test p = P(Bin(m, .5) >= x)
  O5 confirmed iff p < 1 - STEP5_CI_LEVEL, else D stays.
Reported next to it (do not change the decision): lower tail p_D, abstention overall / per stratum, power at the
realised m, Fisher exact one-sided on stratum x {buena, mala}, and the selection summary (sensitivity of POOL_Q).
Output: outputs/step5_v76_result.csv and outputs/step5_v76_votes.csv.

Usage (cmd):  python scripts\\step5_v76_score.py
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analytics_cup import params as P  # noqa: E402

OUT = ROOT / "outputs"
SHEET = OUT / "step5_v76_blind" / "ratings.csv"
KEYDIR = OUT / "step5_v76_blind_KEY"
ALPHA = 1 - P.STEP5_CI_LEVEL.value
SCALE = P.STEP5_V76_RATING_SCALE.value  # (buena, dudosa, mala)
THETAS = P.STEP5_V76_POWER_THETAS.value  # reporting grid (TABLE_ONLY)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().strip().lower()
    return s


def k_crit(m):
    """smallest k with P(Bin(m, .5) >= k) < ALPHA (m + 1 if none)."""
    return next((k for k in range(m + 1) if binom.sf(k - 1, m, 0.5) < ALPHA), m + 1)


def main():
    sh = pd.read_csv(SHEET, dtype=str, keep_default_na=False)
    key = pd.read_csv(KEYDIR / "key.csv", dtype={"case_id": str}, keep_default_na=False)
    assert set(sh["case_id"]) == set(key["case_id"]) and len(sh) == len(key), "sheet and key case ids differ"
    assert (key["anim_status"] == "ok").all(), "some animation was not built: the review is incomplete"
    sh["rating_n"] = sh["rating"].map(norm)
    bad = sh[~sh["rating_n"].isin(SCALE)]
    assert bad.empty, f"ratings outside {SCALE}: {bad['case_id'].tolist()} (fill every row before scoring)"
    v = key.merge(sh[["case_id", "rating_n", "comment"]], on="case_id")
    v["vote"] = np.where(v["rating_n"] == "buena", v["vote_if_buena"],
                         np.where(v["rating_n"] == "mala", v["vote_if_mala"], ""))
    n = len(v)
    m = int((v["vote"] != "").sum())
    x = int((v["vote"] == "O5").sum())
    p = float(binom.sf(x - 1, m, 0.5)) if m else 1.0
    p_D = float(binom.cdf(x, m, 0.5)) if m else 1.0
    k = k_crit(m)
    confirmed = bool(m > 0 and p < ALPHA)
    # Fisher (base-rate free): rows B, A; cols buena, mala; H1 share of buena higher in B
    nz = v[v["vote"] != ""]
    tab = [[int(((nz["stratum"] == s) & (nz["rating_n"] == r)).sum()) for r in ("buena", "mala")] for s in ("B", "A")]
    p_f = float(fisher_exact(tab, alternative="greater")[1]) if m else 1.0
    ab = v.assign(abst=v["vote"] == "").groupby("stratum")["abst"].mean()
    res = {"n_cases": n, "m_votes": m, "x_votes_O5": x, "votes_D": m - x, "share_O5": x / m if m else np.nan,
           "abstention_share": 1 - m / n, "abstention_A": ab.get("A", np.nan), "abstention_B": ab.get("B", np.nan),
           "reject_if_x_ge": k, "p_one_sided_O5": p, "p_lower_tail_D": p_D, "alpha": ALPHA,
           "DECISION": "O5 CONFIRMED" if confirmed else "D STAYS",
           "fisher_B_buena_A_buena_B_mala_A_mala": f"{tab[0][0]},{tab[1][0]},{tab[0][1]},{tab[1][1]}",
           "fisher_p_one_sided": p_f, "fisher_agrees": (p_f < ALPHA) == confirmed,
           "more_than_half_abstained": m < n / 2}
    for t in THETAS:
        res[f"power_at_m_theta{t:.2f}"] = float(binom.sf(k - 1, m, t)) if m else 0.0
    R = pd.DataFrame([res])
    R.to_csv(OUT / "step5_v76_result.csv", index=False)
    v[["case_id", "slot", "match_id", "event_id", "passer_id", "stratum", "D", "O5", "rD", "rO5", "delta",
       "rating_n", "vote", "comment", "replaced_from"]].to_csv(OUT / "step5_v76_votes.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.T.to_string(header=False))
    sm = KEYDIR / "selection_summary.csv"
    if sm.exists():
        print("\nselection summary (sensitivity of STEP5_V76_POOL_Q):")
        print(pd.read_csv(sm).to_string(index=False))
    print(f"\nDecision (v7.6 3): {res['DECISION']}  (x = {x} of m = {m}, one-sided p = {p:.4f}, alpha = {ALPHA:.2f})")
    if not res["fisher_agrees"]:
        print("Note: Fisher (base-rate free) disagrees with the sign test: the result depends on stratum balance.")
    if res["more_than_half_abstained"]:
        print("Note: more than half of the cases were 'dudosa': most discordant cases were not judgeable.")


if __name__ == "__main__":
    main()
